#ifndef NEURALNET_NNEVAL_H_
#define NEURALNET_NNEVAL_H_

#include <memory>

#include "../core/global.h"
#include "../core/commontypes.h"
#include "../core/logger.h"
#include "../core/multithread.h"
#include "../core/threadsafequeue.h"
#include "../game/board.h"
#include "../game/boardhistory.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/sgfmetadata.h"
#include "../neuralnet/nninterface.h"
#include "../search/mutexpool.h"

class NNEvaluator;
class ComputeHandleStartupLatch;

class NNCacheTable {
  struct Entry {
    std::shared_ptr<NNOutput> ptr;
    Entry();
    ~Entry();
  };

  Entry* entries;
  MutexPool* mutexPool;
  uint64_t tableSize;
  uint64_t tableMask;
  uint32_t mutexPoolMask;

 public:
  NNCacheTable(int sizePowerOfTwo, int mutexPoolSizePowerOfTwo);
  ~NNCacheTable();

  NNCacheTable(const NNCacheTable& other) = delete;
  NNCacheTable& operator=(const NNCacheTable& other) = delete;

  // These are thread-safe. For get, ret will be set to nullptr upon a failure to find.
  bool get(Hash128 nnHash, std::shared_ptr<NNOutput>& ret);
  void set(const std::shared_ptr<NNOutput>& p);
  void clear();
};

// Each thread should allocate and re-use one of these
struct NNResultBuf {
  std::condition_variable clientWaitingForResult;
  std::mutex resultMutex;
  bool hasResult;
  bool includeOwnerMap;
  //Enclosure fork (owner, 2026-10-04): set by the caller before evaluate (which leaves it as is): fill
  //NNOutput::auxMap and auxValues when the model has them (NNEvaluator::hasAuxOutputs).
  bool includeAuxOutputs;
  //Enclosure fork (2026-10-21): set by the caller before evaluate (which leaves it as is): when nnInputParams names no
  //symmetry, take it from the cache key whatever the evaluator's setting (as setSymmetryFromHash), never from the
  //thread's random draws. For an evaluation beside the search (the engine protocol's root maps): the search's own
  //evaluations on this thread then draw what they would have drawn without it.
  bool symmetryFromHash;
  int boardXSizeForServer;
  int boardYSizeForServer;
  std::vector<float> rowSpatialBuf;
  //Enclosure fork (owner, 2026-10-06; iviazovetskyi's packed inputs): V8 rows are filled packed, one bit per entry
  //(NNInputs::fillRowV8Packed), and rowSpatialPacked is set; rowSpatialBuf is then not filled. The CUDA and ROCm
  //backends send the bits and unpack them on the GPU; the others read spatialRowFloats.
  std::vector<uint32_t> rowSpatialBits;
  bool rowSpatialPacked;
  //Enclosure fork (owner, 2026-10-06; iviazovetskyi's gathered policy): the policy entries the evaluator reads
  //afterwards, as indices in the network's frame (the board's legal moves through the symmetry, then pass), set
  //before each query (empty: all). A backend may fill only these entries of NNOutput::policyProbs and leave the
  //others unset (the CUDA backend gathers them on the GPU); the evaluator then masks every other entry.
  std::vector<uint16_t> policyGather;
  //Enclosure fork (owner, 2026-10-05/06: compact policy storage): the dense policy of this buffer's evaluation in
  //flight (NNOutput::policyDense points here until the evaluator compacts it), MAX_NN_POLICY_SIZE entries, reused.
  std::vector<float> policyScratch;
  std::vector<float> rowGlobalBuf;
  std::vector<float> rowMetaBuf;
  bool hasRowMeta;
  std::shared_ptr<NNOutput> result;
  bool errorLogLockout; // error flag to restrict log to 1 error to prevent spam
  int symmetry; // The symmetry to use for this eval
  double policyOptimism; // The policy optimism to use for this eval

  NNResultBuf();
  ~NNResultBuf();
  //The spatial row as n floats: rowSpatialBuf, unpacked into it first when the row is packed.
  const float* spatialRowFloats(int n);
  NNResultBuf(const NNResultBuf& other) = delete;
  NNResultBuf& operator=(const NNResultBuf& other) = delete;
};

// Result of NNEvaluator::benchmarkPureForward
struct NNEvalBenchmarkResult {
  int batchSize;
  int numThreads;
  int numIterations;
  // Per thread, the wall time of each timed getOutput call, in order.
  std::vector<std::vector<double>> perThreadIterationSeconds;
  std::vector<double> perThreadMedianSeconds;
  std::vector<double> perThreadNNEvalsPerSec;
  // Sum over threads of batchSize / medianSeconds.
  double sumMedianNNEvalsPerSec;
  // Wall time of the timed region: all threads started together, ending at the last thread's
  // final iteration (warmups and compute handle teardown excluded), and
  // numThreads * batchSize * numIterations / that wall time. This is the primary
  // throughput metric since it accounts for real concurrency between threads.
  double actualWallSeconds;
  double actualWallNNEvalsPerSec;
};

// Each server thread should allocate and re-use one of these
struct NNServerBuf {
  InputBuffers* inputBuffers;

  NNServerBuf(const NNEvaluator& nneval, const LoadedModel* model);
  ~NNServerBuf();
  NNServerBuf(const NNServerBuf& other) = delete;
  NNServerBuf& operator=(const NNServerBuf& other) = delete;
};

class NNEvaluator {
 public:
  NNEvaluator(
    const std::string& modelName,
    const std::string& modelFileName,
    const std::string& expectedSha256,
    Logger* logger,
    int maxBatchSize,
    int nnXLen,
    int nnYLen,
    bool requireExactNNLen,
    bool inputsUseNHWC,
    int nnCacheSizePowerOfTwo,
    int nnMutexPoolSizePowerofTwo,
    bool debugSkipNeuralNet,
    const std::string& homeDataDirOverride,
    enabled_t useFP16Mode,
    int numThreads,
    const std::vector<int>& gpuIdxByServerThread,
    const std::string& randSeed,
    bool doRandomize,
    int defaultSymmetry,
    // Consulted by the compute backend for its own custom options; not stored.
    ConfigParser& cfg
  );
  ~NNEvaluator();

  NNEvaluator(const NNEvaluator& other) = delete;
  NNEvaluator& operator=(const NNEvaluator& other) = delete;

  std::string getModelName() const;
  std::string getModelFileName() const;
  std::string getInternalModelName() const;
  std::string getAbbrevInternalModelName() const;
  Logger* getLogger();
  bool isNeuralNetLess() const;
  //Enclosure fork (2026-10-04): the model's exported training-only outputs (NNResultBuf::includeAuxOutputs), on a
  //backend that computes them (NeuralNet::computesAuxOutputs), and RGSC's heads (NNOutput::hasRegret).
  bool hasAuxOutputs() const { return modelHasAux; }
  //Export stage 2: whether the aux outputs include policy outputs 1-4 and the score belief (NNOutput::auxPolicy,
  //scoreBelief), and the score belief's bin width in points (0 without it).
  bool hasAuxPolicy() const { return modelHasPolicyAux; }
  bool hasScoreBelief() const { return scoreBeliefParams.len > 0; }
  double getScoreBinWidth() const { return scoreBeliefParams.binWidth; }
  bool hasRegretHeads() const { return modelHasRegret; }
  //KataGame fork (2026-10-29): whether the model has AZdb's intrinsic value head (NNOutput::hasIntrinsic, where the
  //backend computes it).
  bool hasIntrinsicHead() const { return modelHasIntrinsic; }
  //KataGame fork (2026-10-29): whether the model has that head and the backend computes it
  //(NeuralNet::computesIntrinsicHead). A search with AZdb's diversity term needs it (Search::diversityWeight).
  bool computesIntrinsicHead() const { return modelHasIntrinsic && NeuralNet::computesIntrinsicHead(computeContext); }
  //KataGame fork (abscls-shfz.49): whether the model has the ending head (ValueHeadDesc::endingVersion), and whether
  //the backend computes it too (NNOutput::hasEnding). The protocol reports the road chances only then.
  bool hasEndingHead() const { return modelHasEnding; }
  bool computesEndingHead() const { return modelHasEnding && NeuralNet::computesEndingHead(computeContext); }
  //KataGame fork (abscls-shfz.51): whether the model's file marks its lead as trained (ModelDesc::modelMarksLeadTrained).
  //False: the file does not say. Only Tak's protocol reads it, and no shared code hides a lead because of it.
  bool modelMarksLeadTrained() const { return modelMarksLead; }
  // The build-time max batch size: backend buffers are allocated for this many rows, and
  // fixed-shape backends (NeuralNet::BatchPolicy::FixedShape) pad every inference up to exactly
  // this many rows, so it is also the one input shape their sessions get compiled for.
  int getMaxBatchSize() const;
  // An additional cap, at most maxBatchSize, on how many queued queries the server threads will
  // actually send in each batch. On fixed-shape backends lowering this below maxBatchSize only
  // wastes padding rows, since the batch still runs maxBatchSize rows of compute. To genuinely
  // run smaller batches there, recreate the NNEvaluator with a smaller maxBatchSize, as the
  // benchmark does.
  int getMaxRowsToSendPerBatch() const;
  void setMaxRowsToSendPerBatch(int maxRows);
  bool requiresSGFMetadata() const;

  int getNumGpus() const;
  int getNumServerThreads() const;
  std::set<int> getGpuIdxs() const;
  // One entry per server thread, in thread order, -1 meaning the backend's default device.
  const std::vector<int>& getGpuIdxByServerThread() const;
  int getNNXLen() const;
  int getNNYLen() const;
  bool getRequireExactNNLen() const;
  int getModelVersion() const;
  double getTrunkSpatialConvDepth() const;
  int64_t getNumModelParameters() const;
  bool modelHasAnyTransformerBlocks() const;
  bool modelHasAnyNestedBottleneckBlocks() const;
  enabled_t getUsingFP16Mode() const;

  // Check if the loaded neural net supports shorttermError fields
  bool supportsShorttermError() const;

  // Whether the loaded model declares that it expects pass-alive area input features to be
  // computed as if multi-stone suicide were always legal, regardless of the actual suicide rule.
  // False if there is no loaded model (e.g. debugSkipNeuralNet).
  bool modelPreferPassAliveUnderSuicideRules() const;

  // Whether the loaded model declares that it expects territory scoring with TaxRule NONE to
  // exclude empty points adjacent to chains in atari (rules version 3), both for adjudication and
  // for its territory input features. False if there is no loaded model (e.g. debugSkipNeuralNet).
  bool modelPreferExcludeTerritoryAdjacentToAtari() const;

  // Return the "nearest" supported ruleset to desiredRules by this model.
  // Fills supported with true if desiredRules itself was exactly supported, false if some modifications had to be made.
  Rules getSupportedRules(const Rules& desiredRules, bool& supported) const;

  // Clear all entires cached in the table
  void clearCache();

  // Queue a position for the next neural net batch evaluation and wait for it. Upon evaluation, result
  // will be supplied in NNResultBuf& buf, the shared_ptr there can grabbed via std::move if desired.
  // logStream is for some error logging, can be NULL.
  // This function is threadsafe.
  void evaluate(
    const Board& board,
    const BoardHistory& history,
    Player nextPlayer,
    const MiscNNInputParams& nnInputParams,
    NNResultBuf& buf,
    bool skipCache,
    bool includeOwnerMap
  );
  void evaluate(
    const Board& board,
    const BoardHistory& history,
    Player nextPlayer,
    const SGFMetadata* sgfMeta,
    const MiscNNInputParams& nnInputParams,
    NNResultBuf& buf,
    bool skipCache,
    bool includeOwnerMap
  );
  std::shared_ptr<NNOutput>* averageMultipleSymmetries(
    const Board& board,
    const BoardHistory& history,
    Player nextPlayer,
    const SGFMetadata* sgfMeta,
    const MiscNNInputParams& baseNNInputParams,
    NNResultBuf& buf,
    bool includeOwnerMap,
    Rand& rand,
    int numSymmetriesToSample
  );

  // If there is at least one evaluate ongoing, wait until at least one finishes.
  // Returns immediately if there isn't one ongoing right now.
  void waitForNextNNEvalIfAny();

  // Actually spawn threads to handle evaluations.
  // If doRandomize, uses randSeed as a seed, further randomized per-thread
  // If not doRandomize, uses defaultSymmetry for all nn evaluations, unless a symmetry is requested in MiscNNInputParams.
  // This function itself is not threadsafe.
  void spawnServerThreads();

  // Kill spawned server threads and join and free them. This function is not threadsafe, and along with spawnServerThreads
  // should have calls to it and spawnServerThreads singlethreaded.
  void killServerThreads();

  // Set the number of threads and what gpus they use. Only call this if threads are not spawned yet, or have been killed.
  void setNumThreads(const std::vector<int>& gpuIdxByServerThr);

  // If true, each server thread runs the fuller startup warmup that its backend asks for when
  // accurate timing is wanted (see NeuralNet::WarmupConfig). One-time backend work for each batch
  // size is then done at startup and not during later queries. On the CUDA and ROCm backends this
  // captures the graphs of small and medium batch sizes up front, at a cost in GPU memory, and on
  // ROCm it also starts the timing-based GEMM kernel selection. Backends with no such work ignore
  // this setting.
  // Only call this if threads are not spawned yet, or have been killed.
  void setWarmupForTiming(bool b);

  // After spawnServerThreads has returned, check if is was using FP16.
  bool isAnyThreadUsingFP16() const;

  // These are thread-safe. Setting them in the middle of operation might only affect future
  // neural net evals, rather than any in-flight.
  bool getDoRandomize() const;
  int getDefaultSymmetry() const;
  void setDoRandomize(bool b);
  void setDefaultSymmetry(int s);
  // Enclosure fork (2026-10-09, docs/design/04-notation-and-protocol.md "Reproducible analysis"): when on, an
  // evaluation's symmetry is computed from its cache key instead of drawn at random (the nnSymmetryFromHash setting).
  // Different positions still get different symmetries; the same position always gets the same one, so a cached
  // result equals a fresh one and results do not depend on earlier requests. Off by default (self-play draws).
  bool getSymmetryFromHash() const;
  void setSymmetryFromHash(bool b);

  // Benchmark raw NN forward throughput, bypassing the query queue and search.
  // Spins up one thread per configured NN server thread, each with its own compute handle,
  // fills a full batch once (cycling through boardSizes across the rows of the batch), then
  // times numIterations calls of NeuralNet::getOutput per thread after numWarmups untimed
  // calls, with all threads released simultaneously. Includes H2D/D2H transfer and host-side
  // output postprocessing, excludes feature generation and search.
  // Requires that server threads are NOT spawned (or have been killed).
  // This function is not threadsafe.
  NNEvalBenchmarkResult benchmarkPureForward(
    int numWarmups,
    int numIterations,
    const std::vector<int>& boardSizes
  );

  // Some stats
  uint64_t numRowsProcessed() const;
  uint64_t numBatchesProcessed() const;
  double averageProcessedBatchSize() const;
  uint64_t numCacheHits() const;

  void clearStats();

 private:
  const std::string modelName;
  const std::string modelFileName;
  const int nnXLen;
  const int nnYLen;
  const bool requireExactNNLen;
  const int policySize;
  const bool inputsUseNHWC;
  const enabled_t usingFP16Mode;
  int numThreads;
  std::vector<int> gpuIdxByServerThread;
  const std::string randSeed;
  const bool debugSkipNeuralNet;
  bool warmupForTiming;

  ComputeContext* computeContext;
  LoadedModel* loadedModel;
  NNCacheTable* nnCacheTable;
  Logger* logger;

  std::string internalModelName;
  int modelVersion;
  int inputsVersion;
  int numInputMetaChannels;
  //Enclosure fork (owner, 2026-10-04): whether the model has the exported training-only outputs, and RGSC's heads.
  bool modelHasAux;
  //Export stage 2: policy outputs 1-4 in the model; the score belief's weights that NNEvaluator applies itself (the
  //backend computes s2 and the mixture logits from the pooled features), unscaled, copied from the model at load.
  bool modelHasPolicyAux;
  struct ScoreBeliefParams {
    int len = 0;
    float binWidth = 0.0f;
    float offsetScale = 0.0f;
    int c2 = 0;                 //c_sv2
    int k = 0;                  //the mixture's components
    int activation = 0;         //the value head's v2 activation (model_pytorch's act2, applied to s2)
    std::vector<float> offW;    //c2: s2off's weights
    std::vector<float> s3W;     //c2 x k (in-channel major, as MatMulLayerDesc)
    std::vector<float> s3B;     //k
  };
  ScoreBeliefParams scoreBeliefParams;
  void finishScoreBelief(NNOutput& output) const;
  bool modelHasRegret;
  bool modelHasIntrinsic;
  bool modelHasEnding;
  bool modelMarksLead;

  ModelPostProcessParams postProcessParams;

  int numServerThreadsEverSpawned;
  std::vector<std::thread*> serverThreads;

  const int maxBatchSize;
  // NeuralNet::getNumEffectiveDevices at construction, see getNumGpus()
  const int numEffectiveDevices;

  // Counters for statistics
  std::atomic<uint64_t> m_numRowsProcessed;
  std::atomic<uint64_t> m_numBatchesProcessed;
  std::atomic<uint64_t> m_numCacheHits;

  mutable std::mutex bufferMutex;

  // Everything in this section is protected under bufferMutex--------------------------------------------

  bool isKilled; // Flag used for killing server threads
  int numServerThreadsStartingUp; // Counter for waiting until server threads are spawned
  std::condition_variable mainThreadWaitingForSpawn; // Condvar for waiting until server threads are spawned

  std::vector<int> serverThreadsIsUsingFP16;

  int numOngoingEvals; // Current number of ongoing evals.
  int numWaitingEvals; // Current number of things waiting for finish.
  int numEvalsToAwaken; // Current number of things waitingForFinish that should be woken up. Used to avoid spurious wakeups.
  std::condition_variable waitingForFinish; // Condvar for waiting for at least one ongoing eval to finish.

  //-------------------------------------------------------------------------------------------------

  // Randomization settings for symmetries
  std::atomic<bool> currentDoRandomize;
  std::atomic<int> currentDefaultSymmetry;
  std::atomic<bool> currentSymmetryFromHash{false};
  // See setMaxRowsToSendPerBatch
  std::atomic<int> maxRowsToSendPerBatch;

  // Queued up requests
  ThreadSafeQueue<NNResultBuf*> queryQueue;

  // Makes one server thread build and warm up its compute handle before the others start theirs.
  // Recreated on each spawnServerThreads. See ComputeHandleStartupLatch in nneval.cpp.
  std::unique_ptr<ComputeHandleStartupLatch> handleStartupLatch;

  // Fill buf.row{Spatial,Global,Meta}Buf from a position. Shared by evaluate() and warmup.
  void fillRowBufs(
    const Board& board,
    const BoardHistory& history,
    Player nextPlayer,
    const SGFMetadata* sgfMeta,
    const MiscNNInputParams& nnInputParams,
    NNResultBuf& buf,
    int symmetry = 0
  ) const;

  // Run forward passes with an empty board on this freshly-created handle: batch size 1 on every
  // backend, so that libraries do any setup they defer to the first run, and on CUDA every batch
  // size 1 to maxBatchSize for transformer models, which pre-compiles the cuDNN SDPA execution
  // plans so the first real searches aren't stalled.
  // gpuHandle may be NULL (neural-net-less), in which case this is a no-op.
  void maybeWarmupComputeHandle(ComputeHandle* gpuHandle, int serverThreadIdx);

 public:
  // Helper, for internal use only
  void serve(Rand& rand, int gpuIdxForThisThread, int serverThreadIdx);

#ifdef NNEVAL_SYNCHRONOUS
  // Enclosure fork (the WebAssembly build, games/enclosure/wasm): one thread and no server threads. spawnServerThreads creates one
  // compute handle, and evaluate() runs the network on its own request, in the calling thread, with the server's
  // code for one row. Native builds do not define NNEVAL_SYNCHRONOUS.
 private:
  ComputeHandle* syncHandle = NULL;
  NNServerBuf* syncServerBuf = NULL;
  Rand* syncRand = NULL;
  void evaluateSynchronously(NNResultBuf* resultBuf);
#ifdef ENCLOSURE_COOP_THREADS
  // Enclosure fork (the practice bot, games/enclosure/docs/design/22-practice-bot.md): with cooperative threads an evaluation can
  // wait inside the network's call while another starts, so each takes a lane of its own (a compute handle and its
  // buffers). The first lane is syncHandle and syncServerBuf, free from the start; more are made as evaluations overlap.
  std::vector<std::pair<ComputeHandle*, NNServerBuf*>> syncFreeLanes;
#endif
#endif
};

#endif  // NEURALNET_NNEVAL_H_
