// KataGame fork (abscls-orqq): the CUDA backend's graphs (ForwardGraphCache in neuralnet/cudaandrocmbackend.inc) with
// the fork's own passes: the fused trunk, FP8, packed inputs, gathered policies and the aux outputs. Needs a GPU:
//
//   testcudagraphs bytes  MODEL ROWS_FILE [MAX_BATCH]
//   testcudagraphs churn  MODEL ROWS_FILE [SECONDS]
//   testcudagraphs memory MODEL ROWS_FILE [MAX_BATCH]
//   testcudagraphs cause  MODEL ROWS_FILE [CAPTURES]
//
// It builds only against a CUDA build (tests/enclosure/build.sh BUILD_DIR OUT_DIR, with TESTS=testcudagraphs), and it
// names no game. The network runs in FP16 and NHWC, with the trunk that the environment asks for
// (ENCLOSURE_FUSED_TRUNK, ENCLOSURE_FP8_TRUNK, ENCLOSURE_FP8_CALIBRATION), as a run's self-play has it. ROWS_FILE holds
// positions as ENCLOSURE_FP8_CALIBRATION does, as katagame/python/fp8_calibration_rows.py writes them: the line
// "nnrowsbits ROWS CHANNELS LEN GLOBALS", the rows' spatial bits, then their global inputs.
//
// bytes: for each batch size from 1 to MAX_BATCH (default 64), the same calls go to a handle with graphs and to one
//   without, and every output must have the same bytes. A graph is captured at the second use of a batch size and kind
//   of pass, so each kind runs three times or more, on other rows each time: a graph that replays an old input shows.
//   Passes with and without the aux outputs take turns at the end, so a graph of the wrong kind shows too. Then every
//   size runs once more, from the largest down: a graph that a later capture spoiled shows. A second handle without
//   graphs gives the control: where the two differ, the backend is not deterministic. Last, captures that fail (the
//   backend's hook for this test): the call whose capture failed must have the right outputs too, and after 3 failures
//   the size runs without a graph. The test also fails when a graph is missing, when a capture fails by itself, and
//   when the outputs say nothing (a value that is not finite, or the same outputs for other rows).
// churn: two threads build, calibrate, use and free handles again and again, for a third of SECONDS (default 60) with
//   graphs off and then for the rest with graphs on, as a run does when it loads a network while the old one plays.
//   With graphs on, the first thread keeps each handle until it has the graph of each size, and it evaluates beside the
//   second thread's builds and frees all the time. Every output must be right, and no capture may fail: a capture never
//   runs beside a build or a free (rocmGraphCaptureMutex). The run with graphs off is the control.
// memory: the GPU memory of the graphs of batch sizes 1 to MAX_BATCH (default 64), for two handles (a run's two server
//   threads) and for four (while it holds two networks). Other programs on the GPU disturb it.
// cause: no check, a diagnosis of why a capture needs that lock: while another thread makes one kind of call again and
//   again without the lock (a cuBLAS handle made and destroyed, a cuDNN handle, device memory, a stream), up to
//   CAPTURES captures (default 100). It prints the failed captures, the first error of a pass outside a capture with
//   the libraries' own texts, and whether the same call then works. The program may crash here, an answer too.
//
// The last line is the verdict: "testcudagraphs MODE: PASS ..." (exit 0) or "... FAIL ..." (exit 1).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <thread>

#include "../../neuralnet/cudaincludes.h"

#include "../../core/config_parser.h"
#include "../../core/logger.h"
#include "../../neuralnet/nneval.h"
#include "../../neuralnet/nninterface.h"

using namespace std;

//neuralnet/cudaandrocmbackend.inc
int cudaBackendNumGraphs(const ComputeHandle* handle);
void cudaBackendFailCaptures(ComputeHandle* handle, int count);

namespace {

struct Rows {
  int rows = 0, channels = 0, len = 0, globals = 0;
  int words = 0;            //the 32-bit words of a row
  vector<uint32_t> packed;  //NNResultBuf::rowSpatialBits of each row, for NHWC inputs
  vector<float> global;
};

Rows readRows(const string& file) {
  ifstream in(file, ios::binary);
  string header, word;
  getline(in, header);
  istringstream head(header);
  Rows r;
  if(!(head >> word >> r.rows >> r.channels >> r.len >> r.globals) || word != "nnrowsbits" || r.rows < 1)
    throw StringError(file + ": not a file of rows (its first line: " + header + ")");
  const int area = r.len * r.len;
  const size_t planeBytes = (area + 7) / 8;
  vector<uint8_t> bits((size_t)r.rows * r.channels * planeBytes);
  r.global.resize((size_t)r.rows * r.globals);
  in.read((char*)bits.data(), (streamsize)bits.size());
  in.read((char*)r.global.data(), (streamsize)(r.global.size() * sizeof(float)));
  if(!in)
    throw StringError(file + ": shorter than its first line says");
  r.words = (r.channels * area + 31) / 32;
  r.packed.assign((size_t)r.rows * r.words, 0);
  for(int row = 0; row < r.rows; row++)
    for(int c = 0; c < r.channels; c++) {
      const uint8_t* plane = bits.data() + ((size_t)row * r.channels + c) * planeBytes;
      for(int p = 0; p < area; p++)
        if((plane[p / 8] >> (7 - p % 8)) & 1) {
          const int i = p * r.channels + c;
          r.packed[(size_t)row * r.words + i / 32] |= 1u << (i % 32);
        }
    }
  return r;
}

struct Kind {
  bool aux;
  bool packed;
  bool gather;
  string name() const {
    return string(aux ? "aux" : "no aux") + (packed ? ", packed" : ", floats") + (gather ? ", gathered policy" : "");
  }
};
const Kind PLAIN = {false, true, false};
const Kind GATHER = {false, true, true};
const Kind AUX = {true, true, false};
const Kind FLOATS = {false, false, false};

//The network, its rows, and a context without graphs and, unless noGraphs, one with them. A context with graphs turns
//the lock of rocmGraphCaptureMutex on for the rest of the process.
struct Net {
  const Rows rows;
  ostringstream log;
  Logger logger;
  LoadedModel* model;
  ComputeContext* contexts[2];
  bool hasAux, hasPolicyAux;
  int beliefLen;

  Net(const string& modelFile, const string& rowsFile, bool noGraphs = false)
    : rows(readRows(rowsFile)), logger(nullptr, false, true, false, false),
      model(NeuralNet::loadModelFile(modelFile, ""))
  {
    logger.addOStream(log);
    const ModelDesc& desc = NeuralNet::getModelDesc(model);
    if(desc.numInputChannels != rows.channels || desc.numInputGlobalChannels != rows.globals ||
       rows.len != NNPos::MAX_BOARD_LEN || desc.numInputMetaChannels != 0)
      throw StringError("the rows are not of the network's inputs");
    contexts[1] = NULL;
    for(int graphs = 0; graphs < (noGraphs ? 1 : 2); graphs++) {
      map<string, string> kvs = {{"cudaUseNHWC", "true"}, {"cudaUseCudaGraphs", graphs ? "true" : "false"}};
      ConfigParser cfg(kvs);
      contexts[graphs] =
        NeuralNet::createComputeContext({0}, &logger, rows.len, rows.len, "", enabled_t::True, model, cfg);
    }
    hasAux = desc.valueHead.auxVersion >= 1;
    hasPolicyAux = hasAux && desc.policyHead.auxVersion >= 1;
    beliefLen = hasAux && desc.valueHead.auxVersion >= 2
      ? desc.valueHead.sbS2Mul.outChannels + desc.valueHead.sbMixMul.outChannels : 0;
  }
  ~Net() {
    for(ComputeContext* c: contexts)
      if(c != NULL)
        NeuralNet::freeComputeContext(c);
    NeuralNet::freeLoadedModel(model);
  }
  int count(const string& text) const {
    const string all = log.str();
    int n = 0;
    for(size_t at = all.find(text); at != string::npos; at = all.find(text, at + 1))
      n++;
    return n;
  }
  int failedCaptures() const { return count("CUDA graph capture failed for batch size"); }
  //The trunk that the environment asks for did not come up: every result would be of another path. Empty when it did.
  string missingTrunk() const {
    const char* fp8 = getenv("ENCLOSURE_FP8_TRUNK");
    if(count("WARNING") > 0)
      return "the backend warned (see the log above)";
    if(fp8 != NULL && fp8[0] == '1' && count("convolutions run in FP8") == 0)
      return "ENCLOSURE_FP8_TRUNK=1, and no handle ran in FP8";
    return "";
  }
};

//One compute handle with its buffers, as a server thread has them.
struct Engine {
  const Net& net;
  ComputeHandle* handle;
  InputBuffers* inputs;
  vector<unique_ptr<NNResultBuf>> bufs;

  Engine(Net& n, bool graphs, int maxBatch) : net(n) {
    handle = NeuralNet::createComputeHandle(n.contexts[graphs ? 1 : 0], n.model, &n.logger, maxBatch, true, true, 0, 0);
    inputs = NeuralNet::createInputBuffers(n.model, maxBatch, n.rows.len, n.rows.len);
    for(int i = 0; i < maxBatch; i++)
      bufs.push_back(make_unique<NNResultBuf>());
  }
  ~Engine() {
    NeuralNet::freeInputBuffers(inputs);
    NeuralNet::freeComputeHandle(handle);
  }
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  int graphs() const { return cudaBackendNumGraphs(handle); }

  //Every output of a batch of n rows, from row first on.
  vector<float> run(int n, int first, const Kind& kind) {
    const Rows& rows = net.rows;
    const int area = rows.len * rows.len;
    const int policyLen = NNPos::MAX_NN_POLICY_SIZE;
    vector<vector<float>> policies(n, vector<float>(policyLen, 0.0f));
    vector<unique_ptr<NNOutput>> owned;
    vector<NNOutput*> outputs;
    vector<NNResultBuf*> batch;
    for(int i = 0; i < n; i++) {
      const size_t row = (size_t)(first + i) % rows.rows;
      NNResultBuf& buf = *bufs[i];
      const uint32_t* packed = rows.packed.data() + row * rows.words;
      buf.rowSpatialPacked = kind.packed;
      if(kind.packed)
        buf.rowSpatialBits.assign(packed, packed + rows.words);
      else {
        buf.rowSpatialBuf.resize((size_t)rows.channels * area);
        NNInputs::unpackSpatialBits(packed, buf.rowSpatialBuf.data(), rows.channels * area);
      }
      buf.rowGlobalBuf.assign(
        rows.global.begin() + row * rows.globals, rows.global.begin() + (row + 1) * rows.globals);
      buf.hasRowMeta = false;
      buf.symmetry = 0;
      buf.policyOptimism = 0.5 * (i % 3);
      buf.policyGather.clear();
      if(kind.gather)
        for(int a = (int)(row % 5); a < policyLen; a += 5 + i % 7)
          buf.policyGather.push_back((uint16_t)a);
      batch.push_back(&buf);

      owned.push_back(make_unique<NNOutput>());
      NNOutput* o = owned.back().get();
      o->nnXLen = rows.len;
      o->nnYLen = rows.len;
      o->policyDense = policies[i].data();
      o->whiteOwnerMap = new float[area]();
      if(kind.aux && net.hasAux) {
        o->auxMap = new float[NNOutput::NUM_AUX_MAP_CHANNELS * area]();
        o->auxValues = new float[NNOutput::NUM_AUX_VALUES]();
        if(net.hasPolicyAux)
          o->auxPolicy = new float[(size_t)NNOutput::NUM_AUX_POLICIES * policyLen]();
        if(net.beliefLen > 0)
          o->scoreBeliefRaw = new float[net.beliefLen]();
      }
      outputs.push_back(o);
    }
    NeuralNet::getOutput(handle, inputs, n, batch.data(), outputs);

    vector<float> all;
    auto add = [&](const float* from, size_t count) {
      if(from != NULL)
        all.insert(all.end(), from, from + count);
    };
    for(int i = 0; i < n; i++) {
      const NNOutput& o = *outputs[i];
      add(policies[i].data(), policyLen);
      for(float v: {o.whiteWinProb, o.whiteLossProb, o.whiteNoResultProb, o.whiteScoreMean, o.whiteScoreMeanSq,
                    o.whiteLead, o.varTimeLeft, o.shorttermWinlossError, o.shorttermScoreError})
        all.push_back(v);
      if(o.hasRegret) {
        all.push_back(o.regretValue);
        all.push_back(o.regretRanking);
      }
      if(o.hasSwing) {
        all.push_back(o.swingValue);
        all.push_back(o.swingRanking);
      }
      if(o.hasIntrinsic) {
        all.push_back(o.intrinsicA);
        all.push_back(o.intrinsicB);
      }
      add(o.whiteOwnerMap, area);
      add(o.auxMap, (size_t)NNOutput::NUM_AUX_MAP_CHANNELS * area);
      add(o.auxValues, NNOutput::NUM_AUX_VALUES);
      add(o.auxPolicy, (size_t)NNOutput::NUM_AUX_POLICIES * policyLen);
      add(o.scoreBeliefRaw, net.beliefLen);
    }
    return all;
  }
};

bool sameBytes(const vector<float>& a, const vector<float>& b) {
  return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int verdict(const string& mode, const string& fault, const string& facts) {
  const string text = fault.empty() ? "PASS " + facts : "FAIL " + fault + "; " + facts;
  printf("testcudagraphs %s: %s\n", mode.c_str(), text.c_str());
  fflush(stdout);
  return fault.empty() ? 0 : 1;
}

bool allFinite(const vector<float>& a) {
  return std::all_of(a.begin(), a.end(), [](float v) { return std::isfinite(v); });
}

//Captures that fail, on a handle of their own: "" when every call has off's outputs, the size whose captures failed
//3 times (MAX_CAPTURE_ATTEMPTS) holds no graph, and another size still gets its own.
string testFailures(Net& net, Engine& off, int maxBatch) {
  Engine broken(net, true, maxBatch);
  const int before = net.failedCaptures();
  cudaBackendFailCaptures(broken.handle, 3);
  //The size's first use captures nothing, the next 3 fail, and 2 more run on the old path.
  for(int use = 0; use < 6; use++)
    if(!sameBytes(off.run(maxBatch, 11 * use, PLAIN), broken.run(maxBatch, 11 * use, PLAIN)))
      return "use " + to_string(use + 1) + " of a size whose captures fail has other outputs";
  if(net.failedCaptures() - before != 3 || broken.graphs() != 0)
    return to_string(net.failedCaptures() - before) + " captures failed and " + to_string(broken.graphs()) +
      " graphs were made, not 3 and 0";
  cudaBackendFailCaptures(broken.handle, 0);
  for(int use = 0; use < 3; use++)
    if(!sameBytes(off.run(1, 11 * use, PLAIN), broken.run(1, 11 * use, PLAIN)))
      return "batch size 1 has other outputs after another size's failures";
  return maxBatch == 1 || broken.graphs() == 1 ? "" : "batch size 1 got no graph after another size's failures";
}

int testBytes(Net& net, int maxBatch) {
  Engine off(net, false, maxBatch), control(net, false, maxBatch), on(net, true, maxBatch);
  if(!NeuralNet::isUsingFP16(on.handle))
    return verdict("bytes", "the handle does not run in FP16", "");
  const string trunk = net.missingTrunk();
  if(!trunk.empty())
    return verdict("bytes", trunk, "");
  vector<Kind> kinds = {PLAIN, PLAIN, GATHER};
  if(net.hasAux)
    kinds.insert(kinds.end(), {AUX, AUX, AUX, PLAIN, AUX});
  const set<int> floatSizes = {1, std::min(7, maxBatch), maxBatch};
  int calls = 0, different = 0, unstable = 0, wantGraphs = 0, first = 0;
  bool saysNothing = false;
  //A call on the handle without graphs and on the one with them, on other rows than the call before.
  auto compare = [&](int n, const Kind& kind, const string& call) {
    first += 17;
    const vector<float> a = off.run(n, first, kind);
    calls++;
    if(!sameBytes(a, on.run(n, first, kind)) && different++ < 10)
      fprintf(stderr, "batch size %d, %s (%s): graphs on and off differ\n", n, call.c_str(), kind.name().c_str());
    return a;
  };
  for(int n = 1; n <= maxBatch; n++) {
    vector<Kind> todo = kinds;
    if(floatSizes.count(n))
      todo.insert(todo.end(), {FLOATS, FLOATS, FLOATS, PLAIN});
    wantGraphs += 1 + (net.hasAux ? 1 : 0) + (floatSizes.count(n) ? 1 : 0);
    vector<float> last;  //the outputs of the size's first call
    for(size_t k = 0; k < todo.size(); k++) {
      const vector<float> a = compare(n, todo[k], "call " + to_string(k + 1));
      saysNothing = saysNothing || !allFinite(a) || (k == 1 && sameBytes(a, last));
      if(k > 0)
        continue;
      last = a;
      if(!sameBytes(a, control.run(n, first, todo[k])) && unstable++ < 10)
        fprintf(stderr, "batch size %d (%s): two handles without graphs differ\n", n, todo[k].name().c_str());
    }
  }
  for(int n = maxBatch; n >= 1; n--) {
    compare(n, PLAIN, "the last round");
    if(net.hasAux)
      compare(n, AUX, "the last round");
  }
  const int failed = net.failedCaptures();
  const string afterFailures = testFailures(net, off, maxBatch);
  string fault;
  if(different > 0)
    fault = to_string(different) + " calls differ";
  else if(saysNothing)
    fault = "the outputs say nothing: a value is not finite, or other rows gave the same outputs";
  else if(on.graphs() != wantGraphs)
    fault = "graphs are missing";
  else if(off.graphs() != 0)
    fault = "the handle without graphs holds some";
  else if(failed > 0)
    fault = "captures failed by themselves (see the log above)";
  else
    fault = afterFailures;
  return verdict("bytes", fault, Global::strprintf(
    "batch sizes 1 to %d, %d calls, %d graphs of %d, %d failed captures, aux outputs %s, the control differs at %d "
    "sizes, and after 3 captures made to fail: %s",
    maxBatch, calls, on.graphs(), wantGraphs, failed, net.hasAux ? "compared" : "absent in this network",
    unstable, afterFailures.empty() ? "the right outputs at each call" : afterFailures.c_str()));
}

//The churn of one setting: "" or the fault, and the counts in facts.
string churn(Net& net, bool graphs, double seconds, string& facts) {
  const int maxBatch = 64, sizes = 16, uses = 3;
  const int minHandles = 5;  //of each thread: fewer say nothing about an evaluation beside a build or a free
  vector<vector<float>> want;
  {
    Engine off(net, false, maxBatch);
    for(int n = 1; n <= sizes; n++)
      for(int use = 0; use < uses; use++)
        want.push_back(off.run(n, 31 * n + use, PLAIN));
  }
  const string trunk = net.missingTrunk();
  if(!trunk.empty())
    return trunk;
  const auto start = chrono::steady_clock::now();
  auto since = [&]() { return chrono::duration<double>(chrono::steady_clock::now() - start).count(); };
  atomic<int> calls(0), different(0), captured(0), incomplete(0);
  atomic<int> handles[2] = {{0}, {0}};
  atomic<bool> failed(false);
  string errors[2];
  auto guarded = [&](int who, const function<void()>& oneHandle) {
    try {
      while(since() < seconds && !failed) {
        oneHandle();
        handles[who]++;
      }
    }
    catch(const exception& e) {
      errors[who] = e.what();
      failed = true;
    }
  };
  auto runSize = [&](Engine& engine, int n, int use) {
    calls++;
    if(!sameBytes(engine.run(n, 31 * n + use % uses, PLAIN), want[(size_t)(n - 1) * uses + use % uses]))
      different++;
  };
  //The old network: it plays on, round after round of the sizes, until it has every graph (without graphs, 100 rounds).
  //A capture waits for a moment without a build, so that takes some of the second thread's handles. 20 s are far more.
  thread a(guarded, 0, [&]() {
    Engine engine(net, graphs, maxBatch);
    const double born = since();
    for(int use = 0; !failed && (graphs ? engine.graphs() < sizes && since() - born < 20 : use < 100); use++)
      for(int n = 1; n <= sizes; n++)
        runSize(engine, n, use);
    for(int n = 1; n <= sizes; n++)
      runSize(engine, n, n);
    captured += engine.graphs();
    if(graphs && engine.graphs() < sizes)
      incomplete++;
  });
  //The new networks: a build, some use, a free, with short rests in which the first thread can capture.
  thread b(guarded, 1, [&]() {
    {
      Engine engine(net, graphs, maxBatch);
      for(int use = 0; use < uses; use++)
        runSize(engine, sizes, use);
      this_thread::sleep_for(chrono::milliseconds(10));
    }
    this_thread::sleep_for(chrono::milliseconds(10));
  });
  a.join();
  b.join();
  facts = Global::strprintf(
    "graphs %s, %.0f s: %d handles beside %d, %d calls, %d graphs, %d failed captures", graphs ? "on" : "off", seconds,
    (int)handles[0], (int)handles[1], (int)calls, (int)captured, net.failedCaptures());
  if(failed)
    return "an error in the " + string(errors[0].empty() ? "second" : "first") + " thread: " + errors[0] + errors[1];
  if(different > 0)
    return to_string(different) + " calls differ";
  if(net.failedCaptures() > 0)
    return "captures failed (see the log above)";
  if(incomplete > 0)
    return to_string(incomplete) + " handles did not get every graph in 20 s";
  if(handles[0] < minHandles || handles[1] < minHandles)
    return "too few handles to say anything";
  return "";
}

int testChurn(const string& modelFile, const string& rowsFile, double seconds) {
  string faults[2], facts[2];
  for(int graphs = 0; graphs < 2; graphs++) {
    Net net(modelFile, rowsFile, graphs == 0);
    faults[graphs] = churn(net, graphs == 1, graphs ? seconds * 2 / 3 : seconds / 3, facts[graphs]);
  }
  string fault;
  for(int graphs = 0; graphs < 2; graphs++)
    if(!faults[graphs].empty())
      fault += string(fault.empty() ? "" : "; ") + "with graphs " + (graphs ? "on: " : "off: ") + faults[graphs];
  return verdict("churn", fault, facts[0] + "; " + facts[1]);
}

//The libraries' texts of this thread's last errors.
string lastErrors() {
  const cudaError_t cuda = cudaGetLastError();
  string text = string("cuda: ") + cudaGetErrorName(cuda);
#if CUDNN_MAJOR >= 9
  vector<char> message(4096, '\0');
  cudnnGetLastErrorString(message.data(), message.size() - 1);
  text += string(", cuDNN: ") + message.data();
#endif
  return text;
}

int testCause(Net& net, int captures) {
  const int maxBatch = 64;
  Engine off(net, false, maxBatch);
  const vector<pair<string, function<void()>>> suspects = {
    {"nothing", []() { this_thread::sleep_for(chrono::milliseconds(1)); }},
    {"a cuBLAS handle", []() {
       cublasHandle_t h;
       if(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS) (void)cublasDestroy(h);
     }},
    {"a cuDNN handle", []() {
       cudnnHandle_t h;
       if(cudnnCreate(&h) == CUDNN_STATUS_SUCCESS) (void)cudnnDestroy(h);
     }},
    {"device memory", []() { void* m; if(cudaMalloc(&m, 1 << 20) == cudaSuccess) (void)cudaFree(m); }},
    {"a stream", []() {
       cudaStream_t s;
       if(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess) (void)cudaStreamDestroy(s);
     }},
  };
  string facts;
  for(const auto& suspect: suspects) {
    const int failedBefore = net.failedCaptures();
    int calls = 0, different = 0, threw = 0, again = 0;
    string firstError;
    Engine on(net, true, maxBatch);
    atomic<bool> stop(false);
    atomic<int64_t> times(0);
    thread other([&]() {
      while(!stop) {
        suspect.second();
        times++;
      }
    });
    for(int n = 1; n <= maxBatch && on.graphs() + net.failedCaptures() - failedBefore < captures && threw < 3; n++)
      for(int use = 0; use < 5; use++) {
        const vector<float> a = off.run(n, 31 * n + use, PLAIN);
        calls++;
        try {
          if(!sameBytes(a, on.run(n, 31 * n + use, PLAIN)))
            different++;
        }
        catch(const exception& e) {
          threw++;
          if(firstError.empty())
            firstError = string(e.what()) + " [" + lastErrors() + "]";
          try {
            again += sameBytes(a, on.run(n, 31 * n + use, PLAIN)) ? 1 : 0;
          }
          catch(const exception&) {
            (void)cudaGetLastError();
          }
        }
      }
    stop = true;
    other.join();
    const string line = Global::strprintf(
      "%s (%lld times): %d graphs, %d failed captures, %d of %d calls threw, %d of them right when made again, "
      "%d calls differ", suspect.first.c_str(), (long long)times, on.graphs(), net.failedCaptures() - failedBefore, threw,
      calls, again, different);
    printf("%s%s%s\n", line.c_str(), firstError.empty() ? "" : "; the first error: ", firstError.c_str());
    fflush(stdout);
    facts += (facts.empty() ? "" : "; ") + line;
  }
  return verdict("cause", "", facts);
}

double usedMiB() {
  size_t free = 0, total = 0;
  if(cudaMemGetInfo(&free, &total) != cudaSuccess)
    throw StringError("cudaMemGetInfo failed");
  return (double)(total - free) / (1024.0 * 1024.0);
}

int testMemory(Net& net, int maxBatch) {
  vector<unique_ptr<Engine>> engines;
  string facts;
  string fault;
  const double before = usedMiB();
  for(int count: {2, 4}) {
    while((int)engines.size() < count)
      engines.push_back(make_unique<Engine>(net, true, maxBatch));
    //The first use of each size allocates its scratch buffers, the second captures its graph, and a third adds nothing.
    double used[3];
    for(int use = 0; use < 3; use++) {
      for(size_t e = engines.size() - 2; e < engines.size(); e++)
        for(int n = 1; n <= maxBatch; n++)
          engines[e]->run(n, n, PLAIN);
      used[use] = usedMiB();
    }
    int graphs = 0;
    for(const unique_ptr<Engine>& e: engines)
      graphs += e->graphs();
    if(graphs != count * maxBatch)
      fault = "graphs are missing";
    facts += Global::strprintf(
      "%s%d handles: %d graphs, the last two handles' graphs %.0f MiB (%.2f MiB each), a replay adds %.0f MiB, in all "
      "%.0f MiB",
      facts.empty() ? "" : "; ", count, graphs, used[1] - used[0], (used[1] - used[0]) / (2.0 * maxBatch),
      used[2] - used[1], used[2] - before);
  }
  const string trunk = net.missingTrunk();
  return verdict("memory", trunk.empty() ? fault : trunk, facts);
}

}  // namespace

int main(int argc, char** argv) {
  const string mode = argc >= 2 ? argv[1] : "";
  if(argc < 4 || argc > 5 || (mode != "bytes" && mode != "churn" && mode != "memory" && mode != "cause")) {
    fprintf(stderr, "usage: testcudagraphs bytes|churn|memory|cause MODEL ROWS_FILE [MAX_BATCH, churn's SECONDS or "
            "cause's CAPTURES]\n");
    return 2;
  }
  const double number = argc == 5 ? atof(argv[4]) : mode == "churn" ? 60.0 : mode == "cause" ? 100.0 : 64.0;
  if(number < 1) {
    fprintf(stderr, "the last argument is 1 or more\n");
    return 2;
  }
  int result = 1;
  try {
    Board::initHash();
    ScoreValue::initTables();
    NeuralNet::globalInitialize();
    if(mode == "churn")
      result = testChurn(argv[2], argv[3], number);
    else {
      Net net(argv[2], argv[3]);
      result = mode == "bytes" ? testBytes(net, (int)number)
        : mode == "memory" ? testMemory(net, (int)number) : testCause(net, (int)number);
    }
    NeuralNet::globalCleanup();
  }
  catch(const exception& e) {
    return verdict(mode, string("an error: ") + e.what(), "");
  }
  return result;
}
