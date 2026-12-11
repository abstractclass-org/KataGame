// KataGame fork (abscls-orqq): the CUDA backend's graphs (ForwardGraphCache in neuralnet/cudaandrocmbackend.inc) with
// the fork's own passes: the fused trunk, FP8, packed inputs, gathered policies and the aux outputs. Needs a GPU:
//
//   testcudagraphs bytes  MODEL ROWS_FILE [MAX_BATCH]
//   testcudagraphs churn  MODEL ROWS_FILE [SECONDS]
//   testcudagraphs memory MODEL ROWS_FILE [MAX_BATCH]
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
//   Passes with and without the aux outputs take turns at the end, so a graph of the wrong kind shows too. A second
//   handle without graphs gives the control: where the two differ, the backend is not deterministic. The test also
//   fails when a graph is missing.
// churn: for SECONDS (default 60), one thread builds a handle, captures graphs, compares their outputs and frees the
//   handle, again and again, while another thread builds, calibrates, uses and frees handles, as a run does when it
//   loads a network. A capture may fail there (a free waits for the device), but every output must stay the same.
// memory: the GPU memory of the graphs of batch sizes 1 to MAX_BATCH (default 64), for two handles (a run's two server
//   threads) and for four (while it holds two networks). Other programs on the GPU disturb it.
//
// The last line is the verdict: "testcudagraphs MODE: PASS ..." (exit 0) or "... FAIL ..." (exit 1).

#include <atomic>
#include <chrono>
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

#include <cuda_runtime_api.h>

#include "../../core/config_parser.h"
#include "../../core/logger.h"
#include "../../neuralnet/nneval.h"
#include "../../neuralnet/nninterface.h"

using namespace std;

//neuralnet/cudaandrocmbackend.inc
int cudaBackendNumGraphs(const ComputeHandle* handle);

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

//The network, its rows, and a context with graphs and one without.
struct Net {
  const Rows rows;
  ostringstream log;
  Logger logger;
  LoadedModel* model;
  ComputeContext* contexts[2];
  bool hasAux, hasPolicyAux;
  int beliefLen;

  Net(const string& modelFile, const string& rowsFile)
    : rows(readRows(rowsFile)), logger(nullptr, false, true, false, false),
      model(NeuralNet::loadModelFile(modelFile, ""))
  {
    logger.addOStream(log);
    const ModelDesc& desc = NeuralNet::getModelDesc(model);
    if(desc.numInputChannels != rows.channels || desc.numInputGlobalChannels != rows.globals ||
       rows.len != NNPos::MAX_BOARD_LEN || desc.numInputMetaChannels != 0)
      throw StringError("the rows are not of the network's inputs");
    for(int graphs = 0; graphs < 2; graphs++) {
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
        for(int e = 0; e < rows.channels * area; e++)
          buf.rowSpatialBuf[e] = (float)((packed[e / 32] >> (e % 32)) & 1u);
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
  for(int n = 1; n <= maxBatch; n++) {
    vector<Kind> todo = kinds;
    if(floatSizes.count(n))
      todo.insert(todo.end(), {FLOATS, FLOATS, FLOATS, PLAIN});
    wantGraphs += 1 + (net.hasAux ? 1 : 0) + (floatSizes.count(n) ? 1 : 0);
    for(size_t k = 0; k < todo.size(); k++) {
      first += 17;
      const vector<float> a = off.run(n, first, todo[k]);
      const vector<float> b = on.run(n, first, todo[k]);
      calls++;
      if(!sameBytes(a, b)) {
        if(different++ < 10)
          fprintf(stderr, "batch size %d, call %d (%s): graphs on and off differ\n",
                  n, (int)k + 1, todo[k].name().c_str());
      }
      if(k == 0 && !sameBytes(a, control.run(n, first, todo[k]))) {
        if(unstable++ < 10)
          fprintf(stderr, "batch size %d (%s): two handles without graphs differ\n", n, todo[k].name().c_str());
      }
    }
  }
  string fault;
  if(different > 0)
    fault = to_string(different) + " calls differ";
  else if(on.graphs() != wantGraphs)
    fault = "graphs are missing";
  else if(off.graphs() != 0)
    fault = "the handle without graphs holds some";
  return verdict("bytes", fault, Global::strprintf(
    "batch sizes 1 to %d, %d calls, %d graphs of %d, %d failed captures, aux outputs %s, the control differs at %d "
    "sizes",
    maxBatch, calls, on.graphs(), wantGraphs, net.failedCaptures(), net.hasAux ? "compared" : "absent in this network",
    unstable));
}

int testChurn(Net& net, double seconds) {
  const int maxBatch = 64, sizes = 16, uses = 3;
  vector<vector<float>> want;
  {
    Engine off(net, false, maxBatch);
    for(int n = 1; n <= sizes; n++)
      for(int use = 0; use < uses; use++)
        want.push_back(off.run(n, 31 * n + use, PLAIN));
  }
  const string trunk = net.missingTrunk();
  if(!trunk.empty())
    return verdict("churn", trunk, "");
  const auto start = chrono::steady_clock::now();
  auto over = [&]() { return chrono::duration<double>(chrono::steady_clock::now() - start).count() > seconds; };
  atomic<int> captured(0), different(0), handlesA(0), handlesB(0);
  atomic<bool> failed(false);
  string errors[2];
  auto guarded = [&](int who, const function<void()>& f) {
    try {
      while(!over() && !failed)
        f();
    }
    catch(const exception& e) {
      errors[who] = e.what();
      failed = true;
    }
  };
  thread a([&]() {
    guarded(0, [&]() {
      Engine on(net, true, maxBatch);
      for(int n = 1; n <= sizes; n++)
        for(int use = 0; use < uses; use++)
          if(!sameBytes(on.run(n, 31 * n + use, PLAIN), want[(size_t)(n - 1) * uses + use]))
            different++;
      captured += on.graphs();
      handlesA++;
    });
  });
  thread b([&]() {
    guarded(1, [&]() {
      Engine other(net, true, maxBatch);
      other.run(4, handlesB, PLAIN);
      handlesB++;
    });
  });
  a.join();
  b.join();
  string fault;
  if(failed)
    fault = "an error: " + errors[0] + errors[1];
  else if(different > 0)
    fault = to_string(different) + " calls differ";
  else if(handlesA == 0 || handlesB == 0 || captured == 0)
    fault = "too short to say anything";
  return verdict("churn", fault, Global::strprintf(
    "%.0f s, %d handles that captured %d graphs of %d, beside %d handles built and freed, %d failed captures", seconds,
    (int)handlesA, (int)captured, (int)handlesA * sizes, (int)handlesB, net.failedCaptures()));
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
    double used[4];
    used[0] = usedMiB();
    for(int use = 1; use <= 3; use++) {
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
      facts.empty() ? "" : "; ", count, graphs, used[2] - used[1], (used[2] - used[1]) / (2.0 * maxBatch),
      used[3] - used[2], used[3] - before);
  }
  const string trunk = net.missingTrunk();
  return verdict("memory", trunk.empty() ? fault : trunk, facts);
}

}  // namespace

int main(int argc, char** argv) {
  const string mode = argc >= 2 ? argv[1] : "";
  if(argc < 4 || argc > 5 || (mode != "bytes" && mode != "churn" && mode != "memory")) {
    fprintf(stderr, "usage: testcudagraphs bytes|churn|memory MODEL ROWS_FILE [MAX_BATCH, or churn's SECONDS]\n");
    return 2;
  }
  const double number = argc == 5 ? atof(argv[4]) : mode == "churn" ? 60.0 : 64.0;
  if(number < 1) {
    fprintf(stderr, "the last argument is 1 or more\n");
    return 2;
  }
  int result = 1;
  try {
    Board::initHash();
    ScoreValue::initTables();
    NeuralNet::globalInitialize();
    {
      Net net(argv[2], argv[3]);
      result = mode == "bytes" ? testBytes(net, (int)number)
        : mode == "churn" ? testChurn(net, number) : testMemory(net, (int)number);
    }
    NeuralNet::globalCleanup();
  }
  catch(const exception& e) {
    return verdict(mode, string("an error: ") + e.what(), "");
  }
  return result;
}
