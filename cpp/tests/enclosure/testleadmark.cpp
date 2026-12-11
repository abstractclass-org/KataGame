//The mark of a trained lead (abscls-shfz.51, GAMES.md "The model file's game"): the model header's option G.
//
//   testleadmark MODEL MODEL_V14
//
//MODEL is an exported network (model.bin, not compressed) of version 15 or later, MODEL_V14 one of version 14, whose
//header has no options (the export of a config of version 14 with -export-14-as-15 off). Any build whose game they are.
//The loader refuses a network with no regular channels (b1c6nbt's config). b6c96 has some.
//  - MODEL with option G 0 loads without the mark, with 1 loads with it, and with 2, -1 or a word is refused.
//  - The mark goes with a moved description, and a file without it clears the mark of the description it replaces.
//  - MODEL_V14 loads without the mark, also over a description that has it.
//  - NNEvaluator::modelMarksLeadTrained gives the file's mark, and false without a network (debugSkipNeuralNet).

#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>

#include "../../core/config_parser.h"
#include "../../core/global.h"
#include "../../core/logger.h"
#include "../../neuralnet/desc.h"
#include "../../neuralnet/nneval.h"

using namespace std;

static int failures = 0, checks = 0;
static void check(bool ok, const string& what) {
  checks++;
  if(ok)
    return;
  cout << "FAIL: " << what << endl;
  failures++;
}

//The header's lines before option G: python/tests/test_game_module.py, OPTION_H - 1.
static const int OPTION_G = 17;

static string readFile(const string& path) {
  ifstream in(path, ios::binary);
  if(!in)
    throw StringError("cannot read " + path);
  return string(istreambuf_iterator<char>(in), istreambuf_iterator<char>());
}

static string withOptionG(const string& model, const string& value) {
  size_t start = 0;
  for(int i = 0; i < OPTION_G; i++)
    start = model.find('\n', start) + 1;
  return model.substr(0, start) + value + model.substr(model.find('\n', start));
}

static bool loads(const string& bytes, ModelDesc& desc, string& error) {
  error.clear();
  istringstream in(bytes);
  try {
    desc = ModelDesc(in, "", true);
    return true;
  }
  catch(const StringError& e) {
    error = e.what();
    return false;
  }
}

static bool evaluatorMark(const string& file, bool skipNeuralNet, Logger& logger, ConfigParser& cfg) {
  const int S = NNPos::MAX_BOARD_LEN;
  NNEvaluator nnEval(
    "test", file, "", &logger, 8, S, S, false, true, 4, 2, skipNeuralNet, "", enabled_t::False, 1, {0}, "testleadmark",
    false, 0, cfg);
  return nnEval.modelMarksLeadTrained();
}

int main(int argc, char** argv) {
  if(argc != 3) {
    fprintf(stderr, "usage: testleadmark MODEL MODEL_V14\n");
    return 2;
  }
  Board::initHash();
  ScoreValue::initTables();
  const string model = readFile(argv[1]), old = readFile(argv[2]);
  const string marked = withOptionG(model, "1");
  ModelDesc desc, other;
  string error;
  check(!desc.modelMarksLeadTrained, "a new description has no mark");
  //Each load before its check: the order in which a call evaluates its arguments is the compiler's.
  bool ok = loads(withOptionG(model, "0"), desc, error);
  check(ok && !desc.modelMarksLeadTrained, "0 loads without the mark: " + error);
  ok = loads(marked, desc, error);
  check(ok && desc.modelMarksLeadTrained, "1 loads with the mark: " + error);
  other = std::move(desc);
  check(other.modelMarksLeadTrained, "a moved description keeps the mark");
  for(const char* bad : {"2", "-1", "lead"}) {
    ok = loads(withOptionG(model, bad), desc, error);
    check(!ok, string("option G ") + bad + " is refused");
    check(string(bad) == "lead" || error.find("option G") != string::npos, "the refusal names option G: " + error);
  }
  ok = loads(old, other, error);
  check(ok && other.modelVersion == 14 && !other.modelMarksLeadTrained,
        "a file of version 14 loads without the mark: " + error);
  ok = loads(marked, other, error) && other.modelMarksLeadTrained && loads(model, other, error);
  check(ok && !other.modelMarksLeadTrained, "a file without the mark clears the one before: " + error);

  NeuralNet::globalInitialize();
  {
    map<string, string> kvs;
    ConfigParser cfg(kvs);
    Logger logger(nullptr, false, true, false, false);
    const string markedFile = string(argv[1]) + ".marked.bin";
    ofstream(markedFile, ios::binary) << marked;
    check(evaluatorMark(markedFile, false, logger, cfg), "the evaluator gives the file's mark");
    check(!evaluatorMark(argv[1], false, logger, cfg), "the evaluator of a file with 0 has no mark");
    check(!evaluatorMark(markedFile, true, logger, cfg), "an evaluator without a network has no mark");
    remove(markedFile.c_str());
  }
  NeuralNet::globalCleanup();
  printf("testleadmark: %d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
