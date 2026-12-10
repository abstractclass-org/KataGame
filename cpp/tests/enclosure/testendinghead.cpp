//The ending head (abscls-shfz.49, GAMES.md "The ending head"): the model format, the log-softmax, the average over the
//symmetries and the search's average over the tree (Search::getAverageTreeEnding).
//
//   testendinghead [MODEL MODEL_WITHOUT_HEAD POSITIONS]
//
//Without arguments, the checks that need no network, on any build:
//  - the value head's option C (ValueHeadDesc::endingVersion), on a small value head in the text format: 0 loads with
//    no head; 1 loads a head that maps v2 to the game's NNPos::ENDING_CLASSES, and is refused for other classes and in
//    a game without them; 2 is refused. The scale of the export (applyScale8ToReduceActivations) scales its bias.
//  - NNOutput::endingLogSoftmax: the log-softmax of the logits times the scale, finite for logits of +-1000, and an
//    error for a logit that is not finite.
//With a network (a build whose game has ending classes, on a backend that computes the head: Eigen), at each position
//of POSITIONS (tests/enclosure/testpositions.h):
//  - the average over the symmetries (NNOutput's averaging constructor) is the log of the mean of the chances.
//  - a search of 1 visit gives the root's own chances, in the view of each player (the flip, GameInterface:
//    ending_class_flip, for the other).
//  - a search of 300 visits, with and without graph search: the chances at the root and below each move sum to 1.
//  - a move that ends the game gives all its weight to the class of the rules' end. The search has the first legal move
//    that ends the game as its hint (Search::setRootHintLoc), so it visits it. Some position must have one.
//  - the analysis JSON has "endingLog" at the root and at each move.
//  - MODEL_WITHOUT_HEAD gives no head: no average, and no "endingLog".

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "../../core/config_parser.h"
#include "../../core/global.h"
#include "../../core/logger.h"
#include "../../neuralnet/desc.h"
#include "../../neuralnet/nneval.h"
#include "../../search/search.h"
#include "../../search/searchnode.h"
#include "testpositions.h"

using namespace std;
using json = nlohmann::json;

static int failures = 0, checks = 0;
static void check(bool ok, const string& what) {
  checks++;
  if(ok)
    return;
  if(failures < 20)
    cout << "FAIL: " << what << endl;
  failures++;
}

static const int CLASSES = NNPos::ENDING_CLASSES;
static const double NEG_INF = -std::numeric_limits<double>::infinity();

//A value head of model version 17 in the text format: no aux outputs, no intrinsic head, option C `ending`, a trunk
//of 2 channels, v1 of 2 and v2 of 3, and with option C 1 an ending head of `classes` classes.
static string valueHeadText(int ending, int classes) {
  ostringstream o;
  auto floats = [&](int n) {
    for(int i = 0; i < n; i++)
      o << " 0.5";
    o << "\n";
  };
  o << "vh\n0\n0\n" << ending << "\n";
  o << "vh.conv1 1 1 2 2 1 1";
  floats(4);
  o << "vh.bn1 2 0.00001 1 1";
  floats(8);
  o << "vh.act1 ACTIVATION_RELU\n";
  o << "vh.linear2 6 3";
  floats(18);
  o << "vh.bias2 3";
  floats(3);
  o << "vh.act2 ACTIVATION_RELU\n";
  o << "vh.linear_valuehead 3 3";
  floats(9);
  o << "vh.bias_valuehead 3";
  floats(3);
  o << "vh.linear_miscvaluehead 3 6";
  floats(18);
  o << "vh.bias_miscvaluehead 6";
  floats(6);
  o << "vh.conv_ownership 1 1 2 1 1 1";
  floats(2);
  if(ending >= 1) {
    o << "vh.linear_ending 3 " << classes;
    floats(3 * classes);
    o << "vh.bias_ending " << classes;
    floats(classes);
  }
  return o.str();
}

static bool parses(int ending, int classes, ValueHeadDesc& desc, string& error) {
  istringstream in(valueHeadText(ending, classes));
  try {
    desc = ValueHeadDesc(in, 17, false);
    return true;
  }
  catch(const StringError& e) {
    error = e.what();
    return false;
  }
}

static void checkFormat() {
  ValueHeadDesc plain, desc;
  string error;
  check(parses(0, 0, plain, error) && plain.endingVersion == 0, "option C 0 loads with no head: " + error);
  if(CLASSES > 0) {
    check(parses(1, CLASSES, desc, error) && desc.endingVersion == 1 && desc.endingMul.inChannels == 3 &&
          desc.endingMul.outChannels == CLASSES && desc.endingBias.numChannels == CLASSES,
          "option C 1 loads the game's classes: " + error);
    check(desc.getNumParameters() - plain.getNumParameters() == 4 * CLASSES, "the head's parameters are counted");
    desc.applyScale8ToReduceActivations();
    check(desc.endingBias.weights.size() == (size_t)CLASSES && desc.endingBias.weights[0] == 0.5f * 0.125f &&
          desc.endingMul.weights[0] == 0.5f, "the export's scale scales the head's bias, not its weights");
  }
  else {
    check(!parses(1, 6, desc, error) && error.find("ending classes") != string::npos,
          "a game without ending classes refuses a model with the head: " + error);
  }
  check(!parses(1, CLASSES + 1, desc, error) && error.find("ending classes") != string::npos,
        "a head of other classes is refused: " + error);
  check(!parses(2, CLASSES, desc, error) && error.find("option C") != string::npos,
        "option C 2 is refused: " + error);
}

static void checkLogSoftmax() {
  if(CLASSES <= 0)
    return;
  float lp[NNPos::ENDING_OUTPUT_LEN];
  for(int k = 0; k < CLASSES; k++)
    lp[k] = k == 0 ? 1000.0f : k == 1 ? -1000.0f : 0.0f;
  NNOutput::endingLogSoftmax(lp, 1.0);
  double sum = 0.0;
  bool finite = true;
  for(int k = 0; k < CLASSES; k++) {
    finite = finite && std::isfinite(lp[k]) && lp[k] <= 0.0f;
    sum += exp((double)lp[k]);
  }
  check(finite && fabs(sum - 1.0) < 1e-6 && lp[0] == 0.0f && fabs(lp[1] + 2000.0) < 1e-2,
        "logits of +-1000 give finite log-chances");

  //Against the direct softmax, with the scale.
  float raw[NNPos::ENDING_OUTPUT_LEN];
  double direct[NNPos::ENDING_OUTPUT_LEN], total = 0.0;
  for(int k = 0; k < CLASSES; k++) {
    raw[k] = lp[k] = 0.3f * (k - 2) + 0.05f * k * k;
    direct[k] = exp(8.0 * raw[k]);
    total += direct[k];
  }
  NNOutput::endingLogSoftmax(lp, 8.0);
  double worst = 0.0;
  for(int k = 0; k < CLASSES; k++)
    worst = max(worst, fabs(lp[k] - log(direct[k] / total)));
  check(worst < 1e-5, "the log-softmax with the scale matches the direct one (" + Global::doubleToString(worst) + ")");

  for(float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                   -std::numeric_limits<float>::infinity()}) {
    for(int k = 0; k < CLASSES; k++)
      lp[k] = k == CLASSES - 1 ? bad : 0.0f;
    bool threw = false;
    try {
      NNOutput::endingLogSoftmax(lp, 1.0);
    }
    catch(const StringError&) {
      threw = true;
    }
    check(threw, "a logit that is not finite is an error");
  }
  if(CLASSES > 1) {
    for(int k = 0; k < CLASSES; k++)
      lp[k] = k == 0 ? std::numeric_limits<float>::max() : -std::numeric_limits<float>::max();
    bool threw = false;
    try {
      NNOutput::endingLogSoftmax(lp, 1.0);
    }
    catch(const StringError&) {
      threw = true;
    }
    check(threw, "a log-chance that overflows float is an error");
  }
}

static NNEvaluator* newEvaluator(const string& file, bool exact, Logger& logger, ConfigParser& cfg) {
  const int S = NNPos::MAX_BOARD_LEN;
  NNEvaluator* nnEval = new NNEvaluator(
    "test", file, "", &logger, 8, S, S, exact, true, 16, 4, false, "", enabled_t::False, 1, {0}, "testendinghead",
    false, 0, cfg);
  nnEval->spawnServerThreads();
  return nnEval;
}

static unique_ptr<Search> search(
  NNEvaluator* nnEval, Logger& logger, int64_t visits, bool graph, const Board& board, const BoardHistory& hist,
  Loc hint = Board::NULL_LOC
) {
  SearchParams p;
  p.maxVisits = visits;
  p.numThreads = 1;
  p.useGraphSearch = graph;
  unique_ptr<Search> s = make_unique<Search>(p, nnEval, &logger, "testendinghead");
  const Player pla = hist.presumedNextMovePla;
  s->setPosition(pla, board, hist);
  s->setRootHintLoc(hint);
  s->runWholeSearch(pla);
  return s;
}

static double probabilitySum(const vector<double>& logs) {
  double sum = 0.0;
  for(double l : logs)
    sum += exp(l);
  return sum;
}

static int terminalChecks = 0;

static void checkPosition(
  NNEvaluator* nnEval, NNEvaluator* plainEval, Logger& logger, const string& label, const Board& board,
  const BoardHistory& hist
) {
  const Player pla = hist.presumedNextMovePla, opp = getOpp(pla);

  //The average over the symmetries.
  vector<shared_ptr<NNOutput>> outputs;
  NNResultBuf buf;
  for(int s = 0; s < SymmetryHelpers::NUM_SYMMETRIES; s++) {
    MiscNNInputParams params;
    params.symmetry = s;
    Board copy(board);
    nnEval->evaluate(copy, hist, pla, params, buf, true, false);
    outputs.push_back(make_shared<NNOutput>(*buf.result));
  }
  const NNOutput average(outputs);
  double worst = 0.0;
  for(int k = 0; k < CLASSES; k++) {
    double sum = 0.0;
    for(const shared_ptr<NNOutput>& o : outputs)
      sum += exp((double)o->endingLogProbs[k]);
    worst = max(worst, fabs(exp((double)average.endingLogProbs[k]) - sum / outputs.size()));
  }
  check(outputs[0]->hasEnding && average.hasEnding && worst < 1e-7, label + ": the average over the symmetries");

  //Finite log-chances below the range of exp(double) must retain their ratios after the symmetry average.
  {
    vector<shared_ptr<NNOutput>> tiny;
    for(int i = 0; i < 2; i++) {
      tiny.push_back(make_shared<NNOutput>(*outputs[0]));
      for(int k = 0; k < CLASSES; k++)
        tiny.back()->endingLogProbs[k] = k == CLASSES - 1 ? 0.0f : -1000.0f - k - 2 * i;
    }
    const NNOutput mean(tiny);
    bool correct = mean.hasEnding;
    for(int k = 0; k < CLASSES - 1; k++) {
      const double expected = -1000.0 - k + log((1.0 + exp(-2.0)) / 2.0);
      correct = correct && std::isfinite(mean.endingLogProbs[k]) &&
                fabs(mean.endingLogProbs[k] - expected) < 1e-4;
    }
    check(correct, label + ": tiny symmetry probabilities retain finite log-chances");
  }

  //One visit: the root's own chances, in each player's view.
  {
    unique_ptr<Search> s = search(nnEval, logger, 1, false, board, hist);
    const NNOutput* root = s->rootNode->getNNOutput();
    vector<double> mine, theirs;
    check(root != NULL && s->getAverageTreeEnding(pla, s->rootNode, Board::NULL_LOC, mine) &&
          s->getAverageTreeEnding(opp, s->rootNode, Board::NULL_LOC, theirs), label + ": an average at one visit");
    double diff = 0.0;
    for(int k = 0; k < CLASSES && root != NULL && (int)mine.size() == CLASSES && (int)theirs.size() == CLASSES; k++) {
      diff = max(diff, fabs(mine[k] - root->endingLogProbs[k]));
      diff = max(diff, fabs(theirs[k] - root->endingLogProbs[GameInterface::endingClassFlip<GameEncoding>(k)]));
    }
    check(diff < 1e-6, label + ": one visit gives the root's own chances, flipped for the other player (" +
          Global::doubleToString(diff) + ")");
  }

  //300 visits: the sums, the moves that end the game, the analysis JSON. A legal move that ends the game is the
  //search's hint, which it visits almost as often as its most visited move: a network's policy alone may leave it out.
  Loc ending = Board::NULL_LOC;
  vector<int> legal;
  GameRules::legal_actions(board.pos, legal);
  for(const int a : legal) {
    Board after(board);
    BoardHistory afterHist(hist);
    afterHist.makeBoardMoveAssumeLegal(after, Board::moveLocOfAction(a), pla, NULL);
    if(afterHist.isGameFinished) {
      ending = Board::moveLocOfAction(a);
      break;
    }
  }
  for(bool graph : {false, true}) {
    const string where = label + (graph ? " (graph)" : "");
    unique_ptr<Search> s = search(nnEval, logger, 300, graph, board, hist, ending);
    vector<double> logs;
    check(s->getAverageTreeEnding(pla, s->rootNode, Board::NULL_LOC, logs) && fabs(probabilitySum(logs) - 1.0) < 1e-6,
          where + ": the root's chances sum to 1");
    const SearchNode* root = s->rootNode;
    ConstSearchNodeChildrenReference children = root->getChildren();
    for(int i = 0; i < children.getCapacity(); i++) {
      const SearchNode* child = children[i].getIfAllocated();
      if(child == NULL)
        break;
      const Loc move = children[i].getMoveLoc();
      const string at = where + " " + Location::toString(move, board);
      check(s->getAverageTreeEnding(pla, child, move, logs) && fabs(probabilitySum(logs) - 1.0) < 1e-6,
            at + ": the chances below the move sum to 1");
      Board after(board);
      BoardHistory afterHist(hist);
      afterHist.makeBoardMoveAssumeLegal(after, move, pla, NULL);
      if(afterHist.isGameFinished) {
        const int c = GameInterface::endingClass<GameEncoding>(afterHist.rulesEnd, Board::indexOfPlayer(pla));
        bool oneHot = c >= 0 && c < CLASSES && (int)logs.size() == CLASSES;
        for(int k = 0; oneHot && k < CLASSES; k++)
          oneHot = k == c ? logs[k] == 0.0 : logs[k] == NEG_INF;
        check(oneHot, at + ": a move that ends the game gives its class " + Global::intToString(c));
        vector<double> other;
        check(s->getAverageTreeEnding(opp, child, move, other) && c >= 0 &&
              other[GameInterface::endingClassFlip<GameEncoding>(c)] == 0.0, at + ": the other player's view");
        terminalChecks++;
      }
    }
    json analysis;
    check(s->getAnalysisJson(P_BLACK, 5, false, false, false, false, false, false, false, true, analysis, true),
          where + ": the analysis");
    const json& rootInfo = analysis["rootInfo"];
    bool all = rootInfo.contains("endingLog") && rootInfo["endingLog"].size() == (size_t)CLASSES;
    for(const json& m : analysis["moveInfos"])
      all = all && m.contains("endingLog") && m["endingLog"].size() == (size_t)CLASSES;
    check(all, where + ": the analysis has endingLog at the root and at each move");
  }

  //Without the head.
  {
    unique_ptr<Search> s = search(plainEval, logger, 50, false, board, hist);
    vector<double> logs;
    json analysis;
    s->getAnalysisJson(P_BLACK, 5, false, false, false, false, false, false, false, true, analysis, true);
    check(!s->getAverageTreeEnding(pla, s->rootNode, Board::NULL_LOC, logs) &&
          !analysis["rootInfo"].contains("endingLog"), label + ": a model without the head gives no average");
  }
}

int main(int argc, char** argv) {
  if(argc != 1 && argc != 4) {
    fprintf(stderr, "usage: testendinghead [MODEL MODEL_WITHOUT_HEAD POSITIONS]\n");
    return 2;
  }
  Board::initHash();
  ScoreValue::initTables();
  checkFormat();
  checkLogSoftmax();
  int positions = 0;
  if(argc == 4) {
    if(CLASSES <= 0) {
      fprintf(stderr, "the build's game has no ending classes\n");
      return 2;
    }
    NeuralNet::globalInitialize();
    map<string, string> kvs = {{"cudaUseNHWC", "true"}};
    ConfigParser cfg(kvs);
    Logger logger(nullptr, false, true, false, false);
    bool exact = NNPos::fillsNNBoard(Board::DEFAULT_X_SIZE, Board::DEFAULT_Y_SIZE);
    {
      ifstream sizes(argv[3]);
      string label;
      Board board;
      BoardHistory hist;
      while(nextTestPosition(sizes, label, board, hist))
        exact = exact && NNPos::fillsNNBoard(board.x_size, board.y_size);
    }
    NNEvaluator* nnEval = newEvaluator(argv[1], exact, logger, cfg);
    NNEvaluator* plainEval = newEvaluator(argv[2], exact, logger, cfg);
    if(!nnEval->computesEndingHead() || plainEval->computesEndingHead()) {
      fprintf(stderr, "MODEL must have the ending head on a backend that computes it, MODEL_WITHOUT_HEAD not\n");
      return 2;
    }
    ifstream in(argv[3]);
    string label;
    Board board;
    BoardHistory hist;
    while(nextTestPosition(in, label, board, hist)) {
      checkPosition(nnEval, plainEval, logger, label, board, hist);
      positions++;
    }
    check(positions > 0, "the file has positions");
    check(terminalChecks > 0, "some position has a move that ends the game, in the tree");
    delete nnEval;
    delete plainEval;
    NeuralNet::globalCleanup();
  }
  printf("testendinghead: %d checks, %d positions, %d moves that end the game, %d failures\n", checks, positions,
         terminalChecks, failures);
  return failures == 0 ? 0 : 1;
}
