// KataGame fork (abscls-amik, abscls-9uyl0): no search and no evaluation starts on a finished game, nor for the player
// who is not to move. Each way to start one is called here by itself, without the checks of GTP and the analysis
// engine in front of it, so that a new entry point that uses them is safe. The test holds for every game: it plays
// random legal moves, with KataGo's no-network evaluator (debugSkipNeuralNet). Run by katago runtests, before the Go
// board's tests, which a game's build does not pass.

#include "../tests/tests.h"

#include <functional>

#include "../neuralnet/nninterface.h"
#include "../program/rootviews.h"
#include "../search/asyncbot.h"
#include "../search/search.h"
#include "../tests/testsearchcommon.h"

using namespace std;
using namespace TestSearchCommon;

namespace {

struct Place {
  Board board;
  BoardHistory hist;
};

void expectRefusal(const string& name, const string& why, const function<void()>& start) {
  string got = "no refusal";
  try {
    start();
  }
  catch(const TurnRefused& e) {
    got = e.what();
  }
  if(got != why) {
    cout << name << ": \"" << got << "\" in place of \"" << why << "\"" << endl;
    testAssert(false);
  }
}

//Every start of a search or an evaluation for pla at p is refused with why, and leaves the bot's position and its tree.
void checkRefusals(AsyncBot* bot, NNEvaluator* nnEval, const Place& p, Player pla, const string& why) {
  bot->setPosition(p.hist.presumedNextMovePla, p.board, p.hist);
  Search* search = bot->getSearchStopAndWait();
  if(!p.hist.isGameFinished)
    bot->genMoveSynchronous(p.hist.presumedNextMovePla, TimeControls());
  const int64_t visits = search->getRootVisits();
  testAssert(p.hist.isGameFinished ? visits == 0 : visits > 0);

  const auto onMove = [](Loc, int, Search*) { testAssert(false); };
  const auto callback = [](const Search*) {};
  expectRefusal("Search::runWholeSearch", why, [&]() { search->runWholeSearch(pla); });
  expectRefusal("Search::runWholeSearchAndGetMove", why, [&]() { search->runWholeSearchAndGetMove(pla); });
  expectRefusal("AsyncBot::genMoveSynchronous", why, [&]() { bot->genMoveSynchronous(pla, TimeControls()); });
  expectRefusal("AsyncBot::genMoveAsync", why, [&]() { bot->genMoveAsync(pla, 0, TimeControls(), onMove); });
  expectRefusal("AsyncBot::analyzeAsync", why, [&]() { bot->analyzeAsync(pla, 1.0, 1.0, 1.0, callback); });
  expectRefusal("AsyncBot::genMoveAsyncAnalyze", why, [&]() {
    bot->genMoveAsyncAnalyze(pla, 0, TimeControls(), 1.0, onMove, 1.0, 1.0, callback);
  });
  expectRefusal("AsyncBot::genMoveSynchronousAnalyze", why, [&]() {
    bot->genMoveSynchronousAnalyze(pla, TimeControls(), 1.0, 1.0, 1.0, callback);
  });
  expectRefusal("NNEvaluator::evaluate", why, [&]() {
    NNResultBuf buf;
    nnEval->evaluate(p.board, p.hist, pla, MiscNNInputParams(), buf, true, false);
  });
  expectRefusal("RootViews::Searches", why, [&]() {
    RootViews::Searches(p.board, p.hist, pla, RootViews::cover(p.board), RootViews::Settings(), RootViews::Report());
  });
  testAssert(bot->getRootPla() == p.hist.presumedNextMovePla);
  testAssert(bot->getRootHist().moveHistory.size() == p.hist.moveHistory.size());
  testAssert(search->getRootVisits() == visits);

  //A root that holds the wrong player (Search::setPosition takes what its caller gives), for the manual interface too.
  bot->setPosition(pla, p.board, p.hist);
  expectRefusal("Search::beginSearch", why, [&]() { search->beginSearch(false); });
  expectRefusal("Search::runWholeSearch with no player", why, [&]() {
    search->runWholeSearch(nullptr, nullptr, false, TimeControls(), 1.0);
  });
  //A ponder answers nobody: it does not start.
  const auto searches = search->numSearchesBegun;
  bot->ponder();
  bot->stopAndWait();
  testAssert(search->numSearchesBegun == searches);
}

}

void Tests::runTurnRefusalTests() {
  cout << "Running turn refusal tests" << endl;
  NeuralNet::globalInitialize();
  Logger logger(nullptr, false, false, false);
  NNEvaluator* nnEval = startNNEval(
    "/dev/null", logger, "", NNPos::MAX_BOARD_LEN, NNPos::MAX_BOARD_LEN, 0, true, false, false, true, false);
  SearchParams params;
  params.maxVisits = 8;
  params.conservativePass = true;  //GTP's and the analysis engine's default
  AsyncBot* bot = new AsyncBot(params, nnEval, &logger, "turn refusal tests");

  //The start, a position in the middle, and the end of a random game.
  Place p;
  p.board = Board();
  p.hist = BoardHistory(p.board, p.board.nextPla(), Rules::getTrompTaylorish(), 0);
  vector<Place> live = {p};
  Rand rand("turn refusal tests");
  while(!p.hist.isGameFinished) {
    vector<Loc> legal;
    p.board.getLegalMoveLocs(legal);
    p.hist.makeBoardMoveAssumeLegal(p.board, legal[rand.nextUInt((uint32_t)legal.size())], p.board.nextPla(), NULL);
    if(p.hist.moveHistory.size() == 5 && !p.hist.isGameFinished)
      live.push_back(p);
  }
  testAssert(live.size() == 2);
  for(const Place& at : live) {
    const Player mover = at.hist.presumedNextMovePla;
    testAssert(at.hist.turnError(at.board, mover).empty());
    checkRefusals(bot, nnEval, at, getOpp(mover), string("it is ") + (mover == P_BLACK ? "b" : "w") + "'s turn");
  }
  checkRefusals(bot, nnEval, p, P_BLACK, "the game is over");
  checkRefusals(bot, nnEval, p, P_WHITE, "the game is over");

  //The bot still plays.
  const Place& at = live[1];
  bot->setPosition(at.hist.presumedNextMovePla, at.board, at.hist);
  const Loc loc = bot->genMoveSynchronous(at.hist.presumedNextMovePla, TimeControls());
  testAssert(at.hist.isLegal(at.board, loc, at.hist.presumedNextMovePla));

  delete bot;
  delete nnEval;
  NeuralNet::globalCleanup();
  cout << "Turn refusal tests passed: " << p.hist.moveHistory.size() << " moves of " << GameRules::NAME << endl;
}
