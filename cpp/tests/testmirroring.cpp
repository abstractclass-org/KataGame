// KataGame fork (abscls-y88wv): Go's anti-mirror code (search/searchmirror.cpp) stays off in a search whose parameters
// turn it on. A pass is its own mirror, so players who pass in turn look like mirroring ones. The code then reads the
// policy and the ownership outside their arrays. The configs and GTP refuse antiMirror (Setup::checkAntiMirror), so
// only a parameter that code sets reaches the condition in Search::updateMirroring. The test holds for every game that
// has a pass, with KataGo's no-network evaluator (debugSkipNeuralNet). In a game without one it checks nothing, and
// its last line says so. Run by katago runtests.

#include "../tests/tests.h"

#include "../neuralnet/nninterface.h"
#include "../search/search.h"
#include "../tests/testsearchcommon.h"

using namespace std;
using namespace TestSearchCommon;

void Tests::runMirroringTests() {
  cout << "Running mirroring tests" << endl;
  Board board;
  BoardHistory hist(board, board.nextPla(), Rules::getTrompTaylorish(), 0);
  //A replayed game may hold a pass where the search plays none (GameInterface::replayTolerates).
  if(!hist.isLegalTolerant(board, Board::PASS_LOC, board.nextPla())) {
    cout << "Mirroring tests: nothing to check, " << GameRules::NAME << " has no pass" << endl;
    return;
  }

  NeuralNet::globalInitialize();
  Logger logger(nullptr, false, false, false);
  NNEvaluator* nnEval = startNNEval(
    "/dev/null", logger, "", NNPos::MAX_BOARD_LEN, NNPos::MAX_BOARD_LEN, 0, true, false, false, true, false);
  SearchParams params;
  params.maxVisits = 8;
  params.antiMirror = true;
  Search* search = new Search(params, nnEval, &logger, "mirroring tests");

  //Search::updateMirroring takes the opponent for a mirroring one when their mirrored moves are at least 7 more than
  //half of their moves: from 14 passes of a player on. In a game of a fixed length the passes can end the game
  //(Enclosure's forfeit the turn's edges, so the 61st ends it), but not before the 28 that the code needs.
  const int maxPasses = 84;
  const int minPasses = 40;
  int numPasses = 0;
  while(numPasses < maxPasses && !hist.isGameFinished) {
    const Player pla = board.nextPla();
    search->setPosition(pla, board, hist);
    search->runWholeSearch(pla);
    testAssert(search->getRootVisits() > 0);
    testAssert(search->mirroringPla == C_EMPTY);
    testAssert(hist.makeBoardMoveTolerant(board, Board::PASS_LOC, pla));
    numPasses++;
  }
  testAssert(numPasses >= minPasses);

  delete search;
  delete nnEval;
  NeuralNet::globalCleanup();
  cout << "Mirroring tests passed: " << numPasses << " passes of " << GameRules::NAME << endl;
}
