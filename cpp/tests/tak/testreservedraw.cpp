// Tak (abscls-shfz.54): self-play's draw of Black's starting stones (GameRules::draw_start, the setting
// blackStonesShortRelProbs) through KataGame's front, in Tak's build:
//
//   testreservedraw SELFPLAY_CONFIG
//
// - The config's new games (play.cpp's GameInitializer, after Setup::initializeSession has read Tak's settings from the
//   config): on each of its boards, the share of each count of stones short against the setting's, within the binomial
//   interval that leaves out 1e-7 on each side, as testkomi checks the komi's draws. Black's capstones and White's
//   pieces stay standard. The draw is independent of the komi: on each board, the share of each count of stones short
//   among the games of each komi mean, and among the games of a komi of 1.5 flats or more from the mean, against the
//   setting's. The draws' counts are printed.
// - The random numbers: GameInitializer's new games, draw for draw, against KataGo's order of the random numbers (the
//   size, the rules, the game's draw, then the komi), as testkomi's stream: with the setting's default, the game's
//   draw takes no random number, as in a game that draws nothing; with a draw, it takes one.
// - Invalid shares are refused when the config loads. A fork or a start from a position keeps its reserves while
//   the draw is enabled, including a standard empty position.
//
// It names Tak, so it builds against Tak's build only, from katagame/cpp in WSL:
//   TESTS=tak/testreservedraw bash tests/enclosure/build.sh BUILD_DIR OUT_DIR
//   OUT_DIR/testreservedraw configs/training/selfplay_tak.cfg
// Its exit code is 0 when every check holds.

#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "../../core/config_parser.h"
#include "../../core/logger.h"
#include "../../core/rand.h"
#include "../../game/boardhistory.h"
#include "../../program/play.h"
#include "../../program/playutils.h"
#include "../../program/setup.h"
#include "../../search/searchparams.h"

using namespace std;

namespace {

int failures = 0;

void check(bool ok, const string& what) {
  if(!ok) {
    fprintf(stderr, "FAIL: %s\n", what.c_str());
    failures++;
  }
}

// testkomi's interval: the counts of n draws of probability p that at most 1e-7 of the draws are below, and at most
// 1e-7 above.
pair<int, int> binomialInterval(int n, double p) {
  if(p <= 0.0 || p >= 1.0)
    return p <= 0.0 ? make_pair(0, 0) : make_pair(n, n);
  const double tail = 1e-7, odds = p / (1.0 - p);
  const int mode = (int)min((double)n, floor((n + 1.0) * p));
  const double atMode = exp(lgamma(n + 1.0) - lgamma(mode + 1.0) - lgamma(n - mode + 1.0) + mode * log(p) +
                            (n - mode) * log1p(-p));
  int lo = mode, hi = mode;
  for(double share = atMode; hi < n; hi++) {
    share *= (double)(n - hi) / (hi + 1) * odds;
    const double next = (double)(n - hi - 1) / (hi + 2) * odds;
    if(next < 1.0 && share / (1.0 - next) <= tail)
      break;
  }
  for(double share = atMode; lo > 0; lo--) {
    share *= (double)lo / (n - lo + 1) / odds;
    const double next = (double)(lo - 1) / (n - lo + 2) / odds;
    if(next < 1.0 && share / (1.0 - next) <= tail)
      break;
  }
  return make_pair(lo, hi);
}

string checkCount(int count, int n, double share, const string& what) {
  const pair<int, int> in = binomialInterval(n, share);
  check(count >= in.first && count <= in.second,
        what + ": " + to_string(count) + " of " + to_string(n) + ", expected " + to_string(in.first) + " to " +
          to_string(in.second));
  return to_string(count) + " [" + to_string(in.first) + ", " + to_string(in.second) + "]";
}

struct Drawn {
  Board board;
  double komi = 0.0;
  ExtraBlackAndKomi extra;
};

Drawn drawGame(GameInitializer& gameInit, const InitialPosition* fork, const Sgf::PositionSample* start) {
  Drawn drawn;
  Player pla;
  BoardHistory hist;
  SearchParams params;
  OtherGameProperties otherGameProps;
  gameInit.createGame(drawn.board, pla, hist, drawn.extra, params, fork, PlaySettings(), otherGameProps, start,
                      BoardHistoryModes());
  drawn.komi = hist.rules.komi;
  return drawn;
}

// The setting's shares: entry k of blackStonesShortRelProbs over their sum.
vector<double> settingShares() {
  vector<double> shares = tak::black_stones_short;
  double sum = 0.0;
  for(double w : shares)
    sum += w;
  for(double& w : shares)
    w /= sum;
  return shares;
}

int stonesShort(const tak::Position& p) { return tak::STONES[p.size] - p.startStones[1]; }

void checkConfigDraws(ConfigParser& cfg) {
  const vector<double> shares = settingShares();
  check(shares.size() == 3 && shares[0] == 0.8 && fabs(shares[1] - 0.1) < 1e-12 && fabs(shares[2] - 0.1) < 1e-12,
        "the config's setting gives 80%, 10% and 10%");
  Logger logger(nullptr, false, false, false, false);
  GameInitializer gameInit(cfg, logger, "testreservedraw config");
  const int n = 200000;
  // By size: the games of each count short, and of each count short at each komi mean, and far from the mean.
  map<int, vector<int>> counts, far;
  map<int, map<double, vector<int>>> byMean;
  map<int, int> games, farGames;
  map<int, map<double, int>> meanGames;
  bool others = true;
  for(int i = 0; i < n; i++) {
    const Drawn d = drawGame(gameInit, NULL, NULL);
    const tak::Position& p = d.board.pos;
    const int k = stonesShort(p);
    if(k < 0 || k >= (int)shares.size()) {
      check(false, "a draw of 0 to " + to_string(shares.size() - 1) + " stones short: " + to_string(k));
      continue;
    }
    others = others && p.stones[1] == p.startStones[1] && p.startStones[0] == tak::STONES[p.size] &&
             p.stones[0] == tak::STONES[p.size] && p.startCapstones[0] == tak::CAPSTONES[p.size] &&
             p.startCapstones[1] == tak::CAPSTONES[p.size] && p.capstones[0] == p.startCapstones[0] &&
             p.capstones[1] == p.startCapstones[1] && p.ply == 0;
    const int size = p.size;
    counts[size].resize(shares.size());
    counts[size][k]++;
    games[size]++;
    const double mean = d.extra.komiMean;
    byMean[size][mean].resize(shares.size());
    byMean[size][mean][k]++;
    meanGames[size][mean]++;
    if(fabs(d.komi - mean) >= 1.5) {
      far[size].resize(shares.size());
      far[size][k]++;
      farGames[size]++;
    }
  }
  check(others, "the draw changes Black's stones alone");
  for(const auto& [size, count] : counts) {
    printf("%d x %d, %d new games:", size, size, games[size]);
    for(size_t k = 0; k < shares.size(); k++)
      printf(" %d short %s", (int)k,
             checkCount(count[k], games[size], shares[k],
                        to_string(k) + " stones short on " + to_string(size) + " x " + to_string(size)).c_str());
    printf("\n");
    for(const auto& [mean, ofMean] : byMean[size]) {
      printf("  at the komi mean %g, %d games:", mean, meanGames[size][mean]);
      for(size_t k = 0; k < shares.size(); k++)
        printf(" %d short %s", (int)k,
               checkCount(ofMean[k], meanGames[size][mean], shares[k],
                          to_string(k) + " stones short at the komi mean " + to_string(mean) + " on " +
                            to_string(size) + " x " + to_string(size)).c_str());
      printf("\n");
    }
    if(farGames[size] > 0) {
      printf("  at a komi 1.5 flats or more from its mean, %d games:", farGames[size]);
      for(size_t k = 0; k < shares.size(); k++)
        printf(" %d short %s", (int)k,
               checkCount(far[size][k], farGames[size], shares[k],
                          to_string(k) + " stones short far from the mean on " + to_string(size) + " x " +
                            to_string(size)).c_str());
      printf("\n");
    }
  }
}

// KataGo's order of a new game's random numbers, as testkomi's checkStream takes them: the size, the 5 rules, the
// game's draw when it makes one (withDraw), then the komi. A config of one komi mean, so that the mean takes none.
void checkStream(bool withDraw) {
  istringstream in("koRules = SIMPLE\nscoringRules = AREA\ntaxRules = NONE\nmultiStoneSuicideLegals = false\n"
                   "hasButtons = false\nbSizes = 5,6\nbSizeRelProbs = 1,1\nkomiMean = 2\nkomiStdev = 1\n"
                   "komiBigStdevProb = 0.2\nkomiBigStdev = 2\nkomiBiggerStdevProb = 0.05\nkomiBiggerStdev = 5\n"
                   "komiAllowIntegerProb = 0.5\n");
  ConfigParser cfg(in);
  Logger logger(nullptr, false, false, false, false);
  GameInitializer gameInit(cfg, logger, "testreservedraw stream");
  Rand rand("testreservedraw stream");
  const int sizes[2] = {5, 6};
  const vector<double> sizeProbs = {0.5, 0.5};
  int differ = 0, drawn = 0;
  for(int i = 0; i < 4000; i++) {
    const int size = sizes[rand.nextUInt(sizeProbs.data(), sizeProbs.size())];
    for(int rule = 0; rule < 5; rule++)
      rand.nextUInt(1);
    Board board(size, size);
    if(withDraw) {
      GameRules::Position start = board.pos;
      GameInterface::drawStart<GameRules>(start, [&rand]() { return rand.nextUInt64(); });
      board.setPosition(start);
    }
    BoardHistory hist(board, P_BLACK, Rules(), 0);
    const ExtraBlackAndKomi extra =
      PlayUtils::chooseExtraBlackAndKomi(2.0f, 1.0f, 0.5, 0.0, 0, 0.2, 2.0f, 0.05, 5.0f, board, rand);
    PlayUtils::setKomiWithNoise(extra, hist, rand);
    const Drawn game = drawGame(gameInit, NULL, NULL);
    drawn += stonesShort(game.board.pos) > 0;
    if(!(game.board.x_size == size && game.board.pos_hash == board.pos_hash && game.komi == hist.rules.komi))
      differ++;
  }
  check(differ == 0, string("the random numbers of a new game in KataGo's order, ") +
                       (withDraw ? "with one for the game's draw" : "with none for the game's draw at the default") +
                       ": " + to_string(differ) + " games differ");
  check(withDraw == (drawn > 0), "the games of Black short: " + to_string(drawn));
  printf("the random numbers of 4000 new games in KataGo's order, %s: %d games differ, %d with Black short\n",
         withDraw ? "with the draw's" : "at the default, with none for the draw", differ, drawn);
}

void checkConfigErrors() {
  for(const char* value : {"1", "1,1", "1,1,1,1", "1,-1,1", "0,0,0", "1e308,1e308,1e308"}) {
    istringstream in(string("blackStonesShortRelProbs = ") + value + "\n");
    ConfigParser cfg(in);
    bool refused = false;
    try {
      Setup::initializeSession(cfg);
    } catch(const IOError& error) {
      refused = string(error.what()).find("blackStonesShortRelProbs") != string::npos;
    }
    check(refused, string("invalid shares are refused when the config loads: ") + value);
  }
}

// A fork or a start from a position keeps its reserves even when new games draw Black two stones short.
void checkForksAndStarts() {
  istringstream in("koRules = SIMPLE\nscoringRules = AREA\ntaxRules = NONE\nmultiStoneSuicideLegals = false\n"
                   "hasButtons = false\nbSizes = 6\nbSizeRelProbs = 1\nkomiMean = 2\n");
  ConfigParser cfg(in);
  Logger logger(nullptr, false, false, false, false);
  GameInitializer gameInit(cfg, logger, "testreservedraw forks");
  string why;
  for(const char* text : {"x6/x6/x2,1,x3/x6/x3,2,x2/x6 1 3 0 Flats2=28",
                         "x6/x6/x6/x6/x6/x6 1 1 0 Flats2=29", "x6/x6/x6/x6/x6/x6 1 1 0"}) {
    tak::Position p;
    check(GameRules::parse_position(text, p, why), why);
    Board board(6, 6);
    board.setPosition(p);
    const BoardHistory hist(board, P_BLACK, Rules(), 0);
    const InitialPosition fork(board, hist, P_BLACK, true, false, false, 1.0);
    Sgf::PositionSample start;
    start.board = board;
    start.nextPla = P_BLACK;
    start.initialTurnNumber = p.ply;
    start.hintLoc = Board::NULL_LOC;
    start.weight = 1.0;
    for(int i = 0; i < 200; i++) {
      const Drawn forked = drawGame(gameInit, &fork, NULL);
      const Drawn started = drawGame(gameInit, NULL, &start);
      for(const Drawn* d : {&forked, &started})
        check(GameRules::position_text(d->board.pos) == GameRules::position_text(p) &&
                d->board.pos.stones[0] == p.stones[0] && d->board.pos.stones[1] == p.stones[1] &&
                d->board.pos.capstones[0] == p.capstones[0] && d->board.pos.capstones[1] == p.capstones[1],
              string(d == &forked ? "a fork" : "a start from a position") + " keeps its reserves: " + text);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if(argc != 2) {
    fprintf(stderr, "usage: testreservedraw SELFPLAY_CONFIG\n");
    return 2;
  }
  Board::initHash();
  checkConfigErrors();
  string why;
  check(GameRules::set_setting("blackStonesShortRelProbs", "1,0,0", why), why);
  checkStream(false);
  check(GameRules::set_setting("blackStonesShortRelProbs", "8,1,1", why), why);
  checkStream(true);
  check(GameRules::set_setting("blackStonesShortRelProbs", "0,0,1", why), why);
  checkForksAndStarts();
  ConfigParser cfg(argv[1]);
  Setup::initializeSession(cfg);
  checkConfigDraws(cfg);
  if(failures > 0) {
    fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  printf("testreservedraw: all checks pass\n");
  return 0;
}
