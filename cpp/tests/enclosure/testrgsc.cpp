// Enclosure fork (owner, 2026-10-04): RGSC's pieces (program/rgsc.h) on hand-worked cases.
//
//   testrgsc SCRATCH_DIR
//
// Eq. 2 on a short game; a game's outcome; the position key's order independence; the buffer's fill,
// replace-the-lowest, skip-known and EMA rules, and a restart's state that leaves at the move cap; the cap of a
// state's draws (rgscMaxDraws); a game's candidate and the moves left in its game (rgscMinMovesLeft), and without
// them the choice of the paper's order as before, on random games; the floor for tree candidates; sampling
// frequencies against the paper's R^(1/tau) / sum; the start probability; and the save/load round trip
// (SCRATCH_DIR/rgsc_buffer.txt), with each state's origin and AZdb member and side, and older files without them.

#include <cmath>
#include <cstdio>
#include <map>

#include "../../program/rgsc.h"

using namespace std;

static int failures = 0;
static void check(bool ok, const string& what) {
  if(!ok) {
    fprintf(stderr, "FAIL %s\n", what.c_str());
    failures++;
  }
}
static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

int main(int argc, char** argv) {
  if(argc != 2) {
    fprintf(stderr, "usage: testrgsc SCRATCH_DIR\n");
    return 2;
  }
  Board::initHash();

  // Eq. 2: values (white's view) 0.5, -0.2, 0.9; white won (z = 1). Squared errors 0.25, 1.44, 0.01.
  {
    vector<float> r = Rgsc::regretsOfGame({0.5f, -0.2f, 0.9f}, 1.0);
    check(r.size() == 3, "regrets: one per turn");
    check(near(r[2], 0.01, 1e-6), "regret at the last turn: its own error");
    check(near(r[1], (1.44 + 0.01) / 2, 1e-6), "regret at turn 1: mean of turns 1-2");
    check(near(r[0], (0.25 + 1.44 + 0.01) / 3, 1e-6), "regret at turn 0: mean of all");
    vector<float> d = Rgsc::regretsOfGame({0.0f, 0.0f}, 0.0);
    check(d[0] == 0.0f && d[1] == 0.0f, "a no-result game with zero values has zero regret");
  }

  // The outcome of a game: White's return, 0 for a draw, also as a no result, and none for a game at the move cap,
  // whatever its history's winner (abscls-shfz.7).
  {
    BoardHistory end;
    end.isGameFinished = true;
    const struct { Player winner; bool noResult; double outcome; } ends[] = {
      {P_WHITE, false, 1.0}, {P_BLACK, false, -1.0}, {C_EMPTY, false, 0.0}, {C_EMPTY, true, 0.0}};
    for(const auto& e : ends) {
      end.winner = e.winner;
      end.isNoResult = e.noResult;
      const std::optional<double> z = Rgsc::gameOutcome(end, false);
      check(z.has_value() && *z == e.outcome, "the outcome of a game that its rules ended");
      check(!Rgsc::gameOutcome(end, true).has_value(), "no outcome of a game at the move cap");
    }
    check(!Rgsc::gameOutcome(BoardHistory(), true).has_value(), "no outcome of an unfinished game at the move cap");
  }

  // The swing regret (2026-10-11), the same values and outcome, gamma 0.5, scale 2: the steps to the next value (the
  // outcome after the last move) are -0.7, 1.1, 0.1, squared 0.49, 1.21, 0.01.
  {
    vector<float> s = Rgsc::swingsOfGame({0.5f, -0.2f, 0.9f}, 1.0, 0.5, 2.0, 4.0);
    check(s.size() == 3, "swings: one per turn");
    check(near(s[2], 2.0 * 0.01, 1e-6), "swing at the last turn: the step to the outcome");
    check(near(s[1], 2.0 * (1.21 + 0.5 * 0.01) / 1.5, 1e-6), "swing at turn 1: the discounted mean of its steps");
    check(near(s[0], 2.0 * (0.49 + 0.5 * 1.21 + 0.25 * 0.01) / 1.75, 1e-6), "swing at turn 0: every step, discounted");
    vector<float> capped = Rgsc::swingsOfGame({0.5f, -0.2f, 0.9f}, 1.0, 0.5, 10.0, 4.0);
    check(capped[1] == 4.0f && near(capped[2], 0.1, 1e-6), "swing is capped (8.1 -> 4), the rest is not");
    vector<float> flat = Rgsc::swingsOfGame({1.0f, 1.0f, 1.0f}, 1.0, 0.9, 50.0, 4.0);
    check(flat[0] == 0.0f && flat[2] == 0.0f, "a value that never moves has zero swing");
  }

  // Keys: the same moves in another order give the same key; another player or move does not.
  {
    vector<Move> a = {Move(100, P_BLACK), Move(200, P_BLACK), Move(300, P_WHITE)};
    vector<Move> b = {Move(200, P_BLACK), Move(100, P_BLACK), Move(300, P_WHITE)};
    vector<Move> c = {Move(100, P_WHITE), Move(200, P_BLACK), Move(300, P_WHITE)};
    check(Rgsc::keyOf(a, 3) == Rgsc::keyOf(b, 3), "key ignores the order");
    check(Rgsc::keyOf(a, 3) != Rgsc::keyOf(c, 3), "key sees the player");
    check(Rgsc::keyOf(a, 2) != Rgsc::keyOf(a, 3), "key sees the prefix length");
  }

  Rgsc::Settings settings;
  settings.enabled = true;
  settings.bufferFile = string(argv[1]) + "/rgsc_buffer.txt";
  settings.bufferSize = 3;
  settings.startProb = 1.0;
  settings.temperature = 0.1;
  settings.emaAlpha = 0.5;
  auto movesOf = [](int i) { return vector<Move>{Move((Loc)(100 + i), P_BLACK), Move((Loc)(200 + i), P_BLACK)}; };
  auto keyOfI = [&](int i) { vector<Move> m = movesOf(i); return Rgsc::keyOf(m, m.size()); };

  // Fill, replace the lowest only when beaten, skip a known state, EMA.
  Rgsc::Buffer buffer(settings);
  buffer.offer(keyOfI(1), 0.5, movesOf(1));
  buffer.offer(keyOfI(2), 0.3, movesOf(2));
  check(buffer.floorRegret() == 0.0, "floor is 0 while the buffer has room");
  buffer.offer(keyOfI(3), 0.8, movesOf(3));
  check(buffer.size() == 3, "fills to its size");
  check(near(buffer.floorRegret(), 0.3, 1e-12), "floor is the lowest once full");
  buffer.offer(keyOfI(4), 0.2, movesOf(4));
  check(!buffer.contains(keyOfI(4)) && buffer.contains(keyOfI(2)), "a lower candidate does not enter a full buffer");
  buffer.offer(keyOfI(5), 0.6, movesOf(5));
  check(buffer.contains(keyOfI(5)) && !buffer.contains(keyOfI(2)), "a higher candidate replaces the lowest");
  buffer.offer(keyOfI(1), 9.0, movesOf(1));
  check(buffer.size() == 3 && near(buffer.floorRegret(), 0.5, 1e-12), "a known state is skipped, not updated");
  check(buffer.updateAfterRestart(keyOfI(3), 0.2), "EMA update finds the state");
  check(!buffer.updateAfterRestart(keyOfI(2), 0.2), "EMA update reports a state that left");
  // Now: 1 -> 0.5, 3 -> 0.5 * 0.8 + 0.5 * 0.2 = 0.5, 5 -> 0.6.

  // After a restart (abscls-shfz.7): a game that its rules ended keeps its state and moves its regret, and a game at
  // the move cap (no outcome, so no regret) drops its state, so that the state is not drawn again. The regret of the
  // game is as self-play gives it (rgscAfterGame): gameOutcome, then Eq. 2.
  {
    Rgsc::Settings capSettings = settings;
    capSettings.bufferFile = string(argv[1]) + "/rgsc_cap_buffer.txt";
    Rgsc::Buffer atCap(capSettings);
    atCap.offer(keyOfI(1), 0.9, movesOf(1));
    atCap.offer(keyOfI(2), 0.7, movesOf(2));
    atCap.offer(keyOfI(3), 0.8, movesOf(3));
    auto regretOfGame = [](bool hitTurnLimit, Player winner) {
      BoardHistory hist;
      hist.isGameFinished = !hitTurnLimit;
      hist.winner = winner;
      const std::optional<double> outcome = Rgsc::gameOutcome(hist, hitTurnLimit);
      std::optional<double> regret;
      if(outcome.has_value())
        regret = Rgsc::regretsOfGame({0.0f, 0.5f}, *outcome)[0];
      return regret;
    };
    const std::optional<double> finished = regretOfGame(false, P_WHITE);
    const std::optional<double> capped = regretOfGame(true, C_EMPTY);
    check(finished.has_value() && !capped.has_value(), "the regret of a finished game, and none of a game at the cap");
    check(atCap.updateAfterRestart(keyOfI(2), finished), "a finished game's state is in the buffer");
    Rand rand("testrgsc cap");
    Rgsc::Entry e;
    for(int i = 0; i < 200; i++)
      if(atCap.sample(rand, e) && e.key == keyOfI(2))
        check(near(e.regret, 0.5 * 0.7 + 0.5 * *finished, 1e-6), "a finished game moves its state's regret");
    check(atCap.size() == 3 && atCap.contains(keyOfI(2)), "a finished game keeps its state");
    check(atCap.updateAfterRestart(keyOfI(1), capped), "a game at the cap drops its state");
    check(atCap.size() == 2 && !atCap.contains(keyOfI(1)), "a game at the cap: its state left the buffer");
    check(atCap.contains(keyOfI(2)) && atCap.contains(keyOfI(3)), "a game at the cap leaves the other states");
    check(!atCap.updateAfterRestart(keyOfI(1), capped), "a game at the cap whose state had left already");
    for(int i = 0; i < 200; i++)
      check(atCap.sample(rand, e) && e.key != keyOfI(1), "a dropped state is not drawn");
    check(atCap.summary().find("games at the move cap 0, states dropped for one 1") != string::npos,
          "the summary counts the dropped states");
    check(atCap.updateAfterRestart(keyOfI(3), capped), "the state of another game at the cap");
    check(atCap.contains(keyOfI(2)) && atCap.size() == 1, "only the state of the finished game is left");
    atCap.countGameAtCap();
    check(atCap.summary().find("games at the move cap 1, states dropped for one 2") != string::npos,
          "the summary counts both");
  }

  // KataGame fork (abscls-4821): a cap of each state's draws, rgscMaxDraws (a named departure). Without the key, or
  // with 0, the paper's rule: a state stays however often it is drawn. With K, a state leaves the buffer at its K-th
  // draw (the draw still gives it), and a state loaded with K draws or more leaves at its next one. The other states
  // stay. At tau 0.1 the state of regret 1 takes the draws (1 against 0.2^10 and 0.1^10).
  {
    auto settingsOf = [&](const string& file, const string& maxDraws) {
      std::map<string, string> kvs = {{"rgscEnabled", "true"}, {"rgscBufferFile", string(argv[1]) + "/" + file},
                                      {"rgscBufferSize", "3"}, {"rgscStartProb", "1.0"}};
      if(!maxDraws.empty())
        kvs["rgscMaxDraws"] = maxDraws;
      ConfigParser cfg(kvs);
      return Rgsc::Settings::load(cfg);
    };
    auto fill = [&](Rgsc::Buffer& b) {
      b.offer(keyOfI(1), 1.0, movesOf(1));
      b.offer(keyOfI(2), 0.2, movesOf(2));
      b.offer(keyOfI(3), 0.1, movesOf(3));
    };
    Rand rand("testrgsc max draws");
    Rgsc::Entry e;
    for(const string& none : {string(""), string("0")}) {
      Rgsc::Buffer paper(settingsOf("rgsc_paper_buffer.txt", none));
      fill(paper);
      int drawsOf1 = 0;
      for(int i = 0; i < 300; i++)
        drawsOf1 += paper.sample(rand, e) && e.key == keyOfI(1);
      check(drawsOf1 > 290 && paper.contains(keyOfI(1)) && paper.size() == 3,
            "rgscMaxDraws " + (none.empty() ? string("absent") : none) + ": the drawn state stays (the paper)");
      check(paper.summary().find("draw cap") == string::npos, "no cap: the summary is as before");
    }

    Rgsc::Buffer capped(settingsOf("rgsc_capped_buffer.txt", "3"));
    fill(capped);
    for(int i = 0; i < 2; i++)
      check(capped.sample(rand, e) && e.key == keyOfI(1) && e.sampleCount == i + 1, "the state of regret 1 is drawn");
    check(capped.contains(keyOfI(1)), "a state stays before its last draw");
    check(capped.sample(rand, e) && e.key == keyOfI(1) && e.sampleCount == 3, "its third draw still gives it");
    check(!capped.contains(keyOfI(1)) && capped.size() == 2, "it leaves the buffer at its third draw");
    check(capped.contains(keyOfI(2)) && capped.contains(keyOfI(3)), "the other states stay");
    check(!capped.updateAfterRestart(keyOfI(1), 0.5), "its restart finds no state for the EMA");
    for(int i = 0; i < 3; i++)
      check(capped.sample(rand, e) && e.key == keyOfI(2), "then the state of regret 0.2 is drawn, 3 times");
    check(capped.size() == 1 && capped.contains(keyOfI(3)), "it left at its third draw too");
    check(capped.summary().find("states that left at the draw cap 2") != string::npos,
          "the summary counts the states that left at the cap");
    capped.offer(keyOfI(1), 1.0, movesOf(1));
    check(capped.contains(keyOfI(1)) && capped.size() == 2, "a state that left may enter again as a new candidate");

    // A state saved with more draws than the cap leaves at its next draw after the load.
    Rgsc::Buffer before(settingsOf("rgsc_drawn_buffer.txt", ""));
    fill(before);
    for(int i = 0; i < 5; i++)
      before.sample(rand, e);
    check(e.key == keyOfI(1) && e.sampleCount == 5, "five draws of the state of regret 1, without a cap");
    before.save();
    Rgsc::Buffer loaded(settingsOf("rgsc_drawn_buffer.txt", "3"));
    loaded.load();
    check(loaded.contains(keyOfI(1)) && loaded.size() == 3, "the load keeps a state past the cap");
    check(loaded.sample(rand, e) && e.key == keyOfI(1) && e.sampleCount == 6, "its next draw gives it");
    check(!loaded.contains(keyOfI(1)) && loaded.size() == 2, "and it leaves at that draw");

    bool refused = false;
    try {
      settingsOf("rgsc_negative_buffer.txt", "-1");
    }
    catch(const StringError&) {
      refused = true;
    }
    check(refused, "rgscMaxDraws is 0 (no cap) or more");
  }

  // KataGame fork (abscls-wmf1): a game's candidate needs moves left in its game, rgscMinMovesLeft (a named
  // departure). A game of 5 moves: the played positions of turns 1 to 4 (turn 0's position is the empty board) have
  // 4, 3, 2 and 1 moves left, and the tree state ranks 0.9 with 1 move left. By the paper's order the position of
  // turn 4 (0.95) beats the tree state, and nothing else does. Without the key, or with 0: that position, as before.
  // With 2: the tree state and turn 4 are passed over, and the next by the paper's order is turn 2's position (0.6).
  {
    auto settingsOf = [&](const string& file, const string& minMovesLeft) {
      std::map<string, string> kvs = {{"rgscEnabled", "true"}, {"rgscBufferFile", string(argv[1]) + "/" + file},
                                      {"rgscBufferSize", "10"}, {"rgscStartProb", "1.0"}};
      if(!minMovesLeft.empty())
        kvs["rgscMinMovesLeft"] = minMovesLeft;
      ConfigParser cfg(kvs);
      return Rgsc::Settings::load(cfg);
    };
    auto gameOf = [&](int treeMovesLeft) {
      Rgsc::Candidates c;
      c.treeFound = true;
      c.treeRanking = 0.9f;
      c.treeRegret = 0.5;
      c.treeMovesLeft = treeMovesLeft;
      c.start = 0;
      c.rankingByTurn = {0.1f, 0.3f, 0.6f, 0.4f, 0.95f};
      c.regretByTurn = {0.11f, 0.31f, 0.61f, 0.41f, 0.951f};
      for(int k = 0; k < 5; k++)
        c.keys.push_back(keyOfI(10 + k));
      c.movesLeftByTurn = {5, 4, 3, 2, 1};
      return c;
    };
    auto isPlayed = [](const Rgsc::Choice& c, size_t length, double regret) {
      return c.found && c.length == length && near(c.regret, regret, 1e-6);
    };
    for(const string& none : {string(""), string("0")}) {
      Rgsc::Buffer paper(settingsOf("rgsc_moves_left_paper.txt", none));
      const string what = "rgscMinMovesLeft " + (none.empty() ? string("absent") : none);
      check(paper.minMovesLeft() == 0, what + ": no least number of moves left");
      check(isPlayed(paper.choose(gameOf(1)), 4, 0.951), what + ": the late position that ranks first (the paper)");
      Rgsc::Candidates noMoves = gameOf(1);
      noMoves.movesLeftByTurn.clear();
      check(isPlayed(paper.choose(noMoves), 4, 0.951), what + ": the moves left are not needed");
      Rgsc::Candidates treeFirst = gameOf(1);
      treeFirst.rankingByTurn[4] = 0.5f;
      const Rgsc::Choice tree = paper.choose(treeFirst);
      check(tree.found && tree.length == 0 && near(tree.regret, 0.5, 1e-12),
            what + ": the late tree state (the paper)");
      check(paper.summary().find("moves left") == string::npos, what + ": the summary is as before");
    }

    Rgsc::Buffer late(settingsOf("rgsc_moves_left.txt", "2"));
    check(late.minMovesLeft() == 2, "rgscMinMovesLeft 2 is read");
    check(isPlayed(late.choose(gameOf(1)), 2, 0.61), "with 2: the late tree state and position are passed over");
    const Rgsc::Choice tree = late.choose(gameOf(3));
    check(tree.found && tree.length == 0 && near(tree.regret, 0.5, 1e-12),
          "with 2: a tree state with 3 moves left is taken, the late position passed over");
    Rgsc::Candidates inBuffer = gameOf(1);
    late.offer(keyOfI(12), 0.7, movesOf(12));
    check(isPlayed(late.choose(inBuffer), 3, 0.41), "with 2: a state in the buffer is still skipped");
    Rgsc::Candidates tooShort = gameOf(1);
    tooShort.movesLeftByTurn = {1, 1, 1, 1, 0};
    check(!late.choose(tooShort).found, "with 2: a game with no state that has 2 moves left offers none");
    Rgsc::Candidates allEnough = gameOf(1);
    allEnough.rankingByTurn[4] = 0.5f;
    allEnough.treeMovesLeft = 2;
    const Rgsc::Choice exact = late.choose(allEnough);
    check(exact.found && exact.length == 0, "with 2: a state with exactly 2 moves left is taken");
    check(late.summary().find("games whose candidate had fewer than 2 moves left 4") != string::npos,
          "the summary counts the games whose candidate was passed over");

    // Random games against a copy of rgscOfferCandidate's loop before abscls-wmf1 (selfplay.cpp; tracker->found(),
    // ranking() and the tree's regret given): rankings with ties, -inf and NaN, a start at the empty board or later, a
    // tree state found or not with any ranking, and keys in the buffer. Without the key or with 0, Buffer::choose
    // chooses what that loop chose: the same position (or the tree state) and regret, so the same entry. With 3 it
    // chooses what that loop chooses when the tree state and each position with fewer than 3 moves left are skipped,
    // and it counts the games whose choice by the paper's order it passed over.
    {
      auto before = [](const Rgsc::Buffer& b, bool found, float best, double treeRegret, size_t start,
                       const vector<float>& rankingByTurn, const vector<float>& regretByTurn,
                       const vector<uint64_t>& keys) {
        double regret = found ? treeRegret : 0.0;
        size_t played = 0;  //the length of the played position chosen, 0 for the tracker's state
        for(size_t k = regretByTurn.size(); k-- > 0; ) {
          const size_t length = start + k;  //the position the move of turn k was searched in
          const float ranking = rankingByTurn[k];
          if(length == 0 || !(ranking > best))
            continue;
          if(b.contains(keys[k]))
            continue;
          found = true;
          best = ranking;
          regret = regretByTurn[k];
          played = length;
        }
        return Rgsc::Choice{found, played, regret};
      };
      auto same = [](const Rgsc::Choice& a, const Rgsc::Choice& b) {
        return a.found == b.found && (!a.found || (a.length == b.length && a.regret == b.regret));
      };
      Rgsc::Buffer absent(settingsOf("rgsc_choose_absent.txt", "")), zero(settingsOf("rgsc_choose_zero.txt", "0"));
      Rgsc::Buffer three(settingsOf("rgsc_choose_three.txt", "3"));
      for(Rgsc::Buffer* b : {&absent, &zero, &three})
        for(int i = 0; i < 10; i++)
          b->offer(keyOfI(500 + i), 0.5, movesOf(500 + i));  //keys 500 to 509 in the buffer, 510 to 519 not
      const float inf = numeric_limits<float>::infinity(), nan = numeric_limits<float>::quiet_NaN();
      const float rankings[8] = {-inf, 0.1f, 0.2f, 0.3f, 0.5f, 0.5f, 0.9f, nan};
      Rand rand("testrgsc choose");
      int differ[2] = {0, 0}, refusedLate = 0, tookTree = 0, tookPlayed = 0, passed = 0;
      for(int game = 0; game < 20000; game++) {
        Rgsc::Candidates c;
        c.treeFound = rand.nextBool(0.7);
        c.treeRanking = rankings[rand.nextUInt(8)];
        c.treeRegret = rand.nextDouble();
        c.treeMovesLeft = (int)rand.nextUInt(6);
        c.start = rand.nextUInt(3);
        const size_t n = rand.nextUInt(13);
        for(size_t k = 0; k < n; k++) {
          c.rankingByTurn.push_back(rankings[rand.nextUInt(8)]);
          c.regretByTurn.push_back((float)rand.nextDouble());
          c.keys.push_back(keyOfI(500 + (int)rand.nextUInt(20)));
          c.movesLeftByTurn.push_back((int)rand.nextUInt(6));
        }
        const Rgsc::Choice paper =
          before(absent, c.treeFound, c.treeRanking, c.treeRegret, c.start, c.rankingByTurn, c.regretByTurn, c.keys);
        differ[0] += !same(absent.choose(c), paper);
        differ[1] += !same(zero.choose(c), paper);
        tookTree += paper.found && paper.length == 0;
        tookPlayed += paper.found && paper.length > 0;
        // With 3: the tree state and the late positions skipped (a NaN ranking never beats the bar).
        const bool treeLate = c.treeFound && c.treeMovesLeft < 3;
        vector<float> ranking = c.rankingByTurn;
        for(size_t k = 0; k < n; k++)
          if(c.movesLeftByTurn[k] < 3)
            ranking[k] = nan;
        const Rgsc::Choice kept = before(three, c.treeFound && !treeLate, treeLate ? -inf : c.treeRanking,
                                         c.treeRegret, c.start, ranking, c.regretByTurn, c.keys);
        passed += !same(three.choose(c), kept);
        refusedLate += paper.found && !(kept.found && kept.length == paper.length);
      }
      check(differ[0] == 0 && differ[1] == 0, "without rgscMinMovesLeft, or with 0: the choice as before (" +
            to_string(differ[0]) + " and " + to_string(differ[1]) + " of 20000 differ)");
      check(tookTree > 1000 && tookPlayed > 1000, "the random games choose tree states and played positions");
      check(passed == 0, "with 3: the choice of the loop with the late states skipped (" + to_string(passed) +
            " of 20000 differ)");
      check(refusedLate > 1000 && three.summary().find("games whose candidate had fewer than 3 moves left " +
            to_string(refusedLate) + ";") != string::npos, "with 3: the games whose choice was passed over, counted");
      check(absent.summary().find("moves left") == string::npos && zero.summary().find("moves left") == string::npos,
            "without rgscMinMovesLeft, or with 0: the summary as before");
    }

    bool refused = false;
    try {
      settingsOf("rgsc_moves_left_negative.txt", "-1");
    }
    catch(const StringError&) {
      refused = true;
    }
    check(refused, "rgscMinMovesLeft is 0 (any) or more");
  }

  // Sampling: P ~ R^(1/tau) = R^10: weights 0.5^10, 0.5^10, 0.6^10.
  {
    Rand rand("testrgsc");
    map<uint64_t, int> counts;
    const int n = 200000;
    for(int i = 0; i < n; i++) {
      Rgsc::Entry e;
      check(buffer.maybeSample(rand, e), "start probability 1 always samples");
      counts[e.key]++;
    }
    double w5 = pow(0.6, 10), w05 = pow(0.5, 10), total = w5 + 2 * w05;
    double p5 = (double)counts[keyOfI(5)] / n, p1 = (double)counts[keyOfI(1)] / n;
    check(near(p5, w5 / total, 0.01), "sampling frequency of the 0.6 state: " + to_string(p5) + " vs " + to_string(w5 / total));
    check(near(p1, w05 / total, 0.01), "sampling frequency of a 0.5 state: " + to_string(p1) + " vs " + to_string(w05 / total));
    Rgsc::Settings never = settings;
    never.startProb = 0.0;
    Rgsc::Buffer other(never);
    other.offer(keyOfI(1), 1.0, movesOf(1));
    Rgsc::Entry e;
    check(!other.maybeSample(rand, e), "start probability 0 never samples");
  }

  // Warm-up count and save/load.
  {
    check(buffer.countFinishedGame() == 0 && buffer.countFinishedGame() == 1, "finished games count up");
    buffer.save();
    Rgsc::Buffer loaded(settings);
    loaded.load();
    check(loaded.size() == 3, "load gets every state");
    check(loaded.contains(keyOfI(1)) && loaded.contains(keyOfI(3)) && loaded.contains(keyOfI(5)), "load gets the same states");
    check(near(loaded.floorRegret(), 0.5, 1e-6), "load gets the regrets");
    check(loaded.countFinishedGame() == 2, "load gets the finished-game count");
  }

  // The swing buffer (2026-10-11): its settings, draws only when full, and each state's origin through a save and
  // a load; a file saved before the origins loads with the origin unknown.
  {
    Rgsc::Settings both = settings;
    both.startProb = 0.2;
    both.swingStartProb = 0.4;
    both.swingBufferFile = string(argv[1]) + "/rgsc_swing_buffer.txt";
    Rgsc::Settings sw = both.forSwingBuffer();
    check(sw.bufferFile == both.swingBufferFile && sw.startProb == 0.4 && sw.warmupGames == 0 && sw.sampleOnlyWhenFull,
          "the swing buffer's settings: its file and probability, no warm-up, draws only when full");
    Rgsc::Buffer swing(sw, "RGSC swing");
    Rand rand("testrgsc swing");
    Rgsc::Entry e;
    swing.offer(keyOfI(1), 0.5, movesOf(1), Rgsc::ORIGIN_TREE);
    swing.offer(keyOfI(2), 0.7, movesOf(2), Rgsc::ORIGIN_PLAYED);
    check(!swing.sample(rand, e), "the swing buffer does not draw while it has room");
    swing.offer(keyOfI(3), 0.9, movesOf(3), Rgsc::ORIGIN_PLAYED);
    check(swing.sample(rand, e), "the swing buffer draws once full");
    swing.save();
    Rgsc::Buffer loaded(sw, "RGSC swing");
    loaded.load();
    map<uint64_t, int> origins;
    for(int i = 0; i < 2000; i++) {
      check(loaded.sample(rand, e), "a loaded full buffer draws");
      origins[e.key] = e.origin;
    }
    check(origins[keyOfI(1)] == Rgsc::ORIGIN_TREE && origins[keyOfI(2)] == Rgsc::ORIGIN_PLAYED &&
          origins[keyOfI(3)] == Rgsc::ORIGIN_PLAYED, "the origins survive a save and a load");
    check(loaded.summary().find("from search trees 1, played 2") != string::npos, "the summary counts the origins");

    Rgsc::Settings old = settings;
    old.bufferFile = string(argv[1]) + "/rgsc_buffer_old.txt";
    FILE* f = fopen(old.bufferFile.c_str(), "w");
    fprintf(f, "gamesFinished 7\nentry 0.5 3 2 101 1 201 1\n");
    fclose(f);
    Rgsc::Buffer oldBuffer(old);
    oldBuffer.load();
    check(oldBuffer.size() == 1 && oldBuffer.contains(keyOfI(1)), "an old file loads");
    check(oldBuffer.maybeSample(rand, e) && e.origin == Rgsc::ORIGIN_UNKNOWN && e.moves.size() == 2,
          "an old entry's origin is unknown and its moves intact");
    check(e.member == Rgsc::PRODUCER_UNKNOWN && e.side == Rgsc::PRODUCER_UNKNOWN,
          "an old entry's member and side are unknown");
  }

  // KataGame fork (2026-10-29): each state's AZdb member and side (Entry::member, Entry::side: the search that produced
  // it) through a save and a load; a file saved before them, with origins, loads with both unknown.
  {
    Rgsc::Settings tagged = settings;
    tagged.bufferFile = string(argv[1]) + "/rgsc_buffer_members.txt";
    Rgsc::Buffer taggedBuffer(tagged);
    const int memberOf[3] = {2, 4, Rgsc::PRODUCER_UNKNOWN}, sideOf[3] = {0, 1, Rgsc::PRODUCER_UNKNOWN};
    for(int i = 1; i <= 3; i++) {
      Rgsc::Entry entry;
      entry.key = keyOfI(i);
      entry.regret = 0.5;
      entry.moves = movesOf(i);
      entry.origin = i == 1 ? Rgsc::ORIGIN_TREE : Rgsc::ORIGIN_PLAYED;
      entry.member = memberOf[i - 1];
      entry.side = sideOf[i - 1];
      taggedBuffer.offer(entry);
    }
    taggedBuffer.save();
    Rgsc::Buffer loaded(tagged);
    loaded.load();
    Rand rand("testrgsc members");
    map<uint64_t, pair<int, int>> tags;
    Rgsc::Entry e;
    for(int i = 0; i < 2000; i++) {
      check(loaded.sample(rand, e), "a loaded buffer of tagged states draws");
      tags[e.key] = {e.member, e.side};
    }
    bool same = tags.size() == 3;
    for(int i = 1; i <= 3; i++)
      same = same && tags[keyOfI(i)] == make_pair(memberOf[i - 1], sideOf[i - 1]);
    check(same, "the members and sides survive a save and a load");
    check(loaded.summary().find("by member unknown:1 2:1 4:1") != string::npos, "the summary counts the members");

    Rgsc::Settings old = settings;
    old.bufferFile = string(argv[1]) + "/rgsc_buffer_old_origins.txt";
    FILE* f = fopen(old.bufferFile.c_str(), "w");
    fprintf(f, "gamesFinished 7\nentry 0.5 3 2 101 1 201 1 2\n");
    fclose(f);
    Rgsc::Buffer oldBuffer(old);
    oldBuffer.load();
    check(oldBuffer.size() == 1 && oldBuffer.sample(rand, e) && e.origin == Rgsc::ORIGIN_PLAYED &&
            e.member == Rgsc::PRODUCER_UNKNOWN && e.side == Rgsc::PRODUCER_UNKNOWN,
          "an entry with its origin and no member loads, with the member and side unknown");
  }

  printf("%s (%d failures)\n", failures == 0 ? "all RGSC checks passed" : "RGSC checks FAILED", failures);
  return failures == 0 ? 0 : 1;
}
