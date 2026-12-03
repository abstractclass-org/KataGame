//KataGame fork (abscls-ump8): self-play's hint positions from a file (program/humanstarts.h, a file of hints: KataGo's
//hintPosesDir in the form of the starts from people's positions) and their hint's turn (program/play.cpp), on a build
//of a game that gives its whole state as a text (GameInterface::stateText: Blueprints).
//
//   testhintstarts SELFPLAY_CONFIG MODEL GAMES [OVERRIDES] [--file FILE]
//
//The config takes OVERRIDES (key=value,..., as -override-config; the game's settings such as viewOrientation too), then
//one search thread, no reduced visits and no asymmetric playouts. MODEL "/dev/null" is KataGo's evaluator without a
//network (random policy and values). The test plays 20 random games of the legal actions from the game's start, with
//the game's draws at its start, and writes a file of hints from them: a state after each 3rd action that does not wait
//for the next action of its move, its turn number, a random legal action other than a pass as its hint, and the weight
//1 or 3 in turn. The checks:
//- The settings: hintStartProb with its file, the file's key read with the hints off, a share above 1 refused, and the
//  two files' shares together above 1 refused.
//- The load: every good line once, in the file's order, with its state, its hint and its weight. It rejects a line
//  without a hint, a hint that names no action, a pass, a weight of 0, and a file of starts' header (the format of
//  starts without hints). It leaves out a state with a hint that it has already, and keeps a state with another hint.
//- The hint at a start (HumanStarts::hintAtStart): for each state, its hint, and each draw of the game's start (each
//  value that the draw can take, 0 to 5), the start's hint plays what the file's hint plays: the child of the start by
//  the start's hint (in its view) has the text of the child of the file's state by the file's hint, with the same draw
//  at its start. With views, every hint has a view that holds it. Without views, a hint in a view is refused.
//- The draws: 200 draws per unit of weight, by the weights (each state's count within 6 standard deviations of its
//  mean), each with its hint.
//- Self-play: GAMES games, each from a drawn hint (as selfplay.cpp passes an exact start, rootViews as the config
//  says), as self-play plays them (play.cpp's GameRunner, no forks). Each game has the mode of a hint position
//  (FinishedGameData::MODE_HINTPOS) and one line of the hint's turn in the log, at the game's first action: the hint's
//  extra search at its turn only. That turn's search has 4 times maxVisits visits, and each later full search
//  maxVisits (cheap ones fewer). The hint has visits near the most visited move's (KataGo's forced visits: the hint's
//  weight at least 80% of the most visited move's, here its visits + 1 at least 0.8 of the most's, less 1). The first
//  turn's policy target is its search's, and it trains: the hint's entry in the turn's target is the log's, the sum
//  too, and the turn's weight before KataGo's random rounding is above 0 (the rounding can then drop the row, as it
//  can drop any turn's). Its value target is the next turn's (KataGo's: the forced visits bias the
//  hint's turn's value). A hint in a view of its own is played in that view (the move's view, FinishedGameData's
//  moveViews), and its line names it.
//With --file FILE (a file of the engine repository's games/blueprints/tools/hint_miner.py), every line of FILE must
//load under the settings given (a run's viewOrientation), and the self-play games draw their hints from FILE: a dry
//self-play of a run's file, with MODEL a run's network (the config's maxMovesPerGame can cut the games short).
//The test prints the measures of the hint's turns: the hint's share of the root's visits and of the policy target,
//the turn's weight before the rounding, and the number of turns that write their row.
//Exit code 0 when every check holds.

#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../../core/config_parser.h"
#include "../../core/logger.h"
#include "../../core/rand.h"
#include "../../dataio/trainingwrite.h"
#include "../../external/nlohmann_json/json.hpp"
#include "../../neuralnet/nneval.h"
#include "../../program/humanstarts.h"
#include "../../program/play.h"
#include "../../program/playsettings.h"
#include "../../program/rootviews.h"
#include "../../program/setup.h"

using namespace std;

static int failures = 0;
static void check(bool ok, const string& what) {
  if(!ok) {
    if(failures < 30)
      fprintf(stderr, "FAIL %s\n", what.c_str());
    failures++;
  }
}

static HumanStarts::Settings settingsOf(const map<string, string>& kvs, bool& refused) {
  ConfigParser cfg(kvs);
  refused = false;
  HumanStarts::Settings s;
  try {
    s = HumanStarts::Settings::load(cfg);
  }
  catch(const StringError&) {
    refused = true;
  }
  return s;
}

static string hintLine(const string& state, int64_t turn, const string& hint, double weight) {
  nlohmann::json j;
  j["state"] = state;
  j["turn"] = turn;
  j["hint"] = hint;
  j["weight"] = weight;
  j["game"] = "test";
  return j.dump();
}

//The game's draw at a start with the value v (GameInterface::drawStart), on p.
static void drawWith(GameRules::Position& p, uint64_t v) {
  GameInterface::drawStart<GameRules>(p, [v]() { return v; });
}

//The text of the child of board by loc, in view.
static string childText(const Board& board, const string& view, Loc loc) {
  Board b(board);
  string why;
  const bool suc = RootViews::setBoardView(b, view, why);
  testAssert(suc);
  b.playMoveAssumeLegal(loc, b.nextPla());
  return GameInterface::stateText<GameRules>(b.pos);
}

//The value of a field "key=value" of a line of the hint's turn.
static string field(const string& line, const string& key) {
  const size_t at = line.find(" " + key + "=");
  if(at == string::npos)
    return "";
  const size_t from = at + key.size() + 2;
  const size_t to = line.find(' ', from);
  return line.substr(from, to == string::npos ? string::npos : to - from);
}

int main(int argc, char** argv) {
  if(argc < 4) {
    fprintf(stderr, "usage: testhintstarts SELFPLAY_CONFIG MODEL GAMES [OVERRIDES] [--file FILE]\n");
    return 2;
  }
  const int numGames = atoi(argv[3]);
  string overrides, file;
  for(int i = 4; i < argc; i++) {
    const string arg = argv[i];
    if(arg == "--file" && i + 1 < argc)
      file = argv[++i];
    else
      overrides = arg;
  }
  Board::initHash();
  ScoreValue::initTables();
  ConfigParser cfg(argv[1]);
  if(overrides != "")
    cfg.overrideKeys(ConfigParser::parseCommaSeparated(overrides));
  cfg.overrideKeys(map<string, string>{{"reduceVisits", "false"}, {"numSearchThreads", "1"},
                                       {"normalAsymmetricPlayoutProb", "0"}, {"handicapAsymmetricPlayoutProb", "0"}});
  ostringstream logText;
  Logger logger(nullptr, false, false, false, false);
  logger.addOStream(logText);
  const SearchParams baseParams = Setup::loadSingleParams(cfg, Setup::SETUP_FOR_OTHER);
  const PlaySettings playSettings = PlaySettings::loadForSelfplay(cfg, false);
  GameRunner* gameRunner = new GameRunner(cfg, "testhintstarts games", playSettings, logger);
  Setup::initializeSession(cfg);  //the game's settings (viewOrientation) before any position
  if(!Rgsc::keepsStates()) {
    bool refused;
    settingsOf({{"hintStartProb", "0.1"}, {"hintStartsFile", "x"}}, refused);
    check(refused, "a game without a state's text refuses a share of hints above 0");
    printf("%s: the game gives no state's text (%d failures)\n", failures == 0 ? "defaults checked" : "FAILED",
           failures);
    return failures == 0 ? 0 : 1;
  }

  // The settings.
  {
    bool refused;
    HumanStarts::Settings s = settingsOf({}, refused);
    check(!refused && !s.hintsEnabled() && s.hintProb == 0.0 && s.hintFile.empty(), "no hints without hintStartProb");
    s = settingsOf({{"hintStartProb", "0.05"}, {"hintStartsFile", "/x/hints.jsonl"}}, refused);
    check(!refused && s.hintsEnabled() && s.hintProb == 0.05 && s.hintFile == "/x/hints.jsonl",
          "a share with its file");
    s = settingsOf({{"hintStartProb", "0"}, {"hintStartsFile", "/x/hints.jsonl"}}, refused);
    check(!refused && !s.hintsEnabled() && s.hintFile == "/x/hints.jsonl", "the file's key read with the hints off");
    settingsOf({{"hintStartProb", "0.1"}}, refused);
    check(refused, "a share without its file is refused");
    settingsOf({{"hintStartProb", "1.5"}, {"hintStartsFile", "x"}}, refused);
    check(refused, "a share above 1 is refused");
    settingsOf({{"hintStartProb", "0.6"}, {"hintStartsFile", "x"}, {"humanStartProb", "0.5"}, {"humanStartsFile", "y"}},
               refused);
    check(refused, "the two files' shares together above 1 are refused");
  }

  // The file of hints from random games.
  Rand rand("testhintstarts");
  vector<string> texts, hintTexts;
  vector<double> weights;
  ostringstream out;
  out << "{\"format\":\"hint-starts\",\"version\":1,\"source\":\"testhintstarts\"}\n";
  vector<Loc> legal;
  for(int g = 0; g < 20; g++) {
    Board board;
    GameRules::Position start = board.pos;
    GameInterface::drawStart<GameRules>(start, [&rand]() { return rand.nextUInt64(); });
    board.setPosition(start);
    for(int64_t turn = 0; !board.isGameOver(); turn++) {
      board.getLegalMoveLocs(legal);
      vector<Loc> actions;
      for(Loc loc : legal)
        if(loc != Board::PASS_LOC)
          actions.push_back(loc);
      if(turn > 0 && turn % 3 == 0 && !GameInterface::continuesMove<GameRules>(board.pos) && !actions.empty()) {
        const string text = GameInterface::stateText<GameRules>(board.pos);
        const Loc hint = actions[rand.nextUInt((uint32_t)actions.size())];
        const double weight = texts.size() % 2 == 0 ? 1.0 : 3.0;
        texts.push_back(text);
        hintTexts.push_back(Location::toString(hint, board));
        weights.push_back(weight);
        out << hintLine(text, turn, hintTexts.back(), weight) << "\n";
      }
      if(legal.empty())
        break;
      board.playMoveAssumeLegal(legal[rand.nextUInt((uint32_t)legal.size())], board.nextPla());
    }
  }
  check(texts.size() >= 20, "the random games give at least 20 states");
  // A state with another hint is kept; the lines that the load rejects or leaves out.
  {
    Board b;
    GameRules::Position p;
    string why;
    GameInterface::parseState<GameRules>(texts[0], p, why);
    b.setPosition(p);
    b.getLegalMoveLocs(legal);
    for(Loc loc : legal) {
      const string text = Location::toString(loc, b);
      if(loc != Board::PASS_LOC && text != hintTexts[0]) {
        texts.push_back(texts[0]);
        hintTexts.push_back(text);
        weights.push_back(1.0);
        out << hintLine(texts[0], 3, text, 1.0) << "\n";
        break;
      }
    }
  }
  nlohmann::json noHint;
  noHint["state"] = texts[1];
  noHint["turn"] = 3;
  out << noHint.dump() << "\n";
  out << hintLine(texts[2], 3, "no action", 1.0) << "\n";
  out << hintLine(texts[3], 3, "pass", 1.0) << "\n";
  out << hintLine(texts[4], 3, hintTexts[4], 0.0) << "\n";
  out << hintLine(texts[5], 3, hintTexts[5], 2.0) << "\n";  // a duplicate: the state with its hint
  const string text = out.str();

  HumanStarts::Starts hints(true);
  {
    istringstream in(text);
    hints.read(in);
  }
  const vector<Rgsc::Entry>& states = hints.states();
  check(states.size() == texts.size(), "every good line is kept once: " + Global::uint64ToString(states.size()) +
        " of " + Global::uint64ToString(texts.size()));
  check(hints.rejected() == 4, "the 4 bad lines are rejected: " + Global::int64ToString(hints.rejected()));
  check(hints.duplicates() == 1, "the duplicate is left out");
  for(size_t i = 0; i < states.size() && i < texts.size(); i++) {
    check(states[i].state == texts[i], "line " + Global::uint64ToString(i) + " keeps its state");
    Board b;
    GameRules::Position p;
    string why;
    GameInterface::parseState<GameRules>(texts[i], p, why);
    b.setPosition(p);
    check(Location::toString(hints.hintLocs()[i], b) == hintTexts[i], "line " + Global::uint64ToString(i) +
          " keeps its hint");
    check(hints.weights()[i] == weights[i], "line " + Global::uint64ToString(i) + " keeps its weight");
  }
  printf("loaded: %s\n", hints.summary().c_str());
  {
    HumanStarts::Starts starts(false);
    istringstream in(text);
    bool refused = false;
    try {
      starts.read(in);
    }
    catch(const StringError&) {
      refused = true;
    }
    check(refused, "a file of hints is refused as a file of starts (its header)");
    HumanStarts::Starts asHints(true);
    istringstream in2("{\"format\":\"human-starts\",\"version\":1}\n" + text.substr(text.find('\n') + 1));
    refused = false;
    try {
      asHints.read(in2);
    }
    catch(const StringError&) {
      refused = true;
    }
    check(refused, "a file of starts is refused as a file of hints");
  }

  // The hint at a start, for each draw at the start.
  int64_t inRules = 0, inView = 0, noView = 0;
  for(size_t i = 0; i < states.size(); i++) {
    Board before;
    GameRules::Position p;
    string why;
    GameInterface::parseState<GameRules>(states[i].state, p, why);
    before.setPosition(p);
    const string child = childText(before, "", hints.hintLocs()[i]);
    for(uint64_t v = 0; v < 6; v++) {
      GameRules::Position q = p;
      drawWith(q, v);
      Board start;
      start.setPosition(q);
      Loc loc;
      string view;
      const bool suc = HumanStarts::hintAtStart(before, hints.hintLocs()[i], start, true, loc, view, why);
      check(suc, "a view holds the hint: " + why);
      if(!suc)
        continue;
      (view.empty() ? inRules : inView)++;
      GameRules::Position c;
      GameInterface::parseState<GameRules>(child, c, why);
      drawWith(c, v);
      check(childText(start, view, loc) == GameInterface::stateText<GameRules>(c),
            "the start's hint plays what the file's hint plays (state " + Global::uint64ToString(i) + ", draw " +
            Global::uint64ToString(v) + ")");
      Loc loc2;
      string view2;
      const bool rulesOnly = HumanStarts::hintAtStart(before, hints.hintLocs()[i], start, false, loc2, view2, why);
      check(rulesOnly == view.empty() && (!rulesOnly || loc2 == loc), "without views, only a hint in the rules' view");
      noView += !rulesOnly;
    }
  }
  printf("hints at the starts: %lld in the rules' view, %lld in a view of their own (refused without views)\n",
         (long long)inRules, (long long)inView);
  check(noView == inView, "each hint in a view is refused without views");

  // The draws, by the weights.
  {
    const int n = (int)states.size();
    double sum = 0.0;
    for(double w : hints.weights())
      sum += w;
    const int draws = (int)(200 * sum);
    vector<int> counts(n, 0);
    Rand drawRand("testhintstarts draws");
    const Board standard;
    for(int d = 0; d < draws; d++) {
      Rgsc::Entry entry;
      Sgf::PositionSample start;
      string why;
      const bool ok = hints.draw(drawRand, standard.x_size, standard.y_size, entry, start, why, true);
      check(ok, "a drawn hint comes back: " + why);
      if(!ok)
        continue;
      check(start.exactStart && start.frozenContext && start.hintLoc != Board::NULL_LOC,
            "a drawn start is exact, with its hint");
      // The entry is a state of the file; its index is the first with its text and the start's hint.
      for(int i = 0; i < n; i++) {
        if(states[i].state != entry.state)
          continue;
        Loc loc;
        string view;
        string why2;
        Board before;
        GameRules::Position p;
        GameInterface::parseState<GameRules>(entry.state, p, why2);
        before.setPosition(p);
        if(HumanStarts::hintAtStart(before, hints.hintLocs()[i], start.board, true, loc, view, why2) &&
           loc == start.hintLoc && view == start.hintView) {
          counts[i]++;
          break;
        }
      }
    }
    int uneven = 0;
    int64_t counted = 0;
    for(int i = 0; i < n; i++) {
      const double mean = draws * hints.weights()[i] / sum;
      uneven += std::abs(counts[i] - mean) > 6 * std::sqrt(mean) || counts[i] == 0;
      counted += counts[i];
    }
    check(counted == draws, "each draw is a line of the file with its hint");
    check(uneven == 0, "the draws follow the weights: " + Global::intToString(uneven) + " lines off");
    printf("draws: %d over %d hints by their weights (sum %.0f)\n", draws, n, sum);
  }

  // A run's file: its load, and the self-play's hints.
  HumanStarts::Starts run(true);
  if(!file.empty()) {
    run.load(file);
    check(run.rejected() == 0 && run.duplicates() == 0, "every line of " + file + " loads");
    printf("%s: %s\n", file.c_str(), run.summary().c_str());
  }
  const HumanStarts::Starts& source = file.empty() ? hints : run;

  // Self-play from drawn hints.
  NNEvaluator* nnEval;
  {
    const GameInitializer* init = gameRunner->getGameInitializer();
    Rand seedRand("testhintstarts nn");
    nnEval = Setup::initializeNNEvaluator(argv[2], argv[2], "", cfg, logger, seedRand, 1, init->getMaxBoardXSize(),
                                          init->getMaxBoardYSize(), Setup::MaxBatchSizeRequest::requireFromConfig(),
                                          true, false, Setup::SETUP_FOR_OTHER);
  }
  MatchPairer::BotSpec botSpec;
  botSpec.botIdx = 0;
  botSpec.botName = nnEval->getModelName();
  botSpec.nnEval = nnEval;
  botSpec.baseParams = baseParams;
  const int64_t maxVisits = baseParams.maxVisits;
  printf("self-play: %d games, %lld visits, rootViews %s\n", numGames, (long long)maxVisits,
         playSettings.rootViews ? "true" : "false");
  Rand gameRand("testhintstarts games");
  const Board standard;
  int64_t played = 0, hintViews = 0, hintChosen = 0, lines = 0, refusedDraws = 0, written = 0;
  double sumVisitShare = 0.0, sumTargetShare = 0.0, sumWeight = 0.0;
  for(int g = 0; g < numGames; g++) {
    Rgsc::Entry entry;
    Sgf::PositionSample start;
    string why;
    if(!source.draw(gameRand, standard.x_size, standard.y_size, entry, start, why, playSettings.rootViews)) {
      //Without the root's views, a hint that only a view of its own holds is drawn again, as self-play's game draws
      //another start.
      check(!playSettings.rootViews, "with views, a drawn hint comes back: " + why);
      if(playSettings.rootViews || ++refusedDraws > 100 * numGames)
        break;
      g--;
      continue;
    }
    const size_t logBefore = logText.str().size();
    FinishedGameData* data = gameRunner->runGame("testhintstarts game " + to_string(g), botSpec, botSpec, NULL, &start,
                                                 logger, nullptr, nullptr, nullptr, nullptr, nullptr);
    check(data != NULL, "the game ends");
    if(data == NULL)
      break;
    played++;
    const string where = "game " + to_string(g);
    check(data->mode == FinishedGameData::MODE_HINTPOS, where + ": the mode of a hint position");
    // The lines of the hint's turn in this game's log.
    vector<string> hintLines;
    {
      istringstream in(logText.str().substr(logBefore));
      string line;
      while(getline(in, line))
        if(line.find("Hint turn:") != string::npos)
          hintLines.push_back(line);
    }
    lines += (int64_t)hintLines.size();
    check(hintLines.size() == 1, where + ": one line of the hint's turn, not " + to_string(hintLines.size()));
    if(hintLines.size() != 1 || data->policyTargetsByTurn.empty()) {
      delete data;
      continue;
    }
    const string& line = hintLines[0];
    check(field(line, "turn") == "0", where + ": the hint's turn is the game's first action");
    check(field(line, "view") == (start.hintView.empty() ? "-" : start.hintView), where + ": the hint's view");
    hintViews += !start.hintView.empty();
    if(playSettings.rootViews)
      check(!data->moveViews.empty() && data->moveViews[0] == start.hintView, where + ": the move in the hint's view");
    // The extra search at the hint's turn only.
    check(data->policyTargetsByTurn[0].unreducedNumVisits == 4 * maxVisits,
          where + ": the hint's turn has 4 times the visits: " +
            to_string(data->policyTargetsByTurn[0].unreducedNumVisits));
    for(size_t t = 1; t < data->policyTargetsByTurn.size(); t++)
      check(data->policyTargetsByTurn[t].unreducedNumVisits <= maxVisits,
            where + ", turn " + to_string(t) + ": no more than maxVisits");
    // The forced visits.
    const int64_t hintVisits = stoll(field(line, "hintVisits")), mostVisits = stoll(field(line, "mostVisits"));
    const int64_t rootVisits = stoll(field(line, "rootVisits"));
    check(rootVisits == 4 * maxVisits, where + ": the line's root visits");
    check(hintVisits + 1 >= 0.8 * mostVisits - 1, where + ": the hint's visits " + to_string(hintVisits) +
          " near the most visited move's " + to_string(mostVisits));
    hintChosen += field(line, "move") == field(line, "hint");
    // The row's target is the search's.
    int64_t hintTarget = 0, sumTarget = 0;
    Board root(start.board);
    RootViews::setBoardView(root, start.hintView, why);
    for(const PolicyTargetMove& m : *data->policyTargetsByTurn[0].policyTargets) {
      sumTarget += m.policyTarget;
      if(Location::toString(m.loc, root) == field(line, "hint"))
        hintTarget = m.policyTarget;
    }
    check(to_string(hintTarget) == field(line, "hintTarget") && to_string(sumTarget) == field(line, "sumTarget"),
          where + ": the turn's policy target is the search's (the hint's entry " + to_string(hintTarget) +
            ", the sum " + to_string(sumTarget) + ")");
    // KataGo's surprise weighting moves weight between the turns, and its rounding then keeps or drops each row by
    // chance: the hint's turn has a weight above 0 before the rounding, as every turn of a full search.
    check(!data->targetWeightByTurnUnrounded.empty() && data->targetWeightByTurnUnrounded[0] > 0.0f,
          where + ": the hint's turn trains");
    if(!data->targetWeightByTurnUnrounded.empty()) {
      sumWeight += data->targetWeightByTurnUnrounded[0];
      written += data->targetWeightByTurn[0] > 0.0f;
    }
    if(data->whiteValueTargetsByTurn.size() > 1)
      check(data->whiteValueTargetsByTurn[0].win == data->whiteValueTargetsByTurn[1].win &&
              data->whiteValueTargetsByTurn[0].loss == data->whiteValueTargetsByTurn[1].loss,
            where + ": the hint's turn takes the next turn's value target");
    sumVisitShare += (double)hintVisits / std::max((int64_t)1, rootVisits);
    sumTargetShare += (double)hintTarget / std::max((int64_t)1, sumTarget);
    delete data;
  }
  check(played == numGames, "every game played");
  check(lines == played, "one line of the hint's turn a game");
  if(played > 0)
    printf("hint turns: %lld games (%lld draws without a view that holds the hint), %lld hints in a view of their own, "
           "the hint played in %lld; the hint's share of the root's visits %.3f, of the policy target %.3f (means); "
           "the turn's weight %.3f before the rounding (mean), its row written in %lld\n",
           (long long)played, (long long)refusedDraws, (long long)hintViews, (long long)hintChosen,
           sumVisitShare / played, sumTargetShare / played, sumWeight / played, (long long)written);

  delete gameRunner;
  delete nnEval;
  ScoreValue::freeTables();
  printf("%s (%d failures)\n", failures == 0 ? "hint starts checked" : "hint starts FAILED", failures);
  return failures == 0 ? 0 : 1;
}
