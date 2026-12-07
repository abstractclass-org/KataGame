// KataGame fork (abscls-csmy): the search of the root's views (program/rootviews.h) with few visits, on the build's
// game, which must have views of its own (GameInterface::hasViews: Blueprints). Each position of POSITIONS has a cover
// of several views (n). With maxVisits 1, 2, 3 and 2n, each pass has 1 visit and searches its root only, so no pass
// finds a candidate. The checks there:
//   - the search on an AsyncBot (RootViews::search: GTP's genmove and the analysis engine) gives a response and a move
//     that is legal at the root in its view. The response's one candidate is that move: the best legal move of the
//     first pass's root by the network's policy (the network's own evaluation of that root, here), with no visits and
//     the first pass's root values. There is no check, and the searches are the n passes of 1 visit;
//   - with includeMovesOwnership, the candidate has the root's ownership, as KataGo gives a move with no visits;
//   - the searches run with the manual interface of Search, as Blueprints' engine protocol runs them in slices: no
//     response before the first pass's first playout, the policy move after it, and the same move at the end.
// Above the threshold, with maxVisits 2n + 1, 4n and 8n, the passes find candidates: the response has checks and a
// legal move. --print writes each response as one line, so that the responses of a build from before the policy's
// move (this file built against its objects) and of this one compare byte for byte above the threshold.
//
// KataGame fork (abscls-il4e.12): the halving (RootViews::Settings::halving, the engine repository's
// games/blueprints/docs/research/root-views-halving.md, "The checks"). These checks write to standard error only, so
// that --print writes the lines above alone:
//   - the schedule: for m from 1 to 8 candidates and budgets from 1 to 600, RootViews::halvingSchedule against the
//     table that tests/halvingschedule.py computes with mctx's own code (its digest), each round's visits by rank,
//     and the last two equal;
//   - the plan, on each position of POSITIONS and of --children FILE, with a budget of 16 visits a view of the cover,
//     without the child's views (2 candidates a pass) and with them (6, so that placements, whose children have
//     several views or end the game, are among the positions' candidates, which are mostly picks; at --children's
//     positions every move that a pass visited, 256 visits a view, the root policy at temperature 10): the
//     passes first (the root in each view, passShare of the budget as evenly as whole visits allow), then each
//     round's child searches in the order of the candidates' rank (round 1: the passes' values; then the response's
//     order), each candidate's child in each view of its cover (the child's own cover with rootViewsChildViews, else
//     the rule's view) with at least 1 visit and the candidate's round visits split among them, each kept tree
//     continued from round to round (its visits the sum of its rounds' new visits),
//     the root's visits and searches, and the move: the best value of the last round's candidates with its most
//     visits and of the candidates whose child ends the game;
//   - a child of more views: one check for each of its views, and its value the highest of them when the root's player
//     moves again, the lowest when the opponent moves (--children's opponent-views has the second kind);
//   - the child's ends and its history: a candidate whose child ends the game gets no search (--children's last-move),
//     and a child search of a move that only another view names starts its history at the child;
//   - a stop: the protocol's slices stopped in the first child search give the move of the values so far, and a search
//     with a time limit (maxTime, and GTP's clock) ends near its time with a legal move;
//   - with --traps FILE alone (abscls-wo9f's trap states, tests/data/blueprints_traps.txt, with --game-setting
//     viewOrientation=randomGame): the values across views. At each trap, the halving at --trap-visits visits without
//     the child's views moves X, and with them X's child search sees the views of the opponent's reply: at a trap or
//     more, X then has a lower value and ranks below another candidate. A network that falls for the traps is needed:
//     bpj5's newest, at the visits of the match.
//
//   testrootviews MODEL POSITIONS [--print] [--children FILE] [--traps FILE [--trap-visits N]]
//                 [--game-setting KEY=VALUE]
//
// MODEL is a network of the build's game, and POSITIONS a file of lines "LABEL STATE", each STATE a position's whole
// state (GameInterface::stateText), such as tests/data/blueprints_root_views.txt. The test builds with
// tests/enclosure/build.sh BUILD_DIR, with TESTS=testrootviews. Each search runs on one thread with fixed seeds. Exit
// code 0 when every check holds.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "../../core/config_parser.h"
#include "../../core/global.h"
#include "../../core/logger.h"
#include "../../core/rand.h"
#include "../../core/test.h"
#include "../../core/timer.h"
#include "../../neuralnet/nneval.h"
#include "../../program/playutils.h"
#include "../../program/rootviews.h"
#include "../../search/asyncbot.h"
#include "../../search/search.h"

using namespace std;
using json = nlohmann::json;

static int failures = 0;

static void check(bool ok, const string& what) {
  if(!ok) {
    if(failures < 30)
      fprintf(stderr, "FAIL %s\n", what.c_str());
    failures++;
  }
}

//The child position of the move loc on board, by its hash: the same position whatever view named the move.
static Hash128 childHash(const Board& board, Loc loc) {
  GameRules::Position p = board.pos;
  GameRules::play(p, Board::actionOfMoveLoc(loc));
  return GameRules::hash(p);
}

//The root in a view of its cover.
static Board inView(const Board& board, const string& view) {
  Board viewed = board;
  string why;
  bool suc = RootViews::setBoardView(viewed, view, why);
  testAssert(suc);
  return viewed;
}

static SearchParams params(int64_t visits) {
  SearchParams p;
  p.maxVisits = visits;
  p.numThreads = 1;
  return p;
}

//The best legal move of the board's root by the network's own evaluation, as the search evaluates its root: KataGo's
//policy move with no temperature (PlayUtils::chooseRandomPolicyMove), apart from the code under test.
static Loc policyMove(NNEvaluator* nnEval, const Board& board, const BoardHistory& hist, Player pla) {
  NNResultBuf buf;
  MiscNNInputParams nnInputParams;
  nnInputParams.drawEquivalentWinsForWhite = params(1).drawEquivalentWinsForWhite;
  nnEval->evaluate(board, hist, pla, nnInputParams, buf, false, false);
  Rand rand("testrootviews");  //no draw at temperature 0
  return PlayUtils::chooseRandomPolicyMove(buf.result.get(), board, hist, pla, rand, 0.0, true, Board::NULL_LOC);
}

//A root's position and its cover.
struct Root {
  string label;
  Board board;
  BoardHistory hist;
  Player pla;
  vector<string> views;
};

//The response of the search of the root's views on an AsyncBot with maxVisits visits, and its move: false when it gave
//none.
static bool searchViews(
  NNEvaluator* nnEval, Logger& logger, const Root& root, int64_t visits, const RootViews::Report& report,
  json& ret, RootViews::Choice& choice, const RootViews::Settings& settings = RootViews::Settings()
) {
  AsyncBot bot(params(visits), nnEval, &logger, "testrootviews " + root.label + " " + Global::int64ToString(visits));
  bot.setAlwaysIncludeOwnerMap(report.includeMovesOwnership || report.includeMovesOwnershipStdev);
  return RootViews::search(
    &bot, root.board, root.hist, root.pla, root.views, TimeControls(), 1.0, settings, report,
    std::function<void()>(), std::function<bool()>(), ret, choice);
}

//The move's text in its view, as GTP writes a move of another view (MOVE/VIEW).
static string moveText(const Root& root, const RootViews::Choice& choice) {
  const string text = Location::toString(choice.loc, inView(root.board, choice.view));
  return choice.view.empty() ? text : text + "/" + choice.view;
}

//KataGame fork (abscls-il4e.12): the halving's schedule against mctx's. The table of tests/halvingschedule.py, which
//runs mctx's get_sequence_of_considered_visits (seq_halving.py) as it is, computed again here with the same loop:
//each phase's considered candidates and the new visits of each, the sequence replayed with the candidates in a fixed
//rank (each simulation to the first candidate whose visits are the sequence's count), the phases of 2 at the end as
//one entry. MCTX_TABLE_DIGEST is the FNV-1a digest that the script prints of the whole table (m 1 to 8, n 1 to 600).
static const char* const MCTX_TABLE_DIGEST = "6bd5332be8bf2964";

struct MctxPhase {
  int considered;
  vector<int64_t> visits;  //the new visits of each of the first `considered` candidates in the phase
};

static vector<MctxPhase> mctxPhases(int m, int64_t n) {
  vector<int64_t> sequence;
  vector<std::pair<int, int64_t>> starts;  //each phase's considered candidates and its start in the sequence
  if(m <= 1) {
    for(int64_t i = 0; i < n; i++)
      sequence.push_back(i);
    starts.push_back({1, 0});
  }
  else {
    int64_t log2max = 0;
    while(((int64_t)1 << log2max) < m)
      log2max++;
    vector<int64_t> visits(m, 0);
    int considered = m;
    while((int64_t)sequence.size() < n) {
      starts.push_back({considered, (int64_t)sequence.size()});
      const int64_t extra = std::max((int64_t)1, n / (log2max * considered));
      for(int64_t e = 0; e < extra; e++) {
        for(int i = 0; i < considered; i++)
          sequence.push_back(visits[i]);
        for(int i = 0; i < considered; i++)
          visits[i] += 1;
      }
      considered = std::max(2, considered / 2);
    }
    sequence.resize(n);
  }
  vector<int64_t> visits(std::max(m, 1), 0);
  vector<MctxPhase> phases;
  for(size_t k = 0; k < starts.size(); k++) {
    const int64_t end = k + 1 < starts.size() ? starts[k + 1].second : n;
    const vector<int64_t> before = visits;
    for(int64_t s = starts[k].second; s < end; s++) {
      size_t j = 0;
      while(visits[j] != sequence[s])
        j++;
      visits[j]++;
    }
    const int c = starts[k].first;
    vector<int64_t> added(c);
    for(int i = 0; i < c; i++)
      added[i] = visits[i] - before[i];
    if(c == 2 && !phases.empty() && phases.back().considered == 2) {
      phases.back().visits[0] += added[0];
      phases.back().visits[1] += added[1];
    }
    else
      phases.push_back(MctxPhase{c, added});
  }
  return phases;
}

static uint64_t fnv1a64(const string& text) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for(unsigned char b : text) {
    h ^= b;
    h *= 0x100000001b3ULL;
  }
  return h;
}

//For m from 1 to 8 and a budget from 1 to 600, RootViews::halvingSchedule's rounds are mctx's phases, each candidate's
//new visits too, but for the last two: they take the rest in equal parts (mctx gives the first one an odd visit).
static void checkSchedule() {
  string table;
  int compared = 0;
  for(int m = 1; m <= 8; m++) {
    for(int64_t n = 1; n <= 600; n++) {
      const vector<MctxPhase> phases = mctxPhases(m, n);
      string line = Global::intToString(m) + " " + Global::int64ToString(n) + " ";
      for(size_t k = 0; k < phases.size(); k++) {
        line += (k > 0 ? ";" : "") + Global::intToString(phases[k].considered) + ":";
        for(size_t i = 0; i < phases[k].visits.size(); i++)
          line += (i > 0 ? "," : "") + Global::int64ToString(phases[k].visits[i]);
      }
      table += line + "\n";
      const vector<vector<int64_t>> rounds = RootViews::halvingSchedule(m, n);
      size_t r = 0;
      bool same = true;
      for(const MctxPhase& phase : phases) {
        vector<int64_t> expected = phase.visits;
        if(phase.considered == 2) {
          const int64_t each = (phase.visits[0] + phase.visits[1]) / 2;
          if(each == 0)
            continue;
          expected = {each, each};
        }
        same = same && r < rounds.size() && rounds[r] == expected;
        r++;
      }
      same = same && r == rounds.size();
      check(same, "the schedule of m " + Global::intToString(m) + " and budget " + Global::int64ToString(n) +
                    " is mctx's: " + line);
      compared++;
    }
  }
  char digest[32];
  snprintf(digest, sizeof(digest), "%016llx", (unsigned long long)fnv1a64(table));
  check(string(digest) == MCTX_TABLE_DIGEST, string("the table is tests/halvingschedule.py's: digest ") + digest);
  fprintf(stderr, "the halving's schedule: %d budgets, mctx's table %s\n", compared, digest);
}

//A search of the halving with the manual interface of Search, as Blueprints' engine protocol runs them in slices.
struct HalvingRun {
  bool kept;
  const Search* search;
  int round;
  int64_t visits, newVisits, before, after;
  Hash128 rootHash;
  string view;  //the view that the search's root has (viewText): "" the rule's
  Player pla;
  size_t histMoves;
  int64_t turn;
  json response;  //the response after its done()
};

//The halving on root with budget visits, each search to its visits with the manual interface. stopAt >= 0: stops the
//search of that index after its first playout, and gives the response of the values so far (result with the running
//search) and its choice. False when a response failed.
static bool runHalving(
  NNEvaluator* nnEval, Logger& logger, const Root& root, int64_t budget, bool childViews, int candidates,
  double temperature, const RootViews::Report& report, vector<HalvingRun>& runs, json& ret, RootViews::Choice& choice,
  int stopAt = -1
) {
  SearchParams p = params(budget);
  p.rootPolicyTemperature = temperature;
  p.rootPolicyTemperatureEarly = temperature;
  Search own(p, nnEval, &logger, "testrootviews halving " + root.label);
  RootViews::Settings settings;
  settings.halving = true;
  settings.childViews = childViews;
  settings.candidates = candidates;
  RootViews::Searches searches(root.board, root.hist, root.pla, root.views, settings, report);
  searches.setBudget(budget);
  runs.clear();
  while(searches.next()) {
    Search* target = searches.kept();
    if(target == nullptr) {
      target = &own;
      own.setPosition(searches.pla(), searches.board(), searches.hist());
    }
    HalvingRun run;
    run.kept = searches.kept() != nullptr;
    run.search = target;
    run.round = searches.round();
    run.visits = searches.visits();
    run.newVisits = searches.newVisits();
    run.before = target->getRootVisits();
    run.rootHash = GameRules::hash(target->getRootBoard().pos);
    run.view = GameInterface::viewText<GameRules>(target->getRootBoard().pos);
    run.pla = target->rootPla;
    run.histMoves = target->getRootHist().moveHistory.size();
    run.turn = target->getRootHist().getCurrentTurnNumber();
    target->beginSearch(false);
    SearchThread thread(0, *target);
    int64_t done = target->getRootVisits();
    const bool stop = stopAt == (int)runs.size();
    while(done < run.visits) {
      if(target->runSinglePlayout(thread, double(run.visits - done)))
        done++;
      if(stop)
        break;
    }
    target->endManualSearch(thread);
    run.after = target->getRootVisits();
    if(stop) {
      runs.push_back(run);
      return searches.result(ret, choice, target);
    }
    if(!searches.done(*target, Board::NULL_LOC))
      return false;
    if(!searches.result(run.response, choice))
      return false;
    runs.push_back(run);
  }
  return searches.result(ret, choice);
}

//The child of a moveInfo's move at root (in its view, "view", or the root's own), in the rule's view, as the module
//makes it, and its player.
static Board childOf(const Root& root, const json& info, BoardHistory& hist) {
  Board board = inView(root.board, info.contains("view") ? info["view"].get<string>() : string());
  Loc loc;
  const bool suc = Location::tryOfString(info["move"].get<string>(), board, loc);
  testAssert(suc);
  hist = root.hist;
  hist.makeBoardMoveAssumeLegal(board, loc, root.pla, NULL);
  return board;
}

//What the checks of the halving covered, over every root.
struct HalvingCounts {
  int roots = 0, childSearches = 0, rounds = 0, keptTrees = 0;
  int moreViewsSelf = 0, moreViewsOpponent = 0;  //children of more views, by their mover
  int otherView = 0, ownView = 0;  //child searches of a move that only another view names, and of the root's own
  int ends = 0;  //candidates whose child ends the game
};

//The halving's plan on root with budget visits, candidates moves of each pass and the root policy's temperature
//(the design's checks "The plan", "A child of more views" and "The child's ends and its history").
static void checkPlan(
  NNEvaluator* nnEval, Logger& logger, const Root& root, int64_t budget, bool childViews, int candidates,
  double temperature, HalvingCounts& counts
) {
  const string where = root.label + " (halving, budget " + Global::int64ToString(budget) + ", " +
                       Global::intToString(candidates) + " candidates a pass" + (childViews ? ", child views)" : ")");
  RootViews::Report report;
  report.perspective = P_WHITE;
  const double sign = root.pla == P_WHITE ? 1.0 : -1.0;  //the utilities from the root player's side
  vector<HalvingRun> runs;
  json ret;
  RootViews::Choice choice;
  const bool suc =
    runHalving(nnEval, logger, root, budget, childViews, candidates, temperature, report, runs, ret, choice);
  check(suc && choice.loc != Board::NULL_LOC, where + ": a response and a move");
  if(!suc || choice.loc == Board::NULL_LOC)
    return;
  counts.roots++;
  const size_t n = root.views.size();
  //The passes first, each the root in its view, with passShare of the budget as evenly as whole visits allow.
  const int64_t passes = (int64_t)ceil(0.5 * (double)budget - 1e-9);
  int64_t passVisits = 0;
  for(size_t i = 0; i < n && i < runs.size(); i++) {
    const HalvingRun& run = runs[i];
    const int64_t expected = std::max((int64_t)1, passes / (int64_t)n + ((int64_t)i < passes % (int64_t)n ? 1 : 0));
    check(!run.kept && run.round == 0 && run.visits == expected && run.newVisits == expected && run.after == expected,
          where + ": pass " + Global::intToString((int)i) + " has its share of the passes' visits");
    const Board viewed = inView(root.board, root.views[i]);
    check(run.rootHash == GameRules::hash(viewed.pos) && run.view == GameInterface::viewText<GameRules>(viewed.pos) &&
            run.pla == root.pla,
          where + ": pass " + Global::intToString((int)i) + " is the root in its view");
    passVisits += run.after;
  }
  check(runs.size() >= n, where + ": the passes");
  if(runs.size() < n)
    return;
  //The candidates by their child positions, from the response after the passes (in their order there: the passes'
  //values), and each one's child.
  const json& afterPasses = runs[n - 1].response;
  struct Cand {
    json info;
    Board child;
    BoardHistory hist;
    bool ends;
    vector<string> views;
  };
  std::map<Hash128, size_t> byChild;  //each candidate by its child in the rule's view
  std::map<Hash128, std::pair<size_t, size_t>> byRoot;  //each candidate and view by the child in that view
  vector<Cand> cands;
  for(const json& info : afterPasses["moveInfos"]) {
    Cand c;
    c.info = info;
    c.child = childOf(root, info, c.hist);
    c.ends = c.hist.isGameFinished;
    if(!c.ends)
      c.views = childViews ? RootViews::cover(c.child) : vector<string>{""};
    byChild[GameRules::hash(c.child.pos)] = cands.size();
    for(size_t v = 0; v < c.views.size(); v++)
      byRoot[GameRules::hash(inView(c.child, c.views[v]).pos)] = {cands.size(), v};
    cands.push_back(c);
  }
  vector<size_t> searched;  //the candidates of round 1, in the passes' order
  for(size_t c = 0; c < cands.size(); c++) {
    if(cands[c].ends)
      counts.ends++;
    else
      searched.push_back(c);
  }
  const vector<vector<int64_t>> schedule = RootViews::halvingSchedule((int)searched.size(), budget - passVisits);
  //The child searches: each round's, in order, each candidate's child in each view of its cover.
  std::map<const Search*, int64_t> treeVisits;
  vector<size_t> considered = searched;
  size_t i = n;
  int64_t childVisits = 0;
  for(size_t r = 0; r < schedule.size(); r++) {
    const string inRound = where + ", round " + Global::intToString((int)r + 1);
    check(schedule[r].size() == considered.size(), inRound + ": its candidates");
    for(size_t k = 0; k < considered.size() && k < schedule[r].size(); k++) {
      if(schedule[r][k] == 0)
        continue;
      const Cand& c = cands[considered[k]];
      int64_t visits = 0;
      for(size_t v = 0; v < c.views.size(); v++, i++) {
        check(i < runs.size(), inRound + ": a child search of each view of each candidate's child");
        if(i >= runs.size())
          return;
        const HalvingRun& run = runs[i];
        auto found = byRoot.find(run.rootHash);
        check(run.kept && run.round == (int)r + 1 && found != byRoot.end() && found->second.first == considered[k],
              inRound + ": the search of the candidate of rank " + Global::intToString((int)k));
        check(found != byRoot.end() && found->second.second == v &&
                run.view == GameInterface::viewText<GameRules>(inView(c.child, c.views[v]).pos) &&
                run.pla == c.hist.presumedNextMovePla,
              inRound + ": its root is the child in a view of its cover");
        //The child's history: from the child when only another view names the move, else the root's and the move.
        const bool other = c.info.contains("view");
        check(other ? run.histMoves == 0 && run.turn == c.hist.getCurrentTurnNumber()
                    : run.histMoves == root.hist.moveHistory.size() + 1,
              inRound + ": the child's history");
        (other ? counts.otherView : counts.ownView)++;
        //Each kept tree continues: its visits are the sum of its rounds' new visits.
        check(run.newVisits >= 1 && run.before == treeVisits[run.search] &&
                run.visits == run.before + run.newVisits && run.after == run.visits,
              inRound + ": its kept tree's visits");
        treeVisits[run.search] = run.after;
        visits += run.newVisits;
        counts.childSearches++;
      }
      check(visits == std::max(schedule[r][k], (int64_t)c.views.size()),
            inRound + ": the candidate's visits split among its child's views, at least 1 each");
      childVisits += visits;
    }
    counts.rounds++;
    //The next round's candidates: the better ones of this round by their values, the response's order. At the round's
    //last done() the next round has begun, so its candidates already have its number.
    if(r + 1 < schedule.size()) {
      vector<size_t> ranked;
      for(const json& info : runs[i - 1].response["moveInfos"]) {
        if(!info.contains("round") || info["round"].get<int>() < (int)r + 1)
          continue;
        BoardHistory h;
        ranked.push_back(byChild[GameRules::hash(childOf(root, info, h).pos)]);
      }
      check(ranked.size() == considered.size(), inRound + ": the response gives the round's candidates first");
      ranked.resize(std::min(ranked.size(), schedule[r + 1].size()));
      considered = ranked;
    }
  }
  check(i == runs.size(), where + ": no other search");
  counts.keptTrees += (int)treeVisits.size();
  check(ret["rootInfo"]["visits"].get<int64_t>() == passVisits + childVisits &&
          ret["rootInfo"]["searches"].get<int>() == (int)runs.size(),
        where + ": the root's visits and searches");
  //The move: the best value of the last round's candidates with its most visits, or of a child that ends the game.
  const json& infos = ret["moveInfos"];
  check(!infos.empty(), where + ": candidates");
  if(infos.empty())
    return;
  std::set<size_t> eligible;  //the last round's candidates with its most visits, and the children that end the game
  if(!schedule.empty()) {
    const int64_t most = *std::max_element(schedule.back().begin(), schedule.back().end());
    for(size_t k = 0; k < considered.size() && k < schedule.back().size(); k++)
      if(schedule.back()[k] == most)
        eligible.insert(considered[k]);
  }
  for(size_t c = 0; c < cands.size(); c++)
    if(cands[c].ends)
      eligible.insert(c);
  double bestValue = -1e30;
  for(const json& info : infos) {
    BoardHistory h;
    if(eligible.count(byChild[GameRules::hash(childOf(root, info, h).pos)]) > 0)
      bestValue = std::max(bestValue, sign * info["utility"].get<double>());
  }
  BoardHistory topHist;
  const Board topChild = childOf(root, infos[0], topHist);
  check(eligible.count(byChild[GameRules::hash(topChild.pos)]) > 0 &&
          std::fabs(sign * infos[0]["utility"].get<double>() - bestValue) < 1e-12,
        where + ": the move is the best of the last round's most visited candidates and of the children that end it");
  check(childHash(inView(root.board, choice.view), choice.loc) == GameRules::hash(topChild.pos),
        where + ": the choice");
  //Each candidate: its checks, one for each view of its child, and its values those of its best view for the child's
  //mover. A child whose move ends the game keeps the values of its node in its pass.
  for(const json& info : infos) {
    BoardHistory h;
    const Cand& c = cands[byChild[GameRules::hash(childOf(root, info, h).pos)]];
    vector<const json*> checks;
    for(const json& entry : ret["checks"])
      if(entry["move"] == info["move"] && entry.value("view", string()) == info.value("view", string()))
        checks.push_back(&entry);
    if(c.ends) {
      check(checks.empty() && !info.contains("checkVisits") && info["round"] == 0,
            where + ": a child that ends the game has no search");
      continue;
    }
    if(info["round"].get<int>() == 0)
      continue;
    check(checks.size() == c.views.size(), where + ": a check for each view of the child");
    const bool self = c.hist.presumedNextMovePla == root.pla;
    double best = self ? -1e30 : 1e30;
    int64_t visits = 0;
    for(const json* entry : checks) {
      const double value = sign * (*entry)["rootInfo"]["utility"].get<double>();
      best = self ? std::max(best, value) : std::min(best, value);
      visits += (*entry)["rootInfo"]["visits"].get<int64_t>();
      check((*entry)["rootInfo"]["visits"].get<int64_t>() >= 1, where + ": each view's search has a visit");
    }
    check(std::fabs(sign * info["utility"].get<double>() - best) < 1e-12 && info["checkVisits"] == visits,
          where + ": the child's value is its best view's for its mover");
    if(c.views.size() > 1)
      (self ? counts.moreViewsSelf : counts.moreViewsOpponent)++;
  }
}

//A stop in a round (the design's check "A stop"): the protocol's slices stopped in the first child search give the
//move of the values so far, the best of the response; and a search with a time limit (the params' maxTime, and the
//clock of GTP's genmove) ends near its time with a move, its rounds cut by the time.
static void checkStops(NNEvaluator* nnEval, Logger& logger, const Root& root) {
  const int64_t n = (int64_t)root.views.size();
  RootViews::Report report;
  report.perspective = P_WHITE;
  {
    vector<HalvingRun> runs;
    json ret;
    RootViews::Choice choice;
    const bool suc = runHalving(nnEval, logger, root, 16 * n, false, 2, 1.0, report, runs, ret, choice, (int)n);
    check(suc && runs.size() == (size_t)n + 1 && runs.back().kept && runs.back().after > runs.back().before,
          root.label + ": stopped in the first child search, after its first playout");
    check(suc && choice.loc != Board::NULL_LOC && !ret["moveInfos"].empty() &&
            childHash(inView(root.board, choice.view), choice.loc) ==
              childHash(inView(root.board, ret["moveInfos"][0].value("view", string())),
                        Location::ofString(ret["moveInfos"][0]["move"].get<string>(),
                                           inView(root.board, ret["moveInfos"][0].value("view", string())))),
          root.label + ": the stop gives the move of the values so far, the response's best");
  }
  //A cover of one view (here the root's second view alone) with the halving: the usual search in that view.
  {
    AsyncBot bot(params(8), nnEval, &logger, "testrootviews one view " + root.label);
    RootViews::Settings settings;
    settings.halving = true;
    settings.childViews = true;
    json ret;
    RootViews::Choice choice;
    const bool suc = RootViews::search(
      &bot, root.board, root.hist, root.pla, {root.views[1]}, TimeControls(), 1.0, settings, report,
      std::function<void()>(), std::function<bool()>(), ret, choice);
    check(suc && choice.loc != Board::NULL_LOC && ret["rootInfo"]["searches"] == 1 && ret["checks"].is_null() &&
            root.hist.isLegal(inView(root.board, choice.view), choice.loc, root.pla),
          root.label + ": a cover of one view with the halving, the usual search");
  }
  //A stop on an AsyncBot (stopped(), the analysis engine's terminate): no response, with the halving as with the split.
  for(int halving = 0; halving < 2; halving++) {
    AsyncBot bot(params(16 * n), nnEval, &logger, "testrootviews stop " + root.label);
    RootViews::Settings settings;
    settings.halving = halving == 1;
    json ret;
    RootViews::Choice choice;
    const bool suc = RootViews::search(
      &bot, root.board, root.hist, root.pla, root.views, TimeControls(), 1.0, settings, report,
      std::function<void()>(), []() { return true; }, ret, choice);
    check(!suc, root.label + (halving == 1 ? ": a stop of the halving" : ": a stop of the split") + ": no response");
  }
  for(int clock = 0; clock < 2; clock++) {
    //2 s of the params' maxTime, or a clock whose time for the root's move is at most 2 s, and visits without end. A
    //search takes 2 playouts at least, so the last ones can end after the time.
    SearchParams p = params((int64_t)1 << 40);
    TimeControls tc;
    if(clock == 0)
      p.maxTime = 2.0;
    else
      tc = TimeControls::fischerCappedTime(60.0, 0.0, 60.0, 2.0);
    AsyncBot bot(p, nnEval, &logger, "testrootviews clock " + root.label);
    RootViews::Settings settings;
    settings.halving = true;
    json ret;
    RootViews::Choice choice;
    ClockTimer timer;
    const bool suc = RootViews::search(
      &bot, root.board, root.hist, root.pla, root.views, tc, 1.0, settings, report, std::function<void()>(),
      std::function<bool()>(), ret, choice);
    const double seconds = timer.getSeconds();
    const string where = root.label + (clock == 0 ? ": maxTime 2 s" : ": a clock of at most 2 s a move");
    check(suc && choice.loc != Board::NULL_LOC && root.hist.isLegal(inView(root.board, choice.view), choice.loc,
                                                                   root.pla),
          where + ": a legal move");
    check(seconds < 4.0, where + ": the search ends near its time (" + Global::doubleToString(seconds) + " s)");
    check(suc && ret["rootInfo"]["searches"].get<int>() > (int)n, where + ": child searches after the passes");
    fprintf(stderr, "%s: %.2f s, %d searches, %lld visits\n", where.c_str(), seconds,
            suc ? ret["rootInfo"]["searches"].get<int>() : 0,
            suc ? (long long)ret["rootInfo"]["visits"].get<int64_t>() : 0LL);
  }
}

//The values across views (the design's check), at each trap of --traps: the halving with 2 candidates a pass at
//`visits` visits on an AsyncBot (RootViews::search), without and with the child's views. Without them, every child
//search sees the rule's view alone, and the move is a candidate X. With them, X's child search sees each view of its
//child's cover, where the opponent's reply that refutes X lies. The check: at a trap or more, X has a lower value from
//the root player's side with the child's views and ranks below another candidate.
static void checkTraps(NNEvaluator* nnEval, Logger& logger, const vector<Root>& traps, int64_t visits) {
  int refuted = 0;
  int selfMore = 0, opponentMore = 0;  //children of several views, by their mover
  for(const Root& root : traps) {
    const double sign = root.pla == P_WHITE ? 1.0 : -1.0;
    json ret[2];
    bool suc[2];
    for(int childViews = 0; childViews < 2; childViews++) {
      AsyncBot bot(params(visits), nnEval, &logger, "testrootviews trap " + root.label);
      RootViews::Settings settings;
      settings.halving = true;
      settings.childViews = childViews == 1;
      RootViews::Report report;
      report.perspective = P_WHITE;
      RootViews::Choice choice;
      suc[childViews] = RootViews::search(&bot, root.board, root.hist, root.pla, root.views, TimeControls(), 1.0,
                                          settings, report, std::function<void()>(), std::function<bool()>(),
                                          ret[childViews], choice);
    }
    check(suc[0] && suc[1] && !ret[0]["moveInfos"].empty(), root.label + ": the trap's searches");
    if(!suc[0] || !suc[1] || ret[0]["moveInfos"].empty())
      continue;
    if(root.views.size() == 1) {
      //A cover of one view: the usual search in that view, without and with the child's views.
      fprintf(stderr, "trap %s: 1 view, the usual search: the move %s\n", root.label.c_str(),
              ret[0]["moveInfos"][0]["move"].get<string>().c_str());
      continue;
    }
    const json& x = ret[0]["moveInfos"][0];
    BoardHistory h;
    const Hash128 child = GameRules::hash(childOf(root, x, h).pos);
    int rank = -1;
    double withViews = 0.0;
    for(size_t i = 0; i < ret[1]["moveInfos"].size(); i++) {
      BoardHistory hi;
      if(GameRules::hash(childOf(root, ret[1]["moveInfos"][i], hi).pos) == child) {
        rank = (int)i;
        withViews = sign * ret[1]["moveInfos"][i]["utility"].get<double>();
      }
    }
    const double without = sign * x["utility"].get<double>();
    const bool refutedHere = rank > 0 && withViews < without;
    //With the child's views, each candidate whose child has several views takes the best of them for its mover.
    for(const json& info : ret[1]["moveInfos"]) {
      if(!info.contains("checkVisits"))
        continue;
      BoardHistory hi;
      const Board c = childOf(root, info, hi);
      const bool self = hi.presumedNextMovePla == root.pla;
      double best = self ? -1e30 : 1e30;
      int n = 0;
      for(const json& entry : ret[1]["checks"]) {
        if(entry["move"] != info["move"] || entry.value("view", string()) != info.value("view", string()))
          continue;
        const double value = sign * entry["rootInfo"]["utility"].get<double>();
        best = self ? std::max(best, value) : std::min(best, value);
        n++;
      }
      if(n > 1) {
        check(n == (int)RootViews::cover(c).size() && std::fabs(sign * info["utility"].get<double>() - best) < 1e-12,
              root.label + ": a child of several views takes its best view's value for its mover");
        (self ? selfMore : opponentMore)++;
      }
    }
    refuted += refutedHere ? 1 : 0;
    fprintf(stderr, "trap %s: %d views, the move without the child's views %s%s, its value %.4f; with them %.4f, "
            "rank %d of %d, the move %s%s\n", root.label.c_str(), (int)root.views.size(),
            x["move"].get<string>().c_str(), x.contains("view") ? ("/" + x["view"].get<string>()).c_str() : "",
            without, withViews, rank,
            (int)ret[1]["moveInfos"].size(), ret[1]["moveInfos"][0]["move"].get<string>().c_str(),
            refutedHere ? ", refuted" : "");
  }
  check(refuted > 0, "the values across views: a trap's move ranks below another candidate with the child's views");
  check(opponentMore > 0, "the traps: a child of several views where the opponent moves");
  fprintf(stderr, "the values across views: %d of %d traps refuted at %lld visits; children of several views: %d where "
          "the root's player moves again, %d where the opponent moves\n", refuted, (int)traps.size(),
          (long long)visits, selfMore, opponentMore);
}

//The positions of a file of lines "LABEL STATE", each with its cover.
static bool readRoots(const char* file, vector<Root>& roots, bool severalViews = true) {
  ifstream in(file);
  if(!in) {
    fprintf(stderr, "cannot read %s\n", file);
    return false;
  }
  string line;
  while(getline(in, line)) {
    line = Global::trim(line);
    if(line.empty() || line[0] == '#')
      continue;
    const size_t space = line.find(' ');
    GameRules::Position p;
    string why;
    if(space == string::npos || !GameInterface::parseState<GameRules>(line.substr(space + 1), p, why)) {
      check(false, "a line of " + string(file) + " is not LABEL STATE: " + why + ": " + line.substr(0, 40));
      continue;
    }
    Root root;
    root.label = line.substr(0, space);
    root.board.setPosition(p);
    root.pla = root.board.nextPla();
    root.hist = BoardHistory(root.board, root.pla, Rules(), 0);
    root.views = RootViews::cover(root.board);
    check(!severalViews || root.views.size() > 1, root.label + ": a cover of several views");
    roots.push_back(root);
  }
  return true;
}

int main(int argc, char** argv) {
  //KataGame fork (abscls-il4e.12): --children FILE, more positions for the halving's checks only (a child of more views
  //for each kind of mover, children that end the game). --traps FILE: positions for the check of the values across
  //views alone (each label KEY:KOMI), at --trap-visits visits (600). --game-setting KEY=VALUE: a game's setting before
  //the positions are read (a trap's text in another orientation of the view needs Blueprints' viewOrientation).
  vector<string> args(argv, argv + argc);
  std::map<string, string> options;
  for(size_t i = 3; i + 1 < args.size();) {
    if(args[i] == "--children" || args[i] == "--traps" || args[i] == "--trap-visits" || args[i] == "--game-setting") {
      options[args[i]] = args[i + 1];
      args.erase(args.begin() + i, args.begin() + i + 2);
    }
    else
      i++;
  }
  const string childrenFile = options["--children"];
  argc = (int)args.size();
  const bool print = argc == 4 && args[3] == "--print";
  if(argc != 3 && !print) {
    fprintf(stderr, "usage: testrootviews MODEL POSITIONS [--print] [--children FILE] [--traps FILE [--trap-visits N]] "
            "[--game-setting KEY=VALUE]\n");
    return 2;
  }
  if(!options["--game-setting"].empty()) {
    const string setting = options["--game-setting"];
    const size_t eq = setting.find('=');
    string why;
    if(eq == string::npos ||
       !GameInterface::setSetting<GameRules>(setting.substr(0, eq), setting.substr(eq + 1), why)) {
      fprintf(stderr, "--game-setting %s: %s\n", setting.c_str(), why.c_str());
      return 2;
    }
  }
  checkSchedule();
  Board::initHash();
  ScoreValue::initTables();
  NeuralNet::globalInitialize();
  if(!GameInterface::hasViews<GameRules>()) {
    fprintf(stderr, "the build's game has no views of its own (GameInterface::hasViews)\n");
    return 2;
  }

  //NHWC inputs, which every backend takes (Eigen takes no other). Every evaluation has the symmetry 0.
  map<string, string> kvs = {{"cudaUseNHWC", "true"}};
  ConfigParser cfg(kvs);
  Logger logger(nullptr, false, true, false, false);
  const int S = NNPos::MAX_BOARD_LEN;
  const bool exact = NNPos::fillsNNBoard(Board::DEFAULT_X_SIZE, Board::DEFAULT_Y_SIZE);
  NNEvaluator* nnEval = new NNEvaluator(
    "test", argv[1], "", &logger, 8, S, S, exact, true, 16, 4, false, "", enabled_t::False, 1, {0},
    "testrootviews", false, 0, cfg);
  nnEval->spawnServerThreads();

  vector<Root> roots, childrenRoots, traps;
  if(!readRoots(args[2].c_str(), roots) || (!childrenFile.empty() && !readRoots(childrenFile.c_str(), childrenRoots)))
    return 2;
  check(!roots.empty(), "POSITIONS has positions");
  if(!options["--traps"].empty()) {
    //The traps alone: each at its komi (its label's KOMI).
    if(!readRoots(options["--traps"].c_str(), traps, false))
      return 2;
    for(Root& root : traps) {
      const size_t colon = root.label.find(':');
      Rules rules;
      if(colon != string::npos)
        rules.komi = (float)Global::stringToDouble(root.label.substr(colon + 1));
      root.hist = BoardHistory(root.board, root.pla, rules, 0);
    }
    const int64_t visits = options["--trap-visits"].empty() ? 600 : Global::stringToInt64(options["--trap-visits"]);
    checkTraps(nnEval, logger, traps, visits);
    delete nnEval;
    NeuralNet::globalCleanup();
    fprintf(stderr, failures > 0 ? "testrootviews --traps: %d failures\n" : "testrootviews --traps: OK\n", failures);
    return failures > 0 ? 1 : 0;
  }

  for(const Root& root : roots) {
    const int64_t n = (int64_t)root.views.size();
    const string& label = root.label;
    //The policy's move of the first pass's root, by its child position.
    const Board first = inView(root.board, root.views[0]);
    const Loc expected = policyMove(nnEval, first, root.hist, root.pla);
    check(expected != Board::NULL_LOC, label + ": the first view holds a legal move");
    const Hash128 expectedChild = childHash(first, expected);
    RootViews::Report report;
    report.perspective = P_WHITE;
    report.includePVVisits = true;

    //Few visits: every pass has 1 visit. KataGame fork (abscls-il4e.12): with the halving too, whose passes then have
    //their least visits, 1 each, and leave no visits or no candidate to the rounds. --print writes the split's alone.
    for(int halving = 0; halving < 2; halving++)
    for(int64_t visits : {(int64_t)1, (int64_t)2, (int64_t)3, 2 * n}) {
      const string where = label + " (" + Global::int64ToString(n) + " views), maxVisits " +
                           Global::int64ToString(visits) + (halving == 1 ? ", the halving" : "");
      RootViews::Settings settings;
      settings.halving = halving == 1;
      json ret;
      RootViews::Choice choice;
      const bool suc = searchViews(nnEval, logger, root, visits, report, ret, choice, settings);
      if(print && halving == 0)
        printf("%s %s %s\n", where.c_str(), suc ? moveText(root, choice).c_str() : "none",
               suc ? ret.dump().c_str() : "");
      check(suc && choice.loc != Board::NULL_LOC, where + ": a response and a move");
      if(!suc || choice.loc == Board::NULL_LOC)
        continue;
      const Board chosen = inView(root.board, choice.view);
      check(root.hist.isLegal(chosen, choice.loc, root.pla), where + ": the move is legal in its view");
      check(childHash(chosen, choice.loc) == expectedChild, where + ": the move is the first pass's policy move");
      const json& infos = ret["moveInfos"];
      check(infos.size() == 1 && infos[0]["visits"] == 0 && infos[0]["edgeVisits"] == 0, where + ": one candidate, "
            "with no visits");
      check(infos.size() == 1 && infos[0]["pv"].size() == 1 && infos[0]["pv"][0] == infos[0]["move"] &&
              infos[0]["pvVisits"] == json::array({0}) && infos[0]["prior"].get<double>() > 0.0,
            where + ": its line is the move alone, with its prior");
      check(ret["checks"].empty() && ret["rootInfo"]["searches"] == n && ret["passes"].size() == (size_t)n,
            where + ": no check, and n passes");
      check(ret["rootInfo"]["visits"] == n, where + ": 1 visit a pass");
      const json& firstRoot = ret["passes"][0]["rootInfo"];
      for(const char* key : {"winrate", "scoreLead", "scoreSelfplay", "scoreStdev", "utility"})
        check(infos.size() == 1 && infos[0][key] == firstRoot[key] && ret["rootInfo"][key] == firstRoot[key],
              where + ": the first pass's root's " + key);
      check(infos.size() == 1 && infos[0]["lcb"] == firstRoot["winrate"], where + ": KataGo's bound of no visits");
    }

    //The root's ownership, with includeMovesOwnership.
    {
      RootViews::Report owned = report;
      owned.includeMovesOwnership = true;
      owned.includeMovesOwnershipStdev = true;
      json ret;
      RootViews::Choice choice;
      const bool suc = searchViews(nnEval, logger, root, 1, owned, ret, choice);
      const size_t points = (size_t)root.board.x_size * root.board.y_size;
      check(suc && ret["moveInfos"].size() == 1 && ret["moveInfos"][0]["ownership"].size() == points &&
              ret["moveInfos"][0]["ownershipStdev"].size() == points,
            label + ": with includeMovesOwnership, the candidate has an ownership");
    }

    //The searches with the manual interface of Search (Blueprints' engine protocol): each search's visits are
    //ceil(maxVisits x its share), as RootViews::search's searchFactor makes them.
    {
      const int64_t visits = 2;
      Search search(params(visits), nnEval, &logger, "testrootviews manual " + label);
      RootViews::Searches searches(root.board, root.hist, root.pla, root.views, RootViews::Settings(), report);
      json ret;
      RootViews::Choice choice;
      check(!searches.result(ret, choice), label + ": no response before a search");
      bool firstPlayout = true;
      int numSearches = 0;
      while(searches.next()) {
        numSearches++;
        search.setPosition(searches.pla(), searches.board(), searches.hist());
        search.beginSearch(false);
        SearchThread thread(0, search);
        const int64_t limit = (int64_t)std::ceil(visits * searches.share());
        int64_t done = search.getRootVisits();
        if(firstPlayout)
          check(!searches.result(ret, choice, &search), label + ": no response before the first playout");
        while(done < limit) {
          if(search.runSinglePlayout(thread, double(limit - done)))
            done++;
          if(firstPlayout) {
            firstPlayout = false;
            check(searches.result(ret, choice, &search) && choice.loc != Board::NULL_LOC &&
                    childHash(inView(root.board, choice.view), choice.loc) == expectedChild,
                  label + ": during the first pass, the policy move");
          }
        }
        search.endManualSearch(thread);
        check(searches.done(search, Board::NULL_LOC), label + ": each search gives an analysis");
      }
      check(numSearches == n, label + ": the passes alone");
      check(searches.result(ret, choice) && choice.loc != Board::NULL_LOC &&
              childHash(inView(root.board, choice.view), choice.loc) == expectedChild,
            label + ": at the end, the policy move");
    }

    //Above the threshold: the passes find candidates, and the checks run.
    for(int64_t visits : {2 * n + 1, 4 * n, 8 * n}) {
      const string where = label + " (" + Global::int64ToString(n) + " views), maxVisits " +
                           Global::int64ToString(visits);
      json ret;
      RootViews::Choice choice;
      const bool suc = searchViews(nnEval, logger, root, visits, report, ret, choice);
      if(print)
        printf("%s %s %s\n", where.c_str(), suc ? moveText(root, choice).c_str() : "none",
               suc ? ret.dump().c_str() : "");
      check(suc && choice.loc != Board::NULL_LOC, where + ": a response and a move");
      if(!suc || choice.loc == Board::NULL_LOC)
        continue;
      check(root.hist.isLegal(inView(root.board, choice.view), choice.loc, root.pla),
            where + ": the move is legal in its view");
      check(!ret["checks"].empty() && ret["moveInfos"][0]["visits"].get<int64_t>() > 0,
            where + ": candidates of the passes, and checks");
    }
    fprintf(stderr, "%s: %d views, the policy's move %s\n", label.c_str(), (int)n,
            Location::toString(expected, first).c_str());
  }

  //KataGame fork (abscls-il4e.12): the halving, with and without the child's views.
  HalvingCounts counts;
  //Without the child's views, the match's 2 candidates a pass. With them, 6: the positions' best moves are mostly
  //picks, whose child has one view, and the placements' children have several views or end the game. At the positions
  //of --children, with them, every move that a pass visited, with 256 visits a view and the root policy at temperature
  //10: the networks put their visits on picks there, so the placements, whose children have the opponent to move or
  //end the game, get visits only with a flatter policy, and the rounds' budget reaches them only with more visits.
  for(const Root& root : roots)
    for(bool childViews : {false, true})
      checkPlan(nnEval, logger, root, 16 * (int64_t)root.views.size(), childViews, childViews ? 6 : 2, 1.0, counts);
  for(const Root& root : childrenRoots) {
    checkPlan(nnEval, logger, root, 16 * (int64_t)root.views.size(), false, 2, 1.0, counts);
    checkPlan(nnEval, logger, root, 256 * (int64_t)root.views.size(), true, 100, 10.0, counts);
  }
  fprintf(stderr, "the halving: %d searches of roots, %d rounds, %d child searches in %d kept trees, %d of a move that "
          "only another view names and %d of the root's own; children of more views: %d where the root's player "
          "moves again, %d where the opponent moves; %d candidates whose child ends the game\n",
          counts.roots, counts.rounds, counts.childSearches, counts.keptTrees, counts.otherView, counts.ownView,
          counts.moreViewsSelf, counts.moreViewsOpponent, counts.ends);
  check(counts.otherView > 0 && counts.ownView > 0, "the halving: child searches of both kinds of move");
  if(!childrenFile.empty())
    check(counts.moreViewsSelf > 0 && counts.moreViewsOpponent > 0 && counts.ends > 0,
          "the halving: children of more views for both movers, and children that end the game");
  checkStops(nnEval, logger, roots[0]);

  delete nnEval;
  NeuralNet::globalCleanup();
  if(failures > 0) {
    fprintf(stderr, "testrootviews: %d failures\n", failures);
    return 1;
  }
  fprintf(stderr, "testrootviews: OK\n");
  return 0;
}
