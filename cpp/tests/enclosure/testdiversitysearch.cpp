// KataGame fork (2026-10-29): AZdb's diversity term in the search (Search::diversityWeight, program/azdb.h), on the
// build's game, which must give AZdb's statistics (GameInterface: Diversity, as Blueprints and Tak do). The engine
// repository's games/blueprints/docs/research/diversity-players.md, "The search". In a game whose turns have one action
// (Tak), the chains are the last 3 and 4 actions, and the transposition is P's two moves in both orders around the
// opponent's reply, then the same actions until the history holds neither order. The checks:
//   - member 0 with the term's settings (λ and a state) searches as the search without them: the same visits, values
//     and moves (w = 0);
//   - D on chains, where each depth allows one move, so that the searches with and without the term have the same
//     visits: at each node, the utility with the term less the utility without it is w s_P times the node's reward,
//     plus the average of w s_P times its head's return and its child's difference. The rewards are those of P's moves
//     only, and equal the rows' rewards of the same moves (AZdb::rowTargets). The head's return is output A where P
//     moves and output B where the opponent moves, and 0 at the game's end. The root has no reward. For P = each
//     player;
//   - a transposition: P's two moves in both orders (Blueprints: two edits, which change the hands only) reach one node
//     of the search's graph through other nodes, whose rewards differ. Each parent reads that node, and its value holds
//     its own reward once and no earlier one: KataGo's utility of its evaluation plus w s_P times its reward and its
//     head's return. The graph key holds the history planes, so in a game whose turns have one action the orders meet
//     only when the history holds neither: both orders reach one board, and the same actions follow until the keys
//     are equal (Tak: 5 actions, as its history holds 5 moves; abscls-shfz.37). At each depth after the root, the
//     search may play only the line's action, so that each order's line gets visits whatever the priors, and the node
//     is a leaf. The test fails when it finds none;
//   - on the game's last move, where every move ends the game, a member with w > 0 prefers the move with the larger
//     reward to the move that the search without the term prefers, and with the reward's sign turned the other move;
//   - a search of member 3 after a search of member 2 on the same evaluator reads member 3's evaluations only;
//   - self-play's kind of search with the term (every weighting that reads the utilities): at each node of its graph,
//     the node constant is w s_P times the reward of the move into it, and the values are finite;
//   - the reward's scale k = 100 (State's rewardScale) multiplies the rows' rewards and targets (AZdb::rowTargets) and
//     the search's node rewards alike: k times those of k = 1. On a chain, D holds with the scaled rewards;
//   - the refusals (no state, a model without the head, the eval cache, and a team without the state or the head),
//     and the tree's clear when P changes;
//   - the checks of the root's views (abscls-e0gz). On chains, a search of a candidate's child that continues P's
//     search (Search::diversityMoverIntoRoot) has the tree, the reward and the value of the candidate's node in P's
//     search, both where the opponent moves next and where P moves again. Without the setting (a search for the
//     child's player to move), the value differs. In a game with views, with RootViews::Searches on the positions of
//     POSITIONS, whose covers have several views: done() sets the setting for the checks only, a check's root has its
//     candidate's reward and P's term, a check of 1 visit has the value of its candidate's node of 1 visit in a pass
//     and the value of the term's formula, and the end of the searches leaves the setting off. RootViews::search (the
//     analysis engine's) answers with checks, and leaves the setting off at its end and when it stops during a check.
//     KataGame fork (abscls-il4e.12): the halving's searches on the same positions, without and with the child's views,
//     on the module's kept trees: each pass has P's term and no reward, and each child search, in each view of the
//     child, P's term and the reward of the candidate's move on the child in the rule's view, also in a set view (the
//     test counts those where the root's own board would give another reward). A child search of round 1 and 1 visit
//     in the rule's view has the reward and the value of its candidate's node of 1 visit in a pass. The caller's
//     search has the settings off at the end, and so has RootViews::search's bot.
//   - the statistics of a node that several paths reach (abscls-shfz.11): the search keeps the reward of the path that
//     created the node, so it counts the nodes whose statistics another path gives differently, and prints by how much
//     the statistics and the rewards differ. A game's statistic can read what its position's hash leaves out (Tak's
//     share of stack moves reads the move number). These nodes need no transposition around a reply: in Tak, paths of
//     other lengths reach them, or paths that differ before the history's reach.
//   - AZdb's team (abscls-hqyw.15, SearchParams::diversityTeam = value): the team's member is the member whose network
//     gives the player to move the highest value at the root, its search is that member's search, the members' values
//     come from one symmetry when the evaluator draws them at random, the response reports the member and each
//     member's raw winrate, and the config reads the team and refuses a member beside it;
//
//   testdiversitysearch MODEL MODEL_WITHOUT_HEAD [POSITIONS]
//
// MODEL is a network of the build's game of the inputs version 14 with the intrinsic value head, and
// MODEL_WITHOUT_HEAD one of the same version without it. Random networks do (python/enclosure_nn_check.py make
// -game GAME -inputs-version 14 [-intrinsic-head], then export_model_pytorch.py). POSITIONS is a file of positions as
// testrootviews reads them, by default tests/data/blueprints_root_views.txt (the test runs from katagame/cpp). The test
// builds with tests/enclosure/build.sh BUILD_DIR, with TESTS=testdiversitysearch, on a backend that computes the head
// (Eigen or CUDA). Its other positions come from random games with fixed seeds, and each search runs on one thread.
// Exit code 0 when every check holds.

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
#include "../../game/graphhash.h"
#include "../../neuralnet/nneval.h"
#include "../../program/azdb.h"
#include "../../program/rootviews.h"
#include "../../program/setup.h"
#include "../../search/asyncbot.h"
#include "../../search/search.h"
#include "../../search/searchnode.h"

using namespace std;
using State = AZdb::State<GameEncoding>;

static int failures = 0;

static void check(bool ok, const string& what) {
  if(!ok) {
    if(failures < 30)
      fprintf(stderr, "FAIL %s\n", what.c_str());
    failures++;
  }
}

static bool near(double a, double b, double tolerance = 1e-9) {
  return std::fabs(a - b) <= tolerance * std::max(1.0, std::fabs(a) + std::fabs(b));
}

//Whether a turn of the game has several actions (Blueprints' moves and edits).
static constexpr bool TURNS =
  GameInterface::turnMoves<GameRules>() > 1 || GameInterface::rules::HasContinuesMove<GameRules>::value;

//A position of a game.
struct Position {
  Board board;
  BoardHistory hist;
  Player pla() const { return hist.presumedNextMovePla; }
  bool legal(Loc loc) const { return hist.isLegal(board, loc, pla()); }
  Position after(Loc loc) const {
    Position p = *this;
    p.hist.makeBoardMoveAssumeLegal(p.board, loc, pla(), NULL);
    return p;
  }
  //The action that led here, and whether it ends a move (not a pick that waits for its drop).
  Loc lastLoc() const { return hist.moveHistory.back().loc; }
  Player lastPla() const { return hist.moveHistory.back().pla; }
  bool endsMove() const { return !GameInterface::continuesMove<GameRules>(board.pos); }
};

//A random game from the start of the game's standard board, or of another, to its end, the position after each action.
static vector<Position> randomGame(Rand& rand, const Board& board = Board()) {
  vector<Position> game = {Position{board, BoardHistory(board, P_BLACK, Rules(), 0)}};
  vector<Loc> legal;
  while(!game.back().hist.isGameFinished) {
    game.back().board.getLegalMoveLocs(legal);
    testAssert(!legal.empty());
    game.push_back(game.back().after(legal[rand.nextUInt((uint32_t)legal.size())]));
  }
  return game;
}

//Each statistic's mean and standard deviation over the game's positions, from both sides: a normalizer that keeps
//most of φ inside its clip.
static void normalization(const vector<Position>& game, vector<double>& mean, vector<double>& sd) {
  const int N = State::N;
  vector<double> x(N), sum(N, 0.0), squares(N, 0.0);
  int count = 0;
  for(const Position& p: game) {
    for(int player = 0; player < 2; player++) {
      GameInterface::diversityStatisticsOf<GameEncoding>(p.board.pos, player, x.data());
      for(int s = 0; s < N; s++) {
        sum[s] += x[s];
        squares[s] += x[s] * x[s];
      }
      count++;
    }
  }
  mean.assign(N, 0.0);
  sd.assign(N, 0.0);
  for(int s = 0; s < N; s++) {
    mean[s] = sum[s] / count;
    sd[s] = std::sqrt(std::max(0.0, squares[s] / count - mean[s] * mean[s]));
  }
}

//The test's member, with w > 0.
static const int MEMBER = 2;

//w = (1 - λ) / λ, and w s_P: the weight of the term with the sign of P in White's frame.
static double weightOf(double lambda) { return (1.0 - lambda) / lambda; }
static double signedWeight(Player P, double lambda) { return P == P_WHITE ? weightOf(lambda) : -weightOf(lambda); }

//A state where MEMBER's ψ is v and every other member's is 0, with ℓ0 = 2 |v| and the reward's scale k. MEMBER's
//nearest member is then member 0 (the lowest of equal distances), so its reward is k (1 - 1/8) / MOVES φ · v.
static shared_ptr<const State> memberState(
  const vector<double>& v, const vector<double>& mean, const vector<double>& sd, double k = 1.0
) {
  const int N = State::N;
  vector<double> psi((size_t)AZdb::NUM_MEMBERS * N, 0.0);
  double norm2 = 0.0;
  for(int s = 0; s < N; s++) {
    psi[(size_t)MEMBER * N + s] = v[s];
    norm2 += v[s] * v[s];
  }
  return make_shared<const State>(psi.data(), mean.data(), sd.data(), 2.0 * std::sqrt(norm2), k);
}

//φ of the move into p from the side of its mover, when it ends a move.
static bool phiOfMove(const State& state, const Position& p, vector<double>& phi) {
  vector<double> x(State::N);
  phi.assign(State::N, 0.0);
  return state.phiOfMove(p.board.pos, Board::indexOfPlayer(p.lastPla()), x.data(), phi.data());
}

//The member's reward of a move of P that gave the position after, whatever the history holds, as the search counts it
//(Search::computeDiversityRewardOfMove): 0 for a move that continues.
static double moveRewardFor(const State& state, int member, const Board& after, Player P) {
  vector<double> x(State::N), phi(State::N);
  if(!state.phiOfMove(after.pos, Board::indexOfPlayer(P), x.data(), phi.data()))
    return 0.0;
  return state.reward(member, phi.data());
}

//The member's reward of the move into p, as the search counts it for P: P's moves that end a move, else 0.
static double rewardFor(const State& state, int member, const Position& p, Player P) {
  if(p.hist.moveHistory.empty() || p.lastPla() != P)
    return 0.0;
  return moveRewardFor(state, member, p.board, P);
}

static SearchParams params(int64_t visits, int member, double lambda) {
  SearchParams p;
  p.maxVisits = visits;
  p.numThreads = 1;
  p.useGraphSearch = true;
  p.valueWeightExponent = 0.0;  //plain averages, for the chains' arithmetic
  p.diversityMember = member;
  p.diversityLambda = lambda;
  return p;
}

//Self-play's kind of search (configs/training/selfplay_blueprints.cfg): every weighting that reads the utilities.
static SearchParams selfplayParams(int64_t visits, int member, double lambda) {
  SearchParams p = params(visits, member, lambda);
  p.dynamicScoreUtilityFactor = 0.4;
  p.cpuctUtilityStdevScale = 0.85;
  p.valueWeightExponent = 0.5;
  p.useNoisePruning = true;
  p.subtreeValueBiasFactor = 0.3;
  p.subtreeValueBiasWeightExponent = 0.8;
  p.fpuParentWeightByVisitedPolicy = true;
  p.fpuParentWeightByVisitedPolicyPow = 2.0;
  p.useUncertainty = true;
  return p;
}

//The moves that a search may play: allowed[i] = (move, the first depth from the root that may play it). The search
//avoids every other move (Search::setAvoidMoveUntilByLoc), and its root policy is rescaled over the root's allowed
//moves, so that each gets visits.
static vector<int> onlyMoves(const vector<pair<Loc, int>>& allowed) {
  vector<int> until(Board::NUM_MOVE_LOCS, 1 << 20);
  for(const pair<Loc, int>& a: allowed)
    until[a.first] = a.second;
  return until;
}

//The moves of a chain along line: line[j + 1]'s action at depth j.
static vector<pair<Loc, int>> chainMoves(const vector<Position>& line) {
  vector<pair<Loc, int>> allowed;
  for(size_t j = 0; j + 1 < line.size(); j++)
    allowed.push_back({line[j + 1].lastLoc(), (int)j});
  return allowed;
}

//Whether a search that may play mine (the root's player) and theirs (the opponent) has, from depth 1 on along line,
//line[j + 1]'s action as its only legal move at each depth j, and none at line's end: so that its nodes from depth 1 on
//form a chain. A game's actions can name other moves at other positions (Blueprints' actions are in the mover's view),
//so an action of an earlier depth can be legal again.
static bool chainBelow(
  const vector<Position>& line, const vector<pair<Loc, int>>& mine, const vector<pair<Loc, int>>& theirs
) {
  for(size_t j = 1; j < line.size(); j++) {
    const bool end = j + 1 == line.size();
    if(line[j].hist.isGameFinished)
      return end;
    int legal = 0;
    bool next = false;
    for(const pair<Loc, int>& a: line[j].pla() == line[0].pla() ? mine : theirs)
      if(a.second <= (int)j && line[j].legal(a.first)) {
        legal++;
        next = next || (!end && a.first == line[j + 1].lastLoc());
      }
    if(legal != (end ? 0 : 1) || (!end && !next))
      return false;
  }
  return true;
}

static bool chainBelow(const vector<Position>& line, const vector<pair<Loc, int>>& allowed) {
  return chainBelow(line, allowed, allowed);
}

//untilOther, when given, is the avoided moves of the root's opponent, and until those of the root's player.
static unique_ptr<Search> newSearch(
  NNEvaluator* nnEval, Logger& logger, const SearchParams& p, const Position& root,
  const shared_ptr<const State>& state,
  const vector<int>& until, const vector<int>& untilOther = vector<int>()
) {
  unique_ptr<Search> search = make_unique<Search>(p, nnEval, &logger, "testdiversitysearch");
  search->setPosition(root.pla(), root.board, root.hist);
  search->setDiversityState(state);
  if(!until.empty()) {
    const vector<int>& other = untilOther.empty() ? until : untilOther;
    search->setAvoidMoveUntilByLoc(root.pla() == P_BLACK ? until : other, root.pla() == P_BLACK ? other : until);
    search->setAvoidMoveUntilRescaleRoot(true);
  }
  return search;
}

static unique_ptr<Search> runSearch(
  NNEvaluator* nnEval, Logger& logger, const SearchParams& p, const Position& root,
  const shared_ptr<const State>& state,
  const vector<int>& until = vector<int>(), const vector<int>& untilOther = vector<int>()
) {
  unique_ptr<Search> search = newSearch(nnEval, logger, p, root, state, until, untilOther);
  search->runWholeSearch(root.pla());
  return search;
}

struct Child {
  const SearchNode* node;
  Loc loc;
  int64_t edgeVisits;
};

static vector<Child> childrenOf(const SearchNode& node) {
  vector<Child> out;
  ConstSearchNodeChildrenReference children = node.getChildren();
  for(int i = 0; i < children.getCapacity(); i++) {
    const SearchNode* child = children[i].getIfAllocated();
    if(child == NULL)
      break;
    out.push_back({child, children[i].getMoveLoc(), children[i].getEdgeVisits()});
  }
  return out;
}

static double utilityOf(const SearchNode& node) { return node.stats.utilityAvg.load(); }
static int64_t visitsOf(const SearchNode& node) { return node.stats.visits.load(); }

//Each node of the search's graph once, with its position.
static void forEachNode(const Search& search, const function<void(const SearchNode&, const Position&)>& f) {
  set<const SearchNode*> seen;
  vector<pair<const SearchNode*, Position>> stack = {{search.rootNode, Position{search.rootBoard, search.rootHistory}}};
  while(!stack.empty()) {
    pair<const SearchNode*, Position> top = std::move(stack.back());
    stack.pop_back();
    if(!seen.insert(top.first).second)
      continue;
    f(*top.first, top.second);
    for(const Child& c: childrenOf(*top.first))
      stack.push_back({c.node, top.second.after(c.loc)});
  }
}

//Self-play's kind of search of the member at root on the state searchState, 200 visits: at each node of its graph, of
//either player's moves, the node constant is scale times w s_P times the reward of the move into it on the state
//rewardState (none at the root), and the values are finite. Adds the nodes, and the nodes with a reward, to nodes and
//rewarded.
static void selfplayRewardsTest(
  NNEvaluator* nnEval, Logger& logger, const Position& root, int member, double lambda,
  const shared_ptr<const State>& searchState, const State& rewardState, double scale, const string& label, int& nodes,
  int& rewarded
) {
  const Player P = root.pla();
  unique_ptr<Search> search = runSearch(nnEval, logger, selfplayParams(200, member, lambda), root, searchState);
  check(visitsOf(*search->rootNode) >= 200, label + ": its visits");
  forEachNode(*search, [&](const SearchNode& node, const Position& p) {
    const bool isRoot = &node == search->rootNode;
    const double want = isRoot ? 0.0 : scale * signedWeight(P, lambda) * rewardFor(rewardState, member, p, P);
    check(near(node.diversityReward, want), label + ": a node's reward");
    check(std::isfinite(utilityOf(node)), label + ": a finite utility");
    nodes++;
    if(node.diversityReward != 0.0)
      rewarded++;
  });
}

static string where(const string& label, int depth) { return label + " depth " + Global::intToString(depth); }

//D on a chain: line[0] is the root and line[j] the position after j actions (chainBelow holds). Depth j allows only
//action j, so that each node has one child, and the searches with and without the term (λ = 1, the same member, so
//the same evaluations) have the same visits. At the chain's end, a node that does not end the game repeats its own
//evaluation.
static void chainTest(
  NNEvaluator* nnEval, Logger& logger, const vector<Position>& line, int member, double lambda,
  const shared_ptr<const State>& state, int64_t visits, const string& label
) {
  const int k = (int)line.size() - 1;
  const vector<pair<Loc, int>> allowed = chainMoves(line);
  testAssert(k >= 1 && chainBelow(line, allowed));
  const vector<int> until = onlyMoves(allowed);
  unique_ptr<Search> with = runSearch(nnEval, logger, params(visits, member, lambda), line[0], state, until);
  unique_ptr<Search> without = runSearch(nnEval, logger, params(visits, member, 1.0), line[0], state, until);

  const Player P = line[0].pla();
  const double wP = signedWeight(P, lambda);
  check(with->diversityWeight == weightOf(lambda) && without->diversityWeight == 0.0, label + ": the weights");

  //The nodes of the chains, the root first.
  vector<const SearchNode*> nodes = {with->rootNode}, nodes0 = {without->rootNode};
  for(int j = 0; j < k; j++) {
    vector<Child> c = childrenOf(*nodes[j]), c0 = childrenOf(*nodes0[j]);
    if(c.size() != 1 || c0.size() != 1 || c[0].loc != allowed[j].first || c0[0].loc != allowed[j].first ||
       c[0].edgeVisits != visitsOf(*c[0].node)) {
      check(false, where(label + ": not a chain at", j));
      return;
    }
    nodes.push_back(c[0].node);
    nodes0.push_back(c0[0].node);
  }
  check(childrenOf(*nodes[k]).empty() && visitsOf(*nodes[k]) >= 1, label + ": the end is a leaf with visits");

  //The rewards: the search's node constants are the rows' rewards of the same moves (rowTargets: ownReward), as
  //members of the same member on both sides.
  vector<double> reward(k + 1, 0.0);
  for(int j = 1; j <= k; j++)
    reward[j] = rewardFor(*state, member, line[j], P);
  AZdb::Targets targets;
  const int members[2] = {member, member};
  AZdb::rowTargets<GameEncoding>(
    [&](int j) -> const GameRules::Position& { return line[j].board.pos; }, k, line[k].hist.isGameFinished, members,
    *state, NULL, NULL, targets);
  int rewarded = 0;
  for(int j = 1; j <= k; j++) {
    const double rowReward = line[j].lastPla() == P ? targets.ownReward[j - 1] : 0.0;
    check(near(reward[j], rowReward, 1e-6), where(label + ": the row's reward at", j));
    check(near(nodes[j]->diversityReward, wP * reward[j]), where(label + ": the node's reward at", j));
    check(nodes0[j]->diversityReward == 0.0, where(label + ": no reward without the term at", j));
    if(reward[j] != 0.0)
      rewarded++;
  }
  check(nodes[0]->diversityReward == 0.0, label + ": the root has no reward");
  check(rewarded > 0, label + ": some move has a reward");

  //D from the end back to the root.
  auto headOf = [&](int j) {
    const NNOutput* nnOutput = nodes[j]->getNNOutput();
    check(nnOutput != NULL && nnOutput->hasIntrinsic, where(label + ": the head's outputs at", j));
    if(nnOutput == NULL)
      return 0.0;
    return (double)(nodes[j]->nextPla == P ? nnOutput->intrinsicA : nnOutput->intrinsicB);
  };
  vector<double> expected(k + 1);
  expected[k] = wP * reward[k] + (line[k].hist.isGameFinished ? 0.0 : wP * headOf(k));
  for(int j = k - 1; j >= 0; j--) {
    const SearchNode& child = *nodes[j + 1];
    const double childWeight = child.stats.getChildWeight(visitsOf(child));
    expected[j] = wP * reward[j] + (wP * headOf(j) + childWeight * expected[j + 1]) / (1.0 + childWeight);
  }
  for(int j = 0; j <= k; j++) {
    check(visitsOf(*nodes[j]) == visitsOf(*nodes0[j]), where(label + ": the same visits at", j));
    const double measured = utilityOf(*nodes[j]) - utilityOf(*nodes0[j]);
    check(near(measured, expected[j]), where(label + ": D at", j) + " (" + Global::doubleToString(measured) + " vs " +
          Global::doubleToString(expected[j]) + ")");
  }
}

//The positions of a game from its action from to its end.
static vector<Position> lineOf(const vector<Position>& game, int from) {
  return vector<Position>(game.begin() + from, game.end());
}

//The key of the search's graph for a position: the game's repetition bound is always exceeded
//(Board::simpleRepetitionBoundGt), so GraphHash::getGraphHash keys each node by its state alone.
static Hash128 graphKey(const Position& p) {
  return GraphHash::getStateHash(p.hist, p.pla(), SearchParams().drawEquivalentWinsForWhite);
}

//The moves at p that the search can play: those of the network's policy. A game's encoding can keep one of several
//actions that give one position (Blueprints' does), though the rules allow each.
static vector<Loc> searchableMoves(NNEvaluator* nnEval, const Position& p) {
  NNResultBuf buf;
  nnEval->evaluate(p.board, p.hist, p.pla(), MiscNNInputParams(), buf, false, false);
  vector<Loc> legal, out;
  p.board.getLegalMoveLocs(legal);
  for(Loc loc: legal)
    if(buf.result->policy()[buf.result->getPos(loc, p.board)] >= 0.0f)
      out.push_back(loc);
  return out;
}

static bool searchable(NNEvaluator* nnEval, const Position& p, Loc loc) {
  const vector<Loc> moves = searchableMoves(nnEval, p);
  return std::find(moves.begin(), moves.end(), loc) != moves.end();
}

//A random move at p of two actions that the search can play: one that does not end a move, then one that ends it
//(Blueprints: an edit, a pick and its drop). Empty when none turns up.
static vector<Loc> twoActionMove(NNEvaluator* nnEval, const Position& p, Rand& rand) {
  vector<Loc> firsts = searchableMoves(nnEval, p);
  for(int tries = 0; tries < 300 && !firsts.empty(); tries++) {
    const size_t i = rand.nextUInt((uint32_t)firsts.size());
    const Loc first = firsts[i];
    firsts[i] = firsts.back();
    firsts.pop_back();
    const Position q = p.after(first);
    if(q.endsMove() || q.hist.isGameFinished)
      continue;
    const vector<Loc> seconds = searchableMoves(nnEval, q);
    for(int tries2 = 0; tries2 < 20 && !seconds.empty(); tries2++) {
      const Loc second = seconds[rand.nextUInt((uint32_t)seconds.size())];
      if(q.after(second).endsMove())
        return {first, second};
    }
  }
  return vector<Loc>();
}

//The positions along actions from p, or none when one of them is not legal.
static vector<Position> play(const Position& p, const vector<Loc>& actions) {
  vector<Position> line = {p};
  for(Loc loc: actions) {
    if(line.back().hist.isGameFinished || !line.back().legal(loc))
      return vector<Position>();
    line.push_back(line.back().after(loc));
  }
  return line;
}

//A transposition: a position R of the game where P's two moves of two actions each (twoActionMove), m1 then m2 and m2
//then m1, reach one node of the search's graph through other nodes (Blueprints: two edits of other blueprints, which
//change the hands only). one and two are the positions along both orders, whose every action the search can play.
//False when the game has none.
static bool commutingMoves(
  NNEvaluator* nnEval, const vector<Position>& game, Rand& rand, vector<Position>& one, vector<Position>& two
) {
  for(size_t i = 10; i + 10 < game.size(); i++) {
    const Position& R = game[i];
    if(!R.endsMove())
      continue;
    const Player P = R.pla();
    for(int tries = 0; tries < 5; tries++) {
      const vector<Loc> m1 = twoActionMove(nnEval, R, rand);
      if(m1.empty())
        break;
      const vector<Position> after1 = play(R, m1);
      if(after1.back().pla() != P || after1.back().hist.isGameFinished)
        continue;
      const vector<Loc> m2 = twoActionMove(nnEval, after1.back(), rand);
      if(m2.empty())
        continue;
      vector<Loc> order1 = m1, order2 = m2;
      order1.insert(order1.end(), m2.begin(), m2.end());
      order2.insert(order2.end(), m1.begin(), m1.end());
      one = play(R, order1);
      two = play(R, order2);
      if(one.size() != 5 || two.size() != 5 || two[1].endsMove() || !two[2].endsMove() || two[3].endsMove() ||
         !two[4].endsMove() || two[4].hist.isGameFinished || graphKey(one[4]) != graphKey(two[4]) ||
         graphKey(one[2]) == graphKey(two[2]))
        continue;
      bool all = true;
      for(int j = 0; j < 4 && all; j++)
        all = searchable(nnEval, one[j], one[j + 1].lastLoc()) && searchable(nnEval, two[j], two[j + 1].lastLoc());
      if(all)
        return true;
    }
  }
  return false;
}

//The moves of a search from the root of lines that may follow only the lines: each line's action at depth j from depth
//j on (the least such depth when the lines share an action). mine are the moves of the root's player, theirs those of
//the other player.
static void lineMoves(
  const vector<const vector<Position>*>& lines, vector<pair<Loc, int>>& mine, vector<pair<Loc, int>>& theirs
) {
  const Player P = (*lines[0])[0].pla();
  map<Loc, int> m, t;
  for(const vector<Position>* line: lines)
    for(size_t j = 0; j + 1 < line->size(); j++) {
      map<Loc, int>& depths = (*line)[j + 1].lastPla() == P ? m : t;
      const Loc loc = (*line)[j + 1].lastLoc();
      if(depths.count(loc) == 0 || depths[loc] > (int)j)
        depths[loc] = (int)j;
    }
  mine.assign(m.begin(), m.end());
  theirs.assign(t.begin(), t.end());
}

//A transposition of a game whose turns have one action: a position R of the game where P's two moves m1 and m2 around
//the opponent's reply x, in the orders m1 x m2 and m2 x m1, reach one board, and the same actions after them reach one
//node of the search's graph through other nodes. The graph key holds the history planes (input_hash), so the orders
//meet only where the history holds neither: the actions after them go on until the keys are equal (Tak: 5 actions, as
//its history holds 5 moves). one and two are the positions along both lines, and a search of R that may play only the
//lines' moves (lineMoves) follows each line alone to a leaf. False when the game has none.
static bool commutingMovesAroundAReply(
  NNEvaluator* nnEval, const vector<Position>& game, Rand& rand, vector<Position>& one, vector<Position>& two
) {
  const int MAX_AFTER = 8;
  for(size_t i = 2; i + 10 < game.size(); i++) {
    const Position& R = game[i];
    for(int tries = 0; tries < 20; tries++) {
      const vector<Loc> moves = searchableMoves(nnEval, R);
      const Loc m1 = moves[rand.nextUInt((uint32_t)moves.size())], m2 = moves[rand.nextUInt((uint32_t)moves.size())];
      const Position after1 = R.after(m1);
      if(m1 == m2 || after1.hist.isGameFinished)
        continue;
      const vector<Loc> replies = searchableMoves(nnEval, after1);
      const Loc x = replies[rand.nextUInt((uint32_t)replies.size())];
      one = play(R, {m1, x, m2});
      two = play(R, {m2, x, m1});
      if(one.size() != 4 || two.size() != 4 || one[3].board.pos_hash != two[3].board.pos_hash)
        continue;
      //The same actions on both lines, until the keys are equal.
      while(graphKey(one.back()) != graphKey(two.back()) && (int)one.size() < 4 + MAX_AFTER &&
            !one.back().hist.isGameFinished) {
        const vector<Loc> next = searchableMoves(nnEval, one.back());
        const Loc y = next.empty() ? Board::NULL_LOC : next[rand.nextUInt((uint32_t)next.size())];
        if(y == Board::NULL_LOC || !two.back().legal(y))
          break;
        one.push_back(one.back().after(y));
        two.push_back(two.back().after(y));
      }
      const int LAST = (int)one.size() - 1;
      bool meetLast = graphKey(one[LAST]) == graphKey(two[LAST]);  //at the lines' end only
      for(int j = 1; j < LAST && meetLast; j++)
        meetLast = graphKey(one[j]) != graphKey(two[j]);
      if(!meetLast || one[LAST].hist.isGameFinished || two[LAST].hist.isGameFinished)
        continue;
      vector<pair<Loc, int>> mine, theirs;
      lineMoves({&one, &two}, mine, theirs);
      if(!chainBelow(one, mine, theirs) || !chainBelow(two, mine, theirs))
        continue;
      bool all = true;
      for(int j = 0; j < LAST && all; j++)
        all = searchable(nnEval, one[j], one[j + 1].lastLoc()) && searchable(nnEval, two[j], two[j + 1].lastLoc());
      if(all)
        return true;
    }
  }
  return false;
}

//The moves at p that end the game: those of the last move's check.
static int endingMoves(const Position& p) {
  vector<Loc> legal;
  p.board.getLegalMoveLocs(legal);
  int ending = 0;
  for(Loc loc: legal)
    ending += p.after(loc).hist.isGameFinished ? 1 : 0;
  return ending;
}

//What the paths to one node give (transposedStatisticsTest).
struct TransposedCounts {
  int searches = 0, nodes = 0;
  int transposed = 0;    //nodes that several edges of the searched graph lead into
  int otherNumber = 0;   //of them, nodes that paths of another number of moves reach
  int differ = 0;        //of them, nodes of another statistic on some path
  //The largest differences of a statistic and of a reward, and the largest node constant.
  double statistic = 0.0, reward = 0.0, largest = 0.0;
  int64_t visits = 0, differVisits = 0;  //the visits of the nodes, and of those that differ
};

//A search of member at root: each node's statistics and reward on the paths that reach it, one path for each number of
//moves played, against those of the least number.
static void countTransposed(
  const Search& search, const Position& root, int member, const shared_ptr<const State>& state, TransposedCounts& counts
) {
  const Player P = root.pla();
  map<const SearchNode*, set<const SearchNode*>> parents;
  map<const SearchNode*, map<int, Position>> byNumber;  //one position of each number of moves played
  vector<pair<const SearchNode*, Position>> stack = {{search.rootNode, root}};
  byNumber[search.rootNode].emplace(GameRules::moves_played(root.board.pos), root);
  while(!stack.empty()) {
    const pair<const SearchNode*, Position> top = std::move(stack.back());
    stack.pop_back();
    for(const Child& c: childrenOf(*top.first)) {
      parents[c.node].insert(top.first);
      Position after = top.second.after(c.loc);
      const int number = GameRules::moves_played(after.board.pos);
      if(byNumber[c.node].emplace(number, after).second)
        stack.push_back({c.node, std::move(after)});
    }
  }
  vector<double> x(State::N), first(State::N), phi(State::N);
  for(const auto& [node, positions]: byNumber) {
    counts.nodes++;
    counts.visits += visitsOf(*node);
    counts.largest = std::max(counts.largest, std::fabs(node->diversityReward));
    if(parents[node].size() < 2 && positions.size() < 2)
      continue;
    counts.transposed++;
    if(positions.size() < 2)
      continue;
    counts.otherNumber++;
    double most = 0.0, mostReward = 0.0;
    const Position& p0 = positions.begin()->second;
    const int player = Board::indexOfPlayer(p0.lastPla());
    GameInterface::diversityStatisticsOf<GameEncoding>(p0.board.pos, player, first.data());
    for(const auto& entry: positions) {
      const Position& p = entry.second;
      GameInterface::diversityStatisticsOf<GameEncoding>(p.board.pos, player, x.data());
      for(int s = 0; s < State::N; s++)
        most = std::max(most, std::fabs(x[s] - first[s]));
      mostReward = std::max(mostReward, std::fabs(rewardFor(*state, member, p, P) - rewardFor(*state, member, p0, P)));
    }
    if(most > 0.0) {
      counts.differ++;
      counts.differVisits += visitsOf(*node);
      counts.statistic = std::max(counts.statistic, most);
      counts.reward = std::max(counts.reward, mostReward);
    }
  }
  counts.searches++;
}

//In Tak, a position R where the player to move has a placement m, and each player has a stack move of one piece by one
//square that the next move of theirs takes back, so that m reaches one node after the 4 stack moves and without them. A
//search that may play only these moves, and the counts of its nodes. False when the game has no such position.
static bool constructedTransposition(
  NNEvaluator* nnEval, Logger& logger, const vector<Position>& game, int member, double lambda,
  const shared_ptr<const State>& state, TransposedCounts& counts
) {
  const string forth = "+-><", back = "-+<>";
  auto textOf = [](const Position& p, Loc loc) { return Location::toString(loc, p.board); };
  //The stack moves of one piece by one square, such as c3>, and the move of p that the text names, if any.
  auto steps = [&](const Position& p) {
    vector<Loc> legal, out;
    p.board.getLegalMoveLocs(legal);
    for(Loc loc: legal) {
      const string text = textOf(p, loc);
      if(text.size() == 3 && forth.find(text[2]) != string::npos)
        out.push_back(loc);
    }
    return out;
  };
  auto named = [&](const Position& p, const string& name) {
    vector<Loc> legal;
    p.board.getLegalMoveLocs(legal);
    for(Loc loc: legal)
      if(textOf(p, loc) == name)
        return loc;
    return Board::NULL_LOC;
  };
  auto reverse = [&](const string& text) {
    const size_t d = forth.find(text[2]);
    const int dx[4] = {0, 0, 1, -1}, dy[4] = {1, -1, 0, 0};
    return string(1, (char)(text[0] + dx[d])) + (char)(text[1] + dy[d]) + back[d];
  };
  for(size_t i = 6; i + 6 < game.size(); i++) {
    const Position& R = game[i];
    for(Loc s1: steps(R)) {
      const Position a = R.after(s1);
      if(a.hist.isGameFinished)
        continue;
      for(Loc t1: steps(a)) {
        const Position b = a.after(t1);
        const Loc s2 = b.hist.isGameFinished ? Board::NULL_LOC : named(b, reverse(textOf(R, s1)));
        if(s2 == Board::NULL_LOC)
          continue;
        const Position c = b.after(s2);
        const Loc t2 = c.hist.isGameFinished ? Board::NULL_LOC : named(c, reverse(textOf(a, t1)));
        if(t2 == Board::NULL_LOC)
          continue;
        const Position d = c.after(t2);
        if(d.hist.isGameFinished)
          continue;
        vector<Loc> legal;
        R.board.getLegalMoveLocs(legal);
        for(Loc m: legal) {
          if(textOf(R, m).size() != 2 || !d.legal(m))
            continue;
          const Position n1 = R.after(m), n2 = d.after(m);
          if(n1.hist.isGameFinished || graphKey(n1) != graphKey(n2))
            continue;
          SearchParams p = params(400, member, lambda);
          p.rootPolicyTemperature = p.rootPolicyTemperatureEarly = 1000.0;
          p.rootFpuReductionMax = 0.0;
          unique_ptr<Search> search = runSearch(
            nnEval, logger, p, R, state, onlyMoves({{m, 0}, {s1, 0}, {s2, 0}}), onlyMoves({{t1, 0}, {t2, 0}}));
          countTransposed(*search, R, member, state, counts);
          if(counts.otherNumber > 0) {
            //The node's constant is the reward of the path that created it, one of the two.
            for(const Child& child: childrenOf(*search->rootNode))
              if(child.loc == m) {
                const double wP = signedWeight(R.pla(), lambda);
                const double r1 = wP * rewardFor(*state, member, n1, R.pla());
                const double r2 = wP * rewardFor(*state, member, n2, R.pla());
                check(near(child.node->diversityReward, r1) || near(child.node->diversityReward, r2),
                      "the constructed transposition: the node's constant is a path's reward");
                printf("the constructed transposition: at action %d, %s after 0 and after 4 stack moves: the rewards "
                       "times w are %.6f and %.6f, the node's constant is %.6f\n", (int)i, textOf(R, m).c_str(), r1,
                       r2, child.node->diversityReward);
              }
            return true;
          }
        }
      }
    }
  }
  return false;
}

static void printTransposed(const char* label, const TransposedCounts& c, double lambda) {
  printf("the paths to a node, %s: %d searches, %d nodes, %d that several edges lead into, %d of them by paths of "
         "other numbers of moves, %d of these with another statistic on some path (%.4f%% of the nodes, %.4f%% of the "
         "visits): a statistic by up to %.4f, a reward by up to %.6f (the largest node constant is %.6f, w is %.4f)\n",
         label, c.searches, c.nodes, c.transposed, c.otherNumber, c.differ, 100.0 * c.differ / std::max(1, c.nodes),
         100.0 * c.differVisits / std::max((int64_t)1, c.visits), c.statistic, c.reward, c.largest, weightOf(lambda));
}

//The utility of p's network evaluation alone, as the search without the term counts a leaf: a search of one visit at p.
static double nnUtility(NNEvaluator* nnEval, Logger& logger, const Position& p, int member) {
  return utilityOf(*runSearch(nnEval, logger, params(1, member, 1.0), p, nullptr)->rootNode);
}

//The child position of the move loc on board, by its hash: the same position whatever view named the move.
static Hash128 childHash(const Board& board, Loc loc) {
  GameRules::Position p = board.pos;
  GameRules::play(p, Board::actionOfMoveLoc(loc));
  return GameRules::hash(p);
}

//A check of the root's views on a chain (abscls-e0gz): line[0] is a root of P, line[1] the child of its candidate move
//m, and the nodes below form a chain (chainBelow). A pass at line[0] that may play only the chain gives m's node. A
//check is a search of line[1] that continues P's search (Search::diversityMoverIntoRoot = P), on the chain below and
//with the node's visits: its tree is the node's subtree, node by node, so its root has the node's reward and value.
//The search of line[1] without the setting counts the term of its player to move and no reward at its root: its value
//differs where the opponent moves next, or where m has a reward. Adds the chain to opponentNext or playerNext.
static void chainCheckTest(
  NNEvaluator* nnEval, Logger& logger, const vector<Position>& line, int member, double lambda,
  const shared_ptr<const State>& state, int64_t visits, const string& label, int& opponentNext, int& playerNext
) {
  const Player P = line[0].pla();
  unique_ptr<Search> pass =
    runSearch(nnEval, logger, params(visits, member, lambda), line[0], state, onlyMoves(chainMoves(line)));
  const vector<Child> c = childrenOf(*pass->rootNode);
  if(c.size() != 1 || c[0].loc != line[1].lastLoc()) {
    check(false, label + ": the pass's one child");
    return;
  }
  const SearchNode& node = *c[0].node;
  const vector<int> until = onlyMoves(chainMoves(lineOf(line, 1)));
  const SearchParams p = params(visitsOf(node), member, lambda);
  unique_ptr<Search> checked = newSearch(nnEval, logger, p, line[1], state, until);
  checked->diversityMoverIntoRoot = P;
  checked->runWholeSearch(line[1].pla());
  const SearchNode& root = *checked->rootNode;
  check(pass->diversityPla == P && checked->diversityPla == P, label + ": P's term in the pass and in the check");
  //The two chains, node by node, from m's node and from the check's root.
  const SearchNode* a = &node;
  const SearchNode* b = &root;
  for(int depth = 0; a != NULL && b != NULL; depth++) {
    check(visitsOf(*a) == visitsOf(*b) && a->diversityReward == b->diversityReward &&
            near(utilityOf(*a), utilityOf(*b)),
          where(label + ": the check's chain is the pass's, at", depth));
    const vector<Child> ca = childrenOf(*a), cb = childrenOf(*b);
    const bool one = ca.size() == 1 && cb.size() == 1 && ca[0].loc == cb[0].loc;
    check(one || (ca.empty() && cb.empty()), where(label + ": one child or none in both, at", depth));
    a = one ? ca[0].node : NULL;
    b = one ? cb[0].node : NULL;
  }
  const double reward = signedWeight(P, lambda) * moveRewardFor(*state, member, line[1].board, P);
  check(near(node.diversityReward, reward) && root.diversityReward == node.diversityReward,
        label + ": the check's root has m's reward");
  check(near(utilityOf(root), utilityOf(node)), label + ": the check's value is m's value in the pass (" +
        Global::doubleToString(utilityOf(root)) + " vs " + Global::doubleToString(utilityOf(node)) + ")");
  unique_ptr<Search> before = runSearch(nnEval, logger, p, line[1], state, until);
  const bool opponent = line[1].pla() != P;
  check(before->diversityPla == line[1].pla() && before->rootNode->diversityReward == 0.0,
        label + ": without the setting, the term of the player to move and no reward at the root");
  if(opponent || node.diversityReward != 0.0)
    check(!near(utilityOf(*before->rootNode), utilityOf(node)), label + ": without the setting, another value");
  (opponent ? opponentNext : playerNext)++;
}

//What the checks of the root's views with RootViews::Searches covered.
struct ViewCounts {
  int roots = 0;
  int passes = 0;
  int checks = 0;
  int opponentNext = 0;  //checks where the opponent moves next
  int compared[2] = {0, 0};  //checks of 1 visit compared with their candidate's node of 1 visit: P next, opponent next
  int differ = 0;  //such checks with another value, without the setting
};

//The searches of the root's views at p, a root of P whose cover has several views, as RootViews::Searches gives them,
//with the manual interface of Search: each pass of 4 visits, each check of 1. With the setting (withSetting), each
//search begins with done()'s setting: off for the passes, P for the checks. A check's root then has P's term and its
//candidate's reward, and its value of 1 visit is KataGo's utility of its evaluation plus w s_P times the reward and
//P's head return there (output A where P moves, B where the opponent moves). Its candidate's node of 1 visit in a
//pass has the same value. Without it (each check for its player to move), the checks are counted where their value
//differs. The setting is off after the last search.
static void searchesTest(
  NNEvaluator* nnEval, Logger& logger, const Position& p, int member, double lambda,
  const shared_ptr<const State>& state, bool withSetting, const string& label, ViewCounts& counts
) {
  const Player P = p.pla();
  const double wP = signedWeight(P, lambda);
  const vector<string> views = RootViews::cover(p.board);
  Search search(params(1, member, lambda), nnEval, &logger, "testdiversitysearch " + label);
  search.setDiversityState(state);
  RootViews::Searches searches(p.board, p.hist, P, views, RootViews::Settings(), RootViews::Report());
  //Each pass's root children by their child positions: their visits, rewards and values.
  struct Seen {
    int64_t visits;
    double reward;
    double utility;
  };
  map<Hash128, Seen> passChildren;
  int n = 0;
  for(; searches.next(); n++) {
    const bool isCheck = n >= (int)views.size();
    check(search.diversityMoverIntoRoot == (isCheck ? P : C_EMPTY), label + ": done()'s setting for the next search");
    if(!withSetting)
      search.diversityMoverIntoRoot = C_EMPTY;
    search.setPosition(searches.pla(), searches.board(), searches.hist());
    search.beginSearch(false);
    {
      SearchThread thread(0, search);
      const int64_t limit = isCheck ? 1 : 4;
      int64_t done = search.getRootVisits();
      while(done < limit)
        if(search.runSinglePlayout(thread, double(limit - done)))
          done++;
      search.endManualSearch(thread);
    }
    const SearchNode& root = *search.rootNode;
    if(!isCheck) {
      counts.passes++;
      check(search.diversityPla == P && root.diversityReward == 0.0,
            label + ": a pass of P's term, no reward at its root");
      for(const Child& c: childrenOf(root))
        passChildren[childHash(searches.board(), c.loc)] = {visitsOf(*c.node), c.node->diversityReward,
                                                           utilityOf(*c.node)};
    }
    else {
      counts.checks++;
      const bool opponent = searches.pla() != P;
      counts.opponentNext += opponent ? 1 : 0;
      const auto seen = passChildren.find(GameRules::hash(searches.board().pos));
      check(seen != passChildren.end(), label + ": a check's root is a child of a pass");
      const bool comparable = seen != passChildren.end() && seen->second.visits == 1 && visitsOf(root) == 1;
      if(withSetting) {
        const double reward = wP * moveRewardFor(*state, member, searches.board(), P);
        check(search.diversityPla == P, label + ": a check of P's term");
        check(near(root.diversityReward, reward), label + ": a check's root has its candidate's reward");
        const NNOutput* out = root.getNNOutput();
        check(out != NULL && visitsOf(root) == 1, label + ": a check of 1 visit");
        if(out != NULL) {
          const double head = opponent ? out->intrinsicB : out->intrinsicA;
          const double expected = nnUtility(nnEval, logger, Position{searches.board(), searches.hist()}, member) +
            reward + wP * head;
          check(near(utilityOf(root), expected), label + ": a check's value of 1 visit, with P's term");
        }
        if(comparable) {
          check(root.diversityReward == seen->second.reward, label + ": the reward of the candidate's node");
          check(near(utilityOf(root), seen->second.utility), label + ": the value of the candidate's node (" +
                Global::doubleToString(utilityOf(root)) + " vs " + Global::doubleToString(seen->second.utility) + ")");
          counts.compared[opponent ? 1 : 0]++;
        }
      }
      else if(comparable && !near(utilityOf(root), seen->second.utility))
        counts.differ++;
    }
    check(searches.done(search, Board::NULL_LOC), label + ": each search gives an analysis");
  }
  check(n > (int)views.size(), label + ": checks after the passes");
  check(search.diversityMoverIntoRoot == C_EMPTY, label + ": the setting is off after the last search");
  counts.roots++;
}

//KataGame fork (abscls-il4e.12): what the checks of the halving covered.
struct HalvingCounts {
  int roots = 0;
  int passes = 0;
  int childSearches = 0;
  int setViews = 0;  //child searches in a view other than the rule's
  int rewardWouldDiffer = 0;  //of them, those whose root's own board gives another reward than the rule's view's
  int compared = 0;  //child searches of round 1 and 1 visit compared with their candidate's node of 1 visit in a pass
};

//The halving's searches at p (RootViews::Settings::halving, with or without the child's views), with the manual
//interface of Search and the module's kept trees: each pass has the term of P, the player to move, and no reward at its
//root. Each child search, in each view of the child, has P's term and the reward of the candidate's move on the child
//in the rule's view, also in a set view (where the root's own board can give another reward). A child search of round
//1 and 1 visit in the rule's view has the value and the reward of its candidate's node of 1 visit in a pass. The
//caller's search has the setting off at the end.
static void halvingTest(
  NNEvaluator* nnEval, Logger& logger, const Position& p, int member, double lambda,
  const shared_ptr<const State>& state, bool childViews, const string& label, HalvingCounts& counts
) {
  const Player P = p.pla();
  const double wP = signedWeight(P, lambda);
  const vector<string> views = RootViews::cover(p.board);
  Search own(params(1, member, lambda), nnEval, &logger, "testdiversitysearch halving " + label);
  own.setDiversityState(state);
  RootViews::Settings settings;
  settings.halving = true;
  settings.childViews = childViews;
  settings.candidates = childViews ? 6 : 2;  //with the child's views, placements' children of several views too
  //Passes of 4 visits (passShare 0.8 of 5 visits a view), as the checks' test above, and a round 1 of 1 visit each:
  //the rest of the budget, a visit a view, is at most a visit for each candidate.
  settings.passShare = 0.8;
  RootViews::Searches searches(p.board, p.hist, P, views, settings, RootViews::Report());
  searches.setBudget(5 * (int64_t)views.size());
  struct Seen {
    int64_t visits;
    double reward;
    double utility;
    Board child;  //in the rule's view
  };
  map<Hash128, Seen> passChildren;
  int childSearches = 0;
  while(searches.next()) {
    Search* target = searches.kept();
    const bool isChild = target != nullptr;
    if(!isChild) {
      target = &own;
      check(own.diversityMoverIntoRoot == C_EMPTY, label + ": a pass on the caller's search, without the setting");
      own.setPosition(searches.pla(), searches.board(), searches.hist());
    }
    target->beginSearch(false);
    {
      SearchThread thread(0, *target);
      int64_t done = target->getRootVisits();
      while(done < searches.visits())
        if(target->runSinglePlayout(thread, double(searches.visits() - done)))
          done++;
      target->endManualSearch(thread);
    }
    const SearchNode& root = *target->rootNode;
    if(!isChild) {
      counts.passes++;
      check(target->diversityPla == P && root.diversityReward == 0.0, label + ": a pass of P's term, no reward");
      //Each child by its position in each view of its cover, which a child search's root can have.
      for(const Child& c: childrenOf(root)) {
        Board child = searches.board();
        BoardHistory hist = searches.hist();
        hist.makeBoardMoveAssumeLegal(child, c.loc, P, NULL);
        const Seen seen{visitsOf(*c.node), c.node->diversityReward, utilityOf(*c.node), child};
        passChildren[childHash(searches.board(), c.loc)] = seen;
        if(childViews && !hist.isGameFinished) {
          for(const string& view : RootViews::cover(child)) {
            Board viewed = child;
            string why;
            if(RootViews::setBoardView(viewed, view, why))
              passChildren.insert({GameRules::hash(viewed.pos), seen});
          }
        }
      }
    }
    else {
      counts.childSearches++;
      childSearches++;
      const auto seen = passChildren.find(GameRules::hash(target->getRootBoard().pos));
      check(seen != passChildren.end(), label + ": a child search's root is a child of a pass");
      if(seen != passChildren.end()) {
        const double reward = wP * moveRewardFor(*state, member, seen->second.child, P);
        check(target->diversityPla == P && target->diversityMoverIntoRoot == P, label + ": a child search of P's term");
        check(near(root.diversityReward, reward), label + ": a child search's root has the reward of the child in the "
              "rule's view");
        const bool setView = !GameInterface::viewText<GameRules>(target->getRootBoard().pos).empty();
        if(setView) {
          counts.setViews++;
          if(!near(wP * moveRewardFor(*state, member, target->getRootBoard(), P), reward))
            counts.rewardWouldDiffer++;
        }
        //A child search in the rule's view searches as below the candidate's node in a pass, where every node has the
        //rule's view.
        if(searches.round() == 1 && visitsOf(root) == 1 && seen->second.visits == 1 && !setView) {
          check(root.diversityReward == seen->second.reward && near(utilityOf(root), seen->second.utility),
                label + ": a child search of round 1 and 1 visit has its candidate's node's reward and value (" +
                  Global::doubleToString(utilityOf(root)) + " vs " + Global::doubleToString(seen->second.utility) +
                  ")");
          counts.compared++;
        }
      }
    }
    check(searches.done(*target, Board::NULL_LOC), label + ": each search gives an analysis");
  }
  check(childSearches > 0, label + ": child searches after the passes");
  check(own.diversityMoverIntoRoot == C_EMPTY && own.diversityRewardBoard == nullptr,
        label + ": the caller's search has the setting off at the end");
  counts.roots++;
}

int main(int argc, char** argv) {
  if(argc != 3 && argc != 4) {
    fprintf(stderr, "usage: testdiversitysearch MODEL MODEL_WITHOUT_HEAD [POSITIONS]\n");
    return 2;
  }
  const string positionsFile = argc == 4 ? argv[3] : "tests/data/blueprints_root_views.txt";
  Board::initHash();
  ScoreValue::initTables();
  NeuralNet::globalInitialize();
  if(State::N == 0) {
    fprintf(stderr, "the build's game gives no statistics for AZdb (GameInterface: Diversity)\n");
    return 2;
  }

  //NHWC inputs, which every backend takes (Eigen takes no other).
  map<string, string> kvs = {{"cudaUseNHWC", "true"}};
  ConfigParser cfg(kvs);
  Logger logger(nullptr, false, true, false, false);
  const int S = NNPos::MAX_BOARD_LEN;
  GameRules::Position smaller;
  const bool playsSmaller = !TURNS && GameRules::new_game(S - 1, S - 1, smaller);
  auto newEvaluator = [&](const string& file) {
    const bool exact = NNPos::fillsNNBoard(Board::DEFAULT_X_SIZE, Board::DEFAULT_Y_SIZE) && !playsSmaller;
    NNEvaluator* nnEval = new NNEvaluator(
      "test", file, "", &logger, 8, S, S, exact, true, 16, 4, false, "", enabled_t::False, 1, {0},
      "testdiversitysearch", false, 0, cfg);
    nnEval->spawnServerThreads();
    return nnEval;
  };
  NNEvaluator* nnEval = newEvaluator(argv[1]);
  NNEvaluator* plainEval = newEvaluator(argv[2]);
  if(!nnEval->computesIntrinsicHead() || plainEval->hasIntrinsicHead()) {
    fprintf(stderr, "MODEL must have the intrinsic value head on a backend that computes it, MODEL_WITHOUT_HEAD not\n");
    return 2;
  }

  //A random game whose last actions (LONG) are whole moves (no edit) and make chains, so that the chains of its last 3
  //and LONG actions start with each player, which has a transposition (commutingMoves), and whose last move has two
  //moves that end the game.
  const int LONG = TURNS ? 5 : 4, MAX_SEEDS = TURNS ? 50 : 1000;
  vector<Position> game, one, two;
  int seed = 0;
  bool found = false;
  for(; seed < MAX_SEEDS && !found; seed++) {
    Rand rand("testdiversitysearch game " + Global::intToString(seed));
    game = randomGame(rand);
    const int G = (int)game.size() - 1;
    if(G < 16)
      continue;
    bool whole = true;
    for(int j = G - LONG + 1; j <= G; j++)
      whole = whole && game[j].endsMove();
    const vector<Position> last3 = lineOf(game, G - 3), lastLong = lineOf(game, G - LONG);
    found = whole && last3[0].pla() != lastLong[0].pla() && chainBelow(last3, chainMoves(last3)) &&
      chainBelow(lastLong, chainMoves(lastLong)) && (TURNS || endingMoves(game[G - 1]) >= 2) &&
      (TURNS ? commutingMoves(nnEval, game, rand, one, two) : commutingMovesAroundAReply(nnEval, game, rand, one, two));
  }
  if(!found) {
    fprintf(stderr, "no random game of %d has the chains and the transposition that the test needs\n", MAX_SEEDS);
    return 1;
  }
  const int G = (int)game.size() - 1;
  printf("game: seed %d, %d actions\n", seed - 1, G);

  vector<double> mean, sd;
  normalization(game, mean, sd);
  vector<double> v(State::N);
  for(int s = 0; s < State::N; s++)
    v[s] = std::sin(1.0 + 0.7 * s);
  const shared_ptr<const State> state = memberState(v, mean, sd);
  const double lambda = 0.9;
  const int member = MEMBER;

  //Member 0 with the term's settings searches as KataGo's search (no member, no state).
  {
    int compared = 0;
    for(int at: {G / 8, G / 2, G - 12}) {
      const Position& root = game[at];
      unique_ptr<Search> kataGo = runSearch(nnEval, logger, selfplayParams(200, 0, 1.0), root, nullptr);
      unique_ptr<Search> member0 = runSearch(nnEval, logger, selfplayParams(200, 0, lambda), root, state);
      check(member0->diversityWeight == 0.0, "member 0 has w = 0");
      vector<Child> c = childrenOf(*kataGo->rootNode), c0 = childrenOf(*member0->rootNode);
      check(c.size() == c0.size() && c.size() > 1, "member 0: the same children");
      for(size_t i = 0; i < c.size() && i < c0.size(); i++) {
        const string ofChild = " at child " + Global::intToString((int)i);
        check(c[i].loc == c0[i].loc && c[i].edgeVisits == c0[i].edgeVisits &&
              visitsOf(*c[i].node) == visitsOf(*c0[i].node), "member 0: the same visits" + ofChild);
        check(utilityOf(*c[i].node) == utilityOf(*c0[i].node), "member 0: the same utility" + ofChild);
      }
      check(utilityOf(*kataGo->rootNode) == utilityOf(*member0->rootNode), "member 0: the same root utility");
      check(kataGo->getChosenMoveLoc() == member0->getChosenMoveLoc(), "member 0: the same move");
      compared += (int)c.size();
    }
    printf("member 0: 3 positions, %d root children with the same visits, utilities and moves\n", compared);
  }

  //D on chains to the game's end, for P = each player: its last 3 and its last LONG actions.
  {
    const Player Pa = game[G - 3].pla(), Pb = game[G - LONG].pla();
    chainTest(nnEval, logger, lineOf(game, G - 3), member, lambda, state, 8, "chain of 3");
    chainTest(nnEval, logger, lineOf(game, G - LONG), member, lambda, state, 12, "chain of " + to_string(LONG));
    printf("chains: D at each node, with P %s on the chain of 3 and %s on the chain of %d\n",
           PlayerIO::playerToString(Pa).c_str(), PlayerIO::playerToString(Pb).c_str(), LONG);
  }

  //A transposition: P's moves m1 then m2, and m2 then m1, reach one node N, the last of each order's LAST actions. In a
  //game whose turns have several actions, the search may play only their actions, from the root on, so that N is a
  //leaf. Where the turns have one action, the opponent's reply comes between them and the same actions follow them,
  //and the search may play each line's action from its depth on (lineMoves), so that it follows each line alone.
  {
    const Position& R = one[0];
    const Player P = R.pla();
    const int LAST = (int)one.size() - 1;
    vector<pair<Loc, int>> allowed, allowedReplies;
    if(TURNS) {
      for(int j = 1; j <= LAST; j++)
        for(const vector<Position>* line: {&one, &two})
          ((*line)[j].lastPla() == P ? allowed : allowedReplies).push_back({(*line)[j].lastLoc(), 0});
    } else
      lineMoves({&one, &two}, allowed, allowedReplies);
    //A flat root policy, so that both orders get visits whatever their priors.
    SearchParams flat = params(60, member, lambda);
    flat.rootPolicyTemperature = flat.rootPolicyTemperatureEarly = 1000.0;
    flat.rootFpuReductionMax = 0.0;
    unique_ptr<Search> graph =
      runSearch(nnEval, logger, flat, R, state, onlyMoves(allowed), onlyMoves(allowedReplies));
    //The nodes along each order, NULL from where the search did not go, and how deep it went.
    auto follow = [&](const vector<Position>& line, int& depth) {
      vector<const SearchNode*> nodes = {graph->rootNode};
      depth = 0;
      for(int j = 1; j <= LAST; j++) {
        const SearchNode* next = NULL;
        if(nodes.back() != NULL)
          for(const Child& c: childrenOf(*nodes.back()))
            if(c.loc == line[j].lastLoc())
              next = c.node;
        nodes.push_back(next);
        if(next != NULL)
          depth = j;
      }
      return nodes;
    };
    int depth1, depth2;
    const vector<const SearchNode*> nodes1 = follow(one, depth1), nodes2 = follow(two, depth2);
    const bool shared = nodes1[LAST] != NULL && nodes1[LAST] == nodes2[LAST];
    check(shared, "transposition: both orders reach one node (depths " + Global::intToString(depth1) + " and " +
          Global::intToString(depth2) + " of " + Global::intToString(LAST) + ", root children " +
          Global::intToString((int)childrenOf(*graph->rootNode).size()) + ")");
    for(int j = 1; j < LAST; j++)
      check(nodes1[j] != NULL && nodes2[j] != NULL && nodes1[j] != nodes2[j],
            where("transposition: other nodes at", j));
    const double wP = signedWeight(P, lambda);
    double sum1 = 0.0, sum2 = 0.0;
    for(int j = 1; j <= LAST; j++) {
      const double r1 = rewardFor(*state, member, one[j], P), r2 = rewardFor(*state, member, two[j], P);
      sum1 += r1;
      sum2 += r2;
      if(nodes1[j] != NULL && nodes2[j] != NULL) {
        check(near(nodes1[j]->diversityReward, wP * r1), where("transposition: a reward on the first order at", j));
        check(near(nodes2[j]->diversityReward, wP * r2), where("transposition: a reward on the second order at", j));
      }
    }
    check(sum1 != sum2, "transposition: the orders' sums of rewards differ");
    if(shared) {
      //N's value holds its own reward once and none of either order's earlier rewards: KataGo's utility of its
      //evaluation, plus w s_P times its reward and the head's return after it (output B where the opponent moves, A
      //where P moves). Its reward is that of P's move into it, and none after the opponent's (Tak's line of 8 actions).
      const SearchNode& N = *nodes1[LAST];
      const NNOutput* out = N.getNNOutput();
      const double rN = rewardFor(*state, member, one[LAST], P);
      check(childrenOf(N).empty() && out != NULL && (N.nextPla != P) == (rN != 0.0),
            "transposition: the node is a leaf");
      if(out != NULL) {
        //The node's evaluation has the history of the order that created it.
        const double headReturn = N.nextPla == P ? out->intrinsicA : out->intrinsicB;
        double expected[2];
        for(int k = 0; k < 2; k++)
          expected[k] = nnUtility(nnEval, logger, (k == 0 ? one : two)[LAST], member) + wP * (rN + headReturn);
        check(near(utilityOf(N), expected[0]) || near(utilityOf(N), expected[1]), "transposition: the node's value (" +
              Global::doubleToString(utilityOf(N)) + " vs " + Global::doubleToString(expected[0]) + ")");
      }
      printf("transposition: at action %d, two orders of P's moves meet in one node of %lld visits; the orders' "
             "rewards before it sum to %.6f and %.6f\n", (int)R.hist.moveHistory.size(), (long long)visitsOf(N),
             sum1 - rN, sum2 - rN);
      if(!TURNS) {
        string lines[2];
        for(int k = 0; k < 2; k++) {
          const vector<Position>& line = k == 0 ? one : two;
          for(int j = 1; j <= LAST; j++)
            lines[k] += (j > 1 ? " " : "") + Location::toString(line[j].lastLoc(), line[j - 1].board);
        }
        printf("transposition: the lines %s and %s (P's moves around a reply, then %d actions that leave the history "
               "of neither order) reach the node through %lld and %lld visits of their first nodes\n",
               lines[0].c_str(), lines[1].c_str(), LAST - 3, (long long)visitsOf(*nodes1[1]),
               (long long)visitsOf(*nodes2[1]));
      }
    }
  }

  //The game's last move: each move that ends it is a leaf, whose utility is KataGo's plus w s_P times its reward.
  {
    const Position& root = game[G - 1];
    const Player P = root.pla();
    const double wP = signedWeight(P, lambda);
    vector<Loc> legal;
    root.board.getLegalMoveLocs(legal);
    vector<Loc> moves;
    vector<vector<double>> phis;
    for(Loc loc: legal) {
      const Position p = root.after(loc);
      vector<double> phi;
      if(p.hist.isGameFinished && phiOfMove(*state, p, phi)) {
        moves.push_back(loc);
        phis.push_back(phi);
      }
      if(moves.size() >= 200)
        break;
    }
    //The two moves whose φ differ most.
    size_t i1 = 0, i2 = 0;
    double most = -1.0;
    for(size_t i = 0; i < moves.size(); i++)
      for(size_t j = i + 1; j < moves.size(); j++) {
        double d2 = 0.0;
        for(int s = 0; s < State::N; s++)
          d2 += (phis[i][s] - phis[j][s]) * (phis[i][s] - phis[j][s]);
        if(d2 > most) {
          most = d2;
          i1 = i;
          i2 = j;
        }
      }
    check(moves.size() >= 2 && most > 0.0, "last move: two moves with different φ");
    if(moves.size() >= 2 && most > 0.0) {
      const vector<int> until = onlyMoves({{moves[i1], 0}, {moves[i2], 0}});
      unique_ptr<Search> kataGo = runSearch(nnEval, logger, params(40, member, 1.0), root, nullptr, until);
      const Loc preferred = kataGo->getChosenMoveLoc();
      const size_t ip = preferred == moves[i1] ? i1 : i2, io = preferred == moves[i1] ? i2 : i1;
      check(preferred == moves[i1] || preferred == moves[i2], "last move: the search chooses an allowed move");
      //ψ along φ(other) - φ(preferred), scaled so that w times the difference of the two rewards is 20.
      vector<double> dir(State::N);
      double norm2 = 0.0;
      for(int s = 0; s < State::N; s++) {
        dir[s] = phis[io][s] - phis[ip][s];
        norm2 += dir[s] * dir[s];
      }
      const double factor = (1.0 - 0.125) / GameInterface::diversityMoves<GameEncoding>();
      const double scale = 20.0 / (weightOf(lambda) * factor * norm2);
      vector<double> plus(State::N), minus(State::N);
      for(int s = 0; s < State::N; s++) {
        plus[s] = scale * dir[s];
        minus[s] = -scale * dir[s];
      }
      for(int sign: {1, -1}) {
        const shared_ptr<const State> towards = memberState(sign > 0 ? plus : minus, mean, sd);
        const double rp = rewardFor(*towards, member, root.after(moves[ip]), P);
        const double ro = rewardFor(*towards, member, root.after(moves[io]), P);
        check(near((ro - rp) * weightOf(lambda), 20.0 * sign, 1e-6), "last move: the rewards differ as scaled");
        unique_ptr<Search> diverse = runSearch(nnEval, logger, params(40, member, lambda), root, towards, until);
        const Loc chosen = diverse->getChosenMoveLoc();
        check(chosen == (sign > 0 ? moves[io] : moves[ip]),
              "last move: the member prefers the move with the larger reward");
        //Each leaf's utility is KataGo's plus w s_P times its reward.
        int leaves = 0;
        for(const Child& d: childrenOf(*diverse->rootNode))
          for(const Child& k: childrenOf(*kataGo->rootNode))
            if(d.loc == k.loc) {
              check(near(utilityOf(*d.node) - utilityOf(*k.node), wP * (d.loc == moves[ip] ? rp : ro), 1e-6),
                    "last move: a leaf's utility");
              leaves++;
            }
        check(leaves == 2, "last move: both leaves searched");
        printf("last move: rewards %+.3f and %+.3f, KataGo's search plays the first, the member the %s\n", rp, ro,
               chosen == moves[io] ? "second" : "first");
      }
    }
  }

  //The cache: a search of member 3 after a search of member 2 on the same evaluator reads member 3's evaluations.
  {
    const Position& root = game[G / 2];
    unique_ptr<Search> search2 = runSearch(nnEval, logger, params(40, 2, lambda), root, state);
    unique_ptr<Search> search3 = runSearch(nnEval, logger, params(40, 3, lambda), root, state);
    int nodes = 0;
    forEachNode(*search3, [&](const SearchNode& node, const Position& p) {
      const NNOutput* got = node.getNNOutput();
      if(got == NULL)
        return;
      MiscNNInputParams fresh;
      fresh.diversityMember = 3;
      NNResultBuf buf;
      nnEval->evaluate(p.board, p.hist, p.pla(), fresh, buf, true, false);
      const NNOutput& want = *buf.result;
      check(got->whiteWinProb == want.whiteWinProb && got->whiteScoreMean == want.whiteScoreMean &&
            got->intrinsicA == want.intrinsicA && got->intrinsicB == want.intrinsicB, "cache: member 3's evaluation");
      nodes++;
    });
    const NNOutput& r2 = *search2->rootNode->getNNOutput();
    const NNOutput& r3 = *search3->rootNode->getNNOutput();
    check(r2.intrinsicA != r3.intrinsicA && r2.whiteWinProb != r3.whiteWinProb,
          "cache: the members' evaluations differ");
    check(nodes >= 10, "cache: enough nodes");
    printf("cache: %d nodes of member 3's search hold member 3's evaluations\n", nodes);
  }

  //Self-play's kind of search with the term: at each node of its graph, of either player's moves, the node constant is
  //w s_P times the reward of the move into it (none at the root), and the values are finite.
  {
    int nodes = 0, rewarded = 0;
    for(int at: {G / 8, G / 2, G - 12})
      selfplayRewardsTest(nnEval, logger, game[at], MEMBER, lambda, state, *state, 1.0, "self-play's search", nodes,
                          rewarded);
    check(rewarded > 0, "self-play's search: some node has a reward");
    printf("self-play's search: %d nodes of 3 searches, %d with a reward, each the reward of its move\n", nodes,
           rewarded);
  }

  //The reward's scale k (the run's diversityRewardScale): a state with k = 100 and the same ψ, μ, σ and ℓ0. The rows'
  //rewards and targets, and the search's node rewards, are k times those of k = 1, through the one reward
  //(AZdb::State::reward).
  {
    const double k = 100.0;
    const shared_ptr<const State> scaled = memberState(v, mean, sd, k);
    for(int i = 0; i < AZdb::NUM_MEMBERS; i++)
      check(near(scaled->factor[i], k * state->factor[i]), "the reward's scale: a member's factor");
    check(state->factor[member] > 0.0, "the reward's scale: the member's factor at k = 1");

    //The rows of the whole game, both players the member, with the roots' outputs at 0: each target is a sum of
    //rewards. The rewards are floats, so their sums are compared to 1e-4.
    const vector<float> zeros(G, 0.0f);
    const int members[2] = {member, member};
    auto positionOf = [&](int j) -> const GameRules::Position& { return game[j].board.pos; };
    AZdb::Targets plain, atK;
    AZdb::rowTargets<GameEncoding>(positionOf, G, true, members, *state, zeros.data(), zeros.data(), plain);
    AZdb::rowTargets<GameEncoding>(positionOf, G, true, members, *scaled, zeros.data(), zeros.data(), atK);
    int rewards = 0, targets = 0;
    for(int j = 0; j < G; j++) {
      const string at = "the reward's scale: row " + Global::intToString(j);
      check(near(atK.ownReward[j], k * plain.ownReward[j], 1e-6) &&
            near(atK.otherReward[j], k * plain.otherReward[j], 1e-6), at + ": its rewards");
      check(near(atK.aTarget[j], k * plain.aTarget[j], 1e-4) && near(atK.bTarget[j], k * plain.bTarget[j], 1e-4),
            at + ": its targets");
      check(atK.aWeight[j] == plain.aWeight[j] && atK.bWeight[j] == plain.bWeight[j], at + ": its weights");
      rewards += plain.ownReward[j] != 0.0f ? 1 : 0;
      targets += plain.aWeight[j] == 1.0f && plain.aTarget[j] != 0.0f ? 1 : 0;
    }
    check(rewards > 0 && targets > 0, "the reward's scale: rows with rewards and targets");

    //The search: on a chain, the node constants are the scaled rows' rewards, and D holds (chainTest). In self-play's
    //kind of search, each node constant is k times w s_P times the reward of the move into it at k = 1.
    chainTest(nnEval, logger, lineOf(game, G - LONG), member, lambda, scaled, 12,
              "chain of " + to_string(LONG) + " at k = 100");
    int nodes = 0, rewarded = 0;
    selfplayRewardsTest(nnEval, logger, game[G / 2], member, lambda, scaled, *state, k,
                        "the reward's scale: self-play's search", nodes, rewarded);
    check(rewarded > 0, "the reward's scale: some node has a reward");
    printf("the reward's scale: k = %g gives %d rows (%d with a reward, %d with a target) k times their rewards and "
           "targets, a chain of %d its D, and %d nodes of self-play's search (%d with a reward) k times their "
           "rewards\n", k, G, rewards, targets, LONG, nodes, rewarded);
  }

  //AZdb's team (abscls-hqyw.15), the value rule, at roots along the random game: the team's member is the member whose
  //network gives the player to move the highest value at the root (win less loss, the lowest of equal values), and
  //the team's search is that member's own search: the same visits, root utility and move. The response reports the
  //member and each member's raw winrate. A search without a team chooses nothing and reports nothing. One search
  //object that a team runs at each root changes its member as the roots ask (its tree cleared at each change).
  {
    SearchParams teamParams = params(30, 0, lambda);
    teamParams.diversityTeam = SearchParams::DIVERSITY_TEAM_VALUE;
    int chosen[AZdb::NUM_MEMBERS] = {0, 0, 0, 0, 0};
    unique_ptr<Search> reused;
    int roots = 0, reusedSame = 0;
    for(int at = G / 8; at < G; at += std::max(1, G / 10)) {
      const Position& root = game[at];
      const string label = "team at action " + Global::intToString(at);
      vector<double> values(AZdb::NUM_MEMBERS);
      int want = 0;
      for(int m = 0; m < AZdb::NUM_MEMBERS; m++) {
        MiscNNInputParams in;
        in.diversityMember = m;
        NNResultBuf buf;
        nnEval->evaluate(root.board, root.hist, root.pla(), in, buf, true, false);
        const double white = (double)buf.result->whiteWinProb - (double)buf.result->whiteLossProb;
        values[m] = root.pla() == P_WHITE ? white : -white;
        if(values[m] > values[want])
          want = m;
      }
      unique_ptr<Search> team = runSearch(nnEval, logger, teamParams, root, state);
      check(team->diversityTeamMember == want && team->searchParams.diversityMember == want,
            label + ": the member of the highest value");
      for(int m = 0; m < AZdb::NUM_MEMBERS; m++)
        check(near(team->diversityTeamValues[m], values[m], 1e-6), label + ": a member's value");
      unique_ptr<Search> alone = runSearch(nnEval, logger, params(30, want, lambda), root, state);
      check(visitsOf(*team->rootNode) == visitsOf(*alone->rootNode) &&
            near(utilityOf(*team->rootNode), utilityOf(*alone->rootNode)) &&
            team->getChosenMoveLoc() == alone->getChosenMoveLoc(), label + ": the chosen member's search");
      nlohmann::json ret;
      check(team->getAnalysisJson(C_EMPTY, 2, false, false, false, false, false, false, false, false, ret),
            label + ": a response");
      const nlohmann::json& info = ret["rootInfo"];
      check(info.contains("teamMember") && info["teamMember"].get<int>() == want, label + ": the response's member");
      bool winrates = info.contains("teamWinrates") && info["teamWinrates"].size() == (size_t)AZdb::NUM_MEMBERS;
      for(int m = 0; winrates && m < AZdb::NUM_MEMBERS; m++)
        winrates = near(info["teamWinrates"][m].get<double>(), 0.5 + 0.5 * values[m], 1e-4);
      check(winrates, label + ": the response's winrates, from the side to move");
      nlohmann::json plain;
      alone->getAnalysisJson(C_EMPTY, 2, false, false, false, false, false, false, false, false, plain);
      check(alone->diversityTeamMember == -1 && !plain["rootInfo"].contains("teamMember") &&
            !plain["rootInfo"].contains("teamWinrates"), label + ": no team, no choice");
      //One search object across the roots: each root's choice, and the move of the chosen member's search.
      if(reused == nullptr)
        reused = newSearch(nnEval, logger, teamParams, root, state, vector<int>());
      else
        reused->setPosition(root.pla(), root.board, root.hist);
      reused->runWholeSearch(root.pla());
      check(reused->diversityTeamMember == want, label + ": a reused search's member");
      reusedSame += reused->getChosenMoveLoc() == alone->getChosenMoveLoc() ? 1 : 0;
      chosen[want]++;
      roots++;
    }
    check(roots >= 8, "team: enough roots");
    printf("team: %d roots, the members chosen %d %d %d %d %d times; a reused search played the chosen member's move "
           "at %d of them\n", roots, chosen[0], chosen[1], chosen[2], chosen[3], chosen[4], reusedSame);

    //With an evaluator that draws a random symmetry for each evaluation (nnRandomize), the members' values still come
    //from one symmetry, so that they compare: at one allowed symmetry, each member's value is its value there. The
    //network is random, so its values differ between symmetries, and a symmetry for each member would fail here.
    {
      nnEval->setDoRandomize(true);
      int same = 0, tried = 0;
      for(int at = G / 4; at < G; at += std::max(1, G / 4)) {
        const Position& root = game[at];
        unique_ptr<Search> team = runSearch(nnEval, logger, teamParams, root, state);
        bool atOneSymmetry = false;
        for(int s : SymmetryHelpers::ALLOWED) {
          bool all = true;
          for(int m = 0; all && m < AZdb::NUM_MEMBERS; m++) {
            MiscNNInputParams in;
            in.diversityMember = m;
            in.symmetry = s;
            NNResultBuf buf;
            nnEval->evaluate(root.board, root.hist, root.pla(), in, buf, true, false);
            const double white = (double)buf.result->whiteWinProb - (double)buf.result->whiteLossProb;
            all = near(team->diversityTeamValues[m], root.pla() == P_WHITE ? white : -white, 1e-6);
          }
          atOneSymmetry = atOneSymmetry || all;
        }
        same += atOneSymmetry ? 1 : 0;
        tried++;
      }
      nnEval->setDoRandomize(false);
      check(tried >= 3 && same == tried, "team: the members' values from one symmetry");
      printf("team: with random symmetries, the members' values came from one symmetry at %d of %d roots\n", same,
             tried);
    }

    //The config: diversityTeam is none or value, and refuses a diversityMember beside it.
    {
      map<string, string> teamKvs = {{"maxVisits", "10"}, {"numSearchThreads", "1"}, {"diversityTeam", "value"}};
      ConfigParser teamCfg(teamKvs);
      const SearchParams loaded = Setup::loadSingleParams(teamCfg, Setup::SETUP_FOR_ANALYSIS);
      check(loaded.diversityTeam == SearchParams::DIVERSITY_TEAM_VALUE && loaded.diversityMember == 0,
            "team: the config's value");
      teamKvs["diversityMember"] = "2";
      ConfigParser both(teamKvs);
      try {
        Setup::loadSingleParams(both, Setup::SETUP_FOR_ANALYSIS);
        check(false, "team: the config's member beside a team: no refusal");
      }
      catch(const StringError& e) {
        check(string(e.what()).find("diversityTeam") != string::npos, string("team: the config's member: ") + e.what());
      }
      ConfigParser none(map<string, string>{{"maxVisits", "10"}, {"numSearchThreads", "1"}});
      check(Setup::loadSingleParams(none, Setup::SETUP_FOR_ANALYSIS).diversityTeam == SearchParams::DIVERSITY_TEAM_NONE,
            "team: none by default");
      printf("team: the config reads value, refuses a member beside it, and has none by default\n");
    }
  }

  //The refusals.
  {
    auto refuses = [&](NNEvaluator* eval, const SearchParams& p, const shared_ptr<const State>& s, const string& word,
                       const string& label) {
      unique_ptr<Search> search = newSearch(eval, logger, p, game[G / 2], s, vector<int>());
      try {
        search->runWholeSearch(game[G / 2].pla());
        check(false, label + ": no refusal");
      }
      catch(const StringError& e) {
        check(string(e.what()).find(word) != string::npos, label + ": " + e.what());
      }
    };
    refuses(nnEval, params(10, member, lambda), nullptr, "state", "no state");
    refuses(plainEval, params(10, member, lambda), state, "intrinsic value head", "a model without the head");
    SearchParams cached = params(10, member, lambda);
    cached.useEvalCache = true;
    refuses(nnEval, cached, state, "useEvalCache", "the eval cache");
    refuses(nnEval, params(10, AZdb::NUM_MEMBERS, lambda), state, "diversityMember", "a member outside the team");
    //AZdb's team: each member must be able to search, so a team needs what a member 1 to 4 needs.
    SearchParams team = params(10, 0, lambda);
    team.diversityTeam = SearchParams::DIVERSITY_TEAM_VALUE;
    refuses(nnEval, team, nullptr, "diversityTeam", "a team without the state");
    refuses(plainEval, team, state, "diversityTeam", "a team without the head");
    //w = 0 needs neither the head nor a state.
    runSearch(plainEval, logger, params(10, member, 1.0), game[G / 2], nullptr);
    runSearch(plainEval, logger, params(10, 0, lambda), game[G / 2], nullptr);
    team.diversityLambda = 1.0;
    runSearch(plainEval, logger, team, game[G / 2], nullptr);
    printf("refusals: no state, no head, the eval cache, a member outside the team, a team without the state or the "
           "head\n");
  }

  //The tree: kept between P's moves (the new root without a reward), cleared when P changes, unless w = 0.
  {
    int start = -1;
    for(int i = G / 4; i < G - 10 && start < 0; i++)
      if(game[i].pla() == P_WHITE && game[i - 1].pla() != P_WHITE)
        start = i;
    check(start >= 0, "tree: a turn's start");
    for(double lam: {lambda, 1.0}) {
      const string label = lam < 1.0 ? "tree with the term" : "tree without the term";
      unique_ptr<Search> search = runSearch(nnEval, logger, params(40, member, lam), game[start], state);
      int kept = 0;
      bool cleared = false;
      for(int moves = 0; moves < 6; moves++) {
        Loc best = Board::NULL_LOC;
        int64_t bestVisits = -1;
        for(const Child& c: childrenOf(*search->rootNode))
          if(c.edgeVisits > bestVisits) {
            best = c.loc;
            bestVisits = c.edgeVisits;
          }
        const Player before = search->rootPla;
        search->makeMove(best, before);
        if(search->rootHistory.isGameFinished)
          break;
        const Player now = search->rootPla;
        search->runWholeSearch(now);
        if(now == before) {
          check(search->lastSearchNumPlayouts < 40, label + ": kept within the turn");
          check(search->rootNode->diversityReward == 0.0, label + ": the new root has no reward");
          kept++;
        }
        else {
          if(lam < 1.0)
            check(search->lastSearchNumPlayouts == 40, label + ": cleared when P changes");
          else
            check(search->lastSearchNumPlayouts < 40, label + ": kept when P changes");
          cleared = true;
          break;
        }
      }
      check((kept >= 1 || !TURNS) && cleared, label + ": a move within the turn and a change of P");
    }
    printf("tree: %scleared when P changes with the term only\n", TURNS ? "kept within P's turn, " : "");
  }

  //The statistics of a node that several paths reach, in a game whose turns have one action: on random positions, and
  //on positions of games that searches of a few visits play, as self-play's.
  if(!TURNS) {
    const int64_t visits = 4000;
    TransposedCounts randomly, played, constructed;
    Rand rand("testdiversitysearch transposed");
    auto startOf = [&](int g) { return playsSmaller && g % 2 == 1 ? Board(S - 1, S - 1) : Board(); };
    auto count = [&](const Position& root, TransposedCounts& counts) {
      const unique_ptr<Search> search = runSearch(nnEval, logger, selfplayParams(visits, member, lambda), root, state);
      countTransposed(*search, root, member, state, counts);
    };
    bool built = false;
    for(int g = 0; g < 8; g++) {
      const vector<Position> other = randomGame(rand, startOf(g));
      for(size_t at = other.size() / 6; at + 2 < other.size(); at += std::max((size_t)1, other.size() / 5))
        count(other[at], randomly);
      built = built || constructedTransposition(nnEval, logger, other, member, lambda, state, constructed);
    }
    for(int g = 0; g < 4; g++) {
      const Board start = startOf(g);
      Position p{start, BoardHistory(start, P_BLACK, Rules(), 0)};
      for(int move = 0; !p.hist.isGameFinished && move < 200; move++) {
        if(move % 10 == 5)
          count(p, played);
        SearchParams quick = selfplayParams(24, 0, 1.0);
        quick.rootNoiseEnabled = true;
        quick.chosenMoveTemperature = quick.chosenMoveTemperatureEarly = 1.0;
        Search bot(quick, nnEval, &logger, "testdiversitysearch played " + to_string(g) + " " + to_string(move));
        bot.setPosition(p.pla(), p.board, p.hist);
        p = p.after(bot.runWholeSearchAndGetMove(p.pla()));
      }
    }
    check(randomly.transposed > 0 && played.transposed > 0, "the paths to a node: nodes that several paths reach");
    check(built && constructed.differ > 0, "the paths to a node: a constructed transposition whose statistics differ");
    printTransposed("random positions", randomly, lambda);
    printTransposed("played positions", played, lambda);
    printTransposed("the constructed transposition", constructed, lambda);
  }

  //The checks of the root's views (abscls-e0gz). On the chain of the game's last LONG actions and its later parts: a
  //check has the value of its candidate's node in a pass, where the opponent moves next and where P moves again.
  {
    int opponentNext = 0, playerNext = 0;
    for(int from = G - LONG; from <= G - 2; from++) {
      const vector<Position> line = lineOf(game, from);
      if(chainBelow(line, chainMoves(line)))
        chainCheckTest(nnEval, logger, line, member, lambda, state, 10,
                       "a check on the chain from action " + Global::intToString(from), opponentNext, playerNext);
    }
    check(opponentNext > 0, "checks on chains: one where the opponent moves next");
    printf("checks on chains: %d where the opponent moves next and %d where P moves again, each with the tree, the "
           "reward and the value of its candidate's node in the pass\n", opponentNext, playerNext);
  }

  //With RootViews::Searches and RootViews::search, at the positions of POSITIONS, whose covers have several views (a
  //random game's positions have none), in a game with views.
  if(GameInterface::hasViews<GameRules>()) {
    vector<Position> roots;
    {
      ifstream in(positionsFile);
      check((bool)in, "the root's views: POSITIONS can be read (" + positionsFile + ")");
      string line;
      while(getline(in, line)) {
        line = Global::trim(line);
        if(line.empty() || line[0] == '#')
          continue;
        const size_t space = line.find(' ');
        GameRules::Position p;
        string why;
        if(space == string::npos || !GameInterface::parseState<GameRules>(line.substr(space + 1), p, why)) {
          check(false, "the root's views: a line of POSITIONS is not LABEL STATE: " + why);
          continue;
        }
        Board board;
        board.setPosition(p);
        roots.push_back(Position{board, BoardHistory(board, board.nextPla(), Rules(), 0)});
        check(RootViews::cover(board).size() > 1, "the root's views: a cover of several views");
      }
    }
    check(!roots.empty(), "the root's views: positions whose cover has several views");
    ViewCounts with, without;
    for(size_t i = 0; i < roots.size(); i++) {
      const string label = "the root's views at position " + Global::intToString((int)i);
      searchesTest(nnEval, logger, roots[i], member, lambda, state, true, label, with);
      searchesTest(nnEval, logger, roots[i], member, lambda, state, false, label + " without the setting", without);
    }
    check(with.compared[0] + with.compared[1] > 0, "the root's views: checks of 1 visit compared");
    check(without.differ > 0, "the root's views: without the setting, a check's value differs");
    printf("the root's views: %zu positions, %d passes and %d checks (%d where the opponent moves next); %d checks of "
           "1 visit have their candidate's value in a pass (%d where the opponent moves next), and %d of them differ "
           "without the setting\n", roots.size(), with.passes, with.checks, with.opponentNext,
           with.compared[0] + with.compared[1], with.compared[1], without.differ);

    //RootViews::search (the analysis engine's and GTP's): a response with checks, and the setting off at its end, and
    //when a check stops (the search stops once the setting is on).
    if(!roots.empty()) {
      const Position& p = roots[0];
      const vector<string> views = RootViews::cover(p.board);
      AsyncBot bot(params(24, member, lambda), nnEval, &logger, "testdiversitysearch rootviews");
      bot.setDiversityState(state);
      Search* search = bot.getSearchStopAndWait();
      nlohmann::json ret;
      RootViews::Choice choice;
      bool suc = RootViews::search(
        &bot, p.board, p.hist, p.pla(), views, TimeControls(), 1.0, RootViews::Settings(), RootViews::Report(),
        std::function<void()>(), std::function<bool()>(), ret, choice);
      check(suc && choice.loc != Board::NULL_LOC && !ret["checks"].empty(), "RootViews::search: a move, with checks");
      check(search->diversityMoverIntoRoot == C_EMPTY, "RootViews::search: the setting is off at its end");
      const int numChecks = suc ? (int)ret["checks"].size() : 0;
      bool stoppedInCheck = false;
      std::function<bool()> stopped = [&]() noexcept {
        stoppedInCheck = stoppedInCheck || search->diversityMoverIntoRoot != C_EMPTY;
        return stoppedInCheck;
      };
      suc = RootViews::search(
        &bot, p.board, p.hist, p.pla(), views, TimeControls(), 1.0, RootViews::Settings(), RootViews::Report(),
        std::function<void()>(), stopped, ret, choice);
      check(!suc && stoppedInCheck, "RootViews::search: stopped in a check");
      check(search->diversityMoverIntoRoot == C_EMPTY, "RootViews::search: the setting is off after a stop");
      printf("RootViews::search: a move with %d checks, and the setting off at its end and after a stop in a check\n",
             numChecks);
    }

    //KataGame fork (abscls-il4e.12): the halving, without and with the child's views, and RootViews::search with it.
    HalvingCounts halving;
    for(size_t i = 0; i < roots.size(); i++)
      for(bool childViews : {false, true})
        halvingTest(nnEval, logger, roots[i], member, lambda, state, childViews,
                    "the halving at position " + Global::intToString((int)i) + (childViews ? " with child views" : ""),
                    halving);
    check(halving.compared > 0, "the halving: child searches of 1 visit compared");
    check(halving.setViews > 0, "the halving: child searches in a set view");
    printf("the halving: %d searches of roots, %d passes, %d child searches (%d in a set view, %d of them where the "
           "root's own board gives another reward); %d child searches of round 1 and 1 visit have their candidate's "
           "value in a pass\n", halving.roots, halving.passes, halving.childSearches, halving.setViews,
           halving.rewardWouldDiffer, halving.compared);
    if(!roots.empty()) {
      const Position& p = roots[0];
      AsyncBot bot(params(24, member, lambda), nnEval, &logger, "testdiversitysearch halving rootviews");
      bot.setDiversityState(state);
      Search* search = bot.getSearchStopAndWait();
      RootViews::Settings settings;
      settings.halving = true;
      settings.childViews = true;
      nlohmann::json ret;
      RootViews::Choice choice;
      const bool suc = RootViews::search(
        &bot, p.board, p.hist, p.pla(), RootViews::cover(p.board), TimeControls(), 1.0, settings, RootViews::Report(),
        std::function<void()>(), std::function<bool()>(), ret, choice);
      check(suc && choice.loc != Board::NULL_LOC && !ret["checks"].empty(), "RootViews::search, halving: a move");
      check(search->diversityMoverIntoRoot == C_EMPTY && search->diversityRewardBoard == nullptr &&
              std::isnan(search->fixedScoreCenter),
            "RootViews::search, halving: the settings are off at its end");
    }
  }

  delete nnEval;
  delete plainEval;
  NeuralNet::globalCleanup();
  if(failures > 0) {
    printf("testdiversitysearch: %d failures\n", failures);
    return 1;
  }
  printf("testdiversitysearch: OK\n");
  return 0;
}
