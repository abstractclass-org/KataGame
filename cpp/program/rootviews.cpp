#include "../program/rootviews.h"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>

#include "../core/global.h"
#include "../core/test.h"
#include "../core/timer.h"
#include "../neuralnet/nninputs.h"
#include "../search/searchnode.h"

using namespace std;
using json = nlohmann::json;

RootViews::Settings RootViews::loadSettings(ConfigParser& cfg) {
  Settings settings;
  if(cfg.contains("rootViewsPassShare"))
    settings.passShare = cfg.getDouble("rootViewsPassShare", 0.01, 0.99);
  if(cfg.contains("rootViewsCandidates"))
    settings.candidates = cfg.getInt("rootViewsCandidates", 1, 100);
  if(cfg.contains("rootViewsFinalists"))
    settings.finalists = cfg.getInt("rootViewsFinalists", 1, 100);
  if(cfg.contains("rootViewsHalving"))
    settings.halving = cfg.getBool("rootViewsHalving");
  if(cfg.contains("rootViewsChildViews"))
    settings.childViews = cfg.getBool("rootViewsChildViews");
  return settings;
}

vector<vector<int64_t>> RootViews::halvingSchedule(int m, int64_t budget) {
  vector<vector<int64_t>> rounds;
  if(m <= 0 || budget <= 0)
    return rounds;
  if(m == 1) {
    rounds.push_back({budget});
    return rounds;
  }
  //ceil(log2 m), as mctx's int(math.ceil(math.log2(m))), in integers.
  int64_t log2m = 0;
  while(((int64_t)1 << log2m) < m)
    log2m++;
  int64_t left = budget;
  int considered = m;
  while(left > 0) {
    if(considered == 2) {
      const int64_t each = left / 2;
      if(each > 0)
        rounds.push_back({each, each});
      break;
    }
    const int64_t extra = std::max((int64_t)1, budget / (log2m * considered));
    vector<int64_t> visits(considered, extra);
    if(extra * considered > left) {
      //The last round: mctx gives each candidate one visit in turn, in the order of their rank, until the budget ends.
      for(int i = 0; i < considered; i++)
        visits[i] = left / considered + (i < left % considered ? 1 : 0);
    }
    for(int64_t v : visits)
      left -= v;
    rounds.push_back(std::move(visits));
    considered = std::max(2, considered / 2);
  }
  return rounds;
}

vector<string> RootViews::cover(const Board& board) {
  vector<string> views;
  GameInterface::viewCover<GameRules>(board.pos, views);
  return views;
}

bool RootViews::setBoardView(Board& board, const string& view, string& why) {
  if(view.empty())
    return true;
  GameRules::Position p = board.pos;
  if(!GameInterface::setView<GameRules>(p, view, why))
    return false;
  board.setPosition(p);
  return true;
}

void RootViews::restartHistory(const Board& board, BoardHistory& hist) {
  const int64_t turnNumber = hist.getCurrentTurnNumber();
  hist.clear(board, hist.presumedNextMovePla, hist.rules, hist.encorePhase);
  hist.setInitialTurnNumber(turnNumber);
}

//The child position of the move loc on board, by its hash: the same position whatever view named the move.
static Hash128 childHash(const Board& board, Loc loc) {
  GameRules::Position p = board.pos;
  GameRules::play(p, Board::actionOfMoveLoc(loc));
  return GameRules::hash(p);
}

//The values of a rootInfo and of a moveInfo (Search::getAnalysisJson).
static const char* const VALUE_KEYS[] = {"winrate", "scoreSelfplay", "scoreLead", "scoreStdev", "utility"};

//Sets the values of the moveInfo info to those of from, a rootInfo: a moveInfo also gives scoreLead as scoreMean.
static void setValues(json& info, const json& from) {
  for(const char* key : VALUE_KEYS)
    info[key] = from[key];
  info["scoreMean"] = from["scoreLead"];
}

//The best legal move of the search's root by the network's raw policy, and its prior: NULL_LOC when the root has no
//evaluation yet. Of equal priors, the first one in the policy's order. KataGo's genmove at a root with no visited child
//(Search::getPlaySelectionValues) reads the policy with root noise, the allowed and the avoided moves, then draws with
//the chosen move's temperature: it plays this move at temperature 0 with none of them.
static Loc bestPolicyMove(const Search& search, double& prior) {
  const SearchNode* root = search.getRootNode();
  const NNOutput* nnOutput = root == NULL ? NULL : root->getNNOutput();
  Loc best = Board::NULL_LOC;
  prior = -1.0;
  if(nnOutput == NULL)
    return best;
  const PolicyView policy = nnOutput->policy();
  const Board& board = search.getRootBoard();
  for(int k = 0; k < policy.n; k++) {
    const Loc loc = NNPos::posToLoc(policy.legalPos(k), board.x_size, board.y_size, search.nnXLen, search.nnYLen);
    if(policy.probAt(k) > prior && search.getRootHist().isLegal(board, loc, search.rootPla)) {
      best = loc;
      prior = policy.probAt(k);
    }
  }
  return best;
}

//The moveInfo of a move with no visits at the search's root, with the fields that KataGo's policy fill gives such a
//move (Search::getAnalysisDataOfSingleChild, getAnalysisJson's fields). KataGo gives none at a root with no visited
//child. There, the first-play value has no reduction (rootFpuLossProp 0, KataGo's default), so the values are the
//root's (rootInfo, in the report's perspective). The bounds, the weights and the play selection value are 0, the line
//is the move alone, and the ownership is the root's tree's.
static json unvisitedMoveInfo(
  const Search& search, const RootViews::Report& report, Loc loc, double prior, const json& rootInfo
) {
  const string move = Location::toString(loc, search.getRootBoard());
  json info;
  info["move"] = move;
  info["visits"] = 0;
  info["weight"] = 0.0;
  setValues(info, rootInfo);
  if(report.includeNoResultValue)
    info["noResultValue"] = 0.0;
  info["prior"] = Global::roundDynamic(prior, 8);
  info["lcb"] = rootInfo["winrate"];
  info["utilityLcb"] = 0.0;
  info["order"] = 0;
  info["edgeVisits"] = 0;
  info["edgeWeight"] = 0.0;
  info["playSelectionValue"] = 0.0;
  info["pv"] = json::array({move});
  if(report.includePVVisits) {
    info["pvVisits"] = json::array({0});
    info["pvEdgeVisits"] = json::array({0});
  }
  if(report.includeMovesOwnershipStdev) {
    const std::pair<vector<double>, vector<double>> ownership =
      search.getAverageAndStandardDeviationTreeOwnership(report.perspective, NULL, 0);
    if(report.includeMovesOwnership)
      info["ownership"] = json(ownership.first);
    info["ownershipStdev"] = json(ownership.second);
  }
  else if(report.includeMovesOwnership)
    info["ownership"] = json(search.getAverageTreeOwnership(report.perspective, NULL, 0));
  return info;
}

RootViews::Searches::Searches(
  const Board& rootBoard, const BoardHistory& rootHist, Player rootPla, const vector<string>& views,
  const Settings& settings, const Report& report
)
  : rootBoard_(rootBoard), rootHist_(rootHist), rootPla_(rootPla), views_(views), settings_(settings), report_(report)
{
  rootHist.requireTurn(rootBoard,rootPla);  //as each search of a root (Search::beginSearch), before its views are read
  //Every search reports its values from one side: the report's perspective as the root has it. A check's root has
  //another player to move.
  report_.perspective =
    report.perspective == P_BLACK || (report.perspective != P_WHITE && rootPla == P_BLACK) ? P_BLACK : P_WHITE;
  moverSign_ = rootPla == report_.perspective ? 1.0 : -1.0;
  testAssert(!views.empty());
  //KataGame fork (abscls-il4e.12): a cover of one view gets the usual search in that view, with the halving too.
  if(views.size() == 1)
    settings_.halving = false;
  boards_.reserve(views.size());
  for(const string& view : views) {
    boards_.push_back(rootBoard);
    string why;
    bool suc = setBoardView(boards_.back(), view, why);
    testAssert(suc);
  }
  //Each root move of the root's own view, by its child position, so that a move that the root's view names keeps its
  //text there. A move that it cannot name keeps its text in its pass's view, and the moveInfo gives that view
  //("view").
  if(views.size() > 1 || !views[0].empty()) {
    vector<int> actions;
    GameRules::legal_actions(rootBoard.pos, actions);
    for(int action : actions)
      ownMoves_[childHash(rootBoard, Board::moveLocOfAction(action))] = Board::moveLocOfAction(action);
  }
}

bool RootViews::Searches::next() {
  if(!prepared_)
    prepareNext();
  prepared_ = false;
  current_ = upcoming_;
  upcoming_ = -1;
  return current_ >= 0;
}

Search& RootViews::Searches::target(Search& own) const {
  if(kept_ != nullptr)
    return *kept_;
  own.setPosition(pla_, board_, hist_);
  return own;
}

void RootViews::Searches::prepare(const Spec& spec, double share) {
  specs_.push_back(spec);
  upcoming_ = (int)specs_.size() - 1;
  share_ = share;
  kept_ = nullptr;
  visits_ = 0;
  newVisits_ = 0;
  searchRound_ = spec.pass < 0 && settings_.halving ? round_ + 1 : 0;
  if(spec.pass >= 0) {
    board_ = boards_[spec.pass];
    hist_ = rootHist_;
    pla_ = rootPla_;
    if(settings_.halving)
      visits_ = newVisits_ = spec.newVisits;
    return;
  }
  Child& child = children_[spec.candidate];
  board_ = child.boards[spec.view];
  hist_ = child.hist;
  pla_ = child.pla;
  if(!settings_.halving)
    return;
  //The halving: the candidate's tree in this view of its child, kept from round to round.
  KeptTree& tree = child.trees[spec.view];
  if(tree.search == nullptr) {
    testAssert(own_ != nullptr);
    const string seed =
      own_->randSeed + "/rootViews/" + Global::intToString(spec.candidate) + "/" + Global::intToString(spec.view);
    std::unique_ptr<Search> s(
      new Search(own_->searchParams, own_->nnEvaluator, own_->humanEvaluator, own_->logger, seed));
    s->alwaysIncludeOwnerMap = own_->alwaysIncludeOwnerMap;
    s->setDiversityState(own_->diversityState);
    if(own_->evalCache != nullptr)
      s->setExternalEvalCache(own_->evalCache);
    s->rgscTracker = own_->rgscTracker;
    s->rgscSwingTracker = own_->rgscSwingTracker;
    s->setPosition(pla_, board_, hist_);
    s->fixedScoreCenter = scoreCenter_;
    s->diversityMoverIntoRoot = rootPla_;
    if(!child.views[spec.view].empty())
      s->diversityRewardBoard = std::make_shared<const Board>(child.board);
    tree.search = std::move(s);
  }
  tree.visits += spec.newVisits;
  visits_ = tree.visits;
  newVisits_ = spec.newVisits;
  kept_ = tree.search.get();
}

void RootViews::Searches::makeChild(size_t c) {
  //The move in the root's own view when that view names it. Else in its pass's view, and then the child's history
  //starts at the child (restartHistory), as GTP's game after such a move. The child has the rule's view, as every
  //position after an action has.
  Candidate& cand = results_.candidates[c];
  Child& child = children_[c];
  const bool own = cand.own != Board::NULL_LOC;
  child.board = own ? rootBoard_ : boards_[cand.pass];
  child.hist = rootHist_;
  child.hist.makeBoardMoveAssumeLegal(child.board, own ? cand.own : cand.loc, rootPla_, NULL);
  child.ends = child.hist.isGameFinished;
  if(child.ends)
    return;  //the pass's value is the result's
  if(!own)
    restartHistory(child.board, child.hist);
  child.pla = child.hist.presumedNextMovePla;
  child.views = settings_.childViews ? cover(child.board) : vector<string>{""};
  for(const string& view : child.views) {
    child.boards.push_back(child.board);
    string why;
    const bool suc = setBoardView(child.boards.back(), view, why);
    testAssert(suc);
  }
  child.trees.resize(child.views.size());
  cand.children.resize(child.views.size());
}

int64_t RootViews::Searches::passVisits(int i) const {
  testAssert(budget_ > 0);
  const int64_t numViews = (int64_t)views_.size();
  //The ceiling of the product, less 1e-9 so that a rounding error of the double above a whole number (such as
  //0.55 x 100 = 55.00000000000001) does not add a visit.
  const int64_t passes = numViews == 1 ? budget_ : (int64_t)ceil(settings_.passShare * (double)budget_ - 1e-9);
  return std::max((int64_t)1, passes / numViews + (i < passes % numViews ? 1 : 0));
}

void RootViews::Searches::prepareNext() {
  upcoming_ = -1;
  const int numViews = (int)views_.size();
  if(nextSearch_ < numViews) {
    //A pass: the root in one view, with an even share of the passes' share (one view: the whole budget). With the
    //halving, the passes take passShare of the budget, split among them as evenly as whole visits allow.
    const int i = nextSearch_++;
    Spec spec;
    spec.pass = i;
    if(settings_.halving)
      spec.newVisits = passVisits(i);
    prepare(spec, numViews == 1 ? 1.0 : settings_.passShare / numViews);
    return;
  }
  if(numViews == 1 || results_.candidates.empty())
    return;
  if(!started_) {
    started_ = true;
    //The candidates by their passes' values.
    const vector<Candidate>& candidates = results_.candidates;
    order_.resize(candidates.size());
    for(size_t i = 0; i < order_.size(); i++)
      order_[i] = i;
    std::stable_sort(order_.begin(), order_.end(), [&](size_t a, size_t b) {
      return candidates[a].value > candidates[b].value;
    });
    children_.resize(candidates.size());
    if(settings_.halving)
      startHalving();
    else {
      //The checks of the finalists, the candidates with the best values of the passes: a search of each one's child
      //position, in each view of the child's.
      numFinalists_ = std::min<size_t>(std::max(1, settings_.finalists), order_.size());
      for(size_t f = 0; f < numFinalists_; f++) {
        makeChild(order_[f]);
        const Child& child = children_[order_[f]];
        for(size_t v = 0; !child.ends && v < child.views.size(); v++) {
          Spec spec;
          spec.candidate = (int)order_[f];
          spec.view = (int)v;
          queue_.push_back(spec);
        }
      }
    }
  }
  if(settings_.halving) {
    //The round's searches, then the next round's.
    while(queue_.empty()) {
      if(round_ >= (int)schedule_.size())
        return;
      endRound();
      if(!startRound())
        return;
    }
  }
  if(queue_.empty())
    return;
  const Spec spec = queue_.front();
  queue_.erase(queue_.begin());
  //A check's share: the checks' share of the visits, even among the finalists and then among each child's views. The
  //halving's searches take their visits as whole numbers.
  double share = 0.0;
  if(!settings_.halving)
    share = (1.0 - settings_.passShare) / numFinalists_ / children_[spec.candidate].views.size();
  prepare(spec, share);
}

void RootViews::Searches::startHalving() {
  //The candidates whose child does not end the game, in the order of their passes' values.
  vector<size_t> searched;
  for(size_t c : order_) {
    makeChild(c);
    if(!children_[c].ends)
      searched.push_back(c);
  }
  //The budget after the passes.
  int64_t passes = 0;
  for(int i = 0; i < (int)views_.size(); i++)
    passes += passVisits(i);
  schedule_ = halvingSchedule((int)searched.size(), std::max((int64_t)0, budget_ - passes));
  considered_ = searched;
  round_ = -1;
  startRound();
}

bool RootViews::Searches::startRound() {
  round_++;
  queue_.clear();
  roundVisits_ = 0;
  roundSeconds_ = -1.0;
  if(round_ >= (int)schedule_.size())
    return false;
  const vector<int64_t>& visits = schedule_[round_];
  testAssert(visits.size() == considered_.size());
  for(size_t i = 0; i < visits.size(); i++) {
    if(visits[i] <= 0)
      continue;  //out: the budget ended in this round
    const size_t c = considered_[i];
    Candidate& cand = results_.candidates[c];
    cand.round = round_ + 1;
    cand.roundVisits = visits[i];
    //The candidate's visits split evenly among its child's views, at least 1 each.
    const int64_t n = (int64_t)children_[c].views.size();
    for(int64_t v = 0; v < n; v++) {
      Spec spec;
      spec.candidate = (int)c;
      spec.view = (int)v;
      spec.newVisits = std::max((int64_t)1, visits[i] / n + (v < visits[i] % n ? 1 : 0));
      roundVisits_ += spec.newVisits;
      queue_.push_back(spec);
    }
  }
  return true;
}

void RootViews::Searches::endRound() {
  //The round's candidates by their values, of equal values in the order of before: the better ones remain for the
  //next round, as many as it has.
  if(round_ + 1 >= (int)schedule_.size())
    return;
  const vector<Candidate>& candidates = results_.candidates;
  std::stable_sort(considered_.begin(), considered_.end(), [&](size_t a, size_t b) {
    return candidates[a].value > candidates[b].value;
  });
  considered_.resize(schedule_[round_ + 1].size());
}

double RootViews::Searches::seconds(double moveSeconds, double timeLeft) {
  testAssert(current_ >= 0);
  if(moveSeconds >= 1e20)
    return 1e20;
  timeLeft = std::max(0.0, timeLeft);
  double seconds = moveSeconds * share_;
  if(settings_.halving && specs_[current_].pass < 0) {
    if(roundSeconds_ < 0.0)
      roundSeconds_ = timeLeft / (double)((int)schedule_.size() - round_);
    seconds = roundSeconds_ * (double)newVisits_ / (double)std::max((int64_t)1, roundVisits_);
  }
  return std::min(seconds, timeLeft);
}

bool RootViews::Searches::done(Search& search, Loc chosen) {
  testAssert(current_ >= 0);
  //The caller's own search, whose settings for its next search done() sets: a pass's or a check's, not a kept tree's.
  const bool own = specs_[current_].pass >= 0 || !settings_.halving;
  json out;
  const bool suc = analysisJson(search, report_, out);
  if(suc) {
    if(current_ == 0 && views_.size() > 1) {
      search.fixedScoreCenter = search.recentScoreCenter;
      scoreCenter_ = search.recentScoreCenter;
    }
    if(specs_[current_].pass >= 0)
      own_ = &search;
    record(results_, search, out, chosen);
  }
  current_ = -1;
  if(!suc) {
    if(own) {
      search.diversityMoverIntoRoot = C_EMPTY;
      search.diversityRewardBoard = nullptr;
    }
    return false;
  }
  //The next search, for its setting of the diversity term (abscls-e0gz, rootviews.h): a check on the caller's search
  //takes the root mover's term, and the reward of the child in the rule's view when it searches another view.
  prepareNext();
  prepared_ = true;
  if(own) {
    const bool check = upcoming_ >= 0 && specs_[upcoming_].candidate >= 0 && !settings_.halving;
    search.diversityMoverIntoRoot = check ? rootPla_ : C_EMPTY;
    search.diversityRewardBoard = nullptr;
    if(check) {
      const Spec& spec = specs_[upcoming_];
      const Child& child = children_[spec.candidate];
      if(!child.views[spec.view].empty())
        search.diversityRewardBoard = std::make_shared<const Board>(child.board);
    }
  }
  return true;
}

bool RootViews::Searches::result(json& ret, Choice& choice, const Search* running) const {
  if(running == nullptr || current_ < 0)
    return respond(results_, ret, choice);
  Results results = results_;
  json out;
  if(analysisJson(*running, report_, out))
    record(results, *running, out, Board::NULL_LOC);
  return respond(results, ret, choice);
}

bool RootViews::analysisJson(const Search& search, const Report& report, json& out) {
  return search.getAnalysisJson(
    report.perspective, report.analysisPVLen, report.preventEncore, report.includePolicy, report.includeOwnership,
    report.includeOwnershipStdev, report.includeMovesOwnership, report.includeMovesOwnershipStdev,
    report.includePVVisits, report.includeNoResultValue, out);
}

//The analysis out of the current search, search, into results.
void RootViews::Searches::record(Results& results, const Search& search, json& out, Loc chosen) const {
  results.numSearches++;
  const Spec& spec = specs_[current_];
  const int64_t rootVisits = out["rootInfo"]["visits"].get<int64_t>();
  if(spec.pass >= 0)
    results.totalVisits += rootVisits;
  const int numViews = (int)views_.size();
  if(numViews == 1) {
    results.single = std::move(out);
    results.chosen = chosen;
    return;
  }
  if(spec.pass >= 0) {
    //A pass: its best moves are candidates, and a move that two passes find is one candidate, by its child position.
    const int i = spec.pass;
    int taken = 0;
    for(const json& info : out["moveInfos"]) {
      Loc loc;
      if(taken >= settings_.candidates)
        break;
      if(info.contains("isSymmetryOf") || !Location::tryOfString(info["move"].get<string>(), boards_[i], loc))
        continue;
      taken++;
      const Hash128 child = childHash(boards_[i], loc);
      const double value = moverSign_ * info["utility"].get<double>();
      const int64_t visits = info["visits"].get<int64_t>();
      auto found = results.byChild.find(child);
      if(found == results.byChild.end()) {
        results.byChild[child] = results.candidates.size();
        results.candidates.push_back(Candidate{i, loc, ownMove(child), info, value, visits, json(), {}, 0, 0});
        continue;
      }
      Candidate& c = results.candidates[found->second];
      c.value = (c.value * c.visits + value * visits) / std::max<int64_t>(1, c.visits + visits);
      if(visits > c.info["visits"].get<int64_t>()) {
        c.pass = i;
        c.loc = loc;
        c.info = info;
      }
      c.visits += visits;
    }
    //A first pass with no candidate (its root alone: 1 visit) gives its root's best legal move by the network's
    //policy, the move while no search gives a candidate (respond).
    if(i == 0 && results.candidates.empty()) {
      double prior;
      const Loc loc = bestPolicyMove(search, prior);
      if(loc != Board::NULL_LOC) {
        json info = unvisitedMoveInfo(search, report_, loc, prior, out["rootInfo"]);
        const double value = moverSign_ * info["utility"].get<double>();
        const Loc own = ownMove(childHash(boards_[0], loc));
        results.policyMove.push_back(Candidate{0, loc, own, std::move(info), value, 0, json(), {}, 0, 0});
      }
    }
    out["view"] = views_[i];
    results.passes.push_back(std::move(out));
    return;
  }
  //A child search (a check, or a search of the halving) in one view of the child: the child's values, those of its
  //best view for the child's mover, replace its candidate's, and its line follows the candidate's move. A kept tree
  //counts only its new visits.
  Candidate& c = results.candidates[spec.candidate];
  ChildSearch& childSearch = c.children[spec.view];
  results.totalVisits += rootVisits - childSearch.visits;
  childSearch.visits = rootVisits;
  childSearch.rootInfo = out["rootInfo"];
  childSearch.value = moverSign_ * childSearch.rootInfo["utility"].get<double>();
  childSearch.best = out["moveInfos"].empty() ? json() : out["moveInfos"][0];
  const int bestView = childValue(c, children_[spec.candidate].pla);
  //A line of the rule's view: the child's moves of another view name other actions.
  if(!c.children[bestView].best.is_null() && children_[spec.candidate].views[bestView].empty()) {
    const json& best = c.children[bestView].best;
    json pv = json::array();
    pv.push_back(c.info["move"]);
    for(const json& move : best["pv"])
      pv.push_back(move);
    c.info["pv"] = pv;
    //The numbers by move of the line (includePVVisits): the candidate's own in its pass, then the check's.
    for(const char* key : {"pvVisits", "pvEdgeVisits"}) {
      if(!c.info.contains(key) || c.info[key].empty() || !best.contains(key))
        continue;
      json byMove = json::array();
      byMove.push_back(c.info[key][0]);
      for(const json& n : best[key])
        byMove.push_back(n);
      c.info[key] = std::move(byMove);
    }
  }
}

//The child's value from its searches: the best of its views' values for the child's mover, the highest when the root's
//player moves again and the lowest when the opponent moves (of equal values, the first view). Returns that view.
int RootViews::Searches::childValue(Candidate& c, Player childPla) const {
  int best = -1;
  for(int v = 0; v < (int)c.children.size(); v++) {
    const ChildSearch& childSearch = c.children[v];
    if(childSearch.rootInfo.is_null())
      continue;
    const double value = childSearch.value;
    if(best < 0 || (childPla == rootPla_ ? value > c.children[best].value : value < c.children[best].value))
      best = v;
  }
  testAssert(best >= 0);
  c.check = c.children[best].rootInfo;
  c.value = c.children[best].value;
  return best;
}

//The move of the root's own view with that child, or NULL_LOC.
Loc RootViews::Searches::ownMove(const Hash128& child) const {
  auto own = ownMoves_.find(child);
  return own == ownMoves_.end() ? Board::NULL_LOC : own->second;
}

//Names a moveInfo's move by its move of the root's own view, or gives it the view that names it.
void RootViews::Searches::nameMove(json& info, Loc own, const string& view) const {
  if(own == Board::NULL_LOC) {
    info["view"] = view;
    return;
  }
  const string text = Location::toString(own, rootBoard_);
  info["move"] = text;
  if(info.contains("pv") && !info["pv"].empty())
    info["pv"][0] = text;
}

//The response from results: a cover of one view gives its search's analysis. With more, the finalists by their checks'
//values, then the other candidates by their passes' values (before the checks, every candidate by its passes' values).
//A check's values replace its candidate's, and the best candidate's are the root's. With no candidate, the first
//pass's policy move (Results::policyMove), whose values are its root's.
bool RootViews::Searches::respond(const Results& results, json& ret, Choice& choice) const {
  //The choice: the move of the root's own view when it names the move, else the move in its view. And the move's pass,
  //with the move in that pass's view.
  auto setChoice = [&choice](Loc loc, Loc own, const string& view, int pass) {
    choice.loc = own != Board::NULL_LOC ? own : loc;
    choice.view = own != Board::NULL_LOC ? string() : view;
    choice.pass = pass;
    choice.passLoc = loc;
  };
  if(views_.size() == 1) {
    if(results.single.is_null())
      return false;
    ret = results.single;
    const Board& board = boards_[0];
    const Loc chosen = results.chosen;
    setChoice(chosen, Board::NULL_LOC, views_[0], 0);
    if(!views_[0].empty()) {
      for(json& info : ret["moveInfos"]) {
        Loc loc;
        if(Location::tryOfString(info["move"].get<string>(), board, loc))
          nameMove(info, ownMove(childHash(board, loc)), views_[0]);
      }
      ret["view"] = views_[0];  //the frame of the ownership and the policy
      if(chosen != Board::NULL_LOC)
        setChoice(chosen, ownMove(childHash(board, chosen)), views_[0], 0);
    }
    ret["rootInfo"]["views"] = views_;
    ret["rootInfo"]["searches"] = results.numSearches;
    return true;
  }
  //No pass found a candidate (abscls-csmy): a pass of 1 visit searches its root only. The move is then the first pass's
  //policy move, with no temperature, as the best check has none. No other search runs (a search of the rule's view
  //with 1 visit would also give its policy move), so the passes, the visits and the bot's position stay as the passes
  //left them. The first pass is the search of the cover's first view: Blueprints' cover takes first the view that holds
  //the most legal placements, the rule's view when it holds as many as any view.
  const vector<Candidate>& candidates = results.candidates.empty() ? results.policyMove : results.candidates;
  if(candidates.empty())
    return false;
  auto byValue = [&](size_t a, size_t b) { return candidates[a].value > candidates[b].value; };
  vector<size_t> order = order_;
  if(order.empty()) {
    order.resize(candidates.size());
    for(size_t i = 0; i < order.size(); i++)
      order[i] = i;
    std::stable_sort(order.begin(), order.end(), byValue);
  }
  if(settings_.halving && &candidates == &results.candidates) {
    //KataGame fork (abscls-il4e.12): the halving's candidates of the last round first, by their values, and of a
    //round that the budget ended, those with the round's most visits first. Then the candidates out after each
    //earlier round, the latest round first, each by their values. A candidate whose child ends the game competes with
    //the last round's.
    auto ends = [&](size_t c) { return c < children_.size() && children_[c].ends; };
    std::pair<int, int64_t> top(0, 0);
    for(size_t c = 0; c < candidates.size(); c++)
      if(!ends(c))
        top = std::max(top, std::make_pair(candidates[c].round, candidates[c].roundVisits));
    auto key = [&](size_t c) {
      return ends(c) ? top : std::make_pair(candidates[c].round, candidates[c].roundVisits);
    };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return key(a) != key(b) ? key(a) > key(b) : candidates[a].value > candidates[b].value;
    });
  }
  else if(!order_.empty())
    std::stable_sort(order.begin(), order.begin() + numFinalists_, byValue);

  json moveInfos = json::array();
  json checks = json::array();
  for(size_t i = 0; i < order.size(); i++) {
    const Candidate& c = candidates[order[i]];
    json info = c.info;
    info["visits"] = c.visits;
    info["order"] = (int)i;
    if(!c.check.is_null()) {
      setValues(info, c.check);
      int64_t checkVisits = 0;
      for(const ChildSearch& childSearch : c.children)
        checkVisits += childSearch.visits;
      info["checkVisits"] = checkVisits;
    }
    if(settings_.halving)
      info["round"] = c.round;
    nameMove(info, c.own, views_[c.pass]);
    //Each child search's analysis, one for each view of the child that a search gave.
    for(size_t v = 0; v < c.children.size(); v++) {
      if(c.children[v].rootInfo.is_null())
        continue;
      json check;
      check["move"] = info["move"];
      if(info.contains("view"))
        check["view"] = info["view"];
      const string& childView = children_[order[i]].views[v];
      if(!childView.empty())
        check["childView"] = childView;
      check["rootInfo"] = c.children[v].rootInfo;
      checks.push_back(std::move(check));
    }
    moveInfos.push_back(std::move(info));
  }
  const Candidate& top = candidates[order[0]];
  setChoice(top.loc, top.own, views_[top.pass], top.pass);
  const json& best = moveInfos[0];
  json rootInfo;
  rootInfo["visits"] = results.totalVisits;
  for(const char* key : VALUE_KEYS)
    rootInfo[key] = best[key];
  Hash128 thisHash = rootBoard_.getSitHashWithSimpleKo(rootPla_), symHash = thisHash;
  for(int symmetry : SymmetryHelpers::ALLOWED) {
    const Hash128 hash = SymmetryHelpers::getSymBoard(rootBoard_, symmetry).getSitHashWithSimpleKo(rootPla_);
    if(hash < symHash)
      symHash = hash;
  }
  rootInfo["thisHash"] = Global::uint64ToHexString(thisHash.hash1) + Global::uint64ToHexString(thisHash.hash0);
  rootInfo["symHash"] = Global::uint64ToHexString(symHash.hash1) + Global::uint64ToHexString(symHash.hash0);
  rootInfo["currentPlayer"] = PlayerIO::playerToStringShort(rootPla_);
  rootInfo["views"] = views_;
  rootInfo["searches"] = results.numSearches;
  ret["moveInfos"] = std::move(moveInfos);
  ret["rootInfo"] = std::move(rootInfo);
  ret["passes"] = results.passes;
  ret["checks"] = std::move(checks);
  return true;
}

void RootViews::resetSearchSettings(Search& search) {
  search.fixedScoreCenter = std::numeric_limits<double>::quiet_NaN();
  search.diversityMoverIntoRoot = C_EMPTY;
  search.diversityRewardBoard = nullptr;
}

void RootViews::runSearch(Search& search, const Searches& searches, double seconds,
                          const std::function<void()>* searchBegun, std::function<bool()>* shouldStopEarly) {
  const SearchParams saved = search.searchParams;
  search.searchParams.maxVisits = searches.visits();
  search.searchParams.maxPlayouts = searches.newVisits();
  search.searchParams.maxTime = seconds;
  try {
    search.runWholeSearch(searchBegun, shouldStopEarly, false, TimeControls(), 1.0);
  }
  catch(...) {
    search.searchParams = saved;
    throw;
  }
  search.searchParams = saved;
}

//KataGame fork (abscls-il4e.12): RootViews::search with the halving, for a cover of more views. Each search runs on
//the bot's search (a pass) or on its kept tree (a child search) in this thread, while the bot does not search, with its
//visits as a whole number. The budget is the visits of one search of the bot's limits times the search factor. Under
//a time limit (the clock's or the params' maxTime), the move has one time: the clock's recommended time for the root
//(TimeControls::getTime with the lag buffer, times overallocateTimeFactor, between the clock's least and most time,
//then times the search factor, as Search::recomputeSearchTimeLimit gives it without its other adjustments), at most the
//clock's most time for the move. The passes take their share of it, and each round of the halving an even share of
//the time left for the rounds left (Searches::seconds). When the time ends, the move is the best by the values so far.
static bool searchHalving(
  Search& own, RootViews::Searches& searches, const Board& rootBoard, const BoardHistory& rootHist,
  const TimeControls& tc, double searchFactor, const std::function<void()>& onSearchBegun,
  std::function<bool()>& isStopped, json& ret, RootViews::Choice& choice
) {
  const SearchParams& params = own.searchParams;
  const double cap = (double)((int64_t)1 << 62);
  int64_t budget = std::min(params.maxVisits, params.maxPlayouts);
  if(searchFactor != 1.0)
    budget = (int64_t)ceil(std::min(cap, budget * searchFactor));
  searches.setBudget(std::max((int64_t)1, budget));
  double moveSeconds = params.maxTime < 1.0e12 ? params.maxTime * searchFactor : 1e20;
  if(!tc.isEffectivelyUnlimitedTime()) {
    double minTime, recommendedTime, maxTime;
    tc.getTime(rootBoard, rootHist, params.lagBuffer, minTime, recommendedTime, maxTime);
    const double recommended = std::max(minTime, std::min(maxTime, recommendedTime * params.overallocateTimeFactor));
    moveSeconds = std::min(moveSeconds, std::min(maxTime, recommended * searchFactor));
  }
  ClockTimer timer;
  for(int n = 0; searches.next(); n++) {
    const double timeLeft = moveSeconds - timer.getSeconds();
    if(n > 0 && moveSeconds < 1e20 && timeLeft <= 0.0)
      break;
    Search& search = searches.target(own);
    RootViews::runSearch(
      search, searches, searches.seconds(moveSeconds, timeLeft), n == 0 && onSearchBegun ? &onSearchBegun : nullptr,
      &isStopped);
    if(isStopped())
      return false;
    if(!searches.done(search, Board::NULL_LOC))
      return false;
  }
  return searches.result(ret, choice);
}

bool RootViews::search(
  AsyncBot* bot, const Board& rootBoard, const BoardHistory& rootHist, Player rootPla,
  const vector<string>& views, const TimeControls& tc, double searchFactor,
  const Settings& settings, const Report& report,
  const std::function<void()>& onSearchBegun, const std::function<bool()>& stopped,
  json& ret, Choice& choice
) {
  //Each search, with its share of the limits (genMoveSynchronous's searchFactor): the first takes onSearchBegun, and a
  //later one stops at once when stopped() is true.
  Search* search = bot->getSearchStopAndWait();
  const SettingsReset settingsReset{*search};
  std::function<bool()> isStopped = [&stopped]() noexcept {
    return stopped && stopped();
  };
  if(settings.halving && views.size() > 1) {
    std::unique_ptr<Searches> searches(new Searches(rootBoard, rootHist, rootPla, views, settings, report));
    return searchHalving(*search, *searches, rootBoard, rootHist, tc, searchFactor, onSearchBegun, isStopped, ret,
                         choice);
  }
  std::function<void()> stopIfEnded = [&]() noexcept {
    if(isStopped())
      bot->stopWithoutWait();
  };
  //The clock of each search: the root's limit for one move (TimeControls::getTime, before the lag buffer, which each
  //search applies) is each search's. A check's root is the next position, and its own limit can be larger: when the
  //root's move has more of its turn to come, Fischer's and absolute time give it at most its share of the time left.
  TimeControls clock = tc;
  if(!tc.isEffectivelyUnlimitedTime()) {
    double minTime, recommendedTime, maxTime;
    tc.getTime(rootBoard, rootHist, 0.0, minTime, recommendedTime, maxTime);
    clock.maxTimePerMove = maxTime;
  }
  std::unique_ptr<Searches> searches(new Searches(rootBoard, rootHist, rootPla, views, settings, report));
  for(int n = 0; searches->next(); n++) {
    bot->setPosition(searches->pla(), searches->board(), searches->hist());
    const Loc chosen = bot->genMoveSynchronous(
      searches->pla(), clock, searches->share() * searchFactor, n == 0 ? onSearchBegun : stopIfEnded);
    if(views.size() > 1 && isStopped())
      return false;
    if(!searches->done(*search, chosen))
      return false;
  }
  return searches->result(ret, choice);
}
