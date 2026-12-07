#ifndef PROGRAM_ROOTVIEWS_H_
#define PROGRAM_ROOTVIEWS_H_

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "../core/config_parser.h"
#include "../search/asyncbot.h"
#include "../external/nlohmann_json/json.hpp"

//KataGame fork (abscls-il4e.3, abscls-il4e.4, abscls-il4e.9): the root views, for a game whose network sees a part of a
//larger board (Blueprints: a view of 67 x 67 points of its rules board). The game gives views that hold every legal
//move of the root between them (GameInterface::viewCover). With one view, the search is the one of that view: the usual
//search when the rules' view holds every move. With more, each view gets a search of the root in that view (a pass)
//with a share of the visits. Each pass's best moves are the candidates, and a move that two passes find is one
//candidate (the same child position). The candidates with the best child values from the root mover's side then get a
//search of their child position each (a check), with the rest of the visits, and the move is the check with the best
//value. The passes and the checks take the first pass's score centre, so that their utilities have one scale. Their
//visits are not compared. A check continues the root mover's search below its candidate's move: with AZdb's diversity
//term, the term stays the root mover's, and the check's root has the move's reward (abscls-e0gz), so that the checks'
//values and the passes' values of a move are one value. When no pass finds a candidate (abscls-csmy: a pass of 1 visit
//searches its root only), the move is the best legal move of the first pass's root by the network's policy, with no
//check. The analysis engine's rootViews (command/analysis.cpp), GTP's genmove (command/gtp.cpp) and Blueprints' engine
//protocol (command/blueprintsprotocol.cpp) all search so.
//
//KataGame fork (abscls-il4e.12): two settings change the searches after the passes (the engine repository's
//games/blueprints/docs/research/root-views-halving.md). With both off, every search is the one above.
//- rootViewsHalving: the halving in place of the checks. Every candidate's child gets a search, and the rest of the
//  budget after the passes goes to them by sequential halving on the schedule of Gumbel AlphaZero's root (Danihelka et
//  al. 2022; halvingSchedule below): rounds of even visits, after each the better half by their values remain, and the
//  move is the best of the last round, or a candidate whose child ends the game with a better value (it gets no
//  search). Round 1 takes the candidates in the order of their passes' values. A candidate keeps one tree for each view
//  of its child (one Search, kept()), and each round continues it. The values are those of the child searches alone:
//  no prior and no noise.
//- rootViewsChildViews: a child search (a check, or a search of the halving) searches the child in each view of the
//  child's cover (cover() of the child, in the rule's view), each with an even share of the child's visits, at least
//  1. The child's value is then the best of its views' values for the child's mover: the highest when the root's
//  player moves again, the lowest when the opponent moves.
//A child search in a view other than the rule's takes the reward of the candidate's move on the child in the rule's
//view (Search::diversityRewardBoard).
namespace RootViews {
  struct Settings {
    double passShare = 0.5;  //rootViewsPassShare: the passes' share of the visits, the playouts and the time
    int candidates = 2;      //rootViewsCandidates: each pass's best moves that become candidates
    int finalists = 3;       //rootViewsFinalists: the candidates that get a check (the split's, without halving)
    bool halving = false;    //rootViewsHalving (above)
    bool childViews = false; //rootViewsChildViews (above)
  };
  //The config's rootViewsPassShare, rootViewsCandidates, rootViewsFinalists, rootViewsHalving and rootViewsChildViews,
  //each the default above when absent.
  Settings loadSettings(ConfigParser& cfg);

  //The halving's rounds of m candidates (in the order of their rank) with budget new visits: for each round, the new
  //visits of each candidate of the round by its rank there. Sequential Halving's schedule as mctx computes it
  //(seq_halving.py, get_sequence_of_considered_visits): ceil(log2 m) phases, each candidate of a round max(1,
  //floor(budget / (ceil(log2 m) x the round's candidates))) visits, then the best half remain, at least 2. The last two
  //take the rest of the budget in equal parts, an odd visit unused, so that both end with the most visits. A round that
  //the budget cannot fill is the last: its first candidates get one visit more than the others until the budget is
  //spent, as mctx's sequence cut at the budget gives them. m = 1: the one candidate takes the budget. Rounds of no
  //visits are left out.
  std::vector<std::vector<int64_t>> halvingSchedule(int m, int64_t budget);

  //The views of a cover of the board's position (GameInterface::viewCover): {""} when the rules' view holds every
  //legal move.
  std::vector<std::string> cover(const Board& board);

  //Sets the game's view on the board (GameInterface::setView), or returns false with the reason. "" leaves it as it is.
  bool setBoardView(Board& board, const std::string& view, std::string& why);

  //Starts the history again at the board's position, at the history's turn number, after a move in a view of its own:
  //the search's graph hash replays the history's moves from its start, where such a move would name another action.
  //The game's position keeps what its inputs read of the earlier moves.
  void restartHistory(const Board& board, BoardHistory& hist);

  //What each search reports: the arguments of Search::getAnalysisJson.
  struct Report {
    Player perspective = C_EMPTY;
    int analysisPVLen = 15;
    bool preventEncore = true;
    bool includePolicy = false;
    bool includeOwnership = false;
    bool includeOwnershipStdev = false;
    bool includeMovesOwnership = false;
    bool includeMovesOwnershipStdev = false;
    bool includePVVisits = false;
    bool includeNoResultValue = false;
  };
  //The analysis engine's response of the search as it is now: Search::getAnalysisJson with the report's arguments.
  bool analysisJson(const Search& search, const Report& report, nlohmann::json& out);

  //The move that the search chose: a move of the root's own view (view ""), or a move that only another view names,
  //with that view (loc is then the move in it). KataGame fork (abscls-il4e.11): pass, the pass that gave the move (its
  //view the cover's view of that index), and passLoc, the move in that pass's view, for self-play, which names each
  //move in the view of its search (Play::runGame).
  struct Choice {
    Loc loc = Board::NULL_LOC;
    std::string view;
    int pass = -1;
    Loc passLoc = Board::NULL_LOC;
  };

  //The searches of the root's views (above), one at a time, for a caller that runs each search: search() below runs
  //them on an AsyncBot, and Blueprints' engine protocol (command/blueprintsprotocol.cpp) runs them in slices. next()
  //gives each search's root and its share of the limits, done() takes the search at its end, and result() gives the
  //response at any time. It holds boards of the game's whole board: keep it on the heap. KataGame fork
  //(abscls-il4e.12): with the halving, the child searches follow the passes round by round, each on its kept tree
  //(kept()), with its visits as whole numbers (visits(), newVisits()) of the budget (setBudget).
  class Searches {
  public:
    Searches(
      const Board& rootBoard, const BoardHistory& rootHist, Player rootPla, const std::vector<std::string>& views,
      const Settings& settings, const Report& report
    );
    //KataGame fork (abscls-il4e.12): the budget of the whole search in visits, for the halving (Settings::halving),
    //which gives each search its visits as a whole number (visits()). The caller sets it before the first next():
    //the visits of one search with the caller's limits (the fewer of its visits and its playouts).
    void setBudget(int64_t visits) { budget_ = visits; }
    //The next search, or false when every search is done: its root is then board(), hist() and pla(), and its share
    //of the limits share() (genMoveSynchronous's searchFactor). The passes come first, then the checks.
    bool next();
    const Board& board() const { return board_; }
    const BoardHistory& hist() const { return hist_; }
    Player pla() const { return pla_; }
    double share() const { return share_; }
    //KataGame fork (abscls-il4e.12): with the halving, the search's visits as whole numbers in place of share():
    //visits() its limit of visits, which counts the visits of the tree that it continues, and newVisits() its own new
    //visits, also its limit of playouts. 0 without the halving.
    int64_t visits() const { return visits_; }
    int64_t newVisits() const { return newVisits_; }
    //The Search that runs the search: nullptr for the caller's own (a pass, a check), which the caller sets at board(),
    //hist() and pla(), or a child search's kept tree, whose root is set: the caller runs it as it is, with no
    //setPosition and no clearing. Each kept tree takes the caller's search settings at its first search (the params,
    //the network, the ownership, AZdb's state and RGSC's trackers of the search that ran the first pass), the root
    //player's diversity term, the candidate's reward and the first pass's score centre.
    Search* kept() const { return kept_; }
    //The Search that runs the search: kept(), or else own, set at board(), hist() and pla().
    Search& target(Search& own) const;
    //The halving's round of the search, from 1, or 0 for a pass and a check.
    int round() const { return searchRound_; }
    //The search's seconds when the whole search has moveSeconds (none: 1e20 or more), of which timeLeft are left: a
    //pass its share of moveSeconds, and a child search of the halving its share of its round's time, which is the time
    //left at the round's first search over the rounds left, shared among the round's searches by their new visits. At
    //most timeLeft.
    double seconds(double moveSeconds, double timeLeft);
    //The search that next() gave, at its end: its analysis, and chosen, the move that it chose (genMoveSynchronous),
    //which a cover of one view gives as the choice. After the first pass of more views, every later search keeps its
    //score centre (Search::fixedScoreCenter). KataGame fork (abscls-e0gz): done() also finds the next search, whose
    //root board(), hist() and pla() then give, and sets search for it: a check takes the root mover's diversity term
    //and its candidate's reward (Search::diversityMoverIntoRoot = the root's player), a pass and the end of the
    //searches take neither (C_EMPTY). The caller calls resetSearchSettings at its end, also when a search stops early.
    //False when the search gave no analysis.
    bool done(Search& search, Loc chosen);
    //The response, the analysis engine's, and the chosen move, from the searches done and from running, the search
    //that next() gave, as it is now (nullptr: none): a reply during the search, or the best check or pass so far when
    //it stops. With no candidate, the first pass's policy move (policyMove below). False before the first pass's root
    //has its evaluation.
    bool result(nlohmann::json& ret, Choice& choice, const Search* running = nullptr) const;

  private:
    //A search of a candidate's child in one view of the child (a check, or a child search of the halving).
    struct ChildSearch {
      nlohmann::json rootInfo;  //its last analysis's rootInfo, or null before it
      nlohmann::json best;  //its last analysis's best moveInfo, or null
      double value = 0.0;  //its utility from the root mover's side
      int64_t visits = 0;  //its root's visits at its last analysis
    };
    struct Candidate {
      int pass;
      Loc loc;
      Loc own;  //the move in the root's own view, or NULL_LOC
      nlohmann::json info;  //the moveInfo of the pass where it has the most visits
      double value;  //its utility from the root mover's side, the mean of its passes' weighted by their visits
      int64_t visits;  //its visits in the passes
      nlohmann::json check;  //the rootInfo of its check (of the child's best view), or null
      //KataGame fork (abscls-il4e.12): its child searches, one for each view of the child's (Child::views)
      std::vector<ChildSearch> children;
      int round = 0;  //the halving's last round that gave it visits, 0 before
      int64_t roundVisits = 0;  //its new visits in that round
    };
    //What the searches gave.
    struct Results {
      std::vector<Candidate> candidates;
      std::map<Hash128, size_t> byChild;
      //When the first pass gives no candidate: the best legal move of its root by the network's policy, as a
      //candidate of no visits, the move while no search gives a candidate (respond takes it in place of candidates).
      std::vector<Candidate> policyMove;
      nlohmann::json passes = nlohmann::json::array();
      nlohmann::json single;  //the analysis of a cover of one view
      Loc chosen = Board::NULL_LOC;  //and its chosen move
      int numSearches = 0;
      int64_t totalVisits = 0;
    };
    //KataGame fork (abscls-il4e.12): the halving's kept tree of one view of a candidate's child.
    struct KeptTree {
      //null before its first search. A shared_ptr: vector<Child>'s growth copies a Child (its move is not noexcept).
      std::shared_ptr<Search> search;
      int64_t visits = 0;  //its planned visits so far
    };
    //A candidate's child position, for its child searches.
    struct Child {
      bool ends = false;  //the move ends the game: no search
      Board board;  //the child, in the rule's view
      BoardHistory hist;
      Player pla = C_EMPTY;
      std::vector<std::string> views;  //the views that its searches search: {""} without rootViewsChildViews
      std::vector<Board> boards;  //the child in each of them
      std::vector<KeptTree> trees;  //the halving: each view's kept tree
    };
    //A search that next() gave: a pass, or a candidate's child search in one view of the child.
    struct Spec {
      int pass = -1;
      int candidate = -1;  //an index of Results::candidates
      int view = 0;  //the child's view: an index of Child::views
      int64_t newVisits = 0;  //the halving: its new visits
    };
    //The search after the ones that next() gave: its root in board_, hist_ and pla_, its share in share_, and its
    //index in upcoming_ (-1: none).
    void prepareNext();
    //Gives the search spec as the next one.
    void prepare(const Spec& spec, double share);
    //The visits of pass i with the halving: passShare of the budget, split among the passes as evenly as whole visits
    //allow, at least 1 each (one view: the whole budget).
    int64_t passVisits(int i) const;
    //The child of the candidate c, in children_.
    void makeChild(size_t c);
    //The halving: its rounds after the passes, and each next round. False when no round is left.
    void startHalving();
    bool startRound();
    void endRound();
    //The value of candidate c from its child searches (the best view for the child's mover), into c.value and c.check.
    int childValue(Candidate& c, Player childPla) const;
    void record(Results& results, const Search& search, nlohmann::json& out, Loc chosen) const;
    bool respond(const Results& results, nlohmann::json& ret, Choice& choice) const;
    Loc ownMove(const Hash128& child) const;
    void nameMove(nlohmann::json& info, Loc own, const std::string& view) const;

    Board rootBoard_;
    BoardHistory rootHist_;
    Player rootPla_;
    std::vector<std::string> views_;
    Settings settings_;
    Report report_;  //its perspective the side of every search's values
    double moverSign_;  //+1 when it is the root mover's, else -1
    std::map<Hash128, Loc> ownMoves_;  //each move of the root's own view by its child position
    std::vector<Board> boards_;  //the root in each view
    std::vector<size_t> order_;  //the candidates by their passes' values, once the passes are done
    size_t numFinalists_ = 0;  //the first ones of order_ get a check
    int nextSearch_ = 0;  //the next pass, 0 to views_.size() - 1, then views_.size() once the passes are given
    int current_ = -1;  //the search that next() gave and done() did not take yet, or -1
    int upcoming_ = -1;  //the search that prepareNext() found, or -1
    bool prepared_ = false;  //done() found the next search, which next() then gives
    Board board_;
    BoardHistory hist_;
    Player pla_ = C_EMPTY;
    double share_ = 1.0;
    Results results_;
    //KataGame fork (abscls-il4e.12)
    std::vector<Spec> specs_;  //each search that next() gave or will give, by its index (current_, upcoming_)
    std::vector<Child> children_;  //each candidate's child, once its child searches start (by candidate)
    std::vector<Spec> queue_;  //the checks' or the round's searches that next() did not give yet, the next first
    int64_t budget_ = 0;
    int64_t visits_ = 0, newVisits_ = 0;
    Search* kept_ = nullptr;
    int searchRound_ = 0;
    const Search* own_ = nullptr;  //the caller's search of the passes, whose settings a kept tree takes
    double scoreCenter_ = 0.0;  //the first pass's
    std::vector<std::vector<int64_t>> schedule_;  //the halving's rounds
    int round_ = -1;  //the round that runs (an index of schedule_), -1 before the halving
    std::vector<size_t> considered_;  //the round's candidates by their rank
    int64_t roundVisits_ = 0;  //the round's new visits in all
    double roundSeconds_ = -1.0;  //the round's time, -1 before its first search's seconds()
    bool started_ = false;  //the halving or the checks started
  };

  //KataGame fork (abscls-il4e.12): runs on search, in this thread, the search that searches.next() gave with the
  //halving: to its visits as whole numbers (Searches::visits and newVisits, its limits of visits and of playouts), and
  //for at most seconds (1e20 or more: no limit). runWholeSearch's searchBegun and shouldStopEarly. The search's params
  //are as before at the end.
  void runSearch(Search& search, const Searches& searches, double seconds,
                 const std::function<void()>* searchBegun, std::function<bool()>* shouldStopEarly);

  //The settings that Searches gives a search, back to their defaults: the score centre (Search::fixedScoreCenter, NAN)
  //and the checks' diversity term (Search::diversityMoverIntoRoot, C_EMPTY, and Search::diversityRewardBoard,
  //nullptr). Each caller of Searches calls it at its end, also when a search stops early.
  void resetSearchSettings(Search& search);
  //Calls resetSearchSettings at the end of its scope, also when a search stops early or throws.
  struct SettingsReset {
    Search& search;
    ~SettingsReset() { resetSearchSettings(search); }
  };

  //The search of the root's views (above), of the position's cover views: writes the analysis engine's response in
  //ret and the chosen move in choice, or returns false when a search was stopped or had no result. Each search takes
  //its share of the search's limits and of the clock tc times searchFactor (genMoveSynchronous's searchFactor), within
  //the clock's limit for the root's move, so the searches together take the limits and the clock's time of one search.
  //The first search calls onSearchBegun, and a later one stops at once when stopped() is true (an empty stopped:
  //never). The bot's position is the last search's at the end. KataGame fork (abscls-il4e.12): with the halving
  //(Settings::halving), the searches run in this thread on the bot's search and the module's kept trees, each with its
  //visits as whole numbers of the budget, the visits of one search of the bot's limits times searchFactor, and each
  //search stops at once when stopped() is true. Under a time limit (the clock's or the params' maxTime) the whole
  //search has one time, of which the passes take their share and each round its share of the time left
  //(Searches::seconds). When the time ends in a round, the move is the best by the values so far.
  bool search(
    AsyncBot* bot, const Board& rootBoard, const BoardHistory& rootHist, Player rootPla,
    const std::vector<std::string>& views, const TimeControls& tc, double searchFactor,
    const Settings& settings, const Report& report,
    const std::function<void()>& onSearchBegun, const std::function<bool()>& stopped,
    nlohmann::json& ret, Choice& choice
  );
}

#endif  // PROGRAM_ROOTVIEWS_H_
