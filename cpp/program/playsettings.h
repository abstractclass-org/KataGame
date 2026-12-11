#ifndef PROGRAM_PLAYSETTINGS_H_
#define PROGRAM_PLAYSETTINGS_H_

#include "../core/config_parser.h"
#include "../search/searchprint.h"

struct PlaySettings {
  //Play a bunch of mostly policy-distributed moves at the start to initialize a game.
  bool initGamesWithPolicy;
  double policyInitAreaProp; //Avg number of moves is this * board area
  double startPosesPolicyInitAreaProp; //Avg number of moves when using a starting position from sgf
  double compensateAfterPolicyInitProb; //Chance to adjust komi to cancel the effect of imbalanced init
  double policyInitGammaShape; //Controls the shape of policy init
  //Occasionally try some alternative moves and search the responses to them.
  double sidePositionProb;

  //Temperature to use for placing handicap stones and for initializing the board position
  double policyInitAreaTemperature;
  double handicapTemperature;

  //Use this many visits in a short search to estimate the score, for adjusting komi
  int compensateKomiVisits;
  //When NOT compensating komi, set the fair komi for white playing first rather than black playing first.
  double flipKomiProbWhenNoCompensate;

  //Use this many visits in a short search to estimate the score, for computing lead
  int estimateLeadVisits;
  //On each train position, estimate the lead in points with this probability
  double estimateLeadProb;

  //Occasionally fork an entire new game to try out an experimental move in the opening
  double earlyForkGameProb; //Expected number of early forked games per game
  double earlyForkGameExpectedMoveProp; //Fork on average within the first board area * this prop moves
  double forkGameProb; //Expected number of forked games per game
  int forkGameMinChoices; //Fork between the favorite of this many random legal moves, at minimum
  int earlyForkGameMaxChoices; //Fork between the favorite of this many random legal moves, at maximum
  int forkGameMaxChoices; //Fork between the favorite of this many random legal moves, at maximum

  //Hack to make learning of seki easier - fork positions with different rules when we have sekis
  double sekiForkHackProb;
  //Hack to improve learning of very weird komi and very lopsided positions
  bool fancyKomiVarying;

  //With this probability, use only this many visits for a move, and record it with only this weight
  double cheapSearchProb;
  int cheapSearchVisits;
  float cheapSearchTargetWeight;
  //KataGame fork: one draw of the cheap search for each move, not for each action. An action that continues the move
  //of the action before it (GameInterface::continuesMove: Blueprints' drop after its pick) takes that action's
  //search limits (cheap or full, the visits, the weight, the root noise). A hint's search and a forced full search
  //keep their own. Reanalysis (useReanalyze) still redoes each action alone.
  bool cheapSearchPerMove;
  //KataGame fork (abscls-7fdd): one draw of the cheap search for each turn. An action in the turn of the action before
  //it takes that action's search limits, as with cheapSearchPerMove: Enclosure's second edge takes its first edge's.
  //An action is in the turn of the action before it when the same player moves again: in a game whose turns go from
  //one player to the other (Enclosure, Blueprints), no player has two turns in a row. It includes the actions that
  //continue a move (Blueprints' drop is in its pick's turn), so it needs no game code (GameInterface::continuesMove).
  bool cheapSearchPerTurn;

  //Attenuate the number of visits used in positions where one player or the other is extremely winning
  bool reduceVisits;
  double reduceVisitsThreshold; //When mcts value is more extreme than this
  int reduceVisitsThresholdLookback; //Value must be more extreme over the last this many turns
  int reducedVisitsMin; //Number of visits at the most extreme winrate
  float reducedVisitsWeight; //Amount of weight to put on the training sample at minimum visits winrate.

  //Probabilistically favor samples that had high policy surprise (kl divergence).
  double policySurpriseDataWeight;
  //Probabilistically favor samples that had high winLossValue surprise (kl divergence).
  double valueSurpriseDataWeight;
  //If true, value surprise (both for valueSurpriseDataWeight and for reanalyze selection) is the KL divergence
  //of this turn's own search value result from the raw neural net value prediction, instead of the KL divergence
  //of the smoothed forward-looking game result from that prediction. The search value surprise depends only on
  //information available at the time of the search, so it does not condition data weighting/selection on the
  //game's realized outcome, at the cost of not noticing surprises that only the actual continuation of the game
  //would reveal. Its typical magnitude is also smaller, so valueSurpriseDataWeight and
  //reanalyzeValueSurpriseWeight may need retuning when enabling this.
  bool useSearchValueSurprise;
  //Scale frequency weights for writing data by this
  double scaleDataWeight;

  //After the game ends, select some cheap-search positions and redo them with a full search to record
  //as training data, favoring positions whose cheap search was surprising. Replaces the behavior where
  //sufficiently policy-surprising cheap searches would be recorded (at reduced weight) based on the cheap
  //search itself - note that this replaced behavior is disabled for cheap searches whenever useReanalyze is
  //true, even if reanalyzeProp is 0. It remains active for reduced-weight rows that are not cheap searches,
  //i.e. rows whose visits were reduced due to extreme winrates, including reanalyzed rows reduced that way.
  bool useReanalyze;
  //Number of positions reanalyzed is binomial with this probability on the number of cheap-search positions.
  double reanalyzeProp;
  //Positions are drawn without replacement with probability proportional to
  //(reanalyzePolicySurpriseWeight * policySurprise + reanalyzeValueSurpriseWeight * valueSurprise) ** reanalyzeSurpriseExponent
  //where policySurprise and valueSurprise are those of the original cheap search.
  double reanalyzePolicySurpriseWeight;
  double reanalyzeValueSurpriseWeight;
  double reanalyzeSurpriseExponent;
  //If true, reanalyzed positions are recorded exactly like normal full-search positions. If false, they omit the
  //targets derived from the final board and the actual game continuation (ownership, final score, future board
  //positions), but still record policy, lead, and value targets (which as usual blend the searched values of this
  //and later turns with the game outcome).
  bool reanalyzeUseOutcomeTargets;

  //Record positions from within the search tree that had at least this many visits, recording only with this weight.
  bool recordTreePositions;
  int recordTreeThreshold;
  float recordTreeTargetWeight;

  //KataGame fork (abscls-il4e.11): self-play's search of the root's views (program/rootviews.h), for a game with views
  //of its own (GameInterface::viewCover: Blueprints'). Each searched position, the game's and a side position's,
  //computes its cover. A cover of the rules' view alone gives the usual search. A cover of one other view gives the
  //search in that view, with the action's limits. With more views, a full search gives each view a search of the root
  //with the whole of the action's limits (a pass), and the move comes from the pass whose most visited move has the
  //best value of its child for the player to move (the passes share the first pass's score centre), unless
  //rootViewsCheapPasses gives the passes fewer visits (below). A cheap search
  //splits its limits as the analysis engine's rootViews does (rootViewsPassShare, rootViewsCandidates and
  //rootViewsFinalists, with the analysis engine's defaults), for every player: a check keeps the root mover's diversity
  //term (AZdb's members 1 to 4) and counts its candidate's reward (abscls-e0gz). The move then lies in the view of the
  //pass that gave it, and so do the turn's policy target and row: the game keeps the view of each move
  //(FinishedGameData::moveViews). Off by default. It does not combine with useReanalyze.
  bool rootViews;
  double rootViewsPassShare;
  int rootViewsCandidates;
  int rootViewsFinalists;
  //KataGame fork (abscls-lne9): with rootViews, a full search of the game's loop whose cover has more views gives each
  //pass the action's limits with at most the visits and playouts of a cheap search of the action (cheapSearchVisits,
  //scaled as a cheap search's in a game of asymmetric playouts). The best pass, by the rule above, gives the view. The
  //bot then searches the position in that view again from a new tree with the whole of the action's limits, and the
  //turn takes that search: its move, its policy target and its row. When a pass would search as much as the action (a
  //search stops at its visits or its playouts, the first it reaches), the rule above applies. The cheap searches, a
  //cover of one view and the side positions do not change, and AZdb's members 1 to 4 take the same rule as member 0.
  //It needs rootViews. Off by default.
  bool rootViewsCheapPasses;
  //KataGame fork (abscls-il4e.12): the analysis engine's rootViewsHalving and rootViewsChildViews (RootViews::Settings),
  //off by default. With rootViewsHalving, a cheap search takes the halving in place of the split, and with
  //rootViewsCheapPasses the halving chooses a full search's view in place of the cheap passes: the module's search of
  //the root with the visits of the cheap passes in all (the cover's views times the cheap search's visits), then the
  //search again in the view of the pass where the module's move has the most visits. A side position takes the same
  //choice with the cheap search's visits of its own limits, then its search in that view with its own limits.
  bool rootViewsHalving;
  bool rootViewsChildViews;

  //Don't stochastically integerify target weights
  bool noResolveTargetWeights;

  //Resign conditions
  bool allowResignation;
  double resignThreshold; //Require that mcts win value is less than this
  double resignConsecTurns; //Require that both players have agreed on it continuously for this many turns, counting both players' turns

  //Enable full data recording and a variety of other minor tweaks applying only for self-play training.
  bool forSelfPlay;

  //Asymmetric playouts training
  double handicapAsymmetricPlayoutProb; //Probability of asymmetric playouts on handicap games
  double normalAsymmetricPlayoutProb; //Probability of asymmetric playouts on normal games
  double maxAsymmetricRatio;
  double minAsymmetricCompensateKomiProb; //Minimum probability to make game fair if asymmetric (other probs will also override)

  //Dynamic komi for matches
  double dynamicSelfKomiBonusMin;
  double dynamicSelfKomiBonusMax;
  double dynamicSelfKomiWinLossMin;
  double dynamicSelfKomiWinLossMax;

  //Record time taken per move
  bool recordTimePerMove;

  //How much of the search tree to write to the log after each move, when logSearchInfo is on.
  PrintTreeOptions logSearchTreeOptions;

  PlaySettings();
  ~PlaySettings();

  static PlaySettings loadForMatch(ConfigParser& cfg);
  static PlaySettings loadForGatekeeper(ConfigParser& cfg);
  static PlaySettings loadForSelfplay(ConfigParser& cfg, bool isDistributed);
};

#endif // PROGRAM_PLAYSETTINGS_H_
