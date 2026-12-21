#ifndef PROGRAM_PLAY_H_
#define PROGRAM_PLAY_H_

#include "../core/config_parser.h"
#include "../core/global.h"
#include "../core/multithread.h"
#include "../core/rand.h"
#include "../core/threadsafecounter.h"
#include "../core/threadsafequeue.h"
#include "../dataio/trainingwrite.h"
#include "../dataio/sgf.h"
#include "../external/nlohmann_json/json.hpp"
#include "../game/board.h"
#include "../game/boardhistory.h"
#include "../search/search.h"
#include "../search/searchparams.h"
#include "../program/playsettings.h"

struct InitialPosition {
  Board board;
  BoardHistory hist;
  Player pla;
  bool isPlainFork;
  bool isSekiFork;
  bool isHintFork;
  double trainingWeight;

  InitialPosition();
  InitialPosition(const Board& board, const BoardHistory& hist, Player pla, bool isPlainFork, bool isSekiFork, bool isHintFork, double trainingWeight);
  ~InitialPosition();
};

//Holds various initial positions that we may start from rather than a whole new game
struct ForkData {
  std::mutex mutex;
  std::vector<const InitialPosition*> forks;
  std::vector<const InitialPosition*> sekiForks;
  ~ForkData();

  void add(const InitialPosition* pos);
  const InitialPosition* get(Rand& rand);

  void addSeki(const InitialPosition* pos, Rand& rand);
  const InitialPosition* getSeki(Rand& rand);
};

struct ExtraBlackAndKomi {
  int extraBlack = 0;
  float komiMean = 0.0f;  //Enclosure fork (2026-10-04): komi 0 unless given (KataGo: 7.5)
  float komiStdev = 7.5f;
  bool makeGameFair = false;
  bool makeGameFairForEmptyBoard = false;
  bool allowInteger = true;
  bool interpZero = false;
};

struct OtherGameProperties {
  bool isSgfPos = false;
  bool isHintPos = false;
  bool allowPolicyInit = true;
  //Start position that asked to start exactly as given, with no random policy moves or cleanup-training start.
  bool isExactStart = false;
  bool isFork = false;
  bool isHintFork = false;

  int hintTurn = -1;
  Hash128 hintPosHash;
  Loc hintLoc = Board::NULL_LOC;
  //KataGame fork (abscls-ump8): the view in which hintLoc names its action, "" for the rules' view
  //(Sgf::PositionSample::hintView). The hint's turn searches its root in this view alone.
  std::string hintView;

  double trainingWeight = 1.0;

  //Note: these two behave slightly differently than the ones in searchParams - as properties for the whole
  //game, they make the playouts *actually* vary instead of only making the neural net think they do.
  double playoutDoublingAdvantage = 0.0;
  Player playoutDoublingAdvantagePla = C_EMPTY;
};

//KataGame fork (abscls-shfz.10): how GameInitializer draws the komi of the games on a board: the config's general keys,
//or those of the board's own size, such as komiMeans6, komiMeanRelProbs6 and komiStdev6 on a 6 x 6 board (GAMES.md).
struct KomiDraws {
  std::vector<float> means;  //A new game draws one, with the shares below. Empty with fair, and without a mean.
  std::vector<double> meanRelProbs;
  bool fair = false;  //komiAuto: the network's fair komi of the empty board, in place of a mean.
  float stdev = 0.0f;
  double bigStdevProb = 0.0;
  float bigStdev = 10.0f;
  double biggerStdevProb = 0.0;
  float biggerStdev = 30.0f;
  double allowIntegerProb = 1.0;
  double forkCompensateProb = 0.0;
  double startPosCompensateProb = 0.0;  //sgfCompensateKomiProb, or else forkCompensateProb.

  bool hasMean() const { return fair || means.size() > 0; }
};

//Object choosing random initial rules and board sizes for games. Threadsafe.
class GameInitializer {
 public:
  GameInitializer(ConfigParser& cfg, Logger& logger);
  GameInitializer(ConfigParser& cfg, Logger& logger, const std::string& randSeed);
  ~GameInitializer();

  GameInitializer(const GameInitializer&) = delete;
  GameInitializer& operator=(const GameInitializer&) = delete;

  //Initialize everything for a new game with random rules, unless initialPosition is provided, in which case it uses
  //those rules (possibly with noise to the komi given in that position)
  //Also, mutates params to randomize appropriate things like utilities, but does NOT fill in all the settings.
  //User should make sure the initial params provided makes sense as a mean or baseline.
  //Does NOT place handicap stones, users of this function need to place them manually
  void createGame(
    Board& board, Player& pla, BoardHistory& hist,
    ExtraBlackAndKomi& extraBlackAndKomi,
    SearchParams& params,
    const InitialPosition* initialPosition,
    const PlaySettings& playSettings,
    OtherGameProperties& otherGameProps,
    const Sgf::PositionSample* startPosSample,
    const BoardHistoryModes& gameHistoryModes
  );

  //A version that doesn't randomize params
  void createGame(
    Board& board, Player& pla, BoardHistory& hist,
    ExtraBlackAndKomi& extraBlackAndKomi,
    const InitialPosition* initialPosition,
    const PlaySettings& playSettings,
    OtherGameProperties& otherGameProps,
    const Sgf::PositionSample* startPosSample,
    const BoardHistoryModes& gameHistoryModes
  );

  Rules randomizeScoringAndTaxRules(Rules rules, Rand& randToUse) const;

  //Only sample the space of possible rules
  Rules createRules();
  bool isAllowedBSize(int xSize, int ySize) const;

  //Returns true if this run could choose these rules for a game, ignoring komi. Otherwise sets errorMessage.
  bool isAllowedRules(const Rules& rules, std::string& errorMessage) const;

  //Determine the rules and starting encore phase for a game from startPos, where defaultRules are the rules
  //the game would otherwise use. Same as Sgf::PositionSample::tryGetRulesAndEncorePhase, except that it also
  //returns false if startPos specifies rules that isAllowedRules rejects.
  bool tryGetStartPosRules(
    const Sgf::PositionSample& startPos, const Rules& defaultRules,
    Rules& rulesOut, int& encorePhaseOut, std::string& errorMessage
  ) const;

  std::vector<std::pair<int,int>> getAllowedBSizes() const;
  int getMinBoardXSize() const;
  int getMinBoardYSize() const;
  int getMaxBoardXSize() const;
  int getMaxBoardYSize() const;

 private:
  void initShared(ConfigParser& cfg, Logger& logger);
  void createGameSharedUnsynchronized(
    Board& board, Player& pla, BoardHistory& hist,
    ExtraBlackAndKomi& extraBlackAndKomi,
    const InitialPosition* initialPosition,
    const PlaySettings& playSettings,
    OtherGameProperties& otherGameProps,
    const Sgf::PositionSample* startPosSample,
    const BoardHistoryModes& gameHistoryModes
  );
  Rules createRulesUnsynchronized();
  void initKomiDraws(ConfigParser& cfg);
  void checkHasKomi(int xSize, int ySize, const std::string& what) const;
  const KomiDraws& komiDrawsOf(int xSize, int ySize) const;
  float drawKomiMean(const KomiDraws& draws);

  std::mutex createGameMutex;
  Rand rand;
  Logger* startPosRulesLogger;

  std::vector<std::string> allowedKoRuleStrs;
  std::vector<std::string> allowedScoringRuleStrs;
  std::vector<std::string> allowedTaxRuleStrs;
  std::vector<bool> allowedMultiStoneSuicideLegals;
  std::vector<bool> allowedButtons;

  std::vector<int> allowedKoRules;
  std::vector<int> allowedScoringRules;
  std::vector<int> allowedTaxRules;

  std::vector<std::pair<int,int>> allowedBSizes;
  std::vector<double> allowedBSizeRelProbs;

  //KataGame fork (abscls-shfz.10): the komi's draws, of each size of square board and of every other board.
  KomiDraws generalKomiDraws;
  std::map<int,KomiDraws> komiDrawsOfSize;
  double handicapProb;
  double handicapCompensateKomiProb;
  double handicapKomiInterpZeroProb;
  double sgfKomiInterpZeroProb;

  int numExtraBlackFixed;
  double noResultStdev;
  double drawRandRadius;

  std::vector<Sgf::PositionSample> startPoses;
  std::vector<double> startPosCumProbs;
  double startPosesProb;

  std::vector<Sgf::PositionSample> hintPoses;
  std::vector<double> hintPosCumProbs;
  double hintPosesProb;

  int minBoardXSize;
  int minBoardYSize;
  int maxBoardXSize;
  int maxBoardYSize;
};


//Object for generating and servering evenly distributed pairings between different bots. Threadsafe.
class MatchPairer {
 public:
  //Holds pointers to the various nnEvals, but does NOT take ownership for freeing them.
  MatchPairer(
    ConfigParser& cfg,
    int numBots,
    const std::vector<std::string>& botNames,
    const std::vector<NNEvaluator*>& nnEvals,
    const std::vector<SearchParams>& baseParamss,
    const std::vector<std::pair<int,int>>& matchupsPerRound,
    int64_t numGamesTotal
  );

  ~MatchPairer();

  struct BotSpec {
    int botIdx;
    std::string botName;
    NNEvaluator* nnEval;
    SearchParams baseParams;
    //KataGame fork (2026-10-29): whether the rows of this bot's player train (FinishedGameData::diversityTrains).
    //AZdb's self-play sets it from AZdb::trains (program/azdbleague.h), which decides whose rows train (the chooser's,
    //member 0's with diversityMember0TrainsAlways, and both players' in an exact start). True by default.
    bool trains = true;
  };

  MatchPairer(const MatchPairer&) = delete;
  MatchPairer& operator=(const MatchPairer&) = delete;

  //Get the total number of games that the matchpairer will generate
  int64_t getNumGamesTotalToGenerate() const;

  //Get next matchup and log stuff
  bool getMatchup(
    BotSpec& botSpecB, BotSpec& botSpecW, Logger& logger
  );

 private:
  const int numBots;
  const std::vector<std::string> botNames;
  const std::vector<NNEvaluator*> nnEvals;
  const std::vector<SearchParams> baseParamss;
  const std::vector<std::pair<int,int>> matchupsPerRound;

  std::vector<std::pair<int,int>> nextMatchups;
  Rand rand;

  int64_t numGamesStartedSoFar;
  const int64_t numGamesTotal;
  int64_t logGamesEvery;

  std::mutex getMatchupMutex;

  std::pair<int,int> getMatchupPairUnsynchronized();
};


//Functions to run a single game or other things
namespace Play {

  //In the case where checkForNewNNEval is provided, will MODIFY the provided botSpecs with any new nneval!
  FinishedGameData* runGame(
    const Board& startBoard, Player pla, const BoardHistory& startHist, ExtraBlackAndKomi extraBlackAndKomi,
    MatchPairer::BotSpec& botSpecB, MatchPairer::BotSpec& botSpecW,
    const std::string& searchRandSeed,
    bool doEndGameIfAllPassAlive, bool clearBotBeforeSearch,
    Logger& logger, bool logSearchInfo, bool logMoves,
    int maxMovesPerGame, const std::function<bool()>& shouldStop,
    const WaitableFlag* shouldPause,
    const PlaySettings& playSettings, const OtherGameProperties& otherGameProps,
    Rand& gameRand,
    const std::function<NNEvaluator*()>& checkForNewNNEval,
    const std::function<void(const Board&, const BoardHistory&, Player, Loc, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const Search*)>& onEachMove
  );

  //In the case where checkForNewNNEval is provided, will MODIFY the provided botSpecs with any new nneval!
  FinishedGameData* runGame(
    const Board& startBoard, Player pla, const BoardHistory& startHist, ExtraBlackAndKomi extraBlackAndKomi,
    MatchPairer::BotSpec& botSpecB, MatchPairer::BotSpec& botSpecW,
    Search* botB, Search* botW,
    bool doEndGameIfAllPassAlive, bool clearBotBeforeSearch,
    Logger& logger, bool logSearchInfo, bool logMoves,
    int maxMovesPerGame, const std::function<bool()>& shouldStop,
    const WaitableFlag* shouldPause,
    const PlaySettings& playSettings, const OtherGameProperties& otherGameProps,
    Rand& gameRand,
    const std::function<NNEvaluator*()>& checkForNewNNEval,
    const std::function<void(const Board&, const BoardHistory&, Player, Loc, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const Search*)>& onEachMove
  );

  void maybeForkGame(
    const FinishedGameData* finishedGameData,
    ForkData* forkData,
    const PlaySettings& playSettings,
    Rand& gameRand,
    Search* bot
  );

  void maybeSekiForkGame(
    const FinishedGameData* finishedGameData,
    ForkData* forkData,
    const PlaySettings& playSettings,
    const GameInitializer* gameInit,
    Rand& gameRand
  );

  void maybeHintForkGame(
    const FinishedGameData* finishedGameData,
    ForkData* forkData,
    const OtherGameProperties& otherGameProps
  );

  void extractPolicyTarget(
    std::vector<PolicyTargetMove>& buf,
    const Search* toMoveBot,
    const SearchNode* node,
    std::vector<Loc>& locsBuf,
    std::vector<double>& playSelectionValuesBuf
  );

  //KataGame fork (abscls-lne9): self-play's search of the root's views (PlaySettings::rootViews) of one position, for
  //its tests (tests/enclosure/testselfplayviews.cpp).
  struct RootViewsPass {
    std::string view;  //the view of the pass's root, "" the rules'
    int64_t visits;    //the root's visits at the pass's end
    double value;      //the pass's value for the player to move: the utility of the child of its most visited move
    //KataGame fork (abscls-e0gz): the player of the pass's diversity term (Search::diversityPla) and its root's reward
    //(SearchNode::diversityReward), which only a check of the root's views has
    Player diversityPla;
    double rootReward;
  };
  struct RootViewsSearch {
    std::vector<RootViewsPass> passes;  //each search of a root in a view of the cover, in the cover's order
    std::string view;  //the view of the search that gave the move
    Loc loc;           //the move, in that view
    int64_t visits;    //the visits of that search (its policy target's unreducedNumVisits)
    bool treeKept;     //whether the bot holds that search's tree
    //KataGame fork (abscls-il4e.12): the response of the module's searches (RootViews::Searches: a cheap search's, or
    //the halving's choice of a full search's view), else null
    nlohmann::json response;
  };
  enum class RootViewsLimits { FULL, CHEAP, SIDE_POSITION };
  //bot searches board (in the rules' view, after hist, pla to move), whose cover must have a view other than the rules'
  //view, as self-play's game searches it: with the limits of a full search (FULL; with clearBotBeforeSearch, and
  //without reduced visits, asymmetric playouts or a hint), of a cheap search (CHEAP), or with the bot's own limits, as
  //a side position (SIDE_POSITION).
  RootViewsSearch searchRootViewsForTests(
    Search* bot, const Board& board, const BoardHistory& hist, Player pla, const PlaySettings& playSettings,
    RootViewsLimits limits
  );

}


//Class for running a game and enqueueing the result as training data.
//Wraps together most of the neural-net-independent parameters to spawn and run a full game.
class GameRunner {
  bool logSearchInfo;
  bool logMoves;
  int maxMovesPerGame;
  bool clearBotBeforeSearch;
  PlaySettings playSettings;
  GameInitializer* gameInit;

public:
  GameRunner(ConfigParser& cfg, const PlaySettings& playSettings, Logger& logger);
  GameRunner(ConfigParser& cfg, const std::string& gameInitRandSeed, const PlaySettings& fModes, Logger& logger);
  ~GameRunner();

  //Will return NULL if stopped before the game completes. The caller is responsible for freeing the data
  //if it isn't NULL.
  //afterInitialization can be used to run any post-initialization configuration on the search
  FinishedGameData* runGame(
    const std::string& seed,
    const MatchPairer::BotSpec& botSpecB,
    const MatchPairer::BotSpec& botSpecW,
    ForkData* forkData,
    const Sgf::PositionSample* startPosSample,
    Logger& logger,
    const std::function<bool()>& shouldStop,
    const WaitableFlag* shouldPause,
    const std::function<NNEvaluator*()>& checkForNewNNEval,
    const std::function<void(const MatchPairer::BotSpec&, Search*)>& afterInitialization,
    const std::function<void(const Board&, const BoardHistory&, Player, Loc, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const Search*)>& onEachMove
  );

  const GameInitializer* getGameInitializer() const;

};


#endif  // PROGRAM_PLAY_H_
