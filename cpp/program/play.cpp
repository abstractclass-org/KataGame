#include "../program/play.h"

#include "../core/global.h"
#include "../core/fileutils.h"
#include "../core/timer.h"
#include "../program/playutils.h"
#include "../program/rootviews.h"
#include "../program/setup.h"
#include "../search/asyncbot.h"
#include "../search/searchnode.h"
#include "../dataio/files.h"

#include "../core/test.h"

using namespace std;

//----------------------------------------------------------------------------------------------------------

InitialPosition::InitialPosition()
  :board(),hist(),pla(C_EMPTY)
{}
InitialPosition::InitialPosition(const Board& b, const BoardHistory& h, Player p, bool plainFork, bool sekiFork, bool hintFork, double tw)
  :board(b),hist(h),pla(p),isPlainFork(plainFork),isSekiFork(sekiFork),isHintFork(hintFork),trainingWeight(tw)
{}
InitialPosition::~InitialPosition()
{}


ForkData::~ForkData() {
  for(int i = 0; i<forks.size(); i++)
    delete forks[i];
  forks.clear();
  for(int i = 0; i<sekiForks.size(); i++)
    delete sekiForks[i];
  sekiForks.clear();
}

void ForkData::add(const InitialPosition* pos) {
  std::lock_guard<std::mutex> lock(mutex);
  forks.push_back(pos);
}
const InitialPosition* ForkData::get(Rand& rand) {
  std::lock_guard<std::mutex> lock(mutex);
  if(forks.size() <= 0)
    return NULL;
  testAssert(forks.size() < 0x1FFFffff);
  uint32_t r = rand.nextUInt((uint32_t)forks.size());
  size_t last = forks.size()-1;
  const InitialPosition* pos = forks[r];
  forks[r] = forks[last];
  forks.resize(forks.size()-1);
  return pos;
}

void ForkData::addSeki(const InitialPosition* pos, Rand& rand) {
  std::unique_lock<std::mutex> lock(mutex);
  if(sekiForks.size() >= 1000) {
    testAssert(sekiForks.size() < 0x1FFFffff);
    uint32_t r = rand.nextUInt((uint32_t)sekiForks.size());
    const InitialPosition* oldPos = sekiForks[r];
    sekiForks[r] = pos;
    lock.unlock();
    delete oldPos;
  }
  else {
    sekiForks.push_back(pos);
  }
}
const InitialPosition* ForkData::getSeki(Rand& rand) {
  std::lock_guard<std::mutex> lock(mutex);
  if(sekiForks.size() <= 0)
    return NULL;
  testAssert(sekiForks.size() < 0x1FFFffff);
  uint32_t r = rand.nextUInt((uint32_t)sekiForks.size());
  size_t last = sekiForks.size()-1;
  const InitialPosition* pos = sekiForks[r];
  sekiForks[r] = sekiForks[last];
  sekiForks.resize(sekiForks.size()-1);
  return pos;
}

//------------------------------------------------------------------------------------------------

GameInitializer::GameInitializer(ConfigParser& cfg, Logger& logger)
  :createGameMutex(),rand(),startPosRulesLogger(&logger)
{
  initShared(cfg,logger);
}

GameInitializer::GameInitializer(ConfigParser& cfg, Logger& logger, const string& randSeed)
  :createGameMutex(),rand(randSeed),startPosRulesLogger(&logger)
{
  initShared(cfg,logger);
}

void GameInitializer::initShared(ConfigParser& cfg, Logger& logger) {

  allowedKoRuleStrs = cfg.getStrings("koRules", Rules::koRuleStrings());
  allowedScoringRuleStrs = cfg.getStrings("scoringRules", Rules::scoringRuleStrings());
  allowedTaxRuleStrs = cfg.getStrings("taxRules", Rules::taxRuleStrings());
  allowedMultiStoneSuicideLegals = cfg.getBools("multiStoneSuicideLegals");
  allowedButtons = cfg.getBools("hasButtons");

  for(size_t i = 0; i < allowedKoRuleStrs.size(); i++)
    allowedKoRules.push_back(Rules::parseKoRule(allowedKoRuleStrs[i]));
  for(size_t i = 0; i < allowedScoringRuleStrs.size(); i++)
    allowedScoringRules.push_back(Rules::parseScoringRule(allowedScoringRuleStrs[i]));
  for(size_t i = 0; i < allowedTaxRuleStrs.size(); i++)
    allowedTaxRules.push_back(Rules::parseTaxRule(allowedTaxRuleStrs[i]));

  if(allowedKoRules.size() <= 0)
    throw IOError("koRules must have at least one value in " + cfg.getFileName());
  if(allowedScoringRules.size() <= 0)
    throw IOError("scoringRules must have at least one value in " + cfg.getFileName());
  if(allowedTaxRules.size() <= 0)
    throw IOError("taxRules must have at least one value in " + cfg.getFileName());
  if(allowedMultiStoneSuicideLegals.size() <= 0)
    throw IOError("multiStoneSuicideLegals must have at least one value in " + cfg.getFileName());
  if(allowedButtons.size() <= 0)
    throw IOError("hasButtons must have at least one value in " + cfg.getFileName());

  {
    bool hasAreaScoring = false;
    for(int i = 0; i<allowedScoringRules.size(); i++)
      if(allowedScoringRules[i] == Rules::SCORING_AREA)
        hasAreaScoring = true;
    bool hasTrueButton = false;
    for(int i = 0; i<allowedButtons.size(); i++)
      if(allowedButtons[i])
        hasTrueButton = true;
    if(!hasAreaScoring && hasTrueButton)
      throw IOError("If scoringRules does not include AREA, hasButtons must be false in " + cfg.getFileName());
  }

  if(cfg.contains("bSizes") == cfg.contains("bSizesXY"))
    throw IOError("Must specify exactly one of bSizes or bSizesXY");

  if(cfg.contains("bSizes")) {
    std::vector<int> allowedBEdges = cfg.getInts("bSizes", 2, Board::MAX_LEN);
    std::vector<double> allowedBEdgeRelProbs = cfg.getDoubles("bSizeRelProbs",0.0,1e100);
    double relProbSum = 0.0;
    for(const double p : allowedBEdgeRelProbs)
      relProbSum += p;
    if(relProbSum <= 1e-100)
      throw IOError("bSizeRelProbs must sum to a positive value");
    double allowRectangleProb = cfg.contains("allowRectangleProb") ? cfg.getDouble("allowRectangleProb",0.0,1.0) : 0.0;

    if(allowedBEdges.size() <= 0)
      throw IOError("bSizes must have at least one value in " + cfg.getFileName());
    if(allowedBEdges.size() != allowedBEdgeRelProbs.size())
      throw IOError("bSizes and bSizeRelProbs must have same number of values in " + cfg.getFileName());

    allowedBSizes.clear();
    allowedBSizeRelProbs.clear();
    for(int i = 0; i<(int)allowedBEdges.size(); i++) {
      for(int j = 0; j<(int)allowedBEdges.size(); j++) {
        int x = allowedBEdges[i];
        int y = allowedBEdges[j];
        if(x == y) {
          allowedBSizes.emplace_back(x,y);
          allowedBSizeRelProbs.push_back(
            (1.0 - allowRectangleProb) * allowedBEdgeRelProbs[i] / relProbSum +
            allowRectangleProb * allowedBEdgeRelProbs[i] * allowedBEdgeRelProbs[j] / relProbSum / relProbSum
          );
        }
        else {
          if(allowRectangleProb > 0.0) {
            allowedBSizes.emplace_back(x,y);
            allowedBSizeRelProbs.push_back(
              allowRectangleProb * allowedBEdgeRelProbs[i] * allowedBEdgeRelProbs[j] / relProbSum / relProbSum
            );
          }
        }
      }
    }
  }
  else if(cfg.contains("bSizesXY")) {
    if(cfg.contains("allowRectangleProb"))
      throw IOError("Cannot specify allowRectangleProb when specifying bSizesXY, please adjust the relative frequency of rectangles yourself");
    allowedBSizes = cfg.getNonNegativeIntDashedPairs("bSizesXY", 2, Board::MAX_LEN);
    allowedBSizeRelProbs = cfg.getDoubles("bSizeRelProbs",0.0,1e100);

    double relProbSum = 0.0;
    for(const double p : allowedBSizeRelProbs)
      relProbSum += p;
    if(relProbSum <= 1e-100)
      throw IOError("bSizeRelProbs must sum to a positive value");
  }

  handicapProb = cfg.contains("handicapProb") ? cfg.getDouble("handicapProb",0.0,1.0) : 0.0;
  handicapCompensateKomiProb = cfg.contains("handicapCompensateKomiProb") ? cfg.getDouble("handicapCompensateKomiProb",0.0,1.0) : 0.0;
  handicapKomiInterpZeroProb = cfg.contains("handicapKomiInterpZeroProb") ? cfg.getDouble("handicapKomiInterpZeroProb",0.0,1.0) : 0.0;
  sgfKomiInterpZeroProb = cfg.contains("sgfKomiInterpZeroProb") ? cfg.getDouble("sgfKomiInterpZeroProb",0.0,1.0) : 0.0;
  initKomiDraws(cfg);

  auto generateCumProbs = [](const vector<Sgf::PositionSample>& poses, double lambda, double& effectiveSampleSize) {
    int64_t minInitialTurnNumber = 0;
    for(size_t i = 0; i<poses.size(); i++)
      minInitialTurnNumber = std::min(minInitialTurnNumber, poses[i].initialTurnNumber);

    vector<double> cumProbs;
    cumProbs.resize(poses.size());
    // Fill with uncumulative probs
    for(size_t i = 0; i<poses.size(); i++) {
      int64_t startTurn = poses[i].getCurrentTurnNumber() - minInitialTurnNumber;
      cumProbs[i] = exp(-startTurn * lambda) * poses[i].weight;
    }
    for(size_t i = 0; i<poses.size(); i++) {
      if(!(cumProbs[i] > -1e200 && cumProbs[i] < 1e200)) {
        throw StringError("startPos found bad unnormalized probability: " + Global::doubleToString(cumProbs[i]));
      }
    }

    // Compute ESS
    double sum = 0.0;
    double sumSq = 0.0;
    for(size_t i = 0; i<poses.size(); i++) {
      sum += cumProbs[i];
      sumSq += cumProbs[i]*cumProbs[i];
    }
    effectiveSampleSize = sum * sum / (sumSq + 1e-200);

    // Make cumulative
    for(size_t i = 1; i<poses.size(); i++)
      cumProbs[i] += cumProbs[i-1];

    return cumProbs;
  };

  startPosesProb = 0.0;
  if(cfg.contains("startPosesFromSgfDir")) {
    startPoses.clear();
    startPosCumProbs.clear();
    startPosesProb = cfg.getDouble("startPosesProb",0.0,1.0);
    if(startPosesProb > 0)
      Setup::checkReadsGoPositions("startPosesFromSgfDir");

    vector<string> dirs = Global::split(cfg.getString("startPosesFromSgfDir"),',');
    vector<string> excludes = Global::split(cfg.contains("startPosesSgfExcludes") ? cfg.getString("startPosesSgfExcludes") : "",',');
    double startPosesLoadProb = cfg.getDouble("startPosesLoadProb",0.0,1.0);
    double startPosesTurnWeightLambda = cfg.getDouble("startPosesTurnWeightLambda",-10,10);

    vector<string> files;
    FileHelpers::collectSgfsFromDirs(dirs,files);
    std::set<Hash128> excludeHashes = Sgf::readExcludes(excludes);
    logger.write("Found " + Global::uint64ToString(files.size()) + " sgf files");
    logger.write("Loaded " + Global::uint64ToString(excludeHashes.size()) + " excludes");
    std::set<Hash128> uniqueHashes;
    std::function<void(Sgf::PositionSample&, const BoardHistory&, const string&)> posHandler = [startPosesLoadProb,this](
      const Sgf::PositionSample& posSample, const BoardHistory& hist, const string& comments
    ) {
      (void)hist;
      (void)comments;
      if(rand.nextBool(startPosesLoadProb))
        startPoses.push_back(posSample);
    };
    int64_t numExcluded = 0;
    for(size_t i = 0; i<files.size(); i++) {
      std::unique_ptr<Sgf> sgf = nullptr;
      try {
        sgf = Sgf::loadFile(files[i]);
        if(contains(excludeHashes,sgf->hash))
          numExcluded += 1;
        else {
          bool hashComments = false;
          bool hashParent = false;
          bool flipIfPassOrWFirst = true;
          bool allowGameOver = false;
          sgf->iterAllUniquePositions(uniqueHashes, hashComments, hashParent, flipIfPassOrWFirst, allowGameOver, NULL, posHandler);
        }
      }
      catch(const StringError& e) {
        logger.write("Invalid SGF " + files[i] + ": " + e.what());
      }
    }
    logger.write("Kept " + Global::uint64ToString(startPoses.size()) + " start positions");
    logger.write("Excluded " + Global::int64ToString(numExcluded) + "/" + Global::uint64ToString(files.size()) + " sgf files");

    double ess = 0.0;
    startPosCumProbs = generateCumProbs(startPoses, startPosesTurnWeightLambda, ess);

    if(startPoses.size() <= 0) {
      logger.write("No start positions loaded, disabling start position logic");
      startPosesProb = 0;
    }
    else {
      logger.write("Cumulative unnormalized probability for start poses: " + Global::doubleToString(startPosCumProbs[startPoses.size()-1]));
      logger.write("Effective sample size for start poses: " + Global::doubleToString(ess));
    }
  }

  hintPosesProb = 0.0;
  if(cfg.contains("hintPosesDir")) {
    hintPoses.clear();
    hintPosCumProbs.clear();
    hintPosesProb = cfg.getDouble("hintPosesProb",0.0,1.0);

    vector<string> dirs = Global::split(cfg.getString("hintPosesDir"),',');

    vector<string> files;
    std::function<bool(const string&)> fileFilter = [](const string& fileName) {
      return
        Global::isSuffix(fileName,".hintposes.txt") ||
        Global::isSuffix(fileName,".startposes.txt") ||
        Global::isSuffix(fileName,".bookposes.txt");
    };
    for(int i = 0; i<dirs.size(); i++) {
      string dir = Global::trim(dirs[i]);
      if(dir.size() > 0)
        FileUtils::collectFiles(dir, fileFilter, files);
    }

    for(size_t i = 0; i<files.size(); i++) {
      vector<string> lines = FileUtils::readFileLines(files[i],'\n');
      for(size_t j = 0; j<lines.size(); j++) {
        string line = Global::trim(lines[j]);
        if(line.size() > 0) {
          Sgf::PositionSample posSample;
          try {
            posSample = Sgf::PositionSample::ofJsonLine(line);
          }
          catch(const StringError& err) {
            logger.write(string("ERROR parsing hintpos: ") + err.what());
            continue;
          }
          //Unlike positions sent by a server to contribute, which fall back to this run's own choice of rules,
          //locally loaded positions with bad rules or encore phase are an error in the run's setup.
          Rules rulesBuf;
          int encorePhaseBuf;
          string errorMessage;
          if(!tryGetStartPosRules(posSample, Rules(), rulesBuf, encorePhaseBuf, errorMessage))
            throw StringError("Invalid rules, encorePhase, or exactStart in " + files[i] + ": " + errorMessage + "\n" + line);
          hintPoses.push_back(posSample);
        }
      }
    }
    logger.write("Loaded " + Global::uint64ToString(hintPoses.size()) + " hint positions");

    double ess = 0.0;
    hintPosCumProbs = generateCumProbs(hintPoses, 0.0, ess);

    if(hintPoses.size() <= 0) {
      logger.write("No hint positions loaded, disabling hint position logic");
      hintPosesProb = 0;
    }
    else {
      logger.write("Cumulative unnormalized probability for hint poses: " + Global::doubleToString(hintPosCumProbs[hintPoses.size()-1]));
      logger.write("Effective sample size for hint poses: " + Global::doubleToString(ess));
    }
  }

  if(allowedBSizes.size() <= 0)
    throw IOError("bSizes or bSizesXY must have at least one value in " + cfg.getFileName());
  if(allowedBSizes.size() != allowedBSizeRelProbs.size())
    throw IOError("bSizes or bSizesXY and bSizeRelProbs must have same number of values in " + cfg.getFileName());

  minBoardXSize = allowedBSizes[0].first;
  minBoardYSize = allowedBSizes[0].second;
  maxBoardXSize = allowedBSizes[0].first;
  maxBoardYSize = allowedBSizes[0].second;
  for(const std::pair<int,int>& bSize : allowedBSizes) {
    minBoardXSize = std::min(minBoardXSize, bSize.first);
    minBoardYSize = std::min(minBoardYSize, bSize.second);
    maxBoardXSize = std::max(maxBoardXSize, bSize.first);
    maxBoardYSize = std::max(maxBoardYSize, bSize.second);
  }
  for(const Sgf::PositionSample& pos : hintPoses) {
    minBoardXSize = std::min(minBoardXSize, pos.board.x_size);
    minBoardYSize = std::min(minBoardYSize, pos.board.y_size);
    maxBoardXSize = std::max(maxBoardXSize, pos.board.x_size);
    maxBoardYSize = std::max(maxBoardYSize, pos.board.y_size);
  }

  //KataGame fork (abscls-shfz.10): the boards of the start positions have a komi, as those of bSizes (initKomiDraws).
  for(const Sgf::PositionSample& pos : startPoses)
    checkHasKomi(pos.board.x_size, pos.board.y_size, "startPosesFromSgfDir has a position of");
  for(const Sgf::PositionSample& pos : hintPoses)
    checkHasKomi(pos.board.x_size, pos.board.y_size, "hintPosesDir has a position of");

  noResultStdev = cfg.contains("noResultStdev") ? cfg.getDouble("noResultStdev",0.0,1.0) : 0.0;
  numExtraBlackFixed = cfg.contains("numExtraBlackFixed") ? cfg.getInt("numExtraBlackFixed",1,18) : 0;
  drawRandRadius = cfg.contains("drawRandRadius") ? cfg.getDouble("drawRandRadius",0.0,1.0) : 0.0;
}

GameInitializer::~GameInitializer()
{}

//KataGame fork (abscls-shfz.10): the komi's keys of a size of board. Each is a name here and the side of a square board
//after it. The means and their shares are in place of komiMean. The others are the general key of the same name, for
//their size.
static const char* const KOMI_MEANS = "komiMeans";
static const char* const KOMI_MEAN_REL_PROBS = "komiMeanRelProbs";
static const vector<string> KOMI_KEYS_OF_SIZES = {
  KOMI_MEANS, KOMI_MEAN_REL_PROBS, "komiAuto", "komiStdev", "komiBigStdevProb", "komiBigStdev", "komiBiggerStdevProb",
  "komiBiggerStdev", "komiAllowIntegerProb", "forkCompensateKomiProb"
};

//A key with "komi" in its name, in any case, and a digit is a size's key or a mistake in one, which stops the load. The
//keys for every size have no digit.
static void checkKomiKeysOfSizes(const ConfigParser& cfg, const vector<pair<int,int>>& bSizes) {
  const string digits = "0123456789";
  for(const string& key : cfg.keys()) {
    if(key == KOMI_MEANS || key == KOMI_MEAN_REL_PROBS)
      throw IOError("Key '" + key + "' must have the size of a board after it in config file " + cfg.getFileName());
    if(Global::toLower(key).find("komi") == string::npos || key.find_first_of(digits) == string::npos)
      continue;
    const size_t nameLen = key.find_last_not_of(digits) + 1;
    const string name = key.substr(0,nameLen);
    const string size = key.substr(nameLen);
    if(!contains(KOMI_KEYS_OF_SIZES,name))
      throw IOError("Key '" + key + "' is no komi key of a size of board (" + Global::concat(KOMI_KEYS_OF_SIZES,", ") +
                    ", each with the size after it) in config file " + cfg.getFileName());
    int n;
    if(!Global::tryStringToInt(size,n) || Global::intToString(n) != size || !contains(bSizes,make_pair(n,n)))
      throw IOError("Key '" + key + "': bSizes or bSizesXY has no " + size + "x" + size + " board in config file " +
                    cfg.getFileName());
  }
}

//The draws' keys but the mean's, each with suffix after it. A key that the config does not have leaves its value.
static void readKomiDraws(ConfigParser& cfg, const string& suffix, KomiDraws& draws) {
  auto readFloat = [&](const string& key, float max, float& value) {
    if(cfg.contains(key + suffix))
      value = cfg.getFloat(key + suffix,0.0f,max);
  };
  auto readProb = [&](const string& key, double& value) {
    if(cfg.contains(key + suffix))
      value = cfg.getDouble(key + suffix,0.0,1.0);
  };
  //Enclosure fork: KataGo's bounds x SCORE_SCALE
  readFloat("komiStdev", (float)(60.0 * NNPos::SCORE_SCALE), draws.stdev);
  readProb("komiBigStdevProb", draws.bigStdevProb);
  readFloat("komiBigStdev", (float)(60.0 * NNPos::SCORE_SCALE), draws.bigStdev);
  readProb("komiBiggerStdevProb", draws.biggerStdevProb);
  readFloat("komiBiggerStdev", (float)(120.0 * NNPos::SCORE_SCALE), draws.biggerStdev);
  readProb("komiAllowIntegerProb", draws.allowIntegerProb);
  readProb("forkCompensateKomiProb", draws.forkCompensateProb);
  draws.startPosCompensateProb =
    cfg.contains("sgfCompensateKomiProb") ? cfg.getDouble("sgfCompensateKomiProb",0.0,1.0) : draws.forkCompensateProb;
}

//The means of a size of board and their shares, where the config has them.
static void readKomiMeansOfSize(ConfigParser& cfg, const string& size, KomiDraws& draws) {
  const string meansKey = KOMI_MEANS + size;
  const string probsKey = KOMI_MEAN_REL_PROBS + size;
  if(!cfg.contains(meansKey)) {
    if(cfg.contains(probsKey))
      throw IOError("Key '" + probsKey + "' needs " + meansKey + " in config file " + cfg.getFileName());
    return;
  }
  draws.means = cfg.getFloats(meansKey,Rules::MIN_USER_KOMI,Rules::MAX_USER_KOMI);
  if(draws.means.size() > 1 && !cfg.contains(probsKey))
    throw IOError("Key '" + meansKey + "' has several values, so it needs " + probsKey + " in config file " +
                  cfg.getFileName());
  draws.meanRelProbs = cfg.contains(probsKey) ? cfg.getDoubles(probsKey,0.0,1e100) : vector<double>(1,1.0);
  if(draws.means.size() != draws.meanRelProbs.size())
    throw IOError(meansKey + " and " + probsKey + " must have same number of values in " + cfg.getFileName());
  double relProbSum = 0.0;
  for(const double p : draws.meanRelProbs)
    relProbSum += p;
  if(relProbSum <= 1e-100)
    throw IOError(probsKey + " must sum to a positive value");
}

//Reads the komi's keys, after the sizes of board.
void GameInitializer::initKomiDraws(ConfigParser& cfg) {
  checkKomiKeysOfSizes(cfg,allowedBSizes);

  const bool komiAuto = cfg.contains("komiAuto") && cfg.getBool("komiAuto");
  if(cfg.contains("komiMean") && komiAuto)
    throw IOError("Must specify only one of komiMean=<komi value> or komiAuto=True in config");
  generalKomiDraws = KomiDraws();
  generalKomiDraws.fair = komiAuto;
  if(cfg.contains("komiMean")) {
    generalKomiDraws.means.push_back(cfg.getFloat("komiMean",Rules::MIN_USER_KOMI,Rules::MAX_USER_KOMI));
    generalKomiDraws.meanRelProbs.push_back(1.0);
  }
  generalKomiDraws.forkCompensateProb = handicapCompensateKomiProb;
  readKomiDraws(cfg,"",generalKomiDraws);

  komiDrawsOfSize.clear();
  for(const std::pair<int,int>& bSize : allowedBSizes) {
    if(bSize.first != bSize.second)
      continue;
    const string size = Global::intToString(bSize.first);
    KomiDraws draws = generalKomiDraws;
    //A size's own means or fair komi are in place of the general ones.
    const string autoKey = "komiAuto" + size;
    if(cfg.contains(autoKey) && cfg.getBool(autoKey)) {
      if(cfg.contains(KOMI_MEANS + size))
        throw IOError("Must specify only one of " + (KOMI_MEANS + size) + "=<komi values> or " + autoKey +
                      "=True in config");
      draws.fair = true;
      draws.means.clear();
      draws.meanRelProbs.clear();
    }
    else if(cfg.contains(autoKey) || cfg.contains(KOMI_MEANS + size))
      draws.fair = false;
    readKomiMeansOfSize(cfg,size,draws);
    readKomiDraws(cfg,size,draws);
    komiDrawsOfSize[bSize.first] = draws;
  }

  for(const std::pair<int,int>& bSize : allowedBSizes)
    checkHasKomi(bSize.first,bSize.second,"bSizes or bSizesXY has");
}

//Throws when the games on this board have no komi. what is what has the board.
void GameInitializer::checkHasKomi(int xSize, int ySize, const string& what) const {
  if(komiDrawsOf(xSize,ySize).hasMean())
    return;
  const string x = Global::intToString(xSize);
  const string y = Global::intToString(ySize);
  const string own = contains(komiDrawsOfSize,xSize) && xSize == ySize ?
    ", or " + (KOMI_MEANS + x) + "=<komi values> or komiAuto" + x + "=True" : "";
  throw IOError("Must specify either komiMean=<komi value> or komiAuto=True in config" + own + ": " + what + " a " + x +
                "x" + y + " board without a komi");
}

//The draws of the games on this board: its size's, and the general ones on a board that is not square and on one that
//bSizes and bSizesXY do not have (a start position's).
const KomiDraws& GameInitializer::komiDrawsOf(int xSize, int ySize) const {
  auto iter = komiDrawsOfSize.find(xSize);
  return xSize == ySize && iter != komiDrawsOfSize.end() ? iter->second : generalKomiDraws;
}

//A single mean takes no random number, so a config without keys of sizes draws as before them. With the fair komi the
//search for it (Play::runGame) starts at 0.
float GameInitializer::drawKomiMean(const KomiDraws& draws) {
  if(draws.means.size() <= 0)
    return 0.0f;
  if(draws.means.size() == 1)
    return draws.means[0];
  return draws.means[rand.nextUInt(draws.meanRelProbs.data(),draws.meanRelProbs.size())];
}

void GameInitializer::createGame(
  Board& board, Player& pla, BoardHistory& hist,
  ExtraBlackAndKomi& extraBlackAndKomi,
  const InitialPosition* initialPosition,
  const PlaySettings& playSettings,
  OtherGameProperties& otherGameProps,
  const Sgf::PositionSample* startPosSample,
  const BoardHistoryModes& gameHistoryModes
) {
  //Multiple threads will be calling this, and we have some mutable state such as rand.
  lock_guard<std::mutex> lock(createGameMutex);
  createGameSharedUnsynchronized(board,pla,hist,extraBlackAndKomi,initialPosition,playSettings,otherGameProps,startPosSample,gameHistoryModes);
  if(noResultStdev != 0.0 || drawRandRadius != 0.0)
    throw StringError("GameInitializer::createGame called in a mode that doesn't support specifying noResultStdev or drawRandRadius");
}

void GameInitializer::createGame(
  Board& board, Player& pla, BoardHistory& hist,
  ExtraBlackAndKomi& extraBlackAndKomi,
  SearchParams& params,
  const InitialPosition* initialPosition,
  const PlaySettings& playSettings,
  OtherGameProperties& otherGameProps,
  const Sgf::PositionSample* startPosSample,
  const BoardHistoryModes& gameHistoryModes
) {
  //Multiple threads will be calling this, and we have some mutable state such as rand.
  lock_guard<std::mutex> lock(createGameMutex);
  createGameSharedUnsynchronized(board,pla,hist,extraBlackAndKomi,initialPosition,playSettings,otherGameProps,startPosSample,gameHistoryModes);

  if(noResultStdev > 1e-30) {
    double mean = params.noResultUtilityForWhite;
    params.noResultUtilityForWhite = mean + noResultStdev * rand.nextGaussianTruncated(3.0);
    while(params.noResultUtilityForWhite < -1.0 || params.noResultUtilityForWhite > 1.0)
      params.noResultUtilityForWhite = mean + noResultStdev * rand.nextGaussianTruncated(3.0);
  }
  if(drawRandRadius > 1e-30) {
    double mean = params.drawEquivalentWinsForWhite;
    if(mean < 0.0 || mean > 1.0)
      throw StringError("GameInitializer: params.drawEquivalentWinsForWhite not within [0,1]: " + Global::doubleToString(mean));
    params.drawEquivalentWinsForWhite = mean + drawRandRadius * (rand.nextDouble() * 2 - 1);
    while(params.drawEquivalentWinsForWhite < 0.0 || params.drawEquivalentWinsForWhite > 1.0)
      params.drawEquivalentWinsForWhite = mean + drawRandRadius * (rand.nextDouble() * 2 - 1);
  }
}

Rules GameInitializer::randomizeScoringAndTaxRules(Rules rules, Rand& randToUse) const {
  rules.scoringRule = allowedScoringRules[randToUse.nextUInt((uint32_t)allowedScoringRules.size())];
  rules.taxRule = allowedTaxRules[randToUse.nextUInt((uint32_t)allowedTaxRules.size())];

  if(rules.scoringRule == Rules::SCORING_AREA)
    rules.hasButton = allowedButtons[randToUse.nextUInt((uint32_t)allowedButtons.size())];
  else
    rules.hasButton = false;

  return rules;
}

bool GameInitializer::isAllowedBSize(int xSize, int ySize) const {
  if(!contains(allowedBSizes,std::make_pair(xSize,ySize)))
    return false;
  return true;
}

bool GameInitializer::isAllowedRules(const Rules& r, string& errorMessage) const {
  if(!contains(allowedKoRules,r.koRule)) {
    errorMessage = "ko rule " + Rules::writeKoRule(r.koRule) + " is not in koRules";
    return false;
  }
  if(!contains(allowedScoringRules,r.scoringRule)) {
    errorMessage = "scoring rule " + Rules::writeScoringRule(r.scoringRule) + " is not in scoringRules";
    return false;
  }
  if(!contains(allowedTaxRules,r.taxRule)) {
    errorMessage = "tax rule " + Rules::writeTaxRule(r.taxRule) + " is not in taxRules";
    return false;
  }
  if(!contains(allowedMultiStoneSuicideLegals,r.multiStoneSuicideLegal)) {
    errorMessage = string("multiStoneSuicideLegal ") + (r.multiStoneSuicideLegal ? "true" : "false") + " is not in multiStoneSuicideLegals";
    return false;
  }
  if(r.hasButton && (r.scoringRule != Rules::SCORING_AREA || !contains(allowedButtons,true))) {
    errorMessage = "hasButton true is not allowed with these rules and hasButtons";
    return false;
  }
  if(!r.hasButton && r.scoringRule == Rules::SCORING_AREA && !contains(allowedButtons,false)) {
    errorMessage = "hasButton false is not in hasButtons";
    return false;
  }
  //createRulesUnsynchronized never changes these from the defaults.
  const Rules defaults;
  if(r.whiteHandicapBonusRule != defaults.whiteHandicapBonusRule) {
    errorMessage = "white handicap bonus " + Rules::writeWhiteHandicapBonusRule(r.whiteHandicapBonusRule) + " is not supported, only " +
      Rules::writeWhiteHandicapBonusRule(defaults.whiteHandicapBonusRule);
    return false;
  }
  if(r.friendlyPassOk != defaults.friendlyPassOk) {
    errorMessage = string("friendlyPassOk ") + (r.friendlyPassOk ? "true" : "false") + " is not supported";
    return false;
  }
  return true;
}

bool GameInitializer::tryGetStartPosRules(
  const Sgf::PositionSample& startPos, const Rules& defaultRules,
  Rules& rulesOut, int& encorePhaseOut, string& errorMessage
) const {
  Rules rules;
  int encorePhase;
  if(!startPos.tryGetRulesAndEncorePhase(defaultRules, rules, encorePhase, errorMessage)) {
    rulesOut = defaultRules;
    encorePhaseOut = 0;
    return false;
  }
  if(startPos.rules.size() > 0) {
    string notAllowedMessage;
    if(!isAllowedRules(rules, notAllowedMessage)) {
      errorMessage = "rules " + startPos.rules + " not supported: " + notAllowedMessage;
      rulesOut = defaultRules;
      encorePhaseOut = 0;
      return false;
    }
  }
  rulesOut = rules;
  encorePhaseOut = encorePhase;
  return true;
}

std::vector<std::pair<int,int>> GameInitializer::getAllowedBSizes() const {
  return allowedBSizes;
}
int GameInitializer::getMinBoardXSize() const {
  return minBoardXSize;
}
int GameInitializer::getMinBoardYSize() const {
  return minBoardYSize;
}
int GameInitializer::getMaxBoardXSize() const {
  return maxBoardXSize;
}
int GameInitializer::getMaxBoardYSize() const {
  return maxBoardYSize;
}

Rules GameInitializer::createRules() {
  lock_guard<std::mutex> lock(createGameMutex);
  return createRulesUnsynchronized();
}

Rules GameInitializer::createRulesUnsynchronized() {
  Rules rules;
  rules.koRule = allowedKoRules[rand.nextUInt((uint32_t)allowedKoRules.size())];
  rules.scoringRule = allowedScoringRules[rand.nextUInt((uint32_t)allowedScoringRules.size())];
  rules.taxRule = allowedTaxRules[rand.nextUInt((uint32_t)allowedTaxRules.size())];
  rules.multiStoneSuicideLegal = allowedMultiStoneSuicideLegals[rand.nextUInt((uint32_t)allowedMultiStoneSuicideLegals.size())];

  if(rules.scoringRule == Rules::SCORING_AREA)
    rules.hasButton = allowedButtons[rand.nextUInt((uint32_t)allowedButtons.size())];
  else
    rules.hasButton = false;
  return rules;
}

void GameInitializer::createGameSharedUnsynchronized(
  Board& board, Player& pla, BoardHistory& hist,
  ExtraBlackAndKomi& extraBlackAndKomi,
  const InitialPosition* initialPosition,
  const PlaySettings& playSettings,
  OtherGameProperties& otherGameProps,
  const Sgf::PositionSample* startPosSample,
  const BoardHistoryModes& gameHistoryModes
) {
  //The game-level BoardHistoryModes, so that any adjudication during start position
  //replay below is consistent with the game that will be played. (hist.clear() preserves these.)
  hist.setModes(gameHistoryModes);

  if(initialPosition != NULL) {
    board = initialPosition->board;
    hist = initialPosition->hist;
    hist.setModes(gameHistoryModes);
    pla = initialPosition->pla;

    //No handicap when starting from an initial position.
    double thisHandicapProb = 0.0;
    //KataGame fork (abscls-shfz.10): around the komi of the game that it forks, with its size's spreads and shares.
    const KomiDraws& komiDraws = komiDrawsOf(board.x_size,board.y_size);
    extraBlackAndKomi = PlayUtils::chooseExtraBlackAndKomi(
      hist.rules.komi, komiDraws.stdev, komiDraws.allowIntegerProb,
      thisHandicapProb, numExtraBlackFixed,
      komiDraws.bigStdevProb, komiDraws.bigStdev,
      komiDraws.biggerStdevProb, komiDraws.biggerStdev,
      board, rand  //KataGame fork: the board, for its komi area (Board::komiArea)
    );
    testAssert(extraBlackAndKomi.extraBlack == 0);
    PlayUtils::setKomiWithNoise(extraBlackAndKomi, hist, rand);
    otherGameProps.isSgfPos = false;
    otherGameProps.isHintPos = false;
    otherGameProps.allowPolicyInit = false; //On fork positions, don't play extra moves at start
    otherGameProps.isExactStart = false;
    otherGameProps.isFork = true;
    otherGameProps.isHintFork = initialPosition->isHintFork;
    otherGameProps.hintLoc = Board::NULL_LOC;
    otherGameProps.hintTurn = initialPosition->isHintFork ? (int)hist.moveHistory.size() : -1;
    otherGameProps.trainingWeight = initialPosition->trainingWeight;
    extraBlackAndKomi.makeGameFair = rand.nextBool(komiDraws.forkCompensateProb);
    extraBlackAndKomi.makeGameFairForEmptyBoard = false;
    extraBlackAndKomi.interpZero = false;
    return;
  }

  double makeGameFairProb = 0.0;
  bool komiAuto = false;  //KataGame fork (abscls-shfz.10): the size's own (KomiDraws::fair)

  int bSizeIdx = rand.nextUInt(allowedBSizeRelProbs.data(),allowedBSizeRelProbs.size());
  Rules rules = createRulesUnsynchronized();

  const Sgf::PositionSample* posSample = NULL;
  if(startPosSample != NULL)
    posSample = startPosSample;

  if(posSample == NULL) {
    if(startPosesProb > 0 && rand.nextBool(startPosesProb)) {
      testAssert(startPoses.size() > 0);
      size_t r = rand.nextIndexCumulative(startPosCumProbs.data(),startPosCumProbs.size());
      assert(r < startPosCumProbs.size());
      posSample = &(startPoses[r]);
    }
    else if(hintPosesProb > 0 && rand.nextBool(hintPosesProb)) {
      testAssert(hintPoses.size() > 0);
      size_t r = rand.nextIndexCumulative(hintPosCumProbs.data(),hintPosCumProbs.size());
      assert(r < hintPosCumProbs.size());
      posSample = &(hintPoses[r]);
    }
  }

  if(posSample != NULL) {
    const Sgf::PositionSample& startPos = *posSample;
    int encorePhase = 0;
    {
      Rules startPosRules;
      string errorMessage;
      bool suc = tryGetStartPosRules(startPos, rules, startPosRules, encorePhase, errorMessage);
      rules = startPosRules;
      if(!suc)
        startPosRulesLogger->write("WARNING: Using this run's own rules for a start position: " + errorMessage);
    }
    board = startPos.board;
    pla = startPos.nextPla;
    hist.clear(board,pla,rules,encorePhase);
    hist.setInitialTurnNumber(startPos.initialTurnNumber);
    Loc hintLoc = startPos.hintLoc;
    testAssert(startPos.moves.size() < 0xFFFFFF);
    for(size_t i = 0; i<startPos.moves.size(); i++) {
      bool isLegal = hist.isLegal(board,startPos.moves[i].loc,startPos.moves[i].pla);
      //Makes a best effort to still use the position, stopping if we hit an illegal move. It's possible
      //we hit this because of rules differences making a superko move or self-capture illegal, for example.
      if(!isLegal || hist.isGameFinished) {
        //If we stop due to illegality, it doesn't make sense to still use the hintLoc
        hintLoc = Board::NULL_LOC;
        break;
      }
      hist.makeBoardMoveAssumeLegal(board,startPos.moves[i].loc,startPos.moves[i].pla,NULL);
      pla = hist.presumedNextMovePla;  //Enclosure fork: two-edge turns
    }

    //No handicap when starting from a sampled position.
    double thisHandicapProb = 0.0;
    //KataGame fork (abscls-shfz.10): the draws of the position's size. A start with its context frozen keeps its own
    //komi (below), and needs no mean.
    const KomiDraws& komiDraws = komiDrawsOf(board.x_size,board.y_size);
    if(!startPos.frozenContext)
      checkHasKomi(board.x_size,board.y_size,"a game starts from a position of");
    komiAuto = komiDraws.fair;
    extraBlackAndKomi = PlayUtils::chooseExtraBlackAndKomi(
      drawKomiMean(komiDraws), komiDraws.stdev, komiDraws.allowIntegerProb,
      thisHandicapProb, numExtraBlackFixed,
      komiDraws.bigStdevProb, komiDraws.bigStdev,
      komiDraws.biggerStdevProb, komiDraws.biggerStdev,
      board, rand  //KataGame fork: the board, for its komi area (Board::komiArea)
    );
    PlayUtils::setKomiWithNoise(extraBlackAndKomi, hist, rand);

    otherGameProps.isSgfPos = hintLoc == Board::NULL_LOC;
    otherGameProps.isHintPos = hintLoc != Board::NULL_LOC;
    otherGameProps.isExactStart = startPos.exactStart == 1;
    //On sgf positions, do allow extra moves at start, unless the position asks to start exactly as given
    otherGameProps.allowPolicyInit = hintLoc == Board::NULL_LOC && !otherGameProps.isExactStart;
    otherGameProps.isFork = false;
    otherGameProps.isHintFork = false;
    otherGameProps.hintLoc = hintLoc;
    //KataGame fork (abscls-ump8): the view of the hint's action (a hint of a file of people's positions).
    otherGameProps.hintView = hintLoc == Board::NULL_LOC ? string() : startPos.hintView;
    otherGameProps.hintTurn = (int)hist.moveHistory.size();
    otherGameProps.hintPosHash = board.pos_hash;
    otherGameProps.trainingWeight = startPos.trainingWeight;
    makeGameFairProb = komiDraws.startPosCompensateProb;
    extraBlackAndKomi.interpZero = sgfKomiInterpZeroProb > 0 ? rand.nextBool(sgfKomiInterpZeroProb) : false;
  }
  else {
    int xSize = allowedBSizes[bSizeIdx].first;
    int ySize = allowedBSizes[bSizeIdx].second;
    board = Board(xSize,ySize);
    //KataGame fork: the game's own draws at its start (GameInterface::drawStart), such as Blueprints' view
    //orientation of the game. A game that draws nothing takes no random number, so the draws below stay as they were.
    if constexpr(GameInterface::rules::HasDrawStart<GameRules>::value) {
      GameRules::Position start = board.pos;
      GameInterface::drawStart<GameRules>(start, [this]() { return rand.nextUInt64(); });
      board.setPosition(start);
    }
    pla = P_BLACK;
    hist.clear(board,pla,rules,0);

    const KomiDraws& komiDraws = komiDrawsOf(xSize,ySize);  //KataGame fork (abscls-shfz.10): the size's
    komiAuto = komiDraws.fair;
    extraBlackAndKomi = PlayUtils::chooseExtraBlackAndKomi(
      drawKomiMean(komiDraws), komiDraws.stdev, komiDraws.allowIntegerProb,
      handicapProb, numExtraBlackFixed,
      komiDraws.bigStdevProb, komiDraws.bigStdev,
      komiDraws.biggerStdevProb, komiDraws.biggerStdev,
      board, rand  //KataGame fork: the board, for its komi area (Board::komiArea)
    );
    PlayUtils::setKomiWithNoise(extraBlackAndKomi, hist, rand);

    otherGameProps.isSgfPos = false;
    otherGameProps.isHintPos = false;
    otherGameProps.allowPolicyInit = true; //Handicap and regular games do allow policy init
    otherGameProps.isExactStart = false;
    otherGameProps.isFork = false;
    otherGameProps.isHintFork = false;
    otherGameProps.hintLoc = Board::NULL_LOC;
    otherGameProps.hintTurn = -1;
    otherGameProps.trainingWeight = 1.0;
    makeGameFairProb = extraBlackAndKomi.extraBlack > 0 ? handicapCompensateKomiProb : 0.0;
    extraBlackAndKomi.interpZero = (handicapKomiInterpZeroProb > 0 && extraBlackAndKomi.extraBlack > 0) ? rand.nextBool(handicapKomiInterpZeroProb) : false;
  }

  double asymmetricProb = (extraBlackAndKomi.extraBlack > 0) ? playSettings.handicapAsymmetricPlayoutProb : playSettings.normalAsymmetricPlayoutProb;
  if(asymmetricProb > 0 && rand.nextBool(asymmetricProb)) {
    testAssert(playSettings.maxAsymmetricRatio >= 1.0);
    double maxNumDoublings = log(playSettings.maxAsymmetricRatio) / log(2.0);
    double numDoublings = rand.nextDouble(maxNumDoublings);
    if(extraBlackAndKomi.extraBlack > 0 || rand.nextBool(0.5)) {
      otherGameProps.playoutDoublingAdvantagePla = C_WHITE;
      otherGameProps.playoutDoublingAdvantage = numDoublings;
    }
    else {
      otherGameProps.playoutDoublingAdvantagePla = C_BLACK;
      otherGameProps.playoutDoublingAdvantage = numDoublings;
    }
    makeGameFairProb = std::max(makeGameFairProb,playSettings.minAsymmetricCompensateKomiProb);
  }

  if(komiAuto) {
    if(makeGameFairProb > 0.0)
      extraBlackAndKomi.makeGameFair = rand.nextBool(makeGameFairProb);
    extraBlackAndKomi.makeGameFairForEmptyBoard = !extraBlackAndKomi.makeGameFair;
  }
  else {
    if(makeGameFairProb > 0.0)
      extraBlackAndKomi.makeGameFair = rand.nextBool(makeGameFairProb);
    extraBlackAndKomi.makeGameFairForEmptyBoard = false;
  }

  //KataGame fork (2026-10-27): a start with its context frozen (RGSC's restart from a state) keeps its komi and its
  //asymmetric playouts, in place of the draws above, and no komi compensation follows.
  if(posSample != NULL && posSample->frozenContext) {
    extraBlackAndKomi = ExtraBlackAndKomi();
    extraBlackAndKomi.komiMean = posSample->komi;
    extraBlackAndKomi.komiStdev = 0.0f;
    hist.setKomi(posSample->komi);
    otherGameProps.playoutDoublingAdvantagePla = posSample->playoutDoublingAdvantagePla;
    otherGameProps.playoutDoublingAdvantage = posSample->playoutDoublingAdvantage;
  }
}

//----------------------------------------------------------------------------------------------------------

MatchPairer::MatchPairer(
  ConfigParser& cfg,
  int nBots,
  const vector<string>& bNames,
  const vector<NNEvaluator*>& nEvals,
  const vector<SearchParams>& bParamss,
  const std::vector<std::pair<int,int>>& matchups,
  int64_t numGames
)
  :numBots(nBots),
   botNames(bNames),
   nnEvals(nEvals),
   baseParamss(bParamss),
   matchupsPerRound(matchups),
   nextMatchups(),
   rand(),
   numGamesStartedSoFar(0),
   numGamesTotal(numGames),
   logGamesEvery(),
   getMatchupMutex()
{
  testAssert(botNames.size() == numBots);
  testAssert(nnEvals.size() == numBots);
  testAssert(baseParamss.size() == numBots);

  if(matchupsPerRound.size() <= 0)
    throw StringError("MatchPairer: no matchups specified");
  if(matchupsPerRound.size() > 0xFFFFFF)
    throw StringError("MatchPairer: too many matchups");

  logGamesEvery = cfg.getInt64("logGamesEvery",1,1000000);
}

MatchPairer::~MatchPairer()
{}

int64_t MatchPairer::getNumGamesTotalToGenerate() const {
  return numGamesTotal;
}

bool MatchPairer::getMatchup(
  BotSpec& botSpecB, BotSpec& botSpecW, Logger& logger
)
{
  std::lock_guard<std::mutex> lock(getMatchupMutex);

  if(numGamesStartedSoFar >= numGamesTotal)
    return false;

  numGamesStartedSoFar += 1;

  if(numGamesStartedSoFar % logGamesEvery == 0)
    logger.write("Started " + Global::int64ToString(numGamesStartedSoFar) + " games");
  int64_t logNNEvery = logGamesEvery*100 > 1000 ? logGamesEvery*100 : 1000;
  if(numGamesStartedSoFar % logNNEvery == 0) {
    for(int i = 0; i<nnEvals.size(); i++) {
      if(nnEvals[i] != NULL) {
        logger.write(nnEvals[i]->getModelFileName());
        logger.write("NN rows: " + Global::int64ToString(nnEvals[i]->numRowsProcessed()));
        logger.write("NN batches: " + Global::int64ToString(nnEvals[i]->numBatchesProcessed()));
        logger.write("NN avg batch size: " + Global::doubleToString(nnEvals[i]->averageProcessedBatchSize()));
      }
    }
  }

  pair<int,int> matchup = getMatchupPairUnsynchronized();

  botSpecB.botIdx = matchup.first;
  botSpecB.botName = botNames[matchup.first];
  botSpecB.nnEval = nnEvals[matchup.first];
  botSpecB.baseParams = baseParamss[matchup.first];

  botSpecW.botIdx = matchup.second;
  botSpecW.botName = botNames[matchup.second];
  botSpecW.nnEval = nnEvals[matchup.second];
  botSpecW.baseParams = baseParamss[matchup.second];

  return true;
}

pair<int,int> MatchPairer::getMatchupPairUnsynchronized() {
  if(nextMatchups.size() <= 0) {
    if(numBots == 0)
      throw StringError("MatchPairer::getMatchupPairUnsynchronized: no bots to match up");

    //Append all matches for the next round
    nextMatchups.clear();
    nextMatchups.insert(nextMatchups.begin(), matchupsPerRound.begin(), matchupsPerRound.end());

    //Shuffle
    for(int i = (int)nextMatchups.size()-1; i >= 1; i--) {
      int j = (int)rand.nextUInt(i+1);
      pair<int,int> tmp = nextMatchups[i];
      nextMatchups[i] = nextMatchups[j];
      nextMatchups[j] = tmp;
    }
  }

  pair<int,int> matchup = nextMatchups.back();
  nextMatchups.pop_back();

  return matchup;
}

//----------------------------------------------------------------------------------------------------------

//----------------------------------------------------------------------------------------------------------

static void failIllegalMove(const Search* bot, Logger& logger, const Board& board, Loc loc) {
  ostringstream sout;
  sout << "Bot returned null location or illegal move!?!" << "\n";
  sout << board << "\n";
  sout << bot->getRootBoard() << "\n";
  sout << "Pla: " << PlayerIO::playerToString(bot->getRootPla()) << "\n";
  sout << "Loc: " << Location::toString(loc,bot->getRootBoard()) << "\n";
  logger.write(sout.str());
  bot->getRootBoard().checkConsistency();
  ASSERT_UNREACHABLE;
}

static void logSearch(
  const Search* bot, Logger& logger, Loc loc, const OtherGameProperties& otherGameProps,
  const PrintTreeOptions& treeOptions
) {
  ostringstream sout;
  Board::printBoard(sout, bot->getRootBoard(), loc, &(bot->getRootHist().moveHistory));
  sout << "\n";
  sout << "Rules: " << bot->getRootHist().rules << "\n";
  sout << "Root visits: " << bot->getRootVisits() << "\n";
  if(otherGameProps.hintLoc != Board::NULL_LOC &&
     otherGameProps.hintTurn == bot->getRootHist().moveHistory.size() &&
     otherGameProps.hintPosHash == bot->getRootBoard().pos_hash) {
    sout << "HintLoc " << Location::toString(otherGameProps.hintLoc,bot->getRootBoard()) << "\n";
  }
  sout << "Policy surprise " << bot->getPolicySurprise() << "\n";
  sout << "Raw WL " << bot->getRootRawNNValuesRequireSuccess().winLossValue << "\n";
  sout << "PV: ";
  bot->printPV(sout, bot->rootNode, 25);
  sout << "\n";
  sout << "Tree:\n";
  bot->printTree(sout, bot->rootNode, treeOptions, P_WHITE);

  logger.write(sout.str());
}

static Loc chooseRandomForkingMove(const NNOutput* nnOutput, const Board& board, const BoardHistory& hist, Player pla, Rand& gameRand, Loc banMove) {
  double r = gameRand.nextDouble();
  bool allowPass = true;
  //70% of the time, do a random temperature 1 policy move
  if(r < 0.70)
    return PlayUtils::chooseRandomPolicyMove(nnOutput, board, hist, pla, gameRand, 1.0, allowPass, banMove);
  //25% of the time, do a random temperature 2 policy move
  else if(r < 0.95)
    return PlayUtils::chooseRandomPolicyMove(nnOutput, board, hist, pla, gameRand, 2.0, allowPass, banMove);
  //5% of the time, do a random legal move
  else
    return PlayUtils::chooseRandomLegalMove(board, hist, pla, gameRand, banMove);
}

void Play::extractPolicyTarget(
  vector<PolicyTargetMove>& buf,
  const Search* toMoveBot,
  const SearchNode* node,
  vector<Loc>& locsBuf,
  vector<double>& playSelectionValuesBuf
) {
  double scaleMaxToAtLeast = 10.0;

  testAssert(node != NULL);
  testAssert(!toMoveBot->searchParams.rootSymmetryPruning);
  bool allowDirectPolicyMoves = false;
  bool success = toMoveBot->getPlaySelectionValues(*node,locsBuf,playSelectionValuesBuf,NULL,scaleMaxToAtLeast,allowDirectPolicyMoves);
  testAssert(success);

  testAssert(locsBuf.size() == playSelectionValuesBuf.size());
  // Enclosure: moves are edges, not points (Go's bound, board area + 1, is often exceeded): at most one per
  // policy entry.
  testAssert(locsBuf.size() <= (size_t)NNPos::MAX_NN_POLICY_SIZE);

  //Make sure we don't overflow int16
  double maxValue = 0.0;
  for(int moveIdx = 0; moveIdx<locsBuf.size(); moveIdx++) {
    double value = playSelectionValuesBuf[moveIdx];
    testAssert(std::isfinite(value) && value >= 0.0);
    if(value > maxValue)
      maxValue = value;
  }

  double factor = 1.0;
  if(maxValue > 30000.0)
    factor = 30000.0 / maxValue;

  for(int moveIdx = 0; moveIdx<locsBuf.size(); moveIdx++) {
    double value = playSelectionValuesBuf[moveIdx] * factor;
    assert(value <= 30001.0);
    buf.emplace_back(locsBuf[moveIdx],(int16_t)round(value));
  }
}

//Enclosure fork (owner, 2026-10-04): RGSC's V_selected (program/rgsc.h): the search value of the move played, its
//child's mean (white's win minus loss, as the search keeps it); the root's if that child has no visits.
static float selectedChildWhiteWinLoss(const Search* bot, Loc loc) {
  ReportedSearchValues values;
  if(bot->rootNode != NULL) {
    ConstSearchNodeChildrenReference children = bot->rootNode->getChildren();
    const int capacity = children.getCapacity();
    for(int i = 0; i<capacity; i++) {
      const SearchNode* child = children[i].getIfAllocated();
      if(child == NULL)
        break;
      if(children[i].getMoveLocRelaxed() == loc && bot->getNodeValues(child, values))
        return (float)values.winLossValue;
    }
  }
  values = bot->getRootValuesRequireSuccess();
  return (float)values.winLossValue;
}

static void extractValueTargets(ValueTargets& buf, const Search* toMoveBot, const SearchNode* node) {
  ReportedSearchValues values;
  bool success = toMoveBot->getNodeValues(node,values);
  testAssert(success);

  buf.win = (float)values.winValue;
  buf.loss = (float)values.lossValue;
  buf.noResult = (float)values.noResultValue;
  buf.score = (float)values.expectedScore;
}

static void extractQValueTargets(
  vector<QValueTargetMove>& buf,
  const Search* toMoveBot,
  const SearchNode* node
) {
  ConstSearchNodeChildrenReference children = node->getChildren();
  int numChildren = children.iterateAndCountChildren();
  for(int childIdx = 0; childIdx < numChildren; childIdx++) {
    const SearchChildPointer& childPtr = children[childIdx];
    const SearchNode* child = childPtr.getIfAllocated();

    if(child == NULL)
      continue;

    ReportedSearchValues values;
    bool success = toMoveBot->getNodeValues(child, values);
    if(!success)
      continue;
    if(values.visits <= 0)
      continue;

    Loc moveLoc = childPtr.getMoveLoc();
    buf.emplace_back(
      moveLoc,
      (float)values.winLossValue,
      (float)values.expectedScore,
      values.visits
    );
  }
}

static NNRawStats computeNNRawStats(const Search* bot, const Board& board, const BoardHistory& hist, Player pla) {
  NNResultBuf buf;
  MiscNNInputParams nnInputParams;
  nnInputParams.drawEquivalentWinsForWhite = bot->searchParams.drawEquivalentWinsForWhite;
  //Featurize the way this bot's own searches would, even if the passed history differs.
  nnInputParams.passAliveSuicideRulesOverride =
    Search::resolveAlwaysComputePassAliveUnderSuicideRules(bot->searchParams, bot->nnEvaluator) ? 1 : 0;
  nnInputParams.excludeTerritoryAdjAtariOverride =
    Search::resolveExcludeTerritoryAdjacentToAtari(bot->searchParams, bot->nnEvaluator) ? 1 : 0;
  nnInputParams.diversityMember = bot->searchParams.diversityMember;  //KataGame fork: AZdb's latent, the bot's member
  bot->nnEvaluator->evaluate(board,hist,pla,nnInputParams,buf,false,false);
  NNOutput& nnOutput = *(buf.result);

  NNRawStats nnRawStats;
  nnRawStats.whiteWinLoss = nnOutput.whiteWinProb - nnOutput.whiteLossProb;
  nnRawStats.whiteScoreMean = nnOutput.whiteScoreMean;
  {
    double entropy = 0.0;
    int policySize = NNPos::getPolicySize(nnOutput.nnXLen,nnOutput.nnYLen);
    for(int pos = 0; pos<policySize; pos++) {
      double prob = nnOutput.policy()[pos];
      if(prob >= 1e-30)
        entropy += -prob * log(prob);
    }
    nnRawStats.policyEntropy = entropy;
  }
  return nnRawStats;
}

//One turn's worth of the per-turn training targets and stats recorded for selfplay training data, extracted
//from the search a bot just completed on a position. Extracted both for every turn during the game and when
//reanalyzing a position after the game - if adding a new per-turn target, make sure both get it.
struct SearchTargetsThisTurn {
  ValueTargets whiteValueTargets;
  QValueTargets whiteQValueTargets;
  std::vector<PolicyTargetMove>* policyTarget; //Receiver takes ownership
  int64_t unreducedNumVisits;
  NNRawStats nnRawStats;
  double policySurprise;
  double policyEntropy;
  double searchEntropy;
  ReportedSearchValues rawNNValues;
};

static void extractSearchTargetsThisTurn(
  SearchTargetsThisTurn& targets,
  Search* toMoveBot,
  const Board& board, const BoardHistory& hist, Player pla,
  vector<Loc>& locsBuf, vector<double>& playSelectionValuesBuf
) {
  extractValueTargets(targets.whiteValueTargets, toMoveBot, toMoveBot->rootNode);
  targets.whiteQValueTargets.targets.clear();
  extractQValueTargets(targets.whiteQValueTargets.targets, toMoveBot, toMoveBot->rootNode);
  targets.policyTarget = new vector<PolicyTargetMove>();
  Play::extractPolicyTarget(*targets.policyTarget, toMoveBot, toMoveBot->rootNode, locsBuf, playSelectionValuesBuf);
  targets.unreducedNumVisits = toMoveBot->getRootVisits();
  targets.nnRawStats = computeNNRawStats(toMoveBot, board, hist, pla);
  bool success = toMoveBot->getPolicySurpriseAndEntropy(targets.policySurprise, targets.searchEntropy, targets.policyEntropy);
  testAssert(success);
  (void)success; //Avoid warning when asserts are disabled
  targets.rawNNValues = toMoveBot->getRootRawNNValuesRequireSuccess();
}

//Recursively walk non-root-node subtree under node recording positions that have enough visits
//We also only record positions where the player to move made best moves along the tree so far.
//Does NOT walk down branches of excludeLoc0 and excludeLoc1 - these are used to avoid writing
//subtree positions for branches that we are about to actually play or do a forked sideposition search on.
static void recordTreePositionsRec(
  FinishedGameData* gameData,
  const Board& board, const BoardHistory& hist, Player pla,
  const Search* toMoveBot,
  const SearchNode* node, int depth, int maxDepth, bool plaAlwaysBest, bool oppAlwaysBest,
  int64_t minVisitsAtNode, float recordTreeTargetWeight,
  int numNeuralNetChangesSoFar,
  vector<Loc>& locsBuf, vector<double>& playSelectionValuesBuf,
  Loc excludeLoc0, Loc excludeLoc1
) {
  ConstSearchNodeChildrenReference children = node->getChildren();
  int numChildren = children.iterateAndCountChildren();

  if(numChildren <= 0)
    return;

  if(plaAlwaysBest && node != toMoveBot->rootNode) {
    SidePosition* sp = new SidePosition(board,hist,pla,numNeuralNetChangesSoFar);
    Play::extractPolicyTarget(sp->policyTarget, toMoveBot, node, locsBuf, playSelectionValuesBuf);
    extractValueTargets(sp->whiteValueTargets, toMoveBot, node);
    extractQValueTargets(sp->whiteQValueTargets.targets, toMoveBot, node);

    double policySurprise = 0.0, policyEntropy = 0.0, searchEntropy = 0.0;
    bool success = toMoveBot->getPolicySurpriseAndEntropy(policySurprise, searchEntropy, policyEntropy, node);
    testAssert(success);

    sp->policySurprise = policySurprise;
    sp->policyEntropy = policyEntropy;
    sp->searchEntropy = searchEntropy;

    sp->nnRawStats = computeNNRawStats(toMoveBot, board, hist, pla);
    sp->targetWeight = recordTreeTargetWeight;
    sp->unreducedNumVisits = toMoveBot->getRootVisits();
    gameData->sidePositions.push_back(sp);
  }

  if(depth >= maxDepth)
    return;

  //Best child is the one with the largest number of visits, find it
  int bestChildIdx = 0;
  int64_t bestChildVisits = 0;
  for(int i = 1; i<numChildren; i++) {
    const SearchNode* child = children[i].getIfAllocated();
    while(child->statsLock.test_and_set(std::memory_order_acquire));
    int64_t numVisits = child->stats.visits;
    child->statsLock.clear(std::memory_order_release);
    if(numVisits > bestChildVisits) {
      bestChildVisits = numVisits;
      bestChildIdx = i;
    }
  }

  for(int i = 0; i<numChildren; i++) {
    bool newPlaAlwaysBest = oppAlwaysBest;
    bool newOppAlwaysBest = plaAlwaysBest && i == bestChildIdx;

    if(!newPlaAlwaysBest && !newOppAlwaysBest)
      continue;

    const SearchNode* child = children[i].getIfAllocated();
    Loc moveLoc = children[i].getMoveLoc();
    if(moveLoc == excludeLoc0 || moveLoc == excludeLoc1)
      continue;

    int64_t numVisits = child->stats.visits.load(std::memory_order_acquire);
    if(numVisits < minVisitsAtNode)
      continue;

    if(hist.isLegal(board, moveLoc, pla)) {
      Board copy = board;
      BoardHistory histCopy = hist;
      histCopy.makeBoardMoveAssumeLegal(copy, moveLoc, pla, NULL);
      Player nextPla = histCopy.presumedNextMovePla;  //Enclosure fork: two-edge turns
      recordTreePositionsRec(
        gameData,
        copy,histCopy,nextPla,
        toMoveBot,
        child,depth+1,maxDepth,newPlaAlwaysBest,newOppAlwaysBest,
        minVisitsAtNode,recordTreeTargetWeight,
        numNeuralNetChangesSoFar,
        locsBuf,playSelectionValuesBuf,
        Board::NULL_LOC,Board::NULL_LOC
      );
    }
  }
}

//Top-level caller for recursive func
static void recordTreePositions(
  FinishedGameData* gameData,
  const Board& board, const BoardHistory& hist, Player pla,
  const Search* toMoveBot,
  int64_t minVisitsAtNode, float recordTreeTargetWeight,
  int numNeuralNetChangesSoFar,
  vector<Loc>& locsBuf, vector<double>& playSelectionValuesBuf,
  Loc excludeLoc0, Loc excludeLoc1
) {
  testAssert(toMoveBot->rootBoard.pos_hash == board.pos_hash);
  testAssert(toMoveBot->rootHistory.moveHistory.size() == hist.moveHistory.size());
  testAssert(toMoveBot->rootPla == pla);
  testAssert(toMoveBot->rootNode != NULL);
  //Don't go too deep recording extra positions
  int maxDepth = 5;
  recordTreePositionsRec(
    gameData,
    board,hist,pla,
    toMoveBot,
    toMoveBot->rootNode, 0, maxDepth, true, true,
    minVisitsAtNode, recordTreeTargetWeight,
    numNeuralNetChangesSoFar,
    locsBuf,playSelectionValuesBuf,
    excludeLoc0,excludeLoc1
  );
}


struct SearchLimitsThisMove {
  bool doAlterVisitsPlayouts;
  int64_t numAlterVisits;
  int64_t numAlterPlayouts;
  bool clearBotBeforeSearchThisMove;
  bool removeRootNoise;
  float targetWeight;
  bool isCheapSearch;

  //Note: these two behave slightly differently than the ones in searchParams - derived from OtherGameProperties
  //game, they make the playouts *actually* vary instead of only making the neural net think they do.
  double playoutDoublingAdvantage;
  Player playoutDoublingAdvantagePla;

  Loc hintLoc;

  //KataGame fork (abscls-lne9): the visits and playouts that a cheap search of this action would have, asymmetric
  //playouts included, for the passes of the root's views in a full search (PlaySettings::rootViewsCheapPasses).
  int64_t numCheapVisits;
  int64_t numCheapPlayouts;
};

//forceFullSearch skips the hint and random cheap search branches, giving the limits that a full-search turn
//would get, including any reduceVisits or asymmetric playout adjustments.
//Only the first numHistoricalMctsValuesToUse entries of historicalMctsWinLossValues count as the past for this
//turn - during the game that is all of them, while post-game reanalysis of a cheap-search position passes the
//turn index so as to reproduce the state as of that turn.
//KataGame fork: moveLimits, when not NULL, are the limits of the action before this one, whose move this action
//continues (PlaySettings::cheapSearchPerMove) or whose turn it is in (cheapSearchPerTurn). This action takes them in
//place of its own draw, unless it is the hint's turn or they were the hint's.
static SearchLimitsThisMove getSearchLimitsThisMove(
  const Search* toMoveBot, Player pla, const PlaySettings& playSettings, Rand& gameRand,
  const vector<double>& historicalMctsWinLossValues,
  size_t numHistoricalMctsValuesToUse,
  bool clearBotBeforeSearch,
  const OtherGameProperties& otherGameProps,
  bool forceFullSearch,
  const SearchLimitsThisMove* moveLimits
) {
  bool doAlterVisitsPlayouts = false;
  int64_t numAlterVisits = toMoveBot->searchParams.maxVisits;
  int64_t numAlterPlayouts = toMoveBot->searchParams.maxPlayouts;
  bool clearBotBeforeSearchThisMove = clearBotBeforeSearch;
  bool removeRootNoise = false;
  float targetWeight = 1.0f;
  bool isCheapSearch = false;
  double playoutDoublingAdvantage = 0.0;
  Player playoutDoublingAdvantagePla = C_EMPTY;
  Loc hintLoc = Board::NULL_LOC;
  //KataGame fork (abscls-lne9): a cheap search's visits and playouts of this action, scaled below with the asymmetric
  //playouts as a cheap search's (SearchLimitsThisMove::numCheapVisits).
  int64_t numCheapVisits = std::min(numAlterVisits,(int64_t)playSettings.cheapSearchVisits);
  int64_t numCheapPlayouts = std::min(numAlterPlayouts,(int64_t)playSettings.cheapSearchVisits);
  double cheapSearchProb = forceFullSearch ? 0.0 : playSettings.cheapSearchProb;

  const BoardHistory& hist = toMoveBot->getRootHist();
  if(!forceFullSearch && otherGameProps.hintLoc != Board::NULL_LOC) {
    if(otherGameProps.hintTurn == hist.moveHistory.size() &&
       otherGameProps.hintPosHash == toMoveBot->getRootBoard().pos_hash) {
      hintLoc = otherGameProps.hintLoc;
      doAlterVisitsPlayouts = true;
      double cap = (double)((int64_t)1L << 50);
      numAlterVisits = (int64_t)ceil(std::min(cap, numAlterVisits * 4.0));
      numAlterPlayouts = (int64_t)ceil(std::min(cap, numAlterPlayouts * 4.0));
    }
  }
  if(!forceFullSearch && moveLimits != NULL && hintLoc == Board::NULL_LOC && moveLimits->hintLoc == Board::NULL_LOC)
    return *moveLimits;
  //For the first few turns after a hint move or fork, reduce the probability of cheap search
  if((otherGameProps.hintLoc != Board::NULL_LOC || otherGameProps.isHintFork) && otherGameProps.hintTurn + 6 > hist.moveHistory.size()) {
    cheapSearchProb *= 0.5;
  }


  if(hintLoc == Board::NULL_LOC && cheapSearchProb > 0.0 && gameRand.nextBool(cheapSearchProb)) {
    if(playSettings.cheapSearchVisits <= 0)
      throw StringError("playSettings.cheapSearchVisits <= 0");
    if(playSettings.cheapSearchVisits > toMoveBot->searchParams.maxVisits ||
       playSettings.cheapSearchVisits > toMoveBot->searchParams.maxPlayouts)
      throw StringError("playSettings.cheapSearchVisits > maxVisits and/or maxPlayouts");

    doAlterVisitsPlayouts = true;
    isCheapSearch = true;
    numAlterVisits = std::min(numAlterVisits,(int64_t)playSettings.cheapSearchVisits);
    numAlterPlayouts = std::min(numAlterPlayouts,(int64_t)playSettings.cheapSearchVisits);
    targetWeight *= playSettings.cheapSearchTargetWeight;

    //If not recording cheap searches, do a few more things
    if(playSettings.cheapSearchTargetWeight <= 0.0) {
      clearBotBeforeSearchThisMove = false;
      removeRootNoise = true;
    }
  }
  else if(hintLoc == Board::NULL_LOC && playSettings.reduceVisits) {
    if(playSettings.reducedVisitsMin <= 0)
      throw StringError("playSettings.reducedVisitsMin <= 0");
    if(playSettings.reducedVisitsMin > toMoveBot->searchParams.maxVisits ||
       playSettings.reducedVisitsMin > toMoveBot->searchParams.maxPlayouts)
      throw StringError("playSettings.reducedVisitsMin > maxVisits and/or maxPlayouts");

    size_t numHistoricalValues = std::min(numHistoricalMctsValuesToUse, historicalMctsWinLossValues.size());
    if(numHistoricalValues >= (size_t)playSettings.reduceVisitsThresholdLookback) {
      double minWinLossValue = 1e20;
      double maxWinLossValue = -1e20;
      for(int j = 0; j<playSettings.reduceVisitsThresholdLookback; j++) {
        double winLossValue = historicalMctsWinLossValues[numHistoricalValues-1-j];
        if(winLossValue < minWinLossValue)
          minWinLossValue = winLossValue;
        if(winLossValue > maxWinLossValue)
          maxWinLossValue = winLossValue;
      }
      testAssert(playSettings.reduceVisitsThreshold >= 0.0);
      double signedMostExtreme = std::max(minWinLossValue,-maxWinLossValue);
      testAssert(signedMostExtreme <= 1.000001);
      if(signedMostExtreme > 1.0)
        signedMostExtreme = 1.0;
      double amountThrough = signedMostExtreme - playSettings.reduceVisitsThreshold;
      if(amountThrough > 0) {
        double proportionThrough = amountThrough / (1.0 - playSettings.reduceVisitsThreshold);
        testAssert(proportionThrough >= 0.0 && proportionThrough <= 1.0);
        double visitReductionProp = proportionThrough * proportionThrough;
        doAlterVisitsPlayouts = true;
        numAlterVisits = (int64_t)round(numAlterVisits + visitReductionProp * ((double)playSettings.reducedVisitsMin - (double)numAlterVisits));
        numAlterPlayouts = (int64_t)round(numAlterPlayouts + visitReductionProp * ((double)playSettings.reducedVisitsMin - (double)numAlterPlayouts));
        targetWeight = (float)(targetWeight + visitReductionProp * (playSettings.reducedVisitsWeight - targetWeight));
        numAlterVisits = std::max(numAlterVisits,(int64_t)playSettings.reducedVisitsMin);
        numAlterPlayouts = std::max(numAlterPlayouts,(int64_t)playSettings.reducedVisitsMin);
      }
    }
  }

  if(otherGameProps.playoutDoublingAdvantage != 0.0 && otherGameProps.playoutDoublingAdvantagePla != C_EMPTY) {
    testAssert(pla == otherGameProps.playoutDoublingAdvantagePla || getOpp(pla) == otherGameProps.playoutDoublingAdvantagePla);

    playoutDoublingAdvantage = otherGameProps.playoutDoublingAdvantage;
    playoutDoublingAdvantagePla = otherGameProps.playoutDoublingAdvantagePla;

    double factor = pow(2.0, otherGameProps.playoutDoublingAdvantage);
    if(pla == otherGameProps.playoutDoublingAdvantagePla)
      factor = 2.0 * (factor / (factor + 1.0));
    else
      factor = 2.0 * (1.0 / (factor + 1.0));


    doAlterVisitsPlayouts = true;
    //Set this back to true - we need to always clear the search if we are doing asymmetric playouts
    clearBotBeforeSearchThisMove = true;
    numAlterVisits = (int64_t)round(numAlterVisits * factor);
    numAlterPlayouts = (int64_t)round(numAlterPlayouts * factor);
    numCheapVisits = std::max((int64_t)1, (int64_t)round(numCheapVisits * factor));
    numCheapPlayouts = std::max((int64_t)1, (int64_t)round(numCheapPlayouts * factor));

    //Hardcoded limit here to ensure sanity
    if(numAlterVisits < 5)
      throw StringError("ERROR: asymmetric playout doubling resulted in fewer than 5 visits");
    if(numAlterPlayouts < 5)
      throw StringError("ERROR: asymmetric playout doubling resulted in fewer than 5 playouts");
  }

  SearchLimitsThisMove limits;
  limits.doAlterVisitsPlayouts = doAlterVisitsPlayouts;
  limits.numAlterVisits = numAlterVisits;
  limits.numAlterPlayouts = numAlterPlayouts;
  limits.clearBotBeforeSearchThisMove = clearBotBeforeSearchThisMove;
  limits.removeRootNoise = removeRootNoise;
  limits.targetWeight = targetWeight;
  limits.isCheapSearch = isCheapSearch;
  limits.playoutDoublingAdvantage = playoutDoublingAdvantage;
  limits.playoutDoublingAdvantagePla = playoutDoublingAdvantagePla;
  limits.hintLoc = hintLoc;
  limits.numCheapVisits = numCheapVisits;
  limits.numCheapPlayouts = numCheapPlayouts;
  return limits;
}

//Returns the move chosen
static Loc runBotWithLimits(
  Search* toMoveBot, Player pla, const PlaySettings& playSettings,
  const SearchLimitsThisMove& limits
) {
  if(limits.clearBotBeforeSearchThisMove)
    toMoveBot->clearSearch();

  Loc loc;

  //HACK - Disable LCB for making the move (it will still affect the policy target gen)
  bool lcb = toMoveBot->searchParams.useLcbForSelection;
  if(playSettings.forSelfPlay) {
    toMoveBot->searchParams.useLcbForSelection = false;
  }

  if(limits.doAlterVisitsPlayouts) {
    testAssert(limits.numAlterVisits > 0);
    testAssert(limits.numAlterPlayouts > 0);
    SearchParams oldParams = toMoveBot->searchParams;

    toMoveBot->searchParams.maxVisits = limits.numAlterVisits;
    toMoveBot->searchParams.maxPlayouts = limits.numAlterPlayouts;
    if(limits.removeRootNoise) {
      //Note - this is slightly sketchy to set the params directly. This works because
      //some of the parameters like FPU are basically stateless and will just affect future playouts
      //and because even stateful effects like rootNoiseEnabled and rootPolicyTemperature only affect
      //the root so when we step down in the tree we get a fresh start.
      toMoveBot->searchParams.rootNoiseEnabled = false;
      toMoveBot->searchParams.rootPolicyTemperature = 1.0;
      toMoveBot->searchParams.rootPolicyTemperatureEarly = 1.0;
      toMoveBot->searchParams.rootFpuLossProp = toMoveBot->searchParams.fpuLossProp;
      toMoveBot->searchParams.rootFpuReductionMax = toMoveBot->searchParams.fpuReductionMax;
      toMoveBot->searchParams.rootDesiredPerChildVisitsCoeff = 0.0;
      toMoveBot->searchParams.rootNumSymmetriesToSample = 1;
    }
    if(limits.playoutDoublingAdvantagePla != C_EMPTY) {
      toMoveBot->searchParams.playoutDoublingAdvantagePla = limits.playoutDoublingAdvantagePla;
      toMoveBot->searchParams.playoutDoublingAdvantage = limits.playoutDoublingAdvantage;
    }

    //If we cleared the search, do a very short search first to get a good dynamic score utility center
    if(limits.clearBotBeforeSearchThisMove && toMoveBot->searchParams.maxVisits > 10 && toMoveBot->searchParams.maxPlayouts > 10) {
      int64_t oldMaxVisits = toMoveBot->searchParams.maxVisits;
      toMoveBot->searchParams.maxVisits = 10;
      toMoveBot->runWholeSearchAndGetMove(pla);
      toMoveBot->searchParams.maxVisits = oldMaxVisits;
    }

    if(limits.hintLoc != Board::NULL_LOC) {
      testAssert(limits.clearBotBeforeSearchThisMove);
      //This will actually forcibly clear the search
      toMoveBot->setRootHintLoc(limits.hintLoc);
    }

    loc = toMoveBot->runWholeSearchAndGetMove(pla);

    if(limits.hintLoc != Board::NULL_LOC)
      toMoveBot->setRootHintLoc(Board::NULL_LOC);

    toMoveBot->searchParams = oldParams;
  }
  else {
    testAssert(!limits.removeRootNoise);
    loc = toMoveBot->runWholeSearchAndGetMove(pla);
  }

  //HACK - restore LCB so that it affects policy target gen
  if(playSettings.forSelfPlay) {
    toMoveBot->searchParams.useLcbForSelection = lcb;
  }

  return loc;
}

//KataGame fork (abscls-il4e.11): what a turn of self-play records of the search whose move it plays, taken at that
//search's end while the bot holds its tree: the search of the turn's position, or with the root's views
//(PlaySettings::rootViews) the pass that gave the move. Its move and its policy target are in the view of its root.
struct TurnSearch {
  string view;  //the view of the search's root, "" the rules'
  Loc loc;      //the search's move, in that view
  SearchTargetsThisTurn targets;  //its policyTarget is owned here until the turn takes it
  float selectedWhiteWinLoss;     //RGSC's V_selected of loc (selectedChildWhiteWinLoss)
  //The root's evaluation, whose outputs the game records and a side position's fork reads: the bot's, or ownedOutput
  const NNOutput* rootOutput;
  std::shared_ptr<NNOutput> ownedOutput;
  ReportedSearchValues rootValues;  //with resignation or reduceVisits

  TurnSearch()
    :view(),loc(Board::NULL_LOC),targets(),selectedWhiteWinLoss(0.0f),rootOutput(NULL),ownedOutput(),rootValues()
  {
    targets.policyTarget = NULL;
  }
  ~TurnSearch() { delete targets.policyTarget; }
  TurnSearch(const TurnSearch&) = delete;
  TurnSearch& operator=(const TurnSearch&) = delete;
  //Takes other's record: other gives up its policy target.
  void take(TurnSearch& other) {
    delete targets.policyTarget;
    view = other.view;
    loc = other.loc;
    targets = other.targets;
    other.targets.policyTarget = NULL;
    selectedWhiteWinLoss = other.selectedWhiteWinLoss;
    ownedOutput = other.ownedOutput;
    rootOutput = other.rootOutput;
    rootValues = other.rootValues;
  }
};

//Takes the search of bot, whose root is board, hist and pla and whose move is loc, into turn. copyOutput: turn keeps
//its own copy of the root's evaluation, for a search whose tree another search replaces before the turn reads it.
static void takeTurnSearch(
  TurnSearch& turn, Search* bot, const Board& board, const BoardHistory& hist, Player pla, Loc loc,
  const PlaySettings& playSettings, bool copyOutput, vector<Loc>& locsBuf, vector<double>& playSelectionValuesBuf
) {
  delete turn.targets.policyTarget;
  turn.targets.policyTarget = NULL;
  turn.loc = loc;
  extractSearchTargetsThisTurn(turn.targets, bot, board, hist, pla, locsBuf, playSelectionValuesBuf);
  turn.selectedWhiteWinLoss = selectedChildWhiteWinLoss(bot, loc);
  const NNOutput* rootOutput = bot->rootNode != NULL ? bot->rootNode->getNNOutput() : NULL;
  turn.ownedOutput.reset(copyOutput && rootOutput != NULL ? new NNOutput(*rootOutput) : NULL);
  turn.rootOutput = copyOutput ? turn.ownedOutput.get() : rootOutput;
  if(playSettings.allowResignation || playSettings.reduceVisits)
    turn.rootValues = bot->getRootValuesRequireSuccess();
}

//KataGame fork (abscls-ump8): self-play's line in the log at a hint's turn (a hint position: KataGo's hintLoc), whose
//search bot holds, with its root turnBoard (the hint's view, turn.view). The fields, key=value: the turn (the game's
//actions before it), the hint and the move played (in the view), the root's visits, the hint's visits and those of the
//most visited move (edge visits: the forced search gives the hint about 80% of the most visited move's weight,
//searchexplorehelpers.cpp), the policy target's entry of the hint, its sum and its largest entry (the target that the
//row keeps, after KataGo's policy target pruning, which reads the prior that the hint changed), and the hint's prior:
//the network's, and the root's (with the root's noise and the hint's 2%, searchhelpers.cpp).
static string hintTurnText(
  const Search* bot, Loc hint, Loc move, const TurnSearch& turn, const Board& turnBoard, size_t turnIdx
) {
  int64_t hintVisits = 0, mostVisits = 0;
  if(bot->rootNode != NULL) {
    ConstSearchNodeChildrenReference children = bot->rootNode->getChildren();
    const int capacity = children.getCapacity();
    for(int i = 0; i<capacity; i++) {
      if(children[i].getIfAllocated() == NULL)
        break;
      const int64_t visits = children[i].getEdgeVisits();
      mostVisits = std::max(mostVisits, visits);
      if(children[i].getMoveLoc() == hint)
        hintVisits = visits;
    }
  }
  int64_t hintTarget = 0, sumTarget = 0, mostTarget = 0;
  if(turn.targets.policyTarget != NULL) {
    for(const PolicyTargetMove& m : *turn.targets.policyTarget) {
      sumTarget += m.policyTarget;
      mostTarget = std::max(mostTarget, (int64_t)m.policyTarget);
      if(m.loc == hint)
        hintTarget = m.policyTarget;
    }
  }
  double prior = -1.0, rootPrior = -1.0;
  if(turn.rootOutput != NULL) {
    const int pos = bot->getPos(hint);
    prior = turn.rootOutput->policy()[pos];
    rootPrior = turn.rootOutput->getPolicyProbsMaybeNoised()[pos];
  }
  return "Hint turn: turn=" + Global::uint64ToString(turnIdx) + " hint=" + Location::toString(hint, turnBoard) +
    " view=" + (turn.view.empty() ? string("-") : turn.view) + " move=" + Location::toString(move, turnBoard) +
    " rootVisits=" + Global::int64ToString(bot->getRootVisits()) + " hintVisits=" + Global::int64ToString(hintVisits) +
    " mostVisits=" + Global::int64ToString(mostVisits) + " hintTarget=" + Global::int64ToString(hintTarget) +
    " sumTarget=" + Global::int64ToString(sumTarget) + " mostTarget=" + Global::int64ToString(mostTarget) +
    " prior=" + Global::strprintf("%.6f", prior) + " rootPrior=" + Global::strprintf("%.6f", rootPrior);
}

//KataGame fork (abscls-il4e.11): the views in which self-play's search of the root's views (PlaySettings::rootViews)
//searches board, a position in the rules' view: its cover, or none for the usual search (the setting off, or a cover of
//the rules' view alone).
static vector<string> searchedViews(const PlaySettings& playSettings, const Board& board) {
  if(!playSettings.rootViews)
    return vector<string>();
  vector<string> views = RootViews::cover(board);
  if(views.size() == 1 && views[0].empty())
    views.clear();
  return views;
}

//The limits of a search that takes the share `share` of an action's limits: a pass's or a check's of the root's views
//(RootViews::Searches::share), at least 1 visit and 1 playout.
static SearchLimitsThisMove shareOfLimits(const SearchLimitsThisMove& limits, double share) {
  SearchLimitsThisMove out = limits;
  out.doAlterVisitsPlayouts = true;
  out.numAlterVisits = std::max((int64_t)1, (int64_t)ceil((double)limits.numAlterVisits * share));
  out.numAlterPlayouts = std::max((int64_t)1, (int64_t)ceil((double)limits.numAlterPlayouts * share));
  return out;
}

//The value of a pass of the root's views for pla, the player to move at its root: the utility of the child of its most
//visited move (by its edge's visits; of equal visits, the first one), from pla's side. The analysis engine's
//candidates compare by the same utility. -infinity when no move has a visit.
static double passValue(const Search* bot, Player pla) {
  double value = -std::numeric_limits<double>::infinity();
  if(bot->rootNode == NULL)
    return value;
  ConstSearchNodeChildrenReference children = bot->rootNode->getChildren();
  const int capacity = children.getCapacity();
  int64_t mostVisits = 0;
  for(int i = 0; i<capacity; i++) {
    const SearchNode* child = children[i].getIfAllocated();
    if(child == NULL)
      break;
    const int64_t visits = children[i].getEdgeVisits();
    if(visits > mostVisits) {
      mostVisits = visits;
      const double utility = child->stats.utilityAvg.load(std::memory_order_acquire);
      value = pla == P_WHITE ? utility : -utility;
    }
  }
  return value;
}

//KataGame fork (abscls-il4e.11): self-play's search of an action with the root's views (PlaySettings::rootViews), when
//the cover of its position (board, in the rules' view) is not the rules' view alone. bot searches each root in its
//view, from hist (the bots' history, which starts again after a move in a view: Play::runGame), with the action's
//limits (runBotWithLimits), or with NULL limits with its own (a side position's search, runWholeSearchAndGetMove).
//turn takes the search whose move the action plays, turnBoard its root. Returns whether bot still holds that search's
//tree. record, when not NULL, takes each search of a root in a view of the cover (a pass) as it ends.
//- One view: the search in that view, with the action's limits.
//- More views, in a full search: a pass for each view of the cover, with the whole of the action's limits. The move is
//  the move of the pass whose most visited move has the best value of its child for the player to move (passValue,
//  the first such pass), chosen within that pass as self-play chooses (the temperature over its visits). Every pass
//  searches for the same player, with the same diversity term, and a move's reward is a constant of its child, the
//  same position from every view. The passes take the first pass's score centre.
//- More views, in a full search of the game with PlaySettings::rootViewsCheapPasses (abscls-lne9): the passes as above,
//  each with the action's limits at most at the visits and playouts of the action's cheap search
//  (SearchLimitsThisMove::numCheapVisits). The best pass gives the view only: the bot searches the root in that view
//  again from a new tree, with the whole of the action's limits, at the passes' score centre, and the turn takes that
//  search. When a pass would search as much as the action (the fewer of their visits and playouts), the passes take
//  the whole of the action's limits, as above.
//- More views, in a cheap search: the analysis engine's split (RootViews::Searches), passes then checks with shares of
//  the action's limits, for every player, AZdb's members 1 to 4 too: a check keeps the root mover's diversity term and
//  counts its candidate's reward (abscls-e0gz). The move is the search's choice, named in the view of the pass that
//  gave it, and the turn takes that pass.
//- KataGame fork (abscls-il4e.12): with PlaySettings::rootViewsHalving, the cheap search takes the halving in place of
//  the split, with the cheap search's visits as its budget, and its move is the module's choice, as above. With
//  rootViewsCheapPasses too, a full search's view and a side position's come from the module's choice: the module
//  searches with the visits of the cheap passes in all (the cover's views times the cheap search's visits, a side
//  position's of its own limits) and the limits of the action (a side position's: no clearing, no noise change), and
//  the bot then searches the root again in the view of the pass where the module's move has the most visits, with the
//  whole of the action's limits (a side position's own), at the passes' score centre. The halving's child searches run
//  on the module's kept trees, never cleared between rounds.
static bool searchRootViews(
  Search* bot, const Board& board, const BoardHistory& hist, Player pla, const vector<string>& views,
  const PlaySettings& playSettings, const SearchLimitsThisMove* limits,
  vector<Loc>& locsBuf, vector<double>& playSelectionValuesBuf, TurnSearch& turn, Board& turnBoard,
  Play::RootViewsSearch* record
) {
  const int numViews = (int)views.size();
  const RootViews::SettingsReset settingsReset{*bot};
  RootViews::Settings settings;
  settings.passShare = playSettings.rootViewsPassShare;
  settings.candidates = playSettings.rootViewsCandidates;
  settings.finalists = playSettings.rootViewsFinalists;
  settings.halving = playSettings.rootViewsHalving;
  settings.childViews = playSettings.rootViewsChildViews;
  auto run = [&](Player movePla, const SearchLimitsThisMove* searchLimits) {
    return searchLimits == NULL ? bot->runWholeSearchAndGetMove(movePla)
      : runBotWithLimits(bot, movePla, playSettings, *searchLimits);
  };
  auto recordPass = [&](const string& view) {
    if(record != NULL)
      record->passes.push_back(Play::RootViewsPass{
        view, bot->getRootVisits(), passValue(bot, pla), bot->diversityPla,
        bot->rootNode == NULL ? 0.0 : bot->rootNode->diversityReward});
  };
  //The search of the root in view with the action's limits, which the turn takes. The bot holds its tree.
  auto searchView = [&](const string& view) {
    turnBoard = board;
    FinishedGameData::setBoardView(turnBoard, view);
    bot->setPosition(pla, turnBoard, hist);
    const Loc loc = run(pla, limits);
    takeTurnSearch(turn, bot, turnBoard, hist, pla, loc, playSettings, false, locsBuf, playSelectionValuesBuf);
    turn.view = view;
  };
  if(numViews == 1) {
    searchView(views[0]);
    recordPass(views[0]);
    return true;
  }
  //KataGame fork (abscls-il4e.12): the module's searches (RootViews::Searches) of the cover, each with its share of the
  //limits `base`, or with the halving its visits of the budget `budget` (the kept trees keep their trees: no
  //clearing, no hint). A child search of the halving gives a value to rank by (the design's q-hat), as a check of a
  //cheap search does, so it has no root noise, also in a full search's choice of the view, whose limits have it.
  //onPass takes each pass at its end, while the bot holds its tree. The module's choice.
  auto runSearches = [&](
    const SearchLimitsThisMove& base, int64_t budget, const std::function<void(int, Loc)>& onPass
  ) {
    std::unique_ptr<RootViews::Searches> searches(
      new RootViews::Searches(board, hist, pla, views, settings, RootViews::Report()));
    searches->setBudget(std::max((int64_t)1, budget));
    for(int n = 0; searches->next(); n++) {
      Search* search = &searches->target(*bot);
      SearchLimitsThisMove searchLimits = shareOfLimits(base, searches->share());
      if(settings.halving) {
        searchLimits = base;
        searchLimits.doAlterVisitsPlayouts = true;
        searchLimits.numAlterVisits = searches->visits();
        searchLimits.numAlterPlayouts = searches->newVisits();
        if(searches->kept() != NULL) {
          searchLimits.clearBotBeforeSearchThisMove = false;
          searchLimits.hintLoc = Board::NULL_LOC;
          searchLimits.removeRootNoise = true;
        }
      }
      const Loc chosen = runBotWithLimits(search, searches->pla(), playSettings, searchLimits);
      if(n < numViews) {
        recordPass(views[n]);
        if(onPass)
          onPass(n, chosen);
      }
      const bool suc = searches->done(*search, chosen);
      testAssert(suc);
    }
    nlohmann::json response;
    RootViews::Choice choice;
    const bool suc = searches->result(response, choice);
    testAssert(suc && choice.pass >= 0 && choice.pass < numViews);
    if(record != NULL)
      record->response = std::move(response);
    return choice;
  };

  const bool cheap = limits != NULL && limits->isCheapSearch;
  if(!cheap) {
    SearchLimitsThisMove passLimits = SearchLimitsThisMove();
    //KataGame fork (abscls-lne9): rootViewsCheapPasses. A full search's limits hold its visits and playouts in
    //numAlterVisits and numAlterPlayouts, altered or not (getSearchLimitsThisMove).
    bool searchAgain = false;
    if(limits != NULL && playSettings.rootViewsCheapPasses) {
      passLimits = *limits;
      passLimits.doAlterVisitsPlayouts = true;
      passLimits.numAlterVisits = std::min(limits->numAlterVisits, limits->numCheapVisits);
      passLimits.numAlterPlayouts = std::min(limits->numAlterPlayouts, limits->numCheapPlayouts);
      //A search stops at its visits or at its playouts, whichever it reaches first.
      searchAgain = std::min(passLimits.numAlterVisits, passLimits.numAlterPlayouts) <
        std::min(limits->numAlterVisits, limits->numAlterPlayouts);
    }
    //KataGame fork (abscls-il4e.12): with the halving, the module chooses the view in place of the cheap passes, with
    //their visits in all, and the bot searches the root in the view of the pass where the module's move has the most
    //visits, as after the cheap passes. A side position does the same with the cheap search's visits of its own limits.
    if(settings.halving && playSettings.rootViewsCheapPasses) {
      SearchLimitsThisMove base;
      int64_t passVisits = 0;
      if(limits != NULL) {
        base = *limits;
        passVisits = searchAgain ? std::min(passLimits.numAlterVisits, passLimits.numAlterPlayouts) : 0;
      }
      else {
        base.doAlterVisitsPlayouts = false;
        base.numAlterVisits = bot->searchParams.maxVisits;
        base.numAlterPlayouts = bot->searchParams.maxPlayouts;
        base.clearBotBeforeSearchThisMove = false;
        base.removeRootNoise = false;
        base.targetWeight = 1.0f;
        base.isCheapSearch = false;
        base.playoutDoublingAdvantage = 0.0;
        base.playoutDoublingAdvantagePla = C_EMPTY;
        base.hintLoc = Board::NULL_LOC;
        base.numCheapVisits = std::min(base.numAlterVisits, (int64_t)playSettings.cheapSearchVisits);
        base.numCheapPlayouts = std::min(base.numAlterPlayouts, (int64_t)playSettings.cheapSearchVisits);
        const int64_t cheapVisits = std::min(base.numCheapVisits, base.numCheapPlayouts);
        if(cheapVisits > 0 && cheapVisits < std::min(base.numAlterVisits, base.numAlterPlayouts))
          passVisits = cheapVisits;
      }
      if(passVisits > 0) {
        const RootViews::Choice choice = runSearches(base, numViews * passVisits, nullptr);
        searchView(views[choice.pass]);
        return true;
      }
    }
    const SearchLimitsThisMove* passesLimits = searchAgain ? &passLimits : limits;
    double best = 0.0;
    int bestPass = -1;
    for(int i = 0; i<numViews; i++) {
      Board root(board);
      FinishedGameData::setBoardView(root, views[i]);
      bot->setPosition(pla, root, hist);
      const Loc loc = run(pla, passesLimits);
      if(i == 0)
        bot->fixedScoreCenter = bot->recentScoreCenter;
      recordPass(views[i]);
      const double value = passValue(bot, pla);
      if(bestPass < 0 || value > best) {
        best = value;
        bestPass = i;
        if(!searchAgain) {
          takeTurnSearch(
            turn, bot, root, hist, pla, loc, playSettings, i + 1 < numViews, locsBuf, playSelectionValuesBuf);
          turn.view = views[i];
          turnBoard = root;
        }
      }
    }
    if(!searchAgain)
      return bestPass == numViews - 1;
    searchView(views[bestPass]);
    return true;
  }

  vector<std::unique_ptr<TurnSearch>> passes;
  //Each pass's moves with their V_selected, then its root's (NULL_LOC): the turn's move comes from a pass or a check,
  //and reads its value in its pass here.
  vector<vector<std::pair<Loc, float>>> passMoveValues;
  vector<Board> passBoards;  //each pass's root, in its view
  //A pass: the turn can take it, with its moves' values.
  auto onPass = [&](int n, Loc chosen) {
    passBoards.push_back(bot->getRootBoard());
    passes.emplace_back(new TurnSearch());
    TurnSearch& pass = *passes.back();
    takeTurnSearch(
      pass, bot, bot->getRootBoard(), hist, pla, chosen, playSettings, true, locsBuf, playSelectionValuesBuf);
    pass.view = views[n];
    passMoveValues.emplace_back();
    ConstSearchNodeChildrenReference children = bot->rootNode->getChildren();
    const int capacity = children.getCapacity();
    for(int i = 0; i<capacity; i++) {
      if(children[i].getIfAllocated() == NULL)
        break;
      const Loc moveLoc = children[i].getMoveLoc();
      passMoveValues.back().emplace_back(moveLoc, selectedChildWhiteWinLoss(bot, moveLoc));
    }
    passMoveValues.back().emplace_back(Board::NULL_LOC, selectedChildWhiteWinLoss(bot, Board::NULL_LOC));
  };
  //The cheap search's budget for the halving: its visits (a search stops at its visits or its playouts).
  const RootViews::Choice choice =
    runSearches(*limits, std::min(limits->numAlterVisits, limits->numAlterPlayouts), onPass);
  testAssert(choice.pass < (int)passes.size());
  turn.take(*passes[choice.pass]);
  turn.loc = choice.passLoc;
  //The move's V_selected in its pass: its child's, or the root's for a move without a child there (the last entry), as
  //selectedChildWhiteWinLoss gives them.
  const vector<std::pair<Loc, float>>& moveValues = passMoveValues[choice.pass];
  turn.selectedWhiteWinLoss = moveValues.back().second;
  for(const std::pair<Loc, float>& m : moveValues) {
    if(m.first == turn.loc) {
      turn.selectedWhiteWinLoss = m.second;
      break;
    }
  }
  turnBoard = passBoards[choice.pass];
  return false;
}

//KataGame fork (abscls-lne9): searchRootViews for its tests, with the limits that getSearchLimitsThisMove gives
//self-play's full search of an action (clearBotBeforeSearch, as runGame requires) or its cheap search (a draw of
//probability 1), in a game without a hint or asymmetric playouts and with no past values for reduceVisits.
Play::RootViewsSearch Play::searchRootViewsForTests(
  Search* bot, const Board& board, const BoardHistory& hist, Player pla, const PlaySettings& playSettings,
  RootViewsLimits limitsKind
) {
  const vector<string> views = searchedViews(playSettings, board);
  testAssert(!views.empty());
  PlaySettings drawSettings = playSettings;
  drawSettings.cheapSearchProb = 1.0;
  Rand rand("searchRootViewsForTests");
  const SearchLimitsThisMove limits = getSearchLimitsThisMove(
    bot, pla, drawSettings, rand, vector<double>(), 0, true, OtherGameProperties(),
    limitsKind != RootViewsLimits::CHEAP, NULL);
  RootViewsSearch record;
  TurnSearch turn;
  Board turnBoard(board);
  vector<Loc> locsBuf;
  vector<double> playSelectionValuesBuf;
  record.treeKept = searchRootViews(
    bot, board, hist, pla, views, playSettings, limitsKind == RootViewsLimits::SIDE_POSITION ? NULL : &limits,
    locsBuf, playSelectionValuesBuf, turn, turnBoard, &record);
  record.view = turn.view;
  record.loc = turn.loc;
  record.visits = turn.targets.unreducedNumVisits;
  return record;
}

//KL divergence of a win/loss/noresult distribution from the raw neural net value prediction, capped at 1.
static double valueSurpriseKL(double winValue, double lossValue, double noResultValue, const ReportedSearchValues& rawNNValues) {
  double valueSurprise = 0.0;
  if(winValue > 1e-100) valueSurprise += winValue * (log(winValue) - log(std::max((double)rawNNValues.winValue,1e-100)));
  if(lossValue > 1e-100) valueSurprise += lossValue * (log(lossValue) - log(std::max((double)rawNNValues.lossValue,1e-100)));
  if(noResultValue > 1e-100) valueSurprise += noResultValue * (log(noResultValue) - log(std::max((double)rawNNValues.noResultValue,1e-100)));

  //Just in case, guard against float imprecision
  if(valueSurprise < 0.0)
    valueSurprise = 0.0;
  //Cap value surprise at extreme value, to reduce the chance of a ridiculous weight on a move.
  return std::min(valueSurprise,1.0);
}

//Compute how surprising the value result at each turn was (KL divergence), relative to the raw neural net
//value prediction at that turn. By default the value result compared is the smoothed forward-looking game
//result, which depends on how the game actually continued and ended. If useSearchValueSurprise is true, it is
//instead the value result of that turn's own search, which depends only on information available at the time
//of the search, so that data weighting/selection based on it does not condition on the game's realized outcome.
//whiteValueTargetsByTurn should have one entry per turn plus a final entry for the game outcome.
static void computeValueSurpriseByTurn(
  vector<double>& valueSurpriseByTurn,
  const vector<ValueTargets>& whiteValueTargetsByTurn,
  const vector<ReportedSearchValues>& rawNNValues,
  double boardArea,  //KataGame fork: the look-ahead area (Board::lookaheadArea)
  bool useSearchValueSurprise
) {
  testAssert(whiteValueTargetsByTurn.size() == rawNNValues.size() + 1);
  valueSurpriseByTurn.resize(rawNNValues.size());

  if(useSearchValueSurprise) {
    for(int i = 0; i < (int)rawNNValues.size(); i++) {
      const ValueTargets& searchValues = whiteValueTargetsByTurn[i];
      valueSurpriseByTurn[i] = valueSurpriseKL(searchValues.win, searchValues.loss, searchValues.noResult, rawNNValues[i]);
    }
    return;
  }

  double nowFactor = 1.0/(1.0 + boardArea * 0.016);

  double winValue = whiteValueTargetsByTurn[whiteValueTargetsByTurn.size()-1].win;
  double lossValue = whiteValueTargetsByTurn[whiteValueTargetsByTurn.size()-1].loss;
  double noResultValue = whiteValueTargetsByTurn[whiteValueTargetsByTurn.size()-1].noResult;
  for(int i = (int)rawNNValues.size()-1; i >= 0; i--) {
    winValue = winValue + nowFactor * (whiteValueTargetsByTurn[i].win - winValue);
    lossValue = lossValue + nowFactor * (whiteValueTargetsByTurn[i].loss - lossValue);
    noResultValue = noResultValue + nowFactor * (whiteValueTargetsByTurn[i].noResult - noResultValue);

    valueSurpriseByTurn[i] = valueSurpriseKL(winValue, lossValue, noResultValue, rawNNValues[i]);
  }
}

//After a game finishes, select some of the positions that got only cheap searches, favoring positions whose
//cheap search was surprising, and redo them with full searches. Overwrites those turns' recorded targets and
//stats with those of the new full searches and raises their target weights to what a full-search turn would get,
//so that they get recorded as full-quality training positions. Does not affect the game itself in any way.
//KataGame fork (2026-10-29): whether the rows of the turn turnAfterStart of a finished game train: its mover's
//FinishedGameData::diversityTrains (in AZdb's self-play, AZdb::trains decides it). The turns that do not train have
//the weight 0, take no reanalysis and no excess surprise, so that KataGo's spread of a game's weight by surprise
//(policySurpriseDataWeight, valueSurpriseDataWeight) gives the game's weight to the turns that train. Their side
//positions are still searched, because a chain of side positions alternates its players, and the row writer leaves
//out their rows. Needs the game's endHist.
static bool turnTrains(const FinishedGameData* gameData, int turnAfterStart) {
  const Move& move = gameData->endHist.moveHistory[gameData->startHist.moveHistory.size() + turnAfterStart];
  return gameData->diversityTrains[Board::indexOfPlayer(move.pla)];
}

static void reanalyzeCheapSearchPositions(
  Search* botB, Search* botW,
  const PlaySettings& playSettings,
  const OtherGameProperties& otherGameProps,
  bool clearBotBeforeSearch,
  const vector<bool>& wasCheapSearchByTurn,
  const vector<double>& valueSurpriseByTurn,
  const vector<double>& historicalMctsWinLossValues,
  Rand& gameRand,
  const std::function<bool()>& shouldStop,
  const WaitableFlag* shouldPause,
  const std::function<void(int)>& maybeCheckForNewNNEval,
  vector<ReportedSearchValues>& rawNNValues,
  vector<Loc>& locsBuf, vector<double>& playSelectionValuesBuf,
  FinishedGameData* gameData
) {
  int numMoves = (int)gameData->targetWeightByTurn.size();
  testAssert((int)wasCheapSearchByTurn.size() == numMoves);
  testAssert((int)valueSurpriseByTurn.size() == numMoves);
  testAssert((int)gameData->policySurpriseByTurn.size() == numMoves);
  testAssert((int)gameData->reanalysisByTurn.size() == numMoves);

  vector<int> candidateTurns;
  for(int i = 0; i<numMoves; i++)
    if(wasCheapSearchByTurn[i] && turnTrains(gameData, i))  //KataGame fork (2026-10-29): AZdb's turns that train
      candidateTurns.push_back(i);
  if(candidateTurns.size() <= 0)
    return;

  //Binomial draw on the number of cheap search positions determines how many to reanalyze.
  int numToReanalyze = 0;
  for(size_t i = 0; i<candidateTurns.size(); i++)
    if(gameRand.nextBool(playSettings.reanalyzeProp))
      numToReanalyze += 1;
  if(numToReanalyze <= 0)
    return;

  //Sample that many turns without replacement, proportionally to how surprising the cheap search was.
  vector<double> relProbs(candidateTurns.size());
  for(size_t i = 0; i<candidateTurns.size(); i++) {
    int turn = candidateTurns[i];
    double surprise =
      playSettings.reanalyzePolicySurpriseWeight * gameData->policySurpriseByTurn[turn]
      + playSettings.reanalyzeValueSurpriseWeight * valueSurpriseByTurn[turn];
    relProbs[i] = pow(surprise, playSettings.reanalyzeSurpriseExponent);
  }
  vector<int> turnsToReanalyze;
  for(int k = 0; k<numToReanalyze; k++) {
    double probSum = 0.0;
    for(size_t i = 0; i<relProbs.size(); i++)
      probSum += relProbs[i];
    size_t chosen;
    if(probSum > 1e-30)
      chosen = gameRand.nextUInt(relProbs.data(),relProbs.size());
    else
      chosen = gameRand.nextUInt((uint32_t)relProbs.size());
    turnsToReanalyze.push_back(candidateTurns[chosen]);
    candidateTurns.erase(candidateTurns.begin()+chosen);
    relProbs.erase(relProbs.begin()+chosen);
  }
  std::sort(turnsToReanalyze.begin(),turnsToReanalyze.end());

  //Replay the game forward, redoing a full search at each selected turn.
  Board board = gameData->startBoard;
  BoardHistory hist = gameData->startHist;
  Player pla = gameData->startPla;
  int startTurnIdx = (int)gameData->startHist.moveHistory.size();

  size_t whichIdx = 0;
  for(int turnAfterStart = 0; turnAfterStart<numMoves && whichIdx < turnsToReanalyze.size(); turnAfterStart++) {
    if(turnAfterStart == turnsToReanalyze[whichIdx]) {
      whichIdx += 1;
      if(shouldPause != nullptr)
        shouldPause->waitUntilFalse();
      if(shouldStop != nullptr && shouldStop())
        break;

      Search* toMoveBot = pla == P_BLACK ? botB : botW;
      toMoveBot->setPosition(pla,board,hist);

      //Reproduce the search limits that this turn would have gotten if it had been a full-search turn,
      //including any reduceVisits and asymmetric playout adjustments, based on the mcts winloss values
      //of the turns leading up to this one.
      SearchLimitsThisMove limits = getSearchLimitsThisMove(
        toMoveBot, pla, playSettings, gameRand, historicalMctsWinLossValues, (size_t)turnAfterStart,
        clearBotBeforeSearch, otherGameProps, true, NULL
      );
      runBotWithLimits(toMoveBot, pla, playSettings, limits);

      //Record the original cheap search's surprise stats that drove the selection of this position, and its visits.
      ReanalysisData& reanalysisData = gameData->reanalysisByTurn[turnAfterStart];
      reanalysisData.wasReanalyzed = true;
      reanalysisData.usedOutcomeTargets = playSettings.reanalyzeUseOutcomeTargets;
      reanalysisData.selectionPolicySurprise = (float)gameData->policySurpriseByTurn[turnAfterStart];
      reanalysisData.selectionValueSurprise = (float)valueSurpriseByTurn[turnAfterStart];
      reanalysisData.originalNumVisits = gameData->policyTargetsByTurn[turnAfterStart].unreducedNumVisits;
      reanalysisData.numNeuralNetChangesSoFar = (int)gameData->changedNeuralNets.size();

      //Overwrite this turn's recorded targets and stats with those of the new full search.
      //Note: replacing this turn's entry in whiteValueTargetsByTurn means the winloss-variance-timing training
      //target of earlier turns will see cheap-vs-full estimator deltas at the boundaries of this turn that
      //aren't purely game variance. Deltas of similar scale already pervade that target from consecutive
      //cheap/full searches during play, and it is a tiny auxiliary target, so this is accepted.
      SearchTargetsThisTurn targets;
      extractSearchTargetsThisTurn(targets, toMoveBot, board, hist, pla, locsBuf, playSelectionValuesBuf);
      gameData->whiteValueTargetsByTurn[turnAfterStart] = targets.whiteValueTargets;
      gameData->whiteQValueTargetsByTurn[turnAfterStart] = targets.whiteQValueTargets;
      delete gameData->policyTargetsByTurn[turnAfterStart].policyTargets;
      gameData->policyTargetsByTurn[turnAfterStart].policyTargets = targets.policyTarget;
      gameData->policyTargetsByTurn[turnAfterStart].unreducedNumVisits = targets.unreducedNumVisits;
      gameData->nnRawStatsByTurn[turnAfterStart] = targets.nnRawStats;
      gameData->policySurpriseByTurn[turnAfterStart] = targets.policySurprise;
      gameData->policyEntropyByTurn[turnAfterStart] = targets.policyEntropy;
      gameData->searchEntropyByTurn[turnAfterStart] = targets.searchEntropy;
      rawNNValues[turnAfterStart] = targets.rawNNValues;
      gameData->targetWeightByTurn[turnAfterStart] = limits.targetWeight;

      testAssert(gameData->endHist.moveHistory.size() < 0x1FFFffff);
      maybeCheckForNewNNEval((int)gameData->endHist.moveHistory.size());
    }

    Move move = gameData->endHist.moveHistory[turnAfterStart + startTurnIdx];
    testAssert(move.pla == pla);
    testAssert(hist.isLegal(board,move.loc,move.pla));
    hist.makeBoardMoveAssumeLegal(board, move.loc, move.pla, NULL);
    pla = hist.presumedNextMovePla;  //Enclosure fork: two-edge turns
  }
}


//Run a game between two bots. It is OK if both bots are the same bot.
FinishedGameData* Play::runGame(
  const Board& startBoard, Player pla, const BoardHistory& startHist, ExtraBlackAndKomi extraBlackAndKomi,
  MatchPairer::BotSpec& botSpecB, MatchPairer::BotSpec& botSpecW,
  const string& searchRandSeed,
  bool doEndGameIfAllPassAlive, bool clearBotBeforeSearch,
  Logger& logger, bool logSearchInfo, bool logMoves,
  int maxMovesPerGame, const std::function<bool()>& shouldStop,
  const WaitableFlag* shouldPause,
  const PlaySettings& playSettings, const OtherGameProperties& otherGameProps,
  Rand& gameRand,
  const std::function<NNEvaluator*()>& checkForNewNNEval,
  const std::function<void(const Board&, const BoardHistory&, Player, Loc, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const Search*)>& onEachMove
) {
  Search* botB;
  Search* botW;
  if(botSpecB.botIdx == botSpecW.botIdx) {
    botB = new Search(botSpecB.baseParams, botSpecB.nnEval, &logger, searchRandSeed);
    botW = botB;
  }
  else {
    botB = new Search(botSpecB.baseParams, botSpecB.nnEval, &logger, searchRandSeed + "@B");
    botW = new Search(botSpecW.baseParams, botSpecW.nnEval, &logger, searchRandSeed + "@W");
  }

  FinishedGameData* gameData = runGame(
    startBoard, pla, startHist, extraBlackAndKomi,
    botSpecB, botSpecW,
    botB, botW,
    doEndGameIfAllPassAlive, clearBotBeforeSearch,
    logger, logSearchInfo, logMoves,
    maxMovesPerGame, shouldStop,
    shouldPause,
    playSettings, otherGameProps,
    gameRand,
    checkForNewNNEval,
    onEachMove
  );

  if(botW != botB)
    delete botW;
  delete botB;

  return gameData;
}

FinishedGameData* Play::runGame(
  const Board& startBoard, Player startPla, const BoardHistory& startHist, ExtraBlackAndKomi extraBlackAndKomi,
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
) {
  FinishedGameData* gameData = new FinishedGameData();

  Board board(startBoard);
  BoardHistory hist(startHist);
  //Game-level BoardHistoryModes, used for whole-game adjudication (endGameIfAllPassAlive,
  //final scoring) and training data targets: use each new-behavior mode only if BOTH
  //bots' searches will be using it. Each bot's Search still stamps its own resolved settings onto its
  //internal copy of the history, which may differ from this when the two bots' settings differ.
  {
    const BoardHistoryModes modesB = Search::resolveHistoryModes(botSpecB.baseParams, botSpecB.nnEval);
    const BoardHistoryModes modesW = Search::resolveHistoryModes(botSpecW.baseParams, botSpecW.nnEval);
    hist.setModes(BoardHistoryModes(
      modesB.alwaysComputePassAliveUnderSuicideRules && modesW.alwaysComputePassAliveUnderSuicideRules,
      modesB.excludeTerritoryAdjacentToAtari && modesW.excludeTerritoryAdjacentToAtari
    ));
  }
  Player pla = startPla;
  testAssert(!(extraBlackAndKomi.makeGameFair && extraBlackAndKomi.makeGameFairForEmptyBoard));
  testAssert(!(playSettings.forSelfPlay && !clearBotBeforeSearch));

  if(extraBlackAndKomi.makeGameFairForEmptyBoard) {
    Board b(startBoard.x_size,startBoard.y_size);
    Player makeFairPla = P_BLACK;
    if(playSettings.flipKomiProbWhenNoCompensate != 0.0 && gameRand.nextBool(playSettings.flipKomiProbWhenNoCompensate))
      makeFairPla = P_WHITE;
    //Use the game-level BoardHistoryModes for the komi-fairing evals too.
    //The empty board baseline is in the main phase even if the game starts in an encore phase.
    BoardHistory h(b,makeFairPla,startHist.rules,0,hist.modes);
    //Restore baseline on empty hist, adjust empty hist to fair, then apply to real history.
    PlayUtils::setKomiWithoutNoise(extraBlackAndKomi,h);
    //KataGame fork: without an even komi (adjustKomiToEven), the game keeps the komi that it drew.
    if(PlayUtils::adjustKomiToEven(botB,botW,b,h,makeFairPla,playSettings.compensateKomiVisits,otherGameProps,gameRand)) {
      extraBlackAndKomi.komiMean = h.rules.komi;
      PlayUtils::setKomiWithNoise(extraBlackAndKomi,hist,gameRand);
    }
  }
  if(extraBlackAndKomi.extraBlack > 0 && !hist.isGameFinished) {
    double extraBlackTemperature = playSettings.handicapTemperature;
    testAssert(extraBlackTemperature > 0.0 && extraBlackTemperature < 10.0);
    PlayUtils::playExtraBlack(botB,extraBlackAndKomi.extraBlack,board,hist,extraBlackTemperature,gameRand);
    testAssert(hist.moveHistory.size() == 0);
  }
  if(extraBlackAndKomi.makeGameFair) {
    //Restore baseline on hist, adjust hist to fair, then apply it with noise.
    //KataGame fork: without an even komi (adjustKomiToEven), the game keeps the komi that it drew.
    const float drawnKomi = hist.rules.komi;
    PlayUtils::setKomiWithoutNoise(extraBlackAndKomi,hist);
    if(PlayUtils::adjustKomiToEven(botB,botW,board,hist,pla,playSettings.compensateKomiVisits,otherGameProps,gameRand)) {
      extraBlackAndKomi.komiMean = hist.rules.komi;
      PlayUtils::setKomiWithNoise(extraBlackAndKomi,hist,gameRand);
    }
    else
      hist.setKomi(drawnKomi);
  }
  else if((extraBlackAndKomi.extraBlack > 0 || otherGameProps.isFork) &&
          playSettings.fancyKomiVarying &&
          gameRand.nextBool(extraBlackAndKomi.extraBlack > 0 ? 0.5 : 0.25)) {
    double origKomi = hist.rules.komi;
    //Restore baseline on hist, adjust hist to fair, then apply it with noise.
    PlayUtils::setKomiWithoutNoise(extraBlackAndKomi,hist);
    //KataGame fork: without an even komi (adjustKomiToEven), the game keeps the komi that it drew.
    if(PlayUtils::adjustKomiToEven(botB,botW,board,hist,pla,playSettings.compensateKomiVisits,otherGameProps,gameRand)) {
      double newKomi = hist.rules.komi;

      //Now, randomize between the old and new komi, with extra noise
      double randKomi = gameRand.nextDouble(min(origKomi,newKomi),max(origKomi,newKomi));
      randKomi += 0.75 * sqrt(board.x_size * board.y_size) * gameRand.nextGaussianTruncated(2.5);
      extraBlackAndKomi.komiMean = (float)randKomi;
      PlayUtils::setKomiWithNoise(extraBlackAndKomi,hist,gameRand);
    }
    else
      hist.setKomi((float)origKomi);
  }
  //Vary komi more when things are completely random to set a better prior for how komi affects evals
  if(playSettings.fancyKomiVarying &&
     botB->nnEvaluator->isNeuralNetLess() &&
     (botW == NULL || botW->nnEvaluator->isNeuralNetLess())) {
    double randKomi = hist.rules.komi + 1.5 * sqrt(board.x_size * board.y_size) * gameRand.nextGaussianTruncated(2.5);
    extraBlackAndKomi.komiMean = (float)randKomi;
    PlayUtils::setKomiWithNoise(extraBlackAndKomi,hist,gameRand);
  }

  //KataGame fork (2026-10-29): whether each player's rows train (MatchPairer::BotSpec::trains, AZdb::trains).
  gameData->diversityTrains[Board::indexOfPlayer(P_BLACK)] = botSpecB.trains;
  gameData->diversityTrains[Board::indexOfPlayer(P_WHITE)] = botSpecW.trains;
  gameData->bName = botSpecB.botName;
  gameData->wName = botSpecW.botName;
  gameData->bIdx = botSpecB.botIdx;
  gameData->wIdx = botSpecW.botIdx;
  //KataGame fork (2026-10-29): AZdb's member of each player, its search's (SearchParams::diversityMember), so that a
  //row's latent is the member whose search made its policy target. The rows' state stays the caller's.
  gameData->diversityMembers[Board::indexOfPlayer(P_BLACK)] = botSpecB.baseParams.diversityMember;
  gameData->diversityMembers[Board::indexOfPlayer(P_WHITE)] = botSpecW.baseParams.diversityMember;

  gameData->gameHash.hash0 = gameRand.nextUInt64();
  gameData->gameHash.hash1 = gameRand.nextUInt64();

  gameData->drawEquivalentWinsForWhite = botSpecB.baseParams.drawEquivalentWinsForWhite;
  gameData->playoutDoublingAdvantagePla = otherGameProps.playoutDoublingAdvantagePla;
  gameData->playoutDoublingAdvantage = otherGameProps.playoutDoublingAdvantage;

  gameData->numExtraBlack = extraBlackAndKomi.extraBlack;
  gameData->handicapForSgf = extraBlackAndKomi.extraBlack; //overwritten later
  gameData->mode = FinishedGameData::MODE_NORMAL;
  //Nonzero for start positions that specify an encore phase, and for forks of games that started in one.
  gameData->beganInEncorePhase = hist.initialEncorePhase;
  gameData->usedInitialPosition = 0;

  if(extraBlackAndKomi.extraBlack > 0)
    gameData->mode = FinishedGameData::MODE_HANDICAP;

  //Might get overwritten next as we also play sgfposes and such with asym mode!
  //So this is just a best efforts to make it more prominent for most of the asymmetric games.
  if(gameData->playoutDoublingAdvantage != 0)
    gameData->mode = FinishedGameData::MODE_ASYM;

  if(otherGameProps.isSgfPos)
    gameData->mode = FinishedGameData::MODE_SGFPOS;
  if(otherGameProps.isHintPos)
    gameData->mode = FinishedGameData::MODE_HINTPOS;

  if(otherGameProps.isHintFork)
    gameData->mode = FinishedGameData::MODE_HINTFORK;
  else if(otherGameProps.isFork)
    gameData->mode = FinishedGameData::MODE_FORK;

  //In selfplay, record all the policy maps and evals and such as well for training data
  bool recordFullData = playSettings.forSelfPlay;

  //NOTE: that checkForNewNNEval might also cause the old nnEval to be invalidated and freed. This is okay since the only
  //references we both hold on to and use are the ones inside the bots here, and we replace the ones in the botSpecs.
  //We should NOT ever store an nnEval separately from these.
  auto maybeCheckForNewNNEval = [&botB,&botW,&botSpecB,&botSpecW,&checkForNewNNEval,&gameRand,&gameData](int nextTurnIdx) {
    //Check if we got a new nnEval, with some probability.
    //Randomized and low-probability so as to reduce contention in checking, while still probably happening in a timely manner.
    //NOTE: swapping the nnEval mid-game re-resolves each bot's alwaysComputePassAliveUnderSuicideRules mode
    //(via Search::setNNEval), but the game-level hist deliberately KEEPS the mode stamped at the start of the
    //game - re-adjudicating a game under a different mode than it started with would be worse than letting
    //the searches briefly disagree with the game-level adjudication for the remainder of this one game.
    if(checkForNewNNEval != nullptr && gameRand.nextBool(0.1)) {
      NNEvaluator* newNNEval = checkForNewNNEval();
      if(newNNEval != NULL) {
        botB->setNNEval(newNNEval);
        if(botW != botB)
          botW->setNNEval(newNNEval);
        botSpecB.nnEval = newNNEval;
        botSpecW.nnEval = newNNEval;
        gameData->changedNeuralNets.emplace_back(new ChangedNeuralNet(newNNEval->getModelName(),nextTurnIdx));
      }
    }
  };

  if(playSettings.initGamesWithPolicy && otherGameProps.allowPolicyInit && !hist.isGameFinished) {
    double proportionOfBoardArea = otherGameProps.isSgfPos ? playSettings.startPosesPolicyInitAreaProp : playSettings.policyInitAreaProp;
    if(proportionOfBoardArea > 0) {
      //Perform the initialization using a different noised komi, to get a bit of opening policy mixing across komi
      {
        float oldKomi = hist.rules.komi;
        PlayUtils::setKomiWithNoise(extraBlackAndKomi,hist,gameRand);
        double policyInitGammaShape = playSettings.policyInitGammaShape;
        double temperature = playSettings.policyInitAreaTemperature;
        testAssert(temperature > 0.0 && temperature < 10.0);
        PlayUtils::initializeGameUsingPolicy(botB, botW, board, hist, pla, gameRand, doEndGameIfAllPassAlive, proportionOfBoardArea, policyInitGammaShape, temperature);
        hist.setKomi(oldKomi);
      }
      bool shouldCompensate =
        playSettings.compensateAfterPolicyInitProb > 0.0 && gameRand.nextBool(playSettings.compensateAfterPolicyInitProb);
      if(gameData->mode != FinishedGameData::MODE_NORMAL)
        shouldCompensate = extraBlackAndKomi.makeGameFair;
      //KataGame fork: without an even komi (adjustKomiToEven), the game keeps its komi.
      if(shouldCompensate &&
         PlayUtils::adjustKomiToEven(botB,botW,board,hist,pla,playSettings.compensateKomiVisits,otherGameProps,gameRand)) {
        extraBlackAndKomi.komiMean = hist.rules.komi;
        PlayUtils::setKomiWithNoise(extraBlackAndKomi,hist,gameRand);
      }
    }
  }

  //Make sure there's some minimum tiny amount of data about how the encore phases work
  if(
    playSettings.forSelfPlay &&
    !otherGameProps.isHintPos &&
    !otherGameProps.isExactStart &&
    hist.rules.scoringRule == Rules::SCORING_TERRITORY &&
    hist.encorePhase == 0 &&
    gameRand.nextBool(0.04) &&
    !hist.isGameFinished
  ) {
    //Play out to go a quite a bit later in the game.
    double proportionOfBoardArea = 0.25;
    double policyInitGammaShape = 1.0 * 0.8 + playSettings.policyInitGammaShape * 0.2;
    double temperature = 2.0/3.0;
    PlayUtils::initializeGameUsingPolicy(botB, botW, board, hist, pla, gameRand, doEndGameIfAllPassAlive, proportionOfBoardArea, policyInitGammaShape, temperature);

    if(!hist.isGameFinished) {
      //Even out the game
      //KataGame fork: without an even komi (adjustKomiToEven), the game keeps its komi.
      if(PlayUtils::adjustKomiToEven(botB, botW, board, hist, pla, playSettings.compensateKomiVisits, otherGameProps, gameRand)) {
        extraBlackAndKomi.komiMean = hist.rules.komi;
        PlayUtils::setKomiWithNoise(extraBlackAndKomi,hist,gameRand);
      }

      //Randomly set to one of the encore phases
      //Since we played out the game a bunch we should get a good mix of stones that were present or not present at the start
      //of the second encore phase if we're going into the second.
      int encorePhase = gameRand.nextInt(1,2);
      board.clearSimpleKoLoc();
      hist.clear(board,pla,hist.rules,encorePhase);

      gameData->mode = FinishedGameData::MODE_CLEANUP_TRAINING;
      gameData->beganInEncorePhase = encorePhase;
      gameData->usedInitialPosition = 0;
    }
  }

  //Set in the starting board and history to gameData and both bots
  gameData->startBoard = board;
  gameData->startHist = hist;
  gameData->startPla = pla;

  botB->setPosition(pla,board,hist);
  if(botB != botW)
    botW->setPosition(pla,board,hist);

  vector<Loc> locsBuf;
  vector<double> playSelectionValuesBuf;

  vector<SidePosition*> sidePositionsToSearch;

  vector<double> historicalMctsWinLossValues;
  vector<double> historicalMctsLeads;
  vector<double> historicalMctsScoreStdevs;
  vector<ReportedSearchValues> rawNNValues;
  vector<bool> wasCheapSearchByTurn;
  //KataGame fork: the last action's search limits, for an action that continues its move (cheapSearchPerMove) or is
  //in its turn (cheapSearchPerTurn).
  SearchLimitsThisMove lastLimits = SearchLimitsThisMove();

  //KataGame fork (abscls-il4e.11): self-play's search of the root's views (PlaySettings::rootViews). The moves before
  //the loop are in the rules' view. botHist is the bots' history once a move in a view has started it again (after
  //such a move, botHistRestarted), as a search replays its history from its start: until then the game's history.
  if(playSettings.rootViews) {
    if(!recordFullData)
      throw StringError("rootViews is a setting of self-play");
    if(playSettings.recordTreePositions || onEachMove != nullptr)
      throw StringError("rootViews does not combine with recordTreePositions or a callback of each move");
    gameData->moveViews.assign(hist.moveHistory.size(), string());
  }
  BoardHistory botHist;
  bool botHistRestarted = false;

  ClockTimer timer;

  //Main play loop
  for(int i = 0; i<maxMovesPerGame; i++) {
    if(doEndGameIfAllPassAlive)
      hist.endGameIfAllPassAlive(board);
    if(hist.isGameFinished)
      break;
    if(shouldPause != nullptr)
      shouldPause->waitUntilFalse();
    if(shouldStop != nullptr && shouldStop())
      break;

    Search* toMoveBot = pla == P_BLACK ? botB : botW;
    if(playSettings.dynamicSelfKomiBonusMin != 0.0 || playSettings.dynamicSelfKomiBonusMax != 0.0) {
      //This might NOT work with selfplay data recording, we'd need to check on stuff like lead and such that
      //it doesn't get fiddled with. For now, use only for match
      if(botB == botW || recordFullData)
        throw StringError("Dynamic komi for matches only right now");
      double plaFactor = pla == P_BLACK ? -1 : 1;
      double currentKomiBonus = plaFactor * (toMoveBot->rootHistory.rules.komi - hist.rules.komi);
      if(historicalMctsWinLossValues.size() >= 2) {
        double prevWinLoss = plaFactor * historicalMctsWinLossValues[historicalMctsWinLossValues.size()-2];
        if(prevWinLoss < playSettings.dynamicSelfKomiWinLossMin)
          currentKomiBonus += 0.5;
        if(prevWinLoss > playSettings.dynamicSelfKomiWinLossMax)
          currentKomiBonus -= 0.5;
      }
      if(currentKomiBonus < playSettings.dynamicSelfKomiBonusMin)
        currentKomiBonus = playSettings.dynamicSelfKomiBonusMin;
      if(currentKomiBonus > playSettings.dynamicSelfKomiBonusMax)
        currentKomiBonus = playSettings.dynamicSelfKomiBonusMax;
      toMoveBot->setKomiIfNew((float)(plaFactor * currentKomiBonus + hist.rules.komi));
    }

    //KataGame fork (cheapSearchPerMove, cheapSearchPerTurn): an action that continues the last action's move, or one
    //in the last action's turn (the same player moves again), takes its limits. The loop's first action draws its own,
    //even when the moves before the loop (policy init, a fork) left a move or a turn to continue.
    const bool takesLastLimits =
      i > 0 && ((playSettings.cheapSearchPerMove && GameInterface::continuesMove<GameRules>(board.pos)) ||
                (playSettings.cheapSearchPerTurn && hist.moveHistory.back().pla == pla));
    SearchLimitsThisMove limits = getSearchLimitsThisMove(
      toMoveBot, pla, playSettings, gameRand, historicalMctsWinLossValues, historicalMctsWinLossValues.size(),
      clearBotBeforeSearch, otherGameProps, false, takesLastLimits ? &lastLimits : NULL
    );
    lastLimits = limits;
    //KataGame fork (abscls-il4e.11): with the root's views, the cover of the position. The rules' view alone gives the
    //usual search. Else searchRootViews searches the position in the cover's views, and the turn records the search
    //that gave the move (turn): its view (turn.view, the view of the move, of the turn's policy target and of its row)
    //and its root (viewBoard), from the bots' history (searchHist). treeKept: whether toMoveBot holds its tree.
    const BoardHistory& searchHist = botHistRestarted ? botHist : hist;
    //KataGame fork (abscls-ump8): the hint's turn (a hint position, limits.hintLoc) searches its root in the hint's
    //view alone, with the hint's limits, as KataGo searches a hint once: the rules' view, as the usual search, or the
    //view of the hint's action (OtherGameProperties::hintView), which only the search of the root's views can play.
    const bool hintTurn = limits.hintLoc != Board::NULL_LOC;
    if(hintTurn && !otherGameProps.hintView.empty() && !playSettings.rootViews)
      throw StringError("a hint in a view of its own needs self-play's search of the root's views (rootViews)");
    const vector<string> views = !hintTurn ? searchedViews(playSettings, board)
      : otherGameProps.hintView.empty() ? vector<string>() : vector<string>{otherGameProps.hintView};
    const bool viewsSearch = !views.empty();
    TurnSearch turn;
    std::unique_ptr<Board> viewBoard;
    bool treeKept = true;
    Loc loc;
    const double t0 = playSettings.recordTimePerMove ? timer.getSeconds() : 0.0;
    if(!viewsSearch)
      loc = runBotWithLimits(toMoveBot, pla, playSettings, limits);
    else {
      viewBoard.reset(new Board(board));
      treeKept = searchRootViews(
        toMoveBot, board, searchHist, pla, views, playSettings, &limits, locsBuf, playSelectionValuesBuf, turn,
        *viewBoard, NULL);
      loc = turn.loc;
      //KataGame fork (abscls-lne9): the searches with more views, for self-play's log.
      if(views.size() > 1)
        (limits.isCheapSearch ? gameData->numCheapSearchesMoreViews : gameData->numFullSearchesMoreViews)++;
    }
    if(playSettings.recordTimePerMove) {
      double t1 = timer.getSeconds();
      if(pla == P_BLACK)
        gameData->bTimeUsed += t1-t0;
      else
        gameData->wTimeUsed += t1-t0;
    }
    const Board& turnBoard = viewBoard != nullptr ? *viewBoard : board;

    if(pla == P_BLACK)
      gameData->bMoveCount += 1;
    else
      gameData->wMoveCount += 1;

    if(loc == Board::NULL_LOC || (viewsSearch ? !hist.isLegal(turnBoard,loc,pla) : !toMoveBot->isLegalStrict(loc,pla)))
      failIllegalMove(toMoveBot,logger,turnBoard,loc);
    if(logSearchInfo && treeKept)
      logSearch(toMoveBot,logger,loc,otherGameProps,playSettings.logSearchTreeOptions);
    if(logMoves)
      logger.write("Move " + Global::uint64ToString(hist.moveHistory.size()) + " made: " +
                   Location::toString(loc,board) + (turn.view.empty() ? "" : "/" + turn.view));

    if(!recordFullData) {
      ValueTargets whiteValueTargets;
      extractValueTargets(whiteValueTargets, toMoveBot, toMoveBot->rootNode);
      gameData->whiteValueTargetsByTurn.push_back(whiteValueTargets);
      QValueTargets whiteQValueTargets;
      extractQValueTargets(whiteQValueTargets.targets, toMoveBot, toMoveBot->rootNode);
      gameData->whiteQValueTargetsByTurn.push_back(whiteQValueTargets);
      //Go ahead and record this anyways with just the visits, as a bit of a hack so that the sgf output can also write the number of visits.
      int64_t unreducedNumVisits = toMoveBot->getRootVisits();
      gameData->policyTargetsByTurn.emplace_back(nullptr,unreducedNumVisits);
    }
    else {
      //KataGame fork (abscls-il4e.11): the turn's records from the search that gave its move (TurnSearch), taken here
      //for the usual search, as they were read from toMoveBot.
      if(!viewsSearch)
        takeTurnSearch(
          turn, toMoveBot, board, searchHist, pla, loc, playSettings, false, locsBuf, playSelectionValuesBuf);
      //KataGame fork (abscls-ump8): the hint's turn in the log (hintTurnText). Its search is the turn's, and the bot
      //holds its tree (one view).
      if(hintTurn)
        logger.write(hintTurnText(toMoveBot, otherGameProps.hintLoc, loc, turn, turnBoard, hist.moveHistory.size()));
      SearchTargetsThisTurn& targets = turn.targets;
      gameData->whiteValueTargetsByTurn.push_back(targets.whiteValueTargets);
      gameData->whiteQValueTargetsByTurn.push_back(targets.whiteQValueTargets);
      gameData->policyTargetsByTurn.emplace_back(targets.policyTarget,targets.unreducedNumVisits);
      targets.policyTarget = NULL;  //gameData owns it now
      gameData->nnRawStatsByTurn.push_back(targets.nnRawStats);
      gameData->policySurpriseByTurn.push_back(targets.policySurprise);
      gameData->policyEntropyByTurn.push_back(targets.policyEntropy);
      gameData->searchEntropyByTurn.push_back(targets.searchEntropy);
      rawNNValues.push_back(targets.rawNNValues);

      //KataGame fork (2026-10-29): a turn of a player whose rows do not train (AZdb) has the weight 0, so that the
      //game's weight is spread over the training players' turns only (turnTrains).
      gameData->targetWeightByTurn.push_back(
        gameData->diversityTrains[Board::indexOfPlayer(pla)] ? limits.targetWeight : 0.0f);
      gameData->reanalysisByTurn.emplace_back();
      wasCheapSearchByTurn.push_back(limits.isCheapSearch);

      //Enclosure fork (owner, 2026-10-04): RGSC's per-turn records (program/rgsc.h), for every move, full or cheap.
      gameData->selectedWhiteWinLossByTurn.push_back(turn.selectedWhiteWinLoss);
      //KataGame fork (2026-10-27): whether the action continues the move of the action before it, for RGSC's regret
      //by kind of action.
      gameData->continuesMoveByTurn.push_back(GameInterface::continuesMove<GameRules>(board.pos));
      {
        //KataGame fork (abscls-il4e.11): the root of the search that gave the move (TurnSearch).
        const NNOutput* rootOutput = turn.rootOutput;
        gameData->regretRankingByTurn.push_back(
          rootOutput != NULL && rootOutput->hasRegret ? rootOutput->regretRanking : std::numeric_limits<float>::quiet_NaN());
        //Enclosure fork (2026-10-11): the swing source's ranking, the same way.
        gameData->swingRankingByTurn.push_back(
          rootOutput != NULL && rootOutput->hasSwing ? rootOutput->swingRanking : std::numeric_limits<float>::quiet_NaN());
        //KataGame fork (2026-10-29): AZdb's outputs A and B at the root, which the targets of the intrinsic value head
        //read where their span ends (TrainingDataWriter::writeGame, the rows of the inputs version 14).
        const bool intrinsic = rootOutput != NULL && rootOutput->hasIntrinsic;
        gameData->intrinsicAByTurn.push_back(intrinsic ? rootOutput->intrinsicA : std::numeric_limits<float>::quiet_NaN());
        gameData->intrinsicBByTurn.push_back(intrinsic ? rootOutput->intrinsicB : std::numeric_limits<float>::quiet_NaN());
      }

      //Occasionally fork off some positions to evaluate
      //KataGame fork (abscls-il4e.11): from the root of the turn's search, in its view. The fork's move ends the view,
      //and a move in a view starts the side position's history again, as the bots' (searchHist).
      Loc sidePositionForkLoc = Board::NULL_LOC;
      if(playSettings.sidePositionProb > 0.0 && gameRand.nextBool(playSettings.sidePositionProb)) {
        const NNOutput* nnOutput = turn.rootOutput;
        testAssert(nnOutput != NULL);
        Loc banMove = loc;
        sidePositionForkLoc = chooseRandomForkingMove(nnOutput, turnBoard, searchHist, pla, gameRand, banMove);
        if(sidePositionForkLoc != Board::NULL_LOC) {
          SidePosition* sp = new SidePosition(turnBoard,searchHist,pla,(int)gameData->changedNeuralNets.size());
          sp->hist.makeBoardMoveAssumeLegal(sp->board,sidePositionForkLoc,sp->pla,NULL);
          sp->pla = sp->hist.presumedNextMovePla;  //Enclosure fork: two-edge turns
          if(!turn.view.empty() && !sp->hist.isGameFinished)
            RootViews::restartHistory(sp->board, sp->hist);
          if(sp->hist.isGameFinished) delete sp;
          else sidePositionsToSearch.push_back(sp);
        }
      }

      //If enabled, also record subtree positions from the search as training positions
      if(playSettings.recordTreePositions && playSettings.recordTreeTargetWeight > 0.0f) {
        if(playSettings.recordTreeTargetWeight > 1.0f)
          throw StringError("playSettings.recordTreeTargetWeight > 1.0f");

        recordTreePositions(
          gameData,
          board,hist,pla,
          toMoveBot,
          playSettings.recordTreeThreshold,playSettings.recordTreeTargetWeight,
          (int)gameData->changedNeuralNets.size(),
          locsBuf,playSelectionValuesBuf,
          loc,sidePositionForkLoc
        );
      }
    }

    if(playSettings.allowResignation || playSettings.reduceVisits) {
      ReportedSearchValues values = recordFullData ? turn.rootValues : toMoveBot->getRootValuesRequireSuccess();
      historicalMctsWinLossValues.push_back(values.winLossValue);
      historicalMctsLeads.push_back(values.lead);
      historicalMctsScoreStdevs.push_back(values.expectedScoreStdev);
    }

    if(onEachMove != nullptr)
      onEachMove(board,hist,pla,loc,historicalMctsWinLossValues,historicalMctsLeads,historicalMctsScoreStdevs,toMoveBot);

    //KataGame fork (abscls-il4e.11): the bots' history after the move. A move in a view (turn.view) names its action in
    //that view, which a replay of the history from its start would read in the rules' view (the search's graph hash,
    //GraphHash::getGraphHashFromScratch), so the history starts again after it (RootViews::restartHistory), as GTP's.
    //The game's history keeps every move, and the game the view of each (moveViews).
    if(playSettings.rootViews && (botHistRestarted || !turn.view.empty())) {
      if(!botHistRestarted) {
        botHist = hist;
        botHistRestarted = true;
      }
      Board after(turnBoard);
      botHist.makeBoardMoveAssumeLegal(after,loc,pla,NULL);
      if(!turn.view.empty() && !botHist.isGameFinished)
        RootViews::restartHistory(after, botHist);
    }

    if(!viewsSearch) {
      //Finally, make the move on the bots
      bool suc;
      suc = botB->makeMove(loc,pla);
      testAssert(suc);
      if(botB != botW) {
        suc = botW->makeMove(loc,pla);
        testAssert(suc);
      }

      //And make the move on our copy of the board
      testAssert(hist.isLegal(board,loc,pla));
      hist.makeBoardMoveAssumeLegal(board,loc,pla,NULL);
    }
    else {
      //KataGame fork (abscls-il4e.11): the move on the game's board in the view of the turn's search, then on the bots.
      //toMoveBot, when it holds the turn's search, keeps the move's subtree (makeMove) and starts its history again
      //after a move in a view, as botHist. Another bot whose position is the game's takes a move of the rules' view.
      //Each other bot takes the bots' position after the move (setPosition).
      board = turnBoard;
      testAssert(hist.isLegal(board,loc,pla));
      hist.makeBoardMoveAssumeLegal(board,loc,pla,NULL);
      const BoardHistory& nextHist = botHistRestarted ? botHist : hist;
      vector<Search*> bots = {botB};
      if(botW != botB)
        bots.push_back(botW);
      for(Search* bot : bots) {
        if(bot == toMoveBot && treeKept) {
          const bool suc = bot->makeMove(loc,pla);
          testAssert(suc);
          if(!turn.view.empty() && !bot->rootHistory.isGameFinished) {
            RootViews::restartHistory(bot->rootBoard, bot->rootHistory);
            bot->rootKoHashTable->recompute(bot->rootHistory);
          }
        }
        else if(bot != toMoveBot && turn.view.empty()) {
          const bool suc = bot->makeMove(loc,pla);
          testAssert(suc);
        }
        else
          bot->setPosition(nextHist.presumedNextMovePla, board, nextHist);
      }
    }
    if(playSettings.rootViews)
      gameData->moveViews.push_back(turn.view);

    //Check for resignation
    if(playSettings.allowResignation && historicalMctsWinLossValues.size() >= playSettings.resignConsecTurns) {
      //Play at least some moves no matter what
      int minTurnForResignation = 1 + (int)(Board::GAME_LENGTH_AREA / 5);  //Enclosure fork: by game length
      if(i >= minTurnForResignation) {
        if(playSettings.resignThreshold > 0 || std::isnan(playSettings.resignThreshold))
          throw StringError("playSettings.resignThreshold > 0 || std::isnan(playSettings.resignThreshold)");

        bool shouldResign = true;
        for(int j = 0; j<playSettings.resignConsecTurns; j++) {
          double winLossValue = historicalMctsWinLossValues[historicalMctsWinLossValues.size()-j-1];
          Player resignPlayerThisTurn = C_EMPTY;
          if(winLossValue < playSettings.resignThreshold)
            resignPlayerThisTurn = P_WHITE;
          else if(winLossValue > -playSettings.resignThreshold)
            resignPlayerThisTurn = P_BLACK;

          if(resignPlayerThisTurn != pla) {
            shouldResign = false;
            break;
          }
        }

        if(shouldResign)
          hist.setWinnerByResignation(getOpp(pla));
      }
    }

    testAssert(hist.moveHistory.size() < 0x1FFFffff);
    int nextTurnIdx = (int)hist.moveHistory.size();
    maybeCheckForNewNNEval(nextTurnIdx);

    pla = hist.presumedNextMovePla;  //Enclosure fork: two-edge turns
  }

  gameData->endHist = hist;
  if(hist.isGameFinished)
    gameData->hitTurnLimit = false;
  else
    gameData->hitTurnLimit = true;

  // In self-play or match play, it should ALWAYS be the case that the entire game history is legal.
  if(hist.numConsecValidTurnsThisGame != hist.moveHistory.size()) {
    ostringstream sout;
    sout << "Selfplay got history with not entire game legal!?!" << "\n";
    sout << "hist.numConsecValidTurnsThisGame " << hist.numConsecValidTurnsThisGame << "\n";
    sout << "hist.moveHistory.size() " << hist.moveHistory.size() << "\n";
    hist.printBasicInfo(sout,board);
    hist.printDebugInfo(sout,board);
    logger.write(sout.str());
    cerr << sout.str() << endl;
    testAssert(false);
  }

  {
    BoardHistory histCopy(hist);
    //Always use true for computing the handicap value that goes into an sgf
    histCopy.setAssumeMultipleStartingBlackMovesAreHandicap(true);
    gameData->handicapForSgf = histCopy.computeNumHandicapStones();
  }

  if(recordFullData) {
    if(hist.isResignation)
      throw StringError("Recording full data currently incompatible with resignation");

    ValueTargets finalValueTargets;

    testAssert(gameData->finalFullArea == NULL);
    testAssert(gameData->finalOwnership == NULL);
    testAssert(gameData->finalSekiAreas == NULL);
    gameData->finalFullArea = new Color[Board::MAX_ARR_SIZE];
    gameData->finalOwnership = new Color[Board::MAX_ARR_SIZE];
    gameData->finalSekiAreas = new bool[Board::MAX_ARR_SIZE];

    if(hist.isGameFinished && hist.isNoResult) {
      finalValueTargets.win = 0.0f;
      finalValueTargets.loss = 0.0f;
      finalValueTargets.noResult = 1.0f;
      finalValueTargets.score = 0.0f;

      //Fill with empty so that we use "nobody owns anything" as the training target.
      //Although in practice actually the training normally weights by having a result or not, so it doesn't matter what we fill.
      std::fill(gameData->finalFullArea,gameData->finalFullArea+Board::MAX_ARR_SIZE,C_EMPTY);
      std::fill(gameData->finalOwnership,gameData->finalOwnership+Board::MAX_ARR_SIZE,C_EMPTY);
      std::fill(gameData->finalSekiAreas,gameData->finalSekiAreas+Board::MAX_ARR_SIZE,false);
    }
    else {
      //Relying on this to be idempotent, so that we can get the final territory map
      //We also do want to call this here to force-end the game if we crossed a move limit.
      hist.endAndScoreGameNow(board,gameData->finalOwnership);

      finalValueTargets.win = (float)ScoreValue::whiteWinsOfWinner(hist.winner, gameData->drawEquivalentWinsForWhite);
      finalValueTargets.loss = 1.0f - finalValueTargets.win;
      finalValueTargets.noResult = 0.0f;
      finalValueTargets.score = (float)ScoreValue::whiteScoreDrawAdjust(hist.finalWhiteMinusBlackScore,gameData->drawEquivalentWinsForWhite,hist);
      finalValueTargets.hasLead = true;
      finalValueTargets.lead = finalValueTargets.score;

      //Fill full and seki areas
      {
        board.calculateArea(gameData->finalFullArea, true, true, true, hist.suicideLegalForPassAlive());

        Color* independentLifeArea = new Color[Board::MAX_ARR_SIZE];
        int whiteMinusBlackIndependentLifeRegionCount;
        board.calculateIndependentLifeArea(independentLifeArea,whiteMinusBlackIndependentLifeRegionCount, false, false, hist.modes.excludeTerritoryAdjacentToAtari, hist.suicideLegalForPassAlive());
        for(int i = 0; i<Board::MAX_ARR_SIZE; i++) {
          if(independentLifeArea[i] == C_EMPTY && (gameData->finalFullArea[i] == C_BLACK || gameData->finalFullArea[i] == C_WHITE))
            gameData->finalSekiAreas[i] = true;
          else
            gameData->finalSekiAreas[i] = false;
        }
        delete[] independentLifeArea;
      }
    }
    gameData->whiteValueTargetsByTurn.push_back(finalValueTargets);

    //If we had a hintloc, then don't trust the first value, it will be corrupted a bit by the forced playouts.
    //Just copy the next turn's value.
    if(otherGameProps.hintLoc != Board::NULL_LOC) {
      gameData->whiteValueTargetsByTurn[0] = gameData->whiteValueTargetsByTurn[std::min((size_t)1,gameData->whiteValueTargetsByTurn.size()-1)];
    }

    testAssert(gameData->finalWhiteScoring == NULL);
    gameData->finalWhiteScoring = new float[Board::MAX_ARR_SIZE];
    NNInputs::fillScoring(board,gameData->finalOwnership,hist.rules.taxRule == Rules::TAX_ALL,gameData->finalWhiteScoring);

    gameData->hasFullData = true;

    testAssert(gameData->whiteValueTargetsByTurn.size() == gameData->targetWeightByTurn.size() + 1);
    testAssert(rawNNValues.size() == gameData->targetWeightByTurn.size());

    vector<double> valueSurpriseByTurn;
    computeValueSurpriseByTurn(
      valueSurpriseByTurn, gameData->whiteValueTargetsByTurn, rawNNValues, board.lookaheadArea(),  //KataGame fork: a look-ahead horizon, on the game's look-ahead area (Board::TIME_SCALE)
      playSettings.useSearchValueSurprise
    );

    //After the game, select some of the positions that got only cheap searches and redo them with full searches,
    //so that they get recorded as full training positions. This happens entirely after the game so it cannot
    //affect the game's moves or outcome in any way.
    if(playSettings.useReanalyze && playSettings.reanalyzeProp > 0.0) {
      reanalyzeCheapSearchPositions(
        botB, botW, playSettings, otherGameProps, clearBotBeforeSearch,
        wasCheapSearchByTurn, valueSurpriseByTurn, historicalMctsWinLossValues,
        gameRand, shouldStop, shouldPause, maybeCheckForNewNNEval,
        rawNNValues, locsBuf, playSelectionValuesBuf,
        gameData
      );
      //If we had a hintloc, refresh the copy of turn 1's value into turn 0 made above, in case turn 1 was
      //reanalyzed and its value was updated.
      if(otherGameProps.hintLoc != Board::NULL_LOC) {
        gameData->whiteValueTargetsByTurn[0] = gameData->whiteValueTargetsByTurn[std::min((size_t)1,gameData->whiteValueTargetsByTurn.size()-1)];
      }

      //Reanalysis overwrote the searched values at the reanalyzed turns, which feed into the value targets and
      //the value surprise of every turn at or before them (of just those turns themselves, for search value
      //surprise), so recompute.
      computeValueSurpriseByTurn(
        valueSurpriseByTurn, gameData->whiteValueTargetsByTurn, rawNNValues, board.lookaheadArea(),  //KataGame fork: a look-ahead horizon, on the game's look-ahead area (Board::TIME_SCALE)
        playSettings.useSearchValueSurprise
      );

      if(logSearchInfo || logMoves) {
        int numCheapSearchTurns = 0;
        for(size_t i = 0; i<wasCheapSearchByTurn.size(); i++)
          numCheapSearchTurns += wasCheapSearchByTurn[i] ? 1 : 0;
        int numReanalyzedTurns = 0;
        for(size_t i = 0; i<gameData->reanalysisByTurn.size(); i++)
          numReanalyzedTurns += gameData->reanalysisByTurn[i].wasReanalyzed ? 1 : 0;
        logger.write(
          "Reanalyzed " + Global::intToString(numReanalyzedTurns) + " of " +
          Global::intToString(numCheapSearchTurns) + " cheap-search positions for training data"
        );
      }
    }

    //Record for statistical purposes (e.g. the selfplaysurprisedump command)
    gameData->valueSurpriseByTurn = valueSurpriseByTurn;
    gameData->wasCheapSearchByTurn = wasCheapSearchByTurn;

    //Compute desired expectation with which to write main game rows
    if(playSettings.policySurpriseDataWeight > 0 || playSettings.valueSurpriseDataWeight > 0) {
      size_t numWeights = gameData->targetWeightByTurn.size();
      testAssert(numWeights == gameData->policySurpriseByTurn.size());

      double sumWeights = 0.0;
      double sumPolicySurpriseWeighted = 0.0;
      double sumValueSurpriseWeighted = 0.0;
      for(size_t i = 0; i < numWeights; i++) {
        float targetWeight = gameData->targetWeightByTurn[i];
        testAssert(targetWeight >= 0.0 && targetWeight <= 1.0);
        sumWeights += targetWeight;
        double policySurprise = gameData->policySurpriseByTurn[i];
        testAssert(policySurprise >= 0.0);
        double valueSurprise = valueSurpriseByTurn[i];
        testAssert(valueSurprise >= 0.0);
        sumPolicySurpriseWeighted += policySurprise * targetWeight;
        sumValueSurpriseWeighted += valueSurprise * targetWeight;
      }

      if(sumWeights >= 1) {
        double averagePolicySurpriseWeighted = sumPolicySurpriseWeighted / sumWeights;
        double averageValueSurpriseWeighted = sumValueSurpriseWeighted / sumWeights;

        //It's possible that we have very little value surprise, such as if the game was initialized lopsided and never again changed
        //from that and the expected player won. So if the total value surprise on targetWeighted turns is too small, then also don't
        //do much valueSurpriseDataWeight, since it would be basically dividing by almost zero, in potentially weird ways.
        double valueSurpriseDataWeight = playSettings.valueSurpriseDataWeight;
        if(averageValueSurpriseWeighted < 0.010) { //0.010 logits on average, pretty arbitrary, mainly just intended limit to extreme cases.
          valueSurpriseDataWeight *= averageValueSurpriseWeighted / 0.010;
        }

        //We also include some rows from non-full searches, if despite the shallow search
        //they were quite surprising to the policy. When using reanalyze, reanalysis of the most surprising
        //cheap searches replaces this behavior for cheap searches that were not reanalyzed, so for those the
        //excess surprise term is turned off. It still applies to all other reduced-weight rows - rows whose
        //visits and weight were reduced due to extreme winrates, including reanalyzed rows reduced that way
        //(judged on the reanalysis search's own policy surprise).
        double thresholdToIncludeReduced = averagePolicySurpriseWeighted * 1.5;
        auto policySurprisePropValueOfTurn = [&](int i) {
          float targetWeight = gameData->targetWeightByTurn[i];
          double policySurprise = gameData->policySurpriseByTurn[i];
          //KataGame fork (2026-10-29): a turn whose rows do not train (AZdb, turnTrains) takes no excess surprise.
          bool excludeExcessSurprise =
            (playSettings.useReanalyze && wasCheapSearchByTurn[i] && !gameData->reanalysisByTurn[i].wasReanalyzed) ||
            !turnTrains(gameData, i);
          double excessSurprise = excludeExcessSurprise ? 0.0 : std::max(0.0,policySurprise-thresholdToIncludeReduced);
          return targetWeight * policySurprise + (1-targetWeight) * excessSurprise;
        };
        auto valueSurprisePropValueOfTurn = [&](int i) {
          float targetWeight = gameData->targetWeightByTurn[i];
          double valueSurprise = valueSurpriseByTurn[i];
          return targetWeight * valueSurprise;
        };

        //Part of the weight will be proportional to surprisePropValue which is just policySurprise on normal rows
        //and the excess policySurprise beyond threshold on shallow searches.
        //First pass - we sum up the surpriseValue.
        double sumPolicySurprisePropValue = 0.0;
        double sumValueSurprisePropValue = 0.0;
        for(int i = 0; i<numWeights; i++) {
          sumPolicySurprisePropValue += policySurprisePropValueOfTurn(i);
          sumValueSurprisePropValue += valueSurprisePropValueOfTurn(i);
        }

        //Just in case, avoid div by 0
        sumPolicySurprisePropValue = std::max(sumPolicySurprisePropValue,1e-10);
        sumValueSurprisePropValue = std::max(sumValueSurprisePropValue,1e-10);

        for(int i = 0; i<numWeights; i++) {
          //Note: the prop value lambdas read targetWeightByTurn[i], so they must be called before we
          //overwrite it below, and each iteration reads only its own index.
          float targetWeight = gameData->targetWeightByTurn[i];
          double policySurprisePropValue = policySurprisePropValueOfTurn(i);
          double valueSurprisePropValue = valueSurprisePropValueOfTurn(i);
          double newValue =
            (1.0-playSettings.policySurpriseDataWeight-valueSurpriseDataWeight) * targetWeight
            + playSettings.policySurpriseDataWeight * policySurprisePropValue * sumWeights / sumPolicySurprisePropValue
            + valueSurpriseDataWeight * valueSurprisePropValue * sumWeights / sumValueSurprisePropValue;
          gameData->targetWeightByTurn[i] = (float)(newValue);
        }
      }
    }

    //Also evaluate all the side positions as well that we queued up to be searched
    NNResultBuf nnResultBuf;
    for(int i = 0; i<sidePositionsToSearch.size(); i++) {
      SidePosition* sp = sidePositionsToSearch[i];

      if(shouldPause != nullptr)
        shouldPause->waitUntilFalse();
      if(shouldStop != nullptr && shouldStop()) {
        delete sp;
        continue;
      }

      Search* toMoveBot = sp->pla == P_BLACK ? botB : botW;
      //We do NOT apply playoutDoublingAdvantage here. If changing this, note that it is coordinated with train data writing
      //not using playoutDoublingAdvantage for these rows too.
      testAssert(toMoveBot->searchParams.playoutDoublingAdvantage == 0.0);
      testAssert(toMoveBot->searchParams.playoutDoublingAdvantagePla == C_EMPTY);
      sp->playoutDoublingAdvantagePla = C_EMPTY;
      sp->playoutDoublingAdvantage = 0.0;
      //KataGame fork (abscls-il4e.11): with the root's views, a side position's search searches its cover as a full
      //search of the game does (searchRootViews, with the bot's own limits). Its row and its response are then in the
      //view of the search that gave the response (sp->board takes that view), and a response in a view starts the next
      //side position's history again.
      const vector<string> spViews = searchedViews(playSettings, sp->board);
      const bool spViewsSearch = !spViews.empty();
      Loc responseLoc;
      string responseView;
      if(spViewsSearch) {
        TurnSearch spTurn;
        Board spRoot(sp->board);
        searchRootViews(
          toMoveBot, sp->board, sp->hist, sp->pla, spViews, playSettings, NULL, locsBuf, playSelectionValuesBuf, spTurn,
          spRoot, NULL);
        responseLoc = spTurn.loc;
        responseView = spTurn.view;
        sp->board = spRoot;
        sp->policyTarget = *spTurn.targets.policyTarget;
        sp->whiteValueTargets = spTurn.targets.whiteValueTargets;
        sp->whiteQValueTargets = spTurn.targets.whiteQValueTargets;
        sp->policySurprise = spTurn.targets.policySurprise;
        sp->policyEntropy = spTurn.targets.policyEntropy;
        sp->searchEntropy = spTurn.targets.searchEntropy;
        sp->nnRawStats = spTurn.targets.nnRawStats;
        sp->unreducedNumVisits = spTurn.targets.unreducedNumVisits;
      }
      else {
        toMoveBot->setPosition(sp->pla,sp->board,sp->hist);
        responseLoc = toMoveBot->runWholeSearchAndGetMove(sp->pla);

        Play::extractPolicyTarget(sp->policyTarget, toMoveBot, toMoveBot->rootNode, locsBuf, playSelectionValuesBuf);
        extractValueTargets(sp->whiteValueTargets, toMoveBot, toMoveBot->rootNode);
        extractQValueTargets(sp->whiteQValueTargets.targets, toMoveBot, toMoveBot->rootNode);

        double policySurprise = 0.0, policyEntropy = 0.0, searchEntropy = 0.0;
        bool success = toMoveBot->getPolicySurpriseAndEntropy(policySurprise, searchEntropy, policyEntropy);
        testAssert(success);
        (void)success; //Avoid warning when asserts are disabled
        sp->policySurprise = policySurprise;
        sp->policyEntropy = policyEntropy;
        sp->searchEntropy = searchEntropy;

        sp->nnRawStats = computeNNRawStats(toMoveBot, sp->board, sp->hist, sp->pla);
        sp->unreducedNumVisits = toMoveBot->getRootVisits();
      }
      sp->targetWeight = 1.0f;
      sp->numNeuralNetChangesSoFar = (int)gameData->changedNeuralNets.size();

      gameData->sidePositions.push_back(sp);

      //If enabled, also record subtree positions from the search as training positions
      if(playSettings.recordTreePositions && playSettings.recordTreeTargetWeight > 0.0f) {
        if(playSettings.recordTreeTargetWeight > 1.0f)
          throw StringError("playSettings.recordTreeTargetWeight > 1.0f");
        recordTreePositions(
          gameData,
          sp->board,sp->hist,sp->pla,
          toMoveBot,
          playSettings.recordTreeThreshold,playSettings.recordTreeTargetWeight,
          (int)gameData->changedNeuralNets.size(),
          locsBuf,playSelectionValuesBuf,
          Board::NULL_LOC, Board::NULL_LOC
        );
      }

      //Occasionally continue the fork a second move or more, to provide some situations where the opponent has played "weird" moves not
      //only on the most immediate turn, but rather the turns before.
      if(gameRand.nextBool(0.25)) {
        if(responseLoc == Board::NULL_LOC || !sp->hist.isLegal(sp->board,responseLoc,sp->pla))
          failIllegalMove(toMoveBot,logger,sp->board,responseLoc);

        SidePosition* sp2 = new SidePosition(sp->board,sp->hist,sp->pla,(int)gameData->changedNeuralNets.size());
        sp2->hist.makeBoardMoveAssumeLegal(sp2->board,responseLoc,sp2->pla,NULL);
        sp2->pla = sp2->hist.presumedNextMovePla;  //Enclosure fork: two-edge turns
        if(!responseView.empty() && !sp2->hist.isGameFinished)
          RootViews::restartHistory(sp2->board, sp2->hist);  //KataGame fork (abscls-il4e.11): a response in a view
        if(sp2->hist.isGameFinished)
          delete sp2;
        else {
          Search* toMoveBot2 = sp2->pla == P_BLACK ? botB : botW;
          MiscNNInputParams nnInputParams;
          nnInputParams.drawEquivalentWinsForWhite = toMoveBot2->searchParams.drawEquivalentWinsForWhite;
          //Featurize the way this bot's own searches would, even if the game-level history differs.
          nnInputParams.passAliveSuicideRulesOverride =
            Search::resolveAlwaysComputePassAliveUnderSuicideRules(toMoveBot2->searchParams, toMoveBot2->nnEvaluator) ? 1 : 0;
          nnInputParams.excludeTerritoryAdjAtariOverride =
            Search::resolveExcludeTerritoryAdjacentToAtari(toMoveBot2->searchParams, toMoveBot2->nnEvaluator) ? 1 : 0;
          nnInputParams.diversityMember = toMoveBot2->searchParams.diversityMember;  //KataGame fork: AZdb's latent
          toMoveBot2->nnEvaluator->evaluate(
            sp2->board,sp2->hist,sp2->pla,nnInputParams,
            nnResultBuf,false,false
          );
          Loc banMove = Board::NULL_LOC;
          Loc forkLoc = chooseRandomForkingMove(nnResultBuf.result.get(), sp2->board, sp2->hist, sp2->pla, gameRand, banMove);
          if(forkLoc != Board::NULL_LOC) {
            sp2->hist.makeBoardMoveAssumeLegal(sp2->board,forkLoc,sp2->pla,NULL);
            sp2->pla = sp2->hist.presumedNextMovePla;  //Enclosure fork: two-edge turns
            if(sp2->hist.isGameFinished) delete sp2;
            else sidePositionsToSearch.push_back(sp2);
          }
        }
      }

      testAssert(gameData->endHist.moveHistory.size() < 0x1FFFffff);
      maybeCheckForNewNNEval((int)gameData->endHist.moveHistory.size());
    }

    if(playSettings.scaleDataWeight != 1.0) {
      for(int i = 0; i<gameData->targetWeightByTurn.size(); i++)
        gameData->targetWeightByTurn[i] = (float)(playSettings.scaleDataWeight * gameData->targetWeightByTurn[i]);
      for(int i = 0; i<gameData->sidePositions.size(); i++)
        gameData->sidePositions[i]->targetWeight = (float)(playSettings.scaleDataWeight * gameData->sidePositions[i]->targetWeight);
    }

    //Record weights before we possibly probabilistically resolve them
    {
      gameData->targetWeightByTurnUnrounded.resize(gameData->targetWeightByTurn.size());
      for(int i = 0; i<gameData->targetWeightByTurn.size(); i++)
        gameData->targetWeightByTurnUnrounded[i] = gameData->targetWeightByTurn[i];
      for(int i = 0; i<gameData->sidePositions.size(); i++)
        gameData->sidePositions[i]->targetWeightUnrounded = gameData->sidePositions[i]->targetWeight;
    }

    //Resolve probabilistic weights of things
    //Do this right now so that if something isn't included at all, we can skip some work, like lead estmation.
    if(!playSettings.noResolveTargetWeights) {
      auto resolveWeight = [&gameRand](float weight){
        if(weight <= 0) weight = 0;
        float floored = floor(weight);
        float excess = weight - floored;
        weight = gameRand.nextBool(excess) ? floored+1 : floored;
        return weight;
      };

      for(int i = 0; i<gameData->targetWeightByTurn.size(); i++)
        gameData->targetWeightByTurn[i] = resolveWeight(gameData->targetWeightByTurn[i]);
      for(int i = 0; i<gameData->sidePositions.size(); i++)
        gameData->sidePositions[i]->targetWeight = resolveWeight(gameData->sidePositions[i]->targetWeight);
    }


    //Fill in lead estimation on full-search positions
    if(playSettings.estimateLeadProb > 0.0) {
      testAssert(gameData->targetWeightByTurn.size() + 1 == gameData->whiteValueTargetsByTurn.size());
      board = gameData->startBoard;
      hist = gameData->startHist;
      pla = gameData->startPla;

      testAssert(gameData->startHist.moveHistory.size() < 0x1FFFffff);
      testAssert(gameData->endHist.moveHistory.size() < 0x1FFFffff);
      testAssert(gameData->endHist.moveHistory.size() >= gameData->startHist.moveHistory.size());
      int startTurnIdx = (int)gameData->startHist.moveHistory.size();
      int numMoves = (int)(gameData->endHist.moveHistory.size() - gameData->startHist.moveHistory.size());
      for(int turnAfterStart = 0; turnAfterStart<numMoves; turnAfterStart++) {
        int turnIdx = turnAfterStart + startTurnIdx;
        //KataGame fork (abscls-il4e.11): the turn's position in the view of its search, its row's view (moveViews).
        gameData->setMoveView(turnIdx, board);
        if(gameData->targetWeightByTurn[turnAfterStart] > 0 &&
           //Avoid computing lead when no result was considered to be very likely, since in such cases
           //the relationship between komi and the result can somewhat break.
           gameData->whiteValueTargetsByTurn[turnAfterStart].noResult < 0.3 &&
           gameRand.nextBool(playSettings.estimateLeadProb) &&
           //Or if the actual game ended in no result
           !(gameData->endHist.isGameFinished && gameData->endHist.isNoResult)
        ) {
          if(shouldPause != nullptr)
            shouldPause->waitUntilFalse();
          if(shouldStop != nullptr && shouldStop())
            break;

          //KataGame fork: without an even komi (computeLead's found), no lead target.
          gameData->whiteValueTargetsByTurn[turnAfterStart].lead =
            PlayUtils::computeLead(botB,botW,board,hist,pla,playSettings.estimateLeadVisits,otherGameProps,
                                   &gameData->whiteValueTargetsByTurn[turnAfterStart].hasLead);
        }
        Move move = gameData->endHist.moveHistory[turnIdx];
        testAssert(move.pla == pla);
        hist.makeBoardMoveAssumeLegal(board, move.loc, move.pla, NULL);
        pla = hist.presumedNextMovePla;  //Enclosure fork: two-edge turns
        //KataGame fork (abscls-il4e.11): after a move in a view, the history that the lead's search reads starts
        //again, as the bots' did during the game.
        if(!gameData->moveView(turnIdx).empty() && !hist.isGameFinished)
          RootViews::restartHistory(board, hist);
      }

      for(int i = 0; i<gameData->sidePositions.size(); i++) {
        SidePosition* sp = gameData->sidePositions[i];
        if(sp->targetWeight > 0 &&
           //Avoid computing lead when no result was considered to be very likely, since in such cases
           //the relationship between komi and the result can somewhat break.
           sp->whiteValueTargets.noResult < 0.3 &&
           gameRand.nextBool(playSettings.estimateLeadProb) &&
           //Or if the non-side-position actual game ended in no result
           !(gameData->endHist.isGameFinished && gameData->endHist.isNoResult)
        ) {
          if(shouldPause != nullptr)
            shouldPause->waitUntilFalse();
          if(shouldStop != nullptr && shouldStop())
            break;

          //KataGame fork: without an even komi (computeLead's found), no lead target.
          sp->whiteValueTargets.lead =
            PlayUtils::computeLead(botB,botW,sp->board,sp->hist,sp->pla,playSettings.estimateLeadVisits,otherGameProps,
                                   &sp->whiteValueTargets.hasLead);
        }
      }
    }
  }

  gameData->trainingWeight = otherGameProps.trainingWeight;
  return gameData;
}

static void replayGameUpToMove(const FinishedGameData* finishedGameData, int moveIdx, Rules rules, Board& board, BoardHistory& hist, Player& pla) {
  board = finishedGameData->startHist.initialBoard;
  pla = finishedGameData->startHist.initialPla;

  //Replay under the same BoardHistoryModes that the game was actually played and
  //adjudicated with (clear() below preserves these).
  hist.setModes(finishedGameData->endHist.modes);

  if(rules.scoringRule == Rules::SCORING_AREA)
    hist.clear(board,pla,rules,0);
  else
    hist.clear(board,pla,rules,finishedGameData->startHist.initialEncorePhase);

  //Make sure it's prior to the last move
  if(finishedGameData->endHist.moveHistory.size() <= 0)
    return;
  moveIdx = std::min(moveIdx,(int)(finishedGameData->endHist.moveHistory.size()-1));

  //Replay all those moves
  for(int i = 0; i<moveIdx; i++) {
    //KataGame fork (abscls-il4e.11): the replay stops before a move in a view (moveViews, the root's views in
    //self-play), so that a fork's moves before its start are all of the rules' view, as its record names them. A
    //fork's position is then the one before the game's first move in another view.
    if(!finishedGameData->moveView(i).empty())
      return;
    Loc loc = finishedGameData->endHist.moveHistory[i].loc;
    if(!hist.isLegal(board,loc,pla)) {
      //We have a bug of some sort if we got an illegal move on replay, unless
      //we are in encore phase (pass for ko may change) or the rules are different
      if(rules == finishedGameData->startHist.rules && hist.encorePhase == 0) {
        cout << board << endl;
        cout << PlayerIO::colorToChar(pla) << endl;
        cout << Location::toString(loc,board) << endl;
        hist.printDebugInfo(cout,board);
        cout << endl;
        throw StringError("Illegal move when replaying to fork game?");
      }
      //Just break out due to the illegal move and stop the replay here
      return;
    }
    testAssert(finishedGameData->endHist.moveHistory[i].pla == pla);
    hist.makeBoardMoveAssumeLegal(board,loc,pla,NULL);
    pla = hist.presumedNextMovePla;  //Enclosure fork: two-edge turns

    if(hist.isGameFinished)
      return;
  }
}

static bool hasUnownedSpot(const FinishedGameData* finishedGameData) {
  testAssert(finishedGameData->finalOwnership != NULL);
  const Board& board = finishedGameData->startBoard;
  for(int y = 0; y<board.y_size; y++) {
    for(int x = 0; x<board.x_size; x++) {
      Loc loc = Location::getLoc(x,y,board.x_size);
      if(finishedGameData->finalOwnership[loc] == C_EMPTY)
        return true;
    }
  }
  return false;
}

void Play::maybeForkGame(
  const FinishedGameData* finishedGameData,
  ForkData* forkData,
  const PlaySettings& playSettings,
  Rand& gameRand,
  Search* bot
) {
  if(forkData == NULL)
    return;
  testAssert(finishedGameData->startHist.initialBoard.pos_hash == finishedGameData->endHist.initialBoard.pos_hash);
  testAssert(finishedGameData->startHist.initialPla == finishedGameData->endHist.initialPla);

  //Just for conceptual simplicity, don't early fork games that started in the encore
  if(finishedGameData->startHist.encorePhase != 0)
    return;
  bool earlyFork = gameRand.nextBool(playSettings.earlyForkGameProb);
  bool lateFork = !earlyFork && playSettings.forkGameProb > 0 ? gameRand.nextBool(playSettings.forkGameProb) : false;
  if(!earlyFork && !lateFork)
    return;

  //Pick a random move to fork from near the start
  int moveIdx;
  if(earlyFork) {
    moveIdx = (int)floor(
      gameRand.nextExponential() * (
        playSettings.earlyForkGameExpectedMoveProp * Board::GAME_LENGTH_AREA  //Enclosure fork: by game length
      )
    );
  }
  else if(lateFork) {
    moveIdx = finishedGameData->endHist.moveHistory.size() <= 0 ? 0 : (int)gameRand.nextUInt((uint32_t)finishedGameData->endHist.moveHistory.size());
  }
  else {
    ASSERT_UNREACHABLE;
  }

  Board board;
  Player pla;
  BoardHistory hist;
  replayGameUpToMove(finishedGameData, moveIdx, finishedGameData->startHist.rules, board, hist, pla);
  //Just in case if somehow the game is over now, don't actually do anything
  if(hist.isGameFinished)
    return;

  //Pick a move!
  if(playSettings.forkGameMaxChoices > NNPos::MAX_NN_POLICY_SIZE)
    throw StringError("playSettings.forkGameMaxChoices > NNPos::MAX_NN_POLICY_SIZE");
  if(playSettings.earlyForkGameMaxChoices > NNPos::MAX_NN_POLICY_SIZE)
    throw StringError("playSettings.earlyForkGameMaxChoices > NNPos::MAX_NN_POLICY_SIZE");
  int maxChoices = earlyFork ? playSettings.earlyForkGameMaxChoices : playSettings.forkGameMaxChoices;
  if(maxChoices < playSettings.forkGameMinChoices)
    throw StringError("playSettings fork game max choices < playSettings.forkGameMinChoices");

  //Generate a selection of a small random number of choices
  int numChoices = gameRand.nextInt(playSettings.forkGameMinChoices, maxChoices);
  testAssert(numChoices <= NNPos::MAX_NN_POLICY_SIZE);
  Loc possibleMoves[NNPos::MAX_NN_POLICY_SIZE];
  int numPossible = PlayUtils::chooseRandomLegalMoves(board,hist,pla,gameRand,possibleMoves,numChoices);
  if(numPossible <= 0)
    return;

  //Try the one the value net thinks is best
  Loc bestMove = Board::NULL_LOC;
  double bestScore = 0.0;

  NNResultBuf buf;
  double drawEquivalentWinsForWhite = 0.5;
  for(int i = 0; i<numChoices; i++) {
    Loc loc = possibleMoves[i];
    Board copy = board;
    BoardHistory copyHist = hist;
    copyHist.makeBoardMoveAssumeLegal(copy,loc,pla,NULL);
    //Enclosure fork: a move can end the game (the last edge; in Go no single move does), and the evaluator has no
    //legal move to list for a finished position (testAssert(legalCount > 0) aborted self-play on 2026-10-02 and
    //2026-10-04). Score it exactly, as the search scores a finished node (Search, terminal values).
    if(copyHist.isGameFinished) {
      double whiteScore = ScoreValue::whiteScoreDrawAdjust(copyHist.finalWhiteMinusBlackScore,drawEquivalentWinsForWhite,copyHist);
      if(bestMove == Board::NULL_LOC || (pla == P_WHITE && whiteScore > bestScore) || (pla == P_BLACK && whiteScore < bestScore)) {
        bestMove = loc;
        bestScore = whiteScore;
      }
      continue;
    }
    MiscNNInputParams nnInputParams;
    nnInputParams.drawEquivalentWinsForWhite = drawEquivalentWinsForWhite;
    //Featurize the way this bot's own searches would, even if the replayed game-level history differs.
    nnInputParams.passAliveSuicideRulesOverride =
      Search::resolveAlwaysComputePassAliveUnderSuicideRules(bot->searchParams, bot->nnEvaluator) ? 1 : 0;
    nnInputParams.excludeTerritoryAdjAtariOverride =
      Search::resolveExcludeTerritoryAdjacentToAtari(bot->searchParams, bot->nnEvaluator) ? 1 : 0;
    nnInputParams.diversityMember = bot->searchParams.diversityMember;  //KataGame fork: AZdb's latent
    bot->nnEvaluator->evaluate(copy,copyHist,copyHist.presumedNextMovePla,nnInputParams,buf,false,false);
    std::shared_ptr<NNOutput> nnOutput = std::move(buf.result);
    double whiteScore = nnOutput->whiteScoreMean;
    if(bestMove == Board::NULL_LOC || (pla == P_WHITE && whiteScore > bestScore) || (pla == P_BLACK && whiteScore < bestScore)) {
      bestMove = loc;
      bestScore = whiteScore;
    }
  }

  //Make that move
  testAssert(hist.isLegal(board,bestMove,pla));
  hist.makeBoardMoveAssumeLegal(board,bestMove,pla,NULL);
  pla = hist.presumedNextMovePla;  //Enclosure fork: two-edge turns

  //If the game is over now, don't actually do anything
  if(hist.isGameFinished)
    return;
  forkData->add(new InitialPosition(board,hist,pla,true,false,false,finishedGameData->trainingWeight));
}


void Play::maybeSekiForkGame(
  const FinishedGameData* finishedGameData,
  ForkData* forkData,
  const PlaySettings& playSettings,
  const GameInitializer* gameInit,
  Rand& gameRand
) {
  if(forkData == NULL)
    return;
  if(playSettings.sekiForkHackProb <= 0)
    return;

  //If there are any unowned spots, consider forking the last bit of the game, with random rules and even score
  //Don't fork games starting in second encore though
  const BoardHistory& endHist = finishedGameData->endHist;
  if(endHist.isGameFinished && endHist.isScored && finishedGameData->startHist.encorePhase < 2 && hasUnownedSpot(finishedGameData)) {

    for(int i = 0; i<2; i++) {
      //Pick a random move to fork from near the end of the game
      int moveIdx = (int)floor(endHist.moveHistory.size() * (1.0 - 0.10 * gameRand.nextExponential()) - 1.0);
      if(moveIdx < 0)
        moveIdx = 0;
      if(moveIdx > endHist.moveHistory.size())
        moveIdx = (int)endHist.moveHistory.size();

      //Randomly permute the rules
      Rules rules = finishedGameData->startHist.rules;
      rules = gameInit->randomizeScoringAndTaxRules(rules,gameRand);

      Board board;
      Player pla;
      BoardHistory hist;
      replayGameUpToMove(finishedGameData, moveIdx, rules, board, hist, pla);
      //Just in case if somehow the game is over now, don't actually do anything
      if(hist.isGameFinished)
        continue;
      forkData->addSeki(new InitialPosition(board,hist,pla,false,true,false,finishedGameData->trainingWeight),gameRand);
    }
  }
}

void Play::maybeHintForkGame(
  const FinishedGameData* finishedGameData,
  ForkData* forkData,
  const OtherGameProperties& otherGameProps
) {
  if(forkData == NULL)
    return;
  //Hint positions may start in an encore phase. replayGameUpToMove handles that.
  bool hintFork =
    otherGameProps.hintLoc != Board::NULL_LOC &&
    finishedGameData->startBoard.pos_hash == otherGameProps.hintPosHash &&
    finishedGameData->startHist.moveHistory.size() == otherGameProps.hintTurn &&
    finishedGameData->endHist.moveHistory.size() > finishedGameData->startHist.moveHistory.size() &&
    finishedGameData->endHist.moveHistory[finishedGameData->startHist.moveHistory.size()].loc != otherGameProps.hintLoc;

  if(!hintFork)
    return;

  Board board;
  Player pla;
  BoardHistory hist;
  testAssert(finishedGameData->startHist.moveHistory.size() < 0x1FFFffff);
  int moveIdxToReplayTo = (int)finishedGameData->startHist.moveHistory.size();
  replayGameUpToMove(finishedGameData, moveIdxToReplayTo, finishedGameData->startHist.rules, board, hist, pla);
  //Just in case if somehow the game is over now, don't actually do anything
  if(hist.isGameFinished)
    return;

  testAssert(pla == hist.presumedNextMovePla);
  if(!hist.isLegal(board,otherGameProps.hintLoc,pla))
    return;

  hist.makeBoardMoveAssumeLegal(board,otherGameProps.hintLoc,pla,NULL);
  pla = hist.presumedNextMovePla;  //Enclosure fork: two-edge turns

  //If the game is over now, don't actually do anything
  if(hist.isGameFinished)
    return;
  forkData->add(new InitialPosition(board,hist,pla,false,false,true,finishedGameData->trainingWeight));
}


GameRunner::GameRunner(ConfigParser& cfg, const PlaySettings& pSettings, Logger& logger)
  :logSearchInfo(),logMoves(),maxMovesPerGame(),clearBotBeforeSearch(),
   playSettings(pSettings),
   gameInit(NULL)
{
  logSearchInfo = cfg.getBool("logSearchInfo");
  logMoves = cfg.getBool("logMoves");
  maxMovesPerGame = cfg.getInt("maxMovesPerGame",0,1 << 30);
  clearBotBeforeSearch = cfg.contains("clearBotBeforeSearch") ? cfg.getBool("clearBotBeforeSearch") : false;

  //Initialize object for randomizing game settings
  gameInit = new GameInitializer(cfg,logger);
}
GameRunner::GameRunner(ConfigParser& cfg, const string& gameInitRandSeed, const PlaySettings& pSettings, Logger& logger)
  :logSearchInfo(),logMoves(),maxMovesPerGame(),clearBotBeforeSearch(),
   playSettings(pSettings),
   gameInit(NULL)
{
  logSearchInfo = cfg.getBool("logSearchInfo");
  logMoves = cfg.getBool("logMoves");
  maxMovesPerGame = cfg.getInt("maxMovesPerGame",0,1 << 30);
  clearBotBeforeSearch = cfg.contains("clearBotBeforeSearch") ? cfg.getBool("clearBotBeforeSearch") : false;

  //Initialize object for randomizing game settings
  gameInit = new GameInitializer(cfg,logger,gameInitRandSeed);
}

GameRunner::~GameRunner() {
  delete gameInit;
}

const GameInitializer* GameRunner::getGameInitializer() const {
  return gameInit;
}

FinishedGameData* GameRunner::runGame(
  const string& seed,
  const MatchPairer::BotSpec& bSpecB,
  const MatchPairer::BotSpec& bSpecW,
  ForkData* forkData,
  const Sgf::PositionSample* startPosSample,
  Logger& logger,
  const std::function<bool()>& shouldStop,
  const WaitableFlag* shouldPause,
  const std::function<NNEvaluator*()>& checkForNewNNEval,
  const std::function<void(const MatchPairer::BotSpec&, Search*)>& afterInitialization,
  const std::function<void(const Board&, const BoardHistory&, Player, Loc, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const Search*)>& onEachMove
) {
  MatchPairer::BotSpec botSpecB = bSpecB;
  MatchPairer::BotSpec botSpecW = bSpecW;

  Rand gameRand(seed + ":" + "forGameRand");

  const InitialPosition* initialPosition = NULL;
  bool usedSekiForkHackPosition = false;
  if(forkData != NULL) {
    initialPosition = forkData->get(gameRand);

    if(initialPosition == NULL && playSettings.sekiForkHackProb > 0 && gameRand.nextBool(playSettings.sekiForkHackProb)) {
      initialPosition = forkData->getSeki(gameRand);
      if(initialPosition != NULL)
        usedSekiForkHackPosition = true;
    }
  }

  Board board;
  Player pla;
  BoardHistory hist;
  ExtraBlackAndKomi extraBlackAndKomi;
  OtherGameProperties otherGameProps;
  //Game-level BoardHistoryModes for this game, matching the values Play::runGame will
  //stamp onto the game history it plays out: each on only if BOTH bots' searches will be using it.
  const BoardHistoryModes modesB = Search::resolveHistoryModes(botSpecB.baseParams, botSpecB.nnEval);
  const BoardHistoryModes modesW = Search::resolveHistoryModes(botSpecW.baseParams, botSpecW.nnEval);
  const BoardHistoryModes gameHistoryModes = BoardHistoryModes(
    modesB.alwaysComputePassAliveUnderSuicideRules && modesW.alwaysComputePassAliveUnderSuicideRules,
    modesB.excludeTerritoryAdjacentToAtari && modesW.excludeTerritoryAdjacentToAtari
  );
  if(playSettings.forSelfPlay) {
    //KataGame fork (2026-10-29): AZdb's matchmaker can give the two players two members. Then the game has two bots
    //(two botIdx, two searches with the same network), and each bot keeps its member. The game's settings
    //(createGame) are both bots'.
    const int memberB = botSpecB.baseParams.diversityMember;
    const int memberW = botSpecW.baseParams.diversityMember;
    testAssert((botSpecB.botIdx == botSpecW.botIdx) == (memberB == memberW));
    SearchParams params = botSpecB.baseParams;
    gameInit->createGame(board,pla,hist,extraBlackAndKomi,params,initialPosition,playSettings,otherGameProps,startPosSample,gameHistoryModes);
    botSpecB.baseParams = params;
    botSpecW.baseParams = params;
    botSpecB.baseParams.diversityMember = memberB;
    botSpecW.baseParams.diversityMember = memberW;
  }
  else {
    gameInit->createGame(board,pla,hist,extraBlackAndKomi,initialPosition,playSettings,otherGameProps,startPosSample,gameHistoryModes);

    bool rulesWereSupported;
    if(botSpecB.nnEval != NULL) {
      botSpecB.nnEval->getSupportedRules(hist.rules,rulesWereSupported);
      if(!rulesWereSupported)
        logger.write("WARNING: Match is running bot on rules that it does not support: " + botSpecB.botName);
    }
    if(botSpecW.nnEval != NULL) {
      botSpecW.nnEval->getSupportedRules(hist.rules,rulesWereSupported);
      if(!rulesWereSupported)
        logger.write("WARNING: Match is running bot on rules that it does not support: " + botSpecW.botName);
    }
  }

  bool clearBotBeforeSearchThisGame = clearBotBeforeSearch;
  //KataGame fork (2026-10-29): self-play clears its searches before each move with two bots too (AZdb's members),
  //as Play::runGame requires of self-play.
  if(botSpecB.botIdx == botSpecW.botIdx || playSettings.forSelfPlay) {
    //Avoid interactions between the two bots since they're the same.
    //Also in self-play this makes sure root noise is effective on each new search
    clearBotBeforeSearchThisGame = true;
  }

  //In 2% of games, don't autoterminate the game upon all pass alive, to just provide a tiny bit of training data on positions that occur
  //as both players must wrap things up manually, because within the search we don't autoterminate games, meaning that the NN will get
  //called on positions that occur after the game would have been autoterminated.
  bool doEndGameIfAllPassAlive = playSettings.forSelfPlay ? gameRand.nextBool(0.98) : true;

  Search* botB;
  Search* botW;
  if(botSpecB.botIdx == botSpecW.botIdx) {
    botB = new Search(botSpecB.baseParams, botSpecB.nnEval, &logger, seed);
    botW = botB;
  }
  else {
    botB = new Search(botSpecB.baseParams, botSpecB.nnEval, &logger, seed + "@B");
    botW = new Search(botSpecW.baseParams, botSpecW.nnEval, &logger, seed + "@W");
  }
  if(afterInitialization != nullptr) {
    if(botSpecB.botIdx == botSpecW.botIdx) {
      afterInitialization(botSpecB,botB);
    }
    else {
      afterInitialization(botSpecB,botB);
      afterInitialization(botSpecW,botW);
    }
  }

  FinishedGameData* finishedGameData = Play::runGame(
    board,pla,hist,extraBlackAndKomi,
    botSpecB,botSpecW,
    botB,botW,
    doEndGameIfAllPassAlive,clearBotBeforeSearchThisGame,
    logger,logSearchInfo,logMoves,
    maxMovesPerGame,shouldStop,
    shouldPause,
    playSettings,otherGameProps,
    gameRand,
    checkForNewNNEval, //Note that if this triggers, botSpecB and botSpecW will get updated, for use in maybeForkGame
    onEachMove
  );

  if(initialPosition != NULL) {
    finishedGameData->usedInitialPosition = 1;
    testAssert(finishedGameData->trainingWeight == initialPosition->trainingWeight);
  }
  else if(startPosSample != NULL) {
    testAssert(finishedGameData->trainingWeight == startPosSample->trainingWeight);
  }

  testAssert(finishedGameData->trainingWeight > 0.0);
  testAssert(finishedGameData->trainingWeight < 5.0);

  //Make sure not to write the game if we terminated in the middle of this game!
  if(shouldStop != nullptr && shouldStop()) {
    if(botW != botB)
      delete botW;
    delete botB;
    delete finishedGameData;
    return NULL;
  }

  testAssert(finishedGameData != NULL);

  Play::maybeForkGame(finishedGameData, forkData, playSettings, gameRand, botB);
  if(!usedSekiForkHackPosition) {
    Play::maybeSekiForkGame(finishedGameData, forkData, playSettings, gameInit, gameRand);
  }
  Play::maybeHintForkGame(finishedGameData, forkData, otherGameProps);

  if(botW != botB)
    delete botW;
  delete botB;

  if(initialPosition != NULL)
    delete initialPosition;

  return finishedGameData;
}
