#include "../tests/tests.h"

#include "../core/fileutils.h"
#include "../core/rand.h"
#include "../dataio/files.h"
#include "../dataio/loadmodel.h"
#include "../neuralnet/desc.h"
#include "../neuralnet/nninputs.h"
#include "../search/timecontrols.h"

#include <chrono>
#include <sstream>
#include <thread>

//------------------------
#include "../core/using.h"
//------------------------
using namespace TestCommon;

void Tests::runCollectFilesTests() {
  {
    vector<string> collected;
    cout << "Collecting sgfs from tests" << endl;
    FileHelpers::collectSgfsFromDir("tests", collected);
    std::sort(collected.begin(),collected.end());
    for(const string& s: collected) {
      cout << s << endl;
    }
  }
  {
    vector<string> collected;
    cout << "Collecting cfgs from tests" << endl;
    FileUtils::collectFiles("tests", [](const std::string& s) {return Global::isSuffix(s,".cfg");}, collected);
    std::sort(collected.begin(),collected.end());
    for(const string& s: collected) {
      cout << s << endl;
    }
  }
}

void Tests::runLoadModelTests() {
  bool logToStdoutDefault = true;
  bool logToStderrDefault = false;
  bool logTimeDefault = false;
  Logger logger(nullptr, logToStdoutDefault, logToStderrDefault, logTimeDefault);

  {
    string modelsDir = "tests/models/findLatestModelTest1";
    string modelName;
    string modelFile;
    string modelDir;
    time_t modelTime;
    bool suc = LoadModel::findLatestModel(modelsDir, logger, modelName, modelFile, modelDir, modelTime);
    testAssert(suc);
    cout << modelsDir << endl;
    cout << modelName << " " << modelFile << " " << modelDir << " " << modelTime << endl;
    testAssert(modelTime == 0);
    testAssert(modelName == "random");
    testAssert(modelDir == "/dev/null");
    testAssert(modelFile == "/dev/null");
  }

  {
    string modelsDir = "tests/models/findLatestModelTest2";
    string modelName;
    string modelFile;
    string modelDir;
    time_t modelTime;
    bool suc = LoadModel::findLatestModel(modelsDir, logger, modelName, modelFile, modelDir, modelTime);
    testAssert(suc);
    cout << modelsDir << endl;
    cout << modelName << " " << modelFile << " " << modelDir << endl;
    testAssert(modelTime > 0);
    testAssert(modelName == "abc.bin.gz");
    testAssert(modelDir == "tests/models/findLatestModelTest2" || modelDir == "tests\\models\\findLatestModelTest2");
    testAssert(modelFile == "tests/models/findLatestModelTest2/abc.bin.gz" || modelFile == "tests\\models\\findLatestModelTest2\\abc.bin.gz");
    testAssert(FileUtils::weaklyCanonical(modelDir) == FileUtils::weaklyCanonical(modelsDir));
    testAssert(Global::isPrefix(FileUtils::weaklyCanonical(modelDir), FileUtils::weaklyCanonical(modelsDir)));
  }


  {
    string modelsDir = "tests/models/findLatestModelTest3";
    string modelName;
    string modelFile;
    string modelDir;
    time_t modelTime;
    bool suc = LoadModel::findLatestModel(modelsDir, logger, modelName, modelFile, modelDir, modelTime);
    testAssert(suc);
    cout << modelsDir << endl;
    cout << modelName << " " << modelFile << " " << modelDir << endl;
    testAssert(modelTime > 0);
    testAssert(modelName == "def");
    testAssert(modelDir == "tests/models/findLatestModelTest3/def" || modelDir == "tests\\models\\findLatestModelTest3\\def");
    testAssert(modelFile == "tests/models/findLatestModelTest3/def/model.bin.gz" || modelFile == "tests\\models\\findLatestModelTest3\\def\\model.bin.gz");
    testAssert(FileUtils::weaklyCanonical(modelDir) != FileUtils::weaklyCanonical(modelsDir));
    testAssert(Global::isPrefix(FileUtils::weaklyCanonical(modelDir), FileUtils::weaklyCanonical(modelsDir)));
  }

  {
    LoadModel::setLastModifiedTimeToNow("tests/models/findLatestModelTest4/abc.bin.gz", logger);

    string modelsDir = "tests/models/findLatestModelTest4";
    string modelName;
    string modelFile;
    string modelDir;
    time_t modelTime;
    bool suc = LoadModel::findLatestModel(modelsDir, logger, modelName, modelFile, modelDir, modelTime);
    testAssert(suc);
    cout << modelsDir << endl;
    cout << modelName << " " << modelFile << " " << modelDir << endl;
    testAssert(modelTime > 0);
    testAssert(modelName == "abc.bin.gz");
    testAssert(modelDir == "tests/models/findLatestModelTest4" || modelDir == "tests\\models\\findLatestModelTest4");
    testAssert(modelFile == "tests/models/findLatestModelTest4/abc.bin.gz" || modelFile == "tests\\models\\findLatestModelTest4\\abc.bin.gz");
    testAssert(FileUtils::weaklyCanonical(modelDir) == FileUtils::weaklyCanonical(modelsDir));
    testAssert(Global::isPrefix(FileUtils::weaklyCanonical(modelDir), FileUtils::weaklyCanonical(modelsDir)));
  }
  std::this_thread::sleep_for(std::chrono::duration<double>(1.5));
  {
    LoadModel::setLastModifiedTimeToNow("tests/models/findLatestModelTest4/def/model.bin.gz", logger);

    string modelsDir = "tests/models/findLatestModelTest4";
    string modelName;
    string modelFile;
    string modelDir;
    time_t modelTime;
    bool suc = LoadModel::findLatestModel(modelsDir, logger, modelName, modelFile, modelDir, modelTime);
    testAssert(suc);
    cout << modelsDir << endl;
    cout << modelName << " " << modelFile << " " << modelDir << endl;
    testAssert(modelTime > 0);
    testAssert(modelName == "def");
    testAssert(modelDir == "tests/models/findLatestModelTest4/def" || modelDir == "tests\\models\\findLatestModelTest4\\def");
    testAssert(modelFile == "tests/models/findLatestModelTest4/def/model.bin.gz" || "tests\\models\\findLatestModelTest4\\def\\model.bin.gz");
    testAssert(FileUtils::weaklyCanonical(modelDir) != FileUtils::weaklyCanonical(modelsDir));
    testAssert(Global::isPrefix(FileUtils::weaklyCanonical(modelDir), FileUtils::weaklyCanonical(modelsDir)));
  }
  std::this_thread::sleep_for(std::chrono::duration<double>(1.5));
  {
    LoadModel::setLastModifiedTimeToNow("tests/models/findLatestModelTest4/def/ghi.bin.gz", logger);

    string modelsDir = "tests/models/findLatestModelTest4";
    string modelName;
    string modelFile;
    string modelDir;
    time_t modelTime;
    bool suc = LoadModel::findLatestModel(modelsDir, logger, modelName, modelFile, modelDir, modelTime);
    testAssert(suc);
    cout << modelsDir << endl;
    cout << modelName << " " << modelFile << " " << modelDir << endl;
    testAssert(modelTime > 0);
    testAssert(modelName == "ghi.bin.gz");
    testAssert(modelDir == "tests/models/findLatestModelTest4/def" || modelDir == "tests\\models\\findLatestModelTest4\\def");
    testAssert(modelFile == "tests/models/findLatestModelTest4/def/ghi.bin.gz" || modelFile == "tests\\models\\findLatestModelTest4\\def\\ghi.bin.gz");
    testAssert(FileUtils::weaklyCanonical(modelDir) != FileUtils::weaklyCanonical(modelsDir));
    testAssert(Global::isPrefix(FileUtils::weaklyCanonical(modelDir), FileUtils::weaklyCanonical(modelsDir)));
  }
  cout << "testloadmodel okay" << endl;
}

//KataGame fork (abscls-pjbj): the time for a move on the game's own positions, as the fork's formula counts the game's
//length and its turns of several moves. KataGo's runTimeControlsTests prints its times on Go's diagrams, with no check.
void Tests::runGameClockTests() {
  cout << "Running game clock tests" << endl;
  const double lagBuffer = 0.01;
  Rand rand("game clock tests");
  const auto overtime = [](double perPeriodTime, int numPeriods, int numStonesPerPeriod) {
    TimeControls tc = TimeControls::canadianOrByoYomiTime(60,perPeriodTime,numPeriods,numStonesPerPeriod);
    tc.mainTimeLeft = 0;
    tc.inOvertime = true;
    tc.numStonesLeftInPeriod = numStonesPerPeriod;
    tc.timeLeftInPeriod = perPeriodTime;
    return tc;
  };
  for(const TimeControls& clock: {
    TimeControls::absoluteTime(300), TimeControls::fischerTime(60,15), TimeControls::fischerTime(0.4,1),
    TimeControls::canadianOrByoYomiTime(60,10,5,1), TimeControls::canadianOrByoYomiTime(60,60,1,5),
    overtime(10,5,1), overtime(10,1,1), overtime(60,1,5), TimeControls()
  }) {
    //A random game. Each player spends the longest time that a clock allows. A clock with periods stands.
    const bool spends = clock.originalNumPeriods == 0 && !clock.isEffectivelyUnlimitedTime();
    const double periodsTime = clock.inOvertime ?
      clock.timeLeftInPeriod + (clock.numPeriodsLeftIncludingCurrent - 1) * clock.perPeriodTime :
      clock.numPeriodsLeftIncludingCurrent * clock.perPeriodTime;
    TimeControls left[3] = {clock,clock,clock};
    Board board;
    BoardHistory hist(board,board.nextPla(),Rules::getTrompTaylorish(),0);
    while(!hist.isGameFinished) {
      const Player pla = board.nextPla();
      TimeControls& tc = left[pla];
      double minTime, recommendedTime, maxTime;
      tc.getTime(board,hist,lagBuffer,minTime,recommendedTime,maxTime);
      testAssert(0 <= minTime && minTime <= maxTime);
      testAssert(0 < recommendedTime && recommendedTime <= maxTime);
      testAssert(maxTime <= tc.mainTimeLeft + periodsTime);
      if(spends) {
        //No increment comes before the turn's last move, so each move leaves the others of its turn their share.
        testAssert(maxTime * std::max(1,GameRules::turn_moves_left(board.pos)) <= tc.mainTimeLeft + 1e-9);
        tc.mainTimeLeft -= maxTime;
      }
      vector<Loc> legal;
      board.getLegalMoveLocs(legal);
      hist.makeBoardMoveAssumeLegal(board,legal[rand.nextUInt((uint32_t)legal.size())],pla,NULL);
      if(board.nextPla() != pla)
        tc.mainTimeLeft += clock.increment;
    }
  }
}

//KataGame fork (abscls-pjbj): the utility of a score, whose table has a side that the game gives, against its closed
//form. KataGo's runScoreTests prints these values on Go's diagrams, with no check.
void Tests::runScoreValueTests() {
  cout << "Running score value tests" << endl;
  const double side = Board().sqrtBoardArea();
  const double scale = 2.0;
  double before = -1.0;
  for(int k = -60; k <= 60; k++) {
    const double score = k * side / 20.0;
    const double value = ScoreValue::whiteScoreValueOfScoreSmoothNoDrawAdjust(score,0.0,scale,side);
    testAssert(before < value && value < 1.0);
    before = value;
    testAssert(std::fabs(value + ScoreValue::whiteScoreValueOfScoreSmoothNoDrawAdjust(-score,0.0,scale,side)) < 1e-12);
    testAssert(std::fabs(ScoreValue::approxWhiteScoreOfScoreValueSmooth(value,0.0,scale,side) - score) < 1e-6 * side);
    testAssert(std::fabs(ScoreValue::expectedWhiteScoreValue(score,0.0,0.0,scale,side) - value) < 0.01);
    //A doubtful lead is worth less than a sure one: by over 0.08 for a lead of a side or more.
    const double doubtful = ScoreValue::expectedWhiteScoreValue(score,2.0*side,0.0,scale,side);
    testAssert(k == 0 ? std::fabs(doubtful) < 0.01 : doubtful * k > 0);
    testAssert(std::fabs(doubtful) < std::fabs(value) - (std::abs(k) >= 20 ? 0.08 : -0.01));
  }
}

//KataGame fork (abscls-pjbj): apart from runLoadModelTests, as it reads a network of Go's.
void Tests::runModelDeclarationTests() {
  //A real v17 model file whose header slots after metaEncoderVersion are patched to 1 parse as
  //declaring preferPassAliveUnderSuicideRules and preferExcludeTerritoryAdjacentToAtari - the engine
  //side of the model-declaration handshake that lets the corresponding auto modes turn on. The same
  //slot layout is what export_model_pytorch.py writes.
  {
    const string modelFile = "tests/models/b7c96h6kv3qk32v16tflrs-fson-bnh.bin.gz";
    string uncompressed;
    FileUtils::uncompressAndLoadFileIntoString(modelFile,"",uncompressed);

    size_t binStart = uncompressed.find("@BIN@");
    testAssert(binStart != string::npos);
    const string headerPrefix = uncompressed.substr(0,binStart);
    const string rest = uncompressed.substr(binStart);
    vector<string> tokens = Global::split(headerPrefix);
    //Header layout: name, version, numInputChannels, numInputGlobalChannels, 7 postprocess params,
    //metaEncoderVersion, preferPassAliveUnderSuicideRules, preferExcludeTerritoryAdjacentToAtari,
    //5 unused option slots, then the trunk.
    const size_t passAliveSlot = 12;
    const size_t excludeTerritorySlot = 13;
    testAssert(tokens.size() > 19);
    testAssert(tokens[1] == "17");
    testAssert(tokens[11] == "0");
    testAssert(tokens[passAliveSlot] == "0");
    testAssert(tokens[excludeTerritorySlot] == "0");
    testAssert(tokens[19] == "trunk");

    auto parseWithSlot = [&](size_t slot, const string& slotValue) {
      vector<string> patched = tokens;
      patched[slot] = slotValue;
      string contents = Global::concat(patched," ") + " " + rest;
      std::istringstream in(contents);
      return ModelDesc(in,"",true);
    };
    auto parseThrows = [&](size_t slot, const string& slotValue) {
      bool threw = false;
      try {
        ModelDesc desc = parseWithSlot(slot,slotValue);
      }
      catch(const StringError&) {
        threw = true;
      }
      return threw;
    };

    {
      ModelDesc desc = parseWithSlot(passAliveSlot,"0");
      testAssert(desc.modelVersion == 17);
      testAssert(!desc.preferPassAliveUnderSuicideRules);
      testAssert(!desc.preferExcludeTerritoryAdjacentToAtari);
    }
    {
      ModelDesc desc = parseWithSlot(passAliveSlot,"1");
      testAssert(desc.modelVersion == 17);
      testAssert(desc.preferPassAliveUnderSuicideRules);
      testAssert(!desc.preferExcludeTerritoryAdjacentToAtari);
    }
    {
      ModelDesc desc = parseWithSlot(excludeTerritorySlot,"1");
      testAssert(desc.modelVersion == 17);
      testAssert(!desc.preferPassAliveUnderSuicideRules);
      testAssert(desc.preferExcludeTerritoryAdjacentToAtari);
    }
    testAssert(parseThrows(passAliveSlot,"2"));
    testAssert(parseThrows(excludeTerritorySlot,"2"));
    cout << "model declaration parsing okay" << endl;
  }
}
