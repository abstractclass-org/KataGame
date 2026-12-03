#include "../program/humanstarts.h"

#include <cmath>
#include <fstream>
#include <set>
#include <unordered_set>

#include "../core/fileutils.h"
#include "../core/global.h"
#include "../core/test.h"
#include "../external/nlohmann_json/json.hpp"
#include "../program/rootviews.h"

using namespace std;

const char* HumanStarts::FORMAT = "human-starts";
const char* HumanStarts::HINT_FORMAT = "hint-starts";

HumanStarts::Settings HumanStarts::Settings::load(ConfigParser& cfg) {
  Settings s;
  if(cfg.contains("humanStartProb"))
    s.prob = cfg.getDouble("humanStartProb", 0.0, 1.0);
  //Read the file's key either way, so that a config with the starts off raises no unused-key warning.
  if(s.prob > 0.0 || cfg.contains("humanStartsFile"))
    s.file = cfg.getString("humanStartsFile");
  if(s.prob > 0.0 && !Rgsc::keepsStates())
    throw StringError("Human starts: this game gives no state's text (GameInterface::stateText), so it has no file of "
                      "states (humanStartProb must be 0)");
  //KataGame fork (abscls-ump8): the file of hint positions, the same way.
  if(cfg.contains("hintStartProb"))
    s.hintProb = cfg.getDouble("hintStartProb", 0.0, 1.0);
  if(s.hintProb > 0.0 || cfg.contains("hintStartsFile"))
    s.hintFile = cfg.getString("hintStartsFile");
  if(s.hintProb > 0.0 && !Rgsc::keepsStates())
    throw StringError("Hint starts: this game gives no state's text (GameInterface::stateText), so it has no file of "
                      "states (hintStartProb must be 0)");
  if(s.prob + s.hintProb > 1.0)
    throw StringError("humanStartProb + hintStartProb is the share of the games from the two files: at most 1, not " +
                      Global::doubleToString(s.prob + s.hintProb));
  return s;
}

bool HumanStarts::hintAtStart(
  const Board& before, Loc hint, const Board& start, bool views, Loc& loc, string& view, string& why
) {
  const int action = GameInterface::viewAction<GameRules>(before.pos, Board::actionOfMoveLoc(hint), start.pos);
  if(action >= 0) {
    loc = Board::moveLocOfAction(action);
    view.clear();
    return true;
  }
  //The start's rules' view does not hold it: the view of the file's frame, where the hint is its own action.
  const string frame = GameInterface::viewInFrame<GameRules>(start.pos, before.pos);
  if(!views || frame.empty()) {
    why = "the start's rules' view does not hold the hint " + Location::toString(hint, before) +
          (views ? "" : ", and self-play searches no other view (rootViews)");
    return false;
  }
  Board inFrame(start);
  if(!RootViews::setBoardView(inFrame, frame, why))
    return false;
  if(!inFrame.isLegal(hint, inFrame.nextPla(), false)) {
    why = "the hint " + Location::toString(hint, before) + " is not legal in the view " + frame;
    return false;
  }
  loc = hint;
  view = frame;
  return true;
}

HumanStarts::Starts::Starts(bool h)
  :hints(h)
{}

Rgsc::Context HumanStarts::context() {
  return Rgsc::Context::of(0.0f, C_EMPTY, 0.0);
}

void HumanStarts::Starts::load(const string& file) {
  //A line at a time: the file of a run holds about 70 MB.
  ifstream in;
  FileUtils::open(in, file);
  try {
    read(in);
  }
  catch(const StringError& e) {
    throw StringError(string(e.what()) + " (" + file + ")");
  }
}

void HumanStarts::Starts::read(istream& in) {
  entries.clear();
  hintsOfStates.clear();
  weightsOfStates.clear();
  cumulativeWeights.clear();
  numRejected = 0;
  numDuplicates = 0;
  firstRejections.clear();
  const char* format = hints ? HINT_FORMAT : FORMAT;
  const string kind = hints ? "Hint starts" : "Human starts";
  string line;
  bool header = false;
  int64_t lineNumber = 0;
  //A state once, and in a file of hints a state once with each hint.
  unordered_set<uint64_t> keys;
  set<pair<uint64_t, Loc>> hintKeys;
  Board board;
  GameRules::Position p;
  auto reject = [&](const string& why) {
    numRejected++;
    if(firstRejections.size() < 5)
      firstRejections.push_back("line " + Global::int64ToString(lineNumber) + ": " + why);
  };
  while(getline(in, line)) {
    lineNumber++;
    if(Global::trim(line).empty())
      continue;
    nlohmann::json j;
    try {
      j = nlohmann::json::parse(line);
    }
    catch(const nlohmann::json::exception& e) {
      if(!header)
        throw StringError(kind + ": the first line is not the header: " + string(e.what()));
      reject(string("not JSON: ") + e.what());
      continue;
    }
    if(!header) {
      if(!j.is_object() || !j.contains("format") || !j["format"].is_string() || j["format"].get<string>() != format ||
         !j.contains("version") || !j["version"].is_number_integer() || j["version"].get<int>() != VERSION)
        throw StringError(kind + ": the first line is not the header of the format " + format + ", version " +
                          Global::intToString(VERSION));
      header = true;
      continue;
    }
    if(!j.is_object() || !j.contains("state") || !j["state"].is_string() || !j.contains("turn") ||
       !j["turn"].is_number_integer() || j["turn"].get<int64_t>() < 0) {
      reject("not a start (a state's text and its turn number)");
      continue;
    }
    const string state = j["state"].get<string>();
    string why;
    if(!GameInterface::parseState<GameRules>(state, p, why)) {
      reject("the state does not parse: " + why);
      continue;
    }
    board.setPosition(p);
    Rgsc::Entry e = Rgsc::stateEntry(board, context(), j["turn"].get<int64_t>());
    //The state that the text gives must write the same text: the whole state came back.
    if(e.state != state) {
      reject("the state's text comes back as another: " + e.state.substr(0, 120));
      continue;
    }
    if(!hints) {
      if(!keys.insert(e.key).second) {
        numDuplicates++;
        continue;
      }
      entries.push_back(e);
      continue;
    }
    //KataGame fork (abscls-ump8): a hint, a legal action of the state's rules' view other than a pass, in its text
    //(GameInterface::protocolText), and a weight above 0 (1 without one).
    Loc hint;
    if(!j.contains("hint") || !j["hint"].is_string() || !Location::tryOfString(j["hint"].get<string>(), board, hint) ||
       hint == Board::PASS_LOC || hint == Board::NULL_LOC) {
      reject("no hint, or a hint that names no action of the state's rules' view");
      continue;
    }
    if(board.isGameOver() || !board.isLegal(hint, board.nextPla(), false)) {
      reject("the hint " + j["hint"].get<string>() + " is not legal in the state");
      continue;
    }
    double weight = 1.0;
    if(j.contains("weight")) {
      if(!j["weight"].is_number() || !(j["weight"].get<double>() > 0.0) || !std::isfinite(j["weight"].get<double>())) {
        reject("the weight is not a number above 0");
        continue;
      }
      weight = j["weight"].get<double>();
    }
    if(!hintKeys.insert(std::make_pair(e.key, hint)).second) {
      numDuplicates++;
      continue;
    }
    entries.push_back(e);
    hintsOfStates.push_back(hint);
    weightsOfStates.push_back(weight);
    cumulativeWeights.push_back(weight + (cumulativeWeights.empty() ? 0.0 : cumulativeWeights.back()));
  }
  if(!header)
    throw StringError(kind + ": no header line");
  if(entries.empty())
    throw StringError(kind + ": no state kept (" + Global::int64ToString(numRejected) + " rejected)");
}

string HumanStarts::Starts::summary() const {
  string s = Global::uint64ToString(entries.size()) + (hints ? " hints" : " states") + " kept, " +
             Global::int64ToString(numRejected) + " rejected, " + Global::int64ToString(numDuplicates) +
             " duplicates left out";
  if(hints && !weightsOfStates.empty()) {
    //KataGo's effective sample size of its hints' weights (play.cpp's generateCumProbs).
    double sum = 0.0, sumSq = 0.0;
    for(double w : weightsOfStates) {
      sum += w;
      sumSq += w * w;
    }
    s += " (weights sum " + Global::doubleToString(sum) + ", effective sample size " +
         Global::doubleToString(sum * sum / (sumSq + 1e-200)) + ")";
  }
  for(const string& why : firstRejections)
    s += "; " + why;
  return s;
}

//The game's draws at its start (GameInterface::drawStart) on an exact start's board.
static void drawAtStart(Rand& rand, Sgf::PositionSample& start) {
  if constexpr(GameInterface::rules::HasDrawStart<GameRules>::value) {
    GameRules::Position p = start.board.pos;
    GameInterface::drawStart<GameRules>(p, [&rand]() { return rand.nextUInt64(); });
    start.board.setPosition(p);
    start.nextPla = start.board.nextPla();
  }
  else
    (void)rand;
}

bool HumanStarts::Starts::draw(
  Rand& rand, int xSize, int ySize, Rgsc::Entry& entry, Sgf::PositionSample& start, string& why, bool views
) const {
  testAssert(!entries.empty());
  if(!hints) {
    entry = entries[rand.nextUInt((uint32_t)entries.size())];
    if(!Rgsc::startOf(entry, xSize, ySize, start, why))
      return false;
    drawAtStart(rand, start);
    return true;
  }
  //KataGame fork (abscls-ump8): a hint, by its weight, as KataGo draws its hints (rand.nextIndexCumulative).
  const size_t i = rand.nextIndexCumulative(cumulativeWeights.data(), cumulativeWeights.size());
  testAssert(i < entries.size());
  entry = entries[i];
  if(!Rgsc::startOf(entry, xSize, ySize, start, why))
    return false;
  const Board before(start.board);
  drawAtStart(rand, start);
  return hintAtStart(before, hintsOfStates[i], start.board, views, start.hintLoc, start.hintView, why);
}
