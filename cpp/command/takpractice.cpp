// Tak's practice bot, the session of both hosts (command/takpractice.h; the engine repository's
// games/tak/docs/design/12-browser-module.md, "The practice bot").
//
// The response is GTP's: "= TEXT" or "? ERROR", then a blank line. The moves are PTN: play takes any spelling that the
// rules part reads (game/tak/gamerules.h, parse_action: a count of 1, the drops of one step, a flattening's star), and
// genmove gives the short form (action_text: no count of 1, no drops when one step drops all, no star), as the engine
// protocol gives its moves. COLOR is b or w: b is KataGo's Black, Tak's White, who moves first; w is Tak's Black. The
// words "black" and "white" are refused, as KataGo's reader takes them for the other side of Tak. The commands:
// - tak-start SEED [THREADS]: starts the session with the host's network and SEED (decimal, up to 2^64 - 1) for the
//   search's and the symmetries' random numbers. THREADS (default 1) is the search threads, up to the host's: 1 in the
//   one-thread browser module.
// - tak-bot-info: one JSON line with the interface's version, the build, the rules, the network (name, SHA-256, bytes)
//   and the settings in force: kata-get-params, the seed, the threads, the board's size (boardSize) and the komi. It
//   works before tak-start too (no network, no settings).
// - boardsize N: a new game on the N x N board, from its standard start (3 to the build's largest board, 6 for the
//   trained networks: 5 or 6). The komi stays.
// - komi K: the komi, a multiple of half a flat, added to Black's flat count, bounded by the board's squares and 15 flats.
//   It stays through clear_board, boardsize and a new start. GTP's komi is Tak's: KataGo's White is Tak's Black.
// - play COLOR MOVE, genmove COLOR, undo, clear_board: KataGo's, with PTN's moves. undo takes back one move.
// - tak-set-game [MOVE ...]: a new game from the standard start of the board's size with the moves played, as
//   clear_board and then play for each move, for a page that reloads its game. undo takes them back as any other
//   moves. A refused move leaves the game as it was.
// - tak-set-position TPS: a new game from a set-up start, a TPS (with the draw clock after it, or not), on the TPS's
//   board, as clear_board starts one from the standard start. undo stops at the start, and the early phase of the move
//   temperature counts the start's plies. A position that no game reaches is refused with the position check's first
//   reason (game/tak/positioncheck.h), as the engine protocol refuses it, and a TPS that does not read with the
//   reader's error. A refused position leaves the game as it was.
// - kata-set-param SETTING VALUE: maxVisits and the chosen move's settings (chosenMoveTemperature and the other
//   chosenMove* settings), each in the range of KataGo's config reader. The browser caps maxVisits at 8192.
// - kata-time_settings ... and time_left COLOR TIME STONES, with a host that takes the clock (the native engine):
//   KataGo's. GTP's clock then sets each search's time.
// - kata-get-param, kata-get-params, protocol_version, name, version, quit: KataGo's. list_commands and known_command
//   answer for the host's list.
// Every other command is refused ("? unknown command"), in both hosts: the browser module has no WebAssembly
// exceptions, so a throw stops it, and KataGo's handlers of other commands throw on their arguments or on files.
// genmove searches until maxVisits or the clock's time, with the tree kept from move to move. Resignation is off
// (forced off at the session's start).
//
// The session keeps the game's position beside GTP's, to read the moves and check them before GTP gets them: Board's
// constructor throws on a size that Tak has not, and the session refuses it first.
#include "../command/takpractice.h"

#include "../command/gtpsession.h"
#include "../core/global.h"
#include "../game/board.h"
#include "../game/rules.h"
#include "../game/tak/gamerules.h"
#include "../game/tak/positioncheck.h"
#include "../external/nlohmann_json/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

using json = nlohmann::json;
using std::string;
using std::vector;
namespace check = tak::position_check;
static_assert(std::is_same<GameRules, tak::GameRules>::value, "Tak's build (KATAGAME_GAME=tak)");

namespace {

// The interface's version, as the other games' practice bots give it (the engine protocol's rules, design 04): the
// same commands, with Tak's boardsize and its start from a TPS.
const char* INTERFACE_VERSION = "0.1.3";
const char* RULES = "playtak";  // as the engine protocol's (command/takprotocol.cpp)

// The commands of every host (the head of this file), and those of a host with a clock. Every other command is refused
// before the engine.
const vector<string> COMMANDS = {
  "protocol_version", "name", "version", "known_command", "list_commands", "quit",
  "tak-start", "tak-bot-info", "tak-set-game", "tak-set-position",
  "boardsize", "clear_board", "komi", "play", "genmove", "undo", "kata-get-param", "kata-get-params", "kata-set-param",
};
const vector<string> CLOCK_COMMANDS = {"kata-time_settings", "time_left"};

// The settings that kata-set-param takes, with the ranges of KataGo's config reader (Setup::loadParams), as the other
// games' practice bots take them.
struct Setting {
  const char* key;
  bool whole;  // a whole number (ConfigParser::getInt64), else a number (getDouble)
  double lo, hi;
};
const Setting SETTINGS[] = {
  {"maxVisits", true, 1.0, double(int64_t(1) << 50)},
  {"chosenMoveTemperature", false, 0.0, 5.0},
  {"chosenMoveTemperatureEarly", false, 0.0, 5.0},
  {"chosenMoveTemperatureHalflife", false, 0.1, 100000.0},
  {"chosenMoveTemperatureOnlyBelowProb", false, 0.0, 1.0},
  {"chosenMoveSubtract", false, 0.0, 1.0e10},
  {"chosenMovePrune", false, 0.0, 1.0e10},
};

TakPractice::Host* HOST = nullptr;
GTPSession* SESSION = nullptr;
TakPractice::Network NETWORK;
uint64_t SEED = 0;
int THREADS = 1;
int SIZE = tak::STANDARD_LEN;  // GTP's board
double KOMI = 0;  // GTP's komi
vector<int> MOVES;  // the session's game since START
tak::Position* START = nullptr;  // the session's start: a standard start, or a set-up start (tak-set-position)
tak::Position* POS = nullptr;  // the position after MOVES, as GTP has it

// A position for the work of one command beside the game's own: a game replayed (tak-set-game) or a set-up start.
tak::Position& scratch() {
  static tak::Position* position = new tak::Position();
  return *position;
}

string ok(const string& text) { return "= " + text + "\n\n"; }
string fail(const string& text) { return "? " + text + "\n\n"; }

string engine(const string& line) {
  bool quit = false;
  return GTPSessions::handle(SESSION, line, quit);
}

// Whether a GTP response is an error ("? TEXT\n\n").
bool failed(const string& response) { return response.empty() || response[0] != '='; }

// The text of a GTP response ("= TEXT\n\n").
string text(const string& response) { return Global::trim(response.size() > 1 ? response.substr(1) : ""); }

// The commands of the host.
vector<string> commands() {
  vector<string> list = COMMANDS;
  if(HOST->clock())
    list.insert(list.end(), CLOCK_COMMANDS.begin(), CLOCK_COMMANDS.end());
  return list;
}

// GTP's colour of the player to move at p.
string colorOf(const tak::Position& p) { return tak::GameRules::next_player(p) == 0 ? "b" : "w"; }

// The player of GTP's colour (0 for b, Tak's White; 1 for w, Tak's Black), or -1 for any other word.
int playerOf(const string& color) {
  const string c = Global::toLower(color);
  return c == "b" ? 0 : c == "w" ? 1 : -1;
}

// The refusal of a move by COLOR at the game's position, or "".
string turnError(const string& color) {
  const int player = playerOf(color);
  if(player < 0)
    return "the colour is b (White, who moves first) or w (Black), not '" + color + "'";
  if(tak::GameRules::terminal(*POS))
    return "the game is over";
  if(player != tak::GameRules::next_player(*POS))
    return "it is " + colorOf(*POS) + "'s turn";
  return "";
}

// The komi's refusal on an N x N board, or "". The largest komi is the board's squares, and at most the fork's range
// of komi and of the score (Rules::MAX_USER_KOMI, 15 flats for Tak), which GTP's komi also checks.
string komiError(double komi, int n) {
  const int largest = std::min(n * n, (int)Rules::MAX_USER_KOMI);
  if(!std::isfinite(komi) || std::fabs(komi) > largest || 2 * komi != std::round(2 * komi))
    return "the komi is a multiple of half a flat, added to Black's flat count, from -" + std::to_string(largest) +
           " to " + std::to_string(largest) + " on the " + std::to_string(n) + "x" + std::to_string(n) + " board";
  return "";
}

// A board size's refusal, or "". A komi in force must fit the board.
string sizeError(int n) {
  if(n < tak::MIN_LEN || n > tak::MAX_LEN)
    return "the size is " + std::to_string(tak::MIN_LEN) + " to " + std::to_string(tak::MAX_LEN) +
           ", the squares of a side";
  if(std::fabs(KOMI) > n * n)
    return "the komi " + Global::doubleToString(KOMI) + " is more than the " + std::to_string(n) + "x" +
           std::to_string(n) + " board's squares: change the komi first";
  return "";
}

// GTP's board to N x N, which sizeError has taken, and a new game on it. GTP's boardsize keeps the game when the size
// does not change, so a clear_board follows.
string resize(int n) {
  if(n != SIZE) {
    const string response = engine("boardsize " + std::to_string(n));
    if(failed(response))
      return response;
    SIZE = n;
  }
  return engine("clear_board");
}

// POS after MOVES, from START.
void replay() {
  *POS = *START;
  for(int a : MOVES)
    tak::GameRules::play(*POS, a);
}

// The session's game from the standard start of the board's size, with no moves.
void newGame() {
  tak::GameRules::new_game(SIZE, SIZE, *START);
  MOVES.clear();
  replay();
}

string start(const vector<string>& args) {
  if(args.size() != 2 && args.size() != 3)
    return fail("usage: tak-start SEED [THREADS]");
  const string notReady = HOST->notReady();
  if(!notReady.empty())
    return fail(notReady);
  uint64_t seed = 0;
  if(!Global::tryStringToUInt64(args[1], seed))
    return fail("the seed is not a whole number: " + args[1]);
  int64_t threads = 1;
  if(args.size() == 3 && (!Global::tryStringToInt64(args[2], threads) || threads < 1 || threads > HOST->maxThreads()))
    return fail(HOST->maxThreads() == 1
                  ? "this build searches with one thread: THREADS is 1, not " + args[2]
                  : "THREADS is a whole number from 1 to " + std::to_string(HOST->maxThreads()) + ", not " + args[2]);
  if(SESSION != nullptr)
    return fail("the session has started; another seed needs a new module or engine process");
  SEED = seed;
  THREADS = int(threads);
  // The session's settings over the host's: GTP's rules (Tak's rules are the game's own: the key only satisfies GTP's
  // reader, as in gtp_tak.cfg), the search threads, the seed, and one network for both sizes. KataGo's GTP loads the
  // network again when the board stops filling the network's board (6x6 to 5x5) while it needs the board to fill it
  // (Setup::initializeNNEvaluator, requireMaxBoardSize). With the setting false, a change of size keeps the network,
  // and the 6x6 board plays with the mask that a smaller board plays with: the same values.
  SESSION = HOST->startEngine({
    {"rules", "tromp-taylor"},
    {"numSearchThreads", std::to_string(THREADS)},
    {"searchRandSeed", "practice:" + std::to_string(seed)},
    {"nnRandSeed", "practice:" + std::to_string(seed)},
    {"requireMaxBoardSize", "false"},
    {"ignoreGTPAndForceKomi", ""},  // Every game's komi comes from the practice client.
    {"allowResignation", "false"},
    {"resignThreshold", "-1.0"},  // GTP reads this whenever allowResignation is present, even when false.
  });
  NETWORK = HOST->network(SESSION);
  START = new tak::Position();
  POS = new tak::Position();
  SIZE = tak::STANDARD_LEN;
  KOMI = 0;
  newGame();
  return ok("");
}

// kata-set-param SETTING VALUE, checked as KataGo's config reader checks it (Global::tryStringToInt64 and
// tryStringToDouble are its parsers), so that KataGo's handler cannot throw.
string setParam(const vector<string>& args, const string& line) {
  if(args.size() != 3)
    return fail("usage: kata-set-param SETTING VALUE");
  for(const Setting& s : SETTINGS) {
    if(args[1] != s.key)
      continue;
    const double hi = args[1] == "maxVisits" && !HOST->clock() ? 8192.0 : s.hi;
    bool good;
    if(s.whole) {
      int64_t x = 0;
      good = Global::tryStringToInt64(args[2], x) && x >= s.lo && x <= hi;
    }
    else {
      double x = 0;
      good = Global::tryStringToDouble(args[2], x) && x >= s.lo && x <= hi;  // NaN fails both comparisons
    }
    if(!good)
      return fail(args[1] + " is " + (s.whole ? "a whole number from " + Global::int64ToString(int64_t(s.lo)) + " to " +
                                                  Global::int64ToString(int64_t(hi))
                                              : "a number from " + Global::doubleToString(s.lo) + " to " +
                                                  Global::doubleToString(hi)));
    return engine(line);
  }
  return fail("the settings are maxVisits and the chosenMove* settings, not " + args[1]);
}

string info() {
  json reply = {{"interface", INTERFACE_VERSION}, {"build", HOST->build()}, {"rules", RULES}, {"config", "gtp_tak.cfg"}};
  if(SESSION == nullptr) {
    reply["network"] = nullptr;
    reply["settings"] = nullptr;
  }
  else {
    reply["network"] = {{"name", NETWORK.name}, {"sha256", NETWORK.sha256}, {"bytes", NETWORK.bytes}};
    const string params = engine("kata-get-params");
    if(failed(params))
      return params;
    json settings = json::parse(text(params), nullptr, false);
    if(!settings.is_object())
      return fail("the engine returned invalid search settings");
    settings["seed"] = std::to_string(SEED);
    settings["threads"] = THREADS;
    settings["boardSize"] = SIZE;
    settings["komi"] = KOMI;
    reply["settings"] = settings;
  }
  return ok(reply.dump());
}

string boardsize(const vector<string>& args) {
  int64_t n = 0;
  if(args.size() != 2 || !Global::tryStringToInt64(args[1], n))
    return fail("usage: boardsize N, a square board of N x N");
  const string why = sizeError(int(std::max<int64_t>(-1, std::min<int64_t>(n, 99))));
  if(!why.empty())
    return fail(why);
  const string response = resize(int(n));
  if(failed(response))
    return response;
  newGame();
  return ok("");
}

string komi(const vector<string>& args, const string& line) {
  double k = 0;
  if(args.size() != 2 || !Global::tryStringToDouble(args[1], k))
    return fail("usage: komi K");
  const string why = komiError(k, SIZE);
  if(!why.empty())
    return fail(why);
  const string response = engine(line);
  if(!failed(response))
    KOMI = k;
  return response;
}

string play(const vector<string>& args) {
  if(args.size() != 3)
    return fail("usage: play COLOR MOVE");
  const string turn = turnError(args[1]);
  if(!turn.empty())
    return fail(turn);
  string why;
  const int action = tak::GameRules::parse_action(*POS, args[2], &why);
  if(action < 0)
    return fail(args[2] + ": " + why);
  const string response = engine("play " + args[1] + " " + tak::GameRules::action_text(action));
  if(failed(response))
    return response;
  tak::GameRules::play(*POS, action);
  MOVES.push_back(action);
  return ok("");
}

// genmove COLOR: GTP's move, in the short form.
string genmove(const vector<string>& args) {
  if(args.size() != 2)
    return fail("usage: genmove COLOR");
  const string turn = turnError(args[1]);
  if(!turn.empty())
    return fail(turn);
  const string response = engine("genmove " + args[1]);
  if(failed(response))
    return response;
  const string move = text(response);
  if(move == "resign")
    return fail("the engine tried to resign");
  int action = -1;
  if(!tak::GameRules::parse_protocol_text(move, action) || !tak::GameRules::is_legal(*POS, action)) {
    // Not a move of the game (a pass): GTP's game goes back to the session's.
    engine("undo");
    return fail("the engine gave no legal move: " + move);
  }
  tak::GameRules::play(*POS, action);
  MOVES.push_back(action);
  return ok(tak::GameRules::action_text(action));
}

string undo() {
  if(MOVES.empty())
    return fail("cannot undo");
  const string response = engine("undo");
  if(failed(response))
    return response;
  MOVES.pop_back();
  replay();
  return ok("");
}

// tak-set-game [MOVE ...]: every move is checked first, from the standard start, so that a refused move changes
// nothing.
string setGame(const vector<string>& args) {
  vector<int> moves;
  tak::Position& p = scratch();
  tak::GameRules::new_game(SIZE, SIZE, p);
  for(size_t i = 1; i < args.size(); i++) {
    string why;
    const int action = tak::GameRules::parse_action(p, args[i], &why);
    if(action < 0)
      return fail("move " + std::to_string(i - 1) + ": " + args[i] + ": " + why);
    tak::GameRules::play(p, action);
    moves.push_back(action);
  }
  const string cleared = engine("clear_board");
  if(failed(cleared))
    return cleared;
  newGame();
  for(size_t i = 0; i < moves.size(); i++) {
    const string response = engine("play " + colorOf(*POS) + " " + tak::GameRules::action_text(moves[i]));
    if(failed(response)) {
      engine("clear_board");
      newGame();
      return fail("move " + std::to_string(i) + ": " + text(response));
    }
    tak::GameRules::play(*POS, moves[i]);
    MOVES.push_back(moves[i]);
  }
  return ok("");
}

// tak-set-position TPS: the TPS follows the command's name. The start is read and checked first, so that a refused
// position changes nothing, as the engine protocol's readStart reads it (command/takprotocol.cpp). GTP's board then
// takes the TPS's size, and GTP's game starts from it (GTPSessions::setStart): its turn number is the start's plies,
// and undo stops there.
string setPosition(const vector<string>& args) {
  if(args.size() < 2)
    return fail("usage: tak-set-position TPS");
  const string tps = Global::concat(args, " ", 1, args.size());
  const int n = int(std::count(args[1].begin(), args[1].end(), '/')) + 1;
  if(n > tak::MAX_LEN && n <= 8)
    return fail("this build reads boards up to " + std::to_string(tak::MAX_LEN) + "x" + std::to_string(tak::MAX_LEN));
  tak::Position& start = scratch();
  string why;
  check::Counts counts;
  vector<check::Reason> reasons;
  const bool counted = check::read_counts(tps, counts);
  if(counted)
    reasons = check::check(counts);
  if(!tak::GameRules::parse_position(tps, start, why))
    return fail(counted && !reasons.empty() ? reasons[0].text : why);
  if(!reasons.empty())
    return fail(reasons[0].text);
  const string sizeWhy = sizeError(start.size);
  if(!sizeWhy.empty())
    return fail(sizeWhy);
  const string response = resize(start.size);
  if(failed(response))
    return response;
  GTPSessions::setStart(SESSION, start);
  *START = start;
  MOVES.clear();
  replay();
  return ok("");
}

}  // namespace

void TakPractice::setHost(Host* host) { HOST = host; }

std::string TakPractice::handle(const std::string& line, bool& quit) {
  quit = false;
  std::istringstream in(line);
  vector<string> args;
  for(string w; in >> w;)
    args.push_back(w);
  if(args.empty())
    return fail("empty command");
  const string& command = args[0];
  const vector<string> known = commands();
  const auto isKnown = [&known](const string& c) { return std::find(known.begin(), known.end(), c) != known.end(); };
  if(!isKnown(command))
    return fail("unknown command");
  if(command == "list_commands") {
    string list;
    for(const string& c : known)
      list += (list.empty() ? "" : "\n") + c;
    return ok(list);
  }
  if(command == "known_command")
    return ok(args.size() == 2 && isKnown(args[1]) ? "true" : "false");
  if(command == "tak-bot-info")
    return info();
  if(command == "tak-start")
    return start(args);
  if(SESSION == nullptr)
    return fail("no session: send tak-start SEED first");
  if(command == "tak-set-game")
    return setGame(args);
  if(command == "tak-set-position")
    return setPosition(args);
  if(command == "boardsize")
    return boardsize(args);
  if(command == "komi")
    return komi(args, line);
  if(command == "play")
    return play(args);
  if(command == "genmove")
    return genmove(args);
  if(command == "undo")
    return undo();
  if(command == "kata-set-param")
    return setParam(args, line);
  if(command == "time_left" && args.size() >= 2 && playerOf(args[1]) < 0)
    return fail("the colour is b (White, who moves first) or w (Black), not '" + args[1] + "'");
  const string response = GTPSessions::handle(SESSION, line, quit);
  if(!failed(response) && command == "clear_board")
    newGame();
  return response;
}

void TakPractice::finish() {
  if(SESSION != nullptr)
    GTPSessions::finish(SESSION);
  SESSION = nullptr;
}
