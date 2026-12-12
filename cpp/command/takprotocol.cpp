// Tak's engine protocol, Takumi's: Enclosure's and Blueprints' (command/enclosureprotocol.cpp,
// command/blueprintsprotocol.cpp, the engine repository's docs/design/04-notation-and-protocol.md), version 0.9.0, with
// Tak's fields and PTN's moves. See takprotocol.h. The engine repository's games/tak/docs/design/12-browser-module.md
// gives the fields and the reasons.
//
// Requests (each has an "id", echoed in its reply; an error reply is {"id", "error", "field"}, and "reasons" for a
// position that no game reaches):
//   {"action": "query_version"}                       the protocol, the build, the search (the first build that
//                                                     searched as this one), the model, the rules, the draw rule, the
//                                                     sizes, the opening, the komi trained, the trained outputs
//   {"action": "load_model", "path"?, "name", "settings"}
//                                                     a network: the file at "path" (the native engine), else the
//                                                     model buffer; settings override the base settings
//   {"action": "describe", "position" | "size", "komi", "moves"}
//                                                     the position for a board (each square's stack, the reserves, the
//                                                     flats on top, the mover, the ply, the move number, the draw
//                                                     clock, the outcome), every legal move, and "check": whether a
//                                                     game can reach "position", with reasons
//                                                     (game/tak/positioncheck.h). The analysis refuses a position that
//                                                     no game reaches. With "facts", the exact facts that it asks
//                                                     for (below)
//   {"action": "describe_game", ..., "from"?}        every position of the game from "from" on, with the moves played
//                                                     once: the board's fields, the move to each position and whether
//                                                     it flattened a wall. With "facts", each position's facts
//   {"action": "play", ..., "move"}                  whether the move is legal, whether it flattened a wall, the new
//                                                     position and its outcome
//   {"position" | "size", "komi", "moves", "maxVisits", ...}
//                                                     an analysis (no action), as KataGo's analysis engine; with
//                                                     "slice": {"visits": N} or {"ms": T}, one slice of it at a time
//   {"action": "continue"}                           the next slice of the search with this id
//   {"action": "terminate", "terminateId"}           ends that search; its last results, "terminated": true
// The facts of a review, each only on request ("facts": {...}; game/tak/tinue.h and game/tak/facts.h):
//   "tak": true          each player's moves that make its road at once (the player who does not move: as if the
//                        mover passed); in describe_game, "missedRoad": the move to the position was no road win, and
//                        its mover had one (null for the first position)
//   "roads": true        each player's road groups with the edges they touch, the empty squares where a flat makes
//                        its road, and the fewest placements that make its road with one such path (placements only)
//   "tinue": true | {"plies", "quietPlies", "nodes", "tree", "attacker"}
//                        whether the attacker (default: the mover) forces a road against every defence within the
//                        plies: "proven" with the plies and the proof tree to the depth "tree", "none", or "not proven"
//                        at the node limit
//   "stacks": [squares]  each stack's pieces, its player, and each stack move that it has with what the move changes
// A position is "position" (TPS, with the draw clock as an optional fourth field) or "size" (a size's standard start,
// default 6), then "moves", each a move in PTN in any spelling that the rules part reads (tak::parse_ptn: any case, F,
// a count of 1, the drops of one step, and the marks * ' " ! ?). A move "pass" gives the position with the other player
// to move (passTurn): the rules have no pass, so it is refused in the opening's two plies and after the game's end. The
// komi (default 0) is a multiple of half a flat, added to Black's flat count. Every move that the engine gives is in
// PTN's short form (tak::GameRules::action_text): no F, no count of 1, no drops when one step drops all the pieces, and
// no marks (a1, Sb3, Cc4, c3>, 3b2+12). describe_game gives a pass as "pass".
// Every win chance and score is from White's side, White the first player (KataGo's Black). A draw (a flat tie after
// komi, the 50-ply rule) is KataGo's no result: the win chance counts it as half a win, and "drawChance" gives its
// chance, for the root and for each candidate. The score is the flat margin, White's flats on top minus Black's and the
// komi, which the network learns from the games that ended by the flat count only. "scoreLead" is the lead in flats,
// with a network whose file marks its lead as trained: null, for the root and each candidate, when no komi within 15
// flats makes the position even (findsEvenKomi). Another network's "scoreLead" means nothing, and "trained" leaves it
// out.
// Results are reproducible, as Enclosure's: each evaluation's symmetry comes from its cache key, and the search's
// random numbers from the query's "seed" and the position.
//
#include "../command/takprotocol.h"

#include "../core/global.h"
#include "../core/config_parser.h"
#include "../core/logger.h"
#include "../core/rand.h"
#include "../core/sha2.h"
#include "../core/timer.h"
#include "../game/board.h"
#include "../game/boardhistory.h"
#include "../game/tak/facts.h"
#include "../game/tak/gamerules.h"
#include "../game/tak/positioncheck.h"
#include "../game/tak/tinue.h"
#include "../neuralnet/nneval.h"
#include "../program/play.h"
#include "../program/playutils.h"
#include "../program/setup.h"
#include "../search/search.h"
#include "../search/searchnode.h"
#include "../external/nlohmann_json/json.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <sstream>
#include <type_traits>
#include <vector>

using json = nlohmann::json;
using std::string;
using std::vector;
using Pos = tak::Position;
namespace check = tak::position_check;

#ifndef KATAGAME_NETWORK_BOARD_LEN
#error "Takumi needs KATAGAME_NETWORK_BOARD_LEN from the trainer module's MAX_BOARD_LEN"
#endif
static_assert(std::is_same<GameRules, tak::GameRules>::value, "the protocol of Tak's build");

namespace {

// The interface's version (design 04, "Versioning"): 0.8.0, as Blueprints' build, whose position check it has
// (describe gives the check, and the analysis of a position that no game reaches is refused with the reasons), and
// 0.8.1 for the review's facts: describe's and describe_game's optional "facts", which a request without it does not
// change. It has no views of the board, so a query's "rootViews" changes nothing. Its "drawChance" is a field that a
// client of 0.8.0 does not know, and ignores. 0.8.2 accepts the move "pass" (passTurn), which 0.8.1 refused. 0.8.3
// adds the road chances, "roadWinChance" and "roadLossChance", to the root and each move of an analysis, and to the
// trained list, when the network has the ending head and the backend computes it (abscls-shfz.49). A client of 0.8.2
// ignores them. 0.9.0 gives the lead (abscls-shfz.51): with a network whose file marks its lead as trained, "scoreLead"
// is in the trained list, and it is null, not a number, where the position has no even komi. A client of 0.8 expects a
// number there, so the change is a breaking one.
const char* PROTOCOL = "0.9.0";
// The first build that searched as this one does (design 04, "The same search"), given as each reply's "search". A
// change that can alter an analysis reply sets it to "", and the build then names itself. After that build's release,
// it takes the released build's name.
const char* SEARCH_SINCE = "";
const int DEFAULT_VISITS = 500;
const char* RULES = "playtak";         // playtak's rules (games/tak/docs/design/02-rules.md)
const char* DRAW_RULE = "50-ply";      // a draw after 50 plies with no placement and no flattening (tak::FIFTY_PLIES)
const char* PLAYERS[2] = {"white", "black"};
const char* KINDS[3] = {"flat", "wall", "capstone"};  // tak::FLAT, tak::WALL, tak::CAP

struct Process {
  string baseConfig, build = "unknown";
};
Process P;

// A network that the caller holds and lends through a reader (modelReader): its size, SHA-256 and reader.
struct PendingReader {
  size_t len = 0;
  string sha256;
  std::function<size_t(size_t, char*, size_t)> read;
};

struct Engine {
  vector<char> pending;         // a network's bytes, written by the caller (modelBuffer), until load_model reads them
  PendingReader pendingReader;  // or the caller's reader of them (modelReader)
  string modelName, modelSha;
  size_t modelBytes = 0;
  Logger* logger = nullptr;
  ConfigParser* cfg = nullptr;
  NNEvaluator* nnEval = nullptr;
  Search* search = nullptr;
  SearchParams params;
};
Engine E;

struct Fail {
  string field, why;
  json reasons = nullptr;  // the position check's reasons, for a position that no game reaches
};

json errorReply(const json& id, const Fail& f) {
  json r = {{"id", id}, {"error", f.why}};
  if(!f.field.empty())
    r["field"] = f.field;
  if(!f.reasons.is_null())
    r["reasons"] = f.reasons;
  return r;
}

const json* field(const json& q, const char* key) {
  auto it = q.find(key);
  return it == q.end() ? nullptr : &*it;
}

// A query's option such as "includeOwnership": true only when given as true.
bool flag(const json& q, const char* key) {
  const json* b = field(q, key);
  return b != nullptr && b->is_boolean() && b->get<bool>();
}

// A game of a request: the front's board and history, the komi, and the position check of the start (the position
// before the moves, which are checked as legal moves): none for a size's standard start.
struct Game {
  Board board;
  BoardHistory hist;
  double komi = 0;
  vector<check::Reason> reasons;
  int played = 0;  // the request's moves, each "pass" too: the analysis's "turnNumber"
  Player pla() const { return board.nextPla(); }  // the player to move, as the history takes it
};

json reasonsJson(const vector<check::Reason>& reasons) {
  json out = json::array();
  for(const auto& r : reasons)
    out.push_back({{"code", r.code}, {"text", r.text}, {"squares", r.squares}});
  return out;
}

json positionCheck(const Game& g) { return {{"possible", g.reasons.empty()}, {"reasons", reasonsJson(g.reasons)}}; }

// The rules field is optional, and anything but playtak's rules is refused. The size comes from the position or from
// "size", not from KataGo's fields.
bool checkVariant(const json& q, Fail& f) {
  if(const json* r = field(q, "rules"))
    if(!r->is_string() || r->get<string>() != RULES) {
      f = {"rules", string("the only rules are \"") + RULES + "\""};
      return false;
    }
  for(const char* key : {"boardXSize", "boardYSize"})
    if(field(q, key) != nullptr) {
      f = {key, "the board's size is the position's, or \"size\""};
      return false;
    }
  return true;
}

// The query's start: "position" (TPS), else "size"'s standard start (default 6). A TPS that the rules part cannot hold
// as a position is refused: with the check's reasons when its pieces or its opening say that no game reaches it, else
// with the format's error.
bool readStart(const json& q, Game& g, Pos& start, Fail& f) {
  const json* p = field(q, "position");
  const json* s = field(q, "size");
  if(p != nullptr && s != nullptr) {
    f = {"size", "a query gives \"position\" or \"size\", not both"};
    return false;
  }
  if(p != nullptr) {
    if(!p->is_string()) {
      f = {"position", "a position is TPS, a string"};
      return false;
    }
    const string text = p->get<string>();
    std::istringstream tps(text);
    string board;
    tps >> board;
    const int size = int(std::count(board.begin(), board.end(), '/')) + 1;
    if(size > tak::MAX_LEN && size <= 8) {
      f = {"size", "this build reads boards up to " + std::to_string(tak::MAX_LEN) + "x" +
                     std::to_string(tak::MAX_LEN)};
      return false;
    }
    string why;
    check::Counts counts;
    const bool counted = check::read_counts(text, counts);
    if(counted)
      g.reasons = check::check(counts);
    if(!tak::GameRules::parse_position(text, start, why)) {
      if(counted && !g.reasons.empty())
        f = {"position", g.reasons[0].text, reasonsJson(g.reasons)};
      else
        f = {"position", why};
      return false;
    }
    return true;
  }
  int size = tak::STANDARD_LEN;
  if(s != nullptr) {
    if(!s->is_number_integer() || *s < tak::MIN_LEN || *s > tak::MAX_LEN) {
      f = {"size", "the size is " + std::to_string(tak::MIN_LEN) + " to " + std::to_string(tak::MAX_LEN) +
                     ", the squares of a side"};
      return false;
    }
    size = s->get<int>();
  }
  tak::GameRules::new_game(size, size, start);
  return true;
}

// The query's komi (default 0): a multiple of half a flat, added to Black's flat count, at most the board's squares.
bool readKomi(const json& q, int size, double& komi, Fail& f) {
  komi = 0;
  const json* k = field(q, "komi");
  if(k == nullptr)
    return true;
  const string why = "the komi is a multiple of half a flat, added to Black's flat count, from -" +
                     std::to_string(size * size) + " to " + std::to_string(size * size);
  if(!k->is_number()) {
    f = {"komi", why};
    return false;
  }
  komi = k->get<double>();
  if(!std::isfinite(komi) || std::fabs(komi) > size * size || 2 * komi != std::round(2 * komi)) {
    f = {"komi", why};
    return false;
  }
  return true;
}

// Plays one legal action in g, through the front.
void playAction(Game& g, int action) {
  g.hist.makeBoardMoveAssumeLegal(g.board, Board::moveLocOfAction(action), g.pla(), nullptr);
}

// Starts g's front at p: its history starts there, and the game's turn number counts from p's ply, so the move
// temperature's early phase is the game's.
void startFront(Game& g, const Pos& p, const Rules& rules) {
  g.board.setPosition(p);
  g.hist.clear(g.board, g.pla(), rules, 0);
  g.hist.setInitialTurnNumber(p.ply);
}

// The move "pass": the name of the position with the other player to move, as the sites' shared code names a pass
// (games/tak/docs/design/12-browser-module.md, "Decision: the other player to move"). It is the rules part's name of
// its action that is never legal.
const string PASS = tak::GameRules::action_text(tak::GameRules::PASS_ACTION);

// Why p has no position with the other player to move, or "" when it has one. The opening's two plies each place a
// flat of the opponent's colour, so a pass there gives a position that no game reaches, and a game that is over has no
// player to move.
string passRefusal(const Pos& p) {
  if(tak::GameRules::terminal(p))
    return "the game is over";
  if(p.ply < 2)
    return "the opening has no pass: the first two plies each place a flat of the opponent's colour";
  return "";
}

// The position after "pass", for a position that passRefusal does not refuse. The facts' pass (tak::tinue::passed):
// the board, the reserves and the draw clock stay, and the ply goes up by one, so the other player moves and the move
// number follows. The squares of the last moves (the network's history planes) take a move that touched no square, as
// a move shifts them, so that each plane keeps its player. The front's history starts again from this position, at its
// ply.
void passTurn(Game& g) {
  std::unique_ptr<Pos> q(new Pos(tak::tinue::passed(g.board.pos)));
  for(int h = tak::HISTORY - 1; h > 0; h--) {
    q->historyLeft[h] = q->historyLeft[h - 1];
    q->historyLanded[h] = q->historyLanded[h - 1];
  }
  q->historyLeft[0] = q->historyLanded[0] = 0;
  const Rules rules = g.hist.rules;
  startFront(g, *q, rules);
}

// The query's position: its start, then "moves", into g. "each", if given, gets the position before the moves (with
// the action -1) and the position after each move, with its action (tak::GameRules::PASS_ACTION after "pass").
bool buildPosition(const json& q, Game& g, Fail& f, const std::function<void(const Pos&, int)>& each = nullptr) {
  if(!checkVariant(q, f))
    return false;
  std::unique_ptr<Pos> start(new Pos());
  if(!readStart(q, g, *start, f) || !readKomi(q, start->size, g.komi, f))
    return false;
  Rules rules = Rules::getTrompTaylorish();
  rules.komi = float(g.komi);
  startFront(g, *start, rules);
  if(each)
    each(g.board.pos, -1);
  if(const json* moves = field(q, "moves")) {
    if(!moves->is_array()) {
      f = {"moves", "moves is a list of moves in PTN"};
      return false;
    }
    for(size_t i = 0; i < moves->size(); i++) {
      const json& m = (*moves)[i];
      if(m.is_string() && m.get<string>() == PASS) {
        const string refusal = passRefusal(g.board.pos);
        if(!refusal.empty()) {
          f = {"moves", "move " + std::to_string(i) + ": " + refusal};
          return false;
        }
        passTurn(g);
        if(each)
          each(g.board.pos, tak::GameRules::PASS_ACTION);
        continue;
      }
      string why = "moves are strings";
      const int action = m.is_string() ? tak::GameRules::parse_action(g.board.pos, m.get<string>(), &why) : -1;
      if(action < 0) {
        f = {"moves", "move " + std::to_string(i) + ": " + why};
        return false;
      }
      playAction(g, action);
      if(each)
        each(g.board.pos, action);
    }
    g.played = int(moves->size());
  }
  return true;
}

// A square's stack: its pieces from the bottom to the top, each [colour, kind]. Only the top piece can be a wall or a
// capstone.
json piecesJson(const Pos& p, int i) {
  json pieces = json::array();
  for(int depth = p.height[i] - 1; depth >= 0; depth--)
    pieces.push_back({PLAYERS[tak::colour_at(p, i, depth)], KINDS[depth == 0 ? tak::kind_at(p, i) : tak::FLAT]});
  return pieces;
}

// Each occupied square's stack, by its square in PTN.
json stacksJson(const Pos& p) {
  json stacks = json::object();
  for(int y = 0; y < p.size; y++)
    for(int x = 0; x < p.size; x++) {
      const int i = tak::point(x, y);
      if(p.height[i] != 0)
        stacks[tak::square_name(i)] = piecesJson(p, i);
    }
  return stacks;
}

// The end of the game, or null: the winner ("white", "black", or null for a draw), the kind of ending (the rules part's
// end_kind_name: "road win", "flat win", "flat tie", "50-ply draw") and PTN's result (R-0, 0-R, F-0, 0-F, 1/2-1/2).
json outcome(const Pos& p, double komi) {
  if(!tak::GameRules::terminal(p))
    return nullptr;
  const GameInterface::GameEnd end = tak::GameRules::game_end(p, komi);
  const char* mark = p.end == tak::ROAD ? "R" : "F";
  const string result = end.result > 0 ? string(mark) + "-0" : end.result < 0 ? "0-" + string(mark) : "1/2-1/2";
  return {
    {"winner", end.result > 0 ? json(PLAYERS[0]) : end.result < 0 ? json(PLAYERS[1]) : json(nullptr)},
    {"kind", tak::GameRules::end_kind_name(end.kind)},
    {"result", result},
  };
}

json byPlayer(int white, int black) { return {{PLAYERS[0], white}, {PLAYERS[1], black}}; }

// The fields of a position that a board shows: describe's, without the legal moves and the check.
json boardFields(const Pos& p, double komi) {
  return {
    {"position", tak::GameRules::position_text(p)},
    {"size", p.size},
    {"mover", PLAYERS[tak::GameRules::next_player(p)]},
    {"ply", p.ply},
    {"moveNumber", p.ply / 2 + 1},
    {"drawClock", p.drawClock},
    {"stacks", stacksJson(p)},
    {"reserves",
     {{PLAYERS[0], {{"stones", p.stones[0]}, {"capstones", p.capstones[0]}}},
      {PLAYERS[1], {{"stones", p.stones[1]}, {"capstones", p.capstones[1]}}}}},
    {"flats", byPlayer(tak::popcount(tak::flats(p, 0)), tak::popcount(tak::flats(p, 1)))},
    {"outcome", outcome(p, komi)},
  };
}

// Whether the action that took `before` to `after` flattened a wall: a stack move whose last piece, a capstone, landed
// on a wall. Only that move lands on a wall. A pass flattens nothing.
bool flattened(const Pos& before, const Pos& after, int action) {
  return action != tak::GameRules::PASS_ACTION && tak::action_channel(action) >= 3 &&
         (before.walls & after.historyLanded[0]) != 0;
}

// Every legal move of p in PTN's short form, sorted.
vector<string> legalMoves(const Pos& p) {
  vector<int> actions;
  tak::GameRules::legal_actions(p, actions);
  vector<string> legal;
  for(int a : actions)
    legal.push_back(tak::GameRules::action_text(a));
  std::sort(legal.begin(), legal.end());
  return legal;
}

// The exact facts of a review (games/tak/docs/design/12-browser-module.md, "Decision: the exact facts"), which describe
// and describe_game give only on request: "facts" in the request, an object of the facts wanted.
struct FactsRequest {
  bool any = false, tak = false, roads = false, tinue = false;
  tak::tinue::Settings solver;  // the tinue's plies, quietPlies and nodes
  int tree = 3;                // the plies of the proof tree in the reply
  int attacker = -1;           // the tinue's attacker: -1 for the player to move
  vector<string> stacks;       // the squares whose stacks' facts are wanted
};

// The solver's defaults and bounds (the measures are in design 12, "The solver's cost"): taks only, as Topaz, to 13
// plies. A search of quiet moves found no more proofs there, for far more nodes.
const int TINUE_PLIES = 13;
const int TINUE_QUIET_PLIES = 0;
const uint64_t TINUE_NODES = 100000;
const int TINUE_MOST_PLIES = 25;
const uint64_t TINUE_MOST_NODES = TINUE_NODES;
const uint64_t TINUE_TREE_NODES = 10000;  // the move nodes of the reply, across every position of one request

// A square's index from its name in PTN ("c3") on a board of the side n, or -1.
int squareIndex(const string& name, int n) {
  if(name.size() != 2 || name[0] < 'a' || name[0] >= 'a' + n || name[1] < '1' || name[1] >= '1' + n)
    return -1;
  return tak::point(name[0] - 'a', name[1] - '1');
}

// A whole number of a request in [lo, hi], into out; false when it is given and is not one.
bool readBounded(const json& o, const char* key, long long lo, long long hi, long long& out) {
  const json* v = field(o, key);
  if(v == nullptr)
    return true;
  if(!v->is_number_integer() || v->get<long long>() < lo || v->get<long long>() > hi)
    return false;
  out = v->get<long long>();
  return true;
}

// The request's "facts", if given, on a board of the side n.
bool readFacts(const json& q, int n, FactsRequest& r, Fail& f) {
  const json* fq = field(q, "facts");
  if(fq == nullptr)
    return true;
  const string shape =
    "facts is an object: \"tak\", \"roads\" (true), \"tinue\" (true or its settings), \"stacks\" (squares)";
  if(!fq->is_object()) {
    f = {"facts", shape};
    return false;
  }
  r.any = true;
  for(auto it = fq->begin(); it != fq->end(); ++it) {
    const string& key = it.key();
    const json& v = it.value();
    if(key == "tak" || key == "roads") {
      if(!v.is_boolean()) {
        f = {"facts", key + " is true or false"};
        return false;
      }
      (key == "tak" ? r.tak : r.roads) = v.get<bool>();
    } else if(key == "stacks") {
      if(!v.is_array()) {
        f = {"facts", "stacks is a list of squares in PTN"};
        return false;
      }
      for(const json& s : v)
        if(!s.is_string() || squareIndex(s.get<string>(), n) < 0) {
          f = {"facts", "stacks: " + s.dump() + " is not a square of this board"};
          return false;
        } else
          r.stacks.push_back(s.get<string>());
    } else if(key == "tinue") {
      r.solver.plies = TINUE_PLIES;
      r.solver.quietPlies = TINUE_QUIET_PLIES;
      r.solver.nodes = TINUE_NODES;
      if(v.is_boolean()) {
        r.tinue = v.get<bool>();  // true: the defaults
        continue;
      } else if(v.is_object()) {
        long long plies = TINUE_PLIES, quiet = TINUE_QUIET_PLIES, nodes = (long long)TINUE_NODES, tree = r.tree;
        if(!readBounded(v, "plies", 1, TINUE_MOST_PLIES, plies) ||
           !readBounded(v, "quietPlies", 0, TINUE_MOST_PLIES, quiet) ||
           !readBounded(v, "nodes", 1, (long long)TINUE_MOST_NODES, nodes) ||
           !readBounded(v, "tree", 0, TINUE_MOST_PLIES, tree)) {
          f = {"facts", "tinue: plies (1 to " + std::to_string(TINUE_MOST_PLIES) + "), quietPlies, tree (0 to " +
                          std::to_string(TINUE_MOST_PLIES) + ") and nodes (1 to " + std::to_string(TINUE_MOST_NODES) +
                          ") are whole numbers"};
          return false;
        }
        r.solver.plies = int(plies);
        r.solver.quietPlies = int(quiet);
        r.solver.nodes = uint64_t(nodes);
        r.tree = int(tree);
        if(const json* a = field(v, "attacker")) {
          if(!a->is_string() || (*a != PLAYERS[0] && *a != PLAYERS[1])) {
            f = {"facts", "tinue: attacker is \"white\" or \"black\""};
            return false;
          }
          r.attacker = *a == PLAYERS[0] ? 0 : 1;
        }
        for(auto s = v.begin(); s != v.end(); ++s)
          if(s.key() != "plies" && s.key() != "quietPlies" && s.key() != "nodes" && s.key() != "tree" &&
             s.key() != "attacker") {
            f = {"facts", "tinue's settings are plies, quietPlies, nodes, tree and attacker, not " + s.key()};
            return false;
          }
      } else {
        f = {"facts", "tinue is true, false or an object of its settings"};
        return false;
      }
      r.tinue = true;
    } else {
      f = {"facts", "the facts are tak, roads, tinue and stacks, not " + key};
      return false;
    }
  }
  return true;
}

json squaresJson(uint64_t m) {
  json out = json::array();
  for(; m; m &= m - 1)
    out.push_back(tak::square_name(__builtin_ctzll(m)));
  return out;
}

json movesJson(const vector<int>& actions) {
  vector<string> out;
  for(int a : actions)
    out.push_back(tak::GameRules::action_text(a));
  std::sort(out.begin(), out.end());
  return out;
}

// The position with `who` to move: p itself, or p with the other player to move (the facts of the player who does not
// move are those of a pass, which the rules do not have).
Pos withMover(const Pos& p, int who) { return tak::GameRules::next_player(p) == who ? p : tak::tinue::passed(p); }

// "tak": each player's moves that make its road at once, the mover's now and the other's if the mover passed. In
// describe_game, "missedRoad" says whether the move to this position was not a road win of its mover, who had one.
json takJson(const Pos& p, const Pos* before, int action) {
  json out = json::object();
  vector<int> wins;
  for(int who = 0; who < 2; who++) {
    tak::tinue::road_wins(withMover(p, who), wins);
    out[PLAYERS[who]] = movesJson(wins);
  }
  if(before != nullptr) {
    if(action < 0)
      out["missedRoad"] = nullptr;
    else {
      tak::tinue::road_wins(*before, wins);
      out["missedRoad"] = !wins.empty() && std::find(wins.begin(), wins.end(), action) == wins.end();
    }
  }
  return out;
}

// The edges that a road group touches, by their rank's number or their file's letter: "1" and the top rank's number,
// "a" and the last file's letter.
json edgesJson(int edges, int n) {
  json out = json::array();
  const string names[4] = {std::to_string(n), "1", string(1, char('a' + n - 1)), "a"};
  for(int d : {3, 2, 1, 0})  // the first file, the last file, the first rank, the top rank
    if(edges & (1 << d))
      out.push_back(names[d]);
  return out;
}

// "roads": each player's road groups with their edges, the empty squares where a flat completes its road, and the
// fewest placements that make its road, with one such path.
json roadsJson(const Pos& p) {
  json out = json::object();
  for(int who = 0; who < 2; who++) {
    json groups = json::array();
    for(const tak::facts::Group& g : tak::facts::groups(p, who))
      groups.push_back({{"squares", squaresJson(g.squares)}, {"edges", edgesJson(g.edges, p.size)}});
    const tak::facts::Placements fp = tak::facts::fewest_placements(p, who);
    out[PLAYERS[who]] = {
      {"groups", std::move(groups)},
      {"completing", squaresJson(tak::roads(p, who).completing)},
      {"fewestPlacements", fp.count < 0 ? json(nullptr)
                                        : json({{"count", fp.count}, {"squares", squaresJson(fp.squares)},
                                                {"counts", "placements only"}})},
    };
  }
  return out;
}

// "stacks": each asked square's stack, or null for an empty square: its pieces, the player on top, whether that player
// moves now, and each stack move that it has (now, or after a pass of the mover) with what it changes: the top of each
// square that it touches (null for a square that it empties), the flats on top after it, whether it flattens a wall,
// and the outcome.
json stackJson(const Pos& p, int i, double komi) {
  if(p.height[i] == 0)
    return nullptr;
  const int owner = tak::colour_at(p, i, 0);
  const Pos q = withMover(p, owner);
  json spreads = json::array();
  vector<int> actions;
  if(q.ply >= 2 && !tak::GameRules::terminal(q))
    tak::GameRules::legal_actions(q, actions);
  for(int a : actions) {
    if(tak::action_point(a) != i || tak::action_channel(a) < 3)
      continue;
    std::unique_ptr<Pos> r(new Pos(q));
    tak::GameRules::play(*r, a);
    json tops = json::object();
    for(uint64_t m = r->historyLanded[0] | tak::bit(i); m; m &= m - 1) {
      const int j = __builtin_ctzll(m);
      tops[tak::square_name(j)] =
        r->height[j] == 0 ? json(nullptr) : json({PLAYERS[tak::colour_at(*r, j, 0)], KINDS[tak::kind_at(*r, j)]});
    }
    spreads.push_back({
      {"move", tak::GameRules::action_text(a)},
      {"tops", std::move(tops)},
      {"flats", byPlayer(tak::popcount(tak::flats(*r, 0)), tak::popcount(tak::flats(*r, 1)))},
      {"flattened", flattened(q, *r, a)},
      {"outcome", outcome(*r, komi)},
    });
  }
  return {
    {"pieces", piecesJson(p, i)},
    {"player", PLAYERS[owner]},
    {"toMove", tak::GameRules::next_player(p) == owner},
    {"spreads", std::move(spreads)},
  };
}

// An attacker's node of a proof tree: its move, whether it makes the road, and every defence after it (null where the
// tree that was asked for ends, or after the road).
json proofJson(const tak::tinue::ProofNode& a, bool attack) {
  json out = {{"move", tak::GameRules::action_text(a.action)}, {"road", a.road}};
  const char* below = attack ? "defences" : "answer";
  if(a.road || a.cut)
    out[below] = nullptr;
  else if(attack) {
    json ds = json::array();
    for(const auto& d : a.children)
      ds.push_back(proofJson(d, false));
    out[below] = std::move(ds);
  } else
    out[below] = a.children.empty() ? json(nullptr) : proofJson(a.children[0], true);
  return out;
}

// "tinue": whether the attacker (the player to move, or the request's) forces a road against every defence within the
// plies, by the solver of game/tak/tinue.h. "proven" with the fewest plies and the proof tree, "none" when the search
// ended with no proof, "not proven" at the node limit.
json tinueJson(const Pos& p, const FactsRequest& r, uint64_t& nodesLeft, uint64_t& treeLeft, Fail& f) {
  const int attacker = r.attacker >= 0 ? r.attacker : tak::GameRules::next_player(p);
  std::unique_ptr<tak::tinue::Solver> s(new tak::tinue::Solver());
  s->settings = r.solver;
  s->settings.nodes = nodesLeft;
  const tak::tinue::Status status = nodesLeft == 0 ? tak::tinue::NOT_PROVEN : s->solve(p, attacker);
  nodesLeft -= s->created;
  static const char* STATUS[3] = {"proven", "none", "not proven"};
  json out = {
    {"attacker", PLAYERS[attacker]},
    {"status", STATUS[status]},
    {"plies", status == tak::tinue::PROVEN ? json(s->plies) : json(nullptr)},
    {"nodes", s->created},
    {"settings",
     {{"plies", r.solver.plies}, {"quietPlies", r.solver.quietPlies}, {"nodes", r.solver.nodes}, {"tree", r.tree}}},
    {"tree", nullptr},
  };
  if(status == tak::tinue::PROVEN && r.tree > 0) {
    tak::tinue::ProofNode root;
    if(!s->proof(r.tree, root, treeLeft)) {
      f = {"facts", "tinue proof trees exceed 10000 move nodes: reduce tree or request fewer positions"};
      return nullptr;
    }
    if(tak::GameRules::next_player(p) == attacker)
      out["tree"] = proofJson(root.children[0], true);
    else {
      json ds = json::array();
      for(const auto& d : root.children)
        ds.push_back(proofJson(d, false));
      out["tree"] = {{"defences", std::move(ds)}};
    }
  }
  return out;
}

// The facts that the request asks for, of the position p. `before` and `action`, in describe_game, are the position
// before and the move to p (null and -1 for its first position).
json factsJson(const Pos& p, double komi, const FactsRequest& r, const Pos* before, int action,
               uint64_t& nodesLeft, uint64_t& treeLeft, Fail& f) {
  json out = json::object();
  if(r.tak)
    out["tak"] = takJson(p, before, action);
  if(r.roads)
    out["roads"] = roadsJson(p);
  if(r.tinue) {
    out["tinue"] = tinueJson(p, r, nodesLeft, treeLeft, f);
    if(!f.why.empty())
      return nullptr;
  }
  if(!r.stacks.empty()) {
    json stacks = json::object();
    for(const string& s : r.stacks)
      if(!stacks.contains(s))
        stacks[s] = stackJson(p, squareIndex(s, p.size), komi);
    out["stacks"] = std::move(stacks);
  }
  return out;
}

json describe(const json& q) {
  std::unique_ptr<Game> g(new Game());
  Fail f;
  if(!buildPosition(q, *g, f))
    return errorReply(q["id"], f);
  FactsRequest facts;
  if(!readFacts(q, g->board.pos.size, facts, f))
    return errorReply(q["id"], f);
  const Pos& p = g->board.pos;
  json reply = boardFields(p, g->komi);
  reply["id"] = q["id"];
  reply["check"] = positionCheck(*g);
  reply["legal"] = legalMoves(p);
  if(facts.any) {
    uint64_t nodesLeft = facts.solver.nodes, treeLeft = TINUE_TREE_NODES;
    reply["facts"] = factsJson(p, g->komi, facts, nullptr, -1, nodesLeft, treeLeft, f);
    if(!f.why.empty())
      return errorReply(q["id"], f);
  }
  return reply;
}

// Every position of a game in one request: the start and "moves" as describe's, played once. "from" (default 0) is
// the first position in the reply: 0 is the position before the moves, k the position after k moves. Each position
// has the board's fields (boardFields), the move to it in PTN's short form or "pass" ("move") and whether it flattened
// a wall ("flattened"). Those two are null for the position before the moves.
json describeGame(const json& q) {
  int from = 0;
  if(const json* fr = field(q, "from")) {
    const json* moves = field(q, "moves");
    const long long n = moves != nullptr && moves->is_array() ? (long long)moves->size() : 0;
    if(!fr->is_number_integer() || fr->get<long long>() < 0 || fr->get<long long>() > n)
      return errorReply(q["id"], {"from", "from is the first position's index: 0 to the number of moves"});
    from = fr->get<int>();
  }
  json positions = json::array();
  std::unique_ptr<Pos> before(new Pos());
  std::unique_ptr<Game> g(new Game());
  // With "facts", each position in the reply and the one before it, with the move between them (-1 for the first), for
  // the facts once the board's side is known to be valid.
  const bool wantFacts = field(q, "facts") != nullptr;
  vector<Pos> kept, previous;
  vector<int> moves;
  int k = 0;
  const auto each = [&](const Pos& p, int action) {
    if(k >= from) {
      json r = boardFields(p, g->komi);
      r["move"] = action < 0 ? json(nullptr) : json(tak::GameRules::action_text(action));
      r["flattened"] = action < 0 ? json(nullptr) : json(flattened(*before, p, action));
      positions.push_back(std::move(r));
      if(wantFacts) {
        kept.push_back(p);
        previous.push_back(*before);
        moves.push_back(action);
      }
    }
    *before = p;
    k++;
  };
  Fail f;
  if(!buildPosition(q, *g, f, each))
    return errorReply(q["id"], f);
  FactsRequest facts;
  if(!readFacts(q, g->board.pos.size, facts, f))
    return errorReply(q["id"], f);
  if(facts.any) {
    uint64_t nodesLeft = facts.solver.nodes, treeLeft = TINUE_TREE_NODES;
    for(size_t i = 0; i < kept.size(); i++) {
      positions[i]["facts"] = factsJson(kept[i], g->komi, facts, &previous[i], moves[i], nodesLeft, treeLeft, f);
      if(!f.why.empty())
        return errorReply(q["id"], f);
    }
  }
  return {{"id", q["id"]}, {"positions", std::move(positions)}};
}

json play(const json& q) {
  std::unique_ptr<Game> g(new Game());
  Fail f;
  if(!buildPosition(q, *g, f))
    return errorReply(q["id"], f);
  const json* m = field(q, "move");
  if(m == nullptr || !m->is_string())
    return errorReply(q["id"], {"move", "play needs a move"});
  if(m->get<string>() == PASS)
    return {{"id", q["id"]}, {"legal", false},
            {"why", "the rules have no pass: \"pass\" in moves gives the position with the other player to move"}};
  string why;
  const int action = tak::GameRules::parse_action(g->board.pos, m->get<string>(), &why);
  if(action < 0)
    return {{"id", q["id"]}, {"legal", false}, {"why", why}};
  std::unique_ptr<Pos> before(new Pos(g->board.pos));
  playAction(*g, action);
  return {
    {"id", q["id"]},
    {"legal", true},
    {"move", tak::GameRules::action_text(action)},
    {"flattened", flattened(*before, g->board.pos, action)},
    {"position", tak::GameRules::position_text(g->board.pos)},
    {"outcome", outcome(g->board.pos, g->komi)},
  };
}

string searchName() {
  return SEARCH_SINCE[0] != '\0' ? string(SEARCH_SINCE) : P.build;
}

json engineTag() {
  return {{"protocol", PROTOCOL}, {"build", P.build}, {"search", searchName()},
          {"model", E.modelSha.empty() ? json(nullptr) : json(E.modelSha)}};
}

json modelInfo() {
  return {{"name", E.modelName}, {"sha256", E.modelSha}, {"bytes", E.modelBytes}};
}

json queryVersion(const json& q) {
  // The outputs that every network of Tak trains: the draw is a class of its own, and the score trains on flat endings.
  json trained = json::array({"winrate", "drawChance", "scoreSelfplay", "scoreStdev", "policy", "ownership"});
  // The road chances come from the ending head, which only some networks have (design 12, "Decision: the road chances
  // and the lead").
  if(E.nnEval != nullptr && E.nnEval->computesEndingHead()) {
    trained.push_back("roadWinChance");
    trained.push_back("roadLossChance");
  }
  // The lead, only when the network's file marks it as trained (export_model_pytorch.py -lead-trained).
  if(E.nnEval != nullptr && E.nnEval->modelMarksLeadTrained())
    trained.push_back("scoreLead");
  // The games that the network trains on: the sizes, the opening and each size's komi (the means of its draws, and the
  // range that a komi is clipped to), as Tak's run sets them (games/tak/docs/design/04-board-sizes-and-komi.md,
  // selfplay_tak.cfg). A site refuses a game outside them.
  const json komi = {
    {"5", {{"means", {0}}, {"min", -15}, {"max", 15}}},
    {"6", {{"means", {0, 2}}, {"min", -15}, {"max", 15}}},
  };
  return {
    {"id", q["id"]}, {"protocol", PROTOCOL}, {"build", P.build}, {"search", searchName()},
    {"model", E.nnEval != nullptr ? modelInfo() : json(nullptr)}, {"rules", RULES}, {"drawRule", DRAW_RULE},
    {"sizes", {5, 6}}, {"opening", tak::OPENING_NAMES[tak::SWAP]}, {"komi", komi}, {"trained", trained},
  };
}

string sha256(const vector<char>& bytes) {
  char hash[65];
  SHA2::get256(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), hash);  // of every byte
  return hash;
}

json loadModel(const json& q) {
  const json* path = field(q, "path");
  if(path != nullptr && !path->is_string())
    return errorReply(q["id"], {"path", "path is a model file's path"});
  vector<char> fileBytes;
  if(path != nullptr) {
    std::ifstream in(path->get<string>(), std::ios::binary);
    if(!in)
      return errorReply(q["id"], {"path", "cannot read " + path->get<string>()});
    fileBytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  else {
#ifdef MODEL_FROM_MEMORY
    if(E.pending.empty() && !E.pendingReader.read)
      return errorReply(q["id"], {"", "no network: give a path, or fill the model buffer first"});
#else
    return errorReply(q["id"], {"path", "this build loads a network from a file: give its path"});
#endif
  }
  // By default each evaluation's symmetry from its cache key, so that the same request gives the same result (design
  // 04, "Reproducible analysis"); then the base settings and the request's settings, which can change it (a later line
  // wins).
  string text = "nnSymmetryFromHash = true\n" + P.baseConfig + "\n";
  if(const json* s = field(q, "settings")) {
    if(!s->is_object())
      return errorReply(q["id"], {"settings", "settings is an object of analysis settings"});
    for(auto it = s->begin(); it != s->end(); ++it) {
      const string value = it.value().is_string() ? it.value().get<string>() : it.value().dump();
      text += it.key() + " = " + value + "\n";
    }
  }
  delete E.search;
  E.search = nullptr;
  delete E.nnEval;
  E.nnEval = nullptr;
  delete E.cfg;
  string file;
  if(path != nullptr) {
    E.modelSha = sha256(fileBytes);
    E.modelBytes = fileBytes.size();
    file = path->get<string>();
  }
  else if(E.pendingReader.read) {
    // The caller's bytes, read where it holds them: the module never copies the whole network.
    E.modelSha = E.pendingReader.sha256;
    E.modelBytes = E.pendingReader.len;
#ifdef MODEL_FROM_MEMORY
    ModelDesc::registerInMemoryModelReader("engine", E.pendingReader.len, E.pendingReader.read);
#endif
    E.pendingReader = PendingReader();
    file = "memory:engine";
  }
  else {
    E.modelSha = sha256(E.pending);
    E.modelBytes = E.pending.size();
#ifdef MODEL_FROM_MEMORY
    ModelDesc::registerInMemoryModel("engine", E.pending.data(), E.pending.size());
#endif
    file = "memory:engine";
  }
  std::istringstream in(text);
  E.cfg = new ConfigParser(in, true);
  E.cfg->applyAlias("numSearchThreadsPerAnalysisThread", "numSearchThreads");
  if(E.logger == nullptr)
    E.logger = new Logger(nullptr, false, false, false);
  const json* name = field(q, "name");
  E.modelName = name != nullptr && name->is_string() ? name->get<string>() : (path != nullptr ? file : "");
  E.params = Setup::loadSingleParams(*E.cfg, Setup::SETUP_FOR_ANALYSIS);
  // As many evaluations at once as search threads; a batch size named in the settings is taken as it is.
  const Setup::MaxBatchSizeRequest batch = E.cfg->contains("nnMaxBatchSize")
    ? Setup::MaxBatchSizeRequest::explicitSize(E.cfg->getInt("nnMaxBatchSize", 1, 65536))
    : Setup::MaxBatchSizeRequest::fromConcurrency();
  Rand seedRand("engine");
  E.nnEval = Setup::initializeNNEvaluator(
    "engine", file, "", *E.cfg, *E.logger, seedRand, std::max(1, E.params.numThreads), GameRules::MAX_BOARD_LEN,
    GameRules::MAX_BOARD_LEN, batch, false, false, Setup::SETUP_FOR_ANALYSIS
  );
  if(path == nullptr) {
    // The evaluator holds what it took from the network, and each load_model brings its own: the bytes go now.
    vector<char>().swap(E.pending);
#ifdef MODEL_FROM_MEMORY
    ModelDesc::registerInMemoryModel("engine", nullptr, 0);
#endif
  }
  E.search = new Search(E.params, E.nnEval, E.logger, "engine");
  return {{"id", q["id"]}, {"model", modelInfo()}};
}

// KataGo's names of the draw's share (a no result) -> the protocol's: "drawChance" beside "winrate", and the network's
// "rawDrawChance" beside "rawWinrate". KataGo's scoreMean repeats scoreLead: it goes.
void renameFields(json& j) {
  if(j.contains("noResultValue")) {
    j["drawChance"] = j["noResultValue"];
    j.erase("noResultValue");
  }
  if(j.contains("rawNoResultProb")) {
    j["rawDrawChance"] = j["rawNoResultProb"];
    j.erase("rawNoResultProb");
  }
  j.erase("scoreMean");
}

// The road chances of design 12 ("Decision: the road chances and the lead"), from the search's average of the ending
// head (Search::getAverageTreeEnding: "endingLog", the log of each class's chance from White's side, Tak's classes:
// 0 White's road, 1 Black's road, 2 White's flat win, 3 Black's flat win, 4 a flat tie, 5 the 50-ply rule), scaled to
// the searched win and loss: roadWinChance = W x P(White's road) / (P(White's road) + P(White's flat win)), with
// W = winrate - drawChance / 2, and roadLossChance alike with Black's and L = 1 - winrate - drawChance / 2. Each ratio
// is the stable softmax of the two log-chances. Call it after renameFields. The array goes.
static_assert(NNPos::ENDING_CLASSES == 6, "Tak's six ending classes (game/tak/gameencoding.h)");
void addRoadChances(json& j) {
  if(!j.contains("endingLog"))
    return;
  const vector<double> logs = j["endingLog"].get<vector<double>>();
  j.erase("endingLog");
  if(logs.size() != (size_t)NNPos::ENDING_CLASSES || !j.contains("winrate") || !j.contains("drawChance"))
    throw StringError("the ending head's average has " + std::to_string(logs.size()) + " classes, or no win chance");
  const double winrate = j["winrate"].get<double>();
  const double draw = j["drawChance"].get<double>();
  if(!std::isfinite(winrate) || !std::isfinite(draw))
    throw StringError("Cannot scale road chances to a nonfinite win or draw chance");
  const double win = std::max(0.0, winrate - draw / 2.0);
  const double loss = std::max(0.0, 1.0 - winrate - draw / 2.0);
  // The share of the road in one player's win, from the two log-chances: m = max(r, f), exp(r - m) / (exp(r - m) +
  // exp(f - m)). Both -infinity (neither ending anywhere in the tree) is an error, unless the win is 0.
  auto roadShare = [](double r, double f, double chance) {
    const double m = std::max(r, f);
    if(std::isnan(r) || std::isnan(f) || m > 1e-9 || (m == -std::numeric_limits<double>::infinity() && chance > 0.0))
      throw StringError("the ending head's average gives no ratio of road to flat win");
    if(m == -std::numeric_limits<double>::infinity())
      return 0.0;
    const double er = exp(r - m), ef = exp(f - m);
    return er / (er + ef);
  };
  j["roadWinChance"] = Global::roundDynamic(win * roadShare(logs[0], logs[2], win), 8);
  j["roadLossChance"] = Global::roundDynamic(loss * roadShare(logs[1], logs[3], loss), 8);
}

// The lead's availability (design 12, "Decision: the road chances and the lead"). Self-play measures a position's lead
// as the komi that makes it even, inside a bracket of komis, by searches of 6 visits (PlayUtils::computeLead). A
// position that a road decides has no such komi. The check is that bracket's two ends: one search of 6 visits at komi
// -15 and one at +15 (the range that Tak's run clips a komi to, selfplay_tak.cfg).
const float LEAD_CHECK_KOMI = 15.0f;
const int64_t LEAD_CHECK_VISITS = 6;

// Whether the searched win-loss values at the two ends show an even komi between them: they differ in sign, or exactly
// one is 0. Two zeros show none: no komi changes the result, as in a draw by the 50-ply rule.
bool valuesCross(double low, double high) {
  const int a = (low > 0) - (low < 0), b = (high > 0) - (high < 0);
  return a != b;
}

// Each check's searches have a new object with a constant seed, so the analysis's search keeps its state. They use the
// analysis's settings with no noise (PlayUtils::getWhiteScoreValues, as self-play). So the answer depends on the
// position, the network and the settings alone. The evaluations go through the shared cache, whose keys hold the komi.
// Each query clears the analysis tree after ending any slices, so default reply tests cannot expose tree reuse.
// The protocol has no pondering request, but its optional search-value cache must stay separate too.
// With the default single thread and no noise, the seed changes only bookkeeping hashes and mutex indices, not values.
bool findsEvenKomi(const Game& g) {
  SearchParams p = E.params;
  p.wideRootNoise = 0.0;
  p.maxTime = 1e20;
  p.nodeTableShardsPowerOfTwo = 8;  // a tree of 6 visits
  Search search(p, E.nnEval, E.logger, "leadcheck");
  double values[2];
  for(int end = 0; end < 2; end++) {
    BoardHistory hist = g.hist;
    hist.setKomi(end == 0 ? -LEAD_CHECK_KOMI : LEAD_CHECK_KOMI);
    values[end] = PlayUtils::getWhiteScoreValues(
      &search, g.board, hist, g.pla(), LEAD_CHECK_VISITS, OtherGameProperties()).winLossValue;
  }
  return valuesCross(values[0], values[1]);
}

// The query's "seed" as text (default 0): a string as it is, a non-negative integer in decimal (analyze checks it).
string seedText(const json& q) {
  const json* s = field(q, "seed");
  return s == nullptr ? "0" : s->is_string() ? s->get<string>() : std::to_string(s->get<uint64_t>());
}

// An analysis query's reply from the search's tree as it is now (during a search in slices, or after it). KataGo's move
// strings are Tak's protocol text, PTN's short form (tak::GameRules::protocol_text), so the moves need no change.
// noLead: the position has no even komi, so no lead either (findsEvenKomi), and each "scoreLead" is null.
json analysisReply(const json& q, const Game& g, bool during, bool noLead) {
  int pvLen = 15;
  if(const json* l = field(q, "analysisPVLen"))
    if(l->is_number_integer())
      pvLen = std::max(0, l->get<int>());
  json out;
  // White's side (KataGo's Black), and each move's and the root's draw share (includeNoResultValue).
  // The ending head's averages, for the road chances, when the network has the head (abscls-shfz.49).
  const bool ending = E.nnEval->computesEndingHead();
  if(!E.search->getAnalysisJson(P_BLACK, pvLen, false, false, flag(q, "includeOwnership"), false,
                                flag(q, "includeMovesOwnership"), false, flag(q, "includePVVisits"), true, out, ending))
    return errorReply(q["id"], {"", "the search gave no analysis"});
  for(json& mi : out["moveInfos"]) {
    renameFields(mi);
    addRoadChances(mi);
  }
  json rootInfo = std::move(out["rootInfo"]);
  renameFields(rootInfo);
  addRoadChances(rootInfo);
  if(noLead) {
    rootInfo["scoreLead"] = nullptr;
    for(json& mi : out["moveInfos"])
      mi["scoreLead"] = nullptr;
  }
  rootInfo["currentPlayer"] = PLAYERS[g.pla() == P_BLACK ? 0 : 1];
  json reply = {
    {"id", q["id"]}, {"isDuringSearch", during}, {"turnNumber", g.played}, {"engine", engineTag()},
    {"rootInfo", std::move(rootInfo)}, {"moveInfos", std::move(out["moveInfos"])},
  };
  if(flag(q, "chooseMove") && !during) {
    // The move KataGo's GTP engine would play (Search::getChosenMoveLoc): a draw over the play selection values with
    // the chosen-move temperature. Its seed comes from the query's "seed" (default 0) and the position, never from
    // earlier requests (design 04, "Reproducible analysis"), so the same request draws the same move.
    Rand rand("chosenMove:" + seedText(q) + ":" + g.board.pos_hash.toString());
    const Loc loc = E.search->getChosenMoveLoc(rand);
    reply["chosenMove"] =
      loc == Board::NULL_LOC ? json(nullptr) : json(tak::GameRules::action_text(Board::actionOfMoveLoc(loc)));
  }
  if(flag(q, "includePolicy")) {
    // The root's network policy over every legal move, highest first.
    static float probs[NNPos::MAX_NN_POLICY_SIZE];
    if(E.search->getPolicy(probs)) {
      vector<int> legal;
      tak::GameRules::legal_actions(g.board.pos, legal);
      vector<std::pair<double, string>> rows;
      for(int a : legal)
        rows.push_back({probs[E.search->getPos(Board::moveLocOfAction(a))], tak::GameRules::action_text(a)});
      std::stable_sort(rows.begin(), rows.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
      json policy = json::array();
      for(const auto& [prob, name] : rows)
        policy.push_back({name, Global::roundDynamic(prob, 8)});
      reply["policy"] = std::move(policy);
    }
  }
  if(out.contains("ownership"))
    reply["ownership"] = std::move(out["ownership"]);  // per square, index y * size + x (rank 1 first), White's side
  return reply;
}

// A search in slices (design 04, "Search in slices"): the query that started it, its game, and where it is. The
// playouts are run as runWholeSearch runs them (search.cpp), only paused between slices, so the slices of a search
// add up to one whole search of the same visits.
struct Running {
  json query;
  std::unique_ptr<Game> game;
  SearchThread* thread = nullptr;
  int64_t maxVisits = 0, nonPlayoutVisits = 0, playouts = 0;
  int64_t sliceVisits = 0;  // 0: by time
  double sliceSeconds = 0;
  bool noLead = false;  // the lead check's answer, made once before the search
};
Running* RUN = nullptr;

void endRunning() {
  if(RUN == nullptr)
    return;
  E.search->endManualSearch(*RUN->thread);
  delete RUN->thread;
  delete RUN;
  RUN = nullptr;
}

// One slice of the running search; its reply. When the search reaches its visits, it ends.
json runSlice() {
  Running& r = *RUN;
  ClockTimer timer;
  int64_t done = 0;
  while(r.playouts + r.nonPlayoutVisits < r.maxVisits) {
    if(r.sliceVisits > 0 ? done >= r.sliceVisits : (done >= 1 && timer.getSeconds() >= r.sliceSeconds))
      break;
    const double left = double(r.maxVisits - r.playouts - r.nonPlayoutVisits);
    if(E.search->runSinglePlayout(*r.thread, left)) {
      r.playouts++;
      done++;
    }
  }
  const bool during = r.playouts + r.nonPlayoutVisits < r.maxVisits;
  const json reply = analysisReply(r.query, *r.game, during, r.noLead);
  if(!during)
    endRunning();
  return reply;
}

json analyze(const json& q) {
  if(E.search == nullptr)
    return errorReply(q["id"], {"", "no network loaded (load_model)"});
  std::unique_ptr<Game> g(new Game());
  Fail f;
  if(!buildPosition(q, *g, f))
    return errorReply(q["id"], f);
  // A position that no game reaches gives numbers that mean nothing: refused, with its reasons (design 04).
  if(!g->reasons.empty())
    return errorReply(q["id"], {"position", g->reasons[0].text, reasonsJson(g->reasons)});
  if(tak::GameRules::terminal(g->board.pos))
    return errorReply(q["id"], {"position", "the game is over"});
  int visits = DEFAULT_VISITS;
  if(const json* v = field(q, "maxVisits")) {
    if(!v->is_number_integer() || v->get<int>() < 1)
      return errorReply(q["id"], {"maxVisits", "maxVisits is a positive integer"});
    visits = v->get<int>();
  }
  SearchParams p = E.params;
  double maxTime = 1e20;
  if(const json* o = field(q, "overrideSettings")) {
    if(!o->is_object())
      return errorReply(q["id"], {"overrideSettings", "overrideSettings is an object"});
    for(auto it = o->begin(); it != o->end(); ++it) {
      if(it.key() == "maxTime") {
        if(!it.value().is_number() || it.value().get<double>() <= 0)
          return errorReply(q["id"], {"overrideSettings", "maxTime is in seconds, positive"});
        maxTime = it.value().get<double>();
        continue;
      }
      // The chosen move's settings, with the ranges KataGo's config reader allows (Setup::loadParams).
      const struct { const char* key; double* value; double lo, hi; } choice[] = {
        {"chosenMoveTemperature", &p.chosenMoveTemperature, 0.0, 5.0},
        {"chosenMoveTemperatureEarly", &p.chosenMoveTemperatureEarly, 0.0, 5.0},
        {"chosenMoveTemperatureHalflife", &p.chosenMoveTemperatureHalflife, 0.1, 100000.0},
        {"chosenMoveTemperatureOnlyBelowProb", &p.chosenMoveTemperatureOnlyBelowProb, 0.0, 1.0},
        {"chosenMoveSubtract", &p.chosenMoveSubtract, 0.0, 1.0e10},
        {"chosenMovePrune", &p.chosenMovePrune, 0.0, 1.0e10},
      };
      bool known = false;
      for(const auto& c : choice) {
        if(it.key() != c.key)
          continue;
        known = true;
        if(!it.value().is_number() || it.value().get<double>() < c.lo || it.value().get<double>() > c.hi)
          return errorReply(q["id"], {"overrideSettings", it.key() + " is a number from " + Global::doubleToString(c.lo) +
                                                            " to " + Global::doubleToString(c.hi)});
        *c.value = it.value().get<double>();
      }
      if(!known)
        return errorReply(q["id"], {"overrideSettings", "the settings are maxTime and the chosenMove* settings, not " +
                                                          it.key()});
    }
  }
  const json* seed = field(q, "seed");
  if(seed != nullptr && !seed->is_string() && !seed->is_number_unsigned())
    return errorReply(q["id"], {"seed", "seed is a string or a non-negative integer"});
  int64_t sliceVisits = 0;
  double sliceSeconds = 0;
  const json* slice = field(q, "slice");
  if(slice != nullptr) {
    const json* sv = slice->is_object() ? field(*slice, "visits") : nullptr;
    const json* sm = slice->is_object() ? field(*slice, "ms") : nullptr;
    if(sv != nullptr && sv->is_number_integer() && sv->get<int64_t>() > 0)
      sliceVisits = sv->get<int64_t>();
    else if(sm != nullptr && sm->is_number() && sm->get<double>() > 0)
      sliceSeconds = sm->get<double>() / 1000.0;
    else
      return errorReply(q["id"], {"slice", "slice is {\"visits\": N} or {\"ms\": T}, positive"});
    if(maxTime < 1e20)
      return errorReply(q["id"], {"overrideSettings", "a search in slices has no maxTime: stop it by terminate"});
  }
  endRunning();  // one search at a time: a new query ends the one before
  // A network without the mark pays for no check, and its reply keeps the number that KataGo gives.
  const bool noLead = E.nnEval->modelMarksLeadTrained() && !findsEvenKomi(*g);
  p.maxVisits = visits;
  p.maxPlayouts = (int64_t)1 << 50;
  p.maxTime = maxTime;
  E.search->setParams(p);
  // As KataGo's analysis engine: the search keeps ownership only when asked (analysis.cpp).
  E.search->setAlwaysIncludeOwnerMap(flag(q, "includeOwnership") || flag(q, "includeMovesOwnership"));
  E.search->setPosition(g->pla(), g->board, g->hist);
  // Root noise draws from the search thread's random numbers. KataGo seeds them with the engine's seed, the position
  // and the count of searches begun (search.cpp, makeSeed). Seeded with the query's "seed" in place of the engine's,
  // and the count reset, the same request draws the same noise whatever came before (design 04, "Reproducible
  // analysis"). A search in slices keeps one thread, so its draws are those of one whole search.
  E.search->randSeed = "analysis:" + seedText(q);
  E.search->numSearchesBegun = 0;
  if(slice == nullptr) {
    E.search->runWholeSearch(g->pla());
    return analysisReply(q, *g, false, noLead);
  }
  RUN = new Running{q, std::move(g), nullptr, visits, 0, 0, sliceVisits, sliceSeconds, noLead};
  E.search->beginSearch(false);
  RUN->nonPlayoutVisits = E.search->getRootVisits();
  RUN->thread = new SearchThread(0, *E.search);
  return runSlice();
}

// "continue" and "terminate" name the running search by its query's id ("terminate" also takes KataGo's terminateId).
bool isRunning(const json& id) { return RUN != nullptr && RUN->query["id"] == id; }

json continueQuery(const json& q) {
  if(!isRunning(q["id"]))
    return errorReply(q["id"], {"id", "no search in slices runs with this id"});
  return runSlice();
}

json terminateQuery(const json& q) {
  const json id = q.contains("terminateId") ? q["terminateId"] : q["id"];
  if(!isRunning(id))
    return errorReply(q["id"], {"terminateId", "no search in slices runs with this id"});
  json reply = analysisReply(RUN->query, *RUN->game, false, RUN->noLead);
  reply["terminated"] = true;
  endRunning();
  return reply;
}

json handleJson(const string& text) {
  json q = json::parse(text, nullptr, false);
  if(q.is_discarded() || !q.is_object())
    return {{"error", "the request is not a JSON object"}};
  if(!q.contains("id"))
    return {{"error", "the request has no id"}, {"field", "id"}};
  const json* action = field(q, "action");
  if(action == nullptr)
    return analyze(q);
  const string a = action->is_string() ? action->get<string>() : "";
  if(a == "query_version") return queryVersion(q);
  if(a == "load_model") { endRunning(); return loadModel(q); }
  if(a == "describe") return describe(q);
  if(a == "describe_game") return describeGame(q);
  if(a == "play") return play(q);
  if(a == "continue") return continueQuery(q);
  if(a == "terminate") return terminateQuery(q);
  return errorReply(q["id"], {"action", "unknown action: " + action->dump()});
}

}  // namespace

void TakProtocol::setup(const string& configText, const string& build) {
  P.baseConfig = configText;
  P.build = build;
}

vector<string> TakProtocol::unusedSettings() {
  return E.cfg == nullptr ? vector<string>() : E.cfg->unusedKeys();
}

char* TakProtocol::modelBuffer(size_t len) {
  E.pendingReader = PendingReader();
  E.pending.assign(std::max<size_t>(len, 1), 0);
  return E.pending.data();
}

void TakProtocol::modelReader(
  size_t len, const string& sha256, const std::function<size_t(size_t, char*, size_t)>& read
) {
  vector<char>().swap(E.pending);
  E.pendingReader.len = len;
  E.pendingReader.sha256 = sha256;
  E.pendingReader.read = read;
}

string TakProtocol::handle(const string& request) {
  return handleJson(request).dump();
}
