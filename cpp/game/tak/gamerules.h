#pragma once
// Tak's rules part of the game interface (game/gameinterface.h): playtak.com's rules on square boards of 3 x 3 to
// 8 x 8 (the engine repository's games/tak/docs/design/02-rules.md, and its research, rules-theory.md, sections 1 and
// 2.1). Tak is James Ernest's and Patrick Rothfuss's game: this code plays its rules for AI and analysis.
//
// - The pieces a player: 3x3 10 stones, 4x4 15, 5x5 21 and 1 capstone, 6x6 30 and 1, 7x7 40 and 2, 8x8 50 and 2. These
//   are the standard counts. A position can start each player with other counts (PTN's tags Flats1, Flats2, Caps1 and
//   Caps2, and playtak's custom pieces): the position keeps them, and the reserves follow from them.
// - A turn places a flat, a wall or a capstone on an empty square, or moves a stack that the player tops. No pass.
// - The opening (the setting opening, SETTINGS): plies 1 and 2 each place one flat of the opponent's colour (swap).
//   Under "double black stack" (playtak's Opening.java, commit 5384347b), ply 1 places two of Black's flats as one
//   stack, both from Black's reserve.
// - A stack move carries at most the board's side. A capstone that moves alone as the last step of a stack move
//   flattens a wall of either colour. Nothing else covers a wall or a capstone.
// - A road (flats and capstones on top that join opposite edges) wins, also a road for the opponent only. A double
//   road wins for the mover. Then a full board, or a player with no stones and no capstones left, ends the game by
//   the flat count: only flats on top count. Then playtak's 50-ply rule: a draw after 50 plies with no placement and
//   no flattening (Game.java, checkStaleGame).
//
// The players: Tak's White moves first, so White is player 0 (KataGo's Black in the code's names) and Black is player
// 1. Komi is the front's (KataGo's rules.komi, in flats, added to the second player's score as playtak adds it to
// Black's): score(p, player) is the player's flats on top, and result(p) is the result without komi. result_with_komi
// gives the result under a komi in half-flats, as playtak and TEI give it, and game_end the end under the front's komi.
//
// The notation is Tak's own: moves in PTN (c3, Sb3, Cc4, 3c3>12), positions in TPS with one more field, the plies
// since the last placement or flattening (TPS does not hold them). The reserves come from the board and the starting
// counts: a position that does not start with the standard counts has a last field of the counts that differ, by PTN's
// tag names (position_text).
//
// Self-play can draw Black's starting stones for each new game (the setting blackStonesShortRelProbs, draw_start): the
// network reads both reserves, so it learns games where Black starts a stone or two short, apart from komi.
//
// An action is one whole move, numbered on the largest board (MAX_LEN): (y * MAX_LEN + x) * CHANNELS + channel
// (games/tak/docs/design/03-moves-and-policy.md). Channels 0, 1 and 2 place a flat, a wall and a capstone on the
// square (channel 0 also places the opponent's flat in the opening). Channel 3 + 4 * pattern + direction moves the
// square's stack: the directions are PTN's +, -, > and < (0 to 3), and a pattern of a pickup of k pieces is
// 2^(k-1) - 1 + code, where bit i - 1 of the (k-1)-bit code is 1 when a step ends after the i-th piece dropped (the
// first piece dropped is the lowest piece carried). A flattening is a stack move whose last step is the capstone alone.
//
// TAK_MAX_BOARD_LEN sets the largest board. A build of katago takes it from its network's board: CMake reads
// MAX_BOARD_LEN of the trainer's module (python/katago/train/games/tak.py), 6 for the first network (255 channels and
// 9,181 actions), and gives it as KATAGAME_NETWORK_BOARD_LEN. The other builds keep 8, so the rules module plays every
// size.
//
// Beyond the rules, a position keeps the squares of each of its last HISTORY moves, for the network's history planes:
// the square that a stack move left, and the squares where pieces landed (a placement's square counts as landed). No
// rule reads them, the one-line position leaves them out, and hash does too (gameencoding.h, input_hash). The state's
// text (state_text) holds them, for RGSC's restarts.

#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../core/hash.h"
#include "../gameinterface.h"

#ifndef TAK_MAX_BOARD_LEN
#ifdef KATAGAME_NETWORK_BOARD_LEN
#if KATAGAME_NETWORK_BOARD_LEN == 0
#error "Tak's katago needs its network's board: MAX_BOARD_LEN of python/katago/train/games/tak.py, beside cpp/"
#endif
#define TAK_MAX_BOARD_LEN KATAGAME_NETWORK_BOARD_LEN
#else
#define TAK_MAX_BOARD_LEN 8
#endif
#endif

namespace tak {

constexpr int MIN_LEN = 3;
constexpr int MAX_LEN = TAK_MAX_BOARD_LEN;
static_assert(MAX_LEN >= MIN_LEN && MAX_LEN <= 8, "Tak's boards are 3 x 3 to 8 x 8");
constexpr int STANDARD_LEN = MAX_LEN < 6 ? MAX_LEN : 6;  // the tournaments' board
constexpr int NUM_POINTS = MAX_LEN * MAX_LEN;
constexpr int NUM_PATTERNS = (1 << MAX_LEN) - 1;  // the drop patterns of a pickup of 1 to MAX_LEN pieces
constexpr int CHANNELS = 3 + 4 * NUM_PATTERNS;
constexpr int PASS = NUM_POINTS * CHANNELS;
constexpr int FIFTY_PLIES = 50;  // playtak's draw: plies with no placement and no flattening
constexpr int HISTORY = 5;       // the last moves whose squares a position keeps

// The pieces a player on each board side (stones, then capstones): the standard counts.
constexpr int STONES[9] = {0, 0, 0, 10, 15, 21, 30, 40, 50};
constexpr int CAPSTONES[9] = {0, 0, 0, 0, 0, 1, 1, 2, 2};
// The most pieces of both players together at the start: a stack's colours fill two words (Position::top, rest).
// 8 x 8's standard pieces are 104.
constexpr int MAX_PIECES = 128;
// The draw of Black's starting stones in self-play (GameRules::draw_start): at most so many stones short, so that Black
// keeps 2 stones on every board, as the double black stack's first ply needs.
constexpr int MAX_STONES_SHORT = 8;

enum Kind { FLAT = 0, WALL = 1, CAP = 2 };  // also the placements' channels
enum End : int8_t { ONGOING = 0, ROAD, FLATS, FIFTY };
// The kinds of ending under a komi (GameRules::game_end). The result gives the winner of a road and of a flat win.
enum EndKind { ROAD_WIN = 0, FLAT_WIN, FLAT_TIE, FIFTY_DRAW };
enum Opening { SWAP = 0, DOUBLE_BLACK_STACK = 1 };

constexpr int DX[4] = {0, 0, 1, -1};
constexpr int DY[4] = {1, -1, 0, 0};
constexpr const char* DIRECTIONS = "+-><";
constexpr const char* OPENING_NAMES[2] = {"swap", "double black stack"};  // PTN's Opening tag, as Opening.java
// PTN's tags of the starting counts (ptn.ninja's, which TEI's options of the same names set): White's stones, Black's
// stones, White's capstones and Black's capstones. PTN's player 1 is White.
constexpr const char* COUNT_TAGS[4] = {"Flats1", "Flats2", "Caps1", "Caps2"};

// The setting opening, for the whole process (GameRules::SETTINGS). The rules read it on ply 1.
inline int opening = SWAP;
// The setting blackStonesShortRelProbs, for the whole process (GameRules::SETTINGS): entry k is the relative
// probability that a new game of self-play starts Black k stones short of the standard count (GameRules::draw_start).
// One entry, the default, draws nothing.
inline std::vector<double> black_stones_short = {1.0};

constexpr int point(int x, int y) { return y * MAX_LEN + x; }
constexpr uint64_t bit(int i) { return uint64_t(1) << i; }
inline int popcount(uint64_t b) { return __builtin_popcountll(b); }

inline int action_point(int action) { return action / CHANNELS; }
inline int action_channel(int action) { return action % CHANNELS; }
inline int place_action(int i, int kind) { return i * CHANNELS + kind; }
inline int spread_action(int i, int direction, int pattern) { return i * CHANNELS + 3 + 4 * pattern + direction; }
// A stack move's channel (3 or more): its pattern and its direction.
inline int channel_pattern(int channel) { return (channel - 3) / 4; }
inline int channel_direction(int channel) { return (channel - 3) % 4; }

// A pattern's pickup: k for patterns 2^(k-1) - 1 to 2^k - 2.
inline int pattern_pieces(int pattern) { return 64 - __builtin_clzll(uint64_t(pattern) + 1); }
inline int pattern_code(int pattern) { return pattern + 1 - (1 << (pattern_pieces(pattern) - 1)); }
inline int pattern_steps(int pattern) { return popcount(uint64_t(pattern_code(pattern))) + 1; }
// Whether the last step drops one piece: the capstone alone, as a flattening needs.
inline bool pattern_last_one(int pattern) {
  const int k = pattern_pieces(pattern);
  return k == 1 || ((pattern_code(pattern) >> (k - 2)) & 1);
}
// The pieces that each step drops, in order.
inline std::vector<int> pattern_drops(int pattern) {
  const int k = pattern_pieces(pattern), code = pattern_code(pattern);
  std::vector<int> drops(1, 0);
  for(int i = 1; i <= k; i++) {
    drops.back()++;
    if(i < k && ((code >> (i - 1)) & 1))
      drops.push_back(0);
  }
  return drops;
}
// The pattern of drops that sum to k (1 <= k <= MAX_LEN, each drop at least 1).
inline int drops_pattern(const std::vector<int>& drops) {
  int k = 0, code = 0;
  for(size_t s = 0; s < drops.size(); s++) {
    k += drops[s];
    if(s + 1 < drops.size())
      code |= 1 << (k - 1);
  }
  return (1 << (k - 1)) - 1 + code;
}

// splitmix64's finalizer, a bijection of 64-bit words (as Connect-4's rules part).
inline uint64_t mix64(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

struct Position {
  // Each square's stack, its top piece at bit 0: bit h of top[i], or of rest[i] for h >= 64, is the colour of the
  // piece h below the top (0 White, 1 Black). A stack of 8 x 8 can hold 104 pieces.
  uint64_t top[NUM_POINTS] = {};
  uint64_t rest[NUM_POINTS] = {};
  uint8_t height[NUM_POINTS] = {};
  // The squares that each player tops, and the walls and capstones on top: bit point(x, y).
  uint64_t owner[2] = {0, 0};
  uint64_t walls = 0, caps = 0;
  int8_t size = STANDARD_LEN;
  uint8_t stones[2] = {STONES[STANDARD_LEN], STONES[STANDARD_LEN]};
  uint8_t capstones[2] = {CAPSTONES[STANDARD_LEN], CAPSTONES[STANDARD_LEN]};
  // The stones and capstones that each player started with: the size's standard counts, or the game's own.
  uint8_t startStones[2] = {STONES[STANDARD_LEN], STONES[STANDARD_LEN]};
  uint8_t startCapstones[2] = {CAPSTONES[STANDARD_LEN], CAPSTONES[STANDARD_LEN]};
  int32_t ply = 0;
  int32_t drawClock = 0;  // the plies since the last placement or flattening
  int8_t end = ONGOING;
  int8_t roadWinner = -1;  // the player whose road ended the game
  // The squares of each of the last moves, the newest first: the square that a stack move left (0 for a placement), and
  // the squares where pieces landed (a placement's square, or each square that a stack move dropped on). 0 where the
  // game has no such move, or where a parsed position does not say.
  uint64_t historyLeft[HISTORY] = {};
  uint64_t historyLanded[HISTORY] = {};
};

inline uint64_t board_mask(int size) {
  uint64_t m = 0;
  for(int y = 0; y < size; y++)
    m |= ((uint64_t(1) << size) - 1) << (y * MAX_LEN);
  return m;
}
constexpr uint64_t column_mask(int x) {
  uint64_t m = 0;
  for(int y = 0; y < MAX_LEN; y++)
    m |= bit(point(x, y));
  return m;
}
// The starting count of PTN's tag t (COUNT_TAGS): the position's, and the size's standard one.
inline uint8_t& start_count(Position& p, int t) { return t < 2 ? p.startStones[t] : p.startCapstones[t - 2]; }
inline int start_count(const Position& p, int t) { return t < 2 ? p.startStones[t] : p.startCapstones[t - 2]; }
inline int standard_count(int size, int t) { return t < 2 ? STONES[size] : CAPSTONES[size]; }
// Whether each player started with the size's standard stones and capstones.
inline bool standard_start(const Position& p) {
  for(int c = 0; c < 2; c++)
    if(p.startStones[c] != STONES[p.size] || p.startCapstones[c] != CAPSTONES[p.size])
      return false;
  return true;
}
// The player's pieces on the board: its starting counts less its reserve.
inline int pieces_on_board(const Position& p, int player) {
  return p.startStones[player] + p.startCapstones[player] - p.stones[player] - p.capstones[player];
}
inline uint64_t occupied(const Position& p) { return p.owner[0] | p.owner[1]; }
inline int kind_at(const Position& p, int i) { return (p.walls & bit(i)) ? WALL : (p.caps & bit(i)) ? CAP : FLAT; }
inline uint64_t flats(const Position& p, int player) { return p.owner[player] & ~p.walls & ~p.caps; }
inline int colour_at(const Position& p, int i, int depth) {  // depth below the top
  return int(((depth < 64 ? p.top[i] >> depth : p.rest[i] >> (depth - 64))) & 1);
}

// Takes the k (1 to 8) top pieces of a stack: their colours, the top one at bit 0.
inline uint64_t take(Position& p, int i, int k) {
  const uint64_t pieces = p.top[i] & ((uint64_t(1) << k) - 1);
  p.top[i] = (p.top[i] >> k) | (p.rest[i] << (64 - k));
  p.rest[i] >>= k;
  p.height[i] = uint8_t(p.height[i] - k);
  return pieces;
}
// Puts c (1 to 8) pieces on a stack, their top one at bit 0.
inline void put(Position& p, int i, uint64_t pieces, int c) {
  p.rest[i] = (p.rest[i] << c) | (p.top[i] >> (64 - c));
  p.top[i] = (p.top[i] << c) | pieces;
  p.height[i] = uint8_t(p.height[i] + c);
}
// Sets the square's top piece: its owner, and whether it is a wall or a capstone.
inline void set_top(Position& p, int i, int kind) {
  const uint64_t b = bit(i);
  p.owner[0] &= ~b;
  p.owner[1] &= ~b;
  p.walls &= ~b;
  p.caps &= ~b;
  if(p.height[i] == 0)
    return;
  p.owner[p.top[i] & 1] |= b;
  if(kind == WALL)
    p.walls |= b;
  else if(kind == CAP)
    p.caps |= b;
}

// The steps of a road: the squares that touch a square of m orthogonally. A step off the board's side can land past
// its last file or rank (on a board smaller than MAX_LEN) or past bit 63: the callers keep the squares that they need.
inline uint64_t neighbours(uint64_t m) {
  constexpr uint64_t notWest = ~column_mask(0), notEast = ~column_mask(MAX_LEN - 1);
  return ((m & notEast) << 1) | ((m & notWest) >> 1) | (m << MAX_LEN) | (m >> MAX_LEN);
}
// The squares of `squares` that orthogonal steps within `squares` reach from `from`, `from` included.
inline uint64_t connected(uint64_t from, uint64_t squares) {
  uint64_t group = from, last = 0;
  while(group != last) {
    last = group;
    group |= neighbours(group) & squares;
  }
  return group;
}
// The reach of a group of connected squares, not empty: the larger of the ranks and the files that it spans. The files
// and the ranks of a connected group are consecutive. The alpha-beta bot's heuristic (gamebot.h, road_reach) and AZdb's
// longest reach (roads.h, Roads::extent) read it.
inline int group_reach(uint64_t group) {
  uint64_t files = 0;
  for(uint64_t g = group; g; g >>= MAX_LEN)
    files |= g & ((uint64_t(1) << MAX_LEN) - 1);
  const int ranks = (63 - __builtin_clzll(group)) / MAX_LEN - __builtin_ctzll(group) / MAX_LEN + 1;
  const int columns = (63 - __builtin_clzll(files)) - __builtin_ctzll(files) + 1;
  return ranks > columns ? ranks : columns;
}

// Whether the squares of `road` join two opposite edges of a board of side n.
inline bool joins_edges(uint64_t road, int n) {
  // The road's squares are on the board, so the masks need not stop at its side.
  const uint64_t row = (uint64_t(1) << n) - 1;  // row 1's squares
  const uint64_t starts[2] = {road & column_mask(0), road & row};
  const uint64_t goals[2] = {column_mask(0) << (n - 1), row << ((n - 1) * MAX_LEN)};
  for(int axis = 0; axis < 2; axis++)
    if(connected(starts[axis], road) & goals[axis])
      return true;
  return false;
}
// Whether the player's flats and capstones on top join opposite edges.
inline bool has_road(const Position& p, int player) { return joins_edges(p.owner[player] & ~p.walls, p.size); }

// Sets the end of the game after a move, or in a parsed position: a road first (both: the player who moved last
// wins), then a full board or a player with no pieces left (the flat count), then the 50-ply rule.
inline void update_end(Position& p) {
  const bool roads[2] = {has_road(p, 0), has_road(p, 1)};
  p.end = ONGOING;
  p.roadWinner = -1;
  if(roads[0] || roads[1]) {
    p.end = ROAD;
    p.roadWinner = int8_t(roads[0] && roads[1] ? (p.ply + 1) % 2 : roads[0] ? 0 : 1);
  } else if(occupied(p) == board_mask(p.size) || p.stones[0] + p.capstones[0] == 0 ||
            p.stones[1] + p.capstones[1] == 0) {
    p.end = FLATS;
  } else if(p.drawClock >= FIFTY_PLIES) {
    p.end = FIFTY;
  }
}

// White's return (1, 0 or -1) at the end, with a komi of halfKomi half-flats added to Black's flat count.
inline int result_with_komi(const Position& p, int halfKomi) {
  if(p.end == ROAD)
    return p.roadWinner == 0 ? 1 : -1;
  if(p.end != FLATS)
    return 0;
  const int margin = 2 * (popcount(flats(p, 0)) - popcount(flats(p, 1))) - halfKomi;
  return margin > 0 ? 1 : margin < 0 ? -1 : 0;
}

// The open run of a stack move from square i in the direction: the squares that the stack move can drop on (empty or
// topped by a flat) before the edge, a wall or a capstone, and whether a wall ends it.
inline int open_run(const Position& p, int i, int direction, bool& wallAfter) {
  int x = i % MAX_LEN + DX[direction], y = i / MAX_LEN + DY[direction], run = 0;
  wallAfter = false;
  while(x >= 0 && x < p.size && y >= 0 && y < p.size) {
    const int j = point(x, y);
    if(p.walls & bit(j)) {
      wallAfter = true;
      break;
    }
    if(p.caps & bit(j))
      break;
    run++;
    x += DX[direction];
    y += DY[direction];
  }
  return run;
}

// Whether a stack move of the pattern fits the run: each step on the open run, or the last step a lone capstone onto
// the wall that ends it.
inline bool spread_fits(int pattern, int run, bool wallAfter, bool capstone) {
  const int steps = pattern_steps(pattern);
  return steps <= run || (capstone && wallAfter && steps == run + 1 && pattern_last_one(pattern));
}

inline std::string square_name(int i) {
  return std::string(1, char('a' + i % MAX_LEN)) + std::to_string(i / MAX_LEN + 1);
}

// The parts of the text between the separators, an empty part where two separators meet.
inline std::vector<std::string> split(const std::string& text, char separator) {
  std::vector<std::string> parts(1);
  for(char c : text) {
    if(c == separator)
      parts.emplace_back();
    else
      parts.back() += c;
  }
  return parts;
}

// Reads a move in PTN, case-insensitively, with no position: its action on the largest board, or false and the
// reason. PTN's marks may end it: a flattening's *, and ' " ! ? (tak and the annotations), which change nothing.
// flattens tells whether the text has the *.
inline bool parse_ptn(const std::string& text, int& action, bool& flattens, std::string& why) {
  std::string s = text;
  while(!s.empty() && std::isspace((unsigned char)s.back()))
    s.pop_back();
  size_t start = 0;
  while(start < s.size() && std::isspace((unsigned char)s[start]))
    start++;
  s = s.substr(start);
  while(!s.empty() && (s.back() == '\'' || s.back() == '"' || s.back() == '!' || s.back() == '?'))
    s.pop_back();
  flattens = !s.empty() && s.back() == '*';
  if(flattens)
    s.pop_back();
  auto fail = [&why, &text](const std::string& reason) {
    why = "not a move: \"" + text + "\" (" + reason + ")";
    return false;
  };
  size_t at = 0;
  int count = 0, kind = -1;
  if(at < s.size() && std::isdigit((unsigned char)s[at])) {
    count = s[at++] - '0';
    if(count == 0)
      return fail("a stack move carries at least one piece");
  } else if(s.size() >= 2 && std::isalpha((unsigned char)s[1])) {
    const char k = char(std::toupper((unsigned char)s[0]));
    if(k != 'F' && k != 'S' && k != 'C')
      return fail("a placement's stone is F, S or C");
    kind = k == 'F' ? FLAT : k == 'S' ? WALL : CAP;
    at = 1;
  }
  if(at + 2 > s.size())
    return fail("a square is a file letter and a rank, as c3");
  const int x = std::tolower((unsigned char)s[at]) - 'a', rank = s[at + 1] - '0';
  if(x < 0 || x >= MAX_LEN || rank < 1 || rank > MAX_LEN)
    return fail("no square " + s.substr(at, 2) + " on a board of up to " + std::to_string(MAX_LEN) + " x " +
                std::to_string(MAX_LEN));
  const int i = point(x, rank - 1);
  at += 2;
  if(at == s.size()) {
    if(count > 0)
      return fail("a stack move has a direction: +, -, > or <");
    if(flattens)
      return fail("only a stack move flattens a wall");
    action = place_action(i, kind < 0 ? FLAT : kind);
    return true;
  }
  if(kind >= 0)
    return fail("a placement ends with its square");
  const char* d = std::char_traits<char>::find(DIRECTIONS, 4, s[at]);
  if(!d)
    return fail("a stack move's direction is +, -, > or <");
  const int direction = int(d - DIRECTIONS);
  at++;
  if(count == 0)
    count = 1;
  if(count > MAX_LEN)
    return fail("a stack move carries at most " + std::to_string(MAX_LEN) + " pieces");
  std::vector<int> drops;
  for(; at < s.size(); at++) {
    if(!std::isdigit((unsigned char)s[at]) || s[at] == '0')
      return fail("each drop is a count of at least 1");
    drops.push_back(s[at] - '0');
  }
  if(drops.empty())
    drops.push_back(count);
  int sum = 0;
  for(int c : drops)
    sum += c;
  if(sum != count)
    return fail("the drops sum to " + std::to_string(sum) + ", not the " + std::to_string(count) + " carried");
  action = spread_action(i, direction, drops_pattern(drops));
  return true;
}

struct GameRules {
  static constexpr const char* NAME = "tak";
  using Position = tak::Position;
  static constexpr int MAX_BOARD_LEN = MAX_LEN;
  // Each square's channels (CHANNELS), then pass, which is never legal.
  static constexpr int NUM_ACTIONS = PASS + 1;
  static constexpr int PASS_ACTION = PASS;
  static constexpr int STANDARD_X_SIZE = STANDARD_LEN, STANDARD_Y_SIZE = STANDARD_LEN;

  static bool new_game(int xSize, int ySize, Position& p) {
    if(xSize != ySize || xSize < MIN_LEN || xSize > MAX_LEN)
      return false;
    p = Position();
    p.size = int8_t(xSize);
    p.stones[0] = p.stones[1] = p.startStones[0] = p.startStones[1] = uint8_t(STONES[xSize]);
    p.capstones[0] = p.capstones[1] = p.startCapstones[0] = p.startCapstones[1] = uint8_t(CAPSTONES[xSize]);
    return true;
  }
  static int x_size(const Position& p) { return p.size; }
  static int y_size(const Position& p) { return p.size; }
  static int next_player(const Position& p) { return p.ply % 2; }
  static int turn_moves_left(const Position&) { return 1; }
  static int moves_played(const Position& p) { return p.ply; }
  static bool terminal(const Position& p) { return p.end != ONGOING; }

  static void legal_actions(const Position& p, std::vector<int>& out) {
    out.clear();
    if(terminal(p))
      return;
    const int me = next_player(p);
    const uint64_t empty = board_mask(p.size) & ~occupied(p);
    for(int i = 0; i < NUM_POINTS; i++) {
      if(empty & bit(i)) {
        if(p.ply < 2) {
          out.push_back(place_action(i, FLAT));
          continue;
        }
        if(p.stones[me] > 0) {
          out.push_back(place_action(i, FLAT));
          out.push_back(place_action(i, WALL));
        }
        if(p.capstones[me] > 0)
          out.push_back(place_action(i, CAP));
        continue;
      }
      if(p.ply < 2 || !(p.owner[me] & bit(i)))
        continue;
      const int carry = p.height[i] < p.size ? p.height[i] : p.size;
      const bool capstone = (p.caps & bit(i)) != 0;
      int run[4];
      bool wallAfter[4];
      for(int d = 0; d < 4; d++)
        run[d] = open_run(p, i, d, wallAfter[d]);
      for(int pattern = 0; pattern < (1 << carry) - 1; pattern++)
        for(int d = 0; d < 4; d++)
          if(spread_fits(pattern, run[d], wallAfter[d], capstone))
            out.push_back(spread_action(i, d, pattern));
    }
  }

  static bool is_legal(const Position& p, int action) {
    if(action < 0 || action >= PASS || terminal(p))
      return false;
    const int i = action_point(action), channel = action_channel(action);
    if(i % MAX_LEN >= p.size || i / MAX_LEN >= p.size)
      return false;
    const int me = next_player(p);
    if(channel < 3) {
      if(occupied(p) & bit(i))
        return false;
      if(p.ply < 2)
        return channel == FLAT;
      return channel == CAP ? p.capstones[me] > 0 : p.stones[me] > 0;
    }
    if(p.ply < 2 || !(p.owner[me] & bit(i)))
      return false;
    const int pattern = channel_pattern(channel), direction = channel_direction(channel);
    const int k = pattern_pieces(pattern);
    if(k > p.height[i] || k > p.size)
      return false;
    bool wallAfter;
    const int run = open_run(p, i, direction, wallAfter);
    return spread_fits(pattern, run, wallAfter, (p.caps & bit(i)) != 0);
  }

  static void play(Position& p, int action) {
    const int me = next_player(p);
    const int i = action_point(action), channel = action_channel(action);
    uint64_t leftSquare = 0, landed = 0;
    if(channel < 3) {
      landed = bit(i);
      const int colour = p.ply < 2 ? 1 - me : me;
      if(channel == CAP)
        p.capstones[colour]--;
      else
        p.stones[colour]--;
      put(p, i, uint64_t(colour), 1);
      if(p.ply == 0 && opening == DOUBLE_BLACK_STACK) {  // White's first placement: two of Black's flats
        p.stones[colour]--;
        put(p, i, uint64_t(colour), 1);
      }
      set_top(p, i, channel);
      p.drawClock = 0;
    } else {
      const int pattern = channel_pattern(channel), direction = channel_direction(channel);
      const int k = pattern_pieces(pattern), code = pattern_code(pattern);
      const int kind = kind_at(p, i);
      leftSquare = bit(i);
      uint64_t carried = take(p, i, k);
      set_top(p, i, FLAT);
      int x = i % MAX_LEN, y = i / MAX_LEN, left = k, piece = 0;
      bool flattened = false;
      while(left > 0) {
        int c = 0;
        do {
          c++;
          piece++;
        } while(piece < k && !((code >> (piece - 1)) & 1));
        x += DX[direction];
        y += DY[direction];
        const int j = point(x, y);
        landed |= bit(j);
        flattened = flattened || (p.walls & bit(j)) != 0;
        put(p, j, carried >> (left - c), c);
        left -= c;
        carried &= (uint64_t(1) << left) - 1;
        set_top(p, j, left == 0 ? kind : FLAT);
      }
      p.drawClock = flattened ? 0 : p.drawClock + 1;
    }
    for(int h = HISTORY - 1; h > 0; h--) {
      p.historyLeft[h] = p.historyLeft[h - 1];
      p.historyLanded[h] = p.historyLanded[h - 1];
    }
    p.historyLeft[0] = leftSquare;
    p.historyLanded[0] = landed;
    p.ply++;
    update_end(p);
  }

  // The result without komi: White's return.
  static float result(const Position& p) { return float(result_with_komi(p, 0)); }
  // The end of the game with a komi of so many flats (a multiple of a half) added to Black's flat count, the optional
  // member that the front reads: White's return, the kind of ending, and whether the flat count decided it. A road wins
  // at any flat count, and the 50-ply rule draws at any.
  static GameInterface::GameEnd game_end(const Position& p, double komi) {
    GameInterface::GameEnd end;
    end.result = result_with_komi(p, int(std::lround(2 * komi)));
    end.kind = p.end == ROAD ? ROAD_WIN : p.end == FIFTY ? FIFTY_DRAW : end.result == 0 ? FLAT_TIE : FLAT_WIN;
    end.scored = p.end == FLATS;
    return end;
  }
  // The name of each kind of ending in the records (EN[name] after the result): a flat tie and a 50-ply draw are both
  // RE[0], and a road win and a flat win differ only by the score.
  static const char* end_kind_name(int kind) {
    static constexpr const char* NAMES[4] = {"road win", "flat win", "flat tie", "50-ply draw"};
    return kind >= 0 && kind < 4 ? NAMES[kind] : nullptr;
  }
  // The player's flats on top, so that KataGo's margin, score(p, 1) - score(p, 0) + komi, is Black's flat count
  // minus White's, plus komi.
  static double score(const Position& p, int player) { return popcount(flats(p, player)); }

  // Each occupied square's stack (its pieces' colours, its height and its top's kind), mixed with its point, and the
  // board's side, the player to move, the opening's plies and the plies since the last placement or flattening. The
  // move number changes no rule after the opening, so it is left out: positions that differ only in it are the same
  // state. The starting counts, when they are not the standard ones: the reserves follow from them and the board. A
  // position of the standard counts has the hash that it had before the counts were a rule. 128 bits from two
  // independent mixes.
  static Hash128 hash(const Position& p) {
    uint64_t h1 = mix64(0x9E3779B97F4A7C15ULL ^ (uint64_t(p.size) | uint64_t(p.ply % 2) << 4 |
                                                  uint64_t(p.ply < 2 ? p.ply : 2) << 5 | uint64_t(p.drawClock) << 8));
    uint64_t h2 = mix64(h1 ^ 0xD1B54A32D192ED03ULL);
    uint64_t on = occupied(p);
    while(on) {
      const int i = __builtin_ctzll(on);
      on &= on - 1;
      const uint64_t key = uint64_t(i) | uint64_t(kind_at(p, i)) << 8 | uint64_t(p.height[i]) << 16;
      h1 ^= mix64(mix64(mix64(0x243F6A8885A308D3ULL ^ key) ^ p.top[i]) ^ p.rest[i]);
      h2 ^= mix64(mix64(mix64(0x13198A2E03707344ULL ^ key) ^ p.top[i]) ^ p.rest[i]);
    }
    if(!standard_start(p)) {
      const uint64_t counts = uint64_t(p.startStones[0]) | uint64_t(p.startStones[1]) << 8 |
                              uint64_t(p.startCapstones[0]) << 16 | uint64_t(p.startCapstones[1]) << 24;
      h1 ^= mix64(0x452821E638D01377ULL ^ counts);
      h2 ^= mix64(0xBE5466CF34E90C6CULL ^ counts);
    }
    return Hash128(h1, h2);
  }

  // The player whose piece tops the point.
  static void pieces(const Position& p, int8_t* owners) { fill_owners(p, p.owner[0], p.owner[1], owners); }
  // The player whose flat tops the point: the flat count's squares, which sum to the flat margin.
  static void area(const Position& p, int8_t* owners) { fill_owners(p, flats(p, 0), flats(p, 1), owners); }
  // Each point of the board, row by row: 0 in White's squares, 1 in Black's, else -1.
  static void fill_owners(const Position& p, uint64_t white, uint64_t black, int8_t* owners) {
    for(int y = 0; y < p.size; y++)
      for(int x = 0; x < p.size; x++) {
        const uint64_t b = bit(point(x, y));
        owners[y * p.size + x] = int8_t((white & b) ? 0 : (black & b) ? 1 : -1);
      }
  }

  // A move in PTN: c3, Sb3, Cc4, then a stack move's count (left out when 1), square, direction and drops (left out
  // when one step drops them all), as 3c3>12. A flattening has no mark (the action does not know the position).
  static std::string action_text(int action) {
    if(action == PASS_ACTION)
      return "pass";
    const int i = action_point(action), channel = action_channel(action);
    if(channel < 3)
      return std::string(channel == WALL ? "S" : channel == CAP ? "C" : "") + square_name(i);
    const int pattern = channel_pattern(channel), k = pattern_pieces(pattern);
    std::string s = (k > 1 ? std::to_string(k) : "") + square_name(i) + DIRECTIONS[channel_direction(channel)];
    const std::vector<int> drops = pattern_drops(pattern);
    if(drops.size() > 1)
      for(int c : drops)
        s += char('0' + c);
    return s;
  }
  // The legal move that the PTN names, or -1 and the reason. Under the double black stack, ply 1 may also be written
  // 2a1, as ptn.ninja writes it.
  static int parse_action(const Position& p, const std::string& text, std::string* why) {
    std::string reason;
    auto fail = [why](const std::string& r) {
      if(why)
        *why = r;
      return -1;
    };
    if(terminal(p))
      return fail("the game is over");
    int action;
    bool flattens;
    std::string body = text;
    if(opening == DOUBLE_BLACK_STACK && p.ply == 0 && body.size() > 1 && body[0] == '2' &&
       std::isalpha((unsigned char)body[1]))
      body = body.substr(1);
    if(!parse_ptn(body, action, flattens, reason))
      return fail(reason);
    const int i = action_point(action), channel = action_channel(action), me = next_player(p);
    if(i % MAX_LEN >= p.size || i / MAX_LEN >= p.size)
      return fail(square_name(i) + " is off the " + std::to_string(p.size) + " x " + std::to_string(p.size) +
                  " board");
    if(channel < 3) {
      if(occupied(p) & bit(i))
        return fail(square_name(i) + " is not empty");
      if(p.ply < 2 && channel != FLAT)
        return fail("the first two plies each place a flat of the opponent's colour");
      if(p.ply >= 2 && channel == CAP && p.capstones[me] == 0)
        return fail("no capstone is left");
      if(p.ply >= 2 && channel != CAP && p.stones[me] == 0)
        return fail("no stone is left");
      return action;
    }
    if(p.ply < 2)
      return fail("the first two plies are placements");
    if(!(occupied(p) & bit(i)))
      return fail(square_name(i) + " is empty");
    if(!(p.owner[me] & bit(i)))
      return fail("the stack on " + square_name(i) + " is not the mover's");
    const int pattern = channel_pattern(channel), k = pattern_pieces(pattern);
    if(k > p.size)
      return fail("the carry limit is " + std::to_string(p.size));
    if(k > p.height[i])
      return fail("the stack on " + square_name(i) + " has " + std::to_string(p.height[i]) + " pieces");
    if(!is_legal(p, action))
      return fail(text + " meets the edge, a wall or a capstone (only a capstone alone flattens a wall)");
    bool wallAfter;
    const bool flattening = pattern_steps(pattern) > open_run(p, i, channel_direction(channel), wallAfter);
    if(flattens && !flattening)
      return fail(text + " flattens no wall (*)");
    return action;
  }

  // The engine protocol's text: PTN, read in any case and with no position (GameInterface's protocol_text).
  static std::string protocol_text(int action) { return action_text(action); }
  static bool parse_protocol_text(const std::string& text, int& action) {
    bool flattens;
    std::string why;
    return parse_ptn(text, action, flattens, why);
  }

  // TPS (the rows from the top rank down, each square's pieces from the bottom up: 1 White, 2 Black, S or C for a
  // top wall or capstone, x or xN for empty squares; the player to move, 1 or 2; the move number), then the plies
  // since the last placement or flattening. A position whose players did not start with the standard counts has one
  // more field: the counts that differ, as PTN's tags name them (COUNT_TAGS, in that order), each NAME=COUNT, with
  // commas between them: "x6/x6/x6/x6/x6/x6 1 1 0 Flats2=28". TPS has no form for the counts. PTN's names are the
  // ones that the game's record (its tags) and TEI (ptn.ninja's options of the same names) give them, and each one
  // names itself, so the field needs no fixed order and holds only what differs. A position of the standard counts
  // has the text that it had before the counts were a rule.
  static std::string position_text(const Position& p) {
    std::string s;
    for(int y = p.size - 1; y >= 0; y--) {
      int empties = 0;
      bool first = true;
      auto flush = [&]() {
        if(empties == 0)
          return;
        s += (first ? "" : ",") + std::string("x") + (empties > 1 ? std::to_string(empties) : "");
        first = false;
        empties = 0;
      };
      for(int x = 0; x < p.size; x++) {
        const int i = point(x, y);
        if(p.height[i] == 0) {
          empties++;
          continue;
        }
        flush();
        s += first ? "" : ",";
        first = false;
        for(int depth = p.height[i] - 1; depth >= 0; depth--)
          s += char('1' + colour_at(p, i, depth));
        const int kind = kind_at(p, i);
        if(kind != FLAT)
          s += kind == WALL ? 'S' : 'C';
      }
      flush();
      if(y > 0)
        s += '/';
    }
    s += " " + std::to_string(p.ply % 2 + 1) + " " + std::to_string(p.ply / 2 + 1) + " " + std::to_string(p.drawClock);
    if(!standard_start(p)) {
      char separator = ' ';
      for(int t = 0; t < 4; t++)
        if(start_count(p, t) != standard_count(p.size, t)) {
          s += separator + std::string(COUNT_TAGS[t]) + "=" + std::to_string(start_count(p, t));
          separator = ',';
        }
    }
    return s;
  }

  // Reads the field of the starting counts (position_text) into q, whose size is set: NAME=COUNT, with commas
  // between them, each name one of PTN's tags (COUNT_TAGS, in any case and order) at most once. The counts that the
  // field does not name are the standard ones. Each player starts with at least one stone (the opening places one of
  // them), Black with two under the double black stack, and the players with at most MAX_PIECES pieces together.
  static bool parse_counts(const std::string& field, Position& q, std::string& why) {
    bool named[4] = {false, false, false, false};
    for(const std::string& part : split(field, ',')) {
      const size_t equals = part.find('=');
      int t = 0;
      for(; equals != std::string::npos && t < 4; t++) {
        const std::string tag = COUNT_TAGS[t];
        bool same = tag.size() == equals;
        for(size_t k = 0; same && k < equals; k++)
          same = std::tolower((unsigned char)part[k]) == std::tolower((unsigned char)tag[k]);
        if(same)
          break;
      }
      const std::string value = equals == std::string::npos ? "" : part.substr(equals + 1);
      bool digits = !value.empty() && value.size() <= 3;
      for(char c : value)
        digits = digits && std::isdigit((unsigned char)c);
      if(t == 4 || !digits || std::stoi(value) > 255) {
        why = "\"" + part + "\" is not a starting count: NAME=COUNT, a name of Flats1, Flats2, Caps1 and Caps2 (PTN's "
              "tags) and a count of 0 to 255";
        return false;
      }
      if(named[t]) {
        why = std::string("the starting counts name ") + COUNT_TAGS[t] + " twice";
        return false;
      }
      named[t] = true;
      start_count(q, t) = uint8_t(std::stoi(value));
    }
    const int least[2] = {1, opening == DOUBLE_BLACK_STACK ? 2 : 1};
    for(int c = 0; c < 2; c++)
      if(q.startStones[c] < least[c]) {
        why = std::string(c == 0 ? "White" : "Black") + " starts with " + std::to_string(q.startStones[c]) +
              " stones: the opening places " + (least[c] == 2 ? "two of Black's stones" : "one of the player's stones");
        return false;
      }
    const int pieces = q.startStones[0] + q.startStones[1] + q.startCapstones[0] + q.startCapstones[1];
    if(pieces > MAX_PIECES) {
      why = "the players start with " + std::to_string(pieces) + " pieces together: a stack holds at most " +
            std::to_string(MAX_PIECES);
      return false;
    }
    for(int c = 0; c < 2; c++) {
      q.stones[c] = q.startStones[c];
      q.capstones[c] = q.startCapstones[c];
    }
    return true;
  }

  // Reads TPS, with the plies since the last placement or flattening as a fourth field (0 when it is left out), and
  // the starting counts that are not the standard ones as a fifth (parse_counts; the standard counts when it is left
  // out). Checks the format, the pieces against each player's starting counts (the reserves come from the board and
  // the counts), the opening's plies against the board, and the count against the plies. The end of the game comes
  // from the board and the reserves.
  static bool parse_position(const std::string& text, Position& p, std::string& why) {
    std::vector<std::string> fields;
    for(const std::string& field : split(text, ' '))
      if(!field.empty())
        fields.push_back(field);
    if(fields.size() < 3 || fields.size() > 5) {
      why = "a position is TPS (the board, the player to move, the move number), then the plies since the last "
            "placement or flattening, then the starting counts that are not the standard ones (Flats2=28)";
      return false;
    }
    const std::vector<std::string> rows = split(fields[0], '/');
    const int size = int(rows.size());
    Position q;
    if(!new_game(size, size, q)) {
      why = "the board has " + std::to_string(size) + " rows: Tak's boards are 3 x 3 to " + std::to_string(MAX_LEN) +
            " x " + std::to_string(MAX_LEN);
      return false;
    }
    int used[2] = {0, 0}, capsUsed[2] = {0, 0};
    for(int r = 0; r < size; r++) {
      const int y = size - 1 - r;
      int x = 0;
      for(const std::string& sq : split(rows[r], ',')) {
        if(sq.empty()) {
          why = "row " + std::to_string(r + 1) + " has an empty square's text";
          return false;
        }
        if(sq[0] == 'x' || sq[0] == 'X') {
          int n = 1;
          if(sq.size() > 1) {
            n = 0;
            for(size_t k = 1; k < sq.size(); k++) {
              if(!std::isdigit((unsigned char)sq[k]) || n > MAX_LEN) {
                why = "\"" + sq + "\" is not x or xN";
                return false;
              }
              n = n * 10 + (sq[k] - '0');
            }
          }
          if(n < 1) {
            why = "\"" + sq + "\" is not x or xN";
            return false;
          }
          x += n;
          continue;
        }
        if(x >= size) {
          why = "row " + std::to_string(r + 1) + " has more than " + std::to_string(size) + " squares";
          return false;
        }
        int kind = FLAT;
        size_t n = sq.size();
        const char last = char(std::toupper((unsigned char)sq.back()));
        if(last == 'S' || last == 'C') {
          kind = last == 'S' ? WALL : CAP;
          n--;
        }
        if(n == 0 || n > 255) {
          why = "\"" + sq + "\" is not a stack";
          return false;
        }
        const int i = point(x, y);
        for(size_t k = 0; k < n; k++) {
          if(sq[k] != '1' && sq[k] != '2') {
            why = "\"" + sq + "\" is not a stack: its pieces are 1 (White) and 2 (Black), from the bottom up";
            return false;
          }
          const int colour = sq[k] - '1';
          if(k + 1 == n && kind == CAP)
            capsUsed[colour]++;
          else
            used[colour]++;
          put(q, i, uint64_t(colour), 1);
        }
        set_top(q, i, kind);
        x++;
      }
      if(x != size) {
        why = "row " + std::to_string(r + 1) + " does not have " + std::to_string(size) + " squares";
        return false;
      }
    }
    if(fields.size() == 5 && !parse_counts(fields[4], q, why))
      return false;
    const char* names[2] = {"White", "Black"};
    for(int c = 0; c < 2; c++) {
      if(used[c] > q.startStones[c] || capsUsed[c] > q.startCapstones[c]) {
        why = std::string(names[c]) + " has more pieces than " + std::to_string(q.startStones[c]) + " stones and " +
              std::to_string(q.startCapstones[c]) + " capstones";
        return false;
      }
      q.stones[c] = uint8_t(q.startStones[c] - used[c]);
      q.capstones[c] = uint8_t(q.startCapstones[c] - capsUsed[c]);
    }
    auto number = [](const std::string& s, int& value) {
      if(s.empty() || s.size() > 6)
        return false;
      value = 0;
      for(char c : s) {
        if(!std::isdigit((unsigned char)c))
          return false;
        value = value * 10 + (c - '0');
      }
      return true;
    };
    int turn, move, since = 0;
    if(!number(fields[1], turn) || (turn != 1 && turn != 2)) {
      why = "the player to move is 1 (White) or 2 (Black), not \"" + fields[1] + "\"";
      return false;
    }
    if(!number(fields[2], move) || move < 1) {
      why = "the move number is 1 or more, not \"" + fields[2] + "\"";
      return false;
    }
    if(fields.size() >= 4 && !number(fields[3], since)) {
      why = "the plies since the last placement or flattening are a count, not \"" + fields[3] + "\"";
      return false;
    }
    q.ply = (move - 1) * 2 + (turn - 1);
    const int onBoard = used[0] + used[1] + capsUsed[0] + capsUsed[1];
    if(q.ply == 0 && onBoard != 0) {
      why = "the first ply comes before any piece";
      return false;
    }
    if(q.ply == 1) {
      // One stack of Black's flats: one under the swap, two under the double black stack.
      const int pieces = opening == DOUBLE_BLACK_STACK ? 2 : 1;
      const uint64_t on = occupied(q);
      const int i = on ? __builtin_ctzll(on) : 0;
      if(popcount(on) != 1 || kind_at(q, i) != FLAT || q.height[i] != pieces || q.top[i] != (1u << pieces) - 1) {
        why = "after the first ply, the board holds " +
              std::string(pieces == 2 ? "one stack of two black flats (the double black stack)" : "one black flat");
        return false;
      }
    }
    if(q.ply >= 2 && onBoard < (opening == DOUBLE_BLACK_STACK ? 3 : 2)) {
      why = "after the first two plies, the board holds their pieces";
      return false;
    }
    if(since > FIFTY_PLIES || (q.ply < 2 ? since != 0 : since > q.ply - 2)) {
      why = "the plies since the last placement or flattening are at most 50, and fewer than the plies after the "
            "opening";
      return false;
    }
    q.drawClock = since;
    update_end(q);
    p = q;
    return true;
  }

  // The whole state that the network reads (RGSC's exact restarts): the one-line position, whose move number also gives
  // the opening's plies, then the squares of each of the last moves (the history), the newest first. Commas separate
  // the moves. A placement is its square, a stack move the square that it left, a colon and the squares where pieces
  // landed from a1 along the ranks, and - is no move: "... 2 4 0 c3,a1:b1c1,b2,-,-". The opening's kind is a setting of
  // the process, as in the one-line position.
  static std::string state_text(const Position& p) {
    std::string s = position_text(p) + ' ';
    for(int h = 0; h < HISTORY; h++) {
      if(h > 0)
        s += ',';
      if(p.historyLeft[h])
        s += square_name(__builtin_ctzll(p.historyLeft[h])) + ':';
      for(uint64_t m = p.historyLanded[h]; m; m &= m - 1)
        s += square_name(__builtin_ctzll(m));
      if(!p.historyLanded[h])
        s += '-';
    }
    return s;
  }
  // Reads the state back. A move's squares are on the board: a placement's one square, or a stack move's square and the
  // others, each once and in their order, so that one state has one text.
  static bool parse_state(const std::string& text, Position& p, std::string& why) {
    const size_t space = text.rfind(' ');
    const std::vector<std::string> parts = split(text, ' ');
    bool emptyPart = false;
    for(const std::string& part : parts)
      emptyPart = emptyPart || part.empty();
    if(space == std::string::npos || emptyPart || parts.size() < 5 || parts.size() > 6) {
      why = "a state is the one-line position with its four fields (five with the starting counts), then the squares "
            "of the last " + std::to_string(HISTORY) + " moves, with one space between the fields";
      return false;
    }
    Position q;
    if(!parse_position(text.substr(0, space), q, why))
      return false;
    const std::vector<std::string> moves = split(text.substr(space + 1), ',');
    if(int(moves.size()) != HISTORY) {
      why = "the history has " + std::to_string(moves.size()) + " moves, not " + std::to_string(HISTORY);
      return false;
    }
    auto square = [&](const std::string& s, size_t k) {  // the square at s[k], or -1 when it is not on the board
      const int x = s[k] - 'a', y = s[k + 1] - '1';
      return x < 0 || x >= q.size || y < 0 || y >= q.size ? -1 : point(x, y);
    };
    for(int h = 0; h < HISTORY; h++) {
      const std::string& m = moves[h];
      if(m == "-")
        continue;
      const size_t colon = m.find(':');
      const bool spread = colon != std::string::npos;
      const std::string left = spread ? m.substr(0, colon) : "";
      const std::string landed = spread ? m.substr(colon + 1) : m;
      const bool oneSquare = (spread ? left.size() : landed.size()) == 2;  // the square left, or a placement's square
      if(landed.empty() || landed.size() % 2 != 0 || !oneSquare) {
        why = "\"" + m + "\" is not the squares of a move (a placement's square, or a stack move's square, a colon and "
              "the squares where it dropped), or -";
        return false;
      }
      if(spread) {
        const int from = square(left, 0);
        if(from < 0) {
          why = "\"" + m + "\": \"" + left + "\" is not a square of the board";
          return false;
        }
        q.historyLeft[h] = bit(from);
      }
      int last = -1;
      for(size_t k = 0; k < landed.size(); k += 2) {
        const int i = square(landed, k);
        if(i < 0 || i <= last || (q.historyLeft[h] & bit(i))) {
          why = "\"" + m + "\" does not land on squares of the board other than the square left, each once, from a1 "
                "along the ranks";
          return false;
        }
        last = i;
        q.historyLanded[h] |= bit(i);
      }
    }
    p = q;
    return true;
  }

  // The search's local pattern hash (the subtree value bias, the pattern bonus), in KataGo's window of 5 x 5 around the
  // move's square. Each square of the window on the board is hashed with its state: empty, or its top piece by owner
  // and kind with whether the stack holds more than one piece. The top owners alone miss the walls and the capstones,
  // which decide where a stack move can go and where a road can pass, and a stack of more than one piece can move past
  // its neighbour. A square's key is of its place in the window, as KataGo's, so the same local shape has the same hash
  // anywhere on the board. The keys reach LOCAL_RADIUS, the radius of the pattern bonus's window of 9 x 9.
  static constexpr int LOCAL_WINDOW = 5;
  static constexpr int LOCAL_RADIUS = 4, LOCAL_SIDE = 2 * LOCAL_RADIUS + 1;
  static constexpr int LOCAL_STATES = 1 + 2 * 3 * 2;
  static constexpr int NUM_LOCAL_KEYS = LOCAL_STATES * LOCAL_SIDE * LOCAL_SIDE;
  static Hash128 local_hash(const Position& p, int cx, int cy, int xRadius, int yRadius, bool flipPlayers,
                            const Hash128* keys) {
    const int rx = xRadius < LOCAL_RADIUS ? xRadius : LOCAL_RADIUS;
    const int ry = yRadius < LOCAL_RADIUS ? yRadius : LOCAL_RADIUS;
    Hash128 h;
    for(int y = cy < ry ? 0 : cy - ry; y <= cy + ry && y < p.size; y++)
      for(int x = cx < rx ? 0 : cx - rx; x <= cx + rx && x < p.size; x++) {
        const int i = point(x, y);
        int state = 0;
        if(p.height[i] > 0) {
          const int owner = (p.owner[1] & bit(i)) ? 1 : 0;
          state = 1 + 6 * (flipPlayers ? 1 - owner : owner) + 2 * kind_at(p, i) + (p.height[i] > 1 ? 1 : 0);
        }
        h ^= keys[(state * LOCAL_SIDE + (y - cy + LOCAL_RADIUS)) * LOCAL_SIDE + (x - cx + LOCAL_RADIUS)];
      }
    return h;
  }

  // The game's settings: opening, swap (the default) or double black stack (PTN's Opening tag); and
  // blackStonesShortRelProbs, self-play's draw of Black's starting stones (draw_start): relative probabilities, with
  // commas between them, of 0, 1, 2 and up to MAX_STONES_SHORT stones short. "1", the default, draws nothing.
  static constexpr std::array<const char*, 2> SETTINGS = {"opening", "blackStonesShortRelProbs"};
  static bool set_setting(const std::string& name, const std::string& value, std::string& why) {
    if(name == SETTINGS[1])
      return set_stones_short(value, why);
    if(name != SETTINGS[0]) {
      why = "Tak has no setting " + name + " (its settings: opening, blackStonesShortRelProbs)";
      return false;
    }
    for(int o = SWAP; o <= DOUBLE_BLACK_STACK; o++) {
      const std::string known = OPENING_NAMES[o];
      bool same = known.size() == value.size();
      for(size_t k = 0; same && k < known.size(); k++)
        same = std::tolower((unsigned char)value[k]) == known[k];
      if(same) {
        opening = o;
        return true;
      }
    }
    why = "opening is swap or double black stack, not \"" + value + "\"";
    return false;
  }
  // Reads blackStonesShortRelProbs: 1 to MAX_STONES_SHORT + 1 numbers of 0 or more, with commas between them, whose sum
  // is more than 0.
  static bool set_stones_short(const std::string& value, std::string& why) {
    std::vector<double> weights;
    double sum = 0.0;
    for(const std::string& part : split(value, ',')) {
      std::string s = part;
      while(!s.empty() && std::isspace((unsigned char)s.back()))
        s.pop_back();
      while(!s.empty() && std::isspace((unsigned char)s.front()))
        s.erase(s.begin());
      size_t used = 0;
      double w = -1.0;
      try {
        w = std::stod(s, &used);
      } catch(const std::exception&) {
        used = 0;
      }
      if(s.empty() || used != s.size() || !std::isfinite(w) || w < 0.0) {
        why = "blackStonesShortRelProbs is numbers of 0 or more with commas between them, not \"" + value + "\"";
        return false;
      }
      weights.push_back(w);
      sum += w;
    }
    if(int(weights.size()) > MAX_STONES_SHORT + 1 || !(sum > 0.0)) {
      why = "blackStonesShortRelProbs gives 0 to " + std::to_string(MAX_STONES_SHORT) +
            " stones short at most, and a sum of more than 0, not \"" + value + "\"";
      return false;
    }
    black_stones_short = weights;
    return true;
  }

  // Self-play's draw at a new game's start (GameInterface): Black's starting stones, the standard count less k stones
  // with the relative probability of entry k of blackStonesShortRelProbs, from one random number. Black's capstones and
  // White's pieces stay standard. Only the standard start of a game (ply 0, the standard counts) draws: a position
  // that a game reached, or a start of other counts, keeps its reserves. The default, one entry, draws nothing and
  // takes no random number.
  template<class Random>
  static void draw_start(Position& p, Random&& random) {
    if(black_stones_short.size() <= 1 || p.ply != 0 || !standard_start(p))
      return;
    double sum = 0.0;
    for(double w : black_stones_short)
      sum += w;
    const double u = double(random() >> 11) * 0x1.0p-53 * sum;  // uniform in [0, sum)
    int k = 0;
    for(double below = black_stones_short[0]; k + 1 < int(black_stones_short.size()) && u >= below;)
      below += black_stones_short[++k];
    p.startStones[1] = uint8_t(p.startStones[1] - k);
    p.stones[1] = p.startStones[1];
  }
};

static_assert(GameInterface::checkRules<GameRules>(), "Tak's rules part");

}  // namespace tak
