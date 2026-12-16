#pragma once
// Tak's position check (the engine repository's games/tak/docs/design/12-browser-module.md, "The position check"; the
// sites repository's request 31, item 5): whether a game of playtak's rules with the swap opening can reach a position
// given as TPS, and if not, each reason in words that a player reads. Only what every game makes certain: a position
// that a game reaches only in a rare way passes.
//
// The check reads the TPS text itself (read_counts), because the rules part's parse_position (gamerules.h) refuses a
// position whose pieces it cannot hold: more stones or capstones than a player has, or a board that breaks the opening.
// TPS marks only the top piece of a stack as a wall or a capstone, so a wall or a capstone under another piece is a
// format error of parse_position, not a reason. Each condition holds in every game for the reason that its text gives:
// - opening (ply 0 and ply 1): the board is empty before the first ply, and holds one black flat after it, since
//   White's first ply places a flat of Black's (the swap).
// - drawClock: the clock is at most 50 and at most the plies after the two opening placements.
// - stones, capstones: a player places only its own reserve, the size's stones and capstones (STONES, CAPSTONES), or
//   the starting counts that the position's fifth field gives (GameRules::parse_counts).
// - opening (ply 2 and later): the opening places a flat of each colour. No flat becomes a wall or a capstone, and no
//   piece leaves the board, so each colour still has a flat stone (possibly covered).
// - placements: a colour's pieces are the flat that the opponent placed for it in the opening, and at most one for each
//   of its player's turns after the opening. The plies of the draw clock (the plies since the last placement or
//   flattening) placed nothing, so only the turns before them count.
// - stacks: only a stack move makes a square hold more than one piece, and a stack move drops on at most size - 1
//   squares. The stack moves are the plies after the opening that placed no piece: the plies minus the pieces on the
//   board.
// - plies: each placement or flattening resets the clock before it reaches 50. Each non-opening stone can have been
//   placed as a wall and flattened at most once, and a wall still standing has not been flattened. Without a capstone,
//   no flattening was possible. Allow a final 50 plies: a plain TPS does not record the clock, and its default 0
//   does not prove that the last move reset it.

#include "gamerules.h"

#include <algorithm>
#include <string>
#include <vector>

namespace tak {
namespace position_check {

struct Reason {
  std::string code;
  std::string text;
  std::vector<std::string> squares;  // the squares that it names, in PTN (a1), in the order a1, b1, ..., a2, ...
};

inline const char* NAME[2] = {"White", "Black"};

// What a TPS holds, as the text says it, with no limit on the pieces: the board's size, each square's pieces, each
// colour's stones (flats and walls) and capstones, the squares of each colour's pieces, the tops' kinds, the ply, the
// draw clock (the optional fourth field, 0 without it) and each colour's starting counts (the optional fifth field,
// GameRules::parse_counts, the size's standard counts without it).
struct Counts {
  int size = 0, ply = 0, drawClock = 0;
  int stones[2] = {0, 0}, capstones[2] = {0, 0}, walls[2] = {0, 0};
  int startStones[2] = {0, 0}, startCapstones[2] = {0, 0};
  int height[NUM_POINTS] = {};
  uint64_t of[2] = {0, 0};  // the squares that hold a piece of each colour
  uint64_t blackFlatTop = 0;  // the squares whose stack is one black flat
  int pieces(int colour) const { return stones[colour] + capstones[colour]; }
};

// Reads the counts of a TPS: false when the text is not TPS (parse_position then says why).
inline bool read_counts(const std::string& text, Counts& c) {
  std::vector<std::string> fields;
  for(const std::string& field : split(text, ' '))
    if(!field.empty())
      fields.push_back(field);
  if(fields.size() < 3 || fields.size() > 5)
    return false;
  const std::vector<std::string> rows = split(fields[0], '/');
  c = Counts();
  c.size = int(rows.size());
  if(c.size < MIN_LEN || c.size > MAX_LEN)
    return false;
  Position start;
  std::string why;
  GameRules::new_game(c.size, c.size, start);
  if(fields.size() == 5 && !GameRules::parse_counts(fields[4], start, why))
    return false;
  for(int colour = 0; colour < 2; colour++) {
    c.startStones[colour] = start.startStones[colour];
    c.startCapstones[colour] = start.startCapstones[colour];
  }
  auto number = [](const std::string& s, size_t from, int& value) {
    if(s.size() <= from || s.size() - from > 6)
      return false;
    value = 0;
    for(size_t k = from; k < s.size(); k++) {
      if(!std::isdigit((unsigned char)s[k]))
        return false;
      value = value * 10 + (s[k] - '0');
    }
    return true;
  };
  for(int r = 0; r < c.size; r++) {
    int x = 0;
    for(const std::string& sq : split(rows[r], ',')) {
      if(sq.empty())
        return false;
      if(sq[0] == 'x' || sq[0] == 'X') {
        int n = 1;
        if(sq.size() > 1 && !number(sq, 1, n))
          return false;
        if(n < 1)
          return false;
        x += n;
        continue;
      }
      if(x >= c.size)
        return false;
      size_t n = sq.size();
      const char last = char(std::toupper((unsigned char)sq.back()));
      const bool cap = last == 'C';
      if(last == 'S' || cap)
        n--;
      if(n == 0 || n > 255)
        return false;
      const int i = point(x, c.size - 1 - r);
      for(size_t k = 0; k < n; k++) {
        if(sq[k] != '1' && sq[k] != '2')
          return false;
        const int colour = sq[k] - '1';
        if(cap && k + 1 == n)
          c.capstones[colour]++;
        else
          c.stones[colour]++;
        if(last == 'S' && k + 1 == n)
          c.walls[colour]++;
        c.of[colour] |= bit(i);
      }
      c.height[i] = int(n);
      if(n == 1 && sq[0] == '2' && n == sq.size())
        c.blackFlatTop |= bit(i);
      x++;
    }
    if(x != c.size)
      return false;
  }
  int turn, move;
  if(!number(fields[1], 0, turn) || (turn != 1 && turn != 2) || !number(fields[2], 0, move) || move < 1)
    return false;
  if(fields.size() >= 4 && !number(fields[3], 0, c.drawClock))
    return false;
  c.ply = (move - 1) * 2 + (turn - 1);
  return true;
}

inline std::string plural(int k, const std::string& word, const std::string& words = "") {
  return std::to_string(k) + " " + (k == 1 ? word : words.empty() ? word + "s" : words);
}

// The squares of a set, in the order a1, b1, ..., a2, ...
inline std::vector<std::string> squares_of(uint64_t set) {
  std::vector<std::string> out;
  for(; set; set &= set - 1)
    out.push_back(square_name(__builtin_ctzll(set)));
  return out;
}

// The texts of some squares: "a", "a and b", "a, b and c".
inline std::string squares_text(const std::vector<std::string>& squares) {
  std::string s;
  for(size_t i = 0; i < squares.size(); i++)
    s += (i == 0 ? "" : i + 1 == squares.size() ? " and " : ", ") + squares[i];
  return s;
}

// The reasons why no game reaches the position, in the order of the file's comment: none when a game can reach it.
inline std::vector<Reason> check(const Counts& c) {
  std::vector<Reason> out;
  const uint64_t on = c.of[0] | c.of[1];
  const std::string game = "a " + std::to_string(c.size) + "x" + std::to_string(c.size) + " game";
  if(c.ply == 0) {
    if(on != 0)
      out.push_back({"opening", "Before the first ply, the board is empty", squares_of(on)});
  }
  else if(c.ply == 1) {
    if(popcount(on) != 1 || c.blackFlatTop != on)
      out.push_back({"opening",
                     "After the first ply, the board holds one black flat: in the swap opening, White's first ply "
                     "places a flat of Black's",
                     squares_of(on)});
  }
  if(c.drawClock > FIFTY_PLIES || c.drawClock > (c.ply < 2 ? 0 : c.ply - 2))
    out.push_back({"drawClock",
                   "The draw clock is at most 50 and at most the plies after the two opening placements", {}});
  if(c.ply < 2)
    return out;
  for(int colour = 0; colour < 2; colour++) {
    const std::string who = NAME[colour];
    // The giver of the starting counts: the size's standard, or this game's own counts (the position's fifth field).
    const bool standardStones = c.startStones[colour] == STONES[c.size];
    const bool standardCaps = c.startCapstones[colour] == CAPSTONES[c.size];
    if(c.stones[colour] > c.startStones[colour])
      out.push_back({"stones",
                     who + " has " + plural(c.stones[colour], "stone") + " on the board, more than the " +
                       std::to_string(c.startStones[colour]) + " that " +
                       (standardStones ? game + " gives each player" : who + " starts with in this game"),
                     squares_of(c.of[colour])});
    if(c.capstones[colour] > c.startCapstones[colour])
      out.push_back({"capstones",
                     who + " has " + plural(c.capstones[colour], "capstone") + " on the board, " +
                       (!standardCaps ? "more than the " + std::to_string(c.startCapstones[colour]) + " that " + who +
                                          " starts with in this game"
                        : CAPSTONES[c.size] == 0 ? "but " + game + " gives no capstones"
                                                 : "more than the " + std::to_string(CAPSTONES[c.size]) + " that " +
                                                     game + " gives each player"),
                     squares_of(c.of[colour])});
  }
  for(int colour = 0; colour < 2; colour++)
    if(c.pieces(colour) == 0)
      out.push_back({"opening",
                     std::string(NAME[colour]) + " has no piece on the board, but the opening places a flat of each colour "
                       "and no piece leaves the board",
                     {}});
    else if(c.stones[colour] == c.walls[colour])
      out.push_back({"opening",
                     std::string(NAME[colour]) + " has no flat stone on the board, but the swap opening places a flat "
                       "of each colour: no flat becomes a wall or a capstone, and no piece leaves the board",
                     squares_of(c.of[colour])});
  // The plies before the draw clock's: placements happen at plies 2 to m - 1, White's at the even ones, Black's at the
  // odd ones.
  const int m = c.ply - c.drawClock;
  const int turns[2] = {m >= 2 ? (m - 1) / 2 : 0, m >= 2 ? (m - 2) / 2 : 0};
  for(int colour = 0; colour < 2; colour++) {
    const int pieces = c.pieces(colour);
    if(pieces == 0 || pieces - 1 <= turns[colour])
      continue;
    std::string text = std::string(NAME[colour]) + " has " + plural(pieces, "piece") + " on the board, but at most " +
                       std::to_string(turns[colour] + 1) + " can be there: the flat that " + NAME[1 - colour] +
                       " placed for " + NAME[colour] + " in the opening, and 1 piece for each turn of " + NAME[colour] +
                       "'s after the opening (" + plural(turns[colour], "turn");
    if(c.drawClock > 0)
      text += " before the last " + plural(c.drawClock, "ply", "plies") + ", which placed no piece: the draw clock";
    text += ")";
    out.push_back({"placements", text, squares_of(c.of[colour])});
  }
  const int spreads = c.ply - c.pieces(0) - c.pieces(1);
  uint64_t stacked = 0;
  for(int i = 0; i < NUM_POINTS; i++)
    if(c.height[i] >= 2)
      stacked |= bit(i);
  const int tall = popcount(stacked);
  if(tall > 0 && spreads >= 0 && tall > spreads * (c.size - 1)) {
    const std::vector<std::string> squares = squares_of(stacked);
    const std::string which = squares_text(squares) + (tall == 1 ? " holds a stack" : " hold stacks");
    const std::string count = std::to_string(c.ply) + " plies and " + plural(c.pieces(0) + c.pieces(1), "piece") +
                              " on the board";
    out.push_back({"stacks",
                   spreads == 0 ? which + ", but no ply was a stack move: each ply after the opening placed a piece (" +
                                    count + ")"
                                : which + ", but the game has only " + plural(spreads, "stack move") + " (" + count +
                                    "), and a stack move drops on at most " + plural(c.size - 1, "square"),
                   squares});
  }
  const int pieces = c.pieces(0) + c.pieces(1);
  const int stones = c.stones[0] + c.stones[1];
  const int walls = c.walls[0] + c.walls[1];
  const int flattenings = c.capstones[0] + c.capstones[1] > 0 ? std::max(0, stones - 2 - walls) : 0;
  const int maxPly = 2 + FIFTY_PLIES * (std::max(0, pieces - 2) + flattenings + 1);
  if(c.ply > maxPly)
    out.push_back({"plies",
                   "The ply number is " + std::to_string(c.ply) + ", but these pieces allow at most " +
                     std::to_string(maxPly) + " plies before the 50-ply draw: the swap opening takes 2 plies, and each "
                       "later placement or flattening permits at most 50 more, then at most 50 plies remain",
                   {}});
  return out;
}

}  // namespace position_check
}  // namespace tak
