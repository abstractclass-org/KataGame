#pragma once
// Tak's bot part of the game interface (game/botinterface.h), for the alpha-beta search (search/alphabeta.h): the flat
// margin under the komi and the road groups' reach, and no move ordering. It is the gauntlet's start line (the engine
// repository's games/tak/docs/design/09-strength-play-and-analysis.md), not a strong engine.

#include <algorithm>

#include "../botinterface.h"
#include "gamerules.h"

namespace tak {

// The komi that the bot plays for, in half-flats, added to Black's flat count (as result_with_komi). A position does
// not hold its komi, so the match sets it, for the whole process: the komi that the match's result uses, and not while
// a search runs (the search releases Python's lock, and it reads the komi as it goes).
inline int bot_half_komi = 0;

// The rules part as the search reads it: the ends of a game, under the bot's komi.
struct BotRules : GameRules {
  static float result(const Position& p) { return float(result_with_komi(p, bot_half_komi)); }

  // The search adds the mover's score minus the opponent's to an end's value, to choose among ends of one result. Tak
  // pays no margin, so the winner's score is minus the plies played: an earlier win is worth more, and so is a later
  // loss. A draw is worth 0. The hash leaves out the move number, so the table can give a win the plies of another path
  // to the same position. That can change which win the search prefers, and never the result.
  static double score(const Position& p, int player) {
    const float white = result(p);
    return white != 0 && player == (white > 0 ? 0 : 1) ? -double(p.ply) : 0.0;
  }

  // The search's table keeps values from one search to the next, so a position under another komi is another key.
  static Hash128 hash(const Position& p) {
    Hash128 h = GameRules::hash(p);
    h.hash0 ^= mix64(uint64_t(int64_t(bot_half_komi)));
    return h;
  }
};

// The reach of the player's road groups (joined flats and capstones on top): the most ranks or files that one group
// spans (gamerules.h, group_reach). A road spans the board's side.
inline int road_reach(const Position& p, int player) {
  const uint64_t road = p.owner[player] & ~p.walls;
  int reach = 0;
  for(uint64_t left = road; left;) {
    // The lowest square left, and every square joined to it.
    const uint64_t group = connected(left & (~left + 1), road);
    left &= ~group;
    reach = std::max(reach, group_reach(group));
  }
  return reach;
}

struct GameBot {
  using Rules = BotRules;

  // In flats, for the player to move:
  // - the flat margin under the komi, as the rules count it at a flat ending: the result if the game ended now;
  // - the reach of the longest road group, minus the opponent's, because the other way to win is a group that reaches
  //   across. One square of reach counts as one flat: a placed flat gives either of them, at the same price of one
  //   ply. So a flat that extends the group is worth more than one elsewhere, and a wall, which counts for neither, is
  //   placed only against what the search sees the opponent do.
  static double evaluate(const Position& p) {
    const double white = popcount(flats(p, 0)) - popcount(flats(p, 1)) - 0.5 * bot_half_komi +
                         road_reach(p, 0) - road_reach(p, 1);
    return GameRules::next_player(p) == 0 ? white : -white;
  }
};

static_assert(GameInterface::checkBot<GameBot>(), "Tak's bot part");

}  // namespace tak
