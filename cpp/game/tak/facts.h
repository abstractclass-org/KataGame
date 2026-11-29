#pragma once
// The road facts of a review of Tak (the engine repository's games/tak/docs/design/12-browser-module.md): each player's
// road groups with the edges that each touches, the empty squares where a flat completes the player's road, and the
// fewest placements that the player needs for a road, with one such path. The moves that win at once and the tinue
// solver are in tinue.h.

#include <cstdint>
#include <deque>
#include <vector>

#include "gamerules.h"
#include "roads.h"

namespace tak {
namespace facts {

// A road group: one player's road pieces (flats and capstones on top) joined by orthogonal steps, and the edges that it
// touches, bit d for the direction d of the moves (+ the top rank's edge, - the first rank's, > the last file's, < the
// first file's).
struct Group {
  uint64_t squares = 0;
  int edges = 0;
};

// The edges that the square i is on, as Group's bits.
inline int square_edges(int i, int n) {
  const int x = i % MAX_LEN, y = i / MAX_LEN;
  return (y == n - 1 ? 1 : 0) | (y == 0 ? 2 : 0) | (x == n - 1 ? 4 : 0) | (x == 0 ? 8 : 0);
}

// The player's road groups, in the order of their lowest square.
inline std::vector<Group> groups(const Position& p, int who) {
  std::vector<Group> out;
  const uint64_t road = road_pieces(p, who);
  uint64_t left = road;
  while(left) {
    uint64_t group = left & (~left + 1), last = 0;
    while(group != last) {
      last = group;
      group |= neighbours(group) & road;
    }
    left &= ~group;
    Group g;
    g.squares = group;
    for(uint64_t s = group; s; s &= s - 1)
      g.edges |= square_edges(__builtin_ctzll(s), p.size);
    out.push_back(g);
  }
  return out;
}

// The fewest placements that make the player's road, on the board as it is: a path of the player's road pieces and
// empty squares between two opposite edges, each empty square one placement. Spreads, the opponent's moves and the
// reserve play no part. `count` is -1 when no such path exists (the opponent's pieces and the walls cut every one),
// 0 when the road is complete. `squares` is one such path's empty squares: of the paths of the fewest placements, the one that a
// search from the first rank's and the first file's squares, in the order of the squares, finds first.
struct Placements {
  int count = -1;
  uint64_t squares = 0;
};

inline Placements fewest_placements(const Position& p, int who) {
  const int n = p.size;
  const uint64_t road = road_pieces(p, who), empty = board_mask(n) & ~occupied(p);
  Placements best;
  for(int axis = 0; axis < 2; axis++) {
    // A 0-1 breadth-first search (a road piece costs 0, an empty square 1) from the edge's squares.
    int cost[NUM_POINTS], from[NUM_POINTS];
    for(int i = 0; i < NUM_POINTS; i++) {
      cost[i] = -1;
      from[i] = -1;
    }
    std::deque<int> queue;
    const auto weight = [&](int i) { return (road & bit(i)) ? 0 : (empty & bit(i)) ? 1 : -1; };
    for(int k = 0; k < n; k++) {
      const int i = axis == 0 ? point(0, k) : point(k, 0);
      const int w = weight(i);
      if(w < 0 || (cost[i] >= 0 && cost[i] <= w))
        continue;
      cost[i] = w;
      if(w == 0)
        queue.push_front(i);
      else
        queue.push_back(i);
    }
    std::vector<bool> done(NUM_POINTS, false);
    int goal = -1;
    while(!queue.empty()) {
      const int i = queue.front();
      queue.pop_front();
      if(done[i])
        continue;
      done[i] = true;
      const int x = i % MAX_LEN, y = i / MAX_LEN;
      if(axis == 0 ? x == n - 1 : y == n - 1) {
        goal = i;
        break;
      }
      for(int d = 0; d < 4; d++) {
        const int nx = x + DX[d], ny = y + DY[d];
        if(nx < 0 || nx >= n || ny < 0 || ny >= n)
          continue;
        const int j = point(nx, ny), w = weight(j);
        if(w < 0 || done[j] || (cost[j] >= 0 && cost[j] <= cost[i] + w))
          continue;
        cost[j] = cost[i] + w;
        from[j] = i;
        if(w == 0)
          queue.push_front(j);
        else
          queue.push_back(j);
      }
    }
    if(goal < 0 || (best.count >= 0 && cost[goal] >= best.count))
      continue;
    best.count = cost[goal];
    best.squares = 0;
    for(int i = goal; i >= 0; i = from[i])
      if(empty & bit(i))
        best.squares |= bit(i);
  }
  return best;
}

}  // namespace facts
}  // namespace tak
