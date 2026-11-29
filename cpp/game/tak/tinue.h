#pragma once
// The exact facts of a review of Tak (the engine repository's games/tak/docs/design/12-browser-module.md): the moves
// that win at once by a road, and a solver that proves a forced road (a tinue) against every defence.
//
// The solver is a proof-number search (Allis, van der Meulen and van den Herik, "Proof-number search", Artificial
// Intelligence 66, 1994) over an AND/OR tree with a bound on the plies. The attacker's nodes are OR nodes and the
// defender's AND nodes. Its proof holds under the rules part (gamerules.h): a road of the attacker is the only end
// that counts for the attacker. A road of the defender, a flat ending (a flat win, a flat tie) and the 50-ply draw all
// refute a line. At its node limit it says "not proven", never a guess.
//
// It searches every move of the defender, and every move of the attacker with one exception, which the engine
// repository's games/tak/binding/forced_road.h proves for the puzzle suite: with 3 plies left, only a move that
// threatens a road at once (a tak) can force a road. In short: after a move that is no tak, the defender places a
// piece on an empty square. That uncovers no stack, makes no road of the attacker and gives the attacker no move that
// was not legal before, so the attacker has no road in one. A placement exists in every ongoing game after the
// opening. With more plies left, a quiet move can force a road, so the attacker's quiet moves are searched only while
// at most `quietPlies` plies are left (a setting). With more plies left, the attacker plays taks only, as Topaz's
// tinue search does. A road in one is always found.
//
// A defender's move that leaves the attacker no road in one is the only kind that needs a search below it: every other
// defence loses at once. Such a defence has a leaf in the search tree. Reading the proof finds its road move again.

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "gamerules.h"
#include "roads.h"

namespace tak {
namespace tinue {

inline bool road_of(const Position& p, int player) { return p.end == ROAD && p.roadWinner == player; }

// Whether the squares of `road` join two opposite edges of a board of side n.
inline bool joins(uint64_t road, int n) {
  const uint64_t row = (uint64_t(1) << n) - 1;
  const uint64_t starts[2] = {road & roads_detail::WEST, road & row};
  const uint64_t goals[2] = {roads_detail::WEST << (n - 1), row << ((n - 1) * MAX_LEN)};
  for(int axis = 0; axis < 2; axis++) {
    uint64_t group = starts[axis], last = 0;
    while(group != last) {
      last = group;
      group |= neighbours(group) & road;
    }
    if(group & goals[axis])
      return true;
  }
  return false;
}

// The position with the other player to move, the same pieces: the moves that the player who moved last would have if
// the player to move passed. The rules have no pass: only the facts read this position.
inline Position passed(const Position& p) {
  Position q = p;
  q.ply++;
  return q;
}

namespace detail {
// The squares that a spread from square i in the direction can change: i and the squares of its run, the wall at the
// run's end too (a capstone can flatten it). A spread changes no other square's top, so a road that a spread makes lies
// in the player's road pieces and these squares.
inline uint64_t spread_line(const Position& p, int i, int direction) {
  bool wallAfter;
  const int open = open_run(p, i, direction, wallAfter);
  const int run = open + (wallAfter ? 1 : 0);
  uint64_t line = bit(i);
  int x = i % MAX_LEN, y = i / MAX_LEN;
  for(int s = 0; s < run; s++) {
    x += DX[direction];
    y += DY[direction];
    line |= bit(point(x, y));
  }
  return line;
}

// Calls f(action) for each legal move of the player to move that can make that player's road: the placements on the
// squares that complete it (a flat and a capstone, as the reserve has them), and the spreads whose line can join it (a
// superset: f plays each). Stops when f is true.
template <class F>
bool road_candidates(const Position& p, F f) {
  if(GameRules::terminal(p) || p.ply < 2)
    return false;
  const int me = GameRules::next_player(p);
  for(uint64_t c = roads(p, me).completing; c; c &= c - 1) {
    const int i = __builtin_ctzll(c);
    if(p.stones[me] > 0 && f(place_action(i, FLAT)))
      return true;
    if(p.capstones[me] > 0 && f(place_action(i, CAP)))
      return true;
  }
  const uint64_t road = road_pieces(p, me);
  std::vector<int> moves;
  GameRules::legal_actions(p, moves);
  int square = -1;
  bool can[4] = {};
  for(int m : moves) {
    const int channel = action_channel(m);
    if(channel < 3)
      continue;
    const int i = action_point(m);
    if(i != square) {  // legal_actions gives each square's spreads together
      square = i;
      for(int d = 0; d < 4; d++)
        can[d] = joins(road | spread_line(p, i, d), p.size);
    }
    if(can[channel_direction(channel)] && f(m))
      return true;
  }
  return false;
}
}  // namespace detail

// Every move with which the player to move wins at once by a road: the placements of a flat or a capstone (a wall never
// completes a road) and the spreads. A move that makes both roads wins for the mover. In the order of legal_actions.
inline void road_wins(const Position& p, std::vector<int>& out) {
  out.clear();
  const int me = GameRules::next_player(p);
  detail::road_candidates(p, [&](int m) {
    if(action_channel(m) < 3) {
      out.push_back(m);
      return false;
    }
    Position q = p;
    GameRules::play(q, m);
    if(road_of(q, me))
      out.push_back(m);
    return false;
  });
  std::sort(out.begin(), out.end());
}

// Whether the player to move has a road in one move.
inline bool road_in_one(const Position& p) {
  const int me = GameRules::next_player(p);
  return detail::road_candidates(p, [&](int m) {
    if(action_channel(m) < 3)
      return true;
    Position q = p;
    GameRules::play(q, m);
    return road_of(q, me);
  });
}

// Whether the player who moved last has a road in one move if the player to move passes: the last move was a tak.
inline bool threatens(const Position& p) { return !GameRules::terminal(p) && road_in_one(passed(p)); }

// The answer of the solver.
enum Status { PROVEN, NONE, NOT_PROVEN };

// A node of a proof tree as it is read: an attacker's move with the defences after it, or a defence with the attacker's
// answer. The root holds the attacker's first move when the attacker is to move, else the defences.
struct ProofNode {
  int action = -1;    // the move to this node, -1 at the root
  bool road = false;  // an attacker's move: it makes the road. A defence: it makes the attacker's road itself
  bool cut = false;   // the tree that was asked for ends here, though the proof goes on
  std::vector<ProofNode> children;  // after an attacker's move, each defence; after a defence, the attacker's answer
};

struct Settings {
  int plies = 9;         // the most plies to the road, the attacker's road move counted: odd when the attacker moves
  int quietPlies = 5;    // the attacker's quiet moves (no tak) are searched only with at most this many plies left
  uint64_t nodes = 0;    // the most nodes that the search makes, summed over its bounds; 0: no limit
};

class Solver {
 public:
  Settings settings;
  uint64_t created = 0;  // the nodes made, over every bound
  int plies = 0;         // the least plies of the proof, when proven

  // Whether `attacker` forces a road from p within settings.plies plies against every defence. It searches the bounds
  // of one more attacker move each time (1, 3, 5... plies when the attacker moves, 2, 4, 6... when the defender
  // does), so a proof is one of the fewest plies, and stops at the first proof or at the node limit.
  Status solve(const Position& p, int attacker) {
    root_ = p;
    attacker_ = attacker;
    created = 0;
    plies = 0;
    if(GameRules::terminal(p) || p.ply < 2)
      return NONE;
    const bool attackerMoves = GameRules::next_player(p) == attacker;
    for(int bound = attackerMoves ? 1 : 2; bound <= settings.plies; bound += 2) {
      if(settings.nodes > 0 && created >= settings.nodes)
        return NOT_PROVEN;
      bound_ = bound;
      nodes_.assign(1, Node());
      created++;
      evaluate(p, 0, 0);  // a root decided by its own position needs no search
      if(nodes_[0].pn != 0 && nodes_[0].dn != 0 && !search())
        return NOT_PROVEN;
      if(nodes_[0].pn == 0) {
        plies = bound;
        return PROVEN;
      }
    }
    return NONE;
  }

  // The proof tree of the last proof, to `depth` plies from the root (at least 1).
  ProofNode proof(int depth) const {
    ProofNode root;
    uint64_t remaining = UINT64_MAX;
    proof(depth, root, remaining);
    return root;
  }

  // The same with a budget of move nodes, shared across trees. False means the budget ran out: discard root.
  // The browser runtime cannot catch exceptions, so a resource limit must use an explicit result.
  bool proof(int depth, ProofNode& root, uint64_t& remaining) const {
    root = ProofNode();
    if(GameRules::next_player(root_) == attacker_)
      return attack(root_, 0, 1, depth, root.children.emplace_back(), remaining);
    return defences(root_, 0, 1, depth, root.children, remaining);
  }

 private:
  static constexpr uint32_t INF = 1u << 30;
  struct Node {
    int32_t action = -1;
    uint32_t pn = 1, dn = 1;
    int32_t first = -1;  // the first child's index, -1 before the node is expanded
    int32_t count = 0;
  };

  Position root_;
  int attacker_ = 0, bound_ = 0;
  std::vector<Node> nodes_;

  static uint32_t add(uint32_t a, uint32_t b) { return std::min(INF, a + b); }

  static bool count_proof(uint64_t& remaining) {
    if(remaining == 0)
      return false;
    --remaining;
    return true;
  }

  // Sets a new node's numbers from its own position, at `depth` plies from the root. Returns false when the node is
  // refuted (dn 0). A road in one for the attacker proves an attacker's node at once.
  bool evaluate(const Position& q, int depth, int at) {
    Node& n = nodes_[at];
    const int left = bound_ - depth;
    if(GameRules::terminal(q)) {
      set(n, road_of(q, attacker_));
      return n.dn != 0;
    }
    if(GameRules::next_player(q) == attacker_) {
      if(left >= 1 && road_in_one(q))
        set(n, true);
      else if(left < 3)
        set(n, false);
    } else if(left < 2)
      set(n, false);
    return n.dn != 0;
  }

  static void set(Node& n, bool proved) {
    n.pn = proved ? 0 : INF;
    n.dn = proved ? INF : 0;
  }

  // The proof-number search at the current bound, until the root is decided. False at the node limit.
  bool search() {
    std::vector<int> path;
    while(nodes_[0].pn != 0 && nodes_[0].dn != 0) {
      // The most-proving node: down the child of the least proof number at the attacker's nodes, of the least disproof
      // number at the defender's.
      path.assign(1, 0);
      Position q = root_;
      int at = 0;
      while(nodes_[at].count > 0) {
        const Node& n = nodes_[at];
        const bool orNode = GameRules::next_player(q) == attacker_;
        int best = n.first;
        for(int c = n.first; c < n.first + n.count; c++)
          if(orNode ? nodes_[c].pn < nodes_[best].pn : nodes_[c].dn < nodes_[best].dn)
            best = c;
        GameRules::play(q, nodes_[best].action);
        at = best;
        path.push_back(at);
      }
      if(!expand(q, at, int(path.size()) - 1))
        return false;
      for(int k = int(path.size()) - 1; k >= 0; k--) {
        Node& n = nodes_[path[k]];
        if(n.first < 0 || n.count == 0)
          continue;  // decided by its expansion
        const bool orNode = (GameRules::next_player(root_) == attacker_) == (k % 2 == 0);
        uint32_t pn = orNode ? INF : 0, dn = orNode ? 0 : INF;
        for(int c = n.first; c < n.first + n.count; c++) {
          const Node& ch = nodes_[c];
          pn = orNode ? std::min(pn, ch.pn) : add(pn, ch.pn);
          dn = orNode ? add(dn, ch.dn) : std::min(dn, ch.dn);
        }
        n.pn = pn;
        n.dn = dn;
      }
    }
    return true;
  }

  // Whether the attacker's move m, played from an attacker's node with `left` plies left, needs a search: a tak always,
  // a quiet move only with 5 plies left or more (the proof above) and at most settings.quietPlies.
  bool searched(const Position& q, int left) const {
    if(threatens(q))
      return true;
    return left >= 5 && left <= settings.quietPlies;
  }

  // Expands the node `at` of position q, at `depth` plies from the root: its children, each evaluated. False at the
  // node limit.
  bool expand(const Position& q, int at, int depth) {
    const int left = bound_ - depth;
    const bool orNode = GameRules::next_player(q) == attacker_;
    std::vector<int> moves;
    GameRules::legal_actions(q, moves);
    std::vector<Node> kids;
    std::vector<Position> positions;
    for(int m : moves) {
      Position r = q;
      GameRules::play(r, m);
      if(orNode) {
        if(road_of(r, attacker_)) {  // the attacker wins at once: the node is proved
          set(nodes_[at], true);
          nodes_[at].first = int32_t(nodes_.size());
          return true;
        }
        if(GameRules::terminal(r) || !searched(r, left))
          continue;
      } else {
        if(road_of(r, attacker_))
          continue;  // the defence loses at once
        if(GameRules::terminal(r)) {  // a defender's road, a flat ending or the 50-ply draw: refuted
          set(nodes_[at], false);
          nodes_[at].first = int32_t(nodes_.size());
          return true;
        }
      }
      Node k;
      k.action = m;
      kids.push_back(k);
      positions.push_back(r);
    }
    if(settings.nodes > 0 && created + kids.size() > settings.nodes)
      return false;
    nodes_[at].first = int32_t(nodes_.size());
    nodes_[at].count = int32_t(kids.size());
    if(kids.empty()) {  // no move of the attacker can force the road; every defence loses at once
      set(nodes_[at], !orNode);
      return true;
    }
    for(size_t c = 0; c < kids.size(); c++) {
      nodes_.push_back(kids[c]);
      created++;
      const bool open = evaluate(positions[c], depth + 1, int(nodes_.size()) - 1);
      if(!orNode && !open) {  // a defence that refutes: the defender's node is refuted
        nodes_.resize(nodes_[at].first);
        nodes_[at].count = 0;
        set(nodes_[at], false);
        return true;
      }
    }
    // The numbers before the parents' update: the attacker's node as the least of its children, the defender's as the
    // sum (search() updates the path from here).
    return true;
  }

  // The first move of the attacker that wins at once from q.
  static int first_road(const Position& q) {
    std::vector<int> wins;
    road_wins(q, wins);
    return wins.empty() ? -1 : wins[0];
  }

  // An attacker's node of the proof (its move and the defences after it), read from the node `at` of position q at
  // `ply` plies from the root.
  bool attack(const Position& q, int at, int ply, int depth, ProofNode& a, uint64_t& remaining) const {
    if(!count_proof(remaining))
      return false;
    const Node& n = nodes_[at];
    if(n.count == 0) {  // proved by a road in one: the first such move
      a.action = first_road(q);
      if(a.action < 0)
        throw std::logic_error("tinue proof has no road move");
      a.road = true;
      return true;
    }
    int child = n.first;
    for(int c = n.first; c < n.first + n.count; c++)
      if(nodes_[c].pn == 0) {
        child = c;
        break;
      }
    a.action = nodes_[child].action;
    if(ply >= depth) {
      a.cut = true;
      return true;
    }
    Position r = q;
    GameRules::play(r, a.action);
    return defences(r, child, ply + 1, depth, a.children, remaining);
  }

  // Every defence from position q (the node `at`, defender to move) at `ply` plies from the root, each with the
  // attacker's answer: the node's children for those that the tree holds, and the defences that lose at once.
  bool defences(const Position& q, int at, int ply, int depth, std::vector<ProofNode>& out,
                uint64_t& remaining) const {
    std::vector<int> moves;
    GameRules::legal_actions(q, moves);
    const Node& n = nodes_[at];
    int c = n.first;
    for(int m : moves) {
      if(!count_proof(remaining))
        return false;
      ProofNode d;
      d.action = m;
      Position r = q;
      GameRules::play(r, m);
      if(road_of(r, attacker_))
        d.road = true;
      else if(ply >= depth)
        d.cut = true;
      else {
        while(c < n.first + n.count && nodes_[c].action != m)
          c++;
        if(c >= n.first + n.count)
          throw std::logic_error("tinue proof is missing a legal defence");
        if(!attack(r, c, ply + 1, depth, d.children.emplace_back(), remaining))
          return false;
      }
      out.push_back(std::move(d));
    }
    return true;
  }
};

}  // namespace tinue
}  // namespace tak
