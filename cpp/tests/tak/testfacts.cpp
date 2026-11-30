// Tak (abscls-shfz.34): the exact facts of a review (game/tak/tinue.h, game/tak/facts.h), without a build of katago:
//   - positions made by hand: the moves that win at once, a tinue of 3 plies with its proof tree, the road groups, the
//     completing squares and the fewest placements;
//   - on random positions of 3x3, 4x4 and 5x5: the moves that win at once against every legal move played, the tinue
//     solver against a brute-force search of every move of both sides, each proof tree checked against the rules, and
//     the fewest placements against every smaller set of empty squares.
//
// Built and run in WSL, from katagame/cpp:
//   g++ -std=c++17 -O2 -iquote . tests/tak/testfacts.cpp -o testfacts
//   ./testfacts
// It prints the counts of the random checks, then the failures, and its exit code is 0 when every check holds.

#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "../../game/tak/facts.h"
#include "../../game/tak/tinue.h"

using namespace std;
using tak::GameRules;
using tak::Position;
namespace tinue = tak::tinue;
namespace facts = tak::facts;

namespace {

int failures = 0;

void expect(bool ok, const string& what) {
  if(!ok) {
    printf("FAIL: %s\n", what.c_str());
    failures++;
  }
}

Position parse(const string& tps) {
  Position p;
  string why;
  if(!GameRules::parse_position(tps, p, why)) {
    printf("FAIL: %s: %s\n", tps.c_str(), why.c_str());
    failures++;
  }
  return p;
}

string texts(const vector<int>& actions) {
  string out;
  for(int a : actions)
    out += (out.empty() ? "" : " ") + GameRules::action_text(a);
  return out;
}

string squares(uint64_t m) {
  string out;
  for(; m; m &= m - 1)
    out += (out.empty() ? "" : " ") + tak::square_name(__builtin_ctzll(m));
  return out;
}

// Whether `attacker` forces a road within n plies, by every move of both sides (no move left out).
bool brute(const Position& p, int attacker, int n, bool taksOnly) {
  if(GameRules::terminal(p))
    return tinue::road_of(p, attacker);
  if(n <= 0)
    return false;
  vector<int> moves;
  GameRules::legal_actions(p, moves);
  const bool attackerMoves = GameRules::next_player(p) == attacker;
  for(int m : moves) {
    Position q = p;
    GameRules::play(q, m);
    if(attackerMoves) {
      if(tinue::road_of(q, attacker))
        return true;
      if(taksOnly && !tinue::threatens(q))
        continue;
      if(!GameRules::terminal(q) && brute(q, attacker, n - 1, taksOnly))
        return true;
    } else if(!brute(q, attacker, n - 1, taksOnly))
      return false;
  }
  return !attackerMoves;
}

// Whether a proof tree read to its end proves the road: every attacker's move legal, every defence of the rules listed,
// and each line ending in the attacker's road within `left` plies.
bool proves_attack(const Position& p, const tinue::ProofNode& a, int attacker, int left);

bool proves_defences(const Position& p, const vector<tinue::ProofNode>& ds, int attacker, int left) {
  if(GameRules::terminal(p) || left < 2)
    return false;
  vector<int> moves;
  GameRules::legal_actions(p, moves);
  if(moves.size() != ds.size())
    return false;
  for(size_t k = 0; k < moves.size(); k++) {
    const tinue::ProofNode& d = ds[k];
    if(d.action != moves[k] || d.cut)
      return false;
    Position q = p;
    GameRules::play(q, d.action);
    if(d.road) {
      if(!tinue::road_of(q, attacker))
        return false;
      continue;
    }
    if(d.children.size() != 1 || !proves_attack(q, d.children[0], attacker, left - 1))
      return false;
  }
  return true;
}

bool proves_attack(const Position& p, const tinue::ProofNode& a, int attacker, int left) {
  if(GameRules::terminal(p) || left < 1 || a.cut || !GameRules::is_legal(p, a.action) ||
     GameRules::next_player(p) != attacker)
    return false;
  Position q = p;
  GameRules::play(q, a.action);
  if(a.road)
    return tinue::road_of(q, attacker);
  return proves_defences(q, a.children, attacker, left - 1);
}

bool proves(const Position& p, const tinue::ProofNode& root, int attacker, int plies) {
  if(GameRules::next_player(p) == attacker)
    return root.children.size() == 1 && proves_attack(p, root.children[0], attacker, plies);
  return proves_defences(p, root.children, attacker, plies);
}

// Whether placing flats of the player on the squares of m makes its road.
bool road_with(const Position& p, int who, uint64_t m) {
  return tak::joins_edges(tak::road_pieces(p, who) | m, p.size);
}

// Whether some set of k empty squares makes the player's road.
bool some_road(const Position& p, int who, int k, uint64_t from, uint64_t chosen) {
  if(k == 0)
    return road_with(p, who, chosen);
  for(uint64_t m = from; m; m &= m - 1) {
    const uint64_t b = m & (~m + 1);
    if(some_road(p, who, k - 1, m & ~b, chosen | b))
      return true;
  }
  return false;
}

void by_hand() {
  // White's flats a1 b1 c1 and e2: d1 makes two threats, e1 and d2, and Black can stop one. Black's flats are far away.
  const Position p = parse("2,x,2,x,2/x5/x,2,x3/x4,1/1,1,1,x2 1 5");
  vector<int> wins;
  tinue::road_wins(p, wins);
  expect(wins.empty(), "by hand: no road in one, got " + texts(wins));
  expect(!tinue::road_in_one(p), "by hand: road_in_one");
  tinue::Solver s;
  s.settings.plies = 5;
  expect(s.solve(p, 0) == tinue::PROVEN && s.plies == 3, "by hand: a tinue of 3 plies, got " + to_string(s.plies));
  const tinue::ProofNode tree = s.proof(3);
  expect(proves(p, tree, 0, 3), "by hand: the proof tree proves the road");
  uint64_t treeLeft = 1;
  tinue::ProofNode limitedTree;
  expect(!s.proof(3, limitedTree, treeLeft) && treeLeft == 0, "by hand: an oversized proof tree is refused");
  treeLeft = 10000;
  expect(s.proof(3, limitedTree, treeLeft) && proves(p, limitedTree, 0, 3),
         "by hand: a bounded proof tree includes every defence");
  expect(tree.children.size() == 1 && GameRules::action_text(tree.children[0].action) == "d1",
         "by hand: the first move d1");
  // After d1: White's road moves if Black passed, and Black's moves (none win).
  Position q = p;
  GameRules::play(q, GameRules::parse_action(p, "d1", nullptr));
  tinue::road_wins(tinue::passed(q), wins);
  expect(texts(wins) == "e1 Ce1 d2 Cd2 e2-", "by hand: White's road moves after d1, got " + texts(wins));
  tinue::road_wins(q, wins);
  expect(wins.empty(), "by hand: Black has no road move");
  expect(tinue::threatens(q), "by hand: d1 is a tak");
  // The proof tree cut at 1 ply: the move only.
  const tinue::ProofNode cut = s.proof(1);
  expect(cut.children.size() == 1 && cut.children[0].cut && cut.children[0].children.empty(), "by hand: the cut tree");
  // Black to move after d1: lost, with every defence.
  tinue::Solver d;
  d.settings.plies = 4;
  expect(d.solve(q, 0) == tinue::PROVEN && d.plies == 2, "by hand: Black is lost in 2 plies");
  expect(proves(q, d.proof(2), 0, 2), "by hand: the defences' tree");
  // Black forces nothing; at a node limit of 1 the answer is not proven.
  tinue::Solver b;
  expect(b.solve(p, 1) == tinue::NONE, "by hand: Black has no forced road");
  tinue::Solver l;
  l.settings.nodes = 1;
  expect(l.solve(p, 0) == tinue::NOT_PROVEN, "by hand: not proven at 1 node");
  expect(l.created == 1, "by hand: iterative deepening stays within the node limit");

  // A stack move's line (spread_line) includes the wall that ends the open run, and no square past the edge.
  Position wall = p;
  const int c3 = tak::point(2, 2), d3 = tak::point(3, 2);
  wall.walls |= tak::bit(d3);
  expect(tinue::detail::spread_line(wall, c3, 2) == (tak::bit(c3) | tak::bit(d3)),
         "by hand: a stack move's line includes the wall");
  expect(tinue::detail::spread_line(p, tak::point(4, 1), 2) == tak::bit(tak::point(4, 1)),
         "by hand: a stack move's line stops at the edge");

  // The road groups and their edges.
  const vector<facts::Group> white = facts::groups(p, 0);
  expect(white.size() == 2 && squares(white[0].squares) == "a1 b1 c1" && white[0].edges == (2 | 8) &&
           squares(white[1].squares) == "e2" && white[1].edges == 4,
         "by hand: White's groups");
  const vector<facts::Group> black = facts::groups(p, 1);
  expect(black.size() == 4 && black[3].edges == (1 | 4), "by hand: Black's groups, e5 on the top and the last file");
  expect(tak::roads(q, 0).completing == (tak::bit(tak::point(4, 0)) | tak::bit(tak::point(3, 1))),
         "by hand: the completing squares after d1");
  const facts::Placements fp = facts::fewest_placements(p, 0);
  expect(fp.count == 2 && road_with(p, 0, fp.squares) && tak::popcount(fp.squares) == 2,
         "by hand: White needs 2 placements, got " + to_string(fp.count) + " " + squares(fp.squares));
  // Walls cut paths: a file of Black's walls leaves White no road along the ranks, and White's file a needs 4 flats.
  // The walls are no road pieces of Black's either: its file e needs 4 flats under its flat on e5.
  const Position w = parse("x2,2S,x,2/x2,2S,x2/x2,2S,x2/x2,2S,x2/1,1,2S,x2 1 6");
  const facts::Placements fw = facts::fewest_placements(w, 0);
  expect(fw.count == 4 && road_with(w, 0, fw.squares) && tak::popcount(fw.squares) == 4,
         "by hand: White's file a, got " + to_string(fw.count) + " " + squares(fw.squares));
  const facts::Placements fb = facts::fewest_placements(w, 1);
  expect(fb.count == 4 && squares(fb.squares) == "e1 e2 e3 e4",
         "by hand: Black's file e, got " + to_string(fb.count) + " " + squares(fb.squares));
}

// A position after a random game of n plies (a game that ended is played again).
Position random_position(mt19937_64& rng, int size, int n) {
  for(;;) {
    Position p;
    GameRules::new_game(size, size, p);
    vector<int> moves;
    for(int k = 0; k < n && !GameRules::terminal(p); k++) {
      GameRules::legal_actions(p, moves);
      // Placements more often than stack moves, so the boards fill as games do.
      int m = moves[rng() % moves.size()];
      for(int t = 0; t < 2 && tak::action_channel(m) >= 3; t++)
        m = moves[rng() % moves.size()];
      GameRules::play(p, m);
    }
    if(!GameRules::terminal(p))
      return p;
  }
}

void random_checks() {
  mt19937_64 rng(34);
  int roadsChecked = 0, proven[2] = {0, 0}, solved = 0, placements = 0, quiet = 0;
  for(int t = 0; t < 6000; t++) {
    const int size = t % 3 == 0 ? 3 : t % 3 == 1 ? 4 : 5;
    const Position p = random_position(rng, size, 4 + int(rng() % (size * size)));
    // The moves that win at once, for each player.
    for(int who = 0; who < 2; who++) {
      const Position q = who == GameRules::next_player(p) ? p : tinue::passed(p);
      vector<int> moves, expected, got;
      GameRules::legal_actions(q, moves);
      for(int m : moves) {
        Position r = q;
        GameRules::play(r, m);
        if(tinue::road_of(r, who))
          expected.push_back(m);
      }
      tinue::road_wins(q, got);
      expect(got == expected,
             "road_wins " + GameRules::position_text(q) + ": " + texts(got) + " vs " + texts(expected));
      expect(tinue::road_in_one(q) == !expected.empty(), "road_in_one " + GameRules::position_text(q));
      roadsChecked++;
      // The fewest placements: the path makes the road, and no set of one fewer does.
      const facts::Placements fp = facts::fewest_placements(p, who);
      const uint64_t empty = tak::board_mask(size) & ~tak::occupied(p);
      if(fp.count >= 0) {
        expect(tak::popcount(fp.squares) == fp.count && road_with(p, who, fp.squares) &&
                 (fp.count == 0 || !some_road(p, who, fp.count - 1, empty, 0)),
               "fewest_placements " + GameRules::position_text(p));
      } else
        expect(!road_with(p, who, empty), "no placements " + GameRules::position_text(p));
      placements++;
    }
    // The solver against the brute force: every bound up to 5 plies on 3x3, 3 on 4x4 (4 for the defender to move).
    if(size == 5)
      continue;
    for(int attacker = 0; attacker < 2; attacker++) {
      int found[2] = {0, 0};
      for(int taksOnly = 0; taksOnly < 2; taksOnly++) {
        const bool attackerMoves = GameRules::next_player(p) == attacker;
        const int most = size == 3 ? (attackerMoves ? 5 : 4) : (attackerMoves ? 3 : 2);
        tinue::Solver s;
        s.settings.plies = most;
        s.settings.quietPlies = taksOnly ? 0 : most;
        const tinue::Status status = s.solve(p, attacker);
        int least = 0;
        for(int n = attackerMoves ? 1 : 2; n <= most && least == 0; n += 2)
          if(brute(p, attacker, n, taksOnly != 0))
            least = n;
        expect(status != tinue::NOT_PROVEN, "solver without a limit " + GameRules::position_text(p));
        expect((status == tinue::PROVEN ? s.plies : 0) == least,
               "solver " + GameRules::position_text(p) + " attacker " + to_string(attacker) + " taksOnly " +
                 to_string(taksOnly) + ": " + to_string(s.plies) + " vs " + to_string(least));
        if(status == tinue::PROVEN) {
          expect(proves(p, s.proof(s.plies), attacker, s.plies), "proof tree " + GameRules::position_text(p));
          proven[taksOnly]++;
        }
        found[taksOnly] = least;
        solved++;
      }
      // A road that only a quiet move forces first, or forces sooner.
      if(found[0] != 0 && found[0] != found[1])
        quiet++;
    }
  }
  printf("road moves: %d positions, fewest placements: %d, solver: %d runs, %d proven (all moves), %d (taks only), "
         "%d by a quiet move\n", roadsChecked, placements, solved, proven[0], proven[1], quiet);
}

// Positions of random 3x3 games where only a quiet first move forces the road, in 5 plies: the brute force and the
// solver with every move find it, the solver with taks only does not.
void quiet_wins() {
  for(const char* tps : {"x,1,2/x,2S,1/x3 1 3 0", "x2,1/x,2S,1/x2,2 1 3 0", "x,2,1/x,1S,x/x2,2 2 3 1",
                         "x,2,1/x2,2S/1,x2 1 3 0", "x2,1/x,2S,x/2,1,x 1 3 0"}) {
    const Position p = parse(tps);
    const int a = GameRules::next_player(p);
    expect(!brute(p, a, 3, false) && brute(p, a, 5, false) && !brute(p, a, 5, true), string("quiet case ") + tps);
    tinue::Solver s;
    s.settings.plies = 7;
    const bool proven = s.solve(p, a) == tinue::PROVEN && s.plies == 5 && proves(p, s.proof(5), a, 5);
    expect(proven, string("quiet win ") + tps);
    if(proven) {
      Position q = p;
      GameRules::play(q, s.proof(1).children[0].action);
      expect(!tinue::threatens(q), string("quiet win, the first move is quiet ") + tps);
    }
    tinue::Solver t;
    t.settings.plies = 5;
    t.settings.quietPlies = 0;
    expect(t.solve(p, a) == tinue::NONE, string("quiet win, taks only ") + tps);
    tinue::Solver u;
    u.settings.plies = 5;
    u.settings.quietPlies = 4;
    expect(u.solve(p, a) == tinue::NONE, string("quiet win, quiet moves to 4 plies ") + tps);
  }
}

}  // namespace

int main() {
  by_hand();
  quiet_wins();
  random_checks();
  printf("%d failures\n", failures);
  return failures == 0 ? 0 : 1;
}
