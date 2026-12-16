// Tak (abscls-shfz.54): each player's starting counts as a rule of the position (game/tak/gamerules.h), self-play's
// draw of Black's starting stones (GameRules::draw_start) and AZdb's statistics of such a start (game/tak/diversity.h),
// without a build of katago:
//   - the notation: a position of other counts writes the counts that differ as a fifth field of PTN's tags, and
//     parse_position and parse_state read it back. The field's errors, and the limits of the counts;
//   - the rules: the legal placements and the end by an empty reserve follow from the counts;
//   - the hash: other counts give another hash, and a position of the standard counts keeps the hash of the formula
//     before the counts (a copy, hash_before);
//   - the draw: its shares on each size over many draws, against the setting's, within the binomial interval that
//     leaves out 1e-7 on each side; one random number a draw, none without a draw; the starts that it leaves as they
//     are; the setting's errors;
//   - AZdb's statistics: a game from a start of Black two short and the same moves from the standard start give the
//     same statistics at every position, and the capstones' share reads the player's own starting capstones.
//
// Built and run in WSL, from katagame/cpp:
//   g++ -std=c++17 -O2 -iquote . tests/tak/testreserves.cpp -o testreserves
//   ./testreserves
// It prints the draws' counts and the failures, and its exit code is 0 when every check holds.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <utility>
#include <string>
#include <vector>

#include "../../game/tak/diversity.h"

using namespace std;
using tak::GameRules;
using tak::Position;

namespace {

int failures = 0;

void expect(bool ok, const string& what) {
  if(!ok) {
    printf("FAIL: %s\n", what.c_str());
    failures++;
  }
}

Position parsed(const string& text) {
  Position p;
  string why;
  expect(GameRules::parse_position(text, p, why), "parse_position takes \"" + text + "\": " + why);
  return p;
}

// The hash before the starting counts were a rule (GameRules::hash as it was), for the positions of the standard
// counts.
Hash128 hash_before(const Position& p) {
  using tak::mix64;
  uint64_t h1 = mix64(0x9E3779B97F4A7C15ULL ^ (uint64_t(p.size) | uint64_t(p.ply % 2) << 4 |
                                                uint64_t(p.ply < 2 ? p.ply : 2) << 5 | uint64_t(p.drawClock) << 8));
  uint64_t h2 = mix64(h1 ^ 0xD1B54A32D192ED03ULL);
  uint64_t on = tak::occupied(p);
  while(on) {
    const int i = __builtin_ctzll(on);
    on &= on - 1;
    const uint64_t key = uint64_t(i) | uint64_t(tak::kind_at(p, i)) << 8 | uint64_t(p.height[i]) << 16;
    h1 ^= mix64(mix64(mix64(0x243F6A8885A308D3ULL ^ key) ^ p.top[i]) ^ p.rest[i]);
    h2 ^= mix64(mix64(mix64(0x13198A2E03707344ULL ^ key) ^ p.top[i]) ^ p.rest[i]);
  }
  return Hash128(h1, h2);
}

void notation() {
  // A 6 x 6 start with Black two stones short: the fifth field, its reserves and its text back.
  Position p = parsed("x6/x6/x6/x6/x6/x6 1 1 0 Flats2=28");
  expect(p.startStones[0] == 30 && p.startStones[1] == 28 && p.stones[1] == 28 && p.capstones[1] == 1,
         "Flats2=28 starts Black with 28 stones and keeps the rest standard");
  expect(GameRules::position_text(p) == "x6/x6/x6/x6/x6/x6 1 1 0 Flats2=28", "the text of Flats2=28");
  Position standard;
  GameRules::new_game(6, 6, standard);
  expect(GameRules::position_text(standard) == "x6/x6/x6/x6/x6/x6 1 1 0", "a standard start has four fields");
  expect(!(GameRules::hash(p) == GameRules::hash(standard)), "Black two short has its own hash");
  vector<Position> starts = {standard};
  for(const char* tag : {"Flats1=29", "Flats2=28", "Caps1=2", "Caps2=0"}) {
    const Position other = parsed(string("x6/x6/x6/x6/x6/x6 1 1 0 ") + tag);
    for(const Position& before : starts)
      expect(!(GameRules::hash(other) == GameRules::hash(before)) &&
               GameRules::position_text(other) != GameRules::position_text(before),
             string("a change to each starting count has its own hash and text: ") + tag);
    starts.push_back(other);
  }
  // Each tag, in any case and order, and a count that restates the standard one; the text names only what differs,
  // in the tags' order.
  p = parsed("x5/x5/x5/x5/x5 1 1 0 caps2=0,FLATS1=21,Caps1=2,flats2=19");
  expect(p.startStones[0] == 21 && p.startStones[1] == 19 && p.startCapstones[0] == 2 && p.startCapstones[1] == 0,
         "the four tags in any case and order");
  expect(GameRules::position_text(p) == "x5/x5/x5/x5/x5 1 1 0 Flats2=19,Caps1=2,Caps2=0",
         "the counts that differ, in the tags' order: " + GameRules::position_text(p));
  expect(GameRules::position_text(parsed("x5/x5/x5/x5/x5 1 1 0 Flats1=21")) == "x5/x5/x5/x5/x5 1 1 0",
         "a field of the standard counts gives the standard text");
  // A position of a game: its reserves come from the board and the counts, and its state text reads back.
  p = parsed("x5/x5/x2,21,x2/x5/1,x3,2 1 4 0 Flats2=19");
  expect(p.stones[0] == 19 && p.stones[1] == 17, "the reserves of a game's position: the counts less the board");
  Position q;
  string why;
  expect(GameRules::parse_state(GameRules::state_text(p), q, why) &&
           GameRules::state_text(q) == GameRules::state_text(p) && q.startStones[1] == 19,
         "the state text keeps the counts: " + GameRules::state_text(p) + " " + why);
  expect(GameRules::parse_state("x5/x5/x5/x5/x5 1 1 0 -,-,-,-,-", q, why) && tak::standard_start(q),
         "a state of the standard counts");
  // The field's errors.
  const char* refused[] = {
    "x5/x5/x5/x5/x5 1 1 0 Stones2=19",           // not PTN's tag
    "x5/x5/x5/x5/x5 1 1 0 Flats2",               // no count
    "x5/x5/x5/x5/x5 1 1 0 Flats2=",              // no count
    "x5/x5/x5/x5/x5 1 1 0 Flats2=-1",            // not a count
    "x5/x5/x5/x5/x5 1 1 0 Flats2=256",           // beyond 255
    "x5/x5/x5/x5/x5 1 1 0 Flats2=19,flats2=18",  // twice
    "x5/x5/x5/x5/x5 1 1 0 Flats2=19,",           // an empty part
    "x5/x5/x5/x5/x5 1 1 0 Flats2=0",             // the opening places one of Black's stones
    "x5/x5/x5/x5/x5 1 1 0 Flats1=0",             // the opening places one of White's stones
    "x8/x8/x8/x8/x8/x8/x8/x8 1 1 0 Flats1=75",   // 129 pieces together
    "x5/x5/x5/x5/x5 1 1 Flats2=19",              // the counts come after the draw clock
    "x5/x5/x5/x5/1,2,x3 1 2 0 Flats2=0",         // no stone for Black
    "x5/x5/x5/x5/1,2,2,x2 1 4 0 Flats2=1",       // more stones on the board than Black starts with
  };
  for(const char* text : refused)
    expect(!GameRules::parse_position(text, q, why) && !why.empty(), string("refused: ") + text);
  expect(GameRules::parse_position("x8/x8/x8/x8/x8/x8/x8/x8 1 1 0 Flats1=74", q, why) && q.startStones[0] == 74,
         "128 pieces together");
  for(const char* text : {"x5/x5/x5/x5/x5 1 1 0  -,-,-,-,-",
                         "x5/x5/x5/x5/x5 1 1 0 Flats2=19  -,-,-,-,-",
                         "x5/x5/x5/x5/x5 1 1 0 Flats2=19 -,-,-,-,- extra"})
    expect(!GameRules::parse_state(text, q, why) && !why.empty(), string("refused state: ") + text);
  // Under the double black stack, Black starts with two stones at least.
  tak::opening = tak::DOUBLE_BLACK_STACK;
  expect(!GameRules::parse_position("x5/x5/x5/x5/x5 1 1 0 Flats2=1", q, why), "one black stone under the stack");
  expect(GameRules::parse_position("x5/x5/x5/x5/x5 1 1 0 Flats2=2", q, why), "two black stones under the stack");
  tak::opening = tak::SWAP;
}

void rules() {
  // Black starts with 3 stones and no capstone on 5 x 5: White's first ply places one of them, and Black places the
  // other two. Black's reserve is then empty, and the flat count ends the game, a tie at 3 flats each.
  Position p = parsed("x5/x5/x5/x5/x5 1 1 0 Flats2=3,Caps2=0");
  const char* moves[] = {"a1", "e5", "c3", "b2", "d4", "a3"};
  for(int m = 0; m < 6; m++) {
    expect(!GameRules::terminal(p), string("the game goes on before ") + moves[m]);
    string why;
    const int action = GameRules::parse_action(p, moves[m], &why);
    expect(action >= 0, string(moves[m]) + ": " + why);
    if(p.ply == 3) {
      vector<int> legal;
      GameRules::legal_actions(p, legal);
      bool cap = false, wall = false;
      for(int a : legal) {
        cap = cap || tak::action_channel(a) == tak::CAP;
        wall = wall || tak::action_channel(a) == tak::WALL;
      }
      expect(!cap && wall, "Black, with no capstone to start, places stones but no capstone");
      expect(GameRules::parse_action(p, "Cd1", &why) < 0, "Black's capstone is refused: " + why);
    }
    GameRules::play(p, action);
  }
  expect(p.stones[1] == 0 && p.end == tak::FLATS && GameRules::result(p) == 0.0f,
         "Black's empty reserve ends the game by the flat count, a tie");
  expect(GameRules::position_text(p) == "x4,1/x3,1,x/2,x,1,x2/x,2,x3/2,x4 1 4 0 Flats2=3,Caps2=0",
         "the end's text keeps the counts: " + GameRules::position_text(p));
  Position back;
  string why;
  expect(GameRules::parse_state(GameRules::state_text(p), back, why) &&
           GameRules::state_text(back) == GameRules::state_text(p) && GameRules::hash(back) == GameRules::hash(p),
         "a state with starting counts and move history reads back");
}

// A game of random legal moves from start, at most plies long; f(position) at each position.
template<class F>
void random_game(Position p, mt19937_64& rng, int plies, F&& f) {
  vector<int> legal;
  for(int k = 0; k < plies && !GameRules::terminal(p); k++) {
    f(p);
    GameRules::legal_actions(p, legal);
    GameRules::play(p, legal[rng() % legal.size()]);
  }
  f(p);
}

void hashes() {
  mt19937_64 rng(54);
  int positions = 0;
  for(int size = tak::MIN_LEN; size <= tak::MAX_LEN; size++)
    for(int game = 0; game < 50; game++) {
      Position p;
      GameRules::new_game(size, size, p);
      random_game(p, rng, 400, [&](const Position& q) {
        positions++;
        if(!(GameRules::hash(q) == hash_before(q)))
          expect(false, "a standard position keeps its hash: " + GameRules::position_text(q));
      });
    }
  printf("the hash of %d positions of the standard counts as before\n", positions);
}

// testkomi's interval (tests/enclosure/testkomi.cpp): the counts of n draws of probability p that at most 1e-7 of the
// draws are below, and at most 1e-7 above.
pair<int, int> interval(int n, double p) {
  const double tail = 1e-7, odds = p / (1.0 - p);
  const int mode = int(min(double(n), floor((n + 1.0) * p)));
  const double atMode =
    exp(lgamma(n + 1.0) - lgamma(mode + 1.0) - lgamma(n - mode + 1.0) + mode * log(p) + (n - mode) * log1p(-p));
  int lo = mode, hi = mode;
  for(double share = atMode; hi < n; hi++) {
    share *= double(n - hi) / (hi + 1) * odds;
    const double next = double(n - hi - 1) / (hi + 2) * odds;
    if(next < 1.0 && share / (1.0 - next) <= tail)
      break;
  }
  for(double share = atMode; lo > 0; lo--) {
    share *= double(lo) / (n - lo + 1) / odds;
    const double next = double(lo - 1) / (n - lo + 2) / odds;
    if(next < 1.0 && share / (1.0 - next) <= tail)
      break;
  }
  return {lo, hi};
}

void draws() {
  string why;
  // The default draws nothing and takes no random number.
  int calls = 0;
  auto counting = [&calls]() {
    calls++;
    return uint64_t(0x9E3779B97F4A7C15ULL) * uint64_t(calls);
  };
  Position p;
  GameRules::new_game(6, 6, p);
  GameRules::draw_start(p, counting);
  expect(calls == 0 && tak::standard_start(p), "the default draws nothing and takes no random number");
  expect(GameRules::set_setting("blackStonesShortRelProbs", "1,0,0", why), "the default: " + why);
  GameRules::draw_start(p, counting);
  expect(calls == 0 && tak::standard_start(p), "the default setting draws nothing and takes no random number");
  // The setting's errors.
  for(const char* value : {"", "a", "1", "1,1", "1,1,1,1", "2,-1,1", "0,0,0", "1,,1", "1,inf,1", "nan,1,1",
                           "1 1,1,1", "1e308,1e308,1e308"})
    expect(!GameRules::set_setting("blackStonesShortRelProbs", value, why) && !why.empty(),
           string("refused: blackStonesShortRelProbs = ") + value);
  for(int opening : {tak::SWAP, tak::DOUBLE_BLACK_STACK}) {
    tak::opening = opening;
    for(int size = tak::MIN_LEN; size <= tak::MAX_LEN; size++)
      for(int shortBy = 0; shortBy < 3; shortBy++) {
        expect(GameRules::set_setting("blackStonesShortRelProbs",
                                      shortBy == 0 ? "1,0,0" : shortBy == 1 ? "0,1,0" : "0,0,1", why), why);
        GameRules::new_game(size, size, p);
        GameRules::draw_start(p, counting);
        const int pieces = p.startStones[0] + p.startStones[1] + p.startCapstones[0] + p.startCapstones[1];
        Position back;
        expect(p.stones[1] == tak::STONES[size] - shortBy && p.stones[0] >= 1 &&
                 p.stones[1] >= (opening == tak::DOUBLE_BLACK_STACK ? 2 : 1) && pieces <= tak::MAX_PIECES &&
                 GameRules::parse_position(GameRules::position_text(p), back, why),
               "every drawn start fits the limits under both openings on " + to_string(size) + " x " + to_string(size));
      }
  }
  tak::opening = tak::SWAP;

  expect(GameRules::set_setting("blackStonesShortRelProbs", "8, 1, 1", why), "8, 1, 1: " + why);
  const double shares[3] = {0.8, 0.1, 0.1};
  mt19937_64 rng(5454);
  auto random = [&rng, &calls]() {
    calls++;
    return rng();
  };
  const int n = 200000;
  for(int size = tak::MIN_LEN; size <= tak::MAX_LEN; size++) {
    int count[3] = {0, 0, 0};
    calls = 0;
    bool others = true, texts = true;
    for(int k = 0; k < n; k++) {
      Position start;
      GameRules::new_game(size, size, start);
      GameRules::draw_start(start, random);
      const int shortBy = tak::STONES[size] - start.startStones[1];
      if(shortBy < 0 || shortBy > 2) {
        expect(false, "a draw of 0, 1 or 2 stones short");
        continue;
      }
      count[shortBy]++;
      others = others && start.stones[1] == start.startStones[1] && start.startStones[0] == tak::STONES[size] &&
               start.stones[0] == tak::STONES[size] && start.startCapstones[0] == tak::CAPSTONES[size] &&
               start.startCapstones[1] == tak::CAPSTONES[size] && start.capstones[0] == tak::CAPSTONES[size] &&
               start.capstones[1] == tak::CAPSTONES[size] && start.ply == 0 && tak::occupied(start) == 0;
      const string text = GameRules::position_text(start);
      Position back;
      string w;
      texts = texts && (shortBy == 0) == (text.find(" Flats2=") == string::npos) &&
              GameRules::parse_position(text, back, w) && GameRules::position_text(back) == text &&
              back.stones[1] == start.stones[1];
    }
    expect(calls == n, "one random number a draw on " + to_string(size) + " x " + to_string(size));
    expect(others, "the draw changes Black's stones alone on " + to_string(size) + " x " + to_string(size));
    expect(texts, "the drawn starts' texts read back on " + to_string(size) + " x " + to_string(size));
    printf("%d x %d: of %d new games,", size, size, n);
    for(int k = 0; k < 3; k++) {
      const pair<int, int> in = interval(n, shares[k]);
      printf(" %d stones short %d [%d, %d]%s", k, count[k], in.first, in.second, k < 2 ? "," : "\n");
      expect(count[k] >= in.first && count[k] <= in.second,
             to_string(k) + " stones short on " + to_string(size) + " x " + to_string(size) + ": " +
               to_string(count[k]));
    }
  }
  // The starts that the draw leaves as they are, with no random number: a position after the first ply, and a start
  // of other counts (a start from an earlier game keeps the reserves that its position holds).
  calls = 0;
  for(const char* text : {"x5/x5/x5/x5/2,x4 2 1", "x5/x5/x5/x5/x5 1 1 0 Flats2=20", "x5/x5/x5/x5/x5 1 1 0 Caps1=0"}) {
    Position start = parsed(text), before = start;
    GameRules::draw_start(start, random);
    expect(GameRules::position_text(start) == GameRules::position_text(before) &&
             GameRules::hash(start) == GameRules::hash(before),
           string("the draw leaves the start ") + text);
  }
  expect(calls == 0, "no random number for a start that the draw leaves");
  expect(GameRules::set_setting("blackStonesShortRelProbs", "1,0,0", why), "back to the default: " + why);
}

void statistics() {
  // The same moves from the standard start and from Black two short: the same statistics, until either game ends.
  mt19937_64 rng(5455);
  int positions = 0;
  for(int size = tak::MIN_LEN; size <= tak::MAX_LEN; size++)
    for(int game = 0; game < 40; game++) {
      Position standard, shortStart;
      GameRules::new_game(size, size, standard);
      shortStart = standard;
      shortStart.startStones[1] = shortStart.stones[1] = uint8_t(tak::STONES[size] - 2);
      vector<int> legal;
      for(int k = 0; k < 300 && !GameRules::terminal(standard) && !GameRules::terminal(shortStart); k++) {
        GameRules::legal_actions(shortStart, legal);
        const int action = legal[rng() % legal.size()];
        GameRules::play(shortStart, action);
        GameRules::play(standard, action);
        for(int player = 0; player < 2; player++) {
          double a[tak::Diversity::NUM_STATISTICS], b[tak::Diversity::NUM_STATISTICS];
          tak::Diversity::statistics(standard, player, a);
          tak::Diversity::statistics(shortStart, player, b);
          bool same = true;
          for(int s = 0; s < tak::Diversity::NUM_STATISTICS; s++)
            same = same && a[s] == b[s];
          positions++;
          if(!same)
            expect(false, "Black two short has the standard start's statistics: " +
                            GameRules::position_text(shortStart) + " for player " + to_string(player));
        }
      }
    }
  printf("the statistics of %d sides from Black two short as from the standard start\n", positions);
  // The capstones' share reads the player's own starting capstones: one of White's two on the board is half.
  const Position p = parsed("x5/x5/x5/x5/1C,2,1,x2 2 2 0 Caps1=2");
  double out[tak::Diversity::NUM_STATISTICS];
  tak::Diversity::statistics(p, 0, out);
  expect(out[tak::Diversity::KINDS + 1] == 0.5, "one of White's two capstones on the board: " +
                                                    to_string(out[tak::Diversity::KINDS + 1]));
}

}  // namespace

int main() {
  notation();
  rules();
  hashes();
  draws();
  statistics();
  if(failures > 0)
    printf("%d checks failed\n", failures);
  else
    printf("every check holds\n");
  return failures > 0 ? 1 : 0;
}
