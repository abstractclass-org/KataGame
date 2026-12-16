// Tak (abscls-shfz.24): the position check of the engine protocol (game/tak/positioncheck.h), without a build of katago.
// Each case is a position made by hand as TPS, with the codes of the reasons that the check gives, in order, the squares
// of the first reason, and whether the rules part's parse_position takes the text. The protocol (command/takprotocol.cpp)
// gives describe's "check" from the reasons, and refuses the text with the first reason when parse_position refuses it.
//
// Built and run in WSL, from katagame/cpp:
//   g++ -std=c++17 -O2 -iquote . tests/tak/testpositioncheck.cpp -o testpositioncheck
//   ./testpositioncheck
// It prints each case's reasons, then the failures, and its exit code is 0 when every check holds.

#include <cstdio>
#include <string>
#include <vector>

#include "../../game/tak/positioncheck.h"

using namespace std;
namespace check = tak::position_check;

namespace {

int failures = 0;

void expect(bool ok, const string& what) {
  if(!ok) {
    printf("FAIL: %s\n", what.c_str());
    failures++;
  }
}

struct Case {
  const char* name;
  const char* tps;
  vector<string> codes;    // the reasons' codes, in order
  vector<string> squares;  // the first reason's squares
  bool parses;             // whether parse_position takes the text
  const char* words;       // a part of the first reason's text, or ""
};

string join(const vector<string>& v) {
  string s;
  for(const string& x : v)
    s += (s.empty() ? "" : ",") + x;
  return s;
}

void cases() {
  const vector<Case> all = {
    {"the start", "x6/x6/x6/x6/x6/x6 1 1", {}, {}, true, ""},
    {"a piece before the first ply", "x6/x6/x6/x6/x6/1,x5 1 1", {"opening"}, {"a1"}, false, "Before the first ply"},
    {"a white flat after the first ply", "x6/x6/x6/x6/x6/1,x5 2 1", {"opening"}, {"a1"}, false, "swap opening"},
    {"a black wall after the first ply", "x6/x6/x6/x6/x6/x2,2S,x3 2 1", {"opening"}, {"c1"}, false, "one black flat"},
    {"a black flat after the first ply", "x6/x6/x6/x6/x6/x2,2,x3 2 1", {}, {}, true, ""},
    {"a draw clock during the opening", "x5/x5/x5/x5/2,x4 2 1 1", {"drawClock"}, {}, false,
     "after the two opening placements"},
    {"no white opening flat", "x5/x5/x5/x5/1C,2,x3 1 2", {"opening"}, {"a1"}, true, "no flat stone"},
    {"a wall in place of the opening flat", "x5/x5/x5/x5/1,2S,x3 1 2", {"opening"}, {"b1"}, true,
     "no flat stone"},
    {"too many stones", "1111,1111,111/x3/x3 2 30", {"stones", "opening"}, {"a3", "b3", "c3"}, false,
     "White has 11 stones on the board, more than the 10 that a 3x3 game gives each player"},
    {"a capstone on 3x3", "1C,2,x/x3/x3 1 2", {"capstones", "opening"}, {"a3"}, false,
     "but a 3x3 game gives no capstones"},
    {"two capstones on 5x5", "1C,1C,2,2,x/x5/x5/x5/1,2,x3 1 20", {"capstones"}, {"a1", "a5", "b5"}, false,
     "White has 2 capstones on the board, more than the 1 that a 5x5 game gives each player"},
    {"no black piece", "1,1,x3/x5/x5/x5/x5 1 2", {"opening", "placements"}, {}, true,
     "Black has no piece on the board"},
    {"too many placements", "1,1,1,2,x/x5/x5/x5/x5 1 2", {"placements"}, {"a5", "b5", "c5"}, true,
     "White has 3 pieces on the board, but at most 1 can be there"},
    {"too many placements for the draw clock", "1,1,1,2,2/x5/x5/x5/x5 1 6 6", {"placements"}, {"a5", "b5", "c5"},
     true, "(1 turn before the last 6 plies, which placed no piece: the draw clock)"},
    {"a stack with no stack move", "12,1,2,x2/x5/x5/x5/x5 1 3", {"stacks"}, {"a5"}, true, "no ply was a stack move"},
    {"too many stacks for the stack moves", "12,21,12/x3/x3 2 4", {"stacks"}, {"a3", "b3", "c3"}, true,
     "the game has only 1 stack move (7 plies and 6 pieces on the board), and a stack move drops on at most 2 squares"},
    {"a game's position", "x5/x5/x2,21,x2/x5/1,x3,2 1 4", {}, {}, true, ""},
    {"a game's position with the draw clock", "x5/x5/x2,21,x2/x5/1,x3,2 1 4 2", {}, {}, true, ""},
    {"a draw clock beyond the opening's plies", "x5/x5/x5/x5/1,2,x3 1 2 1", {"drawClock"}, {}, false,
     "after the two opening placements"},
    {"a draw clock beyond 50 and the ply bound", "x5/x5/x5/x5/1,2,x3 2 27 51", {"drawClock", "plies"}, {}, false,
     "at most 50"},
    {"a draw clock beyond 50 within the ply bound", "x5/x5/x5/x5/1,1,2,x2 1 28 51", {"drawClock"}, {}, false,
     "at most 50"},
    {"a plain TPS without its actual clock", "x5/x5/x5/x5/1,2,x3 1 3", {}, {}, true, ""},
    {"the default clock of a plain TPS", "x5/x5/x5/x5/1,2,x3 1 3 0", {}, {}, true, ""},
    {"a ply number beyond the resets", "x5/x5/x5/x5/1,2,x3 2 27 50", {"plies"}, {}, true,
     "allow at most 52 plies"},
    {"a reachable 50-ply draw", "x5/x5/x5/x5/1,2,x3 1 27 50", {}, {}, true, ""},
    {"a wall under a piece (a format error)", "1S2,x2/x3/2,x2 1 3", {}, {}, false, ""},
    {"a capstone under a piece (a format error)", "1C2,x2/x3/2,x2 1 3", {}, {}, false, ""},
    // The starting counts of the fifth field (abscls-shfz.54): the pieces against each player's own counts.
    {"Black two stones short", "x5/x5/x2,21,x2/x5/1,x3,2 1 4 0 Flats2=19", {}, {}, true, ""},
    {"more stones than Black starts with", "2222,2222,2,x/x4/x4/1,x3 1 20 0 Flats2=8", {"stones"},
     {"a4", "b4", "c4"}, false, "Black has 9 stones on the board, more than the 8 that Black starts with in this game"},
    {"more stones than the standard start beside another count", "2222,2222,222/x3/1,x2 1 20 0 Flats1=9",
     {"stones"}, {"a3", "b3", "c3"}, false,
     "Black has 11 stones on the board, more than the 10 that a 3x3 game gives each player"},
    {"a capstone of a game that gives one on 4x4", "x4/x4/x4/1C,2,1,x 2 2 0 Caps1=1", {}, {}, true, ""},
    {"two capstones of a game that gives one", "x4/x4/x4/1C,1C,2,1 2 3 0 Caps1=1", {"capstones"}, {"a1", "b1", "d1"},
     false, "White has 2 capstones on the board, more than the 1 that White starts with in this game"},
    {"a starting count that is not PTN's tag (a format error)", "x5/x5/x5/x5/x5 1 1 0 Stones2=19", {}, {}, false,
     ""},
  };
  for(const Case& c : all) {
    check::Counts counts;
    const bool counted = check::read_counts(c.tps, counts);
    const vector<check::Reason> reasons = counted ? check::check(counts) : vector<check::Reason>();
    vector<string> codes;
    for(const check::Reason& r : reasons)
      codes.push_back(r.code);
    tak::Position p;
    string why;
    const bool parses = tak::GameRules::parse_position(c.tps, p, why);
    printf("%s: %s\n", c.name, c.tps);
    for(const check::Reason& r : reasons)
      printf("  %s [%s]: %s\n", r.code.c_str(), join(r.squares).c_str(), r.text.c_str());
    if(!parses)
      printf("  parse_position: %s\n", why.c_str());
    expect(codes == c.codes, string(c.name) + ": codes " + join(codes) + ", not " + join(c.codes));
    if(!reasons.empty())
      expect(reasons[0].squares == c.squares,
             string(c.name) + ": squares " + join(reasons[0].squares) + ", not " + join(c.squares));
    if(c.words[0] != '\0')
      expect(!reasons.empty() && reasons[0].text.find(c.words) != string::npos,
             string(c.name) + ": the first reason does not say \"" + c.words + "\"");
    expect(parses == c.parses, string(c.name) + ": parse_position " + (parses ? "takes" : "refuses") + " it");
    // The protocol refuses a text that parse_position refuses: with the reasons when there are any, else with the
    // format's error. A text that it takes and that has reasons is a position that describe shows as impossible.
    expect(parses || !why.empty(), string(c.name) + ": a refusal with no why");
  }
  check::Counts counts;
  expect(!check::read_counts("not a position", counts), "a text that is not TPS is counted");
  expect(!check::read_counts("x6/x6 1 1", counts), "a board of 2 rows is counted");
}

}  // namespace

int main() {
  cases();
  if(failures > 0)
    printf("%d checks failed\n", failures);
  else
    printf("every check holds\n");
  return failures > 0 ? 1 : 0;
}
