// Blueprints (the engine repository's abscls-gml5.4 and abscls-gml5.8): the network's inputs version 15 (NNInputs V15),
// version 14's with the planes of reach after its planes (game/blueprints/gameencoding.h, write_reach), and version 16,
// version 15's with the planes of far reach after them:
//   - the packed row of version 15 at each allowed symmetry holds the packed row of version 14 at that symmetry in its
//     first planes, the planes of reach after them and 0 after those, and the same global inputs;
//   - the planes of reach at each symmetry are the reach kernel's (starreach.h) on the image of the position
//     (GameEncoding::sym_position), whose hands are the images of the hands: each star of the image's view on the
//     levels that its value passes (k > REACH_LEVELS[i]), the mover's on MY_REACH and the opponent's on THEIR_REACH,
//     and a star whose value is UNKNOWN or UNAVAILABLE on REACH_UNKNOWN alone;
//   - the packed row of version 16 holds version 15's in its first planes, the planes of far reach after them and 0
//     after those, and the same global inputs. Its planes of far reach are the kernel's with the far steps on the
//     image: each star on the levels that its value passes (k > FAR_REACH_LEVELS[i]) and a star that is NEVER on
//     FAR_NEVER too;
//   - the float rows of versions 15 and 16 (the training rows', NCHW and NHWC) hold the packed row's entries at the
//     identity.
//
//   testreachinputs STATES [EVERY]
//
// STATES: a position's state a line, after its source's name and a tab, as the engine repository's
// games/blueprints/tools/star_reach_check.py --states writes them (GameRules::state_text), as benchstarreach reads
// them. The positions keep their views' orientations. EVERY: the test reads every EVERY-th line (default 1). It prints
// the positions, the rows and each plane of reach's marks. Exit code 0 when every check holds. Built by
// tests/enclosure/build.sh with TESTS=blueprints/testreachinputs, against a Blueprints build.

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "../../core/test.h"
#include "../../game/blueprints/starreach.h"
#include "../../game/boardhistory.h"
#include "../../neuralnet/nninputs.h"

using namespace std;

namespace {

const int S = NNPos::MAX_BOARD_LEN;
const int AREA = S * S;
const int V14 = NNInputs::NUM_FEATURES_SPATIAL_V14, V15 = NNInputs::NUM_FEATURES_SPATIAL_V15;
const int V16 = NNInputs::NUM_FEATURES_SPATIAL_V16;
const int REACH = GameEncoding::NUM_REACH_SPATIAL_INPUTS, FAR = GameEncoding::NUM_FAR_REACH_SPATIAL_INPUTS;

bool bit(const vector<uint32_t>& bits, int i) { return (bits[size_t(i) >> 5] >> (i & 31)) & 1u; }

// The first `prefix` entries of two packed rows are the same: whole words, then the bits of the last one.
void checkPrefix(const vector<uint32_t>& a, const vector<uint32_t>& b, int prefix) {
  for(int w = 0; w < prefix / 32; w++)
    testAssert(a[size_t(w)] == b[size_t(w)]);
  for(int i = prefix / 32 * 32; i < prefix; i++)
    testAssert(bit(a, i) == bit(b, i));
}

// The planes of reach, then of far reach, of p's image under the symmetry, from the kernel on the image: plane c at
// (x, y) is planes[c * AREA + y * S + x]. The planes of reach come from the kernel's near steps alone, as version 15
// reads them.
vector<char> reference(const GameRules::Position& p, int symmetry) {
  const GameRules::Position image = GameEncoding::sym_position(p, symmetry);
  blueprints::StarReach reach, far;
  blueprints::star_reach(image, reach);
  blueprints::star_reach(image, far, blueprints::StarReach::BUDGET, blueprints::StarReach::FAR_BUDGET);
  const int mover = GameRules::next_player(image);
  const blueprints::View view = blueprints::view_of(image);
  vector<char> planes(size_t(REACH + FAR) * AREA, 0);
  for(int player = 0; player < 2; player++) {
    const int levels = (player == mover ? GameEncoding::MY_REACH : GameEncoding::THEIR_REACH) - GameEncoding::MY_REACH;
    const int farLevels =
      (player == mover ? GameEncoding::MY_FAR_REACH : GameEncoding::THEIR_FAR_REACH) - GameEncoding::MY_REACH;
    testAssert(reach.stars[player].size() == far.stars[player].size());
    for(size_t n = 0; n < reach.stars[player].size(); n++) {
      const blueprints::StarReach::Star& s = reach.stars[player][n];
      const int farK = far.stars[player][n].k;
      testAssert(far.stars[player][n].x == s.x && far.stars[player][n].y == s.y);
      int x, y;
      view.view_point(s.x, s.y, x, y);
      if(!blueprints::on_view(x, y))
        continue;
      const size_t point = size_t(y) * S + x;
      if(s.k == blueprints::StarReach::UNKNOWN || s.k == blueprints::StarReach::UNAVAILABLE) {
        planes[size_t(GameEncoding::REACH_UNKNOWN - GameEncoding::MY_REACH) * AREA + point] = 1;
        testAssert(farK == s.k);
        continue;
      }
      testAssert(farK >= 1 && farK < blueprints::StarReach::OVER);  // the far budget never runs out here
      for(int i = 0; i < GameEncoding::NUM_FAR_REACH_LEVELS; i++)
        if(farK > GameEncoding::FAR_REACH_LEVELS[i])
          planes[size_t(farLevels + i) * AREA + point] = 1;
      if(farK == blueprints::StarReach::NEVER)
        planes[size_t(farLevels + GameEncoding::FAR_NEVER) * AREA + point] = 1;
      for(int i = 0; i < GameEncoding::NUM_REACH_LEVELS; i++)
        if(s.k > GameEncoding::REACH_LEVELS[i])
          planes[size_t(levels + i) * AREA + point] = 1;
    }
  }
  return planes;
}

using FillFloats = void (*)(const Board&, const BoardHistory&, Player, const MiscNNInputParams&, int, int, bool, float*,
                            float*, vector<int>*);

// The float rows of a version with `planes` planes against its packed row at the identity.
void checkFloats(FillFloats fill, const vector<uint32_t>& bits, const vector<float>& glob, int planes,
                 const Board& board, const BoardHistory& hist) {
  MiscNNInputParams params;
  vector<float> row(size_t(planes) * AREA), global(glob.size());
  for(const bool nhwc : {false, true}) {
    fill(board, hist, board.nextPla(), params, S, S, nhwc, row.data(), global.data(), NULL);
    testAssert(global == glob);
    for(int c = 0; c < planes; c++)
      for(int point = 0; point < AREA; point++)
        testAssert(row[nhwc ? size_t(point) * planes + c : size_t(c) * AREA + point] ==
                   (bit(bits, c * AREA + point) ? 1.0f : 0.0f));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if(argc < 2 || argc > 3) {
    fprintf(stderr, "usage: testreachinputs STATES [EVERY]\n");
    return 2;
  }
  const long long every = argc > 2 ? atoll(argv[2]) : 1;
  if(every < 1) {
    fprintf(stderr, "EVERY is 1 or more\n");
    return 2;
  }
  Board::initHash();
  ScoreValue::initTables();
  string why;
  if(!GameRules::set_setting("viewOrientation", "randomGame", why)) {
    fprintf(stderr, "%s\n", why.c_str());
    return 2;
  }
  ifstream in(argv[1]);
  if(!in) {
    fprintf(stderr, "cannot open %s\n", argv[1]);
    return 2;
  }
  testAssert(REACH == 9 && V15 == V14 + REACH && FAR == 6 && V16 == V15 + FAR);
  testAssert(GameEncoding::MY_FAR_REACH + 1 == V15 && NNInputs::gameSpatialFeatures(16) == V16);
  testAssert(NNInputs::NUM_FEATURES_GLOBAL_V16 == NNInputs::NUM_FEATURES_GLOBAL_V15);
  testAssert(NNInputs::gameSpatialWords(16) == NNInputs::NUM_SPATIAL_WORDS_V16);
  testAssert(GameEncoding::MY_REACH + 1 == V14);  // the game's planes start after the front's on-board plane
  testAssert(NNInputs::NUM_FEATURES_GLOBAL_V15 == NNInputs::NUM_FEATURES_GLOBAL_V14);
  testAssert(NNInputs::gameSpatialFeatures(15) == V15);
  testAssert(NNInputs::gameSpatialWords(15) == NNInputs::NUM_SPATIAL_WORDS_V15);
  const int G = NNInputs::NUM_FEATURES_GLOBAL_V15;
  vector<uint32_t> bits14(NNInputs::gameSpatialWords(14)), bits15(NNInputs::NUM_SPATIAL_WORDS_V15),
    bits16(NNInputs::NUM_SPATIAL_WORDS_V16);
  vector<float> glob14(G), glob15(G), glob16(G);
  long long marks[REACH + FAR] = {}, positions = 0, rows = 0, lineNumber = 0;
  MiscNNInputParams params;
  string line;
  while(getline(in, line)) {
    if(lineNumber++ % every != 0)
      continue;
    const size_t tab = line.find('\t');
    GameRules::Position p;
    if(tab == string::npos || !GameRules::parse_state(line.substr(tab + 1), p, why)) {
      const string error = tab == string::npos ? "no source's name before a tab" : why;
      fprintf(stderr, "line %lld: %s\n", lineNumber, error.c_str());
      return 2;
    }
    Board board;
    board.setPosition(p);
    const BoardHistory hist(board, board.nextPla(), Rules(), 0);
    const Player pla = board.nextPla();
    for(int symmetry = 0; symmetry < SymmetryHelpers::NUM_SYMMETRIES; symmetry++) {
      if(!SymmetryHelpers::isAllowed(symmetry))
        continue;
      NNInputs::fillRowV14Packed(board, hist, pla, params, S, S, false, bits14.data(), glob14.data(), symmetry);
      NNInputs::fillRowV15Packed(board, hist, pla, params, S, S, false, bits15.data(), glob15.data(), symmetry);
      NNInputs::fillRowV16Packed(board, hist, pla, params, S, S, false, bits16.data(), glob16.data(), symmetry);
      testAssert(glob15 == glob14 && glob16 == glob14);
      checkPrefix(bits15, bits14, V14 * AREA);
      checkPrefix(bits16, bits15, V15 * AREA);
      const vector<char> expected = reference(board.pos, symmetry);
      for(int c = 0; c < REACH + FAR; c++)
        for(int point = 0; point < AREA; point++) {
          const bool got = bit(bits16, (V14 + c) * AREA + point);
          testAssert(got == (expected[size_t(c) * AREA + point] != 0));
          marks[c] += got;
        }
      for(int i = V15 * AREA; i < NNInputs::NUM_SPATIAL_WORDS_V15 * 32; i++)
        testAssert(!bit(bits15, i));
      for(int i = V16 * AREA; i < NNInputs::NUM_SPATIAL_WORDS_V16 * 32; i++)
        testAssert(!bit(bits16, i));
      rows++;
    }
    //The training rows' floats, NCHW and NHWC, at the identity.
    NNInputs::fillRowV15Packed(board, hist, pla, params, S, S, false, bits15.data(), glob15.data(), 0);
    NNInputs::fillRowV16Packed(board, hist, pla, params, S, S, false, bits16.data(), glob16.data(), 0);
    checkFloats(NNInputs::fillRowV15, bits15, glob15, V15, board, hist);
    checkFloats(NNInputs::fillRowV16, bits16, glob16, V16, board, hist);
    positions++;
  }
  testAssert(positions > 0);
  printf("ok: %lld positions, %lld packed rows of versions 15 and 16 against version 14's and the kernel on the "
         "image\n", positions, rows);
  printf("marks of each plane of reach (the mover's 4 levels, the opponent's 4, unknown), then of far reach (the "
         "mover's 2 levels and never, the opponent's):");
  for(int c = 0; c < REACH + FAR; c++)
    printf(" %lld", marks[c]);
  printf("\n");
  ScoreValue::freeTables();
  return 0;
}
