// The running normalization of AZdb's statistics (game/diversitynormalizer.h), the front's for every game, without a
// build of katago (the engine repository's abscls-shfz.26): on a stub game of three statistics in two groups, the
// weights of the groups, z with its floor and its clip, and the running averages after finished sides. A game's own
// tests check its normalizer on its own groups (tests/tak/testdiversity.cpp; Blueprints' in the engine repository,
// games/blueprints/tests/test_diversity_cpp.py).
//
// Built and run in WSL, from katagame/cpp:
//   g++ -std=c++17 -O2 -iquote . tests/testdiversitynormalizer.cpp -o testdiversitynormalizer
//   ./testdiversitynormalizer
// It prints the failures, and its exit code is 0 when every check holds.

#include <cmath>
#include <cstdio>
#include <string>

#include "../game/diversitynormalizer.h"

using namespace std;

namespace {

// A stub game: statistics 0 and 1 in a group of two, statistic 2 alone.
struct Stub {
  static constexpr int NUM_STATISTICS = 3;
  static constexpr int NUM_GROUPS = 2;
  static constexpr int GROUP_SIZE[NUM_GROUPS] = {2, 1};
  static constexpr double SIGMA_FLOOR = 0.1;
  static constexpr double CLIP = 3.0;
  static constexpr double ALPHA = 0.9;
};
using StubNormalizer = GameInterface::RunningDiversityNormalizer<Stub>;

int failures = 0;

void near(double got, double want, const string& what) {
  if(!(fabs(got - want) <= 1e-12)) {
    printf("FAIL %s: got %.17g, want %.17g\n", what.c_str(), got, want);
    failures++;
  }
}

void stub() {
  const double mean[3] = {1.0, 0.0, 0.0}, sd[3] = {2.0, 0.0, 1.0};
  StubNormalizer n(mean, sd);
  near(n.alpha, 0.9, "the default alpha is the game's");
  near(StubNormalizer::groupWeight(0), 1.0 / sqrt(2.0), "the group of two");
  near(StubNormalizer::groupWeight(1), 1.0 / sqrt(2.0), "the group of two");
  near(StubNormalizer::groupWeight(2), 1.0, "the group of one");
  near(n.mean(0), 1.0, "the seed's mean");
  near(n.sd(0), 2.0, "the seed's sd");
  double z[3];
  const double x[3] = {3.0, 0.05, -10.0};
  n.z(x, z);
  near(z[0], 1.0 / sqrt(2.0), "one standard deviation, times the group's weight");
  near(z[1], 0.5 / sqrt(2.0), "an sd of 0 raised to the floor of 0.1");
  near(z[2], -3.0, "the clip");
  // Two finished sides: m1 and m2 move a tenth of the way to each side's mean of x and of x^2.
  const double side[2 * 3] = {2.0, 0.0, 0.0, 4.0, 0.0, 0.0};
  n.update(side, 2);
  near(n.mean(0), 0.9 * 1.0 + 0.1 * 3.0, "m1 after one side");
  near(n.sd(0), sqrt(0.9 * 5.0 + 0.1 * 10.0 - 1.2 * 1.2), "m2 after one side");
  n.update(side, 1);
  near(n.mean(0), 0.9 * 1.2 + 0.1 * 2.0, "m1 after a side of one position");
  const double before = n.mean(0);
  n.update(nullptr, 0);
  near(n.mean(0), before, "a side without positions changes nothing");
}

}  // namespace

int main() {
  stub();
  if(failures > 0)
    printf("%d checks failed\n", failures);
  else
    printf("The running normalization of the statistics: every check holds\n");
  return failures > 0 ? 1 : 0;
}
