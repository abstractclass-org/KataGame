#ifndef GAME_DIVERSITYNORMALIZER_H_
#define GAME_DIVERSITYNORMALIZER_H_

/*
 * The running normalization of AZdb's statistics of a position (GameInterface: Diversity, Diversity::Normalizer), for
 * every game that gives them. A game's Diversity::Normalizer is RunningDiversityNormalizer<Diversity>, so that the
 * running averages change in one place for every game.
 *
 * z = (x - mean) / max(sd, SIGMA_FLOOR), clipped to [-CLIP, CLIP], times 1 / sqrt(the size of its group), so that each
 * group adds the same variance. The mean and the standard deviation are running estimates over the positions of every
 * member, as exponential moving averages of x and of x^2. At each finished side (one player's positions in one game),
 * m1 <- alpha m1 + (1 - alpha) (the side's mean of x), and the same for m2 with x^2. Then sd = sqrt(max(0, m2 - m1^2)).
 * The seed is each statistic's mean and standard deviation over a reference's positions, the population's as the
 * reference's.
 *
 * D, the game's Diversity, gives:
 *   NUM_STATISTICS          int: the statistics.
 *   NUM_GROUPS, GROUP_SIZE  int and int[NUM_GROUPS]: the groups in the order of the statistics, and the size of each.
 *   SIGMA_FLOOR, CLIP       double: the least standard deviation in z, and z's bound.
 *   ALPHA                   double: the running estimates' decay at each finished side, the default of alpha.
 * D may be incomplete where the game names RunningDiversityNormalizer<D> (in D's own body, as its Normalizer).
 */

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace GameInterface {

template<class D> struct RunningDiversityNormalizer {
  static constexpr int N = D::NUM_STATISTICS;
  double alpha;
  double m1[N] = {}, m2[N] = {};  // the running averages of x and of x^2
  double weight[N] = {};

  // Statistic i's weight, 1 / sqrt(the size of its group).
  static double groupWeight(int i) {
    int g = 0, end = D::GROUP_SIZE[0];
    while(i >= end)
      end += D::GROUP_SIZE[++g];
    return 1.0 / std::sqrt(double(D::GROUP_SIZE[g]));
  }

  RunningDiversityNormalizer(const double* seedMean, const double* seedSd, double alpha = D::ALPHA) : alpha(alpha) {
    for(int i = 0; i < N; i++) {
      m1[i] = seedMean[i];
      m2[i] = seedSd[i] * seedSd[i] + seedMean[i] * seedMean[i];
      weight[i] = groupWeight(i);
    }
  }
  // One finished side: the statistics of its positions, one position after another (positions x N numbers). A side
  // without positions changes nothing.
  void update(const double* x, int positions) {
    if(positions <= 0)
      return;
    double sum[N] = {}, squares[N] = {};
    for(int k = 0; k < positions; k++)
      for(int i = 0; i < N; i++) {
        const double v = x[size_t(k) * N + i];
        sum[i] += v;
        squares[i] += v * v;
      }
    for(int i = 0; i < N; i++) {
      m1[i] = alpha * m1[i] + (1.0 - alpha) * (sum[i] / positions);
      m2[i] = alpha * m2[i] + (1.0 - alpha) * (squares[i] / positions);
    }
  }
  double mean(int i) const { return m1[i]; }
  double sd(int i) const { return std::sqrt(std::max(0.0, m2[i] - m1[i] * m1[i])); }
  // The normalized statistics: (x - mean) / max(sd, SIGMA_FLOOR), clipped to [-CLIP, CLIP], times the group's weight.
  void z(const double* x, double* out) const {
    for(int i = 0; i < N; i++) {
      const double v = (x[i] - m1[i]) / std::max(sd(i), D::SIGMA_FLOOR);
      out[i] = std::max(-D::CLIP, std::min(D::CLIP, v)) * weight[i];
    }
  }
};

}  // namespace GameInterface

#endif  // GAME_DIVERSITYNORMALIZER_H_
