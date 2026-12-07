// KataGame fork (abscls-il4e.12): the cost of the root views' halving against the split on the same positions, the
// measure that comes before the halving's match (the engine repository's
// games/blueprints/docs/research/root-views-halving.md, "The implementation's steps", 4).
//
//   benchrootviews CONFIG MODEL POSITIONS VISITS [OVERRIDES]
//
// CONFIG is the analysis engine's config (configs/analysis_blueprints.cfg), with OVERRIDES (key=value,..., as
// -override-config: for example the match's viewOrientation=randomGame,ignorePreRootHistory=false). POSITIONS is a file
// of lines "LABEL STATE" (GameInterface::stateText) of positions whose cover has several views. For each position, both
// searches of the root's views (RootViews::search, as the analysis engine searches a query) on a new AsyncBot of the
// config's search settings with VISITS visits: the split (rootViewsHalving and rootViewsChildViews off) and the halving
// (both on), the split first at the even positions and the halving first at the odd ones, each from an empty cache of
// the network. For each search the test prints the network's rows (NNEvaluator::numRowsProcessed: its evaluations), the
// cache's hits (numCacheHits), the searches and their visits, the process's CPU time (getrusage: the search threads
// and the network's server threads) and the wall time. At the end: the sums, and the halving's over the split's.
// Exit code 0 when every search gave a move.

#include <sys/resource.h>

#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "../../core/config_parser.h"
#include "../../core/global.h"
#include "../../core/logger.h"
#include "../../core/rand.h"
#include "../../core/timer.h"
#include "../../neuralnet/nneval.h"
#include "../../program/rootviews.h"
#include "../../program/setup.h"
#include "../../search/asyncbot.h"

using namespace std;
using json = nlohmann::json;

//The process's CPU time in seconds, every thread's.
static double cpuSeconds() {
  struct rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  return (double)usage.ru_utime.tv_sec + usage.ru_utime.tv_usec * 1e-6 + (double)usage.ru_stime.tv_sec +
         usage.ru_stime.tv_usec * 1e-6;
}

struct Cost {
  uint64_t rows = 0, hits = 0;
  int64_t searches = 0, visits = 0;
  double cpu = 0.0, wall = 0.0;
  int moves = 0;
  void add(const Cost& c) {
    rows += c.rows;
    hits += c.hits;
    searches += c.searches;
    visits += c.visits;
    cpu += c.cpu;
    wall += c.wall;
    moves += c.moves;
  }
};

int main(int argc, char** argv) {
  if(argc != 5 && argc != 6) {
    fprintf(stderr, "usage: benchrootviews CONFIG MODEL POSITIONS VISITS [OVERRIDES]\n");
    return 2;
  }
  Board::initHash();
  ScoreValue::initTables();
  ConfigParser cfg(argv[1]);
  if(argc == 6 && string(argv[5]) != "")
    cfg.overrideKeys(ConfigParser::parseCommaSeparated(argv[5]));
  //The analysis engine's search threads of a query, as it loads its params.
  cfg.applyAlias("numSearchThreadsPerAnalysisThread", "numSearchThreads");
  const int64_t visits = Global::stringToInt64(argv[4]);
  Logger logger(nullptr, false, true, false, false);
  SearchParams params = Setup::loadSingleParams(cfg, Setup::SETUP_FOR_ANALYSIS);
  params.maxVisits = visits;
  params.maxPlayouts = (int64_t)1 << 50;
  params.maxTime = 1e20;
  if(!cfg.contains("conservativePass"))
    params.conservativePass = true;  //the analysis engine's default
  const RootViews::Settings base = RootViews::loadSettings(cfg);
  Setup::initializeSession(cfg);
  Rand seedRand("benchrootviews");
  NNEvaluator* nnEval = Setup::initializeNNEvaluator(
    argv[2], argv[2], "", cfg, logger, seedRand, params.numThreads, NNPos::MAX_BOARD_LEN, NNPos::MAX_BOARD_LEN,
    Setup::MaxBatchSizeRequest::requireFromConfig(), false, false, Setup::SETUP_FOR_ANALYSIS);

  vector<std::pair<string, string>> lines;
  {
    ifstream in(argv[3]);
    string line;
    while(getline(in, line)) {
      line = Global::trim(line);
      if(line.empty() || line[0] == '#')
        continue;
      const size_t space = line.find(' ');
      lines.push_back({line.substr(0, space), line.substr(space + 1)});
    }
  }
  Cost sums[2];  //the split's, the halving's
  int failures = 0, positions = 0;
  for(size_t k = 0; k < lines.size(); k++) {
    GameRules::Position p;
    string why;
    if(!GameInterface::parseState<GameRules>(lines[k].second, p, why)) {
      fprintf(stderr, "%s: not a state: %s\n", lines[k].first.c_str(), why.c_str());
      failures++;
      continue;
    }
    Board board;
    board.setPosition(p);
    const Player pla = board.nextPla();
    const BoardHistory hist(board, pla, Rules(), 0);
    const vector<string> views = RootViews::cover(board);
    if(views.size() < 2) {
      fprintf(stderr, "%s: a cover of %d view, skipped\n", lines[k].first.c_str(), (int)views.size());
      continue;
    }
    positions++;
    Cost costs[2];
    for(int turn = 0; turn < 2; turn++) {
      const int which = (int)(k % 2 == 0 ? turn : 1 - turn);  //0 the split, 1 the halving
      RootViews::Settings settings = base;
      settings.halving = which == 1;
      settings.childViews = which == 1;
      AsyncBot bot(params, nnEval, &logger, "benchrootviews " + lines[k].first);
      RootViews::Report report;
      report.perspective = P_WHITE;
      nnEval->clearCache();
      const uint64_t rows0 = nnEval->numRowsProcessed(), hits0 = nnEval->numCacheHits();
      const double cpu0 = cpuSeconds();
      ClockTimer timer;
      json ret;
      RootViews::Choice choice;
      const bool suc = RootViews::search(&bot, board, hist, pla, views, TimeControls(), 1.0, settings, report,
                                         std::function<void()>(), std::function<bool()>(), ret, choice);
      Cost& c = costs[which];
      c.wall = timer.getSeconds();
      c.cpu = cpuSeconds() - cpu0;
      c.rows = nnEval->numRowsProcessed() - rows0;
      c.hits = nnEval->numCacheHits() - hits0;
      c.moves = suc && choice.loc != Board::NULL_LOC ? 1 : 0;
      if(suc) {
        c.searches = ret["rootInfo"]["searches"].get<int64_t>();
        c.visits = ret["rootInfo"]["visits"].get<int64_t>();
      }
      if(c.moves == 0)
        failures++;
    }
    printf("%s views %d | split rows %llu hits %llu searches %lld visits %lld cpu %.3f wall %.3f | halving rows %llu "
           "hits %llu searches %lld visits %lld cpu %.3f wall %.3f\n", lines[k].first.c_str(), (int)views.size(),
           (unsigned long long)costs[0].rows, (unsigned long long)costs[0].hits, (long long)costs[0].searches,
           (long long)costs[0].visits, costs[0].cpu, costs[0].wall, (unsigned long long)costs[1].rows,
           (unsigned long long)costs[1].hits, (long long)costs[1].searches, (long long)costs[1].visits, costs[1].cpu,
           costs[1].wall);
    fflush(stdout);
    sums[0].add(costs[0]);
    sums[1].add(costs[1]);
  }
  auto ratio = [](double a, double b) { return b > 0 ? a / b : 0.0; };
  for(int which = 0; which < 2; which++) {
    const Cost& s = sums[which];
    const double n = std::max(1, positions);
    printf("%s: %d positions, a search: %.1f rows, %.1f cache hits, %.2f searches, %.1f visits, %.3f s CPU, "
           "%.3f s wall\n",
           which == 0 ? "the split" : "the halving", positions, s.rows / n, s.hits / n, s.searches / n, s.visits / n,
           s.cpu / n, s.wall / n);
  }
  printf("the halving over the split: rows %.3f, cache hits %.3f, searches %.3f, visits %.3f, CPU %.3f, wall %.3f\n",
         ratio((double)sums[1].rows, (double)sums[0].rows), ratio((double)sums[1].hits, (double)sums[0].hits),
         ratio((double)sums[1].searches, (double)sums[0].searches),
         ratio((double)sums[1].visits, (double)sums[0].visits),
         ratio(sums[1].cpu, sums[0].cpu), ratio(sums[1].wall, sums[0].wall));
  delete nnEval;
  NeuralNet::globalCleanup();
  if(failures > 0) {
    printf("benchrootviews: %d failures\n", failures);
    return 1;
  }
  return 0;
}
