#ifndef PROGRAM_HUMANSTARTS_H_
#define PROGRAM_HUMANSTARTS_H_

//KataGame fork (2026-11-11, abscls-7ald): self-play's starts from positions of people's games. A share of the games
//(humanStartProb) starts from a state of a file (humanStartsFile), drawn uniformly over the file's states. The file
//holds the states as the game's texts (GameInterface::stateText), so only a game that gives one (Blueprints) has
//them. The engine repository's games/blueprints/tools/human_starts.py writes the file from strong people's games,
//and its games/blueprints/README.md, "Human starts", gives the method.
//
//A start is RGSC's exact state (program/rgsc.h) with a context of its own: the komi 0, as in the people's game, and no
//asymmetric playouts, frozen (Sgf::PositionSample::frozenContext), so that no komi is drawn and none compensates, and
//the game's result teaches the position's own value. The state keeps its turn number (the actions before it), which
//the move's temperature reads. Then the game's own draws at a start (GameInterface::drawStart): Blueprints draws the
//view's orientation under viewOrientation = randomGame, as for a game from the standard start.
//
//Self-play marks the game as RGSC marks its restarts: its rows' C74 holds Rgsc::SOURCE_HUMAN, AZdb's games file its
//rgsc_source, and its SGF record gtype=humanpos. It is member 0 against itself, and AZdb's league takes nothing from
//it, as from RGSC's restarts. It offers RGSC's buffer no candidate, and it takes no fork.
//
//The file's lines are JSON objects. The first is the header: {"format": "human-starts", "version": 1, ...}, with the
//source's description for the dashboard (the other fields). Each other line is a start: {"state": TEXT, "turn": N, ...}
//(the tool adds the game and the site's move it comes from). The load checks each state: its text gives a state back
//(GameInterface::parseState, under the game's settings, such as the rule of the view's orientation), and that state's
//text is the line's own. A state that fails is rejected and counted, as is a state already in the file. The draw takes
//the states that the load kept.
//
//With humanStartProb 0 (the default), self-play draws nothing and runs as without this file.
//
//KataGame fork (abscls-ump8): KataGo's hint positions (KataGo's hintPosesDir and hintPosesProb, play.cpp) as starts of
//this kind. A file of hint positions (hintStartsFile, the header's format HINT_FORMAT) holds starts as above, each with
//a hint: an action of the state, in its rules' view, that the network's policy hides (the engine repository's
//games/blueprints/tools/hint_miner.py). A share hintStartProb of the games starts from it, each drawn by its weight, as
//KataGo draws its hints. At the start's first action, self-play applies the hint as KataGo's play.cpp applies its
//hintLoc: a full search of 4 times the visits, in which the hint gets almost as many visits as the most visited move
//(searchexplorehelpers.cpp) and 2% of the root's policy (searchhelpers.cpp), with the search's own targets. Then the
//game goes on as self-play. One draw of [0, 1) gives a game its start: below humanStartProb the file of starts, then
//below humanStartProb + hintStartProb the file of hints, so each share is of all games. The game is marked as a start
//from people's positions (Rgsc::SOURCE_HUMAN), with KataGo's mode of a hint position (FinishedGameData::MODE_HINTPOS:
//C55 = 5 in its rows, gtype=hintpos in its SGF record).
//
//The hint's view. The game's draws at the start (drawStart) can turn the start's view (Blueprints' orientation under
//viewOrientation = randomGame). The hint then names its action in the start's rules' view (GameInterface::viewAction:
//the action with the same child position), or else, when self-play searches the root's views, in the view of the file's
//frame (GameInterface::viewInFrame). The hint's turn searches its root in that view alone (play.cpp). A hint that no
//such view holds leaves the game to draw its start as without the file.

#include <cstdint>
#include <istream>
#include <string>
#include <vector>

#include "../core/config_parser.h"
#include "../core/rand.h"
#include "../dataio/sgf.h"
#include "../program/rgsc.h"

namespace HumanStarts {

  //The formats of the files' header lines (starts, and starts with hints), and their version.
  extern const char* FORMAT;
  extern const char* HINT_FORMAT;
  constexpr int VERSION = 1;

  struct Settings {
    //The share of self-play's games that start from the file. 0: none.
    double prob = 0.0;
    std::string file;
    //KataGame fork (abscls-ump8): the share of the games that start from the file of hint positions. 0: none.
    double hintProb = 0.0;
    std::string hintFile;
    static Settings load(ConfigParser& cfg);
    bool enabled() const { return prob > 0.0; }
    bool hintsEnabled() const { return hintProb > 0.0; }
  };

  //The context of every start: the komi 0 and no asymmetric playouts.
  Rgsc::Context context();

  //The hint of a start in the frame of its draws: hint, a legal action of before (in its rules' view), as an action of
  //start, before with the game's draws at its start (drawStart). loc gets it in start's rules' view (view "") when that
  //view holds it, else, with views true, hint itself in the view of before's frame (view, GameInterface::viewInFrame).
  //False, with the reason, when neither holds it.
  bool hintAtStart(
    const Board& before, Loc hint, const Board& start, bool views, Loc& loc, std::string& view, std::string& why);

  class Starts {
   public:
    //hints: a file of hint positions (HINT_FORMAT), each start with its hint and its weight.
    explicit Starts(bool hints = false);

    //Loads the file. Throws when it cannot be read, its header is not one of this format and version, or no state is
    //kept.
    void load(const std::string& file);
    //Loads the lines of a stream, the same way (the file's, or a test's), a line at a time.
    void read(std::istream& in);

    bool hasHints() const { return hints; }
    int64_t rejected() const { return numRejected; }
    int64_t duplicates() const { return numDuplicates; }
    //The states that the load kept, in the file's order: each state's text, key (Rgsc::stateKey with context()) and
    //turn number.
    const std::vector<Rgsc::Entry>& states() const { return entries; }
    //A file of hints: each state's hint, an action of its rules' view, and its weight, in the same order.
    const std::vector<Loc>& hintLocs() const { return hintsOfStates; }
    const std::vector<double>& weights() const { return weightsOfStates; }
    //The load's summary for the log.
    std::string summary() const;

    //Draws a start: uniformly over the states, or by their weights in a file of hints. entry gets its state, and start
    //the game's exact start from it (Rgsc::startOf), with the game's draws at its start (GameInterface::drawStart). In
    //a file of hints, start gets the hint (hintLoc and hintView, hintAtStart, with views: whether self-play searches
    //the root's views). False, with the reason, when the state does not come back with its key, or no view holds the
    //hint.
    bool draw(Rand& rand, int xSize, int ySize, Rgsc::Entry& entry, Sgf::PositionSample& start, std::string& why,
              bool views = false) const;

   private:
    bool hints;
    std::vector<Rgsc::Entry> entries;
    std::vector<Loc> hintsOfStates;
    std::vector<double> weightsOfStates;
    std::vector<double> cumulativeWeights;
    int64_t numRejected = 0;
    int64_t numDuplicates = 0;
    //The first reasons of the rejections, for the summary.
    std::vector<std::string> firstRejections;
  };
}

#endif  // PROGRAM_HUMANSTARTS_H_
