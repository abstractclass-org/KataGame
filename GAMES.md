# The game interface: the C++ reference

**Status: decided, built.** KataGame plays a game that supplies the game interface. The build chooses one game, as it
chooses one backend. This file is the C++ reference: the members, the conventions, the game layer, the front's changes
to KataGo for every game, the checks, and how to add a game. Its last part is the map of the code that reached
Enclosure directly, with the member that replaced each reference. The decision and its reasons are design 07 of the
engine repository (`docs/design/07-game-interface.md`), and the record of what the second game showed is its design 06,
step 6. Enclosure's own design stays in [ENCLOSURE.md](ENCLOSURE.md).

The interface exists. Enclosure, Connect-4 (`cpp/game/connect4/`), Blueprints and Tak implement both parts, and each
game has its `katago` binary. The front (`Board`, `BoardHistory`), the search, self-play, GTP and the analysis engine
reach the rules through the rules part. The network code reaches the encoding part: the policy layout and the backends
(`NNPos`), the inputs (`NNInputs`), the symmetries (`SymmetryHelpers`) and the training rows (`TrainingWriteBuffers`).
No C++ code outside the game layer names a game, and a check keeps it so ("The game layer"). The trainer reads a game's
facts from the game's module (`python/katago/train/games/`), and a model file names its game ("The model file's game").
The training scripts (`python/selfplay/`) run a run of any game, and `katago version` names the binary's game ("The
training scripts"). The map below gives each step's work.

* [The files](#the-files)
* [Choosing the game](#choosing-the-game)
* [The game layer](#the-game-layer)
* [Conventions](#conventions)
* [The front: KataGo's changes for every game](#the-front-katagos-changes-for-every-game)
* [The rules part](#the-rules-part)
* [The network encoding part](#the-network-encoding-part)
* [The bot part](#the-bot-part)
* [The checks](#the-checks)
* [Adding a game](#adding-a-game)
* [The map: Enclosure outside the game layer](#the-map-enclosure-outside-the-game-layer)

## The files

| File | What it holds |
|---|---|
| `cpp/game/gameinterface.h` | The contract: every member with its meaning, the two static checks, `GameInterface::checkRules<R>()` and `checkEncoding<E>()`, and `GameInterface::symPoint`, KataGo's symmetry of a point. |
| `cpp/game/chosenrules.h` | The choice of game, rules part only: the namespace alias `chosengame` and `GameRules`. The Python binding builds against it. |
| `cpp/game/chosengame.h` | Both parts: `chosenrules.h` and `GameEncoding`. |
| `cpp/game/<game>/gamerules.h` | The game's rules part: `struct GameRules` in the game's namespace, then its check. Enclosure's own position field of the analysis engine is in `game/enclosure/queryposition.h`. |
| `cpp/game/<game>/gameencoding.h` | The game's network encoding part: `struct GameEncoding`, then its check. |
| `cpp/game/diversitynormalizer.h` | `GameInterface::RunningDiversityNormalizer<Diversity>`: the running normalization of AZdb's statistics, each game's `Diversity::Normalizer`. |
| `cpp/game/botinterface.h`, `cpp/game/chosenbot.h` | The bot part's contract, its check `GameInterface::checkBot<B>()`, and the chosen game's `GameBot`. |
| `cpp/game/<game>/gamebot.h` | The game's bot part (optional): `struct GameBot`, then its check. |
| `cpp/search/alphabeta.h` | The alpha-beta search for every game with a bot part. Only the Python binding compiles it. |
| `cpp/game/board.*`, `cpp/game/boardhistory.*` | The front: KataGo's `Board` and `BoardHistory`, which the search calls. They reach the game's rules through the members only. |
| `cpp/game/<game>/ownfiles.txt` | The game's own code outside the game layer (optional): the files that only the game's binary compiles, and that may name the game. |
| `cpp/tests/checkgamelayer.py` | The check that no code outside the game layer names a game. Each build of `katago` and `tests/enclosure/build.sh` run it. |
| `cpp/tests/checkgamelayer_test.py` | The test of the check, on temporary trees with planted uses (Enclosure, Connect-4 and a made-up game with a short name). |
| `cpp/tests/enclosure/testgameinterface.cpp` | Enclosure's members, against the front's code where the front still has a copy, and the next player after each action (no player has two turns in a row), on Enclosure's build. On the build of any game: the defaults of the optional members with stub games, and the build's game's own optional members. |
| `cpp/tests/enclosure/testlegalrows.cpp` | The legal moves in the training rows (`LEGAL_MOVES_IN_ROWS`), for the build's game: the mask of each kind of row against the rules' legal moves, the array's absence in a game without the member, and the writer's stops. |
| `cpp/tests/enclosure/testgameends.cpp` | The end of a game through the front, for the build's game: the rules' end and draws as a class of their own (optional members) in the history, the evaluator, the search's terminal nodes, self-play's targets and rows, and RGSC's outcome, also of a game at the move cap. |
| `cpp/tests/enclosure/testendinghead.cpp` | The ending head (abscls-shfz.49): the value head's option C, the log-softmax, the average over the symmetries, and the search's average over the tree (sums, terminal moves, the view of each player, the analysis's `endingLog`). With no argument it checks the format and the log-softmax, on any build. With a network with the head, one without, and a file of positions, the rest. |
| `cpp/tests/enclosure/testleadmark.cpp` | The mark of a trained lead (abscls-shfz.51): the loader reads model option G as 0 or 1 and refuses any other value, a moved description keeps the mark, a file of version 14 has none, and `NNEvaluator::modelMarksLeadTrained` gives the file's mark. It takes a network of version 15 or later and one of version 14. `python/tests/test_lead_mark.py` checks the exporter's side. |
| `cpp/tests/games/<game>/` | A game of the tests: both parts of a small game, for members that no game of `cpp/game/` builds with yet ("Choosing the game"). `endings` has every kind of ending and `LEGAL_MOVES_IN_ROWS`. `slides` has 469 policy slots, two sizes of board and an opening, and `LEGAL_MOVES_IN_ROWS`. |
| `cpp/tests/enclosure/testgameareas.cpp` | The look-ahead area and the komi area (optional members of the encoding part) through the front, for the build's game: the short-term value targets' lambdas and the komi draw's standard deviation, against each game's pinned areas, and the defaults with stub games. |
| `cpp/tests/enclosure/testcheapsearch.cpp` | Self-play's full and cheap searches (`play.cpp`'s `GameRunner`), for the build's game: the share of full searches among the actions that draw one, with `cheapSearchPerMove`, the search of an action that continues a move, and with `cheapSearchPerTurn`, the search of an action in the turn of the action before it. |
| `cpp/tests/enclosure/testselfplayviews.cpp` | Self-play's search of the root's views (`PlaySettings::rootViews`), for a game with views: each move in its view, the replay, the full searches' visits, `view_action`, RGSC's played entries, the rows and records for `check_rows.py --records`, the passes of a full search with `rootViewsCheapPasses`, and the player's own diversity term in each pass (abscls-e0gz). |
| `cpp/tests/testdiversitynormalizer.cpp` | The running normalization of AZdb's statistics (`game/diversitynormalizer.h`) on a stub game: the groups' weights, z with its floor and its clip, the running averages; standalone (`g++ -std=c++17 -iquote . tests/testdiversitynormalizer.cpp`). |
| `cpp/tests/enclosure/testdiversityinputs.cpp` | AZdb's latent in the network's inputs and cache, for any game: member 0 keeps the cache's hash of an evaluation without a member and the members' hashes differ, the rows of V14 are V13's with the member's one-hot after V13's global inputs (the float rows and the packed rows at each allowed symmetry), the rows of V13 do not read the member, and the training rows have 80 global targets before V14 and 84 in its rows. |
| `cpp/tests/enclosure/testdiversitysearch.cpp` | AZdb's diversity term in the search, for a build's game that gives AZdb's statistics (Blueprints): member 0's search against KataGo's, D on chains, a transposition, the member's choice by its reward, each member's evaluations, the refusals, the tree's clear, and the checks of the root's views with the member's term (abscls-e0gz). |
| `cpp/tests/enclosure/testrows.cpp` | Self-play's games of a config with fixed seeds, and from states of a file: their training rows, and a plain record of each game, for a check of a game's rows outside the C++ code (Tak's `games/tak/tools/check_rows.py` in the engine repository). |
| `cpp/tests/enclosure/testpositions.h`, `tpsboard.h` | The positions of a test's file (`tests/data/<game>_positions.txt`), as the game's actions or as states. And a reader of Tak's positions from their text with none of the game's code, for the tests of Tak's build. |
| `cpp/tests/enclosure/testkomi.cpp` | Komi through the front, for the build's game: the result and the value targets at komis that decide a game, the global inputs at the history's komi, the even-komi search's bracket (an optional member of the encoding part) against KataGo's code and each game's pinned bracket, the two rules where the win-loss value keeps its sign up to the limit (no even komi, or KataGo's bracket end), each game's pinned lead step, the komi draws of each size of board, and a self-play config's komi draws. |

All members are static, and every file is a header. So the compiler sees the same code as in a build for one game, and
the WebAssembly build, the binding and the standalone tests need no new source file.

## Choosing the game

- **CMake:** `-DGAME=enclosure` (the default). The games are the folders of `cpp/game/` that hold a `gamerules.h`. An
  unknown name stops `cmake` with the list of games. A game without `gameencoding.h` also stops it: `katago` needs
  both parts, and the Python binding needs only the rules part. The option defines `KATAGAME_GAME=<name>`.
- **A game of the tests:** `cpp/tests/games/<name>/` holds both parts of a small game. `-DGAME=<name>` builds it as
  the games of `cpp/game/`, and CMake does not list it. A name that a game of `cpp/game/` has too stops `cmake`. It is
  not in the game layer, so it is not a game for the binding, the conformance suite or the check of the game layer.
  Use it to test an optional member before a game has it.
- **The network's board:** CMake reads the line `MAX_BOARD_LEN = N` of the game's trainer module
  (`python/katago/train/games/<name>.py`) and gives `katago`'s build the number as `KATAGAME_NETWORK_BOARD_LEN`, or 0
  for a module that does not write a number (Enclosure's) and for a game without one. A game whose rules play several
  largest boards takes its own from it: Tak's rules part plays 8 x 8 in every other build, and 6 x 6 in `katago`'s. So
  the trainer's module is the one place of the number. In every game whose module writes a number, `chosengame.h` stops
  the compile when the game's `MAX_BOARD_LEN` is not that number. Tak's `katago` does not compile without the module.
  `cmake` stops at a module with two lines that assign `MAX_BOARD_LEN`, at a number with more after it than a comment,
  and at a number with an annotation before it: Python would read another number than CMake.
- **The headers:** `chosenrules.h` includes `<name>/gamerules.h` and makes `chosengame` the alias of the namespace
  `<name>`. `chosengame.h` includes `<name>/gameencoding.h`. A game's folder and its namespace have the same name.
- **Other builds** (the WebAssembly module, the fork's standalone tests) define nothing and get Enclosure. So every
  build command of today still works. The Python binding defines `KATAGAME_GAME` for each game that it builds
  (`core/binding/build.sh` in the engine repository).
- **Every build of `katago` checks both parts:** `board.h` and `rules.h` include `chosengame.h`, so each file that
  uses the front checks both parts. `rules.cpp`, which includes no `Board`, includes `chosenrules.h` first, before
  `rules.h`: it shows that the rules part compiles without the encoding part.
- **The game's own sources:** CMake compiles the `.cpp` files that `game/<name>/ownfiles.txt` lists into the binary of
  that game only ("The game layer").

## The game layer

The game layer is what a game supplies, and the only code that names a game:

- **The game's folder, `cpp/game/<game>/`:** its rules part, its encoding part, its bot part, and the code of its own
  that they call (Enclosure's `engine.h`, `features.h`, `notation.h`). This code reaches no code of the front: the
  front calls it.
- **The choice of game,** `cpp/game/chosen*.h`. They name the default game, Enclosure, for a build that names none.

Every other file of `cpp/` (except `external/`) reaches the game through the interface only: `GameRules`,
`GameEncoding` and `GameBot`, and their members. The front (`Board`, `BoardHistory`, `rules.*`), the interface's
headers (`gameinterface.h`, `botinterface.h`), the search, the network code, the commands and the tests of every game
are in this part.

**A game's own code outside the game layer.** Some code is a game's own, and it uses the front, so it cannot be in the
game's folder: a game's own commands and its tests of the search. The game lists these files in
`game/<game>/ownfiles.txt`, one path a line, with the reason for each. Only these files may name the game, and only
that game's binary compiles them. A command of the game's own registers itself with a static `MainCmds::GameCommand`
(`main.h`): `main.cpp` then dispatches and lists it, and names no game. Enclosure's own files:

| File | What it is |
|---|---|
| `command/enclosureprotocol.cpp`, `.h` | Enclosure's engine protocol (design 04 of the engine repository): the describe action with its edges, points and regions, the cut edge, the outcome's text, the position check, the history planes' edges. The WebAssembly module builds it too. |
| `command/enclosureengine.cpp` | The protocol's native command, `katago enclosure-engine` (a `GameCommand`). |
| `tests/testenclosuresearch.cpp` | The search under two-edge turns, `katago runenclosuretests` (a `GameCommand`). |
| `tests/enclosure/` | The standalone tests of Enclosure's members through the front (`tests/enclosure/build.sh`). |

Blueprints' own files:

| File | What it is |
|---|---|
| `command/blueprintsprotocol.cpp`, `.h` | Blueprints' engine protocol (the engine repository's `games/blueprints/README.md`, "The browser build"): Enclosure's requests in strategyjam.org's moves, with a placement outside the view played through `place_at_site`, the cells and the hands in the site's form, each move's footprint, captured cells and points, an edit's values, and the ownership with its view's place. An analysis searches the root's views (`rootViews`, `program/rootviews.cpp`) in slices, and `describe` gives the cover. The WebAssembly module builds it too. |
| `command/blueprintsengine.cpp` | The protocol's native command, `katago blueprints-engine` (a `GameCommand`). |

Tak's own files:

| File | What it is |
|---|---|
| `command/takprotocol.cpp`, `.h` | Tak's engine protocol, Takumi's (the engine repository's `games/tak/docs/design/12-browser-module.md`): Enclosure's requests in PTN's moves and TPS's positions, with each square's stack, the reserves, the outcome's kind, whether a move flattened a wall, the position check (`game/tak/positioncheck.h`) and the draw chance. |
| `command/takengine.cpp` | The protocol's native command, `katago tak-engine` (a `GameCommand`). |
| `tests/tak/testpositioncheck.cpp` | The position check's reasons on hand-made positions, standalone (`g++ -std=c++17 -iquote . tests/tak/testpositioncheck.cpp`). |

**The check** (`cpp/tests/checkgamelayer.py`, Python's standard library only) fails when a file outside the game layer:

- names a game's namespace (`enclosure::`, `namespace enclosure`, `using namespace enclosure`, an alias such as
  `namespace e = enclosure`).
- includes a header of a game's folder (an `#include` path with `enclosure/` in it), or a header of a game's own code
  outside the game layer (`command/enclosureprotocol.h`), whose code only that game's binary has.
- names the chosen game's namespace (`chosengame::`) beyond the aliases of `chosen*.h`.
- names a member of `GameRules`, `GameEncoding` or `GameBot` that the interface does not have (Enclosure's
  `GameEncoding::sym_edge`). The interface's members are the names that its checks detect: `G::<member>` in
  `gameinterface.h` and `botinterface.h`.
- names an optional member directly, beside its helper: a game may lack it. The optional members are those that a
  helper of `gameinterface.h` or `botinterface.h` calls after its `if constexpr` on the member's detector.
- reads a field of the game's position (`board.pos.edges` names Enclosure's `Position`).

A name counts only as a namespace or as a folder of an include path. The fork's code keeps Enclosure's name in
comments, strings, macros and the names of its generic commands, so a word of a line does not count. A namespace must
have the game's exact name: `hexagon::` is not `hex::`, and `cargo::` is not `go::`. `std::hex` lacks the trailing `::`.
A namespace use still counts after another scope (`app::hex::`) or at the global scope (`::hex::`). The engine
repository's Python checks (`name_pattern` in `pipeline/tests/checkgamenames.py`) share this rule for namespace uses.
They also check identifiers and strings, so they flag a method such as `bytes.hex()`. This C++ check does not flag it.
KataGame cannot import the Python rule, so it keeps its own copy. Each copy names the other.

A game's own file may name its own game, and no other: `tests/enclosure/` cannot include Connect-4's headers. The
check also fails when a game's list names a file that does not exist. Each build of `katago` runs it before it
compiles (the CMake target `checkgamelayer`, when CMake finds Python 3), and so does `tests/enclosure/build.sh`. On
the drive of the training machine (`/mnt/f` in WSL), it reads the 266 files in about 2 s. Connect-4's binary
(`-DGAME=connect4`) builds from the same files as Enclosure's, its own folder aside.

```
python3 tests/checkgamelayer.py            # from katagame/cpp
python3 tests/checkgamelayer_test.py       # its test
```

## Conventions

- **Players:** 0 is the first player (KataGo's Black), 1 the second (White). Enclosure's Blue is 0.
- **Actions:** an `int` from 0 to `NUM_ACTIONS - 1`. Pass is the last, `PASS_ACTION`. Every game has pass. A game whose
  rules have no pass never lists it as legal (Connect-4).
- **Actions on the largest board:** a game numbers its actions on a board of `MAX_BOARD_LEN`, point by point:
  `(y * MAX_BOARD_LEN + x) * POLICY_CHANNELS + channel`, pass last. So an action keeps its number on every board size,
  and `NUM_ACTIONS` is `MAX_BOARD_LEN² × POLICY_CHANNELS + 1`.
- **One copy of the formula in each game:** the front never writes it. It uses an action as its policy index, and it
  asks `action_point` for a move's point. A game writes its numbering once, and its members and its own code call
  that copy: Enclosure's `action_at` and `action_source` (`engine.h`), Connect-4's `action_at`, `action_x` and
  `action_y`. `testgameinterface` checks Enclosure's `point_action` and `action_point` against the policy index.
- **An action is its policy index:** the network's board is the game's largest board (`nnXLen = nnYLen =
  MAX_BOARD_LEN`). So the network's policy index of an action's point and channel is the action itself. The search,
  the evaluator and the backends use an action as its policy index and need no map. The encoding part's check refuses
  a `NUM_ACTIONS` that breaks this rule.
- **Points:** `(x, y)`, `0 <= x < x_size`, `0 <= y < y_size`, with `y = 0` at the bottom (row 1 in the notation).
  Arrays of points are `[y * x_size + x]`.
- **Symmetries:** KataGo's 8 and its numbers: bit `0x2` flips x, bit `0x1` flips y, then bit `0x4` transposes
  (`GameInterface::symPoint`). A game allows a subset. The identity is always in it. A game that allows a transpose
  plays on square boards only: the front's on-board plane does not change under a symmetry.
- **No exceptions:** the WebAssembly build has none. A parser returns `false` or `-1` and gives the reason.

## The front: KataGo's changes for every game

KataGo's methods, parameters and structure stay as they are. The fork replaces Go's rules with the game interface. Every
other file changes only where it relied on Go: moves as points, turns that alternate, Go's input features, the policy's
size, and Go's score scale. Concepts that only Go has (ko, superko, encore phases, handicap, the button, pass-alive
areas) keep their names and signatures, fixed at neutral values. So their callers compile unchanged, and nothing in them
branches on a game.

The fork made these changes for Enclosure, its first game, and every game now uses them. [ENCLOSURE.md](ENCLOSURE.md)
keeps Enclosure's values and the tests of each change on Enclosure.

### Moves and points

A `Loc` stays a 16-bit `short`, but it names two different things:

- **A point,** where KataGo indexes the board: ownership, areas, the planes of the network's inputs and outputs, and the
  symmetries. A point keeps KataGo's layout (`Location::getLoc`), within `Board::MAX_ARR_SIZE`.
- **A move:** `NULL_LOC` (0), `PASS_LOC` (1), or `Board::MOVE_LOC_BASE` plus the game's action. `MOVE_LOC_BASE` is
  `MAX_ARR_SIZE`, so the moves start after the points, and every move `Loc` is below `Board::NUM_MOVE_LOCS`.
  Everything that stores, compares, hashes or passes moves (the search tree, the histories, the training rows) is
  KataGo's. A `Move` is still `(Loc, Player)`.

**Why the two ranges do not overlap:** a non-pass move used as a point is outside every point array. Overlapping ranges
would let some such errors produce wrong answers without a failure. Release builds remove KataGo's `assert`s. The search
tests use a Debug build with assertions and `-D_GLIBCXX_ASSERTIONS`, so these errors fail. The affected arrays now use
`NUM_MOVE_LOCS` or the policy size. Callers that need a point use `action_point`. These callers changed:

- Arrays of `MAX_ARR_SIZE` indexed by a move: `rootSymDupLoc` and `rootSymRepresentativeLoc` (`search.h`), the
  Zobrist table of the subtree value bias (`subtreevaluebiastable.cpp`), the pattern bonus table, and the avoided moves
  (`avoidMoveUntilByLoc`) that `analysis.cpp`, `gtp.cpp`, `evalsgf.cpp` and `startposes.cpp` give the search.
- Arrays of `MAX_ARR_SIZE` that hold one entry for each legal move, which a game can have more of than points:
  `chooseIndexWithTemperature` (`searchhelpers.cpp`), which chooses the played move.
- Loops over points that list the legal moves: the choosers of a random legal move in `playutils.cpp`. With moves
  among the points, all of self-play's random opening moves would fall in one corner, with no error.
- Point functions given a move: `isOnBoard(moveLoc)` in the root checks and in the filter of avoided moves
  (`searchhelpers.cpp`), and `isAdjacentToPla(moveLoc, ...)`.
- A point array read at a move: `rootSafeArea` (`search.h`), in Go's prune of useless root moves, which now skips a
  move ("Go's features, kept neutral"). The array is now a `std::vector`, not a raw array, so that
  `-D_GLIBCXX_ASSERTIONS` catches such a read. The SGF reader (`dataio/sgf.cpp`) reads `superKoBanned` for a point
  only.
- `NNPos::locToPos` took both a move and a point. It now takes moves only, and gives the action, which is the policy
  index. A point's spatial index comes from `NNPos::pointToPos`.

**SGF records** (`dataio/sgf.cpp`, `writeSgfLoc`): a move writes the game's protocol text (`Location::toString`),
since its `Loc` is not a point. A point (the start's pieces, `AB` and `AW`) keeps SGF's letters, which reach 52 points:
a board larger than 52 (Blueprints' view of 67) writes its points as `x,y` numbers. No reader reads these back: the
records are self-play's logs, and the options that read records are refused ("Go's features, kept neutral"). The
dashboard counts their moves (`;B[` and `;W[`).

**The legal moves:** `Board` keeps the legal actions as a bitset (`bitset<NUM_ACTIONS>`), updated with the position,
so `isLegal` is a lookup. The evaluator reads it by policy index, and the evaluator that uses no network
(`debugSkipNeuralNet`) fills every policy entry.

### The player to move in the search

A turn can have several moves, as in Enclosure's 1-2-2 order. The next player comes from `next_player` through
`BoardHistory::presumedNextMovePla`. `getOpp` of the last mover cannot give it. KataGo already fits such turns: each
`SearchNode` stores its own `nextPla`. The search keeps statistics from White's side and reads them with the choosing
player's sign. It does not negate values at each move.

Only the places that derive the next player from the last mover had to change. A survey of the 29 `getOpp` calls in
`search/` found three kinds:

- **The next player after a move:** now `hist.presumedNextMovePla`, which the front sets after every move. These are
  `Search::makeMove` (the root), `Search::playoutDescend` (both branches of the descent), and the four replays of the
  principal variation in `analysisdata.cpp`.
- **The player who made the move into a node:** now `moveHistory.back().pla`. This is the subtree value bias in
  `Search::allocateOrFindNode`. The previous move of its key stays the literal previous move, which can be the same
  player's.
- **"The other player" as an identity:** unchanged. The visit-cap contempt, the side that pondering assumes, and the
  playout doubling advantage each name a player, not the next mover.

The self-play game loop (`program/play.cpp`, `playutils.cpp`) and the analysis engine (`command/analysis.cpp`) take the
next player in the same way. The training rows need no change. KataGo's opponent-policy target is the policy of the
next move, whoever plays it. Value targets use the row's player to move.
[Enclosure's search tests](ENCLOSURE.md#turn-order-in-the-search-step-3) check this.

- **A search needs a move:** Go always has a legal pass, and either colour may search at any time. In these games a
  finished game has no move, and the position gives the player to move. `BoardHistory::turnError` gives the reason ("the
  game is over", "it is b's turn"), and `requireTurn` throws it (`TurnRefused`). Every search
  (`Search::setPlayerToSearch`, `Search::beginSearch`) and every evaluation (`NNEvaluator::evaluate`) starts with
  `requireTurn`, so a new command needs no guard of its own to keep the engine alive:
  - GTP answers a `TurnRefused` as an error. The commands that print their header first, and those of the browser
    modules, ask `turnError` before the search. The modules have no WebAssembly exceptions, so a throw ends a module.
    A command that sets the position gives the root the position's player (`setPositionAndRules`).
  - The analysis engine asks it before each turn's search.
  - A ponder does not start.
  - A tool (`match`, `startposes` and the others) ends with the reason.
- **The graph search:** `Board::simpleRepetitionBoundGt` returns true, not Go's safe false. Neither game's positions
  recur, so the position's hash alone identifies a node. Transposed turns (A then B, B then A) share that node. With
  false, the moves would go into every graph hash. A game whose positions can recur needs KataGo's repetition handling
  ("Assumptions that stay in the front and the search", below).
- **A final score is a point mass:** `ScoreValue::whiteScoreMeanSqOfScoreGridded` returns the square of the score.
  KataGo's Go version spreads a score over Go's half-point grid, which the games' exact scores do not have.

### Go's features, kept neutral

These stay declared, with neutral answers, so that their callers compile unchanged:

- **`Board`:** `ko_loc` is `NULL_LOC`. Go's stone logic (liberties, eyes, captures, ladders) gives neutral answers.
  `Board::HAS_GO_STONES` is false in every build. What cannot work without Go's stones asks it and is refused with the
  reason: GTP's handicap commands, `evalsgf` (the SGF reader knows Go's points and stones only), anti-mirror play
  (`antiMirror` and `genmoveAntiMirror`, below), the options that read positions from Go's diagrams or SGF records
  (below) and Go's own tests ("The checks").
- **Positions from a diagram or a record:** `Board::parseBoard` ignores the diagram and gives the starting board, and
  the SGF reader knows Go's points only. `Setup::checkReadsGoPositions` refuses a config that turns on one of these:
  - `autoAvoidRepeatDir` saves each position as a diagram without its moves, and reads each one back as the start. So it
    would drop most of its moves and hold the others against the search at the start.
  - `avoidSgfPatternUtility`, `avoidSgf2PatternUtility` and the rest of that family find no move in a record of our own.
    A record with Go's letters would end the engine.
  - `startPosesFromSgfDir` finds no position in a record of our own, and turns itself off.

  A value of 0 is off and passes: `avoidSgfPatternUtility` at 0 reads no record, and `startPosesProb` at 0 starts no
  game from one. `autoAvoidRepeatDir` has no such value: at an `autoAvoidRepeatUtility` of 0 it would still write and
  delete files.

  `hintPosesDir` stays: a line holds a position as a diagram and the moves after it. Write the moves from the standard
  start and an empty diagram, as Enclosure's `export_start_poses.py` does. A line whose diagram is another position is
  read wrongly, with no error.
- **`BoardHistory`:** `encorePhase` is 0, `superKoBanned` and `koRecapBlocked` are all false, `hasButton` is false,
  and there are no handicap stones. `passWouldEndPhase` and `passWouldEndGame` are false, and
  `endGameIfAllPassAlive` does nothing. The rules' `Rules` struct is plain data (ko, scoring and tax rules, komi),
  and the games read only its komi.
- **The search:** the pattern bonus table (`avoidRepeatedPatternUtility`, 0 by default) remains optional. Its options
  that read files are refused (above).
  Anti-mirror play (`searchmirror.cpp`) is off, in GTP too, and a config or a client that sets it to true gets an
  error. It takes a move for a point of the board, and a game's move `Loc` is an action, whose mirror is no place in
  the policy. A pass is its own mirror, so players who pass in turn looked like mirroring ones.
  `getEndingWhiteScoreBonus` returns 0. This disables Go's bonus for filling neutral
  points, which read ownership at the move's point. `shouldSuppressPass` is false, for the same reason: Go's rule
  (`fillDameBeforePass`, under territory scoring) holds a pass back while neutral points are open. No game's search
  has a pass beside other moves.
- **The prune of useless root moves** (`rootPruneUselessMoves`) prunes no move of a game. When the opponent's last
  four moves are passes, Go's prune removes each root move on a point of its pass-alive area (`rootSafeArea`).
  `Search::isAllowedRootMove` skips that test for a move `Loc`, which is not a point. A test at the move's point
  (`action_point`) would remove real moves. A game's `rootSafeArea` is its area now (`GameRules::area`), not a safe
  area, and a later move can change it. For example, an Enclosure edge that cuts an enemy edge can open the enemy's
  region. A game that has useless moves needs a prune of its own. The three games' self-play configs keep the setting
  on, with no effect. `runenclosuretests` checks this after seven passes.
- **No result:** it is the draw of a game whose draws are a class of their own (`DRAWS_AS_NO_RESULT`, "The network
  encoding part"). No other game sets `isNoResult`. KataGo's branch for rules without a no-result outcome (neither a
  simple ko nor territory scoring) then sets that output to zero, so a win and a loss share the probability, as under
  Go's area rules. The games' GTP configs take that branch (`rules = tromp-taylor`). Their self-play configs
  (`koRules = SIMPLE`) and the arena's queries (Chinese rules, `core/networkbot.py` of the engine repository) have a
  simple ko, so there the evaluator keeps the output, which such a game's rows train to 0 (bpj5's: a mean of 3e-5).

### The network at a symmetry

- **A symmetry acts on the position, not on the input planes.** The evaluator (`NNEvaluator::evaluate`) chooses the
  symmetry when it fills the inputs. It uses the cache key (`nnSymmetryFromHash`), a random draw, or the server's
  symmetry. Each thread's random generator starts from the evaluator's seed. The inputs describe the image position
  (`sym_position`). The backend gets the identity, and CUDA refuses any other symmetry.

  The evaluator maps the returned policy back action by action (`SymActionMap`) and ownership point by point, before the
  softmax and cache. It never uses the backends' pixel symmetries. Thus Enclosure's edges get exact images even though
  they do not move as pixels.
- **Root symmetry pruning** (`markDuplicateMoveLocs`): a symmetry is valid when the image has the position's hash. Of
  each set of equal legal moves, the search uses the lowest action. `computeRootSymRepresentativeLocs` and the
  analysis output map moves with `getSymMoveLoc`, and map principal variations move by move on the image boards
  (`getSymMoveLocs`).
- **`LocalPatternHasher::getHashWithSym`** hashes the window of the image board around the image move.

### The policy head

- **Each policy output has `POLICY_CHANNELS` channels for each point.** Its convolution channel is `output *
  POLICY_CHANNELS + channel`. The policy entry of an action, `(y * MAX_BOARD_LEN + x) * POLICY_CHANNELS + channel`,
  reads the NHWC output in place. Pass stays one logit for each output.
  - PyTorch (`model_pytorch.py`): `conv2p` has `num_policy_outputs × POLICY_CHANNELS` channels. The head returns (N,
    outputs, `NUM_ACTIONS`), with pass last.
  - The export (`export_model_pytorch.py`) writes the chosen outputs (the regular and the optimistic, as upstream) as
    blocks of `POLICY_CHANNELS` channels.
  - C++ (`desc.cpp`): `p2Conv.outChannels` must be `policyOutChannels × POLICY_CHANNELS`. The Eigen and CUDA backends
    size their buffers for it and decode the blocks. The pass buffer holds one logit for each output.
- **A point can have more than 64 channels** (abscls-shfz.6: Tak's 6x6 has 255). The compact policy that the search
  keeps (`NNOutput`, `PolicyView` in `neuralnet/nninputs.h`) finds an action's slot through a mask of the point's legal
  channels: `PolicyRankMask` gives each point `(POLICY_CHANNELS + 63) / 64` words of 64 bits. A game with at most 64
  channels has one word, which `mark` and `slot` read without the words' arithmetic (`if constexpr`). The backends,
  the trainer's head and losses, and the export size everything by `POLICY_CHANNELS`, with no limit of their own. The
  one other limit is the CUDA backend's policy gather: a policy index has 15 bits of a gather entry, so a game has at
  most 32,768 actions.
  `tests/enclosure/testpolicymask.cpp` checks the mask at 1 to 255 channels and the build's own compact policy, and
  the trainer's `test_game_module.py` trains and exports a game of 255 channels.
- **Go's score parity** (the komi input times a parity vector in the score-belief head) stays a no-op: the vector is
  zero. A game whose last global input is komi would need KataGo's.

### The score scale

Scores stay in the game's points. Every constant that KataGo tuned to Go's points scales by the game's `SCORE_SCALE`
(s), its score spread against Go's. Training then weighs every score term as KataGo does on scores of Go's size. The
rule:

- a quantity in points: × s.
- squared points: × s².
- a loss weight: ÷ the growth of its loss. A Huber loss whose argument and delta both scale by s grows by s². A
  squared-error loss on squared points grows by s⁴.

| Constant | KataGo (s = 1) | Scales by | Why KataGo selected it |
|---|---|---|---|
| Output multipliers: score mean, stdev, lead, short-term scores | 20 | s | The paper, A.5: "an arbitrary reasonable scaling factor so that on typical data the neural net would only need to output values around unit scale" |
| Short-term score error multiplier | 150 (squared points) | s² | The same aim, for a squared error. It was 30, and [bd52a634](https://github.com/lightvector/KataGo/commit/bd52a634) made it 150 ("shift stscore error scaling", model version 13). No reason found for 150. |
| Score distribution range, score target cap | ±(361 + 60) points | s, on the game's largest board: ±(`MAX_BOARD_LEN²` + 60) × s | The paper, A.5: "an upper bound for the plausible final score difference", the board's area plus 60 for komi |
| Score distribution bins | 1 point wide | s: 2 × (`MAX_BOARD_LEN²` + 60) bins, s points wide | The same bound, in bins of one point |
| Q-value score storage in int16 | × 60 | ÷ s | "We need to pack this down to 16 bits" ([8990f6cd](https://github.com/lightvector/KataGo/commit/8990f6cd)). No reason found for 60. Our reading: ±421 × 60 = ±25,260 fits the clamp of ±32,000, at a precision of 1/60 point |
| Huber deltas: score mean, lead, stdev, q-value score, short-term score | 12, 8, 10, 12, 12 | s | A code comment: Huber is "meanlike locally and ... medianlike for very large possible losses". The paper, on its deltas of 10: a Huber loss "avoids some cases of divergence in training due to large errors just after initialization". The commits that set today's values: score mean [367ab1ae](https://github.com/lightvector/KataGo/commit/367ab1ae), lead [6e7d25c4](https://github.com/lightvector/KataGo/commit/6e7d25c4), stdev [ff89db08](https://github.com/lightvector/KataGo/commit/ff89db08), q-value score [c2aa06f7](https://github.com/lightvector/KataGo/commit/c2aa06f7), short-term score [15c23dc8](https://github.com/lightvector/KataGo/commit/15c23dc8). No reason found for the values. |
| Huber delta: short-term score error | 100 (squared points) | s² | Set by [15c23dc8](https://github.com/lightvector/KataGo/commit/15c23dc8) with the change to squared points. No reason found for the value. Our reading: an error of 10 points, squared |
| Floor of the irreducible error: short-term score | 1e-4 (squared points) | s² | "Even if the training target is 0, add a tiny bit of irreducible error for regularizing the prediction, one hundredth of a point" ([bd52a634](https://github.com/lightvector/KataGo/commit/bd52a634)) |
| Loss weights: score mean, lead, stdev, short-term score, q-value score | 0.0015, 0.006, 0.001, 0.0004, 0.0008 | ÷ s² | The commits that set today's values: score mean and short-term score [15c23dc8](https://github.com/lightvector/KataGo/commit/15c23dc8), lead [76401259](https://github.com/lightvector/KataGo/commit/76401259), stdev [5c35da81](https://github.com/lightvector/KataGo/commit/5c35da81), q-value score [3099bf7f](https://github.com/lightvector/KataGo/commit/3099bf7f). No reason found for the values. The paper used 0.004 for the self-predictions. The division keeps each term's share of the total loss, whatever the first reason. The lead's and the q-value score's need more than s (below). |
| Loss weight: short-term score error | 0.00002 | ÷ s⁴ | Set by [e9329767](https://github.com/lightvector/KataGo/commit/e9329767). No reason found for the value. A loss of the fourth degree |
| Score distribution pdf and cdf losses | 0.02 each | none | Over bins, not points (the paper: pdf and cdf 0.02). [76401259](https://github.com/lightvector/KataGo/commit/76401259) set them back to 0.02 from 0.015. No reason found for the value |
| GTP resignation (`command/gtp.cpp`, `shouldResign`): the bound on the score, the handicap test, the buffer below schedule | 361, 0.9, 5 points | s | The board's area as the largest score, and "Always require at least a 5 point buffer" before a handicap game resigns. Only GTP play uses them. |

**Where the values come from.** KataGo's author set the deltas and the weights by hand, in small steps. The commit
messages say what changed ("Adjust huber loss a bit", "Bump lead loss", "Reweight aux losses") and give no reason.
"No reason found" covers these sources: KataGo's whole Git history (`git log -G` on the names and on the values),
its documents and configs, the paper's five versions, the release notes, the GitHub issues and discussions, and the
comments on its commits. The author's Discord server and the lifein19x19 forum were not read. The engine repository's
`games/enclosure/docs/decisions/inputs-and-targets.md`, "Where KataGo's score constants come from", lists each step of
each value.

**What carries over (our reasoning).** The rule needs no reason for a value: Huber(s·x, s·δ) = s² · Huber(x, δ). So
the score losses keep KataGo's sizes if two conditions hold: the game's score errors are Go's times s, and the same
share of rows has each target. The first is an assumption, since s comes from a game's typical margins, not from its
errors. The identity does not show that KataGo's balance is good, for Go or for another game. Two values need care:

- **The lead's weight belongs to a share of rows.** Only a row with a lead target has a lead loss. KataGo's 8-GPU
  configs have had an `estimateLeadProb` of 0.45 to 0.55 since 2019-12-21, before the weight became 0.006, and kata1
  has 0.40. The 0.05 of `selfplay1.cfg` came with the message "Avoid users spending too much compute training lead"
  ([f9870e9b](https://github.com/lightvector/KataGo/commit/f9870e9b)). At 0.05, the lead's loss has 8 to 11 times less
  weight in the total. Enclosure's lead still learned at 0.05.
- **The q-value score's 0.0008 belongs to a faulty loss.** The loss multiplies by √visits twice, in this fork too
  (`loss_qvalues_samplewise`). Upstream corrected it in [b12e6aea](https://github.com/lightvector/KataGo/commit/b12e6aea)
  and changed the weight to 0.01 (release 1.19.0). Take both changes together, before a network predicts q-values.

The paper's base weights, for reference: value 1.5, policy 1.0, opponent policy 0.15, ownership 1.5/b², score pdf and
cdf 0.02 each, L2 3e-5. The search's score utility unit is a separate constant (`SCORE_UNIT`), since one scale for both
would change Enclosure's search (design 07 of the engine repository, "Why"). Enclosure's s is 12
([ENCLOSURE.md](ENCLOSURE.md#score-scale-step-6), "Score scale"). Connect-4's s is 1, so its point multipliers and loss
weights keep KataGo's values. Its score target cap uses its largest board: `7² + 60 = 109` points. Blueprints' s is 20:
the median margin of people's games, 409 points, over KataGo's score multiplier of 20
(`game/blueprints/gameencoding.h`).

### The game's length

KataGo sets its time constants from the board's area. In Go, the area sets both the game's length and the reach of
its tactics. A game can have Go's board and a shorter game, so the fork divides the constants by what they measure
(`board.h`):

- **The look-ahead horizons count decisions:** KataGo's 19 × 19 formulas, unchanged, counted in moves of the search
  tree. These are the short-term value and score targets, the short-term error targets, and value-surprise weighting.
  They read the game's look-ahead area (`Board::lookaheadArea`, the optional member `LOOKAHEAD_AREA`): the board's
  area, unless the game's board is larger than the reach of its decisions.
- **The game-phase constants are fractions of a game.** `Board::TIME_SCALE` is `GAME_LENGTH / GO_GAME_LENGTH`.
  `Board::GAME_LENGTH_AREA` is `19 * 19 * TIME_SCALE`. It replaces the board's area (A) in these constants:
  - earliest self-play resignation: `1 + int(A / 5)`.
  - early-fork move: `earlyForkGameExpectedMoveProp * A`.
  - opening policy moves: `policyInitAreaProp * A`.
  - GTP time allocation: `TimeControls::getTime` uses A for game-length estimates and counts moves played in place of
    stones.
  - GTP resignation: `shouldResign` uses A for the minimum game length and handicap catch-up.
  - the move temperature's half-life (`Search::interpolateEarly`, `chosenMoveTemperatureHalflife` and the root's
    policy temperature): KataGo's half-life × √A / 19.

  The trainer's variance-time constants scale by `TIME_SCALE` too (`model_pytorch.py`).
- **The front counts actions.** The constants above count the history's actions (KataGo's moves), one search each,
  and the variance-time target counts rows. So `GAME_LENGTH` counts actions. In Enclosure and Connect-4 an action is
  a move of the game. In Blueprints an edit is two actions, a pick and its drop, so its `GAME_LENGTH` is the mean
  count of actions of its self-play games, 132 (120 moves of the site and the edits). The count of a game changes with
  its edits: 120 actions in the shortest game, 146 in the longest. Go's length changes at least as much: 292 to 366
  moves from the 10th to the 90th percentile (below). Two places count the game's moves instead
  (`moves_played`): GTP's time allocation, which Blueprints' play does not use, and the turn number of a history that
  starts from a position (the engine protocol, GTP), which then leaves out the edits before that position.
- **`GO_GAME_LENGTH` = 328** is the measured mean length of KataGo's own 19 × 19 self-play games, without handicap or
  setup stones. The source is the kata1 training games on katagoarchive.org. A sample of 732 games: mean 328.7, median
  329, 10th to 90th percentile 294 to 363. A later sample of 51,094 games: mean 328.1, median 327, 292 to 366. KataGo
  plays its games to the end and does not resign, so its games are longer than human games. The specific numbers are
  Go's, and a game can need other values later.

### The komi of each size of board

KataGo draws the komi of every size of board from the same keys. The fork lets a config give a size of square board its
own (`play.cpp`'s `KomiDraws`, read by `GameInitializer::initKomiDraws`). Each key has the size after its name, such as
`komiStdev6` on a 6 × 6 board:

| A size's key | The general key | What it is |
|---|---|---|
| `komiMeans6` | `komiMean` | One or several means, such as `0,2`. Each game draws one of them. |
| `komiMeanRelProbs6` | none | The means' shares, such as `1,1`. They need not sum to 1. A single mean needs none. |
| `komiAuto6` | `komiAuto` | `true`: the network's fair komi, in place of a mean |
| `komiStdev6` | `komiStdev` | The spread around the mean or the fair komi |
| `komiBigStdevProb6`, `komiBigStdev6` | `komiBigStdevProb`, `komiBigStdev` | The share and the spread of the big draws |
| `komiBiggerStdevProb6`, `komiBiggerStdev6` | `komiBiggerStdevProb`, `komiBiggerStdev` | The same for the bigger draws, which override the big ones |
| `komiAllowIntegerProb6` | `komiAllowIntegerProb` | The share of the games that can have a whole komi |
| `forkCompensateKomiProb6` | `forkCompensateKomiProb` | The share of the forks whose komi is evened |

**A size without a key takes the general key,** key by key. A size's own means are in place of the general `komiMean` or
`komiAuto`, and its own `komiAuto6 = true` is in place of the general `komiMean`. A config without a size's key reads as
KataGo's, and its games are the same draw for draw: a single mean takes no random number, and several take one. Every
size's komi is on the half-point grid, and a mean off the grid is rounded up or down in the shares that keep it.
`KOMI_AREA` scales a size's spreads as it does the general ones. `-override-config` splits its text at commas. So it can
set one mean of a size, and it stops at a list of several. Put a list in the config's file.

**The places that draw a komi:**

| Place | What it reads |
|---|---|
| A new game (`createGame`) | Its board's draws: a mean or the fair komi, the spreads, the whole komis |
| A start from a position (`hintPosesDir`, Go's `startPosesFromSgfDir`, and RGSC's starts that keep their moves) | The draws of the position's board. `sgfCompensateKomiProb` has no key of a size. Without it, the share of these starts whose komi is evened is the size's `forkCompensateKomiProb`, as KataGo's default. |
| A start with its context frozen (RGSC's restart from a state, people's starts) | Its own size and komi |
| A fork | The komi of its game in place of a mean. The spreads, the whole komis and the compensation's share are its board's. |
| An asymmetric game's compensation | `minAsymmetricCompensateKomiProb` for every size: it is a setting of the playouts (`PlaySettings`). The komi around the even one has the size's spreads and whole komis. |
| The fair komi and every compensation (`Play::runGame`) | The search for the even komi reads no key. The komi around it has the size's spreads and whole komis. |
| The policy's opening moves (`initGamesWithPolicy`) | Another draw around the game's own mean, with the same spread, as KataGo's |
| `fancyKomiVarying` | Its two spreads read the board's area, for every size. The size's spread and whole komis come on top. |
| Handicap games (`handicapProb`, `handicapCompensateKomiProb`, `handicapKomiInterpZeroProb`) | Keys for every size, around the size's draws |
| The gatekeeper and the matches | The same class, so the same keys |

**A board that is not square** (`allowRectangleProb`, `bSizesXY`) has the general keys, and so has a position of a size
that `bSizes` does not have.

**A config with a mistake stops at the load,** with the key's name, for:

- a size's key for a size that `bSizes` and `bSizesXY` do not have
- a key with `komi` in its name, in any case, and a digit, that is none of the keys above: `komiMean6`, `komi6Means`,
  `KomiMeans6`, `sgfCompensateKomiProb6`. The keys for every size have no digit
- `komiMeans` or `komiMeanRelProbs` without a size
- shares that are missing for several means, of another count than the means, negative, of sum 0, or without means
- a size with both its means and `komiAuto6 = true`
- a value outside the general key's range
- a board of `bSizes` or `bSizesXY`, or a start position, without a mean or the fair komi, where the config has no
  general one

### Reproducible analysis and search in slices

For an engine protocol (design 04 of the engine repository), two additions that change nothing by default:

- **`nnSymmetryFromHash`** (a setting, off by default): each network evaluation's symmetry comes from its cache key,
  not from a random draw (`NNEvaluator::setSymmetryFromHash`, `nneval.cpp`). Different positions still get different
  symmetries, so a search keeps the mean over orientations. The same position always gets the same one, so a result
  does not depend on earlier requests. Self-play keeps its random draws.
- **`Search::endManualSearch`** ends a search that KataGo's manual interface runs (`beginSearch`,
  `runSinglePlayout`), as `runWholeSearch` ends its own. An engine module runs a search in slices with it.

### The search of the root's views

For a game whose network sees a part of a larger board (the views of "Optional members"), the analysis engine, GTP's
genmove and Blueprints' engine protocol add `rootViews` (`program/rootviews.cpp`, the fields and the commands in
`docs/Analysis_Engine.md` and `docs/GTP_Extensions.md`, the protocol's in the engine repository's
`games/blueprints/README.md`). It is off when a config leaves it out, and Blueprints' config turns it on. It searches
the root in each view of a cover (a pass), then the child positions of the best candidates (a check). When no pass
finds a candidate (a pass of 1 visit searches its root only), the move is the first pass's policy move. In GTP, each
search takes its share of the clock's time for the move, and a move that the position's own view cannot name is
`MOVE/VIEW`.
`Search::fixedScoreCenter` gives these searches one centre of the score utility in place of each root's centre
(`computeRootValues`). Outside them it is `NAN`, and each search takes its root's centre, as in KataGo.
A check continues the root mover's search below its candidate's move. With AZdb's diversity term (members 1 to 4), the
search of the check's child counts the root mover's term, though the next player moves there, and gives its root the
reward of the candidate's move (`Search::diversityMoverIntoRoot`, which `RootViews::Searches::done` sets before each
check). The node of that move in a pass has the same reward, from the same position and mover, so the check's value
and the passes' values of the move are on one term. Outside the checks the setting is `C_EMPTY`: the term is
`plaThatSearchIsFor`'s, and the root has no reward.

**In self-play** (`PlaySettings::rootViews` and `play.cpp`, with the engine repository's `games/blueprints/README.md`,
"In self-play"), off unless a config sets `rootViews`, each searched position (the game's and a side position's)
computes its cover. A cover of the rules' view alone gives the usual search, and a cover of one other view gives the
search in that view. With more views, a full search gives each view a pass with the whole of the action's limits, and
the move is the move of the pass whose most visited move has the best value of its child for the player to move, chosen
in that pass as self-play chooses. The passes take the first pass's score centre. With `rootViewsCheapPasses` (off
unless a config sets it), a full search of the game gives each pass the action's limits with at most the visits and
playouts of a cheap search of the action (`cheapSearchVisits`, scaled as a cheap search's in a game of asymmetric
playouts). The best pass gives the view only: the bot searches the root in that view again from a new tree, with the
whole of the action's limits, at the passes' score centre, and the turn takes that search (its move, its policy target
and its row). When a pass would search as much as the action (a search stops at its visits or its playouts, the first it
reaches), the passes take the whole of the action's limits. The setting needs `rootViews`. The cheap searches, a cover
of one view and the side positions do not change, and AZdb's members 1 to 4 take the same rule in their full searches. A
cheap search splits its limits as the analysis engine does (`rootViewsPassShare`, `rootViewsCandidates` and
`rootViewsFinalists`), for AZdb's members 1 to 4 too. A cheap search's move is the analysis engine's choice, with no
temperature. RGSC's tree candidate at a root in a set view (`Rgsc::TreeTracker`) is that state in the rules' view, as
the state's text leaves the view out and the hash keys it. The game names each move in the view of the search that gave
it (`FinishedGameData::moveViews`), so the turn's policy target and its row are in that view, and the records write such
a move as `MOVE/VIEW`. The bots' history starts again after a move in a view (`RootViews::restartHistory`), as GTP's
does, since a search replays its history from its start. Each replay of a finished game plays each move in its view
(`FinishedGameData::playMove`): the rows' writer, the records, RGSC's played positions, AZdb's statistics and the lead's
estimate. A fork's replay stops before the game's first move in a view. The rows' writer moves the second policy target,
the next search's policy, into the view that the row gives the next position (`view_in_frame`, each move by
`view_action`). A move that this view does not hold drops out. A row whose next policy keeps no move, or keeps only
moves of target 0 (KataGo's policy target pruning and the rounding to whole targets can give a child 0), has no second
policy target. The log counts both kinds of rows. The setting does not combine with `useReanalyze`. When a network's
games searched a view other than the rules', self-play's log gives at the network's cleanup the searches of the games'
loops whose cover has more than one view, full and cheap, and the moves in another view than the rules' ("Final searches
with more than one view").

`RootViews::Searches` holds the passes and the checks one at a time, for a caller that runs each search. `next()`
gives each search's root and its share of the limits. `done()` takes the search at its end, finds the next search and
sets the search's `diversityMoverIntoRoot` for it. `result()` gives the response at any time, also with a search that
has not ended. At its end, also after a stop, each caller sets the search's settings back with
`RootViews::resetSearchSettings`. `RootViews::search` runs them on an `AsyncBot` (the analysis engine and GTP).
Blueprints' engine protocol (`command/blueprintsprotocol.cpp`) runs them in its slices, with the manual interface of
`Search`, so a reply during the search gives the candidates so far.

## The rules part

`struct GameRules`. The Python binding needs this part, and the encoding part's symmetries when the game has that
part. It needs KataGo's `core/hash.h` (`Hash128`). Enclosure's `hash` also needs `core/rand.h`, and its protocol's
parser `core/global.h`: a program that calls them links `core/rand.cpp`, `core/hash.cpp` and their dependencies,
`core/global.cpp` among them.

| Member | Meaning | Enclosure |
|---|---|---|
| `NAME` | The game's name, as in `-DGAME` and the folder. | `"enclosure"` |
| `Position` | A copyable value: the whole state that the rules read. | `enclosure::Position` (`engine.h`) |
| `MAX_BOARD_LEN` | The longest side of the game's boards, and the network's board (`NNPos::MAX_BOARD_LEN`). The front takes the build's largest board (`COMPILE_MAX_BOARD_LEN`) from it, unless the build asks for a larger one (`USE_BIGGER_BOARDS_EXPENSIVE`). | 19 |
| `NUM_ACTIONS` | The number of actions, pass included. | `PASS + 1` = 17,329 |
| `PASS_ACTION` | Pass: `NUM_ACTIONS - 1`. | `PASS` = 17,328 |
| `new_game(xSize, ySize, p)` | Sets the start position on a board of that size. False when the game is not played on it. | 19 × 19 only |
| `x_size(p)`, `y_size(p)` | The board's size. | 19 |
| `next_player(p)` | The player to move, from the position. A turn can have several moves. Self-play's `cheapSearchPerTurn` reads one player's actions in a row as one turn, so no player may have two turns in a row (`testcheapsearch` checks it for the build's game). | `p.player` |
| `turn_moves_left(p)` | The moves left in the mover's turn, this one included. 1 in a game that alternates. | `p.moves_left` (1-2-2) |
| `moves_played(p)` | The moves since the start: the game's progress. | `p.move_count` |
| `terminal(p)` | Whether the game is over. | after 120 edges |
| `legal_actions(p, out)` | The legal actions, ascending. None when terminal. | `Position::legal_actions` (pass only when no edge is legal) |
| `is_legal(p, action)` | One action's legality, false out of range. | `Position::is_legal` |
| `play(p, action)` | Plays a legal action, unchecked. | `Position::play` (pass forfeits the rest of the turn) |
| `result(p)` | At the end, the first player's return: 1, 0 or -1. | `Position::result` |
| `score(p, player)` | The player's points in the game's units, final at the end. KataGo's margin is `score(p, 1) - score(p, 0)`, with the rules' komi added. | `p.scores[player]` |
| `hash(p)` | A hash of the whole position, the player to move included, so that equal hashes mean equal positions. The front also mixes in KataGo's hash of the player to move. | Board's Zobrist hash, from the same seed ([Enclosure's design](ENCLOSURE.md#board-and-rules-step-2)) |
| `pieces(p, owner)` | `owner[y * x_size + x]`: the player whose piece is on the point, or -1. KataGo's `colors`. | each player's nodes |
| `area(p, owner)` | `owner[y * x_size + x]`: the player who owns the point now, or -1. KataGo's area: the final ownership at the end. | the points that only one player's regions enclose |
| `action_text(action)` | The action in the game's notation (design 04 of the engine repository), for a legal action or pass. | `notation::move_name` (an edge that leaves the board has no name) |
| `parse_action(p, text, why)` | The legal action of `p` that the text names, or -1 and the reason. | `notation::parse_move` |
| `position_text(p)` | The one-line position. | `notation::position_string`: the five fields of design 04 |
| `parse_position(text, p, why)` | Sets `p` from a one-line position, or returns false and the reason. | `notation::parse_position` (the history planes come back empty) |

### Optional members

A game may leave out an optional member. For each one, `gameinterface.h` has a detector (as the checks have) and a
helper, which calls the game's member when the game has it, and gives the default when it does not. The front calls
the helper. The rules part's check requires only that the members of a pair come together.

| Members | Meaning | Default (helper) | Enclosure |
|---|---|---|---|
| `protocol_text(action)`, `parse_protocol_text(text, action)` | An action other than pass as the engine protocol (GTP, the analysis engine) writes and reads it. The parser reads trimmed text in any case, does not check legality, and returns false for text that names no action. The front reads and writes pass (`pass`). | `action_text`, and the action whose `action_text` is the text, ignoring case (`protocolText`, `parseProtocolText`). The parser tries each action, so it suits games with few actions. | The form of the move server and the sites: column letters A to S (I included, unlike the notation), such as `D10-D13` |
| `NUM_LOCAL_KEYS`, `LOCAL_WINDOW`, `local_hash(p, cx, cy, xRadius, yRadius, flipPlayers, keys)` | The position near the point (cx, cy), in the window of xRadius and yRadius: the search's local pattern hash (the subtree value bias, the pattern bonus). The front draws `NUM_LOCAL_KEYS` random keys for it, after KataGo's keys. `flipPlayers` swaps the players. `LOCAL_WINDOW` is the side of the subtree value bias's window (odd), large enough for a move's reach. | Each point of the window on the board hashed with its piece (`pieces`), as KataGo hashes stones: KataGo's keys `zobristLocalPattern` by its colors (empty, the first player, the second), without its atari flag. KataGo's window of 5 (`localHash`, `localWindow`). | The edges of either player with an end in the window, and whether each is invincible: the hash of before the interface, byte for byte (3 × 17,328 keys, in the order that the hasher drew them). The window of 7, which covers a whole edge from its source. Tak gives each square's state in the window of 5, at its place in the window: empty, or its top piece by owner and kind with whether the stack holds more than one piece (13 states, 1,053 keys up to the pattern bonus's window of 9). |
| `QUERY_POSITION_FIELD`, `parse_query_position(value, p, why)` | A position field of the game's own in an analysis query, beside the generic field `position` (the one-line position): its key, and the reader of its value. The reader is a template on the JSON type, so that the rules part does not need the JSON library. It may throw the JSON library's exceptions, which the analysis engine catches. | None: the analysis engine takes `position` only (`queryPositionField`, `parseQueryPosition`) | `enclosurePosition` (`queryposition.h`): the fields of `Position` as JSON, with the last turns' edges for the history planes, which the one-line position leaves out. The move server sends it. |
| `STANDARD_X_SIZE`, `STANDARD_Y_SIZE` | The game's standard board, on which `new_game` succeeds: the front's default board (`Board()`, `Board::DEFAULT_X_SIZE` and `DEFAULT_Y_SIZE`, GTP's board when its config names none) and the Python binding's `Position()`. | The largest board, `MAX_BOARD_LEN` × `MAX_BOARD_LEN` (`standardXSize`, `standardYSize`) | None: the default gives 19 × 19. Connect-4 gives 7 × 6. |
| `TURN_MOVES` | The moves of a full turn, after which the clock's increment comes. The time controls give each move its share of the increment (`increment / TURN_MOVES`), and a move with more of its turn to come takes at most the time left divided by the moves left (`turn_moves_left`). | 1, a game that alternates (`turnMoves`) | 2: the site's increment comes once a turn of two edges (games/enclosure/docs/design/18-play-through-gtp.md) |
| `replay_tolerates(p, action)` | Whether a replayed game (GTP, the analysis engine, SGF files, start positions: `BoardHistory::isLegalTolerant`) also plays this action of `p` where it is not legal: what a site plays beside the legal actions. `play` must accept it. Any `int` (false out of range). The search still plays the legal actions only. | None: a replay plays the legal actions only (`replayTolerates`) | A pass at any time: the site's pass on a clock's timeout, which forfeits the rest of the turn |
| `continues_move(p)` | Whether the next action continues the move of the action before it, by the same player: one move of the game played as two actions. Self-play's `cheapSearchPerMove` reads it (`play.cpp`): such an action takes the search limits of the action before it, full or cheap, in place of its own draw. The time controls also read it (such an action gets no share of the increment), and so do RGSC's regret by kind and AZdb's rewards. Self-play's `cheapSearchPerTurn` does not: it binds each action in the turn of the action before it (the same player moves again), with no game code. | False: each action is a move (`continuesMove`) | None: each edge is a move. Blueprints gives it: a drop, after its pick, continues the edit. Enclosure keeps none, because each edge is a move and the time controls and RGSC read it: its second edge would lose its share of the increment. Its second edge takes its first edge's search through `cheapSearchPerTurn`. |
| `SETTINGS`, `set_setting(name, value, why)` | The game's own settings: each one's key in a config (a `std::array` of `const char*`), and the setter, which reads a value's text and returns false with the reason for a name or a value that the game does not have. Every command reads them from its config before its first game (`Setup::initializeSession`). A setting holds for the whole process, and the rules can read it, so a game replays only under the settings that played it. A config without a setting's key keeps the game's default. The Python binding gives `SETTINGS` and `set_setting(name, value)`. | None (`settingNames`, `setSetting`) | None. Blueprints gives `viewOrientation`, the rule of its views' orientations (the engine repository's `games/blueprints/README.md`). |
| `view_text(p)`, `set_view(p, text, why)`, `view_cover(p, views)`, `view_in_frame(p, frame)`, `view_action(p, action, other)` | The views of a game whose network sees a part of a larger board, each a text of the game's own (`""` for the view that the rules give the position). `view_text` gives the view that a caller set on `p`, or `""`. `set_view` sets `p`'s view until `p`'s next action, which ends it: the legal actions, what each action means, the inputs, the symmetries' images and the hash are then that view's, and every later position has the rules' view. `""` gives the rules' view back, and a text that names no view returns false with the reason. `view_cover` gives views that hold every legal move of `p` between them, each move an action of `p` with one of them set: `{""}` when the rules' view holds them all. The analysis engine's, GTP's and self-play's `rootViews` search each view of the cover (`docs/Analysis_Engine.md`, `docs/GTP_Extensions.md`, `PlaySettings::rootViews`). `view_in_frame` gives `p`'s rules' view as the frame of `frame`'s view sees it, `frame` another position: self-play's rows write their second policy target in it, `frame` the row's position and `p` the position after its move (`""` when it is `p`'s own view). `view_action` gives the action of `other`, `p` in another view, that plays what `p`'s legal action plays (the same child position), or -1 when `other`'s view does not name it. The Python binding gives `Position.view()`, `set_view(text)`, `view_cover()`, `view_in_frame(frame)` and `view_action(action, other)`. | One view, `""` (`viewText`, `setView`, `viewCover`, `viewInFrame`), and `viewAction` gives the action itself | None. Blueprints' views are `q,r,o`: the middle's site coordinates and the orientation (the engine repository's `games/blueprints/README.md`). |
| `game_end(p, komi)` | The end of the game at the terminal position `p` under the rules' komi (a `GameInterface::GameEnd`): the first player's return, the kind of ending (a number of the game's own from 0), and whether the score with komi decided it. For a game whose winner is not always the sign of the margin. `BoardHistory::endAndScoreGameNow` reads it and keeps it in `rulesEnd`, so the search's terminal nodes, the rows, the records and the matches have the rules' winner. The final score stays the margin with komi. A win that the score did not decide is not scored (`isScored`), and its SGF record and GTP's `final_score` give the winner without a score (`B+`). The front calls it for a terminal position only: a game that stops earlier (self-play's move cap) keeps KataGo's rule, without a kind. The Python binding gives `Position.game_end(komi)`, `None` before the end. | KataGo's rule: the sign of the margin with komi, no kind (-1), scored (`gameEnd`, `hasGameEnd`) | None. Tak gives it: a road wins whatever the flat count, and the 50-ply rule draws at any count. |
| `end_kind_name(kind)` | The name of a kind of ending of `game_end` (0 and up), for the records. An SGF record of a game that the rules ended writes it after the result, as `EN[name]`, so that a reader can tell apart the endings that one result covers. The name holds no `]` or `\`. `nullptr` or `""` gives no property. | No name: the records stay KataGo's (`endKindName`) | None. Tak gives `road win`, `flat win`, `flat tie` and `50-ply draw`: a flat tie and a 50-ply draw are both `RE[0]`. |
| `state_text(p)`, `parse_state(text, p, why)` | The whole state that the network reads, as one line: the one-line position and what it leaves out that the inputs read (`input_hash`: the earlier turns of the history planes). Equal states give equal texts. `parse_state` gives the state back, with the same `hash`, `input_hash`, legal actions and inputs, or returns false and the reason. A view that a caller set is not part of the text. RGSC's buffer (`program/rgsc.h`) keeps a game's states in it: its entries are then exact states, each with the context of its evaluation (the komi and the asymmetric playouts), and a restart starts from the state itself with that context. Self-play's starts from a file of people's positions (`program/humanstarts.h`) are such texts too. `testrgscstates` checks a game's round trip at every position of random games. | None: RGSC keeps the moves from the empty board, with their unordered key (`hasStateText`, `stateText`, `parseState`) | None: Enclosure's buffer keeps moves. Blueprints gives it: its one-line position with each blueprint's cells sorted, then the hexes that the last 4 actions filled and captured (the engine repository's `games/blueprints/README.md`, "RGSC"). Tak gives its TPS with the draw clock, then the squares that each of the last 5 moves changed. |
| `draw_start(p, random)` | The game's own draws in the start position `p` of a new game. Self-play makes them for each game from the standard start (`GameInitializer`, `play.cpp`), and for each game from a file of people's positions (`program/humanstarts.h`) on its state, which is in the middle of a game: so a game's draws must suit every state that such a file can hold. `random()` gives a uniform `uint64_t` from self-play's random numbers, and the game calls it only for the draws that it makes: a game that draws nothing leaves self-play's other draws as they are. The position then holds the draws, its one-line position too, so a replay or an analysis from that text gives them back. Self-play's SGF records do not hold them. The commands that start a game in another way (GTP, the analysis engine) draw nothing. The Python binding gives `Position.draw_start(random)`. | None: no draw (`drawStart`) | None. Blueprints draws the view's orientation of a game under `viewOrientation = randomGame`. |

### A game's notation, and a site's own terms

A game's rules part supplies four forms of notation:

- `action_text` and `parse_action`: moves in the game's notation.
- `position_text` and `parse_position`: a one-line position.
- `protocol_text` and `parse_protocol_text`: one action in the engine protocol.
- `QUERY_POSITION_FIELD` and `parse_query_position`: an optional start-position field in an analysis query.

A port of a strategyjam.org game uses the site's move strings in its protocol (abscls-r93). The planned backend
(abscls-ezid) accepts the site's record, `{initial, moves}`, and returns a site move string. It maps that record to
KataGame's analysis query:

1. Put `initial` in the game's query field when the record needs a nonstandard start. The game's `parse_query_position`
   reads that state.
2. Give each action its colour from the game's turn order: `[["B", MOVE], ...]`. A turn with several actions
   (`TURN_MOVES` above 1) needs one protocol move for each action. The backend must split a site's combined turn string
   into actions before building the query. `parse_protocol_text` reads one action and cannot split a turn into several
   moves.
3. Map the site's pass string to `pass`, which the front reads and writes itself. Map an output pass back to the site's
   form.

A game with no site version (Connect-4) uses the notation of design 04 of the engine repository.

## The network encoding part

`struct GameEncoding`. The search, self-play and the trainer need it. The Python binding uses only its symmetries
(`SYMMETRIES`, `sym_position`, `SymActionMap`), when the game has this part, for the conformance suite. Input versions
8 and 9 (model versions 17 and 18) are the game's inputs: the front's on-board plane, then the game's planes, and the
game's global inputs (V9 adds KataGo's 2 playout inputs after them). Input version 10 (model version 19) adds the
game's extended inputs to V9's (`NUM_EXTENDED_SPATIAL_INPUTS`, below): its extended planes after its planes, and its
extended global inputs after V9's. So a new run can read more inputs, while the networks and the rows of V9 stay as
they are. Input version 11 (model version 20) is V10's with the game's history of turns (`NUM_TURN_GLOBAL_INPUTS`,
below): the history planes show the last turns in place of the last actions, and the game's turn inputs follow V10's
global inputs. Input version 12 (model version 21) is V11's with the game's planes of closed areas
(`NUM_AREA_SPATIAL_INPUTS`, below) after its planes. Input version 13 (model version 22) has V12's inputs with the
game's labels in their canonical order (`CanonicalActionMap`, below), and the policy in that order too. Input version
14 (model version 23) is V13's with AZdb's latent after its global inputs, for every game: 5 inputs, 1 at the member's
(`MiscNNInputParams::diversityMember`, 0 by default) and 0 elsewhere. The network's cache folds the member into its
key (`NNInputs::getHash`), as KataGo folds the playout doubling advantage: member 0 keeps the key of an evaluation
without a member ("AZdb's members", below). Input version 15 (model version 25) is V14's with the game's planes of
reach (`NUM_REACH_SPATIAL_INPUTS`, below) after its planes. Input version 16 (model version 26) is V15's with the
game's planes of far reach (`NUM_FAR_REACH_SPATIAL_INPUTS`, below) after its planes. Self-play writes its rows in V9
unless its config sets `inputsVersion` (10 to 16).

| Member | Meaning | Enclosure |
|---|---|---|
| `Rules` | The game's rules part. | `GameRules` |
| `NUM_SPATIAL_INPUTS` | The input planes that the game writes. The front puts KataGo's on-board plane first, so the network sees `1 + NUM_SPATIAL_INPUTS` planes. | 214: 4 × 48 edge planes, 22 feature planes (V8 has 215 with the on-board plane) |
| `NUM_GLOBAL_INPUTS` | The global inputs that the game writes. | 5 (V9 adds KataGo's 2 playout inputs after them) |
| `spatial_inputs(p, options, set)` | Calls `set(x, y, plane)` for each input that is 1, at the image under `options.symmetry`. A template on `set`, so that each writer of the front is inlined. | `fillRowV8`'s edge planes (both ends of each edge) and feature planes |
| `global_inputs(p, options, out)` | Writes the global inputs. | the observation's scalars, with komi as a starting score |
| `HISTORY_PLANE`, `NUM_HISTORY_PLANES` | The history planes: the game's planes that show what the position keeps of earlier turns. `spatial_inputs` sets none of them without `options.history`, and the trainer's history dropout clears them. A game without history has 0 planes. | the last 4 feature planes: 210 to 213 (the network's 211 to 214) |
| `input_hash(p)` | What the inputs read beyond `hash(p)`. The front mixes it into the network cache's key. | the history planes' edges (`BoardHistory`'s history hash) |
| `POLICY_CHANNELS` | Policy channels per point. | 48: one per offset |
| `action_point(a, x, y, channel)` | The point and the channel of an action other than pass. | the edge's source point and offset |
| `point_action(x, y, channel)` | The action at that point and channel: `(y * MAX_BOARD_LEN + x) * POLICY_CHANNELS + channel`, which is also its policy index. | `(y * 19 + x) * 48 + channel` |
| `SYMMETRIES` | The allowed symmetries: bit s for KataGo's symmetry s. The evaluator, the search and the images of positions use these only. | `0xFF`: all 8 |
| `sym_position(p, s)` | The image of the position. | every edge mapped (`sym_edge`), the history's too |
| `SymActionMap` | `SymActionMap(p, s)(a)`: the image of a legal action of `p` or pass, an action of `sym_position(p, s)`. Built once for each position and symmetry. | the edge's image, listed from its other end when that end comes first and is one of the mover's nodes |
| `TARGETS` | The optional training targets that the game writes. | all six (below) |
| `training_targets(positions, n, row, mover, values)` | The game's own targets of a training row: the slots of its own targets (`OWN_TARGETS`, by default all of `TARGETS` but `FRONT_TARGETS`), from the game's positions `positions(j)`, `0 <= j < n`, with the row at `positions(row)`, from the view of `mover`. It writes the values before the row's storage (`TargetValues`), then its global targets, and returns the slots that hold a target in this row. A template on `positions`. A game without own targets can leave it out. | C0, C1, C4 and C5-6 (below), from the positions after the row |
| `SCORE_SCALE` | The game's score spread against Go's. KataGo's constants in points scale by it ("The score scale"). | 12 (ENCLOSURE.md, "Score scale") |
| `SCORE_UNIT` | The search's score utility unit, in points, where KataGo uses the square root of the board's area. | 140.5845 = √(18 · 18 · 61) |
| `GAME_LENGTH` | A game's mean length in actions (the front's moves), for KataGo's game-phase constants ("The game's length"). | 120 |

The encoding part's optional members work as the rules part's ("Optional members"): `gameinterface.h` has a detector
and a helper for each. The front calls the helpers of the two areas through `Board`, the score utility's table calls
`scoreTableSide`, and the row writer calls `ownTargets`. The encoding part's check requires each area and the table's
side to be positive, the bracket's two members to come together, the lead's step to be 0 or on the half-point grid, and
`OWN_TARGETS` to hold the slots that the table gives. Enclosure and Connect-4 give none. So their areas, their score
table, their bracket with its rule, and their lead's step are those of KataGo's code (`testgameareas` and `testkomi`
pin them), and the front computes each slot of `FRONT_TARGETS` in their `TARGETS`.

| Member | Meaning | Default (helper) | Blueprints |
|---|---|---|---|
| `LOOKAHEAD_AREA` | The area A that KataGo's look-ahead horizons read where KataGo reads the board's area ("The game's length"). The short-term value targets C4-7, C8-11 and C12-15 have lambda = 1 - 1 / (1 + A × c), for c = 0.176, 0.056 and 0.016: a mean look-ahead of A × c moves. Value-surprise weighting uses c = 0.016. | The board's area, `x_size * y_size` (`lookaheadArea`, `Board::lookaheadArea`) | 361, Go's: its 67 × 67 view holds the window, and its moves do not reach that far. The look-ahead is about 64, 20 and 6 actions, against 790, 251 and 72 with the view's 4,489, in a game of about 132 actions. |
| `KOMI_AREA` | The area A that KataGo's komi sampler reads where KataGo reads the board's area (`PlayUtils::chooseExtraBlackAndKomi`): each configured standard deviation times √A / 19, and the number of handicap stones. The two spreads of `fancyKomiVarying` (`play.cpp`) still read the board's area. | The board's area (`komiArea`, `Board::komiArea`) | 361: the sampler draws a komi in the points that the config gives. The view's 4,489 multiplied each standard deviation by 67 / 19. |
| `SCORE_TABLE_SIDE` | The side S that KataGo's table of the expected score utility (`ScoreValue::initTables`) reads where KataGo reads the board's side. The table has S cells for each unit of the score utility (`SCORE_UNIT` times the utility's scale), and S² + 60 cells for the mean on each side of the centre and for the standard deviation: it reaches S + 60 / S units, and beyond that the lookup reads the table's edge. So S sets the table's resolution and its reach, not its values. Its memory and its start time grow as S⁴: 2.8 MB at 19, 331 MB at 67. | The network's board side, `MAX_BOARD_LEN` (`scoreTableSide`) | 19, Go's: its cells are `SCORE_SCALE` points apart (times the utility's scale), as KataGo's are 1 point apart on Go's board, and its reach of 22.2 units holds bpj5's searches 5.7 times over. The view's 67 made a table that took seconds at each start. |
| `KOMI_BRACKET_STEP`, `KOMI_BRACKET_LIMIT` | The bracket of KataGo's even-komi search (`PlayUtils::evenKomiOffset`, for `adjustKomiToEven` and `computeLead`), in points. Around its guess, the search tries the offsets step, 2 × step and so on up to the limit, until White's win-loss value changes sign, then bisects on the half-point grid. Whole or half points. When the value keeps its sign up to the limit, a game that gives its bracket has no even komi: the search stops after the bracket's offsets, the lead's search gives the position no lead target, and the compensation of an uneven game keeps the game's komi. | KataGo's 1 and 32: the offsets 1, 2, 4, 8, 16 and 32, and KataGo's rule, which bisects to the bracket's end and takes it as the even komi (`komiBracketStep`, `komiBracketLimit`, `komiBracketEndIsEven`) | 20 (`SCORE_SCALE`) and 3,000: the offsets 20, 40, 80 and so on to 2,560, then 3,000, the reach of self-play's widest komi. KataGo's 32 points are less than 2 of Go's points at this score scale. Beyond 3,000 points from the guess, no even komi. |
| `KOMI_LEAD_STEP` | The step of `computeLead`'s smoothing over a coarse score, in points. When the even komi is not a multiple of 2 × step, the lead reads the win-loss value at the 4 komis step apart around it, averages each pair 2 × step apart, and interpolates. KataGo's half point is for Go's area scoring, where the margins of a full board have one parity, so the result changes every 2 points of komi. 0, or whole or half points. 0: no smoothing, the lead is the search's even komi (KataGo's rule for territory scoring). | KataGo's half point times `SCORE_SCALE` (`komiLeadStep`): Enclosure's 6 points, Connect-4's half point | 0: Blueprints' margins are whole points of both parities (426 even and 311 odd in the site's 737 finished games), so each half point of komi can change the result. |
| `EVEN_KOMI_IN_RANGE` | Whether the even-komi search keeps its even komi in the komi range, ± `SCORE_TARGET_CAP` (`PlayUtils::evenKomiFromGuess`). The search reads a komi beyond the range at the range's end. With a value of exactly 0 there, its bisection can end beyond the end. True clips the even komi to the range. It also rejects a value of exactly 0 at the guess and both bracket ends. | False: KataGo's search (`evenKomiInRange`) | False: a tie at the end needs a margin of 90,980 points. |
| `LEAD_TARGET_CAP` | The largest lead target of a row (C21), in points (`leadTargetOfRow`). The lead is the game's komi minus the even komi, so two komis of the range can be twice the range apart. | The score targets' cap, `SCORE_TARGET_CAP` (`leadTargetCap`) | The default |
| `OWN_TARGETS` | The slots of `TARGETS` that the game computes itself (`training_targets`). It holds every slot of `TARGETS` that is not one of the `FRONT_TARGETS`, and it can hold those too: the front then leaves that slot to the game. The check requires both. | `TARGETS` without the `FRONT_TARGETS` (`ownTargets`) | All of its `TARGETS`, C2-3 too: the front's future positions read each later position's own view at the row's points, and Blueprints' view moves with the mover's window. |
| `NUM_EXTENDED_SPATIAL_INPUTS`, `NUM_EXTENDED_GLOBAL_INPUTS` | The game's extended inputs, which input version 10 adds to version 9's. With `options.extended`, `spatial_inputs` also sets the planes `NUM_SPATIAL_INPUTS` to `NUM_SPATIAL_INPUTS + NUM_EXTENDED_SPATIAL_INPUTS - 1`, and `global_inputs` writes its extended global inputs after its own. The front puts the extended planes after the game's planes, and the extended global inputs after KataGo's 2 playout inputs. A game gives both or neither. | 0 and 0: V10 is V9 (`extendedSpatialInputs`, `extendedGlobalInputs`) | 12 and 20: the opponent's threats in its own view, the legal hand actions, the minimap of the whole board, and the window boxes (the engine repository's `games/blueprints/README.md`, "The network"). |
| `NUM_TURN_GLOBAL_INPUTS` | The game's turn inputs, which input version 11 adds to version 10's, for a game whose history planes count actions, not turns. With `options.turnHistory`, the history planes show the game's last turns in place of its last actions, and `global_inputs` writes the turn inputs after its extended global inputs: what the planes do not show of those turns. The front puts them after V10's global inputs. Without `options.history` they are 0, as the history planes. | 0: V11 is V10 (`turnGlobalInputs`), as its history planes already count turns | 8: for each of the 4 turns of the history planes (the turn in progress, then the 3 whole turns before it) and each of its 2 moves, 1 when the move was an edit, a pick and its drop (the engine repository's `games/blueprints/README.md`, "The network"). |
| `NUM_AREA_SPATIAL_INPUTS` | The game's planes of closed areas, which input version 12 adds to version 11's: areas that the rules close to a player for the rest of the game. Whether a point is closed depends on cells beyond the convolutions' reach, so the game computes it, as KataGo gives Go's pass-alive areas as input planes. With `options.areas`, `spatial_inputs` also sets the planes after the extended ones, and the front puts them after V11's planes. They are points of the board: the symmetries move them as pixels. | 0: V12 is V11 (`areaSpatialInputs`) | 2: the hexes of the areas closed by the mover's walls and by the opponent's walls, which the other player can never fill (the engine repository's `games/blueprints/README.md`, "The network"). |
| `DRAWS_AS_NO_RESULT` | True for a game whose draws are a class of their own, KataGo's no result. A game that its rules end without a winner is then a no result (`BoardHistory::isNoResult`), its rows' value target is no result with probability 1, and the evaluator keeps the network's no-result output (`nneval.cpp`). The search values a draw at `noResultUtilityForWhite`: keep it and `noResultStdev` at 0, and a draw is half a win, as in KataGo's split. `drawEquivalentWinsForWhite` and `drawRandRadius` do not act on it. A draw's SGF record gives `0`, as in the other games, not KataGo's `Void`. A game that stops before its rules end it (the move cap) is never a no result. The rows of a no result hold no score, no ownership and no target of the game's own (KataGo's rule), unless the game has classes of endings (`ENDING_CLASSES`). | False: a draw is `drawEquivalentWinsForWhite` wins, and the evaluator removes the output unless the rules have a simple ko or territory scoring (`drawsAsNoResult`) | None |
| `ENDING_CLASSES`, `ending_class(end, mover)`, `ending_class_flip(c)` | The classes of the game's endings, for a game whose targets differ by ending ("The targets of one ending", below). `ending_class` gives the class, 0 to `ENDING_CLASSES - 1`, of the rules' end (the `GameEnd` of the rules part's `game_end`, which the game then gives, each end with its kind) in the view of the player `mover`, 0 or 1: the mover's win is another class than the opponent's. `ending_class_flip` gives the class of the same end in the other player's view, as the search's average of the ending head needs it. A game gives all three or none. | None: KataGo's C27, no target of its own in a no result, and no ending head (`endingClasses`, `endingClass`, `endingClassFlip`) | None. Tak gives 6: a road and a flat count, each won by the mover or by the opponent, a flat tie and the 50-ply rule. |
| `LEGAL_MOVES_IN_ROWS` | True for a game whose training rows hold the moves that the rules make legal in the row's position, a bit for each policy index ("The legal moves in the rows and the policy's masks", below). It is for a game whose policy has many more slots than a position has legal moves: KataGo's floor of the soft policy's target is on every slot of the board, and the sum over many illegal slots can outweigh the visited moves. | False: the rows have no such array (`legalMovesInRows`) | None. Tak gives it: 9,181 slots, 1,148 bytes a row. |
| `CanonicalActionMap` | A type, for a game whose position holds labels that no rule reads: input version 13 reads the labels in an order that depends only on what they label, so that two positions that differ only in their labels give the same inputs. With `options.canonical`, `spatial_inputs` and `global_inputs` write each label's inputs at its place in that order. `CanonicalActionMap(p)` gives the network's frame of p's actions: `operator()` maps each legal action and pass to its policy index in that order, and `listed(action)` says whether the search lists the action. An action that gives the same position as a listed action, up to the labels, is not listed, and it maps to that action's index: the two are one edge of the search, with one prior. The order must not depend on the symmetries, so the front maps an action through `SymActionMap`, then through this (`NNInputs`' `NetActionMap`), and the network's evaluation lists the listed actions only. The training rows of V13 write the policy targets at these indices, the next move's in the next position's frame. The trainer reads that target with the row's inputs, so wherever it weighs that target (the game's `mask_targets`), the next position's order of the next mover's labels must be the row's. The rules keep every action legal. | None: every action listed at its own index, and V13 is V12 (`CanonicalActions`) | Each hand in the order of its blueprints' cells: more cells first, then more stars, then more walls, then the lesser shape up to the hex grid's 12 symmetries, then the lowest number of the blueprint's equal blueprints, then the blueprint with the pick, then the lower number. Of equal blueprints, the lowest-numbered one's actions are listed (the engine repository's `games/blueprints/README.md`, "The network"). |
| `NUM_REACH_SPATIAL_INPUTS` | The game's planes of reach, which input version 15 adds to version 14's: how far each player's pieces are from a capture by the other player, a graded measure that depends on cells beyond the convolutions' reach. With `options.reach`, `spatial_inputs` also sets the planes after its planes of closed areas, and the front puts them after V14's planes. They are points of the board: the symmetries move them as pixels. | 0: V15 is V14 (`reachSpatialInputs`) | 9: on each star of the view, whether the other player needs more than 1, 2, 3 and 6 placements to capture it (`game/blueprints/starreach.h`), the mover's stars, then the opponent's, and the stars whose reach is not known (the engine repository's `games/blueprints/README.md`, "The network"). |
| `NUM_FAR_REACH_SPATIAL_INPUTS` | The game's planes of far reach, which input version 16 adds to version 15's: the same measure past the last level of the planes of reach. With `options.farReach` (and `options.reach`), `spatial_inputs` also sets the planes after its planes of reach, and the front puts them after V15's planes. They are points of the board: the symmetries move them as pixels. A game with them has planes of reach. | 0: V16 is V15 (`farReachSpatialInputs`) | 6: on each star of the view, whether the other player needs more than 9 and 12 placements to capture it, and whether no chain of its placements reaches it, however long, the mover's stars, then the opponent's (the engine repository's `games/blueprints/README.md`, "The network"). |
| `Diversity` | A type, for AZdb's reward ("AZdb's members", below): the statistics of a position, φ before its normalization. `NUM_STATISTICS` counts them, `statistics(p, player, out)` writes them from the player's side for the position after a move of that player, `MOVES` is each player's moves in a game (the reward's divisor), and `Normalizer`, built from each statistic's mean and standard deviation, gives the normalized statistics (`z(x, out)`), moves its running estimates by one finished side (`update(x, positions)`) and gives them (`mean(i)`, `sd(i)`) for self-play's league. | None: 0 statistics, 1 move, and every reward is 0 (`diversityStatistics`, `diversityMoves`, `diversityStatisticsOf`, `DiversityNormalizer`) | Its 57 statistics, standardized with a floor of 0.1 on the standard deviation, clipped to [-3, 3] and weighted by group (`game/blueprints/diversity.h`), and 60 moves. Tak's 24 statistics and 28 moves (`game/tak/diversity.h`). |

`InputOptions` holds what the front gives the input members:

| Field | Meaning |
|---|---|
| `symmetry` | An allowed symmetry. The inputs are those of the image. |
| `history` | False: leave out what the position keeps of earlier turns (KataGo's `maxHistory <= 0`). |
| `komi` | The rules' komi, for a game whose inputs encode it. |
| `extended` | True: the game's extended inputs too (input version 10). |
| `turnHistory` | True: the history of the game's last turns in place of its last actions, and the game's turn inputs (input version 11). |
| `areas` | True: the game's planes of closed areas too (input version 12). |
| `canonical` | True: the game's labels in their canonical order (`CanonicalActionMap`, input version 13). |
| `reach` | True: the game's planes of reach too (input version 15). |
| `farReach` | True, with `reach`: the game's planes of far reach too (input version 16). |

**AZdb's members** (Zahavy et al., arXiv 2308.09175, and the engine repository's
`games/blueprints/docs/research/diversity-players.md`): a team of 5 policies in one network, which reads the member as
V14's latent. The front holds what does not depend on the game (`program/azdb.h`): a game's copy of the members'
state (each member's estimate of ψ, the statistics' mean and standard deviation, and ℓ0), the reward of a move of
member i ≥ 1, (1 − (ℓᵢ / ℓ0)³) φ · (ψⁱ − ψʲ*) / `MOVES` with j* its nearest other member, and the targets of the
intrinsic value head. Member 0's reward is 0. The game gives only φ before its normalization, through the optional
member `Diversity` (above). A game without it gives every member the reward 0.

- **The intrinsic value head** (`ValueHeadDesc::intrinsicHead`, the model file's second value-head option) has RGSC's
  head shape with 2 outputs on the trunk: A, the intrinsic return of the player to move, and B, that of the other
  player, both as the member of the latent. They are returns, not values from White's side: `NNOutput::intrinsicA`
  and `intrinsicB` keep their sign for either player. The CUDA and Eigen backends compute the head. The other backends
  leave it out (`hasIntrinsic` false).
- **Self-play** plays the members with `diversityMembers = 5` (`command/selfplay.cpp`, `program/azdbleague.h`).
  The matchmaker is PSRO-NASH (the paper's Appendix B): each game draws its chooser i and the chooser's player
  uniformly, and its opponent from the other player's maximum-entropy Nash mixture over the members 0 to i of a
  table of results, kept as AlphaStar's league keeps its own (decayed counts, 0.99 a game of a pair). Two
  members play with two searches of the same network (each with its `SearchParams::diversityMember`), and
  only the chooser's rows train (`AZdb::trains`, `MatchPairer::BotSpec::trains`, `FinishedGameData::diversityTrains`):
  the other player's turns have the weight 0 before KataGo spreads the game's weight by surprise, and the row writer
  leaves out their rows and side positions. With `diversityMember0TrainsAlways`, member 0's rows train too in every
  game that it plays. A game from an exact start (below) trains both players' rows. The league holds the table, each
  member's
  estimate of ψ and the statistics' normalization: the game threads share it, each game takes a copy at its start
  (`diversityState`), and `diversityStateFile` keeps it across restarts. A game from a state of RGSC's buffer, either
  buffer, is member 0 against itself (`AZdb::restartMatch`). So is a game from the file of people's positions or of
  hint positions, or with `diversityHumanStartsDrawMembers` it takes the matchmaker's draw (`AZdb::startMatch`). The
  league takes nothing from any of these exact starts but its count (`AZdb::Match::exactStart`).
  Each of RGSC's states keeps the member and the side of the search that produced it (`Rgsc::Entry::member`,
  `side`), for the analysis. Without `diversityMembers`, member 0 plays alone, as before.
- **The rows of V14** keep each row's latent (the member of the row's player, `FinishedGameData::diversityMembers`)
  and 4 more global targets after the 80 (C80-83): A's target and its weight, then B's. The rows of earlier versions
  keep their 80. A move's reward is from the side of the player who made it, at the position after the action that
  ends the move. A turn is a run of actions of one player. A's target at a row of player P is the rewards of P's moves
  from the row up to the start of P's 5th turn after the row's turn (`AZdb::RETURN_TURNS`), then output A of the
  search's root evaluation there (`FinishedGameData::intrinsicAByTurn`), or 0 when the game ends before. B's is the
  rewards of the other player's moves in the same span, as P's member, then output B there. A trains on the rows of
  members 1 to 4, B only where both players are the same member, and neither where the root has no output or the
  record stops before the span's end. Without a state (`FinishedGameData::diversityState`), every weight is 0.
  Self-play gives each row the member of its player's search.
- **The search** of member i ≥ 1 (the settings `diversityMember` and `diversityLambda`, λ, 0.9 by default) adds
  w s_P D to each node's utility, with w = (1 − λ) / λ (`Search::diversityWeight`) and P the player that the search is
  for (`Search::diversityPla`: in a check of the root's views, the root's mover). D is member i's intrinsic return:
  the rewards of P's moves from the root to the node, then output A where P moves at the node and output B where the
  opponent moves, 0 at the game's end. The opponent minimizes the same utility. A move's reward is a node constant
  (`SearchNode::diversityReward`), from the rows' code (`AZdb::State::phiOfMove`) when the search creates the node. Each
  node adds it once to its average, as KataGo adds a pattern bonus, so a node that two paths share has one value. The
  root has no reward, except the root of a check of the root's views, which has its candidate's
  (`Search::diversityMoverIntoRoot`). The win-loss and score values stay KataGo's. Every evaluation of the search reads
  member i's latent. Member 0, or λ = 1, gives w = 0: the search is KataGo's, with no reward, no D and no read of the
  head. With w > 0 the search refuses to start in four cases: a model without the head, a backend that does not compute
  it (`NeuralNet::computesIntrinsicHead`), no copy of the game's state (`Search::setDiversityState`), and the eval
  cache. A member of 1 to 4 needs a model of V14. The search clears its tree when P changes, as for the pattern bonus,
  and when the state, the member or w changes. `testdiversitysearch` checks the term ("The checks").
- **The team** (the setting `diversityTeam`, `none` by default, or `value`) chooses the member of each search from the
  5 members (`Search::chooseDiversityTeamMember`). With `value`, before each search each member's network evaluates
  the root once, with the search's other inputs, and the member with the highest value for the player to move (win
  less loss of its own value head, the lowest member of equal values) becomes the search's `diversityMember`. The 5
  evaluations share one symmetry, a random allowed one when the evaluator randomizes, and skip the cache's lookup, so
  that the values compare. This is the value rule of the paper's sub-additive planning, on the network's value in
  place of each member's search. A change of the member clears the tree, so no tree mixes members. A ponder searches
  with the member of the last search, and its tree serves the next search only when the team chooses that member
  again. A check of the root's views keeps the member of the search before it. The root views are not built for the
  team: each view's pass chooses its own member, and their response gives no `teamMember`. The team needs what members
  1 to 4 need (the search refuses it otherwise), and a config gives no `diversityMember` beside it. The analysis
  engine's response gives `rootInfo`'s `teamMember`, the chosen member, and `teamWinrates`, each member's raw winrate
  of the root in the response's perspective, as `rawWinrate`. `testdiversitysearch` checks the choice, the symmetry,
  the response and the refusals.
- **The analysis engine** reads the run's state of the members once, at its start: the league's file that self-play
  writes, which the setting `diversityStateFile` names (`AZdb::readState`: ψ, μ, σ and ℓ0 as the file holds them,
  with the league's checks). The state then stays the same for the engine's life, and every search shares it
  (`AsyncBot::setDiversityState`). A search of member 0 does not read it, so a query of member 0 gets the same response
  with the file and without it. The engine checks its config at its start, and each query that overrides settings,
  as the search checks itself (`Search::checkDiversitySetup`): a member 1 to 4 with w > 0 and no file is refused
  with the search's message. A query cannot change `diversityStateFile`. A query of a member 1 to 4 with w > 0 can
  search the root's views (`rootViews`, a game with views): a check of a finalist keeps the member's term and has the
  reward of the member's move ("The search of the root's views"). GTP and Blueprints' engine protocol do not read the
  file, so their members 1 to 4 play with λ = 1 only. Their evaluations outside the search (GTP's `kata-raw-nn`,
  `kata-raw-human-nn` and `debug_moves`, the protocol's drop after a pick) read the latent of the search's member.

**The training targets** are the slots of KataGo's spatial targets (`valueTargetsNCHW`) and the two that the fork
added. `TARGETS` declares the slots that the game writes. The front computes C2-3 and C7 from `pieces`
(`FRONT_TARGETS`), unless the game computes them itself (`OWN_TARGETS`). The game gives each other slot its own
meaning and computes it (`training_targets`). The front writes 0 in each slot that the game does not write, and the
slots with a weight or a flag of their own (C1, C2-3, C4, C5-6, C7) then have weight 0. C0 has none: C27 weighs it, so
the trainer reads `TARGETS` to leave it out.

The front stores the game's values (`GameInterface::TargetValues`). C0, C4 and C5-6 hold a value in [-1, 1], times
120 and rounded at random so that the expected value is exact (KataGo's storage of its scoring target). C1, C2-3 and
C7 hold an integer as it is (KataGo's seki and future positions: -1, 0 or 1). The random rounding
goes slot by slot (C0 to C7, of which only C0, C4, C5 and C6 draw) and point by point. After the slots, the game can
write the global targets G76 to G79, which KataGo leaves unused. The slots that the member returns give the row's
flags and weights: C68 for C1, C69 for C5-6, and C33 and C34, the weights of the game's own C2-3 and of C4. C27 stays
KataGo's weight of C0, C1 and the score's targets: it is set when the row has the game's end. In a game with classes of
endings it is not (the next section).

| Flag | Slot | Enclosure's meaning (ENCLOSURE.md, "Spatial targets") |
|---|---|---|
| `TARGET_OWNERSHIP` | C0 | the future occupancy: the mean over the turn ends after the row of +1 inside the mover's regions, -1 inside the opponent's |
| `TARGET_SEKI` | C1 | the edges that get cut |
| `TARGET_FUTURE_PIECES` | C2-3 | the nodes 8 and 32 edges later (KataGo's future positions, from `pieces`) |
| `TARGET_SCORING` | C4 | the region occupancy 4 rounds later |
| `TARGET_INCOME` | C5-6 | the territory income of each player |
| `TARGET_NEXT_PIECES` | C7 | the next mover's nodes after the row's move, for the symmetries of policy channel 1 (not a loss) |

### The targets of one ending

In KataGo every finished game gives every target, and C27 weighs the targets that the end of the game gives. In a game
such as Tak, a target of one ending is false in another: a road wins whatever the flat count, so a road has no score.
Such a game gives `ENDING_CLASSES` and `ending_class`, with `game_end` in its rules part. Its rows then differ from
KataGo's in these columns (`TrainingWriteBuffers::addRow`):

| Column | KataGo's rule | With classes of endings |
|---|---|---|
| C27, C20 and the score's distribution | On each row with the game's end, none for a no result | On the rows of a game that its rules ended by the score (`GameEnd::scored`, a tie too) |
| The game's own slots, C33, C34, C68 and C69 | The slots that `training_targets` returns, on each row with the game's end, none for a no result | The same, in a drawn game too. `training_targets` gives each slot in the games that have it. C0 comes in the games of C27 alone (the writer checks it), as C27 weighs it. |
| C68 in a row without the game's targets | KataGo's flag of the pass-alive mode, which C27 cancels | 0 |
| G76, G77 | The game's own | The class of the game's ending for the row's mover, and its weight: the value's weight on the rows of a game that its rules ended, else 0 (the move cap, a side position, a reanalyzed row without the outcome). `training_targets` leaves both to the front. |

The trainer (`metrics_pytorch.py`) reads `ENDING_CLASSES` of the game's module. C27 weighs the score's targets and C0 in
every game. KataGo weighs these by C27 too, and a game with classes of endings weighs them apart from it:

- **C1 and C5-6:** by the value's weight (1 − C35), with their flags C68 and C69, which give the rows.
- **The optimistic policies, the short-term value's error and the variance of the game's time:** by G77, the value's
  weight on the rows whose game ended by its rules. KataGo's C27 leaves out the side positions here ("actually ended in
  full ownership and score, not a sidepos"), and so does G77. The optimistic policies' terms of the score's surprise
  count on the rows with a score alone (C27).

**The ending head** learns the class: a logit for each class, a linear layer on the value head's layer that its other
global outputs read, so it trains the trunk. The export leaves it out by default: a checkpoint with the head exports the
file of the same checkpoint without it, byte for byte. `export_model_pytorch.py -ending-head` writes it: the value
head's third option (C, the head's version) is then 1, and the head's matrix and bias come after the value head's other
layers. The model's version stays the same, and a file without the head loads as before. The C++ loader refuses a head
whose classes are not the build's `ENDING_CLASSES`. The Eigen backend computes the head, and `NNEvaluator` gives
`NNOutput::endingLogProbs`, the log of each class's chance in the view of the player to move (the softmax of the logits,
as the symmetries average them). The other backends leave it out (`NeuralNet::computesEndingHead` false, `hasEnding`
false), as does a model without it: then the evaluator does no work for it. The search's average
(`Search::getAverageTreeEnding`) weighs the tree's nodes as KataGo's ownership average does, in the log space, each
node's classes in the view of the average's player (`ending_class_flip`). Unlike KataGo's average, it counts a finished
game's node too: its class is the rules' ending, with a chance of 1. The analysis then gives `endingLog` for the root
and each move, in the view of the analysis' player. A class with no weight there has the log-chance minus infinity (a
JSON text writes null). `testendinghead` checks the format, the log-softmax and both averages. A new model gets it from
train.py's `-heads ending` (`modelconfigs.HEADS`, the config's `ending_head`). A game without classes of endings refuses
it. Its loss is the cross-entropy at the weight G77, times the coefficient `ending` (`LOSS_COEFFICIENTS`, 0.25 by
default, the weight of KataGo's auxiliary spatial targets). The trainer logs `endloss` (the cross-entropy, without the
coefficient) and `endacc1` (the rows whose ending is the head's top class), each row at its weight (C25 times G77), and
`endw`, the sum of those weights. All three are per row of all rows, so `endloss / endw` and `endacc1 / endw` are the
weighted means over the rows that carry an ending. `loss_gradients.py` gives its gradient ("how the game ends"), and
`holdout_losses.py` its loss.

### The legal moves in the rows and the policy's masks

A game whose policy has many slots for each legal move gives `LEGAL_MOVES_IN_ROWS` (C++ and the trainer's module) and
`policy_mask(on_board)` (the trainer's module). Both are off by default. A game without them has the same rows, batches
and losses as before. Each is on by its game, with no flag of a run.

**The rows** of a game with `LEGAL_MOVES_IN_ROWS` have one more array, `legalMovesNCMovePacked`: for each row, two
planes of the moves that the rules make legal (`GameRules::legal_actions`), a bit for each policy index, packed as
`binaryInputNCHWPacked` is (numpy's `packbits`, the highest bit first), zero-padded to a round byte. The two planes are
as the two channels of the policy targets:

- **Plane 0** holds the legal moves of the row's position, at the indices of the row's first policy target: the labels'
  frame of input version 13 too. Every kind of row has the position that the row's inputs show: a row of the game, a
  side position, a reanalyzed row, a row in the view of its turn's search, and a row of a size of board below the
  largest, whose slots off the board have no bit. A position of the opening has the opening's legal moves (Tak's first
  two plies place the opponent's flat). Plane 0 has at least one bit, because it is a searched position.
- **Plane 1** holds the legal moves of the position whose search gave the row's second policy target (the next move's),
  at that target's indices: the next turn's position, in the view of that target when the row has one (the root's
  views), and in the frame of the next position's labels. The writer takes the position from the same place as that
  target's labels (`addRow`'s `nextPosition`). A row without a second policy target (its weight C28 is 0: a side
  position, the last turn of a game, a row reanalyzed without the outcome, a next policy that the row's view lost) has
  0 bits in plane 1. A row reanalyzed with the outcome keeps the next turn's target, and so its mask.

The array is its own, so that a reader of the other arrays does not see it, and a file of the rows of a game without
the member has no such array.

**The stops.** The row writer (`TrainingWriteBuffers::addRow`) stops, with the row's turn and game, at a position
without legal moves, at a move of the row's first policy target with a visit that is not legal in the row's position,
and at a move of the second policy target with a visit that is not legal in the next position ("The next position of
the row of turn ..."). The loader (`data_processing_pytorch.check_policy_masks`) reads each file's rows and stops, with
the file, the row and its turn, at a row with visits of either policy target on a move outside its plane, at a legal
move of either plane outside `policy_mask`, and at visits of either policy target outside `policy_mask`. A policy
target whose weight (C26, C28) is 0 is no target and is not checked, and a plane of 0 bits has no moves to check. The
loader also stops, with the file, at an array of another shape than two planes of the policy's bytes, and at the array
in the rows of a game whose trainer module does not give `LEGAL_MOVES_IN_ROWS`. Without these stops, a visit outside a
mask would drop from the loss without a word. The rows of the first form of the array (`legalMovesNMovePacked`, one
plane, before abscls-shfz.33) are of no run: the shuffle refuses a file with an array that it does not know
(`assert_keys`), and the loader refuses a file with that array. Read as rows without masks, they would lose their
floors without a word.

**A window of both kinds.** A plane of 0 bits has no mask. The shuffle (`shuffle.py`) merges files with the array and
without it, and gives the rows of the files without it 0 bits in both planes, when any file has the array. It refuses
files of other shapes of the array. A shuffle of files that all lack it writes no array, as before. The loader reads
the array of a file that has it, and 0 bits for a file that does not, so a run trains on its older rows from before the
member. A batch of such a game always has `legalMovesNCMove` (N, 2, policy), a row of it all False in a plane without a
mask. The trainer logs `lmrows`, the share of the rows that have plane 0, and `lm1rows`, the share that have plane 1.
On rows written with both planes, `lm1rows` is the share of the rows with a next move's target, below `lmrows`.

**The symmetries.** The loader maps the two planes with the same `apply_symmetry_policy_targets` as the policy targets,
with the row's planes and targets from before the symmetry: each plane follows the policy target of its channel. Where
a game's map adds two slots up, the mask is set when either is (`> 0`).

**The masks of each policy output.** A slot outside the softmax's mask has the logit -5000, as the model gives the slots
off the board, so it has no probability and no gradient. The softmax's mask is the game's static mask (`policy_mask`) of
the row's board, or KataGo's on-board slots without one. The next mover's targets are of a later position of the same
game, which has the same size of board, so they read the same static mask.

| Policy output (`p0`/`p1` is the mover's / the next mover's) | Its softmax is on | The floor of its soft target |
|---|---|---|
| 0, the mover's (`p0loss`) | the static mask | None. It has no floor. |
| 1, the next mover's (`p1loss`) | the static mask | None |
| 2, the mover's soft policy (`p0softloss`) | the static mask | plane 0, or the static mask for a row without it |
| 3, the next mover's soft policy (`p1softloss`) | the static mask | plane 1, or the static mask for a row without it |
| 4 and 5, the mover's optimistic policies (`p0lopt`, `p0sopt`) | the static mask | None |
| 6 and 7, the Q values (from model version 16) | None: they are not a softmax. Each reads the visited moves. | None |

A soft target is `(target + 1e-7) * mask` to the power 0.25, normalized to sum 1 over the mask. KataGo's floor, the
1e-7 to the power 0.25, is 0.0178 on a slot without visits. Over a mask of S such slots it sums to 0.0178 S. KataGo has
the floor on every slot of the board. A game with these members has it on the legal moves of the target's own
position, because its static mask holds many more slots than the visited moves. A row without plane 1 has the next
mover's floor on the static mask, so that no row normalizes a target of 0 slots. Its target's weight C28 is 0 in the
rows of every game, so the loss leaves it out, as before. The C++ evaluator needs no mask: it reads the legal moves
only. The exported network has none.

### Connect-4's encoding part

`game/connect4/gameencoding.h` is a short example of the part. The engine repository's `games/connect4/README.md`,
"The network", gives the reasons.

| Member | Connect-4 |
|---|---|
| `NUM_SPATIAL_INPUTS`, `spatial_inputs` | 3: the mover's discs, the opponent's discs and the landing points (the point where a column's next disc lands, for each column that is not full). The network sees 4 planes. |
| `NUM_GLOBAL_INPUTS`, `global_inputs` | 1: 1 when the mover is the first player. Komi is not an input: Connect-4 plays at komi 0. |
| `HISTORY_PLANE`, `NUM_HISTORY_PLANES`, `input_hash` | 0, 0 and an empty hash: a position holds the whole state of the game |
| `POLICY_CHANNELS`, `action_point`, `point_action` | 1: a move is its landing point (`action_at`). Pass is never legal. |
| `SYMMETRIES`, `sym_position`, `SymActionMap` | `0x5`: the identity and the mirror (symmetry 2, flip x), which keep gravity. The mirror moves column x to column `x_size - 1 - x`, the discs and the moves alike. |
| `TARGETS`, `training_targets` | C0 only: the final board as ownership (`area` of the game's last position), +1 on the mover's discs and -1 on the opponent's |
| `SCORE_SCALE` | 1: the score is the solver's, in discs (`score`, Pascal Pons's convention, gamesolver.org) |
| `SCORE_UNIT` | 6.4807 = √(7 · 6): KataGo's rule, the square root of the board's area, on the standard board |
| `GAME_LENGTH` | 41: a game of perfect play on 7 × 6, where the first player wins with its last disc |

The value and score targets are KataGo's, from the rules' result and score. A draw counts as half a win: self-play's
`drawEquivalentWinsForWhite` is 0.5, with no random radius (`configs/training/selfplay_connect4.cfg`), since the
inputs do not show a draw's value. A row's score target is the solver's score of the game's end, from the view of the
row's player to move.

### Tak's encoding part

`game/tak/gameencoding.h`. The engine repository's `games/tak/docs/design/` gives the decisions and their reasons (03
the policy, 05 the inputs, 06 the targets, 10 the additions).

| Member | Tak |
|---|---|
| The largest board | 6 x 6 in `katago`'s build, from the trainer's module ("Choosing the game"). 5 x 5 is in its corner. |
| `NUM_SPATIAL_INPUTS`, `NUM_GLOBAL_INPUTS` | 58 planes: each square's top piece, the pieces to depth 13, each player's count of pieces deeper as a thermometer (1, 2, 4 and 8 or more), the edges that its road group touches, the squares that complete a road, and for each of the last 5 moves the square that a spread left and the squares where pieces landed (`HISTORY_PLANE` 48, 10 planes). 14 global inputs of Tak's. Inputs version 9 adds KataGame's 2 and version 14 its 5 more (21 in all): no version adds an input of Tak's. |
| `input_hash` | The squares of the last 5 moves, the square left and the squares landed apart. The position holds them, and no rule reads them. `hash` holds every piece of every stack. |
| `POLICY_CHANNELS` | 255: a placement's kind, or a spread's drop pattern and direction |
| `SYMMETRIES`, `sym_position`, `SymActionMap` | All 8. A spread's direction, and the planes of the edges, turn with the board. |
| `TARGETS`, `OWN_TARGETS` | C0 the final flats (flat endings), C1 the squares captured before the end, C2-3 the top owners 4 and 16 plies later, C4 the winning road (road endings), C5-6 the captures of this move and of the reply. All of them are the game's own. |
| `DRAWS_AS_NO_RESULT`, `ENDING_CLASSES`, `LEGAL_MOVES_IN_ROWS` | True, 6 and true |
| `METRICS_BY_SIZE` (the trainer's module) | (5, 6): the records give additive losses of 5x5 and of 6x6 apart too. Ranking losses stay pooled only. |
| `SCORE_SCALE`, `SCORE_UNIT`, `GAME_LENGTH` | 0.15625, the board's side, and 57. The first and the last are assumed until the pilot. |
| `KOMI_AREA`, `KOMI_LEAD_STEP` | 361 and 0. The look-ahead area and the score table's side are the defaults. |
| `KOMI_BRACKET_STEP`, `KOMI_BRACKET_LIMIT` | 1 and 30: two steps of the half-flat grid, as KataGo's step is two of its grid. Thirty flats reach the far end of ±15 from every guess within it. A road-bound position has no even komi and no lead target. |
| `EVEN_KOMI_IN_RANGE`, `LEAD_TARGET_CAP` | True and 30: a flat tie at the range's end keeps its even komi at the end. A zero plateau at the guess and both bracket ends gives no target. The lead reaches 30 flats from one end of the range to the other. |
| `Diversity` | The 24 statistics of `game/tak/diversity.h` |

The road groups, the squares that complete a road and the winning road are `game/tak/roads.h`, which the statistics read
too. The planes of a road in one placement and the statistic of the road threats are the same set of squares: the planes
go by the side to move, and the statistic by the player who moved.

A larger board is one number, `MAX_BOARD_LEN` of the trainer's module, and then these parts: the planes of the pieces
below the top (a compile stops until `TOP_DEPTHS` is twice the side plus 1, two moves' reach), the stops of a policy
of more than 32,768 moves (the CUDA backend's gather, and `Loc`, a 16-bit number: 8 x 8 has 65,473), and the rows and
networks of the smaller board, which a migration converts (design 03, "Consequences"). Any build refuses a network of
another board: the model file's policy has other channels, and the message names the board (`desc.cpp`).

### The trainer's module

The trainer reads a game's facts from the game's module, `python/katago/train/games/<game>.py`, which mirrors the
encoding part. `python/katago/train/games/__init__.py` lists the members, and `games.get(name)` refuses a module that
lacks one. A model config names its game (`"game"`, Enclosure's without it), and `modelconfigs.get_game(config)` gives
its module. The config's `"inputs_version"` (8 without it, 9 to 16) gives the game's global inputs, V9 adds KataGo's
two playout inputs, V10 the game's extended inputs, V11 its turn inputs, V12 its planes of closed areas, V13 the
canonical order of its labels, V14 AZdb's latent after V13's global inputs, V15 its planes of reach, and V16 its planes
of far reach. The config's `"intrinsic_head"` gives the model AZdb's intrinsic value head, whose loss is the squared
error on the rows' C80-83, weighted as the value's loss.
`train.py -inputs-version 9` gives a new model V9's inputs (Connect-4's run). A checkpoint keeps its version.
`train.py -heads regret,intrinsic` gives a new model its extra heads, by the names of `modelconfigs.HEADS`: `regret`
(RGSC's regret value and ranking heads), `swing` (RGSC's swing pair, with `regret`), `intrinsic` (AZdb's intrinsic
value head, above) and `ending` ("The targets of one ending"), each with its config key. A checkpoint keeps its
heads. `python/enclosure_add_regret_heads.py` gives a checkpoint trained before RGSC's regret pair, or with `--swing`
its swing pair.
`python/add_extended_inputs.py CHECKPOINT OUT -inputs-version 10` gives a checkpoint of V9 the extended inputs as zero
input channels of the first convolution and zero columns of `linear_global`, in the model, the SWA model and the
optimizer's state, so that its network computes what it did until training moves them (Blueprints' bpj3 from bpj2).
`-inputs-version 11` gives a checkpoint of V10 the turn inputs as zero columns of `linear_global` in the same way (bpj4
from bpj3). The planes keep their count, and training absorbs the new meaning of the history planes (turns, not
actions). `-inputs-version 12` gives a checkpoint of V11 the planes of closed areas in the same way, as zero input
channels of the first convolution. The shuffle merges rows of V11 and V12 at V12's planes, and the reader fits a row's
planes to its model: a row of V11 gets V12's planes at 0, and a row of V12 loses them for a model of V11. So a run
switches from V11 to V12 with a converted checkpoint and no new run, while its window holds rows of both. Rows of other
versions stay apart: the shuffle merges files of other counts of planes only for a pair on `shuffle.PLANE_PADS` (102 and
104 planes with 52 global inputs: V11 and V12), and the reader refuses any other count of planes.
`-inputs-version 13` gives a checkpoint of V12 the version 13 and changes no weight: V13 adds no input. The network then
reads each label at its place in the canonical order, and it computes what it did wherever that order is the labels'
own. Rows of V12 and V13 have the same shapes, so the shuffle and the reader cannot tell them apart: a run that switches
to V13 trains on its rows of V13 only.
`python/add_diversity_members.py CHECKPOINT OUT` gives a checkpoint of V13 V14's latent and the intrinsic value head:
member 0's column of `linear_global` is 0, so that member 0 computes what the network did, and the other members'
columns are KataGo's initialization of that layer times 0.1, so that they differ a little. The head is new, with
KataGo's initialization, except its last layer, which starts at 0 so that the trunk gets no gradient through the head
until it has learned (`-random-last-layer` keeps KataGo's initialization there). The reader pads rows of 80 global
targets with zeros to 84. A run of V14 trains on its own rows only: the shuffle refuses to mix files of 84 global
targets with files of 80, and the reader refuses rows of an earlier version for a model of V14, because those rows
hold no member's latent. `python/add_extended_inputs.py CHECKPOINT OUT -inputs-version 15` gives a checkpoint of V14
the planes of reach as zero input channels of the first convolution, as for V12. Rows of V14 and V15 have the same
global inputs, and the reader fits a row's planes to its model, as for V11 and V12. The shuffle does not merge files of
V14 and V15: their pair is not on `PLANE_PADS`, because no run needs it (Blueprints' bpj5 wrote its window's rows again
as V15 at its switch). A model of V15 refuses the rows before V14, which hold no latent. `-inputs-version 16` gives a
checkpoint of V15 the planes of far reach in the same way. A row of V15 with those planes at 0 would say that no piece
is far, so a model of V16 refuses the rows of V15, and the shuffle does not merge files of V15 and V16. A run switches
with its window's rows written again as V16 (Blueprints: the engine repository's
`games/blueprints/tools/add_reach_planes.py`). A model of V15 reads the rows of V16 without the planes. For a new
`SCORE_SCALE`, `-old-score-scale S`, run with the new code, multiplies by S over the new `SCORE_SCALE` the outputs that
a plain multiplier puts in points: the score mean, the lead and the TD scores. These outputs keep their values in
points. Training moves the score's standard deviation and the score belief.

`python/grow_blocks.py CHECKPOINT OUT -blocks N` gives a checkpoint N more residual blocks at the end of its trunk, in
the model, the SWA model and the optimizer's state. A fixup network's new block starts with its second convolution at 0,
so the grown network computes what it did until training moves the new blocks. b10c128 with 4 more blocks is the kind
`b14c128`. This and `add_extended_inputs.py` give the same checkpoint in either order.

| Member | Meaning | Enclosure (`games/enclosure.py`) | Connect-4 (`games/connect4.py`) |
|---|---|---|---|
| `NAME`, `MAX_BOARD_LEN`, `POLICY_CHANNELS`, `NUM_SPATIAL_INPUTS`, `NUM_GLOBAL_INPUTS`, `SYMMETRIES`, `TARGETS`, `SCORE_SCALE`, `GAME_LENGTH` | As in C++. `MAX_BOARD_LEN` is the trainer's `pos_len` (the model refuses another), and the score distribution's bins are `SCORE_SCALE` points wide. | As in C++ | As in C++ |
| `HISTORY_PLANE`, `NUM_HISTORY_PLANES` | As in C++ (the game's planes, newest first), for the history dropout. | The last 4 feature planes: 210, 4 | None: 0, 0 |
| `apply_symmetry_inputs`, `apply_symmetry_policy_targets`, `apply_symmetry_policy` | The augmentation of the input planes, the policy targets (both channels) and a policy of the mover's moves (the q-values), at an allowed symmetry. The value targets move as pixels in every game (`games.apply_symmetry_points`). | An edge moves as an edge, with each channel's player's nodes | Every plane and the policy move as pixels, as KataGo's do. The mirror flips x on the network's 7 × 7 board, which a row of the standard board fills in width. |
| `mask_targets` (optional) | The rows' global targets, with weight 0 for each target that the augmentation cannot map in a row. The trainer applies it to every batch, at every symmetry and without the symmetries (`games.mask_targets`: none without the member). Blueprints gives it: the second policy target (C28) after a drop with a move of the same player to come. | None | None |
| `LOSS_COEFFICIENTS` (optional) | The coefficient of each loss that it names, of `games.LOSS_COEFFICIENTS`: `ownership` (C0), `seki` (C1), `futurepos` (C2-3, in its loss `fploss`), `scoring` (C4, in the total only: `sloss` is without it), `income` (C5-6) and `ending` (the ending head, in the total only: `endloss` is without it). `games.get` refuses another name. Before a run raises one, `loss_screen.py` checks the head's own weights against the trainer's step: a coefficient multiplies the curvature as much as the gradient. | None: `games.LOSS_COEFFICIENTS`, 1.5, 1, 0.25, 0.25, 1.5 and 0.25 (KataGo's ownership, Enclosure's edges that get cut, KataGo's future positions and scoring slot, Enclosure's income, and the ending head, which Enclosure does not have) | None |
| `SHARED_GRADIENT_SCALES` (optional) | The factor on the gradient that each head that it names, of `games.SHARED_GRADIENT_SCALES`, sends into the layers that it shares with the other heads (`games.shared_gradient_scales`, `model_pytorch`'s `ValueHead`): `scoring` (C4, on the input of `conv_scoring`, after the value head's first layer and its activation) and `futurepos` (C2-3, on the input of `conv_futurepos`'s channels 0:2, the trunk's output). It is the identity in the forward pass and the factor in the backward pass. So the head's own weights train as at the factor 1, and the shared layers get the head's gradient times the factor. At 1, the value head takes KataGo's path. `games.get` refuses another name. The trainer's log gives the factors at its start. Blueprints gives `scoring` 400 and `futurepos` 2. | None: 1 and 1 | None |
| `LOSS_AREA` (optional) | The area, in points, that KataGo's spatial losses read where KataGo reads the board's area (`games.loss_area`, `Metrics.spatial_area`): the ownership loss and the scoring slot's loss sum over the row's points and divide by it, the future positions' loss by its square root, and the income loss without `income_mask` by twice it. KataGo's area is the row's on-board points, nearly all of which end owned in Go. Blueprints gives 361: its view's 4,489 hexes hold the window, and about 360 of them hold a cell at the game's end. | None: the row's on-board points | None |
| `income_mask(binary_inputs)` (optional) | The points where the loss of C5-6 reads its target, from the batch's input planes at its symmetry: the loss averages each channel over its points, then over the channels that have points. Blueprints gives the cells of each player that can go (not walls). | None: the board's points, both channels together | None |
| `NUM_EXTENDED_SPATIAL_INPUTS`, `NUM_EXTENDED_GLOBAL_INPUTS` (optional) | As in C++. `apply_symmetry_inputs` maps the extended planes too, in the rows that have them (V10). | None: 0, 0 (`games.extended_spatial_inputs`, `games.extended_global_inputs`) | None |
| `apply_symmetry_extended_global_inputs(extended, symmetry)` (optional) | The extended global inputs of V10's rows at the symmetry, for a game whose extended global inputs name points. The trainer applies it to every batch at its symmetry (`games.apply_symmetry_global_inputs`). Blueprints gives it: its window boxes' corners. | None: as they are | None |
| `NUM_HISTORY_ITEMS` (optional) | The items of the history planes, newest first, for a game with several planes of one earlier move: each item has `NUM_HISTORY_PLANES` // `NUM_HISTORY_ITEMS` planes, in a row. The history dropout draws once for each item and clears its planes together, as KataGo's dropout clears a move's plane with its pass input. In V11's rows of a game with turn inputs, the items are the turns (`NUM_HISTORY_TURNS`, below). `games.get` checks that it divides `NUM_HISTORY_PLANES`. Tak: 5 moves, each the square that a spread left and the squares where pieces landed. | None: a draw for each plane (`games.history_items`) | None |
| `NUM_TURN_GLOBAL_INPUTS`, `NUM_HISTORY_TURNS` (optional) | As in C++, and the turns that V11's history planes and turn inputs show, newest first: each turn has `NUM_HISTORY_PLANES` // `NUM_HISTORY_TURNS` planes and `NUM_TURN_GLOBAL_INPUTS` // `NUM_HISTORY_TURNS` turn inputs. The turn inputs name no point. In V11's rows the history dropout draws once for each turn, as KataGo draws once for each history move, and clears the turn's planes and turn inputs together, as KataGo's pass inputs go with their moves. A game with turn inputs gives `NUM_HISTORY_TURNS`, which divides both counts (`games.get` checks it). Blueprints: 4 turns, each 2 planes and 2 turn inputs. | None: 0 (`games.turn_global_inputs`) | None |
| `NUM_AREA_SPATIAL_INPUTS` (optional) | As in C++. The planes are points of the board, so `apply_symmetry_inputs` moves them as pixels. Blueprints: 2. | None: 0 (`games.area_spatial_inputs`) | None |
| `NUM_REACH_SPATIAL_INPUTS` (optional) | As in C++. The planes are points of the board, so `apply_symmetry_inputs` moves them as pixels. Blueprints: 9. | None: 0 (`games.reach_spatial_inputs`) | None |
| `NUM_FAR_REACH_SPATIAL_INPUTS` (optional) | As in C++. The planes are points of the board, so `apply_symmetry_inputs` moves them as pixels. Blueprints: 6. | None: 0 (`games.far_reach_spatial_inputs`) | None |
| `CANONICAL_LABELS` (optional) | True for a game with a canonical order of its labels (C++ `CanonicalActionMap`), which V13's rows hold. The order does not depend on the symmetries, so the augmentation maps V13's rows as V12's. Blueprints: True. | None: False, V13 is V12 (`games.canonical_labels`) | None |
| `DRAWS_AS_NO_RESULT` (optional) | As in C++. The trainer trains the three value outputs in every game, and does not read it. `enclosure_nn_check.py` and `nn_rows_check.py` do: the evaluator keeps the third output. | None: False (`games.draws_as_no_result`) | None |
| `ENDING_CLASSES` (optional) | As in C++: the trainer then weighs the targets of one ending apart from C27, and a model can have the ending head ("The targets of one ending"). | None: 0 (`games.ending_classes`) | None |
| `LEGAL_MOVES_IN_ROWS` (optional) | As in C++: the rows hold their legal moves and those of the next move's position (the array `legalMovesNCMovePacked`), which the loader gives the batch as `legalMovesNCMove` ("The legal moves in the rows and the policy's masks"). | None: False (`games.legal_moves_in_rows`) | None |
| `policy_mask(on_board)` (optional) | The slots that some position of the rows' size of board can make legal, from the on-board plane (N, y, x) of the rows at their symmetry, as booleans (N, policy), pass included. The policy losses have their softmax on them. | None: the board's slots | None |
| `METRICS_BY_SIZE` (optional) | The sides of the game's square boards whose losses the trainer's records also give apart, for a game that trains several sizes in one network (`games.metrics_by_size`, `Metrics.metrics_by_size_batchwise`). For each side N, `metrics_train.json` and `metrics_val.json` hold each result of `metrics_pytorch.SIZE_METRICS` (the additive losses of the engine repository's dashboard cards, the ending's accuracy, and the weights of the rows that carry each card's target) summed over the rows of that size as `KEY_NxN`, and the share of those rows as `rows_NxN`. The trainer divides each by all the batch's rows, as the pooled key: `p0loss_6x6 / rows_6x6` is the policy loss per 6x6 row. A row's size is the area of its on-board plane. An area outside the configured sizes fails an asynchronous device assertion without a CUDA host sync. Fixed-length masks multiply each row's weighted result, including carrying weights, by 1 on its size and 0 on the others. This is equivalent to masking C25 before each additive loss, so every retained result's size sums add up to its pooled sum. Ranking losses (`rkloss`, `swkloss`) regroup rows and are not additive. They have no size keys, and their cards keep only pooled lines. `loss_sum`, its gradient and every other existing key stay as without the member. Tak: (5, 6). | None: () and no such key | None |
| `legal_moves(binary_inputs, global_inputs)` (optional) | The moves that the rows' inputs make legal, as booleans in the policy's order, from the rows as read (no symmetry), or None for rows without the planes it reads (`games.legal_moves`). Only `python/holdout_losses.py` reads it, not the losses: the policy's mass outside these moves is an error that the search hides. Blueprints gives a placement on its plane of anchors that fit while no pick waits, a pick or a drop on its plane of legal hand actions, and no pass. | None | None |

The model's heads are the same in every game, but for the ending head ("The targets of one ending"). The rows give
each slot that the game does not write the weight 0, but not C0 (above). So the trainer leaves out C0 for a game
without `TARGET_OWNERSHIP`.

### The model file's game

The export (`python/export_model_pytorch.py`) writes the config's game into the model file, in the header's model
option H, the last spare option: 0 for Enclosure, as every file from before holds, and the game's name for another
game. The loader (`neuralnet/desc.cpp`, `checkModelGame`) reads 0 as Enclosure (`GameInterface::UNNAMED_MODEL_GAME`).
It also reads a file of a version below 15, which has no option H, as Enclosure's. It refuses a network of another
game than the build's: `NAME: the network is for the game connect4, and this binary plays enclosure`. So every binary,
from before too, loads every Enclosure network, and a binary from before refuses another game's network ("model failed
to parse unused params"). A file that writes `enclosure` there (no export writes it) loads in an Enclosure build. The
ONNX metadata (`neuralnet/onnxmodelbuilder.cpp`) does not carry the game yet, so a `.onnx` file is not checked: its
change waits for the TensorRT and ONNX backends (abscls-bd7). Design 07 of the engine repository, "The model file's
game", gives the reasons.

Model option G, the spare option before it, marks a network that trained on lead targets: 1 with the export's
`-lead-trained`, else 0 (`ModelDesc::modelMarksLeadTrained`). 0 means that the file does not say, never that the lead is
untrained: every Enclosure file holds 0, and its lead is trained. Only Tak's protocol reads the mark, to give its lead
(design 12 of the engine repository's Tak). The export refuses the flag for a checkpoint whose running metrics hold no
lead loss, and for a version below 15, which has no option G and reads as 0. A binary from before refuses a marked file.
The ONNX metadata does not carry the mark either (abscls-bd7): a `.onnx` file reads as 0, so Tak's protocol does
not list its lead as trained.

A network of another largest board than the binary's (Tak's policy grows with its board) has other policy channels, so
the loader refuses it too: `p2Conv.outChannels (1022) != 510: the network's policy is not this binary's, which has 255
channels a point on its largest board, 6 x 6 (a network of another largest board or of another game)`. The trainer's
reader refuses rows of another board in the same way (`check_board`), and rows of a game with classes of endings whose
score target (C27) has no weight of its ending (G77), which a binary without the classes wrote (`check_ending_weights`).

## The bot part

`struct GameBot`, optional. The alpha-beta search (`cpp/search/alphabeta.h`) needs it with the rules part. The Python
binding includes both when the game has `gamebot.h`, and then gives the search (`AlphaBeta`). `katago` compiles
neither: KataGo's search does not use them, so a heuristic changes no output of `katago`. Design 07 of the engine
repository, "The alpha-beta search", gives the search's values and its rules.

| Member | Meaning | Enclosure | Connect-4 |
|---|---|---|---|
| `Rules` | The game's rules part. | `GameRules` | `GameRules` |
| `evaluate(p)` | A heuristic value of a position that is not terminal, from the view of the player to move. The search keeps it within ±`WIN_VALUE / 2`, below every won or lost end. | The mover's final margin if every region stayed as it is (the greedy bot's measure) | Centre columns and open threes |
| `order_actions(p, actions)` (optional) | Reorders the legal actions, the most promising first, and keeps the order of equal ones (a stable sort). Without it, they keep the search's order: ascending, or random with a seed. The search puts its table's move first. | None | The centre columns first |

## The checks

**A game that lacks a member does not compile.** Each game's header ends with its part's check. A missing member gives
one error that names it. This is the `katago` build with `next_player` removed from Enclosure's `GameRules`:

```
game/../game/enclosure/../gameinterface.h:177:35: error: static assertion failed: game interface, rules part: the
game lacks next_player(const Position&) -> int
make[3]: *** [CMakeFiles/katago.dir/build.make:429: CMakeFiles/katago.dir/game/board.cpp.o] Error 1
```

**No code outside the game layer names a game** (`tests/checkgamelayer.py`, "The game layer"). Each build of `katago`
runs it first. Here the check fails on a test that every game's binary compiles. Enclosure's board is put back in
the test:

```
checkgamelayer: 1 references to a game outside the game layer (game/<game>/, game/chosen*.h). Reach the game through
GameRules, GameEncoding or GameBot, or list a file of the game's own in game/<game>/ownfiles.txt:
  tests/testenclosurenn.cpp:35: names the namespace enclosure: const int nnLen = enclosure::SIZE;
```

**KataGo's own tests, `katago runtests`,** run to their end in each game's build. `command/runtests.cpp` holds them in
two lists, by what each test needs, and not by whether it passes:

- **The tests of every game** need KataGo's own code only, or positions that they reach by the game's rules: the core
  library, a point's distance, the rules' texts, the symmetries' numbers, the end by ownership, the config parser, and
  the fork's own (AZdb's matches, the refused searches, the anti-mirror code that stays off, the undo and the replay
  of a game, a move's time on a clock, the utility of a score).
- **Go's own tests** need stones from a diagram, Go's rules, its points as moves, its records or its networks. No build
  runs them, and the output says so. They stay compiled, so that a merge of upstream brings its new tests: put each new
  test in the list that fits it. A test that holds for a game and fails is a fault to mend, not a test of Go's.

`runoutputtests` has the same two lists. `runnnlayertests` and `runconfigtests` hold for every game. A command that has
Go's tests only (`runsearchtests`, `runnnevalcanarytests` and the others) ends with an error that says so.
`core/tests/test_runtests.py` of the engine repository checks all of this on any game's binary.

**The rules part compiles alone.** A program that includes `game/chosenrules.h` builds and runs in a copy of the game
layer without `gameencoding.h`, `features.h` and `chosengame.h`.

**An action is its policy index.** The encoding part's check refuses a game whose `NUM_ACTIONS` is not
`MAX_BOARD_LEN² × POLICY_CHANNELS + 1`. This is Enclosure with `POLICY_CHANNELS = NOFF - 1`:

```
game/enclosure/../gameinterface.h:295:36: error: static assertion failed: game interface, encoding part: an action is
its policy index, so NUM_ACTIONS is MAX_BOARD_LEN * MAX_BOARD_LEN * POLICY_CHANNELS + 1
```

**Enclosure's members, and the defaults:** `testgameinterface` builds and runs on the build of any game. On Enclosure's
build, it replays the 500 games of `tests/data/enclosure_games.txt` and 60 random games (with timeout passes and komi).
The front calls both parts, so each member has one copy. At each position the test checks:

- the rules part against itself: the player to move and the edges left (against the 1-2-2 turn order), `is_legal`
  against the legal actions (every action at each 200th position), the moves and the position in the notation and the
  engine protocol's moves (each read back), and the result at the end.
- after each action, the next player in the history: the same player exactly while the turn has an edge left, so no
  player has two turns in a row (self-play's `cheapSearchPerTurn` reads a turn as one player's actions in a row).
- the encoding part through the front: the inputs (`fillRowV8` with and without history and at the game's komi, and
  `fillRowV8Packed` at each symmetry) against the on-board plane and the members, the history planes (the only planes
  that the history changes, and empty without it), and the policy index (`NNPos::locToPos`).
- the symmetries: the images of the legal actions are the image's legal actions, the inputs at a symmetry are the
  image's inputs, and the inverse symmetry maps the image back.
- at compile time: the allowed symmetries (all 8, and the helpers on a subset).

It also checks the optional members: Enclosure's (the protocol's moves `A10-D10` and `S19-P16`, through `Location`
too, the window's keys and the query field), and the defaults with a stub game that has none of them (the protocol's
text read back in any case, and the window's hash at a corner, key by key, with and without `flipPlayers`). The front
has no copy of the members any more, so the test pins the values of KataGame before the interface in the first game:
`pos_hash`, the situation hash and the local pattern hash at three symmetries, the images of the position at each
symmetry (three plies), and the training targets of four rows (the slots and the values). The training targets'
values are checked to lie in each slot's range at every row of that game.

`testnninputs` checks the inputs against the Python reference of the Enclosure repository, and the row written at a
symmetry against the image board's row. `testsymmetry` plays random games on a board and on its image at once, each
move mapped by the action map: the image game stays the image of the game.

It also checks the members of the turn, the pass and the standard board: Enclosure's values (two edges a turn, a pass
at any time and nothing else in a replay, 19 × 19) through the front too (`Board()`, `BoardHistory::isLegalTolerant`),
and the defaults with the stub game, also with a standard board of its own. Neither game has settings, and the
default's setter refuses a name with a reason. Neither draws at the start: the default leaves the start as it is and
takes no random number. Enclosure's training targets keep the digests that the test pins, and Enclosure leaves C2-3, C7 and the global targets to the front. In the engine
repository, `games/blueprints/tests/test_targets.py` checks Blueprints' own targets against the game record.

On the build of every game, the test checks the defaults with the stub games: those above, the game's own targets (by
default all but the front's), the draws, the legal moves in the rows and the classes of the endings. It also checks
that the helpers read the build's declarations, or the defaults where it declares none. The values are the turn, the
standard board, the window's keys and side, the query field and the settings. It also checks the draws, the legal moves
in the rows, the classes of the endings, the game's own targets and the allowed symmetries.
Enclosure's values and the checks through the front run on Enclosure's build only. Another game's build takes no file.

Build and run it as the other standalone tests (`tests/enclosure/build.sh`, which runs the check of the game layer
first), from `katagame/cpp`:

```
TESTS=testgameinterface bash tests/enclosure/build.sh BUILD_DIR OUT_DIR
OUT_DIR/testgameinterface tests/data/enclosure_games.txt    # on Enclosure's build
OUT_DIR/testgameinterface                                   # on the build of another game
```

**The areas of KataGo's constants:** `testgameareas` runs on a build of any game. It checks the defaults of
`LOOKAHEAD_AREA`, `KOMI_AREA` and `SCORE_TABLE_SIDE` with stub games, and the build's game on its standard board: both
areas and the score table's side against the values that the test pins for each game, and the komi sampler's standard
deviation for one configured as 100 points. It prints the lambdas of the short-term value targets beside their values
with the board's area, and the score table's reach and memory beside those of the network's board side. A new game
fails it until the test pins the game's areas and side. It builds and runs as `testgameinterface` does, with no
argument. In the engine repository, `games/blueprints/tools/td_lambdas.py` checks the lambdas in Blueprints' rows.

**The legal moves in the rows:** `testlegalrows` runs on a build of any game, with no argument and no network. In a game
without `LEGAL_MOVES_IN_ROWS` it checks that the rows have no array of them. In a game with it, it plays self-play games
with side positions, and compares each row's mask, of the game's rows, the side positions' and the reanalyzed ones, with
the legal moves that it computes itself from the board's pieces, at each of the sizes of board of the game and in its
opening: on the test games `endings` and `slides` (`-DGAME=slides`: 469 slots, 5 x 5 and 6 x 6 boards, an opening that
places the opponent's pieces) and on Tak (9,181 slots, the same boards and kind of opening), whose legal moves the test
computes from the text of the position (`tpsboard.h`). It checks that the writer stops, with the row's turn and game, at
a visited move that is not legal and at a position without legal moves. `testlegalrows DIR` writes the rows as a
training file to DIR. `python/tests/test_legal_moves.py` has the same game as `slides_game.py` and checks the loader,
the shuffle, the symmetries and the losses.

**The end of a game:** `testgameends` runs on a build of any game, with no argument and no network. It plays random
games at several komis and checks the history at each end: the winner, the final score, `isScored`, `isNoResult`, the
kind of ending and the record's result, and the same again after a second call and in a history that starts at the
end. It stops each game at each position before its end, as the move cap does, and checks KataGo's rule there. It
checks the evaluator's no-result output, the value of the search's terminal children, and self-play's games: the value
targets, the rows (C0-2, C20, C27, C52, C62) and RGSC's outcome, for games that end and for games that stop at a move
cap. In a game without the members it checks KataGo's rule. On the test game `endings` (`-DGAME=endings`), it computes
each end from the board's pieces alone, and it requires every kind of ending: a line that the score contradicts and a
line that it does not, for each player, a count for each player, a tie of the count, and a draw at any count. The test
game has classes of endings and a target of its own in each slot but C7. There the test computes every target of every
row from the game's boards ("The targets of one ending"): C20, C27, C33, C34, C68, C69, G76, G77, the score's
distribution and the slots, for each kind of ending and at the cap. The side positions' rows, and the rows reanalyzed
without the game's outcome, hold no target but the policy's and the values', in every game. On Tak's build it does the
same on both sizes of board: the ends, the classes and every target come from the text of the positions and of the
moves. There it also reads every position of its random games, and each position that the engine has ended (in the
search and in self-play), with a reader of the text alone: an engine that ends a game too early or too late fails. A
self-play game from a late start that its rules end before its move cap is an ended game there.
`testrgsc` checks RGSC's outcome alone (`Rgsc::gameOutcome`), and that a restart's state leaves the buffer at the move
cap. It also checks the cap of each state's draws (`rgscMaxDraws`): none by default, and with K a state leaves at its
K-th draw. And it checks the least number of moves left of a game's candidate (`rgscMinMovesLeft`): none by default,
and with N the tree state and the played positions whose game ended fewer than N moves (`moves_played`) after them are
passed over for the next one in the paper's order.

**Komi:** `testkomi` runs on a build of any game, with a self-play config as an optional argument. It plays a random
game to its end and checks the history's result at komis of both signs, at 0, and at the komis that decide the game
(the half point nearest the opposite of the earned margin, a draw when the margin is on the half-point grid, and half
a point to either side): the final margin with the komi, the winner,
White's wins in the value targets (half a win at a margin of 0), the final score target, each side's own komi, and the
network cache's hash, which changes with a nonzero komi only. It checks that the front's global inputs are the game's
at the history's komi, and prints the inputs that change. It checks the even-komi search: the defaults with stub
games, and the build's game against the bracket, the rule and the lead's step that the test pins for each game. With
KataGo's bracket and rule, `evenKomiOffset` tries the same offsets and gives the same result as a copy of KataGo's
code on 1,929 win-loss curves, each an even komi. With the game's bracket, it finds the sign change of a monotone curve
within half a point out to the limit, and the test prints how many values it reads. Where the value keeps its sign up
to the limit (flat curves, and curves that cross beyond the limit, on KataGo's bracket and the game's), KataGo's rule
gives KataGo's result, the far end, as an even komi. The other rule gives the far end at once, after the bracket's
offsets, and no even komi.

`testkomi` also checks the draws of the komi ("The komi of each size of board"). It makes games with `play.cpp`'s
`GameInitializer`, as self-play does, from fixed seeds, and counts each mean, each spread, the whole komis, the evened
games, each komi and the komis up to each. Each count is within the binomial interval that leaves out 1e-7 on each side
of the share that the config gives. The test computes these shares on its own, and every komi is on the half-point grid.
Its own configs give the two largest sizes of square board that the game plays (or its only one) draws of their own: one
mean, several, means off the grid and below 0, a mean of share 0, the fair komi, every spread, and whole komis at shares
of 0, 0.5 and 1. They cover the new games, the asymmetric games, the starts from a position, the forks, the komi around
an even komi, and the frozen starts. Then each size's key alone in place of the general one, the other size at the
general ones, the keys of the compensation, the boards that are not square, the positions of another size, and the
configs that stop at the load. With a config, it makes 200,000 new games of it and checks those of each board. A game of
one size of board checks one size.

**Self-play's cheap searches:** `testcheapsearch SELFPLAY_CONFIG MODEL GAMES [OVERRIDES]` runs on a build of any game,
with a network of the game. A small random one is enough: `python/enclosure_nn_check.py make` with `-config b2c16`,
then its export (the model loader refuses `b1c6nbt`: "trunk: all numbers of channels must be positive"). It plays the
games one after the other as self-play does (`play.cpp`'s `GameRunner`), with fixed seeds and one search thread, and
the config with the overrides (`key=value,...`, as `-override-config`). For each game it prints a digest of the
actions, their full or cheap searches and their weights, so that two builds or two settings that draw the same
searches in the same order print the same digests. It checks that the share of full searches among the actions that
draw their own is `1 - cheapSearchProb` within 4 standard deviations. It sorts each action after the loop's first by
how it follows the action before it, its leader: a drop continues the leader's move (`continues_move`: Blueprints'
drop), a later move of the leader's turn comes from the same player again (Enclosure's second edge, Blueprints' second
move), and a turn's first action comes after the other player's turn. With `cheapSearchPerMove`, it checks that each
drop has the decision and the weight of its leader. With `cheapSearchPerTurn`, it checks the same for the drops and the
later moves of a turn, and that `1 - cheapSearchProb` of the turns with a later move have two full searches. The
followers that no setting binds, and every turn's first action, draw their own, apart from their leader's: the test
checks their share of full searches, also among those after a full search. It also checks that the same player moves
again only to continue a move or while the turn had another move left (`turn_moves_left`): `cheapSearchPerTurn` reads
a turn as one player's actions in a row, so no player may have two turns in a row. It prints, for each kind, the share
of full searches among the leaders and among the followers: the choice of a pick depends on its search, so with a
setting the drops' share is the picks', which can differ from `1 - cheapSearchProb`. Enclosure's turns do not depend
on the search, so its second edges' share stays near `1 - cheapSearchProb`. Two runs play the same games only with the
same config and overrides: the size of the network's cache (`nnCacheSizePowerOfTwo`) changes the games once the cache
is full. KataGo's asymmetric playouts (`normalAsymmetricPlayoutProb`) need at least 5 visits in each search. In a game
with them, a cheap search of fewer visits stops the test with an error ("asymmetric playout doubling resulted in fewer
than 5 visits"). So with very few visits, set that probability to 0, or use a set of games that has no such game.

**Self-play's root views:** `testselfplayviews SELFPLAY_CONFIG MODEL GAMES [OVERRIDES [OUT_DIR [PASSES_OVERRIDES]]]`
runs on a build of a
game with views (Blueprints). It plays the games as `testcheapsearch` does, with `rootViews` on, no reduced or
asymmetric visits and one search thread. `MODEL` can be `/dev/null`, KataGo's evaluator without a network. With
`diversityMember` 1 to 4 in the overrides, both players are that member with a fixed state, and the network needs the
intrinsic value head. It checks that each game replays to its end with each move in its view, that each move of the
loop is in a view of its position's cover and its turn's policy target in the move's view, that the search that gave
each full search's move has the config's visits with one view or more, that `view_action` gives the action with the
same child between the views
of a cover, that RGSC's played entry after a move in a view restores to the replayed position, and that RGSC's tree
candidate at a root in a set view restores with its key to the position in the rules' view. The games must hold a move
in another view and a full search whose cover has more views: a run whose games lack either fails, as it did not
test them. With `OUT_DIR`, it writes the games' rows and records there, for the engine repository's
`games/blueprints/tools/check_rows.py --records`. It then checks that no row has a policy target of sum 0 with its
weight (C26, C28). The moves of target 0, from KataGo's policy target pruning or the rounding, can be all that a view
keeps of a next policy. So the test takes each next policy that the row's view moves, where the view keeps a move and
leaves out a move of target above 0, and sets the kept moves' targets to 0. A second writer writes each game again,
without its side positions, to no file. Each row whose next policy then keeps only moves of target 0 must have no
second policy target, the writer must count it in `numRowsNextPolicyLost`, and the games must give such a row.
After the games, their rows and their records, so that the rows and the records stay those of the games, the test
checks the passes (`Play::searchRootViewsForTests`) on the first two positions of each game's loop whose cover has more
views, each with a new bot of the config's settings. A full search with `rootViewsCheapPasses` has a pass for each view
of the cover with the cheap search's visits, the move's view is the first pass of the best value, and the move's
search has the config's visits, all of its own (the full search starts a new tree). A full search without it has a
pass of the config's visits for each view, and the same choice. A cheap search and a side position take the rules
that do not change with the setting. `rootViewsCheapPasses=true` in the overrides gives the games themselves the
passes of the cheap search's visits. `PASSES_OVERRIDES` gives the bots of these checks other settings than the
games' (`OUT_DIR` "" for no files), such as bpj5's `maxVisits=600,cheapSearchVisits=100` on the positions of short
games. The test prints the network's rows of the full search with the setting and without it on each position, each
from an empty cache of the network (its size is `nnCacheSizePowerOfTwo` of the overrides): the setting's cost on the
same positions. In each of these searches, each pass and the move's search after the cheap passes have the player's
own diversity term and no reward at their root (abscls-e0gz). After the search, `Search::diversityMoverIntoRoot`, which
only a check of the root's views sets, is off.

**AZdb's latent:** `testdiversityinputs POSITIONS_FILE` names no game, so it runs on any game's build, with the game's
positions (Blueprints': `tests/data/blueprints_positions.txt`, Tak's: `tests/data/tak_positions.txt`). It needs no
network. It checks the cache's hash of each
member, the rows of V14 against V13's at each allowed symmetry, and the count of the training rows' global targets.

**AZdb's search:** `testdiversitysearch MODEL MODEL_WITHOUT_HEAD [POSITIONS]` runs on a build of a game that gives
AZdb's statistics (Blueprints, Tak), with two networks of the game of the inputs version 14: one with the intrinsic
value head, one without it. Small random ones are enough (the test's header gives the commands). POSITIONS is a file of
positions whose covers have several views, by default `tests/data/blueprints_root_views.txt`. It checks that member 0
searches as KataGo's search, and D at each node of chains where each depth allows one move. It checks a node that two
orders of P's moves share, a member's choice of the move with the larger reward, and each node's reward in a member's
search with self-play's weightings. It also checks the members' evaluations in one cache, the refusals, and when the
search keeps and clears its tree. The checks of the root's views keep the member's term: on chains, a check has the
tree, the reward and the value of its candidate's node in the pass, and with `RootViews::Searches` and
`RootViews::search` on POSITIONS, `done()` gives the setting to the checks only (a game with views). In a game whose
turns have one action (Tak) the transposition is P's two moves in both orders around the opponent's reply, and the test
counts the nodes that paths of other numbers of moves reach and whose statistics differ from path to path: the search
keeps the reward of the path that created the node. The test prints the counts and the largest differences. In Tak it
also tries to build one such node: a placement that two players' spreads, each taken back by the next move, lead to by
paths of 0 and of 4 moves. The graph key holds the history planes (`input_hash`), so two orders meet only when their
moves leave the same history. Tak's history keeps the square that a spread left apart from the squares where it landed,
so a spread and its reverse no longer leave the same history, and the orders do not meet within its 5 moves. Then the
test prints the counts of its search (the candidates, those with one board, those with one graph key and the
transpositions), skips the transposition's check, and runs the rest. The nodes that several paths reach still occur in
Tak's searches: paths of other numbers of moves, and paths that differ before the history's reach. A game whose turns
have several actions, or a game with no chains, fails as before when it finds no transposition.

**A game's rows outside the C++ code:** `testrows SELFPLAY_CONFIG MODEL GAMES OUT_DIR [OVERRIDES [STARTS]]` runs on a
build of any game. It plays self-play's games of the config with fixed seeds, every second one from a state of STARTS
when the file is given, and writes their training rows with a plain record of each game: its hash, its komi, the state
of its first row, its moves, the move cap and its side positions' states. The engine repository's
`games/tak/tools/check_rows.py` then computes every input and every target of Tak's rows from the records, with the
config `tests/data/configs/tak_rows.cfg`, and the trainer's batches at each symmetry.

**Connect-4's encoding part.** The conformance suite checks that its mirror maps the legal moves onto the image's. With
a Connect-4 binary and network, the engine repository's `games/connect4/tests/test_network.py` checks two more things.
Value, score and ownership agree exactly after mapping the mirrored outputs back. The policy agrees within a relative
tolerance of 1e-6, because its softmax sums moves in a different order. The rows of one self-play game hold each
position's inputs and its game's targets. The network check against PyTorch (the random test network of
`python/enclosure_nn_check.py` with `-game connect4`, and `testnnoutputs` on `tests/data/connect4_positions.txt`) names
the game.

## Adding a game

Connect-4 is the template. The engine repository's `games/connect4/README.md`, "A new game from this template", gives
the same steps. Its `docs/design/06-organization-and-game-interface.md`, "What a third game touches", lists the shared
code and the work that remains for a third game.

1. **The rules part.** Make the folder `cpp/game/<game>/` with `gamerules.h` (`struct GameRules` in the namespace
   `<game>`). End it with its check: `static_assert(GameInterface::checkRules<GameRules>(), "...")`. Connect-4's
   `gamerules.h` is a short example. Give the optional members where the defaults do not fit ("Optional members": the
   standard board, the turn, the pass). The notation is in this part: a game that a site already plays speaks the
   site's terms ("A game's notation, and a site's own terms").
2. **The Python module and the tests.** In the engine repository, make `games/<game>/` a Python package and build the
   game's rules module with `sh core/binding/build.sh <game>`. The module's common API needs no code of the game's own.
   The game's Python extras, if any, go in `games/<game>/binding/extras.h`. The conformance suite
   (`core/tests/test_conformance.py`) checks each game's module (design 07, "The Python binding"). Put the game's own
   tests in `games/<game>/tests/`. Compare the rules with published results where they exist. Connect-4's
   `test_rules.py` checks position counts and solves small boards to the end. The random bot (`core/bots.py`) and the
   arena play the game at once: `python -m core.arena --game <game> --run runs/<game>-league --league random r2=random`.
3. **The bot part** (optional). For the alpha-beta search, add `cpp/game/<game>/gamebot.h` (`struct GameBot`, a
   heuristic), ending with `static_assert(GameInterface::checkBot<GameBot>(), "...")`. The binding then gives the search
   after a rebuild with `sh core/binding/build.sh <game>`. The arena's player `ab` then plays the game. A game's own
   bots and the arena's fixed opponents for it go in the optional module `games/<game>/bots.py` (design 07, "The
   pipeline").
4. **The encoding part.** Add `cpp/game/<game>/gameencoding.h` (`struct GameEncoding`), ending with
   `static_assert(GameInterface::checkEncoding<GameEncoding>(), "...")`. Connect-4's is a short example. A board
   larger than the reach of the game's moves gives `LOOKAHEAD_AREA` and `KOMI_AREA` ("The network encoding part"). A
   network's board much larger than Go's gives `SCORE_TABLE_SIDE`: the score utility's table grows as the side's 4th
   power. `tests/enclosure/testgameareas.cpp` pins the game's areas and side in any case. A game whose margins are
   much larger than Go's gives `KOMI_BRACKET_STEP` and `KOMI_BRACKET_LIMIT`, a game whose margins have no parity gives
   `KOMI_LEAD_STEP` 0, and `tests/enclosure/testkomi.cpp` pins the game's bracket, its rule and its lead's step in any
   case. Build with
   `-DGAME=<game>`, in a build folder for that game and backend: `pipeline/scripts/build_game.sh <game>` builds both
   backends and rebuilds the binding with the encoding's symmetries. Repeat the conformance suite to check them. Code of
   the game's own that uses the front (a command or a test of the search) goes outside the folder, in a file named after
   the game, and the game lists it in `cpp/game/<game>/ownfiles.txt` ("The game layer").
5. **The trainer's module.** Add `python/katago/train/games/<game>.py` with the members of `games/__init__.py` ("The
   trainer's module"), the values of the game's encoding part. `train.py -game <game>` then makes a model of the game,
   and its exported files name the game. Check the network against PyTorch: a random test network
   (`python/enclosure_nn_check.py make CHECKPOINT -game <game>`, with `-heads regret,intrinsic` for a network with
   these heads, then its export), `testnnoutputs` on positions of the game in `cpp/tests/data/` (as actions, or as
   states on any board), then `enclosure_nn_check.py compare CHECKPOINT DUMP`. The engine repository's
   `build_verify.sh` and `verify_build.sh` are Enclosure's own, so a new game runs these by hand (Connect-4's README,
   "The network"). Add the game to `GAMES` in `python/tests/test_step_waits.py`, which checks that its augmentation and
   its losses never make the trainer wait for the GPU. The file fails while a game's module is not in that list.
6. **The run.** Add the game's self-play config `cpp/configs/training/selfplay_<game>.cfg` and its analysis config
   `cpp/configs/analysis_<game>.cfg` (the load check, and the engine repository's network bot, `core/networkbot.py`,
   which plays the game's networks in its arena). Each starts from KataGo's (`selfplay1.cfg`, `analysis_example.cfg`)
   and says why on each line that differs: Connect-4's sets its board, komi 0, a draw's value, its symmetries at the
   root, and a smaller cache of evaluations in the analysis config (`nnCacheSizePowerOfTwo = 16`), since each engine
   of the gauntlet and the ratings allocates the whole cache. Then the first run, in the engine repository (its
   design 07, "The pipeline"), in WSL from its root after `. pipeline/env.sh`. Connect-4's README ("The run") gives
   each command for its run `c4a`:
   1. **The binaries and the rules module:** `bash pipeline/scripts/build_game.sh <game>` builds `katago` for the game
      with the settings of the machine's builds `builds/cuda` and `builds/eigen`, in `$ENGINES_BUILDS/<game>-cuda`
      and `<game>-eigen`, and the game's rules module, which the gauntlet imports. It is a heavy job: start it
      through the org folder's `scripts/machine run`.
   2. **The settings:** `games/<game>/runs/RUN.env`. `KATAGO_BIN` is the CUDA build, for self-play.
      `GAUNTLET_KATAGO_BIN` is the Eigen build, for the gauntlet's matches on the CPU. Start from Connect-4's
      `c4a.env`. The asynchronous setup's defaults fit any game (`python/selfplay/async_parts.sh`), so the settings
      need no shuffle sizes and no thread counts: the shuffle's row counts come from the game's row size (the
      trainer's module, `row_bytes`), at most KataGo's, and each part's thread pools stay within the run's CPUs
      (`CPUS`). A first run of a few minutes to an hour is a pilot (`PILOT=1`, as `c4a.env`): until the first export,
      self-play plays a game in flight a CPU, and the files of a network's rows, the shuffle and the trainer's wait for
      data come at shorter intervals, so that the run trains on its networks' own rows.
   3. **The overrides:** a check, or a run from a worktree with builds of its own, changes settings for one start with
      `RUN_OVERRIDES` (`pipeline/scripts/lib.sh`), and puts its run in another folder with `ENGINES_RUNS`. It needs no
      copy of the settings. `DRY_RUN=1 bash pipeline/scripts/start.sh RUN` shows the settings in force.
   4. **The start:** `bash pipeline/scripts/start.sh RUN` starts self-play, the shuffle, the export and the trainers.
      Then start self-play's watchdog and the gauntlet (`pipeline/scripts/gauntlet.sh RUN`), which rates each export.
      A short run needs a gauntlet round as short as its exports' interval (`GAUNTLET_ARGS`: c4a's round is every 10
      minutes).
   5. **The dashboard:** the live dashboard shows the runs of `$ENGINES_RUNS` with the main tree's settings and
      gauntlets. For a run from a worktree or in another folder, `bash pipeline/scripts/dashboard.sh RUN` serves the
      run's own dashboard on a free port. The Arena tab replays a league's games when the game has the module
      `games/<game>/replay.py` (`replay(game)` and `start()`, from the game's rules binding: Enclosure's and
      Blueprints') and a board in `core/dashboard.html`. A league of another game lists its games with no replay.
   6. **The stop:** stop the watchdog first. Stop the gauntlet's process group, then run `bash pipeline/scripts/stop.sh
      RUN`. Connect-4's README shows how to find the PIDs. Stop a run's own dashboard with `systemctl --user stop
      RUN-dashboard`. The last export can come after the gauntlet's last round. If that occurs, start the gauntlet again
      for one round. Find its new PID before stopping its process group. The engine repository's shared Python (`core/`)
      names no game: it finds a run's folder and its models with the run helpers of `core/runs.py`, for every game, and
      it reaches the game through lookups by the game's name. A game can add the optional module `games/<game>/bots.py`
      (its own bots, and its own player of a network). Without it, the arena plays the game's networks through
      `core/networkbot.py`. The dashboard's replay board draws only Enclosure's board, from Enclosure's
      `games/enclosure/replay.py`, so it lists another game's leagues without replays (design 07 of the engine
      repository, "The pipeline").
7. **What a new game still meets.** Read the engine repository's `docs/design/06-organization-and-game-interface.md`,
   "What a third game touches". Check the front's assumptions, the worktree setup, the machine's limits and the bot's
   clock before the first run.

The front reaches the game through the members alone (the map below), and the check of the game layer keeps it so.
So a second game's binary builds from its folder, with the front as it is.

## The map: Enclosure outside the game layer

Each reference to Enclosure outside `cpp/game/`, and each Enclosure constant in the trainer
(`python/katago/train/`), with the member that replaces it. Most callers keep the front's names (`Board`,
`BoardHistory`, `NNPos`, `NNInputs`, `SymmetryHelpers`). Only those names' definitions change. So KataGo's search keeps
its calls, and upstream releases still merge with few conflicts. The fork's tests (`cpp/tests/enclosure/`,
`cpp/tests/testenclosure*.cpp`) stay Enclosure's tests and are not in the map.

Every row is done, with these exceptions, each with its reason in its row: the OpenCL and ONNX Runtime backends and the
ONNX metadata, which wait for a machine with their toolchains (abscls-bd7), and two parts of the trainer that are not
the game's (Go's score parity vector, an option for experiments). The last sections list the assumptions of the
fork's games that stay in the front, and the names that stay.

### The front (`cpp/game/board.*`, `cpp/game/boardhistory.*`)

These files are in `cpp/game/`, outside the game layer, but they held Enclosure's code that the members replace. The
step of the rules (abscls-mkd.2) moved them onto the members and deleted their copies of the members' code: every row
is done.

| Front | Member |
|---|---|
| `Board(x, y)`, `Board::init`: 19 × 19 only, `enclosure::Position()` | Done: `new_game` (the front's error names `NAME`) |
| `x_size`, `y_size` | Done: `x_size`, `y_size`, also in `setPosition` |
| `colors` (`syncFromPosition`) | Done: `pieces` |
| `pos_hash` (`syncFromPosition`), Enclosure's tables in `Board::initHash` (the edges by owner, the invincible edges, the placed edges, the edge count, the edges left in the turn), `edgeIndex` | Done: `hash`, then `^ ZOBRIST_PLAYER_HASH[nextPla()]` as before. The tables moved to the game (`GameRules::HashTables`), which draws them at its first call. The situation hashes add the player's hash again, so the two cancel: that is the behaviour of before, and a change of it changes the keys. |
| `legalActions`, `getLegalMoveLocs`, `computeLegalActions`, `bitset<enclosure::PASS + 1>` | Done: `legal_actions`, `bitset<NUM_ACTIONS>`. The cache of the legal set stays in the front. |
| `isLegal` | Done: `is_legal` before the legal set exists, as before |
| `nextPla` | Done: `next_player` |
| `isGameOver` | Done: `terminal` |
| `isEmpty` | Done: `moves_played(p) == 0` |
| `playMoveAssumeLegal`, `playMoveRecorded`, `undo`, `MoveRecord::before` | Done: `play`, and a copy of `Position` |
| `getScore` | Done: `score` |
| `calculateArea`, `calculateIndependentLifeArea` | Done: `area` |
| `setPosition(enclosure::Position)` | Done: `setPosition(GameRules::Position)` |
| `MOVE_LOC_BASE`, `NUM_MOVE_LOCS`, `moveLocOfAction`, `actionOfMoveLoc` | Done: they stay in the front. A move `Loc` is `MOVE_LOC_BASE` + action, with `NUM_MOVE_LOCS = MOVE_LOC_BASE + PASS_ACTION` and pass from `PASS_ACTION`. |
| `scoreUnit()` | Done: `SCORE_UNIT` |
| `TIME_SCALE`, `GAME_LENGTH_AREA` | Done: `GAME_LENGTH / GO_GAME_LENGTH` (`GO_GAME_LENGTH` stays: it is Go's) |
| `printBoard` (the position's fields) | Done: `moves_played`, `turn_moves_left` and `score`, so that its lines (GTP's `showboard`, the logs) stay as they were. `position_text` would change them. |
| `Location::toString`, `tryOfString` (moves in letters A-S, with I) | Done: the protocol's move text and its parser (optional, `protocolText`, `parseProtocolText`), which Enclosure fills with this form. The front keeps `pass` and `null`. |
| `BoardHistory::endAndScoreGameNow` (margin from `getScore`) | Done: `score`, and `game_end` in a game that gives it |
| `BoardHistory` `historyHash` (in `getSituationRulesAndKoHash`) | Done: `input_hash` |
| `COMPILE_MAX_BOARD_LEN` (default 19) | Done: `MAX_BOARD_LEN`, unless the build asks for more (`USE_BIGGER_BOARDS_EXPENSIVE`) |

### The search, self-play and the engines (the rules)

The step of the rules (abscls-mkd.2) did this section. The search, self-play, GTP and the analysis engine name no
game's namespace. Where a row keeps a front name (`Board::GAME_LENGTH_AREA`, `NNPos::SCORE_SCALE`), the name's
definition reads the member.

| File | Reference | Member |
|---|---|---|
| `command/analysis.cpp` | The query field `enclosurePosition`: `enclosure::Position`'s fields, read with `enclosure::SIZE`, `MAX_MOVES`, `HISTORY_TURNS` and `make_edge`, then `Board::setPosition` | Done: the generic field `position`, read by `parse_position`. The history stays outside the one-line position (design 04). `enclosurePosition` stays through the game's own position field (optional, `QUERY_POSITION_FIELD`): the move server sends it. Its parser is an Enclosure extra (`game/enclosure/queryposition.h`). |
| `command/analysis.cpp` | `Board::NUM_MOVE_LOCS` (`avoidMoveUntilByLoc`) | Done: front (stays) |
| `command/enclosureprotocol.cpp`, `.h` | Enclosure's engine protocol (design 04): `notation::move_name`, `parse_move`, `position_string` and `parse_position`, `position_check::check`, the `enclosed_area` polygons (the describe action), `snap(scores)` (the outcome), `board.pos.legal_actions` and `terminal`, `enclosure::SIZE` (the board's and the network's size) | Done: `action_text`, `parse_action`, `position_text`, `parse_position`, `legal_actions`, `terminal`, `play`, `next_player`, `turn_moves_left`, `moves_played`, `score`, `x_size`, `MAX_BOARD_LEN`. Enclosure's own parts stay: the history planes' edges, the describe action (edges, nodes, regions), the cut edge, the outcome's text and the position check. |
| `command/enclosureengine.cpp` | The command `enclosure-engine`, `configs/analysis_enclosure.cfg` | Names (see "Names that stay") |
| `command/gtp.cpp` | `setEnclosureStart(enclosure::Position)`, `board.setPosition` | Done: `setStart(GameRules::Position)`, a start that `parse_position` reads |
| `command/gtp.cpp` | `board.pos.terminal`, `enclosureTurnError` (the player to move comes from the position) | Done: `terminal` (`Board::isGameOver`), `next_player`, in `BoardHistory::turnError` |
| `command/gtp.cpp` | `Board::GAME_LENGTH_AREA` (resignation), `NNPos::SCORE_SCALE` (the resignation bounds) | Done: `GAME_LENGTH` (through `Board`), `SCORE_SCALE` (through `NNPos`, abscls-mkd.4) |
| `command/gtpsession.h` | `setStart(enclosure::Position)` | Done: `GameRules::Position` |
| `search/timecontrols.cpp` | `GAME_LENGTH_AREA`, `board.pos.move_count`, `board.pos.moves_left == 2` | Done: `GAME_LENGTH`, `moves_played`, `turn_moves_left(p) > 1` |
| `search/localpattern.cpp`, `.h` | The pattern hash: Zobrist keys for each edge (`2 × enclosure::PASS`) and invincible edge, `Board::edgeIndex`, the move's source point (`actionOfMoveLoc / NOFF`, `enclosure::SIZE`), `board.pos.edges`, `invincible`, `contains` | Done: the move's point from `action_point`. The window's content: the position near a point (optional, `localHash`), which Enclosure fills with this edge hash, with its keys drawn as before. Without it: a hash of `pieces` in the window. |
| `search/search.cpp`, `search.h`, `searchhelpers.cpp`, `searchexplorehelpers.cpp`, `searchresults.cpp`, `patternbonustable.cpp`, `subtreevaluebiastable.cpp` | `Board::NUM_MOVE_LOCS`, `MOVE_LOC_BASE` | Done: front (stays) |
| `search/subtreevaluebiastable.cpp` | The window of 7 × 7, so that it covers a whole edge (KataGo's is 5 × 5) | Done: `LOCAL_WINDOW` (optional, given with the position near a point, through `localWindow`) |
| `search/search.cpp`, `searchhelpers.cpp`, `searchresults.cpp`, `reportedsearchvalues.cpp` | `rootBoard.scoreUnit()` | Done: `SCORE_UNIT` (through `Board::scoreUnit`) |
| `search/searchhelpers.cpp` | `Board::GAME_LENGTH_AREA` (the half-lives of `interpolateEarly`) | Done: `GAME_LENGTH` |
| `program/play.cpp` | `Board::GAME_LENGTH_AREA` (the earliest resignation, early forks) | Done: `GAME_LENGTH` |
| `program/play.cpp` | `NNPos::SCORE_SCALE` (the bounds of the komi spreads) | Done: `SCORE_SCALE` (through `NNPos`, abscls-mkd.4) |
| `program/play.cpp` | `endAndScoreGameNow(board, finalOwnership)`, `calculateArea` (final full area) | Done: `area` |
| `program/playutils.cpp` | `NNPos::SCORE_SCALE`, `SCORE_TARGET_CAP` (score steps and caps), `Board::GAME_LENGTH_AREA` (the opening moves), `Board::NUM_MOVE_LOCS` | Done: `SCORE_SCALE` and the cap (through `NNPos`, abscls-mkd.4), `GAME_LENGTH`, front |
| `command/evalsgf.cpp`, `command/writetrainingdata.cpp`, `program/playutils.cpp` | `endAndScoreGameNow(board, area)`, `calculateArea` | Done: `area` |
| `search/search.cpp` | `rootBoard.calculateArea` (the root's safe area) | Done: `area` |

### The network inputs, the symmetries and the training rows

The step of the inputs and the rows (abscls-mkd.3) did this section. The network inputs, the symmetries and the
training-row writer name no game's namespace.

| File | Reference | Member |
|---|---|---|
| `neuralnet/nninputs.h` | `#include "../game/enclosure/features.h"` | Done (abscls-mkd.4, for `NNPos`): `game/chosengame.h` |
| `neuralnet/nninputs.h` | `V8_EDGE_PLANES_START`, `V8_FEATURE_PLANES_START`, `NUM_FEATURES_SPATIAL_V8` (`4 * enclosure::NOFF + enclosure::FEATURE_PLANES`), `NUM_FEATURES_GLOBAL_V8`/`V9` (`enclosure::SCALARS`) | Done: `1 + NUM_SPATIAL_INPUTS`, `NUM_GLOBAL_INPUTS` (+ 2 in V9). The two plane starts are Enclosure's (its tests keep them). |
| `neuralnet/nninputs.h` | `NUM_SPATIAL_ELTS_V8` (`enclosure::SIZE`) | Done: `NNPos::MAX_BOARD_AREA` (`MAX_BOARD_LEN`) |
| `neuralnet/nninputs.h`, `.cpp` | `SymmetryHelpers::getSymEdge`, `getSymPosition`, `getSymBoard` | Done: `sym_position`, and `SymActionMap` over the legal set (`getSymBoard` maps it). `getSymEdge` and `getSymPosition` are deleted. |
| `neuralnet/nninputs.h`, `.cpp` | `SymmetryHelpers::getSymAction`, `SymActionMap` (its `node[enclosure::SIZE][...]`), `getSymMoveLoc`, `getSymMoveLocs` | Done: `SymActionMap` (the front's derives from the game's, built from a `Board`). `getSymAction` is deleted. `getSymMoveLoc` takes the board that the move is played on, as `getSymLoc` does. A move that is not legal there has no image (`getSymMoveLocs` gives the null move). |
| `neuralnet/nninputs.h` | `SymmetryHelpers::NUM_SYMMETRIES` (the first N symmetries) | Done: `SYMMETRIES` (a set, so that a game may allow symmetry 2 without 1), through `SymmetryHelpers::ALLOWED` (their list), `NUM_ALLOWED_SYMMETRIES` and `isAllowed`. `NUM_SYMMETRIES` stays KataGo's 8. |
| `neuralnet/nninputs.cpp` | `fillRowV8Entries`: `board.pos.observation`, `enclosure::feature_planes`, `PLANES`, `NOFF`, `OFFS`, `OFF_INDEX`, `PER_PLAYER`, `MAX_OBS_IDX`, `SCALARS`, the komi's score input (`18 * 18 * 61`), `maxHistory <= 0` | Done: `spatial_inputs`, `global_inputs` (`options.symmetry`, `options.komi`, `options.history`). The on-board plane stays the front's. |
| `neuralnet/nninputs.cpp` | `getSymXY` (`enclosure::SIZE`) | Done: deleted. The game maps its points (`GameInterface::symPoint`). |
| `neuralnet/nninputs.cpp` | `markDuplicateMoveLocs`: the image's edges, invincible and placed edges against the position's | Done: `hash(sym_position(p, s)) == hash(p)`, for the allowed symmetries |
| `neuralnet/nninputs.cpp`, `nneval.cpp` | `game/enclosure/bitscan.h` (`bitsFirst`, `bitsNext` over the legal set) | Done (abscls-mkd.4, for the evaluator's gather): `core/bitscan.h`, a helper that reads a bitset, not the game |
| `neuralnet/nninputs.cpp` | `Board::playerOfIndex(board.pos.player)`, `assert(nnXLen == enclosure::SIZE)` | Done: `next_player` (`Board::nextPla`), `NNPos::MAX_BOARD_LEN` |
| `neuralnet/nneval.cpp` | `enclosureInputs` (input versions 8 and 9), `board.pos.terminal`, `SymmetryHelpers::SymActionMap` | Done: `gameInputs` (versions 8 and 9 are the game's), `terminal` (`Board::isGameOver`), `SymActionMap`. The random symmetry (from the cache key, at random, the server's) and the root's sample of symmetries (`averageMultipleSymmetries`) draw an allowed one. |
| `program/setup.cpp`, `playutils.cpp`, `command/gtp.cpp` | `nnForcedSymmetry` and `rootNumSymmetriesToSample` up to 8, `getFullSymmetryNNOutput` and GTP's raw network outputs (`kata-raw-nn`) at all 8 | Done: the allowed symmetries (`isAllowed`, `NUM_ALLOWED_SYMMETRIES`) |
| `dataio/trainingwrite.cpp` | The future occupancy (C0) and the income (C5-6): `enclosure::enclosed_area` at each turn end | Done: `TARGETS`, and `training_targets`, which Enclosure fills with this code |
| `dataio/trainingwrite.cpp` | The edges that get cut (C1: `Edge`, `igcd`, `contains`), the region occupancy 4 rounds later (C4) | Done: the same. KataGo's Go scoring of C4 (`finalWhiteScoring`) is no game's target and is deleted. |
| `dataio/trainingwrite.cpp` | The future nodes (C2-3) and the next mover's nodes (C7): `colors`, `Board::playerOfIndex(nextBoard.pos.player)` | Done: `pieces` (`Board::colors`), `next_player` (`Board::nextPla`), for a game whose `TARGETS` have them |
| `dataio/trainingwrite.cpp` | `enclosure::SIZE`, `N_POINTS`, `Board::indexOfPlayer` | Done: `x_size`, `y_size` (the row's board), and the row's player to move as the game's `mover` |
| `dataio/trainingwrite.cpp` | `NNPos::SCORE_SCALE` (score bins, the q-value score's storage), `SCORE_TARGET_CAP` | Done: `SCORE_SCALE` (through `NNPos`, abscls-mkd.4) |
| `dataio/trainingwrite.h` | The row format's comments (C5-7, C68, C69, C75) | Done: `TARGETS`, with Enclosure's meaning beside each slot |
| `game/rules.h`, `command/analysis.cpp` | The komi range, `±5052` (`(361 + 60) * 12`), and the analysis engine's message | Done: `(MAX_BOARD_LEN² + 60) * SCORE_SCALE`, the score target cap (`playutils.cpp` checks it against `NNPos::SCORE_TARGET_CAP`). `rules.h` includes both parts, after `rules.cpp`'s check of the rules part. |
| `cpp/game/boardhistory.cpp` | `historyHash` | Done (the step of the rules): `input_hash` |

### The policy layout and the backends

Done (abscls-mkd.4). `NNPos` takes the network's board, the policy's channels and size, and the score scale from the
game. The evaluator, the model description and the backends name no game. An action is its policy index (see
"Conventions"), so none of them needs `action_point` or `point_action`.

| File | Reference | Member |
|---|---|---|
| `neuralnet/nninputs.h` | `NNPos::NUM_OFFSETS = enclosure::NOFF`, `MAX_NN_POLICY_SIZE` (`static_assert == enclosure::PASS + 1`), `locToPos` and `posToLoc` (`assert(... == enclosure::SIZE)`, the action as the policy index) | Done: `NNPos::POLICY_CHANNELS`, `MAX_NN_POLICY_SIZE = NUM_ACTIONS`, and `NNPos::MAX_BOARD_LEN = MAX_BOARD_LEN` (the network's board, which can be smaller than the build's `Board::MAX_LEN`). `locToPos` and `posToLoc` assert that the network is the largest board. |
| `neuralnet/nninputs.h` | `NNPos::SCORE_SCALE = 12.0`, `SCORE_TARGET_CAP` | Done: `SCORE_SCALE`. The cap comes from the game's largest board. |
| `neuralnet/desc.cpp`, `.h` | `NNPos::NUM_OFFSETS` (the policy convolution's channels per output) | Done: `NNPos::POLICY_CHANNELS` |
| `neuralnet/cudaandrocmbackend.inc` | `NNPos::NUM_OFFSETS` (15 places), and the policy gather's `static_assert(enclosure::PASS < (1 << 15))` and `testAssert(a <= enclosure::PASS)` | Done: `NNPos::POLICY_CHANNELS`, and the gather's checks on `MAX_NN_POLICY_SIZE` |
| `neuralnet/eigenbackend.cpp`, `trtbackend.cpp`, `onnxmodelbuilder.cpp` | `NNPos::NUM_OFFSETS` | Done: `NNPos::POLICY_CHANNELS` (and in the WebAssembly module's `evaluator.cpp` and `jsbackend.cpp`) |
| `neuralnet/nneval.cpp` | `enclosure::PASS` (the policy gather, the legal mask, `policySize == PASS + 1`), `board.legalActions()` | Done: `NNPos::PASS_POS` (`PASS_ACTION`), the front's legal set read by policy index. The evaluator refuses a network board other than the largest board when it starts. |
| `neuralnet/openclbackend.cpp`, `onnxbackend.cpp`, `cudaandrocmhelpers.*`, `modelversion.*`, `onnxmodelbuilder.h` | Comments: the policy channels, the input versions | Done for `cudaandrocmhelpers.h`. Not done for `openclbackend.cpp` and `onnxbackend.cpp`: they never took the fork's policy. They copy one policy channel per point, size their buffers for it, and apply the symmetry themselves. Neither builds on the training machine, so their change waits for a machine with their toolchains (abscls-bd7). The input versions: done (`modelversion.*` say that versions 8 and 9 are the game's inputs, abscls-mkd.3). The model's game: in the model file's header since the trainer's step ("The model file's game"). The ONNX metadata does not carry it yet (abscls-bd7). |

### The trainer (`python/katago/train/`)

Done (abscls-mkd.5). The trainer reads a game's facts from the game's module ("The trainer's module"), and a model
file names its game ("The model file's game"). The model and data code hold no Enclosure constant.

| Constant | Where | Member |
|---|---|---|
| `NUM_OFFSETS = 48`, `policy_len(pos_len)` | `model_pytorch.py` (the policy convolution and its reshape), `metrics_pytorch.py` (`policy_len`, the soft-policy mask), `enclosure_symmetry.py` | Done: `POLICY_CHANNELS`, and `policy_len(pos_len, policy_channels)`. `enclosure_symmetry.py` is now Enclosure's module, `games/enclosure.py`. |
| `SCORE_BIN_WIDTH`, `SCORE_SCALE = 12.0` | `model_pytorch.py` (the score bins, the output multipliers), `metrics_pytorch.py` (the Huber deltas, the loss weights, the q-value score's storage `60 / SCORE_SCALE`) | Done: `SCORE_SCALE`, also the bins' width |
| `TIME_SCALE = 120 / 328` | `model_pytorch.py`, `metrics_pytorch.py` (the variance-time Huber delta) | Done: `GAME_LENGTH / GO_GAME_LENGTH` (`GO_GAME_LENGTH` = 328 stays: it is Go's) |
| 215 spatial inputs, 5 or 7 global inputs | `modelconfigs.get_num_bin_input_features`, `get_num_global_input_features` | Done: `1 + NUM_SPATIAL_INPUTS`, `NUM_GLOBAL_INPUTS` (+ 2 in V9, `PLAYOUT_GLOBAL_INPUTS`) |
| `ENCLOSURE_HISTORY_PLANES_START = 211`, `ENCLOSURE_NUM_HISTORY_PLANES = 4` | `data_processing_pytorch.apply_history_dropout` | Done: `1 + HISTORY_PLANE`, `NUM_HISTORY_PLANES` (the network's planes count the on-board plane) |
| `enclosure_symmetry` (`SIZE`, `NUM_OFFSETS`, `OFFSETS`, the edge planes' anchors, `NUM_SYMMETRIES = 8`) | `data_processing_pytorch.py` (the augmentation) | Done: `SYMMETRIES`, and the module's `apply_symmetry_inputs`, `apply_symmetry_policy_targets` and `apply_symmetry_policy` |
| `VALUE_TARGETS_NCHW_CHANNELS = 8`, the targets in C1, C4, C5-6, C7 and their flags C68, C69, C75 | `data_processing_pytorch.py`, `metrics_pytorch.py` | Done: `TARGETS` leaves out C0 for a game without `TARGET_OWNERSHIP`, and the rows' weights and flags leave out the other slots. The 8 slots and the flags are the rows' format, which every game shares. |
| The storage × 120 of C0, C4 and C5-6 | `metrics_pytorch.py` | Done: the rows' storage for every game (`TargetValues::STORAGE_SCALE`) |
| The future-position head's 4 outputs: KataGo's 2, then the income logits | `model_pytorch.py` (`conv_futurepos`), `metrics_pytorch.py` | Done: every game has the 4 outputs. The last 2 train only with `TARGET_INCOME`. |
| The score parity vector, kept at zero (Go's komi parity) | `model_pytorch.py` | None: Go's. A game whose last global input is komi would need KataGo's. |
| `load_model(..., pos_len=19)` | `load_model.py` | Done: `MAX_BOARD_LEN` |
| `ENCLOSURE_ZERO_INPUT_CHANNELS` | `data_processing_pytorch.py` | None: an option for experiments (a name) |

The RGSC heads and their targets (`model_pytorch.py`, `metrics_pytorch.py`, `cpp/program/rgsc.h`) come from the
search, not from the game. They are not in the map. What the game chooses is how RGSC's buffer keeps its states: moves
from the empty board, or the game's state texts (`state_text`, an optional member of the rules part).

Two files beside the trainer also held Enclosure's facts:

- `python/export_model_pytorch.py`: the export of the policy convolution (`NUM_OFFSETS` channels for each output), and
  the V9 inputs (7 global inputs) in the model version. Done: the policy head's channels, the game's inputs, and the
  game in the model file. `-game` names the game of a random-initialized model.
- `python/shuffle.py`: the rows' C5-7 channels, V9's 7 global inputs and V12's planes (`pad_inputs_to_widest`,
  `pad_planes_to_widest`). No change: these are the rows' format, which every game shares, and the padding takes the
  widest file's width. The planes pad only for a pair on `PLANE_PADS`, which names the game and its inputs versions,
  keyed by the counts that a file shows (planes, global inputs): no other game's rows have those counts, so the
  shuffle needs no game argument. Any other mix of counts of planes stops the shuffle (abscls-l4qm). A game that
  changes its planes in another way, as Tak did at 59 planes (36 before, with the same 21 global inputs), keeps its
  older rows out of its run's window: it deletes them, or lists them for the shuffle's `-exclude`.

### The training scripts (`python/selfplay/`)

Done (abscls-mkd.7). The asynchronous setup runs a run of any game. The engine repository's pipeline gives it the
run's game (`GAME`) from the run's settings, `games/GAME/runs/RUN.env` (design 07 of the engine repository, "The
pipeline").

| File | Reference | Now |
|---|---|---|
| `enclosure_async.sh` | Enclosure's asynchronous setup: `configs/training/selfplay_enclosure.cfg`, the load check's `configs/analysis_enclosure.cfg`, the binary's default `builds/cuda/katago` of the engine repository's work space | Done: `async_start.sh`, for the game `GAME`: `selfplay_GAME.cfg` (`SELFPLAY_CONFIG`), `analysis_GAME.cfg` (`ANALYSIS_CONFIG`), and `KATAGO_BIN`, which the caller sets. It refuses a binary of another game, a game without a self-play config and a game without a trainer's module, before it makes a folder. Done (abscls-mkd.14): `analysis_connect4.cfg` is Connect-4's load check. |
| `async_start.sh` (the levers' defaults) | The shuffle's row counts were Enclosure's (2,900 and 3,300 rows, for its rows of 186 KB), and no thread pool had a default, so each Python part and Eigen's self-play took the machine's cores. A run of another game copied KataGo's counts and the thread settings into its settings (abscls-mkd.14). | Done (abscls-mkd.19): `async_parts.sh` (`run_defaults`, `game_defaults`) gives every lever its default, for any game. The shuffle's counts are KataGo's for the same bytes of the game's rows, at most KataGo's: the trainer's module gives the row's bytes (`row_bytes`). When the run has fewer CPUs than the machine, Eigen's self-play takes a network thread a CPU of the run, and each Python part one torch thread. A pilot (`PILOT=1`, `pilot_selfplay.sh`) is a short run. The engine repository's dry run of a start prints the levers in force (its design 07, "The pipeline"). |
| `enclosure_async_stop.sh`, `enclosure_parts.sh` | The parts' stop, the trainers and the parts' limits | Done: `async_stop.sh`, `async_parts.sh`. They held no game's code, and the limits' defaults are the same. |
| `train.sh` | `-pos-len 19` | Done: `-pos-len` from `POS_LEN`, which `async_start.sh` sets to the game's `MAX_BOARD_LEN` (the trainer's module). Upstream's 19 without it. `async_start.sh` gives every trainer `-game GAME`. |
| `main.cpp` (`katago version`) | The binary's game was not visible from outside | Done: the line `Game: NAME` (`GameRules::NAME`), which `async_start.sh` checks against the run's game |
| `enclosure_loop.sh` | v2a's synchronous loop, retired on 2026-10-05 | Stays Enclosure's (the engine repository's `games/enclosure/runs/ownscripts.txt`) |

### The last references (the contract step)

The last step of design 07's order of the work (expand, migrate, contract) is the contract step (abscls-mkd.8). It did
this section and added the check of the game layer. It also decided the three
assumptions of Enclosure in the search that the step of the rules left, and the action's formula, written out in 12
places of Enclosure's code.

| File | Reference | Member |
|---|---|---|
| `command/enclosureprotocol.cpp`, `.h`, `command/enclosureengine.cpp` | Enclosure's engine protocol and its command `enclosure-engine`, built into every `katago` binary | Done: Enclosure's own files (`game/enclosure/ownfiles.txt`), in Enclosure's binary only. `enclosure-engine` is a `MainCmds::GameCommand`. |
| `tests/testenclosuresearch.cpp`, `command/runtests.cpp`, `tests/tests.h` | Enclosure's search tests (its edges, `enclosure::`) and their command `runenclosuretests` | Done: Enclosure's own file, which now holds the command (a `GameCommand`). `runtests.cpp` and `tests.h` no longer name them. |
| `main.cpp`, `main.h` | `MainCmds::enclosureEngine`, `runenclosuretests` | Done: the game's own commands, which register themselves (`MainCmds::GameCommand`). `main.cpp` dispatches them and lists them in its help. |
| `tests/testenclosurenn.cpp` | Enclosure's board, 19: the network's board, the ownership's 361 points, the rows' board | Done: `NNPos::MAX_BOARD_LEN`, so `runenclosurenntests` and `runenclosurerowtests` work for any game |
| `search/timecontrols.cpp` | `increment / 2`: an edge counts half the increment, which comes once a turn of two edges. The first edge of a turn takes at most half the time left. | Done: `increment / TURN_MOVES` (optional, `turnMoves`: 1 by default, Enclosure's 2), and at most the time left divided by `turn_moves_left` |
| `game/boardhistory.cpp` | `isLegalTolerant`: a pass at any time, as Enclosure's timeout pass | Done: what the game's `replay_tolerates` accepts beside the legal moves (optional, `replayTolerates`: nothing by default, Enclosure's pass). Without it a replay plays the legal moves only, so Connect-4's GTP and analysis engine refuse a pass. |
| `game/board.*`, `command/gtp.cpp`, `tests/tests.h` | `Board::DEFAULT_LEN`: the default board is square, 19 or the largest board | Done: `Board::DEFAULT_X_SIZE`, `DEFAULT_Y_SIZE`, the game's standard board (optional `STANDARD_X_SIZE`, `STANDARD_Y_SIZE`: the largest board by default, Connect-4's 7 × 6). The Python binding's `Position()` starts on it too, so Connect-4 needs no extras. |
| `game/enclosure/engine.h`, `features.h`, `notation.h`, `gamerules.h`, `gameencoding.h`, Enclosure's tests and binding extras | The action's formula, `(y * SIZE + x) * NOFF + k` and its inverse | Done: one copy, `action_at` and `action_source` (`engine.h`), which `point_action` and `action_point` call, and `action_between` for the edge between two points. The turn's two edges are one constant, `TURN_EDGES`. |

### Assumptions that stay in the front and the search

These do not name a game, but they restrict the games that the front supports. A game that needs these features must
first adapt their callers:

- `Board::simpleRepetitionBoundGt` and `KoHashTable`: a position never recurs (Enclosure's edge count only rises), so
  the graph search merges transposed turns. A game whose positions can recur needs KataGo's repetition handling.
  Connect-4's positions do not recur either (a disc stays).
- A move as a point: the opening books (`book/book.cpp`, `command/genbook.cpp`) and the moves of a start position
  (`command/startposes.cpp`) map a move with `getSymLoc`, as Go's moves are points. A game's move is a move `Loc`
  (`MOVE_LOC_BASE` plus the action), so a game that uses them needs the game's images of moves there
  (`getSymMoveLoc`). They use the allowed symmetries only ("The second game's build", below). `dataio/sgf.cpp`
  transposes a Go handicap on a 19 × 19 board, which no game of the fork reaches.

### The second game's build (abscls-mkd.13)

Connect-4's binary showed four assumptions of the front that Enclosure's boards and policy hide. Each is done, and
Enclosure's outputs do not change:

| File | Assumption | Change |
|---|---|---|
| `search/searchnode.h` | A node's children are in three arrays of 8, 56 and the policy's size less 64 (`SearchChildrenSizes`). A policy smaller than 64 (Connect-4: 50) gives a negative size. | Done: the third size is at least the second, so a game with fewer moves never grows to it. |
| `program/setup.cpp`, `command/gtp.cpp` | A command sizes the network by the boards that it plays (self-play's, a match's, GTP's), and asks for that size exactly (`requireExactNNLen`). Connect-4's board, 7 × 6, is smaller than its network's, and the evaluator refuses a network board other than the game's largest. | Done: a board up to the game's largest gets the largest board, and only a board that fills it asks for the exact size. GTP keeps the game's standard board as its default board, and makes its network again only when the board changes that. |
| `tests/testenclosurenn.cpp`, `tests/enclosure/testnnoutputs.cpp` | The positions' board fills the network's. | Done: the exact size only when the standard board fills the network's board. |
| `search/patternbonustable.cpp`, `search/searchresults.cpp`, `book/book.cpp`, `command/genbook.cpp`, `command/startposes.cpp` | All 8 symmetries, where a feature that Enclosure does not use loops over them. `getSymBoard` asserts that its symmetry is allowed. | Done: the allowed symmetries (`SymmetryHelpers::ALLOWED`): the pattern bonus and the avoided patterns (with the move's image from `getSymMoveLoc`, as the table's keys are moves), the analysis engine's `symHash`, the book's hash, its choice of a node's symmetry and its sampled positions (`genbook`'s random symmetry and its mean over the symmetries), and the random symmetry of a start position. With all 8 allowed, the loops are the same. |

### Names that stay

These name Enclosure but hold no game code. Each stays, for its reason:

- The query field `enclosurePosition`: the protocol, which the live move server sends. The analysis engine reads it
  through the game's own query field (`QUERY_POSITION_FIELD`), so the engine names no game.
- The commands `enclosure-engine` and `runenclosuretests`, and `configs/*_enclosure.cfg`: Enclosure's own commands and
  settings. Only Enclosure's binary has the commands.
- The commands `runenclosurerowtests` and `runenclosurenntests` (`main.cpp`, `main.h`, `command/runtests.cpp`, and
  their functions `Tests::runEnclosureRowTests`, `runEnclosureNNTests`): generic code with Enclosure's name.
  `build_verify.sh` runs them on the production binary too, which knows these names only, and the engine
  repository's tools call them, Connect-4's checks too (`games/connect4/tests/test_network.py`). A generic name,
  with the old one as an alias, is later work.
- The network check against PyTorch, `python/enclosure_nn_check.py` and `tests/enclosure/testnnoutputs.cpp`: generic
  code with Enclosure's name. `verify_build.sh` calls them by these names, and the WebAssembly build includes
  `testnnoutputs.cpp` by its path.
- The options of the fork's speed work: `ENCLOSURE_FUSED_CONV`, `ENCLOSURE_FUSED_TRUNK`, `ENCLOSURE_FP8_TRUNK`,
  `ENCLOSURE_FP8_CALIBRATION` (`cudaandrocmbackend.inc`),
  `ENCLOSURE_EIGEN_SIMD`, `ENCLOSURE_WINOGRAD_NV`, `ENCLOSURE_WINOGRAD_NT`, `ENCLOSURE_DIRECT_CONV`,
  `ENCLOSURE_EVAL_RAW` (`eigenbackend.cpp`), `ENCLOSURE_COOP_THREADS` (`nneval.*`), `ENCLOSURE_NO_POLICY_GATHER`
  (`nneval.cpp`). The build scripts and the runs' settings set them. A rename needs the old names as fallbacks, as the pipeline's renames have
  (`ENGINES_*`, with `ENCLOSURE_*` and `V2*` as fallbacks).

### Changes of the fork that are already generic

These files mention Enclosure in comments only. Their code asks the position (the player to move, the end) through the
front, or scales a constant through a front name in the tables above: `command/dumponnx.cpp`, `evalsgf.cpp`,
`genbook.cpp`, `selfplay.cpp`, `writetrainingdata.cpp`, `core/os.h`, `core/threadaffinity.h`, `dataio/sgf.h`,
`neuralnet/cudaandrocmhelpers.*`, `program/play.h`, `rgsc.h`, `selfplaymanager.cpp`, `setup.cpp`,
`search/analysisdata.cpp`, `asyncbot.*`, `searchnnhelpers.cpp`, `searchupdatehelpers.cpp`.
