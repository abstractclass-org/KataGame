#ifndef GAME_GAMEINTERFACE_H_
#define GAME_GAMEINTERFACE_H_

/*
 * The game interface: what each game in KataGame supplies (GAMES.md).
 *
 * A game is a folder game/<name>/ with two structs in its namespace:
 * - GameRules, the rules part: the position, the actions, play, the end, the result, the hash and the notation. The
 *   Python binding builds against this part alone.
 * - GameEncoding, the network encoding part: the network's inputs, the policy layout, the symmetries, the training
 *   targets that the game writes, and the scales of the score and of a game's length for KataGo's constants.
 * The build chooses one game (game/chosenrules.h, game/chosengame.h). KataGo's Board and BoardHistory stay the front
 * that the search calls, and they reach the game through these members only. All members are static: the compiler
 * sees the same code as in a build for that one game.
 *
 * checkRules<R>() and checkEncoding<E>() are the static assertions. Each game's header calls the one for its part,
 * so a game that lacks a member fails to compile, and the message names the member. The rules part's check does not
 * need the encoding part.
 *
 * Conventions:
 * - Players are 0 (the first player, KataGo's Black) and 1 (the second, KataGo's White).
 * - An action is an int from 0 to NUM_ACTIONS - 1. Pass is the last, PASS_ACTION. Every game has it, and a game whose
 *   rules have no pass never lists it as legal. Actions are numbered on the largest board (MAX_BOARD_LEN), so an
 *   action keeps its number on every board size. An action is its policy index (point_action), so NUM_ACTIONS is
 *   MAX_BOARD_LEN * MAX_BOARD_LEN * POLICY_CHANNELS + 1. The network's board is the largest board.
 * - A point is (x, y), with 0 <= x < x_size and 0 <= y < y_size, and y = 0 at the bottom (row 1 in the notation).
 * - Symmetries are KataGo's 8 (bit 0x2 flips x, bit 0x1 flips y, bit 0x4 then transposes): symPoint below.
 * - No member throws: the WebAssembly build has no exceptions. A parser returns false or -1 and says why.
 *
 * The rules part (struct R):
 *   NAME                    const char*: the game's name, as the build option and the folder give it.
 *   Position                a copyable value: the whole state that the rules read.
 *   MAX_BOARD_LEN           int: the longest side of the game's boards. The front will take the build's largest board
 *                           (COMPILE_MAX_BOARD_LEN) from it.
 *   NUM_ACTIONS             int: the number of actions, pass included.
 *   PASS_ACTION             int: pass, NUM_ACTIONS - 1.
 *   new_game(xSize, ySize, position)
 *                           bool: sets the start position on a board of that size, or returns false when the game
 *                           is not played on it.
 *   x_size(p), y_size(p)    int: the board's size.
 *   next_player(p)          int: the player to move, from the position (a turn can have several moves). Self-play's
 *                           cheapSearchPerTurn reads one player's actions in a row as one turn, so it requires that
 *                           no player has two turns in a row (testcheapsearch checks it for the build's game).
 *   turn_moves_left(p)      int: the moves left in the mover's turn, this one included (1 in a game that alternates).
 *   moves_played(p)         int: the moves played since the start, a measure of the game's progress.
 *   terminal(p)             bool: whether the game is over.
 *   legal_actions(p, out)   void: the legal actions in ascending order (std::vector<int>), none when terminal.
 *   is_legal(p, action)     bool: whether one action is legal (false for a number out of range).
 *   play(p, action)         void: plays a legal action (legality is not checked).
 *   result(p)               float: at the end, the first player's return: 1 a win, 0 a draw, -1 a loss.
 *   score(p, player)        double: the player's points, in the game's units, final at the end. KataGo's margin is
 *                           score(p, 1) - score(p, 0) (White's minus Black's), plus the rules' komi.
 *   hash(p)                 Hash128: a hash of the whole position, the player to move included, so that equal hashes
 *                           mean equal positions. The front also mixes in KataGo's hash of the player to move.
 *   pieces(p, owner)        void: owner[y * x_size + x] is the player whose piece is on the point, or -1 (int8_t).
 *                           KataGo's colors, ownership display and future-position targets read it.
 *   area(p, owner)          void: owner[y * x_size + x] is the player who owns the point now, or -1 (int8_t): KataGo's
 *                           area, which gives the final ownership at the end of a game.
 *   action_text(action)     std::string: the action in the game's notation (docs/design/04-notation-and-protocol.md).
 *   parse_action(p, text, why)
 *                           int: the legal action of p that text names, or -1 with the reason in *why (if not
 *                           null).
 *   position_text(p)        std::string: the one-line position.
 *   parse_position(text, p, why)
 *                           bool: sets p from a one-line position, or returns false with the reason in why.
 *
 * Optional members of the rules part. A game may leave each out: the front calls the helper below, which calls the
 * game's member when the game has it and gives the default when it does not.
 *   protocol_text(action), parse_protocol_text(text, action)
 *                           std::string, bool: an action other than pass as the engine protocol (GTP, the analysis
 *                           engine) writes and reads it. The parser reads text as it comes (trimmed, in any case),
 *                           does not check legality, and returns false for text that names no action. The front reads
 *                           and writes pass ("pass"). A game gives both or neither. Default: action_text, and the
 *                           action whose action_text is text, ignoring case (protocolText, parseProtocolText).
 *   NUM_LOCAL_KEYS, LOCAL_WINDOW, local_hash(p, cx, cy, xRadius, yRadius, flipPlayers, keys)
 *                           int, int, Hash128: the position near the point (cx, cy), in the window of the points (x, y)
 *                           with |x - cx| <= xRadius and |y - cy| <= yRadius: the local pattern hash of the search
 *                           (the subtree value bias, the pattern bonus). keys holds the NUM_LOCAL_KEYS random keys
 *                           that the front draws for the game. flipPlayers swaps the two players. LOCAL_WINDOW is the
 *                           side of the subtree value bias's window (odd), large enough for a move's reach. A game
 *                           gives all three or none. Default: each point of the window hashed with its piece, as
 *                           KataGo hashes stones, in KataGo's window of 5 (localHash, localWindow).
 *   QUERY_POSITION_FIELD, parse_query_position(value, p, why)
 *                           const char*, bool: a position field of the game's own in an analysis query, beside the
 *                           generic field "position" (the one-line position): its key, and the reader of its value, a
 *                           JSON value (a template on the JSON type, so that the rules part does not need the JSON
 *                           library). The reader may throw the JSON library's exceptions, which the analysis engine
 *                           catches (the WebAssembly build has no analysis engine). A game gives both or neither.
 *                           Default: none.
 *   STANDARD_X_SIZE, STANDARD_Y_SIZE
 *                           int, int: the game's standard board, on which new_game succeeds: the front's default board
 *                           (Board(), GTP's board when its config names none) and the Python binding's Position(). A
 *                           game gives both or neither. Default: the largest board, MAX_BOARD_LEN x MAX_BOARD_LEN
 *                           (standardXSize, standardYSize).
 *   TURN_MOVES              int: the moves of a full turn, after which the clock's increment comes: the time controls
 *                           give each move its share of the increment. Default: 1, a game that alternates (turnMoves).
 *   replay_tolerates(p, action)
 *                           bool: whether a replayed game (GTP, the analysis engine, SGF files, start positions) also
 *                           plays this action of p where it is not legal: what a site plays beside the legal actions,
 *                           such as a pass on a clock's timeout. play must accept it. Any int (false out of range).
 *                           The search still plays the legal actions only. Default: none (replayTolerates).
 *   continues_move(p)       bool: whether the next action continues the move of the action before it, by the same
 *                           player: Blueprints' drop, the second action of an edit, after its pick. Self-play's
 *                           cheapSearchPerMove, the time controls (no share of the increment), RGSC's regret by kind
 *                           and AZdb's rewards read it. Default: false, each action is a move (continuesMove).
 *   SETTINGS, set_setting(name, value, why)
 *                           a list of const char* (std::array), bool: the game's own settings, which every command
 *                           reads from its config before its first game (Setup::initializeSession): each one's key in
 *                           the config, and the setter, which reads a value's text and returns false with the reason
 *                           for a name or a value that the game does not have. A setting holds for the whole process,
 *                           and the rules read it, so a game replays only under the settings that played it. A config
 *                           without a setting's key keeps the game's default. Blueprints' viewOrientation. A game gives
 *                           both or neither. Default: none (settingNames, setSetting).
 *   draw_start(p, random)   void: the game's own draws in the start position p of a new game, which self-play's games
 *                           from the standard start make (GameInitializer). random() gives a uniform uint64_t from
 *                           self-play's random numbers: the game calls it only for the draws that it makes, so a game
 *                           that draws nothing leaves self-play's other draws as they are. The position then holds the
 *                           draws, its one-line position too: a replay or an analysis from that text gives them back.
 *                           Self-play's SGF records do not hold them. Blueprints' view orientation under
 *                           viewOrientation = randomGame. Default: none (drawStart).
 *   view_text(p), set_view(p, text, why), view_cover(p, views), view_in_frame(p, frame), view_action(p, action, other)
 *                           std::string, bool, void, std::string, int: the views of a game whose network sees a part
 *                           of a larger board, each a text of the game's own ("" for the view that the rules give the
 *                           position). view_text gives the view that a caller set on p, or "". set_view sets p's view
 *                           until p's next action (play ends it, and every later position has the rules' view): the
 *                           legal actions, what each action means, the inputs, the symmetries' images and the hash are
 *                           then that view's. "" gives the rules' view back. It returns false with the reason for a
 *                           text that names no view. view_cover gives views (std::vector<std::string>) that hold every
 *                           legal move of p between them, each move as an action of p with one of the views set: {""}
 *                           when the rules' view holds them all. The analysis engine's rootViews and self-play's
 *                           rootViews search each view of the cover. view_in_frame gives p's rules' view as the frame
 *                           of frame's view sees it (frame: another position, whose view a caller can have set): the
 *                           view that a training row of frame gives the policy of p, the position after the row's
 *                           move (TrainingDataWriter, the second policy target), "" when that is p's rules' view.
 *                           view_action gives the action of other that plays what the legal action plays on p, where
 *                           other is p in another view (set_view), or -1 when other's view does not name it: the
 *                           same child position. A game gives all five or none. Blueprints' views. Default: one
 *                           view, "" (viewText, setView, viewCover, viewInFrame, viewAction: the action itself).
 *   game_end(p, komi)       GameEnd: the end of the game at the terminal position p under the rules' komi (the front's
 *                           rules.komi, points added to the second player's score): the first player's return, the kind
 *                           of ending, and whether the score decided it. For a game whose winner is not always the sign
 *                           of the margin: in Tak a road wins whatever the flat count, and the 50-ply rule draws at any
 *                           count. BoardHistory's end of a game reads it, so the search's terminal nodes, the rows, the
 *                           records and the matches have the rules' winner. The final score stays the margin with komi.
 *                           A win that the score did not decide is not scored (BoardHistory::isScored), and its record
 *                           gives no score. The front calls it for a terminal position only: a game that stops earlier
 *                           (self-play's move cap) keeps KataGo's rule. Tak gives it. Default: KataGo's rule, the sign
 *                           of the margin with komi, and no kind (gameEnd).
 *   end_kind_name(kind)     const char*: the name of a kind of ending of game_end (0 and up), for the records: an SGF
 *                           record of a game that the rules ended writes it after its result, as EN[name], so that a
 *                           reader can tell apart the endings that one result covers (Tak's flat tie and its 50-ply
 *                           draw are both RE[0]). nullptr or "" for a kind with no name. Default: no name, and the
 *                           records stay KataGo's (endKindName).
 *   state_text(p), parse_state(text, p, why)
 *                           std::string, bool: the whole state that the network reads, as one line: the one-line
 *                           position and what it leaves out that the inputs read (input_hash: the earlier turns of the
 *                           history planes). Equal states give equal texts. parse_state gives the state back: the same
 *                           hash, input_hash, legal actions and inputs. It returns false with the reason for a text
 *                           that names no state. A view that a caller set is not part of the text. RGSC's buffer keeps
 *                           a game's states in it, for exact restarts (program/rgsc.h). A game gives both or neither.
 *                           Blueprints' state. Default: none, and RGSC keeps the moves from the start (hasStateText,
 *                           stateText, parseState).
 *
 * The network encoding part (struct E):
 *   Rules                   the game's rules part (its GameRules).
 *   NUM_SPATIAL_INPUTS      int: the input planes that the game writes. The front puts KataGo's on-board plane
 *                           first, so the network sees 1 + NUM_SPATIAL_INPUTS planes.
 *   NUM_GLOBAL_INPUTS       int: the global inputs that the game writes.
 *   spatial_inputs(p, options, set)
 *                           void: calls set(x, y, plane) once for each input that is 1 (every other input is 0),
 *                           with 0 <= plane < NUM_SPATIAL_INPUTS, at the point of the image under options.symmetry.
 *                           A template on set, so that each caller's writer is inlined.
 *   global_inputs(p, options, out)
 *                           void: writes NUM_GLOBAL_INPUTS floats.
 *   HISTORY_PLANE, NUM_HISTORY_PLANES
 *                           int, int: the history planes, the game's planes HISTORY_PLANE to HISTORY_PLANE +
 *                           NUM_HISTORY_PLANES - 1. They show what the position keeps of earlier turns, and
 *                           spatial_inputs sets none of them without options.history. The trainer's history dropout
 *                           clears them. A game without history has 0 planes.
 *   input_hash(p)           Hash128: what the inputs read beyond hash(p), such as earlier turns. The front mixes it
 *                           into the key of the network's cache.
 *   POLICY_CHANNELS         int: policy channels per point.
 *   action_point(action, x, y, channel)
 *                           void: the point and the channel of an action other than pass.
 *   point_action(x, y, channel)
 *                           int: the action at that point and channel, (y * MAX_BOARD_LEN + x) * POLICY_CHANNELS +
 *                           channel, which is also its policy index. Pass is last.
 *   SYMMETRIES              unsigned: the allowed subset of KataGo's 8 symmetries, bit s for symmetry s. Bit 0 (the
 *                           identity) is always set. A game that allows a transpose (bit 4 to 7) plays on square
 *                           boards only.
 *   sym_position(p, symmetry)
 *                           Position: the image of the position.
 *   SymActionMap            a type: SymActionMap(p, symmetry) maps each legal action of p and pass (operator(),
 *                           int to int) to its image, an action of sym_position(p, symmetry).
 *   TARGETS                 unsigned: the optional training targets that the game writes (GameTarget bits).
 *   training_targets(positions, numPositions, row, mover, values)
 *                           unsigned: the game's own training targets of a training row, the slots of its own targets
 *                           (ownTargets: all of TARGETS but the FRONT_TARGETS, by default). positions(j) is the game's
 *                           position after j moves (const Position&), for 0 <= j < numPositions, and the row is at
 *                           positions(row). mover is the row's player to move. The game writes the values before the
 *                           row's storage (TargetValues), in values[channel * area + y * x_size + x], area = x_size *
 *                           y_size, and its global targets after them, where the front has written 0. It returns the
 *                           slots (GameTarget bits) that hold a target in this row, which the front's weights and
 *                           flags of the slots read (TrainingWriteBuffers). A template on positions. A game without
 *                           own targets can leave it out.
 *   SCORE_SCALE             double: the game's score spread against Go's. KataGo's constants in points scale by it
 *                           (the score distribution's bin width, the output multipliers, the Huber deltas).
 *   SCORE_UNIT              double: the search's score utility unit, in points, where KataGo uses the square root
 *                           of the board's area.
 *   GAME_LENGTH             double: a game's mean length in actions (the front's moves: the history's, one search
 *                           each), for KataGo's game-phase constants (the earliest resignation, early forks, the
 *                           opening moves, the move temperature's half-life). A game whose move can take more than
 *                           one action gives its mean count of actions. The time controls (TimeControls::getTime)
 *                           read it too, but they count the game's moves (GameRules::moves_played).
 *
 * Optional members of the encoding part, as those of the rules part (the helper below gives the default):
 *   LOOKAHEAD_AREA          double: the area that KataGo's look-ahead horizons read where KataGo reads the board's area
 *                           (the short-term value and score targets, value-surprise weighting). The horizons count
 *                           decisions, so a game whose board is larger than the reach of its decisions gives Go's 361,
 *                           and the horizons count its moves as KataGo's count Go's. Default: the board's area,
 *                           x_size * y_size (lookaheadArea).
 *   KOMI_AREA               double: the area that KataGo's komi sampler reads where KataGo reads the board's area
 *                           (chooseExtraBlackAndKomi: the configured standard deviations times sqrt(area) / 19, and
 *                           the handicap's stones). With 361, the sampler draws a komi in the points that the config
 *                           gives. The spreads of fancyKomiVarying still read the board's area. Default: the board's
 *                           area, x_size * y_size (komiArea).
 *   SCORE_TABLE_SIDE        int: the side S that KataGo's table of the expected score utility reads where KataGo reads
 *                           the board's side (ScoreValue::initTables). The table has S cells for each unit of the
 *                           utility (SCORE_UNIT times the utility's scale), and S * S + 60 cells for the mean on each
 *                           side of the centre and for the standard deviation, so it reaches S + 60 / S units. Beyond
 *                           that, the lookup reads the table's edge. Its memory and its start time grow as S^4: 2.8 MB
 *                           for Go's 19, 331 MB for Blueprints' view of 67. Default: the network's board side,
 *                           MAX_BOARD_LEN (scoreTableSide).
 *   KOMI_BRACKET_STEP, KOMI_BRACKET_LIMIT
 *                           double, double: the bracket of KataGo's even-komi search (PlayUtils::evenKomiOffset), in
 *                           points. Around its guess, the search tries the offsets KOMI_BRACKET_STEP, twice that, and
 *                           so on, up to KOMI_BRACKET_LIMIT, until the win-loss value changes sign. Then it bisects on
 *                           the half-point grid. When the value keeps its sign up to the limit, a game that gives its
 *                           bracket has no even komi: the lead's search gives the position no lead target, and the
 *                           compensation of an uneven game keeps the game's komi. Default: KataGo's 1 and 32, the
 *                           offsets 1, 2, 4, 8, 16 and 32, and KataGo's rule, which takes the bracket's end as the
 *                           even komi (komiBracketStep, komiBracketLimit, komiBracketEndIsEven).
 *   KOMI_LEAD_STEP          double: the step of the lead's smoothing over a coarse score (PlayUtils::computeLead), in
 *                           points. When the even komi is not a multiple of 2 * KOMI_LEAD_STEP, computeLead reads the
 *                           win-loss value at the komis KOMI_LEAD_STEP apart around it, averages each pair 2 *
 *                           KOMI_LEAD_STEP apart, and interpolates. KataGo's is half a point, for Go's area scoring:
 *                           there the margins of a full board have one parity, so the result changes every 2 points
 *                           of komi. 0 for a game whose margins have no parity: the lead is the search's even komi, as
 *                           in KataGo for territory scoring. Default: KataGo's half point times SCORE_SCALE
 *                           (komiLeadStep).
 *   EVEN_KOMI_IN_RANGE      bool: whether the even-komi search keeps its even komi in the komi range, ±
 *                           NNPos::SCORE_TARGET_CAP (PlayUtils::evenKomiFromGuess). The search reads the win-loss value
 *                           at a komi beyond the range at the range's end. With a value of exactly 0 there (a draw at
 *                           the range's end), the bisection can end beyond the end, as far as the bracket's last
 *                           offset. true clips the even komi to the range and rejects a value of exactly 0 at the
 *                           guess and both bracket ends. Default: false, KataGo's search
 *                           (evenKomiInRange).
 *   LEAD_TARGET_CAP         double: the largest lead target of a row (C21), in points (leadTargetOfRow). The lead is
 *                           the game's komi minus the even komi (PlayUtils::computeLead), so two komis of the range
 *                           can be twice the range apart. Default: the score targets' cap, NNPos::SCORE_TARGET_CAP
 *                           (leadTargetCap).
 *   OWN_TARGETS            unsigned: the slots of TARGETS that the game computes itself (training_targets). It holds
 *                           every slot of TARGETS that is not one of the FRONT_TARGETS, and can hold those too: a game
 *                           whose pieces() do not give such a target computes it, and the front then leaves that slot
 *                           to the game. Default: TARGETS without the FRONT_TARGETS (ownTargets).
 *   NUM_EXTENDED_SPATIAL_INPUTS, NUM_EXTENDED_GLOBAL_INPUTS
 *                           int, int: the game's extended inputs, which the inputs version 10 adds to version 9's
 *                           (NNInputs V10, model version 19), so that a new run can read more inputs while the
 *                           networks and the rows of version 9 stay as they are. With options.extended,
 *                           spatial_inputs also sets the planes NUM_SPATIAL_INPUTS to NUM_SPATIAL_INPUTS +
 *                           NUM_EXTENDED_SPATIAL_INPUTS - 1, and global_inputs writes NUM_GLOBAL_INPUTS +
 *                           NUM_EXTENDED_GLOBAL_INPUTS floats, its own first. The front puts the extended planes after
 *                           the game's planes, and the extended global inputs after V9's (KataGo's 2 playout inputs).
 *                           Blueprints' window boxes, the opponent's threats in its own window, the legal hand actions
 *                           and the minimap. Default: 0 and 0, V10 is V9 (extendedSpatialInputs,
 *                           extendedGlobalInputs).
 *   NUM_TURN_GLOBAL_INPUTS  int: the game's turn inputs, which the inputs version 11 adds to version 10's (NNInputs
 *                           V11, model version 20), for a game whose history counts actions, not turns. With
 *                           options.turnHistory, the history planes show the game's last turns in place of its last
 *                           actions, and global_inputs writes NUM_TURN_GLOBAL_INPUTS more floats after its extended
 *                           ones: what the planes do not show of those turns. The front puts them after V10's global
 *                           inputs. Without options.history the game leaves them 0, as its history planes. Blueprints'
 *                           history: the turn in progress and the 3 turns before it, an edit's pick and drop in one
 *                           move, and its turn inputs, the edit flags of each turn's moves. Default: 0, and a game
 *                           that does not read options.turnHistory has V11 equal to its V10 (turnGlobalInputs).
 *   NUM_AREA_SPATIAL_INPUTS int: the game's planes of closed areas, which the inputs version 12 adds to version 11's
 *                           (NNInputs V12, model version 21): areas that the rules close to a player for the rest of
 *                           the game, as KataGo gives Go's pass-alive areas as input planes. With options.areas,
 *                           spatial_inputs also sets the planes after its extended ones, NUM_SPATIAL_INPUTS +
 *                           NUM_EXTENDED_SPATIAL_INPUTS to that + NUM_AREA_SPATIAL_INPUTS - 1, and the front puts them
 *                           after V11's planes. They move as pixels under the symmetries. Blueprints: the hexes of the
 *                           areas closed by the mover's walls and by the opponent's walls. Default: 0, and V12 is V11
 *                           (areaSpatialInputs).
 *   DRAWS_AS_NO_RESULT      bool: true for a game whose draws are a class of their own, KataGo's no result. A game that
 *                           ends without a winner is then BoardHistory::isNoResult, its rows' value target is no result
 *                           with probability 1, and the evaluator keeps the network's no-result output. A draw is worth
 *                           noResultUtilityForWhite to the search, so a run and an engine keep it at 0, half a win, and
 *                           noResultStdev at 0. drawEquivalentWinsForWhite does not act on such a draw. A game that
 *                           stops before its rules end it (self-play's move cap) is never a no result. Tak: a flat tie
 *                           after komi and the 50-ply rule. Default: false, KataGo's rule: a draw is
 *                           drawEquivalentWinsForWhite wins, and the evaluator removes the output unless the rules have
 *                           a simple ko or territory scoring (drawsAsNoResult).
 *   ENDING_CLASSES, ending_class(end, mover), ending_class_flip(c)
 *                           int, int, int: the classes of the game's endings, for a game whose targets differ by ending: a
 *                           road of Tak gives no score, and its flat count no road. ending_class gives the class, 0 to
 *                           ENDING_CLASSES - 1, of the rules' end (the GameEnd of game_end, which the game then gives,
 *                           each end with its kind) in the view of the player mover, 0 or 1: a win's class is not a
 *                           loss's. ending_class_flip gives the class c of one player's view in the other player's view
 *                           (a win's class is the loss's of the same kind): the search's average of the ending head
 *                           (Search::getAverageTreeEnding) turns each node's view to the root's with it.
 *                           The training rows of such a game (TrainingWriteBuffers::addRow):
 *                           - hold the ending's class for the row's mover in the global target G76, and the value's
 *                             weight in G77. Without the rules' end (a game at the move cap, a side position) G77 is
 *                             0. The game's training_targets leaves both to the front.
 *                           - hold the score's targets (C27) in the games that the score decided alone (GameEnd's
 *                             scored, a tie too). Such a game's own C0 is a target of the same games, as C27 weighs it.
 *                           - hold the game's own targets (training_targets) in a drawn game too, where KataGo gives a
 *                             no result none. C33, C34, C68 and C69 follow the slots that training_targets returns.
 *                           The trainer then weighs what C27 weighs beside the score and C0 by the value's weight
 *                           (metrics_pytorch, katago/train/games: ENDING_CLASSES), and a model can have an ending head.
 *                           A game gives all three or none. Default: none, and KataGo's rule: C27 on every row with the
 *                           game's end, and no target but the policy's and the value's in a no result (endingClasses,
 *                           endingClass).
 *   LEGAL_MOVES_IN_ROWS     bool: true for a game whose training rows hold the moves that the rules make legal in the
 *                           row's position and in the position of its next move's policy target, a bit for each policy
 *                           index (the rows' array legalMovesNCMovePacked, two planes, dataio/trainingwrite.h). The
 *                           trainer's module then gives LEGAL_MOVES_IN_ROWS too (katago/train/games), and the floor of
 *                           each soft policy's target is on its position's moves alone. For a game whose policy has many
 *                           more slots than a position has legal moves: KataGo's floor is on every slot of the board,
 *                           and its sum over many illegal slots can outweigh the visited moves. The row writer stops at
 *                           a row whose position has no legal move, or whose policy targets visit a move that is not
 *                           legal in their positions. Default: false, and the rows have no such array
 *                           (legalMovesInRows).
 *   CanonicalActionMap      a type, for a game whose position holds labels that no rule reads (Blueprints' numbers of
 *                           the blueprints): the inputs version 13 (NNInputs V13, model version 22) reads the labels
 *                           in an order that depends only on what they label, so that two positions that differ only
 *                           in their labels give the same inputs. With options.canonical, spatial_inputs and
 *                           global_inputs write each label's inputs at its place in that order. CanonicalActionMap(p)
 *                           gives the network's frame of p's actions: operator() maps each legal action of p and pass
 *                           (int to int) to its policy index with the labels in that order, and listed(action) says
 *                           whether the search lists the legal action. An action is not listed when it gives the same
 *                           position as a listed action, up to the labels: it maps to that action's index, so that the
 *                           two are one edge of the search, with one prior. The order must not depend on the
 *                           symmetries: the image's order is the position's, so the front maps an action through
 *                           SymActionMap, then through this. The training rows write the next move's policy target in
 *                           the next position's frame, and the trainer reads it with the row's inputs: wherever the
 *                           trainer weighs that target (the game's mask_targets), the next position's order of the
 *                           next mover's labels must be the row's. Blueprints: each hand in the order of its
 *                           blueprints' cells, and of equal blueprints the lowest-numbered one listed. Default: none,
 *                           every action listed at its own index, and V13 is V12 (CanonicalActions).
 *   Diversity               a type, for AZdb's diversity reward (program/azdb.h): the statistics of a position that
 *                           the members' rewards read, φ before its normalization. Diversity::NUM_STATISTICS (int)
 *                           counts them. Diversity::statistics(p, player, out) (void) writes them from player's side,
 *                           for the position p after a move of player. Diversity::MOVES (int) is each player's moves
 *                           in a game, the reward's divisor. Diversity::Normalizer (a type) is their running
 *                           normalization: Normalizer(mean, sd) from each statistic's mean and standard deviation,
 *                           z(x, out) const writes the normalized statistics of x, update(x, positions) moves the
 *                           running estimates by one finished side (the statistics of its positions, one after
 *                           another), and mean(i) and sd(i) const give statistic i's estimates (self-play's league,
 *                           program/azdbleague.h). Each game's Normalizer is RunningDiversityNormalizer<Diversity>
 *                           (game/diversitynormalizer.h), on its groups of statistics. Blueprints' 57 statistics
 *                           (game/blueprints/diversity.h) and 60 moves. Default: none, 0 statistics, 1 move, and
 *                           every member's reward is 0 (diversityStatistics, diversityMoves, diversityStatisticsOf,
 *                           DiversityNormalizer).
 *   NUM_REACH_SPATIAL_INPUTS
 *                           int: the game's planes of reach, which the inputs version 15 adds to version 14's (NNInputs
 *                           V15, model version 25): how far each player's pieces are from a capture by the other
 *                           player, a graded measure that the network's convolutions cannot see from the view alone.
 *                           With options.reach, spatial_inputs also sets the planes after its planes of closed areas,
 *                           NUM_SPATIAL_INPUTS + NUM_EXTENDED_SPATIAL_INPUTS + NUM_AREA_SPATIAL_INPUTS to that +
 *                           NUM_REACH_SPATIAL_INPUTS - 1, and the front puts them after V14's planes. They move as
 *                           pixels under the symmetries. Blueprints: for each star of the mover and of the opponent,
 *                           whether the other player needs more than 1, 2, 3 and 6 placements to capture it
 *                           (game/blueprints/starreach.h), and the stars whose reach is not known. Default: 0, and V15
 *                           is V14 (reachSpatialInputs).
 *   NUM_FAR_REACH_SPATIAL_INPUTS
 *                           int: the game's planes of far reach, which the inputs version 16 adds to version 15's
 *                           (NNInputs V16, model version 26): the same measure past the last level of the planes of
 *                           reach. With options.farReach (and options.reach), spatial_inputs also sets the planes after
 *                           its planes of reach, and the front puts them after V15's planes. They move as pixels under
 *                           the symmetries. Blueprints: for each star of the mover and of the opponent, whether the
 *                           other player needs more than 9 and 12 placements to capture it, and whether no chain of
 *                           placements reaches it. Default: 0, and V16 is V15 (farReachSpatialInputs).
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../core/hash.h"

namespace GameInterface {

//What the front gives spatial_inputs and global_inputs.
struct InputOptions {
  int symmetry = 0;     //An allowed symmetry: the inputs are those of the position's image.
  bool history = true;  //False: leave out what the position keeps of earlier turns (KataGo's maxHistory <= 0).
  double komi = 0.0;    //The rules' komi, for a game whose inputs encode it.
  bool extended = false;  //True: the game's extended inputs too (NUM_EXTENDED_SPATIAL_INPUTS), the inputs version 10.
  //True: the history of the game's last turns, not of its last actions, and the game's turn inputs
  //(NUM_TURN_GLOBAL_INPUTS): the inputs version 11.
  bool turnHistory = false;
  bool areas = false;  //True: the game's planes of closed areas too (NUM_AREA_SPATIAL_INPUTS), the inputs version 12.
  //True: the game's labels in their canonical order (CanonicalActionMap), the inputs version 13.
  bool canonical = false;
  bool reach = false;  //True: the game's planes of reach too (NUM_REACH_SPATIAL_INPUTS), the inputs version 15.
  //True, with reach: the game's planes of far reach too (NUM_FAR_REACH_SPATIAL_INPUTS), the inputs version 16.
  bool farReach = false;
};

//The end of a game, as the rules give it under the rules' komi (the rules part's game_end).
struct GameEnd {
  int result = 0;      //The first player's return: 1 a win, 0 a draw, -1 a loss.
  int kind = -1;       //The kind of ending, a number of the game's own from 0, or -1: the game gives none.
  bool scored = true;  //Whether the score with komi decided the result, which is then the sign of the margin.
};

//The optional training targets: the slots of KataGo's spatial targets (its training rows' valueTargetsNCHW) and the
//two that the fork added. A game gives each slot that it writes its own meaning (its GameEncoding says which), and the
//front writes 0 in each slot that the game does not write. The slots with a weight or a flag of their own (C1, C2-3,
//C4, C5-6, C7) then have weight 0. C0 has none: KataGo's C27 weighs it with C1 and the score's targets, so the
//trainer reads TARGETS to leave out C0 for a game without TARGET_OWNERSHIP.
enum GameTarget : unsigned {
  TARGET_OWNERSHIP = 1u << 0,      //C0: KataGo's ownership.
  TARGET_SEKI = 1u << 1,           //C1: KataGo's seki areas.
  TARGET_FUTURE_PIECES = 1u << 2,  //C2-3: the front's, the pieces 8 and 32 moves later (pieces()), KataGo's future
                                   //positions: -1, 0 or 1 a point.
  TARGET_SCORING = 1u << 3,        //C4: KataGo's scoring (final area).
  TARGET_INCOME = 1u << 4,         //C5-6: a value per point for each player.
  TARGET_NEXT_PIECES = 1u << 5,    //C7: the front's, the next mover's pieces after the row's move.
};
//The slots that the front can compute from pieces(): it computes each of them that the game's TARGETS hold and its own
//targets do not (OWN_TARGETS). The game's training_targets gives every other slot of its TARGETS.
constexpr unsigned FRONT_TARGETS = TARGET_FUTURE_PIECES | TARGET_NEXT_PIECES;

//The values of a row's targets before the front stores them (TrainingWriteBuffers::addRow): channel c of
//valueTargetsNCHW is values[c * area + y * x_size + x], then the global targets that a game can write. The front
//stores the slots that the game writes as follows, channel by channel (C0 to C7) and point by point:
//- C0 (ownership), C4 (scoring), C5-6 (income): a value in [-1, 1], times 120, rounded at random to an integer so
//  that the expected value is exact (KataGo's storage of its scoring target).
//- C1 (seki), C2-3 (future pieces), C7 (next pieces): an integer, as it is (KataGo's seki and future positions: -1, 0
//  or 1).
//- The global targets G76 to G79 of the row (globalTargetsNC), which KataGo leaves unused: values[NUM_CHANNELS * area +
//  i] is G(FIRST_GLOBAL + i), as it is. In a game with ending classes (ENDING_CLASSES) G76 and G77 are the front's.
struct TargetValues {
  static constexpr int NUM_CHANNELS = 8;  //C0 to C7 (the rows' valueTargetsNCHW)
  static constexpr float STORAGE_SCALE = 120.0f;
  static constexpr bool storedAsIs(int channel) { return channel == 1 || channel == 2 || channel == 3 || channel == 7; }
  static constexpr int FIRST_GLOBAL = 76, NUM_GLOBALS = 4;
  static constexpr int ENDING_CLASS = 76, ENDING_WEIGHT = 77;  //the ending's class and its weight (ENDING_CLASSES)
  //The floats of a row's values on a board of that area.
  static constexpr int size(int area) { return NUM_CHANNELS * area + NUM_GLOBALS; }
};

//KataGo's symmetry of a point on a board of xSize x ySize (SymmetryHelpers::getSymLoc): flip x, flip y, then
//transpose.
inline void symPoint(int& x, int& y, int symmetry, int xSize, int ySize) {
  if(symmetry & 0x2) x = xSize - x - 1;
  if(symmetry & 0x1) y = ySize - y - 1;
  if(symmetry & 0x4) std::swap(x, y);
}

//A set of KataGo's symmetries (bit s for symmetry s, as SYMMETRIES): whether it holds a symmetry, how many it holds,
//and the list of them in ascending order.
constexpr bool hasSymmetry(unsigned set, int symmetry) {
  return symmetry >= 0 && symmetry < 8 && ((set >> symmetry) & 1u) != 0;
}
constexpr int numSymmetries(unsigned set) {
  int n = 0;
  for(int s = 0; s < 8; s++)
    n += hasSymmetry(set, s);
  return n;
}
template<unsigned SET> constexpr std::array<int, numSymmetries(SET)> symmetryList() {
  std::array<int, numSymmetries(SET)> list{};
  int n = 0;
  for(int s = 0; s < 8; s++)
    if(hasSymmetry(SET, s))
      list[n++] = s;
  return list;
}

//The game of a network whose model file holds 0 in option H (neuralnet/desc.cpp): Enclosure's files hold 0 there, as
//every file from before the game interface, so that every binary loads them.
constexpr const char* UNNAMED_MODEL_GAME = "enclosure";

//A writer for spatial_inputs, for the detection below.
struct SetEntry {
  void operator()(int x, int y, int plane) const;
};
//A JSON value for the detection of parse_query_position, a template on the JSON type.
struct QueryValue {};
//A game's positions for the detection of training_targets: positions(j).
template<class P> struct PositionAt {
  const P& operator()(int j) const;
};

//Each detector is true when the expression (the rest of the arguments) is valid and converts to the type.
#define GAMEINTERFACE_DETECT(NAME, TYPE, ...) \
  template<class G, class = void> struct NAME : std::false_type {}; \
  template<class G> struct NAME<G, std::enable_if_t<std::is_convertible<decltype(__VA_ARGS__), TYPE>::value>> \
    : std::true_type {};

template<class G, class = void> struct HasPosition : std::false_type {};
template<class G> struct HasPosition<G, std::void_t<typename G::Position>> : std::true_type {};

namespace rules {
  template<class G> using P = typename G::Position;
  GAMEINTERFACE_DETECT(HasName, const char*, G::NAME)
  GAMEINTERFACE_DETECT(HasMaxBoardLen, int, std::integral_constant<int, G::MAX_BOARD_LEN>::value)
  GAMEINTERFACE_DETECT(HasNumActions, int, std::integral_constant<int, G::NUM_ACTIONS>::value)
  GAMEINTERFACE_DETECT(HasPassAction, int, std::integral_constant<int, G::PASS_ACTION>::value)
  GAMEINTERFACE_DETECT(HasNewGame, bool, G::new_game(0, 0, std::declval<P<G>&>()))
  GAMEINTERFACE_DETECT(HasXSize, int, G::x_size(std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasYSize, int, G::y_size(std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasNextPlayer, int, G::next_player(std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasTurnMovesLeft, int, G::turn_moves_left(std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasMovesPlayed, int, G::moves_played(std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasTerminal, bool, G::terminal(std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasLegalActions, void,
                       G::legal_actions(std::declval<const P<G>&>(), std::declval<std::vector<int>&>()))
  GAMEINTERFACE_DETECT(HasIsLegal, bool, G::is_legal(std::declval<const P<G>&>(), 0))
  GAMEINTERFACE_DETECT(HasPlay, void, G::play(std::declval<P<G>&>(), 0))
  GAMEINTERFACE_DETECT(HasResult, float, G::result(std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasScore, double, G::score(std::declval<const P<G>&>(), 0))
  GAMEINTERFACE_DETECT(HasHash, Hash128, G::hash(std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasPieces, void, G::pieces(std::declval<const P<G>&>(), (int8_t*)nullptr))
  GAMEINTERFACE_DETECT(HasArea, void, G::area(std::declval<const P<G>&>(), (int8_t*)nullptr))
  GAMEINTERFACE_DETECT(HasActionText, std::string, G::action_text(0))
  GAMEINTERFACE_DETECT(HasParseAction, int,
                       G::parse_action(std::declval<const P<G>&>(), std::declval<const std::string&>(),
                                       (std::string*)nullptr))
  GAMEINTERFACE_DETECT(HasPositionText, std::string, G::position_text(std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasParsePosition, bool,
                       G::parse_position(std::declval<const std::string&>(), std::declval<P<G>&>(),
                                         std::declval<std::string&>()))
  //The optional members.
  GAMEINTERFACE_DETECT(HasProtocolText, std::string, G::protocol_text(0))
  GAMEINTERFACE_DETECT(HasParseProtocolText, bool,
                       G::parse_protocol_text(std::declval<const std::string&>(), std::declval<int&>()))
  GAMEINTERFACE_DETECT(HasNumLocalKeys, int, std::integral_constant<int, G::NUM_LOCAL_KEYS>::value)
  GAMEINTERFACE_DETECT(HasLocalWindow, int, std::integral_constant<int, G::LOCAL_WINDOW>::value)
  GAMEINTERFACE_DETECT(HasLocalHash, Hash128,
                       G::local_hash(std::declval<const P<G>&>(), 0, 0, 0, 0, false, (const Hash128*)nullptr))
  GAMEINTERFACE_DETECT(HasQueryPositionField, const char*, G::QUERY_POSITION_FIELD)
  GAMEINTERFACE_DETECT(HasParseQueryPosition, bool,
                       G::template parse_query_position<QueryValue>(std::declval<const QueryValue&>(),
                                                                    std::declval<P<G>&>(), std::declval<std::string&>()))
  GAMEINTERFACE_DETECT(HasStandardXSize, int, std::integral_constant<int, G::STANDARD_X_SIZE>::value)
  GAMEINTERFACE_DETECT(HasStandardYSize, int, std::integral_constant<int, G::STANDARD_Y_SIZE>::value)
  GAMEINTERFACE_DETECT(HasTurnMoves, int, std::integral_constant<int, G::TURN_MOVES>::value)
  GAMEINTERFACE_DETECT(HasReplayTolerates, bool, G::replay_tolerates(std::declval<const P<G>&>(), 0))
  GAMEINTERFACE_DETECT(HasContinuesMove, bool, G::continues_move(std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasSettings, const char*, *std::begin(G::SETTINGS))
  GAMEINTERFACE_DETECT(HasSetSetting, bool,
                       G::set_setting(std::declval<const std::string&>(), std::declval<const std::string&>(),
                                      std::declval<std::string&>()))
  GAMEINTERFACE_DETECT(HasDrawStart, void, G::draw_start(std::declval<P<G>&>(), std::declval<uint64_t (&)()>()))
  GAMEINTERFACE_DETECT(HasViewText, std::string, G::view_text(std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasSetView, bool,
                       G::set_view(std::declval<P<G>&>(), std::declval<const std::string&>(),
                                   std::declval<std::string&>()))
  GAMEINTERFACE_DETECT(HasViewCover, void,
                       G::view_cover(std::declval<const P<G>&>(), std::declval<std::vector<std::string>&>()))
  GAMEINTERFACE_DETECT(HasViewInFrame, std::string,
                       G::view_in_frame(std::declval<const P<G>&>(), std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasViewAction, int,
                       G::view_action(std::declval<const P<G>&>(), 0, std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasGameEnd, GameEnd, G::game_end(std::declval<const P<G>&>(), 0.0))
  GAMEINTERFACE_DETECT(HasEndKindName, const char*, G::end_kind_name(0))
  GAMEINTERFACE_DETECT(HasStateText, std::string, G::state_text(std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasParseState, bool,
                       G::parse_state(std::declval<const std::string&>(), std::declval<P<G>&>(),
                                      std::declval<std::string&>()))
}

template<class R> constexpr bool checkRules() {
  using namespace rules;
  static_assert(HasName<R>::value, "game interface, rules part: the game lacks NAME (const char*, the game's name)");
  static_assert(HasPosition<R>::value, "game interface, rules part: the game lacks Position (the type of a position)");
  static_assert(HasMaxBoardLen<R>::value, "game interface, rules part: the game lacks MAX_BOARD_LEN (constexpr int)");
  static_assert(HasNumActions<R>::value, "game interface, rules part: the game lacks NUM_ACTIONS (constexpr int)");
  static_assert(HasPassAction<R>::value, "game interface, rules part: the game lacks PASS_ACTION (constexpr int)");
  static_assert(HasNewGame<R>::value,
                "game interface, rules part: the game lacks new_game(int xSize, int ySize, Position&) -> bool");
  static_assert(HasXSize<R>::value, "game interface, rules part: the game lacks x_size(const Position&) -> int");
  static_assert(HasYSize<R>::value, "game interface, rules part: the game lacks y_size(const Position&) -> int");
  static_assert(HasNextPlayer<R>::value,
                "game interface, rules part: the game lacks next_player(const Position&) -> int");
  static_assert(HasTurnMovesLeft<R>::value,
                "game interface, rules part: the game lacks turn_moves_left(const Position&) -> int");
  static_assert(HasMovesPlayed<R>::value,
                "game interface, rules part: the game lacks moves_played(const Position&) -> int");
  static_assert(HasTerminal<R>::value, "game interface, rules part: the game lacks terminal(const Position&) -> bool");
  static_assert(HasLegalActions<R>::value,
                "game interface, rules part: the game lacks legal_actions(const Position&, std::vector<int>&)");
  static_assert(HasIsLegal<R>::value,
                "game interface, rules part: the game lacks is_legal(const Position&, int action) -> bool");
  static_assert(HasPlay<R>::value, "game interface, rules part: the game lacks play(Position&, int action)");
  static_assert(HasResult<R>::value, "game interface, rules part: the game lacks result(const Position&) -> float");
  static_assert(HasScore<R>::value,
                "game interface, rules part: the game lacks score(const Position&, int player) -> double");
  static_assert(HasHash<R>::value, "game interface, rules part: the game lacks hash(const Position&) -> Hash128");
  static_assert(HasPieces<R>::value,
                "game interface, rules part: the game lacks pieces(const Position&, int8_t* owner)");
  static_assert(HasArea<R>::value, "game interface, rules part: the game lacks area(const Position&, int8_t* owner)");
  static_assert(HasActionText<R>::value,
                "game interface, rules part: the game lacks action_text(int action) -> std::string");
  static_assert(HasParseAction<R>::value,
                "game interface, rules part: the game lacks parse_action(const Position&, const std::string&, "
                "std::string* why) -> int");
  static_assert(HasPositionText<R>::value,
                "game interface, rules part: the game lacks position_text(const Position&) -> std::string");
  static_assert(HasParsePosition<R>::value,
                "game interface, rules part: the game lacks parse_position(const std::string&, Position&, "
                "std::string& why) -> bool");
  if constexpr(HasNumActions<R>::value && HasPassAction<R>::value)
    static_assert(R::PASS_ACTION == R::NUM_ACTIONS - 1, "game interface, rules part: PASS_ACTION is the last action");
  static_assert(HasProtocolText<R>::value == HasParseProtocolText<R>::value,
                "game interface, rules part: the game gives protocol_text(int action) -> std::string and "
                "parse_protocol_text(const std::string&, int& action) -> bool together, or neither");
  static_assert(HasNumLocalKeys<R>::value == HasLocalHash<R>::value && HasLocalWindow<R>::value == HasLocalHash<R>::value,
                "game interface, rules part: the game gives NUM_LOCAL_KEYS (constexpr int), LOCAL_WINDOW (constexpr "
                "int) and local_hash(const Position&, int cx, int cy, int xRadius, int yRadius, bool flipPlayers, "
                "const Hash128* keys) -> Hash128 together, or none");
  if constexpr(HasLocalWindow<R>::value)
    static_assert(R::LOCAL_WINDOW > 0 && R::LOCAL_WINDOW % 2 == 1, "game interface, rules part: LOCAL_WINDOW is odd");
  static_assert(HasQueryPositionField<R>::value == HasParseQueryPosition<R>::value,
                "game interface, rules part: the game gives QUERY_POSITION_FIELD (const char*) and the template "
                "parse_query_position(const Json&, Position&, std::string& why) -> bool together, or neither");
  static_assert(HasStandardXSize<R>::value == HasStandardYSize<R>::value,
                "game interface, rules part: the game gives STANDARD_X_SIZE and STANDARD_Y_SIZE (constexpr int) "
                "together, or neither");
  if constexpr(HasStandardXSize<R>::value && HasStandardYSize<R>::value && HasMaxBoardLen<R>::value)
    static_assert(R::STANDARD_X_SIZE >= 1 && R::STANDARD_X_SIZE <= R::MAX_BOARD_LEN && R::STANDARD_Y_SIZE >= 1 &&
                    R::STANDARD_Y_SIZE <= R::MAX_BOARD_LEN,
                  "game interface, rules part: the standard board fits the largest board");
  if constexpr(HasTurnMoves<R>::value)
    static_assert(R::TURN_MOVES >= 1, "game interface, rules part: a turn has at least one move (TURN_MOVES)");
  static_assert(HasSettings<R>::value == HasSetSetting<R>::value,
                "game interface, rules part: the game gives SETTINGS (the settings' names, const char*) and "
                "set_setting(const std::string& name, const std::string& value, std::string& why) -> bool together, "
                "or neither");
  static_assert(HasViewText<R>::value == HasSetView<R>::value && HasViewCover<R>::value == HasSetView<R>::value &&
                  HasViewInFrame<R>::value == HasSetView<R>::value && HasViewAction<R>::value == HasSetView<R>::value,
                "game interface, rules part: the game gives view_text(const Position&) -> std::string, "
                "set_view(Position&, const std::string&, std::string& why) -> bool, view_cover(const Position&, "
                "std::vector<std::string>&), view_in_frame(const Position&, const Position&) -> std::string and "
                "view_action(const Position&, int, const Position&) -> int together, or none");
  static_assert(HasStateText<R>::value == HasParseState<R>::value,
                "game interface, rules part: the game gives state_text(const Position&) -> std::string and "
                "parse_state(const std::string&, Position&, std::string& why) -> bool together, or neither");
  return true;
}

//The helpers of the optional members: each calls the game's member when the game has it, else gives the default.

//An action other than pass as the engine protocol writes it.
template<class R> std::string protocolText(int action) {
  if constexpr(rules::HasProtocolText<R>::value)
    return R::protocol_text(action);
  else
    return R::action_text(action);
}

//The action other than pass that text names in the engine protocol, legal or not. False when it names none. The
//default compares text with action_text of each action, so it suits games with few actions.
template<class R> bool parseProtocolText(const std::string& text, int& action) {
  if constexpr(rules::HasParseProtocolText<R>::value)
    return R::parse_protocol_text(text, action);
  else {
    auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? char(c - 'A' + 'a') : c; };
    auto same = [&](char a, char b) { return lower(a) == lower(b); };
    for(int a = 0; a < R::PASS_ACTION; a++) {
      const std::string name = R::action_text(a);
      if(name.size() == text.size() && std::equal(name.begin(), name.end(), text.begin(), same)) {
        action = a;
        return true;
      }
    }
    return false;
  }
}

//The random keys that the front draws for the game's local_hash: 0 without it.
template<class R> constexpr int numLocalKeys() {
  if constexpr(rules::HasLocalHash<R>::value)
    return R::NUM_LOCAL_KEYS;
  else
    return 0;
}

//The side of the subtree value bias's window: the game's, else KataGo's 5.
template<class R> constexpr int localWindow() {
  if constexpr(rules::HasLocalHash<R>::value)
    return R::LOCAL_WINDOW;
  else
    return 5;
}

//The position near (cx, cy) in the window of xRadius and yRadius. gameKeys: the numLocalKeys<R>() keys of the game's
//local_hash. pointKeys: the default's keys, KataGo's zobristLocalPattern. The default is KataGo's hash of the stones
//without its atari flag: each point of the window on the board, with the key
//pointKeys[state * windowArea + (dy + yRadius) * windowWidth + (dx + xRadius)], where the state is KataGo's color: 0
//empty, 1 the first player's piece, 2 the second player's (swapped when flipPlayers). Points off the board are left
//out.
template<class R>
Hash128 localHash(const typename R::Position& p, int cx, int cy, int xRadius, int yRadius, bool flipPlayers,
                  const Hash128* gameKeys, const Hash128* pointKeys) {
  if constexpr(rules::HasLocalHash<R>::value) {
    (void)pointKeys;
    return R::local_hash(p, cx, cy, xRadius, yRadius, flipPlayers, gameKeys);
  }
  else {
    (void)gameKeys;
    const int xSize = R::x_size(p), ySize = R::y_size(p);
    int8_t owner[R::MAX_BOARD_LEN * R::MAX_BOARD_LEN];
    R::pieces(p, owner);
    const int width = 2 * xRadius + 1, windowArea = width * (2 * yRadius + 1);
    Hash128 h;
    for(int y = std::max(0, cy - yRadius); y <= std::min(ySize - 1, cy + yRadius); y++)
      for(int x = std::max(0, cx - xRadius); x <= std::min(xSize - 1, cx + xRadius); x++) {
        const int o = owner[y * xSize + x];
        const int state = o < 0 ? 0 : 1 + (flipPlayers ? 1 - o : o);
        h ^= pointKeys[state * windowArea + (y - cy + yRadius) * width + (x - cx + xRadius)];
      }
    return h;
  }
}

//The key of the game's own position field in an analysis query, or null without it.
template<class R> constexpr const char* queryPositionField() {
  if constexpr(rules::HasQueryPositionField<R>::value)
    return R::QUERY_POSITION_FIELD;
  else
    return nullptr;
}

//Reads the game's own position field (queryPositionField). A game without it reads none.
template<class R, class Json> bool parseQueryPosition(const Json& value, typename R::Position& p, std::string& why) {
  if constexpr(rules::HasQueryPositionField<R>::value)
    return R::parse_query_position(value, p, why);
  else {
    (void)value;
    (void)p;
    why = "the game has no position field of its own";
    return false;
  }
}

//The game's standard board: the game's, else its largest board.
template<class R> constexpr int standardXSize() {
  if constexpr(rules::HasStandardXSize<R>::value)
    return R::STANDARD_X_SIZE;
  else
    return R::MAX_BOARD_LEN;
}
template<class R> constexpr int standardYSize() {
  if constexpr(rules::HasStandardYSize<R>::value)
    return R::STANDARD_Y_SIZE;
  else
    return R::MAX_BOARD_LEN;
}

//The moves of a full turn, which share the clock's increment: the game's, else 1.
template<class R> constexpr int turnMoves() {
  if constexpr(rules::HasTurnMoves<R>::value)
    return R::TURN_MOVES;
  else
    return 1;
}

//Whether a replayed game also plays this action where it is not legal: the game's, else none.
template<class R> bool replayTolerates(const typename R::Position& p, int action) {
  if constexpr(rules::HasReplayTolerates<R>::value)
    return R::replay_tolerates(p, action);
  else {
    (void)p;
    (void)action;
    return false;
  }
}

//Whether the next action continues the move of the action before it: the game's, else never.
template<class R> bool continuesMove(const typename R::Position& p) {
  if constexpr(rules::HasContinuesMove<R>::value)
    return R::continues_move(p);
  else {
    (void)p;
    return false;
  }
}

//The game's own settings, by their keys in a config: the game's, else none.
template<class R> std::vector<std::string> settingNames() {
  if constexpr(rules::HasSettings<R>::value)
    return std::vector<std::string>(std::begin(R::SETTINGS), std::end(R::SETTINGS));
  else
    return {};
}

//Sets one of the game's own settings from a value's text, or returns false with the reason. A game without settings
//has none to set.
template<class R> bool setSetting(const std::string& name, const std::string& value, std::string& why) {
  if constexpr(rules::HasSetSetting<R>::value)
    return R::set_setting(name, value, why);
  else {
    (void)value;
    why = std::string("the game ") + R::NAME + " has no setting " + name;
    return false;
  }
}

//The game's own draws in a new game's start position p, from random(), a uniform uint64_t a call: the game's, else
//none (random() is not called).
template<class R, class Random> void drawStart(typename R::Position& p, Random&& random) {
  if constexpr(rules::HasDrawStart<R>::value)
    R::draw_start(p, random);
  else {
    (void)p;
    (void)random;
  }
}

//Whether the game has views of its own (view_text, set_view, view_cover).
template<class R> constexpr bool hasViews() { return rules::HasSetView<R>::value; }

//The view that a caller set on p: the game's, else "" (the rules' view, the only one).
template<class R> std::string viewText(const typename R::Position& p) {
  if constexpr(rules::HasViewText<R>::value)
    return R::view_text(p);
  else {
    (void)p;
    return "";
  }
}

//Sets p's view until its next action, or returns false with the reason: the game's, else "" alone (no change).
template<class R> bool setView(typename R::Position& p, const std::string& text, std::string& why) {
  if constexpr(rules::HasSetView<R>::value)
    return R::set_view(p, text, why);
  else {
    (void)p;
    if(text.empty())
      return true;
    why = std::string("the game ") + R::NAME + " has one view, \"\", not \"" + text + "\"";
    return false;
  }
}

//Views that hold every legal move of p between them: the game's, else the rules' view, {""}.
template<class R> void viewCover(const typename R::Position& p, std::vector<std::string>& views) {
  if constexpr(rules::HasViewCover<R>::value)
    R::view_cover(p, views);
  else {
    (void)p;
    views.assign(1, "");
  }
}

//p's rules' view in the frame of frame's view: the game's, else "" (the rules' view, the only one).
template<class R> std::string viewInFrame(const typename R::Position& p, const typename R::Position& frame) {
  if constexpr(rules::HasViewInFrame<R>::value)
    return R::view_in_frame(p, frame);
  else {
    (void)p;
    (void)frame;
    return "";
  }
}

//The action of other (p in another view) that plays what p's legal action plays, or -1: the game's, else the action
//itself (one view).
template<class R> int viewAction(const typename R::Position& p, int action, const typename R::Position& other) {
  if constexpr(rules::HasViewAction<R>::value)
    return R::view_action(p, action, other);
  else {
    (void)p;
    (void)other;
    return action;
  }
}

//The end of the game at the terminal position p under the rules' komi: the game's, else KataGo's rule, the sign of the
//margin (the second player's score minus the first's, with the komi).
template<class R> constexpr bool hasGameEnd() { return rules::HasGameEnd<R>::value; }
template<class R> GameEnd gameEnd(const typename R::Position& p, double komi) {
  if constexpr(rules::HasGameEnd<R>::value)
    return R::game_end(p, komi);
  else {
    const double margin = R::score(p, 1) - R::score(p, 0) + komi;
    GameEnd end;
    end.result = margin > 0 ? -1 : margin < 0 ? 1 : 0;
    return end;
  }
}

//The name of the kind of ending kind (GameEnd's kind) for the records: the game's (end_kind_name), else "", none. A
//kind below 0 (no kind) has none.
template<class R> std::string endKindName(int kind) {
  if constexpr(rules::HasEndKindName<R>::value) {
    if(kind < 0)
      return "";
    const char* name = R::end_kind_name(kind);
    return name == nullptr ? "" : name;
  }
  else {
    (void)kind;
    return "";
  }
}

//Whether the game gives its whole state as a text (state_text, parse_state).
template<class R> constexpr bool hasStateText() { return rules::HasStateText<R>::value; }

//The whole state as a text: the game's, else "" (a game without it has none).
template<class R> std::string stateText(const typename R::Position& p) {
  if constexpr(rules::HasStateText<R>::value)
    return R::state_text(p);
  else {
    (void)p;
    return "";
  }
}

//Sets p from a state's text, or returns false with the reason: the game's, else always false.
template<class R> bool parseState(const std::string& text, typename R::Position& p, std::string& why) {
  if constexpr(rules::HasParseState<R>::value)
    return R::parse_state(text, p, why);
  else {
    (void)text;
    (void)p;
    why = std::string("the game ") + R::NAME + " gives no state's text";
    return false;
  }
}

namespace encoding {
  template<class G> using P = typename G::Rules::Position;
  template<class G, class = void> struct HasRules : std::false_type {};
  template<class G> struct HasRules<G, std::void_t<P<G>>> : std::true_type {};
  template<class G, class = void> struct HasSymActionMap : std::false_type {};
  template<class G> struct HasSymActionMap<G, std::enable_if_t<std::is_convertible<
    decltype(std::declval<const typename G::SymActionMap&>()(0)), int>::value &&
    std::is_constructible<typename G::SymActionMap, const P<G>&, int>::value>> : std::true_type {};
  GAMEINTERFACE_DETECT(HasNumSpatialInputs, int, std::integral_constant<int, G::NUM_SPATIAL_INPUTS>::value)
  GAMEINTERFACE_DETECT(HasNumGlobalInputs, int, std::integral_constant<int, G::NUM_GLOBAL_INPUTS>::value)
  GAMEINTERFACE_DETECT(HasSpatialInputs, void,
                       G::spatial_inputs(std::declval<const P<G>&>(), std::declval<const InputOptions&>(),
                                         std::declval<SetEntry&>()))
  GAMEINTERFACE_DETECT(HasGlobalInputs, void,
                       G::global_inputs(std::declval<const P<G>&>(), std::declval<const InputOptions&>(),
                                        (float*)nullptr))
  GAMEINTERFACE_DETECT(HasHistoryPlane, int, std::integral_constant<int, G::HISTORY_PLANE>::value)
  GAMEINTERFACE_DETECT(HasNumHistoryPlanes, int, std::integral_constant<int, G::NUM_HISTORY_PLANES>::value)
  GAMEINTERFACE_DETECT(HasInputHash, Hash128, G::input_hash(std::declval<const P<G>&>()))
  GAMEINTERFACE_DETECT(HasPolicyChannels, int, std::integral_constant<int, G::POLICY_CHANNELS>::value)
  GAMEINTERFACE_DETECT(HasActionPoint, void,
                       G::action_point(0, std::declval<int&>(), std::declval<int&>(), std::declval<int&>()))
  GAMEINTERFACE_DETECT(HasPointAction, int, G::point_action(0, 0, 0))
  GAMEINTERFACE_DETECT(HasSymmetries, unsigned, std::integral_constant<unsigned, G::SYMMETRIES>::value)
  GAMEINTERFACE_DETECT(HasSymPosition, P<G>, G::sym_position(std::declval<const P<G>&>(), 0))
  GAMEINTERFACE_DETECT(HasTargets, unsigned, std::integral_constant<unsigned, G::TARGETS>::value)
  GAMEINTERFACE_DETECT(HasTrainingTargets, unsigned,
                       G::training_targets(std::declval<const PositionAt<P<G>>&>(), 0, 0, 0, (float*)nullptr))
  GAMEINTERFACE_DETECT(HasScoreScale, double, G::SCORE_SCALE)
  GAMEINTERFACE_DETECT(HasScoreUnit, double, G::SCORE_UNIT)
  GAMEINTERFACE_DETECT(HasGameLength, double, G::GAME_LENGTH)
  //The optional members.
  GAMEINTERFACE_DETECT(HasLookaheadArea, double, G::LOOKAHEAD_AREA)
  GAMEINTERFACE_DETECT(HasKomiArea, double, G::KOMI_AREA)
  GAMEINTERFACE_DETECT(HasScoreTableSide, int, std::integral_constant<int, G::SCORE_TABLE_SIDE>::value)
  GAMEINTERFACE_DETECT(HasKomiBracketStep, double, G::KOMI_BRACKET_STEP)
  GAMEINTERFACE_DETECT(HasKomiBracketLimit, double, G::KOMI_BRACKET_LIMIT)
  GAMEINTERFACE_DETECT(HasKomiLeadStep, double, G::KOMI_LEAD_STEP)
  GAMEINTERFACE_DETECT(HasEvenKomiInRange, bool, G::EVEN_KOMI_IN_RANGE)
  GAMEINTERFACE_DETECT(HasLeadTargetCap, double, G::LEAD_TARGET_CAP)
  GAMEINTERFACE_DETECT(HasOwnTargets, unsigned, std::integral_constant<unsigned, G::OWN_TARGETS>::value)
  GAMEINTERFACE_DETECT(HasExtendedSpatialInputs, int,
                       std::integral_constant<int, G::NUM_EXTENDED_SPATIAL_INPUTS>::value)
  GAMEINTERFACE_DETECT(HasExtendedGlobalInputs, int, std::integral_constant<int, G::NUM_EXTENDED_GLOBAL_INPUTS>::value)
  GAMEINTERFACE_DETECT(HasTurnGlobalInputs, int, std::integral_constant<int, G::NUM_TURN_GLOBAL_INPUTS>::value)
  GAMEINTERFACE_DETECT(HasAreaSpatialInputs, int, std::integral_constant<int, G::NUM_AREA_SPATIAL_INPUTS>::value)
  GAMEINTERFACE_DETECT(HasReachSpatialInputs, int, std::integral_constant<int, G::NUM_REACH_SPATIAL_INPUTS>::value)
  GAMEINTERFACE_DETECT(HasFarReachSpatialInputs, int, std::integral_constant<int, G::NUM_FAR_REACH_SPATIAL_INPUTS>::value)
  GAMEINTERFACE_DETECT(HasDrawsAsNoResult, bool, std::integral_constant<bool, G::DRAWS_AS_NO_RESULT>::value)
  GAMEINTERFACE_DETECT(HasEndingClasses, int, std::integral_constant<int, G::ENDING_CLASSES>::value)
  GAMEINTERFACE_DETECT(HasEndingClass, int, G::ending_class(std::declval<const GameEnd&>(), 0))
  GAMEINTERFACE_DETECT(HasEndingClassFlip, int, G::ending_class_flip(0))
  GAMEINTERFACE_DETECT(HasLegalMovesInRows, bool, std::integral_constant<bool, G::LEGAL_MOVES_IN_ROWS>::value)
  template<class G, class = void> struct HasCanonicalActionMap : std::false_type {};
  template<class G> struct HasCanonicalActionMap<G, std::enable_if_t<std::is_convertible<
    decltype(std::declval<const typename G::CanonicalActionMap&>()(0)), int>::value &&
    std::is_convertible<decltype(std::declval<const typename G::CanonicalActionMap&>().listed(0)), bool>::value &&
    std::is_constructible<typename G::CanonicalActionMap, const P<G>&>::value>> : std::true_type {};
  template<class G, class = void> struct HasDiversity : std::false_type {};
  template<class G> struct HasDiversity<G, std::enable_if_t<
    std::is_convertible<decltype(std::integral_constant<int, G::Diversity::NUM_STATISTICS>::value), int>::value &&
    std::is_convertible<decltype(std::integral_constant<int, G::Diversity::MOVES>::value), int>::value &&
    std::is_void<decltype(G::Diversity::statistics(std::declval<const P<G>&>(), 0, (double*)nullptr))>::value &&
    std::is_constructible<typename G::Diversity::Normalizer, const double*, const double*>::value &&
    std::is_void<decltype(std::declval<const typename G::Diversity::Normalizer&>().z(
      (const double*)nullptr, (double*)nullptr))>::value>> : std::true_type {};
}

//The game's extended inputs (NUM_EXTENDED_SPATIAL_INPUTS, NUM_EXTENDED_GLOBAL_INPUTS): the game's, else none.
template<class E> constexpr int extendedSpatialInputs() {
  if constexpr(encoding::HasExtendedSpatialInputs<E>::value)
    return E::NUM_EXTENDED_SPATIAL_INPUTS;
  else
    return 0;
}
template<class E> constexpr int extendedGlobalInputs() {
  if constexpr(encoding::HasExtendedGlobalInputs<E>::value)
    return E::NUM_EXTENDED_GLOBAL_INPUTS;
  else
    return 0;
}
//The game's turn inputs (NUM_TURN_GLOBAL_INPUTS): the game's, else none.
template<class E> constexpr int turnGlobalInputs() {
  if constexpr(encoding::HasTurnGlobalInputs<E>::value)
    return E::NUM_TURN_GLOBAL_INPUTS;
  else
    return 0;
}
//The game's planes of closed areas (NUM_AREA_SPATIAL_INPUTS): the game's, else none.
template<class E> constexpr int areaSpatialInputs() {
  if constexpr(encoding::HasAreaSpatialInputs<E>::value)
    return E::NUM_AREA_SPATIAL_INPUTS;
  else
    return 0;
}
//The game's planes of reach (NUM_REACH_SPATIAL_INPUTS): the game's, else none.
template<class E> constexpr int reachSpatialInputs() {
  if constexpr(encoding::HasReachSpatialInputs<E>::value)
    return E::NUM_REACH_SPATIAL_INPUTS;
  else
    return 0;
}
//The game's planes of far reach (NUM_FAR_REACH_SPATIAL_INPUTS): the game's, else none.
template<class E> constexpr int farReachSpatialInputs() {
  if constexpr(encoding::HasFarReachSpatialInputs<E>::value)
    return E::NUM_FAR_REACH_SPATIAL_INPUTS;
  else
    return 0;
}

//Whether the game's draws are a class of their own, KataGo's no result (DRAWS_AS_NO_RESULT): the game's, else false.
template<class E> constexpr bool drawsAsNoResult() {
  if constexpr(encoding::HasDrawsAsNoResult<E>::value)
    return E::DRAWS_AS_NO_RESULT;
  else
    return false;
}

//The classes of the game's endings (ENDING_CLASSES): the game's, else 0, a game whose rows keep KataGo's rule.
template<class E> constexpr int endingClasses() {
  if constexpr(encoding::HasEndingClasses<E>::value)
    return E::ENDING_CLASSES;
  else
    return 0;
}
//The class of the rules' end in the view of the player mover (ending_class): the game's, else -1, none.
template<class E> int endingClass(const GameEnd& end, int mover) {
  if constexpr(encoding::HasEndingClass<E>::value)
    return E::ending_class(end, mover);
  else {
    (void)end; (void)mover;
    return -1;
  }
}
//The class c of one player's view in the other player's view (ending_class_flip): the game's, else -1, none.
template<class E> int endingClassFlip(int c) {
  if constexpr(encoding::HasEndingClassFlip<E>::value)
    return E::ending_class_flip(c);
  else {
    (void)c;
    return -1;
  }
}

//Whether the training rows hold the legal moves of their positions (LEGAL_MOVES_IN_ROWS): the game's, else false.
template<class E> constexpr bool legalMovesInRows() {
  if constexpr(encoding::HasLegalMovesInRows<E>::value)
    return E::LEGAL_MOVES_IN_ROWS;
  else
    return false;
}

//Whether the game has a canonical order of its labels (CanonicalActionMap), which the inputs version 13 reads.
template<class E> constexpr bool hasCanonicalActions() { return encoding::HasCanonicalActionMap<E>::value; }
//The network's frame of p's actions under the inputs version 13 (CanonicalActionMap): the game's, else every action
//listed at its own index.
template<class E, bool = encoding::HasCanonicalActionMap<E>::value> struct CanonicalActions {
  explicit CanonicalActions(const encoding::P<E>&) {}
  int operator()(int action) const { return action; }
  bool listed(int) const { return true; }
};
template<class E> struct CanonicalActions<E, true> : E::CanonicalActionMap {
  explicit CanonicalActions(const encoding::P<E>& p) : E::CanonicalActionMap(p) {}
};

//AZdb's statistics of a position (Diversity): the game's count, else none.
template<class E> constexpr int diversityStatistics() {
  if constexpr(encoding::HasDiversity<E>::value)
    return E::Diversity::NUM_STATISTICS;
  else
    return 0;
}
//Each player's moves in a game, the divisor of AZdb's reward (Diversity): the game's, else 1.
template<class E> constexpr int diversityMoves() {
  if constexpr(encoding::HasDiversity<E>::value)
    return E::Diversity::MOVES;
  else
    return 1;
}
//p's statistics from player's side (Diversity), diversityStatistics<E>() numbers: the game's, else none.
template<class E> void diversityStatisticsOf(const encoding::P<E>& p, int player, double* out) {
  if constexpr(encoding::HasDiversity<E>::value)
    E::Diversity::statistics(p, player, out);
  else {
    (void)p; (void)player; (void)out;
  }
}
//The statistics' normalization (Diversity::Normalizer): the game's, else none.
template<class E, bool = encoding::HasDiversity<E>::value> struct DiversityNormalizer {
  DiversityNormalizer(const double*, const double*) {}
  void z(const double*, double*) const {}
  void update(const double*, int) {}
  double mean(int) const { return 0.0; }
  double sd(int) const { return 0.0; }
};
template<class E> struct DiversityNormalizer<E, true> : E::Diversity::Normalizer {
  DiversityNormalizer(const double* mean, const double* sd) : E::Diversity::Normalizer(mean, sd) {}
};

//The slots of TARGETS that the game computes itself (training_targets): the game's, else all but the FRONT_TARGETS.
template<class E> constexpr unsigned ownTargets() {
  if constexpr(encoding::HasOwnTargets<E>::value)
    return E::OWN_TARGETS;
  else
    return E::TARGETS & ~FRONT_TARGETS;
}

template<class E> constexpr bool checkEncoding() {
  using namespace encoding;
  static_assert(HasRules<E>::value,
                "game interface, encoding part: the game lacks Rules (its rules part, with a Position)");
  static_assert(HasNumSpatialInputs<E>::value,
                "game interface, encoding part: the game lacks NUM_SPATIAL_INPUTS (constexpr int)");
  static_assert(HasNumGlobalInputs<E>::value,
                "game interface, encoding part: the game lacks NUM_GLOBAL_INPUTS (constexpr int)");
  static_assert(HasSpatialInputs<E>::value,
                "game interface, encoding part: the game lacks spatial_inputs(const Position&, const InputOptions&, "
                "set(x, y, plane))");
  static_assert(HasGlobalInputs<E>::value,
                "game interface, encoding part: the game lacks global_inputs(const Position&, const InputOptions&, "
                "float*)");
  static_assert(HasHistoryPlane<E>::value && HasNumHistoryPlanes<E>::value,
                "game interface, encoding part: the game lacks HISTORY_PLANE and NUM_HISTORY_PLANES (constexpr int, "
                "the history planes; 0 planes without history)");
  static_assert(HasInputHash<E>::value,
                "game interface, encoding part: the game lacks input_hash(const Position&) -> Hash128");
  static_assert(HasPolicyChannels<E>::value,
                "game interface, encoding part: the game lacks POLICY_CHANNELS (constexpr int)");
  static_assert(HasActionPoint<E>::value,
                "game interface, encoding part: the game lacks action_point(int action, int& x, int& y, int& channel)");
  static_assert(HasPointAction<E>::value,
                "game interface, encoding part: the game lacks point_action(int x, int y, int channel) -> int");
  static_assert(HasSymmetries<E>::value,
                "game interface, encoding part: the game lacks SYMMETRIES (constexpr unsigned)");
  static_assert(HasSymPosition<E>::value,
                "game interface, encoding part: the game lacks sym_position(const Position&, int symmetry) -> "
                "Position");
  static_assert(HasSymActionMap<E>::value,
                "game interface, encoding part: the game lacks SymActionMap (constructed from (const Position&, int "
                "symmetry), int operator()(int action) const)");
  static_assert(HasTargets<E>::value, "game interface, encoding part: the game lacks TARGETS (constexpr unsigned)");
  static_assert(HasScoreScale<E>::value, "game interface, encoding part: the game lacks SCORE_SCALE (double)");
  static_assert(HasScoreUnit<E>::value, "game interface, encoding part: the game lacks SCORE_UNIT (double)");
  static_assert(HasGameLength<E>::value, "game interface, encoding part: the game lacks GAME_LENGTH (double)");
  if constexpr(HasSymmetries<E>::value)
    static_assert((E::SYMMETRIES & 1u) != 0 && E::SYMMETRIES <= 0xFFu,
                  "game interface, encoding part: SYMMETRIES is a subset of KataGo's 8 with the identity");
  if constexpr(HasNumSpatialInputs<E>::value && HasHistoryPlane<E>::value && HasNumHistoryPlanes<E>::value)
    static_assert(E::HISTORY_PLANE >= 0 && E::NUM_HISTORY_PLANES >= 0 &&
                    E::HISTORY_PLANE + E::NUM_HISTORY_PLANES <= E::NUM_SPATIAL_INPUTS,
                  "game interface, encoding part: the history planes are planes of the game's");
  if constexpr(HasTargets<E>::value && HasOwnTargets<E>::value)
    static_assert((E::OWN_TARGETS & ~E::TARGETS) == 0 && (E::TARGETS & ~FRONT_TARGETS & ~E::OWN_TARGETS) == 0,
                  "game interface, encoding part: OWN_TARGETS holds slots of TARGETS only, and every slot of TARGETS "
                  "that the front does not compute (FRONT_TARGETS)");
  if constexpr(HasTargets<E>::value)
    static_assert(ownTargets<E>() == 0 || HasTrainingTargets<E>::value,
                  "game interface, encoding part: the game computes slots of its TARGETS itself (OWN_TARGETS, or a "
                  "slot that the front does not compute), so the game gives training_targets(positions, int "
                  "numPositions, int row, int mover, float* values) -> unsigned");
  if constexpr(HasRules<E>::value && HasPolicyChannels<E>::value) {
    using R = typename E::Rules;
    if constexpr(rules::HasMaxBoardLen<R>::value && rules::HasNumActions<R>::value)
      static_assert(R::NUM_ACTIONS == R::MAX_BOARD_LEN * R::MAX_BOARD_LEN * E::POLICY_CHANNELS + 1,
                    "game interface, encoding part: an action is its policy index, so NUM_ACTIONS is MAX_BOARD_LEN * "
                    "MAX_BOARD_LEN * POLICY_CHANNELS + 1");
  }
  if constexpr(HasLookaheadArea<E>::value)
    static_assert(E::LOOKAHEAD_AREA > 0, "game interface, encoding part: LOOKAHEAD_AREA is positive");
  if constexpr(HasKomiArea<E>::value)
    static_assert(E::KOMI_AREA > 0, "game interface, encoding part: KOMI_AREA is positive");
  if constexpr(HasScoreTableSide<E>::value)
    static_assert(E::SCORE_TABLE_SIDE > 0, "game interface, encoding part: SCORE_TABLE_SIDE is positive");
  static_assert(HasKomiBracketStep<E>::value == HasKomiBracketLimit<E>::value,
                "game interface, encoding part: the game gives both KOMI_BRACKET_STEP and KOMI_BRACKET_LIMIT, or "
                "neither");
  if constexpr(HasKomiBracketStep<E>::value && HasKomiBracketLimit<E>::value)
    static_assert(E::KOMI_BRACKET_STEP >= 0.5 && E::KOMI_BRACKET_LIMIT >= E::KOMI_BRACKET_STEP &&
                    E::KOMI_BRACKET_STEP * 2 == (double)(long long)(E::KOMI_BRACKET_STEP * 2) &&
                    E::KOMI_BRACKET_LIMIT * 2 == (double)(long long)(E::KOMI_BRACKET_LIMIT * 2),
                  "game interface, encoding part: KOMI_BRACKET_STEP is at least half a point, KOMI_BRACKET_LIMIT is "
                  "at least KOMI_BRACKET_STEP, and both are whole or half points");
  if constexpr(HasKomiLeadStep<E>::value)
    static_assert(E::KOMI_LEAD_STEP >= 0.0 && E::KOMI_LEAD_STEP * 2 == (double)(long long)(E::KOMI_LEAD_STEP * 2),
                  "game interface, encoding part: KOMI_LEAD_STEP is 0, or whole or half points");
  if constexpr(HasLeadTargetCap<E>::value)
    static_assert(E::LEAD_TARGET_CAP > 0.0, "game interface, encoding part: LEAD_TARGET_CAP is positive");
  static_assert(HasExtendedSpatialInputs<E>::value == HasExtendedGlobalInputs<E>::value,
                "game interface, encoding part: the game gives both NUM_EXTENDED_SPATIAL_INPUTS and "
                "NUM_EXTENDED_GLOBAL_INPUTS, or neither");
  static_assert(extendedSpatialInputs<E>() >= 0 && extendedGlobalInputs<E>() >= 0,
                "game interface, encoding part: the extended inputs are 0 or more");
  static_assert(turnGlobalInputs<E>() >= 0, "game interface, encoding part: the turn inputs are 0 or more");
  static_assert(HasEndingClasses<E>::value == HasEndingClass<E>::value &&
                HasEndingClasses<E>::value == HasEndingClassFlip<E>::value,
                "game interface, encoding part: the game gives all of ENDING_CLASSES (constexpr int), "
                "ending_class(const GameEnd&, int mover) -> int and ending_class_flip(int) -> int, or none");
  if constexpr(HasRules<E>::value && HasEndingClasses<E>::value)
    static_assert(E::ENDING_CLASSES > 0 && hasGameEnd<typename E::Rules>(),
                  "game interface, encoding part: ENDING_CLASSES is positive, and the rules part gives game_end, whose "
                  "kinds the classes read");
  static_assert(areaSpatialInputs<E>() >= 0, "game interface, encoding part: the planes of closed areas are 0 or more");
  static_assert(reachSpatialInputs<E>() >= 0, "game interface, encoding part: the planes of reach are 0 or more");
  static_assert(farReachSpatialInputs<E>() >= 0, "game interface, encoding part: the planes of far reach are 0 or more");
  static_assert(farReachSpatialInputs<E>() == 0 || reachSpatialInputs<E>() > 0,
                "game interface, encoding part: the planes of far reach follow the planes of reach");
  return true;
}

//The area of KataGo's look-ahead horizons on a board of xSize x ySize: the game's, else the board's.
template<class E> constexpr double lookaheadArea(int xSize, int ySize) {
  if constexpr(encoding::HasLookaheadArea<E>::value) {
    (void)xSize;
    (void)ySize;
    return E::LOOKAHEAD_AREA;
  }
  else
    return (double)xSize * ySize;
}

//The area of KataGo's komi sampler on a board of xSize x ySize: the game's, else the board's.
template<class E> constexpr double komiArea(int xSize, int ySize) {
  if constexpr(encoding::HasKomiArea<E>::value) {
    (void)xSize;
    (void)ySize;
    return E::KOMI_AREA;
  }
  else
    return (double)xSize * ySize;
}

//The side of KataGo's table of the expected score utility, for a network's board of side boardLen: the game's, else
//the board's.
template<class E> constexpr int scoreTableSide(int boardLen) {
  if constexpr(encoding::HasScoreTableSide<E>::value) {
    (void)boardLen;
    return E::SCORE_TABLE_SIDE;
  }
  else
    return boardLen;
}

//The bracket of KataGo's even-komi search, in points: its first offset and its largest. The game's, else KataGo's.
template<class E> constexpr double komiBracketStep() {
  if constexpr(encoding::HasKomiBracketStep<E>::value)
    return E::KOMI_BRACKET_STEP;
  else
    return 1.0;
}
template<class E> constexpr double komiBracketLimit() {
  if constexpr(encoding::HasKomiBracketLimit<E>::value)
    return E::KOMI_BRACKET_LIMIT;
  else
    return 32.0;
}
//Whether the even-komi search takes its bracket's end as the even komi when the win-loss value keeps its sign up to
//the limit: KataGo's rule, for a game that keeps KataGo's bracket. A game that gives its bracket has no even komi there.
template<class E> constexpr bool komiBracketEndIsEven() { return !encoding::HasKomiBracketLimit<E>::value; }

//The step of the lead's smoothing over a coarse score, in points: the game's, else KataGo's half point times the
//game's SCORE_SCALE.
template<class E> constexpr double komiLeadStep() {
  if constexpr(encoding::HasKomiLeadStep<E>::value)
    return E::KOMI_LEAD_STEP;
  else
    return 0.5 * E::SCORE_SCALE;
}

//Whether the even-komi search keeps its even komi in the komi range and rejects a zero plateau across the bracket:
//the game's, else false, KataGo's search.
template<class E> constexpr bool evenKomiInRange() {
  if constexpr(encoding::HasEvenKomiInRange<E>::value)
    return E::EVEN_KOMI_IN_RANGE;
  else
    return false;
}

//The largest lead target of a row, in points: the game's, else scoreTargetCap, the score targets' cap
//(NNPos::SCORE_TARGET_CAP, which this header does not see).
template<class E> constexpr double leadTargetCap(double scoreTargetCap) {
  if constexpr(encoding::HasLeadTargetCap<E>::value) {
    (void)scoreTargetCap;
    return E::LEAD_TARGET_CAP;
  }
  else
    return scoreTargetCap;
}

//The game's own training targets of a row (training_targets): none for a game without own targets. values holds
//TargetValues::size(area) floats.
template<class E, class Positions>
unsigned trainingTargets(const Positions& positions, int numPositions, int row, int mover, float* values) {
  if constexpr(encoding::HasTrainingTargets<E>::value)
    return E::training_targets(positions, numPositions, row, mover, values);
  else {
    (void)positions; (void)numPositions; (void)row; (void)mover; (void)values;
    return 0;
  }
}

#undef GAMEINTERFACE_DETECT

}  // namespace GameInterface

#endif  // GAME_GAMEINTERFACE_H_
