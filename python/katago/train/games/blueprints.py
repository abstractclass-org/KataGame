"""Blueprints' module for the trainer (katago/train/games/__init__.py lists the members): its facts, as the C++
encoding part gives them (game/blueprints/gameencoding.h), then the augmentation of its training rows.

The game allows 4 of KataGo's symmetries: the identity, the turn by 180 degrees (3) and two reflections (4, 7), the
ones that keep the hex neighbours on the axial square. A point of the board moves as a pixel. A blueprint moves cell
by cell (the symmetry's linear part on axial offsets) and then goes back to the site's frame, where its lowest cell
(the least r, then the least q) is at (0, 0). So:

- the hand's planes and the picked cell's planes move by the linear part and then by their blueprint's shift;
- a placement's anchor (its (0, 0) cell) moves as a pixel and then by its blueprint's shift: the image's anchor is the
  lowest image of the stamped cells;
- the policy's cells of the hand (picks, and drops after a pick) move as the hand's points, and its placements as the
  anchors.

Each row's shifts come from its own hand planes: the mover's blueprints (with the picked cell, whose blueprint keeps
its whole frame until the drop) and the opponent's. The second policy target (the next move) needs the next mover's
blueprints after the row's move, and the row says who the next mover is (next_movers). The blueprints are the row's
own, except after a drop with a move of the same player to come: the drop changes two blueprints of the mover, and the
row does not say which drop was played. So in those rows the second policy target has the weight 0 (mask_targets), at
every symmetry.

The view has an orientation (the C++ gamerules.h): self-play can turn each position's or each game's view by 60 or
120 degrees, and the row is in its view's frame, the hand's planes too. So the augmentation does not read the
orientation, and its 4 symmetries on top of the views' 3 orientations give the hex grid's 12. The second policy target
is a policy of the next position's view. When that view has another orientation (the global targets G78 and G79), the
policy lies in a turned frame that the row does not give, so it has the weight 0 too. With one orientation a game, no
row has a next view of another orientation. With the root's views in self-play, a row can have another view than the
rule's, and the writer moves the second policy target into the next mover's window in the row's orientation (the C++
view_in_frame), so G79 is G78 there too.

The extended inputs of the inputs version 10 (the C++ gameencoding.h, for bpj3): the mover's cells that the opponent's
placements in its own view take, and the minimap with each player's view on it, move as pixels (the minimap's bins of
the rules board map to bins). The legal hand actions move as the hand's points of the mover's blueprints. The window
boxes are global inputs: each box's two corners move as offsets by the symmetry's linear part, and the turn by 180
degrees and the second reflection (3 and 7) swap the corners (apply_symmetry_extended_global_inputs). The rows of the
older versions have none of these. The planes of closed areas of the inputs version 12 (the areas closed by each
player's walls) and the planes of reach of the inputs versions 15 and 16 (marks on each player's stars) are points of
the board, so they move as pixels too.

The inputs version 13 has each hand in a canonical order (the C++ gameencoding.h, HandOrder): each blueprint's planes,
its policy channels and the pick's global input are at its slot of an order of the blueprints' cells, not at its
number. The order does not depend on the board's frame (the counts of cells, stars and walls, then the shape up to the
hex grid's 12 symmetries), so the image of a row at a symmetry has its blueprints at the same slots: the augmentation
maps the rows of version 13 as those of version 12. The rows' blueprints and their shifts are then in that order.

The value targets are points of the row's view, so they move as pixels: the final board (C0), the cells captured
before the game's end (C1), the stars 4 and 16 moves later (C2-3), where the points are earned (C4), and the cells
that go in the rest of the mover's turn (C5, the opponent's cells) and in the opponent's next turn (C6, the mover's
cells). The loss of C5-6 reads only the cells that can go: the row's cells of that player that are not walls
(income_mask). The loss of C1 reads only the row's cells that are not walls: the others hold the class 2, which it
leaves out. Each row trains the targets that its version has (G77, gameencoding.h): the rows of versions 0 and 1 have
the flag C68 and the weight C34 at 0, so no loss reads their C1 or C4.
"""

import torch

from . import (TARGET_FUTURE_PIECES, TARGET_INCOME, TARGET_OWNERSHIP, TARGET_SCORING, TARGET_SEKI,
               apply_symmetry_points)

# The members of the game's module (C++ game/blueprints/gameencoding.h).
NAME = "blueprints"
MAX_BOARD_LEN = 67       # the view: |q|, |r| <= 33 from the mover's window, which follows its play (gamerules.h)
POLICY_CHANNELS = 6      # place blueprint 1-3, then a cell of blueprint 1-3 (a pick, or a drop after a pick)
NUM_SPATIAL_INPUTS = 89  # 90 with the on-board plane
NUM_GLOBAL_INPUTS = 22   # the last, 21: the mover's effective margin (with the komi) / 1000
HISTORY_PLANE = 81       # the points that each of the last 4 actions (turns in V11) stamped and took, newest first
NUM_HISTORY_PLANES = 8
SYMMETRIES = (1 << 0) | (1 << 3) | (1 << 4) | (1 << 7)
# C0: the final board (+1 the mover's cells, -1 the opponent's). C1: the cells captured before the game's end. C2-3: the
# stars 4 and 16 moves later. C4: where the points are earned. C5-6: the cells that go in the rest of the mover's turn
# and in the opponent's next turn.
TARGETS = TARGET_OWNERSHIP | TARGET_SEKI | TARGET_FUTURE_PIECES | TARGET_SCORING | TARGET_INCOME
SCORE_SCALE = 20.0       # people's median |margin|, 409 points, / KataGo's score multiplier of 20 (gameencoding.h)
GAME_LENGTH = 132.0      # the actions of a game: 120 of the site's moves, and one more for each edit (C++)
# KataGo's spatial losses read the board's area as the area of play: nearly every one of Go's 361 points ends owned. The
# view's 4,489 hexes hold the window, and about 360 of them hold a cell at the game's end (bpj3's rows: a mean of 363,
# a median of 361). So the ownership (C0), the future positions (C2-3) and the scoring slot (C4) read 361 hexes. C1 and
# C5-6 average over their own cells.
LOSS_AREA = 361.0
# Every coefficient is KataGo's or Enclosure's (LOSS_COEFFICIENTS' defaults). C4 (the points earned) and C2-3 (the
# stars later) are the targets closest to how the game is won, and at KataGo's 0.25 they barely pull the trunk. But a
# larger coefficient takes their own head weights past the trainer's step: C2-3's are at the limit at 0.25 already,
# and C4's reach 0.91 of it at 25. So their heads send N times their gradient into the layers that they share with
# the others (SHARED_GRADIENT_SCALES), and their own weights train as at 0.25: each pulls the trunk about as hard as
# C1 (the engine repository's games/blueprints/docs/decisions/training.md, "C4 and C2-3: the heads' own weights limit
# their coefficients", and "C4 and C2-3 pull the trunk through their shared gradient scales").
SHARED_GRADIENT_SCALES = {"scoring": 400.0, "futurepos": 2.0}

# The encoding's facts that the augmentation reads (gamerules.h, gameencoding.h). A plane's index in a batch is
# 1 + its index here: KataGo's on-board plane comes first.
VIEW_RADIUS, HAND, HAND_X, HAND_Y = 33, 3, 33, 1
MINE, THEIRS = 0, 3                # each player's cells, + 0 plain, + 1 star, + 2 wall
# A player's placements, + level * HAND + k for blueprint k: fits (level 0), takes at least 1 to 4 enemy stars (levels
# 1 to 4), scores at least 25, 100 and 400 points (levels 5 to 7). All of them are anchors.
MY_PLACES, THEIR_PLACES = 10, 34
STAR_LEVELS, NUM_POINT_LEVELS = 4, 3
PLACE_PLANES = (1 + STAR_LEVELS + NUM_POINT_LEVELS) * HAND
MY_HAND, THEIR_HAND = 60, 69       # + k: cells, + 3 + k: stars, + 6 + k: walls
PICKED = 78                        # + k: the picked cell of blueprint k
PICKED_INPUT = 9                   # the global input: 1 while a pick waits for its drop
NEXT_POLICY_WEIGHT = 28            # the global target: the weight of the second policy target (KataGo's C28)
# Who makes the next move (+1 the row's mover, -1 the opponent, 0 none): the global target G76 in the rows of the
# targets' version 1 or later (G77), and the value targets' slot C1 in older rows, on every point. From version 2, C1
# holds the cells captured before the game's end.
NEXT_MOVER_TARGET, TARGETS_VERSION_TARGET, NEXT_MOVER_SLOT = 76, 77, 1
# The orientations of the row's view and of the next position's view (0 to 5, both 0 in the rows from before the
# orientations): the global targets G78 and G79.
ORIENTATION_TARGET, NEXT_ORIENTATION_TARGET = 78, 79
# The extended inputs (the inputs version 10): the planes after the game's 89, and the global inputs after V9's.
NUM_EXTENDED_SPATIAL_INPUTS = 12
NUM_EXTENDED_GLOBAL_INPUTS = 20
MINE_THREATENED = 89               # the mover's cells that the opponent's placements in its own view take
LEGAL_HAND = 90                    # + k: the hand's points of blueprint k where a pick or a drop is legal now
MINIMAP = 93                       # + 3 * side + type (side 0 the mover's): the minimap's bins that hold such a cell
MY_WINDOW, THEIR_WINDOW = 99, 100  # the minimap's bins that each player's view meets
BOX_FIELDS = 5                     # a window box: 1 when there, then its corners' x0, x1, y0, y1 / 67
# The turn inputs (the inputs version 11): after the extended global inputs, for each of the last 4 turns (the newest
# first, the turn in progress) and each of its 2 moves in their order, 1 when the move was an edit. The history planes
# then show the last turns in place of the last actions: turn h's in the planes of action h.
NUM_TURN_GLOBAL_INPUTS = 8
NUM_HISTORY_TURNS = 4
# The planes of closed areas (the inputs version 12), after the extended planes: the hexes of the areas closed by the
# mover's walls and by the opponent's walls. They move as pixels.
NUM_AREA_SPATIAL_INPUTS = 2
MY_CLOSED, THEIR_CLOSED = 101, 102
# The planes of reach (the inputs version 15), after the planes of closed areas: MY_REACH + i marks each of the mover's
# stars that the opponent needs more than REACH_LEVELS[i] placements to capture, THEIR_REACH + i each of the opponent's
# stars by the mover's placements, and REACH_UNKNOWN each star whose reach is not known (the C++ write_reach). They move
# as pixels.
NUM_REACH_SPATIAL_INPUTS = 9
REACH_LEVELS = (1, 2, 3, 6)
MY_REACH, THEIR_REACH, REACH_UNKNOWN = 103, 107, 111
# The planes of far reach (the inputs version 16), after the planes of reach: MY_FAR_REACH + i marks each of the mover's
# stars that the opponent needs more than FAR_REACH_LEVELS[i] placements to capture, MY_FAR_REACH + FAR_NEVER each that
# no chain of its placements reaches (on the levels too), and THEIR_FAR_REACH the opponent's stars alike. They move as
# pixels.
NUM_FAR_REACH_SPATIAL_INPUTS = 6
FAR_REACH_LEVELS, FAR_NEVER = (9, 12), 2
MY_FAR_REACH, THEIR_FAR_REACH = 112, 115
# The inputs version 13 reads each hand in an order of its blueprints' cells (the module's docstring).
CANONICAL_LABELS = True
_KEY = 1000                        # a cell's (r, q) as one integer, for the lowest cell: (r + 100) * _KEY + q + 100


def _linear(q, r, symmetry):
    """The symmetry's linear part on axial offsets (C++ sym_offset): flip x, flip y, then transpose."""
    if symmetry & 2:
        q = -q
    if symmetry & 1:
        r = -r
    if symmetry & 4:
        q, r = r, q
    return q, r


def _pixel(x, y, symmetry):
    """A board point's image (C++ GameInterface::symPoint, apply_symmetry_points)."""
    last = MAX_BOARD_LEN - 1
    if symmetry & 2:
        x = last - x
    if symmetry & 1:
        y = last - y
    if symmetry & 4:
        x, y = y, x
    return x, y


def _shifts(inputs, symmetry, hand, picked=None):
    """Each row's shift of each blueprint, (q, r) tensors (N, HAND): the lowest cell of the image of the blueprint's
    cells on the hand planes ``hand`` (with the picked cell's planes ``picked``), (0, 0) for an empty blueprint."""
    cells = inputs[:, 1 + hand:1 + hand + HAND] > 0.5
    if picked is not None:
        cells = cells | (inputs[:, 1 + picked:1 + picked + HAND] > 0.5)
    points = torch.arange(MAX_BOARD_LEN, device=inputs.device)
    q, r = _linear(points[None, :] - HAND_X, points[:, None] - HAND_Y, symmetry)
    keys = torch.where(cells, (r + 100) * _KEY + q + 100, 10**9).amin(dim=(2, 3))
    empty = keys == 10**9
    return torch.where(empty, 0, keys % _KEY - 100), torch.where(empty, 0, keys // _KEY - 100)


# A point's image is its pixel's (_pixel), then a move of its row and its blueprint: an anchor's move is its blueprint's
# shift. So the planes turn whole, and then each plane moves by its own whole number of points. No shape depends on the
# rows' values (nonzero, an index by a mask), which would make the trainer's main thread wait for the GPU (abscls-0mqp).
def _hand_moves(symmetry, shifts):
    """The moves (x, y) of the hand's points, (N, HAND) each, after their pixels' symmetry, for the blueprints' shifts
    (_shifts): a hand point's image is the linear part on its offset from the hand's cell (0, 0), then the shift."""
    x, y = _pixel(HAND_X, HAND_Y, symmetry)  # where the pixels' symmetry puts the hand's cell (0, 0)
    return HAND_X - x - shifts[0], HAND_Y - y - shifts[1]


def _move_planes(planes, moves):
    """The planes (N, C, y, x), each moved by its own (x, y) of ``moves``, (N, C) tensors: a point that leaves the
    board goes, and the points that nothing reaches are 0."""
    side = torch.arange(MAX_BOARD_LEN, device=planes.device)
    x = side - moves[0][:, :, None, None]  # the point that each point reads: (N, C, 1, x) and (N, C, y, 1)
    y = side[:, None] - moves[1][:, :, None, None]
    outside = (x < 0) | (x >= MAX_BOARD_LEN) | (y < 0) | (y >= MAX_BOARD_LEN)
    source = (y * MAX_BOARD_LEN + x).masked_fill(outside, 0)
    return planes.flatten(2).gather(2, source.flatten(2)).view(planes.shape).masked_fill(outside, 0)


def _remap_planes(out, first, count, moves):
    """Moves the planes ``first`` to ``first + count - 1`` of ``out``, which holds their pixels' images, by the
    ``moves`` (x, y) of each plane's row and blueprint (the plane's offset modulo HAND)."""
    planes = slice(1 + first, 1 + first + count)
    out[:, planes] = _move_planes(out[:, planes], [move.repeat(1, count // HAND) for move in moves])


def apply_symmetry_inputs(binary_inputs, symmetry):
    """The input planes (N, C, y, x), with the extended planes in the rows of the inputs versions 10 and later, the
    planes of closed areas, pixels, in the rows of version 12 and later, and the planes of reach, pixels, in the rows
    of versions 15 and 16."""
    if symmetry == 0:
        return binary_inputs
    out = apply_symmetry_points(binary_inputs, symmetry).clone()
    mine = _shifts(binary_inputs, symmetry, MY_HAND, PICKED)
    theirs = _shifts(binary_inputs, symmetry, THEIR_HAND)
    _remap_planes(out, MY_HAND, 3 * HAND, _hand_moves(symmetry, mine))
    _remap_planes(out, THEIR_HAND, 3 * HAND, _hand_moves(symmetry, theirs))
    _remap_planes(out, PICKED, HAND, _hand_moves(symmetry, mine))
    _remap_planes(out, MY_PLACES, PLACE_PLANES, mine)
    _remap_planes(out, THEIR_PLACES, PLACE_PLANES, theirs)
    if binary_inputs.shape[1] > 1 + NUM_SPATIAL_INPUTS:
        _remap_planes(out, LEGAL_HAND, HAND, _hand_moves(symmetry, mine))
    return out


def apply_symmetry_extended_global_inputs(extended, symmetry):
    """The window boxes (N, NUM_EXTENDED_GLOBAL_INPUTS) at the symmetry: each box's corners (x0, y0) and (x1, y1) move
    by the linear part (C++ sym_offset), and the symmetries that flip both axes (3 and 7) swap the corners, as the
    image's box has the images of the other corners first (C++ box_inputs)."""
    if symmetry == 0:
        return extended
    boxes = extended.reshape(extended.shape[0], -1, BOX_FIELDS)
    x0, y0 = _linear(boxes[:, :, 1], boxes[:, :, 3], symmetry)
    x1, y1 = _linear(boxes[:, :, 2], boxes[:, :, 4], symmetry)
    if symmetry & 3 == 3:
        x0, y0, x1, y1 = x1, y1, x0, y0
    out = torch.stack((boxes[:, :, 0], x0, x1, y0, y1), dim=2)
    return out.reshape(extended.shape)


def _map_policy(policy, symmetry, mine, theirs, same):
    """Policy-shaped tensors (N, C, MAX_BOARD_LEN^2 * POLICY_CHANNELS + 1) at the symmetry: channel c of row n moves
    with the mover's shifts ``mine`` where same[n, c], else with the opponent's ``theirs``. Pass stays last."""
    n, c, _ = policy.shape
    # The planes (N * C, POLICY_CHANNELS, y, x): the placements' channels 0-2, then the hand's 3-5, of blueprints 1-3.
    planes = policy[:, :, :-1].reshape(n * c, MAX_BOARD_LEN, MAX_BOARD_LEN, POLICY_CHANNELS).permute(0, 3, 1, 2)
    shifts = [torch.where(same.unsqueeze(2), m.unsqueeze(1), t.unsqueeze(1)).view(n * c, HAND)
              for m, t in zip(mine, theirs)]
    moves = [torch.cat(move, dim=1) for move in zip(shifts, _hand_moves(symmetry, shifts))]
    out = _move_planes(apply_symmetry_points(planes, symmetry), moves).permute(0, 2, 3, 1)
    return torch.cat((out.reshape(n, c, -1), policy[:, :, -1:]), dim=2)


def apply_symmetry_policy(policy, symmetry, binary_inputs, global_inputs):
    """A policy of the mover's moves (N, C, policy): the q-value targets."""
    if symmetry == 0:
        return policy
    mine = _shifts(binary_inputs, symmetry, MY_HAND, PICKED)
    theirs = _shifts(binary_inputs, symmetry, THEIR_HAND)
    same = torch.ones(policy.shape[:2], dtype=torch.bool, device=policy.device)
    return _map_policy(policy, symmetry, mine, theirs, same)


def next_movers(value_targets, global_targets):
    """Who makes each row's next move (N,): +1 the row's mover, -1 the opponent, 0 none (C++ training_targets; no loss
    reads it). G76 in the rows of the targets' version 1 or later (G77), the slot C1 in older rows. Torch tensors or
    numpy arrays."""
    new = global_targets[:, TARGETS_VERSION_TARGET] >= 1
    return new * global_targets[:, NEXT_MOVER_TARGET] + ~new * value_targets[:, NEXT_MOVER_SLOT, 0, 0]


def apply_symmetry_policy_targets(policy, symmetry, binary_inputs, global_inputs, value_targets, global_targets):
    """The policy targets (N, 2, policy): channel 0 the mover's move, channel 1 the next move, with the frames of the
    player that next_movers names."""
    if symmetry == 0:
        return policy
    mine = _shifts(binary_inputs, symmetry, MY_HAND, PICKED)
    theirs = _shifts(binary_inputs, symmetry, THEIR_HAND)
    same_next = next_movers(value_targets, global_targets) > 0
    same = torch.stack((torch.ones_like(same_next), same_next), dim=1)
    return _map_policy(policy, symmetry, mine, theirs, same)


def mask_targets(binary_inputs, global_inputs, value_targets, global_targets):
    """The rows' global targets (N, 80): the weight of the second policy target is 0 in the rows of a drop (a pick
    waits for its drop) with a move of the same player to come, and in the rows whose next position's view has another
    orientation: the row does not give that target's frames (the module's docstring). That weight also weighs the
    target's soft loss."""
    unmapped = (global_inputs[:, PICKED_INPUT] > 0.5) & (next_movers(value_targets, global_targets) > 0)
    unmapped |= global_targets[:, ORIENTATION_TARGET] != global_targets[:, NEXT_ORIENTATION_TARGET]
    out = global_targets.clone()
    out[:, NEXT_POLICY_WEIGHT].masked_fill_(unmapped, 0.0)
    return out


def legal_moves(binary_inputs, global_inputs):
    """The moves that the rows' inputs make legal (N, MAX_BOARD_LEN^2 * POLICY_CHANNELS + 1), from the rows as read: a
    placement of blueprint k on its plane of anchors that fit (MY_PLACES + k) while no pick waits for its drop, and a
    pick or a drop of blueprint k on its plane of legal hand actions (LEGAL_HAND + k). The pass is never legal: no row
    has a pass target (the engine repository's games/blueprints/tools/check_rows.py checks the targets against the
    same planes). None for the rows before the inputs version 10, which have no plane of legal hand actions."""
    planes = binary_inputs[:, 1:]
    if planes.shape[1] < LEGAL_HAND + HAND:
        return None
    n = planes.shape[0]
    waiting = global_inputs[:, PICKED_INPUT] > 0.5
    places = (planes[:, MY_PLACES:MY_PLACES + HAND] > 0.5) & ~waiting[:, None, None, None]
    hand = planes[:, LEGAL_HAND:LEGAL_HAND + HAND] > 0.5
    moves = torch.cat((places, hand), dim=1).permute(0, 2, 3, 1).reshape(n, -1)  # (N, y * x * channel)
    return torch.cat((moves, torch.zeros(n, 1, dtype=torch.bool, device=moves.device)), dim=1)


def income_mask(binary_inputs):
    """The points where the loss of C5-6 reads the target (N, 2, y, x): the row's cells that can go, not walls. C5 the
    opponent's, C6 the mover's (the input planes of the cells, which move as pixels)."""
    planes = binary_inputs[:, 1:]
    return torch.stack((planes[:, THEIRS] + planes[:, THEIRS + 1], planes[:, MINE] + planes[:, MINE + 1]), dim=1)
