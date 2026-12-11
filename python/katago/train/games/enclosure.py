"""Enclosure's module for the trainer (katago/train/games/__init__.py lists the members): its facts, then the board
symmetries of its training rows (KataGo's random symmetry augmentation).

KataGo mirrors and rotates every plane as pixels. In Enclosure an edge is stored at its lower end (the
canonical endpoint, lexicographic in (x, y)) in the plane of its offset, so under a flip an edge can move
to its other end and change offset: the edge planes and the policy are permuted as a whole, not pixel by
pixel. Point planes (on board, feature planes, ownership and the other value targets) transform as pixels.

Rows written with ENCLOSURE_EDGE_BOTH_ENDS (owner, 2026-10-03) also mark each edge at its upper end, in the
opposite offset's plane. Their edge planes are a plain permutation (each entry to its source's image, as a
move from the source), told apart row by row by any entry in a downward offset, which one-end rows never set:
old and new rows share the training window.

Symmetries are numbered as the C++ SymmetryHelpers: bit 0 flips y, bit 1 flips x, bit 2 transposes, applied
in that order. The images agree with the C++ game's sym_position and SymActionMap (SymmetryHelpers::getSymBoard
and getSymMoveLoc, checked by enclosure_symmetry_check.py against testsymmetry -dump).
"""

import functools

import numpy as np
import torch

from . import (TARGET_FUTURE_PIECES, TARGET_INCOME, TARGET_NEXT_PIECES, TARGET_OWNERSHIP, TARGET_SCORING,
               TARGET_SEKI, apply_symmetry_points)

SIZE = 19
NUM_SYMMETRIES = 8
NUM_OFFSETS = 48
OFFSETS = [(dx, dy) for dx in range(-3, 4) for dy in range(-3, 4) if (dx, dy) != (0, 0)]
OFFSET_INDEX = {o: k for k, o in enumerate(OFFSETS)}
NUM_ACTIONS = SIZE * SIZE * NUM_OFFSETS   # Pass is the next index.

# V8 spatial inputs (NNInputs::NUM_FEATURES_SPATIAL_V8): on board, then 4 groups of edge planes, then the
# feature planes, whose plane 9 * player + 0 marks that player's points.
EDGE_PLANES_START = 1
NUM_EDGE_GROUPS = 4
FEATURE_PLANES_START = EDGE_PLANES_START + NUM_EDGE_GROUPS * NUM_OFFSETS
NUM_FEATURE_PLANES = 22
FEATURES_PER_PLAYER = 9

# The members of the game's module (C++ game/enclosure/gameencoding.h).
NAME = "enclosure"
MAX_BOARD_LEN = SIZE
POLICY_CHANNELS = NUM_OFFSETS   # a move is an edge: its source point and its offset
NUM_SPATIAL_INPUTS = NUM_EDGE_GROUPS * NUM_OFFSETS + NUM_FEATURE_PLANES   # 214, 215 with the on-board plane
NUM_GLOBAL_INPUTS = 5
# The last 4 feature planes mark the edges placed 2-5 turns ago, newest first. The observation's current- and
# previous-turn edge planes carry the invincible and placed edges and are not history.
NUM_HISTORY_PLANES = 4
HISTORY_PLANE = NUM_SPATIAL_INPUTS - NUM_HISTORY_PLANES
SYMMETRIES = 0xFF
# C0 holds the future occupancy, C1 the edges that get cut, C5-6 the territory income (ENCLOSURE.md, "Spatial
# targets").
TARGETS = (TARGET_OWNERSHIP | TARGET_SEKI | TARGET_FUTURE_PIECES | TARGET_SCORING | TARGET_INCOME |
           TARGET_NEXT_PIECES)
# The score scale (ENCLOSURE.md, "Score scale"): Enclosure's score spread against Go's, from the measured margins.
SCORE_SCALE = 12.0
GAME_LENGTH = 120.0   # edges in a game


def sym_xy(x, y, symmetry):
    if symmetry & 2:
        x = SIZE - 1 - x
    if symmetry & 1:
        y = SIZE - 1 - y
    if symmetry & 4:
        x, y = y, x
    return x, y


def action_of(x, y, dx, dy):
    return (y * SIZE + x) * NUM_OFFSETS + OFFSET_INDEX[(dx, dy)]


def _tables(symmetry):
    """Per action (source, offset) with both ends on the board: its image from the image of the source
    (forward) and from the image's lower end (canonical), and its destination point; -1 off the board.
    Stored edges (lower end first) use edge: the canonical image, only for actions from their lower end."""
    forward = np.full(NUM_ACTIONS, -1, np.int64)
    canonical = np.full(NUM_ACTIONS, -1, np.int64)
    edge = np.full(NUM_ACTIONS, -1, np.int64)
    dest = np.full(NUM_ACTIONS, -1, np.int64)
    for y in range(SIZE):
        for x in range(SIZE):
            for k, (dx, dy) in enumerate(OFFSETS):
                bx, by = x + dx, y + dy
                if not (0 <= bx < SIZE and 0 <= by < SIZE):
                    continue
                a = (y * SIZE + x) * NUM_OFFSETS + k
                lower = (x, y) < (bx, by)
                sax, say = sym_xy(x, y, symmetry)
                sbx, sby = sym_xy(bx, by, symmetry)
                forward[a] = action_of(sax, say, sbx - sax, sby - say)
                if (sbx, sby) < (sax, say):
                    sax, say, sbx, sby = sbx, sby, sax, say
                canonical[a] = action_of(sax, say, sbx - sax, sby - say)
                if lower:
                    edge[a] = canonical[a]
                dest[a] = by * SIZE + bx
    return forward, canonical, edge, dest


_TABLES = {}


def tables(symmetry, device):
    key = (symmetry, str(device))
    if key not in _TABLES:
        _TABLES[key] = tuple(torch.from_numpy(t).to(device) for t in _tables(symmetry))
    return _TABLES[key]


# Offsets toward a lexicographically lower point: only an edge's upper end is stored in them.
DOWNWARD = [k for k, (dx, dy) in enumerate(OFFSETS) if (dx, dy) < (0, 0)]


# The indices that the edge planes' augmentation reads, on the device once for each symmetry. An index by a mask, by a
# list or by a tensor of the CPU makes the trainer's main thread wait for the GPU at each batch (abscls-0mqp).
@functools.lru_cache(maxsize=None)
def _edge_indices(symmetry, device):
    """((from, to) of the forward moves, (from, to) of the canonical edges, the downward offsets): the actions with a
    place in tables' forward and edge, and that place."""
    forward, _, edge, _ = _tables(symmetry)
    moves = []
    for table in (forward, edge):
        start = np.flatnonzero(table >= 0)
        moves.append((torch.from_numpy(start).to(device), torch.from_numpy(table[start]).to(device)))
    return (*moves, torch.tensor(DOWNWARD, device=device))


def _permute_edges(values, symmetry, both_ends):
    """values (N, G, NUM_ACTIONS) indexed by (point, offset): the images' entries. One-end rows (an edge at its
    lower end) move by canonical edge; rows with both_ends (N,) set move entry by entry (forward)."""
    forward, edge, _ = _edge_indices(symmetry, values.device)
    one_end, moved = torch.zeros_like(values), torch.zeros_like(values)
    one_end[:, :, edge[1]] = values[:, :, edge[0]]
    moved[:, :, forward[1]] = values[:, :, forward[0]]
    return torch.where(both_ends[:, None, None], moved, one_end)


def apply_symmetry_inputs(binary_inputs, symmetry):
    """V8 spatial inputs (N, C, 19, 19)."""
    if symmetry == 0:
        return binary_inputs
    n = binary_inputs.shape[0]
    out = apply_symmetry_points(binary_inputs, symmetry).clone()
    edges = binary_inputs[:, EDGE_PLANES_START:FEATURE_PLANES_START]  # N, groups * offsets, y, x
    # N, group, offset, y, x -> N, group, (y, x, offset): the action index layout.
    edges = edges.reshape(n, NUM_EDGE_GROUPS, NUM_OFFSETS, SIZE * SIZE)
    downward = _edge_indices(symmetry, edges.device)[2]
    both_ends = (edges[:, :, downward] != 0).flatten(1).any(dim=1)  # (N,)
    edges = edges.permute(0, 1, 3, 2).reshape(n, NUM_EDGE_GROUPS, NUM_ACTIONS)
    edges = _permute_edges(edges, symmetry, both_ends)
    edges = edges.reshape(n, NUM_EDGE_GROUPS, SIZE * SIZE, NUM_OFFSETS).permute(0, 1, 3, 2).reshape(n, NUM_EDGE_GROUPS * NUM_OFFSETS, SIZE, SIZE)
    out[:, EDGE_PLANES_START:FEATURE_PLANES_START] = edges
    return out


def player_points(binary_inputs, player):
    """(N, points) bool: the points of player (N,; 0 blue, 1 red) in the inputs' feature planes."""
    n = binary_inputs.shape[0]
    point_planes = binary_inputs[:, FEATURE_PLANES_START:FEATURE_PLANES_START + 2 * FEATURES_PER_PLAYER:FEATURES_PER_PLAYER]
    return point_planes[torch.arange(n, device=binary_inputs.device), player].reshape(n, SIZE * SIZE) > 0.5


def apply_symmetry_policy(policy, symmetry, binary_inputs, global_inputs, points=None):
    """Policy-shaped targets (N, C, NUM_ACTIONS + 1), pass last, for the positions of binary_inputs (before
    the symmetry). A move between two of its player's points is listed from its lower end, so its image is
    listed from the image's lower end; any other move from the image of its source (the player's point).
    The player is the mover, whose points the inputs hold; points, an (N, 361) bool, gives another player's."""
    if symmetry == 0:
        return policy
    n, c, _ = policy.shape
    forward, canonical, _, dest = tables(symmetry, policy.device)
    if points is None:
        points = player_points(binary_inputs, global_inputs[:, 0].round().long())  # the mover: 0 blue, 1 red
    dest_is_point = points[:, dest.clamp(min=0)] & (forward >= 0)
    target = torch.where(dest_is_point, canonical, forward)  # N, actions; -1 where off the board
    moves = policy[:, :, :NUM_ACTIONS]
    index = torch.where(target >= 0, target, torch.full_like(target, NUM_ACTIONS))  # dump slot for off-board
    padded = torch.zeros(n, c, NUM_ACTIONS + 1, dtype=policy.dtype, device=policy.device)
    padded.scatter_add_(2, index.unsqueeze(1).expand(n, c, NUM_ACTIONS), moves)
    out = padded[:, :, :NUM_ACTIONS]
    return torch.cat((out, policy[:, :, NUM_ACTIONS:]), dim=2)


NEXT_POINTS_PLANE = 7   # valueTargetsNCHW C7: the next mover's points after the row's move (trainingwrite.h)
NEXT_POINTS_FLAG = 75   # globalTargetsNC C75: 1 if C7 holds them


def next_mover_points(binary_inputs, global_inputs, value_targets, global_targets):
    """(N, points) bool: the points of policy channel 1's player in the position after the row's move. From
    valueTargetsNCHW C7 where C75 flags it. Otherwise from the inputs: the opponent's points after a turn's last
    edge, the mover's after its first (rows written before C7; a point that the row's own move creates is missing)."""
    player = global_inputs[:, 0].round().long()
    last_edge = global_inputs[:, 1] < 0.75  # one edge left in the turn (the edges left / 2): the opponent moves next
    points = player_points(binary_inputs, torch.where(last_edge, 1 - player, player))
    if value_targets.shape[1] > NEXT_POINTS_PLANE and global_targets.shape[1] > NEXT_POINTS_FLAG:
        n = binary_inputs.shape[0]
        written = global_targets[:, NEXT_POINTS_FLAG] > 0.5
        plane = value_targets[:, NEXT_POINTS_PLANE].reshape(n, SIZE * SIZE) > 0.5
        points = torch.where(written.unsqueeze(1), plane, points)
    return points


def apply_symmetry_policy_targets(policy, symmetry, binary_inputs, global_inputs, value_targets, global_targets):
    """The trainer's policy targets (N, 2, NUM_ACTIONS + 1), for the positions before the symmetry: channel 0 is
    the mover's move, channel 1 the next move, which C++ lists for the next mover. Each channel maps with its own
    player's points (games/enclosure/docs/decisions/build.md, "The training's symmetry handling")."""
    if symmetry == 0:
        return policy
    first = apply_symmetry_policy(policy[:, :1], symmetry, binary_inputs, global_inputs)
    points = next_mover_points(binary_inputs, global_inputs, value_targets, global_targets)
    second = apply_symmetry_policy(policy[:, 1:], symmetry, binary_inputs, global_inputs, points=points)
    return torch.cat((first, second), dim=1)
