"""The augmentation of Blueprints' and Enclosure's rows as it was before its shapes were fixed (KataGame bcef0faa,
katago/train/games): the reference of test_step_waits.py, which checks that the new one gives the same rows, bit for
bit. It moves the points that nonzero finds, or that a mask takes, one by one. On a GPU each of these makes the
trainer's main thread wait for the GPU (abscls-0mqp). Do not change it: it is not code to use."""
import torch

from katago.train.games import apply_symmetry_points
from katago.train.games.blueprints import (
    _KEY, _linear, _pixel, HAND, HAND_X, HAND_Y, LEGAL_HAND, MAX_BOARD_LEN, MY_HAND, MY_PLACES, NUM_SPATIAL_INPUTS,
    PICKED, PLACE_PLANES, POLICY_CHANNELS, THEIR_HAND, THEIR_PLACES, next_movers)
from katago.train.games.enclosure import (
    EDGE_PLANES_START, FEATURE_PLANES_START, NUM_ACTIONS, NUM_EDGE_GROUPS, NUM_OFFSETS, OFFSETS, SIZE,
    next_mover_points, player_points, tables)


# Blueprints.

def _shifts(inputs, symmetry, hand, picked=None):
    """Each row's shift of each blueprint, (q, r) tensors (N, HAND): the lowest cell of the image of the blueprint's
    cells on the hand planes ``hand`` (with the picked cell's planes ``picked``), (0, 0) for an empty blueprint."""
    n = inputs.shape[0]
    planes = [inputs[:, 1 + hand:1 + hand + HAND]]
    if picked is not None:
        planes.append(inputs[:, 1 + picked:1 + picked + HAND])
    keys = torch.full((n * HAND,), 10**9, dtype=torch.long, device=inputs.device)
    for block in planes:
        row, k, y, x = (block > 0.5).nonzero(as_tuple=True)
        q, r = _linear(x - HAND_X, y - HAND_Y, symmetry)
        keys.scatter_reduce_(0, row * HAND + k, (r + 100) * _KEY + q + 100, reduce="amin")
    empty = keys == 10**9
    mq = torch.where(empty, 0, keys % _KEY - 100).view(n, HAND)
    mr = torch.where(empty, 0, keys // _KEY - 100).view(n, HAND)
    return mq, mr


def _hand_image(x, y, symmetry, mq, mr):
    """The image of hand points (x, y), each of a blueprint whose shift is (mq, mr): the linear part, then the shift."""
    q, r = _linear(x - HAND_X, y - HAND_Y, symmetry)
    return q - mq + HAND_X, r - mr + HAND_Y


def _anchor_image(x, y, symmetry, mq, mr):
    """The image of placement anchors (x, y), each of a blueprint whose shift is (mq, mr): the pixel, then the shift."""
    x, y = _pixel(x, y, symmetry)
    return x + mq, y + mr


def _inside(x, y):
    """Whether the points (x, y) are on the board."""
    return (x >= 0) & (x < MAX_BOARD_LEN) & (y >= 0) & (y < MAX_BOARD_LEN)


def _remap_planes(out, inputs, first, count, image, symmetry, shifts):
    """Writes the image of the planes ``first`` to ``first + count - 1`` of ``inputs`` into ``out``, where they were
    pixels: ``image`` (_hand_image or _anchor_image) moves each point by the ``shifts`` of its row and of its plane's
    blueprint (the plane's offset modulo HAND)."""
    block = inputs[:, 1 + first:1 + first + count]
    out[:, 1 + first:1 + first + count] = 0
    row, j, y, x = (block > 0.5).nonzero(as_tuple=True)
    k = j % HAND
    nx, ny = image(x, y, symmetry, shifts[0][row, k], shifts[1][row, k])
    inside = _inside(nx, ny)
    out[row[inside], 1 + first + j[inside], ny[inside], nx[inside]] = block[row, j, y, x][inside]


def blueprints_inputs(binary_inputs, symmetry):
    """The input planes (N, C, y, x), with the extended planes in the rows of the inputs versions 10 and later, the
    planes of closed areas, pixels, in the rows of version 12 and later, and the planes of reach, pixels, in the rows
    of version 15."""
    if symmetry == 0:
        return binary_inputs
    out = apply_symmetry_points(binary_inputs, symmetry).clone()
    mine = _shifts(binary_inputs, symmetry, MY_HAND, PICKED)
    theirs = _shifts(binary_inputs, symmetry, THEIR_HAND)
    _remap_planes(out, binary_inputs, MY_HAND, 3 * HAND, _hand_image, symmetry, mine)
    _remap_planes(out, binary_inputs, THEIR_HAND, 3 * HAND, _hand_image, symmetry, theirs)
    _remap_planes(out, binary_inputs, PICKED, HAND, _hand_image, symmetry, mine)
    _remap_planes(out, binary_inputs, MY_PLACES, PLACE_PLANES, _anchor_image, symmetry, mine)
    _remap_planes(out, binary_inputs, THEIR_PLACES, PLACE_PLANES, _anchor_image, symmetry, theirs)
    if binary_inputs.shape[1] > 1 + NUM_SPATIAL_INPUTS:
        _remap_planes(out, binary_inputs, LEGAL_HAND, HAND, _hand_image, symmetry, mine)
    return out


def _map_policy(policy, symmetry, mine, theirs, same):
    """Policy-shaped tensors (N, C, MAX_BOARD_LEN^2 * POLICY_CHANNELS + 1) at the symmetry: channel c of row n moves
    with the mover's shifts ``mine`` where same[n, c], else with the opponent's ``theirs``. Pass stays last."""
    n, c, size = policy.shape
    points = policy[:, :, :-1].reshape(n, c, MAX_BOARD_LEN, MAX_BOARD_LEN, POLICY_CHANNELS)
    out = torch.zeros_like(points)
    row, chan, y, x, action = points.nonzero(as_tuple=True)
    values = points[row, chan, y, x, action]
    k = action % HAND
    use_mine = same[row, chan]
    mq = torch.where(use_mine, mine[0][row, k], theirs[0][row, k])
    mr = torch.where(use_mine, mine[1][row, k], theirs[1][row, k])
    ax, ay = _anchor_image(x, y, symmetry, mq, mr)
    hx, hy = _hand_image(x, y, symmetry, mq, mr)
    place = action < HAND
    nx = torch.where(place, ax, hx)
    ny = torch.where(place, ay, hy)
    inside = _inside(nx, ny)
    out.index_put_((row[inside], chan[inside], ny[inside], nx[inside], action[inside]), values[inside],
                   accumulate=True)
    return torch.cat((out.reshape(n, c, -1), policy[:, :, -1:]), dim=2)


def blueprints_policy_targets(policy, symmetry, binary_inputs, global_inputs, value_targets, global_targets):
    """The policy targets (N, 2, policy): channel 0 the mover's move, channel 1 the next move, with the frames of the
    player that next_movers names."""
    if symmetry == 0:
        return policy
    mine = _shifts(binary_inputs, symmetry, MY_HAND, PICKED)
    theirs = _shifts(binary_inputs, symmetry, THEIR_HAND)
    same_next = next_movers(value_targets, global_targets) > 0
    same = torch.stack((torch.ones_like(same_next), same_next), dim=1)
    return _map_policy(policy, symmetry, mine, theirs, same)


# Enclosure.

DOWNWARD = torch.tensor([(dx, dy) < (0, 0) for dx, dy in OFFSETS])


def _permute_edges(values, symmetry, both_ends=None):
    """values (N, G, NUM_ACTIONS) indexed by (point, offset): the images' entries. One-end rows (an edge at its
    lower end) move by canonical edge; rows with both_ends (N,) set move entry by entry (forward)."""
    forward, _, edge, _ = tables(symmetry, values.device)
    flat = values.reshape(-1, NUM_ACTIONS)
    out = torch.zeros_like(flat)
    valid = edge >= 0
    out[:, edge[valid]] = flat[:, valid]
    if both_ends is not None and bool(both_ends.any()):
        rows = both_ends.repeat_interleave(values.shape[1])  # (N * G,)
        moved = torch.zeros_like(flat[rows])
        valid = forward >= 0
        moved[:, forward[valid]] = flat[rows][:, valid]
        out[rows] = moved
    return out.view(values.shape)


def enclosure_inputs(binary_inputs, symmetry):
    """V8 spatial inputs (N, C, 19, 19)."""
    if symmetry == 0:
        return binary_inputs
    n = binary_inputs.shape[0]
    out = apply_symmetry_points(binary_inputs, symmetry).clone()
    edges = binary_inputs[:, EDGE_PLANES_START:FEATURE_PLANES_START]  # N, groups * offsets, y, x
    # N, group, offset, y, x -> N, group, (y, x, offset): the action index layout.
    edges = edges.reshape(n, NUM_EDGE_GROUPS, NUM_OFFSETS, SIZE * SIZE)
    both_ends = (edges[:, :, DOWNWARD.to(edges.device)] != 0).flatten(1).any(dim=1)  # (N,)
    edges = edges.permute(0, 1, 3, 2).reshape(n, NUM_EDGE_GROUPS, NUM_ACTIONS)
    edges = _permute_edges(edges, symmetry, both_ends)
    edges = edges.reshape(n, NUM_EDGE_GROUPS, SIZE * SIZE, NUM_OFFSETS).permute(0, 1, 3, 2).reshape(n, NUM_EDGE_GROUPS * NUM_OFFSETS, SIZE, SIZE)
    out[:, EDGE_PLANES_START:FEATURE_PLANES_START] = edges
    return out


def enclosure_policy(policy, symmetry, binary_inputs, global_inputs, points=None):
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
    valid = forward >= 0
    dest_is_point = torch.zeros(n, NUM_ACTIONS, dtype=torch.bool, device=policy.device)
    dest_is_point[:, valid] = points[:, dest[valid]]
    target = torch.where(dest_is_point, canonical, forward)  # N, actions; -1 where off the board
    moves = policy[:, :, :NUM_ACTIONS]
    index = torch.where(target >= 0, target, torch.full_like(target, NUM_ACTIONS))  # dump slot for off-board
    padded = torch.zeros(n, c, NUM_ACTIONS + 1, dtype=policy.dtype, device=policy.device)
    padded.scatter_add_(2, index.unsqueeze(1).expand(n, c, NUM_ACTIONS), moves)
    out = padded[:, :, :NUM_ACTIONS]
    return torch.cat((out, policy[:, :, NUM_ACTIONS:]), dim=2)


def enclosure_policy_targets(policy, symmetry, binary_inputs, global_inputs, value_targets, global_targets):
    """The trainer's policy targets (N, 2, NUM_ACTIONS + 1), for the positions before the symmetry: channel 0 is
    the mover's move, channel 1 the next move, which C++ lists for the next mover. Each channel maps with its own
    player's points (games/enclosure/docs/decisions/build.md, "The training's symmetry handling")."""
    if symmetry == 0:
        return policy
    first = enclosure_policy(policy[:, :1], symmetry, binary_inputs, global_inputs)
    points = next_mover_points(binary_inputs, global_inputs, value_targets, global_targets)
    second = enclosure_policy(policy[:, 1:], symmetry, binary_inputs, global_inputs, points=points)
    return torch.cat((first, second), dim=1)
