import logging
import os

import numpy as np
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional

from ..train import games
from ..train import modelconfigs

# Needs to be kept in sync with GLOBAL_TARGET_NUM_CHANNELS in trainingwrite.cpp C++ code among other places.
# Data format version 2 files (recorded in channel 63 of each row) had only 64 channels; they are zero-padded
# up to this width when loading, which correctly encodes "not reanalyzed" for the version 3 channels. KataGame fork
# (2026-10-29): the rows of the inputs version 14 add AZdb's 4 targets of the intrinsic value head (C80-83, C++
# GLOBAL_TARGET_NUM_CHANNELS_V14). The rows of earlier versions have 80 channels, zero-padded here: their weights C81
# and C83 are 0.
GLOBAL_TARGETS_NC_CHANNELS = 84

def pad_global_targets_nc(globalTargetsNC: np.ndarray) -> np.ndarray:
    """Zero-pad older-format globalTargetsNC rows up to the current channel count."""
    num_channels = globalTargetsNC.shape[1]
    if num_channels == GLOBAL_TARGETS_NC_CHANNELS:
        return globalTargetsNC
    assert num_channels < GLOBAL_TARGETS_NC_CHANNELS, f"globalTargetsNC has {num_channels} channels, more than the expected {GLOBAL_TARGETS_NC_CHANNELS}"
    padded = np.zeros((globalTargetsNC.shape[0], GLOBAL_TARGETS_NC_CHANNELS), dtype=globalTargetsNC.dtype)
    padded[:, :num_channels] = globalTargetsNC
    return padded

# Enclosure fork (2026-10-13): the C++ V9 rows add the playout doubling advantage as 2 global inputs after the game's
# (Enclosure: 5, modelconfigs.get_inputs_version). Rows written before have the game's alone and are zero-padded, as
# rows with no advantage are. A model with the game's inputs alone reads the first ones of a V9 row: it has no inputs
# for the advantage. KataGame fork (2026-10-27): it fits any array on dimension 1, the planes too
# (fit_binary_input_nchw).
def fit_global_input_nc(globalInputNC: np.ndarray, num_global_features: int) -> np.ndarray:
    num_channels = globalInputNC.shape[1]
    if num_channels == num_global_features:
        return globalInputNC
    if num_channels > num_global_features:
        return globalInputNC[:, :num_global_features]
    padded = np.zeros((globalInputNC.shape[0], num_global_features, *globalInputNC.shape[2:]), dtype=globalInputNC.dtype)
    padded[:, :num_channels] = globalInputNC
    return padded

# KataGame fork (2026-10-27): the rows of the inputs version 12 are version 11's with the game's planes of closed areas
# after them (games.area_spatial_inputs). A model of version 12 reads a row of version 11 with those planes at 0, and a
# model of version 11 reads the first planes of a row of version 12, as fit_global_input_nc fits the global inputs. So
# a run switches versions with a converted checkpoint (add_extended_inputs.py) while its window holds rows of both. The
# converted weights of those planes start at 0, and a plane at 0 gives its weights no gradient, so the rows of version
# 11 train them not at all. Any other count of planes stays, and the reader refuses it (the shuffle refuses files of
# other counts of planes too, but a pair of shuffle.PLANE_PADS). The planes are on dimension 1, packed or not.
# KataGame fork (2026-11-03): the rows of the inputs version 15 are version 14's with the game's planes of reach
# after them (games.reach_spatial_inputs), which fit in the same way: a model of version 15 reads a row of version 14
# with those planes at 0, and a model of version 14 reads the first planes of a row of version 15. A model of version
# 15 refuses the rows of the versions before 14 for their global inputs (read_npz_training_data). KataGame fork
# (2026-12-11): the rows of the inputs version 16 are version 15's with the game's planes of far reach after them
# (games.far_reach_spatial_inputs). A model of version 15 reads the first planes of a row of version 16. A model of
# version 16 refuses the rows of version 15: those planes at 0 would say that no piece is far, beside the rows where
# they mark the far ones.
def fit_binary_input_nchw(binaryInputNCHWPacked: np.ndarray, num_bin_features: int, game) -> np.ndarray:
    fits = {games.area_spatial_inputs(game), games.reach_spatial_inputs(game)} - {0}
    far_reach = games.far_reach_spatial_inputs(game)
    more = binaryInputNCHWPacked.shape[1] - num_bin_features  # the planes that the rows have and the model does not
    if abs(more) not in fits and (far_reach == 0 or more != far_reach):
        return binaryInputNCHWPacked
    return fit_global_input_nc(binaryInputNCHWPacked, num_bin_features)

# Enclosure fork (owner, 2026-10-03): valueTargetsNCHW gained C5-6 (the territory income), and C7 (2026-10-14: the
# next mover's points, for the symmetries of policy channel 1, not a target); rows written before have 5 or 7
# channels and are zero-padded (their C69 and C75 flags are 0, so the padding is never read).
VALUE_TARGETS_NCHW_CHANNELS = 8

def pad_value_targets_nchw(valueTargetsNCHW: np.ndarray) -> np.ndarray:
    """Zero-pad older-format valueTargetsNCHW rows up to the current channel count."""
    num_channels = valueTargetsNCHW.shape[1]
    if num_channels == VALUE_TARGETS_NCHW_CHANNELS:
        return valueTargetsNCHW
    assert num_channels < VALUE_TARGETS_NCHW_CHANNELS, f"valueTargetsNCHW has {num_channels} channels, more than the expected {VALUE_TARGETS_NCHW_CHANNELS}"
    padded = np.zeros((valueTargetsNCHW.shape[0], VALUE_TARGETS_NCHW_CHANNELS, *valueTargetsNCHW.shape[2:]), dtype=valueTargetsNCHW.dtype)
    padded[:, :num_channels] = valueTargetsNCHW
    return padded

# KataGame fork (abscls-shfz.9, abscls-shfz.33): the rows' array of a game with the member LEGAL_MOVES_IN_ROWS
# (katago/train/games): the moves that are legal, a bit for each move of the policy, as the planes are packed (C++
# legalMovesNCMovePacked), in two planes as the policy targets' two channels: plane 0 in each row's position, plane 1 in
# the position of its next move's policy target. A plane of 0 bits has no mask: plane 1 of a row without that target,
# and both planes of the rows of files without the array, which the shuffle fills with it (shuffle.py has the same
# name), and of the rows of a file that this reader reads without it.
LEGAL_MOVES_ARRAY = "legalMovesNCMovePacked"
LEGAL_MOVES_PLANES = 2
# KataGame fork (abscls-shfz.33): the array's first form, one plane a row (abscls-shfz.9). The reader refuses it, as the
# shuffle does (assert_keys): read as a file without the array, its rows would lose both floors without a word.
LEGAL_MOVES_ARRAY_ONE_PLANE = "legalMovesNMovePacked"

# The rows that check_policy_masks reads at a time: a row's moves are a byte each there, in about 8 arrays (38 MB at
# 9,181 moves).
CHECKED_ROWS_AT_A_TIME = 512

def read_legal_moves(npz_file, npz, num_samples, moves):
    """The rows' legal moves of the open file npz, packed (N, 2, (moves + 7) // 8). A file without the array gives 0
    bits: a run's window can hold rows from before the game's LEGAL_MOVES_IN_ROWS. Refuses an array of another size."""
    shape = (num_samples, LEGAL_MOVES_PLANES, games.packed_policy_len(moves))
    if LEGAL_MOVES_ARRAY not in npz.files:
        return np.zeros(shape, dtype=np.uint8)
    packed = npz[LEGAL_MOVES_ARRAY]
    if packed.dtype != np.uint8 or packed.shape != shape:
        raise ValueError(f"{npz_file}: {LEGAL_MOVES_ARRAY} is {packed.dtype} of the shape {packed.shape}, not uint8 of "
                         f"{shape}")
    return packed

def describe_row(npz_file, row, globalTargetsNC):
    """The row's name: the file, the row's index among those that this rank reads, and its turn (C51)."""
    return f"{npz_file}, row {row} (turn {int(globalTargetsNC[row, 51])} of its game)"

def check_policy_masks(npz_file, game, binaryInputNCHWPacked, policyTargetsNCMove, globalTargetsNC, legalMovesPacked):
    """Refuses, with the row's name, a row whose moves are outside a mask that the losses read: the rows' legal moves
    (legalMovesPacked, None for a game without them), in the row's position and in the next move's, and the game's
    policy_mask. A visited move outside its mask would drop its visits from the loss, and a legal move outside
    policy_mask its softmax and its floor, with no word of it. The arrays are the rows' of one rank, in their dtypes on
    disk. A policy target without a weight (C26, C28) is uniform over all moves, and no target, and a plane of 0 bits
    has no legal moves to check."""
    has_static = getattr(game, "policy_mask", None) is not None
    if not has_static and legalMovesPacked is None:
        return
    moves = policyTargetsNCMove.shape[2]
    size = game.MAX_BOARD_LEN
    for start in range(0, policyTargetsNCMove.shape[0], CHECKED_ROWS_AT_A_TIME):
        part = slice(start, start + CHECKED_ROWS_AT_A_TIME)
        targets = globalTargetsNC[part]
        visited = [(policyTargetsNCMove[part, channel] > 0) & (targets[:, weight] != 0)[:, None]
                   for channel, weight in ((0, 26), (1, 28))]
        checks = []
        if legalMovesPacked is not None:
            planes = np.unpackbits(legalMovesPacked[part], axis=2, count=moves).astype(bool)
            legal, legal_next = planes[:, 0], planes[:, 1]
            checks.append((visited[0] & ~legal & legal.any(axis=1)[:, None],
                           "has visits on a move outside its own legal moves"))
            checks.append((visited[1] & ~legal_next & legal_next.any(axis=1)[:, None],
                           "has visits of the next move outside the legal moves of its position"))
        if has_static:
            on_board = np.unpackbits(binaryInputNCHWPacked[part, 0], axis=1, count=size * size)
            static = game.policy_mask(torch.from_numpy(on_board.reshape(-1, size, size).astype(np.float32)))
            static = np.asarray(static.cpu(), dtype=bool)
            if static.shape != (targets.shape[0], moves):
                raise ValueError(f"{npz_file}: the policy_mask of the game {game.NAME!r} has the shape {static.shape}, "
                                 f"not {(targets.shape[0], moves)}")
            if legalMovesPacked is not None:
                checks.append((legal & ~static, "has a legal move outside the game's policy_mask"))
                checks.append((legal_next & ~static,
                               "has a legal move of its next move's position outside the game's policy_mask"))
            checks.append((visited[0] & ~static, "has visits on a move outside the game's policy_mask"))
            checks.append((visited[1] & ~static, "has visits of the next move outside the game's policy_mask"))
        for outside, what in checks:
            if outside.any():
                row = int(np.flatnonzero(outside.any(axis=1))[0])
                move = int(np.flatnonzero(outside[row])[0])
                if move == moves - 1:
                    where = "pass"
                else:
                    point, channel = divmod(move, game.POLICY_CHANNELS)
                    where = f"x {point % size}, y {point // size}, channel {channel}"
                raise ValueError(f"{describe_row(npz_file, start + row, globalTargetsNC)} {what}: the move {move} "
                                 f"({where})")

def check_board(npz_file, game, pos_len, binaryInputNCHWPacked, policyTargetsNCMove):
    """Refuses a caller's board (pos_len) that is not the game's module's, and rows of another network's board, or of
    another policy, than the module has: those of a binary that was built for another largest board (Tak's policy grows
    with it). Read as the module's, they would be wrong planes and wrong moves."""
    if pos_len != game.MAX_BOARD_LEN:
        raise ValueError(f"{npz_file}: read for a board of side {pos_len}, and the trainer's module of the game "
                         f"{game.NAME!r} has a board of side {game.MAX_BOARD_LEN}")
    plane_bytes = (game.MAX_BOARD_LEN ** 2 + 7) // 8
    moves = game.MAX_BOARD_LEN ** 2 * game.POLICY_CHANNELS + 1
    if binaryInputNCHWPacked.shape[2] != plane_bytes or policyTargetsNCMove.shape[2] != moves:
        raise ValueError(f"{npz_file}: rows of {binaryInputNCHWPacked.shape[2]} bytes a plane and "
                         f"{policyTargetsNCMove.shape[2]} moves, and the trainer's module of the game {game.NAME!r} "
                         f"has a board of side {game.MAX_BOARD_LEN} with {plane_bytes} and {moves}: the binary that "
                         "wrote them was built for another largest board or another game")

def check_ending_weights(npz_file, game, globalTargetsNC):
    """Refuses, with the row's name, a row of a game with classes of endings (ENDING_CLASSES) that has a score's target
    (C27) without the weight of its ending (G77): a binary without the game's classes wrote it. Its G76 and G77 are then
    the game's own columns, and the trainer would weigh the targets of every ending by them."""
    if games.ending_classes(game) == 0:
        return
    outside = (globalTargetsNC[:, 27] > 0) & (globalTargetsNC[:, games.ENDING_WEIGHT_TARGET] <= 0)
    if outside.any():
        row = int(np.flatnonzero(outside)[0])
        raise ValueError(f"{describe_row(npz_file, row, globalTargetsNC)} has a score's target (C27) and no weight of "
                         f"its ending (G77): the binary that wrote it gives the game {game.NAME!r} no classes of "
                         "endings")

def read_npz_training_data(
    npz_files,
    batch_size: int,
    world_size: int,
    rank: int,
    pos_len: int,
    device,
    randomize_symmetries: bool,
    include_meta: bool,
    model_config: modelconfigs.ModelConfig,
    prefetch_depth: int = 1,
    first_file=None,
    next_file=None,
):
    # KataGame fork (abscls-xrpd): first_file and next_file are FileAhead or None, the load of a file ahead from one
    # reader to the next (FileAhead).
    rand = np.random.default_rng(seed=list(os.urandom(12)))
    num_bin_features = modelconfigs.get_num_bin_input_features(model_config)
    num_global_features = modelconfigs.get_num_global_input_features(model_config)
    inputs_version = modelconfigs.get_inputs_version(model_config)
    # Enclosure fork: the history dropout and the symmetries are the game's (apply_history_dropout, katago/train/games).
    game = modelconfigs.get_game(model_config)
    symmetries = games.symmetries(game)
    include_legal_moves = games.legal_moves_in_rows(game)

    # Version 16 always predicts q values; version 17+ does so only when configured.
    include_qvalues = model_config["version"] == 16 or (
        model_config["version"] >= 17 and bool(model_config.get("predict_q_values"))
    )

    # KataGame fork (2026-11-02, abscls-xtoh): the files' arrays stay in their dtypes on disk (the planes' packed bits,
    # the int8 and int16 targets), about 0.21 MB a row of Blueprints in place of 2.3 MB in float32. Each batch goes to
    # the device in them, and the device expands it: unpack_binary_inputs, then float32. Both give the old values
    # exactly (bits and integers in float32), so the batches stay the same. To a GPU, each array goes through pinned
    # memory, and the main thread does not wait for the copy. Before, the loading threads expanded each file to
    # float32 (3.1 GB a file of 1,387 rows of Blueprints), and the main thread copied 290 MB a batch of 128 from
    # pageable memory (games/blueprints/docs/decisions/training.md in the engine repository, "The trainer's reader
    # feeds the GPU").
    device = torch.device(device)
    through_pinned_memory = device.type == "cuda"

    def to_device(array, rows, dtype=None):
        if array is None:
            return None
        tensor = torch.from_numpy(array[rows])
        if through_pinned_memory:
            tensor = tensor.pin_memory().to(device, non_blocking=True)
        else:
            tensor = tensor.to(device)
        return tensor if dtype is None else tensor.to(dtype)

    def load_npz_file(npz_file):
        # Select only THIS rank's rows up front, while the arrays are still in
        # their compact on-disk dtypes (packed bits / int8 / int16). They stay in
        # them: each batch expands on the device.
        with np.load(npz_file) as npz:
            num_samples = npz["globalInputNC"].shape[0]
            num_whole_steps = num_samples // (batch_size * world_size)
            used = num_whole_steps * world_size * batch_size

            def select_rank_rows(arr):
                # Keep only the rows this rank will consume:
                # reshape the used prefix to (steps, world_size, batch, ...) and
                # take this rank's slice. For world_size>1 the trailing reshape
                # forces a compact 1/world_size-size copy and lets the full
                # decompressed array be freed immediately.
                # Drop any trailing suffix that doesn't match the overall world batch size.
                arr = arr[:used]
                rest = arr.shape[1:]
                arr = arr.reshape(num_whole_steps, world_size, batch_size, *rest)
                arr = arr[:, rank]
                return arr.reshape(num_whole_steps * batch_size, *rest)

            binaryInputNCHWPacked = fit_binary_input_nchw(select_rank_rows(npz["binaryInputNCHWPacked"]), num_bin_features, game)
            globalInputNC = select_rank_rows(npz["globalInputNC"])
            # KataGame fork (2026-10-29): a model of the inputs version 14 reads the rows of its version only. A row of
            # an earlier version holds no member's latent, which fit_global_input_nc would leave at 0, no member's:
            # AZdb's run trains on its own rows only (shuffle.refuse_mixed_global_targets).
            if inputs_version >= 14 and globalInputNC.shape[1] < num_global_features:
                raise ValueError(f"{npz_file}: rows of {globalInputNC.shape[1]} global inputs, without the latent of "
                                 f"the inputs version 14 ({num_global_features})")
            globalInputNC = fit_global_input_nc(globalInputNC, num_global_features)
            # KataGame fork (2026-12-11): nor does a model of the inputs version 16 read the rows of version 15
            # (fit_binary_input_nchw).
            far_reach = games.far_reach_spatial_inputs(game) if inputs_version >= 16 else 0
            if far_reach and binaryInputNCHWPacked.shape[1] == num_bin_features - far_reach:
                raise ValueError(f"{npz_file}: rows of {binaryInputNCHWPacked.shape[1]} planes, without the planes of far "
                                 f"reach of the inputs version 16 ({num_bin_features}): write them again as version 16 "
                                 "(Blueprints: the engine repository's games/blueprints/tools/add_reach_planes.py)")
            policyTargetsNCMove = select_rank_rows(npz["policyTargetsNCMove"])
            globalTargetsNC = pad_global_targets_nc(select_rank_rows(npz["globalTargetsNC"]))
            scoreDistrN = select_rank_rows(npz["scoreDistrN"])
            valueTargetsNCHW = pad_value_targets_nchw(select_rank_rows(npz["valueTargetsNCHW"]))
            if include_meta:
                metadataInputNC = select_rank_rows(npz["metadataInputNC"])
            else:
                metadataInputNC = None
            if include_qvalues:
                qValueTargetsNCMove = select_rank_rows(npz["qValueTargetsNCMove"])
            else:
                qValueTargetsNCMove = None
            # KataGame fork (abscls-shfz.9, abscls-shfz.33): the rows' legal moves, for a game whose rows hold them, and
            # no rows of the array's first form.
            if LEGAL_MOVES_ARRAY_ONE_PLANE in npz.files:
                raise ValueError(f"{npz_file}: the rows hold {LEGAL_MOVES_ARRAY_ONE_PLANE}, the first form of the "
                                 f"legal moves (one plane a row, before abscls-shfz.33): write them again")
            legalMovesPacked = None
            if include_legal_moves:
                legalMovesPacked = select_rank_rows(
                    read_legal_moves(npz_file, npz, num_samples, policyTargetsNCMove.shape[2]))
            elif LEGAL_MOVES_ARRAY in npz.files:
                raise ValueError(f"{npz_file}: the rows hold {LEGAL_MOVES_ARRAY}, and the trainer's module of the "
                                 f"game {game.NAME!r} does not give LEGAL_MOVES_IN_ROWS")
        del npz

        assert len(binaryInputNCHWPacked.shape) == 3
        check_board(npz_file, game, pos_len, binaryInputNCHWPacked, policyTargetsNCMove)
        assert binaryInputNCHWPacked.shape[1] == num_bin_features
        assert globalInputNC.shape[1] == num_global_features
        if ENCLOSURE_ZERO_INPUT_CHANNELS:
            binaryInputNCHWPacked[:, ENCLOSURE_ZERO_INPUT_CHANNELS] = 0
        check_policy_masks(npz_file, game, binaryInputNCHWPacked, policyTargetsNCMove, globalTargetsNC,
                           legalMovesPacked)
        check_ending_weights(npz_file, game, globalTargetsNC)
        return (npz_file, binaryInputNCHWPacked, globalInputNC, policyTargetsNCMove, globalTargetsNC, scoreDistrN, valueTargetsNCHW, metadataInputNC, qValueTargetsNCMove, legalMovesPacked)

    if not npz_files:
        return

    # Prefetch up to prefetch_depth files *ahead* of the one currently being
    # consumed, so the GPU does not stall at a file boundary waiting on disk +
    # decompress for the next shard.
    # Each in-flight file holds its arrays in their on-disk dtypes in RAM,
    # so memory scales linearly with prefetch_depth
    # (times world_size, since every rank loads each file).
    prefetch_depth = max(1, prefetch_depth)
    executor = ThreadPoolExecutor(max_workers=prefetch_depth)
    try:
        # Keep a queue of in-flight loads: the head is the file being consumed,
        # and up to prefetch_depth more are loading/loaded behind it.
        pending = deque()
        next_index = 0
        first_load = first_file.take(npz_files[0]) if first_file is not None else None
        if first_load is not None:
            logging.info(f"Reading {npz_files[0]}, which the reader before loaded ahead")
            pending.append(first_load)
            next_index = 1
        del first_load  # pending holds it, so its arrays go once the reader moves past the file, as the other files'
        while next_index < len(npz_files) and len(pending) <= prefetch_depth:
            pending.append(executor.submit(load_npz_file, npz_files[next_index]))
            next_index += 1

        while pending:
            future = pending.popleft()
            (npz_file, binaryInputNCHWPacked, globalInputNC, policyTargetsNCMove, globalTargetsNC, scoreDistrN, valueTargetsNCHW, metadataInputNC, qValueTargetsNCMove, legalMovesPacked) = future.result()

            # The arrays already hold only this rank's rows (selected in load_npz_file),
            # so the first dim is num_whole_steps * batch_size.
            num_whole_steps = binaryInputNCHWPacked.shape[0] // batch_size

            logging.info(f"Beginning {npz_file} with {num_whole_steps * world_size} usable batches, my rank is {rank}")

            # Top the pipeline back up so prefetch_depth files stay in flight.
            if next_index < len(npz_files):
                logging.info(f"Preloading {npz_files[next_index]} while processing this file")
                pending.append(executor.submit(load_npz_file, npz_files[next_index]))
                next_index += 1
            elif next_file is not None:
                logging.info(f"Preloading {next_file.npz_file}, the next reader's first file, "
                             "while processing this file")
                next_file.start(executor, load_npz_file)
                next_file = None

            for n in range(num_whole_steps):
                rows = slice(n * batch_size, (n + 1) * batch_size)
                symm = symmetries[int(rand.integers(0,len(symmetries)))] if randomize_symmetries else None
                yield finish_batch(
                    game, inputs_version, symm,
                    binaryInputNCHW=unpack_binary_inputs(to_device(binaryInputNCHWPacked, rows), pos_len),
                    globalInputNC=to_device(globalInputNC, rows),
                    policyTargetsNCMove=to_device(policyTargetsNCMove, rows, torch.float32),
                    globalTargetsNC=to_device(globalTargetsNC, rows),
                    scoreDistrN=to_device(scoreDistrN, rows, torch.float32),
                    valueTargetsNCHW=to_device(valueTargetsNCHW, rows, torch.float32),
                    metadataInputNC=to_device(metadataInputNC, rows, torch.float32),
                    qValueTargetsNCMove=to_device(qValueTargetsNCMove, rows, torch.float32),
                    legalMovesNCMove=(
                        unpack_legal_moves(to_device(legalMovesPacked, rows), policyTargetsNCMove.shape[2])
                        if legalMovesPacked is not None else None),
                )
    finally:
        # KataGame fork (2026-11-02, abscls-xtoh): KataGo's reader leaves its executor's with-block, which waits for
        # every load. A reader that stops early (the validation, after its rows) drops the files still to load, and does
        # not wait for the ones in the threads: nothing reads them.
        executor.shutdown(wait=False, cancel_futures=True)


# KataGame fork (abscls-xrpd): a file that one reader loads after its own files, for the next reader to read first. The
# trainer gives it to a subepoch's reader as next_file, which starts its load in its loading thread once it has
# started the loads of all its own files, as the next file of its prefetch. And it gives it to the next subepoch's
# reader as first_file, which takes the load if the file is its own first file. The load depends on the reader's
# arguments too (the batch size, the ranks, the model's inputs), and the trainer gives each of its training readers the
# same ones. So that file loads while the subepoch before trains, and not between the subepochs with nothing ahead of it
# (games/blueprints/docs/decisions/training.md in the engine repository, "The trainer's loop between its steps"). A
# load that no reader takes is dropped.
class FileAhead:
    def __init__(self, npz_file):
        self.npz_file = npz_file
        self._load = None

    def start(self, executor, load):
        """Starts the load of the file in executor."""
        self._load = executor.submit(load, self.npz_file)

    def take(self, npz_file):
        """The load (a Future) if it is npz_file's, else None: another file, or no load started or a load cancelled.
        It gives its load once."""
        load, self._load = self._load, None
        if load is None or load.cancelled() or npz_file != self.npz_file:
            return None
        return load


# KataGame fork (abscls-0mqp): a reader's batches, with one taken ahead. The trainer calls prepare() once it has launched
# a step's backward pass, and then waits for the GPU (trainloop_helpers.detensorify_metrics). So the main thread reads the
# next batch and launches its work while the GPU runs the step, and the next step starts with its batch on the GPU. No
# thread and no second CUDA stream: the batches, the reader's draws and those of torch's generators keep their order. It
# holds one batch ahead at most, and no batch that it has given.
class OneBatchAhead:
    def __init__(self, batches):
        self._batches = iter(batches)
        self._ahead = None

    def prepare(self):
        """Takes the next batch from the reader now, if none is ahead. At the reader's end it does nothing."""
        if self._ahead is None:
            self._ahead = next(self._batches, None)

    def __iter__(self):
        return self

    def __next__(self):
        self.prepare()
        if self._ahead is None:
            raise StopIteration
        batch, self._ahead = self._ahead, None
        return batch


# KataGame fork (2026-11-02, abscls-xtoh): the reader's work on each batch, on its device: the game's masks, the history
# dropout and the symmetry symm (one of the game's, or None), then the batch's dict. metadataInputNC and
# qValueTargetsNCMove are None when the model does not read them. tests/reference_npz_reader.py, the reader before it
# kept the rows' dtypes, calls it too. legalMovesNCMove (abscls-shfz.9, abscls-shfz.33) is the rows' legal moves
# (N, 2, moves), or None for a game without them: plane 0 in the row's position and plane 1 in its next move's. The
# batch has them mapped as the policy targets of the same channels are (the policy targets' own map, in bool).
def finish_batch(game, inputs_version, symm, binaryInputNCHW, globalInputNC, policyTargetsNCMove, globalTargetsNC,
                 scoreDistrN, valueTargetsNCHW, metadataInputNC, qValueTargetsNCMove, legalMovesNCMove=None):
    # KataGame fork: the targets that the game's symmetries cannot map get weight 0, in every batch.
    globalTargetsNC = games.mask_targets(game, binaryInputNCHW, globalInputNC, valueTargetsNCHW, globalTargetsNC)
    binaryInputNCHW, globalInputNC = apply_history_dropout(game, binaryInputNCHW, globalInputNC, inputs_version)

    if symm is not None:
        # Enclosure fork: one of the game's allowed symmetries, applied by the game (katago/train/games).
        # The policy targets map with the row before the symmetry (Enclosure: an edge moves as an edge,
        # with each channel's player's points, the next mover's from valueTargetsNCHW C7).
        policyTargetsNCMove = game.apply_symmetry_policy_targets(policyTargetsNCMove, symm, binaryInputNCHW, globalInputNC, valueTargetsNCHW, globalTargetsNC)
        if qValueTargetsNCMove is not None:
            qValueTargetsNCMove = game.apply_symmetry_policy(qValueTargetsNCMove, symm, binaryInputNCHW, globalInputNC)
        if legalMovesNCMove is not None:
            # Each plane as the policy target of its channel. > 0: a game's map may add up slots that fall together.
            legalMovesNCMove = game.apply_symmetry_policy_targets(
                legalMovesNCMove.float(), symm, binaryInputNCHW, globalInputNC, valueTargetsNCHW, globalTargetsNC) > 0
        binaryInputNCHW = game.apply_symmetry_inputs(binaryInputNCHW, symm)
        # KataGame fork (2026-10-26): the extended global inputs of the inputs version 10 can name points.
        globalInputNC = games.apply_symmetry_global_inputs(game, globalInputNC, symm)
        valueTargetsNCHW = games.apply_symmetry_points(valueTargetsNCHW, symm)

    batch = dict(
        binaryInputNCHW = binaryInputNCHW.contiguous(),
        globalInputNC = globalInputNC,
        policyTargetsNCMove = policyTargetsNCMove.contiguous(),
        globalTargetsNC = globalTargetsNC,
        scoreDistrN = scoreDistrN,
        valueTargetsNCHW = valueTargetsNCHW.contiguous(),
    )
    if metadataInputNC is not None:
        batch["metadataInputNC"] = metadataInputNC
    if qValueTargetsNCMove is not None:
        batch["qValueTargetsNCMove"] = qValueTargetsNCMove.contiguous()
    if legalMovesNCMove is not None:
        batch["legalMovesNCMove"] = legalMovesNCMove.contiguous()
    return batch


# KataGame fork (2026-11-02, abscls-xtoh): np.unpackbits(packed, axis=-1) in torch, on the packed rows' device: the bits
# of each byte, the highest first.
def unpack_bits(packed):
    shifts = 7 - torch.arange(8, dtype=torch.uint8, device=packed.device)
    return torch.bitwise_right_shift(packed.unsqueeze(-1), shifts).bitwise_and_(1).flatten(-2)


def unpack_legal_moves(packed, moves):
    """KataGame fork (abscls-shfz.9): the legal moves (..., moves), as booleans, of the packed rows
    (..., (moves + 7) // 8): (N, 2, moves) of the rows' two planes."""
    return unpack_bits(packed)[..., :moves] > 0


# KataGame fork (2026-11-02, abscls-xtoh): the bits of the packed planes, cut to the board's points: the planes
# (N, C, pos_len, pos_len) in float32 of the rows (N, C, (pos_len^2 + 7) // 8).
def unpack_binary_inputs(packed, pos_len):
    bits = unpack_bits(packed)
    # The cast to float32 makes a contiguous tensor, also from a cut that is not contiguous, so the view needs no copy.
    return bits[:, :, :pos_len * pos_len].to(torch.float32).view(packed.shape[0], packed.shape[1], pos_len, pos_len)


def apply_symmetry_policy(tensor, symm, pos_len):
    """Same as apply_symmetry but also handles the pass index"""
    batch_size = tensor.shape[0]
    channels = tensor.shape[1]
    tensor_without_pass = tensor[:,:,:-1].view((batch_size, channels, pos_len, pos_len))
    tensor_transformed = apply_symmetry(tensor_without_pass, symm)
    return torch.cat((
        tensor_transformed.reshape(batch_size, channels, pos_len*pos_len),
        tensor[:,:,-1:]
    ), dim=2)

def apply_symmetry(tensor, symm):
    """
    Apply a symmetry operation to the given tensor.

    Args:
        tensor (torch.Tensor): Tensor to be rotated. (..., W, W)
        symm (int):
            0, 1, 2, 3: Rotation by symm * pi / 2 radians.
            4, 5, 6, 7: Mirror symmetry on top of rotation.
    """
    assert tensor.shape[-1] == tensor.shape[-2]

    if symm == 0:
        return tensor
    if symm == 1:
        return tensor.transpose(-2, -1).flip(-2)
    if symm == 2:
        return tensor.flip(-1).flip(-2)
    if symm == 3:
        return tensor.transpose(-2, -1).flip(-1)
    if symm == 4:
        return tensor.transpose(-2, -1)
    if symm == 5:
        return tensor.flip(-1)
    if symm == 6:
        return tensor.transpose(-2, -1).flip(-1).flip(-2)
    if symm == 7:
        return tensor.flip(-2)


def build_history_matrices(model_config: modelconfigs.ModelConfig, device):
    num_bin_features = modelconfigs.get_num_bin_input_features(model_config)
    assert num_bin_features == 22, "Currently this code is hardcoded for this many features"

    h_base = torch.diag(
        torch.tensor(
            [
                1.0,  # 0
                1.0,  # 1
                1.0,  # 2
                1.0,  # 3
                1.0,  # 4
                1.0,  # 5
                1.0,  # 6
                1.0,  # 7
                1.0,  # 8
                0.0,  # 9   Location of move 1 turn ago
                0.0,  # 10  Location of move 2 turns ago
                0.0,  # 11  Location of move 3 turns ago
                0.0,  # 12  Location of move 4 turns ago
                0.0,  # 13  Location of move 5 turns ago
                1.0,  # 14  Ladder-threatened stone
                0.0,  # 15  Ladder-threatened stone, 1 turn ago
                0.0,  # 16  Ladder-threatened stone, 2 turns ago
                1.0,  # 17
                1.0,  # 18
                1.0,  # 19
                1.0,  # 20
                1.0,  # 21
            ],
            device=device,
            requires_grad=False,
        )
    )
    # Because we have ladder features that express past states rather than past diffs,
    # the most natural encoding when we have no history is that they were always the
    # same, rather than that they were all zero. So rather than zeroing them we have no
    # history, we add entries in the matrix to copy them over.
    # By default, without history, the ladder features 15 and 16 just copy over from 14.
    h_base[14, 15] = 1.0
    h_base[14, 16] = 1.0

    h0 = torch.zeros(num_bin_features, num_bin_features, device=device, requires_grad=False)
    # When have the prev move, we enable feature 9 and 15
    h0[9, 9] = 1.0  # Enable 9 -> 9
    h0[14, 15] = -1.0  # Stop copying 14 -> 15
    h0[14, 16] = -1.0  # Stop copying 14 -> 16
    h0[15, 15] = 1.0  # Enable 15 -> 15
    h0[15, 16] = 1.0  # Start copying 15 -> 16

    h1 = torch.zeros(num_bin_features, num_bin_features, device=device, requires_grad=False)
    # When have the prevprev move, we enable feature 10 and 16
    h1[10, 10] = 1.0  # Enable 10 -> 10
    h1[15, 16] = -1.0  # Stop copying 15 -> 16
    h1[16, 16] = 1.0  # Enable 16 -> 16

    h2 = torch.zeros(num_bin_features, num_bin_features, device=device, requires_grad=False)
    h2[11, 11] = 1.0

    h3 = torch.zeros(num_bin_features, num_bin_features, device=device, requires_grad=False)
    h3[12, 12] = 1.0

    h4 = torch.zeros(num_bin_features, num_bin_features, device=device, requires_grad=False)
    h4[13, 13] = 1.0

    # (1, n_bin, n_bin)
    h_base = h_base.reshape((1, num_bin_features, num_bin_features))
    # (5, n_bin, n_bin)
    h_builder = torch.stack((h0, h1, h2, h3, h4), dim=0)

    return (h_base, h_builder)


# Enclosure fork: KataGo's random history masking (apply_history_matrices, the same draws) on the game's history
# planes (katago/train/games: Enclosure's feature planes marking the edges placed 2-5 turns ago), newest first. History
# item k is kept only if none of k+1 independent draws stops it (each with probability 0.02), so older history is
# dropped more often, and never a newer item without the older ones. The C++ evaluation without history
# (maxHistory <= 0) drops them all. A game without history planes draws nothing. KataGame fork (2026-10-27): in the rows
# of the inputs version 11 the items are the game's turns (NUM_HISTORY_TURNS), one draw each, and a turn goes with its
# planes and its turn inputs (games.turn_global_inputs), as KataGo's pass inputs go with their moves. The rows of the
# other versions keep a draw for each plane. KataGame fork (abscls-shfz.35): or for each of the game's items
# (games.history_items), whose planes go together: Tak's 5 last moves, each 2 planes (the square left, the squares
# landed).
# Enclosure fork, for input-plane comparisons (2026-10-02): ENCLOSURE_ZERO_INPUT_CHANNELS="200,201,209,210" blanks
# those spatial input channels in every row read, training and validation alike (feature planes start at 193; per
# player 9: its points, enclosed, solid, reach 1-3, unreached, held ground, its openings). Unset: no change.
ENCLOSURE_ZERO_INPUT_CHANNELS = [int(c) for c in os.environ.get("ENCLOSURE_ZERO_INPUT_CHANNELS", "").split(",") if c]

def apply_history_dropout(game, batch_binaryInputNCHW, batch_globalInputNC, inputs_version):
    num_history = game.NUM_HISTORY_PLANES
    if num_history == 0:
        return batch_binaryInputNCHW, batch_globalInputNC
    start = 1 + game.HISTORY_PLANE  # after KataGo's on-board plane
    assert start + num_history <= 1 + game.NUM_SPATIAL_INPUTS
    n = batch_binaryInputNCHW.shape[0]
    # The history's items: each plane, or under the inputs version 11 (the model's, as the reader fits the rows' global
    # inputs to it) each turn with its planes and its turn inputs, which follow the game's extended global inputs: the
    # last global inputs, but for version 14's latent after them.
    turns = games.turn_global_inputs(game) if inputs_version >= 11 else 0
    items = game.NUM_HISTORY_TURNS if turns else games.history_items(game)
    should_stop_history = torch.rand((n, items), device=batch_binaryInputNCHW.device) >= 0.98
    include_history = (torch.cumsum(should_stop_history, axis=1, dtype=torch.float32) <= 0.1).to(batch_binaryInputNCHW.dtype)
    out = batch_binaryInputNCHW.clone()
    planes = include_history.repeat_interleave(num_history // items, dim=1)  # each item's draw on its planes
    out[:, start:start + num_history] *= planes.view(n, num_history, 1, 1)
    if not turns:
        return out, batch_globalInputNC
    out_global = batch_globalInputNC.clone()
    first = games.num_global_inputs(game, 10)
    out_global[:, first:first + turns] *= include_history.repeat_interleave(turns // items, dim=1).to(batch_globalInputNC.dtype)
    return out, out_global

def apply_history_matrices(model_config, batch_binaryInputNCHW, batch_globalInputNC, batch_globalTargetsNC, h_base, h_builder):
    num_global_features = modelconfigs.get_num_global_input_features(model_config)
    # include_history = batch_globalTargetsNC[:,36:41]
    should_stop_history = torch.rand_like(batch_globalTargetsNC[:,36:41]) >= 0.98
    include_history = (torch.cumsum(should_stop_history,axis=1,dtype=torch.float32) <= 0.1).to(torch.float32)

    # include_history: (N, 5)
    # bi * ijk -> bjk, (N, 5) * (5, n_bin, n_bin) -> (N, n_bin, n_bin)
    h_matrix = h_base + torch.einsum("bi,ijk->bjk", include_history, h_builder)


    # batch_binaryInputNCHW: (N, n_bin_in, 19, 19)
    # h_matrix: (N, n_bin_in, n_bin_out)
    # Result: (N, n_bin_out, 19, 19)
    batch_binaryInputNCHW = torch.einsum("bijk,bil->bljk", batch_binaryInputNCHW, h_matrix)

    # First 5 global input features exactly correspond to include_history, pointwise multiply to
    # enable/disable them
    batch_globalInputNC = batch_globalInputNC * torch.nn.functional.pad(
        include_history, ((0, num_global_features - include_history.shape[1])), value=1.0
    )
    return batch_binaryInputNCHW, batch_globalInputNC
