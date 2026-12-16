"""The gradient-norm watcher's triggers (trainloop_helpers.GnormWatcher) and the fp16 gradient scaler's start-up
(abscls-b32u4.7, training.md in the engine repository, "the watcher's share and the scaler's start-up").

GradScaler starts at a scale of 65,536 and halves it at each batch whose gradients overflow, until they fit. These
overflows are the scaler's start-up, not a fault of the run. The watcher's start-up ends at its first good batch: a
finite gradient norm at most 50 times the clip cap. The triggers of bad batches in a row and of a share of the last
100 batches leave out the nonfinite batches of the start-up. The share counts every extreme norm and every nonfinite
batch after the start-up."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from katago.train.trainloop_helpers import GnormWatcherError, GnormWatcher  # noqa: E402

CAP = 1250.0  # nbtkata's clip cap: 2,500 x sqrt(64 / 256) with no -lr-scale
EXTREME = 70000.0  # above 50 times the cap
GOOD = 11000.0  # about the KataGo recipe's median norm, 9 times its cap (abscls-b32u4.1)
NONFINITE = None  # detensorify_metrics drops a nonfinite gnorm_batch


def new_model_watcher():
    """The watcher of a new model's trainer, as the bootstrap gives it: the floor 1, armed at the scale's first growth
    from it or above."""
    return GnormWatcher(grad_scale_floor=1.0, grad_scale_floor_armed=False)


def first_halt(watcher, norms):
    """The index of the batch at which the watcher halts, and its message, or (None, None). The scale starts at 65,536
    and halves at each nonfinite batch, as GradScaler's does in a run's first 2,000 batches."""
    scale = 65536.0
    for i, norm in enumerate(norms):
        if norm is NONFINITE:
            scale /= 2.0
        try:
            watcher.observe({} if norm is NONFINITE else {"gnorm_batch": norm}, gnorm_cap=CAP, grad_scale=scale)
        except GnormWatcherError as error:
            return i, str(error)
    return None, None


def with_extremes(norms, places):
    return [EXTREME if i in places else norm for i, norm in enumerate(norms)]


# nbtkata's first 100 batches (abscls-b32u4.5, tr/nbtkata/train.log): 15 nonfinite, as many as the scaler's halvings
# from 65,536 to 2.0, and 19 extreme norms, the first 28 batches all bad ("max consecutive 28"). The log does not give
# the places of the 6 extreme norms after the 28th batch: here every 10th batch from the 40th.
NBTKATA = with_extremes([NONFINITE] * 15 + [EXTREME] * 13 + [GOOD] * 272, {39, 49, 59, 69, 79, 89})


def test_nbtkatas_start_had_34_bad_batches_in_its_first_100():
    assert sum(norm is NONFINITE for norm in NBTKATA[:100]) == 15
    assert sum(norm == EXTREME for norm in NBTKATA[:100]) == 19


def test_a_fresh_run_whose_scaler_falls_from_65536_to_its_fit_does_not_halt():
    watcher = new_model_watcher()
    assert first_halt(watcher, NBTKATA) == (None, None)
    assert (watcher.total_nonfinite, watcher.startup_nonfinite, watcher.total_extreme) == (15, 15, 19)


def test_nonfinite_batches_after_the_start_up_still_halt_by_the_share():
    # nbtkata's 15 overflows, then a good batch, and from it every 4th batch nonfinite: never 2 in a row. The window
    # holds the 100 batches after the start-up at the 115th batch, 25 of them nonfinite.
    norms = [NONFINITE] * 15 + [NONFINITE if j % 4 == 3 else GOOD for j in range(200)]
    halt, message = first_halt(new_model_watcher(), norms)
    assert halt == 114
    assert "in 25% of the last 100 batches" in message
    assert "15 nonfinite in the gradient scaler's start-up" in message


def test_extreme_norms_in_the_start_up_count_for_the_share():
    # 5 overflows and 20 extreme norms before the first good batch, and 5 more extreme norms after it: 25 of the 100
    # batches after the overflows.
    norms = with_extremes([NONFINITE] * 5 + [EXTREME] * 20 + [GOOD] * 200, {40, 50, 60, 70, 80})
    halt, message = first_halt(new_model_watcher(), norms)
    assert halt == 104
    assert "in 25% of the last 100 batches" in message


def test_the_start_up_ends_at_the_first_good_batch_not_at_the_first_finite_one():
    # A new model whose norms are still extreme after its first finite batches: the scaler halves the scale again
    # among them. Every overflow before the first good batch is the start-up's.
    watcher = new_model_watcher()
    norms = [NONFINITE] * 10 + [EXTREME] * 3 + [NONFINITE] * 2 + [EXTREME] * 10 + [GOOD] * 100 + [NONFINITE]
    assert first_halt(watcher, norms) == (None, None)
    assert (watcher.total_nonfinite, watcher.startup_nonfinite) == (13, 12)
    assert sum(watcher.window) == 1


# --- The triggers of bad batches in a row and of a start-up with no good batch, as before abscls-b32u4.7 ---


def test_bad_batches_in_a_row_halt_after_the_start_up():
    halt, message = first_halt(new_model_watcher(), [NONFINITE] * 15 + [EXTREME] * 13 + [GOOD] + [EXTREME] * 8)
    assert halt == 36
    assert "for 8 consecutive batches" in message
    halt, message = first_halt(new_model_watcher(), [NONFINITE] * 15 + [GOOD] + [NONFINITE] * 8)
    assert halt == 23
    assert "for 8 consecutive batches" in message
    assert first_halt(new_model_watcher(), [NONFINITE] * 15 + [GOOD] + [NONFINITE] * 7 + [GOOD] * 50) == (None, None)


def test_a_start_up_with_no_good_batch_halts_at_its_30th_batch():
    halt, message = first_halt(new_model_watcher(), [NONFINITE] * 15 + [EXTREME] * 20)
    assert halt == 29
    assert "no healthy gradient norm in the first 30 batches" in message
    halt, message = first_halt(new_model_watcher(), [NONFINITE] * 40)
    assert halt == 29


def test_the_watcher_only_warns_without_halting(monkeypatch, caplog):
    monkeypatch.setenv("KATAGO_GNORM_WATCHER_HALT", "0")
    assert first_halt(new_model_watcher(), [NONFINITE] * 15 + [EXTREME] * 20) == (None, None)
    assert any(record.levelname == "WARNING"
               and "GNORM WATCHER: no healthy gradient norm in the first 30 batches" in record.getMessage()
               for record in caplog.records)
