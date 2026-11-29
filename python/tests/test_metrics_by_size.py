"""The losses of each board size in the trainer's records (katago/train/games: METRICS_BY_SIZE, metrics_pytorch:
SIZE_METRICS). A game with the member logs, beside each pooled loss of SIZE_METRICS, its sum over the rows of each size
(KEY_NxN_sum) and the count of those rows (rows_NxN_sum). The other results, loss_sum and its gradient stay as in a game
without the member, and a game without it logs no such key."""
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from katago.train import games, modelconfigs  # noqa: E402
from katago.train.games import tak  # noqa: E402
from katago.train.metrics_pytorch import SIZE_METRICS, Metrics  # noqa: E402
from katago.train.model_pytorch import Model  # noqa: E402
from test_game_module import loss_sums, random_batch  # noqa: E402

# The regret ranking losses rank a batch's rows in groups, so a size's loss ranks the size's rows among themselves and
# the sizes' losses do not add up to the pooled loss.
RANKING = ("rkloss", "swkloss")
ADDITIVE = tuple(key for key in SIZE_METRICS if key not in RANKING)
SIZES = (5, 6, 5, 6, 6, 5, 6, 6)  # the rows' boards


@pytest.fixture
def tak_without_sizes(monkeypatch):
    """A game with every fact of Tak's module but METRICS_BY_SIZE."""
    stub = types.ModuleType("katago.train.games.taknosizes")
    stub.__dict__.update({k: v for k, v in vars(tak).items() if not k.startswith("__") and k != "METRICS_BY_SIZE"})
    stub.NAME = "taknosizes"
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    return stub


def model_of(game="tak"):
    """A small model of the game with the ending head, its parameters of one seed."""
    torch.manual_seed(1)
    config = modelconfigs.with_game(modelconfigs.config_of_name["b1c6nbt"], game)
    model = Model(modelconfigs.with_heads(config, modelconfigs.parse_heads("ending")), games.get(game).MAX_BOARD_LEN)
    model.initialize()
    return model


def rows(model, sizes=SIZES):
    """Random rows (test_game_module.random_batch) of Tak on the boards `sizes`, a 5x5 in the corner of the network's
    6x6: each with its board's moves legal in both planes, its policy targets on them, an ending, and a regret target
    on every other row."""
    batch = random_batch(model, len(sizes))
    for i, side in enumerate(sizes):
        batch["binaryInputNCHW"][i, :, side:, :] = 0.0
        batch["binaryInputNCHW"][i, :, :, side:] = 0.0
        batch["binaryInputNCHW"][i, 0, :side, :side] = 1.0
    static = tak.policy_mask(batch["binaryInputNCHW"][:, 0])
    batch["legalMovesNCMove"] = static.unsqueeze(1).repeat(1, 2, 1)
    batch["policyTargetsNCMove"] = batch["policyTargetsNCMove"] * static.unsqueeze(1)
    targets = batch["globalTargetsNC"]
    targets[:, games.ENDING_CLASS_TARGET] = torch.arange(len(sizes)) % tak.ENDING_CLASSES
    targets[:, games.ENDING_WEIGHT_TARGET] = 1.0
    targets[:, 70] = torch.linspace(0.0, 2.0, len(sizes))
    targets[:, 71] = (torch.arange(len(sizes)) % 2).float()
    return batch


def results(model, batch):
    """The model's results on the batch, and loss_sum's gradient on every parameter."""
    outputs = model(batch["binaryInputNCHW"], batch["globalInputNC"])
    metrics = Metrics(1, model).metrics_dict_batchwise(
        model, model.postprocess_output(outputs), None, batch, is_training=False,
        soft_policy_weight_scale=8.0, disable_optimistic_policy=False, meta_kata_only_soft_policy=False,
        value_loss_scale=0.6, td_value_loss_scales=[0.6, 0.6, 0.6], seki_loss_scale=1.0,
        variance_time_loss_scale=1.0, main_loss_scale=None, intermediate_loss_scale=None)
    metrics["loss_sum"].backward()
    return metrics, [p.grad.clone() for p in model.parameters() if p.grad is not None]


def test_tak_gives_its_two_sizes():
    assert games.metrics_by_size(tak) == (5, 6)


def test_each_size_counts_its_rows():
    sums = loss_sums(model_of(), rows(model_of()))
    assert (sums["rows_5x5_sum"], sums["rows_6x6_sum"]) == (SIZES.count(5), SIZES.count(6))


def test_the_sizes_sums_add_up_to_the_pooled_sums():
    sums = loss_sums(model_of(), rows(model_of()))
    for key in ADDITIVE:
        assert sums[f"{key}_5x5_sum"] + sums[f"{key}_6x6_sum"] == pytest.approx(sums[f"{key}_sum"], rel=1e-5,
                                                                                abs=1e-6), key
    # The batch exercises each target: no pair of zeros passes for a sum.
    assert all(sums[f"{key}_5x5_sum"] != 0.0 and sums[f"{key}_6x6_sum"] != 0.0 for key in
               ("p0loss", "vloss", "oloss", "fploss", "skloss", "iloss", "rgloss", "endloss", "fpw", "rgrows", "endw"))


def test_a_sizes_sums_are_the_pooled_sums_with_the_other_rows_at_weight_0():
    model = model_of()
    mixed = loss_sums(model, rows(model))
    for side in (5, 6):
        # The same rows, with the weight C25 at 0 on the other size's rows: the ranking losses too.
        batch = rows(model)
        batch["globalTargetsNC"][:, 25] *= torch.tensor([float(s == side) for s in SIZES])
        held = loss_sums(model, batch)
        for key in SIZE_METRICS:
            assert mixed[f"{key}_{side}x{side}_sum"] == pytest.approx(held[f"{key}_sum"], rel=1e-5, abs=1e-6), key


def test_the_member_changes_no_other_result_nor_the_gradient(tak_without_sizes):
    with_sizes, grads = results(model_of(), rows(model_of()), )
    without, grads_without = results(model_of("taknosizes"), rows(model_of("taknosizes")), )
    assert list(with_sizes)[:len(without)] == list(without)
    for key, value in without.items():
        assert torch.equal(torch.as_tensor(with_sizes[key]), torch.as_tensor(value)), key
    assert all(torch.equal(a, b) for a, b in zip(grads, grads_without)) and len(grads) == len(grads_without)
    added = [key for key in with_sizes if key not in without]
    assert added == ["rows_5x5_sum", *(f"{k}_5x5_sum" for k in SIZE_METRICS),
                     "rows_6x6_sum", *(f"{k}_6x6_sum" for k in SIZE_METRICS)]


def test_a_game_without_the_member_logs_no_size(tak_without_sizes):
    model = model_of("taknosizes")
    assert not [key for key in loss_sums(model, rows(model)) if "x5_" in key or "x6_" in key]
