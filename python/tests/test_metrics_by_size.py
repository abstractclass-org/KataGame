"""The losses of each board size in the trainer's records (katago/train/games: METRICS_BY_SIZE, metrics_pytorch:
SIZE_METRICS). A game with the member logs, beside each pooled loss of SIZE_METRICS, its sum over the rows of each size
(KEY_NxN_sum) and the count of those rows (rows_NxN_sum). The other results, loss_sum and its gradient stay as in a game
without the member, and a game without it logs no such key."""
import os
import sys
import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from katago.train import games, modelconfigs  # noqa: E402
from katago.train.games import tak  # noqa: E402
from katago.train.data_processing_pytorch import apply_history_dropout  # noqa: E402
from katago.train.metrics_pytorch import SIZE_METRICS, Metrics  # noqa: E402
from katago.train.model_pytorch import Model  # noqa: E402
from test_game_module import loss_sums, random_batch  # noqa: E402

# Ranking losses regroup rows and stay pooled only. Every retained size metric is additive.
RANKING = ("rkloss", "swkloss")
SIZES = (5, 6, 5, 6, 6, 5, 6, 6)  # the rows' boards


@pytest.fixture
def tak_without_sizes(monkeypatch):
    """A game with every fact of Tak's module but METRICS_BY_SIZE."""
    stub = types.ModuleType("katago.train.games.taknosizes")
    stub.__dict__.update({k: v for k, v in vars(tak).items() if not k.startswith("__") and k != "METRICS_BY_SIZE"})
    stub.NAME = "taknosizes"
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    return stub


def model_of(game="tak", intermediate=False):
    """A small model with every optional head, its parameters of one seed."""
    torch.manual_seed(1)
    config = modelconfigs.with_game(modelconfigs.config_of_name["b1c6nbt"], game)
    if intermediate:
        config = dict(config, has_intermediate_head=True, intermediate_head_blocks=1)
    model = Model(modelconfigs.with_heads(config, modelconfigs.parse_heads("regret,swing,intrinsic,ending")),
                  games.get(game).MAX_BOARD_LEN)
    model.initialize()
    return model


def rows(model, sizes=SIZES):
    """Random rows of Tak on the boards `sizes`, a 5x5 in the corner of the network's 6x6. Each row has legal moves
    and policy targets on its board. Every additive loss has a target, with nonuniform C25 and target weights."""
    batch = random_batch(model, len(sizes))
    for i, side in enumerate(sizes):
        batch["binaryInputNCHW"][i, :, side:, :] = 0.0
        batch["binaryInputNCHW"][i, :, :, side:] = 0.0
        batch["binaryInputNCHW"][i, 0, :side, :side] = 1.0
    static = tak.policy_mask(batch["binaryInputNCHW"][:, 0])
    batch["legalMovesNCMove"] = static.unsqueeze(1).repeat(1, 2, 1)
    batch["policyTargetsNCMove"] = batch["policyTargetsNCMove"] * static.unsqueeze(1)
    targets = batch["globalTargetsNC"]
    targets[:, 25] = torch.linspace(0.0, 2.0, len(sizes))
    targets[:, [4, 8, 12]] = 1.0
    targets[:, [7, 11, 15, 21]] = 0.5
    targets[:, 29] = 1.0
    targets[:, games.ENDING_CLASS_TARGET] = torch.arange(len(sizes)) % tak.ENDING_CLASSES
    targets[:, games.ENDING_WEIGHT_TARGET] = torch.linspace(0.2, 1.0, len(sizes))
    targets[:, 70] = torch.linspace(0.0, 2.0, len(sizes))
    targets[:, 71] = torch.linspace(0.2, 1.0, len(sizes))
    targets[:, 72] = torch.linspace(0.5, 2.5, len(sizes))
    targets[:, 73] = torch.linspace(1.0, 0.2, len(sizes))
    targets[:, [80, 82]] = 0.5
    targets[:, 81] = torch.linspace(0.2, 1.0, len(sizes))
    targets[:, 83] = torch.linspace(1.0, 0.2, len(sizes))
    return batch


def results(model, batch, is_training=False):
    """The model's results on the batch, and loss_sum's gradient on every parameter."""
    model.train(is_training)
    outputs = model(batch["binaryInputNCHW"], batch["globalInputNC"])
    metrics = Metrics(1, model).metrics_dict_batchwise(
        model, model.postprocess_output(outputs), None, batch, is_training=is_training,
        soft_policy_weight_scale=8.0, disable_optimistic_policy=False, meta_kata_only_soft_policy=False,
        value_loss_scale=0.6, td_value_loss_scales=[0.6, 0.6, 0.6], seki_loss_scale=1.0,
        variance_time_loss_scale=1.0, main_loss_scale=None, intermediate_loss_scale=0.5)
    metrics["loss_sum"].backward()
    return metrics, [p.grad.clone() for p in model.parameters() if p.grad is not None]


def test_tak_gives_its_two_sizes():
    assert games.metrics_by_size(tak) == (5, 6)


def test_device_pattern_constants_match_the_drop_encoding():
    pieces, steps = tak._patterns(torch.device("cpu"))
    assert torch.equal(pieces, torch.tensor([(p + 1).bit_length() for p in range(tak.NUM_PATTERNS)]))
    assert torch.equal(steps, torch.tensor([bin(p + 1 - 2 ** ((p + 1).bit_length() - 1)).count("1") + 1
                                          for p in range(tak.NUM_PATTERNS)]))


def test_each_size_counts_its_rows():
    sums = loss_sums(model_of(), rows(model_of()))
    assert (sums["rows_5x5_sum"], sums["rows_6x6_sum"]) == (SIZES.count(5), SIZES.count(6))


def test_the_sizes_sums_add_up_to_the_pooled_sums():
    sums = loss_sums(model_of(), rows(model_of()))
    for key in SIZE_METRICS:
        assert sums[f"{key}_5x5_sum"] + sums[f"{key}_6x6_sum"] == pytest.approx(sums[f"{key}_sum"], rel=1e-5,
                                                                                abs=1e-6), key
    # Accuracy may be zero when all predictions are wrong. Every loss and carrying weight must be exercised.
    assert all(sums[f"{key}_5x5_sum"] != 0.0 and sums[f"{key}_6x6_sum"] != 0.0 for key in
               SIZE_METRICS if key != "endacc1")


def test_a_sizes_sums_are_the_pooled_sums_with_the_other_rows_at_weight_0():
    model = model_of()
    mixed = loss_sums(model, rows(model))
    for side in (5, 6):
        # The same rows, with the weight C25 at 0 on the other size's rows.
        batch = rows(model)
        batch["globalTargetsNC"][:, 25] *= torch.tensor([float(s == side) for s in SIZES])
        held = loss_sums(model, batch)
        for key in SIZE_METRICS:
            assert mixed[f"{key}_{side}x{side}_sum"] == pytest.approx(held[f"{key}_sum"], rel=1e-5, abs=1e-6), key


@pytest.mark.parametrize("intermediate", [False, True])
@pytest.mark.parametrize("is_training", [False, True])
def test_the_member_changes_no_other_result_nor_the_gradient(tak_without_sizes, intermediate, is_training):
    model = model_of(intermediate=intermediate)
    with_sizes, grads = results(model, rows(model), is_training)
    model = model_of("taknosizes", intermediate=intermediate)
    without, grads_without = results(model, rows(model), is_training)
    assert list(with_sizes)[:len(without)] == list(without)
    for key, value in without.items():
        assert torch.equal(torch.as_tensor(with_sizes[key]), torch.as_tensor(value)), key
    assert all(torch.equal(a, b) for a, b in zip(grads, grads_without)) and len(grads) == len(grads_without)
    added = [key for key in with_sizes if key not in without]
    assert added == ["rows_5x5_sum", *(f"{k}_5x5_sum" for k in SIZE_METRICS),
                     "rows_6x6_sum", *(f"{k}_6x6_sum" for k in SIZE_METRICS)]


def test_a_game_without_the_member_logs_no_size(tak_without_sizes, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("a game without METRICS_BY_SIZE must not compute size metrics")

    monkeypatch.setattr(Metrics, "metrics_by_size_batchwise", unexpected)
    model = model_of("taknosizes")
    assert not [key for key in loss_sums(model, rows(model)) if "x5_" in key or "x6_" in key]


def test_ranking_losses_stay_pooled_only():
    model = model_of()
    sums = loss_sums(model, rows(model))
    for key in RANKING:
        assert key not in SIZE_METRICS
        assert key + "_sum" in sums
        assert all(f"{key}_{side}x{side}_sum" not in sums for side in tak.METRICS_BY_SIZE)


@pytest.mark.parametrize("side, absent", [(5, 6), (6, 5)])
def test_an_absent_size_has_zero_sums(side, absent):
    model = model_of()
    sums = loss_sums(model, rows(model, (side,) * len(SIZES)))
    assert sums[f"rows_{side}x{side}_sum"] == len(SIZES)
    assert sums[f"rows_{absent}x{absent}_sum"] == 0
    assert all(sums[f"{key}_{absent}x{absent}_sum"] == 0 for key in SIZE_METRICS)
    assert all(sums[f"{key}_{side}x{side}_sum"] == pytest.approx(sums[f"{key}_sum"]) for key in SIZE_METRICS)


def test_a_size_outside_the_games_sizes_fails():
    model = model_of()
    with pytest.raises(RuntimeError, match="on-board plane area is outside METRICS_BY_SIZE"):
        loss_sums(model, rows(model, (4, 6)))


@pytest.mark.parametrize("symmetry", range(8))
def test_augmentation_preserves_each_rows_size(symmetry):
    model = model_of()
    batch = rows(model)
    binary, _ = apply_history_dropout(tak, batch["binaryInputNCHW"], batch["globalInputNC"],
                                      modelconfigs.get_inputs_version(model.config))
    binary = tak.apply_symmetry_inputs(binary, symmetry)
    assert torch.equal(binary[:, 0].sum(dim=(1, 2)), torch.tensor(SIZES).square().float())


def test_the_split_uses_no_scalar_reads_or_dynamic_shape_operations(monkeypatch):
    """CPU operator audit of the split and its callees. This does not replace CUDA sync-debug mode."""
    class NoHostSync(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert torch.Tag.data_dependent_output not in func.tags, str(func)
            assert torch.Tag.dynamic_output_shape not in func.tags, str(func)
            # Also reject tensor indexing and literal tensor uploads. The split needs only slices and device factories.
            assert func._schema.name not in {"aten::index", "aten::lift_fresh", "aten::lift_fresh_copy"}, str(func)
            return func(*args, **(kwargs or {}))

    def unexpected(*args, **kwargs):
        pytest.fail("the split must not call the pooled reducer or ranking losses")

    model = model_of()
    batch = rows(model)
    with torch.no_grad():
        outputs = model.postprocess_output(model(batch["binaryInputNCHW"], batch["globalInputNC"]))[0]
    metrics = Metrics(1, model)
    monkeypatch.setattr(metrics, "metrics_dict_batchwise_single_heads_output", unexpected)
    monkeypatch.setattr(metrics, "loss_regret_ranking", unexpected)
    tak._patterns.cache_clear()  # Audit the cold policy-mask constants too.
    with NoHostSync():
        sums = metrics.metrics_by_size_batchwise(outputs, batch)
    assert sums["rows_5x5_sum"] == SIZES.count(5)


def test_size_mix_changes_keep_one_full_compiled_graph():
    """Dynamo full-graph tracing on CPU: changing row sizes must not cause graph breaks or recompilation."""
    graphs = []

    def backend(graph, example_inputs):
        graphs.append(graph)
        return graph.forward

    model = model_of()
    metrics = Metrics(1, model)
    compiled = torch.compile(metrics.metrics_by_size_batchwise, backend=backend, fullgraph=True, dynamic=False)
    for sizes in (SIZES, (5,) * len(SIZES), (6,) * len(SIZES)):
        batch = rows(model, sizes)
        with torch.no_grad():
            outputs = model.postprocess_output(model(batch["binaryInputNCHW"], batch["globalInputNC"]))[0]
        expected = metrics.metrics_by_size_batchwise(outputs, batch)
        actual = compiled(outputs, batch)
        assert list(actual) == list(expected)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key])
    assert len(graphs) == 1
