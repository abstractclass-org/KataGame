"""The extra heads of a model with an intermediate head (the suffixes -ih and -bnh of modelconfigs.py; the engine
repository's abscls-b32u4.1, the fair test's arm b8c192nbt-fson-mish-rvgl-bnh).

KataGo's -bnh model has two sets of heads: the intermediate set reads the trunk through its one batch norm and drives
the training (train.py scales its loss by 0.8), and the main set reads the trunk without it, is the one exported, and
gets 0.2 of the loss. The game's extra heads (modelconfigs.HEADS: RGSC's regret and swing heads, AZdb's intrinsic value
head, the ending head) are in both sets, as every other head is, so that their targets keep the weight in the loss and
in the trunk's gradient that they have in a model with one set.

- Both sets have the extra heads, and their outputs have the same shapes.
- The training loss reaches the extra heads of both sets.
- The export writes the main set alone: a change of the intermediate set's weights leaves the file's bytes."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# export_model_pytorch parses its command line at import.
sys.argv = [sys.argv[0], "-export-dir", "/nonexistent", "-model-name", "x", "-filename-prefix", "x"]
import export_model_pytorch as export  # noqa: E402
from katago.train import modelconfigs  # noqa: E402
from katago.train.games import blueprints  # noqa: E402
from katago.train.metrics_pytorch import Metrics  # noqa: E402
from katago.train.model_pytorch import Model  # noqa: E402
from test_extended_inputs import config  # noqa: E402
from test_game_module import random_batch  # noqa: E402

# The smallest kind, with KataGo's published recipe (the -bnh heads) and with an intermediate head in the trunk (-ih).
KINDS = ["b1c6nbt-fson-mish-rvgl-bnh", "b1c6nbt-ih"]
HEADS = ("regret", "swing", "intrinsic")
EXTRA_MODULES = {"regret_value", "regret_ranking", "swing_value", "swing_ranking", "intrinsic_value"}
SCALES = dict(soft_policy_weight_scale=8.0, value_loss_scale=0.6, td_value_loss_scales=[0.6, 0.6, 0.6],
              seki_loss_scale=1.0, variance_time_loss_scale=1.0)


def model_of(kind, heads=HEADS, seed=0):
    torch.manual_seed(seed)
    model = Model(modelconfigs.with_heads(config("blueprints", 15, kind), heads), blueprints.MAX_BOARD_LEN)
    model.initialize()
    return model


def modules_of(model, head_set):
    return {n.split(".")[1] for n, _ in model.named_parameters() if n.startswith(head_set + ".")}


@pytest.mark.parametrize("kind", KINDS)
def test_both_sets_of_heads_have_the_extra_heads(kind):
    model = model_of(kind)
    assert model.get_has_intermediate_head()
    assert EXTRA_MODULES <= modules_of(model, "value_head")
    assert EXTRA_MODULES <= modules_of(model, "intermediate_value_head")
    plain = model_of(kind, heads=())
    assert not EXTRA_MODULES & modules_of(plain, "intermediate_value_head")


@pytest.mark.parametrize("kind", KINDS)
def test_the_two_sets_give_outputs_of_the_same_shapes(kind):
    model = model_of(kind)
    batch = random_batch(model)
    with torch.no_grad():
        main, intermediate = model.postprocess_output(model(batch["binaryInputNCHW"], batch["globalInputNC"]))
    assert len(main) == len(intermediate)
    for a, b in zip(main, intermediate):
        assert a.shape == b.shape


def test_the_training_loss_reaches_the_extra_heads_of_both_sets():
    model = model_of(KINDS[0])
    model.train()
    batch = random_batch(model)
    targets = batch["globalTargetsNC"]
    targets[:, 70:74] = torch.tensor([[1.5, 1.0, 0.5, 1.0], [3.0, 1.0, 2.5, 1.0]])  # regret, swing and their weights
    targets[:, 80:84] = torch.tensor([0.5, 1.0, -0.5, 1.0])  # AZdb's returns A and B and their weights
    outputs = model(batch["binaryInputNCHW"], batch["globalInputNC"])
    results = Metrics(2, model).metrics_dict_batchwise(
        model, model.postprocess_output(outputs), None, batch, is_training=True, disable_optimistic_policy=False,
        meta_kata_only_soft_policy=False, main_loss_scale=0.2, intermediate_loss_scale=0.8, **SCALES)
    results["loss_sum"].backward()
    for head_set in ("value_head", "intermediate_value_head"):
        for module in EXTRA_MODULES:
            grad = getattr(getattr(model, head_set), module).linear_out.weight.grad
            assert grad is not None and grad.abs().sum() > 0, f"{head_set}.{module}"


def exported(tmp_path, model, name):
    path = tmp_path / f"{name}.ckpt"
    torch.save({"config": model.config, "model": model.state_dict()}, path)
    args = dict(export.args, export_dir=str(tmp_path / name), model_name="t", filename_prefix="model",
                checkpoint=str(path), export_random_initialized_model=None, game=None)
    export.main(args)
    return (tmp_path / name / "model.bin").read_bytes()


def test_the_export_writes_the_main_set_alone(tmp_path):
    model = model_of(KINDS[0])
    before = exported(tmp_path, model, "before")
    assert before.split(b"\n", 2)[1] == b"25"  # the inputs version 15's model version
    with torch.no_grad():
        for p in model.intermediate_value_head.parameters():
            p.add_(0.5)
        for p in model.intermediate_policy_head.parameters():
            p.add_(0.5)
    assert exported(tmp_path, model, "after") == before
