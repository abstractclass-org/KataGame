"""The mark of a trained lead (abscls-shfz.51): export_model_pytorch.py -lead-trained writes 1 into the header's model
option G, where every other export writes 0, "the file does not say". The export refuses the flag for a checkpoint whose
running metrics hold no lead loss, and for a model version without the option. tests/enclosure/testleadmark.cpp checks
the loader."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# export_model_pytorch parses its command line at import.
sys.argv = [sys.argv[0], "-export-dir", "/nonexistent", "-model-name", "x", "-filename-prefix", "x"]
import export_model_pytorch as export  # noqa: E402
from katago.train import games, modelconfigs  # noqa: E402
from katago.train.model_pytorch import Model  # noqa: E402

OPTION_G = 17  # its line in the header (test_game_module.OPTION_H is the next one)


def checkpoint(lead_loss=None, version=None):
    """A checkpoint of a random network, with the trainer's running sum of the lead loss when it is given."""
    torch.manual_seed(1)
    config = dict(modelconfigs.config_of_name["b1c6nbt"])
    if version is not None:
        config["version"] = version
    model = Model(modelconfigs.with_game(config, "enclosure"), games.get("enclosure").MAX_BOARD_LEN)
    model.initialize()
    ckpt = {"model": model.state_dict(), "config": model.config}
    if lead_loss is not None:
        ckpt["running_metrics"] = {"sums": {"leadloss_sum": lead_loss}, "weights": {"leadloss_sum": 1.0}}
    return ckpt


def exported(tmp_path, ckpt, **flags):
    """The model file's bytes."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, tmp_path / "checkpoint.ckpt")
    export.main(dict(export.args, export_dir=str(tmp_path / "out"), model_name="t", filename_prefix="model",
                     checkpoint=str(tmp_path / "checkpoint.ckpt"), export_random_initialized_model=None, game=None,
                     **flags))
    return (tmp_path / "out" / "model.bin").read_bytes()


@pytest.mark.parametrize("float16", [False, True])
def test_the_flag_alone_changes_option_g_and_nothing_else(tmp_path, float16):
    ckpt = checkpoint(lead_loss=3.5)
    plain = exported(tmp_path / "plain", ckpt, float16=float16).split(b"\n", OPTION_G + 1)
    marked = exported(tmp_path / "marked", ckpt, lead_trained=True, float16=float16).split(b"\n", OPTION_G + 1)
    assert plain[OPTION_G] == b"0" and marked[OPTION_G] == b"1"
    assert plain[:OPTION_G] == marked[:OPTION_G] and plain[OPTION_G + 1] == marked[OPTION_G + 1]


@pytest.mark.parametrize("inputs_version, model_version", [(15, b"25"), (16, b"26")])
def test_the_inputs_versions_15_and_16_take_the_flag(tmp_path, inputs_version, model_version):
    """The guard reads the file's model version, which the inputs' version gives (Blueprints' 15 and 16)."""
    from test_extended_inputs import checkpoint as blueprints_checkpoint
    ckpt = blueprints_checkpoint(inputs_version)
    ckpt["running_metrics"] = {"sums": {"leadloss_sum": 3.5}, "weights": {"leadloss_sum": 1.0}}
    lines = exported(tmp_path, ckpt, lead_trained=True).split(b"\n", OPTION_G + 1)
    assert lines[1] == model_version and lines[OPTION_G] == b"1"


@pytest.mark.parametrize("lead_loss", [None, 0.0, float("nan")])
def test_a_checkpoint_without_a_lead_loss_is_refused(tmp_path, lead_loss):
    with pytest.raises(Exception, match="no lead targets"):
        exported(tmp_path, checkpoint(lead_loss), lead_trained=True)


def test_a_version_without_the_option_is_refused(tmp_path):
    with pytest.raises(Exception, match="version 14 has no option G"):
        exported(tmp_path, checkpoint(3.5, version=14), lead_trained=True, export_14_as_15=False)
