"""grow_blocks.py: a checkpoint with more residual blocks at the end of its trunk.

- The grown network and its SWA network give the old ones' outputs, to the byte.
- The optimizer loads, with each old weight's momentum at the weight's new position and the new weights' at 0.
- A training step moves the new blocks' second convolutions first, and the step after it their first ones too.
- The tool and add_extended_inputs.py give the same checkpoint in either order, up to the inputs version 16.
- b10c128 grows into the kind b14c128, with the parameters that the shape screen counted for it."""
import copy
import math
import os
import subprocess
import sys

import pytest
import torch
from torch.optim.swa_utils import AveragedModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# export_model_pytorch parses its command line at import.
sys.argv = [sys.argv[0], "-export-dir", "/nonexistent", "-model-name", "x", "-filename-prefix", "x"]
import add_extended_inputs  # noqa: E402
import grow_blocks  # noqa: E402
from enclosure_add_regret_heads import group_names  # noqa: E402
from katago.train import modelconfigs  # noqa: E402
from katago.train.games import blueprints  # noqa: E402
from katago.train.model_pytorch import Model  # noqa: E402
from test_diversity_members import export_header  # noqa: E402
from test_extended_inputs import config, flat, inputs, sgd  # noqa: E402
from test_screen_model_kinds import BPJ5_HEADS  # noqa: E402

SIZE = blueprints.MAX_BOARD_LEN
# A small network of b10c128's kind (fixup, a global pooling block among ordinary ones), with bpj5's heads.
SMALL = {"trunk_num_channels": 16, "mid_num_channels": 16, "gpool_num_channels": 8,
         "block_kind": [["rconv1", "regular"], ["rconv2", "regulargpool"], ["rconv3", "regular"]]}


def small_config(inputs_version=15):
    return {**modelconfigs.with_heads(config("blueprints", inputs_version, "b10c128"), BPJ5_HEADS),
            **copy.deepcopy(SMALL)}


def step(model, optimizer, rows):
    """One SGD step on the outputs' squares, with the gradient's norm clipped at 1: without the clip, some outputs of a
    random network are large enough to send the weights to NaN in 3 steps."""
    optimizer.zero_grad()
    sum(t.float().pow(2).mean() for t in flat(model(*rows))).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


def checkpoint(inputs_version=15):
    """A checkpoint as train.py saves one, after 3 steps: every block's second convolution has left 0. The model's keys
    have the compiled model's prefix, and the SWA model is behind the model."""
    torch.manual_seed(1)
    cfg = small_config(inputs_version)
    model = Model(cfg, SIZE)
    model.initialize()
    optimizer, swa = sgd(model), None
    for _ in range(3):
        step(model, optimizer, inputs(cfg, 2))
        swa = swa or AveragedModel(model)
        swa.update_parameters(model)
    rms = {n: math.sqrt(p.detach().square().mean().item()) for n, p in model.named_parameters()}
    return {"config": cfg, "model": {"_orig_mod." + k: v for k, v in model.state_dict().items()},
            "swa_model": swa.state_dict(), "optimizer": optimizer.state_dict(),
            "train_state": {"global_step_samples": 96775232, "train_bucket_level": 1234.5, "export_cycle_counter": 5143,
                            "modelnorm_normal_baseline": 18.0, "param_init_rms": rms},
            "metrics": {"moving_unowned_proportion_sum": 0.5}, "running_metrics": {"sums": {"a": 1.0}, "weights": {"a": 2.0}}}


def networks(ckpt):
    model = Model(ckpt["config"], SIZE)
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
    swa = AveragedModel(Model(ckpt["config"], SIZE))
    swa.load_state_dict(ckpt["swa_model"])
    return model.eval(), swa.eval()


def named_states(ckpt):
    """{name: (group, state)} of the checkpoint's optimizer."""
    out = {}
    names = group_names(Model(ckpt["config"], SIZE))
    assert len(names) == len(ckpt["optimizer"]["param_groups"])
    for group, (_, members) in zip(ckpt["optimizer"]["param_groups"], names):
        assert len(group["params"]) == len(members)
        for p, name in zip(group["params"], members):
            out[name] = (group, ckpt["optimizer"]["state"].get(p))
    return out


def assert_equal_checkpoints(a, b):
    assert type(a) is type(b) or (isinstance(a, dict) and isinstance(b, dict))
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            assert_equal_checkpoints(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_equal_checkpoints(x, y)
    elif torch.is_tensor(a):
        assert torch.equal(a, b)
    else:
        assert a == b


@pytest.mark.parametrize("inputs_version", [15, 16])  # bpj5's, and the version that adds the far reach planes
def test_the_grown_networks_give_the_same_outputs_to_the_byte(inputs_version):
    ckpt = checkpoint(inputs_version)
    olds = networks(ckpt)
    grow_blocks.grow(ckpt, 2)
    rows = inputs(ckpt["config"], 3)
    with torch.no_grad():
        for old, new in zip(olds, networks(ckpt)):
            expected, got = flat(old(*rows)), flat(new(*rows))
            assert len(got) == len(expected) == 10  # bpj5's heads
            assert all(torch.equal(g, e) for g, e in zip(got, expected))
    # The check sees a block that is not the identity.
    ckpt["model"]["_orig_mod.blocks.4.normactconv2.conv.weight"] += 0.01
    with torch.no_grad():
        assert not all(torch.equal(g, e) for g, e in zip(flat(networks(ckpt)[0](*rows)), flat(olds[0](*rows))))


def test_the_new_blocks_come_last_and_start_as_katagos():
    ckpt = checkpoint()
    old = copy.deepcopy(ckpt)
    grow_blocks.grow(ckpt, 2)
    assert ckpt["config"] == {**old["config"], "block_kind": old["config"]["block_kind"]
                              + [["rconv4", "regular"], ["rconv5", "regular"]]}
    for part, prefix in (("model", "_orig_mod."), ("swa_model", "module.")):
        assert all(torch.equal(ckpt[part][k], v) for k, v in old[part].items())
        new = {k.removeprefix(prefix): v for k, v in ckpt[part].items() if k not in old[part]}
        assert {k.split(".")[1] for k in new} == {"3", "4"}
        for name, t in new.items():
            if name.endswith("normactconv1.conv.weight"):  # He's scale for ReLU, at fixup's 1/sqrt(5 blocks)
                assert t.std().item() == pytest.approx(math.sqrt(2 / (16 * 9) / 5), rel=0.05)
            else:
                assert not t.any()
    # The same values in both, in tensors of their own: the trainer moves one without the other.
    name = "blocks.3.normactconv1.conv.weight"
    assert torch.equal(ckpt["model"]["_orig_mod." + name], ckpt["swa_model"]["module." + name])
    assert ckpt["model"]["_orig_mod." + name].data_ptr() != ckpt["swa_model"]["module." + name].data_ptr()
    assert not torch.equal(ckpt["model"]["_orig_mod." + name],
                           ckpt["model"]["_orig_mod.blocks.4.normactconv1.conv.weight"])


def test_the_optimizer_keeps_each_weights_state_and_settings():
    ckpt = checkpoint()
    before = copy.deepcopy(named_states(ckpt))
    for i, group in enumerate(ckpt["optimizer"]["param_groups"]):
        group["weight_decay"] = 0.125 * i  # a setting of its own for each group
    grow_blocks.grow(ckpt, 2)
    after = named_states(ckpt)
    assert len(after) == len(before) + 2 * 5  # a block: 2 convolutions, 2 biases, a gain
    for name, (group, state) in after.items():
        if name in before:  # a weight that no step reached has no state
            old = before[name][1]
            assert (state is None) == (old is None)
            assert state is None or torch.equal(state["momentum_buffer"], old["momentum_buffer"])
        else:
            assert list(state) == ["momentum_buffer"] and not state["momentum_buffer"].any()
    assert sum(s is not None and s["momentum_buffer"].any() for _, s in before.values()) > len(before) // 2
    assert [g["weight_decay"] for g in ckpt["optimizer"]["param_groups"]] == \
        [0.125 * i for i in range(len(ckpt["optimizer"]["param_groups"]))]
    optimizer = sgd(networks(ckpt)[0])
    optimizer.load_state_dict(ckpt["optimizer"])
    for group in optimizer.param_groups:
        assert all(optimizer.state[p]["momentum_buffer"].shape == p.shape for p in group["params"])


def test_the_trainers_state_stays():
    ckpt = checkpoint()
    old = copy.deepcopy(ckpt)
    grow_blocks.grow(ckpt, 2)
    for key in ("metrics", "running_metrics"):
        assert ckpt[key] == old[key]
    rms = ckpt["train_state"].pop("param_init_rms")
    old_rms = old["train_state"].pop("param_init_rms")
    assert ckpt["train_state"] == old["train_state"]
    assert {k: rms[k] for k in old_rms} == old_rms
    assert set(rms) == {n for n, _ in networks(ckpt)[0].named_parameters()}


def test_the_new_blocks_learn():
    ckpt = checkpoint()
    grow_blocks.grow(ckpt, 2)
    model = networks(ckpt)[0].train()
    optimizer = sgd(model)
    optimizer.load_state_dict(ckpt["optimizer"])
    start = {n: p.detach().clone() for n, p in model.named_parameters()}
    moved = lambda n: not torch.equal(dict(model.named_parameters())[n], start[n])
    rows = inputs(ckpt["config"], 2)
    step(model, optimizer, rows)
    # Behind a second convolution at 0, no gradient reaches the block's other weights in the first step.
    for i in (3, 4):
        assert moved(f"blocks.{i}.normactconv2.conv.weight")
        assert not moved(f"blocks.{i}.normactconv1.conv.weight")
    step(model, optimizer, rows)
    assert all(moved(n) for n in start if n.startswith(("blocks.3.", "blocks.4.")))


@pytest.mark.parametrize("before, after", [(14, 15), (15, 16)])  # 15 to 16: bpj5's next conversion
def test_the_tool_and_the_inputs_conversion_give_one_checkpoint_in_either_order(before, after):
    grown_first, inputs_first = checkpoint(before), checkpoint(before)
    assert_equal_checkpoints(grown_first, inputs_first)
    grow_blocks.grow(grown_first, 2, seed=7)
    add_extended_inputs.convert(grown_first, after)
    add_extended_inputs.convert(inputs_first, after)
    grow_blocks.grow(inputs_first, 2, seed=7)
    assert_equal_checkpoints(grown_first, inputs_first)


def test_b10c128_grows_into_b14c128():
    """bpj5's network: the grown config is the kind's, and the parameters are the screen's count (reg14c128m128)."""
    cfg = modelconfigs.with_heads(config("blueprints", 15, "b10c128"), BPJ5_HEADS)
    kind = modelconfigs.with_heads(config("blueprints", 15, "b14c128"), BPJ5_HEADS)
    old = Model(cfg, SIZE)
    ckpt = {"config": cfg, "model": old.state_dict()}
    grow_blocks.grow(ckpt, 4)
    assert ckpt["config"] == kind
    new = Model(kind, SIZE)
    new.load_state_dict(ckpt["model"])
    assert sum(p.numel() for p in old.parameters()) == 3_108_949
    assert sum(p.numel() for p in new.parameters()) == 4_290_133
    assert [i for i, (_, k) in enumerate(kind["block_kind"], 1) if k == "regulargpool"] == [5, 8]


def test_the_tool_refuses_what_it_cannot_grow():
    with pytest.raises(ValueError, match="give 1 or more"):
        grow_blocks.grow(checkpoint(), 0)
    with pytest.raises(ValueError, match="norm kind fixscale"):
        grow_blocks.grow({"config": {**small_config(), "norm_kind": "fixscale"}}, 2)
    ckpt = checkpoint()
    ckpt["config"]["block_kind"][0][0] = "rconv4"
    with pytest.raises(ValueError, match="blocks named rconv4"):
        grow_blocks.grow(ckpt, 2)
    ckpt = checkpoint()
    ckpt["optimizer"]["state"][0]["exp_avg"] = torch.zeros(1)
    old = copy.deepcopy(ckpt)
    with pytest.raises(ValueError, match="momentum_buffer only"):
        grow_blocks.grow(ckpt, 2)
    assert_equal_checkpoints(ckpt, old)  # a refusal changes nothing
    ckpt["optimizer"]["param_groups"].pop()
    with pytest.raises(ValueError, match="does not match"):
        grow_blocks.grow(ckpt, 2)


def test_the_command_line_and_the_export(tmp_path, monkeypatch):
    torch.save(checkpoint(), tmp_path / "old.ckpt")
    script = os.path.join(os.path.dirname(__file__), "..", "grow_blocks.py")
    command = [sys.executable, script, str(tmp_path / "old.ckpt"), str(tmp_path / "new.ckpt"), "-blocks", "2"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    run = subprocess.run(command, capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr
    assert "blocks: 3 -> 5, the new ones rconv4, rconv5" in run.stdout
    # The refusal comes before any load: in this process, without a second start of Python and torch.
    monkeypatch.setattr(sys, "argv", command[1:])
    with pytest.raises(SystemExit, match="exists: give a new path"):
        grow_blocks.main()
    out = torch.load(tmp_path / "new.ckpt", map_location="cpu", weights_only=False)
    lines = export_header(tmp_path / "export", out)
    assert lines[1] == b"25"  # the model version of the inputs version 15, as before
    assert int(lines[lines.index(b"trunk") + 1]) == 5  # the trunk's blocks
