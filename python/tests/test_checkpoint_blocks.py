"""Activation checkpointing of the trunk's blocks (Model.set_checkpoint_blocks, train.py's -checkpoint-blocks; the engine
repository's abscls-b32u4.1, for the fair test's arm b8c192nbt-fson-mish-rvgl-bnh, whose activations at batch 64 do not
fit the GPU).

- The backward pass computes each block's inside again from its input: the loss and every gradient are those of the
  network without it.
- The forward pass keeps fewer bytes for the backward pass.
- A kind with a batch norm inside its blocks is refused: computing a block again would update the norm's running
  statistics twice."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from katago.train import modelconfigs  # noqa: E402
from katago.train.games import blueprints  # noqa: E402
from katago.train.model_pytorch import Model  # noqa: E402
from test_extended_inputs import config, flat, inputs  # noqa: E402

# A nested bottleneck with KataGo's published recipe (two sets of heads), and plain residual blocks with global pooling.
KINDS = ["b1c6nbt-fson-mish-rvgl-bnh", "b4c32"]


def model_of(kind, checkpoint_blocks):
    torch.manual_seed(0)
    cfg = modelconfigs.with_heads(config("blueprints", 15, kind), ("regret", "intrinsic"))
    model = Model(cfg, blueprints.MAX_BOARD_LEN)
    model.initialize()
    with torch.no_grad():  # every weight live, so that each block's inside counts in the gradients
        for p in model.parameters():
            if not p.any():
                p.normal_(0.0, 0.02)
    model.train()
    model.set_checkpoint_blocks(checkpoint_blocks)
    return model


def loss_of(model, binary, global_):
    return sum(t.float().square().mean() for t in flat(model(binary, global_)))


@pytest.mark.parametrize("kind", KINDS)
def test_the_loss_and_the_gradients_are_those_without_checkpointing(kind):
    torch.manual_seed(1)
    binary, global_ = inputs(config("blueprints", 15, kind), 2)
    model = model_of(kind, False)

    def run(on):
        model.zero_grad(set_to_none=True)
        model.set_checkpoint_blocks(on)
        loss = loss_of(model, binary, global_)
        loss.backward()
        return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    (loss0, grads0), (loss1, grads1) = run(False), run(True)
    assert torch.equal(loss0, loss1)
    assert grads0.keys() == grads1.keys() and len(grads0) > 0
    for n in grads0:
        assert torch.allclose(grads0[n], grads1[n], rtol=1e-5, atol=1e-7), n


# The kind that needs it (its trunk keeps most of the bytes), and a small kind of plain blocks.
@pytest.mark.parametrize("kind,share", [("b8c192nbt-fson-mish-rvgl-bnh", 0.5), ("b4c32", 0.8)])
def test_the_forward_keeps_fewer_bytes_for_the_backward(kind, share):
    binary, global_ = inputs(config("blueprints", 15, kind), 1)
    model = model_of(kind, False)

    def kept(on):
        sizes = {}

        def pack(t):
            sizes[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
            return t

        model.set_checkpoint_blocks(on)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            loss_of(model, binary, global_)
        return sum(sizes.values())

    assert kept(True) < share * kept(False)


def test_it_is_off_by_default():
    model = Model(config("blueprints", 15, KINDS[0]), blueprints.MAX_BOARD_LEN)
    assert model.checkpoint_blocks is False


@pytest.mark.parametrize("on", [False, True])
def test_compiled_it_has_no_graph_break_and_gives_the_eager_loss_and_gradients(on):
    # Off, the trainer must be unchanged; on, torch.compile must keep the checkpointed blocks in its graph. fullgraph
    # raises at a graph break. The aot_eager backend runs dynamo's trace and AOT autograd's split of the backward
    # (where the recomputation is planned), without inductor's code generation.
    torch.manual_seed(1)
    binary, global_ = inputs(config("blueprints", 15, KINDS[0]), 2)
    eager = model_of(KINDS[0], False)
    expected = loss_of(eager, binary, global_)
    expected.backward()
    model = model_of(KINDS[0], on)
    torch._dynamo.reset()
    compiled = torch.compile(model, fullgraph=True, backend="aot_eager")
    loss = loss_of(compiled, binary, global_)
    loss.backward()
    torch._dynamo.reset()
    assert torch.allclose(loss.detach(), expected.detach(), rtol=1e-6)
    for (n, p), (_, q) in zip(eager.named_parameters(), model.named_parameters()):
        if p.grad is not None:
            assert torch.allclose(p.grad, q.grad, rtol=1e-4, atol=1e-7), n


@pytest.mark.parametrize("kind", ["b4c32-bn", "b4c32-brn"])
def test_a_batch_norm_inside_the_blocks_is_refused(kind):
    model = Model(config("blueprints", 15, kind), blueprints.MAX_BOARD_LEN)
    with pytest.raises(ValueError):
        model.set_checkpoint_blocks(True)
    model.set_checkpoint_blocks(False)


def test_the_per_block_compiled_trunk_gives_way_to_checkpointing():
    # The per-block units call their blocks without checkpointing: with it on, torch.compile takes one graph
    # (trainloop_helpers.configure_model_for_compile asks supports_per_block_compile), and a model already set to
    # per-block units refuses it. A small transformer kind of plain blocks, on Go's board (its RoPE is too short for 67).
    model = Model(dict(modelconfigs.config_of_name["b7c96h3tfrs"]), 19)
    assert model.supports_per_block_compile()
    model.set_checkpoint_blocks(True)
    assert not model.supports_per_block_compile()
    model.set_checkpoint_blocks(False)
    model.compile_per_block_trunk = True
    with pytest.raises(ValueError):
        model.set_checkpoint_blocks(True)
