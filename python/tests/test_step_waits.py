"""The trainer's step waits for the GPU once, where it reads the metrics before the gradient scaler's check (abscls-0mqp).

- The games' augmentation and the losses have fixed shapes and copy no constant to the GPU. The check runs them on fake
  CUDA tensors, which need no GPU, and refuses each call that would make the main thread wait.
- What fixed shapes must not change: Blueprints' and Enclosure's augmentation gives the rows of the old code
  (reference_symmetries.py), bit for bit, and the ranking loss is the loss of RGSC's authors, also for a batch with no
  row or one row that takes part.
- The batch ahead (OneBatchAhead) keeps the reader's batches and draws. The scale that the watcher reads before
  scaler.update() is the one that update() sets."""
import os
import pathlib
import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from katago.train import data_processing_pytorch, games, modelconfigs, trainloop_helpers  # noqa: E402
from katago.train.games import enclosure, tak  # noqa: E402
from katago.train.metrics_pytorch import Metrics  # noqa: E402
from katago.train.model_pytorch import Model  # noqa: E402
import reference_symmetries  # noqa: E402
from test_game_module import random_batch  # noqa: E402
from test_loss_gradients import SCALES  # noqa: E402
from test_npz_reader_batches import assert_equal_batches, config, read, write_rows  # noqa: E402

# Each game with the inputs version and the heads that its runs train.
GAMES = [("blueprints", 16, "regret,intrinsic"), ("enclosure", 9, "regret,swing"), ("connect4", 9, "regret"),
         ("tak", 14, "regret,swing,intrinsic,ending")]
LOSS_ARGS = dict(SCALES, disable_optimistic_policy=False, meta_kata_only_soft_policy=False, main_loss_scale=None,
                 intermediate_loss_scale=None)


class NoWaits(TorchDispatchMode):
    """Refuses the calls that make the main thread wait for the GPU: a shape or a Python value read from a tensor
    (nonzero, .item(), an index by a mask), and a copy between the CPU and the GPU that blocks (a constant's too)."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func._schema.name
        assert torch.Tag.data_dependent_output not in func.tags, f"{name} reads a tensor's value"
        if name not in ("aten::index", "aten::index_put", "aten::index_put_"):
            assert torch.Tag.dynamic_output_shape not in func.tags, f"{name} has a shape that depends on the values"
        else:  # only an index by a mask has such a shape
            for index in args[1]:
                assert index is None or index.dtype not in (torch.bool, torch.uint8), f"{name} by a mask"
                assert index is None or index.device == args[0].device, f"{name} by an index of the CPU"
        out = func(*args, **kwargs)
        if name in ("aten::_to_copy", "aten::copy_"):
            source, target = (args[0], out) if name == "aten::_to_copy" else (args[1], args[0])
            assert source.device == target.device or kwargs.get("non_blocking"), f"{name} blocks"
        return out


def model_of(game, inputs_version, heads):
    torch.manual_seed(3)
    cfg = modelconfigs.with_heads(config(game, inputs_version, "b1c6nbt"), modelconfigs.parse_heads(heads))
    model = Model(cfg, modelconfigs.get_game(cfg).MAX_BOARD_LEN)
    model.initialize()
    return model


def batch_of(model, n):
    """random_batch, with the rows' legal moves and endings for a game that has them."""
    batch = random_batch(model, n)
    game = modelconfigs.get_game(model.config)
    if games.legal_moves_in_rows(game):
        batch["legalMovesNCMove"] = torch.ones_like(batch["policyTargetsNCMove"], dtype=torch.bool)
    if games.ending_classes(game):
        batch["globalTargetsNC"][:, games.ENDING_CLASS_TARGET] = 1.0
        batch["globalTargetsNC"][:, games.ENDING_WEIGHT_TARGET] = 1.0
    return batch


@pytest.fixture
def fresh_tables():
    """No table that a game keeps on a device, before the test and after it: its tables are fake."""
    def clear():
        enclosure._TABLES.clear()
        for table in (enclosure._downward, enclosure._edge_indices, tak._input_order, tak._policy_sources,
                      tak._patterns):
            table.cache_clear()
    clear()
    yield
    clear()


def test_every_game_is_checked():
    modules = {path.stem for path in pathlib.Path(games.__file__).parent.glob("*.py")} - {"__init__"}
    assert modules == {game for game, _, _ in GAMES}, "GAMES lists each game module, with its runs' inputs and heads"


@pytest.mark.parametrize("game,inputs_version,heads", GAMES)
def test_a_batch_and_its_losses_do_not_wait_for_the_gpu(fresh_tables, game, inputs_version, heads):
    model = model_of(game, inputs_version, heads)
    module = modelconfigs.get_game(model.config)
    with FakeTensorMode(allow_non_fake_inputs=True) as fake:
        batch = {key: fake.from_tensor(t).to("cuda") for key, t in batch_of(model, 4).items()}
        model.to("cuda")
        metrics = Metrics(1, model)

        def step(symmetry):
            at_symmetry = data_processing_pytorch.finish_batch(
                module, inputs_version, symmetry, metadataInputNC=None, qValueTargetsNCMove=None, **batch)
            metrics.metrics_dict_batchwise(model, outputs, None, at_symmetry, is_training=True,
                                           include_model_norms=False, **LOSS_ARGS)

        outputs = model.postprocess_output(model(batch["binaryInputNCHW"], batch["globalInputNC"]))
        for symmetry in games.symmetries(module):
            step(symmetry)  # the first batch of a symmetry copies the game's tables to the device, once
            with NoWaits():
                step(symmetry)


def test_the_check_refuses_what_waits():
    with FakeTensorMode():
        x = torch.zeros(3, device="cuda")
        for wait in (lambda: x.nonzero(), lambda: x.sum().item(), lambda: x[x > 0], lambda: x[[0, 1]],
                     lambda: x * torch.tensor([1.0, 2.0, 3.0], device="cuda"), lambda: x.cpu()):
            with pytest.raises(AssertionError), NoWaits():
                wait()


@pytest.mark.parametrize("game,inputs_version", [("blueprints", 9), ("blueprints", 15), ("enclosure", 9)])
def test_the_augmentation_gives_the_rows_of_the_old_code(tmp_path, monkeypatch, game, inputs_version):
    # Random rows have cells, placements and moves near every edge, so some images leave the board. In half of
    # Enclosure's rows each edge is at its lower end only, as in the rows from before ENCLOSURE_EDGE_BOTH_ENDS.
    cfg = config(game, inputs_version)
    module = modelconfigs.get_game(cfg)
    rows = read(data_processing_pytorch.read_npz_training_data, [write_rows(tmp_path / "f.npz", cfg, 32, seed=1)], cfg,
                "cpu", 7, monkeypatch, batch_size=32, symmetries=False)[0]
    planes, global_inputs, policy, value_targets, global_targets = (
        rows[key][4] for key in ("binaryInputNCHW", "globalInputNC", "policyTargetsNCMove", "valueTargetsNCHW",
                                 "globalTargetsNC"))
    if game == "enclosure":
        edges = planes[:16, enclosure.EDGE_PLANES_START:enclosure.FEATURE_PLANES_START].view(
            16, enclosure.NUM_EDGE_GROUPS, enclosure.NUM_OFFSETS, enclosure.SIZE, enclosure.SIZE)
        edges[:, :, enclosure._downward(edges.device)] = 0.0
        global_inputs[:, 0] = torch.arange(32) % 2  # the player to move
    old_inputs = getattr(reference_symmetries, f"{game}_inputs")
    old_policy_targets = getattr(reference_symmetries, f"{game}_policy_targets")
    for symmetry in games.symmetries(module):
        new = module.apply_symmetry_inputs(planes, symmetry)
        assert torch.equal(new, old_inputs(planes, symmetry)), symmetry
        targets = (policy, symmetry, planes, global_inputs, value_targets, global_targets)
        new = module.apply_symmetry_policy_targets(*targets)
        assert torch.equal(new, old_policy_targets(*targets)), symmetry
        assert symmetry == 0 or not torch.equal(new, policy)


def authors_ranking_loss(pred_ranking, target_regret, weight, global_weight, group_size=32):
    """The loss of the authors' code (minizero/learner/train.py), as Metrics.loss_regret_ranking was before its shapes
    were fixed (KataGame bcef0faa), but for the stable sort: it picks the rows with nonzero and loops over the groups.
    The sort before was not stable, so it dealt rows of one regret to the groups in another order."""
    rows = torch.nonzero((weight > 0) & (global_weight > 0), as_tuple=False).view(-1)
    n = int(rows.shape[0])
    if n < 2:
        return pred_ranking.sum() * 0.0
    num_groups = max(1, n // group_size)
    regret = target_regret[rows]
    ranking = pred_ranking[rows]
    order = torch.argsort(regret, descending=True, stable=True)
    total = pred_ranking.new_zeros(())
    for i in range(num_groups):
        idx = order[i::num_groups]
        r = regret[idx]
        log_p = torch.log_softmax(ranking[idx], dim=0)
        r_norm = (r - r.min()) / (r.max() - r.min() + 1e-8)
        total = total - torch.logsumexp(log_p + r_norm.pow(2) * r, dim=0)
    return total / num_groups * n


def ranking_rows(batch, taking_part, seed):
    """A batch's outputs, regrets (some of them equal) and weights, with `taking_part` rows that take part. The others
    lack one of the two weights."""
    generator = torch.Generator().manual_seed(seed)
    regret = torch.rand(batch, generator=generator) * 4.0
    regret[::5] = 4.0
    regret[1::7] = 0.0
    weight, global_weight = torch.ones(batch), torch.ones(batch)
    out = torch.randperm(batch, generator=generator)[taking_part:]
    weight[out[::2]], global_weight[out[1::2]] = 0.0, 0.0
    return torch.randn(batch, generator=generator) * 3.0, regret, weight, global_weight


@pytest.fixture(scope="module")
def ranking_loss():
    return Metrics(1, model_of("connect4", 9, "regret")).loss_regret_ranking


@pytest.mark.parametrize("batch", [2, 31, 64, 100, 128, 256])
def test_the_ranking_loss_is_the_authors(ranking_loss, batch):
    for taking_part in sorted({0, 1, 2, 3, 31, 32, 33, 63, 64, 65, 95, 96, 100, 127, 128, 200, 255, 256, batch}):
        if taking_part > batch:
            continue
        pred, regret, weight, global_weight = ranking_rows(batch, taking_part, seed=taking_part)
        losses, gradients = [], []
        for loss in (ranking_loss, authors_ranking_loss):
            leaf = pred.clone().requires_grad_()
            losses.append(loss(leaf, regret, weight, global_weight))
            losses[-1].backward()
            gradients.append(leaf.grad)
        assert losses[0].shape == () and losses[0].dtype == torch.float32
        torch.testing.assert_close(losses[0], losses[1], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(gradients[0], gradients[1], rtol=1e-5, atol=1e-6)
        assert torch.count_nonzero(gradients[0][(weight == 0) | (global_weight == 0)]) == 0
        if taking_part < 2:
            assert losses[0] == 0.0 and torch.count_nonzero(gradients[0]) == 0


def test_the_compiled_losses_keep_their_graphs_for_any_count_of_rows_with_a_regret():
    graphs, counts = [], []

    def backend(graph, example_inputs):
        graphs.append(graph)
        return graph.forward

    model = model_of("blueprints", 15, "regret,intrinsic")
    metrics = Metrics(1, model)
    compiled = torch.compile(metrics.metrics_dict_batchwise, backend=backend, dynamic=False)
    batch = batch_of(model, 4)
    outputs = model.postprocess_output(model(batch["binaryInputNCHW"], batch["globalInputNC"]))
    for with_regret in (4, 1, 0, 3):
        batch["globalTargetsNC"][:, 70] = torch.tensor([0.5, 2.0, 1.0, 0.0])
        batch["globalTargetsNC"][:, 71] = (torch.arange(4) < with_regret).float()
        args = (model, outputs, None, batch)
        got = compiled(*args, is_training=True, include_model_norms=False, **LOSS_ARGS)
        expected = metrics.metrics_dict_batchwise(*args, is_training=True, include_model_norms=False, **LOSS_ARGS)
        assert got["rgrows_sum"] == with_regret
        torch.testing.assert_close(got["rkloss_sum"], expected["rkloss_sum"])
        torch.testing.assert_close(got["loss_sum"], expected["loss_sum"])
        counts.append(len(graphs))
    assert counts[0] >= 1 and counts == counts[:1] * 4  # the first call compiles them all


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a GPU"))])
def test_the_compiled_losses_have_the_eager_gradients(device):
    # As the trainer runs them: compiled by inductor, on the outputs as the network gives them, some of them views of one
    # tensor. Inductor's code for a GPU once gave another gradient of the score belief than the eager loss, with the same
    # loss: fp16 overflowed, and the trainer halted at its grad-scale floor. The CPU does not show it (abscls-0mqp).
    model = model_of("blueprints", 15, "regret,intrinsic").to(device)
    metrics = Metrics(1, model)
    compiled = torch.compile(metrics.metrics_dict_batchwise, mode="default", dynamic=False)
    batch = batch_of(model, 64)
    regret = torch.rand(64, generator=torch.Generator().manual_seed(1)) * 2.0
    batch = {key: tensor.to(device) for key, tensor in batch.items()}
    for with_regret in (57, 64, 33, 1, 0):  # one group of the ranking loss, two groups, and no group
        batch["globalTargetsNC"][:, 70] = regret.to(device)
        batch["globalTargetsNC"][:, 71] = (torch.arange(64, device=device) < with_regret).float()
        losses, gradients = [], []
        for loss in (metrics.metrics_dict_batchwise, compiled):
            outputs = model.postprocess_output(model(batch["binaryInputNCHW"], batch["globalInputNC"]))
            leaves = [out for out in torch.utils._pytree.tree_leaves(outputs) if out.requires_grad]
            for out in leaves:
                out.retain_grad()
            losses.append(loss(model, outputs, None, batch, is_training=True, include_model_norms=False, **LOSS_ARGS))
            losses[-1]["loss_sum"].backward()
            gradients.append([out.grad for out in leaves])
        torch.testing.assert_close(losses[1]["loss_sum"], losses[0]["loss_sum"], rtol=1e-4, atol=1e-4)
        for n, (eager, got) in enumerate(zip(*gradients)):
            assert (eager is None) == (got is None), (with_regret, n)
            if eager is not None:
                assert (got - eager).abs().max() <= 1e-3 * eager.abs().max() + 1e-5, (with_regret, n, tuple(eager.shape))


def test_a_batch_ahead_keeps_the_batches_and_the_draws(tmp_path, monkeypatch):
    cfg = config("blueprints", 15)
    files = [write_rows(tmp_path / f"f{i}.npz", cfg, rows, seed=i) for i, rows in enumerate((48, 37))]

    def with_one_ahead(*args, **kwargs):
        batches = data_processing_pytorch.OneBatchAhead(
            data_processing_pytorch.read_npz_training_data(*args, **kwargs))
        for batch in batches:
            batches.prepare()
            yield batch
        after.append(torch.rand(3))

    def as_read(*args, **kwargs):
        yield from data_processing_pytorch.read_npz_training_data(*args, **kwargs)
        after.append(torch.rand(3))

    after = []  # torch's draws after the reader's
    ahead, plain = (read(reader, files, cfg, "cpu", 7, monkeypatch) for reader in (with_one_ahead, as_read))
    assert len(plain) == 3 + 2
    assert_equal_batches(ahead, plain)
    assert torch.equal(*after)


def test_one_batch_ahead_at_most():
    taken = []

    def reader():
        for n in range(3):
            taken.append(n)
            yield n

    batches = data_processing_pytorch.OneBatchAhead(reader())
    assert taken == []
    assert next(batches) == 0 and taken == [0]  # nothing ahead before prepare()
    batches.prepare()
    batches.prepare()
    assert taken == [0, 1]
    assert next(batches) == 1 and taken == [0, 1]
    assert next(batches) == 2
    batches.prepare()
    assert list(batches) == []


def test_the_scale_read_before_the_update_is_the_updates():
    scaler = torch.amp.GradScaler("cpu", init_scale=8.0, growth_interval=2)
    weight = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.SGD([weight], lr=0.0)
    scales = []
    for factor in (1.0, 1.0, float("inf"), 1.0, float("nan"), 1.0, 1.0, 1.0, 1.0):
        optimizer.zero_grad()
        scaler.scale((weight * factor).sum()).backward()
        scaler.unscale_(optimizer)
        before = scaler.state_dict()
        scale = trainloop_helpers.next_grad_scale(scaler)
        assert scaler.state_dict() == before
        scaler.step(optimizer)
        scaler.update()
        assert scale.item() == scaler.get_scale()
        scales.append(scale.item())
    assert scales == [8.0, 16.0, 8.0, 8.0, 4.0, 4.0, 8.0, 8.0, 16.0]


def test_a_scaler_that_is_off_has_a_constant_scale():
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    assert trainloop_helpers.next_grad_scale(scaler) == scaler.get_scale() == 1.0
