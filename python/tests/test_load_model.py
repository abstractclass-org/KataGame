"""The loader of checkpoints (katago/train/load_model.py; train.py loads its own through load_weights too): a checkpoint
of the trainer's board loads every tensor as it is, and a checkpoint of another board fails with an error that names
both boards, with PyTorch's error as its cause."""
import pytest
import torch

from katago.train import games, modelconfigs
from katago.train.load_model import load_model, load_weights
from katago.train.model_pytorch import Model

KIND = "b1c6nbt"  # the smallest model kind
tak = games.get("tak")


def config(game):
    return dict(modelconfigs.with_game(modelconfigs.config_of_name[KIND], game), inputs_version=14)


def network(game, board=None):
    torch.manual_seed(0)
    model = Model(config(game), board or games.get(game).MAX_BOARD_LEN)
    model.initialize()
    return model


def tak_of_board(board, monkeypatch):
    """A network of Tak's board, as a trainer whose module has MAX_BOARD_LEN = board builds it."""
    with monkeypatch.context() as patch:
        patch.setattr(tak, "MAX_BOARD_LEN", board)
        patch.setattr(tak, "NUM_PATTERNS", 2 ** board - 1)
        patch.setattr(tak, "POLICY_CHANNELS", tak.policy_channels(board))
        return network("tak", board)


def test_tak_gives_its_policy_channels_of_each_board():
    assert tak.policy_channels(tak.MAX_BOARD_LEN) == tak.POLICY_CHANNELS == 3 + 4 * 63
    assert [tak.policy_channels(b) for b in (5, 7, 8)] == [127, 511, 1023]


@pytest.mark.parametrize("game", ["tak", "blueprints"])
def test_a_checkpoint_of_the_trainers_board_loads_every_tensor_as_it_is(game, tmp_path):
    saved = network(game)
    path = tmp_path / "checkpoint.ckpt"
    state = {"module._orig_mod." + name: tensor for name, tensor in saved.state_dict().items()}
    for name in ("score_belief_offset_vector", "score_belief_offset_bias_vector", "score_belief_parity_vector"):
        state["module._orig_mod.value_head." + name] = torch.zeros(1)
    torch.save({"config": config(game), "model": state}, path)
    loaded, _, _ = load_model(str(path), use_swa=False, device="cpu")
    fresh = Model(config(game), games.get(game).MAX_BOARD_LEN)
    result = load_weights(fresh, saved.state_dict())
    assert result.missing_keys == []
    assert result.unexpected_keys == []
    for model in (loaded, fresh):
        state = model.state_dict()
        assert state.keys() == saved.state_dict().keys()
        for name, tensor in saved.state_dict().items():
            assert torch.equal(state[name], tensor), name


def test_a_checkpoint_of_another_board_names_both_boards(tmp_path, monkeypatch):
    other = tak_of_board(7, monkeypatch)
    assert tak.MAX_BOARD_LEN == 6
    path = tmp_path / "checkpoint.ckpt"
    torch.save({"config": config("tak"), "model": other.state_dict()}, path)
    for load in (lambda: load_model(str(path), use_swa=False, device="cpu"),
                 lambda: load_weights(network("tak"), other.state_dict())):
        with pytest.raises(RuntimeError) as error:
            load()
        assert str(error.value).startswith("The checkpoint is a network of tak's board 7, with 511 policy channels, "
                                           "not the network of tak's board 6"), str(error.value)
        assert "with 255 policy channels" in str(error.value)
        assert "size mismatch" in str(error.value.__cause__)


def test_a_game_without_policy_channels_of_a_board_gives_the_channels(monkeypatch):
    other = tak_of_board(7, monkeypatch)
    monkeypatch.delattr(tak, "policy_channels")
    message = r"^The checkpoint's policy has 511 channels per point: it is not the network of tak's board 6"
    with pytest.raises(RuntimeError, match=message):
        load_weights(network("tak"), other.state_dict())


@pytest.mark.parametrize("missing", [True, False])
def test_another_error_of_the_load_stays_pytorchs(missing):
    state = network("tak").state_dict()
    if missing:
        state.pop("policy_head.conv2p.weight")
    else:
        state["unexpected"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Missing key" if missing else "Unexpected key"):
        load_weights(network("tak"), state)
