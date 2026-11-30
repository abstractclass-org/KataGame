import json
import logging
import os

import torch

import packaging
import packaging.version

from collections import defaultdict

# defaultdict and float constructor are used in the ckpt for running metrics
if packaging.version.parse(torch.__version__) > packaging.version.parse("2.4.0"):
    torch.serialization.add_safe_globals([defaultdict])
    torch.serialization.add_safe_globals([float])

def load_model_state_dict(state_dict):
    # Strip off any "module." from DDP or "_orig_mod." from torch.compile
    model_state_dict = {}
    for key in state_dict["model"]:
        old_key = key
        while key.startswith("module.") or key.startswith("_orig_mod."):
            if key.startswith("module."):
                key = key[len("module."):]
            elif key.startswith("_orig_mod."):
                key = key[len("_orig_mod."):]
        # Filter out some extra keys that were present in older checkpoints
        if "score_belief_offset_vector" in key or "score_belief_offset_bias_vector" in key or "score_belief_parity_vector" in key:
            continue
        model_state_dict[key] = state_dict["model"][old_key]
    return model_state_dict

def load_swa_model_state_dict(state_dict):
    if "swa_model" not in state_dict:
        return None
    swa_model_state_dict = {}
    for key in state_dict["swa_model"]:
        # Filter out some extra keys that were present in older checkpoints
        if "score_belief_offset_vector" in key or "score_belief_offset_bias_vector" in key or "score_belief_parity_vector" in key:
            continue
        swa_model_state_dict[key] = state_dict["swa_model"][key]
    return swa_model_state_dict


def load_checkpoint(checkpoint_file, map_location="cpu"):
    """Load a raw checkpoint state dict with a helpful error for defaultdict issues."""
    try:
        return torch.load(checkpoint_file, map_location=map_location)
    except Exception as e:
        if "defaultdict" in str(e):
            raise RuntimeError(
                f"Failed to load checkpoint (weights_only=True rejected defaultdict)\n"
                "This checkpoint was saved with an older version of the training code that stored\n"
                "defaultdict values in running_metrics/last_val_metrics. If you trust this checkpoint,\n"
                "run the migration script to convert it in-place (original saved to .backup):\n"
                f"  python migrate_defaultdict_to_dict.py -checkpoint {checkpoint_file}\n"
                "Then retry."
            ) from e
        raise


def load_weights(model, model_state_dict):
    """model.load_state_dict(model_state_dict). KataGame fork (abscls-shfz.36): when a tensor's shape differs, the error
    names the model's board and the checkpoint's, not only PyTorch's shapes, which stay as its cause."""
    try:
        return model.load_state_dict(model_state_dict)
    except RuntimeError as e:
        if "size mismatch" not in str(e):
            raise
        raise RuntimeError(board_mismatch(model, model_state_dict)) from e


def board_mismatch(model, model_state_dict):
    """Why a checkpoint's shapes differ from the model's: the boards, which the policy's channels per point give when
    the game's module has policy_channels(board) (katago/train/games)."""
    from ..train import modelconfigs

    game = modelconfigs.get_game(model.config)
    ours = (f"the network of {game.NAME}'s board {model.pos_len} (MAX_BOARD_LEN of katago/train/games/{game.NAME}.py), "
            f"with {game.POLICY_CHANNELS} policy channels")
    shapes = f"The checkpoint's tensors have other shapes than {ours}"
    weight = model_state_dict.get("policy_head.conv2p.weight")
    if weight is None:
        return f"{shapes}, and it has no policy head (PyTorch's error above)"
    channels = weight.shape[0] // model.policy_head.num_policy_outputs
    if channels == game.POLICY_CHANNELS:
        return f"{shapes}, but the same policy (PyTorch's error above)"
    of_board = getattr(game, "policy_channels", None)
    boards = [b for b in range(1, 65) if of_board(b) == channels] if of_board else []
    if boards:
        return f"The checkpoint is a network of {game.NAME}'s board {boards[0]}, with {channels} policy channels, " \
               f"not {ours}"
    return (f"The checkpoint's policy has {channels} channels per point: it is not {ours}, but of another board or "
            "another version of the game's module")


def load_model(checkpoint_file, use_swa, device, pos_len=None, verbose=False):
    from ..train import modelconfigs
    from ..train.model_pytorch import Model
    from torch.optim.swa_utils import AveragedModel

    state_dict = load_checkpoint(checkpoint_file)

    if "config" in state_dict:
        model_config = state_dict["config"]
    else:
        config_file = os.path.join(os.path.dirname(checkpoint_file),"model.config.json")
        logging.info(f"No config in checkpoint, so loading from: {config_file}")
        with open(config_file,"r") as f:
            model_config = json.load(f)

    logging.info(str(model_config))
    if pos_len is None:
        pos_len = modelconfigs.get_game(model_config).MAX_BOARD_LEN  # Enclosure fork: the game's board
    model = Model(model_config,pos_len)
    model.initialize()

    # Strip off any "module." from when the model was saved with DDP or other things
    model_state_dict = load_model_state_dict(state_dict)
    load_weights(model, model_state_dict)

    model.to(device)

    swa_model = None
    if use_swa:
        if state_dict is None:
            raise Exception("Cannot use swa without a trained model")
        swa_model_state_dict = load_swa_model_state_dict(state_dict)
        if swa_model_state_dict is None:
            raise Exception("Checkpoint doesn't contain swa_model")
        swa_model = AveragedModel(model, device=device)
        swa_model.load_state_dict(swa_model_state_dict)

        # Grab the model out of the SWA so that we have all the methods of the original model.
        swa_model = swa_model.module

    if verbose:
        total_num_params = 0
        total_trainable_params = 0
        logging.info("Parameters in model:")
        for name, param in model.named_parameters():
            product = 1
            for dim in param.shape:
                product *= int(dim)
            if param.requires_grad:
                total_trainable_params += product
            total_num_params += product
            logging.info(f"{name}, {list(param.shape)}, {product} params")
        logging.info(f"Total num params: {total_num_params}")
        logging.info(f"Total trainable params: {total_trainable_params}")

    # Return other useful stuff in state dict too
    other_state_dict = {}
    if "metrics" in state_dict:
        other_state_dict["metrics"] = state_dict["metrics"]
    if "running_metrics" in state_dict:
        other_state_dict["running_metrics"] = state_dict["running_metrics"]
    if "train_state" in state_dict:
        other_state_dict["train_state"] = state_dict["train_state"]
    if "last_val_metrics" in state_dict:
        other_state_dict["last_val_metrics"] = state_dict["last_val_metrics"]

    return (model, swa_model, other_state_dict)
