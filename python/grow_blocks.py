#!/usr/bin/python3
"""KataGame fork (2026-12-12, the engine repository's abscls-ra93.10): give a training checkpoint more residual blocks,
so that its network computes exactly what it did until training moves the new blocks.

    python grow_blocks.py CHECKPOINT OUT -blocks N [-seed SEED]

The N new blocks are ordinary residual blocks ("regular") at the end of the trunk, after the old ones and before the
trunk's final normalisation. So every old weight keeps its name and its block's number, and the global pooling blocks
keep their places. Leela Zero's net2net.py puts its new blocks there too.

In a fixup network (arXiv 1901.09321, KataGo's default) the second convolution of a residual block starts at 0, so a
new block adds 0 to the trunk: the identity layer of Net2Net (arXiv 1511.05641), in a residual network's form. The new
blocks get KataGo's own initial values for the grown network (ResBlock.initialize with Model.initialize's scale): the
first convolution random at 1/sqrt(the grown count of blocks), the second at 0, the biases and the gains at their
start. The old blocks keep their trained weights. Other kinds of normalisation do not start a block at 0, so this
refuses them.

This changes the config's block_kind, the model, the SWA model (the same new values, so that it stays the identity
too), and the optimizer: its states move to the parameters' new positions in train.get_param_groups' order, and SGD's
momentum of the new weights starts at 0. The trainer's state stays (the samples, the train bucket, the export cycle,
the files used, the metrics), except param_init_rms, which gets the new weights' values (for -wd-floor-frac). The norm
baseline modelnorm_normal_baseline stays too: only the batch norm kinds read it. A checkpoint without an optimizer, an
SWA model or a trainer's state (a network alone) gets the rest.

The new values depend on the seed and the shape of the blocks only. So this and add_extended_inputs.py give the same
checkpoint in either order.

The export gate's reference (export_reference.ckpt in the trainer's folder) has the old network's shape. The trainer
says so and takes the checkpoint that it starts from as the reference (katago/train/export_gate.py).

Writes OUT, which must not exist: the checkpoint stays as it was. Run it on a checkpoint that no trainer writes at the
time (a copy).
"""

import argparse
import copy
import math
import os
import sys

import torch

from add_extended_inputs import key_of, network
from enclosure_add_regret_heads import group_names


def grown_config(config, blocks):
    """config with blocks more regular blocks at the end of its trunk, named as KataGo's kinds name theirs."""
    if blocks < 1:
        raise ValueError(f"{blocks} new blocks: give 1 or more")
    if config["norm_kind"] != "fixup":
        raise ValueError(f"the norm kind {config['norm_kind']}: only a fixup network's new block starts as the identity")
    config = copy.deepcopy(config)
    count = len(config["block_kind"])
    new = [[f"rconv{i}", "regular"] for i in range(count + 1, count + blocks + 1)]
    taken = {name for name, _ in config["block_kind"]} & {name for name, _ in new}
    if taken:
        raise ValueError(f"the checkpoint has blocks named {', '.join(sorted(taken))}")
    config["block_kind"] += new
    return config


def new_weights(model, first, seed):
    """{name: weight} of the model's blocks from number first on, with their initial values from the seed."""
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        for block in model.blocks[first:]:
            block.initialize(fixup_scale=1.0 / math.sqrt(model.num_total_blocks))  # Model.initialize's
    for i, block in enumerate(model.blocks[first:], first):
        if block.normactconv2.conv.weight.any():
            raise ValueError(f"the second convolution of the new block {i} does not start at 0")
    numbers = range(first, len(model.blocks))
    return {name: t.clone() for name, t in model.state_dict().items()
            if any(name.startswith(f"blocks.{i}.") for i in numbers)}


def grow_optimizer(saved, old_groups, new_groups, weights):
    """The saved optimizer (its state dict) for the grown network: each old parameter's state at its new position, and
    SGD's momentum at 0 for the new ones (weights). old_groups and new_groups: group_names of the two networks."""
    if [g for g, _ in old_groups] != [g for g, _ in new_groups]:
        raise ValueError("the new blocks add a parameter group to the optimizer")
    if [len(g["params"]) for g in saved["param_groups"]] != [len(names) for _, names in old_groups]:
        raise ValueError("the saved optimizer does not match this code's parameter groups")
    old_state = {name: saved["state"].get(p, {}) for group, (_, names) in zip(saved["param_groups"], old_groups)
                 for p, name in zip(group["params"], names)}
    kinds = {k for state in old_state.values() for k in state}
    if kinds - {"momentum_buffer"}:
        raise ValueError(f"the optimizer's state has {', '.join(sorted(kinds))}: this grows SGD's momentum_buffer only")

    groups, state = [], {}
    for group, (_, names) in zip(saved["param_groups"], new_groups):
        first = len(state)
        for name in names:
            state[len(state)] = ({"momentum_buffer": torch.zeros_like(weights[name])} if name in weights
                                 else old_state[name])
        groups.append({**group, "params": list(range(first, len(state)))})
    # A parameter without a state has no entry, as PyTorch saves it.
    return {**saved, "param_groups": groups, "state": {i: s for i, s in state.items() if s}}


def grow(ckpt, blocks, seed=0):
    """ckpt (a loaded checkpoint) with blocks more blocks at the end of its trunk, in place. Returns what it changed,
    one line each."""
    config = grown_config(ckpt["config"], blocks)
    old, new = network(ckpt["config"]), network(config)
    weights = new_weights(new, len(old.blocks), seed)
    old_shapes = {name: t.shape for name, t in old.state_dict().items()}
    if old_shapes != {name: t.shape for name, t in new.state_dict().items() if name not in weights}:
        raise ValueError("the new blocks change other weights of this network")

    changed = [f"blocks: {len(old.blocks)} -> {len(new.blocks)}, the new ones "
               f"{', '.join(name for name, _ in config['block_kind'][len(old.blocks):])}",
               f"parameters: {sum(p.numel() for p in old.parameters()):,} -> "
               f"{sum(p.numel() for p in new.parameters()):,}"]
    if "optimizer" in ckpt:
        ckpt["optimizer"] = grow_optimizer(ckpt["optimizer"], group_names(old), group_names(new), weights)
        changed.append(f"optimizer: {len(ckpt['optimizer']['state'])} states, the new weights' momentum at 0")
    for part in ("model", "swa_model"):
        if part not in ckpt:
            continue
        prefix = key_of(ckpt[part], "conv_spatial.weight").removesuffix("conv_spatial.weight")
        for name, t in weights.items():
            ckpt[part][prefix + name] = t.clone()
        changed.append(f"{part}: {len(weights)} new tensors")
    if "param_init_rms" in ckpt.get("train_state", {}):
        rms = {name: math.sqrt(t.float().square().mean().item()) for name, t in weights.items()}
        ckpt["train_state"]["param_init_rms"].update(rms)
        changed.append(f"train_state: param_init_rms of {len(rms)} new weights")
    ckpt["config"] = config
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="the checkpoint to read")
    parser.add_argument("out", help="the new checkpoint, which must not exist")
    parser.add_argument("-blocks", type=int, required=True, help="the count of new blocks")
    parser.add_argument("-seed", type=int, default=0, help="the seed of the new blocks' random weights (default 0)")
    args = parser.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"{args.out} exists: give a new path")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    changed = grow(ckpt, args.blocks, args.seed)
    torch.save(ckpt, args.out)
    print(f"{args.out}: {args.checkpoint} with {args.blocks} more blocks (seed {args.seed})\n  " + "\n  ".join(changed))


if __name__ == "__main__":
    main()
