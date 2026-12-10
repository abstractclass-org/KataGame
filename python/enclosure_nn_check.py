#!/usr/bin/python3
"""Enclosure fork: the C++ network evaluation against a PyTorch forward pass (plan step 5), for any game.

    python enclosure_nn_check.py make CHECKPOINT [-config b6c96] [-seed 0] [-game enclosure] [-inputs-version V]
                                       [-intrinsic-head] [-heads regret,intrinsic]
    python export_model_pytorch.py -checkpoint CHECKPOINT -export-dir DIR -model-name NAME -filename-prefix NAME
    testnnoutputs DIR/NAME.bin ../cpp/tests/data/enclosure_inputs.txt DUMP FP16 NHWC search,ownership [MEMBER]
    python enclosure_nn_check.py compare CHECKPOINT DUMP [-tolerance 1e-3]

KataGame fork: -game names the test network's game (katago/train/games). The checkpoint's config keeps it, so
`compare` reads the game from there, and the export names it in the model file. testnnoutputs then runs on that
game's build, on that game's positions (Connect-4: ../cpp/tests/data/connect4_positions.txt, Tak:
../cpp/tests/data/tak_positions.txt). -heads gives the network the extra heads that it names (modelconfigs.HEADS), as
train.py's -heads gives a new model: a file with the regret heads and the intrinsic value head loads only where the
C++ reads both.

`make` writes a randomly initialised model whose every parameter and normalisation statistic is then
perturbed, so no layer is an identity (fixup initialises some to zero). `testnnoutputs` (the fork's test,
katagame/cpp/tests/enclosure/build.sh) evaluates the exported model and writes each position's input rows
with the outputs. `compare` runs the checkpoint on those same rows and compares the outputs: the policy
over the legal moves, the win/loss/no-result probabilities, the score mean and lead, and the ownership on the
board's points (the on-board input plane). KataGame fork (2026-10-29): with AZdb's intrinsic value head (make
-intrinsic-head, with -inputs-version 14), also its outputs A and B; the dump's rows hold the latent of
testnnoutputs' MEMBER. KataGame fork (abscls-shfz.49): with the ending head (make -heads ending, exported with
-ending-head), also the log of each class's chance (the log-softmax of its logits), when the dump has them.
So it checks the network alone. testnninputs checks the rows against the inputs fixture. Exit code 0 when
all agree within the tolerance.
"""

import argparse
import sys

import numpy as np
import torch

from enclosure_nn_outputs_check import WHITE, read_dump
from katago.train import games, modelconfigs
from katago.train.load_model import load_model
from katago.train.model_pytorch import Model


def make(args):
    torch.manual_seed(args.seed)
    config = modelconfigs.with_game(modelconfigs.config_of_name[args.config], args.game)
    if args.inputs_version is not None:
        config = dict(config, inputs_version=args.inputs_version)
    if args.intrinsic_head:
        config = dict(config, intrinsic_head=True)
    config = modelconfigs.with_heads(config, modelconfigs.parse_heads(args.heads))
    model = Model(config, modelconfigs.get_game(config).MAX_BOARD_LEN)
    model.initialize()
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.add_(0.05 * torch.randn_like(p))
        for name, b in model.named_buffers():
            if name.endswith("running_mean"):
                b.add_(0.05 * torch.randn_like(b))
            elif name.endswith("running_var") or name.endswith("running_std"):
                b.mul_(torch.exp(0.1 * torch.randn_like(b)))
    torch.save({"config": config, "model": model.state_dict()}, args.checkpoint)
    print(f"wrote {args.checkpoint} ({args.config}, seed {args.seed}, {modelconfigs.get_game_name(config)})")


def compare(args):
    model, swa_model, _ = load_model(args.checkpoint, use_swa=args.use_swa, device="cpu")
    if args.use_swa:  # the weights that the run's exports carry (export_model_for_selfplay.sh -use-swa)
        model = swa_model
    model.eval()
    game = modelconfigs.get_game(model.config)
    size = game.MAX_BOARD_LEN  # the network's board
    # The value outputs that NNEvaluator keeps: win, loss and no result in a game whose draws are no results. Else no
    # result is impossible under the fork's rules (area scoring, positional ko): its probability is 0, and win and loss
    # are renormalised.
    outcomes = 3 if games.draws_as_no_result(game) else 2
    c_in = modelconfigs.get_num_bin_input_features(model.config)
    positions = read_dump(args.dump)
    worst = dict(policy=0.0, value=0.0, score=0.0, own=0.0)
    intrinsic = bool(model.config.get("intrinsic_head"))
    if intrinsic:
        worst["intrinsic"] = 0.0
    # The ending head's log-chances, when the dump has them (a file exported with -ending-head).
    ending = any("ending" in p for p in positions)
    if ending:
        worst["ending"] = 0.0
    failures = 0
    with torch.no_grad():
        for start in range(0, len(positions), 32):
            batch = positions[start:start + 32]
            spatial = torch.zeros(len(batch), c_in, size * size)
            for n, p in enumerate(batch):
                for i, v in p["spatial"]:
                    if p["nhwc"]:
                        spatial[n, i % c_in, i // c_in] = v
                    else:
                        spatial[n, i // (size * size), i % (size * size)] = v
            glob = torch.tensor(np.stack([p["global"] for p in batch]), dtype=torch.float32)
            outputs = model.postprocess_output(model(spatial.view(-1, c_in, size, size), glob))[0]
            policy_logits, value_logits = outputs[0], outputs[1]
            ownership_pretanh, scoremean, lead = outputs[4], outputs[8], outputs[10]
            pred_intrinsic = outputs[19]
            ending_logits = outputs[20]
            for i, p in enumerate(batch):
                # The dump's policy is at the legal actions and pass, -1 at a pass that is not legal.
                actions = np.array(sorted(a for a, v in p["policy"].items() if v >= 0))
                cpp_probs = np.array([p["policy"][a] for a in actions])
                logits = policy_logits[i, 0].numpy()[actions].astype(np.float64)
                probs = np.exp(logits - logits.max())
                probs /= probs.sum()
                value = np.zeros(3)
                value[:outcomes] = torch.softmax(value_logits[i, :outcomes].double(), dim=0).numpy()
                # NNEvaluator's score mean and lead count a no result as 0.
                scored = 1.0 - value[2]
                # The C++ ownership is 0 off the board (a board smaller than the network's).
                on_board = spatial[i, 0].numpy() > 0
                own = np.where(on_board, np.tanh(ownership_pretanh[i, 0].double().numpy().reshape(-1)), 0.0)
                # The dump's value, score and ownership are in white's view, PyTorch's in the mover's.
                white = p["pla"] == WHITE
                sign = 1.0 if white else -1.0
                cpp_value = p["value"] if white else p["value"][[1, 0, 2]]
                diffs = dict(
                    policy=np.abs(probs - cpp_probs).max() / max(probs.max(), 1e-9),
                    value=np.abs(value - cpp_value).max(),
                    score=max(abs(sign * float(scoremean[i]) * scored - p["score"][0]),
                              abs(sign * float(lead[i]) * scored - p["score"][2])) / model.scoremean_multiplier,
                    own=np.abs(own - sign * p["owner"]).max(),
                )
                # AZdb's returns of the member: no view, relative to their size (at least 1).
                if intrinsic:
                    torch_intrinsic = pred_intrinsic[i].double().numpy()
                    diffs["intrinsic"] = (np.abs(torch_intrinsic - p["intrinsic"]).max()
                                          / max(1.0, np.abs(torch_intrinsic).max()))
                # The ending head's log-chances, in the mover's view in both.
                if ending:
                    torch_ending = torch.log_softmax(ending_logits[i].double(), dim=0).numpy()
                    diffs["ending"] = np.abs(torch_ending - p["ending"]).max()
                for k, d in diffs.items():
                    worst[k] = max(worst[k], d)
                if max(diffs.values()) > args.tolerance:
                    failures += 1
                    if failures <= 10:
                        print(f"FAIL {p['label']}: " + ", ".join(f"{k} {d:.2e}" for k, d in diffs.items()))
    print(f"{len(positions)} positions; largest differences: "
          + ", ".join(f"{k} {d:.2e}" for k, d in worst.items()) + f"; {failures} over {args.tolerance}")
    return 0 if failures == 0 and len(positions) > 0 else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("checkpoint")
    m.add_argument("-config", default="b6c96")
    m.add_argument("-seed", type=int, default=0)
    m.add_argument("-game", default=None, help="the test network's game (katago/train/games, default enclosure)")
    m.add_argument("-inputs-version", dest="inputs_version", type=int, choices=modelconfigs.INPUTS_VERSIONS,
                   default=None, help="the test network's inputs (modelconfigs.get_inputs_version; default the "
                   "model kind's, 8): 10 gives the game's extended inputs weights of their own")
    m.add_argument("-intrinsic-head", dest="intrinsic_head", action="store_true",
                   help="the test network has AZdb's intrinsic value head (with -inputs-version 14)")
    m.add_argument("-heads", default="", help="the test network's extra heads, comma-separated (modelconfigs.HEADS)")
    c = sub.add_parser("compare")
    c.add_argument("checkpoint")
    c.add_argument("dump", help="testnnoutputs' output, with OUTPUTS search,ownership")
    c.add_argument("-use-swa", dest="use_swa", action="store_true",
                   help="the checkpoint's SWA weights, for a model exported with -use-swa (a run's models)")
    c.add_argument("-tolerance", type=float, default=1e-3)
    args = parser.parse_args()
    if args.cmd == "make":
        make(args)
        return 0
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())
