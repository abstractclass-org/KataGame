"""An export that a kill cut short leaves its temporary folder NAME.tmp in torchmodels_toexport/ (abscls-9mwn). The
trainer that resumes from the checkpoint comes to the same export again: it removes the leftover, logs that, and
exports. The exporter (selfplay/export_model_for_selfplay.sh) skips such a folder.

The trainer's test runs train.py itself on the CPU: one epoch of 4 batches of random Connect 4 rows."""
import json
import os
import subprocess
import sys

import torch

from test_npz_reader_batches import config, write_rows

PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# The export of a trainer with the prefix "t" after 16 samples, on a shuffle that ends at data row 1000.
EXPORT = "t-s16-d1000"


def leftover(folder):
    """The folder as a kill in the middle of torch.save leaves it: a part of a checkpoint, under save()'s name."""
    folder.mkdir(parents=True)
    (folder / "model.ckpt.tmp").write_bytes(b"a part of a checkpoint")


def run(command, **env):
    return subprocess.run(command, cwd=PYTHON_DIR, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", **env},
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)


def test_the_trainer_removes_the_leftover_of_its_export_and_exports(tmp_path):
    exports = tmp_path / "torchmodels_toexport"
    leftover(exports / f"{EXPORT}.tmp")
    leftover(exports / "t-s8-d1000.tmp")  # another export's folder, which the trainer must not touch
    rows = tmp_path / "shuffled" / "train"
    rows.mkdir(parents=True)
    write_rows(rows / "data0.npz", config("connect4", 8, "b1c6nbt"), rows=16, seed=1)
    (rows / "data0.json").write_text(json.dumps({"num_rows": 16}))
    (tmp_path / "shuffled" / "train.json").write_text(json.dumps({"range": [0, 1000]}))

    trainer = run([sys.executable, "train.py", "-traindir", str(tmp_path / "train"),
                   "-datadir", str(tmp_path / "shuffled"), "-exportdir", str(exports), "-exportprefix", "t",
                   "-game", "connect4", "-model-kind", "b1c6nbt", "-pos-len", "7", "-batch-size", "4",
                   "-samples-per-epoch", "16", "-max-epochs-this-instance", "1", "-sleep-seconds-per-subepoch", "0",
                   "-no-compile", "-quit-if-no-data"])

    assert trainer.returncode == 0, trainer.stdout[-4000:]
    assert sorted(os.listdir(exports)) == [EXPORT, "t-s8-d1000.tmp"]
    assert os.listdir(exports / EXPORT) == ["model.ckpt"]
    checkpoint = torch.load(exports / EXPORT / "model.ckpt", map_location="cpu", weights_only=False)
    assert checkpoint["train_state"]["global_step_samples"] == 16
    assert os.listdir(exports / "t-s8-d1000.tmp") == ["model.ckpt.tmp"]
    removals = [line for line in (tmp_path / "train" / "train0.log").read_text().splitlines() if "leftover" in line]
    assert len(removals) == 1 and removals[0].endswith(str(exports / f"{EXPORT}.tmp"))


def test_the_exporter_skips_a_leftover(tmp_path):
    folder = tmp_path / "torchmodels_toexport" / f"{EXPORT}.tmp"
    leftover(folder)
    # The script takes python3 from the PATH.
    path = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]

    exporter = run(["bash", "selfplay/export_model_for_selfplay.sh", "t", str(tmp_path), "0"], PATH=path)

    assert exporter.returncode == 0, exporter.stdout[-4000:]
    assert f"Skipping tmp file: {folder}" in exporter.stdout
    assert os.listdir(folder) == ["model.ckpt.tmp"]
    assert os.listdir(folder.parent) == [folder.name]
    assert os.listdir(tmp_path / "models") == []
