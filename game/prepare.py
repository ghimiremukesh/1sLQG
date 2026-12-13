"""Assemble a local preview with the existing public site's replay assets."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

BASE = "19c8ec7bfc721694c4e88ba9fdbbbdcafb7f401a"
HERE = Path(__file__).resolve().parent


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("Use an empty preview directory")
    for name in ("style.css", "replays.html", "replays.mjs", "assets"):
        data = subprocess.check_output(["git", "archive", BASE, name], cwd=HERE.parent)
        subprocess.run(["tar", "-x", "-C", str(folder)], input=data, check=True)
    for name in ("index.html", "game.mjs", "navigation.mjs"):
        shutil.copyfile(HERE / name, folder / name)
    with np.load(
        HERE.parent / "results/simultaneous/amortized/navigation.npz"
    ) as weights:
        assert not np.any(weights["D"])
        values = {key: weights[key].tolist() for key in ("context", "contrast")}
        values["gain"] = weights["gain"].reshape(50, 50).tolist()
    (folder / "assets/pair.json").write_text(json.dumps(values, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    prepare(parser.parse_args().folder)
