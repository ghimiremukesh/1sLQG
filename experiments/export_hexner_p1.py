"""Export reachable nodes of a ten-move homing checkpoint."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/simultaneous/amortized/hexner-p1.npz"
SOURCE = json.loads((ROOT / "docs/results/lq-diagnostics.json").read_text())[
    "hexner_checkpoints"
]["sha256"]


def nodes():
    return np.concatenate([k * 1024 + np.arange(2**k) for k in range(10)])


def export(path, output, *, source=SOURCE):
    if sha256(path.read_bytes()).hexdigest() != source:
        raise ValueError("Unexpected source checkpoint")
    values = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
    data = {k: v.numpy() for k, v in values.items()}
    for key in ("net.2.weight", "net.2.bias"):
        a = data[key]
        data[key] = a.reshape(10240, 4, -1)[nodes()]
    with output.open("xb") as stream:
        np.savez_compressed(stream, source=source, **data)


def restore(archive=ARCHIVE, *, source=SOURCE):
    with np.load(archive, allow_pickle=False) as data:
        if str(data["source"]) != source:
            raise ValueError("Wrong source model")
        state = {k: torch.tensor(data[k]) for k in data.files if k != "source"}
    for key in ("net.2.weight", "net.2.bias"):
        a = state[key]
        full = a.new_zeros(10240, 4, a.shape[-1])
        full[nodes()] = a
        state[key] = full.reshape(40960, -1).squeeze(-1)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.input, args.output)
