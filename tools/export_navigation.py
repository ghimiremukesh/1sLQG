"""Export the informed players from the navigation benchmark's trusted checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from oslqg_bench.tasks import make_task


def feedback(task, depth):
    # The two coordinates and players separate. Every type has the same Hessian.
    index = [0, 2]  # one position and its velocity
    a = task.A[np.ix_(index, index)]
    b = task.B1[index, :1]
    p = task.Q[0][np.ix_(index, index)]
    out = []
    for _ in range(depth):
        h = task.dt * task.R[0, 0, 0] + (b.T @ p @ b).item()
        f = b.T @ p @ a
        out.append((-f / h).ravel().tolist())
        p = a.T @ p @ a - f.T @ f / h
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "policies", type=Path, help="Directory holding the seed’s fitted .pt files"
    )
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "assets"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    task = make_task("navigation")
    manifest = {
        "timing": "simultaneous",
        "targets": task.targets.tolist(),
        "steps": task.steps,
        "dt": task.dt,
        "policies": {},
    }
    binary = bytearray()
    for name in ("riccati", "nonrevealing", "ppo", "recurrent"):
        path = args.policies / (name + ".pt")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        assert (
            ck["format"] == 1
            and cfg["task"] == "navigation"
            and cfg["steps"] == task.steps
        )
        assert cfg["method"] == ("riccati" if name == "nonrevealing" else name)
        if name in ("ppo", "recurrent") and cfg.get("timing") != "simultaneous":
            raise ValueError(f"{name} must be trained under simultaneous timing")
        item = {
            "training_game": cfg.get("timing", "primal"),
            "seed": cfg["seed"],
            "updates": len(ck["updates"]),
            "depth": cfg["depth"],
            "signal": cfg["signal"],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "tensors": {},
        }
        for key, tensor in ck["weights"].items():
            if key.startswith("net.net."):
                key = key.removeprefix("net.net.")
            elif key.startswith("p1.") and not key.startswith("p1.value."):
                key = key.removeprefix("p1.")
            else:
                continue
            array = tensor.detach().numpy().astype("<f4")
            item["tensors"][key] = [len(binary) // 4, list(array.shape)]
            binary.extend(array.tobytes())
        if cfg["method"] == "riccati":
            item["gains"] = feedback(task, cfg["depth"])
        manifest["policies"][name] = item
    manifest["weights_sha256"] = hashlib.sha256(binary).hexdigest()
    (args.out / "navigation.f32").write_bytes(binary)
    (args.out / "navigation.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
