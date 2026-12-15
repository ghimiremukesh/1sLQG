"""Verify final neural response costs using the release's JAX loss on 1,024 paths."""

import json
import sys
from pathlib import Path

from flax.traverse_util import unflatten_dict

from .cams_linear import LinearCommands
from .cams_train import Environment, j, np, player_jax, solver_jax


class Witness:
    def __init__(self, paths):
        self.nodes = [
            j.sum(paths[:, :k] * (2 ** j.arange(k - 1, -1, -1)), axis=1, dtype=j.int32)
            + 2**k
            - 1
            for k in range(paths.shape[1])
        ]

    def apply(self, params, obs, k):
        return params["params"][self.nodes[k]] * np.sqrt(2**k)


def replay(root, games, name):
    g = Environment(games / f"{name}.npz")
    paths = solver_jax._all_paths(2, g.K)
    cache = {}
    errors = {}
    for f in sorted(root.glob(f"{name}-*-*")):
        if "tree" in f.name or not (f / "score.json").exists():
            continue
        doc = json.loads((f / "score.json").read_text())
        scale, width = doc["scale"], doc["width"]
        if (scale, width) not in cache:
            if scale is None:
                a = LinearCommands(g.B1.shape[1], g.K, width, True)
            else:
                a = player_jax.CAMSInformed(
                    I=2,
                    d=g.B1.shape[1],
                    feat_dim=len(g.x) + 1,
                    K=g.K,
                    box_acc=scale,
                    hidden=width,
                )
            cache[scale, width] = solver_jax.make_loss_fn(g, a, Witness(paths), paths)
        evaluate = cache[scale, width]
        r = doc["rows"][-1]
        with np.load(f"{f}/{r['step']}.npz") as d:
            weights = unflatten_dict(
                {k: d[k] for k in d.files if k.startswith("a/")}, sep="/"
            )["a"]
        targets = {f"response-{r['step']}": r["B"]}
        if (f / "bounded.json").exists():
            targets["bounded"] = json.loads((f / "bounded.json").read_text())["value"]
        errors[f.name] = {}
        for label, value in targets.items():
            cost, _ = evaluate(weights, np.load(f / f"{label}.npy"))
            np.testing.assert_allclose(cost, value, rtol=1e-8, atol=1e-9)
            errors[f.name][label] = float(abs(cost - value))
    return errors


if __name__ == "__main__":
    print(
        json.dumps(
            {
                name: replay(Path(sys.argv[1]), Path(sys.argv[2]), name)
                for name in ["hexner", "landing"]
            },
            indent=2,
        )
    )
