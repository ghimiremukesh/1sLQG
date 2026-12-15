"""Independently replay landing witnesses with upstream path weights and loss."""

import json
import sys
from pathlib import Path

from flax.traverse_util import unflatten_dict

from .cams_replay import Witness
from .cams_train import Environment, np, player_jax, solver_jax


def audit(root, game, phase):
    g = Environment(game)
    paths = solver_jax._all_paths(2, g.K)
    cache = {}
    results = {}
    for f in sorted((root / phase).glob("*/score.json")):
        doc = json.loads(f.read_text())
        if "scale" not in doc:
            continue
        spec = doc["width"], doc["scale"]
        if spec not in cache:
            a = player_jax.CAMSInformed(
                I=2, d=3, feat_dim=13, K=10, box_acc=doc["scale"], hidden=doc["width"]
            )
            cache[spec] = solver_jax.make_loss_fn(g, a, Witness(paths), paths)
        evaluate = cache[spec]
        checks = []
        for r in doc["rows"]:
            with np.load(f.parent / f"{r['step']}.npz") as d:
                w = unflatten_dict(
                    {k: d[k] for k in d.files if k.startswith("a/")}, sep="/"
                )["a"]
            for label in ("box", "unrestricted"):
                plan = np.load(f.parent / f"{label}-{r['step']}.npy")
                if label == "box":
                    for k in range(10):
                        assert (
                            np.abs(
                                plan[2**k - 1 : 2 ** (k + 1) - 1] * np.sqrt(2**k)
                            ).max()
                            <= 14 + 1e-10
                        )
                val, _ = evaluate(w, plan)
                err = float(abs(val - r[label]))
                np.testing.assert_allclose(float(val), r[label], rtol=1e-8, atol=1e-8)
                checks.append(err)
        results[f.parent.name] = {"count": len(checks), "max_error": max(checks)}
    if not results:
        raise ValueError("No checkpoints")
    (root / f"replay-{phase}.json").write_text(json.dumps(results, indent=2) + "\n")
    print(
        len(results),
        sum(r["count"] for r in results.values()),
        max(r["max_error"] for r in results.values()),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
