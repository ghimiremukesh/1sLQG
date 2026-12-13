"""Response audit of archived held-control grids, distinct from native decisions."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.primal_response import best_response, response_interval
from oslqg_bench.rollout import scenario

from . import cartpole_full, landing_full
from .lq_private import lower
from .timing import simultaneous

ROOT = Path(__file__).resolve().parents[1] / "results/simultaneous/full-horizon"


@torch.no_grad()
def audit(name, k, seed, output, delta=1e-3):
    torch.set_num_threads(1)
    cart = name == "cartpole"
    g = (cartpole_full if cart else landing_full).game(k)
    model = (cartpole_full.SignalingNet if cart else landing_full.LandingNet)(
        k
    ).double()
    with (
        zipfile.ZipFile(ROOT / name / "policies.zip") as archive,
        archive.open(f"k{k}-seed{seed}.pt") as handle,
    ):
        ck = torch.load(handle, map_location="cpu", weights_only=True)
    if (
        ck["task"],
        ck["K"],
        ck["seed"],
        ck["objective"],
        ck["updates"],
        ck["contexts"],
    ) != (name, k, seed, "primal", 300, 16) or not np.isclose(
        ck["T"], g.cfg.T, atol=1e-14, rtol=0
    ):
        raise ValueError("Checkpoint mismatch")
    model.load_state_dict(ck["weights"])
    model.eval()
    rows = []
    for i in cartpole_full.SCENARIOS:
        spawn, prior, *_ = scenario(i)
        x = (
            g.A.new_tensor(np.random.default_rng(spawn).uniform(-0.05, 0.05, 4))
            if cart
            else landing_full.state(spawn)
        )
        p = g.A.new_tensor(prior)
        a = model(x, p)
        row = response_interval(g, a, x, p, delta)
        row["scenario"] = i
        row["lower_security"] = lower(g, x, p).item()
        row["refitted_controls"] = simultaneous(g, a, x, p)[0].item()
        if not cart:
            row["exact_response"] = best_response(g, a, x, p, delta).value
            np.testing.assert_allclose(
                row["exact_response"], row["feasible"], atol=1e-10, rtol=0
            )
        if (
            row["refitted_controls"] > row["unencoded_labeled"] + 1e-9
            or row["feasible"] + 1e-9 < row["lower_security"]
        ):
            raise ArithmeticError(row)
        rows.append(row)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(
        json.dumps(
            {
                "game": name,
                "horizon": k,
                "duration": g.cfg.T,
                "seed": seed,
                "separation": delta,
                "rows": rows,
            },
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    print(name, k, seed, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["cartpole", "flight-landing"])
    parser.add_argument("k", type=int, choices=[5, 10])
    parser.add_argument("seed", type=int, choices=range(5))
    parser.add_argument("output", type=Path)
    parser.add_argument("--delta", type=float, default=1e-3)
    audit(**vars(parser.parse_args()))
