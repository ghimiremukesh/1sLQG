"""Export exactly the nominal games used in the one-sided gap plots."""

import json
from pathlib import Path

import numpy as np

from .fit_security import problem
from .landing_match import LOWER, UPPER
from .p1_common import ROOT, reference

GAMES = ("hexner", "landing", "flight-bullet", "manipulation")


def export(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in GAMES:
        g, x, p = problem(name)
        if name in GAMES[2:]:
            record = json.loads((ROOT / "simulators" / f"{name}.json").read_text())
            x, p = map(np.asarray, (record["initial"], record["prior"]))
            lo = reference(name, x, p)
            hi = record["rows"][-1]["br_p2"]
            np.testing.assert_allclose(lo, hi, atol=1e-10, rtol=0)
            lo, hi = min(lo, hi), max(lo, hi)
        elif name == "landing":
            lo, hi = LOWER, UPPER
        else:
            lo = hi = json.loads((ROOT / "p1/traces.json").read_text())[name][
                "value_lower"
            ]
        arrays = {
            k: np.asarray(getattr(g, k), dtype=float)
            for k in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
        }
        for key in ("R", "S"):
            np.testing.assert_array_equal(*arrays[key])
        np.savez(
            folder / f"{name}.npz",
            **arrays,
            x=x,
            p=p,
            K=g.cfg.K,
            tau=g.cfg.tau,
            lo=lo,
            hi=hi,
        )


if __name__ == "__main__":
    import sys

    export(Path(sys.argv[1]))
