"""Integrate the independent CAMS policies over both draws at every move.

The public state and the two policies' private memories are advanced *after*
the actions. Each visited prefix integrates over the two payoff types.
For the ten-step grids, two atoms per player give 4**10 joint paths.
Three dual atoms give 6**10. Process subtrees in blocks to bound memory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .cams_dual_score import dual_policy, joint, last_move
from .cams_inputs import ROOT
from .cams_score import network, posterior, read, stage, terminal

DATA = ROOT / "cams-lq"


@torch.no_grad()
def enumerate_joint(g, primal, dual, *, block=4096):
    """Return J and two feasible last-move improvements for a fixed pair."""
    if block < 1 or "a/delayed" in primal:
        raise ValueError("Expected a positive block size and a ten-step policy")
    K = int(g["K"])
    m = dual["dual/root_mu"].shape[0]
    if not 1 <= K <= 10 or m not in (2, 3):
        raise ValueError(
            "This enumerator supports the short games with 2 or 3 dual atoms"
        )
    for key in ("R", "S"):
        torch.testing.assert_close(g[key][0], g[key][1], atol=0, rtol=0)
    cost = np.zeros(K + 1)
    prob = np.zeros(K)
    gains = np.zeros(2)

    def visit(k, xs, ps, zs, ws):
        for start in range(0, len(xs), block):
            part = slice(start, start + block)
            x, p, z, weights = xs[part], ps[part], zs[part], ws[part]
            a, law = network(primal, x, p, k, None, "a")
            rho, b, children = dual_policy(dual, x, z, k, None)
            # Both networks have acted on the parent, before either current draw.
            cond = p[:, :, None] * law
            mass = (
                weights[:, None, None] * cond.sum(1)[:, :, None] * rho[:, None, :]
            ).reshape(-1)
            prob[k] += float(mass.sum())
            nxt_p = posterior(cond.transpose(1, 2).reshape(-1, 2)).repeat_interleave(
                m, 0
            )
            u = a.flatten(0, 1).repeat_interleave(m, 0)
            v = b.repeat(1, 2, 1).flatten(0, 1)
            rate = stage(g, u, v)
            cost[k] += float(mass @ rate)
            nxt_x = (
                (x @ g["A"].T).repeat_interleave(2 * m, 0)
                + u @ g["B1"].T
                + v @ g["B2"].T
            )
            if k + 1 == K:
                cost[K] += float(mass @ (terminal(g, nxt_x) * nxt_p).sum(1))
                gains[:] += last_move(g, x, p, a, law, rho, b, weights=weights)
            else:
                nxt_z = children.repeat(1, 2, 1).flatten(0, 1) - rate[:, None]
                visit(k + 1, nxt_x, nxt_p, nxt_z, mass)

    visit(0, g["x"][None], g["p"][None], dual["phat"][None], g["x"].new_ones(1))
    np.testing.assert_allclose(prob, 1, atol=1e-10, rtol=0)
    if (
        not np.isfinite(cost).all()
        or not np.isfinite(gains).all()
        or min(gains) < -1e-10
    ):
        raise ArithmeticError("Invalid rollout cost or improvement")
    return (float(cost.sum()), *map(float, gains))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def integrate(g, a, w, run, index):
    """Confirm checkpoint identity against the original MC replay before enumerating."""
    row = run["rows"][index]
    if len(w["dual/root_mu"]) != run["atoms"] or int(g["K"]) != 10:
        raise ValueError("Game or support differs from the archived fit")
    z = run["initial_coordinates"][0 if index == 0 else 1]
    torch.testing.assert_close(
        w["phat"], w["phat"].new_tensor(run["initial_coordinates"][1])
    )
    w = dict(w, phat=w["phat"].new_tensor(z))
    replay = joint(
        g, a, w, None, 97000 + 100 * run["seed"] + index, row["draws"], deviations=True
    )
    np.testing.assert_allclose(
        replay,
        [row[k] for k in ("J_estimate", "J_se", "p1_last_move", "p2_last_move")],
        rtol=1e-7,
        atol=1e-9,
    )
    value, last1, last2 = enumerate_joint(g, a, w)
    return {
        "primal_step": row["primal_step"],
        "dual_step": row["dual_step"],
        "J": value,
        "last1": last1,
        "last2": last2,
    }


def raw_record(src, tag, run, index):
    """Use the original seed directory for any saved training checkpoint."""
    group = "dual" if run["atoms"] == 2 else "dual-three"
    row = run["rows"][index]
    key = f"{tag}-{run['seed']}"
    a = src / "official" / key / f"{row['primal_step']}.npz"
    w = src / group / key / f"dual-{row['target']}.npz"
    if index > 0 and digest(a) != run["primal_sha256"]:
        raise ValueError(a)
    if index == len(run["rows"]) - 1 and digest(w) != run["dual_sha256"]:
        raise ValueError(w)
    g = read(src / "games" / (tag.split("-")[0] + ".npz"))
    return dict(
        integrate(g, read(a), read(w), run, index),
        primal_sha256=digest(a),
        dual_sha256=digest(w),
    )


TAGS = ("hexner-full", "hexner-sample", "landing-full", "landing-sample")


def selected(run):
    """Every point of each plotted trajectory, plus the three-atom table endpoints."""
    if len(run["rows"]) != 10 or run["atoms"] not in (2, 3):
        raise ValueError("Expected initialization and nine trained-P1 records")
    return range(10) if run["atoms"] == 2 else (0, 9)


def key(tag, run, index):
    return f"{tag}-{run['atoms']}-{run['seed']}-{index}"


def collection(data, atoms):
    for tag in TAGS:
        runs = data[tag]
        if [r["seed"] for r in runs] != list(range(5)) or any(
            r["atoms"] != atoms for r in runs
        ):
            raise ValueError(f"Unexpected seeds or support for {tag}")
        for run in runs:
            for i in selected(run):
                yield tag, run, i


def bind(record, run, index):
    """Catch stale results without changing the original sampled measurements."""
    fields = ("primal_step", "dual_step")
    if any(record[k] != run["rows"][index][k] for k in fields):
        raise ValueError("Stale joint rollout step")
    if index > 0 and record["primal_sha256"] != run["primal_sha256"]:
        raise ValueError("Stale joint rollout P1")
    if index == len(run["rows"]) - 1 and record["dual_sha256"] != run["dual_sha256"]:
        raise ValueError("Stale joint rollout P2")
    if not np.isfinite([record[k] for k in ("J", "last1", "last2")]).all():
        raise ValueError("Nonfinite enumerated cost")


def apply_records(records, two, three):
    """Use sums for the short games, retaining MC for unplotted three-atom interiors."""
    from copy import deepcopy

    output = []
    seen = set()
    for raw, m in [(two, 2), (three, 3)]:
        data = deepcopy(raw)
        output.append(data)
        for tag, run, index in collection(data, m):
            name = key(tag, run, index)
            saved = records[name]
            seen.add(name)
            bind(saved, run, index)
            row = run["rows"][index]
            J = saved["J"]
            d1 = max(0.0, J - row["L_upper"], saved["last1"])
            d2 = max(0.0, row["B_lower"] - J, saved["last2"])
            row.update(
                J=J,
                J_se=0.0,
                joint_enumerated=True,
                delta1_estimate=d1,
                delta2_estimate=d2,
                nashconv_estimate=d1 + d2,
                exploitability_estimate=(d1 + d2) / 2,
            )
    if set(records) != seen:
        raise ValueError("Unexpected keys in the joint-cost archive")
    return tuple(output)


def released_weights(root, tag, run, index):
    """Restore a submitted policy. Full and sampled fits start from identical weights."""
    group = "dual" if run["atoms"] == 2 else "dual-three"
    game = tag.split("-")[0]
    seed = run["seed"]
    name = f"{tag}-{seed}"
    init = root / "checkpoints" / "initial"
    if index == 0:
        a = read(init / f"{game}-{seed}-p1.npz")
    else:
        path = root / "endpoints" / (name + ".npz")
        if digest(path) != run["primal_sha256"]:
            raise ValueError(path)
        a = read(path)
    if index <= 1:
        w = read(init / f"{game}-{seed}-dual-{run['atoms']}.npz")
        w["phat"] = w["dual/root_mu"].new_tensor(run["initial_coordinates"][1])
    elif index == len(run["rows"]) - 1:
        path = root / group / (name + ".npz")
        if digest(path) != run["dual_sha256"]:
            raise ValueError(path)
        w = read(path)
    else:
        target = run["rows"][index]["target"]
        w = read(root / "checkpoints" / name / f"dual-{target}.npz")
    return a, w


def verify(root, atoms, seeds, endpoints=False):
    """Rescore the compact policy archive and compare with the enumerated values."""
    from tempfile import TemporaryDirectory

    from .cams_inputs import export

    records = json.loads((root / "joint-costs.json").read_text())
    group = "dual" if atoms == 2 else "dual-three"
    data = json.loads((root / f"{group}.json").read_text())
    with TemporaryDirectory() as work:
        export(Path(work))
        games = {k: read(Path(work) / (k + ".npz")) for k in ("hexner", "landing")}
    count = 0
    for tag, run, i in collection(data, atoms):
        if run["seed"] not in seeds or (endpoints and i not in (0, 9)):
            continue
        row = records[key(tag, run, i)]
        bind(row, run, i)
        a, w = released_weights(root, tag, run, i)
        got = integrate(games[tag.split("-")[0]], a, w, run, i)
        for k in ("J", "last1", "last2"):
            np.testing.assert_allclose(got[k], row[k], rtol=1e-9, atol=1e-9)
        count += 1
    print(f"Verified {count} joint costs with {atoms} P2 atoms.")


def pack_checkpoints(source, root):
    """Store each initial network once and the seven intermediate dual fits.

    The two optimization modes share initial weights, but can have different
    dual coordinates. The latter are in the corresponding JSON records.
    """
    out = root / "checkpoints"
    (out / "initial").mkdir(parents=True, exist_ok=True)
    networks = (
        ("dual", "dual-0.npz", "dual-2", "dual/"),
        ("dual-three", "dual-0.npz", "dual-3", "dual/"),
        ("official", "0.npz", "p1", "a/"),
    )
    for game in ("hexner", "landing"):
        for seed in range(5):
            names = [f"{game}-{mode}-{seed}" for mode in ("full", "sample")]
            for group, file, label, prefix in networks:
                files = [source / group / name / file for name in names]
                with np.load(files[0]) as full, np.load(files[1]) as sample:
                    params = {k: full[k] for k in full.files if k.startswith(prefix)}
                    if not params or params.keys() != {
                        k for k in sample.files if k.startswith(prefix)
                    }:
                        raise ValueError("Incompatible initial networks")
                    for k, v in params.items():
                        np.testing.assert_array_equal(v, sample[k])
                    path = out / "initial" / f"{game}-{seed}-{label}.npz"
                    np.savez_compressed(path, **params)
            for name in names:
                (out / name).mkdir(exist_ok=True)
                for t in (0.1, 0.5, 1, 2, 5, 10, 15):
                    file = f"dual-{t}.npz"
                    with np.load(source / "dual" / name / file) as weights:
                        np.savez_compressed(out / name / file, **weights)


def collect(source, root):
    """Recompute the paper's enumerations after a fresh paired run."""
    pack_checkpoints(source, root)
    saved = {}
    for atoms, group in [(2, "dual"), (3, "dual-three")]:
        data = json.loads((root / f"{group}.json").read_text())
        for tag, run, i in collection(data, atoms):
            record = raw_record(source, tag, run, i)
            bind(record, run, i)
            saved[key(tag, run, i)] = record
    (root / "joint-costs.json").write_text(
        json.dumps(saved, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--atoms", type=int, choices=(2, 3), default=2)
    parser.add_argument(
        "--seeds", type=int, choices=range(5), nargs="+", default=range(5)
    )
    parser.add_argument(
        "--endpoints",
        action="store_true",
        help="Verify only the initial and final pairs.",
    )
    args = parser.parse_args()
    verify(args.data, args.atoms, args.seeds, args.endpoints)
