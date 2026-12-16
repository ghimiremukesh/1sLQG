"""Simultaneous evaluation of primal CAMSInformed and independently trained CAMSDual.

All pair bounds are computed without the Monte Carlo estimate of joint cost.
"""

import argparse
import json
from pathlib import Path

import torch

from experiments.cams_score import command, network, posterior, read, stage, terminal


def dual_policy(w, x, z, k, scale):
    atoms = w["dual/root_mu"].shape[0]
    if k == 0:
        raw = w["dual/root_p_hats"].expand(len(x), -1, -1)
        mu = w["dual/root_mu"].expand(len(x), -1, -1)
        logits = w["dual/root_logits"].T.expand(len(x), -1)
    else:
        prefix = f"dual/step{k}/Dense_"

        def layer(h, j):
            name = prefix + str(j)
            return h @ w[name + "/kernel"] + w[name + "/bias"]

        h = layer(layer(torch.cat((x, z), 1), 0).relu(), 1)
        h = h.tanh() if scale is None else h.relu()
        mu = layer(h, 2).reshape(len(x), atoms, -1)
        raw = layer(h, 3).reshape(len(x), atoms, 2)
        logits = layer(h, 4) if prefix + "4/bias" in w else x.new_ones((len(x), atoms))
    rho = logits.softmax(1)
    children = raw + (z - (rho[:, :, None] * raw).sum(1))[:, None, :]
    return rho, command(mu, scale), children


def complete_information(g, i):
    """A feasible informed feedback deviation, computed with the type known."""
    n = len(g["x"])
    m = g["B1"].shape[1]
    P = g["x"].new_zeros(n + 1, n + 1)
    P[:n, :n] = g["Q"][i]
    P[:n, -1] = P[-1, :n] = g["q"][i]
    P[-1, -1] = 2 * g["c"][i]
    F = P.new_zeros(n + 1, n + 1 + 2 * m)
    F[:n, :n], F[-1, n] = g["A"], 1.0
    F[:n, n + 1 :] = torch.cat([g["B1"], g["B2"]], 1)
    running = g["tau"] * torch.block_diag(g["R"][i], -g["S"][i])
    steps = []
    for _ in range(int(g["K"])):
        H = F.T @ P @ F
        H[n + 1 :, n + 1 :] += running
        W = H[n + 1 :, n + 1 :]
        torch.linalg.cholesky(W[:m, :m])
        torch.linalg.cholesky(-W[m:, m:])
        gain = -torch.linalg.solve(W, H[n + 1 :, : n + 1])
        P = H[: n + 1, : n + 1] + H[: n + 1, n + 1 :] @ gain
        P = (P + P.T) / 2
        steps.append((gain[:m], gain[m:], -W[m:, m:], P))
    return steps[::-1]


@torch.no_grad()
def deviation(g, w, scale, i, steps, depth):
    # On every path after substituting u*(x), the one-step excess over
    # the complete-information value is a nonpositive square in v-v*(x).
    # Thus stopping after any prefix and adding its continuation value
    # gives an upper bound on the cost attainable against this P2.
    x, z = g["x"][None], w["phat"][None]
    mass = x.new_ones(1)
    squares = x.new_zeros(())
    total = x.new_zeros(())
    start = torch.cat([x[0], mass])
    baseline = start @ steps[0][3] @ start / 2
    for k, (U, V, D, _) in enumerate(steps[:depth]):
        rho, table, children = dual_policy(w, x, z, k, scale)
        torch.testing.assert_close(
            (rho[:, :, None] * children).sum(1), z, atol=1e-9, rtol=1e-10
        )
        u = (x @ U[:, :-1].T + U[:, -1]).repeat_interleave(rho.shape[1], 0)
        dv = table - (x @ V[:, :-1].T + V[:, -1])[:, None, :]
        mass = (mass[:, None] * rho).flatten()
        v = table.flatten(0, 1)
        delta = dv.flatten(0, 1)
        squares += mass @ ((delta @ D) * delta).sum(1) / 2
        r = stage(g, u, v)
        total += mass @ r
        z = children.flatten(0, 1) - r[:, None]
        x = (
            (x @ g["A"].T).repeat_interleave(rho.shape[1], 0)
            + u @ g["B1"].T
            + v @ g["B2"].T
        )
    if depth == len(steps):
        total += mass @ terminal(g, x)[:, i]
    else:
        X = torch.cat([x, x.new_ones(len(x), 1)], 1)
        total += mass @ ((X @ steps[depth][3]) * X).sum(1) / 2
    torch.testing.assert_close(mass.sum(), mass.new_tensor(1.0), atol=1e-11, rtol=0)
    torch.testing.assert_close(total, baseline - squares, atol=1e-9, rtol=1e-10)
    return total.item()


def last_move(g, x, p, actions, law, rho, moves, *, weights=None):
    """Feasible deviations without observing either current draw.

    P1 knows its type. P2 conditions only on its own pre-draw information.
    Replacing the final random action by its conditional mean removes
    variance. With zero cross curvature P1 can also minimize exactly.
    """
    A, U, V = g["A"], g["B1"], g["B2"]
    Q = g["Q"]
    H = U.T @ Q @ U + g["tau"] * g["R"]
    D = g["tau"] * g["S"] - V.T @ Q @ V
    torch.linalg.cholesky(H)
    torch.linalg.cholesky(D)
    mean_u = law @ actions
    if not torch.count_nonzero(U.T @ Q @ V):
        coef = torch.einsum("bn,tnm->btm", x @ A.T, Q) + g["q"]
        mean_u = -torch.linalg.solve(H[None], (coef @ U).unsqueeze(-1)).squeeze(-1)
    du = actions[:, None, :, :] - mean_u[:, :, None, :]
    dv = moves - (rho[:, :, None] * moves).sum(1, keepdim=True)
    d1 = torch.einsum("bt,btj,btji,tik,btjk->b", p, law, du, H, du) / 2
    d2 = torch.einsum("bt,bj,bji,tik,bjk->b", p, rho, dv, D, dv) / 2
    if weights is not None:
        return (weights @ d1).item(), (weights @ d2).item()
    return d1.mean().item(), d2.mean().item()


@torch.no_grad()
def joint(g, primal, w, scale, seed, n, *, deviations=False):
    """Sample both draws independently at the parent. Integrate over type."""
    rng = torch.Generator().manual_seed(seed)
    x, p, z = [v.expand(n, -1) for v in (g["x"], g["p"], w["phat"])]
    running = x.new_zeros(n)
    ids = torch.arange(n)
    previous = None
    for k in range(int(g["K"])):
        actions, law = network(primal, x, p, k, scale, "a", previous=previous)
        rho, moves, children = dual_policy(w, x, z, k, scale)
        if deviations and k == int(g["K"]) - 1:
            fallback = last_move(g, x, p, actions, law, rho, moves)
        prob = p[:, :, None] * law
        a = torch.multinomial(prob.sum(1), 1, generator=rng).flatten()
        b = torch.multinomial(rho, 1, generator=rng).flatten()
        u, v = actions[ids, a], moves[ids, b]
        previous = v
        p = prob[ids, :, a]
        p = posterior(p)
        r = stage(g, u, v)
        running += r
        x = x @ g["A"].T + u @ g["B1"].T + v @ g["B2"].T
        z = children[ids, b] - r[:, None]
    costs = running + (terminal(g, x) * p).sum(1)
    result = costs.mean().item(), costs.std().item() / n**0.5
    return (*result, *fallback) if deviations else result


@torch.no_grad()
def long_response(g, w, scale, steps, seed, n=8192):
    # Each sample averages the two independently simulated types.
    import math

    rng = torch.Generator().manual_seed(seed + 600000)
    ids = torch.arange(2 * n)
    x, z = [v.expand(2 * n, -1) for v in (g["x"], w["phat"])]
    residual = x.new_zeros(2 * n)
    start = torch.cat([x[0], x.new_ones(1)])
    ceiling = sum(g["p"][i] * (start @ steps[i][0][3] @ start) / 2 for i in range(2))
    for k in range(int(g["K"])):
        rho, table, children = dual_policy(w, x, z, k, scale)
        idx = torch.multinomial(rho, 1, generator=rng).flatten()
        v = table[ids, idx]
        actions = []
        for i in (0, 1):
            U, V, D, _ = steps[i][k]
            region = slice(n * i, n * (i + 1))
            y = x[region]
            actions.append(y @ U[:, :-1].T + U[:, -1])
            diff = v[region] - y @ V[:, :-1].T - V[:, -1]
            residual[region] += ((diff @ D) * diff).sum(1) / 2
        u = torch.cat(actions)
        z = children[ids, idx] - stage(g, u, v)[:, None]
        x = x @ g["A"].T + u @ g["B1"].T + v @ g["B2"].T
    sample = g["p"] @ residual.view(2, n)
    caps = x.new_tensor([0.002, 0.01, 0.02, 0.05, 0.2, 1.0, 5.0, 25.0, 125.0])
    means = torch.minimum(sample[:, None], caps).mean(0)
    penalty = math.sqrt(math.log(2340 / 0.05) / (2 * n))
    return dict(
        sample_upper=float(ceiling - (means - caps * penalty).max()),
        L_empirical=float(ceiling - sample.mean()),
        L_se=float(sample.std() / n**0.5),
        capped=means.tolist(),
        ceiling=float(ceiling),
    )


def adjusted(prow):
    # Retain all 540 original P2 tests, adding 2 support sizes x 2 games x 5 seeds x 10
    # dual checkpoints x 9 caps. Recompute the joint 95% family.
    import math

    values = torch.tensor(prow["capped_means"], dtype=torch.float64)
    caps = values.new_tensor([0.002, 0.01, 0.02, 0.05, 0.2, 1.0])

    def best(m):
        return float(
            (values - caps * math.sqrt(math.log(m / 0.05) / (2 * prow["draws"]))).max()
        )

    return max(prow["prefix_lower"], prow["confidence_lower"] - best(540) + best(2340))


def audit(g, primal, dual, scale, seed, prow, steps, draws):
    depth = 10 if int(g["K"]) == 10 else 8
    upper = [deviation(g, dual, scale, i, steps[i], depth) for i in range(2)]
    L = float(g["p"] @ g["p"].new_tensor(upper))
    tail = {}
    gap = prow["lower"]
    if depth < int(g["K"]):
        tail = long_response(g, dual, scale, steps, seed)
        if "a/delayed" in primal:
            # Separate comparison. Use deterministic prefix bounds only.
            gap = prow["prefix_lower"]
        else:
            L = min(L, tail["sample_upper"])
            gap = adjusted(prow)
    B = float(gap + g["hi"])
    J, se, last1, last2 = joint(g, primal, dual, scale, seed, draws, deviations=True)
    delta1 = max(0.0, last1, J - tail.get("L_empirical", L))
    delta2 = max(0.0, last2, prow["B"] - J)
    # Clamp the endpoints with the independently certified value interval.
    nc = max(B, float(g["lo"])) - min(L, float(g["hi"]))
    return dict(
        B_lower=B,
        L_upper=L,
        L_by_type=upper,
        depth=depth,
        J_estimate=J,
        J_se=se,
        draws=draws,
        p1_last_move=last1,
        p2_last_move=last2,
        delta1_estimate=delta1,
        delta2_estimate=delta2,
        nashconv_estimate=delta1 + delta2,
        exploitability_estimate=(delta1 + delta2) / 2,
        p1_deviation_estimate=J - tail.get("L_empirical", L),
        p2_deviation_estimate=prow["B"] - J,
        p1_gap_lower=max(0.0, float(gap)),
        tail=tail,
        p2_gap_lower=max(0.0, float(g["lo"]) - L),
        nashconv_lower=max(0.0, nc),
        exploitability_lower=max(0.0, nc) / 2,
    )


def score(src, folder):
    run = json.loads((folder / "dual.json").read_text())
    original = src / "official" / folder.name
    saved = json.loads((original / "score.json").read_text())
    for key in ("seed", "game", "scale", "samples"):
        if saved[key] != run[key]:
            raise ValueError(key)
    g = read(src / "games" / (run["game"] + ".npz"))
    for name in ("R", "S"):
        torch.testing.assert_close(g[name][0], g[name][1], rtol=0, atol=0)
    steps = [complete_information(g, i) for i in (0, 1)]
    initial, final = json.loads((folder / "start.json").read_text())
    seq = [(saved["rows"][0], run["rows"][0])] + [
        (saved["rows"][-1], d) for d in run["rows"]
    ]
    for j, (pr, dr) in enumerate(seq):
        w = read(folder / f"dual-{dr['target']}.npz")
        torch.testing.assert_close(w["phat"], w["phat"].new_tensor(final))
        if j == 0:
            w["phat"] = w["phat"].new_tensor(initial)
        if j < 2:
            a = read(original / f"{pr['step']}.npz")
        draws = 8192 if j in (0, len(seq) - 1) else 1024
        stats = audit(
            g, a, w, run["scale"], 97000 + run["seed"] * 100 + j, pr, steps, draws
        )
        yield dict(
            primal_step=pr["step"],
            primal_s=pr["time"],
            dual_step=dr["step"],
            dual_s=dr["time"],
            target=dr["target"],
            **stats,
        )


def check_endpoints(work, atoms=2):
    """Rescore the 30 endpoints for a specified dual support size."""
    import hashlib

    import numpy as np

    from experiments.cams_dual_start import initial
    from experiments.cams_inputs import ROOT, export

    export(work)
    root = ROOT / "cams-lq"
    saved = json.loads((root / "traces.json").read_text())
    group_name = "dual" if atoms == 2 else "dual-three"
    dual = json.loads((root / (group_name + ".json")).read_text())
    if set(dual) != {t for t in saved if not t.endswith("-tree")}:
        raise ValueError("Missing dual group")
    for tag, runs in dual.items():
        if [r["seed"] for r in runs] != list(range(5)):
            raise ValueError("Expected five unique seeds")
        for run, pr in zip(runs, saved[tag], strict=True):
            name = f"{tag}-{run['seed']}.npz"
            path = root / "endpoints" / name
            dp = root / group_name / name
            for f, field in [(path, "primal_sha256"), (dp, "dual_sha256")]:
                if hashlib.sha256(f.read_bytes()).hexdigest() != run[field]:
                    raise ValueError(f"Unexpected weights in {f}")
            last = pr["rows"][-1]
            if (run["seed"], run["step"], run["primal_sha256"]) != (
                pr["seed"],
                last["step"],
                last["checkpoint_sha256"],
            ):
                raise ValueError(name)
            w, a = read(dp), read(path)
            if w["dual/root_mu"].shape[0] != atoms:
                raise ValueError("Unexpected support")
            g = read(work / (pr["game"] + ".npz"))
            z = initial(g, a, pr["scale"], pr["seed"])
            torch.testing.assert_close(w["phat"], z, atol=1e-8, rtol=1e-8)
            stages = [complete_information(g, i) for i in range(2)]
            result = audit(
                g, a, w, pr["scale"], 97009 + 100 * run["seed"], last, stages, 8192
            )
            end = run["rows"][-1]
            if (
                end["dual_step"] != run["dual_step"]
                or end["target"] != 20
                or end["exploitability_lower"] != run["pair_lower"]
            ):
                raise ValueError(name)
            for key, value in result.items():
                if key == "tail":
                    for sub, v0 in value.items():
                        np.testing.assert_allclose(
                            v0, end[key][sub], rtol=1e-7, atol=1e-9
                        )
                else:
                    np.testing.assert_allclose(value, end[key], rtol=1e-7, atol=1e-9)
            print(name, result["exploitability_lower"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("folder", type=Path, nargs="*")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        for atoms in (2, 3):
            check_endpoints(args.src, atoms)
        raise SystemExit(0)
    if not args.folder:
        parser.error("provide run folders or --check")
    for folder in args.folder:
        if not (folder / "dual.json").exists() or (folder / "scored.json").exists():
            continue
        rows = list(score(args.src, folder))
        (folder / "scored.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
        print(folder.name, rows[-1]["exploitability_lower"], flush=True)
