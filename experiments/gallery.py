"""Export selected full-horizon LQ histories from the paired checkpoints."""

import json
from types import SimpleNamespace

import numpy as np
import torch

from oslqg_bench.lq.dual_binary import state
from oslqg_bench.lq.flight_tree import FlightTree, initialization

from .joint import (
    ROOT,
    FullHorizonPlanner,
    PurePolicy,
    best_response,
    coefficients,
    common_response,
    make_task,
    probabilities,
    problem,
)
from .one_policy import command


def neural(name):
    folder = ROOT.parent / "one"
    g, x, _p = problem(name)
    a = SimpleNamespace(
        **{**np.load(folder / f"{name}.npz"), **np.load(folder / f"{name}-audit.npz")}
    )
    a.d, a.n, a.m = 24, len(x), 3
    net = np.load(folder / f"{name}-net.npz")
    return (
        g,
        net["steps"][-1],
        lambda k, X: command(a, net["w"][-1], k, X, np.zeros((len(X), 2))),
    )


@torch.no_grad()
def trace(name, seed, typ):
    d = np.load(ROOT / f"{name}-p1.npz")
    x, p, w = [torch.from_numpy(y) for y in (d["x"], d["p"], d[f"s{seed}"][-1])]
    X = [x.numpy()]
    P = [p.numpy()]
    stages = []
    if name in ("landing", "flight-landing"):
        g, step, act = neural(name)
        assert step == d["steps"][-1]
        if name == "landing":
            alpha = probabilities(w, g.cfg.K)
            br = best_response(g, alpha, x, p)
            node = 0
        else:
            tree = FlightTree(make_task(name), initialization(g.cfg.K, seed, 0.1))
            tree.evaluate(x[None], p[None], w[None], 0.001, actions=stages)
            node = 0
    else:
        task = make_task(name)
        g = FullHorizonPlanner(task, task.steps, 64, "cpu").game
        policy = PurePolicy(g)
        z = policy.initialize(x, p)
        B = common_response(g, w, x, p, data=coefficients(g, task.steps), stages=stages)
        np.testing.assert_allclose(B, d["br"][seed, -1], atol=1e-11, rtol=0)
    for k in range(g.cfg.K):
        if name == "landing":
            v = torch.from_numpy(act(k, x.numpy()[None])[0])
            joint = p[:, None] * alpha[k, node]
            label = int(joint[typ].argmax())
            u = br.informed[k][node, label] @ state(x)
            p = joint[:, label] / joint[:, label].sum()
            node = 2 * node + label
        elif name == "flight-landing":
            v = torch.from_numpy(act(k, x.numpy()[None])[0])
            if node is None:
                # Both uniform suffix labels preserve the posterior. Use
                # label 0 (unshifted) from one_pair.flight on every tie.
                H = torch.linalg.matrix_power(torch.as_tensor(g.A), g.cfg.K - k)[:3]
                curvature, q, _ = (p @ tree.terminal).reshape(3, 3).unbind(1)
                u = (q - curvature * (H @ x)) * (
                    (tree.h[k] / tree.effort[0]) / (1 + curvature * tree.tail[k, 0])
                )
            else:
                controls, mass, post = stages[k]
                children = [2 * node, 2 * node + 1]
                child = max(children, key=lambda c: mass[0, c] * post[0, c, typ])
                assert mass[0, child] * post[0, child, typ] > 0
                u, p = controls[0, child], post[0, child]
                if k + 1 < g.cfg.K:
                    ids = tree.indices[k + 1].tolist()
                    node = ids.index(child) if child in ids else None
        else:
            v = policy.act(k, x[None], z[None])[0]
            mean, du, _, _ = stages[-1 - k]
            # Conditional probabilities via Bayes' rule.
            innovation = torch.arange(2) - p[1]
            post = p + w[-1 - k] * innovation[:, None] * p.new_tensor([-1.0, 1.0])
            label = int(torch.argmax(p * post[:, typ]))
            u = mean @ torch.cat([x, p]) + innovation[label] * du
            p = post[label]
            z = policy.advance(z[None], u[None], v[None])[0]
        x = (
            torch.as_tensor(g.A) @ x
            + torch.as_tensor(g.B1) @ u
            + torch.as_tensor(g.B2) @ v
        )
        X.append(x.numpy())
        P.append(p.numpy())
    np.testing.assert_allclose(np.sum(P, 1), 1, atol=1e-10)
    assert np.min(P) >= -1e-10
    return {
        "x": np.stack(X).tolist(),
        "p": np.stack(P)[:, typ].tolist(),
        "type": typ + 1,
        "seed": seed,
        "step": int(d["steps"][-1]),
        "dt": g.cfg.tau,
    }


def cart_history(typ=1):
    from .one_pair import OrderedEffort, cart

    folder = ROOT.parent / "one"
    name = "cartpole"
    g, x, p = problem(name)
    d = np.load(ROOT / "cartpole-p1.npz")
    a = SimpleNamespace(
        **{**np.load(folder / "cartpole.npz"), **np.load(folder / "cartpole-audit.npz")}
    )
    a.d, a.n, a.m = 24, len(x), 1
    ck = np.load(folder / "cartpole-net.npz")
    np.testing.assert_array_equal(ck["steps"], d["steps"])
    step = int(d["steps"][-1])
    history = []
    J, _ = cart(
        OrderedEffort(make_task(name)),
        x,
        p,
        d["s0"][-1],
        lambda k, X, Z: command(a, ck["w"][-1], k, X, Z),
        history=history,
        history_type=typ,
    )
    rows = json.loads((folder / "cartpole.json").read_text())
    (ref,) = [r["J"] for r in rows if r["seed"] == 0 and r["step"] == step]
    np.testing.assert_allclose(J, ref, rtol=0, atol=1e-12)
    states, beliefs, forces = zip(*history)
    return {
        "x": [x.tolist(), *states],
        "p": [p[typ], *beliefs],
        "forces_N": forces,
        "type": typ + 1,
        "seed": 0,
        "step": step,
        "dt": g.cfg.tau,
    }


def alternatives():
    """Type 1 traces from the same policies and starts as gallery.json."""
    out = {}
    for name, folder, key in [
        ("hexner", "hexner", "type-1.0"),
        ("nominal", "nominal", "s0_type0"),
    ]:
        with np.load(ROOT.parent / folder / "raw_arrays.npz") as data:
            out[name] = {
                "x": data[key + "_x_traj"].tolist(),
                "p": data[key + "_belief_traj"][:, 0].tolist(),
                "type": 1,
                "dt": 0.1,
            }
    for name in (
        "navigation",
        "manipulation",
        "flight-bullet",
        "landing",
        "flight-landing",
    ):
        out[name] = trace(name, 0, 0)
    out["cartpole"] = cart_history(0)
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    (ROOT.parent / "alternatives.json").write_text(
        json.dumps(alternatives(), allow_nan=False, indent=1) + "\n"
    )
    h = np.load(ROOT.parent / "hexner/raw_arrays.npz")
    out = {
        "hexner": {
            "x": h["type1.0_x_traj"].tolist(),
            "p": h["type1.0_belief_traj"][:, 1].tolist(),
            "type": 2,
            "step": 2000,
            "dt": 0.1,
        }
    }
    for name, folder, key in [
        ("nominal", "nominal", "s0_type1"),
        ("fixed", "disturbed-homing", "s2_type1_no_resolve"),
        ("resolve", "disturbed-homing", "s2_type1_resolve"),
    ]:
        with np.load(ROOT.parent / folder / "raw_arrays.npz") as data:

            def series(suffix, key=key, name=name):
                a = data[key + "_" + suffix + "_traj"]
                return a if name == "nominal" else a[0]

            out[name] = {
                "x": series("x").tolist(),
                "p": series("belief")[:, 1].tolist(),
                "type": 2,
                "dt": 0.1,
                "archive": folder,
                "key": key,
            }
    for name in (
        "navigation",
        "manipulation",
        "flight-bullet",
        "landing",
        "flight-landing",
    ):
        out[name] = trace(name, 0, 1)
    out["cartpole"] = cart_history()
    (ROOT.parent / "gallery.json").write_text(
        json.dumps(out, allow_nan=False, indent=1) + "\n"
    )
