"""Simultaneous best responses to matched P1 and P2 checkpoints in Hexner's game.

P1 learns a complete signaling tree. P2 learns its initial dual vector
and then uses the binary Riccati policy at every completed history.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.dual_actor import DualActor
from oslqg_bench.lq.dual_binary import state
from oslqg_bench.lq.dual_pure import PurePolicy
from oslqg_bench.lq.primal_response import best_response

from .lq_audit import hexner
from .p1_homing import probabilities


def running(g, u, v):
    return 0.5 * g.cfg.tau * ((u @ g.R[0] * u).sum(-1) - (v @ g.S[0] * v).sum(-1))


def terminal(g, x):
    return 0.5 * torch.einsum("bi,tij,bj->bt", x, g.Q, x) + x @ g.q.T + g.c


def rollout(g, alpha, br, x, p, policy=None):
    """One P2 command per completed history, chosen before branching."""
    x, mass = x[None], p[None]
    if policy is not None:
        z = policy.initialize(x, mass)
    total = x.new_zeros(())
    for k, (U, V) in enumerate(zip(br.informed, br.opponent, strict=True)):
        public = state(x)
        v = (
            (V @ public[..., None]).squeeze(-1)
            if policy is None
            else policy.act(k, x, z)
        )
        u = (U @ public[:, None, :, None]).squeeze(-1).flatten(0, 1)
        v = v.repeat_interleave(2, 0)
        mass = (mass[:, :, None] * alpha[k, : len(x)]).transpose(1, 2).flatten(0, 1)
        total += mass.sum(1) @ running(g, u, v)
        if policy is not None:
            z = policy.advance(z.repeat_interleave(2, 0), u, v)
        x = (x @ g.A.T).repeat_interleave(2, 0) + u @ g.B1.T + v @ g.B2.T
    torch.testing.assert_close(mass.sum(0), p, rtol=0, atol=1e-12)
    return total + (mass * terminal(g, x)).sum()


def informed_infimum(g, policy, x, p):
    """Prove tightness by attaining both typewise dual floors, or fail."""
    z = policy.initialize(x, p)
    floor = z - policy.stages[0].pure(x, z)[0]
    X, Z = x.expand(2, -1), z.expand(2, -1)
    costs = x.new_zeros(2)
    for k, stage in enumerate(policy.stages):
        # The deterministic command is predictable from past actions.
        v = policy.act(k, X, Z)
        if stage.pooled_curvature > 0:
            d = Z.diff().flatten() / 2 - state(X) @ stage.value[:-1, -1]
            m = (d / stage.value[-1, -1]).clamp(-1, 1)
        else:
            m = x.new_tensor([-1.0, 1.0])
        u = stage.informed(X, m, v)
        costs += running(g, u, v)
        X = X @ g.A.T + u @ g.B1.T + v @ g.B2.T
        Z = policy.advance(Z, u, v)
    costs += terminal(g, X).diag()
    torch.testing.assert_close(costs, floor, rtol=0, atol=1e-11)
    return p @ costs


@torch.no_grad()
def measure(p1, p2):
    torch.set_num_threads(1)
    g = hexner(10)
    x, p = g.default_initial_state(), g.default_prior()
    trace = json.loads((p1 / "trace.json").read_text())
    if (trace["game"], trace["tau"], trace["horizon"], trace["separation"]) != (
        "hexner",
        g.cfg.tau,
        g.cfg.K,
        1e-3,
    ):
        raise ValueError("P1 configuration mismatch")
    seed = trace["seed"]
    with np.load(p1 / "checkpoints.npz") as ck:
        steps = ck["update"].tolist()
        if steps != [r["update"] for r in trace["rows"]] or len(set(steps)) != len(
            steps
        ):
            raise ValueError("Mismatched P1 updates")
        trees = dict(zip(steps, ck["logits"], strict=True))
    recorded = {r["update"]: r["br_p2"] for r in trace["rows"]}

    def load_actor(step):
        ck = torch.load(
            p2 / f"hexner-{seed}-{step}.pt", map_location="cpu", weights_only=True
        )
        record = ck["record"]
        if (record["name"], record["seed"], record["step"]) != ("hexner", seed, step):
            raise ValueError("Mismatched P2 checkpoint")
        return ck["model"]

    return score_pairs(g, x, p, seed, trees, recorded, load_actor)


@torch.no_grad()
def score_pairs(g, x, p, seed, trees, recorded, load_actor):
    """Score the same checkpoints for trained and portable policy formats."""
    value = -2880 / 6413
    np.testing.assert_allclose(
        informed_infimum(g, PurePolicy(g), x, p), value, atol=1e-11, rtol=0
    )
    actor = DualActor(g.dx, g.I, g.cfg.K).double()
    rows = []
    for step in range(0, 1501, 100):
        actor.load_state_dict(load_actor(step))
        policy = PurePolicy(g, actor)
        alpha = probabilities(torch.from_numpy(trees[step]), g.cfg.K)
        br = best_response(g, alpha, x, p, 1e-3)
        B = rollout(g, alpha, br, x, p).item()
        np.testing.assert_allclose([br.value, recorded[step]], B, atol=1e-11, rtol=0)
        J = rollout(g, alpha, br, x, p, policy).item()
        L = informed_infimum(g, policy, x, p).item()
        if (
            not np.isfinite([B, J, L]).all()
            or min(B - J, J - L, B - value, value - L) < -1e-11
        ):
            raise ArithmeticError("Invalid simultaneous bracket")
        rows.append(
            {
                "step": step,
                "J": J,
                "B": B,
                "L": L,
                "p1_gain": J - L,
                "p2_gain": B - J,
                "nash_conv": B - L,
                "exploitability": (B - L) / 2,
            }
        )
    return {
        "seed": seed,
        "x": x.tolist(),
        "prior": p.tolist(),
        "value": value,
        "rows": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("p1", type=Path)
    cli.add_argument("p2", type=Path)
    cli.add_argument("output", type=Path)
    options = cli.parse_args()
    data = measure(options.p1, options.p2)
    options.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
