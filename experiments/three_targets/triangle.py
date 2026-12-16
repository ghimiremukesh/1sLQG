"""Ten-step homing with a private direction-dependent effort penalty."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog

from oslqg_bench.lq import GameConfig
from oslqg_bench.lq.games.base_lq_game import BaseLQGame
from oslqg_bench.lq.primal_response import best_response, fixed_tree

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
DATA = Path(__file__).resolve().parents[2] / "results/simultaneous/three-targets"
OUT = Path(os.environ.get("THREE_TARGETS_OUT", "runs/three-targets"))
K, I = 10, 3
dt, r, w, extra = 1 / K, 0.025, 0.1, 0.025
goals = torch.tensor([[1.0, 0.0], [-0.5, 3**0.5 / 2], [-0.5, -(3**0.5) / 2]])
b = (np.arange(K)[::-1] + 0.5) * dt**2


class Triangle(BaseLQGame):
    def __init__(self):
        super().__init__(GameConfig(I=I, K=K, T=1.0, dtype=torch.float64))
        eye = torch.eye(2)
        z = torch.zeros_like(eye)
        A = torch.eye(8)
        A[:2, 2:4] = A[4:6, 6:] = dt * eye
        B = torch.cat((0.5 * dt**2 * eye, dt * eye))
        R = (r + extra) * eye - extra * goals[:, :, None] * goals[:, None, :]
        q = torch.cat((-2 * goals, goals * 0, 2 * goals, goals * 0), 1)
        for key, tensor in {
            "A": A,
            "B1": torch.cat((B, B * 0)),
            "B2": torch.cat((B * 0, B)),
            "R": 2 * R,
            "S": 2 * w * eye.repeat(I, 1, 1),
            "Q": 2 * torch.block_diag(eye, z, -eye, z).repeat(I, 1, 1),
            "q": q,
            "c": torch.zeros(I),
        }.items():
            self.register_buffer("_" + key, tensor)

    def default_prior(self):
        return torch.full((I,), 1 / I)

    def default_initial_state(self):
        return torch.zeros(8)


def reference(g, lag):
    # Matching construction is just a search for F. The direct quadratic check
    # below verifies security without relying on LP feasibility tolerances.
    c1, c2 = [np.outer(b, b) + dt * cost * np.eye(K) for cost in (r, w)]
    G, H = [np.linalg.cholesky(c[::-1, ::-1])[::-1, ::-1].T for c in (c1, c2)]
    a, d = np.linalg.solve(G.T, b), np.linalg.solve(H.T, b)
    tail = np.r_[np.cumsum(b[::-1] ** 2)[::-1], 0]
    vals = [
        dt * r / (dt * r + tail[j]) - dt * w / (dt * w + tail[min(j + lag, K)])
        for j in range(K + 1)
    ]
    s = int(np.argmin(vals))
    M = np.zeros((K, K))
    for start, end, early in [(0, s, True), (s, K - lag, False)]:
        # Before disclosure use each earlier innovation to match P1 stationarity.
        # After disclosure require the induced P2 controls to be a best response.
        edges = [(i, j) for i in range(start, end) for j in range(i + lag, end + lag)]
        D = np.eye(K)[[i for i, j in edges]].T
        E = np.eye(K)[[j for i, j in edges]].T
        eq, req, cap, budg = (D, a * a, E, d * d) if early else (E, d * d, D, a * a)
        rows = eq.any(1)
        opt = linprog(
            np.r_[np.zeros(len(edges)), 1],
            A_ub=np.c_[cap, -budg],
            b_ub=np.zeros(K),
            A_eq=np.c_[eq[rows], np.zeros(sum(rows))],
            b_eq=req[rows],
            method="highs",
        )
        assert opt.success
        for mass, (i, j) in zip(opt.x[:-1], edges, strict=True):
            M[j, i] = mass / (a[i] * d[j])
    F = np.tril(np.linalg.solve(H, M @ G), -lag)
    # P1 plans are zero until s and optimal tracking thereafter. With zero mean,
    # P2 cannot improve by moving before it learns the target at s+lag.
    u = b * (np.arange(K) >= s) / (dt * r + tail[s])
    v = b * (np.arange(K) >= s + lag) / (dt * w + tail[s + lag])
    np.testing.assert_allclose(F @ u, v, atol=1e-10)
    mins, curv = [], []
    for t, Ri in zip(goals.numpy(), g.R.numpy() / 2, strict=True):
        Q = np.kron(np.outer(b, b) - F.T @ c2 @ F, np.eye(2)) + dt * np.kron(
            np.eye(K), Ri
        )
        h = np.kron(b - F.T @ b, t)
        curv.append(np.linalg.eigvalsh(Q)[0])
        assert curv[-1] > 0
        ustar = np.linalg.solve(Q, h)
        np.testing.assert_allclose(ustar, np.kron(u, t), atol=1e-10)
        mins.append(float(-h @ ustar))
    assert abs(np.mean(mins) - vals[s]) < 1e-12
    return {
        "lag": lag,
        "first_move_zero_based": s,
        "lower": float(np.mean(mins)),
        "upper": vals[s],
        "min_curvature": min(curv),
        "F": F.tolist(),
        "u": u.tolist(),
        "v": v.tolist(),
        "candidates": vals,
    }


def probs(z):
    levels = z.softmax(-1).split([I**j for j in range(K)])
    return torch.stack(
        [torch.nn.functional.pad(v, (0, 0, 0, 0, 0, I**K - len(v))) for v in levels]
    )


@torch.no_grad()
def rollout(alpha, policy, F=None, ordered=False):
    """Independent forward replay of the original dynamics and typewise cost."""
    mass = torch.ones(1, I) / I
    state = torch.zeros(1, 8)
    u_hist = torch.empty(1, 0, 2)
    running = 0.0
    revealed = []
    separation = np.inf
    stationarity = 0.0
    for k in range(K):
        n = len(state)
        mean = mass @ goals / mass.sum(1, keepdim=True)
        if ordered:
            U = (policy.K_u[k] @ state[:, None, :, None]).squeeze(-1) + policy.kappa_u[
                k
            ]
            V = (policy.K_v[k] @ state[:, None, :, None]).squeeze(-1) + policy.kappa_v[
                k
            ]
        else:
            z = torch.cat([state, torch.ones(n, 1)], 1)
            U = (policy.informed[k] @ z[:, None, :, None]).squeeze(-1)
            separation = min(
                separation,
                min(
                    (U[:, i] - U[:, j]).norm(dim=1).min().item()
                    for i in range(I)
                    for j in range(i)
                ),
            )
            if F is None:
                Y = state[:, 4:6] + (1 - k * dt) * state[:, 6:]
                V = (policy.opponent[k] @ z[:, :, None]).squeeze(-1)
                # Independent optimal tracking formula conditional on past signals.
                opt = b[k] * (mean - Y) / (w * dt + sum(b[k:] ** 2))
                stationarity = max(stationarity, (opt - V).abs().max().item())
            else:
                V = (F[k, :k, None] * u_hist).sum(1)
            V = V[:, None, :].expand(-1, I, -1)
        U, V = U.reshape(-1, 2), V.reshape(-1, 2)
        u_hist = torch.cat([u_hist.repeat_interleave(I, 0), U[:, None, :]], 1)
        mass = (mass[:, :, None] * alpha[k, :n]).transpose(1, 2).reshape(-1, I)
        revealed.append(float(((mass @ goals).square().sum(1) / mass.sum(1)).sum()))
        cost = (
            (r + extra) * U.square().sum(1, True)
            - extra * (U @ goals.T).square()
            - w * V.square().sum(1, True)
        )
        running += dt * (mass * cost).sum()
        X, D, Y, E = state.repeat_interleave(I, 0).chunk(4, 1)
        state = torch.cat(
            [
                X + dt * D + 0.5 * dt**2 * U,
                D + dt * U,
                Y + dt * E + 0.5 * dt**2 * V,
                E + dt * V,
            ],
            1,
        )
    assert abs(mass.sum() - 1) < 1e-12 and (mass > 0).all()
    end = ((state[:, None, :2] - goals) ** 2 - (state[:, None, 4:6] - goals) ** 2).sum(
        2
    )
    return float(running + (mass * end).sum()), revealed, separation, stationarity


def score(g, z, refs, step, seed, delta=1e-3):
    x, p = g.default_initial_state(), g.default_prior()
    alpha = probs(z.detach())
    sol = fixed_tree(g, alpha, p)[2]
    br = best_response(g, alpha, x, p, delta=delta)
    B, info, sep, control_error = rollout(alpha, br)
    primal = rollout(alpha, sol, ordered=True)[0]
    J = rollout(alpha, br, torch.tensor(refs[1]["F"]))[0]
    L = refs[1]["lower"]
    assert (
        sep > delta
        and abs(B - br.value) < 1e-10
        and abs(primal - br.primal) < 1e-10
        and control_error < 1e-9
    )
    assert L - 1e-11 <= J <= B + 1e-11 and primal >= refs[0]["lower"] - 1e-11
    return dict(
        seed=seed,
        step=step,
        delta=delta,
        primal=primal,
        ordered_gap=primal - refs[0]["lower"],
        B=B,
        J=J,
        L=L,
        p1_security_gap=B - L,
        p1_deviation=J - L,
        p2_deviation=B - J,
        nashconv=B - L,
        exploitability=(B - L) / 2,
        separation=sep,
        control_error=control_error,
        root_error=abs(primal - br.primal),
        response_error=abs(B - br.value),
        **{f"disclosed_{i + 1}": v for i, v in enumerate(info)},
    )


STEPS = [0, 1, 5, 10, 25, 50, 100, 200, 300, 500, 750, 1000]

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    g = Triangle()
    (OUT / "references.json").write_text(
        json.dumps([reference(g, h) for h in (0, 1)], indent=2) + "\n"
    )
