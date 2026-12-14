"""Physical P1 responses against frozen, possibly mixed, LQ policies.

An announcement callback takes (k, x, context) and returns probabilities,
child targets and physical commands. Its root context is the known prior.
P1 acts at public information sets. Ranks below identify distinct observed
commands in lexicographic order conditional on the public history.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize


@dataclass
class Response:
    cost: float
    controls: dict
    evaluations: int
    converged: bool


class PhysicalGame:
    """Full-horizon CPU evaluation. No probability threshold or label observations."""

    def __init__(self, game, announce, *, timing):
        if timing not in ("lower", "simultaneous"):
            raise ValueError("Invalid timing")
        self.timing = timing
        self.announce = announce
        self.K = game.cfg.K
        self.dt = game.cfg.tau
        self.A, self.B, self.D, self.R, self.S, self.Q, self.q, self.c = [
            torch.as_tensor(getattr(game, key), dtype=torch.double, device="cpu")
            .detach()
            .clone()
            for key in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
        ]
        self.I = len(self.Q)
        self.du = self.B.shape[1]
        if self.K < 1 or not 0 < self.dt < float("inf"):
            raise ValueError("Invalid horizon")

    @torch.no_grad()
    def cost(self, x, p, kind, controls, *, visited=None):
        """A response table maps (stage, observed command ranks) to u.

        Missing keys use zero. The policy can change its support in
        response to deviations. The same rule applies at new histories.
        """
        x, p = [torch.as_tensor(a, dtype=torch.double, device="cpu") for a in (x, p)]
        if (
            x.shape != (len(self.A),)
            or p.shape != (self.I,)
            or not 0 <= kind < self.I
            or not torch.isfinite(x).all()
            or not torch.isfinite(p).all()
            or p.min() < 0
            or abs(p.sum() - 1) > 1e-12
        ):
            raise ValueError("Invalid start")
        zero = x.new_zeros(self.du)

        def command(key):
            if visited is not None:
                visited.add(key)
            a = torch.as_tensor(controls.get(key, zero), dtype=x.dtype)
            if a.shape != zero.shape or not torch.isfinite(a).all():
                raise ValueError("Invalid response")
            return a

        def visit(k, state, history, memories):
            if k == self.K:
                return (
                    0.5 * state @ self.Q[kind] @ state
                    + self.q[kind] @ state
                    + self.c[kind]
                )
            groups = {}
            for reach, z in memories:
                w, y, v = self.announce(k, state, z)
                if (
                    w.ndim != 1
                    or y.shape != (len(w), self.I)
                    or v.shape != (len(w), self.D.shape[1])
                    or any(
                        t.dtype != x.dtype
                        or t.device != x.device
                        or not torch.isfinite(t).all()
                        for t in (w, y, v)
                    )
                    or not 0 < (w > 0).sum() <= self.I
                    or (w < 0).any()
                    or abs(w.sum() - 1) > 1e-10
                ):
                    raise ArithmeticError("Invalid P2 announcement")
                if k and not torch.allclose(w @ y, z, atol=1e-9, rtol=1e-10):
                    raise ArithmeticError("P2 split changed its expected dual target")
                for j in (w > 0).nonzero().flatten():
                    mass = reach * w[j]
                    if mass <= 0:
                        raise ArithmeticError("Underflow in a positive branch")
                    groups.setdefault(tuple(v[j].tolist()), []).append((mass, y[j]))
            common = command((k, history)) if self.timing == "simultaneous" else None
            result = state.new_zeros(())
            for rank, physical in enumerate(sorted(groups)):
                sub = history + (rank,)
                u = command((k, sub)) if common is None else common
                v = state.new_tensor(physical)
                group = groups[physical]
                prob = sum(a for a, _ in group)
                r = 0.5 * self.dt * (u @ self.R @ u - v @ self.S @ v)
                nxt = self.A @ state + self.B @ u + self.D @ v
                latent = [(a / prob, z - r) for a, z in group]
                result = result + prob * (r[kind] + visit(k + 1, nxt, sub, latent))
            return result

        value = visit(0, x, (), [(1.0, p)])
        if not torch.isfinite(value):
            raise ArithmeticError("Nonfinite response cost")
        return float(value)

    def search(self, x, p, kind, *, budget, initial=None):
        """Derivative-free search, retaining the cheapest feasible response.

        Rebuild the parameter set if a trial exposes additional histories.
        A numerical local response gives an upper estimate of security.
        """
        if not isinstance(budget, int) or budget < 1:
            raise ValueError("Invalid budget")
        best = (
            {}
            if initial is None
            else {k: np.array(u, dtype=float, copy=True) for k, u in initial.items()}
        )
        keys = set(best)
        value = self.cost(x, p, kind, best, visited=keys)
        n = 1
        converged = False

        class Expand(Exception):
            pass

        while n < budget:
            order = sorted(keys)
            start = np.concatenate([best.get(key, np.zeros(self.du)) for key in order])

            def trial(a, order=order):
                nonlocal n, value, best
                if n >= budget:
                    raise Expand()
                table = dict(zip(order, a.reshape(-1, self.du).copy(), strict=True))
                score = self.cost(x, p, kind, table, visited=keys)
                n += 1
                if score < value:
                    value, best = score, table
                if len(keys) > len(order):
                    raise Expand()
                return score

            try:
                sol = minimize(
                    trial,
                    start,
                    method="Powell",
                    options={"maxfev": budget - n, "xtol": 1e-7, "ftol": 1e-10},
                )
            except Expand:
                continue
            converged = bool(sol.success)
            break
        replay = self.cost(x, p, kind, best)
        if abs(replay - value) > 1e-10 * (1 + abs(value)):
            raise ArithmeticError("Response failed replay")
        return Response(value, best, n, converged)
