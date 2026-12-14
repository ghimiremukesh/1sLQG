"""Shared-announcement Riccati elimination for a fixed informed test tree.

The branches describe adversarial continuations. Each parent has exactly
one v. Each child can have its own u. A test value alone is not a security
guarantee. Applicable to the unrestricted uniform saddle domain.
"""

from dataclasses import dataclass

import torch

from .dual_tests import terminal


@dataclass
class ResponseResult:
    value: torch.Tensor
    announcement: torch.Tensor
    costs: torch.Tensor
    # Increasing time order. Each parent acts without the current child.
    u: tuple
    v: tuple


class ResponseTree:
    """Full remaining horizon. Unique paths name tests, not P2 actions."""

    def __init__(self, game, paths, types, *, start=0, device="cpu"):
        self.start = start
        self.horizon = game.cfg.K - start
        self.tau = game.cfg.tau
        if not 0 <= start < game.cfg.K or not 0 < self.tau < float("inf"):
            raise ValueError("Invalid start time or time scaling")
        self.A, self.B, self.D, self.R, self.S = (
            torch.as_tensor(getattr(game, key), dtype=torch.double, device=device)
            .detach()
            .clone()
            for key in ("A", "B1", "B2", "R", "S")
        )
        self.terminal = terminal(game).matrix.to(device)
        n = self.A.size(0)
        self.I = len(self.terminal)
        self.nu = self.B.size(1)
        self.nv = self.D.size(1)
        if not all(
            torch.isfinite(t).all()
            for t in (self.A, self.B, self.D, self.R, self.S, self.terminal)
        ) or any(
            t.size(0) != self.I or not torch.equal(t, t.mT) for t in (self.R, self.S)
        ):
            raise ValueError("Invalid game")
        h = torch.as_tensor(paths, device=device)
        typ = torch.as_tensor(types, device=device)
        if (
            h.ndim != 2
            or h.size(1) != self.horizon
            or not len(h)
            or h.dtype != torch.long
            or typ.dtype != torch.long
            or typ.shape != (len(h),)
            or (h < 0).any()
            or (typ < 0).any()
            or (typ >= self.I).any()
        ):
            raise ValueError("Expected integer full-length paths and terminal types")
        self.types = typ.clone()
        # Avoid packing long paths into machine integers.
        node = torch.zeros_like(typ)
        parent = []
        maps = []
        self.count = [1]
        for labels in h.T:
            edges, node = torch.unique(
                torch.stack((node, labels), -1), dim=0, sorted=True, return_inverse=True
            )
            parent.append(edges[:, 0])
            maps.append(node)
            self.count.append(len(edges))
        if self.count[-1] != len(h):
            raise ValueError("Distinct test leaves required")
        self.parents = tuple(parent)
        self.maps = tuple(maps)
        self.order = node.argsort()
        self.t = typ[self.order]
        T = self.A.new_zeros(n + 1, n + 1 + self.nv + self.nu)
        T[:n, :n] = self.A
        T[n, n] = 1.0
        T[:n, n + 1 : -self.nu] = self.D
        T[:n, -self.nu :] = self.B
        self.T = T

    def _mix(self, prob, M):
        return (prob @ M.flatten(1)).reshape(*prob.shape[:2], *M.shape[1:])

    def _aggregate(self, k, a):
        return a.new_zeros(len(a), self.count[k], *a.shape[2:]).index_add(
            1, self.parents[k], a
        )

    def solve(self, x, mass, *, envelope=False):
        """Return fixed-test values, current v, and complete realized costs.

        Positive masses are normalized per example. For a value-only
        objective the envelope path avoids differentiating the controls.
        """
        if (
            x.shape != (len(mass), self.A.size(0))
            or mass.shape != (len(x), len(self.types))
            or not len(x)
            or not (mass > 0).all()
            or not all(
                t.dtype == self.A.dtype
                and t.device == self.A.device
                and torch.isfinite(t).all()
                for t in (x, mass)
            )
        ):
            raise ValueError("Invalid public inputs or test probabilities")
        if envelope and x.requires_grad:
            raise ValueError("The mass envelope requires fixed public states")
        weights = mass / mass.sum(-1, keepdim=True)
        if envelope:
            with torch.no_grad():
                r = self._solve(x, weights)
            r.value = (r.costs * weights).sum(-1)
            return r
        return self._solve(x, weights)

    def _solve(self, x, w):
        batch = len(x)
        nu, nv = self.nu, self.nv
        joints = [
            w[:, :, None][:, self.order] * torch.nn.functional.one_hot(self.t, self.I)
        ]
        for k in reversed(range(self.horizon)):
            joints.append(self._aggregate(k, joints[-1]))
        joints.reverse()
        P = self.terminal[self.t].expand(batch, -1, -1, -1)
        feedback = []
        for k in reversed(range(self.horizon)):
            parent = self.parents[k]
            reach = joints[k + 1].sum(-1, keepdim=True)
            rho = joints[k + 1] / reach
            weight = reach / joints[k].sum(-1, keepdim=True)[:, parent]
            H = self.T.T @ P @ self.T
            H[:, :, -nu:, -nu:] += self.tau * self._mix(rho, self.R)
            H[:, :, -nu - nv : -nu, -nu - nv : -nu] -= self.tau * self._mix(rho, self.S)
            with torch.no_grad():
                torch.linalg.cholesky(H[..., -nu:, -nu:])
            U = -torch.linalg.solve(H[..., -nu:, -nu:], H[..., -nu:, :-nu])
            C = H[..., :-nu, :-nu] + H[..., :-nu, -nu:] @ U
            with torch.no_grad():
                torch.linalg.cholesky(-C[..., -nv:, -nv:])
            M = self._aggregate(k, weight[..., None] * C)
            V = -torch.linalg.solve(M[..., -nv:, -nv:], M[..., -nv:, :-nv])
            P = M[..., :-nv, :-nv] + M[..., :-nv, -nv:] @ V
            P = (P + P.mT) * 0.5
            feedback.append((U, V))
        s = torch.cat((x, torch.ones_like(x[:, :1])), 1)[:, None, :, None]
        value = (s.mT @ P @ s).reshape(batch) * 0.5
        u, v = [], []
        cost = w.new_zeros(batch, 1, self.I)
        for k, (U, V) in enumerate(reversed(feedback)):
            parent = self.parents[k]
            vk = V @ s
            sv = torch.cat((s, vk), dim=2)[:, parent]
            uk = U @ sv
            s = self.T @ torch.cat((sv, uk), 2)
            u.append(uk.squeeze(-1))
            v.append(vk.squeeze(-1))

            def effort(a, M):
                return (
                    (a @ M.flatten(0, 1).T).view(*a.shape[:2], self.I, -1)
                    * a.unsqueeze(-2)
                ).sum(-1)

            cost = (cost - self.tau * 0.5 * effort(v[-1], self.S))[
                :, parent
            ] + self.tau * 0.5 * effort(u[-1], self.R)
        rows = cost.gather(2, self.t[None, :, None].expand(batch, -1, 1)).squeeze(-1)
        rows = rows + 0.5 * (s.mT @ self.terminal[self.t] @ s).reshape(batch, -1)
        costs = rows[:, self.maps[-1]]
        if not torch.isfinite(costs).all() or not torch.allclose(
            (w * costs).sum(1), value, atol=2e-9, rtol=1e-9
        ):
            raise ArithmeticError(
                "Test trajectory does not match the backward recursion"
            )
        return ResponseResult(value, v[0][:, 0], costs, tuple(u), tuple(v))
