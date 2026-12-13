"""Amortized policies for simultaneous games, in physical control coordinates."""

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from .causal import causal_game, physical_policy
from .security import HistoryPolicy, SequenceGame


@dataclass(frozen=True)
class Plan:
    """P1's action is a type-dependent plan plus a causal response to P2."""

    controls: np.ndarray
    response: np.ndarray

    def action(self, history):
        k, du = self.controls.shape
        dv = self.response.shape[1] // k
        past = np.asarray(history, dtype=float)
        t = len(past)
        if (
            t >= k
            or (past.shape != (t, dv) and past.shape != (0,))
            or not np.isfinite(past).all()
        ):
            raise ValueError("Expected completed P2 controls")
        return (
            self.controls[t]
            + self.response[t * du : (t + 1) * du, : t * dv] @ past.ravel()
        )


@dataclass(frozen=True)
class ContextPair:
    """Both policies for one public context. P2 never receives the type."""

    p2: HistoryPolicy
    plans: np.ndarray
    D: np.ndarray

    def p1(self, kind):
        if kind not in (0, 1):
            raise ValueError("Expected type zero or one")
        return Plan(self.plans[kind], self.D)


def context_features(x, p, nx):
    x, p = np.asarray(x, dtype=float), np.asarray(p, dtype=float)
    if x.shape != (nx,) or not np.isfinite(x).all():
        raise ValueError("Invalid initial state")
    if (
        p.shape != (2,)
        or not np.all(p >= 0)
        or not np.isclose(p.sum(), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected two probabilities")
    return np.r_[x, p[1], 1.0]


@dataclass(frozen=True)
class CommonPolicy:
    """A learned linear context layer and shared strictly causal history weights."""

    context: np.ndarray
    contrast: np.ndarray
    gain: np.ndarray
    D: np.ndarray

    def __post_init__(self):
        k, dv, _, du = self.gain.shape
        if (
            self.context.ndim != 2
            or self.context.shape[0] != k * (du + dv)
            or self.context.shape[1] < 3
        ):
            raise ValueError("Wrong context dimensions")
        if self.contrast.shape != (k, du) or self.D.shape != (k * du, k * dv):
            raise ValueError("Wrong plan dimensions")
        if np.any(self.D[np.arange(k * du)[:, None] // du <= np.arange(k * dv) // dv]):
            raise ValueError("P1 cannot see future or current controls")
        if not all(np.isfinite(getattr(self, f.name)).all() for f in fields(self)):
            raise ValueError("Nonfinite weights")
        HistoryPolicy(np.zeros((k, dv)), self.gain)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            np.savez_compressed(stream, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(**data)

    def __call__(self, x, p):
        f = context_features(x, p, self.context.shape[1] - 2)
        k, du = self.contrast.shape
        y = self.context @ f
        plans = (
            y[: k * du].reshape(k, du)
            + (np.arange(2) - f[-2])[:, None, None] * self.contrast
        )
        return ContextPair(
            HistoryPolicy(y[k * du :].reshape(k, -1), self.gain), plans, self.D
        )


def train_common(game, states, priors, *, feedback=False):
    """Solve the empirical security problem by centering and shared-gain fitting.

    For every gain, the optimal intercept centers the mean response at the
    complete-information saddle for the prior-averaged linear term. The
    remaining gain-dependent term is a common scalar times p[0]*p[1].
    Thus an interior representative suffices for the gain solve, while the
    linear layer is fitted jointly to the context stationarity equations.
    """
    states, priors = (np.asarray(a, dtype=float) for a in (states, priors))
    nx = len(game.A)
    X = np.stack(
        [context_features(x, p, nx) for x, p in zip(states, priors, strict=True)]
    )
    if np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError("Training inputs must span the context features")
    if np.any(priors <= 0):
        raise ValueError("Training priors must be interior")
    for name in ("Q", "R", "S"):
        H = np.asarray(getattr(game, name))
        if len(H) != 2 or not np.array_equal(H[0], H[1]):
            raise ValueError("Requires common quadratic terms for two types")
    mean = SequenceGame.condense(game, states.mean(0))
    n, m = mean.steps * mean.du, mean.steps * mean.dv
    D = np.zeros((n, m))
    if feedback:
        mean, D = causal_game(game, mean)
    # Regress the stationarity right-hand side, with one solve for all features.
    A, B, C, Q, q = map(np.asarray, (game.A, game.B1, game.B2, game.Q, game.q))
    k = mean.steps
    reach = np.column_stack(
        [np.linalg.matrix_power(A, j) @ b for b in (B, C) for j in reversed(range(k))]
    )
    reach[:, n:] += reach[:, :n] @ D
    rhs = -(states @ np.linalg.matrix_power(A, k).T @ Q[0] + priors @ q) @ reach
    coeff = np.linalg.lstsq(X, rhs, rcond=None)[0].T
    center = np.linalg.solve(mean.matrix[0, :-1, :-1], coeff)
    fit = mean.fit(priors.mean(0))
    physical = physical_policy(fit.p2, D)
    L = physical.gain.reshape(m, n)
    # Physical controls U=W+D V. The offset compensates the full mean U.
    intercept = center[n:] - L @ (center[:n] + D @ center[n:])
    model = CommonPolicy(
        np.vstack([center[:n], intercept]), fit.p1[1] - fit.p1[0], physical.gain, D
    )
    return model, fit
