"""Local simultaneous response derivatives for regular, contact-free flight.

The original headless simulator supplies the objective. A separate
reconstruction of the executed controls supplies the adjoint. The root
and the public signaling law are fixed during differentiation.
"""

from functools import lru_cache

import numpy as np

from .flight_compiled import batch
from .flight_history import PUBLIC, lifted
from .flight_transition import tracker


@lru_cache(None)
def _trace_jacobian():
    import casadi as ca

    x = ca.SX.sym("state_and_command", 15)
    _, trace = tracker(monitor=True)(x[:12], x[12:])
    return ca.Function("controller_errors", [x], [ca.jacobian(trace, x)])


def _check_switches(t, r, gains):
    x = r.states[t.parent].reshape(-1, 2, 12)
    commands = np.c_[r.u, r.v[t.vid]].reshape(-1, 2, 3)
    _, err = batch(len(x) * 2, monitor=True)(
        x.reshape(-1, 12).T, commands.reshape(-1, 3).T
    )
    trace = err.T.reshape(-1, 2, 30)
    ties = abs(abs(trace) - 1) < 1e-8
    # At reset the first velocity error, and the next horizontal
    # errors, are exactly the command. Use the feasible derivative.
    ties[t.levels[0], :, :5] = False
    for e, v in zip(*np.where(ties.any(2)), strict=True):
        if v:
            raise ArithmeticError("Nonsmooth opponent acceleration")
        if t.parent[e] < 0:
            continue
        # A pinned P1 acceleration can be differentiable along feedback.
        # Its raw error must be constant to first order on that branch.
        D = np.asarray(_trace_jacobian()(np.r_[x[e, v], commands[e, v]]))[ties[e, v]]
        derivative = D[:, 12:] @ gains[e]
        derivative[:, :12] += D[:, :12]
        if np.max(abs(derivative)) > 1e-7:
            raise ArithmeticError("Unresolved P1 acceleration switch")


def _gain(raw, du, delta):
    if du.shape != (*raw.shape, 24) or not np.isfinite(du).all():
        raise ValueError("Invalid policy derivative")
    if np.any((abs(abs(raw) - 1) < 1e-9) & (np.max(abs(du), axis=2) > 1e-9)):
        raise ArithmeticError("Ambiguous command clipping")
    K = du.copy()
    K[abs(raw) >= 1.0] = 0
    if len(raw) == 2:
        a, b = raw.clip(-1, 1)
        distance = np.linalg.norm(a - b)
        if abs(distance - delta) < 1e-9 or (
            distance < delta and abs(b[0] + 3 * delta - 1) < 1e-9
        ):
            raise ArithmeticError("Ambiguous label encoding")
    return K


def response_gradient(law, engine, seed, policy, v, *, delta=1e-3):
    """Return the native score and the gradient in public-history coordinates."""
    t = law.tree
    gains = np.full((len(t.edges), 3, 24), np.nan)

    def record(x, h, past):
        raw, K = policy.linearize(x, h, past)
        # The reset does not depend on the optimization variables.
        gains[law.children[h]] = _gain(raw, K, delta) if h else 0.0
        return raw

    score = law.evaluate(engine, seed, record, v, delta=delta)
    if score.contacts.any() or not np.all(score.lengths == t.task.steps):
        raise ArithmeticError("No free-flight derivative at contact")
    r = t.play(lifted(score.states[-1]), law.mass, score.u, score.v)
    if (
        not np.isfinite(gains).all()
        or np.max(abs(score.states - r.states[:, PUBLIC])) > 1e-10
        or np.max(abs(score.path_cost - r.path_cost)) > 1e-10
        or abs(r.cost - score.cost) > 1e-10
    ):
        raise ArithmeticError("Unverified native response")
    _check_switches(t, r, gains)
    return score, t.pullback(r, feedback=gains, fixed_reset=True).v
