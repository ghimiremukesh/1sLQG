"""Search for active flight controller limits on the full ordered tree.

The auxiliary accelerations are eliminated before the original equations are
checked. Candidates still require local curvature checks and native replay.
"""

import numpy as np

from .flight_compiled import batch
from .flight_pattern import Pattern
from .flight_switch import detect


def _errors(t, x0, a):
    """Return unsaturated command errors from the unmodified physical map."""
    x = np.empty((len(a) + 1, 24))
    x[-1] = x0
    errors = np.empty((len(a), 2, 10, 3))
    for idx in t.levels:
        y, v = batch(2 * len(idx), monitor=True)(
            x[t.parent[idx]].reshape(-1, 12).T, a[idx].reshape(-1, 3).T
        )
        x[idx] = np.asarray(y).T.reshape(-1, 24)
        errors[idx] = np.asarray(v).T.reshape(-1, 2, 10, 3)
    if not np.isfinite(errors).all():
        raise ArithmeticError("Nonfinite controller trace")
    return errors


def _cross(p):
    """Jacobian of positions and guards in auxiliary acceleration coordinates."""
    sw = p.switches
    B = np.zeros((len(p.weight), len(sw.spec)))
    n = len(p.w)
    chain = {}
    leaf = {e: k for k, e in enumerate(p.end)}
    for e in p.live:
        parent = p.tree.parent[e]
        for v in (0, 1):
            ids = sw.groups.get((e, v), [])
            prev = chain.get((parent, v))
            if prev is None and not ids:
                continue
            if prev is None:
                dx = np.zeros((12, len(sw.spec)))
            else:
                dx = prev
            if ids:
                D = sw.cache[e, v]
                y = D[:, :12] @ dx
                y[:, ids] += D[:, 15:] * sw.sign[ids]
                B[n + np.array(ids)] = sw.sign[ids, None] * y[12:]
                fut = y[:12]
            else:
                fut = sw.jac[e, v, :, :12] @ dx
            chain[e, v] = fut
            if e in leaf:
                h = leaf[e] * 6 + v * 3
                B[h : h + 3] = fut[:3]
    return B


def _direction(p, y, L, B, a, c, z, proximal, refine, rho=0.025, *, resolve=False):
    """Solve the local projected equations with two complementarity pairs per clip."""
    n = len(p.w)
    size = len(y)
    m = len(c)
    K = L.T.multiply(p.weight).tocsr().multiply((1 / p.D)[:, None]).tocsr()
    E = B.T * p.weight[None, :] / p.switches.reach[:, None]
    off = y - L @ a - B @ c

    def residual(w):
        z = w[:size]
        c = w[size:]
        raw = (proximal * a - K @ z) / (1 + proximal)
        # When two acceleration limits meet the command box, the exact
        # projection may have zero slope throughout Newton's search. Use
        # a smooth box only in this auxiliary direction and let its width
        # vanish along with the complementarity smoothing parameter.
        if resolve:
            u = 0.5 * (np.hypot(raw + 1, 100 * mu) - np.hypot(raw - 1, 100 * mu))
        else:
            u = raw.clip(-1, 1)
        Y = off + L @ u + B @ c
        d = E @ z
        lam = np.r_[z[n:] - d, -z[n:]]
        slack = rho * np.r_[-c, Y[n:] - c]
        norm = np.sqrt(lam**2 + slack**2 + mu**2)
        r1 = z[:n] - p.signed(Y[:n])
        F = lam + slack - norm
        da, db = 1 - lam / norm, 1 - slack / norm
        # A nonnegative slope cannot support a strict kink. Test the
        # corresponding smooth branch and recheck it after the update.
        smooth = np.where(d > -1e-10)[0]
        inner = Y[n + smooth] < 0
        first = smooth + m * (~inner)
        other = smooth + m * inner
        F[first] = lam[first]
        da[first] = 1.0
        db[first] = 0.0
        F[other] = slack[other]
        da[other] = 0.0
        db[other] = 1.0
        return np.r_[r1, F], raw, u, da, db, d

    w = np.r_[z, c]
    floor = 2.0e-13 if refine else 2.0e-11
    mu = 1.0e-4 if resolve else 1.0e-7
    # For one fixed trajectory linearization, the projected command derivative
    # depends only on the free mask. Reuse its matrix across smoothing steps.
    # The last 2*m rows still depend on the current complementarity residual.
    previous = None
    for j in range(80):
        r, raw, u, da, db, _d = residual(w)
        if np.max(abs(r)) < max(mu * 0.2, floor):
            if mu <= 5 * floor:
                return u, w[size:], w[:size], j
            mu *= 0.05
            continue
        if resolve:
            free = 0.5 * (
                (raw + 1) / np.hypot(raw + 1, 100 * mu)
                - (raw - 1) / np.hypot(raw - 1, 100 * mu)
            )
        else:
            free = abs(raw) < 1
        if previous is None or not np.array_equal(previous, free):
            previous = free
            M = (L.multiply(free[None, :]) @ K).toarray() / (1 + proximal)
            dy = np.c_[-M, B]
            J = np.eye(len(w))
            J[:n] -= (p.Q @ dy[:n].reshape(-1, 6, len(w))).reshape(n, len(w))
            dlam = np.eye(len(w))[n:size]
            dlam = np.vstack([dlam, -dlam])
            dlam[:m, :size] -= E
            ds = -np.tile(np.eye(len(w))[size:], (2, 1))
            ds[m:] += dy[n:]
        J[n:] = da[:, None] * dlam + (rho * db[:, None]) * ds
        try:
            dw = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError as exc:
            raise ArithmeticError("Singular switch system") from exc
        for g in range(44 if resolve else 15):
            trial = w + dw * (0.5**g)
            if np.linalg.norm(residual(trial)[0]) < np.linalg.norm(r):
                w = trial
                break
        else:
            raise ArithmeticError("Controller direction stalled")
    raise ArithmeticError("Controller direction exceeded budget")


def _search(
    t, r, m, spec, budget, proximal, refine, repeated, tangents, resolve, memory
):
    if budget <= 0:
        raise ArithmeticError("Controller active set exceeded budget")
    target = 2.0e-11 if refine else 2.0e-9
    p = Pattern(t, r, compiled=True, guards=spec, tangents=tangents)
    sw = p.switches
    ids = tuple(np.array(spec, dtype=int).reshape(-1, 5)[:, :4].T)
    a = p.warm.copy()
    prev = _errors(t, p.x0, a)
    h = sw.sign * prev[ids] - 1
    c = np.minimum(h, 0.0)
    z = None
    mem = []
    prev[ids] = 0.0
    crossed = set()
    for j in range(budget):
        if j:
            data = _errors(t, p.x0, a)
            data[ids] = 0
            delta = np.argwhere((abs(data) > 1) != (abs(prev) > 1))
            new = []
            for k in map(tuple, delta):
                e, _v, tick, axis = k
                if (
                    t.at_reset
                    and t.parent[e] == -1
                    and (tick == 0 or (tick == 1 and axis < 2))
                ):
                    continue
                if repeated and k not in crossed:
                    crossed.add(k)
                    continue
                new.append(
                    k + (int(np.sign(data[k] if abs(data[k]) > 1 else prev[k])),)
                )
            if new:
                obs = t.play(p.x0, m, a[:, :3], a[:, 3:])
                return _search(
                    t,
                    obs,
                    m,
                    tuple(sorted(spec + tuple(new))),
                    budget - j,
                    proximal,
                    refine,
                    repeated,
                    tangents,
                    resolve,
                    memory,
                )
            prev = data
        sw.pinned = sw.sign * (1 + c)
        y, L = p.project(a)
        B = _cross(p)
        if z is None:
            n = len(p.w)
            z = np.r_[p.signed(y[:n]), np.zeros_like(c)]
            E = B.T * p.weight[None, :] / p.switches.reach[:, None]
            R = np.where(h[:, None] < -1.0e-6, E, 0.0)
            z[n:] = np.linalg.solve(np.eye(len(c)) - R[:, n:], R[:, :n] @ z[:n])
            K = L.T.multiply(p.weight).tocsr().multiply((1 / p.D)[:, None]).tocsr()
            free = abs(a.ravel()) < 1.0 - 1.0e-6
            tie = np.flatnonzero(abs(h) < 1.0e-6) + n
            if len(tie):
                z[tie] += np.linalg.lstsq(
                    K[free][:, tie].toarray(), -(a.ravel() + K @ z)[free], rcond=None
                )[0]
        if spec:
            b, cn, z, _ = _direction(
                p, y, L, B, a.ravel(), c, z, proximal, refine, resolve=resolve
            )
        else:
            b, z = p.direction(y, L, a.ravel(), z, proximal=proximal)
            cn = c
        if np.min(cn, initial=0) < -2.0:
            raise ArithmeticError("out of range")
        change = max(np.max(abs(a.ravel() - b)), np.max(abs(cn - c), initial=0))
        # Short-memory Anderson acceleration for the nonlinear fixed point.
        # Evaluate the stopping residual before extrapolation.
        out = np.r_[b, cn]
        mem = (mem + [(out, out - np.r_[a.ravel(), c])])[-memory:]
        if change >= target and len(mem) > 1:
            F = np.array([v for u, v in mem]).T
            mix = np.linalg.lstsq(F[:, :-1] - F[:, [-1]], -F[:, -1], rcond=1.0e-7)[0]
            if np.linalg.norm(mix) < 6:
                out = np.r_[mix, 1 - mix.sum()] @ np.array([u for u, v in mem])
        a = out[: len(b)].reshape(-1, 6).clip(-1, 1)
        c = out[len(b) :].clip(-2, 0)
        if change < target:
            break
    else:
        raise ArithmeticError(
            f"Controller iteration budget exhausted with residual {change}"
        )
    obs = t.play(p.x0, m, a[:, :3], a[:, 3:])
    active = detect(t, obs, tol=1e-9 if resolve else 2e-8)
    trial = Pattern(t, obs, compiled=True, guards=active, tangents=tangents)
    if resolve:
        try:
            q = trial.solve(m, initialize=True, tol=1e-11)
        except ArithmeticError:
            try:
                q = trial.solve(m, initialize=True, tol=1e-11, damping=0.35, budget=200)
            except ArithmeticError:
                q = trial.solve(m, initialize=True, tol=1e-11, interior_pins=True)
    else:
        q = trial.solve(m, initialize=True, tol=1e-9 if refine else 1e-8)
    nearby = detect(t, q.rollout, tol=1e-9 if resolve else 1.0e-7)
    if nearby != active:
        raise ArithmeticError("Unresolved acceleration switch")
    return q, active


def solve_active(
    tree,
    observed,
    mass,
    *,
    guards=(),
    budget=130,
    proximal=0.0,
    refine=False,
    repeated=False,
    tangents=None,
    resolve=False,
    memory=6,
):
    """Warm start at a previously solved law using its active acceleration guards.

    Use refine for tighter termination during finite difference checks.
    A proximal term affects search directions only. Set repeated to introduce
    an auxiliary coordinate only when its clip changes side twice. Either
    search rechecks the same original clipped map and stationary conditions.
    Set resolve to distinguish nearby switches using a vanishing smooth
    box in the search direction and a final exact projected solve.
    Returns a stationary candidate and the newly detected guards, or raises.
    Does not certify a saddle, convergence of signaling, or flight without impacts.
    """
    if not isinstance(memory, int) or memory < 1:
        raise ValueError("Invalid Anderson memory")
    if not 0 <= proximal < np.inf:
        raise ValueError("Invalid proximal term")
    return _search(
        tree,
        observed,
        mass,
        tuple(guards),
        budget,
        proximal,
        refine or resolve,
        repeated,
        tangents,
        resolve,
        memory,
    )
