"""Local feedback checks on regular, box-constrained flight trajectories."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .flight_compiled import batch
from .flight_history import PUBLIC
from .flight_switch import _equations, detect
from .flight_transition import tracker


@dataclass
class Curvature:
    margin: float
    residual: float
    gain: np.ndarray
    slope: np.ndarray
    hessian: np.ndarray


@lru_cache(maxsize=16)
def _weighted_hessian(keys, initial):
    import casadi as ca

    arg = ca.MX.sym("arg", 15 + len(keys))
    coeff = ca.MX.sym("coeff", 12 + len(keys))
    y, h = tracker(keys, initial=initial)(arg[:12], arg[12:15], arg[15:])
    out = ca.vertcat(y, h)
    return ca.Function(
        "weighted", [arg, coeff], [ca.hessian(ca.dot(coeff, out), arg)[0][:15, :15]]
    )


def _pinned(
    keys,
    initial,
    state,
    command,
    signs,
    p,
    effort_gradient,
    player_sign,
    tol,
    supplied,
    *,
    fixed_root=False,
):
    """Use physical multipliers or recover them on a regular edge."""
    arg = np.r_[state, command, signs]
    out, D = _equations(keys, initial)(arg)
    out = np.asarray(out).ravel()
    D = np.asarray(D)
    if np.max(abs(out[12:] * signs - 1)) > 1.0e-9:
        raise ArithmeticError("Near a switch without an accurate equality")
    C = D[12:, :15] * signs[:, None]
    free = np.flatnonzero(abs(command) < 1)
    A = C[:, 12 + free]
    if supplied is None:
        if len(A) > len(free) or np.linalg.svd(A, compute_uv=False).min() <= tol:
            raise ArithmeticError("Dependent controller constraints")
        grad = p @ D[:12, 12:15] + effort_gradient
        lam = np.linalg.lstsq(A.T, -grad[free], rcond=None)[0]
    else:
        lam = player_sign * supplied
    coeff = np.r_[p, lam * signs]
    theta = player_sign * lam
    slope = player_sign * signs * (coeff @ D[:, 15:])
    # At a fixed incoming state with zero velocity, a saturated tick-zero
    # command can only move into the unsaturated region. Its constraint
    # duplicates the box endpoint. Use the inward derivative for that
    # coordinate, keep the box multiplier test, and expose no sensitivity
    # to changes in the incoming velocity.
    keep = np.ones(len(keys), dtype=bool)
    if fixed_root:
        for i, (tick, axis) in enumerate(keys):
            if (
                tick == 0
                and command[axis] == signs[i]
                and abs(state[3 + axis]) <= 8 * np.finfo(float).eps
            ):
                keep[i] = False
        if not keep.all():
            lam = lam.copy()
            lam[~keep] = player_sign * slope[~keep]
            coeff = np.r_[p, lam * signs]
    if not np.isfinite(np.r_[theta, slope]).all() or np.any(
        np.minimum(-theta, theta - slope)[keep] <= tol
    ):
        raise ArithmeticError("Invalid or ambiguous one-sided derivatives")
    H = np.asarray(_weighted_hessian(keys, initial)(arg, coeff))
    return D[:12, :15].T, H, C, lam


def _tangent(H, C, free, tol):
    """Compute d(command, multiplier)/dx in conditional payoff units."""
    F = 24 + free
    A = C[:, F]
    margin = np.inf
    for block, sign in ((free < 3, 1), (free >= 3, -1)):
        if not block.any():
            continue
        B = A[:, block]
        basis = np.linalg.svd(B, full_matrices=True)[2][
            np.linalg.matrix_rank(B, tol=tol) :
        ].T
        if basis.shape[1]:
            H0 = H[np.ix_(F[block], F[block])]
            margin = min(margin, np.linalg.eigvalsh(sign * basis.T @ H0 @ basis).min())
    if margin <= tol:
        raise ArithmeticError("No strict feedback saddle on the tangent space")
    KKT = np.block([[H[np.ix_(F, F)], A.T], [A, np.zeros((len(A), len(A)))]])
    result = np.linalg.solve(KKT, -np.vstack((H[F, :24], C[:, :24])))
    return result[: len(F)], C[:, :24].T @ result[len(F) :], margin


@dataclass
class FixedRootCheck:
    margin: float
    residual: float


@dataclass
class TrajectoryCurvature:
    """Sensitivities apply only on the active trajectory tangent."""

    margin: float
    residual: float
    tangent_gain: np.ndarray
    slope: np.ndarray
    hessian: np.ndarray
    state_constraints: dict


def _split(C, free, blocks, tol):
    """Separate equalities in current commands from equalities in the incoming state."""
    independent = []
    propagated = []
    owners = np.array([np.any(C[:, ids] != 0, axis=1) for ids in blocks])
    if np.any(owners.sum(0) != 1):
        raise ArithmeticError(
            "Expected independent vehicle dynamics and nonzero constraints"
        )
    for mask in owners:
        sub = C[mask]
        if not len(sub):
            continue
        U, sv, _ = np.linalg.svd(sub[:, 24 + free], full_matrices=True)
        rank = int(np.sum(sv > tol))
        rows = U.T @ sub
        if rank < len(sub):
            D = rows[rank:, :24]
            if np.linalg.matrix_rank(D, tol=tol) != len(D):
                raise ArithmeticError("Dependent trajectory constraints")
            propagated.append(D)
        if rank:
            independent.append(rows[:rank])
    return np.vstack(independent) if independent else np.empty((0, 30)), propagated


def check_trajectory(
    tree, candidate, *, guards, tol=1.0e-7, separation=None, fixed_root=False
):
    """Check the fixed-root ordered trajectory using full-tree switch multipliers.

    The sensitivity does not specify feedback outside the feasible tangent.
    Supply guards in the order used for the candidate's switch multipliers.
    """
    guards = tuple(guards)
    mu = np.asarray(candidate.switch_mu)
    if mu.shape != (len(guards),) or not np.isfinite(mu).all():
        raise ValueError("Invalid switch multipliers")
    return _backward(
        tree,
        candidate.rollout,
        guards,
        tol,
        dict(zip(guards, mu, strict=True)),
        separation,
        fixed_root=fixed_root,
    )


def check_feedback(tree, r, *, guards=(), tol=1.0e-7):
    """Eliminate free commands on each edge, then average over siblings.

    Evaluate only on a smooth solution branch. Contacts and ambiguous
    saturation events must be checked separately in the physical plant.
    """
    return _backward(tree, r, tuple(guards), tol, None)


def _redundant_bounds(parents, command, multipliers, guards, tol):
    """Identify box rows implied by two strict tick-zero switches and a sibling box.

    Each guard here has local edge index j. If a_i - v = s_i, a_j - v = s_j
    and a_j = s_j, then a_i = s_i on the entire pinned manifold. Only drop a
    row with negligible multiplier. Its gradient is rechecked as free.
    """
    active = abs(command) == 1.0
    near = (abs(command) < 1.0) & (1.0 - abs(command) <= min(1e-11, 1e-4 * tol))
    fixed = {}
    for j, vehicle, tick, axis, side in guards:
        b = 3 * vehicle + axis
        if tick == 0 and (
            command[j, b] == side or (near[j, b] and command[j, b] * side > 0)
        ):
            fixed.setdefault((parents[j], b), set()).add(j)
    result = []
    for j, b in zip(*np.where((active & (multipliers <= tol)) | near), strict=True):
        siblings = fixed.get((parents[j], b), set())
        if (
            abs(multipliers[j, b]) > 0.01 * tol
            or j not in siblings
            or not any(
                active[k, b] and multipliers[k, b] > tol for k in siblings if k != j
            )
        ):
            raise ArithmeticError("Invalid or ambiguous command multiplier")
        result.append((j, b))
    return result


def _backward(tree, r, guards, tol, mu, separation=None, *, fixed_root=False):
    if fixed_root and tree.at_reset:
        raise ValueError("Fixed-state endpoint recovery is only for conditional play")
    # A refined solve can distinguish nearby events. The curvature,
    # multiplier and stationarity tolerances remain unchanged.
    separation = tol if separation is None else separation
    if not 0 < separation <= tol:
        raise ValueError("Invalid switch separation")
    pending = {}
    if tree.simultaneous or r.u.shape != tree.ushape or r.v.shape != tree.vshape:
        raise ValueError("Expected ordered controls")
    if not 0 < tol < 1 or not np.isfinite(r.states).all():
        raise ValueError("Invalid tolerance or trajectory")
    guards = tuple(guards)
    command = np.c_[r.u, r.v]
    active = abs(command) == 1.0
    # A command inside its box by the refined solve tolerance still needs the same
    # strict sibling and switch checks. Never change the physical commands.
    near = (abs(command) < 1.0) & (1.0 - abs(command) <= min(1e-11, 1e-4 * tol))
    if mu is None:
        near[:] = False
    groups = {}
    for e, v, k, d, sign in guards:
        groups.setdefault((e, v), []).append((k, d, sign))
    if np.any((abs(command) > 1 - separation) & ~active & ~near) or sorted(
        detect(tree, r, tol=separation)
    ) != sorted(guards):
        raise ArithmeticError("Ambiguous bound or controller switch")
    if tree.at_reset and active[tree.levels[0]].any():
        raise ArithmeticError("A root bound needs the one-sided controller derivative")
    signs = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    task = tree.task
    N = len(command)
    gain = np.zeros((N, 6, 24))
    P = np.zeros((N + 1, 24, 24))
    q = np.zeros((N + 1, 24))
    reach = np.r_[r.reach.sum(1), 1.0]
    prob = r.reach / reach[:-1, None]
    terminal = r.end
    Q = np.einsum("ni,ijk->njk", prob[terminal], task.Q)
    P[np.ix_(terminal, PUBLIC, PUBLIC)] = Q
    q[np.ix_(terminal, PUBLIC)] = (
        np.einsum("nij,nj->ni", Q, r.states[terminal][:, PUBLIC])
        + prob[terminal] @ task.q
    )
    blocks = [np.r_[np.arange(12), 24:27], np.r_[12:24, 27:30]]
    margin = np.inf
    residual = 0.0
    for idx in reversed(tree.levels):
        n = len(idx)
        parents = tree.parent[idx]
        x = r.states[parents].reshape(-1, 12).T
        a = command[idx].reshape(-1, 3).T
        z, J = batch(2 * n)(x, a)
        if np.max(abs(np.asarray(z).T.reshape(n, 24) - r.states[idx])) > 1.0e-10:
            raise ArithmeticError("Inconsistent transition")
        J = np.asarray(J).T.reshape(n, 2, 15, 12)
        Hf = np.asarray(
            batch(2 * n, second=True)(x, a, q[idx].reshape(-1, 12).T)
        ).T.reshape(n, 2, 15, 15)
        constraints = {}
        extra = np.zeros((n, 30))
        correction = np.zeros((n, 24, 24))
        for j, e in enumerate(idx):
            for v, ids in enumerate(blocks):
                if (e, v) not in groups:
                    continue
                rows = groups[e, v]
                keys = tuple((k, d) for k, d, s in rows)
                side = np.array([s for k, d, s in rows])
                part = slice(12 * v, 12 * v + 12)
                cmd = command[e, 3 * v : 3 * v + 3]
                effort = (
                    task.dt
                    * (1 - 2 * v)
                    * np.einsum("i,ijk,k->j", prob[e], task.S if v else task.R, cmd)
                )
                J[j, v], Hf[j, v], C, lam = _pinned(
                    keys,
                    tree.at_reset and parents[j] < 0,
                    r.states[parents[j], part],
                    cmd,
                    side,
                    q[e, part],
                    effort,
                    1 - 2 * v,
                    tol,
                    None
                    if mu is None
                    else np.array([mu[e, v, k, d, s] for k, d, s in rows]),
                    fixed_root=fixed_root and parents[j] < 0,
                )
                extra[j, ids] += C.T @ lam
                if fixed_root and parents[j] < 0:
                    C = C[
                        [
                            not (
                                k == 0
                                and cmd[d] == s
                                and abs(r.states[-1, 12 * v + 3 + d])
                                <= 8 * np.finfo(float).eps
                            )
                            for k, d, s in rows
                        ]
                    ]
                    if not len(C):
                        continue
                full = np.zeros((len(C), 30))
                full[:, ids] = C
                constraints.setdefault(j, []).append(full)
        JT = np.zeros((n, 30, 24))
        H = np.zeros((n, 30, 30))
        for b, ids in enumerate(blocks):
            JT[:, ids, 12 * b : 12 * (b + 1)] = J[:, b]
            H[np.ix_(np.arange(n), ids, ids)] = Hf[:, b]
        H[:, 24:27, 24:27] += task.dt * np.einsum("ni,ijk->njk", prob[idx], task.R)
        H[:, 27:, 27:] -= task.dt * np.einsum("ni,ijk->njk", prob[idx], task.S)
        g = np.einsum("nij,nj->ni", JT, q[idx])
        g[:, 24:27] += task.dt * np.einsum("ni,ijk,nk->nj", prob[idx], task.R, r.u[idx])
        g[:, 27:] -= task.dt * np.einsum("ni,ijk,nk->nj", prob[idx], task.S, r.v[idx])
        g += extra
        H += JT @ P[idx] @ JT.swapaxes(1, 2)
        if not np.isfinite(H).all() or not np.isfinite(g).all():
            raise ArithmeticError("Nonfinite curvature")
        multipliers = -signs * command[idx] * g[:, 24:]
        if np.any(multipliers[active[idx]] <= tol) or near[idx].any():
            if mu is None:
                raise ArithmeticError("Invalid or ambiguous command multiplier")
            local = [
                (j, v, k, axis, side)
                for j, e in enumerate(idx)
                for v in (0, 1)
                for k, axis, side in groups.get((e, v), ())
            ]
            for j, b in _redundant_bounds(
                parents, command[idx], multipliers, local, tol
            ):
                active[idx[j], b] = False
        residual = max(
            residual, float(np.max(abs(g[:, 24:][~active[idx]]), initial=0.0))
        )
        # The physical child multipliers already enter the nominal derivatives.
        # Propagate only restrictions on feasible state variations here.
        for j, e in enumerate(idx):
            if e in pending:
                rows = []
                # Two pinned siblings can both require the same zero
                # velocity. Coalesce only exact duplicate restrictions.
                # Keep both contributions to the physical Lagrangian.
                for D in pending[e]:
                    for row in D:
                        if fixed_root and any(
                            np.array_equal(row, r) or np.array_equal(row, -r)
                            for r in rows
                        ):
                            continue
                        rows.append(row)
                constraints.setdefault(j, []).append(np.stack(rows) @ JT[j].T)
        ordinary = np.ones(n, dtype=bool)
        for j, rows in constraints.items():
            ordinary[j] = False
            free = np.flatnonzero(~active[idx[j]])
            C = np.vstack(rows)
            if mu is not None:
                C, state_rows = _split(C, free, blocks, tol)
                if state_rows:
                    pending.setdefault(parents[j], []).extend(state_rows)
            K, correction[j], minimum = _tangent(H[j], C, free, tol)
            gain[idx[j], free] = K
            margin = min(margin, minimum)
        for mask in np.unique(active[idx[ordinary]], axis=0):
            rows = np.flatnonzero(ordinary & np.all(active[idx] == mask, axis=1))
            free = np.flatnonzero(~mask)
            if not len(free):
                continue
            HF = H[np.ix_(rows, 24 + free, 24 + free)]
            h = int(np.count_nonzero(free < 3))
            if h:
                margin = min(margin, float(np.linalg.eigvalsh(HF[:, :h, :h]).min()))
            if h < len(free):
                margin = min(margin, float(np.linalg.eigvalsh(-HF[:, h:, h:]).min()))
            if margin <= tol:
                raise ArithmeticError("No strict feedback saddle at a flight edge")
            gain[np.ix_(idx[rows], free, np.arange(24))] = -np.linalg.solve(
                HF, H[np.ix_(rows, 24 + free, np.arange(24))]
            )
        w = reach[idx] / reach[parents]
        next_P = correction + H[:, :24, :24] + H[:, :24, 24:] @ gain[idx]
        np.add.at(P, parents, w[:, None, None] * (next_P + next_P.swapaxes(1, 2)) / 2)
        np.add.at(q, parents, w[:, None] * g[:, :24])
    if residual > tol:
        raise ArithmeticError(f"Nonstationary flight controls {residual}")
    if not all(np.isfinite(b).all() for b in (gain, q, P)):
        raise ArithmeticError("Nonfinite feedback derivatives")
    if mu is not None:
        if -1 in pending:
            raise ArithmeticError("Residual constraints at the initial state")
        if fixed_root:
            return FixedRootCheck(margin, residual)
        return TrajectoryCurvature(
            margin,
            residual,
            gain,
            q[-1],
            P[-1],
            {e: np.vstack(rows) for e, rows in pending.items()},
        )
    return Curvature(margin, residual, gain, q[-1], P[-1])
