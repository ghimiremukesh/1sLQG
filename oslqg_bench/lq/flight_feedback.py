"""Full-remaining-horizon P1 controller for deterministic contact-free flight."""

import numpy as np

from .flight_active import solve_active
from .flight_compiled import batch
from .flight_curvature import check_trajectory
from .flight_history import PUBLIC, lifted


def _check_root_switches(state, commands):
    """Fixed-incoming-state feasibility does not imply two-sided differentiability."""
    if not np.any(abs(commands) >= 1.0 - 1e-9):
        return
    x = np.tile(state.reshape(2, 12), (len(commands), 1))
    _, err = batch(len(x), monitor=True)(x.T, commands.reshape(-1, 3).T)
    if np.any(
        (np.abs(np.abs(np.asarray(err).T.reshape(-1, 10, 3)) - 1) < 1.0e-9)
        & (abs(commands.reshape(-1, 1, 3)) >= 1.0 - 1e-9)
    ):
        raise ArithmeticError("Conditional command and acceleration limits coincide")


def _transport(sub, m, start, end, u, v, pins, tangents):
    """Warm-start an otherwise unresolved solve by continuing the input state.

    Retain the original horizon, law, command bounds and controller. State
    interpolation is internal to the numerical search. The caller must
    solve again and verify curvature and multipliers at the exact endpoint.
    """
    for step in (0.25, 0.5, 0.75, 0.9375):
        trial = sub.play(start + (end - start) * step, m, u, v)
        try:
            q, new = solve_active(
                sub,
                trial,
                m,
                guards=pins,
                proximal=1.0,
                repeated=True,
                resolve=True,
                budget=240,
                tangents=tangents,
            )
        except ArithmeticError:
            # The prefix may cross a switch. Restart without stale pins.
            try:
                q, new = solve_active(
                    sub,
                    trial,
                    m,
                    guards=(),
                    proximal=2.0,
                    repeated=True,
                    resolve=True,
                    budget=240,
                    tangents=tangents,
                )
            except ArithmeticError:
                continue
        u, v, pins = q.rollout.u, q.rollout.v, new
    return sub.play(end, m, u, v), pins


class FlightFeedback:
    """Condition a frozen ordered law on public labels and completed commands.

    Returns unencoded P1 commands for all current children. The simultaneous
    evaluator performs the bounded encoding and supplies one v per parent.
    Contact dynamics are outside this local solver.
    """

    def __init__(self, tree, mass, candidate, guards, *, tangents=None, min_batch=0):
        if tree.simultaneous or not tree.at_reset:
            raise ValueError("Expect an ordered tree from the public reset")
        r = candidate.rollout
        if not isinstance(min_batch, int) or min_batch < 0:
            raise ValueError("Invalid minimum batch")
        self.min_batch = min_batch
        self.tangents = tangents
        self.tree = tree
        self.mass = np.array(mass, float, copy=True)
        if not np.array_equal(self.mass, r.reach[tree.trace[:, -1]]):
            raise ValueError("Mismatched conditional law")
        self.guards = tuple(guards)
        check_trajectory(tree, candidate, guards=self.guards)
        self.x0 = lifted(r.states[-1, PUBLIC])
        if not np.array_equal(self.x0, r.states[-1]):
            raise ValueError("Expected the public flight reset")
        self.nominal = r.states.copy()
        self.u = r.u.copy()
        self.v = r.v.copy()

    def __call__(self, public, history, past):
        return self._solve(public, history, past, derivative=False)[0]

    def linearize(self, public, history, past):
        """Derivative at the conditional root for fixed reset and joint masses."""
        return self._solve(public, history, past, derivative=True)

    def _solve(self, public, history, past, *, derivative):
        sub, leaves, edges = self.tree.continuation(history)
        public = np.asarray(public, float)
        if (
            len(past) != len(history)
            or public.shape != (12,)
            or not np.isfinite(public).all()
        ):
            raise ValueError("Expected a current observation and completed pairs only")
        state = self.x0.copy()
        if len(past):
            pairs = np.asarray(past, float)
            if (
                pairs.shape != (len(history), 2, 3)
                or not np.isfinite(pairs).all()
                or np.max(np.abs(pairs)) > 1.0
            ):
                raise ValueError("Expected bounded command pairs")
            f = batch(2, monitor=True)
            for pair in pairs:
                state = np.asarray(f(state.reshape(2, 12).T, pair.T)[0]).T.ravel()
        if (
            not np.isfinite(state).all()
            or np.max(abs(state[PUBLIC] - public)) > 1.0e-10
        ):
            raise ArithmeticError("Unverified free-flight state reconstruction")
        if not len(history):
            u = self.u[sub.levels[0]].copy()
            return u, np.zeros((*u.shape, 24))
        state[PUBLIC] = public
        m = self.mass[leaves]
        m = m / m.sum()
        obs = sub.play(state, m, self.u[edges], self.v[edges])
        index = {e: j for j, e in enumerate(edges)}
        spec = tuple((index[e], *key) for e, *key in self.guards if e in index)
        # On a failed solve, damp the search and allow transient crossings
        # before introducing new equalities. The final equations are unchanged.
        searches = (
            (0.0, False),
            (1.0, False),
            (2.0, False),
            (4.0, False),
            (0.0, True),
            (1.0, True),
            (2.0, True),
            (4.0, True),
        )
        # Retain the original serial selection on all previously solved
        # histories. A perturbed opponent trajectory may also release
        # obsolete pins. Retry from the same physical state and masses.
        attempts = [(a, b, spec, 180, 6, a >= 2.0) for a, b in searches]
        if spec:
            attempts.extend(
                [(0.0, True, (), 180, 6, True), (2.0, True, (), 300, 6, True)]
            )
        attempts.extend(
            [
                (1.5, True, (), 550, 6, True),
                (4.0, True, (), 850, 6, True),
                (2.0, False, (), 550, 6, False),
                (2.0, True, (), 900, 3, True),
            ]
        )
        # A previous active set may be incompatible with a changed state.
        # Try a neutral initial command only after the original searches.
        attempts.append((4.0, True, (), 750, 6, True))
        cold = len(attempts) - 1
        attempts.append((2.0, True, (), 650, 6, True))
        fixed = None
        for index_attempt, (
            proximal,
            resolve,
            pins,
            budget,
            memory,
            repeated,
        ) in enumerate(attempts):
            if index_attempt >= cold and fixed is not None:
                break
            if index_attempt == cold:
                obs = sub.play(state, m, np.zeros(sub.ushape), np.zeros(sub.vshape))
            elif index_attempt > cold:
                # Only the initialization is transported. No intermediate
                # command or sensitivity may be returned for the real state.
                start = self.nominal[self.tree.index[tuple(history)]]
                tangents = (
                    self.tangents if 2 * len(sub.edges) >= self.min_batch else None
                )
                obs, pins = _transport(
                    sub, m, start, state, self.u[edges], self.v[edges], spec, tangents
                )

            try:
                q, active = solve_active(
                    sub,
                    obs,
                    m,
                    guards=pins,
                    proximal=proximal,
                    repeated=repeated,
                    memory=memory,
                    budget=budget,
                    tangents=self.tangents
                    if 2 * len(sub.edges) >= self.min_batch
                    else None,
                    resolve=resolve,
                )
                try:
                    certificate = check_trajectory(
                        sub, q, guards=active, separation=1.0e-9 if resolve else None
                    )
                except ArithmeticError:
                    if resolve and fixed is None:
                        check_trajectory(
                            sub, q, guards=active, separation=1.0e-9, fixed_root=True
                        )
                        fixed = q.rollout.u[sub.levels[0]].copy()
                    raise
                fixed = None
                break
            except ArithmeticError:
                if index_attempt == len(attempts) - 1 and fixed is None:
                    raise
        if fixed is not None:
            if derivative:
                raise ArithmeticError("Only a fixed-state flight action is verified")
            return fixed, None
        roots = sub.levels[0]
        u = q.rollout.u[roots]
        if derivative:
            _check_root_switches(state, np.c_[u, q.rollout.v[roots]])
        return u.copy(), certificate.tangent_gain[roots, :3].copy()
