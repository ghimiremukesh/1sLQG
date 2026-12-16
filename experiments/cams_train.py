"""Run the ICLR CAMS-MPC release with an LQ environment. Requires external MPC directory."""

import argparse
import hashlib
import json
import os
import resource
import sys
import tempfile
from pathlib import Path
from time import perf_counter as clock

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as j
import numpy as np
import optax
from flax.traverse_util import flatten_dict

source = Path(os.environ["CAMS_MPC"]).resolve()
for name, digest in zip(
    ("game", "player", "solver"),
    (
        "e5aa851713730beb8bc57b9924e439b211346a418599b84a8585eec468366e2d",
        "9baed00b672b26c987af8091597ac49b1a30d8fe5cf300318b4edbc780287570",
        "37dcf45cf9585efea5c3d22cb89ba6b5f81a0e38758460fee04e2f63eba2ad68",
    ),
):
    if hashlib.sha256((source / f"{name}_jax.py").read_bytes()).hexdigest() != digest:
        raise ValueError("Expected ICLR release a17e291")
sys.path.insert(0, str(source))
import game_jax
import player_jax
import solver_jax

for module in (game_jax, player_jax, solver_jax):
    module.F32 = j.float64
solver_jax.PRUNE = False


class Environment:
    I = 2
    _bayes_update = staticmethod(game_jax.FootballGame._bayes_update)

    def __init__(self, path):
        with np.load(path) as d:
            self.K = int(d["K"])
            for k in ("A", "B1", "B2", "R", "S", "Q", "q", "c", "x", "p", "tau"):
                setattr(self, k, j.asarray(d[k]))
        self.P0 = self.p[None]

    def reset(self, batch_size):
        n = batch_size
        return game_jax.FootballState(
            j.tile(self.x, (n, 1)),
            j.zeros(n),
            j.tile(self.p, (n, 1)),
            j.zeros(n, dtype=j.int32),
            j.zeros(n),
        ), None

    def step(self, s, u, v):
        x = s.x @ self.A.T + u @ self.B1.T + v @ self.B2.T
        return game_jax.FootballState(x, s.t + self.tau, s.p, s.i_star, s.w_last), None

    def _running_loss(self, u, v, _):
        return (
            0.5
            * self.tau
            * ((u * (u @ self.R[0])).sum(-1) - (v * (v @ self.S[0])).sum(-1))
        )

    def _terminal_loss(self, s):
        i = s.i_star
        return self.terminal(s.x)[j.arange(len(i)), i]

    def terminal(self, x):
        return 0.5 * j.einsum("bi,tij,bj->bt", x, self.Q, x) + x @ self.q.T + self.c


def init(model, g, key):
    s, _ = g.reset(1)
    obs = {"x": s.x, "p": s.p, "t": s.t}
    params = dict(model.init(jax.random.split(key)[0], obs, 0)["params"])
    for k in range(1, g.K):
        params[f"step{k}"] = model.init(jax.random.fold_in(key, k), obs, k)["params"][
            f"step{k}"
        ]
    return jax.tree.map(lambda x: x.astype(j.float64), params)


def sampled_loss(g, a, b, n, *, delayed=False):
    # Draw public branches under their marginal. Differentiate their probabilities
    # as well as the conditional costs. No shortening or tail value approximation.
    def loss(pa, pb, key):
        s, _ = g.reset(n)
        cost, logp = j.zeros(n), j.zeros(n)
        previous = 0.0
        for k in range(g.K):
            obs = {"x": s.x, "p": s.p, "t": s.t}
            out = a.apply({"params": pa}, obs, k)
            v = b.apply({"params": pb}, obs, k)
            law = jax.nn.softmax(out["A_logits"], -1)
            q = j.einsum("bi,bij->bj", s.p, law)
            idx = (
                jax.random.uniform(jax.random.fold_in(key, k), (n,)) >= q[:, 0]
            ).astype(j.int32)
            u = out["μ"][j.arange(n), idx]
            if delayed:
                u, previous = u - previous, v
            logp = logp + j.log(q[j.arange(n), idx])
            cost = cost + g._running_loss(u, v, None)
            s, _ = g.step(s, u, v)
            s = game_jax.FootballState(
                s.x, s.t, g._bayes_update(s.p, law, idx), s.i_star, s.w_last
            )
        cost = cost + (s.p * g.terminal(s.x)).sum(-1)
        # Leave-one-out baseline for the score term.
        advantage = (cost - cost.mean()) * n / (n - 1)
        return (
            cost
            + jax.lax.stop_gradient(advantage) * (logp - jax.lax.stop_gradient(logp))
        ).mean(), ()

    return jax.value_and_grad(loss, (0, 1), has_aux=True)


def run(args):
    start = clock()
    g = Environment(args.game)
    delayed = getattr(args, "delayed", False)
    if delayed and (
        not args.samples or args.game.stem != "manipulation" or args.scale != 3
    ):
        raise ValueError("Delayed feedback requires sampled TwoArmLift with scale 3")
    if not args.samples and g.K > 16:
        raise ValueError(
            "Released path construction exceeds memory. Use the labeled sampled variant."
        )
    spec = {
        "d": g.B1.shape[1],
        "feat_dim": len(g.x) + 1,
        "K": g.K,
        "box_acc": args.scale,
        "hidden": args.width,
    }
    if args.scale is None:
        from .cams_linear import LinearCommands

        a = LinearCommands(spec["d"], g.K, args.width, True)
        b = LinearCommands(spec["d"], g.K, args.width, False)
    else:
        a, b = player_jax.CAMSInformed(I=2, **spec), player_jax.BR(**spec)

    def initial(seed):
        r, t = jax.random.split(jax.random.PRNGKey(seed))
        return init(a, g, r), init(b, g, t)

    pa, pb = initial(args.seed)
    with tempfile.TemporaryDirectory() as tmp:
        # For sampled training instantiate the released optimizer without allocating
        # the exponential path matrix. No call to its truncated loss is made.
        horizon = g.K
        if args.samples:
            g.K = 1
        spec_lr = {"lr_p1": args.lr1, "lr_p2": args.lr2}
        solver = solver_jax.DSGDASolver(g, a, pa, b, pb, spec_lr, log_root=tmp)
        g.K = horizon
        vg = (
            sampled_loss(g, a, b, args.samples, delayed=delayed)
            if args.samples
            else solver._vg
        )

        @jax.jit
        def update(state, key):
            p, q, z, w = state
            (value, _), (gp, gq) = vg(p, q, key) if args.samples else vg(p, q)
            dp, z = solver.opt_p1.update(gp, z, p)
            dq, w = solver.opt_p2.update(jax.tree.map(j.negative, gq), w, q)
            return (optax.apply_updates(p, dp), optax.apply_updates(q, dq), z, w), value

        state = pa, pb, solver.opt_state_p1, solver.opt_state_p2
        key = jax.random.PRNGKey(10000 + args.seed)
        test, f0 = jax.block_until_ready(update(state, key))
        if args.check and not args.samples:
            rec = solver.step()
            np.testing.assert_allclose(f0, rec["L"], atol=1e-10)
            for l, r in zip(
                jax.tree.leaves(test[:2]),
                jax.tree.leaves((solver.p1_params, solver.p2_params)),
                strict=True,
            ):
                np.testing.assert_allclose(l, r, rtol=1e-10, atol=1e-11)
        setup = clock() - start
        print("ready", args.game.stem, setup, float(f0), flush=True)
        folder = args.output
        folder.mkdir(parents=True, exist_ok=False)
        elapsed = 0.0
        rows = []
        t = 0

        def snapshot():
            params = flatten_dict({"a": state[0], "b": state[1]}, sep="/")
            if delayed:
                params["a/delayed"] = np.array(True)
            np.savez(folder / f"{t}.npz", **params)
            rows.append({"step": t, "time": elapsed})

        snapshot()
        for target in [args.steps] if args.steps else args.times:
            while (t if args.steps else elapsed) < target:
                ti = clock()
                key, r = jax.random.split(key)
                state, val = jax.block_until_ready(update(state, r))
                elapsed += clock() - ti
                t += 1
                if not np.isfinite(float(val)):
                    raise ArithmeticError(t)
            if t != rows[-1]["step"]:
                snapshot()
        stats = {
            "setup": setup,
            "rows": rows,
            "seed": args.seed,
            "scale": args.scale,
            "width": args.width,
            "samples": args.samples,
            **spec_lr,
            "peak": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
            "game": args.game.stem,
            "initial": float(f0),
            "parameters": sum(x.size for x in jax.tree.leaves(state[:2])),
        }
        (folder / "train.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(t, elapsed, stats["peak"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("game", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--width", type=int, default=32)
    controls = p.add_mutually_exclusive_group()
    controls.add_argument(
        "--scale",
        type=float,
        help="Use the original tanh head with this command limit.",
    )
    controls.add_argument(
        "--unrestricted", dest="scale", action="store_const", const=None
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--samples", type=int, default=0)
    p.add_argument(
        "--times", nargs="+", type=float, default=[0.1, 0.5, 1, 2, 5, 10, 20, 40]
    )
    p.add_argument("--lr1", type=float, default=0.003)
    p.add_argument("--lr2", type=float, default=0.01)
    p.add_argument(
        "--steps", type=int, help="Stop by update count instead of elapsed time."
    )
    p.add_argument(
        "--delayed",
        action="store_true",
        help="Subtract the previous public P2 command from each P1 atom.",
    )
    p.add_argument("--check", action="store_true")
    run(p.parse_args())
