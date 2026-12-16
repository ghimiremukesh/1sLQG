"""Portable fixed-support CAMS-MPC dual training for the four LQ games."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as j
import numpy as np
import optax
from flax import linen as nn
from flax.traverse_util import flatten_dict

from experiments.cams_train import Environment, init, player_jax


class SplitHead(nn.Module):
    width: int
    dim: int
    scale: float | None
    final: bool
    atoms: int

    @nn.compact
    def __call__(self, features):
        h = features
        h = nn.relu(nn.Dense(self.width)(h))
        raw_features = nn.Dense(self.width)(h)
        h = nn.tanh(raw_features) if self.scale is None else nn.relu(raw_features)
        commands = nn.Dense(self.atoms * self.dim)(h)
        if self.scale is not None:
            commands = self.scale * j.tanh(commands)
        raw = nn.Dense(2 * self.atoms)(h)
        logits = j.ones((len(h), self.atoms)) if self.final else nn.Dense(self.atoms)(h)
        return logits, commands, raw


class DualActor(nn.Module):
    d: int
    K: int
    box_acc: float | None
    hidden: int
    atoms: int = 3

    @nn.compact
    def __call__(self, obs, k):
        n = len(obs["x"])
        normal = nn.initializers.normal(0.01)
        root = [
            self.param("root_" + key, normal, (self.atoms, width))
            for key, width in [("logits", 1), ("mu", self.d), ("p_hats", 2)]
        ]
        if k == 0:
            logits, commands, raw = [j.tile(v.reshape(1, -1), (n, 1)) for v in root]
            if self.box_acc is not None:
                commands = self.box_acc * j.tanh(commands)
        else:
            head = SplitHead(
                self.hidden,
                self.d,
                self.box_acc,
                k == self.K - 1,
                self.atoms,
                name=f"step{k}",
            )
            logits, commands, raw = head(j.concatenate([obs["x"], obs["p"]], axis=1))
        return dict(
            A_logits=logits.reshape(n, self.atoms, 1),
            μ=commands.reshape(n, self.atoms, self.d),
            p_hats=raw.reshape(n, self.atoms, 2),
        )


def optimizer(rate):
    return optax.chain(optax.clip_by_global_norm(10**0.5), optax.sgd(rate, 0.6))


def loss(g, a, b, samples, *, delayed=False):
    # Same pre-draw BR, logsumexp terminal and martingale as make_loss_core_dual.
    # Keep one row per prefix instead of repeating every ancestor at every leaf.
    def fn(p, q, z0, key):
        n = samples or 1
        x = j.tile(g.x, (n, 1))
        z = j.tile(z0, (n, 1))
        mass = j.ones(n)
        logp = j.zeros(n)
        keys = jax.random.split(key, g.K)
        previous = 0.0
        for k in range(g.K):
            obs = {"x": x, "p": z, "t": j.full(len(x), k * g.dt)}
            u = a.apply({"params": p}, obs, k)
            out = b.apply({"params": q}, obs, k)
            logits = out["A_logits"][:, :, 0]
            rho = jax.nn.softmax(logits, axis=1)
            raw = out["p_hats"]
            child = raw + (z - (rho[:, :, None] * raw).sum(1))[:, None, :]
            table = out["μ"]
            if samples:
                idx = jax.random.categorical(keys[k], logits)
                r = j.arange(n)
                logp += jax.nn.log_softmax(logits, axis=1)[r, idx]
                v = table[r, idx]
                if delayed:
                    u, previous = u - previous, v
                z = child[r, idx]
            else:
                mass = (mass[:, None] * rho).reshape(-1)
                v = table.reshape(-1, table.shape[-1])
                z = child.reshape(-1, 2)
                u = j.repeat(u, b.atoms, axis=0)
                x = j.repeat(x, b.atoms, axis=0)
            x = x @ g.A.T + u @ g.B1.T + v @ g.B2.T
            z = z - g._running_loss(u, v, None)[:, None]
        cost = jax.nn.logsumexp(z - g.terminal(x), axis=1)
        if not samples:
            return mass @ cost
        adv = jax.lax.stop_gradient((cost - cost.mean()) * n / (n - 1))
        return (cost + adv * (logp - jax.lax.stop_gradient(logp))).mean()

    return fn


def run(args):
    name = args.game.stem
    mode = "sample" if args.sample else "full"
    count = 256 if args.sample else 0
    g = Environment(args.game)
    g.dt = g.tau
    if g.K > 10 and not count:
        raise ValueError("Use sampling on long grids")
    scale = args.scale
    spec = dict(d=g.B1.shape[1], feat_dim=len(g.x) + 1, K=g.K, box_acc=scale, hidden=32)
    if scale is None:
        from .cams_linear import LinearCommands

        a = LinearCommands(spec["d"], g.K, 32, False)
    else:
        a = player_jax.BR(**spec)
    b = DualActor(spec["d"], g.K, scale, 32, args.atoms)

    def weights(seed):
        _, k1, k2 = jax.random.split(jax.random.PRNGKey(seed + 17000), 3)
        return init(a, g, k1), init(b, g, k2)

    opt1, opt2 = optimizer(0.003), optimizer(0.01)
    delayed = getattr(args, "delayed", False)
    if delayed and (not count or name != "manipulation" or scale != 3):
        raise ValueError("Delayed feedback requires sampled TwoArmLift with scale 3")
    objective = loss(g, a, b, count, delayed=delayed)
    vg = jax.value_and_grad(objective, argnums=(0, 1))

    @jax.jit
    def update(state, z, key):
        p, q, o1, o2 = state
        value, (dp, dq) = vg(p, q, z, key)
        du, o1 = opt1.update(jax.tree.map(j.negative, dp), o1, p)
        dv, o2 = opt2.update(dq, o2, q)
        return (optax.apply_updates(p, du), optax.apply_updates(q, dv), o1, o2), value

    for seed in args.seeds:
        out = args.output / f"{name}-{mode}-{seed}"
        if (out / "dual.json").exists() and not args.check:
            saved = json.loads((out / "dual.json").read_text())
            if (
                saved.get("atoms", 3) != args.atoms
                or saved["scale"] != scale
                or saved.get("delayed", False) != delayed
            ):
                raise ValueError(
                    "Use a separate output directory for each support size and command head"
                )
            continue
        z = j.array(json.loads((out / "start.json").read_text())[-1])
        p, q = weights(seed)
        state = p, q, opt1.init(p), opt2.init(q)
        key = jax.random.PRNGKey(seed + 37000)
        start = perf_counter()
        test, initial = jax.block_until_ready(update(state, z, key))
        print(name, mode, seed, "warm", float(initial), flush=True)
        if args.check:
            with np.load(out / "dual-0.npz") as saved:
                for key0, array in flatten_dict({"dual": q}, sep="/").items():
                    np.testing.assert_array_equal(array, saved[key0])
            print("initial weights match")
            return
        t = 0.0
        i = 0
        rows = []
        setup = perf_counter() - start
        for target in [0, 0.1, 0.5, 1, 2, 5, 10, 15, 20]:
            while t < target:
                t0 = perf_counter()
                state, val = jax.block_until_ready(
                    update(state, z, jax.random.fold_in(key, i))
                )
                t += perf_counter() - t0
                i += 1
            val = float(initial if i == 0 else val)
            if not np.isfinite(val):
                raise ArithmeticError("Diverged")
            rows.append(dict(target=target, time=t, step=i, pre_loss=val))
            arrays = flatten_dict({"dual": state[1]}, sep="/")
            np.savez(out / f"dual-{target}.npz", **arrays, phat=z)
        doc = dict(
            game=name,
            seed=seed,
            atoms=args.atoms,
            samples=count,
            setup=setup,
            scale=scale,
            rows=rows,
        )
        if delayed:
            doc["delayed"] = True
        (out / "dual.json").write_text(json.dumps(doc, indent=2))
        print(name, mode, seed, i, t, val, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("game", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--atoms", type=int, choices=(2, 3), default=2)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument(
        "--unrestricted", dest="scale", action="store_const", const=None
    )
    controls.add_argument("--scale", type=float, help="Match the primal command limit.")
    parser.add_argument(
        "--delayed",
        action="store_true",
        help="Use delayed feedback for the P1 training opponent.",
    )
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    run(parser.parse_args())
