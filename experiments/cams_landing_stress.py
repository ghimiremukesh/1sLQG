"""Stress test the opponent used during full-tree CAMS-MPC dual training.

The fixed primal P1 is never replaced in the evaluated pair. Only the
opponent used to train P2 changes. Training requires the JAX environment.
"""

import argparse
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1] / "results/simultaneous/cams-lq"
DATA = BASE / "landing-stress"


def train(games, folder, seed, two, seconds=None):
    """Recreate the recorded update counts or time a fresh training run."""
    import time

    import jax
    import jax.numpy as j
    import optax
    from flax.traverse_util import flatten_dict

    from .cams_dual_train import DualActor, Environment, init, loss, optimizer
    from .cams_linear import LinearCommands

    g = Environment(games / "landing.npz")
    g.dt = g.tau
    a, b = LinearCommands(3, 10, 32, False), DualActor(3, 10, None, 32, 2)
    opt1, opt2 = optimizer(0.003), optimizer(0.01)
    vg = jax.value_and_grad(loss(g, a, b, 0), argnums=(0, 1))

    def warm(p, idx):
        # Initialize each network toward a different site, against zero command.
        x = g.x[None]
        v = j.zeros((1, 3))
        cost = 0.0
        for k in range(g.K):
            u = a.apply({"params": p}, {"x": x, "p": j.zeros((1, 2))}, k)
            x = x @ g.A.T + u @ g.B1.T
            cost += g._running_loss(u, v, None)[0]
        return -(cost + g.terminal(x)[0, idx])

    def ascend(dp, o, p):
        return opt1.update(jax.tree.map(j.negative, dp), o, p)

    @jax.jit
    def start(p, o):
        dp = jax.vmap(jax.grad(warm))(p, j.arange(2))
        du, o = jax.vmap(ascend)(dp, o, p)
        return optax.apply_updates(p, du), o

    @jax.jit
    def update(state, z, key):
        p, q, o1, o2 = state
        if two:
            # Each opponent ascends its own original dual loss. P2 descends
            # the larger expected loss, choosing one network for the whole game.
            value, (dp, dq) = jax.vmap(vg, in_axes=(0, None, None, None))(p, q, z, key)
            du, o1 = jax.vmap(ascend)(dp, o1, p)
            winner = j.argmax(value)
            dq = jax.tree.map(lambda grad: grad[winner], dq)
        else:
            value, (dp, dq) = vg(p, q, z, key)
            du, o1 = ascend(dp, o1, p)
        dv, o2 = opt2.update(dq, o2, q)
        return (optax.apply_updates(p, du), optax.apply_updates(q, dv), o1, o2), value

    _, k1, k2 = jax.random.split(jax.random.PRNGKey(seed + 17000), 3)
    p, q = init(a, g, k1), init(b, g, k2)
    z = j.array(
        json.loads((BASE / "dual.json").read_text())["landing-full"][seed][
            "initial_coordinates"
        ][-1]
    )
    key = jax.random.PRNGKey(seed + 37000)
    if two:
        p = jax.tree.map(lambda x: j.stack([x, x]), p)
        o = jax.vmap(opt1.init)(p)
        jax.block_until_ready(start(p, o))
    else:
        o = opt1.init(p)
    jax.block_until_ready(update((p, q, o, opt2.init(q)), z, key))
    elapsed = 0.0
    if two:
        start_time = time.perf_counter()
        for _ in range(128):
            p, o = jax.block_until_ready(start(p, o))
        o = jax.vmap(opt1.init)(p)
        elapsed = time.perf_counter() - start_time
    state = p, q, o, opt2.init(q)
    targets = [
        r
        for r in json.loads((DATA / "results.json").read_text())
        if r["seed"] == seed and (r["opponents"] == 2) == two
    ]
    targets.sort(key=lambda r: r["steps"])
    if seconds is not None:
        targets = [dict(file=f"fresh-{seed}-{int(two) + 1}.npz")]
    folder.mkdir(exist_ok=True, parents=True)
    i = 0
    for target in targets:
        while elapsed < seconds if seconds is not None else i < target["steps"]:
            t = time.perf_counter()
            state, _ = jax.block_until_ready(
                update(state, z, jax.random.fold_in(key, i))
            )
            elapsed += time.perf_counter() - t
            i += 1
        _, post = update(state, z, key)
        arrays = flatten_dict({"br": state[0], "dual": state[1]}, sep="/")
        if seconds is None:
            with np.load(DATA / target["file"]) as saved:
                for k, v in arrays.items():
                    np.testing.assert_allclose(v, saved[k], rtol=1e-7, atol=1e-8)
        np.savez(
            folder / target["file"],
            **arrays,
            phat=z,
            post=post,
            seconds=elapsed,
            steps=i,
        )
        print(target["file"], elapsed, i, np.array(post), flush=True)


def exact_pair(g, primal, w):
    """Integrate simultaneous play and final-move improvements over all joint paths."""
    import torch
    from .cams_dual_score import dual_policy, last_move, stage, terminal
    from .cams_score import network, posterior

    x, z, p = g["x"][None], w["phat"][None], g["p"][None]
    weights = x.new_ones(1)
    value = x.new_zeros(())
    for k in range(10):
        next_states = []
        for start in range(0, len(x), 8192):
            ix = slice(start, start + 8192)
            a, law = network(primal, x[ix], p[ix], k, None, "a")
            rho, b, children = dual_policy(w, x[ix], z[ix], k, None)
            if k == 9:
                inc = last_move(g, x[ix], p[ix], a, law, rho, b, weights=weights[ix])
                if start == 0:
                    d1 = d2 = 0.0
                d1 += inc[0]
                d2 += inc[1]
            cond = p[ix][:, :, None] * law
            mass = (
                weights[ix, None, None] * cond.sum(1)[:, :, None] * rho[:, None, :]
            ).reshape(-1)
            next_p = posterior(cond.transpose(1, 2).reshape(-1, 2)).repeat_interleave(
                2, 0
            )
            u = a.flatten(0, 1).repeat_interleave(2, 0)
            v = b.repeat(1, 2, 1).flatten(0, 1)
            cost = stage(g, u, v)
            next_x = (
                (x[ix] @ g["A"].T).repeat_interleave(4, 0)
                + u @ g["B1"].T
                + v @ g["B2"].T
            )
            value += mass @ cost
            if k == 9:
                value += mass @ (next_p * terminal(g, next_x)).sum(1)
            else:
                next_z = children.repeat(1, 2, 1).flatten(0, 1) - cost[:, None]
                next_states.append((next_x, next_z, next_p, mass))
        if k < 9:
            x, z, p, weights = map(torch.cat, zip(*next_states))
            torch.testing.assert_close(
                weights.sum(), x.new_tensor(1.0), atol=1e-11, rtol=0
            )
    return float(value), d1, d2


def evaluate(g, path, seed):
    """Compare learned and fixed adversaries at the same frozen P2 weights."""
    import torch
    from .cams_dual_score import (
        audit,
        complete_information,
        dual_policy,
        read,
        stage,
        terminal,
    )
    from .cams_score import network

    w = read(path)
    steps = [complete_information(g, i) for i in range(2)]

    @torch.no_grad()
    def against(type_id=None, index=None):
        x, z = g["x"][None], w["phat"][None]
        mass = x.new_ones(1)
        running = x.new_zeros(1)
        br = {
            "b/" + k[3:]: (v if w["post"].ndim == 0 else v[index or 0])
            for k, v in w.items()
            if k.startswith("br/")
        }
        if type_id is not None:
            # Realize a fixed approach in the original single response network.
            # A single bias per step must reproduce the control on every path.
            br = {key: torch.zeros_like(value) for key, value in br.items()}
        for k in range(10):
            rho, table, children = dual_policy(w, x, z, k, None)
            if type_id is not None:
                U = steps[type_id][k][0]
                tracking = x @ U[:, :-1].T + U[:, -1]
                bias = "b/root_mu" if k == 0 else f"b/step{k}/Dense_2/bias"
                br[bias] = tracking[0]
            u = network(br, x, z, k, None, "b")
            if type_id is not None:
                torch.testing.assert_close(u, tracking, atol=1e-11, rtol=0)
            u = u.repeat_interleave(2, 0)
            v = table.flatten(0, 1)
            mass = (mass[:, None] * rho).flatten()
            cost = stage(g, u, v)
            z = children.flatten(0, 1) - cost[:, None]
            running = running.repeat_interleave(2, 0) + cost
            x = (x @ g["A"].T).repeat_interleave(2, 0) + u @ g["B1"].T + v @ g["B2"].T
        assert len(mass) == 1024 and abs(mass.sum() - 1) < 1e-10
        values = z - terminal(g, x)
        coords = mass @ values
        torch.testing.assert_close(
            coords,
            w["phat"] - mass @ (terminal(g, x) + running[:, None]),
            atol=1e-8,
            rtol=1e-9,
        )
        return dict(
            loss=float(mass @ values.logsumexp(1)),
            # Maximize over types separately at each leaf before averaging.
            terminal_max=float(mass @ values.amax(1)),
            type_weights=(mass @ values.softmax(1)).tolist(),
            coords=coords.tolist(),
            terminal_position=(mass @ x[:, :3]).tolist(),
        )

    fixed = [against(i) for i in range(2)]
    trained = [against(index=j) for j in ([0, 1] if w["post"].ndim else [None])]
    np.testing.assert_allclose(
        [r["loss"] for r in trained],
        w["post"].reshape(-1).numpy(),
        rtol=1e-9,
        atol=1e-9,
    )
    trial = json.loads((BASE / "traces.json").read_text())["landing-full"][seed]
    assert trial["seed"] == seed and trial["scale"] is None
    original = read(BASE / "dual" / f"landing-full-{seed}.npz")
    torch.testing.assert_close(w["phat"], original["phat"], rtol=0, atol=0)
    primal = read(BASE / "endpoints" / f"landing-full-{seed}.npz")
    result = audit(
        g, primal, w, None, 97009 + 100 * seed, trial["rows"][-1], steps, 8192
    )
    for i in range(2):
        np.testing.assert_allclose(
            fixed[i]["coords"][i],
            float(w["phat"][i]) - result["L_by_type"][i],
            atol=1e-9,
            rtol=1e-9,
        )
    J, last1, last2 = exact_pair(g, primal, w)
    assert abs(J - result["J_estimate"]) < 6 * result["J_se"] + 1.0e-8
    # The value interval also implies L <= V <= B for this frozen pair.
    d1 = max(last1, J - min(result["L_upper"], float(g["hi"])))
    d2 = max(last2, max(result["B_lower"], float(g["lo"])) - J)
    result.update(
        joint_exact=J, delta1_lower=d1, delta2_lower=d2, enumerated_lower=(d1 + d2) / 2
    )
    return dict(
        seed=seed,
        file=path.name,
        opponents=len(trained),
        trained=trained,
        fixed=fixed,
        loss=max(r["loss"] for r in trained),
        probe=max(r["loss"] for r in fixed),
        steps=int(w["steps"]),
        seconds=float(w["seconds"]),
        **result,
    )


def paired_changes(rows):
    """Exact changes in P2's deviation gap for the 20-second landing pairs.

    For each seed both fits play the same archived P1. The unknown best
    response value B cancels in (B - J_two) - (B - J_one).
    """
    changes = []
    for seed in sorted({row["seed"] for row in rows}):
        pair = [r for r in rows if r["seed"] == seed and int(r["seconds"]) == 20]
        if len(pair) != 2 or {r["opponents"] for r in pair} != {1, 2}:
            raise ValueError(f"Expected one matched 20-second pair for seed {seed}")
        one, two = sorted(pair, key=lambda r: r["opponents"])
        changes.append(one["joint_exact"] - two["joint_exact"])
    return np.array(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", type=Path)
    parser.add_argument(
        "--train", type=Path, help="Reproduce saved weights in a new directory."
    )
    parser.add_argument(
        "--seconds",
        type=float,
        help="Use a new optimizer budget instead of replaying recorded updates.",
    )
    parser.add_argument("--seed", type=int, choices=range(5))
    parser.add_argument(
        "--score", type=Path, help="Evaluate a fresh checkpoint for --seed."
    )
    args = parser.parse_args()
    if args.train:
        if args.train.resolve() == DATA.resolve():
            parser.error("Use a separate training directory")
        for seed in [args.seed] if args.seed is not None else range(5):
            for two in (False, True):
                train(args.games, args.train, seed, two, args.seconds)
        return
    import torch
    from .cams_score import read

    torch.set_num_threads(1)
    g = read(args.games / "landing.npz")
    if args.score:
        if args.seed is None:
            parser.error("--score requires --seed")
        print(json.dumps(evaluate(g, args.score, args.seed), indent=2))
        return
    rows = json.loads((DATA / "results.json").read_text())
    checked = []
    for row in rows:
        if args.seed is not None and row["seed"] != args.seed:
            continue
        actual = evaluate(g, DATA / row["file"], row["seed"])
        checked.append(actual)
        for key in actual:
            if key in ("trained", "fixed"):
                for x, y in zip(actual[key], row[key], strict=True):
                    for field in x:
                        np.testing.assert_allclose(
                            x[field], y[field], atol=1e-8, rtol=1e-7
                        )
            elif key in ("file", "tail"):
                assert actual[key] == row[key]
            else:
                np.testing.assert_allclose(actual[key], row[key], atol=1e-8, rtol=1e-7)
        print(
            row["file"],
            actual["loss"],
            actual["probe"],
            actual["enumerated_lower"],
            flush=True,
        )
    changes = paired_changes(checked)
    print(
        f"20 s, P2 gap change (two minus one): {changes.mean():.6f} "
        f"({(changes < 0).sum()} of {len(changes)} decreased)"
    )
    single = [r for r in checked if r["opponents"] == 1 and int(r["seconds"]) == 20]
    for source, idx in [("trained", 0), ("fixed", 1)]:
        mean = np.mean([r[source][idx]["terminal_max"] for r in single])
        print(f"20 s, original P2, mean terminal maximum ({source}): {mean:.6f}")


if __name__ == "__main__":
    main()
