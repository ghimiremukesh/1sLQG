"""Native 32-move TwoArmLift replay from public histories."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Snapshot:
    state: np.ndarray
    positions: tuple
    goals: list
    tick: int
    time: float


class History:
    def __init__(self, engine):
        import mujoco

        self.mj = mujoco
        self.env = engine
        self.plant = engine.plant
        sim = self.plant.sim
        self.model, self.data = sim.model._model, sim.data._data
        self.kind = mujoco.mjtState.mjSTATE_INTEGRATION
        self.width = mujoco.mj_stateSize(self.model, self.kind)
        self.controls = [
            r.composite_controller.part_controllers["right"] for r in self.plant.robots
        ]
        self.frames = (self.data.xpos, self.data.site_xpos, self.data.xmat)

    def save(self):
        z = np.empty(self.width)
        self.mj.mj_getState(self.model, self.data, z, self.kind)
        return Snapshot(
            z,
            tuple(a.copy() for a in self.frames),
            [(c.goal_pos.copy(), c.goal_ori.copy()) for c in self.controls],
            self.plant.timestep,
            self.plant.cur_time,
        )

    def restore(self, snap):
        self.mj.mj_setState(self.model, self.data, snap.state, self.kind)
        # Commands use the preceding native frame before the next mj_step1.
        for a, stored in zip(self.frames, snap.positions, strict=True):
            np.copyto(a, stored)
        for c, (pos, ori) in zip(self.controls, snap.goals, strict=True):
            c.goal_pos, c.goal_ori = pos.copy(), ori.copy()
        self.plant.timestep = snap.tick
        self.plant.cur_time = snap.time


class NativeLiftLaw:
    """A branch is visible to P2 only after both commands on that edge."""

    def __init__(self, task, paths, mass, policy):
        self.task = task
        self.paths = paths
        self.mass = mass
        self.policy = policy
        if (
            mass.shape != (len(paths), 2)
            or not np.isfinite(mass).all()
            or min(mass.sum(1)) <= 0
            or mass.min() < 0
            or abs(mass.sum() - 1) > 1e-12
            or len(set(paths)) != len(paths)
            or any(len(h) != task.steps for h in paths)
        ):
            raise ValueError("Invalid lift law")
        self.parents = sorted(
            {h[:k] for h in paths for k in range(task.steps)}, key=lambda h: (len(h), h)
        )
        self.index = {h: j for j, h in enumerate(self.parents)}
        self.leaves = {h: j for j, h in enumerate(paths)}
        self.children = {
            h: [
                h + (a,)
                for a in (0, 1)
                if h + (a,) in self.index or h + (a,) in self.leaves
            ]
            for h in self.parents
        }
        self.edges = {
            key: j
            for j, key in enumerate(b for h in self.parents for b in self.children[h])
        }

    def score(self, history, initial, root, v):
        from oslqg_bench.lq.primal_control import encode_opening

        if (
            v.shape != (len(self.parents), 4)
            or not np.isfinite(v).all()
            or abs(v).max() > 1
        ):
            raise ValueError("Expected feasible public response")
        t = self.task
        costs = np.full_like(self.mass, np.nan)
        states = np.full((len(self.edges), 12), np.nan)
        u = np.full((len(self.edges), 4), np.nan)
        grasp = np.zeros(len(self.edges), dtype=bool)
        history.restore(root)

        def visit(x, h, past, total):
            if h in self.leaves:
                costs[self.leaves[h]] = total
                return
            keys = self.children[h]
            raw = self.policy(x.copy(), h, past)
            if raw.shape != (len(keys), 4) or not np.isfinite(raw).all():
                raise ArithmeticError("Invalid informed command")
            actions = encode_opening(
                [key[-1:] for key in keys], raw.clip(-1, 1), 1.0, 1.0e-3
            )
            b = v[self.index[h]]
            snap = history.save() if len(keys) > 1 else None
            for j, key in enumerate(keys):
                if j:
                    history.restore(snap)
                a = actions[key[-1]]
                y, done, info = history.env.advance(a, b)
                if done or not np.isfinite(y).all():
                    raise ArithmeticError("Incomplete native lift transition")
                idx = self.edges[key]
                u[idx] = a
                states[idx] = y
                grasp[idx] = bool(info["both_grasped"])
                step = np.array(
                    [t.cost(y, a, b, i, len(key) == t.steps) for i in range(2)]
                )
                visit(y, key, past + ((tuple(a), tuple(b)),), total + step)

        visit(initial, (), (), np.zeros(2))
        score = (self.mass * costs).sum()
        if not np.isfinite(score):
            raise ArithmeticError("Invalid terminal cost")
        return {
            "score": float(score),
            "u": u,
            "v": v,
            "states": states,
            "grasp": grasp,
            "costs": costs,
        }


def lq_policy(task, checkpoint, x, p, seed, step):
    import torch

    from oslqg_bench.lq.binary_signals import BinarySignals
    from oslqg_bench.lq.path_tree import evaluate
    from oslqg_bench.tasks import PlanningGame

    from .lift_train import LiftSignals

    s = BinarySignals(task.steps, seed, 0.03)
    if (
        checkpoint["seed"],
        checkpoint["step"],
        checkpoint["game"],
        checkpoint["paths"],
        checkpoint["method"],
    ) != (seed, step, task.name, s.paths, "lq"):
        raise ValueError("Wrong lift checkpoint")
    model = LiftSignals(len(s.histories)).double().eval()
    model.load_state_dict(checkpoint["model"])
    with torch.no_grad():
        x = torch.tensor(x, dtype=torch.double)
        p = torch.tensor(p, dtype=torch.double)
        m = s.masses(model(x[None], p[None])[0], p)
        g = PlanningGame(task, task.steps, "cpu").double()
        g.dtype = torch.float64
        for key in ("A", "B1", "B2", "Q", "R", "S", "q", "c"):
            getattr(g, key).copy_(torch.as_tensor(getattr(task, key), dtype=g.dtype))
        tree = evaluate(g, x, p, torch.tensor(s.paths), m)
    gains = {}
    for prefixes, layer in zip(tree.prefixes[1:], tree.feedback, strict=True):
        for h, K, d in zip(
            prefixes.tolist(), layer[0].numpy(), layer[1].numpy(), strict=True
        ):
            gains[tuple(h)] = (K, d)

    def policy(x, h, past):
        rows = [gains[h + (a,)] for a in (0, 1) if h + (a,) in gains]
        return np.stack([K @ x + d for K, d in rows])

    return NativeLiftLaw(task, s.paths, m.numpy(), policy)


def compare(history, initial, root, law, seed, sid, p):
    rng = np.random.default_rng([88141, seed, sid, round(p * 100)])
    v = np.zeros((len(law.parents), 4))
    scores = []

    def evaluate(command):
        row = law.score(history, initial, root, command)
        scores.append(row["score"])
        return row

    best = evaluate(v)
    depths = np.array([len(h) for h in law.parents])
    for i, scale in enumerate([0.5, 0.2, 0.08, 0.03, 0.01, 0.003]):
        base = best["v"]
        direction = rng.uniform(-1.0, 1.0, (3, 4))[depths * 3 // law.task.steps]
        for sign in (-1.0, 1.0):
            candidate = evaluate((base + sign * scale * direction).clip(-1, 1))
            if candidate["score"] > best["score"]:
                best = candidate
    replay = law.score(history, initial, root, best["v"])
    for key in best:
        np.testing.assert_array_equal(best[key], replay[key])
    return best, scores


def run(args):
    import hashlib
    import json
    from contextlib import closing
    from time import perf_counter

    import torch

    from oslqg_bench.engines import make_engine
    from oslqg_bench.rollout import scenario
    from oslqg_bench.tasks import make_task

    from .flight_compare import PANEL

    torch.set_num_threads(1)
    task = make_task("manipulation")
    args.output.mkdir(parents=True, exist_ok=True)
    with closing(make_engine(task)) as env:
        for idx in range(args.rank, len(PANEL), args.workers):
            seed, sid, p = PANEL[idx]
            f = args.output / f"lq-{idx}.npz"
            if f.exists():
                raise FileExistsError(f)
            start = perf_counter()
            reset = scenario(sid)[0]
            x = env.reset(reset, 0)
            history = History(env)
            root = history.save()
            ck = args.folder / f"step-{seed}-{args.step}.pt"
            law = lq_policy(
                task, torch.load(ck, weights_only=True), x, [p, 1 - p], seed, args.step
            )
            print("start", idx, len(law.edges), flush=True)
            best, scores = compare(history, x, root, law, seed, sid, p)
            data = {
                "index": idx,
                "seed": seed,
                "scenario": sid,
                "prior": p,
                "step": args.step,
                "reset": reset,
                "sha": hashlib.sha256(ck.read_bytes()).hexdigest(),
                "scores": scores,
                "seconds": perf_counter() - start,
            }
            meta = json.dumps(data, allow_nan=False)
            with f.with_suffix(".tmp").open("wb") as g:
                np.savez_compressed(g, **best, meta=meta)
            f.with_suffix(".tmp").replace(f)
            print(meta, flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--step", type=int, default=200)
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--rank", type=int, default=0)
    run(a.parse_args())
