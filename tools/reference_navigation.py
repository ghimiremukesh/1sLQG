"""Write independent PyTorch/MPE2 reference trajectories for the browser parity check."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from oslqg_bench.engines import make_engine
from oslqg_bench.experiment import restore
from oslqg_bench.learning import Learners
from oslqg_bench.planners import observable_actions, public_reply
from oslqg_bench.rollout import observe_command, scenario
from oslqg_bench.tasks import make_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "seed_directory",
        type=Path,
        help="Paper evaluation directory with policies/ and test/",
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    task = make_task("navigation")
    engine = make_engine(task)
    result = []
    try:
        for name in ("riccati", "ppo", "recurrent", "nonrevealing"):
            ck, model = restore(
                args.seed_directory / "policies" / (name + ".pt"), "cpu"
            )
            model.eval()
            published = json.loads(
                (args.seed_directory / "test" / (name + ".json")).read_text()
            )
            if published.get("timing") != "simultaneous":
                raise ValueError("Use evaluations from simultaneous play.")
            records = {
                r["scenario"]: r
                for r in published["episodes"]
                if r["opponent"] == "myopic"
            }
            for index, sid in enumerate(
                [1000001, 1000000, 1000032, 1000017, 1000098, 1000051]
            ):
                for human in (False, True):
                    spawn, prior, kind, rng, other = scenario(sid)
                    arbitrary = np.random.default_rng(12345 + index)
                    x = engine.reset(spawn, kind)
                    h = np.zeros(ck["config"]["width"], np.float32)
                    initial, prev = prior.copy(), np.zeros(4)
                    row = dict(
                        name=name,
                        scenario=sid,
                        public_opponent="custom" if human else "myopic",
                        goal=kind,
                        prior=initial.tolist(),
                        state=x.tolist(),
                        turns=[],
                    )
                    cost = 0.0
                    for k in range(task.steps):
                        remaining = task.steps - k
                        v = (
                            arbitrary.uniform(-1, 1, 2)
                            if human
                            else public_reply(task, "myopic", x, prior, prev[:task.nu], other)
                        )
                        if isinstance(model, Learners):
                            actor = model.p1
                            f = actor.features(
                                x,
                                prev,
                                remaining / task.steps,
                                initial if actor.recurrent else prior,
                            )
                            random_state = rng.bit_generator.state
                            u, hnew, _ = actor.act(f, h, kind, rng)
                            p = actor.posterior(prior, f, h, u)
                            rng.bit_generator.state = random_state
                            draw = rng.normal(size=2).tolist()
                            h = hnew
                        else:
                            with torch.no_grad():
                                _, plan = model.objective(
                                    x,
                                    prior,
                                    min(model.depth, remaining),
                                    mode=ck["config"]["signal"],
                                    want_plan=True,
                                )
                                proto, weight = plan.choices(
                                    0, 0, model.game.A.new_tensor(x)
                                )
                            proto = observable_actions(proto)
                            draw = float(rng.random())
                            branch = int(
                                draw
                                >= float(weight[kind, 0])
                                / float(weight[kind].astype(float).sum())
                            )
                            u = proto[branch]
                            p, _ = observe_command(prior, proto, weight, u)
                        x, _, _ = engine.advance(u, v)
                        cost += task.cost(x, u, v, kind, remaining == 1)
                        row["turns"].append(
                            dict(
                                draw=draw,
                                u=u.tolist(),
                                v=v.tolist(),
                                posterior=p.tolist(),
                                state=x.tolist(),
                            )
                        )
                        prev = np.r_[u, v]
                        prior = p
                    if not human:
                        assert abs(records[sid]["cost"] - cost) < 1e-7, (
                            name,
                            sid,
                            cost,
                            records[sid]["cost"],
                        )
                    row["cost"] = cost
                    result.append(row)
    finally:
        engine.close()
    args.output.write_text(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
