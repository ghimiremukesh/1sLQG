"""Training, versioned policy checkpoints and paired native rollouts."""

import json
import os
import platform
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch

from .engines import make_engine
from .full_horizon import FullHorizonPlanner
from .learning import Learners, ppo_update
from .planners import TreePlanner
from .rollout import rollout, scenario
from .tasks import make_task

METHODS = ("riccati", "cams", "extragradient", "ppo", "recurrent")
BASE_OPPONENTS = ("passive", "random", "myopic")
FORMAT = 1


def hardware(device, task):
    packages = {}
    for package in (
        "torch",
        "numpy",
        "scipy",
        "mpe2",
        "safe-control-gym",
        "gym-pybullet-drones",
        "pybullet",
        "pybullet-arm64",
        "robosuite",
        "mujoco",
        "isaaclab",
        "isaacsim",
    ):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        import subprocess

        cpu = (
            subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                check=False,
                text=True,
            ).stdout.strip()
            or cpu
        )
    elif Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    return {
        "os": platform.platform(),
        "cpu": cpu,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device)
        if str(device).startswith("cuda")
        else None,
        "python": platform.python_version(),
        "packages": packages,
        "threads": torch.get_num_threads(),
        "physics_gpu": torch.cuda.get_device_name(0)
        if task == "flight-isaac"
        else None,
    }


@contextmanager
def atomic_file(path, mode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode=mode, delete=False) as stream:
        temp = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def save_json(path, document):
    with atomic_file(path, "w") as stream:
        json.dump(document, stream, allow_nan=False, indent=2)


def build(cfg, device):
    task = make_task(cfg["task"])
    method = cfg["method"]
    if cfg.get("full_horizon"):
        if method != "riccati" or cfg["depth"] != cfg["steps"]:
            raise ValueError("Inconsistent full-horizon checkpoint.")
        return FullHorizonPlanner(task, cfg["depth"], cfg["width"], device)
    if method in ("ppo", "recurrent"):
        return Learners(
            task, method, cfg["width"], device, legacy_p2=cfg.get("timing", "primal") == "primal"
        )
    return TreePlanner(
        task, method, cfg["depth"], cfg["width"], device, cfg["inner"],
        unit_state=cfg.get("unit_state", False),
        align_horizon=cfg.get("align_horizon", False),
    )


def restore(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    if ck["format"] != FORMAT:
        raise ValueError("Unsupported checkpoint version.")
    model = build(ck["config"], device)
    model.load_state_dict(ck["weights"])
    return ck, model


def sample_contexts(task, engine, seed, steps, count):
    reset_seed, _, kind, rng, _ = scenario(seed)
    x = engine.reset(reset_seed, kind)
    states = [x.copy()]
    for _ in range(steps):
        x, done, _ = engine.advance(
            rng.uniform(-1, 1, task.nu), rng.uniform(-1, 1, task.nu)
        )
        states.append(x.copy())
        if done:
            break
    for i in rng.choice(len(states), size=count):
        q = rng.choice([0.0, 1.0]) if rng.random() < 0.15 else rng.uniform(0.02, 0.98)
        yield states[i], np.array([q, 1 - q])


def train(args):
    task = make_task(args.task)
    steps = args.steps or task.steps
    compact = (
        args.method == "riccati"
        and task.name in ("navigation", "flight-bullet", "manipulation")
        and (args.depth is None or args.depth == steps > 8)
    )
    if compact:
        args.depth = steps
    elif args.method in ("ppo", "recurrent"):
        # This field is unused by RL. Keep the historical checkpoint metadata.
        args.depth = args.depth or 4
    elif args.depth is None or not 1 <= args.depth <= 8:
        raise ValueError(
            "This planner uses a dense tree. Specify --depth H (1-8) for limited lookahead."
        )
    if args.lr is None:
        args.lr = 0.02 if compact else 0.001
    cfg = {
        k: getattr(args, k)
        for k in (
            "task",
            "method",
            "seed",
            "depth",
            "inner",
            "width",
            "episodes",
            "contexts",
            "lr",
            "signal",
        )
    }
    cfg["steps"] = steps
    stage = getattr(args, "backward_stage_updates", 0)
    align = getattr(args, "align_horizon", False)
    if compact:
        if stage or align or args.signal != "learned":
            raise ValueError(
                "Use --depth H for dense training options. Evaluate full policies with --mode."
            )
        cfg["full_horizon"] = True
    if stage or align:
        if args.method not in ("riccati", "extragradient") or args.signal != "learned":
            raise ValueError("Backward training requires learned LQ signaling.")
        cfg.update(align_horizon=align, backward_stage_updates=stage)
    if getattr(args, "unit_state", False):
        if args.method in ("ppo", "recurrent"):
            raise ValueError("Unit-state training requires a CartPole LQ planner.")
        cfg["unit_state"] = True
    if args.method in ("ppo", "recurrent"):
        cfg["timing"] = "simultaneous"
    output = Path(args.output)
    torch.manual_seed(args.seed)
    model = build(cfg, args.device)
    rl = isinstance(model, Learners)
    if cfg["signal"] != "learned" and cfg["method"] != "riccati":
        raise ValueError("Signaling ablations apply to Riccati.")
    optimizers = [
        torch.optim.Adam(part.parameters(), lr=args.lr)
        for part in ((model.p1, model.p2) if rl else (model,))
    ]
    history = []
    elapsed = 0.0
    if output.exists():
        if not args.resume:
            raise FileExistsError(
                f"{output} exists. Use --resume to continue the same run."
            )
        ck, _ = restore(output, args.device)
        if ck["config"] != cfg:
            raise ValueError("Resume configuration differs from the checkpoint.")
        model.load_state_dict(ck["weights"])
        history = ck["updates"]
        elapsed = ck["train_seconds"]
        for opt, st in zip(optimizers, ck["optimizers"]):
            opt.load_state_dict(st)
    if len(history) >= args.updates:
        return
    machine = hardware(args.device, task.name)
    engine = None if compact else make_engine(task)
    try:
        for update in range(len(history), args.updates):
            start = perf_counter()
            rng = np.random.default_rng([args.seed, update])
            seeds = rng.integers(0, 2**31, size=args.episodes)
            if compact:
                opt = optimizers[0]
                opt.zero_grad()
                loss = model.training_loss()
                loss.backward()
                opt.step()
                stats = {"mean_variance_coefficient": loss.item()}
            elif rl:
                losses = []
                returns = []
                for role, (actor, opt) in enumerate(
                    zip((model.p1, model.p2), optimizers)
                ):
                    batch = []
                    for seed in rng.integers(0, 2**31, size=args.episodes):
                        row, data = rollout(
                            task,
                            engine,
                            model,
                            model.p2,
                            int(seed),
                            steps,
                            collect=True,
                        )
                        returns.append(row["cost"])
                        batch.append(data[role])
                    losses.append(ppo_update(actor, batch, opt, rng))
                stats = {
                    "selfplay_cost": float(np.mean(returns)),
                    "p1_loss": losses[0],
                    "p2_loss": losses[1],
                }
            else:
                opt = optimizers[0]
                opt.zero_grad()
                total = 0.0
                train_levels = min(args.depth, 1 + update // stage) if stage else None
                for seed in seeds:
                    for x, p in sample_contexts(
                        task, engine, int(seed), steps, args.contexts
                    ):
                        depth = min(args.depth, steps)
                        depth = (
                            int(rng.integers(1, depth + 1))
                            if rng.random() < 0.2
                            else depth
                        )
                        loss = model.train_objective(
                            x, p, depth, args.signal, train_levels=train_levels
                        ) / (args.episodes * args.contexts)
                        if loss.requires_grad:
                            loss.backward()
                        total += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                stats = {"model_objective": total}
                if stage:
                    stats["train_levels"] = train_levels
            if not np.isfinite(list(stats.values())).all():
                raise FloatingPointError(f"Nonfinite update {update + 1}")
            elapsed += perf_counter() - start
            history.append({"update": update + 1, **stats})
            ck = {
                "format": FORMAT,
                "config": cfg,
                "weights": model.state_dict(),
                "optimizers": [opt.state_dict() for opt in optimizers],
                "updates": history,
                "train_seconds": elapsed,
                "hardware": machine,
            }
            with atomic_file(output, "wb") as stream:
                torch.save(ck, stream)
            print(json.dumps(history[-1]), flush=True)
    finally:
        if engine is not None:
            engine.close()


def evaluate(args):
    output = Path(args.output)
    if args.actuator_noise < 0:
        raise ValueError("Actuator noise must be nonnegative.")
    if output.exists() and not args.replace:
        raise FileExistsError(f"{output} exists. Choose a new path or --replace.")
    ck, model = restore(args.checkpoint, args.device)
    model.eval()
    cfg = ck["config"]
    task = make_task(cfg["task"])
    steps = args.steps or cfg["steps"]
    mode = args.mode or cfg["signal"]
    if cfg["method"] in ("ppo", "recurrent") and args.online:
        raise ValueError("Online refinement applies to planning policies.")
    if mode != "learned" and cfg["method"] != "riccati":
        raise ValueError("Signaling ablations require a Riccati policy.")
    if mode == "fixed" and steps > cfg["depth"]:
        raise ValueError(
            "Use --steps at most the checkpoint depth for a full fixed tree."
        )
    opponents = {name: name for name in args.opponents}
    ids = {name: name for name in args.opponents}
    for path in args.opponent_checkpoint:
        other, learner = restore(path, args.device)
        oc = other["config"]
        label = oc["method"] + "-" + str(oc["seed"])
        if (
            oc["task"] != task.name
            or not isinstance(learner, Learners)
            or label in opponents
        ):
            raise ValueError(f"Incompatible or duplicate opponent {path}")
        if learner.p2.legacy_p2:
            raise ValueError(f"{path} was trained with primal timing. Supply a simultaneous-move P2 checkpoint.")
        opponents[label] = learner.eval().p2
        ids[label] = checkpoint_id(path)
    machine = hardware(args.device, task.name)
    engine = make_engine(task)
    episodes = []
    try:
        for name, opp in opponents.items():
            if args.warmup:
                rollout(
                    task,
                    engine,
                    model,
                    opp,
                    args.start + args.scenarios,
                    steps,
                    mode,
                    args.online,
                    actuator_noise=args.actuator_noise,
                )
            for i in range(args.scenarios):
                row, _ = rollout(
                    task,
                    engine,
                    model,
                    opp,
                    args.start + i,
                    steps,
                    mode,
                    args.online,
                    trace=args.trace and i == 0,
                    actuator_noise=args.actuator_noise,
                )
                episodes.append({"opponent": name, **row})
        save_json(
            output,
            {
                "format": FORMAT,
                "config": cfg,
                "timing": "simultaneous",
                "checkpoint": checkpoint_id(args.checkpoint),
                "updates": len(ck["updates"]),
                "train_seconds": ck["train_seconds"],
                "hardware": machine,
                "training_hardware": ck["hardware"],
                "mode": mode,
                "online": args.online,
                "steps": steps,
                "opponents": ids,
                "start": args.start,
                "scenarios": args.scenarios,
                "actuator_noise": args.actuator_noise,
                "episodes": episodes,
            },
        )
        print(f"{output} ({len(episodes)} episodes)", flush=True)
    finally:
        engine.close()


def checkpoint_id(path):
    import hashlib

    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
