"""Run the paired experiment matrix with the current simulator's Python interpreter."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from hashlib import file_digest

METHODS = ("riccati", "cams", "extragradient", "ppo", "recurrent")
TASKS = ("navigation", "cartpole", "flight-bullet", "flight-landing", "flight-isaac", "manipulation")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(*args):
    cmd = [sys.executable, "-m", "oslqg_bench", *map(str, args)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def training_shard(rank, workers, pool_seed=1729):
    """Assign the paper's 12 RL and 25 planner fits to distinct CPU workers."""
    if workers < 1 or not 0 <= rank < workers or pool_seed in range(5):
        raise ValueError("Invalid worker index, worker count or pool seed.")
    rl = [(s, tag) for s in [pool_seed, *range(5)] for tag in ("ppo", "recurrent")]
    planners = [
        (s, tag)
        for tag in ("riccati", "cams", "extragradient", "immediate", "nonrevealing")
        for s in range(5)
    ]
    if workers > len(rl):
        if rank < len(rl):
            return [rl[rank]]
        return planners[rank - len(rl) :: workers - len(rl)]
    return rl[rank::workers] + planners[rank::workers]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root", type=Path, default=Path("runs/simultaneous"))
    parser.add_argument("--profile", choices=("smoke", "paper"), default="smoke")
    parser.add_argument(
        "--phase",
        choices=("all", "pool", "train", "train-shard", "validation", "test", "fixed"),
        default="all",
    )
    parser.add_argument("--rank", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pool-seed", type=int, default=1729)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--inner", type=int, default=16)
    parser.add_argument("--cams-online", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--rl-updates", type=int)
    parser.add_argument("--scenarios", type=int)
    args = parser.parse_args()
    if args.phase == "train-shard":
        if args.rank is None or args.workers is None or args.seed != 0:
            parser.error("Pass --rank and --workers, omitting --seed for the five-seed matrix.")
    elif args.rank is not None or args.workers is not None:
        parser.error("--rank and --workers require --phase train-shard")
    pilot = args.profile == "smoke"
    depth = args.depth if args.depth is not None else (2 if pilot else 4)
    if not 1 <= depth <= 8:
        parser.error("This matched dense comparison supports depths 1-8. "
                     "Use scripts/check_full_horizon.sh for the full episodes.")
    if not pilot:
        print(f"Table 1 reproduction: dense planners use {depth} moves of lookahead. "
              "For the full horizon see scripts/check_full_horizon.sh.", flush=True)
    cams_online = (1 if pilot else 8) if args.cams_online is None else args.cams_online
    updates = args.updates or (1 if pilot else 300)
    rl_updates = args.rl_updates or (1 if pilot else 1500)
    steps = ["--steps", 4] if pilot else []
    n = args.scenarios or (2 if pilot else 100)
    folder = args.root / args.profile / args.task / f"seed-{args.seed}"
    checkpoints = folder / "policies"
    paths = {m: checkpoints / (m + ".pt") for m in METHODS}
    paths.update(
        {tag: checkpoints / (tag + ".pt") for tag in ("immediate", "nonrevealing")}
    )
    pool = folder.parent / f"pool-{args.pool_seed}"
    opponents = [pool / (m + ".pt") for m in ("ppo", "recurrent")]

    def evaluate(tag, mode, split, horizon, noise):
        ckpt = paths[tag]
        path = (
            folder
            / split
            / (
                mode + ".json"
                if tag == "riccati" and mode == "fixed"
                else tag + ".json"
            )
        )
        online = cams_online if tag == "cams" else 0
        scenarios = n if split != "validation" or pilot else min(n, 30)
        start = 900000 if split == "validation" else 1000000
        # Files from an interrupted matrix can be reused only with the same inputs.
        if path.exists():
            doc = json.loads(path.read_text())
            expected = {
                f"{m}-{args.pool_seed}": digest(p)
                for m, p in zip(("ppo", "recurrent"), opponents)
            }
            checks = [
                doc.get("timing") == "simultaneous",
                doc["checkpoint"] == digest(ckpt),
                doc["mode"] == mode,
                doc["online"] == online,
                doc["actuator_noise"] == noise,
                doc["hardware"]["device"] == args.device,
                doc["scenarios"] == scenarios,
                doc["start"] == start,
                all(doc["opponents"].get(k) == v for k, v in expected.items()),
                doc["steps"] == (horizon or doc["config"]["steps"]),
            ]
            if all(checks):
                return
            raise SystemExit(
                f"{path} belongs to a different experiment. Choose a fresh --root or move that output."
            )
        options = ["--steps", horizon] if horizon else []
        run(
            "evaluate",
            "--checkpoint",
            ckpt,
            "--output",
            path,
            "--device",
            args.device,
            "--start",
            start,
            "--scenarios",
            scenarios,
            "--online",
            online,
            "--mode",
            mode,
            "--actuator-noise",
            noise,
            "--trace",
            "--opponent-checkpoint",
            opponents[0],
            "--opponent-checkpoint",
            opponents[1],
            *options,
        )

    def training_job(tag, path, seed):
        method = tag if tag in METHODS else "riccati"
        signal = tag if tag not in METHODS else "learned"
        rl = tag in ("ppo", "recurrent")
        run(
            "train",
            "--task",
            args.task,
            "--method",
            method,
            "--signal",
            signal,
            "--seed",
            seed,
            "--updates",
            rl_updates if rl else updates,
            "--episodes",
            1 if pilot else (8 if rl else 4),
            "--contexts",
            1 if pilot else 4,
            "--depth",
            depth,
            "--inner",
            args.inner,
            "--lr",
            0.0003 if rl else 0.001,
            "--width",
            16 if pilot else 64,
            "--device",
            args.device,
            "--resume",
            "--output",
            path,
            *steps,
        )

    if args.phase == "train-shard":
        for seed, tag in training_shard(args.rank, args.workers, args.pool_seed):
            dest = pool if seed == args.pool_seed else folder.parent / f"seed-{seed}" / "policies"
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / f".{tag}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                training_job(tag, dest / (tag + ".pt"), seed)
        return

    if args.seed == args.pool_seed:
        raise SystemExit(
            "Choose a P1 seed distinct from the held-out opponent training seed."
        )
    if args.phase in ("pool", "all"):
        pool.mkdir(parents=True, exist_ok=True)
        with (pool / ".train.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for tag, path in zip(("ppo", "recurrent"), opponents):
                training_job(tag, path, args.pool_seed)
    if args.phase in ("train", "all"):
        for tag, path in paths.items():
            training_job(tag, path, args.seed)
    for split in ("validation", "test", "fixed"):
        if args.phase not in ("all", split):
            continue
        if split == "fixed":
            for mode in ("learned", "fixed"):
                evaluate("riccati", mode, split, depth, 0.1)
        else:
            for tag in paths:
                evaluate(
                    tag,
                    tag if tag in ("immediate", "nonrevealing") else "learned",
                    split,
                    4 if pilot else None,
                    0.0,
                )


if __name__ == "__main__":
    main()
