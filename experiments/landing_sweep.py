"""Screen solver configurations, lock the selection and run fresh confirmation seeds."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GRID = [(scale, 32, m, m) for scale in [3, 14, 64] for m in [0.1, 1, 3]]
GRID += [(scale, w, 1, 1) for scale in [3, 14, 64] for w in [16, 64]]
GRID += [(14, 128, 1, 1), (14, 32, 0.1, 1), (14, 32, 1, 0.1)]
ARMS = ("full", "sample")
SCREEN = (10, 11)
TEST = tuple(range(20, 25))


def fit(game, folder, arm, seed, config, screen):
    folder.parent.mkdir(exist_ok=True, parents=True)
    if (folder / "train.json").is_file():
        return
    if arm == "tree":
        cmd = [
            sys.executable,
            "-m",
            "experiments.cams_tree",
            game,
            folder,
            "--seed",
            str(seed),
        ]
    else:
        scale, width, p, q = GRID[config]
        cmd = [
            os.environ["J"],
            "-m",
            "experiments.cams_train",
            game,
            folder,
            "--seed",
            str(seed),
            "--scale",
            str(scale),
            "--width",
            str(width),
            "--lr1",
            str(0.003 * p),
            "--lr2",
            str(0.01 * q),
            "--samples",
            "256" if arm == "sample" else "0",
        ]
        cmd += ["--steps", "512"] if screen else ["--times", "1", "5", "10", "15", "20"]
    with folder.with_suffix(".log").open("w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(folder.name, flush=True)


def screen(game, root, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                fit,
                game,
                root / "screen" / f"{arm}-{index}-{seed}",
                arm,
                seed,
                index,
                True,
            )
            for index in range(len(GRID))
            for arm in ARMS
            for seed in SCREEN
        ]
        for f in futures:
            f.result()


def select_table(game, root):
    import torch

    from .cams_score import read
    from .landing_nominal import evaluate

    torch.set_num_threads(1)
    g = read(game)
    choice = {}
    for arm in ARMS:
        values = []
        for i in range(len(GRID)):
            group = []
            for s in SCREEN:
                f = root / "screen" / f"{arm}-{i}-{s}"
                if not (f / "nominal.json").exists():
                    evaluate(f, g)
                score = json.loads((f / "nominal.json").read_text())
                group.append(score.get("upper", float("inf")))
            values.append(sum(group) / len(group))
        choice[arm] = min(range(len(values)), key=values.__getitem__)
    path = root / "table-selection.json"
    if path.exists() and json.loads(path.read_text()) != choice:
        raise ValueError("Changed table selection")
    path.write_text(json.dumps(choice, indent=2) + "\n")
    return choice


def confirm(game, root):
    selection = json.loads((root / "selection.json").read_text())
    table = select_table(game, root)
    arms = ["tree", *ARMS] + [
        arm + "-table" for arm in ARMS if table[arm] != selection[arm]
    ]
    for seed in TEST:
        i = seed % len(arms)
        for name in arms[i:] + arms[:i]:
            arm = name.split("-")[0]
            cfg = table[arm] if name.endswith("-table") else selection.get(arm)
            fit(game, root / "test" / f"{name}-{seed}", arm, seed, cfg, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("game", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=["screen", "confirm"])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.phase == "screen":
        screen(args.game, args.root, args.workers)
    else:
        confirm(args.game, args.root)
