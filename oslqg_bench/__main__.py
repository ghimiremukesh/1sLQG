"""Command-line entry point for the simulator suite."""

import argparse

import torch

from .experiment import BASE_OPPONENTS, METHODS, evaluate, train
from .tasks import NAMES


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train", help="fit policies using native simulator states")
    t.set_defaults(run=train)
    t.add_argument("--task", choices=NAMES, required=True)
    t.add_argument("--method", choices=METHODS, required=True)
    t.add_argument("--seed", type=nonnegative, default=0)
    t.add_argument("--updates", type=positive, default=200)
    t.add_argument(
        "--episodes",
        type=positive,
        default=4,
        help="episodes per planner update or PPO role update",
    )
    t.add_argument(
        "--contexts",
        type=positive,
        default=4,
        help="planner contexts per exploration episode",
    )
    t.add_argument(
        "--depth", type=positive, metavar="H",
        help="dense window (1-8). Omit or pass the full task length for Riccati "
             "on navigation, coupled flight or manipulation.",
    )
    t.add_argument(
        "--inner",
        type=positive,
        default=16,
        help="extragradient steps per local saddle",
    )
    t.add_argument("--width", type=positive, default=64)
    t.add_argument("--lr", type=float, help="default 0.02 for compact Riccati, 0.001 otherwise")
    t.add_argument(
        "--unit-state", action="store_true",
        help="train on unit directions and condition signaling on direction (CartPole LQ planners only)",
    )
    t.add_argument(
        "--align-horizon", action="store_true",
        help="index signaling heads by decisions remaining",
    )
    t.add_argument(
        "--backward-stage-updates", type=nonnegative, default=0,
        help="unfreeze one more signaling level from the end every N updates (0 disables)",
    )
    t.add_argument("--resume", action="store_true")
    t.add_argument(
        "--signal", choices=("learned", "immediate", "nonrevealing"), default="learned"
    )
    e = commands.add_parser(
        "evaluate", help="score a saved policy against common opponents"
    )
    e.set_defaults(run=evaluate)
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--scenarios", type=positive, default=100)
    e.add_argument("--start", type=nonnegative, default=1000000)
    e.add_argument(
        "--online",
        type=nonnegative,
        default=0,
        help="public refinement steps per decision for planners",
    )
    e.add_argument(
        "--opponents", nargs="+", choices=BASE_OPPONENTS, default=list(BASE_OPPONENTS)
    )
    e.add_argument(
        "--opponent-checkpoint",
        action="append",
        default=[],
        help="add a saved PPO or recurrent maximizer to the common pool",
    )
    e.add_argument(
        "--actuator-noise",
        type=float,
        default=0.0,
        help="Gaussian execution noise on P2 after its public command",
    )
    e.add_argument("--mode", choices=("learned", "immediate", "nonrevealing", "fixed", "guarded"))
    e.add_argument("--trace", action="store_true")
    e.add_argument("--replace", action="store_true")
    e.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True)
    for cmd in (t, e):
        cmd.add_argument(
            "--device", default="cpu", help="policy device, e.g. cpu or cuda:0"
        )
        cmd.add_argument(
            "--steps",
            type=positive,
            help="episode limit (defaults to the task or checkpoint horizon)",
        )
        cmd.add_argument("--threads", type=positive, default=1)
        cmd.add_argument("--output", required=True)
    from .report import plot, summarize

    s = commands.add_parser(
        "summarize", help="aggregate paired evaluations across training seeds"
    )
    s.add_argument("files", nargs="+")
    s.add_argument("--output", required=True)
    s.add_argument("--budget-ms", type=float, required=True)
    s.add_argument("--cost-tolerance", type=float, required=True)
    s.set_defaults(run=summarize)
    g = commands.add_parser("plot", help="plot a saved spectator trace")
    g.add_argument("file")
    g.add_argument("--opponent", default="myopic")
    g.add_argument("--output", required=True)
    g.set_defaults(run=plot)
    from .replay import replay

    r = commands.add_parser(
        "replay", help="render the recorded simulator episode as a GIF"
    )
    r.add_argument("file")
    r.add_argument("--opponent", default="myopic")
    r.add_argument("--output", required=True)
    r.set_defaults(run=replay)
    args = p.parse_args()
    torch.set_num_threads(getattr(args, "threads", 1))
    args.run(args)


if __name__ == "__main__":
    main()
