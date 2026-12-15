"""Shared routines for training the two linear planners in the PyBullet comparison."""

import hashlib
import io
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from oslqg_bench.engines import flight_starts
from oslqg_bench.lq.binary_signals import BinarySignals
from oslqg_bench.lq.flight_history import FlightHistory
from oslqg_bench.tasks import make_task


def state(spawn):
    return torch.tensor(
        np.c_[flight_starts(spawn), np.zeros((2, 3))].flatten(), dtype=torch.float64
    )


class FlightSignals(nn.Module):
    def __init__(self, count, bias):
        super().__init__()
        self.register_buffer(
            "center",
            torch.tensor([-0.32, -0.55, 0.75, 0.32, -0.55, 0.75], dtype=torch.float64),
        )
        self.layers = nn.Sequential(
            nn.Linear(8, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 2 * count),
        )
        with torch.no_grad():
            self.layers[-1].bias.add_(bias)

    def forward(self, x, p):
        position = torch.cat([x[:, :3], x[:, 6:9]], 1)
        features = torch.cat([(position - self.center) / 0.04, p], 1)
        z = self.layers(features).reshape(len(x), -1, 2)
        return torch.stack([z, -z], -1) * 0.5


def batch(seed, i):
    rng = np.random.default_rng([seed, i, 9807])
    x, p = [], []
    for _ in range(16):
        x.append(state(int(rng.integers(2**31))))
        p0 = rng.choice([0.25, 0.5, 0.75])
        p.append([p0, 1 - p0])
    return torch.stack(x), torch.tensor(p, dtype=torch.float64)


def tree(seed, game="flight-bullet"):
    return _tree(seed, game)


@lru_cache(None)
def _tree(seed, game):
    signals = BinarySignals(30, seed, 0.03)
    return FlightHistory(make_task(game), signals.paths)


def draw(signals, model, k):
    x, p = batch(signals.seed, k)
    rng = np.random.default_rng([signals.seed, k, 9807])
    resets = []
    for prior in p[:2]:
        resets.append(int(rng.integers(2**31)))
        if rng.choice([0.25, 0.5, 0.75]) != prior[0].item():
            raise ArithmeticError("Inconsistent prior")
    masses = torch.stack(
        [
            signals.masses(z, prior)
            for z, prior in zip(model(x[:2], p[:2]), p[:2], strict=True)
        ]
    )
    return resets, x[:2].numpy(), masses


def save(directory, signals, k, model, opt, record):
    path = directory / f"step-{signals.seed}-{k}.pt"
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "seed": signals.seed,
            "game": signals.game,
            "step": k,
            "paths": signals.paths,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "record": record,
        },
        tmp,
    )
    tmp.replace(path)


def initialize(directory, seed, game="flight-bullet"):
    torch.manual_seed(seed)
    signals = BinarySignals(30, seed, 0.03)
    signals.game = game
    model = FlightSignals(len(signals.histories), 3.0).double()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    found = sorted(
        int(p.stem.split("-")[-1]) for p in directory.glob(f"step-{seed}-*.pt")
    )
    if not found:
        save(directory, signals, 0, model, opt, {})
        return signals, model, opt, 0
    k = found[-1]
    if found != list(range(k + 1)):
        raise ValueError("Missing intermediate checkpoint")
    state = torch.load(directory / f"step-{seed}-{k}.pt", weights_only=True)
    if state.get("game", "flight-bullet") != game:
        raise ValueError("Checkpoint game mismatch")
    if (state["seed"], state["step"], state["paths"]) != (seed, k, signals.paths):
        raise ValueError("Checkpoint mismatch")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    if k and any(int(opt.state[v]["step"]) != k for v in model.parameters()):
        raise ValueError("Inconsistent Adam state")
    return signals, model, opt, k


def advance(model, opt, masses, results):
    paths = torch.from_numpy(np.stack([r[0] for r in results]))
    loss = (masses * paths).sum() / len(results)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    return loss.item(), norm.item()


def load(folder, method, seed, step):
    path = folder / f"step-{seed}-{step}.pt"
    if method not in ("lq", "box") or min(seed, step) < 0:
        raise ValueError("Invalid method, seed or step")
    raw = path.read_bytes()
    data = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    signals = BinarySignals(30, seed, 0.03)
    signals.game = data.get("game", "flight-bullet")
    if signals.game not in ("flight-bullet", "flight-landing"):
        raise ValueError("Invalid game")
    if (data["seed"], data["step"], data["paths"]) != (seed, step, signals.paths):
        raise ValueError("Checkpoint mismatch")
    if step and data["record"].get("method", "native") != method:
        raise ValueError("Incorrect method")
    model = FlightSignals(len(signals.histories), 3.0).double()
    model.load_state_dict(data["model"])
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("Nonfinite checkpoint")
    return signals, model.eval(), hashlib.sha256(raw).hexdigest()
