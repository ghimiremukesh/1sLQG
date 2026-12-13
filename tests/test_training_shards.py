"""The cluster must train exactly the policies in the sequential protocol."""

import sys

import pytest

from experiments import run


@pytest.mark.parametrize("workers", [1, 2, 8, 12, 13, 16, 17, 24])
@pytest.mark.parametrize("task", ["manipulation", "flight-bullet", "flight-landing"])
def test_same_training_commands(tmp_path, monkeypatch, workers, task):
    commands = []
    monkeypatch.setattr(run, "run", lambda *args: commands.append(tuple(map(str, args))))

    def collect(*args):
        monkeypatch.setattr(
            sys, "argv",
            ["run.py", "--root", str(tmp_path), "--task", task, "--profile", "paper", *args],
        )
        run.main()

    collect("--phase", "pool")
    for seed in range(5):
        collect("--phase", "train", "--seed", str(seed))
    regular = sorted(commands)
    commands.clear()
    for rank in range(workers):
        collect("--phase", "train-shard", "--rank", str(rank), "--workers", str(workers))
    assert len(set(commands)) == len(commands) == 37
    assert sorted(commands) == regular


def test_invalid_training_shards():
    for rank, workers in [(-1, 16), (16, 16), (0, 0)]:
        with pytest.raises(ValueError):
            run.training_shard(rank, workers)
    with pytest.raises(ValueError):
        run.training_shard(0, 16, pool_seed=1)
