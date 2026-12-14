import numpy as np
import pytest
import torch

from experiments.flight_train import advance, draw, initialize, save, train
from oslqg_bench.lq.flight_history import lifted


def step(state):
    signals, model, opt, k = state
    resets, x, m = draw(signals, model, k)
    from experiments.landing_full import state as initial

    for i, seed in enumerate(resets):
        np.testing.assert_array_equal(lifted(x[i]), lifted(initial(seed).numpy()))
    torch.testing.assert_close(m.sum((1, 2)), torch.ones(2, dtype=torch.float64))
    costs = np.random.default_rng(k).normal(size=m.shape)
    return advance(model, opt, m, [(a, {}) for a in costs])


def test_exact_resumption(tmp_path):
    s, model, opt, k = initialize(tmp_path, 2)
    row = step((s, model, opt, k))
    save(tmp_path, s, 1, model, opt, row)
    direct = step((s, model, opt, 1))
    state = initialize(tmp_path, 2)
    assert state[-1] == 1
    assert step(state) == direct
    for x, y in zip(model.parameters(), state[1].parameters(), strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    (tmp_path / "step-2-0.pt").unlink()
    with pytest.raises(ValueError, match="Missing"):
        initialize(tmp_path, 2)


def test_replay_failure_prevents_update(tmp_path, monkeypatch):
    state = initialize(tmp_path, 2)

    def trial(seed, reset, public, m, worker, replayers, chunk):
        if worker == 1:
            raise ArithmeticError("failed replay")
        return np.zeros_like(m), {}

    monkeypatch.setattr("experiments.flight_train.sample", trial)
    with pytest.raises(ArithmeticError, match="failed replay"):
        train(tmp_path, state, 1, [0, 1], None, 8)
    assert not state[2].state
    assert not (tmp_path / "step-2-1.pt").exists()


def test_linear_panel_resume(tmp_path):
    from types import SimpleNamespace

    from experiments.flight_panel import run

    initialize(tmp_path, 2)
    panel = tmp_path / "panel"
    args = SimpleNamespace(
        output=panel, folder=tmp_path, method="box", device=None, steps=[0], seeds=[2]
    )
    run(args)
    saved = sorted(panel.glob("*.pt"))
    assert len(saved) == 12
    run(args)
    obj = torch.load(saved[0], weights_only=True)
    assert torch.isfinite(obj["gradient"]).all()
    assert obj["row"]["residual"] <= 1e-11
    obj["sha256"] = "other"
    torch.save(obj, saved[0])
    with pytest.raises(ValueError, match="changed"):
        run(args)


def test_checkpoint_to_simultaneous_policy(tmp_path):
    from experiments.flight_frozen import freeze
    from experiments.flight_train import tree
    from experiments.landing_full import state as initial
    from oslqg_bench.lq.flight_box import FlightBox

    signals, model, _, _ = initialize(tmp_path, 2)
    reset = 913
    x = initial(reset)
    p = torch.tensor([0.25, 0.75], dtype=x.dtype)
    m = signals.masses(model(x[None], p[None])[0], p).detach().numpy()
    t = tree(2)
    for method, limit in [("lq", np.inf), ("box", 1.0)]:
        f = freeze(tmp_path, method, 2, 0, reset, 0.25)
        assert f.law.tree.simultaneous
        np.testing.assert_array_equal(f.law.mass, m)
        v = f.law.tree.vid
        assert len(set(v[t.levels[0]])) == 1
        ref = FlightBox(t).solve(x.numpy(), m, limit=limit)
        np.testing.assert_allclose(
            f.policy(x.numpy(), (), ()), ref.u[t.levels[0]], rtol=0, atol=1e-10
        )
    with pytest.raises(ValueError, match="prior"):
        freeze(tmp_path, "lq", 2, 0, reset, np.nan)
    with pytest.raises(ValueError, match="method"):
        freeze(tmp_path, "unrecognized", 2, 0, reset, 0.5)
    path = tmp_path / "step-2-0.pt"
    data = torch.load(path, weights_only=True)
    data["model"]["center"][0] = float("nan")
    torch.save(data, path)
    with pytest.raises(ValueError, match="Nonfinite"):
        freeze(tmp_path, "native", 2, 0, reset, 0.5)


def test_last_retry_uses_original_law_and_checks(monkeypatch):
    from types import SimpleNamespace

    import experiments.flight_train as trainer

    t = trainer.tree(2)
    m = np.full((len(t.paths), 2), 0.5 / len(t.paths))
    attempts = []
    seen = []

    def attempt(tree, start, mass, **options):
        assert tree is t and mass is m
        attempts.append(
            (
                options["proximal"],
                options["repeated"],
                options["budget"],
                options["resolve"],
                options["memory"],
            )
        )
        if len(attempts) < len(trainer.SEARCH):
            raise ArithmeticError("stalled")
        return SimpleNamespace(rollout=start), ()

    def check(tree, q, guards):
        seen.append(q)
        return SimpleNamespace(margin=1.0, residual=0.0)

    monkeypatch.setattr(trainer, "solve_active", attempt)
    monkeypatch.setattr(trainer, "check_trajectory", check)
    r, info = trainer.solve(2, np.zeros(12), m, None)
    assert attempts == list(trainer.SEARCH)
    assert attempts[9] == (3.0, True, 600, False, 6)
    assert attempts[-1] == (2.0, True, 900, False, 3)
    assert len(seen) == 1 and seen[0].rollout is r
    assert info["retries"] == ["stalled"] * (len(attempts) - 1)


@pytest.mark.parametrize("success", [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, None])
def test_parallel_attempts_preserve_serial_priority(monkeypatch, success):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import experiments.flight_train as trainer

    event = Event()

    def evaluate(seed, public, m, device, guarded, search, game):
        assert game == "flight-bullet"
        i = trainer.SEARCH.index(search)
        if i == 1 and success == 1:
            assert event.wait(timeout=3)
        if i == 2:
            event.set()
        if success is None or i < success:
            return None, str(i)
        return i, {"inner_s": 0.01}

    monkeypatch.setattr(trainer, "single_search", evaluate)
    with ThreadPoolExecutor(max_workers=2) as pool:
        args = (pool, 1, None, None, 0, True, "flight-bullet")
        if success is None:
            with pytest.raises(ArithmeticError, match="All searches failed"):
                trainer.ordered_search(*args)
        else:
            value, row = trainer.ordered_search(*args)
            assert success == value
            assert row["retries"] == list(map(str, range(success)))


def test_panel_audit_checks_identity_and_coverage(tmp_path):
    from types import SimpleNamespace

    from experiments.flight_convergence import audit
    from experiments.flight_panel import run

    initialize(tmp_path, 2)
    panel = tmp_path / "panel"
    run(
        SimpleNamespace(
            output=panel,
            folder=tmp_path,
            method="lq",
            device=None,
            steps=[0],
            seeds=[2],
        )
    )
    args = (tmp_path, [panel], "lq", [2], [0])
    (row,) = audit(*args)
    assert row["observations"] == 12
    assert row["mean_seed_gradient_norm"] > 0
    path = next(panel.glob("*.pt"))
    case = torch.load(path, weights_only=True)
    case["row"]["reset"] = -1
    torch.save(case, path)
    with pytest.raises(ValueError, match="Mismatched"):
        list(audit(*args))
    path.unlink()
    with pytest.raises(FileNotFoundError):
        list(audit(*args))


def test_landing_checkpoint_is_not_interchangeable(tmp_path):
    from experiments.flight_frozen import freeze
    from experiments.flight_train import tree

    initialize(tmp_path, 2, "flight-landing")
    with pytest.raises(ValueError, match="game mismatch"):
        initialize(tmp_path, 2)
    assert tree(2).task.name == "flight-bullet"
    for method in ["lq", "box"]:
        f = freeze(tmp_path, method, 2, 0, 933, 0.25)
        task = f.law.tree.task
        assert task.name == "flight-landing"
        assert not np.array_equal(task.Q[0], task.Q[1])


@pytest.mark.parametrize("game", ["flight-bullet", "flight-landing"])
def test_score_probes_require_a_valid_controller(game):
    from experiments.flight_compare import _score_only

    for message in (
        "Conditional command and acceleration limits coincide",
        "Only a fixed-state flight action is verified",
        "No free-flight derivative at contact",
    ):
        assert _score_only(ArithmeticError(message), game)
    for message in (
        "Invalid or ambiguous one-sided derivatives",
        "Singular switch system",
        "Unverified free-flight state reconstruction",
        "Invalid gradient",
    ):
        assert not _score_only(ArithmeticError(message), game)
