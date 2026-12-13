import numpy as np
import pytest
import torch

from oslqg_bench.planners import TreePlanner, observable_actions
from oslqg_bench.rollout import observe_command, rollout
from oslqg_bench.report import paired, score
from oslqg_bench.tasks import NAMES, make_task


@pytest.mark.parametrize("name", NAMES)
def test_numerical_tree_converges_to_riccati(name):
    torch.set_num_threads(1)
    task = make_task(name)
    models = []
    for method in ("riccati", "extragradient"):
        torch.manual_seed(12)
        models.append(TreePlanner(task, method, 3, 12, "cpu", 120))
    state = np.linspace(-0.2, 0.4, task.nx)
    with torch.no_grad():
        (exact, a), (estimate, b) = [
            m.objective(state, [0.4, 0.6], 3, want_plan=True) for m in models
        ]
    torch.testing.assert_close(exact, estimate, atol=5e-4, rtol=2e-4)
    for i in range(3):
        torch.testing.assert_close(a.gains[i], b.gains[i], atol=2e-3, rtol=1e-3)


def test_posterior_depends_only_on_observed_command():
    p = [0.3, 0.7]
    a = np.array([[0.9, 0.1], [0.2, 0.8]])
    same = np.array([[1.0], [1.0]])
    merged, indices = observe_command(p, same, a, same[0])
    np.testing.assert_allclose(merged, p)
    assert len(indices) == 2
    distinct = observable_actions(same)
    post, indices = observe_command(p, distinct, np.eye(2), distinct[1])
    np.testing.assert_array_equal(post, [0, 1])
    assert indices.tolist() == [1]


def test_one_sided_native_navigation_and_fixed_tree():
    pytest.importorskip("mpe2")
    from oslqg_bench.engines import make_engine

    task = make_task("navigation")
    engine = make_engine(task)
    try:
        np.testing.assert_array_equal(engine.reset(33, 0), engine.reset(33, 1))
        model = TreePlanner(task, "riccati", 3, 12, "cpu", 8)
        for mode in ("immediate", "nonrevealing", "fixed"):
            r, _ = rollout(task, engine, model, "myopic", 55, 3, mode, trace=True)
            if mode == "immediate":
                assert r["first_posterior"][r["type"]] == 1
            if mode == "nonrevealing":
                np.testing.assert_allclose(
                    r["trace"]["belief"], [r["prior"]] * 4, atol=2e-7
                )
            assert len(r["latency_ms"]) == 3
        with pytest.raises(ValueError, match="entire episode"):
            rollout(task, engine, model, "passive", 55, 4, "fixed")
    finally:
        engine.close()


def test_paired_scoring_keeps_ties_and_uses_worst_opponent_mean():
    def row(opponent, seed, cost):
        return {
            "opponent": opponent,
            "scenario": seed,
            "reset_seed": seed,
            "type": 0,
            "prior": [0.5, 0.5],
            "cost": cost,
            "latency_ms": [1.0, 2.0],
            "metrics": {"distance": 1.0},
            "native_terminated": False,
        }

    a = [row("p", 1, 3.0), row("p", 2, 1.0), row("q", 1, 4.0), row("q", 2, 0.0)]
    b = [{**r, "cost": r["cost"] + i} for r, i in zip(a, (0, 1, 0, -3))]
    assert score(a)["worst_cost"] == 2.0
    assert paired(a, b) == {
        "win_fraction": 0.25,
        "tie_fraction": 0.5,
        "cost_difference": 0.5,
    }
    with pytest.raises(ValueError, match="Unpaired"):
        paired(a, b[:3])


@pytest.mark.parametrize("opponent", ["myopic", "ppo", "recurrent"])
@pytest.mark.parametrize("task_name,dependency", [
    ("navigation", "mpe2"),
    ("cartpole", "safe_control_gym"),
    ("flight-bullet", "gym_pybullet_drones"),
    ("flight-landing", "gym_pybullet_drones"),
    ("manipulation", "robosuite"),
])
def test_private_goal_cannot_change_simultaneous_first_move(monkeypatch, opponent, task_name, dependency):
    pytest.importorskip(dependency)
    from oslqg_bench import rollout as protocol
    from oslqg_bench.engines import make_engine
    from oslqg_bench.learning import Learners

    task = make_task(task_name)
    engine = make_engine(task)
    model = TreePlanner(task, "riccati", 2, 12, "cpu", 8)
    other = opponent if opponent == "myopic" else Learners(task, opponent, 12, "cpu").p2
    sample = protocol.scenario
    traces = []
    try:
        for goal in (0, 1):
            def scenario(seed):
                reset, _, _, p1_rng, p2_rng = sample(seed)
                return reset, np.array([0.5, 0.5]), goal, p1_rng, p2_rng

            monkeypatch.setattr(protocol, "scenario", scenario)
            result, _ = rollout(task, engine, model, other, 71, 2, "immediate", trace=True)
            traces.append(result["trace"])
            assert result["first_posterior"][goal] == 1
    finally:
        engine.close()
    np.testing.assert_equal(traces[0]["state"][0], traces[1]["state"][0])
    assert traces[0]["p1"][0] != traces[1]["p1"][0]
    np.testing.assert_equal(traces[0]["p2"][0], traces[1]["p2"][0])


def test_homing_opponent_pools_indistinguishable_public_histories():
    from types import SimpleNamespace
    from oslqg_bench.lq.tree.belief_tree import build_belief_tree
    from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer
    from oslqg_bench.lq.tree.rollout import PublicTreeHistory

    index = FullIaryTreeIndexer(I=2, K=2)
    alpha = torch.eye(2).expand(2, index.max_nodes_per_depth, 2, 2)
    tree = build_belief_tree(alpha, torch.tensor([0.25, 0.75]), index)
    zeros = [torch.zeros(1, 2, 1, 1), torch.zeros(2, 2, 1, 1)]
    sol = SimpleNamespace(
        K_u=zeros, K_v=zeros,
        kappa_u=[torch.zeros(1, 2, 1), torch.tensor([[[1.], [1.]], [[-1.], [-1.]]])],
        kappa_v=[torch.tensor([[[0.], [1.]]]), torch.tensor([[[2.], [2.]], [[6.], [6.]]])],
    )
    for branch in (0, 1):
        public = PublicTreeHistory(tree)
        x = torch.zeros(1)
        torch.testing.assert_close(public.controls(0, x, sol), torch.tensor([0.75]))
        _, belief = public.observe(0, 0, branch)
        torch.testing.assert_close(belief, torch.tensor([0.25, 0.75]))
        torch.testing.assert_close(public.controls(1, x, sol), torch.tensor([5.0]))
        _, belief = public.observe(1, branch, branch)
        torch.testing.assert_close(belief, torch.eye(2)[branch])


@pytest.mark.parametrize("numerical_latency,eligible", [(2.0, True), (60.0, False)])
def test_matched_cost_speedup_requires_both_methods_within_budget(tmp_path, numerical_latency, eligible):
    import json
    from types import SimpleNamespace
    from oslqg_bench.report import summarize

    files = []
    for method, latency in (("riccati", 1.0), ("extragradient", numerical_latency)):
        doc = {
            "config": {"task": "navigation", "seed": 0, "method": method},
            "mode": "learned", "updates": 1, "online": 0,
            "timing": "simultaneous", "start": 10, "scenarios": 1, "steps": 2,
            "hardware": {"device": "cpu"}, "opponents": {"passive": None},
            "episodes": [{
                "opponent": "passive", "scenario": 10, "reset_seed": 10,
                "type": 0, "prior": [0.5, 0.5], "cost": 1.0,
                "latency_ms": [latency, latency], "metrics": {},
                "native_terminated": False,
            }],
        }
        path = tmp_path / f"{method}.json"
        path.write_text(json.dumps(doc))
        files.append(str(path))
    output = tmp_path / "summary.json"
    summarize(SimpleNamespace(files=files, budget_ms=50, cost_tolerance=0.01, output=output))
    comparison = json.loads(output.read_text())["paired_riccati_vs"]["navigation"]["extragradient"]
    assert comparison["cost_matched"]
    assert comparison["both_within_budget"] is eligible
    assert ("p95_speedup_numerical_over_riccati" in comparison) is eligible


@pytest.mark.parametrize("kind,weights", [(0, [1, 20, 1]), (1, [20, 1, 1])])
def test_flight_payoffs_share_plant_and_effort(kind, weights):
    coupled = make_task("flight-bullet")
    landing = make_task("flight-landing")
    for field in ("A", "B1", "B2", "R", "S", "targets", "steps", "dt"):
        np.testing.assert_array_equal(getattr(landing, field), getattr(coupled, field))
    x = np.linspace(-0.45, 0.95, 12)
    u, v = x[3:6], x[9:12]
    target = landing.targets[kind]
    p, q = x[:3], x[6:9]
    effort = 0.05 * (0.18 * (u @ u) - 0.6 * (v @ v))
    assert landing.cost(x, u, v, kind, False) == pytest.approx(effort)
    assert landing.cost(x, u, v, kind, True) == pytest.approx(
        effort + weights @ ((p - target) ** 2 - (q - target) ** 2)
    )
    assert coupled.cost(x, u, v, kind, True) == pytest.approx(
        effort + sum((p - target) ** 2) - 0.35 * sum((p - q) ** 2)
    )


def test_optional_flight_results_do_not_change_primary_scores(tmp_path):
    import json
    from types import SimpleNamespace
    from oslqg_bench.report import summarize
    from oslqg_bench.tasks import PRIMARY_TASKS

    files = []
    for task in NAMES:
        for tag in ("riccati", "immediate", "cams"):
            cost = 0 if tag == "riccati" else (1 if task in PRIMARY_TASKS else -1)
            doc = {
                "config": {"task": task, "seed": 0,
                           "method": "cams" if tag == "cams" else "riccati"},
                "mode": "immediate" if tag == "immediate" else "learned",
                "updates": 1, "online": 0, "timing": "simultaneous",
                "start": 10, "scenarios": 1, "steps": 2,
                "hardware": {"device": "cpu"}, "opponents": {"passive": None},
                "episodes": [{
                    "opponent": "passive", "scenario": 10, "reset_seed": 10,
                    "type": 0, "prior": [0.5, 0.5], "cost": cost,
                    "latency_ms": [1.0, 2.0], "metrics": {}, "native_terminated": False,
                }],
            }
            path = tmp_path / f"{task}-{tag}.json"
            path.write_text(json.dumps(doc))
            files.append(path)
    output = tmp_path / "summary.json"
    for sample in (files[:3 * len(PRIMARY_TASKS)], files):
        summarize(SimpleNamespace(files=sample, budget_ms=50, cost_tolerance=0.01, output=output))
        result = json.loads(output.read_text())
        assert result["families_won"] == 4
        assert result["equal_family_immediate_revelation"]["win_fraction"]["mean"] == 1
    assert result["paired_riccati_vs"]["flight-landing"]["immediate"]["win_fraction"]["mean"] == 0

    for path in files:
        doc = json.loads(path.read_text())
        if doc["config"]["task"] == "navigation":
            doc["hardware"]["cpu"] = "historical CPU"
            path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="same evaluation hardware"):
        summarize(SimpleNamespace(files=files, budget_ms=50, cost_tolerance=0.01, output=output))
