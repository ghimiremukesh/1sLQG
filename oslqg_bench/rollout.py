"""Simultaneous moves with both controls observed after the joint step."""

from time import perf_counter_ns

import numpy as np
import torch

from .full_horizon import FullHorizonPlanner
from .learning import Learners, with_advantages
from .planners import observable_actions, public_reply, update_belief


def observe_command(prior, candidates, probabilities, command):
    matches = np.all(candidates == command, axis=1)
    likelihood = probabilities[:, matches].sum(axis=1)
    with np.errstate(divide="ignore"):
        return update_belief(prior, np.log(likelihood)), np.flatnonzero(matches)


def scenario(seed):
    # Independent streams make the scenario invariant to planner, player and run order.
    context, spawn, first, second = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    ]
    p = context.choice([0.25, 0.5, 0.75])
    prior = np.array([p, 1 - p])
    return (
        int(spawn.integers(2**31)),
        prior,
        int(context.choice(2, p=prior)),
        first,
        second,
    )


def physical_metrics(task, kind, states, controls, responses, info):
    final = states[-1]
    target = task.targets[kind]
    if task.family in ("navigation", "flight"):
        d = task.nu
        pos = final[:d]
        opp = final[2 * d : 3 * d]
        return {
            "goal_error_m": float(np.linalg.norm(pos - target)),
            "opponent_goal_error_m": float(np.linalg.norm(opp - target)),
            "separation_m": float(np.linalg.norm(pos - opp)),
        }
    if task.family == "cartpole":
        return {
            "rms_pole_angle_rad": float(np.sqrt(np.mean(states[1:, 2] ** 2))),
            "control_effort_N2s": float(task.dt * np.sum((6 * controls) ** 2)),
            "disturbance_effort_N2s": float(task.dt * np.sum((1.5 * responses) ** 2)),
        }
    return {
        "position_error_m": float(np.linalg.norm(final[:3] - target[:3])),
        "yaw_error_rad": float(abs(np.angle(np.exp(1j * (final[3] - target[3]))))),
        "grasp_retained": float(all(row["both_grasped"] for row in info)),
        "final_roll_rad": info[-1]["roll"],
        "final_pitch_rad": info[-1]["pitch"],
    }


def rollout(
    task,
    engine,
    model,
    opponent,
    seed,
    steps,
    mode="learned",
    online=0,
    collect=False,
    trace=False,
    actuator_noise=0.0,
):
    compact = isinstance(model, FullHorizonPlanner)
    if compact and (
        steps > model.depth or online
        or mode not in ("learned", "fixed", "immediate", "nonrevealing")
    ):
        raise ValueError("Unsupported full-horizon duration, refinement or execution mode.")
    if mode == "fixed" and steps > model.depth:
        raise ValueError("The fixed-tree horizon must cover the entire episode.")
    reset_seed, prior, kind, rng_p1, rng_p2 = scenario(seed)
    noise_rng = np.random.default_rng([seed, 3101])
    state = engine.reset(reset_seed, kind)
    initial = prior.copy()
    states = [state.copy()]
    beliefs = [prior.tolist()]
    previous = np.zeros(2 * task.nu)
    costs = []
    controls = []
    responses = []
    infos = []
    lats = []
    rec1 = []
    rec2 = []
    cached = None
    node = 0
    neural = isinstance(model, Learners)
    h1 = np.zeros(model.p1.width, np.float32) if neural else None
    h2 = np.zeros(opponent.width, np.float32) if not isinstance(opponent, str) else None
    device = next(model.parameters()).device
    for k in range(steps):
        remaining = (steps - k) / steps
        # Both policies act from the same public history. Commit P2's control
        # before sampling P1 so this step's command and posterior cannot leak.
        if isinstance(opponent, str):
            v = public_reply(task, opponent, state, prior, previous[:task.nu], rng_p2)
        else:
            x2 = opponent.features(
                state, previous, remaining, initial if opponent.recurrent else prior
            )
            v, h2, record = opponent.act(x2, h2, 0, rng_p2)
            if collect:
                rec2.append(record)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter_ns()
        if neural:
            x1 = model.p1.features(
                state, previous, remaining, initial if model.p1.recurrent else prior
            )
            u, new_h, record = model.p1.act(x1, h1, kind, rng_p1)
            posterior = model.p1.posterior(prior, x1, h1, u)
            h1 = new_h
            if collect:
                rec1.append(record)
        else:
            with torch.no_grad():
                if compact:
                    if cached is None:
                        cached = model.strengths()
                    h = steps - k
                    strength = cached[h - 1]
                    if mode == "immediate" and k == 0:
                        strength = 1.0
                    elif mode == "nonrevealing":
                        strength = 0.0
                    raw_tensor, probs = model.commands(
                        cached.new_tensor(state), cached.new_tensor(prior), h, strength
                    )
                    raw, alpha = raw_tensor.cpu().numpy(), probs.cpu().numpy()
                elif mode != "fixed" or cached is None:
                    constraint = (
                        "learned"
                        if mode == "fixed" or (mode == "immediate" and k > 0)
                        else mode
                    )
                    _, cached = model.objective(
                        state,
                        prior,
                        min(model.depth, steps - k),
                        mode=constraint,
                        want_plan=True,
                        online=online,
                    )
                if not compact:
                    level, idx = (k, node) if mode == "fixed" else (0, 0)
                    raw, alpha = cached.choices(level, idx, model.game.A.new_tensor(state))
            candidates = observable_actions(raw)
            weights = alpha[kind].astype(float)
            u = candidates[rng_p1.choice(2, p=weights / weights.sum())].copy()
            posterior, observed_indices = observe_command(prior, candidates, alpha, u)
            if mode == "fixed" and not compact:
                node = 2 * node + int(observed_indices.item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        lats.append((perf_counter_ns() - start) * 1e-6)
        applied_v = (
            np.clip(v + noise_rng.normal(0, actuator_noise, size=task.nu), -1, 1)
            if actuator_noise
            else v
        )
        state, done, info = engine.advance(u, applied_v)
        terminal = done or k + 1 == steps
        costs.append(task.cost(state, u, v, kind, terminal))
        prior = posterior
        previous = np.r_[u, v]
        controls.append(u)
        responses.append(v)
        infos.append(info)
        states.append(state.copy())
        beliefs.append(prior.tolist())
        if terminal:
            break
    metrics = physical_metrics(
        task,
        kind,
        np.asarray(states),
        np.asarray(controls),
        np.asarray(responses),
        infos,
    )
    result = {
        "scenario": seed,
        "reset_seed": reset_seed,
        "prior": initial.tolist(),
        "type": kind,
        "cost": sum(costs),
        "latency_ms": lats,
        "decisions": len(costs),
        "native_terminated": bool(done),
        "first_posterior": beliefs[1],
        "metrics": metrics,
    }
    if trace:
        result["trace"] = {
            "state": np.asarray(states).tolist(),
            "p1": np.asarray(controls).tolist(),
            "p2": np.asarray(responses).tolist(),
            "belief": beliefs,
            "stage_cost": costs,
        }
    data = (
        (with_advantages(rec1, costs, 1), with_advantages(rec2, costs, 2))
        if collect
        else None
    )
    return result, data
