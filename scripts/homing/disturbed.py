"""Replay private-weight homing with paired disturbances."""

import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from oslqg_bench.lq.config.base_config import GameConfig, project_relative
from oslqg_bench.lq.core.action_spaces import BoxActionSpace
from oslqg_bench.lq.games.hexner_mod_game import HexnerModGame, HexnerModParams
import oslqg_bench.lq.outer_opt.amortized_alpha as amortized_alpha_mod
from oslqg_bench.lq.outer_opt.amortized_alpha import (
    AmortizedAlphaConfig,
    AmortizedAlphaParam,
    primal_objective_from_alpha,
)
from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer
from oslqg_bench.lq.tree.rollout import rollout_trajectory
from oslqg_bench.lq.viz.visualization_mod import (
    plot_hexner_mod_context,
    plot_hexner_mod_trajectory,
)

# compile objective for faster resolve
# @torch._dynamo.dont_skip_tracing()
# def apply_compile(fn):
#     return fn

# primal_objective_from_alpha = apply_compile(primal_objective_from_alpha)

# Runtime config

device = torch.device("cpu")
# CHECKPOINT_PATH = project_relative("runs/hexner_mod_amortized/latest.pt")
CHECKPOINT_PATH = project_relative("runs/hexner_mod_amortized_long/latest.pt")

print(f"Checkpoint: {CHECKPOINT_PATH}")


def _resolve_dtype(dtype_obj):
    if isinstance(dtype_obj, torch.dtype):
        return dtype_obj
    if isinstance(dtype_obj, str):
        key = dtype_obj.replace("torch.", "")
        if hasattr(torch, key):
            return getattr(torch, key)
    return torch.float32


def _rebuild_game_config(meta_dict: Dict) -> GameConfig:
    cfg = GameConfig()
    for k, v in meta_dict.items():
        setattr(cfg, k, v)

    if not hasattr(cfg, "dx"):
        cfg.dx = cfg.dx1 + cfg.dx2
    if not hasattr(cfg, "tau") and hasattr(cfg, "T") and hasattr(cfg, "K"):
        cfg.tau = cfg.T / cfg.K

    cfg.device = str(device)
    cfg.device_resolved = device
    cfg.dtype = _resolve_dtype(getattr(cfg, "dtype", torch.float32))
    return cfg


def _parse_tuple_floats(raw):
    if isinstance(raw, (list, tuple)):
        return tuple(float(v) for v in raw)
    return tuple(float(v.strip()) for v in str(raw).split(",") if v.strip())


def _parse_tuple_ints(raw):
    if isinstance(raw, (list, tuple)):
        return tuple(int(v) for v in raw)
    return tuple(int(v.strip()) for v in str(raw).split(",") if v.strip())

payload = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
meta = payload.get("meta", {})
args_ckpt = meta.get("args", {})

if "model_state_dict" not in payload:
    raise RuntimeError(
        "Checkpoint does not contain 'model_state_dict'. "
        "Use a checkpoint produced by train_hexner_mod_amortized.py."
    )

game_cfg = _rebuild_game_config(meta.get("game_config", {}))
indexer = FullIaryTreeIndexer(I=game_cfg.I, K=game_cfg.K)

hidden_dims = _parse_tuple_ints(args_ckpt.get("hidden_dims", "256,256"))
amort_cfg = AmortizedAlphaConfig(
    hidden_dims=hidden_dims,
    activation=str(args_ckpt.get("activation", "silu")),
    dropout=float(args_ckpt.get("dropout", 0.0)),
)

model = AmortizedAlphaParam(
    indexer=indexer,
    dx=game_cfg.dx,
    I=game_cfg.I,
    cfg=amort_cfg,
    dtype=game_cfg.dtype,
    device=device,
)
model.load_state_dict(payload["model_state_dict"])
model.eval()

params = HexnerModParams(
    theta_values=_parse_tuple_floats(args_ckpt.get("theta_values", "-1.0,1.0")),
    target_z=None,
    R1_scale=float(args_ckpt.get("R1_scale", 1.0)),
    R2_scale=float(args_ckpt.get("R2_scale", 0.4)),
    K1_scale=float(args_ckpt.get("K1_scale", 1.0)),
    K2_scale=float(args_ckpt.get("K2_scale", 1.0)),
)

game = HexnerModGame(cfg=game_cfg, params=params, prior=None)
# action_space = BoxActionSpace.from_config(game_cfg)
action_space = None

# if hasattr(amortized_alpha_mod.riccati_backward, "__wrapped__"):
#     amortized_alpha_mod.riccati_backward = amortized_alpha_mod.riccati_backward.__wrapped__

print(
    f"Loaded checkpoint: step={meta.get('step', '?')}, "
    f"train_loss={meta.get('train_loss', '?')}, eval_loss={meta.get('eval_loss', '?')}"
)
print(f"Game: I={game_cfg.I}, K={game_cfg.K}, T={game_cfg.T}, dtype={game_cfg.dtype}")
print(f"Model: hidden_dims={hidden_dims}, activation={amort_cfg.activation}, dropout={amort_cfg.dropout}")

dtype = game_cfg.dtype
base_x0 = game.default_initial_state().to(device=device, dtype=dtype)

def make_x0(
    p1x=-1.0, p1y=0.0, p1vx=0.0, p1vy=0.0,
    p2x=1.0, p2y=0.0, p2vx=0.0, p2vy=0.0,
):
    return torch.tensor(
        [p1x, p1y, p1vx, p1vy, p2x, p2y, p2vx, p2vy],
        device=device,
        dtype=dtype,
    )

x0_center = base_x0.clone()
x0_topright = make_x0(p1x=0.2, p1y=0.6, p2x=1.2, p2y=0.8)

scenarios: List[Dict] = [
    {"name": "S0 balanced_center", "prior": torch.tensor([0.5, 0.5], device=device, dtype=dtype), "x0": x0_center},
    {"name": "S1 rare_type1_center", "prior": torch.tensor([0.9, 0.1], device=device, dtype=dtype), "x0": x0_center},
    {"name": "S2 rare_type1_topright", "prior": torch.tensor([0.9, 0.1], device=device, dtype=dtype), "x0": x0_topright},
    {"name": "S3 common_type1_topright", "prior": torch.tensor([0.1, 0.9], device=device, dtype=dtype), "x0": x0_topright},
]

# Deployment mismatch setting:
# - full observation (no observation noise)
# - stochastic disturbance injected into P2 dynamics at each step
DYN_NOISE_STD = 0.5
DYN_NOISE_MODE = "p2_vel_only"   # one of: "none", "p2_pos_only", "p2_vel_only", "p2_all", "all"
NUM_DYN_TRIALS = globals().get("trial_count", 200)
BASE_DYN_SEED = 123
# Brownian-style scaling: w_t = sigma * sqrt(tau) * xi_t (masked), xi_t ~ N(0, I)
USE_BROWNIAN_SCALING = False

# Control / rollout configuration
SAMPLE_ACTIONS = True  # Sample the trained mixed strategy in scored episodes.

# Online alpha optimization when resolve=True
ONLINE_ALPHA_ITERS = 10
ONLINE_ALPHA_LR = 1e-1
ONLINE_ALPHA_EARLY_STOP = True
ONLINE_ALPHA_MIN_ITERS = 4
ONLINE_ALPHA_PATIENCE = 4
ONLINE_ALPHA_MIN_DELTA = 1e-6

# Optional: include expected stochastic process-noise trace term
# in the online alpha objective:
#   V <- V + trace_factor * sum_t tr(P_{t+1} Sigma_w)
ONLINE_INCLUDE_PROCESS_TRACE = True
ONLINE_PROCESS_NOISE_STD = DYN_NOISE_STD
ONLINE_PROCESS_TRACE_FACTOR = 0.5

print(f"DYN_NOISE_STD={DYN_NOISE_STD}, DYN_NOISE_MODE={DYN_NOISE_MODE}")
print(f"NUM_DYN_TRIALS={NUM_DYN_TRIALS}, BASE_DYN_SEED={BASE_DYN_SEED}")
print(f"USE_BROWNIAN_SCALING={USE_BROWNIAN_SCALING} (noise scales with sqrt(tau))")
print(f"SAMPLE_ACTIONS={SAMPLE_ACTIONS} (P2 uses true state by construction)")
print(
    f"ONLINE_ALPHA_ITERS={ONLINE_ALPHA_ITERS}, ONLINE_ALPHA_LR={ONLINE_ALPHA_LR}, "
    f"early_stop={ONLINE_ALPHA_EARLY_STOP}, min_iters={ONLINE_ALPHA_MIN_ITERS}, "
    f"patience={ONLINE_ALPHA_PATIENCE}, min_delta={ONLINE_ALPHA_MIN_DELTA}"
)
print(
    f"ONLINE_INCLUDE_PROCESS_TRACE={ONLINE_INCLUDE_PROCESS_TRACE}, "
    f"ONLINE_PROCESS_NOISE_STD={ONLINE_PROCESS_NOISE_STD}, "
    f"ONLINE_PROCESS_TRACE_FACTOR={ONLINE_PROCESS_TRACE_FACTOR}"
)
for s in scenarios:
    print(f"  {s['name']}: prior={s['prior'].tolist()}")

from oslqg_bench.lq.tree.rollout import PublicTreeHistory


def make_dynamics_noise_mask(game, mode: str) -> torch.Tensor:
    mode = str(mode).lower()
    mask = torch.zeros(game.dx, device=game.device_resolved, dtype=game.dtype)
    p2_start = int(game.cfg.dx1)
    p2_end = p2_start + int(game.cfg.dx2)

    if mode in ("none", "no_noise"):
        return mask
    if mode == "all":
        return torch.ones_like(mask)
    if mode == "p2_pos_only":
        mask[p2_start : p2_start + 2] = 1.0
        return mask
    if mode == "p2_vel_only":
        mask[p2_start + 2 : p2_start + 4] = 1.0
        return mask
    if mode == "p2_all":
        mask[p2_start:p2_end] = 1.0
        return mask
    raise ValueError(f"Unknown DYN_NOISE_MODE={mode}")


def apply_dynamics_noise(
    x_next_det: torch.Tensor,
    dyn_noise_std: float,
    dyn_noise_mask: torch.Tensor,
    generator: torch.Generator,
    dt: float,
    brownian_scaling: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    sigma_eff = float(dyn_noise_std)
    if bool(brownian_scaling):
        sigma_eff = sigma_eff * float(np.sqrt(max(float(dt), 0.0)))

    if sigma_eff <= 0.0:
        w = torch.zeros_like(x_next_det)
        return x_next_det, w

    w = torch.randn(
        x_next_det.shape,
        generator=generator,
        device=x_next_det.device,
        dtype=x_next_det.dtype,
    ) * sigma_eff
    w = w * dyn_noise_mask
    return x_next_det + w, w


def make_process_noise_covariance(
    game,
    noise_std: float,
    noise_mask: torch.Tensor,
    dt: float,
    brownian_scaling: bool = True,
) -> torch.Tensor:
    sigma_eff = float(noise_std)
    if bool(brownian_scaling):
        sigma_eff = sigma_eff * float(np.sqrt(max(float(dt), 0.0)))
    var = float(sigma_eff ** 2)
    mask = noise_mask.to(device=game.device_resolved, dtype=game.dtype)
    return torch.diag(mask * var)


def compute_process_trace_correction(
    riccati_sol,
    belief_tree,
    indexer: FullIaryTreeIndexer,
    sigma_w: torch.Tensor,
    trace_factor: float = 0.5,
) -> torch.Tensor:
    if sigma_w is None:
        return torch.tensor(0.0, device=belief_tree.lambda_edge[0].device, dtype=belief_tree.lambda_edge[0].dtype)

    K = indexer.K
    I = indexer.I
    dev = sigma_w.device

    delta_c_nodes: List[torch.Tensor] = [None for _ in range(K + 1)]  # type: ignore
    delta_c_nodes[K] = sigma_w.new_zeros(indexer.node_count(K))

    for k in reversed(range(K)):
        num_nodes = indexer.node_count(k)
        node_idx = torch.arange(num_nodes, device=dev, dtype=torch.long)
        act_idx = torch.arange(I, device=dev, dtype=torch.long)
        children = node_idx.unsqueeze(1) * I + act_idx.unsqueeze(0)

        p_ch = riccati_sol.P_nodes[k + 1][children]
        dc_ch = delta_c_nodes[k + 1][children]
        tr_term = float(trace_factor) * torch.einsum("...ij,ji->...", p_ch, sigma_w)
        dc_loc = tr_term + dc_ch

        lam = belief_tree.lambda_edge[k]
        delta_c_nodes[k] = (lam * dc_loc).sum(dim=1)

    return delta_c_nodes[0][0]


def rollout_total_cost(game, x_traj, u_traj, v_traj, type_index: int) -> float:
    R_i = game.R[type_index]
    S_i = game.S[type_index]
    tau = float(game.cfg.tau)
    run_u = 0.5 * tau * torch.einsum("kd,dd,kd->k", u_traj, R_i, u_traj)
    run_v = 0.5 * tau * torch.einsum("kd,dd,kd->k", v_traj, S_i, v_traj)
    running = (run_u - run_v).sum()
    terminal = game.terminal_cost_type(type_index, x_traj[-1])
    return float((running + terminal).detach().cpu().item())


def summarize_adaptation_diag(step_diags: List[Dict]) -> Dict:
    if len(step_diags) == 0:
        return {
            "mean_delta_loss": 0.0,
            "improved_fraction": 0.0,
            "converged_fraction": 0.0,
            "mean_iters": 0.0,
        }
    deltas = np.asarray([float(d["final_loss"] - d["warm_loss"]) for d in step_diags], dtype=np.float64)
    improved = np.asarray([1.0 if float(d["final_loss"] - d["warm_loss"]) < -1e-10 else 0.0 for d in step_diags], dtype=np.float64)
    converged = np.asarray([1.0 if bool(d.get("converged", False)) else 0.0 for d in step_diags], dtype=np.float64)
    iters = np.asarray([float(d.get("iters_run", 0)) for d in step_diags], dtype=np.float64)
    return {
        "mean_delta_loss": float(deltas.mean()),
        "improved_fraction": float(improved.mean()),
        "converged_fraction": float(converged.mean()),
        "mean_iters": float(iters.mean()),
    }


def summarize_solve_times_ms(solve_times_ms: List[float]) -> Dict:
    if len(solve_times_ms) == 0:
        return {
            "mean_solve_ms": 0.0,
            "std_solve_ms": 0.0,
            "total_solve_ms": 0.0,
            "num_solves": 0,
        }
    arr = np.asarray(solve_times_ms, dtype=np.float64)
    return {
        "mean_solve_ms": float(arr.mean()),
        "std_solve_ms": float(arr.std(ddof=0)),
        "total_solve_ms": float(arr.sum()),
        "num_solves": int(arr.size),
    }


def rebase_alpha_to_remaining(
    alpha_full: torch.Tensor,
    indexer_full: FullIaryTreeIndexer,
    actions: List[int],
) -> tuple[torch.Tensor, FullIaryTreeIndexer]:
    I = indexer_full.I
    K_full = indexer_full.K
    t = len(actions)
    K_rem = K_full - t
    if K_rem <= 0:
        raise ValueError(f"No remaining horizon: K_full={K_full}, actions={t}")

    indexer_rem = FullIaryTreeIndexer(I=I, K=K_rem)
    alpha_rem = alpha_full.new_zeros((K_rem, indexer_rem.max_nodes_per_depth, I, I))

    base = 0
    for a in actions:
        base = base * I + int(a)

    for d in range(K_rem):
        num_nodes = indexer_rem.node_count(d)
        for new_node in range(num_nodes):
            old_node = base * (I ** d) + new_node
            alpha_rem[d, new_node] = alpha_full[t + d, old_node]

    return alpha_rem, indexer_rem


def optimize_remaining_alpha(
    game,
    alpha_init: torch.Tensor,
    indexer_rem: FullIaryTreeIndexer,
    action_space,
    x0: torch.Tensor,
    p0: torch.Tensor,
    num_iters: int,
    lr: float,
    use_early_stop: bool,
    min_iters: int,
    patience: int,
    min_delta: float,
    include_process_trace: bool = False,
    process_noise_cov: torch.Tensor | None = None,
    process_trace_factor: float = 0.5,
):
    use_trace = bool(include_process_trace) and process_noise_cov is not None

    def _eval_objective(alpha: torch.Tensor, return_details: bool):
        if not use_trace:
            return primal_objective_from_alpha(
                game=game,
                alpha=alpha,
                indexer=indexer_rem,
                x0=x0,
                p0=p0,
                action_space=action_space,
                return_details=return_details,
            )

        nominal_loss_t, details = primal_objective_from_alpha(
            game=game,
            alpha=alpha,
            indexer=indexer_rem,
            x0=x0,
            p0=p0,
            action_space=action_space,
            return_details=True,
        )
        trace_corr_t = compute_process_trace_correction(
            riccati_sol=details["riccati_solution"],
            belief_tree=details["belief_tree"],
            indexer=indexer_rem,
            sigma_w=process_noise_cov,
            trace_factor=float(process_trace_factor),
        )
        total_loss_t = nominal_loss_t + trace_corr_t
        if return_details:
            return total_loss_t, details, nominal_loss_t, trace_corr_t
        return total_loss_t

    with torch.no_grad():
        warm_eval = _eval_objective(alpha_init, return_details=True)
        if use_trace:
            warm_loss_t, warm_details, warm_nominal_t, warm_trace_t = warm_eval
            warm_nominal = float(warm_nominal_t.detach().cpu().item())
            warm_trace = float(warm_trace_t.detach().cpu().item())
        else:
            warm_loss_t, warm_details = warm_eval
            warm_nominal = float(warm_loss_t.detach().cpu().item())
            warm_trace = 0.0
    warm_loss = float(warm_loss_t.detach().cpu().item())

    if int(num_iters) <= 0:
        final_loss_t = warm_loss_t
        final_details = warm_details
        final_loss = float(final_loss_t.detach().cpu().item())
        diag = {
            "warm_loss": warm_loss,
            "final_loss": final_loss,
            "warm_nominal_loss": warm_nominal,
            "final_nominal_loss": warm_nominal,
            "warm_trace_correction": warm_trace,
            "final_trace_correction": warm_trace,
            "trace_enabled": bool(use_trace),
            "iters_run": 0,
            "early_stopped": False,
            "converged": False,
            "loss_curve": [final_loss],
        }
        return alpha_init, final_details, diag

    logits = torch.nn.Parameter(torch.log(alpha_init.clamp_min(1e-8)))
    optimizer = torch.optim.Adam([logits], lr=float(lr))
    # optimizer = torch.optim.AdamW([logits], lr=float(lr))


    losses: List[float] = []
    prev = None
    stable_steps = 0
    early_stopped = False

    for _ in range(int(num_iters)):
        optimizer.zero_grad()
        alpha_it = torch.softmax(logits, dim=-1)
        loss_it = _eval_objective(alpha_it, return_details=False)
        loss_it.backward()
        optimizer.step()

        cur = float(loss_it.detach().cpu().item())
        losses.append(cur)

        if prev is not None and abs(cur - prev) <= float(min_delta):
            stable_steps += 1
        else:
            stable_steps = 0
        prev = cur

        if bool(use_early_stop) and len(losses) >= int(min_iters) and stable_steps >= int(patience):
            early_stopped = True
            break

    alpha_final = torch.softmax(logits.detach(), dim=-1)
    with torch.no_grad():
        final_eval = _eval_objective(alpha_final, return_details=True)
        if use_trace:
            final_loss_t, final_details, final_nominal_t, final_trace_t = final_eval
            final_nominal = float(final_nominal_t.detach().cpu().item())
            final_trace = float(final_trace_t.detach().cpu().item())
        else:
            final_loss_t, final_details = final_eval
            final_nominal = float(final_loss_t.detach().cpu().item())
            final_trace = 0.0
    final_loss = float(final_loss_t.detach().cpu().item())

    converged = bool(
        early_stopped
        or (len(losses) >= 2 and abs(losses[-1] - losses[-2]) <= float(min_delta))
    )

    diag = {
        "warm_loss": warm_loss,
        "final_loss": final_loss,
        "warm_nominal_loss": warm_nominal,
        "final_nominal_loss": final_nominal,
        "warm_trace_correction": warm_trace,
        "final_trace_correction": final_trace,
        "trace_enabled": bool(use_trace),
        "iters_run": len(losses),
        "early_stopped": bool(early_stopped),
        "converged": converged,
        "loss_curve": losses,
    }
    return alpha_final, final_details, diag


def rollout_no_resolve_with_dyn_noise(
    game,
    alpha_full,
    indexer,
    action_space,
    x0,
    p0,
    type_index,
    dyn_noise_std: float,
    dyn_noise_mask: torch.Tensor,
    seed: int,
    sample_actions: bool = False,
    precomputed_root_details: Dict | None = None,
):
    device = game.device_resolved
    dtype = game.dtype
    x = x0.to(device=device, dtype=dtype)
    p = p0.to(device=device, dtype=dtype)
    alpha_full = alpha_full.to(device=device, dtype=dtype)

    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    policy_rng = torch.Generator(device=device).manual_seed(int(seed) ^ 0x80000000)

    # No online solve for no-resolve mode: root details are treated as offline/cached.
    if precomputed_root_details is None:
        with torch.no_grad():
            _, details = primal_objective_from_alpha(
                game=game,
                alpha=alpha_full,
                indexer=indexer,
                x0=x,
                p0=p,
                action_space=action_space,
                return_details=True,
            )
    else:
        details = precomputed_root_details

    riccati_sol = details["riccati_solution"]
    belief_tree = details["belief_tree"]

    public = PublicTreeHistory(belief_tree)
    x_traj = [x.clone()]
    y_traj = []
    u_traj = []
    v_traj = []
    w_traj = []
    belief_traj = [p.clone()]
    proto_indices = []

    node_idx = 0
    K_full = indexer.K

    for t in range(K_full):
        y = x.clone()
        y_traj.append(y.clone())

        v = public.controls(t, y, riccati_sol, action_space)
        alpha_row = alpha_full[t, node_idx, type_index]
        if sample_actions:
            a = int(torch.multinomial(alpha_row, 1, generator=policy_rng).item())
        else:
            a = int(torch.argmax(alpha_row).item())

        proto_indices.append(a)

        u, p = public.observe(t, node_idx, a)

        u_traj.append(u.clone())
        v_traj.append(v.clone())

        x_det = game.step_dynamics(x, u, v)
        x, w = apply_dynamics_noise(
            x_next_det=x_det,
            dyn_noise_std=float(dyn_noise_std),
            dyn_noise_mask=dyn_noise_mask,
            generator=g,
            dt=float(game.cfg.tau),
            brownian_scaling=bool(USE_BROWNIAN_SCALING),
        )
        w_traj.append(w.clone())

        child_idx = indexer.child_index(t, node_idx, a)
        node_idx = int(child_idx)

        x_traj.append(x.clone())
        belief_traj.append(p.clone())

    x_traj = torch.stack(x_traj, dim=0)
    y_traj = torch.stack(y_traj, dim=0)
    u_traj = torch.stack(u_traj, dim=0)
    v_traj = torch.stack(v_traj, dim=0)
    w_traj = torch.stack(w_traj, dim=0)
    belief_traj = torch.stack(belief_traj, dim=0)
    proto_indices = torch.tensor(proto_indices, dtype=torch.long, device=device)

    solve_times_ms: List[float] = []
    solve_stats = summarize_solve_times_ms(solve_times_ms)

    return {
        "x_traj": x_traj,
        "y_traj": y_traj,
        "u_traj": u_traj,
        "v_traj": v_traj,
        "w_traj": w_traj,
        "belief_traj": belief_traj,
        "proto_indices": proto_indices,
        "num_replans": 0,
        "adaptation_diag": [],
        "adaptation_summary": summarize_adaptation_diag([]),
        "solve_times_ms": solve_times_ms,
        **solve_stats,
    }


def rollout_resolve_with_dyn_noise(
    game,
    alpha_full,
    indexer_full,
    action_space,
    x0,
    p0,
    type_index,
    dyn_noise_std: float,
    dyn_noise_mask: torch.Tensor,
    seed: int,
    sample_actions: bool = False,
    online_alpha_iters: int = 0,
    online_alpha_lr: float = 5e-2,
    online_alpha_early_stop: bool = True,
    online_alpha_min_iters: int = 5,
    online_alpha_patience: int = 3,
    online_alpha_min_delta: float = 1e-5,
    online_include_process_trace: bool = False,
    online_process_noise_cov: torch.Tensor | None = None,
    online_process_trace_factor: float = 0.5,
    precomputed_root_details: Dict | None = None,
    skip_solve_at_t0: bool = True,
):
    K_full = indexer_full.K
    device = game.device_resolved
    dtype = game.dtype

    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    policy_rng = torch.Generator(device=device).manual_seed(int(seed) ^ 0x80000000)

    x = x0.to(device=device, dtype=dtype)
    p = p0.to(device=device, dtype=dtype)

    actions_so_far: List[int] = []
    x_traj = [x.clone()]
    y_traj = []
    u_traj = []
    v_traj = []
    w_traj = []
    belief_traj = [p.clone()]
    proto_indices = []
    step_adaptation_diag: List[Dict] = []
    solve_times_ms: List[float] = []

    if precomputed_root_details is None:
        with torch.no_grad():
            _, precomputed_root_details = primal_objective_from_alpha(
                game=game,
                alpha=alpha_full,
                indexer=indexer_full,
                x0=x,
                p0=p,
                action_space=action_space,
                return_details=True,
            )

    for t in range(K_full):
        y = x.clone()
        y_traj.append(y.clone())

        if t == 0 and bool(skip_solve_at_t0):
            details = precomputed_root_details
            alpha_row = alpha_full[0, 0, type_index]
        else:
            alpha_rem_init, indexer_rem = rebase_alpha_to_remaining(alpha_full, indexer_full, actions_so_far)

            solve_t0 = time.perf_counter()
            alpha_rem_opt, details, step_diag = optimize_remaining_alpha(
                game=game,
                alpha_init=alpha_rem_init,
                indexer_rem=indexer_rem,
                action_space=action_space,
                x0=y,
                p0=p,
                num_iters=int(online_alpha_iters),
                lr=float(online_alpha_lr),
                use_early_stop=bool(online_alpha_early_stop),
                min_iters=int(online_alpha_min_iters),
                patience=int(online_alpha_patience),
                min_delta=float(online_alpha_min_delta),
                include_process_trace=bool(online_include_process_trace),
                process_noise_cov=online_process_noise_cov,
                process_trace_factor=float(online_process_trace_factor),
            )
            solve_ms = (time.perf_counter() - solve_t0) * 1e3

            step_diag["solve_ms"] = float(solve_ms)
            step_adaptation_diag.append(step_diag)
            solve_times_ms.append(float(solve_ms))

            alpha_row = alpha_rem_opt[0, 0, type_index]

        public = PublicTreeHistory(details["belief_tree"])
        v = public.controls(0, y, details["riccati_solution"], action_space)
        if sample_actions:
            a = int(torch.multinomial(alpha_row, 1, generator=policy_rng).item())
        else:
            a = int(torch.argmax(alpha_row).item())
        proto_indices.append(a)
        u, p = public.observe(0, 0, a)
        # Warm-start the next public plan from a branch selected by the observed
        # control. Coincident controls lead to the same public initialization.
        actions_so_far.append(int(public.nodes[0]))

        u_traj.append(u.clone())
        v_traj.append(v.clone())

        x_det = game.step_dynamics(x, u, v)
        x, w = apply_dynamics_noise(
            x_next_det=x_det,
            dyn_noise_std=float(dyn_noise_std),
            dyn_noise_mask=dyn_noise_mask,
            generator=g,
            dt=float(game.cfg.tau),
            brownian_scaling=bool(USE_BROWNIAN_SCALING),
        )
        w_traj.append(w.clone())

        belief_traj.append(p.clone())
        x_traj.append(x.clone())

    x_traj = torch.stack(x_traj, dim=0)
    y_traj = torch.stack(y_traj, dim=0)
    u_traj = torch.stack(u_traj, dim=0)
    v_traj = torch.stack(v_traj, dim=0)
    w_traj = torch.stack(w_traj, dim=0)
    belief_traj = torch.stack(belief_traj, dim=0)
    proto_indices = torch.tensor(proto_indices, dtype=torch.long, device=device)

    solve_stats = summarize_solve_times_ms(solve_times_ms)

    return {
        "x_traj": x_traj,
        "y_traj": y_traj,
        "u_traj": u_traj,
        "v_traj": v_traj,
        "w_traj": w_traj,
        "belief_traj": belief_traj,
        "proto_indices": proto_indices,
        "num_replans": int(len(solve_times_ms)),
        "adaptation_diag": step_adaptation_diag,
        "adaptation_summary": summarize_adaptation_diag(step_adaptation_diag),
        "solve_times_ms": solve_times_ms,
        **solve_stats,
    }

if __name__ == "__main__":
    dyn_noise_mask = make_dynamics_noise_mask(game, DYN_NOISE_MODE)
    print("Dynamics noise mask:", dyn_noise_mask.detach().cpu().tolist())

    online_process_noise_cov = None
    if bool(ONLINE_INCLUDE_PROCESS_TRACE):
        online_process_noise_cov = make_process_noise_covariance(
            game=game,
            noise_std=float(ONLINE_PROCESS_NOISE_STD),
            noise_mask=dyn_noise_mask,
            dt=float(game.cfg.tau),
            brownian_scaling=bool(USE_BROWNIAN_SCALING),
        )
        print(
            "Online process trace covariance diag:",
            torch.diag(online_process_noise_cov).detach().cpu().tolist(),
        )

    scenario_results = {}
    summary_rows = []

    for s_idx, s in enumerate(scenarios):
        name = s["name"]
        prior = s["prior"]
        x0 = s["x0"]

        print("=" * 88)
        print(f"Running {name} | prior={prior.tolist()}")

        scenario_results[name] = {
            "prior": prior,
            "x0": x0,
            "no_resolve_trials": {},
            "resolve_trials": {},
            "no_resolve_stats": {},
            "resolve_stats": {},
        }

        with torch.no_grad():
            alpha_full = model.single_alpha(x0=x0, p0=prior)

        for type_idx in range(game.I):
            # Offline root solve once per scenario/type; excluded from online timing.
            with torch.no_grad():
                _, root_details = primal_objective_from_alpha(
                    game=game,
                    alpha=alpha_full,
                    indexer=indexer,
                    x0=x0,
                    p0=prior,
                    action_space=action_space,
                    return_details=True,
                )

            no_resolve_trials = []
            resolve_trials = []

            no_resolve_costs = []
            resolve_costs = []

            no_resolve_total_solve_ms = []
            resolve_total_solve_ms = []
            resolve_mean_solve_ms = []

            resolve_step_delta_means = []
            resolve_step_converged_fracs = []
            resolve_step_improved_fracs = []

            expected_online_solves = max(int(game.cfg.K) - 1, 0)

            for trial in tqdm(range(int(NUM_DYN_TRIALS))):
                trial_seed = int(BASE_DYN_SEED + 10000 * s_idx + 100 * type_idx + trial)

                ro_no_resolve = rollout_no_resolve_with_dyn_noise(
                    game=game,
                    alpha_full=alpha_full,
                    indexer=indexer,
                    action_space=action_space,
                    x0=x0,
                    p0=prior,
                    type_index=type_idx,
                    dyn_noise_std=float(DYN_NOISE_STD),
                    dyn_noise_mask=dyn_noise_mask,
                    seed=trial_seed,
                    sample_actions=SAMPLE_ACTIONS,
                    precomputed_root_details=root_details,
                )
                cost_no_resolve = rollout_total_cost(
                    game,
                    ro_no_resolve["x_traj"],
                    ro_no_resolve["u_traj"],
                    ro_no_resolve["v_traj"],
                    type_idx,
                )

                ro_resolve = rollout_resolve_with_dyn_noise(
                    game=game,
                    alpha_full=alpha_full,
                    indexer_full=indexer,
                    action_space=action_space,
                    x0=x0,
                    p0=prior,
                    type_index=type_idx,
                    dyn_noise_std=float(DYN_NOISE_STD),
                    dyn_noise_mask=dyn_noise_mask,
                    seed=trial_seed,
                    sample_actions=SAMPLE_ACTIONS,
                    online_alpha_iters=ONLINE_ALPHA_ITERS,
                    online_alpha_lr=ONLINE_ALPHA_LR,
                    online_alpha_early_stop=ONLINE_ALPHA_EARLY_STOP,
                    online_alpha_min_iters=ONLINE_ALPHA_MIN_ITERS,
                    online_alpha_patience=ONLINE_ALPHA_PATIENCE,
                    online_alpha_min_delta=ONLINE_ALPHA_MIN_DELTA,
                    online_include_process_trace=ONLINE_INCLUDE_PROCESS_TRACE,
                    online_process_noise_cov=online_process_noise_cov,
                    online_process_trace_factor=ONLINE_PROCESS_TRACE_FACTOR,
                    precomputed_root_details=root_details,
                    skip_solve_at_t0=True,
                )

                if ro_resolve["num_replans"] != expected_online_solves:
                    raise RuntimeError(
                        f"Resolve rollout expected {expected_online_solves} online re-solves, got {ro_resolve['num_replans']}"
                    )

                cost_resolve = rollout_total_cost(
                    game,
                    ro_resolve["x_traj"],
                    ro_resolve["u_traj"],
                    ro_resolve["v_traj"],
                    type_idx,
                )

                no_resolve_trials.append({"rollout": ro_no_resolve, "cost": cost_no_resolve})
                resolve_trials.append({"rollout": ro_resolve, "cost": cost_resolve})

                no_resolve_costs.append(cost_no_resolve)
                resolve_costs.append(cost_resolve)

                no_resolve_total_solve_ms.append(float(ro_no_resolve["total_solve_ms"]))
                resolve_total_solve_ms.append(float(ro_resolve["total_solve_ms"]))
                resolve_mean_solve_ms.append(float(ro_resolve["mean_solve_ms"]))

                resolve_step_delta_means.append(float(ro_resolve["adaptation_summary"]["mean_delta_loss"]))
                resolve_step_converged_fracs.append(float(ro_resolve["adaptation_summary"]["converged_fraction"]))
                resolve_step_improved_fracs.append(float(ro_resolve["adaptation_summary"]["improved_fraction"]))

            no_resolve_costs_arr = np.asarray(no_resolve_costs, dtype=np.float64)
            resolve_costs_arr = np.asarray(resolve_costs, dtype=np.float64)

            no_resolve_stats = {
                "mean": float(no_resolve_costs_arr.mean()),
                "std": float(no_resolve_costs_arr.std(ddof=0)),
                "costs": no_resolve_costs,
                "mean_total_solve_ms": float(np.mean(no_resolve_total_solve_ms)),
                "std_total_solve_ms": float(np.std(no_resolve_total_solve_ms, ddof=0)),
                "num_solves_per_trial": 0,
            }
            resolve_stats = {
                "mean": float(resolve_costs_arr.mean()),
                "std": float(resolve_costs_arr.std(ddof=0)),
                "costs": resolve_costs,
                "mean_total_solve_ms": float(np.mean(resolve_total_solve_ms)),
                "std_total_solve_ms": float(np.std(resolve_total_solve_ms, ddof=0)),
                "mean_solve_ms": float(np.mean(resolve_mean_solve_ms)),
                "std_solve_ms": float(np.std(resolve_mean_solve_ms, ddof=0)),
                "num_solves_per_trial": expected_online_solves,
                "mean_step_delta_loss": float(np.mean(resolve_step_delta_means)) if resolve_step_delta_means else 0.0,
                "mean_step_converged_frac": float(np.mean(resolve_step_converged_fracs)) if resolve_step_converged_fracs else 0.0,
                "mean_step_improved_frac": float(np.mean(resolve_step_improved_fracs)) if resolve_step_improved_fracs else 0.0,
            }

            scenario_results[name]["no_resolve_trials"][type_idx] = no_resolve_trials
            scenario_results[name]["resolve_trials"][type_idx] = resolve_trials
            scenario_results[name]["no_resolve_stats"][type_idx] = no_resolve_stats
            scenario_results[name]["resolve_stats"][type_idx] = resolve_stats

            summary_rows.append(
                {
                    "Scenario": name,
                    "Type": type_idx,
                    "Prior": [round(float(v), 3) for v in prior.tolist()],
                    "No-Resolve Mean Cost": round(no_resolve_stats["mean"], 4),
                    "No-Resolve Std": round(no_resolve_stats["std"], 4),
                    "Resolve Mean Cost": round(resolve_stats["mean"], 4),
                    "Resolve Std": round(resolve_stats["std"], 4),
                    "Delta Resolve-NoResolve": round(resolve_stats["mean"] - no_resolve_stats["mean"], 4),
                    "No-Resolve Mean Total Solve (ms)": round(no_resolve_stats["mean_total_solve_ms"], 3),
                    "Resolve Mean Solve (ms/solve)": round(resolve_stats["mean_solve_ms"], 3),
                    "Resolve Mean Total Solve (ms/trial)": round(resolve_stats["mean_total_solve_ms"], 3),
                    "Resolve Mean Step DeltaLoss": round(resolve_stats["mean_step_delta_loss"], 6),
                    "Resolve Mean Step Converged Frac": round(resolve_stats["mean_step_converged_frac"], 3),
                    "Resolve Mean Step Improved Frac": round(resolve_stats["mean_step_improved_frac"], 3),
                    "Resolve Solves / Trial": expected_online_solves,
                    "Trials": int(NUM_DYN_TRIALS),
                }
            )

            print(
                f"  type={type_idx}: no-resolve={no_resolve_stats['mean']:.5f}±{no_resolve_stats['std']:.5f}, "
                f"resolve={resolve_stats['mean']:.5f}±{resolve_stats['std']:.5f}, "
                f"Delta={resolve_stats['mean'] - no_resolve_stats['mean']:+.5f}, "
                f"solve time: no-resolve total={no_resolve_stats['mean_total_solve_ms']:.2f} ms, "
                f"resolve mean/solve={resolve_stats['mean_solve_ms']:.2f} ms, total/trial={resolve_stats['mean_total_solve_ms']:.2f} ms"
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(["Scenario", "Type"]).reset_index(drop=True)
    summary_df

    # Aggregated solve-time table by re-solve step (across all scenarios/types/trials)
    # Note: online re-solving starts after t=0, so solve_idx=1 corresponds to env_step=2.

    solve_time_rows = []
    for s in scenarios:
        name = s["name"]
        for type_idx in range(game.I):
            trials = scenario_results[name]["resolve_trials"][type_idx]
            for trial_idx, trial_entry in enumerate(trials):
                solve_times = np.asarray(trial_entry["rollout"]["solve_times_ms"], dtype=np.float64)
                for k, t_ms in enumerate(solve_times):
                    solve_time_rows.append(
                        {
                            "Scenario": name,
                            "Type": int(type_idx),
                            "Trial": int(trial_idx),
                            "solve_idx": int(k + 1),      # 1..K-1
                            "env_step": int(k + 2),       # 2..K (since t=0 is not re-solved)
                            "solve_ms": float(t_ms),
                        }
                    )

    solve_time_long_df = pd.DataFrame(solve_time_rows)

    if len(solve_time_long_df) == 0:
        solve_time_step_df = pd.DataFrame(
            columns=["solve_idx", "env_step", "n", "mean_ms", "std_ms", "median_ms", "p10_ms", "p90_ms", "mean ± std (ms)"]
        )
    else:
        solve_time_step_df = (
            solve_time_long_df
            .groupby(["solve_idx", "env_step"], as_index=False)["solve_ms"]
            .agg(
                n="count",
                mean_ms="mean",
                std_ms="std",
                median_ms="median",
                p10_ms=lambda x: float(np.quantile(x, 0.10)),
                p90_ms=lambda x: float(np.quantile(x, 0.90)),
            )
            .sort_values(["solve_idx", "env_step"])
            .reset_index(drop=True)
        )
        solve_time_step_df["std_ms"] = solve_time_step_df["std_ms"].fillna(0.0)
        solve_time_step_df["mean ± std (ms)"] = (
            solve_time_step_df["mean_ms"].map(lambda v: f"{v:.2f}")
            + " ± "
            + solve_time_step_df["std_ms"].map(lambda v: f"{v:.2f}")
        )

    solve_time_step_df

    # Statistical significance (paired trials): improvement and non-inferiority.
    # Delta definition: delta = cost(resolve) - cost(no_resolve).
    # - delta < 0  => resolve improves P1 cost.
    # - delta <= 0 => resolve is not worse.

    from math import comb

    # Non-inferiority settings:
    # H0: E[delta] >= margin  vs  H1: E[delta] < margin
    # margin=0.0 is strict "not worse".
    NONINFERIORITY_MARGIN = 0.0
    NOT_WORSE_EPS = 1e-4


    def exact_sign_test_pvalue_one_sided_less(deltas: np.ndarray) -> float:
        """
        Exact one-sided sign test p-value for H1: median(delta) < 0.
        Zeros are removed.
        """
        d = np.asarray(deltas, dtype=np.float64)
        d = d[np.abs(d) > 1e-12]
        n = int(d.size)
        if n == 0:
            return 1.0
        k_neg = int(np.sum(d < 0.0))
        p = 0.0
        for k in range(k_neg, n + 1):
            p += comb(n, k) * (0.5 ** n)
        return float(min(max(p, 0.0), 1.0))


    def exact_sign_flip_pvalue_one_sided_less(
        deltas: np.ndarray,
        max_enumerate_n: int = 20,
        mc_samples: int = 20000,
        seed: int = 0,
    ) -> float:
        """
        Paired sign-flip test for H1: mean(delta) < 0.
        For n <= max_enumerate_n, this is exact via enumeration.
        """
        d = np.asarray(deltas, dtype=np.float64)
        n = int(d.size)
        if n == 0:
            return 1.0

        t_obs = float(np.mean(d))

        if n <= int(max_enumerate_n):
            m = 1 << n
            count = 0
            for mask in range(m):
                s = np.ones(n, dtype=np.float64)
                for i in range(n):
                    if (mask >> i) & 1:
                        s[i] = -1.0
                t = float(np.mean(s * d))
                if t <= t_obs + 1e-15:
                    count += 1
            return float(count / m)

        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(int(mc_samples), n), replace=True)
        t_vals = np.mean(signs * d[None, :], axis=1)
        return float(np.mean(t_vals <= t_obs + 1e-15))


    def bootstrap_ci_mean(
        deltas: np.ndarray,
        alpha: float = 0.05,
        n_boot: int = 5000,
        seed: int = 0,
    ) -> tuple[float, float]:
        d = np.asarray(deltas, dtype=np.float64)
        n = int(d.size)
        if n == 0:
            return 0.0, 0.0
        rng = np.random.default_rng(seed)
        idx = rng.integers(low=0, high=n, size=(int(n_boot), n))
        means = d[idx].mean(axis=1)
        lo = float(np.quantile(means, alpha / 2))
        hi = float(np.quantile(means, 1.0 - alpha / 2))
        return lo, hi


    def bootstrap_upper_bound_mean(
        deltas: np.ndarray,
        alpha: float = 0.05,
        n_boot: int = 5000,
        seed: int = 0,
    ) -> float:
        """One-sided (1-alpha) upper bootstrap bound for mean(delta)."""
        d = np.asarray(deltas, dtype=np.float64)
        n = int(d.size)
        if n == 0:
            return 0.0
        rng = np.random.default_rng(seed)
        idx = rng.integers(low=0, high=n, size=(int(n_boot), n))
        means = d[idx].mean(axis=1)
        return float(np.quantile(means, 1.0 - alpha))


    def bh_qvalues(pvals: np.ndarray) -> np.ndarray:
        pvals = np.asarray(pvals, dtype=np.float64)
        m = len(pvals)
        if m == 0:
            return np.zeros((0,), dtype=np.float64)
        order = np.argsort(pvals)
        ranked = pvals[order]
        qvals_ranked = np.empty_like(ranked)
        prev = 1.0
        for i in range(m - 1, -1, -1):
            rank = i + 1
            q = ranked[i] * m / rank
            prev = min(prev, q)
            qvals_ranked[i] = prev
        qvals = np.empty_like(qvals_ranked)
        qvals[order] = qvals_ranked
        return qvals


    sig_rows = []
    all_deltas = []

    for s in scenarios:
        name = s["name"]
        for type_idx in range(game.I):
            no_trials = scenario_results[name]["no_resolve_trials"][type_idx]
            rs_trials = scenario_results[name]["resolve_trials"][type_idx]

            deltas = np.asarray(
                [
                    float(rs_trials[k]["cost"]) - float(no_trials[k]["cost"])
                    for k in range(len(no_trials))
                ],
                dtype=np.float64,
            )
            all_deltas.append(deltas)

            mean_d = float(deltas.mean())
            std_d = float(deltas.std(ddof=1)) if deltas.size > 1 else 0.0
            se_d = float(std_d / np.sqrt(max(int(deltas.size), 1)))
            ci_lo, ci_hi = bootstrap_ci_mean(deltas, alpha=0.05, n_boot=5000, seed=123 + type_idx)
            ub95 = bootstrap_upper_bound_mean(deltas, alpha=0.05, n_boot=5000, seed=321 + type_idx)

            # Improvement significance (H1: mean delta < 0)
            p_sign_improve = exact_sign_test_pvalue_one_sided_less(deltas)
            p_perm_improve = exact_sign_flip_pvalue_one_sided_less(
                deltas,
                max_enumerate_n=20,
                mc_samples=20000,
                seed=123 + type_idx,
            )

            # Non-inferiority significance (H1: mean delta < margin)
            shifted = deltas - float(NONINFERIORITY_MARGIN)
            p_perm_noninfer = exact_sign_flip_pvalue_one_sided_less(
                shifted,
                max_enumerate_n=20,
                mc_samples=20000,
                seed=456 + type_idx,
            )

            improve_frac = float(np.mean(deltas < -NOT_WORSE_EPS))
            not_worse_frac = float(np.mean(deltas <= NOT_WORSE_EPS))

            sig_rows.append(
                {
                    "Scenario": name,
                    "Type": int(type_idx),
                    "n": int(deltas.size),
                    "Mean Delta (resolve-no)": mean_d,
                    "Std Delta": std_d,
                    "SE Delta": se_d,
                    "95% CI Low": ci_lo,
                    "95% CI High": ci_hi,
                    "95% UB Mean": ub95,
                    "Improve Frac": improve_frac,
                    "NotWorse Frac": not_worse_frac,
                    "p_sign_improve (one-sided)": p_sign_improve,
                    "p_perm_improve (one-sided)": p_perm_improve,
                    f"p_noninfer_margin_{NONINFERIORITY_MARGIN:g} (one-sided)": p_perm_noninfer,
                    "Sig Improve @0.05": bool((p_perm_improve < 0.05) and (mean_d < 0.0)),
                    f"Sig NonInfer @0.05 (margin={NONINFERIORITY_MARGIN:g})": bool(p_perm_noninfer < 0.05),
                }
            )

    sig_df = pd.DataFrame(sig_rows).sort_values(["Scenario", "Type"]).reset_index(drop=True)

    # FDR correction for improvement and non-inferiority p-values.
    pvals_improve = sig_df["p_perm_improve (one-sided)"].to_numpy(dtype=np.float64)
    sig_df["q_BH_improve"] = bh_qvalues(pvals_improve)
    sig_df["SigImprove_FDR_0.10"] = (sig_df["q_BH_improve"] < 0.10) & (sig_df["Mean Delta (resolve-no)"] < 0.0)

    p_col_noninfer = f"p_noninfer_margin_{NONINFERIORITY_MARGIN:g} (one-sided)"
    pvals_noninfer = sig_df[p_col_noninfer].to_numpy(dtype=np.float64)
    sig_df["q_BH_noninfer"] = bh_qvalues(pvals_noninfer)
    sig_df[f"SigNonInfer_FDR_0.10 (margin={NONINFERIORITY_MARGIN:g})"] = sig_df["q_BH_noninfer"] < 0.10

    # Optional pooled checks (rough; ignores grouping dependence)
    all_d = np.concatenate(all_deltas, axis=0) if len(all_deltas) > 0 else np.zeros((0,), dtype=np.float64)
    overall_n = int(all_d.size)
    overall_mean = float(all_d.mean()) if overall_n > 0 else 0.0
    overall_std = float(all_d.std(ddof=1)) if overall_n > 1 else 0.0
    overall_se = float(overall_std / np.sqrt(max(overall_n, 1)))
    overall_ci_lo, overall_ci_hi = bootstrap_ci_mean(all_d, alpha=0.05, n_boot=8000, seed=999)
    overall_ub95 = bootstrap_upper_bound_mean(all_d, alpha=0.05, n_boot=8000, seed=111)
    overall_p_improve = exact_sign_flip_pvalue_one_sided_less(all_d, max_enumerate_n=20, mc_samples=50000, seed=999)
    overall_p_noninfer = exact_sign_flip_pvalue_one_sided_less(all_d - float(NONINFERIORITY_MARGIN), max_enumerate_n=20, mc_samples=50000, seed=222)
    overall_not_worse_frac = float(np.mean(all_d <= NOT_WORSE_EPS)) if all_d.size > 0 else 0.0

    print("Overall paired delta (resolve-no):")
    print(
        f"  n={overall_n}, mean={overall_mean:+.6f}, std={overall_std:.6f}, se={overall_se:.6f}, "
        f"95% CI=[{overall_ci_lo:+.6f}, {overall_ci_hi:+.6f}], "
        f"95% UB={overall_ub95:+.6f}, not_worse_frac={overall_not_worse_frac:.3f}"
    )
    print(
        f"  p_improve(one-sided)={overall_p_improve:.10f}, "
        f"p_noninfer_margin_{NONINFERIORITY_MARGIN:g}(one-sided)={overall_p_noninfer:.6f}"
    )

    sig_df

    # ── Delta cost distribution: fraction worse, t-test, histogram ───────────────

    from scipy import stats as sp_stats


    d = np.array(all_d)
    n = len(d)
    frac_worse = float((d > 0).mean())
    frac_better = float((d < 0).mean())
    frac_tied = float((d == 0).mean())

    # One-sample t-test: H0: mean(delta) = 0
    t_stat, p_ttest = sp_stats.ttest_1samp(d, 0.0)

    # Median
    med = float(np.median(d))

    # Percentiles
    p5, p25, p75, p95 = np.percentile(d, [5, 25, 75, 95])

    print(f"{'='*60}")
    print(f"  mean ± std:  {d.mean():+.4f} ± {d.std(ddof=1):.4f}")
    print(f"  median:      {med:+.4f}")
    print(f"  percentiles: 5%={p5:+.4f}  25%={p25:+.4f}  75%={p75:+.4f}  95%={p95:+.4f}")
    print(f"  trials better:  {frac_better*100:.1f}%  ({int(frac_better*n)}/{n})")
    print(f"  trials worse:   {frac_worse*100:.1f}%  ({int(frac_worse*n)}/{n})")
    print(f"  t-stat={t_stat:.3f},  p={p_ttest:.2e}")

    print(f"{'='*60}")

    # Histogram
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))


    d = np.array(all_d)
    ax.hist(d, bins=25, edgecolor="black", alpha=0.7, color="steelblue")
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5, label="no change")
    ax.axvline(d.mean(), color="orange", linestyle="-", linewidth=2, label=f"mean={d.mean():+.2f}")
    ax.axvline(np.median(d), color="green", linestyle=":", linewidth=2, label=f"median={np.median(d):+.2f}")

    frac_worse = (d > 0).mean()
    ax.set_title(f"Δ cost (R − NR)\n{frac_worse*100:.0f}% trials worse")
    ax.set_xlabel("Δ cost (negative = improvement)")
    ax.set_ylabel("count")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    fig.savefig("cell_11_figure_0.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    if NUM_DYN_TRIALS == 200:
        # Trajectory comparison under stochastic P2 dynamics:
        # no-resolve (offline alpha fixed) vs resolve-each-step.
        from types import SimpleNamespace

        scenarios_new = [scenarios[0], scenarios[-1]]
        num_rows = len(scenarios_new)
        num_cols = game.I
        fig, axes = plt.subplots(num_rows, num_cols, figsize=(14, 5 * num_rows), squeeze=False, sharex=True, sharey=True)

        norm = plt.Normalize(vmin=0.0, vmax=1.0)
        cmap = plt.cm.get_cmap("turbo")

        for r, s in enumerate(scenarios_new):
            name = s["name"]
            prior_np = s["prior"].detach().cpu().numpy()

            for c in range(num_cols):
                ax = axes[r, c]

                no_entry = scenario_results[name]["no_resolve_trials"][c][5] #5
                rs_entry = scenario_results[name]["resolve_trials"][c][5]

                no_rollout = SimpleNamespace(**no_entry["rollout"])
                rs_rollout = SimpleNamespace(**rs_entry["rollout"])

                plot_hexner_mod_context(ax=ax, game=game, legend=False)

                plot_hexner_mod_trajectory(
                    ax=ax,
                    game=game,
                    rollout=no_rollout,
                    label_prefix="no re-solve",
                    line_style="--",
                    line_width=2.0,
                    alpha=0.95,
                    show_context=False,
                    show_belief_markers=False,
                    add_start_markers=False,
                    legend=False,
                )
                plot_hexner_mod_trajectory(
                    ax=ax,
                    game=game,
                    rollout=rs_rollout,
                    label_prefix="re-solve",
                    line_style="-",
                    line_width=2.35,
                    alpha=1.0,
                    show_context=False,
                    show_belief_markers=False,
                    belief_component=0,
                    belief_label=r"$p(\theta_0)$",
                    belief_cmap="turbo",
                    belief_marker_size=62.0,
                    belief_marker_alpha=0.95,
                    belief_marker_perimeter_only=True,
                    show_colorbar=False,
                    add_start_markers=True,
                    legend=False,
                )

                # Styling request: P2 is orange and uses circular start marker (not square).
                # for ln in ax.get_lines():
                #     label = ln.get_label() or ""
                #     if "P2" in label:
                #         ln.set_color("orange")

                x0_plot = rs_rollout.x_traj[0].detach().cpu().numpy()
                p1_start = x0_plot[:2]
                p2_start = x0_plot[game.cfg.dx1 : game.cfg.dx1 + 2]
                # ax.scatter(p1_start[0], p1_start[1], marker="o", s=170, color="tab:red", edgecolors="black", zorder=7)
                # ax.scatter(p2_start[0], p2_start[1], marker="o", s=170, color="tab:orange", edgecolors="black", zorder=7)

                no_cost = float(no_entry["cost"])
                rs_cost = float(rs_entry["cost"])

                ax.text(
                    0.05,
                    0.94,
                    f"no re-solve cost: {no_cost:.3f}\n"
                    f"re-solve cost: {rs_cost:.3f}\n"
                    f"improvement: {-100 * (rs_cost - no_cost)/abs(no_cost):.2f}%",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8.7,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.9),
                    zorder=10,
                )

                ax.set_title(f"$\\theta$={float(game.theta_vals[c]):+.0f}, $p_0$={prior_np.round(2)}") #{name} |

                if r == 0 and c == 0:
                    ax.legend(fontsize=8, loc="lower right")

        # sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        # sm.set_array([])
        # cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.32, pad=-0.5)
        # cbar.set_label(r"$p(\theta_0)$")
        # plt.subplots_adjust(wspace=0.05)
        # plt.subplots_adjust(wspace=-0.3)
        plt.subplots_adjust(wspace=-0.3)
        # plt.subplots_adjust(wspace=0.04, hspace=0.05)

        # plt.tight_layout()
        axes[0, 1].set_ylabel('')
        axes[1, 1].set_ylabel('')
        axes[0, 0].set_ylabel('')
        axes[1, 0].set_ylabel('')

        axes[0, 1].set_yticklabels([])
        axes[1, 1].set_yticklabels([])
        axes[0, 0].set_yticklabels([])
        axes[1, 0].set_yticklabels([])

        # sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        # sm.set_array([])
        # cbar = fig.colorbar(sm, ax=axes[:, :], location='right', shrink=0.32, pad=0.01)
        # cbar.set_label(r"$p(\theta=-1)$")

        plt.savefig('drone_noisy_new.png', dpi=600)
        fig.savefig("cell_15_figure_0.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

        # Belief trajectories: no-resolve vs resolve (trial 0), p(theta_0)
        fig, axes = plt.subplots(len(scenarios_new), 1, figsize=(4, 2 * len(scenarios_new)), squeeze=False)

        for r, s in enumerate(scenarios_new):
            name = s["name"]
            ax = axes[r, 0]

            for type_idx, color in [(0, "black"), (1, "black")]:
                b_no = scenario_results[name]["no_resolve_trials"][type_idx][1]["rollout"]["belief_traj"].detach().cpu().numpy()
                b_rs = scenario_results[name]["resolve_trials"][type_idx][1]["rollout"]["belief_traj"].detach().cpu().numpy()

                t_no = np.linspace(0.0, float(game_cfg.T), b_no.shape[0])
                t_rs = np.linspace(0.0, float(game_cfg.T), b_rs.shape[0])

                if type_idx == 0:
                    ax.plot(t_no, b_no[:, 0], "--", color=color, linewidth=1.9, alpha=0.95, label=f"no re-solve")
                    ax.plot(t_rs, b_rs[:, 0], "-", color=color, linewidth=2.2, alpha=0.95, label=f"re-solve")

            ax.set_ylim(-0.02, 1.02)
            # ax.set_title(f"Belief trajectories | {name}")
            ax.set_xlabel("time", fontsize=16)
            ax.set_ylabel(r"belief", fontsize=16)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=12, ncol=2, loc="best")

        plt.tight_layout()
        fig.savefig("cell_16_figure_0.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

        # Payoff comparison (mean +/- std across trials): no-resolve vs resolve.
        fig, axes = plt.subplots(len(scenarios), 1, figsize=(11, 3.2 * len(scenarios)), squeeze=False)

        for r, s in enumerate(scenarios):
            name = s["name"]
            ax = axes[r, 0]

            type_ids = np.arange(game.I)
            no_means = [scenario_results[name]["no_resolve_stats"][i]["mean"] for i in range(game.I)]
            no_stds = [scenario_results[name]["no_resolve_stats"][i]["std"] for i in range(game.I)]
            rs_means = [scenario_results[name]["resolve_stats"][i]["mean"] for i in range(game.I)]
            rs_stds = [scenario_results[name]["resolve_stats"][i]["std"] for i in range(game.I)]

            width = 0.36
            ax.bar(type_ids - width / 2, no_means, width, yerr=no_stds, capsize=4, alpha=0.85, color="gray", label="no-resolve")
            ax.bar(type_ids + width / 2, rs_means, width, yerr=rs_stds, capsize=4, alpha=0.9, color="tab:green", label="resolve")

            for i in range(game.I):
                d = rs_means[i] - no_means[i]
                ax.text(i, max(no_means[i], rs_means[i]), f"Delta={d:+.3f}", ha="center", va="bottom", fontsize=8)

            ax.set_xticks(type_ids)
            ax.set_xticklabels([f"theta={float(game.theta_vals[i]):+.0f}" for i in range(game.I)])
            ax.set_ylabel("cost")
            ax.set_title(f"Payoff comparison | {name}")
            ax.grid(True, axis="y", alpha=0.25)
            ax.legend(fontsize=8, loc="best")

        plt.tight_layout()
        fig.savefig("cell_18_figure_0.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
