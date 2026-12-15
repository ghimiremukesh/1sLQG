"""Replay private-weight homing at the nominal starts."""

import os
import sys
from typing import Dict, List

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from oslqg_bench.lq.config.base_config import GameConfig, project_relative
from oslqg_bench.lq.core.action_spaces import BoxActionSpace
from oslqg_bench.lq.games.hexner_mod_game import HexnerModGame, HexnerModParams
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

device = torch.device("cpu")
CHECKPOINT_PATH = project_relative("runs/hexner_mod_amortized_long/latest.pt")

print(f"Checkpoint: {CHECKPOINT_PATH}")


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
    if not hasattr(cfg, "dtype"):
        cfg.dtype = torch.float32

    return cfg


def _parse_tuple_floats(csv_text: str):
    return tuple(float(v.strip()) for v in str(csv_text).split(",") if v.strip())


def _parse_tuple_ints(csv_text: str):
    return tuple(int(v.strip()) for v in str(csv_text).split(",") if v.strip())

payload = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
meta = payload.get("meta", {})

if "model_state_dict" not in payload:
    raise RuntimeError(
        "Checkpoint does not contain 'model_state_dict'. "
        "Please use an amortized checkpoint from train_hexner_mod_amortized.py."
    )

game_cfg = _rebuild_game_config(meta.get("game_config", {}))
args_ckpt = meta.get("args", {})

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

hexner_mod_params = HexnerModParams(
    theta_values=_parse_tuple_floats(args_ckpt.get("theta_values", "-1.0,1.0")),
    target_z=None,
    R1_scale=float(args_ckpt.get("R1_scale", 1.0)),
    R2_scale=float(args_ckpt.get("R2_scale", 0.4)),
    K1_scale=float(args_ckpt.get("K1_scale", 1.0)),
    K2_scale=float(args_ckpt.get("K2_scale", 1.0)),
)

game = HexnerModGame(cfg=game_cfg, params=hexner_mod_params, prior=None)
action_space = BoxActionSpace.from_config(game_cfg)
USE_ACTION_CLIP = False  # set True only if you explicitly want clipped rollout evaluation
PROJECT_ALPHA_ONEHOT = False  # True only for deterministic-path debugging
USE_HANDCRAFTED_CI_ALPHA = True  # CI baseline: no NN; fixed alpha + Riccati solve
ROLLOUT_SAMPLE_ACTIONS = False #(not PROJECT_ALPHA_ONEHOT)
ROLLOUT_NUM_TRIALS = 64 if ROLLOUT_SAMPLE_ACTIONS else 1
eval_action_space = action_space if USE_ACTION_CLIP else None

print(
    f"Loaded amortized checkpoint: step={meta.get('step', '?')}, "
    f"train_loss={meta.get('train_loss', '?')}, eval_loss={meta.get('eval_loss', '?')}"
)
print(f"Game: I={game_cfg.I}, K={game_cfg.K}, T={game_cfg.T}, dtype={game_cfg.dtype}")
print(f"Model hidden_dims={hidden_dims}, activation={amort_cfg.activation}, dropout={amort_cfg.dropout}")
print(f"Eval action clipping enabled: {USE_ACTION_CLIP}")
print(f"Project alpha to one-hot: {PROJECT_ALPHA_ONEHOT}")
print(f"Use handcrafted CI alpha: {USE_HANDCRAFTED_CI_ALPHA}")
print(f"Rollout sampling: {ROLLOUT_SAMPLE_ACTIONS}, trials/type={ROLLOUT_NUM_TRIALS}")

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
# x0_center = make_x0(p1x=0, p1y=0, p2x=0, p2y=0)
x0_topright = make_x0(p1x=0.2, p1y=0.6, p2x=1.2, p2y=0.8)

scenarios: List[Dict] = [
    {
        "name": "S0 balanced_center",
        "prior": torch.tensor([0.5, 0.5], device=device, dtype=dtype),
        "x0": x0_center,
        "note": "neutral geometry",
    },
    # {
    #     "name": "S1 rare_type1_center",
    #     "prior": torch.tensor([0.9, 0.1], device=device, dtype=dtype),
    #     "x0": x0_center,
    #     "note": "type-1 is rare under prior",
    # },
    # {
    #     "name": "S2 rare_type1_topright",
    #     "prior": torch.tensor([0.9, 0.1], device=device, dtype=dtype),
    #     "x0": x0_topright,
    #     "note": "same prior, different state",
    # },
    {
        "name": "S3 common_type1_topright",
        "prior": torch.tensor([0.1, 0.9], device=device, dtype=dtype),
        "x0": x0_topright,
        "note": "prior flipped",
    },
]

print("Scenarios:")
for s in scenarios:
    print(f"  {s['name']}: prior={s['prior'].tolist()}, note={s['note']}")

def rollout_total_cost(game: HexnerModGame, rollout, type_index: int) -> float:
    u = rollout.u_traj
    v = rollout.v_traj
    R_i = game.R[type_index]
    S_i = game.S[type_index]

    tau = float(game.cfg.tau)
    run_u = 0.5 * tau * torch.einsum("kd,dd,kd->k", u, R_i, u)
    run_v = 0.5 * tau * torch.einsum("kd,dd,kd->k", v, S_i, v)
    running = (run_u - run_v).sum()
    terminal = game.terminal_cost_type(type_index, rollout.x_traj[-1])
    return float((running + terminal).detach().cpu().item())


def project_alpha_onehot(alpha: torch.Tensor) -> torch.Tensor:
    """Project mixed alpha onto deterministic prototypes (argmax per row)."""
    idx = torch.argmax(alpha, dim=-1, keepdim=True)
    out = torch.zeros_like(alpha)
    out.scatter_(-1, idx, 1.0)
    return out


def estimate_rollout_cost(
    *,
    alpha_eval: torch.Tensor,
    belief_tree_eval,
    riccati_eval,
    x0_eval: torch.Tensor,
    type_index: int,
    seed_offset: int,
):
    costs = []
    first_ro = None
    for trial in range(int(ROLLOUT_NUM_TRIALS)):
        gen = None
        if ROLLOUT_SAMPLE_ACTIONS:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(game_cfg.seed) + int(seed_offset) + int(trial))

        ro = rollout_trajectory(
            game=game,
            indexer=indexer,
            belief_tree=belief_tree_eval,
            riccati_sol=riccati_eval,
            alpha=alpha_eval,
            x0=x0_eval,
            type_index=type_index,
            action_space=eval_action_space,
            sample_actions=ROLLOUT_SAMPLE_ACTIONS,
            generator=gen,
        )
        if first_ro is None:
            first_ro = ro
        costs.append(rollout_total_cost(game=game, rollout=ro, type_index=type_index))

    arr = np.asarray(costs, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return first_ro, mean, std


def build_handcrafted_complete_info_alpha(action_index: int = 0) -> torch.Tensor:
    """
    Build a fixed deterministic alpha for CI baseline (no NN).

    All types pick the same public action index; with one-hot prior this yields a
    complete-information baseline without amortization/generalization error.
    """
    if not (0 <= int(action_index) < game.I):
        raise ValueError(f"action_index must be in [0, {game.I}), got {action_index}")

    alpha_ci = torch.zeros(
        indexer.K,
        indexer.max_nodes_per_depth,
        game.I,
        game.I,
        device=device,
        dtype=game_cfg.dtype,
    )
    alpha_ci[..., int(action_index)] = 1.0
    return alpha_ci


def evaluate_scenario(prior: torch.Tensor, x0: torch.Tensor):
    with torch.no_grad():
        alpha_tree = model.single_alpha(x0=x0, p0=prior)
        if PROJECT_ALPHA_ONEHOT:
            alpha_tree = project_alpha_onehot(alpha_tree)

    loss, details = primal_objective_from_alpha(
        game=game,
        alpha=alpha_tree,
        indexer=indexer,
        x0=x0,
        p0=prior,
        action_space=eval_action_space,
        return_details=True,
    )

    belief_tree = details["belief_tree"]
    riccati_sol = details["riccati_solution"]

    out = {
        "root_loss": float(loss.detach().cpu().item()),
        "alpha": alpha_tree,
        "belief_tree": belief_tree,
        "riccati_sol": riccati_sol,
        "rollouts": {},
        "complete_info": {},
    }

    alpha_ci_handcrafted = None
    if USE_HANDCRAFTED_CI_ALPHA:
        alpha_ci_handcrafted = build_handcrafted_complete_info_alpha(action_index=0)

    for type_idx in range(game.I):
        # rollout under scenario prior (mean over trials if sampling enabled)
        ro, cost_policy, cost_policy_std = estimate_rollout_cost(
            alpha_eval=alpha_tree,
            belief_tree_eval=belief_tree,
            riccati_eval=riccati_sol,
            x0_eval=x0,
            type_index=type_idx,
            seed_offset=10000 + 1000 * int(type_idx),
        )

        # complete-information rollout with exact one-hot prior on true type
        prior_ci = torch.zeros_like(prior)
        prior_ci[type_idx] = 1.0

        if USE_HANDCRAFTED_CI_ALPHA:
            alpha_ci = alpha_ci_handcrafted
        else:
            with torch.no_grad():
                alpha_ci = model.single_alpha(x0=x0, p0=prior_ci)
                if PROJECT_ALPHA_ONEHOT:
                    alpha_ci = project_alpha_onehot(alpha_ci)

        loss_ci, details_ci = primal_objective_from_alpha(
            game=game,
            alpha=alpha_ci,
            indexer=indexer,
            x0=x0,
            p0=prior_ci,
            action_space=eval_action_space,
            return_details=True,
        )

        ro_ci, cost_ci, cost_ci_std = estimate_rollout_cost(
            alpha_eval=alpha_ci,
            belief_tree_eval=details_ci["belief_tree"],
            riccati_eval=details_ci["riccati_solution"],
            x0_eval=x0,
            type_index=type_idx,
            seed_offset=20000 + 1000 * int(type_idx),
        )

        out["rollouts"][type_idx] = {
            "rollout": ro,
            "cost": cost_policy,
            "cost_std": float(cost_policy_std),
            "n_rollouts": int(ROLLOUT_NUM_TRIALS),
            "alpha": alpha_tree,
        }
        out["complete_info"][type_idx] = {
            "prior": prior_ci,
            "rollout": ro_ci,
            "cost": cost_ci,
            "cost_std": float(cost_ci_std),
            "n_rollouts": int(ROLLOUT_NUM_TRIALS),
            "root_loss": float(loss_ci.detach().cpu().item()),
        }

    return out


scenario_results = {}
for s in scenarios:
    print(f"Running {s['name']}")
    scenario_results[s["name"]] = evaluate_scenario(prior=s["prior"], x0=s["x0"])

print("Done.")

if __name__ == "__main__":
    rows = []
    for s in scenarios:
        name = s["name"]
        res = scenario_results[name]
        for type_idx in range(game.I):
            rows.append(
                {
                    "Scenario": name,
                    "Type": type_idx,
                    "Prior": [round(float(x), 3) for x in s["prior"].detach().cpu().tolist()],
                    "Root objective": round(res["root_loss"], 4),
                    "Policy cost": round(res["rollouts"][type_idx]["cost"], 4),
                    "Policy cost std": round(res["rollouts"][type_idx].get("cost_std", 0.0), 4),
                    "Complete-info cost": round(res["complete_info"][type_idx]["cost"], 4),
                    "Complete-info cost std": round(res["complete_info"][type_idx].get("cost_std", 0.0), 4),
                    "Policy - CI": round(res["rollouts"][type_idx]["cost"] - res["complete_info"][type_idx]["cost"], 4),
                }
            )

    summary_df = pd.DataFrame(rows)

    agg_rows = []
    for s in scenarios:
        name = s["name"]
        res = scenario_results[name]
        p0 = s["prior"].detach().cpu().numpy()
        policy_pw = sum(float(p0[i]) * float(res["rollouts"][i]["cost"]) for i in range(game.I))
        ci_pw = sum(float(p0[i]) * float(res["complete_info"][i]["cost"]) for i in range(game.I))
        agg_rows.append(
            {
                "Scenario": name,
                "Prior": [round(float(x), 3) for x in p0.tolist()],
                "Root objective": round(float(res["root_loss"]), 4),
                "Prior-weighted policy cost": round(policy_pw, 4),
                "Prior-weighted CI cost": round(ci_pw, 4),
                "Policy - CI (pw)": round(policy_pw - ci_pw, 4),
                "Root - Policy(pw)": round(float(res["root_loss"]) - policy_pw, 4),
            }
        )

    agg_df = pd.DataFrame(agg_rows)
    print("Scenario-level prior-weighted comparison:")
    print(agg_df.to_string(index=False))

    obj_rows = []
    for s in scenarios:
        name = s["name"]
        res = scenario_results[name]
        p0 = s["prior"].detach().cpu().numpy()
        ci_root_pw = sum(float(p0[i]) * float(res["complete_info"][i]["root_loss"]) for i in range(game.I))
        obj_rows.append(
            {
                "Scenario": name,
                "Prior": [round(float(x), 3) for x in p0.tolist()],
                "J_incomplete(root)": round(float(res["root_loss"]), 6),
                "J_complete_info(expected root)": round(ci_root_pw, 6),
                "J_inc - J_ci": round(float(res["root_loss"]) - ci_root_pw, 6),
            }
        )

    obj_df = pd.DataFrame(obj_rows)
    print("\nObjective-space expected comparison (use this for claims):")
    print(obj_df.to_string(index=False))

    summary_df

    num_rows = len(scenarios)
    num_cols = game.I
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(14, 5*num_rows), squeeze=False, sharex=True, sharey=True)

    norm = plt.Normalize(vmin=0.0, vmax=1.0)
    cmap = plt.cm.get_cmap("turbo")

    for r, s in enumerate(scenarios):
        name = s["name"]
        prior_np = s["prior"].detach().cpu().numpy()
        res = scenario_results[name]

        root_inc = float(res["root_loss"])
        root_ci = sum(float(prior_np[i]) * float(res["complete_info"][i]["root_loss"]) for i in range(game.I))
        root_delta = root_inc - root_ci

        for c in range(num_cols):
            ax = axes[r, c]

            ro = res["rollouts"][c]["rollout"]
            policy_cost = res["rollouts"][c]["cost"]

            ro_ci = res["complete_info"][c]["rollout"]
            ci_cost = res["complete_info"][c]["cost"]

            plot_hexner_mod_context(ax=ax, game=game, legend=(r == 0 and c == 0))
            plot_hexner_mod_trajectory(
                ax=ax,
                game=game,
                rollout=ro_ci,
                label_prefix=f"Comp.",
                line_style="--",
                line_width=1.8,
                alpha=0.95,
                show_context=False,
                show_belief_markers=False,
                add_start_markers=False,
                legend=False,
            )
            plot_hexner_mod_trajectory(
                ax=ax,
                game=game,
                rollout=ro,
                label_prefix=f"Incomp.",
                line_style="-",
                line_width=2.3,
                alpha=1.0,
                show_context=False,
                show_belief_markers=False,
                belief_component=0,
                belief_label=r"$p(\theta_0)$",
                belief_cmap="turbo",
                belief_marker_size=65.0,
                belief_marker_alpha=0.95,
                belief_marker_perimeter_only=True,
                show_colorbar=False,
                add_start_markers=True,
                legend=(r == 0 and c == 0),
            )

            ax.text(
                0.05,
                0.94,
                f"incomplete-info cost: {policy_cost:.3f}\n"
                f"complete-info cost: {ci_cost:.3f}\n"
                # f"GT cost: {gt_cost:.3f}",
                f"improvement: {-100*(policy_cost - ci_cost)/abs(ci_cost):.2f}%",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.9),
                zorder=10,
            )

            #-0.098088 0.002302            0.107933        0.061809   0.061810
            # if r == 0 and c == 1:
            #     ax.text(
            #         -0.24,
            #         0.8,
            #         f"$\\mathbf{{E}}$[cost$_{{inc}}$]: {0.106914:.4f}\n"
            #         f"cost$_{{c}}$: {0.143968:.4f}\n"
            #         f"Δcost: {0.106914 - 0.143968:.4f}",
            #         transform=ax.transAxes,
            #         ha="left",
            #         va="bottom",
            #         fontsize=9,
            #         bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", alpha=0.9),
            #         zorder=10,
            #     )
            # if r == 1 and c == 1:
            #     ax.text(
            #         -0.24,
            #         0.8,
            #         f"$\\mathbf{{E}}$[cost$_{{inc}}$]: {-0.098088:.4f}\n"
            #         f"cost$_{{c}}$: {0.061810:.4f}\n"
            #         f"Δcost: {-0.098088 - 0.061810:.4f}",
            #         transform=ax.transAxes,
            #         ha="left",
            #         va="bottom",
            #         fontsize=9,
            #         bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", alpha=0.9),
            #         zorder=10,
            #     )

            ax.set_title(
                f"θ={float(game.theta_vals[c]):+.0f}, $p_0$={prior_np.round(2)}",
                fontsize=11,
            )

    # sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    # sm.set_array([])
    # cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.32, pad=0.02)
    # cbar.set_label(r"$p(\theta_0)$")
    plt.subplots_adjust(wspace=-0.3)
    axes[0, 1].set_ylabel('')
    axes[1, 1].set_ylabel('')

    plt.savefig('drone_1.png', dpi=600)
    fig.savefig("cell_08_figure_0.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(len(scenarios), 1, figsize=(4, 2 * len(scenarios)), squeeze=False)

    for r, s in enumerate(scenarios):
        name = s["name"]
        ax = axes[r, 0]

        for type_idx, color in [(0, "black"), (1, "black")]:
            b_no = scenario_results[name]['rollouts'][type_idx]["rollout"].belief_traj.detach().cpu().numpy()
            # b_rs = scenario_results[name]['rollouts'][type_idx]["rollout"].belief_traj.detach().cpu().numpy()

            t_no = np.linspace(0.0, float(game_cfg.T), b_no.shape[0])
            # t_rs = np.linspace(0.0, float(game_cfg.T), b_rs.shape[0])

            if type_idx == 1:
                ax.plot(t_no, b_no[:, 0], "-", color=color, linewidth=2, label=f"$\\theta={2*type_idx-1}$, $p(\\theta=-1)$")
            # ax.plot(t_rs, b_rs[:, 0], "-", color=color, linewidth=2.2, alpha=0.95, label=f"type={type_idx} resolve")

        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("time", fontsize=16)
        ax.set_ylabel("belief", fontsize=16)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=16, ncol=2, loc="best")

    plt.tight_layout()
    plt.savefig('belief_case_2.png', dpi=600)
    fig.savefig("cell_09_figure_0.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
