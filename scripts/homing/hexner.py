"""Load the adjoint checkpoint and compute the discrete homing reference."""

import os
import math
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

import numpy as np
import torch
from torch import Tensor
import matplotlib.pyplot as plt


# For nice plots
plt.rcParams["figure.figsize"] = (6, 6)
plt.rcParams["axes.grid"] = True
plt.rcParams["font.size"] = 12

device = torch.device("cpu")
dtype = torch.float32  # use double for smoother Riccati integration

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import Tensor


# --- Continuous-time dynamics and targets ------------------------------------

def hexner_continuous_AB(
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Tensor, Tensor]:
    """
    Continuous-time 2D double-integrator dynamics for a single player:
        x = [px, py, vx, vy]^T
        dot px = vx
        dot py = vy
        dot vx = ux
        dot vy = uy
    so that xdot = A x + B u.
    """
    A = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=dtype,
        device=device,
    )
    B = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=dtype,
        device=device,
    )
    return A, B


def hexner_targets_and_initial_states(
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
):
    """
    Hexner 2D configuration:

      - Targets at (0, +1) and (0, -1) in position space.
      - P1 starts at (-1, 0) with zero velocity.
      - P2 starts at (+1, 0) with zero velocity.
      - z is the base target direction; z * theta toggles between (0,1,0,0)
        and (0,-1,0,0) for theta in {-1,+1}.
    """
    z = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=dtype, device=device)

    x1_0 = torch.tensor([-1, 0.0, 0.0, 0.0], dtype=dtype, device=device)
    x2_0 = torch.tensor([+1, 0.0, 0.0, 0.0], dtype=dtype, device=device)

    theta_vals = torch.tensor([-1.0, 1.0], dtype=dtype, device=device)
    return z, x1_0, x2_0, theta_vals

# --- Loss and terminal matrices ----------------------------------------------

def hexner_loss_matrices(
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
):
    """
    Quadratic running costs and terminal state penalties.

    Running effort:
        R1 = diag(0.05, 0.025)
        R2 = diag(0.05, 0.10)

    Terminal penalties:
        K1_T = K2_T = diag(1, 1, 0, 0)
    """
    R1 = torch.diag(torch.tensor([0.05, 0.025], dtype=dtype, device=device))
    R2 = torch.diag(torch.tensor([0.05, 0.10], dtype=dtype, device=device))

    K_pos = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=dtype, device=device)
    K1_T = torch.diag(K_pos)
    K2_T = torch.diag(K_pos)

    return R1, R2, K1_T, K2_T

# --- Riccati and Phi integration ---------------------------------------------

def integrate_riccati_backward(
    A: Tensor,
    B: Tensor,
    R: Tensor,
    K_T: Tensor,
    T: float,
    num_steps: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Tensor, Tensor]:
    """
    Backward Euler integration of the continuous-time Riccati ODE
        Kdot = -A^T K - K A + K B R^{-1} B^T K
    from t = T down to t = 0, with step dt = T / num_steps.

    Returns:
        t_grid: (K+1,) ascending from ~0 to T
        K_grid: (K+1, dx, dx) aligned with t_grid
    """
    dt = T / float(num_steps)
    inv_R = torch.inverse(R)

    K = K_T.clone().to(dtype=dtype, device=device)
    t = float(T)

    K_list = [K.clone()]
    t_list = [t]

    for _ in range(num_steps):
        K_dot = -(A.T @ K + K @ A) + K @ B @ inv_R @ B.T @ K
        K = K - dt * K_dot
        t = t - dt
        K_list.append(K.clone())
        t_list.append(t)

    K_grid = torch.stack(list(reversed(K_list)), dim=0)
    t_grid = torch.tensor(list(reversed(t_list)), dtype=dtype, device=device)
    return t_grid, K_grid


def integrate_phi_backward(
    A: Tensor,
    T: float,
    num_steps: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Tensor, Tensor]:
    """
    Backward Euler integration of Phi-dot = A Phi, Phi(T) = I,
    from t = T down to t = 0.
    """
    dt = T / float(num_steps)

    Phi = torch.eye(A.shape[0], dtype=dtype, device=device)
    t = float(T)

    Phi_list = [Phi.clone()]
    t_list = [t]

    for _ in range(num_steps):
        Phi_dot = A @ Phi
        Phi = Phi - dt * Phi_dot
        t = t - dt
        Phi_list.append(Phi.clone())
        t_list.append(t)

    Phi_grid = torch.stack(list(reversed(Phi_list)), dim=0)
    t_grid = torch.tensor(list(reversed(t_list)), dtype=dtype, device=device)
    return t_grid, Phi_grid

# --- d_j(t) and t_r ----------------------------------------------------------

def compute_d_series(
    z: Tensor,
    Phi_grid: Tensor,
    K_grid: Tensor,
    B: Tensor,
    R: Tensor,
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
) -> Tensor:
    """
    d(t_k) = z^T Φ(t_k)^T K(t_k) B R^{-1} B^T K(t_k)^T Φ(t_k) z
    evaluated on the grid (t_k).
    """
    inv_R = torch.inverse(R)
    d_vals: list[float] = []

    for Phi, K in zip(Phi_grid, K_grid):
        M = Phi.T @ K @ B @ inv_R @ B.T @ K.T @ Phi
        d_vals.append((z @ (M @ z)).item())

    return torch.tensor(d_vals, dtype=dtype, device=device)


def compute_tr_from_d(
    t_grid: Tensor,
    d1: Tensor,
    d2: Tensor,
) -> Tuple[float, Tensor]:
    """
    Approximate F(t_k) = ∫_0^{t_k} (d1(s) - d2(s)) ds by a left Riemann sum,
    and return
        t_r = argmin_k F(t_k).
    """
    assert t_grid.ndim == 1
    assert d1.shape == t_grid.shape == d2.shape

    dt = float(t_grid[1] - t_grid[0])
    delta = d1 - d2

    F_vals = [0.0]
    for k in range(1, len(t_grid)):
        F_vals.append(F_vals[-1] + delta[k - 1].item() * dt)

    F = torch.tensor(F_vals, dtype=d1.dtype, device=d1.device)
    idx_min = int(torch.argmin(F).item())
    tr = float(t_grid[idx_min].item())
    return tr, F

def discrete_lqr(Ad, Bd, Q, R, Qf, N):
    """
    Compute K_k matrices for a finite horizon discrete-time LQR problem.

    Parameters:
    A (np.ndarray): Discrete-time system matrix.
    B (np.ndarray): Discrete-time input matrix.
    Q (np.ndarray): Discrete-time State cost matrix.
    R (np.ndarray): Discrete-time Input cost matrix.
    Qf (np.ndarray): Final state cost matrix.
    dt (float): Sampling time.
    N (int): Number of time steps.

    Returns:
    list: A list of K_k matrices.
    """
    # Discretize the cost matrices
    Qd = Q
    Rd = R

    # Initialize the list for K_k matrices
    K_matrices = []

    # Initialize P_N
    Pk = Qf

    # Backward recursion to compute P_k and K_k
    for k in range(N, 0, -1):
        Fk = torch.linalg.inv(Rd + Bd.T @ Pk @ Bd) @ Bd.T @ Pk @ Ad
        Pk = Fk.T @ Rd @ Fk + (Ad - Bd @ Fk).T @ Pk @ (Ad - Bd @ Fk)
        K_matrices.insert(0, Fk)

    return K_matrices

# --- Ground truth dataclass and computation ----------------------------------

@dataclass
class GroundTruthHexnerDiscrete:
    t_grid: Tensor             # (K+1,)
    tr: float
    K1_grid: Tensor            # (K+1, dx, dx)
    K2_grid: Tensor            # (K+1, dx, dx)
    x1_paths: Dict[float, Tensor]  # θ -> (K+1, dx)
    x2_paths: Dict[float, Tensor]  # θ -> (K+1, dx)
    u1_paths: Dict[float, Tensor]  # θ -> (K, du)
    u2_paths: Dict[float, Tensor]  # θ -> (K, du)


def compute_hexner_ground_truth_discrete(
    T: float,
    K: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
) -> GroundTruthHexnerDiscrete:
    """
    Compute full ground-truth Hexner object on a grid with step τ = T/K:
      - Riccati K1, K2 and Phi,
      - d1, d2, F, tr,
      - trajectories x1, x2 and controls u1, u2 for both θ in {-1,+1}.
    """

    # Riccati and Phi
    tau = torch.tensor(T/float(K))
    A = torch.eye(4) + torch.tensor([[0, 0, tau, 0], [0, 0, 0, tau], [0, 0, 0, 0], [0, 0, 0, 0]])
    B = torch.tensor([[0.5 * tau ** 2, 0], [0, 0.5 * tau ** 2], [tau, 0], [0, tau]])
    Qf = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    Q = torch.zeros((4, 4))
    N = K
    R1 = torch.tensor([[0.05, 0], [0, 0.025]]) * tau
    R2 = torch.tensor([[0.05, 0], [0, 0.1]]) * tau

    K1 = discrete_lqr(A.to(dtype=dtype), B.to(dtype=dtype), Q.to(dtype=dtype), R1.to(dtype=dtype), Qf.to(dtype=dtype), N)
    K2 = discrete_lqr(A.to(dtype=dtype), B.to(dtype=dtype), Q.to(dtype=dtype), R2.to(dtype=dtype), Qf.to(dtype=dtype), N)

    K1_grid = K1
    K2_grid = K2

    R1, R2, K1_T, K2_T = hexner_loss_matrices(dtype=dtype, device=device)

    z, x1_0, x2_0, theta_values = hexner_targets_and_initial_states(dtype=dtype, device=device)

    # Ensure grids match
    # t1, _ = integrate_riccati_backward(A, B, R1, K1_T, T, K, dtype=dtype, device=device)
    # assert torch.allclose(t1, t2) and torch.allclose(t1, t_phi)
    # t_grid = t1

    # d1, d2 and F
    # d1 = compute_d_series(z, Phi_grid, K1_grid, B, R1, dtype=dtype, device=device)
    # d2 = compute_d_series(z, Phi_grid, K2_grid, B, R2, dtype=dtype, device=device)
    # tr, F = compute_tr_from_d(t_grid, d1, d2)
    tr = 0.5 # we know this from above; just use it directly
    t_grid = torch.arange(0, T+1e-4, tau)

    dt = T / float(K)
    dx = A.shape[0]
    du = B.shape[1]
    # inv_R1 = torch.inverse(R1)
    # inv_R2 = torch.inverse(R2)

    x1_paths: Dict[float, Tensor] = {}
    x2_paths: Dict[float, Tensor] = {}
    u1_paths: Dict[float, Tensor] = {}
    u2_paths: Dict[float, Tensor] = {}

    for theta in theta_values.tolist():
        theta_scalar = float(theta)

        x1 = torch.empty((K + 1, dx), dtype=dtype, device=device)
        x2 = torch.empty((K + 1, dx), dtype=dtype, device=device)
        u1 = torch.empty((K, du), dtype=dtype, device=device)
        u2 = torch.empty((K, du), dtype=dtype, device=device)

        x1[0, :] = x1_0
        x2[0, :] = x2_0

        for k in range(K):
            t_k = float(t_grid[k].item())
            K1_k = K1_grid[k]
            K2_k = K2_grid[k]

            # tilde θ_j(t_k)
            if t_k <= tr:
                th1 = 0.0
                th2 = 0.0
            else:
                th1 = theta_scalar
                th2 = theta_scalar
            # Controls

            u1_k = -K1_k @ (x1[k, :] - torch.tensor([0, th1, 0, 0]))
            u2_k = -K2_k @(x2[k, :] - torch.tensor([0, th2, 0, 0]))
            u1[k, :] = u1_k
            u2[k, :] = u2_k

            # Forward Euler dynamics
            x1[k + 1, :] = (A @ x1[k, :] + B @ u1_k.T)
            x2[k + 1, :] = (A @ x2[k, :] + B @ u2_k.T)

        x1_paths[theta_scalar] = x1
        x2_paths[theta_scalar] = x2
        u1_paths[theta_scalar] = u1
        u2_paths[theta_scalar] = u2

    return GroundTruthHexnerDiscrete(
        t_grid=t_grid,
        tr=tr,
        K1_grid=K1_grid,
        K2_grid=K2_grid,
        x1_paths=x1_paths,
        x2_paths=x2_paths,
        u1_paths=u1_paths,
        u2_paths=u2_paths,
    ), theta_values


from oslqg_bench.lq.config.base_config import GameConfig, project_relative
from oslqg_bench.lq.games.hexner_game import HexnerGame, HexnerParams
from oslqg_bench.lq.core.action_spaces import BoxActionSpace
from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer
from oslqg_bench.lq.outer_opt.alpha_param import AlphaParam, AlphaParamConfig
from oslqg_bench.lq.outer_opt.checkpointing import load_checkpoint, CheckpointMeta
from oslqg_bench.lq.outer_opt.objective_primal_adjoint import primal_objective_adjoint as primal_objective
from oslqg_bench.lq.tree.belief_tree import build_belief_tree
from oslqg_bench.lq.tree.averaged_costs import compute_averaged_costs
from oslqg_bench.lq.tree.riccati_tree import riccati_backward
from oslqg_bench.lq.tree.rollout import rollout_trajectory, RolloutResult

# ---- Set this path to a best checkpoint from train_hexner_primal.py ----
# CHECKPOINT_PATH = project_relative("runs/hexner_primal_test_tree_2/checkpoint_step_000999.pt")

CHECKPOINT_PATH = project_relative("runs/hexner_primal_adjoint_test/checkpoint_step_001999.pt")

# 1) Load checkpoint payload as a raw dict to rebuild configs
payload = torch.load(CHECKPOINT_PATH, map_location="cpu")
meta_dict = payload.get("meta", {})

meta = CheckpointMeta(
    step=int(meta_dict.get("step", 0)),
    loss=float(meta_dict.get("loss", 0.0)),
    game_config=meta_dict.get("game_config", {}),
    training_config=meta_dict.get("training_config", {}),
)

# 2) Rebuild GameConfig from dict
def rebuild_game_config(meta_game_cfg: dict) -> GameConfig:
    cfg = GameConfig()
    for k, v in meta_game_cfg.items():
        setattr(cfg, k, v)
    if not hasattr(cfg, "dx"):
        cfg.dx = cfg.dx1 + cfg.dx2
    if not hasattr(cfg, "tau") and hasattr(cfg, "T") and hasattr(cfg, "K"):
        cfg.tau = cfg.T / cfg.K
    if not hasattr(cfg, "dtype"):
        cfg.dtype = torch.float32
    cfg.device_resolved = torch.device(getattr(cfg, "device", "cpu"))
    return cfg


game_cfg = rebuild_game_config(meta.game_config)
print("Loaded GameConfig from checkpoint:")
print(game_cfg)

game_cfg.device = "cpu"
game_cfg.device_resolved = torch.device("cpu")

# 3) Build indexer and α-module with correct I, K
indexer = FullIaryTreeIndexer(I=game_cfg.I, K=game_cfg.K)
alpha_module = AlphaParam(
    indexer=indexer,
    alpha_cfg=AlphaParamConfig(),
    dtype=game_cfg.dtype,
    device=game_cfg.device_resolved,
)

# 4) Load logits into AlphaParam
_ = load_checkpoint(
    ckpt_path=CHECKPOINT_PATH,
    alpha_module=alpha_module,
    optimizer=None,
    map_location=game_cfg.device_resolved,
)

# 5) Rebuild the Hexner game and compute primal objective
hexner_params = HexnerParams()
game = HexnerGame(cfg=game_cfg, params=hexner_params)
action_space = BoxActionSpace.from_config(game_cfg)

loss, details = primal_objective(
    game=game,
    alpha_module=alpha_module,
    indexer=indexer,
    x0=None,
    p0=None,
    action_space=action_space,
    return_details=True,
)

print(f"Loaded α from checkpoint with primal loss = {float(loss.item()):.6f}")

# The adjoint objective returns lightweight details; rebuild full Riccati
# details for rollout cells that expect `riccati_solution`.
if "riccati_solution" not in details:
    alpha_tensor = details["alpha"]
    p0_used = game.default_prior()
    belief_tree_full = build_belief_tree(alpha=alpha_tensor, p0=p0_used, indexer=indexer)
    avg_costs_full = compute_averaged_costs(game=game, belief_tree=belief_tree_full)
    riccati_sol_full = riccati_backward(
        game=game,
        belief_tree=belief_tree_full,
        avg_costs=avg_costs_full,
        action_space=action_space,
    )
    details["belief_tree"] = belief_tree_full
    details["avg_costs"] = avg_costs_full
    details["riccati_solution"] = riccati_sol_full

list(details.keys())

T, K = game.cfg.T, 100

gt_discrete, theta_vals_discrete = compute_hexner_ground_truth_discrete(T=T, K=K, dtype=dtype, device=device)

theta_vals = theta_vals_discrete

belief_tree = details["belief_tree"]
riccati_sol = details["riccati_solution"]
alpha_tensor = details["alpha"]  # α values on the tree

learned_rollouts: Dict[float, RolloutResult] = {}

generator = torch.Generator(device=game_cfg.device_resolved)
generator.manual_seed(game_cfg.seed)

for type_idx, theta in enumerate(theta_vals.tolist()):
    ro = rollout_trajectory(
        game=game,
        indexer=indexer,
        belief_tree=belief_tree,
        riccati_sol=riccati_sol,
        alpha=alpha_tensor,
        x0=game.default_initial_state(),  # should match our (-1,0) and (1,0) setup
        type_index=type_idx,
        action_space=action_space,
        sample_actions=False,  # deterministic argmax over α
        generator=generator,
    )
    learned_rollouts[theta] = ro

learned_rollouts
