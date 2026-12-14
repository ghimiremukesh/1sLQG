# Simulator benchmarks

P1 minimizes the episode cost and privately observes the payoff type. Both players choose their controls from the public state and the history of completed steps. The simulator applies the controls together and publishes them for the next decision. P2 starts from the prior. Its first opportunity to act on information in P1’s first control is the second decision.

| Task ID | Native environment and adaptation | Decisions | Hardware |
| --- | --- | --- | --- |
| `navigation` | MPE2 Simple Adversary. One informed agent, one opponent, and two fixed candidate landmarks. The terminal cost is the difference in squared distances to the target. | 25 at 10 Hz | CPU |
| `cartpole` | safe-control-gym CartPole. Both types have the same upright goal. P1’s force penalty differs by a factor of four. P1 and P2 apply up to 6 N and 1.5 N. Out-of-bounds states terminate the episode. | 50 at 25 Hz | CPU |
| `flight-bullet` | gym-pybullet-drones `CtrlAviary`. Two Crazyflies receive velocity commands. Terminal cost trades squared goal error against squared separation, with separation weight 0.35. | 30 at 10 Hz | CPU |
| `flight-landing` | Supplemental PyBullet payoff comparison. The private type chooses the target and horizontal accuracy weights. Both vehicles aim at the same destination. | 30 at 10 Hz | CPU |
| `flight-isaac` (optional) | Isaac Lab Quadcopter on Isaac Sim. Two native Crazyflie articulations share one PhysX scene. This engine uses the same starts, targets, costs, planning model, and velocity-to-wrench tracker as Bullet. | 30 at 10 Hz | Linux x86-64 and an Isaac Sim 5.1-supported GPU with RT cores |
| `manipulation` | robosuite `TwoArmLift` on MuJoCo. Two opposed Pandas grasp a handled pot. The private target defines a displacement and yaw. Reset aligns each gripper with its bar, closes it, and checks the native bilateral contacts. | 32 at 20 Hz | CPU physics. Native rendering requires an OpenGL context. |

Costs include signed quadratic command effort. Both players observe positions and velocities in navigation and flight, the four-dimensional CartPole state, and pot pose plus both end-effector positions in manipulation. The public targets and initial prior are known. Each episode draws its type once. The executable game specification gives the matrices, controller bounds, targets, and time steps. [Task definitions](../oslqg_bench/tasks.py) · [Native adapters](../oslqg_bench/engines.py) · [Isaac adapter](../oslqg_bench/isaac.py)

Upstream implementations are available from [MPE2](https://mpe2.farama.org/environments/simple_adversary/), [safe-control-gym](https://github.com/utiasDSL/safe-control-gym), [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones), [Isaac Lab](https://github.com/isaac-sim/IsaacLab/tree/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/direct/quadcopter), and [robosuite](https://robosuite.ai/docs/modules/environments.html#two-arm-lifting).

## CartPole dynamics

The baseline uses the exact zero-order hold of the continuous thin-pole
linearization around upright. The optional substep diagnostic uses the
same thin pole with four semi-implicit steps. Neither changes the 50
decisions or the two-second game.

The [interior plant equations](../oslqg_bench/cartpole.py) use Bullet's
center-of-mass inertia for a pole of length 1 m and width 0.05 m. With
pole mass 0.1 kg the inertia is 0.0083541667 kg m². We solve the coupled
cart and angular acceleration equations at each 0.01 s substep, updating
velocities before positions. The command is held at 6u + 1.5v newtons.
The simulator adapter enforces physical limits. Each game runs to its specified terminal time.

Run `python -m experiments.cartpole_plant` after installing the CartPole
dependencies. The check compares the two state coordinates, their
velocities and both command derivatives at upright using two central
difference step sizes. It also replays 128 independent one-step
transitions in the headless simulator with bounded commands. This checks
the transition at interior states and does not establish policy quality
over an episode.

## Flight comparison

The [coupled flight](results/flight-bullet.md) and [landing approach](results/flight-landing.md) reports include held-out comparisons, separate fixed-tree experiments and reproduction files.

Use `flight-bullet` for the flight column. P1 minimizes squared terminal target error minus 0.35 times squared inter-vehicle separation, plus signed effort. In `flight-landing`, replace the terminal term by the difference of weighted squared target errors for P1 and P2. The diagonal weights are (1, 20, 1) for the left goal and (20, 1, 1) for the right. The same private bit selects both the destination and the high-precision axis.

Both games use two vehicles in PyBullet DIRECT, the same initial distribution, velocity tracker, altitude target, action bounds and a three-second duration. Both players issue 30 commands at 0.1 s intervals, including after ground contact. Each step costs $0.05(0.18\|u\|^2-0.60\|v\|^2)$ before the terminal term. These are approach objectives at a fixed target altitude of 0.85 m. There is no touchdown event. The comparison changes both P2’s objective and the terminal weights, so it cannot identify a weight-only effect. Pair scenarios across games and compare learned, immediate and type-independent signaling **within** each payoff. Use separate training runs and opponent banks. Report the change in cost relative to immediate revelation, first posterior, both goal errors and separation.

## Installation

For a CPU task, pass its ID to the installer. To install all four CPU engines together, run the following from the repository root. Use the activated Python for training. `uv run --no-sync` also preserves the optional simulator packages.

```bash
bash scripts/install_simulator.sh cpu
source .venv/bin/activate
python -m pytest -q
```

The installer uses Python 3.12 and the locked PyTorch stack. Two upstream research packages declare dependencies for their entire controller collections. The installer pins their Git revisions and installs the dependencies used by these adapters explicitly. On Apple Silicon it selects the arm64 PyBullet wheel. On Linux the upstream PyBullet distribution can require a C++ compiler and Python development headers. Headless Linux MuJoCo rendering uses EGL, or `MUJOCO_GL=osmesa` with Mesa installed. Training uses numerical observations throughout.

**A100 and H100.** For `navigation`, `cartpole`, `flight-bullet`, and `manipulation`, the simulator runs on CPU. The default policy device is also CPU. On a Linux node with CUDA-enabled PyTorch, pass `--device cuda:0` to train or evaluate a policy on an A100 or H100. These runs still need CPU cores for rollouts.

**Optional Isaac Lab replication.** The `flight-isaac` adapter launches Isaac Sim 5.1 even for headless state-only training. NVIDIA lists the A100 and H100 as unsupported because both lack ray-tracing (RT) cores. For this flight replication, use a supported GPU such as a GeForce RTX 4080 (16 GB). Use the NVIDIA compatibility checker to verify the GPU and driver, and allocate at least 32 GB of host RAM and SSD space for Kit and its assets. The CPU environments were exercised on Apple Silicon. The Isaac adapter awaits validation on compatible hardware. [Isaac Sim 5.1 requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html) · [Isaac Lab installation](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/index.html)

The Isaac installation uses a separate Python 3.11 environment on Ubuntu.

```bash
# Run from the 1sLQG checkout. Keep IsaacLab in a sibling directory.
conda create -n oslqg-isaac python=3.11 -y
conda activate oslqg-isaac
python -m pip install --upgrade pip
python -m pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
git clone --branch v2.3.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
(cd ../IsaacLab && ./isaaclab.sh --install none)
python -m pip install scipy matplotlib pillow
python -m oslqg_bench train --task flight-isaac --method riccati --updates 1 --episodes 1 --contexts 1 --steps 4 --depth 2 --output runs/isaac-check.pt
python -m oslqg_bench evaluate --checkpoint runs/isaac-check.pt --scenarios 1 --opponents myopic --trace --output runs/isaac-check.json
```

Run from the checkout in the activated Isaac environment so Python finds the package without changing Kit’s Torch build. The first launch may prompt for NVIDIA’s license and download the upstream Crazyflie USD. The simulator uses visible GPU 0. `--device` controls policy computation independently. Use a separate process for each Isaac command.

## Policies

| Method | Training and execution |
| --- | --- |
| `riccati` | Fits a state/prior-conditioned signaling network by differentiating the finite-tree LQ value. Each decision recomputes feedback for the current state and posterior. |
| `extragradient` | Uses the same signaling network, initialization, tree and exploration protocol. Each backward stage approximates the linear saddle system by diagonally scaled extragradient iterations. `--inner` sets the iteration count. |
| `cams` | Adaptation of CAMS-MPC with separate continuous-control networks and signaling logits. Training uses descent on the logits and P1 controls and ascent on P2 controls. At execution, `--online 8` jointly refines these variables using gradient descent/ascent with moving quadratic regularization centers. This implementation uses the common reduced planning model. [CAMS-MPC](https://arxiv.org/abs/2502.00560) |
| `ppo` | Alternating self-play with two clipped-PPO actor–critics. The policies condition on the public posterior. P1 also receives its type. |
| `recurrent` | Alternating adversarial PPO with separate GRUs. Each sees the initial prior and its public observation/action history. P1 receives its type at the policy head. Training backpropagates through each complete episode. |

The planners fit their networks using public contexts collected in the native simulator under exploratory controls and randomized priors. Planner training loss uses the reduced dynamics. Evaluation cost always uses the native trajectory. Both flight engines expose velocity commands in each world axis. Bullet allocates the wrench to bounded rotor speeds. Isaac applies the tracked wrench to the vehicle body. The maintained-grasp model approximates small pot motions locally. The native grasp can break during play, which is counted in the metrics.

Tree policies execute bounded prototype commands. If clipping leaves two commands less than 0.002 apart in every coordinate, the controller separates their first coordinates by 0.004. The scorer uses the executed commands. P2 updates its belief from their public likelihoods. For the RL policies it evaluates the likelihood of the observed bounded command under each type-conditioned Gaussian policy. The public signal here assumes accurately observed commands.

## Training, checkpoints and replay

```bash
python -m oslqg_bench train --task cartpole --method ppo --seed 0 --updates 100 --lr 0.0003 --output runs/cart-ppo.pt
python -m oslqg_bench train --task cartpole --method riccati --depth 4 --seed 0 --updates 100 --output runs/cart-riccati.pt
python -m oslqg_bench evaluate --checkpoint runs/cart-riccati.pt --opponent-checkpoint runs/cart-ppo.pt --start 1000000 --scenarios 20 --trace --output runs/cart-eval.json
python -m oslqg_bench plot runs/cart-eval.json --output runs/cart-eval.png
python -m oslqg_bench replay runs/cart-eval.json --output runs/cart-eval.gif
```

A checkpoint contains network and optimizer states, completed updates, losses, hyperparameters, offline training time, and machine information. Add `--resume` to the original training command and increase `--updates` to continue. Each completed update writes an atomic checkpoint. Give concurrent jobs distinct output paths. Evaluation uses a common pool of passive, uniform-random and two-step bounded-response opponents. Each supplied `--opponent-checkpoint` adds a frozen PPO or recurrent maximizer. The checkpoint contents are hashed in the evaluation file.

The two-step opponent forecasts that P1 will repeat its last observed control, using zero on the first decision. Tree Riccati, the numerical saddle solver, and CAMS-MPC optimize P1’s primal objective. Both PPO baselines train in simultaneous self-play.

Evaluation records every scenario seed, type, prior, cost, termination, physical measurements, and synchronized P1 decision time. `--trace` additionally stores the first public trajectory for each opponent. `plot` uses those recorded values. `replay` reapplies the recorded commands, checks the trajectory against the trace, and writes a spectator GIF. The navigation view draws the native world coordinates. Both flight engines use the same camera framing. Replay has its own process and does not enter policy timing.

The [experiment guide](https://github.com/ghimiremukesh/1sLQG/blob/codex/benchmark-experiments/EXPERIMENTS.md) specifies the training grid, common opponents, held-out splits, ablations, hardware assignments, and report commands.
