# Comparisons in the manuscript

Run from the repository root with the locked dependencies and the control extra.
The figure scripts read saved data and do not launch training or simulator jobs.

```bash
mkdir -p runs/figures
python -m tools.plot_hexner results/simultaneous/hexner/raw_arrays.npz runs/figures/hexner_results.pdf --traces results/simultaneous/p1/traces.json
python tools/plot_simulators.py runs/figures/simulator_benchmarks.pdf
python -m tools.plot_disclosure runs/figures/disclosure.pdf
python -m experiments.joint_figure runs/figures/p2_joint.pdf main
python -m tools.plot_p1_gaps results/simultaneous/p1/traces.json runs/figures --main-rows --cartpole results/simultaneous/p1/private-native.json results/simultaneous/security/cartpole.json
python -m tools.plot_simulator_curves runs/figures --benchmark-row
python -m experiments.simulator_comparison runs/figures/p1_simulators.pdf
python -m experiments.hexner_pair_figure results/simultaneous/hexner/paired-initialization.json runs/figures/hexner_pair.pdf
```

Figure 1 shows Hexner’s trajectories, the change in posterior variance, and the cost of fixed disclosure times in landing. [Figure 2](assets/bilevel.tex) shows the outer update and inner belief tree. [Figure 3](assets/disclosure.png) shows the reduction in expected posterior variance over all histories at the final P1 checkpoint. The script checks the binary primal prediction for navigation, coupled flight and TwoArmLift. Figure 4 shows both deviation gaps and paired exploitability. [Figure 5c](assets/control.png) compares nonlinear planning with discrete linearization under learned signaling and immediate disclosure. Figure 7 shows the separately fitted reference pairs above the four [P1 training curves](p1-gaps.md). For the P1 trajectories, compute the remaining fraction of the initial mean gap using the same value or lower bound at both endpoints.

```python
import json
from pathlib import Path
import numpy as np

from tools.plot_p1_gaps import cartpole_series

root = Path("results/simultaneous")
games = json.loads((root / "p1/traces.json").read_text())
games["cartpole"] = cartpole_series(
    json.loads((root / "p1/private-native.json").read_text())["cartpole"],
    json.loads((root / "security/cartpole.json").read_text()),
)
for game, r in games.items():
    values = np.asarray(r["br_p2"])
    if values.shape[0] != 5:
        values = values.T
    gap = values.mean(axis=0) - r["value_lower"]
    print(game, 100 * gap[-1] / gap[0])
```

In [navigation](navigation-box.md), the plotted cost reduction is the immediate-disclosure best-response cost minus each policy's bounded best-response cost. The relative increase divides the difference between clipped and bounded execution by the clipped policy's gain over immediate disclosure. To separate the effects, first solve for bounded actions while keeping the clipped policy's signals. The signaling share measures the additional gain from relearning the signals divided by the total gain. Reversing the order can change the shares.

In [CartPole](primal-control.md), divide the difference between the linear and nonlinear policies' mean costs by the linear baseline mean. The original LQ model trained with bounds and the same model clipped at execution share a marker. The bounds were inactive during training. The script verifies agreement of the two response costs within 1e−14 on each of the 640 paired observations before drawing that marker. These are costs found by the matched disturbance search. Neither the search nor a difference in its outcomes certifies exploitability. Both comparisons use ratios of means with 10,000 paired bootstrap draws across seeds and cases. The figure script checks the case identities and prints the ratios and intervals.

## Joint Hexner replay

To recompute the single paired run from scratch, use fresh output directories. With existing checkpoints, run only the last command with their paths.

```bash
python -m experiments.p1_homing hexner runs/pair/p1 --seed 0 --updates 2000 --interval 25
python -m experiments.dual_fit runs/pair/p2 --games hexner --seed 0 --updates 1500
python -m experiments.hexner_pair runs/pair/p1 runs/pair/p2 runs/pair/paired-initialization.json
```

The common checkpoints are 0, 100, …, 1,500. At each one, P1 uses the learned signaling logits and encoded actions. P2 uses the learned initial vector and exact binary feedback. The learned branch head is absent during execution. The nominal prior is uniform. Both policies act simultaneously through all ten decisions. The nominal paired run is separate from the demonstration trajectories.

The evaluator integrates all 1,024 paths and independently replays the maximizing response against the encoded tree. The minimizing response must attain the P2 dual lower bound for each type within numerical tolerance. Failure of that test aborts the evaluation. For expected cost J and response values L and B the gains are J − L and B − J. Their sum is NashConv, and half the sum is exploitability.
