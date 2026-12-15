# Matched policies and earlier affine fits

| Games | Table 1 uses | Contents here |
| --- | --- | --- |
| Navigation, coupled flight (`flight-bullet`), TwoArmLift (`manipulation`) | These JSON files | Fixed exact P2 feedback and the P1 runs |
| CartPole, nominal landing, private-weight flight (`flight-landing`) | [Neural pair results](../one) | Shared P1 checkpoints and earlier affine P2 fits |

For the second row, the neural replay reads the P1 weights and B, the maximizing response cost against that P1. B is independent of the choice of paired P2. The old affine J, L and exploitability values refer to different pairs. Do not use them for the neural rows. Use `python -m experiments.replay` from the repository root to check the published records.
