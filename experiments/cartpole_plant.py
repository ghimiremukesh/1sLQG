"""Check CartPole models against direct headless simulator transitions."""

import json

import numpy as np

from oslqg_bench.cartpole import INERTIA, advance, upright
from oslqg_bench.engines import make_engine
from oslqg_bench.tasks import make_task


def check(count=128):
    import pybullet as pb

    env = make_engine(make_task("cartpole"))
    try:
        env.reset(17, 0)
        plant = env.plant
        client = plant.PYB_CLIENT
        body = plant.CARTPOLE_ID
        inertia = pb.getDynamicsInfo(body, 1, physicsClientId=client)[2][1]
        np.testing.assert_allclose(inertia, INERTIA, rtol=0, atol=1e-15)
        if not 0 < count or count + 24 >= plant.CTRL_FREQ * plant.EPISODE_LEN_SEC:
            raise ValueError("Expected positive sample count within episode duration")

        def transition(w):
            x = w[:4]
            for j in range(2):
                pb.resetJointState(
                    body, j, x[2 * j], x[2 * j + 1], physicsClientId=client
                )
            plant.state = x.copy()
            y, done, _ = env.advance(w[4:5], w[5:])
            if done:
                raise ValueError("Unexpected termination during interior test")
            return y

        def jacobian(eps):
            return np.stack(
                [(transition(d) - transition(-d)) / (2 * eps) for d in eps * np.eye(6)],
                1,
            )

        D = (4 * jacobian(1e-5) - jacobian(2e-5)) / 3
        rng = np.random.default_rng(2026121304)
        inputs = rng.uniform(-1, 1, (count, 6)) * [0.5, 1, 0.12, 0.8, 1, 1]
        Y = np.stack([transition(w) for w in inputs])
        matched = np.array([advance(w[:4], *w[4:]) for w in inputs])
        models = {"upright": upright()}
        for flag, key in [(False, "original"), (True, "thin_pole_substeps")]:
            game = make_task("cartpole", bullet_substeps=flag)
            models[key] = np.column_stack([game.A, game.B1, game.B2])
        return {
            "cases": count,
            "max_native_error": float(np.abs(Y - matched).max()),
            "max_jacobian_errors": {
                key: float(np.abs(model - D).max()) for key, model in models.items()
            },
            "rmse": {
                key: np.sqrt(np.mean((Y - inputs @ model.T) ** 2, 0)).tolist()
                for key, model in models.items()
            },
        }
    finally:
        env.close()


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
