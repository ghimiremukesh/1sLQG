"""Render a saved episode after evaluation, outside policy timing."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .engines import make_engine
from .tasks import make_task


def native_frame(task, engine, state, kind):
    if task.name == "navigation":
        size = 384
        img = Image.new("RGB", (size, size), "#faf9f5")
        canvas = ImageDraw.Draw(img)

        def dot(pos, r, color):
            x, y = (np.array([pos[0], -pos[1]]) / 3.2 + 0.5) * size
            canvas.ellipse((x - r, y - r, x + r, y + r), fill=color)

        for i, target in enumerate(task.targets):
            dot(target, 13, "#cc9a47" if i == kind else "#c5c6be")
        dot(state[:2], 10, "#258477")
        dot(state[4:6], 10, "#b7504c")
        return img
    if task.name == "manipulation":
        from robosuite.utils.binding_utils import MjRenderContextOffscreen

        sim = engine.plant.sim
        if sim._render_context_offscreen is None:
            context = MjRenderContextOffscreen(sim, device_id=-1)
            context.vopt.geomgroup[0] = 0
            context.vopt.geomgroup[1] = 1
        return Image.fromarray(
            np.flipud(sim.render(width=480, height=360, camera_name="frontview")).copy()
        )
    if task.family == "flight":
        target = (state[:3] + state[6:9]) / 2
        eye = target + [0.65, -1.05, 0.7]
        if task.name == "flight-isaac":
            return Image.fromarray(engine.rgb_frame(eye, target))
    import pybullet as pb

    if task.name == "cartpole":
        view = pb.computeViewMatrixFromYawPitchRoll(
            [float(state[0]), 0, 0.45], 2.1, 0, -7, 0, 2
        )
        client = engine.plant.PYB_CLIENT
    else:
        view = pb.computeViewMatrix(eye.tolist(), target.tolist(), [0, 0, 1])
        client = engine.plant.CLIENT
    projection = pb.computeProjectionMatrixFOV(44, 4 / 3, 0.02, 25)
    pixels = pb.getCameraImage(
        480, 360, view, projection, renderer=pb.ER_TINY_RENDERER, physicsClientId=client
    )[2]
    return Image.fromarray(
        np.asarray(pixels, dtype=np.uint8).reshape(360, 480, 4)[:, :, :3]
    )


def replay(args):
    doc = json.loads(Path(args.file).read_text())
    task = make_task(doc["config"]["task"])
    rows = [
        r for r in doc["episodes"] if r["opponent"] == args.opponent and "trace" in r
    ]
    if not rows:
        raise ValueError("Select an opponent with an evaluation trace.")
    row = rows[0]
    trace = row["trace"]
    rng = np.random.default_rng([row["scenario"], 3101])
    sigma = doc.get("actuator_noise", 0.0)
    engine = make_engine(task, render=True)
    try:
        x = engine.reset(row["reset_seed"], row["type"])
        frames = [native_frame(task, engine, x, row["type"])]
        for i, (u, v) in enumerate(zip(trace["p1"], trace["p2"])):
            v = np.asarray(v)
            applied = np.clip(v + rng.normal(0, sigma, task.nu), -1, 1) if sigma else v
            x, _, _ = engine.advance(np.asarray(u), applied)
            if not np.allclose(x, trace["state"][i + 1], atol=2e-5, rtol=2e-5):
                raise ValueError(
                    f"Replay diverged at step {i + 1}. Use the recorded simulator version and platform."
                )
            frames.append(native_frame(task, engine, x, row["type"]))
        frames[0].save(
            args.output,
            save_all=True,
            append_images=frames[1:],
            duration=round(1000 * task.dt),
            loop=0,
        )
    finally:
        engine.close()
