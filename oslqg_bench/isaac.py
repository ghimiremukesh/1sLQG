"""Two native Crazyflie articulations in one Isaac Lab physics scene (v2.3.0)."""

import numpy as np
from scipy.spatial.transform import Rotation

from .engines import flight_starts, velocity_wrench


class IsaacFlight:
    def __init__(self, task, render=False):
        from isaaclab.app import AppLauncher

        self.app = AppLauncher(
            headless=True, device="cuda:0", enable_cameras=render
        ).app
        # Omniverse extensions must be imported only after Kit has started.
        import torch
        import isaaclab.sim as sim
        from isaaclab.assets import Articulation
        from isaaclab_tasks.direct.quadcopter.quadcopter_env import QuadcopterEnvCfg

        cfg = QuadcopterEnvCfg()
        cfg.sim.device = "cuda:0"
        cfg.sim.dt = 0.01
        self.ctx = sim.SimulationContext(cfg.sim)
        plane = sim.GroundPlaneCfg()
        plane.func("/World/ground", plane)
        self.robots = []
        for i in range(2):
            rc = cfg.robot.replace(prim_path=f"/World/Robot{i}")
            rc.init_state.pos = tuple(flight_starts(0)[i])
            self.robots.append(Articulation(rc))
        if render:
            from isaaclab.sensors.camera import Camera, CameraCfg

            light = sim.DomeLightCfg(intensity=1800.0)
            light.func("/World/light", light)
            self.camera = Camera(
                CameraCfg(
                    prim_path="/World/Spectator",
                    height=360,
                    width=480,
                    update_period=0.0,
                    data_types=["rgb"],
                    spawn=sim.PinholeCameraCfg(
                        focal_length=19.45,
                        horizontal_aperture=20.955,
                        clipping_range=(0.02, 25.0),
                    ),
                )
            )
        self.ctx.reset()
        self.body = [r.find_bodies("body")[0] for r in self.robots]
        self.mass = [
            float(r.root_physx_view.get_masses()[0].sum()) for r in self.robots
        ]
        self.device = self.ctx.device
        self.torch = torch

    def state(self):
        return np.concatenate(
            [
                self.torch.cat((r.data.root_pos_w[0], r.data.root_lin_vel_w[0]))
                .cpu()
                .numpy()
                for r in self.robots
            ]
        )

    def reset(self, seed, kind):
        for robot, pos in zip(self.robots, flight_starts(seed)):
            root = robot.data.default_root_state.clone()
            root[0, :3] = self.torch.tensor(pos, device=self.device)
            root[:, 7:] = 0
            robot.write_root_pose_to_sim(root[:, :7])
            robot.write_root_velocity_to_sim(root[:, 7:])
            robot.write_joint_state_to_sim(
                robot.data.default_joint_pos, robot.data.default_joint_vel
            )
            robot.reset()
        self.ctx.forward()
        for robot in self.robots:
            robot.update(0.01)
        return self.state()

    def advance(self, u, v):
        for _ in range(10):
            for robot, ids, mass, command in zip(
                self.robots, self.body, self.mass, (u, v)
            ):
                q = robot.data.root_quat_w[0].cpu().numpy()
                rot = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
                thrust, moment = velocity_wrench(
                    rot,
                    robot.data.root_lin_vel_w[0].cpu().numpy(),
                    robot.data.root_ang_vel_b[0].cpu().numpy(),
                    command,
                    mass,
                )
                force = self.torch.tensor(
                    [[[0, 0, thrust]]], device=self.device, dtype=self.torch.float32
                )
                torque = self.torch.as_tensor(
                    moment, device=self.device, dtype=self.torch.float32
                ).reshape(1, 1, 3)
                robot.set_external_force_and_torque(force, torque, body_ids=ids)
                robot.write_data_to_sim()
            self.ctx.step(render=False)
            for robot in self.robots:
                robot.update(0.01)
        x = self.state()
        return x, bool(min(x[2], x[8]) < 0.12), {}

    def rgb_frame(self, eye, target):
        def as_position(v):
            return self.torch.as_tensor(
                v, device=self.device, dtype=self.torch.float32
            ).reshape(1, 3)

        self.camera.set_world_poses_from_view(as_position(eye), as_position(target))
        self.ctx.render()
        self.camera.update(dt=0.1, force_recompute=True)
        return self.camera.data.output["rgb"][0, :, :, :3].cpu().numpy()

    def close(self):
        self.app.close()
