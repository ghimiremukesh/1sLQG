"""Native plants. Only the numerical state returned here enters a policy."""

from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation


def flight_starts(seed):
    rng = np.random.default_rng(seed)
    return np.array([[-0.32, -0.55, 0.75], [0.32, -0.55, 0.75]]) + rng.uniform(
        -0.04, 0.04, (2, 3)
    )


def velocity_wrench(rot, vel_world, omega_body, command, mass):
    """Crazyflie velocity/attitude tracker shared by Bullet and Isaac; SI units."""
    desired = np.clip(4 * (command - vel_world), -4, 4) + [0, 0, 9.81]
    z = desired / np.linalg.norm(desired)
    y = np.cross(z, [1, 0, 0])
    y /= np.linalg.norm(y)
    target = np.column_stack((np.cross(y, z), y, z))
    angle = Rotation.from_matrix(rot.T @ target).as_rotvec()
    torque = np.clip(0.0015 * angle - 0.00022 * omega_body, -0.002, 0.002)
    return max(0.0, mass * rot[:, 2].dot(desired)), torque


class Navigation:
    def __init__(self, task):
        from mpe2.simple_adversary.simple_adversary import Scenario

        self.task = task
        self.scenario = Scenario()
        self.world = self.scenario.make_world(N=2)
        self.world.agents = self.world.agents[:2]
        self.world.num_agents = 2

    def reset(self, seed, kind):
        self.scenario.reset_world(self.world, np.random.default_rng(seed))
        for target, landmark in zip(self.task.targets, self.world.landmarks):
            landmark.state.p_pos = target.copy()
        for agent in self.world.agents:
            agent.goal_a = self.world.landmarks[kind]
        return self.state()

    def state(self):
        return np.concatenate(
            [
                value
                for a in self.world.agents[::-1]
                for value in (a.state.p_pos, a.state.p_vel)
            ]
        )

    def advance(self, u, v):
        for agent, action in zip(self.world.agents, (v, u)):
            agent.action.u = 5 * action
            agent.action.c = np.zeros(self.world.dim_c)
        self.world.step()
        return self.state(), False, {}

    def close(self):
        pass


class CartPole:
    def __init__(self, task):
        from safe_control_gym.envs.gym_control.cartpole import CartPole as Plant

        self.temp = TemporaryDirectory()
        self.plant = Plant(
            output_dir=self.temp.name,
            gui=False,
            ctrl_freq=25,
            pyb_freq=100,
            episode_len_sec=10,
            randomized_init=True,
            task_info={**Plant.TASK_INFO, "stabilization_goal_tolerance": 0.0},
            normalized_rl_action_space=False,
            done_on_out_of_bound=False,
        )

    def reset(self, seed, kind):
        self.plant.reset(seed=int(seed))
        return np.array(self.plant.state)

    def advance(self, u, v):
        _, _, done, _ = self.plant.step(6 * u + 1.5 * v)
        return np.array(self.plant.state), bool(done), {}

    def close(self):
        self.plant.close()
        self.temp.cleanup()


class BulletFlight:
    def __init__(self, task):
        from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary

        self.plant = CtrlAviary(
            num_drones=2,
            initial_xyzs=flight_starts(0),
            pyb_freq=200,
            ctrl_freq=100,
            gui=False,
            user_debug_gui=False,
        )
        arm = self.plant.L / np.sqrt(2)
        drag = self.plant.KM / self.plant.KF
        # CF2X rotor positions and yaw signs in the upstream URDF/rigid-body model.
        self.mixer = np.array(
            [
                [1, 1, 1, 1],
                [-arm, -arm, arm, arm],
                [-arm, arm, arm, -arm],
                [-drag, drag, -drag, drag],
            ]
        )

    def reset(self, seed, kind):
        self.plant.INIT_XYZS = flight_starts(seed)
        self.obs, _ = self.plant.reset(seed=int(seed))
        return self.state()

    def state(self):
        return self.obs[:, [0, 1, 2, 10, 11, 12]].flatten()

    def advance(self, u, v):
        for _ in range(10):
            rpm = []
            for obs, action in zip(self.obs, (u, v)):
                rot = Rotation.from_quat(obs[3:7]).as_matrix()
                thrust, moment = velocity_wrench(
                    rot, obs[10:13], rot.T @ obs[13:16], action, self.plant.M
                )
                forces = np.linalg.solve(self.mixer, np.r_[thrust, moment])
                rpm.append(np.sqrt(np.maximum(forces, 0) / self.plant.KF))
            self.obs, *_ = self.plant.step(np.clip(rpm, 0, self.plant.MAX_RPM))
        state = self.state()
        # The game has a fixed terminal time. Ground contact affects the
        # physics, never the number of moves or the time of scoring.
        return state, False, {}

    def close(self):
        self.plant.close()


class Manipulation:
    def __init__(self, task):
        import robosuite as suite

        cfg = suite.load_composite_controller_config(robot="Panda")
        cfg["body_parts"]["right"]["input_ref_frame"] = "world"
        self.plant = suite.make(
            "TwoArmLift",
            robots=["Panda", "Panda"],
            env_configuration="opposed",
            controller_configs=cfg,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            control_freq=20,
            hard_reset=False,
            ignore_done=True,
            initialization_noise=None,
            seed=0,
        )
        self.plant.placement_initializer.rotation = (np.pi - 0.04, np.pi + 0.04)
        if self.plant.action_dim != 14:
            raise RuntimeError(
                "TwoArmLift requires two 6D OSC_POSE arms with scalar grippers."
            )

    def reset(self, seed, kind):
        # robosuite shares its Generator with placement samplers; update it in place.
        self.plant.rng.bit_generator.state = np.random.default_rng(
            seed
        ).bit_generator.state
        self.plant.reset()
        # Approach both handles with the native operational-space controller.
        for z, grip, duration in ((0.08, -1.0, 30), (0.0, -1.0, 30), (0.0, 1.0, 24)):
            for _ in range(duration):
                commands = []
                for i, robot in enumerate(self.plant.robots):
                    model = self.plant.sim.model
                    data = self.plant.sim.data
                    gripper = robot.gripper["right"]
                    pads = np.array(
                        [
                            data.geom_xpos[
                                model.geom_name2id(gripper.important_geoms[side][0])
                            ]
                            for side in ("left_fingerpad", "right_fingerpad")
                        ]
                    )
                    bar = getattr(self.plant.pot, f"handle{i}_geoms")[0]
                    handle = data.geom_xpos[model.geom_name2id(bar)]
                    direction = pads[0] - pads[1]
                    normal = self.rotation().as_matrix()[:, 1]
                    error = (
                        np.arctan2(normal[1], normal[0])
                        - np.arctan2(direction[1], direction[0])
                        + np.pi / 2
                    ) % np.pi - np.pi / 2
                    commands.extend(
                        [
                            *np.clip(
                                (handle + [0, 0, z] - pads.mean(axis=0)) / 0.05, -1, 1
                            ),
                            0,
                            0,
                            np.clip(error / 0.5, -1, 1),
                            grip,
                        ]
                    )
                self.plant.step(np.asarray(commands))
        self.origin = self.position()
        self.start_rot = self.rotation()
        self.initial_contacts = self.contacts()
        if not all(self.initial_contacts):
            raise RuntimeError(
                f"TwoArmLift reset seed {seed} failed the native two-handle grasp check."
            )
        return self.state()

    def handle(self, i):
        idx = (self.plant.handle0_site_id, self.plant.handle1_site_id)[i]
        return self.plant.sim.data.site_xpos[idx].copy()

    def contacts(self):
        return [
            bool(
                self.plant._check_grasp(
                    robot.gripper["right"], getattr(self.plant.pot, f"handle{i}_geoms")
                )
            )
            for i, robot in enumerate(self.plant.robots)
        ]

    def position(self):
        return self.plant.sim.data.body_xpos[self.plant.pot_body_id].copy()

    def rotation(self):
        return Rotation.from_matrix(
            self.plant.sim.data.body_xmat[self.plant.pot_body_id].reshape(3, 3)
        )

    def state(self):
        roll, pitch, yaw = (self.start_rot.inv() * self.rotation()).as_euler("xyz")
        pos = self.position()
        arms = [
            self.plant.sim.data.site_xpos[robot.eef_site_id["right"]] - pos
            for robot in self.plant.robots
        ]
        return np.r_[pos - self.origin, yaw, roll, pitch, *arms]

    def advance(self, u, v):
        cmd = []
        for i, action in enumerate((u, v)):
            arm = self.handle(i) - self.position()
            tangent = np.cross([0, 0, 1], arm)
            # OSC position commands are normalized to a 5 cm maximum delta.
            offset = 0.018 * action[:3] + 0.05 * action[3] * tangent
            cmd.extend([*np.clip(offset / 0.05, -1, 1), 0, 0, 0, 1])
        self.plant.step(np.asarray(cmd))
        grasp = self.contacts()
        rot = (self.start_rot.inv() * self.rotation()).as_euler("xyz")
        return (
            self.state(),
            False,
            {
                "both_grasped": float(all(grasp)),
                "grasp_at_reset": float(all(self.initial_contacts)),
                "roll": float(rot[0]),
                "pitch": float(rot[1]),
            },
        )

    def close(self):
        self.plant.close()


def make_engine(task, render=False):
    if task.name == "flight-isaac":
        from .isaac import IsaacFlight

        return IsaacFlight(task, render=render)
    return {
        "navigation": Navigation,
        "cartpole": CartPole,
        "flight-bullet": BulletFlight,
        "flight-landing": BulletFlight,
        "manipulation": Manipulation,
    }[task.name](task)
