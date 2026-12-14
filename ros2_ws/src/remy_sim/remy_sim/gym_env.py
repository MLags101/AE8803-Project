"""PyBullet racing environment using the same geometry and gate rules as remy_sim."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import copy
import math
import xml.etree.ElementTree as ET

import gymnasium as gym
import numpy as np
import pybullet as bullet
import xacro
import yaml
from remy_model import load_vehicle, xacro_mappings

from .core import GateTracker, configure_world, motor_settings, rotate, rpy, validate_track, validate_vehicle
from .residual import ResidualModel, feature_vector


ENV_ID = "RemyRacing-v0"
PHYSICS_DT = 0.001
MOTOR_SUBSTEPS = 5
POLICY_SUBSTEPS = 20
CONTROL_DT = PHYSICS_DT * POLICY_SUBSTEPS
WHEEL_JOINTS = ("left_wheel_joint", "right_wheel_joint")


def _assets() -> Path:
    module = Path(__file__).resolve().parent
    packaged = module / "assets"
    return packaged if (packaged / "config" / "vehicle.yaml").is_file() else module.parent


def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _pose(element):
    values = [float(value) for value in element.findtext("pose", "0 0 0 0 0 0").split()]
    return values[:3], bullet.getQuaternionFromEuler(values[3:])


class RemyRacingEnv(gym.Env[np.ndarray, np.ndarray]):
    """Drive through ordered gates with continuous left/right wheel references."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": round(1 / CONTROL_DT)}

    def __init__(
        self,
        render_mode: str | None = None,
        *,
        gate_count: int = 5,
        episode_steps: int = 3000,
        track_file: str | Path | None = None,
        vehicle_file: str | Path | None = None,
        calibration_file: str | Path | None = None,
        motor_file: str | Path | None = None,
        spawn: tuple[float, float, float] = (0.0, 0.0, 0.0),
        spawn_jitter: float = 0.0,
        gate_jitter: float = 0.0,
        residual_model: str | Path | None = None,
        dynamics_only: bool = False,
    ):
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"Unsupported render mode {render_mode!r}")
        if not isinstance(gate_count, int) or not 1 <= gate_count <= 5:
            raise ValueError("gate_count must be an integer from 1 to 5")
        if not isinstance(episode_steps, int) or episode_steps <= 0:
            raise ValueError("episode_steps must be a positive integer")
        self.spawn = np.asarray(spawn, dtype=np.float64)
        if self.spawn.shape != (3,) or not np.isfinite(self.spawn).all():
            raise ValueError("spawn must contain finite x, y, and yaw")
        for name, value in (("spawn_jitter", spawn_jitter), ("gate_jitter", gate_jitter)):
            if not math.isfinite(value) or not 0 <= value <= 0.15:
                raise ValueError(f"{name} must be between 0 and 0.15")
        self.render_mode = render_mode
        self.gate_count = gate_count
        self.episode_steps = episode_steps
        self.spawn_jitter = spawn_jitter
        self.gate_jitter = gate_jitter
        self.dynamics_only = dynamics_only
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(21,), dtype=np.float32)

        self._assets = _assets()
        self.vehicle = validate_vehicle(load_vehicle(vehicle_file, calibration_file=calibration_file))
        self.residual = ResidualModel.load(residual_model) if residual_model else None
        if self.residual is not None:
            self.residual.check_vehicle(self.vehicle)
        self._track = validate_track(_read_yaml(
            Path(track_file) if track_file else self._assets / "config" / "track.yaml"
        ), self.vehicle["wheel_separation"])
        if self.gate_jitter:
            for offset in (-self.gate_jitter, self.gate_jitter):
                shifted = copy.deepcopy(self._track)
                for gate in shifted["gates"][:self.gate_count]:
                    gate["x"] += offset
                    gate["y"] += offset
                validate_track(shifted, self.vehicle["wheel_separation"])
        defaults = _read_yaml(self._assets / "config" / "controllers.yaml")["sim_wheel_controller"]["ros__parameters"]
        motor = motor_settings(defaults, motor_file)
        self._speed_limit = float(motor["max_wheel_rad_s"])
        self._kp = np.asarray(motor["kp"], dtype=np.float64)
        self._ki = np.asarray(motor["ki"], dtype=np.float64)
        self._torque_limit = np.asarray(motor["max_torque"], dtype=np.float64)
        if self.residual is not None:
            self.residual.check_motor(self._kp, self._ki, self._torque_limit, self._speed_limit)
        self._max_linear = self._speed_limit * self.vehicle["wheel_radius"]
        self._max_yaw = 2 * self._max_linear / self.vehicle["wheel_separation"]

        model_args = xacro_mappings(self.vehicle)
        model_args.update(
            gazebo="false", camera="false", depth="false",
            wheel_joint_velocity_limit=str(max(12., self._speed_limit)),
            mesh_dir=(self._assets / "meshes").resolve().as_posix(),
            controllers_file="unused",
        )
        robot_xml = xacro.process_file(
            str(self._assets / "urdf" / "remy_sim.urdf.xacro"), mappings=model_args
        )
        # Frame-only links are useful in ROS TF. Removing their fixed joints
        # avoids Bullet assigning them its default 1 kg inertia.
        robot = ET.fromstring(robot_xml.toxml())
        frame_links = {link.get("name") for link in robot.findall("link")
                       if link.find("inertial") is None}
        for link in robot.findall("link"):
            if link.get("name") in frame_links:
                robot.remove(link)
        for joint in robot.findall("joint"):
            if joint.find("child").get("link") in frame_links:
                robot.remove(joint)
        for mesh in robot.findall(".//mesh"):
            mesh.set("filename", mesh.get("filename").removeprefix("file://"))

        self._temporary = TemporaryDirectory(prefix="remy_bullet_")
        self._urdf = Path(self._temporary.name) / "remy.urdf"
        ET.ElementTree(robot).write(self._urdf, encoding="utf-8", xml_declaration=True)
        self._client = -1
        try:
            self._client = bullet.connect(bullet.GUI if render_mode == "human" else bullet.DIRECT)
            if self._client < 0:
                raise RuntimeError("Could not connect to PyBullet")
        except BaseException:
            self.close()
            raise
        self._ready = False

    def _make_track(self):
        track = copy.deepcopy(self._track)
        if self.gate_jitter:
            for gate in track["gates"][:self.gate_count]:
                dx, dy, dyaw = self.np_random.uniform(-self.gate_jitter, self.gate_jitter, 3)
                gate["x"] += float(dx)
                gate["y"] += float(dy)
                gate["yaw"] += float(dyaw)
        return track

    def _box(self, half_extents, position, orientation, color, friction=0.8):
        client = self._client
        collision = bullet.createCollisionShape(bullet.GEOM_BOX, halfExtents=half_extents,
                                                physicsClientId=client)
        visual = bullet.createVisualShape(bullet.GEOM_BOX, halfExtents=half_extents,
                                          rgbaColor=color, physicsClientId=client)
        body = bullet.createMultiBody(baseMass=0.0, baseCollisionShapeIndex=collision,
                                      baseVisualShapeIndex=visual, basePosition=position,
                                      baseOrientation=orientation, physicsClientId=client)
        bullet.changeDynamics(body, -1, lateralFriction=friction, physicsClientId=client)
        return body

    def _make_arena(self, track):
        if self.dynamics_only:
            shape = bullet.createCollisionShape(bullet.GEOM_PLANE, physicsClientId=self._client)
            self._floor = bullet.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape, physicsClientId=self._client)
            bullet.changeDynamics(self._floor, -1, lateralFriction=1.0, physicsClientId=self._client)
            self._obstacles = set()
            return
        self._floor = self._box((10., 10., .05), (0., 0., -.05), (0., 0., 0., 1.),
                                (.62, .64, .65, 1.), friction=1.0)
        self._obstacles = set()
        xml = configure_world(self._assets / "worlds" / "gates.sdf", track)
        self._obstacles = set()
        for model in ET.fromstring(xml).findall("world/model"):
            name = model.get("name")
            if name == "floor" or (name.startswith("gate_") and int(name[5:]) > self.gate_count):
                continue
            model_pose = _pose(model)
            for link in model.findall("link"):
                position, orientation = bullet.multiplyTransforms(*model_pose, *_pose(link))
                size = link.findtext("collision/geometry/box/size").split()
                color = link.findtext("visual/material/diffuse", ".35 .4 .45 1").split()
                self._obstacles.add(self._box(
                    [float(value) / 2 for value in size], position, orientation,
                    [float(value) for value in color],
                ))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self._client < 0:
            raise RuntimeError("The environment is closed")
        self._ready = False
        spawn = self.spawn.copy()
        if options is not None and "spawn" in options:
            spawn = np.asarray(options["spawn"], dtype=np.float64).copy()
            if spawn.shape != (3,) or not np.isfinite(spawn).all():
                raise ValueError("reset spawn must contain finite x, y, and yaw")
        if self.spawn_jitter:
            spawn += self.np_random.uniform(-self.spawn_jitter, self.spawn_jitter, 3)
        track = self._make_track()
        client = self._client
        bullet.resetSimulation(physicsClientId=client)
        bullet.setPhysicsEngineParameter(
            fixedTimeStep=PHYSICS_DT, numSolverIterations=60,
            deterministicOverlappingPairs=1, physicsClientId=client,
        )
        bullet.setGravity(0, 0, -9.80665, physicsClientId=client)
        self._make_arena(track)
        self._robot = bullet.loadURDF(
            str(self._urdf), basePosition=[*spawn[:2], self.vehicle["wheel_radius"] + .003],
            baseOrientation=bullet.getQuaternionFromEuler((0., 0., spawn[2])),
            flags=bullet.URDF_USE_INERTIA_FROM_FILE, physicsClientId=client,
        )
        joint_indices, link_indices = {}, {}
        for index in range(bullet.getNumJoints(self._robot, physicsClientId=client)):
            joint = bullet.getJointInfo(self._robot, index, physicsClientId=client)
            joint_indices[joint[1].decode()] = index
            link_indices[joint[12].decode()] = index
        self._wheels = [joint_indices[name] for name in WHEEL_JOINTS]
        caster = link_indices["caster_link"]
        self._contact_links = dict(zip((*self._wheels, caster), ("left", "right", "caster")))
        # Bullet reports base pose and velocity at its local inertial origin.
        # Transform back to the axle before evaluating gates or observations.
        dynamics = bullet.getDynamicsInfo(self._robot, -1, physicsClientId=client)
        self._inertia_to_axle = bullet.invertTransform(dynamics[3], dynamics[4])
        bullet.changeDynamics(self._robot, -1, linearDamping=0.0, angularDamping=0.0,
                              physicsClientId=client)
        for link in self._wheels:
            bullet.changeDynamics(self._robot, link, lateralFriction=self.vehicle["wheel_mu"],
                                  physicsClientId=client)
        bullet.changeDynamics(self._robot, caster, lateralFriction=.001, physicsClientId=client)
        bullet.setJointMotorControlArray(self._robot, self._wheels, bullet.VELOCITY_CONTROL,
                                         forces=[0., 0.], physicsClientId=client)
        for _ in range(100):
            bullet.stepSimulation(physicsClientId=client)

        track["gates"] = track["gates"][:self.gate_count]
        self._tracker = GateTracker(track, self.vehicle["wheel_separation"])
        self._integral = np.zeros(2)
        self._torque = np.zeros(2)
        self._steps = 0
        self._physics_steps = 0
        self._previous_reference = np.zeros(2)
        self._previous_wheel = self._wheel_velocities()
        self._correction = np.zeros(8)
        position, orientation = self._axle_pose()
        self._tracker.update((position[0], position[1], rpy(orientation)[2]))
        collision, support = self._contacts()
        if collision or self._tipped(orientation):
            raise ValueError("Spawn collides with the arena or starts tipped")
        self._ready = True
        if self.render_mode == "human":
            bullet.resetDebugVisualizerCamera(4.5, 45., -60., (1.5, 1., 0.),
                                              physicsClientId=client)
        return self._observe(position, orientation), self._info(position, orientation, support)

    def _axle_pose(self):
        position, orientation = bullet.getBasePositionAndOrientation(
            self._robot, physicsClientId=self._client
        )
        return bullet.multiplyTransforms(position, orientation, *self._inertia_to_axle)

    def _wheel_velocities(self):
        return np.array([state[1] for state in bullet.getJointStates(
            self._robot, self._wheels, physicsClientId=self._client
        )])

    def _update_motor(self, reference):
        error = reference - self._wheel_velocities()
        candidate = self._integral + error * (PHYSICS_DT * MOTOR_SUBSTEPS)
        effort = self._kp * error + self._ki * candidate
        integrate = ((np.abs(effort) <= self._torque_limit) | ((effort * error) < 0))
        self._integral[integrate] = candidate[integrate]
        self._torque = np.clip(self._kp * error + self._ki * self._integral,
                               -self._torque_limit, self._torque_limit)

    def dynamics_state(self):
        """17 values: axle world xyz/quaternion xyzw, body axle twist, wheel q/qd."""
        position, orientation = self._axle_pose()
        com, _ = bullet.getBasePositionAndOrientation(self._robot, physicsClientId=self._client)
        linear, angular = bullet.getBaseVelocity(self._robot, physicsClientId=self._client)
        axle_linear = np.asarray(linear) + np.cross(angular, np.asarray(position)-com)
        inverse = (-orientation[0], -orientation[1], -orientation[2], orientation[3])
        joints = bullet.getJointStates(self._robot, self._wheels, physicsClientId=self._client)
        return np.array([*position, *orientation, *rotate(inverse, axle_linear),
                         *rotate(inverse, angular), *(j[0] for j in joints), *(j[1] for j in joints)])

    def set_dynamics_state(self, state, *, integral=None, previous_reference=None, previous_wheel=None):
        """Restore a measured axle state for teacher-forced identification/replay."""
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (17,) or not np.isfinite(state).all() or abs(np.linalg.norm(state[3:7])-1) > 1e-3:
            raise ValueError("Expected 17 finite state values and a unit xyzw quaternion")
        position, orientation = state[:3], state[3:7]
        axle_to_inertia = bullet.invertTransform(*self._inertia_to_axle)
        com, inertia_q = bullet.multiplyTransforms(position, orientation, *axle_to_inertia)
        angular = np.array(rotate(orientation, state[10:13]))
        linear = np.array(rotate(orientation, state[7:10])) + np.cross(angular, np.asarray(com)-position)
        bullet.resetBasePositionAndOrientation(self._robot, com, inertia_q, physicsClientId=self._client)
        bullet.resetBaseVelocity(self._robot, linear, angular, physicsClientId=self._client)
        for index, joint in enumerate(self._wheels):
            bullet.resetJointState(self._robot, joint, state[13+index], state[15+index], physicsClientId=self._client)
        self._integral = np.zeros(2) if integral is None else np.asarray(integral).copy()
        self._previous_reference = np.zeros(2) if previous_reference is None else np.asarray(previous_reference).copy()
        self._previous_wheel = state[15:17].copy() if previous_wheel is None else np.asarray(previous_wheel).copy()
        bullet.performCollisionDetection(physicsClientId=self._client)

    def residual_features(self, reference):
        state = self.dynamics_state()
        return feature_vector(reference, state[15:17], state[7:10], state[10:13],
                              self._previous_reference, self._previous_wheel,
                              rotate((-state[3], -state[4], -state[5], state[6]), (0.,0.,1.)))

    def _apply_dynamics(self, correction):
        applied = np.clip(self._torque+correction[:2], -self._torque_limit, self._torque_limit)
        bullet.setJointMotorControlArray(self._robot, self._wheels, bullet.TORQUE_CONTROL,
                                         forces=applied.tolist(), physicsClientId=self._client)
        # Apply body-frame force at COM; moments are also about COM.
        com, _ = bullet.getBasePositionAndOrientation(self._robot, physicsClientId=self._client)
        _, orientation = self._axle_pose()
        bullet.applyExternalForce(self._robot, -1, rotate(orientation, correction[2:5]),
                                  com, bullet.WORLD_FRAME, physicsClientId=self._client)
        bullet.applyExternalTorque(self._robot, -1, rotate(orientation, correction[5:8]),
                                   bullet.WORLD_FRAME, physicsClientId=self._client)
        bullet.stepSimulation(physicsClientId=self._client)

    def advance_dynamics(self, reference, correction=None):
        """One 20 ms interval without gate/reward logic; references are rad/s."""
        if not self._ready:
            raise gym.error.ResetNeeded("Call reset() before advancing dynamics")
        reference = np.asarray(reference, dtype=np.float64)
        if reference.shape != (2,) or not np.isfinite(reference).all() or np.max(np.abs(reference)) > self._speed_limit+1e-6:
            raise ValueError("Expected two wheel references within the configured speed limit")
        before = self._wheel_velocities()
        if correction is None:
            correction = self.residual.predict(self.residual_features(reference)) if self.residual else np.zeros(8)
        correction = np.asarray(correction, dtype=np.float64)
        if correction.shape != (8,) or not np.isfinite(correction).all():
            raise ValueError("Expected eight finite generalized-force corrections")
        for substep in range(POLICY_SUBSTEPS):
            if substep % MOTOR_SUBSTEPS == 0:
                self._update_motor(reference)
            self._apply_dynamics(correction)
        self._previous_reference, self._previous_wheel = reference.copy(), before
        self._correction = correction.copy()
        return self.dynamics_state()

    def _contacts(self):
        collision = False
        support = {name: False for name in self._contact_links.values()}
        for contact in bullet.getContactPoints(bodyA=self._robot, physicsClientId=self._client):
            other_body, link = contact[2:4]
            if other_body in self._obstacles or (other_body == self._floor and link == -1):
                collision = True
            if other_body == self._floor and link in self._contact_links:
                support[self._contact_links[link]] = True
        return collision, support

    @staticmethod
    def _tipped(orientation):
        # Dot product between body up and world up. Works for combined tilt.
        return rotate(orientation, (0., 0., 1.))[2] < 0.5

    def step(self, action):
        if not self._ready:
            raise gym.error.ResetNeeded("Call reset() before stepping an episode")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Expected two finite wheel actions [left, right]")
        reference = np.clip(action, -1., 1.) * self._speed_limit
        gate = self._tracker.track["gates"][self._tracker.index]
        previous = self._tracker.previous
        distance_before = math.hypot(previous[0] - gate["x"], previous[1] - gate["y"])
        gates_before = self._tracker.index
        before_wheel = self._wheel_velocities()
        self._correction = self.residual.predict(self.residual_features(reference)) if self.residual else np.zeros(8)
        outcome = None
        for substep in range(POLICY_SUBSTEPS):
            if substep % MOTOR_SUBSTEPS == 0:
                self._update_motor(reference)
            self._apply_dynamics(self._correction)
            position, orientation = self._axle_pose()
            collision, support = self._contacts()
            if self._tipped(orientation):
                outcome = "tip"
                break
            if collision:
                outcome = "collision"
                break
            self._tracker.update((position[0], position[1], rpy(orientation)[2]))
            if self._tracker.index == self.gate_count:
                outcome = "finish"
                break

        self._steps += 1
        self._previous_reference, self._previous_wheel = reference.copy(), before_wheel
        self._physics_steps += substep + 1
        terminated = outcome is not None
        truncated = not terminated and self._steps >= self.episode_steps
        self._ready = not (terminated or truncated)
        distance_after = math.hypot(position[0] - gate["x"], position[1] - gate["y"])
        reward = distance_before - distance_after - 0.1 * PHYSICS_DT * (substep + 1)
        reward += 5.0 * (self._tracker.index - gates_before)
        if outcome == "finish":
            reward += 10.0
        elif outcome in ("collision", "tip"):
            reward -= 20.0
        info = self._info(position, orientation, support)
        info["outcome"] = outcome or ("timeout" if truncated else None)
        info["wheel_reference_rad_s"] = reference.copy()
        return self._observe(position, orientation), float(reward), terminated, truncated, info

    def _observe(self, position, orientation):
        com, _ = bullet.getBasePositionAndOrientation(self._robot, physicsClientId=self._client)
        linear, angular = bullet.getBaseVelocity(self._robot, physicsClientId=self._client)
        axle_velocity = np.asarray(linear) + np.cross(angular, np.asarray(position) - com)
        inverse = (-orientation[0], -orientation[1], -orientation[2], orientation[3])
        body_linear = np.asarray(rotate(inverse, axle_velocity)) / self._max_linear
        body_angular = np.asarray(rotate(inverse, angular)) / self._max_yaw
        up = rotate(inverse, (0., 0., 1.))
        yaw = rpy(orientation)[2]
        cosine, sine = math.cos(yaw), math.sin(yaw)
        gate_features = []
        for index in (self._tracker.index, self._tracker.index + 1):
            if index >= self.gate_count:
                gate_features.extend((0., 0., 0., 0., 0.))
                continue
            gate = self._tracker.track["gates"][index]
            dx, dy = gate["x"] - position[0], gate["y"] - position[1]
            relative_yaw = gate["yaw"] - yaw
            gate_features.extend(((cosine*dx + sine*dy)/8., (-sine*dx + cosine*dy)/8.,
                                  math.sin(relative_yaw), math.cos(relative_yaw), 1.))
        features = np.concatenate((body_linear, body_angular, up,
                                   self._wheel_velocities()/self._speed_limit, gate_features))
        return np.clip(features, -1., 1.).astype(np.float32)

    def _info(self, position, orientation, support):
        roll, pitch, yaw = rpy(orientation)
        return {
            "gates_passed": self._tracker.index,
            "is_success": self._tracker.index == self.gate_count,
            "position_m": tuple(position),
            "roll_pitch_yaw_rad": (roll, pitch, yaw),
            "ground_contacts": support,
            "motor_torque_nm": np.clip(self._torque+self._correction[:2], -self._torque_limit, self._torque_limit),
            "residual_generalized_force": self._correction.copy(),
            "elapsed_s": self._physics_steps * PHYSICS_DT,
        }

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if not hasattr(self, "_robot") or self._client < 0:
            raise gym.error.ResetNeeded("Call reset() before rendering")
        position, _ = self._axle_pose()
        view = bullet.computeViewMatrixFromYawPitchRoll(
            [position[0], position[1], .1], 1.8, 45., -55., 0., 2
        )
        projection = bullet.computeProjectionMatrixFOV(55., 4 / 3, .02, 25.)
        width, height, rgba, _, _ = bullet.getCameraImage(
            640, 480, view, projection, renderer=bullet.ER_TINY_RENDERER,
            physicsClientId=self._client,
        )
        return np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3].copy()

    def close(self):
        if self._client >= 0:
            if bullet.isConnected(self._client):
                bullet.disconnect(self._client)
            self._client = -1
        self._ready = False
        self._temporary.cleanup()


gym.register(id=ENV_ID, entry_point="remy_sim.gym_env:RemyRacingEnv")
