"""Rover-deployable wrapper around the Remy racing environment.

The policy only sees quantities the physical rover can provide: forward speed,
yaw rate, wheel speeds, its own last action, and the current/next gate poses
relative to the rover (surveyed gates + /odom estimate on hardware).
"""
import math
from pathlib import Path

import gymnasium as gym
import numpy as np

from remy_sim.gym_env import CONTROL_DT, RemyRacingEnv

# The policy interface lives in deploy/policy_io.py, shared with the rover program.
from deploy.policy_io import (WHEEL_CAP, WHEEL_RADIUS, SPEED_SCALE, YAW_RATE_SCALE,  # noqa: F401
                              GATE_SCALE, OBS_SIZE, policy_observation)

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "ros2_ws/src/remy_sim/config/calibration/2026-11-21"

GATE_SHIFT = 0.10         # m, per-episode gate position variation
GATE_TURN = 0.12          # rad, per-episode gate heading variation
SMOOTH_COEF = 0.0005      # action-change penalty (0.003 collapsed exploration)
REVERSE_COEF = 1.5        # per metre driven backward (progress pays only 1 per metre)
SPIN_COEF = 0.1           # per rad of turning in excess of SPIN_FREE rad/s
SPIN_FREE = 3.0           # rad/s; gate turns need less than this
CRASH_REFUND = 15.0       # base env crash penalty is -20; net -5 here (-20 taught "stand still")


def random_track(rng, count=5):
    """A drivable chain of gates starting ahead of the origin, inside the arena."""
    while True:
        x, y, yaw, gates = 0.0, 0.0, 0.0, []
        side = rng.choice((-1.0, 1.0))
        for i in range(count):
            turn = 0.0
            if i and rng.random() > 0.3:
                # Mostly one turning direction (loops), sometimes an S-bend.
                turn = side * rng.uniform(0.2, 1.65) * (1.0 if rng.random() > 0.2 else -1.0)
            length = rng.uniform(0.8, 1.6)
            x += length * math.cos(yaw + turn / 2)
            y += length * math.sin(yaw + turn / 2)
            yaw += turn
            if not (-2.2 < x < 4.2 and -2.2 < y < 4.2):
                break
            if any(math.hypot(x - g["x"], y - g["y"]) < 0.85 for g in gates):
                break
            if math.hypot(x, y) < 0.75:
                break
            gates.append({"x": x, "y": y, "yaw": math.atan2(math.sin(yaw), math.cos(yaw))})
        if len(gates) == count:
            return gates


def hard_track(rng, count=5):
    """Harder layouts for testing only (never used in training): gates 0.85-1.3 m apart,
    turns of 30-140 degrees at nearly every gate, S-bends half the time."""
    while True:
        x, y, yaw, gates = 0.0, 0.0, 0.0, []
        for i in range(count):
            turn = 0.0
            if i:
                turn = rng.uniform(0.5, 2.4) * (1.0 if rng.random() > 0.5 else -1.0)
            length = rng.uniform(0.85, 1.3)
            x += length * math.cos(yaw + turn / 2)
            y += length * math.sin(yaw + turn / 2)
            yaw += turn
            if not (-2.2 < x < 4.2 and -2.2 < y < 4.2):
                break
            if any(math.hypot(x - g["x"], y - g["y"]) < 0.85 for g in gates):
                break
            if math.hypot(x, y) < 0.75:
                break
            gates.append({"x": x, "y": y, "yaw": math.atan2(math.sin(yaw), math.cos(yaw))})
        if len(gates) == count:
            return gates


class RoverPolicyEnv(gym.Env):
    def __init__(self, random_tracks=False, randomize=True, render_mode=None,
                 practice_prob=0.0):
        """Default: the repo track with small gate shifts and the calibrated physics.

        practice_prob (training only) is the fraction of episodes that start just
        past gate 4, to practice the last turn.
        """
        self.practice_prob = practice_prob
        self.base = RemyRacingEnv(
            gate_count=5, episode_steps=2000, spawn_jitter=0.05 if randomize else 0.0,
            motor_file=PROFILE / "motor.yaml",
            residual_model=PROFILE / "planar_residual.json", render_mode=render_mode)
        self._fixed_gates = [dict(g) for g in self.base._track["gates"]]
        self.random_tracks, self.randomize = random_tracks, randomize
        self.scale = WHEEL_CAP / self.base._speed_limit
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        if self.random_tracks:
            gates = random_track(rng)
        else:
            gates = [dict(g) for g in self._fixed_gates]
            if self.randomize:
                for g in gates:  # tolerate imperfect gate placement
                    g["x"] += rng.uniform(-GATE_SHIFT, GATE_SHIFT)
                    g["y"] += rng.uniform(-GATE_SHIFT, GATE_SHIFT)
                    g["yaw"] += rng.uniform(-GATE_TURN, GATE_TURN)
        self.base._track["gates"] = [dict(g) for g in gates]
        self.practice = bool(self.practice_prob and rng.random() < self.practice_prob)
        options = None
        if self.practice:
            g = gates[3]
            back = rng.uniform(0.25, 0.55)  # metres past gate 4, so the rear clears the posts
            options = {"spawn": (g["x"] + back * math.cos(g["yaw"]),
                                 g["y"] + back * math.sin(g["yaw"]) + rng.uniform(-0.05, 0.05),
                                 g["yaw"] + rng.uniform(-0.2, 0.2))}
        seed_value = int(rng.integers(2**31))
        try:
            _, info = self.base.reset(seed=seed_value, options=options)
        except ValueError:  # on a random track the practice spot can hit another gate
            if not self.practice:
                raise
            self.practice = False
            _, info = self.base.reset(seed=seed_value)
        if self.practice:
            self.base._tracker.index = 4
            info["gates_passed"] = 4
        on = float(self.randomize)
        self.delay = int(rng.integers(0, 3)) if self.randomize else 0       # 0-40 ms
        self.gain = 1.0 + on * rng.uniform(-0.07, 0.07, 2)                  # motor mismatch
        # Survey and odometry error: a fixed offset on where each gate appears to be.
        self.survey = on * rng.normal(0.0, (0.02, 0.02, 0.02), (5, 3))
        self.queue = [np.zeros(2)] * self.delay
        self.last = np.zeros(2)
        return self._obs(info), info

    def _obs(self, info):
        state = self.base.dynamics_state()
        speed, yaw_rate = state[7], state[12]
        wheels = state[15:17].copy()
        x, y = info["position_m"][:2]
        pose = np.array([x, y, info["roll_pitch_yaw_rad"][2]])
        if self.randomize:
            speed += self.np_random.normal(0, 0.02)
            yaw_rate += self.np_random.normal(0, 0.03)
            wheels += self.np_random.normal(0, 0.25, 2)
            pose += self.np_random.normal(0, (0.005, 0.005, 0.008))
        gates = [{"x": g["x"] + e[0], "y": g["y"] + e[1], "yaw": g["yaw"] + e[2]}
                 for g, e in zip(self.base._tracker.track["gates"], self.survey)]
        return policy_observation(speed, yaw_rate, wheels, self.last, pose, gates,
                                  info["gates_passed"])

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.queue.append(action)
        applied = self.queue.pop(0)
        _, reward, terminated, truncated, info = self.base.step(
            np.clip(applied * self.gain, -1.0, 1.0) * self.scale)
        # Discourage jerky commands, which transfer poorly to hardware.
        reward -= SMOOTH_COEF * float(np.sum((action - self.last) ** 2))
        # Drive nose first and do not spin: the rover otherwise swaps ends at every gate.
        state = self.base.dynamics_state()
        reward -= CONTROL_DT * (REVERSE_COEF * max(0.0, -state[7])
                                + SPIN_COEF * max(0.0, abs(state[12]) - SPIN_FREE))
        info["practice"] = self.practice
        if info["outcome"] in ("collision", "tip"):
            reward += CRASH_REFUND
        self.last = action
        return self._obs(info), reward, terminated, truncated, info

    def close(self):
        self.base.close()
