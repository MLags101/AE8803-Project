"""Policy interface shared by training, simulation test and rover (numpy + math only)."""
import math

import numpy as np

WHEEL_CAP = 42.34      # rad/s at action = 1
WHEEL_RADIUS = 0.0325  # m
SPEED_SCALE = 1.5      # m/s
YAW_RATE_SCALE = 8.0   # rad/s
GATE_SCALE = 3.0       # m
OBS_SIZE = 16


def policy_observation(speed, yaw_rate, wheels, last_action, pose, gates, index):
    """pose = (x, y, yaw) and gates = [{x, y, yaw}, ...] in the same frame."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    obs = [speed / SPEED_SCALE, yaw_rate / YAW_RATE_SCALE,
           wheels[0] / WHEEL_CAP, wheels[1] / WHEEL_CAP, *last_action]
    for i in (index, index + 1):
        if i >= len(gates):
            obs += [0.0] * 5
            continue
        dx, dy = gates[i]["x"] - x, gates[i]["y"] - y
        rel = gates[i]["yaw"] - yaw
        obs += [(c*dx + s*dy) / GATE_SCALE, (-s*dx + c*dy) / GATE_SCALE,
                math.sin(rel), math.cos(rel), 1.0]
    return np.clip(np.asarray(obs, dtype=np.float32), -1.0, 1.0)


# Poses are (x, y, yaw).
def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def compose(a, b):
    """b expressed in a's frame -> outer frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c*b[0] - s*b[1], a[1] + s*b[0] + c*b[1], wrap(a[2] + b[2]))


def relative(origin, pose):
    """pose expressed in origin's frame."""
    c, s = math.cos(origin[2]), math.sin(origin[2])
    dx, dy = pose[0] - origin[0], pose[1] - origin[1]
    return (c*dx + s*dy, -s*dx + c*dy, wrap(pose[2] - origin[2]))


def yaw_from_quaternion(x, y, z, w):
    return math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))


class NumpyPolicy:
    """The exported PPO actor: two tanh layers, linear output, clipped."""

    def __init__(self, path):
        with np.load(path) as data:
            for key, value in (("wheel_cap", WHEEL_CAP), ("speed_scale", SPEED_SCALE),
                               ("yaw_rate_scale", YAW_RATE_SCALE),
                               ("gate_scale", GATE_SCALE), ("obs_size", OBS_SIZE)):
                if not np.isclose(float(data[key]), value):
                    raise ValueError(f"{path}: {key}={float(data[key])}, code expects {value}")
            for key in ("W0", "b0", "W1", "b1", "W2", "b2"):
                setattr(self, key, np.array(data[key], dtype=np.float64))
            self.source = str(data["source"])

    def __call__(self, obs):
        h = np.asarray(obs, dtype=np.float64)
        h = np.tanh(h @ self.W0.T + self.b0)
        h = np.tanh(h @ self.W1.T + self.b1)
        return np.clip(h @ self.W2.T + self.b2, -1.0, 1.0)


class GateProgress:
    """Rover-side gate counter, more forgiving sideways than the simulator's."""

    def __init__(self, gates, opening, lateral_margin=0.30):
        self.gates, self.opening, self.lateral_margin = gates, opening, lateral_margin
        self.reset()

    def reset(self):
        self.index = 0
        self.prev = None

    def update(self, pose):
        """Returns [(gate_index, lateral_m), ...] for gates passed on this update."""
        passed = []
        if self.prev is not None:
            while self.index < len(self.gates):
                g = self.gates[self.index]
                nx, ny = math.cos(g["yaw"]), math.sin(g["yaw"])
                d0 = (self.prev[0]-g["x"])*nx + (self.prev[1]-g["y"])*ny
                d1 = (pose[0]-g["x"])*nx + (pose[1]-g["y"])*ny
                if not (d0 < 0 <= d1):  # must cross in the passage direction
                    break
                f = -d0 / (d1 - d0)
                px = self.prev[0] + f*(pose[0]-self.prev[0])
                py = self.prev[1] + f*(pose[1]-self.prev[1])
                lateral = -(px-g["x"])*ny + (py-g["y"])*nx  # + = left of center
                if abs(lateral) > self.opening/2 + self.lateral_margin:
                    break
                passed.append((self.index, lateral))
                self.index += 1
        self.prev = (pose[0], pose[1])
        return passed


def load_gates(path):
    """Returns (gates, opening) from a gates YAML file."""
    import yaml
    with open(path, encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    gates = [{k: float(g[k]) for k in ("x", "y", "yaw")} for g in data["gates"]]
    return gates, float(data["opening"])
