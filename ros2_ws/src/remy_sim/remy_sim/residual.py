"""Bounded, portable residual generalized forces. NumPy training; JSON checkpoints.

Output order: left/right joint torque [Nm], chassis Fx/Fy/Fz [N], chassis Mx/My/Mz [Nm].
Forces use body axes and act at chassis COM. Positive wheel torque rolls forward.
The network is evaluated at 50 Hz; physics and the nominal PI retain their rates.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FEATURES = ("reference_left", "reference_right", "wheel_left", "wheel_right",
            "velocity_x", "velocity_y", "velocity_z", "roll_rate", "pitch_rate", "yaw_rate",
            "up_x", "up_y", "up_z", "previous_reference_left", "previous_reference_right",
            "previous_wheel_left", "previous_wheel_right")
OUTPUTS = ("wheel_torque_left", "wheel_torque_right", "force_x", "force_y", "force_z",
           "torque_x", "torque_y", "torque_z")
DEFAULT_LIMITS = np.array([0.04, 0.04, 2.0, 2.0, 0.5, 0.04, 0.04, 0.12])
PHYSICAL_KEYS = ("wheel_radius", "wheel_separation", "body_mass", "com_x", "com_y", "com_z",
                 "ixx", "iyy", "izz", "ixy", "ixz", "iyz", "wheel_mu")


def feature_vector(reference, wheel, body_linear, body_angular, previous_reference, previous_wheel, up):
    return np.asarray([*reference, *wheel, *body_linear, *body_angular, *up,
                       *previous_reference, *previous_wheel], dtype=np.float64)


def scales(vehicle, speed_limit=11.8):
    v = vehicle["wheel_radius"] * speed_limit
    return np.array([speed_limit]*4 + [v]*3 + [2*v/vehicle["wheel_separation"]]*3 + [1.]*3 + [speed_limit]*4)


def planar_weight(up_z, roll_pitch_rate):
    """Fade out the fitted planar correction as the chassis tips or rotates rapidly."""
    tilt = (up_z - 0.9396926207859084) / (0.984807753012208 - 0.9396926207859084)
    rate = (1.25 - roll_pitch_rate) / (1.25 - 0.65)
    return np.clip(np.minimum(tilt, rate), 0., 1.)


class ResidualModel:
    def __init__(self, input_scale, limits=DEFAULT_LIMITS, hidden=32, seed=42):
        if not isinstance(hidden, int) or not 1 <= hidden <= 256:
            raise ValueError("hidden must be between 1 and 256")
        self.input_scale = np.asarray(input_scale, dtype=np.float64)
        self.limits = np.asarray(limits, dtype=np.float64)
        if (self.input_scale.shape != (17,) or self.limits.shape != (8,) or
                not np.isfinite(self.input_scale).all() or not np.isfinite(self.limits).all() or
                np.any(self.input_scale <= 0) or np.any(self.limits <= 0)):
            raise ValueError("Expected 17 positive input scales and 8 positive output limits")
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, 1/np.sqrt(17), (hidden, 17))
        self.b1 = np.zeros(hidden)
        self.w2 = np.zeros((8, hidden))
        self.b2 = np.zeros(8)
        self.metadata = {}

    def predict(self, features):
        x = np.asarray(features, dtype=np.float64)
        if x.shape[-1:] != (17,) or not np.isfinite(x).all():
            raise ValueError("Residual features must have 17 finite values")
        weight = planar_weight(x[..., 12], np.hypot(x[..., 7], x[..., 8])) if self.metadata.get("planar") else 1.
        x = np.clip(x/self.input_scale, -3, 3)
        return np.tanh(np.tanh(x @ self.w1.T+self.b1) @ self.w2.T+self.b2) * self.limits * np.expand_dims(weight, -1)

    def fit(self, features, forces, *, epochs=1000, learning_rate=0.003, seed=42):
        """Train both layers with Adam and shuffled minibatches, in normalized units."""
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(forces, dtype=np.float64)
        if (x.ndim != 2 or x.shape[1] != 17 or y.shape != (len(x), 8) or len(x) < 2 or
                not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("Training arrays must be finite (N,17) and (N,8), N >= 2")
        if epochs < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("epochs and learning_rate must be positive")
        x = np.clip(x/self.input_scale, -3, 3)
        y = np.clip(y/self.limits, -.999, .999)
        params = [self.w1, self.b1, self.w2, self.b2]
        moment = [np.zeros_like(p) for p in params]
        variance = [np.zeros_like(p) for p in params]
        rng, iteration = np.random.default_rng(seed), 0
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), 128):
                idx = order[start:start+128]
                bx, by = x[idx], y[idx]
                h = np.tanh(bx @ self.w1.T + self.b1)
                out = np.tanh(h @ self.w2.T + self.b2)
                g = 2*(out-by)*(1-out*out)/out.size
                gh = (g @ self.w2)*(1-h*h)
                gradients = [gh.T @ bx, gh.sum(axis=0), g.T @ h, g.sum(axis=0)]
                iteration += 1
                for i, (p, gradient) in enumerate(zip(params, gradients)):
                    gradient = np.clip(gradient + 1e-6*p, -5, 5)
                    moment[i] = .9*moment[i] + .1*gradient
                    variance[i] = .999*variance[i] + .001*gradient*gradient
                    p -= learning_rate*(moment[i]/(1-.9**iteration))/(np.sqrt(variance[i]/(1-.999**iteration))+1e-8)
        return float(np.mean((self.predict(features)/self.limits-y)**2))

    def check_vehicle(self, vehicle):
        expected = self.metadata.get("vehicle")
        if expected is not None and any(not np.isclose(vehicle[k], expected[k], rtol=1e-8, atol=1e-10)
                                        for k in PHYSICAL_KEYS):
            raise ValueError("Residual checkpoint was fitted to a different nominal vehicle; retrain it")

    def check_motor(self, kp, ki, torque_limit, speed_limit):
        expected = self.metadata.get("motor")
        if expected is not None:
            for key, value in dict(kp=kp, ki=ki, torque_limit=torque_limit, speed_limit=speed_limit).items():
                if not np.allclose(value, expected[key], rtol=1e-8, atol=1e-10):
                    raise ValueError("Residual checkpoint was fitted to a different nominal motor; retrain it")

    def save(self, path):
        data = dict(version=1, features=list(FEATURES), outputs=list(OUTPUTS), dt=0.02,
                    input_scale=self.input_scale.tolist(), limits=self.limits.tolist(),
                    w1=self.w1.tolist(), b1=self.b1.tolist(), w2=self.w2.tolist(), b2=self.b2.tolist(),
                    metadata=self.metadata)
        Path(path).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if (data.get("version") != 1 or data.get("features") != list(FEATURES) or
                data.get("outputs") != list(OUTPUTS) or data.get("dt") != 0.02):
            raise ValueError("Unsupported residual checkpoint contract")
        model = cls(data["input_scale"], data["limits"], hidden=len(data["b1"]))
        for key in ("w1", "b1", "w2", "b2"):
            array = np.asarray(data[key], dtype=np.float64)
            if array.shape != getattr(model, key).shape or not np.isfinite(array).all():
                raise ValueError(f"Invalid residual weights: {key}")
            setattr(model, key, array)
        model.metadata = data.get("metadata", {})
        return model
