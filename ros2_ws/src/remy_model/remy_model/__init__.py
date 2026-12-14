"""Shared nominal vehicle profile, independent of ROS and the physics backend."""
from pathlib import Path
import math
import os

import yaml

MOUNTS = ("board", "asm330", "lis2dux12", "battery", "lidar", "zed")
DEFAULT_FILE = Path(__file__).with_name("vehicle.yaml")


def load_vehicle(path=None, *, calibration_file=None):
    """Load defaults, optional environment profile, then an explicit override.

    Explicit overrides win. Never silently replace a malformed selected file.
    """
    vehicle = yaml.safe_load(DEFAULT_FILE.read_text())
    for selected in (os.environ.get("REMY_VEHICLE_FILE"), path):
        if selected:
            source = Path(selected).expanduser()
            data = yaml.safe_load(source.read_text())
            if not isinstance(data, dict) or set(data) - set(vehicle):
                raise ValueError(f"Invalid vehicle profile keys in {source}")
            vehicle.update(data)
    if calibration_file:
        calibration = yaml.safe_load(Path(calibration_file).expanduser().read_text())
        if not isinstance(calibration, dict):
            raise ValueError("Operator calibration must be a mapping")
        for key in ("wheel_radius", "wheel_separation"):
            if key in calibration.get("wheels", {}):
                vehicle[key] = calibration["wheels"][key]
        for mount, pose in calibration.get("mounts", {}).items():
            if mount not in MOUNTS or not isinstance(pose, dict):
                raise ValueError(f"Invalid operator mount: {mount}")
            for key in ("xyz", "rpy"):
                if key in pose:
                    vehicle[f"{mount}_{key}"] = pose[key]
    for key, value in vehicle.items():
        if key.endswith(("_xyz", "_rpy")):
            if not isinstance(value, (list, tuple)) or len(value) != 3:
                raise ValueError(f"{key} must contain three numbers")
            vehicle[key] = [float(x) for x in value]
            if not all(math.isfinite(x) for x in vehicle[key]):
                raise ValueError(f"{key} must be finite")
        else:
            if isinstance(value, bool):
                raise ValueError(f"{key} must be numeric")
            vehicle[key] = float(value)
            if not math.isfinite(vehicle[key]):
                raise ValueError(f"{key} must be finite")
    for key in ("body_mass", "wheel_radius", "wheel_separation", "wheel_mu", "stereo_baseline"):
        if vehicle[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("gyro_noise", "accel_noise", "lidar_noise"):
        if vehicle[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    a, b, c = (vehicle[k] for k in ("ixx", "iyy", "izz"))
    d, e, f = (vehicle[k] for k in ("ixy", "ixz", "iyz"))
    if any((a, b, c, d, e, f)):
        if min(a, b, c) <= 0 or a*b <= d*d or a*b*c+2*d*e*f-a*f*f-b*e*e-c*d*d <= 0:
            raise ValueError("Supply a positive definite inertia tensor, or all zeros")
        aa, bb, cc = (b+c-a)/2, (a+c-b)/2, (a+b-c)/2
        if min(aa, bb, cc, aa*bb-d*d, aa*cc-e*e, bb*cc-f*f,
               aa*bb*cc-2*d*e*f-aa*f*f-bb*e*e-cc*d*d) < -1e-14:
            raise ValueError("Inertia violates the principal-moment triangle inequalities")
    return vehicle


def xacro_mappings(vehicle):
    return {key: " ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)
            for key, value in vehicle.items()}
