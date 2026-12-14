"""ROS-free geometry, sensor sampling, and configuration validation."""
from __future__ import annotations

import math
from pathlib import Path
import random
import xml.etree.ElementTree as ET


def finite_positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def motor_settings(defaults, override_path=None):
    """Validate the motor settings shared by PyBullet and Gazebo."""
    keys = ("max_wheel_rad_s", "kp", "ki", "max_torque")
    config = {key: defaults[key] for key in keys}
    if override_path is not None:
        import yaml
        extra = yaml.safe_load(Path(override_path).expanduser().read_text())
        if not isinstance(extra, dict) or extra.keys() - config.keys():
            raise ValueError(f"Motor profile must only contain {', '.join(keys)}")
        config.update(extra)
    config["max_wheel_rad_s"] = finite_positive(config["max_wheel_rad_s"], "max_wheel_rad_s")
    for key in ("kp", "ki", "max_torque"):
        pair = config[key]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{key} must contain left and right values")
        pair = [float(v) for v in pair]
        if any(not math.isfinite(v) or v < 0 for v in pair):
            raise ValueError(f"{key} values must be finite and nonnegative")
        if key == "max_torque" and any(not 0 < v <= 1.0 for v in pair):
            raise ValueError("max_torque values must be in (0, 1] N m")
        config[key] = pair
    return config


def sample_current(stamp, epoch_start, clock_stamp):
    """Reject pre-epoch samples and buffered future samples after a time reset."""
    return math.isfinite(stamp) and stamp+1e-9 >= epoch_start and (
        clock_stamp is None or stamp <= clock_stamp+0.05)


def validate_vehicle(vehicle):
    for name in ("body_mass", "wheel_radius", "wheel_separation", "wheel_mu"):
        finite_positive(vehicle[name], name)
    finite_positive(vehicle.get("stereo_baseline", 0.063), "stereo_baseline")
    for name in ("gyro_noise", "accel_noise", "lidar_noise"):
        value = float(vehicle.get(name, 0.))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    for name in ("com_x", "com_y", "com_z", "ixx", "iyy", "izz", "ixy", "ixz", "iyz"):
        if not math.isfinite(float(vehicle[name])):
            raise ValueError(f"{name} must be finite")
    diagonal = [float(vehicle[k]) for k in ("ixx", "iyy", "izz")]
    if any(diagonal):
        if not all(v > 0 for v in diagonal):
            raise ValueError("Supply all three positive measured inertia diagonals, or all zero")
        a, b, c = diagonal
        d, e, f = (float(vehicle[k]) for k in ("ixy", "ixz", "iyz"))
        if a*b <= d*d or a*b*c+2*d*e*f-a*f*f-b*e*e-c*d*d <= 0:
            raise ValueError("Inertia tensor must be positive definite")
        # Triangle inequalities apply to principal moments, equivalently
        # positive semidefiniteness of trace(I)/2 * identity - I.
        aa, bb, cc = (b+c-a)/2, (a+c-b)/2, (a+b-c)/2
        if min(aa, bb, cc, aa*bb-d*d, aa*cc-e*e, bb*cc-f*f,
               aa*bb*cc-2*d*e*f-aa*f*f-bb*e*e-cc*d*d) < -1e-14:
            raise ValueError("Inertia violates rigid-body principal-moment inequalities")
    elif any(float(vehicle[k]) != 0 for k in ("ixy", "ixz", "iyz")):
        raise ValueError("Off-diagonals require measured diagonal overrides")
    return vehicle


def validate_track(track, wheel_separation):
    for name in ("opening", "post_width", "height", "clearance"):
        finite_positive(track[name], name)
    if track["opening"] <= wheel_separation + 0.0265 + 2*track["clearance"]:
        raise ValueError("Gate opening must exceed rover width plus both clearance margins")
    if len(track["gates"]) != 5:
        raise ValueError("The basic environment requires exactly five ordered gates")
    for gate in track["gates"]:
        if not all(math.isfinite(float(gate[k])) for k in ("x", "y", "yaw")):
            raise ValueError("Gate poses must be finite")
        # Keep posts safely inside the fixed 8x8 arena.
        extent = track["opening"]/2 + track["post_width"]
        if not (-2.9+extent < gate["x"] < 4.9-extent and
                -2.9+extent < gate["y"] < 4.9-extent):
            raise ValueError("Gate lies too close to an arena wall")
    return track


def configure_world(template, track):
    """Apply parameters to the hand-authored gate models, preserving the world."""
    root = ET.parse(template).getroot()
    world = root.find("world")
    for index, gate in enumerate(track["gates"], 1):
        model = world.find(f"model[@name='gate_{index}']")
        if model is None:
            raise ValueError(f"World template missing gate_{index}")
        model.find("pose").text = f"{gate['x']} {gate['y']} 0 0 0 {gate['yaw']}"
        width, height, opening = (track[k] for k in ("post_width", "height", "opening"))
        for side, sign in (("left", 1), ("right", -1)):
            link = model.find(f"link[@name='{side}_post']")
            link.find("pose").text = f"0 {sign*(opening+width)/2} {height/2} 0 0 0"
            for size in link.findall(".//box/size"):
                size.text = f"{width} {width} {height}"
        bar = model.find("link[@name='crossbar']")
        bar.find("pose").text = f"0 0 {height+width/2} 0 0 0"
        for size in bar.findall(".//box/size"):
            size.text = f"{width} {opening+2*width} {width}"
    return ET.tostring(root, encoding="unicode")


def rpy(q):
    x, y, z, w = q
    roll = math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    pitch = math.asin(max(-1., min(1., 2*(w*y-z*x))))
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return roll, pitch, yaw


def rotate(q, vector):
    x, y, z, w = q
    vx, vy, vz = vector
    tx, ty, tz = 2*(y*vz-z*vy), 2*(z*vx-x*vz), 2*(x*vy-y*vx)
    return (vx+w*tx+y*tz-z*ty, vy+w*ty+z*tx-x*tz, vz+w*tz+x*ty-y*tx)


def footprint(separation):
    half_width = separation/2 + 0.01325
    return [(-0.164, -half_width), (0.062, -half_width),
            (0.062, half_width), (-0.164, half_width)]


def gate_crossing(previous, current, gate, opening, clearance, corners):
    nx, ny = math.cos(gate["yaw"]), math.sin(gate["yaw"])
    tx, ty = -ny, nx
    d0 = (previous[0]-gate["x"])*nx+(previous[1]-gate["y"])*ny
    d1 = (current[0]-gate["x"])*nx+(current[1]-gate["y"])*ny
    if not d0 < 0 <= d1:
        return None
    fraction = -d0/(d1-d0)
    px = previous[0]+fraction*(current[0]-previous[0])
    py = previous[1]+fraction*(current[1]-previous[1])
    delta = math.atan2(math.sin(current[2]-previous[2]), math.cos(current[2]-previous[2]))
    yaw = previous[2]+fraction*delta
    c, s = math.cos(yaw), math.sin(yaw)
    offsets = [(px-gate["x"]+c*x-s*y)*tx+(py-gate["y"]+s*x+c*y)*ty
               for x, y in corners]
    if min(offsets) >= -opening/2+clearance and max(offsets) <= opening/2-clearance:
        return fraction
    return None


class GateTracker:
    def __init__(self, track, separation):
        self.track = track
        self.corners = footprint(separation)
        self.reset()

    def reset(self):
        self.index = 0
        self.previous = None

    def update(self, pose):
        crossed = []
        if self.previous is not None:
            fraction = -1.0
            while self.index < len(self.track["gates"]):
                crossing = gate_crossing(self.previous, pose, self.track["gates"][self.index],
                                         self.track["opening"], self.track["clearance"], self.corners)
                if crossing is None or crossing < fraction:
                    break
                fraction = crossing
                self.index += 1
                crossed.append(self.index)
        self.previous = tuple(pose)
        return crossed


def support_margin(point, separation, inset=0.005):
    """Signed distance to the triangular support edges, minus an inset (metres)."""
    polygon = [(0., separation/2), (-0.14, 0.), (0., -separation/2)]
    margins = []
    for a, b in zip(polygon, polygon[1:]+polygon[:1]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        margins.append((dx*(point[1]-a[1])-dy*(point[0]-a[0]))/math.hypot(dx, dy)-inset)
    return min(margins)


def whole_com(vehicle):
    total = vehicle["body_mass"]+0.16+0.04
    return ((vehicle["body_mass"]*vehicle["com_x"]-0.04*0.14)/total,
            vehicle["body_mass"]*vehicle["com_y"]/total,
            (vehicle["body_mass"]*vehicle["com_z"]+0.04*(0.0278-vehicle["wheel_radius"]))/total)


def raw_imu(message, gyro_bias, accel_bias, gyro_noise, accel_noise):
    """Convert a simulated IMU sample to the hardware raw-measurement contract."""
    message.header.frame_id = "asm330_link"
    message.orientation.x = message.orientation.y = message.orientation.z = 0.0
    message.orientation.w = 1.0
    message.orientation_covariance = [-1.0]+[0.0]*8
    for field, bias in (("angular_velocity", gyro_bias), ("linear_acceleration", accel_bias)):
        vector = getattr(message, field)
        vector.x += bias[0]; vector.y += bias[1]; vector.z += bias[2]
    message.angular_velocity_covariance = [gyro_noise**2 if i in (0, 4, 8) else 0.0 for i in range(9)]
    message.linear_acceleration_covariance = [accel_noise**2 if i in (0, 4, 8) else 0.0 for i in range(9)]
    return message


class EncoderSampler:
    def __init__(self, ticks=1440, velocity_noise=0., seed=0):
        self.ticks = finite_positive(ticks, "ticks_per_rev")
        self.noise = float(velocity_noise)
        if not math.isfinite(self.noise) or self.noise < 0:
            raise ValueError("velocity_noise must be finite and nonnegative")
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = random.Random(self.seed)
        self.origin = None

    def sample(self, position, velocity):
        if self.origin is None:
            self.origin = tuple(position)
        counts = [round((p-o)*self.ticks/(2*math.pi)) for p, o in zip(position, self.origin)]
        raw = [(count+2**31) % 2**32-2**31 for count in counts]
        quantized = [count*2*math.pi/self.ticks for count in counts]
        speed = [v+self.rng.gauss(0, self.noise) for v in velocity]
        return raw, counts, quantized, speed
