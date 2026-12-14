"""Prepare planar dynamics transitions from the November 21 Remy MCAP bags."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from remy_model import load_vehicle


TOPICS = {
    "/remy/encoders": "encoders", "/diff_drive_controller/cmd_vel_out": "command",
    "/remy/asm330/imu_raw": "imu", "/remy/board_status": "status",
    "/remy/operator_command_log": "operator", "/tf_static": "transforms",
    "/battery_state": "battery", "/scan": "scans",
}
SPLITS = {"train": ("fulltest", "speed1", "speed2"),
          "validation": ("realtest1",), "test": ("speed5", "speed6")}
HIGH_SPEED_FIRMWARE = "822b7dcdca63266b"
RECORDING_RADIUS, RECORDING_SPACING = 0.060, 0.285
DT = 0.02


def vector(value):
    return value.x, value.y, value.z


def quaternion(value):
    return (*vector(value), value.w)


def read_bag(path, *, include_scans=True):
    streams = defaultdict(list)
    frames, scans, events, firmware = {}, [], [], set()
    encoder_sessions, board_epochs = {}, {}
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        origin = reader.get_summary().statistics.message_start_time // 10**9
        topics = TOPICS if include_scans else [topic for topic in TOPICS if topic != "/scan"]
        for _, channel, record, message in reader.iter_decoded_messages(topics=topics, log_time_order=False):
            key = TOPICS[channel.topic]
            receipt = (record.log_time - origin * 10**9) * 1e-9
            if key == "transforms":
                for transform in message.transforms:
                    frames[transform.child_frame_id] = (
                        transform.header.frame_id,
                        Rotation.from_quat(quaternion(transform.transform.rotation)),
                        np.array(vector(transform.transform.translation)),
                    )
                continue
            if key == "operator":
                data = json.loads(message.data)
                if data.get("command", {}).get("name") in {"arm", "rearm", "disarm", "stop", "estop"}:
                    events.append(receipt)
                continue
            stamp = message.header.stamp
            stamp = (stamp.sec - origin) + stamp.nanosec * 1e-9
            if key == "encoders":
                session = (message.session, message.boot_nonce)
                session = encoder_sessions.setdefault(session, len(encoder_sessions))
                left, right = message.position_rad
                left_rate, right_rate = message.velocity_rad_s
                values = (-right, left, -right_rate, left_rate,
                          all(message.valid) and message.time_synchronized, session)
            elif key == "command":
                values = message.twist.linear.x, message.twist.angular.z
            elif key == "imu":
                values = (*vector(message.angular_velocity), *vector(message.linear_acceleration))
            elif key == "status":
                epoch = (message.session, message.boot_nonce, message.arm_epoch)
                epoch = board_epochs.setdefault(epoch, len(board_epochs))
                firmware.add(message.firmware_build_id)
                values = (message.time_synchronized and message.link_state == 5 and
                          (message.active_groups & message.armed_groups & 1) != 0 and
                          message.fault_flags == 0 and message.stop_reason == 0, epoch)
            elif key == "battery":
                values = (message.voltage,)
            elif key == "scans":
                scans.append((stamp, message))
                continue
            streams[key].append((stamp, receipt, *values))
    arrays = {}
    for topic, rows in streams.items():
        rows = np.asarray(rows)
        order = np.argsort(rows[:, 0], kind="stable")
        _, first = np.unique(rows[order, 0], return_index=True)
        arrays[topic] = rows[order[first]]
    return arrays, frames, sorted(scans, key=lambda item: item[0]), events, sorted(firmware)


def mount(frames, frame):
    """Return the rigid transform from a recorded sensor frame to the axle."""
    rotation, offset = Rotation.identity(), np.zeros(3)
    while frame != "base_link":
        frame, step_rotation, step_offset = frames[frame]
        offset = step_rotation.apply(offset) + step_offset
        rotation = step_rotation * rotation
    return rotation, offset


def interpolate(table, times):
    return np.stack([np.interp(times, table[:, 0], x) for x in table[:, 2:].T], axis=-1)


def bracket(table, times, max_gap):
    """Return bounding rows and coverage without interpolating across long gaps."""
    right = np.searchsorted(table[:, 0], times).clip(1, len(table)-1)
    left = right-1
    good = ((times >= table[left, 0]) & (times <= table[right, 0]) &
            (table[right, 0] - table[left, 0] <= max_gap))
    return left, right, good


def rotation2(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array(((c, -s), (s, c)))


def scan_points(message, rotation, offset):
    ranges = np.asarray(message.ranges, dtype=np.float64)
    angles = message.angle_min + np.arange(len(ranges)) * message.angle_increment
    good = np.isfinite(ranges) & (ranges > max(0.22, message.range_min)) & (ranges < 7.0)
    ranges = np.where(good, ranges, 0.)
    points = rotation.apply(np.c_[ranges*np.cos(angles), ranges*np.sin(angles), np.zeros(len(ranges))])
    return points[:, :2] + offset[:2], good


def scan_normals(points, valid):
    baseline = np.roll(points, -2, axis=0) - np.roll(points, 2, axis=0)
    length = np.linalg.norm(baseline, axis=1)
    keep = valid & np.roll(valid, 2) & np.roll(valid, -2) & (length > 0.012) & (length < 0.24)
    normals = baseline[keep][:, [1, 0]] * [-1, 1] / length[keep, None]
    return points[keep], normals


def match_scan(source, reference, normals, guess):
    """Estimate the current-to-previous axle transform by robust point-to-line ICP."""
    if min(len(source), len(reference)) < 55:
        return None
    tree = cKDTree(reference)
    translation, yaw = np.array(guess[:2]), guess[2]
    for _ in range(18):
        rotated = source @ rotation2(yaw).T
        points = rotated + translation
        distance, idx = tree.query(points)
        mask = distance < 0.24
        if mask.sum() < max(45, 0.45 * len(source)):
            return None
        idx = idx[mask]
        n = normals[idx]
        error = np.sum(n*(points[mask] - reference[idx]), axis=1)
        weight = np.sqrt(np.minimum(1., .025/np.maximum(abs(error), 1e-9)))
        rotational = np.sum(n*rotated[mask][:, [1, 0]]*[-1, 1], axis=1)
        design = np.c_[n, rotational] * weight[:, None]
        if np.linalg.eigvalsh(design[:, :2].T @ design[:, :2])[0] < .06 * np.sum(weight**2):
            return None
        step = np.linalg.lstsq(design, -error*weight, rcond=None)[0]
        translation += step[:2]
        yaw += step[2]
        if np.linalg.norm(step) < 0.0002:
            rms = float(np.sqrt(np.average(error**2, weights=weight**2)))
            return np.r_[translation, yaw] if rms <= .037 else None
    return None


def clean_samples(streams, frames, events, delay):
    """Resample the wheel/IMU data and mask bad authority, impact and tilt windows."""
    enc, imu, commands, status = (streams[name] for name in ("encoders", "imu", "command", "status"))
    if len(status) < 2:
        raise ValueError("Bag has insufficient board status to establish authority")
    duration = min(enc[-1, 0], imu[-1, 0], commands[-1, 0])
    times = np.arange(0, int(duration/DT)+1)*DT
    wheel = interpolate(enc, times)[:, :4]
    ei, ej, wheel_ok = bracket(enc, times, .045)
    wheel_ok &= (enc[ei, 6] == 1) & (enc[ej, 6] == 1) & (enc[ei, 7] == enc[ej, 7])
    si, sj, status_ok = bracket(status, times, 1.25)
    status_ok &= (status[si, 2] == 1) & (status[sj, 2] == 1) & (status[si, 3] == status[sj, 3])

    idx = np.searchsorted(commands[:, 0], times-delay, side="right") - 1
    reference = commands[idx.clip(0), 2:]
    cmd_ok = (idx >= 0) & (times-delay-commands[idx.clip(0), 0] < .045)
    references = (reference[:, :1] + reference[:, 1:]*[-RECORDING_SPACING/2, RECORDING_SPACING/2]) / RECORDING_RADIUS

    rotation, _ = mount(frames, "asm330_link")
    values = interpolate(imu, times)
    gyro = rotation.apply(values[:, :3])
    accel = rotation.apply(values[:, 3:])
    accel_norm = np.linalg.norm(accel, axis=1)
    _, _, imu_ok = bracket(imu, times, .055)
    at_rest = ((np.max(abs(wheel[:, 2:]), axis=1) < .19) &
               (np.max(abs(references), axis=1) < .1) & (abs(accel_norm - 9.55) < .35) &
               (accel[:, 2] > 8.9) & imu_ok)
    stationary = uniform_filter1d(at_rest.astype(float), size=31) > .999
    if stationary.sum() < 20:
        raise ValueError("Bag has no clean stationary block for gyro bias estimation")
    bias = np.median(gyro[stationary], axis=0)
    gyro -= bias
    slow_accel = uniform_filter1d(accel, size=17, axis=0)
    disturbance = ((accel_norm > 17.0) | (accel_norm < 5.0) | (np.max(abs(values[:, 3:]), axis=1) >= 19.0) |
                   (np.linalg.norm(gyro[:, :2], axis=1) > 1.25) | (slow_accel[:, 2] < 7.8) |
                   (np.linalg.norm(slow_accel[:, :2], axis=1) > 4.5))
    for event in events:
        disturbance |= (times >= event-.25) & (times <= event+.30)
    # Keep the clean approach and braking, but allow for impact timing uncertainty and handling.
    disturbed = maximum_filter1d(disturbance, size=65, origin=28)
    motion = ((np.max(abs(wheel[:, 2:]), axis=1) > 1.) | (np.max(abs(references), axis=1) > 1.))
    motion = maximum_filter1d(motion, size=41)
    good = wheel_ok & imu_ok & cmd_ok & status_ok & ~disturbed & motion
    metrics = dict(seconds=float(times[-1]), authority_seconds=float(status_ok.sum()*DT),
                   disturbance_seconds=float((disturbed & status_ok).sum()*DT),
                   eligible_seconds=float(good.sum()*DT),
                   gyro_bias_rad_s=bias.tolist(), gyro_noise_rad_s=np.std(gyro[stationary], axis=0).tolist(),
                   battery_median_v=float(np.nanmedian(streams["battery"][:, 2])),
                   encoder_delay_ms=float(np.median(enc[:, 1]-enc[:, 0])*1000),
                   imu_delay_ms=float(np.median(imu[:, 1]-imu[:, 0])*1000))
    return times, wheel, gaussian_filter1d(gyro, 1.25, axis=0), references, good, metrics


def scan_segments(scans, frames, times, gyro, good):
    rotation, offset = mount(frames, "lidar_link")
    segments, current, previous = [], [], None
    guess_v = np.zeros(2)
    for stamp, message in scans:
        # The LD19 recording stamps publication, roughly one scan period after the first ray.
        stamp -= min(max(message.scan_time, .07), .13)/2
        index = round(stamp/DT)
        if not 1 <= index < len(times)-1 or not good[index]:
            if len(current) >= 5: segments.append(np.asarray(current))
            current, previous, guess_v = [], None, np.zeros(2)
            continue
        raw, mask = scan_points(message, rotation, offset)
        # Use the previous lidar motion for translation deskew and the onboard gyro for yaw.
        dt_rays = ((len(raw)-1)/2 - np.arange(len(raw))) * message.time_increment
        yaw_rays = np.interp(stamp + dt_rays, times, gyro[:, 2]) * dt_rays
        c, s = np.cos(yaw_rays), np.sin(yaw_rays)
        raw = np.c_[c*raw[:, 0]-s*raw[:, 1], s*raw[:, 0]+c*raw[:, 1]] + dt_rays[:, None]*guess_v
        points, normals = scan_normals(raw, mask)
        if previous is not None:
            old_stamp, ref, ref_normals = previous
            dt = stamp-old_stamp
            yaw_guess = float(np.interp((stamp+old_stamp)/2, times, gyro[:, 2])) * dt
            motion = None
            if .065 < dt < .145 and np.all(good[max(0, round(old_stamp/DT)):index+1]):
                motion = match_scan(raw[mask], ref, ref_normals, [*(guess_v*dt), yaw_guess])
            if motion is not None and (np.linalg.norm(motion[:2]) < 2.2*dt and abs(motion[2]-yaw_guess) < .085):
                prior = current[-1]
                pose = np.r_[prior[1:3] + rotation2(prior[3]) @ motion[:2], prior[3]+motion[2]]
                current.append([stamp, *pose])
                guess_v = rotation2(-motion[2]) @ motion[:2] / dt
            else:
                if len(current) >= 5: segments.append(np.asarray(current))
                current, guess_v = [], np.zeros(2)
        if not current:
            current = [[stamp, 0., 0., 0.]]
        previous = stamp, points, normals
    if len(current) >= 5: segments.append(np.asarray(current))
    return segments


def transitions(times, wheel, gyro, references, good, segments, radius):
    parts = []
    for segment in segments:
        begin, end = np.searchsorted(times, [segment[0, 0]+.10, segment[-1, 0]-.10])
        if end-begin < 14:
            continue
        # Smooth 10 Hz lidar poses before differentiating at the 50 Hz simulation interval.
        smooth = gaussian_filter1d(segment[:, 1:], .65, axis=0, mode="nearest")
        curve = CubicSpline(segment[:, 0], smooth, axis=0)
        indices = np.arange(begin, end)
        sample_times = times[indices]
        x, y, yaw = curve(sample_times).T
        dx, dy, _ = curve(sample_times, 1).T
        c, s = np.cos(yaw), np.sin(yaw)
        vx, vy = c*dx+s*dy, -s*dx+c*dy
        z = np.zeros(len(indices))
        q = np.c_[z, z, np.sin(yaw/2), np.cos(yaw/2)]
        yaw_rate = gyro[indices, 2]
        valid = (good[indices] & (np.hypot(vx, vy) < 1.85) & (abs(vy) < .45) &
                 (abs(vx-radius*wheel[indices, 2:].mean(axis=1)) < .60))
        states = np.c_[x, y, z+radius, q, vx, vy, z, gyro[indices, :2], yaw_rate, wheel[indices]]
        edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
        for left, right in zip(edges[::2], edges[1::2]):
            # Short rollouts let us compare local dynamics without rewarding relocalization drift.
            for start in range(left, right-13, 51):
                stop = min(start+51, right)
                if stop-start >= 14:
                    parts.append((states[start:stop], references[indices[start:stop-1]]))
    return parts


def save_dataset(path, parts, gain, limit):
    states = np.concatenate([part[0][:-1] for part in parts])
    next_states = np.concatenate([part[0][1:] for part in parts])
    actions = np.concatenate([np.clip(part[1]*gain, -limit, limit) for part in parts])
    starts = np.concatenate([np.arange(len(part[1])) == 0 for part in parts])
    np.savez_compressed(path, states=states, next_states=next_states, actions=actions,
                        episode_starts=starts, dt=DT)


def wheel_windows(runs, delay):
    measured, commanded = [], []
    for streams, frames, _, events in runs:
        _, wheel, _, reference, valid, _ = clean_samples(streams, frames, events, delay)
        for start in range(0, len(wheel)-12, 3):
            stop = start+12
            velocity = wheel[start:stop+1, 2:]
            commands = reference[start:stop]
            if valid[start:stop+1].all() and max(np.max(abs(velocity)), np.max(abs(commands))) >= 2.:
                measured.append(velocity)
                commanded.append(commands)
    return np.asarray(measured), np.asarray(commanded)


def wheel_response(parameters, measured, commanded):
    left_gain, right_gain, limit, rise, brake, ceiling = parameters
    targets = np.clip(commanded*[left_gain, right_gain], -limit, limit)
    actual, steps = measured[:, 0].copy(), []
    for target in targets.transpose(1, 0, 2):
        accelerating = (actual*target >= 0) & (abs(target) >= abs(actual))
        alpha = 1-np.exp(-DT/np.where(accelerating, rise, brake))
        actual += np.clip(alpha*(target-actual), -DT*ceiling, DT*ceiling)
        steps.append(actual.copy())
    return np.stack(steps, axis=1)


def fit_wheel_response(runs):
    """Fit effective gain, saturation and lag to short wheel-speed rollouts."""
    candidates = []
    for delay in np.arange(0, .050, .005):
        measured, commanded = wheel_windows(runs, delay)
        if not len(measured):
            raise ValueError("No clean wheel response windows for calibration")

        def error(parameters):
            return (wheel_response(parameters, measured, commanded)-measured[:, 1:]).ravel()

        fit = least_squares(error, [1.1, 1.1, 43, .08, .06, 150],
                            bounds=([.7, .7, 30., .015, .015, 45.], [1.6, 1.6, 59., .5, .5, 500.]),
                            loss="soft_l1", f_scale=.9)
        candidates.append((fit.cost/error(fit.x).size, float(delay), fit.x, len(measured)))
    _, delay, p, count = min(candidates, key=lambda value: value[0])
    return dict(lag_s=delay, gains=p[:2].tolist(), limit_rad_s=float(p[2]),
                rise_fit_s=float(p[3]), braking_fit_s=float(p[4]), time_constant_fit_floor_s=.015,
                acceleration_ceiling_fit_rad_s2=float(p[5]), fit_windows=count)


def sustained_speed(parts, radius):
    values = []
    for states, _ in parts:
        if len(states) < 15:
            continue
        forward = np.lib.stride_tricks.sliding_window_view(states[:, 7], 15)
        yaw = np.lib.stride_tricks.sliding_window_view(states[:, 12], 15)
        wheel = np.lib.stride_tricks.sliding_window_view(radius*states[:, 15:].mean(axis=1), 15)
        valid = (np.max(abs(yaw), axis=1) < .35) & (np.std(forward, axis=1) < .18)
        coast = np.median(forward, axis=1)
        valid &= abs(coast-np.median(wheel, axis=1)) < .20
        values.extend(abs(coast[valid]).tolist())
    return max(values, default=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bags", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    radius = load_vehicle()["wheel_radius"]
    report, runs = {}, {}
    for name in (name for split in SPLITS.values() for name in split):
        bag, = args.bags.glob(f"*_{name}/*.mcap")
        streams, frames, scans, events, firmware = read_bag(bag)
        if firmware != [HIGH_SPEED_FIRMWARE]:
            raise ValueError(f"{bag} contains an unexpected firmware build: {firmware}")
        runs[name] = (streams, frames, scans, events)
        report[name] = dict(bag=bag.parent.name, firmware=firmware[0])
        print(f"Read {bag.parent.name}", flush=True)
    response = fit_wheel_response([runs[name] for name in SPLITS["train"]])
    for split, names in SPLITS.items():
        parts = []
        for name in names:
            streams, frames, scans, events = runs[name]
            times, wheel, gyro, refs, good, metrics = clean_samples(streams, frames, events, response["lag_s"])
            segments = scan_segments(scans, frames, times, gyro, good)
            run_parts = transitions(times, wheel, gyro, refs, good, segments, radius)
            if not run_parts:
                raise ValueError(f"No valid lidar and encoder transitions in {name}")
            parts += run_parts
            metrics.update(split=split, lidar_segments=len(segments), rollout_windows=len(run_parts),
                           transitions=sum(len(p[1]) for p in run_parts),
                           sustained_straight_lidar_m_s=sustained_speed(run_parts, radius),
                           lidar_forward_peak_m_s=float(max(np.max(abs(s[:, 7])) for s, _ in run_parts)))
            report[name].update(metrics)
            print(f"{name}: {metrics['transitions']} planar transitions", flush=True)
        save_dataset(args.output/f"{split}.npz", parts, np.asarray(response["gains"]), response["limit_rad_s"])
        measured, commands = wheel_windows([runs[name] for name in names], response["lag_s"])
        parameters = [*response["gains"], response["limit_rad_s"], response["rise_fit_s"], response["braking_fit_s"],
                      response["acceleration_ceiling_fit_rad_s2"]]
        response[f"{split}_rmse_rad_s"] = float(np.sqrt(np.mean((wheel_response(parameters, measured, commands)-measured[:, 1:])**2)))
    (args.output/"observations.json").write_text(json.dumps(dict(wheel_response=response, runs=report), indent=2)+"\n")


if __name__ == "__main__":
    main()
