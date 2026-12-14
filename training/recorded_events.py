"""Preserve IMU and wheel traces around impacts, lifting and overturning."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.spatial.transform import Rotation

from recorded_dynamics import DT, bracket, interpolate, mount, read_bag


def body_up(gyro, acceleration, use_accel, valid):
    """Integrate gravity direction using gyro, with correction during steady gravity."""
    rotations = Rotation.from_rotvec(np.where(valid[:, None], -gyro*DT, 0.)).as_matrix()
    up = np.empty_like(gyro)
    current = np.array([0., 0., 1.])
    anchored = False
    for index, rotation in enumerate(rotations):
        if not valid[index]:
            anchored = False
        elif index:
            current = rotation @ current
        if use_accel[index]:
            direction = acceleration[index]/np.linalg.norm(acceleration[index])
            current = .975*current + .025*direction if anchored else direction
            current /= np.linalg.norm(current)
            anchored = True
        up[index] = current
    return up


def extract_events(streams, frames, fallback_bias, radius):
    imu, enc = streams["imu"], streams["encoders"]
    times = np.arange(0, int(min(imu[-1, 0], enc[-1, 0])/DT)+1)*DT
    wheel = interpolate(enc, times)[:, :4]
    il, ir, imu_valid = bracket(imu, times, .055)
    el, er, wheel_valid = bracket(enc, times, .045)
    wheel_valid &= (enc[el, 6] == 1) & (enc[er, 6] == 1) & (enc[el, 7] == enc[er, 7])
    transform, _ = mount(frames, "asm330_link")
    motion = interpolate(imu, times)
    gyro = transform.apply(motion[:, :3])
    acceleration = transform.apply(motion[:, 3:])
    level = acceleration[:, 2] > 8.9
    norm = np.linalg.norm(acceleration, axis=1)
    stopped = wheel_valid & imu_valid & (np.max(abs(wheel[:, 2:]), axis=1) < .2) & (abs(norm-9.55) < .30)
    quiet = uniform_filter1d((stopped & level).astype(float), size=31) > .999
    bias = np.median(gyro[quiet], axis=0) if quiet.sum() >= 20 else fallback_bias
    gyro -= bias
    contact_gravity = (abs(norm - 9.55) < .45) & (np.linalg.norm(gyro, axis=1) < .30) & stopped
    up = body_up(gyro, acceleration, contact_gravity, imu_valid)
    tilt = np.degrees(np.arccos(np.clip(up[:, 2], -1., 1.)))
    tipped = uniform_filter1d((imu_valid & (tilt > 60.)).astype(float), size=7) > .999

    raw_clipped = np.max(abs(imu[:, 5:]), axis=1) >= 19.
    clipped = imu_valid & (raw_clipped[il] | raw_clipped[ir])
    angular = np.linalg.norm(gyro[:, :2], axis=1)
    impulse = imu_valid & ((norm >= 17.) | (norm <= 5.) | clipped | (angular > 1.25))
    triggers = impulse | tipped
    # Include pre-event command and motion and the recovery after the last trigger.
    windows = maximum_filter1d(triggers, size=101, origin=25)
    edges = np.flatnonzero(np.diff(np.r_[False, windows, False]))
    command = streams["command"]
    command_index = np.searchsorted(command[:, 0], times, side="right")-1
    command_valid = (command_index >= 0) & (times-command[command_index.clip(0), 0] < .045)
    commanded = command[command_index.clip(0), 2:]
    status = streams["status"]
    status_index = np.searchsorted(status[:, 0], times, side="right").clip(1)-1
    armed_active = (status[status_index, 2] == 1) & (times >= status[status_index, 0])
    samples, metrics = [], []
    for left, right in zip(edges[::2], edges[1::2]):
        section = slice(left, right)
        trigger = left + np.flatnonzero(triggers[section])[0]
        relative = times[section]-times[trigger]
        stamp = float(times[trigger])
        label = "tip" if tipped[section].any() else "disturbance"
        data = np.c_[relative, commanded[section], wheel[section], gyro[section], acceleration[section],
                     up[section], tilt[section], clipped[section], armed_active[section],
                     imu_valid[section], wheel_valid[section], command_valid[section]]
        samples.append(data.astype(np.float32))
        onset = max(left, trigger-5)
        valid = imu_valid[section]
        low_force = valid & (norm[section] < 3.)
        force_edges = np.flatnonzero(np.diff(np.r_[False, low_force, False]))
        low_force_span = max(force_edges[1::2] - force_edges[::2], default=0)*DT
        tip_indices = np.flatnonzero(tipped[section])
        metrics.append(dict(kind=label, trigger_s=stamp, samples=len(data),
                            first_tip_s=float(relative[tip_indices[0]]) if len(tip_indices) else None,
                            peak_tilt_deg=float(max(tilt[section][valid])),
                            peak_roll_pitch_rate_rad_s=float(max(angular[section][valid])),
                            peak_specific_force_m_s2=float(max(norm[section][valid])),
                            longest_below_3_m_s2_s=float(low_force_span),
                            accel_clipped_samples=int(clipped[section].sum()),
                            onset_wheel_equivalent_m_s=float(radius*wheel[onset, 2:].mean()) if wheel_valid[onset] else None))
    return samples, metrics


FIELDS = ("t_rel_s", "recorded_cmd_linear_x", "recorded_cmd_angular_z", "left_position_rad", "right_position_rad",
          "left_velocity_rad_s", "right_velocity_rad_s", "gyro_x_rad_s", "gyro_y_rad_s", "gyro_z_rad_s",
          "accel_x_m_s2", "accel_y_m_s2", "accel_z_m_s2", "up_x", "up_y", "up_z", "tilt_deg",
          "accel_clipped", "armed_active", "imu_valid", "wheel_valid", "command_valid")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bags", type=Path)
    parser.add_argument("prepared", type=Path, help="Directory containing observations.json")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from remy_model import load_vehicle
    radius = load_vehicle()["wheel_radius"]
    runs = json.loads((args.prepared/"observations.json").read_text())["runs"]
    bias = np.median([run["gyro_bias_rad_s"] for run in runs.values()], axis=0)
    records, events, offsets = [], [], [0]
    for path in sorted(args.bags.glob("*/*.mcap")):
        streams, frames, _, _, firmware = read_bag(path, include_scans=False)
        traces, metrics = extract_events(streams, frames, bias, radius)
        for trace, event in zip(traces, metrics):
            records.append(trace)
            offsets.append(offsets[-1]+len(trace))
            events.append(dict(bag=path.parent.name, firmware=firmware, **event))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    signals = np.concatenate(records) if records else np.empty((0, len(FIELDS)), dtype=np.float32)
    np.savez_compressed(args.output, samples=signals, offsets=np.asarray(offsets), fields=np.asarray(FIELDS), dt=DT)
    args.output.with_suffix(".json").write_text(json.dumps(events, indent=2)+"\n")
    print(f"Saved {len(events)} events, including {sum(e['kind']=='tip' for e in events)} detected tips")


if __name__ == "__main__":
    main()
