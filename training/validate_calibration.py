"""Score the calibrated responses and the planar residual on withheld Remy runs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from remy_sim.dynamics_training import evaluate, load_dataset
from remy_sim.gym_env import RemyRacingEnv
from remy_sim.residual import planar_weight


def start_brake_scores(data, env):
    """Replay straight acceleration and braking blocks from recorded initial states."""
    states, targets = data["states"], data["next_states"]
    limit, radius = env._speed_limit, env.vehicle["wheel_radius"]
    edges = np.r_[np.flatnonzero(data["starts"]), len(states)]
    blocks = {"accelerating": [], "braking": []}
    env.reset(seed=1)
    for left, right in zip(edges[:-1], edges[1:]):
        for first in range(left, right-11, 12):
            last = first+12
            if np.max(abs(states[first:last, 12])) > .7:
                continue
            delta = radius*(abs(targets[last-1, 15:].mean())-abs(states[first, 15:].mean()))
            if abs(delta) < .20:
                continue
            env.set_dynamics_state(states[first])
            references = np.clip(data["actions"][first:last], -limit, limit)
            predicted = np.array([env.advance_dynamics(action) for action in references])
            measured = targets[first:last]
            blocks["accelerating" if delta > 0 else "braking"].append((predicted[:, [7, 11]], measured[:, [7, 11]]))
    scores = {}
    for phase, pairs in blocks.items():
        if not pairs:
            scores[phase] = {"windows": 0}
            continue
        predicted, measured = np.transpose(np.array(pairs), (1, 0, 2, 3))
        forward, pitch = np.sqrt(np.mean((predicted-measured)**2, axis=(0, 1)))
        scores[phase] = dict(windows=len(pairs), forward_rmse_m_s=float(forward), pitch_rmse_rad_s=float(pitch),
                             measured_peak_pitch_rate_rad_s=float(np.max(abs(measured[..., 1]))))
    return scores


def score_tips(archive, held_out_names):
    """Check fade-out against measured tilt and roll/pitch rates, without fabricating contact forces."""
    events = json.loads(archive.with_suffix(".json").read_text())
    scored = []
    with np.load(archive, allow_pickle=False) as series:
        columns = list(series["fields"])
        for event, start, stop in zip(events, series["offsets"][:-1], series["offsets"][1:]):
            if event["kind"] != "tip" or event["bag"].rsplit("_", 1)[-1] not in held_out_names:
                continue
            data = series["samples"][start:stop]
            valid = data[:, columns.index("imu_valid")].astype(bool)
            t = data[:, 0]
            roll, pitch, up_z = (data[:, columns.index(key)] for key in ("gyro_x_rad_s", "gyro_y_rad_s", "up_z"))
            fade = planar_weight(up_z, np.hypot(roll, pitch))
            tip_time = np.float32(event["first_tip_s"])
            at_tip = valid & (t >= tip_time)
            before = valid & (t >= 0.) & (t <= tip_time)
            disabled = t[before & (fade == 0.)]
            scored.append(dict(bag=event["bag"], peak_tilt_deg=event["peak_tilt_deg"],
                               first_tip_s=event["first_tip_s"],
                               first_zero_weight_s=float(disabled[0]) if len(disabled) else None,
                               zero_weight_samples_at_60_deg=int(np.sum(at_tip & (up_z < .5) & (fade == 0.))),
                               valid_samples_at_60_deg=int(np.sum(at_tip & (up_z < .5)))))
    return scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("motor", type=Path)
    parser.add_argument("residual", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dataset = load_dataset(args.dataset)
    report = {}
    with TemporaryDirectory() as directory:
        cap = Path(directory)/"cap.yaml"
        speed = yaml.safe_load(args.motor.read_text())["max_wheel_rad_s"]
        cap.write_text(yaml.safe_dump({"max_wheel_rad_s": speed}))
        cases = {"previous_defaults": (None, None), "speed_cap_only": (cap, None),
                 "calibrated_motor": (args.motor, None), "calibrated_motor_with_residual": (args.motor, args.residual)}
        for name, (motor, model) in cases.items():
            with RemyRacingEnv(motor_file=motor, residual_model=model, dynamics_only=True) as env:
                actions = np.clip(dataset["actions"], -env._speed_limit, env._speed_limit)
                data = dict(dataset, actions=actions)
                report[name] = evaluate(data, env, planar=True)
                report[name]["start_brake"] = start_brake_scores(data, env)
    report["test_tips"] = score_tips(args.events, ("speed5", "speed6"))
    args.output.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
