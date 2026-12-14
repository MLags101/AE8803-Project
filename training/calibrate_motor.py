"""Fit a shared simulator PI motor profile on the prepared Remy training runs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from remy_sim.dynamics_training import evaluate, load_dataset
from remy_sim.gym_env import RemyRacingEnv


def motor_profile(limit, kp, ki, torque):
    return dict(max_wheel_rad_s=limit, kp=[kp]*2, ki=[ki]*2, max_torque=[torque]*2)


def fit_motor(dataset, limit):
    candidates = {}
    with TemporaryDirectory() as directory:
        trial = Path(directory)/"motor.yaml"

        def score(parameters):
            if parameters not in candidates:
                trial.write_text(yaml.safe_dump(motor_profile(limit, *parameters)))
                with RemyRacingEnv(motor_file=trial, dynamics_only=True) as env:
                    metrics = evaluate(dataset, env, planar=True)
                candidates[parameters] = metrics
            metrics = candidates[parameters]
            return metrics["rollout_normalized_rmse"] + .4*metrics["one_step_normalized_rmse"]

        baseline = (.035, .08, .18)
        best = baseline
        grid = ((.018, .035, .055, .085, .13, .20), (0., .025, .08, .16, .28),
                (.075, .12, .18, .24, .32))
        for _ in range(2):
            for index in (0, 2, 1):
                choices = [best[:index]+(value,)+best[index+1:] for value in grid[index]]
                best = min(choices, key=score)
                print(f"PI candidate {best}: {score(best):.5f}", flush=True)
    return motor_profile(limit, *best), dict(candidates=len(candidates),
                                            speed_cap_only=candidates[baseline], calibrated=candidates[best])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = load_dataset(args.prepared/"train.npz")
    measurements = json.loads((args.prepared/"observations.json").read_text())
    limit = measurements["wheel_response"]["limit_rad_s"]
    profile, report = fit_motor(data, limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(profile, sort_keys=False))
    args.output.with_suffix(".fit.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
