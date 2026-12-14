"""Identify bounded residual forces from timestamp-aligned measured transitions.

NPZ contract (allow_pickle=False): states (N+1,17), or explicit states/next_states
(N,17) pairs for disjoint segments; actions (N,2) in rad/s,
dt scalar 0.02. Optional episode_starts (N,) and motor_integrals (N,2).
State: axle world xyz, quaternion xyzw, axle body linear/angular velocity,
left/right wheel position and velocity. Dataset preparation must supply calibrated,
aligned body states; this tool does not turn raw IMU values into ground truth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .gym_env import CONTROL_DT, RemyRacingEnv
from .residual import DEFAULT_LIMITS, PHYSICAL_KEYS, ResidualModel, scales

VELOCITY = [7, 8, 9, 10, 11, 12, 15, 16]
PLANAR_VELOCITY = [0, 1, 5, 6, 7]
PLANAR_OUTPUTS = [0, 1, 2, 3, 7]


def load_dataset(path):
    with np.load(path, allow_pickle=False) as data:
        states = np.array(data["states"], dtype=np.float64)
        actions = np.array(data["actions"], dtype=np.float64)
        next_states = np.array(data["next_states"], dtype=np.float64) if "next_states" in data else None
        dt = float(data["dt"])
        starts = np.array(data["episode_starts"], dtype=bool) if "episode_starts" in data else np.zeros(len(actions), dtype=bool)
        integrals = np.array(data["motor_integrals"], dtype=np.float64) if "motor_integrals" in data else None
    n = len(actions)
    if next_states is None and states.shape == (n+1, 17):
        states, next_states = states[:-1], states[1:]
    if (n < 2 or states.shape != (n, 17) or next_states is None or next_states.shape != (n, 17) or
            actions.shape != (n, 2) or starts.shape != (n,) or
            not np.isfinite(states).all() or not np.isfinite(next_states).all() or not np.isfinite(actions).all() or
            not np.isclose(dt, CONTROL_DT, rtol=0, atol=1e-9) or
            np.any(np.abs(np.linalg.norm(states[:, 3:7], axis=1)-1) > 1e-3) or
            np.any(np.abs(np.linalg.norm(next_states[:, 3:7], axis=1)-1) > 1e-3)):
        raise ValueError("Expected states (N+1,17), or states/next_states (N,17), actions (N,2), unit quaternions and dt=0.02")
    if integrals is not None and (integrals.shape != (n, 2) or not np.isfinite(integrals).all()):
        raise ValueError("motor_integrals must be finite (N,2)")
    starts[0] = True
    discontinuity = np.any(np.abs(states[1:]-next_states[:-1]) > 1e-6, axis=1)
    if np.any(discontinuity & ~starts[1:]):
        raise ValueError("Discontinuous recordings require an episode_starts flag at each new segment")
    return dict(states=states, next_states=next_states, actions=actions, starts=starts, integrals=integrals)


def velocity_scales(env):
    return np.array([env._max_linear]*3 + [env._max_yaw]*3 + [env._speed_limit]*2)


def identify_targets(dataset, env, limits, ridge=1e-5, *, planar=False):
    """Linearize one-step Bullet response around each measured state.

    Central finite differences include contacts, nominal PI, torque saturation,
    chassis/wheel coupling and the actual 20 ms hold. Solve regularized normalized
    least squares for force corrections; a measured transition cannot uniquely
    identify every physical parameter. Validation scores motion, not parameter truth.
    """
    import pybullet as bullet
    states, actions = dataset["states"], dataset["actions"]
    features, targets, unexplained = [], [], []
    previous_reference, previous_wheel, integral = np.zeros(2), states[0, 15:17], np.zeros(2)
    env.reset(seed=0)
    observed = PLANAR_VELOCITY if planar else list(range(8))
    outputs = PLANAR_OUTPUTS if planar else list(range(8))
    columns = np.asarray(VELOCITY)[observed]
    scale = velocity_scales(env)[observed]
    perturbations = np.eye(8)[outputs]*limits*.25
    for i, reference in enumerate(actions):
        if dataset["starts"][i]:
            previous_reference, previous_wheel, integral = np.zeros(2), states[i, 15:17], np.zeros(2)
        if dataset["integrals"] is not None:
            integral = dataset["integrals"][i]
        env.set_dynamics_state(states[i], integral=integral, previous_reference=previous_reference,
                               previous_wheel=previous_wheel)
        features.append(env.residual_features(reference))
        snapshot = bullet.saveState(physicsClientId=env._client)
        initial_integral = integral.copy()

        def probe(force):
            bullet.restoreState(snapshot, physicsClientId=env._client)
            env._integral = initial_integral.copy()
            return env.advance_dynamics(reference, force)[columns]

        try:
            nominal = probe(np.zeros(8))
            integral = env._integral.copy()
            response = np.column_stack([
                (probe(delta)-probe(-delta))/(.5*scale) for delta in perturbations])
            error = (dataset["next_states"][i, columns]-nominal)/scale
            normalized = np.linalg.solve(response.T @ response + ridge*np.eye(len(outputs)), response.T @ error)
            normalized = np.clip(normalized, -.98, .98)
            target = np.zeros(8)
            target[outputs] = normalized*limits[outputs]
            targets.append(target)
            unexplained.append(np.linalg.norm(error-response @ normalized))
        finally:
            bullet.removeState(snapshot, physicsClientId=env._client)
        previous_reference, previous_wheel = reference.copy(), states[i, 15:17].copy()
    return np.asarray(features), np.asarray(targets), float(np.mean(unexplained))


def evaluate(dataset, env, *, planar=False):
    """Score held-out one-step predictions and independent multi-step rollouts."""
    states, actions = dataset["states"], dataset["actions"]
    scale = velocity_scales(env)
    single, rollout, position_error = [], [], []
    env.reset(seed=1)
    integral, previous_reference, previous_wheel = np.zeros(2), np.zeros(2), states[0, 15:17]
    for i, reference in enumerate(actions):
        if dataset["starts"][i]:
            integral, previous_reference, previous_wheel = np.zeros(2), np.zeros(2), states[i, 15:17]
        if dataset["integrals"] is not None:
            integral = dataset["integrals"][i]
        env.set_dynamics_state(states[i], integral=integral, previous_reference=previous_reference,
                               previous_wheel=previous_wheel)
        predicted = env.advance_dynamics(reference)
        single.append((predicted[VELOCITY]-dataset["next_states"][i, VELOCITY])/scale)
        integral = env._integral.copy()
        previous_reference, previous_wheel = reference.copy(), states[i, 15:17]
    env.reset(seed=1)
    for i, reference in enumerate(actions):
        if dataset["starts"][i]:
            integral = dataset["integrals"][i] if dataset["integrals"] is not None else None
            env.set_dynamics_state(states[i], integral=integral)
        predicted = env.advance_dynamics(reference)
        rollout.append((predicted[VELOCITY]-dataset["next_states"][i, VELOCITY])/scale)
        position_error.append(np.linalg.norm(predicted[:2]-dataset["next_states"][i, :2]))
    observed = PLANAR_VELOCITY if planar else list(range(8))
    single, rollout = np.asarray(single), np.asarray(rollout)
    rollout_si = rollout*scale
    return dict(one_step_normalized_rmse=float(np.sqrt(np.mean(single[:, observed]**2))),
                rollout_normalized_rmse=float(np.sqrt(np.mean(rollout[:, observed]**2))),
                rollout_position_rmse_m=float(np.sqrt(np.mean(np.square(position_error)))),
                rollout_forward_rmse_m_s=float(np.sqrt(np.mean(rollout_si[:, 0]**2))),
                rollout_yaw_rmse_rad_s=float(np.sqrt(np.mean(rollout_si[:, 5]**2))),
                rollout_wheel_rmse_rad_s=float(np.sqrt(np.mean(rollout_si[:, 6:]**2))))


def train(train_file, validation_file, output, *, vehicle_file=None, epochs=1000,
          limits=DEFAULT_LIMITS, hidden=32, seed=42, calibration_file=None, motor_file=None, planar=False):
    if Path(train_file).resolve() == Path(validation_file).resolve():
        raise ValueError("Use a separate held-out recording for validation")
    dataset, validation = load_dataset(train_file), load_dataset(validation_file)
    limits = np.asarray(limits, dtype=np.float64)
    with RemyRacingEnv(vehicle_file=vehicle_file, calibration_file=calibration_file,
                       motor_file=motor_file, dynamics_only=True) as env:
        model = ResidualModel(scales(env.vehicle, env._speed_limit), limits, hidden, seed)
        baseline = evaluate(validation, env, planar=planar)
        features, forces, unexplained = identify_targets(dataset, env, limits, planar=planar)
        loss = model.fit(features, forces, epochs=epochs, seed=seed)
        model.metadata = dict(vehicle={k: env.vehicle[k] for k in PHYSICAL_KEYS},
                              motor=dict(kp=env._kp.tolist(), ki=env._ki.tolist(),
                                         torque_limit=env._torque_limit.tolist(), speed_limit=env._speed_limit),
                              train_file=Path(train_file).name, validation_file=Path(validation_file).name,
                              planar=planar,
                              training_samples=len(features), seed=seed,
                              identification_unexplained_error=unexplained, training_loss=loss)
        env.residual = model
        corrected = evaluate(validation, env, planar=planar)
        report = dict(baseline=baseline, residual=corrected,
                      improves_one_step=corrected["one_step_normalized_rmse"] < baseline["one_step_normalized_rmse"],
                      improves_rollout=corrected["rollout_normalized_rmse"] < baseline["rollout_normalized_rmse"],
                      improves_position=corrected["rollout_position_rmse_m"] < baseline["rollout_position_rmse_m"])
        model.metadata["validation"] = report
        model.save(output)
        Path(str(output)+".metrics.json").write_text(json.dumps(report, indent=2)+"\n")
        return report


def example_dataset(path, *, vehicle_file=None, steps=250, seed=42, calibration_file=None, motor_file=None):
    """Synthetic integration example with hidden wheel/drag corrections, NOT rover calibration."""
    if steps < 2:
        raise ValueError("steps must be >= 2")
    rng = np.random.default_rng(seed)
    with RemyRacingEnv(vehicle_file=vehicle_file, calibration_file=calibration_file,
                       motor_file=motor_file, dynamics_only=True) as env:
        env.reset(seed=seed)
        states, actions, integrals = [env.dynamics_state()], [], []
        reference = np.zeros(2)
        for i in range(steps):
            if i % 25 == 0:
                speed = min(7, env._speed_limit)
                reference = rng.uniform(-speed, speed, 2)
            state = states[-1]
            correction = np.array([-.001*state[15], -.0015*state[16],
                                    -1.2*state[7], -.8*state[8], 0., 0., 0., -.035*state[12]])
            actions.append(reference.copy())
            integrals.append(env._integral.copy())
            states.append(env.advance_dynamics(reference, correction))
        np.savez_compressed(path, states=np.asarray(states), actions=np.asarray(actions),
                            motor_integrals=np.asarray(integrals), dt=CONTROL_DT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--train", required=True)
    fit.add_argument("--validation", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--epochs", type=int, default=1000)
    fit.add_argument("--hidden", type=int, default=32)
    fit.add_argument("--planar", action="store_true", help="Fit horizontal, yaw and wheel motion only.")
    fit.add_argument("--limits", type=float, nargs=8, default=DEFAULT_LIMITS.tolist(),
                     metavar=("TL", "TR", "FX", "FY", "FZ", "MX", "MY", "MZ"))
    score = sub.add_parser("evaluate")
    score.add_argument("--data", required=True)
    score.add_argument("--model", required=True)
    example = sub.add_parser("example-data")
    example.add_argument("--output", required=True)
    example.add_argument("--steps", type=int, default=250)
    for p in (fit, score, example):
        p.add_argument("--vehicle-file")
        p.add_argument("--calibration-file")
        p.add_argument("--motor-file")
        p.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "train":
        report = train(args.train, args.validation, args.output, vehicle_file=args.vehicle_file,
                       epochs=args.epochs, limits=args.limits, hidden=args.hidden, seed=args.seed,
                       calibration_file=args.calibration_file, motor_file=args.motor_file, planar=args.planar)
        print(json.dumps(report, indent=2))
    elif args.command == "evaluate":
        data = load_dataset(args.data)
        model = ResidualModel.load(args.model)
        planar = model.metadata.get("planar", False)
        with RemyRacingEnv(vehicle_file=args.vehicle_file, calibration_file=args.calibration_file,
                           motor_file=args.motor_file, dynamics_only=True) as env:
            model.check_vehicle(env.vehicle)
            model.check_motor(env._kp, env._ki, env._torque_limit, env._speed_limit)
            baseline = evaluate(data, env, planar=planar)
            env.residual = model
            print(json.dumps(dict(baseline=baseline, residual=evaluate(data, env, planar=planar)), indent=2))
    else:
        example_dataset(args.output, vehicle_file=args.vehicle_file, steps=args.steps, seed=args.seed,
                        calibration_file=args.calibration_file, motor_file=args.motor_file)
        print(f"Wrote synthetic example {args.output}; this is not real-rover calibration.")


if __name__ == "__main__":
    main()
