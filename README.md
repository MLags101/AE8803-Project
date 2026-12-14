# shaZAM | Remy rover racing

Compare two saved PPO actors on the three five-gate courses in the report, then check the simulator against held-out motion recordings. The headless experiment needs no rover, ROS, GPU, raw bags or retraining.

## Run from the repository root

Use 64-bit Python 3.10–3.12. The reference run used Python 3.12, NumPy 1.26.4, Gymnasium 1.4.0, PyBullet 3.2.7, PyYAML 6.0.3 and xacro 2.1.1. Use a clean environment with REMY_VEHICLE_FILE unset.

```sh
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# In Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead
python -m pip install --upgrade pip
python -m pip install .
python rl/evaluate.py
python rl/physical_times.py
```

If pip builds PyBullet from source, install a C++ compiler first. On Windows use Visual Studio Build Tools with Desktop development with C++ and the Windows SDK. On Ubuntu use build-essential and the development headers for your Python version.

## Read the results

The first command runs six deterministic simulations. The saved actors in `rl/deploy` contain only NumPy weights and scaling metadata. The single-layout actor comes from step 4,500,000 of rover_v4. The randomized actor is the final rover_v5_random export.

| Course | Single layout | Randomized layouts |
|---|---|---|
| 1 | 1 gate, timeout | 5 gates, finish in 8.51 s |
| 2 | 0 gates, collision | 3 gates, collision |
| 3 | 0 gates, timeout | 0 gates, collision |

Read elapsed_s as time to the reported event. Only a finish is a completion time. Both actors use seed 0, the same calibrated model, the surveyed gate coordinates and 0.45 m openings. The start and all gates move together by +1 m along x to clear the west wall on Course 3. Runs use simulator state, no training noise, no practice starts, and a 40 s limit. Physics builds can change contact timing and outcomes. These are three paired cases with one checkpoint per condition.

The second command recomputes means from the physical times transcribed in the report. The human was faster on all three courses. The randomized policy finished each physical layout, while the simulation reproduced only one finish. Simulated runs cannot regenerate physical measurements. Missing times are excluded and their causes are unknown.

| Course | Rover mean (n) | Human mean (n) |
|---|---|---|
| 1 | 26.67 s (3) | 16.00 s (1) |
| 2 | 30.00 s (1) | 14.00 s (1) |
| 3 | 41.57 s (3) | 30.80 s (3) |

## Check the dynamics model

```sh
python -m unittest discover -s training -v
python training/validate_calibration.py training/calibration/2026-11-21/test.npz ros2_ws/src/remy_sim/config/calibration/2026-11-21/motor.yaml ros2_ws/src/remy_sim/config/calibration/2026-11-21/planar_residual.json training/calibration/2026-11-21/events.npz metrics.json
```

Compare `rollout_position_rmse_m` in metrics.json against `training/calibration/2026-11-21/replay_metrics.json`. Expected values are about 0.0885 m for nominal dynamics, 0.0525 m with the speed cap, 0.0472 m with the calibrated motor, and 0.0381 m with the added residual. These are errors against scan-derived positions over 66 windows of up to one second. The earlier test_metrics.json preserves the original calibration run, which differs slightly from the regenerated data.

The prepared train, validation and test archives contain 1,209, 455 and 3,009 transitions from separate drives. The split is recorded in observations.json. Only reprocessing the original MCAP files needs the private bags and `python -m pip install ".[identification]"`. To refit using the included transitions, run the following commands. They write new files under build and leave the published model unchanged.

```sh
python training/calibrate_motor.py training/calibration/2026-11-21 build/motor.yaml
remy-dynamics train --planar --train training/calibration/2026-11-21/train.npz --validation training/calibration/2026-11-21/validation.npz --motor-file build/motor.yaml --output build/residual.json
```

## Train new actors (optional)

```sh
python -m pip install ".[ppo]"
python rl/train_policy.py --steps 1024 --envs 1 --name smoke
python rl/train_policy.py --steps 5000000 --envs 8 --seed 0 --name fixed
python rl/train_policy.py --steps 5000000 --envs 8 --seed 0 --name random --random-tracks
python rl/export_policy.py rl/models/random/final.zip rl/models/random/actor.npz
```

The smoke run checks one PPO rollout. The longer commands use the current training defaults. Both vary sensing, motor gain and delay. The first full run perturbs a single layout and the second generates new layouts. Training uses 0.55 m openings. Fresh runs can differ from the saved checkpoints. To evaluate your export, pass its path to `python rl/evaluate.py rl/models/random/actor.npz`. Without arguments the evaluator runs the two supplied actors.

## Optional ROS 2 EKF

The simulation uses PyBullet directly. The separate EKF uses robot_localization with the current 50 Hz planar configuration, the encoder message definition and a wheel/gyro input adapter. In a ROS 2 Jazzy environment with colcon and rosdep configured, start a fresh terminal outside the Python virtual environment.

```sh
source /opt/ros/jazzy/setup.bash
cd ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-up-to remy_localization
source install/setup.bash
ros2 launch remy_localization estimation.launch.py
```

For live estimates supply synchronized /remy/encoders, /remy/asm330/imu_raw and the transform from the IMU frame to base_footprint. The adapter publishes /wheel_twist and /remy/gyro_twist. The filter outputs /odom. Sensor drivers, mapping, motor commands, firmware and operator software are outside this release.
