"""Run a simple gate probe for inspecting nominal or learned rover dynamics."""
import argparse
import json
import time
import numpy as np
import pybullet as bullet

from .gym_env import CONTROL_DT, RemyRacingEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", choices=("human", "headless"), default="headless")
    parser.add_argument("--vehicle-file")
    parser.add_argument("--calibration-file")
    parser.add_argument("--motor-file")
    parser.add_argument("--residual-model")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--left", type=float, default=0.5, help="Normalized left reference [-1,1]")
    parser.add_argument("--right", type=float, default=0.5, help="Normalized right reference [-1,1]")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keyboard", action="store_true", help="WASD/arrows drive, Space brakes, R resets, Esc quits")
    parser.add_argument("--gates", type=int, choices=range(1,6), help="Default: 1 for probe, 5 for keyboard")
    args = parser.parse_args()
    if args.keyboard and args.render != "human":
        parser.error("--keyboard requires --render human")
    with RemyRacingEnv(render_mode="human" if args.render == "human" else None,
                       vehicle_file=args.vehicle_file, calibration_file=args.calibration_file, residual_model=args.residual_model,
                       motor_file=args.motor_file,
                       gate_count=args.gates or (5 if args.keyboard else 1), episode_steps=args.steps) as env:
        _, info = env.reset(seed=args.seed)
        done, steps = False, 0
        if args.keyboard:
            bullet.configureDebugVisualizer(bullet.COV_ENABLE_KEYBOARD_SHORTCUTS, 0, physicsClientId=env._client)
            print("Focus the simulation window: WASD/arrows drive, Space brakes, R resets, Esc quits.")
        while args.keyboard or steps < args.steps:
            action = [args.left, args.right]
            if args.keyboard:
                if not bullet.isConnected(physicsClientId=env._client):
                    break
                keys = bullet.getKeyboardEvents(physicsClientId=env._client)
                down = lambda key: bool(keys.get(key, 0) & bullet.KEY_IS_DOWN)
                if down(27):
                    break
                if keys.get(ord("r"), 0) & bullet.KEY_WAS_TRIGGERED:
                    _, info = env.reset(seed=args.seed)
                    done, steps = False, 0
                forward = .7*(int(down(ord("w")) or down(bullet.B3G_UP_ARROW))-
                              int(down(ord("s")) or down(bullet.B3G_DOWN_ARROW)))
                turn = .45*(int(down(ord("a")) or down(bullet.B3G_LEFT_ARROW))-
                             int(down(ord("d")) or down(bullet.B3G_RIGHT_ARROW)))
                action = np.array([forward-turn, forward+turn])
                action /= max(1., np.max(np.abs(action)))
                if down(ord(" ")):
                    action[:] = 0
            if not done:
                _, _, terminated, truncated, info = env.step(action)
                steps += 1
                done = terminated or truncated
                if done and args.keyboard:
                    print(f"{info['outcome']}: {info['gates_passed']} gates. Press R to reset.")
            if args.render == "human":
                time.sleep(CONTROL_DT)
            if done and not args.keyboard:
                break
        print(json.dumps(info, default=lambda x: x.tolist(), indent=2))


if __name__ == "__main__":
    main()
