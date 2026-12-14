"""Train the rover policy:  python rl/train_policy.py --steps 5000000"""
import argparse
from pathlib import Path

import torch
from stable_baselines3 import PPO
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from policy_env import RoverPolicyEnv


PRACTICE_PROB = 0.25  # fraction of training episodes that start just past gate 4


class GateLog(BaseCallback):
    """Adds the mean gates passed (0-5) of recent episodes to the training table."""
    def _on_rollout_end(self):
        # Only episodes from the real start; gate 5 practice would inflate the numbers.
        episodes = [e for e in self.model.ep_info_buffer or [] if not e["practice"]]
        if episodes:
            self.logger.record("rollout/gates_passed", float(np.mean([e["gates_passed"] for e in episodes])))
            self.logger.record("rollout/full_start_success", float(np.mean([e["is_success"] for e in episodes])))

    def _on_step(self):
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5_000_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--name", default="rover_v1")
    parser.add_argument("--resume", help="Path to a saved .zip to continue from")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random-tracks", action="store_true", help="New 5-gate layout every episode")
    args = parser.parse_args()
    out = Path(__file__).parent / "models" / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    env = make_vec_env(RoverPolicyEnv, n_envs=args.envs, seed=args.seed,
                       vec_env_cls=SubprocVecEnv, env_kwargs={"practice_prob": PRACTICE_PROB,
                                   "random_tracks": args.random_tracks},
                       monitor_kwargs={"info_keywords": ("is_success", "gates_passed", "practice")})
    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu")
    else:
        model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", verbose=1,
                    n_steps=1024, batch_size=512, n_epochs=8, gamma=0.995, gae_lambda=0.95,
                    learning_rate=3e-4, ent_coef=0.003,
                    policy_kwargs={"net_arch": [128, 128], "log_std_init": -0.7})
    model.verbose = 1
    save = CheckpointCallback(save_freq=max(500_000 // args.envs, 1), save_path=str(out),
                              name_prefix="ckpt")
    model.learn(args.steps, callback=CallbackList([save, GateLog()]), reset_num_timesteps=not args.resume)
    model.save(out / "final")
    env.close()


if __name__ == "__main__":
    main()
