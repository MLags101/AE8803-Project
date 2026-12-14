"""Export the PPO actor to NumPy:  python rl/export_policy.py MODEL.zip rl/deploy/policy.npz"""
import argparse

import numpy as np
import torch
from stable_baselines3 import PPO

from deploy.policy_io import (GATE_SCALE, OBS_SIZE, SPEED_SCALE, WHEEL_CAP, YAW_RATE_SCALE,
                              NumpyPolicy)


def export(zip_path, out):
    """Writes the npz and returns the max action difference against SB3."""
    model = PPO.load(zip_path, device="cpu")
    assert model.observation_space.shape == (OBS_SIZE,) and not model.policy.squash_output
    net = model.policy.mlp_extractor.policy_net  # Sequential(Linear, Tanh, Linear, Tanh)
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    assert len(lin) == 2 and all(isinstance(m, (torch.nn.Linear, torch.nn.Tanh)) for m in net)
    head = model.policy.action_net  # Linear(128, 2)

    def arr(t):
        return t.detach().cpu().numpy().astype(np.float64)

    np.savez(out, W0=arr(lin[0].weight), b0=arr(lin[0].bias), W1=arr(lin[1].weight),
             b1=arr(lin[1].bias), W2=arr(head.weight), b2=arr(head.bias), wheel_cap=WHEEL_CAP,
             speed_scale=SPEED_SCALE, yaw_rate_scale=YAW_RATE_SCALE, gate_scale=GATE_SCALE,
             obs_size=OBS_SIZE, source=str(zip_path))
    obs = np.random.default_rng(0).uniform(-1, 1, (2000, OBS_SIZE)).astype(np.float32)
    expected = model.predict(obs, deterministic=True)[0]
    diff = float(np.max(np.abs(expected - NumpyPolicy(out)(obs))))
    print(f"export check: max |SB3 - NumPy| = {diff:.2e} (limit 1e-5)")
    if not diff < 1e-5:
        raise RuntimeError(f"Exported policy does not match the model: {diff}")
    return diff


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("out")
    args = parser.parse_args()
    export(args.model, args.out)
