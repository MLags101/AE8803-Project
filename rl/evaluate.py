"""Paired deterministic rollouts on the surveyed five-gate courses."""
import argparse
from pathlib import Path

from deploy.policy_io import NumpyPolicy
from policy_env import RoverPolicyEnv
from remy_sim.core import validate_track

COURSES = [
    [(0.711,0,0), (2.159,0.152,0.785), (2.667,0.838,1.571),
     (1.727,1.473,3.665), (1.092,-0.330,-1.571)],
    [(1.727,1.473,0.524), (2.667,0.838,-1.571), (2.159,0.152,-2.356),
     (1.092,-0.330,-1.571), (0.711,0,0)],
    [(0.953,0.305,0), (1.778,1.829,1.571), (-0.406,1.930,3.142),
     (-2.718,1.295,-2.618), (-2.413,-1.016,0)],
]


def evaluate(actor, course):
    with RoverPolicyEnv(randomize=False) as env:
        # Translate start and gates together to keep course 3 clear of the west wall.
        env.base.spawn[0] = 1.0
        env._fixed_gates = [dict(x=x+1, y=y, yaw=yaw) for x, y, yaw in course]
        env.base._track.update(opening=0.45, gates=env._fixed_gates)
        validate_track(env.base._track, env.base.vehicle["wheel_separation"])
        obs, _ = env.reset(seed=0)
        while True:
            obs, _, done, timeout, info = env.step(actor(obs))
            if done or timeout:
                return info["gates_passed"], info["outcome"], info["elapsed_s"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    saved = Path(__file__).parent / "deploy"
    parser.add_argument("actors", type=Path, nargs="*",
                        default=[saved / "policy.npz", saved / "policy_random.npz"])
    args = parser.parse_args()
    print("policy,course,gates,outcome,elapsed_s")
    for path in args.actors:
        actor = NumpyPolicy(path)
        for i, course in enumerate(COURSES, 1):
            gates, outcome, seconds = evaluate(actor, course)
            print(f"{path.stem},{i},{gates},{outcome},{seconds:.2f}", flush=True)
