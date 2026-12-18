"""Meta-World MT1 reach-v3, actual MuJoCo transitions and success flags."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

import metaworld
import mujoco
import numpy as np
from metaworld.policies.sawyer_reach_v3_policy import SawyerReachV3Policy

SIZE = 192
CAMERAS = ("topview", "corner2")
POLICIES = ("idle", "center", "state", "rgb", "rgb_proprio")


def calibration(env):
    # Only static camera extrinsics and FOV. No dynamic object poses.
    for name in CAMERAS:
        camera = env.model.camera(name)
        if camera.bodyid[0] != 0:
            raise ValueError("Requires a fixed world camera")
        pose = env.data.camera(name)
        focal = SIZE / (2*np.tan(np.deg2rad(camera.fovy[0])/2))
        yield pose.xpos.copy(), pose.xmat.reshape(3, 3).copy(), focal


def triangulate(images, cameras):
    # Least-squares intersection of sight lines to the red goal marker.
    lhs = np.zeros((3, 3))
    rhs = np.zeros(3)
    for image, (origin, rotation, focal) in zip(images, cameras):
        r, g, b = image.transpose(2, 0, 1)
        y, x = np.nonzero((r > 195) & (g < 55) & (b < 55))
        if not x.size:
            return None
        c = (image.shape[1]-1)/2
        ray = rotation @ np.array([np.median(x)-c, c-np.median(y), -focal])
        normal = np.eye(3) - np.outer(ray, ray)/(ray @ ray)
        lhs += normal
        rhs += normal @ origin
    if np.linalg.cond(lhs) > 100:
        return None
    goal = np.linalg.solve(lhs, rhs)
    if np.any(goal < [-.14, .76, .01]) or np.any(goal > [.14, .94, .34]):
        return None
    return goal


class Controller:
    """Known reset and action scale, static goal. No reward or success input."""
    def __init__(self):
        self.hand = np.array([0., .6, .155])
        self.target = np.array([0., .85, .175])
        self.updates = 0

    def act(self, images, cameras, proprio=None, *, limit=1.):
        if images:
            estimate = triangulate(images, cameras)
            if estimate is not None:
                if not self.updates or np.linalg.norm(self.target-estimate) < .04:
                    self.target = estimate
                    self.updates += 1
        hand = self.hand if proprio is None else proprio - [0., 0., .045]
        direction = np.clip(20*(self.target-hand), -limit, limit)
        self.hand += direction*.01
        return np.r_[direction, 0.].astype(np.float32)


def evaluate(args):
    benchmark = metaworld.MT1("reach-v3", seed=args.seed)
    env = benchmark.train_classes["reach-v3"]()
    expert = SawyerReachV3Policy()
    renderer = None
    results = {}
    try:
        for policy in args.policies:
            trials = []
            if policy.startswith("rgb") and renderer is None:
                renderer = mujoco.Renderer(env.model, SIZE, SIZE)
            for index, task in enumerate(benchmark.train_tasks[:args.episodes]):
                env.set_task(task)
                obs, _ = env.reset(seed=args.seed + index)
                cameras = tuple(calibration(env))
                agent = Controller()
                renders = 0
                for t in range(args.steps):
                    if policy == "idle":
                        action = np.zeros(4)
                    elif policy == "state":
                        action = np.clip(expert.get_action(obs), -1, 1)
                    else:
                        images = []
                        if policy.startswith("rgb") and t % args.stride == 0:
                            for name in CAMERAS:
                                renderer.update_scene(env.data, camera=name)
                                images.append(renderer.render().copy())
                                renders += 1
                        proprio = obs[:3].copy() if policy == "rgb_proprio" else None
                        action = agent.act(images, cameras, proprio)
                    obs, _, term, trunc, info = env.step(action)
                    success = bool(info["success"])
                    if success or term or trunc:
                        break
                trials.append(dict(goal_index=index, success=success, steps=t+1,
                                   renders=renders, updates=agent.updates))
            n = sum(r["success"] for r in trials)
            results[policy] = dict(successes=n, rate=n/len(trials), trials=trials)
            print(policy, n, "/", len(trials), flush=True)
    finally:
        if renderer is not None:
            renderer.close()
        env.close()
    return dict(task="MT1/reach-v3", seed=args.seed, horizon=args.steps,
                episodes=args.episodes, stride=args.stride, resolution=SIZE,
                cameras=CAMERAS, versions={p: version(p) for p in
                ("metaworld", "mujoco", "gymnasium", "numpy")}, policies=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not (1 <= args.episodes <= 50 and 1 <= args.steps <= 500 and args.stride > 0):
        parser.error("Require 1–50 episodes, 1–500 steps, and positive stride")
    args.output.write_text(json.dumps(evaluate(args), indent=2)+"\n")
