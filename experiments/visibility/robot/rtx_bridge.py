"""Meta-World reach-v3 to TPU-RTX 0.3.0. Only --tpu imports JAX.

Host MuJoCo physics, one device transfer per batch, two fixed views.
The geometry check uses segmentation only for scoring, never for control.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import metaworld
import mujoco
import numpy as np

from reach import CAMERAS, SIZE, calibration, triangulate


class Poses(NamedTuple):
    cam_xpos: np.ndarray
    cam_xmat: np.ndarray
    geom_xpos: np.ndarray
    geom_xmat: np.ndarray
    xpos: np.ndarray
    xmat: np.ndarray


class VisualModel:
    """Read-only model facade with private copies of marker attributes."""
    def __init__(self, model):
        self._model = model
        self.cam_projection = (model.cam_projection if hasattr(model, "cam_projection")
                               else model.cam_orthographic)
        sphere = int(mujoco.mjtGeom.mjGEOM_SPHERE)
        site = model.site("goal")
        available = np.flatnonzero((model.geom_type == sphere) &
                                   (model.geom_rgba[:, 3] == 0) &
                                   (model.geom_matid == -1) &
                                   (model.geom_group == 0))
        if len(available) != 1 or int(site.type[0]) != sphere:
            raise ValueError("Unexpected reach-v3 visual layout")
        self.marker = int(available[0])
        self.geom_size = model.geom_size.copy()
        self.geom_rgba = model.geom_rgba.copy()
        self.geom_size[self.marker] = site.size
        self.geom_rgba[self.marker] = site.rgba
        self.camera_ids = tuple(model.camera(name).id for name in CAMERAS)

    def __getattr__(self, attr):
        return getattr(self._model, attr)

    def snapshot(self, data):
        fields = []
        for key in Poses._fields:
            value = np.array(getattr(data, key), dtype=np.float32, copy=True)
            fields.append(value.reshape(-1, 3, 3) if key.endswith("xmat") else value)
        state = Poses(*fields)
        state.geom_xpos[self.marker] = data.site("goal").xpos
        state.geom_xmat[self.marker] = data.site("goal").xmat.reshape(3, 3)
        return state


def project(target, cameras):
    points = []
    for origin, rotation, focal in cameras:
        x, y, z = (target-origin) @ rotation
        if z >= 0:
            raise ValueError("Goal behind camera")
        points.append((SIZE-1)/2 + np.array([x, -y])*focal/(-z))
    return np.stack(points)


def render(model, poses, cameras, expected, report):
    if sys.platform != "linux":
        raise RuntimeError("Use --tpu only inside a Linux TPU job")
    import jax
    if jax.default_backend() != "tpu":
        raise RuntimeError("No TPU backend")
    import tpu_rtx
    scene = tpu_rtx.compile(model, cam_id=model.camera_ids, res=(SIZE, SIZE),
                            outputs=("rgb", "seg_id"), shader="exact_gbuffer",
                            sharding=None, use_shadows=False, include_meshes=True,
                            mesh_backend="bvh", dtype="float32")
    if scene.mesh_bvh is None or any(model.marker not in spec.enabled_geom_ids
                                     for spec in scene.specs):
        raise RuntimeError("Mesh bank or marker missing")
    output = tpu_rtx.render(jax.device_put(poses), scene)
    rgb = np.asarray(output["rgb"])
    ids = np.asarray(output["seg_id"])
    if (ids.shape != (len(expected), 2, SIZE, SIZE)
            or rgb.shape != ids.shape + (3,) or not np.isfinite(rgb).all()):
        raise RuntimeError("Invalid renderer output")
    errors, recovered = [], []
    for frame, seg, centers, goal in zip(rgb, ids, expected, poses.geom_xpos[:, model.marker]):
        for labels, center in zip(seg, centers):
            y, x = np.where(labels == model.marker)
            if x.size:
                errors.append(float(np.linalg.norm([x.mean(), y.mean()] - center)))
        # Exact albedo makes the puck brighter red (255) than the goal (204).
        # Filter by observed color only, without consulting segmentation.
        pixels = np.rint(np.clip(frame, 0, 1)*255).astype(np.uint8)
        pixels[pixels[..., 0] > 214] = 0
        estimate = triangulate(pixels, cameras)
        recovered.append(None if estimate is None else float(np.linalg.norm(estimate-goal)))
    report.update(backend=jax.default_backend(), renderer=tpu_rtx.__version__,
                  mesh_instances=len(scene.mesh_bvh.mesh_gids),
                  visible_views=len(errors), center_errors_px=errors,
                  rgb_localization_errors_m=recovered,
                  passed=bool(len(errors) == len(expected)*len(CAMERAS) and max(errors) < 4
                              and all(x is not None and x < .05 for x in recovered)))


def check(use_tpu):
    bench = metaworld.MT1("reach-v3", seed=17)
    env = bench.train_classes["reach-v3"]()
    try:
        visual = VisualModel(env.model)
        frames, expected = [], []
        for i, task in enumerate(bench.train_tasks[:8]):
            env.set_task(task)
            env.reset(seed=17+i)
            # Capture actual poses after transitions, not static MJCF defaults.
            for _ in range(i+1):
                env.step(np.array([.2, .8, -.1, 0.]))
            cameras = tuple(calibration(env))
            frames.append(visual.snapshot(env.data))
            expected.append(project(env.data.site("goal").xpos, cameras))
        poses = Poses(*(np.stack(values) for values in zip(*frames)))
        centers = np.stack(expected)
        if (env.model.geom_rgba[visual.marker, 3] != 0 or
                np.any(centers < 0) or np.any(centers >= SIZE) or
                not all(np.isfinite(x).all() for x in poses) or
                np.ptp(poses.geom_xpos[:, visual.marker, :], axis=0).max() < .01):
            raise RuntimeError("Bad host scene")
        report = dict(backend="host-preflight", mujoco=mujoco.__version__,
                      poses=len(frames), cameras=CAMERAS, marker=visual.marker,
                      geoms=visual.ngeom, meshes=visual.nmesh,
                      projected_goal_centers_px=centers.tolist(), passed=None)
        if use_tpu:
            render(visual, poses, cameras, centers, report)
        return report
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tpu", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = check(args.tpu)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result), flush=True)
    if result["passed"] is False:
        sys.exit(1)
