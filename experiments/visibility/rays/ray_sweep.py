"""Bounded TPU-RTX staircase. Run inside a scheduled single-host TPU job.

PYTHONPATH=. python3 -B ray_sweep.py --preset smoke --budget-s 300 --stage-s 140

Requires the unmodified renderer package tpu_mjx_render, NumPy and TPU JAX
with Mosaic Pallas. The supervisor uses only stdlib. It runs one fresh child
at a time, captures diagnostics and enforces deadlines even during compilation.
--plan describes the requested work without importing the renderer or JAX.
"""

import argparse
import dataclasses
import hashlib
import inspect
import json
import math
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time
import traceback

PIN = "44dcdf106cdcf9af31b07cf1666837f2a5e1a6d73795a1cd01e1a957db01c43d"
CLOCK = time.monotonic


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    width: int
    height: int
    grid: int
    layers: int
    spp: int = 0
    bounces: int = 0

    def spec(self):
        return dict(dataclasses.asdict(self), triangles=2*self.grid**2*self.layers,
                    pixels=self.width*self.height, mode="path" if self.spp else "bvh")


STAGES = [
    Case("tiny-bvh", 128, 96, 17, 3),
    Case("tiny-pt", 128, 96, 17, 3, 1, 2),
    Case("mid-bvh", 512, 320, 64, 8),
    Case("mid-pt", 512, 320, 64, 8, 4, 3),
    Case("hd-bvh", 1920, 1080, 256, 8),
    Case("hd-pt", 1920, 1080, 256, 8, 4, 4),
    Case("4k-bvh", 3840, 2160, 512, 8),
    Case("4k-pt", 3840, 2160, 512, 8, 4, 6),
    Case("8k-bvh", 7680, 4320, 1024, 8),
    Case("8k-pt", 7680, 4320, 1024, 8, 8, 8),
    Case("gas-cap", 512, 320, 1024, 16),
]
PRESETS = {"smoke": 2, "medium": 4, "hd": 6, "4k": 8, "limit": len(STAGES)}
VIEWS = {"front": (0., 0.), "oblique": (0.57, -0.31), "grazing": (20., 0.017)}
SKY = (0.28, 0.41, 0.53)


def planes(c):
    # Nested opaque XY squares. All normals +Z. Every sheet has a distinct color.
    for k in range(c.layers):
        z = k / (c.layers - 1)
        yield z, 1.43 - 0.82*z, (0.22 + 0.52*z, 0.75 - 0.46*z, 0.16 + 0.18*z)


def geometry(c):
    n = c.grid
    ix = np.arange((n+1)**2, dtype=np.int32).reshape(n+1, n+1)[:-1, :-1].ravel()
    offsets = np.asarray([[0, 1, n+2], [0, n+2, n+1]], np.int32)
    faces = np.empty((c.layers, 2*n*n, 3), np.int32)
    verts = np.empty((c.layers, (n+1)**2, 3), np.float32)
    colors = np.empty_like(faces, dtype=np.float32)
    for k, (z, half, rgb) in enumerate(planes(c)):
        axis = np.linspace(-half, half, n+1, dtype=np.float32)
        verts[k, :, 0] = np.tile(axis, n+1)
        verts[k, :, 1] = np.repeat(axis, n+1)
        verts[k, :, 2] = z
        faces[k] = (ix[:, None, None] + offsets).reshape(-1, 3) + k*(n+1)**2
        colors[k] = rgb
    return verts.reshape(-1, 3), faces.reshape(-1, 3), colors.reshape(-1, 3)


def check_bvh(c, slope, result):
    # Independent FP64 ray-plane solution, without traversing any triangles.
    # Cover every pixel through HD. At higher resolutions use deterministic samples.
    n = c.width*c.height
    idx = np.arange(n) if n <= 2100000 else np.random.default_rng(1218).choice(
        n, size=1048576, replace=False)
    got = result.reshape(n, 9)[idx]
    sx, sy = slope
    x = ((idx % c.width + .5)/c.width - .5)*4.2 + .0137
    y = ((idx // c.width + .5)/c.height - .5)*3.6 - .0093
    scale = math.sqrt(1 + sx*sx + sy*sy)
    depth = np.full(len(idx), 128.)
    color = np.zeros((len(idx), 3))
    overlap = np.zeros(len(idx), np.int32)
    for z, half, rgb in planes(c):
        hit = (np.abs(x + (1-z)*sx) <= half) & (np.abs(y + (1-z)*sy) <= half)
        depth[hit] = (4-z)*scale
        color[hit] = rgb
        overlap += hit
    expected = overlap > 0
    occ = depth < 3.63*scale
    de = np.abs(got[:, 0]-depth)
    ne = np.abs(got[:, 1:4]-expected[:, None]*np.array([0, 0, 1])).max(1)
    ae = np.abs(got[:, 4:7]-color).max(1)
    bad_hit = (got[:, 7] > .5) != expected
    # Preserve counterexamples for focused replay. Distances use world units.
    examples = []
    for i in np.flatnonzero(bad_hit)[:12]:
        candidates = []
        for z, half, _ in planes(c):
            px, py = x[i] + (1-z)*sx, y[i] + (1-z)*sy
            margin = half - max(abs(px), abs(py))
            cell = 2*half/c.grid
            u, v = (px+half)/cell, (py+half)/cell
            edge = min(abs(u-round(u)), abs(v-round(v)),
                       abs(u-v-round(u-v))/math.sqrt(2))*cell
            candidates.append((float(margin), float(edge)))
        examples.append(dict(pixel=int(idx[i]), expected=bool(expected[i]),
                             depth=float(got[i, 0]), margins_and_edges=candidates))
    bad_occ = (got[:, 8] > .5) != occ
    bad = bad_hit | bad_occ | (de > 2e-4) | (ne > 2e-4) | (ae > 2e-4)
    # Include seam errors in the denominator. Report all maxima and mismatch counts.
    allowed = len(idx) // 10000
    good = bool(expected.any() and (~expected).any() and occ.any()
                and (~occ).any() and bad.sum() <= allowed)
    return dict(ok=good, tested=len(idx), unchecked_pixels=n-len(idx),
                angle_degrees=math.degrees(math.atan(math.hypot(*slope))),
                expected_hits=int(expected.sum()), expected_occluded=int(occ.sum()),
                multi_layer_rays=int((overlap > 1).sum()), hit_errors=int(bad_hit.sum()),
                false_negative=int((expected & bad_hit).sum()),
                false_positive=int((~expected & bad_hit).sum()), examples=examples,
                occlusion_errors=int(bad_occ.sum()), depth_max_abs=float(de.max()),
                normal_max_abs=float(ne.max()), albedo_max_abs=float(ae.max()),
                failed_pixels=int(bad.sum()), allowed_failed_pixels=allowed)


def tone(rgb):
    # CPU evaluation of the published display transform on known linear radiance.
    m = np.array([[.84247906,.07843360,.07922375], [.04232824,.87846864,.07916613],
                  [.04237565,.07843360,.87914297]])
    inv = np.array([[1.196879,-.09802088,-.09902974], [-.05289685,1.15190313,-.09896118],
                    [-.05297163,-.09804345,1.15107367]])
    x = m @ rgb
    y = np.clip(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14), 0, 1)
    return np.clip(inv @ y, 1.e-4, 1.) ** (1/2.2)


def check_pt(c, ambient, lit):
    # A constant sky and zero lamp give an exact two-bounce control. Even at
    # maximal subpixel jitter, central rays land on the highest sheet. Their
    # cosine-sampled continuations escape upward, with throughput = albedo.
    # The extreme corners miss every sheet. These regions are fixed a priori.
    h, w = c.height, c.width
    center = (slice(h//2-h//24, h//2+h//24), slice(w//2-w//24, w//2+w//24))
    corners = np.s_[0:h//16, 0:w//16]
    fg = tone(np.array(SKY)*list(planes(c))[-1][2])
    bg = tone(np.array(SKY))
    dc = np.abs(ambient[center]-fg).max(2)
    sky_error = max(float(np.abs(img[sy, sx][corners]-bg).max())
                    for img in (ambient, lit) for sy in (slice(None), slice(None,None,-1))
                    for sx in (slice(None), slice(None,None,-1)))
    gain = float((lit[center]-ambient[center]).mean())
    bounds = [min(float(img.min()) for img in (ambient, lit)),
              max(float(img.max()) for img in (ambient, lit))]
    ok = bool(0 <= bounds[0] <= bounds[1] <= 1.0001 and sky_error < .002
              and float((dc > .002).mean()) <= .001 and gain > .01)
    return dict(ok=ok, center_expected=fg.tolist(), sky_expected=bg.tolist(),
                center_pixels=dc.size, center_failed=int((dc > .002).sum()),
                center_max_abs=float(dc.max()), sky_max_abs=sky_error,
                mean_lamp_gain=gain, output_range=bounds)


def program(c, ctx, gas):
    # Keep BVH arrays as dynamic inputs. The GAS metadata stays static.
    h, w = c.height, c.width
    width = w // ctx.n_chips
    if w % ctx.n_chips or width % 16 or h % 8:
        raise ValueError("Invalid per-device raster tile alignment")
    sbt = rt.make_default_pbr_sbt(55., .05, 128., c.spp, c.bounces) if c.spp else None

    def local(buffers, ids, param):
        obj = dataclasses.replace(gas, l2_roots_dev=buffers[0], l2_dev=buffers[1],
                                  l0_dev=buffers[2], leaf_dev=buffers[3])
        offset = ids[0]*width
        if sbt:
            sky = jnp.array(SKY, jnp.float32)
            params = dict(cam_pos=jnp.array([0., 0., 4.]), cam_xmat=jnp.eye(3),
                          light_pos=jnp.array([.33, .17, 3.2]), light_radius=.5,
                          light_emit=jnp.ones(3)*param[0], sky_zenith=sky,
                          sky_horizon=sky, sky_ground=sky)
            key = jax.random.fold_in(jax.random.PRNGKey(1218), ids[0])
            return sbt.raygen(obj, params, h, width, w, offset, key)
        sx, sy = param
        i = jnp.arange(h*width)
        x = ((i % width + offset + .5)/w - .5)*4.2 + .0137
        y = ((i // width + .5)/h - .5)*3.6 - .0093
        ro = jnp.stack((x-3*sx, y-3*sy, jnp.full_like(x, 4.)), -1)[None]
        scale = jnp.sqrt(1 + sx*sx + sy*sy)
        rd = jnp.broadcast_to(jnp.stack((sx, sy, -1.))/scale, ro.shape)
        trace = rt.optixTrace(obj, ro, rd, 0., jnp.full_like(x[None], 128.), h, width)
        clip = rt.optixTrace(obj, ro, rd, 0., jnp.full_like(x[None], 3.63*scale),
                             h, width, ray_flags=rt.OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT)
        return jnp.concatenate((trace.dist[..., None], trace.normal, trace.albedo,
                                trace.hit[..., None], clip.hit[..., None]), -1).reshape(1,h,width,9)

    P = jax.sharding.PartitionSpec
    check = "check_rep" if "check_rep" in inspect.signature(rt.shard_map).parameters else "check_vma"
    fn = rt.shard_map(local, mesh=ctx.mesh, in_specs=(P(), P("dp"), P()),
                      out_specs=P("dp"), **{check: False})
    return jax.jit(fn)


def memory(devices):
    stats = []
    for device in devices:
        try:
            snapshot = device.memory_stats() or {}
            stats.append({k: int(snapshot[k]) for k in (
                "bytes_in_use", "peak_bytes_in_use", "bytes_limit") if k in snapshot} or None)
        except (NotImplementedError, RuntimeError):
            stats.append(None)
    return stats


def worker(c, args, out):
    global np, jax, jnp, rt
    if sys.platform != "linux":
        raise RuntimeError("Worker requires a Linux Cloud TPU host")
    import numpy as np
    import jax
    import jax.numpy as jnp
    from tpu_mjx_render.adapters import tpu_optix as rt

    digest = hashlib.sha256(Path(rt.__file__).read_bytes()).hexdigest()
    out.update(adapter_sha256=digest, jax=jax.__version__, numpy=np.__version__)
    if digest != PIN:
        raise RuntimeError("Unreviewed tpu_optix.py SHA256")
    devices = jax.local_devices(backend="tpu")[:args.devices]
    if len(devices) != args.devices or jax.process_count() != 1:
        raise RuntimeError("Expected single-host TPU device count unavailable")
    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_default_matmul_precision", "highest")
    out.update(device_kind=devices[0].device_kind, devices_used=len(devices),
               local_devices=jax.local_device_count(), memory_before=memory(devices))
    ctx = rt.OptixDeviceContext(devices)
    t0 = CLOCK()
    verts, faces, colors = geometry(c)
    gas = ctx.accelBuild(rt.OptixBuildInputTriangleArray(
        c.name, verts, faces, vert_normals=np.broadcast_to(np.array([0,0,1], np.float32),
                                                          verts.shape), tri_albedo=colors))
    del verts, faces, colors
    buffers = (gas.l2_roots_dev, gas.l2_dev, gas.l0_dev, gas.leaf_dev)
    jax.block_until_ready(buffers)
    out.update(build_upload_s=CLOCK()-t0, gas_mib_per_device=gas.hbm_mb,
               leaves=gas.n_leaves, l1=gas.n_l1, l2=gas.n_l2)
    conditions = {"ambient": (0., 0.), "lit": (35., 0.)} if c.spp else VIEWS
    params = {k: jax.device_put(np.array(v, np.float32), ctx.rep) for k,v in conditions.items()}
    t0 = CLOCK()
    lowered = program(c, ctx, gas).lower(buffers, ctx.chip_ids, next(iter(params.values())))
    out["hlo"] = rt.audit_hlo_zero_copy(lowered)
    exe = lowered.compile()
    out.update(lower_compile_s=CLOCK()-t0, conditions={})
    images = {}
    for name, param in params.items():
        def launch():
            t = CLOCK()
            result = exe(buffers, ctx.chip_ids, param)
            result.block_until_ready()
            return result, CLOCK()-t

        first, warm = launch()
        times = []
        for _ in range(args.repeats):
            result, dt = launch()
            times.append(dt)
        # Synchronization above excludes device-to-host transfer and CPU scoring.
        arr = np.asarray(result)
        repeat_ok = bool(np.array_equal(np.asarray(first), arr))
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite output for {name}")
        image = arr.transpose(1,0,2,3).reshape(c.height, c.width, -1)
        med = statistics.median(times)
        detail = dict(warmup_s=warm, timed_s=times, median_s=med, repeat_ok=repeat_ok,
                      sha256=hashlib.sha256(arr.tobytes()).hexdigest())
        out["conditions"][name] = detail
        if c.spp:
            detail["primary_samples_per_s"] = c.width*c.height*c.spp/med
            images[name] = image
        else:
            detail["ray_queries_per_s"] = 2*c.width*c.height/med
            detail["oracle"] = check_bvh(c, conditions[name], image)
        del first, result, image, arr
    out["memory_after"] = memory(devices)
    if c.spp:
        out["oracle"] = check_pt(c, images["ambient"], images["lit"])
    passed = all(v["repeat_ok"] and (c.spp or v["oracle"]["ok"])
                 for v in out["conditions"].values())
    out["status"] = "passed" if passed and (not c.spp or out["oracle"]["ok"]) else "failed"


def supervise(cases, args):
    start = CLOCK()
    rows = []
    reason = None
    for c in cases:
        left = args.budget_s - (CLOCK()-start)
        if reason or left < 1:
            rows.append(dict(**c.spec(), status="skipped", reason=reason or "global deadline"))
            continue
        t0 = CLOCK()
        timeout = min(left, args.stage_s)
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", c.name,
               "--devices", str(args.devices), "--repeats", str(args.repeats)]
        print(f"starting {c.name} timeout={timeout:.1f}s", file=sys.stderr, flush=True)
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=timeout, text=True)
            try:
                row = json.loads(p.stdout.strip().splitlines()[-1])
                if row["name"] != c.name or not isinstance(row.get("status"), str):
                    raise ValueError("Invalid worker record")
            except (IndexError, KeyError, ValueError, TypeError):
                row = dict(**c.spec(), status="error", error="Worker produced no valid record",
                           stdout_tail=p.stdout[-800:])
            row["returncode"] = p.returncode
            if p.returncode and row["status"] == "passed":
                row["status"] = "error"
            if p.stderr:
                row["stderr_tail"] = p.stderr[-1600:]
        except subprocess.TimeoutExpired as exc:
            row = dict(**c.spec(), status="timeout", timeout_s=timeout,
                       stderr_tail=(exc.stderr or b"")[-1200:].decode(errors="replace"))
        row["wall_s"] = CLOCK()-t0
        rows.append(row)
        print(c.name, row["status"], file=sys.stderr, flush=True)
        if row["status"] != "passed":
            reason = f"stopped after {c.name} {row['status']}"
    ok = all(row["status"] == "passed" for row in rows)
    print(json.dumps(dict(ok=ok, wall_s=CLOCK()-start, budget_s=args.budget_s,
                          stage_s=args.stage_s, devices_requested=args.devices,
                          stages=rows), allow_nan=False, separators=(",", ":")), flush=True)
    return 0 if ok else 1


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    choices = {c.name: c for c in STAGES}
    cli.add_argument("--preset", choices=PRESETS, default="smoke")
    cli.add_argument("--only", choices=choices)
    cli.add_argument("--devices", type=int, choices=(1, 2, 4), default=4)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--budget-s", type=int, default=300)
    cli.add_argument("--stage-s", type=int, default=140)
    cli.add_argument("--plan", action="store_true")
    cli.add_argument("--worker", choices=choices, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if min(args.budget_s, args.stage_s, args.repeats) < 1:
        cli.error("Budgets and repeats must be positive")
    cases = [choices[args.only]] if args.only else STAGES[:PRESETS[args.preset]]
    if args.plan:
        print(json.dumps([c.spec() for c in cases]))
        return 0
    if args.worker:
        c = choices[args.worker]
        out = c.spec()
        try:
            worker(c, args, out)
        except Exception:
            out.update(status="error", error=traceback.format_exc()[-2500:])
        out["peak_host_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(out, allow_nan=False), flush=True)
        return 0 if out["status"] == "passed" else 1
    return supervise(cases, args)


if __name__ == "__main__":
    sys.exit(main())
