# Does a robot need another frame after the first?

This experiment uses the 50 training tasks in Meta-World MT1 push-v3, seed 905. It stops on first success or at 100 control steps. The unmodified physics task and a custom perturbation are scored separately. These results describe one task family with a short horizon. They do not establish performance on the full benchmark or on a physical robot.

## Inputs and controls

Each trial starts from a fresh MuJoCo environment. The host runs physics. [TPU-RTX](https://github.com/ZaychikLiu/tpu-rtx/tree/9ad99c9b687be0d2171e123e55b4059b0b5d91bd) renders three 192 by 192 views of each scene using the mesh BVH and exact albedo shader. This is a raster of primary rays without shadows or path tracing. The goal site is rendered as a matching sphere in a visual-only copy, leaving the physics model unchanged. The visual controller receives RGB, fixed camera calibration and measured hand position. It has no object coordinates, segmentation, depth, reward or success input. A hand-coded color detector projects rays onto a known horizontal surface and aggregates camera estimates by their median. A fully occluded object can leave a stale estimate.

- **Idle** issues a zero vector every step.
- **Frozen** gets only the initial images. Hand feedback continues every step.
- **Track** gets the same initial images and fresh RGB every six steps. It keeps the first visible goal and revises the puck position. It can re-approach if the hand passes the puck or gets too far off axis.

The **behind** controller approaches from behind with closed fingers and pushes toward the goal. **Centered** descends with open fingers, gives them ten control periods to close without a lateral command and then limits horizontal speed by vector length. Closing can squeeze or lift the puck. We count the simulator's distance criterion regardless of contact style. Since several controller details changed together, a comparison cannot attribute differences solely to the ten-step delay.

The custom experiment applies 28 N along the world x axis at control steps 4, 5 and 6 (zero-based). The sign alternates by task index. Each control step lasts 12.5 ms. The evaluator clears the applied force after each step. It never rewrites the puck position. We measure displacement at step 12 using the idle arm. The two visual strategies are required to issue identical first six commands within each controller and condition.

## Score and replay

Success requires the native success flag and a final Euclidean puck-to-goal distance at most 5 cm. An active MuJoCo contact constraint between the puck and either finger or pad at a control step counts as contact. Brief contacts between samples may escape detection. We also report successes without sampled contact separately. No-contact successes would merit investigation even if the task reward accepted them.

The [schedule audit](push_score.py) checks task pairing, frame hashes, timings and outcome consistency. The [paired audit](paired_push.py) additionally compares the two controllers across both force settings. [Action replay](replay_push.py) reconstructs the environment, applies the recorded actions and forces with no renderer or policy, and checks initial and final coordinates, step-12 position, sampled contact count, success and first termination. Replay checks whether those actions could produce the stated result. It does not authenticate how a policy obtained the actions.

### Reset defect

The [first development run](push_unpaired.json) failed the audit. Frozen and tracking initial images differed on seven of twelve tasks despite matching recorded object and goal coordinates. Do not include this run in comparisons. On a local CPU, [a separate reset diagnostic](check_push_reset.py) found that reusing an environment after manipulating the puck could leave the visual goal site at a different height from the logical goal. The [largest discrepancy](push_reset.json) was 3.72 mm after pushing and zero on fresh instances. The diagnostic uses privileged positions only to produce varied preceding states. A fresh environment per trial restored matching first images. The full run also checks the goal site's location before stepping.

The fresh development trials used seed 17, twelve tasks, four chips and the behind controller. [Unperturbed](push_pilot_0.json) success counts were 0, 11 and 10 for idle, frozen and tracking. [With the impulse](push_pilot_28.json) they were 0, 0 and 8. Both sets replayed exactly on the same Linux host. A macOS replay failed the initial position check with a vertical difference of roughly 16 micrometers. We retain the one-micrometer tolerance. Do not assume bitwise cross-platform reproducibility.

## Paired results

Each cell contains successes out of 50. The starting RGB digest was identical for each task across the four experiments and both visual policies. The idle arm's median puck displacement after 12 steps was 0.02 mm in the standard condition and 61.7 mm with the impulse.

| Controller and trajectory log | Idle | Frozen | Track | Track episodes with contact |
|---|---:|---:|---:|---:|
| [Behind, standard](push_behind_0.json) | 0 | 46 | 42 | 50 |
| [Centered, standard](push_centered_0.json) | 0 | 50 | 49 | 50 |
| [Behind, lateral impulse](push_behind_28.json) | 0 | 0 | 32 | 50 |
| [Centered, lateral impulse](push_centered_28.json) | 0 | 0 | 43 | 50 |

All 600 trajectories replayed with matching contact counts, stopping times and outcomes on the original Linux workers. The maximum final-position difference there was zero. All successes had sampled finger contact. With a static scene, the centered controller lost one success when it tracked. With the lateral force, the benefit of fresh images was large for both controllers. Contact was insufficient on its own. The centered tracker touched the puck in all 50 disturbed trials and failed seven. For the behind controller with only an initial image, 27 disturbed trials had contact and none succeeded.

Ten environments and thirty views used two TPU v4 chips per job. Median measured render batches excluding the first call took about 273 ms including transfer and host readback. Six simulated control periods span 75 ms. The simulation waits for rendering, so this experiment does not demonstrate wall-clock real-time control. Timings exclude CPU physics, policy execution and replay. Earlier reach and development trials used different batch sizes and sharding.

## Reproduction

Run from this directory on a Linux TPU host. Put the pinned TPU-RTX source tree on PYTHONPATH. The recorded runs used Python 3.12, JAX TPU 0.10.2, NumPy 2.3.5, Meta-World 3.0.0, MuJoCo 3.3.7, Gymnasium 1.2.1 and packaging 26.4. The earlier reach environment uses a different NumPy version.

```sh
python -m pip install 'jax[tpu]==0.10.2' numpy==2.3.5 metaworld==3.0.0 \
  mujoco==3.3.7 gymnasium==1.2.1 packaging==26.4
export JAX_PLATFORMS=tpu
python push.py --seed 905 --count 50 --steps 100 --batch 10 --chips 2 \
  --force 28 --settle > trial.log
grep '^{' trial.log > trial.json
python push_score.py trial.json --seed 905 --count 50 --steps 100
python replay_push.py trial.json --seed 905 --count 50 --steps 100 --force 28
```

Remove `--settle` for the behind controller. Set `--force 0` in both commands for the standard condition. Run `python paired_push.py` to check all four published files with just Python's standard library. The simulation runner and replay are separate from this log check. Run `python check_push_reset.py` for the local height diagnostic.

See the [full cycle measurements](CYCLES.md) for the resolution and batch-size experiments.
