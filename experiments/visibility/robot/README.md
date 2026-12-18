# MT1 reaching with two fixed cameras

[Meta-World evaluation](https://metaworld.farama.org/evaluation/evaluation/) counts an episode as successful if any step returns `info["success"] == 1`. This run uses the 50 training goal positions of MT1 reach-v3, one episode each, with a 500-step cap. Each action advances the actual MuJoCo simulator. No physical robot, language model, network inference or desktop frames are involved.

| Policy | Input | Successful episodes, seed 17 |
|---|---|---:|
| idle | Zero command | 0/50 |
| center | Fixed workspace midpoint, integrated commands | 8/50 |
| state | Meta-World scripted expert with observation including goal | 50/50 |
| rgb | Two 192×192 fixed RGB views every 12 steps, integrated commands | 50/50 |
| rgb_proprio | Same images and current hand xyz | 50/50 |
| rgb with stride 500 | Only the two initial images, integrated commands | 50/50 |

The two-camera policy detects a red marker in the built-in topview and corner2 images. It estimates the target by triangulation with fixed camera calibration. The RGB controller estimates its own pose from the commanded Cartesian increments, a known reset position and a 45 mm fingertip offset. The offset was calibrated against simulator geometry during a five-goal development run on seed 11. The evaluation seed is different. No dynamic goal coordinates, depth maps, segmentation masks, rewards or success flags are passed to the visual controllers. Only the evaluator uses success to stop. The state expert can emit an action-clipping warning. Commands are clipped to the action bounds before stepping.

The goal never moves. Matching the state expert here establishes that the visual path works on this task. The first-image control reached the same score. This experiment offers no evidence for an advantage from continuous observation and says little about contact manipulation or instruction following. The state policy is a privileged reference, not a mathematical upper bound.

## Reproduction

Run inside this directory with a fresh Python 3.11 environment. The recorded results used macOS offscreen rendering. On a Linux TPU host the following is a CPU payload for the fleet scheduler's CPU job class. It requires the OSMesa shared library on the worker. Linux software rendering reproduced the same success counts. Avoid setting MUJOCO_GL on macOS.

```sh
python3.11 -m venv /tmp/robot-reach
. /tmp/robot-reach/bin/activate
python -m pip install -r requirements.txt
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -c 'import ctypes; ctypes.CDLL("libOSMesa.so.8")'
python reach.py --seed 17 --output /tmp/reach17.json
python reach.py --seed 17 --policies rgb --stride 500 --output /tmp/once17.json
```

For a non-rendering smoke test run `python reach.py --policies idle center state --episodes 2 --steps 60 --output /tmp/smoke.json` before exporting OSMesa variables. No job is submitted by this script. TPU cores are unused.

## TPU-RTX projection test

[Device run](rtx_tpu.json) with [TPU-RTX](https://github.com/ZaychikLiu/tpu-rtx/tree/9ad99c9b687be0d2171e123e55b4059b0b5d91bd), Python 3.12, JAX TPU 0.10.2, MuJoCo 3.3.7, Meta-World 3.0.0, Gymnasium 1.2.1 and packaging 26.4. Put the renderer checkout on PYTHONPATH, then run `python robot/rtx_bridge.py --tpu --output rtx.json` from the project root. The older JAX 0.4.38 lacks the expected Pallas CompilerParams interface.

The model adapter represents the MuJoCo goal site with a previously transparent sphere in the rendering view only. A host simulator supplies actual poses. The device renders meshes and marker ID masks for 8 poses with 2 fixed cameras. The scorer checks 16/16 segmentation centers against a pinhole projection, with worst error 0.200 px. Independent color triangulation recovered 8/8 goals within 7.78 mm. This checks projection and readout only. The state and target marker are supplied by the simulator, and the controller is evaluated separately. The test uses known colors and camera calibration.

## Mid-episode redirects

Run `python redirect.py --seed 27 --output redirect27.json` in the reach environment. This custom perturbation changes the goal once between steps 6 and 13 to another MT1 training position more than 11 cm away. The arm is not reset. Only post-change successes count, with a 100-step total limit. The evaluator verifies agreement of the displayed position, simulator success and TCP distance. Policies do not receive the new goal or switch time. Initial uses one stereo pair. Static filter and retarget both observe every six steps. Static filter rejects changes larger than 4 cm, while retarget accepts a fresh valid triangulation. This is a custom control experiment outside the official benchmark.

On seed 27 the [baseline](redirect27.json) scored 0/50 with the initial pair, 0/50 with the static filter, and 11/50 with unconditional retargeting. In diagnostic images, occlusion sometimes left small red highlights on the gripper that passed the color test. The checked estimator requires at least 12 and 2 red pixels in the respective views and at most 12 mm between the two viewing rays. On rejection the controller retains its previous target.

The [checked runs](checked.json) scored 48/50 on the same switches and 49/50 on a fresh training-task draw with seed 905. Run the command above with `--checked` and each seed, using a different output file per seed. Only the checked policy ran on 905. All runs used host CPU physics and OSMesa. These color and camera thresholds are specific to this scene. The controller has no language input. This test isolates the effect of updating a visual target during motion.

## Closed-loop TPU rendering

[Normal cameras](rtx_loop.json) and [single-camera loss](rtx_dropout.json) run the same custom mid-episode redirect protocol as the earlier CPU tests. MuJoCo steps on the host. At observation steps, the evaluator copies current geometry and camera poses into [TPU-RTX](https://github.com/ZaychikLiu/tpu-rtx/tree/9ad99c9b687be0d2171e123e55b4059b0b5d91bd). Its universal mesh BVH renderer returns RGB at 192×192 from topview, corner2 and corner. This path uses exact albedo with no shadows. It does not exercise the separate multi-bounce path tracer.

Each observation is rendered before the corresponding action. Finished lanes stay in the fixed batch for shape stability and stop contributing decisions. The agent receives static calibration, RGB and its own command history. No target coordinates, segmentation or reward enter the controller. The simulator exposes the goal as a colored sphere using the visual adapter in rtx_bridge.py. The required color range and geometry are specific to this scene. The evaluator checks the target site position and agreement between reach success and end-effector distance after every post-switch step.

| Control policy | Normal, 100 episodes | One primary view lost, 96 episodes |
|---|---:|---:|
| Only the initial stereo pair | 0 | 0 |
| Fixed stereo pair every six steps | 100 | 0 |
| Try the third view when the first pair fails | 100 | 96 |

The fallback tries views 0 and 2, then 1 and 2. Each candidate needs enough red pixels, ray separation at most 12 mm and a well-conditioned triangulation inside the workspace. A rejected observation leaves the previous target in place. All three views are rendered, even for the two-camera control. The fallback changes which images are used, without saving rendering work. It selected a backup pair at least once in 93 of the 100 normal episodes. Both online policies already solved all normal cases.

The dropout experiment uses the first 48 tasks from each seed, with the same goals and switch times. From step six onward the evaluator sets view 0 to zero on even-indexed episodes and view 1 on odd ones, before passing images to the estimator. This is a permanent loss of one feed. The stereo-only estimator needs both feeds, so the zero score is expected. This experiment does not demonstrate recovery from arbitrary occlusion, a misleading view, simultaneous camera failures or contact-rich manipulation. The 96 episodes reuse task schedules and are not independent new tasks.

### Same-pose scaling

On TPU v4 we compared the first seven batches of the dropout run at both placements, always rendering the four-chip version first. All returned RGB arrays agreed exactly. Each batch has 12 simulated environments, three views per environment and 12 mesh instances per scene. Excluding the first call at each placement, the six matched timings have medians of 635.6 ms on one chip and 170.7 ms on four chips (3.72×). Across all 202 post-warm-up four-chip batches the median was 171.5 ms and nearest-rank P95 was 173.6 ms. Times include packing poses, transfers and synchronized rendering. They exclude scene construction, policy logic and physics. This is batch throughput, not single-camera latency.

### Reproduce on a Linux TPU host

Use Python 3.12 with JAX TPU 0.10.2, the robot dependencies, and the pinned renderer above on PYTHONPATH. Run from this directory. The commands stream a progress log followed by one JSON object.

```sh
python rtx_loop.py > normal.log
tail -n 1 normal.log > normal.json
python rtx_score.py normal.json
python rtx_loop.py --dropout --chips 4 --batch 12 --episodes 48 > loss.log
tail -n 1 loss.log > loss.json
python rtx_score.py loss.json
```

The auditor expects both recorded schedules from checked.json. It verifies complete pairs, matching initial image digests, observation stride, accepted views, rejected frames, success counts, timing counts and sharding comparisons. Digest checks can catch an entirely frozen replay but cannot prove full trajectory authenticity. The audit does not independently rerun physics.

## Physical contact

[The push-v3 experiment](PUSH.md) compares two controllers with and without a lateral disturbance. It includes matched initial RGB checks, sampled gripper contacts, action replay and a failed reset diagnostic.
