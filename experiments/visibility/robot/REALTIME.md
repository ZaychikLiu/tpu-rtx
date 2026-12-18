# When a robot keeps moving after STOP

A zero command stopped the command stream immediately. In one simulated episode the gripper still moved 65 mm in the next 100 ms. This is why we score physical motion and stale commands separately.

## Two clocks

The [earlier push benchmark](CYCLES.md) waited for visual inference. Here four Meta-World reach-v3 environments run on the CPU for 80 control steps each. A monotonic wall clock schedules one batch every 12.5 ms, the measured MuJoCo control interval. If late, the host catches up without skipping physics. Each deadline covers all four lanes. The host copies poses only when the single render worker is free. Four TPU v4 devices render three calibrated RGB views per environment with mesh BVH. The worker returns marker estimates, observation hashes and timestamps. There is no render barrier within a tick. The last pending result drains after the episode and never controls the arm.

This is a custom MT1 training-task perturbation. The controller knows the reset pose and integrates commanded displacement. Only RGB, static calibration and the specified control events are used for decisions. No language model or physical robot is involved. The goal moves by over 11 cm between ticks 12 and 19. A separate pause arrives 10 to 13 ticks later and lasts eight ticks. Control events arrive at the start of their tick. This does not test acoustic detection, operating-system input latency or asynchronous delivery within a tick.

- **Hold** sends zeros during the pause. It retains estimates, including those arriving while paused.
- **Epoch** also clears the target and rejects images captured before the latest pause or resume.
- **Notify** additionally receives an explicit invalidation when the target changes. It gets no coordinates. This case models an application that can signal a changed instruction. It cannot establish that a camera alone detects a change immediately.

A stale action is a nonzero command based on a snapshot from before the corresponding event. We count move-to-pause and resume-to-end separately. An episode is stable if all last five ticks meet the simulator's 5 cm success criterion using post-resume observations. We continue stepping even after success. Drift is the largest sampled Euclidean displacement of the tool center from its position immediately before pause. Sensor age runs from the snapshot tick start to dispatch in the first lane of the consuming tick. Resume latency uses each lane's first command from a valid new estimate. Missing refreshes are excluded from the latency distribution and fail the task.

## Resolution and stale commands

Seed 472, 48 tasks per row in rotated mode order. The first column links the compressed traces. Stale counts are commands across all 48 episodes. P95 is nearest rank.

| Size | Policy | Stable | Stale after move | Stale after resume | No refresh | Resume P95 ms | Max drift mm |
|---|---|---:|---:|---:|---:|---:|---:|
| [192](wall192.json.gz) | Hold | 48 | 455 | 494 | 0 | 227.4 | 56.1 |
| 192 | Epoch | 48 | 455 | 0 | 0 | 164.9 | 56.1 |
| 192 | Notify | 47 | 0 | 0 | 0 | 164.4 | 49.6 |
| [128](wall128.json.gz) | Hold | 48 | 263 | 307 | 0 | 151.6 | 65.4 |
| 128 | Epoch | 44 | 263 | 0 | 4 | 127.4 | 65.4 |
| 128 | Notify | 46 | 0 | 0 | 2 | 89.6 | 65.5 |

Median observation age fell from 87.7 to 50.2 ms. In both blocks all 5,760 batch deadlines were met. At 128, tasks 9 and 10 in Notify had no valid observation after resume. Every frame captured from step 40 onward in these episodes failed the marker visibility check. An old estimate sometimes leads to success, which makes final success alone misleading.

## Limiting commands

The [per-axis limits](wall_limits.json.gz) apply to every moving step, including the final approach. The integrator uses the actual clipped command. All three conditions use Notify at 128 pixels with seed 472. Each had zero stale actions and zero missed batch deadlines.

| Limit | Reached with fresh image | Stable | Drift P95 mm | Max drift mm |
|---|---:|---:|---:|---:|
| 1.0 | 46 | 46 | 58.8 | 65.5 |
| 0.6 | 46 | 41 | 40.8 | 42.9 |
| 0.4 | 17 | 9 | 28.1 | 29.3 |

The two lower limits reduced drift but left less time to reach the target. Command magnitudes are simulator inputs. They do not imply a physical speed limit.

## Visibility and speed

The area policy scales the minimum visible marker pixel counts from (12, 2, 2) at 192 to (6, 1, 1) at 128, rounding up by camera. It keeps triangulation and geometric consistency checks. Area80 adds a per-axis command limit of 0.8. Both use the explicit change signal. A single colored pixel can now influence a side camera. This test has no adversarial markers.

On [seed 821](wall_area.json.gz) Notify, Area and Area80 each finished 48/48 stably. Their maximum pause displacements were 61.6, 61.6 and 51.0 mm. The new seed provides no evidence that the relaxed threshold improves task success. Each policy used 228 observations across twelve one-second batches. All pause commands were zero and all 2,880 batch deadlines were met.

On the [seed 472 retest](wall_retest.json.gz), Notify and Area both finished 46/48. Both lost tasks 9 and 10 with no fresh estimate after resume. Area80 finished 48/48 and reduced maximum drift from 65.5 to 55.4 mm. All three had zero stale actions, zero missed deadlines and no nonzero pause commands. Changing the command limit also changes what the cameras see. We have not isolated whether the relaxed thresholds are needed at 0.8. There is still substantial motion after STOP. These tests give no guarantee for hardware.

## Reproduce and audit

Use [the pinned TPU-RTX checkout and Python environment](PUSH.md#reproduction) with NumPy 2.3.5 and four TPU v4 devices. Run from this directory, saving new traces outside the release files.

```sh
python realtime.py /tmp/full.gz
python realtime.py /tmp/small.gz --size 128
python realtime.py /tmp/limits.gz --size 128 --limits
python realtime.py /tmp/new.gz --size 128 --adapt --seed 821
python realtime.py /tmp/retest.gz --size 128 --adapt
python realtime_score.py /tmp/retest.gz
python realtime.py /tmp/retest.gz --replay
python check_realtime.py
```

The released traces contain estimates and image hashes, actions, tool positions and clock readings. The initial 192 run predates the size field. The [release checker](check_realtime.py) compares schedules and same-resolution initial hashes across jobs. The [scorer](realtime_score.py) reconstructs commands from the recorded estimates, checks event cutoffs and order, and measures drift and latency. The [simulator replay](realtime.py) steps MuJoCo from the original seed using only the recorded actions. Each of the 720 trajectories matched all success flags. Maximum coordinate error was zero on the generating host and below 2e-15 m on a separate macOS replay. This cannot authenticate timestamps or independently reconstruct RGB from hashes. Timing excludes compilation, resets, replay and serialization. Samples share tasks and are not 720 independent draws.
