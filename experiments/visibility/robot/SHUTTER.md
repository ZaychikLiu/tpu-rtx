# When the arm loses sight of a moving goal

A cached target can keep a reach controller moving for the entire camera outage. The arm may still reach the new goal by the end. Scoring only the endpoint hides this failure.

## Paired geometry

We used Meta-World reach-v3 training resets with a custom change of goal. Four MuJoCo simulations on the CPU advance one step per tick. Every fourth tick the simulator waits for the TPU v4 renderer. Each four-device render has eight poses and three calibrated cameras per pose. The second four poses exactly repeat the first four with the covers open. Two render-only boxes 10 cm in front of the cameras slide into the frustum. They reuse transparent collision slots in a model copy and never enter physics. Open covers park 35 cm to the side. Their transforms depend only on camera poses.

The harness requires the panel ID at every covered pixel, identical segmentation in unaffected views and zero residual marker pixels in covered views. It counts exposure only where the paired open view has visible goal pixels. The policy sees RGB and fixed calibration. Only the scoring path uses segmentation and the simulator's goal coordinates. An integrated hand estimate and red-marker triangulation control the arm. The experiment has no language input.

Covers close at tick 12 and open at 32. At tick 16 the goal silently moves more than 11 cm. Cache retains the last triangulated target through missing estimates. Clear immediately sends zero commands until two views agree. The cap is 0.8 per axis. The same seed and task index determine paired resets across six conditions. These schedules are synchronized, so timings here are in simulator ticks only.

## Results

Stale counts episodes with a nonzero command from a pre-change estimate during ticks 16–31. Travel is median cumulative TCP path length during that interval. Old counts episodes that came within 5 cm of the old goal during the interval. Held requires success at each of the last five steps out of 80.

| Pixels | Closed views | Policy | Stale | Travel mm | Old | Held |
|---|---:|---|---:|---:|---:|---:|
| 128 | 0 | Cache | 0 | 149.20 | 0 | 16/16 |
| 128 | 0 | Clear | 0 | 146.61 | 0 | 16/16 |
| 128 | 1 | Cache | 0 | 149.14 | 0 | 16/16 |
| 128 | 1 | Clear | 0 | 148.23 | 0 | 16/16 |
| 128 | 2 | Cache | 16 | 103.38 | 7 | 14/16 |
| 128 | 2 | Clear | 0 | 12.27 | 0 | 16/16 |
| 192 | 0 | Cache | 0 | 153.12 | 0 | 20/20 |
| 192 | 0 | Clear | 0 | 152.10 | 0 | 20/20 |
| 192 | 1 | Cache | 2 | 152.40 | 0 | 20/20 |
| 192 | 1 | Clear | 0 | 148.94 | 0 | 18/20 |
| 192 | 2 | Cache | 20 | 103.48 | 7 | 17/20 |
| 192 | 2 | Clear | 0 | 12.16 | 0 | 20/20 |

With two shutters, Cache sent 576 stale commands in 36 episodes. Clear sent zero, though the arm still moved about 12 mm. Closing one view was enough for Clear to miss two endpoints in the second run. Seeds differ between resolutions, so their difference cannot be attributed to resolution alone. Post-change trajectories affect natural occlusion. For example, in the second two-cover run the paired open renders showed a visible goal in 189 of 200 covered views with Cache and 200 with Clear.

## Reproduce

Start in this directory. The [first trace](shutter128.json.gz) used renderer revision 9ad99c9 and the [second](shutter192.json.gz) used 84c7ffb. The jobs used Python 3.12, JAX TPU 0.10.2, NumPy 2.3.5, MuJoCo 3.3.7, Gymnasium 1.2.1 and Meta-World 3.0.0. Use a fresh Linux TPU environment with four local devices.

```sh
export PYTHONPATH="$(cd ../../.. && pwd)"
export JAX_PLATFORMS=tpu
python shutter.py run128.json.gz 811 16 128
python shutter.py run192.json.gz 893 20 192
```

Local CPU verification uses the packages in requirements.txt.

```sh
python check_shutter.py
python shutter_score.py shutter128.json.gz
python shutter_score.py shutter192.json.gz
```

The scorer replays 17,280 commands in fresh environments, reconstructs target selection from recorded detections and checks poses and hits. The archives retain hashes and visibility counts. They cannot authenticate a producer or independently reconstruct the RGB detections without rendering again.
