# Visibility and control on TPU v4

The renderer answers two different questions in these experiments. Does a ray hit the right triangle? Can a controller notice when it has lost sight of the goal?

| Experiment | Evidence |
|---|---|
| [4K and 8K ray intersections](rays/README.md) | FP32 boundary errors, thin surfaces, material ties and compensated edge variants |
| [Mechanical shutters](robot/SHUTTER.md) | Paired renders of the same pose with and without lens covers |
| [Asynchronous control](robot/REALTIME.md) and [packet faults](robot/SENSOR.md) | Camera age, timestamp replay, pauses and target changes |
| [Reach](robot/README.md) and [push](robot/PUSH.md) | RGB triangulation, motion and contact in Meta-World |
| [Observation cycle](robot/CYCLES.md) | Capture, device transfer, rendering, estimation and simulator stepping |

Ray variants are opt-in and run on isolated copies of the adapter. The default renderer stays unchanged. The robot runs use host MuJoCo physics. The v4 results here are separate from the v5p project benchmarks.

## Local verification

From the checkout root with Python 3.11 and the dependencies in [robot/requirements.txt](robot/requirements.txt), run

```sh
python -m unittest discover -s tests -p test_gate_integrity.py
cd experiments/visibility
python -m unittest -q
(cd rays && python -m unittest -q)
(cd robot && python check_shutter.py && python shutter_score.py shutter128.json.gz)
```

The root quality gate keeps the original numerical thresholds. Full CLI submissions require RGB and ROI arrays for exact evaluation and 64 distinct reference images for neural evaluation. The Python API supports smaller diagnostics and reports the scope or frame count. A missing contact boundary gives a null mismatch rate and fails the neural gate. Exact duplicate detection cannot establish held-out provenance.

Initial harnesses and historical data came from [SkydiveLab at 2d9575e](https://github.com/ZaychikLiu/SkydiveLab/tree/2d9575e4aac47264842b090305a65832a82421ea) under its [MIT license](LICENSE-SkydiveLab). TPU-RTX code and its adapter retain the [Apache 2.0 license](../../LICENSE). New renderer and simulation experiments are maintained here.
