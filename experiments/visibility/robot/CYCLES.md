# Can a push controller finish six steps in 75 ms?

[The contact experiment](PUSH.md) used a batch of ten environments on two chips. Here we keep its centered controller, three cameras, mesh BVH, 28 N lateral impulse and 100-step cap. We give each environment one TPU v4 chip. A Linux host still steps MuJoCo sequentially. The policy reads calibrated RGB and hand position, with a fixed color detector. This is a primary-ray rendering and control experiment. It does not measure language model inference.

## Clock and checks

A tracking cycle begins before the scene snapshot. It includes rendering, device readback, checking the image, estimating positions, hashing RGB, computing commands, stepping physics, checking contacts and recording outcomes. It ends after six control steps, or earlier when the batch finishes. At 12.5 ms per simulated step, a complete cycle spans 75 ms of simulation. Simulation waits for the host. A late observation therefore costs wall time but never makes the robot miss a simulated action. Meeting a cycle budget does not guarantee 12.5 ms latency for each command.

The [cycle audit](cycle_score.py) reconstructs each cycle from episode lengths, checks nested renderer timings and reports nearest-rank p95. Full load requires every environment to run all six steps. The complete group also includes cycles with fewer active environments. All slots still render. Short final cycles stay in the logs and are excluded from both groups. Setup, reset, frozen-policy warmup, serialization and replay are outside the clock. The first render call in the development sweep took 4.1 to 4.8 seconds per shape.

[The comparison](compare_cycles.py) checks starting positions, goals and post-impulse idle states across resolutions. Within a resolution the two visual policies must agree on the first image digest and first six commands. The simulator [replay](replay_push.py) runs recorded commands without the policy. These are consistency checks. A party controlling both clocks and logs could still fabricate measurements.

## Development sweep

Seed 17, twelve tasks, four environments on four chips. Order was 192, 128, 96. Success counts use the tracking policy. Both idle and frozen scored zero throughout. Timing columns use full load in milliseconds. All 108 episodes replayed with zero final position error on the original host.

| Square view | Success | Render median | Cycle median | Cycle p95 | Over 75 ms |
|---|---:|---:|---:|---:|---:|
| [192](cycle_dev_192.json) | 12/12 | 60.4 | 101.2 | 105.6 | 31/31 |
| [128](cycle_dev_128.json) | 10/12 | 32.0 | 67.3 | 70.8 | 0/31 |
| [96](cycle_dev_96.json) | 7/12 | 19.0 | 52.1 | 55.4 | 0/32 |

All seven failed trials had a puck estimate on every observation. Losing the object completely cannot explain the failures. A plausible source is localization error during contact. These trials do not isolate it.

## New task sample

Seed 391, first 48 MT1 training tasks. We reversed resolution order and skipped the redundant green goal search once the static goal had been acquired. The development controller also kept its first estimate. For a separate batch-size check we ran the same 192-pixel tasks with one environment on one chip.

Each row uses the same 48 tasks. Idle and frozen each scored zero. The table shows full-load milliseconds and counts. All 576 trials passed same-host replay with zero final position error. Every success had sampled finger contact.

| View and batch | Success | Render median | Cycle median | Cycle p95 | Over 75 ms |
|---|---:|---:|---:|---:|---:|
| [96 × 4](cycle_sweep_96.json) | 35/48 | 18.9 | 50.7 | 55.4 | 0/126 |
| [128 × 4](cycle_sweep_128.json) | 42/48 | 31.9 | 65.2 | 70.5 | 0/121 |
| [192 × 4](cycle_sweep_192.json) | 40/48 | 60.2 | 97.3 | 103.8 | 122/122 |
| [192 × 1](cycle_single_192.json) | 40/48 | 56.0 | 67.4 | 71.0 | 1/604 |

At 128 pixels all 175 complete cycles finished within budget, including the partially occupied ones. The slowest took 70.75 ms. The success ordering changed from development. Both 128 and 192 solved 37 tasks in common, five succeeded only at 128 and three only at 192. Two extra successes are weak evidence for a quality difference. For four environments on this host I would use 128 to save time.

At 192 pixels, all 144 episode records matched exactly across batch sizes, including every logged frame digest and action. One cycle on the single-chip run took 79.81 ms. The two jobs ran on different hosts. Smaller batches reduce serial work per cycle and also change sharding and readback costs. A single environment completing a cycle sooner still delivers fewer total transitions per second. These timings do not establish hard real-time guarantees.

## Reproduce

Use the [pinned environment and renderer](PUSH.md#reproduction). From this folder run the following on a TPU host. Set width to 1 and size to 192 for the single-environment check. For development use seed 17 and count 12. To reproduce the extra work in development, call the green detector on every observation and retain only the first valid goal.

```sh
width=4
size=128
python push.py --size "$size" --batch "$width" --chips "$width" \
  --seed 391 --count 48 --steps 100 --force 28 --settle > run.log
grep '^{' run.log > run.json
python cycle_score.py run.json --seed 391 --count 48 --steps 100
python replay_push.py run.json --seed 391 --count 48 --steps 100 --force 28
```

Run `python compare_cycles.py` against the published files with the standard library alone.
