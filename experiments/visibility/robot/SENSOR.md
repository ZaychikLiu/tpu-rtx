# A recent timestamp can describe an old robot image

After a stop and resume, a robot receives the first camera observation again. The packet has a new sequence number. Should the arm move?

## Setup

The [wall-clock runner](REALTIME.md) advances four MuJoCo arms every 12.5 ms for 80 ticks. A single worker renders three views per arm on four TPU v4 devices. The CPU extracts a target from RGB. The controller receives an observation digest, a detection result and a reported capture tick. It gets a target-change event without coordinates and an eight-tick pause. As in Area80, the per-axis command cap is 0.8. The pose integrator starts from a known hand position.

[Transport faults](sensor.py) operate on observation packets **after visual estimation**. They leave TPU load in place. Each lane has its own resume tick R. We use the packet's nominal capture tick q to schedule faults. The policy cannot read the fault name or the actual capture tick of a replay.

| Condition | Delivered packet |
|---|---|
| Clean | The current RGB estimate and its original tick |
| Black | From R+6 through R+15, the result of running the estimator on an all-zero three-view image |
| Lag | From R through R+15, the last observation at or before q−12 with its original tick |
| Replay | From R through R+15, the very first observation with tick replaced by q |

Black simulates complete loss of all views after a short opportunity to refresh. It does not model partial occlusion by a physical object. Lag adds at least 150 ms of simulated age. The arm continues to run while the worker returns packets. A packet can therefore arrive later than the nominal end of the fault.

**Cache** rejects stamps from before a control event and holds the last valid estimate through invalid observations. **Expire** also clears on invalid observations and stops using a stamp after ten ticks. **Ledger** adds a per-episode record of first-seen image hashes. It clears on a digest first admitted before the current control event. Identical images of an unchanged scene can cause a false rejection. A previously unseen recording or a one-pixel change can evade this equality test. None of the three authenticates capture time.

## Scoring

Each resolution uses the same 48 seed-472 Meta-World reach-v3 training tasks in every condition. Fault and policy order rotate by group of four. There are 1,152 trajectories and 92,160 lane steps in the two blocks together. These are repeated measurements of a custom interruption experiment. They do not constitute a standard MT1 score.

[The scorer](sensor_score.py) independently selects the expected packet from all raw estimates, checks its true and advertised tick and reconstructs each command. The physical criterion requires the last five positions to meet the simulator's 5 cm goal test. Tracked also requires all five commands to have a valid observation captured at or after R+16 and no more than ten ticks old. This age is in simulation ticks. Deadline misses are counted independently. A zero command cannot undo momentum.

Stale counts nonzero post-resume commands using pre-resume images. Overdue counts nonzero commands using observations older than ten ticks by true age. Blind counts nonzero commands while the last in-epoch detection was invalid. Counts can overlap. A correct final position does not erase an earlier failure.

## Results

The rows below keep all 48 episodes per cell. Each of the three faults reached all 48 episodes in every initial cell. The last three columns count commands. The complete breakdown including deadline misses is available through check_sensor.py.

| Size | Condition | Policy | Physical | Tracked | Stale | Overdue | Blind |
|---|---|---|---:|---:|---:|---:|---:|
| [128](sensor128.json.gz) | Clean | Cache | 48 | 48 | 0 | 3 | 12 |
| 128 | Clean | Ledger | 48 | 48 | 0 | 0 | 0 |
| 128 | Black | Cache | 48 | 48 | 0 | 352 | 496 |
| 128 | Black | Ledger | 42 | 41 | 0 | 0 | 0 |
| 128 | Lag | Cache | 39 | 36 | 0 | 210 | 24 |
| 128 | Lag | Ledger | 25 | 24 | 0 | 0 | 0 |
| 128 | Replay | Cache | 35 | 31 | 768 | 827 | 104 |
| 128 | Replay | Expire | 30 | 28 | 764 | 764 | 0 |
| 128 | Replay | Ledger | 25 | 24 | 0 | 0 | 0 |
| [192](sensor192.json.gz) | Clean | Cache | 36 | 0 | 0 | 694 | 0 |
| 192 | Clean | Ledger | 8 | 0 | 0 | 0 | 0 |
| 192 | Replay | Cache | 14 | 0 | 763 | 1115 | 16 |
| 192 | Replay | Expire | 0 | 0 | 436 | 436 | 0 |
| 192 | Replay | Ledger | 0 | 0 | 0 | 0 | 0 |

A high endpoint score can reward blind motion. Cache continued for 496 commands after invalid detections during the 128 black condition, yet reached all 48 targets with fresh final estimates. Ledger was more conservative and missed seven tracking outcomes. Under replay, age checks on the reported tick alone allowed hundreds of stale commands. The digest test rejected these exact replays. None of the initial runs recorded a rejection of a valid current packet by the duplicate rule. A [unit test](../test_sensor.py) demonstrates such a rejection on identical images.

At 192, 1,579 of 1,580 consumed batches took seven ticks from capture to consumption. With a ten-tick maximum age, a seven-tick cadence normally allows four consecutive valid ticks, ages 7 through 10. Five consecutive ticks are impossible in that regime even with perfect detection. At 128, 2,731 of 2,732 batches took four ticks. Across all policies 23 of 11,520 batch deadlines were late at 128 and 28 at 192. The independent task replay checks physics, not clock fidelity.

## Recovering within the remaining ticks

We repeated Ledger with its 0.8 cap and a second policy called Resume100. The second policy raises the per-axis command limit to 1.0 at resume, still requiring an accepted observation. The fault schedule, ten-tick validity, endpoint and seed stay fixed. These 768 additional trajectories reuse the same tasks. Each entry is the number tracked out of 48.

| Size | Policy | Clean | Black | Lag | Replay |
|---|---|---:|---:|---:|---:|
| [128](recover128.json.gz) | Ledger | 48 | 41 | 24 | 22 |
| 128 | Resume100 | 48 | 46 | 32 | 32 |
| [96](recover96.json.gz) | Ledger | 47 | 43 | 36 | 36 |
| 96 | Resume100 | 47 | 46 | 41 | 41 |

All non-clean rows received their fault in every episode. Neither policy issued a stale, overdue or blind command in these two blocks. At 96, 2,487 of 2,493 consumed batches took three ticks. The missed clean task was index 9 for both policies. Every capture from tick 58 onward was classified hidden in that task. At 128 the same task passed. The lower resolution helps this particular recovery workload while losing a marker on another task.

The 128 Ledger replay retest dropped from 24 to 22 with eight missed batch deadlines. At 96 Ledger missed thirteen deadlines in Black. Resume100 missed none. Scheduling is variable and these comparisons cannot isolate the speed effect from timing variation. Raising a simulated command limit can increase physical motion. The results do not establish a safe control law for hardware.

## Reproduction and limits

Use the [wall-clock setup](REALTIME.md#reproduce-and-audit) and run in this directory. The two sensor runs use three policies. The two recovery runs use two. The default seed is 472.

```sh
python realtime.py /tmp/sensor128.gz --sensor --size 128
python realtime.py /tmp/sensor192.gz --sensor --size 192
python realtime.py /tmp/recover96.gz --recovery --size 96
python realtime.py /tmp/recover128.gz --recovery --size 128
python sensor_score.py /tmp/sensor128.gz
python realtime.py /tmp/sensor128.gz --replay
python check_sensor.py
```

The last command checks the four released blocks, including task pairing and matching initial observations against the previous releases where available. Its columns after fault and policy are exposed episodes, physical, tracked, refreshed episodes, stale commands, overdue commands, blind commands, valid current packets rejected as duplicates and missed batch deadlines. Refreshed requires at least one accepted post-window estimate within the age limit.

All 1,920 trajectories (153,600 lane steps) replayed with identical success flags on the generating hosts and on macOS. Maximum position disagreement was zero on the hosts and below 2 × 10⁻¹⁵ m on macOS. Replay uses recorded commands and fresh simulator resets. The data include rendered hashes and estimates, so an auditor can check deterministic packet substitution but cannot regenerate the RGB pixels from hashes or authenticate a malicious producer's logs. No human audio or general-purpose visual model was involved.
