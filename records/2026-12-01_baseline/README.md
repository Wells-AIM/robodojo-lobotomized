# Baseline: 0.18 ± 0.02

One behavior cloning policy for all 12 tasks: a transformer with width 64, 2 layers, 4 heads and 76,440 parameters.
It has one token each for the gripper, the 8 objects, the 8 places and the task.

- **Input:** the last 2 observations. The positions of the objects and places relative to the gripper are added as extra input numbers.
- **Output:** the next 8 gripper moves and grips. The policy executes 4 of them, then looks again.
- **Training:** MSE loss, Adam at lr 1e-3, batch 128, a 30% linear cooldown, 5,009 steps.
- **Budget:** 5e12 FLOPs, of which the full count is 4.97e12.
- **Time and memory:** 129 s on a MacBook CPU, peak memory 831 MB.

| dimension | score |
|---|---|
| generalization | 0.07 |
| memory | 0.15 |
| precision | 0.47 |
| long-horizon | 0.18 |
| open | 0.10 |

Three tasks score near 0: `sweep_blocks` 0.00, `swap_blocks` 0.00 and `press_by_number` 0.07.

    python3 make_data.py && python3 records/2026-12-01_baseline/train.py --record
