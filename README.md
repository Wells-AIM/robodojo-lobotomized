# Benchmax Speedrun: RoboDojo Lobotomized

![RoboDojo vs RoboDojo Lobotomized Edition](assets/meme.jpg)

A robot-learning speedrun that runs on a laptop CPU. You train one policy for 12 robot tasks from scripted demonstrations, with a budget of 5e12 training FLOPs. The score is the mean task progress on 300 fixed episodes.

- **Training:** the baseline trains in about 2 minutes on a MacBook CPU.
- **Scoring:** one second.
- **Requirements:** numpy and PyTorch only. No GPU, simulator or download.

| model | data | metric | constraint | hardware | baseline |
|---|---|---|---|---|---|
| one robot policy for all 12 tasks, imitation learning from state observations | 200 scripted demonstrations per task (2,400, 122,715 steps), `make_data.py`, 1 s | mean progress on 300 fixed episodes (25 per task), higher is better | 5e12 training FLOPs (every op) | MacBook CPU, about 2 minutes, or any machine | 0.18 ± 0.02 |

**Not affiliated with RoboDojo.** The task list copies the structure of [RoboDojo](https://arxiv.org/abs/2607.04434) (Chen et al., MMLab@HKU, 2026): 5 dimensions, tasks with names like theirs, and partial progress per episode like their "average score".

The real RoboDojo needs Isaac Sim and an NVIDIA GPU with 16 GB, and its policies read 3 cameras. This edition is lobotomized on purpose:
- a 2D table instead of a 3D scene;
- one gripper instead of two arms;
- 96 numbers instead of camera images;
- numpy instead of a physics engine.

What survives is the part that makes RoboDojo hard: one model has to do memory, precision, long chains of steps and instruction following at the same time. A good score here says nothing about the real benchmark.

## Quick start

    python3 make_data.py      # data/demos.npz, 2 MB, 1 s
    python3 eval.py           # reference scores: a gripper that does nothing, random actions
    python3 train.py          # the baseline: about 2 minutes, prints the score

`make_data.py` writes the same file on every machine: sha256 `c05ee5b063f5cfdfecede2d725e01bb3237dbb937fcd20d4f51182108ec65c0c`. If yours differs, your numpy changed the random numbers; report it in an issue.

## The table

The table is the unit square. The gripper has an x, y position and a grip, open or closed. Every step the policy gives a target x, y and a grip value. The gripper moves at most 0.06 toward the target, and a grip above 0.5 means closed.

- **Picking up:** closing the gripper within 0.05 of an object picks it up.
- **Putting down:** opening the gripper puts the object down. On most tasks it snaps onto a place within 0.04.

The observation is 96 numbers:

| numbers | what |
|---|---|
| 0-2 | gripper x, y, closed |
| 3-42 | 8 objects × (x, y, attribute, shown, held) |
| 43-74 | 8 places × (x, y, attribute, shown) |
| 75-82 | cue (the instruction, or what the robot is shown at the start) |
| 83 | time / episode length |
| 84-95 | task one-hot |

On some tasks the observation is incomplete on purpose:
- Hidden things have "shown" = 0 and position 0.
- On the memory tasks the important fact is visible only at the start.

## The 12 tasks

| dimension | task | steps | what to do | progress |
|---|---|---|---|---|
| generalization | `sort_by_size` | 140 | put 4 objects in a row, smallest on the left | share in the right place |
| generalization | `arrange_largest_number` | 140 | put 4 digit tiles in a row that forms the largest number | share in the right place |
| generalization | `sweep_blocks` | 120 | push 4 blocks into a round zone without picking them up | share in the zone |
| memory | `cover_blocks` | 60 | a ball is shown under one of 3 cups for 10 steps (the gripper is frozen), then hidden; put that cup on the goal. A wrong cup ends the episode | 0.5 right cup picked, 1 on the goal |
| memory | `press_by_number` | 80 | the cue shows 3 of 4 buttons one after another during the first 15 frozen steps; press them in that order | correct presses / 3 |
| memory | `swap_blocks` | 130 | swap two blocks; their starting spots are not marked, one free parking place is | 0.5 per block on the other's spot |
| precision | `deposit_coin` | 50 | release a coin within 0.012 of a slot's center (no snapping) | 1 in, up to 0.5 for near |
| precision | `insert_key` | 60 | carry a key through a gap 0.03 wide in a wall, onto the lock | 0.3 picked, 0.6 past the wall, 1 on the lock |
| long-horizon | `fill_egg_holder` | 210 | put 6 eggs into the 6 cups of a holder | cups filled / 6 |
| long-horizon | `classify_objects` | 210 | put 6 objects of 3 colors into the bin of their color | right bin / 6 |
| open | `pick_by_language` | 50 | the cue names a color; put that block on the target | 1 when there |
| open | `solve_equation` | 50 | the cue shows a and b; put the tile with a + b on the answer place | 1 when there |

All 12 tasks share one policy. The task one-hot in the observation tells it which task it is on.

The scripted expert in `tasks.py` solves 100% of the episodes. It sees the true state, including what the memory tasks hide.

## Leaderboard

| score | success | FLOPs | date | name | who | what changed |
|---|---|---|---|---|---|---|
| 0.18 ± 0.02 | 0.07 | 5.00e12 | 2026-12-01 | [baseline](records/2026-12-01_baseline/) | vukrosic | behavior cloning transformer, 76,440 parameters, one token per object, 2 observations in, 8 moves out, 4 executed |

Baseline scores by dimension:

| dimension | score |
|---|---|
| generalization | 0.07 |
| memory | 0.15 |
| precision | 0.47 |
| long-horizon | 0.18 |
| open | 0.10 |

Three tasks score near 0: `sweep_blocks` 0.00, `swap_blocks` 0.00 and `press_by_number` 0.07.

Trained again and scored on other episodes (seed 7), the baseline gets 0.16 ± 0.02.

The same script with twice the budget (1e13 FLOPs, 3.3 minutes) scores 0.33 ± 0.02, so the budget is far from used up.

Reference scores with no training (`python3 eval.py`):

| policy | score |
|---|---|
| gripper does nothing | 0.00 |
| random actions | 0.01 ± 0.00 |
| the scripted expert | 1.00 |

## Rules

1. **Budget.** At most 5e12 training FLOPs. Every op counts ([common/flops.py](common/flops.py), counter `all-ops-v1`, the same as the training-law-finder speedrun tracks).
   - **Fast count:** `train.py` counts one full training step (forward, backward, optimizer step) on the `meta` device, then runs budget / step FLOPs steps.
   - **Full count:** `train.py --record` also counts every step on the machine that trains. If the full count differs from the fast count by more than 1%, the full count is the score.
   - **What is free:** loading, scaling and cutting the demonstrations into windows is not counted. Everything that trains on them is.
2. **Score.** For each episode, take the highest progress over its steps (0 to 1). The score is the mean over the 300 episodes: 25 per task, seeds 100000 to 100024, so every task counts the same.
   - `success` is the share of episodes that reach progress 1.
   - The scores per dimension and per task are reported but not scored.
   - Your policy is an object with `reset(n)` and `act(obs) -> actions`. `obs` is a (300, n, 96) tensor of every step since the previous call. The result is a (300, k, 3) tensor of the next k ≥ 1 actions, all executed before the next call.
   - Use `eval.py`, `tasks.py` and `common/` as they are.
3. **Evaluation cost.** At most 1e13 FLOPs for all 300 episodes, counted by `eval.py`. The baseline uses 4.1e10.
4. **Data.** Train only on `data/demos.npz` from `make_data.py`. Any windows, any number of passes and any augmentation computed from it are allowed. The environments are not used in training: no rollouts, no reinforcement learning, no extra demonstrations from the expert.
5. **Anything else is free:**
   - model size and architecture: MLP, transformer, recurrent, diffusion, flow matching, discrete actions;
   - how much history goes in, action chunking, the training objective, the optimizer, batch size and precision.
6. **New record.** A record must beat the current one by more than 2 standard errors of the paired difference, episode by episode (`common/stats.py`). A smaller gain is a tie. A maintainer reruns each new record twice before it goes on the board: once on the public episodes and once on a private seed.

## Fair play

`common/check_submission.py` checks what it can automatically:

1. **Every op counts.** This blocks, for example, a lookup done in numpy, which a PyTorch count would charge 0 FLOPs.
2. **Records are counted on a real device.** This blocks code that does less work while the meta-device count runs.
3. **No environments or expert in `train.py`.** It may not import `tasks`, `Env` or `Expert`. This blocks collecting extra demonstrations or planning with the true state.
4. **The policy never reads the evaluation seeds or the private-seed setting.** This blocks tuning to the 300 public episodes.
5. **No weight updates during evaluation, and no outside weights or data.**

## Submitting

Put your run in `records/<date>_<name>/` with:
- `README.md`: what changed and why;
- `submission.json`;
- `train.py`;
- `train.log` from `train.py --record`;
- `per_item.json`.

Then run:

    python3 common/check_submission.py records/<date>_<name>
    python3 common/check_submission.py --count records/<date>_<name>

and open a pull request.

## Ideas

- **Memory.** The baseline sees only 2 steps back, so `cover_blocks`, `press_by_number` and `swap_blocks` are mostly luck. A GRU or a longer history could fix that.
- **Pushing.** `sweep_blocks` scores 0. Pushing is a different motion from pick-and-place, and the policy averages the two.
- **FLOP efficiency.** The score almost doubles from 5e12 to 1e13 FLOPs. A better optimizer, learning rate or architecture should get much of that gain inside the budget.
- **Multimodal actions.** Diffusion or discrete action heads.

## Citation

The tasks are modeled on:

    @article{chen2026robodojo,
      title  = {RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies},
      author = {Chen, Tianxing and others},
      journal= {arXiv preprint arXiv:2607.04434},
      year   = {2026}
    }

Code: MIT.
