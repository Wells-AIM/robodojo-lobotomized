# Semantic identity routing: 0.67 +/- 0.02

This candidate scores 0.67 +/- 0.02 mean progress and 0.507 full success on the
public 300 episodes, using 4,980,009,945,064 charged training FLOPs. The full
real-device count is 4,964,661,270,584. Evaluation uses 11,456,300,000 FLOPs.
It has 83,770 parameters and trains on CPU with four PyTorch threads.

## Method

A width-128 MLP jointly selects a target and open/closed grip. Targets are current
object positions, current places, initial object positions, or a learned continuous
fallback. Inputs retain the current, previous and initial observations and the first
16 cue frames, populated causally. A learned task-conditioned head predicts close
counts from demonstrations. At inference its cap remains for Press; other tasks
may retry. A new close is delayed if the final target is farther than 0.06 + 0.05,
the maximum free-space step plus grab radius. This is a reachability heuristic,
not a guarantee of object contact or a collision-free path.

A shared 11-24-24-1 identity MLP uses initial object attribute, current cue and the
two semantic task indicators. An auxiliary object-only likelihood comes from exact
demonstration target matches on unheld semantic frames. Absent slots have zero
probability; safe dummy choices keep empty, unsupervised rows numerically finite.
During semantic tasks, an unheld object target is rerouted to the identity winner,
preserving current/initial role and the flat policy's grip decision. The distance
gate runs after rerouting. No color-equality or arithmetic solver is supplied.

Only upstream demonstrations are used for training. All added label computations,
model branches, losses and optimizer operations are counted. Task/scoring/counting
code is unmodified. No test-time learning or simulator/expert calls occur in the
submitted policy. Sweep remains a limitation (public score 0.00).

## Validation and unsuccessful experiments

The primary record is seed 0, trained from scratch with --record. A separately
initialized seed 1 scored 0.68 +/- 0.02 publicly using the same 5e12 cap; that
replication used fast counting after real/meta preflight, not a second full count.
After freezing both models, previously unused episode seed 141421 produced
0.70 and 0.68. The corresponding earlier local policies scored 0.59 and 0.57;
paired gains were 0.108334 / 0.111054, exceeding 2SE 0.038796 / 0.038037.
These local policies are not accepted upstream records. See validation.json for
training metadata, per-episode scores and separate training-seed comparisons.

Nine 10%-budget pilot/control runs preceded the final version. Direct identity
logit replacement failed to initiate grasps. Sweep mixtures improved a single task
but failed the aggregate promotion criterion. An earlier routing implementation
scored 0.68 for seed 0 but 0.52 for seed 1: finite -10000 masks let absent slots
win and yielded a negative auxiliary loss. Its failed validation used episode seed
161803, which was not reused as the final test for this correction. Exact masking
and log-softmax likelihood passed actual-source numerical regression tests and
matched-budget pilots for both seeds before the final runs. Both final models
select valid targets on all 3,448 eligible training-demo rows, with no negative CE.

## Data provenance: unresolved checksum mismatch

**Please rerun and resolve this before accepting a leaderboard record.**
The data was generated using unmodified upstream make_data.py; its SHA256 differs
from the repository README:

- Expected: c05ee5b063f5cfdfecede2d725e01bb3237dbb937fcd20d4f51182108ec65c0c
- Actual: deb621cb98b43fce437611a730260737c47f291e3619d9bd1933590633505862

This discrepancy is unresolved. Python 3.12.3, NumPy 2.5.4 and PyTorch 2.10.0+cu130
were used on Linux; training ran on CPU. No data or checkpoints are committed.
Passing check_submission does not establish identical data or official acceptance.

## Reproduce from the repository root

```bash
python make_data.py
python records/2026-12-03_zz_semantic_stable/train.py --record --seed 0
python common/check_submission.py --count records/2026-12-03_zz_semantic_stable
```

Each full run starts from scratch. The budget applies per training run; development
included multiple runs. This submission leaves leaderboard acceptance to maintainer
reruns on the public episodes and their own private seed.
