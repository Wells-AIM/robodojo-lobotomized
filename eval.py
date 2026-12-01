"""Score a policy on all 12 tasks: 25 fixed episodes per task, 300 in all. Higher is better.

    per episode   max over its steps of the task's progress (0 to 1, milestones as in RoboDojo's average score)
    score         mean over the 300 episodes (every task counts the same: 25 episodes each)
    success       share of episodes that reach progress 1
    per dimension mean over the tasks of each of RoboDojo's 5 dimensions (reported, not scored)

Task k uses episode seeds 100000 ... 100024 (tasks.Env mixes the task index into the seed).
The standard error is bootstrapped over the 300 episodes (common/stats.py).

A policy is an object with
    reset(n)          called once before the episodes start (all 300 run side by side)
    act(obs) -> a     obs: float32 tensor (300, n, 96), the observations of every step since the previous call
                      (n = 1 at the start); a: tensor (300, k, 3), the next k >= 1 actions, all executed before
                      act is called again. Rows 25 t ... 25 t + 24 are task t (tasks.TASKS order). A task whose
                      episodes are over keeps returning its last observation; its actions are ignored.

    python3 eval.py             # reference scores: a gripper that does nothing, random actions
    python3 eval.py --seed 7    # the same on other episodes (a maintainer's private rerun uses a secret seed)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "common")]
import flops  # noqa: E402
import stats  # noqa: E402
import tasks as T  # noqa: E402

TRACK = json.load(open(os.path.join(HERE, "track.json")))
SEED0 = 100000
PER_TASK = TRACK["eval_items"] // T.N_TASKS  # 25
EVAL_BUDGET = TRACK["eval_budget"]
PRIVATE_ENV = "ROBODOJO_EVAL_SEED"  # set only by a maintainer for the private rerun
MAX_T = max(t.T for t in T.TASKS)


@torch.no_grad()
def episode_scores(policy, seed0=SEED0, meter=None):
    """Per-episode score, float64 (300,), in tasks.TASKS order."""
    seeds = np.arange(seed0, seed0 + PER_TASK)
    envs = [T.Env(task, seeds) for task in T.TASKS]
    n = PER_TASK * len(envs)
    obs = np.concatenate([e.obs() for e in envs])
    policy.reset(n)
    t, seen = 0, [obs.copy()]
    while t < MAX_T:
        x = torch.from_numpy(np.stack(seen, 1))
        if meter is not None:
            with meter.step():
                a = policy.act(x)
        else:
            a = policy.act(x)
        a = a.detach().cpu().double().numpy()
        assert a.ndim == 3 and a.shape[0] == n and a.shape[2] == T.ACT_DIM and a.shape[1] >= 1, a.shape
        seen = []
        for k in range(a.shape[1]):
            if t >= MAX_T:
                break
            for j, e in enumerate(envs):
                if t < e.task.T:
                    rows = slice(j * PER_TASK, (j + 1) * PER_TASK)
                    e.step(a[rows, k])
                    obs[rows] = e.obs()
            seen.append(obs.copy())
            t += 1
    return np.concatenate([e.best for e in envs])


def by_task(item):
    v = np.asarray(item).reshape(T.N_TASKS, PER_TASK).mean(1)
    tasks = {t.name: round(float(s), 3) for t, s in zip(T.TASKS, v)}
    dims = {d: round(float(np.mean([s for t, s in zip(T.TASKS, v) if t.dim == d])), 3) for d in T.DIMENSIONS}
    return tasks, dims


def score(policy):
    """The track's score: score (mean per-episode score), score_se, the text "0.31 ± 0.02" at the track's
    decimals, success, per-dimension and per-task means, eval_flops, eval_seed and per_item (4 decimals)."""
    private = os.environ.get(PRIVATE_ENV)
    seed0 = int(private) if private else SEED0
    meter = flops.Meter()
    t = time.time()
    item = episode_scores(policy, seed0, meter)
    if meter.total > EVAL_BUDGET:
        print(f"WARNING: evaluation used {meter.total:.4g} FLOPs, over the cap {EVAL_BUDGET:.3g}: not a valid record")
    se = stats.se_of_mean(item)
    d = TRACK.get("decimals", stats.decimals(se))
    tasks, dims = by_task(item)
    return dict(score=round(float(item.mean()), d), score_se=round(se, d), score_text=stats.fmt(item.mean(), se, d),
                success=round(float((item >= 1).mean()), 3), dimensions=dims, tasks=tasks,
                eval_flops=float(f"{meter.total:.6g}"), eval_seed="private" if private else "public",
                eval_seconds=round(time.time() - t, 1), per_item=[round(float(x), 4) for x in item])


class Still:
    """Reference: the gripper stays where it starts, open."""
    def reset(self, n):
        pass

    def act(self, obs):
        a = torch.zeros(obs.shape[0], 1, 3)
        a[:, 0, :2] = obs[:, -1, :2]
        return a


class Random:
    """Reference: a random target and a random grip every step."""
    def reset(self, n):
        self.g = torch.Generator().manual_seed(0)

    def act(self, obs):
        return torch.rand(obs.shape[0], 1, 3, generator=self.g)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, help="start the episodes at this seed instead of 100000")
    args = ap.parse_args()
    if args.seed is not None:
        os.environ[PRIVATE_ENV] = str(args.seed)
    for name, p in (("gripper does nothing", Still()), ("random actions", Random())):
        r = score(p)
        print(f"{name}: score {r['score_text']}, success {r['success']}, eval {r['eval_seconds']}s")
        print("  dimensions " + json.dumps(r["dimensions"]))
        print("  tasks " + json.dumps(r["tasks"]))
