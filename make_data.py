"""Write the training demonstrations: data/demos.npz, about 10 s, no download.

The scripted expert (tasks.Expert) solves each task from seeds 0 ... N_DEMOS - 1 (the evaluation uses seeds from
100000). A demonstration ends one step after the episode reaches progress 1; the rare one that never gets there
is dropped. The file is the same on every machine; the script prints its sha256.

    obs          (N, 96) float32   observation before each action
    action       (N, 3)  float32   the expert's action: target x, y, grip
    episode_ends (D,)    int64     end index of each demonstration (as in Diffusion Policy's data)
    task         (D,)    int64     task index of each demonstration (tasks.TASKS order)
"""
import hashlib
import os
import time

import numpy as np

import tasks as T

N_DEMOS = 200  # per task
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "demos.npz")


def demos(task, seeds):
    env = T.Env(task, seeds)
    ex = T.Expert(env, seeds)
    obs, act = [], []
    end = np.full(len(seeds), -1)
    for t in range(task.T):
        o, a = env.obs(), ex.act()
        obs.append(o)
        act.append(a.astype(np.float32))
        p = env.step(a)
        end[(p >= 1) & (end < 0)] = t + 1
    obs, act = np.stack(obs, 1), np.stack(act, 1)  # (E, T, ...)
    keep = np.flatnonzero(end > 0)
    return [(obs[i, :end[i]], act[i, :end[i]]) for i in keep], len(seeds) - len(keep)


def main():
    t0 = time.time()
    O, A, ends, task_of, n = [], [], [], [], 0
    for task in T.TASKS:
        ds, dropped = demos(task, np.arange(N_DEMOS))
        for o, a in ds:
            O.append(o)
            A.append(a)
            n += len(o)
            ends.append(n)
            task_of.append(task.idx)
        print(f"{task.name:24s} {len(ds)} demos, {sum(len(o) for o, _ in ds):,} steps, dropped {dropped}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, obs=np.concatenate(O), action=np.concatenate(A), episode_ends=np.array(ends),
                        task=np.array(task_of))
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    print(f"wrote {OUT}: {n:,} steps, {os.path.getsize(OUT) / 1e6:.1f} MB, sha256 {h[:16]}, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
