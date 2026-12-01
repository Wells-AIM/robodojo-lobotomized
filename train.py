"""Baseline: one behavior cloning policy for all 12 tasks, trained until the FLOP budget is used, then scored on the
300 fixed evaluation episodes.

    python3 train.py                  # from the repository root
    python3 train.py --budget 5e11    # shorter run, not a record
    python3 train.py --record         # record run: also counts every op of every step on this device

FLOPs: one step is counted on the meta device before training (common/flops.py, every op charged, cached).

Model (behavior cloning): a small transformer with one token per thing on the table (the gripper, 8 objects,
8 places, the task) reads the last 2 observations and predicts the next 8 gripper moves (x, y, at most 0.06 long)
and grips; at test time it executes 4 of them (targets = gripper + the moves added up), then looks again (action
chunking, as in Diffusion Policy). Width 64, 2 layers, 4 heads, MSE loss. Inputs and moves are scaled to [-1, 1]
per number (min and max over the demonstrations). Adam, constant learning rate, then a linear cooldown to 0 over
the last 30% of steps. It sees only 2 steps back, so the memory tasks are mostly left to you.
"""
import argparse
import contextlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRACK = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(TRACK, "eval.py")):  # a copy in records/<run>/ finds the repository root
    TRACK = os.path.dirname(TRACK)
sys.path[:0] = [TRACK, os.path.join(TRACK, "common")]  # eval, flops
import eval as ev  # noqa: E402
import flops  # noqa: E402

BUDGET = 5e12  # the speedrun budget, in FLOPs (README.md)
N_OBS, HORIZON, N_ACT = 2, 8, 4  # observations in, actions predicted, actions executed
OBS_DIM, ACT_DIM = 96, 3
IN_DIM = OBS_DIM + 32  # + every object and place position relative to the gripper
STEP = 0.06  # the farthest the gripper moves in one step (tasks.STEP)
WIDTH, LAYERS = 64, 2  # token width, transformer layers
BATCH = 128
LR, COOLDOWN = 1e-3, 0.3


class Block(nn.Module):
    """Pre-norm transformer layer, written with plain ops so every op is counted."""
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.Mish(), nn.Linear(2 * d, d))

    def forward(self, x):  # (B, L, d)
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        att = torch.softmax(q @ k.transpose(-1, -2) / (d // self.h) ** 0.5, -1)
        x = x + self.out((att @ v).transpose(1, 2).reshape(B, L, d))
        return x + self.ff(self.n2(x))


class Net(nn.Module):
    """One token per thing on the table: the gripper, 8 objects, 8 places, and one for the task (one-hot, cue,
    time). Each token sees its numbers at the last N_OBS steps. 2 transformer layers; the gripper and task
    tokens are read out into the next HORIZON moves."""
    def __init__(self, d=WIDTH, layers=LAYERS, heads=4):
        super().__init__()
        self.grip = nn.Linear(N_OBS * 3, d)
        self.obj = nn.Linear(N_OBS * 7, d)
        self.place = nn.Linear(N_OBS * 6, d)
        self.task = nn.Linear(N_OBS * 21, d)
        self.slot = nn.Parameter(torch.randn(18, d) * 0.02)  # which token: slot numbers can matter
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(2 * d)
        self.head = nn.Linear(2 * d, HORIZON * ACT_DIM)

    def forward(self, obs):  # (B, N_OBS, IN_DIM) scaled -> (B, HORIZON, ACT_DIM) scaled
        B = obs.shape[0]
        o = obs.transpose(1, 2)  # (B, IN_DIM, N_OBS): each number with its history
        objs = torch.cat([o[:, 3:43].reshape(B, 8, 5, N_OBS), o[:, 96:112].reshape(B, 8, 2, N_OBS)], 2)
        places = torch.cat([o[:, 43:75].reshape(B, 8, 4, N_OBS), o[:, 112:128].reshape(B, 8, 2, N_OBS)], 2)
        x = torch.cat([self.grip(o[:, 0:3].reshape(B, 1, -1)), self.obj(objs.reshape(B, 8, -1)),
                       self.place(places.reshape(B, 8, -1)), self.task(o[:, 75:96].reshape(B, 1, -1))], 1)
        x = x + self.slot
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(torch.cat([x[:, 0], x[:, -1]], -1))).view(-1, HORIZON, ACT_DIM)


def build():
    model = Net()
    return model, [torch.optim.Adam(model.parameters(), lr=LR)]


def train_step(model, opts, obs, act):
    loss = F.mse_loss(model(obs), act)
    loss.backward()
    for o in opts:
        o.step()
    model.zero_grad(set_to_none=True)
    return loss.detach()


def make_inputs():  # the arguments of train_step after model and optimizers, for the FLOP count
    return torch.zeros(BATCH, N_OBS, IN_DIM), torch.zeros(BATCH, HORIZON, ACT_DIM)


def features(obs):
    """Observation (..., 96) -> (..., 128): the observation, then the x, y of the 8 objects and the 8 places
    minus the gripper's x, y. Works on numpy arrays and tensors."""
    cat = np.concatenate if isinstance(obs, np.ndarray) else torch.cat
    g = obs[..., None, 0:2]
    objs = obs[..., 3:43].reshape(*obs.shape[:-1], 8, 5)[..., :2] - g
    places = obs[..., 43:75].reshape(*obs.shape[:-1], 8, 4)[..., :2] - g
    return cat([obs, objs.reshape(*obs.shape[:-1], 16), places.reshape(*obs.shape[:-1], 16)], -1)


def moves(obs, act):
    """The expert's actions of one demo as gripper moves: x, y = where the gripper went in that step minus where
    it was (at most STEP long), grip unchanged. The policy adds them up to get targets."""
    g = obs[:, 0:2]
    nxt = np.concatenate([g[1:], g[-1:]])
    d = act[-1, :2] - g[-1]  # last step: the move toward the last target
    nxt[-1] = g[-1] + d * min(1, STEP / max(np.hypot(*d), 1e-12))
    return np.concatenate([nxt - g, act[:, 2:]], 1)


def load_windows():
    """Every step t of every demo gives one example: observations t-1, t and moves t-1 ... t+6, padded at
    the ends of each demo by repeating its first or last step (Diffusion Policy's sampler). Scaled to [-1, 1]."""
    d = np.load(os.path.join(TRACK, "data", "demos.npz"))
    obs, act, ends = d["obs"], d["action"], d["episode_ends"]
    xs, ys, start = [], [], 0
    for end in ends:
        t = np.arange(start, end)
        oi = np.clip(t[:, None] + np.arange(-N_OBS + 1, 1), start, end - 1)
        ai = np.clip(t[:, None] + np.arange(-N_OBS + 1, HORIZON - N_OBS + 1), start, end - 1) - start
        xs.append(features(obs[oi]))
        ys.append(moves(obs[start:end], act[start:end])[ai])
        start = end
    x, y = np.concatenate(xs), np.concatenate(ys)
    lo_o, hi_o, lo_a, hi_a = x.min((0, 1)), x.max((0, 1)), y.min((0, 1)), y.max((0, 1))
    hi_o = np.where(hi_o > lo_o, hi_o, lo_o + 1)  # numbers that never change (unused slots) stay at -1
    x = (x - lo_o) / (hi_o - lo_o) * 2 - 1
    y = (y - lo_a) / (hi_a - lo_a) * 2 - 1
    scale = dict(lo_o=lo_o, hi_o=hi_o, lo_a=lo_a, hi_a=hi_a)
    return torch.from_numpy(x).float(), torch.from_numpy(y).float(), {k: torch.from_numpy(v).float() for k, v in scale.items()}


class Policy:
    """What eval.py runs: keeps the last N_OBS observations, returns N_ACT targets (the gripper plus the
    predicted moves, added up)."""
    def __init__(self, model, scale):
        self.model, self.s = model, scale

    def reset(self, n):
        self.hist = None

    def act(self, obs):
        o = (features(obs) - self.s["lo_o"]) / (self.s["hi_o"] - self.s["lo_o"]) * 2 - 1  # steps since last call
        if self.hist is None:  # start of the episode: repeat the first observation, as the training windows do
            self.hist = o[:, :1].repeat(1, N_OBS, 1)
        self.hist = torch.cat([self.hist, o], 1)[:, -N_OBS:]
        m = self.model(self.hist)[:, N_OBS - 1:N_OBS - 1 + N_ACT]
        m = (m + 1) / 2 * (self.s["hi_a"] - self.s["lo_a"]) + self.s["lo_a"]
        xy = obs[:, -1:, 0:2] + m[..., :2].cumsum(1)
        return torch.cat([xy, m[..., 2:]], -1)


def peak_rss_mb():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 1e6 if sys.platform == "darwin" else r / 1e3)  # bytes on macOS, KB on Linux


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--full-count", action="store_true",
                    help="also count every op of every step on this device; needed only for entries with FFT, "
                         "decompositions, sorts, scans or scatters")
    ap.add_argument("--record", action="store_true", help="record run: the same as --full-count")
    args = ap.parse_args()
    full = args.full_count or args.record
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = "cpu"  # a small MLP runs fastest on the cpu
    torch.manual_seed(0)
    model, opts = build()
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    n_params = sum(p.numel() for p in model.parameters())
    x, y, scale = load_windows()
    print(f"device {device}, params {n_params:,}, budget {args.budget:.3g} FLOPs, examples {len(x):,}")

    t = time.time()
    step_flops, rep = flops.fast_count_inputs(build, train_step, make_inputs, key=flops.code_key(sys.modules[__name__]),
                                              cache=os.path.join(TRACK, "out", "flops_cache.json"))
    n_steps = int(args.budget // step_flops)
    print(f"FLOPs per step {step_flops:.4g} (fast count, {time.time() - t:.2f}s), steps {n_steps}, "
          f"epochs {n_steps * BATCH / len(x):.1f}")
    print("top ops " + json.dumps(rep["top_ops"]))
    if rep["nonstandard"] and not full:
        print(f"WARNING: non-standard ops {sorted(rep['nonstandard'])}: run with --full-count to see your real budget")
    elif not rep["nonstandard"]:
        print("standard ops, fast count is exact")

    meter = flops.Meter() if full else None
    g = torch.Generator().manual_seed(0)
    t0 = time.time()
    for i in range(n_steps):
        lr_scale = min(1.0, (1 - i / n_steps) / COOLDOWN)
        for o in opts:
            for gr in o.param_groups:
                gr["lr"] = gr["base_lr"] * lr_scale
        idx = torch.randint(0, len(x), (BATCH,), generator=g)
        xb, yb = x[idx], y[idx]
        with meter.step() if meter else contextlib.nullcontext():
            loss = train_step(model, opts, xb, yb)
        if i % 2000 == 0 or i == n_steps - 1:
            print(f"step {i}/{n_steps} loss {loss.item():.5f} flops {(i + 1) * step_flops:.4g} "
                  f"time {time.time() - t0:.0f}s", flush=True)
    train_time = time.time() - t0
    used = n_steps * step_flops
    counted = dict(flops=float(f"{used:.6g}"), counter=flops.COUNTER)
    if meter:
        diff = meter.total / used - 1
        print(f"full count {meter.total:.4g} ({diff:+.2%} vs fast) " + json.dumps(meter.report()))
        if abs(diff) > 0.01:  # README: past 1% the full count is the score
            used = meter.total
        counted.update(flops=float(f"{used:.6g}"), full_count=float(f"{meter.total:.6g}"))
    assert used <= args.budget * 1.0001, f"{used:.4g} FLOPs, over the budget {args.budget:.3g}"

    model.eval()
    score = ev.score(Policy(model, scale))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "per_item.json"), "w") as f:
        json.dump(score.pop("per_item"), f, separators=(",", ":"))
    result = dict(**score, version=ev.TRACK["version"], **counted, budget=args.budget, steps=n_steps,
                  params=n_params, device=device, train_seconds=round(train_time, 1), peak_rss_mb=peak_rss_mb())
    print("result " + json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
