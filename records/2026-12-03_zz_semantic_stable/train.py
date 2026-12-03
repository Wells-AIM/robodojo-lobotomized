"""Stable demonstration-supervised identity routing with the original flat policy.
The identity head assigns zero probability to absent object slots using exact
masking. Empty observation rows admit dummy choices so normalization stays finite.
Auxiliary supervision measures the log probability of the demonstrated valid
object set; ineligible rows accept all valid choices before zero weighting.
The original flat objective, optimizer, data, and routing/grip policy are retained.
Every added forward and auxiliary-loss operation remains inside the FLOP count.
"""
import argparse
import contextlib
import json
import os
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TRACK = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(TRACK, 'eval.py')):
    TRACK = os.path.dirname(TRACK)
sys.path[:0] = [TRACK, os.path.join(TRACK, 'common')]
import eval as ev
import flops

BUDGET = 5e12
BATCH = 128
WIDTH = 128
LR = 1e-3
INPUT = 416


def candidates(x):
    current, initial = x[:, :96], x[:, 192:288]
    return torch.cat([current[:, 3:43].reshape(-1, 8, 5)[:, :, :2],
                      current[:, 43:75].reshape(-1, 8, 4)[:, :, :2],
                      initial[:, 3:43].reshape(-1, 8, 5)[:, :, :2]], 1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.quota = nn.Linear(12, 9)
        self.layers = nn.Sequential(nn.Linear(INPUT + 48, WIDTH), nn.SiLU(),
                                    nn.Linear(WIDTH, WIDTH), nn.SiLU(),
                                    nn.Linear(WIDTH, 52))
        self.identity_matcher = nn.Sequential(
            nn.Linear(11, 24), nn.SiLU(),
            nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, x):
        rel = candidates(x) - x[:, None, :2]
        y = self.layers(torch.cat([x * 2 - 1, rel.flatten(1)], 1))
        # Shared attribute/cue scoring learns identity without position or slot IDs.
        initial_objects = x[:, 195:235].reshape(-1, 8, 5)
        context = torch.cat([x[:, 75:83] * 2 - 1, x[:, 94:96]], -1)
        features = torch.cat([initial_objects[:, :, 2:3] * 2 - 1,
                              context[:, None].expand(-1, 8, -1)], -1)
        identity = self.identity_matcher(features).squeeze(-1)
        visible = initial_objects[:, :, 3] > .5
        # Exclude absent slots exactly. Empty rows use harmless dummy choices,
        # keeping the probability normalization finite on every counted row.
        valid = visible | ~visible.any(-1, keepdim=True)
        identity = identity.masked_fill(~valid, -torch.inf)
        return y[:, :50], y[:, 50:], self.quota(x[:, 84:96]), identity


def build():
    model = Net()
    return model, [torch.optim.Adam(model.parameters(), lr=LR)]


def train_step(model, opts, x, action):
    logits, xy, quota, identity = model(x)
    points = candidates(x)
    distance = (points - action[:, None, :2]).square().sum(-1)
    matched = distance < 1e-8
    fallback = ~matched.any(-1, keepdim=True)
    matched = torch.cat([matched, fallback], 1)
    closed = action[:, 2:3] > 0.5
    correct = torch.cat([matched & ~closed, matched & closed], 1)
    # Several observed points may coincide. All matching target/grip labels are valid.
    ce = torch.logsumexp(logits, -1) - torch.logsumexp(logits.masked_fill(~correct, -1e4), -1)
    reg = (xy - action[:, :2]).square().sum(-1)
    loss = ce.mean() + 10 * (reg * fallback[:, 0]).mean() + F.cross_entropy(quota, action[:, 3].long())
    # Reuse exact demo-target matches already calculated for the original loss.
    # Multiple coincident object slots remain valid labels; no new data is read.
    visible = x[:, 195:235].reshape(-1, 8, 5)[:, :, 3] > .5
    object_matched = (matched[:, :8] | matched[:, 16:24]) & visible
    semantic = x[:, 94:96].sum(-1) > .5
    no_held = ~(x[:, 3:43].reshape(-1, 8, 5)[:, :, 4] > .5).any(-1)
    eligible = semantic & no_held & object_matched.any(-1)
    # Ineligible rows accept the whole valid distribution, so their
    # auxiliary value and gradients remain finite before the zero weight.
    safe_correct = object_matched | ~eligible[:, None]
    logp = F.log_softmax(identity, -1)
    object_ce = -torch.logsumexp(logp.masked_fill(~safe_correct, -torch.inf), -1)
    # Full-batch work and normalization keep both branches in the FLOP count.
    loss = loss + (object_ce * eligible).mean()
    loss.backward()
    for opt in opts:
        opt.step()
    model.zero_grad(set_to_none=True)
    return loss.detach()


def make_inputs():
    return torch.zeros(BATCH, INPUT), torch.zeros(BATCH, 4)


def load_windows():
    data = np.load(os.path.join(TRACK, 'data', 'demos.npz'))
    obs, actions = data['obs'], data['action']
    xs, ys, start = [], [], 0
    preparation = flops.Meter()
    for end in data['episode_ends']:
        o = obs[start:end]
        n = len(o)
        prev = o[np.maximum(np.arange(n)-1, 0)]
        initial = np.repeat(o[:1], n, 0)
        cue = np.zeros((n, 16, 8), dtype=np.float32)
        for j in range(min(n, 16)):
            cue[j:, j] = o[j, 75:83]
        xs.append(np.concatenate([o, prev, initial, cue.reshape(n, -1)], 1))
        # Computing the additional supervised label is charged, not treated as free preprocessing.
        with preparation.step():
            closed = torch.from_numpy(actions[start:end, 2]) > 0.5
            prior = torch.cat([torch.zeros(1, dtype=torch.bool), closed[:-1]])
            count = (closed & ~prior).sum()
            labels = torch.full((n, 1), count.item(), dtype=torch.float32)
        assert count.item() < 9
        ys.append(np.concatenate([actions[start:end], labels.numpy()], 1))
        start = end
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys)), preparation.total


class Policy:
    def __init__(self, model):
        self.model = model

    def reset(self, n):
        self.initial = None
        self.previous = None
        self.cues = torch.zeros(n, 16, 8)
        self.t = 0
        self.closes = torch.zeros(n, dtype=torch.long)

    def act(self, obs):
        for j in range(obs.shape[1]):
            current = obs[:, j]
            if self.initial is None:
                self.initial = current.clone()
                self.previous = current.clone()
            self.closes = self.closes + ((current[:, 2] > 0.5) & (self.previous[:, 2] <= 0.5)).long()
            if self.t < 16:
                self.cues[:, self.t] = current[:, 75:83]
            x = torch.cat([current, self.previous, self.initial, self.cues.flatten(1)], 1)
            self.previous = current.clone()
            self.t += 1
        logits, direct, quota, identity = self.model(x)
        choice = logits.argmax(-1)
        points = torch.cat([candidates(x), direct[:, None]], 1)
        target_index = choice % 25
        current_object = target_index < 8
        initial_object = (target_index >= 16) & (target_index < 24)
        semantic = x[:, 94:96].sum(-1) > .5
        no_held = ~(current[:, 3:43].reshape(-1, 8, 5)[:, :, 4] > .5).any(-1)
        route = semantic & no_held & (current_object | initial_object)
        chosen_object = identity.argmax(-1)
        routed_index = torch.where(initial_object, chosen_object + 16, chosen_object)
        target_index = torch.where(route, routed_index, target_index)
        # Preserve the flat policy's current/initial role and original grip choice.
        # The downstream distance gate now sees the final routed coordinate.
        idx = target_index[:, None, None].expand(-1, 1, 2)
        xy = points.gather(1, idx)
        # Keep the learned Press cap to prevent the benchmark's post-completion fourth press.
        is_press = current[:, 88] > 0.5
        allow_close = (~is_press) | (current[:, 2] > 0.5) | (self.closes < quota.argmax(-1))
        grip = ((choice >= 25) & allow_close).to(x.dtype)[:, None, None]
        # Only initiate closure if the chosen target can reach the grab radius this step.
        too_far = (xy[:, 0] - current[:, :2]).square().sum(-1) > (0.06 + 0.05) ** 2
        delay = (current[:, 2] <= 0.5) & too_far
        grip = torch.where(delay[:, None, None], torch.zeros_like(grip), grip)
        return torch.cat([xy, grip], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=float, default=BUDGET)
    ap.add_argument('--record', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model, opts = build()
    x, y, preparation_flops = load_windows()
    step_flops, rep = flops.fast_count_inputs(build, train_step, make_inputs,
                         key=flops.code_key(sys.modules[__name__]),
                         cache=os.path.join(TRACK, 'out', 'flops_cache.json'))
    # Leave a small margin for real/meta differences and sample indexing.
    n_steps = int(args.budget // (step_flops * 1.005))
    print(f'params {sum(p.numel() for p in model.parameters())}, step_flops {step_flops}, steps {n_steps}', flush=True)
    print('top ops ' + json.dumps(rep['top_ops']), flush=True)
    meter = flops.Meter() if args.record else None
    generator = torch.Generator().manual_seed(args.seed)
    t0 = time.time()
    for i in range(n_steps):
        for opt in opts:
            for group in opt.param_groups:
                group['lr'] = LR * min(1., (1-i/n_steps)/0.3)
        with meter.step() if meter else contextlib.nullcontext():
            idx = torch.randint(len(x), (BATCH,), generator=generator)
            loss = train_step(model, opts, x[idx], y[idx])
        if i % 2000 == 0 or i == n_steps-1:
            print(f'step {i}/{n_steps} loss {loss.item():.5f} time {time.time()-t0:.1f}s', flush=True)
    seconds = time.time()-t0
    # Indexing is explicitly counted during recorded training.
    fast_total = preparation_flops + n_steps * (step_flops + BATCH * (INPUT + 4) + BATCH)
    used = max(fast_total, preparation_flops + (meter.total if meter else 0))
    assert used <= args.budget, (used, args.budget)
    if meter:
        print(f'full count {meter.total:.8g} fast {fast_total:.8g}', flush=True)
    out = os.path.dirname(os.path.abspath(__file__))
    model.eval()
    os.makedirs(os.path.join(TRACK, 'out', 'checkpoints'), exist_ok=True)
    torch.save(dict(state=model.state_dict(), seed=args.seed), os.path.join(TRACK, 'out', 'checkpoints', os.path.basename(out)+'.pt'))
    result = ev.score(Policy(model))
    with open(os.path.join(out,'per_item.json'),'w') as f:
        json.dump(result.pop('per_item'), f, separators=(',',':'))
    result.update(version=ev.TRACK['version'], flops=used, counter=flops.COUNTER,
                  budget=args.budget, steps=n_steps, params=sum(p.numel() for p in model.parameters()),
                  device='cpu', train_seconds=round(seconds,1), train_seed=args.seed)
    if meter:
        result['full_count'] = meter.total + preparation_flops
        result['preparation_flops'] = preparation_flops
    print('result ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
