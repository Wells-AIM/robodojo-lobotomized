"""The 12 tasks of Benchmax Speedrun: RoboDojo Lobotomized: one gripper on a 2D table, numpy only, no physics engine.

Every task runs as a batch of episodes (one per seed) that move together, so a whole evaluation of all 12 tasks
takes about a second on a laptop CPU.

The table is the unit square. Each step the policy gives an action of 3 numbers:
    x, y     target for the gripper; it moves straight toward it, at most STEP per step
    grip     > 0.5 closes the gripper. Closing next to an object (within GRAB) picks it up; opening puts it down.
             On press tasks closing presses the nearest button.

Observation: OBS_DIM = 96 numbers, the same layout in every task
    [0:3]     gripper x, y, closed
    [3:43]    8 object slots x (x, y, attr, shown, held); attr is the object's color, size or digit in [0, 1];
              a hidden or missing object is all zeros
    [43:75]   8 places x (x, y, attr, shown): targets, bins, buttons, zones
    [75:83]   cue: the instruction (which color, which numbers, which button to remember); zeros if none
    [83]      time, step / episode length
    [84:96]   task one-hot (the order of TASKS)

Each task gives a progress in [0, 1] every step (milestones, as in RoboDojo's average score); an episode's score is
its max progress. `expert` is the scripted demonstrator that made the training data: it sees the true state,
including what is hidden from the policy.
"""
import numpy as np

K, S, CUE = 8, 8, 8          # object slots, place slots, cue numbers
STEP = 0.06                  # max gripper move per step
GRAB = 0.05                  # grab / press radius
SNAP = 0.04                  # a released object within this of a place snaps onto it (not in precision tasks)
PUSH = 0.05                  # gripper + block radius when pushing (sweep_blocks)


def place(rng, n, taken=(), mind=0.13, lo=0.08, hi=0.92):
    """n random points in [lo, hi]^2, at least mind from each other and from `taken`."""
    pts = list(taken)
    out = []
    while len(out) < n:
        p = rng.uniform(lo, hi, 2)
        if all(np.hypot(*(p - q)) >= mind for q in pts):
            pts.append(p)
            out.append(p)
    return np.array(out).reshape(n, 2)


class Task:
    name, dim, T, freeze, snap, push = "", "", 100, 0, True, False

    def layout(self, rng):
        """Returns dict(obj, attr, slot, sattr, cue, pickable=None, ...truth); called once per episode."""
        raise NotImplementedError

    def plan(self, env, i, rng):
        """Expert plan for episode i: a list of ("pick", obj, [waypoints]) and ("press", xy) items."""
        return []

    def visible(self, env):
        return env.exists

    def cue_now(self, env):
        return env.cue

    def block(self, env, old, new):
        return new

    def on_grab(self, env, i, j):
        return True  # False refuses the grab

    def on_release(self, env, i, j):
        pass

    def progress(self, env):
        raise NotImplementedError


def near(a, b, r):
    return np.hypot(*np.moveaxis(a - b, -1, 0)) < r


class Sort(Task):
    """Put 4 objects into a row of 4 places in order of their attr (sort_by_size: smallest on the left;
    arrange_largest_number: digits that form the largest number, largest digit on the left)."""
    dim, T = "generalization", 140

    def __init__(self, name, digits):
        self.name, self.digits = name, digits

    def layout(self, rng):
        y = rng.uniform(0.15, 0.85)
        x0 = rng.uniform(0.1, 0.45)
        slot = np.stack([x0 + 0.15 * np.arange(4), np.full(4, y)], 1)
        obj = place(rng, 4, slot)
        if self.digits:
            d = rng.choice(10, 4, replace=False)
            attr, order = d / 9, np.argsort(-d)
        else:
            attr = rng.choice(np.arange(1, 11), 4, replace=False) / 10
            order = np.argsort(attr)
        return dict(obj=obj, attr=attr, slot=slot, sattr=np.zeros(4), cue=np.zeros(CUE), order=order)

    def plan(self, env, i, rng):
        info = env.info[i]
        return [("pick", info["order"][r], [info["slot"][r]]) for r in range(4)]

    def progress(self, env):
        order = env.arr("order")                                   # (E, 4) object for each place
        p = np.take_along_axis(env.rest(), order[..., None], 1)       # (E, 4, 2)
        return near(p, env.spos[:, :4], 0.01).mean(1)


class Sweep(Task):
    """sweep_blocks: push 4 blocks into a round zone (radius 0.12) without picking them up."""
    name, dim, T, push = "sweep_blocks", "generalization", 120, True
    R = 0.12

    def layout(self, rng):
        zone = place(rng, 1, lo=0.2, hi=0.8)
        obj = place(rng, 4, zone, mind=0.22, lo=0.1, hi=0.9)
        return dict(obj=obj, attr=np.full(4, 0.5), slot=zone, sattr=np.array([self.R]), cue=np.zeros(CUE),
                    pickable=np.zeros(4, bool))

    def progress(self, env):
        return near(env.pos[:, :4], env.spos[:, :1], self.R).mean(1)


class Cover(Task):
    """cover_blocks (memory): a ball is under one of 3 cups. It is shown for the first 10 steps, while the gripper
    cannot move; then it is hidden. Pick the cup with the ball and put it on the goal. Picking a wrong cup ends
    the episode. Progress 0.5 for picking the right cup, 1 for it on the goal."""
    name, dim, T, freeze = "cover_blocks", "memory", 60, 10

    def layout(self, rng):
        pts = place(rng, 4, mind=0.18)
        c = rng.integers(3)
        obj = np.concatenate([pts[:3], pts[c:c + 1]])
        return dict(obj=obj, attr=np.array([0.5, 0.5, 0.5, 1.0]), slot=pts[3:], sattr=np.ones(1),
                    cue=np.zeros(CUE), pickable=np.array([True, True, True, False]), cup=c)

    def visible(self, env):
        v = env.exists.copy()
        if env.t >= self.freeze:
            v[:, 3] = False
        return v

    def on_grab(self, env, i, j):
        if j != env.info[i]["cup"]:
            env.locked[i] = True
            return False
        env.flag[i] = True
        return True

    def plan(self, env, i, rng):
        info = env.info[i]
        return [("pick", info["cup"], [info["slot"][0]])]

    def progress(self, env):
        cup = env.arr("cup")
        p = env.rest()[np.arange(env.E), cup]
        on = near(p, env.spos[:, 0], 0.01) & ~env.locked
        return np.where(on, 1.0, 0.5 * env.flag)


class Press(Task):
    """press_by_number (memory): 4 buttons. For the first 15 steps the cue shows 3 of them, one every 5 steps,
    while the gripper cannot move. Then press them in that order. A wrong press ends the episode.
    Progress = correct presses / 3."""
    name, dim, T, freeze = "press_by_number", "memory", 80, 15

    def layout(self, rng):
        return dict(obj=np.zeros((0, 2)), attr=np.zeros(0), slot=place(rng, 4, mind=0.18), sattr=np.zeros(4),
                    cue=np.zeros(CUE), seq=rng.choice(4, 3, replace=False))

    def cue_now(self, env):
        c = np.zeros((env.E, CUE))
        if env.t < self.freeze:
            c[np.arange(env.E), env.arr("seq")[:, env.t // 5]] = 1
            c[:, 4] = 1
        return c

    def press(self, env, i):
        d = np.hypot(*(env.spos[i, :4] - env.grip[i]).T)
        b = d.argmin()
        if d[b] >= GRAB or env.locked[i]:
            return
        if b == env.info[i]["seq"][env.count[i]]:
            env.count[i] += 1
        else:
            env.locked[i] = True

    def plan(self, env, i, rng):
        info = env.info[i]
        return [("press", info["slot"][b]) for b in info["seq"]]

    def progress(self, env):
        return env.count / 3


class Swap(Task):
    """swap_blocks (memory): swap two blocks. Their starting spots are not marked, so the policy must remember
    them; one free parking place is shown. Progress 0.5 per block on the other's starting spot."""
    name, dim, T = "swap_blocks", "memory", 130

    def layout(self, rng):
        pts = place(rng, 3, mind=0.2)
        return dict(obj=pts[:2], attr=np.array([0.3, 0.7]), slot=pts[2:], sattr=np.zeros(1), cue=np.zeros(CUE),
                    home=pts[:2].copy())

    def on_release(self, env, i, j):
        for h in env.info[i]["home"]:
            if np.hypot(*(env.pos[i, j] - h)) < SNAP:
                env.pos[i, j] = h

    def plan(self, env, i, rng):
        home, park = env.info[i]["home"], env.info[i]["slot"][0]
        a = int(np.hypot(*(home - env.grip[i]).T).argmin())  # the block nearer the gripper goes first
        b = 1 - a
        home, park = env.info[i]["home"], env.info[i]["slot"][0]
        return [("pick", a, [park]), ("pick", b, [home[a]]), ("pick", a, [home[b]])]

    def progress(self, env):
        home = env.arr("home")
        r = env.rest()
        return 0.5 * (near(r[:, 0], home[:, 1], 0.01).astype(float) + near(r[:, 1], home[:, 0], 0.01))


class Coin(Task):
    """deposit_coin (precision): drop the coin into a slot: release it within 0.012 of the slot's center.
    Elsewhere it just lands on the table. Progress 1 when in, else up to 0.5 for being near the slot."""
    name, dim, T, snap = "deposit_coin", "precision", 50, False
    TOL = 0.012

    def layout(self, rng):
        pts = place(rng, 2, mind=0.3)
        return dict(obj=pts[:1], attr=np.full(1, 0.5), slot=pts[1:], sattr=np.ones(1), cue=np.zeros(CUE))

    def on_release(self, env, i, j):
        if np.hypot(*(env.pos[i, j] - env.spos[i, 0])) < self.TOL:
            env.flag[i] = True
            env.exists[i, j] = False

    def plan(self, env, i, rng):
        return [("pick", 0, [env.info[i]["slot"][0]])]

    def progress(self, env):
        d = np.hypot(*(env.pos[:, 0] - env.spos[:, 0]).T)
        return np.where(env.flag, 1.0, 0.5 * np.clip(1 - d / 0.15, 0, 1))


class Key(Task):
    """insert_key (precision): a wall crosses the table with a gap 0.03 wide. Carry the key from below the wall
    through the gap to the lock above it. The gripper cannot cross the wall anywhere else.
    Places: the gap (attr 0.5) and the lock (attr 1). Progress 0.3 key picked, 0.6 key past the wall, 1 on the lock."""
    name, dim, T = "insert_key", "precision", 60
    HALF = 0.015

    def layout(self, rng):
        wy, gx = rng.uniform(0.4, 0.6), rng.uniform(0.2, 0.8)
        key = np.array([rng.uniform(0.1, 0.9), rng.uniform(0.08, wy - 0.15)])
        lock = np.array([rng.uniform(0.1, 0.9), rng.uniform(wy + 0.15, 0.92)])
        return dict(obj=key[None], attr=np.full(1, 0.5), slot=np.array([[gx, wy], lock]),
                    sattr=np.array([0.5, 1.0]), cue=np.zeros(CUE), grip=np.array([rng.uniform(0.1, 0.9),
                                                                                    rng.uniform(0.05, wy - 0.05)]))

    def block(self, env, old, new):
        wy, gx = env.spos[:, 0, 1], env.spos[:, 0, 0]
        cross = (old[:, 1] - wy) * (new[:, 1] - wy) <= 0
        cross &= old[:, 1] != new[:, 1]
        dy = np.where(new[:, 1] != old[:, 1], new[:, 1] - old[:, 1], 1)
        x = old[:, 0] + (new[:, 0] - old[:, 0]) * (wy - old[:, 1]) / dy
        stop = cross & (np.abs(x - gx) > self.HALF)
        out = new.copy()
        out[stop, 1] = old[stop, 1]
        return out

    def plan(self, env, i, rng):
        (gx, wy), lock = env.info[i]["slot"]
        return [("pick", 0, [np.array([gx, wy - 0.05]), np.array([gx, wy + 0.05]), lock])]

    def progress(self, env):
        key, wy = env.pos[:, 0], env.spos[:, 0, 1]
        p = np.where(key[:, 1] > wy, 0.6, np.where(env.held == 0, 0.3, 0.0))
        return np.where(near(key, env.spos[:, 1], 0.01) & (env.held < 0), 1.0, p)


class Eggs(Task):
    """fill_egg_holder (long-horizon): put 6 eggs into the 6 cups of a 2 x 3 holder. Progress = cups filled / 6."""
    name, dim, T = "fill_egg_holder", "long-horizon", 210

    def layout(self, rng):
        o = rng.uniform(0.1, 0.62, 2)
        slot = o + np.stack(np.meshgrid(np.arange(3) * 0.1, np.arange(2) * 0.1), -1).reshape(6, 2)
        lo, hi = slot.min(0) - 0.1, slot.max(0) + 0.1
        eggs = []
        while len(eggs) < 6:
            p = rng.uniform(0.05, 0.95, 2)
            if not ((lo < p) & (p < hi)).all() and all(np.hypot(*(p - q)) > 0.1 for q in eggs):
                eggs.append(p)
        return dict(obj=np.array(eggs), attr=np.full(6, 0.5), slot=slot, sattr=np.zeros(6), cue=np.zeros(CUE))

    def plan(self, env, i, rng):
        slots, eggs = env.info[i]["slot"], env.info[i]["obj"]
        at, free, left, out = env.grip[i], list(range(6)), list(range(6)), []
        while left:  # nearest egg, then the free cup nearest to it
            j = min(left, key=lambda e: np.hypot(*(eggs[e] - at)))
            s = min(free, key=lambda c: np.hypot(*(slots[c] - eggs[j])))
            out.append(("pick", j, [slots[s]]))
            left.remove(j)
            free.remove(s)
            at = slots[s]
        return out

    def progress(self, env):
        d = np.hypot(*np.moveaxis(env.rest()[:, :6, None] - env.spos[:, None, :6], -1, 0))  # (E, egg, cup)
        return ((d < 0.01).any(1)).mean(1)


class Classify(Task):
    """classify_objects (long-horizon): 6 objects in 3 colors, 2 each; put each into the bin of its color
    (within 0.08 of the bin's center). Progress = objects in the right bin / 6."""
    name, dim, T, snap = "classify_objects", "long-horizon", 210, False
    COLORS = np.array([0.2, 0.5, 0.8])

    def layout(self, rng):
        bins = place(rng, 3, mind=0.3, lo=0.12, hi=0.88)
        obj = place(rng, 6, bins, mind=0.12)
        attr = rng.permutation(np.repeat(self.COLORS, 2))
        return dict(obj=obj, attr=attr, slot=bins, sattr=rng.permutation(self.COLORS), cue=np.zeros(CUE))

    def plan(self, env, i, rng):
        info = env.info[i]
        out = []
        for j in range(6):
            b = np.flatnonzero(info["sattr"] == info["attr"][j])[0]
            out.append(("pick", j, [info["slot"][b]]))
        return out

    def progress(self, env):
        match = env.attr[:, :6, None] == env.sattr[:, None, :3]                       # (E, obj, bin)
        d = np.hypot(*np.moveaxis(env.rest()[:, :6, None] - env.spos[:, None, :3], -1, 0))
        return ((d < 0.08) & match).any(2).mean(1)


class Language(Task):
    """pick_by_language (open): 4 blocks of 4 colors; the cue names one color (one-hot over the 4 colors, in the
    order 0.1, 0.4, 0.7, 1.0). Put that block on the target. Progress 1 when it is there."""
    name, dim, T = "pick_by_language", "open", 50
    COLORS = np.array([0.1, 0.4, 0.7, 1.0])

    def layout(self, rng):
        pts = place(rng, 5, mind=0.15)
        attr = rng.permutation(self.COLORS)
        c = rng.integers(4)
        cue = np.zeros(CUE)
        cue[c] = 1
        return dict(obj=pts[:4], attr=attr, slot=pts[4:], sattr=np.ones(1), cue=cue,
                    want=int(np.flatnonzero(attr == self.COLORS[c])[0]))

    def plan(self, env, i, rng):
        info = env.info[i]
        return [("pick", info["want"], [info["slot"][0]])]

    def progress(self, env):
        p = env.rest()[np.arange(env.E), env.arr("want")]
        return near(p, env.spos[:, 0], 0.01).astype(float)


class Equation(Task):
    """solve_equation (open): the cue shows a and b (cue[0] = a / 9, cue[1] = b / 9, a + b <= 9). Four digit tiles
    (attr = digit / 9); put the tile with a + b on the answer place. Progress 1 when it is there."""
    name, dim, T = "solve_equation", "open", 50

    def layout(self, rng):
        s = rng.integers(10)
        a = rng.integers(s + 1)
        others = rng.choice(np.setdiff1d(np.arange(10), [s]), 3, replace=False)
        digits = rng.permutation(np.concatenate([[s], others]))
        pts = place(rng, 5, mind=0.15)
        cue = np.zeros(CUE)
        cue[:2] = a / 9, (s - a) / 9
        return dict(obj=pts[:4], attr=digits / 9, slot=pts[4:], sattr=np.ones(1), cue=cue,
                    want=int(np.flatnonzero(digits == s)[0]))

    plan = Language.plan
    progress = Language.progress


TASKS = [Sort("sort_by_size", False), Sort("arrange_largest_number", True), Sweep(),
         Cover(), Press(), Swap(),
         Coin(), Key(),
         Eggs(), Classify(),
         Language(), Equation()]
for _i, _t in enumerate(TASKS):
    _t.idx = _i
N_TASKS = len(TASKS)
OBS_DIM = 3 + 5 * K + 4 * S + CUE + 1 + N_TASKS
ACT_DIM = 3
DIMENSIONS = ["generalization", "memory", "precision", "long-horizon", "open"]


class Env:
    """A batch of episodes of one task, one per seed."""

    def __init__(self, task, seeds):
        self.task, E = task, len(seeds)
        self.E = E
        self.grip = np.zeros((E, 2))
        self.closed = np.zeros(E, bool)
        self.held = np.full(E, -1)
        self.pos, self.attr = np.zeros((E, K, 2)), np.zeros((E, K))
        self.exists, self.pickable = np.zeros((E, K), bool), np.zeros((E, K), bool)
        self.spos, self.sattr, self.sexists = np.zeros((E, S, 2)), np.zeros((E, S)), np.zeros((E, S), bool)
        self.cue = np.zeros((E, CUE))
        self.locked, self.flag = np.zeros(E, bool), np.zeros(E, bool)
        self.count = np.zeros(E, int)
        self.info = []
        for i, s in enumerate(seeds):
            rng = np.random.default_rng([task.idx, int(s)])
            d = task.layout(rng)
            n, m = len(d["obj"]), len(d["slot"])
            self.pos[i, :n], self.attr[i, :n], self.exists[i, :n] = d["obj"], d["attr"], True
            self.pickable[i, :n] = d["pickable"] if d.get("pickable") is not None else True
            self.spos[i, :m], self.sattr[i, :m], self.sexists[i, :m] = d["slot"], d["sattr"], True
            self.cue[i] = d["cue"]
            self.grip[i] = d["grip"] if "grip" in d else rng.uniform(0.1, 0.9, 2)
            self.info.append(d)
        self.t = 0
        self.best = np.zeros(E)
        self._arr = {}

    def arr(self, key):
        if key not in self._arr:
            self._arr[key] = np.array([d[key] for d in self.info])
        return self._arr[key]

    def rest(self):
        """Object positions with held objects moved off the table: an object counts as placed only once let go."""
        p = self.pos.copy()
        h = self.held >= 0
        p[np.flatnonzero(h), self.held[h]] = -9
        return p

    def obs(self):
        E, task = self.E, self.task
        o = np.zeros((E, OBS_DIM), np.float32)
        o[:, 0:2], o[:, 2] = self.grip, self.closed
        shown = task.visible(self)
        held = np.zeros((E, K))
        h = self.held >= 0
        held[np.flatnonzero(h), self.held[h]] = 1
        ob = np.concatenate([self.pos, self.attr[..., None], np.ones((E, K, 1)), held[..., None]], -1)
        o[:, 3:43] = (ob * shown[..., None]).reshape(E, -1)
        sl = np.concatenate([self.spos, self.sattr[..., None], np.ones((E, S, 1))], -1)
        o[:, 43:75] = (sl * self.sexists[..., None]).reshape(E, -1)
        o[:, 75:83] = task.cue_now(self)
        o[:, 83] = self.t / task.T
        o[:, 84 + task.idx] = 1
        return o

    def step(self, a):
        """a: (E, 3) actions. Returns the progress after the step."""
        task = self.task
        frozen = self.t < task.freeze
        if not frozen:
            tgt = np.clip(a[:, :2], 0, 1)
            d = tgt - self.grip
            n = np.hypot(d[:, 0], d[:, 1])
            new = self.grip + d * np.minimum(1, STEP / np.maximum(n, 1e-12))[:, None]
            new = task.block(self, self.grip, new)
            old = self.grip
            self.grip = new
            close = a[:, 2] > 0.5
            for i in np.flatnonzero(close & ~self.closed):
                self._close(i)
            for i in np.flatnonzero(~close & self.closed):
                self._open(i)
            self.closed = close
            m = self.held >= 0
            self.pos[np.flatnonzero(m), self.held[m]] = self.grip[m]
            if task.push:
                for f in (0.5, 1.0):  # two half steps, so the gripper cannot jump over a block
                    self._push(old + (new - old) * f)
        self.t += 1
        p = task.progress(self)
        self.best = np.maximum(self.best, p)
        return p

    def _close(self, i):
        task = self.task
        if isinstance(task, Press):
            task.press(self, i)
            return
        if self.locked[i]:
            return
        ok = self.exists[i] & self.pickable[i]
        d = np.where(ok, np.hypot(*(self.pos[i] - self.grip[i]).T), np.inf)
        j = int(d.argmin())
        if d[j] < GRAB and task.on_grab(self, i, j):
            self.held[i] = j

    def _open(self, i):
        j = self.held[i]
        if j < 0:
            return
        self.held[i] = -1
        if self.task.snap:
            d = np.where(self.sexists[i], np.hypot(*(self.spos[i] - self.pos[i, j]).T), np.inf)
            s = int(d.argmin())
            if d[s] < SNAP:
                self.pos[i, j] = self.spos[i, s]
        self.task.on_release(self, i, j)

    def _push(self, g):
        d = self.pos - g[:, None]
        n = np.hypot(d[..., 0], d[..., 1])
        hit = self.exists & (n < PUSH) & (self.held[:, None] < 0)
        safe = np.where(n > 1e-9, n, 1)
        out = g[:, None] + d / safe[..., None] * PUSH
        self.pos = np.where(hit[..., None], np.clip(out, 0, 1), self.pos)


class Expert:
    """The scripted demonstrator. It sees the true state and follows a fixed rule: pick-and-place items in
    the task's plan order, straight lines, no noise; sweep_blocks has its own pushing rule.
    The same state always gives the same action, so plain regression can copy it."""

    def __init__(self, env, seeds):
        self.env = env
        self.rng = [np.random.default_rng([env.task.idx, int(s), 7]) for s in seeds]
        self.plans = []
        for i in range(env.E):
            p = env.task.plan(env, i, self.rng[i])
            self.plans.append(p)
        self.ptr = np.zeros(env.E, int)
        self.phase = np.zeros(env.E, int)
        self.sweep = np.zeros(env.E, int)
        self.target = np.full(env.E, -1)

    def done(self):
        return np.array([self.ptr[i] >= len(self.plans[i]) for i in range(self.env.E)])

    def act(self):
        env = self.env
        a = np.zeros((env.E, 3))
        a[:, :2] = env.grip
        if env.t < env.task.freeze:
            return a
        for i in range(env.E):
            a[i] = self._sweep(i) if env.task.push else self._one(i)
        return a

    def _at(self, i, xy):
        return np.hypot(*(self.env.grip[i] - xy)) < 1e-6

    def _one(self, i):
        env, plan = self.env, self.plans[i]
        g = env.grip[i]
        while self.ptr[i] < len(plan):
            item, ph = plan[self.ptr[i]], self.phase[i]
            if item[0] == "press":
                xy = item[1]
                if ph == 0:
                    if not self._at(i, xy):
                        return [*xy, 0]
                    self.phase[i] = 1
                    return [*xy, 1]
                if ph == 1:
                    self.phase[i] = 2
                    return [*xy, 0]
                self.ptr[i] += 1
                self.phase[i] = 0
                continue
            _, j, path = item
            if ph == 0:  # go to the object, open
                if env.held[i] == j:
                    self.phase[i] = 1
                    continue
                xy = env.pos[i, j]
                if not self._at(i, xy):
                    return [*xy, 0]
                return [*xy, 1]  # close on it
            if env.held[i] != j:  # lost it: start over
                self.phase[i] = 0
                continue
            k = ph - 1
            if k < len(path) - 1 and self._at(i, path[k]):
                self.phase[i] += 1
                continue
            if k < len(path) - 1 or not self._at(i, path[k]):
                return [*path[k], 1]
            self.ptr[i] += 1  # at the last waypoint: open
            self.phase[i] = 0
            return [*g, 0]
        return [*g, 0]

    def _sweep(self, i):
        env, task = self.env, self.env.task
        z = env.spos[i, 0]
        g = env.grip[i]
        d = np.hypot(*(env.pos[i, :4] - z).T)
        left = np.flatnonzero(d > task.R * 0.7)
        if len(left) == 0:
            self.ptr[i] = 1
            return [*g, 0]
        if self.target[i] not in left:
            self.target[i] = left[np.hypot(*(env.pos[i, left] - g).T).argmin()]  # nearest block first
            self.sweep[i] = 0
        b = env.pos[i, self.target[i]]
        u = (b - z) / max(np.hypot(*(b - z)), 1e-9)
        behind = b + u * 0.08
        if self.sweep[i] == 1:  # pushing: keep the gripper on the line from the block to the zone
            gb = b - g
            cos = gb @ -u / max(np.hypot(*gb), 1e-9)
            if cos < 0.9:
                self.sweep[i] = 0
            else:
                return [*(z + u * 0.02), 0]
        if np.hypot(*(g - behind)) < 0.02:
            self.sweep[i] = 1
            return [*(z + u * 0.02), 0]
        # go around the block if the straight way to the point behind it passes through it
        seg = behind - g
        tt = np.clip((b - g) @ seg / max(seg @ seg, 1e-12), 0, 1)
        if np.hypot(*(g + tt * seg - b)) < PUSH + 0.02:
            perp = np.array([-u[1], u[0]])
            side = perp if (g - b) @ perp > 0 else -perp
            return [*np.clip(b + side * 0.1 + u * 0.04, 0, 1), 0]
        return [*behind, 0]
