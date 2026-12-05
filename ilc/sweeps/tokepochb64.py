import itertools
import math
import pickle
import re
import sys
from pathlib import Path

from ilc import queue as q
from ilc.submit import ROOT
from ilc.sweeps import tokepoch as te

EXPT = "tokepoch-b64-x0.05"
DEPTHS = (4, 5, 6, 7, 8)
VOCABS = te.VOCABS
EPOCHS = te.EPOCHS
BATCH = 64
LRS = (1e-3, 3e-3, 1e-2)
WDS = (0.1, 0.3, 1.0, 3.0)
LR_STEPS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
WD_STEPS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
QUEUE = f"{ROOT}/{EXPT}/queue"
EXTRA = dict(eval_batch_size=64)
STATE_DIRS = q.STATES + q.PARKED


def base_points():
    grid = [(v, ep, lr, wd, d, BATCH) for d, v, ep, lr, wd in itertools.product(DEPTHS, VOCABS, EPOCHS, LRS, WDS)]
    return sorted(grid, key=lambda p: (-p[1] * p[4] * te.STEP_COST[p[0]], -p[4], p[0], p[2], p[3]))


def step(values, x, direction):
    i = min(range(len(values)), key=lambda k: abs(math.log(values[k] / x)))
    j = i + direction
    return values[j] if 0 <= j < len(values) else None


def cell_tickets(queue, vocab, epochs, depth):
    pattern = re.compile(rf"^\d{{4}}-sp{vocab}-d{depth}-b{BATCH}-x0\.05-e{epochs}-lr([^-]+)-wd(.+)\.json$")
    out = {}
    for state in STATE_DIRS:
        for path in (queue / state).glob("*.json") if (queue / state).exists() else []:
            m = pattern.match(path.name)
            if m:
                out[(float(m.group(1)), float(m.group(2)))] = state
    return out


def cell_losses(vocab, epochs, depth):
    queue = Path(QUEUE).expanduser()
    tickets = cell_tickets(queue, vocab, epochs, depth)
    if not tickets or any(s not in ("done", "failed") for s in tickets.values()):
        return None
    losses = {}
    for (lr, wd), state in tickets.items():
        run = te.runs_dir(EXPT) / te.name(vocab, epochs, lr, wd, depth, BATCH) / "result.pkl"
        if state == "done" and run.exists():
            losses[(lr, wd)] = pickle.loads(run.read_bytes())["val_bpb"]
        else:
            losses[(lr, wd)] = float("inf")
    return losses


def extension(losses, lr_steps=LR_STEPS, wd_steps=WD_STEPS):
    (lr, wd), _ = min(losses.items(), key=lambda kv: kv[1])
    lrs, wds = {k[0] for k in losses}, {k[1] for k in losses}
    new = set()
    lr_dirs = [s for s, hit in ((-1, lr == min(lrs)), (1, lr == max(lrs))) if hit]
    wd_dirs = [s for s, hit in ((-1, wd == min(wds)), (1, wd == max(wds))) if hit]
    lr_band = [x for x in (step(lr_steps, lr, -1), lr, step(lr_steps, lr, 1)) if x]
    wd_band = [x for x in (step(wd_steps, wd, -1), wd, step(wd_steps, wd, 1)) if x]
    for s in lr_dirs:
        out_lr = step(lr_steps, lr, s)
        if out_lr:
            new |= {(out_lr, w) for w in wd_band}
    for s in wd_dirs:
        out_wd = step(wd_steps, wd, s)
        if out_wd:
            new |= {(l, out_wd) for l in lr_band}
    for a in lr_dirs:
        for b in wd_dirs:
            corner = (step(lr_steps, lr, a), step(wd_steps, wd, b))
            if all(corner):
                new.add(corner)
    return sorted(new - set(losses))


def extension_points():
    out = []
    for d, v, ep in itertools.product(DEPTHS, VOCABS, EPOCHS):
        losses = cell_losses(v, ep, d)
        if losses:
            out += [(v, ep, lr, wd, d, BATCH) for lr, wd in extension(losses)]
    return out


def points():
    return base_points() + extension_points()


def all_points():
    queue = Path(QUEUE).expanduser()
    tried = [(v, ep, lr, wd, d, BATCH) for d, v, ep in itertools.product(DEPTHS, VOCABS, EPOCHS)
             for lr, wd in cell_tickets(queue, v, ep, d)]
    base = base_points()
    return base + sorted(set(tried) - set(base))


def runs_dir():
    return te.runs_dir(EXPT)


if __name__ == "__main__":
    te.cli(sys.modules[__name__])
