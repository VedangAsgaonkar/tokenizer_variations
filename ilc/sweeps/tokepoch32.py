import itertools
import pickle
import re
import sys
from pathlib import Path

from ilc.submit import ROOT
from ilc.sweeps import tokepoch as te
from ilc.sweeps import tokepochb64 as tb64

EXPT = "tokepoch-b64-x0.05-e32"
DEPTHS = (4, 5, 6, 7, 8)
VOCABS = te.VOCABS
EPOCHS = (32,)
BATCH = 64
LRS = (3e-3, 1e-2)
WDS = (0.3, 1.0, 3.0)
SEEDS = (1, 2, 3)
LR_STEPS = tb64.LR_STEPS + (1e-1,)
QUEUE = f"{ROOT}/{EXPT}/queue"
EXTRA = dict(eval_batch_size=64)


def name(vocab, epochs, lr, wd, depth, seed=0):
    base = te.name(vocab, epochs, lr, wd, depth, BATCH)
    return f"{base}-s{seed}" if seed else base


def overrides(vocab, epochs, lr, wd, depth, seed=0, **extra):
    seeds = dict(model_seed=1000 + seed, batch_order_seed=seed) if seed else {}
    return te.overrides(vocab, epochs, lr, wd, depth, BATCH, run_name=name(vocab, epochs, lr, wd, depth, seed),
                        **seeds, **extra)


def steps(p):
    return te.ROWS // BATCH * p[1]


def tickets(vocab, epochs, depth):
    queue = Path(QUEUE).expanduser()
    pattern = re.compile(rf"^\d{{4}}-sp{vocab}-d{depth}-b{BATCH}-x0\.05-e{epochs}-lr([0-9.e-]+)-wd([0-9.e-]+?)(-s\d+)?\.json$")
    grid, seeds = {}, {}
    for state in tb64.STATE_DIRS:
        folder = queue / state
        for path in folder.glob("*.json") if folder.exists() else []:
            m = pattern.match(path.name)
            if m:
                key = (float(m.group(1)), float(m.group(2)))
                (seeds if m.group(3) else grid)[key + ((int(m.group(3)[2:]),) if m.group(3) else ())] = state
    return grid, seeds


def cell_losses(vocab, epochs, depth):
    grid, _ = tickets(vocab, epochs, depth)
    if not grid or any(s not in ("done", "failed") for s in grid.values()):
        return None
    losses = {}
    for (lr, wd), state in grid.items():
        run = te.runs_dir(EXPT) / name(vocab, epochs, lr, wd, depth) / "result.pkl"
        losses[(lr, wd)] = pickle.loads(run.read_bytes())["val_bpb"] if state == "done" and run.exists() else float("inf")
    return losses


def base_points():
    grid = [(v, ep, lr, wd, d, 0) for d, v, ep, lr, wd in itertools.product(DEPTHS, VOCABS, EPOCHS, LRS, WDS)]
    return sorted(grid, key=lambda p: (-p[4] * te.STEP_COST[p[0]], p[0], p[2], p[3]))


def adaptive_points():
    out = []
    for d, v, ep in itertools.product(DEPTHS, VOCABS, EPOCHS):
        losses = cell_losses(v, ep, d)
        if not losses:
            continue
        new = tb64.extension(losses, lr_steps=LR_STEPS)
        if new:
            out += [(v, ep, lr, wd, d, 0) for lr, wd in new]
        else:
            lr, wd = min(losses, key=losses.get)
            out += [(v, ep, lr, wd, d, s) for s in SEEDS]
    return out


def points():
    return base_points() + adaptive_points()


def all_points():
    out = list(base_points())
    for d, v, ep in itertools.product(DEPTHS, VOCABS, EPOCHS):
        grid, seeds = tickets(v, ep, d)
        out += [(v, ep, lr, wd, d, 0) for lr, wd in grid if (v, ep, lr, wd, d, 0) not in out]
        out += [(v, ep, lr, wd, d, s) for lr, wd, s in seeds]
    return out


def runs_dir():
    return te.runs_dir(EXPT)


if __name__ == "__main__":
    te.cli(sys.modules[__name__])
