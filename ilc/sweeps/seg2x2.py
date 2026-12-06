import functools
import itertools
import pickle
import re
import sys
from pathlib import Path

from ilc.submit import ROOT
from ilc.sweeps import tokepoch as te
from ilc.sweeps import tokepoch32 as t32
from ilc.sweeps import tokepochb64 as tb64
from ilc.sweeps import tokvocab as tv
from model_config import depth_model_config

EXPT = "seg2x2"
ENCODERS = ("seg-c10-lo", "seg-c10-hi", "seg-c20-lo", "seg-c20-hi")
DEPTHS = (4, 6, 8)
EPOCHS = (1, 4, 16, 32)
BATCH = 64
UNIQUE_ROWS = 600_000
DATA_ROWS = 30_000
UNIQUE_LRS = (1e-3, 3e-3, 1e-2)
UNIQUE_WDS = (0.1, 0.3, 1.0)
SEEDS = (1, 2, 3)
LR_STEPS = tb64.LR_STEPS + (1e-1,)
WD_STEPS = tb64.WD_STEPS
DEPTH_COST = {4: 1.0, 6: 2.1, 8: 3.9}
VOCAB = 4096
QUEUE = f"{ROOT}/{EXPT}/queue"
EXTRA = dict(eval_batch_size=64)


def rows(epochs):
    return UNIQUE_ROWS if epochs == 1 else DATA_ROWS


def tag(epochs):
    return "x1" if epochs == 1 else "x0.05"


def name(enc, epochs, lr, wd, depth, seed=0):
    base = f"{enc}-d{depth}-b{BATCH}-{tag(epochs)}-e{epochs}-lr{lr:g}-wd{wd:g}"
    return f"{base}-s{seed}" if seed else base


def overrides(enc, epochs, lr, wd, depth, seed=0, **extra):
    cfg = dict(depth_model_config(depth, vocab_size=VOCAB, context_length=tv.context(enc)).to_dict(),
               name=f"d{depth}-{enc}")
    seeds = dict(model_seed=1000 + seed, batch_order_seed=seed) if seed else {}
    return dict(dict(model_config=cfg, batch_size=BATCH, num_train_sequences=rows(epochs), num_epochs=float(epochs),
                     learning_rate=lr, weight_decay=wd, pad_token_id=0, num_micro_batches=1,
                     torch_compile_mode="default", run_name=name(enc, epochs, lr, wd, depth, seed)), **seeds, **extra)


def steps(p):
    return rows(p[1]) // BATCH * p[1]


def neighbors(grid, v):
    i = grid.index(v)
    return grid[max(0, i - 1):i + 2]


@functools.lru_cache(None)
def sp4096_best(epochs, depth):
    losses = t32.cell_losses(VOCAB, 32, depth) if epochs == 32 else tb64.cell_losses(VOCAB, epochs, depth)
    return min(losses, key=losses.get)


def base_grid(epochs, depth):
    if epochs == 1:
        return list(itertools.product(UNIQUE_LRS, UNIQUE_WDS))
    lr, wd = sp4096_best(epochs, depth)
    return list(itertools.product(neighbors(LR_STEPS, lr), neighbors(WD_STEPS, wd)))


def tickets(enc, epochs, depth):
    queue = Path(QUEUE).expanduser()
    pattern = re.compile(rf"^\d{{4}}-{re.escape(enc)}-d{depth}-b{BATCH}-{re.escape(tag(epochs))}-e{epochs}"
                         rf"-lr([0-9.e-]+)-wd([0-9.e-]+?)(-s\d+)?\.json$")
    grid, seeds = {}, {}
    for state in tb64.STATE_DIRS:
        folder = queue / state
        for path in folder.glob("*.json") if folder.exists() else []:
            m = pattern.match(path.name)
            if m:
                key = (float(m.group(1)), float(m.group(2)))
                (seeds if m.group(3) else grid)[key + ((int(m.group(3)[2:]),) if m.group(3) else ())] = state
    return grid, seeds


def cell_losses(enc, epochs, depth):
    grid, _ = tickets(enc, epochs, depth)
    if not grid or any(s not in ("done", "failed") for s in grid.values()):
        return None
    losses = {}
    for (lr, wd), state in grid.items():
        run = te.runs_dir(EXPT) / name(enc, epochs, lr, wd, depth) / "result.pkl"
        losses[(lr, wd)] = pickle.loads(run.read_bytes())["val_bpb"] if state == "done" and run.exists() else float("inf")
    return losses


def cells():
    return list(itertools.product(ENCODERS, EPOCHS, DEPTHS))


def base_points():
    pts = [(enc, ep, lr, wd, d, 0) for enc, ep, d in cells() for lr, wd in base_grid(ep, d)]
    return sorted(pts, key=lambda p: (-steps(p) * DEPTH_COST[p[4]], p[0], p[2], p[3]))


def adaptive_points():
    out = []
    for enc, ep, d in cells():
        losses = cell_losses(enc, ep, d)
        if not losses:
            continue
        new = tb64.extension(losses, lr_steps=LR_STEPS, wd_steps=WD_STEPS)
        if new:
            out += [(enc, ep, lr, wd, d, 0) for lr, wd in new]
        else:
            lr, wd = min(losses, key=losses.get)
            out += [(enc, ep, lr, wd, d, s) for s in SEEDS]
    return sorted(out, key=lambda p: (-steps(p) * DEPTH_COST[p[4]], p[0], p[2], p[3], p[5]))


def points():
    return base_points() + adaptive_points()


def all_points():
    out = list(base_points())
    for enc, ep, d in cells():
        grid, seeds = tickets(enc, ep, d)
        out += [(enc, ep, lr, wd, d, 0) for lr, wd in grid if (enc, ep, lr, wd, d, 0) not in out]
        out += [(enc, ep, lr, wd, d, s) for lr, wd, s in seeds]
    return out


def runs_dir():
    return te.runs_dir(EXPT)


if __name__ == "__main__":
    te.cli(sys.modules[__name__])
