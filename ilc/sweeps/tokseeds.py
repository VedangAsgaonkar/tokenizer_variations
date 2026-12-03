import functools
import itertools
import sys

from ilc.submit import ROOT
from ilc.sweeps import tokepoch as te
from ilc.sweeps import tokepochb64 as tb64

EXPT = "tokepoch-b64-x0.05-seeds"
SOURCE = tb64
DEPTHS = tb64.DEPTHS
VOCABS = tb64.VOCABS
EPOCHS = tb64.EPOCHS
BATCH = tb64.BATCH
SEEDS = (1, 2, 3)
QUEUE = f"{ROOT}/{EXPT}/queue"
EXTRA = dict(eval_batch_size=64)


@functools.cache
def best_config(vocab, epochs, depth):
    losses = tb64.cell_losses(vocab, epochs, depth)
    if not losses:
        raise RuntimeError(f"cell sp{vocab} d{depth} e{epochs} of {tb64.EXPT} is not complete")
    return min(losses, key=losses.get)


def name(vocab, epochs, lr, wd, depth, seed):
    return f"{te.name(vocab, epochs, lr, wd, depth, BATCH)}-s{seed}"


def overrides(vocab, epochs, lr, wd, depth, seed, **extra):
    return te.overrides(vocab, epochs, lr, wd, depth, BATCH, model_seed=1000 + seed, batch_order_seed=seed,
                        run_name=name(vocab, epochs, lr, wd, depth, seed), **extra)


def steps(p):
    return te.ROWS // BATCH * p[1]


def points():
    grid = []
    for d, v, ep, s in itertools.product(DEPTHS, VOCABS, EPOCHS, SEEDS):
        lr, wd = best_config(v, ep, d)
        grid.append((v, ep, lr, wd, d, s))
    return sorted(grid, key=lambda p: (-p[1] * p[4] * te.STEP_COST[p[0]], -p[4], p[0], p[5]))


def runs_dir():
    return te.runs_dir(EXPT)


if __name__ == "__main__":
    te.cli(sys.modules[__name__])
