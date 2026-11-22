import sys

from ilc.submit import ROOT
from ilc.sweeps import tokepoch as te

EXPT = "tokdata-b16-e1"
DEPTHS = (4, 6, 8)
VOCABS = te.VOCABS
BATCH = 16
BASE_ROWS = 600_000
LRS = (1e-3, 3e-3, 1e-2)
WDS = {0.25: (0.1, 0.3, 1.0), 1: (0.03, 0.1, 0.3)}
QUEUE = f"{ROOT}/{EXPT}/queue"
EXTRA = dict(eval_batch_size=64)


def rows(mult):
    return int(BASE_ROWS * mult) // BATCH * BATCH


def name(vocab, mult, lr, wd, depth):
    return f"sp{vocab}-d{depth}-b{BATCH}-x{mult:g}-e1-lr{lr:g}-wd{wd:g}"


def overrides(vocab, mult, lr, wd, depth, **extra):
    return te.overrides(vocab, 1, lr, wd, depth, BATCH, num_train_sequences=rows(mult),
                        run_name=name(vocab, mult, lr, wd, depth), **extra)


def steps(p):
    return rows(p[1]) // BATCH


def points():
    grid = [(v, m, lr, wd, d) for d in DEPTHS for v in VOCABS for m in WDS for lr in LRS for wd in WDS[m]]
    return sorted(grid, key=lambda p: (-p[1] * p[4] * te.STEP_COST[p[0]], -p[4], p[0], p[2], p[3]))


def runs_dir():
    return te.runs_dir(EXPT)


if __name__ == "__main__":
    te.cli(sys.modules[__name__])
