import itertools
import sys

from ilc.submit import ROOT
from ilc.sweeps import tokepoch as te

EXPT = "tokepoch-b64-x0.05"
DEPTHS = (4, 6, 8)
VOCABS = te.VOCABS
EPOCHS = te.EPOCHS
BATCH = 64
LRS = (1e-3, 3e-3, 1e-2)
WDS = (0.1, 0.3, 1.0, 3.0)
QUEUE = f"{ROOT}/{EXPT}/queue"
EXTRA = dict(eval_batch_size=64)


def points():
    grid = [(v, ep, lr, wd, d, BATCH) for d, v, ep, lr, wd in itertools.product(DEPTHS, VOCABS, EPOCHS, LRS, WDS)]
    return sorted(grid, key=lambda p: (-p[1] * p[4] * te.STEP_COST[p[0]], -p[4], p[0], p[2], p[3]))


def runs_dir():
    return te.runs_dir(EXPT)


if __name__ == "__main__":
    te.cli(sys.modules[__name__])
