import itertools
import sys

from ilc.submit import ROOT
from ilc.sweeps import tokepoch as te

EXPT = "tokepoch-b4-x0.05-e1"
DEPTHS = (4, 5, 6, 7, 8)
VOCABS = te.VOCABS
EPOCHS = (1,)
BATCH = 4
LRS = (3e-4, 1e-3, 3e-3)
WDS = (0.1, 0.3, 1.0, 3.0)
QUEUE = f"{ROOT}/{EXPT}/queue"
PROBE = (4096, 1, 1e-3, 0.3, 4, BATCH)
EXTRA = dict(eval_batch_size=64)


def points():
    grid = [(v, ep, lr, wd, d, BATCH) for d, v, ep, lr, wd in itertools.product(DEPTHS, VOCABS, EPOCHS, LRS, WDS)]
    return sorted(grid, key=lambda p: (-p[4] * te.STEP_COST[p[0]], -p[4], p[0], p[2], p[3]))


def runs_dir():
    return te.runs_dir(EXPT)


if __name__ == "__main__":
    te.cli(sys.modules[__name__])
