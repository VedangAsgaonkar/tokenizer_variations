import functools
import pickle
import re
from pathlib import Path

from ilc.submit import ROOT
from ilc.sweeps import tokepoch as te
from ilc.sweeps import tokepoch32 as t32
from ilc.sweeps import tokepochb64 as tb64
from ilc.sweeps import tokvocab as tv
from model_config import depth_model_config

DEPTHS = (4, 6, 8)
EPOCHS = (1, 4, 16, 32)
BATCH = 64
UNIQUE_ROWS = 600_000
DATA_ROWS = 30_000
SEEDS = (1, 2, 3)
LR_STEPS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
DEPTH_COST = {4: 1.0, 6: 2.1, 8: 3.9}
VOCAB = 4096
EXTRA = dict(eval_batch_size=64)
DONE = ("done", "failed")


def rows(epochs):
    return UNIQUE_ROWS if epochs == 1 else DATA_ROWS


def tag(epochs):
    return "x1" if epochs == 1 else "x0.05"


def neighbors(v):
    i = LR_STEPS.index(v)
    return LR_STEPS[max(0, i - 1):i + 2]


def bpb(run):
    f = Path(run) / "result.pkl"
    return pickle.loads(f.read_bytes())["val_bpb"] if f.exists() else None


@functools.lru_cache(None)
def sp4096_best(epochs, depth):
    if epochs == 1:
        runs = tv.expand(ROOT) / ("tokvocab-d8-lrwd" if depth == 8 else "tokdepth-1x-lrwd") / "runs"
        vals = {}
        for p in runs.glob("sp4096-x1-lr*" if depth == 8 else f"sp4096-d{depth}-lr*"):
            m = re.search(r"-lr([0-9.e-]+)-wd([0-9.e-]+)$", p.name)
            v = bpb(p)
            if m and v is not None:
                vals[(float(m.group(1)), float(m.group(2)))] = v
        return min(vals, key=vals.get)
    losses = t32.cell_losses(VOCAB, 32, depth) if epochs == 32 else tb64.cell_losses(VOCAB, epochs, depth)
    return min(losses, key=losses.get)


class Recipe:
    def __init__(self, expt, toks, dataset=lambda tok, ep: tok, extra=lambda ds, ep: {}, seed_only=(),
                 cell_filter=lambda tok, ep, d: True):
        self.expt, self.toks, self.dataset, self.extra = expt, tuple(toks), dataset, extra
        self.seed_only, self.cell_filter = set(seed_only), cell_filter
        self.queue = f"{ROOT}/{expt}/queue"

    def name(self, ds, epochs, lr, wd, depth, seed):
        return f"{ds}-d{depth}-b{BATCH}-{tag(epochs)}-e{epochs}-lr{lr:g}-wd{wd:g}-s{seed}"

    def overrides(self, ds, epochs, lr, wd, depth, seed, **extra):
        cfg = dict(depth_model_config(depth, vocab_size=VOCAB, context_length=tv.context(ds)).to_dict(),
                   name=f"d{depth}-{ds}")
        return dict(model_config=cfg, batch_size=BATCH, num_train_sequences=rows(epochs), num_epochs=float(epochs),
                    learning_rate=lr, weight_decay=wd, pad_token_id=0, num_micro_batches=1,
                    torch_compile_mode="default", run_name=self.name(ds, epochs, lr, wd, depth, seed),
                    model_seed=1000 + seed, batch_order_seed=seed, **self.extra(ds, epochs), **extra)

    def steps(self, p):
        return rows(p[1]) // BATCH * p[1]

    def runs_dir(self):
        return te.runs_dir(self.expt)

    def cells(self):
        return [(tok, ep, d) for tok in self.toks for ep in EPOCHS for d in DEPTHS if self.cell_filter(tok, ep, d)]

    def tickets(self, ds, epochs, depth):
        queue = Path(self.queue).expanduser()
        pattern = re.compile(rf"^\d{{4}}-{re.escape(ds)}-d{depth}-b{BATCH}-{re.escape(tag(epochs))}-e{epochs}"
                             rf"-lr([0-9.e-]+)-wd([0-9.e-]+?)-s(\d+)\.json$")
        out = {}
        for state in tb64.STATE_DIRS:
            folder = queue / state
            for path in folder.glob("*.json") if folder.exists() else []:
                m = pattern.match(path.name)
                if m:
                    out[(float(m.group(1)), float(m.group(2)), int(m.group(3)))] = state
        return out

    def order(self, pts):
        return sorted(pts, key=lambda p: (-self.steps(p) * DEPTH_COST[p[4]], p[0], p[2], p[5]))

    def base_points(self):
        pts = []
        for tok, ep, d in self.cells():
            lr, wd = sp4096_best(ep, d)
            ds = self.dataset(tok, ep)
            if tok in self.seed_only:
                pts += [(ds, ep, lr, wd, d, s) for s in SEEDS]
            else:
                pts += [(ds, ep, x, wd, d, 1) for x in neighbors(lr)]
        return self.order(pts)

    def lr_losses(self, ds, ep, d, wd):
        tk = self.tickets(ds, ep, d)
        first = {lr: st for (lr, w, s), st in tk.items() if s == 1 and w == wd}
        if not first or any(st not in DONE for st in first.values()):
            return None
        out = {}
        for lr, st in first.items():
            v = bpb(self.runs_dir() / self.name(ds, ep, lr, wd, d, 1)) if st == "done" else None
            out[lr] = float("inf") if v is None else v
        return out

    def adaptive_points(self):
        pts = []
        for tok, ep, d in self.cells():
            if tok in self.seed_only:
                continue
            ds = self.dataset(tok, ep)
            wd = sp4096_best(ep, d)[1]
            losses = self.lr_losses(ds, ep, d, wd)
            if losses is None:
                continue
            best = min(losses, key=losses.get)
            i = LR_STEPS.index(best)
            if best == min(losses) and i > 0:
                pts.append((ds, ep, LR_STEPS[i - 1], wd, d, 1))
            elif best == max(losses) and i < len(LR_STEPS) - 1:
                pts.append((ds, ep, LR_STEPS[i + 1], wd, d, 1))
            else:
                pts += [(ds, ep, best, wd, d, s) for s in SEEDS[1:]]
        return self.order(pts)

    def points(self):
        return self.base_points() + self.adaptive_points()

    def all_points(self):
        out = list(self.base_points())
        for tok, ep, d in self.cells():
            ds = self.dataset(tok, ep)
            out += [(ds, ep, lr, wd, d, s) for lr, wd, s in self.tickets(ds, ep, d) if (ds, ep, lr, wd, d, s) not in out]
        return out


def bind(module, recipe):
    module.EXPT, module.QUEUE, module.EXTRA, module.R = recipe.expt, recipe.queue, EXTRA, recipe
    for f in ("name", "overrides", "steps", "points", "all_points", "cells", "runs_dir"):
        setattr(module, f, getattr(recipe, f))
