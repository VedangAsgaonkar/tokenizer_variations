import argparse
import json
import math
import pickle
import socket
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from ilc.sweeps import tokdepth as td
from ilc.sweeps import tokfill as tf
from ilc.sweeps import tokvocab as tv
from ilc.sweeps.tokdepth_report import additive_fit, additive_predict, param_counts
from ilc.sweeps.tokvocab_report import INK, VOCAB_COLOR, fit_points, fmt, fmt_g, git, read_jsonl, style, write_csv

ALPHAS = np.geomspace(0.02, 1.5, 160)
BETAS = np.geomspace(0.02, 1.5, 160)
E_GRID = 200
DIVERGING = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
DEPTH_MARKER = {4: "o", 5: "v", 6: "s", 7: "^", 8: "D"}
MULT_SHADE = {0.5: 0.35, 1: 0.55, 2: 0.75, 4: 1.0}


def cell_specs():
    specs = []
    for v in tv.VOCABS:
        for d in td.DEPTHS:
            specs.append((v, d, 1, td.EXPT, tv.LRS, tv.WDS, lambda lr, wd, v=v, d=d: td.name(v, d, lr, wd)))
        for m in tv.MULTS:
            specs.append((v, 8, m, tv.EXPT, tv.LRS, tv.WDS, lambda lr, wd, v=v, m=m: tv.name(v, m, lr, wd)))
        for d in tf.DEPTHS:
            for m in tf.MULTS:
                specs.append((v, d, m, tf.EXPT, tf.LRS, tf.wd_window(v, d, m),
                              lambda lr, wd, v=v, d=d, m=m: tf.name(v, d, m, lr, wd)))
    return specs


def train_gb(mult):
    row_bytes = np.load(tv.expand(tv.data_dir(4096)) / "train" / "row_bytes.npy", mmap_mode="r")
    return float(np.asarray(row_bytes[:tv.rows(mult)], dtype=np.int64).sum()) / 1e9


def load():
    cells, rows = [], []
    nonemb = {(v, d): param_counts(v, d)[1] / 1e6 for v in tv.VOCABS for d in (4, 5, 6, 7, 8)}
    gb = {m: train_gb(m) for m in (0.5, 1, 2, 4)}
    for v, d, m, expt, lrs, wds, namer in cell_specs():
        runs = []
        for lr in lrs:
            for wd in wds:
                run = tv.expand(tv.ROOT) / expt / "runs" / namer(lr, wd)
                row = dict(name=run.name, expt=expt, vocab=v, depth=d, mult=m, lr=lr, wd=wd, run_dir=str(run),
                           complete=False)
                if (run / "result.pkl").exists():
                    obj = pickle.loads((run / "result.pkl").read_bytes())
                    row.update(complete=True, loss=obj["val_loss"], bpb=obj["val_bpb"], provenance=obj["provenance"])
                runs.append(row)
        rows += runs
        cells.append(dict(vocab=v, depth=d, mult=m, expt=expt, lrs=lrs, wds=wds, n=nonemb[(v, d)], D=gb[m], runs=runs))
    return cells, rows


def fit_cell(cell, drop_worst=False):
    full = len(cell["lrs"]) * len(cell["wds"])
    pts = [(math.log10(r["lr"]), math.log10(r["wd"]), r["bpb"]) for r in cell["runs"] if r["complete"]]
    dropped = None
    if drop_worst:
        if len(pts) != full:
            return None
        dropped = max(pts, key=lambda p: p[2])
        pts.remove(dropped)
    expected = full - 1 if drop_worst else full
    f = fit_points(pts, minimum=6, expected=expected)
    flags = [] if f["n"] == expected else [f"{f['n']} runs"]
    if "log_lr" in f:
        if not math.log10(min(cell["lrs"])) <= f["log_lr"] <= math.log10(max(cell["lrs"])):
            flags.append("LR* outside grid")
        if not math.log10(min(cell["wds"])) <= f["log_wd"] <= math.log10(max(cell["wds"])):
            flags.append("WD* outside grid")
    elif f["n"] >= 6:
        flags.append("no interior minimum")
    f["flag"] = "; ".join(flags)
    if dropped:
        f.update(dropped_lr=10 ** dropped[0], dropped_wd=10 ** dropped[1], dropped=dropped[2])
    return f


def sse_grid(n, d, y, cross=False):
    pn = n[None, :] ** -ALPHAS[:, None]
    pd = d[None, :] ** -BETAS[:, None]
    cols = [np.broadcast_to(pn[:, None, :], (len(ALPHAS), len(BETAS), len(n))),
            np.broadcast_to(pd[None, :, :], (len(ALPHAS), len(BETAS), len(n)))]
    if cross:
        cols.append(cols[0] * cols[1])
    x = np.stack(cols, -1)
    gram = np.einsum("abki,abkj->abij", x, x)
    rhs = np.einsum("abki,k->abi", x, y)
    with np.errstate(all="ignore"):
        coef = np.linalg.solve(gram + 1e-12 * np.eye(x.shape[-1]), rhs[..., None])[..., 0]
        sse = ((np.einsum("abki,abi->abk", x, coef) - y) ** 2).sum(-1)
    bad = (coef[..., 0] < 0) | (coef[..., 1] < 0) | ~np.isfinite(sse)
    sse[bad] = np.inf
    return sse, coef


KAPLAN_AD = np.geomspace(0.05, 2.0, 160)
KAPLAN_RATIO = np.geomspace(0.05, 3.0, 160)
KAPLAN_MODELS = {"free α_N, free α_D": 13, "free α_N, shared α_D": 11, "shared α_N, shared α_D": 9}


def kaplan_grid(n, d, y):
    if np.any(y <= 0):
        return None
    shape = (len(KAPLAN_AD), len(KAPLAN_RATIO), len(n))
    z = y[None, :] ** (1 / KAPLAN_AD[:, None])
    weight = (KAPLAN_AD[:, None] * z ** (KAPLAN_AD[:, None] - 1)) ** 2
    pn = np.broadcast_to((n[None, :] ** -KAPLAN_RATIO[:, None])[None], shape)
    pd = np.broadcast_to((1 / d)[None, None, :], shape)
    zz = np.broadcast_to(z[:, None, :], shape)
    ww = np.broadcast_to(weight[:, None, :], shape)
    a11 = (ww * pn * pn).sum(-1)
    a22 = (ww * pd * pd).sum(-1)
    a12 = (ww * pn * pd).sum(-1)
    b1 = (ww * pn * zz).sum(-1)
    b2 = (ww * pd * zz).sum(-1)
    det = a11 * a22 - a12 ** 2
    with np.errstate(all="ignore"):
        u = (a22 * b1 - a12 * b2) / det
        w = (a11 * b2 - a12 * b1) / det
        inner = u[..., None] * pn + w[..., None] * pd
        pred = np.where(inner > 0, inner, np.nan) ** KAPLAN_AD[:, None, None]
        sse = ((pred - y) ** 2).sum(-1)
    sse[(u < 0) | (w < 0) | ~np.isfinite(sse)] = np.inf
    return sse, u, w


def kaplan_params(e, i, j, u, w):
    ad, ratio = KAPLAN_AD[i], KAPLAN_RATIO[j]
    return dict(E=e, alpha_D=float(ad), alpha_N=float(ad * ratio), N_c=float(u ** (1 / ratio)) if u > 0 else 0.0,
                D_c=float(w), u=float(u), ratio=float(ratio))


def kaplan_fits(points):
    lmin = min(p[:, 2].min() for p in points.values())
    best = {k: (np.inf, None) for k in KAPLAN_MODELS}
    for e in np.linspace(0.0, lmin - 1e-3, E_GRID):
        grids = {v: kaplan_grid(p[:, 0], p[:, 1], p[:, 2] - e) for v, p in points.items()}
        if any(g is None for g in grids.values()):
            continue
        total, per = 0.0, {}
        for v, (s, u, w) in grids.items():
            i, j = np.unravel_index(np.argmin(s), s.shape)
            total += s[i, j]
            per[v] = kaplan_params(e, i, j, u[i, j], w[i, j])
        if total < best["free α_N, free α_D"][0]:
            best["free α_N, free α_D"] = (total, dict(E=e, per_vocab=per))
        shared_ad = np.sum([s.min(axis=1) for s, _, _ in grids.values()], axis=0)
        i = int(np.argmin(shared_ad))
        if shared_ad[i] < best["free α_N, shared α_D"][0]:
            per = {}
            for v, (s, u, w) in grids.items():
                j = int(np.argmin(s[i]))
                per[v] = kaplan_params(e, i, j, u[i, j], w[i, j])
            best["free α_N, shared α_D"] = (shared_ad[i], dict(E=e, per_vocab=per))
        both = np.sum([s for s, _, _ in grids.values()], axis=0)
        i, j = np.unravel_index(np.argmin(both), both.shape)
        if both[i, j] < best["shared α_N, shared α_D"][0]:
            best["shared α_N, shared α_D"] = (both[i, j], dict(E=e, per_vocab={
                v: kaplan_params(e, i, j, u[i, j], w[i, j]) for v, (_, u, w) in grids.items()}))
    npts = sum(len(p) for p in points.values())
    out = {}
    for k, (sse, fit) in best.items():
        fit = json.loads(json.dumps(fit, default=float))
        fit.update(sse=float(sse), rms=math.sqrt(sse / npts), params=KAPLAN_MODELS[k], npts=npts)
        out[k] = fit
    return out


def predict_kaplan(fit, v, n, d):
    pv = fit["per_vocab"][str(v)] if str(v) in fit["per_vocab"] else fit["per_vocab"][v]
    inner = pv["u"] * np.asarray(n, dtype=float) ** -pv["ratio"] + pv["D_c"] / np.asarray(d, dtype=float)
    return fit["E"] + inner ** pv["alpha_D"]


MODELS = {"free α, free β": 13, "free α, shared β": 11, "shared α, shared β": 9, "free α, free β, + interaction": 16}


def shared_floor_fits(points):
    vocabs = list(points)
    lmin = min(p[:, 2].min() for p in points.values())
    best = {k: (np.inf, None) for k in MODELS}
    for e in np.linspace(0.0, lmin - 1e-3, E_GRID):
        grids = {v: sse_grid(p[:, 0], p[:, 1], p[:, 2] - e) for v, p in points.items()}
        crosses = {v: sse_grid(p[:, 0], p[:, 1], p[:, 2] - e, cross=True) for v, p in points.items()}
        free = {}
        for v, (g, c) in grids.items():
            i, j = np.unravel_index(np.argmin(g), g.shape)
            free[v] = (g[i, j], ALPHAS[i], BETAS[j], c[i, j])
        total = sum(x[0] for x in free.values())
        if total < best["free α, free β"][0]:
            best["free α, free β"] = (total, dict(E=e, per_vocab={v: dict(alpha=x[1], beta=x[2], A=x[3][0], B=x[3][1])
                                                                     for v, x in free.items()}))
        sb = np.sum([g.min(axis=0) for g, _ in grids.values()], axis=0)
        jb = int(np.argmin(sb))
        if sb[jb] < best["free α, shared β"][0]:
            per = {}
            for v, (g, c) in grids.items():
                i = int(np.argmin(g[:, jb]))
                per[v] = dict(alpha=ALPHAS[i], beta=BETAS[jb], A=c[i, jb, 0], B=c[i, jb, 1])
            best["free α, shared β"] = (sb[jb], dict(E=e, per_vocab=per))
        both = np.sum([g for g, _ in grids.values()], axis=0)
        i, j = np.unravel_index(np.argmin(both), both.shape)
        if both[i, j] < best["shared α, shared β"][0]:
            best["shared α, shared β"] = (both[i, j], dict(E=e, per_vocab={
                v: dict(alpha=ALPHAS[i], beta=BETAS[j], A=c[i, j, 0], B=c[i, j, 1]) for v, (_, c) in grids.items()}))
        cross_total, per = 0.0, {}
        for v, (g, c) in crosses.items():
            i, j = np.unravel_index(np.argmin(g), g.shape)
            cross_total += g[i, j]
            per[v] = dict(alpha=ALPHAS[i], beta=BETAS[j], A=c[i, j, 0], B=c[i, j, 1], C=c[i, j, 2])
        if cross_total < best["free α, free β, + interaction"][0]:
            best["free α, free β, + interaction"] = (cross_total, dict(E=e, per_vocab=per))
    npts = sum(len(p) for p in points.values())
    out = {}
    for k, (sse, fit) in best.items():
        fit = json.loads(json.dumps(fit, default=float))
        fit.update(sse=float(sse), rms=math.sqrt(sse / npts), params=MODELS[k], npts=npts)
        out[k] = fit
    return out


def f_test(small, big):
    s0, s1 = small["sse"], big["sse"]
    df1, df2 = big["params"] - small["params"], big["npts"] - big["params"]
    f = ((s0 - s1) / df1) / (s1 / df2)
    p = (1 + df1 * f / df2) ** (-df2 / 2) if df1 == 2 else None
    return dict(F=f, df1=df1, df2=df2, p=p)


def predict(fit, v, n, d):
    pv = fit["per_vocab"][str(v)] if str(v) in fit["per_vocab"] else fit["per_vocab"][v]
    out = fit["E"] + pv["A"] * np.asarray(n) ** -pv["alpha"] + pv["B"] * np.asarray(d) ** -pv["beta"]
    if "C" in pv:
        out = out + pv["C"] * np.asarray(n) ** -pv["alpha"] * np.asarray(d) ** -pv["beta"]
    return out


def loglog(x, y):
    lx, ly = np.log(x), np.log(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    resid = ly - (slope * lx + intercept)
    dof = max(len(x) - 2, 1)
    se = math.sqrt(float(np.sum(resid ** 2)) / dof / float(np.sum((lx - lx.mean()) ** 2)))
    return -slope, se


def slice_exponents(cells, fit):
    rows = []
    e = fit["E"]
    for v in tv.VOCABS:
        pv = fit["per_vocab"][str(v)] if str(v) in fit["per_vocab"] else fit["per_vocab"][v]
        for d in (4, 6, 8):
            sl = sorted((c for c in cells if c["vocab"] == v and c["depth"] == d and c.get("opt") is not None),
                        key=lambda c: c["D"])
            if len(sl) >= 3:
                y = np.array([c["opt"] - e - pv["A"] * c["n"] ** -pv["alpha"] for c in sl])
                if np.all(y > 0):
                    b, se = loglog(np.array([c["D"] for c in sl]), y)
                    rows.append(dict(kind="β at fixed depth", vocab=v, slice=f"d{d}", value=b, se=se, n=len(sl)))
        for m in (0.5, 1, 2, 4):
            sl = sorted((c for c in cells if c["vocab"] == v and c["mult"] == m and c.get("opt") is not None),
                        key=lambda c: c["n"])
            if len(sl) >= 3:
                y = np.array([c["opt"] - e - pv["B"] * c["D"] ** -pv["beta"] for c in sl])
                if np.all(y > 0):
                    a, se = loglog(np.array([c["n"] for c in sl]), y)
                    rows.append(dict(kind="α at fixed data", vocab=v, slice=f"{m:g}x", value=a, se=se, n=len(sl)))
    return rows


def plot_slices(cells, fit, out, pred=None, name="slices.png", label="shared-floor fit"):
    pred = pred or predict
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), facecolor=INK["surface"])
    for col, v in enumerate(tv.VOCABS):
        color = VOCAB_COLOR[v]
        ax = axes[0][col]
        for d in (4, 6, 8):
            sl = sorted((c for c in cells if c["vocab"] == v and c["depth"] == d and c.get("opt") is not None),
                        key=lambda c: c["D"])
            if not sl:
                continue
            ds = np.linspace(0.9, 8.6, 200)
            ax.plot(ds, pred(fit, v, sl[0]["n"], ds), color=color, linewidth=1.6, alpha=0.35 + 0.3 * (d - 4) / 2)
            ax.plot([c["D"] for c in sl], [c["opt"] for c in sl], linestyle="none", marker=DEPTH_MARKER[d],
                    color=color, markersize=7, markeredgecolor=INK["surface"], label=f"d{d}")
        ax.set_title(f"sp{v}: L* vs data at fixed depth (lines: {label})", fontsize=9)
        ax.set_xlabel("training text (GB)")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"])
        style(ax)
        ax = axes[1][col]
        for m in (0.5, 1, 2, 4):
            sl = sorted((c for c in cells if c["vocab"] == v and c["mult"] == m and c.get("opt") is not None),
                        key=lambda c: c["n"])
            if not sl:
                continue
            ns = np.linspace(3.2, 33, 200)
            ax.plot(ns, pred(fit, v, ns, sl[0]["D"]), color=color, linewidth=1.6, alpha=MULT_SHADE[m])
            ax.plot([c["n"] for c in sl], [c["opt"] for c in sl], linestyle="none", marker="o", color=color,
                    alpha=MULT_SHADE[m], markersize=7, markeredgecolor=INK["surface"], label=f"{m:g}x data")
        ax.set_title(f"sp{v}: L* vs non-embedding size at fixed data", fontsize=9)
        ax.set_xlabel("non-embedding parameters (M)")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"])
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("fitted optimal val bits per byte")
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def plot_residuals(cells, fit, out, pred=None, name="residuals.png", label="shared-floor, free-α, shared-β fit"):
    pred = pred or predict
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), facecolor=INK["surface"])
    lim = max(abs(c["opt"] - float(pred(fit, c["vocab"], c["n"], c["D"]))) for c in cells if c.get("opt") is not None)
    for ax, v in zip(axes, tv.VOCABS):
        grid = np.full((5, 4), np.nan)
        for c in cells:
            if c["vocab"] == v and c.get("opt") is not None:
                grid[[4, 5, 6, 7, 8].index(c["depth"]), [0.5, 1, 2, 4].index(c["mult"])] = \
                    1000 * (c["opt"] - float(pred(fit, v, c["n"], c["D"])))
        ax.imshow(grid, cmap=DIVERGING, vmin=-1000 * lim, vmax=1000 * lim, origin="lower", aspect="auto")
        for (a, b), val in np.ndenumerate(grid):
            if np.isfinite(val):
                ax.text(b, a, f"{val:+.1f}", ha="center", va="center", fontsize=8, color=INK["primary"])
        ax.set_xticks(range(4))
        ax.set_xticklabels(["0.5x", "1x", "2x", "4x"], fontsize=8)
        ax.set_yticks(range(5))
        ax.set_yticklabels([f"d{d}" for d in (4, 5, 6, 7, 8)], fontsize=8)
        ax.set_title(f"sp{v}: L* − fit (millibits per byte)", fontsize=9, color=INK["primary"])
    fig.suptitle(f"Residuals of the {label} (blank = no cell)", fontsize=10,
                 color=INK["primary"])
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cells, rows = load()
    for c in cells:
        f = fit_cell(c)
        c.update(fit=f, opt=f.get("opt"), lr_opt=f.get("lr"), wd_opt=f.get("wd"), flag=f.get("flag", ""),
                 best=f.get("best"), best_lr=f.get("best_lr"), best_wd=f.get("best_wd"), rms=f.get("rms"))
        c["drop"] = fit_cell(c, drop_worst=True)
    done = [r for r in rows if r["complete"]]
    complete_cells = [c for c in cells if c.get("opt") is not None]
    points = {v: np.array([(c["n"], c["D"], c["opt"]) for c in complete_cells if c["vocab"] == v]) for v in tv.VOCABS}
    lines = [
        "# Tokenizer joint scaling grid: d4–d8 x 0.5x–4x (L plus d4/d6 fill)",
        "",
        f"Generated by `ilc/sweeps/tokgrid_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on "
        f"{socket.gethostname().split('.')[0]} from commit `{git('rev-parse', '--short', 'HEAD')}`. Do not hand-edit; "
        f"rerun `pixi run python -m ilc.sweeps.tokgrid_report --out {args.out}`.",
        "",
        f"- Runs complete: {len(done)}/{len(rows)}; cells with a fitted optimum: {len(complete_cells)}/{len(cells)}.",
        f"- Sources: `{td.EXPT}` (d4–d7 at 1x), `{tv.EXPT}` (d8 at 0.5x–4x), `{tf.EXPT}` (d4, d6 at 0.5x, 2x, 4x); "
        f"result objects under `{tv.expand(tv.ROOT)}/<expt>/runs/<run>/result.pkl`, slurm logs under "
        f"`{tv.expand(tv.ROOT)}/<expt>/slurm-logs`.",
        f"- Commits: {', '.join(sorted({r['provenance']['commit'][:7] for r in done})) or '—'}; GPUs: "
        f"{', '.join(sorted({r['provenance']['gpu'] for r in done})) or '—'}.",
        "- Fill cells use the LR grid {1e-3, 3e-3, 1e-2} and WD {0.03, 0.1, 0.3} where the WD* predicted from the "
        "earlier fits was below 0.13, else WD {0.1, 0.3, 1.0}; flags below use each cell's own grid.",
        "",
        "## Per-cell optima (bits per byte)",
        "",
        "| tokenizer | depth | data | N (M) | D (GB) | WD grid | L* | LR* | WD* | best grid (LR, WD) | fit rms | flag | "
        "L* worst run dropped |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in sorted(cells, key=lambda c: (c["vocab"], c["depth"], c["mult"])):
        d = c["drop"] or {}
        lines.append(f"| sp{c['vocab']} | d{c['depth']} | {c['mult']:g}x | {c['n']:.2f} | {c['D']:.2f} | "
                     f"{'/'.join(f'{w:g}' for w in c['wds'])} | {fmt(c.get('opt'))} | {fmt_g(c.get('lr_opt'))} | "
                     f"{fmt_g(c.get('wd_opt'))} | {fmt(c.get('best'))} ({fmt_g(c.get('best_lr'))}, {fmt_g(c.get('best_wd'))}) | "
                     f"{fmt(c.get('rms'), 5)} | {c.get('flag', '')} | {fmt(d.get('opt'))} |")
    result = dict(cells=[{k: v for k, v in c.items() if k not in ("runs", "fit", "drop")} for c in cells])
    if all(len(p) >= 8 for p in points.values()):
        fits = shared_floor_fits(points)
        result["joint"] = fits
        independent = {}
        for v, p in points.items():
            independent[v] = additive_fit(p[:, 0], p[:, 1], p[:, 2])
        result["independent"] = independent
        base = fits["free α, shared β"]
        result["slices"] = slice_exponents(complete_cells, base)
        plot_slices(complete_cells, base, out)
        plot_residuals(complete_cells, base, out)
        lines += ["", "## Joint fits L = E + A·N^(−α) + B·D^(−β)", "",
                  "N = non-embedding parameters (M), D = GB of training text, L* = nine-run fitted optimum per cell. "
                  "Shared-floor models fit all tokenizers together with one E (bits per byte of the same text), by "
                  "profiling E on a grid and, at each E, grid-searching the exponents with least squares for the "
                  "amplitudes (A, B ≥ 0).", "",
                  "| model | params | E | sp1024 α / β | sp4096 α / β | sp16384 α / β | fit rms |",
                  "|---|---|---|---|---|---|---|"]
        lines.append("| independent per tokenizer (5 each) | 15 | "
                     + ", ".join(f"{independent[v]['E']:.3f}" for v in tv.VOCABS) + " | "
                     + " | ".join(f"{independent[v]['alpha']:.3f} / {independent[v]['beta']:.3f}" for v in tv.VOCABS)
                     + " | " + fmt(math.sqrt(sum(independent[v]['rms'] ** 2 * len(points[v]) for v in tv.VOCABS)
                                             / sum(len(p) for p in points.values())), 5) + " |")
        for name, f in fits.items():
            pv = {int(k): x for k, x in f["per_vocab"].items()}
            extra = "".join(f", C={pv[v]['C']:+.3f}" for v in tv.VOCABS) if "C" in pv[tv.VOCABS[0]] else ""
            lines.append(f"| shared E, {name} | {f['params']} | {f['E']:.3f} | "
                         + " | ".join(f"{pv[v]['alpha']:.3f} / {pv[v]['beta']:.3f}" for v in tv.VOCABS)
                         + f" | {f['rms']:.5f}{extra} |")
        tests = [("shared α, shared β", "free α, shared β", "do tokenizers need their own model-size exponent α?"),
                 ("free α, shared β", "free α, free β", "do tokenizers need their own data exponent β?"),
                 ("free α, free β", "free α, free β, + interaction",
                  "is there an N x D interaction beyond the additive form (C·N^(−α)·D^(−β) per tokenizer)?")]
        lines += ["", "| question | F | df | p |", "|---|---|---|---|"]
        result["tests"] = []
        for small, big, q in tests:
            t = f_test(fits[small], fits[big])
            result["tests"].append(dict(small=small, big=big, **t))
            lines.append(f"| {q} | {t['F']:.2f} | ({t['df1']}, {t['df2']}) | "
                         + (f"{t['p']:.3g}" if t["p"] is not None else "—") + " |")
        lines += ["", "p values use the exact F(2, ν) tail (df1 = 2); the interaction test has df1 = 3 and is reported "
                  "as F only (F above about 3 is notable at these df).", "",
                  "## Additivity check: exponents per slice", "",
                  "With E and the other term taken from the shared-floor, free-α, shared-β fit, each slice is fitted "
                  "as a pure power law in its own variable (± is the regression standard error). Under the additive "
                  "form, β should not depend on depth and α should not depend on data size.", "",
                  "| tokenizer | exponent | " + " | ".join(["d4", "d6", "d8"]) + " | | " +
                  " | ".join(["0.5x", "1x", "2x", "4x"]) + " |", "|---|---|---|---|---|---|---|---|---|---|"]
        for v in tv.VOCABS:
            b = {r["slice"]: r for r in result["slices"] if r["vocab"] == v and r["kind"].startswith("β")}
            a = {r["slice"]: r for r in result["slices"] if r["vocab"] == v and r["kind"].startswith("α")}
            lines.append(f"| sp{v} | β per depth; α per data size | "
                         + " | ".join(f"{b[s]['value']:.3f} ± {b[s]['se']:.3f}" if s in b else "—" for s in ("d4", "d6", "d8"))
                         + " | | "
                         + " | ".join(f"{a[s]['value']:.3f} ± {a[s]['se']:.3f}" if s in a else "—"
                                      for s in ("0.5x", "1x", "2x", "4x")) + " |")
        lines += ["", "![slices](slices.png)", "", "![residuals](residuals.png)", ""]
        kaplan = kaplan_fits(points)
        result["kaplan"] = kaplan
        kbase = kaplan["free α_N, shared α_D"]
        plot_slices(complete_cells, kbase, out, pred=predict_kaplan, name="slices_kaplan.png",
                    label="Kaplan fit, shared E and α_D")
        plot_residuals(complete_cells, kbase, out, pred=predict_kaplan, name="residuals_kaplan.png",
                       label="Kaplan fit (shared E, free α_N, shared α_D)")
        lines += ["## Kaplan form L = E + [(N_c/N)^(α_N/α_D) + D_c/D]^α_D", "",
                  "Kaplan et al. (2020) joint form with an added shared floor E. α_N is the model-size exponent at "
                  "unlimited data and α_D the data exponent at unlimited model size; the bracket couples N and D, so "
                  "the effective data exponent at a fixed model size changes with N. Fitted on the same 41 cells: grid "
                  "over E, α_D and α_N/α_D, with (N_c^(α_N/α_D), D_c) from weighted least squares on "
                  "(L − E)^(1/α_D) (weights from the delta method) and the error scored on L itself. Same parameter "
                  "counts as the additive models (13 / 11 / 9).", "",
                  "| model | params | E | sp1024 α_N / α_D | sp4096 α_N / α_D | sp16384 α_N / α_D | N_c (M) | D_c (GB) | "
                  "fit rms |", "|---|---|---|---|---|---|---|---|---|"]
        for name, f in kaplan.items():
            pv = {int(k): x for k, x in f["per_vocab"].items()}
            lines.append(f"| {name} | {f['params']} | {f['E']:.3f} | "
                         + " | ".join(f"{pv[v]['alpha_N']:.3f} / {pv[v]['alpha_D']:.3f}" for v in tv.VOCABS) + " | "
                         + ", ".join(f"{pv[v]['N_c']:.3g}" for v in tv.VOCABS) + " | "
                         + ", ".join(f"{pv[v]['D_c']:.3g}" for v in tv.VOCABS) + f" | {f['rms']:.5f} |")
        ktests = [("shared α_N, shared α_D", "free α_N, shared α_D", "do tokenizers need their own α_N?"),
                  ("free α_N, shared α_D", "free α_N, free α_D", "do tokenizers need their own α_D?")]
        lines += ["", "| question | F | df | p |", "|---|---|---|---|"]
        result["kaplan_tests"] = []
        for small, big, q in ktests:
            t = f_test(kaplan[small], kaplan[big])
            result["kaplan_tests"].append(dict(small=small, big=big, **t))
            lines.append(f"| {q} | {t['F']:.2f} | ({t['df1']}, {t['df2']}) | {t['p']:.3g} |")
        add13, add16, kap13 = fits["free α, free β"], fits["free α, free β, + interaction"], kaplan["free α_N, free α_D"]
        lines += ["", f"Comparison at equal parameter count (13): additive rms {add13['rms']:.5f}, Kaplan rms "
                  f"{kap13['rms']:.5f}; the additive form with an explicit interaction term (16 parameters) has rms "
                  f"{add16['rms']:.5f}.", "", "![Kaplan slices](slices_kaplan.png)", "",
                  "![Kaplan residuals](residuals_kaplan.png)", ""]
    else:
        lines += ["", f"Joint fits wait for all cells: {', '.join(f'sp{v} {len(p)}/14' for v, p in points.items())}.", ""]
    (out / "tokgrid.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    write_csv(out / "runs.csv", [dict(r, **{k: r.get("provenance", {}).get(k) for k in ("node", "gpu", "commit", "job_id",
                                                                                        "run_id")}) for r in rows],
              ["name", "expt", "vocab", "depth", "mult", "lr", "wd", "complete", "loss", "bpb", "node", "gpu", "commit",
               "job_id", "run_id", "run_dir"])
    events = []
    for r in rows:
        logs = tv.expand(tv.ROOT) / r["expt"] / "slurm-logs"
        for e in read_jsonl(Path(r["run_dir"]) / "attempts.jsonl"):
            rid, jid = e.get("run_id", ""), e.get("job_id", "")
            events.append(dict(name=r["name"], expt=r["expt"], event=e["event"], run_id=rid, job_id=jid,
                               node=e.get("node"), gpu=e.get("gpu"), commit=e.get("commit"), elapsed=e.get("elapsed"),
                               val_bpb=e.get("val_bpb"), error=e.get("error", ""),
                               time=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["time"])),
                               stdout_log=str(logs / f"{rid}_{jid}.out"), args_file=str(logs / f"{rid}.args.json"),
                               lock_file=str(logs / f"{rid}.pixi.lock"), run_dir=r["run_dir"]))
    write_csv(out / "provenance.csv", events, list(events[0]) if events else ["name"])
    lines += ["## Notes", "", "- Single seed per run; L* comes from a 3x3 LR x WD grid per cell, so per-cell L* error "
              "is dominated by the quadratic read-out, not seed noise.",
              "- The slice exponents are conditional on the joint fit's E and the other term; they are a diagnostic of "
              "additivity, not independent measurements."]
    (out / "tokgrid_report.md").write_text("\n".join(lines) + "\n")
    print(out / "tokgrid_report.md")


if __name__ == "__main__":
    main()
