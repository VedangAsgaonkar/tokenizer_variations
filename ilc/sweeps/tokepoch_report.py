import argparse
import csv
import functools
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

from ilc.sweeps import tokepoch as te
from ilc.sweeps import tokepochd as ted
from ilc.sweeps import tokvocab as tv
from ilc.sweeps.tokdepth_report import param_counts
from ilc.sweeps.tokgrid_report import fit_cell
from ilc.sweeps.tokvocab_report import INK, SEQ, VOCAB_COLOR, fmt, fmt_g, git, read_jsonl, style, write_csv

WD_SHADE = {0.1: 0.25, 0.3: 0.45, 1.0: 0.65, 3.0: 0.85, 10.0: 1.0}
POOR_RMS = 0.01
SOURCES = ((te, (te.DEPTH,), te.LRS, te.WDS), (ted, ted.DEPTHS, ted.LRS, ted.WDS))
DEPTHS = sorted(d for s in SOURCES for d in s[1])


@functools.cache
def nonemb(vocab, depth):
    return param_counts(vocab, depth)[1]


def load():
    cells, rows = [], []
    for mod, depths, lrs, wds in SOURCES:
        for d in depths:
            for v in te.VOCABS:
                for ep in te.EPOCHS:
                    runs = []
                    for lr in lrs:
                        for wd in wds:
                            run = te.runs_dir(mod.EXPT) / te.name(v, ep, lr, wd, d)
                            row = dict(name=run.name, expt=mod.EXPT, depth=d, vocab=v, epochs=ep, lr=lr, wd=wd,
                                       run_dir=str(run), complete=False)
                            if (run / "result.pkl").exists():
                                obj = pickle.loads((run / "result.pkl").read_bytes())
                                hist = [h for h in obj["history"] if h.get("val_bpb") is not None]
                                best = min(hist, key=lambda h: h["val_bpb"]) if hist else None
                                row.update(complete=True, loss=obj["val_loss"], bpb=obj["val_bpb"],
                                           provenance=obj["provenance"], history=obj["history"],
                                           best_bpb=best["val_bpb"] if best else None,
                                           best_step=best["step"] if best else None,
                                           total_steps=obj["history"][-1]["total_steps"],
                                           final_train=obj["history"][-1]["train_loss"], data=obj["data"])
                            runs.append(row)
                    rows += runs
                    cells.append(dict(depth=d, vocab=v, epochs=ep, lrs=lrs, wds=wds, runs=runs))
    cells.sort(key=lambda c: (c["depth"], c["vocab"], c["epochs"]))
    return cells, rows


def find(cells, depth, vocab, epochs):
    return next(c for c in cells if (c["depth"], c["vocab"], c["epochs"]) == (depth, vocab, epochs))


def local_window(cell, key="bpb"):
    done = [r for r in cell["runs"] if r["complete"] and r.get(key) is not None]
    if not done:
        return cell, ""
    lrs_all, wds_all = list(cell["lrs"]), list(cell["wds"])
    best = min(done, key=lambda r: r[key])
    i, j = lrs_all.index(best["lr"]), wds_all.index(best["wd"])
    i0 = min(max(i - 1, 0), len(lrs_all) - 3)
    j0 = min(max(j - 1, 0), len(wds_all) - 3)
    lrs, wds = tuple(lrs_all[i0:i0 + 3]), tuple(wds_all[j0:j0 + 3])
    edge = [f"best {name} on grid edge" for name, k, n in (("LR", i, len(lrs_all)), ("WD", j, len(wds_all)))
            if k in (0, n - 1)]
    runs = [dict(r, bpb=r.get(key)) for r in cell["runs"] if r["lr"] in lrs and r["wd"] in wds]
    return dict(cell, lrs=lrs, wds=wds, runs=runs), "; ".join(edge)


def joined(*parts):
    return "; ".join(p for p in parts if p)


def product_exp(r):
    return round(2 * math.log10(r["lr"] * r["wd"])) / 2


PRODUCT_EXPS = sorted({product_exp(dict(lr=lr, wd=wd)) for _, _, lrs, wds in SOURCES for lr in lrs for wd in wds})


def exp_label(e):
    return f"{10 ** e:.0e}".replace("e-0", "e-")


def diagonals(cell, key="bpb"):
    done = [r for r in cell["runs"] if r["complete"] and r.get(key) is not None]
    by = {}
    for r in done:
        by.setdefault(product_exp(r), []).append(r)
    mins = {e: min(r[key] for r in rs) for e, rs in by.items()}
    if not mins:
        return dict(mins={}, best=None, ridge=[])
    best = min(mins, key=mins.get)
    return dict(mins=mins, best=best, ridge=sorted(by[best], key=lambda r: r["lr"]))


def best_run(cell):
    done = [r for r in cell["runs"] if r["complete"]]
    return min(done, key=lambda r: r["bpb"]) if done else None


def training_code_diff(commits):
    if len(commits) < 2:
        return ""
    paths = ["--", ".", ":(exclude)ilc/sweeps", ":(exclude)ilc/submit.py", ":(exclude)tests"]
    return "\n".join(filter(None, (git("diff", "--stat", commits[0], c, *paths) for c in commits[1:])))


def reference_unique(fits_csv):
    out = {}
    if fits_csv and Path(fits_csv).exists():
        for r in csv.DictReader(open(fits_csv)):
            if r["opt"]:
                out[(int(r["vocab"]), float(r["mult"]))] = float(r["opt"])
    return out


def reference_depth(fits_csv):
    out = {}
    if fits_csv and Path(fits_csv).exists():
        for r in csv.DictReader(open(fits_csv)):
            if r["opt"]:
                out[(int(r["vocab"]), int(r["depth"]))] = float(r["opt"])
    return out


def plot_grids(cells, out, key, depth, fname, title):
    sub = [c for c in cells if c["depth"] == depth]
    fig, axes = plt.subplots(len(te.VOCABS), len(te.EPOCHS), figsize=(13, 9.5), facecolor=INK["surface"])
    for i, v in enumerate(te.VOCABS):
        vals = [r[key] for c in sub if c["vocab"] == v for r in c["runs"] if r["complete"] and r.get(key) is not None]
        lo, hi = (np.percentile(vals, 2), np.percentile(vals, 90)) if vals else (0, 1)
        for j, ep in enumerate(te.EPOCHS):
            ax = axes[i][j]
            c = find(cells, depth, v, ep)
            lrs, wds = list(c["lrs"]), list(c["wds"])
            grid = np.full((len(wds), len(lrs)), np.nan)
            for r in c["runs"]:
                if r["complete"] and r.get(key) is not None:
                    grid[wds.index(r["wd"]), lrs.index(r["lr"])] = r[key]
            ax.imshow(np.clip(grid, lo, hi), cmap=SEQ.reversed(), vmin=lo, vmax=hi, origin="lower", aspect="auto")
            finite = grid[np.isfinite(grid)]
            for (a, b), val in np.ndenumerate(grid):
                if np.isfinite(val):
                    dark = (min(val, hi) - lo) / max(hi - lo, 1e-12) < 0.5
                    ax.text(b, a, f"{val:.3f}", ha="center", va="center", fontsize=7,
                            color="#ffffff" if dark else INK["primary"],
                            fontweight="bold" if val == finite.min() else "normal")
            ax.set_xticks(range(len(lrs)))
            ax.set_xticklabels([f"{x:g}" for x in lrs], fontsize=7)
            ax.set_yticks(range(len(wds)))
            ax.set_yticklabels([f"{x:g}" for x in wds], fontsize=7)
            ax.set_title(f"d{depth} sp{v}, {ep} epoch{'s' if ep > 1 else ''}", fontsize=9, color=INK["primary"])
            if i == len(te.VOCABS) - 1:
                ax.set_xlabel("LR", fontsize=8, color=INK["secondary"])
            if j == 0:
                ax.set_ylabel("WD", fontsize=8, color=INK["secondary"])
    fig.suptitle(title, fontsize=10, color=INK["primary"])
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


def plot_curves(cells, out, depth):
    fig, axes = plt.subplots(2, len(te.VOCABS), figsize=(15, 8), facecolor=INK["surface"])
    for col, v in enumerate(te.VOCABS):
        color = VOCAB_COLOR[v]
        ax = axes[0][col]
        for ep in te.EPOCHS:
            best = best_run(find(cells, depth, v, ep))
            if best is None:
                continue
            hist = [h for h in best["history"] if h.get("val_bpb") is not None]
            xs = [h["step"] / h["total_steps"] * ep for h in hist]
            ax.plot(xs, [h["val_bpb"] for h in hist], color=color, linewidth=2, alpha={1: 0.4, 4: 0.7, 16: 1.0}[ep],
                    label=f"{ep} ep (lr {best['lr']:g}, wd {best['wd']:g})")
        ax.set_title(f"d{depth} sp{v}: val bits/byte of the best run per epoch count", fontsize=9)
        ax.set_xlabel("epochs completed")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"])
        style(ax)
        ax = axes[1][col]
        c = find(cells, depth, v, 16)
        best = best_run(c)
        if best is not None:
            for r in sorted((r for r in c["runs"] if r["complete"] and r["lr"] == best["lr"]), key=lambda r: r["wd"]):
                hist = [h for h in r["history"] if h.get("val_bpb") is not None]
                ax.plot([h["step"] / h["total_steps"] * 16 for h in hist], [h["val_bpb"] for h in hist], color=color,
                        alpha=WD_SHADE[r["wd"]], linewidth=1.8, label=f"wd {r['wd']:g}")
            ax.set_title(f"d{depth} sp{v}, 16 epochs at LR {best['lr']:g}: effect of weight decay", fontsize=9)
        ax.set_xlabel("epochs completed")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"])
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("val bits per byte")
    lows = [r["best_bpb"] for c in cells if c["depth"] == depth for r in c["runs"] if r["complete"]]
    if lows:
        for ax in axes.ravel():
            ax.set_ylim(min(lows) - 0.02, min(lows) + 0.45)
    fig.tight_layout()
    fig.savefig(out / f"curves_d{depth}.png", dpi=150)
    plt.close(fig)


def plot_diagonals(cells, out):
    depths = [d for d in DEPTHS if any(c["diag"]["best"] is not None for c in cells if c["depth"] == d)]
    if not depths:
        return
    fig, axes = plt.subplots(len(depths), len(te.EPOCHS), figsize=(15, 3.2 * len(depths)), facecolor=INK["surface"],
                             squeeze=False)
    for i, d in enumerate(depths):
        for j, ep in enumerate(te.EPOCHS):
            ax = axes[i][j]
            lows = []
            for v in te.VOCABS:
                mins = find(cells, d, v, ep)["diag"]["mins"]
                xs = [e for e in PRODUCT_EXPS if e in mins]
                if xs:
                    ax.plot(xs, [mins[e] for e in xs], color=VOCAB_COLOR[v], marker="o", markersize=7, linewidth=2,
                            label=f"sp{v}")
                    lows.append(min(mins.values()))
            if lows:
                ax.set_ylim(min(lows) - 0.02, min(lows) + 0.3)
            ax.set_xticks(PRODUCT_EXPS)
            ax.set_xticklabels([exp_label(e) for e in PRODUCT_EXPS], fontsize=7)
            ax.set_title(f"d{d}, {ep} epoch{'s' if ep > 1 else ''}: best run on each LR x WD diagonal", fontsize=9)
            if i == len(depths) - 1:
                ax.set_xlabel("LR x WD")
            if j == 0:
                ax.set_ylabel("final val bits per byte")
            ax.get_legend_handles_labels()[0] and ax.legend(frameon=False, fontsize=7, labelcolor=INK["secondary"])
            style(ax)
    fig.tight_layout()
    fig.savefig(out / "diagonals.png", dpi=150)
    plt.close(fig)


def plot_summary(cells, out):
    fig, axes = plt.subplots(2, len(te.EPOCHS), figsize=(15, 8), facecolor=INK["surface"])
    offset = {v: k - 1 for k, v in enumerate(te.VOCABS)}
    for j, ep in enumerate(te.EPOCHS):
        for v in te.VOCABS:
            pts = [(nonemb(v, c["depth"]), best_run(c)["bpb"], c["diag"]["best"]) for c in cells
                   if c["vocab"] == v and c["epochs"] == ep and best_run(c) is not None]
            if not pts:
                continue
            color = VOCAB_COLOR[v]
            axes[0][j].plot([p[0] for p in pts], [p[1] for p in pts], color=color, marker="o", markersize=7,
                            linewidth=2, label=f"sp{v}")
            axes[1][j].plot([p[0] * 1.04 ** offset[v] for p in pts], [10 ** p[2] for p in pts], color=color,
                            marker="o", markersize=7, linewidth=2, label=f"sp{v}")
        for i, (title, ylab) in enumerate(((f"{ep} epoch{'s' if ep > 1 else ''}: best grid run", "final val bits per byte"),
                                           (f"{ep} epoch{'s' if ep > 1 else ''}: best LR x WD diagonal",
                                            "LR x WD (points offset horizontally by tokenizer)"))):
            ax = axes[i][j]
            ax.set_xscale("log")
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("non-embedding parameters")
            if j == 0:
                ax.set_ylabel(ylab)
            ax.get_legend_handles_labels()[0] and ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"])
            style(ax)
        axes[1][j].set_yscale("log")
        axes[1][j].set_ylim(10 ** -3.75, 10 ** -1.75)
        axes[1][j].set_yticks([10 ** e for e in PRODUCT_EXPS if -3.5 <= e <= -2])
        axes[1][j].set_yticklabels([exp_label(e) for e in PRODUCT_EXPS if -3.5 <= e <= -2])
        axes[1][j].minorticks_off()
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--unique-fits", default="")
    parser.add_argument("--depth-fits", default="")
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cells, rows = load()
    for c in cells:
        n_done = sum(r["complete"] for r in c["runs"])
        win, edge = local_window(c, "bpb")
        f = fit_cell(win)
        partial = "" if n_done == len(c["runs"]) else f"{n_done}/{len(c['runs'])} runs"
        poor = f"fit rms > {POOR_RMS:g}: use the best grid run" if (f.get("rms") or 0) > POOR_RMS else ""
        c.update(diag=diagonals(c), best_diag=diagonals(c, "best_bpb"), n=n_done,
                 opt=f.get("opt"), lr_opt=f.get("lr"), wd_opt=f.get("wd"), rms=f.get("rms"),
                 flag=joined(partial, edge, f.get("flag", ""), poor), window_lrs=win["lrs"], window_wds=win["wds"])
    done = [r for r in rows if r["complete"]]
    present = [d for d in DEPTHS if any(r["depth"] == d for r in done)]
    for d in present:
        plot_grids(cells, out, "bpb", d, f"grids_final_d{d}.png", f"d{d}: final val bits per byte (bold = best in "
                   "cell); colour clipped at the 90th percentile within a row")
        plot_curves(cells, out, d)
    plot_diagonals(cells, out)
    plot_summary(cells, out)
    ref = reference_unique(args.unique_fits)
    dref = reference_depth(args.depth_fits)
    commits = sorted({r["provenance"]["commit"] for r in done},
                     key=lambda h: int(git("show", "-s", "--format=%ct", h) or 0))
    gpus = sorted({r["provenance"]["gpu"] for r in done})
    logs = {mod.EXPT: tv.expand(tv.ROOT) / mod.EXPT / "slurm-logs" for mod, *_ in SOURCES}
    lines = [
        "# Data-constrained d4-d8: 30,000 rows (0.05x), batch 16, 1 / 4 / 16 epochs",
        "",
        f"Generated by `ilc/sweeps/tokepoch_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on "
        f"{socket.gethostname().split('.')[0]} from commit `{git('rev-parse', '--short', 'HEAD')}`. Do not hand-edit; "
        f"rerun `pixi run python -m ilc.sweeps.tokepoch_report --out {args.out} --unique-fits {args.unique_fits} "
        f"--depth-fits {args.depth_fits}`.",
        "",
        f"- Runs complete: {len(done)}/{len(rows)} "
        + "(" + ", ".join(f"d{d} {sum(r['depth'] == d for r in done)}/{sum(r['depth'] == d for r in rows)}"
                          for d in DEPTHS) + ").",
    ]
    for mod, depths, lrs, wds in SOURCES:
        lines.append(f"- {', '.join(f'd{d}' for d in depths)} (`{mod.EXPT}`): LR {{{', '.join(f'{x:g}' for x in lrs)}}} x "
                     f"WD {{{', '.join(f'{x:g}' for x in wds)}}}; result objects `{te.runs_dir(mod.EXPT)}/<run>/result.pkl`, "
                     f"slurm logs `{logs[mod.EXPT]}`.")
    lines += [
        f"- Commits: {', '.join(h[:7] for h in commits) or '—'}; GPUs: {', '.join(gpus) or '—'} (per-cell split below).",
        "",
        "## Setup",
        "",
        "Depth-scaled models as in the depth sweep (d8 = width 512; width 64 x depth), batch 16, the first 30,000 rows of "
        "the seed-42 order (0.05x of the default 600,000; 1,875 steps per epoch), repeated 1, 4 or 16 times in the "
        "same batch order each epoch (course trainer behaviour), 1% warmup then linear decay over the whole run, single "
        "seed. d8 used LR {3e-4..1e-2} x WD {0.1..10}; d4-d7 use the 3 x 4 block LR {1e-3, 3e-3, 1e-2} x WD "
        "{0.1, 0.3, 1, 3} (the d8 optimum never sat at LR 3e-4 or WD 10). Loss is val bits per byte on the usual 1,000 "
        "rows, at the end of the run (the tuning target). Fits: quadratic in (log10 LR, log10 WD) over the 3x3 block "
        "around the best run. Low loss lies along diagonals LR x WD = const, which a 3x3 quadratic often misses: fits "
        f"with rms > {POOR_RMS:g} are flagged, and there the best grid run is the number to use.",
        "",
        "## Best grid run (final val bits per byte)",
        "",
        "| tokenizer | epochs | " + " | ".join(f"d{d}" for d in DEPTHS) + " |",
        "|---|---|" + "---|" * len(DEPTHS),
    ]
    for v in te.VOCABS:
        for ep in te.EPOCHS:
            vals = []
            for d in DEPTHS:
                c = find(cells, d, v, ep)
                b = best_run(c)
                part = "" if c["n"] == len(c["runs"]) else f" [{c['n']}/{len(c['runs'])} runs]"
                vals.append(f"{b['bpb']:.4f} ({b['lr']:g}, {b['wd']:g}){part}" if b else "—")
            lines.append(f"| sp{v} | {ep} | " + " | ".join(vals) + " |")
    ranks = []
    for d in DEPTHS:
        for ep in te.EPOCHS:
            bs = [(best_run(find(cells, d, v, ep)), v) for v in te.VOCABS]
            if all(find(cells, d, v, ep)["n"] == len(find(cells, d, v, ep)["runs"]) for v in te.VOCABS):
                ranks.append(f"d{d} {ep} ep: " + " < ".join(f"sp{v}" for b, v in sorted(bs, key=lambda x: x[0]["bpb"])))
    if ranks:
        lines += ["", "Tokenizer order (best first) per depth and epoch count: " + "; ".join(ranks) + "."]
    if dref or ref:
        parts = []
        if dref:
            parts.append("1x unique data by depth: " + "; ".join(
                f"sp{v}: " + ", ".join(f"d{d} {fmt(dref.get((v, d)))}" for d in DEPTHS) for v in te.VOCABS))
        if ref:
            parts.append("d8 at 0.5x unique: " + ", ".join(f"sp{v} {fmt(ref.get((v, 0.5)))}" for v in te.VOCABS))
        lines += ["", "Reference, single pass over unique data at batch 64 (fitted optima, bits per byte): "
                  + ". ".join(parts) + ". 16 epochs here = 0.8x of the default token count, repeated."]
    lines += ["", "![summary](summary.png)", "", "## LR x WD diagonals", "",
              "Best final bits per byte among the runs on each diagonal LR x WD = const (grid points are half a decade "
              "apart, so each diagonal holds 1-4 runs). 'T x LR x WD' uses the best diagonal and T = total steps. "
              "'Along the best diagonal' lists every run on it as LR / WD: bits per byte.", "",
              "| depth | tokenizer | epochs | " + " | ".join(exp_label(e) for e in PRODUCT_EXPS)
              + " | best LR x WD | T x LR x WD | along the best diagonal |",
              "|---|---|---|" + "---|" * len(PRODUCT_EXPS) + "---|---|---|"]
    overfit = []
    for c in cells:
        d = c["diag"]
        if d["best"] is None:
            continue
        T = next(r["total_steps"] for r in c["runs"] if r["complete"])
        vals = [("**" + fmt(d["mins"][e]) + "**" if e == d["best"] else fmt(d["mins"][e])) if e in d["mins"] else "—"
                for e in PRODUCT_EXPS]
        lines.append(f"| d{c['depth']} | sp{c['vocab']} | {c['epochs']} | " + " | ".join(vals)
                     + f" | {exp_label(d['best'])} | {T * 10 ** d['best']:.1f} | "
                     + ", ".join(f"{r['lr']:g} / {r['wd']:g}: {r['bpb']:.4f}" for r in d["ridge"]) + " |")
        b = best_run(c)
        if b and b["best_bpb"] < b["bpb"] - 1e-9:
            overfit.append(f"d{c['depth']} sp{c['vocab']} {c['epochs']} ep: final {b['bpb']:.4f} vs best "
                           f"{b['best_bpb']:.4f} at step {b['best_step']}/{b['total_steps']}")
    lines += ["", "Best grid run whose final loss is above its best loss during training: "
              + ("; ".join(overfit) if overfit else "none (no overfitting at the tuned point in any complete cell)") + ".",
              "", "![diagonals](diagonals.png)", "", "## Quadratic fits per cell", "",
              "| depth | tokenizer | epochs | runs | L* | LR* | WD* | best grid run (LR, WD) | fit rms | flag |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        b = best_run(c)
        lines.append(f"| d{c['depth']} | sp{c['vocab']} | {c['epochs']} | {c['n']}/{len(c['runs'])} | {fmt(c.get('opt'))} | "
                     f"{fmt_g(c.get('lr_opt'))} | {fmt_g(c.get('wd_opt'))} | "
                     + (f"{b['bpb']:.4f} ({b['lr']:g}, {b['wd']:g})" if b else "—")
                     + f" | {fmt(c.get('rms'), 5)} | {c.get('flag', '')} |")
    lines += ["", "## Hardware per cell", "", "Runs per GPU type as " + " / ".join(gpus) + ".", "",
              "| depth | tokenizer | " + " | ".join(f"{ep} ep" for ep in te.EPOCHS) + " |",
              "|---|---|" + "---|" * len(te.EPOCHS)]
    for d in DEPTHS:
        for v in te.VOCABS:
            vals = []
            for ep in te.EPOCHS:
                rs = [r for r in find(cells, d, v, ep)["runs"] if r["complete"]]
                vals.append(" / ".join(str(sum(r["provenance"]["gpu"] == g for r in rs)) for g in gpus) if rs else "—")
            lines.append(f"| d{d} | sp{v} | " + " | ".join(vals) + " |")
    lines += [""]
    for d in present:
        lines += [f"![d{d} curves](curves_d{d}.png)", "", f"![d{d} grids](grids_final_d{d}.png)", ""]
    lines += ["## All runs (final / best-during-training bits per byte)", ""]
    for d in DEPTHS:
        for v in te.VOCABS:
            c0 = find(cells, d, v, te.EPOCHS[0])
            lines += [f"### d{d} sp{v}", "", "| epochs | LR | " + " | ".join(f"WD {w:g}" for w in c0["wds"]) + " |",
                      "|---|---|" + "---|" * len(c0["wds"])]
            for ep in te.EPOCHS:
                c = find(cells, d, v, ep)
                for lr in c["lrs"]:
                    vals = []
                    for wd in c["wds"]:
                        r = next(r for r in c["runs"] if (r["lr"], r["wd"]) == (lr, wd))
                        vals.append(f"{r['bpb']:.4f} / {r['best_bpb']:.4f}" if r["complete"] else "—")
                    lines.append(f"| {ep} | {lr:g} | " + " | ".join(vals) + " |")
            lines.append("")
    events = []
    for r in rows:
        for e in read_jsonl(Path(r["run_dir"]) / "attempts.jsonl"):
            rid, jid = e.get("run_id", ""), e.get("job_id", "")
            events.append(dict(name=r["name"], depth=r["depth"], event=e["event"], run_id=rid, job_id=jid,
                               node=e.get("node"), gpu=e.get("gpu"), commit=e.get("commit"), elapsed=e.get("elapsed"),
                               val_bpb=e.get("val_bpb"), error=e.get("error", ""),
                               time=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["time"])),
                               stdout_log=str(logs[r["expt"]] / f"{rid}_{jid}.out"), run_dir=r["run_dir"]))
    write_csv(out / "provenance.csv", events, list(events[0]) if events else ["name"])
    write_csv(out / "runs.csv", [dict(r, **{k: r.get("provenance", {}).get(k) for k in ("node", "gpu", "commit", "job_id")})
                                 for r in rows],
              ["name", "expt", "depth", "vocab", "epochs", "lr", "wd", "complete", "loss", "bpb", "best_bpb", "best_step",
               "total_steps", "final_train", "node", "gpu", "commit", "job_id", "run_dir"])
    (out / "cells.json").write_text(json.dumps(
        [dict({k: v for k, v in c.items() if k not in ("runs", "diag", "best_diag")},
              diag_mins={str(e): m for e, m in c["diag"]["mins"].items()}, diag_best=c["diag"]["best"]) for c in cells],
        indent=1, default=float) + "\n")
    diff = training_code_diff(commits)
    lines += ["## Notes", "", "- Single seed per run. Epochs replay the same batch order (no reshuffle).",
              "- Batch 16 here vs batch 64 in the earlier sweeps, so the unique-data references differ in batch size too.",
              "- Mixed hardware (table above): H100 runs on Marlowe 1-GPU preempt holds, A100 runs on ILC. "
              "Runs killed mid-training resumed from their checkpoint (see provenance.csv).",
              "- Commits " + ", ".join(h[:7] for h in commits) + ": "
              + ("training code identical (they differ only in ilc/sweeps, ilc/submit.py, tests)." if not diff
                 else f"training code differs:\n\n```\n{diff}\n```")]
    (out / "tokepoch_report.md").write_text("\n".join(lines) + "\n")
    print(out / "tokepoch_report.md")


if __name__ == "__main__":
    main()
