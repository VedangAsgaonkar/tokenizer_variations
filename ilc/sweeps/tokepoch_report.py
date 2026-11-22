import argparse
import csv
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
from ilc.sweeps import tokvocab as tv
from ilc.sweeps.tokgrid_report import fit_cell
from ilc.sweeps.tokvocab_report import INK, SEQ, VOCAB_COLOR, fmt, fmt_g, git, read_jsonl, style, write_csv

WD_SHADE = {0.1: 0.25, 0.3: 0.45, 1.0: 0.65, 3.0: 0.85, 10.0: 1.0}


def load():
    cells, rows = [], []
    for v in te.VOCABS:
        for ep in te.EPOCHS:
            runs = []
            for lr in te.LRS:
                for wd in te.WDS:
                    run = te.runs_dir() / te.name(v, ep, lr, wd)
                    row = dict(name=run.name, vocab=v, epochs=ep, lr=lr, wd=wd, run_dir=str(run), complete=False)
                    if (run / "result.pkl").exists():
                        obj = pickle.loads((run / "result.pkl").read_bytes())
                        hist = [h for h in obj["history"] if h.get("val_bpb") is not None]
                        best = min(hist, key=lambda h: h["val_bpb"]) if hist else None
                        row.update(complete=True, loss=obj["val_loss"], bpb=obj["val_bpb"], provenance=obj["provenance"],
                                   history=obj["history"], best_bpb=best["val_bpb"] if best else None,
                                   best_step=best["step"] if best else None, total_steps=obj["history"][-1]["total_steps"],
                                   final_train=obj["history"][-1]["train_loss"], data=obj["data"])
                    runs.append(row)
            rows += runs
            cells.append(dict(vocab=v, epochs=ep, lrs=te.LRS, wds=te.WDS, runs=runs))
    return cells, rows


def best_cell(cell):
    runs = [dict(r, bpb=r["best_bpb"]) if r["complete"] else r for r in cell["runs"]]
    return dict(cell, runs=runs)


def local_window(cell, key="bpb"):
    done = [r for r in cell["runs"] if r["complete"] and r.get(key) is not None]
    if not done:
        return cell, ""
    best = min(done, key=lambda r: r[key])
    i, j = te.LRS.index(best["lr"]), te.WDS.index(best["wd"])
    i0 = min(max(i - 1, 0), len(te.LRS) - 3)
    j0 = min(max(j - 1, 0), len(te.WDS) - 3)
    lrs, wds = te.LRS[i0:i0 + 3], te.WDS[j0:j0 + 3]
    edge = [f"best {name} on grid edge" for name, k, n in (("LR", i, len(te.LRS)), ("WD", j, len(te.WDS)))
            if k in (0, n - 1)]
    runs = [dict(r, bpb=r.get(key)) for r in cell["runs"] if r["lr"] in lrs and r["wd"] in wds]
    return dict(cell, lrs=lrs, wds=wds, runs=runs), "; ".join(edge)


def joined(*parts):
    return "; ".join(p for p in parts if p)


def reference_unique(fits_csv):
    out = {}
    if fits_csv and Path(fits_csv).exists():
        for r in csv.DictReader(open(fits_csv)):
            if r["opt"]:
                out[(int(r["vocab"]), float(r["mult"]))] = float(r["opt"])
    return out


def plot_grids(cells, out, key, fname, title):
    fig, axes = plt.subplots(len(te.VOCABS), len(te.EPOCHS), figsize=(13, 9.5), facecolor=INK["surface"])
    for i, v in enumerate(te.VOCABS):
        vals = [r[key] for c in cells if c["vocab"] == v for r in c["runs"] if r["complete"] and r.get(key) is not None]
        lo, hi = (np.percentile(vals, 2), np.percentile(vals, 90)) if vals else (0, 1)
        for j, ep in enumerate(te.EPOCHS):
            ax = axes[i][j]
            c = next(c for c in cells if c["vocab"] == v and c["epochs"] == ep)
            grid = np.full((len(te.WDS), len(te.LRS)), np.nan)
            for r in c["runs"]:
                if r["complete"] and r.get(key) is not None:
                    grid[te.WDS.index(r["wd"]), te.LRS.index(r["lr"])] = r[key]
            ax.imshow(np.clip(grid, lo, hi), cmap=SEQ.reversed(), vmin=lo, vmax=hi, origin="lower", aspect="auto")
            finite = grid[np.isfinite(grid)]
            for (a, b), val in np.ndenumerate(grid):
                if np.isfinite(val):
                    dark = (min(val, hi) - lo) / max(hi - lo, 1e-12) < 0.5
                    ax.text(b, a, f"{val:.3f}", ha="center", va="center", fontsize=7,
                            color="#ffffff" if dark else INK["primary"],
                            fontweight="bold" if val == finite.min() else "normal")
            ax.set_xticks(range(len(te.LRS)))
            ax.set_xticklabels([f"{x:g}" for x in te.LRS], fontsize=7)
            ax.set_yticks(range(len(te.WDS)))
            ax.set_yticklabels([f"{x:g}" for x in te.WDS], fontsize=7)
            ax.set_title(f"sp{v}, {ep} epoch{'s' if ep > 1 else ''}", fontsize=9, color=INK["primary"])
            if i == len(te.VOCABS) - 1:
                ax.set_xlabel("LR", fontsize=8, color=INK["secondary"])
            if j == 0:
                ax.set_ylabel("WD", fontsize=8, color=INK["secondary"])
    fig.suptitle(title, fontsize=10, color=INK["primary"])
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


def plot_curves(cells, out):
    fig, axes = plt.subplots(2, len(te.VOCABS), figsize=(15, 8), facecolor=INK["surface"])
    for col, v in enumerate(te.VOCABS):
        color = VOCAB_COLOR[v]
        ax = axes[0][col]
        for ep in te.EPOCHS:
            c = next(c for c in cells if c["vocab"] == v and c["epochs"] == ep)
            done = [r for r in c["runs"] if r["complete"]]
            if not done:
                continue
            best = min(done, key=lambda r: r["bpb"])
            hist = [h for h in best["history"] if h.get("val_bpb") is not None]
            xs = [h["step"] / h["total_steps"] * ep for h in hist]
            ax.plot(xs, [h["val_bpb"] for h in hist], color=color, linewidth=2, alpha={1: 0.4, 4: 0.7, 16: 1.0}[ep],
                    label=f"{ep} ep (lr {best['lr']:g}, wd {best['wd']:g})")
        ax.set_title(f"sp{v}: val bits/byte of the best run per epoch count", fontsize=9)
        ax.set_xlabel("epochs completed")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"])
        style(ax)
        ax = axes[1][col]
        c = next(c for c in cells if c["vocab"] == v and c["epochs"] == 16)
        done = [r for r in c["runs"] if r["complete"]]
        if done:
            lr = min(done, key=lambda r: r["bpb"])["lr"]
            for r in sorted((r for r in done if r["lr"] == lr), key=lambda r: r["wd"]):
                hist = [h for h in r["history"] if h.get("val_bpb") is not None]
                ax.plot([h["step"] / h["total_steps"] * 16 for h in hist], [h["val_bpb"] for h in hist], color=color,
                        alpha=WD_SHADE[r["wd"]], linewidth=1.8, label=f"wd {r['wd']:g}")
            ax.set_title(f"sp{v}, 16 epochs at LR {lr:g}: effect of weight decay", fontsize=9)
        ax.set_xlabel("epochs completed")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"])
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("val bits per byte")
    lows = [r["best_bpb"] for c in cells for r in c["runs"] if r["complete"]]
    if lows:
        for ax in axes.ravel():
            ax.set_ylim(min(lows) - 0.02, min(lows) + 0.45)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)


def plot_summary(cells, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), facecolor=INK["surface"])
    for v in te.VOCABS:
        color = VOCAB_COLOR[v]
        cs = sorted((c for c in cells if c["vocab"] == v), key=lambda c: c["epochs"])
        eps = [c["epochs"] for c in cs]
        for key, style_kw, lab in (("opt", dict(linestyle="-"), "final"), ("best_opt", dict(linestyle=(0, (4, 3))), "best")):
            ys = [c.get(key) for c in cs]
            if any(y is not None for y in ys):
                axes[0].plot([e for e, y in zip(eps, ys) if y is not None], [y for y in ys if y is not None], color=color,
                             marker="o", linewidth=2, label=f"sp{v} {lab}", **style_kw)
        for ax, key in ((axes[1], "lr_opt"), (axes[2], "wd_opt")):
            pts = [(c["epochs"], c.get(key), "outside" in c.get("flag", "")) for c in cs if c.get(key) is not None]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=2, label=f"sp{v}")
                for e, y, bad in pts:
                    ax.plot([e], [y], marker="o", markersize=8, color=color,
                            markerfacecolor=INK["surface"] if bad else color, markeredgewidth=2)
    titles = ("Fitted optimal val bits/byte (solid: final loss; dashed: best during training)",
              "Fitted LR* (final loss; hollow = outside grid)", "Fitted WD* (final loss; hollow = outside grid)")
    for ax, title, ylab in zip(axes, titles, ("bits per byte", "LR*", "WD*")):
        ax.set_xticks(te.EPOCHS)
        ax.set_xlabel("epochs over 30,000 rows")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=9)
        ax.legend(frameon=False, fontsize=7, labelcolor=INK["secondary"])
        style(ax)
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--unique-fits", default="")
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cells, rows = load()
    for c in cells:
        n_done = sum(r["complete"] for r in c["runs"])
        win, edge = local_window(c, "bpb")
        f = fit_cell(win)
        bwin, bedge = local_window(c, "best_bpb")
        b = fit_cell(bwin)
        partial = "" if n_done == len(c["runs"]) else f"{n_done}/{len(c['runs'])} runs"
        c.update(opt=f.get("opt"), lr_opt=f.get("lr"), wd_opt=f.get("wd"), flag=joined(partial, edge, f.get("flag", "")),
                 rms=f.get("rms"), best_grid=f.get("best"), best_grid_lr=f.get("best_lr"), best_grid_wd=f.get("best_wd"),
                 best_opt=b.get("opt"), best_lr_opt=b.get("lr"), best_wd_opt=b.get("wd"),
                 best_flag=joined(bedge, b.get("flag", "")), n=n_done, window_lrs=win["lrs"], window_wds=win["wds"])
    done = [r for r in rows if r["complete"]]
    plot_grids(cells, out, "bpb", "grids_final.png", "Final val bits per byte (bold = best in cell); colour clipped "
               "at the 90th percentile within a row")
    plot_grids(cells, out, "best_bpb", "grids_best.png", "Best val bits per byte during training (bold = best in cell)")
    plot_curves(cells, out)
    plot_summary(cells, out)
    ref = reference_unique(args.unique_fits)
    lines = [
        "# Data-constrained d8: 30,000 rows (0.05x), batch 16, 1 / 4 / 16 epochs",
        "",
        f"Generated by `ilc/sweeps/tokepoch_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on "
        f"{socket.gethostname().split('.')[0]} from commit `{git('rev-parse', '--short', 'HEAD')}`. Do not hand-edit; "
        f"rerun `pixi run python -m ilc.sweeps.tokepoch_report --out {args.out}`.",
        "",
        f"- Runs complete: {len(done)}/{len(rows)}.",
        f"- Result objects: `{te.runs_dir()}/<run>/result.pkl`; slurm logs `{tv.expand(tv.ROOT) / te.EXPT / 'slurm-logs'}`.",
        f"- Commits: {', '.join(sorted({r['provenance']['commit'][:7] for r in done})) or '—'}; GPUs: "
        f"{', '.join(sorted({r['provenance']['gpu'] for r in done})) or '—'}.",
        "",
        "## Setup",
        "",
        "d8, batch 16, the first 30,000 rows of the seed-42 order (0.05x of the default 600,000; 1,875 steps per "
        "epoch), repeated 1, 4 or 16 times in the same batch order each epoch (course trainer behaviour), 1% warmup "
        "then linear decay over the whole run, single seed. LR {3e-4, 1e-3, 3e-3, 1e-2} x WD {0.1, 0.3, 1, 3, 10} per "
        "(tokenizer, epochs) cell. Loss is val bits per byte on the usual 1,000 rows. Fits: quadratic in "
        "(log10 LR, log10 WD) over the 3x3 block of grid points around the best run in the cell (the full 4x5 surface is not quadratic: far corners sit 0.1-0.5 bits per byte above the optimum); 'final' uses the loss at the end of the run (the tuning target), "
        "'best' the minimum over the 100 evaluations.",
        "",
        "## Optima per cell",
        "",
        "| tokenizer | epochs | runs | L* final | LR* | WD* | best grid run (LR, WD) | fit rms | flag | L* best-during-training | "
        "LR* / WD* (best) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cells:
        lines.append(f"| sp{c['vocab']} | {c['epochs']} | {c['n']}/20 | {fmt(c.get('opt'))} | {fmt_g(c.get('lr_opt'))} | "
                     f"{fmt_g(c.get('wd_opt'))} | {fmt(c.get('best_grid'))} ({fmt_g(c.get('best_grid_lr'))}, "
                     f"{fmt_g(c.get('best_grid_wd'))}) | {fmt(c.get('rms'), 5)} | {c.get('flag', '')} | "
                     f"{fmt(c.get('best_opt'))} | {fmt_g(c.get('best_lr_opt'))} / {fmt_g(c.get('best_wd_opt'))} |")
    if ref:
        lines += ["", "Reference, single pass over unique data (d8, batch 64, data-scaling sweep), fitted optimum in bits "
                  "per byte: " + "; ".join(f"sp{v}: 0.5x {fmt(ref.get((v, 0.5)))}, 1x {fmt(ref.get((v, 1.0)))}"
                                            for v in te.VOCABS) + ". 16 epochs here = 0.8x of the default token count "
                  "(but repeated, and at batch 16)."]
    lines += ["", "![summary](summary.png)", "", "![curves](curves.png)", "", "![final grids](grids_final.png)", "",
              "![best grids](grids_best.png)", "", "## All runs (final / best-during-training bits per byte)", ""]
    for v in te.VOCABS:
        lines += [f"### sp{v}", "", "| epochs | LR | " + " | ".join(f"WD {w:g}" for w in te.WDS) + " |",
                  "|---|---|" + "---|" * len(te.WDS)]
        for ep in te.EPOCHS:
            for lr in te.LRS:
                cellv = []
                for wd in te.WDS:
                    r = next(r for r in rows if (r["vocab"], r["epochs"], r["lr"], r["wd"]) == (v, ep, lr, wd))
                    cellv.append(f"{r['bpb']:.4f} / {r['best_bpb']:.4f}" if r["complete"] else "—")
                lines.append(f"| {ep} | {lr:g} | " + " | ".join(cellv) + " |")
        lines.append("")
    events = []
    for r in rows:
        logs = tv.expand(tv.ROOT) / te.EXPT / "slurm-logs"
        for e in read_jsonl(Path(r["run_dir"]) / "attempts.jsonl"):
            rid, jid = e.get("run_id", ""), e.get("job_id", "")
            events.append(dict(name=r["name"], event=e["event"], run_id=rid, job_id=jid, node=e.get("node"),
                               gpu=e.get("gpu"), commit=e.get("commit"), elapsed=e.get("elapsed"),
                               val_bpb=e.get("val_bpb"), error=e.get("error", ""),
                               time=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["time"])),
                               stdout_log=str(logs / f"{rid}_{jid}.out"), run_dir=r["run_dir"]))
    write_csv(out / "provenance.csv", events, list(events[0]) if events else ["name"])
    write_csv(out / "runs.csv", [dict(r, **{k: r.get("provenance", {}).get(k) for k in ("node", "gpu", "commit", "job_id")})
                                 for r in rows],
              ["name", "vocab", "epochs", "lr", "wd", "complete", "loss", "bpb", "best_bpb", "best_step", "total_steps",
               "final_train", "node", "gpu", "commit", "job_id", "run_dir"])
    (out / "cells.json").write_text(json.dumps([{k: v for k, v in c.items() if k != "runs"} for c in cells], indent=1,
                                               default=float) + "\n")
    lines += ["## Notes", "", "- Single seed per run. Epochs replay the same batch order (no reshuffle).",
              "- Batch 16 here vs batch 64 in the earlier sweeps, so the unique-data reference differs in batch size too."]
    (out / "tokepoch_report.md").write_text("\n".join(lines) + "\n")
    print(out / "tokepoch_report.md")


if __name__ == "__main__":
    main()
