import argparse
import json
import math
import pickle
import socket
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from ilc.sweeps import seg2x2 as m
from ilc.sweeps import tok32_report as t32r
from ilc.sweeps import tokepochb64 as tb64
from ilc.sweeps import tokseeds_report as tsr
from ilc.sweeps import tokvocab as tv
from ilc.sweeps.tokepoch_report import nonemb
from ilc.sweeps.tokvocab_report import INK, git, read_jsonl, style, write_csv

STYLE = {"seg-c10-lo": ("#7fb0ea", "--", "o"), "seg-c10-hi": ("#7fb0ea", "-", "s"),
         "seg-c20-lo": ("#1c5cab", "--", "o"), "seg-c20-hi": ("#1c5cab", "-", "s")}
REF = ("#898781", ":", "x")
ENCODERS = tv.expand(m.ROOT) / m.EXPT / "encoders"
EP_LABEL = {1: "unique data, 1 pass over 600k rows", 4: "30k rows x 4 epochs", 16: "30k rows x 16 epochs",
            32: "30k rows x 32 epochs"}


def result(run):
    f = run / "result.pkl"
    return pickle.loads(f.read_bytes()) if f.exists() else None


def cell(enc, ep, d):
    grid, _ = m.tickets(enc, ep, d)
    runs = {}
    for lr, wd in grid:
        r = result(m.runs_dir() / m.name(enc, ep, lr, wd, d))
        if r:
            runs[(lr, wd)] = r["val_bpb"]
    losses = m.cell_losses(enc, ep, d)
    converged = losses is not None and not tb64.extension(losses, lr_steps=m.LR_STEPS, wd_steps=m.WD_STEPS)
    best = min(runs, key=runs.get) if runs else None
    seeds = []
    if best and converged:
        seeds = [r["val_bpb"] for s in m.SEEDS for r in [result(m.runs_dir() / m.name(enc, ep, *best, d, s))] if r]
    n = len(seeds)
    sd = float(np.std(seeds, ddof=1)) if n > 1 else None
    final = n == len(m.SEEDS)
    return dict(enc=enc, epochs=ep, depth=d, grid_done=len(runs), grid_tickets=len(grid), converged=converged,
                lr=best[0] if best else None, wd=best[1] if best else None, grid_best=runs[best] if best else None,
                seeds=seeds, n=n, mean=float(np.mean(seeds)) if seeds else None, sd=sd,
                se=sd / math.sqrt(n) if sd is not None else None, final=final,
                value=float(np.mean(seeds)) if final else (runs[best] if best else None))


def reference():
    out = {}
    for d in m.DEPTHS:
        runs = (tv.expand(m.ROOT) / ("tokvocab-d8-lrwd" if d == 8 else "tokdepth-1x-lrwd") / "runs")
        pat = "sp4096-x1-lr*" if d == 8 else f"sp4096-d{d}-lr*"
        vals = [r["val_bpb"] for p in runs.glob(pat) for r in [result(p)] if r]
        out[(1, d)] = dict(value=min(vals), se=None, kind="grid best, 1 seed")
    seeds, _ = tsr.load()
    c32, _ = t32r.load()
    for ep in (4, 16):
        for d in m.DEPTHS:
            c = seeds[(d, 4096, ep)]
            out[(ep, d)] = dict(value=c["mean"], se=c["se"], kind="mean of 3 seeds")
    for d in m.DEPTHS:
        c = c32[(d, 4096, 32)]
        out[(32, d)] = dict(value=c["mean"], se=c["se"], kind="mean of 3 seeds")
    return out


def diff(a, b):
    if a["value"] is None or b["value"] is None:
        return "—"
    x = b["value"] - a["value"]
    if a["final"] and b["final"] and a["se"] is not None and b["se"] is not None:
        se = math.hypot(a["se"], b["se"])
        return f"**{x:+.4f}**" if abs(x) > 2 * se else f"{x:+.4f} ± {se:.4f}"
    return f"{x:+.4f}†"


def interaction(c, ep, d):
    v = {e: c[(e, ep, d)] for e in m.ENCODERS}
    if any(x["value"] is None for x in v.values()):
        return "—"
    x = (v["seg-c20-hi"]["value"] - v["seg-c20-lo"]["value"]) - (v["seg-c10-hi"]["value"] - v["seg-c10-lo"]["value"])
    if all(y["final"] and y["se"] is not None for y in v.values()):
        se = math.sqrt(sum(y["se"] ** 2 for y in v.values()))
        return f"**{x:+.4f}**" if abs(x) > 2 * se else f"{x:+.4f} ± {se:.4f}"
    return f"{x:+.4f}†"


def plot(c, ref, out):
    fig, axes = plt.subplots(1, len(m.EPOCHS), figsize=(19, 4.6), facecolor=INK["surface"])
    n = np.array([nonemb(m.VOCAB, d) / 1e6 for d in m.DEPTHS])
    for ax, ep in zip(axes, m.EPOCHS):
        r = [ref[(ep, d)] for d in m.DEPTHS]
        ax.errorbar(n, [x["value"] for x in r], yerr=[x["se"] or 0 for x in r], color=REF[0], linestyle=REF[1],
                    marker=REF[2], markersize=7, linewidth=1.5, capsize=3)
        for k, enc in enumerate(m.ENCODERS):
            color, dash, marker = STYLE[enc]
            cs = [c[(enc, ep, d)] for d in m.DEPTHS]
            xs = n * 1.015 ** (k - 1.5)
            ys = [x["value"] if x["value"] is not None else np.nan for x in cs]
            ax.errorbar(xs, ys, yerr=[x["se"] if x["final"] and x["se"] else 0 for x in cs], color=color,
                        linestyle=dash, marker=marker, markersize=7, linewidth=2, capsize=3,
                        markerfacecolor=[color if x["final"] else INK["surface"] for x in cs][0])
            for x, y, cc in zip(xs, ys, cs):
                if not cc["final"] and not np.isnan(y):
                    ax.plot([x], [y], marker=marker, markersize=7, markerfacecolor=INK["surface"],
                            markeredgecolor=color, linestyle="none")
        ax.set_xscale("log")
        ax.set_xticks([4, 10, 30])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("non-embedding parameters (M)")
        ax.set_title(EP_LABEL[ep], fontsize=10)
        style(ax)
    axes[0].set_ylabel("val bits per byte")
    handles = [matplotlib.lines.Line2D([], [], color=STYLE[e][0], linestyle=STYLE[e][1], marker=STYLE[e][2],
                                       linewidth=2, label=e) for e in m.ENCODERS]
    handles += [matplotlib.lines.Line2D([], [], color=REF[0], linestyle=REF[1], marker=REF[2], label="sp4096 default BPE"),
                matplotlib.lines.Line2D([], [], color=INK["secondary"], marker="o", markerfacecolor=INK["surface"],
                                        linestyle="none", label="open: best grid run, seeds pending")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9, labelcolor=INK["secondary"])
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "fig_seg2x2.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    c = {(e, ep, d): cell(e, ep, d) for e, ep, d in m.cells()}
    ref = reference()
    plot(c, ref, out)
    spec = json.loads((ENCODERS / "encoders.json").read_text())
    built = json.loads((ENCODERS / "built_stats.json").read_text())
    write_csv(out / "cells.csv", [{k: v for k, v in x.items() if k != "seeds"} for x in c.values()],
              ["enc", "epochs", "depth", "grid_done", "grid_tickets", "converged", "lr", "wd", "grid_best", "n", "mean",
               "sd", "se", "final", "value"])
    runs, events = [], []
    logs = tv.expand(m.ROOT) / m.EXPT / "slurm-logs"
    for run in sorted(m.runs_dir().iterdir()):
        r = result(run)
        prov = r["provenance"] if r else {}
        runs.append(dict(name=run.name, complete=r is not None, bpb=r["val_bpb"] if r else None,
                         **{k: prov.get(k) for k in ("node", "gpu", "commit", "job_id")}, run_dir=str(run)))
        for e in read_jsonl(run / "attempts.jsonl"):
            rid, jid = e.get("run_id", ""), e.get("job_id", "")
            events.append(dict(name=run.name, event=e["event"], run_id=rid, job_id=jid, node=e.get("node"),
                               gpu=e.get("gpu"), commit=e.get("commit"), elapsed=e.get("elapsed"),
                               val_bpb=e.get("val_bpb"), stdout_log=str(logs / f"{rid}_{jid}.out"), run_dir=str(run)))
    write_csv(out / "runs.csv", runs, ["name", "complete", "bpb", "node", "gpu", "commit", "job_id", "run_dir"])
    write_csv(out / "provenance.csv", events, list(events[0]) if events else ["name"])
    done = [r for r in runs if r["complete"]]
    commits = sorted({r["commit"][:7] for r in done if r["commit"]})
    gpus = sorted({r["gpu"] for r in done if r["gpu"]})
    final = sum(x["final"] for x in c.values())
    status = "FINAL" if final == len(c) else f"INTERIM: {final}/{len(c)} cells have all 3 seeds"
    L = [f"# Fixed sp4096 vocabulary: entropy x compression 2x2 ({status})", "",
         f"Generated by `ilc/sweeps/seg2x2_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on "
         f"{socket.gethostname().split('.')[0]} from commit `{git('rev-parse', '--short', 'HEAD')}`; do not hand-edit. "
         f"Result objects `{m.runs_dir()}/<run>/result.pkl`, slurm logs `{logs}`; `cells.csv`, `runs.csv` and "
         f"`provenance.csv` here. Runs complete: {len(done)}/{len(runs)} ticketed. Commits {', '.join(commits)}; "
         f"GPUs {', '.join(gpus)}.", "",
         "**Design.** Same vocabulary (sp4096), same text, same parameter count; only the segmentation differs. "
         "Encoders are fitted on the 30k data-efficient rows (`ilc/segment.py`, encoders and stats in "
         f"`{ENCODERS}`).", "",
         "| encoder | tokens vs shortest cut | bytes/token (30k / 600k) | entropy (30k / 600k) | Rényi-2.5 | "
         "vocab entries for 90% | 10th-pct count per entry (30k) |", "|---|---|---|---|---|---|---|"]
    for e in m.ENCODERS:
        s30, s600 = built["train"][e]["first_30000"], built["train"][e]["all"]
        L.append(f"| {e} | {s30['tokens'] / spec['shortest_tokens'] - 1:+.2%} | {s30['bytes_per_token']:.3f} / "
                 f"{s600['bytes_per_token']:.3f} | {s30['entropy']:.3f} / {s600['entropy']:.3f} | {s30['renyi']:.3f} | "
                 f"{s30['types_90']} | {s30['p10_type_count']:.0f} |")
    L += ["", "**Protocol.** Batch 64, d4/d6/d8. Unique data: 600k rows, one pass, LR {1e-3,3e-3,1e-2} x WD "
          "{0.1,0.3,1}. Data-efficient: the 30k rows for 4/16/32 epochs, 3x3 grid centred on sp4096's best. Grids are "
          "extended until the best is interior, then 3 fresh seeds run at the best. Values are seed means ± SE "
          "(SD/sqrt 3); † marks a cell whose seeds are not all done, where the value is the best grid run (single "
          "seed, biased low by selection). sp4096 default BPE is shown for reference: unique data = best of its 3x3 grid "
          "(single seed); data-efficient = mean of 3 seeds.", ""]
    for ep in m.EPOCHS:
        L += [f"## {EP_LABEL[ep]}", "", "| encoder | " + " | ".join(f"d{d}" for d in m.DEPTHS) + " | best LR / WD (d4, d6, d8) |",
              "|---|" + "---|" * (len(m.DEPTHS) + 1)]
        for e in m.ENCODERS:
            cs = [c[(e, ep, d)] for d in m.DEPTHS]
            vals = [("—" if x["value"] is None else (f"{x['mean']:.4f} ± {x['se']:.4f}" if x["final"]
                                                     else f"{x['value']:.4f}†")) for x in cs]
            hp = ", ".join("—" if x["lr"] is None else f"{x['lr']:g}/{x['wd']:g}" for x in cs)
            L.append(f"| {e} | " + " | ".join(vals) + f" | {hp} |")
        r = [ref[(ep, d)] for d in m.DEPTHS]
        L.append("| sp4096 default BPE | " + " | ".join(f"{x['value']:.4f}" + (f" ± {x['se']:.4f}" if x["se"] else "")
                                                       for x in r) + f" | ({r[0]['kind']}) |")
        L += ["", "| effect | " + " | ".join(f"d{d}" for d in m.DEPTHS) + " |", "|---|" + "---|" * len(m.DEPTHS)]
        for label, a, b in (("entropy, +10% tokens (c10-hi − c10-lo)", "seg-c10-lo", "seg-c10-hi"),
                            ("entropy, +20% tokens (c20-hi − c20-lo)", "seg-c20-lo", "seg-c20-hi"),
                            ("compression, low H (c20-lo − c10-lo)", "seg-c10-lo", "seg-c20-lo"),
                            ("compression, high H (c20-hi − c10-hi)", "seg-c10-hi", "seg-c20-hi")):
            L.append(f"| {label} | " + " | ".join(diff(c[(a, ep, d)], c[(b, ep, d)]) for d in m.DEPTHS) + " |")
        L.append("| interaction | " + " | ".join(interaction(c, ep, d) for d in m.DEPTHS) + " |")
        L.append("")
    L += ["Effects are differences in bits per byte (positive = the second encoder is worse). Bold: more than 2 SE "
          "(both cells seeded). In the unique-data regime the +20% encoders also see about 9% more tokens per row, so "
          "they spend about 9% more training compute than the +10% ones at the same rows and steps.", "",
          "![2x2](fig_seg2x2.png)", ""]
    (out / "seg2x2_report.md").write_text("\n".join(L) + "\n")
    print(out / "seg2x2_report.md")


if __name__ == "__main__":
    main()
