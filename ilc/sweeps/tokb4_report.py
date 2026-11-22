import argparse
import pickle
import socket
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from ilc.sweeps import tokepoch as te
from ilc.sweeps import tokepochb4 as tb4
from ilc.sweeps import tokepochd as ted
from ilc.sweeps import tokvocab as tv
from ilc.sweeps.tokepoch_report import (EXTRAPOLATE, best_run, floor_profile, law, nonemb, reference_depth,
                                        training_code_diff)
from ilc.sweeps.tokvocab_report import INK, SEQ, VOCAB_COLOR, fmt, git, read_jsonl, style, write_csv

DEPTHS = (4, 5, 6, 7, 8)
BATCHES = (16, 4)


def point(p):
    v, ep, lr, wd = p[:4]
    return dict(vocab=v, epochs=ep, lr=lr, wd=wd, depth=p[4] if len(p) > 4 else te.DEPTH,
                batch=p[5] if len(p) > 5 else te.BATCH)


def load():
    cells = {}
    rows = []
    for mod in (te, ted, tb4):
        for p in mod.points():
            q = point(p)
            if q["epochs"] != 1:
                continue
            run = te.runs_dir(mod.EXPT) / te.name(*p)
            row = dict(q, name=run.name, expt=mod.EXPT, run_dir=str(run), complete=False)
            if (run / "result.pkl").exists():
                obj = pickle.loads((run / "result.pkl").read_bytes())
                row.update(complete=True, bpb=obj["val_bpb"], loss=obj["val_loss"], provenance=obj["provenance"],
                           total_steps=obj["history"][-1]["total_steps"])
            rows.append(row)
            cells.setdefault((q["batch"], q["depth"], q["vocab"]), []).append(row)
    return cells, rows


def grid_of(runs):
    return sorted({r["lr"] for r in runs}), sorted({r["wd"] for r in runs})


def edge_flag(runs, b):
    lrs, wds = grid_of(runs)
    flags = []
    if b["lr"] == lrs[0]:
        flags.append("LR low edge")
    if b["lr"] == lrs[-1]:
        flags.append("LR high edge")
    if b["wd"] == wds[0]:
        flags.append("WD low edge")
    if b["wd"] == wds[-1]:
        flags.append("WD high edge")
    return ", ".join(flags)


def best(cells, batch, depth, vocab):
    return best_run(dict(runs=cells.get((batch, depth, vocab), [])))


def curves_for(cells, batch):
    out = []
    for v in te.VOCABS:
        pts = [(d, best(cells, batch, d, v)) for d in DEPTHS]
        pts = [(d, b) for d, b in pts if b and all(r["complete"] for r in cells[(batch, d, v)])]
        if len(pts) >= 3:
            out.append(dict(kind=f"b{batch}", vocab=v, depths=[d for d, _ in pts],
                            **law([nonemb(v, d) / 1e6 for d, _ in pts], [b["bpb"] for _, b in pts])))
    return out


def plot_scaling(curves, floors, out):
    fig, ax = plt.subplots(figsize=(9, 6), facecolor=INK["surface"])
    fl = floors.get("b4")
    ref = floors.get("b16")
    n_all = sorted({x for c in curves for x in c["n"]})
    lo_n, hi_n = min(n_all), max(n_all)
    for c in sorted(curves, key=lambda c: (c["kind"] != "b4", c["vocab"])):
        f = floors.get(c["kind"])
        if f is None:
            continue
        k = f["curves"].index((c["kind"], c["vocab"]))
        amp, alpha = f["amplitude"][k], f["alpha"][k]
        main = c["kind"] == "b4"
        kw = dict(alpha=1.0 if main else 0.35)
        seen = np.geomspace(lo_n, hi_n, 60)
        ahead = np.geomspace(hi_n, hi_n * EXTRAPOLATE, 60)
        ax.plot(seen, f["e"] + amp * seen ** -alpha, color=VOCAB_COLOR[c["vocab"]], linewidth=2,
                label=f"sp{c['vocab']}, batch {c['kind'][1:]}: α {alpha:.3f}", **kw)
        ax.plot(ahead, f["e"] + amp * ahead ** -alpha, color=VOCAB_COLOR[c["vocab"]], linewidth=2,
                linestyle=(0, (4, 3)), **kw)
        ax.plot(c["n"], c["loss"], "o", color=VOCAB_COLOR[c["vocab"]], markersize=8 if main else 6,
                markeredgecolor=INK["surface"], markeredgewidth=2, **kw)
    lows = []
    for f, name, ls in ((fl, "batch 4", (0, (6, 3))), (ref, "batch 16", (0, (2, 2)))):
        if f is None:
            continue
        ax.axhline(f["e"], color=INK["secondary"], linewidth=1.2, linestyle=ls)
        ax.annotate(f"asymptote {name}: E = {f['e']:.3f} (95% {f['lo']:.2f}-{f['hi']:.2f})", (0.02, f["e"]),
                    xycoords=("axes fraction", "data"), textcoords="offset points", xytext=(0, 4), fontsize=8,
                    color=INK["secondary"])
        lows.append(f["e"])
    if fl is not None and fl["lo"] > 0:
        ax.axhspan(fl["lo"], fl["hi"], color=INK["grid"], alpha=0.6, linewidth=0)
    top = max(max(c["loss"]) for c in curves)
    ax.set_ylim(min(lows + [min(min(c["loss"]) for c in curves)]) - 0.04, top + 0.03)
    ax.axvline(hi_n, color=INK["axis"], linewidth=1)
    ax.set_xscale("log")
    ax.set_xlim(lo_n / 1.15, hi_n * EXTRAPOLATE * 1.1)
    ax.set_xticks([4, 10, 30, 100, 300])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("non-embedding parameters (M)")
    ax.set_ylabel("final val bits per byte (best grid run)")
    ax.set_title("1 epoch over 30,000 rows: batch 4 (solid) vs batch 16 (faded); L = E + A N^-α, E shared across "
                 "tokenizers per batch size", fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"], loc="upper right", ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "scaling_b4_vs_b16.png", dpi=150)
    plt.close(fig)


def plot_grids(cells, out):
    fig, axes = plt.subplots(len(te.VOCABS), len(DEPTHS), figsize=(16, 8.5), facecolor=INK["surface"])
    for i, v in enumerate(te.VOCABS):
        vals = [r["bpb"] for d in DEPTHS for r in cells.get((4, d, v), []) if r["complete"]]
        lo, hi = (np.percentile(vals, 2), np.percentile(vals, 90)) if vals else (0, 1)
        for j, d in enumerate(DEPTHS):
            ax = axes[i][j]
            runs = cells.get((4, d, v), [])
            lrs, wds = grid_of(runs)
            grid = np.full((len(wds), len(lrs)), np.nan)
            for r in runs:
                if r["complete"]:
                    grid[wds.index(r["wd"]), lrs.index(r["lr"])] = r["bpb"]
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
            ax.set_title(f"d{d} sp{v}, batch 4", fontsize=9)
            if i == len(te.VOCABS) - 1:
                ax.set_xlabel("LR", fontsize=8)
            if j == 0:
                ax.set_ylabel("WD", fontsize=8)
    fig.suptitle("Batch 4, 1 epoch: final val bits per byte (bold = best in cell)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "grids_b4.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--depth-fits", default="")
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cells, rows = load()
    done = [r for r in rows if r["complete"]]
    curves = curves_for(cells, 4) + curves_for(cells, 16)
    floors = {}
    for kind in ("b4", "b16"):
        cs = [c for c in curves if c["kind"] == kind]
        if cs:
            floors[kind] = floor_profile(cs)
    if curves:
        plot_scaling(curves, floors, out)
    plot_grids(cells, out)
    dref = reference_depth(args.depth_fits)
    commits = sorted({r["provenance"]["commit"] for r in done if r["batch"] == 4},
                     key=lambda h: int(git("show", "-s", "--format=%ct", h) or 0))
    gpus = sorted({r["provenance"]["gpu"] for r in done if r["batch"] == 4})
    b4_rows = [r for r in rows if r["batch"] == 4]
    lines = [
        "# One epoch over 30,000 rows: batch 4 vs batch 16",
        "",
        f"Generated by `ilc/sweeps/tokb4_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on "
        f"{socket.gethostname().split('.')[0]} from commit `{git('rev-parse', '--short', 'HEAD')}`. Do not hand-edit; "
        f"rerun `pixi run python -m ilc.sweeps.tokb4_report --out {args.out} --depth-fits {args.depth_fits}`.",
        "",
        f"- Batch 4 runs complete: {sum(r['complete'] for r in b4_rows)}/{len(b4_rows)} (`{tb4.EXPT}`, result objects "
        f"`{te.runs_dir(tb4.EXPT)}/<run>/result.pkl`, slurm logs `{tv.expand(tv.ROOT) / tb4.EXPT / 'slurm-logs'}`).",
        f"- Batch 16 runs: the 1-epoch cells of `{te.EXPT}` (d8) and `{ted.EXPT}` (d4-d7).",
        f"- Batch 4 commits: {', '.join(h[:7] for h in commits) or '—'}; GPUs: {', '.join(gpus) or '—'}.",
        "",
        "## Setup",
        "",
        "Same 30,000 rows, model ladder, schedule (1% warmup, linear decay) and 100 evaluations as the batch-16 "
        "runs; batch 4 gives 7,500 steps instead of 1,875. Batch 4 grid: LR {3e-4, 1e-3, 3e-3} x WD {0.1, 0.3, 1, 3}; "
        "batch 16 grid: LR {1e-3, 3e-3, 1e-2} x WD {0.1, 0.3, 1, 3} (d8: LR {3e-4..1e-2} x WD {0.1..10}). Batch 4 "
        "runs evaluate in batches of 64 (eval_batch_size; the val loss is token-weighted, so this does not change it) "
        "and ran 4 to a GPU. Single seed. Loss is final val bits per byte of the best grid run.",
        "",
        "## Best grid run",
        "",
        "| tokenizer | depth | batch 16 | batch 4 | batch 4 - batch 16 | batch 4 edge |",
        "|---|---|---|---|---|---|",
    ]
    for v in te.VOCABS:
        for d in DEPTHS:
            b16, b4 = best(cells, 16, d, v), best(cells, 4, d, v)
            part = sum(r["complete"] for r in cells.get((4, d, v), []))
            n4 = len(cells.get((4, d, v), []))
            lines.append(f"| sp{v} | d{d} | " + (f"{b16['bpb']:.4f} ({b16['lr']:g}, {b16['wd']:g})" if b16 else "—")
                         + " | " + (f"{b4['bpb']:.4f} ({b4['lr']:g}, {b4['wd']:g})" + ("" if part == n4 else f" [{part}/{n4}]")
                                    if b4 else "—")
                         + " | " + (f"{b4['bpb'] - b16['bpb']:+.4f}" if b4 and b16 else "—")
                         + " | " + (edge_flag(cells[(4, d, v)], b4) if b4 else "") + " |")
    lines += ["", "## Tokenizer steps", "",
              "Δ1 = L(sp4096) - L(sp1024), Δ2 = L(sp16384) - L(sp4096), best grid runs; negative = the larger vocab "
              "is better." + (" The 1x unique-data row is the depth sweep's fitted optimum (batch 64)." if dref else ""),
              "", "| | " + " | ".join(f"d{d}" for d in DEPTHS) + " |", "|---|" + "---|" * len(DEPTHS)]

    def steps_row(get):
        vals = []
        for d in DEPTHS:
            ls = [get(d, v) for v in te.VOCABS]
            vals.append(f"{ls[1] - ls[0]:+.3f}, {ls[2] - ls[1]:+.3f}" if all(x is not None for x in ls) else "—")
        return " | ".join(vals)

    for batch in BATCHES:
        lines.append(f"| batch {batch}, 1 epoch | " + steps_row(
            lambda d, v, batch=batch: (best(cells, batch, d, v) or {}).get("bpb")) + " |")
    if dref:
        lines.append("| 1x unique data | " + steps_row(lambda d, v: dref.get((v, d))) + " |")
    lines += ["", "## Power law with noise floor", "",
              "L = E + A x N^-α over d4-d8 (N = non-embedding parameters, millions), E shared by the three tokenizers "
              "for each batch size, profiled; 95% range from SSE(E) <= SSE_min (1 + F(1, dof)/dof). Pure power-law α "
              "(no floor) for comparison.", "",
              "| batch | E | 95% range of E | α sp1024 / sp4096 / sp16384 at E | α at low / high end of E | pure α |",
              "|---|---|---|---|---|---|"]
    for kind in ("b16", "b4"):
        f = floors.get(kind)
        if f is None:
            continue
        pure = " / ".join(f"{c['pure']['alpha']:.3f}" for c in curves if c["kind"] == kind)
        lines.append(f"| {kind[1:]} | {f['e']:.3f} | {f['lo']:.2f} - {f['hi']:.2f} | "
                     + " / ".join(f"{a:.3f}" for a in f["alpha"]) + " | "
                     + " / ".join(f"{a:.2f}" for a in f["alpha_lo"]) + " ; "
                     + " / ".join(f"{a:.2f}" for a in f["alpha_hi"]) + f" | {pure} |")
    lines += ["", "![scaling](scaling_b4_vs_b16.png)", "", "![grids](grids_b4.png)", ""]
    events = []
    for r in b4_rows:
        logs = tv.expand(tv.ROOT) / tb4.EXPT / "slurm-logs"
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
              ["name", "expt", "batch", "depth", "vocab", "epochs", "lr", "wd", "complete", "loss", "bpb", "total_steps",
               "node", "gpu", "commit", "job_id", "run_dir"])
    diff = training_code_diff(commits)
    lines += ["## Notes", "",
              "- Single seed per run; gaps under about 0.005 are within the fit scatter seen on earlier grids.",
              "- Batch 4 runs ran 4 per GPU (A100 on ILC, H100 on Marlowe 1-GPU and 8-GPU holds); runs killed "
              "mid-training resumed from checkpoints (provenance.csv).",
              "- Batch 4 commits " + ", ".join(h[:7] for h in commits) + ": "
              + ("training code identical." if not diff else f"training code differs:\n\n```\n{diff}\n```"),
              "- The batch-16 runs used commits before eval_batch_size existed; eval batch does not change the "
              "token-weighted val loss (unit test EvalBatchTests)."]
    (out / "tokb4_report.md").write_text("\n".join(lines) + "\n")
    print(out / "tokb4_report.md")


if __name__ == "__main__":
    main()
