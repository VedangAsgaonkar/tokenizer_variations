import argparse
import pickle
import socket
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.pyplot as plt
import matplotlib.ticker

from ilc.sweeps import tokepoch as te
from ilc.sweeps import tokepochb64 as tb64
from ilc.sweeps import tokepochd as ted
from ilc.sweeps import tokvocab as tv
from ilc.sweeps.tokepoch_report import nonemb, training_code_diff
from ilc.sweeps.tokvocab_report import INK, VOCAB_COLOR, git, read_jsonl, style, write_csv

DEPTHS = tb64.DEPTHS
EPOCHS = te.EPOCHS
COMMON_LRS = set(tb64.LRS)
COMMON_WDS = set(tb64.WDS)


def point(p):
    v, ep, lr, wd = p[:4]
    return dict(vocab=v, epochs=ep, lr=lr, wd=wd, depth=p[4] if len(p) > 4 else te.DEPTH,
                batch=p[5] if len(p) > 5 else te.BATCH)


def load():
    cells, rows = {}, []
    for mod in (te, ted, tb64):
        for p in mod.points():
            q = point(p)
            if q["depth"] not in DEPTHS:
                continue
            run = te.runs_dir(mod.EXPT) / te.name(*p)
            row = dict(q, name=run.name, expt=mod.EXPT, run_dir=str(run), complete=False,
                       common=q["lr"] in COMMON_LRS and q["wd"] in COMMON_WDS)
            if (run / "result.pkl").exists():
                obj = pickle.loads((run / "result.pkl").read_bytes())
                hist = [h for h in obj["history"] if h.get("val_bpb") is not None]
                row.update(complete=True, bpb=obj["val_bpb"], loss=obj["val_loss"], provenance=obj["provenance"],
                           best_bpb=min(h["val_bpb"] for h in hist) if hist else None)
            rows.append(row)
            cells.setdefault((q["batch"], q["depth"], q["vocab"], q["epochs"]), []).append(row)
    return cells, rows


def best(cells, key, common=True):
    done = [r for r in cells.get(key, []) if r["complete"] and (r["common"] or not common)]
    return min(done, key=lambda r: r["bpb"]) if done else None


def complete(cells, key):
    rs = [r for r in cells.get(key, []) if r["common"]]
    return bool(rs) and all(r["complete"] for r in rs)


def edge(cells, key):
    b = best(cells, key)
    if not b:
        return ""
    lrs, wds = sorted(COMMON_LRS), sorted(COMMON_WDS)
    return "/".join(n for n, hit in (("LR low", b["lr"] == lrs[0]), ("LR high", b["lr"] == lrs[-1]),
                                     ("WD low", b["wd"] == wds[0]), ("WD high", b["wd"] == wds[-1])) if hit)


def plot(cells, out):
    fig, axes = plt.subplots(1, len(EPOCHS), figsize=(16, 5), facecolor=INK["surface"])
    for ax, ep in zip(axes, EPOCHS):
        for v in te.VOCABS:
            for batch, kw in ((64, dict(linestyle="-", alpha=1.0, marker="o")),
                              (16, dict(linestyle=(0, (4, 3)), alpha=0.45, marker="s"))):
                pts = [(nonemb(v, d) / 1e6, best(cells, (batch, d, v, ep))) for d in DEPTHS
                       if complete(cells, (batch, d, v, ep))]
                pts = [(n, b["bpb"]) for n, b in pts if b]
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=VOCAB_COLOR[v], linewidth=2, markersize=7,
                            **kw)
        ax.set_xscale("log")
        ax.set_xticks([4, 10, 30])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("non-embedding parameters (M)")
        ax.set_title(f"{ep} epoch{'s' if ep > 1 else ''} over 30,000 rows: best grid run", fontsize=10)
        style(ax)
    axes[0].set_ylabel("final val bits per byte")
    handles = [matplotlib.lines.Line2D([], [], color=VOCAB_COLOR[v], linewidth=2, label=f"sp{v}") for v in te.VOCABS]
    handles += [matplotlib.lines.Line2D([], [], color=INK["secondary"], marker="o", linewidth=2, label="batch 64"),
                matplotlib.lines.Line2D([], [], color=INK["secondary"], marker="s", linewidth=2, alpha=0.45,
                                        linestyle=(0, (4, 3)), label="batch 16")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9, labelcolor=INK["secondary"])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "b64_vs_b16.png", dpi=150)
    plt.close(fig)


def fmt_best(cells, key):
    b = best(cells, key)
    if not b:
        return "—"
    return f"{b['bpb']:.4f} ({b['lr']:g}, {b['wd']:g})" + ("" if complete(cells, key) else " [partial]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cells, rows = load()
    plot(cells, out)
    new = [r for r in rows if r["batch"] == 64]
    done_new = [r for r in new if r["complete"]]
    commits = sorted({r["provenance"]["commit"] for r in done_new},
                     key=lambda h: int(git("show", "-s", "--format=%ct", h) or 0))
    gpus = sorted({r["provenance"]["gpu"] for r in done_new})
    lines = [
        "# Data-constrained 30,000 rows: batch 64 vs batch 16 (1 / 4 / 16 epochs)",
        "",
        f"Generated by `ilc/sweeps/tokb64_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on "
        f"{socket.gethostname().split('.')[0]} from commit `{git('rev-parse', '--short', 'HEAD')}`. Do not hand-edit; "
        f"rerun `pixi run python -m ilc.sweeps.tokb64_report --out {args.out}`.",
        "",
        f"- Batch 64 runs: {len(done_new)}/{len(new)} complete (`{tb64.EXPT}`, result objects "
        f"`{te.runs_dir(tb64.EXPT)}/<run>/result.pkl`, slurm logs `{tv.expand(tv.ROOT) / tb64.EXPT / 'slurm-logs'}`).",
        f"- Batch 16 runs: `{te.EXPT}` (d8) and `{ted.EXPT}` (d4, d6), restricted to the common grid below.",
        f"- Batch 64 commits: {', '.join(h[:7] for h in commits) or '—'}; GPUs: {', '.join(gpus) or '—'}.",
        "",
        "## Setup",
        "",
        "Same 30,000 rows, epochs replay the same batch order, 1% warmup then linear decay, 100 evaluations, single "
        "seed. Batch 64: 468 steps per epoch; batch 16: 1,875. Both compared on the common grid LR {1e-3, 3e-3, 1e-2} "
        "x WD {0.1, 0.3, 1, 3} (the batch-16 d8 grid was larger; its full-grid best is in the last table). Loss is "
        "final val bits per byte of the best grid run.",
        "",
        "## Best grid run (LR, WD)",
        "",
        "| tokenizer | depth | " + " | ".join(f"{ep} ep b16 | {ep} ep b64" for ep in EPOCHS) + " |",
        "|---|---|" + "---|---|" * len(EPOCHS),
    ]
    for v in te.VOCABS:
        for d in DEPTHS:
            vals = []
            for ep in EPOCHS:
                vals += [fmt_best(cells, (16, d, v, ep)), fmt_best(cells, (64, d, v, ep))]
            lines.append(f"| sp{v} | d{d} | " + " | ".join(vals) + " |")
    lines += ["", "## Batch 64 minus batch 16", "", "| tokenizer | depth | " + " | ".join(f"{ep} ep" for ep in EPOCHS)
              + " |", "|---|---|" + "---|" * len(EPOCHS)]
    for v in te.VOCABS:
        for d in DEPTHS:
            vals = []
            for ep in EPOCHS:
                a, b = best(cells, (64, d, v, ep)), best(cells, (16, d, v, ep))
                ok = complete(cells, (64, d, v, ep)) and complete(cells, (16, d, v, ep))
                vals.append(f"{a['bpb'] - b['bpb']:+.4f}" if a and b and ok else "—")
            lines.append(f"| sp{v} | d{d} | " + " | ".join(vals) + " |")
    lines += ["", "## Tokenizer steps", "",
              "Δ1 = L(sp4096) - L(sp1024), Δ2 = L(sp16384) - L(sp4096); negative means the larger vocab is better.", "",
              "| batch | epochs | " + " | ".join(f"d{d}" for d in DEPTHS) + " |", "|---|---|" + "---|" * len(DEPTHS)]
    for batch in (16, 64):
        for ep in EPOCHS:
            vals = []
            for d in DEPTHS:
                bs = [best(cells, (batch, d, v, ep)) for v in te.VOCABS]
                ok = all(bs) and all(complete(cells, (batch, d, v, ep)) for v in te.VOCABS)
                vals.append(f"{bs[1]['bpb'] - bs[0]['bpb']:+.3f}, {bs[2]['bpb'] - bs[1]['bpb']:+.3f}" if ok else "—")
            lines.append(f"| {batch} | {ep} | " + " | ".join(vals) + " |")
    lines += ["", "## Grid edges (batch 64)", "", "| tokenizer | depth | " + " | ".join(f"{ep} ep" for ep in EPOCHS) + " |",
              "|---|---|" + "---|" * len(EPOCHS)]
    for v in te.VOCABS:
        for d in DEPTHS:
            lines.append(f"| sp{v} | d{d} | " + " | ".join(edge(cells, (64, d, v, ep)) or "interior" for ep in EPOCHS)
                         + " |")
    lines += ["", "## Overfitting at the tuned point", "",
              "Best batch-64 run per cell whose final loss is above its best loss during training:", ""]
    over = []
    for v in te.VOCABS:
        for d in DEPTHS:
            for ep in EPOCHS:
                b = best(cells, (64, d, v, ep))
                if b and b.get("best_bpb") is not None and b["best_bpb"] < b["bpb"] - 1e-9:
                    over.append(f"d{d} sp{v} {ep} ep: final {b['bpb']:.4f}, best {b['best_bpb']:.4f}")
    lines += ["; ".join(over) if over else "none.", "", "## Batch 16 d8 on its full grid", "",
              "| tokenizer | " + " | ".join(f"{ep} ep" for ep in EPOCHS) + " |", "|---|" + "---|" * len(EPOCHS)]
    for v in te.VOCABS:
        vals = []
        for ep in EPOCHS:
            b = best(cells, (16, 8, v, ep), common=False)
            vals.append(f"{b['bpb']:.4f} ({b['lr']:g}, {b['wd']:g})" if b else "—")
        lines.append(f"| sp{v} | " + " | ".join(vals) + " |")
    lines += ["", "![b64 vs b16](b64_vs_b16.png)", ""]
    events = []
    for r in new:
        logs = tv.expand(tv.ROOT) / tb64.EXPT / "slurm-logs"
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
              ["name", "expt", "batch", "depth", "vocab", "epochs", "lr", "wd", "common", "complete", "loss", "bpb",
               "best_bpb", "node", "gpu", "commit", "job_id", "run_dir"])
    diff = training_code_diff(commits)
    lines += ["## Notes", "",
              "- Single seed per run; gaps under about 0.005 are within the fit scatter seen on earlier grids.",
              "- Batch 64 runs: one per A100 on ILC (il and il-interactive only), evaluated in batches of 64.",
              "- Batch 64 commits " + ", ".join(h[:7] for h in commits) + ": "
              + ("training code identical." if not diff else f"training code differs:\n\n```\n{diff}\n```")]
    (out / "tokb64_report.md").write_text("\n".join(lines) + "\n")
    print(out / "tokb64_report.md")


if __name__ == "__main__":
    main()
