import argparse
import csv
import pickle
import socket
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.pyplot as plt
import matplotlib.ticker

from ilc.sweeps import tokdata as tdd
from ilc.sweeps import tokepoch as te
from ilc.sweeps import tokepochd as ted
from ilc.sweeps import tokvocab as tv
from ilc.sweeps.tokepoch_report import training_code_diff
from ilc.sweeps.tokvocab_report import INK, VOCAB_COLOR, git, read_jsonl, style, write_csv

DEPTHS = tdd.DEPTHS
B16_MULTS = (0.05, 0.25, 1)
BASE_ROWS = 600_000


def load_b16():
    cells, rows = {}, []
    sources = [(te, lambda p: dict(vocab=p[0], mult=0.05, lr=p[2], wd=p[3], depth=te.DEPTH, epochs=p[1]), te.name),
               (ted, lambda p: dict(vocab=p[0], mult=0.05, lr=p[2], wd=p[3], depth=p[4], epochs=p[1]), te.name),
               (tdd, lambda p: dict(vocab=p[0], mult=p[1], lr=p[2], wd=p[3], depth=p[4], epochs=1), tdd.name)]
    for mod, parse, namer in sources:
        for p in mod.points():
            q = parse(p)
            if q["epochs"] != 1 or q["depth"] not in DEPTHS:
                continue
            run = te.runs_dir(mod.EXPT) / namer(*p)
            row = dict(q, batch=16, name=run.name, expt=mod.EXPT, run_dir=str(run), complete=False)
            if (run / "result.pkl").exists():
                obj = pickle.loads((run / "result.pkl").read_bytes())
                row.update(complete=True, bpb=obj["val_bpb"], loss=obj["val_loss"], provenance=obj["provenance"])
            rows.append(row)
            cells.setdefault((16, q["depth"], q["vocab"], q["mult"]), []).append(row)
    return cells, rows


def load_b64(path, cells):
    if not (path and Path(path).exists()):
        return
    for r in csv.DictReader(open(path)):
        if r["complete"] != "True" or int(r["depth"]) not in DEPTHS:
            continue
        key = (64, int(r["depth"]), int(r["vocab"]), float(r["mult"]))
        cells.setdefault(key, []).append(dict(lr=float(r["lr"]), wd=float(r["wd"]), bpb=float(r["bpb"]), complete=True))


def best(cells, key):
    done = [r for r in cells.get(key, []) if r["complete"]]
    return min(done, key=lambda r: r["bpb"]) if done else None


def complete(cells, key):
    rs = cells.get(key, [])
    return bool(rs) and all(r["complete"] for r in rs)


def edge(cells, key):
    rs = cells.get(key, [])
    b = best(cells, key)
    if not b:
        return ""
    lrs, wds = sorted({r["lr"] for r in rs}), sorted({r["wd"] for r in rs})
    flags = [n for n, hit in (("LR low", b["lr"] == lrs[0]), ("LR high", b["lr"] == lrs[-1]),
                              ("WD low", b["wd"] == wds[0]), ("WD high", b["wd"] == wds[-1])) if hit]
    return "/".join(flags)


def settings(cells):
    b64 = sorted({k[3] for k in cells if k[0] == 64})
    return [(16, m) for m in B16_MULTS] + [(64, m) for m in b64]


def plot(cells, out):
    fig, axes = plt.subplots(1, len(DEPTHS), figsize=(16, 5), facecolor=INK["surface"], sharey=False)
    for ax, d in zip(axes, DEPTHS):
        for v in te.VOCABS:
            for batch, kw in ((16, dict(linestyle="-", alpha=1.0, marker="o")),
                              (64, dict(linestyle=(0, (4, 3)), alpha=0.5, marker="s"))):
                ms = sorted(m for (b, dd, vv, m) in cells if b == batch and dd == d and vv == v)
                pts = [(m * BASE_ROWS, best(cells, (batch, d, v, m))) for m in ms if complete(cells, (batch, d, v, m))]
                pts = [(x, b["bpb"]) for x, b in pts if b]
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=VOCAB_COLOR[v], linewidth=2, markersize=7,
                            **kw)
        ax.set_xscale("log")
        ax.set_xticks([30_000, 150_000, 300_000, 600_000, 1_200_000, 2_400_000])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:g}k"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("rows seen once (one epoch)")
        ax.set_title(f"d{d}: best grid run", fontsize=10)
        style(ax)
    axes[0].set_ylabel("final val bits per byte")
    handles = [matplotlib.lines.Line2D([], [], color=VOCAB_COLOR[v], linewidth=2, label=f"sp{v}") for v in te.VOCABS]
    handles += [matplotlib.lines.Line2D([], [], color=INK["secondary"], marker="o", linewidth=2, label="batch 16"),
                matplotlib.lines.Line2D([], [], color=INK["secondary"], marker="s", linewidth=2, alpha=0.5,
                                        linestyle=(0, (4, 3)), label="batch 64 (earlier unique-data sweeps)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9, labelcolor=INK["secondary"])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "loss_vs_rows.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--b64-runs", default="")
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cells, rows = load_b16()
    load_b64(args.b64_runs, cells)
    plot(cells, out)
    new = [r for r in rows if r["expt"] == tdd.EXPT]
    done_new = [r for r in new if r["complete"]]
    commits = sorted({r["provenance"]["commit"] for r in done_new},
                     key=lambda h: int(git("show", "-s", "--format=%ct", h) or 0))
    gpus = sorted({r["provenance"]["gpu"] for r in done_new})
    sets = settings(cells)
    label = {s: f"b{s[0]} {s[1]:g}x" for s in sets}
    lines = [
        "# One epoch at batch 16 over 0.05x, 0.25x and 1x data, against batch 64",
        "",
        f"Generated by `ilc/sweeps/tokdata_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on "
        f"{socket.gethostname().split('.')[0]} from commit `{git('rev-parse', '--short', 'HEAD')}`. Do not hand-edit; "
        f"rerun `pixi run python -m ilc.sweeps.tokdata_report --out {args.out} --b64-runs {args.b64_runs}`.",
        "",
        f"- New runs (0.25x, 1x): {len(done_new)}/{len(new)} complete (`{tdd.EXPT}`, result objects "
        f"`{te.runs_dir(tdd.EXPT)}/<run>/result.pkl`, slurm logs `{tv.expand(tv.ROOT) / tdd.EXPT / 'slurm-logs'}`).",
        f"- 0.05x at batch 16: the 1-epoch cells of `{te.EXPT}` (d8) and `{ted.EXPT}` (d4, d6). Batch 64: the earlier "
        f"unique-data sweeps (`{args.b64_runs}`).",
        f"- New-run commits: {', '.join(h[:7] for h in commits) or '—'}; GPUs: {', '.join(gpus) or '—'}.",
        "",
        "## Setup",
        "",
        "One pass over the first N rows of the seed-42 order (0.05x = 30,000, 0.25x = 150,000, 1x = 600,000 rows), "
        "1% warmup then linear decay, single seed, final val bits per byte of the best grid run. Batch 16 grids: "
        "0.05x LR {1e-3, 3e-3, 1e-2} x WD {0.1, 0.3, 1, 3} (d8: LR {3e-4..1e-2} x WD {0.1..10}); 0.25x LR "
        "{1e-3, 3e-3, 1e-2} x WD {0.1, 0.3, 1}; 1x LR {1e-3, 3e-3, 1e-2} x WD {0.03, 0.1, 0.3}. Batch 64: LR "
        "{1e-3, 3e-3, 1e-2} x WD {0.1, 0.3, 1} (fill cells at small predicted WD used {0.03, 0.1, 0.3}). The 1x rows "
        "are identical at batch 16 and 64.",
        "",
        "## Best grid run (final val bits per byte; LR, WD)",
        "",
        "| tokenizer | depth | " + " | ".join(label[s] for s in sets) + " |",
        "|---|---|" + "---|" * len(sets),
    ]
    for v in te.VOCABS:
        for d in DEPTHS:
            vals = []
            for s in sets:
                key = (s[0], d, v, s[1])
                b = best(cells, key)
                if not b:
                    vals.append("—")
                    continue
                part = "" if complete(cells, key) else " [partial]"
                vals.append(f"{b['bpb']:.4f} ({b['lr']:g}, {b['wd']:g}){part}")
            lines.append(f"| sp{v} | d{d} | " + " | ".join(vals) + " |")
    lines += ["", "## Tokenizer steps", "",
              "Δ1 = L(sp4096) - L(sp1024), Δ2 = L(sp16384) - L(sp4096) from the best grid runs; negative means the "
              "larger vocab is better.", "", "| setting | " + " | ".join(f"d{d}" for d in DEPTHS) + " |",
              "|---|" + "---|" * len(DEPTHS)]
    for s in sets:
        vals = []
        for d in DEPTHS:
            bs = [best(cells, (s[0], d, v, s[1])) for v in te.VOCABS]
            ok = all(bs) and all(complete(cells, (s[0], d, v, s[1])) for v in te.VOCABS)
            vals.append(f"{bs[1]['bpb'] - bs[0]['bpb']:+.3f}, {bs[2]['bpb'] - bs[1]['bpb']:+.3f}" if ok else "—")
        lines.append(f"| {label[s]} | " + " | ".join(vals) + " |")
    lines += ["", "## Batch 16 minus batch 64 on the same 600,000 rows", "", "| tokenizer | " +
              " | ".join(f"d{d}" for d in DEPTHS) + " |", "|---|" + "---|" * len(DEPTHS)]
    for v in te.VOCABS:
        vals = []
        for d in DEPTHS:
            a, b = best(cells, (16, d, v, 1)), best(cells, (64, d, v, 1.0))
            vals.append(f"{a['bpb'] - b['bpb']:+.4f}" if a and b and complete(cells, (16, d, v, 1)) else "—")
        lines.append(f"| sp{v} | " + " | ".join(vals) + " |")
    lines += ["", "## Grid edges (batch 16, new runs)", "",
              "Where the best run sits on the edge of its grid (the optimum may lie outside).", "",
              "| tokenizer | depth | 0.25x | 1x |", "|---|---|---|---|"]
    for v in te.VOCABS:
        for d in DEPTHS:
            lines.append(f"| sp{v} | d{d} | {edge(cells, (16, d, v, 0.25)) or 'interior'} | "
                         f"{edge(cells, (16, d, v, 1)) or 'interior'} |")
    lines += ["", "![loss vs rows](loss_vs_rows.png)", ""]
    events = []
    for r in new:
        logs = tv.expand(tv.ROOT) / tdd.EXPT / "slurm-logs"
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
              ["name", "expt", "batch", "depth", "vocab", "mult", "lr", "wd", "complete", "loss", "bpb", "node", "gpu",
               "commit", "job_id", "run_dir"])
    diff = training_code_diff(commits)
    lines += ["## Notes", "",
              "- Single seed per run; gaps under about 0.005 are within the fit scatter seen on earlier grids.",
              "- New runs: one per GPU (A100 on ILC; H100 on Marlowe 8-GPU and 1-GPU holds), evaluated in batches of 64 "
              "(token-weighted val loss, unchanged by eval batch). Runs killed mid-training resumed from checkpoints "
              "(provenance.csv).",
              "- New-run commits " + ", ".join(h[:7] for h in commits) + ": "
              + ("training code identical." if not diff else f"training code differs:\n\n```\n{diff}\n```")]
    (out / "tokdata_report.md").write_text("\n".join(lines) + "\n")
    print(out / "tokdata_report.md")


if __name__ == "__main__":
    main()
