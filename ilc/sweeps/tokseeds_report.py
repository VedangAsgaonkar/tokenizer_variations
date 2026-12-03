import argparse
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

from ilc.sweeps import tokepoch as te
from ilc.sweeps import tokseeds as ts
from ilc.sweeps import tokvocab as tv
from ilc.sweeps.tokepoch_report import floor_profile, law, nonemb, training_code_diff
from ilc.sweeps.tokvocab_report import INK, VOCAB_COLOR, git, read_jsonl, style, write_csv


def load():
    cells, rows = {}, []
    for d in ts.DEPTHS:
        for v in ts.VOCABS:
            for ep in ts.EPOCHS:
                lr, wd = ts.best_config(v, ep, d)
                orig_run = te.runs_dir(ts.SOURCE.EXPT) / te.name(v, ep, lr, wd, d, ts.BATCH)
                orig = pickle.loads((orig_run / "result.pkl").read_bytes())["val_bpb"]
                seeds = []
                for s in ts.SEEDS:
                    run = te.runs_dir(ts.EXPT) / ts.name(v, ep, lr, wd, d, s)
                    row = dict(name=run.name, depth=d, vocab=v, epochs=ep, lr=lr, wd=wd, seed=s, run_dir=str(run),
                               complete=False)
                    if (run / "result.pkl").exists():
                        obj = pickle.loads((run / "result.pkl").read_bytes())
                        row.update(complete=True, bpb=obj["val_bpb"], loss=obj["val_loss"],
                                   provenance=obj["provenance"])
                        seeds.append(obj["val_bpb"])
                    rows.append(row)
                n = len(seeds)
                mean = float(np.mean(seeds)) if seeds else None
                sd = float(np.std(seeds, ddof=1)) if n > 1 else None
                cells[(d, v, ep)] = dict(depth=d, vocab=v, epochs=ep, lr=lr, wd=wd, orig=orig, seeds=seeds, n=n,
                                         mean=mean, sd=sd, se=sd / math.sqrt(n) if sd is not None else None)
    return cells, rows


def gap(cells, d, ep, a, b):
    x, y = cells[(d, b, ep)], cells[(d, a, ep)]
    if x["mean"] is None or y["mean"] is None or x["se"] is None or y["se"] is None:
        return None
    diff = x["mean"] - y["mean"]
    se = math.sqrt(x["se"] ** 2 + y["se"] ** 2)
    return diff, se


def fmt_gap(g):
    if g is None:
        return "—"
    diff, se = g
    mark = "**" if abs(diff) > 2 * se else ""
    return f"{mark}{diff:+.4f} ± {se:.4f}{mark}"


def plot(cells, out):
    fig, axes = plt.subplots(1, len(ts.EPOCHS), figsize=(16, 5), facecolor=INK["surface"])
    for ax, ep in zip(axes, ts.EPOCHS):
        for k, v in enumerate(ts.VOCABS):
            color = VOCAB_COLOR[v]
            cs = [cells[(d, v, ep)] for d in ts.DEPTHS if cells[(d, v, ep)]["mean"] is not None]
            n = np.array([nonemb(v, c["depth"]) / 1e6 for c in cs]) * 1.025 ** (k - 1)
            ax.errorbar(n, [c["mean"] for c in cs], yerr=[c["se"] or 0 for c in cs], color=color, marker="o",
                        markersize=7, linewidth=2, capsize=3, label=f"sp{v}: mean of {ts.SEEDS[-1]} new seeds ± SE")
            for x, c in zip(n, cs):
                ax.plot([x] * len(c["seeds"]), c["seeds"], ".", color=color, alpha=0.35, markersize=5)
                ax.plot([x], [c["orig"]], marker="o", markersize=7, markerfacecolor=INK["surface"],
                        markeredgecolor=color, markeredgewidth=1.5, linestyle="none")
        ax.set_xscale("log")
        ax.set_xticks([4, 10, 30])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("non-embedding parameters (M)")
        ax.set_title(f"{ep} epoch{'s' if ep > 1 else ''}, batch 64, 30,000 rows", fontsize=10)
        style(ax)
    axes[0].set_ylabel("final val bits per byte")
    handles = [matplotlib.lines.Line2D([], [], color=VOCAB_COLOR[v], marker="o", linewidth=2, label=f"sp{v}")
               for v in ts.VOCABS]
    handles += [matplotlib.lines.Line2D([], [], color=INK["secondary"], marker="o", linewidth=2,
                                        label="mean of 3 new seeds ± SE"),
                matplotlib.lines.Line2D([], [], color=INK["secondary"], marker=".", linestyle="none", alpha=0.5,
                                        label="individual seeds"),
                matplotlib.lines.Line2D([], [], color=INK["secondary"], marker="o", markerfacecolor=INK["surface"],
                                        linestyle="none", label="original grid-selected run")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9, labelcolor=INK["secondary"])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "seeds.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cells, rows = load()
    plot(cells, out)
    done = [r for r in rows if r["complete"]]
    commits = sorted({r["provenance"]["commit"] for r in done},
                     key=lambda h: int(git("show", "-s", "--format=%ct", h) or 0))
    gpus = sorted({r["provenance"]["gpu"] for r in done})
    lines = [
        "# Seed replicates: batch 64, 30,000 rows, d4-d8, 1 / 4 / 16 epochs",
        "",
        f"Generated by `ilc/sweeps/tokseeds_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on "
        f"{socket.gethostname().split('.')[0]} from commit `{git('rev-parse', '--short', 'HEAD')}`. Do not hand-edit; "
        f"rerun `pixi run python -m ilc.sweeps.tokseeds_report --out {args.out}`.",
        "",
        f"- Seed runs complete: {len(done)}/{len(rows)} (`{ts.EXPT}`, result objects `{te.runs_dir(ts.EXPT)}/<run>/result.pkl`, "
        f"slurm logs `{tv.expand(tv.ROOT) / ts.EXPT / 'slurm-logs'}`).",
        f"- Configs: the best grid run of each cell of `{ts.SOURCE.EXPT}` (adaptively extended grids). Original runs: "
        "model seed 42, course batch order. New seeds s = 1, 2, 3: model seed 1000 + s, batch order permuted with seed s "
        "(same batches, different order).",
        f"- Commits: {', '.join(h[:7] for h in commits) or '—'}; GPUs: {', '.join(gpus) or '—'}.",
        "",
        "Uncertainties: SD is the sample standard deviation over the 3 new seeds; SE = SD / sqrt(3) is the standard "
        "error of their mean. The original run is excluded from means because it was selected as the minimum of its "
        "grid (biased low); 'orig - mean' measures that selection bias. Gaps are differences of seed means with "
        "SE = sqrt(SE_a^2 + SE_b^2); bold gaps exceed 2 SE.",
        "",
        "## Seed spread",
        "",
        "| epochs | median SD | max SD | mean of (orig - mean) |",
        "|---|---|---|---|",
    ]
    for ep in ts.EPOCHS:
        cs = [c for c in cells.values() if c["epochs"] == ep and c["sd"] is not None]
        sds = [c["sd"] for c in cs]
        bias = [c["orig"] - c["mean"] for c in cs]
        lines.append(f"| {ep} | {np.median(sds):.4f} | {max(sds):.4f} | {np.mean(bias):+.4f} |" if cs else f"| {ep} | — | — | — |")
    lines += ["", "## Mean ± SE over the 3 new seeds (original run in brackets)", "",
              "| tokenizer | epochs | " + " | ".join(f"d{d}" for d in ts.DEPTHS) + " |", "|---|---|" + "---|" * len(ts.DEPTHS)]
    for v in ts.VOCABS:
        for ep in ts.EPOCHS:
            vals = []
            for d in ts.DEPTHS:
                c = cells[(d, v, ep)]
                vals.append(f"{c['mean']:.4f} ± {c['se']:.4f} ({c['orig']:.4f})" if c["se"] is not None else "—")
            lines.append(f"| sp{v} | {ep} | " + " | ".join(vals) + " |")
    lines += ["", "## Tokenizer gaps on seed means", "",
              "sp4096 - sp1024 and sp16384 - sp4096 (negative = the larger vocab is better); also sp16384 - sp1024.", "",
              "| epochs | gap | " + " | ".join(f"d{d}" for d in ts.DEPTHS) + " |", "|---|---|" + "---|" * len(ts.DEPTHS)]
    for ep in ts.EPOCHS:
        for a, b in ((1024, 4096), (4096, 16384), (1024, 16384)):
            lines.append(f"| {ep} | sp{b} - sp{a} | " + " | ".join(fmt_gap(gap(cells, d, ep, a, b)) for d in ts.DEPTHS) + " |")
    laws = []
    for ep in ts.EPOCHS:
        for v in ts.VOCABS:
            cs = [cells[(d, v, ep)] for d in ts.DEPTHS if cells[(d, v, ep)]["mean"] is not None]
            if len(cs) >= 3:
                laws.append(dict(kind=f"{ep} ep", epochs=ep, vocab=v, depths=[c["depth"] for c in cs],
                                 **law([nonemb(v, c["depth"]) / 1e6 for c in cs], [c["mean"] for c in cs])))
    lines += ["", "## Power law on seed means", "",
              "L = A x N^-α on log-log (± = SE of the slope from the 5 means), and E + A x N^-α with E shared across "
              "tokenizers per epoch count (95% profile range of E).", "",
              "| epochs | pure α sp1024 / sp4096 / sp16384 | shared E (95% range) | α at E |", "|---|---|---|---|"]
    for ep in ts.EPOCHS:
        ls = [f for f in laws if f["epochs"] == ep]
        if not ls:
            continue
        pure = " / ".join(f"{f['pure']['alpha']:.3f} ± {f['pure']['alpha_se']:.3f}" for f in ls)
        fl = floor_profile(ls)
        lines.append(f"| {ep} | {pure} | {fl['e']:.3f} ({fl['lo']:.2f} - {fl['hi']:.2f}) | "
                     + " / ".join(f"{a:.3f}" for a in fl["alpha"]) + " |")
    lines += ["", "![seeds](seeds.png)", ""]
    events = []
    for r in rows:
        logs = tv.expand(tv.ROOT) / ts.EXPT / "slurm-logs"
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
              ["name", "depth", "vocab", "epochs", "lr", "wd", "seed", "complete", "loss", "bpb", "node", "gpu", "commit",
               "job_id", "run_dir"])
    diff = training_code_diff(commits)
    lines += ["## Notes", "",
              "- All seed runs: ILC A100 (il-interactive), one per GPU, eval batch 64. The original grid runs mixed A100 "
              "and H100.",
              "- Commits " + ", ".join(h[:7] for h in commits) + ": "
              + ("training code identical." if not diff else f"training code differs:\n\n```\n{diff}\n```")]
    (out / "tokseeds_report.md").write_text("\n".join(lines) + "\n")
    print(out / "tokseeds_report.md")


if __name__ == "__main__":
    main()
