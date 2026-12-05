import argparse
import csv
import json
import socket
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from ilc.sweeps import tok32_report as t32r
from ilc.sweeps import tokseeds as ts
from ilc.sweeps import tokseeds_report as tsr
from ilc.sweeps.tokepoch_report import floor_profile, law, nonemb
from ilc.sweeps.tokvocab_report import INK, VOCAB_COLOR, VOCAB_DASH, VOCAB_MARKER, git, style

VOCABS = (1024, 4096, 16384)
DEPTHS = (4, 5, 6, 7, 8)
MULTS = (0.5, 1.0, 2.0, 4.0)
BASE_ROWS = 600_000
EPOCHS = ts.EPOCHS + (t32r.EP,)
FLOOR_EPOCHS = (32, 16, 4)


def unique_cells(grid_json):
    g = json.loads(Path(grid_json).read_text())
    cells = {(c["vocab"], c["depth"], float(c["mult"])): c for c in g["cells"]}
    tests = {(t["small"], t["big"]): t for t in g["kaplan_tests"]}
    return cells, g["kaplan"]["free α_N, shared α_D"], tests


def log_ticks(ax, ticks, fmt):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fmt))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def fig_compute(cells, laws_n, laws_d, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=INK["surface"])
    for v in VOCABS:
        color = VOCAB_COLOR[v]
        f = laws_n[v]
        n = np.array(f["n"])
        axes[0].plot(n, f["loss"], VOCAB_MARKER[v], color=color, markersize=7)
        grid = np.geomspace(n.min(), n.max(), 50)
        axes[0].plot(grid, f["pure"]["amplitude"] * grid ** -f["pure"]["alpha"], VOCAB_DASH[v], color=color,
                     linewidth=2, label=f"sp{v}: α_N {f['pure']['alpha']:.3f}")
        f = laws_d[v]
        rows = np.array(f["n"]) * 1e6
        axes[1].plot(rows, f["loss"], VOCAB_MARKER[v], color=color, markersize=7)
        grid = np.geomspace(rows.min(), rows.max(), 50)
        axes[1].plot(grid, f["pure"]["amplitude"] * (grid / 1e6) ** -f["pure"]["alpha"], VOCAB_DASH[v], color=color,
                     linewidth=2, label=f"sp{v}: α_D {f['pure']['alpha']:.3f}")
    log_ticks(axes[0], [4, 10, 30], lambda x, _: f"{x:g}")
    axes[0].set_xlabel("non-embedding parameters (M)")
    axes[0].set_title("Loss vs model size (d4-d8, 600k rows)", fontsize=10)
    log_ticks(axes[1], [300_000, 600_000, 1_200_000, 2_400_000], lambda x, _: f"{x / 1000:g}k")
    axes[1].set_xlabel("training rows, one pass")
    axes[1].set_title("Loss vs data (d8)", fontsize=10)
    axes[0].set_ylabel("val bits per byte (tuned optimum)")
    for ax in axes:
        ax.legend(frameon=False, fontsize=9, labelcolor=INK["secondary"])
        style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_compute.png", dpi=150)
    plt.close(fig)


def fig_data(cells, out):
    fig, axes = plt.subplots(1, len(EPOCHS), figsize=(19, 4.6), facecolor=INK["surface"])
    for ax, ep in zip(axes, EPOCHS):
        for k, v in enumerate(VOCABS):
            cs = [cells[(d, v, ep)] for d in DEPTHS]
            n = np.array([nonemb(v, d) / 1e6 for d in DEPTHS]) * 1.02 ** (k - 1)
            ax.errorbar(n, [c["mean"] for c in cs], yerr=[c["se"] for c in cs], color=VOCAB_COLOR[v],
                        marker=VOCAB_MARKER[v], linestyle=VOCAB_DASH[v], markersize=7, linewidth=2, capsize=3,
                        label=f"sp{v}")
        log_ticks(ax, [4, 10, 30], lambda x, _: f"{x:g}")
        ax.set_xlabel("non-embedding parameters (M)")
        ax.set_title(f"{ep} epoch{'s' if ep > 1 else ''} over 30,000 rows", fontsize=10)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK["secondary"])
        style(ax)
    axes[0].set_ylabel("val bits per byte (mean of 3 seeds ± SE)")
    fig.tight_layout()
    fig.savefig(out / "fig_data.png", dpi=150)
    plt.close(fig)


def gap_cell(cells, d, ep, a, b):
    x, y = cells[(d, b, ep)], cells[(d, a, ep)]
    diff, se = x["mean"] - y["mean"], (x["se"] ** 2 + y["se"] ** 2) ** 0.5
    return f"**{diff:+.3f}**" if abs(diff) > 2 * se else f"{diff:+.3f} ± {se:.3f}"


def provenance(sources, out):
    rows, fields = [], ["source"]
    for name, path in sources:
        p = Path(path)
        if not p.exists():
            continue
        for r in csv.DictReader(open(p)):
            rows.append(dict(r, source=name))
            fields += [k for k in r if k not in fields]
    with open(out / "provenance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--results", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    res = Path(args.results)
    ucells, kap, ktests = unique_cells(res / "tokgrid" / "tokgrid.json")
    p_alpha_n = ktests[("shared α_N, shared α_D", "free α_N, shared α_D")]["p"]
    p_alpha_d = ktests[("free α_N, shared α_D", "free α_N, free α_D")]["p"]
    excluded = [c for c in ucells.values() if c.get("opt") is None]
    outside = [c for c in ucells.values() if c.get("opt") is not None and "outside" in (c.get("flag") or "")]
    laws_n = {v: law([nonemb(v, d) / 1e6 for d in DEPTHS], [ucells[(v, d, 1.0)]["opt"] for d in DEPTHS]) for v in VOCABS}
    laws_d = {v: law([m * BASE_ROWS / 1e6 for m in MULTS], [ucells[(v, 8, m)]["opt"] for m in MULTS]) for v in VOCABS}
    dcells, drows = tsr.load()
    c32, _ = t32r.load()
    dcells.update(c32)
    runs32 = t32r.all_runs()
    seeds32 = sum(1 for r in runs32 if r["name"].rsplit("-", 1)[-1] in {f"s{s}" for s in ts.SEEDS})
    fig_compute(ucells, laws_n, laws_d, out)
    fig_data(dcells, out)
    dlaws = {ep: {v: law([nonemb(v, d) / 1e6 for d in DEPTHS], [dcells[(d, v, ep)]["mean"] for d in DEPTHS])
                  for v in VOCABS} for ep in EPOCHS}
    floors = {ep: floor_profile([dict(dlaws[ep][v], kind=f"{ep} ep", vocab=v) for v in VOCABS]) for ep in FLOOR_EPOCHS}
    prov = provenance([("compute-constrained grid", res / "tokgrid" / "provenance.csv"),
                       ("data-constrained grid", res / "tokepoch_b64_all" / "provenance.csv"),
                       ("data-constrained seeds", res / "tokseeds" / "provenance.csv"),
                       ("data-constrained 32 epochs", res / "tok32" / "provenance.csv")], out)
    gap32 = {d: tsr.gap(dcells, d, 32, 1024, 16384) for d in DEPTHS}
    sig32 = [d for d in DEPTHS if gap32[d][0] > 2 * gap32[d][1]]
    mono32 = [d for d in DEPTHS if all(g[0] > 2 * g[1] for g in (tsr.gap(dcells, d, 32, 1024, 4096),
                                                                  tsr.gap(dcells, d, 32, 4096, 16384)))]
    more = {v: [(d, dcells[(d, v, 32)]["mean"] - dcells[(d, v, 16)]["mean"],
                 (dcells[(d, v, 32)]["se"] ** 2 + dcells[(d, v, 16)]["se"] ** 2) ** 0.5) for d in DEPTHS]
            for v in VOCABS}
    shrink = [dlaws[ep][v]["pure"]["alpha"] / laws_n[v]["pure"]["alpha"] for ep in FLOOR_EPOCHS for v in VOCABS]
    regimes = [("unique data", laws_n)] + [(f"{ep} epochs", dlaws[ep]) for ep in EPOCHS]
    unordered = [name for name, lw in regimes
                 if not lw[1024]["pure"]["alpha"] > lw[4096]["pure"]["alpha"] > lw[16384]["pure"]["alpha"]]
    commits = sorted({r["commit"][:7] for r in prov if r.get("commit")})
    gpus = sorted({r["gpu"] for r in prov if r.get("gpu")})
    a = {v: kap["per_vocab"][str(v)]["alpha_D"] / (kap["per_vocab"][str(v)]["alpha_D"] + kap["per_vocab"][str(v)]["alpha_N"])
         for v in VOCABS}
    sd = {ep: np.median([c["sd"] for c in dcells.values() if c["epochs"] == ep]) for ep in EPOCHS}
    L = []
    L += ["# Tokenizer vocabulary size under compute and data constraints", "",
          f"Generated by `ilc/sweeps/final_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on "
          f"{socket.gethostname().split('.')[0]} from commit `{git('rev-parse', '--short', 'HEAD')}`; do not hand-edit. "
          "Sources: `results/tokgrid`, `results/tokepoch_b64_all`, `results/tokseeds`, `results/tok32` (each with its "
          "own report, runs.csv and provenance); `provenance.csv` here merges them.", "",
          "**Setup.** Course LM, depth dX = X layers of width 64X (d4-d8, 4-30M non-embedding parameters), untied "
          "embeddings. Tokenizers: Parameter Golf SentencePiece BPE with 1024 / 4096 / 16384 pieces, the same text "
          "re-tokenized for each. Batch 64 throughout, 1% warmup then linear decay, LR and weight decay tuned per "
          "cell. Loss: bits per byte on 1,000 held-out rows, so tokenizers are directly comparable.", "",
          "## 1. Compute-constrained: one pass over unique data", "",
          "Tuned optimum (quadratic fit over a 3x3 LR x WD grid), single seed. Model sweep at 600k rows; data sweep at "
          "d8 (0.5x-4x of 600k rows).", "",
          "| tokenizer | " + " | ".join(f"d{d}" for d in DEPTHS) + " | " + " | ".join(f"d8 {m:g}x" for m in MULTS) + " |",
          "|---|" + "---|" * (len(DEPTHS) + len(MULTS))]
    for v in VOCABS:
        L.append(f"| sp{v} | " + " | ".join(f"{ucells[(v, d, 1.0)]['opt']:.3f}" for d in DEPTHS) + " | "
                 + " | ".join(f"{ucells[(v, 8, m)]['opt']:.3f}" for m in MULTS) + " |")
    L += ["", "| tokenizer | α_N (L ∝ N^-α, d4-d8) | α_D (L ∝ D^-α, d8) | Kaplan α_N | Kaplan α_D | N_opt ∝ C^a |",
          "|---|---|---|---|---|---|"]
    for v in VOCABS:
        kv = kap["per_vocab"][str(v)]
        L.append(f"| sp{v} | {laws_n[v]['pure']['alpha']:.3f} ± {laws_n[v]['pure']['alpha_se']:.3f} | "
                 f"{laws_d[v]['pure']['alpha']:.3f} ± {laws_d[v]['pure']['alpha_se']:.3f} | {kv['alpha_N']:.3f} | "
                 f"{kv['alpha_D']:.3f} | {a[v]:.2f} |")
    L += ["", f"Kaplan form L = E + [(N_c/N)^(α_N/α_D) + D_c/D]^α_D fitted jointly on {kap['npts']} of {len(ucells)} "
          "cells (d4-d8 at 1x; d4, d6, d8 at 0.5x-4x; excluded: "
          + ", ".join(f"sp{c['vocab']} d{c['depth']} {c['mult']:g}x, no interior LR/WD optimum" for c in excluded)
          + f") with α_D shared across tokenizers: a separate α_D per tokenizer is not supported (p = {p_alpha_d:.2f}), a "
          f"separate α_N is (p = {p_alpha_n:.0e}). a = α_D / (α_N + α_D) is the share of extra compute that should "
          f"go to parameters. The floor E is not identified by these data (best fit E = {kap['E']:.2f}). ± is the "
          "standard error of the log-log slope. Fitted optimum slightly outside the LR/WD grid in "
          + ", ".join(f"sp{c['vocab']} d{c['depth']} {c['mult']:g}x" for c in outside) + ".", "",
          "![compute-constrained](fig_compute.png)", "",
          "## 2. Data-constrained: 30,000 rows (0.05x) repeated 1, 4, 16 or 32 times", "",
          "Best LR x WD per cell from an adaptively extended grid (645 runs), then 3 fresh seeds at that setting "
          f"(135 runs); 32 epochs the same way in a separate sweep ({len(runs32) - seeds32} grid runs, LR up to 1e-1, "
          f"and {seeds32} seed runs). Mean ± standard error over the 3 seeds; median seed SD {sd[32]:.3f} (32 epochs), "
          f"{sd[16]:.3f} (16), {sd[4]:.3f} (4), {sd[1]:.3f} (1).", "",
          "| epochs | tokenizer | " + " | ".join(f"d{d}" for d in DEPTHS) + " |", "|---|---|" + "---|" * len(DEPTHS)]
    for ep in EPOCHS:
        for v in VOCABS:
            L.append(f"| {ep} | sp{v} | " + " | ".join(f"{dcells[(d, v, ep)]['mean']:.3f} ± {dcells[(d, v, ep)]['se']:.3f}"
                                                       for d in DEPTHS) + " |")
    L += ["", "sp16384 - sp1024 (negative = larger vocab better; bold = more than 2 SE, otherwise ± SE shown):", "",
          "| epochs | " + " | ".join(f"d{d}" for d in DEPTHS) + " |", "|---|" + "---|" * len(DEPTHS)]
    for ep in EPOCHS:
        L.append(f"| {ep} | " + " | ".join(gap_cell(dcells, d, ep, 1024, 16384) for d in DEPTHS) + " |")
    L += ["", "![data-constrained](fig_data.png)", "",
          "## 3. Model-size exponent across regimes", "",
          "L ∝ N^-α over d4-d8 (unique data: tuned optima at 600k rows; 30k rows: seed means). ± = SE of the slope.", "",
          "| regime | sp1024 | sp4096 | sp16384 |", "|---|---|---|---|",
          "| unique data, one pass | " + " | ".join(f"{laws_n[v]['pure']['alpha']:.3f} ± {laws_n[v]['pure']['alpha_se']:.3f}"
                                                 for v in VOCABS) + " |"]
    for ep in EPOCHS[::-1]:
        L.append(f"| 30k rows, {ep} epoch{'s' if ep > 1 else ''} | "
                 + " | ".join(f"{dlaws[ep][v]['pure']['alpha']:.3f} ± {dlaws[ep][v]['pure']['alpha_se']:.3f}" for v in VOCABS)
                 + " |")
    L += ["", "With a floor shared by the three tokenizers, L = E + A N^-α: "
          + "; ".join(f"{ep} epochs E = {floors[ep]['e']:.2f} (95% {floors[ep]['lo']:.2f}-{floors[ep]['hi']:.2f})"
                      for ep in FLOOR_EPOCHS) + ". At 1 epoch and with unique data the floor is not identified.", "",
          "## Takeaways", "",
          "- **Unique data: the largest vocabulary is best at every model and data size tested**, but its lead "
          "shrinks with model size: it gains least from extra parameters (smallest α_N), while the data exponent is "
          "shared. Compute-optimal scaling should give larger vocabularies a slightly larger share of compute in "
          "parameters (a above).",
          "- **Data-constrained: the same shrinkage, faster.** Repetition (4-32 epochs) lowers every model-size "
          f"exponent to {min(shrink):.0%}-{max(shrink):.0%} of its unique-data value, and the large vocabulary's lead "
          "turns into a deficit as models grow. At 16 epochs sp16384 is best at "
          "d4, level at d5 and significantly worse from d6 on; at 4 epochs its lead shrinks to a tie at d8.",
          "- **32 epochs confirms it with a larger margin.** sp16384 - sp1024 = "
          + ", ".join(f"{gap32[d][0]:+.3f} (d{d})" for d in DEPTHS)
          + f"; more than 2 SE at {', '.join(f'd{d}' for d in sig32) or 'no depth'}. Loss rises monotonically with "
          f"vocabulary size (sp1024 < sp4096 < sp16384, each step more than 2 SE) at "
          f"{', '.join(f'd{d}' for d in mono32) or 'no depth'}.",
          "- **Doubling repetition from 16 to 32 epochs (twice the compute) hurts the large vocabulary most.** "
          "32 - 16 epochs, d4-d8: "
          + "; ".join(f"sp{v} " + ", ".join(f"{x:+.3f}" for _, x, _ in more[v])
                      + f" (worse by more than 2 SE at {sum(1 for _, x, s in more[v] if x > 2 * s)} of {len(DEPTHS)})"
                      for v in VOCABS) + ".",
          ("- **The ordering of model-size exponents, sp1024 > sp4096 > sp16384, holds in every regime.**"
           if not unordered else
           "- **The ordering of model-size exponents, sp1024 > sp4096 > sp16384, holds in every regime except "
           + ", ".join(unordered) + "** (table in section 3)."),
          "- **1 epoch over 30k rows at batch 64 is only 468 steps**: under-trained and the noisiest setting "
          "(seed SD 2-3x the others); read it with care.", "",
          "## Caveats", "",
          "- Unique-data cells are single seeds; data-constrained conclusions use 3 seeds at a setting chosen on one "
          "seed. One 30k-row subset only; depths span one decade of N.",
          f"- Hardware: {', '.join(gpus)}. Commits: {', '.join(commits)} (training code unchanged across them apart "
          "from the eval batch size, which does not change the token-weighted val loss)."]
    (out / "report.md").write_text("\n".join(L) + "\n")
    print(out / "report.md")


if __name__ == "__main__":
    main()
