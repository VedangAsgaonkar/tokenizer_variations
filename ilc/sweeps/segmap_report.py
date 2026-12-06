import argparse
import csv
import pickle
import re
import socket
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ilc.submit import ROOT
from ilc.sweeps import tokvocab as tv
from ilc.sweeps.tokvocab_report import INK, git, style, write_csv

OUT = tv.expand(ROOT) / "segmap"
BUDGETS = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20)
LEVELS = (9.0, 9.2, 9.4, 9.6, 9.8, 9.9, 10.0)
PAIRS = ((0.0, 0.05), (0.0, 0.10), (0.05, 0.15), (0.10, 0.20), (0.0, 0.20))
BLUE_DARK, BLUE_LIGHT, RED, GREY = "#1c5cab", "#cde2fb", "#c62f2f", "#898781"
STATS = ("bytes_per_token", "entropy", "renyi", "types_used", "types_90", "types_99", "median_type_count",
         "p10_type_count", "rarest_used_count", "tokens")


def hull(points, upper):
    pts = sorted(set(points))
    out = []
    for p in pts:
        while len(out) >= 2:
            (x1, y1), (x2, y2) = out[-2], out[-1]
            cross = (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)
            if (cross >= 0) if upper else (cross <= 0):
                out.pop()
            else:
                break
        out.append(p)
    return np.array(out)


def at(curve, x):
    return float(np.interp(x, curve[:, 0], curve[:, 1], left=np.nan, right=np.nan))


def crossing(curve, y):
    xs = []
    for (x1, y1), (x2, y2) in zip(curve[:-1], curve[1:]):
        if (y1 - y) * (y2 - y) <= 0 and y1 != y2:
            xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
    return xs


def natural(entropy_csv):
    rows = list(csv.DictReader(open(entropy_csv))) if entropy_csv and Path(entropy_csv).exists() else []
    return {r["tokenizer"]: (float(r["bytes_per_token"]), float(r["shannon_bits_per_token"])) for r in rows
            if r["split"] == "train"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--entropy-csv", default="")
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    d = pickle.loads((OUT / "map.pkl").read_bytes())
    meta, pts = d["meta"], d["points"]
    write_csv(out / "points.csv", [{k: p[k] for k in ("family", "mu", "sign", "iter") + STATS} for p in pts],
              ["family", "mu", "sign", "iter", *STATS])
    log = next(iter(sorted((OUT / "slurm-logs").glob(f"{meta['run_id']}_*.out"))), None)
    head = log.read_text().split("\n", 3)[:3] if log else []
    commit = next((m.group(1) for line in head for m in [re.search(r"commit=([0-9a-f]+)", line)] if m), "")
    job = log.stem.rsplit("_", 1)[-1] if log else ""
    write_csv(out / "provenance.csv", [dict(run_id=meta["run_id"], job_id=job, node=meta["node"], commit=commit,
                                            outcome="complete", result=str(OUT / "map.pkl"), stdout_log=str(log))],
              ["run_id", "job_id", "node", "commit", "outcome", "result", "stdout_log"])
    default = next(p for p in pts if p["family"] == "default BPE")
    minimum = [p for p in pts if p["family"] == "min tokens"][0]
    b0 = minimum["bytes_per_token"]
    ties = [p for p in pts if p["family"] != "max tokens" and abs(p["bytes_per_token"] - b0) < 1e-9]
    low_pts = [(p["bytes_per_token"], p["entropy"]) for p in pts if p["family"] == "prefer frequent"]
    high_pts = [(p["bytes_per_token"], p["entropy"]) for p in pts if p["family"] in ("prefer rare", "default BPE")]
    edge = [(b0, min(p["entropy"] for p in ties)), (b0, max(p["entropy"] for p in ties))]
    lower = hull([q for q in low_pts if q[0] <= b0] + edge[:1], upper=False)
    upper = hull([q for q in high_pts if q[0] <= b0] + edge[1:], upper=True)
    band = {}
    for r in BUDGETS:
        b = b0 / (1 + r)
        band[r] = (b, at(lower, b), at(upper, b))
    nat = natural(args.entropy_csv)
    fig, ax = plt.subplots(figsize=(8.5, 5.6), facecolor=INK["surface"])
    xs = np.linspace(max(lower[0, 0], upper[0, 0]), b0, 200)
    ax.fill_between(xs, [at(lower, x) for x in xs], [at(upper, x) for x in xs], color=BLUE_LIGHT, alpha=0.7, lw=0)
    ax.plot(upper[:, 0], upper[:, 1], "-", color=BLUE_DARK, lw=2, label="upper edge: prefer rare pieces")
    ax.plot(lower[:, 0], lower[:, 1], "--", color=BLUE_DARK, lw=2, label="lower edge: prefer frequent pieces")
    sol = [p for p in pts if p["family"] in ("prefer rare", "prefer frequent")]
    ax.plot([p["bytes_per_token"] for p in sol], [p["entropy"] for p in sol], ".", color=BLUE_DARK, alpha=0.25,
            markersize=4, label="individual segmentations")
    ax.plot([default["bytes_per_token"]], [default["entropy"]], "o", color=INK["primary"], markersize=8,
            label="sp4096 default BPE")
    ax.plot([b0], [minimum["entropy"]], "o", markerfacecolor=INK["surface"], markeredgecolor=INK["primary"],
            markeredgewidth=1.5, markersize=8, linestyle="none", label="shortest cut (fewest tokens)")
    ax.axvline(b0, color=GREY, lw=1, ls=":")
    for name, (bx, hy) in nat.items():
        if name == "sp4096":
            continue
        ax.plot([bx], [hy], "D", color=GREY, markersize=6)
        ax.annotate(name, (bx, hy), xytext=(6, -3), textcoords="offset points", fontsize=8, color=INK["secondary"])
    ra, rb = PAIRS[2]
    (xa, la, ua), (xb, lb, ub) = band[ra], band[rb]
    h0, h1 = max(la, lb), min(ua, ub)
    if h1 > h0:
        ax.plot([xb, xa, xa, xb, xb], [h0, h0, h1, h1, h0], "-", color=RED, lw=1.5,
                label=f"example 2x2: +{ra:.0%} / +{rb:.0%} tokens")
    ax.set_xlim(2.6, 3.6)
    ax.set_ylim(8.4, 10.4)
    ax.set_xlabel("bytes per token (compression; right = fewer tokens)")
    ax.set_ylabel("unigram entropy (bits per token)")
    ax.set_title("Reachable (compression, entropy) with the sp4096 vocabulary, 30,000 rows", fontsize=10)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"], loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_segmap.png", dpi=150)
    plt.close(fig)
    L = ["# Segmentation feasibility map: sp4096 vocabulary, fixed", "",
         f"Generated by `ilc/sweeps/segmap_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on "
         f"{socket.gethostname().split('.')[0]} from commit `{git('rev-parse', '--short', 'HEAD')}`; do not hand-edit. "
         f"Map computed by `ilc.segment:run_map` (job {job}, node {meta['node']}, commit `{commit[:7]}`), result object "
         f"`{OUT / 'map.pkl'}`, log `{log}`. Every point is in `points.csv`.", "",
         f"**What is fixed.** The 4096-entry sp4096 vocabulary and the text: the first {meta['rows']:,} train rows "
         f"({meta['bytes']:,} bytes, {meta['word_types']:,} distinct words). Only the segmentation changes. Each word "
         "(a run of characters, with its leading space) is cut into vocabulary pieces by a shortest-path search with "
         "per-token cost mu + s x surprisal, where surprisal = -log2 of the piece's frequency (normalized to mean 1). "
         "s = +1 prefers frequent pieces, s = -1 rare ones, and mu sets how much an extra token costs. "
         f"Frequencies start from default BPE and are re-estimated from each solution ({meta['iters']} rounds, damping "
         f"{meta['damp']}). Every word is always cut the same way (deterministic, consistent). Characters outside the "
         "vocabulary use the same byte fallback in every variant.", "",
         "**Reading the edges.** The upper edge is the concave hull of the rare-preferring solutions; mixing two "
         "segmentations word by word reaches at least that entropy, so it is conservative. The lower edge is the "
         "convex hull of the frequent-preferring solutions; between solutions it may be slightly optimistic. Entropy "
         "counts text tokens only (no specials), as in `results/tok4096_entropy`.", "",
         "## Reference points", "",
         "| segmentation | bytes/token | tokens vs shortest | H (bits/tok) | Rényi-2.5 | types for 90% | median count per vocab entry |",
         "|---|---|---|---|---|---|---|"]
    for name, p in (("sp4096 default BPE", default), ("shortest cut", minimum)):
        L.append(f"| {name} | {p['bytes_per_token']:.3f} | {b0 / p['bytes_per_token'] - 1:+.1%} | "
                 f"{p['entropy']:.3f} | {p['renyi']:.3f} | {p['types_90']} | {p['median_type_count']:.0f} |")
    L += ["", "## 1. Entropy range at fixed compression", "",
          "| tokens vs shortest cut | bytes/token | lowest H | highest H | range (bits/tok) |", "|---|---|---|---|---|"]
    for r in BUDGETS:
        b, lo, hi = band[r]
        L.append(f"| +{r:.0%} | {b:.3f} | {lo:.3f} | {hi:.3f} | {hi - lo:.3f} |")
    L += ["", "## 2. Compression range at fixed entropy", "",
          "| H (bits/tok) | most bytes/token | fewest bytes/token | extra tokens across the range |",
          "|---|---|---|---|"]
    for h in LEVELS:
        hi_b = max(crossing(lower, h) + ([b0] if edge[0][1] <= h <= edge[1][1] else []), default=np.nan)
        lo_b = min(crossing(upper, h), default=np.nan)
        if np.isnan(hi_b) or np.isnan(lo_b) or lo_b >= hi_b:
            L.append(f"| {h:.1f} | — | — | not reachable on both edges |")
        else:
            L.append(f"| {h:.1f} | {hi_b:.3f} | {lo_b:.3f} | {hi_b / lo_b - 1:.1%} |")
    L += ["", "## 3. 2x2 designs (two compression levels x two entropy levels)", "",
          "Both entropy levels must be reachable at both compression levels: the shared interval is "
          "[max of the lower edges, min of the upper edges].", "",
          "| compression levels (tokens vs shortest) | shared H interval | width (bits/tok) |", "|---|---|---|"]
    for ra, rb in PAIRS:
        (_, la, ua), (_, lb, ub) = band[ra], band[rb]
        h0, h1 = max(la, lb), min(ua, ub)
        L.append(f"| +{ra:.0%} and +{rb:.0%} | " + (f"{h0:.3f} - {h1:.3f} | {h1 - h0:.3f} |" if h1 > h0 else "none | — |"))
    if nat:
        L += ["", "## Context: natural 4096 tokenizers (own vocabularies, same text)", "",
              "| tokenizer | bytes/token | H | inside the sp4096 band? |", "|---|---|---|---|"]
        for name, (bx, hy) in nat.items():
            if name == "sp4096":
                continue
            lo, hi = at(lower, bx), at(upper, bx)
            inside = "beyond the shortest cut" if bx > b0 else ("yes" if lo <= hy <= hi else
                                                                 f"no (band {lo:.2f}-{hi:.2f})")
            L.append(f"| {name} | {bx:.3f} | {hy:.3f} | {inside} |")
    L += ["", "![map](fig_segmap.png)", "",
          "## Caveats", "",
          "- Surprisal is a proxy objective for entropy; the edges are the best found, not proven optima.",
          "- Lower-compression variants are deliberately sub-optimal segmentations of the same vocabulary; they are "
          "not tokenizers anyone would train.",
          "- One 30k-row subset; deterministic computation (no seeds)."]
    (out / "segmap.md").write_text("\n".join(L) + "\n")
    print(out / "segmap.md")


if __name__ == "__main__":
    main()
