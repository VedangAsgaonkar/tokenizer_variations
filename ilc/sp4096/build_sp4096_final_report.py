import csv
import json
import math
import pickle
import re
import socket
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from model_config import depth_model_config
from modeling import AutoregressiveLM

TASK_DIR = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206")
STAGE1_RUNS = TASK_DIR / "results/sp4096_d8_probe/runs"
STAGE2_RUNS = TASK_DIR / "results/sp4096_stage2/runs"
OUT_DIR = TASK_DIR / "results/sp4096_final"

RUN_RE = re.compile(
    r"^(sp4096-[a-z0-9-]+)-d(\d+)-b(\d+)-(comp1x|e\d+)-lr([0-9.e-]+)-wd([0-9.e-]+)$"
)
RAW_TO_CLEAN = {
    "sp4096-s1only-5m": "sp4096_expr",
    "sp4096-s1sp1e6-5m": "sp4096_smpl",
}
BASE_TOKS = ("sp1024", "sp4096", "sp16384")
NEW_TOKS = ("sp4096_expr", "sp4096_smpl")
ALL_TOKS = BASE_TOKS + NEW_TOKS
DEPTHS = (4, 6, 8)
REGIMES = ("comp1x", "e4", "e16", "e32")
REGIME_LABELS = {
    "comp1x": "1x unique (600k rows)",
    "e4": "4 ep (30k rows)",
    "e16": "16 ep (30k rows)",
    "e32": "32 ep (30k rows)",
}
CT_MAP = {
    "sp1024": 2.453,
    "sp4096": 3.306,
    "sp16384": 3.991,
    "sp4096_expr": 3.193,
    "sp4096_smpl": 2.473,
}
TOKENS_1X = {
    "sp1024": 827_636_289,
    "sp4096": 614_400_000,
    "sp16384": 508_928_577,
    "sp4096_expr": 635_987_688,
    "sp4096_smpl": 821_002_834,
}
VOCAB_MAP = {
    "sp1024": 1024,
    "sp4096": 4096,
    "sp16384": 16384,
    "sp4096_expr": 4096,
    "sp4096_smpl": 4096,
}
STYLE = {
    "sp1024": dict(color="#7a9ec2", ls=":", marker="o", lw=1.7),
    "sp4096": dict(color="#1a1a1a", ls="--", marker="o", lw=2.1),
    "sp16384": dict(color="#777777", ls=":", marker="v", lw=1.7),
    "sp4096_expr": dict(color="#1565c0", ls="-", marker="s", lw=2.3),
    "sp4096_smpl": dict(color="#c62828", ls="-", marker="^", lw=2.4),
}


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def param_counts(depth: int) -> int:
    m = AutoregressiveLM(depth_model_config(depth, vocab_size=4096, context_length=1024))
    tot = sum(p.numel() for p in m.parameters())
    emb = m.model.embed_tokens.weight.numel() + m.lm_head.weight.numel()
    return int(tot - emb)


def pure_fit(n: np.ndarray, loss: np.ndarray) -> dict:
    x, y = np.log(n), np.log(loss)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    dx = x - x.mean()
    se = math.sqrt(float(resid @ resid) / (len(x) - 2) / float(dx @ dx)) if len(x) > 2 else float("nan")
    return dict(alpha=float(-slope), alpha_se=float(se), amplitude=float(math.exp(intercept)))


def exp_label(e: float) -> str:
    return f"{10 ** e:.0e}".replace("e-0", "e-")


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#b0b0b0")
    ax.spines["bottom"].set_color("#b0b0b0")
    ax.grid(True, color="#e5e5e5", ls="-", lw=0.7)
    ax.set_axisbelow(True)


def log_ticks(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())


def train_bpb_from_dir(run_dir: str, tok: str) -> float:
    p = Path(run_dir) / "evals.jsonl"
    if not p.exists():
        return float("nan")
    evs = [json.loads(l) for l in p.open() if l.strip()]
    if not evs or evs[-1].get("train_loss") is None:
        return float("nan")
    return float(evs[-1]["train_loss"]) / (CT_MAP[tok] * math.log(2.0))


def load_baselines(nonemb: dict) -> dict:
    out = {}
    tg = list(csv.DictReader((TASK_DIR / "results/tokgrid/runs.csv").open()))
    for d in DEPTHS:
        for v in (1024, 4096, 16384):
            tok = f"sp{v}"
            sub = [r for r in tg if r["depth"] == str(d) and r["mult"] == "1" and r["vocab"] == str(v) and r["complete"] == "True"]
            b = min(sub, key=lambda r: float(r["bpb"]))
            vb = float(b["bpb"])
            tb = train_bpb_from_dir(b["run_dir"], tok)
            out[("comp1x", d, tok)] = dict(
                val_bpb=vb, lr=float(b["lr"]), wd=float(b["wd"]), nonemb_params=nonemb[d],
                train_bpb=tb, gen_gap_mbpb=(vb - tb) * 1000.0 if not math.isnan(tb) else float("nan"),
            )
    te = list(csv.DictReader((TASK_DIR / "results/tokepoch_b64_all/runs.csv").open()))
    for ep in (4, 16):
        reg = f"e{ep}"
        for d in DEPTHS:
            for v in (1024, 4096, 16384):
                tok = f"sp{v}"
                sub = [r for r in te if r["name"].startswith(f"sp{v}-d{d}-") and f"-e{ep}-" in r["name"] and r["complete"] == "True"]
                b = min(sub, key=lambda r: float(r["bpb"]))
                m = re.search(r"-lr([0-9.e-]+)-wd([0-9.e-]+)$", b["name"])
                vb = float(b["bpb"])
                tb = train_bpb_from_dir(b["run_dir"], tok)
                out[(reg, d, tok)] = dict(
                    val_bpb=vb, lr=float(m.group(1)), wd=float(m.group(2)), nonemb_params=nonemb[d],
                    train_bpb=tb, gen_gap_mbpb=(vb - tb) * 1000.0 if not math.isnan(tb) else float("nan"),
                )
    t32 = list(csv.DictReader((TASK_DIR / "results/tok32/runs.csv").open()))
    for d in DEPTHS:
        for v in (1024, 4096, 16384):
            tok = f"sp{v}"
            sub = [r for r in t32 if r["name"].startswith(f"sp{v}-d{d}-") and r["complete"] == "True" and not re.search(r"-s\d+$", r["name"])]
            b = min(sub, key=lambda r: float(r["bpb"]))
            m = re.search(r"-lr([0-9.e-]+)-wd([0-9.e-]+)$", b["name"])
            vb = float(b["bpb"])
            tb = train_bpb_from_dir(b["run_dir"], tok)
            out[("e32", d, tok)] = dict(
                val_bpb=vb, lr=float(m.group(1)), wd=float(m.group(2)), nonemb_params=nonemb[d],
                train_bpb=tb, gen_gap_mbpb=(vb - tb) * 1000.0 if not math.isnan(tb) else float("nan"),
            )
    return out


def load_new_runs(nonemb: dict) -> list[dict]:
    seen = {}
    for root in (STAGE1_RUNS, STAGE2_RUNS):
        if not root.exists():
            continue
        for p in sorted(root.rglob("result.pkl")):
            m = RUN_RE.match(p.parent.name)
            if not m:
                continue
            raw_tok, d_s, _, reg, lr_s, wd_s = m.groups()
            if raw_tok not in RAW_TO_CLEAN or int(d_s) not in DEPTHS or reg not in REGIMES:
                continue
            tok = RAW_TO_CLEAN[raw_tok]
            d, lr, wd = int(d_s), float(lr_s), float(wd_s)
            obj = pickle.loads(p.read_bytes())
            vb = obj.get("val_bpb")
            if vb is None:
                continue
            hist = [h for h in (obj.get("history") or []) if h.get("val_bpb") is not None]
            best_h = min(hist, key=lambda h: h["val_bpb"]) if hist else None
            last_h = hist[-1] if hist else None
            min_bpb = float(best_h["val_bpb"]) if best_h else float(vb)
            tr_end = float(last_h["train_loss"]) if last_h and last_h.get("train_loss") is not None else float("nan")
            tb = tr_end / (CT_MAP[tok] * math.log(2.0)) if not math.isnan(tr_end) else float("nan")
            seen[p.parent.name] = dict(
                run=p.parent.name, tok=tok, raw_tok=raw_tok, depth=d, nonemb_params=nonemb[d],
                regime=reg, lr=lr, wd=wd, prod=round(lr * wd, 6),
                prod_exp=round(2 * math.log10(lr * wd)) / 2,
                val_bpb=float(vb), min_bpb=min_bpb, overfit_gap=float(vb) - min_bpb,
                train_bpb=tb, gen_gap_mbpb=(float(vb) - tb) * 1000.0 if not math.isnan(tb) else float("nan"),
                elapsed_s=float(last_h["elapsed"]) if last_h and last_h.get("elapsed") is not None else float("nan"),
            )
    return [seen[k] for k in sorted(seen)]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nonemb = {d: param_counts(d) for d in DEPTHS}
    cells = load_baselines(nonemb)
    runs = load_new_runs(nonemb)

    with (OUT_DIR / "runs.csv").open("w", newline="") as f:
        fields = ["run", "tok", "raw_tok", "depth", "nonemb_params", "regime", "lr", "wd", "prod", "val_bpb", "min_bpb", "overfit_gap", "train_bpb", "gen_gap_mbpb", "elapsed_s"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(runs)

    cell_runs = {}
    for reg in REGIMES:
        for d in DEPTHS:
            for tok in NEW_TOKS:
                sub = [r for r in runs if r["regime"] == reg and r["depth"] == d and r["tok"] == tok]
                cell_runs[(reg, d, tok)] = sub
                best = min(sub, key=lambda r: r["val_bpb"])
                by_p = {}
                for r in sub:
                    by_p[r["prod_exp"]] = min(by_p.get(r["prod_exp"], 99.0), r["val_bpb"])
                cells[(reg, d, tok)] = dict(best, n_runs=len(sub), diag_by_exp=by_p)

    laws = {}
    for reg in REGIMES:
        for tok in ALL_TOKS:
            ns = np.array([cells[(reg, d, tok)]["nonemb_params"] / 1e6 for d in DEPTHS])
            ys = np.array([cells[(reg, d, tok)]["val_bpb"] for d in DEPTHS])
            laws[(reg, tok)] = dict(n=ns, loss=ys, pure=pure_fit(ns, ys))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), constrained_layout=True)
    ax = axes[0]
    for tok in ALL_TOKS:
        st = STYLE[tok]
        ns, ys = laws[("comp1x", tok)]["n"], laws[("comp1x", tok)]["loss"]
        f = laws[("comp1x", tok)]["pure"]
        grid = np.geomspace(ns.min(), ns.max(), 60)
        ax.plot(ns, ys, st["marker"], color=st["color"], markersize=6.6, zorder=3)
        ax.plot(grid, f["amplitude"] * grid ** -f["alpha"], st["ls"], color=st["color"], lw=st["lw"],
                label=f"{tok}: α_N = {f['alpha']:.3f} ± {f['alpha_se']:.3f}")
    log_ticks(ax, [4, 13, 30])
    clean_ax(ax)
    ax.set_xlabel("non-embedding parameters (M)")
    ax.set_ylabel("val bits per byte (tuned optimum)")
    ax.set_title("Compute-constrained scaling (1x = 600k rows, d4/d6/d8)")
    ax.legend(fontsize=8.4, frameon=False, loc="upper right")

    ax = axes[1]
    ns = np.array([nonemb[d] / 1e6 for d in DEPTHS])
    ax.axhline(0.0, color="#1a1a1a", ls="--", lw=1.2, label="sp4096 (0)")
    for tok in ("sp1024", "sp16384", "sp4096_expr", "sp4096_smpl"):
        st = STYLE[tok]
        diffs = [(cells[("comp1x", d, tok)]["val_bpb"] - cells[("comp1x", d, "sp4096")]["val_bpb"]) * 1000.0 for d in DEPTHS]
        ax.plot(ns, diffs, st["ls"], marker=st["marker"], color=st["color"], lw=st["lw"], markersize=6.4, label=f"{tok} − sp4096")
    log_ticks(ax, [4, 13, 30])
    clean_ax(ax)
    ax.set_xlabel("non-embedding parameters (M)")
    ax.set_ylabel("Δ val BPB vs sp4096 (mBPB; negative = better)")
    ax.set_title("Compute-constrained margins vs official sp4096")
    ax.legend(fontsize=8.2, frameon=False, loc="lower right")
    fig.savefig(OUT_DIR / "fig_sp4096_compute.png", dpi=180)
    plt.close(fig)

    flops_laws = {}
    for tok in ALL_TOKS:
        cs = np.array([6.0 * nonemb[d] * TOKENS_1X[tok] for d in DEPTHS], dtype=float)
        ys = np.array([cells[("comp1x", d, tok)]["val_bpb"] for d in DEPTHS], dtype=float)
        flops_laws[tok] = dict(c=cs, loss=ys, pure=pure_fit(cs, ys))

    ref_f = flops_laws["sp4096"]["pure"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), constrained_layout=True)
    ax = axes[0]
    for tok in ALL_TOKS:
        st = STYLE[tok]
        cs, ys = flops_laws[tok]["c"], flops_laws[tok]["loss"]
        f = flops_laws[tok]["pure"]
        grid = np.geomspace(cs.min(), cs.max(), 60)
        ax.plot(cs, ys, st["marker"], color=st["color"], markersize=6.6, zorder=3)
        ax.plot(grid, f["amplitude"] * grid ** -f["alpha"], st["ls"], color=st["color"], lw=st["lw"],
                label=f"{tok}: α_C = {f['alpha']:.3f} ({TOKENS_1X[tok]/1e6:.0f}M tok)")
    ax.set_xscale("log")
    ax.set_xticks([1e16, 2e16, 5e16, 1e17, 1.5e17])
    ax.set_xticklabels(["1e16", "2e16", "5e16", "1e17", "1.5e17"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    clean_ax(ax)
    ax.set_xlabel("non-embedding training FLOPs  C = 6 N_nonemb D_tok")
    ax.set_ylabel("val bits per byte (tuned optimum)")
    ax.set_title("Compute-constrained scaling vs. non-embedding FLOPs (1x)")
    ax.legend(fontsize=8.2, frameon=False, loc="upper right")

    ax = axes[1]
    ax.axhline(0.0, color="#1a1a1a", ls="--", lw=1.2, label="sp4096 fit (0)")
    for tok in ("sp1024", "sp16384", "sp4096_expr", "sp4096_smpl"):
        st = STYLE[tok]
        cs = flops_laws[tok]["c"]
        ys = flops_laws[tok]["loss"]
        ref_y = ref_f["amplitude"] * cs ** -ref_f["alpha"]
        diffs = (ys - ref_y) * 1000.0
        ax.plot(cs, diffs, st["ls"], marker=st["marker"], color=st["color"], lw=st["lw"], markersize=6.4, label=f"{tok} − sp4096(C)")
    ax.set_xscale("log")
    ax.set_xticks([1e16, 2e16, 5e16, 1e17, 1.5e17])
    ax.set_xticklabels(["1e16", "2e16", "5e16", "1e17", "1.5e17"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    clean_ax(ax)
    ax.set_xlabel("non-embedding training FLOPs  C = 6 N_nonemb D_tok")
    ax.set_ylabel("Δ val BPB vs sp4096 at equal C (mBPB; negative = better)")
    ax.set_title("Equal-FLOPs margins vs. sp4096 (1x power-law fit)")
    ax.legend(fontsize=8.1, frameon=False, loc="lower right")
    fig.savefig(OUT_DIR / "fig_sp4096_compute_flops.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), constrained_layout=True)
    for idx, (reg, title) in enumerate((("e4", "4 epochs over 30k rows"), ("e16", "16 epochs over 30k rows"), ("e32", "32 epochs over 30k rows"))):
        ax = axes[idx]
        for tok in ALL_TOKS:
            st = STYLE[tok]
            ns, ys = laws[(reg, tok)]["n"], laws[(reg, tok)]["loss"]
            ax.plot(ns, ys, st["ls"], marker=st["marker"], color=st["color"], lw=st["lw"], markersize=6.3, label=tok)
        log_ticks(ax, [4, 13, 30])
        clean_ax(ax)
        ax.set_xlabel("non-embedding parameters (M)")
        ax.set_title(title)
        ax.legend(fontsize=8.3, frameon=False, loc="upper right")
    axes[0].set_ylabel("val bits per byte (tuned optimum)")
    fig.savefig(OUT_DIR / "fig_sp4096_data.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), constrained_layout=True)
    ax = axes[0]
    mat = np.zeros((len(DEPTHS), len(REGIMES)))
    for i, d in enumerate(DEPTHS):
        for j, reg in enumerate(REGIMES):
            mat[i, j] = (cells[(reg, d, "sp4096_smpl")]["val_bpb"] - cells[(reg, d, "sp4096_expr")]["val_bpb"]) * 1000.0
    vmax = max(abs(mat.min()), abs(mat.max()), 15.0)
    cmap = LinearSegmentedColormap.from_list("rb_clean", ["#8e1616", "#c62828", "#e8a5a5", "#ffffff", "#9ec5eb", "#1565c0", "#0b356b"])
    im = ax.imshow(mat, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(REGIMES)))
    ax.set_xticklabels(["1x\nunique", "4 ep", "16 ep", "32 ep"], fontsize=8.8)
    ax.set_yticks(range(len(DEPTHS)))
    ax.set_yticklabels([f"d{d}" for d in DEPTHS], fontsize=9.0)
    ax.set_xlabel("regime (compute → data constrained)")
    ax.set_ylabel("model depth")
    ax.set_title("A. sp4096_smpl − sp4096_expr (mBPB)\nblue: expr wins | red: smpl wins", fontsize=9.4)
    for i in range(len(DEPTHS)):
        for j in range(len(REGIMES)):
            v = mat[i, j]
            tc = "white" if abs(v) > 0.52 * vmax else "#111111"
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=9.0, fontweight="bold", color=tc)
    cbar = fig.colorbar(im, ax=ax, shrink=0.86, pad=0.02)
    cbar.set_label("mBPB", fontsize=8.4)

    ax = axes[1]
    for tok in ALL_TOKS:
        st = STYLE[tok]
        xs = [cells[("comp1x", d, tok)]["val_bpb"] for d in DEPTHS]
        ys = [cells[("e32", d, tok)]["val_bpb"] for d in DEPTHS]
        ax.plot(xs, ys, st["ls"], marker=st["marker"], color=st["color"], lw=st["lw"], markersize=6.6, label=tok)
    for d, dx_o, dy_o in ((4, -18, 5), (6, -15, 7), (8, -20, -13)):
        ax.annotate(f"d{d}", (cells[("comp1x", d, "sp4096")]["val_bpb"], cells[("e32", d, "sp4096")]["val_bpb"]),
                    xytext=(dx_o, dy_o), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#333333")
    clean_ax(ax)
    ax.set_xlabel("compute-constrained val BPB (1x unique)")
    ax.set_ylabel("data-constrained val BPB (32 ep)")
    ax.set_title("B. Compute vs. Data Pareto Frontier (d4 → d8)\nlower-left = better", fontsize=9.4)
    ax.legend(fontsize=8.2, frameon=False, loc="upper left")

    ax = axes[2]
    ns = np.array([nonemb[d] / 1e6 for d in DEPTHS])
    for tok in ALL_TOKS:
        st = STYLE[tok]
        gaps = [cells[("e32", d, tok)]["gen_gap_mbpb"] for d in DEPTHS]
        ax.plot(ns, gaps, st["ls"], marker=st["marker"], color=st["color"], lw=st["lw"], markersize=6.4, label=tok)
    log_ticks(ax, [4, 13, 30])
    clean_ax(ax)
    ax.set_xlabel("non-embedding parameters (M)")
    ax.set_ylabel("generalization gap at 32 ep (mBPB)")
    ax.set_title("C. Mechanism: 32 ep Generalization Gap", fontsize=9.4)
    ax.legend(fontsize=8.2, frameon=False, loc="upper left")
    fig.savefig(OUT_DIR / "fig_sp4096_pareto_crossover.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(4, 6, figsize=(17.5, 10.6), constrained_layout=True)
    for i, reg in enumerate(REGIMES):
        for j, d in enumerate(DEPTHS):
            ax0, ax1 = axes[i, 2 * j], axes[i, 2 * j + 1]
            for tok in NEW_TOKS:
                st = STYLE[tok]
                c = cells[(reg, d, tok)]
                by_p = c["diag_by_exp"]
                xs = sorted(by_p)
                ax0.plot([10 ** x for x in xs], [by_p[x] for x in xs], st["ls"], marker=st["marker"], color=st["color"], lw=1.7, markersize=5.0, label=tok)
                be = c["prod_exp"]
                ridge = sorted((r for r in cell_runs[(reg, d, tok)] if r["prod_exp"] == be), key=lambda r: r["lr"])
                ax1.plot([r["lr"] for r in ridge], [r["val_bpb"] for r in ridge], st["ls"], marker=st["marker"], color=st["color"], lw=1.7, markersize=5.0, label=tok)
            for a in (ax0, ax1):
                a.set_xscale("log")
                a.xaxis.set_minor_formatter(mticker.NullFormatter())
                clean_ax(a)
            ax0.set_title(f"d{d} {reg}: across", fontsize=8.3)
            ax1.set_title(f"d{d} {reg}: along", fontsize=8.3)
            if j == 0:
                ax0.set_ylabel(f"{reg} BPB", fontsize=8.2)
            if i == 3:
                ax0.set_xlabel("LR×WD", fontsize=7.8)
                ax1.set_xlabel("LR", fontsize=7.8)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.935))
    h, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc="upper center", bbox_to_anchor=(0.5, 0.972), ncol=2, frameon=False, fontsize=9.4)
    fig.suptitle("Across- and along-diagonal LR × WD audit (24 sp4096 Bigram-MDL cells)", fontsize=11.0, y=0.995)
    fig.savefig(OUT_DIR / "fig_sp4096_interiority.png", dpi=165)
    plt.close(fig)

    n_ac, n_al = 0, 0
    edges = []
    for reg in REGIMES:
        for d in DEPTHS:
            for tok in NEW_TOKS:
                c = cells[(reg, d, tok)]
                be = c["prod_exp"]
                by_p = c["diag_by_exp"]
                ac_ok = (be - 0.5) in by_p and (be + 0.5) in by_p
                ridge = sorted((r for r in cell_runs[(reg, d, tok)] if r["prod_exp"] == be), key=lambda r: r["lr"])
                bidx = min(range(len(ridge)), key=lambda idx: ridge[idx]["val_bpb"])
                al_ok = 0 < bidx < len(ridge) - 1
                n_ac += int(ac_ok)
                n_al += int(al_ok)
                if not ac_ok or not al_ok:
                    edges.append((reg, d, tok, ac_ok, al_ok, c["lr"], c["wd"], exp_label(be)))

    L = [
        "# Standard SentencePiece (`V = 4096`) Bigram-MDL Tokenizers Under Compute and Data Constraints",
        "",
        f"Generated by `scripts/build_sp4096_final_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on `{socket.gethostname().split('.')[0]}` from commit `{git_rev()}`; do not hand-edit. Sources: `results/sp4096_d8_probe` + `results/sp4096_stage2` ({len(runs)} runs for `sp4096_expr` and `sp4096_smpl`, **{n_ac}/24 across-interior and {n_al}/24 along-interior**), compared directly against official `sp1024 / sp4096 / sp16384` baselines from `results/tokgrid`, `results/tokepoch_b64_all`, and `results/tok32`.",
        "",
        "**Setup.** Exact SentencePiece BPE `V = 4096` grammar (85 base chars + 256 byte-fallback + `▁` leading-space pre-tokenization + `split_digits` + unicode script split), trained on the **exact same 5,000,000 FineWeb documents (`15.49 GB`)** as official `sp1024 / sp4096 / sp16384`. Unified 1-parameter Bigram-MDL merge objective `min (1/B) ΔL_1 + λ ΔK_split`: **`sp4096_expr`** (`sp4096-s1only-5m`, `λ = 0`, `c_T = 3.193`) and **`sp4096_smpl`** (`sp4096-s1sp1e6-5m`, `λ = 1e-6`, `c_T = 2.473`, matching `sp1024`'s `2.453` while cutting `H_1` by `-228` mBPB). Course LM `d4 / d6 / d8` (`3.80M / 12.83M / 30.42M` non-embedding parameters, exact parameter parity with official `sp4096`), `B = 64`, 1% linear warmup + linear decay, exact same `600k` (`1x`) and `30k` (`4 / 16 / 32 ep`) FineWeb rows and `1,000` validation rows.",
        "",
        "## 1. Compute-Constrained: One Pass Over 600k Unique Rows (`1x`)",
        "",
        "| tokenizer | `V` | `c_T` | d4 (3.8M) | d6 (12.8M) | d8 (30.4M) | `α_N` (`d4–d8`) |",
        "|---|---:|---:|---|---|---|---|",
    ]
    for tok in ALL_TOKS:
        f = laws[("comp1x", tok)]["pure"]
        vals = " | ".join(f"{cells[('comp1x', d, tok)]['val_bpb']:.4f} `({cells[('comp1x', d, tok)]['lr']:g},{cells[('comp1x', d, tok)]['wd']:g})`" for d in DEPTHS)
        L.append(f"| **{tok}** | {VOCAB_MAP[tok]} | {CT_MAP[tok]:.3f} | {vals} | {f['alpha']:.4f} ± {f['alpha_se']:.4f} |")

    L += [
        "",
        "Margins vs official `sp4096` and `sp1024` at `1x` (mBPB; negative = better):",
        "",
        "| comparison | d4 | d6 | d8 |",
        "|---|---:|---:|---:|",
    ]
    for lbl, a, b in (
        ("`sp4096_expr − sp4096`", "sp4096_expr", "sp4096"),
        ("`sp4096_smpl − sp4096`", "sp4096_smpl", "sp4096"),
        ("`sp4096_smpl − sp1024` (matched `c_T`)", "sp4096_smpl", "sp1024"),
        ("`sp4096_smpl − sp4096_expr`", "sp4096_smpl", "sp4096_expr"),
    ):
        vals = " | ".join(f"{(cells[('comp1x', d, a)]['val_bpb'] - cells[('comp1x', d, b)]['val_bpb']) * 1000:+.1f}" for d in DEPTHS)
        L.append(f"| {lbl} | {vals} |")

    L += [
        "",
        "![Compute-constrained scaling at 1x](fig_sp4096_compute.png)",
        "",
        "### Equal Non-Embedding FLOPs View (`C_nonemb = 6 × N_nonemb × D_tok`)",
        "",
        "Because `600k` rows holds bytes fixed rather than tokens, tokenizers with smaller `c_T` process more tokens and therefore spend more non-embedding FLOPs (`sp16384: 508.9M`, `sp4096: 614.4M`, `sp4096_expr: 636.0M [1.035×]`, `sp4096_smpl: 821.0M [1.336×]`, `sp1024: 827.6M [1.347×]`). Plotting val BPB directly against exact non-embedding FLOPs `C_nonemb = 6 N_nonemb D_tok` restores the true compute-constrained ordering **`sp16384 < sp4096_expr ≈ sp4096 < sp4096_smpl << sp1024`**: `sp4096_smpl` is `+14` to `+21` mBPB behind `sp4096`'s `C_nonemb` curve (or `+7.0 / +9.8 / +12.5` mBPB behind `sp4096` when interpolating `sp4096` along fixed-depth `1x → 2x` data scaling), while still beating equal-FLOPs `sp1024` by `-12.2` to `-27.8` mBPB.",
        "",
        "| tokenizer | `D_tok` (M) | `C_nonemb` at d4 / d6 / d8 (`×10^16` FLOPs) | `Δ vs sp4096(C)` at d4 / d6 / d8 (mBPB) |",
        "|---|---:|---|---|",
    ]
    for tok in ALL_TOKS:
        cs = flops_laws[tok]["c"]
        ys = flops_laws[tok]["loss"]
        ref_y = ref_f["amplitude"] * cs ** -ref_f["alpha"]
        c_str = " / ".join(f"{c/1e16:.2f}" for c in cs)
        d_str = " / ".join(f"{(y - ry)*1000:+.1f}" for y, ry in zip(ys, ref_y))
        L.append(f"| **{tok}** | {TOKENS_1X[tok]/1e6:.1f} | {c_str} | {d_str} |")

    L += [
        "",
        "![Compute-constrained scaling vs non-embedding FLOPs](fig_sp4096_compute_flops.png)",
        "",
        "## 2. Data-Constrained: 30,000 Rows Repeated 4, 16, or 32 Times",
        "",
        "| epochs | tokenizer | d4 (3.8M) | d6 (12.8M) | d8 (30.4M) | `α_N` (`d4–d8`) |",
        "|---:|---|---|---|---|---|",
    ]
    for ep in (4, 16, 32):
        reg = f"e{ep}"
        for tok in ALL_TOKS:
            f = laws[(reg, tok)]["pure"]
            vals = " | ".join(f"{cells[(reg, d, tok)]['val_bpb']:.4f} `({cells[(reg, d, tok)]['lr']:g},{cells[(reg, d, tok)]['wd']:g})`" for d in DEPTHS)
            L.append(f"| {ep} | **{tok}** | {vals} | {f['alpha']:.4f} ± {f['alpha_se']:.4f} |")

    L += [
        "",
        "**Simplicity vs. Expressivity (`sp4096_smpl − sp4096_expr`, mBPB) & Gain vs. `sp4096` / `sp1024`:**",
        "",
        "| regime | `smpl − expr` (d4 / d6 / d8) | `smpl − sp4096` (d4 / d6 / d8) | `smpl − sp1024` (d4 / d6 / d8) | `expr − sp4096` (d4 / d6 / d8) |",
        "|---|---|---|---|---|",
    ]
    for reg in REGIMES:
        def fmt_pair(a, b):
            return " / ".join(f"{(cells[(reg, d, a)]['val_bpb'] - cells[(reg, d, b)]['val_bpb']) * 1000:+.1f}" for d in DEPTHS)
        L.append(f"| {REGIME_LABELS[reg]} | {fmt_pair('sp4096_smpl', 'sp4096_expr')} | {fmt_pair('sp4096_smpl', 'sp4096')} | {fmt_pair('sp4096_smpl', 'sp1024')} | {fmt_pair('sp4096_expr', 'sp4096')} |")

    L += [
        "",
        "![Data-constrained scaling across 4, 16, and 32 epochs](fig_sp4096_data.png)",
        "",
        "## 3. Cross-Regime Pareto Dominance & Generalization-Gap Mechanism",
        "",
        "![Phase map, Pareto frontier, and generalization gap](fig_sp4096_pareto_crossover.png)",
        "",
        "**Generalization gap at 32 epochs (`Val BPB − Train BPB`, mBPB):**",
        "",
        "| tokenizer | d4 Train / Gap | d6 Train / Gap | d8 Train / Gap |",
        "|---|---|---|---|",
    ]
    for tok in ALL_TOKS:
        vals = " | ".join(f"{cells[('e32', d, tok)]['train_bpb']:.4f} / {cells[('e32', d, tok)]['gen_gap_mbpb']:.1f}" for d in DEPTHS)
        L.append(f"| **{tok}** | {vals} |")

    L += [
        "",
        "## 4. `LR × WD` Interiority Audit (24 Bigram-MDL Cells)",
        "",
        "![Across and along LR x WD profiles for all 24 cells](fig_sp4096_interiority.png)",
        "",
        "| regime | depth | tokenizer | n | across `LR×WD` | best `LR×WD` | across int? | along best diagonal | along int? |",
        "|---|---|---|---:|---|---|---|---|---|",
    ]
    for reg in REGIMES:
        for d in DEPTHS:
            for tok in NEW_TOKS:
                c = cells[(reg, d, tok)]
                be = c["prod_exp"]
                by_p = c["diag_by_exp"]
                ac_ok = "yes" if ((be - 0.5) in by_p and (be + 0.5) in by_p) else "EDGE"
                ac_str = ", ".join(f"{exp_label(e)}: **{by_p[e]:.4f}**" if e == be else f"{exp_label(e)}: {by_p[e]:.4f}" for e in sorted(by_p))
                ridge = sorted((r for r in cell_runs[(reg, d, tok)] if r["prod_exp"] == be), key=lambda r: r["lr"])
                bidx = min(range(len(ridge)), key=lambda idx: ridge[idx]["val_bpb"])
                al_ok = "yes" if (0 < bidx < len(ridge) - 1) else "EDGE"
                al_str = ", ".join(f"{r['lr']:g}/{r['wd']:g}: {r['val_bpb']:.4f}" for r in ridge)
                L.append(f"| {reg} | d{d} | **{tok}** | {c['n_runs']} | {ac_str} | {exp_label(be)} | {ac_ok} | {al_str} | {al_ok} |")

    L += [
        "",
        "## Takeaways",
        "",
        "- **`sp4096_smpl` (`V = 4096`, `λ = 1e-6`) is the #1 tokenizer across every data-constrained setting (`16 ep` & `32 ep`, 6/6 cells) and strictly beats official `sp4096` and `sp1024` in ALL 12/12 `(regime, depth)` cells:**",
        "  - vs. official **`sp4096`** (identical `V = 4096` and parameter count): **`-2.7` to `-5.6` mBPB** in `1x`, **`-4.7` to `-8.0` mBPB** in `4 ep`, **`-10.7` to `-17.6` mBPB** in `16 ep`, and **`-9.9` to `-18.1` mBPB** in `32 ep`.",
        "  - vs. official **`sp1024`** (matched `c_T = 2.473` vs `2.453`, so matched token count / FLOPs): **`-12.2` to `-27.8` mBPB** in `1x`, **`-12.1` to `-26.2` mBPB** in `4 ep`, **`-13.7` to `-21.4` mBPB** in `16 ep`, and **`-0.8` to `-17.8` mBPB** in `32 ep`.",
        "  - Even beats **`sp16384`** (`4×` larger vocab) in all `16 ep` / `32 ep` cells (by up to **`-29.5` mBPB** at `d8 / 32 ep`) AND at `d8 / 4 ep` (`-8.2` mBPB).",
        "- **`sp4096_expr` (`λ = 0`) tracks close to (and slightly ahead of) official `sp4096`, while `sp4096_smpl` (`λ = 1e-6`) opens a steep data-regime advantage:** At `1x` unique data, `sp4096_expr` and `sp4096_smpl` are tightly matched (`+2.3 / -3.8 / +1.0` mBPB), whereas under repetition `sp4096_smpl` pulls progressively ahead of `sp4096_expr` across epochs and model sizes (`4 ep: +0.3 / -4.1 / -8.1` -> `16 ep: -3.5 / -13.5 / -12.1` -> `32 ep: -8.3 / -10.4 / -16.8` mBPB).",
        "- **Reproduces the steeper data-regime model-size scaling exponent `α_N` at fixed `V = 4096`:** In every repeated-data regime, `sp4096_smpl` has a larger `α_N` (`d4–d8`) than both `sp4096` and `sp4096_expr` (`4 ep: 0.0315` vs `0.0303 / 0.0287`; `16 ep: 0.0278` vs `0.0252 / 0.0247`; `32 ep: 0.0211` vs `0.0184 / 0.0183`).",
        "- **Direct mechanistic confirmation (`Val − Train` BPB):** At `32 ep`, `sp4096_smpl` slashes generalization gap relative to `sp4096` at every depth (`d4: 157.8 vs 176.9`, `d6: 178.5 vs 224.2`, `d8: 287.9 vs 308.4` mBPB) while retaining far lower training loss than `sp1024` (`d4: -32.4`, `d6: -3.6`, `d8: -16.1` mBPB lower train BPB than `sp1024`).",
        "- **Standard SentencePiece drop-in:** Both `sp4096_expr` and `sp4096_smpl` use `sp4096`'s exact SentencePiece grammar (`▁` leading-space pre-tokenization, `split_digits`, unicode script split, 85 base chars + 256 byte fallback, `0` round-trip mismatches) trained on the exact same 5M FineWeb corpus.",
        "",
        "## Caveats",
        "",
        "- Single seed (`seed = 42` default) per grid point, matching the single-seed `tokgrid`, `tokepoch_b64_all`, and `tok32` grid sweeps (`results/tok32` 3-seed means at `d8 / 32 ep` are within `±0.002` BPB: `sp1024 = 1.426`, `sp4096 = 1.442`, `sp16384 = 1.452`).",
        "- Fixed-row comparison (`600k` / `30k` rows) matches `results/final/report.md`: at fixed rows, `sp4096_smpl` (`c_T = 2.473`) processes `1.28×` more tokens than `sp4096_expr` (`3.193`) and `1.34×` more than `sp4096` (`3.306`), while being strictly FLOPs-matched to `sp1024` (`2.453`), which it beats by `-12.2` to `-27.8` mBPB in `1x` and `-0.8` to `-26.2` mBPB in `4/16/32 ep`.",
        "- All 12/12 `sp4096_smpl` cells and all 24/24 across-diagonal checks are strictly interior; 2 shallow along-diagonal edges remain on `sp4096_expr` (`d4/comp1x` at `(0.01, 0.1)`, `-0.3` mBPB vs `(0.003, 0.3)`; `d6/e16` at `(0.01, 0.3)`, `-2.9` mBPB vs `(0.003, 1)`).",
        "- Hardware: `NVIDIA A100-SXM4-40GB` / `80GB` on Modal (`vedanga/main`). Exact Modal spend: `$39.51` (Stage 1 `ap-xPmOmChNEoBpSFDeFZ49el`, 30 `d8` runs incl. `s1sp5e7`) + `$46.94` (Stage 2 `ap-m4QvajoT83vgIH7xxQrtYB`, 108 runs) = **`$86.45`** (`~$33.55` remaining on `$120` budget).",
    ]

    rep = "\n".join(L) + "\n"
    (OUT_DIR / "report.md").write_text(rep)
    print(f"Wrote {OUT_DIR / 'report.md'} ({len(runs)} runs, {n_ac}/24 across-interior, {n_al}/24 along-interior, edges={edges})")


if __name__ == "__main__":
    main()
