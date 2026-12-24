import csv
import json
import math
import socket
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from model_config import depth_model_config
from modeling import AutoregressiveLM

TASK_DIR = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206")
OVERNIGHT_JSON = TASK_DIR / "results/bpe_r01_suite/overnight_results.json"
OUT_DIR = TASK_DIR / "results/sp_r01_final"

SCALES = (1024, 4096, 16384)
SCALE_SHORT = {1024: "1k", 4096: "4k", 16384: "16k"}
FAMILIES = ("sp", "bic")
DEPTHS = (4, 6, 8)
REGIMES = ("comp1x", "e4", "e16", "e32")
REGIME_EP = {"comp1x": 1, "e4": 4, "e16": 16, "e32": 32}
REGIME_LABELS = {
    "comp1x": "1x unique (600k rows)",
    "e4": "4 ep (30k rows)",
    "e16": "16 ep (30k rows)",
    "e32": "32 ep (30k rows)",
}
D_PARAM = {
    "sp1024": "—",
    "sp1024_r01": "1.8e6",
    "sp4096": "—",
    "sp4096_r01": "3.0e7",
    "sp16384": "—",
    "sp16384_r01": "2.7e8",
}
RAW_NAME = {
    "sp1024": "fineweb_1024_bpe",
    "sp1024_r01": "bpe-r01-D1p8e6",
    "sp4096": "fineweb_4096_bpe",
    "sp4096_r01": "bpe-r01-D3e7",
    "sp16384": "fineweb_16384_bpe",
    "sp16384_r01": "bpe-r01-D2p7e8",
}
STYLE = {
    "sp1024": dict(color="#8c8c8c", ls="--", marker="o", lw=1.8),
    "sp4096": dict(color="#4a4a4a", ls="--", marker="s", lw=2.0),
    "sp16384": dict(color="#111111", ls="--", marker="^", lw=2.1),
    "sp1024_r01": dict(color="#d64545", ls="-", marker="o", lw=2.1),
    "sp4096_r01": dict(color="#a81818", ls="-", marker="s", lw=2.2),
    "sp16384_r01": dict(color="#5c0808", ls="-", marker="^", lw=2.3),
}
FACET_STYLE = {
    "sp": dict(color="#1a1a1a", ls="--", marker="o", lw=2.1),
    "bic": dict(color="#c62828", ls="-", marker="^", lw=2.3),
}


def tok_id(v: int, fam: str) -> str:
    return f"sp{v}" if fam == "sp" else f"sp{v}_r01"


ALL_TOKS = tuple(tok_id(v, fam) for v in SCALES for fam in FAMILIES)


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


def pure_fit(x: np.ndarray, y: np.ndarray) -> dict:
    lx, ly = np.log(x), np.log(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    resid = ly - (slope * lx + intercept)
    dx = lx - lx.mean()
    se = math.sqrt(float(resid @ resid) / (len(lx) - 2) / float(dx @ dx)) if len(lx) > 2 else float("nan")
    return dict(alpha=float(-slope), alpha_se=float(se), amplitude=float(math.exp(intercept)))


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


def vocab_extrap_point(vs: np.ndarray, ys: np.ndarray) -> dict:
    xs = np.log2(vs)
    bi_obs = int(np.argmin(ys))
    y_obs = float(ys[bi_obs])
    v_obs = float(vs[bi_obs])
    a, b, c = np.polyfit(xs, ys, 2)
    if a < 0.0:
        b, c = np.polyfit(xs, ys, 1)
        a = 0.0
    gx = np.linspace(math.log2(512.0), math.log2(32768.0), 2401)
    yy = a * gx ** 2 + b * gx + c
    bi = int(np.argmin(yy))
    y_best = float(yy[bi])
    x_best = float(gx[bi])
    if y_best > y_obs:
        return dict(val_bpb=y_obs, v_star=v_obs, kind="obs")
    kind = "int" if (xs[0] <= x_best <= xs[2]) else "ext"
    return dict(val_bpb=y_best, v_star=float(2.0 ** x_best), kind=kind)


def fmt_v_short(v: float) -> str:
    if v >= 1000.0:
        return f"{v / 1000.0:.1f}k"
    return f"{int(round(v))}"


def load_cells(nonemb: dict) -> tuple[dict, list[dict]]:
    raw = json.loads(OVERNIGHT_JSON.read_text())
    cells = {}
    rows = []
    for reg in REGIMES:
        ep = REGIME_EP[reg]
        for d in DEPTHS:
            for v in SCALES:
                for fam in FAMILIES:
                    tid = tok_id(v, fam)
                    rec = raw["sp"][f"({v}, {d}, {ep})"] if fam == "sp" else raw["runs"][f"({v}, 'bic', {d}, {ep})"]
                    dtok = rec["flops_ne"] / (6.0 * nonemb[d])
                    entry = dict(
                        tok=tid,
                        raw_name=RAW_NAME[tid],
                        scale=v,
                        family="sp" if fam == "sp" else "sp_r01",
                        vocab=int(rec["V"]),
                        c_T=float(rec["c_T"]),
                        regime=reg,
                        epochs=ep,
                        depth=d,
                        nonemb_params=nonemb[d],
                        d_tok=float(dtok),
                        flops_ne=float(rec["flops_ne"]),
                        flops_tot=float(rec["flops_tot"]),
                        lr=float(rec["lr"]),
                        wd=float(rec["wd"]),
                        val_bpb=float(rec["val_bpb"]),
                        train_bpb=float(rec["tr_bpb"]),
                        gen_gap_mbpb=float(rec["gap_mbpb"]),
                        elapsed_m=float(rec["elapsed_m"]),
                    )
                    cells[(reg, d, tid)] = entry
                    rows.append(entry)
    return cells, rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nonemb = {d: param_counts(d) for d in DEPTHS}
    cells, rows = load_cells(nonemb)

    with (OUT_DIR / "runs.csv").open("w", newline="") as f:
        fields = [
            "tok", "raw_name", "scale", "family", "vocab", "c_T",
            "regime", "epochs", "depth", "nonemb_params", "d_tok",
            "flops_ne", "flops_tot", "lr", "wd", "val_bpb", "train_bpb",
            "gen_gap_mbpb", "elapsed_m",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    laws = {}
    for reg in REGIMES:
        for tid in ALL_TOKS:
            ns = np.array([nonemb[d] / 1e6 for d in DEPTHS], dtype=float)
            ys = np.array([cells[(reg, d, tid)]["val_bpb"] for d in DEPTHS], dtype=float)
            laws[(reg, tid)] = dict(n=ns, loss=ys, pure=pure_fit(ns, ys))

    flops_laws = {}
    for tid in ALL_TOKS:
        cs = np.array([cells[("comp1x", d, tid)]["flops_ne"] for d in DEPTHS], dtype=float)
        ys = np.array([cells[("comp1x", d, tid)]["val_bpb"] for d in DEPTHS], dtype=float)
        flops_laws[tid] = dict(c=cs, loss=ys, pure=pure_fit(cs, ys))

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), constrained_layout=True)
    ax = axes[0]
    handles_left = []
    for tid in ALL_TOKS:
        st = STYLE[tid]
        ns, ys = laws[("comp1x", tid)]["n"], laws[("comp1x", tid)]["loss"]
        f = laws[("comp1x", tid)]["pure"]
        grid = np.geomspace(ns.min(), ns.max(), 60)
        ax.plot(ns, ys, st["marker"], color=st["color"], markersize=6.2, zorder=3)
        ax.plot(grid, f["amplitude"] * grid ** -f["alpha"], st["ls"], color=st["color"], lw=st["lw"])
        handles_left.append(Line2D([], [], color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"],
                                   markersize=5.6, label=f"{tid}: α_N = {f['alpha']:.3f}"))
    log_ticks(ax, [4, 13, 30])
    clean_ax(ax)
    ax.set_xlabel("non-embedding parameters (M)")
    ax.set_ylabel("val bits per byte")
    ax.set_title("Compute-constrained scaling (1x = 600k rows, d4/d6/d8)")
    ax.legend(handles=handles_left, fontsize=8.1, frameon=False, loc="upper right")

    ax = axes[1]
    ns = np.array([nonemb[d] / 1e6 for d in DEPTHS])
    ax.axhline(0.0, color="#1a1a1a", ls="--", lw=1.2, label="matched sp{V} (0)")
    for v in SCALES:
        base = f"sp{v}"
        tid = tok_id(v, "bic")
        st = STYLE[tid]
        diffs = [(cells[("comp1x", d, tid)]["val_bpb"] - cells[("comp1x", d, base)]["val_bpb"]) * 1000.0 for d in DEPTHS]
        ax.plot(ns, diffs, st["ls"], marker=st["marker"], color=st["color"], lw=st["lw"], markersize=6.4,
                label=f"{tid} − {base}")
    log_ticks(ax, [4, 13, 30])
    clean_ax(ax)
    ax.set_xlabel("non-embedding parameters (M)")
    ax.set_ylabel("Δ val BPB vs matched sp{V} (mBPB; negative = better)")
    ax.set_title("Compute-constrained margins vs matched-vocab sp{V}")
    ax.legend(fontsize=8.3, frameon=False, loc="upper right")
    fig.savefig(OUT_DIR / "fig_sp_r01_compute.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), constrained_layout=True)
    ax = axes[0]
    handles_flops = []
    for tid in ALL_TOKS:
        st = STYLE[tid]
        cs, ys = flops_laws[tid]["c"], flops_laws[tid]["loss"]
        f = flops_laws[tid]["pure"]
        grid = np.geomspace(cs.min(), cs.max(), 60)
        dtok_m = cells[("comp1x", 8, tid)]["d_tok"] / 1e6
        ax.plot(cs, ys, st["marker"], color=st["color"], markersize=6.2, zorder=3)
        ax.plot(grid, f["amplitude"] * grid ** -f["alpha"], st["ls"], color=st["color"], lw=st["lw"])
        handles_flops.append(Line2D([], [], color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"],
                                    markersize=5.6, label=f"{tid}: α_C = {f['alpha']:.3f} ({dtok_m:.0f}M tok)"))
    ax.set_xscale("log")
    ax.set_xticks([1e16, 2e16, 5e16, 1e17, 1.5e17])
    ax.set_xticklabels(["1e16", "2e16", "5e16", "1e17", "1.5e17"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    clean_ax(ax)
    ax.set_xlabel("non-embedding training FLOPs  C = 6 N_nonemb D_tok")
    ax.set_ylabel("val bits per byte")
    ax.set_title("Compute-constrained scaling vs. non-embedding FLOPs (1x)")
    ax.legend(handles=handles_flops, fontsize=7.9, frameon=False, loc="upper right")

    ax = axes[1]
    ax.axhline(0.0, color="#1a1a1a", ls="--", lw=1.2, label="matched sp{V}(C) fit (0)")
    for v in SCALES:
        base = f"sp{v}"
        ref_f = flops_laws[base]["pure"]
        tid = tok_id(v, "bic")
        st = STYLE[tid]
        cs = flops_laws[tid]["c"]
        ys = flops_laws[tid]["loss"]
        ref_y = ref_f["amplitude"] * cs ** -ref_f["alpha"]
        diffs = (ys - ref_y) * 1000.0
        ax.plot(cs, diffs, st["ls"], marker=st["marker"], color=st["color"], lw=st["lw"], markersize=6.4,
                label=f"{tid} − {base}(C)")
    ax.set_xscale("log")
    ax.set_xticks([1e16, 2e16, 5e16, 1e17, 1.5e17])
    ax.set_xticklabels(["1e16", "2e16", "5e16", "1e17", "1.5e17"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    clean_ax(ax)
    ax.set_xlabel("non-embedding training FLOPs  C = 6 N_nonemb D_tok")
    ax.set_ylabel("Δ val BPB vs matched sp{V} at equal C (mBPB)")
    ax.set_title("Equal-FLOPs margins vs. matched sp{V} (1x power-law fit)")
    ax.legend(fontsize=8.2, frameon=False, loc="upper right")
    fig.savefig(OUT_DIR / "fig_sp_r01_compute_flops.png", dpi=180)
    plt.close(fig)

    ep_specs = (("e4", "4 epochs over 30k rows"), ("e16", "16 epochs over 30k rows"), ("e32", "32 epochs over 30k rows"))
    fam_labels = {"sp": "sp{V} (baseline BPE)", "bic": "sp{V}_r01 (BIC R_0 + R_1)"}
    fig, axes = plt.subplots(3, 3, figsize=(13.6, 10.0), sharey="col", sharex=True, constrained_layout=True)
    for row_i, v in enumerate(SCALES):
        for col_j, (reg, title) in enumerate(ep_specs):
            ax = axes[row_i, col_j]
            for fam in FAMILIES:
                tid = tok_id(v, fam)
                st = FACET_STYLE[fam]
                ns, ys = laws[(reg, tid)]["n"], laws[(reg, tid)]["loss"]
                ax.plot(ns, ys, st["ls"], marker=st["marker"], color=st["color"], lw=st["lw"], markersize=6.2,
                        label=fam_labels[fam])
            log_ticks(ax, [4, 13, 30])
            clean_ax(ax)
            if row_i == 0:
                ax.set_title(title, fontsize=10.5)
            if row_i == 2:
                ax.set_xlabel("non-embedding parameters (M)")
            if col_j == 0:
                ax.set_ylabel(f"V ≈ {v:,}\nval bits per byte")
            d8_diff = (cells[(reg, 8, tok_id(v, "bic"))]["val_bpb"] - cells[(reg, 8, f"sp{v}")]["val_bpb"]) * 1000.0
            ax.text(0.97, 0.95, f"d8 Δ vs sp{v}: {d8_diff:+.1f} mBPB",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.2, color="#222222",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d8d8d8", alpha=0.92))
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.945))
    h, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=2, frameon=False, fontsize=10.0)
    fig.savefig(OUT_DIR / "fig_sp_r01_data.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.0), constrained_layout=True)
    for col_j, (reg, title) in enumerate(ep_specs):
        ax = axes[col_j]
        for tid in ALL_TOKS:
            st = STYLE[tid]
            ns, ys = laws[(reg, tid)]["n"], laws[(reg, tid)]["loss"]
            ax.plot(ns, ys, st["ls"], marker=st["marker"], color=st["color"], lw=st["lw"], markersize=6.0, label=tid)
        log_ticks(ax, [4, 13, 30])
        clean_ax(ax)
        ax.set_xlabel("non-embedding parameters (M)")
        ax.set_title(title, fontsize=10.4)
        if col_j == 0:
            ax.set_ylabel("val bits per byte")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.875))
    comb_handles = [
        Line2D([], [], color=STYLE[tid]["color"], ls=STYLE[tid]["ls"], marker=STYLE[tid]["marker"],
               lw=STYLE[tid]["lw"], markersize=5.8, label=tid)
        for v in SCALES for fam in FAMILIES for tid in (tok_id(v, fam),)
    ]
    fig.legend(handles=comb_handles, loc="upper center", bbox_to_anchor=(0.5, 0.988), ncol=3, frameon=False, fontsize=9.2, columnspacing=2.4)
    fig.savefig(OUT_DIR / "fig_sp_r01_data_combined.png", dpi=180)
    plt.close(fig)

    ep_xticks = {
        "e4": ([2e15, 5e15, 1e16, 2e16, 3.5e16], ["2e15", "5e15", "1e16", "2e16", "3.5e16"]),
        "e16": ([1e16, 2e16, 5e16, 1e17, 1.4e17], ["1e16", "2e16", "5e16", "1e17", "1.4e17"]),
        "e32": ([2e16, 5e16, 1e17, 2e17, 2.8e17], ["2e16", "5e16", "1e17", "2e17", "2.8e17"]),
    }
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.0), constrained_layout=True)
    for col_j, (reg, title) in enumerate(ep_specs):
        ax = axes[col_j]
        for tid in ALL_TOKS:
            st = STYLE[tid]
            cs = [cells[(reg, d, tid)]["flops_ne"] for d in DEPTHS]
            ys = [cells[(reg, d, tid)]["val_bpb"] for d in DEPTHS]
            ax.plot(cs, ys, st["ls"], marker=st["marker"], color=st["color"], lw=st["lw"], markersize=6.0, label=tid)
        xt, xtl = ep_xticks[reg]
        ax.set_xscale("log")
        ax.set_xticks(xt)
        ax.set_xticklabels(xtl)
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        clean_ax(ax)
        ax.set_xlabel("non-embedding training FLOPs  C = 6 N_nonemb D_tok")
        ax.set_title(f"{title} — vs. compute", fontsize=10.2)
        if col_j == 0:
            ax.set_ylabel("val bits per byte")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.875))
    fig.legend(handles=comb_handles, loc="upper center", bbox_to_anchor=(0.5, 0.988), ncol=3, frameon=False, fontsize=9.2, columnspacing=2.4)
    fig.savefig(OUT_DIR / "fig_sp_r01_data_compute.png", dpi=180)
    plt.close(fig)

    disc_env = {}
    ext_env = {}
    disc_laws = {}
    ext_laws = {}
    ns_arr = np.array([nonemb[d] / 1e6 for d in DEPTHS], dtype=float)
    for reg in ("e4", "e16", "e32"):
        for fam in FAMILIES:
            d_pts, e_pts = [], []
            for d in DEPTHS:
                vs = np.array([cells[(reg, d, tok_id(v, fam))]["vocab"] for v in SCALES], dtype=float)
                ys = np.array([cells[(reg, d, tok_id(v, fam))]["val_bpb"] for v in SCALES], dtype=float)
                bi = int(np.argmin(ys))
                disc_env[(reg, d, fam)] = dict(val_bpb=float(ys[bi]), scale=SCALES[bi], vocab=int(vs[bi]))
                ext_env[(reg, d, fam)] = vocab_extrap_point(vs, ys)
                d_pts.append(float(ys[bi]))
                e_pts.append(ext_env[(reg, d, fam)]["val_bpb"])
            disc_laws[(reg, fam)] = pure_fit(ns_arr, np.array(d_pts, dtype=float))
            ext_laws[(reg, fam)] = pure_fit(ns_arr, np.array(e_pts, dtype=float))

    scale_marker = {1024: "o", 4096: "s", 16384: "^"}
    fam_short = {"sp": "sp (best V)", "bic": "sp_r01 (best V)"}
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9), constrained_layout=True)
    for col_j, (reg, title) in enumerate(ep_specs):
        ax = axes[col_j]
        leg_h = []
        for fam in FAMILIES:
            st = FACET_STYLE[fam]
            ys = [disc_env[(reg, d, fam)]["val_bpb"] for d in DEPTHS]
            ax.plot(ns_arr, ys, st["ls"], color=st["color"], lw=st["lw"], zorder=2)
            for d_i, d in enumerate(DEPTHS):
                sc = disc_env[(reg, d, fam)]["scale"]
                ax.plot(ns_arr[d_i], ys[d_i], marker=scale_marker[sc], color=st["color"], markersize=7.2, zorder=4)
            f = disc_laws[(reg, fam)]
            leg_h.append(Line2D([], [], color=st["color"], ls=st["ls"], lw=st["lw"],
                                label=f"{fam_short[fam]}: α_N = {f['alpha']:.3f}"))
        log_ticks(ax, [4, 13, 30])
        clean_ax(ax)
        ax.set_xlabel("non-embedding parameters (M)")
        ax.set_title(f"{title} — best discrete V", fontsize=10.0)
        if col_j == 0:
            ax.set_ylabel("val bits per byte (min over V ∈ {1k, 4k, 16k})")
        ax.legend(handles=leg_h, fontsize=8.6, frameon=False, loc="upper right")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.915))
    mk_h = [
        Line2D([], [], color="#333333", ls="None", marker="o", markersize=6.4, label="winning V ≈ 1k"),
        Line2D([], [], color="#333333", ls="None", marker="s", markersize=6.2, label="winning V ≈ 4k"),
        Line2D([], [], color="#333333", ls="None", marker="^", markersize=6.8, label="winning V ≈ 16k"),
    ]
    fig.legend(handles=mk_h, loc="upper center", bbox_to_anchor=(0.5, 0.982), ncol=3, frameon=False, fontsize=9.2)
    fig.savefig(OUT_DIR / "fig_sp_r01_data_best_vocab.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.2), sharex=True, constrained_layout=True)
    fam_ext_short = {"sp": "sp (V*)", "bic": "sp_r01 (V*)"}
    for col_j, (reg, title) in enumerate(ep_specs):
        ax_top = axes[0, col_j]
        ax_bot = axes[1, col_j]
        leg_h = []
        for fam in FAMILIES:
            st = FACET_STYLE[fam]
            ys_disc = [disc_env[(reg, d, fam)]["val_bpb"] for d in DEPTHS]
            ys_ext = [ext_env[(reg, d, fam)]["val_bpb"] for d in DEPTHS]
            vs_ext = [ext_env[(reg, d, fam)]["v_star"] for d in DEPTHS]
            kinds = [ext_env[(reg, d, fam)]["kind"] for d in DEPTHS]
            ax_top.plot(ns_arr, ys_disc, ":", color=st["color"], lw=1.1, alpha=0.45, zorder=1)
            ax_top.plot(ns_arr, ys_ext, st["ls"], color=st["color"], lw=st["lw"], zorder=3)
            ax_bot.plot(ns_arr, vs_ext, st["ls"], color=st["color"], lw=st["lw"], zorder=3)
            for d_i in range(len(DEPTHS)):
                mfc = st["color"] if kinds[d_i] != "ext" else "white"
                ax_top.plot(ns_arr[d_i], ys_ext[d_i], marker=st["marker"], color=st["color"],
                            markerfacecolor=mfc, markeredgewidth=1.6, markersize=7.0, zorder=4)
                ax_bot.plot(ns_arr[d_i], vs_ext[d_i], marker=st["marker"], color=st["color"],
                            markerfacecolor=mfc, markeredgewidth=1.6, markersize=7.0, zorder=4)
            f = ext_laws[(reg, fam)]
            leg_h.append(Line2D([], [], color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"],
                                markersize=5.8, label=f"{fam_ext_short[fam]}: α_N = {f['alpha']:.3f}"))
        log_ticks(ax_top, [4, 13, 30])
        clean_ax(ax_top)
        ax_top.set_title(f"{title} — extrapolated V*", fontsize=10.0)
        if col_j == 0:
            ax_top.set_ylabel("extrapolated optimal val BPB")
        ax_top.legend(handles=leg_h, fontsize=8.5, frameon=False, loc="upper right")

        ax_bot.axhspan(1024, 16384, color="#eeeeee", alpha=0.75, zorder=0)
        ax_bot.axhline(1024, color="#888888", ls=":", lw=0.9, zorder=1)
        ax_bot.axhline(16384, color="#888888", ls=":", lw=0.9, zorder=1)
        log_ticks(ax_bot, [4, 13, 30])
        ax_bot.set_yscale("log", base=2)
        ax_bot.set_ylim(420, 42000)
        ax_bot.set_yticks([512, 1024, 2048, 4096, 8192, 16384, 32768])
        ax_bot.set_yticklabels(["512", "1k", "2k", "4k", "8k", "16k", "32k"])
        ax_bot.yaxis.set_minor_formatter(mticker.NullFormatter())
        clean_ax(ax_bot)
        ax_bot.set_xlabel("non-embedding parameters (M)")
        if col_j == 0:
            ax_bot.set_ylabel("implied optimal vocab V*")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.935))
    top_h = [
        Line2D([], [], color="#333333", ls="None", marker="o", markerfacecolor="#333333", markersize=6.0, label="interior optimum (V* ∈ [1k, 16k])"),
        Line2D([], [], color="#333333", ls="None", marker="o", markerfacecolor="white", markeredgewidth=1.6, markersize=6.0, label="±1-octave extrapolated (V* ∈ [512, 32k])"),
        Line2D([], [], color="#555555", ls=":", lw=1.2, alpha=0.65, label="discrete best-V reference (top row)"),
    ]
    fig.legend(handles=top_h, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=3, frameon=False, fontsize=8.8)
    fig.savefig(OUT_DIR / "fig_sp_r01_data_extrap_vocab.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), constrained_layout=True)
    cmap = LinearSegmentedColormap.from_list("rb_clean", ["#7f0000", "#c62828", "#e8a5a5", "#ffffff", "#9ec5eb", "#1565c0", "#0b356b"])
    row_labels = [f"{SCALE_SHORT[v]} d{d}" for v in SCALES for d in DEPTHS]
    mat = np.zeros((len(SCALES) * len(DEPTHS), len(REGIMES)))
    for vi, v in enumerate(SCALES):
        for di, d in enumerate(DEPTHS):
            r_idx = vi * len(DEPTHS) + di
            for j, reg in enumerate(REGIMES):
                mat[r_idx, j] = (cells[(reg, d, tok_id(v, "bic"))]["val_bpb"] - cells[(reg, d, f"sp{v}")]["val_bpb"]) * 1000.0
    vmax = 16.0

    ax = axes[0]
    im = ax.imshow(mat, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(REGIMES)))
    ax.set_xticklabels(["1x\nunique", "4 ep", "16 ep", "32 ep"], fontsize=8.8)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.8)
    ax.axhline(2.5, color="#333333", lw=1.2)
    ax.axhline(5.5, color="#333333", lw=1.2)
    ax.set_xlabel("regime (compute → data constrained)")
    ax.set_ylabel("vocab scale & model depth")
    ax.set_title("A. sp{V}_r01 − sp{V} (mBPB)\nred: sp{V}_r01 wins | blue: sp{V} wins", fontsize=9.6)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v_val = mat[i, j]
            tc = "white" if abs(v_val) > 0.56 * vmax else "#111111"
            ax.text(j, i, f"{v_val:+.1f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=tc)
    cbar = fig.colorbar(im, ax=ax, shrink=0.90, pad=0.02, extend="max")
    cbar.set_label("mBPB (clipped at ±16)", fontsize=8.2)

    ax = axes[1]
    for fam in FAMILIES:
        for v in SCALES:
            tid = tok_id(v, fam)
            st = STYLE[tid]
            xs = [cells[("comp1x", d, tid)]["val_bpb"] for d in DEPTHS]
            ys = [cells[("e32", d, tid)]["val_bpb"] for d in DEPTHS]
            ax.plot(xs, ys, st["ls"], marker=st["marker"], color=st["color"], lw=st["lw"], markersize=6.2, label=tid)
    for d, ref_tok, dx_o, dy_o in ((4, "sp1024", -6, -15), (6, "sp4096", -18, 8), (8, "sp4096", -22, -13)):
        ax.annotate(f"d{d}", (cells[("comp1x", d, ref_tok)]["val_bpb"], cells[("e32", d, ref_tok)]["val_bpb"]),
                    xytext=(dx_o, dy_o), textcoords="offset points", fontsize=8.6, fontweight="bold", color="#222222")
    clean_ax(ax)
    ax.set_xlabel("compute-constrained val BPB (1x unique)")
    ax.set_ylabel("data-constrained val BPB (32 ep)")
    ax.set_title("B. Compute vs. Data Pareto Frontier (d4 → d8)\nlower-left = better", fontsize=9.6)
    ax.legend(fontsize=8.0, frameon=False, loc="upper left", ncol=2)

    ax = axes[2]
    ns = np.array([nonemb[d] / 1e6 for d in DEPTHS])
    for fam in FAMILIES:
        for v in SCALES:
            tid = tok_id(v, fam)
            st = STYLE[tid]
            gaps = [cells[("e32", d, tid)]["gen_gap_mbpb"] for d in DEPTHS]
            ax.plot(ns, gaps, st["ls"], marker=st["marker"], color=st["color"], lw=st["lw"], markersize=6.2, label=tid)
    log_ticks(ax, [4, 13, 30])
    clean_ax(ax)
    ax.set_xlabel("non-embedding parameters (M)")
    ax.set_ylabel("generalization gap at 32 ep (mBPB)")
    ax.set_title("C. Mechanism: 32 ep Generalization Gap", fontsize=9.6)
    ax.legend(fontsize=8.0, frameon=False, loc="upper left", ncol=2)
    fig.savefig(OUT_DIR / "fig_sp_r01_pareto_crossover.png", dpi=180)
    plt.close(fig)

    r01_vs_sp_by_reg = {}
    for reg in REGIMES:
        diffs = [
            (cells[(reg, d, tok_id(v, "bic"))]["val_bpb"] - cells[(reg, d, f"sp{v}")]["val_bpb"]) * 1000.0
            for v in SCALES for d in DEPTHS
        ]
        r01_vs_sp_by_reg[reg] = (sum(x < 0 for x in diffs), float(np.mean(diffs)))

    L = [
        "# Sparse-Dirichlet BPE (`sp{V}_r01`) Tokenizers Under Compute and Data Constraints",
        "",
        f"Generated by `scripts/build_sp_r01_final_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on `{socket.gethostname().split('.')[0]}` from commit `{git_rev()}`; do not hand-edit. Sources: `results/bpe_r01_suite/overnight_results.json` (36 BIC `sp{{V}}_r01` runs on local 8×A100-80GB `ampere1` across 3 vocab scales × 3 depths × 4 regimes, 0 failures), compared directly against official `sp1024 / sp4096 / sp16384` baselines from `results/tokgrid`, `results/tokepoch_b64_all`, and `results/tok32`.",
        "",
        "**Setup.** Exact SentencePiece BPE grammar (85 base chars + 256 byte-fallback + `▁` leading-space pre-tokenization + `split_digits` + unicode script split, `0` round-trip mismatches), trained on the **exact same 5,000,000 FineWeb documents (`15.49 GB`)** as official `sp1024 / sp4096 / sp16384`. Each **`sp{V}_r01`** tokenizer minimizes the continuous-vocabulary BPE + Sparse-Dirichlet BIC redundancy objective (`R_0 + R_1` with `α_0 = 2, b_0 = 12, c = 0.5, V_prior = 4096`, stopping automatically when the best merge stops improving the objective), with target effective data scale `D` calibrated so `V*` matches `1,024`, `4,096`, and `16,384`: **`sp1024_r01`** (`bpe-r01-D1p8e6`, `V* = 1,027`), **`sp4096_r01`** (`bpe-r01-D3e7`, `V* = 4,035`), and **`sp16384_r01`** (`bpe-r01-D2p7e8`, `V* = 16,423`). Course LM `d4 / d6 / d8` (`3.80M / 12.83M / 30.42M` non-embedding parameters), `B = 64`, 1% linear warmup + linear decay, exact same `600k` (`1x`) and `30k` (`4 / 16 / 32 ep`) FineWeb rows and `1,000` validation rows. Each `(scale, depth, regime)` transfers the tuned winning `(LR, WD)` from its matched-vocab official `sp{V}` baseline (`1` seed).",
        "",
        "## 1. Compute-Constrained: One Pass Over 600k Unique Rows (`1x`)",
        "",
        "| tokenizer | model | `D` | `V*` | `c_T` | d4 (3.8M) | d6 (12.8M) | d8 (30.4M) | `α_N` (`d4–d8`) |",
        "|---|---|---:|---:|---:|---|---|---|---|",
    ]
    for tid in ALL_TOKS:
        f = laws[("comp1x", tid)]["pure"]
        r8 = cells[("comp1x", 8, tid)]
        vals = " | ".join(
            f"{cells[('comp1x', d, tid)]['val_bpb']:.4f} `({cells[('comp1x', d, tid)]['lr']:g},{cells[('comp1x', d, tid)]['wd']:g})`"
            for d in DEPTHS
        )
        L.append(f"| **{tid}** | `{RAW_NAME[tid]}` | {D_PARAM[tid]} | {r8['vocab']} | {r8['c_T']:.3f} | {vals} | {f['alpha']:.4f} ± {f['alpha_se']:.4f} |")

    L += [
        "",
        "Matched-vocab margins at `1x` (`sp{V}_r01 − sp{V}`, mBPB; negative = better):",
        "",
        "| comparison | d4 | d6 | d8 |",
        "|---|---:|---:|---:|",
    ]
    for v in SCALES:
        a, b = tok_id(v, "bic"), f"sp{v}"
        vals = " | ".join(f"{(cells[('comp1x', d, a)]['val_bpb'] - cells[('comp1x', d, b)]['val_bpb']) * 1000:+.1f}" for d in DEPTHS)
        L.append(f"| `{a} − {b}` | {vals} |")

    L += [
        "",
        "![Compute-constrained scaling at 1x](fig_sp_r01_compute.png)",
        "",
        "### Equal Non-Embedding FLOPs View (`C_nonemb = 6 × N_nonemb × D_tok`)",
        "",
        "Because `600k` rows holds bytes fixed rather than tokens, `sp{V}_r01` processes more tokens and spends more non-embedding FLOPs than matched `sp{V}` (`sp1024_r01: +9.1%`, `sp4096_r01: +12.9%`, `sp16384_r01: +14.1%`). Plotting val BPB directly against `C_nonemb` shows that `sp{V}_r01` trails its matched-vocab `sp{V}` power-law curve at equal FLOPs (`+0.4` to `+13.4` mBPB at `1k`, `+8.4` to `+18.4` mBPB at `4k`, `+17.0` to `+39.1` mBPB at `16k`), reflecting the expected compression penalty on non-repeated data.",
        "",
        "| tokenizer | `D_tok` (M) | `C_nonemb` at d4 / d6 / d8 (`×10^16` FLOPs) | `α_C` | `Δ vs sp{V}(C)` at d4 / d6 / d8 (mBPB) | `Δ vs sp4096(C)` at d4 / d6 / d8 (mBPB) |",
        "|---|---:|---|---:|---|---|",
    ]
    ref_4k = flops_laws["sp4096"]["pure"]
    for v in SCALES:
        ref_v = flops_laws[f"sp{v}"]["pure"]
        for fam in FAMILIES:
            tid = tok_id(v, fam)
            cs = flops_laws[tid]["c"]
            ys = flops_laws[tid]["loss"]
            f = flops_laws[tid]["pure"]
            dtok_m = cells[("comp1x", 8, tid)]["d_tok"] / 1e6
            ry_v = ref_v["amplitude"] * cs ** -ref_v["alpha"]
            ry_4k = ref_4k["amplitude"] * cs ** -ref_4k["alpha"]
            c_str = " / ".join(f"{c / 1e16:.2f}" for c in cs)
            dv_str = " / ".join(f"{(y - r) * 1000:+.1f}" for y, r in zip(ys, ry_v))
            d4_str = " / ".join(f"{(y - r) * 1000:+.1f}" for y, r in zip(ys, ry_4k))
            L.append(f"| **{tid}** | {dtok_m:.1f} | {c_str} | {f['alpha']:.4f} | {dv_str} | {d4_str} |")

    L += [
        "",
        "![Compute-constrained scaling vs non-embedding FLOPs](fig_sp_r01_compute_flops.png)",
        "",
        "## 2. Data-Constrained: 30,000 Rows Repeated 4, 16, or 32 Times",
        "",
        "| epochs | scale | tokenizer | d4 (3.8M) | d6 (12.8M) | d8 (30.4M) | `α_N` (`d4–d8`) |",
        "|---:|---:|---|---|---|---|---|",
    ]
    for ep in (4, 16, 32):
        reg = f"e{ep}"
        for v in SCALES:
            for fam in FAMILIES:
                tid = tok_id(v, fam)
                f = laws[(reg, tid)]["pure"]
                vals = " | ".join(
                    f"{cells[(reg, d, tid)]['val_bpb']:.4f} `({cells[(reg, d, tid)]['lr']:g},{cells[(reg, d, tid)]['wd']:g})`"
                    for d in DEPTHS
                )
                L.append(f"| {ep} | {v} | **{tid}** | {vals} | {f['alpha']:.4f} ± {f['alpha_se']:.4f} |")

    L += [
        "",
        "**Complete matched-vocab margins across all 4 regimes (`sp{V}_r01 − sp{V}`, mBPB; negative = `sp{V}_r01` wins):**",
        "",
        "| regime | `sp1024_r01 − sp1024` (d4 / d6 / d8) | `sp4096_r01 − sp4096` (d4 / d6 / d8) | `sp16384_r01 − sp16384` (d4 / d6 / d8) |",
        "|---|---|---|---|",
    ]
    for reg in REGIMES:
        cols = []
        for v in SCALES:
            a, b = tok_id(v, "bic"), f"sp{v}"
            cols.append(" / ".join(f"{(cells[(reg, d, a)]['val_bpb'] - cells[(reg, d, b)]['val_bpb']) * 1000:+.1f}" for d in DEPTHS))
        L.append(f"| {REGIME_LABELS[reg]} | " + " | ".join(cols) + " |")

    L += [
        "",
        "![Data-constrained scaling across 4, 16, and 32 epochs (faceted by vocab scale)](fig_sp_r01_data.png)",
        "",
        "![Data-constrained scaling across 4, 16, and 32 epochs (all 6 tokenizers combined)](fig_sp_r01_data_combined.png)",
        "",
        "### Data-Constrained Scaling vs. Non-Embedding Compute (`C_nonemb = 6 × N_nonemb × D_tok`)",
        "",
        "Plotting the same `4 / 16 / 32` epoch curves directly against non-embedding training FLOPs `C_nonemb = 6 N_nonemb D_tok` accounts for the extra tokens processed by lower-`c_T` tokenizers (`sp1024_r01: +9.1%`, `sp4096_r01: +12.9%`, `sp16384_r01: +14.1%` tokens vs matched `sp{V}`). At `16 ep` and `32 ep`, `sp1024_r01` still forms the lower compute frontier at high compute (`d6` at `1.11×10^17` FLOPs beats `d8` `sp4096` at `1.79×10^17` and `d8` `sp16384` at `1.49×10^17` FLOPs at `32 ep`), and `sp16384_r01` / `sp4096_r01` cross below their matched `sp{V}` curves at `d8 / 32 ep` even at equal FLOPs.",
        "",
        "| epochs | tokenizer | `D_tok` (M) | `C_nonemb` at d4 / d6 / d8 (`×10^16` FLOPs) | val BPB at d4 / d6 / d8 |",
        "|---:|---|---:|---|---|",
    ]
    for ep in (4, 16, 32):
        reg = f"e{ep}"
        for tid in ALL_TOKS:
            dtok_m = cells[(reg, 8, tid)]["d_tok"] / 1e6
            c_str = " / ".join(f"{cells[(reg, d, tid)]['flops_ne'] / 1e16:.2f}" for d in DEPTHS)
            y_str = " / ".join(f"{cells[(reg, d, tid)]['val_bpb']:.4f}" for d in DEPTHS)
            L.append(f"| {ep} | **{tid}** | {dtok_m:.1f} | {c_str} | {y_str} |")

    L += [
        "",
        "![Data-constrained scaling vs non-embedding compute across 4, 16, and 32 epochs](fig_sp_r01_data_compute.png)",
        "",
        "### Best-Vocabulary Pareto Front (Discrete Observed `V ∈ {1k, 4k, 16k}`)",
        "",
        "Taking `min_{V ∈ {1k, 4k, 16k}} val_bpb` per `(family, depth, epoch)` yields each tokenizer family's discrete vocabulary-tuned Pareto front. At `d4`, `sp` leads via higher compression (`16k` at `4/16 ep`, `4k` at `32 ep`), but `sp_r01` overtakes `sp` by `d6` at `16/32 ep` (`-5.3 / -5.6` mBPB) and beats `sp`'s best vocab at `d8` across **all three epoch counts** (`4 ep: -6.8`, `16 ep: -9.7`, `32 ep: -5.1` mBPB), with substantially steeper envelope scaling exponents `α_N`.",
        "",
        "| epochs | family | d4 (best `V`) | d6 (best `V`) | d8 (best `V`) | `α_N` (`d4–d8`) | `sp_r01 − sp` (d4 / d6 / d8, mBPB) |",
        "|---:|---|---|---|---|---|---|",
    ]
    for ep in (4, 16, 32):
        reg = f"e{ep}"
        for fam in FAMILIES:
            f = disc_laws[(reg, fam)]
            lbl = "sp" if fam == "sp" else "sp_r01"
            vals = " | ".join(
                f"{disc_env[(reg, d, fam)]['val_bpb']:.4f} `({SCALE_SHORT[disc_env[(reg, d, fam)]['scale']]})`"
                for d in DEPTHS
            )
            if fam == "sp":
                d_str = "0.0 / 0.0 / 0.0"
            else:
                d_str = " / ".join(
                    f"{(disc_env[(reg, d, fam)]['val_bpb'] - disc_env[(reg, d, 'sp')]['val_bpb']) * 1000:+.1f}"
                    for d in DEPTHS
                )
            L.append(f"| {ep} | **{lbl}** | {vals} | {f['alpha']:.4f} ± {f['alpha_se']:.4f} | {d_str} |")

    L += [
        "",
        "![Best discrete vocabulary Pareto front across 4, 16, and 32 epochs](fig_sp_r01_data_best_vocab.png)",
        "",
        "### Continuous Vocabulary-Extrapolated Pareto Front (`log2 V` Convex Fit on `V ∈ [512, 32k]`)",
        "",
        "To remove discrete vocabulary granularity (`4×` spacing between `1k`, `4k`, `16k`), each `(family, depth, epoch)` triple is fit with a convex quadratic `y(x) = a x^2 + b x + c` (`x = log2 V`, `a >= 0`: exact 3-point parabola when `a >= 0`, OLS linear fallback `a = 0` when the 3 points are slightly concave so concave curvature never overshoots) and minimized over the `±1`-octave trust window `V ∈ [512, 32,768]` (floored at the observed best point if the linear fallback sits above it). Filled markers denote exact interior vertices (`V* ∈ [1k, 16k]`); hollow markers denote `±1`-octave boundary extrapolations. Both the steeper envelope `α_N` (`4 ep: 0.0270` vs `0.0182`; `16 ep: 0.0286` vs `0.0204`; `32 ep: 0.0282` vs `0.0260`) and the `d8` wins across all three epoch counts (`-6.2`, `-10.2`, `-3.0` mBPB) persist after removing vocabulary granularity.",
        "",
        "| epochs | family | d4 `y*` @ `V*` | d6 `y*` @ `V*` | d8 `y*` @ `V*` | `α_N` (`d4–d8`) | `sp_r01 − sp` (d4 / d6 / d8, mBPB) |",
        "|---:|---|---|---|---|---|---|",
    ]
    for ep in (4, 16, 32):
        reg = f"e{ep}"
        for fam in FAMILIES:
            f = ext_laws[(reg, fam)]
            lbl = "sp" if fam == "sp" else "sp_r01"
            vals = " | ".join(
                f"{ext_env[(reg, d, fam)]['val_bpb']:.4f} `@ {fmt_v_short(ext_env[(reg, d, fam)]['v_star'])} ({ext_env[(reg, d, fam)]['kind']})`"
                for d in DEPTHS
            )
            if fam == "sp":
                d_str = "0.0 / 0.0 / 0.0"
            else:
                d_str = " / ".join(
                    f"{(ext_env[(reg, d, fam)]['val_bpb'] - ext_env[(reg, d, 'sp')]['val_bpb']) * 1000:+.1f}"
                    for d in DEPTHS
                )
            L.append(f"| {ep} | **{lbl}** | {vals} | {f['alpha']:.4f} ± {f['alpha_se']:.4f} | {d_str} |")

    L += [
        "",
        "![Vocabulary-extrapolated Pareto front and implied optimal vocabulary across 4, 16, and 32 epochs](fig_sp_r01_data_extrap_vocab.png)",
        "",
        "## 3. Cross-Regime Phase Transition, Pareto Frontier & Generalization-Gap Mechanism",
        "",
        "![Phase map, Pareto frontier, and generalization gap](fig_sp_r01_pareto_crossover.png)",
        "",
        "**Generalization gap at 32 epochs (`Train BPB / Gap mBPB` where `Gap = Val − Train`):**",
        "",
        "| scale | tokenizer | d4 Train / Gap | d6 Train / Gap | d8 Train / Gap |",
        "|---:|---|---|---|---|",
    ]
    for v in SCALES:
        for fam in FAMILIES:
            tid = tok_id(v, fam)
            vals = " | ".join(
                f"{cells[('e32', d, tid)]['train_bpb']:.4f} / {cells[('e32', d, tid)]['gen_gap_mbpb']:.1f}"
                for d in DEPTHS
            )
            L.append(f"| {v} | **{tid}** | {vals} |")

    L += [
        "",
        "## Takeaways",
        "",
        f"- **Clean phase transition from compute-constrained to data-constrained regimes:** Under repetition at `32 ep`, **`sp{{V}}_r01` beats matched-vocab `sp{{V}}` in `{r01_vs_sp_by_reg['e32'][0]}/9` cells (mean `{r01_vs_sp_by_reg['e32'][1]:+.1f}` mBPB)** — including **3/3 wins at `d8 / 32 ep`** across all three vocabulary scales (`sp1024_r01: -5.1`, `sp4096_r01: -6.0`, `sp16384_r01: -10.7` mBPB). At `16 ep`, `sp{{V}}_r01` wins `5/9` cells (all `d6` cells by `-3.0` to `-5.3` mBPB and `d8` at `1k/4k` by `-9.7 / -6.9` mBPB, with the lone `d8` regression on `sp16384_r01` driven by a mid-run instability under transferred `LR = 0.01`). Conversely, in `1x` unique data (`comp1x`), trading away compression hurts (`mean {r01_vs_sp_by_reg['comp1x'][1]:+.1f}` mBPB vs `sp{{V}}`), especially on small models (`sp16384_r01 d4: +29.2` mBPB), though the fixed-byte penalty shrinks monotonically with depth (`16k d4 → d8: +29.2 → +14.9 → +7.5` mBPB) and flips slightly favorable on fixed bytes at `sp1024_r01 d6/d8` (`-2.4 / -2.2` mBPB).",
        "- **Steeper model-size scaling exponent `α_N` in 12 / 12 `(regime, scale)` cells (and on every Pareto envelope):** `sp{V}_r01` achieves a strictly larger `α_N` (`d4–d8`) than matched-vocab `sp{V}` in every single regime and vocabulary scale — most dramatically at `16k` (`1x: 0.0534` vs `0.0463`; `4 ep: 0.0295` vs `0.0215`; `32 ep: 0.0194` vs `0.0164`) — as well as on both the discrete (`4/16/32 ep: 0.0295 / 0.0282 / 0.0267` vs `0.0216 / 0.0219 / 0.0241`) and extrapolated (`0.0270 / 0.0286 / 0.0282` vs `0.0182 / 0.0204 / 0.0260`) best-vocabulary Pareto fronts.",
        "- **Best-vocabulary Pareto front crossover at `d6–d8`:** After selecting the optimal vocabulary per family (both discretely over `{1k, 4k, 16k}` and via continuous `log2 V` extrapolation over `[512, 32k]`), `sp_r01` overtakes `sp` by `d6` at `16/32 ep` and beats `sp` at `d8` across all three data-constrained epoch counts (`4 / 16 / 32 ep`: `-6.8 / -9.7 / -5.1` mBPB discrete; `-6.2 / -10.2 / -3.0` mBPB extrapolated).",
        "- **Direct mechanistic confirmation (`Val − Train` BPB at `32 ep`):** `sp{V}_r01` reduces the `32 ep` generalization gap below matched-vocab `sp{V}` in **all 9 / 9 `(scale, depth)` cells**, with the largest drops where overfitting is harshest (`16k d8`: `349.4 -> 311.3`; `16k d6`: `286.0 -> 220.5`; `16k d4`: `206.3 -> 161.7`; `4k d6`: `223.8 -> 196.5` mBPB).",
        "- **Best overall data-constrained operating point:** At `30k` rows (`~100 MB`), `sp1024_r01` (`D = 1.8e6`, `V* = 1,027`) achieves the lowest validation BPB in the sweep at `d8 / 32 ep` (**`1.4187`**) and `d8 / 16 ep` (**`1.4213`**), with `4×`–`16×` smaller embedding tables than `4k` / `16k`.",
        "",
        "## Caveats",
        "",
        "- **Hyperparameter transfer (no per-cell `LR × WD` sweep):** All 36 `sp{V}_r01` runs transferred the winning `(LR, WD)` from their matched-vocab official `sp{V}` baseline (`1` seed, `seed = 42`), whereas `sp{V}` baselines were tuned over a grid. In particular, `sp16384_r01 d8 / 16 ep` inherited `sp16384`'s aggressive `(LR = 0.01, WD = 1.0)`, causing a mid-run val-loss spike (`5.53`) and making it the sole `d8` epoching outlier (`+9.5` mBPB); `sp4096_r01 d6 / 32 ep` similarly inherited `(LR = 0.03, WD = 0.3)`.",
        "- **Fixed-row vs. equal-FLOPs accounting:** `600k` (`1x`) and `30k` (`4/16/32 ep`) rows hold training bytes fixed. Because `sp{V}_r01` lowers `c_T` by `8%–12%` relative to matched `sp{V}`, fixed-byte training spends proportionally more tokens and non-embedding FLOPs (quantified in the Equal Non-Embedding FLOPs table and figure above).",
        "- **Single seed & hardware:** All 36 `sp{V}_r01` runs executed on local 8×`NVIDIA A100-SXM4-80GB` (`ampere1`, hold `374112`), using `1` seed matching the single-seed `sp` baseline grids. Cross-cluster reproducibility for `sp1024_r01` at `d8 / 32 ep` matches Modal A100-40GB within `1.8` mBPB (`1.4187` local vs `1.4205` Modal).",
    ]

    (OUT_DIR / "report.md").write_text("\n".join(L) + "\n")
    print(f"Wrote {OUT_DIR / 'report.md'} and 8 figures ({len(rows)} rows)")


if __name__ == "__main__":
    main()
