import argparse
import csv
import json
import math
import pickle
import socket
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from experiments.a6_generalization.analysis import power_law as saturating_power_law
from experiments.a6_generalization.analysis import predict as predict_power_law
from ilc.sweeps import tokvocab as tv

REPO = Path(__file__).resolve().parents[2]
INK = dict(surface="#fcfcfb", primary="#0b0b0b", secondary="#52514e", muted="#898781", grid="#e1e0d9",
           axis="#c3c2b7")
VOCAB_COLOR = {1024: "#7fb0ea", 4096: "#1c5cab", 16384: "#c62f2f"}
VOCAB_MARKER = {1024: "o", 4096: "s", 16384: "^"}
VOCAB_DASH = {1024: "-", 4096: "--", 16384: "-"}
SEQ = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
X_RANGE = (math.log10(min(tv.LRS)), math.log10(max(tv.LRS)))
Y_RANGE = (math.log10(min(tv.WDS)), math.log10(max(tv.WDS)))


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load():
    rows = []
    for vocab, mult, lr, wd in tv.points():
        run = tv.runs_dir() / tv.name(vocab, mult, lr, wd)
        row = dict(name=run.name, vocab=vocab, mult=mult, lr=lr, wd=wd, run_dir=str(run), complete=False)
        path = run / "result.pkl"
        if path.exists():
            obj = pickle.loads(path.read_bytes())
            row.update(complete=True, loss=obj["val_loss"], bpb=obj["val_bpb"], history=obj["history"],
                       data=obj["data"], provenance=obj["provenance"], schedule=obj["schedule"])
        else:
            evals = read_jsonl(run / "evals.jsonl")
            row.update(progress=evals[-1]["step"] if evals else 0)
        rows.append(row)
    return rows


def fit_cell(cell, key, drop_worst=False):
    pts = [(math.log10(r["lr"]), math.log10(r["wd"]), r[key]) for r in cell if r["complete"]]
    if drop_worst:
        if len(pts) != 9:
            return None
        worst = max(pts, key=lambda p: p[2])
        pts.remove(worst)
        return dict(fit_points(pts, minimum=6, expected=8), dropped=worst[2], dropped_lr=10 ** worst[0],
                    dropped_wd=10 ** worst[1])
    return fit_points(pts)


def fit_points(pts, minimum=6, expected=9):
    out = dict(n=len(pts))
    if pts:
        best = min(pts, key=lambda p: p[2])
        out.update(best=best[2], best_lr=10 ** best[0], best_wd=10 ** best[1])
    if len(pts) < minimum:
        out["flag"] = f"only {len(pts)}/{expected} runs"
        return out
    x, y, z = (np.array(v) for v in zip(*pts))
    design = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], 1)
    coef, *_ = np.linalg.lstsq(design, z, rcond=None)
    out["rms"] = float(np.sqrt(np.mean((design @ coef - z) ** 2)))
    hess = np.array([[2 * coef[3], coef[5]], [coef[5], 2 * coef[4]]])
    flags = [] if len(pts) == expected else [f"{len(pts)}/{expected} runs"]
    if np.all(np.linalg.eigvalsh(hess) > 0):
        xs, ys = np.linalg.solve(hess, -coef[1:3])
        out.update(opt=float(coef @ [1, xs, ys, xs * xs, ys * ys, xs * ys]), lr=10 ** xs, wd=10 ** ys,
                   log_lr=float(xs), log_wd=float(ys))
        if not (X_RANGE[0] <= xs <= X_RANGE[1]):
            flags.append("LR* outside grid")
        if not (Y_RANGE[0] <= ys <= Y_RANGE[1]):
            flags.append("WD* outside grid")
    else:
        flags.append("no interior minimum (Hessian not positive definite)")
    out["flag"] = "; ".join(flags)
    out["coef"] = coef.tolist()
    if "log_lr" in out:
        out.update(bootstrap_optimum(design, coef, z))
    return out


def stationary_point(coef):
    hess = np.array([[2 * coef[3], coef[5]], [coef[5], 2 * coef[4]]])
    if not np.all(np.linalg.eigvalsh(hess) > 0):
        return None
    return np.linalg.solve(hess, -coef[1:3])


def bootstrap_optimum(design, coef, z, draws=2000, seed=0):
    rng = np.random.default_rng(seed)
    fitted = design @ coef
    resid = z - fitted
    resid = resid * math.sqrt(len(z) / max(len(z) - design.shape[1], 1))
    samples = []
    for _ in range(draws):
        boot = fitted + rng.choice(resid, size=len(z), replace=True)
        c, *_ = np.linalg.lstsq(design, boot, rcond=None)
        point = stationary_point(c)
        if point is not None:
            samples.append(point)
    if len(samples) < draws // 2:
        return dict(boot_ok=len(samples) / draws)
    s = np.array(samples)
    lo, hi = np.percentile(s, [16, 84], axis=0)
    return dict(boot_ok=len(samples) / draws, log_lr_lo=float(lo[0]), log_lr_hi=float(hi[0]),
                log_wd_lo=float(lo[1]), log_wd_hi=float(hi[1]),
                log_lrwd_lo=float(np.percentile(s.sum(1), 16)), log_lrwd_hi=float(np.percentile(s.sum(1), 84)))


def fits(rows):
    table = []
    for vocab in tv.VOCABS:
        for mult in tv.MULTS:
            cell = [r for r in rows if r["vocab"] == vocab and r["mult"] == mult]
            done = [r for r in cell if r["complete"]]
            f = fit_cell(cell, "bpb")
            f["drop"] = fit_cell(cell, "bpb", drop_worst=True)
            if f["drop"]:
                f.update({f"{k}_drop": f["drop"].get(k) for k in ("opt", "lr", "wd", "rms", "flag")})
            root = tv.expand(tv.data_dir(vocab))
            offsets = np.load(root / "train" / "offsets.npy", mmap_mode="r")
            val_offsets = np.load(root / "val" / "offsets.npy")
            val_bytes = int(np.load(root / "val" / "row_bytes.npy").astype(np.int64).sum())
            val_rows = len(val_offsets) - 1
            scale = (int(val_offsets[-1]) - val_rows) / (val_bytes * math.log(2))
            f["train_tokens"] = int(offsets[tv.rows(mult)])
            row_bytes = np.load(root / "train" / "row_bytes.npy", mmap_mode="r")
            f["train_bytes"] = int(np.asarray(row_bytes[:tv.rows(mult)], dtype=np.int64).sum())
            if done:
                d = done[0]["data"]
                assert d["train_tokens"] == f["train_tokens"] and d["val_bytes"] == val_bytes
            f.update(vocab=vocab, mult=mult, rows=tv.rows(mult), scale=scale,
                     opt_loss=f["opt"] / scale if "opt" in f and scale else None)
            table.append(f)
    return table


SUMMARIES = (("opt", "nine-run fit L*"), ("opt_drop", "worst-run-dropped fit L*"), ("best", "best grid run"))


def scaling_fits(table):
    out = []
    for vocab in tv.VOCABS:
        cells = sorted((f for f in table if f["vocab"] == vocab), key=lambda f: f["mult"])
        for key, label in SUMMARIES:
            pts = [(f["train_bytes"] / 1e9, f[key]) for f in cells if f.get(key) is not None]
            if len(pts) < 3:
                continue
            d, loss = (np.array(v) for v in zip(*pts))
            slope, intercept = np.polyfit(np.log(d), np.log(loss), 1)
            pure = dict(alpha=-slope, amplitude=math.exp(intercept))
            pure["rms"] = float(np.sqrt(np.mean((pure["amplitude"] * d ** -pure["alpha"] - loss) ** 2)))
            local = [-(math.log(loss[k + 1]) - math.log(loss[k])) / (math.log(d[k + 1]) - math.log(d[k]))
                     for k in range(len(d) - 1)]
            try:
                sat = saturating_power_law(d, loss)
                sat["rms"] = float(np.sqrt(np.mean((predict_power_law(sat, d) - loss) ** 2)))
            except ValueError as e:
                sat = dict(error=str(e))
            loo = []
            for k in range(len(d)):
                keep = np.arange(len(d)) != k
                try:
                    loo.append(saturating_power_law(d[keep], loss[keep])["offset"])
                except ValueError:
                    loo.append(None)
            sat["leave_one_out_offsets"] = loo
            out.append(dict(vocab=vocab, key=key, label=label, d=d.tolist(), loss=loss.tolist(), pure=pure,
                            local=local, saturating=sat))
    return out


HPARAMS = (("lr", "LR*"), ("wd", "WD*"), ("lrwd", "LR*·WD*"))


def loglog_slope(x, y):
    lx, ly = np.log10(x), np.log10(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    resid = ly - (slope * lx + intercept)
    se = math.sqrt(float(np.sum(resid ** 2)) / max(len(x) - 2, 1) / float(np.sum((lx - lx.mean()) ** 2)))
    return dict(exponent=float(slope), prefactor=float(10 ** intercept), se=se)


def hparam_values(f, suffix):
    lr, wd = f.get(f"lr{suffix}"), f.get(f"wd{suffix}")
    if lr is None or wd is None:
        return None
    return dict(lr=lr, wd=wd, lrwd=lr * wd)


def hparam_scaling(table):
    out = []
    for vocab in tv.VOCABS:
        cells = sorted((f for f in table if f["vocab"] == vocab), key=lambda f: f["mult"])
        for suffix, label in (("", "nine-run fit"), ("_drop", "worst-run-dropped fit")):
            vals = [(f, hparam_values(f, suffix)) for f in cells]
            vals = [(f, v) for f, v in vals if v is not None]
            if len(vals) < 3:
                continue
            d = np.array([f["train_bytes"] / 1e9 for f, _ in vals])
            fits_ = {key: loglog_slope(d, np.array([v[key] for _, v in vals])) for key, _ in HPARAMS}
            steps = [f["rows"] // tv.BATCH for f, _ in vals]
            tau = [1 / (v["lrwd"] * s) for (_, v), s in zip(vals, steps)]
            out.append(dict(vocab=vocab, suffix=suffix, label=label, d=d.tolist(), steps=steps,
                            values=[v for _, v in vals], fits=fits_, tau_fraction=tau,
                            intervals=[{k: f.get(k) for k in ("log_lr_lo", "log_lr_hi", "log_wd_lo", "log_wd_hi",
                                                              "log_lrwd_lo", "log_lrwd_hi")} for f, _ in vals]
                            if suffix == "" else None))
    return out


def plot_hparam_scaling(hs, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), facecolor=INK["surface"])
    for ax, (key, name) in zip(axes, HPARAMS):
        for s in (s for s in hs if s["suffix"] == ""):
            color = VOCAB_COLOR[s["vocab"]]
            d = np.array(s["d"])
            y = np.array([v[key] for v in s["values"]])
            lo = np.array([10 ** iv[f"log_{key}_lo"] if iv.get(f"log_{key}_lo") is not None else np.nan
                           for iv in s["intervals"]])
            hi = np.array([10 ** iv[f"log_{key}_hi"] if iv.get(f"log_{key}_hi") is not None else np.nan
                           for iv in s["intervals"]])
            offset = {1024: -0.12, 4096: 0.0, 16384: 0.12}[s["vocab"]]
            ax.errorbar(d + offset, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt="o",
                        color=color, markersize=7, capsize=3, linewidth=1.2, markeredgecolor=INK["surface"])
            f = s["fits"][key]
            grid = np.linspace(d.min() * 0.9, d.max() * 1.05, 200)
            ax.plot(grid, f["prefactor"] * grid ** f["exponent"], color=color, linewidth=2,
                    label=f"sp{s['vocab']}: exponent {f['exponent']:+.2f} ± {f['se']:.2f}")
        if key in ("lr", "wd"):
            for v in (tv.LRS if key == "lr" else tv.WDS):
                ax.axhline(v, color=INK["axis"], linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_title(f"{name} vs data: nine-run fit, 16–84% residual-bootstrap bars", fontsize=9)
        ax.set_xlabel("training text (GB of UTF-8)")
        ax.set_ylabel(name)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"])
        style(ax)
    axes[1].set_ylim(0, 0.8)
    fig.tight_layout()
    fig.savefig(out / "hparam_scaling.png", dpi=150)
    plt.close(fig)


def hparam_lines(hs):
    lines = ["## Optimal LR and WD over data", "",
             "Each fitted optimum from the LR x WD quadratic is regressed on data as a power law, X* = c·D^k "
             "(least squares on log10 X* vs log10 D, four points; ± is the regression standard error with 2 residual "
             "degrees of freedom). LR*·WD* is the per-step AdamW decay coefficient at peak LR; τ/T = 1/(LR*·WD*·T) "
             "is the decay timescale as a fraction of the run's T steps (at peak LR; the linear schedule's average LR "
             "is about half of that, so the effective timescale is about twice as long).", "",
             "| tokenizer | fit | LR* exponent | WD* exponent | LR*·WD* exponent | LR* (0.5x→4x) | WD* (0.5x→4x) | "
             "τ/T (0.5x→4x) |", "|---|---|---|---|---|---|---|---|"]
    for s in hs:
        f = s["fits"]
        lines.append(
            f"| sp{s['vocab']} | {s['label']} | {f['lr']['exponent']:+.3f} ± {f['lr']['se']:.3f} | "
            f"{f['wd']['exponent']:+.3f} ± {f['wd']['se']:.3f} | {f['lrwd']['exponent']:+.3f} ± {f['lrwd']['se']:.3f} | "
            + ", ".join(f"{v['lr']:.2e}" for v in s["values"]) + " | "
            + ", ".join(f"{v['wd']:.3f}" for v in s["values"]) + " | "
            + ", ".join(f"{t:.3f}" for t in s["tau_fraction"]) + " |")
    lines += ["", "Bootstrap intervals (16–84%) on each cell's nine-run optimum, from resampling that cell's fit "
              "residuals (inflated by sqrt(9/3)); they measure how tightly the quadratic pins the optimum, not seed "
              "noise:", "", "| tokenizer | data | LR* | LR* interval | WD* | WD* interval |", "|---|---|---|---|---|---|"]
    for s in (s for s in hs if s["suffix"] == ""):
        for m, v, iv in zip(tv.MULTS, s["values"], s["intervals"]):
            lri = (f"{10 ** iv['log_lr_lo']:.2e} – {10 ** iv['log_lr_hi']:.2e}" if iv.get("log_lr_lo") is not None
                   else "—")
            wdi = (f"{10 ** iv['log_wd_lo']:.3f} – {10 ** iv['log_wd_hi']:.3f}" if iv.get("log_wd_lo") is not None
                   else "—")
            lines.append(f"| sp{s['vocab']} | {m:g}x | {v['lr']:.2e} | {lri} | {v['wd']:.3f} | {wdi} |")
    lines += ["", "![hyperparameter scaling](hparam_scaling.png)", ""]
    return lines


def plot_scaling(scaling, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=INK["surface"])
    primary = [s for s in scaling if s["key"] == "opt"]
    for ax, form in zip(axes, ("pure", "saturating")):
        ends = []
        for s in primary:
            color = VOCAB_COLOR[s["vocab"]]
            d = np.array(s["d"])
            grid = np.linspace(d.min() * 0.9, d.max() * 1.05, 200)
            fit = s[form]
            if form == "pure":
                curve = fit["amplitude"] * grid ** -fit["alpha"]
                text = f"sp{s['vocab']}: α={fit['alpha']:.3f}"
            elif "offset" in fit:
                curve = predict_power_law(fit, grid)
                text = f"sp{s['vocab']}: E={fit['offset']:.3f}, α={fit['exponent']:.2f}"
            else:
                curve, text = None, f"sp{s['vocab']}: no fit"
            if curve is not None:
                ax.plot(grid, curve, color=color, linewidth=2, label=text)
            ax.plot(d, s["loss"], linestyle="none", marker="o", markersize=8, color=color,
                    markeredgecolor=INK["surface"], markeredgewidth=1.5)
        ax.set_xlabel("training text (GB of UTF-8; 0.5x, 1x, 2x, 4x)")
        ax.set_ylabel("fitted optimal val bits per byte")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"])
        style(ax)
    axes[0].set_title("L* = A·D^(−α)  (log-linear least squares)", fontsize=9)
    axes[1].set_title("L* = E + A·D^(−α)  (4 points, 3 parameters: E weakly identified)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "scaling.png", dpi=150)
    plt.close(fig)


def scaling_lines(scaling):
    lines = ["## Power laws in training data", "",
             "L* is the nine-run fitted optimum per (tokenizer, data) cell from the table above; D is training text in "
             "GB of UTF-8 (identical for all tokenizers: 0.5x/1x/2x/4x = "
             + ", ".join(f"{d:.2f}" for d in scaling[0]["d"]) + " GB). The exponent α does not depend on whether D "
             "is counted in bytes, rows or tokens (those differ by a constant factor per tokenizer); only A does. "
             "Local slope = −Δlog L*/Δlog D between consecutive sizes; a pure power law has a constant local slope, "
             "a slope that falls with D means the curve is flattening toward a floor.", "",
             "| tokenizer | pure: α | pure: A (bpb at 1 GB) | pure: fit rms | local slope 0.5→1x, 1→2x, 2→4x | "
             "floor: E | floor: A | floor: α | floor: fit rms | E with 0.5x, 1x, 2x, 4x left out |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in (s for s in scaling if s["key"] == "opt"):
        p, f = s["pure"], s["saturating"]
        floor = (f"{f['offset']:.4f} | {f['amplitude']:.4f} | {f['exponent']:.3f} | {f['rms']:.5f}" if "offset" in f
                 else f"— | — | — | {f.get('error', '')}")
        floor += " | " + ", ".join(fmt(v, 3) for v in f["leave_one_out_offsets"])
        lines.append(f"| sp{s['vocab']} | {p['alpha']:.4f} | {p['amplitude']:.4f} | {p['rms']:.5f} | "
                     + ", ".join(f"{v:.4f}" for v in s["local"]) + f" | {floor} |")
    lines += ["", "Same pure power law on the other two summaries of each cell (robustness of α to how the optimum "
              "is read off the grid):", "",
              "| tokenizer | " + " | ".join(f"α ({label})" for _, label in SUMMARIES) + " |",
              "|---|" + "---|" * len(SUMMARIES)]
    for vocab in tv.VOCABS:
        alphas = {s["key"]: s["pure"]["alpha"] for s in scaling if s["vocab"] == vocab}
        lines.append(f"| sp{vocab} | " + " | ".join(fmt(alphas.get(k)) for k, _ in SUMMARIES) + " |")
    lines += ["", "With four sizes spanning 8x in data, the floor E is constrained only by curvature across three "
              "intervals and moves a lot with small changes in any one point; treat E and the floor-model α as "
              "descriptive, not as an extrapolatable asymptote.", "", "![scaling](scaling.png)", ""]
    return lines


def fmt(value, digits=4):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return f"{value:.{digits}f}"


def fmt_g(value):
    return "—" if value is None else f"{value:.3g}"


def style(ax):
    ax.set_facecolor(INK["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK["axis"])
    ax.tick_params(colors=INK["secondary"], labelsize=8)
    ax.grid(True, color=INK["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK["secondary"])
    ax.yaxis.label.set_color(INK["secondary"])
    ax.title.set_color(INK["primary"])


def place_end_labels(ax, ends, min_gap_pt=11):
    if not ends:
        return
    ax.figure.canvas.draw()
    to_pt = 72 / ax.figure.dpi
    placed = sorted((ax.transData.transform((x, y))[1] * to_pt, x, y, text) for x, y, text in ends)
    positions = []
    for k, (pt, x, y, text) in enumerate(placed):
        pos = pt if not positions else max(pt, positions[-1] + min_gap_pt)
        positions.append(pos)
    shift = (sum(p for p, *_ in placed) - sum(positions)) / len(positions)
    for (pt, x, y, text), pos in zip(placed, positions):
        ax.annotate(text, (x, y), xytext=(8, pos + shift - pt), textcoords="offset points", va="center", fontsize=8,
                    color=INK["secondary"])


def series_plot(ax, table, key, ylabel):
    ends = []
    for vocab in tv.VOCABS:
        pts = [(f["mult"], f.get(key), "LR*" in f.get("flag", "") or "WD*" in f.get("flag", "") or "no interior" in
                f.get("flag", "")) for f in table if f["vocab"] == vocab and f.get(key) is not None]
        if not pts:
            continue
        xs, ys, bad = zip(*pts)
        color = VOCAB_COLOR[vocab]
        ax.plot(xs, ys, color=color, linewidth=2, label=f"sp{vocab}")
        for x, y, b in pts:
            ax.plot([x], [y], marker="o", markersize=8, color=color, markerfacecolor=INK["surface"] if b else color,
                    markeredgewidth=2)
        ends.append((xs[-1], ys[-1], f"sp{vocab}"))
    ax.set_xticks(tv.MULTS)
    ax.set_xticklabels([f"{m:g}x" for m in tv.MULTS])
    ax.set_xlim(min(tv.MULTS) - 0.25, max(tv.MULTS) + 0.6)
    ax.set_xlabel("training data (x 600k sequences)")
    ax.set_ylabel(ylabel)
    style(ax)
    return ends


def plot_optimum(table, out):
    fig, ax = plt.subplots(figsize=(6.4, 4), facecolor=INK["surface"])
    ends = series_plot(ax, table, "opt", "fitted optimal val bits per byte")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"])
    ax.set_title("Optimal loss (quadratic fit in log LR, log WD); hollow = flagged fit", fontsize=9)
    fig.tight_layout()
    place_end_labels(ax, ends)
    fig.savefig(out / "optimal_bpb.png", dpi=150)
    plt.close(fig)


def plot_hparams(table, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), facecolor=INK["surface"])
    ends = [series_plot(axes[0], table, "lr", "fitted LR*"), series_plot(axes[1], table, "wd", "fitted WD*")]
    for ax, values, label in ((axes[0], tv.LRS, "LR"), (axes[1], tv.WDS, "WD")):
        for v in values:
            ax.axhline(v, color=INK["axis"], linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_title(f"Fitted {label}* (dashed: grid values; hollow = flagged fit)", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK["secondary"])
    fig.tight_layout()
    for ax, e in zip(axes, ends):
        place_end_labels(ax, e)
    fig.savefig(out / "optimal_hparams.png", dpi=150)
    plt.close(fig)


def plot_grids(rows, table, out):
    fig, axes = plt.subplots(len(tv.VOCABS), len(tv.MULTS), figsize=(13, 9.5), facecolor=INK["surface"])
    for i, vocab in enumerate(tv.VOCABS):
        vals = [r["bpb"] for r in rows if r["vocab"] == vocab and r["complete"]]
        lo, hi = (min(vals), max(vals)) if vals else (0, 1)
        for j, mult in enumerate(tv.MULTS):
            ax = axes[i][j]
            grid = np.full((len(tv.WDS), len(tv.LRS)), np.nan)
            for r in rows:
                if r["vocab"] == vocab and r["mult"] == mult and r["complete"]:
                    grid[tv.WDS.index(r["wd"]), tv.LRS.index(r["lr"])] = r["bpb"]
            ax.imshow(grid, cmap=SEQ.reversed(), vmin=lo, vmax=hi, origin="lower", aspect="auto")
            finite = grid[np.isfinite(grid)]
            for (a, b), v in np.ndenumerate(grid):
                if np.isfinite(v):
                    dark = (v - lo) / max(hi - lo, 1e-12) < 0.5
                    ax.text(b, a, f"{v:.4f}", ha="center", va="center", fontsize=7.5,
                            color="#ffffff" if dark else INK["primary"],
                            fontweight="bold" if finite.size and v == finite.min() else "normal")
            f = next(f for f in table if f["vocab"] == vocab and f["mult"] == mult)
            if "log_lr" in f:
                px = (f["log_lr"] - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) * (len(tv.LRS) - 1)
                py = (f["log_wd"] - Y_RANGE[0]) / (Y_RANGE[1] - Y_RANGE[0]) * (len(tv.WDS) - 1)
                if -0.5 <= px <= len(tv.LRS) - 0.5 and -0.5 <= py <= len(tv.WDS) - 0.5:
                    ax.plot([px], [py], marker="x", markersize=9, color=VOCAB_COLOR[4096], markeredgewidth=2)
            ax.set_xticks(range(len(tv.LRS)))
            ax.set_xticklabels([f"{v:g}" for v in tv.LRS], fontsize=7)
            ax.set_yticks(range(len(tv.WDS)))
            ax.set_yticklabels([f"{v:g}" for v in tv.WDS], fontsize=7)
            ax.set_title(f"sp{vocab}, {mult:g}x", fontsize=9, color=INK["primary"])
            if i == len(tv.VOCABS) - 1:
                ax.set_xlabel("LR", fontsize=8, color=INK["secondary"])
            if j == 0:
                ax.set_ylabel("WD", fontsize=8, color=INK["secondary"])
    fig.suptitle("Final val bits per byte on the 3x3 LR x WD grid (bold = best; x = fitted optimum when inside); "
                 "colour scale shared within a row", fontsize=10, color=INK["primary"])
    fig.tight_layout()
    fig.savefig(out / "grids.png", dpi=150)
    plt.close(fig)


def plot_curves(rows, out):
    fig, axes = plt.subplots(1, len(tv.MULTS), figsize=(14, 3.8), facecolor=INK["surface"], sharey=True)
    for ax, mult in zip(axes, tv.MULTS):
        for vocab in tv.VOCABS:
            cell = [r for r in rows if r["vocab"] == vocab and r["mult"] == mult and r["complete"]]
            if not cell:
                continue
            best = min(cell, key=lambda r: r["bpb"])
            hist = [h for h in best["history"] if h.get("val_bpb") is not None]
            xs = [h["step"] / h["total_steps"] for h in hist]
            ax.plot(xs, [h["val_bpb"] for h in hist], color=VOCAB_COLOR[vocab], linewidth=2,
                    label=f"sp{vocab} (lr {best['lr']:g}, wd {best['wd']:g})")
        ax.set_title(f"{mult:g}x data: best grid run per vocab", fontsize=9)
        ax.set_xlabel("fraction of training")
        ax.legend(frameon=False, fontsize=7, labelcolor=INK["secondary"])
        style(ax)
    axes[0].set_ylabel("val bits per byte")
    lows = [r["bpb"] for r in rows if r["complete"]]
    if lows:
        axes[0].set_ylim(min(lows) - 0.02, min(lows) + 0.6)
    fig.tight_layout()
    fig.savefig(out / "best_curves.png", dpi=150)
    plt.close(fig)


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def attempts(rows, logs):
    out = []
    for r in rows:
        for e in read_jsonl(Path(r["run_dir"]) / "attempts.jsonl"):
            rid, jid = e.get("run_id", ""), e.get("job_id", "")
            out.append(dict(name=r["name"], vocab=r["vocab"], mult=r["mult"], lr=r["lr"], wd=r["wd"], event=e["event"],
                            run_id=rid, job_id=jid, restart=e.get("restart"), node=e.get("node"), gpu=e.get("gpu"),
                            commit=e.get("commit"), elapsed=e.get("elapsed"), val_loss=e.get("val_loss"),
                            val_bpb=e.get("val_bpb"), error=e.get("error", ""),
                            time=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["time"])),
                            stdout_log=str(logs / f"{rid}_{jid}.out"), args_file=str(logs / f"{rid}.args.json"),
                            lock_file=str(logs / f"{rid}.pixi.lock"), run_dir=r["run_dir"]))
    return out


def resume_lines(events):
    by_run = {}
    for e in events:
        if e["event"] == "start":
            by_run.setdefault(e["name"], []).append(e)
    lines = [f"- `{n}`: {len(s)} attempts ({' → '.join(f'job {e['job_id']} on {str(e['node']).split('.')[0]}' for e in s)})"
             for n, s in by_run.items() if len(s) > 1]
    if not lines:
        return []
    return ["", "Runs that were interrupted (il-lo preemption or wall clock) and resumed from their own rolling "
            "`latest.pt` in the same run directory:", ""] + lines


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def data_table():
    lines = ["| tokenizer | train rows (4x) | train tokens (4x) | mean / p99 / max row length | padded context | "
             "val tokens | bytes per token (val) |", "|---|---|---|---|---|---|---|"]
    for vocab in tv.VOCABS:
        root = tv.expand(tv.data_dir(vocab))
        tm = json.loads((root / "train" / "metadata.json").read_text())
        vm = json.loads((root / "val" / "metadata.json").read_text())
        L = tm["lengths"]
        lines.append(f"| `{tm['tokenizer']}` | {tm['num_sequences']:,} | {tm['num_tokens']:,} | "
                     f"{L['mean']:.0f} / {L['p99']:.0f} / {L['max']} | {tm['seq_len']} | {vm['num_tokens']:,} | "
                     f"{vm['total_bytes'] / (vm['num_tokens'] - vm['num_sequences']):.3f} |")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows = load()
    table = fits(rows)
    done = [r for r in rows if r["complete"]]
    logs = tv.expand(tv.ROOT) / tv.EXPT / "slurm-logs"
    events = attempts(rows, logs)
    plot_optimum(table, out)
    plot_hparams(table, out)
    plot_grids(rows, table, out)
    plot_curves(rows, out)
    scaling = scaling_fits(table)
    if scaling:
        plot_scaling(scaling, out)
        (out / "scaling.json").write_text(json.dumps(scaling, indent=1) + "\n")
    hs = hparam_scaling(table)
    if hs:
        plot_hparam_scaling(hs, out)
        (out / "hparam_scaling.json").write_text(json.dumps(hs, indent=1) + "\n")
    run_fields = ["name", "vocab", "mult", "lr", "wd", "complete", "loss", "bpb", "train_tokens", "node", "gpu",
                  "commit", "job_id", "run_id", "run_dir"]
    write_csv(out / "runs.csv", [dict(r, train_tokens=r.get("data", {}).get("train_tokens"),
                                      **{k: r.get("provenance", {}).get(k) for k in
                                         ("node", "gpu", "commit", "job_id", "run_id")}) for r in rows], run_fields)
    fit_fields = ["vocab", "mult", "rows", "train_tokens", "n", "opt", "opt_loss", "lr", "wd", "best", "best_lr",
                  "best_wd", "rms", "flag", "opt_drop", "lr_drop", "wd_drop", "rms_drop", "flag_drop"]
    write_csv(out / "fits.csv", table, fit_fields)
    write_csv(out / "provenance.csv", events, list(events[0]) if events else ["name"])
    nodes = sorted({str(r["provenance"]["node"]).split(".")[0] for r in done})
    gpus = sorted({r["provenance"]["gpu"] for r in done})
    commits = sorted({r["provenance"]["commit"][:7] for r in done})
    lines = [
        "# Tokenizer vocabulary sweep: d8, LR x WD at four data sizes",
        "",
        f"Generated by `ilc/sweeps/tokvocab_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on "
        f"{socket.gethostname().split('.')[0]} from commit `{git('rev-parse', '--short', 'HEAD')}` "
        f"(branch `{git('rev-parse', '--abbrev-ref', 'HEAD')}`). Do not hand-edit; rerun "
        f"`pixi run python -m ilc.sweeps.tokvocab_report --out {args.out}`.",
        "",
        f"- Completed runs: {len(done)}/{len(rows)}.",
        f"- Result objects: `{tv.runs_dir()}/<run>/result.pkl` (config, data stats, eval history with val bpb, "
        "per-module norms every 100 steps, provenance); raw `evals.jsonl`, `norms.jsonl`, `attempts.jsonl` beside them.",
        f"- Slurm logs, submitted args and pixi locks: `{logs}`.",
        f"- Provenance: `provenance.csv` ({len(events)} attempt events); per-run table `runs.csv`; fits `fits.csv`.",
        f"- Nodes: {', '.join(nodes) or '—'}; GPUs: {', '.join(gpus) or '—'}; commits: {', '.join(commits) or '—'}.",
        "",
        "## Setup",
        "",
        "d8 (8 layers, width 512, untied embeddings), batch 64 sequences, AdamW (0.9, 0.95), clip 1.0, 1% warmup then "
        "linear decay to zero, single seed (data and model seed 42). Each training row is the same DCLM text for every "
        "tokenizer: the first 2.4M rows of the seed-42 permutation of the 9.6M-row base set, decoded from the course "
        "sp4096 ids and re-encoded (exact round trip; sp4096 rows are the original ids). Data sizes are nested prefixes: "
        "0.5x = 299,968 rows (4,687 full batches), 1x = 600,000, 2x = 1.2M, 4x = 2.4M, so step counts are equal across "
        "tokenizers. Rows are right-padded per batch (to the batch max, rounded up to 128) and padded targets are "
        "masked out of training and validation loss.",
        "",
        "Validation is the same 1,000 rows of text for every tokenizer. Bits per byte = total next-token NLL (incl. EOS "
        "predictions) / (ln 2 x UTF-8 bytes of the rows' text); it is the comparable number across tokenizers, while "
        "per-token loss is not. Within a tokenizer the two differ by a constant factor, so the fitted LR*/WD* are the "
        "same for either.",
        "",
        "Fit: BPB = c0 + c1 x + c2 y + c3 x^2 + c4 y^2 + c5 xy with x = log10 LR, y = log10 WD, least squares on the "
        "nine final values (3 residual degrees of freedom); the optimum is the stationary point. Fits whose optimum "
        "falls outside the grid, or with no interior minimum, are flagged and reported as is (no extension runs).",
        "",
        "Tokenizers (all SentencePiece BPE trained with the official Parameter Golf script on the same 5M FineWeb "
        "documents, byte fallback, split digits, nmt_nfkc): sp1024 `willdepueoai/parameter-golf` (official), sp4096 "
        "`kevclark/parameter-golf` (course), sp16384 `tranphat1806/parameter-golf` (community).",
        "",
        *data_table(),
        "",
        "## Fitted optima",
        "",
        "| tokenizer | data | train tokens | runs | L* (bpb) | L* (nats/token) | LR* | WD* | best grid bpb (LR, WD) | "
        "fit rms | flag |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for f in table:
        lines.append(f"| sp{f['vocab']} | {f['mult']:g}x | {f.get('train_tokens', 0) / 1e9:.2f}B | {f['n']}/9 | "
                     f"{fmt(f.get('opt'))} | {fmt(f.get('opt_loss'))} | {fmt_g(f.get('lr'))} | {fmt_g(f.get('wd'))} | "
                     f"{fmt(f.get('best'))} ({fmt_g(f.get('best_lr'))}, {fmt_g(f.get('best_wd'))}) | "
                     f"{fmt(f.get('rms'), 5)} | {f.get('flag', '')} |")
    lines += ["", "Robustness: the same fit with the worst of the nine runs left out (8 points, 2 residual degrees of "
              "freedom). Where it moves L*, LR* or WD* a lot, the nine-point quadratic is being bent by that one "
              "run and the grid point is the safer summary.", "",
              "| tokenizer | data | dropped run (LR, WD, bpb) | L* (bpb) | LR* | WD* | fit rms | flag |",
              "|---|---|---|---|---|---|---|---|"]
    for f in table:
        d = f.get("drop")
        if not d:
            continue
        lines.append(f"| sp{f['vocab']} | {f['mult']:g}x | ({fmt_g(d.get('dropped_lr'))}, {fmt_g(d.get('dropped_wd'))}, "
                     f"{fmt(d.get('dropped'))}) | {fmt(d.get('opt'))} | {fmt_g(d.get('lr'))} | {fmt_g(d.get('wd'))} | "
                     f"{fmt(d.get('rms'), 5)} | {d.get('flag', '')} |")
    lines += ["", "![optimal bpb](optimal_bpb.png)", "", "![optimal hyperparameters](optimal_hparams.png)", ""]
    if scaling:
        lines += scaling_lines(scaling)
    if hs:
        lines += hparam_lines(hs)
    lines += [
              "## All runs (final val bits per byte; nats/token in parentheses)", ""]
    for vocab in tv.VOCABS:
        lines += [f"### sp{vocab}", "", "| data | LR | " + " | ".join(f"WD {w:g}" for w in tv.WDS) + " |",
                  "|---|---|" + "---|" * len(tv.WDS)]
        for mult in tv.MULTS:
            for lr in tv.LRS:
                cells = []
                for wd in tv.WDS:
                    r = next(r for r in rows if (r["vocab"], r["mult"], r["lr"], r["wd"]) == (vocab, mult, lr, wd))
                    cells.append(f"{fmt(r['bpb'])} ({fmt(r['loss'])})" if r["complete"] else
                                 f"running {r.get('progress', 0)}" if r.get("progress") else "—")
                lines.append(f"| {mult:g}x | {lr:g} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["![grids](grids.png)", "", "![best curves](best_curves.png)", "", "## Notes", "",
              "- Single seed per configuration; no repeat runs, so no error bars. A prior repeat of the default d8 "
              "run differed by ~1e-4 nats/token (lr-variations task); differences of that order are noise.",
              "- Per-module activation RMS in `norms.jsonl` pools padded positions too (sp1024/sp16384 batches carry "
              "padding); weight and gradient norms are unaffected.",
              "- The sp4096 1x, LR 3e-3, WD 0.1 run is the course default recipe on unchanged data. For reference, the "
              "lr-variations task trained the same model with linear decay at LR 3e-3 and WD 0.1 but longer warmup: "
              "2.9208 (10% warmup), 2.9170 (20%), 2.9283 (50%) nats/token."]
    lines += resume_lines(events)
    if len(commits) > 1:
        lines += ["", f"Runs span {len(commits)} commits: {', '.join(commits)}."]
    (out / "tokvocab_report.md").write_text("\n".join(lines) + "\n")
    print(out / "tokvocab_report.md")


if __name__ == "__main__":
    main()
