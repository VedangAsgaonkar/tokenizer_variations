import argparse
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

from ilc.sweeps import tokdepth as td
from ilc.sweeps import tokvocab as tv
from ilc.sweeps import tokvocab_report as tvr
from ilc.sweeps.tokvocab_report import (INK, SEQ, VOCAB_COLOR, X_RANGE, Y_RANGE, fit_cell, fmt, fmt_g, git,
                                        loglog_slope, place_end_labels, predict_power_law, read_jsonl,
                                        saturating_power_law, style, write_csv)
from model_config import LMConfig
from modeling import AutoregressiveLM

DEPTHS = td.DEPTHS + (8,)
REPO = Path(__file__).resolve().parents[2]


def param_counts(vocab, depth):
    model = AutoregressiveLM(LMConfig.from_dict(td.model_config(vocab, depth)))
    total = sum(p.numel() for p in model.parameters())
    emb = model.model.embed_tokens.weight.numel() + model.lm_head.weight.numel()
    return total, total - emb


def run_dir(vocab, depth, lr, wd):
    if depth == 8:
        return tv.runs_dir() / tv.name(vocab, td.MULT, lr, wd), tv.EXPT
    return td.runs_dir() / td.name(vocab, depth, lr, wd), td.EXPT


def load():
    rows = []
    for vocab in td.VOCABS:
        for depth in DEPTHS:
            for lr in td.LRS:
                for wd in td.WDS:
                    run, expt = run_dir(vocab, depth, lr, wd)
                    row = dict(name=run.name, expt=expt, vocab=vocab, depth=depth, lr=lr, wd=wd, run_dir=str(run),
                               complete=False)
                    path = run / "result.pkl"
                    if path.exists():
                        obj = pickle.loads(path.read_bytes())
                        row.update(complete=True, loss=obj["val_loss"], bpb=obj["val_bpb"], history=obj["history"],
                                   data=obj["data"], provenance=obj["provenance"], schedule=obj["schedule"])
                    rows.append(row)
    return rows


def fits(rows):
    table = []
    for vocab in td.VOCABS:
        root = tv.expand(tv.data_dir(vocab))
        val_offsets = np.load(root / "val" / "offsets.npy")
        val_bytes = int(np.load(root / "val" / "row_bytes.npy").astype(np.int64).sum())
        scale = (int(val_offsets[-1]) - (len(val_offsets) - 1)) / (val_bytes * math.log(2))
        for depth in DEPTHS:
            cell = [r for r in rows if r["vocab"] == vocab and r["depth"] == depth]
            f = fit_cell(cell, "bpb")
            f["drop"] = fit_cell(cell, "bpb", drop_worst=True)
            total, nonemb = param_counts(vocab, depth)
            f.update(vocab=vocab, depth=depth, total_params=total, nonemb_params=nonemb, scale=scale,
                     opt_loss=f["opt"] / scale if "opt" in f else None)
            if f["drop"]:
                f.update({f"{k}_drop": f["drop"].get(k) for k in ("opt", "lr", "wd", "rms", "flag")})
            table.append(f)
    return table


def flagged(f):
    flag = f.get("flag", "")
    return "outside" in flag or "no interior" in flag


def scaling(table, key, param_key):
    out = []
    for vocab in td.VOCABS:
        cells = [f for f in table if f["vocab"] == vocab and f.get(key) is not None]
        if len(cells) < 3:
            continue
        n = np.array([f[param_key] / 1e6 for f in cells])
        loss = np.array([f[key] for f in cells])
        slope, intercept = np.polyfit(np.log(n), np.log(loss), 1)
        pure = dict(alpha=-slope, amplitude=math.exp(intercept))
        pure["rms"] = float(np.sqrt(np.mean((pure["amplitude"] * n ** -pure["alpha"] - loss) ** 2)))
        local = [-(math.log(loss[k + 1]) - math.log(loss[k])) / (math.log(n[k + 1]) - math.log(n[k]))
                 for k in range(len(n) - 1)]
        try:
            sat = saturating_power_law(n, loss)
            sat["rms"] = float(np.sqrt(np.mean((predict_power_law(sat, n) - loss) ** 2)))
        except ValueError as e:
            sat = dict(error=str(e))
        loo = []
        for k in range(len(n)):
            keep = np.arange(len(n)) != k
            try:
                loo.append(saturating_power_law(n[keep], loss[keep])["offset"])
            except ValueError:
                loo.append(None)
        sat["leave_one_out_offsets"] = loo
        out.append(dict(vocab=vocab, key=key, param_key=param_key, n=n.tolist(), loss=loss.tolist(),
                        depths=[f["depth"] for f in cells], pure=pure, local=local, saturating=sat))
    return out


def hparam_scaling(table, param_key):
    out = []
    for vocab in td.VOCABS:
        for suffix, label in (("", "nine-run fit"), ("_drop", "worst-run-dropped fit")):
            cells = [f for f in table if f["vocab"] == vocab and f.get(f"lr{suffix}") is not None]
            if len(cells) < 3:
                continue
            n = np.array([f[param_key] / 1e6 for f in cells])
            vals = [dict(lr=f[f"lr{suffix}"], wd=f[f"wd{suffix}"], lrwd=f[f"lr{suffix}"] * f[f"wd{suffix}"])
                    for f in cells]
            out.append(dict(vocab=vocab, suffix=suffix, label=label, n=n.tolist(), depths=[f["depth"] for f in cells],
                            values=vals, fits={k: loglog_slope(n, np.array([v[k] for v in vals]))
                                               for k in ("lr", "wd", "lrwd")},
                            intervals=[{k: f.get(k) for k in ("log_lr_lo", "log_lr_hi", "log_wd_lo", "log_wd_hi",
                                                              "log_lrwd_lo", "log_lrwd_hi")} for f in cells]))
    return out


def plot_loss_scaling(sc_nonemb, sc_total, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=INK["surface"])
    for ax, sc, xlabel in ((axes[0], sc_nonemb, "non-embedding parameters (M)"),
                           (axes[1], sc_total, "total parameters incl. embedding and LM head (M)")):
        ends = []
        for s in sc:
            color = VOCAB_COLOR[s["vocab"]]
            n = np.array(s["n"])
            grid = np.linspace(n.min() * 0.85, n.max() * 1.08, 200)
            p, f = s["pure"], s["saturating"]
            ax.plot(grid, p["amplitude"] * grid ** -p["alpha"], color=color, linewidth=2,
                    label=f"sp{s['vocab']}: A·N^(−α), α={p['alpha']:.3f}")
            if "offset" in f:
                ax.plot(grid, predict_power_law(f, grid), color=color, linewidth=1.2, linestyle=(0, (4, 3)),
                        label=f"sp{s['vocab']}: E+A·N^(−α), E={f['offset']:.3f}, α={f['exponent']:.2f}")
            ax.plot(n, s["loss"], linestyle="none", marker="o", markersize=8, color=color,
                    markeredgecolor=INK["surface"], markeredgewidth=1.5)
            for x, y, d in zip(n, s["loss"], s["depths"]):
                if s["vocab"] == td.VOCABS[-1]:
                    ax.annotate(f"d{d}", (x, y), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=7,
                                color=INK["muted"])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("fitted optimal val bits per byte (1x data)")
        ax.legend(frameon=False, fontsize=7, labelcolor=INK["secondary"])
        style(ax)
    axes[0].set_title("L* vs non-embedding size (solid: pure power law; dashed: with floor)", fontsize=9)
    axes[1].set_title("L* vs total size", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "loss_vs_params.png", dpi=150)
    plt.close(fig)


def plot_hparams(hs, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), facecolor=INK["surface"])
    for ax, (key, name) in zip(axes, (("lr", "LR*"), ("wd", "WD*"), ("lrwd", "LR*·WD*"))):
        for s in (s for s in hs if s["suffix"] == ""):
            color = VOCAB_COLOR[s["vocab"]]
            n = np.array(s["n"])
            y = np.array([v[key] for v in s["values"]])
            lo = np.array([10 ** iv[f"log_{key}_lo"] if iv.get(f"log_{key}_lo") is not None else np.nan
                           for iv in s["intervals"]])
            hi = np.array([10 ** iv[f"log_{key}_hi"] if iv.get(f"log_{key}_hi") is not None else np.nan
                           for iv in s["intervals"]])
            offset = {1024: -0.35, 4096: 0.0, 16384: 0.35}[s["vocab"]]
            ax.errorbar(n + offset, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt="o",
                        color=color, markersize=7, capsize=3, linewidth=1.2, markeredgecolor=INK["surface"])
            f = s["fits"][key]
            grid = np.linspace(n.min() * 0.85, n.max() * 1.08, 200)
            ax.plot(grid, f["prefactor"] * grid ** f["exponent"], color=color, linewidth=2,
                    label=f"sp{s['vocab']}: exponent {f['exponent']:+.2f} ± {f['se']:.2f}")
        if key in ("lr", "wd"):
            for v in (td.LRS if key == "lr" else td.WDS):
                ax.axhline(v, color=INK["axis"], linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_title(f"{name} vs non-embedding size (nine-run fit, 16–84% bootstrap)", fontsize=9)
        ax.set_xlabel("non-embedding parameters (M)")
        ax.set_ylabel(name)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"])
        style(ax)
    fig.tight_layout()
    fig.savefig(out / "hparams_vs_params.png", dpi=150)
    plt.close(fig)


def plot_grids(rows, table, out):
    fig, axes = plt.subplots(len(td.VOCABS), len(DEPTHS), figsize=(16, 9.5), facecolor=INK["surface"])
    for i, vocab in enumerate(td.VOCABS):
        vals = [r["bpb"] for r in rows if r["vocab"] == vocab and r["complete"]]
        lo, hi = (min(vals), max(vals)) if vals else (0, 1)
        for j, depth in enumerate(DEPTHS):
            ax = axes[i][j]
            grid = np.full((len(td.WDS), len(td.LRS)), np.nan)
            for r in rows:
                if r["vocab"] == vocab and r["depth"] == depth and r["complete"]:
                    grid[td.WDS.index(r["wd"]), td.LRS.index(r["lr"])] = r["bpb"]
            ax.imshow(grid, cmap=SEQ.reversed(), vmin=lo, vmax=hi, origin="lower", aspect="auto")
            finite = grid[np.isfinite(grid)]
            for (a, b), v in np.ndenumerate(grid):
                if np.isfinite(v):
                    dark = (v - lo) / max(hi - lo, 1e-12) < 0.5
                    ax.text(b, a, f"{v:.4f}", ha="center", va="center", fontsize=7.5,
                            color="#ffffff" if dark else INK["primary"],
                            fontweight="bold" if v == finite.min() else "normal")
            f = next(f for f in table if f["vocab"] == vocab and f["depth"] == depth)
            if "log_lr" in f:
                px = (f["log_lr"] - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) * (len(td.LRS) - 1)
                py = (f["log_wd"] - Y_RANGE[0]) / (Y_RANGE[1] - Y_RANGE[0]) * (len(td.WDS) - 1)
                if -0.5 <= px <= len(td.LRS) - 0.5 and -0.5 <= py <= len(td.WDS) - 0.5:
                    ax.plot([px], [py], marker="x", markersize=9, color=VOCAB_COLOR[4096], markeredgewidth=2)
            ax.set_xticks(range(len(td.LRS)))
            ax.set_xticklabels([f"{v:g}" for v in td.LRS], fontsize=7)
            ax.set_yticks(range(len(td.WDS)))
            ax.set_yticklabels([f"{v:g}" for v in td.WDS], fontsize=7)
            ax.set_title(f"sp{vocab}, d{depth}", fontsize=9, color=INK["primary"])
            if i == len(td.VOCABS) - 1:
                ax.set_xlabel("LR", fontsize=8, color=INK["secondary"])
            if j == 0:
                ax.set_ylabel("WD", fontsize=8, color=INK["secondary"])
    fig.suptitle("Final val bits per byte at 1x data (bold = best; x = fitted optimum when inside); colour scale "
                 "shared within a row", fontsize=10, color=INK["primary"])
    fig.tight_layout()
    fig.savefig(out / "grids.png", dpi=150)
    plt.close(fig)


def attempts(rows):
    out = []
    for r in rows:
        logs = tv.expand(tv.ROOT) / r["expt"] / "slurm-logs"
        for e in read_jsonl(Path(r["run_dir"]) / "attempts.jsonl"):
            rid, jid = e.get("run_id", ""), e.get("job_id", "")
            out.append(dict(name=r["name"], expt=r["expt"], vocab=r["vocab"], depth=r["depth"], lr=r["lr"], wd=r["wd"],
                            event=e["event"], run_id=rid, job_id=jid, restart=e.get("restart"), node=e.get("node"),
                            gpu=e.get("gpu"), commit=e.get("commit"), elapsed=e.get("elapsed"),
                            val_loss=e.get("val_loss"), val_bpb=e.get("val_bpb"), error=e.get("error", ""),
                            time=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["time"])),
                            stdout_log=str(logs / f"{rid}_{jid}.out"), args_file=str(logs / f"{rid}.args.json"),
                            lock_file=str(logs / f"{rid}.pixi.lock"), run_dir=r["run_dir"]))
    return out


def commit_note(commits):
    if len(commits) < 2:
        return []
    ordered = sorted(commits, key=lambda c: int(git("show", "-s", "--format=%ct", c) or 0))
    changed = git("diff", "--name-only", ordered[0], ordered[-1]).split()
    training = [f for f in changed if not f.startswith(("ilc/sweeps/", "tests/"))]
    return ["", f"Runs span {len(ordered)} commits ({', '.join(c[:7] for c in ordered)}). Files that differ between "
            f"the first and last: {', '.join(f'`{f}`' for f in changed)}. Files outside sweep/report/test code that "
            f"differ: {', '.join(training) or 'none'}."]


def scaling_table(sc, label):
    lines = [f"| tokenizer | pure: α | pure: A (bpb at 1M params) | pure: fit rms | local slope d4→d5→d6→d7→d8 | "
             f"floor: E | floor: A | floor: α | floor: fit rms | E with each depth left out |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in sc:
        p, f = s["pure"], s["saturating"]
        floor = (f"{f['offset']:.4f} | {f['amplitude']:.4f} | {f['exponent']:.3f} | {f['rms']:.5f}" if "offset" in f
                 else f"— | — | — | {f.get('error', '')}")
        lines.append(f"| sp{s['vocab']} | {p['alpha']:.4f} | {p['amplitude']:.4f} | {p['rms']:.5f} | "
                     + ", ".join(f"{v:.4f}" for v in s["local"]) + f" | {floor} | "
                     + ", ".join(fmt(v, 3) for v in f["leave_one_out_offsets"]) + " |")
    return [f"**N = {label}**", ""] + lines + [""]


EXPONENTS = np.geomspace(0.01, 3.0, 300)


def joint_points(depth_table, data_table, key, param_key):
    out = {}
    for vocab in td.VOCABS:
        pts = []
        d1 = next(f["train_bytes"] for f in data_table if f["vocab"] == vocab and f["mult"] == td.MULT) / 1e9
        for f in depth_table:
            if f["vocab"] == vocab and f.get(key) is not None:
                pts.append((f[param_key] / 1e6, d1, f[key], f"d{f['depth']} 1x"))
        n8 = next(f[param_key] for f in depth_table if f["vocab"] == vocab and f["depth"] == 8) / 1e6
        for f in data_table:
            if f["vocab"] == vocab and f["mult"] != td.MULT and f.get(key) is not None:
                pts.append((n8, f["train_bytes"] / 1e9, f[key], f"d8 {f['mult']:g}x"))
        out[vocab] = pts
    return out


def additive_fit(n, d, loss):
    best = None
    pn = n[None, :] ** -EXPONENTS[:, None]
    pd = d[None, :] ** -EXPONENTS[:, None]
    for i, alpha in enumerate(EXPONENTS):
        design = np.stack([np.ones((len(EXPONENTS), len(n))), np.broadcast_to(pn[i], pd.shape), pd], -1)
        gram = np.einsum("bki,bkj->bij", design, design)
        rhs = np.einsum("bki,k->bi", design, loss)
        try:
            coef = np.linalg.solve(gram, rhs[..., None])[..., 0]
        except np.linalg.LinAlgError:
            continue
        ok = (coef[:, 0] >= 0) & (coef[:, 1] >= 0) & (coef[:, 2] >= 0) & (coef[:, 0] <= loss.min())
        if not ok.any():
            continue
        err = np.mean((np.einsum("bki,bi->bk", design, coef) - loss) ** 2, axis=1)
        err[~ok] = np.inf
        j = int(np.argmin(err))
        if best is None or err[j] < best[0]:
            best = (float(err[j]), dict(E=float(coef[j, 0]), A=float(coef[j, 1]), alpha=float(alpha),
                                        B=float(coef[j, 2]), beta=float(EXPONENTS[j])))
    if best is None:
        return None
    fit = best[1]
    fit["rms"] = math.sqrt(best[0])
    fit["at_exponent_bound"] = bool(min(fit["alpha"], fit["beta"]) <= EXPONENTS[0] * 1.01
                                    or max(fit["alpha"], fit["beta"]) >= EXPONENTS[-1] * 0.99)
    return fit


def additive_predict(fit, n, d):
    return fit["E"] + fit["A"] * np.asarray(n) ** -fit["alpha"] + fit["B"] * np.asarray(d) ** -fit["beta"]


def multiplicative_fit(n, d, loss):
    design = np.stack([np.ones_like(n), np.log(n), np.log(d)], 1)
    coef, *_ = np.linalg.lstsq(design, np.log(loss), rcond=None)
    fit = dict(C=float(math.exp(coef[0])), a=float(-coef[1]), b=float(-coef[2]))
    fit["rms"] = float(np.sqrt(np.mean((fit["C"] * n ** -fit["a"] * d ** -fit["b"] - loss) ** 2)))
    return fit


def joint_fits(points):
    out = []
    for vocab, pts in points.items():
        n, d, loss = (np.array([p[k] for p in pts]) for k in range(3))
        fit = additive_fit(n, d, loss)
        loo = []
        for k in range(len(pts)):
            keep = np.arange(len(pts)) != k
            f = additive_fit(n[keep], d[keep], loss[keep])
            loo.append(None if f is None else {key: f[key] for key in ("E", "alpha", "beta")})
        out.append(dict(vocab=vocab, points=[list(p) for p in pts], additive=fit, leave_one_out=loo,
                        multiplicative=multiplicative_fit(n, d, loss)))
    return out


def plot_joint(joint, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=INK["surface"])
    for j in joint:
        fit, color = j["additive"], VOCAB_COLOR[j["vocab"]]
        if fit is None:
            continue
        depth_pts = [p for p in j["points"] if p[3].endswith(" 1x")]
        data_pts = [p for p in j["points"] if p[3].startswith("d8")]
        d1 = depth_pts[0][1]
        n8 = data_pts[0][0]
        ns = np.linspace(min(p[0] for p in depth_pts) * 0.85, max(p[0] for p in depth_pts) * 1.08, 200)
        axes[0].plot(ns, additive_predict(fit, ns, d1), color=color, linewidth=2, label=f"sp{j['vocab']}")
        axes[0].plot([p[0] for p in depth_pts], [p[2] for p in depth_pts], "o", color=color, markersize=8,
                     markeredgecolor=INK["surface"], markeredgewidth=1.5)
        ds = np.linspace(min(p[1] for p in data_pts) * 0.9, max(p[1] for p in data_pts) * 1.05, 200)
        axes[1].plot(ds, additive_predict(fit, n8, ds), color=color, linewidth=2, label=f"sp{j['vocab']}")
        axes[1].plot([p[1] for p in data_pts], [p[2] for p in data_pts], "o", color=color, markersize=8,
                     markeredgecolor=INK["surface"], markeredgewidth=1.5)
    axes[0].set_xlabel("non-embedding parameters (M), at 1x data")
    axes[1].set_xlabel("training text (GB of UTF-8), at d8")
    for ax, title in zip(axes, ("Joint fit L = E + A·N^(−α) + B·D^(−β): slice at 1x data",
                                "Same joint fit: slice at d8")):
        ax.set_ylabel("fitted optimal val bits per byte")
        ax.set_title(title, fontsize=9)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK["secondary"])
        style(ax)
    fig.tight_layout()
    fig.savefig(out / "joint_fit.png", dpi=150)
    plt.close(fig)


def joint_lines(joint, joint_total):
    lines = ["## Joint fit in parameters and data", "",
             "Per tokenizer, eight cells: d4–d8 at 1x data (depth sweep) and d8 at 0.5x, 2x, 4x (data sweep), each the "
             "nine-run fitted optimum L* in bits per byte. N = millions of parameters, D = GB of training text "
             "(identical across tokenizers; counting D in tokens changes only B). Additive (Chinchilla) form "
             "L = E + A·N^(−α) + B·D^(−β): grid over (α, β) in [0.01, 3], least squares for (E, A, B) with E, A, B ≥ 0 "
             "and E ≤ min L; five parameters on eight points (3 residual degrees of freedom). The cells form an L "
             "(no cell varies N and D together), so additivity is assumed, not tested, and E trades off against α "
             "and β. Multiplicative form L = C·N^(−a)·D^(−b): least squares on log L.", ""]
    for label, rows in (("non-embedding parameters", joint), ("total parameters", joint_total)):
        lines += [f"**N = {label}**", "",
                  "| tokenizer | E | A | α | B | β | fit rms | leave-one-out range: E / α / β | "
                  "multiplicative: C, a, b | mult. fit rms |", "|---|---|---|---|---|---|---|---|---|---|"]
        for j in rows:
            f, m = j["additive"], j["multiplicative"]
            loo = [x for x in j["leave_one_out"] if x]
            rng = " / ".join(f"{min(x[k] for x in loo):.3g}–{max(x[k] for x in loo):.3g}" for k in ("E", "alpha", "beta")) \
                if loo else "—"
            add = (f"{f['E']:.4f} | {f['A']:.4f} | {f['alpha']:.3f} | {f['B']:.4f} | {f['beta']:.3f} | {f['rms']:.5f}"
                   + (" (exponent at grid bound)" if f["at_exponent_bound"] else "")) if f else "— | — | — | — | — | —"
            lines.append(f"| sp{j['vocab']} | {add} | {rng} | {m['C']:.4f}, {m['a']:.4f}, {m['b']:.4f} | "
                         f"{m['rms']:.5f} |")
        lines.append("")
    lines += ["![joint fit](joint_fit.png)", ""]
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
    events = attempts(rows)
    plot_grids(rows, table, out)
    sc_nonemb = scaling(table, "opt", "nonemb_params")
    sc_total = scaling(table, "opt", "total_params")
    hs = hparam_scaling(table, "nonemb_params")
    data_table = tvr.fits(tvr.load())
    joint = joint_fits(joint_points(table, data_table, "opt", "nonemb_params"))
    joint_total = joint_fits(joint_points(table, data_table, "opt", "total_params"))
    plot_joint(joint, out)
    (out / "joint_fit.json").write_text(json.dumps(dict(nonemb=joint, total=joint_total), indent=1) + "\n")
    if sc_nonemb:
        plot_loss_scaling(sc_nonemb, sc_total, out)
    if hs:
        plot_hparams(hs, out)
    (out / "scaling.json").write_text(json.dumps(dict(loss_nonemb=sc_nonemb, loss_total=sc_total, hparams=hs),
                                                 indent=1) + "\n")
    write_csv(out / "runs.csv", [dict(r, **{k: r.get("provenance", {}).get(k) for k in
                                           ("node", "gpu", "commit", "job_id", "run_id")}) for r in rows],
              ["name", "expt", "vocab", "depth", "lr", "wd", "complete", "loss", "bpb", "node", "gpu", "commit",
               "job_id", "run_id", "run_dir"])
    write_csv(out / "fits.csv", table, ["vocab", "depth", "nonemb_params", "total_params", "n", "opt", "opt_loss",
                                        "lr", "wd", "best", "best_lr", "best_wd", "rms", "flag", "opt_drop", "lr_drop",
                                        "wd_drop", "rms_drop", "flag_drop"])
    write_csv(out / "provenance.csv", events, list(events[0]) if events else ["name"])
    nodes = sorted({str(r["provenance"]["node"]).split(".")[0] for r in done})
    gpus = sorted({r["provenance"]["gpu"] for r in done})
    commits = sorted({r["provenance"]["commit"] for r in done})
    lines = [
        "# Tokenizer x model size at 1x data: d4–d8, LR x WD per cell",
        "",
        f"Generated by `ilc/sweeps/tokdepth_report.py` at {time.strftime('%Y-%m-%d %H:%M %Z')} on "
        f"{socket.gethostname().split('.')[0]} from commit `{git('rev-parse', '--short', 'HEAD')}`. Do not hand-edit; "
        f"rerun `pixi run python -m ilc.sweeps.tokdepth_report --out {args.out}`.",
        "",
        f"- Completed runs: {len(done)}/{len(rows)} (d4–d7 from `{td.EXPT}`, d8 = the 1x cells of `{tv.EXPT}`).",
        f"- Result objects: `{td.runs_dir()}/<run>/result.pkl` and `{tv.runs_dir()}/<run>/result.pkl`.",
        f"- Slurm logs: `{tv.expand(tv.ROOT) / td.EXPT / 'slurm-logs'}` and `{tv.expand(tv.ROOT) / tv.EXPT / 'slurm-logs'}`.",
        f"- Provenance: `provenance.csv` ({len(events)} attempt events); `runs.csv`; `fits.csv`; `scaling.json`.",
        f"- Nodes: {', '.join(nodes) or '—'}; GPUs: {', '.join(gpus) or '—'}; commits: "
        f"{', '.join(c[:7] for c in commits) or '—'}.",
        *commit_note(commits),
        "",
        "## Setup",
        "",
        "Same data, tokenizers, recipe, grid and fit as the data-scaling sweep, at 1x data (600,000 rows, 9,375 steps "
        "of 64 rows): course depth ladder dX = X layers, width 64X, X heads of 64, SwiGLU 3.5x, untied embeddings, "
        "LR {1e-3, 3e-3, 1e-2} x WD {0.1, 0.3, 1.0}, 1% warmup + linear decay, single seed. Loss is final val bits "
        "per byte on the same 1,000 rows of text; L* is the stationary point of a quadratic in (log10 LR, log10 WD) "
        "over the nine runs. Non-embedding parameters are the same for every tokenizer at a given depth; total "
        "parameters add 2 x vocab x width.",
        "",
        "## Fitted optima",
        "",
        "| tokenizer | depth | non-emb params | total params | runs | L* (bpb) | L* (nats/token) | LR* | WD* | "
        "best grid bpb (LR, WD) | fit rms | flag |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for f in table:
        lines.append(f"| sp{f['vocab']} | d{f['depth']} | {f['nonemb_params'] / 1e6:.2f}M | {f['total_params'] / 1e6:.2f}M | "
                     f"{f['n']}/9 | {fmt(f.get('opt'))} | {fmt(f.get('opt_loss'))} | {fmt_g(f.get('lr'))} | "
                     f"{fmt_g(f.get('wd'))} | {fmt(f.get('best'))} ({fmt_g(f.get('best_lr'))}, {fmt_g(f.get('best_wd'))}) | "
                     f"{fmt(f.get('rms'), 5)} | {f.get('flag', '')} |")
    lines += ["", "Robustness: the same fit with the worst of the nine runs left out.", "",
              "| tokenizer | depth | dropped run (LR, WD, bpb) | L* (bpb) | LR* | WD* | fit rms | flag |",
              "|---|---|---|---|---|---|---|---|"]
    for f in table:
        d = f.get("drop")
        if d:
            lines.append(f"| sp{f['vocab']} | d{f['depth']} | ({fmt_g(d.get('dropped_lr'))}, {fmt_g(d.get('dropped_wd'))}, "
                         f"{fmt(d.get('dropped'))}) | {fmt(d.get('opt'))} | {fmt_g(d.get('lr'))} | {fmt_g(d.get('wd'))} | "
                         f"{fmt(d.get('rms'), 5)} | {d.get('flag', '')} |")
    if sc_nonemb:
        lines += ["", "## Loss vs model size", "",
                  "Power laws in N (millions of parameters) on the nine-run L*: pure L* = A·N^(−α) by least squares on "
                  "log L* vs log N, and L* = E + A·N^(−α) with the course helper (five depths, three parameters). "
                  "Local slope = −Δlog L*/Δlog N between neighbouring depths.", ""]
        lines += scaling_table(sc_nonemb, "non-embedding parameters (same for every tokenizer at a given depth)")
        lines += scaling_table(sc_total, "total parameters (embedding + LM head included)")
        lines += ["![loss vs params](loss_vs_params.png)", ""]
    if hs:
        lines += ["## Optimal LR and WD vs model size", "",
                  "X* = c·N^k with N = non-embedding parameters (M), least squares on log10 X* vs log10 N over the "
                  "depths; ± is the regression standard error.", "",
                  "| tokenizer | fit | LR* exponent | WD* exponent | LR*·WD* exponent | LR* (d4→d8) | WD* (d4→d8) |",
                  "|---|---|---|---|---|---|---|"]
        for s in hs:
            f = s["fits"]
            lines.append(f"| sp{s['vocab']} | {s['label']} | {f['lr']['exponent']:+.3f} ± {f['lr']['se']:.3f} | "
                         f"{f['wd']['exponent']:+.3f} ± {f['wd']['se']:.3f} | "
                         f"{f['lrwd']['exponent']:+.3f} ± {f['lrwd']['se']:.3f} | "
                         + ", ".join(f"{v['lr']:.2e}" for v in s["values"]) + " | "
                         + ", ".join(f"{v['wd']:.3f}" for v in s["values"]) + " |")
        lines += ["", "![hyperparameters vs params](hparams_vs_params.png)", ""]
    lines += joint_lines(joint, joint_total)
    lines += ["## All runs (final val bits per byte; nats/token in parentheses)", ""]
    for vocab in td.VOCABS:
        lines += [f"### sp{vocab}", "", "| depth | LR | " + " | ".join(f"WD {w:g}" for w in td.WDS) + " |",
                  "|---|---|" + "---|" * len(td.WDS)]
        for depth in DEPTHS:
            for lr in td.LRS:
                cells = []
                for wd in td.WDS:
                    r = next(r for r in rows if (r["vocab"], r["depth"], r["lr"], r["wd"]) == (vocab, depth, lr, wd))
                    cells.append(f"{fmt(r['bpb'])} ({fmt(r['loss'])})" if r["complete"] else "—")
                lines.append(f"| d{depth} | {lr:g} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["![grids](grids.png)", "", "## Notes", "",
              "- Single seed per configuration; no error bars from repeats.",
              "- The d8 row reuses the data-scaling sweep's 1x runs (same recipe, data and grid).",
              "- Model size changes total parameters differently per tokenizer (embedding + LM head = 2 x vocab x "
              "width), so the non-embedding and total-parameter fits answer different questions."]
    (out / "tokdepth_report.md").write_text("\n".join(lines) + "\n")
    print(out / "tokdepth_report.md")


if __name__ == "__main__":
    main()
