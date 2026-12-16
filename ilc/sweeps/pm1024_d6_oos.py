import argparse
import json
import pickle
import re
from pathlib import Path

from ilc.modal_pm import completed_runs, launch_grouped, pull_expt
from model_config import depth_model_config

EXPT = "pm1024-d6-oos"
TOKS = ("pm1024-it-ldata", "pm1024-it-s1only", "pm1024-simp-bg")
DEPTH = 6
VOCAB = 1024
CTX = 1024
BATCH = 64
EVAL_BATCH = 64
NUM_EVALS = 32
CKPT_FREQ = 5000
SEEDS = (1, 2, 3)

REGIMES = {
    "comp": dict(
        rows=600_000,
        epochs=1.0,
        grid=(
            (3e-3, 0.03),
            (3e-3, 0.1),
            (3e-3, 0.3),
            (3e-3, 1.0),
            (1e-3, 0.3),
            (1e-2, 0.1),
        ),
    ),
    "data": dict(
        rows=32_000,
        epochs=16.0,
        grid=(
            (1e-3, 3.0),
            (3e-3, 1.0),
            (3e-3, 3.0),
            (1e-2, 0.3),
            (1e-2, 1.0),
            (3e-2, 0.3),
        ),
    ),
}

LR_LADDER = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
WD_LADDER = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)

RUN_RE = re.compile(
    r"^(pm1024-[a-z0-9-]+)-d(\d+)-b(\d+)-(comp|data)-r(\d+)k-e(\d+)-lr([0-9.e-]+)-wd([0-9.e-]+)-s(\d+)$"
)


def ds_name(tok: str) -> str:
    return f"{tok}_ctx{CTX}"


def run_name(tok: str, regime: str, lr: float, wd: float, seed: int) -> str:
    spec = REGIMES[regime]
    rk = spec["rows"] // 1000
    ep = int(spec["epochs"])
    return f"{tok}-d{DEPTH}-b{BATCH}-{regime}-r{rk}k-e{ep}-lr{lr:g}-wd{wd:g}-s{seed}"


def make_item(tok: str, regime: str, lr: float, wd: float, seed: int) -> tuple[dict, str]:
    spec = REGIMES[regime]
    cfg = dict(depth_model_config(DEPTH, vocab_size=VOCAB, context_length=CTX).to_dict(), name=f"d{DEPTH}-{tok}")
    ov = dict(
        model_config=cfg,
        batch_size=BATCH,
        eval_batch_size=EVAL_BATCH,
        num_train_sequences=spec["rows"],
        num_epochs=float(spec["epochs"]),
        num_evals=NUM_EVALS,
        learning_rate=float(lr),
        weight_decay=float(wd),
        pad_token_id=0,
        num_micro_batches=1,
        torch_compile_mode="default",
        run_name=run_name(tok, regime, lr, wd, seed),
        model_seed=1000 + int(seed),
        batch_order_seed=int(seed),
        latest_checkpoint_frequency=CKPT_FREQ,
    )
    return ov, ds_name(tok)


def stage1_points(toks: tuple[str, ...] = TOKS) -> list[tuple[str, str, float, float, int]]:
    pts = []
    for tok in toks:
        for regime, spec in REGIMES.items():
            for lr, wd in spec["grid"]:
                pts.append((tok, regime, lr, wd, 1))
    return pts


def group_points(pts: list[tuple[str, str, float, float, int]], by_tok_only: bool = False, toks: tuple[str, ...] = TOKS) -> list[list[tuple[dict, str]]]:
    if by_tok_only:
        groups_t: dict[str, list[tuple[dict, str]]] = {}
        for tok, regime, lr, wd, seed in pts:
            groups_t.setdefault(tok, []).append(make_item(tok, regime, lr, wd, seed))
        return [groups_t[tok] for tok in toks if tok in groups_t]
    groups: dict[tuple[str, str], list[tuple[dict, str]]] = {}
    for tok, regime, lr, wd, seed in pts:
        groups.setdefault((tok, regime), []).append(make_item(tok, regime, lr, wd, seed))
    order = [(tok, reg) for reg in ("comp", "data") for tok in toks if (tok, reg) in groups]
    return [groups[k] for k in order]


def load_local_results(local_dir: str, toks: tuple[str, ...] = TOKS) -> dict[tuple[str, str, float, float, int], float]:
    root = Path(local_dir)
    out = {}
    for p in root.rglob("result.pkl"):
        m = RUN_RE.match(p.parent.name)
        if not m:
            continue
        tok, _, _, regime, _, _, lr_s, wd_s, seed_s = m.groups()
        if tok not in toks:
            continue
        obj = pickle.loads(p.read_bytes())
        bpb = obj.get("val_bpb")
        if bpb is not None:
            out[(tok, regime, float(lr_s), float(wd_s), int(seed_s))] = float(bpb)
    return out


def _idx(ladder: tuple[float, ...], val: float) -> int:
    return min(range(len(ladder)), key=lambda i: abs(ladder[i] - val))


def stage2_points(local_dir: str, speculate_seeds: bool = False, toks: tuple[str, ...] = TOKS) -> tuple[list[tuple[str, str, float, float, int]], list[dict]]:
    res = load_local_results(local_dir, toks=toks)
    pts = []
    summary = []
    seen = set(res.keys())
    for tok in toks:
        for regime in ("comp", "data"):
            cell = {(lr, wd): bpb for (t, r, lr, wd, s), bpb in res.items() if t == tok and r == regime and s == 1}
            if not cell:
                summary.append(dict(tok=tok, regime=regime, state="missing"))
                continue
            best_lr, best_wd = min(cell, key=cell.get)
            best_bpb = cell[(best_lr, best_wd)]
            i_lr = _idx(LR_LADDER, best_lr)
            i_wd = _idx(WD_LADDER, best_wd)
            added = []
            nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
            if regime == "data":
                nbrs.append((1, -1))
            for d_lr, d_wd in nbrs:
                j_lr, j_wd = i_lr + d_lr, i_wd + d_wd
                if not (0 <= j_lr < len(LR_LADDER) and 0 <= j_wd < len(WD_LADDER)):
                    continue
                nlr, nwd = LR_LADDER[j_lr], WD_LADDER[j_wd]
                if (nlr, nwd) not in cell:
                    prod_ratio = (nlr * nwd) / (best_lr * best_wd)
                    if 0.25 <= prod_ratio <= 4.0:
                        k = (tok, regime, nlr, nwd, 1)
                        if k not in seen:
                            pts.append(k)
                            added.append(k)
                            seen.add(k)
            if not added or speculate_seeds:
                for s in SEEDS[1:]:
                    k = (tok, regime, best_lr, best_wd, s)
                    if k not in seen:
                        pts.append(k)
                        added.append(k)
                        seen.add(k)
            summary.append(dict(
                tok=tok,
                regime=regime,
                n_s1=len(cell),
                best_lr=best_lr,
                best_wd=best_wd,
                best_bpb=round(best_bpb, 5),
                action="extend" if any(k[4] == 1 for k in added) else ("seeds" if added else "done"),
                n_add=len(added),
            ))
    return pts, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["list", "status", "launch-stage1", "pull", "plan-stage2", "launch-stage2"])
    p.add_argument("--gpu", default="A100-40GB")
    p.add_argument("--local-dir", default="")
    p.add_argument("--max-parallel", type=int, default=6)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-detach", action="store_true")
    p.add_argument("--speculate-seeds", action="store_true")
    p.add_argument("--toks", default="")
    args = p.parse_args()
    toks = tuple(t.strip() for t in args.toks.split(",") if t.strip()) if args.toks else TOKS

    if args.cmd == "list":
        pts = stage1_points(toks)
        groups = group_points(pts, toks=toks)
        print(f"expt={EXPT} total={len(pts)} groups={len(groups)}")
        for i, g in enumerate(groups):
            print(f"  group {i}: n={len(g)} ds={g[0][1]} first={g[0][0]['run_name']}")
    elif args.cmd == "status":
        done = sorted(completed_runs(EXPT))
        s1 = {run_name(*pt) for pt in stage1_points(toks)}
        by_group = {}
        for r in done:
            m = RUN_RE.match(r)
            if m:
                k = f"{m.group(1)}/{m.group(4)}"
                by_group[k] = by_group.get(k, 0) + 1
        print(json.dumps(dict(expt=EXPT, total_done=len(done), stage1_done=len(s1 & set(done)),
                              stage1_total=len(s1), by_group=by_group), indent=2))
    elif args.cmd == "launch-stage1":
        groups = group_points(stage1_points(toks), toks=toks)
        if args.dry_run:
            print(json.dumps(dict(expt=EXPT, gpu=args.gpu, groups=[len(g) for g in groups],
                                  total=sum(len(g) for g in groups)), indent=2))
            return
        out = launch_grouped(groups, EXPT, gpu=args.gpu, max_parallel=args.max_parallel, detach=not args.no_detach)
        print(json.dumps(out, indent=2), flush=True)
    elif args.cmd == "pull":
        if not args.local_dir:
            raise SystemExit("--local-dir required")
        pull_expt(EXPT, args.local_dir)
    elif args.cmd in ("plan-stage2", "launch-stage2"):
        if not args.local_dir:
            raise SystemExit("--local-dir required")
        pts, summary = stage2_points(args.local_dir, speculate_seeds=args.speculate_seeds, toks=toks)
        groups = group_points(pts, by_tok_only=False, toks=toks)
        print(json.dumps(dict(summary=summary, pending=len(pts), groups=[len(g) for g in groups]), indent=2), flush=True)
        if args.cmd == "launch-stage2" and not args.dry_run and groups:
            out = launch_grouped(groups, EXPT, gpu=args.gpu, max_parallel=args.max_parallel, detach=not args.no_detach)
            print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
