import argparse
import json
import pickle
import re
from pathlib import Path

from ilc.modal_pm import completed_runs, launch_grouped, pull_expt
from model_config import depth_model_config

EXPT = "pm1024-data-d4d8"
TOKS = ("pm1024-bpe", "pm1024-it-s1only", "pm1024-jbg-2e5")
DEPTHS = (4, 5, 6, 7, 8)
EPOCHS = (4, 16, 32)
VOCAB = 1024
CTX = 1024
ROWS = 50_176
BATCH = 64
EVAL_BATCH = 64
NUM_EVALS = 20
CKPT_FREQ = 50_000
SEED = 1

GRIDS = {
    ("lo", 4): ((1e-3, 1.0), (3e-3, 0.3), (3e-3, 1.0), (1e-2, 0.1), (1e-2, 0.3), (3e-2, 0.1)),
    ("hi", 4): ((1e-3, 0.3), (1e-3, 1.0), (3e-3, 0.1), (3e-3, 0.3), (3e-3, 1.0), (1e-2, 0.3)),
    ("lo", 16): ((3e-3, 0.3), (3e-3, 1.0), (3e-3, 3.0), (1e-2, 0.3), (1e-2, 1.0), (3e-2, 0.3)),
    ("hi", 16): ((1e-3, 3.0), (3e-3, 0.3), (3e-3, 1.0), (3e-3, 3.0), (1e-2, 0.3), (1e-2, 1.0)),
    ("lo", 32): ((3e-3, 1.0), (3e-3, 3.0), (1e-2, 0.3), (1e-2, 1.0), (1e-2, 3.0), (3e-2, 0.3)),
    ("hi", 32): ((1e-3, 3.0), (3e-3, 1.0), (3e-3, 3.0), (1e-2, 0.3), (1e-2, 1.0), (1e-2, 3.0)),
}

LR_LADDER = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
WD_LADDER = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)

RUN_RE = re.compile(
    r"^(pm1024-[a-z0-9-]+)-d(\d+)-b(\d+)-data-r50k-e(\d+)-lr([0-9.e-]+)-wd([0-9.e-]+)-s(\d+)$"
)


def ds_name(tok: str) -> str:
    return f"{tok}_ctx{CTX}"


def run_name(tok: str, depth: int, ep: int, lr: float, wd: float, seed: int = SEED) -> str:
    return f"{tok}-d{depth}-b{BATCH}-data-r50k-e{ep}-lr{lr:g}-wd{wd:g}-s{seed}"


def make_item(tok: str, depth: int, ep: int, lr: float, wd: float, seed: int = SEED) -> tuple[dict, str]:
    cfg = dict(depth_model_config(depth, vocab_size=VOCAB, context_length=CTX).to_dict(), name=f"d{depth}-{tok}")
    ov = dict(
        model_config=cfg,
        batch_size=BATCH,
        eval_batch_size=EVAL_BATCH,
        num_train_sequences=ROWS,
        num_epochs=float(ep),
        num_evals=NUM_EVALS,
        learning_rate=float(lr),
        weight_decay=float(wd),
        pad_token_id=0,
        num_micro_batches=1,
        torch_compile_mode="default",
        run_name=run_name(tok, depth, ep, lr, wd, seed),
        model_seed=1000 + int(seed),
        batch_order_seed=int(seed),
        latest_checkpoint_frequency=CKPT_FREQ,
    )
    return ov, ds_name(tok)


def grid_for(depth: int, ep: int) -> tuple[tuple[float, float], ...]:
    tier = "lo" if depth <= 6 else "hi"
    return GRIDS[(tier, ep)]


def base_points(depths: tuple[int, ...], epochs: tuple[int, ...] = EPOCHS, toks: tuple[str, ...] = TOKS):
    pts = []
    for d in depths:
        for t in toks:
            for ep in epochs:
                for lr, wd in grid_for(d, ep):
                    pts.append((t, d, ep, lr, wd, SEED))
    return pts


def group_points(pts: list[tuple[str, int, int, float, float, int]], split_e32_from_depth: int = 6):
    buckets: dict[tuple[int, str, str], list[tuple[dict, str]]] = {}
    for t, d, ep, lr, wd, seed in pts:
        part = "e32" if (d >= split_e32_from_depth and ep == 32) else "main"
        buckets.setdefault((d, t, part), []).append(make_item(t, d, ep, lr, wd, seed))
    order = sorted(buckets.keys(), key=lambda k: (-k[0], 0 if k[2] == "e32" else 1, TOKS.index(k[1]) if k[1] in TOKS else 99))
    return [buckets[k] for k in order]


def load_local_results(local_dir: str):
    root = Path(local_dir)
    out = {}
    for p in root.rglob("result.pkl"):
        m = RUN_RE.match(p.parent.name)
        if not m:
            continue
        tok, d_s, _, ep_s, lr_s, wd_s, seed_s = m.groups()
        if tok not in TOKS:
            continue
        obj = pickle.loads(p.read_bytes())
        bpb = obj.get("val_bpb")
        if bpb is not None:
            out[(tok, int(d_s), int(ep_s), float(lr_s), float(wd_s), int(seed_s))] = float(bpb)
    return out


def _idx(ladder: tuple[float, ...], val: float) -> int:
    return min(range(len(ladder)), key=lambda i: abs(ladder[i] - val))


def edge_points(local_dir: str, depths: tuple[int, ...], epochs: tuple[int, ...] = EPOCHS):
    res = load_local_results(local_dir)
    pts = []
    summary = []
    seen = set(res.keys())
    for d in depths:
        for tok in TOKS:
            for ep in epochs:
                cell = {(lr, wd): bpb for (t, dd, e, lr, wd, s), bpb in res.items()
                        if t == tok and dd == d and e == ep and s == SEED}
                if not cell:
                    summary.append(dict(depth=d, tok=tok, ep=ep, state="missing"))
                    continue
                best_lr, best_wd = min(cell, key=cell.get)
                best_bpb = cell[(best_lr, best_wd)]
                i_lr, i_wd = _idx(LR_LADDER, best_lr), _idx(WD_LADDER, best_wd)
                added = []
                for d_lr, d_wd in ((-1, 0), (1, 0), (0, -1), (0, 1), (1, -1), (-1, 1)):
                    j_lr, j_wd = i_lr + d_lr, i_wd + d_wd
                    if not (0 <= j_lr < len(LR_LADDER) and 0 <= j_wd < len(WD_LADDER)):
                        continue
                    nlr, nwd = LR_LADDER[j_lr], WD_LADDER[j_wd]
                    if (nlr, nwd) not in cell:
                        ratio = (nlr * nwd) / (best_lr * best_wd)
                        if 0.25 <= ratio <= 4.0:
                            k = (tok, d, ep, nlr, nwd, SEED)
                            if k not in seen:
                                pts.append(k)
                                added.append(k)
                                seen.add(k)
                summary.append(dict(
                    depth=d, tok=tok, ep=ep, n_done=len(cell),
                    best_lr=best_lr, best_wd=best_wd, best_bpb=round(best_bpb, 5),
                    action="extend" if added else "interior", n_add=len(added),
                ))
    return pts, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["list", "status", "launch", "pull", "plan-edges", "launch-edges"])
    p.add_argument("--depths", default="4,5,6,7,8")
    p.add_argument("--epochs", default="4,16,32")
    p.add_argument("--gpu", default="A100-40GB")
    p.add_argument("--max-parallel", type=int, default=10)
    p.add_argument("--local-dir", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-detach", action="store_true")
    args = p.parse_args()

    depths = tuple(int(x) for x in args.depths.split(",") if x.strip())
    epochs = tuple(int(x) for x in args.epochs.split(",") if x.strip())

    if args.cmd == "list":
        pts = base_points(depths, epochs)
        groups = group_points(pts)
        print(f"expt={EXPT} depths={depths} epochs={epochs} total={len(pts)} groups={len(groups)}")
        for i, g in enumerate(groups):
            print(f"  group {i:2d}: n={len(g):2d} ds={g[0][1]:26s} first={g[0][0]['run_name']}")
    elif args.cmd == "status":
        done = sorted(completed_runs(EXPT))
        target = {run_name(*pt) for pt in base_points(depths, epochs)}
        by_de = {}
        for r in done:
            m = RUN_RE.match(r)
            if m:
                k = f"d{m.group(2)}/e{m.group(4)}"
                by_de[k] = by_de.get(k, 0) + 1
        print(json.dumps(dict(expt=EXPT, total_done=len(done), base_done=len(target & set(done)),
                              base_total=len(target), by_depth_ep=dict(sorted(by_de.items()))), indent=2))
    elif args.cmd == "launch":
        pts = base_points(depths, epochs)
        groups = group_points(pts)
        if args.dry_run:
            print(json.dumps(dict(expt=EXPT, depths=depths, epochs=epochs, gpu=args.gpu,
                                  groups=[len(g) for g in groups], total=len(pts)), indent=2))
            return
        out = launch_grouped(groups, EXPT, gpu=args.gpu, max_parallel=args.max_parallel, detach=not args.no_detach)
        print(json.dumps(out, indent=2), flush=True)
    elif args.cmd == "pull":
        if not args.local_dir:
            raise SystemExit("--local-dir required")
        pull_expt(EXPT, args.local_dir)
    elif args.cmd in ("plan-edges", "launch-edges"):
        if not args.local_dir:
            raise SystemExit("--local-dir required")
        pts, summary = edge_points(args.local_dir, depths, epochs)
        groups = group_points(pts, split_e32_from_depth=99)
        print(json.dumps(dict(summary=summary, pending=len(pts), groups=[len(g) for g in groups]), indent=2), flush=True)
        if args.cmd == "launch-edges" and not args.dry_run and groups:
            out = launch_grouped(groups, EXPT, gpu=args.gpu, max_parallel=args.max_parallel, detach=not args.no_detach)
            print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
