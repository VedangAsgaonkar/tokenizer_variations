import argparse
import json
import pickle
import re
from pathlib import Path

from ilc.modal_pm import completed_runs, launch_batch, launch_grouped, pull_expt
from model_config import depth_model_config

EXPT = "sp4096-it-d8-probe"
EXPT_STAGE2 = "sp4096-it-stage2"
TOKS = (
    "sp4096-s1only-5m",
    "sp4096-s1sp5e7-5m",
    "sp4096-s1sp1e6-5m",
)
STAGE2_TOKS = (
    "sp4096-s1only-5m",
    "sp4096-s1sp1e6-5m",
)
VOCAB = 4096
BATCH = 64
EVAL_BATCH = 64
NUM_EVALS = 20
CKPT_FREQ = 50_000
LOCAL_DATA_ROOT = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206/data/sp4096_it")

REGIMES = {
    "comp1x": dict(rows=600_000, epochs=1.0),
    "e32": dict(rows=30_000, epochs=32.0),
    "e16": dict(rows=30_000, epochs=16.0),
    "e4": dict(rows=30_000, epochs=4.0),
}

GRIDS = {
    (4, "comp1x"): ((3e-3, 0.1), (1e-3, 1.0), (3e-3, 0.3), (1e-2, 0.1), (3e-3, 1.0)),
    (6, "comp1x"): ((3e-3, 0.1), (1e-3, 1.0), (3e-3, 0.3), (1e-2, 0.1), (3e-3, 1.0)),
    (8, "comp1x"): ((3e-3, 0.1), (1e-3, 1.0), (3e-3, 0.3), (1e-2, 0.1), (3e-3, 1.0)),
    (4, "e4"): ((3e-3, 0.3), (1e-3, 3.0), (3e-3, 1.0), (1e-2, 0.3), (3e-3, 3.0)),
    (6, "e4"): ((3e-3, 0.3), (1e-3, 3.0), (3e-3, 1.0), (1e-2, 0.3), (3e-3, 3.0)),
    (8, "e4"): ((3e-3, 0.3), (3e-4, 10.0), (1e-3, 3.0), (3e-3, 1.0), (1e-2, 0.3), (3e-3, 3.0)),
    (4, "e16"): ((3e-3, 0.3), (1e-3, 3.0), (3e-3, 1.0), (1e-2, 0.3), (3e-2, 0.1), (3e-3, 3.0)),
    (6, "e16"): ((3e-3, 0.3), (1e-3, 3.0), (3e-3, 1.0), (1e-2, 0.3), (3e-3, 3.0)),
    (8, "e16"): ((3e-3, 1.0), (1e-3, 10.0), (3e-3, 3.0), (1e-2, 1.0), (3e-3, 10.0)),
    (4, "e32"): ((3e-3, 0.3), (1e-3, 3.0), (3e-3, 1.0), (1e-2, 0.3), (3e-2, 0.1), (3e-3, 3.0)),
    (6, "e32"): ((3e-3, 1.0), (3e-3, 3.0), (1e-2, 1.0), (3e-2, 0.3), (1e-1, 0.1), (3e-3, 10.0)),
    (8, "e32"): ((3e-3, 1.0), (1e-3, 10.0), (3e-3, 3.0), (1e-2, 1.0), (3e-3, 10.0)),
}

STAGE2_CELLS = (
    (4, "comp1x"), (6, "comp1x"),
    (4, "e32"), (6, "e32"),
    (4, "e16"), (6, "e16"), (8, "e16"),
    (4, "e4"), (6, "e4"), (8, "e4"),
)

RUN_RE = re.compile(
    r"^(sp4096-[a-z0-9-]+)-d(\d+)-b(\d+)-(comp1x|e\d+)-lr([0-9.e-]+)-wd([0-9.e-]+)$"
)


def ds_name(tok: str) -> str:
    return f"{tok}_r600k"


def context_for(tok: str) -> int:
    root = LOCAL_DATA_ROOT / ds_name(tok)
    return max(json.loads((root / sp / "metadata.json").read_text())["seq_len"] for sp in ("train", "val"))


def run_name(tok: str, depth: int, regime: str, lr: float, wd: float) -> str:
    return f"{tok}-d{depth}-b{BATCH}-{regime}-lr{lr:g}-wd{wd:g}"


def make_item(
    tok: str, depth: int, regime: str, lr: float, wd: float,
    num_micro_batches: int = 2, stop_at_step: int | None = None,
) -> tuple[dict, str]:
    ctx = context_for(tok)
    cfg = dict(depth_model_config(depth, vocab_size=VOCAB, context_length=ctx).to_dict(), name=f"d{depth}-{tok}")
    reg = REGIMES[regime]
    ov = dict(
        model_config=cfg,
        batch_size=BATCH,
        eval_batch_size=EVAL_BATCH,
        num_train_sequences=reg["rows"],
        num_epochs=reg["epochs"],
        num_evals=2 if stop_at_step else NUM_EVALS,
        learning_rate=float(lr),
        weight_decay=float(wd),
        pad_token_id=0,
        num_micro_batches=int(num_micro_batches),
        torch_compile_mode="default",
        run_name=run_name(tok, depth, regime, lr, wd) + (f"-smoke{stop_at_step}-mb{num_micro_batches}" if stop_at_step else ""),
        latest_checkpoint_frequency=CKPT_FREQ,
    )
    if stop_at_step is not None:
        ov["stop_at_step"] = int(stop_at_step)
    return ov, ds_name(tok)


def stage1_points(toks: tuple[str, ...] = TOKS, regimes: tuple[str, ...] = ("e32", "comp1x")):
    pts = []
    for reg in regimes:
        for t in toks:
            for lr, wd in GRIDS[(8, reg)]:
                pts.append((t, 8, reg, lr, wd))
    return pts


def stage2_points(toks: tuple[str, ...] = STAGE2_TOKS):
    pts = []
    for d, reg in STAGE2_CELLS:
        for t in toks:
            for lr, wd in GRIDS[(d, reg)]:
                pts.append((t, d, reg, lr, wd))
    return pts


def est_minutes(tok: str, depth: int, regime: str) -> float:
    base_d8 = {
        ("sp4096-s1only-5m", "comp1x"): 21.3,
        ("sp4096-s1only-5m", "e32"): 38.2,
        ("sp4096-s1only-5m", "e16"): 19.1,
        ("sp4096-s1only-5m", "e4"): 4.8,
        ("sp4096-s1sp1e6-5m", "comp1x"): 30.3,
        ("sp4096-s1sp1e6-5m", "e32"): 54.2,
        ("sp4096-s1sp1e6-5m", "e16"): 27.1,
        ("sp4096-s1sp1e6-5m", "e4"): 6.8,
    }
    scale = {4: 0.32, 5: 0.44, 6: 0.58, 7: 0.78, 8: 1.00}[depth]
    return base_d8.get((tok, regime), 30.0) * scale


def stage2_mb(tok: str, depth: int, default_mb: int, mb_s1only: int) -> int:
    if depth <= 6:
        return 1
    if tok == "sp4096-s1only-5m" and mb_s1only > 0:
        return mb_s1only
    return default_mb


def group_stage2(pts, default_mb: int, mb_s1only: int, target_min: float = 125.0):
    buckets = {}
    for t, d, reg, lr, wd in pts:
        mb = stage2_mb(t, d, default_mb, mb_s1only)
        buckets.setdefault((t, d), []).append((est_minutes(t, d, reg), make_item(t, d, reg, lr, wd, num_micro_batches=mb)))
    groups = []
    for key in sorted(buckets.keys(), key=lambda k: (-k[1], STAGE2_TOKS.index(k[0]) if k[0] in STAGE2_TOKS else 99)):
        entries = sorted(buckets[key], key=lambda x: -x[0])
        tot = sum(x[0] for x in entries)
        k_bins = max(1, round(tot / target_min))
        bins = [[] for _ in range(k_bins)]
        loads = [0.0] * k_bins
        for w, item in entries:
            j = min(range(k_bins), key=lambda idx: loads[idx])
            bins[j].append(item)
            loads[j] += w
        for b, ld in sorted(zip(bins, loads), key=lambda x: -x[1]):
            if b:
                groups.append((ld, b))
    groups.sort(key=lambda x: -x[0])
    return [g for _, g in groups], [ld for ld, _ in groups]


def group_points(pts, mb_map: dict[str, int], e32_chunk: int = 0):
    buckets = {}
    for t, d, reg, lr, wd in pts:
        buckets.setdefault((reg, d, t), []).append(make_item(t, d, reg, lr, wd, num_micro_batches=mb_map.get(t, 2)))
    order = sorted(buckets.keys(), key=lambda k: (0 if k[0] == "e32" else 1, -k[1], TOKS.index(k[2]) if k[2] in TOKS else 99))
    groups = []
    for k in order:
        items = buckets[k]
        if k[0] == "e32" and e32_chunk > 0 and len(items) > e32_chunk:
            for i in range(0, len(items), e32_chunk):
                groups.append(items[i:i + e32_chunk])
        else:
            groups.append(items)
    return groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["list", "status", "smoke", "launch", "pull"])
    p.add_argument("--stage", type=int, default=1, choices=[1, 2])
    p.add_argument("--gpu", default="A100-40GB")
    p.add_argument("--max-parallel", type=int, default=10)
    p.add_argument("--mb", type=int, default=2)
    p.add_argument("--mb-s1only", type=int, default=1)
    p.add_argument("--e32-chunk", type=int, default=3)
    p.add_argument("--target-min", type=float, default=130.0)
    p.add_argument("--smoke-steps", type=int, default=30)
    p.add_argument("--smoke-tok", default="sp4096-s1sp1e6-5m")
    p.add_argument("--local-dir", default="")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    mb_map = {t: args.mb for t in TOKS}
    if args.mb_s1only > 0:
        mb_map["sp4096-s1only-5m"] = args.mb_s1only

    expt = EXPT if args.stage == 1 else EXPT_STAGE2
    if args.stage == 1:
        pts = stage1_points()
        groups = group_points(pts, mb_map, e32_chunk=args.e32_chunk)
        loads = [0.0] * len(groups)
    else:
        pts = stage2_points()
        groups, loads = group_stage2(pts, args.mb, args.mb_s1only, target_min=args.target_min)

    if args.cmd == "list":
        print(f"expt={expt} stage={args.stage} total={len(pts)} groups={len(groups)} est_gpu_h={sum(loads)/60:.2f}")
        for i, (g, ld) in enumerate(zip(groups, loads)):
            print(f"  group {i:2d}: n={len(g):2d} est={ld:5.1f}m ds={g[0][1]:26s} d={g[0][0]['model_config']['num_hidden_layers']} ctx={g[0][0]['model_config']['context_length']} mb={g[0][0]['num_micro_batches']} first={g[0][0]['run_name']}")
    elif args.cmd == "status":
        done = sorted(completed_runs(expt))
        target = {run_name(*pt) for pt in pts}
        by_tr = {}
        for r in done:
            m = RUN_RE.match(r)
            if m:
                k = f"{m.group(1)}/d{m.group(2)}/{m.group(4)}"
                by_tr[k] = by_tr.get(k, 0) + 1
        print(json.dumps(dict(expt=expt, stage=args.stage, total_done=len(done), target_done=len(target & set(done)),
                              target_total=len(target), by_cell=dict(sorted(by_tr.items()))), indent=2))
    elif args.cmd == "smoke":
        items = [
            make_item(args.smoke_tok, 8, "comp1x", 3e-3, 0.3, num_micro_batches=args.mb, stop_at_step=args.smoke_steps),
        ]
        out = launch_batch(items, f"{EXPT}-smoke", gpu=args.gpu, max_parallel=1, detach=False)
        print(json.dumps(out, indent=2), flush=True)
    elif args.cmd == "launch":
        if args.dry_run:
            print(json.dumps(dict(expt=expt, stage=args.stage, gpu=args.gpu, groups=[len(g) for g in groups],
                                  est_min=[round(x, 1) for x in loads], total=len(pts)), indent=2))
            return
        out = launch_grouped(groups, expt, gpu=args.gpu, max_parallel=args.max_parallel, detach=True)
        print(json.dumps(out, indent=2), flush=True)
    elif args.cmd == "pull":
        if not args.local_dir:
            raise SystemExit("--local-dir required")
        pull_expt(expt, args.local_dir)


if __name__ == "__main__":
    main()
