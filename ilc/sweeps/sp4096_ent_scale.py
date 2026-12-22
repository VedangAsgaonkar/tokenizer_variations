import argparse
import json
import re
from pathlib import Path

from ilc.modal_pm import completed_runs, launch_batch, launch_grouped, pull_expt
from model_config import depth_model_config

EXPT = "sp4096-ent-d8"
TOKS = (
    "sp4096-bpe-h2-0p30-5m",
    "sp4096-bpe-h01-0p12-5m",
    "sp4096-bpe-h0-0p18-5m",
)
VOCAB = 4096
BATCH = 64
EVAL_BATCH = 64
NUM_EVALS = 20
CKPT_FREQ = 50_000
LOCAL_DATA_ROOT = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206/data/sp4096_ent")

REGIMES = {
    "comp1x": dict(rows=600_000, epochs=1.0),
    "e32": dict(rows=30_000, epochs=32.0),
    "e16": dict(rows=30_000, epochs=16.0),
    "e4": dict(rows=30_000, epochs=4.0),
}

GRIDS = {
    "e32": ((3e-3, 1.0), (1e-3, 10.0), (3e-3, 3.0), (1e-2, 1.0), (3e-3, 10.0)),
    "e32_center": ((3e-3, 3.0),),
    "comp1x": ((3e-3, 0.1), (1e-3, 1.0), (3e-3, 0.3), (1e-2, 0.1), (3e-3, 1.0)),
    "e16": ((3e-3, 1.0), (1e-3, 10.0), (3e-3, 3.0), (1e-2, 1.0), (3e-3, 10.0)),
}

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


def build_points(toks: list[str], mode: str):
    regime = "e32" if mode in ("e32", "e32_center") else mode
    pts = []
    for t in toks:
        for lr, wd in GRIDS[mode]:
            pts.append((t, 8, regime, lr, wd))
    return pts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["list", "status", "smoke", "launch", "pull"])
    p.add_argument("--mode", default="e32_center", choices=list(GRIDS.keys()))
    p.add_argument("--toks", default=",".join(TOKS))
    p.add_argument("--gpu", default="A100-40GB")
    p.add_argument("--max-parallel", type=int, default=6)
    p.add_argument("--mb", type=int, default=2)
    p.add_argument("--mb-map", default="")
    p.add_argument("--chunk", type=int, default=2)
    p.add_argument("--smoke-steps", type=int, default=20)
    p.add_argument("--smoke-tok", default="sp4096-bpe-h0-0p18-5m")
    p.add_argument("--local-dir", default="")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    toks = [x.strip() for x in args.toks.split(",") if x.strip()]
    mb_by_tok = {t: args.mb for t in toks}
    if args.mb_map:
        for kv in args.mb_map.split(","):
            k, v = kv.split("=")
            mb_by_tok[k.strip()] = int(v.strip())

    pts = build_points(toks, args.mode)
    items = [make_item(t, d, reg, lr, wd, num_micro_batches=mb_by_tok[t]) for t, d, reg, lr, wd in pts]

    if args.cmd == "list":
        print(f"expt={EXPT} mode={args.mode} total={len(items)}")
        for ov, ds in items:
            print(f"  {ov['run_name']:56s} ds={ds:30s} ctx={ov['model_config']['context_length']} mb={ov['num_micro_batches']}")
    elif args.cmd == "status":
        done = sorted(completed_runs(EXPT))
        target = {ov["run_name"] for ov, _ in items}
        by_tr = {}
        for r in done:
            m = RUN_RE.match(r)
            if m:
                k = f"{m.group(1)}/d{m.group(2)}/{m.group(4)}"
                by_tr[k] = by_tr.get(k, 0) + 1
        print(json.dumps(dict(expt=EXPT, mode=args.mode, total_done=len(done), target_done=len(target & set(done)),
                              target_total=len(target), by_cell=dict(sorted(by_tr.items())), done=done), indent=2))
    elif args.cmd == "smoke":
        sm = [make_item(args.smoke_tok, 8, "e32", 3e-3, 3.0, num_micro_batches=mb_by_tok.get(args.smoke_tok, args.mb), stop_at_step=args.smoke_steps)]
        out = launch_batch(sm, f"{EXPT}-smoke", gpu=args.gpu, max_parallel=1, detach=False)
        print(json.dumps(out, indent=2), flush=True)
    elif args.cmd == "launch":
        if args.mode == "e32_center":
            if args.dry_run:
                print(json.dumps(dict(expt=EXPT, mode=args.mode, gpu=args.gpu, runs=[ov["run_name"] for ov, _ in items]), indent=2))
                return
            out = launch_batch(items, EXPT, gpu=args.gpu, max_parallel=args.max_parallel, detach=True)
            print(json.dumps(out, indent=2), flush=True)
        else:
            groups = []
            by_tok = {}
            for ov, ds in items:
                by_tok.setdefault(ds, []).append((ov, ds))
            for ds, sub in by_tok.items():
                for i in range(0, len(sub), args.chunk):
                    groups.append(sub[i:i + args.chunk])
            if args.dry_run:
                print(json.dumps(dict(expt=EXPT, mode=args.mode, gpu=args.gpu, groups=[[ov["run_name"] for ov, _ in g] for g in groups]), indent=2))
                return
            out = launch_grouped(groups, EXPT, gpu=args.gpu, max_parallel=args.max_parallel, detach=True)
            print(json.dumps(out, indent=2), flush=True)
    elif args.cmd == "pull":
        if not args.local_dir:
            raise SystemExit("--local-dir required")
        pull_expt(EXPT, args.local_dir)


if __name__ == "__main__":
    main()
