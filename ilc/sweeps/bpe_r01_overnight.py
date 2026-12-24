import argparse
import dataclasses
import json
import sys
from pathlib import Path

from ilc import queue as q
from ilc.submit import A100_IL, ROOT, data_dir, run_args, submit_worker
from ilc.sweeps import tokepoch as te
from ilc.sweeps import tokvocab as tv
from model_config import depth_model_config

EXPT = "bpe-r01-overnight"
QUEUE = f"{ROOT}/{EXPT}/queue"
BATCH = 64
EVAL_BATCH = 64
NUM_EVALS = 20
NORMS_EVERY = 100
DATA_ROWS = 30_000
UNIQUE_ROWS = 600_000
DEPTHS = (4, 6, 8)
EPOCH_REGIMES = (4, 16, 32)
DEPTH_COST = {4: 1.0, 6: 2.1, 8: 3.9}
SCALE_COST = {1024: 1.5, 4096: 1.15, 16384: 1.2}

SP_BEST = {
    (1024, 4, 4): (3e-3, 1.0),
    (1024, 4, 16): (3e-3, 1.0),
    (1024, 4, 32): (1e-2, 0.3),
    (1024, 6, 4): (3e-3, 1.0),
    (1024, 6, 16): (3e-3, 1.0),
    (1024, 6, 32): (1e-2, 1.0),
    (1024, 8, 4): (1e-3, 3.0),
    (1024, 8, 16): (3e-3, 3.0),
    (1024, 8, 32): (3e-3, 3.0),
    (4096, 4, 4): (3e-3, 1.0),
    (4096, 4, 16): (1e-2, 0.3),
    (4096, 4, 32): (3e-3, 1.0),
    (4096, 6, 4): (3e-3, 1.0),
    (4096, 6, 16): (3e-3, 1.0),
    (4096, 6, 32): (3e-2, 0.3),
    (4096, 8, 4): (3e-3, 1.0),
    (4096, 8, 16): (3e-3, 3.0),
    (4096, 8, 32): (3e-3, 3.0),
    (16384, 4, 4): (3e-3, 1.0),
    (16384, 4, 16): (3e-3, 1.0),
    (16384, 4, 32): (3e-2, 0.3),
    (16384, 6, 4): (3e-3, 1.0),
    (16384, 6, 16): (1e-2, 1.0),
    (16384, 6, 32): (3e-2, 0.3),
    (16384, 8, 4): (3e-3, 1.0),
    (16384, 8, 16): (1e-2, 1.0),
    (16384, 8, 32): (3e-2, 0.3),
    (1024, 4, 1): (3e-3, 0.3),
    (1024, 6, 1): (3e-3, 0.3),
    (1024, 8, 1): (3e-3, 0.3),
    (4096, 4, 1): (3e-3, 0.3),
    (4096, 6, 1): (3e-3, 0.3),
    (4096, 8, 1): (3e-3, 0.3),
    (16384, 4, 1): (3e-3, 0.3),
    (16384, 6, 1): (3e-3, 0.3),
    (16384, 8, 1): (3e-3, 0.3),
}

DEFAULT_SUITE = (
    ("sp4096-bpe-r01-D1p8e6-5m", 1024),
    ("sp4096-bpe-r01-D3e7-5m", 4096),
    ("sp4096-bpe-r01-D2p7e8-5m", 16384),
    ("sp4096-aic-BPE-D3p2e5-5m", 1024),
    ("sp4096-aic-BPE-D5p3e6-5m", 4096),
    ("sp4096-aic-BPE-D3p4e7-5m", 16384),
)


def ds_name(tok: str, epochs: int) -> str:
    return f"{tok}_r600k" if epochs == 1 else f"{tok}_r30k"


def rows(epochs: int) -> int:
    return UNIQUE_ROWS if epochs == 1 else DATA_ROWS


def regime_tag(epochs: int) -> str:
    return "x1-e1" if epochs == 1 else f"x0.05-e{epochs}"


def run_name(tok: str, depth: int, epochs: int, lr: float, wd: float) -> str:
    return f"{tok}-d{depth}-b{BATCH}-{regime_tag(epochs)}-lr{lr:g}-wd{wd:g}"


def ds_meta(ds: str) -> tuple[int, int]:
    root = tv.expand(data_dir(ds))
    tr = json.loads((root / "train/metadata.json").read_text())
    va = json.loads((root / "val/metadata.json").read_text())
    return int(tr["vocab_size"]), max(int(tr["seq_len"]), int(va["seq_len"]))


def make_overrides(tok: str, scale: int, depth: int, epochs: int) -> tuple[dict, str]:
    ds = ds_name(tok, epochs)
    vocab, ctx = ds_meta(ds)
    lr, wd = SP_BEST[(scale, depth, epochs)]
    mb = 2 if (depth >= 8 and ctx > 2176) else 1
    cfg = dict(depth_model_config(depth, vocab_size=vocab, context_length=ctx).to_dict(), name=f"d{depth}-{tok}")
    ov = dict(
        model_config=cfg,
        batch_size=BATCH,
        eval_batch_size=EVAL_BATCH,
        num_train_sequences=rows(epochs),
        num_epochs=float(epochs),
        num_evals=NUM_EVALS,
        learning_rate=float(lr),
        weight_decay=float(wd),
        pad_token_id=0,
        num_micro_batches=mb,
        torch_compile_mode="default",
        run_name=run_name(tok, depth, epochs, lr, wd),
        latest_checkpoint_frequency=2000,
    )
    return ov, ds


def build_points(suite: list[tuple[str, int]], stage: str):
    eps = EPOCH_REGIMES if stage == "epoch" else ((1,) if stage == "comp1x" else (EPOCH_REGIMES + (1,)))
    pts = [(tok, sc, d, ep) for tok, sc in suite for d in DEPTHS for ep in eps]
    return sorted(
        pts,
        key=lambda p: (
            0 if p[3] != 1 else 1,
            -(rows(p[3]) // BATCH * p[3]) * DEPTH_COST[p[2]] * SCALE_COST[p[1]],
            p[0],
            p[2],
            p[3],
        ),
    )


def parse_suite(spec: str) -> list[tuple[str, int]]:
    if not spec:
        return list(DEFAULT_SUITE)
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        tok, sc = item.split(":")
        out.append((tok.strip(), int(sc)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["list", "status", "enqueue", "workers", "workers-dry"])
    p.add_argument("--stage", choices=["epoch", "comp1x", "all"], default="all")
    p.add_argument("--suite", default="")
    p.add_argument("--priority", type=int, default=1000)
    p.add_argument("--ilc-hold", default="")
    p.add_argument("--idle-secs", type=int, default=1800)
    args = p.parse_args()

    suite = parse_suite(args.suite)
    pts = build_points(suite, args.stage)

    if args.action == "list":
        for tok, sc, d, ep in pts:
            lr, wd = SP_BEST[(sc, d, ep)]
            ds = ds_name(tok, ep)
            exists = (tv.expand(data_dir(ds)) / "train/metadata.json").exists()
            print(f"{run_name(tok, d, ep, lr, wd):62s} ds={ds:34s} ready={exists}")
    elif args.action == "status":
        rdir = te.runs_dir(EXPT)
        counts = {}
        for tok, sc, d, ep in pts:
            lr, wd = SP_BEST[(sc, d, ep)]
            rn = run_name(tok, d, ep, lr, wd)
            run = rdir / rn
            last = tv.last_line(run / "evals.jsonl")
            att = tv.last_line(run / "attempts.jsonl")
            st = "done" if (run / "result.pkl").exists() else (att or {}).get("event", "none")
            counts[st] = counts.get(st, 0) + 1
            step = f"{last['step']}/{last['total_steps']} val {last['val_loss']:.4f}" if last else "-"
            print(f"{rn:62s} {st:8s} {step}")
        print(counts)
    elif args.action == "enqueue":
        for idx, (tok, sc, d, ep) in enumerate(pts):
            prio = (args.priority if ep != 1 else max(args.priority, 2000)) + idx
            ov, ds = make_overrides(tok, sc, d, ep)
            added = q.enqueue(QUEUE, prio, ov["run_name"], "ilc.native:execute",
                              run_args(EXPT, ov, NORMS_EVERY, data_dir(ds)))
            print(f"{prio:04d} {ov['run_name']:62s} {'enqueued' if added else 'already'}", flush=True)
    else:
        if not args.ilc_hold:
            raise SystemExit("--ilc-hold required")
        card = dataclasses.replace(A100_IL, gpus="a100:8", ntasks=8, cpus_per_task=12)
        job = submit_worker(
            EXPT, card, label=f"hold{args.ilc_hold}", inside=args.ilc_hold,
            idle_secs=args.idle_secs, dry_run=(args.action == "workers-dry"),
        )
        if job is not None:
            print(f"worker-hold{args.ilc_hold}", job.id, job.run_id, job.log, flush=True)


if __name__ == "__main__":
    main()
