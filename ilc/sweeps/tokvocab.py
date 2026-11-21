import argparse
import itertools
import json
from pathlib import Path

from ilc import queue as q
from ilc.submit import (A100_HOLD8, A100_IL, A100_LO, BASE, CPU_RAMBO, DS42, ROOT, TOKENIZERS, data_dir,
                        run_args, submit_target, submit_worker)
from model_config import depth_model_config

EXPT = "tokvocab-d8-lrwd"
VOCABS = (1024, 4096, 16384)
MULTS = (0.5, 1, 2, 4)
LRS = (1e-3, 3e-3, 1e-2)
WDS = (0.1, 0.3, 1.0)
BASE_ROWS = 600_000
BATCH = 64
TRAIN_ROWS = 4 * BASE_ROWS
COST = {1024: 1.6, 4096: 1.0, 16384: 1.25}
NORMS_EVERY = 100
QUEUE = f"{ROOT}/{EXPT}/queue"
MODELS = {v: f"{TOKENIZERS}/fineweb_{v}_bpe.model" for v in VOCABS}


def expand(path):
    return Path(path.replace("~", str(Path.home()), 1))


def rows(mult):
    return int(BASE_ROWS * mult) // BATCH * BATCH


def name(vocab, mult, lr, wd):
    return f"sp{vocab}-x{mult:g}-lr{lr:g}-wd{wd:g}"


def context(vocab):
    return max(json.loads((expand(data_dir(vocab)) / split / "metadata.json").read_text())["seq_len"]
               for split in ("train", "val"))


def model_config(vocab):
    config = depth_model_config(8, vocab_size=vocab, context_length=context(vocab)).to_dict()
    return dict(config, name=f"d8-sp{vocab}")


def overrides(vocab, mult, lr, wd):
    return dict(model_config=model_config(vocab), learning_rate=lr, weight_decay=wd, num_train_sequences=rows(mult),
                pad_token_id=0, num_micro_batches=1, torch_compile_mode="default",
                run_name=name(vocab, mult, lr, wd))


def points():
    grid = list(itertools.product(VOCABS, MULTS, LRS, WDS))
    return sorted(grid, key=lambda p: (-p[1] * COST[p[0]], p[0], p[2], p[3]))


def runs_dir():
    return expand(ROOT) / EXPT / "runs"


def last_line(path):
    if not path.exists():
        return None
    lines = path.read_text().splitlines()
    return json.loads(lines[-1]) if lines else None


def status():
    counts = {}
    for p in points():
        run = runs_dir() / name(*p)
        last = last_line(run / "evals.jsonl")
        attempt = last_line(run / "attempts.jsonl")
        state = "done" if (run / "result.pkl").exists() else (attempt or {}).get("event", "none")
        counts[state] = counts.get(state, 0) + 1
        step = f"{last['step']}/{last['total_steps']} val {last['val_loss']:.4f}" if last else "-"
        print(f"{name(*p):32s} {state:8s} {step}")
    print(counts)


def build_args():
    return dict(base_dir=BASE, out_root=f"{ROOT}/data", models={str(v): m for v, m in MODELS.items()},
                source_model=MODELS[4096], train_rows=TRAIN_ROWS, data_seed=42, workers=30, chunk=10_000,
                check_prefix_dir=DS42)


def smoke_args(steps):
    return dict(out_root=f"{ROOT}/{EXPT}/smoke", vocab_args={str(v): run_args(EXPT, overrides(v, 1, 3e-3, 0.1),
                                                                              NORMS_EVERY, data_dir(v))
                                                             for v in VOCABS}, steps=steps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["list", "status", "build", "build-dry", "smoke", "smoke-dry", "enqueue",
                                           "workers", "workers-dry"])
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--priority", type=int, default=1000)
    parser.add_argument("--hold", default="")
    parser.add_argument("--il", type=int, default=0)
    parser.add_argument("--lo", type=int, default=0)
    parser.add_argument("--lo-start", type=int, default=0)
    parser.add_argument("--idle-secs", type=int, default=600)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--smoke-il", action="store_true")
    args = parser.parse_args()
    chosen = [p for p in points() if args.only is None or name(*p) in args.only]
    if args.action == "list":
        for p in chosen:
            print(name(*p), "rows", rows(p[1]), "steps", rows(p[1]) // BATCH, "cost", p[1] * COST[p[0]])
    elif args.action == "status":
        status()
    elif args.action in ("build", "build-dry"):
        job = submit_target(EXPT, "retokenize", "ilc.retokenize:run", build_args(), CPU_RAMBO,
                            dry_run=args.action == "build-dry")
        if job is not None:
            print("retokenize", job.id, job.run_id, job.log, flush=True)
    elif args.action in ("smoke", "smoke-dry"):
        job = submit_target(EXPT, "smoke", "ilc.smoke:run", smoke_args(args.steps), A100_IL if args.smoke_il else A100_LO,
                            dry_run=args.action == "smoke-dry")
        if job is not None:
            print("smoke", job.id, job.run_id, job.log, flush=True)
    elif args.action == "enqueue":
        for k, p in enumerate(points()):
            if p in chosen:
                added = q.enqueue(QUEUE, args.priority + k, name(*p), "ilc.native:execute",
                                  run_args(EXPT, overrides(*p), NORMS_EVERY, data_dir(p[0])))
                print(name(*p), "enqueued" if added else "already queued", flush=True)
    else:
        dry = args.action == "workers-dry"
        shapes = [(f"il{k}", A100_IL, None) for k in range(args.il)] + \
            [(f"lo{k}", A100_LO, None) for k in range(args.lo_start, args.lo_start + args.lo)]
        if args.hold:
            shapes.insert(0, ("hold", A100_HOLD8, args.hold))
        for label, card, inside in shapes:
            job = submit_worker(EXPT, card, label=label, inside=inside, idle_secs=args.idle_secs, dry_run=dry)
            if job is not None:
                print(f"worker-{label}", job.id, job.run_id, job.log, flush=True)


if __name__ == "__main__":
    main()
