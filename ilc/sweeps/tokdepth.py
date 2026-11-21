import argparse
import itertools

from ilc import queue as q
from ilc.submit import A100_HOLD8, A100_IL, A100_LO, ROOT, data_dir, run_args, submit_worker
from ilc.sweeps import tokvocab as tv
from model_config import depth_model_config

EXPT = "tokdepth-1x-lrwd"
VOCABS = tv.VOCABS
DEPTHS = (4, 5, 6, 7)
LRS = tv.LRS
WDS = tv.WDS
MULT = 1
NORMS_EVERY = 100
QUEUE = f"{ROOT}/{EXPT}/queue"
TOKENS_PER_ROW = {1024: 1550, 4096: 1024, 16384: 960}


def name(vocab, depth, lr, wd):
    return f"sp{vocab}-d{depth}-lr{lr:g}-wd{wd:g}"


def model_config(vocab, depth):
    config = depth_model_config(depth, vocab_size=vocab, context_length=tv.context(vocab)).to_dict()
    return dict(config, name=f"d{depth}-sp{vocab}")


def overrides(vocab, depth, lr, wd):
    return dict(model_config=model_config(vocab, depth), learning_rate=lr, weight_decay=wd,
                num_train_sequences=tv.rows(MULT), pad_token_id=0, num_micro_batches=1,
                torch_compile_mode="default", run_name=name(vocab, depth, lr, wd))


def cost(vocab, depth):
    width = 64 * depth
    return TOKENS_PER_ROW[vocab] * (6 * (59392 * depth ** 3 + vocab * width) + 384 * TOKENS_PER_ROW[vocab] * depth ** 2)


def points():
    grid = list(itertools.product(VOCABS, DEPTHS, LRS, WDS))
    return sorted(grid, key=lambda p: (-cost(p[0], p[1]), p[0], p[2], p[3]))


def runs_dir():
    return tv.expand(ROOT) / EXPT / "runs"


def status():
    counts = {}
    for p in points():
        run = runs_dir() / name(*p)
        last = tv.last_line(run / "evals.jsonl")
        attempt = tv.last_line(run / "attempts.jsonl")
        state = "done" if (run / "result.pkl").exists() else (attempt or {}).get("event", "none")
        counts[state] = counts.get(state, 0) + 1
        step = f"{last['step']}/{last['total_steps']} val {last['val_loss']:.4f}" if last else "-"
        print(f"{name(*p):32s} {state:8s} {step}")
    print(counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["list", "status", "enqueue", "workers", "workers-dry"])
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--priority", type=int, default=1000)
    parser.add_argument("--hold", default="")
    parser.add_argument("--il", type=int, default=0)
    parser.add_argument("--lo", type=int, default=0)
    parser.add_argument("--lo-start", type=int, default=0)
    parser.add_argument("--idle-secs", type=int, default=600)
    args = parser.parse_args()
    chosen = [p for p in points() if args.only is None or name(*p) in args.only]
    if args.action == "list":
        for p in chosen:
            print(name(*p), "params", depth_model_config(p[1], vocab_size=p[0]).hidden_size, f"cost {cost(p[0], p[1]):.3g}")
    elif args.action == "status":
        status()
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
