import argparse
import dataclasses
import itertools

from ilc import queue as q
from ilc.submit import A100_IL, A100_LO, ROOT, data_dir, run_args, submit_worker
from ilc.sweeps import tokdepth as td
from ilc.sweeps import tokvocab as tv

EXPT = "tokfill-lrwd"
VOCABS = tv.VOCABS
DEPTHS = (4, 6)
MULTS = (0.5, 2, 4)
LRS = tv.LRS
WD_HIGH = (0.1, 0.3, 1.0)
WD_LOW = (0.03, 0.1, 0.3)
WD_THRESHOLD = 0.13
NORMS_EVERY = 100
QUEUE = f"{ROOT}/{EXPT}/queue"
A100_INTERACTIVE = dataclasses.replace(A100_IL, qos="il-interactive", time="12:00:00")
PREDICTED_WD = {
    (1024, 4, 0.5): 0.147, (1024, 4, 2): 0.081, (1024, 4, 4): 0.061,
    (1024, 6, 0.5): 0.229, (1024, 6, 2): 0.127, (1024, 6, 4): 0.095,
    (4096, 4, 0.5): 0.159, (4096, 4, 2): 0.101, (4096, 4, 4): 0.081,
    (4096, 6, 0.5): 0.197, (4096, 6, 2): 0.125, (4096, 6, 4): 0.100,
    (16384, 4, 0.5): 0.113, (16384, 4, 2): 0.074, (16384, 4, 4): 0.060,
    (16384, 6, 0.5): 0.173, (16384, 6, 2): 0.114, (16384, 6, 4): 0.092,
}
MINUTES_AT_1X = {(1024, 4): 9.8, (1024, 6): 19.0, (4096, 4): 5.8, (4096, 6): 11.9, (16384, 4): 9.1, (16384, 6): 15.4}


def wd_window(vocab, depth, mult):
    return WD_LOW if PREDICTED_WD[(vocab, depth, mult)] < WD_THRESHOLD else WD_HIGH


def name(vocab, depth, mult, lr, wd):
    return f"sp{vocab}-d{depth}-x{mult:g}-lr{lr:g}-wd{wd:g}"


def overrides(vocab, depth, mult, lr, wd):
    return dict(model_config=td.model_config(vocab, depth), learning_rate=lr, weight_decay=wd,
                num_train_sequences=tv.rows(mult), pad_token_id=0, num_micro_batches=1,
                torch_compile_mode="default", run_name=name(vocab, depth, mult, lr, wd))


def points():
    grid = [(v, d, m, lr, wd) for v, d, m in itertools.product(VOCABS, DEPTHS, MULTS)
            for lr in LRS for wd in wd_window(v, d, m)]
    return sorted(grid, key=lambda p: (-MINUTES_AT_1X[(p[0], p[1])] * p[2], p[0], p[1], p[3], p[4]))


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
        print(f"{name(*p):36s} {state:8s} {step}")
    print(counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["list", "status", "enqueue", "workers", "workers-dry"])
    parser.add_argument("--priority", type=int, default=1000)
    parser.add_argument("--il", type=int, default=0)
    parser.add_argument("--interactive", type=int, default=0)
    parser.add_argument("--lo", type=int, default=0)
    parser.add_argument("--lo-start", type=int, default=0)
    parser.add_argument("--idle-secs", type=int, default=600)
    args = parser.parse_args()
    if args.action == "list":
        for p in points():
            print(name(*p), "minutes", round(MINUTES_AT_1X[(p[0], p[1])] * p[2], 1))
    elif args.action == "status":
        status()
    elif args.action == "enqueue":
        for k, p in enumerate(points()):
            added = q.enqueue(QUEUE, args.priority + k, name(*p), "ilc.native:execute",
                              run_args(EXPT, overrides(*p), NORMS_EVERY, data_dir(p[0])))
            print(name(*p), "enqueued" if added else "already queued", flush=True)
    else:
        dry = args.action == "workers-dry"
        shapes = [(f"il{k}", A100_IL) for k in range(args.il)] + \
            [(f"int{k}", A100_INTERACTIVE) for k in range(args.interactive)] + \
            [(f"lo{k}", A100_LO) for k in range(args.lo_start, args.lo_start + args.lo)]
        for label, card in shapes:
            job = submit_worker(EXPT, card, label=label, idle_secs=args.idle_secs, dry_run=dry)
            if job is not None:
                print(f"worker-{label}", job.id, job.run_id, job.log, flush=True)


if __name__ == "__main__":
    main()
