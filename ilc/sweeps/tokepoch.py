import argparse
import dataclasses
import itertools
import sys

from ilc import queue as q
from ilc.submit import (A100_IL, A100_LO, MARLOWE, MARLOWE_1GPU, MARLOWE_8GPU, ROOT, data_dir, run_args, submit_target,
                        submit_worker)
from ilc.sweeps import tokdepth as td
from ilc.sweeps import tokvocab as tv

EXPT = "tokepoch-d8-b16-x0.05"
VOCABS = tv.VOCABS
DEPTH = 8
BATCH = 16
ROWS = 30_000
EPOCHS = (1, 4, 16)
LRS = (3e-4, 1e-3, 3e-3, 1e-2)
WDS = (0.1, 0.3, 1.0, 3.0, 10.0)
NORMS_EVERY = 100
QUEUE = f"{ROOT}/{EXPT}/queue"
A100_INTERACTIVE = dataclasses.replace(A100_IL, qos="il-interactive", time="12:00:00")
STEP_COST = {1024: 1.5, 4096: 1.0, 16384: 1.2}
PROBE = (4096, 1, 1e-3, 0.3)


def packed(resources, k):
    return dataclasses.replace(resources, ntasks=k, cpus_per_task=max(1, 14 // k))


def name(vocab, epochs, lr, wd, depth=DEPTH, batch=BATCH):
    return f"sp{vocab}-d{depth}-b{batch}-x0.05-e{epochs}-lr{lr:g}-wd{wd:g}"


def overrides(vocab, epochs, lr, wd, depth=DEPTH, batch=BATCH, **extra):
    return dict(dict(model_config=td.model_config(vocab, depth), batch_size=batch, num_train_sequences=ROWS,
                     num_epochs=float(epochs), learning_rate=lr, weight_decay=wd, pad_token_id=0, num_micro_batches=1,
                     torch_compile_mode="default", run_name=name(vocab, epochs, lr, wd, depth, batch)), **extra)


def steps(p):
    return ROWS // (p[5] if len(p) > 5 else BATCH) * p[1]


def points():
    grid = list(itertools.product(VOCABS, EPOCHS, LRS, WDS))
    return sorted(grid, key=lambda p: (-p[1] * STEP_COST[p[0]], p[0], p[2], p[3]))


def runs_dir(expt=EXPT):
    return tv.expand(ROOT) / expt / "runs"


def status(m):
    counts = {}
    for p in m.points():
        run = runs_dir(m.EXPT) / getattr(m, 'name', name)(*p)
        last = tv.last_line(run / "evals.jsonl")
        attempt = tv.last_line(run / "attempts.jsonl")
        state = "done" if (run / "result.pkl").exists() else (attempt or {}).get("event", "none")
        counts[state] = counts.get(state, 0) + 1
        step = f"{last['step']}/{last['total_steps']} val {last['val_loss']:.4f}" if last else "-"
        print(f"{getattr(m, 'name', name)(*p):44s} {state:8s} {step}")
    print(counts)


def probe_args(m, n_steps, ks, depth=None, compile_mode="default"):
    p = list(m.PROBE)
    if depth is not None:
        p[4] = depth
    tag = f"d{p[4]}-{compile_mode}"
    return dict(out_root=f"{ROOT}/{m.EXPT}/probe/{tag}", data_dir=data_dir(p[0]), norms_every=NORMS_EVERY,
                steps=n_steps, ks=list(ks), overrides=overrides(*p, torch_compile_mode=compile_mode))


def cli(m):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["list", "status", "enqueue", "workers", "workers-dry", "probe", "probe-dry",
                                           "marlowe-split", "marlowe-workers", "marlowe-workers-dry"])
    parser.add_argument("--priority", type=int, default=1000)
    parser.add_argument("--il", type=int, default=0)
    parser.add_argument("--interactive", type=int, default=0)
    parser.add_argument("--lo", type=int, default=0)
    parser.add_argument("--lo-start", type=int, default=0)
    parser.add_argument("--il-start", type=int, default=0)
    parser.add_argument("--pack", type=int, default=1)
    parser.add_argument("--idle-secs", type=int, default=600)
    parser.add_argument("--probe-steps", type=int, default=940)
    parser.add_argument("--probe-qos", choices=["il", "il-interactive", "il-lo"], default="il")
    parser.add_argument("--probe-ks", nargs="*", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--probe-depth", type=int, default=None)
    parser.add_argument("--probe-compile", default="default")
    parser.add_argument("--holds", nargs="*", default=[])
    parser.add_argument("--epochs", nargs="*", type=int, default=[1, 4])
    parser.add_argument("--kind", choices=["1gpu", "batch8"], default="1gpu")
    parser.add_argument("--ilc-hold", default="")
    args = parser.parse_args()
    expt = m.EXPT
    if args.action == "list":
        for p in m.points():
            print(getattr(m, "name", name)(*p), "steps", getattr(m, "steps", steps)(p))
    elif args.action == "status":
        status(m)
    elif args.action == "enqueue":
        for k, p in enumerate(m.points()):
            nm, ov = getattr(m, "name", name), getattr(m, "overrides", overrides)
            added = q.enqueue(m.QUEUE, args.priority + k, nm(*p), "ilc.native:execute",
                              run_args(expt, ov(*p, **getattr(m, "EXTRA", {})), NORMS_EVERY, data_dir(p[0])))
            print(nm(*p), "enqueued" if added else "already queued", flush=True)
    elif args.action == "marlowe-split":
        queue = tv.expand(m.QUEUE)
        (queue / "marlowe").mkdir(exist_ok=True)
        moved = 0
        for path in sorted((queue / "pending").glob("*.json")):
            if any(f"-e{e}-" in path.name for e in args.epochs):
                path.rename(queue / "marlowe" / path.name)
                moved += 1
        print("moved to marlowe", moved)
    elif args.action in ("marlowe-workers", "marlowe-workers-dry"):
        k = args.pack
        if args.kind == "batch8":
            card = dataclasses.replace(MARLOWE_8GPU, ntasks=8 * k, cpus_per_task=max(1, 14 // k))
        else:
            card = packed(MARLOWE_1GPU, k) if k > 1 else MARLOWE_1GPU
        for hold in args.holds:
            job = submit_worker(expt, card, label=f"m{hold}", inside=hold, idle_secs=120,
                                dry_run=args.action == "marlowe-workers-dry", cluster=MARLOWE,
                                setup=("pixi install",) if card.ranks > 1 else ())
            if job is not None:
                print(f"worker-m{hold}", job.id, job.run_id, job.log, flush=True)
    elif args.action in ("probe", "probe-dry"):
        card = {"il": A100_IL, "il-interactive": A100_INTERACTIVE, "il-lo": A100_LO}[args.probe_qos]
        pa = probe_args(m, args.probe_steps, args.probe_ks, args.probe_depth, args.probe_compile)
        label = pa["out_root"].rsplit("/", 1)[-1]
        job = submit_target(expt, f"pack-probe-{label}", "ilc.pack_probe:run", pa, packed(card, 1),
                            dry_run=args.action == "probe-dry")
        if job is not None:
            print("probe", job.id, job.run_id, job.log, flush=True)
    else:
        dry = args.action == "workers-dry"
        k = args.pack
        tag = f"p{k}" if k > 1 else ""
        shapes = [(f"il{tag}{i}", packed(A100_IL, k), None) for i in range(args.il_start, args.il_start + args.il)] + \
            [(f"int{tag}{i}", packed(A100_INTERACTIVE, k), None) for i in range(args.interactive)] + \
            [(f"lo{tag}{i}", packed(A100_LO, k), None) for i in range(args.lo_start, args.lo_start + args.lo)]
        if args.ilc_hold:
            shapes.insert(0, (f"hold{args.ilc_hold}",
                              dataclasses.replace(A100_IL, gpus="a100:8", ntasks=8 * k, cpus_per_task=max(1, 12 // k)),
                              args.ilc_hold))
        for label, card, inside in shapes:
            job = submit_worker(expt, card, label=label, inside=inside, idle_secs=args.idle_secs, dry_run=dry)
            if job is not None:
                print(f"worker-{label}", job.id, job.run_id, job.log, flush=True)


if __name__ == "__main__":
    cli(sys.modules[__name__])
