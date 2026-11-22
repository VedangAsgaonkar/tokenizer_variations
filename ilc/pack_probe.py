import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import torch


def child(overrides, out_root, data_dir, norms_every, tag, queue):
    import train as trainer
    from ilc import native

    torch._dynamo.config.automatic_dynamic_shapes = False
    torch._dynamo.config.cache_size_limit = 64
    cfg = native.build_config(dict(overrides, run_name=tag), out_root, data_dir, norms_every)
    started = time.time()
    trainer.train(cfg)
    evals = native.read_jsonl(Path(out_root) / tag / "evals.jsonl")
    queue.put(dict(tag=tag, wall=time.time() - started, evals=[(e["step"], e["elapsed"]) for e in evals],
                   peak_gib=torch.cuda.max_memory_allocated() / 2**30))


def run(out_root: str, data_dir: str, norms_every: int, steps: int, ks: list, overrides: dict, run_id: str = '') -> None:
    out = Path(out_root).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    print(dict(run_id=run_id, gpu=torch.cuda.get_device_name(0)), flush=True)
    summary = []
    for k in ks:
        queue = ctx.Queue()
        tags = [f"probe-k{k}-{i}" for i in range(k)]
        for tag in tags:
            shutil.rmtree(out / tag, ignore_errors=True)
        procs = [ctx.Process(target=child, args=(dict(overrides, stop_at_step=steps, num_evals=10), str(out), data_dir,
                                                 norms_every, tag, queue)) for tag in tags]
        started = time.time()
        for p in procs:
            p.start()
        results = [queue.get() for _ in procs]
        for p in procs:
            p.join()
        rates = []
        for r in results:
            ev = r["evals"]
            if len(ev) >= 3:
                (s0, t0), (s1, t1) = ev[1], ev[-1]
                rates.append((s1 - s0) / (t1 - t0))
        row = dict(k=k, wall=time.time() - started, per_run_steps_per_s=rates, total_steps_per_s=sum(rates),
                   peak_gib=[r["peak_gib"] for r in results])
        summary.append(row)
        print(dict(pack=row), flush=True)
        for tag in tags:
            for f in ("model.pt", "latest.pt"):
                (out / tag / f).unlink(missing_ok=True)
    base = summary[0]["total_steps_per_s"]
    for row in summary:
        row["speedup_vs_1"] = row["total_steps_per_s"] / base if base else None
    (out / "pack_probe.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(dict(pack_summary=[(r["k"], round(r["total_steps_per_s"], 2), round(r["speedup_vs_1"], 2)) for r in summary]),
          flush=True)
