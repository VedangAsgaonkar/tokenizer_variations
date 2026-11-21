import json
import shutil
import time
from pathlib import Path

import torch

import train as trainer
from ilc import native
from model_io import WEIGHTS_FILENAME
from train import CausalLMTrainingLoss, build_model
from utils import autocast_context


def worst_case_memory(cfg, seq_len, device='cuda'):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build_model(cfg, device=device)
    loss_fn = CausalLMTrainingLoss(model, cfg.pad_token_id)
    ids = torch.randint(4, cfg.model_config.vocab_size, (cfg.batch_size, seq_len), device=device)
    with autocast_context(cfg.precision, device=device):
        loss = loss_fn(ids)
    loss.backward()
    peak = torch.cuda.max_memory_allocated() / 2**30
    del model, loss_fn, ids, loss
    torch.cuda.empty_cache()
    return peak


def run(out_root: str, vocab_args: dict, steps: int = 300, run_id: str = '') -> None:
    out = Path(out_root).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    print(native.provenance(run_id), flush=True)
    for vocab, args in vocab_args.items():
        overrides = dict(args['overrides'], run_name=f'smoke-sp{vocab}', stop_at_step=steps, num_evals=100)
        cfg = native.build_config(overrides, str(out), args['data_dir'], args['norms_every'])
        run_dir = out / cfg.run_name
        shutil.rmtree(run_dir, ignore_errors=True)
        torch._dynamo.reset()
        torch._dynamo.config.automatic_dynamic_shapes = False
        torch._dynamo.config.cache_size_limit = 64
        torch.cuda.reset_peak_memory_stats()
        started = time.time()
        trainer.train(cfg)
        wall = time.time() - started
        peak = torch.cuda.max_memory_allocated() / 2**30
        evals = native.read_jsonl(run_dir / 'evals.jsonl')
        norms = native.read_jsonl(run_dir / 'norms.jsonl')
        steady = [(b['elapsed'] - a['elapsed']) / (b['step'] - a['step']) for a, b in zip(evals[1:], evals[2:])]
        from torch._dynamo.utils import counters
        result = dict(
            vocab=int(vocab), steps=steps, wall=wall, peak_gib=peak,
            sec_per_step_steady=sorted(steady)[len(steady) // 2] if steady else None,
            first_eval=evals[0] if evals else None, last_eval=evals[-1] if evals else None,
            seq_lens_seen=sorted({r['seq_len'] for r in norms}),
            unique_graphs=int(counters['stats'].get('unique_graphs', 0)),
            worst_case_seq_len=int(cfg.train_dataset.context_length),
            worst_case_eager_peak_gib=worst_case_memory(cfg, int(cfg.train_dataset.context_length)),
            data=native.data_stats(cfg),
        )
        result['val_bpb'] = native.bits_per_byte(result['last_eval']['val_loss'], result['data'])
        (out / f'smoke_sp{vocab}.json').write_text(json.dumps(result, indent=1) + '\n')
        print(dict(smoke=result), flush=True)
        for name in (WEIGHTS_FILENAME, 'latest.pt'):
            (run_dir / name).unlink(missing_ok=True)
