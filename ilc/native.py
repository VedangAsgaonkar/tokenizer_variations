import dataclasses
import json
import math
import os
import pickle
import socket
import subprocess
import time
import typing
from pathlib import Path

import numpy as np
import torch

import train as trainer
from data import OFFSETS_FILE, ROW_BYTES_FILE, VAL_SEQUENCES, token_dataset_at
from ilc.norms import LayerNormLogger
from metric_logging import AFTER_BACKWARD, MetricLogger
from model_config import LMConfig
from model_io import WEIGHTS_FILENAME
from train import TrainConfig, training_run_name

REPO = Path(__file__).resolve().parents[1]
TUPLE_FIELDS = {
    f.name for f in dataclasses.fields(TrainConfig)
    if tuple in {typing.get_origin(t) or t for t in (f.type, *typing.get_args(f.type))}
}


def split_meta(data, split):
    return json.loads((Path(data) / split / 'metadata.json').read_text())


def build_config(overrides, out_root, data_dir, norms_every=100):
    data = Path(data_dir).expanduser()
    fixed = {k: tuple(v) if k in TUPLE_FIELDS and isinstance(v, list) else v for k, v in overrides.items()}
    if isinstance(fixed.get('model_config'), dict):
        fixed['model_config'] = LMConfig.from_dict(fixed['model_config'])
    train_meta, val_meta = split_meta(data, 'train'), split_meta(data, 'val')
    tag = train_meta.get('tag', 'dclm')
    return TrainConfig(**{
        **fixed,
        'model_dir': Path(out_root).expanduser(),
        'train_dataset': token_dataset_at(data / 'train', tag=tag, context_length=int(train_meta['seq_len'])),
        'val_dataset': token_dataset_at(data / 'val', tag=tag, context_length=int(val_meta['seq_len']),
                                        sequence_limit=VAL_SEQUENCES),
        'wandb_online': False,
        'local_metrics': True,
        'metric_loggers': (MetricLogger(AFTER_BACKWARD, LayerNormLogger(every=norms_every)),),
    })


def provenance(run_id, device='cuda'):
    commit = os.environ.get('DL_ALCHEMY_GIT_COMMIT', '')
    if not commit:
        try:
            commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:
            commit = ''
    cuda = torch.cuda.is_available() and str(device).startswith('cuda')
    return dict(
        run_id=run_id,
        job_id=os.environ.get('SLURM_JOB_ID'),
        restart=os.environ.get('SLURM_RESTART_COUNT', '0'),
        node=socket.gethostname(),
        gpu=torch.cuda.get_device_name(0) if cuda else 'cpu',
        commit=commit,
        torch=torch.__version__,
    )


def log_attempt(run_dir, **event):
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / 'attempts.jsonl', 'a') as f:
        f.write(json.dumps(dict(event, time=time.time()), default=str) + '\n')


def read_jsonl(path):
    if not path.exists():
        return []
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rows[row['step']] = row
    return [rows[k] for k in sorted(rows)]


def data_stats(cfg):
    stats = {}
    for role, ds_cfg, rows in (('train', cfg.train_dataset, cfg.num_train_sequences),
                               ('val', cfg.val_dataset, ds_cfg_rows(cfg.val_dataset))):
        path = Path(ds_cfg.path)
        meta = json.loads((path / 'metadata.json').read_text())
        stats[f'{role}_tokenizer'] = meta.get('tokenizer')
        stats[f'{role}_vocab_size'] = meta.get('vocab_size')
        if meta.get('format') != 'ragged':
            stats[f'{role}_tokens'] = rows * int(meta['seq_len'])
            continue
        offsets = np.load(path / OFFSETS_FILE, mmap_mode='r')
        row_bytes = np.load(path / ROW_BYTES_FILE, mmap_mode='r')
        stats[f'{role}_rows'] = rows
        stats[f'{role}_tokens'] = int(offsets[rows])
        stats[f'{role}_targets'] = int(offsets[rows]) - rows
        stats[f'{role}_bytes'] = int(np.asarray(row_bytes[:rows], dtype=np.int64).sum())
    return stats


def ds_cfg_rows(ds_cfg):
    if ds_cfg.sequence_limit is not None:
        return int(ds_cfg.sequence_limit)
    return int(json.loads((Path(ds_cfg.path) / 'metadata.json').read_text())['num_sequences'])


def bits_per_byte(loss, stats):
    if loss is None or 'val_bytes' not in stats:
        return None
    return loss * stats['val_targets'] / (stats['val_bytes'] * math.log(2))


def write_result(run_dir, cfg, where, schedule):
    history = read_jsonl(run_dir / 'evals.jsonl')
    stats = data_stats(cfg)
    for row in history:
        row['val_bpb'] = bits_per_byte(row.get('val_loss'), stats)
    val_loss = history[-1]['val_loss'] if history else None
    obj = dict(
        config={k: v for k, v in dataclasses.asdict(cfg).items() if k != 'metric_loggers'},
        schedule=schedule,
        data=stats,
        val_loss=val_loss,
        val_bpb=bits_per_byte(val_loss, stats),
        history=history,
        norms=read_jsonl(run_dir / 'norms.jsonl'),
        provenance=where,
    )
    tmp = run_dir / 'result.pkl.tmp'
    tmp.write_bytes(pickle.dumps(obj))
    os.replace(tmp, run_dir / 'result.pkl')
    return obj


def schedule_of(run_dir):
    path = run_dir / 'metadata.json'
    if not path.exists():
        return {}
    meta = json.loads(path.read_text())
    return {k: meta.get(k) for k in ('total_steps', 'warmup_steps_applied', 'lr_schedule', 'learning_rate',
                                      'warmup_percent', 'parameter_count', 'train_tokens')}


def execute(overrides, out_root, data_dir, norms_every=100, keep_weights=False, run_id='', device='cuda'):
    cfg = build_config(overrides, out_root, data_dir, norms_every)
    run_dir = Path(cfg.model_dir) / training_run_name(cfg)
    if (run_dir / 'result.pkl').exists():
        print(dict(already_complete=str(run_dir)), flush=True)
        return 'complete'
    where = provenance(run_id, device)
    print(dict(where, run_dir=str(run_dir)), flush=True)
    log_attempt(run_dir, event='start', **where)
    started = time.time()
    try:
        torch._dynamo.reset()
        torch._dynamo.config.automatic_dynamic_shapes = False
        torch._dynamo.config.cache_size_limit = 64
        trainer.train(cfg)
    except BaseException as e:
        log_attempt(run_dir, event='failed', error=repr(e), elapsed=time.time() - started, **where)
        raise
    if not (run_dir / WEIGHTS_FILENAME).exists():
        log_attempt(run_dir, event='stopped', elapsed=time.time() - started, **where)
        return 'stopped'
    obj = write_result(run_dir, cfg, where, schedule_of(run_dir))
    (run_dir / 'latest.pt').unlink(missing_ok=True)
    if not keep_weights:
        (run_dir / WEIGHTS_FILENAME).unlink(missing_ok=True)
    log_attempt(run_dir, event='complete', val_loss=obj['val_loss'], val_bpb=obj['val_bpb'],
                elapsed=time.time() - started, **where)
    print(dict(complete=str(run_dir), val_loss=obj['val_loss'], val_bpb=obj['val_bpb']), flush=True)
    return 'complete'


def run(overrides: dict, out_root: str, data_dir: str, norms_every: int = 100, keep_weights: bool = False,
        run_id: str = '') -> None:
    execute(overrides, out_root, data_dir, norms_every, keep_weights, run_id=run_id)
