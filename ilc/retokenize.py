import hashlib
import json
import os
import subprocess
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb

from data import METADATA_FILE, OFFSETS_FILE, ROW_BYTES_FILE, TOKEN_FILE, global_shuffle_prefix_indices

PAD, BOS, EOS = 0, 1, 2
REPO = Path(__file__).resolve().parents[1]
STATE = {}


def exact_processor(model_path):
    proto = pb.ModelProto()
    proto.ParseFromString(Path(model_path).read_bytes())
    proto.normalizer_spec.name = 'identity'
    proto.normalizer_spec.precompiled_charsmap = b''
    proto.normalizer_spec.remove_extra_whitespaces = False
    proto.normalizer_spec.add_dummy_prefix = False
    sp = spm.SentencePieceProcessor()
    sp.LoadFromSerializedProto(proto.SerializeToString())
    assert (sp.pad_id(), sp.bos_id(), sp.eos_id()) == (PAD, BOS, EOS)
    return sp


def piece_bytes(sp):
    table = []
    for i in range(sp.get_piece_size()):
        if sp.is_byte(i):
            table.append(bytes([int(sp.id_to_piece(i)[3:5], 16)]))
        elif sp.is_control(i) or sp.is_unknown(i):
            table.append(None)
        else:
            table.append(sp.id_to_piece(i).replace('▁', ' ').encode('utf-8'))
    return table


def byte_ids(sp):
    return {int(sp.id_to_piece(i)[3:5], 16): i for i in range(sp.get_piece_size()) if sp.is_byte(i)}


def split_valid(b):
    for head in range(min(4, len(b)) + 1):
        for tail in range(min(4, len(b) - head) + 1):
            try:
                b[head:len(b) - tail].decode('utf-8')
                return b[:head], b[head:len(b) - tail], b[len(b) - tail:]
            except UnicodeDecodeError:
                continue
    raise ValueError(f'invalid UTF-8 inside a segment: {b[:80]!r}')


def row_segments(ids, table):
    segs, cur = [], bytearray()
    for t in ids[1:]:
        if t == EOS:
            segs.append(bytes(cur))
            cur = bytearray()
        else:
            piece = table[t]
            if piece is None:
                raise ValueError(f'unexpected control/unk token {t} inside a row')
            cur += piece
    segs.append(bytes(cur))
    return segs


def encode_row(segs, sp, bids):
    out = [BOS]
    edges = 0
    for k, seg in enumerate(segs):
        if k:
            out.append(EOS)
        head, mid, tail = split_valid(seg)
        edges += bool(head) + bool(tail)
        out += [bids[x] for x in head]
        if mid:
            out += sp.encode(mid.decode('utf-8'))
        out += [bids[x] for x in tail]
    return out, edges


def init_worker(source_model, target_models):
    STATE['source_table'] = piece_bytes(exact_processor(source_model))
    STATE['targets'] = {}
    for vocab, path in target_models.items():
        sp = exact_processor(path)
        STATE['targets'][vocab] = (sp, piece_bytes(sp), byte_ids(sp))


def work_chunk(span):
    start, stop = span
    rows = STATE['rows'][start:stop]
    out = {vocab: ([], []) for vocab in STATE['targets']}
    row_bytes = np.empty(len(rows), dtype=np.int32)
    edges = mismatches = 0
    for k, row in enumerate(rows):
        segs = row_segments(row.tolist(), STATE['source_table'])
        row_bytes[k] = sum(len(s) for s in segs)
        for vocab, (sp, table, bids) in STATE['targets'].items():
            ids, e = encode_row(segs, sp, bids)
            if row_segments(ids, table) != segs:
                mismatches += 1
            edges += e
            out[vocab][0].append(np.asarray(ids, dtype=np.uint16))
            out[vocab][1].append(len(ids))
    packed = {vocab: (np.concatenate(toks), np.asarray(lens, dtype=np.int64)) for vocab, (toks, lens) in out.items()}
    return start, packed, row_bytes, edges, mismatches


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()


def length_stats(lengths):
    q = np.percentile(lengths, [50, 99, 99.9])
    return dict(mean=float(lengths.mean()), p50=float(q[0]), p99=float(q[1]), p999=float(q[2]),
                max=int(lengths.max()), min=int(lengths.min()))


def write_split(out_dir, tokens_parts, lengths, row_bytes, meta):
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (TOKEN_FILE + '.tmp')
    with open(tmp, 'wb') as f:
        for part in tokens_parts:
            part.tofile(f)
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    assert tmp.stat().st_size == offsets[-1] * 2
    np.save(out_dir / OFFSETS_FILE, offsets)
    np.save(out_dir / ROW_BYTES_FILE, row_bytes.astype(np.int32))
    pad = meta['pad_multiple']
    meta = dict(meta, format='ragged', dtype='uint16', num_sequences=len(lengths), num_tokens=int(offsets[-1]),
                seq_len=-(-int(lengths.max()) // pad) * pad, total_bytes=int(row_bytes.astype(np.int64).sum()),
                lengths=length_stats(lengths))
    os.replace(tmp, out_dir / TOKEN_FILE)
    (out_dir / METADATA_FILE).write_text(json.dumps(meta, indent=1) + '\n')
    return meta


def load_source_rows(split_dir, rows, indices):
    meta = json.loads((Path(split_dir) / METADATA_FILE).read_text())
    base = np.memmap(Path(split_dir) / TOKEN_FILE, dtype=meta['dtype'], mode='r',
                     shape=(int(meta['num_sequences']), int(meta['seq_len'])))
    if indices is None:
        return np.asarray(base[:rows]), meta
    out = np.empty((len(indices), base.shape[1]), dtype=base.dtype)
    order = np.argsort(indices, kind='stable')
    for c in range(0, len(indices), 262_144):
        sel = order[c:c + 262_144]
        out[sel] = base[indices[sel]]
    return out, meta


def build_split(role, rows, source_meta, out_root, models, source_model, workers, chunk, extra):
    STATE['rows'] = rows
    vocabs = sorted(models)
    target_models = {v: models[v] for v in vocabs if v != source_meta['vocab_size']}
    spans = [(s, min(s + chunk, len(rows))) for s in range(0, len(rows), chunk)]
    parts = {v: [] for v in target_models}
    lengths = {v: [] for v in target_models}
    row_bytes = np.empty(len(rows), dtype=np.int32)
    edges = mismatches = 0
    t0 = time.time()
    with get_context('fork').Pool(workers, initializer=init_worker, initargs=(source_model, target_models)) as pool:
        for k, (start, packed, rb, e, m) in enumerate(pool.imap(work_chunk, spans)):
            row_bytes[start:start + len(rb)] = rb
            edges += e
            mismatches += m
            for v, (toks, lens) in packed.items():
                parts[v].append(toks)
                lengths[v].append(lens)
            if k % 20 == 0 or k == len(spans) - 1:
                print(dict(role=role, chunk=k + 1, of=len(spans), rows=start + len(rb), mismatches=mismatches,
                           elapsed=round(time.time() - t0, 1)), flush=True)
    if mismatches:
        raise RuntimeError(f'{role}: {mismatches} rows do not round-trip')
    written = {}
    common = dict(pad_multiple=128, pad_id=PAD, bos_id=BOS, eos_id=EOS, git_commit=git_commit(),
                  created_at=time.strftime('%Y-%m-%dT%H:%M:%S'), roundtrip_mismatches=0,
                  source_dataset=source_meta['_path'], source_tokenizer=Path(source_model).name,
                  source_tokenizer_sha256=sha256(source_model), **extra)
    for v in vocabs:
        out_dir = Path(out_root).expanduser() / f'sp{v}' / role
        meta = dict(common, vocab_size=v, tag=f'sp{v}', tokenizer=Path(models[v]).name,
                    tokenizer_sha256=sha256(models[v]))
        if v in target_models:
            meta['partial_utf8_edges'] = edges // len(target_models)
            written[v] = write_split(out_dir, parts[v], np.concatenate(lengths[v]), row_bytes, meta)
        else:
            meta['retokenized'] = False
            written[v] = write_split(out_dir, [rows.reshape(-1)], np.full(len(rows), rows.shape[1], dtype=np.int64),
                                     row_bytes, meta)
        print(dict(role=role, vocab=v, **{k: written[v][k] for k in ('num_tokens', 'seq_len', 'lengths')}), flush=True)
    return written


def run(base_dir: str, out_root: str, models: dict, source_model: str, train_rows: int, data_seed: int = 42,
        workers: int = 32, chunk: int = 10_000, check_prefix_dir: str = '', run_id: str = '') -> None:
    base_dir = Path(base_dir).expanduser()
    models = {int(k): str(Path(v).expanduser()) for k, v in models.items()}
    source_model = str(Path(source_model).expanduser())
    print(dict(run_id=run_id, node=os.uname().nodename, cpus=os.cpu_count(), workers=workers, models=models), flush=True)
    t0 = time.time()
    val_rows, val_meta = load_source_rows(base_dir / 'val', None, None)
    val_meta['_path'] = str(base_dir / 'val')
    build_split('val', val_rows, val_meta, out_root, models, source_model, workers, 100,
                dict(data_seed=None, source_rows='first'))
    train_meta = json.loads((base_dir / 'train' / METADATA_FILE).read_text())
    indices = global_shuffle_prefix_indices(int(train_meta['num_sequences']), train_rows, data_seed)
    rows, train_meta = load_source_rows(base_dir / 'train', train_rows, indices)
    train_meta['_path'] = str(base_dir / 'train')
    print(dict(loaded_train_rows=len(rows), elapsed=round(time.time() - t0, 1)), flush=True)
    if check_prefix_dir:
        check = Path(check_prefix_dir).expanduser()
        cmeta = json.loads((check / METADATA_FILE).read_text())
        cached = np.memmap(check / TOKEN_FILE, dtype=cmeta['dtype'], mode='r',
                           shape=(int(cmeta['num_sequences']), int(cmeta['seq_len'])))
        n = min(len(cached), len(rows))
        if not np.array_equal(np.asarray(cached[:n]), rows[:n]):
            raise RuntimeError(f'first {n} rows differ from the seeded cache {check}')
        print(dict(prefix_matches_cache=str(check), rows=n), flush=True)
    build_split('train', rows, train_meta, out_root, models, source_model, workers, chunk,
                dict(data_seed=data_seed, source_rows=f'global_shuffle_prefix seed={data_seed}'))
    print(dict(done=str(out_root), elapsed=round(time.time() - t0, 1)), flush=True)
