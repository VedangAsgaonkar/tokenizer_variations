import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ilc.retokenize import (
    BOS, EOS, PAD, byte_ids, exact_processor, git_commit, piece_bytes, row_segments, sha256, split_valid, write_split,
)
from ilc.tok4096 import SP4096_MODEL, VOCAB, source_rows

TASK_DIR = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206")
MODELS_DIR = TASK_DIR / "results/sp4096_dirichlet/models_5m"
OUT_ROOT = TASK_DIR / "data/sp4096_dirichlet"

NAMES = (
    "sp4096-dir-D1e7-5m",
    "sp4096-dir-D3e7-5m",
    "sp4096-dir-D1e8-5m",
)

STATE = {}


def init_worker(names):
    STATE["table0"] = piece_bytes(exact_processor(SP4096_MODEL))
    STATE["toks"] = {}
    for nm in names:
        sp = exact_processor(MODELS_DIR / f"{nm}.model")
        assert sp.get_piece_size() == VOCAB
        STATE["toks"][nm] = (sp, piece_bytes(sp), byte_ids(sp))


def work_chunk(span):
    start, stop = span
    rows = STATE["rows"][start:stop]
    tbl0 = STATE["table0"]
    toks = STATE["toks"]
    out = {nm: ([], []) for nm in toks}
    edges = dict.fromkeys(toks, 0)
    nbytes = np.empty(len(rows), dtype=np.int64)
    for k, row in enumerate(rows):
        ids = row.tolist()
        assert ids[0] == BOS
        segs = row_segments(ids, tbl0)
        nbytes[k] = sum(map(len, segs))
        for nm, (sp, tbl, bids) in toks.items():
            enc = [BOS]
            e = 0
            for si, seg in enumerate(segs):
                if si:
                    enc.append(EOS)
                head, mid, tail = split_valid(seg)
                e += bool(head) + bool(tail)
                enc.extend(bids[b] for b in head)
                if mid:
                    enc.extend(sp.encode(mid.decode("utf-8")))
                enc.extend(bids[b] for b in tail)
            if max(enc) >= VOCAB or row_segments(enc, tbl) != segs:
                raise RuntimeError(f"{nm}: row {start + k} roundtrip mismatch")
            edges[nm] += e
            out[nm][0].append(np.asarray(enc, dtype=np.uint16))
            out[nm][1].append(len(enc))
    packed = {nm: (np.concatenate(t), np.asarray(l, dtype=np.int64)) for nm, (t, l) in out.items()}
    return start, packed, nbytes, edges


def build_split(split: str, n_rows: int | None, workers: int, chunk: int, extra: dict):
    rows, row_bytes, src = source_rows(split, n_rows)
    STATE["rows"] = rows
    spans = [(s, min(s + chunk, len(rows))) for s in range(0, len(rows), chunk)]
    parts = {nm: [] for nm in NAMES}
    lengths = {nm: [] for nm in NAMES}
    nbytes = np.empty(len(rows), dtype=np.int64)
    edges = dict.fromkeys(NAMES, 0)
    t0 = time.time()
    with get_context("fork").Pool(workers, initializer=init_worker, initargs=(NAMES,)) as pool:
        for k, (start, packed, nb, e) in enumerate(pool.imap(work_chunk, spans)):
            nbytes[start:start + len(nb)] = nb
            for nm, (t_arr, l_arr) in packed.items():
                parts[nm].append(t_arr)
                lengths[nm].append(l_arr)
                edges[nm] += e[nm]
            if k % 20 == 0 or k == len(spans) - 1:
                print(dict(split=split, chunk=k + 1, of=len(spans), rows=start + len(nb),
                           elapsed=round(time.time() - t0, 1)), flush=True)
    assert np.array_equal(nbytes, row_bytes), "row bytes differ from sp4096 source"
    common = dict(
        pad_multiple=128, pad_id=PAD, bos_id=BOS, eos_id=EOS,
        git_commit=git_commit(), created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        roundtrip_mismatches=0, retokenized=True,
        source_dataset=str(src), source_tokenizer=SP4096_MODEL.name,
        source_tokenizer_sha256=sha256(SP4096_MODEL), vocab_size=VOCAB, **extra,
    )
    for nm in NAMES:
        mp = MODELS_DIR / f"{nm}.model"
        meta = dict(common, tag=nm, tokenizer=mp.name, tokenizer_sha256=sha256(mp), partial_utf8_edges=edges[nm])
        ds_dir = OUT_ROOT / f"{nm}_r600k" / split
        meta = write_split(ds_dir, parts[nm], np.concatenate(lengths[nm]), nbytes, meta)
        print(dict(
            split=split, tokenizer=nm, bytes_per_token=round(int(nbytes.sum()) / meta["num_tokens"], 4),
            num_sequences=meta["num_sequences"], num_tokens=meta["num_tokens"],
            seq_len=meta["seq_len"], lengths=meta["lengths"],
        ), flush=True)


def main():
    train_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 600_000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    t0 = time.time()
    print(dict(node=os.uname().nodename, cpus=os.cpu_count(), workers=workers, train_rows=train_rows, out=str(OUT_ROOT)), flush=True)
    build_split("val", None, workers, 50, dict(data_seed=None, source_rows="all"))
    build_split("train", train_rows, workers, 2500, dict(
        data_seed=42, source_rows=f"first {train_rows} rows of sp4096/train (= global_shuffle_prefix seed=42)",
    ))
    print(dict(done=str(OUT_ROOT), elapsed_s=round(time.time() - t0, 1)), flush=True)


if __name__ == "__main__":
    main()
