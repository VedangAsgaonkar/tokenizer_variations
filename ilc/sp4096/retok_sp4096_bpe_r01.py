import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ilc.retokenize import (
    BOS, EOS, PAD, byte_ids, exact_processor, git_commit, piece_bytes, row_segments, sha256, split_valid, write_split,
)
from ilc.tok4096 import SP4096_MODEL, source_rows

TASK_DIR = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206")
MODELS_DIR = TASK_DIR / "results/sp4096_bpe_r01/models_5m"
OUT_ROOT = TASK_DIR / "data/sp4096_bpe_r01"

STATE = {}


def init_worker(model_path):
    STATE["table0"] = piece_bytes(exact_processor(SP4096_MODEL))
    sp = exact_processor(Path(model_path))
    STATE["sp"] = sp
    STATE["vocab"] = sp.get_piece_size()
    STATE["tbl"] = piece_bytes(sp)
    STATE["bids"] = byte_ids(sp)


def work_chunk(span):
    start, stop = span
    rows = STATE["rows"][start:stop]
    tbl0 = STATE["table0"]
    sp, tbl, bids, vocab = STATE["sp"], STATE["tbl"], STATE["bids"], STATE["vocab"]
    toks, lens = [], []
    edges = 0
    nbytes = np.empty(len(rows), dtype=np.int64)
    for k, row in enumerate(rows):
        ids = row.tolist()
        assert ids[0] == BOS
        segs = row_segments(ids, tbl0)
        nbytes[k] = sum(map(len, segs))
        enc = [BOS]
        for si, seg in enumerate(segs):
            if si:
                enc.append(EOS)
            head, mid, tail = split_valid(seg)
            edges += bool(head) + bool(tail)
            enc.extend(bids[b] for b in head)
            if mid:
                enc.extend(sp.encode(mid.decode("utf-8")))
            enc.extend(bids[b] for b in tail)
        if max(enc) >= vocab or row_segments(enc, tbl) != segs:
            raise RuntimeError(f"row {start + k} roundtrip mismatch")
        toks.append(np.asarray(enc, dtype=np.uint16))
        lens.append(len(enc))
    return start, np.concatenate(toks), np.asarray(lens, dtype=np.int64), nbytes, edges


def build_split(model_path: Path, tag: str, split: str, n_rows: int | None, workers: int, chunk: int, extra: dict):
    rows, row_bytes, src = source_rows(split, n_rows)
    STATE["rows"] = rows
    spans = [(s, min(s + chunk, len(rows))) for s in range(0, len(rows), chunk)]
    parts, lengths = [], []
    nbytes = np.empty(len(rows), dtype=np.int64)
    edges = 0
    with get_context("fork").Pool(workers, initializer=init_worker, initargs=(str(model_path),)) as pool:
        for start, t_arr, l_arr, nb, e in pool.imap(work_chunk, spans):
            nbytes[start:start + len(nb)] = nb
            parts.append(t_arr)
            lengths.append(l_arr)
            edges += e
    assert np.array_equal(nbytes, row_bytes)
    vocab = exact_processor(model_path).get_piece_size()
    meta = dict(
        pad_multiple=128, pad_id=PAD, bos_id=BOS, eos_id=EOS,
        git_commit=git_commit(), created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        roundtrip_mismatches=0, retokenized=True,
        source_dataset=str(src), source_tokenizer=SP4096_MODEL.name,
        source_tokenizer_sha256=sha256(SP4096_MODEL), vocab_size=vocab,
        tag=tag, tokenizer=model_path.name, tokenizer_sha256=sha256(model_path),
        partial_utf8_edges=edges, **extra,
    )
    ds_dir = OUT_ROOT / f"{tag}_r30k" / split
    meta = write_split(ds_dir, parts, np.concatenate(lengths), nbytes, meta)
    print(dict(
        split=split, tag=tag, vocab=vocab,
        bytes_per_token=round(int(nbytes.sum()) / meta["num_tokens"], 4),
        num_sequences=meta["num_sequences"], num_tokens=meta["num_tokens"],
        seq_len=meta["seq_len"], lengths=meta["lengths"],
    ), flush=True)


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "bpe-r01-D1p8e6"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    model_path = MODELS_DIR / f"{model_name}.model"
    tag = f"sp4096-{model_name}-5m"
    t0 = time.time()
    build_split(model_path, tag, "val", None, workers, 50, dict(data_seed=None, source_rows="all"))
    build_split(model_path, tag, "train", 30_000, workers, 1000, dict(
        data_seed=42, source_rows="first 30000 rows of sp4096/train (= global_shuffle_prefix seed=42)",
    ))
    print(dict(done=str(OUT_ROOT / f"{tag}_r30k"), elapsed_s=round(time.time() - t0, 1)), flush=True)


if __name__ == "__main__":
    main()
