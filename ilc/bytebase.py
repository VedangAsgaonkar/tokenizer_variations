import dataclasses
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ilc.fineweb import CPU_EXCLUDE
from ilc.retokenize import BOS, EOS, PAD, exact_processor, git_commit, piece_bytes, row_segments, sha256, write_split
from ilc.submit import CPU_RAMBO, DATA, submit_target
from ilc.tok4096 import ROOT, SP4096_MODEL

SPECIALS = 4
VOCAB = SPECIALS + 256
SEQ_LEN = 1024
TRAIN_ROWS = 2_000_000
NAME = f"byte{VOCAB}_ctx{SEQ_LEN}"
STATE = {}


def encode_row_1024(segs, seq_len=SEQ_LEN):
    out = [BOS]
    nbytes = 0
    limit = seq_len - 1
    for k, seg in enumerate(segs):
        if len(out) - 1 >= limit:
            break
        if k:
            out.append(EOS)
            if len(out) - 1 >= limit:
                break
        take = min(len(seg), limit - (len(out) - 1))
        out.extend(SPECIALS + b for b in seg[:take])
        nbytes += take
    if len(out) != seq_len:
        raise RuntimeError(f"row produced {len(out)} tokens, expected {seq_len}")
    return out, nbytes


def init_worker(src_dir, seq_len):
    src = Path(src_dir)
    meta = json.loads((src / "metadata.json").read_text())
    STATE["tokens"] = np.memmap(src / "tokens.bin", dtype=meta["dtype"], mode="r")
    STATE["offsets"] = np.load(src / "offsets.npy", mmap_mode="r")
    STATE["table"] = piece_bytes(exact_processor(SP4096_MODEL))
    STATE["seq_len"] = seq_len


def work_chunk(span):
    start, stop = span
    tokens, offsets, table, seq_len = STATE["tokens"], STATE["offsets"], STATE["table"], STATE["seq_len"]
    toks = np.empty((stop - start, seq_len), dtype=np.uint16)
    rbytes = np.empty(stop - start, dtype=np.int32)
    for k, r in enumerate(range(start, stop)):
        row = tokens[int(offsets[r]):int(offsets[r + 1])].tolist()
        segs = row_segments(row, table)
        ids, nb = encode_row_1024(segs, seq_len)
        toks[k] = ids
        rbytes[k] = nb
    return start, toks.reshape(-1), np.full(stop - start, seq_len, dtype=np.int64), rbytes


def build_split(split, n, seq_len, out_root, workers, chunk, extra):
    src = ROOT / "data" / "sp4096" / split
    offsets = np.load(src / "offsets.npy", mmap_mode="r")
    total = len(offsets) - 1
    n = total if n is None else min(n, total)
    spans = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]
    parts, lens = [], []
    rbytes = np.empty(n, dtype=np.int32)
    t0 = time.time()
    with get_context("fork").Pool(workers, initializer=init_worker, initargs=(str(src), seq_len)) as pool:
        for k, (start, t, ln, rb) in enumerate(pool.imap(work_chunk, spans)):
            parts.append(t)
            lens.append(ln)
            rbytes[start:start + len(rb)] = rb
            if k % 20 == 0 or k == len(spans) - 1:
                print(dict(split=split, chunk=k + 1, of=len(spans), rows=start + len(rb),
                           elapsed=round(time.time() - t0, 1)), flush=True)
    meta = dict(
        pad_multiple=128,
        pad_id=PAD,
        bos_id=BOS,
        eos_id=EOS,
        git_commit=git_commit(),
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        roundtrip_mismatches=0,
        retokenized=True,
        source_dataset=str(src),
        source_tokenizer=SP4096_MODEL.name,
        source_tokenizer_sha256=sha256(SP4096_MODEL),
        vocab_size=VOCAB,
        tag=NAME,
        tokenizer=NAME,
        byte_offset=SPECIALS,
        **extra,
    )
    out_dir = Path(out_root).expanduser() / NAME / split
    meta = write_split(out_dir, parts, np.concatenate(lens), rbytes, meta)
    print(dict(split=split, out=str(out_dir), num_sequences=meta["num_sequences"], num_tokens=meta["num_tokens"],
               total_bytes=meta["total_bytes"], seq_len=meta["seq_len"]), flush=True)
    return meta


def build(out_root: str = DATA, train_rows: int = TRAIN_ROWS, seq_len: int = SEQ_LEN, workers: int = 32,
          chunk: int = 10_000, run_id: str = "") -> None:
    t0 = time.time()
    print(dict(run_id=run_id, node=os.uname().nodename, cpus=os.cpu_count(), train_rows=train_rows, seq_len=seq_len),
          flush=True)
    build_split("val", None, seq_len, out_root, workers, 100, dict(data_seed=None, source_rows="all"))
    build_split("train", train_rows, seq_len, out_root, workers, chunk,
                dict(data_seed=42, source_rows=f"first {train_rows} rows of sp4096/train truncated to {seq_len} raw byte/eos tokens"))
    print(dict(done=str(Path(out_root).expanduser() / NAME), elapsed=round(time.time() - t0, 1)), flush=True)


def submit(dry_run=True):
    cpu = dataclasses.replace(CPU_RAMBO, nodelist=None, exclude=CPU_EXCLUDE, time="04:00:00", mem="64G",
                              cpus_per_task=32)
    return submit_target("byteit", "build-byte260", "ilc.bytebase:build",
                         dict(out_root=DATA, train_rows=TRAIN_ROWS, seq_len=SEQ_LEN), cpu, dry_run=dry_run)


if __name__ == "__main__":
    import sys
    dry = sys.argv[1:2] != ["submit"]
    job = submit(dry_run=dry)
    if job is not None:
        print("build-byte260", job.id, job.run_id, job.log, flush=True)
