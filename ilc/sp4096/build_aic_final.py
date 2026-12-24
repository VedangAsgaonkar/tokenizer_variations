import json
import shutil
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from sentencepiece import sentencepiece_model_pb2 as pb

from ilc.retokenize import (
    BOS, EOS, PAD, byte_ids, exact_processor, git_commit, piece_bytes, row_segments, sha256, split_valid, write_split,
)
from ilc.tok4096 import SP4096_MODEL, source_rows

TASK_DIR = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206")
FULL_DIR = TASK_DIR / "results/sp4096_full"
AIC_DIR = TASK_DIR / "results/sp4096_aic"
SUITE_DIR = TASK_DIR / "results/bpe_r01_suite"
SCRATCH_DATA = Path("/dfs/user/vedanga/assignments/tokenizer_variations/data")
TRAIN_BIN = AIC_DIR / "sp4096_train_aic"
GRAPH_PATH = FULL_DIR / "graph_5m_min2.bin"
SPEC_PATH = FULL_DIR / "base_spec.txt"

SPECIALS = 4
STATE = {}


def load_base():
    proto = pb.ModelProto()
    proto.ParseFromString(SP4096_MODEL.read_bytes())
    chars = [x.piece for x in proto.pieces if x.type == 1 and len(x.piece) == 1]
    return proto, chars


def write_sp_model(base_proto: pb.ModelProto, chars: list[str], merged_pieces: list[str], out_path: Path):
    m = pb.ModelProto()
    m.CopyFrom(base_proto)
    del m.pieces[:]
    for p, sc, tp in (
        ("<pad>", 0.0, pb.ModelProto.SentencePiece.CONTROL),
        ("<s>", 0.0, pb.ModelProto.SentencePiece.CONTROL),
        ("</s>", 0.0, pb.ModelProto.SentencePiece.CONTROL),
        ("<unk>", 0.0, pb.ModelProto.SentencePiece.UNKNOWN),
    ):
        sp = m.pieces.add()
        sp.piece, sp.score, sp.type = p, sc, tp
    for b in range(256):
        sp = m.pieces.add()
        sp.piece = f"<0x{b:02X}>"
        sp.score = 0.0
        sp.type = pb.ModelProto.SentencePiece.BYTE
    for rank, pc in enumerate(merged_pieces):
        sp = m.pieces.add()
        sp.piece = pc
        sp.score = -float(rank)
        sp.type = pb.ModelProto.SentencePiece.NORMAL
    base_score = -float(len(merged_pieces))
    for i, ch in enumerate(chars):
        sp = m.pieces.add()
        sp.piece = ch
        sp.score = base_score - float(i)
        sp.type = pb.ModelProto.SentencePiece.NORMAL
    m.trainer_spec.vocab_size = len(m.pieces)
    out_path.write_bytes(m.SerializeToString())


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


def build_ds(model_path: Path, tag: str, n_rows: int, suffix: str, workers: int):
    ds_root = SCRATCH_DATA / f"{tag}_{suffix}"
    if (ds_root / "train/metadata.json").exists() and (ds_root / "val/metadata.json").exists():
        print(f"SKIP {ds_root.name}", flush=True)
        return
    t0 = time.time()
    vocab = exact_processor(model_path).get_piece_size()
    chunk = 1000 if n_rows <= 50_000 else 4000
    for split, nr, ch, extra in (
        ("val", None, 50, dict(data_seed=None, source_rows="all")),
        ("train", n_rows, chunk, dict(data_seed=42, source_rows=f"first {n_rows} rows of sp4096/train (= global_shuffle_prefix seed=42)")),
    ):
        rows, row_bytes, src = source_rows(split, nr)
        STATE["rows"] = rows
        spans = [(s, min(s + ch, len(rows))) for s in range(0, len(rows), ch)]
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
        meta = dict(
            pad_multiple=128, pad_id=PAD, bos_id=BOS, eos_id=EOS,
            git_commit=git_commit(), created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
            roundtrip_mismatches=0, retokenized=True,
            source_dataset=str(src), source_tokenizer=SP4096_MODEL.name,
            source_tokenizer_sha256=sha256(SP4096_MODEL), vocab_size=vocab,
            tag=tag, tokenizer=model_path.name, tokenizer_sha256=sha256(model_path),
            partial_utf8_edges=edges, **extra,
        )
        meta = write_split(ds_root / split, parts, np.concatenate(lengths), nbytes, meta)
        print(dict(ds=ds_root.name, split=split, vocab=vocab, seq_len=meta["seq_len"],
                   bpt=round(int(nbytes.sum()) / meta["num_tokens"], 4)), flush=True)
    print(f"BUILT {ds_root.name} in {round(time.time() - t0, 1)}s", flush=True)


def main():
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 48
    models_dir = AIC_DIR / "models_5m"
    m_4k = models_dir / "aic-BPE-D5p3e6.model"
    build_ds(m_4k, "sp4096-aic-BPE-D5p3e6-5m", 600_000, "r600k", min(24, threads))

    nm = "aic-BPE-D3p4e7"
    tsv = models_dir / f"{nm}.merges.tsv"
    log_p = models_dir / f"{nm}.train.log"
    m_16k = models_dir / f"{nm}.model"
    t0 = time.time()
    with log_p.open("w") as lf:
        subprocess.run(
            [
                str(TRAIN_BIN), str(GRAPH_PATH), str(SPEC_PATH), str(tsv), "20480",
                "3.400000e+07", "0.5", "1", "12.0", "2.0", "1", str(threads), "4096",
            ],
            stdout=lf, stderr=subprocess.STDOUT, check=True,
        )
    base_proto, chars = load_base()
    pcs = ["<pad>", "<s>", "</s>", "<unk>"] + [f"<0x{b:02X}>" for b in range(256)] + list(chars)
    merged = []
    for line in tsv.read_text().splitlines():
        a_s, b_s, _, _ = line.split("\t")
        pc = pcs[int(a_s)] + pcs[int(b_s)]
        pcs.append(pc)
        merged.append(pc)
    write_sp_model(base_proto, chars, merged, m_16k)
    v_star = SPECIALS + 256 + len(chars) + len(merged)
    shutil.copy2(m_16k, SUITE_DIR / "models" / f"aic_16k_{nm}.model")
    print(f"TRAINED {nm} V*={v_star} in {round(time.time() - t0, 1)}s", flush=True)

    tag = f"sp4096-{nm}-5m"
    build_ds(m_16k, tag, 30_000, "r30k", min(24, threads))
    build_ds(m_16k, tag, 600_000, "r600k", min(24, threads))


if __name__ == "__main__":
    main()
