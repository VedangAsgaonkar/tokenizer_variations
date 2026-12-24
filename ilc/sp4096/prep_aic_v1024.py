import json
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from sentencepiece import sentencepiece_model_pb2 as pb

from ilc.byteit import kn_bigram_val_bpb
from ilc.puremerge import v_eff_ridge
from ilc.retokenize import (
    BOS, EOS, PAD, byte_ids, exact_processor, git_commit, piece_bytes, row_segments, sha256, split_valid, write_split,
)
from ilc.tok4096 import SP4096_MODEL, source_rows

TASK_DIR = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206")
FULL_DIR = TASK_DIR / "results/sp4096_full"
AIC_DIR = TASK_DIR / "results/sp4096_aic"
MODELS_DIR = AIC_DIR / "models_5m"
OUT_ROOT = TASK_DIR / "data/sp4096_aic"
TRAIN_BIN = AIC_DIR / "sp4096_train_aic"
GRAPH_PATH = FULL_DIR / "graph_5m_min2.bin"
SPEC_PATH = FULL_DIR / "base_spec.txt"
BPE18_MODEL = TASK_DIR / "results/sp4096_bpe_r01/models_5m/bpe-r01-D1p8e6.model"

SPECIALS = 4
VOCAB_MAX = 4096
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


def merged_piece_set(model_path: Path):
    proto = pb.ModelProto()
    proto.ParseFromString(model_path.read_bytes())
    return {x.piece for x in proto.pieces if x.type == 1 and len(x.piece) > 1}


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
    return np.concatenate(parts), np.concatenate([[0], np.cumsum(np.concatenate(lengths))]), nbytes, meta


def main():
    d_val = float(sys.argv[1]) if len(sys.argv) > 1 else 3.2e5
    name = sys.argv[2] if len(sys.argv) > 2 else "aic-BPE-D3p2e5"
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    t0 = time.time()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tsv = MODELS_DIR / f"{name}.merges.tsv"
    log_p = MODELS_DIR / f"{name}.train.log"
    mpath = MODELS_DIR / f"{name}.model"

    with log_p.open("w") as lf:
        subprocess.run(
            [
                str(TRAIN_BIN), str(GRAPH_PATH), str(SPEC_PATH), str(tsv), str(VOCAB_MAX),
                f"{d_val:.6e}", "0.5", "1", "12.0", "2.0", "1", str(threads),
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
    write_sp_model(base_proto, chars, merged, mpath)
    v_star = SPECIALS + 256 + len(chars) + len(merged)
    print(f"TRAINED {name} V*={v_star} in {round(time.time() - t0, 1)}s", flush=True)

    tag = f"sp4096-{name}-5m"
    va_t, va_o, va_rb, _ = build_split(mpath, tag, "val", None, min(threads, 16), 50, dict(data_seed=None, source_rows="all"))
    tr_t, tr_o, tr_rb, _ = build_split(mpath, tag, "train", 30_000, min(threads, 16), 1000, dict(
        data_seed=42, source_rows="first 30000 rows of sp4096/train (= global_shuffle_prefix seed=42)",
    ))

    sp = exact_processor(mpath)
    sp_id = sp.piece_to_id("▁")
    c_full = np.bincount(tr_t, minlength=v_star).astype(np.float64)
    c = c_full[SPECIALS:]
    n = float(c.sum())
    tb = int(tr_rb.sum())
    ct = tb / n
    p = c[c > 0] / n
    h0 = float(-(p * np.log2(p)).sum())
    kn = kn_bigram_val_bpb(tr_t, tr_o, va_t, va_o, int(va_rb.sum()), vocab=v_star)
    arr = np.asarray(tr_t, dtype=np.int64)
    tr_ns = arr[(arr >= SPECIALS) & (arr != sp_id)]
    va_arr = np.asarray(va_t, dtype=np.int64)
    va_ns = va_arr[(va_arr >= SPECIALS) & (va_arr != sp_id)]
    skip_bg = np.unique(tr_ns[:-1] * v_star + tr_ns[1:])
    va_skip_bg = va_ns[:-1] * v_star + va_ns[1:]
    skip_oov = float(1.0 - np.isin(va_skip_bg, skip_bg).mean())
    pset = merged_piece_set(mpath)
    b18 = merged_piece_set(BPE18_MODEL)
    summary = dict(
        name=name, tag=tag, V_star=v_star, c_T=round(ct, 4), H0_bpb=round(h0 / ct, 4),
        H1_30k=round(kn["kn_bigram_bpb"], 4), V_eff_30k=round(v_eff_ridge(c, tb, ct, d=384), 1),
        p_sp=round(float(c_full[sp_id] / n), 4), dead_30k=int(np.sum(c[256:] == 0)),
        skip_bg_30k=len(skip_bg), skip_oov_30k=round(skip_oov, 4),
        jacc_bpe18=round(len(pset & b18) / max(1, len(pset | b18)), 4),
        ds_dir=str(OUT_ROOT / f"{tag}_r30k"), elapsed_s=round(time.time() - t0, 1),
    )
    (AIC_DIR / f"prep_{name}.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
