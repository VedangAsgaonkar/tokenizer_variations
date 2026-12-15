import ctypes
import dataclasses
import gzip
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ilc.bytebase import NAME as BASE_NAME, SEQ_LEN, SPECIALS
from ilc.fineweb import CPU_EXCLUDE, FILENAME as FW_FILE, OUT_DIR as FW_DIR
from ilc.retokenize import BOS, EOS, PAD, git_commit, sha256, write_split
from ilc.submit import CPU_RAMBO, DATA, ROOT, submit_target

MAX_V = 1024
VOCAB = 1024
TOK_DIR = f"{ROOT}/byteit/tokenizers"
C_SRC = Path(__file__).with_name("_byteit.c")

MODES = {
    "bpe": 0,
    "min_ubpb": 1,
    "max_h0": 2,
    "max_renyi": 3,
    "max_pmi": 4,
    "min_bigram": 5,
    "low_pmi": 6,
}

SPECS = (
    dict(name="byte1024-bpe", mode="bpe", max_len=0, min_count=2, top_k=0, train_mb=100, eval_mb=0),
    dict(name="byte1024-mi", mode="min_ubpb", max_len=0, min_count=2, top_k=0, train_mb=100, eval_mb=0),
    dict(name="byte1024-maxh0", mode="max_h0", max_len=0, min_count=2, top_k=0, train_mb=100, eval_mb=0),
    dict(name="byte1024-renyi", mode="max_renyi", max_len=0, min_count=2, top_k=0, train_mb=100, eval_mb=0),
    dict(name="byte1024-L2", mode="bpe", max_len=2, min_count=2, top_k=0, train_mb=100, eval_mb=0),
    dict(name="byte1024-L3", mode="bpe", max_len=3, min_count=2, top_k=0, train_mb=100, eval_mb=0),
    dict(name="byte1024-pmi", mode="max_pmi", max_len=0, min_count=2_000, top_k=0, train_mb=100, eval_mb=0),
    dict(name="byte1024-lowpmi", mode="low_pmi", max_len=0, min_count=2, top_k=128, train_mb=100, eval_mb=0),
    dict(name="byte1024-minbg", mode="min_bigram", max_len=0, min_count=2, top_k=64, train_mb=15, eval_mb=5),
)

_LIB = None
_STATE = {}


def load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    digest = hashlib.sha256(C_SRC.read_bytes()).hexdigest()[:12]
    so = Path(tempfile.gettempdir()) / f"byteit_{digest}_{os.getuid()}.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}.tmp.so")
        subprocess.run(["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", str(C_SRC), "-o", str(tmp), "-lm"], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    lib.train_merges.argtypes = [
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.train_merges.restype = ctypes.c_int
    lib.encode_segments.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_int64),
    ]
    lib.encode_segments.restype = ctypes.c_int64
    lib.train_pure_merges.argtypes = [
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.train_pure_merges.restype = ctypes.c_int
    lib.train_it_merges.argtypes = [
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_int64, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.train_it_merges.restype = ctypes.c_int
    _LIB = lib
    return lib


def sample_fineweb(gz_path, target_bytes, stride=25):
    buf = bytearray()
    docs_seen = docs_kept = 0
    with gzip.open(gz_path, "rb") as f:
        rem = b""
        while len(buf) < target_bytes:
            chunk = f.read(4 << 20)
            if not chunk:
                break
            parts = (rem + chunk).split(b"\x00")
            rem = parts.pop()
            for doc in parts:
                if not doc:
                    continue
                if docs_seen % stride == 0:
                    buf.extend(doc)
                    buf.append(0)
                    docs_kept += 1
                    if len(buf) >= target_bytes:
                        break
                docs_seen += 1
    arr = np.frombuffer(buf[:target_bytes], dtype=np.uint8)
    seq = np.where(arr == 0, EOS, arr.astype(np.uint16) + SPECIALS).astype(np.uint16)
    return seq, docs_kept, docs_seen


class ByteMergeTok:
    def __init__(self, name, merges, meta=None):
        self.name = name
        self.merges = [(int(a), int(b)) for a, b in merges]
        self.meta = meta or {}
        self.vocab_size = SPECIALS + 256 + len(self.merges)
        self.rank = np.full((MAX_V, MAX_V), -1, dtype=np.int32)
        self.pieces = [None] * SPECIALS + [bytes([b]) for b in range(256)]
        for r, (a, b) in enumerate(self.merges):
            self.rank[a, b] = r
            self.pieces.append(self.pieces[a] + self.pieces[b])

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(name=self.name, vocab_size=self.vocab_size, specials=SPECIALS, merges=self.merges,
                       meta=self.meta)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=1) + "\n")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["name"], d["merges"], d.get("meta"))

    def encode_segments(self, segs):
        if not segs:
            return []
        lib = load_lib()
        flat = b"".join(segs)
        raw = np.frombuffer(flat, dtype=np.uint8)
        offs = np.zeros(len(segs) + 1, dtype=np.int64)
        np.cumsum([len(s) for s in segs], out=offs[1:])
        out = np.empty(len(raw) + 1, dtype=np.uint16)
        lens = np.empty(len(segs), dtype=np.int64)
        n = lib.encode_segments(
            raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            len(segs),
            self.rank.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        if n < 0:
            raise RuntimeError("encode_segments failed")
        res = []
        pos = 0
        for ln in lens.tolist():
            res.append(out[pos:pos + ln].tolist())
            pos += ln
        return res

    def decode(self, ids):
        return b"".join(self.pieces[i] for i in ids if i >= SPECIALS)


def train_one(spec, gz_path, out_dir, base_sample=None):
    t0 = time.time()
    total_mb = spec["train_mb"] + spec["eval_mb"]
    if base_sample is not None:
        seq = base_sample[0][:total_mb * 1_000_000].copy()
        kept, seen = base_sample[1], base_sample[2]
    else:
        stride = max(1, int(14_000 // total_mb))
        seq, kept, seen = sample_fineweb(gz_path, total_mb * 1_000_000, stride=stride)
    eval_start = spec["train_mb"] * 1_000_000 if spec["eval_mb"] else 0
    if eval_start:
        eos_pos = np.flatnonzero(seq[eval_start:] == EOS)
        if len(eos_pos):
            eval_start += int(eos_pos[0]) + 1
    n_merges = VOCAB - (SPECIALS + 256)
    out_a = np.empty(n_merges, dtype=np.uint16)
    out_b = np.empty(n_merges, dtype=np.uint16)
    out_c = np.empty(n_merges, dtype=np.int64)
    out_s = np.empty(n_merges, dtype=np.float64)
    lib = load_lib()
    made = lib.train_merges(
        seq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        len(seq),
        VOCAB,
        MODES[spec["mode"]],
        spec["max_len"],
        spec["min_count"],
        spec["top_k"],
        eval_start,
        out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if made != n_merges:
        raise RuntimeError(f"{spec['name']}: only made {made}/{n_merges} merges")
    merges = list(zip(out_a.tolist(), out_b.tolist()))
    meta = dict(
        spec=spec,
        fineweb_gz=str(gz_path),
        sample_bytes=int(len(seq)),
        sample_docs_kept=kept,
        sample_docs_seen=seen,
        eval_start=int(eval_start),
        first_merge=dict(a=merges[0][0], b=merges[0][1], count=int(out_c[0]), score=float(out_s[0])),
        last_merge=dict(a=merges[-1][0], b=merges[-1][1], count=int(out_c[-1]), score=float(out_s[-1])),
        elapsed_s=round(time.time() - t0, 2),
        git_commit=git_commit(),
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    tok = ByteMergeTok(spec["name"], merges, meta)
    path = Path(out_dir) / f"{spec['name']}.json"
    tok.save(path)
    lens = [len(p) for p in tok.pieces[SPECIALS + 256:]]
    print(dict(trained=spec["name"], path=str(path), max_piece_bytes=max(lens),
               mean_piece_bytes=round(float(np.mean(lens)), 2), elapsed_s=meta["elapsed_s"]), flush=True)
    return path


def byte260_row_segments(row):
    segs, cur = [], bytearray()
    for t in row[1:]:
        if t == EOS:
            segs.append(bytes(cur))
            cur = bytearray()
        else:
            cur.append(t - SPECIALS)
    segs.append(bytes(cur))
    return segs


def encode_worker_init(tok_paths, base_split_dir):
    _STATE["toks"] = {Path(p).stem: ByteMergeTok.load(p) for p in tok_paths}
    src = Path(base_split_dir)
    _STATE["tokens"] = np.memmap(src / "tokens.bin", dtype=np.uint16, mode="r")
    _STATE["offsets"] = np.load(src / "offsets.npy", mmap_mode="r")


def encode_chunk(span):
    start, stop = span
    tokens, offsets, toks = _STATE["tokens"], _STATE["offsets"], _STATE["toks"]
    row_segs = []
    flat_segs = []
    seg_counts = []
    rbytes = np.empty(stop - start, dtype=np.int32)
    for k, r in enumerate(range(start, stop)):
        segs = byte260_row_segments(tokens[int(offsets[r]):int(offsets[r + 1])].tolist())
        row_segs.append(segs)
        flat_segs.extend(segs)
        seg_counts.append(len(segs))
        rbytes[k] = sum(len(s) for s in segs)
    out = {}
    for name, tok in toks.items():
        enc_flat = tok.encode_segments(flat_segs)
        toks_list, lens = [], []
        idx = 0
        for segs, nseg in zip(row_segs, seg_counts):
            ids = [BOS]
            for j in range(nseg):
                if j:
                    ids.append(EOS)
                piece_ids = enc_flat[idx]
                if tok.decode(piece_ids) != segs[j]:
                    raise RuntimeError(f"{name}: round-trip mismatch in row {start + len(lens)}")
                ids.extend(piece_ids)
                idx += 1
            toks_list.append(np.asarray(ids, dtype=np.uint16))
            lens.append(len(ids))
        out[name] = (np.concatenate(toks_list), np.asarray(lens, dtype=np.int64))
    return start, out, rbytes


def kn_bigram_val_bpb(tr_toks, tr_offs, va_toks, va_offs, val_bytes, vocab=VOCAB, d=0.75):
    bg = np.zeros((vocab, vocab), dtype=np.int64)
    for r in range(len(tr_offs) - 1):
        row = tr_toks[int(tr_offs[r]):int(tr_offs[r + 1])]
        a, b = row[:-1], row[1:]
        m = (a >= SPECIALS) & (b >= SPECIALS)
        if m.any():
            np.add.at(bg, (a[m], b[m]), 1)
    row_sum = bg.sum(axis=1).astype(np.float64)
    n1_row = (bg > 0).sum(axis=1).astype(np.float64)
    n1_col = (bg > 0).sum(axis=0).astype(np.float64)
    total_types = float(n1_col.sum())
    uni_counts = np.bincount(tr_toks[tr_toks >= SPECIALS], minlength=vocab).astype(np.float64)
    p_cont = np.where(total_types > 0, (n1_col + 1e-6) / (total_types + 1e-6 * (vocab - SPECIALS)), 1.0 / (vocab - SPECIALS))
    lam = np.where(row_sum > 0, d * n1_row / np.maximum(row_sum, 1.0), 1.0)
    total_bits = 0.0
    n_pairs = 0
    oov_bg = 0
    low5_bg = 0
    oov_uni = 0
    n_uni = 0
    for r in range(len(va_offs) - 1):
        row = va_toks[int(va_offs[r]):int(va_offs[r + 1])]
        toks = row[row >= SPECIALS]
        n_uni += len(toks)
        oov_uni += int((uni_counts[toks] == 0).sum())
        a, b = row[:-1], row[1:]
        m = (a >= SPECIALS) & (b >= SPECIALS)
        if not m.any():
            continue
        aa, bb = a[m], b[m]
        c = bg[aa, bb]
        n_pairs += len(c)
        oov_bg += int((c == 0).sum())
        low5_bg += int((c <= 5).sum())
        rs = row_sum[aa]
        p = np.where(rs > 0, np.maximum(c - d, 0.0) / np.maximum(rs, 1.0) + lam[aa] * p_cont[bb], p_cont[bb])
        total_bits -= float(np.log2(np.maximum(p, 1e-12)).sum())
    return dict(
        kn_bigram_bpb=total_bits / val_bytes,
        kn_bigram_bits_per_tok=total_bits / max(n_pairs, 1),
        val_uni_oov_rate=oov_uni / max(n_uni, 1),
        val_bg_oov_rate=oov_bg / max(n_pairs, 1),
        val_bg_le5_rate=low5_bg / max(n_pairs, 1),
    )


def profile_split(tr_dir, va_dir, tr_rows=100_000, vocab=VOCAB):
    tr_toks = np.memmap(tr_dir / "tokens.bin", dtype=np.uint16, mode="r")
    tr_offs = np.load(tr_dir / "offsets.npy")[:tr_rows + 1]
    tr_bytes = int(np.load(tr_dir / "row_bytes.npy")[:tr_rows].astype(np.int64).sum())
    tr_slice = np.asarray(tr_toks[:int(tr_offs[-1])])
    c = np.bincount(tr_slice, minlength=vocab)[SPECIALS:].astype(np.float64)
    n = float(c.sum())
    p = c[c > 0] / n
    h0 = float(-(p * np.log2(p)).sum())
    h25 = float(np.log2((p ** 2.5).sum()) / -1.5)
    bpt = tr_bytes / n
    ranked = np.sort(c)[::-1].cumsum() / n
    va_toks = np.memmap(va_dir / "tokens.bin", dtype=np.uint16, mode="r")
    va_offs = np.load(va_dir / "offsets.npy")
    va_bytes = int(np.load(va_dir / "row_bytes.npy").astype(np.int64).sum())
    va_slice = np.asarray(va_toks[:int(va_offs[-1])])
    vc = np.bincount(va_slice, minlength=vocab)[SPECIALS:].astype(np.float64)
    vn = float(vc.sum())
    vp = vc[vc > 0] / vn
    vh0 = float(-(vp * np.log2(vp)).sum())
    vbpt = va_bytes / vn
    kn = kn_bigram_val_bpb(tr_slice, tr_offs, va_slice, va_offs, va_bytes, vocab=vocab)
    return dict(
        vocab=vocab,
        train_rows=tr_rows,
        train_bytes_per_tok=bpt,
        val_bytes_per_tok=vbpt,
        train_tokens_per_row=float(tr_offs[-1]) / tr_rows,
        train_H0=h0,
        val_H0=vh0,
        H0_eff=h0 / math.log2(vocab),
        train_H25=h25,
        H25_eff=h25 / math.log2(vocab),
        train_unigram_bpb=h0 / bpt,
        val_unigram_bpb=vh0 / vbpt,
        types_used=int((c > 0).sum()),
        types_90=int(np.searchsorted(ranked, 0.9) + 1),
        types_99=int(np.searchsorted(ranked, 0.99) + 1),
        p10_count=float(np.percentile(c, 10)),
        n_eff=n / (2.0 ** h0),
        **kn,
    )


def build_and_profile(
    fineweb_gz: str = f"{FW_DIR}/{FW_FILE}",
    tok_dir: str = TOK_DIR,
    out_root: str = DATA,
    report_dir: str = f"{ROOT}/byteit/profile",
    train_rows: int = 100_000,
    workers: int = 32,
    names: list = (),
    run_id: str = "",
) -> None:
    t0 = time.time()
    gz = Path(fineweb_gz).expanduser()
    tdir = Path(tok_dir).expanduser()
    tdir.mkdir(parents=True, exist_ok=True)
    rdir = Path(report_dir).expanduser()
    rdir.mkdir(parents=True, exist_ok=True)
    specs = [s for s in SPECS if not names or s["name"] in names]
    print(dict(run_id=run_id, node=os.uname().nodename, cpus=os.cpu_count(), specs=[s["name"] for s in specs],
               train_rows=train_rows), flush=True)
    load_lib()
    need_train = [s for s in specs if not (tdir / f"{s['name']}.json").exists()]
    base_sample = None
    if need_train:
        max_mb = max(s["train_mb"] + s["eval_mb"] for s in need_train)
        stride = max(1, int(14_000 // max_mb))
        ts = time.time()
        base_sample = sample_fineweb(gz, max_mb * 1_000_000, stride=stride)
        print(dict(sampled_fineweb_mb=round(len(base_sample[0]) / 1e6, 2), docs_kept=base_sample[1],
                   docs_seen=base_sample[2], stride=stride, elapsed_s=round(time.time() - ts, 1)), flush=True)
    tok_paths = []
    for spec in specs:
        p = tdir / f"{spec['name']}.json"
        if not p.exists():
            train_one(spec, gz, tdir, base_sample=base_sample)
        tok_paths.append(str(p))

    base_root = Path(out_root).expanduser() / BASE_NAME
    for split, nrows, chunk in (("val", None, 100), ("train", train_rows, 2000)):
        src = base_root / split
        offs = np.load(src / "offsets.npy", mmap_mode="r")
        n = len(offs) - 1 if nrows is None else min(nrows, len(offs) - 1)
        spans = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]
        parts = {Path(p).stem: [] for p in tok_paths}
        lens = {Path(p).stem: [] for p in tok_paths}
        rbytes = np.empty(n, dtype=np.int32)
        ts = time.time()
        with get_context("fork").Pool(workers, initializer=encode_worker_init, initargs=(tok_paths, str(src))) as pool:
            for k, (start, packed, rb) in enumerate(pool.imap(encode_chunk, spans)):
                rbytes[start:start + len(rb)] = rb
                for name, (t, ln) in packed.items():
                    parts[name].append(t)
                    lens[name].append(ln)
                if k % 10 == 0 or k == len(spans) - 1:
                    print(dict(split=split, chunk=k + 1, of=len(spans), rows=start + len(rb),
                               elapsed=round(time.time() - ts, 1)), flush=True)
        extra = dict(data_seed=None, source_rows="all") if split == "val" else dict(
            data_seed=42, source_rows=f"first {n} rows of {BASE_NAME}/train")
        for p in tok_paths:
            name = Path(p).stem
            meta = dict(
                pad_multiple=128, pad_id=PAD, bos_id=BOS, eos_id=EOS, git_commit=git_commit(),
                created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), roundtrip_mismatches=0, retokenized=True,
                source_dataset=str(src), vocab_size=VOCAB, tag=name, tokenizer=Path(p).name,
                tokenizer_sha256=sha256(p), **extra,
            )
            out_dir = Path(out_root).expanduser() / f"{name}_ctx{SEQ_LEN}" / split
            write_split(out_dir, parts[name], np.concatenate(lens[name]), rbytes, meta)

    scores = {}
    scores[BASE_NAME] = profile_split(base_root / "train", base_root / "val", tr_rows=train_rows, vocab=SPECIALS + 256)
    print(dict(profiled=BASE_NAME, **{k: round(v, 4) if isinstance(v, float) else v for k, v in scores[BASE_NAME].items()}),
          flush=True)
    for p in tok_paths:
        name = Path(p).stem
        droot = Path(out_root).expanduser() / f"{name}_ctx{SEQ_LEN}"
        scores[name] = profile_split(droot / "train", droot / "val", tr_rows=train_rows, vocab=VOCAB)
        print(dict(profiled=name, **{k: round(v, 4) if isinstance(v, float) else v for k, v in scores[name].items()}),
              flush=True)
    (rdir / "scorecard.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(dict(done=str(rdir / "scorecard.json"), elapsed=round(time.time() - t0, 1)), flush=True)


def submit(dry_run=True, train_rows=100_000, dependency=None):
    cpu = dataclasses.replace(CPU_RAMBO, nodelist=None, exclude=CPU_EXCLUDE, time="06:00:00", mem="96G",
                              cpus_per_task=32, dependency=dependency)
    return submit_target("byteit", f"build-profile-{train_rows}", "ilc.byteit:build_and_profile",
                         dict(train_rows=train_rows), cpu, dry_run=dry_run)


if __name__ == "__main__":
    import sys
    dry = sys.argv[1:2] != ["submit"]
    train_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
    dep = sys.argv[3] if len(sys.argv) > 3 else None
    job = submit(dry_run=dry, train_rows=train_rows, dependency=dep)
    if job is not None:
        print("build-profile", job.id, job.run_id, job.log, flush=True)
