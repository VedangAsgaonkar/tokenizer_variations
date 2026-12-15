import ctypes
import dataclasses
import json
import math
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ilc.bytebase import NAME as BASE_NAME, SEQ_LEN, SPECIALS
from ilc.byteit import (
    VOCAB,
    ByteMergeTok,
    encode_chunk,
    encode_worker_init,
    kn_bigram_val_bpb,
    load_lib,
    sample_fineweb,
)
from ilc.fineweb import CPU_EXCLUDE, FILENAME as FW_FILE, OUT_DIR as FW_DIR
from ilc.retokenize import BOS, EOS, PAD, git_commit, sha256, write_split
from ilc.submit import CPU_RAMBO, DATA, ROOT, submit_target

TOK_DIR = f"{ROOT}/puremerge/tokenizers"
PROFILE_DIR = f"{ROOT}/puremerge/profile"
D_REF_RATIO = 512.0 / (10_000 * 1024)
SAMPLE_MB = 20

PURE_MODES = {
    "dM": 0,
    "dS": 1,
    "dM_dS": 2,
    "max_dV": 3,
    "min_dV": 4,
    "dM_dV": 5,
    "dS1": 10,
    "suffixKL": 11,
    "dS1_dM": 12,
    "dM_dS1": 13,
}

SPECS = (
    dict(name="pm1024-bpe", mode="dM", param=0.0, scale_param=False, objective="min Delta M"),
    dict(name="pm1024-h0hi", mode="dM_dS", param=0.5, scale_param=False, objective="min(Delta M - 0.5*Delta S)"),
    dict(name="pm1024-h1lo", mode="dS1_dM", param=2.0, scale_param=False, objective="min(Delta S_1 - 2.0*Delta M)"),
    dict(name="pm1024-h1hi", mode="dM_dS1", param=0.5, scale_param=False, objective="min(Delta M - 0.5*Delta S_1)"),
    dict(name="pm1024-vlo", mode="dM_dV", param=5.7220458984375e-4, scale_param=True,
         objective="min(Delta M / B + 5.722e-4*Delta V_eff)"),
)

_TRAIN_STATE = {}


def train_pure_one(spec, seq, gz_path, out_dir, sample_meta):
    t0 = time.time()
    work = seq.copy()
    n_merges = VOCAB - (SPECIALS + 256)
    out_a = np.empty(n_merges, dtype=np.uint16)
    out_b = np.empty(n_merges, dtype=np.uint16)
    out_c = np.empty(n_merges, dtype=np.int64)
    out_s = np.empty(n_merges, dtype=np.float64)
    n_bytes = float(len(work))
    d_eff = D_REF_RATIO * n_bytes
    param = spec["param"] * n_bytes if spec["scale_param"] else spec["param"]
    lib = load_lib()
    made = lib.train_pure_merges(
        work.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        len(work),
        VOCAB,
        PURE_MODES[spec["mode"]],
        param,
        d_eff,
        out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if made != n_merges:
        raise RuntimeError(f"{spec['name']}: train_pure_merges returned {made} (expected {n_merges})")
    merges = list(zip(out_a.tolist(), out_b.tolist()))
    meta = dict(
        spec=spec,
        fineweb_gz=str(gz_path),
        sample_bytes=int(len(work)),
        sample_docs_kept=sample_meta["docs_kept"],
        sample_docs_seen=sample_meta["docs_seen"],
        sample_stride=sample_meta["stride"],
        d_eff=d_eff,
        effective_param=param,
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
    top10 = [tok.pieces[SPECIALS + 256 + i].decode("latin1") for i in range(10)]
    print(dict(trained=spec["name"], path=str(path), max_piece_bytes=max(lens),
               mean_piece_bytes=round(float(np.mean(lens)), 2), top10=top10, elapsed_s=meta["elapsed_s"]),
          flush=True)
    return str(path)


def _train_worker(spec):
    return train_pure_one(
        spec,
        _TRAIN_STATE["seq"],
        _TRAIN_STATE["gz"],
        _TRAIN_STATE["out_dir"],
        _TRAIN_STATE["meta"],
    )


def v_eff_ridge(counts, total_bytes, c_t, d):
    p = counts[counts > 0] / float(counts.sum())
    gamma = c_t * d / total_bytes
    return float(np.sum(p / (p + gamma)))


def profile_pure(name, tok_path, data_root, vocab=VOCAB):
    tok = ByteMergeTok.load(tok_path)
    tr_dir = data_root / "train"
    va_dir = data_root / "val"
    tr_toks = np.memmap(tr_dir / "tokens.bin", dtype=np.uint16, mode="r")
    tr_offs = np.load(tr_dir / "offsets.npy")
    tr_rb = np.load(tr_dir / "row_bytes.npy").astype(np.int64)
    va_toks = np.asarray(np.memmap(va_dir / "tokens.bin", dtype=np.uint16, mode="r"))
    va_offs = np.load(va_dir / "offsets.npy")
    va_bytes = int(np.load(va_dir / "row_bytes.npy").astype(np.int64).sum())
    tr_meta = json.loads((tr_dir / "metadata.json").read_text())

    by_n = {}
    for nrows in (10_000, 16_000, 100_000):
        n_use = min(nrows, len(tr_offs) - 1)
        offs = tr_offs[:n_use + 1]
        sl = np.asarray(tr_toks[:int(offs[-1])])
        tb = int(tr_rb[:n_use].sum())
        c = np.bincount(sl, minlength=vocab)[SPECIALS:].astype(np.float64)
        n = float(c.sum())
        p = c[c > 0] / n
        h0 = float(-(p * np.log2(p)).sum())
        h25 = float(np.log2((p ** 2.5).sum()) / -1.5)
        ct = tb / n
        kn = kn_bigram_val_bpb(sl, offs, va_toks, va_offs, va_bytes, vocab=vocab)
        by_n[nrows] = dict(
            rows=n_use,
            bytes=tb,
            c_T=ct,
            H0=h0,
            H25=h25,
            H0_bpb=h0 / ct,
            H1_bpb=kn["kn_bigram_bpb"],
            V_eff_d512=v_eff_ridge(c, tb, ct, d=512),
            V_eff_d384=v_eff_ridge(c, tb, ct, d=384),
            branch_1p2=(2.0 ** (ct * 1.2)) / ct,
            types_used=int((c > 0).sum()),
            val_bg_oov=kn["val_bg_oov_rate"],
        )

    all_lens = np.diff(tr_offs)
    return dict(
        name=name,
        vocab=vocab,
        train_rows_encoded=int(len(tr_offs) - 1),
        mean_tokens_per_row=float(all_lens.mean()),
        p99_tokens_per_row=float(np.percentile(all_lens, 99)),
        max_tokens_per_row=int(all_lens.max()),
        padded_context=int(tr_meta.get("seq_len", ((int(all_lens.max()) + 127) // 128) * 128)),
        c_T=by_n[100_000]["c_T"],
        H0=by_n[100_000]["H0"],
        H25=by_n[100_000]["H25"],
        H0_bpb=by_n[100_000]["H0_bpb"],
        H1_bpb_100k=by_n[100_000]["H1_bpb"],
        H1_bpb_16k=by_n[16_000]["H1_bpb"],
        H1_bpb_10k=by_n[10_000]["H1_bpb"],
        Gap1_10k_100k=by_n[10_000]["H1_bpb"] - by_n[100_000]["H1_bpb"],
        Gap1_16k_100k=by_n[16_000]["H1_bpb"] - by_n[100_000]["H1_bpb"],
        V_eff_10k_d512=by_n[10_000]["V_eff_d512"],
        V_eff_16k_d384=by_n[16_000]["V_eff_d384"],
        V_eff_100k_d512=by_n[100_000]["V_eff_d512"],
        branch_1p2=by_n[100_000]["branch_1p2"],
        types_used_10k=by_n[10_000]["types_used"],
        types_used_16k=by_n[16_000]["types_used"],
        types_used_100k=by_n[100_000]["types_used"],
        top15=[tok.pieces[SPECIALS + 256 + i].decode("latin1") for i in range(15)],
        by_n=by_n,
    )


def conditioning(rows, cols):
    X = np.array([[r[c] for c in cols] for r in rows], dtype=np.float64)
    Z = (X - X.mean(0)) / X.std(0)
    cond = float(np.linalg.cond(Z))
    C = np.corrcoef(Z, rowvar=False)
    vifs = dict(zip(cols, np.diag(np.linalg.inv(C)).tolist()))
    return dict(cond=cond, vif=vifs)


def build_and_profile(
    fineweb_gz: str = f"{FW_DIR}/{FW_FILE}",
    tok_dir: str = TOK_DIR,
    out_root: str = DATA,
    report_dir: str = PROFILE_DIR,
    sample_mb: int = SAMPLE_MB,
    train_rows: int = 500_000,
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
    print(dict(run_id=run_id, node=os.uname().nodename, cpus=os.cpu_count(),
               specs=[s["name"] for s in specs], sample_mb=sample_mb, train_rows=train_rows), flush=True)
    load_lib()

    need_train = [s for s in specs if not (tdir / f"{s['name']}.json").exists()]
    if need_train:
        stride = max(1, int(14_000 // sample_mb))
        ts = time.time()
        seq, kept, seen = sample_fineweb(gz, sample_mb * 1_000_000, stride=stride)
        print(dict(sampled_fineweb_mb=round(len(seq) / 1e6, 2), docs_kept=kept,
                   docs_seen=seen, stride=stride, elapsed_s=round(time.time() - ts, 1)), flush=True)
        _TRAIN_STATE["seq"] = seq
        _TRAIN_STATE["gz"] = str(gz)
        _TRAIN_STATE["out_dir"] = str(tdir)
        _TRAIN_STATE["meta"] = dict(docs_kept=kept, docs_seen=seen, stride=stride)
        n_proc = min(len(need_train), max(1, workers))
        with get_context("fork").Pool(n_proc) as pool:
            pool.map(_train_worker, need_train)
        _TRAIN_STATE.clear()

    tok_paths = [str(tdir / f"{s['name']}.json") for s in specs]

    base_root = Path(out_root).expanduser() / BASE_NAME
    for split, nrows, chunk in (("val", None, 100), ("train", train_rows, 5000)):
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

    profile_all(tok_dir=str(tdir), out_root=out_root, report_dir=str(rdir),
                sample_mb=sample_mb, train_rows=train_rows, names=[s["name"] for s in specs])
    print(dict(elapsed_total=round(time.time() - t0, 1)), flush=True)


def profile_all(
    tok_dir: str = TOK_DIR,
    out_root: str = DATA,
    report_dir: str = PROFILE_DIR,
    sample_mb: int = SAMPLE_MB,
    train_rows: int = 500_000,
    names: list = (),
) -> dict:
    t0 = time.time()
    tdir = Path(tok_dir).expanduser()
    rdir = Path(report_dir).expanduser()
    rdir.mkdir(parents=True, exist_ok=True)
    specs = [s for s in SPECS if not names or s["name"] in names]
    rows = []
    for s in specs:
        name = s["name"]
        p = tdir / f"{name}.json"
        droot = Path(out_root).expanduser() / f"{name}_ctx{SEQ_LEN}"
        r = profile_pure(name, p, droot, vocab=VOCAB)
        rows.append(r)
        print(dict(
            profiled=name, c_T=round(r["c_T"], 4), H0=round(r["H0"], 3), H25=round(r["H25"], 3),
            H0_bpb=round(r["H0_bpb"], 4), H1_100k=round(r["H1_bpb_100k"], 4),
            Gap1_10k=round(r["Gap1_10k_100k"], 4), Gap1_16k=round(r["Gap1_16k_100k"], 4),
            Veff_10k=round(r["V_eff_10k_d512"], 1), Veff_16k=round(r["V_eff_16k_d384"], 1),
            Branch=round(r["branch_1p2"], 3), types_16k=r["types_used_16k"],
            mean_tok=round(r["mean_tokens_per_row"], 1), p99_tok=round(r["p99_tokens_per_row"], 1),
        ), flush=True)

    cond = {}
    if len(rows) >= 4:
        cond["model1_full"] = conditioning(rows, ["H0_bpb", "H1_bpb_100k", "c_T"])
        cond["model1_A"] = conditioning(rows, ["H0_bpb", "H1_bpb_100k"])
        cond["model1_B"] = conditioning(rows, ["H0_bpb", "c_T"])
        cond["model2_10k_full"] = conditioning(rows, ["V_eff_10k_d512", "branch_1p2", "Gap1_10k_100k"])
        cond["model2_10k_2reg"] = conditioning(rows, ["V_eff_10k_d512", "branch_1p2"])
        cond["model2_16k_full"] = conditioning(rows, ["V_eff_16k_d384", "branch_1p2", "Gap1_16k_100k"])
        cond["model2_16k_2reg"] = conditioning(rows, ["V_eff_16k_d384", "branch_1p2"])

    payload = dict(sample_mb=sample_mb, train_rows=train_rows, rows=rows, conditioning=cond)
    (rdir / "scorecard.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(dict(done=str(rdir / "scorecard.json"), conditioning=cond, elapsed=round(time.time() - t0, 1)), flush=True)
    return payload


def submit(dry_run=True, train_rows=500_000, sample_mb=SAMPLE_MB, dependency=None):
    cpu = dataclasses.replace(CPU_RAMBO, nodelist=None, exclude=CPU_EXCLUDE, time="04:00:00", mem="96G",
                              cpus_per_task=32, dependency=dependency)
    return submit_target("puremerge", f"build-pm1024-{sample_mb}mb-{train_rows}", "ilc.puremerge:build_and_profile",
                         dict(train_rows=train_rows, sample_mb=sample_mb), cpu, dry_run=dry_run)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["profile"]:
        profile_all()
        raise SystemExit(0)
    dry = sys.argv[1:2] != ["submit"]
    train_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 500_000
    sample_mb = int(sys.argv[3]) if len(sys.argv) > 3 else SAMPLE_MB
    dep = sys.argv[4] if len(sys.argv) > 4 else None
    job = submit(dry_run=dry, train_rows=train_rows, sample_mb=sample_mb, dependency=dep)
    if job is not None:
        print("build-pm1024", job.id, job.run_id, job.log, flush=True)
