import json
import shutil
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from sentencepiece import sentencepiece_model_pb2 as pb

from ilc.puremerge import v_eff_ridge
from ilc.retokenize import (
    BOS, EOS, PAD, byte_ids, exact_processor, git_commit, piece_bytes, row_segments, sha256, split_valid, write_split,
)
from ilc.tok4096 import SP4096_MODEL, source_rows

TASK_DIR = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206")
FULL_DIR = TASK_DIR / "results/sp4096_full"
AIC_DIR = TASK_DIR / "results/sp4096_aic"
BIC_DIR = TASK_DIR / "results/sp4096_bpe_r01"
SUITE_DIR = TASK_DIR / "results/bpe_r01_suite"
DATA_SUITE_DIR = TASK_DIR / "data/bpe_r01_suite"
TRAIN_BIN = AIC_DIR / "sp4096_train_aic"
GRAPH_PATH = FULL_DIR / "graph_5m_min2.bin"
SPEC_PATH = FULL_DIR / "base_spec.txt"
TOK_DIR = Path("/dfs/user/vedanga/assignments/tokenizer_variations/tokenizers")

SPECIALS = 4
V_PRIOR = 4096
B0_BITS = 12.0

NEW_AIC_SPECS = (
    dict(name="aic-BPE-D4p6e6", D=4.6e6, v_cap=6144, target=4096),
    dict(name="aic-BPE-D5p3e6", D=5.3e6, v_cap=6144, target=4096),
    dict(name="aic-BPE-D2p2e7", D=2.2e7, v_cap=20480, target=16384),
    dict(name="aic-BPE-D3p0e7", D=3.0e7, v_cap=20480, target=16384),
    dict(name="aic-BPE-D4p0e7", D=4.0e7, v_cap=20480, target=16384),
)

_STATE = {}
_RSTATE = {}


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


def jaccard(a: set, b: set):
    return len(a & b) / max(1, len(a | b))


def encode_sp_segs(segs_list, model_path: Path):
    sp = exact_processor(model_path)
    bids = byte_ids(sp)
    tbl = piece_bytes(sp)
    toks, lens = [], []
    mm = 0
    for segs in segs_list:
        out = [BOS]
        for k, seg in enumerate(segs):
            if k:
                out.append(EOS)
            head, mid, tail = split_valid(seg)
            out.extend(bids[x] for x in head)
            if mid:
                out.extend(sp.encode(mid.decode("utf-8")))
            out.extend(bids[x] for x in tail)
        if row_segments(out, tbl) != segs:
            mm += 1
        toks.append(np.asarray(out, dtype=np.uint16))
        lens.append(len(out))
    t_all = np.concatenate(toks)
    offs = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=offs[1:])
    return t_all, offs, mm


def kn_bigram_sparse(tr_toks, tr_offs, va_toks, va_offs, val_bytes, vocab, d=0.75):
    arr = np.asarray(tr_toks, dtype=np.int64)
    ends = tr_offs[1:] - 1
    mask = np.ones(len(arr) - 1, dtype=bool)
    mask[ends[:-1]] = False
    a, b = arr[:-1][mask], arr[1:][mask]
    ok = (a >= SPECIALS) & (b >= SPECIALS)
    a, b = a[ok], b[ok]
    keys = a * vocab + b
    uniq, cnts = np.unique(keys, return_counts=True)
    ua = uniq // vocab
    ub = uniq % vocab
    row_tot = np.bincount(ua, weights=cnts, minlength=vocab).astype(np.float64)
    n1p = np.bincount(ua, minlength=vocab).astype(np.float64)
    cont = np.bincount(ub, minlength=vocab).astype(np.float64)
    total_types = float(len(uniq))
    p_kn = np.maximum(cont, 1e-12) / max(total_types, 1.0)
    lam = np.where(row_tot > 0, (d * n1p) / np.maximum(row_tot, 1.0), 1.0)

    va = np.asarray(va_toks, dtype=np.int64)
    vends = va_offs[1:] - 1
    vmask = np.ones(len(va) - 1, dtype=bool)
    vmask[vends[:-1]] = False
    va_a, va_b = va[:-1][vmask], va[1:][vmask]
    vok = (va_a >= SPECIALS) & (va_b >= SPECIALS)
    va_a, va_b = va_a[vok], va_b[vok]
    vkeys = va_a * vocab + va_b
    idx = np.searchsorted(uniq, vkeys)
    found = (idx < len(uniq)) & (uniq[np.minimum(idx, len(uniq) - 1)] == vkeys)
    vc = np.where(found, cnts[np.minimum(idx, len(uniq) - 1)], 0.0)
    rt = row_tot[va_a]
    p = np.where(rt > 0, np.maximum(vc - d, 0.0) / np.maximum(rt, 1.0) + lam[va_a] * p_kn[va_b], p_kn[va_b])
    bits = float(-np.log2(np.maximum(p, 1e-30)).sum())
    return dict(kn_bigram_bpb=bits / val_bytes, dist_bg=len(uniq), val_bg_oov=float(1.0 - found.mean()))


def eval_one(args):
    name, model_path, ref_key = args
    mp = Path(model_path)
    tr_t, tr_o, mm_tr = encode_sp_segs(_STATE["tr_segs"], mp)
    va_t, va_o, mm_va = encode_sp_segs(_STATE["va_segs"], mp)
    tr_rb = _STATE["tr_rb"]
    va_bytes = int(_STATE["va_rb"].sum())
    n_tr = len(tr_rb)
    n_sm = min(15_000, n_tr)
    sp = exact_processor(mp)
    v_tok = sp.get_piece_size()
    sp_id = sp.piece_to_id("▁")
    lens_arr = np.array([len(sp.id_to_piece(i)) for i in range(v_tok)], dtype=np.float64)

    def metrics(nr):
        offs = tr_o[:nr + 1]
        sl = tr_t[:int(offs[-1])]
        tb = int(tr_rb[:nr].sum())
        c_full = np.bincount(sl, minlength=v_tok).astype(np.float64)
        c = c_full[SPECIALS:]
        n = float(c.sum())
        p = c[c > 0] / n
        h0 = float(-(p * np.log2(p)).sum())
        ct = tb / n
        p_sp = float(c_full[sp_id] / n)
        c_nosp = c_full.copy()
        c_nosp[:SPECIALS] = 0.0
        c_nosp[sp_id] = 0.0
        frac_ge5 = float(c_nosp[lens_arr >= 5].sum() / max(1.0, c_nosp.sum()))
        kn = kn_bigram_sparse(sl, offs, va_t, va_o, va_bytes, vocab=v_tok)
        arr = np.asarray(sl, dtype=np.int64)
        tr_ns = arr[(arr >= SPECIALS) & (arr != sp_id)]
        va_arr = np.asarray(va_t, dtype=np.int64)
        va_ns = va_arr[(va_arr >= SPECIALS) & (va_arr != sp_id)]
        skip_bg = np.unique(tr_ns[:-1] * v_tok + tr_ns[1:])
        va_skip_bg = va_ns[:-1] * v_tok + va_ns[1:]
        skip_oov = float(1.0 - np.isin(va_skip_bg, skip_bg).mean())
        return dict(
            c_T=ct, H0_bpb=h0 / ct, H1_bpb=kn["kn_bigram_bpb"],
            V_eff=v_eff_ridge(c, tb, ct, d=384), skip_bg=len(skip_bg),
            skip_oov=skip_oov, p_sp=p_sp, frac_ge5=frac_ge5,
            dead_merges=int(np.sum(c[256:] == 0)),
        )

    m_sm = metrics(n_sm)
    m_full = metrics(n_tr)
    pset = merged_piece_set(mp)
    ref_set = _STATE["ref_sets"][ref_key]
    return dict(
        name=name, model=str(mp), scale=ref_key, V_star=v_tok, mm=mm_tr + mm_va,
        c_T=round(m_full["c_T"], 4), H0_bpb=round(m_full["H0_bpb"], 4),
        H1_bpb_full=round(m_full["H1_bpb"], 4), Gap1=round(m_sm["H1_bpb"] - m_full["H1_bpb"], 4),
        V_eff_small=round(m_sm["V_eff"], 1), skip_bg_small=m_sm["skip_bg"],
        skip_oov_small=round(m_sm["skip_oov"], 4), p_sp=round(m_full["p_sp"], 4),
        frac_ge5=round(m_full["frac_ge5"], 4), dead_small=m_sm["dead_merges"],
        jacc_sp=round(jaccard(pset, ref_set), 4),
        lead_sp=sum(1 for p in pset if p.startswith("▁")),
    )


def init_retok_worker(model_path):
    _RSTATE["table0"] = piece_bytes(exact_processor(SP4096_MODEL))
    sp = exact_processor(Path(model_path))
    _RSTATE["sp"] = sp
    _RSTATE["vocab"] = sp.get_piece_size()
    _RSTATE["tbl"] = piece_bytes(sp)
    _RSTATE["bids"] = byte_ids(sp)


def work_retok_chunk(span):
    start, stop = span
    rows = _RSTATE["rows"][start:stop]
    tbl0 = _RSTATE["table0"]
    sp, tbl, bids, vocab = _RSTATE["sp"], _RSTATE["tbl"], _RSTATE["bids"], _RSTATE["vocab"]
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


def retok_dataset(model_path: Path, tag: str, out_root: Path, workers: int):
    ds_root = out_root / f"{tag}_r30k"
    if (ds_root / "train/metadata.json").exists() and (ds_root / "val/metadata.json").exists():
        tr_m = json.loads((ds_root / "train/metadata.json").read_text())
        va_m = json.loads((ds_root / "val/metadata.json").read_text())
        return dict(ds_dir=str(ds_root), vocab=tr_m["vocab_size"], seq_len=max(tr_m["seq_len"], va_m["seq_len"]),
                    train_tokens=tr_m["num_tokens"], cached=True)
    vocab = exact_processor(model_path).get_piece_size()
    metas = {}
    for split, n_rows, chunk, extra in (
        ("val", None, 50, dict(data_seed=None, source_rows="all")),
        ("train", 30_000, 1000, dict(data_seed=42, source_rows="first 30000 rows of sp4096/train (= global_shuffle_prefix seed=42)")),
    ):
        rows, row_bytes, src = source_rows(split, n_rows)
        _RSTATE["rows"] = rows
        spans = [(s, min(s + chunk, len(rows))) for s in range(0, len(rows), chunk)]
        parts, lengths = [], []
        nbytes = np.empty(len(rows), dtype=np.int64)
        edges = 0
        with get_context("fork").Pool(workers, initializer=init_retok_worker, initargs=(str(model_path),)) as pool:
            for start, t_arr, l_arr, nb, e in pool.imap(work_retok_chunk, spans):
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
        metas[split] = write_split(ds_root / split, parts, np.concatenate(lengths), nbytes, meta)
    return dict(
        ds_dir=str(ds_root), vocab=vocab,
        seq_len=max(metas["train"]["seq_len"], metas["val"]["seq_len"]),
        train_tokens=metas["train"]["num_tokens"], cached=False,
    )


def main():
    total_threads = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    max_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    per_job_threads = max(1, total_threads // max_workers)

    t0 = time.time()
    SUITE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_SUITE_DIR.mkdir(parents=True, exist_ok=True)
    aic_models_dir = AIC_DIR / "models_5m"
    aic_models_dir.mkdir(parents=True, exist_ok=True)
    bic_models_dir = BIC_DIR / "models_5m"

    subprocess.run(
        ["gcc", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra",
         str(TASK_DIR / "scripts/sp4096_train_aic.c"), "-o", str(TRAIN_BIN), "-lm"],
        check=True,
    )

    base_proto, chars = load_base()
    n_base = SPECIALS + 256 + len(chars)

    queue = list(NEW_AIC_SPECS)
    running = []
    while queue or running:
        while queue and len(running) < max_workers:
            cfg = queue.pop(0)
            nm = cfg["name"]
            tsv = aic_models_dir / f"{nm}.merges.tsv"
            log_p = aic_models_dir / f"{nm}.train.log"
            lf = log_p.open("w")
            p = subprocess.Popen(
                [
                    str(TRAIN_BIN), str(GRAPH_PATH), str(SPEC_PATH), str(tsv), str(cfg["v_cap"]),
                    f"{cfg['D']:.6e}", "0.5", "1", str(B0_BITS), "2.0", "1",
                    str(per_job_threads), str(V_PRIOR),
                ],
                stdout=lf, stderr=subprocess.STDOUT,
            )
            running.append((nm, p, lf, time.time()))
        time.sleep(2.0)
        still = []
        for nm, p, lf, ts in running:
            rc = p.poll()
            if rc is None:
                still.append((nm, p, lf, ts))
            else:
                lf.close()
                if rc != 0:
                    raise RuntimeError(f"{nm} failed with rc={rc}")
                print(f"FINISHED {nm} in {round(time.time() - ts, 1)}s", flush=True)
        running = still

    trained_by_target = {4096: [], 16384: []}
    new_eval_jobs = []
    for cfg in NEW_AIC_SPECS:
        nm = cfg["name"]
        tsv = aic_models_dir / f"{nm}.merges.tsv"
        mpath = aic_models_dir / f"{nm}.model"
        pcs = ["<pad>", "<s>", "</s>", "<unk>"] + [f"<0x{b:02X}>" for b in range(256)] + list(chars)
        merged = []
        for line in tsv.read_text().splitlines():
            a_s, b_s, _, _ = line.split("\t")
            pc = pcs[int(a_s)] + pcs[int(b_s)]
            pcs.append(pc)
            merged.append(pc)
        write_sp_model(base_proto, chars, merged, mpath)
        v_star = n_base + len(merged)
        ref_key = f"sp{cfg['target']}"
        trained_by_target[cfg["target"]].append((abs(v_star - cfg["target"]), v_star, nm, mpath))
        new_eval_jobs.append((nm, str(mpath), ref_key))
        print(f"SAVED {nm:16s} V*={v_star:5d}", flush=True)

    best_aic_4k = sorted(trained_by_target[4096])[0]
    best_aic_16k = sorted(trained_by_target[16384])[0]

    sp0 = exact_processor(SP4096_MODEL)
    tbl0 = piece_bytes(sp0)
    tr_raw, tr_rb, _ = source_rows("train", 40_000)
    va_raw, va_rb, _ = source_rows("val", None)
    _STATE["tr_segs"] = [row_segments(r.tolist(), tbl0) for r in tr_raw]
    _STATE["va_segs"] = [row_segments(r.tolist(), tbl0) for r in va_raw]
    _STATE["tr_rb"] = tr_rb
    _STATE["va_rb"] = va_rb
    _STATE["ref_sets"] = {
        "sp1024": merged_piece_set(TOK_DIR / "fineweb_1024_bpe.model"),
        "sp4096": merged_piece_set(TOK_DIR / "fineweb_4096_bpe.model"),
        "sp16384": merged_piece_set(TOK_DIR / "fineweb_16384_bpe.model"),
    }

    eval_jobs = [
        ("sp1024", str(TOK_DIR / "fineweb_1024_bpe.model"), "sp1024"),
        ("bpe-r01-D1p8e6", str(bic_models_dir / "bpe-r01-D1p8e6.model"), "sp1024"),
        ("aic-BPE-D3p2e5", str(aic_models_dir / "aic-BPE-D3p2e5.model"), "sp1024"),
        ("sp4096", str(TOK_DIR / "fineweb_4096_bpe.model"), "sp4096"),
        ("bpe-r01-D3e7", str(bic_models_dir / "bpe-r01-D3e7.model"), "sp4096"),
        ("sp16384", str(TOK_DIR / "fineweb_16384_bpe.model"), "sp16384"),
        ("bpe-r01-D2p7e8", str(bic_models_dir / "bpe-r01-D2p7e8.model"), "sp16384"),
    ] + new_eval_jobs

    with get_context("fork").Pool(processes=min(len(eval_jobs), total_threads)) as pool:
        rows = pool.map(eval_one, eval_jobs)

    (SUITE_DIR / "scorecard_suite.json").write_text(json.dumps(dict(elapsed_s=round(time.time() - t0, 1), rows=rows), indent=2))

    suite_models_dir = SUITE_DIR / "models"
    suite_models_dir.mkdir(parents=True, exist_ok=True)
    suite_specs = [
        ("bic_1k", "bpe-r01-D1p8e6", bic_models_dir / "bpe-r01-D1p8e6.model", TASK_DIR / "data/sp4096_bpe_r01"),
        ("bic_4k", "bpe-r01-D3e7", bic_models_dir / "bpe-r01-D3e7.model", DATA_SUITE_DIR),
        ("bic_16k", "bpe-r01-D2p7e8", bic_models_dir / "bpe-r01-D2p7e8.model", DATA_SUITE_DIR),
        ("aic_1k", "aic-BPE-D3p2e5", aic_models_dir / "aic-BPE-D3p2e5.model", TASK_DIR / "data/sp4096_aic"),
        ("aic_4k", best_aic_4k[2], best_aic_4k[3], DATA_SUITE_DIR),
        ("aic_16k", best_aic_16k[2], best_aic_16k[3], DATA_SUITE_DIR),
    ]
    manifest = {}
    retok_workers = min(24, total_threads)
    for slot, nm, mpath, droot in suite_specs:
        dst_model = suite_models_dir / f"{slot}_{nm}.model"
        shutil.copy2(mpath, dst_model)
        tag = f"sp4096-{nm}-5m"
        rinfo = retok_dataset(mpath, tag, droot, retok_workers)
        manifest[slot] = dict(name=nm, tag=tag, model=str(dst_model), src_model=str(mpath), **rinfo)
        print(f"READY {slot:7s} {nm:16s} V*={rinfo['vocab']:5d} seq_len={rinfo['seq_len']:4d} ds={rinfo['ds_dir']}", flush=True)

    (SUITE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n=== FULL BIC vs AIC BPE-R01 (a0=2) 3-SCALE SCORECARD ({round(time.time() - t0, 1)}s) ===", flush=True)
    print(f"{'name':16s} {'scale':>7s} {'V*':>5s} {'mm':>2s} {'c_T':>5s} {'p(sp)':>5s} {'lead':>5s} {'H0bpb':>5s} {'H1_40':>5s} {'Gap1':>6s} {'Veff':>6s} {'dead':>5s} {'skipBG':>8s} {'sOOV':>5s} {'jSP':>4s}", flush=True)
    for r in rows:
        print(
            f"{r['name']:16s} {r['scale']:>7s} {r['V_star']:5d} {r['mm']:2d} {r['c_T']:5.3f} {r['p_sp']*100:4.1f}% "
            f"{r['lead_sp']:5d} {r['H0_bpb']:5.3f} {r['H1_bpb_full']:5.3f} "
            f"{r['Gap1']:6.4f} {r['V_eff_small']:6.0f} {r['dead_small']:5d} {r['skip_bg_small']:8d} "
            f"{r['skip_oov_small']*100:4.2f}% {r['jacc_sp']:4.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
