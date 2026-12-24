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
from ilc.retokenize import BOS, EOS, byte_ids, exact_processor, piece_bytes, row_segments, split_valid
from ilc.tok4096 import SP4096_MODEL, source_rows

TASK_DIR = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206")
FULL_DIR = TASK_DIR / "results/sp4096_full"
R0_DIR = TASK_DIR / "results/sp4096_dirichlet_r0"
J0_DIR = TASK_DIR / "results/sp4096_j0"
OUT_DIR = TASK_DIR / "results/sp4096_bpe_r01"
TRAIN_BIN = OUT_DIR / "sp4096_train_bpe_r01"
GRAPH_PATH = FULL_DIR / "graph_5m_min2.bin"
SPEC_PATH = FULL_DIR / "base_spec.txt"

SPECIALS = 4
VOCAB_MAX = 4096
B0_BITS = 12.0

SPECS = (
    dict(name="bpe-r0-D2p5e4", D=2.5e4, c=0.5, b0=B0_BITS, w1=0.0, alpha0=1.0, stop=1),
    dict(name="bpe-r0-D8e4", D=8.0e4, c=0.5, b0=B0_BITS, w1=0.0, alpha0=1.0, stop=1),
    dict(name="bpe-r0-D3e5", D=3.0e5, c=0.5, b0=B0_BITS, w1=0.0, alpha0=1.0, stop=1),
    dict(name="bpe-r01-D1e6", D=1.0e6, c=0.5, b0=B0_BITS, w1=1.0, alpha0=2.0, stop=1),
    dict(name="bpe-r01-D3e6", D=3.0e6, c=0.5, b0=B0_BITS, w1=1.0, alpha0=2.0, stop=1),
    dict(name="bpe-r01-D3e6-a1", D=3.0e6, c=0.5, b0=B0_BITS, w1=1.0, alpha0=1.0, stop=1),
    dict(name="bpe-r01-D1e7", D=1.0e7, c=0.5, b0=B0_BITS, w1=1.0, alpha0=2.0, stop=1),
    dict(name="bpe-r01-D3e7", D=3.0e7, c=0.5, b0=B0_BITS, w1=1.0, alpha0=2.0, stop=1),
)

_STATE = {}


def load_base():
    proto = pb.ModelProto()
    proto.ParseFromString(SP4096_MODEL.read_bytes())
    chars = [x.piece for x in proto.pieces if x.type == 1 and len(x.piece) == 1]
    bpe_merged = sorted(
        [(x.score, x.piece) for x in proto.pieces if x.type == 1 and len(x.piece) > 1],
        key=lambda t: -t[0],
    )
    return proto, chars, [p for _, p in bpe_merged]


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


def eval_one(args):
    name, model_path = args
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
        kn = kn_bigram_val_bpb(sl, offs, va_t, va_o, va_bytes, vocab=v_tok)
        arr = np.asarray(sl, dtype=np.int64)
        ends = offs[1:] - 1
        mask = np.ones(len(arr) - 1, dtype=bool)
        mask[ends[:-1]] = False
        a, b = arr[:-1][mask], arr[1:][mask]
        ok = (a >= SPECIALS) & (b >= SPECIALS)
        bg = np.unique(a[ok] * v_tok + b[ok])
        tr_ns = arr[(arr >= SPECIALS) & (arr != sp_id)]
        va_arr = np.asarray(va_t, dtype=np.int64)
        va_ns = va_arr[(va_arr >= SPECIALS) & (va_arr != sp_id)]
        skip_bg = np.unique(tr_ns[:-1] * v_tok + tr_ns[1:])
        va_skip_bg = va_ns[:-1] * v_tok + va_ns[1:]
        skip_oov = float(1.0 - np.isin(va_skip_bg, skip_bg).mean())
        return dict(
            c_T=ct, H0_bpb=h0 / ct,
            H1_bpb=kn["kn_bigram_bpb"],
            V_eff=v_eff_ridge(c, tb, ct, d=384),
            dist_bg=len(bg),
            skip_bg=len(skip_bg),
            skip_oov=skip_oov,
            p_sp=p_sp,
            frac_ge5=frac_ge5,
            dead_merges=int(np.sum(c[256:] == 0)),
            rare_lt50=int(np.sum((c[256:] > 0) & (c[256:] < 50))),
        )

    m_sm = metrics(n_sm)
    m_full = metrics(n_tr)
    pset = merged_piece_set(mp)
    bpe_match = set(_STATE["bpe_merged"][:len(pset)])
    samples = [
        "The researchers demonstrated that tokenization significantly affects generalization in language models.",
    ]
    return dict(
        name=name, model=str(mp), V_star=v_tok, mm=mm_tr + mm_va,
        c_T=round(m_full["c_T"], 4),
        H0_bpb=round(m_full["H0_bpb"], 4),
        H1_bpb_full=round(m_full["H1_bpb"], 4),
        Gap1=round(m_sm["H1_bpb"] - m_full["H1_bpb"], 4),
        V_eff_small=round(m_sm["V_eff"], 1),
        skip_bg_small=m_sm["skip_bg"],
        skip_oov_small=round(m_sm["skip_oov"], 4),
        p_sp=round(m_full["p_sp"], 4),
        frac_ge5=round(m_full["frac_ge5"], 4),
        dead_small=m_sm["dead_merges"],
        rare50_small=m_sm["rare_lt50"],
        jacc_bpe_sameV=round(jaccard(pset, bpe_match), 4),
        lead_sp=sum(1 for p in pset if p.startswith("▁")),
        n_2ch_sp=sum(1 for p in pset if p.startswith("▁") and len(p) == 2),
        seg_examples=[sp.encode_as_pieces(s) for s in samples],
    )


def main():
    total_threads = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    max_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    per_job_threads = max(1, total_threads // max_workers)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models_dir = OUT_DIR / "models_5m"
    models_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    subprocess.run(
        ["gcc", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra",
         str(TASK_DIR / "scripts/sp4096_train_bpe_r01.c"), "-o", str(TRAIN_BIN), "-lm"],
        check=True,
    )

    base_proto, chars, bpe_merged = load_base()
    n_base = SPECIALS + 256 + len(chars)

    queue = list(SPECS)
    running = []
    while queue or running:
        while queue and len(running) < max_workers:
            cfg = queue.pop(0)
            nm = cfg["name"]
            tsv = models_dir / f"{nm}.merges.tsv"
            log_p = models_dir / f"{nm}.train.log"
            lf = log_p.open("w")
            p = subprocess.Popen(
                [
                    str(TRAIN_BIN), str(GRAPH_PATH), str(SPEC_PATH), str(tsv), str(VOCAB_MAX),
                    f"{cfg['D']:.6e}", str(cfg["c"]), str(cfg["b0"]), str(cfg["w1"]),
                    str(cfg["alpha0"]), str(cfg["stop"]), str(per_job_threads),
                ],
                stdout=lf, stderr=subprocess.STDOUT,
            )
            running.append((nm, p, lf, time.time()))
        time.sleep(1.5)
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

    train_infos = {}
    new_models = []
    for cfg in SPECS:
        nm = cfg["name"]
        tsv = models_dir / f"{nm}.merges.tsv"
        mpath = models_dir / f"{nm}.model"
        pcs = ["<pad>", "<s>", "</s>", "<unk>"] + [f"<0x{b:02X}>" for b in range(256)] + list(chars)
        merged, counts = [], []
        for line in tsv.read_text().splitlines():
            a_s, b_s, k_s, _ = line.split("\t")
            pc = pcs[int(a_s)] + pcs[int(b_s)]
            pcs.append(pc)
            merged.append(pc)
            counts.append(int(k_s))
        write_sp_model(base_proto, chars, merged, mpath)
        v_star = n_base + len(merged)
        train_infos[nm] = dict(
            name=nm, V_star=v_star, n_merges=len(merged),
            minC=min(counts) if counts else 0,
            p05C=sorted(counts)[len(counts) // 20] if counts else 0,
            lead=sum(1 for p in merged if p.startswith("▁")),
            top10=merged[:10], last10=merged[-10:],
        )
        new_models.append((nm, str(mpath)))
        print(f"SAVED {nm:16s} V*={v_star:4d} lead={train_infos[nm]['lead']:4d} minC={train_infos[nm]['minC']:6d} top8={merged[:8]}", flush=True)

    (OUT_DIR / "train_infos.json").write_text(json.dumps(train_infos, indent=2))

    sp0 = exact_processor(SP4096_MODEL)
    tbl0 = piece_bytes(sp0)
    tr_raw, tr_rb, _ = source_rows("train", 40_000)
    va_raw, va_rb, _ = source_rows("val", None)
    _STATE["tr_segs"] = [row_segments(r.tolist(), tbl0) for r in tr_raw]
    _STATE["va_segs"] = [row_segments(r.tolist(), tbl0) for r in va_raw]
    _STATE["tr_rb"] = tr_rb
    _STATE["va_rb"] = va_rb
    _STATE["bpe_merged"] = bpe_merged

    refs = [
        ("j0-D3e4", str(J0_DIR / "models_5m/j0-D3e4.model")),
        ("bpe-V1024", str(J0_DIR / "models_5m/bpe-V1024.model")),
        ("bpe-V2048", str(J0_DIR / "models_5m/bpe-V2048.model")),
        ("dir-D1e7-a2", str(R0_DIR / "models_5m/dir-D1e7-a2.model")),
        ("sp4096_smpl", str(FULL_DIR / "models_5m/sp4096-s1sp1e6-5m.model")),
    ]
    jobs = new_models + refs
    with get_context("fork").Pool(processes=min(len(jobs), total_threads)) as pool:
        rows = pool.map(eval_one, jobs)

    (OUT_DIR / "scorecard_bpe_r01.json").write_text(json.dumps(dict(elapsed_s=round(time.time() - t0, 1), rows=rows), indent=2))
    print(f"\n=== BPE + R0 / R0+R1 SCORECARD ({round(time.time() - t0, 1)}s) ===", flush=True)
    print(f"{'name':16s} {'V*':>4s} {'mm':>2s} {'c_T':>5s} {'p(sp)':>5s} {'2ch':>3s} {'lead':>4s} {'H0bpb':>5s} {'H1_40':>5s} {'Gap1':>6s} {'Veff':>5s} {'dead':>4s} {'skipBG':>7s} {'sOOV':>5s} {'jBPE':>5s}", flush=True)
    for r in rows:
        print(
            f"{r['name']:16s} {r['V_star']:4d} {r['mm']:2d} {r['c_T']:5.3f} {r['p_sp']*100:4.1f}% "
            f"{r['n_2ch_sp']:3d} {r['lead_sp']:4d} {r['H0_bpb']:5.3f} {r['H1_bpb_full']:5.3f} "
            f"{r['Gap1']:6.4f} {r['V_eff_small']:5.0f} {r['dead_small']:4d} {r['skip_bg_small']:7d} "
            f"{r['skip_oov_small']*100:4.2f}% {r['jacc_bpe_sameV']:5.2f}",
            flush=True,
        )
    print("\n=== SAMPLE SEGMENTATIONS ===", flush=True)
    for r in rows:
        print(f"  {r['name']:16s} ({len(r['seg_examples'][0]):2d} tok): {'|'.join(r['seg_examples'][0])}", flush=True)


if __name__ == "__main__":
    main()
