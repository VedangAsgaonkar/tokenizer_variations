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
DIR_DIR = TASK_DIR / "results/sp4096_dirichlet"
OUT_DIR = TASK_DIR / "results/sp4096_dirichlet_r0"
TRAIN_BIN = OUT_DIR / "sp4096_train_dirichlet_r0"
GRAPH_PATH = FULL_DIR / "graph_5m_min2.bin"
SPEC_PATH = FULL_DIR / "base_spec.txt"

SPECIALS = 4
VOCAB_MAX = 4096

SPECS = (
    dict(name="dir-D1e7-a1", D=1e7, c=0.5, alpha0=1.0, stop=1),
    dict(name="dir-D1e7-a2", D=1e7, c=0.5, alpha0=2.0, stop=1),
    dict(name="dir-D1e7-a4", D=1e7, c=0.5, alpha0=4.0, stop=1),
    dict(name="dir-D3e7-a1", D=3e7, c=0.5, alpha0=1.0, stop=1),
    dict(name="dir-D3e7-a2", D=3e7, c=0.5, alpha0=2.0, stop=1),
    dict(name="dir-D3e7-a4", D=3e7, c=0.5, alpha0=4.0, stop=1),
)

REFS = (
    ("sp4096-dir-D1e7-5m", str(DIR_DIR / "models_5m/sp4096-dir-D1e7-5m.model")),
    ("sp4096-dir-D3e7-5m", str(DIR_DIR / "models_5m/sp4096-dir-D3e7-5m.model")),
    ("sp4096-s1sp1e6-5m", str(FULL_DIR / "models_5m/sp4096-s1sp1e6-5m.model")),
    ("sp4096-official", str(SP4096_MODEL)),
)

_STATE = {}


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
            c_T=ct, H0_tok=h0, H0_bpb=h0 / ct,
            H1_bpb=kn["kn_bigram_bpb"], H1_tok=kn["kn_bigram_bpb"] * ct,
            V_eff=v_eff_ridge(c, tb, ct, d=384),
            dist_bg=len(bg),
            skip_bg=len(skip_bg),
            skip_oov=skip_oov,
            p_sp=p_sp,
            frac_ge5=frac_ge5,
            dead_merges=int(np.sum(c[256:] == 0)),
            rare_lt50=int(np.sum((c[256:] > 0) & (c[256:] < 50))),
            val_bg_oov=kn["val_bg_oov_rate"],
        )

    m_sm = metrics(n_sm)
    m_full = metrics(n_tr)
    pset = merged_piece_set(mp)
    samples = [
        "The researchers demonstrated that tokenization significantly affects generalization in language models.",
        "In 2026, international organizations recommended carefully evaluating smaller vocabularies.",
    ]
    return dict(
        name=name, model=str(mp), V_star=v_tok, mm=mm_tr + mm_va,
        c_T=round(m_full["c_T"], 4),
        H0_tok=round(m_full["H0_tok"], 3),
        H1_tok=round(m_full["H1_tok"], 3),
        H0_bpb=round(m_full["H0_bpb"], 4),
        H1_bpb_full=round(m_full["H1_bpb"], 4),
        H1_bpb_small=round(m_sm["H1_bpb"], 4),
        Gap1=round(m_sm["H1_bpb"] - m_full["H1_bpb"], 4),
        V_eff_small=round(m_sm["V_eff"], 1),
        dist_bg_small=m_sm["dist_bg"],
        skip_bg_small=m_sm["skip_bg"],
        skip_oov_small=round(m_sm["skip_oov"], 4),
        p_sp=round(m_full["p_sp"], 4),
        frac_ge5=round(m_full["frac_ge5"], 4),
        dead_small=m_sm["dead_merges"],
        rare50_small=m_sm["rare_lt50"],
        val_bg_oov_small=round(m_sm["val_bg_oov"], 4),
        jacc_d1e7=round(jaccard(pset, _STATE["d1e7_set"]), 4),
        jacc_smpl=round(jaccard(pset, _STATE["smpl_set"]), 4),
        lead_sp=sum(1 for p in pset if p.startswith("▁")),
        n_2ch_sp=sum(1 for p in pset if p.startswith("▁") and len(p) == 2),
        seg_examples=[sp.encode_as_pieces(s) for s in samples],
    )


def main():
    total_threads = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    max_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    per_job_threads = max(1, total_threads // max_workers)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models_dir = OUT_DIR / "models_5m"
    models_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    subprocess.run(
        ["gcc", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra",
         str(TASK_DIR / "scripts/sp4096_train_dirichlet_r0.c"), "-o", str(TRAIN_BIN), "-lm"],
        check=True,
    )

    base_proto, chars = load_base()
    n_base = SPECIALS + 256 + len(chars)

    queue = []
    for cfg in SPECS:
        tsv = models_dir / f"{cfg['name']}.merges.tsv"
        done_flag = models_dir / f"{cfg['name']}.done"
        if done_flag.exists() and tsv.exists():
            print(f"CACHED {cfg['name']}", flush=True)
        else:
            queue.append(cfg)

    running = []
    while queue or running:
        while queue and len(running) < max_workers:
            cfg = queue.pop(0)
            nm = cfg["name"]
            tsv = models_dir / f"{nm}.merges.tsv"
            log_p = models_dir / f"{nm}.train.log"
            print(f"LAUNCHING {nm} (threads={per_job_threads}) -> {log_p}", flush=True)
            lf = log_p.open("w")
            p = subprocess.Popen(
                [
                    str(TRAIN_BIN), str(GRAPH_PATH), str(SPEC_PATH), str(tsv), str(VOCAB_MAX),
                    f"{cfg['D']:.6e}", str(cfg["c"]), str(cfg["alpha0"]), str(cfg["stop"]), str(per_job_threads),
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
                (models_dir / f"{nm}.done").write_text("ok\n")
                print(f"FINISHED {nm} in {round(time.time() - ts, 1)}s", flush=True)
        running = still

    train_infos = {}
    for cfg in SPECS:
        nm = cfg["name"]
        tsv = models_dir / f"{nm}.merges.tsv"
        mpath = models_dir / f"{nm}.model"
        pcs = ["<pad>", "<s>", "</s>", "<unk>"] + [f"<0x{b:02X}>" for b in range(256)] + list(chars)
        merged, counts, scores = [], [], []
        for line in tsv.read_text().splitlines():
            a_s, b_s, k_s, sc_s = line.split("\t")
            pc = pcs[int(a_s)] + pcs[int(b_s)]
            pcs.append(pc)
            merged.append(pc)
            counts.append(int(k_s))
            scores.append(float(sc_s))
        write_sp_model(base_proto, chars, merged, mpath)
        v_star = n_base + len(merged)
        info = dict(
            name=nm, model=str(mpath), cfg=cfg,
            n_merges=len(merged), V_star=v_star,
            min_fw_cnt=min(counts) if counts else 0,
            p10_fw_cnt=round(float(np.percentile(counts, 10)), 1) if counts else 0.0,
            last_cnt=counts[-1] if counts else 0,
            last_score=scores[-1] if scores else 0.0,
            lead_sp=sum(1 for p in merged if p.startswith("▁")),
            top15=merged[:15], last15=merged[-15:],
        )
        train_infos[nm] = info
        print(
            f"SAVED {nm:16s} V*={v_star:4d} minC={info['min_fw_cnt']:6d} "
            f"lastC={info['last_cnt']:6d} lead={info['lead_sp']:4d}",
            flush=True,
        )

    (OUT_DIR / "train_infos.json").write_text(json.dumps(train_infos, indent=2))

    sp0 = exact_processor(SP4096_MODEL)
    tbl0 = piece_bytes(sp0)
    tr_raw, tr_rb, _ = source_rows("train", 40_000)
    va_raw, va_rb, _ = source_rows("val", None)
    _STATE["tr_segs"] = [row_segments(r.tolist(), tbl0) for r in tr_raw]
    _STATE["va_segs"] = [row_segments(r.tolist(), tbl0) for r in va_raw]
    _STATE["tr_rb"] = tr_rb
    _STATE["va_rb"] = va_rb
    _STATE["d1e7_set"] = merged_piece_set(DIR_DIR / "models_5m/sp4096-dir-D1e7-5m.model")
    _STATE["smpl_set"] = merged_piece_set(FULL_DIR / "models_5m/sp4096-s1sp1e6-5m.model")

    jobs = list(REFS) + [(cfg["name"], str(models_dir / f"{cfg['name']}.model")) for cfg in SPECS]
    n_eval_workers = min(len(jobs), total_threads)
    with get_context("fork").Pool(processes=n_eval_workers) as pool:
        rows = pool.map(eval_one, jobs)

    (OUT_DIR / "scorecard_r0.json").write_text(json.dumps(dict(elapsed_s=round(time.time() - t0, 1), rows=rows), indent=2))
    print(f"\n=== SCORECARD ({round(time.time() - t0, 1)}s) ===", flush=True)
    hdr = f"{'name':20s} {'V*':>4s} {'mm':>2s} {'c_T':>6s} {'p(sp)':>6s} {'V_eff':>6s} {'dead':>5s} {'rare':>5s} {'Gap1':>7s} {'skipBG':>7s} {'skipOOV':>8s} {'ge5':>6s}"
    print(hdr, flush=True)
    for r in rows:
        print(
            f"{r['name']:20s} {r['V_star']:4d} {r['mm']:2d} {r['c_T']:6.3f} {r['p_sp']*100:5.1f}% "
            f"{r['V_eff_small']:6.0f} {r['dead_small']:5d} {r['rare50_small']:5d} "
            f"{r['Gap1']:7.4f} {r['skip_bg_small']:7d} {r['skip_oov_small']*100:7.2f}% {r['frac_ge5']*100:5.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
