import json
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from sentencepiece import sentencepiece_model_pb2 as pb

from ilc.byteit import kn_bigram_val_bpb
from ilc.fineweb import FILENAME as FW_FILE, OUT_DIR as FW_DIR
from ilc.puremerge import v_eff_ridge
from ilc.retokenize import BOS, EOS, byte_ids, exact_processor, piece_bytes, row_segments, split_valid
from ilc.tok4096 import SP4096_MODEL, source_rows

TASK_DIR = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206")
OUT_DIR = TASK_DIR / "results/sp4096_full"
BUILD_BIN = OUT_DIR / "sp4096_build_graph"
TRAIN_BIN = OUT_DIR / "sp4096_train_graph"
FW_GZ = Path(f"{FW_DIR}/{FW_FILE}").expanduser()

SPECIALS = 4
VOCAB = 4096
D_REF = 50_000_000.0

SPECS = (
    dict(name="sp4096-bpe-5m", w_m=1.0, w_s=0.0, w_s1=0.0, w_bg=0.0, split_only=1),
    dict(name="sp4096-s1only-5m", w_m=0.0, w_s=0.0, w_s1=1.0, w_bg=0.0, split_only=1),
    dict(name="sp4096-s1sp5e7-5m", w_m=0.0, w_s=0.0, w_s1=1.0, w_bg=5e-7, split_only=1),
    dict(name="sp4096-s1sp1e6-5m", w_m=0.0, w_s=0.0, w_s1=1.0, w_bg=1e-6, split_only=1),
)

_STATE = {}


def dump_base_spec(spec_path: Path):
    proto = pb.ModelProto()
    proto.ParseFromString(SP4096_MODEL.read_bytes())
    chars = [x.piece for x in proto.pieces if x.type == 1 and len(x.piece) == 1]
    lines = []
    for i, ch in enumerate(chars):
        tid = SPECIALS + 256 + i
        cp = ord(ch)
        if ch == "▁":
            cls, lead = 0, 1
        elif ch.isalpha():
            cls, lead = 1, 0
        elif ch.isdigit():
            cls, lead = 2, 0
        else:
            cls, lead = 3, 0
        lines.append(f"{tid} {cp} {cls} {lead}\n")
    spec_path.write_text("".join(lines))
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
    out_path.write_bytes(m.SerializeToString())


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
    tr_t, tr_o, mm_tr = encode_sp_segs(_STATE["tr_segs"], Path(model_path))
    va_t, va_o, mm_va = encode_sp_segs(_STATE["va_segs"], Path(model_path))
    tr_rb = _STATE["tr_rb"]
    va_bytes = int(_STATE["va_rb"].sum())
    n_tr = len(tr_rb)
    n_sm = min(15_000, n_tr)

    def metrics(nr):
        offs = tr_o[:nr + 1]
        sl = tr_t[:int(offs[-1])]
        tb = int(tr_rb[:nr].sum())
        c = np.bincount(sl, minlength=VOCAB)[SPECIALS:].astype(np.float64)
        n = float(c.sum())
        p = c[c > 0] / n
        h0 = float(-(p * np.log2(p)).sum())
        ct = tb / n
        kn = kn_bigram_val_bpb(sl, offs, va_t, va_o, va_bytes, vocab=VOCAB)
        arr = np.asarray(sl, dtype=np.int64)
        ends = offs[1:] - 1
        mask = np.ones(len(arr) - 1, dtype=bool)
        mask[ends[:-1]] = False
        a, b = arr[:-1][mask], arr[1:][mask]
        ok = (a >= SPECIALS) & (b >= SPECIALS)
        bg = np.unique(a[ok] * VOCAB + b[ok])
        return dict(
            c_T=ct, H0_bpb=h0 / ct, H1_bpb=kn["kn_bigram_bpb"],
            V_eff=v_eff_ridge(c, tb, ct, d=384),
            dist_bg=len(bg),
            dead_merges=int(np.sum(c[256:] == 0)),
            rare_lt50=int(np.sum((c[256:] > 0) & (c[256:] < 50))),
            val_bg_oov=kn["val_bg_oov_rate"],
        )

    m_sm = metrics(n_sm)
    m_full = metrics(n_tr)
    sp = exact_processor(Path(model_path))
    samples = [
        "The researchers demonstrated that tokenization significantly affects generalization in language models.",
        "In 2026, international organizations recommended carefully evaluating smaller vocabularies.",
    ]
    return dict(
        name=name, mm=mm_tr + mm_va,
        c_T=round(m_full["c_T"], 4), H0_bpb=round(m_full["H0_bpb"], 4),
        H1_bpb_full=round(m_full["H1_bpb"], 4), H1_bpb_small=round(m_sm["H1_bpb"], 4),
        Gap1=round(m_sm["H1_bpb"] - m_full["H1_bpb"], 4),
        V_eff_small=round(m_sm["V_eff"], 1), dist_bg_small=m_sm["dist_bg"],
        dead_small=m_sm["dead_merges"], rare50_small=m_sm["rare_lt50"],
        val_bg_oov_small=round(m_sm["val_bg_oov"], 4),
        seg_examples=[sp.encode_as_pieces(s) for s in samples],
    )


def main():
    max_docs = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    min_chunk_cnt = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    tag = f"{max_docs}" if max_docs > 0 else "5m"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    spec_path = OUT_DIR / "base_spec.txt"
    base_proto, chars = dump_base_spec(spec_path)
    graph_path = OUT_DIR / f"graph_{tag}_min{min_chunk_cnt}.bin"
    if not graph_path.exists():
        print(f"Building chunk+bigram graph ({tag}, min_cnt={min_chunk_cnt})...", flush=True)
        subprocess.run(
            [str(BUILD_BIN), str(FW_GZ), str(spec_path), str(graph_path), str(max_docs), str(min_chunk_cnt)],
            check=True,
        )
    else:
        print(f"Reusing cached graph: {graph_path}", flush=True)

    models_dir = OUT_DIR / f"models_{tag}"
    models_dir.mkdir(parents=True, exist_ok=True)
    per_job_threads = max(1, threads // len(SPECS))
    procs = []
    for sp_cfg in SPECS:
        nm = sp_cfg["name"] if tag == "5m" else sp_cfg["name"].replace("-5m", f"-{tag}")
        tsv = models_dir / f"{nm}.merges.tsv"
        if not tsv.exists():
            log_p = models_dir / f"{nm}.train.log"
            print(f"LAUNCHING {nm} (threads={per_job_threads}) -> {log_p}", flush=True)
            lf = log_p.open("w")
            p = subprocess.Popen(
                [
                    str(TRAIN_BIN), str(graph_path), str(spec_path), str(tsv), str(VOCAB),
                    str(sp_cfg["w_m"]), str(sp_cfg["w_s"]), str(sp_cfg["w_s1"]), str(sp_cfg["w_bg"]),
                    str(D_REF), str(sp_cfg["split_only"]), str(per_job_threads),
                ],
                stdout=lf, stderr=subprocess.STDOUT,
            )
            procs.append((nm, p, lf, time.time()))
    for nm, p, lf, ts in procs:
        rc = p.wait()
        lf.close()
        if rc != 0:
            raise RuntimeError(f"{nm} failed with rc={rc}")
        print(f"FINISHED {nm} in {round(time.time() - ts, 1)}s", flush=True)

    train_infos = []
    for sp_cfg in SPECS:
        nm = sp_cfg["name"] if tag == "5m" else sp_cfg["name"].replace("-5m", f"-{tag}")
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
        pos_idx = [i for i, s in enumerate(scores) if s >= 0.0]
        info = dict(
            name=nm, model=str(mpath),
            n_merges=len(merged), first_pos=pos_idx[0] if pos_idx else None,
            min_fw_cnt=min(counts), p10_fw_cnt=round(float(np.percentile(counts, 10)), 1),
            last_cnt=counts[-1], last_score=scores[-1],
            lead_sp=sum(1 for p in merged if p.startswith("▁")),
            nosp=sum(1 for p in merged if "▁" not in p),
            top15=merged[:15], mid15=merged[2000:2015], last15=merged[-15:],
        )
        train_infos.append(info)
        print(f"SAVED {nm:18s} fpos={info['first_pos']} "
              f"minC={info['min_fw_cnt']:6d} lead={info['lead_sp']:4d} nosp={info['nosp']:4d} "
              f"top10={info['top15'][:10]} last5={info['last15'][-5:]}", flush=True)

    sp0 = exact_processor(SP4096_MODEL)
    tbl0 = piece_bytes(sp0)
    tr_raw, tr_rb, _ = source_rows("train", 40_000)
    va_raw, va_rb, _ = source_rows("val", None)
    _STATE["tr_segs"] = [row_segments(r.tolist(), tbl0) for r in tr_raw]
    _STATE["va_segs"] = [row_segments(r.tolist(), tbl0) for r in va_raw]
    _STATE["tr_rb"] = tr_rb
    _STATE["va_rb"] = va_rb

    eval_jobs = [("sp4096-official", str(SP4096_MODEL))] + [(x["name"], x["model"]) for x in train_infos]
    with get_context("fork").Pool(min(len(eval_jobs), 8)) as pool:
        eval_rows = pool.map(eval_one, eval_jobs)

    by_name = {x["name"]: x for x in train_infos}
    merged_rows = []
    print(f"\n=== SCORECARD (tag={tag}, min_chunk_cnt={min_chunk_cnt}) ===", flush=True)
    print(f"{'name':18s} {'mm':>2s} {'c_T':>6s} {'H0/cT':>6s} {'H1_40k':>6s} {'Gap1':>6s} {'Veff':>6s} {'distBG':>7s} {'oov':>5s} {'dead':>4s} {'r<50':>4s} {'lead':>4s} {'minC':>6s}")
    for er in eval_rows:
        ti = by_name.get(er["name"], {})
        row = {**er, **ti}
        merged_rows.append(row)
        print(
            f"{er['name']:18s} {er['mm']:2d} {er['c_T']:6.3f} {er['H0_bpb']:6.3f} {er['H1_bpb_full']:6.3f} "
            f"{er['Gap1']:6.4f} {er['V_eff_small']:6.1f} {er['dist_bg_small']:7d} {er['val_bg_oov_small']*100:4.2f}% "
            f"{er['dead_small']:4d} {er['rare50_small']:4d} {str(ti.get('lead_sp', 2390)):>4s} {str(ti.get('min_fw_cnt', '-')):>6s}",
            flush=True,
        )
    print("\n=== SAMPLE SEGMENTATIONS ===", flush=True)
    for r in merged_rows:
        print(f"  {r['name']:18s} ({len(r['seg_examples'][0]):2d} tok): {'|'.join(r['seg_examples'][0])}", flush=True)

    sc_path = OUT_DIR / f"scorecard_{tag}.json"
    sc_path.write_text(json.dumps(dict(tag=tag, min_chunk_cnt=min_chunk_cnt, elapsed_s=round(time.time() - t0, 1), rows=merged_rows), indent=1) + "\n")
    print(f"\nALL DONE in {round(time.time() - t0, 1)}s -> {sc_path}", flush=True)


if __name__ == "__main__":
    main()
