import ctypes
import dataclasses
import json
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
from ilc.puremerge import D_REF_RATIO, SAMPLE_MB, v_eff_ridge
from ilc.retokenize import BOS, EOS, PAD, git_commit, sha256, write_split
from ilc.submit import CPU_RAMBO, DATA, ROOT, submit_target

OUT_DIR = f"{ROOT}/itdesign"
D_REF_32K = 32_729_909.0
H_REF = 1.2

CANDIDATES = (
    dict(
        name="pm1024-it-ldata",
        w_m=0.0, w_s=0.0558, w_s1=0.0940, w_ct=0.0753, w_br=0.0196, w_bg=6e-8, w_v=0.0,
        note="Exact fitted d6 L_data gradient (full c_T + Branch + dK_bg)",
    ),
    dict(
        name="pm1024-it-ldata-mid",
        w_m=0.0, w_s=0.0558, w_s1=0.0940, w_ct=0.035, w_br=0.010, w_bg=1e-7, w_v=0.0,
        note="Moderate c_T/Branch penalty + dK_bg (keeps delta<0 across merges)",
    ),
    dict(
        name="pm1024-it-h1bg",
        w_m=0.0, w_s=0.0558, w_s1=0.0940, w_ct=0.0, w_br=0.0, w_bg=2e-7, w_v=0.0,
        note="Fitted (H0/cT, H1/cT) + bigram-split penalty dK_bg",
    ),
    dict(
        name="pm1024-it-h1bg-hi",
        w_m=0.0, w_s=0.0558, w_s1=0.0940, w_ct=0.0, w_br=0.0, w_bg=1e-6, w_v=0.0,
        note="Fitted (H0/cT, H1/cT) + strong bigram-split penalty dK_bg",
    ),
    dict(
        name="pm1024-it-s0s1",
        w_m=0.0, w_s=0.0558, w_s1=0.0940, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0,
        note="Pure lag-MI approximation objective (0.0558 dS + 0.0940 dS1)",
    ),
    dict(
        name="pm1024-it-s1only",
        w_m=0.0, w_s=0.0, w_s1=0.0940, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0,
        note="Pure contextual suffix+prefix KL (min dS1)",
    ),
    dict(
        name="pm1024-it-c25-s1",
        w_m=0.08, w_s=0.0558, w_s1=0.0940, w_ct=0.0, w_br=0.0, w_bg=1e-7, w_v=0.0,
        note="Matched-c_T to BPE (~2.4-2.5) optimizing H0/cT + H1/cT + dK_bg",
    ),
    dict(
        name="pm1024-it-c25-bg",
        w_m=0.15, w_s=0.0558, w_s1=0.0940, w_ct=0.0, w_br=0.0, w_bg=5e-7, w_v=0.0,
        note="Matched-c_T to BPE (~2.4-2.5) with stronger dK_bg simplicity bias",
    ),
)

CROSSOVER_CANDIDATES = (
    dict(
        name="pm1024-expr-p35",
        w_m=0.0, w_s=0.0558, w_s1=0.0940, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0, p_exp=0.35,
        note="Role 1 T_expr: contextual expressivity weighted toward sharp medium-freq KL (p=0.35)",
    ),
    dict(
        name="pm1024-expr-p55",
        w_m=0.0, w_s=0.0558, w_s1=0.0940, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0, p_exp=0.55,
        note="Role 1 T_expr: stronger per-occurrence contextual KL (p=0.55)",
    ),
    dict(
        name="pm1024-simp-lo",
        w_m=0.0, w_s=0.0558, w_s1=0.0940, w_ct=0.35, w_br=0.08, w_bg=2e-7, w_v=0.0, p_exp=0.0,
        note="Role 2 T_simp: strong compression/branching simplicity bias (target c_T ~1.25-1.35)",
    ),
    dict(
        name="pm1024-simp-bg",
        w_m=0.0, w_s=0.0558, w_s1=0.0940, w_ct=0.20, w_br=0.05, w_bg=5e-7, w_v=0.0, p_exp=0.0,
        note="Role 2 T_simp: bigram-splitting + branching simplicity bias",
    ),
)

CLEAN_SIMP_CANDIDATES = (
    dict(name="pm1024-kl-0p5", w_m=-0.5, w_s=0.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0, note="min (dS1 + 0.5 k)"),
    dict(name="pm1024-kl-0p75", w_m=-0.75, w_s=0.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0, note="min (dS1 + 0.75 k)"),
    dict(name="pm1024-kl-1p0", w_m=-1.0, w_s=0.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0, note="min (dS1 + 1.0 k)"),
    dict(name="pm1024-kl-1p25", w_m=-1.25, w_s=0.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0, note="min (dS1 + 1.25 k)"),
    dict(name="pm1024-kl-1p5", w_m=-1.5, w_s=0.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0, note="min (dS1 + 1.5 k)"),
    dict(name="pm1024-s1bg-3e6", w_m=0.0, w_s=0.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=3e-6, w_v=0.0, note="min (dS1/B + 3e-6 dK_bg)"),
    dict(name="pm1024-s1bg-1e5", w_m=0.0, w_s=0.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=1e-5, w_v=0.0, note="min (dS1/B + 1e-5 dK_bg)"),
    dict(name="pm1024-s1bg-3e5", w_m=0.0, w_s=0.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=3e-5, w_v=0.0, note="min (dS1/B + 3e-5 dK_bg)"),
    dict(name="pm1024-s1br-0p5", w_m=0.0, w_s=0.0, w_s1=1.0, w_ct=0.0, w_br=0.5, w_bg=0.0, w_v=0.0, note="min (dS1/B + 0.5 dBranch)"),
    dict(name="pm1024-s1br-1p0", w_m=0.0, w_s=0.0, w_s1=1.0, w_ct=0.0, w_br=1.0, w_bg=0.0, w_v=0.0, note="min (dS1/B + 1.0 dBranch)"),
)

CLEAN_JOINT_CANDIDATES = (
    dict(name="pm1024-jkl-2p5", w_m=-2.5, w_s=1.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0, note="min (dS + dS1 + 2.5 k)"),
    dict(name="pm1024-jkl-3p0", w_m=-3.0, w_s=1.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0, note="min (dS + dS1 + 3.0 k)"),
    dict(name="pm1024-jkl-3p5", w_m=-3.5, w_s=1.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0, note="min (dS + dS1 + 3.5 k)"),
    dict(name="pm1024-jkl-4p0", w_m=-4.0, w_s=1.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0, note="min (dS + dS1 + 4.0 k)"),
    dict(name="pm1024-jkl-4p5", w_m=-4.5, w_s=1.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=0.0, w_v=0.0, note="min (dS + dS1 + 4.5 k)"),
    dict(name="pm1024-jbg-3e6", w_m=0.0, w_s=1.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=3e-6, w_v=0.0, note="min ((dS + dS1)/B + 3e-6 dK_bg)"),
    dict(name="pm1024-jbg-1e5", w_m=0.0, w_s=1.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=1e-5, w_v=0.0, note="min ((dS + dS1)/B + 1e-5 dK_bg)"),
    dict(name="pm1024-jbg-2e5", w_m=0.0, w_s=1.0, w_s1=1.0, w_ct=0.0, w_br=0.0, w_bg=2e-5, w_v=0.0, note="min ((dS + dS1)/B + 2e-5 dK_bg)"),
)

SUITES = {
    "base": CANDIDATES,
    "crossover": CROSSOVER_CANDIDATES,
    "clean_simp": CLEAN_SIMP_CANDIDATES,
    "clean_joint": CLEAN_JOINT_CANDIDATES,
}

_STATE = {}


def predict_d6(row: dict) -> dict:
    h1_600 = row["H1_bpb_100k"] - 0.0105
    gap_600 = row["Gap1_32k_100k"] + 0.0105
    lc_inv = 1.224912 + 0.042350 * row["H0_bpb"] + 0.081390 * h1_600 - 0.185880 / row["c_T"]
    de_3v = 0.045520 + 0.000027 * row["V_eff_32k_d384"] + 0.008785 * row["branch_1p2"] + 2.260539 * gap_600
    return dict(
        pred_L_comp_8tok=round(lc_inv, 5),
        pred_Delta_8tok=round(de_3v, 5),
        pred_L_data_8tok=round(lc_inv + de_3v, 5),
    )


def _train_worker(spec):
    t0 = time.time()
    seq = _STATE["seq"]
    work = seq.copy()
    n_merges = VOCAB - (SPECIALS + 256)
    oa = np.empty(n_merges, dtype=np.uint16)
    ob = np.empty(n_merges, dtype=np.uint16)
    oc = np.empty(n_merges, dtype=np.int64)
    os_ = np.empty(n_merges, dtype=np.float64)
    n_bytes = float(np.sum(work >= SPECIALS))
    tau_bg = n_bytes / D_REF_32K
    d_eff = D_REF_RATIO * n_bytes
    lib = load_lib()
    made = lib.train_it_merges(
        work.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        len(work), VOCAB,
        spec["w_m"], spec["w_s"], spec["w_s1"], spec["w_ct"], spec["w_br"], spec["w_bg"], spec["w_v"],
        tau_bg, d_eff, H_REF, spec.get("p_exp", 0.0),
        oa.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        ob.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        oc.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        os_.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if made != n_merges:
        raise RuntimeError(f"{spec['name']}: train_it_merges returned {made}")
    merges = list(zip(oa.tolist(), ob.tolist()))
    pos_idx = [i for i, s in enumerate(os_.tolist()) if s >= 0.0]
    first_pos = pos_idx[0] if pos_idx else None
    meta = dict(
        spec=spec,
        sample_bytes=int(n_bytes),
        tau_bg=tau_bg,
        d_eff=d_eff,
        first_positive_merge=first_pos,
        min_merge_count=int(oc.min()),
        p10_merge_count=float(np.percentile(oc, 10)),
        first_merge=dict(a=merges[0][0], b=merges[0][1], count=int(oc[0]), score=float(os_[0])),
        last_merge=dict(a=merges[-1][0], b=merges[-1][1], count=int(oc[-1]), score=float(os_[-1])),
        elapsed_s=round(time.time() - t0, 2),
        git_commit=git_commit(),
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    tok = ByteMergeTok(spec["name"], merges, meta)
    out_path = Path(_STATE["tok_dir"]) / f"{spec['name']}.json"
    tok.save(out_path)
    print(dict(
        trained=spec["name"],
        first_pos=first_pos,
        min_cnt=meta["min_merge_count"],
        p10_cnt=round(meta["p10_merge_count"], 1),
        top10=[tok.pieces[SPECIALS + 256 + i].decode("latin1") for i in range(10)],
        elapsed_s=meta["elapsed_s"],
    ), flush=True)
    return str(out_path)


def _bg_counts(sl, offs, nrows):
    arr = np.asarray(sl[:int(offs[nrows])], dtype=np.int64)
    ends = offs[1:nrows + 1] - 1
    mask = np.ones(len(arr) - 1, dtype=bool)
    mask[ends[:-1]] = False
    a, b = arr[:-1][mask], arr[1:][mask]
    ok = (a >= SPECIALS) & (b >= SPECIALS)
    return np.bincount(a[ok] * VOCAB + b[ok], minlength=VOCAB * VOCAB)


def explore_candidates(
    fineweb_gz: str = f"{FW_DIR}/{FW_FILE}",
    out_dir: str = OUT_DIR,
    data_root: str = DATA,
    sample_mb: int = SAMPLE_MB,
    profile_rows: int = 100_000,
    workers: int = 16,
    suite: str = "base",
    run_id: str = "",
) -> dict:
    specs = SUITES[suite]
    score_name = "candidates_scorecard.json" if suite == "base" else f"{suite}_scorecard.json"
    t0 = time.time()
    out = Path(out_dir).expanduser()
    tdir = out / "tokenizers"
    tdir.mkdir(parents=True, exist_ok=True)
    load_lib()

    stride = max(1, int(14_000 // sample_mb))
    seq, kept, seen = sample_fineweb(Path(fineweb_gz).expanduser(), sample_mb * 1_000_000, stride=stride)
    print(dict(run_id=run_id, node=os.uname().nodename, cpus=os.cpu_count(), suite=suite,
               sample_mb=round(len(seq) / 1e6, 2), docs_kept=kept, stride=stride), flush=True)

    _STATE["seq"] = seq
    _STATE["tok_dir"] = str(tdir)
    need = [s for s in specs if not (tdir / f"{s['name']}.json").exists()]
    if need:
        with get_context("fork").Pool(min(len(need), workers)) as pool:
            pool.map(_train_worker, need)
    _STATE.clear()

    tok_paths = [str(tdir / f"{s['name']}.json") for s in specs]
    base_root = Path(data_root).expanduser() / BASE_NAME

    encoded = {}
    for split, nrows, chunk in (("val", None, 100), ("train", profile_rows, 2000)):
        src = base_root / split
        offs = np.load(src / "offsets.npy", mmap_mode="r")
        n = len(offs) - 1 if nrows is None else min(nrows, len(offs) - 1)
        spans = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]
        parts = {Path(p).stem: [] for p in tok_paths}
        lens_parts = {Path(p).stem: [] for p in tok_paths}
        rb_parts = []
        with get_context("fork").Pool(min(workers, len(spans)), initializer=encode_worker_init,
                                      initargs=(tok_paths, str(src))) as pool:
            for _, out_map, rb in pool.imap(encode_chunk, spans):
                rb_parts.append(rb)
                for nm, (t_arr, l_arr) in out_map.items():
                    parts[nm].append(t_arr)
                    lens_parts[nm].append(l_arr)
        rbytes = np.concatenate(rb_parts).astype(np.int64)
        encoded[split] = {}
        for nm in parts:
            t_all = np.concatenate(parts[nm])
            l_all = np.concatenate(lens_parts[nm])
            offs_all = np.zeros(len(l_all) + 1, dtype=np.int64)
            np.cumsum(l_all, out=offs_all[1:])
            encoded[split][nm] = (t_all, offs_all, rbytes)
        print(dict(encoded_split=split, rows=n, elapsed_s=round(time.time() - t0, 1)), flush=True)

    rows = []
    for s in specs:
        nm = s["name"]
        tok = ByteMergeTok.load(tdir / f"{nm}.json")
        tr_t, tr_o, tr_rb = encoded["train"][nm]
        va_t, va_o, va_rb = encoded["val"][nm]
        va_bytes = int(va_rb.sum())

        by_n = {}
        for nr in (32_000, profile_rows):
            offs = tr_o[:nr + 1]
            sl = tr_t[:int(offs[-1])]
            tb = int(tr_rb[:nr].sum())
            c = np.bincount(sl, minlength=VOCAB)[SPECIALS:].astype(np.float64)
            n = float(c.sum())
            p = c[c > 0] / n
            h0 = float(-(p * np.log2(p)).sum())
            h25 = float(np.log2((p ** 2.5).sum()) / -1.5)
            ct = tb / n
            kn = kn_bigram_val_bpb(sl, offs, va_t, va_o, va_bytes, vocab=VOCAB)
            by_n[str(nr)] = dict(
                c_T=ct, H0=h0, H25=h25, H0_bpb=h0 / ct, H1_bpb=kn["kn_bigram_bpb"],
                V_eff_d384=v_eff_ridge(c, tb, ct, d=384),
                branch_1p2=(2.0 ** (ct * H_REF)) / ct,
                val_bg_oov=kn["val_bg_oov_rate"],
                rare_merges_lt100=int(np.sum((c[256:] > 0) & (c[256:] < 100))),
                dead_merges=int(np.sum(c[256:] == 0)),
                active_ge1k=int(np.sum(c[256:] >= 1000)),
                raw_byte_pct=round(float(c[:256].sum() / n * 100.0), 1),
                types_used=int((c > 0).sum()),
            )
        bg32 = _bg_counts(tr_t, tr_o, 32_000)
        r32, r100 = by_n["32000"], by_n[str(profile_rows)]
        gap_32_100 = r32["H1_bpb"] - r100["H1_bpb"]
        mpieces = tok.pieces[SPECIALS + 256:]
        row = dict(
            name=nm,
            note=s["note"],
            first_pos=tok.meta.get("first_positive_merge"),
            min_fw_cnt=tok.meta.get("min_merge_count"),
            c_T=r100["c_T"],
            H0=r100["H0"],
            H25=r100["H25"],
            H0_bpb=r100["H0_bpb"],
            H1_bpb_100k=r100["H1_bpb"],
            H1_bpb_32k=r32["H1_bpb"],
            Gap1_32k_100k=gap_32_100,
            V_eff_32k_d384=r32["V_eff_d384"],
            branch_1p2=r100["branch_1p2"],
            val_bg_oov_32k=r32["val_bg_oov"],
            dist_bg_32k=int((bg32 > 0).sum()),
            rare_merges_32k=r32["rare_merges_lt100"],
            dead_merges_32k=r32["dead_merges"],
            active_ge1k_32k=r32["active_ge1k"],
            raw_byte_pct_32k=r32["raw_byte_pct"],
            ascii_merges=sum(1 for x in mpieces if all(32 <= ch < 127 for ch in x)),
            lead_sp=sum(1 for x in mpieces if x.startswith(b" ")),
            trail_sp=sum(1 for x in mpieces if x.endswith(b" ")),
            mid_sp=sum(1 for x in mpieces if b" " in x[1:-1]),
            mean_tok=float(np.diff(tr_o).mean()),
            top15=[x.decode("latin1") for x in mpieces[:15]],
        )
        row.update(predict_d6(row))
        rows.append(row)
        print(f"{nm:18s} c_T={row['c_T']:.3f} H0/cT={row['H0_bpb']:.3f} H1={row['H1_bpb_100k']:.3f} "
              f"Gap1={row['Gap1_32k_100k']:.4f} Veff={row['V_eff_32k_d384']:5.1f} "
              f"minFW={row['min_fw_cnt']:4d} ge1k={row['active_ge1k_32k']:3d} dead={row['dead_merges_32k']:3d} "
              f"rawB={row['raw_byte_pct_32k']:4.1f}% ascii={row['ascii_merges']:3d} sp=({row['lead_sp']},{row['trail_sp']},{row['mid_sp']}) "
              f"-> pred Lc={row['pred_L_comp_8tok']:.4f} De={row['pred_Delta_8tok']:.4f} Ld={row['pred_L_data_8tok']:.4f}",
              flush=True)

    payload = dict(sample_mb=sample_mb, profile_rows=profile_rows, suite=suite, rows=rows, elapsed_s=round(time.time() - t0, 1))
    (out / score_name).write_text(json.dumps(payload, indent=1) + "\n")
    return payload


SELECTED = ("pm1024-it-ldata", "pm1024-it-s1only", "pm1024-simp-bg")


def encode_and_profile_selected(
    names: list = list(SELECTED),
    tok_dir: str = f"{OUT_DIR}/tokenizers",
    out_root: str = DATA,
    report_path: str = f"{OUT_DIR}/selected_600k_features.json",
    train_rows: int = 600_000,
    workers: int = 32,
    run_id: str = "",
) -> dict:
    t0 = time.time()
    tdir = Path(tok_dir).expanduser()
    tok_paths = [str(tdir / f"{nm}.json") for nm in names]
    base_root = Path(out_root).expanduser() / BASE_NAME
    print(dict(run_id=run_id, node=os.uname().nodename, names=list(names), train_rows=train_rows), flush=True)

    for split, nrows, chunk in (("val", None, 100), ("train", train_rows, 5000)):
        src = base_root / split
        offs = np.load(src / "offsets.npy", mmap_mode="r")
        n = len(offs) - 1 if nrows is None else min(nrows, len(offs) - 1)
        spans = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]
        parts = {nm: [] for nm in names}
        lens_parts = {nm: [] for nm in names}
        rb_parts = []
        with get_context("fork").Pool(min(workers, len(spans)), initializer=encode_worker_init,
                                      initargs=(tok_paths, str(src))) as pool:
            for _, out_map, rb in pool.imap(encode_chunk, spans):
                rb_parts.append(rb)
                for nm, (t_arr, l_arr) in out_map.items():
                    parts[nm].append(t_arr)
                    lens_parts[nm].append(l_arr)
        rbytes = np.concatenate(rb_parts)
        extra = dict(data_seed=None, source_rows="all") if split == "val" else dict(
            data_seed=42, source_rows=f"first {n} rows of {BASE_NAME}/train")
        for nm, tp in zip(names, tok_paths):
            l_all = np.concatenate(lens_parts[nm])
            out_dir = Path(out_root).expanduser() / f"{nm}_ctx{SEQ_LEN}" / split
            meta = dict(
                pad_multiple=128, pad_id=PAD, bos_id=BOS, eos_id=EOS,
                git_commit=git_commit(), created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                roundtrip_mismatches=0, retokenized=True, source_dataset=str(src),
                vocab_size=VOCAB, tag=nm, tokenizer=Path(tp).name, tokenizer_sha256=sha256(Path(tp)),
                **extra,
            )
            write_split(out_dir, parts[nm], l_all, rbytes, meta)
        print(dict(written_split=split, rows=n, elapsed_s=round(time.time() - t0, 1)), flush=True)

    rows = []
    for nm in names:
        root = Path(out_root).expanduser() / f"{nm}_ctx{SEQ_LEN}"
        tr_t = np.memmap(root / "train/tokens.bin", dtype=np.uint16, mode="r")
        tr_o = np.load(root / "train/offsets.npy")
        tr_rb = np.load(root / "train/row_bytes.npy").astype(np.int64)
        va_t = np.asarray(np.memmap(root / "val/tokens.bin", dtype=np.uint16, mode="r"))
        va_o = np.load(root / "val/offsets.npy")
        va_bytes = int(np.load(root / "val/row_bytes.npy").astype(np.int64).sum())
        by_n = {}
        for nr in (32_000, train_rows):
            offs = tr_o[:nr + 1]
            sl = np.asarray(tr_t[:int(offs[-1])])
            tb = int(tr_rb[:nr].sum())
            c = np.bincount(sl, minlength=VOCAB)[SPECIALS:].astype(np.float64)
            n = float(c.sum())
            p = c[c > 0] / n
            h0 = float(-(p * np.log2(p)).sum())
            h25 = float(np.log2((p ** 2.5).sum()) / -1.5)
            ct = tb / n
            kn = kn_bigram_val_bpb(sl, offs, va_t, va_o, va_bytes, vocab=VOCAB)
            by_n[str(nr)] = dict(
                rows=nr, bytes=tb, tokens=int(n), c_T=ct, H0=h0, H25=h25, H0_bpb=h0 / ct,
                H1_bpb=kn["kn_bigram_bpb"], V_eff_d384=v_eff_ridge(c, tb, ct, d=384),
                V_eff_d512=v_eff_ridge(c, tb, ct, d=512), branch_1p2=(2.0 ** (ct * H_REF)) / ct,
                types_used=int((c > 0).sum()), val_bg_oov=kn["val_bg_oov_rate"],
            )
        r32, r600 = by_n["32000"], by_n[str(train_rows)]
        gap600 = r32["H1_bpb"] - r600["H1_bpb"]
        lc = 1.224912 + 0.042350 * r600["H0_bpb"] + 0.081390 * r600["H1_bpb"] - 0.185880 / r600["c_T"]
        de = 0.045520 + 0.000027 * r32["V_eff_d384"] + 0.008785 * r600["branch_1p2"] + 2.260539 * gap600
        row = dict(
            name=nm, c_T=r600["c_T"], H0=r600["H0"], H25=r600["H25"], H0_bpb=r600["H0_bpb"],
            H1_bpb_600k=r600["H1_bpb"], H1_bpb_32k=r32["H1_bpb"], Gap1_32k_600k=gap600,
            V_eff_32k_d384=r32["V_eff_d384"], V_eff_600k_d384=r600["V_eff_d384"],
            branch_1p2=r600["branch_1p2"], by_n=by_n,
            pred_L_comp_8tok=round(lc, 5), pred_Delta_8tok=round(de, 5), pred_L_data_8tok=round(lc + de, 5),
        )
        rows.append(row)
        print(f"EXACT 600k {nm:18s} c_T={row['c_T']:.3f} H0/cT={row['H0_bpb']:.3f} H1_600k={row['H1_bpb_600k']:.3f} "
              f"Gap1(32,600)={gap600:.4f} Veff={row['V_eff_32k_d384']:.1f} -> "
              f"pred Lc={row['pred_L_comp_8tok']:.4f} De={row['pred_Delta_8tok']:.4f} Ld={row['pred_L_data_8tok']:.4f}",
              flush=True)

    rp = Path(report_path).expanduser()
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(dict(rows=rows, elapsed_s=round(time.time() - t0, 1)), indent=1) + "\n")
    return dict(rows=rows)


def submit(dry_run=True, profile_rows=100_000, sample_mb=SAMPLE_MB, suite="base", cpus=16):
    cpu = dataclasses.replace(CPU_RAMBO, nodelist=None, exclude=CPU_EXCLUDE, time="01:00:00", mem="64G",
                              cpus_per_task=cpus)
    return submit_target("itdesign", f"explore-{suite}-{sample_mb}mb", "ilc.itdesign:explore_candidates",
                         dict(profile_rows=profile_rows, sample_mb=sample_mb, workers=cpus, suite=suite), cpu, dry_run=dry_run)


def submit_encode(dry_run=True, train_rows=600_000, names=None, tag="sel3", cpus=16):
    sel = list(SELECTED) if names is None else list(names)
    cpu = dataclasses.replace(CPU_RAMBO, nodelist=None, exclude=CPU_EXCLUDE, time="01:00:00", mem="64G",
                              cpus_per_task=cpus)
    rpath = f"{OUT_DIR}/{tag}_600k_features.json"
    return submit_target("itdesign", f"encode-{tag}-{train_rows}", "ilc.itdesign:encode_and_profile_selected",
                         dict(names=sel, report_path=rpath, train_rows=train_rows, workers=cpus), cpu, dry_run=dry_run)


def resolve_tok_path(name: str) -> str:
    for d in (f"{OUT_DIR}/tokenizers", f"{ROOT}/puremerge/tokenizers"):
        p = Path(d).expanduser() / f"{name}.json"
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"tokenizer json not found for {name}")


def encode_r2m(
    names: list = ("pm1024-bpe", "pm1024-it-s1only", "pm1024-jbg-2e5"),
    out_root: str = DATA,
    train_rows: int = 2_000_000,
    suffix: str = "r2m",
    workers: int = 16,
    run_id: str = "",
) -> dict:
    t0 = time.time()
    tok_paths = [resolve_tok_path(nm) for nm in names]
    base_root = Path(out_root).expanduser() / BASE_NAME
    print(dict(run_id=run_id, node=os.uname().nodename, names=list(names), train_rows=train_rows, suffix=suffix), flush=True)

    metas = {}
    for split, nrows, chunk in (("val", None, 100), ("train", train_rows, 10_000)):
        src = base_root / split
        offs = np.load(src / "offsets.npy", mmap_mode="r")
        n = len(offs) - 1 if nrows is None else min(nrows, len(offs) - 1)
        spans = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]
        parts = {nm: [] for nm in names}
        lens_parts = {nm: [] for nm in names}
        rb_parts = []
        with get_context("fork").Pool(min(workers, len(spans)), initializer=encode_worker_init,
                                      initargs=(tok_paths, str(src))) as pool:
            for k, (_, out_map, rb) in enumerate(pool.imap(encode_chunk, spans)):
                rb_parts.append(rb)
                for nm, (t_arr, l_arr) in out_map.items():
                    parts[nm].append(t_arr)
                    lens_parts[nm].append(l_arr)
                if split == "train" and ((k + 1) % 20 == 0 or k + 1 == len(spans)):
                    print(dict(split=split, chunk=k + 1, of=len(spans), elapsed_s=round(time.time() - t0, 1)), flush=True)
        rbytes = np.concatenate(rb_parts)
        extra = dict(data_seed=None, source_rows="all") if split == "val" else dict(
            data_seed=42, source_rows=f"first {n} rows of {BASE_NAME}/train")
        for nm, tp in zip(names, tok_paths):
            l_all = np.concatenate(lens_parts[nm])
            out_dir = Path(out_root).expanduser() / f"{nm}_ctx{SEQ_LEN}_{suffix}" / split
            meta = dict(
                pad_multiple=128, pad_id=PAD, bos_id=BOS, eos_id=EOS,
                git_commit=git_commit(), created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                roundtrip_mismatches=0, retokenized=True, source_dataset=str(src),
                vocab_size=VOCAB, tag=f"{nm}_{suffix}", tokenizer=Path(tp).name, tokenizer_sha256=sha256(Path(tp)),
                **extra,
            )
            m = write_split(out_dir, parts[nm], l_all, rbytes, meta)
            metas[f"{nm}/{split}"] = dict(num_sequences=m["num_sequences"], num_tokens=m["num_tokens"],
                                          total_bytes=m["total_bytes"], mean_len=m["lengths"]["mean"])
        print(dict(written_split=split, rows=n, elapsed_s=round(time.time() - t0, 1)), flush=True)

    for nm in names:
        old_dir = Path(out_root).expanduser() / f"{nm}_ctx{SEQ_LEN}" / "train"
        new_dir = Path(out_root).expanduser() / f"{nm}_ctx{SEQ_LEN}_{suffix}" / "train"
        if old_dir.exists():
            oo = np.load(old_dir / "offsets.npy")
            no = np.load(new_dir / "offsets.npy")
            k = len(oo) - 1
            assert np.array_equal(oo, no[:k + 1]), f"{nm}: offsets prefix mismatch"
            ot = np.memmap(old_dir / "tokens.bin", dtype=np.uint16, mode="r")
            nt = np.memmap(new_dir / "tokens.bin", dtype=np.uint16, mode="r")
            assert np.array_equal(ot, nt[:len(ot)]), f"{nm}: tokens prefix mismatch"
            print(dict(verified_prefix_identity=nm, rows=k, tokens=len(ot)), flush=True)

    return dict(metas=metas, elapsed_s=round(time.time() - t0, 1))


def submit_encode_r2m(dry_run=True, train_rows=2_000_000, names=None, suffix="r2m", cpus=16):
    sel = ["pm1024-bpe", "pm1024-it-s1only", "pm1024-jbg-2e5"] if names is None else list(names)
    cpu = dataclasses.replace(CPU_RAMBO, nodelist=None, exclude=CPU_EXCLUDE, time="02:00:00", mem="64G",
                              cpus_per_task=cpus)
    return submit_target("itdesign", f"encode-{suffix}-{train_rows}", "ilc.itdesign:encode_r2m",
                         dict(names=sel, train_rows=train_rows, suffix=suffix, workers=cpus), cpu, dry_run=dry_run)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["encode-r2m"]:
        dry = sys.argv[2:3] != ["submit"]
        job = submit_encode_r2m(dry_run=dry)
        if job is not None:
            print("encode-r2m", job.id, job.run_id, job.log, flush=True)
        raise SystemExit(0)
    if sys.argv[1:2] == ["encode"]:
        dry = sys.argv[2:3] != ["submit"]
        tag = sys.argv[3] if len(sys.argv) > 3 else "sel3"
        names = sys.argv[4].split(",") if len(sys.argv) > 4 else None
        job = submit_encode(dry_run=dry, names=names, tag=tag)
        if job is not None:
            print(f"encode-{tag}", job.id, job.run_id, job.log, flush=True)
        raise SystemExit(0)
    dry = sys.argv[1:2] != ["submit"]
    suite = sys.argv[2] if len(sys.argv) > 2 else "base"
    job = submit(dry_run=dry, suite=suite)
    if job is not None:
        print(f"explore-{suite}", job.id, job.run_id, job.log, flush=True)
