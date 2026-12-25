import gzip
import json
import math
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb

from ilc.retokenize import (
    BOS,
    EOS,
    PAD,
    byte_ids,
    exact_processor,
    git_commit,
    piece_bytes,
    row_segments,
    sha256,
    split_valid,
    write_split,
)
from ilc.tok4096 import SP4096_MODEL, source_rows
from model_config import depth_model_config

TASK_DIR = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206")
TOK_DIR = Path("/dfs/user/vedanga/assignments/tokenizer_variations/tokenizers")
SP1024_MODEL = TOK_DIR / "fineweb_1024_bpe.model"
SP16384_MODEL = TOK_DIR / "fineweb_16384_bpe.model"
FINEWEB_5M_GZ = Path("/dfs/user/vedanga/assignments/tokenizer_variations/fineweb/fineweb_5m_docs.txt.gz")
MODELS_DIR = TASK_DIR / "results/sp_vocab_stage1/models"
DATA_DIR = TASK_DIR / "data/sp_vocab_stage1"
R01_TRAIN_BIN = TASK_DIR / "results/sp4096_bpe_r01/sp4096_train_bpe_r01_fast"
R01_GRAPH_PATH = TASK_DIR / "results/sp4096_full/graph_5m_min2.bin"
R01_SPEC_PATH = TASK_DIR / "results/sp4096_full/base_spec.txt"
EXPT_NAME = "sp-vocab-stage1"

STAGE1_SPECS = (
    dict(vocab=512, epochs=16, depth=6, lrs=(0.001, 0.003, 0.01), wds=(0.3, 1.0, 3.0), micro=2, eval_bs=32),
    dict(vocab=512, epochs=16, depth=8, lrs=(0.001, 0.003, 0.01), wds=(1.0, 3.0, 10.0), micro=2, eval_bs=32),
    dict(vocab=512, epochs=32, depth=6, lrs=(0.003, 0.01, 0.03), wds=(0.3, 1.0, 3.0), micro=2, eval_bs=32),
    dict(vocab=512, epochs=32, depth=8, lrs=(0.001, 0.003, 0.01), wds=(1.0, 3.0, 10.0), micro=2, eval_bs=32),
    dict(vocab=32768, epochs=4, depth=4, lrs=(0.001, 0.003, 0.01), wds=(0.3, 1.0, 3.0), micro=2, eval_bs=32),
    dict(vocab=32768, epochs=4, depth=6, lrs=(0.001, 0.003, 0.01), wds=(0.3, 1.0, 3.0), micro=2, eval_bs=32),
    dict(vocab=32768, epochs=16, depth=4, lrs=(0.001, 0.003, 0.01), wds=(0.3, 1.0, 3.0), micro=2, eval_bs=32),
    dict(vocab=65536, epochs=4, depth=4, lrs=(0.001, 0.003, 0.01), wds=(0.3, 1.0, 3.0), micro=2, eval_bs=32),
    dict(vocab=65536, epochs=4, depth=6, lrs=(0.001, 0.003, 0.01), wds=(0.3, 1.0, 3.0), micro=2, eval_bs=32),
    dict(vocab=65536, epochs=16, depth=4, lrs=(0.001, 0.003, 0.01), wds=(0.3, 1.0, 3.0), micro=2, eval_bs=32),
)

_STATE = {}


def _merged_pieces(model_path: Path) -> list[str]:
    m = pb.ModelProto()
    m.ParseFromString(model_path.read_bytes())
    return [pc.piece for pc in m.pieces if pc.type == pb.ModelProto.SentencePiece.NORMAL and len(pc.piece) > 1]


def truncate_sp_model(src_model: Path, target_vocab: int, dst_model: Path) -> Path:
    src = pb.ModelProto()
    src.ParseFromString(src_model.read_bytes())
    prefix, merges, chars = [], [], []
    for pc in src.pieces:
        if pc.type != pb.ModelProto.SentencePiece.NORMAL:
            prefix.append(pc)
        elif len(pc.piece) > 1:
            merges.append(pc)
        else:
            chars.append(pc)
    n_merges = target_vocab - len(prefix) - len(chars)
    if n_merges < 0 or n_merges > len(merges):
        raise ValueError(f"cannot truncate {len(src.pieces)} -> {target_vocab} (n_merges={n_merges})")
    out = pb.ModelProto()
    out.CopyFrom(src)
    del out.pieces[:]
    for pc in prefix:
        out.pieces.add().CopyFrom(pc)
    for rank, pc in enumerate(merges[:n_merges]):
        q = out.pieces.add()
        q.CopyFrom(pc)
        q.score = -float(rank)
    base_score = -float(n_merges)
    for i, pc in enumerate(chars):
        q = out.pieces.add()
        q.CopyFrom(pc)
        q.score = base_score - float(i)
    out.trainer_spec.vocab_size = target_vocab
    dst_model.parent.mkdir(parents=True, exist_ok=True)
    dst_model.write_bytes(out.SerializeToString())
    sp = exact_processor(dst_model)
    assert sp.get_piece_size() == target_vocab
    return dst_model


def iter_fineweb_5m(gz_path: Path, chunk_bytes: int = 16 * 1024 * 1024):
    buf = b""
    n = 0
    with gzip.open(gz_path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(b"\x00")
            buf = parts.pop()
            for part in parts:
                s = part.decode("utf-8", errors="replace").strip()
                if s:
                    n += 1
                    yield s
        if buf:
            s = buf.decode("utf-8", errors="replace").strip()
            if s:
                n += 1
                yield s
    print(dict(iter_fineweb_docs=n), flush=True)


def _init_retok_worker(model_path: str):
    _STATE["table0"] = piece_bytes(exact_processor(SP4096_MODEL))
    sp = exact_processor(Path(model_path))
    _STATE["sp"] = sp
    _STATE["vocab"] = sp.get_piece_size()
    _STATE["tbl"] = piece_bytes(sp)
    _STATE["bids"] = byte_ids(sp)


def _retok_chunk(span):
    start, stop = span
    rows = _STATE["rows"][start:stop]
    tbl0 = _STATE["table0"]
    sp, tbl, bids, vocab = _STATE["sp"], _STATE["tbl"], _STATE["bids"], _STATE["vocab"]
    assert vocab <= 65536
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


def retok_r30k(model_path: Path, tag: str, out_root: Path, workers: int) -> Path:
    t0 = time.time()
    ds_root = out_root / f"{tag}_r30k"
    if (ds_root / "train/metadata.json").exists() and (ds_root / "val/metadata.json").exists():
        print(dict(retok_skip=str(ds_root)), flush=True)
        return ds_root
    vocab = exact_processor(model_path).get_piece_size()
    for split, n_rows, chunk, extra in (
        ("val", None, 50, dict(data_seed=None, source_rows="all")),
        ("train", 30_000, 1000, dict(
            data_seed=42, source_rows="first 30000 rows of sp4096/train (= global_shuffle_prefix seed=42)",
        )),
    ):
        rows, row_bytes, src = source_rows(split, n_rows)
        _STATE["rows"] = rows
        spans = [(s, min(s + chunk, len(rows))) for s in range(0, len(rows), chunk)]
        parts, lengths = [], []
        nbytes = np.empty(len(rows), dtype=np.int64)
        edges = 0
        with get_context("fork").Pool(workers, initializer=_init_retok_worker, initargs=(str(model_path),)) as pool:
            for start, t_arr, l_arr, nb, e in pool.imap(_retok_chunk, spans):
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
        print(dict(
            split=split, tag=tag, vocab=vocab,
            bytes_per_token=round(int(nbytes.sum()) / meta["num_tokens"], 4),
            num_sequences=meta["num_sequences"], num_tokens=meta["num_tokens"],
            seq_len=meta["seq_len"],
        ), flush=True)
    print(dict(retok_done=str(ds_root), elapsed_s=round(time.time() - t0, 1)), flush=True)
    return ds_root


def build_sp512_job(out_models_dir: str = str(MODELS_DIR), out_data_dir: str = str(DATA_DIR), workers: int = 16):
    models_dir = Path(out_models_dir)
    data_dir = Path(out_data_dir)
    m512 = models_dir / "fineweb_512_bpe.model"
    truncate_sp_model(SP1024_MODEL, 512, m512)
    p512 = _merged_pieces(m512)
    p1024 = _merged_pieces(SP1024_MODEL)
    assert p512 == p1024[:len(p512)]
    print(dict(sp512_model=str(m512), merges=len(p512), prefix_exact=True), flush=True)
    retok_r30k(m512, "sp512", data_dir, workers)


def train_sp65536_sp32768_job(
    out_models_dir: str = str(MODELS_DIR),
    out_data_dir: str = str(DATA_DIR),
    workers: int = 32,
):
    models_dir = Path(out_models_dir)
    data_dir = Path(out_data_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    m64 = models_dir / "fineweb_65536_bpe.model"
    m32 = models_dir / "fineweb_32768_bpe.model"
    if not m64.exists():
        t0 = time.time()
        prefix = models_dir / "fineweb_65536_bpe"
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter_fineweb_5m(FINEWEB_5M_GZ),
            model_prefix=str(prefix),
            model_type="bpe",
            vocab_size=65536,
            character_coverage=0.999,
            byte_fallback=True,
            split_digits=True,
            normalization_rule_name="nmt_nfkc",
            add_dummy_prefix=False,
            pad_id=0,
            bos_id=1,
            eos_id=2,
            unk_id=3,
            hard_vocab_limit=False,
            num_threads=workers,
        )
        print(dict(trained_sp65536=str(m64), elapsed_s=round(time.time() - t0, 1)), flush=True)
    p16 = _merged_pieces(SP16384_MODEL)
    p64 = _merged_pieces(m64)
    exact_prefix = sum(a == b for a, b in zip(p16, p64[:len(p16)]))
    overlap = len(set(p16) & set(p64[:len(p16)]))
    print(dict(
        sp65536_merges=len(p64),
        sp16384_merges=len(p16),
        exact_prefix_match=exact_prefix,
        set_overlap=overlap,
    ), flush=True)
    if not m32.exists():
        truncate_sp_model(m64, 32768, m32)
    retok_r30k(m32, "sp32768", data_dir, min(workers, 16))
    retok_r30k(m64, "sp65536", data_dir, min(workers, 16))


def _fmt_num(x: float) -> str:
    return f"{x:g}"


def build_stage1_items(vocabs: tuple[int, ...], data_dir: Path = DATA_DIR) -> tuple[list[tuple[dict, str]], list[tuple[Path, str]]]:
    items = []
    uploads = []
    seen_ds = set()
    for spec in STAGE1_SPECS:
        v = spec["vocab"]
        if v not in vocabs:
            continue
        tag = f"sp{v}"
        ds_name = f"{tag}_r30k"
        local_ds = data_dir / ds_name
        if not (local_ds / "train/metadata.json").exists():
            raise FileNotFoundError(local_ds)
        tr_meta = json.loads((local_ds / "train/metadata.json").read_text())
        va_meta = json.loads((local_ds / "val/metadata.json").read_text())
        vocab = int(tr_meta["vocab_size"])
        ctx = max(int(tr_meta["seq_len"]), int(va_meta["seq_len"]))
        if ds_name not in seen_ds:
            seen_ds.add(ds_name)
            uploads.append((local_ds, ds_name))
        ep, d = spec["epochs"], spec["depth"]
        for lr in spec["lrs"]:
            for wd in spec["wds"]:
                cfg = dict(depth_model_config(d, vocab_size=vocab, context_length=ctx).to_dict(), name=f"d{d}-{tag}")
                ov = dict(
                    model_config=cfg,
                    batch_size=64,
                    eval_batch_size=spec["eval_bs"],
                    num_train_sequences=30_000,
                    num_epochs=float(ep),
                    num_evals=20,
                    learning_rate=float(lr),
                    weight_decay=float(wd),
                    pad_token_id=0,
                    num_micro_batches=spec["micro"],
                    torch_compile_mode="default",
                    run_name=f"{tag}-d{d}-b64-x0.05-e{ep}-lr{_fmt_num(lr)}-wd{_fmt_num(wd)}",
                    latest_checkpoint_frequency=50_000,
                )
                items.append((ov, ds_name))
    return items, uploads


def launch_modal_stage1(
    vocabs: tuple[int, ...] = (512,),
    gpu: str = "A100-40GB",
    max_parallel: int = 18,
    expt: str = EXPT_NAME,
    env_name: str = "cs312-akyar",
):
    os.environ["MODAL_ENVIRONMENT"] = env_name
    os.environ["DL_ALCHEMY_MODAL_ENVIRONMENT"] = env_name
    from ilc.modal_pm import launch_batch
    from modal_utils import VOLUME_NAME

    items, uploads = build_stage1_items(vocabs)
    for local_ds, ds_name in uploads:
        remote_path = f"/datasets/pm1024/{ds_name}"
        subprocess.run(
            [sys.executable, "-m", "modal", "volume", "put", "--env", env_name, "--force",
             VOLUME_NAME, str(local_ds), remote_path],
            check=True,
        )
    out = launch_batch(items, expt, gpu=gpu, environment_name=env_name, max_parallel=max_parallel, detach=True)
    log_path = TASK_DIR / f"results/sp_vocab_stage1/launch_{'_'.join(map(str, vocabs))}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(dict(vocabs=vocabs, gpu=gpu, env=env_name, expt=expt, out=out), indent=2))
    print(json.dumps(dict(saved=str(log_path), launched=len(out["launched"]), skipped=len(out["skipped"]), app=out["app_name"])), flush=True)
    return out


def _fmt_d(d: float) -> str:
    s = f"{d:.3e}"
    mant, exp = s.split("e")
    mant = mant.rstrip("0").rstrip(".").replace(".", "p")
    return f"D{mant}e{int(exp)}"


def _run_rdbpe_batch(d_values: list[float], work_dir: Path, per_job_threads: int, base_proto, chars: list[str]) -> list[dict]:
    work_dir.mkdir(parents=True, exist_ok=True)
    n_base = 4 + 256 + len(chars)
    procs = []
    for d in d_values:
        nm = f"bpe-r01-{_fmt_d(d)}"
        tsv = work_dir / f"{nm}.merges.tsv"
        log_p = work_dir / f"{nm}.train.log"
        lf = log_p.open("w")
        p = subprocess.Popen(
            [
                str(R01_TRAIN_BIN), str(R01_GRAPH_PATH), str(R01_SPEC_PATH), str(tsv),
                "2048", "4096", f"{d:.6e}", "0.5", "12.0", "1.0", "2.0", "1", str(per_job_threads),
            ],
            stdout=lf, stderr=subprocess.STDOUT,
        )
        procs.append((d, nm, tsv, log_p, p, lf, time.time()))
    out = []
    for d, nm, tsv, log_p, p, lf, ts in procs:
        rc = p.wait()
        lf.close()
        if rc != 0:
            raise RuntimeError(f"{nm} failed with rc={rc}: {log_p.read_text()[-500:]}")
        pcs = ["<pad>", "<s>", "</s>", "<unk>"] + [f"<0x{b:02X}>" for b in range(256)] + list(chars)
        merged = []
        for line in tsv.read_text().splitlines():
            a_s, b_s, _, _ = line.split("\t")
            pc = pcs[int(a_s)] + pcs[int(b_s)]
            pcs.append(pc)
            merged.append(pc)
        v_star = n_base + len(merged)
        mpath = work_dir / f"{nm}.model"
        from ilc.sp4096.build_bpe_r01_suite import write_sp_model
        write_sp_model(base_proto, chars, merged, mpath)
        rec = dict(name=nm, D=float(d), V_star=v_star, merges=len(merged), model=str(mpath), elapsed_s=round(time.time() - ts, 1))
        print(dict(rdbpe_cand=rec), flush=True)
        out.append(rec)
    return out


def _interp_d(results: list[dict], target_v: int, n_base: int) -> float:
    sr = sorted(results, key=lambda r: r["D"])
    lo = [r for r in sr if r["V_star"] <= target_v]
    hi = [r for r in sr if r["V_star"] >= target_v]
    if lo and hi:
        r0, r1 = lo[-1], hi[0]
        if r0["D"] == r1["D"]:
            return r0["D"]
    elif len(sr) >= 2:
        r0, r1 = (sr[-2], sr[-1]) if not hi else (sr[0], sr[1])
    else:
        return sr[0]["D"]
    m0 = max(1, r0["V_star"] - n_base)
    m1 = max(1, r1["V_star"] - n_base)
    mt = max(1, target_v - n_base)
    if m0 == m1:
        return math.sqrt(r0["D"] * r1["D"])
    frac = (math.log(mt) - math.log(m0)) / (math.log(m1) - math.log(m0))
    frac = max(-1.5, min(2.5, frac))
    return math.exp(math.log(r0["D"]) + frac * (math.log(r1["D"]) - math.log(r0["D"])))


def build_rdbpe512_job(
    out_models_dir: str = str(MODELS_DIR),
    out_data_dir: str = str(DATA_DIR),
    total_threads: int = 64,
    target_v: int = 512,
):
    from ilc.sp4096.build_bpe_r01_suite import load_base
    models_dir = Path(out_models_dir)
    data_dir = Path(out_data_dir)
    work_dir = models_dir / "rdbpe512_calib"
    base_proto, chars = load_base()
    n_base = 4 + 256 + len(chars)

    d_round1 = [1.0e5, 1.8e5, 2.8e5, 4.5e5]
    results = _run_rdbpe_batch(d_round1, work_dir, max(1, total_threads // len(d_round1)), base_proto, chars)
    best = min(results, key=lambda r: abs(r["V_star"] - target_v))
    if abs(best["V_star"] - target_v) > 3:
        d_est = _interp_d(results, target_v, n_base)
        seen = {round(r["D"], 1) for r in results}
        d_round2 = []
        for mult in (0.92, 1.0, 1.08):
            dc = float(f"{d_est * mult:.3g}")
            if round(dc, 1) not in seen and dc > 0:
                seen.add(round(dc, 1))
                d_round2.append(dc)
        if d_round2:
            results.extend(_run_rdbpe_batch(d_round2, work_dir, max(1, total_threads // len(d_round2)), base_proto, chars))
            best = min(results, key=lambda r: abs(r["V_star"] - target_v))

    dst_named = models_dir / f"{best['name']}.model"
    dst_alias = models_dir / "sp512_r01.model"
    shutil.copy2(best["model"], dst_named)
    shutil.copy2(best["model"], dst_alias)
    calib_path = models_dir / "rdbpe512_calibration.json"
    calib_path.write_text(json.dumps(dict(target_v=target_v, best=best, named_model=str(dst_named), alias_model=str(dst_alias), candidates=results), indent=2))
    print(dict(selected=best, saved=str(dst_alias), calib=str(calib_path)), flush=True)
    retok_r30k(dst_alias, "sp512_r01", data_dir, min(16, total_threads))


def launch_modal_rdbpe512(
    gpu: str = "A100-40GB",
    expt: str = EXPT_NAME,
    env_name: str = "cs312-akyar",
    lr: float = 0.003,
    wd: float = 3.0,
):
    os.environ["MODAL_ENVIRONMENT"] = env_name
    os.environ["DL_ALCHEMY_MODAL_ENVIRONMENT"] = env_name
    from ilc.modal_pm import launch_batch
    from modal_utils import VOLUME_NAME

    tag = "sp512_r01"
    ds_name = f"{tag}_r30k"
    local_ds = DATA_DIR / ds_name
    if not (local_ds / "train/metadata.json").exists():
        raise FileNotFoundError(local_ds)
    tr_meta = json.loads((local_ds / "train/metadata.json").read_text())
    va_meta = json.loads((local_ds / "val/metadata.json").read_text())
    vocab = int(tr_meta["vocab_size"])
    ctx = max(int(tr_meta["seq_len"]), int(va_meta["seq_len"]))
    micro = 4 if ctx > 2816 else 2
    cfg = dict(depth_model_config(8, vocab_size=vocab, context_length=ctx).to_dict(), name=f"d8-{tag}")
    ov = dict(
        model_config=cfg,
        batch_size=64,
        eval_batch_size=32,
        num_train_sequences=30_000,
        num_epochs=16.0,
        num_evals=20,
        learning_rate=float(lr),
        weight_decay=float(wd),
        pad_token_id=0,
        num_micro_batches=micro,
        torch_compile_mode="default",
        run_name=f"{tag}-d8-b64-x0.05-e16-lr{_fmt_num(lr)}-wd{_fmt_num(wd)}",
        latest_checkpoint_frequency=50_000,
    )
    remote_path = f"/datasets/pm1024/{ds_name}"
    subprocess.run(
        [sys.executable, "-m", "modal", "volume", "put", "--env", env_name, "--force",
         VOLUME_NAME, str(local_ds), remote_path],
        check=True,
    )
    out = launch_batch([(ov, ds_name)], expt, gpu=gpu, environment_name=env_name, max_parallel=1, detach=True)
    log_path = TASK_DIR / "results/sp_vocab_stage1/launch_rdbpe512_d8_e16.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(dict(tag=tag, vocab=vocab, ctx=ctx, micro=micro, lr=lr, wd=wd, gpu=gpu, env=env_name, expt=expt, out=out), indent=2))
    print(json.dumps(dict(saved=str(log_path), launched=len(out["launched"]), skipped=len(out["skipped"]), app=out["app_name"], vocab=vocab, ctx=ctx, micro=micro)), flush=True)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sp512":
        build_sp512_job()
    elif cmd == "sp64":
        train_sp65536_sp32768_job()
    elif cmd == "rdbpe512":
        build_rdbpe512_job()
    elif cmd == "launch_rdbpe512":
        gpu = sys.argv[2] if len(sys.argv) > 2 else "A100-40GB"
        launch_modal_rdbpe512(gpu=gpu)
    elif cmd == "launch":
        vocs = tuple(int(x) for x in sys.argv[2].split(","))
        gpu = sys.argv[3] if len(sys.argv) > 3 else "A100-40GB"
        mp = int(sys.argv[4]) if len(sys.argv) > 4 else 18
        launch_modal_stage1(vocs, gpu=gpu, max_parallel=mp)
