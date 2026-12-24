import json
import subprocess
import time
from pathlib import Path

import numpy as np
from sentencepiece import sentencepiece_model_pb2 as pb

from ilc.retokenize import exact_processor
from ilc.tok4096 import SP4096_MODEL

TASK = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206")
OUT = TASK / "results/sp4096_dirichlet/cal_10k"
OUT.mkdir(parents=True, exist_ok=True)
BIN = OUT / "sp4096_train_dirichlet"
GRAPH = TASK / "results/sp4096_full/graph_10000_min1.bin"
BASE_SPEC = TASK / "results/sp4096_full/base_spec.txt"
SMPL_MODEL = TASK / "results/sp4096_full/models_5m/sp4096-s1sp1e6-5m.model"

subprocess.run(
    ["gcc", "-O3", "-march=native", "-fopenmp",
     str(TASK / "scripts/sp4096_train_dirichlet.c"), "-o", str(BIN), "-lm"],
    check=True,
)

base_proto = pb.ModelProto()
base_proto.ParseFromString(SP4096_MODEL.read_bytes())
chars = [x.piece for x in base_proto.pieces if x.type == 1 and len(x.piece) == 1]


def build_sp_model(tsv_path: Path, out_model: Path):
    pcs = ["<pad>", "<s>", "</s>", "<unk>"] + [f"<0x{b:02X}>" for b in range(256)] + list(chars)
    merged = []
    for line in tsv_path.read_text().splitlines():
        a, b, _, _ = line.split("\t")
        s = pcs[int(a)] + pcs[int(b)]
        pcs.append(s)
        merged.append(s)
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
    for rank, pc in enumerate(merged):
        sp = m.pieces.add()
        sp.piece = pc
        sp.score = -float(rank)
        sp.type = pb.ModelProto.SentencePiece.NORMAL
    base_score = -float(len(merged))
    for i, ch in enumerate(chars):
        sp = m.pieces.add()
        sp.piece = ch
        sp.score = base_score - float(i)
        sp.type = pb.ModelProto.SentencePiece.NORMAL
    out_model.write_bytes(m.SerializeToString())
    return merged


val_dir = TASK / "data/sp4096_it/sp4096-s1sp1e6-5m_r600k/val"
meta = json.loads((val_dir / "metadata.json").read_text())
toks = np.memmap(val_dir / "tokens.bin", dtype=np.dtype(meta.get("dtype", "uint16")), mode="r")
offs = np.load(val_dir / "offsets.npy")
sp_ref = exact_processor(str(SMPL_MODEL))
texts = [sp_ref.decode([int(x) for x in toks[offs[i]:offs[i+1]] if int(x) >= 4]) for i in range(len(offs) - 1)]
total_bytes = sum(len(t.encode("utf-8")) for t in texts)
ex_sent = "The researchers demonstrated that tokenization significantly affects generalization in language models."

configs = [
    ("dir_D1e12_c05", 1e12, 0.5, 0),
    ("dir_D1e8_c05", 1e8, 0.5, 0),
    ("dir_D3e7_c05", 3e7, 0.5, 0),
    ("dir_D1e7_c05", 1e7, 0.5, 0),
    ("dir_D3e6_c05", 3e6, 0.5, 0),
    ("dir_D1e6_c05", 1e6, 0.5, 0),
    ("dir_D1e7_c05_sp", 1e7, 0.5, 1),
    ("dir_D3e6_c05_sp", 3e6, 0.5, 1),
]

print(f"{'name':18s} | {'t_s':5s} | {'V*':5s} | {'c_T':5s} | {'p(▁)':6s} | {'2ch▁':4s} | {'rawBG':7s} | {'skip▁BG':7s} | {'>=5ch':6s} | {'lead':4s}", flush=True)
for name, D_val, c_val, sp_only in configs:
    tsv = OUT / f"{name}.tsv"
    mdl = OUT / f"{name}.model"
    t0 = time.time()
    p = subprocess.run(
        [str(BIN), str(GRAPH), str(BASE_SPEC), str(tsv), "4096", f"{D_val:.6e}", str(c_val), str(sp_only), "16"],
        capture_output=True, text=True, check=True,
    )
    el = time.time() - t0
    vstar = 4096
    for ln in p.stderr.splitlines():
        if "V*=" in ln:
            vstar = int(ln.split("V*=")[1].split(")")[0])
    merged = build_sp_model(tsv, mdl)
    sp = exact_processor(str(mdl))
    sp_id = sp.piece_to_id("▁")
    arr = np.concatenate([np.array(sp.encode(t), dtype=np.int64) for t in texts])
    c_T = total_bytes / len(arr)
    cnt = np.bincount(arr, minlength=4096)
    p_sp = cnt[sp_id] / len(arr)
    raw_bg = len(np.unique(arr[:-1] * 4096 + arr[1:]))
    nosp = arr[arr != sp_id]
    skip_bg = len(np.unique(nosp[:-1] * 4096 + nosp[1:]))
    lens = np.array([len(sp.id_to_piece(i)) for i in range(4096)], dtype=np.float64)
    cnt_nosp = cnt.copy()
    cnt_nosp[:4] = 0
    cnt_nosp[sp_id] = 0
    frac5 = float(cnt_nosp[lens >= 5].sum() / cnt_nosp.sum())
    n_lead = sum(1 for s in merged if s.startswith("▁"))
    n_2ch = sum(1 for s in merged if s.startswith("▁") and len(s) == 2)
    print(f"{name:18s} | {el:5.1f} | {vstar:5d} | {c_T:5.3f} | {p_sp*100:5.2f}% | {n_2ch:4d} | {raw_bg:7d} | {skip_bg:7d} | {frac5*100:5.1f}% | {n_lead:4d}", flush=True)
    print("  seg:", sp.encode_as_pieces(ex_sent), flush=True)
