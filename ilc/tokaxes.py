import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import sentencepiece as spm

from ilc.retokenize import (BOS, EOS, PAD, exact_processor, git_commit, piece_bytes, row_segments, sha256, split_valid,
                            write_split)
from ilc.segment import chunker
from ilc.tok4096 import ROOT, SP4096_MODEL, TOKDIR, VOCAB, build as build_tok

CAPS = (3, 4, 6, 8, 16)
TEXT_ROWS = (600_000, 800_000)
SENTENCES = 2_000_000
DROPOUTS = (0.05, 0.1)
UNIQUE_ROWS = 600_000
REP_ROWS = 30_000
BLOCKS = 32
SEED = 20261209
STATE = {}


def maxlen_name(cap):
    return f"bpe4096-L{cap}"


def maxlen_model(cap, base=TOKDIR):
    return Path(base) / f"bpe4096_dclm_L{cap}.model"


def dropout_name(p, rep=False):
    return f"sp4096-drop{p:g}" + ("-rep32" if rep else "")


def rows_between(split, start, stop):
    src = ROOT / "data" / "sp4096" / split
    meta = json.loads((src / "metadata.json").read_text())
    tokens = np.memmap(src / "tokens.bin", dtype=meta["dtype"], mode="r")
    offsets = np.load(src / "offsets.npy")
    return [np.asarray(tokens[offsets[r]:offsets[r + 1]]) for r in range(start, min(stop, len(offsets) - 1))]


def write_text(path, start, stop):
    table = piece_bytes(exact_processor(SP4096_MODEL))
    lines = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows_between("train", start, stop):
            for seg in row_segments(row.tolist(), table):
                for line in split_valid(seg)[1].decode("utf-8").split("\n"):
                    if line.strip():
                        f.write(line + "\n")
                        lines += 1
    return lines


def train_cap(args):
    cap, text, threads, base = args
    spm.set_random_generator_seed(SEED)
    prefix = str(maxlen_model(cap, base))[:-len(".model")]
    spm.SentencePieceTrainer.train(
        input=str(text), model_prefix=prefix, model_type="bpe", vocab_size=VOCAB, character_coverage=0.999,
        split_digits=True, hard_vocab_limit=False, byte_fallback=True, unk_id=3, bos_id=1, eos_id=2, pad_id=0,
        max_sentencepiece_length=cap, normalization_rule_name="nmt_nfkc", add_dummy_prefix=False,
        remove_extra_whitespaces=True, input_sentence_size=SENTENCES, shuffle_input_sentence=True,
        num_threads=threads, max_sentence_length=16384, minloglevel=1)
    sp = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
    assert sp.get_piece_size() == VOCAB, sp.get_piece_size()
    lengths = [len(sp.id_to_piece(i)) for i in range(sp.get_piece_size()) if not (sp.is_byte(i) or sp.is_control(i) or sp.is_unknown(i))]
    return cap, max(lengths), float(np.mean(lengths))


def build_maxlen(work_dir: str, out_root: str, train_rows: int = UNIQUE_ROWS, workers: int = 32, run_id: str = "") -> None:
    t0 = time.time()
    work = Path(work_dir).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    text = work / "dclm_rows_600k_800k.txt"
    print(dict(run_id=run_id, node=os.uname().nodename, cpus=os.cpu_count(), caps=CAPS), flush=True)
    if not text.exists():
        lines = write_text(text, *TEXT_ROWS)
        print(dict(text=str(text), lines=lines, mb=round(text.stat().st_size / 2 ** 20), elapsed=round(time.time() - t0)),
              flush=True)
    todo = [c for c in CAPS if not maxlen_model(c).exists()]
    threads = max(1, (os.cpu_count() or 8) // max(1, len(todo)))
    with get_context("spawn").Pool(len(todo) or 1) as pool:
        for cap, longest, mean in pool.imap(train_cap, [(c, text, threads, TOKDIR) for c in todo]):
            print(dict(cap=cap, model=str(maxlen_model(cap)), longest_piece=longest, mean_piece_chars=round(mean, 2),
                       elapsed=round(time.time() - t0)), flush=True)
    build_tok([maxlen_name(c) for c in CAPS], out_root, train_rows=train_rows, workers=workers, run_id=run_id)
    print(dict(done=out_root, elapsed=round(time.time() - t0)), flush=True)


class DropoutBPE:
    def __init__(self, model=SP4096_MODEL):
        self.sp = exact_processor(model)
        self.table = piece_bytes(self.sp)
        self.score, self.ids = {}, {}
        for i in range(self.sp.get_piece_size()):
            if not (self.sp.is_byte(i) or self.sp.is_control(i) or self.sp.is_unknown(i)):
                piece = self.sp.id_to_piece(i).replace("▁", " ")
                self.score[piece] = self.sp.get_score(i)
                self.ids[piece] = i
        self.bytes = {int(self.sp.id_to_piece(i)[3:5], 16): i for i in range(self.sp.get_piece_size()) if self.sp.is_byte(i)}
        self.pat = chunker(self.ids)

    def word(self, w, p, rng):
        syms, uids, dropped, nxt = list(w), list(range(len(w))), set(), len(w)
        while True:
            best = None
            for k in range(len(syms) - 1):
                if (uids[k], uids[k + 1]) in dropped:
                    continue
                s = self.score.get(syms[k] + syms[k + 1])
                if s is not None and (best is None or s > best[0]):
                    best = (s, k)
            if best is None:
                break
            k = best[1]
            if p > 0 and rng.random() < p:
                dropped.add((uids[k], uids[k + 1]))
                continue
            syms[k:k + 2] = [syms[k] + syms[k + 1]]
            uids[k:k + 2] = [nxt]
            nxt += 1
        out = []
        for s in syms:
            i = self.ids.get(s)
            out += [i] if i is not None else [self.bytes[b] for b in s.encode("utf-8")]
        return out

    def text(self, t, p, rng):
        out = []
        for w in self.pat.findall(t):
            out += self.word(w, p, rng)
        return out

    def row(self, segs, p, rng):
        ids = [BOS]
        for k, seg in enumerate(segs):
            if k:
                ids.append(EOS)
            head, mid, tail = split_valid(seg)
            ids += [self.bytes[b] for b in head]
            if mid:
                ids += self.text(mid.decode("utf-8"), p, rng)
            ids += [self.bytes[b] for b in tail]
        return ids


def dropout_shard(span):
    start, stop = span
    enc, rows, p, block = STATE["enc"], STATE["rows"], STATE["p"], STATE["block"]
    toks, lens = [], []
    for r in range(start, stop):
        segs = row_segments(rows[r].tolist(), enc.table)
        rng = np.random.default_rng([SEED, int(round(p * 1000)), block, r])
        ids = enc.row(segs, p, rng)
        if row_segments(ids, enc.table) != segs:
            raise RuntimeError(f"p={p} block {block} row {r} does not round-trip")
        toks.append(np.asarray(ids, dtype=np.uint16))
        lens.append(len(ids))
    return start, np.concatenate(toks), np.asarray(lens, dtype=np.int64)


def encode_block(enc, rows, p, block, workers, chunk=500):
    STATE.update(enc=enc, rows=rows, p=p, block=block)
    spans = [(s, min(s + chunk, len(rows))) for s in range(0, len(rows), chunk)]
    parts, lens = [], []
    with get_context("fork").Pool(workers) as pool:
        for start, t, n in pool.imap(dropout_shard, spans):
            parts.append(t)
            lens.append(n)
    return parts, np.concatenate(lens)


def check_deterministic(enc, rows):
    for r, row in enumerate(rows):
        segs = row_segments(row.tolist(), enc.table)
        if enc.row(segs, 0.0, None) != row.tolist():
            raise RuntimeError(f"p=0 differs from sp4096 on row {r}")


def write(out_root, name, split, parts, lens, row_bytes, extra):
    meta = dict(pad_multiple=128, pad_id=PAD, bos_id=BOS, eos_id=EOS, git_commit=git_commit(),
                created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), roundtrip_mismatches=0, retokenized=True,
                source_dataset=str(ROOT / "data" / "sp4096" / split), source_tokenizer=SP4096_MODEL.name,
                source_tokenizer_sha256=sha256(SP4096_MODEL), vocab_size=VOCAB, tag=name, tokenizer=SP4096_MODEL.name,
                tokenizer_sha256=sha256(SP4096_MODEL), **extra)
    meta = write_split(Path(out_root).expanduser() / name / split, parts, lens, row_bytes, meta)
    print(dict(name=name, split=split, rows=meta["num_sequences"], tokens=meta["num_tokens"], seq_len=meta["seq_len"],
               tokens_per_row=round(meta["num_tokens"] / meta["num_sequences"], 1)), flush=True)


def build_dropout(out_root: str, unique_rows: int = UNIQUE_ROWS, rep_rows: int = REP_ROWS, blocks: int = BLOCKS,
                  workers: int = 32, run_id: str = "") -> None:
    t0 = time.time()
    print(dict(run_id=run_id, node=os.uname().nodename, cpus=os.cpu_count(), dropouts=DROPOUTS), flush=True)
    enc = DropoutBPE()
    val = rows_between("val", 0, 10 ** 9)
    check_deterministic(enc, val)
    check_deterministic(enc, rows_between("train", 0, 2000))
    print(dict(p0_matches_sp4096="val (all rows) and train rows 0-1999", elapsed=round(time.time() - t0)), flush=True)
    src = ROOT / "data" / "sp4096"
    val_bytes = np.load(src / "val" / "row_bytes.npy").astype(np.int64)
    train_bytes = np.load(src / "train" / "row_bytes.npy").astype(np.int64)
    rows = rows_between("train", 0, unique_rows)
    for p in DROPOUTS:
        common = dict(bpe_dropout=p, dropout_rule="sentencepiece-style: the best-scoring merge is skipped with prob p "
                      "and stays skipped until a neighbour changes", dropout_seed=[SEED, int(round(p * 1000))])
        for rep in (False, True):
            name = dropout_name(p, rep)
            vp, vl = encode_block(enc, val, 0.0, 0, workers, 50)
            write(out_root, name, "val", vp, vl, val_bytes, dict(common, data_seed=None, source_rows="all",
                                                                 val_dropout=0.0))
            if not rep:
                tp, tl = encode_block(enc, rows, p, 0, workers)
                write(out_root, name, "train", tp, tl, train_bytes[:unique_rows],
                      dict(common, data_seed=42, source_rows=f"first {unique_rows} rows of sp4096/train"))
            else:
                parts, lens = [], []
                for b in range(blocks):
                    bp, bl = encode_block(enc, rows[:rep_rows], p, b, workers)
                    parts += bp
                    lens.append(bl)
                write(out_root, name, "train", parts, np.concatenate(lens), np.tile(train_bytes[:rep_rows], blocks),
                      dict(common, data_seed=42, segmentation_blocks=blocks, rows_per_block=rep_rows,
                           source_rows=f"first {rep_rows} rows of sp4096/train, block e = dropout seed e"))
            print(dict(p=p, rep=rep, elapsed=round(time.time() - t0)), flush=True)
    print(dict(done=out_root, elapsed=round(time.time() - t0)), flush=True)


def submit(kind, dry_run=True):
    import dataclasses
    from ilc.submit import CPU_RAMBO, DATA, ROOT as R, submit_target
    cpu = dataclasses.replace(CPU_RAMBO, nodelist=None, time="12:00:00", mem="192G", cpus_per_task=32)
    if kind == "maxlen":
        return submit_target("tokaxes", "build-maxlen", "ilc.tokaxes:build_maxlen",
                             dict(work_dir=f"{R}/tokaxes/maxlen_text", out_root=DATA), cpu, dry_run=dry_run)
    return submit_target("tokaxes", "build-dropout", "ilc.tokaxes:build_dropout", dict(out_root=DATA), cpu,
                         dry_run=dry_run)


if __name__ == "__main__":
    import sys
    kind, dry = sys.argv[1], sys.argv[2:3] == ["dry"]
    job = submit(kind, dry_run=dry)
    if job is not None:
        print(kind, job.id, job.run_id, job.log, flush=True)
