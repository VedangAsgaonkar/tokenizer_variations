import glob
import json
import os
import tarfile
import time
import unicodedata
from pathlib import Path

import numpy as np
import sentencepiece as spm

from ilc.retokenize import byte_ids, exact_processor, piece_bytes

ROOT = Path("~/scratch/assignments/tokenizer_variations").expanduser()
TOKDIR = ROOT / "tokenizers"
VOCAB = 4096
SPECIALS = 4
SP4096_MODEL = TOKDIR / "fineweb_4096_bpe.model"
LLAMA2C_PREFIX = TOKDIR / "llama2c_tinystories_4096_bpe"
TM_DIR = TOKDIR / "tokenmonster"
TM_VOCAB = "english-4096-balanced-v1"
TM_KEEP = VOCAB - SPECIALS - 256
TIKTOKEN_DIR = TOKDIR / "tiktoken"


class SentencePieceTok:
    def __init__(self, name, model_path):
        self.name = name
        self.sp = exact_processor(model_path)
        self.table = piece_bytes(self.sp)
        self.bids = byte_ids(self.sp)
        self.vocab_size = self.sp.get_piece_size()

    def encode(self, text):
        return self.sp.encode(text)

    def byte_id(self, b):
        return self.bids[b]

    def decode(self, ids):
        return b"".join(self.table[i] for i in ids)


class TiktokenTok:
    def __init__(self, name="cl100k_4096", base="cl100k_base"):
        os.environ["TIKTOKEN_CACHE_DIR"] = str(TIKTOKEN_DIR)
        import tiktoken
        full = tiktoken.get_encoding(base)
        keep = VOCAB - SPECIALS
        ranks = {k: v for k, v in full._mergeable_ranks.items() if v < keep}
        assert sorted(ranks.values()) == list(range(keep))
        self.name = name
        self.enc = tiktoken.Encoding(name=name, pat_str=full._pat_str, mergeable_ranks=ranks, special_tokens={})
        self.bids = [ranks[bytes([b])] + SPECIALS for b in range(256)]
        self.vocab_size = keep + SPECIALS

    def encode(self, text):
        return [i + SPECIALS for i in self.enc.encode_ordinary(text)]

    def byte_id(self, b):
        return self.bids[b]

    def decode(self, ids):
        return self.enc.decode_bytes([i - SPECIALS for i in ids if i >= SPECIALS])


class TokenMonsterByteTok:
    def __init__(self, name="tokenmonster_4096", vocab=TM_VOCAB, keep=TM_KEEP):
        import tokenmonster
        TM_DIR.mkdir(parents=True, exist_ok=True)
        tokenmonster.set_local_directory(str(TM_DIR))
        self.name = name
        self.tm = tokenmonster.load(vocab)
        self.tm.resize(keep)
        self.tm.reset_token_ids()
        assert int(self.tm.vocab_size) == keep, self.tm.vocab_size
        self.base = SPECIALS + 256
        self.vocab_size = self.base + keep
        self.safe = {}

    def char_safe(self, c):
        ok = self.safe.get(c)
        if ok is None:
            ok = unicodedata.normalize("NFD", c) == c and self.tm.decode(self.tm.tokenize(c)) == c
            self.safe[c] = ok
        return ok

    def run_ids(self, run):
        ids = [int(i) for i in self.tm.tokenize(run)]
        if self.tm.decode(ids) == run:
            return [i + self.base for i in ids]
        return [self.byte_id(b) for b in run.encode("utf-8")]

    def encode(self, text):
        out, run = [], []
        for c in text:
            if self.char_safe(c):
                run.append(c)
                continue
            if run:
                out += self.run_ids("".join(run))
                run = []
            out += [self.byte_id(b) for b in c.encode("utf-8")]
        if run:
            out += self.run_ids("".join(run))
        return out

    def byte_id(self, b):
        return SPECIALS + b

    def decode(self, ids):
        out, run = bytearray(), []
        for i in list(ids) + [None]:
            if i is not None and i >= self.base:
                run.append(i - self.base)
                continue
            if run:
                out += self.tm.decode(run).encode("utf-8")
                run = []
            if i is not None and i >= SPECIALS:
                out.append(i - SPECIALS)
        return bytes(out)


def load(name):
    if name == "sp4096":
        return SentencePieceTok("sp4096", SP4096_MODEL)
    if name == "llama2c_4096":
        return SentencePieceTok("llama2c_4096", f"{LLAMA2C_PREFIX}.model")
    if name == "cl100k_4096":
        return TiktokenTok()
    if name == "tokenmonster_4096":
        return TokenMonsterByteTok()
    raise KeyError(name)


def train_llama2c(text_file, prefix=LLAMA2C_PREFIX):
    spm.SentencePieceTrainer.train(
        input=str(text_file), model_prefix=str(prefix), model_type="bpe", vocab_size=VOCAB, self_test_sample_size=0,
        input_format="text", character_coverage=1.0, num_threads=os.cpu_count(), split_digits=True,
        allow_whitespace_only_pieces=True, byte_fallback=True, unk_surface=r" \342\201\207 ",
        normalization_rule_name="identity", pad_id=0, bos_id=1, eos_id=2, unk_id=3)
    return Path(f"{prefix}.model")


def build_llama2c(archive: str, work_dir: str, prefix: str = str(LLAMA2C_PREFIX), num_shards: int = 10,
                  run_id: str = "") -> None:
    work = Path(work_dir).expanduser()
    shards_dir = work / "TinyStories_all_data"
    t0 = time.time()
    print(dict(run_id=run_id, node=os.uname().nodename, cpus=os.cpu_count()), flush=True)
    if not shards_dir.exists() or not any(shards_dir.glob("*.json")):
        shards_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(Path(archive).expanduser(), "r:gz") as tar:
            tar.extractall(shards_dir, filter="data")
    shards = sorted(glob.glob(str(shards_dir / "*.json")))
    print(dict(shards=len(shards), extracted_s=round(time.time() - t0, 1)), flush=True)
    tiny = work / "tiny.txt"
    stories = 0
    with open(tiny, "w", encoding="utf-8") as of:
        for shard in shards[:num_shards]:
            for example in json.loads(Path(shard).read_text()):
                of.write(example["story"].strip() + "\n")
                stories += 1
    print(dict(tiny_txt_mb=round(tiny.stat().st_size / 2**20, 1), stories=stories,
               shards_used=[Path(s).name for s in shards[:num_shards]]), flush=True)
    model = train_llama2c(tiny, Path(prefix).expanduser())
    print(dict(model=str(model), vocab=spm.SentencePieceProcessor(model_file=str(model)).get_piece_size(),
               elapsed_s=round(time.time() - t0, 1)), flush=True)


def sample_texts(n=1000, split="val"):
    src = ROOT / "data" / "sp4096" / split
    meta = json.loads((src / "metadata.json").read_text())
    tokens = np.memmap(src / "tokens.bin", dtype=meta["dtype"], mode="r")
    offsets = np.load(src / "offsets.npy")
    table = piece_bytes(exact_processor(SP4096_MODEL))
    out = []
    for r in range(min(n, len(offsets) - 1)):
        ids = tokens[offsets[r]:offsets[r + 1]]
        raw = b"".join(table[int(i)] for i in ids if int(i) > 3)
        out.append(raw.decode("utf-8", errors="ignore"))
    return out


def check(names, n=1000, split="val"):
    texts = sample_texts(n, split)
    nbytes = sum(len(t.encode("utf-8")) for t in texts)
    rows = []
    for name in names:
        tok = load(name)
        ntok, bad = 0, 0
        for t in texts:
            ids = tok.encode(t)
            ntok += len(ids)
            bad += tok.decode(ids) != t.encode("utf-8")
            assert max(ids) < tok.vocab_size
        assert all(tok.decode([tok.byte_id(b)]) == bytes([b]) for b in range(256))
        rows.append(dict(name=name, split=split, vocab_size=tok.vocab_size, rows=len(texts),
                         bytes_per_token=round(nbytes / ntok, 4), roundtrip_failures=bad))
    return rows


def submit_llama2c(dry_run=True):
    from ilc.submit import CPU_RAMBO, submit_target
    tiny = ROOT / "tinystories"
    args = dict(archive=str(tiny / "raw" / "TinyStories_all_data.tar.gz"), work_dir=str(tiny),
                prefix=str(LLAMA2C_PREFIX))
    args = {k: v.replace(str(Path.home()), "~", 1) for k, v in args.items()}
    import dataclasses
    cpu = dataclasses.replace(CPU_RAMBO, nodelist=None)
    return submit_target("tok4096-setup", "llama2c", "ilc.tok4096:build_llama2c", args, cpu, dry_run=dry_run)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] in (["submit-llama2c"], ["submit-llama2c-dry"]):
        job = submit_llama2c(dry_run=sys.argv[1] == "submit-llama2c-dry")
        if job is not None:
            print("llama2c", job.id, job.run_id, job.log, flush=True)
    else:
        names = sys.argv[1:] or ["sp4096", "cl100k_4096", "tokenmonster_4096"]
        for split, n in (("val", 1000), ("train", 3000)):
            for row in check(names, n, split):
                print(row, flush=True)
