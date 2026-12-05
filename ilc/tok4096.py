import json
import os
from pathlib import Path

import numpy as np
import sentencepiece as spm

from ilc.retokenize import exact_processor, piece_bytes

ROOT = Path("~/scratch/assignments/tokenizer_variations").expanduser()
TOKDIR = ROOT / "tokenizers"
VOCAB = 4096
SPECIALS = 4
SP4096_MODEL = TOKDIR / "fineweb_4096_bpe.model"
LLAMA2C_PREFIX = TOKDIR / "llama2c_tinystories_4096_bpe"
TM_DIR = TOKDIR / "tokenmonster"
TM_VOCAB = "english-4096-balanced-v1"
TIKTOKEN_DIR = TOKDIR / "tiktoken"


class SentencePieceTok:
    def __init__(self, name, model_path):
        self.name = name
        self.sp = exact_processor(model_path)
        self.table = piece_bytes(self.sp)
        self.vocab_size = self.sp.get_piece_size()

    def encode(self, text):
        return self.sp.encode(text)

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
        self.vocab_size = keep + SPECIALS

    def encode(self, text):
        return [i + SPECIALS for i in self.enc.encode_ordinary(text)]

    def decode(self, ids):
        return self.enc.decode_bytes([i - SPECIALS for i in ids if i >= SPECIALS])


class TokenMonsterTok:
    def __init__(self, name="tokenmonster_4096", vocab=TM_VOCAB):
        import tokenmonster
        TM_DIR.mkdir(parents=True, exist_ok=True)
        tokenmonster.set_local_directory(str(TM_DIR))
        self.name = name
        self.vocab = tokenmonster.load(vocab)
        self.vocab_size = int(self.vocab.vocab_size) + SPECIALS

    def encode(self, text):
        return (np.asarray(self.vocab.tokenize(text), dtype=np.int64) + SPECIALS).tolist()

    def decode(self, ids):
        return self.vocab.decode([i - SPECIALS for i in ids if i >= SPECIALS]).encode("utf-8")


def train_llama2c(text_file, prefix=LLAMA2C_PREFIX, input_sentence_size=200_000):
    spm.SentencePieceTrainer.train(
        input=str(text_file), model_prefix=str(prefix), model_type="bpe", vocab_size=VOCAB, self_test_sample_size=0,
        input_format="text", character_coverage=1.0, num_threads=os.cpu_count(), split_digits=True,
        allow_whitespace_only_pieces=True, byte_fallback=True, unk_surface=r" \342\201\207 ",
        normalization_rule_name="identity", input_sentence_size=input_sentence_size, shuffle_input_sentence=True,
        pad_id=0, bos_id=1, eos_id=2, unk_id=3)
    return Path(f"{prefix}.model")


def load(name):
    if name == "sp4096":
        return SentencePieceTok("sp4096", SP4096_MODEL)
    if name == "llama2c_4096":
        return SentencePieceTok("llama2c_4096", f"{LLAMA2C_PREFIX}.model")
    if name == "cl100k_4096":
        return TiktokenTok()
    if name == "tokenmonster_4096":
        return TokenMonsterTok()
    raise KeyError(name)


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


def check(names, n=1000):
    texts = sample_texts(n)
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
        rows.append(dict(name=name, vocab_size=tok.vocab_size, rows=len(texts), bytes_per_token=nbytes / ntok,
                         roundtrip_failures=bad))
    return rows


if __name__ == "__main__":
    import sys
    for row in check(sys.argv[1:] or ["sp4096", "cl100k_4096", "tokenmonster_4096"]):
        print(row)
