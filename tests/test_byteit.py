import ctypes
import unittest

import numpy as np

from ilc.byteit import EOS, MODES, SPECIALS, ByteMergeTok, load_lib


def sequential_encode(seg, merges):
    ids = [SPECIALS + b for b in seg]
    for r, (a, b) in enumerate(merges):
        nid = SPECIALS + 256 + r
        out = []
        i = 0
        while i < len(ids):
            if ids[i] == a and i + 1 < len(ids) and ids[i + 1] == b:
                out.append(nid)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids


class ByteITTests(unittest.TestCase):
    def test_all_modes_train_and_roundtrip(self):
        lib = load_lib()
        sample = (b"the quick brown fox jumps over the lazy dog! aaaa bbbb 12345 " * 200)
        raw = np.frombuffer(sample, dtype=np.uint8)
        target_v = SPECIALS + 256 + 24
        for mode_name, mode_id in MODES.items():
            seq = (raw.astype(np.uint16) + SPECIALS).copy()
            seq[500] = EOS
            eval_start = len(seq) // 2 if mode_name == "min_bigram" else 0
            out_a = np.empty(24, dtype=np.uint16)
            out_b = np.empty(24, dtype=np.uint16)
            out_c = np.empty(24, dtype=np.int64)
            out_s = np.empty(24, dtype=np.float64)
            made = lib.train_merges(
                seq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                len(seq), target_v, mode_id, 0, 2, 16, eval_start,
                out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            self.assertEqual(made, 24, mode_name)
            tok = ByteMergeTok(mode_name, list(zip(out_a.tolist(), out_b.tolist())))
            segs = [b"the quick brown fox aaaa bbbb", bytes(range(256)), b"aaaaa", b""]
            enc = tok.encode_segments(segs)
            for seg, ids in zip(segs, enc):
                self.assertEqual(tok.decode(ids), seg, mode_name)
                self.assertEqual(ids, sequential_encode(seg, tok.merges), mode_name)

    def test_max_len_cap_respected(self):
        lib = load_lib()
        sample = b"the quick brown fox " * 500
        seq = (np.frombuffer(sample, dtype=np.uint8).astype(np.uint16) + SPECIALS).copy()
        out_a = np.empty(16, dtype=np.uint16)
        out_b = np.empty(16, dtype=np.uint16)
        out_c = np.empty(16, dtype=np.int64)
        out_s = np.empty(16, dtype=np.float64)
        made = lib.train_merges(
            seq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            len(seq), SPECIALS + 256 + 16, MODES["bpe"], 2, 2, 0, 0,
            out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            out_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        self.assertGreater(made, 0)
        tok = ByteMergeTok("L2", list(zip(out_a[:made].tolist(), out_b[:made].tolist())))
        self.assertLessEqual(max(len(p) for p in tok.pieces[SPECIALS:]), 2)


if __name__ == "__main__":
    unittest.main()
