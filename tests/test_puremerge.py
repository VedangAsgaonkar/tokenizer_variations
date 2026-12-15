import ctypes
import unittest

import numpy as np

from ilc.byteit import EOS, SPECIALS, ByteMergeTok, load_lib
from ilc.puremerge import D_REF_RATIO, PURE_MODES, SPECS
from tests.test_byteit import sequential_encode


def run_pure(seq, n_merges, mode_name, param, scale_param=False):
    lib = load_lib()
    work = seq.copy()
    out_a = np.empty(n_merges, dtype=np.uint16)
    out_b = np.empty(n_merges, dtype=np.uint16)
    out_c = np.empty(n_merges, dtype=np.int64)
    out_s = np.empty(n_merges, dtype=np.float64)
    nb = float(len(work))
    d_eff = D_REF_RATIO * nb
    eff_param = param * nb if scale_param else param
    made = lib.train_pure_merges(
        work.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        len(work), SPECIALS + 256 + n_merges, PURE_MODES[mode_name], eff_param, d_eff,
        out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return made, list(zip(out_a[:made].tolist(), out_b[:made].tolist())), out_s[:made].tolist()


class PureMergeTests(unittest.TestCase):
    def test_all_specs_train_roundtrip_and_scale_invariance(self):
        rng = np.random.default_rng(7)
        words = [b"the ", b"of ", b"and ", b"to ", b"in ", b"that ", b"is ", b"for ",
                 b"your ", b"nation ", b"ghost ", b"quick ", b"brown ", b"fox ", b"12345 "]
        probs = np.array([15, 13, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2.5, 2, 1.5, 1], dtype=np.float64)
        probs /= probs.sum()
        chunks = [words[i] for i in rng.choice(len(words), size=2500, p=probs)]
        raw = np.frombuffer(b"".join(chunks), dtype=np.uint8)
        seq1 = np.concatenate([(raw.astype(np.uint16) + SPECIALS), np.array([EOS], dtype=np.uint16)])
        seq1[1000] = EOS
        seq2 = np.concatenate([seq1, seq1])
        segs = [b"the quick brown fox of your nation ghost.", bytes(range(256)), b"aaaaa", b""]
        for spec in SPECS:
            made1, m1, _ = run_pure(seq1, 10, spec["mode"], spec["param"], spec["scale_param"])
            made2, m2, _ = run_pure(seq2, 10, spec["mode"], spec["param"], spec["scale_param"])
            self.assertEqual(made1, 10, spec["name"])
            self.assertEqual(made2, 10, spec["name"])
            self.assertEqual(m1, m2, f"scale invariance failed for {spec['name']}")
            tok = ByteMergeTok(spec["name"], m1)
            enc = tok.encode_segments(segs)
            for seg, ids in zip(segs, enc):
                self.assertEqual(tok.decode(ids), seg, spec["name"])
                self.assertEqual(ids, sequential_encode(seg, tok.merges), spec["name"])

    def test_delta_s1_xor_vs_markov(self):
        rng = np.random.default_rng(0)
        n = 6000
        a = rng.integers(0, 2, size=n)
        b = rng.integers(0, 2, size=n)
        z = a ^ b
        xor_seq = np.empty(3 * n, dtype=np.uint16)
        xor_seq[0::3] = SPECIALS + 65 + a
        xor_seq[1::3] = SPECIALS + 67 + b
        xor_seq[2::3] = SPECIALS + 69 + z
        made, merges, scores = run_pure(xor_seq, 3, "dS1", 0.0)
        self.assertEqual(made, 3)
        self.assertGreater(scores[0], 1000.0)
        self.assertGreater(scores[1], 1000.0)
        self.assertLess(scores[2], 30.0)
        for ma, mb in merges[:2]:
            self.assertIn((ma - SPECIALS, mb - SPECIALS),
                          {(65, 67), (65, 68), (66, 67), (66, 68), (67, 69), (67, 70), (68, 69), (68, 70)})

        made_r, merges_r, scores_r = run_pure(xor_seq, 3, "suffixKL", 0.0)
        self.assertEqual(made_r, 3)
        self.assertGreater(scores_r[0], 1000.0)
        self.assertGreater(scores_r[1], 1000.0)
        self.assertLess(scores_r[2], 30.0)
        for ma, mb in merges_r[:2]:
            self.assertIn(ma - SPECIALS, (65, 66))
            self.assertIn(mb - SPECIALS, (67, 68))

        markov = np.empty(12000, dtype=np.uint16)
        cur = 0
        for i in range(len(markov)):
            markov[i] = SPECIALS + 65 + cur
            cur = 1 - cur if rng.random() < 0.8 else cur
        made_m, _, scores_m = run_pure(markov, 1, "dS1", 0.0)
        self.assertEqual(made_m, 1)
        self.assertLess(scores_m[0], 50.0)

    def test_train_it_merges_exact_and_scale_invariant(self):
        lib = load_lib()
        rng = np.random.default_rng(11)
        words = [b"the ", b"of ", b"and ", b"to ", b"in ", b"that ", b"is ", b"for ",
                 b"your ", b"nation ", b"ghost ", b"quick ", b"brown ", b"fox ", b"12345 "]
        probs = np.array([15, 13, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2.5, 2, 1.5, 1], dtype=np.float64)
        probs /= probs.sum()
        chunks = [words[i] for i in rng.choice(len(words), size=2500, p=probs)]
        raw = np.frombuffer(b"".join(chunks), dtype=np.uint8)
        seq1 = np.concatenate([(raw.astype(np.uint16) + SPECIALS), np.array([EOS], dtype=np.uint16)])
        seq1[1000] = EOS
        seq2 = np.concatenate([seq1, seq1])

        def run_it(seq, n_merges, w_m, w_s, w_s1, w_ct, w_br, w_bg, w_v, p_exp=0.0):
            work = seq.copy()
            oa = np.empty(n_merges, dtype=np.uint16)
            ob = np.empty(n_merges, dtype=np.uint16)
            oc = np.empty(n_merges, dtype=np.int64)
            os_ = np.empty(n_merges, dtype=np.float64)
            nb = float(np.sum(work >= SPECIALS))
            tau_bg = (1.0 / 32_730_000.0) * nb
            d_eff = D_REF_RATIO * nb
            made = lib.train_it_merges(
                work.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                len(work), SPECIALS + 256 + n_merges,
                w_m, w_s, w_s1, w_ct, w_br, w_bg, w_v,
                tau_bg, d_eff, 1.2, p_exp,
                oa.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ob.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                oc.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                os_.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            return made, list(zip(oa[:made].tolist(), ob[:made].tolist())), os_[:made].tolist()

        _, m_bpe, _ = run_pure(seq1, 10, "dM", 0.0)
        _, m_it_bpe, _ = run_it(seq1, 10, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.assertEqual(m_bpe, m_it_bpe)

        _, m_s1, _ = run_pure(seq1, 10, "dS1", 0.0)
        _, m_it_s1, _ = run_it(seq1, 10, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
        self.assertEqual(m_s1, m_it_s1)

        _, m1, s1 = run_it(seq1, 10, 0.0, 0.0558, 0.0940, 0.035, 0.010, 1e-7, 0.0, 0.0)
        _, m2, s2 = run_it(seq2, 10, 0.0, 0.0558, 0.0940, 0.035, 0.010, 1e-7, 0.0, 0.0)
        self.assertEqual(m1, m2)
        for x, y in zip(s1, s2):
            self.assertAlmostEqual(x, y, places=8)

        _, mp1, sp1 = run_it(seq1, 10, 0.0, 0.0558, 0.0940, 0.0, 0.0, 0.0, 0.0, 0.4)
        _, mp2, sp2 = run_it(seq2, 10, 0.0, 0.0558, 0.0940, 0.0, 0.0, 0.0, 0.0, 0.4)
        self.assertEqual(mp1, mp2)
        for x, y in zip(sp1, sp2):
            self.assertAlmostEqual(x, y, places=8)


if __name__ == "__main__":
    unittest.main()
