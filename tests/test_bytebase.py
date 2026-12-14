import unittest

from ilc.bytebase import BOS, EOS, SPECIALS, encode_row_1024


class ByteBaseTests(unittest.TestCase):
    def test_encode_row_truncates_exact_length_with_eos(self):
        segs = [b"abc", b"defgh", b"ijkl"]
        ids, nb = encode_row_1024(segs, seq_len=10)
        self.assertEqual(len(ids), 10)
        self.assertEqual(ids[0], BOS)
        self.assertEqual(ids[1:4], [SPECIALS + b for b in b"abc"])
        self.assertEqual(ids[4], EOS)
        self.assertEqual(ids[5:10], [SPECIALS + b for b in b"defgh"])
        self.assertEqual(nb, 8)

    def test_encode_row_handles_eos_at_boundary(self):
        segs = [b"abcd", b"efgh"]
        ids, nb = encode_row_1024(segs, seq_len=6)
        self.assertEqual(ids, [BOS, SPECIALS + 97, SPECIALS + 98, SPECIALS + 99, SPECIALS + 100, EOS])
        self.assertEqual(nb, 4)


if __name__ == "__main__":
    unittest.main()
