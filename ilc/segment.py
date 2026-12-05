import os
import pickle
import re
import time
from array import array
from collections import Counter
from pathlib import Path

import numpy as np

from ilc.retokenize import exact_processor, piece_bytes, row_segments, split_valid
from ilc.tok4096 import SP4096_MODEL, source_rows

SPECIALS = 4
ALPHA = 2.5
LOW_MUS = (1e3,) + tuple(round(0.3 - 0.05 * k, 2) for k in range(21))
HIGH_MUS = (1e3,) + tuple(round(2.2 - 0.05 * k, 2) for k in range(25))
ITERS = 4
DAMP = 0.5


def vocab(model=SP4096_MODEL):
    sp = exact_processor(model)
    pieces, byte_id = {}, {}
    for i in range(sp.get_piece_size()):
        if sp.is_byte(i):
            byte_id[int(sp.id_to_piece(i)[3:5], 16)] = i
        elif not (sp.is_control(i) or sp.is_unknown(i)):
            pieces[sp.id_to_piece(i).replace("▁", " ")] = i
    return sp, pieces, byte_id


def chunker(pieces):
    cls = "".join(re.escape(c) for c in sorted(c for c in pieces if len(c) == 1 and c != " "))
    return re.compile(rf" ?[{cls}]+| |[^{cls} ]")


def word_counts(rows, table, pieces, byte_id):
    pat = chunker(pieces)
    words = Counter()
    forced = np.zeros(len(table), dtype=np.float64)
    nbytes = 0
    for row in rows:
        for seg in row_segments(row.tolist(), table):
            nbytes += len(seg)
            head, mid, tail = split_valid(seg)
            for b in head + tail:
                forced[byte_id[b]] += 1
            words.update(pat.findall(mid.decode("utf-8")))
    for w in [w for w in words if w not in pieces and len(w) == 1]:
        for b in w.encode("utf-8"):
            forced[byte_id[b]] += words[w]
        del words[w]
    return words, forced, nbytes


class Lattice:
    def __init__(self, words, pieces):
        maxlen = max(map(len, pieces))
        self.words = list(words)
        self.freq = np.array([words[w] for w in self.words], dtype=np.float64)
        lens = np.array([len(w) for w in self.words], dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(lens + 1)[:-1]])
        self.ends = self.starts + lens
        self.n_nodes = int(self.ends[-1]) + 1
        src, dst, tok, lev = array("q"), array("q"), array("i"), array("i")
        for b, w in zip(self.starts.tolist(), self.words):
            n = len(w)
            for i in range(n):
                for j in range(i + 1, min(n, i + maxlen) + 1):
                    t = pieces.get(w[i:j])
                    if t is not None:
                        src.append(b + i)
                        dst.append(b + j)
                        tok.append(t)
                        lev.append(j)
        src, dst, tok, lev = (np.frombuffer(a, dtype=d) for a, d in
                              ((src, np.int64), (dst, np.int64), (tok, np.int32), (lev, np.int32)))
        order = np.lexsort((dst, lev))
        self.src, self.dst, self.tok, lev = src[order], dst[order], tok[order], lev[order]
        bounds = np.flatnonzero(np.diff(lev)) + 1
        self.levels = list(zip(np.concatenate([[0], bounds]).tolist(), np.concatenate([bounds, [len(lev)]]).tolist()))
        self.word_of_node = np.repeat(np.arange(len(self.words)), lens + 1)

    def solve(self, token_cost, vocab_size):
        cost = token_cost[self.tok]
        best = np.full(self.n_nodes, np.inf)
        best[self.starts] = 0.0
        choice = np.full(self.n_nodes, -1, dtype=np.int64)
        for lo, hi in self.levels:
            cand = best[self.src[lo:hi]] + cost[lo:hi]
            d = self.dst[lo:hi]
            order = np.lexsort((cand, d))
            ds = d[order]
            first = order[np.concatenate([[True], ds[1:] != ds[:-1]])]
            better = cand[first] < best[d[first]]
            best[d[first[better]]] = cand[first[better]]
            choice[d[first[better]]] = lo + first[better]
        assert np.isfinite(best[self.ends]).all()
        counts = np.zeros(vocab_size, dtype=np.float64)
        ntok = np.zeros(len(self.words), dtype=np.int64)
        cur = self.ends.copy()
        active = np.arange(len(self.words))
        while active.size:
            e = choice[cur[active]]
            np.add.at(counts, self.tok[e], self.freq[active])
            ntok[active] += 1
            cur[active] = self.src[e]
            active = active[cur[active] != self.starts[active]]
        return counts, ntok


def stats(counts, nbytes):
    c = counts[SPECIALS:]
    n = c.sum()
    p = c[c > 0] / n
    ranked = np.sort(c)[::-1].cumsum() / n
    used = np.sort(c[c > 0])
    return dict(tokens=float(n), bytes_per_token=nbytes / n, entropy=float(-(p * np.log2(p)).sum()),
                renyi=float(np.log2((p ** ALPHA).sum()) / (1 - ALPHA)), types_used=int((c > 0).sum()),
                types_90=int(np.searchsorted(ranked, 0.9) + 1), types_99=int(np.searchsorted(ranked, 0.99) + 1),
                median_type_count=float(np.median(c)), p10_type_count=float(np.percentile(c, 10)),
                rarest_used_count=float(used[0]))


def default_counts(n_rows, vocab_size):
    rows, _, _ = source_rows("train", n_rows)
    return np.bincount(np.concatenate(rows), minlength=vocab_size)[:vocab_size].astype(np.float64)


def surprisal(counts):
    p = (counts + 1) / (counts + 1).sum()
    ell = -np.log2(p)
    c = counts[SPECIALS:]
    return ell / float((c * ell[SPECIALS:]).sum() / c.sum())


def run_map(out_dir: str, rows: int = 30_000, run_id: str = "") -> None:
    t0 = time.time()
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    print(dict(run_id=run_id, node=os.uname().nodename, rows=rows), flush=True)
    sp, pieces, byte_id = vocab()
    table = piece_bytes(sp)
    V = sp.get_piece_size()
    singles = {c for c in pieces if len(c) == 1}
    inside = {ch for p in pieces for ch in p}
    print(dict(single_char_pieces=len(singles), chars_in_pieces=len(inside), missing=sorted(inside - singles)),
          flush=True)
    src_rows, _, _ = source_rows("train", rows)
    words, forced, nbytes = word_counts(src_rows, table, pieces, byte_id)
    print(dict(word_types=len(words), word_tokens=int(sum(words.values())), bytes=nbytes,
               forced_byte_tokens=int(forced.sum()), elapsed=round(time.time() - t0, 1)), flush=True)
    lat = Lattice(words, pieces)
    print(dict(nodes=lat.n_nodes, edges=len(lat.tok), levels=len(lat.levels), elapsed=round(time.time() - t0, 1)),
          flush=True)
    base = default_counts(rows, V)
    points = [dict(family="default BPE", mu=None, sign=0, iter=0, counts=base, **stats(base, nbytes))]
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in points[0].items() if k != "counts"}, flush=True)
    specs = [("min tokens", 1.0, 0, 1), ("max tokens", -1.0, 0, 1)]
    specs += [("prefer frequent", mu, 1, ITERS) for mu in LOW_MUS] + [("prefer rare", mu, -1, ITERS) for mu in HIGH_MUS]
    for family, mu, sign, iters in specs:
        ell = surprisal(base)
        for k in range(iters):
            counts, _ = lat.solve(mu + sign * ell, V)
            counts = counts + forced
            pt = dict(family=family, mu=mu, sign=sign, iter=k, counts=counts, **stats(counts, nbytes))
            points.append(pt)
            ell = DAMP * ell + (1 - DAMP) * surprisal(counts)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in pt.items() if k != "counts"}
              | dict(elapsed=round(time.time() - t0, 1)), flush=True)
    meta = dict(rows=rows, bytes=nbytes, word_types=len(words), edges=len(lat.tok), vocab_size=V, run_id=run_id,
                node=os.uname().nodename, iters=ITERS, damp=DAMP)
    tmp = out / "map.pkl.tmp"
    tmp.write_bytes(pickle.dumps(dict(meta=meta, points=points)))
    os.replace(tmp, out / "map.pkl")
    print(dict(done=str(out / "map.pkl"), points=len(points), elapsed=round(time.time() - t0, 1)), flush=True)


def submit_map(dry_run=True, rows=30_000):
    import dataclasses
    from ilc.submit import CPU_RAMBO, ROOT, submit_target
    cpu = dataclasses.replace(CPU_RAMBO, nodelist=None, time="06:00:00", mem="96G", cpus_per_task=4)
    return submit_target("segmap", f"map-{rows}", "ilc.segment:run_map", dict(out_dir=f"{ROOT}/segmap", rows=rows),
                         cpu, dry_run=dry_run)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] in (["submit"], ["submit-dry"]):
        job = submit_map(dry_run=sys.argv[1] == "submit-dry")
        if job is not None:
            print("segmap", job.id, job.run_id, job.log, flush=True)
    else:
        run_map(sys.argv[1], int(sys.argv[2]))
