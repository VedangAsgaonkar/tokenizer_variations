import hashlib
import json
import os
import pickle
import re
import time
from array import array
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ilc.retokenize import (BOS, EOS, PAD, exact_processor, git_commit, piece_bytes, row_segments, sha256, split_valid,
                            write_split)
from ilc.tok4096 import SP4096_MODEL, source_rows

SPECIALS = 4
TARGETS = (("seg-c10-lo", 0.10, 9.15), ("seg-c10-hi", 0.10, 9.50), ("seg-c20-lo", 0.20, 9.15),
           ("seg-c20-hi", 0.20, 9.50))
TOL_TOKENS = 5e-4
TOL_H = 0.005
QBINS = 2000
MAX_CANDS = 150
SHIFTS = (0.0, -0.005, 0.005, -0.01, 0.01, -0.015, 0.015, -0.02, 0.02)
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

    def dp(self, token_cost):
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
        return choice

    def paths(self, token_cost):
        choice = self.dp(token_cost)
        words, toks, steps = [], [], []
        ntok = np.zeros(len(self.words), dtype=np.int64)
        cur = self.ends.copy()
        active = np.arange(len(self.words))
        k = 0
        while active.size:
            e = choice[cur[active]]
            words.append(active)
            toks.append(self.tok[e])
            steps.append(np.full(active.size, k))
            ntok[active] += 1
            cur[active] = self.src[e]
            active = active[cur[active] != self.starts[active]]
            k += 1
        words, toks, steps = np.concatenate(words), np.concatenate(toks), np.concatenate(steps)
        order = np.lexsort((-steps, words))
        return words[order], toks[order], ntok

    def solve(self, token_cost, vocab_size):
        words, toks, ntok = self.paths(token_cost)
        return np.bincount(toks, weights=self.freq[words], minlength=vocab_size).astype(np.float64), ntok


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


def word_hash(words):
    return np.array([int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest(), "little") / 2.0 ** 64
                     for w in words])


def illinois(f, lo, hi, tol, maxit=60):
    flo, fhi = f(lo), f(hi)
    assert flo >= 0 >= fhi, (lo, hi, flo, fhi)
    x, fx = (lo, flo) if abs(flo) < abs(fhi) else (hi, fhi)
    side = 0
    for _ in range(maxit):
        if abs(fx) <= tol or hi - lo < 1e-9:
            break
        x = (lo * fhi - hi * flo) / (fhi - flo)
        fx = f(x)
        if fx >= 0:
            lo, flo = x, fx
            if side == 1:
                fhi /= 2
            side = 1
        else:
            hi, fhi = x, fx
            if side == -1:
                flo /= 2
            side = -1
    return x, fx


class Fitter:
    def __init__(self, lat, forced, nbytes, ell, vocab_size):
        self.lat, self.forced, self.nbytes, self.ell, self.V = lat, forced, nbytes, ell, vocab_size
        self.forced_total = float(forced.sum())
        self.u = word_hash(lat.words)
        self.edges = {}

    def run(self, cost):
        words, toks, ntok = self.lat.paths(cost)
        return dict(words=words, toks=toks, tokens=float((self.lat.freq * ntok).sum()) + self.forced_total)

    def edge(self, sign, budget):
        key = (sign, round(budget))
        if key not in self.edges:
            sols = {}

            def f(a):
                sols[a] = self.run(a + sign * self.ell)
                return sols[a]["tokens"] - budget
            lo = 0.0 if sign > 0 else 1.0
            while f(lo) < 0:
                lo -= 0.1
            a, _ = illinois(f, lo, 50.0, TOL_TOKENS * budget / 4)
            self.edges[key] = dict(a=a, **sols[a])
        return self.edges[key]

    def same_count(self, lo, hi):
        n = len(self.lat.words)
        return np.bincount(lo["words"], minlength=n) == np.bincount(hi["words"], minlength=n)

    def mix(self, lo, hi, q_d, q_e):
        z = np.where(self.same_count(lo, hi), self.u < q_e, self.u < q_d)
        f = self.lat.freq
        mlo, mhi = ~z[lo["words"]], z[hi["words"]]
        return (np.bincount(lo["toks"][mlo], weights=f[lo["words"][mlo]], minlength=self.V)
                + np.bincount(hi["toks"][mhi], weights=f[hi["words"][mhi]], minlength=self.V) + self.forced)

    def cumulative(self, lo, hi, mask):
        b = np.minimum((self.u * QBINS).astype(np.int64), QBINS - 1)
        f, V = self.lat.freq, self.V

        def binned(sol):
            keep = mask[sol["words"]]
            w = sol["words"][keep]
            return np.bincount(b[w] * V + sol["toks"][keep], weights=f[w], minlength=QBINS * V).reshape(QBINS, V)
        return np.vstack([np.zeros(V), np.cumsum(binned(hi) - binned(lo), axis=0)])[:, SPECIALS:]

    def level(self, n0, r, targets):
        want = n0 * (1 + r)
        qs = np.arange(QBINS + 1) / QBINS
        best = {h: None for h in targets}
        for shift in SHIFTS:
            lo, hi = self.edge(1, want * (1 + shift)), self.edge(-1, want * (1 + shift))
            same = self.same_count(lo, hi)
            base = self.mix(lo, hi, 0.0, 0.0)[SPECIALS:]
            cd, ce = self.cumulative(lo, hi, ~same), self.cumulative(lo, hi, same)
            err = (base.sum() + cd.sum(1)) / want - 1
            cands = np.flatnonzero(np.abs(err) <= TOL_TOKENS)
            cands = cands[np.linspace(0, len(cands) - 1, min(len(cands), MAX_CANDS)).astype(int)] if len(cands) else cands
            for kd in cands:
                m = base + cd[kd] + ce
                p = m / m.sum(1, keepdims=True)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ent = -np.where(p > 0, p * np.log2(p), 0.0).sum(1)
                for h in targets:
                    ke = int(np.argmin(np.abs(ent - h)))
                    cand = (abs(float(ent[ke]) - h), shift, float(qs[kd]), float(qs[ke]), lo, hi)
                    if best[h] is None or cand[0] < best[h][0]:
                        best[h] = cand
            print(dict(r=r, shift=shift, same_count_share=round(float((self.lat.freq * same).sum() / self.lat.freq.sum()), 3),
                       token_ok=len(cands), best={h: None if best[h] is None else round(best[h][0], 4) for h in targets}),
                  flush=True)
            if all(best[h] is not None and best[h][0] <= TOL_H / 5 for h in targets):
                break
        out = {}
        for h, cand in best.items():
            if cand is None:
                raise ValueError(f"no setting within {TOL_TOKENS:.2%} tokens for H {h} at +{r:.0%}")
            _, shift, q_d, q_e, lo, hi = cand
            counts = self.mix(lo, hi, q_d, q_e)
            out[h] = dict(q_d=q_d, q_e=q_e, budget_shift=shift, want=float(want), a_lo=float(lo["a"]),
                          a_hi=float(hi["a"]), counts=counts, **stats(counts, self.nbytes))
        return out


def setup(rows):
    sp, pieces, byte_id = vocab()
    table = piece_bytes(sp)
    src_rows, _, _ = source_rows("train", rows)
    words, forced, nbytes = word_counts(src_rows, table, pieces, byte_id)
    return sp, pieces, byte_id, table, words, forced, nbytes


def fit_encoders(out_dir: str, rows: int = 30_000, targets: list = (), run_id: str = "") -> None:
    t0 = time.time()
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    targets = [tuple(t) for t in targets] or list(TARGETS)
    print(dict(run_id=run_id, node=os.uname().nodename, rows=rows, targets=targets), flush=True)
    sp, pieces, byte_id, table, words, forced, nbytes = setup(rows)
    V = sp.get_piece_size()
    lat = Lattice(words, pieces)
    base = default_counts(rows, V)
    ell = surprisal(base)
    fit = Fitter(lat, forced, nbytes, ell, V)
    shortest = fit.run(np.ones(V))
    n0 = shortest["tokens"]
    print(dict(word_types=len(words), shortest_tokens=n0, default_tokens=float(base[SPECIALS:].sum()),
               elapsed=round(time.time() - t0, 1)), flush=True)
    encs, counts = {}, {"default BPE": base}
    for r in sorted({t[1] for t in targets}):
        level = fit.level(n0, r, [h for _, rr, h in targets if rr == r])
        for name, rr, h in targets:
            if rr != r:
                continue
            res = level[h]
            counts[name] = res.pop("counts")
            encs[name] = dict(name=name, r=r, h_target=h, **res)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in encs[name].items()}
                  | dict(elapsed=round(time.time() - t0, 1)), flush=True)
    np.save(out / "ell.npy", ell)
    (out / "encoders.json").write_text(json.dumps(dict(
        rows=rows, bytes=nbytes, shortest_tokens=n0, ell="ell.npy", hash="blake2b-64 of the UTF-8 word / 2^64",
        rule="word uses the rare-preferring cut (cost a_hi - ell) if hash < q_e when both cuts have the same token count, "
             "or if hash < q_d when they differ; otherwise the frequent-preferring cut "
             "(cost a_lo + ell); ell = surprisal of sp4096 default-BPE counts on the fit rows, normalized to mean 1",
        encoders=encs, run_id=run_id, node=os.uname().nodename), indent=1) + "\n")
    (out / "fit_counts.pkl").write_bytes(pickle.dumps(counts))
    print(dict(done=str(out), elapsed=round(time.time() - t0, 1)), flush=True)


SEG = {}


def build_shard(span):
    start, stop = span
    table, pat, byte_id, pieces, encs, ell = (SEG[k] for k in ("table", "pat", "byte_id", "pieces", "encs", "ell"))
    rows = SEG["rows"][start:stop]
    words, parsed = Counter(), []
    for row in rows:
        segs = row_segments(row.tolist(), table)
        parts = []
        for seg in segs:
            head, mid, tail = split_valid(seg)
            ws = pat.findall(mid.decode("utf-8"))
            words.update(ws)
            parts.append(([byte_id[b] for b in head], ws, [byte_id[b] for b in tail]))
        parsed.append((segs, parts))
    inside = {w: c for w, c in words.items() if w in pieces or len(w) > 1}
    lat = Lattice(inside, pieces)
    u = word_hash(lat.words)
    maps = []
    for enc in encs:
        wl, tl, nl = lat.paths(enc["a_lo"] + ell)
        wh, th, nh = lat.paths(enc["a_hi"] - ell)
        ol, oh = np.concatenate([[0], np.cumsum(nl)]).tolist(), np.concatenate([[0], np.cumsum(nh)]).tolist()
        tl, th = tl.tolist(), th.tolist()
        use_hi = np.where(nl == nh, u < enc["q_e"], u < enc["q_d"]).tolist()
        m = {w: (th[oh[i]:oh[i + 1]] if use_hi[i] else tl[ol[i]:ol[i + 1]]) for i, w in enumerate(lat.words)}
        for w in words:
            if w not in m:
                m[w] = [byte_id[b] for b in w.encode("utf-8")]
        maps.append(m)
    out = []
    for m in maps:
        toks, lens = [], []
        for segs, parts in parsed:
            ids = [BOS]
            for k, (head, ws, tail) in enumerate(parts):
                if k:
                    ids.append(EOS)
                ids += head
                for w in ws:
                    ids += m[w]
                ids += tail
            if row_segments(ids, table) != segs:
                raise RuntimeError(f"row {start + len(lens)} does not round-trip")
            toks.append(np.asarray(ids, dtype=np.uint16))
            lens.append(len(ids))
        out.append((np.concatenate(toks), np.asarray(lens, dtype=np.int64)))
    return start, out


def build_split(split, n, encs, ell, out_root, workers, chunk, extra):
    sp, pieces, byte_id = vocab()
    table = piece_bytes(sp)
    rows, row_bytes, src = source_rows(split, n)
    SEG.update(rows=rows, table=table, pat=chunker(pieces), byte_id=byte_id, pieces=pieces, encs=encs, ell=ell)
    spans = [(s, min(s + chunk, len(rows))) for s in range(0, len(rows), chunk)]
    parts = [[] for _ in encs]
    lens = [[] for _ in encs]
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        for k, (start, out) in enumerate(pool.imap(build_shard, spans)):
            for e, (toks, ln) in enumerate(out):
                parts[e].append(toks)
                lens[e].append(ln)
            if k % 8 == 0 or k == len(spans) - 1:
                print(dict(split=split, chunk=k + 1, of=len(spans), elapsed=round(time.time() - t0, 1)), flush=True)
    common = dict(pad_multiple=128, pad_id=PAD, bos_id=BOS, eos_id=EOS, git_commit=git_commit(),
                  created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), roundtrip_mismatches=0, retokenized=True,
                  source_dataset=str(src), source_tokenizer=SP4096_MODEL.name,
                  source_tokenizer_sha256=sha256(SP4096_MODEL), vocab_size=sp.get_piece_size(),
                  tokenizer=SP4096_MODEL.name, tokenizer_sha256=sha256(SP4096_MODEL), **extra)
    summary = {}
    for e, enc in enumerate(encs):
        ln = np.concatenate(lens[e])
        toks = np.concatenate(parts[e])
        meta = dict(common, tag=enc["name"], segmentation={k: enc[k] for k in ("r", "h_target", "q_d", "q_e", "a_lo", "a_hi")})
        meta = write_split(Path(out_root).expanduser() / enc["name"] / split, parts[e], ln, row_bytes, meta)
        ends = np.cumsum(ln)
        summary[enc["name"]] = {}
        for label, m in (("all", len(ln)), ("first_30000", min(30_000, len(ln)))):
            c = np.bincount(toks[:ends[m - 1]], minlength=sp.get_piece_size()).astype(np.float64)
            summary[enc["name"]][label] = stats(c, int(row_bytes[:m].sum()))
        print(dict(split=split, encoder=enc["name"], num_tokens=meta["num_tokens"], seq_len=meta["seq_len"],
                   **{k: round(v, 4) for k, v in summary[enc["name"]]["all"].items() if k in ("bytes_per_token", "entropy")}),
              flush=True)
    return summary


def prepare_seg(fit_dir: str, out_root: str, train_rows: int = 600_000, fit_rows: int = 30_000, workers: int = 32,
                run_id: str = "") -> None:
    t0 = time.time()
    fit = Path(fit_dir).expanduser()
    print(dict(run_id=run_id, node=os.uname().nodename, cpus=os.cpu_count(), train_rows=train_rows), flush=True)
    if not (fit / "encoders.json").exists():
        fit_encoders(fit_dir, fit_rows, run_id=run_id)
    spec = json.loads((fit / "encoders.json").read_text())
    ell = np.load(fit / spec["ell"])
    encs = list(spec["encoders"].values())
    summary = dict(val=build_split("val", None, encs, ell, out_root, workers, 50, dict(data_seed=None, source_rows="all")),
                   train=build_split("train", train_rows, encs, ell, out_root, workers, 2000,
                                     dict(data_seed=42, source_rows=f"first {train_rows} rows of sp4096/train "
                                                                    "(= global_shuffle_prefix seed=42)")))
    (fit / "built_stats.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(dict(done=str(out_root), elapsed=round(time.time() - t0, 1)), flush=True)


def submit_prepare(dry_run=True):
    import dataclasses
    from ilc.submit import CPU_RAMBO, DATA, ROOT, submit_target
    cpu = dataclasses.replace(CPU_RAMBO, nodelist=None, time="08:00:00", mem="192G", cpus_per_task=32)
    return submit_target("seg2x2", "prepare", "ilc.segment:prepare_seg",
                         dict(fit_dir=f"{ROOT}/seg2x2/encoders", out_root=DATA), cpu, dry_run=dry_run)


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
    elif sys.argv[1:2] in (["submit-prepare"], ["submit-prepare-dry"]):
        job = submit_prepare(dry_run=sys.argv[1] == "submit-prepare-dry")
        if job is not None:
            print("prepare", job.id, job.run_id, job.log, flush=True)
    else:
        run_map(sys.argv[1], int(sys.argv[2]))
