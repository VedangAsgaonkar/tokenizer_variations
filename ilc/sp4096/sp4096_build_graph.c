#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define SPECIALS 4
#define MAX_CHUNK_LEN 256
#define CLS_SPACE 0
#define CLS_ALPHA 1
#define CLS_DIGIT 2
#define CLS_PUNCT 3
#define CLS_NOMERGE 4

typedef struct {
    uint64_t hash;
    uint64_t sym_off;
    uint64_t cnt;
    uint16_t len;
    uint16_t _pad;
    int32_t dense_id;
} ChunkSlot;

typedef struct {
    ChunkSlot *slots;
    uint64_t cap;
    uint64_t mask;
    uint64_t used;
    uint16_t *arena;
    uint64_t arena_used;
    uint64_t arena_cap;
} ChunkHT;

typedef struct __attribute__((packed)) {
    uint64_t key;
    uint32_t cnt;
} EdgeSlot;

typedef struct {
    EdgeSlot *slots;
    uint64_t cap;
    uint64_t mask;
    uint64_t used;
} EdgeHT;

static inline uint64_t hash_syms(const uint16_t *s, uint16_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (uint16_t i = 0; i < n; i++) {
        h ^= (uint64_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static void cht_init(ChunkHT *ht, uint64_t cap) {
    ht->cap = cap;
    ht->mask = cap - 1ULL;
    ht->used = 0;
    ht->slots = (ChunkSlot *)calloc(cap, sizeof(ChunkSlot));
    ht->arena_cap = 1ULL << 27;
    ht->arena = (uint16_t *)malloc(ht->arena_cap * sizeof(uint16_t));
    ht->arena_used = 0;
    if (!ht->slots || !ht->arena) { fprintf(stderr, "OOM cht_init\n"); exit(1); }
}

static void cht_rehash(ChunkHT *ht) {
    uint64_t ncap = ht->cap << 1;
    ChunkSlot *ns = (ChunkSlot *)calloc(ncap, sizeof(ChunkSlot));
    if (!ns) { fprintf(stderr, "OOM cht_rehash\n"); exit(1); }
    uint64_t nmask = ncap - 1ULL;
    for (uint64_t i = 0; i < ht->cap; i++) {
        if (ht->slots[i].hash != 0) {
            uint64_t h = ht->slots[i].hash & nmask;
            while (ns[h].hash != 0) h = (h + 1ULL) & nmask;
            ns[h] = ht->slots[i];
        }
    }
    free(ht->slots);
    ht->slots = ns;
    ht->cap = ncap;
    ht->mask = nmask;
}

static void cht_add(ChunkHT *ht, const uint16_t *s, uint16_t len) {
    if ((ht->used + 1ULL) * 10ULL >= ht->cap * 6ULL) cht_rehash(ht);
    uint64_t hv = hash_syms(s, len);
    uint64_t h = hv & ht->mask;
    while (ht->slots[h].hash != 0) {
        if (ht->slots[h].hash == hv && ht->slots[h].len == len &&
            memcmp(ht->arena + ht->slots[h].sym_off, s, (size_t)len * sizeof(uint16_t)) == 0) {
            ht->slots[h].cnt++;
            return;
        }
        h = (h + 1ULL) & ht->mask;
    }
    if (ht->arena_used + len > ht->arena_cap) {
        ht->arena_cap <<= 1;
        ht->arena = (uint16_t *)realloc(ht->arena, ht->arena_cap * sizeof(uint16_t));
        if (!ht->arena) { fprintf(stderr, "OOM cht arena\n"); exit(1); }
    }
    memcpy(ht->arena + ht->arena_used, s, (size_t)len * sizeof(uint16_t));
    ht->slots[h].hash = hv;
    ht->slots[h].sym_off = ht->arena_used;
    ht->slots[h].cnt = 1;
    ht->slots[h].len = len;
    ht->slots[h].dense_id = -1;
    ht->arena_used += len;
    ht->used++;
}

static inline int32_t cht_lookup(const ChunkHT *ht, const uint16_t *s, uint16_t len) {
    uint64_t hv = hash_syms(s, len);
    uint64_t h = hv & ht->mask;
    while (ht->slots[h].hash != 0) {
        if (ht->slots[h].hash == hv && ht->slots[h].len == len &&
            memcmp(ht->arena + ht->slots[h].sym_off, s, (size_t)len * sizeof(uint16_t)) == 0) {
            return ht->slots[h].dense_id;
        }
        h = (h + 1ULL) & ht->mask;
    }
    return -1;
}

static void eht_init(EdgeHT *ht, uint64_t cap) {
    ht->cap = cap;
    ht->mask = cap - 1ULL;
    ht->used = 0;
    ht->slots = (EdgeSlot *)calloc(cap, sizeof(EdgeSlot));
    if (!ht->slots) { fprintf(stderr, "OOM eht_init\n"); exit(1); }
}

static void eht_rehash(EdgeHT *ht) {
    uint64_t ncap = ht->cap << 1;
    fprintf(stderr, "Rehashing EdgeHT to %llu slots (%.2f GB)...\n",
            (unsigned long long)ncap, (double)(ncap * sizeof(EdgeSlot)) / 1e9);
    EdgeSlot *ns = (EdgeSlot *)calloc(ncap, sizeof(EdgeSlot));
    if (!ns) { fprintf(stderr, "OOM eht_rehash\n"); exit(1); }
    uint64_t nmask = ncap - 1ULL;
    for (uint64_t i = 0; i < ht->cap; i++) {
        if (ht->slots[i].cnt != 0) {
            uint64_t h = hash_u64(ht->slots[i].key) & nmask;
            while (ns[h].cnt != 0) h = (h + 1ULL) & nmask;
            ns[h] = ht->slots[i];
        }
    }
    free(ht->slots);
    ht->slots = ns;
    ht->cap = ncap;
    ht->mask = nmask;
}

static inline void eht_add(EdgeHT *ht, uint32_t u, uint32_t v) {
    if ((ht->used + 1ULL) * 10ULL >= ht->cap * 6ULL) eht_rehash(ht);
    uint64_t key = ((uint64_t)u << 32) | (uint64_t)v;
    uint64_t h = hash_u64(key) & ht->mask;
    while (ht->slots[h].cnt != 0) {
        if (ht->slots[h].key == key) {
            if (ht->slots[h].cnt < UINT32_MAX) ht->slots[h].cnt++;
            return;
        }
        h = (h + 1ULL) & ht->mask;
    }
    ht->slots[h].key = key;
    ht->slots[h].cnt = 1;
    ht->used++;
}

static uint16_t CP_MAP[65536];
static uint8_t BASE_CLS[512];
static uint8_t BASE_LEAD[512];

static inline int can_merge_base(uint16_t a, uint16_t b) {
    uint8_t ca = BASE_CLS[a], cb = BASE_CLS[b];
    if (ca == CLS_NOMERGE || cb == CLS_NOMERGE) return 0;
    if (ca == CLS_DIGIT || cb == CLS_DIGIT) return 0;
    if (cb == CLS_SPACE || BASE_LEAD[b]) return 0;
    if (ca == CLS_SPACE) return (cb == CLS_ALPHA || cb == CLS_PUNCT);
    return (ca == cb);
}

static void load_base_spec(const char *path, int *out_n_base) {
    memset(CP_MAP, 0, sizeof(CP_MAP));
    memset(BASE_CLS, CLS_NOMERGE, sizeof(BASE_CLS));
    memset(BASE_LEAD, 0, sizeof(BASE_LEAD));
    FILE *f = fopen(path, "r");
    if (!f) { perror("open base_spec"); exit(1); }
    int id, cp, cls, lead;
    int max_id = SPECIALS + 255;
    while (fscanf(f, "%d %d %d %d", &id, &cp, &cls, &lead) == 4) {
        if (cp >= 0 && cp < 65536) CP_MAP[cp] = (uint16_t)id;
        BASE_CLS[id] = (uint8_t)cls;
        BASE_LEAD[id] = (uint8_t)lead;
        if (id > max_id) max_id = id;
    }
    fclose(f);
    *out_n_base = max_id + 1;
}

static int decode_utf8(const uint8_t *buf, size_t n, size_t i, uint32_t *cp) {
    uint8_t b0 = buf[i];
    if (b0 < 0x80) { *cp = b0; return 1; }
    if ((b0 & 0xE0) == 0xC0 && i + 1 < n && (buf[i + 1] & 0xC0) == 0x80) {
        uint32_t v = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(buf[i + 1] & 0x3F);
        if (v >= 0x80) { *cp = v; return 2; }
    } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n && (buf[i + 1] & 0xC0) == 0x80 && (buf[i + 2] & 0xC0) == 0x80) {
        uint32_t v = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(buf[i + 1] & 0x3F) << 6) | (uint32_t)(buf[i + 2] & 0x3F);
        if (v >= 0x800 && !(v >= 0xD800 && v <= 0xDFFF)) { *cp = v; return 3; }
    } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n && (buf[i + 1] & 0xC0) == 0x80 &&
               (buf[i + 2] & 0xC0) == 0x80 && (buf[i + 3] & 0xC0) == 0x80) {
        uint32_t v = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(buf[i + 1] & 0x3F) << 12) |
                     ((uint32_t)(buf[i + 2] & 0x3F) << 6) | (uint32_t)(buf[i + 3] & 0x3F);
        if (v >= 0x10000 && v <= 0x10FFFF) { *cp = v; return 4; }
    }
    return 0;
}

static void process_doc_pass1(const uint8_t *doc, size_t n, ChunkHT *cht) {
    uint16_t chunk[MAX_CHUNK_LEN];
    uint16_t clen = 0;
    size_t i = 0;
    while (i < n) {
        uint32_t cp = 0;
        int adv = decode_utf8(doc, n, i, &cp);
        if (adv == 0) {
            uint16_t sym = (uint16_t)(SPECIALS + doc[i]);
            if (clen > 0) { cht_add(cht, chunk, clen); clen = 0; }
            chunk[0] = sym;
            cht_add(cht, chunk, 1);
            i += 1;
            continue;
        }
        uint16_t mapped = 0;
        if (cp == ' ') mapped = CP_MAP[0x2581];
        else if (cp < 65536) mapped = CP_MAP[cp];
        if (mapped != 0) {
            if (clen == 0) {
                chunk[clen++] = mapped;
            } else if (clen < MAX_CHUNK_LEN && can_merge_base(chunk[clen - 1], mapped)) {
                chunk[clen++] = mapped;
            } else {
                cht_add(cht, chunk, clen);
                chunk[0] = mapped;
                clen = 1;
            }
        } else {
            if (clen > 0) { cht_add(cht, chunk, clen); clen = 0; }
            for (int k = 0; k < adv; k++) {
                uint16_t sym = (uint16_t)(SPECIALS + doc[i + (size_t)k]);
                chunk[0] = sym;
                cht_add(cht, chunk, 1);
            }
        }
        i += (size_t)adv;
    }
    if (clen > 0) cht_add(cht, chunk, clen);
}

static void process_doc_pass2(const uint8_t *doc, size_t n, const ChunkHT *cht, EdgeHT *eht) {
    uint16_t chunk[MAX_CHUNK_LEN];
    uint16_t clen = 0;
    int32_t prev_id = -1;
    size_t i = 0;
    while (i < n) {
        uint32_t cp = 0;
        int adv = decode_utf8(doc, n, i, &cp);
        if (adv == 0) {
            if (clen > 0) {
                int32_t cid = cht_lookup(cht, chunk, clen);
                if (prev_id >= 0 && cid >= 0) eht_add(eht, (uint32_t)prev_id, (uint32_t)cid);
                prev_id = cid;
                clen = 0;
            }
            uint16_t sym = (uint16_t)(SPECIALS + doc[i]);
            int32_t cid = cht_lookup(cht, &sym, 1);
            if (prev_id >= 0 && cid >= 0) eht_add(eht, (uint32_t)prev_id, (uint32_t)cid);
            prev_id = cid;
            i += 1;
            continue;
        }
        uint16_t mapped = 0;
        if (cp == ' ') mapped = CP_MAP[0x2581];
        else if (cp < 65536) mapped = CP_MAP[cp];
        if (mapped != 0) {
            if (clen == 0) {
                chunk[clen++] = mapped;
            } else if (clen < MAX_CHUNK_LEN && can_merge_base(chunk[clen - 1], mapped)) {
                chunk[clen++] = mapped;
            } else {
                int32_t cid = cht_lookup(cht, chunk, clen);
                if (prev_id >= 0 && cid >= 0) eht_add(eht, (uint32_t)prev_id, (uint32_t)cid);
                prev_id = cid;
                chunk[0] = mapped;
                clen = 1;
            }
        } else {
            if (clen > 0) {
                int32_t cid = cht_lookup(cht, chunk, clen);
                if (prev_id >= 0 && cid >= 0) eht_add(eht, (uint32_t)prev_id, (uint32_t)cid);
                prev_id = cid;
                clen = 0;
            }
            for (int k = 0; k < adv; k++) {
                uint16_t sym = (uint16_t)(SPECIALS + doc[i + (size_t)k]);
                int32_t cid = cht_lookup(cht, &sym, 1);
                if (prev_id >= 0 && cid >= 0) eht_add(eht, (uint32_t)prev_id, (uint32_t)cid);
                prev_id = cid;
            }
        }
        i += (size_t)adv;
    }
    if (clen > 0) {
        int32_t cid = cht_lookup(cht, chunk, clen);
        if (prev_id >= 0 && cid >= 0) eht_add(eht, (uint32_t)prev_id, (uint32_t)cid);
    }
}

static FILE *open_gz_stream(const char *path) {
    char cmd[2048];
    snprintf(cmd, sizeof(cmd), "gzip -dc '%s'", path);
    FILE *p = popen(cmd, "r");
    if (!p) { perror("popen gzip"); exit(1); }
    return p;
}

static void stream_docs(
    const char *gz_path, int64_t max_docs, int pass,
    ChunkHT *cht, EdgeHT *eht, uint64_t *out_docs, uint64_t *out_bytes
) {
    FILE *p = open_gz_stream(gz_path);
    size_t rbuf_sz = 16u << 20;
    uint8_t *rbuf = (uint8_t *)malloc(rbuf_sz);
    size_t dbuf_cap = 1u << 20;
    uint8_t *dbuf = (uint8_t *)malloc(dbuf_cap);
    size_t dlen = 0;
    uint64_t docs = 0, bytes = 0;
    int done = 0;

    while (!done) {
        size_t nr = fread(rbuf, 1, rbuf_sz, p);
        if (nr == 0) break;
        size_t s = 0;
        while (s < nr) {
            uint8_t *nul = (uint8_t *)memchr(rbuf + s, 0, nr - s);
            size_t seg = nul ? (size_t)(nul - (rbuf + s)) : (nr - s);
            if (dlen + seg > dbuf_cap) {
                while (dlen + seg > dbuf_cap) dbuf_cap <<= 1;
                dbuf = (uint8_t *)realloc(dbuf, dbuf_cap);
            }
            memcpy(dbuf + dlen, rbuf + s, seg);
            dlen += seg;
            if (nul) {
                if (dlen > 0) {
                    bytes += dlen;
                    docs++;
                    if (pass == 1) process_doc_pass1(dbuf, dlen, cht);
                    else process_doc_pass2(dbuf, dlen, cht, eht);
                    if ((docs % 500000ULL) == 0) {
                        fprintf(stderr, "[pass %d] docs=%llu bytes=%.2fGB chunks=%llu edges=%llu\n",
                                pass, (unsigned long long)docs, (double)bytes / 1e9,
                                (unsigned long long)cht->used, eht ? (unsigned long long)eht->used : 0ULL);
                    }
                    if (max_docs > 0 && (int64_t)docs >= max_docs) { done = 1; break; }
                }
                dlen = 0;
                s = (size_t)(nul - rbuf) + 1;
            } else {
                s = nr;
            }
        }
    }
    if (!done && dlen > 0) {
        bytes += dlen;
        docs++;
        if (pass == 1) process_doc_pass1(dbuf, dlen, cht);
        else process_doc_pass2(dbuf, dlen, cht, eht);
    }
    free(rbuf);
    free(dbuf);
    pclose(p);
    *out_docs = docs;
    *out_bytes = bytes;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <fineweb.txt.gz> <base_spec.txt> <out_graph.bin> <max_docs> <min_chunk_cnt>\n", argv[0]);
        return 1;
    }
    const char *gz_path = argv[1];
    const char *base_path = argv[2];
    const char *out_path = argv[3];
    int64_t max_docs = atoll(argv[4]);
    uint32_t min_chunk_cnt = (uint32_t)atoi(argv[5]);

    int n_base = 0;
    load_base_spec(base_path, &n_base);

    ChunkHT cht;
    cht_init(&cht, 1ULL << 24);
    uint64_t docs = 0, bytes = 0;
    stream_docs(gz_path, max_docs, 1, &cht, NULL, &docs, &bytes);

    uint32_t W = 0;
    uint64_t total_sym = 0;
    uint64_t kept_occ = 0, tot_occ = 0;
    for (uint64_t i = 0; i < cht.cap; i++) {
        if (cht.slots[i].hash == 0) continue;
        tot_occ += cht.slots[i].cnt;
        if (cht.slots[i].cnt >= min_chunk_cnt || cht.slots[i].len == 1) {
            cht.slots[i].dense_id = (int32_t)W++;
            total_sym += cht.slots[i].len;
            kept_occ += cht.slots[i].cnt;
        }
    }
    fprintf(stderr, "Pass 1 done: docs=%llu bytes=%llu raw_chunks=%llu kept_W=%u (%.3f%% occ) total_sym=%llu\n",
            (unsigned long long)docs, (unsigned long long)bytes, (unsigned long long)cht.used,
            W, 100.0 * (double)kept_occ / (double)(tot_occ ? tot_occ : 1), (unsigned long long)total_sym);

    EdgeHT eht;
    uint64_t init_e = (max_docs > 0 && max_docs <= 100000) ? (1ULL << 24) : (1ULL << 28);
    eht_init(&eht, init_e);
    uint64_t docs2 = 0, bytes2 = 0;
    stream_docs(gz_path, max_docs, 2, &cht, &eht, &docs2, &bytes2);
    fprintf(stderr, "Pass 2 done: docs=%llu unique_edges=%llu\n",
            (unsigned long long)docs2, (unsigned long long)eht.used);

    uint64_t *w_cnt = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    uint16_t *w_len = (uint16_t *)malloc((size_t)W * sizeof(uint16_t));
    uint16_t *w_sym = (uint16_t *)malloc((size_t)total_sym * sizeof(uint16_t));
    uint64_t pos = 0;
    uint64_t *slot_by_id = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    for (uint64_t i = 0; i < cht.cap; i++) {
        if (cht.slots[i].hash != 0 && cht.slots[i].dense_id >= 0) {
            slot_by_id[cht.slots[i].dense_id] = i;
        }
    }
    for (uint32_t id = 0; id < W; id++) {
        ChunkSlot *sl = &cht.slots[slot_by_id[id]];
        w_cnt[id] = sl->cnt;
        w_len[id] = sl->len;
        memcpy(w_sym + pos, cht.arena + sl->sym_off, (size_t)sl->len * sizeof(uint16_t));
        pos += sl->len;
    }
    free(slot_by_id);

    FILE *out = fopen(out_path, "wb");
    if (!out) { perror("open out_graph"); exit(1); }
    uint64_t hdr[6] = {0x53504731ULL, docs, bytes, (uint64_t)W, eht.used, total_sym};
    fwrite(hdr, sizeof(uint64_t), 6, out);
    fwrite(w_cnt, sizeof(uint64_t), W, out);
    fwrite(w_len, sizeof(uint16_t), W, out);
    fwrite(w_sym, sizeof(uint16_t), total_sym, out);
    free(w_cnt); free(w_len); free(w_sym);

    uint32_t *ebuf = (uint32_t *)malloc(3u * (1u << 20) * sizeof(uint32_t));
    size_t nbuf = 0;
    for (uint64_t i = 0; i < eht.cap; i++) {
        if (eht.slots[i].cnt == 0) continue;
        ebuf[nbuf * 3 + 0] = (uint32_t)(eht.slots[i].key >> 32);
        ebuf[nbuf * 3 + 1] = (uint32_t)(eht.slots[i].key & 0xFFFFFFFFULL);
        ebuf[nbuf * 3 + 2] = eht.slots[i].cnt;
        nbuf++;
        if (nbuf == (1u << 20)) {
            fwrite(ebuf, sizeof(uint32_t), nbuf * 3, out);
            nbuf = 0;
        }
    }
    if (nbuf > 0) fwrite(ebuf, sizeof(uint32_t), nbuf * 3, out);
    free(ebuf);
    fclose(out);
    fprintf(stderr, "Wrote %s\n", out_path);
    return 0;
}
