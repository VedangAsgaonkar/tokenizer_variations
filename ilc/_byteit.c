#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_V 1024
#define EOS_ID 2
#define SPECIALS 4

static inline double xlog2x(double x) {
    return x > 0.0 ? x * log2(x) : 0.0;
}

#define XL_N 65536
static double XL_TBL[XL_N];
static int XL_INIT = 0;

static void init_xl(void) {
    if (XL_INIT) return;
    XL_TBL[0] = 0.0;
    for (int i = 1; i < XL_N; i++) XL_TBL[i] = (double)i * log2((double)i);
    XL_INIT = 1;
}

static inline double xlog2x_i(int64_t x) {
    if (x <= 0) return 0.0;
    if (x < XL_N) return XL_TBL[x];
    return (double)x * log2((double)x);
}

static inline double g_veff(double n, double d_eff) {
    return n > 0.0 ? n / (n + d_eff) : 0.0;
}

typedef struct {
    uint64_t key;
    uint32_t cnt;
    uint32_t gen;
} HTEntry;

static inline uint32_t hash64_mask(uint64_t x, uint32_t mask) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (uint32_t)x & mask;
}

static inline double pow25(double x) {
    return x > 0.0 ? x * x * sqrt(x) : 0.0;
}

typedef struct {
    int a;
    int b;
    int64_t k;
} Cand;

static int cmp_cand_desc(const void *p1, const void *p2) {
    int64_t d = ((const Cand *)p2)->k - ((const Cand *)p1)->k;
    return (d > 0) - (d < 0);
}

static double eval_bigram_candidate(
    const uint16_t *seq, int64_t eval_start, int64_t len,
    int a, int b, int c, int v_new, double alpha, int32_t *tr_bg, int64_t *tr_row
) {
    size_t mat_n = (size_t)MAX_V * (size_t)MAX_V;
    memset(tr_bg, 0, mat_n * sizeof(int32_t));
    memset(tr_row, 0, (size_t)v_new * sizeof(int64_t));

    int prev = EOS_ID;
    for (int64_t i = 0; i < eval_start; ) {
        int cur = seq[i];
        if (cur == a && i + 1 < eval_start && seq[i + 1] == b) {
            cur = c;
            i += 2;
        } else {
            i += 1;
        }
        if (prev >= SPECIALS && cur >= SPECIALS) {
            tr_bg[(size_t)prev * MAX_V + (size_t)cur] += 1;
            tr_row[prev] += 1;
        }
        prev = cur;
    }

    double denom_add = alpha * (double)(v_new - SPECIALS);
    double total_bits = 0.0;
    prev = EOS_ID;
    for (int64_t i = eval_start; i < len; ) {
        int cur = seq[i];
        if (cur == a && i + 1 < len && seq[i + 1] == b) {
            cur = c;
            i += 2;
        } else {
            i += 1;
        }
        if (prev >= SPECIALS && cur >= SPECIALS) {
            double num = (double)tr_bg[(size_t)prev * MAX_V + (size_t)cur] + alpha;
            double den = (double)tr_row[prev] + denom_add;
            total_bits -= log2(num / den);
        }
        prev = cur;
    }
    return total_bits;
}

int train_merges(
    uint16_t *seq, int64_t len, int target_vocab, int mode, int max_len,
    int64_t min_count, int top_k, int64_t eval_start,
    uint16_t *out_a, uint16_t *out_b, int64_t *out_count, double *out_score
) {
    if (target_vocab > MAX_V || target_vocab < SPECIALS + 256) return -1;
    int64_t *pairs = (int64_t *)calloc((size_t)MAX_V * (size_t)MAX_V, sizeof(int64_t));
    int64_t *uni = (int64_t *)calloc((size_t)MAX_V, sizeof(int64_t));
    int *blen = (int *)calloc((size_t)MAX_V, sizeof(int));
    if (!pairs || !uni || !blen) {
        free(pairs); free(uni); free(blen);
        return -2;
    }
    for (int i = SPECIALS; i < SPECIALS + 256; i++) blen[i] = 1;

    int n_merges = target_vocab - (SPECIALS + 256);
    int64_t cur_len = len;
    int64_t cur_eval = eval_start;

    Cand *cands = (Cand *)malloc((size_t)MAX_V * (size_t)MAX_V * sizeof(Cand));
    if (!cands) {
        free(pairs); free(uni); free(blen);
        return -2;
    }

    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
    if (max_threads > 32) max_threads = 32;
#endif
    int32_t *bg_pool = NULL;
    int64_t *row_pool = NULL;
    if (mode == 5) {
        bg_pool = (int32_t *)malloc((size_t)max_threads * (size_t)MAX_V * (size_t)MAX_V * sizeof(int32_t));
        row_pool = (int64_t *)malloc((size_t)max_threads * (size_t)MAX_V * sizeof(int64_t));
        if (!bg_pool || !row_pool) {
            free(pairs); free(uni); free(blen); free(cands); free(bg_pool); free(row_pool);
            return -2;
        }
    }

    int made = 0;
    for (int step = 0; step < n_merges; step++) {
        int v_cur = SPECIALS + 256 + step;
        int64_t count_end = (mode == 5 && cur_eval > 0 && cur_eval < cur_len) ? cur_eval : cur_len;
        memset(uni, 0, (size_t)v_cur * sizeof(int64_t));
        for (int i = SPECIALS; i < v_cur; i++) {
            memset(pairs + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(int64_t));
        }

        int64_t M = 0;
        int prev_same_used = 0;
        for (int64_t i = 0; i < count_end; i++) {
            int cur = seq[i];
            if (cur < SPECIALS) {
                prev_same_used = 0;
                continue;
            }
            uni[cur] += 1;
            M += 1;
            if (i > 0) {
                int prv = seq[i - 1];
                if (prv >= SPECIALS) {
                    if (prv == cur && prev_same_used) {
                        prev_same_used = 0;
                    } else {
                        pairs[(size_t)prv * MAX_V + (size_t)cur] += 1;
                        prev_same_used = (prv == cur);
                    }
                } else {
                    prev_same_used = 0;
                }
            }
        }
        if (M <= 1) break;

        double Md = (double)M;
        double sum_f = 0.0;
        double R = 0.0;
        for (int i = SPECIALS; i < v_cur; i++) {
            if (uni[i] > 0) {
                sum_f += xlog2x((double)uni[i]);
                if (mode == 3) R += pow25((double)uni[i]);
            }
        }
        double S = xlog2x(Md) - sum_f;
        double H0 = S / Md;
        double H25 = (mode == 3 && R > 0.0) ? (log2(R / pow25(Md)) / -1.5) : 0.0;

        int best_a = -1, best_b = -1;
        int64_t best_k = 0;
        double best_sc = -1e300;

        if (mode == 5 || mode == 6) {
            int nc = 0;
            for (int a = SPECIALS; a < v_cur; a++) {
                int la = blen[a];
                if (max_len > 0 && la >= max_len) continue;
                int64_t *row = pairs + (size_t)a * MAX_V;
                for (int b = SPECIALS; b < v_cur; b++) {
                    int64_t k = row[b];
                    if (k < min_count) continue;
                    if (max_len > 0 && la + blen[b] > max_len) continue;
                    cands[nc].a = a;
                    cands[nc].b = b;
                    cands[nc].k = k;
                    nc++;
                }
            }
            if (nc == 0) break;
            qsort(cands, (size_t)nc, sizeof(Cand), cmp_cand_desc);
            int use_k = nc < top_k ? nc : top_k;
            if (mode == 6) {
                for (int j = 0; j < use_k; j++) {
                    int a = cands[j].a, b = cands[j].b;
                    int64_t k = cands[j].k;
                    double pmi = log2(((double)k * Md) / ((double)uni[a] * (double)uni[b]));
                    double sc = -pmi;
                    if (sc > best_sc) {
                        best_sc = sc; best_a = a; best_b = b; best_k = k;
                    }
                }
            } else {
                double *scores = (double *)malloc((size_t)use_k * sizeof(double));
#pragma omp parallel for num_threads(max_threads) schedule(dynamic)
                for (int j = 0; j < use_k; j++) {
                    int tid = 0;
#ifdef _OPENMP
                    tid = omp_get_thread_num();
#endif
                    int32_t *tbg = bg_pool + (size_t)tid * (size_t)MAX_V * (size_t)MAX_V;
                    int64_t *trow = row_pool + (size_t)tid * (size_t)MAX_V;
                    double bits = eval_bigram_candidate(
                        seq, cur_eval, cur_len, cands[j].a, cands[j].b, v_cur, v_cur + 1, 0.1, tbg, trow
                    );
                    scores[j] = -bits;
                }
                for (int j = 0; j < use_k; j++) {
                    if (scores[j] > best_sc) {
                        best_sc = scores[j];
                        best_a = cands[j].a;
                        best_b = cands[j].b;
                        best_k = cands[j].k;
                    }
                }
                free(scores);
            }
        } else {
            for (int a = SPECIALS; a < v_cur; a++) {
                int la = blen[a];
                if (max_len > 0 && la >= max_len) continue;
                int64_t na = uni[a];
                if (na == 0) continue;
                int64_t *row = pairs + (size_t)a * MAX_V;
                for (int b = SPECIALS; b < v_cur; b++) {
                    int64_t k = row[b];
                    if (k < min_count) continue;
                    if (max_len > 0 && la + blen[b] > max_len) continue;
                    int64_t nb = uni[b];
                    double kd = (double)k;
                    double sc = 0.0;
                    if (mode == 0) {
                        sc = kd;
                    } else if (mode == 1 || mode == 2) {
                        double dS = (xlog2x(Md - kd) - xlog2x(Md)) - xlog2x(kd);
                        if (a == b) {
                            dS -= (xlog2x((double)(na - 2 * k)) - xlog2x((double)na));
                        } else {
                            dS -= (xlog2x((double)(na - k)) - xlog2x((double)na));
                            dS -= (xlog2x((double)(nb - k)) - xlog2x((double)nb));
                        }
                        if (mode == 1) {
                            sc = -dS;
                        } else {
                            double H0_new = (S + dS) / (Md - kd);
                            sc = H0_new - H0;
                        }
                    } else if (mode == 3) {
                        double dR = pow25(kd);
                        if (a == b) {
                            dR += pow25((double)(na - 2 * k)) - pow25((double)na);
                        } else {
                            dR += pow25((double)(na - k)) - pow25((double)na);
                            dR += pow25((double)(nb - k)) - pow25((double)nb);
                        }
                        double R_new = R + dR;
                        double H25_new = log2(R_new / pow25(Md - kd)) / -1.5;
                        sc = H25_new - H25;
                    } else if (mode == 4) {
                        sc = log2((kd * Md) / ((double)na * (double)nb));
                    }
                    if (sc > best_sc) {
                        best_sc = sc; best_a = a; best_b = b; best_k = k;
                    }
                }
            }
        }

        if (best_a < 0) break;
        out_a[made] = (uint16_t)best_a;
        out_b[made] = (uint16_t)best_b;
        out_count[made] = best_k;
        out_score[made] = best_sc;
        blen[v_cur] = blen[best_a] + blen[best_b];
        made++;

        int64_t w = 0;
        int64_t new_eval = 0;
        for (int64_t i = 0; i < cur_len; ) {
            if (i == cur_eval) new_eval = w;
            if (seq[i] == best_a && i + 1 < cur_len && seq[i + 1] == best_b && (i + 1 != cur_eval)) {
                seq[w++] = (uint16_t)v_cur;
                i += 2;
            } else {
                seq[w++] = seq[i++];
            }
        }
        if (cur_eval == cur_len) new_eval = w;
        cur_len = w;
        cur_eval = new_eval;
    }

    free(pairs);
    free(uni);
    free(blen);
    free(cands);
    free(bg_pool);
    free(row_pool);
    return made;
}

int64_t encode_segments(
    const uint8_t *bytes, const int64_t *seg_offsets, int64_t n_segs,
    const int32_t *rank, uint16_t *out_buf, int64_t *out_lens
) {
    int64_t max_seg = 0;
    for (int64_t s = 0; s < n_segs; s++) {
        int64_t sl = seg_offsets[s + 1] - seg_offsets[s];
        if (sl > max_seg) max_seg = sl;
    }
    uint16_t *buf = (uint16_t *)malloc((size_t)(max_seg + 4) * sizeof(uint16_t));
    if (!buf) return -1;

    int64_t total_out = 0;
    for (int64_t s = 0; s < n_segs; s++) {
        int64_t start = seg_offsets[s];
        int64_t n = seg_offsets[s + 1] - start;
        for (int64_t i = 0; i < n; i++) buf[i] = (uint16_t)(SPECIALS + bytes[start + i]);
        while (n >= 2) {
            int best_r = 1 << 30;
            int best_a = -1, best_b = -1;
            for (int64_t i = 0; i + 1 < n; i++) {
                int r = rank[(size_t)buf[i] * MAX_V + (size_t)buf[i + 1]];
                if (r >= 0 && r < best_r) {
                    best_r = r;
                    best_a = buf[i];
                    best_b = buf[i + 1];
                }
            }
            if (best_a < 0) break;
            uint16_t nid = (uint16_t)(SPECIALS + 256 + best_r);
            int64_t w = 0;
            for (int64_t i = 0; i < n; ) {
                if (buf[i] == best_a && i + 1 < n && buf[i + 1] == best_b) {
                    buf[w++] = nid;
                    i += 2;
                } else {
                    buf[w++] = buf[i++];
                }
            }
            n = w;
        }
        memcpy(out_buf + total_out, buf, (size_t)n * sizeof(uint16_t));
        out_lens[s] = n;
        total_out += n;
    }
    free(buf);
    return total_out;
}

int train_pure_merges(
    uint16_t *seq, int64_t len, int target_vocab, int mode, double param, double d_eff,
    uint16_t *out_a, uint16_t *out_b, int64_t *out_count, double *out_score
) {
    if (target_vocab > MAX_V || target_vocab < SPECIALS + 256) return -1;
    init_xl();
    size_t mat_n = (size_t)MAX_V * (size_t)MAX_V;
    int64_t *pairs = (int64_t *)calloc(mat_n, sizeof(int64_t));
    int64_t *raw_bg = NULL;
    int64_t *uni = (int64_t *)calloc(MAX_V, sizeof(int64_t));
    int64_t *out_deg = NULL;
    int64_t *in_deg = NULL;
    double *gain_r = NULL;
    double *gain_l = NULL;
    int64_t *rb_out = NULL;
    int64_t *rb_in = NULL;
    HTEntry *ht = NULL;
    uint32_t *used_slots = NULL;
    uint32_t ht_size = 0;
    uint32_t ht_mask = 0;
    int need_tri = (mode >= 10);

    if (need_tri) {
        int ht_bits = 16;
        while (ht_bits < 25 && ((int64_t)1 << ht_bits) < len * 2) ht_bits++;
        if (ht_bits > 24 && len <= 22000000) ht_bits = 24;
        ht_size = (uint32_t)1u << ht_bits;
        ht_mask = ht_size - 1u;
        raw_bg = (int64_t *)calloc(mat_n, sizeof(int64_t));
        out_deg = (int64_t *)calloc(MAX_V, sizeof(int64_t));
        in_deg = (int64_t *)calloc(MAX_V, sizeof(int64_t));
        gain_r = (double *)calloc(mat_n, sizeof(double));
        gain_l = (double *)calloc(mat_n, sizeof(double));
        rb_out = (int64_t *)calloc(mat_n, sizeof(int64_t));
        rb_in = (int64_t *)calloc(mat_n, sizeof(int64_t));
        ht = (HTEntry *)calloc(ht_size, sizeof(HTEntry));
        used_slots = (uint32_t *)malloc(ht_size * sizeof(uint32_t));
    }
    if (!pairs || !uni || (need_tri && (!raw_bg || !out_deg || !in_deg || !gain_r || !gain_l || !rb_out || !rb_in || !ht || !used_slots))) {
        free(pairs); free(raw_bg); free(uni); free(out_deg); free(in_deg);
        free(gain_r); free(gain_l); free(rb_out); free(rb_in); free(ht); free(used_slots);
        return -2;
    }

    int n_merges = target_vocab - (SPECIALS + 256);
    int64_t cur_len = len;
    uint32_t gen = 1;
    int made = 0;

    for (int step = 0; step < n_merges; step++) {
        int v_cur = SPECIALS + 256 + step;
        memset(uni, 0, (size_t)v_cur * sizeof(int64_t));
        if (need_tri) {
            memset(out_deg, 0, (size_t)v_cur * sizeof(int64_t));
            memset(in_deg, 0, (size_t)v_cur * sizeof(int64_t));
        }
        for (int i = SPECIALS; i < v_cur; i++) {
            memset(pairs + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(int64_t));
            if (need_tri) {
                memset(raw_bg + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(int64_t));
                memset(gain_r + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(double));
                memset(gain_l + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(double));
                memset(rb_out + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(int64_t));
                memset(rb_in + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(int64_t));
            }
        }

        int64_t M = 0;
        int prev_same_used = 0;
        uint32_t n_used = 0;
        if (need_tri) {
            gen++;
            if (gen == 0) {
                memset(ht, 0, ht_size * sizeof(HTEntry));
                gen = 1;
            }
        }

        for (int64_t i = 0; i < cur_len; i++) {
            int cur = seq[i];
            if (cur < SPECIALS) {
                prev_same_used = 0;
                continue;
            }
            uni[cur] += 1;
            M += 1;
            if (i > 0) {
                int prv = seq[i - 1];
                if (prv >= SPECIALS) {
                    if (need_tri) {
                        raw_bg[(size_t)prv * MAX_V + (size_t)cur] += 1;
                        out_deg[prv] += 1;
                        in_deg[cur] += 1;
                        if (i >= 2) {
                            int p2 = seq[i - 2];
                            if (p2 >= SPECIALS) {
                                uint64_t key = ((uint64_t)p2 << 20) | ((uint64_t)prv << 10) | (uint64_t)cur;
                                uint32_t s = hash64_mask(key, ht_mask);
                                while (ht[s].gen == gen && ht[s].key != key) s = (s + 1u) & ht_mask;
                                if (ht[s].gen != gen) {
                                    if (n_used >= ht_size - 1u) {
                                        free(pairs); free(raw_bg); free(uni); free(out_deg); free(in_deg);
                                        free(gain_r); free(gain_l); free(rb_out); free(rb_in); free(ht); free(used_slots);
                                        return -3;
                                    }
                                    ht[s].gen = gen;
                                    ht[s].key = key;
                                    ht[s].cnt = 1;
                                    used_slots[n_used++] = s;
                                } else {
                                    ht[s].cnt += 1;
                                }
                            }
                        }
                    }
                    if (prv == cur && prev_same_used) {
                        prev_same_used = 0;
                    } else {
                        pairs[(size_t)prv * MAX_V + (size_t)cur] += 1;
                        prev_same_used = (prv == cur);
                    }
                } else {
                    prev_same_used = 0;
                }
            }
        }
        if (M <= 1) break;

        if (need_tri) {
            for (uint32_t u = 0; u < n_used; u++) {
                HTEntry e = ht[used_slots[u]];
                int x = (int)((e.key >> 20) & 1023u);
                int y = (int)((e.key >> 10) & 1023u);
                int z = (int)(e.key & 1023u);
                int64_t t = (int64_t)e.cnt;

                int64_t nyz = raw_bg[(size_t)y * MAX_V + (size_t)z];
                if (nyz >= t) {
                    gain_r[(size_t)x * MAX_V + (size_t)y] += xlog2x_i(t) + xlog2x_i(nyz - t) - xlog2x_i(nyz);
                    rb_out[(size_t)x * MAX_V + (size_t)y] += t;
                }
                int64_t nxy = raw_bg[(size_t)x * MAX_V + (size_t)y];
                if (nxy >= t) {
                    gain_l[(size_t)y * MAX_V + (size_t)z] += xlog2x_i(t) + xlog2x_i(nxy - t) - xlog2x_i(nxy);
                    rb_in[(size_t)y * MAX_V + (size_t)z] += t;
                }
            }
        }

        double Md = (double)M;
        int best_a = -1, best_b = -1;
        int64_t best_k = 0;
        double best_sc = -1e300;

        for (int a = SPECIALS; a < v_cur; a++) {
            int64_t na = uni[a];
            if (na == 0) continue;
            int64_t *row = pairs + (size_t)a * MAX_V;
            for (int b = SPECIALS; b < v_cur; b++) {
                int64_t k = row[b];
                if (k < 2) continue;
                int64_t nb = uni[b];
                double kd = (double)k;
                double sc = 0.0;

                if (mode == 0) {
                    sc = kd;
                } else if (mode == 1 || mode == 2) {
                    double dS = (xlog2x(Md - kd) - xlog2x(Md)) - xlog2x(kd);
                    if (a == b) {
                        dS -= (xlog2x((double)(na - 2 * k)) - xlog2x((double)na));
                    } else {
                        dS -= (xlog2x((double)(na - k)) - xlog2x((double)na));
                        dS -= (xlog2x((double)(nb - k)) - xlog2x((double)nb));
                    }
                    sc = (mode == 1) ? -dS : (kd + param * dS);
                } else if (mode == 3 || mode == 4 || mode == 5) {
                    double dV = g_veff(kd, d_eff);
                    if (a == b) {
                        dV += g_veff((double)(na - 2 * k), d_eff) - g_veff((double)na, d_eff);
                    } else {
                        dV += g_veff((double)(na - k), d_eff) - g_veff((double)na, d_eff);
                        dV += g_veff((double)(nb - k), d_eff) - g_veff((double)nb, d_eff);
                    }
                    if (mode == 3) {
                        sc = dV;
                    } else if (mode == 4) {
                        sc = -dV;
                    } else {
                        sc = kd - param * dV;
                    }
                } else if (mode >= 10) {
                    double rbo = (double)rb_out[(size_t)a * MAX_V + (size_t)b];
                    double rbi = (double)rb_in[(size_t)a * MAX_V + (size_t)b];
                    double ob = (double)out_deg[b];
                    double ia = (double)in_deg[a];
                    double gr = 0.0;
                    double gl = 0.0;
                    if (ob >= rbo && rbo > 0.0) {
                        gr = gain_r[(size_t)a * MAX_V + (size_t)b] - (xlog2x(rbo) + xlog2x(ob - rbo) - xlog2x(ob));
                    }
                    if (ia >= rbi && rbi > 0.0) {
                        gl = gain_l[(size_t)a * MAX_V + (size_t)b] - (xlog2x(rbi) + xlog2x(ia - rbi) - xlog2x(ia));
                    }
                    if (gr < 0.0) gr = 0.0;
                    if (gl < 0.0) gl = 0.0;
                    double dS1 = -(gr + gl);
                    if (mode == 10) {
                        sc = -dS1;
                    } else if (mode == 11) {
                        sc = gr;
                    } else if (mode == 12) {
                        sc = -dS1 - param * kd;
                    } else if (mode == 13) {
                        sc = kd + param * dS1;
                    }
                }

                if (sc > best_sc) {
                    best_sc = sc;
                    best_a = a;
                    best_b = b;
                    best_k = k;
                }
            }
        }

        if (best_a < 0) break;
        out_a[made] = (uint16_t)best_a;
        out_b[made] = (uint16_t)best_b;
        out_count[made] = best_k;
        out_score[made] = best_sc;
        made++;

        int64_t w = 0;
        for (int64_t i = 0; i < cur_len; ) {
            if (seq[i] == best_a && i + 1 < cur_len && seq[i + 1] == best_b) {
                seq[w++] = (uint16_t)v_cur;
                i += 2;
            } else {
                seq[w++] = seq[i++];
            }
        }
        cur_len = w;
    }

    free(pairs); free(raw_bg); free(uni); free(out_deg); free(in_deg);
    free(gain_r); free(gain_l); free(rb_out); free(rb_in); free(ht); free(used_slots);
    return made;
}

static inline double phi_bg(double n, double tau) {
    return (n > 0.0) ? (n / (n + tau)) : 0.0;
}

int train_it_merges(
    uint16_t *seq, int64_t len, int target_vocab,
    double w_m, double w_s, double w_s1, double w_ct, double w_br, double w_bg, double w_v,
    double tau_bg, double d_eff, double h_ref, double p_exp,
    uint16_t *out_a, uint16_t *out_b, int64_t *out_count, double *out_score
) {
    if (target_vocab > MAX_V || target_vocab < SPECIALS + 256) return -1;
    init_xl();
    size_t mat_n = (size_t)MAX_V * (size_t)MAX_V;
    int64_t *pairs = (int64_t *)calloc(mat_n, sizeof(int64_t));
    int64_t *raw_bg = (int64_t *)calloc(mat_n, sizeof(int64_t));
    int64_t *uni = (int64_t *)calloc(MAX_V, sizeof(int64_t));
    int64_t *out_deg = (int64_t *)calloc(MAX_V, sizeof(int64_t));
    int64_t *in_deg = (int64_t *)calloc(MAX_V, sizeof(int64_t));
    double *gain_r = (double *)calloc(mat_n, sizeof(double));
    double *gain_l = (double *)calloc(mat_n, sizeof(double));
    double *dk_r = (double *)calloc(mat_n, sizeof(double));
    double *dk_l = (double *)calloc(mat_n, sizeof(double));
    int64_t *rb_out = (int64_t *)calloc(mat_n, sizeof(int64_t));
    int64_t *rb_in = (int64_t *)calloc(mat_n, sizeof(int64_t));

    int ht_bits = 16;
    while (ht_bits < 25 && ((int64_t)1 << ht_bits) < len * 2) ht_bits++;
    if (ht_bits > 24 && len <= 22000000) ht_bits = 24;
    uint32_t ht_size = (uint32_t)1u << ht_bits;
    uint32_t ht_mask = ht_size - 1u;
    HTEntry *ht = (HTEntry *)calloc(ht_size, sizeof(HTEntry));
    uint32_t *used_slots = (uint32_t *)malloc(ht_size * sizeof(uint32_t));

    if (!pairs || !raw_bg || !uni || !out_deg || !in_deg || !gain_r || !gain_l || !dk_r || !dk_l || !rb_out || !rb_in || !ht || !used_slots) {
        free(pairs); free(raw_bg); free(uni); free(out_deg); free(in_deg);
        free(gain_r); free(gain_l); free(dk_r); free(dk_l); free(rb_out); free(rb_in); free(ht); free(used_slots);
        return -2;
    }

    int64_t n_bytes_i = 0;
    for (int64_t i = 0; i < len; i++) {
        if (seq[i] >= SPECIALS) n_bytes_i++;
    }
    double B = (double)(n_bytes_i > 0 ? n_bytes_i : 1);

    int n_merges = target_vocab - (SPECIALS + 256);
    int64_t cur_len = len;
    uint32_t gen = 1;
    int made = 0;

    for (int step = 0; step < n_merges; step++) {
        int v_cur = SPECIALS + 256 + step;
        memset(uni, 0, (size_t)v_cur * sizeof(int64_t));
        memset(out_deg, 0, (size_t)v_cur * sizeof(int64_t));
        memset(in_deg, 0, (size_t)v_cur * sizeof(int64_t));
        for (int i = SPECIALS; i < v_cur; i++) {
            memset(pairs + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(int64_t));
            memset(raw_bg + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(int64_t));
            memset(gain_r + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(double));
            memset(gain_l + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(double));
            memset(dk_r + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(double));
            memset(dk_l + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(double));
            memset(rb_out + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(int64_t));
            memset(rb_in + (size_t)i * MAX_V + SPECIALS, 0, (size_t)(v_cur - SPECIALS) * sizeof(int64_t));
        }

        int64_t M = 0;
        int prev_same_used = 0;
        uint32_t n_used = 0;
        gen++;
        if (gen == 0) {
            memset(ht, 0, ht_size * sizeof(HTEntry));
            gen = 1;
        }

        for (int64_t i = 0; i < cur_len; i++) {
            int cur = seq[i];
            if (cur < SPECIALS) {
                prev_same_used = 0;
                continue;
            }
            uni[cur] += 1;
            M += 1;
            if (i > 0) {
                int prv = seq[i - 1];
                if (prv >= SPECIALS) {
                    raw_bg[(size_t)prv * MAX_V + (size_t)cur] += 1;
                    out_deg[prv] += 1;
                    in_deg[cur] += 1;
                    if (i >= 2) {
                        int p2 = seq[i - 2];
                        if (p2 >= SPECIALS) {
                            uint64_t key = ((uint64_t)p2 << 20) | ((uint64_t)prv << 10) | (uint64_t)cur;
                            uint32_t s = hash64_mask(key, ht_mask);
                            while (ht[s].gen == gen && ht[s].key != key) s = (s + 1u) & ht_mask;
                            if (ht[s].gen != gen) {
                                if (n_used >= ht_size - 1u) {
                                    free(pairs); free(raw_bg); free(uni); free(out_deg); free(in_deg);
                                    free(gain_r); free(gain_l); free(dk_r); free(dk_l); free(rb_out); free(rb_in); free(ht); free(used_slots);
                                    return -3;
                                }
                                ht[s].gen = gen;
                                ht[s].key = key;
                                ht[s].cnt = 1;
                                used_slots[n_used++] = s;
                            } else {
                                ht[s].cnt += 1;
                            }
                        }
                    }
                    if (prv == cur && prev_same_used) {
                        prev_same_used = 0;
                    } else {
                        pairs[(size_t)prv * MAX_V + (size_t)cur] += 1;
                        prev_same_used = (prv == cur);
                    }
                } else {
                    prev_same_used = 0;
                }
            }
        }
        if (M <= 1) break;

        int use_s1 = (w_s1 != 0.0);
        int use_bg = (w_bg != 0.0);
        for (uint32_t u = 0; u < n_used; u++) {
            HTEntry e = ht[used_slots[u]];
            int x = (int)((e.key >> 20) & 1023u);
            int y = (int)((e.key >> 10) & 1023u);
            int z = (int)(e.key & 1023u);
            int64_t t = (int64_t)e.cnt;
            int64_t nyz = raw_bg[(size_t)y * MAX_V + (size_t)z];
            if (nyz >= t) {
                if (use_s1) {
                    gain_r[(size_t)x * MAX_V + (size_t)y] += xlog2x_i(t) + xlog2x_i(nyz - t) - xlog2x_i(nyz);
                    rb_out[(size_t)x * MAX_V + (size_t)y] += t;
                }
                if (use_bg) {
                    dk_r[(size_t)x * MAX_V + (size_t)y] += phi_bg((double)t, tau_bg) + phi_bg((double)(nyz - t), tau_bg) - phi_bg((double)nyz, tau_bg);
                }
            }
            int64_t nxy = raw_bg[(size_t)x * MAX_V + (size_t)y];
            if (nxy >= t) {
                if (use_s1) {
                    gain_l[(size_t)y * MAX_V + (size_t)z] += xlog2x_i(t) + xlog2x_i(nxy - t) - xlog2x_i(nxy);
                    rb_in[(size_t)y * MAX_V + (size_t)z] += t;
                }
                if (use_bg) {
                    dk_l[(size_t)y * MAX_V + (size_t)z] += phi_bg((double)t, tau_bg) + phi_bg((double)(nxy - t), tau_bg) - phi_bg((double)nxy, tau_bg);
                }
            }
        }

        double Md = (double)M;
        double c_cur = B / Md;
        double br_cur = pow(2.0, c_cur * h_ref) / c_cur;
        int best_a = -1, best_b = -1;
        int64_t best_k = 0;
        double best_loss_delta = 1e300;

        for (int a = SPECIALS; a < v_cur; a++) {
            int64_t na = uni[a];
            if (na == 0) continue;
            int64_t *row = pairs + (size_t)a * MAX_V;
            for (int b = SPECIALS; b < v_cur; b++) {
                int64_t k = row[b];
                if (k < 2) continue;
                int64_t nb = uni[b];
                double kd = (double)k;
                double delta = 0.0;

                if (w_m != 0.0) {
                    delta += w_m * (-kd / B);
                }
                if (w_s != 0.0) {
                    double dS = (xlog2x(Md - kd) - xlog2x(Md)) - xlog2x(kd);
                    if (a == b) {
                        dS -= (xlog2x((double)(na - 2 * k)) - xlog2x((double)na));
                    } else {
                        dS -= (xlog2x((double)(na - k)) - xlog2x((double)na));
                        dS -= (xlog2x((double)(nb - k)) - xlog2x((double)nb));
                    }
                    delta += w_s * (dS / B);
                }
                if (use_s1) {
                    double rbo = (double)rb_out[(size_t)a * MAX_V + (size_t)b];
                    double rbi = (double)rb_in[(size_t)a * MAX_V + (size_t)b];
                    double ob = (double)out_deg[b];
                    double ia = (double)in_deg[a];
                    double gr = 0.0;
                    double gl = 0.0;
                    if (ob >= rbo && rbo > 0.0) {
                        gr = gain_r[(size_t)a * MAX_V + (size_t)b] - (xlog2x(rbo) + xlog2x(ob - rbo) - xlog2x(ob));
                    }
                    if (ia >= rbi && rbi > 0.0) {
                        gl = gain_l[(size_t)a * MAX_V + (size_t)b] - (xlog2x(rbi) + xlog2x(ia - rbi) - xlog2x(ia));
                    }
                    if (gr < 0.0) gr = 0.0;
                    if (gl < 0.0) gl = 0.0;
                    double dS1 = -(gr + gl);
                    double s1_term = dS1 / B;
                    if (p_exp != 0.0) {
                        s1_term /= pow(kd / B, p_exp);
                    }
                    delta += w_s1 * s1_term;
                }
                if (w_ct != 0.0 || w_br != 0.0) {
                    double c_new = B / (Md - kd);
                    if (w_ct != 0.0) delta += w_ct * (c_new - c_cur);
                    if (w_br != 0.0) {
                        double br_new = pow(2.0, c_new * h_ref) / c_new;
                        delta += w_br * (br_new - br_cur);
                    }
                }
                if (use_bg) {
                    double nab = (double)raw_bg[(size_t)a * MAX_V + (size_t)b];
                    double dK = dk_r[(size_t)a * MAX_V + (size_t)b] + dk_l[(size_t)a * MAX_V + (size_t)b] - phi_bg(nab, tau_bg);
                    delta += w_bg * dK;
                }
                if (w_v != 0.0) {
                    double dV = g_veff(kd, d_eff);
                    if (a == b) {
                        dV += g_veff((double)(na - 2 * k), d_eff) - g_veff((double)na, d_eff);
                    } else {
                        dV += g_veff((double)(na - k), d_eff) - g_veff((double)na, d_eff);
                        dV += g_veff((double)(nb - k), d_eff) - g_veff((double)nb, d_eff);
                    }
                    delta += w_v * dV;
                }

                if (delta < best_loss_delta) {
                    best_loss_delta = delta;
                    best_a = a;
                    best_b = b;
                    best_k = k;
                }
            }
        }

        if (best_a < 0) break;
        out_a[made] = (uint16_t)best_a;
        out_b[made] = (uint16_t)best_b;
        out_count[made] = best_k;
        out_score[made] = best_loss_delta;
        made++;

        int64_t w = 0;
        for (int64_t i = 0; i < cur_len; ) {
            if (seq[i] == best_a && i + 1 < cur_len && seq[i + 1] == best_b) {
                seq[w++] = (uint16_t)v_cur;
                i += 2;
            } else {
                seq[w++] = seq[i++];
            }
        }
        cur_len = w;
    }

    free(pairs); free(raw_bg); free(uni); free(out_deg); free(in_deg);
    free(gain_r); free(gain_l); free(dk_r); free(dk_l); free(rb_out); free(rb_in); free(ht); free(used_slots);
    return made;
}
