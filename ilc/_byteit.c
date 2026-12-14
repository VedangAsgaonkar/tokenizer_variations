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
