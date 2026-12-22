#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <omp.h>

#define SPECIALS 4
#define CLS_SPACE 0
#define CLS_ALPHA 1
#define CLS_DIGIT 2
#define CLS_PUNCT 3
#define CLS_NOMERGE 4
#define XL_LIM 2000000

static double XL_TAB[XL_LIM];

static void init_xl(void) {
    XL_TAB[0] = 0.0;
    for (int i = 1; i < XL_LIM; i++) XL_TAB[i] = (double)i * log2((double)i);
}

static inline double xlog2x(double x) {
    if (x <= 0.0) return 0.0;
    if (x < (double)XL_LIM) {
        int xi = (int)x;
        if ((double)xi == x) return XL_TAB[xi];
    }
    return x * log2(x);
}

static inline double xlog2x_i(int64_t x) {
    if (x <= 0) return 0.0;
    if (x < XL_LIM) return XL_TAB[x];
    double d = (double)x;
    return d * log2(d);
}

static inline double h_bin(double k, double n) {
    if (k <= 0.0 || k >= n) return 0.0;
    return xlog2x(n) - xlog2x(k) - xlog2x(n - k);
}

static inline double phi_bg(double n, double tau) {
    return (n > 0.0) ? (n / (n + tau)) : 0.0;
}

static inline double pow_q_val(int64_t x, double q) {
    if (x <= 0) return 0.0;
    double d = (double)x;
    if (q == 2.0) return d * d;
    if (q == 1.5) return d * sqrt(d);
    if (q == 3.0) return d * d * d;
    if (q == 0.5) return sqrt(d);
    if (q == 0.25) return sqrt(sqrt(d));
    if (q == 0.75) { double s = sqrt(d); return s * sqrt(s); }
    return pow(d, q);
}

static inline double pow_qm1(double x, double q) {
    if (q == 2.0) return x;
    if (q == 1.5) return sqrt(x);
    if (q == 3.0) return x * x;
    return pow(x, q - 1.0);
}

static inline double pow_1mq(double x, double q) {
    if (x <= 0.0) return 0.0;
    if (q == 0.5) return sqrt(x);
    if (q == 0.75) return sqrt(sqrt(x));
    if (q == 0.25) { double s = sqrt(x); return s * sqrt(s); }
    return pow(x, 1.0 - q);
}

static inline void bg_add(
    int64_t *raw_bg, double *row_sq, double *col_sq,
    int32_t *row_nnz, int32_t *col_nnz,
    int V, uint16_t u, uint16_t v, int64_t delta,
    int use_q, double q_exp
) {
    size_t idx = (size_t)u * (size_t)V + (size_t)v;
    int64_t oldv = raw_bg[idx];
    int64_t newv = oldv + delta;
    raw_bg[idx] = newv;
    if (use_q) {
        if (oldv == 0 && newv > 0) { row_nnz[u]++; col_nnz[v]++; }
        else if (oldv > 0 && newv == 0) { row_nnz[u]--; col_nnz[v]--; }
        double dq = pow_q_val(newv, q_exp) - pow_q_val(oldv, q_exp);
        row_sq[u] += dq;
        col_sq[v] += dq;
    }
}

typedef struct {
    uint32_t *data;
    uint32_t len;
    uint32_t cap;
    double cached_delta;
    uint8_t dirty;
    uint8_t in_active;
} ChunkVec;

typedef struct {
    uint32_t key;
    ChunkVec vec;
} VecSlot;

typedef struct {
    VecSlot *slots;
    uint32_t cap;
    uint32_t mask;
    uint32_t used;
    uint32_t *active;
    uint32_t n_active;
    uint32_t active_cap;
} VecMap;

static inline uint32_t hash_u32(uint32_t k) {
    k ^= k >> 16;
    k *= 0x7feb352du;
    k ^= k >> 15;
    k *= 0x846ca68bu;
    k ^= k >> 16;
    return k;
}

static void vm_init(VecMap *vm, uint32_t cap) {
    vm->cap = cap;
    vm->mask = cap - 1u;
    vm->used = 0;
    vm->slots = (VecSlot *)calloc(cap, sizeof(VecSlot));
    vm->active_cap = 1u << 20;
    vm->active = (uint32_t *)malloc(vm->active_cap * sizeof(uint32_t));
    vm->n_active = 0;
    if (!vm->slots || !vm->active) { fprintf(stderr, "OOM vm_init\n"); exit(1); }
}

static void vm_rehash(VecMap *vm) {
    uint32_t ncap = vm->cap << 1;
    VecSlot *ns = (VecSlot *)calloc(ncap, sizeof(VecSlot));
    if (!ns) { fprintf(stderr, "OOM vm_rehash\n"); exit(1); }
    uint32_t nmask = ncap - 1u;
    vm->n_active = 0;
    for (uint32_t i = 0; i < vm->cap; i++) {
        if (vm->slots[i].key != 0) {
            uint32_t h = hash_u32(vm->slots[i].key) & nmask;
            while (ns[h].key != 0) h = (h + 1u) & nmask;
            ns[h] = vm->slots[i];
            if (ns[h].vec.in_active) {
                if (vm->n_active == vm->active_cap) {
                    vm->active_cap <<= 1;
                    vm->active = (uint32_t *)realloc(vm->active, vm->active_cap * sizeof(uint32_t));
                }
                vm->active[vm->n_active++] = h;
            }
        }
    }
    free(vm->slots);
    vm->slots = ns;
    vm->cap = ncap;
    vm->mask = nmask;
}

static inline uint32_t vm_find(const VecMap *vm, uint32_t key) {
    uint32_t h = hash_u32(key) & vm->mask;
    while (vm->slots[h].key != 0 && vm->slots[h].key != key) h = (h + 1u) & vm->mask;
    return h;
}

static void vm_push(VecMap *vm, uint16_t a, uint16_t b, uint32_t wid) {
    if ((vm->used + 1u) * 2u >= vm->cap) vm_rehash(vm);
    uint32_t key = ((uint32_t)a << 16) | (uint32_t)b;
    uint32_t h = vm_find(vm, key);
    if (vm->slots[h].key == 0) {
        vm->slots[h].key = key;
        vm->slots[h].vec.cached_delta = 1e300;
        vm->slots[h].vec.dirty = 1;
        vm->slots[h].vec.in_active = 1;
        vm->used++;
        if (vm->n_active == vm->active_cap) {
            vm->active_cap <<= 1;
            vm->active = (uint32_t *)realloc(vm->active, vm->active_cap * sizeof(uint32_t));
        }
        vm->active[vm->n_active++] = h;
    }
    ChunkVec *v = &vm->slots[h].vec;
    if (v->len > 0 && v->data[v->len - 1] == wid) return;
    if (v->len == v->cap) {
        v->cap = v->cap ? (v->cap << 1) : 4u;
        v->data = (uint32_t *)realloc(v->data, (size_t)v->cap * sizeof(uint32_t));
    }
    v->data[v->len++] = wid;
    v->dirty = 1;
}

typedef struct {
    uint64_t hash;
    int32_t id;
} StrSlot;

typedef struct {
    StrSlot *slots;
    uint32_t mask;
    uint8_t *buf;
    int32_t *off;
    int32_t *len;
    int32_t buf_used;
    int32_t buf_cap;
} PieceSet;

static uint64_t fnv_bytes(const uint8_t *p, int32_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (int32_t i = 0; i < n; i++) { h ^= (uint64_t)p[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}

static uint64_t fnv_concat(const uint8_t *p1, int32_t n1, const uint8_t *p2, int32_t n2) {
    uint64_t h = 1469598103934665603ULL;
    for (int32_t i = 0; i < n1; i++) { h ^= (uint64_t)p1[i]; h *= 1099511628211ULL; }
    for (int32_t i = 0; i < n2; i++) { h ^= (uint64_t)p2[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}

static void ps_init(PieceSet *ps, int max_v) {
    uint32_t cap = 32768u;
    ps->mask = cap - 1u;
    ps->slots = (StrSlot *)calloc(cap, sizeof(StrSlot));
    ps->buf_cap = 1 << 20;
    ps->buf = (uint8_t *)malloc((size_t)ps->buf_cap);
    ps->off = (int32_t *)calloc((size_t)max_v, sizeof(int32_t));
    ps->len = (int32_t *)calloc((size_t)max_v, sizeof(int32_t));
    ps->buf_used = 0;
}

static void ps_set_base(PieceSet *ps, int id, const uint8_t *b, int32_t n, int register_str) {
    ps->off[id] = ps->buf_used;
    ps->len[id] = n;
    if (n > 0) {
        memcpy(ps->buf + ps->buf_used, b, (size_t)n);
        ps->buf_used += n;
        if (register_str) {
            uint64_t h = fnv_bytes(ps->buf + ps->off[id], n);
            uint32_t s = (uint32_t)h & ps->mask;
            while (ps->slots[s].hash != 0) s = (s + 1u) & ps->mask;
            ps->slots[s].hash = h;
            ps->slots[s].id = id;
        }
    }
}

static int ps_exists_concat(const PieceSet *ps, int a, int b) {
    const uint8_t *p1 = ps->buf + ps->off[a];
    int32_t n1 = ps->len[a];
    const uint8_t *p2 = ps->buf + ps->off[b];
    int32_t n2 = ps->len[b];
    uint64_t h = fnv_concat(p1, n1, p2, n2);
    uint32_t s = (uint32_t)h & ps->mask;
    while (ps->slots[s].hash != 0) {
        if (ps->slots[s].hash == h) {
            int id = ps->slots[s].id;
            if (ps->len[id] == n1 + n2 &&
                memcmp(ps->buf + ps->off[id], p1, (size_t)n1) == 0 &&
                memcmp(ps->buf + ps->off[id] + n1, p2, (size_t)n2) == 0) {
                return 1;
            }
        }
        s = (s + 1u) & ps->mask;
    }
    return 0;
}

static void ps_add_concat(PieceSet *ps, int id, int a, int b) {
    int32_t n1 = ps->len[a], n2 = ps->len[b], n = n1 + n2;
    if (ps->buf_used + n > ps->buf_cap) {
        ps->buf_cap <<= 1;
        ps->buf = (uint8_t *)realloc(ps->buf, (size_t)ps->buf_cap);
    }
    ps->off[id] = ps->buf_used;
    ps->len[id] = n;
    memcpy(ps->buf + ps->buf_used, ps->buf + ps->off[a], (size_t)n1);
    memcpy(ps->buf + ps->buf_used + n1, ps->buf + ps->off[b], (size_t)n2);
    ps->buf_used += n;
    uint64_t h = fnv_bytes(ps->buf + ps->off[id], n);
    uint32_t s = (uint32_t)h & ps->mask;
    while (ps->slots[s].hash != 0) s = (s + 1u) & ps->mask;
    ps->slots[s].hash = h;
    ps->slots[s].id = id;
}

static inline uint8_t can_merge_sp(int a, int b, const uint8_t *cls, const uint8_t *lead_sp) {
    uint8_t ca = cls[a], cb = cls[b];
    if (ca == CLS_NOMERGE || cb == CLS_NOMERGE) return 0;
    if (ca == CLS_DIGIT || cb == CLS_DIGIT) return 0;
    if (cb == CLS_SPACE || lead_sp[b]) return 0;
    if (ca == CLS_SPACE) return (cb == CLS_ALPHA || cb == CLS_PUNCT) ? 1 : 0;
    return (ca == cb) ? 1 : 0;
}

typedef struct {
    uint32_t slot;
    double score;
} Cand;

static int cmp_cand(const void *p1, const void *p2) {
    double a = ((const Cand *)p1)->score;
    double b = ((const Cand *)p2)->score;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

static int encode_utf8(uint32_t cp, uint8_t *out) {
    if (cp < 0x80) { out[0] = (uint8_t)cp; return 1; }
    if (cp < 0x800) { out[0] = (uint8_t)(0xC0 | (cp >> 6)); out[1] = (uint8_t)(0x80 | (cp & 0x3F)); return 2; }
    out[0] = (uint8_t)(0xE0 | (cp >> 12));
    out[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
    out[2] = (uint8_t)(0x80 | (cp & 0x3F));
    return 3;
}

static double lower_bound_delta(
    int a, int b, int64_t k, int64_t raw_ab, int64_t M, double B, int v_cur,
    const int64_t *uni, const int64_t *out_deg, const int64_t *in_deg,
    const double *row_sq, const double *col_sq,
    const int32_t *row_nnz, const int32_t *col_nnz,
    double w_m, double w_s, double w_s1, double w_bg, double tau_bg, int split_only,
    double w_q, double q_exp
) {
    if (k < 2) return 1e300;
    double kd = (double)k;
    double lb = 0.0;
    if (w_m != 0.0) lb += w_m * (-kd / B);
    if (w_s != 0.0) {
        double Md = (double)M, na = (double)uni[a], nb = (double)uni[b];
        double dS = (xlog2x(Md - kd) - xlog2x(Md)) - xlog2x(kd);
        if (a == b) dS -= (xlog2x(na - 2.0 * kd) - xlog2x(na));
        else {
            dS -= (xlog2x(na - kd) - xlog2x(na));
            dS -= (xlog2x(nb - kd) - xlog2x(nb));
        }
        lb += w_s * (dS / B);
    }
    if (w_s1 > 0.0) {
        double ob = (double)out_deg[b], ia = (double)in_deg[a], rb = (double)raw_ab;
        double max_gr = h_bin(rb < ob ? rb : ob, ob);
        double max_gl = h_bin(rb < ia ? rb : ia, ia);
        lb += w_s1 * (-(max_gr + max_gl) / B);
    }
    if (w_q > 0.0 && q_exp > 1.0) {
        double ob = (double)out_deg[b], ia = (double)in_deg[a], rb = (double)raw_ab;
        double inv_scale = 1.0 / ((q_exp - 1.0) * log(2.0));
        double max_gr_q = 0.0, max_gl_q = 0.0;
        if (ob > 0.0 && rb > 0.0) {
            double r = rb < ob ? rb : ob;
            double sb = row_sq[b];
            if (sb < 0.0) sb = 0.0;
            double cur = sb / pow_qm1(ob, q_exp);
            double rem = ob - r;
            double bnd = r;
            if (rem > 0.0) {
                double t2 = sb / pow_qm1(rem, q_exp);
                bnd += (rem < t2) ? rem : t2;
            }
            max_gr_q = (bnd - cur) * inv_scale;
            if (max_gr_q < 0.0) max_gr_q = 0.0;
        }
        if (ia > 0.0 && rb > 0.0) {
            double r = rb < ia ? rb : ia;
            double sa = col_sq[a];
            if (sa < 0.0) sa = 0.0;
            double cur = sa / pow_qm1(ia, q_exp);
            double rem = ia - r;
            double bnd = r;
            if (rem > 0.0) {
                double t2 = sa / pow_qm1(rem, q_exp);
                bnd += (rem < t2) ? rem : t2;
            }
            max_gl_q = (bnd - cur) * inv_scale;
            if (max_gl_q < 0.0) max_gl_q = 0.0;
        }
        lb += w_q * (-(max_gr_q + max_gl_q) * (1.0 + 1e-9) / B);
    } else if (w_q > 0.0 && q_exp > 0.0 && q_exp < 1.0) {
        double ob = (double)out_deg[b], ia = (double)in_deg[a], rb = (double)raw_ab;
        double inv_scale = 1.0 / ((1.0 - q_exp) * log(2.0));
        double max_gr_q = 0.0, max_gl_q = 0.0;
        if (ob > 0.0 && rb > 0.0) {
            double r = rb < ob ? rb : ob;
            double sb = row_sq[b];
            if (sb < 0.0) sb = 0.0;
            double ob_p = pow_1mq(ob, q_exp);
            double b1 = sb * ob_p - ob;
            double m = (double)row_nnz[b];
            if (m > r) m = r;
            double sc_max = pow_1mq(m, q_exp) * pow_q_val((int64_t)r, q_exp);
            if (sc_max > sb) sc_max = sb;
            double rem_p = pow_1mq(ob - r, q_exp);
            double b2 = sb * (ob_p - rem_p) + ob_p * sc_max;
            double g_bnd = (b1 < b2) ? b1 : b2;
            if (g_bnd < 0.0) g_bnd = 0.0;
            max_gr_q = g_bnd * inv_scale;
        }
        if (ia > 0.0 && rb > 0.0) {
            double r = rb < ia ? rb : ia;
            double sa = col_sq[a];
            if (sa < 0.0) sa = 0.0;
            double ia_p = pow_1mq(ia, q_exp);
            double b1 = sa * ia_p - ia;
            double m = (double)col_nnz[a];
            if (m > r) m = r;
            double sc_max = pow_1mq(m, q_exp) * pow_q_val((int64_t)r, q_exp);
            if (sc_max > sa) sc_max = sa;
            double rem_p = pow_1mq(ia - r, q_exp);
            double b2 = sa * (ia_p - rem_p) + ia_p * sc_max;
            double g_bnd = (b1 < b2) ? b1 : b2;
            if (g_bnd < 0.0) g_bnd = 0.0;
            max_gl_q = g_bnd * inv_scale;
        }
        lb += w_q * (-(max_gr_q + max_gl_q) * (1.0 + 1e-9) / B);
    }
    if (w_bg > 0.0) {
        if (!split_only) lb += w_bg * (-phi_bg((double)raw_ab, tau_bg));
    } else if (w_bg < 0.0) {
        double ob = (double)out_deg[b], ia = (double)in_deg[a], rb = (double)raw_ab;
        double rr = rb < ob ? rb : ob;
        double rl = rb < ia ? rb : ia;
        double vc = (double)v_cur;
        double max_dk_r = (rr > 0.0) ? (rr / (rr / vc + tau_bg)) : 0.0;
        double max_dk_l = (rl > 0.0) ? (rl / (rl / vc + tau_bg)) : 0.0;
        double max_dk = (max_dk_r + max_dk_l) * (1.0 + 1e-9) - (split_only ? 0.0 : phi_bg(rb, tau_bg));
        lb += w_bg * max_dk;
    }
    return lb;
}

static double eval_pair_graph(
    int a, int b, const ChunkVec *vec, int V,
    const uint64_t *w_cnt, const uint64_t *coff, const uint16_t *clen, const uint16_t *csym,
    const uint16_t *first_tok, const uint16_t *last_tok,
    const uint64_t *out_off, const uint32_t *out_v, const uint32_t *out_cnt,
    const uint64_t *in_off, const uint32_t *in_u, const uint32_t *in_cnt,
    const int64_t *raw_bg, const int64_t *pair_k,
    int64_t M, double B,
    const int64_t *uni, const int64_t *out_deg, const int64_t *in_deg,
    const double *row_sq, const double *col_sq,
    double w_m, double w_s, double w_s1, double w_bg, double tau_bg, int split_only,
    double w_q, double q_exp,
    int64_t *cnt_z, uint16_t *seen_z, int64_t *cnt_x, uint16_t *seen_x
) {
    int64_t k = pair_k[(size_t)a * (size_t)V + (size_t)b];
    if (k < 2) return 1e300;
    int use_s1 = (w_s1 != 0.0);
    int use_bg = (w_bg != 0.0);
    int use_q = (w_q != 0.0 && q_exp > 0.0 && q_exp != 1.0);

    double gain_r = 0.0, gain_l = 0.0, dk_r = 0.0, dk_l = 0.0;
    double sq_cr = 0.0, dsq_br = 0.0, sq_cl = 0.0, dsq_al = 0.0;
    int64_t rbo = 0, rbi = 0;

    if (use_s1 || use_bg || use_q) {
        int n_z = 0, n_x = 0;
        for (uint32_t ci = 0; ci < vec->len; ci++) {
            uint32_t w = vec->data[ci];
            uint16_t L = clen[w];
            if (L < 2) continue;
            const uint16_t *s = csym + coff[w];
            int64_t cw = (int64_t)w_cnt[w];
            for (uint16_t i = 0; i + 1 < L; i++) {
                if (s[i] == a && s[i + 1] == b) {
                    if (i + 2 < L) {
                        uint16_t z = s[i + 2];
                        if (cnt_z[z] == 0) seen_z[n_z++] = z;
                        cnt_z[z] += cw;
                        rbo += cw;
                    } else {
                        uint64_t e0 = out_off[w], e1 = out_off[w + 1];
                        for (uint64_t e = e0; e < e1; e++) {
                            uint16_t z = first_tok[out_v[e]];
                            int64_t ec = (int64_t)out_cnt[e];
                            if (cnt_z[z] == 0) seen_z[n_z++] = z;
                            cnt_z[z] += ec;
                            rbo += ec;
                        }
                    }
                    if (i > 0) {
                        uint16_t x = s[i - 1];
                        if (cnt_x[x] == 0) seen_x[n_x++] = x;
                        cnt_x[x] += cw;
                        rbi += cw;
                    } else {
                        uint64_t e0 = in_off[w], e1 = in_off[w + 1];
                        for (uint64_t e = e0; e < e1; e++) {
                            uint16_t x = last_tok[in_u[e]];
                            int64_t ec = (int64_t)in_cnt[e];
                            if (cnt_x[x] == 0) seen_x[n_x++] = x;
                            cnt_x[x] += ec;
                            rbi += ec;
                        }
                    }
                }
            }
        }
        const int64_t *bg_b = raw_bg + (size_t)b * (size_t)V;
        for (int u = 0; u < n_z; u++) {
            uint16_t z = seen_z[u];
            int64_t t = cnt_z[z];
            cnt_z[z] = 0;
            int64_t nyz = bg_b[z];
            if (nyz >= t) {
                if (use_s1) gain_r += xlog2x_i(t) + xlog2x_i(nyz - t) - xlog2x_i(nyz);
                if (use_bg) dk_r += phi_bg((double)t, tau_bg) + phi_bg((double)(nyz - t), tau_bg) - phi_bg((double)nyz, tau_bg);
                if (use_q) {
                    sq_cr += pow_q_val(t, q_exp);
                    dsq_br += pow_q_val(nyz - t, q_exp) - pow_q_val(nyz, q_exp);
                }
            }
        }
        for (int u = 0; u < n_x; u++) {
            uint16_t x = seen_x[u];
            int64_t t = cnt_x[x];
            cnt_x[x] = 0;
            int64_t nxy = raw_bg[(size_t)x * (size_t)V + (size_t)a];
            if (nxy >= t) {
                if (use_s1) gain_l += xlog2x_i(t) + xlog2x_i(nxy - t) - xlog2x_i(nxy);
                if (use_bg) dk_l += phi_bg((double)t, tau_bg) + phi_bg((double)(nxy - t), tau_bg) - phi_bg((double)nxy, tau_bg);
                if (use_q) {
                    sq_cl += pow_q_val(t, q_exp);
                    dsq_al += pow_q_val(nxy - t, q_exp) - pow_q_val(nxy, q_exp);
                }
            }
        }
    }

    double kd = (double)k, Md = (double)M;
    double delta = 0.0;
    if (w_m != 0.0) delta += w_m * (-kd / B);
    if (w_s != 0.0) {
        int64_t na = uni[a], nb = uni[b];
        double dS = (xlog2x(Md - kd) - xlog2x(Md)) - xlog2x(kd);
        if (a == b) dS -= (xlog2x((double)(na - 2 * k)) - xlog2x((double)na));
        else {
            dS -= (xlog2x((double)(na - k)) - xlog2x((double)na));
            dS -= (xlog2x((double)(nb - k)) - xlog2x((double)nb));
        }
        delta += w_s * (dS / B);
    }
    if (use_s1) {
        double ob = (double)out_deg[b], ia = (double)in_deg[a];
        double gr = 0.0, gl = 0.0;
        if (ob >= (double)rbo && rbo > 0) gr = gain_r - (xlog2x((double)rbo) + xlog2x(ob - (double)rbo) - xlog2x(ob));
        if (ia >= (double)rbi && rbi > 0) gl = gain_l - (xlog2x((double)rbi) + xlog2x(ia - (double)rbi) - xlog2x(ia));
        if (gr < 0.0) gr = 0.0;
        if (gl < 0.0) gl = 0.0;
        delta += w_s1 * (-(gr + gl) / B);
    }
    if (use_q) {
        double ob = (double)out_deg[b], ia = (double)in_deg[a];
        double gr_q = 0.0, gl_q = 0.0;
        if (q_exp > 1.0) {
            double inv_scale = 1.0 / ((q_exp - 1.0) * log(2.0));
            if (rbo > 0 && (double)rbo < ob) {
                double sb_old = row_sq[b];
                double sb_new = sb_old + dsq_br;
                if (sb_new < 0.0) sb_new = 0.0;
                double term_c = sq_cr / pow_qm1((double)rbo, q_exp);
                double term_b = sb_new / pow_qm1(ob - (double)rbo, q_exp);
                double term_o = sb_old / pow_qm1(ob, q_exp);
                gr_q = (term_c + term_b - term_o) * inv_scale;
            }
            if (rbi > 0 && (double)rbi < ia) {
                double sa_old = col_sq[a];
                double sa_new = sa_old + dsq_al;
                if (sa_new < 0.0) sa_new = 0.0;
                double term_c = sq_cl / pow_qm1((double)rbi, q_exp);
                double term_a = sa_new / pow_qm1(ia - (double)rbi, q_exp);
                double term_o = sa_old / pow_qm1(ia, q_exp);
                gl_q = (term_c + term_a - term_o) * inv_scale;
            }
        } else {
            double inv_scale = 1.0 / ((1.0 - q_exp) * log(2.0));
            if (rbo > 0 && (double)rbo < ob) {
                double sb_old = row_sq[b];
                double sb_new = sb_old + dsq_br;
                if (sb_new < 0.0) sb_new = 0.0;
                double term_c = sq_cr * pow_1mq((double)rbo, q_exp);
                double term_b = sb_new * pow_1mq(ob - (double)rbo, q_exp);
                double term_o = sb_old * pow_1mq(ob, q_exp);
                gr_q = (term_o - term_c - term_b) * inv_scale;
            }
            if (rbi > 0 && (double)rbi < ia) {
                double sa_old = col_sq[a];
                double sa_new = sa_old + dsq_al;
                if (sa_new < 0.0) sa_new = 0.0;
                double term_c = sq_cl * pow_1mq((double)rbi, q_exp);
                double term_a = sa_new * pow_1mq(ia - (double)rbi, q_exp);
                double term_o = sa_old * pow_1mq(ia, q_exp);
                gl_q = (term_o - term_c - term_a) * inv_scale;
            }
        }
        if (gr_q < 0.0) gr_q = 0.0;
        if (gl_q < 0.0) gl_q = 0.0;
        delta += w_q * (-(gr_q + gl_q) / B);
    }
    if (use_bg) {
        double nab = (double)raw_bg[(size_t)a * (size_t)V + (size_t)b];
        double dK = dk_r + dk_l - (split_only ? 0.0 : phi_bg(nab, tau_bg));
        delta += w_bg * dK;
    }
    return delta;
}

static void recompute_sq(
    const int64_t *raw_bg, double *row_sq, double *col_sq,
    int32_t *row_nnz, int32_t *col_nnz,
    int V, int v_cur, double q_exp
) {
    #pragma omp parallel for schedule(static)
    for (int u = 0; u < v_cur; u++) {
        const int64_t *r = raw_bg + (size_t)u * (size_t)V;
        double s = 0.0;
        int32_t nnz = 0;
        for (int v = 0; v < v_cur; v++) {
            if (r[v] > 0) { s += pow_q_val(r[v], q_exp); nnz++; }
        }
        row_sq[u] = s;
        row_nnz[u] = nnz;
    }
    #pragma omp parallel for schedule(static)
    for (int v = 0; v < v_cur; v++) {
        double s = 0.0;
        int32_t nnz = 0;
        for (int u = 0; u < v_cur; u++) {
            int64_t val = raw_bg[(size_t)u * (size_t)V + (size_t)v];
            if (val > 0) { s += pow_q_val(val, q_exp); nnz++; }
        }
        col_sq[v] = s;
        col_nnz[v] = nnz;
    }
}

int main(int argc, char **argv) {
    if (argc < 14) {
        fprintf(stderr, "usage: %s <graph.bin> <base_spec.txt> <out_merges.tsv> <vocab> <w_m> <w_s> <w_s1> <w_bg> <d_ref> <split_only> <w_q> <q_exp> <threads>\n", argv[0]);
        return 1;
    }
    const char *graph_path = argv[1];
    const char *base_path = argv[2];
    const char *out_path = argv[3];
    int V = atoi(argv[4]);
    double w_m = atof(argv[5]);
    double w_s = atof(argv[6]);
    double w_s1 = atof(argv[7]);
    double w_bg = atof(argv[8]);
    double d_ref = atof(argv[9]);
    int split_only = atoi(argv[10]);
    double w_q = atof(argv[11]);
    double q_exp = atof(argv[12]);
    int n_threads = atoi(argv[13]);
    if (n_threads > 0) omp_set_num_threads(n_threads);

    int use_q = (w_q != 0.0 && q_exp > 0.0 && q_exp != 1.0);
    init_xl();

    uint8_t *cls = (uint8_t *)malloc((size_t)V);
    uint8_t *lead_sp = (uint8_t *)calloc((size_t)V, 1);
    memset(cls, CLS_NOMERGE, (size_t)V);
    PieceSet ps;
    ps_init(&ps, V);
    for (int b = 0; b < 256; b++) {
        uint8_t ch = (uint8_t)b;
        ps_set_base(&ps, SPECIALS + b, &ch, 1, 0);
    }
    int n_base = SPECIALS + 256;
    FILE *bf = fopen(base_path, "r");
    if (!bf) { perror("open base_spec"); return 1; }
    int id, cp, c_cls, c_lead;
    while (fscanf(bf, "%d %d %d %d", &id, &cp, &c_cls, &c_lead) == 4) {
        cls[id] = (uint8_t)c_cls;
        lead_sp[id] = (uint8_t)c_lead;
        uint8_t u8[4];
        int ulen = encode_utf8((uint32_t)cp, u8);
        ps_set_base(&ps, id, u8, ulen, 1);
        if (id + 1 > n_base) n_base = id + 1;
    }
    fclose(bf);

    FILE *gf = fopen(graph_path, "rb");
    if (!gf) { perror("open graph.bin"); return 1; }
    uint64_t hdr[6];
    if (fread(hdr, sizeof(uint64_t), 6, gf) != 6 || hdr[0] != 0x53504731ULL) {
        fprintf(stderr, "Bad graph.bin header\n"); return 1;
    }
    uint64_t n_docs = hdr[1], n_bytes = hdr[2], W64 = hdr[3], E = hdr[4], total_sym = hdr[5];
    uint32_t W = (uint32_t)W64;
    fprintf(stderr, "Loaded header: docs=%llu bytes=%.2fGB W=%u E=%llu total_sym=%llu n_base=%d V=%d w_q=%.3g q=%.3g\n",
            (unsigned long long)n_docs, (double)n_bytes / 1e9, W, (unsigned long long)E,
            (unsigned long long)total_sym, n_base, V, w_q, q_exp);

    uint64_t *w_cnt = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    uint16_t *clen = (uint16_t *)malloc((size_t)W * sizeof(uint16_t));
    uint16_t *csym = (uint16_t *)malloc((size_t)total_sym * sizeof(uint16_t));
    if (fread(w_cnt, sizeof(uint64_t), W, gf) != W ||
        fread(clen, sizeof(uint16_t), W, gf) != W ||
        fread(csym, sizeof(uint16_t), total_sym, gf) != total_sym) {
        fprintf(stderr, "Short read chunks\n"); return 1;
    }

    uint64_t *coff = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    uint16_t *first_tok = (uint16_t *)malloc((size_t)W * sizeof(uint16_t));
    uint16_t *last_tok = (uint16_t *)malloc((size_t)W * sizeof(uint16_t));
    uint64_t pos = 0;
    for (uint32_t w = 0; w < W; w++) {
        coff[w] = pos;
        first_tok[w] = csym[pos];
        last_tok[w] = csym[pos + clen[w] - 1];
        pos += clen[w];
    }

    uint32_t *raw_e = (uint32_t *)malloc((size_t)E * 3u * sizeof(uint32_t));
    if (!raw_e || fread(raw_e, sizeof(uint32_t), (size_t)E * 3u, gf) != (size_t)E * 3u) {
        fprintf(stderr, "Short read edges\n"); return 1;
    }
    fclose(gf);

    uint64_t *out_off = (uint64_t *)calloc((size_t)W + 1u, sizeof(uint64_t));
    uint64_t *in_off = (uint64_t *)calloc((size_t)W + 1u, sizeof(uint64_t));
    for (uint64_t e = 0; e < E; e++) {
        out_off[raw_e[e * 3 + 0] + 1]++;
        in_off[raw_e[e * 3 + 1] + 1]++;
    }
    for (uint32_t w = 0; w < W; w++) {
        out_off[w + 1] += out_off[w];
        in_off[w + 1] += in_off[w];
    }
    uint32_t *out_v = (uint32_t *)malloc((size_t)E * sizeof(uint32_t));
    uint32_t *out_cnt = (uint32_t *)malloc((size_t)E * sizeof(uint32_t));
    uint32_t *in_u = (uint32_t *)malloc((size_t)E * sizeof(uint32_t));
    uint32_t *in_cnt = (uint32_t *)malloc((size_t)E * sizeof(uint32_t));
    uint64_t *oc = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    uint64_t *ic = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    memcpy(oc, out_off, (size_t)W * sizeof(uint64_t));
    memcpy(ic, in_off, (size_t)W * sizeof(uint64_t));
    for (uint64_t e = 0; e < E; e++) {
        uint32_t u = raw_e[e * 3 + 0], v = raw_e[e * 3 + 1], c = raw_e[e * 3 + 2];
        uint64_t op = oc[u]++;
        out_v[op] = v; out_cnt[op] = c;
        uint64_t ip = ic[v]++;
        in_u[ip] = u; in_cnt[ip] = c;
    }
    free(raw_e); free(oc); free(ic);

    size_t mat_n = (size_t)V * (size_t)V;
    int64_t *raw_bg = (int64_t *)calloc(mat_n, sizeof(int64_t));
    int64_t *pair_k = (int64_t *)calloc(mat_n, sizeof(int64_t));
    int64_t *uni = (int64_t *)calloc((size_t)V, sizeof(int64_t));
    int64_t *out_deg = (int64_t *)calloc((size_t)V, sizeof(int64_t));
    int64_t *in_deg = (int64_t *)calloc((size_t)V, sizeof(int64_t));
    double *row_sq = (double *)calloc((size_t)V, sizeof(double));
    double *col_sq = (double *)calloc((size_t)V, sizeof(double));
    int32_t *row_nnz = (int32_t *)calloc((size_t)V, sizeof(int32_t));
    int32_t *col_nnz = (int32_t *)calloc((size_t)V, sizeof(int32_t));
    VecMap vm;
    vm_init(&vm, 1u << 21);

    int64_t M = 0;
    for (uint32_t w = 0; w < W; w++) {
        const uint16_t *s = csym + coff[w];
        uint16_t L = clen[w];
        int64_t cw = (int64_t)w_cnt[w];
        M += cw * (int64_t)L;
        int prev_same_used = 0;
        for (uint16_t i = 0; i < L; i++) {
            uni[s[i]] += cw;
            if (i > 0) {
                uint16_t a = s[i - 1], b = s[i];
                raw_bg[(size_t)a * (size_t)V + (size_t)b] += cw;
                out_deg[a] += cw;
                in_deg[b] += cw;
                if (can_merge_sp(a, b, cls, lead_sp)) {
                    if (a == b && prev_same_used) {
                        prev_same_used = 0;
                    } else {
                        pair_k[(size_t)a * (size_t)V + (size_t)b] += cw;
                        prev_same_used = (a == b);
                    }
                    vm_push(&vm, a, b, w);
                } else {
                    prev_same_used = 0;
                }
            }
        }
        uint64_t e0 = out_off[w], e1 = out_off[w + 1];
        uint16_t lw = last_tok[w];
        for (uint64_t e = e0; e < e1; e++) {
            uint16_t fv = first_tok[out_v[e]];
            int64_t ec = (int64_t)out_cnt[e];
            raw_bg[(size_t)lw * (size_t)V + (size_t)fv] += ec;
            out_deg[lw] += ec;
            in_deg[fv] += ec;
        }
    }
    if (use_q) recompute_sq(raw_bg, row_sq, col_sq, row_nnz, col_nnz, V, n_base, q_exp);

    double B = (double)n_bytes;
    double tau_bg = B / d_ref;
    int n_merges = V - n_base;
    int pure_bpe = (w_s == 0.0 && w_s1 == 0.0 && w_bg == 0.0 && !use_q && w_m > 0.0);
    int exact_lb = (w_s1 == 0.0 && w_bg == 0.0 && !use_q);
    int refresh_every = 100;
    int verify_top = 16;

    int max_t = omp_get_max_threads();
    int64_t *t_cnt_z = (int64_t *)calloc((size_t)max_t * (size_t)V, sizeof(int64_t));
    int64_t *t_cnt_x = (int64_t *)calloc((size_t)max_t * (size_t)V, sizeof(int64_t));
    uint16_t *t_seen_z = (uint16_t *)malloc((size_t)max_t * (size_t)V * sizeof(uint16_t));
    uint16_t *t_seen_x = (uint16_t *)malloc((size_t)max_t * (size_t)V * sizeof(uint16_t));

    Cand *cands = (Cand *)malloc((size_t)(1 << 20) * sizeof(Cand));
    Cand *cands_fast = (Cand *)malloc((size_t)(1 << 20) * sizeof(Cand));
    uint32_t cands_cap = 1u << 20;
    double prev_best = 0.0;
    int64_t *row_chg = (int64_t *)calloc((size_t)V, sizeof(int64_t));
    int64_t *col_chg = (int64_t *)calloc((size_t)V, sizeof(int64_t));
    uint8_t *dirty_a = (uint8_t *)calloc((size_t)V, 1);
    uint8_t *dirty_b = (uint8_t *)calloc((size_t)V, 1);
    uint8_t *end_chg = (uint8_t *)calloc((size_t)W, 1);
    uint8_t *start_chg = (uint8_t *)calloc((size_t)W, 1);
    uint16_t *old_first = (uint16_t *)malloc((size_t)W * sizeof(uint16_t));
    uint16_t *old_last = (uint16_t *)malloc((size_t)W * sizeof(uint16_t));
    uint32_t *chg_end_list = (uint32_t *)malloc((size_t)W * sizeof(uint32_t));
    uint32_t *chg_start_list = (uint32_t *)malloc((size_t)W * sizeof(uint32_t));

    FILE *of = fopen(out_path, "w");
    if (!of) { perror("open out_merges"); return 1; }

    double t_start = omp_get_wtime();
    for (int step = 0; step < n_merges; step++) {
        int v_cur = n_base + step;
        int full_refresh = (step == 0 || (step % refresh_every) == 0);
        if (use_q && full_refresh && step > 0) recompute_sq(raw_bg, row_sq, col_sq, row_nnz, col_nnz, V, v_cur, q_exp);
        if (vm.n_active > cands_cap) {
            while (vm.n_active > cands_cap) cands_cap <<= 1;
            cands = (Cand *)realloc(cands, (size_t)cands_cap * sizeof(Cand));
            cands_fast = (Cand *)realloc(cands_fast, (size_t)cands_cap * sizeof(Cand));
        }

        int use_fast = (step > 0 && prev_best < 0.0);
        double cutoff = prev_best * 0.4;
        uint32_t nc = 0, nc_fast = 0, w_act = 0;
        for (uint32_t u = 0; u < vm.n_active; u++) {
            uint32_t h = vm.active[u];
            VecSlot *sl = &vm.slots[h];
            int a = (int)(sl->key >> 16);
            int b = (int)(sl->key & 0xFFFFu);
            int64_t k = pair_k[(size_t)a * (size_t)V + (size_t)b];
            if (k < 2) {
                sl->vec.in_active = 0;
                continue;
            }
            vm.active[w_act++] = h;
            double sc;
            if (pure_bpe) {
                sc = -(double)k;
            } else if (exact_lb) {
                int64_t raw_ab = raw_bg[(size_t)a * (size_t)V + (size_t)b];
                sc = lower_bound_delta(a, b, k, raw_ab, M, B, v_cur, uni, out_deg, in_deg,
                                       row_sq, col_sq, row_nnz, col_nnz, w_m, w_s, w_s1, w_bg, tau_bg, split_only,
                                       w_q, q_exp);
            } else {
                if (full_refresh || dirty_a[a] || dirty_b[b]) sl->vec.dirty = 1;
                int64_t raw_ab = raw_bg[(size_t)a * (size_t)V + (size_t)b];
                double lb = lower_bound_delta(a, b, k, raw_ab, M, B, v_cur, uni, out_deg, in_deg,
                                              row_sq, col_sq, row_nnz, col_nnz, w_m, w_s, w_s1, w_bg, tau_bg, split_only,
                                              w_q, q_exp);
                sc = sl->vec.dirty ? lb : sl->vec.cached_delta;
                if (!sl->vec.dirty && lb > sc) sc = lb;
            }
            cands[nc++] = (Cand){h, sc};
            if (use_fast && sc <= cutoff) cands_fast[nc_fast++] = (Cand){h, sc};
        }
        vm.n_active = w_act;
        memset(dirty_a, 0, (size_t)v_cur);
        memset(dirty_b, 0, (size_t)v_cur);
        if (nc == 0) break;

        int best_a = -1, best_b = -1;
        int64_t best_k = 0;
        double best_delta = 1e300;
        int verified = 0;

        for (int attempt = 0; attempt < 2; attempt++) {
            int fast_try = (attempt == 0 && use_fast && nc_fast >= 64);
            Cand *arr = fast_try ? cands_fast : cands;
            uint32_t n_arr = fast_try ? nc_fast : nc;
            if (attempt == 0 && !fast_try) attempt = 1;
            qsort(arr, n_arr, sizeof(Cand), cmp_cand);

            best_a = -1; best_b = -1; best_k = 0; best_delta = 1e300; verified = 0;
            if (pure_bpe || exact_lb) {
                for (uint32_t ci = 0; ci < n_arr; ci++) {
                    uint32_t h = arr[ci].slot;
                    int a = (int)(vm.slots[h].key >> 16);
                    int b = (int)(vm.slots[h].key & 0xFFFFu);
                    if (ps_exists_concat(&ps, a, b)) continue;
                    best_a = a; best_b = b;
                    best_k = pair_k[(size_t)a * (size_t)V + (size_t)b];
                    best_delta = pure_bpe ? (w_m * (-(double)best_k / B)) : arr[ci].score;
                    break;
                }
            } else {
                uint32_t ci = 0;
                double b_res[64];
                int b_valid[64];
                while (ci < n_arr) {
                    if (arr[ci].score >= best_delta && verified >= verify_top) break;
                    uint32_t bsz = n_arr - ci;
                    if (bsz > 64) bsz = 64;
                    uint32_t actual = 0;
                    for (uint32_t q = 0; q < bsz; q++) {
                        if (arr[ci + q].score >= best_delta && verified + (int)actual >= verify_top) break;
                        actual++;
                    }
                    if (actual == 0) break;

                    #pragma omp parallel for schedule(dynamic, 1)
                    for (uint32_t q = 0; q < actual; q++) {
                        int tid = omp_get_thread_num();
                        uint32_t h = arr[ci + q].slot;
                        int a = (int)(vm.slots[h].key >> 16);
                        int b = (int)(vm.slots[h].key & 0xFFFFu);
                        if (ps_exists_concat(&ps, a, b)) {
                            b_valid[q] = 0;
                            b_res[q] = 1e300;
                            continue;
                        }
                        b_valid[q] = 1;
                        b_res[q] = eval_pair_graph(
                            a, b, &vm.slots[h].vec, V,
                            w_cnt, coff, clen, csym, first_tok, last_tok,
                            out_off, out_v, out_cnt, in_off, in_u, in_cnt,
                            raw_bg, pair_k, M, B, uni, out_deg, in_deg,
                            row_sq, col_sq,
                            w_m, w_s, w_s1, w_bg, tau_bg, split_only,
                            w_q, q_exp,
                            t_cnt_z + (size_t)tid * (size_t)V,
                            t_seen_z + (size_t)tid * (size_t)V,
                            t_cnt_x + (size_t)tid * (size_t)V,
                            t_seen_x + (size_t)tid * (size_t)V
                        );
                    }

                    for (uint32_t q = 0; q < actual; q++) {
                        uint32_t h = arr[ci + q].slot;
                        vm.slots[h].vec.cached_delta = b_res[q];
                        vm.slots[h].vec.dirty = 0;
                        if (b_valid[q]) {
                            verified++;
                            if (b_res[q] < best_delta) {
                                best_delta = b_res[q];
                                best_a = (int)(vm.slots[h].key >> 16);
                                best_b = (int)(vm.slots[h].key & 0xFFFFu);
                                best_k = pair_k[(size_t)best_a * (size_t)V + (size_t)best_b];
                            }
                        }
                    }
                    ci += actual;
                }
            }
            if (!fast_try) break;
            if (pure_bpe ? (best_a >= 0 && -(double)best_k <= cutoff) : (best_a >= 0 && best_delta <= cutoff)) break;
        }

        if (best_a < 0) break;
        prev_best = pure_bpe ? -(double)best_k : best_delta;
        fprintf(of, "%d\t%d\t%lld\t%.12g\n", best_a, best_b, (long long)best_k, best_delta);

        cls[v_cur] = (cls[best_a] == CLS_SPACE) ? cls[best_b] : cls[best_a];
        lead_sp[v_cur] = (cls[best_a] == CLS_SPACE || lead_sp[best_a]) ? 1 : 0;
        ps_add_concat(&ps, v_cur, best_a, best_b);

        dirty_a[best_a] = 1; dirty_b[best_a] = 1;
        dirty_a[best_b] = 1; dirty_b[best_b] = 1;
        dirty_a[v_cur] = 1; dirty_b[v_cur] = 1;
        memset(row_chg, 0, (size_t)(v_cur + 1) * sizeof(int64_t));
        memset(col_chg, 0, (size_t)(v_cur + 1) * sizeof(int64_t));

        uint32_t h_ab = vm_find(&vm, ((uint32_t)best_a << 16) | (uint32_t)best_b);
        uint32_t n_w = vm.slots[h_ab].vec.len;
        uint32_t *w_list = (uint32_t *)malloc((size_t)n_w * sizeof(uint32_t));
        memcpy(w_list, vm.slots[h_ab].vec.data, (size_t)n_w * sizeof(uint32_t));

        uint32_t n_end_chg = 0, n_start_chg = 0;
        for (uint32_t wi = 0; wi < n_w; wi++) {
            uint32_t w = w_list[wi];
            uint16_t L = clen[w];
            if (L < 2) continue;
            uint16_t *s = csym + coff[w];
            int found = 0;
            for (uint16_t i = 0; i + 1 < L; i++) {
                if (s[i] == best_a && s[i + 1] == best_b) { found = 1; break; }
            }
            if (!found) continue;

            int64_t cw = (int64_t)w_cnt[w];
            uint16_t of_w = first_tok[w], ol_w = last_tok[w];

            int prev_same_used = 0;
            M -= cw * (int64_t)L;
            for (uint16_t i = 0; i < L; i++) {
                uni[s[i]] -= cw;
                if (i > 0) {
                    uint16_t pa = s[i - 1], pb = s[i];
                    bg_add(raw_bg, row_sq, col_sq, row_nnz, col_nnz, V, pa, pb, -cw, use_q, q_exp);
                    out_deg[pa] -= cw;
                    in_deg[pb] -= cw;
                    if (can_merge_sp(pa, pb, cls, lead_sp)) {
                        if (pa == pb && prev_same_used) {
                            prev_same_used = 0;
                        } else {
                            pair_k[(size_t)pa * (size_t)V + (size_t)pb] -= cw;
                            prev_same_used = (pa == pb);
                        }
                    } else {
                        prev_same_used = 0;
                    }
                }
            }

            uint16_t nw = 0;
            for (uint16_t i = 0; i < L; ) {
                if (s[i] == best_a && i + 1 < L && s[i + 1] == best_b) {
                    if (nw > 0) row_chg[s[nw - 1]] += cw;
                    if (i + 2 < L) col_chg[s[i + 2]] += cw;
                    s[nw++] = (uint16_t)v_cur;
                    i += 2;
                } else {
                    s[nw++] = s[i++];
                }
            }
            clen[w] = nw;
            first_tok[w] = s[0];
            last_tok[w] = s[nw - 1];

            prev_same_used = 0;
            M += cw * (int64_t)nw;
            for (uint16_t i = 0; i < nw; i++) {
                uni[s[i]] += cw;
                if (i > 0) {
                    uint16_t pa = s[i - 1], pb = s[i];
                    bg_add(raw_bg, row_sq, col_sq, row_nnz, col_nnz, V, pa, pb, cw, use_q, q_exp);
                    out_deg[pa] += cw;
                    in_deg[pb] += cw;
                    if (can_merge_sp(pa, pb, cls, lead_sp)) {
                        if (pa == pb && prev_same_used) {
                            prev_same_used = 0;
                        } else {
                            pair_k[(size_t)pa * (size_t)V + (size_t)pb] += cw;
                            prev_same_used = (pa == pb);
                        }
                        if (pa == v_cur || pb == v_cur) vm_push(&vm, pa, pb, w);
                    } else {
                        prev_same_used = 0;
                    }
                }
            }

            if (last_tok[w] != ol_w) {
                old_last[w] = ol_w;
                old_first[w] = of_w;
                end_chg[w] = 1;
                chg_end_list[n_end_chg++] = w;
            }
            if (first_tok[w] != of_w) {
                old_first[w] = of_w;
                old_last[w] = ol_w;
                start_chg[w] = 1;
                chg_start_list[n_start_chg++] = w;
            }
        }
        free(w_list);

        for (uint32_t qi = 0; qi < n_end_chg; qi++) {
            uint32_t u = chg_end_list[qi];
            uint16_t olu = old_last[u], nlu = last_tok[u];
            uint64_t e0 = out_off[u], e1 = out_off[u + 1];
            for (uint64_t e = e0; e < e1; e++) {
                uint32_t v = out_v[e];
                uint16_t ofv = start_chg[v] ? old_first[v] : first_tok[v];
                uint16_t nfv = first_tok[v];
                int64_t ec = (int64_t)out_cnt[e];
                bg_add(raw_bg, row_sq, col_sq, row_nnz, col_nnz, V, olu, ofv, -ec, use_q, q_exp);
                out_deg[olu] -= ec; in_deg[ofv] -= ec;
                bg_add(raw_bg, row_sq, col_sq, row_nnz, col_nnz, V, nlu, nfv, ec, use_q, q_exp);
                out_deg[nlu] += ec; in_deg[nfv] += ec;
                col_chg[ofv] += ec; col_chg[nfv] += ec;
            }
        }
        for (uint32_t qi = 0; qi < n_start_chg; qi++) {
            uint32_t v = chg_start_list[qi];
            uint16_t ofv = old_first[v], nfv = first_tok[v];
            uint64_t e0 = in_off[v], e1 = in_off[v + 1];
            for (uint64_t e = e0; e < e1; e++) {
                uint32_t u = in_u[e];
                if (end_chg[u]) continue;
                uint16_t lu = last_tok[u];
                int64_t ec = (int64_t)in_cnt[e];
                bg_add(raw_bg, row_sq, col_sq, row_nnz, col_nnz, V, lu, ofv, -ec, use_q, q_exp);
                out_deg[lu] -= ec; in_deg[ofv] -= ec;
                bg_add(raw_bg, row_sq, col_sq, row_nnz, col_nnz, V, lu, nfv, ec, use_q, q_exp);
                out_deg[lu] += ec; in_deg[nfv] += ec;
                row_chg[lu] += ec;
            }
        }
        for (int u = 0; u <= v_cur; u++) {
            if (row_chg[u] > 0 && row_chg[u] * 50 >= out_deg[u]) dirty_b[u] = 1;
            if (col_chg[u] > 0 && col_chg[u] * 50 >= in_deg[u]) dirty_a[u] = 1;
        }
        for (uint32_t qi = 0; qi < n_end_chg; qi++) end_chg[chg_end_list[qi]] = 0;
        for (uint32_t qi = 0; qi < n_start_chg; qi++) start_chg[chg_start_list[qi]] = 0;

        if (((step + 1) % 500) == 0 || step == n_merges - 1) {
            fprintf(stderr, "step %4d/%d elapsed=%.1fs k=%lld score=%.4e active=%u verified=%d\n",
                    step + 1, n_merges, omp_get_wtime() - t_start, (long long)best_k, best_delta, vm.n_active, verified);
        }
    }

    fclose(of);
    fprintf(stderr, "DONE in %.1fs -> %s\n", omp_get_wtime() - t_start, out_path);
    return 0;
}
