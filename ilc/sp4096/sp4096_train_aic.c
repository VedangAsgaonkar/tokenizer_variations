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
#define TAB_LIM 2000000

static double XL_TAB[TAB_LIM];
static double PHI_TAB[TAB_LIM];
static double PHI0_TAB[TAB_LIM];
static long double RHO_LD;
static long double C_PRIOR_LD;
static long double EPS_PRIOR_LD;
static const long double INV_LN2_LD = 1.4426950408889634073599246810018921L;

static inline long double digamma_ld(long double x) {
    long double r = 0.0L;
    while (x < 12.0L) {
        r -= 1.0L / x;
        x += 1.0L;
    }
    long double inv = 1.0L / x;
    long double inv2 = inv * inv;
    r += logl(x) - 0.5L * inv
       - inv2 * (1.0L / 12.0L
       - inv2 * (1.0L / 120.0L
       - inv2 * (1.0L / 252.0L
       - inv2 * (1.0L / 240.0L
       - inv2 * (1.0L / 132.0L)))));
    return r;
}

static inline long double xl_val_ld(int64_t n) {
    if (n <= 0) return 0.0L;
    long double x = RHO_LD * (long double)n;
    return x * logl(x) * INV_LN2_LD;
}

static inline long double phi_val_ld(int64_t n) {
    if (n <= 0) return 0.0L;
    long double x = RHO_LD * (long double)n;
    return x * (logl(x) - digamma_ld(x + EPS_PRIOR_LD)) * INV_LN2_LD;
}

static inline long double phi0_val_ld(int64_t n) {
    if (n <= 0) return 0.0L;
    long double x = RHO_LD * (long double)n;
    return x * (digamma_ld(x + C_PRIOR_LD) - logl(x)) * INV_LN2_LD;
}

static void init_tabs(double rho, double c_prior, double eps_prior) {
    RHO_LD = (long double)rho;
    C_PRIOR_LD = (long double)c_prior;
    EPS_PRIOR_LD = (long double)eps_prior;
    XL_TAB[0] = 0.0;
    PHI_TAB[0] = 0.0;
    PHI0_TAB[0] = 0.0;
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < TAB_LIM; i++) {
        XL_TAB[i] = (double)xl_val_ld((int64_t)i);
        PHI_TAB[i] = (double)phi_val_ld((int64_t)i);
        PHI0_TAB[i] = (double)phi0_val_ld((int64_t)i);
    }
}

static inline double xl_val(int64_t n) {
    if (n <= 0) return 0.0;
    if (n < TAB_LIM) return XL_TAB[n];
    return (double)xl_val_ld(n);
}

static inline double xl_diff(int64_t a, int64_t b) {
    if (a < TAB_LIM && b < TAB_LIM) return XL_TAB[a] - XL_TAB[b];
    return (double)(xl_val_ld(a) - xl_val_ld(b));
}

static inline double h_xl(int64_t t, int64_t n) {
    if (t <= 0 || t >= n) return 0.0;
    if (n < TAB_LIM) {
        double v = XL_TAB[n] - XL_TAB[t] - XL_TAB[n - t];
        return v > 0.0 ? v : 0.0;
    }
    long double v = xl_val_ld(n) - xl_val_ld(t) - xl_val_ld(n - t);
    return v > 0.0L ? (double)v : 0.0;
}

static inline double phi_val(int64_t n) {
    if (n <= 0) return 0.0;
    if (n < TAB_LIM) return PHI_TAB[n];
    return (double)phi_val_ld(n);
}

static inline double phi0_val(int64_t n) {
    if (n <= 0) return 0.0;
    if (n < TAB_LIM) return PHI0_TAB[n];
    return (double)phi0_val_ld(n);
}

static inline double phi_diff(int64_t a, int64_t b) {
    if (a < TAB_LIM && b < TAB_LIM) return PHI_TAB[a] - PHI_TAB[b];
    return (double)(phi_val_ld(a) - phi_val_ld(b));
}

static inline double phi0_diff(int64_t a, int64_t b) {
    if (a < TAB_LIM && b < TAB_LIM) return PHI0_TAB[a] - PHI0_TAB[b];
    return (double)(phi0_val_ld(a) - phi0_val_ld(b));
}

static inline double split_phi(int64_t t, int64_t n) {
    if (t <= 0 || t >= n) return 0.0;
    if (n < TAB_LIM) {
        double v = PHI_TAB[t] + PHI_TAB[n - t] - PHI_TAB[n];
        return v > 0.0 ? v : 0.0;
    }
    long double v = phi_val_ld(t) + phi_val_ld(n - t) - phi_val_ld(n);
    return v > 0.0L ? (double)v : 0.0;
}

static inline double delta_r0_aic(int a, int b, int64_t k, const int64_t *uni, double m_tilde, double p0_m) {
    int64_t na = uni[a];
    int64_t nb = uni[b];
    double dM = 0.0;
    if (m_tilde > 1e4) {
        double kt = (double)(RHO_LD * (long double)k);
        double mr = m_tilde - kt;
        if (mr > 1.0) dM = (kt / (24.0 * m_tilde * mr)) * (double)INV_LN2_LD;
    } else {
        dM = (double)phi0_val_ld((int64_t)llround(m_tilde / (double)RHO_LD) - k) - p0_m;
    }
    if (a != b) {
        int64_t na_rem = na > k ? (na - k) : 0;
        int64_t nb_rem = nb > k ? (nb - k) : 0;
        return phi_val(k) + phi_diff(na_rem, na) + phi_diff(nb_rem, nb) + dM;
    } else {
        int64_t k2 = 2 * k;
        int64_t na_rem = na > k2 ? (na - k2) : 0;
        return phi_val(k) + phi_diff(na_rem, na) + dM;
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

static inline void vm_push(VecMap *vm, uint16_t a, uint16_t b, uint32_t wid) {
    if ((vm->used + 1u) * 10u >= vm->cap * 6u) vm_rehash(vm);
    uint32_t key = ((uint32_t)a << 16) | (uint32_t)b;
    uint32_t h = hash_u32(key) & vm->mask;
    while (vm->slots[h].key != 0 && vm->slots[h].key != key) h = (h + 1u) & vm->mask;
    VecSlot *sl = &vm->slots[h];
    if (sl->key == 0) {
        sl->key = key;
        sl->vec.dirty = 1;
        sl->vec.in_active = 1;
        vm->used++;
        if (vm->n_active == vm->active_cap) {
            vm->active_cap <<= 1;
            vm->active = (uint32_t *)realloc(vm->active, vm->active_cap * sizeof(uint32_t));
        }
        vm->active[vm->n_active++] = h;
    } else if (!sl->vec.in_active) {
        sl->vec.in_active = 1;
        sl->vec.dirty = 1;
        if (vm->n_active == vm->active_cap) {
            vm->active_cap <<= 1;
            vm->active = (uint32_t *)realloc(vm->active, vm->active_cap * sizeof(uint32_t));
        }
        vm->active[vm->n_active++] = h;
    }
    ChunkVec *v = &sl->vec;
    if (v->len > 0 && v->data[v->len - 1] == wid) return;
    if (v->len == v->cap) {
        v->cap = v->cap ? (v->cap << 1) : 4u;
        v->data = (uint32_t *)realloc(v->data, (size_t)v->cap * sizeof(uint32_t));
    }
    v->data[v->len++] = wid;
}

static inline uint32_t vm_find(const VecMap *vm, uint32_t key) {
    uint32_t h = hash_u32(key) & vm->mask;
    while (vm->slots[h].key != 0 && vm->slots[h].key != key) h = (h + 1u) & vm->mask;
    return h;
}

typedef struct {
    uint64_t hash;
    int32_t id;
} PieceSlot;

typedef struct {
    PieceSlot *slots;
    uint32_t cap;
    uint32_t mask;
    uint8_t *buf;
    uint32_t *off;
    uint16_t *len;
    uint32_t buf_used;
    uint32_t buf_cap;
} PieceSet;

static inline uint64_t fnv1a(const uint8_t *s, uint16_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (uint16_t i = 0; i < n; i++) {
        h ^= (uint64_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static void ps_init(PieceSet *ps, int V) {
    ps->cap = 1u << 15;
    ps->mask = ps->cap - 1u;
    ps->slots = (PieceSlot *)calloc(ps->cap, sizeof(PieceSlot));
    ps->buf_cap = 1u << 20;
    ps->buf = (uint8_t *)malloc(ps->buf_cap);
    ps->off = (uint32_t *)calloc((size_t)V, sizeof(uint32_t));
    ps->len = (uint16_t *)calloc((size_t)V, sizeof(uint16_t));
    ps->buf_used = 0;
}

static void ps_add_raw(PieceSet *ps, int id, const uint8_t *s, uint16_t n) {
    if (ps->buf_used + n > ps->buf_cap) {
        ps->buf_cap <<= 1;
        ps->buf = (uint8_t *)realloc(ps->buf, ps->buf_cap);
    }
    memcpy(ps->buf + ps->buf_used, s, n);
    ps->off[id] = ps->buf_used;
    ps->len[id] = n;
    ps->buf_used += n;
    uint64_t hv = fnv1a(s, n);
    uint32_t h = (uint32_t)(hv & ps->mask);
    while (ps->slots[h].hash != 0) h = (h + 1u) & ps->mask;
    ps->slots[h].hash = hv;
    ps->slots[h].id = id;
}

static int ps_exists_concat(const PieceSet *ps, int a, int b) {
    uint16_t la = ps->len[a], lb = ps->len[b];
    uint16_t lt = (uint16_t)(la + lb);
    const uint8_t *sa = ps->buf + ps->off[a];
    const uint8_t *sb = ps->buf + ps->off[b];
    uint64_t hv = 1469598103934665603ULL;
    for (uint16_t i = 0; i < la; i++) { hv ^= (uint64_t)sa[i]; hv *= 1099511628211ULL; }
    for (uint16_t i = 0; i < lb; i++) { hv ^= (uint64_t)sb[i]; hv *= 1099511628211ULL; }
    if (!hv) hv = 1ULL;
    uint32_t h = (uint32_t)(hv & ps->mask);
    while (ps->slots[h].hash != 0) {
        if (ps->slots[h].hash == hv) {
            int id = ps->slots[h].id;
            if (ps->len[id] == lt &&
                memcmp(ps->buf + ps->off[id], sa, la) == 0 &&
                memcmp(ps->buf + ps->off[id] + la, sb, lb) == 0) {
                return 1;
            }
        }
        h = (h + 1u) & ps->mask;
    }
    return 0;
}

static void ps_add_concat(PieceSet *ps, int id, int a, int b) {
    uint16_t la = ps->len[a], lb = ps->len[b];
    uint16_t lt = (uint16_t)(la + lb);
    if (ps->buf_used + lt > ps->buf_cap) {
        ps->buf_cap <<= 1;
        ps->buf = (uint8_t *)realloc(ps->buf, ps->buf_cap);
    }
    uint8_t *dst = ps->buf + ps->buf_used;
    memcpy(dst, ps->buf + ps->off[a], la);
    memcpy(dst + la, ps->buf + ps->off[b], lb);
    ps->off[id] = ps->buf_used;
    ps->len[id] = lt;
    ps->buf_used += lt;
    uint64_t hv = fnv1a(dst, lt);
    uint32_t h = (uint32_t)(hv & ps->mask);
    while (ps->slots[h].hash != 0) h = (h + 1u) & ps->mask;
    ps->slots[h].hash = hv;
    ps->slots[h].id = id;
}

static inline int can_merge_sp(int a, int b, const uint8_t *cls, const uint8_t *lead_sp) {
    uint8_t ca = cls[a], cb = cls[b];
    if (ca == CLS_NOMERGE || cb == CLS_NOMERGE) return 0;
    if (ca == CLS_DIGIT || cb == CLS_DIGIT) return 0;
    if (cb == CLS_SPACE || lead_sp[b]) return 0;
    if (ca == CLS_SPACE) return (cb == CLS_ALPHA || cb == CLS_PUNCT);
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

static inline double lower_bound_delta(
    int a, int b, int64_t k, int64_t raw_ab,
    const int64_t *out_deg, const int64_t *uni, double m_tilde, double p0_m,
    double D_bytes, int mode_bpe, double b0_bits, double alpha0
) {
    if (k < 2) return 1e300;
    int64_t oa = out_deg[a];
    int64_t ob = out_deg[b];
    int64_t rab = raw_ab < k ? k : raw_ab;
    double lb_bits = 0.0;
    if (mode_bpe) {
        lb_bits = -b0_bits * (double)(RHO_LD * (long double)k);
    } else if (a != b) {
        int64_t t_r = k < (ob / 2) ? k : (ob / 2);
        int64_t oa_rem = oa > k ? (oa - k) : 0;
        lb_bits = -h_xl(t_r, ob) + xl_diff(oa_rem, oa) + xl_diff(rab, rab - k);
    } else {
        int64_t oa1 = oa > k ? (oa - k) : 0;
        int64_t t1 = k < (oa / 2) ? k : (oa / 2);
        int64_t t2 = k < (oa1 / 2) ? k : (oa1 / 2);
        lb_bits = -h_xl(t1, oa) - h_xl(t2, oa1);
    }
    if (a != b) {
        int64_t oa_rem = oa > k ? (oa - k) : 0;
        lb_bits += -phi0_val(ob) + phi0_diff(oa_rem, oa) + phi_diff(rab - k, rab);
    } else {
        lb_bits += -phi0_val(oa) + phi_diff(rab - k, rab);
    }
    if (alpha0 != 0.0) lb_bits += alpha0 * delta_r0_aic(a, b, k, uni, m_tilde, p0_m);
    return lb_bits / D_bytes;
}

static double eval_pair_graph(
    int a, int b, const ChunkVec *vec, int V,
    const uint64_t *w_cnt, const uint64_t *coff, const uint16_t *clen, const uint16_t *csym,
    const uint16_t *first_tok, const uint16_t *last_tok,
    const uint64_t *out_off, const uint32_t *out_v, const uint32_t *out_cnt,
    const uint64_t *in_off, const uint32_t *in_u, const uint32_t *in_cnt,
    const int64_t *raw_bg, const int64_t *pair_k,
    const int64_t *out_deg, const int64_t *uni, double m_tilde, double p0_m,
    double D_bytes, int mode_bpe, double b0_bits, double alpha0,
    int64_t *cnt_z, uint16_t *seen_z, int64_t *cnt_x, uint16_t *seen_x
) {
    int64_t k = pair_k[(size_t)a * (size_t)V + (size_t)b];
    if (k < 2) return 1e300;

    int n_z = 0, n_x = 0;
    int64_t rbo = 0;
    for (uint32_t ci = 0; ci < vec->len; ci++) {
        uint32_t w = vec->data[ci];
        uint16_t L = clen[w];
        if (L < 2) continue;
        const uint16_t *s = csym + coff[w];
        int64_t cw = (int64_t)w_cnt[w];
        for (uint16_t i = 0; i + 1 < L; ) {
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
                } else {
                    uint64_t e0 = in_off[w], e1 = in_off[w + 1];
                    for (uint64_t e = e0; e < e1; e++) {
                        uint16_t x = last_tok[in_u[e]];
                        int64_t ec = (int64_t)in_cnt[e];
                        if (cnt_x[x] == 0) seen_x[n_x++] = x;
                        cnt_x[x] += ec;
                    }
                }
                i += 2;
            } else {
                i += 1;
            }
        }
    }

    const int64_t *bg_b = raw_bg + (size_t)b * (size_t)V;
    double sum_xl_r = 0.0, sum_xl_l = 0.0;
    double sum_phi_r = 0.0, sum_phi_l = 0.0;
    int64_t rab = raw_bg[(size_t)a * (size_t)V + (size_t)b];
    if (rab < k) rab = k;

    for (int u = 0; u < n_z; u++) {
        uint16_t z = seen_z[u];
        int64_t t = cnt_z[z];
        cnt_z[z] = 0;
        int64_t nyz = bg_b[z];
        if (a == b && z == a) nyz = (nyz > k) ? (nyz - k) : 0;
        if (nyz >= t && t > 0) {
            if (!mode_bpe) sum_xl_r += h_xl(t, nyz);
            sum_phi_r += split_phi(t, nyz);
        }
    }
    for (int u = 0; u < n_x; u++) {
        uint16_t x = seen_x[u];
        int64_t t = cnt_x[x];
        cnt_x[x] = 0;
        int64_t nxy = raw_bg[(size_t)x * (size_t)V + (size_t)a];
        if (a == b && x == a) nxy = (nxy > k) ? (nxy - k) : 0;
        if (nxy >= t && t > 0) {
            if (!mode_bpe) sum_xl_l += h_xl(t, nxy);
            sum_phi_l += split_phi(t, nxy);
        }
    }

    int64_t oa = out_deg[a];
    int64_t ob = out_deg[b];
    double expr_bits = 0.0;
    double r1_bits = 0.0;
    if (a != b) {
        int64_t ob_rem = ob > rbo ? (ob - rbo) : 0;
        int64_t oa_rem = oa > k ? (oa - k) : 0;
        if (mode_bpe) {
            expr_bits = -b0_bits * (double)(RHO_LD * (long double)k);
        } else {
            expr_bits = -h_xl(rbo, ob) + sum_xl_r + xl_diff(oa_rem, oa) + xl_diff(rab, rab - k) + sum_xl_l;
        }
        r1_bits = phi0_diff(ob_rem, ob) + phi0_val(rbo) + sum_phi_r
                + phi0_diff(oa_rem, oa) + phi_diff(rab - k, rab) + sum_phi_l;
    } else {
        int64_t drop = k + rbo;
        int64_t oa_rem = oa > drop ? (oa - drop) : 0;
        if (mode_bpe) {
            expr_bits = -b0_bits * (double)(RHO_LD * (long double)k);
        } else {
            expr_bits = xl_diff(oa_rem, oa) + xl_val(rbo) + xl_diff(rab, rab - k) + sum_xl_r + sum_xl_l;
        }
        r1_bits = phi0_diff(oa_rem, oa) + phi0_val(rbo) + phi_diff(rab - k, rab) + sum_phi_r + sum_phi_l;
    }
    double delta_bits = expr_bits + r1_bits;
    if (alpha0 != 0.0) delta_bits += alpha0 * delta_r0_aic(a, b, k, uni, m_tilde, p0_m);
    return delta_bits / D_bytes;
}

int main(int argc, char **argv) {
    if (argc < 12) {
        fprintf(stderr, "usage: %s <graph.bin> <base_spec.txt> <out_merges.tsv> <vocab> <D_bytes> <c_prior> <mode_bpe> <b0_bits> <alpha0> <stop_on_pos> <threads>\n", argv[0]);
        return 1;
    }
    const char *graph_path = argv[1];
    const char *base_path = argv[2];
    const char *out_path = argv[3];
    int V = atoi(argv[4]);
    double D_bytes = atof(argv[5]);
    double c_prior = atof(argv[6]);
    int mode_bpe = atoi(argv[7]);
    double b0_bits = atof(argv[8]);
    double alpha0 = atof(argv[9]);
    int stop_on_pos = atoi(argv[10]);
    int n_threads = atoi(argv[11]);
    int V_prior = (argc >= 13) ? atoi(argv[12]) : V;
    if (n_threads > 0) omp_set_num_threads(n_threads);

    uint8_t *cls = (uint8_t *)malloc((size_t)V);
    uint8_t *lead_sp = (uint8_t *)calloc((size_t)V, 1);
    memset(cls, CLS_NOMERGE, (size_t)V);
    PieceSet ps;
    ps_init(&ps, V);
    for (int i = 0; i < SPECIALS; i++) {
        uint8_t s[8];
        int n = snprintf((char *)s, sizeof(s), "<sp%d>", i);
        ps_add_raw(&ps, i, s, (uint16_t)n);
    }
    for (int b = 0; b < 256; b++) {
        uint8_t s[1] = {(uint8_t)b};
        ps_add_raw(&ps, SPECIALS + b, s, 1);
    }
    int n_base = SPECIALS + 256;
    FILE *bf = fopen(base_path, "r");
    if (!bf) { perror("open base_spec"); return 1; }
    int id, cp, c_i, ld;
    while (fscanf(bf, "%d %d %d %d", &id, &cp, &c_i, &ld) == 4) {
        cls[id] = (uint8_t)c_i;
        lead_sp[id] = (uint8_t)ld;
        if (id >= SPECIALS + 256 && cp >= 0) {
            uint8_t u8[4];
            int n = encode_utf8((uint32_t)cp, u8);
            ps_add_raw(&ps, id, u8, (uint16_t)n);
        }
        if (id + 1 > n_base) n_base = id + 1;
    }
    fclose(bf);

    FILE *gf = fopen(graph_path, "rb");
    if (!gf) { perror("open graph.bin"); return 1; }
    uint64_t hdr[6];
    if (fread(hdr, sizeof(uint64_t), 6, gf) != 6 || hdr[0] != 0x53504731ULL) {
        fprintf(stderr, "Bad graph.bin header\n"); return 1;
    }
    uint64_t n_bytes = hdr[2], W64 = hdr[3], E = hdr[4], total_sym = hdr[5];
    uint32_t W = (uint32_t)W64;
    double B = (double)n_bytes;
    double rho = D_bytes / B;
    double eps_prior = c_prior / (double)V_prior;
    init_tabs(rho, c_prior, eps_prior);
    fprintf(stderr, "Loaded AIC: B=%.3fGB W=%u E=%llu V_cap=%d V_prior=%d D=%.3e mode_bpe=%d b0=%.3g a0=%.3g stop=%d\n",
            B / 1e9, W, (unsigned long long)E, V, V_prior, D_bytes, mode_bpe, b0_bits, alpha0, stop_on_pos);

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
    if (!raw_bg || !pair_k) { fprintf(stderr, "OOM matrices\n"); return 1; }
    int64_t *uni = (int64_t *)calloc((size_t)V, sizeof(int64_t));
    int64_t *out_deg = (int64_t *)calloc((size_t)V, sizeof(int64_t));
    int64_t *in_deg = (int64_t *)calloc((size_t)V, sizeof(int64_t));
    VecMap vm;
    vm_init(&vm, V > 8192 ? (1u << 22) : (1u << 21));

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
    }
    for (uint32_t w = 0; w < W; w++) {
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

    int n_merges = V - n_base;
    int refresh_every = V > 8192 ? 150 : 100;
    int verify_top = 16;

    int max_t = omp_get_max_threads();
    int64_t *t_cnt_z = (int64_t *)calloc((size_t)max_t * (size_t)V, sizeof(int64_t));
    int64_t *t_cnt_x = (int64_t *)calloc((size_t)max_t * (size_t)V, sizeof(int64_t));
    uint16_t *t_seen_z = (uint16_t *)malloc((size_t)max_t * (size_t)V * sizeof(uint16_t));
    uint16_t *t_seen_x = (uint16_t *)malloc((size_t)max_t * (size_t)V * sizeof(uint16_t));

    uint32_t cands_cap = 1u << 20;
    Cand *cands = (Cand *)malloc((size_t)cands_cap * sizeof(Cand));
    Cand *cands_fast = (Cand *)malloc((size_t)cands_cap * sizeof(Cand));
    double *scores_buf = (double *)malloc((size_t)cands_cap * sizeof(double));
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

    int first_pos_step = -1;
    int done_merges = 0;
    double t_start = omp_get_wtime();

    for (int step = 0; step < n_merges; step++) {
        int v_cur = n_base + step;
        int full_refresh = (step == 0 || (step % refresh_every) == 0);
        int best_a = -1, best_b = -1;
        int64_t best_k = 0;
        double best_delta = 1e300;
        double m_tilde = (double)(RHO_LD * (long double)M);
        double p0_m = (m_tilde > 1e4) ? (1.0 / (24.0 * m_tilde) * (double)INV_LN2_LD) : (double)phi0_val_ld(M);

        for (int recheck = 0; recheck < 2; recheck++) {
            uint32_t w_act = 0;
            for (uint32_t u = 0; u < vm.n_active; u++) {
                uint32_t h = vm.active[u];
                VecSlot *sl = &vm.slots[h];
                int a = (int)(sl->key >> 16);
                int b = (int)(sl->key & 0xFFFFu);
                if (pair_k[(size_t)a * (size_t)V + (size_t)b] < 2) {
                    sl->vec.in_active = 0;
                    continue;
                }
                vm.active[w_act++] = h;
            }
            vm.n_active = w_act;
            if (w_act == 0) { best_a = -1; break; }

            if (w_act > cands_cap) {
                while (w_act > cands_cap) cands_cap <<= 1;
                cands = (Cand *)realloc(cands, (size_t)cands_cap * sizeof(Cand));
                cands_fast = (Cand *)realloc(cands_fast, (size_t)cands_cap * sizeof(Cand));
                scores_buf = (double *)realloc(scores_buf, (size_t)cands_cap * sizeof(double));
            }

            int use_fast = (recheck == 0 && step > 0 && prev_best < 0.0);
            double cutoff = prev_best * 0.4;

            #pragma omp parallel for schedule(static)
            for (uint32_t u = 0; u < w_act; u++) {
                uint32_t h = vm.active[u];
                VecSlot *sl = &vm.slots[h];
                int a = (int)(sl->key >> 16);
                int b = (int)(sl->key & 0xFFFFu);
                int64_t k = pair_k[(size_t)a * (size_t)V + (size_t)b];
                if (full_refresh || dirty_a[a] || dirty_b[b]) sl->vec.dirty = 1;
                int64_t raw_ab = raw_bg[(size_t)a * (size_t)V + (size_t)b];
                double lb = lower_bound_delta(a, b, k, raw_ab, out_deg, uni, m_tilde, p0_m, D_bytes, mode_bpe, b0_bits, alpha0);
                double sc = sl->vec.dirty ? lb : sl->vec.cached_delta;
                if (!sl->vec.dirty && lb > sc) sc = lb;
                scores_buf[u] = sc;
            }

            uint32_t nc_fast = 0;
            for (uint32_t u = 0; u < w_act; u++) {
                double sc = scores_buf[u];
                uint32_t h = vm.active[u];
                cands[u] = (Cand){h, sc};
                if (use_fast && sc <= cutoff) cands_fast[nc_fast++] = (Cand){h, sc};
            }
            memset(dirty_a, 0, (size_t)v_cur);
            memset(dirty_b, 0, (size_t)v_cur);

            int verified = 0;
            for (int attempt = 0; attempt < 2; attempt++) {
                int fast_try = (attempt == 0 && use_fast && nc_fast >= 64);
                Cand *arr = fast_try ? cands_fast : cands;
                uint32_t n_arr = fast_try ? nc_fast : w_act;
                if (attempt == 0 && !fast_try) attempt = 1;
                qsort(arr, n_arr, sizeof(Cand), cmp_cand);

                best_a = -1; best_b = -1; best_k = 0; best_delta = 1e300; verified = 0;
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
                            raw_bg, pair_k, out_deg, uni, m_tilde, p0_m, D_bytes, mode_bpe, b0_bits, alpha0,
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
                if (!fast_try) break;
                if (best_a >= 0 && best_delta <= cutoff) break;
            }

            if (stop_on_pos && best_a >= 0 && best_delta >= 0.0 && !full_refresh) {
                full_refresh = 1;
                continue;
            }
            break;
        }

        if (best_a < 0) break;
        if (first_pos_step < 0 && best_delta >= 0.0) first_pos_step = step;
        if (stop_on_pos && best_delta >= 0.0) {
            fprintf(stderr, "STOP at step %d (V*=%d) elapsed=%.1fs best_k=%lld best_delta=%.4e\n",
                    step, v_cur, omp_get_wtime() - t_start, (long long)best_k, best_delta);
            break;
        }
        prev_best = best_delta;
        fprintf(of, "%d\t%d\t%lld\t%.12g\n", best_a, best_b, (long long)best_k, best_delta);
        done_merges++;

        cls[v_cur] = (cls[best_a] == CLS_SPACE) ? cls[best_b] : cls[best_a];
        lead_sp[v_cur] = (cls[best_a] == CLS_SPACE || lead_sp[best_a]) ? 1 : 0;
        ps_add_concat(&ps, v_cur, best_a, best_b);

        dirty_a[best_a] = 1; dirty_b[best_a] = 1;
        dirty_a[best_b] = 1; dirty_b[best_b] = 1;
        dirty_a[v_cur] = 1;  dirty_b[v_cur] = 1;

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
                    raw_bg[(size_t)pa * (size_t)V + (size_t)pb] -= cw;
                    out_deg[pa] -= cw;
                    in_deg[pb] -= cw;
                    row_chg[pa] += cw;
                    col_chg[pb] += cw;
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
                    raw_bg[(size_t)pa * (size_t)V + (size_t)pb] += cw;
                    out_deg[pa] += cw;
                    in_deg[pb] += cw;
                    row_chg[pa] += cw;
                    col_chg[pb] += cw;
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
                raw_bg[(size_t)olu * (size_t)V + (size_t)ofv] -= ec;
                out_deg[olu] -= ec; in_deg[ofv] -= ec;
                row_chg[olu] += ec; col_chg[ofv] += ec;
                raw_bg[(size_t)nlu * (size_t)V + (size_t)nfv] += ec;
                out_deg[nlu] += ec; in_deg[nfv] += ec;
                row_chg[nlu] += ec; col_chg[nfv] += ec;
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
                raw_bg[(size_t)lu * (size_t)V + (size_t)ofv] -= ec;
                out_deg[lu] -= ec; in_deg[ofv] -= ec;
                row_chg[lu] += ec; col_chg[ofv] += ec;
                raw_bg[(size_t)lu * (size_t)V + (size_t)nfv] += ec;
                out_deg[lu] += ec; in_deg[nfv] += ec;
                row_chg[lu] += ec; col_chg[nfv] += ec;
            }
        }
        for (uint32_t qi = 0; qi < n_end_chg; qi++) end_chg[chg_end_list[qi]] = 0;
        for (uint32_t qi = 0; qi < n_start_chg; qi++) start_chg[chg_start_list[qi]] = 0;

        for (int t = 0; t <= v_cur; t++) {
            if (row_chg[t] > 0) {
                if (row_chg[t] * 50 >= out_deg[t]) {
                    dirty_b[t] = 1;
                    if (alpha0 != 0.0) dirty_a[t] = 1;
                }
                row_chg[t] = 0;
            }
            if (col_chg[t] > 0) {
                if (col_chg[t] * 50 >= in_deg[t]) {
                    dirty_a[t] = 1;
                    if (alpha0 != 0.0) dirty_b[t] = 1;
                }
                col_chg[t] = 0;
            }
        }

        if (((step + 1) % (V > 8192 ? 1000 : 500)) == 0 || step == n_merges - 1) {
            fprintf(stderr, "step %4d/%d elapsed=%.1fs k=%lld score=%.4e active=%u\n",
                    step + 1, n_merges, omp_get_wtime() - t_start, (long long)best_k, best_delta, vm.n_active);
        }
    }

    fclose(of);
    fprintf(stderr, "DONE in %.1fs merges=%d first_pos_step=%d (V*=%d) -> %s\n",
            omp_get_wtime() - t_start, done_merges, first_pos_step,
            n_base + done_merges, out_path);
    return 0;
}
