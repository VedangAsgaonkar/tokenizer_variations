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

static double G_TAB[TAB_LIM];
static long double RHO_LD;
static long double C_PRIOR_LD;
static long double EPS_PRIOR_LD;
static long double LG_C_LD;
static long double LG_EPS_LD;
static const long double INV_LN2_LD = 1.4426950408889634073599246810018921L;

static inline long double f_val_ld(int64_t n) {
    if (n <= 0) return 0.0L;
    long double x = RHO_LD * (long double)n;
    return (lgammal(x + C_PRIOR_LD) - LG_C_LD) * INV_LN2_LD;
}

static inline long double g_val_ld(int64_t n) {
    if (n <= 0) return 0.0L;
    long double x = RHO_LD * (long double)n;
    return (lgammal(x + EPS_PRIOR_LD) - LG_EPS_LD) * INV_LN2_LD;
}

static void init_tabs(double rho, double c_prior, double eps_prior) {
    RHO_LD = (long double)rho;
    C_PRIOR_LD = (long double)c_prior;
    EPS_PRIOR_LD = (long double)eps_prior;
    LG_C_LD = lgammal(C_PRIOR_LD);
    LG_EPS_LD = lgammal(EPS_PRIOR_LD);
    G_TAB[0] = 0.0;
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < TAB_LIM; i++) {
        G_TAB[i] = (double)g_val_ld((int64_t)i);
    }
}

static inline double g_val(int64_t n) {
    if (n <= 0) return 0.0;
    if (n < TAB_LIM) return G_TAB[n];
    return (double)g_val_ld(n);
}

static inline double g_diff(int64_t a, int64_t b) {
    if (a < TAB_LIM && b < TAB_LIM) return G_TAB[a] - G_TAB[b];
    return (double)(g_val_ld(a) - g_val_ld(b));
}

static inline double delta_j0(
    int a, int b, int64_t k, const int64_t *uni, int64_t M,
    long double fM_ld, double D_bytes
) {
    if (k < 2) return 1e300;
    double dfM = (double)(f_val_ld(M - k) - fM_ld);
    int64_t na = uni[a];
    if (a != b) {
        int64_t nb = uni[b];
        int64_t na_rem = na > k ? (na - k) : 0;
        int64_t nb_rem = nb > k ? (nb - k) : 0;
        double d = dfM - g_diff(na_rem, na) - g_diff(nb_rem, nb) - g_val(k);
        return d / D_bytes;
    } else {
        int64_t k2 = 2 * k;
        int64_t na_rem = na > k2 ? (na - k2) : 0;
        double d = dfM - g_diff(na_rem, na) - g_val(k);
        return d / D_bytes;
    }
}

typedef struct {
    uint32_t *data;
    uint32_t len;
    uint32_t cap;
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
        sl->vec.in_active = 1;
        vm->used++;
        if (vm->n_active == vm->active_cap) {
            vm->active_cap <<= 1;
            vm->active = (uint32_t *)realloc(vm->active, vm->active_cap * sizeof(uint32_t));
        }
        vm->active[vm->n_active++] = h;
    } else if (!sl->vec.in_active) {
        sl->vec.in_active = 1;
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

static int encode_utf8(uint32_t cp, uint8_t *out) {
    if (cp < 0x80) { out[0] = (uint8_t)cp; return 1; }
    if (cp < 0x800) { out[0] = (uint8_t)(0xC0 | (cp >> 6)); out[1] = (uint8_t)(0x80 | (cp & 0x3F)); return 2; }
    out[0] = (uint8_t)(0xE0 | (cp >> 12));
    out[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
    out[2] = (uint8_t)(0x80 | (cp & 0x3F));
    return 3;
}

int main(int argc, char **argv) {
    if (argc < 9) {
        fprintf(stderr, "usage: %s <graph.bin> <base_spec.txt> <out_merges.tsv> <vocab> <D_bytes> <c_prior> <stop_on_pos> <threads>\n", argv[0]);
        return 1;
    }
    const char *graph_path = argv[1];
    const char *base_path = argv[2];
    const char *out_path = argv[3];
    int V = atoi(argv[4]);
    double D_bytes = atof(argv[5]);
    double c_prior = atof(argv[6]);
    int stop_on_pos = atoi(argv[7]);
    int n_threads = atoi(argv[8]);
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
    uint64_t n_docs = hdr[1], n_bytes = hdr[2], W64 = hdr[3], total_sym = hdr[5];
    uint32_t W = (uint32_t)W64;
    double B = (double)n_bytes;
    double rho = D_bytes / B;
    double eps_prior = c_prior / (double)V;
    init_tabs(rho, c_prior, eps_prior);
    fprintf(stderr, "Loaded J0: docs=%llu B=%.3fGB W=%u n_base=%d V=%d D=%.3e rho=%.4e c=%.3g eps=%.3e stop=%d\n",
            (unsigned long long)n_docs, B / 1e9, W, n_base, V, D_bytes, rho, c_prior, eps_prior, stop_on_pos);

    uint64_t *w_cnt = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    uint16_t *clen = (uint16_t *)malloc((size_t)W * sizeof(uint16_t));
    uint16_t *csym = (uint16_t *)malloc((size_t)total_sym * sizeof(uint16_t));
    if (fread(w_cnt, sizeof(uint64_t), W, gf) != W ||
        fread(clen, sizeof(uint16_t), W, gf) != W ||
        fread(csym, sizeof(uint16_t), total_sym, gf) != total_sym) {
        fprintf(stderr, "Short read chunks\n"); return 1;
    }
    fclose(gf);

    uint64_t *coff = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    uint64_t pos = 0;
    for (uint32_t w = 0; w < W; w++) {
        coff[w] = pos;
        pos += clen[w];
    }

    size_t mat_n = (size_t)V * (size_t)V;
    int64_t *pair_k = (int64_t *)calloc(mat_n, sizeof(int64_t));
    int64_t *uni = (int64_t *)calloc((size_t)V, sizeof(int64_t));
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

    int n_merges = V - n_base;
    int max_t = omp_get_max_threads();
    double *t_best_d = (double *)malloc((size_t)max_t * sizeof(double));
    int *t_best_a = (int *)malloc((size_t)max_t * sizeof(int));
    int *t_best_b = (int *)malloc((size_t)max_t * sizeof(int));
    int64_t *t_best_k = (int64_t *)malloc((size_t)max_t * sizeof(int64_t));

    FILE *of = fopen(out_path, "w");
    if (!of) { perror("open out_merges"); return 1; }

    int first_pos_step = -1;
    int done_merges = 0;
    double t_start = omp_get_wtime();

    for (int step = 0; step < n_merges; step++) {
        int v_cur = n_base + step;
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
        if (w_act == 0) break;

        long double fM_ld = f_val_ld(M);
        for (int t = 0; t < max_t; t++) {
            t_best_d[t] = 1e300;
            t_best_a[t] = -1;
            t_best_b[t] = -1;
            t_best_k[t] = 0;
        }

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            double ld_best = 1e300;
            int la_best = -1, lb_best = -1;
            int64_t lk_best = 0;
            #pragma omp for schedule(static)
            for (uint32_t u = 0; u < w_act; u++) {
                uint32_t h = vm.active[u];
                uint32_t key = vm.slots[h].key;
                int a = (int)(key >> 16);
                int b = (int)(key & 0xFFFFu);
                int64_t k = pair_k[(size_t)a * (size_t)V + (size_t)b];
                if (k < 2) continue;
                double d = delta_j0(a, b, k, uni, M, fM_ld, D_bytes);
                if (d < ld_best) {
                    if (!ps_exists_concat(&ps, a, b)) {
                        ld_best = d;
                        la_best = a;
                        lb_best = b;
                        lk_best = k;
                    }
                }
            }
            t_best_d[tid] = ld_best;
            t_best_a[tid] = la_best;
            t_best_b[tid] = lb_best;
            t_best_k[tid] = lk_best;
        }

        double best_delta = 1e300;
        int best_a = -1, best_b = -1;
        int64_t best_k = 0;
        for (int t = 0; t < max_t; t++) {
            if (t_best_a[t] >= 0 && t_best_d[t] < best_delta) {
                best_delta = t_best_d[t];
                best_a = t_best_a[t];
                best_b = t_best_b[t];
                best_k = t_best_k[t];
            }
        }

        if (best_a < 0) break;
        if (first_pos_step < 0 && best_delta >= 0.0) first_pos_step = step;
        if (stop_on_pos && best_delta >= 0.0) {
            fprintf(stderr, "STOP at step %d (V*=%d) elapsed=%.1fs best_k=%lld best_delta=%.4e\n",
                    step, v_cur, omp_get_wtime() - t_start, (long long)best_k, best_delta);
            break;
        }
        fprintf(of, "%d\t%d\t%lld\t%.12g\n", best_a, best_b, (long long)best_k, best_delta);
        done_merges++;

        cls[v_cur] = (cls[best_a] == CLS_SPACE) ? cls[best_b] : cls[best_a];
        lead_sp[v_cur] = (cls[best_a] == CLS_SPACE || lead_sp[best_a]) ? 1 : 0;
        ps_add_concat(&ps, v_cur, best_a, best_b);

        uint32_t h_ab = vm_find(&vm, ((uint32_t)best_a << 16) | (uint32_t)best_b);
        uint32_t n_w = vm.slots[h_ab].vec.len;
        uint32_t *w_list = (uint32_t *)malloc((size_t)n_w * sizeof(uint32_t));
        memcpy(w_list, vm.slots[h_ab].vec.data, (size_t)n_w * sizeof(uint32_t));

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
            int prev_same_used = 0;
            M -= cw * (int64_t)L;
            for (uint16_t i = 0; i < L; i++) {
                uni[s[i]] -= cw;
                if (i > 0) {
                    uint16_t pa = s[i - 1], pb = s[i];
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

            prev_same_used = 0;
            M += cw * (int64_t)nw;
            for (uint16_t i = 0; i < nw; i++) {
                uni[s[i]] += cw;
                if (i > 0) {
                    uint16_t pa = s[i - 1], pb = s[i];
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
        }
        free(w_list);

        if (((step + 1) % 500) == 0 || step == n_merges - 1) {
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
