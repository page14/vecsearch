/* HNSW approximate nearest-neighbor index (Malkov & Yashunin, 2016).
 * Every vector is a graph node; search walks greedily from a sparse top level down to level 0. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "vs.h"

struct vs_hnsw {
    int dim;
    vs_metric metric;
    int M, M0, ef_construction;
    double mL;                /* level multiplier: 1 / ln(M) */
    size_t n, cap;
    float *vectors;           /* n * dim floats, row-major */
    int *levels;              /* top level of each node */
    int32_t *links0;          /* level 0: (M0 + 1) ints per node = [count, id, id, ...] */
    int32_t **upper;          /* levels 1..L: L * (M + 1) ints per node, NULL if L == 0 */
    int64_t entry_point;      /* -1 when empty */
    int max_level;
    uint64_t rng;
    vs_visited visited;       /* scratch for insert */
};

/* The only place that knows the link layout: returns [count, id, id, ...]. */
static int32_t *links_of(const vs_hnsw *h, int64_t node, int level) {
    if (level == 0) return h->links0 + node * (h->M0 + 1);
    return h->upper[node] + (size_t)(level - 1) * (h->M + 1);
}

static const float *vec_of(const vs_hnsw *h, int64_t node) {
    return h->vectors + node * (size_t)h->dim;
}

/* Distance from vector q to stored node (vectors are pre-normalized for cosine). */
static float dist(const vs_hnsw *h, const float *q, int64_t node) {
    const float *v = vec_of(h, node);
    return h->metric == VS_COSINE ? 1.0f - vs_dot(q, v, h->dim) : vs_l2sq(q, v, h->dim);
}

/* splitmix64: small, fast, seedable generator, so builds are reproducible. */
static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* Uniform in (0, 1]: never 0, so log() stays finite. */
static double rand_unit(uint64_t *s) {
    return (double)((splitmix64(s) >> 11) + 1) * (1.0 / 9007199254740992.0);   /* 2^53 */
}

int vs_random_level(uint64_t *state, double mL) {
    return (int)floor(-log(rand_unit(state)) * mL);
}

vs_hnsw *vs_hnsw_create(int dim, vs_metric metric, int M, int ef_construction, uint64_t seed) {
    if (dim <= 0 || M < 2 || ef_construction < 1) return NULL;
    vs_hnsw *h = calloc(1, sizeof *h);
    if (!h) return NULL;
    h->dim = dim;
    h->metric = metric;
    h->M = M;
    h->M0 = 2 * M;
    h->ef_construction = ef_construction;
    h->mL = 1.0 / log((double)M);
    h->entry_point = -1;
    h->max_level = -1;
    h->rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    return h;
}

void vs_hnsw_free(vs_hnsw *h) {
    if (!h) return;
    for (size_t i = 0; i < h->n; i++) free(h->upper[i]);
    free(h->upper);
    free(h->links0);
    free(h->levels);
    free(h->vectors);
    vs_visited_free(&h->visited);
    free(h);
}

size_t vs_hnsw_size(const vs_hnsw *h) { return h ? h->n : 0; }

/* Grow every per-node array together so they always have the same capacity. */
static int reserve(vs_hnsw *h, size_t need) {
    if (need <= h->cap) return 0;
    size_t cap = h->cap ? h->cap * 2 : 1024;
    while (cap < need) cap *= 2;

    float *v = realloc(h->vectors, cap * (size_t)h->dim * sizeof(float));
    if (!v) return -1;
    h->vectors = v;
    int *lv = realloc(h->levels, cap * sizeof(int));
    if (!lv) return -1;
    h->levels = lv;
    int32_t *l0 = realloc(h->links0, cap * (size_t)(h->M0 + 1) * sizeof(int32_t));
    if (!l0) return -1;
    h->links0 = l0;
    int32_t **up = realloc(h->upper, cap * sizeof(int32_t *));
    if (!up) return -1;
    h->upper = up;
    if (vs_visited_grow(&h->visited, cap)) return -1;

    h->cap = cap;
    return 0;
}

/* ---------- search ---------- */

/* Growable binary min-heap: candidates to explore, nearest on top. */
typedef struct { vs_result *items; int size, cap; } minheap;

static int mh_push(minheap *m, int64_t id, float d) {
    if (m->size == m->cap) {
        int cap = m->cap ? m->cap * 2 : 64;
        vs_result *p = realloc(m->items, sizeof(vs_result) * (size_t)cap);
        if (!p) return -1;
        m->items = p;
        m->cap = cap;
    }
    int i = m->size++;
    m->items[i] = (vs_result){id, d};
    while (i > 0) {                               /* sift up: parent must be smaller */
        int p = (i - 1) / 2;
        if (m->items[p].dist <= m->items[i].dist) break;
        vs_result t = m->items[p]; m->items[p] = m->items[i]; m->items[i] = t;
        i = p;
    }
    return 0;
}

static vs_result mh_pop(minheap *m) {
    vs_result top = m->items[0];
    m->items[0] = m->items[--m->size];
    int i = 0;
    for (;;) {                                    /* sift down: move the smaller child up */
        int l = 2 * i + 1, r = l + 1, s = i;
        if (l < m->size && m->items[l].dist < m->items[s].dist) s = l;
        if (r < m->size && m->items[r].dist < m->items[s].dist) s = r;
        if (s == i) break;
        vs_result t = m->items[s]; m->items[s] = m->items[i]; m->items[i] = t;
        i = s;
    }
    return top;
}

/* Greedy walk on one level (search_layer with ef = 1): move to any closer neighbor until none is. */
static int64_t greedy_search(const vs_hnsw *h, const float *q, int64_t cur, float *cur_dist, int level) {
    int changed = 1;
    while (changed) {
        changed = 0;
        const int32_t *nb = links_of(h, cur, level);
        for (int j = 1; j <= nb[0]; j++) {
            float d = dist(h, q, nb[j]);
            if (d < *cur_dist) { *cur_dist = d; cur = nb[j]; changed = 1; }
        }
    }
    return cur;
}

/* Best-first search on one level (Algorithm 2). `results` must be empty with capacity ef;
 * on return it holds the ef nearest nodes found. Returns 0, or -1 if out of memory. */
static int search_layer(const vs_hnsw *h, const float *q, int64_t entry, float entry_dist,
                        int level, vs_visited *vis, vs_topk *results) {
    minheap cand = {0};
    vs_visited_reset(vis);
    vs_visited_test_and_set(vis, entry);
    if (mh_push(&cand, entry, entry_dist)) return -1;
    vs_topk_push(results, entry, entry_dist);

    while (cand.size > 0) {
        vs_result c = mh_pop(&cand);
        /* Nearest unexplored node is worse than everything kept: nothing left can help. */
        if (results->size == results->cap && c.dist > results->items[0].dist) break;

        const int32_t *nb = links_of(h, c.id, level);
        for (int j = 1; j <= nb[0]; j++) {
            int64_t e = nb[j];
            if (vs_visited_test_and_set(vis, e)) continue;
            float d = dist(h, q, e);
            if (results->size < results->cap || d < results->items[0].dist) {
                if (mh_push(&cand, e, d)) { free(cand.items); return -1; }
                vs_topk_push(results, e, d);      /* evicts the worst when full */
            }
        }
    }
    free(cand.items);
    return 0;
}

/* ---------- neighbor selection (Algorithm 4) ---------- */

/* cands must be sorted by distance to the base, nearest first. Keeps a candidate only if it is
 * closer to the base than to every neighbor already kept, so links spread in different
 * directions. Fills any remaining slots with the nearest skipped candidates. Returns count. */
static int select_neighbors(const vs_hnsw *h, const vs_result *cands, int n_cands, int m,
                            int32_t *out) {
    int kept = 0;
    char *used = calloc((size_t)n_cands, 1);
    if (!used) return 0;
    for (int i = 0; i < n_cands && kept < m; i++) {
        const float *ci = vec_of(h, cands[i].id);
        int diverse = 1;
        for (int j = 0; j < kept; j++)
            if (dist(h, ci, out[j]) < cands[i].dist) { diverse = 0; break; }
        if (diverse) { out[kept++] = (int32_t)cands[i].id; used[i] = 1; }
    }
    for (int i = 0; i < n_cands && kept < m; i++)        /* keepPrunedConnections */
        if (!used[i]) out[kept++] = (int32_t)cands[i].id;
    free(used);
    return kept;
}

/* ---------- insert (Algorithm 1) ---------- */

static int cmp_dist(const void *a, const void *b) {
    float x = ((const vs_result *)a)->dist, y = ((const vs_result *)b)->dist;
    return (x > y) - (x < y);
}

/* Add a link base -> newid on `level`; if base is full, re-select its best mmax links. */
static int connect(vs_hnsw *h, int64_t base, int64_t newid, int level) {
    int mmax = level == 0 ? h->M0 : h->M;
    int32_t *l = links_of(h, base, level);
    if (l[0] < mmax) {
        l[1 + l[0]] = (int32_t)newid;
        l[0]++;
        return 0;
    }
    vs_result *c = malloc(sizeof(vs_result) * (size_t)(mmax + 1));
    if (!c) return -1;
    const float *bv = vec_of(h, base);
    for (int j = 0; j < mmax; j++) c[j] = (vs_result){l[1 + j], dist(h, bv, l[1 + j])};
    c[mmax] = (vs_result){newid, dist(h, bv, newid)};
    qsort(c, (size_t)mmax + 1, sizeof *c, cmp_dist);
    l[0] = select_neighbors(h, c, mmax + 1, mmax, l + 1);
    free(c);
    return 0;
}

int64_t vs_hnsw_add(vs_hnsw *h, const float *vec) {
    if (!h || !vec) return -1;
    if (reserve(h, h->n + 1)) return -1;

    int64_t id = (int64_t)h->n;
    float *v = h->vectors + id * (size_t)h->dim;
    memcpy(v, vec, sizeof(float) * (size_t)h->dim);
    if (h->metric == VS_COSINE) vs_normalize(v, h->dim);

    int L = vs_random_level(&h->rng, h->mL);
    h->levels[id] = L;
    links_of(h, id, 0)[0] = 0;
    h->upper[id] = NULL;
    if (L > 0) {
        h->upper[id] = calloc((size_t)L * (h->M + 1), sizeof(int32_t));
        if (!h->upper[id]) return -1;
    }
    h->n++;

    if (h->entry_point < 0) {                     /* first node: it is the whole graph */
        h->entry_point = id;
        h->max_level = L;
        return id;
    }

    /* Fast descent through the levels above the new node's top level. */
    int64_t cur = h->entry_point;
    float cur_d = dist(h, v, cur);
    for (int lev = h->max_level; lev > L; lev--)
        cur = greedy_search(h, v, cur, &cur_d, lev);

    vs_topk W;
    if (vs_topk_init(&W, h->ef_construction)) return -1;
    vs_result *cands = malloc(sizeof(vs_result) * (size_t)h->ef_construction);
    if (!cands) { vs_topk_free(&W); return -1; }

    int top = L < h->max_level ? L : h->max_level;
    for (int lev = top; lev >= 0; lev--) {
        if (search_layer(h, v, cur, cur_d, lev, &h->visited, &W)) { id = -1; break; }
        int nc = vs_topk_drain(&W, cands);       /* nearest first; W is empty again */

        int32_t *mine = links_of(h, id, lev);
        mine[0] = select_neighbors(h, cands, nc, h->M, mine + 1);
        for (int j = 1; j <= mine[0]; j++)        /* make every link two-way */
            if (connect(h, mine[j], id, lev)) { id = -1; break; }
        if (id < 0) break;

        cur = cands[0].id;                        /* start the next level from the nearest */
        cur_d = cands[0].dist;
    }
    free(cands);
    vs_topk_free(&W);
    if (id < 0) return -1;

    if (L > h->max_level) {                       /* new tallest node becomes the entry */
        h->entry_point = id;
        h->max_level = L;
    }
    return id;
}

int vs_hnsw_check(const vs_hnsw *h) {
    for (size_t i = 0; i < h->n; i++) {
        for (int lev = 0; lev <= h->levels[i]; lev++) {
            const int32_t *l = links_of(h, (int64_t)i, lev);
            int mmax = lev == 0 ? h->M0 : h->M;
            if (l[0] < 0 || l[0] > mmax) return -1;           /* count out of range */
            if (lev == 0 && h->n > 1 && l[0] == 0) return -2;  /* isolated node */
            for (int a = 1; a <= l[0]; a++) {
                if (l[a] < 0 || (size_t)l[a] >= h->n) return -3;   /* bad id */
                if (l[a] == (int32_t)i) return -4;                  /* self link */
                if (h->levels[l[a]] < lev) return -5;               /* neighbor not on level */
                for (int b = a + 1; b <= l[0]; b++)
                    if (l[a] == l[b]) return -6;                    /* duplicate */
            }
        }
    }
    return 0;
}

/* ---------- query ---------- */

int vs_hnsw_search(const vs_hnsw *h, const float *query, int k, int ef, vs_result *out) {
    if (!h || !query || !out || k <= 0) return -1;
    if (h->entry_point < 0) return 0;
    if (ef < k) ef = k;

    const float *q = query;
    float *qn = NULL;
    if (h->metric == VS_COSINE) {
        qn = malloc(sizeof(float) * (size_t)h->dim);
        if (!qn) return -1;
        memcpy(qn, query, sizeof(float) * (size_t)h->dim);
        vs_normalize(qn, h->dim);
        q = qn;
    }

    /* A visited set per call keeps search const and simple. Day 3 reuses one per thread. */
    vs_visited vis = {0};
    vs_topk W = {0};
    vs_result *all = malloc(sizeof(vs_result) * (size_t)ef);
    int got = -1;
    if (all && vs_visited_grow(&vis, h->n) == 0 && vs_topk_init(&W, ef) == 0) {
        int64_t cur = h->entry_point;
        float cur_d = dist(h, q, cur);
        for (int lev = h->max_level; lev > 0; lev--)
            cur = greedy_search(h, q, cur, &cur_d, lev);
        if (search_layer(h, q, cur, cur_d, 0, &vis, &W) == 0) {
            int nw = vs_topk_drain(&W, all);
            got = nw < k ? nw : k;
            memcpy(out, all, sizeof(vs_result) * (size_t)got);
        }
    }
    vs_topk_free(&W);
    vs_visited_free(&vis);
    free(all);
    free(qn);
    return got;
}
