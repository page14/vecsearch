/* HNSW approximate nearest-neighbor index (Malkov & Yashunin, 2016).
 * Every vector is a graph node; search walks greedily from a sparse top level down to level 0. */
#define _GNU_SOURCE   /* sysconf(), and the writer-preferring rwlock option on Linux */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/mman.h>
#include "hnsw_internal.h"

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

/* Writer-preferring lock: once an add or delete is waiting, new searches queue behind it.
 * glibc's default lets readers keep jumping ahead, so a steady stream of searches would
 * starve writers forever (tests/test_concurrent.c hangs with the default lock). */
void vs_lock_init(pthread_rwlock_t *lock) {
    pthread_rwlockattr_t attr;
    pthread_rwlockattr_init(&attr);
#ifdef __GLIBC__
    pthread_rwlockattr_setkind_np(&attr, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
#endif
    pthread_rwlock_init(lock, &attr);
    pthread_rwlockattr_destroy(&attr);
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
    vs_lock_init(&h->lock);
    h->cands = malloc(sizeof(vs_result) * (size_t)ef_construction);
    if (!h->cands || vs_topk_init(&h->W, ef_construction)) {
        free(h->cands);
        pthread_rwlock_destroy(&h->lock);
        free(h);
        return NULL;
    }
    return h;
}

void vs_hnsw_free(vs_hnsw *h) {
    if (!h) return;
    if (h->mapped) {
        /* Vectors and links live in the mapped file; only the pointer table is ours. */
        munmap(h->map_base, h->map_len);
        free(h->upper);
    } else {
        free(h->deleted);
        for (size_t i = 0; i < h->n; i++) free(h->upper[i]);
        free(h->upper);
        free(h->links0);
        free(h->levels);
        free(h->vectors);
    }
    vs_visited_free(&h->visited);
    free(h->cand.items);
    vs_topk_free(&h->W);
    free(h->cands);
    pthread_rwlock_destroy(&h->lock);
    free(h);
}

/* The lock is part of the index's bookkeeping, not its contents, so const functions may take it. */
#define RDLOCK(h) pthread_rwlock_rdlock((pthread_rwlock_t *)&(h)->lock)
#define WRLOCK(h) pthread_rwlock_wrlock((pthread_rwlock_t *)&(h)->lock)
#define UNLOCK(h) pthread_rwlock_unlock((pthread_rwlock_t *)&(h)->lock)

size_t vs_hnsw_size(const vs_hnsw *h) {
    if (!h) return 0;
    RDLOCK(h);
    size_t n = h->n;
    UNLOCK(h);
    return n;
}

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
    uint8_t *del = realloc(h->deleted, cap);
    if (!del) return -1;
    memset(del + h->cap, 0, cap - h->cap);       /* new slots: not deleted */
    h->deleted = del;
    if (vs_visited_grow(&h->visited, cap)) return -1;

    h->cap = cap;
    return 0;
}

/* ---------- search ---------- */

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

/* Filter used by query-time search: NULL means "return any live node". */
typedef struct {
    const uint64_t *allow;    /* bitset: bit i set = node i may be returned */
    size_t words;             /* length of allow in 64-bit words; ids past it are not allowed */
} vs_filter;

/* May node id appear in results? Deleted nodes never; others only if the filter allows them. */
static inline int returnable(const vs_hnsw *h, const vs_filter *f, int64_t id) {
    if (h->deleted[id]) return 0;
    if (!f || !f->allow) return 1;
    size_t w = (size_t)id >> 6;
    return w < f->words && ((f->allow[w] >> (id & 63)) & 1);
}

/* Best-first search on one level (Algorithm 2). `results` must be empty with capacity ef;
 * on return it holds the ef nearest nodes found. `cand` is a reusable candidate heap.
 * With `f` (query time), every node is still explored, so search can pass through deleted
 * or filtered-out nodes, but only returnable ones enter `results`. Insert passes f = NULL
 * and check = 0, so new nodes link to every nearby node, deleted or not.
 * Returns 0, or -1 if out of memory. */
static int search_layer(const vs_hnsw *h, const float *q, int64_t entry, float entry_dist,
                        int level, vs_visited *vis, minheap *cand, vs_topk *results,
                        const vs_filter *f, int check) {
    cand->size = 0;
    vs_visited_reset(vis);
    vs_visited_test_and_set(vis, entry);
    if (mh_push(cand, entry, entry_dist)) return -1;
    if (!check || returnable(h, f, entry)) vs_topk_push(results, entry, entry_dist);

    while (cand->size > 0) {
        vs_result c = mh_pop(cand);
        /* Nearest unexplored node is worse than everything kept: nothing left can help. */
        if (results->size == results->cap && c.dist > results->items[0].dist) break;

        const int32_t *nb = links_of(h, c.id, level);
        int cnt = nb[0];
        if (cnt > 0) __builtin_prefetch(vec_of(h, nb[1]));
        for (int j = 1; j <= cnt; j++) {
            /* Start loading the next neighbor's vector while this one is computed. */
            if (j < cnt) __builtin_prefetch(vec_of(h, nb[j + 1]));
            int64_t e = nb[j];
            if (vs_visited_test_and_set(vis, e)) continue;
            float d = dist(h, q, e);
            if (results->size < results->cap || d < results->items[0].dist) {
                if (mh_push(cand, e, d)) return -1;
                if (!check || returnable(h, f, e))
                    vs_topk_push(results, e, d);  /* evicts the worst when full */
            }
        }
    }
    return 0;
}

/* ---------- neighbor selection (Algorithm 4) ---------- */

/* cands must be sorted by distance to the base, nearest first. Keeps a candidate only if it is
 * closer to the base than to every neighbor already kept, so links spread in different
 * directions. Fills any remaining slots with the nearest skipped candidates. Returns count. */
static int select_neighbors(const vs_hnsw *h, const vs_result *cands, int n_cands, int m,
                            int32_t *out) {
    char stack_used[512];
    char *used = n_cands <= 512 ? stack_used : malloc((size_t)n_cands);
    if (!used) return 0;
    memset(used, 0, (size_t)n_cands);
    int kept = 0;
    for (int i = 0; i < n_cands && kept < m; i++) {
        const float *ci = vec_of(h, cands[i].id);
        int diverse = 1;
        for (int j = 0; j < kept; j++)
            if (dist(h, ci, out[j]) < cands[i].dist) { diverse = 0; break; }
        if (diverse) { out[kept++] = (int32_t)cands[i].id; used[i] = 1; }
    }
    for (int i = 0; i < n_cands && kept < m; i++)        /* keepPrunedConnections */
        if (!used[i]) out[kept++] = (int32_t)cands[i].id;
    if (used != stack_used) free(used);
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
    vs_result c[129];                             /* mmax + 1 fits for M up to 64 */
    vs_result *cp = mmax + 1 <= 129 ? c : malloc(sizeof(vs_result) * (size_t)(mmax + 1));
    if (!cp) return -1;
    const float *bv = vec_of(h, base);
    for (int j = 0; j < mmax; j++) cp[j] = (vs_result){l[1 + j], dist(h, bv, l[1 + j])};
    cp[mmax] = (vs_result){newid, dist(h, bv, newid)};
    qsort(cp, (size_t)mmax + 1, sizeof *cp, cmp_dist);
    l[0] = select_neighbors(h, cp, mmax + 1, mmax, l + 1);
    if (cp != c) free(cp);
    return 0;
}

static int64_t add_locked(vs_hnsw *h, const float *vec) {
    if (h->mapped) return -1;                     /* a loaded (mmap) index is read-only */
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

    int top = L < h->max_level ? L : h->max_level;
    for (int lev = top; lev >= 0; lev--) {
        if (search_layer(h, v, cur, cur_d, lev, &h->visited, &h->cand, &h->W, NULL, 0)) return -1;
        int nc = vs_topk_drain(&h->W, h->cands);  /* nearest first; W is empty again */

        int32_t *mine = links_of(h, id, lev);
        mine[0] = select_neighbors(h, h->cands, nc, h->M, mine + 1);
        for (int j = 1; j <= mine[0]; j++)        /* make every link two-way */
            if (connect(h, mine[j], id, lev)) return -1;

        cur = h->cands[0].id;                     /* start the next level from the nearest */
        cur_d = h->cands[0].dist;
    }

    if (L > h->max_level) {                       /* new tallest node becomes the entry */
        h->entry_point = id;
        h->max_level = L;
    }
    return id;
}

int64_t vs_hnsw_add(vs_hnsw *h, const float *vec) {
    if (!h || !vec) return -1;
    WRLOCK(h);                                    /* waits for running searches to finish */
    int64_t id = add_locked(h, vec);
    UNLOCK(h);
    return id;
}

int vs_hnsw_delete(vs_hnsw *h, int64_t id) {
    if (!h) return -1;
    WRLOCK(h);
    int rc = -1;
    if (!h->mapped && id >= 0 && (size_t)id < h->n) {
        if (!h->deleted[id]) { h->deleted[id] = 1; h->n_deleted++; }
        rc = 0;
    }
    UNLOCK(h);
    return rc;
}

int vs_hnsw_is_deleted(const vs_hnsw *h, int64_t id) {
    if (!h) return 0;
    RDLOCK(h);
    int d = id >= 0 && (size_t)id < h->n && h->deleted[id];
    UNLOCK(h);
    return d;
}

size_t vs_hnsw_deleted_count(const vs_hnsw *h) {
    if (!h) return 0;
    RDLOCK(h);
    size_t c = h->n_deleted;
    UNLOCK(h);
    return c;
}

static int check_locked(const vs_hnsw *h) {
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

int vs_hnsw_check(const vs_hnsw *h) {
    RDLOCK(h);
    int rc = check_locked(h);
    UNLOCK(h);
    return rc;
}

/* ---------- query ---------- */

vs_scratch *vs_scratch_create(void) { return calloc(1, sizeof(vs_scratch)); }

void vs_scratch_free(vs_scratch *s) {
    if (!s) return;
    vs_visited_free(&s->vis);
    free(s->cand.items);
    vs_topk_free(&s->W);
    free(s->all);
    free(s->qn);
    free(s);
}

/* Below this share of allowed nodes, scanning just the allowed ones beats walking the graph,
 * which would wade through mostly filtered-out nodes. 2% is a rule of thumb, not yet tuned. */
#define FILTER_BRUTE_FORCE_SHARE 0.02

static int search_locked(const vs_hnsw *h, const float *query, int k, int ef,
                         const vs_filter *f, vs_result *out, vs_scratch *s) {
    if (h->entry_point < 0) return 0;
    if (ef < k) ef = k;

    /* Size the reusable buffers; after the first query these checks do nothing. */
    if (vs_visited_grow(&s->vis, h->n)) return -1;
    if (s->W.cap != ef) {
        vs_topk_free(&s->W);
        if (vs_topk_init(&s->W, ef)) return -1;
    }
    if (s->all_cap < ef) {
        vs_result *p = realloc(s->all, sizeof(vs_result) * (size_t)ef);
        if (!p) return -1;
        s->all = p;
        s->all_cap = ef;
    }

    const float *q = query;
    if (h->metric == VS_COSINE) {
        if (s->qn_cap < h->dim) {
            float *p = realloc(s->qn, sizeof(float) * (size_t)h->dim);
            if (!p) return -1;
            s->qn = p;
            s->qn_cap = h->dim;
        }
        memcpy(s->qn, query, sizeof(float) * (size_t)h->dim);
        vs_normalize(s->qn, h->dim);
        q = s->qn;
    }

    /* Very selective filter: exact scan over the allowed ids only. */
    if (f && f->allow) {
        size_t words = f->words, need = (h->n + 63) / 64, allowed = 0;
        if (words > need) words = need;
        for (size_t w = 0; w < words; w++) allowed += (size_t)__builtin_popcountll(f->allow[w]);
        if ((double)allowed <= FILTER_BRUTE_FORCE_SHARE * (double)h->n) {
            for (size_t w = 0; w < words; w++) {
                uint64_t bits = f->allow[w];
                while (bits) {
                    int64_t id = (int64_t)(w * 64 + (size_t)__builtin_ctzll(bits));
                    bits &= bits - 1;                 /* clear the lowest set bit */
                    if ((size_t)id < h->n && !h->deleted[id]) vs_topk_push(&s->W, id, dist(h, q, id));
                }
            }
            int nw = vs_topk_drain(&s->W, s->all);
            int got = nw < k ? nw : k;
            memcpy(out, s->all, sizeof(vs_result) * (size_t)got);
            return got;
        }
    }

    int64_t cur = h->entry_point;
    float cur_d = dist(h, q, cur);
    for (int lev = h->max_level; lev > 0; lev--)
        cur = greedy_search(h, q, cur, &cur_d, lev);
    if (search_layer(h, q, cur, cur_d, 0, &s->vis, &s->cand, &s->W, f, 1)) {
        s->W.size = 0;
        return -1;
    }
    int nw = vs_topk_drain(&s->W, s->all);
    int got = nw < k ? nw : k;
    memcpy(out, s->all, sizeof(vs_result) * (size_t)got);
    return got;
}

int vs_hnsw_search_filtered(const vs_hnsw *h, const float *query, int k, int ef,
                            const uint64_t *allow, size_t allow_words,
                            vs_result *out, vs_scratch *s) {
    if (!h || !query || !out || !s || k <= 0) return -1;
    vs_filter f = {allow, allow_words};
    RDLOCK(h);                                    /* many searches may hold this at once */
    int got = search_locked(h, query, k, ef, allow ? &f : NULL, out, s);
    UNLOCK(h);
    return got;
}

int vs_hnsw_search_scratch(const vs_hnsw *h, const float *query, int k, int ef,
                           vs_result *out, vs_scratch *s) {
    return vs_hnsw_search_filtered(h, query, k, ef, NULL, 0, out, s);
}

int vs_hnsw_search(const vs_hnsw *h, const float *query, int k, int ef, vs_result *out) {
    vs_scratch *s = vs_scratch_create();
    if (!s) return -1;
    int got = vs_hnsw_search_scratch(h, query, k, ef, out, s);
    vs_scratch_free(s);
    return got;
}

/* ---------- batch search on several threads ---------- */

typedef struct {
    const vs_hnsw *h;
    const float *queries;
    size_t nq;
    int k, ef;
    vs_result *out;
    atomic_size_t next;        /* next unclaimed query index, shared by all threads */
    atomic_int failed;
} batch_job;

#define BATCH_BLOCK 16         /* queries claimed per grab: few atomics, good balance */

static void *batch_worker(void *arg) {
    batch_job *job = arg;
    vs_scratch *s = vs_scratch_create();
    if (!s) { atomic_store(&job->failed, 1); return NULL; }
    for (;;) {
        size_t start = atomic_fetch_add(&job->next, BATCH_BLOCK);
        if (start >= job->nq) break;
        size_t end = start + BATCH_BLOCK < job->nq ? start + BATCH_BLOCK : job->nq;
        for (size_t q = start; q < end; q++) {
            vs_result *o = job->out + q * (size_t)job->k;
            int got = vs_hnsw_search_scratch(job->h, job->queries + q * (size_t)job->h->dim,
                                             job->k, job->ef, o, s);
            if (got < 0) { atomic_store(&job->failed, 1); got = 0; }
            for (int j = got; j < job->k; j++) o[j] = (vs_result){-1, INFINITY};
        }
    }
    vs_scratch_free(s);
    return NULL;
}

int vs_hnsw_search_batch(const vs_hnsw *h, const float *queries, size_t nq, int k, int ef,
                         vs_result *out, int n_threads) {
    if (!h || !queries || !out || k <= 0) return -1;
    if (n_threads <= 0) {
        long cores = sysconf(_SC_NPROCESSORS_ONLN);
        n_threads = cores > 0 ? (int)cores : 1;
    }
    if (n_threads > 256) n_threads = 256;

    batch_job job = {.h = h, .queries = queries, .nq = nq, .k = k, .ef = ef, .out = out};
    atomic_init(&job.next, 0);
    atomic_init(&job.failed, 0);

    if (n_threads == 1) {                         /* no thread overhead for one worker */
        batch_worker(&job);
    } else {
        pthread_t tids[256];
        int started = 0;
        for (; started < n_threads; started++)
            if (pthread_create(&tids[started], NULL, batch_worker, &job)) break;
        if (started == 0) batch_worker(&job);     /* could not start threads: run inline */
        for (int t = 0; t < started; t++) pthread_join(tids[t], NULL);
    }
    return atomic_load(&job.failed) ? -1 : 0;
}

/* ---------- small helpers for bindings (Day 4) ---------- */

int vs_hnsw_dim(const vs_hnsw *h) { return h ? h->dim : 0; }
vs_metric vs_hnsw_metric(const vs_hnsw *h) { return h ? h->metric : VS_L2; }
int vs_hnsw_is_readonly(const vs_hnsw *h) { return h ? h->mapped : 1; }

int vs_hnsw_add_batch(vs_hnsw *h, const float *vecs, size_t n, int64_t *ids_out) {
    if (!h || (!vecs && n)) return -1;
    for (size_t i = 0; i < n; i++) {
        int64_t id = vs_hnsw_add(h, vecs + i * (size_t)h->dim);
        if (id < 0) return -1;
        if (ids_out) ids_out[i] = id;
    }
    return 0;
}

int vs_hnsw_search_batch_ids(const vs_hnsw *h, const float *queries, size_t nq, int k, int ef,
                             int64_t *ids_out, float *dists_out, int n_threads) {
    if (!h || !queries || !ids_out || !dists_out || k <= 0) return -1;
    vs_result *res = malloc(sizeof(vs_result) * nq * (size_t)k);
    if (!res && nq) return -1;
    int rc = vs_hnsw_search_batch(h, queries, nq, k, ef, res, n_threads);
    for (size_t i = 0; i < nq * (size_t)k; i++) {
        ids_out[i] = res[i].id;
        dists_out[i] = res[i].dist;
    }
    free(res);
    return rc;
}

int vs_hnsw_search_filtered_ids(const vs_hnsw *h, const float *query, int k, int ef,
                                const uint64_t *allow, size_t allow_words,
                                int64_t *ids_out, float *dists_out, vs_scratch *s) {
    if (!ids_out || !dists_out || k <= 0) return -1;
    vs_result buf[256];
    vs_result *res = k <= 256 ? buf : malloc(sizeof(vs_result) * (size_t)k);
    if (!res) return -1;
    int got = vs_hnsw_search_filtered(h, query, k, ef, allow, allow_words, res, s);
    for (int j = 0; j < k; j++) {
        ids_out[j] = j < got ? res[j].id : -1;
        dists_out[j] = j < got ? res[j].dist : INFINITY;
    }
    if (res != buf) free(res);
    return got;
}

/* ---------- writable load (Day 5) ---------- */

/* Load a saved index and copy it into ordinary memory, so it accepts adds and deletes.
 * Slower than vs_hnsw_load (it reads the whole file), but a server needs to keep writing. */
vs_hnsw *vs_hnsw_load_writable(const char *path, uint64_t seed) {
    vs_hnsw *g = vs_hnsw_load(path);
    if (!g) return NULL;
    vs_hnsw *h = vs_hnsw_create(g->dim, g->metric, g->M, g->ef_construction,
                                seed ^ (uint64_t)g->n);   /* fresh levels for future adds */
    if (!h || reserve(h, g->n ? g->n : 1)) { vs_hnsw_free(h); vs_hnsw_free(g); return NULL; }
    size_t n = g->n;
    memcpy(h->vectors, g->vectors, n * (size_t)g->dim * sizeof(float));
    memcpy(h->levels, g->levels, n * sizeof(int));
    memcpy(h->links0, g->links0, n * (size_t)(g->M0 + 1) * sizeof(int32_t));
    memcpy(h->deleted, g->deleted, n);
    int ok = 1;
    for (size_t i = 0; i < n; i++) {
        h->upper[i] = NULL;
        if (g->levels[i] > 0) {
            size_t cnt = (size_t)g->levels[i] * (size_t)(g->M + 1);
            h->upper[i] = malloc(cnt * sizeof(int32_t));
            if (!h->upper[i]) { ok = 0; h->n = i; break; }   /* free only what exists */
            memcpy(h->upper[i], g->upper[i], cnt * sizeof(int32_t));
        }
        h->n = i + 1;
    }
    h->entry_point = g->entry_point;
    h->max_level = g->max_level;
    h->n_deleted = g->n_deleted;
    vs_hnsw_free(g);
    if (!ok) { vs_hnsw_free(h); return NULL; }
    return h;
}
