/* hnsw_internal.h - the HNSW index's private layout, shared by hnsw.c and persist.c.
 * Nothing outside src/ should include this; the public API is include/vs.h. */
#ifndef VS_HNSW_INTERNAL_H
#define VS_HNSW_INTERNAL_H

#include <pthread.h>
#include "vs.h"

/* Growable binary min-heap: candidates to explore, nearest on top. */
typedef struct { vs_result *items; int size, cap; } minheap;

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
    /* Insert scratch, reused for every add so building does not malloc per node. */
    vs_visited visited;
    minheap cand;
    vs_topk W;
    vs_result *cands;
    /* Deletes (Day 5): a deleted node stays in the graph so search can pass through it,
     * but it is never returned. 1 byte per node. */
    uint8_t *deleted;
    size_t n_deleted;
    /* Many searches at once (read lock), or one add/delete at a time (write lock). */
    pthread_rwlock_t lock;
    /* Set when the index was loaded with mmap (persist.c): arrays point into the file. */
    int mapped;
    void *map_base;
    size_t map_len;
};

/* Buffers one search needs. Each thread owns one, so searches share nothing writable. */
struct vs_scratch {
    vs_visited vis;
    minheap cand;
    vs_topk W;
    vs_result *all;
    int all_cap;
    float *qn;
    int qn_cap;
};

/* Writer-preferring reader-writer lock (hnsw.c). */
void vs_lock_init(pthread_rwlock_t *lock);

#endif
