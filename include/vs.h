/* vs.h - public API for vecsearch, small vector search engine. */
#ifndef VS_H
#define VS_H

#include <stddef.h>
#include <stdint.h>

//for distance .c
float vs_l2sq(const float *a, const float *b, int dim); //this is the squared euclidean distance
float vs_dot(const float *a, const float *b, int dim); //this is the dot produict
void vs_normalize(float *v, int dim); //scale v to length 1, in its place
/* Scalar reference versions (the plain loops); vs_l2sq/vs_dot use SIMD when available. */
float vs_l2sq_scalar(const float *a, const float *b, int dim);
float vs_dot_scalar(const float *a, const float *b, int dim);
const char *vs_simd_name(void);   /* "AVX2+FMA", "NEON" or "scalar" */

//bounded for top-k heap
typedef struct{
    int64_t id; /*id of the stored vector*/
    float dist; /*distance to the query(question), smaller means closer*/
} vs_result;

typedef struct {
    vs_result *items; /* max-heap on distamce: items[0] is te worst kept*/
    int size, cap;
} vs_topk;

int vs_topk_init(vs_topk *h, int k);
void vs_topk_free(vs_topk *h);
void vs_topk_push(vs_topk *h, int64_t id, float dist);
/*this sorts ascending by dist into out, returns count, emptier heap*/
int vs_topk_drain(vs_topk *h, vs_result *out);

typedef enum {
    VS_L2 = 0,
    VS_COSINE = 1
} vs_metric;

typedef struct vs_flat vs_flat;
vs_flat *vs_flat_create(int dim, vs_metric metric);
void vs_flat_free(vs_flat *idx);
//adds n vectors laid out row-major, returns 0 on success

int vs_flat_add(vs_flat *idx, const float *vecs, size_t n);
size_t vs_flat_size(const vs_flat *idx);
int vs_flat_search(const vs_flat *idx, const float *query, int k, vs_result *out);



float *vs_read_fvecs(const char *path, size_t *n, int *dim);
int32_t *vs_read_ivecs(const char *path, size_t *n, int *dim);


/* ---------- visited set for graph search (visited.c) ---------- */
typedef struct {
    uint32_t *tag;   /* node i is visited when tag[i] == cur */
    uint32_t cur;
    size_t cap;
} vs_visited;

int  vs_visited_grow(vs_visited *v, size_t cap);   /* make room for ids < cap; 0 on success */
void vs_visited_free(vs_visited *v);
void vs_visited_reset(vs_visited *v);              /* forget all marks in O(1) */
int  vs_visited_test_and_set(vs_visited *v, int64_t id);  /* 1 if already visited */

/* ---------- HNSW approximate index (hnsw.c) ---------- */
typedef struct vs_hnsw vs_hnsw;   /* opaque: fields live in hnsw.c only */

/* M = links per node on upper levels (2*M on level 0); ef_construction = build-time beam width. */
vs_hnsw *vs_hnsw_create(int dim, vs_metric metric, int M, int ef_construction, uint64_t seed);
void     vs_hnsw_free(vs_hnsw *h);
int64_t  vs_hnsw_add(vs_hnsw *h, const float *vec);      /* returns the new id, -1 on error */
/* Writes up to k results, closest first. ef = search beam width (raised to k if smaller). */
int      vs_hnsw_search(const vs_hnsw *h, const float *query, int k, int ef, vs_result *out);
size_t   vs_hnsw_size(const vs_hnsw *h);
/* Random level for a new node: floor(-ln(U) * mL), U uniform in (0, 1]. */
int      vs_random_level(uint64_t *state, double mL);
/* Checks graph invariants; returns 0 if the graph is valid, a negative code otherwise. */
int      vs_hnsw_check(const vs_hnsw *h);

/* ---------- per-thread search scratch and batch search (Day 3) ---------- */
typedef struct vs_scratch vs_scratch;   /* visited set + heaps one search needs; one per thread */

vs_scratch *vs_scratch_create(void);
void        vs_scratch_free(vs_scratch *s);
/* Same as vs_hnsw_search, but reuses the buffers in s instead of allocating new ones. */
int vs_hnsw_search_scratch(const vs_hnsw *h, const float *query, int k, int ef,
                           vs_result *out, vs_scratch *s);
/* Searches nq queries (row-major) on n_threads threads (0 = all cores). out holds nq * k
 * results; slots past the number found get id -1. Returns 0 on success, -1 on error. */
int vs_hnsw_search_batch(const vs_hnsw *h, const float *queries, size_t nq, int k, int ef,
                         vs_result *out, int n_threads);

/* ---------- persistence (persist.c, Day 4) ---------- */
/* Writes the index to path (via path.tmp + rename, so a crash never leaves a half file).
 * Returns 0 on success. */
int      vs_hnsw_save(const vs_hnsw *h, const char *path);
/* Opens a saved index with mmap: instant, and pages load from disk only when searched.
 * The loaded index is read-only (vs_hnsw_add returns -1). Returns NULL if the file is
 * missing, truncated or corrupt. */
vs_hnsw *vs_hnsw_load(const char *path);

/* ---------- helpers for language bindings (Day 4) ---------- */
int       vs_hnsw_dim(const vs_hnsw *h);
vs_metric vs_hnsw_metric(const vs_hnsw *h);
int       vs_hnsw_is_readonly(const vs_hnsw *h);
/* Adds n vectors; writes their ids to ids_out (may be NULL). Returns 0 on success. */
int vs_hnsw_add_batch(vs_hnsw *h, const float *vecs, size_t n, int64_t *ids_out);
/* Like vs_hnsw_search_batch, but ids and distances go to two separate nq * k arrays. */
int vs_hnsw_search_batch_ids(const vs_hnsw *h, const float *queries, size_t nq, int k, int ef,
                             int64_t *ids_out, float *dists_out, int n_threads);

/* ---------- deletes and filters (Day 5) ---------- */
/* Marks id deleted: it stays in the graph (so search can pass through it) but is never
 * returned. Returns 0 on success (also if already deleted), -1 for a bad id or read-only index. */
int    vs_hnsw_delete(vs_hnsw *h, int64_t id);
int    vs_hnsw_is_deleted(const vs_hnsw *h, int64_t id);
size_t vs_hnsw_deleted_count(const vs_hnsw *h);
/* Search that only returns ids whose bit is set in `allow` (allow_words 64-bit words; ids
 * beyond it are not allowed). allow = NULL means no filter. Very selective filters (under 2%
 * of nodes) switch to an exact scan of the allowed ids. */
int vs_hnsw_search_filtered(const vs_hnsw *h, const float *query, int k, int ef,
                            const uint64_t *allow, size_t allow_words,
                            vs_result *out, vs_scratch *s);
/* Same, writing ids and distances to two arrays of k (missing results: id -1). Returns found. */
int vs_hnsw_search_filtered_ids(const vs_hnsw *h, const float *query, int k, int ef,
                                const uint64_t *allow, size_t allow_words,
                                int64_t *ids_out, float *dists_out, vs_scratch *s);
/* Loads a saved index into ordinary memory so it accepts adds and deletes (a server needs
 * this). seed picks the random levels of nodes added later. NULL if the file is bad. */
vs_hnsw *vs_hnsw_load_writable(const char *path, uint64_t seed);

#endif
