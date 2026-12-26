/* Exact brute-force index: compares the query against every stored vector.
 * This is the ground-truth baseline that HNSW recall is measured against. */
#include <stdlib.h>
#include <string.h>
#include "vs.h"

struct vs_flat {
    int dim;
    vs_metric metric;
    size_t n, cap;
    float *data;        /* n * dim floats, row-major */
};

vs_flat *vs_flat_create(int dim, vs_metric metric) {
    if (dim <= 0) return NULL;
    vs_flat *idx = calloc(1, sizeof *idx);
    if (!idx) return NULL;
    idx->dim = dim;
    idx->metric = metric;
    return idx;
}

void vs_flat_free(vs_flat *idx) {
    if (!idx) return;
    free(idx->data);
    free(idx);
}

static int reserve(vs_flat *idx, size_t need) {
    if (need <= idx->cap) return 0;
    size_t cap = idx->cap ? idx->cap : 1024;
    while (cap < need) cap *= 2;
    float *p = realloc(idx->data, cap * (size_t)idx->dim * sizeof(float));
    if (!p) return -1;
    idx->data = p;
    idx->cap = cap;
    return 0;
}

int vs_flat_add(vs_flat *idx, const float *vecs, size_t n) {
    if (!idx || (!vecs && n)) return -1;
    if (reserve(idx, idx->n + n)) return -1;
    float *dst = idx->data + idx->n * (size_t)idx->dim;
    memcpy(dst, vecs, n * (size_t)idx->dim * sizeof(float));
    if (idx->metric == VS_COSINE)
        for (size_t i = 0; i < n; i++) vs_normalize(dst + i * idx->dim, idx->dim);
    idx->n += n;
    return 0;
}

size_t vs_flat_size(const vs_flat *idx) { return idx ? idx->n : 0; }

int vs_flat_search(const vs_flat *idx, const float *query, int k, vs_result *out) {
    if (!idx || !query || !out || k <= 0) return -1;
    const int dim = idx->dim;
    const float *q = query;
    float *qn = NULL;

    if (idx->metric == VS_COSINE) {
        qn = malloc(sizeof(float) * dim);
        if (!qn) return -1;
        memcpy(qn, query, sizeof(float) * dim);
        vs_normalize(qn, dim);
        q = qn;
    }

    vs_topk h;
    if (vs_topk_init(&h, k)) { free(qn); return -1; }

    for (size_t i = 0; i < idx->n; i++) {
        const float *v = idx->data + i * (size_t)dim;
        float d = (idx->metric == VS_COSINE) ? 1.0f - vs_dot(q, v, dim)
                                             : vs_l2sq(q, v, dim);
        vs_topk_push(&h, (int64_t)i, d);
    }

    int got = vs_topk_drain(&h, out);
    vs_topk_free(&h);
    free(qn);
    return got;
}