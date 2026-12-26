/* HNSW tests: graph invariants, and recall against the exact flat index. */
#include <stdio.h>
#include <stdlib.h>
#include "vs.h"

static int failures = 0;

static void check(int ok, const char *name) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) failures++;
}

static float frand(void) { return (float)rand() / RAND_MAX * 2.0f - 1.0f; }

static float *random_vecs(int n, int dim) {
    float *v = malloc(sizeof(float) * (size_t)n * dim);
    for (int i = 0; i < n * dim; i++) v[i] = frand();
    return v;
}

/* Builds an index of n random vectors, then checks its graph. */
static void test_build(vs_metric metric) {
    const int dim = 32, n = 10000;
    float *data = random_vecs(n, dim);
    vs_hnsw *h = vs_hnsw_create(dim, metric, 16, 200, 7);
    int ok = 1;
    for (int i = 0; i < n; i++)
        if (vs_hnsw_add(h, data + (size_t)i * dim) != i) ok = 0;
    check(ok, "add returns ids 0..n-1");
    check(vs_hnsw_size(h) == (size_t)n, "size after adds");
    int rc = vs_hnsw_check(h);
    if (rc) printf("vs_hnsw_check returned %d\n", rc);
    check(rc == 0, "graph invariants hold");
    vs_hnsw_free(h);
    free(data);
}

/* Fraction of the exact top-k (from the flat index) that HNSW also returns. */
static double recall(vs_hnsw *h, vs_flat *f, const float *qs, int nq, int dim, int k, int ef) {
    vs_result got[100], want[100];
    int hits = 0;
    for (int q = 0; q < nq; q++) {
        const float *qv = qs + (size_t)q * dim;
        int ng = vs_hnsw_search(h, qv, k, ef, got);
        vs_flat_search(f, qv, k, want);
        for (int a = 0; a < ng; a++)
            for (int b = 0; b < k; b++)
                if (got[a].id == want[b].id) { hits++; break; }
    }
    return (double)hits / ((double)nq * k);
}

static void test_recall(vs_metric metric) {
    const int dim = 32, n = 10000, nq = 200, k = 10;
    float *data = random_vecs(n, dim), *qs = random_vecs(nq, dim);
    vs_hnsw *h = vs_hnsw_create(dim, metric, 16, 200, 7);
    vs_flat *f = vs_flat_create(dim, metric);
    for (int i = 0; i < n; i++) vs_hnsw_add(h, data + (size_t)i * dim);
    vs_flat_add(f, data, n);

    double r100 = recall(h, f, qs, nq, dim, k, 100);
    double r400 = recall(h, f, qs, nq, dim, k, 400);
    printf("%s recall@10: ef=100 -> %.3f, ef=400 -> %.3f\n",
           metric == VS_L2 ? "L2" : "cosine", r100, r400);
    check(r100 > 0.95, "recall@10 > 0.95 at ef = 100");
    check(r400 >= r100, "raising ef does not lower recall");

    vs_result out[10];
    check(vs_hnsw_search(h, qs, k, 5, out) == k, "ef below k still returns k results");
    for (int j = 1; j < k; j++)
        if (out[j].dist < out[j - 1].dist) { check(0, "results sorted"); break; }

    vs_hnsw_free(h);
    vs_flat_free(f);
    free(data); free(qs);
}

int main(void) {
    vs_hnsw *h = vs_hnsw_create(32, VS_L2, 16, 200, 7);
    check(h != NULL, "create");
    check(vs_hnsw_size(h) == 0, "new index is empty");
    check(vs_hnsw_create(0, VS_L2, 16, 200, 7) == NULL, "dim 0 is rejected");
    check(vs_hnsw_create(32, VS_L2, 1, 200, 7) == NULL, "M < 2 is rejected");
    vs_hnsw_free(h);
    vs_hnsw_free(NULL);                       /* must be safe, like free(NULL) */

    srand(42);
    test_build(VS_L2);
    test_build(VS_COSINE);
    test_recall(VS_L2);
    test_recall(VS_COSINE);

    float zero[32] = {0};
    vs_result none[10];
    vs_hnsw *empty = vs_hnsw_create(32, VS_L2, 16, 200, 7);
    check(vs_hnsw_search(empty, zero, 10, 50, none) == 0, "search on an empty index returns 0");
    vs_hnsw_free(empty);

    if (failures) { printf("%d failure(s)\n", failures); return 1; }
    printf("all hnsw tests passed\n");
    return 0;
}
