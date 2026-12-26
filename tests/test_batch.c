/* Batch search on several threads must return exactly what single searches return. */
#include <stdio.h>
#include <stdlib.h>
#include "vs.h"

static int failures = 0;

static void check(int ok, const char *name) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) failures++;
}

static float frand(void) { return (float)rand() / RAND_MAX * 2.0f - 1.0f; }

/* 1 if every result id matches between a and b. */
static int same(const vs_result *a, const vs_result *b, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (a[i].id != b[i].id) return 0;
    return 1;
}

int main(void) {
    const int dim = 32, n = 5000, k = 10, ef = 64;
    const size_t nq = 333;                    /* not a multiple of the 16-query block */
    srand(11);
    float *data = malloc(sizeof(float) * (size_t)n * dim);
    float *qs = malloc(sizeof(float) * nq * dim);
    for (int i = 0; i < n * dim; i++) data[i] = frand();
    for (size_t i = 0; i < nq * dim; i++) qs[i] = frand();

    vs_hnsw *h = vs_hnsw_create(dim, VS_L2, 16, 100, 7);
    for (int i = 0; i < n; i++) vs_hnsw_add(h, data + (size_t)i * dim);

    vs_result *single = malloc(sizeof(vs_result) * nq * k);
    vs_result *batch = malloc(sizeof(vs_result) * nq * k);
    vs_scratch *s = vs_scratch_create();
    int all_ok = 1;
    for (size_t q = 0; q < nq; q++)
        if (vs_hnsw_search_scratch(h, qs + q * dim, k, ef, single + q * k, s) != k) all_ok = 0;
    check(all_ok, "single searches with a reused scratch");

    vs_result plain[10];
    vs_hnsw_search(h, qs, k, ef, plain);
    check(same(plain, single, k), "scratch search matches plain search");

    int threads[] = {1, 2, 4, 0};             /* 0 = one thread per core */
    for (int t = 0; t < 4; t++) {
        check(vs_hnsw_search_batch(h, qs, nq, k, ef, batch, threads[t]) == 0, "batch returns 0");
        char name[64];
        snprintf(name, sizeof name, "batch with %d thread(s) matches single", threads[t]);
        check(same(single, batch, nq * k), name);
    }

    /* Fewer stored vectors than k: missing slots are marked with id -1. */
    vs_hnsw *tiny = vs_hnsw_create(dim, VS_L2, 16, 100, 7);
    vs_hnsw_add(tiny, data);
    vs_hnsw_add(tiny, data + dim);
    vs_hnsw_add(tiny, data + 2 * dim);
    vs_hnsw_search_batch(tiny, qs, 2, k, ef, batch, 2);
    check(batch[2].id >= 0 && batch[3].id == -1 && batch[k + 3].id == -1, "missing results get id -1");
    vs_hnsw_free(tiny);

    vs_scratch_free(s);
    vs_hnsw_free(h);
    free(single); free(batch); free(data); free(qs);
    if (failures) { printf("%d failure(s)\n", failures); return 1; }
    printf("all batch tests passed\n");
    return 0;
}
