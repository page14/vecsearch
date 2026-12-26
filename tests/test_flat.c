/* Checks the flat index against a naive "compute every distance, qsort" reference. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "vs.h"

static int failures = 0;

static void check(int ok, const char *name) {
    if (!ok) { printf("FAIL %s\n", name); failures++; }
}

static float frand(void) { return (float)rand() / RAND_MAX * 2.0f - 1.0f; }

static int cmp_res(const void *a, const void *b) {
    float x = ((const vs_result *)a)->dist, y = ((const vs_result *)b)->dist;
    return (x > y) - (x < y);
}

static void test_against_reference(vs_metric metric) {
    const int dim = 32, n = 2000, nq = 50, k = 10;
    float *data = malloc(sizeof(float) * dim * n);
    float *qs = malloc(sizeof(float) * dim * nq);
    for (int i = 0; i < dim * n; i++) data[i] = frand();
    for (int i = 0; i < dim * nq; i++) qs[i] = frand();

    vs_flat *idx = vs_flat_create(dim, metric);
    check(vs_flat_add(idx, data, 1000) == 0, "first add");
    check(vs_flat_add(idx, data + 1000 * dim, 1000) == 0, "second add (forces growth)");
    check(vs_flat_size(idx) == (size_t)n, "size after adds");

    vs_result *all = malloc(sizeof(vs_result) * n);
    vs_result got[10];
    for (int q = 0; q < nq; q++) {
        const float *qv = qs + q * dim;
        float qnorm = sqrtf(vs_dot(qv, qv, dim));
        for (int i = 0; i < n; i++) {
            const float *v = data + i * dim;
            float d = metric == VS_L2 ? vs_l2sq(qv, v, dim)
                : 1.0f - vs_dot(qv, v, dim) / (qnorm * sqrtf(vs_dot(v, v, dim)));
            all[i] = (vs_result){i, d};
        }
        qsort(all, n, sizeof *all, cmp_res);
        check(vs_flat_search(idx, qv, k, got) == k, "returns k results");
        for (int j = 0; j < k; j++)
            check(got[j].id == all[j].id || fabsf(got[j].dist - all[j].dist) < 1e-5f,
                  "result matches the reference");
    }

    vs_flat *tiny = vs_flat_create(dim, metric);
    vs_flat_add(tiny, data, 3);
    check(vs_flat_search(tiny, qs, 10, got) == 3, "k larger than the index returns all");
    vs_flat_free(tiny);

    vs_flat_free(idx);
    free(all); free(data); free(qs);
    printf("%s metric checked\n", metric == VS_L2 ? "L2" : "cosine");
}

int main(void) {
    srand(42);
    test_against_reference(VS_L2);
    test_against_reference(VS_COSINE);
    if (failures) { printf("%d failure(s)\n", failures); return 1; }
    printf("all flat tests passed\n");
    return 0;
}