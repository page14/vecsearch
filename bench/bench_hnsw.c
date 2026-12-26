/* HNSW benchmark: build time, then recall@k and QPS across ef values.
 *
 *   ./bench_hnsw                           random data (default 100k x 128, 1000 queries)
 *   ./bench_hnsw -n 20000 -q 200 -M 16 -efc 200
 *   ./bench_hnsw base.fvecs query.fvecs gt.ivecs [-n 100000]   e.g. SIFT1M, first n vectors
 *
 * Without a ground-truth file (or with -n smaller than the file), the exact answers come
 * from the flat index. */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "vs.h"

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static float *random_vecs(size_t n, int dim) {
    float *v = malloc(sizeof(float) * n * dim);
    for (size_t i = 0; i < n * (size_t)dim; i++) v[i] = (float)rand() / RAND_MAX;
    return v;
}

int main(int argc, char **argv) {
    size_t n = 100000, nq = 1000, limit = 0;
    int dim = 128, k = 10, M = 16, efc = 200;
    const char *base_p = NULL, *query_p = NULL, *gt_p = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) limit = n = strtoul(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "-d") && i + 1 < argc) dim = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-q") && i + 1 < argc) nq = strtoul(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "-M") && i + 1 < argc) M = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-efc") && i + 1 < argc) efc = atoi(argv[++i]);
        else if (!base_p) base_p = argv[i];
        else if (!query_p) query_p = argv[i];
        else gt_p = argv[i];
    }

    float *base, *queries;
    if (base_p && query_p) {
        size_t file_n; int qd;
        base = vs_read_fvecs(base_p, &file_n, &dim);
        queries = vs_read_fvecs(query_p, &nq, &qd);
        if (!base || !queries || qd != dim) { fprintf(stderr, "load failed\n"); return 1; }
        n = (limit && limit < file_n) ? limit : file_n;
        if (n < file_n) gt_p = NULL;            /* file ground truth is for the full set */
    } else {
        srand(1);
        base = random_vecs(n, dim);
        queries = random_vecs(nq, dim);
    }
    printf("dataset: %zu vectors x %d dims, %zu queries, k=%d, M=%d, ef_construction=%d\n",
           n, dim, nq, k, M, efc);

    /* Exact answers: from the file if it matches, otherwise from the flat index. */
    int32_t *gt = NULL; int gk = k;
    if (gt_p) { size_t gn; gt = vs_read_ivecs(gt_p, &gn, &gk); }
    if (!gt) {
        gk = k;
        gt = malloc(sizeof(int32_t) * nq * k);
        vs_flat *f = vs_flat_create(dim, VS_L2);
        vs_flat_add(f, base, n);
        vs_result r[64];
        double t0 = now();
        for (size_t q = 0; q < nq; q++) {
            vs_flat_search(f, queries + q * dim, k, r);
            for (int j = 0; j < k; j++) gt[q * k + j] = (int32_t)r[j].id;
        }
        printf("ground truth from flat index: %.2f s\n", now() - t0);
        vs_flat_free(f);
    }

    double t0 = now();
    vs_hnsw *h = vs_hnsw_create(dim, VS_L2, M, efc, 42);
    for (size_t i = 0; i < n; i++) {
        vs_hnsw_add(h, base + i * dim);
        if ((i + 1) % 100000 == 0) printf("  inserted %zu\n", i + 1);
    }
    double build = now() - t0;
    printf("build: %.2f s (%.0f inserts/s)\n\n", build, n / build);

    printf("  ef   recall@%d      QPS   ms/query\n", k);
    int efs[] = {10, 20, 40, 80, 160, 320};
    vs_result res[512];
    for (int e = 0; e < 6; e++) {
        size_t hit = 0;
        t0 = now();
        for (size_t q = 0; q < nq; q++) {
            int got = vs_hnsw_search(h, queries + q * dim, k, efs[e], res);
            for (int a = 0; a < got; a++)
                for (int b = 0; b < k && b < gk; b++)
                    if (res[a].id == gt[q * gk + b]) { hit++; break; }
        }
        double dt = now() - t0;
        printf("%4d   %8.4f %8.0f   %8.3f\n", efs[e], (double)hit / (nq * k), nq / dt, dt * 1000 / nq);
    }

    vs_hnsw_free(h);
    free(gt); free(base); free(queries);
    return 0;
}
