/* Brute-force benchmark and ground-truth generator.
 *
 *   ./bench_flat                         random data (default 100k x 128, 1000 queries)
 *   ./bench_flat -n 200000 -d 96 -q 500  random data, custom sizes
 *   ./bench_flat base.fvecs query.fvecs [gt.ivecs]
 *                                        real dataset (e.g. SIFT1M); checks against gt
 */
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
    size_t n = 100000, nq = 1000;
    int dim = 128, k = 10;
    const char *base_p = NULL, *query_p = NULL, *gt_p = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) n = strtoul(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "-d") && i + 1 < argc) dim = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-q") && i + 1 < argc) nq = strtoul(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) k = atoi(argv[++i]);
        else if (!base_p) base_p = argv[i];
        else if (!query_p) query_p = argv[i];
        else gt_p = argv[i];
    }

    float *base, *queries;
    if (base_p && query_p) {
        int qd;
        base = vs_read_fvecs(base_p, &n, &dim);
        queries = vs_read_fvecs(query_p, &nq, &qd);
        if (!base || !queries || qd != dim) { fprintf(stderr, "load failed\n"); return 1; }
    } else {
        srand(1);
        base = random_vecs(n, dim);
        queries = random_vecs(nq, dim);
    }
    printf("dataset: %zu vectors x %d dims, %zu queries, k=%d\n", n, dim, nq, k);
    printf("distance kernels: %s\n", vs_simd_name());

    double t0 = now();
    vs_flat *idx = vs_flat_create(dim, VS_L2);
    vs_flat_add(idx, base, n);
    printf("build:   %.3f s\n", now() - t0);

    vs_result *res = malloc(sizeof(vs_result) * nq * k);
    t0 = now();
    for (size_t q = 0; q < nq; q++)
        vs_flat_search(idx, queries + q * dim, k, res + q * k);
    double dt = now() - t0;
    printf("search:  %.3f s  ->  %.1f QPS, %.3f ms/query\n", dt, nq / dt, dt * 1000 / nq);

    if (gt_p) {
        size_t gn; int gk;
        int32_t *gt = vs_read_ivecs(gt_p, &gn, &gk);
        if (gt && gn == nq) {
            size_t hit = 0;
            for (size_t q = 0; q < nq; q++)
                for (int a = 0; a < k; a++)
                    for (int b = 0; b < k && b < gk; b++)
                        if (res[q * k + a].id == gt[q * gk + b]) { hit++; break; }
            printf("recall@%d vs ground truth: %.4f\n", k, (double)hit / (nq * k));
        }
        free(gt);
    }

    vs_flat_free(idx);
    free(res); free(base); free(queries);
    return 0;
}
