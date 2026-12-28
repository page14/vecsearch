/* Save/load round trip, read-only loaded index, and rejection of damaged files. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "vs.h"

static int failures = 0;

static void check(int ok, const char *name) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) failures++;
}

static float frand(void) { return (float)rand() / RAND_MAX * 2.0f - 1.0f; }

/* Copy the first `len` bytes of src to dst (len < 0: the whole file). */
static void copy_prefix(const char *src, const char *dst, long len) {
    FILE *in = fopen(src, "rb"), *out = fopen(dst, "wb");
    int c;
    for (long i = 0; (len < 0 || i < len) && (c = fgetc(in)) != EOF; i++) fputc(c, out);
    fclose(in);
    fclose(out);
}

static long file_size(const char *p) {
    FILE *f = fopen(p, "rb");
    fseek(f, 0, SEEK_END);
    long s = ftell(f);
    fclose(f);
    return s;
}

static void round_trip(vs_metric metric) {
    const int dim = 32, n = 10000, nq = 100, k = 10;
    const char *path = metric == VS_L2 ? "test_persist_l2.vsi" : "test_persist_cos.vsi";
    float *data = malloc(sizeof(float) * n * dim), *qs = malloc(sizeof(float) * nq * dim);
    for (int i = 0; i < n * dim; i++) data[i] = frand();
    for (int i = 0; i < nq * dim; i++) qs[i] = frand();

    vs_hnsw *h = vs_hnsw_create(dim, metric, 16, 100, 7);
    vs_hnsw_add_batch(h, data, n, NULL);
    check(vs_hnsw_save(h, path) == 0, "save");
    check(access("test_persist_l2.vsi.tmp", F_OK) != 0, "no .tmp file left behind");

    vs_hnsw *g = vs_hnsw_load(path);
    check(g != NULL, "load");
    if (g) {
        check(vs_hnsw_size(g) == (size_t)n && vs_hnsw_dim(g) == dim && vs_hnsw_metric(g) == metric,
              "size, dim and metric survive the round trip");
        check(vs_hnsw_check(g) == 0, "loaded graph passes vs_hnsw_check");
        vs_result a[10], b[10];
        int same = 1;
        for (int q = 0; q < nq; q++) {
            vs_hnsw_search(h, qs + q * dim, k, 64, a);
            vs_hnsw_search(g, qs + q * dim, k, 64, b);
            for (int j = 0; j < k; j++) if (a[j].id != b[j].id) same = 0;
        }
        check(same, "loaded index returns identical results");
        check(vs_hnsw_is_readonly(g) && vs_hnsw_add(g, data) == -1, "loaded index is read-only");
        vs_hnsw_free(g);
    }
    vs_hnsw_free(h);
    free(data); free(qs);
}

int main(void) {
    srand(5);
    round_trip(VS_L2);
    round_trip(VS_COSINE);

    const char *good = "test_persist_l2.vsi", *bad = "test_persist_bad.vsi";
    long sz = file_size(good);

    copy_prefix(good, bad, sz / 2);
    check(vs_hnsw_load(bad) == NULL, "half-truncated file is rejected");
    copy_prefix(good, bad, 10);
    check(vs_hnsw_load(bad) == NULL, "10-byte file is rejected");
    copy_prefix(good, bad, -1);
    FILE *f = fopen(bad, "r+b");
    fputc('X', f);                            /* break the magic bytes */
    fclose(f);
    check(vs_hnsw_load(bad) == NULL, "file with wrong magic is rejected");
    copy_prefix(good, bad, -1);
    f = fopen(bad, "r+b");
    uint64_t off_links0;                      /* header field at byte 96 (see persist.c) */
    fseek(f, 96, SEEK_SET);
    if (fread(&off_links0, 8, 1, f) != 1) off_links0 = 0;
    fseek(f, (long)off_links0 + 4, SEEK_SET); /* node 0's first level-0 neighbor id */
    int32_t junk = 0x7fffffff;
    fwrite(&junk, 4, 1, f);
    fclose(f);
    vs_hnsw *j = vs_hnsw_load(bad);
    check(j == NULL, "file with an out-of-range link id is rejected");
    vs_hnsw_free(j);
    check(vs_hnsw_load("does_not_exist.vsi") == NULL, "missing file returns NULL");

    vs_hnsw *empty = vs_hnsw_create(8, VS_L2, 16, 100, 7);
    check(vs_hnsw_save(empty, bad) == 0, "empty index saves");
    vs_hnsw *e2 = vs_hnsw_load(bad);
    check(e2 != NULL && vs_hnsw_size(e2) == 0, "empty index loads");
    vs_hnsw_free(e2);
    vs_hnsw_free(empty);

    remove("test_persist_l2.vsi");
    remove("test_persist_cos.vsi");
    remove(bad);
    if (failures) { printf("%d failure(s)\n", failures); return 1; }
    printf("all persist tests passed\n");
    return 0;
}
