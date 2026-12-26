/* Readers for the TEXMEX vector format used by SIFT1M, GIST1M and the
 * ann-benchmarks exports: each record is int32 dim, then dim values. */
#include <stdio.h>
#include <stdlib.h>
#include "vs.h"

static void *read_vecs(const char *path, size_t *n_out, int *dim_out, size_t elem) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }

    int32_t dim;
    if (fread(&dim, 4, 1, f) != 1 || dim <= 0) { fclose(f); return NULL; }

    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    size_t rec = 4 + (size_t)dim * elem;
    if (bytes <= 0 || (size_t)bytes % rec) {
        fprintf(stderr, "%s: size is not a multiple of record size\n", path);
        fclose(f);
        return NULL;
    }
    size_t n = (size_t)bytes / rec;
    rewind(f);

    unsigned char *data = malloc(n * (size_t)dim * elem);
    if (!data) { fclose(f); return NULL; }

    for (size_t i = 0; i < n; i++) {
        int32_t d;
        if (fread(&d, 4, 1, f) != 1 || d != dim ||
            fread(data + i * dim * elem, elem, (size_t)dim, f) != (size_t)dim) {
            fprintf(stderr, "%s: bad record %zu\n", path, i);
            free(data);
            fclose(f);
            return NULL;
        }
    }
    fclose(f);
    *n_out = n;
    *dim_out = dim;
    return data;
}

float *vs_read_fvecs(const char *path, size_t *n, int *dim) {
    return read_vecs(path, n, dim, sizeof(float));
}

int32_t *vs_read_ivecs(const char *path, size_t *n, int *dim) {
    return read_vecs(path, n, dim, sizeof(int32_t));
}