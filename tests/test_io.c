/* Writes a tiny .fvecs file, reads it back, and rejects a damaged one. */
#include <stdio.h>
#include <stdlib.h>
#include "vs.h"

static int failures = 0;

static void check(int ok, const char *name) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) failures++;
}

int main(void) {
    const char *path = "test_io.fvecs";
    FILE *f = fopen(path, "wb");
    int32_t dim = 3;
    float rows[2][3] = {{1, 2, 3}, {4, 5, 6}};
    for (int i = 0; i < 2; i++) {
        fwrite(&dim, 4, 1, f);
        fwrite(rows[i], 4, 3, f);
    }
    fclose(f);

    size_t n; int d;
    float *v = vs_read_fvecs(path, &n, &d);
    check(v != NULL && n == 2 && d == 3, "reads 2 vectors of dim 3");
    check(v && v[0] == 1 && v[5] == 6, "values are in row-major order");
    free(v);

    f = fopen(path, "ab");            /* append 2 stray bytes: size no longer divides */
    fwrite("xx", 1, 2, f);
    fclose(f);
    check(vs_read_fvecs(path, &n, &d) == NULL, "rejects a file of the wrong size");

    remove(path);
    if (failures) { printf("%d failure(s)\n", failures); return 1; }
    printf("all io tests passed\n");
    return 0;
}