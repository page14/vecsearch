/* Checks the SIMD distance kernels against the scalar reference for every dim from 1 to 130,
 * which covers the main 16-wide loop, the 8-wide loop and the leftover loop. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "vs.h"

static float frand(void) { return (float)rand() / RAND_MAX * 2.0f - 1.0f; }

/* Float addition order differs between SIMD and scalar, so allow a small relative error. */
static int close_enough(float got, float want) {
    return fabsf(got - want) <= 1e-4f * fmaxf(1.0f, fabsf(want));
}

int main(void) {
    printf("distance kernels: %s\n", vs_simd_name());
    srand(3);
    float a[130], b[130];
    int failures = 0;
    for (int dim = 1; dim <= 130; dim++) {
        for (int trial = 0; trial < 20; trial++) {
            for (int i = 0; i < dim; i++) { a[i] = frand(); b[i] = frand(); }
            float l2 = vs_l2sq(a, b, dim), l2_ref = vs_l2sq_scalar(a, b, dim);
            float dt = vs_dot(a, b, dim), dt_ref = vs_dot_scalar(a, b, dim);
            if (!close_enough(l2, l2_ref)) {
                printf("FAIL l2sq dim %d: %g vs %g\n", dim, l2, l2_ref);
                failures++;
            }
            if (!close_enough(dt, dt_ref)) {
                printf("FAIL dot dim %d: %g vs %g\n", dim, dt, dt_ref);
                failures++;
            }
        }
    }
    /* Unaligned pointers must work too (loadu, not load). */
    float big[140];
    for (int i = 0; i < 140; i++) big[i] = frand();
    if (!close_enough(vs_l2sq(big + 1, big + 3, 128), vs_l2sq_scalar(big + 1, big + 3, 128))) {
        printf("FAIL unaligned input\n");
        failures++;
    }

    if (failures) { printf("%d failure(s)\n", failures); return 1; }
    printf("all simd tests passed (dims 1-130, 20 trials each)\n");
    return 0;
}
