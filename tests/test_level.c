/* Checks the level distribution: about 1/M of nodes reach level 1, 1/M^2 reach level 2. */
#include <stdio.h>
#include <math.h>
#include "vs.h"

int main(void) {
    const int M = 16, draws = 1000000;
    double mL = 1.0 / log((double)M);
    uint64_t state = 42;
    int ge1 = 0, ge2 = 0, max = 0, failures = 0;

    for (int i = 0; i < draws; i++) {
        int L = vs_random_level(&state, mL);
        if (L >= 1) ge1++;
        if (L >= 2) ge2++;
        if (L > max) max = L;
        if (L < 0) failures++;
    }
    double f1 = (double)ge1 / draws, f2 = (double)ge2 / draws;
    printf("level >= 1: %.4f (expect %.4f)\n", f1, 1.0 / M);
    printf("level >= 2: %.5f (expect %.5f)\n", f2, 1.0 / (M * M));
    printf("highest level: %d\n", max);

    if (fabs(f1 - 1.0 / M) > 0.002) { printf("FAIL level-1 fraction\n"); failures++; }
    if (fabs(f2 - 1.0 / (M * M)) > 0.0005) { printf("FAIL level-2 fraction\n"); failures++; }
    if (failures) return 1;
    printf("all level tests passed\n");
    return 0;
}
