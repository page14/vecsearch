#define _POSIX_C_SOURCE 200809L   /* for rand_r */
/* Searches on several threads while another thread adds and deletes. Run it under
 * ThreadSanitizer (make tsan) to prove the reader-writer lock leaves no data races. */
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include "vs.h"

enum { DIM = 16, START = 2000, MORE = 1000, READERS = 4 };

static vs_hnsw *h;
static float *data;
static atomic_int done;
static atomic_long searches, bad_results;

static void *reader(void *arg) {
    unsigned seed = (unsigned)(size_t)arg;
    vs_scratch *s = vs_scratch_create();
    float q[DIM];
    vs_result out[10];
    while (!atomic_load(&done)) {
        for (int i = 0; i < DIM; i++) q[i] = (float)rand_r(&seed) / RAND_MAX;
        int got = vs_hnsw_search_scratch(h, q, 10, 32, out, s);
        if (got < 0) atomic_fetch_add(&bad_results, 1);
        for (int j = 0; j < got; j++)
            if (out[j].id < 0 || out[j].id >= START + MORE) atomic_fetch_add(&bad_results, 1);
        atomic_fetch_add(&searches, 1);
    }
    vs_scratch_free(s);
    return NULL;
}

int main(void) {
    srand(2);
    data = malloc(sizeof(float) * (START + MORE) * DIM);
    for (int i = 0; i < (START + MORE) * DIM; i++) data[i] = (float)rand() / RAND_MAX;
    h = vs_hnsw_create(DIM, VS_L2, 8, 64, 3);
    vs_hnsw_add_batch(h, data, START, NULL);

    pthread_t t[READERS];
    for (int i = 0; i < READERS; i++) pthread_create(&t[i], NULL, reader, (void *)(size_t)(i + 1));

    int write_errors = 0;
    for (int i = START; i < START + MORE; i++) {           /* writer: add, and delete some */
        if (vs_hnsw_add(h, data + (size_t)i * DIM) != i) write_errors++;
        if (i % 7 == 0 && vs_hnsw_delete(h, i - START) != 0) write_errors++;
    }
    atomic_store(&done, 1);
    for (int i = 0; i < READERS; i++) pthread_join(t[i], NULL);

    int failures = 0;
    printf("%ld searches ran alongside %d adds\n", atomic_load(&searches), MORE);
    if (write_errors) { printf("FAIL %d write errors\n", write_errors); failures++; }
    if (atomic_load(&bad_results)) { printf("FAIL %ld bad results\n", atomic_load(&bad_results)); failures++; }
    if (vs_hnsw_size(h) != START + MORE) { printf("FAIL size\n"); failures++; }
    if (vs_hnsw_check(h) != 0) { printf("FAIL graph check\n"); failures++; }
    vs_hnsw_free(h);
    free(data);
    if (failures) return 1;
    printf("all concurrent tests passed\n");
    return 0;
}
