/* Deletes and filtered search: deleted ids never come back, results always pass the filter,
 * and both the graph path and the brute-force path agree with an exact answer. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vs.h"

static int failures = 0;

static void check(int ok, const char *name) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) failures++;
}

static float frand(void) { return (float)rand() / RAND_MAX * 2.0f - 1.0f; }

enum { DIM = 32, N = 5000, NQ = 100, K = 10 };

/* Exact top-K among ids where ok[id] is set. Writes ids to out; returns how many. */
static int exact_topk(const float *data, const float *q, const unsigned char *ok, int64_t *out) {
    vs_topk h;
    vs_topk_init(&h, K);
    for (int i = 0; i < N; i++)
        if (ok[i]) vs_topk_push(&h, i, vs_l2sq(q, data + (size_t)i * DIM, DIM));
    vs_result r[K];
    int n = vs_topk_drain(&h, r);
    for (int j = 0; j < n; j++) out[j] = r[j].id;
    vs_topk_free(&h);
    return n;
}

/* Filtered search for every query; checks every result is allowed and measures recall. */
static double run_filtered(vs_hnsw *h, const float *data, const float *qs, const unsigned char *ok,
                           const uint64_t *allow, size_t words, int ef, int *all_allowed) {
    vs_scratch *s = vs_scratch_create();
    int hits = 0, total = 0;
    *all_allowed = 1;
    for (int q = 0; q < NQ; q++) {
        vs_result got[K];
        int64_t want[K];
        int ng = vs_hnsw_search_filtered(h, qs + q * DIM, K, ef, allow, words, got, s);
        int nw = exact_topk(data, qs + q * DIM, ok, want);
        for (int a = 0; a < ng; a++) {
            if (!ok[got[a].id]) *all_allowed = 0;
            for (int b = 0; b < nw; b++) if (got[a].id == want[b]) { hits++; break; }
        }
        total += nw;
    }
    vs_scratch_free(s);
    return total ? (double)hits / total : 1.0;
}

/* Random filter keeping about `share` of the ids; fills both the bitset and the ok[] mask. */
static void make_filter(double share, uint64_t *allow, unsigned char *ok) {
    memset(allow, 0, sizeof(uint64_t) * ((N + 63) / 64));
    for (int i = 0; i < N; i++) {
        ok[i] = (double)rand() / RAND_MAX < share;
        if (ok[i]) allow[i >> 6] |= 1ULL << (i & 63);
    }
}

int main(void) {
    srand(9);
    float *data = malloc(sizeof(float) * N * DIM), *qs = malloc(sizeof(float) * NQ * DIM);
    for (int i = 0; i < N * DIM; i++) data[i] = frand();
    for (int i = 0; i < NQ * DIM; i++) qs[i] = frand();
    vs_hnsw *h = vs_hnsw_create(DIM, VS_L2, 16, 100, 7);
    vs_hnsw_add_batch(h, data, N, NULL);

    unsigned char ok[N + 1];                  /* +1: the writable copy gains id N below */
    ok[N] = 1;
    uint64_t allow[(N + 63) / 64];
    int all_allowed;

    /* Filters: 10% (graph path) and 0.5% (brute-force path). */
    make_filter(0.10, allow, ok);
    double r10 = run_filtered(h, data, qs, ok, allow, (N + 63) / 64, 200, &all_allowed);
    printf("10%% filter recall@10: %.3f\n", r10);
    check(all_allowed, "10% filter: every result is allowed");
    check(r10 > 0.9, "10% filter: recall > 0.9");

    make_filter(0.005, allow, ok);
    double r05 = run_filtered(h, data, qs, ok, allow, (N + 63) / 64, 64, &all_allowed);
    check(all_allowed, "0.5% filter: every result is allowed");
    check(r05 == 1.0, "0.5% filter uses the exact scan: recall 1.0");

    check(run_filtered(h, data, qs, ok, allow, 1, 64, &all_allowed) >= 0 && all_allowed,
          "ids past the end of a short bitset are not allowed");

    /* Deletes: remove every even id. */
    check(vs_hnsw_delete(h, -1) == -1 && vs_hnsw_delete(h, N) == -1, "bad ids are rejected");
    for (int i = 0; i < N; i += 2) vs_hnsw_delete(h, i);
    vs_hnsw_delete(h, 0);                     /* deleting twice is fine */
    check(vs_hnsw_deleted_count(h) == N / 2, "deleted count");
    check(vs_hnsw_is_deleted(h, 4) && !vs_hnsw_is_deleted(h, 5), "is_deleted");
    for (int i = 0; i < N; i++) ok[i] = i % 2;
    double rdel = run_filtered(h, data, qs, ok, NULL, 0, 100, &all_allowed);
    printf("recall@10 over the live half: %.3f\n", rdel);
    check(all_allowed, "deleted ids never appear in results");
    check(rdel > 0.9, "recall over remaining ids > 0.9");

    /* Batch search skips deleted ids too. */
    vs_result *br = malloc(sizeof(vs_result) * NQ * K);
    vs_hnsw_search_batch(h, qs, NQ, K, 64, br, 2);
    int clean = 1;
    for (int i = 0; i < NQ * K; i++) if (br[i].id >= 0 && br[i].id % 2 == 0) clean = 0;
    check(clean, "batch search skips deleted ids");
    free(br);

    /* Deletes survive save/load; mmap load is read-only, writable load is not. */
    check(vs_hnsw_save(h, "test_filter.vsi") == 0, "save with deletions");
    vs_hnsw *m = vs_hnsw_load("test_filter.vsi");
    check(m && vs_hnsw_deleted_count(m) == N / 2 && vs_hnsw_is_deleted(m, 2), "deletions survive load");
    check(m && vs_hnsw_delete(m, 1) == -1, "mmap-loaded index rejects deletes");
    vs_hnsw_free(m);

    vs_hnsw *w = vs_hnsw_load_writable("test_filter.vsi", 1);
    check(w && vs_hnsw_size(w) == N && vs_hnsw_deleted_count(w) == N / 2, "writable load");
    check(w && vs_hnsw_check(w) == 0, "writable copy passes vs_hnsw_check");
    check(w && vs_hnsw_add(w, data) == N && vs_hnsw_delete(w, 1) == 0, "writable copy accepts add and delete");
    if (w) {
        ok[N] = 1;                            /* the new node is live */
        double rw = run_filtered(w, data, qs, ok, NULL, 0, 100, &all_allowed);
        check(rw > 0.85, "writable copy still finds neighbors");
    }
    vs_hnsw_free(w);
    remove("test_filter.vsi");

    vs_hnsw_free(h);
    free(data); free(qs);
    if (failures) { printf("%d failure(s)\n", failures); return 1; }
    printf("all filter tests passed\n");
    return 0;
}
