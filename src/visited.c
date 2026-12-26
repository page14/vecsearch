/* Visited set with O(1) reset: node i is visited when tag[i] == cur.
 * Resetting just bumps cur, so the array is cleared only when cur wraps around. */
#include <stdlib.h>
#include <string.h>
#include "vs.h"

int vs_visited_grow(vs_visited *v, size_t cap) {
    if (cap <= v->cap) return 0;
    uint32_t *t = realloc(v->tag, cap * sizeof(uint32_t));
    if (!t) return -1;
    memset(t + v->cap, 0, (cap - v->cap) * sizeof(uint32_t));   /* new slots: unvisited */
    v->tag = t;
    v->cap = cap;
    if (v->cur == 0) v->cur = 1;                                   /* 0 always means unvisited */
    return 0;
}

void vs_visited_free(vs_visited *v) {
    free(v->tag);
    v->tag = NULL;
    v->cap = 0;
    v->cur = 0;
}

void vs_visited_reset(vs_visited *v) {
    if (++v->cur == 0) {                      /* wrapped: clear once and start over */
        memset(v->tag, 0, v->cap * sizeof(uint32_t));
        v->cur = 1;
    }
}

int vs_visited_test_and_set(vs_visited *v, int64_t id) {
    if (v->tag[id] == v->cur) return 1;
    v->tag[id] = v->cur;
    return 0;
}
