/* Checks marking, O(1) reset, growth, and the wrap-around of the generation counter. */
#include <stdio.h>
#include <stdint.h>
#include "vs.h"

static int failures = 0;

static void check(int ok, const char *name) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) failures++;
}

int main(void) {
    vs_visited v = {0};
    check(vs_visited_grow(&v, 100) == 0, "grow to 100");
    check(vs_visited_test_and_set(&v, 5) == 0, "first visit returns 0");
    check(vs_visited_test_and_set(&v, 5) == 1, "second visit returns 1");

    vs_visited_reset(&v);
    check(vs_visited_test_and_set(&v, 5) == 0, "reset forgets marks");

    vs_visited_test_and_set(&v, 7);
    check(vs_visited_grow(&v, 1000) == 0, "grow to 1000");
    check(vs_visited_test_and_set(&v, 7) == 1, "growth keeps existing marks");
    check(vs_visited_test_and_set(&v, 999) == 0, "new slots start unvisited");

    v.cur = UINT32_MAX;                       /* force the counter to wrap on next reset */
    vs_visited_test_and_set(&v, 3);
    vs_visited_reset(&v);
    check(v.cur == 1, "counter wraps back to 1");
    check(vs_visited_test_and_set(&v, 3) == 0, "marks are cleared after wrap");

    vs_visited_free(&v);
    if (failures) { printf("%d failure(s)\n", failures); return 1; }
    printf("all visited tests passed\n");
    return 0;
}
