#include <stdio.h>
#include "vs.h"

static int failures = 0;

static void check(int ok, const char *name) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) failures++;
}

int main(void) {
    vs_topk h;
    vs_result out[3];
    float d[] = {5, 1, 9, 3, 7, 2, 8};

    vs_topk_init(&h, 3);
    for (int i = 0; i < 7; i++) vs_topk_push(&h, i, d[i]);
    int n = vs_topk_drain(&h, out);
    check(n == 3, "keeps exactly k = 3 results");
    check(out[0].dist == 1 && out[1].dist == 2 && out[2].dist == 3, "smallest three, ascending");
    check(out[0].id == 1 && out[1].id == 5 && out[2].id == 3, "ids follow their distances");
    vs_topk_free(&h);

    vs_topk_init(&h, 10);
    vs_topk_push(&h, 0, 4.0f);
    vs_topk_push(&h, 1, 2.0f);
    n = vs_topk_drain(&h, out);
    check(n == 2 && out[0].dist == 2 && out[1].dist == 4, "fewer pushes than k");
    vs_topk_free(&h);

    if (failures) { printf("%d failure(s)\n", failures); return 1; }
    printf("all topk tests passed\n");
    return 0;
 }