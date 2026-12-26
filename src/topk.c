#include <stdlib.h>
#include "vs.h"

static void swap(vs_result *a, vs_result *b) 
{vs_result t = *a; 
*a = *b;
*b = t;}

//move item i up while it is larger than the parent.

static void sift_up(vs_result *h, int i){
    while (i > 0){
        int p = (i - 1) /2;
        if(h[p].dist >= h[i].dist) break;
        swap(&h[p], &h[i]);
        i = p;
    }
}

static void sift_down(vs_result *h, int n, int i){
    for(;;){
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && h[l].dist > h[m].dist) m = l;
        if (r < n && h[r].dist > h[m].dist) m = r;
        if (m == i) return;
        swap(&h[m], &h[i]);
        i = m;

    }
}

int vs_topk_init(vs_topk *h, int k){
    if(k<= 0) return -1;
    h->items = malloc(sizeof(vs_result) *(size_t)k);
    if(!h->items) return -1;
    h->size = 0;
    h->cap =k;
    return 0;
}

void vs_topk_free(vs_topk *h){

    free(h->items);
    h->items = NULL;
    h->size = h->cap = 0;
}

void vs_topk_push(vs_topk *h, int64_t id, float dist){
    if(h->size < h->cap){
        h->items[h->size] = (vs_result){id, dist};
        sift_up(h->items, h->size++);
    } else if(dist< h->items[0].dist){
        h->items[0] = (vs_result){id, dist};
        sift_down(h->items, h->size, 0);
    }
}

int vs_topk_drain(vs_topk *h, vs_result *out){
    int n = h-> size;
    //popping the worst repeatedly, filling out from the back, ascending order.
    for (int i = n - 1; i>= 0; i--){
        out[i] = h->items[0];
        h->items[0] = h->items[--h->size];
        sift_down(h->items, h->size, 0);
    }
    return n;
}