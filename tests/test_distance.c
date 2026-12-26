#include <stdio.h>
#include <math.h>
#include "vs.h"

static int failures = 0;

static void check(int ok, const char *name){
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if(!ok) failures++;
}

static int close_to(float x, float want) {return fabsf(x - want) < 1e-6f; }

int main(void){

    float a[] = {1,2,3}, b[] = {4,6,8}, c[] = {4,5,6};
    check(close_to(vs_l2sq(a,b,3), 50.0f), "l2sq {1,2,3} {4,6,8} = 50 ");
    check(close_to(vs_l2sq(a,a,3), 0.0f), "l2sq of a vector with itself = 0");
    check(close_to(vs_dot(a,c,3), 32.0f), "dot {1,2,3} {4,5,6} = 32");

    float v[] = {3,4};
    vs_normalize(v,2);
    check(close_to(v[0], 0.6f) && close_to(v[1], 0.8f), "normalize {3,4} = {0.6, 0.8}");

    float z[] = {0,0};
    vs_normalize(z,2);
    check(z[0]== 0.0f && z[1] == 0.0f && !isnan(z[0]), "normalize {0,0} stays {0,0}");

    if(failures){ 
        printf("%d failure(s)\n", failures); 
        return 1;
    }
    printf("all distances tested passed!\n");
    return 0;


}