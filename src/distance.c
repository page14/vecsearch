#include <math.h>
#include "vs.h"

float vs_l2sq(const float*a, const float *b, int dim){
    float s = 0.0f;
    for(int i = 0; i < dim; i++){
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

float vs_dot(const float *a, const float *b, int dim){
    float s = 0.0f;
    for(int i = 0; i < dim; i++){
        s += a[i] * b[i];
    }
    return s;
}

void vs_normalize(float *v, int dim){
    float n = sqrtf(vs_dot(v,v, dim));
    if(n > 0.0f){
        float inv = 1.0f / n;
        for(int i = 0; i < dim; i++){
            v[i] *= inv;
        }
    }
}