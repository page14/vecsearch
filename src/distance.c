/* Distance kernels. The scalar versions are the reference; the SIMD versions
 * (AVX2+FMA on x86, NEON on ARM) are picked at compile time by -march=native. */
#include <math.h>
#include "vs.h"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define VS_SIMD_NAME "AVX2+FMA"
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#define VS_SIMD_NAME "NEON"
#else
#define VS_SIMD_NAME "scalar"
#endif

/* ---------- scalar reference (Day 1) ---------- */

float vs_l2sq_scalar(const float *a, const float *b, int dim){
    float s = 0.0f;
    for(int i = 0; i < dim; i++){
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

float vs_dot_scalar(const float *a, const float *b, int dim){
    float s = 0.0f;
    for(int i = 0; i < dim; i++){
        s += a[i] * b[i];
    }
    return s;
}

/* ---------- SIMD versions ---------- */

#if defined(__AVX2__) && defined(__FMA__)

/* Add the 8 lanes of a 256-bit register into one float. */
static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);                 /* 4 lanes */
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s = _mm_add_ps(lo, sh);           /* 2 useful lanes */
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);                   /* 1 lane */
    return _mm_cvtss_f32(s);
}

float vs_l2sq(const float *a, const float *b, int dim) {
    /* Two accumulators so consecutive FMAs do not wait on each other. */
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    for (; i + 8 <= dim; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc0 = _mm256_fmadd_ps(d, d, acc0);
    }
    float s = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < dim; i++) {                   /* leftover dim % 8 elements */
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

float vs_dot(const float *a, const float *b, int dim) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= dim; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= dim; i += 8)
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    float s = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < dim; i++) s += a[i] * b[i];
    return s;
}

#elif defined(__ARM_NEON)

float vs_l2sq(const float *a, const float *b, int dim) {
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= dim; i += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dim; i++) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

float vs_dot(const float *a, const float *b, int dim) {
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= dim; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dim; i++) s += a[i] * b[i];
    return s;
}

#else

float vs_l2sq(const float *a, const float *b, int dim) { return vs_l2sq_scalar(a, b, dim); }
float vs_dot(const float *a, const float *b, int dim) { return vs_dot_scalar(a, b, dim); }

#endif

const char *vs_simd_name(void) { return VS_SIMD_NAME; }

void vs_normalize(float *v, int dim){
    float n = sqrtf(vs_dot(v,v, dim));
    if(n > 0.0f){
        float inv = 1.0f / n;
        for(int i = 0; i < dim; i++){
            v[i] *= inv;
        }
    }
}
