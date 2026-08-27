
#include "ops.h"
#include <arm_neon.h>

// baseline dot product
// A (n,) x B (n,) -> C (1)
double dotprod(const double *a, const double *b, int n) {
    double sum = 0.0;
    for(int i = 0; i < n; ++i) {
        sum += a[i]*b[i];
    }
    return sum;
}

// baseline matrix multiply
// A (n,k) x B (k,m) -> C (n,m)
void matmul(const double *a, const double *b, double *c, const int n, const int k, const int m) {
    for(int i = 0; i < n; i++) {
        for(int j = 0; j < m; j++) {
            c[i*m + j] = 0.0;
            for(int d = 0; d < k; d++) {
                // row-major c[i][j] += a[i][d]*b[d][j]
                // row elements are stored next to each other (contiguous)
                // stride length m is bad for B! A is okay.
                c[i*m+j] += a[i*k+d] * b[d*m+j];
            }
        }
    }
}

// neon dot product
double dotprod_neon(const double *a, const double *b, const int n) {
    // init 4 accumulators to 0
    // four independent chains (instruction-level parallelism)
    // we don't know many many accum can be done in parallel
    float64x2_t tmp0 = vdupq_n_f64(0.0f);
    float64x2_t tmp1 = vdupq_n_f64(0.0f);
    float64x2_t tmp2 = vdupq_n_f64(0.0f);
    float64x2_t tmp3 = vdupq_n_f64(0.0f);
    int i = 0;
    const double* pa = a;
    const double* pb = b;
    for( ; i+8 <= n; i+=8) {
        // load 8 elements from a and b using 2 lanes (data-level parallelism)
        float64x2_t va0 = vld1q_f64(pa);
        float64x2_t vb0 = vld1q_f64(pb);
        float64x2_t va1 = vld1q_f64(pa+2);
        float64x2_t vb1 = vld1q_f64(pb+2);
        float64x2_t va2 = vld1q_f64(pa+4);
        float64x2_t vb2 = vld1q_f64(pb+4);
        float64x2_t va3 = vld1q_f64(pa+6);
        float64x2_t vb3 = vld1q_f64(pb+6);
        // tmp += va*vb (instruction-level parallelism)
        tmp0 = vfmaq_f64(tmp0, va0, vb0);
        tmp1 = vfmaq_f64(tmp1, va1, vb1);
        tmp2 = vfmaq_f64(tmp2, va2, vb2);
        tmp3 = vfmaq_f64(tmp3, va3, vb3);
        pa += 8;
        pb += 8;
    }
    // combine 
    float64x2_t tmp01 = vaddq_f64(tmp0, tmp1);
    float64x2_t tmp23 = vaddq_f64(tmp2, tmp3);
    float64x2_t tmp = vaddq_f64(tmp01, tmp23);
    // reduce accumulator to scalar
    double sum = vaddvq_f64(tmp);
    // handle extra elements
    for( ; i < n; ++i) {
        sum += a[i]*b[i];
    }
    return sum;
}
