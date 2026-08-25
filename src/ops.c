
#include "ops.h"
#include <arm_neon.h>

// baseline dot product
double dotprod(const double* a, const double* b, int n) {
    double sum = 0.0;
    for(int i = 0; i < n; ++i) {
        sum += a[i]*b[i];
    }
    return sum;
}

// neon dot product
double dotprod_neon(const double* a, const double* b, int n) {
    // init accumulator to 0
    float64x2_t tmp = vdupq_n_f64(0.0f);
    int i = 0;
    for( ; i+2 <= n; i+=2) {
        // load 2 elements
        float64x2_t va = vld1q_f64(a+i);
        float64x2_t vb = vld1q_f64(b+i);
        // fma dependency between iterations could be resolved 
        // with pipeline over multiple accumulators
        tmp = vfmaq_f64(tmp, va, vb); // tmp += va*vb
    }
    // reduce accumulator to scalar
    double sum = vaddvq_f64(tmp);
    // handle extra elements
    for( ; i < n; ++i) {
        sum += a[i]*b[i];
    }
    return sum;
}

// Matrix Type
// struct Matrix {

//     private:
//     size_t N; // rows
//     size_t M; // cols
//     std::vector<T> _data; // data
// }
