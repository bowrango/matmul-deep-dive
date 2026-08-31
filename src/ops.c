
#include "ops.h"
#include <arm_neon.h>
#include <Accelerate/Accelerate.h>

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
            // row-major c[i][j] += a[i][d]*b[d][j]
            for(int d = 0; d < k; d++) {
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

// neon matrix multiply
// A (n,k) x B (k,m) -> C (n,m)
void matmul_neon_idj(const double *a, const double *b, double *c, const int n, const int k, const int m) {
    for(int i = 0; i < n; i++) {
        double *row_c = &c[i*m];
        for(int d = 0; d < k; d++) {
            // row-major c[i][j] += a[i][d]*b[d][j]
            // a[i][d] is reused across j
            const double scalar_a = a[i*k+d];
            const double *row_b = &b[d*m];
            int j = 0;
            for( ; j+2 <= m; j+=2) {
                // b[d][j] and c[i][j] are accessed contiguously
                float64x2_t b2 = vld1q_f64(&row_b[j]);
                float64x2_t row_c_accum = vld1q_f64(&row_c[j]);
                // row_c[j] += scalar_a * row_b[j];
                row_c_accum = vfmaq_n_f64(row_c_accum, b2, scalar_a);
                vst1q_f64(&row_c[j], row_c_accum);
            }
            // handle extra elements
            for( ; j < m; j++) {
                row_c[j] += scalar_a * row_b[j];
            }
        }
    }
}

// neon blocked matrix multiply
// A (n,k) x B (k,m) -> C (n,m)
static inline void kernel4x8(const double *a, const double *b, double *c, // matrix blocks
                             const int k, const int lda, const int ldb, const int ldc) { // row-major strides
    // load C tile into vector accumulators
    float64x2_t c00 = vld1q_f64(&c[0]);
    float64x2_t c01 = vld1q_f64(&c[2]);
    float64x2_t c02 = vld1q_f64(&c[4]);
    float64x2_t c03 = vld1q_f64(&c[6]);

    float64x2_t c10 = vld1q_f64(&c[ldc]);
    float64x2_t c11 = vld1q_f64(&c[ldc+2]);
    float64x2_t c12 = vld1q_f64(&c[ldc+4]);
    float64x2_t c13 = vld1q_f64(&c[ldc+6]);

    float64x2_t c20 = vld1q_f64(&c[2*ldc]);
    float64x2_t c21 = vld1q_f64(&c[2*ldc+2]);
    float64x2_t c22 = vld1q_f64(&c[2*ldc+4]);
    float64x2_t c23 = vld1q_f64(&c[2*ldc+6]);

    float64x2_t c30 = vld1q_f64(&c[3*ldc]);
    float64x2_t c31 = vld1q_f64(&c[3*ldc+2]);
    float64x2_t c32 = vld1q_f64(&c[3*ldc+4]);
    float64x2_t c33 = vld1q_f64(&c[3*ldc+6]);

    for(int d = 0; d < k; d++) {
        // load 4 elements from column a[d]
        double a0 = a[d];
        double a1 = a[lda+d];
        double a2 = a[2*lda+d];
        double a3 = a[3*lda+d];
        // load 8 elements from row b[d]
        float64x2_t b0 = vld1q_f64(&b[d*ldb]);
        float64x2_t b1 = vld1q_f64(&b[d*ldb+2]);
        float64x2_t b2 = vld1q_f64(&b[d*ldb+4]);
        float64x2_t b3 = vld1q_f64(&b[d*ldb+6]);
        // accumulate outer products
        c00 = vfmaq_n_f64(c00, b0, a0);
        c01 = vfmaq_n_f64(c01, b1, a0);
        c02 = vfmaq_n_f64(c02, b2, a0);
        c03 = vfmaq_n_f64(c03, b3, a0);

        c10 = vfmaq_n_f64(c10, b0, a1);
        c11 = vfmaq_n_f64(c11, b1, a1);
        c12 = vfmaq_n_f64(c12, b2, a1);
        c13 = vfmaq_n_f64(c13, b3, a1);

        c20 = vfmaq_n_f64(c20, b0, a2);
        c21 = vfmaq_n_f64(c21, b1, a2);
        c22 = vfmaq_n_f64(c22, b2, a2);
        c23 = vfmaq_n_f64(c23, b3, a2);

        c30 = vfmaq_n_f64(c30, b0, a3);
        c31 = vfmaq_n_f64(c31, b1, a3);
        c32 = vfmaq_n_f64(c32, b2, a3);
        c33 = vfmaq_n_f64(c33, b3, a3);
    }

    // store vector accumulators back into C
    vst1q_f64(&c[0], c00); 
    vst1q_f64(&c[2], c01); 
    vst1q_f64(&c[4], c02); 
    vst1q_f64(&c[6], c03); 

    vst1q_f64(&c[ldc+0], c10); 
    vst1q_f64(&c[ldc+2], c11); 
    vst1q_f64(&c[ldc+4], c12); 
    vst1q_f64(&c[ldc+6], c13); 

    vst1q_f64(&c[2*ldc+0], c20); 
    vst1q_f64(&c[2*ldc+2], c21); 
    vst1q_f64(&c[2*ldc+4], c22); 
    vst1q_f64(&c[2*ldc+6], c23); 

    vst1q_f64(&c[3*ldc+0], c30); 
    vst1q_f64(&c[3*ldc+2], c31); 
    vst1q_f64(&c[3*ldc+4], c32); 
    vst1q_f64(&c[3*ldc+6], c33);    
}

void matmul_neon_blocked(const double *a, const double *b, double *c, const int n, const int k, const int m) {
    // C tile size nR*mR needs to fit within the 32 128-bit registers; require nR*mR/2 <= 32
    // 16 registers to accumulate C
    const int nR = 4;
    const int mR = 8;
    for(int i = 0; i + nR <= n; i+=nR) {
        for(int j = 0; j + mR <= m; j+= mR) {
            // c[i][j] = sums of outer(a[i][d],b[d][j]) over d
            // pass blocks a[i][:], b[:][j] and c[i][j]
            kernel4x8(&a[i*k], &b[j], &c[i*m+j], k, k, m, m);
        }
    }
}

// Apple Accelerate matrix multiply
// A (n,k) x B (k,m) -> C (n,m)
void matmul_accel(const double *a, const double *b,double *c,const int n,const int k, const int m) {
    // C = \alpha AB + \beta C.
    cblas_dgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        n, m, k,
        1.0, // alpha
        a, k,
        b, m,
        0.0, // beta
        c, m
    );
}
