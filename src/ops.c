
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
    // pack a and b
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

// C accumulators require nR*mR/2 vector registers
// choose 4x8 tile which uses 16 registers
typedef struct {
    float64x2_t c00, c01, c02, c03;
    float64x2_t c10, c11, c12, c13;
    float64x2_t c20, c21, c22, c23;
    float64x2_t c30, c31, c32, c33;
} accum4x8_t;

static inline accum4x8_t load_c4x8(const double *c, const int m) {

    accum4x8_t acc;

    acc.c00 = vld1q_f64(&c[0]);
    acc.c01 = vld1q_f64(&c[2]);
    acc.c02 = vld1q_f64(&c[4]);
    acc.c03 = vld1q_f64(&c[6]);

    acc.c10 = vld1q_f64(&c[m]);
    acc.c11 = vld1q_f64(&c[m + 2]);
    acc.c12 = vld1q_f64(&c[m + 4]);
    acc.c13 = vld1q_f64(&c[m + 6]);

    acc.c20 = vld1q_f64(&c[2*m]);
    acc.c21 = vld1q_f64(&c[2*m + 2]);
    acc.c22 = vld1q_f64(&c[2*m + 4]);
    acc.c23 = vld1q_f64(&c[2*m + 6]);

    acc.c30 = vld1q_f64(&c[3*m]);
    acc.c31 = vld1q_f64(&c[3*m + 2]);
    acc.c32 = vld1q_f64(&c[3*m + 4]);
    acc.c33 = vld1q_f64(&c[3*m + 6]);

    return acc;
}

static inline void store_c4x8(double *c, const int m, const accum4x8_t *acc) {
    vst1q_f64(&c[0], acc->c00);
    vst1q_f64(&c[2], acc->c01);
    vst1q_f64(&c[4], acc->c02);
    vst1q_f64(&c[6], acc->c03);

    vst1q_f64(&c[m], acc->c10);
    vst1q_f64(&c[m + 2], acc->c11);
    vst1q_f64(&c[m + 4], acc->c12);
    vst1q_f64(&c[m + 6], acc->c13);

    vst1q_f64(&c[2*m], acc->c20);
    vst1q_f64(&c[2*m + 2], acc->c21);
    vst1q_f64(&c[2*m + 4], acc->c22);
    vst1q_f64(&c[2*m + 6], acc->c23);

    vst1q_f64(&c[3*m], acc->c30);
    vst1q_f64(&c[3*m + 2], acc->c31);
    vst1q_f64(&c[3*m + 4], acc->c32);
    vst1q_f64(&c[3*m + 6], acc->c33);
}

static inline void outer4x8(
    accum4x8_t *acc,
    double a0,
    double a1,
    double a2,
    double a3,
    float64x2_t b0,
    float64x2_t b1,
    float64x2_t b2,
    float64x2_t b3)
{
    acc->c00 = vfmaq_n_f64(acc->c00, b0, a0);
    acc->c01 = vfmaq_n_f64(acc->c01, b1, a0);
    acc->c02 = vfmaq_n_f64(acc->c02, b2, a0);
    acc->c03 = vfmaq_n_f64(acc->c03, b3, a0);

    acc->c10 = vfmaq_n_f64(acc->c10, b0, a1);
    acc->c11 = vfmaq_n_f64(acc->c11, b1, a1);
    acc->c12 = vfmaq_n_f64(acc->c12, b2, a1);
    acc->c13 = vfmaq_n_f64(acc->c13, b3, a1);

    acc->c20 = vfmaq_n_f64(acc->c20, b0, a2);
    acc->c21 = vfmaq_n_f64(acc->c21, b1, a2);
    acc->c22 = vfmaq_n_f64(acc->c22, b2, a2);
    acc->c23 = vfmaq_n_f64(acc->c23, b3, a2);

    acc->c30 = vfmaq_n_f64(acc->c30, b0, a3);
    acc->c31 = vfmaq_n_f64(acc->c31, b1, a3);
    acc->c32 = vfmaq_n_f64(acc->c32, b2, a3);
    acc->c33 = vfmaq_n_f64(acc->c33, b3, a3);
}

static inline void packa4(const double *a, double *pa, const int k) {
    // pack 4 elements from a into the contiguous packed a
    for(int d = 0; d < k; d++) {
        pa[4*d+0] = a[d];
        pa[4*d+1] = a[k+d];
        pa[4*d+2] = a[2*k+d];
        pa[4*d+3] = a[3*k+d];
    }
}

static inline void kernel4x8(const double *a, const double *b, double *c, // matrix blocks
                             const int k, const int m) {
    accum4x8_t acc = load_c4x8(c, m);
    // 2 lanes x 16 FMAs x 2 FLOPS/FMA = 64 FLOPS per iteration
    // (1 lane x 4 x 8 bytes) + (2 lanes x 4 x 8 bytes) = 96 bytes per iteration
    // 2/3 FLOP/byte (excluding amortized C load/store)
    for(int d = 0; d < k; d++) {
        // load 4 non-contiguous elements from column a[d]
        double a0 = a[d];
        double a1 = a[k+d];
        double a2 = a[2*k+d];
        double a3 = a[3*k+d];
        // load 8 contiguous elements from row b[d]
        float64x2_t b0 = vld1q_f64(&b[d*m]);
        float64x2_t b1 = vld1q_f64(&b[d*m+2]);
        float64x2_t b2 = vld1q_f64(&b[d*m+4]);
        float64x2_t b3 = vld1q_f64(&b[d*m+6]);
        // accumulate outer products
        outer4x8(&acc, a0, a1, a2, a3, b0, b1, b2, b3);
    }
    store_c4x8(c, m, &acc);
}

static inline void kernel4x8_packed(const double *a, const double *b, double *c, 
                                    const int k, const int m) {
    accum4x8_t acc = load_c4x8(c, m);
    const double *ap = a;
    const double *bp = b;
    for(int d = 0; d < k; d++) {
        // load 4 contiguous elements from packed column a[d]
        double a0 = ap[0];
        double a1 = ap[1];
        double a2 = ap[2];
        double a3 = ap[3];
        // load 8 contiguous elements from row b[d]
        float64x2_t b0 = vld1q_f64(bp);
        float64x2_t b1 = vld1q_f64(bp+2);
        float64x2_t b2 = vld1q_f64(bp+4);
        float64x2_t b3 = vld1q_f64(bp+6);
        // accumulate outer products
        outer4x8(&acc, a0, a1, a2, a3, b0, b1, b2, b3);
        ap += 4;
        bp += m;
    }
    store_c4x8(c, m, &acc);
}

// neon blocked matrix multiply
// A (n,k) x B (k,m) -> C (n,m)
void matmul_neon_blocked(const double * restrict a, const double * restrict b, double * restrict c, 
                         const int n, const int k, const int m) {
    // restrict tells the compiler a, b, and c do no overlap (no aliasing)
    const int nR = 4;
    const int mR = 8;
    for(int i = 0; i + nR <= n; i+=nR) {
        for(int j = 0; j + mR <= m; j+= mR) {
            // c[i][j] = sums of outer(a[i][d],b[d][j]) over d
            // pass blocks a[i][:], b[:][j] and c[i][j]
            kernel4x8(&a[i*k], &b[j], &c[i*m+j], k, m);
        }
    }
}

// neon blocked matrix multiply
// A (n,k) x B (k,m) -> C (n,m)
void matmul_neon_blocked_packed(const double * restrict a, const double * restrict b, double * restrict c, 
                         const int n, const int k, const int m) {
    const int nR = 4;
    const int mR = 8;
    double *pa = malloc(4*k*sizeof(double));
    for(int i = 0; i + nR <= n; i+=nR) {
        packa4(&a[i*k], pa, k);
        for(int j = 0; j + mR <= m; j+= mR) {
            // c[i][j] = sums of outer(a[i][d],b[d][j]) over d
            // pass blocks a[i][:], b[:][j] and c[i][j]
            kernel4x8_packed(pa, &b[j], &c[i*m+j], k, m);
        }
    }
    free(pa);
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
