#include "matrix.h"

#include <chrono>
#include <iostream>
#include <iomanip>
#include <cassert>

#include <arm_neon.h>

template<typename Func>
void benchmark(const char* name, Func f, size_t M, size_t N, size_t K)
{
    using clock = std::chrono::high_resolution_clock;

    auto start = clock::now();
    f();
    auto end = clock::now();

    double seconds = std::chrono::duration<double>(end - start).count();
    double flops = 2.0 * M * N * K;
    double gflops = flops / seconds / 1e9;

    std::cout << std::fixed << std::setprecision(2)
          << name << ": "
          << "Time: " << seconds*1000 << " ms "
          << "GFLOPs: " << gflops
          << "\n";
}

// Level 1 matmul (baseline)
void mm_lvl1(const Matrix<double>& A, const Matrix<double>& B, Matrix<double>& C) {
    // A is accessed sequentially (good spatial locality)
    // B is accessed with huge stride (bad spatial locality).
    auto N = A.rows();
    auto K = A.cols();
    auto M = B.cols();
    for(size_t i = 0; i < N; ++i) {
        for(size_t j = 0; j < M; ++j) {
            for(size_t k = 0; k < K; ++k) {
                C(i,j) += A(i,k)*B(k,j);
            }
        }
    }
}

// Level 2 matmul (baseline with swapped loops)
void mm_lvl2(const Matrix<double>& A, const Matrix<double>& B, Matrix<double>& C) {
    // A is independent of j-index and gets reused (good spatial locality)
    // B is accessed sequentially (good spatial locality)
    auto N = A.rows();
    auto K = A.cols();
    auto M = B.cols();
    for(size_t i = 0; i < N; ++i) {
        for(size_t k = 0; k < K; ++k) {
            for(size_t j = 0; j < M; ++j) {
                C(i,j) += A(i,k)*B(k,j);
            }
        }
    }
}

namespace ikernels {
// Level 3 kernel (baseline tiling)
template<size_t BLOCK>
inline void mm_lvl3_kernel(const double* a, const double* mb, double* c, size_t M, size_t K) {
    for(size_t i = 0; i < BLOCK; ++i, c += M, a += K) {
        const double* b = mb;
        for(size_t k = 0; k < BLOCK; ++k, b+=M) {
            for(size_t j = 0; j < BLOCK; ++j) {
                c[j] += a[k]*b[j];
            }
        }
    }
}

// Level 4 kernel (vectorized SIMD)
template<size_t BLOCK>
inline void mm_lvl4_kernel(const double* a, const double* mb, double* c, size_t M, size_t K) {
    constexpr int simd_width = 2; // 2 doubles per vector
    for(size_t i = 0; i < BLOCK; ++i, c += M, a += K) {
        const double* b = mb;
        for(size_t k = 0; k < BLOCK; ++k, b += M) {
            float64x2_t a_vec = vdupq_n_f64(a[k]);
            size_t j = 0;
            for(; j + simd_width <= BLOCK; j += simd_width) {
                float64x2_t b_vec = vld1q_f64(&b[j]);
                float64x2_t c_vec = vld1q_f64(&c[j]);
                c_vec = vmlaq_f64(c_vec, b_vec, a_vec);
                vst1q_f64(&c[j], c_vec);
            }
        }
    }
}

// Level 5 kernel (4x4 register blocking)
inline void mm_lvl5_kernel(
    const double* __restrict A,
    const double* __restrict B,
    double* __restrict C,
    size_t lda,
    size_t ldb,
    size_t ldc,
    size_t K)
{
    // Load 4x4 C tile into registers (4 rows x 2 SIMD lanes each)
    // All 8 accumulators are loaded, held for the K loop, then written back at exit
    float64x2_t c00 = vld1q_f64(C);
    float64x2_t c01 = vld1q_f64(C + 2);

    float64x2_t c10 = vld1q_f64(C + ldc);
    float64x2_t c11 = vld1q_f64(C + ldc + 2);

    float64x2_t c20 = vld1q_f64(C + 2*ldc);
    float64x2_t c21 = vld1q_f64(C + 2*ldc + 2);

    float64x2_t c30 = vld1q_f64(C + 3*ldc);
    float64x2_t c31 = vld1q_f64(C + 3*ldc + 2);

    for(size_t k = 0; k < K; ++k) {
        // One row of B: 4 consecutive doubles split into two 2-wide SIMD vectors
        float64x2_t b0 = vld1q_f64(B + k*ldb);
        float64x2_t b1 = vld1q_f64(B + k*ldb + 2);

        // Broadcast each A scalar to both lanes, then FMA into all 8 C accumulators
        float64x2_t a0 = vdupq_n_f64(A[k]);
        float64x2_t a1 = vdupq_n_f64(A[lda + k]);
        float64x2_t a2 = vdupq_n_f64(A[2*lda + k]);
        float64x2_t a3 = vdupq_n_f64(A[3*lda + k]);

        c00 = vfmaq_f64(c00, a0, b0);
        c01 = vfmaq_f64(c01, a0, b1);

        c10 = vfmaq_f64(c10, a1, b0);
        c11 = vfmaq_f64(c11, a1, b1);

        c20 = vfmaq_f64(c20, a2, b0);
        c21 = vfmaq_f64(c21, a2, b1);

        c30 = vfmaq_f64(c30, a3, b0);
        c31 = vfmaq_f64(c31, a3, b1);
    }

    // Write back the 4x4 C tile
    vst1q_f64(C, c00);
    vst1q_f64(C + 2, c01);

    vst1q_f64(C + ldc, c10);
    vst1q_f64(C + ldc + 2, c11);

    vst1q_f64(C + 2*ldc, c20);
    vst1q_f64(C + 2*ldc + 2, c21);

    vst1q_f64(C + 3*ldc, c30);
    vst1q_f64(C + 3*ldc + 2, c31);
}

}

// Level 3 matmul (baseline with swapped loops and tiling)
void mm_lvl3(const Matrix<double>& A, const Matrix<double>& B, Matrix<double>& C) {
    // The i-k-j loop order in mm_lvl2 already accesses B sequentially and keeps A[i][k] in a
    // register across all j, so tiling adds no locality benefit. The block-iteration overhead
    // makes lvl3 slightly slower than lvl2; with BLOCK=N the two are equivalent.
    auto N = A.rows();
    auto K = A.cols();
    auto M = B.cols();
    constexpr auto BLOCK = 512;
    // Iterate over blocks
    for(size_t ib = 0; ib < N; ib += BLOCK) {
        for(size_t kb = 0; kb < K; kb += BLOCK) {
            for(size_t jb = 0; jb < M; jb += BLOCK) {
                const double* a  = &A(ib, kb);
                const double* mb = &B(kb, jb);
                double* c        = &C(ib, jb);
                // Iterate over tiles
                ikernels::mm_lvl3_kernel<BLOCK>(a, mb, c, M, K);
            }
        }
    }
}

// Level 5 matmul (register blocking + cache tiling)
// Cache tiling ensures the B tile B[kb:kb+BLOCK_K][jb:jb+BLOCK_J] (~32 KB) fits in L1 and is
// reused across all N/4 row groups before being evicted. For each (kb, jb) pair, we sweep all
// i-groups: each A slice A[i:i+4][kb:kb+BLOCK_K] (~2 KB) is also L1-resident, and the 4x4 C
// tile is held entirely in registers by the kernel. Without K-tiling the full B matrix (8 MB)
// would be re-read from DRAM once per row group.
void mm_lvl5(const Matrix<double>& A, const Matrix<double>& B, Matrix<double>& C) {
    auto N = A.rows();
    auto K = A.cols();
    auto M = B.cols();
    constexpr size_t BLOCK_K = 64; // A slice: 4*64*8 = 2 KB; B tile: 64*64*8 = 32 KB → both fit in L1
    constexpr size_t BLOCK_J = 64;
    for (size_t kb = 0; kb < K; kb += BLOCK_K) {
        for (size_t jb = 0; jb < M; jb += BLOCK_J) {
            // B[kb:kb+BLOCK_K][jb:jb+BLOCK_J] stays in L1 for all i iterations below
            for (size_t i = 0; i < N; i += 4) {
                for (size_t j = jb; j < jb + BLOCK_J; j += 4) {
                    ikernels::mm_lvl5_kernel(&A(i, kb), &B(kb, j), &C(i, j), K, M, M, BLOCK_K);
                }
            }
        }
    }
}



int main() {
    
using T = double;
size_t N = 1024;

Matrix<T> A(N,N,-1.0,1.0);
Matrix<T> B(N,N,-1.0,1.0);
Matrix<T> C(N,N,0.0);

benchmark("lvl1", [&](){mm_lvl1(A,B,C);}, N, N, N);
benchmark("lvl2", [&](){mm_lvl2(A,B,C);}, N, N, N);
benchmark("lvl3", [&](){mm_lvl3(A,B,C);}, N, N, N);

benchmark("lvl5", [&](){mm_lvl5(A,B,C);}, N, N, N);
    
return 0;

}