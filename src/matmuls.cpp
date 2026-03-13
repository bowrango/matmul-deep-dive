#include "matrix.h"

#include <chrono>
#include <iostream>
#include <cassert>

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

    std::cout <<name<<": "<<"Time: "<<seconds*1000<<"ms "<<"GFLOPs: "<<gflops<<"\n";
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

// Level 3 matmul (baseline with swapped loops and tiling)
void mm_lvl3(const Matrix<double>& A, const Matrix<double>& B, Matrix<double>& C) {
    // A is independent of j-index and gets reused (good spatial locality)
    // B is accessed sequentially (good spatial locality)
    auto N = A.rows();
    auto K = A.cols();
    auto M = B.cols();
    constexpr auto BLOCK = 512;
    assert(N % BLOCK == 0);
    // Iterate over blocks
    for(size_t ib = 0; ib < N; ib += BLOCK) {
        for(size_t kb = 0; kb < K; kb += BLOCK) {
            for(size_t jb = 0; jb < M; jb += BLOCK) {
                const double* a  = &A(ib, kb);
                const double* mb = &B(kb, jb);
                double* c        = &C(ib, jb);
                // Iterate over tiles
                for(size_t i = 0; i < BLOCK; ++i, c += M, a += K) {
                    const double* b = mb;
                    for(size_t k = 0; k < BLOCK; ++k, b += M) {
                        for(size_t j = 0; j < BLOCK; ++j) {
                            c[j] += a[k] * b[j];
                        }
                    }
                }
            }
        }
    }
}

template<int BLOCK>
void mm_lvl3_kernel(const double* a, const double* mb, double* c, size_t M, size_t K) {
    for(size_t i = 0; i < BLOCK; ++i, c += M, a += K) {
        const double* b = mb;
        for(size_t k = 0; k < BLOCK; ++k, b+=M) {
            for(size_t j = 0; j < BLOCK; ++j) {
                c[j] += a[k]*b[j];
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
    
return 0;

}