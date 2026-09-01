
// Compile for Apple M1 Pro (2021)
// clang main.c ops.c -O3 -std=c2x -arch arm64 -o main

// kernels
#include "ops.h"
// benchmarks
#include <stdio.h>
#include <time.h>

void dotprod_benchmark(dotprod_t *f, dotprod_config_t cgf) {
    // timer
    struct timespec start, end;
    // inputs
    // 2x100000x64-bit ~ 1.6 megabytes
    int n = 100000;
    int iters = 100;
    double a[n];
    double b[n];
    for(int i = 0; i < n; i++) {
        a[i] = 1.0;
        b[i] = 1.0;
    }
    // prevent dead code elimination
    volatile double sink = 0.0;
    // warm up
    sink = f(a,b,n);
    // bench
    clock_gettime(CLOCK_MONOTONIC, &start);
    for(int i = 0; i < iters; i++) {
        sink = f(a,b,n);
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    // report
    // 2n flops
    double elapsed = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    double avg = (elapsed / iters)*1e9;
    printf("%.1f ns\n", avg);
}

void matmul_benchmark(matmul_t *f, matmul_config_t cfg) {
    // timer
    struct timespec start, end;
    // inputs
    int n = cfg.n;
    int k = cfg.k;
    int m = cfg.m;
    int iters = cfg.iters;
    double a[n*k];
    double b[k*m];
    double c[n*m];
    for(int i = 0; i < n*k; i++) {
        a[i] = 1.0;
    }
    for(int i = 0; i < k*m; i++) {
        b[i] = 1.0;
    }
    for(int i = 0; i < n*m; i++) {
        c[i] = 0.0;
    }
    // warm up
    f(a,b,c,n,k,m);
    // bench
    clock_gettime(CLOCK_MONOTONIC, &start);
    for(int i = 0; i < iters; i++) {
        f(a,b,c,n,k,m);
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    // report
    // 2nkm flops
    double elapsed = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9; // seconds
    double gflops = (2.0*n*k*m) / (elapsed/iters) / 1e9;
    printf("%.1f GFlops/s\n", gflops);
}

int main() {

    matmul_config_t mm_cfg = {
        .n = 256,
        .k = 256,
        .m = 256,
        .iters = 100
    };

    matmul_benchmark(matmul, mm_cfg);
    matmul_benchmark(matmul_neon_idj, mm_cfg);
    // TODO handle extra elements
    matmul_benchmark(matmul_neon_blocked, mm_cfg);
    matmul_benchmark(matmul_neon_blocked_packed, mm_cfg);
    matmul_benchmark(matmul_accel, mm_cfg);
    return 0;
}