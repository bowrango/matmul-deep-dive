
// Compile for Apple M1 Pro (2021)
// clang main.c ops.c -O0 -std=c2x -arch arm64 -o main

// kernels
#include "ops.h"
// benchmarks
#include <stdio.h>
#include <time.h>

// vector dot vector -> scalar
typedef double (*mykernel)(const double* a, const double* b, const int N);

void benchmark(mykernel kernel) {
    // timer
    struct timespec start, end;
    // inputs
    int N = 1000;
    int iters = 1000000;
    double a[N];
    double b[N];
    for(int i = 0; i < N; i++) {
        a[i] = 1.0;
        b[i] = 1.0;
    }
    // prevent dead code elimination
    volatile double sink;
    // warm up
    sink = kernel(a,b,N);
    // bench
    clock_gettime(CLOCK_MONOTONIC, &start);
    for(int i = 0; i < iters; i++) {
        sink = kernel(a,b,N);
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    // report
    double elapsed = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    double avg = (elapsed / iters)*1e9;
    printf("%.1f ns\n", avg);
}

int main() {
    benchmark(*dotprod);
    benchmark(*dotprod_neon);
    return 0;
}