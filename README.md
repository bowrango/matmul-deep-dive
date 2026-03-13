# matmul-deep-dive

Squeeze matrix-multiply performance on the Apple M1 Pro (base model, 2021)

The Apple M1 Pro CPU cores support 128-bit NEON SIMD fused-multiply-add (FMA) instructions. They can achieve 8 FLOPs (4 FP32 x 2) per cycle and have a clock frequency of 3.2 GHz. The performance cores can execute 2 SIMD instructions per cycle, whereas the efficiency cores have roughly half the SIMD throughput. Therefore, the max theoretical performance is around
```
performance-core FLOPs = 6 × (4 lanes × 2 FMA × 2) × 3.2 GHz = 307 GFLOPs
efficiency-core FLOPs ≈ 2 × (4 lanes × 2 FMA × 1) × 3.2 GHz ≈ 51 GFLOPs
Total ≈ 358 GFLOPs FP32
```

L1 Cache (KB) 128(P)/64(E)
L2 Cache (MB) 12(P)/4(E)


```bash
clang++ matmuls.cpp -std=c++17 -o matmuls -O3 -march=native -ffast-math
```