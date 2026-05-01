# matmul-deep-dive

A walk through matrix-multiply optimizations on the Apple M1 Pro (2021, base model), from a naive triple loop to a register-blocked NEON kernel. Each level looks at the generated assembly to explain why the change moves the needle.

## Hardware

Apple M1 Pro performance cores run 128-bit NEON SIMD with FMA at 3.2 GHz, and can issue two SIMD instructions per cycle. For FP32 that gives a peak of roughly

```
6 P-cores × 4 lanes × 2 FLOPs/FMA × 2 issue × 3.2 GHz ≈ 307 GFLOPS
```

This code uses `double`, so the FP64 peak is roughly half (~154 GFLOPS on P-cores).

Cache: L1 128 KB (P) / 64 KB (E); L2 12 MB (P) / 4 MB (E).

## Build and run

From `src/`:
```bash
clang++ -std=c++17 -DNDEBUG -O3 -march=native -ffast-math matmuls.cpp -o matmuls
./matmuls
```

To inspect the generated assembly:
```bash
bash asm.sh                       # writes matmuls.asm
grep -A60 mm_lvl1 matmuls.asm
```

## lvl1 — Baseline

```bash
grep -A200 "<mm_lvl1" matmuls.asm | grep -A20 "fmla.2d"
```

The compiler auto-vectorizes the k-loop into a single dot product. A loads contiguously; B loads at stride M, missing cache on every column. Four 2-wide FMAs accumulate in parallel, then reduce to a scalar:

```
ldp  q4, q5,   [x6, #-32]     ; load A[i][k..k+7] — 8 consecutive doubles (good)
ldp  q16, q17, [x7, #-32]     ; load B[k..k+7][j] — 8 doubles, stride M apart (bad: cache miss)
fmla.2d  v1, v16, v4          ; v1 += B[k..k+1][j] * A[i][k..k+1]  (2 doubles at once)
fmla.2d  v0, v17, v5          ; ... repeat for next pair
...
fadd.2d  v0, v0, v1           ; partial horizontal sum
faddp.2d d0,  v0              ; final horizontal sum → scalar C[i][j]
str  d0, [x17, x5, lsl #3]    ; store one scalar output
```

The `faddp.2d` reveals what's happening: vectorization is speeding up the reduction, not the output count — one C[i][j] per pass, with a full column of B reread every time.

## lvl2 — Loop reorder

```bash
grep -A170 "<mm_lvl2" matmuls.asm | grep -A15 "ld1r.2d"
```

Swapping the j and k loops makes A[i][k] invariant in the inner loop and B[k][j..j+8] sequential. The compiler now vectorizes j, computing 8 outputs per k step:

```
ld1r.2d  { v0 }, [x25]        ; broadcast scalar A[i][k] to all lanes of v0
ldp  q1, q2, [x25, #-32]      ; load B[k][j..j+3]  — 4 consecutive doubles
ldp  q3, q4, [x25], #64       ; load B[k][j+4..j+7] — 4 more consecutive doubles
ldp  q5, q6, [x26, #-32]      ; load C[i][j..j+3]
ldp  q7, q16, [x26]           ; load C[i][j+4..j+7]
fmla.2d  v5, v1, v0            ; C[j..j+1]   += A[i][k] * B[k][j..j+1]
fmla.2d  v6, v2, v0            ; C[j+2..j+3] += ...
fmla.2d  v7, v3, v0            ; C[j+4..j+5] += ...
fmla.2d  v16, v4, v0           ; C[j+6..j+7] += ...
stp  q5, q6, [x26, #-32]      ; store 4 doubles back
stp  q7, q16, [x26], #64      ; store 4 more
```

All 8 outputs accumulate independently across k, and A, B, and C all stride sequentially within a row. No reduction needed.

## lvl3 — Tiling

```bash
grep -A145 "<mm_lvl3" matmuls.asm | grep -A15 "ld1r.2d"
```

The kernel's j-loop vectorizes identically to lvl2 — same `ld1r.2d` + `fmla.2d` × 4 sequence. Tiling adds no locality benefit here because i-k-j already streams sequentially through memory; the block bookkeeping makes lvl3 slightly slower than lvl2.

```
ld1r.2d  { v0 }, [x3]         ; broadcast A tile element a[k] to all lanes
ldp  q1, q2, [x3]             ; load 4 B tile doubles
ldp  q3, q4, [x3, #32]        ; load 4 more
ldp  q5, q6, [x3]             ; load 4 C tile doubles
ldp  q7, q16, [x3, #32]       ; load 4 more
fmla.2d  v5, v1, v0            ; C tile += A * B tile  (×4)
fmla.2d  v6, v2, v0
fmla.2d  v7, v3, v0
fmla.2d  v16, v4, v0
stp  q5, q6, [x3]             ; store C tile
stp  q7, q16, [x3, #32]
```

A scalar fallback (`fmadd d0, d1, d0, d2`) handles aliased and boundary cases.

## lvl5 — Register blocking and cache tiling

```bash
grep -A90 "<mm_lvl5" matmuls.asm | grep -B2 -A30 "fmla.2d.*\[0\]"
```

The 4×4 C tile loads into 8 NEON registers (v0–v7) once, accumulates across all BLOCK_K=64 iterations, and stores back once. The compiler folds the scalar broadcast (`vdupq_n_f64`) into an indexed-lane FMA (`fmla.2d vC, vB, vA[0]`), eliminating a separate `ld1r`:

```
; Load the 4×4 C tile once (8 SIMD vectors = 4 rows × 2 vectors per row)
ldp  q0, q1, [x21]            ; C[i][j..j+3]
ldp  q2, q3, [x22]            ; C[i+1][j..j+3]
ldp  q4, q5, [x23]            ; C[i+2][j..j+3]
ldp  q6, q7, [x24]            ; C[i+3][j..j+3]

; Inner k-loop (runs BLOCK_K=64 times, no C loads/stores inside)
ldp  q16, q21, [x30, #-16]    ; B[k][j..j+3] as two 2-wide vectors
ldr  d17, [x28, x20]          ; A[i][k]   — scalar into D reg (lower half of V reg)
ldr  d18, [x27, x20]          ; A[i+1][k]
ldr  d19, [x26, x20]          ; A[i+2][k]
ldr  d20, [x25, x20]          ; A[i+3][k]
fmla.2d  v0, v16, v17[0]      ; C[i][j..j+1]   += A[i][k] * B[k][j..j+1]   — v17[0] broadcasts lane 0
fmla.2d  v1, v21, v17[0]      ; C[i][j+2..j+3] += A[i][k] * B[k][j+2..j+3]
fmla.2d  v2, v16, v18[0]      ; C[i+1][j..j+1] += A[i+1][k] * ...
...                            ; (8 FMAs total per k step)

; Store the 4×4 C tile once
stp  q0, q1, [x21]
stp  q2, q3, [x22]
stp  q4, q5, [x23]
stp  q6, q7, [x24]
```

`vN[0]` broadcasts lane 0 of a D-register load, merging the broadcast and multiply into one instruction (vs lvl2's separate `ld1r.2d` + `fmla.2d`). K-tiling at BLOCK_K=64 keeps the 32 KB B-tile (64×64×8) resident in L1 across all 256 i-groups, avoiding the 8 MB B-matrix re-read that makes the untiled version memory-bound.
