
A deep dive into vector operations with ARM NEON intrinsics.

All experiments run on the Apple MacBook M1 Pro (base model, 2021).
```
// build and run benchmarks
clang ops.c main.c -O3 -std=c2x -arch arm64 \
    -DACCELERATE_NEW_LAPACK \
    -framework Accelerate \
    -o main
```

Generate assembly for all the ops.
```
clang ops.c -O3 -std=c2x -arch arm64 \
    -DACCELERATE_NEW_LAPACK \
    -S -o ops.s
```

What data is in each register?
How many loads/stores occur per iteration?
How many independent FMA dependency chains exist?
What data is being reused before returning to cache?
Discuss FLOP performance

Which matrix shapes make this microkernel good?

#### Dot-Product (warmup)

The dot product gets repeated many times during matrix multiplication. First we'll look at the baseline logic block that executes `sum += a[i]*b[i]`
```
ldr	d1, [x10]
ldr	d2, [x10, #24]
ldr	d3, [x11]
ldr	d4, [x11, #24]
fmul	d1, d1, d3
ldur	q3, [x10, #8]
ldur	q5, [x11, #8]
fmul.2d	v3, v3, v5
fmul	d2, d2, d4
fadd	d0, d0, d1
fadd	d0, d0, d3
mov	d1, v3[1]
fadd	d0, d0, d1
fadd	d0, d0, d2
add	x11, x11, #32
add	x10, x10, #32
subs	x12, x12, #4
```
The inputs `a` and `b` are pointer values stored in 64-bit general-purpose X registers, here x10 and x11.  Note that Q and V both indicate 128-bit vector registers, and D indicates the low 64 bits of V. Each iteration processes four elements from each input. For `a`, `ldr d1, [x10]` loads `a[i]`, `ldur q3, [x10, #8]` loads the two doubles `a[i+1]` and `a[i+2]`, and `ldr d2, [x10, #24]` loads `a[i+3]`. Equivalent instructions load the corresponding elements of b. The instructions `fmul d1, d1, d3` and `fmul d2, d2, d4` compute the scalar products `a[i]*b[i]` and `a[i+3]*b[i+3]`, while `fmul.2d v3, v3, v5` performs two element-wise multiplications in parallel for `a[i+1:i+2]*b[i+1:i+2]`. The four `fadd` instructions then add these four products sequentially into the scalar running accumulator held in `d0`. This preserves a single dependency chain through `d0`, despite two of the multiplications being vectorized. Finally, the two `add` instructions advance the `a` and `b` pointers by 32 bytes, equal to four doubles, before the next iteration. The compiler parallelized part of the multiplication but the accumlation remains serial. Since floating-point addition is not associative, clang is being conservative about reassociation.

Now for the NEON dot product kernel. We'll start with the logic block that processes 8 double precision (64-bit) elements from each input vector. This is done using 4 accumulators each with 2 lanes. First, `ldp q4, q5, [x9]` loads 4 double elements from x9 into the 128-bit vector registers q4 and q5. Then, the `#32` byte offset skips these 32/8 = 4 doubles so that q16 and q17 load the remaining 4 elements. Similar commands for x10 load the 8 elements from `b` into the vector registers q6, q7, q18, q19. This kernel uses load pair `ldp` commands instead of the load single `ldr` commands
```
ldp	q4, q5, [x9]
ldp	q6, q7, [x10]
ldp	q16, q17, [x9, #32]
ldp	q18, q19, [x10, #32]
fmla.2d	v0, v6, v4
fmla.2d	v1, v7, v5
fmla.2d	v2, v18, v16
add	w11, w8, #16
fmla.2d	v3, v19, v17
add	w8, w8, #8
add	x9, x9, #64
add	x10, x10, #64
cmp	w11, w2
```
Next, the `fmla.2d` NEON intrinsic performs a fused-multiply-add between corresponding elements, where the 128-bit register is intrepreted as 2 doubles. So `fmla.d2 v0, v6, v4` acts on the loaded inputs q6 and q4, and aggregates the result in the accumulator v0, which was initialized first.

The number of elements `n` and loop index `i` are both 32-bit integers, so they are stored in W registers (the low 32 bits of the corresponding X registers). So, `add w8, w8, #8` increments `i+=8`, while `add x9, x9, #64` and `add x10, x10, #64` advance the array pointers by 64/8 = 8 doubles. The compiler checks whether the next iteration is valid: `cmp w11, w2` checks `i+16 <= n` where `add w11, w8, #16` computes this bound before `i` gets incremented. The remaining assembly reduces the 4 accumulators to a scalar and handles extra elements.

#### Matrix Multiply (baseline)