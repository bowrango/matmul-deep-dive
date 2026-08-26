
A deep dive into vector operations with ARM NEON intrinsics

```
// build and run benchmarks
clang ops.c main.c -O3 -std=c2x -arch arm64 -o main & ./main
```

Generate assembly for the NEON dot product
```
clang ops.c -O3 -std=c2x -arch arm64 -S -o ops.s
```
We'll start with the assembly that executes one for-loop iteration to process 8 double precision (64-bit) elements from each input vector. This is done using 4 accumulators each with 2 lanes. The inputs `a` and `b` get passed as 64-bit pointers, which are stored in the general purpose X register (here x9 and x10). First, `ldp q4, q5, [x9]` loads 4 double elements from x9 into the 128-bit vector registers q4 and q5. Then, the `#32` byte offset skips these 32/8 = 4 doubles so that q16 and q17 load the remaining 4 elements. Similar commands for x10 load the 8 elements from `b` into the vector registers q6, q7, q18, q19.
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
Next, the `fmla.2d` NEON intrinsic performs a fused-multiply-add between corresponding elements, where the 128-bit register is intrepreted as 2 doubles. The Q and V both indicate vector registers, so `fmla.d2 v0, v6, v4` acts on the loaded inputs q6 and q4, and aggregates the result in the accumulator v0, which was initialized first.

The number of elements `n` and loop index `i` are both 32-bit integers, so they are stored in W registers (the low 32 bits of the corresponding X registers). So, `add w8, w8, #8` increments `i+=8`, while `add x9, x9, #64` and `add x10, x10, #64` advance the array pointers by 64/8 = 8 doubles. The compiler checks whether the next iteration is valid: `cmp w11, w2` checks `i+16 <= n` where `add w11, w8, #16` computes this bound before `i` gets incremented.