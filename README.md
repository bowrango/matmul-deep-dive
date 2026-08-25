
```
// generate kernel assembly
clang ops.c -O3 -std=c2x -arch arm64 -S -o ops.s
```

```
// build and run benchmarks
clang ops.c main.c -O3 -std=c2x -arch arm64 -o main & ./main
```