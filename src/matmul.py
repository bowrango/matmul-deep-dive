import torch
import time

torch.set_num_threads(1)

print(torch.get_num_threads())
print(torch.__config__.show())

n = 256
k = 256
m = 256
iters = 100

a = torch.ones((n, k), dtype=torch.float64)
b = torch.ones((k, m), dtype=torch.float64)
c = torch.empty((n, m), dtype=torch.float64)

# warmup
for _ in range(10):
    torch.matmul(a, b, out=c)

start = time.perf_counter()
for _ in range(iters):
    torch.matmul(a, b, out=c)
end = time.perf_counter()

elapsed = (end - start) / iters
gflops = 2.0 * n * k * m / elapsed / 1e9

print(f"{gflops:.2f} GFLOP/s")