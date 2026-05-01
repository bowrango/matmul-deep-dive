N = 1024;
A = rand(N, N);
B = rand(N, N);

tic;
C = A * B;
t = toc;

flops = 2 * N^3;
gflops = flops / t / 1e9;

fprintf('Time: %.2f ms  GFLOPs: %.2f\n', t * 1000, gflops);
