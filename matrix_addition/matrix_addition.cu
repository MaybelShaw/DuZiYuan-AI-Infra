#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

__global__ void add_naive(const float *__restrict__ A, const float *__restrict__ B, float *__restrict__ C, int N)
{
    int total = N * N;
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx < total)
    {
        C[idx] = A[idx] + B[idx];
    }
}

__global__ void add_grid_stride_scalar(const float *__restrict__ A, const float *__restrict__ B, float *__restrict__ C, int N)
{
    int total = N * N;
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < total; i += stride)
    {
        C[i] = A[i] + B[i];
    }
}

__global__ void add_grid_stride_vec4(const float *__restrict__ A, const float *__restrict__ B, float *__restrict__ C, int N)
{
    int total = N * N;
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    int stride = blockDim.x * gridDim.x;

    const float4 *A4 = reinterpret_cast<const float4 *>(A);
    const float4 *B4 = reinterpret_cast<const float4 *>(B);
    float4 *C4 = reinterpret_cast<float4 *>(C);

    int num_vec = total / 4;
    for (int i = idx; i < num_vec; i += stride)
    {
        float4 a = __ldg(A4 + i);
        float4 b = __ldg(B4 + i);
        float4 c;
        c.x = a.x + b.x;
        c.y = a.y + b.y;
        c.z = a.z + b.z;
        c.w = a.w + b.w;
        C4[i] = c;
    }

    int rem = num_vec * 4;
    for (int i = rem + idx; i < total; i += stride)
    {
        C[i] = A[i] + B[i];
    }
}

__global__ void add_2d_grid_stride(const float *A, const float *B, float *C, int N)
{
    int row = threadIdx.y + blockIdx.y * blockDim.y;
    int col = threadIdx.x + blockIdx.x * blockDim.x;
    int stride_y = blockDim.y * gridDim.y;
    int stride_x = blockDim.x * gridDim.x;

    for (int r = row; r < N; r += stride_y)
        for (int c = col; c < N; c += stride_x)
            C[r * N + c] = A[r * N + c] + B[r * N + c];
}

// 辅助函数：理论带宽（GB/s）
float theo_bw_GBs(int dev)
{
    int clock_kHz, bus_width;
    cudaDeviceGetAttribute(&clock_kHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, dev);
    return (2.0f * clock_kHz * 1000.0f * (bus_width / 8)) / 1e9f;
}

// 辅助函数：benchmark
typedef void (*kernel_fn)(const float *, const float *, float *, int);
float bench(kernel_fn fn, dim3 grid, dim3 block, const float *dA, const float *dB, float *dC, int N, int warmup, int iters, cudaStream_t s = 0)
{
    for (int i = 0; i < warmup; i++)
        fn<<<grid, block>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();

    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);
    cudaEventRecord(start, s);
    for (int i = 0; i < iters; i++)
        fn<<<grid, block>>>(dA, dB, dC, N);
    cudaEventRecord(end, s);
    cudaEventSynchronize(end);
    float ms;
    cudaEventElapsedTime(&ms, start, end);
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    return ms / iters;
}

// 辅助函数：验证
bool verify(const float *ref, const float *out, int N)
{
    int total = N * N;
    for (int i = 0; i < total; i++)
    {
        if (fabsf(ref[i] - out[i]) > 1e-5f)
        {
            printf("  mismatch at %d: %f vs %f\n", i, ref[i], out[i]);
            return false;
        }
    }
    return true;
}

int main()
{
    int dev = 0;
    cudaSetDevice(dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    float peak_bw = theo_bw_GBs(dev);

    const int N = 4096;
    const int total = N * N;
    size_t bytes = total * sizeof(float);
    int warmup = 5, iters = 10;

    // 主机数据
    float *hA = (float *)malloc(bytes);
    float *hB = (float *)malloc(bytes);
    float *hRef = (float *)malloc(bytes);
    float *hC = (float *)malloc(bytes);
    for (int i = 0; i < total; i++)
    {
        hA[i] = (float)(rand() % 100) / 10.0f;
        hB[i] = (float)(rand() % 100) / 10.0f;
        hRef[i] = hA[i] + hB[i];
    }

    // 设备内存
    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes);
    cudaMalloc(&dB, bytes);
    cudaMalloc(&dC, bytes);
    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);

    printf("Device: %s  |  Peak BW: %.0f GB/s  |  %dx%d (%dM elements)\n\n", prop.name, peak_bw, N, N, total / (1024 * 1024));

    int sm_count = prop.multiProcessorCount;

    // 启动参数
    const int block_1d = 256;
    dim3 grid_naive((total + block_1d - 1) / block_1d);
    dim3 grid_gs(sm_count * 8);

    // 二维 Grid‑Stride： 8x8 个 block，每个 block 16x16 线程
    dim3 grid_2d(8, 8);
    dim3 block_2d(16, 16);

    // 运行
    const int K = 4;
    float ms[K], bw[K];
    bool ok[K];

    // 1) Naive
    ms[0] = bench(add_naive, grid_naive, block_1d, dA, dB, dC, N, warmup, iters);
    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
    ok[0] = verify(hRef, hC, N);
    bw[0] = (3.0 * bytes) / (ms[0] * 1e6);

    // 2) Grid‑Stride scalar
    ms[1] = bench(add_grid_stride_scalar, grid_gs, block_1d, dA, dB, dC, N, warmup, iters);
    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
    ok[1] = verify(hRef, hC, N);
    bw[1] = (3.0 * bytes) / (ms[1] * 1e6);

    // 3) Grid‑Stride float4
    ms[2] = bench(add_grid_stride_vec4, grid_gs, block_1d, dA, dB, dC, N, warmup, iters);
    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
    ok[2] = verify(hRef, hC, N);
    bw[2] = (3.0 * bytes) / (ms[2] * 1e6);

    // 4) 二维 Grid‑Stride
    ms[3] = bench(add_2d_grid_stride, grid_2d, block_2d, dA, dB, dC, N, warmup, iters);
    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
    ok[3] = verify(hRef, hC, N);
    bw[3] = (3.0 * bytes) / (ms[3] * 1e6);

    // ---------- 输出结果 ----------
    printf("%-28s  Time(ms)   BW(GB/s)   %%Peak\n", "Kernel");
    printf("--------------------------------------------"
           "------------------\n");
    printf("%-28s  %7.4f    %7.1f    %5.1f\n", "1D Naive", ms[0], bw[0], bw[0] / peak_bw * 100);
    printf("%-28s  %7.4f    %7.1f    %5.1f\n", "1D Grid-Stride scalar", ms[1], bw[1], bw[1] / peak_bw * 100);
    printf("%-28s  %7.4f    %7.1f    %5.1f\n", "1D Grid-Stride float4", ms[2], bw[2], bw[2] / peak_bw * 100);
    printf("%-28s  %7.4f    %7.1f    %5.1f\n", "2D Grid-Stride scalar", ms[3], bw[3], bw[3] / peak_bw * 100);

    printf("\nSpeedup vs 1D Naive:\n");
    printf("  1D Grid-Stride scalar:  %.2fx\n", ms[0] / ms[1]);
    printf("  1D Grid-Stride float4:  %.2fx\n", ms[0] / ms[2]);
    printf("  2D Grid-Stride scalar:  %.2fx\n", ms[0] / ms[3]);

    bool all_ok = true;
    for (int i = 0; i < K; ++i)
        all_ok = all_ok && ok[i];
    printf("\n%s\n", all_ok ? "All kernels verified OK." : "Verification FAILED.");

    // 清理
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    free(hA);
    free(hB);
    free(hRef);
    free(hC);
    return 0;
}