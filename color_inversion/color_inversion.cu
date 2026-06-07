#include <cuda_runtime.h>
#include <stdlib.h>
#include <stdio.h>
#include <vector>

/*
 * 各个 Kernel 的处理语义：
 * - invert_naive 和 invert_stride 将图像视为字节数组，反转 RGBA
 *   全部通道，其中包括 Alpha 通道。
 * - invert_rgba_uchar4 和 invert_2D 只反转 RGB，保留 Alpha 通道。
 *
 * 因此，前两个 Kernel 与下方正确性测试使用的 RGB-only 参考结果不一致。
 * 只有当各个 Kernel 处理相同通道和相同数据量时，性能对比才公平。
 */

__global__ void invert_naive(unsigned char *image, int N)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N)
    {
        image[tid] = 255 - image[tid];
    }
}

__global__ void invert_stride(unsigned char *image, int N)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = gridDim.x * blockDim.x;

    for (int i = tid; i < N; i += stride)
    {
        image[i] = ~image[i];
    }
}

__global__ void invert_rgba_uchar4(unsigned char *image, int N)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = gridDim.x * blockDim.x;

    uchar4 *img4 = (uchar4 *)image;
    for (int i = tid; i < N; i += stride)
    {
        uchar4 p = img4[i];
        p.x = 255 - p.x;
        p.y = 255 - p.y;
        p.z = 255 - p.z;

        img4[i] = p;
    }
}

__global__ void invert_2D(unsigned char *image, int height, int width)
{
    int row = threadIdx.x + blockIdx.x * blockDim.x;
    int col = threadIdx.y + blockIdx.y * blockDim.y;

    if (row < height && col < width)
    {
        int idx = (row * width + col) * 4;
        image[idx + 0] = 255 - image[idx + 0];
        image[idx + 1] = 255 - image[idx + 1];
        image[idx + 2] = 255 - image[idx + 2];
    }
}

template <typename T>
float run_bench(const char *name, T func, size_t bytes, int iterations = 100)
{
    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    func();
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    for (int i = 0; i < iterations; i++)
    {
        func();
    }
    cudaEventRecord(end);
    cudaEventSynchronize(end);

    float ms;
    cudaEventElapsedTime(&ms, start, end);

    double gb_s = ((double)bytes * 2.0 * iterations) / (ms * 1e6);

    printf("%-18s : %6.2f GB/s | Avg: %.4f ms\n", name, gb_s, ms / iterations);

    cudaEventDestroy(start);
    cudaEventDestroy(end);
    return ms / iterations;
}

template <typename T>
bool verify(const char *name, const std::vector<unsigned char> &input,
            const std::vector<unsigned char> &reference,
            unsigned char *device_image, size_t bytes, T func)
{
    cudaMemcpy(device_image, input.data(), bytes, cudaMemcpyHostToDevice);
    func();
    cudaDeviceSynchronize();

    std::vector<unsigned char> output(input.size());
    cudaMemcpy(output.data(), device_image, bytes, cudaMemcpyDeviceToHost);

    for (size_t i = 0; i < output.size(); ++i)
    {
        if (output[i] != reference[i])
        {
            printf("FAIL: %-18s mismatch at %zu: actual=%u, expected=%u\n",
                   name, i, (unsigned int)output[i],
                   (unsigned int)reference[i]);
            return false;
        }
    }

    printf("PASS: %s\n", name);
    return true;
}

int main()
{
    int device = 7;
    cudaSetDevice(device);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    printf("Device: %s\n\n", prop.name);

    const int test_height = 37;
    const int test_width = 53;
    const int test_pixels = test_height * test_width;
    const size_t test_bytes = test_pixels * 4 * sizeof(unsigned char);

    std::vector<unsigned char> input(test_bytes);
    std::vector<unsigned char> reference(test_bytes);
    for (size_t i = 0; i < test_bytes; ++i)
        input[i] = (unsigned char)((i * 37 + 11) % 256);

    reference = input;
    for (int i = 0; i < test_pixels; ++i)
    {
        reference[i * 4 + 0] = 255 - reference[i * 4 + 0];
        reference[i * 4 + 1] = 255 - reference[i * 4 + 1];
        reference[i * 4 + 2] = 255 - reference[i * 4 + 2];
    }

    unsigned char *device_image;
    cudaMalloc(&device_image, test_bytes);

    const int threads = 256;
    const int sm_count = prop.multiProcessorCount;
    dim3 block_2d(16, 16);
    dim3 grid_2d((test_height + block_2d.x - 1) / block_2d.x,
                 (test_width + block_2d.y - 1) / block_2d.y);

    bool all_ok = true;
    all_ok &= verify("invert_naive", input, reference, device_image, test_bytes,
                     [&]()
                     {
                         invert_naive<<<(test_bytes + threads - 1) / threads,
                                        threads>>>(device_image, test_bytes);
                     });
    all_ok &= verify("invert_stride", input, reference, device_image, test_bytes,
                     [&]()
                     {
                         invert_stride<<<sm_count, threads>>>(
                             device_image, test_pixels);
                     });
    all_ok &= verify("invert_rgba_uchar4", input, reference, device_image,
                     test_bytes,
                     [&]()
                     {
                         invert_rgba_uchar4<<<sm_count, threads>>>(
                             device_image, test_pixels);
                     });
    all_ok &= verify("invert_2D", input, reference, device_image, test_bytes,
                     [&]()
                     {
                         invert_2D<<<grid_2d, block_2d>>>(
                             device_image, test_height, test_width);
                     });
    cudaFree(device_image);

    const int height = 4096;
    const int width = 4096;
    const int pixels = height * width;
    const size_t bytes = (size_t)pixels * 4 * sizeof(unsigned char);
    cudaMalloc(&device_image, bytes);

    dim3 bench_grid_2d((height + block_2d.x - 1) / block_2d.x,
                       (width + block_2d.y - 1) / block_2d.y);

    printf("\n图像大小: %d x %d\n", height, width);
    float ms_naive = run_bench(
        "invert_naive",
        [&]()
        {
            invert_naive<<<(bytes + threads - 1) / threads, threads>>>(
                device_image, bytes);
        },
        bytes);
    float ms_stride = run_bench(
        "invert_stride",
        [&]()
        {
            invert_stride<<<sm_count, threads>>>(device_image, pixels);
        },
        pixels * 3);
    float ms_rgba = run_bench(
        "invert_rgba_uchar4",
        [&]()
        {
            invert_rgba_uchar4<<<sm_count, threads>>>(device_image, pixels);
        },
        pixels * 3);
    float ms_2d = run_bench(
        "invert_2D",
        [&]()
        {
            invert_2D<<<bench_grid_2d, block_2d>>>(
                device_image, height, width);
        },
        pixels * 3);

    printf("\nSpeedup vs invert_naive:\n");
    printf("  invert_stride:      %.2fx\n", ms_naive / ms_stride);
    printf("  invert_rgba_uchar4: %.2fx\n", ms_naive / ms_rgba);
    printf("  invert_2D:          %.2fx\n", ms_naive / ms_2d);

    cudaFree(device_image);
    printf("\n%s\n", all_ok ? "All tests passed." : "Verification FAILED.");
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
