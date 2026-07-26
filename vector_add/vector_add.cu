#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t error = (call);                                          \
        if (error != cudaSuccess) {                                          \
            std::cerr << "CUDA 错误：" << cudaGetErrorString(error)           \
                      << "\n发生位置：" << __FILE__                           \
                      << ":" << __LINE__ << '\n';                             \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

// 基础版本：一个线程处理一个元素
__global__ void add_kernel(
    const float* A,
    const float* B,
    float* C,
    int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

// Grid-Stride Loop 版本：一个线程处理多个元素
__global__ void add_kernel_v2(
    const float* A,
    const float* B,
    float* C,
    int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (int i = idx; i < N; i += stride) {
        C[i] = A[i] + B[i];
    }
}

// float4 向量化版本：一个线程每次处理四个元素
__global__ void add_kernel_v3(
    const float* A,
    const float* B,
    float* C,
    int N)
{
    const float4* A4 =
        reinterpret_cast<const float4*>(A);

    const float4* B4 =
        reinterpret_cast<const float4*>(B);

    float4* C4 =
        reinterpret_cast<float4*>(C);

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    // 完整 float4 的数量
    int vector_count = N / 4;

    for (int i = idx; i < vector_count; i += stride) {
        float4 a = A4[i];
        float4 b = B4[i];

        float4 c;

        c.x = a.x + b.x;
        c.y = a.y + b.y;
        c.z = a.z + b.z;
        c.w = a.w + b.w;

        C4[i] = c;
    }

    // 处理不足四个的尾部元素
    int tail_start = vector_count * 4;
    int tail_count = N - tail_start;

    if (idx < tail_count) {
        int i = tail_start + idx;
        C[i] = A[i] + B[i];
    }
}

int main()
{
    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp device_prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&device_prop, 0));

    // +3 用于测试 float4 版本的尾部处理
    constexpr int N = (1 << 24) + 3;

    constexpr int threads_per_block = 256;
    constexpr int warmup_iterations = 10;
    constexpr int benchmark_iterations = 100;

    const size_t bytes =
        static_cast<size_t>(N) * sizeof(float);

    // 基础版本：每个元素对应一个线程
    const int basic_blocks =
        (N + threads_per_block - 1) / threads_per_block;

    // 跨步循环版本：每个 SM 分配四个 Block
    const int grid_stride_blocks =
        device_prop.multiProcessorCount * 4;

    std::cout << "========== 设备信息 ==========\n";
    std::cout << "GPU 型号：" << device_prop.name << '\n';
    std::cout << "SM 数量：" << device_prop.multiProcessorCount << '\n';
    std::cout << "数组元素数量：" << N << '\n';
    std::cout << "数组总大小："
              << std::fixed << std::setprecision(2)
              << static_cast<double>(bytes) / (1024.0 * 1024.0)
              << " MB\n";
    std::cout << "尾部元素数量：" << N % 4 << '\n';
    std::cout << "每个 Block 的线程数："
              << threads_per_block << '\n';
    std::cout << "基础版本 Block 数量："
              << basic_blocks << '\n';
    std::cout << "跨步循环版本 Block 数量："
              << grid_stride_blocks << "\n\n";

    // 主机内存
    std::vector<float> h_A(N);
    std::vector<float> h_B(N);
    std::vector<float> h_C(N);

    // 初始化测试数据
    for (int i = 0; i < N; ++i) {
        h_A[i] =
            static_cast<float>(i % 1000) * 0.001f;

        h_B[i] =
            1.0f + static_cast<float>(i % 127) * 0.002f;
    }

    // 设备内存
    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(
        d_A,
        h_A.data(),
        bytes,
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_B,
        h_B.data(),
        bytes,
        cudaMemcpyHostToDevice));

    /*
     * 正确性测试
     *
     * launch_kernel 是在 main 函数内部定义的启动函数。
     * 每次测试前将输出数组清零，然后与 CPU 结果比较。
     */
    auto check_kernel =
        [&](const char* kernel_name, auto launch_kernel) {
            CUDA_CHECK(cudaMemset(d_C, 0, bytes));

            launch_kernel();

            // 检查 kernel 启动错误
            CUDA_CHECK(cudaGetLastError());

            // 等待 kernel 完成，并检查运行时错误
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaMemcpy(
                h_C.data(),
                d_C,
                bytes,
                cudaMemcpyDeviceToHost));

            constexpr float tolerance = 1e-6f;

            float max_error = 0.0f;
            int first_bad_index = -1;

            for (int i = 0; i < N; ++i) {
                float expected = h_A[i] + h_B[i];
                float error = std::fabs(h_C[i] - expected);

                if (error > max_error) {
                    max_error = error;
                }

                if (!std::isfinite(h_C[i]) ||
                    error > tolerance) {
                    first_bad_index = i;
                    break;
                }
            }

            if (first_bad_index >= 0) {
                int i = first_bad_index;

                std::cout << kernel_name
                          << "：正确性测试失败\n";

                std::cout << "  错误位置：" << i << '\n';
                std::cout << "  输入 A：  " << h_A[i] << '\n';
                std::cout << "  输入 B：  " << h_B[i] << '\n';
                std::cout << "  期望结果："
                          << h_A[i] + h_B[i] << '\n';
                std::cout << "  实际结果："
                          << h_C[i] << "\n\n";

                return false;
            }

            std::cout << kernel_name
                      << "：正确性测试通过"
                      << "，最大误差 = "
                      << max_error << '\n';

            return true;
        };

    std::cout << "========== 正确性测试 ==========\n";

    bool all_correct = true;

    all_correct &= check_kernel(
        "基础版本",
        [&] {
            add_kernel
                <<<basic_blocks, threads_per_block>>>(
                    d_A,
                    d_B,
                    d_C,
                    N);
        });

    all_correct &= check_kernel(
        "跨步循环版本",
        [&] {
            add_kernel_v2
                <<<grid_stride_blocks, threads_per_block>>>(
                    d_A,
                    d_B,
                    d_C,
                    N);
        });

    all_correct &= check_kernel(
        "float4 向量化版本",
        [&] {
            add_kernel_v3
                <<<grid_stride_blocks, threads_per_block>>>(
                    d_A,
                    d_B,
                    d_C,
                    N);
        });

    if (!all_correct) {
        std::cerr << "\n存在正确性错误，停止性能测试。\n";

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));

        return EXIT_FAILURE;
    }

    std::cout << "\n所有版本的正确性测试均已通过。\n\n";

    // 创建 CUDA 计时事件
    cudaEvent_t start_event;
    cudaEvent_t stop_event;

    CUDA_CHECK(cudaEventCreate(&start_event));
    CUDA_CHECK(cudaEventCreate(&stop_event));

    /*
     * 性能测试
     *
     * 先进行多次预热，再统计多轮执行的平均时间。
     * 计时范围仅包含 kernel，不包含主机与设备之间的数据复制。
     */
    auto benchmark =
        [&](const char* kernel_name, auto launch_kernel) {
            // 预热
            for (int i = 0; i < warmup_iterations; ++i) {
                launch_kernel();
            }

            CUDA_CHECK(cudaGetLastError());

            // 开始计时
            CUDA_CHECK(cudaEventRecord(start_event));

            for (int i = 0;
                 i < benchmark_iterations;
                 ++i) {
                launch_kernel();
            }

            CUDA_CHECK(cudaGetLastError());

            // 停止计时
            CUDA_CHECK(cudaEventRecord(stop_event));
            CUDA_CHECK(cudaEventSynchronize(stop_event));

            float total_time_ms = 0.0f;

            CUDA_CHECK(cudaEventElapsedTime(
                &total_time_ms,
                start_event,
                stop_event));

            double average_time_ms =
                static_cast<double>(total_time_ms) /
                benchmark_iterations;

            /*
             * 每个元素的显存访问量：
             *
             * 读取 A：4 字节
             * 读取 B：4 字节
             * 写入 C：4 字节
             *
             * 总计：12 字节
             */
            double transferred_bytes =
                3.0 * static_cast<double>(bytes);

            /*
             * 计算有效显存带宽：
             *
             * GB/s = 字节数 / 秒数 / 10^9
             *
             * average_time_ms 的单位是毫秒，
             * 因此可以简化为：
             *
             * GB/s = 字节数 / (毫秒 × 10^6)
             */
            double effective_bandwidth =
                transferred_bytes /
                (average_time_ms * 1.0e6);

            std::cout << std::left
                      << std::setw(22)
                      << kernel_name;

            std::cout << std::right
                      << "平均耗时："
                      << std::fixed
                      << std::setprecision(4)
                      << average_time_ms
                      << " ms，";

            std::cout << "有效显存带宽："
                      << std::setprecision(2)
                      << effective_bandwidth
                      << " GB/s\n";
        };

    std::cout << "========== 性能测试 ==========\n";
    std::cout << "预热次数：" << warmup_iterations << '\n';
    std::cout << "正式测试次数："
              << benchmark_iterations << "\n\n";

    benchmark(
        "基础版本",
        [&] {
            add_kernel
                <<<basic_blocks, threads_per_block>>>(
                    d_A,
                    d_B,
                    d_C,
                    N);
        });

    benchmark(
        "跨步循环版本",
        [&] {
            add_kernel_v2
                <<<grid_stride_blocks, threads_per_block>>>(
                    d_A,
                    d_B,
                    d_C,
                    N);
        });

    benchmark(
        "float4 向量化版本",
        [&] {
            add_kernel_v3
                <<<grid_stride_blocks, threads_per_block>>>(
                    d_A,
                    d_B,
                    d_C,
                    N);
        });

    // 释放 CUDA Event
    CUDA_CHECK(cudaEventDestroy(start_event));
    CUDA_CHECK(cudaEventDestroy(stop_event));

    // 释放设备内存
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    std::cout << "\n测试完成。\n";

    return EXIT_SUCCESS;
}