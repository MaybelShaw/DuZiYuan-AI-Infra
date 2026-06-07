import torch
import triton
import triton.language as tl
import time


@triton.jit
def invert_kernel(image_ptr, width, height, BLOCK_SIZE_X: tl.constexpr, BLOCK_SIZE_Y: tl.constexpr):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    rx = pid_x * BLOCK_SIZE_X + tl.arange(0, BLOCK_SIZE_X)
    ry = pid_y * BLOCK_SIZE_Y + tl.arange(0, BLOCK_SIZE_Y)

    mask = (rx[:, None] < height) & (ry[None, :] < width)

    base_offsets = (rx[:, None] * BLOCK_SIZE_Y + ry[None, :]) * 4

    for i in range(3):
        ptr = image_ptr + base_offsets + i
        val = tl.load(ptr, mask=mask)
        tl.store(ptr, 255 - val, mask=mask)


def slove(image: torch.Tensor, width: int, height: int):
    BLOCK_SIZE_X = 32
    BLOCK_SIZE_Y = 32

    grid = (triton.cdiv(height, BLOCK_SIZE_X), triton.cdiv(width, BLOCK_SIZE_Y))

    invert_kernel[grid](image, width, height, BLOCK_SIZE_X, BLOCK_SIZE_Y, num_warps=8)

    return image


def reference_inversion(image: torch.Tensor):
    result = image.clone()
    result[..., :3] = 255 - result[..., :3]
    return result


def verify_results(device: torch.device):
    test_cases = [(32, 32), (37, 53), (65, 17)]
    all_ok = True

    for height, width in test_cases:
        image = torch.randint(
            0, 256, (height, width, 4), dtype=torch.uint8, device=device
        )
        expected = reference_inversion(image)
        actual = image.clone()

        slove(actual, width, height)
        torch.cuda.synchronize()

        ok = torch.equal(actual, expected)
        print(f"{'PASS' if ok else 'FAIL'}: RGBA {height} x {width}")
        if not ok:
            mismatch = torch.nonzero(actual != expected, as_tuple=False)[0]
            index = tuple(mismatch.tolist())
            print(
                f"  mismatch at {index}: "
                f"actual={actual[index].item()}, expected={expected[index].item()}"
            )
        all_ok = all_ok and ok

    return all_ok


def benchmark(func, image, width, height, warmup=10, repeat=100):
    for _ in range(warmup):
        func(image, width, height)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(repeat):
        func(image, width, height)
    torch.cuda.synchronize()
    end = time.perf_counter()

    return (end - start) / repeat * 1000


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请在有 GPU 的环境下运行")

    device = torch.device("cuda")
    print(f"运行设备: {torch.cuda.get_device_name(device)}")

    all_ok = verify_results(device)

    height, width = 4096, 4096
    image = torch.randint(
        0, 256, (height, width, 4), dtype=torch.uint8, device=device
    )
    avg_time_ms = benchmark(slove, image, width, height)

    # 每个像素读取和写入 RGB 三个通道。
    total_bytes = height * width * 3 * 2
    bandwidth = total_bytes / (avg_time_ms / 1000) / 1e9

    print(f"\n图像大小: {height} x {width}")
    print(f"Triton: {avg_time_ms:.4f} ms")
    print(f"估算内存带宽: {bandwidth:.2f} GB/s")
    print("\nAll tests passed." if all_ok else "\nVerification FAILED.")


if __name__ == "__main__":
    main()
