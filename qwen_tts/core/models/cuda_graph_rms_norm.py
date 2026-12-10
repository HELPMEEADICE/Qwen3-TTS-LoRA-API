"""Fused BF16 RMSNorm for the decoder CUDA graphs."""

import logging
from functools import lru_cache

import torch


_SOURCE = r"""
__device__ float load_bfloat(unsigned short value) {
    return __uint_as_float(static_cast<unsigned int>(value) << 16);
}

__device__ unsigned short round_bfloat(float value) {
    unsigned short rounded;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(rounded) : "f"(value));
    return rounded;
}

extern "C" __global__ void qwen_decoder_rms(
    const unsigned short* input, const unsigned short* weight,
    unsigned short* output, double eps, int width) {
    const int row_start = blockIdx.x * width;
    const int lane = threadIdx.x;
    float partial[4] = {};
    // Keep the same four FP32 partial sums as the contiguous CUDA mean.
    for (int start = lane * 4; start < width; start += blockDim.x * 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = load_bfloat(input[row_start + start + j]);
            partial[j] += __fmul_rn(x, x);
        }
    }
    float sum = ((partial[0] + partial[1]) + partial[2]) + partial[3];
    __shared__ float shared[512];
    shared[lane] = sum;
    for (int offset = blockDim.x / 2; offset >= 32; offset /= 2) {
        __syncthreads();
        if (lane < offset) {
            sum += shared[lane + offset];
            shared[lane] = sum;
        }
    }
    if (lane < 32) {
        for (int offset = 16; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        if (lane == 0) shared[0] = rsqrtf(sum / width + static_cast<float>(eps));
    }
    __syncthreads();
    const float inverse_rms = shared[0];
    for (int col = lane; col < width; col += blockDim.x) {
        float normalized = load_bfloat(input[row_start + col]) * inverse_rms;
        // The eager model rounds before multiplying by the learned weight.
        output[row_start + col] = round_bfloat(load_bfloat(round_bfloat(normalized)) * load_bfloat(weight[col]));
    }
}
"""


@lru_cache(None)
def prepare_kernel(device):
    compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
    if compile_kernel is None or torch.version.hip or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    try:
        with torch.cuda.device(device):
            return compile_kernel(_SOURCE, "qwen_decoder_rms")
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError) as exc:
        logging.getLogger(__name__).info("Using PyTorch RMSNorm on %s: %s", device, exc)
        return None


def normalize_during_capture(kernel, x, weight, eps):
    if not (x.dtype == weight.dtype == torch.bfloat16 and x.device == weight.device
            and x.is_contiguous() and weight.is_contiguous() and x.size(-1) == weight.numel()
            and weight.numel() in (128, 1024, 2048)
            and 0 < x.numel() <= 32 * weight.numel() and torch.is_inference_mode_enabled()):
        return None
    width = weight.numel()
    rows = x.numel() // width
    # Match the reduction's row grouping for these contiguous decoder tensors.
    rows_per_block = min(16, 1 << (rows.bit_length() - 1))
    threads = min(width // 4, 512 // rows_per_block)
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        kernel(grid=(rows, 1, 1), block=(threads, 1, 1), stream=torch.cuda.current_stream(x.device),
               args=[x, weight, out, float(eps), width])
        return out
