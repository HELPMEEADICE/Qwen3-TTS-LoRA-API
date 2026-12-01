"""BF16 pointwise passes for the talker's single-step CUDA graphs."""

import logging
from functools import lru_cache

import torch


# Keep torch.mean for the reduction so its FP32 summation order is identical
# to eager RMSNorm. The two pointwise passes remove six intermediate tensors.
_SOURCE = r"""
__device__ float load_bfloat(unsigned short value) {
    return __uint_as_float(static_cast<unsigned int>(value) << 16);
}

__device__ unsigned short round_bfloat(float value) {
    unsigned short rounded;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(rounded) : "f"(value));
    return rounded;
}

extern "C" __global__ void qwen_rms_pointwise(
    const unsigned short* input, const unsigned short* weight, float* squares,
    const float* variance, unsigned short* output, double eps, int width,
    int count, int square_only) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float x = load_bfloat(input[i]);
    if (square_only) {
        squares[i] = x * x;
        return;
    }
    float normalized = x * rsqrtf(variance[i / width] + static_cast<float>(eps));
    // The eager model rounds to BF16 before multiplying by the learned weight.
    output[i] = round_bfloat(load_bfloat(round_bfloat(normalized)) * load_bfloat(weight[i % width]));
}
"""


@lru_cache(None)
def prepare_kernel(device):
    compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
    if compile_kernel is None or torch.version.hip or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    try:
        with torch.cuda.device(device):
            return compile_kernel(_SOURCE, "qwen_rms_pointwise")
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError) as exc:
        logging.getLogger(__name__).info("Using PyTorch RMSNorm on %s: %s", device, exc)
        return None


def normalize_during_capture(kernel, x, weight, eps):
    if not (x.dtype == weight.dtype == torch.bfloat16 and x.device == weight.device
            and x.is_contiguous() and weight.is_contiguous() and x.size(-1) == weight.numel()
            and 0 < x.numel() <= 32 * weight.numel() and torch.is_inference_mode_enabled()):
        return None
    with torch.cuda.device(x.device):
        count, width, eps = x.numel(), weight.numel(), float(eps)
        launch = dict(grid=((count + 255) // 256, 1, 1), block=(256, 1, 1),
                      stream=torch.cuda.current_stream(x.device))
        squares = torch.empty_like(x, dtype=torch.float32)
        out = torch.empty_like(x)
        kernel(**launch, args=[x, weight, squares, squares, out, eps, width, count, 1])
        variance = squares.mean(-1, keepdim=True)
        kernel(**launch, args=[x, weight, squares, variance, out, eps, width, count, 0])
        return out
