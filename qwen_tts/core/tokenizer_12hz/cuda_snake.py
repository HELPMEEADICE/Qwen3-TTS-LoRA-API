"""Fused SnakeBeta activation for contiguous CUDA BF16 vocoder features."""

import logging
from functools import lru_cache

import torch


_SOURCE = r"""
__device__ float load_bfloat(unsigned short value) {
    return __uint_as_float(static_cast<unsigned int>(value) << 16);
}

__device__ unsigned short store_bfloat(float value) {
    unsigned short rounded;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(rounded) : "f"(value));
    return rounded;
}

__device__ float round_bfloat(float value) {
    return load_bfloat(store_bfloat(value));
}
extern "C" __global__ void qwen_snake_beta(
    const unsigned short* input, const unsigned short* alpha,
    const unsigned short* inv_beta, unsigned short* output,
    int channels, int length, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    int channel = (index / length) % channels;
    float x = load_bfloat(input[index]);
    // Match each BF16 intermediate in the PyTorch activation.
    float periodic = round_bfloat(x * load_bfloat(alpha[channel]));
    periodic = round_bfloat(sinf(periodic));
    periodic = round_bfloat(periodic * periodic);
    periodic = round_bfloat(periodic * load_bfloat(inv_beta[channel]));
    output[index] = store_bfloat(periodic + x);
}
"""


@lru_cache(maxsize=None)
def _prepare_kernel(device):
    compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
    if compile_kernel is None or torch.version.hip or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    try:
        with torch.cuda.device(device):
            return compile_kernel(_SOURCE, "qwen_snake_beta")
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError) as exc:
        logging.getLogger(__name__).info("Using PyTorch SnakeBeta on %s: %s", device, exc)
        return None


def snake_beta(hidden_states, alpha, inv_beta):
    if not (
        hidden_states.is_cuda
        and hidden_states.dtype == alpha.dtype == inv_beta.dtype == torch.bfloat16
        and hidden_states.device == alpha.device == inv_beta.device
        and hidden_states.ndim == 3
        and hidden_states.is_contiguous()
        and alpha.is_contiguous()
        and inv_beta.is_contiguous()
        and hidden_states.size(1) == alpha.numel() == inv_beta.numel()
        and 0 < hidden_states.numel() < 2**31
        and not torch.compiler.is_compiling()
    ):
        return None
    with torch.cuda.device(hidden_states.device):
        # The first use may compile and load a kernel. Keep graph capture on
        # the PyTorch path when callers capture the vocoder themselves.
        if torch.cuda.is_current_stream_capturing():
            return None
        kernel = _prepare_kernel(hidden_states.device)
        if kernel is None:
            return None
        output = torch.empty_like(hidden_states)
        count = hidden_states.numel()
        kernel(
            grid=((count + 255) // 256, 1, 1),
            block=(256, 1, 1),
            stream=torch.cuda.current_stream(hidden_states.device),
            args=[hidden_states, alpha, inv_beta, output, hidden_states.size(1), hidden_states.size(2), count],
        )
    return output
