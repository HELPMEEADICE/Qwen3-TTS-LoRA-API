"""Fuse pointwise operations in BF16 single-token decoder graphs."""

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

extern "C" __global__ void qwen_decoder_pointwise(
    const unsigned short* a, const unsigned short* b,
    const unsigned short* cos, const unsigned short* sin,
    unsigned short* out_a, unsigned short* out_b,
    int width, int a_size, int b_size, int rotate) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a_size + b_size) return;
    if (!rotate) {
        float gate = load_bfloat(a[i]);
        float silu = gate / (1.f + expf(-gate));
        out_a[i] = round_bfloat(load_bfloat(round_bfloat(silu)) * load_bfloat(b[i]));
        return;
    }
    const unsigned short* x = a;
    unsigned short* out = out_a;
    if (i >= a_size) {
        i -= a_size;
        x = b;
        out = out_b;
    }
    int col = i % width;
    int half = width / 2;
    float rotated = col < half ? -load_bfloat(x[i + half]) : load_bfloat(x[i - half]);
    float first = load_bfloat(round_bfloat(load_bfloat(x[i]) * load_bfloat(cos[col])));
    float second = load_bfloat(round_bfloat(rotated * load_bfloat(sin[col])));
    out[i] = round_bfloat(first + second);
}
"""


@lru_cache(None)
def prepare_pointwise(device):
    compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
    if compile_kernel is None or torch.version.hip or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    try:
        with torch.cuda.device(device):
            return compile_kernel(_SOURCE, "qwen_decoder_pointwise")
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError):
        return None


def _supported(*tensors):
    device = tensors[0].device
    return all(t.device == device and t.dtype == torch.bfloat16 and t.is_contiguous() for t in tensors)


def _launch(kernel, tensor, count, args):
    with torch.cuda.device(tensor.device):
        kernel(grid=((count + 255) // 256, 1, 1), block=(256, 1, 1),
               stream=torch.cuda.current_stream(tensor.device), args=args)


def rotate_queries_and_keys(kernel, q, k, cos, sin):
    width = q.size(-1)
    if (q.size(0) != 1 or k.size(0) != 1 or q.size(2) != 1 or k.size(2) != 1
            or width % 2 or k.size(-1) != width or cos.numel() != width or sin.numel() != width
            or not _supported(q, k, cos, sin)):
        return None
    q_out, k_out = torch.empty_like(q), torch.empty_like(k)
    _launch(kernel, q, q.numel() + k.numel(),
            [q, k, cos, sin, q_out, k_out, width, q.numel(), k.numel(), 1])
    return q_out, k_out


def silu_gate(kernel, gate, up):
    if gate.shape != up.shape or gate.numel() == 0 or not _supported(gate, up):
        return None
    out = torch.empty_like(gate)
    _launch(kernel, gate, gate.numel(), [gate, up, gate, gate, out, out, 0, gate.numel(), 0, 0])
    return out
