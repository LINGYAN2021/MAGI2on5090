import torch
import triton
import triton.language as tl


@triton.jit
def _fused_mhc_norm_phi_kernel(
    x_ptr, modality_ptr, weight_ptr, phi_ptr, out_ptr,
    sequence_length,
    D: tl.constexpr,
    OUT: tl.constexpr,
    OUT_PADDED: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
):
    pid_t = tl.program_id(0)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < sequence_length
    sum_sq = tl.zeros((BLOCK_T,), tl.float32)
    for start in tl.range(0, D, BLOCK_D):
        offs_d = start + tl.arange(0, BLOCK_D)
        x = tl.load(x_ptr + offs_t[:, None] * D + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=1)
    rms_inv = tl.rsqrt(sum_sq / D + EPS)
    out = tl.zeros((BLOCK_T, OUT_PADDED), tl.float32)
    offs_out = tl.arange(0, OUT_PADDED)
    modality = tl.load(modality_ptr + offs_t, mask=mask_t, other=0)
    for start in tl.range(0, D, BLOCK_D):
        offs_d = start + tl.arange(0, BLOCK_D)
        x = tl.load(x_ptr + offs_t[:, None] * D + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + modality[:, None] * D + offs_d[None, :], mask=mask_t[:, None], other=0.0)
        x = x * rms_inv[:, None] * (weight + 1.0)
        phi = tl.load(phi_ptr + offs_d[:, None] * OUT + offs_out[None, :], mask=offs_out[None, :] < OUT, other=0.0)
        out += tl.dot(x, phi, input_precision="ieee")
    tl.store(out_ptr + offs_t[:, None] * OUT + offs_out[None, :], out, mask=mask_t[:, None] & (offs_out[None, :] < OUT))


def fused_mhc_norm_phi(x, modality_mapping, weight, phi_fused):
    sequence_length, hidden = x.shape
    outputs = phi_fused.shape[1]
    if hidden != 12288 or outputs != 24:
        raise ValueError('fused MHC norm phi expects D=12288 and OUT=24')
    x = x.contiguous()
    modality_mapping = modality_mapping.contiguous().to(torch.int32)
    weight = weight.contiguous()
    phi_fused = phi_fused.contiguous()
    out = torch.empty((sequence_length, outputs), dtype=torch.float32, device=x.device)
    block_t = 16
    _fused_mhc_norm_phi_kernel[(triton.cdiv(sequence_length, block_t),)](
        x, modality_mapping, weight, phi_fused, out, sequence_length,
        D=hidden, OUT=outputs, OUT_PADDED=32, BLOCK_T=block_t, BLOCK_D=256, EPS=1e-6,
        num_warps=4, num_stages=2,
    )
    return out
