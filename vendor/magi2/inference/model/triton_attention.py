import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _flash_sink_attention_kernel(
    q_ptr, k_ptr, v_ptr, sink_ptr, out_ptr,
    sequence_length, sequence_length_k, scale,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_SINK: tl.constexpr,
    NUM_SINKS: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    pid_m = tl.program_id(0)
    head = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < sequence_length
    q = tl.load(
        q_ptr + offs_m[:, None] * (tl.num_programs(1) * D) + head * D + offs_d[None, :],
        mask=mask_m[:, None], other=0.0,
    )
    m_i = tl.full((BLOCK_M,), float('-inf'), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for start in tl.range(0, sequence_length_k, BLOCK_N, num_stages=NUM_STAGES):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < sequence_length_k
        k = tl.load(
            k_ptr + offs_n[:, None] * (tl.num_programs(1) * D) + head * D + offs_d[None, :],
            mask=mask_n[:, None], other=0.0,
        )
        scores = tl.dot(q, tl.trans(k)) * scale
        scores = tl.where(mask_n[None, :], scores, float('-inf'))
        m_next = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = libdevice.exp(m_i - m_next)
        p = libdevice.exp(scores - m_next[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(
            v_ptr + offs_n[:, None] * (tl.num_programs(1) * D) + head * D + offs_d[None, :],
            mask=mask_n[:, None], other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_next
    sink_sum = tl.zeros((), tl.float32)
    if HAS_SINK:
        for sink_idx in tl.static_range(0, NUM_SINKS):
            sink_sum += libdevice.exp(tl.load(sink_ptr + sink_idx * tl.num_programs(1) + head).to(tl.float32) - m_i)
    out = acc / (l_i + sink_sum)[:, None]
    tl.store(
        out_ptr + offs_m[:, None] * (tl.num_programs(1) * D) + head * D + offs_d[None, :],
        out.to(out_ptr.dtype.element_ty), mask=mask_m[:, None],
    )


def flash_sink_attention(q, k, v, sink=None, block_m=128, block_n=64, num_warps=8, num_stages=2):
    if q.shape[0] == 0:
        return torch.empty_like(q)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.empty_like(q)
    sequence_length, num_heads, head_dim = q.shape
    if head_dim not in (64, 128):
        raise ValueError(f'flash sink attention supports head_dim 64 or 128, got {head_dim}')
    if num_heads % 4:
        raise ValueError('num_heads must be a multiple of 4')
    has_sink = sink is not None and sink.numel() > 0
    sink = sink.contiguous() if has_sink else q
    _flash_sink_attention_kernel[(triton.cdiv(sequence_length, block_m), num_heads)](
        q, k, v, sink, out, sequence_length, k.shape[0], head_dim**-0.5,
        D=head_dim, BLOCK_M=block_m, BLOCK_N=block_n,
        HAS_SINK=has_sink, NUM_SINKS=sink.shape[0] if has_sink else 1,
        NUM_STAGES=num_stages, num_warps=num_warps, num_stages=num_stages,
    )
    return out
