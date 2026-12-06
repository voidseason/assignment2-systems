"""
file for realize the Triton FlashAttention2 kernel
"""

import torch
import triton
import triton.language as tl
from triton.testing import do_bench

@triton.jit
def flash_fwd_kernel(
    Q_ptr,K_ptr,V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal : tl.constexpr,
):
    # make up the block pointer
    q_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape = (N_QUERIES, D),
        strides=(stride_qq,stride_qd),
        offsets=(q_tile_index * Q_TILE_SIZE, 0),
        block_shape = (Q_TILE_SIZE,D),
        order=(1,0),
    )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape = (N_KEYS, D),
        strides=(stride_kk,stride_kd),
        offsets=(0,0),
        block_shape = (K_TILE_SIZE,D),
        order=(0,1),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape = (N_KEYS, D),
        strides=(stride_vk,stride_vd),
        offsets=(0,0),
        block_shape = (K_TILE_SIZE,D),
        order=(0,1),
    )
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape = (N_QUERIES, D),
        strides=(stride_oq,stride_od),
        offsets=(q_tile_index * Q_TILE_SIZE, 0),
        block_shape = (Q_TILE_SIZE,D),
        order=(1,0),
    )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape = (N_QUERIES,),
        strides=(stride_lq,),
        offsets=(q_tile_index * Q_TILE_SIZE,),
        block_shape = (Q_TILE_SIZE,),
        order=(1,0),
    )

    M = tl.full((Q_TILE_SIZE,),float('-inf'),dtype=tl.float32)
    Q = tl.load(Q_block_ptr,boundary_check=(0,1),padding_option='zero')
    L = tl.zeros((Q_TILE_SIZE,), tl.float32)
    O = tl.zeros((Q_TILE_SIZE, D), tl.float32)

    for k_tile_index in range(tl.cdiv(N_KEYS,K_TILE_SIZE)):
        K = tl.load(K_block_ptr,boundary_check=(0,1),padding_option='zero')
        V = tl.load(V_block_ptr,boundary_check=(0,1),padding_option='zero')
        S = tl.dot(Q,K.transpose(-1,-2))*scale

        if is_causal:
            q_idx = q_tile_index * Q_TILE_SIZE + tl.arange(0,Q_TILE_SIZE)
            k_idx = k_tile_index * K_TILE_SIZE + tl.arange(0,K_TILE_SIZE)
            mask = q_idx[:,None] >= k_idx[None,:]
            S = tl.where(mask,S,S-1e6)

        M_new = tl.maximum(M,S.max(axis=1))
        S = S - M_new[:,None]
        P = tl.exp(S)
        alpha = tl.exp(M-M_new)
        L = alpha * L + P.sum(axis=1)
        O *= alpha[:,None]
        O = tl.dot(P,V,acc=O)
        M = M_new
        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    O = O / L[:,None]
    L = M + tl.log(L)
    O = tl.store(O_block_ptr,O)
    L = tl.store(L_block_ptr,L)



class FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx,Q,K,V,is_causal=False):
        B,N,D = Q.shape
        scale = 1.0 / (D**0.5)
        Q_TILE_SIZE=16
        K_TILE_SIZE=16

        O = torch.empty_like(Q)
        LSE = torch.empty((B,N),dtype=torch.float32,device=Q.device)

        grid = lambda args: (
            # 序列长度并行化
            triton.cdiv(N,Q_TILE_SIZE),
            # batch并行化
            B
        )

        flash_fwd_kernel[grid](
            Q,K,V,O,LSE,
            Q.stride(0),Q.stride(1),Q.stride(2),
            K.stride(0),K.stride(1),K.stride(2),
            V.stride(0),V.stride(1),V.stride(2),
            O.stride(0),O.stride(1),O.stride(2),
            LSE.stride(0),LSE.stride(1),
            N,N,
            scale,
            D,Q_TILE_SIZE,K_TILE_SIZE,
            is_causal,
        )

        ctx.save_for_backward(Q,K,V,O,LSE)
        ctx.scale=scale
        ctx.is_causal = is_causal

        return O
    
    @staticmethod
    def backward(ctx,dO):
        Q, K, V, O, LSE = ctx.saved_tensors
        dQ, dK, dV = _compiled_flash_backward(
            Q, K, V, O, dO, LSE, ctx.scale, ctx.is_causal
        )
        return dQ, dK, dV, None


def _flash_backward_impl(Q, K, V, O, dO, L, scale, is_causal):
    S = (Q @ K.transpose(-1, -2)) * scale
    if is_causal:
        n_q, n_k = Q.shape[-2], K.shape[-2]
        q_idx = torch.arange(n_q, device=Q.device)
        k_idx = torch.arange(n_k, device=Q.device)
        S = torch.where(q_idx[:, None] >= k_idx[None, :], S, -1e6)
    P = torch.exp(S - L[..., None])

    D = (O * dO).sum(dim=-1)                      # D 向量

    dV = P.transpose(-1, -2) @ dO
    dP = dO @ V.transpose(-1, -2)
    dS = P * (dP - D[..., None])
    dQ = dS @ K * scale
    dK = dS.transpose(-1, -2) @ Q * scale
    return dQ, dK, dV

_compiled_flash_backward = torch.compile(_flash_backward_impl)



