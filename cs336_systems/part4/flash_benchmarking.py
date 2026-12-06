"""
file for compare the performance of 
Triton FlashAttention and PyTorch attention implementation
"""

import torch
import triton
from triton.testing import do_bench

# 假设你的 Triton FlashAttention 在 fa2_triton 里
from fa2_triton import FlashAttention

def torch_attention(q, k, v, is_causal=True):
    """普通 PyTorch attention（会物化完整 seq_len x seq_len 矩阵）"""
    scale = 1.0 / (q.shape[-1] ** 0.5)
    S = (q @ k.transpose(-1, -2)) * scale
    if is_causal:
        n_q, n_k = q.shape[-2], k.shape[-2]
        q_idx = torch.arange(n_q, device=q.device)
        k_idx = torch.arange(n_k, device=k.device)
        S = torch.where(q_idx[:, None] >= k_idx[None, :], S, -1e6)
    P = torch.softmax(S, dim=-1)
    return P @ v

def bench(fn,grad_to_none=None):
    return do_bench(fn,warmup=25,rep=100,grad_to_none=grad_to_none)

def bench_one(seq_len,d,dtype):
    device = "cuda"
    q = torch.randn(1, seq_len, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, seq_len, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(1, seq_len, d, device=device, dtype=dtype, requires_grad=True)
    dO = torch.randn_like(q)

    # 三种测量：forward / backward / forward+backward
    def fwd_triton():  FlashAttention.apply(q, k, v, True)
    def bwd_triton():  FlashAttention.apply(q, k, v, True).backward(dO)
    def fb_triton():   FlashAttention.apply(q, k, v, True).backward(dO)

    def fwd_torch():   torch_attention(q, k, v, True)
    def bwd_torch():   torch_attention(q, k, v, True).backward(dO)
    def fb_torch():    torch_attention(q, k, v, True).backward(dO)

    fwd_t = bench(fwd_triton)
    bwd_t = bench(bwd_triton, grad_to_none=[q, k, v])
    fb_t  = bench(fb_triton,  grad_to_none=[q, k, v])

    # PyTorch 在长序列会 OOM，单独 try
    try:
        fwd_p = bench(fwd_torch)
        bwd_p = bench(bwd_torch, grad_to_none=[q, k, v])
        fb_p  = bench(fb_torch,  grad_to_none=[q, k, v])
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        fwd_p = bwd_p = fb_p = float("inf")   # 标记 OOM

    return dict(seq_len=seq_len, d=d, dtype=dtype,
                fwd_t=fwd_t, bwd_t=bwd_t, fb_t=fb_t,
                fwd_p=fwd_p, bwd_p=bwd_p, fb_p=fb_p)


def main():
    seq_lens = [2 ** i for i in range(7, 17)]          # 128 .. 65536
    ds = [16, 32, 64, 128]
    dtypes = [torch.bfloat16, torch.float32]

    print(f"{'seq_len':>8} {'d':>4} {'dtype':>8} | "
          f"{'T_fwd':>9} {'T_bwd':>9} {'T_fb':>9} | "
          f"{'P_fwd':>9} {'P_bwd':>9} {'P_fb':>9}")
    print("-" * 100)

    for s in seq_lens:
        for d in ds:
            for dt in dtypes:
                r = bench_one(s, d, dt)
                def fmt(x): return "OOM" if x == float("inf") else f"{x:.3f}"
                print(f"{s:>8} {d:>4} {str(dt).split('.')[-1]:>8} | "
                      f"{fmt(r['fwd_t']):>9} {fmt(r['bwd_t']):>9} {fmt(r['fb_t']):>9} | "
                      f"{fmt(r['fwd_p']):>9} {fmt(r['bwd_p']):>9} {fmt(r['fb_p']):>9}")

if __name__ == "__main__":
    main()