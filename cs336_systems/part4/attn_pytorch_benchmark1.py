"""
file for 4.1.1 Benchmark Pytorch Attention
"""
import torch
import gc

device = torch.device("cuda")
BENCH_SIZE = 8
D_MODELS = [16, 32, 64, 128]
SEQ_LENS = [256, 1024, 4096, 8192, 16384]
NUM_STEPS = 100
WARMUP_STEPS = 10
DTYPE = torch.float32


def attention(q,k,v):
    # Single-head attention (no head dimension).
    # q, k, v: (batch, seq_len, d_model) -> out: (batch, seq_len, d_model)
    scale = q.shape[-1] ** 0.5
    scores = q @ k.transpose(-2, -1) / scale      # (batch, seq_len, seq_len)
    attn = torch.softmax(scores, dim=-1)          # (batch, seq_len, seq_len)
    return attn @ v

def time_fn(fn, steps=NUM_STEPS):
    # warmup
    for _ in range(WARMUP_STEPS):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(steps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / steps


def theoretical_attention_memory(seq_len, d_model, batch=BENCH_SIZE, dtype=DTYPE):
    bytes_per = torch.tensor([], dtype=dtype).element_size()
    # softmax(QK^T) 得到的 seq_len x seq_len 注意力矩阵，backward 时要保存
    attn_matrix = batch * seq_len * seq_len * bytes_per
    # 单个 Q/K/V/out 都是 batch * seq_len * d_model
    qkv = batch * seq_len * d_model * bytes_per
    return attn_matrix, qkv


def benchmark_config(d_model, seq_len):
    q = torch.randn(BENCH_SIZE, seq_len, d_model, device=device, dtype=DTYPE, requires_grad=True)
    k = torch.randn(BENCH_SIZE, seq_len, d_model, device=device, dtype=DTYPE, requires_grad=True)
    v = torch.randn(BENCH_SIZE, seq_len, d_model, device=device, dtype=DTYPE, requires_grad=True)

    fwd_ms = time_fn(lambda: attention(q, k, v))

    # backward 开始前（也就是 forward 之后）正在使用的显存
    out = attention(q, k, v)
    torch.cuda.synchronize()
    mem_before_backward = torch.cuda.memory_allocated(device)
    del out
    torch.cuda.empty_cache()

    bwd_ms = time_fn(lambda: attention(q, k, v).sum().backward())

    return fwd_ms, bwd_ms, mem_before_backward

def main():
    header = (f"{'d_model':>8} {'seq_len':>8} {'fwd(ms)':>12} {'bwd(ms)':>12} "
              f"{'mem_before_bwd(MiB)':>20} {'theoretical_attn(MiB)':>24} {'status':>6}")
    print(header)
    print("-" * len(header))

    for d in D_MODELS:
        for s in SEQ_LENS:
            try:
                fwd, bwd, mem = benchmark_config(d, s)
                attn_mem, _ = theoretical_attention_memory(s, d)
                print(f"{d:>8} {s:>8} {fwd:>12.4f} {bwd:>12.4f} "
                      f"{mem/1024**2:>20.2f} {attn_mem/1024**2:>24.2f} {'OK':>6}")
            except torch.cuda.OutOfMemoryError:
                attn_mem, _ = theoretical_attention_memory(s, d)
                print(f"{d:>8} {s:>8} {'OOM':>12} {'OOM':>12} "
                      f"{'OOM':>20} {attn_mem/1024**2:>24.2f} {'OOM':>6}")
            finally:
                torch.cuda.empty_cache()
                gc.collect()

if __name__ == "__main__":
    main()

