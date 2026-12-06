"""
file for 4.2 Problem (torch_compile):  Torch Compile (2 points)
probelm (a)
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

compiled_attention = torch.compile(attention)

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

    fwd_ms  = time_fn(lambda: attention(q, k, v))
    bwd_ms  = time_fn(lambda: attention(q, k, v).sum().backward())

    cfwd_ms = time_fn(lambda: compiled_attention(q, k, v))
    cbwd_ms = time_fn(lambda: compiled_attention(q, k, v).sum().backward())

    return fwd_ms, bwd_ms, cfwd_ms, cbwd_ms

def main():
    header = (f"{'d_model':>8} {'seq_len':>8} "
              f"{'fwd(ms)':>12} {'bwd(ms)':>12} "
              f"{'cfwd(ms)':>12} {'cbwd(ms)':>12} {'status':>6}")
    print(header)
    print("-" * len(header))

    for d in D_MODELS:
        for s in SEQ_LENS:
            try:
                fwd, bwd, cfwd, cbwd = benchmark_config(d, s)
                print(f"{d:>8} {s:>8} {fwd:>12.4f} {bwd:>12.4f} "
                      f"{cfwd:>12.4f} {cbwd:>12.4f} {'OK':>6}")
            except torch.cuda.OutOfMemoryError:
                print(f"{d:>8} {s:>8} {'OOM':>12} {'OOM':>12} "
                      f"{'OOM':>12} {'OOM':>12} {'OOM':>6}")
            finally:
                torch.cuda.empty_cache()
                gc.collect()

if __name__ == "__main__":
    main()

