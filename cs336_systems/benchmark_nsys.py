"""
nsys profiling copy of benchmark.py
This copy adds NVTX ranges,checkpoint mechanism,and an optional CUDA profiler capture bracket, 
so `nsys profile` can attribute GPU time to
forward / backward / optimizer and to the three stages of
scaled dot-product attention.
"""

from __future__ import annotations

import argparse
import math
import statistics
import timeit

import torch
import torch.cuda.nvtx as nvtx
from einops import einsum

import cs336_basics.model as basics_model
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy, softmax
from cs336_basics.optimizer import AdamW

# Hyperparameters from the assignment handout (override with explicit flags).
MODEL_CONFIGS = {
    "small": {"d_model": 768, "d_ff": 3072, "num_layers": 12, "num_heads": 12},
    "medium": {"d_model": 1024, "d_ff": 4096, "num_layers": 24, "num_heads": 16},
    "large": {"d_model": 1280, "d_ff": 5120, "num_layers": 36, "num_heads": 20},
    "xl": {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32},
    "10B": {"d_model": 4608, "d_ff": 12288, "num_layers": 50, "num_heads": 36},
}


def annotated_scaled_dot_product_attention(Q, K, V, mask=None):
    """Same math as cs336_basics.model.scaled_dot_product_attention, but each stage sits
    in its own NVTX range so nsys can report scores / softmax / output matmul separately.
    """
    d_k = K.shape[-1]
    with nvtx.range("attn_scores"):
        attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(d_k)
        if mask is not None:
            attention_scores = torch.where(mask, attention_scores, float("-inf"))
    with nvtx.range("attn_softmax"):
        attention_weights = softmax(attention_scores, dim=-1)
    with nvtx.range("attn_output_matmul"):
        return einsum(attention_weights, V, "... query key, ... key d_v -> ... query d_v")


class CheckpointedGroup(torch.nn.Module):
    """Run a contiguous group of Transformer blocks inside one checkpoint call."""

    def __init__(self, blocks):
        super().__init__()
        self.blocks = torch.nn.ModuleList(blocks)

    def forward(self, x):
        def run(hidden):
            for block in self.blocks:
                hidden = block(hidden)
            return hidden

        return torch.utils.checkpoint.checkpoint(run, x, use_reentrant=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="nsys-profiling variant of the basics Transformer LM benchmark."
    )
    parser.add_argument("--model-size", choices=list(MODEL_CONFIGS), default="small")
    parser.add_argument("--d-model", type=int, help="if provided, overrides d_model from --model-size")
    parser.add_argument("--d-ff", type=int, help="if provided, overrides d_ff from --model-size")
    parser.add_argument("--num-layers", type=int, help="if provided, overrides num_layers from --model-size")
    parser.add_argument("--num-heads", type=int, help="if provided, overrides num_heads from --model-size")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--mode",
        choices=["forward", "forward_backward", "train"],
        default="train",
        help="forward only / forward+backward / forward+backward+optimizer_step",
    )
    parser.add_argument("--warmup-steps", type=int, default=5, help="untimed steps before measuring")
    parser.add_argument("--num-steps", type=int, default=10, help="timed steps")
    parser.add_argument(
        "--mixed-precision",
        choices=["none", "bf16"],
        default="none",
        help="run forward/backward under torch.autocast with the given dtype",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--nvtx-attention",
        action="store_true",
        help="replace scaled_dot_product_attention with an NVTX-annotated copy",
    )
    parser.add_argument(
        "--nsys-capture",
        action="store_true",
        help="bracket the timed steps with cudaProfilerStart/Stop, so "
        "`nsys profile --capture-range=cudaProfilerApi` records only warm-up-free steps",
    )
    parser.add_argument(
        "--memory-profile",
        action="store_true",
        help="record a PyTorch CUDA memory history snapshot for the timed steps",
    )
    parser.add_argument(
        "--memory-snapshot",
        default="memory_snapshot.pickle",
        help="output path for the --memory-profile pickle file",
    )
    parser.add_argument(
        "--checkpoint-blocks",
        type=int,
        default=0,
        help="split model.layers into N checkpoint groups (0 disables checkpointing); "
        "N=8 means 8 groups of 4 layers",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # 如果没有覆盖就根据规定的表格规格传入参数
    config = MODEL_CONFIGS[args.model_size]
    for name in ("d_model", "d_ff", "num_layers", "num_heads"):
        if getattr(args, name) is None:
            setattr(args, name, config[name])
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    use_cuda = device.type == "cuda"

    # 替换该模块的attention函数必须在模型构建之前完成。
    # 注意力模块会在调用时从模块对象上查找该函数
    if args.nvtx_attention:
        basics_model.scaled_dot_product_attention = annotated_scaled_dot_product_attention

    model = BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
    ).to(device)
    if args.checkpoint_blocks > 0:
        blocks = list(model.layers)
        n_groups = min(args.checkpoint_blocks, len(blocks))
        group_size = math.ceil(len(blocks) / n_groups)
        model.layers = torch.nn.ModuleList(
            CheckpointedGroup(blocks[i : i + group_size])
            for i in range(0, len(blocks), group_size)
        )
    model.train()
    optimizer = AdamW(model.parameters(), lr=args.lr)

    input_ids = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length), device=device)
    targets = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length), device=device)

    use_bf16 = args.mixed_precision == "bf16"

    def step():
        with torch.set_grad_enabled(args.mode != "forward"):
            with nvtx.range("forward"):
                # enable参数:表示这段代码的低精度开关，如果为False，则为外层bf16内层fp32
                # 若为True则内外层都为bf16
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(input_ids)
                    if args.mode == "forward":
                        return
                    loss = cross_entropy(logits, targets)
        with nvtx.range("backward"):
            loss.backward()
        if args.mode == "train":
            with nvtx.range("optimizer_step"):
                optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    def synchronize():
        # CUDA kernels are asynchronous: without this we would time only the
        # launch of the work, not its execution on the GPU.
        if use_cuda:
            torch.cuda.synchronize()

    for _ in range(args.warmup_steps):
        step()
    synchronize()
    # PyTorch 内部维护一个`max_memory_allocated` 计数器，
    # 记录从进程启动以来的显存峰值。
    # warmup 阶段往往会有一次性的峰值
    # （cuBLAS workspace、首次分配大块 buffer、autocast 缓存等），
    # 如果不清零，最后打印的`peak memory allocated` 
    # 反映的是 含 warmup 的最大值 ，而不是计时步的真实需求。
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    # cudaProfilerApi capture starts here, so warm-up steps never enter the trace.
    if args.nsys_capture and use_cuda:
        torch.cuda.profiler.start()

    if args.memory_profile and use_cuda:
        torch.cuda.memory._record_memory_history(max_entries=1_000_000)

    times = []
    for _ in range(args.num_steps):
        with nvtx.range("bench_step"):
            start = timeit.default_timer()
            step()
            synchronize()
        times.append(timeit.default_timer() - start)

    if args.nsys_capture and use_cuda:
        synchronize()
        torch.cuda.profiler.stop()

    if args.memory_profile and use_cuda:
        synchronize()
        torch.cuda.memory._dump_snapshot(args.memory_snapshot)
        torch.cuda.memory._record_memory_history(enabled=None)

    mean = statistics.mean(times)
    std = statistics.stdev(times) if len(times) > 1 else 0.0
    tokens_per_step = args.batch_size * args.context_length

    print(f"model={args.model_size} d_model={args.d_model} d_ff={args.d_ff} "
          f"layers={args.num_layers} heads={args.num_heads} params={model.get_num_params():,}")
    print(f"device={device} mode={args.mode} precision={args.mixed_precision} "
          f"batch={args.batch_size} ctx={args.context_length}")
    print(f"time per step: {mean * 1e3:.2f} ms (std {std * 1e3:.2f} ms) over {args.num_steps} steps")
    print(f"throughput: {tokens_per_step / mean:,.0f} tokens/s")
    if use_cuda:
        peak_gib = torch.cuda.max_memory_allocated() / 1024**3
        print(f"peak memory allocated: {peak_gib:.2f} GiB")


if __name__ == "__main__":
    main()
