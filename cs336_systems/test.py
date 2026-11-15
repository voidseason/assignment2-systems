import torch
import torch.nn as nn

# The file aim to test the task for 2.1.5:
#   Problem (mixed_precision_accumulation):Mixed-Precision Accumulation (1 point)
#   Problem (benchmarking_mixed_precision) part of step (a)

# s = torch.tensor(0,dtype=torch.float32)
# for i in range(1000):
#     s += torch.tensor(0.01,dtype=torch.float32)
# print(s)
# s = torch.tensor(0,dtype=torch.float16)
# for i in range(1000):
#     s += torch.tensor(0.01,dtype=torch.float16)
# print(s)
# s = torch.tensor(0,dtype=torch.float32)
# for i in range(1000):
#     s += torch.tensor(0.01,dtype=torch.float16)
# print(s)
# s = torch.tensor(0,dtype=torch.float32)
# for i in range(1000):
#     x = torch.tensor(0.01,dtype=torch.float16)
#     s += x.type(torch.float32)
# print(s)




class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.ln(x)
        x = self.fc2(x)
        return x


def check_autocast_dtypes(dtype: torch.dtype = torch.float16) -> dict[str, torch.dtype]:
    """在 autocast 下打印各组件的数据类型（对应 2.1.5 的 (a) 问）。

    必须在 CUDA 上运行：CPU autocast 虽然接受 fp16，但算子提升策略与 CUDA
    不同（例如 layer_norm 在 CPU 上不会被提升到 fp32），结果不能代表 GPU。
    """
    device = "cuda"

    torch.manual_seed(0)
    model = ToyModel(8, 5).to(device)
    x = torch.randn(4, 8, device=device)
    targets = torch.randint(0, 5, (4,), device=device)

    recorded: dict[str, torch.dtype] = {}
    for name in ("fc1", "ln", "fc2"):
            getattr(model, name).register_forward_hook(
            lambda _m, _i, out, name=name: recorded.__setitem__(name, out.dtype)
        )

    with torch.autocast(device_type=device, dtype=dtype):
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()

    result = {
        # `model.parameters()` 返回的是iterator ，不能直接取下标，`next(...)` 取第一个
        "parameters": next(model.parameters()).dtype,
        "fc1 output": recorded["fc1"],
        "layer_norm output": recorded["ln"],
        "logits": logits.dtype,
        "loss": loss.dtype,
        "gradients": model.fc1.weight.grad.dtype,
    }
    for component, component_dtype in result.items():
        print(f"{component:>18}: {component_dtype}")
    return result


if __name__ == "__main__":
    check_autocast_dtypes()