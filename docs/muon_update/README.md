# Muon 参数更新

`muon_update` 对单个参数张量应用权重衰减，再用给定的更新量原地更新参数。调用者需先完成动量计算、Newton-Schulz 正交化和缩放。算子不支持自动求导。

## 接口

```python
muon_update(var, update, lr, weight_decay)
```

| 参数 | 要求 |
|---|---|
| `var` | Ascend NPU 上待更新的参数，1～8 维连续 ND 格式张量，支持 FP32、BF16 |
| `update` | 已完成正交化和缩放的更新量，与 `var` 在同一设备上，形状和数据类型相同，要求连续且为 ND 格式 |
| `lr` | 学习率，非负的 Python 整数或浮点数 |
| `weight_decay` | 解耦权重衰减系数，非负的 Python 整数或浮点数 |

`var` 和 `update` 可以是同一张量的两个连续切片，但存储区间不能重叠。不支持广播或带负号标记的视图。

调用方须在调用前将当前 NPU 设为 `var` 和 `update` 所在的设备。图捕获和重放时也要保证当前设备与两个输入一致。算子不会切换设备。

`var` 和 `update` 均须使用 ND 物理存储格式。算子不查询或转换物理格式。即使 `is_contiguous()` 返回 `True`，也不能传入 FRACTAL_NZ 等非 ND 格式的张量。

`lr` 和 `weight_decay` 不接受布尔值或张量。两个标量和衰减因子 `1 - lr * weight_decay` 均须在 FP32 有限范围内。

## 输出

返回 `None`，原地更新 `var`，`update` 保持不变。输入为空张量时，校验通过后直接返回。

非空输入的更新顺序与 torchtitan-npu 的 `DistributedMuon.update_bucket_params` 处理单个参数时一致。

```python
lr, weight_decay = float(lr), float(weight_decay)
if weight_decay != 0.0:
    torch._foreach_mul_([var], 1.0 - weight_decay * lr)
torch._foreach_add_([var], [update], alpha=-lr)
```

`lr = 0` 时仍执行乘加。若 `update` 中某个元素为 `NaN` 或正负无穷大，`var` 的对应元素会变为 `NaN`。

衰减乘法和更新乘加使用 FP32 计算。对于 BF16 参数，衰减结果先舍入到 BF16，再转回 FP32 参与乘加，最后舍入到 BF16 写回。任一次舍入溢出时，结果均为对应符号的无穷大。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import muon_update

var = torch.nn.Parameter(torch.tensor([2.0, 2.0], device='npu'))
update = torch.tensor([3.0, 0.0], device='npu')

with torch.no_grad():
    muon_update(var, update, lr=0.25, weight_decay=0.5)
```

两个元素衰减后均为 `1.75`。第一个元素再减去 `0.25 * 3.0`，第二个元素的更新量为零，因此 `var` 更新为 `[1.0, 1.75]`。

需要配合 `torch.compile` 使用时，固定输入形状、数据类型、`lr` 和 `weight_decay`，在 `torch.no_grad()` 下执行。

```python
compiled = torch.compile(muon_update, backend='npugraph_ex', fullgraph=True, dynamic=False)
with torch.no_grad():
    compiled(var, update, lr=0.25, weight_decay=0.5)
```

这次调用沿用上例更新后的参数，`var` 变为 `[0.125, 1.53125]`。

首次使用新的 `lr` 或 `weight_decay` 会触发重新编译和捕获。频繁更换这两个标量可能超过 Dynamo 的重编译上限，导致 `fullgraph=True` 调用报错。每步调整学习率时，建议在 eager 模式下执行写回。

## 测试

在配置好 Ascend 环境并安装本仓库后，运行完整精度和接口测试。

```bash
OPS_TILELANG_TEST_LEVEL=2 pytest tests/optim/test_muon_update.py -m 'not benchmark'
TILELANG_DEFAULT_TARGET=pto OPS_TILELANG_TEST_LEVEL=2 pytest tests/optim/test_muon_update.py -m 'not benchmark'
```

测试以 PyTorch NPU 的 `torch._foreach_mul_` 和 `torch._foreach_add_` 为参考，按零容差检查更新结果和只读输入，覆盖 FP32、BF16、空输入、零学习率、尾块、切片与重叠检测、特殊值、溢出边界和 `torch.compile` 捕获与重放。

使用以下命令运行性能测试。

```bash
pytest tests/optim/test_muon_update.py -m benchmark --run-benchmark
```
