# GroupedMatmulSwigluQuant

按专家对输入行分组，与各自的 int8 权重做矩阵乘。结果按输入行和权重列反量化，将左右两半分别作为 SwiGLU 的门和值，最后逐行量化为 int8。

```text
v = (x[rows] @ weight[g]) * x_scale[rows, None] * weight_scale[g]
left, right = split(v, 2, dim=-1)
act = SiLU(left) * right
```

## 接口

```python
grouped_matmul_swiglu_quant(x, weight, weight_scale, x_scale, group_list)
```

| 参数 | 要求 |
| --- | --- |
| `x` | 连续 int8 NPU 矩阵 `(M, K)`，`K ≥ 32` |
| `weight` | 连续 int8 NPU 权重 `(E, K, N)`，`N` 为正的 32 倍数 |
| `weight_scale` | 连续 FP32 NPU 张量 `(E, N)`，每个专家每列一个缩放因子 |
| `x_scale` | 含 M 个元素的连续 FP32 NPU 张量，每行一个缩放因子 |
| `group_list` | 形状为 `(E,)` 的 int32 或 int64 张量，表示各专家的累计行终点，单调不减，最后一个终点为 M。相邻终点相同表示空专家 |

行数 `M` 由 `T.dynamic` 在运行时确定。内核直接读取 `group_list`，无需调用方构造路由表。对齐分组和逐行计算使用二分查找定位专家。宽输出按专家独立分块，内核根据分组终点跳过每个专家尾块的补齐行。

当权重形状、分组张量类型、后端、核数、执行路径和分块配置相同时，不同的行数和分组终点可复用同一个已编译内核。专家分布变化可能改变分块配置或执行路径，从而触发新的编译。

常规调用可以传入 CPU 或同设备的 NPU 分组张量。请先将 Python 列表或元组转换为张量。

调用方须确保所有 NPU 输入张量均位于当前使用的同一张 NPU 上，不支持跨卡混用。

所有 NPU 输入张量均须采用 ND 格式并在内存中连续。算子不检查或转换存储格式，不支持 NZ 格式。若上游产生了 `FRACTAL_NZ` 等非 ND 格式的张量，调用方需在调用算子前使用 `x = torch_npu.npu_format_cast(x, torch_npu.Format.ND)` 将其转换为 ND 格式。

## 输出

返回 `(y, scale)`。`y` 为形状 `(M, N/2)` 的 int8 量化结果，`scale` 为形状 `(M,)` 的 FP32 逐行缩放因子。`M=0` 时两者均为空。 接口在当前 NPU 上分配输出，不接受 `out=`。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import grouped_matmul_swiglu_quant

x = torch.randint(-6, 7, (32, 64), device='npu', dtype=torch.int8)
weight = torch.randint(-6, 7, (3, 64, 128), device='npu', dtype=torch.int8)
ws = torch.full((3, 128), 0.01, device='npu', dtype=torch.float32)
xs = torch.full((32,), 0.01, device='npu', dtype=torch.float32)
groups = torch.tensor([0, 16, 32], dtype=torch.int64, device=x.device)
y, scale = grouped_matmul_swiglu_quant(x, weight, ws, xs, groups)
```

## torch.compile 入图

以下示例使用上面的输入进行固定形状前向推理。入图时，`group_list` 必须与 `x` 位于同一张 NPU 上。保持形状和类型不变，更新张量中的分组终点即可在同一张图中切换分组。图内按行计算专家编号，支持空专家和非对齐分组。分组终点必须非负、单调且覆盖全部输入行。常规调用会拒绝不合法的分组，非空输入在图重放时遇到非法终点会返回全零量化结果和 NaN 缩放因子。

```python
groups = torch.tensor([0, 16, 32], dtype=torch.int64, device=x.device)
with torch.inference_mode():
    compiled = torch.compile(grouped_matmul_swiglu_quant, backend='npugraph_ex', fullgraph=True, dynamic=False)
    result = compiled(x, weight, ws, xs, groups)
```

如需跨次保留结果，请在下次重放前复制输出。以下测试检查算子注册、空输入、ACL Graph 捕获与重放，并对照参考实现验证输入更新后的结果。

```bash
pytest tests/moe/test_grouped_matmul_swiglu_quant.py -k 'compile or graph_contract'
```

## 测试

`GroupedMatmulSwigluQuant` 在非图捕获模式下为 64 个输出列（N=128）提供混合核。每个专家的行数必须为 16 的倍数，K 为 64 的倍数且不超过 1024。向量核将 int8 精确转换为 FP16，Cube 使用 FP32 累加，随后按 16 行计算 SwiGLU 并量化写回。因为每一项乘积的绝对值至多为 16384，此范围内每个整数部分和的绝对值至多为 2²⁴，可由 FP32 精确表示。

当 N > 128 且 K ≤ 1024 时，非图捕获路径也使用混合核。每块计算 64 个输出列，K 为 128 的倍数时采用 32 行、128 深度的分块，其余情况采用 64 行、64 深度的分块。尾块只写回有效行列，再由第二个内核归约各列块的峰值并逐行量化。其余形状和图捕获路径使用 int32 向量累加。

测试使用 CPU int32 矩阵乘作为参考，覆盖空专家、K 和输出列尾块、int8 极值、全零行，以及 K=1024 和 K=1088 的路径切换。动态分组测试连续改变行数和专家分配，逐次核对量化结果和缩放因子，并检查主内核与二次量化内核的复用情况。

验证环境为 Ascend950PR_9599、CANN 9.3.0、PyTorch 2.10.0+cpu、torch_npu 2.10.0 和 TileLang 0.1.15+cpu.git194c1b89。

在仓库根目录运行正确性与接口测试。

```bash
pytest tests/moe/test_grouped_matmul_swiglu_quant.py -m 'not benchmark'
```

性能回归使用 msprof（warmup=0、rep=30），相对阈值为 10%，绝对阈值为 1 µs。

```bash
pytest tests/moe/test_grouped_matmul_swiglu_quant.py -m benchmark --run-benchmark \
    --benchmark-regression-threshold=0.10 --benchmark-min-delta-us=1.0
```

刷新当前测试用例的显存画像和 A5 性能基线。

```bash
pytest tests/moe/test_grouped_matmul_swiglu_quant.py -m 'not benchmark' --refresh-mem
pytest tests/moe/test_grouped_matmul_swiglu_quant.py -m benchmark --run-benchmark --refresh-baseline
```

[测试说明](../../tests/README.md)
