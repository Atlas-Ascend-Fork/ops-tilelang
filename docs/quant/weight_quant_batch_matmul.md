# WeightQuantBatchMatmul

按输出列将 int8 权重反量化，再执行二维矩阵乘和可选的偏置加法。反量化的加法、乘法按输入 dtype 舍入，矩阵乘以 FP32 累加。

```text
w = (weight + antiquant_offset) * antiquant_scale
y = x @ w + bias
```

省略 `antiquant_offset` 或 `bias` 时，对应加数为零。

## 接口

```python
weight_quant_batch_matmul(x, weight, antiquant_scale, antiquant_offset=None, bias=None)
```

| 参数 | 要求 |
| --- | --- |
| `x` | 连续 FP16 或 BF16 NPU 矩阵 `(M, K)`，`0 ≤ M ≤ 128`，K 为正的 256 倍数 |
| `weight` | 连续 int8 NPU 矩阵 `(K, N)`，N 为正的 64 倍数 |
| `antiquant_scale` | 含 N 个元素的连续张量，与 `x` 同 dtype |
| `antiquant_offset` | 可选，形状要求与缩放因子相同，与 `x` 同 dtype |
| `bias` | 可选，含 N 个元素的连续张量。FP16 输入配 FP16 bias，BF16 输入配 FP32 bias |

调用方须确保所有 NPU 输入张量均位于当前使用的同一张 NPU 上，不支持跨卡混用。

所有 NPU 输入张量均须采用 ND 格式并在内存中连续。算子不检查或转换存储格式，不支持 NZ 格式。若上游产生了 `FRACTAL_NZ` 等非 ND 格式的张量，调用方需在调用算子前使用 `x = torch_npu.npu_format_cast(x, torch_npu.Format.ND)` 将其转换为 ND 格式。

## 输出

返回形状为 `(M, N)` 的矩阵，dtype 与 `x` 相同。`M=0` 时返回空矩阵。 接口在当前 NPU 上分配输出，不接受 `out=`。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import weight_quant_batch_matmul

x = torch.randn(4, 256, device='npu', dtype=torch.bfloat16)
weight = torch.randint(-6, 7, (256, 128), device='npu', dtype=torch.int8)
scale = torch.ones(128, device='npu', dtype=x.dtype)
bias = torch.zeros(128, device='npu', dtype=torch.float32)
y = weight_quant_batch_matmul(x, weight, antiquant_scale=scale, bias=bias)
```

## torch.compile 入图

以下示例使用上面的输入进行固定形状前向推理。支持 FP16 和 BF16 输入，以及分别启用或省略偏移和偏置。偏移、偏置的有无或输入元信息变化可能触发重新编译。

```python
with torch.inference_mode():
    compiled = torch.compile(weight_quant_batch_matmul, backend='npugraph_ex', fullgraph=True, dynamic=False)
    result = compiled(x, weight, antiquant_scale=scale, bias=bias)
```

如需跨次保留结果，请在下次重放前复制输出。以下测试检查算子注册、空输入、ACL Graph 捕获与重放，并对照参考实现验证输入更新后的结果。

```bash
pytest tests/quant/test_weight_quant_batch_matmul.py -k 'compile or graph_contract'
```

## 测试

`WeightQuantBatchMatmul` 将 L0C 的行分块补齐到至少一个列分块的宽度，满足 L0C 到 UB 的源步幅约束。K 为 256 时，默认每块处理 64 列。如果 M 不超过 16 且可用 AI Core 数量至少为 N / 32，则每块处理 32 列，一个向量同时处理两行。遇到奇数行时，仅写回有效行。

未传入 `antiquant_offset`、行数不超过 16 且列分块为 64 时，每个向量子核沿 K 方向每次处理 64 个元素，其他配置每次处理 128 个元素。传入偏移量且 K 方向只有一个分块时，在反量化时直接转换偏移量与缩放因子，避免重复读写。当 `x` 为 FP16 且未传入偏移量时，int8 权重直接转换为 FP16 后乘以缩放因子。输出阶段按列加载偏置，以 FP32 精度在各行间复用。

L0 测试覆盖 FP16 和 BF16 输入分别启用或省略 bias、offset 的八种组合。性能回归将这八种组合的耗时逐条与 A5 基线比较。

验证环境为 Ascend950PR_9599、CANN 9.3.0、PyTorch 2.10.0+cpu 和 torch_npu 2.10.0。已在 TileLang 0.1.15+cpu.git194c1b89 和 0.1.16 上验证 auto 和 PTO 后端的正确性与入图。切换可用 AI Core 数量时，测试会检查图重新捕获、回放及实际启动的分块数。

在仓库根目录运行正确性与接口测试。

```bash
pytest tests/quant/test_weight_quant_batch_matmul.py -m 'not benchmark'
```

性能回归使用 msprof（warmup=0、rep=30），相对阈值为 10%，绝对阈值为 1 µs。

```bash
pytest tests/quant/test_weight_quant_batch_matmul.py -m benchmark --run-benchmark \
    --benchmark-regression-threshold=0.10 --benchmark-min-delta-us=1.0
```

刷新当前测试用例的显存画像和 A5 性能基线。

```bash
pytest tests/quant/test_weight_quant_batch_matmul.py -m 'not benchmark' --refresh-mem
pytest tests/quant/test_weight_quant_batch_matmul.py -m benchmark --run-benchmark --refresh-baseline
```

[测试说明](../../tests/README.md)
