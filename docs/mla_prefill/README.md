# MLA prefill

[`mla_prefill`](../../src/cann_ops_tilelang/attention/mla_prefill.py) 在 Ascend NPU 上计算多头潜注意力的预填充前向结果。输入已完成投影和旋转位置编码。所有查询头共享同一份键和值，每个 token 只能看到本段开头至当前位置的 token。注意力分数按 `1 / sqrt(128 + 64)` 缩放。

## 接口

`mla_prefill(q, k, qr, kr, cu, layout)`

| 参数 | 形状或取值 | 含义 |
| --- | --- | --- |
| `q` | `[tokens, heads, 512]` | 内容查询 |
| `k` | `[tokens, 512]` | 同时作为内容键和值的潜向量 |
| `qr` | `[tokens, heads, 64]` | 查询的 RoPE 分量 |
| `kr` | `[tokens, 64]` | 键的 RoPE 分量 |
| `cu` | 主机整数列表或元组 | 累计序列边界，从 0 开始，严格递增，末项为 `tokens` |
| `layout` | `'TND'` | 按 token、查询头、特征维排列 |

`tokens` 为所有非空序列的总长度，`heads` 取 1 至 128。`q`、`k`、`qr`、`kr` 须为连续的 BF16 张量，采用 `torch.strided` 布局和 **ND 物理格式**。

调用方须在执行算子、捕获和重放计算图前绑定目标 NPU，确保四个输入均位于当前设备。算子内部不切换设备，也不重复检查输入设备是否一致。

`layout='TND'` 描述查询张量的逻辑维度顺序。算子不检查或转换物理格式，调用方须在调用和图重放时保证输入为 ND。`is_contiguous()` 无法保证物理格式为 ND，直接传入 `FRACTAL_NZ` 等非 ND 张量可能导致计算结果错误。

## 输出

每次调用返回新分配的连续 ND 格式 BF16 张量，形状和设备与 `q` 相同。算子内部按需补齐 KV 并归并分片，输出仅包含有效 token。

## 调用示例

下面把长度为 127 和 129 的两段序列打包，在固定形状和固定分段边界下调用 `torch.compile`。

```python
import torch
import torch_npu

from cann_ops_tilelang import mla_prefill

options = dict(device='npu', dtype=torch.bfloat16)
q = torch.randn((256, 128, 512), **options)
k = torch.randn((256, 512), **options)
qr = torch.randn((256, 128, 64), **options)
kr = torch.randn((256, 64), **options)
cu = [0, 127, 256]


def model(q, k, qr, kr):
    return mla_prefill(q, k, qr, kr, cu, 'TND')


y = model(q, k, qr, kr)
compiled = torch.compile(model, backend='npugraph_ex', fullgraph=True, dynamic=False)
y_graph = compiled(q, k, qr, kr)
```

## 测试

[测试用例](../../tests/attention/test_mla_prefill.py) 将完整输出与 CANN FIA D512 逐位比较，另用 CPU FP32 参考校验选定行，并验证图捕获和重放。在仓库根目录运行以下命令。

```bash
python -m pytest tests/attention/test_mla_prefill.py -m 'not benchmark'
python -m pytest tests/attention/test_mla_prefill.py -m benchmark --run-benchmark
```

## 已知限制

- 输入和补齐后的查询行偏移须在有符号 int32 范围内，`tokens × heads` 不得超过 `2**31 - 1`。
- [分块计划](../../src/cann_ops_tilelang/attention/mla_prefill.py) 根据物理 Cube 核数确定 KV 切点。每个工作 Cube 核需要两个 Vector 核，Vector 核预算小于 2 时会报错。
- 极大的有限 BF16 输入可能使归一化前的 FP32 加权和溢出，导致输出为无穷大。
