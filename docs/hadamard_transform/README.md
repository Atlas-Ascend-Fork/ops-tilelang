# Hadamard 变换前向

`hadamard_transform` 沿输入张量最后一维做 Sylvester 顺序的 Walsh-Hadamard 变换，再乘以标量 `scale`。仅提供前向，不注册自动求导。

## 数学定义

对于最后一维长度为 $D$ 的每一行，变换独立执行：

- $H_1 = [1]$
- $H_{2D}$ 由左上 $H_D$、右上 $H_D$、左下 $H_D$、右下 $-H_D$ 拼成
- 等价地，$H_D[k, j] = (-1)^{\text{popcount}(k \mathbin{\&} j)}$
- $y[\dots, k] = \text{scale} \cdot \sum_{j=0}^{D-1} x[\dots, j] \cdot H_D[k, j]$

以 `[1, 2, 3, 4]` 为例：

- `scale = 1.0` 时，输出 `[10, -2, -4, 0]`。
- `scale = 0.5`（即 $1 / \sqrt{4}$）时，输出 `[5, -1, -2, 0]`。

接口不自动除以 $\sqrt{D}$，需要归一化时显式传入 `scale = D ** -0.5`。不生成随机符号，也不是逐元素乘法。

## 接口

```python
hadamard_transform(x, scale=1.0)
```

| 参数 | 要求 |
|---|---|
| `x` | Ascend NPU 上的连续浮点张量，形状 `(..., D)`，至少一维；支持 `float16`、`bfloat16`、`float32`；最后一维 `D` 为 1～32768 内的 2 的幂；允许非零 `storage_offset` 的连续切片，允许空张量（前面维度乘积为 0） |
| `scale` | 实数标量（经 `torch.library.custom_op` 的 `float` schema 传入），按 FP32 值解释，默认 `1.0`；支持 0 和负数；不接受 NaN、Inf 或转 FP32 后溢出的值 |

调用方保证 `x` 中元素有限且满足充分条件 `D * max(|x|) * max(1, |scale|) <= FP32_MAX / 2`（不发生设备 FP32 累加溢出）。在该条件下，`float16` 路径对 `65520` 溢出分界做精确边界判定；`bfloat16` 与 `float32` 路径使用标准 FP32 累加与缩放（逼近类型上界的极端输入按 FP32 舍入行为处理）。接口检查设备、类型、维度、长度、连续性和 `scale`，不逐元素扫描输入数值。

不支持非连续输入、非 2 的幂自动补零、预分配 `out=` 参数、原地修改和反向传播。

## 输出

输出由算子独立分配，与 `x` 同形状、同类型、同设备且连续，不与 `x` 共用存储，也不修改 `x`。空张量返回同形状同类型的空连续张量。

## 调用示例

```python
import math
import torch
import torch_npu

from cann_ops_tilelang import hadamard_transform

x = torch.randn((2, 4096, 16, 128), device='npu', dtype=torch.bfloat16)
y = hadamard_transform(x, scale=1.0 / math.sqrt(128))
```

配合 `torch.compile` 固定形状推理调用：

```python
compiled = torch.compile(
    hadamard_transform,
    backend='npugraph_ex',
    fullgraph=True,
    dynamic=False,
)
with torch.inference_mode():
    y = compiled(x, 1.0 / math.sqrt(128))
```

首次调用包含 TileLang 编译和图捕获开销。形状变化会触发重新编译。

## 测试

配置好 Ascend 环境并安装本仓库后，运行精度、边界和编译重放测试：

```bash
OPS_TILELANG_TEST_LEVEL=2 pytest tests/tensor/test_hadamard_transform.py -m 'not benchmark'
```

测试以 CPU FP64 变换结果为参考（在 `float16` 的 `65520` 溢出分界附近用精确整数与有理数复核），按逐行算术与输出类型舍入预算核对误差，并检查 NaN、Inf 位置与符号、空输入、非零 `storage_offset`、参数校验及 `npugraph_ex` 捕获重放。

运行性能测试：

```bash
pytest tests/tensor/test_hadamard_transform.py -m benchmark --run-benchmark
```

## 设备性能

测试环境：Ascend 950，CANN `9.3.0~weekly.20261021.01`，PyTorch / `torch_npu` `2.10.0`，TileLang `f2b8866e`。

测量口径：单卡固定采样 BF16、`D = 128`、`scale = 1 / sqrt(128)`，每次调用轮换独立的 NPU GM 输入缓冲区（16 份缓冲，32 次设备任务耗时取中位数，不含主机侧调用开销）。有效带宽按输入与输出逻辑字节之和除以设备耗时计算；带宽利用率以同卡大工作集等量读写实测饱和带宽 **3043.69 GB/s** 为分母。

实测结果（按规模从大到小排列）：

| 输入形状（BF16） | 设备耗时（µs） | 有效带宽（GB/s） | 带宽利用率 |
|---|---:|---:|---:|
| `4×4096×16×128` | 53.07 | 2528.88 | 83.09% |
| `3×4096×16×128` | 40.61 | 2478.99 | 81.45% |
| `2×4096×16×128` | 28.08 | 2389.87 | 78.52% |
