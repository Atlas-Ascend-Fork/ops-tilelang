# 单卡归约算子（`reduce_sum` / `reduce_max` / `reduce_mean`）

这组算子用于在单张 Ascend 950 NPU 上做张量归约，包含三个公开接口：`reduce_sum`（求和）、`reduce_max`（只返回最大值，不返回下标）和 `reduce_mean`（求均值）。三个接口都只提供前向计算，不注册反向传播，不支持自动求导。

## 数学定义

设输入张量 `x` 有 `n` 维，实际参与归约的维度集合为 `D`，把 `D` 中各维度的长度连乘，得到每次归约的元素个数 `R`（当 `x` 是 0 维标量、`D` 为空集时，`R = 1`）。对于 `R > 0` 的常规情况（`R == 0` 的空归约规则见下文边界约定），记输出张量中位置 `p` 对应的 `R` 个输入元素依次为 `x_i`（`i` 从 `0` 到 `R - 1`）：

$$
\text{reduce\_sum}(x)[p] = \sum_{i=0}^{R-1} x_i
$$

$$
\text{reduce\_max}(x)[p] = \max_{0 \le i < R} x_i
$$

$$
\text{reduce\_mean}(x)[p] = \frac{1}{R} \sum_{i=0}^{R-1} x_i
$$

其中 `reduce_sum` 和 `reduce_mean` 内部统一在 FP32 精度下累加（全 `-0.0` 输入返回 `+0.0`，与 PyTorch CPU 一致），最后按输出数据类型（默认与输入相同，也可以通过 `dtype` 参数指定）舍入写回；`reduce_max` 直接比较元素大小，按输入原来的数据类型写回，只要归约元素里包含 `NaN`，结果就输出 `NaN`，比较 `-0.0` 和 `+0.0` 时按 IEEE 754 规则返回 `+0.0`（全 `-0.0` 时保留 `-0.0`）。

以二维张量 `x = [[1.0, 2.0, 3.0, 4.0], [-5.0, 6.0, 0.0, 3.0]]` 为例（单维归约需要传入单元素元组或列表，例如 `dim=(-1,)`，详见下文接口说明）：

- `reduce_sum(x, dim=(-1,))` 输出 `[10.0, 4.0]`。
- `reduce_max(x, dim=(0,), keepdim=True)` 输出 `[[1.0, 6.0, 3.0, 4.0]]`。
- `reduce_mean(x)`（`dim=None`，对全部维度做全张量归约）输出标量 `1.75`。

## 接口

```python
reduce_sum(x, dim=None, keepdim=False, dtype=None)
reduce_max(x, dim=None, keepdim=False)
reduce_mean(x, dim=None, keepdim=False, dtype=None)
```

各参数要求如下：

| 参数 | 要求 |
|---|---|
| `x` | Ascend NPU 上连续存储的常规（`strided`）浮点张量，支持任意维数（含 0 维标量）；数据类型支持 `float16`、`bfloat16`、`float32`；物理存储格式须为与逻辑维序一致的线性格式（`ND` / `NCHW` / `NCDHW` / `NC` / `NCL`，否则抛出 `ValueError`）；支持 `storage_offset` 非零的连续切片，也支持空张量 |
| `dim` | 需要归约的维度，可传 `tuple[int, ...]`、`list[int]` 或 `None`，默认 `None`（接口类型注解写为 `Sequence[int] \| None`，受 PyTorch 自定义算子 schema 限制，实际调用只接受元组、列表或 `None`）。传 `None` 或空序列（`()`、`[]`）表示对全部维度归约；单维归约需传单元素元组或列表（如 `dim=(-1,)` 或 `dim=[1]`）；支持负数下标，不允许越界或重复维度 |
| `keepdim` | 布尔值，默认 `False`。为 `True` 时保留被归约的维度，并把它们的长度设为 `1`；为 `False` 时移除这些维度 |
| `dtype` | 仅 `reduce_sum` 和 `reduce_mean` 支持，默认 `None`（与 `x.dtype` 相同）；可指定为 `float16`、`bfloat16` 或 `float32`。`reduce_max` 输出类型固定与 `x.dtype` 相同 |

边界与数值约定：

- **空归约维度**：当被归约维度的长度乘积 `R == 0` 且输出元素数大于 `0` 时，`reduce_sum` 返回全 `0`，`reduce_mean` 返回全 `NaN`，`reduce_max` 抛出 `ValueError`。当未归约维度里存在长度为 `0` 的维度（此时输出元素数为 `0`）时，三个接口都会返回对应形状的空连续张量。
- **累加与舍入方式**：`reduce_sum` 和 `reduce_mean` 内部按分块和并行方式在 FP32 下累加，最后按 IEEE 754 就近舍入到偶数（round-to-nearest-even）写回目标类型，不做饱和截断。对于 `reduce_mean`，当归约长度 `R` 超出 FP32 能精确表示的整数范围时，会把倒数 `1 / R` 拆成高精度两段再做缩放，避免把 `R` 直接转成 `float32` 带来截断误差。
- **数值范围与溢出约定**：对于全为有限值的归约切片，调用方需要保证切片内元素绝对值之和不超过 `FP32_MAX / 2`（约 `1.7014e38`），避免中间 FP32 累加溢出成 `±Inf`——因为接口只检查设备、类型、连续性、物理存储格式和维度是否合法，不会在调用前逐个元素扫描输入数值。在这个范围内，`float32` 和 `bfloat16` 输出都会保持有限，`float16` 输出达到 `65520` 时会按符号变为 `±Inf`。如果输入超出上述范围导致中间累加溢出，或者最终结果达到目标类型的溢出阈值（`float16` 为 `65520`，`bfloat16` 为 `0x1.ffp+127`、约 `3.3962e38`，`float32` 为 `0x1.ffffffp+127`、约 `3.4028e38`），都会写回带符号的 `±Inf`；一旦中间累加已经溢出，即使后面还有反号大数，也不保证能抵消回有限值。
- **窄精度溢出边界容差**：因为内部使用有限位宽的 FP32 累加，当数学真值非常接近窄精度溢出阈值（例如 `float16` 的 `65520`）、落在 FP32 累加舍入误差范围内时，结果在最大有限值与 `±Inf` 之间可能出现边界翻转，这属于允许范围内的行为。
- **暂不支持**：非连续输入、`FRACTAL_NZ` / `NHWC` 等分形或轴重排 NPU 私有物理格式（运行期会抛出 `ValueError`，调用前需先通过 `torch_npu.npu_format_cast(x, 2)` 转为 `ND`）、命名张量（Named Tensor）、把单个整数直接传给 `dim`（需写成 `(axis,)` 或 `[axis]`）、通过 `out=` 指定预分配输出、原地修改（in-place）写法，以及反向传播。

## 输出

输出张量由算子独立分配，和 `x` 在同一张 NPU 卡上，内存连续，不与 `x` 共用底层存储，也不会修改输入 `x`。`reduce_max` 输出类型与 `x.dtype` 相同；`reduce_sum` 和 `reduce_mean` 输出类型为 `dtype`（未指定时与 `x.dtype` 相同）。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import reduce_max, reduce_mean, reduce_sum

x = torch.randn((4096, 7168), device='npu', dtype=torch.bfloat16)
y_sum = reduce_sum(x, dim=(-1,), keepdim=True)
y_max = reduce_max(x, dim=(-1,), keepdim=True)
y_mean = reduce_mean(x, dim=(-1,), keepdim=True, dtype=torch.float32)
```

配合 `torch.compile` 做固定形状推理调用：

```python
def forward(inp):
    return reduce_mean(inp, dim=(-1,), keepdim=True)

compiled = torch.compile(
    forward,
    backend='npugraph_ex',
    fullgraph=True,
    dynamic=False,
)
with torch.inference_mode():
    y = compiled(x)
```

首次调用时会触发 kernel 编译和图捕获；后续如果输入形状、归约维度或数据类型发生变化，会重新编译。图捕获完成后，重放阶段直接执行已捕获的图而不再走 Python 侧物理格式校验，因此重放输入需要保持同样的线性物理存储格式；若通过零拷贝静态输入地址重放，还需保持 32 字节基址对齐。

## 测试

配置好 Ascend 环境并安装本仓库后，可运行精度、边界与图捕获回归测试（`OPS_TILELANG_TEST_LEVEL` 支持 `0` 核心 / `1` 默认 / `2` 全量，设为 `2` 时跑全量用例）：

```bash
OPS_TILELANG_TEST_LEVEL=2 pytest tests/tensor/test_reduce_ops.py -m 'not benchmark'
```

测试以独立的 CPU FP64 实现作为参考：对于有限值结果，`reduce_max` 要求与参考值逐位完全一致，`reduce_sum` 和 `reduce_mean` 按归约长度对应的 FP32 累加误差和目标类型舍入误差上限核对精度。此外，测试还会严格比对 `NaN`、`+Inf`、`-Inf` 的位置和符号，并覆盖空维度、非零 `storage_offset`、参数校验以及 `npugraph_ex` 图捕获与重放。

运行内置的性能基准测试（包含 8 档代表性形状）：

```bash
pytest tests/tensor/test_reduce_ops.py -m benchmark --run-benchmark
```

## 与 CANN 原生算子对比

测试环境：Ascend 950，CANN `9.3.0~weekly.20261021.01`，PyTorch / `torch_npu` `2.10.0`，TileLang `f2b8866e`。

对比口径：在同一张 Ascend 950 上、同一轮测试里交替运行本算子（`reduce_sum` / `reduce_max` / `reduce_mean`）和 CANN 原生算子（`torch.sum` / `torch.amax` / `torch.mean`），统计设备侧 kernel 执行耗时，输出与输入保持相同数据类型（`dtype=None`）。下表列出 19 个典型业务形状的对比结果，按单次读写总数据量从大到小排列；相对加速比 = CANN 原生耗时 ÷ 本算子耗时，数值大于 `1.00×` 表示本算子更快。

| 操作 | 输入形状 | `dim` | `keepdim` | 数据类型 | 相对 CANN 原生加速比 |
|---|---|---|---|---|---:|
| `reduce_max` | `512×129280` | `(-1,)` | `True` | `float32` | `1.04×` |
| `reduce_sum` | `512×129280` | `(-1,)` | `True` | `float32` | `1.05×` |
| `reduce_max` | `16160×4096` | `None` | `False` | `float32` | `0.99×` |
| `reduce_sum` | `16160×4096` | `None` | `False` | `float32` | `0.99×` |
| `reduce_mean` | `2048×28672` | `(-1,)` | `True` | `float32` | `1.00×` |
| `reduce_mean` | `4096×4×5120` | `(1,)` | `False` | `bfloat16` | `1.16×` |
| `reduce_sum` | `4096×4×5120` | `(1,)` | `False` | `bfloat16` | `1.17×` |
| `reduce_mean` | `4096×4096` | `(-1,)` | `True` | `float32` | `1.19×` |
| `reduce_sum` | `4096×4096` | `(-1,)` | `True` | `float32` | `1.21×` |
| `reduce_max` | `4096×7168` | `(-1,)` | `True` | `bfloat16` | `2.02×` |
| `reduce_mean` | `4096×7168` | `(-1,)` | `True` | `bfloat16` | `2.06×` |
| `reduce_sum` | `4096×7168` | `(-1,)` | `True` | `bfloat16` | `2.00×` |
| `reduce_sum` | `16384×384` | `(0,)` | `False` | `float32` | `1.07×` |
| `reduce_max` | `65536×128` | `(-1,)` | `True` | `bfloat16` | `0.99×` |
| `reduce_mean` | `65536×128` | `(-1,)` | `True` | `bfloat16` | `1.08×` |
| `reduce_mean` | `16384×512` | `(-1,)` | `True` | `bfloat16` | `2.27×` |
| `reduce_sum` | `32×128×512` | `(1,)` | `False` | `float32` | `1.06×` |
| `reduce_max` | `262144×8` | `(-1,)` | `False` | `bfloat16` | `4.38×` |
| `reduce_sum` | `4×6` | `(-1,)` | `True` | `float32` | `1.77×` |
