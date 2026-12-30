# 梯度范数裁剪（`grad_clip_norm`）

本模块在 Ascend 950 上提供三个纯异步、零主机同步的梯度范数统计与原地裁剪算子：

- `grad_clip_norm`：一步计算整组梯度的 FP32 全局范数并原地裁剪梯度，返回 0D FP32 范数张量；
- `grad_norm`：分布式两段式第一步，只读计算本地梯度列表的 FP32 全局范数，不修改输入梯度；
- `grad_clip_with_norm`：分布式两段式第二步，直接读取设备侧 `total_norm` 张量（如跨卡归约之后的全局范数），原地裁剪梯度。

三个公开接口底层均由 `torch.library.custom_op` 驱动，支持 `torch.compile(..., backend='npugraph_ex', fullgraph=True, dynamic=False)`，不支持自动求导和 `out=` 预分配输出。其中 `grad_norm` 直接对应 `CustomOpDef`；`grad_clip_norm` 与 `grad_clip_with_norm` 在常规执行（eager）下直接调用融合 `custom_op`（`1～128` 个离散或非 32 字节对齐梯度张量以及连续桶合并后的张量均在单 kernel 内完成），在 `torch.compile` 图模式下单张量走单修改参数融合 `custom_op`，多张量列表自动拆分为只读控制与逐张量原地缩放节点（`grad_clip_norm` 拆为 `grad_norm`、带副作用防消除标记的控制系数计算节点和逐张量原地缩放节点；`grad_clip_with_norm` 拆为带副作用防消除标记的控制系数计算节点和逐张量原地缩放节点），使图中每个修改节点至多修改 1 个张量，兼容 `npugraph_ex` 重放时共享存储切片偏移变化。

## 数学定义

记输入梯度列表包含全部元素 `x₁, x₂, …, x_N`，统一转换到 FP32 计算全局范数 `g`：

$$
g = \begin{cases}
\sqrt{\sum_{i=1}^{N} x_i^2}, & \text{norm\_type} = 2.0 \\
\max_{1 \le i \le N} |x_i|, & \text{norm\_type} = +\infty \\
\sum_{i=1}^{N} |x_i|, & \text{norm\_type} = 1.0
\end{cases}
$$

随后计算全局裁剪系数 `c`：

$$
c = \min\!\left(1,\; \frac{\text{max\_norm}}{g + \text{eps}}\right)
$$

当 `c < 1` 时，逐元素按 FP32 计算 `x_i' = x_i × c` 并按原数据类型原地写回；当 `c = 1` 时跳过写回，梯度按位保持原值（包括 `-0.0` 的符号位）。

特殊值与边界规则如下：

- 所有输入梯度元素总数为 0 时，`grad_clip_norm` 与 `grad_norm` 返回 `0.0`，`grad_clip_with_norm` 返回 `None`，不修改梯度；
- 输入中只要存在 `NaN`，全局范数为 `NaN`（优先于 `±inf`），裁剪后所有梯度元素变为 `NaN`；
- 输入不含 `NaN` 但存在 `±inf`，或真实范数超过 `FLT_MAX`（FP32 最大有限值，约 `3.4 × 10³⁸`）时，全局范数为 `+inf`，裁剪系数为 `0.0`（有限梯度归零，原 `±inf` 元素按 IEEE 754 乘法变为 `NaN`）；
- 当 `g = 0` 且 `eps = 0` 时，约定裁剪系数为 `1.0` 并跳过写回，不产生 `0 / 0` 的 `NaN`；
- 常规路径采用 SIMD 两项 Knuth 补偿累加，大幅值或极小幅值输入在设备侧 kernel 内自动按 2 的幂次重缩放并采用 48 位精确平方、三项补偿累加与两遍 90 位整数定点跨核/跨张量归约，避免长归约精度停滞、单张量累加精度丢失、结果依赖输入顺序或中间平方溢出与下溢；裁剪系数除法做 `2⁶⁴` 预缩放与单次舍入修正，避免极小的次正规数商被硬件刷零。

数值例子：

- 裁剪路径：设 `grads = [torch.tensor([3.0, -4.0], device='npu')]`、`max_norm = 2.5`、`norm_type = 2.0`、`eps = 0.0`。全局范数 `g = √(3² + (-4)²) = 5.0`，裁剪系数 `c = 2.5 ÷ 5.0 = 0.5`，梯度原地更新为 `[1.5, -2.0]`，返回标量张量 `5.0`。
- 跳过路径：若上例改传 `max_norm = 10.0`，则 `c = 1.0`，直接跳过写回，原梯度（含 `-0.0`）按位不变，返回 `5.0`。

## 接口

```python
grad_clip_norm(grads, max_norm, norm_type=2.0, eps=1e-6) -> torch.Tensor
grad_norm(grads, norm_type=2.0) -> torch.Tensor
grad_clip_with_norm(grads, max_norm, total_norm, eps=1e-6) -> None
```

| 参数 | 要求 |
|---|---|
| `grads` | 非空 `list[torch.Tensor]`（长度不设上限），所有张量数据类型一致，支持 `float32`、`bfloat16`、`float16`；维度为 `0～8`，支持 0 元素空张量，单个张量元素数不超过 `2³¹ - 1`；要求连续 `strided` 布局、指针按元素大小自然对齐且不带延迟取负标记（`is_neg() == False`） |
| `max_norm` | Python `float` 或 `int64` 范围内的 `int`（排除 `bool`），须为 `[0, FLT_MAX]` 内的有限值 |
| `norm_type` | Python `float` 或 `int64` 范围内的 `int`（排除 `bool`），支持 `2.0`、`float('inf')`、`1.0`，默认 `2.0` |
| `eps` | Python `float` 或 `int64` 范围内的 `int`（排除 `bool`），须为 `[0, FLT_MAX]` 内的有限值，默认 `1e-6` |
| `total_norm` | 仅 `grad_clip_with_norm` 使用；0D 或形状为 `(1,)` 的连续非负 `float32` 范数张量（含 `+inf` 与 `NaN`），指针 4 字节对齐且 `is_neg() == False`；接口不在主机侧读取校验设备值，若误传有限负值，设备侧仍按同一条件判断——当 `total_norm + eps <= max_norm`（如 `total_norm <= -eps`）或分母为 `0` 时跳过写回，否则按 `max_norm / (total_norm + eps)` 缩放；传入 `-inf` 时按非有限无穷处理并将系数置为 `0.0` |

设备与存储格式约定：

- **默认输入为连续标准 `ND` 物理格式**：算子只检查逻辑连续性，运行期不查询也不转换 NPU 物理存储格式；即使 `is_contiguous()` 返回 `True`，也不得传入 `FRACTAL_NZ` 等非 `ND` 格式张量。
- **设备由调用方绑定**：调用前请将当前 NPU 设为输入张量所在设备，算子内部不做 `set_device` 或切卡操作，也不检查输入张量的设备类型是否为 NPU；单张量常规热路径的设备一致性由 TileLang 框架检查，多张量列表、两段式接口（含 `total_norm`）、编译拆分路径以及全空短路路径在首次写入前先检查参与张量位于同一设备，确保跨设备异常时零部分写入。
- **多 kernel 发射提示**：常规执行下，`grad_clip_norm`、`grad_norm` 与 `grad_clip_with_norm` 底层 `T.copy` 直接支持任意元素对齐地址与非 32 字节对齐尾长，单个张量、`1～128` 个非空离散张量以及同一底层存储中可合并的连续切片均在单 kernel 内完成；当合并后仍有超过 `128` 个未合并的非空梯度切片时，按每批最多 `128` 个拆分为多批 kernel 发射（设批数 `B = ceil(N / 128)`，分别发射 `2B + 1`、`B + 1`、`B` 个 kernel），并在每次触发时无状态调用 `logging.getLogger('cann_ops_tilelang.optim.grad_clip_norm').warning(...)` 打印未合并的非空梯度切片数、本次发射的 kernel 数量以及回到单 kernel 的入参建议（单次控制在 `<= 128` 个张量，或打包进连续缓冲以触发连续切片合并）。
- **只读输入版本安全**：`grad_norm` 的 `grads` 以及 `grad_clip_with_norm` 的 `total_norm` 均保持严格只读，不挂入 `mutates_args`，在 `torch.no_grad()` 下不会递增其 autograd `_version` 计数，也不影响既有计算图的 `backward()`。
- **存储区间互不重叠**：单次调用中所有非空梯度张量（以及 `grad_clip_with_norm` 的 `total_norm`）占用的物理字节区间必须互不重叠；同一底层存储中的不重叠连续切片允许传入。在 `npugraph_ex` 静态图纯重放阶段不会重新执行 Python 侧区间校验，调用方在同形状重放时须继续保证各切片物理区间互不重叠。
- **标量精度对齐**：`max_norm` 与 `eps` 在进入设备计算前按单次 IEEE 754 FP32 舍入（`int64` 整数不做 `int64 -> float64 -> float32` 二次舍入）；接口不将任何设备数据拷回主机，也不调用设备同步。

## 调用示例

单卡一步裁剪：

```python
import torch
import torch_npu
from cann_ops_tilelang import grad_clip_norm

g0 = torch.tensor([3.0, -4.0], device='npu', dtype=torch.float32)
g1 = torch.zeros((1024,), device='npu', dtype=torch.float32)
total_norm = grad_clip_norm([g0, g1], max_norm=2.5, norm_type=2.0, eps=0.0)
```

分布式两段式裁剪（零主机同步）：

```python
import torch
import torch_npu
from cann_ops_tilelang import grad_clip_with_norm, grad_norm

g0 = torch.tensor([3.0, -4.0], device='npu', dtype=torch.float32)
g1 = torch.zeros((1024,), device='npu', dtype=torch.float32)

local_norm = grad_norm([g0, g1], norm_type=2.0)
total_norm = local_norm
# 分布式场景将 total_norm 替换为跨卡归约后的 global_norm（L2 常规幅值可先平方求和再开方，L1 求和，L∞ 求最大值）
# global_norm_sq = local_norm.square()
# torch.distributed.all_reduce(global_norm_sq)
# total_norm = global_norm_sq.sqrt()
grad_clip_with_norm([g0, g1], max_norm=1.0, total_norm=total_norm, eps=1e-6)
```

配合 `torch.compile` 固定形状捕获执行（承接上例中的 `g0`、`g1`）：

```python
compiled = torch.compile(
    grad_clip_norm,
    backend='npugraph_ex',
    fullgraph=True,
    dynamic=False,
)
with torch.no_grad():
    total_norm = compiled([g0, g1], 1.0, 2.0, 1e-6)
```

## 测试

配置好 Ascend 环境并安装本仓库后，运行全量功能、数值边界与图捕获回归（`OPS_TILELANG_TEST_LEVEL=2` 为全量回归档位）：

```bash
OPS_TILELANG_TEST_LEVEL=2 pytest tests/optim/test_grad_clip_norm.py -m 'not benchmark'
```

运行性能测试用例：

```bash
pytest tests/optim/test_grad_clip_norm.py -m benchmark --run-benchmark
```

测试以纯 CPU FP64 缩放范数实现和 PyTorch 原生 `torch.nn.utils.clip_grad_norm_` 为参考（确定性缩放路径与 `L∞` / 跳过路径按 0-ULP 逐位比对并附 BF16/FP16 1-ULP 丢更新负对照），覆盖三种数据类型、三种范数、0D～8D 张量、0 元素空张量、未对齐切片及同行 32 字节扇区并发写保护区、连续切片零拷贝合并、单 kernel 收敛与超 128 张量每次触发的无状态 `logging.warning` 告警、异构多张量与超过 256 个张量的列表、两段式等价性、长归约（`K = 65536`）防精度停滞、单张量高精度累加与精确溢出临界、多张量顺序无关归约、`int64` 标量单次舍入、次正规数防刷零、`NaN`/`Inf`/`-0.0` 边界、只读参数版本与反向传播安全、跨设备异常零部分写入、`opcheck`、`FakeTensorMode`（含常规与未绑定 `SymInt` 符号偏移重叠校验）、`aot_eager` 防校验节点 DCE 消除，以及 `npugraph_ex` 捕获重放与共享存储偏移/对齐切换（含 `grad_clip_with_norm` 单张量与 `total_norm` 共享存储切换偏移）。

## 设备性能

当前 Ascend 950 CANN 环境下没有单算子融合版梯度裁剪原生算子，`torch.nn.utils.clip_grad_norm_` 在设备侧拆分为 `aclnnForeachNorm`（按 24 个张量分批）、多条标量归约算子以及逐张量 `aclnnInplaceMul`。

测试环境与测量口径：

- **环境**：单卡 Ascend 950（56 个 AIV），CANN `9.3.0~weekly.20261021.01`，PyTorch / `torch_npu` `2.10.0`，TileLang `0.1.15+cpu.gitf2b8866e`。
- **计时方式**：在设备全局显存（GM）上预先分配多组互不重叠缓冲区并轮换调用（中大型档位一轮轮换经过的数据总量大于片上 L2 容量，避免跨次调用命中片上 L2，调用前不额外清 L2），用 `torch_npu.profiler` Level0 采集设备侧 kernel 执行耗时并取重复中位数，用来计算相对 PyTorch / CANN 组合路径的设备加速比。

按梯度总数据量（`1 MiB = 2²⁰` 字节）从大到小列出全部 18 档实测对比结果：

| 档位形态 | 数据类型 | 范数 | 模式 | 梯度总数据量 (MiB) | 相对 PyTorch / CANN 组合设备加速比 |
|---|---|---|---|---:|---:|
| 单张量 `442 MiB`（词表） | `float32` | `L2` | 裁剪 | 441.88 | 1.06× |
| 单张量 `256 MiB` | `float32` | `L2` | 裁剪 | 256.00 | 1.01× |
| 单张量 `256 MiB` | `bfloat16` | `L2` | 裁剪 | 256.00 | 1.03× |
| 单张量 `256 MiB` | `float16` | `L2` | 裁剪 | 256.00 | 1.12× |
| 单张量 `256 MiB` | `float32` | `L∞` | 裁剪 | 256.00 | 1.01× |
| 64 连续切片共 `256 MiB` | `float32` | `L2` | 裁剪 | 256.00 | 1.44× |
| 单张量 `256 MiB` | `float32` | `L1` | 裁剪 | 256.00 | 1.01× |
| 两段式（`grad_norm` + `grad_clip_with_norm`）单张量 `256 MiB` | `float32` | `L2` | 裁剪 | 256.00 | 1.02× |
| 单张量 `256 MiB` | `float32` | `L2` | 跳过 | 256.00 | 2.59× |
| 单张量 `256 MiB` | `bfloat16` | `L2` | 跳过 | 256.00 | 2.74× |
| 64 异构离散共 `185 MiB` | `float32` | `L2` | 裁剪 | 184.88 | 1.41× |
| 64 异构离散共 `185 MiB` | `float32` | `L2` | 跳过 | 184.88 | 3.46× |
| 128 异构离散共 `142 MiB` | `bfloat16` | `L2` | 裁剪 | 141.54 | 2.33× |
| 单张量 `64 MiB` | `float32` | `L2` | 裁剪 | 64.00 | 1.11× |
| 64 均匀离散共 `64 MiB` | `float16` | `L2` | 裁剪 | 64.00 | 2.84× |
| 17 个非对齐尾块张量共 `17 MiB` | `bfloat16` | `L2` | 裁剪 | 17.10 | 1.53× |
| 256 个小参数共 `13 MiB` | `float32` | `L2` | 裁剪 | 13.15 | 6.08× |
| 极小单张量 `64 KiB` | `float32` | `L2` | 裁剪 | 0.0625 | 6.14× |
