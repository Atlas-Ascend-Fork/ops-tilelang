# MX 格式 E8M0 缩放因子计算（`quant_mx_scale`）

`quant_mx_scale` 运行在单张 Ascend 950 NPU 上，沿输入张量最后一维按固定块长分块，为每个块计算 Microscaling（MX）量化所需的 8 位无符号纯指数缩放因子（简称 E8M0 / UE8M0，对应 PyTorch 中的 `float8_e8m0fnu`）。接口只输出缩放因子，不生成量化后的数据张量，不输出缩放因子的倒数，也不支持自动求导和反向传播。

## 数学定义

E8M0 是偏置为 `127` 的 8 位无符号纯指数编码（8 位全部用来存指数，没有符号位和尾数位）：字节值 `e ∈ [0, 254]` 精确表示 `2^(e - 127)`（其中 `e = 0` 表示 `2⁻¹²⁷`，不是 `0.0`；这个数值在 FP32 中落在次正规范围内），字节 `255`（`0xFF`）表示 `NaN`，不编码 `0.0` 和 `±Inf`。

设输入浮点张量 `x`（支持 `bfloat16`、`float16`、`float32`）至少为一维，最后一维长度为 `D`。算子按正整数块长 `B`（参数 `block_size`）将输入沿最后一维划分为 `K = ceil(D / B)` 个连续块。当 `D` 不能被 `B` 整除时，默认允许补齐末尾不足一整块的尾块（`allow_tail_pad=True`），缺失的位置按 `0.0` 处理，等价于只对实际剩余的 `D % B` 个元素求最大绝对值；若将 `allow_tail_pad` 设为 `False`，遇到不能整除的输入会直接报错。

计算时，先把块内每个元素无损转为 IEEE 754 FP32：若块内包含任意 `NaN` 或 `±Inf`，直接输出 `255`（`0xFF`）；否则计算块内最大绝对值 `amax = maxᵢ |xᵢ|`，再按下面两种编码算法之一得到缩放因子字节 `e`（各参数默认值见下文“接口”一节）：

**`scale_alg = 'rceil'`（默认）**：直观上，该算法先把 `amax` 按 `clamp_min`（默认 `0.0`）做下限截断，得到 `amax' = max(amax, float32(clamp_min))`；再除以目标量化格式能表示的最大有限正数 `Q_max`（由 `elem_dtype` 决定，也可用 `dst_type_max` 覆盖），得到 IEEE 754 FP32 商 `s = amax' / float32(Q_max)`，用来把块内最大值缩放到 `[-Q_max, Q_max]` 范围内；最后把 `s` 向上取整到最近的 2 的整数次幂。当 `s` 不超过 E8M0 最小值 `2⁻¹²⁷`（FP32 次正规编码 `0x00400000`）时输出 `0`；当 `s` 超过 E8M0 最大值 `2¹²⁷`、或在很小的 `dst_type_max` 下导致 FP32 除法上溢为 `+Inf` 时，输出 `255`（`NaN`）。

按位精确定义如下：将 `s` 按无符号 32 位整数解释为 `bits`，取指数 `exp = (bits >> 23) & 0xFF` 和尾数 `man = bits & 0x7FFFFF`（下式中的指示符号在条件成立时取 `1`，否则取 `0`）：

$$
e = \begin{cases}
1, & \text{exp} = 0 \text{ 且 } \text{man} > \text{0x400000} \\
0, & \text{exp} = 0 \text{ 且 } \text{man} \le \text{0x400000} \\
\text{exp} + \mathbb{I}[\text{man} > 0], & 1 \le \text{exp} \le 253 \\
254, & \text{exp} = 254 \text{ 且 } \text{man} = 0 \\
255, & (\text{exp} = 254 \text{ 且 } \text{man} > 0) \text{ 或 } \text{exp} = 255
\end{cases}
$$

**`scale_alg = 'ocp_floor'`（按 OCP MX v1.0 规范第 6.3 节）**：该算法不使用 `clamp_min` 和 `dst_type_max`。直观上是直接取 `amax` 的 2 的幂次下界，再减去目标格式的最大指数 `emax = floor(log2(Q_max))`（由 `elem_dtype` 决定）。将 `amax` 按无符号 32 位整数解释为 `bits`，取指数 `exp = (bits >> 23) & 0xFF`：当 `exp == 0`（包含 `0.0` 及全部 FP32 次正规数）时输出 `0`；当 `1 ≤ exp ≤ 254` 时输出 `clamp(exp - emax, 0, 254)`。

以长度 `32` 的单个块和默认 `elem_dtype = 'fp8_e4m3fn'`（`emax = 8`、`Q_max = 448.0`）为例：

- 块内全为 `0.0` 时，`rceil`（`clamp_min = 0.0`）和 `ocp_floor` 都输出 `0`（对应 `2⁻¹²⁷`）；若设置 `clamp_min = 1e-4`，`rceil` 计算 `1e-4 / 448.0 ≈ 2.232e-7`，向上取整到 `2⁻²²`（约 `2.384e-7`），输出 `-22 + 127 = 105`。
- 块内最大绝对值为 `448.0` 时：`rceil` 按 `448.0 / 448.0 = 1.0 = 2⁰` 输出 `127`；`ocp_floor` 因 `448.0` 落在 `[2⁸, 2⁹)`（FP32 指数 `exp = 135`），按 `135 - 8` 同样输出 `127`。
- 块内最大绝对值为 `449.0` 时：`rceil` 因 `449.0 / 448.0 > 1.0` 向上取整输出 `128`；`ocp_floor` 因 `449.0` 仍落在 `[2⁸, 2⁹)`（`exp = 135`），按 `135 - 8` 仍输出 `127`。
- 块内任意位置出现 `NaN` 或 `±Inf` 时，无论其余元素多大、无论是否设置 `clamp_min`，都输出 `255`（`0xFF`）。

## 接口

```python
quant_mx_scale(
    x,
    block_size=32,
    *,
    elem_dtype='fp8_e4m3fn',
    scale_alg='rceil',
    dst_type_max=None,
    clamp_min=0.0,
    out_dtype=torch.uint8,
    layout='compact',
    allow_tail_pad=True,
)
```

各参数要求如下：

| 参数 | 要求 |
|---|---|
| `x` | 当前 Ascend NPU 上连续存储的常规（`strided`）浮点张量，至少为一维；支持 `bfloat16`、`float16`、`float32`；默认要求输入为 `ND` 物理格式（不做运行期格式检查，也不在算子内切卡，调用前须由调用方绑定好当前设备并确保输入为 `ND` 格式）；支持非零 `storage_offset` 的连续切片与空张量 |
| `block_size` | 正整数，默认 `32`；传入非正整数时抛出 `ValueError`。块长为 `32`、`64`、`128` 时走向量化快路径，其余正整数同样支持且结果按位精确 |
| `elem_dtype` | 目标量化格式名，默认 `'fp8_e4m3fn'`；支持 `'fp8_e4m3fn'`（`emax=8, Q_max=448.0`）、`'fp8_e5m2'`（`15, 57344.0`）、`'fp4_e2m1'`（`2, 6.0`）、`'fp4_e1m2'`（`0, 1.75`）、`'fp6_e3m2'`（`4, 28.0`）、`'fp6_e2m3'`（`2, 7.5`）、`'none'`（`0, 1.0`，不按目标格式缩放，也可配合 `dst_type_max` 自定义上限） |
| `scale_alg` | 编码算法，默认 `'rceil'`；支持 `'rceil'` 与 `'ocp_floor'` |
| `dst_type_max` | 可选的正有限浮点数，默认 `None`。仅在 `scale_alg='rceil'` 时允许传入，按 FP32 值覆盖 `elem_dtype` 的默认 `Q_max`；在 `'ocp_floor'` 下传入非 `None`，或传入非正数、非有限数，以及转为 FP32 后上溢为无穷大或下溢为 `0.0` 时抛出 `ValueError` |
| `clamp_min` | 非负有限浮点数，默认 `0.0`。仅在 `scale_alg='rceil'` 时允许大于 `0`；传入负数、非有限数、超过 FP32 范围的数，或在 `'ocp_floor'` 下传入正数时抛出 `ValueError` |
| `out_dtype` | 输出数据类型，默认 `torch.uint8`；当前 PyTorch 支持 `torch.float8_e8m0fnu` 时也支持直接返回该类型（底层同为 1 字节 E8M0 编码） |
| `layout` | 输出布局，默认 `'compact'`；`'compact'` 输出形状 `(*x.shape[:-1], K)`；`'cann_pair'` 按 CANN MX 量化约定输出配对补齐形状 `(*x.shape[:-1], ceil(K / 2), 2)`，当最后一维的块数 `K` 为奇数时，末尾补位字节固定填 `0x00` |
| `allow_tail_pad` | 布尔值，默认 `True`。为 `True` 时允许 `D` 不能被 `block_size` 整除；为 `False` 时若不能整除则抛出 `ValueError` |

边界与限制说明：

- **精确度与次正规边界**：算子的所有实现路径都采用纯整型位运算求最大值与编码，不依赖容易触发硬件次正规数归零（FTZ/DAZ）的浮点除法，输出与 IEEE 754 FP32 定义逐位完全一致（0 比特误差）。FP32 次正规商的分界点 `s = 2⁻¹²⁷`（`0x00400000` 编码为 `0`，`0x00400001` 编码为 `1`）、`float16` 与 `bfloat16` 全部位模式以及 `qNaN`/`sNaN`/`±Inf` 均按位精确处理。
- **标量参数与 `custom_op` 调度约定**：`quant_mx_scale` 通过 `torch.library.custom_op` 注册了显式 schema（`block_size` 固定为 `int`，标量浮点参数按 `float`/`float?` 传入，`out_dtype` 按 `ScalarType` 传入）。经公开接口传入超出 `float64` 范围的标量时，会由 PyTorch 调度层抛出 `RuntimeError`；若直接调用内部校验函数，同样拒绝将 `bool` 作为整数或浮点标量传入。
- **默认输入格式与设备上下文约定**：算子默认输入张量为 `ND` 物理格式，运行期不做格式检查；若上游产生了 `FRACTAL_NZ` 等私有格式张量，调用前需由调用方先通过 `torch_npu.npu_format_cast(x, 2)`（`2` 对应 `ACL_FORMAT_ND`）转为 `ND`。算子内部也不做设备切换（`set_device`），默认进入算子前外层已绑定好 `x` 所在的当前 NPU 设备。
- **空张量**：当 `x.numel() == 0` 时直接返回正确形状、类型和设备的连续空张量，不启动设备 kernel。
- **暂不支持**：非连续输入、二维分块、沿非最后一维分块、`FRACTAL_NZ` 等非 `ND` 私有物理格式、命名张量（Named Tensor）、通过 `out=` 指定预分配输出，以及自动求导与反向传播。

## 输出

输出张量由算子独立分配，位于 `x` 所在的 NPU 设备上，内存连续，不与 `x` 共用底层存储，也不会修改输入 `x`。`layout='compact'` 时形状为 `(*x.shape[:-1], ceil(D / block_size))`，`layout='cann_pair'` 时形状为 `(*x.shape[:-1], ceil(ceil(D / block_size) / 2), 2)`，数据类型为 `out_dtype`。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import quant_mx_scale

x = torch.randn((4096, 5120), device='npu', dtype=torch.bfloat16)
scale_compact = quant_mx_scale(x, 32, elem_dtype='fp8_e4m3fn', clamp_min=1e-4)
scale_pair = quant_mx_scale(x, 32, elem_dtype='fp8_e4m3fn', layout='cann_pair')
```

配合 `torch.compile` 固定形状推理调用：

```python
def forward(inp):
    return quant_mx_scale(inp, 32, elem_dtype='fp8_e4m3fn', scale_alg='rceil', clamp_min=1e-4)

compiled = torch.compile(
    forward,
    backend='npugraph_ex',
    fullgraph=True,
    dynamic=False,
)
with torch.inference_mode():
    scale = compiled(x)
```

首次调用会触发 kernel 编译与图捕获；输入形状、数据类型或算子参数（如 `block_size`、`elem_dtype` 等）变化时会重新编译。

## 测试

配置好 Ascend 950 环境并安装本仓库后，可按需运行以下测试（`OPS_TILELANG_TEST_LEVEL` 支持 `0` 核心 / `1` 默认 / `2` 全量）：

```bash
# 纯 CPU 参考校验、参数校验与 FakeTensor 隔离测试
pytest tests/quant/test_quant_mx_scale.py -m 'not npu and not benchmark'

# 全量（Level 2）精度、位模式穷举与图捕获重放测试
OPS_TILELANG_TEST_LEVEL=2 pytest tests/quant/test_quant_mx_scale.py -m 'not benchmark'

# 仓库标准两阶段测试脚本（Level 0）
OPS_TILELANG_TEST_LEVEL=0 ./scripts/run_test.sh tests/quant/test_quant_mx_scale.py

# 性能基准测试
pytest tests/quant/test_quant_mx_scale.py -m benchmark --run-benchmark
```

数值测试以独立 CPU 实现 `tests/quant/quant_mx_scale_ref.py` 为参考，要求输出与参考逐位完全一致（0 比特误差），主要覆盖：

- **数据类型与编码算法**：`bfloat16`/`float16`/`float32` 输入、7 种 `elem_dtype`、`rceil` 与 `ocp_floor` 两种算法；
- **极端数值与形状边界**：穷举 `float16` 与 `bfloat16` 各自全部 65,536 种位模式、FP32 次正规分界 `2⁻¹²⁷` 与 `FLT_MAX` 边界、各执行路径上的 `sNaN`/`±Inf` 传播、首地址不按 32 字节对齐的连续切片、各类输入规模下的尾块处理，以及 `cann_pair` 奇数块末尾补 `0x00`（即使开启 `clamp_min > 0` 也不被污染）；
- **接口与图模式**：`torch.library.opcheck`、`FakeTensorMode` 隔离与符号形状（`SymInt`）推导、`npugraph_ex` 捕获重放、动态 `block_size` 重编译，以及修改运行时核数配置后的图重捕获；
- **三方逐位对照**：将本算子、CPU 参考实现与 CANN 融合算子 `torch_npu.npu_dynamic_mx_quant`（见下节说明）的缩放因子输出逐位对照。

## 设备性能

当前 Ascend 950 CANN 环境没有只计算 E8M0 缩放因子的独立原生算子（`torch_npu.npu_dynamic_mx_quant` 为融合量化算子，仅覆盖 `block_size=32`/`64` 下的 `cann_pair` 配对布局，且同时写出量化后的数据张量）。下面给出单卡 Ascend 950 上 20 组典型业务形状的实测设备性能。

测量环境与口径：

- 硬件与软件：单卡 Ascend 950，CANN `9.3.0~weekly.20261021.01`，PyTorch / `torch_npu` `2.10.0`，TileLang `0.1.15+cpu.gitf2b8866e`。
- 计时方式：预先在 NPU 全局显存（GM）上分配 `4～32` 组互不重叠的输入/输出缓冲区并按组轮换调用（对中大型输入，再次复用同一组缓冲区前的累计读写量大于 L2 缓存容量，用来避免反复命中 L2 缓存导致带宽虚高；调用前不额外清 L2 缓存），通过 `torch_npu.profiler` Level0 采集设备侧 kernel 执行耗时，取 12 次重复的中位数（单位 `µs`）。
- 读写字节与有效带宽：按接口的逻辑输入读取字节 `R` 与逻辑输出写入字节 `W` 之和计算，算子片上临时缓冲不计入分子；有效带宽 `= (R + W) / (设备耗时 × 1000)`（单位 `GB/s`，按 `1 GB = 10⁹` 字节、设备耗时单位 `µs` 计算；下表 `逻辑数据量` 仍按二进制 `MiB = 2²⁰` 字节展示）。
- 带宽利用率分母：在同一张 Ascend 950 上，用只做数据搬运的纯 SIMD 双缓冲带宽基准 kernel，按各档位精确的逻辑读写比 `R:W`（例如 `16453×500` 非整除尾块为 `125:2`，`32768×448` 按 `cann_pair` 奇数块补齐后为 `112:1`），在每组 `1536 MiB` 工作集上按 4 组轮换测得饱和参考带宽（并在两个独立进程中交叉核对，两次测量差异为 `0.02%～0.11%`）：`64:1` 为 `1547.69 GB/s`、`125:2` 为 `1548.94 GB/s`、`112:1` 为 `1578.75 GB/s`、`128:1` 为 `1582.46 GB/s`、`256:1` 为 `1593.40 GB/s`、`512:1` 为 `1591.66 GB/s`。不同读写比对应的饱和参考带宽不同，因此有效带宽相近或略高的档位，带宽利用率可能略有差异。

下表列出全部 20 组配置的实测设备性能，按逻辑读写总字节从大到小排列（`逻辑数据量` 为 `R + W`，单位 `MiB`）：

| 输入形状 | 输入类型 | `block_size` | `scale_alg` | `layout` | 逻辑数据量 (MiB) | 设备耗时 (µs) | 有效带宽 (GB/s) | 带宽利用率 |
|---|---|---:|---|---|---:|---:|---:|---:|
| `65536×7168` | `bfloat16` | 32 | `rceil` | `compact` | 910.00 | 617.34 | 1545.7 | 99.87% |
| `32768×7168` | `bfloat16` | 128 | `rceil` | `compact` | 449.75 | 298.86 | 1578.0 | 99.03% |
| `32768×5120` | `bfloat16` | 32 | `rceil` | `compact` | 325.00 | 222.65 | 1530.6 | 98.89% |
| `32768×5120` | `bfloat16` | 32 | `rceil` | `cann_pair` | 325.00 | 222.66 | 1530.5 | 98.89% |
| `32768×5120` | `bfloat16` | 32 | `ocp_floor` | `cann_pair` | 325.00 | 223.48 | 1524.9 | 98.53% |
| `32768×4096` | `float16` | 32 | `rceil` | `cann_pair` | 260.00 | 179.15 | 1521.8 | 98.33% |
| `16384×4096` | `float32` | 32 | `rceil` | `cann_pair` | 258.00 | 173.51 | 1559.2 | 98.53% |
| `32768×4096` | `bfloat16` | 128 | `rceil` | `compact` | 257.00 | 171.99 | 1566.9 | 98.34% |
| `16384×4096` | `float32` | 128 | `rceil` | `compact` | 256.50 | 171.60 | 1567.3 | 98.47% |
| `49152×2304` | `bfloat16` | 32 | `rceil` | `compact` | 219.38 | 151.65 | 1516.9 | 98.01% |
| `4096×24×256` | `bfloat16` | 32 | `ocp_floor` | `compact` | 48.75 | 35.30 | 1448.1 | 93.56% |
| `32768×512` | `bfloat16` | 32 | `rceil` | `compact` | 32.50 | 24.46 | 1393.1 | 90.01% |
| `2048×64×128` | `bfloat16` | 32 | `rceil` | `compact` | 32.50 | 24.49 | 1391.7 | 89.92% |
| `32768×448` | `bfloat16` | 64 | `rceil` | `cann_pair` | 28.25 | 21.16 | 1399.6 | 88.65% |
| `16453×500` | `bfloat16` | 32 | `rceil` | `compact` | 15.94 | 14.45 | 1156.9 | 74.69% |
| `16384×448` | `bfloat16` | 64 | `rceil` | `compact` | 14.11 | 11.91 | 1242.5 | 78.52% |
| `4096×1280` | `bfloat16` | 32 | `rceil` | `compact` | 10.16 | 9.05 | 1176.1 | 75.99% |
| `64×512` | `bfloat16` | 32 | `rceil` | `compact` | 0.063 | 1.81 | 36.8 | 2.38% |
| `32×448` | `bfloat16` | 64 | `rceil` | `compact` | 0.028 | 1.30 | 22.3 | 1.41% |
| `1×512` | `bfloat16` | 32 | `rceil` | `compact` | 0.001 | 0.93 | 1.1 | 0.07% |

注：

- 表末 3 组小形状的数据量不足 `64 KiB`，设备耗时（约 `0.9～1.8 µs`）主要由 kernel 固定启动与调度开销决定，带宽利用率自然偏低。
- 表中的 5 组 `cann_pair` 档位加上 `4096×24×256`、`16453×500` 两组按 `cann_pair` 拆包对照的档位（共 7 组），均与 CANN 融合算子 `torch_npu.npu_dynamic_mx_quant` 的缩放因子输出逐位完全一致。由于本算子不写出量化后的数据张量，相对融合算子的设备侧加速比（融合算子设备耗时 ÷ 本算子设备耗时）为 `1.07×～114.35×`：其中 4 组数据未命中 L2 缓存、实际走设备 HBM 读写的大规模档位为 `1.47×～1.60×`；`32768×448`（`block_size=64`、每行 7 个块，为奇数）上融合算子走较慢的回退路径，设备侧加速比达到 `114.35×`。
