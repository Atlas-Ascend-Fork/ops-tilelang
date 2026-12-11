# 按索引取值、写入与累加算子（`gather_scatter`）

本文档介绍 `tensor` 域中 5 个按索引取值、写入和累加算子的接口与行为，共包含 8 个公开入口：

- `index_select`：按指定维度的一维索引取出对应切片，返回新张量。
- `index_add` / `index_add_inplace`：按指定维度的一维索引，把 `alpha * source` 累加到对应切片，分别提供返回新张量和原地修改两个版本。
- `gather_elements`：按元素位置沿指定维度从 `x` 里取值，语义对齐 PyTorch 的 `torch.gather(x, dim, index)`（和本仓库已有的 `gather(x, index)` 不同，后者只按第 0 维整行取值且越界补 0）。
- `scatter` / `scatter_inplace`：按元素位置沿指定维度把 `src` 写入目标张量，分别提供返回新张量和原地修改两个版本。
- `scatter_add` / `scatter_add_inplace`：按元素位置沿指定维度把 `src` 累加到目标张量，分别提供返回新张量和原地修改两个版本。

这 5 个算子都在单张 Ascend NPU 上执行，暂不支持反向自动求导。

## 数学定义

### `index_select`

设输入张量 `x` 有 `r` 维、第 `d` 维长度为 `s_d`，沿维度 `d` 传入长度为 `M` 的一维索引 `index`。输出张量 `y` 其余各维长度和 `x` 一样，只把第 `d` 维长度换成 `M`：

$$
y[\dots, i, \dots] = x[\dots, \text{index}[i], \dots], \qquad 0 \le i < M
$$

例子：`x = [[10, 20], [30, 40]]`、`dim = 0`、`index = [1, 0, 1]` 时，输出为 `[[30, 40], [10, 20], [30, 40]]`。

### `index_add` / `index_add_inplace`

设输出张量 `y` 的初始值等于 `self_tensor`，源张量 `source` 除第 `d` 维长度为 `M` 外，其余维度形状和 `self_tensor` 一样。算子把所有满足 `index[k] = j` 的源切片乘以标量 `alpha`，再累加到 `y` 的第 `j` 片上：

$$
y[\dots, j, \dots] = \text{self}[\dots, j, \dots] + \sum_{\text{index}[k] = j} \alpha \cdot \text{source}[\dots, k, \dots]
$$

例子：`self_tensor = [[1.0, 2.0], [3.0, 4.0]]`、`dim = 0`、`index = [0, 0, 1]`、`source = [[0.5, 1.0], [1.5, 2.0], [2.0, -1.0]]`、`alpha = 2.0` 时，结果为 `[[5.0, 8.0], [7.0, 2.0]]`。

### `gather_elements`

设输入张量 `x` 和索引张量 `index` 维度数相同，且对所有 `j ≠ d` 满足 `index.shape[j] <= x.shape[j]`。输出张量 `y` 和 `index` 形状相同：

$$
y[i_0, \dots, i_d, \dots, i_{r-1}] = x[i_0, \dots, \text{index}[i_0, \dots, i_d, \dots, i_{r-1}], \dots, i_{r-1}]
$$

例子：`x = [[1, 2, 3], [4, 5, 6]]`、`dim = 1`、`index = [[2, 0], [1, 1]]` 时，输出为 `[[3, 1], [5, 5]]`。

### `scatter` / `scatter_inplace`

设 `self_tensor`、`index` 和 `src` 维度数相同，对所有 `j ≠ d` 满足 `index.shape[j] <= self_tensor.shape[j]`，对所有维度 `j` 满足 `index.shape[j] <= src.shape[j]`。算子把 `src` 里对应位置的元素写入目标张量：

$$
y[i_0, \dots, \text{index}[i_0, \dots, i_d, \dots, i_{r-1}], \dots, i_{r-1}] = \text{src}[i_0, \dots, i_d, \dots, i_{r-1}]
$$

如果多个位置写到同一个目标元素，最终结果会是这些候选源元素里的某一个，写入顺序不固定；没被索引指到的元素保持原值。

例子：`self_tensor = [[0, 0, 0]]`、`dim = 1`、`index = [[2, 0]]`、`src = [[5, 9]]` 时，结果为 `[[9, 0, 5]]`。

### `scatter_add` / `scatter_add_inplace`

形状要求和 `scatter` 一样。对目标张量里的每个位置，算子把所有映射到这个位置的 `src` 元素累加到原值上：

$$
y[i_0, \dots, p, \dots, i_{r-1}] = \text{self}[i_0, \dots, p, \dots, i_{r-1}] + \sum_{\text{index}[i_0, \dots, k, \dots, i_{r-1}] = p} \text{src}[i_0, \dots, k, \dots, i_{r-1}]
$$

例子：`self_tensor = [[1.0, 2.0, 3.0]]`、`dim = 1`、`index = [[0, 0, 2]]`、`src = [[0.5, 1.5, 2.0]]` 时，结果为 `[[3.0, 2.0, 5.0]]`。

## 接口与约束

```python
index_select(x, dim, index) -> torch.Tensor

index_add(self_tensor, dim, index, source, alpha=1.0, deterministic=False) -> torch.Tensor
index_add_inplace(self_tensor, dim, index, source, alpha=1.0, deterministic=False) -> None

gather_elements(x, dim, index) -> torch.Tensor

scatter(self_tensor, dim, index, src) -> torch.Tensor
scatter_inplace(self_tensor, dim, index, src) -> None

scatter_add(self_tensor, dim, index, src, deterministic=False) -> torch.Tensor
scatter_add_inplace(self_tensor, dim, index, src, deterministic=False) -> None
```

| 算子 | 支持的数据类型 | 索引类型 | 维度与布局要求 |
|---|---|---|---|
| `index_select` | `bfloat16`、`float32`、`float16`、`int32`、`int64`、`int16`、`int8`、`uint8`、`bool`、`float8_e4m3fn`、`float8_e5m2` | `int32`、`int64`（0D/1D） | `x` 支持 0D～8D，`x` 和 `index` 都要求是内存连续的常规张量（`strided`） |
| `index_add` / `index_add_inplace` | `float32`、`bfloat16`、`float16`、`int32`、`int64` | `int32`、`int64`（0D/1D） | `self_tensor` 和 `source` 除第 `dim` 维外形状和数据类型都相同（0D～8D），`self_tensor`、`source`、`index` 都要求内存连续（`strided`） |
| `gather_elements` | `bfloat16`、`float32`、`float16`、`float64`、`int32`、`int64`、`int16`、`int8`、`uint8`、`bool`、`float8_e4m3fn`、`float8_e5m2` | `int32`、`int64`（和 `x` 维度数相同） | 支持 0D～8D，允许 `index` 非 `dim` 维度小于等于 `x`，支持非连续 `strided` 视图（如切片、转置） |
| `scatter` / `scatter_inplace` | 同 `gather_elements`（12 种类型） | `int32`、`int64`（和 `self_tensor` 维度数相同） | 支持 0D～8D，允许 `index` 非 `dim` 维度小于等于 `self_tensor`、各维度小于等于 `src`，支持非连续 `strided` 视图 |
| `scatter_add` / `scatter_add_inplace` | `float32`、`bfloat16`、`float16`、`int32`、`int64` | `int32`、`int64`（和 `self_tensor` 维度数相同） | 支持 0D～8D，允许 `index` 非 `dim` 维度小于等于 `self_tensor`、各维度小于等于 `src`，支持非连续 `strided` 视图 |

通用约束：

- **设备与维度**：所有输入张量必须在同一张 Ascend NPU 上，且底层使用与逻辑维序一致的常规线性物理格式（如 `ND`、`NCHW`、`NCDHW`）；不接受 `FRACTAL_NZ` 等 NPU 私有分形格式及 `NHWC` 等轴重排物理格式（传入时会直接报 `ValueError`，需先用 `torch_npu.npu_format_cast(tensor, 2)` 转为 `ND`）。`dim` 是整数维度编号，支持负数（0D 输入只允许传 `0` 或 `-1`）。
- **原地修改与内存重叠**：3 个原地版本（`index_add_inplace`、`scatter_inplace`、`scatter_add_inplace`）直接改写 `self_tensor` 并返回 `None`。为了避免边读边写互相踩坏数据，`self_tensor` 自身不能有内部内存重叠（例如 `expand` 产生的零步长视图或 `unfold` 滑窗视图），占用的物理字节区间也不能和 `index`、`source` / `src` 重叠。如果它们只是共享同一块底层显存、实际访问的字节区间互不重叠（比如按行切分、按列块切分，或按固定步长隔着取元素），可以正常传入。
- **原始比特位拷贝**：`index_select`、`gather_elements`、`scatter` 只做数据搬运，不做数值转换，会按比特位原样拷贝，保留 `-0.0`、次正规数、`±Inf` 以及 NaN 的负载位。
- **`index_add` 的 `alpha` 规则**：处理整数张量时，`alpha` 必须是目标整数类型范围内能表示的整数（传数值正好是整数的浮点数也可以，比如 `2.0`，但不能传非整数小数或超范围的整数）；处理浮点张量时，`alpha` 按 `float32` 精度传给设备侧 kernel（超出 `float32` 表示范围的有限浮点数会直接报 `ValueError`，显式传入 `±Inf` 或 `NaN` 按 IEEE 754 逐项规则处理）。
- **`float16` 累加边界**：`index_add` 和 `scatter_add` 的 `float16` 路径内部做无溢出定点累加，最后只做一次最近偶数舍入。无论多少个元素写到同一个位置，都能严格卡住 `±65520` 溢出边界——不会因为中间舍入把本来严格小于 `65520` 的真值误算成 `±Inf`，同时也会保留真实溢出和未命中位置的 `-0.0`。其中 `index_add` 对有限输入与有限 `alpha` 会先精确求和再整体乘 `alpha`（不因单步 `float16` 乘法中间溢出产生 `NaN`，例如 `alpha = 65504` 配重复源值 `[2, -2]` 返回 `0.0`）。
- **`bfloat16` / `float32` 累加与确定性**：`bfloat16` 和 `float32` 路径都用标准 `float32` 做累加。在 `deterministic=False` 下，并行分块和原子加不保证加法顺序；如果输入贴近类型上限、且靠正负大数抵消才不溢出，需要保证中间部分和不超界，或者改设 `deterministic=True`。把 `deterministic` 设为 `True` 时，同样输入多次运行的结果逐位一致。
- **索引越界检查**：调用方需要自己保证所有索引值都在 `[0, 目标维长度)` 范围内。如果目标维度长度为 0 且索引非空，接口在参数检查阶段就会直接报越界错，不会启动设备计算；其余合法形状下，接口只检查形状、类型、标量参数和内存重叠，不会把索引拷回主机逐个扫描越界。
- **空张量与异步执行**：遇到空张量时，做完参数检查就会直接返回空结果（原地版本直接返回 `None`），不启动设备计算。所有算子都在当前 NPU 流上异步执行，不会隐式触发设备同步。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import (
    gather_elements,
    index_add_inplace,
    index_select,
    scatter_add_inplace,
    scatter_inplace,
)

x = torch.randn((4096, 4096), device='npu', dtype=torch.bfloat16)
idx_1d = torch.randint(0, 4096, (256,), device='npu', dtype=torch.int32)
picked = index_select(x, 0, idx_1d)

dst = torch.zeros((4096, 4096), device='npu', dtype=torch.float32)
src = torch.randn((256, 4096), device='npu', dtype=torch.float32)
index_add_inplace(dst, 0, idx_1d, src, alpha=1.0, deterministic=False)

table = torch.randn((32, 384), device='npu', dtype=torch.float32)
idx_2d = torch.randint(0, 384, (32, 6), device='npu', dtype=torch.int64)
gathered = gather_elements(table, 1, idx_2d)

out_buf = torch.zeros((32, 384), device='npu', dtype=torch.float32)
scatter_add_inplace(out_buf, 1, idx_2d, gathered)

mask = torch.zeros((64, 1024), device='npu', dtype=torch.bool)
pos = torch.stack([torch.randperm(1024)[:512] for _ in range(64)]).to(device='npu', dtype=torch.int64)
vals = torch.ones((64, 512), device='npu', dtype=torch.bool)
scatter_inplace(mask, 1, pos, vals)
```

配合 `torch.compile` 做固定形状静态图执行：

```python
compiled_select = torch.compile(
    index_select,
    backend='npugraph_ex',
    fullgraph=True,
    dynamic=False,
)
with torch.inference_mode():
    out = compiled_select(x, 0, idx_1d)
```

## 测试

配置好 Ascend 环境并安装本仓库后，运行 5 个算子的精度、边界、确定性、非法输入校验以及图捕获重放测试：

```bash
OPS_TILELANG_TEST_LEVEL=2 pytest \
  tests/tensor/test_index_select.py \
  tests/tensor/test_index_add.py \
  tests/tensor/test_gather_elements.py \
  tests/tensor/test_scatter.py \
  tests/tensor/test_scatter_add.py \
  -m 'not benchmark'
```

运行性能 benchmark 用例：

```bash
pytest \
  tests/tensor/test_index_select.py \
  tests/tensor/test_index_add.py \
  tests/tensor/test_gather_elements.py \
  tests/tensor/test_scatter.py \
  tests/tensor/test_scatter_add.py \
  -m benchmark --run-benchmark
```

## 设备性能对比

测试环境：Ascend 950，CANN `9.3.0~weekly.20261021.01`，PyTorch / `torch_npu` `2.10.0`，TileLang `f2b8866e`。

性能测试的 20 个档位取自 DeepSeek V4 / V4.1 的真实模型形状。每个档位都在同一张卡上用多份独立缓冲区轮换运行（避免数据留在缓存里导致耗时偏低），和 CANN 原生算子同条件对比；各表按数据量从大到小排列。表格里的“冲突倍数”（如 `6×`）表示平均有多少个源元素（或切片）写到同一个目标位置。

### `index_select`（对照 CANN 原生 `torch.index_select`）

| 档位与输入规格 | 相对 CANN 原生加速比 |
|---|---:|
| `x=[4096, 4096]`、`index=[24576]`、`dim=0`（`bfloat16` / `int32`） | 1.29× |
| `x=[16160, 7168]`、`index=[8192]`、`dim=0`（`bfloat16` / `int64`） | 1.11× |
| `x=[32320, 5120]`、`index=[4096]`、`dim=0`（`bfloat16` / `int64`） | 1.20× |
| `x=[262144, 256]`、`index=[24576]`、`dim=0`（`bfloat16` / `int64`） | 1.29× |
| `x=[8192, 512]`、`index=[2048]`、`dim=0`（`bfloat16` / `int32`） | 1.28× |
| `x=[32, 4096]`、`index=[192]`、`dim=0`（`bfloat16` / `int32`） | 1.49× |
| `x=[129280, 6]`、`index=[4096]`、`dim=0`（`int32` / `int64`） | 1.07× |

### `index_add_inplace`（对照 CANN 原生 `Tensor.index_add_`）

| 档位与输入规格 | 相对 CANN 原生加速比 |
|---|---:|
| `self=[4096, 4096]`、`source=[24576, 4096]`、`dim=0`（`float32` / `int32`，6× 均匀冲突） | 1.31× |
| `self=[16160, 7168]`、`source=[8192, 7168]`、`dim=0`（`float32` / `int64`，Zipf 热点冲突） | 1.42× |
| `self=[4096, 5120]`、`source=[24576, 5120]`、`dim=0`（`bfloat16` / `int32`，6× 均匀冲突，内部 FP32 累加） | 1.14× |
| `self=[4096, 4096]`、`source=[2048, 4096]`、`dim=0`（`float32` / `int32`，无冲突唯一索引） | 1.60× |
| `self=[32, 4096]`、`source=[192, 4096]`、`dim=0`（`float32` / `int32`，6× 均匀冲突） | 1.05× |

### `gather_elements`（对照 CANN 原生 `torch.gather`）

| 档位与输入规格 | 相对 CANN 原生加速比 |
|---|---:|
| `x=[16384, 384]`、`index=[16384, 6]`、`dim=1`（`float32` / `int64`） | 1.12× |
| `x=[4, 16384]`、`index=[4, 4096]`、`dim=1`（`int64` / `int64`） | 1.12× |
| `x=[4096, 129280]`、`index=[4096, 1]`、`dim=1`（`bfloat16` / `int64`） | 1.61× |
| `x=[32, 384]`、`index=[32, 6]`、`dim=1`（`float32` / `int64`） | 1.30× |

### `scatter_inplace`（对照 CANN 原生 `Tensor.scatter_`）

| 档位与输入规格 | 相对 CANN 原生加速比 |
|---|---:|
| `self=[4096, 8192]`、`index/src=[4096, 2048]`、`dim=1`（`bool` / `int64`） | 8.58× |
| `self=[4096, 8192]`、`index/src=[4096, 1024]`、`dim=1`（`bfloat16` / `int64`） | 5.66× |

### `scatter_add_inplace`（对照 CANN 原生 `Tensor.scatter_add_`）

| 档位与输入规格 | 相对 CANN 原生加速比 |
|---|---:|
| `self=[16, 1024]`、`index/src=[16, 65536]`、`dim=1`（`float32` / `int32`，64× Zipf 热点冲突） | 61.23× |
| `self=[16384, 384]`、`index/src=[16384, 6]`、`dim=1`（`float32` / `int64`） | 1.08× |
