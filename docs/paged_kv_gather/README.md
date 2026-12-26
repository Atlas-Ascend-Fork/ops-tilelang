# 分页 KV 缓存收集（`paged_kv_gather`）

`paged_kv_gather` 系列算子运行在单张 Ascend 950 NPU 上。它根据页表（`block_tables`）、各请求序列长度（`seq_lens`）以及可选的 token 级起始偏移（`seq_offsets`），从分页存储的 KV 缓存中按原始字节原样收集出连续排布的 token 序列，适用于 Prefill / Chunked Prefill、滑窗注意力（SWA）以及 K/V 数据类型或形状不同的双缓存池等场景。算子按原始字节逐位搬运，不会改动浮点数的底层比特位（保留 `-0.0`、次正规数、`±Inf` 和各类 `NaN` 的原始位），也不做数值转换；不支持自动求导和反向传播。

本模块支持单缓存池和 K/V 双缓存池两种形态，并分别提供自动分配输出和写入预分配输出两类接口（当输出长度大于实际收集到的 token 范围时，多出来的“未覆盖位置”在这两类接口中的处理方式不同），共 4 个公开入口：

- `paged_kv_gather`：单池收集，自动分配连续输出张量，并由设备侧将未覆盖输出位置清 0；
- `paged_kv_gather_out`：单池收集，写入预先分配好的连续输出张量 `out`，未覆盖位置保留原有内容；
- `paged_kv_gather_kv`：双池同时收集（`key_cache` 与 `value_cache` 共用同一份页表和序列长度，但数据类型和单个 token 的形状可以各自不同），自动分配一对连续输出张量，并由设备侧将未覆盖位置清 0；
- `paged_kv_gather_kv_out`：双池同时收集，写入预先分配好的连续输出张量 `key_out` 和 `value_out`，未覆盖位置保留原有内容。

## 功能与数学定义

设分页缓存 `kv_cache` 形状为 `(num_blocks, block_size, *entry_shape)`，页表 `block_tables` 形状为 `(B, max_blocks)`（其中 `B` 为请求数，`max_blocks` 为单条请求页表最多能记录的逻辑块数）。每个 token 的数据形状为 `entry_shape`，每个物理块包含 `block_size` 个连续 token，块内下标称为槽（`slot`）。设输出张量第 0 维长度为 `T`（自动分配输出接口为 `total_tokens`，预分配输出接口为 `out.shape[0]`）。

对第 `b` 个请求（`0 ≤ b < B`），输出起始位置 `out_base[b]` 与请求收集长度 `req_len[b]` 由 `is_seq_lens_cumsum` 决定：

- 当 `is_seq_lens_cumsum = False`（默认）时，`seq_lens` 形状为 `(B,)`，表示每条请求各自的收集长度：`req_len[b] = seq_lens[b]`，`out_base[b]` 等于前面所有请求长度的累加和（按 `max(0, seq_lens[i])` 累加，超过输出长度 `T` 时截断在 `T`；正常调用应保证 `seq_lens` 非负）。
- 当 `is_seq_lens_cumsum = True` 时，`seq_lens` 形状为 `(B + 1,)`，表示累积输出偏移：`out_base[b] = seq_lens[b]`，`req_len[b] = seq_lens[b + 1] - seq_lens[b]`。

当 `seq_offsets` 未传入时，每条请求默认从逻辑 token `0` 开始读取（`off[b] = 0`）；传入形状为 `(B,)` 的 `seq_offsets` 时，读取起始位置精确到单个 token（`off[b] = seq_offsets[b]`，不需要是 `block_size` 的整数倍）。

对第 `b` 个请求，只要 `0 ≤ out_base[b] < T` 且 `req_len[b] > 0`，它会写入的 token 下标范围是 `t ∈ [0, min(req_len[b], T - out_base[b]))`。对其中每个 `t`，算子按下面公式算出源逻辑位置和物理块号：

```text
src_pos   = off[b] + t
logic_blk = src_pos // block_size
slot      = src_pos % block_size
phys_blk  = block_tables[b, logic_blk]    （仅当 off[b] >= 0 且 0 <= logic_blk < max_blocks）
```

若 `off[b] ≥ 0`、`0 ≤ logic_blk < max_blocks` 且 `0 ≤ phys_blk < num_blocks`，算子会把 `kv_cache[phys_blk, slot]` 的全部原始字节原样复制到 `out[out_base[b] + t]`；否则按 `oob_mode` 处理：

- `oob_mode = 'zero'`（默认）：在设备侧将对应输出位置 `out[out_base[b] + t]` 写为全 `0x00` 字节，全程不触发主机与设备同步，可直接配合 `torch.compile` 静态图捕获使用。该模式假定调用方传入合法的 `seq_lens`（非负；当 `is_seq_lens_cumsum=True` 时非负且非递减，各请求输出区间互不重叠）。
- `oob_mode = 'strict'`：在主机侧检查长度、偏移等索引信息是否合法，并检查所有有效访问的页表索引是否越界。遇到非法长度或偏移（如负长度、非单调累积长度、负偏移）抛出 `ValueError`，遇到逻辑块下标越界或物理块号非法抛出 `IndexError`。因为该模式需要把设备上的索引值读回主机，所以仅用于调试排错，不能用于静态图捕获和 `FakeTensor` 符号推导。

双池接口（`paged_kv_gather_kv` / `paged_kv_gather_kv_out`）对 `key_cache` 与 `value_cache` 使用相同的 `block_size`、`block_tables`、`seq_lens` 和 `seq_offsets`，各自独立判断物理块号是否在对应缓存块数范围内（`0 ≤ phys_blk < num_blocks_k` 与 `0 ≤ phys_blk < num_blocks_v`，两者分别为 `key_cache` 和 `value_cache` 的第 0 维长度），再分别写入 `key_out` 与 `value_out`。

以 `num_blocks ≥ 4`、`block_size = 4`、`B = 2`、`block_tables = [[3, 1], [2, -1]]`、`seq_lens = [5, 3]`、`seq_offsets = [2, 0]`、`total_tokens = 10`、`oob_mode = 'zero'` 为例：

- 请求 0 从 `off[0] = 2` 起收集 5 个 token，写到输出下标 `0..4`：`src_pos = 2, 3` 落在逻辑块 `0`（物理块 `3` 的槽 `2, 3`），`src_pos = 4, 5, 6` 落在逻辑块 `1`（物理块 `1` 的槽 `0, 1, 2`）。
- 请求 1 从 `off[1] = 0` 起收集 3 个 token，写到输出下标 `5..7`：`src_pos = 0, 1, 2` 落在逻辑块 `0`（物理块 `2` 的槽 `0, 1, 2`）。若请求 1 长度改为 `5`，第 5 个 token 落在逻辑块 `1` 且 `block_tables[1, 1] = -1`，对应输出位置写为全 `0x00` 字节。
- 输出末尾下标 `8, 9` 未被任何请求覆盖：调用 `paged_kv_gather` 时由设备侧清为全 `0x00` 字节；调用 `paged_kv_gather_out` 时保持预分配 `out[8:10]` 的原有内容不变。

## 接口

```python
paged_kv_gather(
    kv_cache,
    block_tables,
    seq_lens,
    total_tokens,
    seq_offsets=None,
    is_seq_lens_cumsum=False,
    oob_mode='zero',
) -> Tensor

paged_kv_gather_out(
    kv_cache,
    block_tables,
    seq_lens,
    out,
    seq_offsets=None,
    is_seq_lens_cumsum=False,
    oob_mode='zero',
) -> None

paged_kv_gather_kv(
    key_cache,
    value_cache,
    block_tables,
    seq_lens,
    total_tokens,
    seq_offsets=None,
    is_seq_lens_cumsum=False,
    oob_mode='zero',
) -> tuple[Tensor, Tensor]

paged_kv_gather_kv_out(
    key_cache,
    value_cache,
    block_tables,
    seq_lens,
    key_out,
    value_out,
    seq_offsets=None,
    is_seq_lens_cumsum=False,
    oob_mode='zero',
) -> None
```

各参数要求如下：

| 参数 | 要求 |
|---|---|
| `kv_cache` / `key_cache` / `value_cache` | 维度 ≥ 3 的常规（`strided`）张量，形状 `(num_blocks, block_size, *entry_shape)`，`block_size > 0`。第 1 维到最后一维必须内存连续，第 0 维允许相邻物理块之间留有对齐空隙（即 `stride(0) ≥ block_size × prod(entry_shape)`）。支持 `bfloat16`、`float16`、`float32`、`uint8`、`int8`、`int16`、`int32`、`float8_e4m3fn`、`float8_e5m2`（以及当前 PyTorch 支持时的 `uint16`、`uint32`）。双池接口要求两个缓存池的 `block_size` 相同，其余维度、块数与数据类型可以不同。默认要求输入为标准 `ND` 格式（PyTorch 常规连续排布，非昇腾私有格式；运行期不做格式检查） |
| `block_tables` | 二维连续整型张量，形状 `(B, max_blocks)`，数据类型为 `int32` 或 `int64` |
| `seq_lens` | 一维连续整型张量，数据类型必须与 `block_tables` 一致；`is_seq_lens_cumsum=False` 时长度为 `B`，`True` 时长度为 `B + 1` |
| `total_tokens` | 非负整数（支持静态图符号整数 `SymInt`），指定自动分配输出接口（`paged_kv_gather` / `paged_kv_gather_kv`）输出张量的第 0 维长度 |
| `out` / `key_out` / `value_out` | 连续输出张量，形状 `(T, *entry_shape)`，数据类型与对应缓存一致，双池接口要求 `key_out.shape[0] == value_out.shape[0]`。传入的输出张量不能与任一输入张量（含缓存、页表、序列长度与偏移）或另一输出张量发生底层内存重叠；如果缓存第 0 维相邻物理块之间留有对齐空隙，输出张量只落在空隙内、没有碰到缓存有效字节的视图允许传入 |
| `seq_offsets` | 可选一维连续整型张量，形状 `(B,)`，数据类型与 `block_tables` 一致，表示各请求精确到单个 token 的起始读取偏移 |
| `is_seq_lens_cumsum` | 布尔值，默认 `False`。为 `True` 时按累积偏移解释 `seq_lens` |
| `oob_mode` | 字符串，默认 `'zero'`；支持 `'zero'`（设备侧越界补 0、不触发主机同步）与 `'strict'`（主机侧检查越界并报错） |

边界与限制说明：

- **默认输入格式与设备约定**：所有输入和输出张量默认要求为标准 `ND` 格式，算子在运行期不做 `get_npu_format` 格式检查；如果上游产生了 `FRACTAL_NZ` 等私有格式张量，调用前需要由调用方先通过 `torch_npu.npu_format_cast(x, 2)`（其中 `2` 代表 `ND` 格式）转为 `ND`。算子内部也不做 `set_device` 或设备切换，也不检查张量是否在同一张 NPU 上，调用前需要由外层代码绑定好当前 NPU 设备，多张量设备一致性由 TileLang 框架统一检查。
- **逐位保真与超过 `2 GiB` 的大缓存支持**：所有路径按原始字节流搬运，保留 `-0.0`、次正规数、`±Inf` 以及各类 `NaN` 的原始比特位不变；缓存与输出字节偏移全程使用 64 位整数计算，支持超过 `2 GiB` 的大 KV 池与输出缓冲。
- **空张量与未覆盖位置**：当 `total_tokens == 0` 或 `entry_shape` 中含长度为 `0` 的维度（单个 token 字节数为 `0`）时，直接返回正确形状和类型的输出，不启动设备侧 kernel；自动分配输出接口在 `B == 0` 或 `total_tokens` 大于实际写入范围时，在设备侧 kernel 内将未覆盖位置清 0，不在主机侧做张量初始化或清 0。
- **暂不支持**：`FRACTAL_NZ` 等非 `ND` 私有物理格式、第 1 维及之后不连续的缓存视图、预分配输出与输入存在底层内存重叠的调用、在 `FakeTensor` 或静态图捕获中使用 `oob_mode='strict'`，以及自动求导与反向传播。

## 调用示例

单池自动分配输出与双池写入预分配输出：

```python
import torch
import torch_npu

from cann_ops_tilelang import paged_kv_gather, paged_kv_gather_kv_out

# 单池收集（例如多头潜在注意力 MLA 的打包缓存，配合 token 级起始偏移）
kv_cache = torch.empty((128, 64, 1, 584), dtype=torch.uint8, device='npu')
block_tables = torch.randint(0, 128, (4, 16), dtype=torch.int32, device='npu')
seq_lens = torch.tensor([0, 128, 256, 384, 512], dtype=torch.int32, device='npu')
seq_offsets = torch.tensor([19, 37, 0, 61], dtype=torch.int32, device='npu')

gathered = paged_kv_gather(
    kv_cache,
    block_tables,
    seq_lens,
    total_tokens=512,
    seq_offsets=seq_offsets,
    is_seq_lens_cumsum=True,
)

# 双池写入预分配输出（例如分组查询注意力 GQA，或 K/V 数据类型与形状不同的双缓存池）
key_cache = torch.empty((128, 128, 2, 128), dtype=torch.bfloat16, device='npu')
value_cache = torch.empty((128, 128, 2, 128), dtype=torch.bfloat16, device='npu')
key_out = torch.empty((512, 2, 128), dtype=torch.bfloat16, device='npu')
value_out = torch.empty((512, 2, 128), dtype=torch.bfloat16, device='npu')

paged_kv_gather_kv_out(
    key_cache,
    value_cache,
    block_tables,
    seq_lens,
    key_out,
    value_out,
    is_seq_lens_cumsum=True,
)
```

配合 `torch.compile` 与昇腾图模式后端 `npugraph_ex` 做图捕获和重放：

```python
def gather_step(cache, tables, lens):
    return paged_kv_gather(cache, tables, lens, total_tokens=512, is_seq_lens_cumsum=True)

compiled = torch.compile(gather_step, backend='npugraph_ex', fullgraph=True, dynamic=False)
with torch.no_grad():
    out = compiled(kv_cache, block_tables, seq_lens)
```

## 测试

配置好 Ascend 950 环境并安装本仓库后，可按需运行以下测试（`OPS_TILELANG_TEST_LEVEL` 支持 `0` 核心 / `1` 默认 / `2` 全量）：

```bash
# 纯 CPU 参考校验、参数校验、内存重叠检查与 FakeTensor 符号推导测试
pytest tests/attention/test_paged_kv_gather.py -m 'not npu and not benchmark'

# 全量（Level 2）精度、大于 2 GiB 64 位寻址与图捕获重放测试
OPS_TILELANG_TEST_LEVEL=2 pytest tests/attention/test_paged_kv_gather.py -m 'not benchmark'

# 仓库标准测试脚本（Level 0）
OPS_TILELANG_TEST_LEVEL=0 ./scripts/run_test.sh tests/attention/test_paged_kv_gather.py

# 性能基准测试
pytest tests/attention/test_paged_kv_gather.py -m benchmark --run-benchmark
```

数值测试以独立 CPU 参考实现 `tests/attention/paged_kv_gather_ref.py` 为对照，要求所有数据类型逐位完全一致（0 比特误差），主要覆盖：

- **全路径与数据类型**：小规模单核路径、小 `block_size` 片上聚合搬运路径和大块多核并行路径（单池与双池共 5 条设备侧 kernel 路径），覆盖全部支持的数据类型、`int32`/`int64` 索引、非 2 次幂块长（如 `17`、`129`）、第 0 维带对齐空隙的非连续步长，以及不按块对齐的 `seq_offsets`；
- **逐位保真与极端边界**：`-0.0`、次正规数、`±Inf` 与不同 `NaN` 原始比特位的逐位保留，`oob_mode='zero'` / `'strict'`，空 batch、0 列页表、长度为 1 但步长不为 1 的张量视图，以及超过 `2 GiB` 的 64 位输出寻址；
- **接口、检查与图模式**：`torch.library.opcheck`、`FakeTensorMode` 符号推导与 `SymInt`、精确的底层内存重叠检查（输出只落在第 0 维对齐空隙内时放行，真正碰到有效数据时拦截报错）、`npugraph_ex` 静态图捕获重放及多算子组合子图、运行时修改可用 AIV 核数后自动重捕获，以及与 CANN 原生 `torch_npu.npu_gather_pa_kv_cache` 的逐位一致性对比。

## 设备性能

以下数据均在单张 Ascend 950（CANN `9.3.0~weekly.20261021.01`、PyTorch / `torch_npu` `2.10.0`、TileLang `0.1.15+cpu.gitf2b8866e`）上测得：测试时准备多套独立的输入输出缓冲轮流执行（避免数据留在 L2 缓存里导致测得结果偏高），并用 `torch_npu.profiler` 同批采集，反映纯设备侧 kernel 的执行表现。

### 双池收集（`paged_kv_gather_kv_out`）对比 CANN 原生算子

双池接口与 CANN 原生算子 `torch_npu.npu_gather_pa_kv_cache` 功能直接对应（输出逐位一致）。下表列出 8 组典型业务档位及相对 CANN 原生算子的设备侧加速比（大于 `1.00×` 表示本算子更快），按单次读写数据量从大到小排列：

| 场景说明 | 缓存形状（K / V） | 数据类型（K / V） | `block_size` | 批大小与序列长度 | 索引与选项 | 相对 CANN 原生设备加速比 |
|---|---|---|---:|---|---|---:|
| GQA 大数据量 | `2048×128×8×128`（双池相同） | `float16` / `float16` | 128 | `16 × 8,192` | `int32` | **1.28×** |
| GQA 中批量长上下文 | `2048×128×4×128`（双池相同） | `bfloat16` / `bfloat16` | 128 | `4 × 32,768` | `int32`、`cumsum` | **4.15×** |
| GQA 高并发均匀批次 | `3072×128×2×128`（双池相同） | `bfloat16` / `bfloat16` | 128 | `64 × 3,072` | `int32`、`cumsum` | **1.04×** |
| MLA 混合类型双池 | `8192×64×1×448` / `8192×64×1×64` | `float8_e4m3fn` / `bfloat16` | 64 | `32 × 8,192` | `int32`、`cumsum`、块对齐 `seq_offsets` | **1.38×** |
| GQA 极端长短不均批次 | `2048×64×4×128`（双池相同） | `bfloat16` / `bfloat16` | 64 | `1 × 65,536 + 31 × 128` | `int32` | **13.71×** |
| GQA `int64` 非连续步长 | `4096×64×2×128`（第 0 维步长 +64 B） | `bfloat16` / `bfloat16` | 64 | `8 × 16,384` | `int64`、`cumsum` | **1.06×** |
| GQA 单请求超长序列 | `2048×128×2×128`（双池相同） | `bfloat16` / `bfloat16` | 128 | `1 × 131,072` | `int32` | **14.42×** |
| GQA 小块短上下文 | `1024×16×2×128`（双池相同） | `bfloat16` / `bfloat16` | 16 | `32 × 128` | `int32` | **1.60×** |

在单请求超长序列（`1 × 131,072`）、中批量长上下文（`4 × 32,768`）和极端长短不均批次（`1 × 65,536 + 31 × 128`）上，本算子会把所有请求的物理块统一打散，分配给全部 AIV 计算核并行处理，避免了按请求分配时的单核拖尾，设备侧加速比达到 `4.15×～14.42×`；在小块短上下文（`block_size=16`）上，先在片上 UB 聚齐一批数据再通过双缓冲写回，相对 CANN 原生算子达到 `1.60×`。

### 单池收集（`paged_kv_gather_out`）设备性能

当前 CANN 原生 `npu_gather_pa_kv_cache` 仅支持双池，没有对应的单池原生算子（也不支持不按块对齐的 token 级 `seq_offsets`）。下面给出 8 组单池典型业务档位的实测设备性能（MLA、FP4 索引等打包缓存通常以 `uint8` 按原始字节搬运），按逻辑读写总量从大到小排列：

- 有效带宽按“逻辑读取字节 + 逻辑写入字节”除以设备耗时计算（`1 MiB = 1,048,576 字节`，`1 GB = 10⁹ 字节`）。当多条请求共享同一段前缀 KV 时，逻辑读取字节只统计去重后的唯一物理 token（如下表中 `1:4` 读写比，表示 1 份唯一读取对应 4 份输出写入）。
- 带宽利用率的分母取自同一张 Ascend 950 上按对应逻辑读写比实测的饱和参考带宽：`1:1` 读写比为 `1521.63 GB/s`，`1:4` 共享前缀复用读写比为 `1546.39 GB/s`。

| 场景说明 | 缓存形状与类型 | `block_size` | 批大小与序列长度 | 读写比 | 逻辑读写总量 (MiB) | 设备耗时 (µs) | 有效带宽 (GB/s) | 带宽利用率 |
|---|---|---:|---|---|---:|---:|---:|---:|
| MLA 打包缓存（第 0 维步长 +64 B） | `8192×64×1×584` (`uint8`) | 64 | `16 × 16,384` (`cumsum`) | `1:1` | 292.00 | 204.24 | 1499.14 | 98.52% |
| MLA 全 FP8 打包缓存 | `4096×128×1×528` (`uint8`) | 128 | `8 × 32,768` (`cumsum`) | `1:1` | 264.00 | 183.31 | 1510.17 | 99.25% |
| MLA BF16 单请求超长序列 | `4096×64×1×512` (`bfloat16`) | 64 | `1 × 131,072` | `1:1` | 256.00 | 177.97 | 1508.28 | 99.12% |
| 共享前缀 1:4 复用 | `4096×64×1×512` (`bfloat16`) | 64 | `32 × 4,096`（去重后 32,768 个唯一 token） | `1:4` | 160.00 | 112.71 | 1488.50 | 96.26% |
| SWA 不按块对齐 `seq_offsets` | `4096×64×1×544` (`uint8`) | 64 | `64 × 2,048`（偏移 `19..61`） | `1:1` | 136.00 | 96.77 | 1473.62 | 96.85% |
| 非 2 次幂块长与不规则尾块 | `1024×129×1×584` (`uint8`) | 129 | `37` 条不规则序列（总 `64,750`） | `1:1` | 72.12 | 51.66 | 1464.04 | 96.22% |
| FP4 索引窄行缓存（每 token 68 B） | `4096×64×1×68` (`uint8`) | 64 | `32 × 4,096` | `1:1` | 17.00 | 13.24 | 1346.05 | 88.46% |
| 单请求单个物理块的延迟测试 | `64×64×1×512` (`bfloat16`) | 64 | `1 × 64` | `1:1` | 0.125 | 1.54 | 85.11 | 5.59% |

注：最后一行只有单个物理块（读写共 `0.125 MiB`，即 `128 KiB`），总搬运量很小，设备耗时主要由单次 kernel 的固定启动开销决定，因此带宽利用率偏低。
