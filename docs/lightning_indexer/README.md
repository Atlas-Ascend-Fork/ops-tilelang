# Lightning indexer（FP8 稀疏注意力打分）

`lightning_indexer` 计算 DeepSeek-V3.2 稀疏注意力的打分阶段：对每个 query 行与全部 KV 位置计算 FP8 点积，经 ReLU 和逐 head 加权求和后乘以每个 KV token 的反量化 scale。

```text
logits[q, n] = k_scale[n] * Σ_h max(dot(q[q, h, :], k[n, :]), 0) * weights[q, h]
logits[q, n] = -inf    若 n ∉ [cu_seqlen_ks[q], cu_seqlen_ke[q])
```

## 接口

```python
lightning_indexer(q, k, k_scale, weights, cu_seqlen_ks=None, cu_seqlen_ke=None)
```

| 参数 | 要求 |
|---|---|
| `q` | `[S, H, D]` FP8 E4M3 连续 NPU 张量 |
| `k` | `[SKV, D]` FP8 E4M3 连续 NPU 张量 |
| `k_scale` | `[SKV]` float32，每个 KV token 一个反量化 scale |
| `weights` | `[S, H]` float32 逐 (query, head) 权重，调用方需事先把 query 反量化 scale、`softmax_scale` 和 `n_heads**-0.5` 折入该张量 |
| `cu_seqlen_ks` | 可选 `[S]` int32，可见窗口闭区间下界，默认 0；越界值在 kernel 内 clamp 到 `[0, SKV]` |
| `cu_seqlen_ke` | 可选 `[S]` int32，可见窗口开区间上界，默认 `SKV`；越界值在 kernel 内 clamp 到 `[0, SKV]` |

所有输入张量（包括可选的窗口边界）必须采用 **ND 物理格式**，不支持 FRACTAL_NZ。调用方负责保证输入格式，算子不检查或转换物理格式。仅满足 `is_contiguous()` 不能保证张量采用 ND 格式。

省略任一窗口边界时，内核直接使用该边界的默认值。省略两个窗口参数时，不编译也不执行 mask kernel。KV tile 能均分给各个 split 时，主核使用静态流水。

## 输出

输出为 `[S, SKV]` float32 logits，窗口外严格为 `-inf`。`S` 或 `SKV` 为 0 时直接返回空输出，不启动 kernel。

算子仅分配输出张量。`SKV` 非 128 对齐时，主核只读取尾块有效的 K 和 scale，按真实 `SKV` 写回有效列。其他调度参数和窗口模式相同时，KV 分块数相同的输入复用同一组 TileLang 内核。例如，`SKV=129` 到 `256` 共享同一个编译配置。

## 调用示例

```python
import torch
import torch_npu

import cann_ops_tilelang

q = torch.randn(64, 64, 128).to(torch.float8_e4m3fn).npu()
k = torch.randn(16384, 128).to(torch.float8_e4m3fn).npu()
k_scale = torch.rand(16384, dtype=torch.float32).npu()
weights = torch.randn(64, 64, dtype=torch.float32).npu()

logits = cann_ops_tilelang.lightning_indexer(q, k, k_scale, weights)
```

## 约束与已知限制

- 仅支持 FP8 E4M3 的 `q`/`k`，`k_scale`/`weights` 必须为 float32。
- 调用前请选择输入所在的 NPU，所有输入应位于同一设备。算子不切换设备，设备一致性由 TileLang 框架检查。
- `D` 必须是 32 的整数倍（GM→L1 nd2nz 拷贝要求）；`block_Q × H` 必须是 16 的整数倍（Cube GEMM 的 M 对齐要求，`block_Q` 由 S/H 自动选择）；实际可支持的 head 数还受 score tile UB 预算约束（`block_Q/2 × H × block_N × 4 × 2 ≤ 208 KiB`，常规 `H ≤ 128`）；
- Q 和 K 的 FP8 数据块至少需要 `(block_Q × H + 128) × D` 字节 L1。超过 512 KiB 时，实际执行和 FakeTensor 校验都会在编译前抛出 `ValueError`；
- `manual_l0` 调度要求 `4 × H × D ≤ 64 KiB`（两份 L0A q tile）且 `block_N × D ≤ 64 KiB`（L0B k tile），超限时自动回退普通调度；
- 所有输入必须连续，接口不做隐式 `.contiguous()`；非连续输入直接抛 `ValueError`；
- 当 `S` 不是 `block_Q` 的整数倍时，尾块只统计和写回有效行。窗口裁剪后若起点不小于终点，该行不参与扫描范围计算。整个 query tile 的窗口均为空时跳过 KV 循环。
- `cu_seqlen_ks`/`cu_seqlen_ke` 仅接受 int32；窗口内数值无特殊约束，窗口外由独立 clean kernel 精确写 `-inf`；
- 只提供前向，不参与自动求导。

## torch.compile 接入

公共接口注册为 `cann_ops_tilelang::lightning_indexer` 单个自定义算子，fake 实现只校验元信息并推导 `[S, SKV]` float32 输出，不触发 JIT 或 kernel。兼容 `torch.compile(..., backend='npugraph_ex', fullgraph=True, dynamic=False)` 的固定形状推理；形状变化会重新编译，且未注册 autograd 公式。

## Kernel 结构

- `lightning_indexer_main`：Cube/Vector MixedKernel。Q tile 按 `[block_Q × H, D]`、K tile 按 `[block_N, D]` 做 FP8 GEMM（`transpose_B=True`），L0C→UB fixpipe 使用 dual-copy M-split 模式，让每个 AIV 只接收自己负责的 query 的 `[H, block_N]` score tile；随后在 Vector 侧用 `vld2 DINTLV_B32` 做 128 列粒度的 ReLU + 逐 head 加权归约，并用 `vintlv` + `vsts` 写回。四个 round-robin 累加链隐藏乘法累加延迟。
- `lightning_indexer_clean`：独立 vector-only kernel，只访问窗口外的前缀/后缀整块与两个边界块，避免在主循环内引入条件分支。
- 调度：`T.Persistent` 在 AI core 间分配 query tile；decode 等低并行场景自动把 KV 扫描切成 `kv_split` 份以填满空闲 cube core。`block_Q` 由 S/H 自动选择：`H ≤ 32 且 S ≥ 512` 用 8，`H ≤ 64 且 S ≥ 128` 用 4，否则用 2；`split_vf`、`manual_l0` 等调度开关保留为 kernel generator 内部参数，不暴露在公开接口。
- 全窗口且 KV tile 可均分时，主核在编译期确定循环次数。

## 精度

PyTorch reference 在 float32 下按数学定义直接求值（`tests/attention/lightning_indexer_ref.py`），评测时逐元素检查 `-inf` mask 完全一致，有限值按 `atol=rtol=5e-3` 比较。FP8 GEMM 与 reference 的差异仅来自累加顺序。

## 测试

运行正确性测试：

```bash
OPS_TILELANG_TEST_LEVEL=0 pytest tests/attention/test_lightning_indexer.py -m 'not benchmark'
OPS_TILELANG_TEST_LEVEL=2 pytest tests/attention/test_lightning_indexer.py -m 'not benchmark'
```

性能测试与基线刷新：

性能测试中的 `tflops` 按实际调度的 GEMM tile 数计算，包含对齐补齐的计算量。因果窗口按每个 query tile 的最大可见前缀向上取整到 128 列。

```bash
pytest tests/attention/test_lightning_indexer.py -m benchmark --run-benchmark
pytest tests/attention/test_lightning_indexer.py -m benchmark --run-benchmark --refresh-baseline
```
