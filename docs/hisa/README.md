# HISA 稀疏索引

HISA 在 Ascend 950 上为稀疏注意力 prefill 选择候选 token。四个公开算子依次完成 K 的块池化、块打分、窗口掩码和块内 token 打分。单序列和打包多序列均通过每个 query 的可见窗口表示。

## 接口

```python
fp8_block_mean_pooling(k, k_scale, k_block_size)
pool_mqa_fp8(q_fp8, blocked_kv_fp8, blocked_kv_scale, weights_f32, cu_seqlen_blocked_ks, cu_seqlen_blocked_ke)
clean_and_maintain_logits(logits, cu_seqlen_ks, cu_seqlen_ke)
block_sparse_mqa_fp8(q, k, k_scale, topk_block_index, kv_block_size, weights, cu_seqlen_ks, cu_seqlen_ke)
```

所有输入张量须位于同一张 NPU 上，连续且采用 ND 物理格式。内核按行寻址，即使 `FRACTAL_NZ` 张量的 `is_contiguous()` 返回 `True`，真实调用也会在启动内核前拒绝该输入。fake 仅检查元信息，图重放时调用方须保持 ND 格式。

`M` 是 query 数，`N` 是 K 的 token 数，`H` 是索引头数，`D` 是每个头的维度。`H`、`D` 须为正数。

| 参数 | 要求 |
|---|---|
| `q`、`q_fp8` | `[M, H, D]`，`torch.float8_e4m3fn` |
| `k`、`k_scale` | 原始 K 为 `[N, D]`，`torch.float8_e4m3fn`。每个 token 的反量化系数为 `[N]`，FP32 |
| `k_block_size`、`kv_block_size` | 正整数。组合调用时使用相同的块长 `kb`，块数为 `B = ceil(N / kb)` |
| `blocked_kv_fp8`、`blocked_kv_scale` | 池化返回的块向量 `[B, D]` 和每块的反量化系数 `[B]`，分别为 `torch.float8_e4m3fn` 和 FP32 |
| `weights`、`weights_f32` | `[M, H]`，FP32，每个 query 对各头的打分权重 |
| `logits` | `[M, B]`，FP32，待原地更新的块分数。两个窗口张量都须位于写入区域以外，同一存储可以使用互不重叠的切片。图重放可能跳过 Python 校验，替换输入缓冲区时由调用方保证这一区间约束 |
| `cu_seqlen_blocked_ks`、`cu_seqlen_blocked_ke` | 各为 `[M]`，int32，块打分的起止块号 |
| `cu_seqlen_ks`、`cu_seqlen_ke` | 各为 `[M]`，int32。传给 `clean_and_maintain_logits` 时单位为块，传给 `block_sparse_mqa_fp8` 时单位为 token |
| `topk_block_index` | `[M, S]`，int64，每行选出的 `S` 个块号，有效块号在 `[0, B)` 内 |

窗口左闭右开。调用方保证 token 边界满足 `0 <= start <= end <= N`，块边界位于 `[0, B]`。因果窗口的 `end` 为当前 token 在打包 K 中的位置加一。尾块可以不足 `kb`，头维和块长可由算子在内部对齐。精排补齐后的 K 长度和候选槽数须能用有符号 int32 表示，打分分块须能放入片上存储。

对于非空精排输入，K 的物理行宽为 `D_aligned = ((D + 31) // 32) * 32`，展平后的元素数必须满足 `N * D_aligned <= 2**31 - 1`。例如 `D=128` 时，此项限制对应 `N <= 16,777,215`。超过该上限时，eager 调用和构图时的 fake 校验均抛出 `ValueError`。

## 输出

| 算子 | 计算结果 | 输出形状 |
|---|---|---|
| `fp8_block_mean_pooling` | 对反量化后的 K 求块均值，再量化为 FP8，并返回每块的 FP32 系数。尾块按真实 token 数求均值 | `[B, D]` 和 `[B]` |
| `pool_mqa_fp8` | 每个 query 对各个 K 块的加权分数，FP32 | `[M, B]` |
| `clean_and_maintain_logits` | 原地将窗口外块分数设为 `-inf`，将可见首尾块设为 `+inf`。调用后直接读取 `logits` | 返回 `None` |
| `block_sparse_mqa_fp8` | 按传入块号的顺序返回 FP32 token 分数。重复块保留各自的槽位；越界块、窗口外 token 和尾块补齐位置均为 `-inf` | `[M, S * kb]` |

三个返回张量的接口自行分配同设备输出，均无 `out=` 参数。[端到端测试](../../tests/attention/test_hisa.py)中的 `_run_hisa` 组合四个算子，按 BF16 块分数选块，再按 FP32 token 分数选出相对于窗口起点的 int32 索引。正负 NaN 均排在正无穷之前，同分 token 的顺序由后端决定。

组合结果形状为 `[M, min(topk_tokens, S * kb)]`，其中 `S = min(block_topk, B)`。无效位置填 `-1`，空窗口整行填 `-1`。`M = 0` 时结果为零行；`N`、`block_topk` 或 `topk_tokens` 为零时结果为零列。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import (
    block_sparse_mqa_fp8,
    clean_and_maintain_logits,
    fp8_block_mean_pooling,
    pool_mqa_fp8,
)

kb = 128
q = torch.ones(1, 64, 128).to(torch.float8_e4m3fn).npu()
k = torch.ones(1000, 128).to(torch.float8_e4m3fn).npu()
k_scale = torch.ones(1000, device='npu', dtype=torch.float32)
weights = torch.ones(1, 64, device='npu', dtype=torch.float32)
start = torch.tensor([0], device='npu', dtype=torch.int32)
end = torch.tensor([1000], device='npu', dtype=torch.int32)

pooled, scale = fp8_block_mean_pooling(k, k_scale, kb)
block_start, block_end = start // kb, (end - 1) // kb + 1
logits = pool_mqa_fp8(q, pooled, scale, weights, block_start, block_end)
clean_and_maintain_logits(logits, block_start, block_end)
blocks = logits.bfloat16().topk(2, dim=1, sorted=False).indices
scores = block_sparse_mqa_fp8(q, k, k_scale, blocks, kb, weights, start, end)
```

1000 个 token 分成 8 块，最后一块含 104 个真实 token。此例选出窗口首尾两块，`scores` 形状为 `[1, 256]`，尾块的 24 个补齐槽位得分为 `-inf`。

在单流固定形状下，也可以用 `torch.compile` 调用。例如编译块池化时沿用上面的输入。

```python
compiled = torch.compile(fp8_block_mean_pooling, backend='npugraph_ex', fullgraph=True, dynamic=False)
with torch.no_grad():
    pooled, scale = compiled(k, k_scale, kb)
```

## 测试

在配置好 Ascend 环境并安装本仓库后，运行精度和接口测试。

```bash
OPS_TILELANG_TEST_LEVEL=2 pytest tests/attention/test_hisa.py -m 'not benchmark'
```

测试使用独立的 PyTorch 参考实现，覆盖四个算子、尾块、空窗口、越界块号、并列分数，以及原生 NPUGraph 和 `npugraph_ex` 的捕获与重放。

运行完整 HISA 的设备性能测试。

```bash
pytest tests/attention/test_hisa.py -m benchmark --run-benchmark
```

性能用例固定 `H=64`、`D=128`、`kb=128`。总长度 1024、4096、8192 分别选 256、1024、2048 个 token，每档测单序列，并分别测 4、4、8 条等长序列的打包输入，共六组。计时、基线和显存画像的生成方法见[测试说明](../../tests/README.md)。
