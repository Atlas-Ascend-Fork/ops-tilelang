# Embedding 梯度归约（vocab-parallel 反向）

`embedding_grad_reduce` 把本 rank 收到的 `grad_output` 按 `indices` 累加到词表分片的梯度表上，即 ATen `embedding_dense_backward` 在 vocab-parallel embedding 下的反向核心：重复 id 累加，区间外 id 与 `padding_idx` 在 kernel 内丢弃，未命中行在 kernel 内清零。重复行按下表归约，输出 dtype 与输入一致。仅提供反向归约，不注册自动求导。

## 接口

```python
embedding_grad_reduce(grad_output, indices, num_weights=None, padding_idx=-1, vocab_start_index=0, vocab_end_index=None)
```

对每个 token `j`：

```text
Out[indices[j] - vocab_start_index, :] += grad_output[j, :]   若 vocab_start_index ≤ indices[j] < vocab_end_index 且 indices[j] ≠ padding_idx
```

本 rank 持有词表分片 `[vocab_start_index, vocab_end_index)`，梯度表的行数等于区间长度。与 ATen 的差异：不支持 `scale_grad_by_freq`（它需要每个 id 的全局出现次数，目标训练框架也不传该参数）。

| 参数 | 要求 |
|---|---|
| `grad_output` | Ascend NPU 上的连续 ND 格式浮点张量（FRACTAL_NZ 等非 ND 格式会被拒绝），任意 rank，最后一维为 hidden；行数（元素个数 ÷ hidden）等于 `indices` 的元素个数；支持 `bfloat16`、`float16`、`float32` |
| `indices` | 与 `grad_output` 同设备的连续 NPU 整数张量，任意形状；支持 `int32`、`int64`；可重复、可越界；int64 id 在 kernel 内 cast 为 int32，超出 int32 范围（`[0, 2**31 - 1]`）的取值按越界丢弃，不会回绕命中分片 |
| `num_weights` | 本 rank 持有的分片行数，正整数；为 `None` 时由 `vocab_end_index - vocab_start_index` 推出 |
| `padding_idx` | `-1`（无 padding）或非负 int32；只接受 -1 这一个负值 |
| `vocab_start_index` | 非负 int32，分片起点 |
| `vocab_end_index` | 分片终点（开区间），须大于起点且能放进 int32；为 `None` 时等于 `vocab_start_index + num_weights`；与 `num_weights` 同时给出时两者必须一致 |

调用者需保证：

- hidden 维不在内部切分，一行的多版本缓冲必须放进 UB，过宽的 hidden 在编译前抛 `ValueError`；
- token 数须满足 `0 ≤ indices.numel() ≤ 2**31 - 1`，运行时传入，不参与编译；`num_weights`、hidden、输入与 id 的 dtype 任一变化都会重新编译；
- 非空的 16 位输入会额外分配一块 `(num_weights, hidden)` 的 fp32 工作区，fp32 输入直接复用输出表；
- `grad_output` 必须是 ND 格式：`is_contiguous()` 对 NZ 张量同样返回真，非 ND 输入会在 host 侧被拒绝，请先 `npu_format_cast` 转回 ND。

不支持：非连续或非 ND 格式输入（抛 `ValueError`，不做静默拷贝）、CPU/CUDA 张量、非法 dtype/device（抛 `TypeError` / `ValueError`）、预分配 `out=`、`scale_grad_by_freq`、自动求导。

## 输出

输出为算子独立分配的 `(num_weights, hidden)` 张量，dtype 与 `grad_output` 一致，与输入不共享存储，不含未初始化数据。

| 行的命中次数 | 结果 |
|---|---|
| 0 | 0 |
| 1 | 与 `grad_output` 对应行逐位相同 |
| 2 | 同一批次内的两次命中可直接用 16 位加法，跨批次则通过 fp32 累加 |
| 其他 | fp32 累加后转换一次到输出 dtype |

`indices` 为空时输出全 0。能放进 int32 的 int64 id 与 int32 id 结果一致，超出 int32 的 int64 id 按越界丢弃；落在分片区间外的 id 与 `padding_idx` 对应的行输出 0。重复行的 fp32 加法顺序可能与参考实现不同。数值强烈相消时，误差可能超过输出 dtype 的 1 ULP。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import embedding_grad_reduce

# TP=8 的 rank 0：词表 129280，分片 16160 行
grad_output = torch.randn(32768, 7168, device='npu', dtype=torch.bfloat16)
indices = torch.randint(0, 129280, (32768,), device='npu', dtype=torch.int32)
grad_weight = embedding_grad_reduce(
    grad_output,
    indices,
    num_weights=16160,
    padding_idx=-1,
    vocab_start_index=0,
    vocab_end_index=16160,
)
```

需要配合 `torch.compile` 使用时（固定输入形状，在 `torch.no_grad()` 或 `torch.inference_mode()` 下执行）：

```python
compiled = torch.compile(
    embedding_grad_reduce,
    backend='npugraph_ex',
    fullgraph=True,
    dynamic=False,
)
with torch.inference_mode():
    grad_weight = compiled(grad_output, indices, 16160, -1, 0, 16160)
```

空输入（token 数为 0）在 host 侧直接返回全 0 表，不分配 workspace、不编译/启动 kernel，可正常被 `npugraph_ex` 捕图。`num_weights` 和 `padding_idx` 在 schema 里是 int，经 `torch.ops` 直接调用时 Python bool 会被强转成 0/1 而不会被拒绝，请显式传 int。

## 测试

在配置好 Ascend 环境并安装本仓库后，运行完整精度和接口测试：

```bash
OPS_TILELANG_TEST_LEVEL=2 pytest tests/tensor/test_embedding_grad_reduce.py -m 'not benchmark'
```

测试以 fp32 参考实现为 golden（`embedding_grad_reduce_ref.py`，仅测试使用），覆盖 `bfloat16` / `float16` / `float32`、`int32` / `int64` id、TP=2/4/8 分片求和重建、重复 / 越界 / padding id、空输入、任意 rank 输入、hidden 与 token 数扫描、与 ATen `embedding` 反向的等价，以及 `torch.compile` 图重放。`OPS_TILELANG_TEST_LEVEL` 取 0/1/2 控制参数化规模（见 [tests/README.md](../../tests/README.md)），level-2 全量在单张 950DT 上约 6 小时。

运行性能测试：

```bash
pytest tests/tensor/test_embedding_grad_reduce.py -m benchmark --run-benchmark
```
