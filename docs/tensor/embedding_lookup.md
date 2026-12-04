# Embedding lookup（vocab-parallel）

`embedding_lookup` 按 `input_ids` 中每个 id 取 `weight` 的对应行，用于词表并行的 embedding 查表。每个 rank 只持有词表分片 `[vocab_start_index, vocab_end_index)`，区间外的 id 输出整行零；各 TP rank 的输出相加即可还原全表 embedding。

```text
Out[i, :] = weight[ids[i] - vocab_start_index, :]   若 vocab_start_index ≤ ids[i] < vocab_end_index
Out[i, :] = 0                                       否则
```

## 接口

```python
embedding_lookup(input_ids, weight, vocab_start_index=0, vocab_end_index=None)
```

| 参数 | 要求 |
|---|---|
| `input_ids` | 任意 rank 的连续 NPU 张量，dtype 为 int32 或 int64；int64 id 必须能放进 int32，超出范围时设备侧断言报错，不会静默回绕成其他行 |
| `weight` | ND 格式的连续二维 NPU 张量 `[shard_rows, hidden_size]`，支持 FP32、FP16、BF16；FRACTAL_NZ 等非 ND 存储直接抛 `ValueError` |
| `vocab_start_index` | 本 rank 分片起始 id，非负 int32，默认 0 |
| `vocab_end_index` | 本 rank 分片结束 id（开区间），默认 `vocab_start_index + weight.shape[0]`；必须为非负 int32，且 `vocab_end_index - vocab_start_index == weight.shape[0]` |

命中行的结果与 `torch.nn.functional.embedding` 逐位一致；区间外的 id 输出整行 `+0.0`。

接口直接注册为 torch 自定义算子 `cann_ops_tilelang::embedding_lookup`，不注册自动求导。配合兼容的 torch_npu，可用于 `torch.compile(backend='npugraph_ex', fullgraph=True, dynamic=False)` 推理。

约束与已知限制：

- hidden 维不在内部切分：`hidden_size × element_size` 加上 id 缓冲按 32 B 对齐后（含多版本 row 缓冲和尾块缓冲）必须放进 216 KiB 的 UB 计划（248 KiB 物理 − 32 KiB SimtVF 线程上下文），否则抛 `ValueError`；
- 行宽不是 32 B 整数倍时退化为单行 tile 路径，结果仍正确；
- `num_tokens` 参与编译期特化：tile 形状、块存储门限和尾行分配都依赖 token 数，因此按 token 数生成二进制；输出严格为 `input_ids.shape + (hidden_size,)`，不做 pad 或切片，JIT 缓存随 token 数增长；
- int64 输入在 kernel 内以 int32 索引，超出 int32 表示范围的 id 会触发设备侧断言（Ascend C 后端打印断言消息，PTO 后端落为 `pto.trap`、不输出消息）；需要支持更大的 id 时应在调用方先过滤；
- 调用 `set_num_ai_cores()` 会立即失效已编译图；直接修改 `OPS_TILELANG_NUM_VECTOR_CORES` 后需调用 `config.clear_runtime_caches()` 让配置层感知变化（核心数未变时保留编译缓存）；
- `weight` 只接受 ND 存储格式：`is_contiguous()` 只看逻辑 stride，FRACTAL_NZ 权重（逻辑 shape/stride 不变、底层按分块存放）同样返回 True，kernel 会按行主序读到错误数据；接口在进入 kernel 前用 `torch_npu.get_npu_format` 校验，非 ND 直接抛 `ValueError`，调用方需自行转回 ND 再传入；
- 非连续 ids/weight、非法 dtype/device 等直接抛 `TypeError`/`ValueError`，不做静默拷贝或回退；
- 只提供前向，不接受 CPU/CUDA 张量，也不会静默回退。

## 输出

输出为 `(*input_ids.shape, hidden_size)`，dtype 和 device 同 `weight`，由接口分配。空输入直接返回空输出，不启动 kernel。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import embedding_lookup

input_ids = torch.tensor([0, 3, 9], device='npu', dtype=torch.int64)
weight = torch.randn((8, 4096), device='npu', dtype=torch.bfloat16)
out = embedding_lookup(input_ids, weight, vocab_start_index=0, vocab_end_index=8)
```

`id = 9` 落在分片区间 `[0, 8)` 外，对应输出行全为 0。

需要配合 `torch.compile` 使用时（固定输入形状，在 `torch.inference_mode()` 下执行）：

```python
compiled = torch.compile(embedding_lookup, backend='npugraph_ex', fullgraph=True, dynamic=False)
with torch.inference_mode():
    out = compiled(input_ids, weight, vocab_start_index=0, vocab_end_index=8)
```

## 测试

在配置好 Ascend 环境并安装本仓库后，运行完整精度和接口测试：

```bash
OPS_TILELANG_TEST_LEVEL=2 pytest tests/tensor/test_embedding_lookup.py -m 'not benchmark'
```

测试以纯 PyTorch reference `tests/tensor/embedding_lookup_ref.py` 为 oracle，覆盖 bfloat16/float16/float32、int32/int64、TP=2/4/8 分片求和重建、边界/重复/越界 id、尾块、2D/3D/0-D 输入、非连续输入拒绝、注册算子直调与 `opcheck`/compile 重放。

运行性能测试：

```bash
pytest tests/tensor/test_embedding_lookup.py -m benchmark --run-benchmark
```

刷新显存画像和性能基线：

```bash
pytest tests/tensor/test_embedding_lookup.py -m 'not benchmark' --refresh-mem
pytest tests/tensor/test_embedding_lookup.py -m benchmark --run-benchmark --refresh-baseline
```

计时方式和基线生成方法见[测试说明](../../tests/README.md)。
