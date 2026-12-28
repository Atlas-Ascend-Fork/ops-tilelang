# FP4 打包

`quant_fp4_pack` 将相邻的两个 FP4 编码合并为一个字节。调用者需先完成数值量化和编码，每个字节存放一个编码。返回值不参与自动求导。

## 接口

```python
quant_fp4_pack(x)
```

| 参数 | 要求 |
|---|---|
| `x` | 连续的 `torch.uint8` 张量 `[..., K]`，`K` 为非负偶数 |

调用者需预先选定当前 Ascend NPU，并保证 `x` 位于该设备上且采用 `ND` 物理存储格式。算子内部不切换设备，也不检查或转换物理存储格式。

`x` 至少为一维，采用 `torch.strided` 布局，允许非零存储偏移。即使某个前导维度为零，最后一维仍须为偶数。

不支持带惰性取负标记的视图。调用者需保证 `x.is_neg()` 为 `False`。PyTorch 可能在调用算子前处理该标记，因此不能依赖算子检测这类输入。

## 输出

返回与 `x` 位于同一设备上的连续 `torch.uint8` 张量，形状为 `[..., K // 2]`。输出独立分配，输入保持不变。

沿最后一维，取每个输入字节的低四位。下标 `2i` 的编码写入第 `i` 个输出字节的低四位，下标 `2i + 1` 的编码写入高四位。全部 16 种四位编码均可保留，包括 E2M1 的正零和负零。

对形状合法的空输入，返回相应形状的空张量，不启动设备内核。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import quant_fp4_pack

x = torch.tensor([0x11, 0x02, 0x0A, 0x0F], dtype=torch.uint8, device='npu')
packed = quant_fp4_pack(x)
```

`0x11` 只保留低四位 `0x1`，与相邻的 `0x02` 合并为 `0x21`，因此 `packed` 为 `[0x21, 0xFA]`。

固定形状推理时，可以使用 `torch.compile`。

```python
compiled = torch.compile(quant_fp4_pack, backend='npugraph_ex', fullgraph=True, dynamic=False)
with torch.inference_mode():
    packed = compiled(x)
```

重放时可更新输入内容，需保持形状、数据类型、设备、步长、存储偏移和推理模式一致，并继续使用 `ND` 格式。

如需调整核数，请在编译调用之外修改配置。修改环境变量 `OPS_TILELANG_NUM_VECTOR_CORES` 后，调用 `cann_ops_tilelang.config.clear_runtime_caches()` 刷新配置。

## 测试

在配置好 Ascend 环境并安装本仓库后，运行精度和接口测试。

```bash
OPS_TILELANG_TEST_LEVEL=2 pytest tests/quant/test_quant_fp4_pack.py -m 'not benchmark'
TILELANG_DEFAULT_TARGET=pto OPS_TILELANG_TEST_LEVEL=2 pytest tests/quant/test_quant_fp4_pack.py -m 'not benchmark'
```

测试使用独立的 CPU 位运算结果逐字节比对，遍历全部 65,536 种输入字节对，覆盖空输入、非法输入、非零存储偏移、分块边界以及 `torch.compile` 捕获与重放。

运行性能测试。

```bash
pytest tests/quant/test_quant_fp4_pack.py -m benchmark --run-benchmark
```
