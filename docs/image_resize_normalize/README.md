# 图像双线性缩放与归一化

`image_resize_normalize` 将 NCHW 图像缩放到指定尺寸，再按通道减去均值并除以标准差。两步在同一个内核中完成，无须保存整张缩放后的中间图像。

## 接口

```python
image_resize_normalize(x, mean, std, out_h=224, out_w=224, align_corners=False)
```

| 参数 | 类型与形状 | 说明 |
| --- | --- | --- |
| `x` | Tensor，`(B, C, H, W)` | 输入图像，允许空批次，`1 ≤ C ≤ 64`，高和宽均为正整数 |
| `mean` | Tensor，`(C,)` | 每个通道的均值 |
| `std` | Tensor，`(C,)` | 每个通道的标准差，调用方应提供有限且非零的值 |
| `out_h`、`out_w` | int | 输出高度和宽度，均须大于 0 |
| `align_corners` | bool | 是否对齐输入和输出的角点像素中心 |

返回形状为 `(B, C, out_h, out_w)` 的连续 Tensor，数据类型和设备与 `x` 相同。空批次直接返回空张量。

## 计算方式

对每个输出位置，分别按高度和宽度计算源坐标。设单个维度的输入长度为 `n`，输出长度为 `m`，输出下标为 `i`。

- `align_corners=False` 时，源坐标为 `(i + 0.5) * n / m - 0.5`，越界时取边界像素。
- `align_corners=True` 时，源坐标为 `i * (n - 1) / (m - 1)`。当 `m = 1` 时取 0。

按相邻像素的双线性插值结果逐通道归一化。插值和归一化都使用 FP32，最后才转换为输入类型。以下代码表示参考计算过程。

```python
resized = torch.nn.functional.interpolate(
    x.float(), size=(out_h, out_w), mode='bilinear', align_corners=align_corners
)
result = ((resized - mean.float()[None, :, None, None]) / std.float()[None, :, None, None]).to(x.dtype)
```

## 使用限制

- 面向 Ascend 950 推理场景，不提供自动求导。三个输入使用相同的数据类型，支持 FP16、BF16 和 FP32。
- 调用方负责选择当前 NPU，并将三个输入放在该设备上。输入约定为 ND 物理存储格式，NCHW 表示图像的逻辑维度顺序。算子不检查或转换特殊物理格式。非连续的 ND 输入会先转为连续张量。
- FP16 和 BF16 的输入宽度不得超过 65536。输入、输出的元素数均不得超过 `2**31 - 1`。按对齐后的行宽、输出尺寸和通道数估算的共享缓冲区不得超过 128 KiB。
- 算子不在主机侧读取并检查 `std` 的值。零或非有限值可能导致非有限输出。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import image_resize_normalize

device = torch.device('npu', torch.npu.current_device())
x = torch.rand(1, 3, 256, 256, device=device)
mean = torch.tensor([0.485, 0.456, 0.406], device=device)
std = torch.tensor([0.229, 0.224, 0.225], device=device)
y = image_resize_normalize(x, mean, std)
assert y.shape == (1, 3, 224, 224)
```

## 图编译

固定形状推理使用 `npugraph_ex` 后端。接口只通过返回值提供输出，不接收预分配的 `out`。追踪时根据输入元信息推导输出，实际执行时再选择 TileLang 内核。

```python
compiled = torch.compile(image_resize_normalize, backend='npugraph_ex', fullgraph=True, dynamic=False)
with torch.inference_mode():
    y = compiled(x, mean, std)
    torch.testing.assert_close(y, image_resize_normalize(x, mean, std))
```

同一张图可以复用形状、数据类型、步长和设备相同的输入。输出存储可能在下次重放时复用，需要保留上一次结果时请先复制。修改 `OPS_TILELANG_NUM_VECTOR_CORES` 后需在图外调用 `cann_ops_tilelang.config.clear_runtime_caches()`。

## 测试

在配置好 Ascend、PyTorch 和 TileLang 的环境中，从仓库根目录执行以下命令。

```bash
OPS_TILELANG_TEST_LEVEL=2 pytest tests/multimodal/test_image_resize_normalize.py -m 'not benchmark'
pytest tests/multimodal/test_image_resize_normalize.py -m benchmark --run-benchmark
```
