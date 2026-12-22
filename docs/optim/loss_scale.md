# 动态 AMP 损失缩放

`amp_unscale` 和 `amp_update_scale` 用于混合精度训练。前向先将 loss 乘以 scale 再做反向传播，使小梯度在低精度下更容易表示。优化器更新参数前，用第一个接口恢复梯度并检测 Inf/NaN，再用第二个接口确定下一步的 scale。

## 接口

```python
from cann_ops_tilelang import amp_unscale, amp_update_scale

amp_unscale(grads, found_inf, inv_scale, scale=None, tracker=None)
amp_update_scale(scale, tracker, found_inf, growth_factor, backoff_factor, growth_interval)
```

| 参数 | 要求 |
| --- | --- |
| `grads` | 同一张 Ascend NPU 上的 1–256 个连续张量。组内 dtype 相同，支持 FP16、BF16、FP32。形状可以不同，单个张量支持 0 至 `2**31 - 1` 个元素。 |
| `inv_scale` | 与梯度同设备的单元素 FP32 张量，取本步 scale 的倒数。 |
| `found_inf` | 反缩放使用单元素 FP32 张量。更新 scale 时形状为 `(1,)`，dtype 与 `scale` 相同。 |
| `scale`、`tracker` | 同设备、形状为 `(1,)`。两步组合使用时分别为 FP32、INT32。传给 `amp_unscale` 时必须成对提供，供写入前检查存储重叠。单独调用 `amp_update_scale` 时，scale 也支持 FP16、BF16。 |
| `growth_factor`、`backoff_factor` | 接受 Python 浮点数和 int64 范围内的整数，排除布尔值。与 PyTorch/CANN 的更新接口一致，允许传入 NaN 和正负无穷。乘法按 FP32 计算。增长时若乘积非有限，保留原 scale。回退时直接使用乘积。 |
| `growth_interval` | 1 至 `2**31 - 1` 的 Python 整数，排除布尔值。 |

**设备与存储要求**

调用前请将当前设备绑定到输入所在的 NPU。两个接口均要求所有输入位于同一张卡上，算子内部不切换设备。

调用方须保证两个接口的所有输入张量均采用连续的 ND 存储格式，包括梯度、`found_inf`、`inv_scale`、`scale` 和 `tracker`。接口检查逻辑连续性，不查询或转换 NPU 物理存储格式。`is_contiguous()` 返回 `True` 也不能保证底层为 ND。请勿传入 FRACTAL_NZ 张量或由其派生的视图，否则可能读写错误的数据。

每次调用中，各张量实际占用的字节区间必须互不重叠。同一存储上的不重叠连续切片可以使用。共享存储的命名张量请先调用 `rename(None)`。不支持带惰性取负标记（`is_neg() == True`）的视图。普通张量中的负数不受此限制。

## 输出

- `amp_unscale` 返回 `None`。每个梯度在 FP32 中乘以 `inv_scale` 后按原 dtype 写回。检测到**原始梯度**含 Inf/NaN 时将 `found_inf` 置为 1，否则保留其原值。只有乘法或写回导致的溢出不会置位。
- `amp_update_scale` 返回两个新张量 `(new_scale, new_tracker)`，各自保留对应输入的形状、dtype 和设备。标志非零时，scale 乘以 `backoff_factor`，计数归零。有限步使计数加一，达到 `growth_interval` 时计数归零，并在 FP32 乘积有限时应用 `growth_factor`，否则保留原 scale。训练中将 scale 初始化为正有限的 FP32 数，将 tracker 初始化为 0。若状态使用低精度，有限的 FP32 结果转回时仍可能溢出。

## 调用示例

下面的梯度放大后为 48，反缩放后恢复为 6，与直接对 `w.square().sum()` 求导一致。每个训练步开始时清零一次标志。若有多种梯度 dtype，确保各组梯度的存储区间也互不重叠，按 dtype 分组调用 `amp_unscale`，共用标志和倒数，全部组完成后再更新一次 scale。训练循环根据标志决定是否执行优化器更新。

```python
import torch
import torch_npu
from cann_ops_tilelang import amp_unscale, amp_update_scale

w = torch.tensor([3.0], device='npu', requires_grad=True)
scale = torch.full((1,), 8.0, device='npu', dtype=torch.float32)
tracker = torch.zeros(1, device='npu', dtype=torch.int32)
found_inf = torch.zeros_like(scale)

loss = w.square().sum()
(loss * scale).backward()
grads = [w.grad]
inv_scale = scale.reciprocal()
amp_unscale(grads, found_inf, inv_scale, scale, tracker)
scale, tracker = amp_update_scale(scale, tracker, found_inf, 2.0, 0.5, 2000)
```

## 测试

在仓库根目录运行以下命令。单接口 benchmark 通过 msprof 记录设备耗时。组合 benchmark 先清零溢出标志、刷新倒数，再反缩放并更新状态，用同一批输入交错测普通调用和原生 `NPUGraph.replay()` 到设备同步完成的 E2E。编译、捕获及正确性检查均在计时区间外。

```bash
OPS_TILELANG_TEST_LEVEL=2 TILELANG_DEFAULT_TARGET=auto python -m pytest -q tests/optim/test_loss_scale.py -m 'not benchmark'
OPS_TILELANG_TEST_LEVEL=2 TILELANG_DEFAULT_TARGET=auto python -m pytest -q tests/optim/test_loss_scale.py -k test_list_tail_graph_replay
# 单进程采集设备记录，核对 6 组梯度列表的 Kernel 数量和名称
OPS_TILELANG_TEST_LEVEL=2 TILELANG_DEFAULT_TARGET=auto python -m pytest -q tests/optim/test_loss_scale.py -m benchmark -k test_list_unscale_device_launch_count --run-benchmark
# 18 项单接口设备耗时
TILELANG_DEFAULT_TARGET=auto python -m pytest -q tests/optim/test_loss_scale.py -m benchmark -k 'test_amp_unscale or test_amp_update_scale' --run-benchmark --benchmark-verbose
# 六档组合的普通调用与原生图重放 E2E，均与 CANN 同场对比
TILELANG_DEFAULT_TARGET=auto python -m pytest -q tests/optim/test_loss_scale.py -m benchmark -k amp_graph_replay_benchmark --run-benchmark --benchmark-verbose
```

L0 覆盖三种梯度精度、连续性与存储重叠校验，以及原生 NPUGraph 和 npugraph_ex 的捕获与重放。L1 补充视图精度、标量边界和列表形状组合。L2 进一步覆盖大列表边界。混卡输入检查需要同时开放两张 NPU。

常规测试执行真实的反缩放操作，核对主机下发次数、每批梯度长度、原位更新结果和溢出标志。设备计数测试使用 NPU Profiler 预热一次、采集一次，从 `kernel_details.csv` 核对实际执行的 Kernel。两条长度为 4160 的梯度会分两次下发，依次处理每条梯度的前 4096 个元素和最后 64 个元素。

组合 benchmark 覆盖一个 1048576 元素梯度和 64 个 1024 元素梯度，两种形状各测 FP16、BF16、FP32。输出的 `time_us`、`cann_us` 分别为 TileLang、CANN 的原生图重放 E2E，`eager_us`、`cann_eager_us` 为相应的普通调用 E2E。

当一组普通 Tensor 都非空、共享同一存储、按输入顺序首尾相接，且第一片首地址 32 字节对齐、总元素数不超过 `2**31 - 1` 时，反缩放将整组作为一个连续视图处理，无需拼接或复制梯度。每次调用都会重新检查存储和偏移，并验证整段与状态张量的字节区间互不重叠。

其余情况下，反缩放跳过空梯度。连续且首地址 32 字节对齐的梯度按输入顺序合批，每批最多 64 个。超过 64 个、夹有未对齐输入，或等长长梯度需要将主体与余段拆开时，一次反缩放可启动多个核。更新 scale 单独启动一个核。
