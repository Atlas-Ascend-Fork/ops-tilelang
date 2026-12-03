# AdamW 参数更新

`adamw_update` 在 Ascend NPU 上执行单张量 FP32 AdamW 原地参数更新，直接修改 `var`、`m` 和 `v`，返回 `None`。不修改 `grad` 和 `step`，不包含 AMSGrad、maximize 或自动求导。

## 数学定义

记旧参数为 $p$，旧一阶矩、二阶矩为 $m$、$v$，梯度为 $g$。`step` 表示本次更新前已完成的步数（首次更新传 `0`），算子按 $t = \text{step} + 1$ 计算偏置校正，逐元素计算：

$$
m' = \beta_1 m + (1 - \beta_1) g, \qquad v' = \beta_2 v + (1 - \beta_2) g^2
$$

$$
p' = (1 - \text{lr} \cdot \text{weight\_decay}) p - \text{lr} \cdot \frac{m' / (1 - \beta_1^t)}{\sqrt{v' / (1 - \beta_2^t)} + \text{eps}}
$$

- 权重衰减直接作用于旧参数 $p$，不加进梯度 $g$。
- `lr = 0` 时，`var` 保持原值，`m` 和 `v` 仍按公式更新。
- `grad = 0` 且 `m` 非零时，`var` 仍会按历史动量和衰减项更新。
- 以单元素输入 `var = [1.0]`、`m = [0.0]`、`v = [0.0]`、`grad = [0.5]`、`step = [0]`（即 $t = 1$）、`lr = 0.1`、`beta1 = 0.9`、`beta2 = 0.95`、`weight_decay = 0.1`、`eps = 1e-8` 为例：更新后 $m' = 0.05$，$v' = 0.0125$，$p' \approx 1.0 \times 0.99 - 0.1 \times 0.5 / (0.5 + 10^{-8}) = 0.89$。

## 接口

```python
adamw_update(
    var,
    m,
    v,
    grad,
    step,
    *,
    lr=2.7e-4,
    beta1=0.9,
    beta2=0.95,
    weight_decay=0.1,
    eps=1e-20,
)
```

| 参数 | 要求 |
|---|---|
| `var`、`m`、`v` | 同一 Ascend NPU 上形状相同的连续 `float32` 张量，维度为 1～8，原地更新；支持空张量和非零 `storage_offset` 的连续切片 |
| `grad` | 与 `var` 同设备、同形状的连续 `float32` 张量，只读不修改 |
| `step` | 同一 NPU 上的单元素连续 `int64` 或 `float32` 张量，表示更新前已完成的步数（首次更新传 `0`，算子按 `step + 1` 做偏置校正），只读不修改，更新后由调用方自行加 1 |
| `lr` | 非负实数标量，默认 `2.7e-4` |
| `beta1`、`beta2` | 区间 `[0, 1)` 内的实数标量，默认 `0.9`、`0.95` |
| `weight_decay` | 非负实数标量，默认 `0.1` |
| `eps` | 正实数标量，默认 `1e-20` |

五个超参数均按 FP32 舍入后检查范围；舍入后溢出或下溢导致范围不合法时抛 `ValueError`（例如 `beta1 = 1 - 2**-30` 舍入为 `1.0`、`eps = 1e-50` 舍入为 `0.0`）。

`var`、`m`、`v`、`grad` 和 `step` 的实际字节区间不得重叠；同一底层存储中的不重叠切片允许使用。

调用方保证 `var`、`m`、`v`、`grad` 均为有限值，旧 `v` 非负，`step` 为 `[0, 2**31 - 2]` 内的精确整数（`float32` 时须能精确表示该整数），数学结果处于 FP32 有限范围内，且参数衰减项 `|(1 - lr * weight_decay) * var|` 与更新项 `|lr * m_hat / (sqrt(v_hat) + eps)|` 均不超过 `2**28 * FLT_MAX`（约 `9.13e46`）。常规超参走 FP32 快速路径，极端超参走 58 位整数软浮点高精度路径；在 `m'` 或衰减项与更新项之间出现超过当前路径有效尾数可分辨范围的强相消输入下，结果在约束范围内保持有限，但相对误差会按对应尾数精度放大（高精度路径支持至约 `2**28` 倍相消）。接口只检查元信息、超参数和存储重叠，不逐元素扫描设备数据，也不将 `step` 拷回主机。

空张量完成校验后直接返回 `None`，不启动设备计算。使用当前 NPU 流，不调用设备同步；跨流读写依赖由调用方通过流或事件管理。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import adamw_update

var = torch.randn((16160, 7168), device='npu', dtype=torch.float32)
m = torch.zeros_like(var)
v = torch.zeros_like(var)
grad = torch.randn_like(var)
step = torch.zeros((1,), device='npu', dtype=torch.int64)

adamw_update(var, m, v, grad, step, lr=2.7e-4, beta1=0.9, beta2=0.95, weight_decay=0.1, eps=1e-20)
step.add_(1)
```

配合 `torch.compile` 固定形状执行：

```python
compiled = torch.compile(
    adamw_update,
    backend='npugraph_ex',
    fullgraph=True,
    dynamic=False,
)
with torch.inference_mode():
    compiled(var, m, v, grad, step)
```

## 测试

配置好 Ascend 环境并安装本仓库后，运行精度、边界、连续轨迹和图捕获重放测试：

```bash
OPS_TILELANG_TEST_LEVEL=2 pytest tests/optim/test_adamw_update.py -m 'not benchmark'
```

测试以 CPU FP64 公式为参考，逐元素校验 `var`、`m`、`v` 全部有限且误差满足 `|actual - expected| <= 1e-7 + 1e-5 * |expected|`、更新后 `v >= 0`、`grad` 与 `step` 只读不变，并覆盖空张量、1～8 维、非零 `storage_offset`、共享存储保护区、极小梯度连续轨迹、极小二阶矩与中间溢出边界、超 `FLT_MAX` 衰减项强相消边界、非法输入校验以及 `npugraph_ex` 捕获重放。

运行性能测试：

```bash
pytest tests/optim/test_adamw_update.py -m benchmark --run-benchmark
```

## 设备性能

测试环境：Ascend 950，CANN `9.3.0~weekly.20261021.01`，PyTorch / `torch_npu` `2.10.0`，TileLang `f2b8866e`。

测量口径：单卡固定 FP32 单张量共同路径（`lr = 2.7e-4`、`beta1 = 0.9`、`beta2 = 0.95`、`weight_decay = 0.1`、`eps = 1e-20`，`int64` `step = 38`）。轮换独立 NPU GM 缓冲区并同批交错执行，通过设备侧性能采集统计中位任务耗时，计算相对 CANN 原生 `torch._fused_adamw_` 主设备任务 `aclnnApplyAdamWV2` 的加速比。

实测设备加速比（全部 14 档，按输入规模从大到小排列）：

| 输入形状（FP32） | 相对 CANN `ApplyAdamWV2` 加速比 |
|---|---:|
| `32320×7168` | 3.35× |
| `32320×4096` | 3.35× |
| `16160×7168` | 3.35× |
| `16160×4096` | 3.28× |
| `7168` | 1.60× |
| `5120` | 1.68× |
| `4096` | 1.68× |
| `1536` | 1.62× |
| `1280` | 1.60× |
| `1024` | 1.62× |
| `512` | 1.34× |
| `128` | 1.38× |
| `24` | 1.50× |
| `3` | 1.43× |
