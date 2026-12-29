# fused_dit_gate_residual_layernorm_scale_shift_bwd

`fused_dit_gate_residual_layernorm_scale_shift_bwd` 是 DiT AdaLN-Zero 融合前向
`fused_dit_gate_residual_layernorm_scale_shift`（对应 FlashInfer 同名算子）的反向算子，
把门控残差、LayerNorm 与动态 scale/shift 调制分支的梯度计算融合为 AIV TileLang kernel，
用于视频生成模型（WAN 2.2 / FastWAM 类结构）的层归一化训练。

记 `g = gate + gate_bias`、`s = scale + scale_bias`、`sh = shift + shift_bias`（bias 缺省按 0），
前向逐行在 FP32 中计算：

```text
r = fp32(x) * g + fp32(residual)
residual_out = bfloat16(r)
mean = Σr / D,  var = Σ(r − mean)² / D,  rstd = 1 / sqrt(var + eps)
norm_out = bfloat16((r − mean) * rstd * (1 + s) + sh)
```

给定 `grad_norm_out` 与 `grad_residual_out`，反向返回 8 个梯度（前 5 个为 BF16，后 3 个为 FP32）：

```text
grad_input      = bfloat16(dr * g)
grad_residual   = bfloat16(dr)
grad_gate       = bfloat16(dr * fp32(x))
grad_scale      = bfloat16(fp32(grad_norm_out) * xhat)
grad_shift      = bfloat16(fp32(grad_norm_out))          # 与 grad_norm_out 逐位相同
grad_gate_bias  = Σ_rows(dr * fp32(x))                   # 仅 gate_bias 提供时返回
grad_scale_bias = Σ_rows(fp32(grad_norm_out) * xhat)     # 仅 scale_bias 提供时返回
grad_shift_bias = Σ_rows(fp32(grad_norm_out))            # 仅 shift_bias 提供时返回
```

其中 `gh = fp32(grad_norm_out) * (1 + s)`、`xhat = (r − mean) * rstd`、
`dr = fp32(grad_residual_out) + rstd * (gh − mean(gh) − xhat * mean(gh * xhat))`。
`shift` / `shift_bias` 的数值不参与反向公式（仅其存在性决定是否返回对应梯度），但仍按前向契约校验。

## 接口

```python
fused_dit_gate_residual_layernorm_scale_shift_bwd(
    grad_norm_out, grad_residual_out, x, residual, gate, scale, shift,
    *, gate_bias=None, scale_bias=None, shift_bias=None, eps=1e-6,
)
```

| 参数 | 要求 |
|---|---|
| `grad_norm_out`、`grad_residual_out`、`x`、`residual` | `[batch, num_rows, hidden]` 的连续 BF16 NPU 张量，同 shape、同设备 |
| `gate`、`scale`、`shift` | 与 `x` 同 shape、同 dtype、同设备的 NPU 张量；末维步长为 1，行步长 ≥ `hidden`，三者 stride 必须一致（例如 WAN `temb.chunk(6, dim=2)` 视图行步长为 `6 × hidden`）；batch stride 必须等于 `num_rows × 行步长`，可无拷贝展平为 `(rows, hidden)` |
| `gate_bias`、`scale_bias`、`shift_bias` | 各自可选；连续 FP32 NPU 张量，形状为 `[hidden]` 或 `[1, hidden]`，与 `x` 同设备 |
| `eps` | 加在方差上的有限正实数，转 float32 后须不低于最小正规数（≈1.175e-38），默认 `1e-6` |

`hidden` 必须是 64 的正整数倍，且不超过 UB 预算上限 `max_hidden_size(num_biases)`：0/1/2/3 个 bias 时单级流水上限分别为
8768 / 6784 / 5568 / 4672；两级流水（默认优先）在 3 个 bias 时上限 3392，因此生产配置 `hidden = 3072` 使用两级流水。
`batch` / `num_rows` 为运行时动态维度，可为 0；空输入完成校验后返回同形空输出，零偏置梯度由 kernel 写入。

## 输出

返回 8 元组 `(grad_input, grad_residual, grad_gate, grad_scale, grad_shift, grad_gate_bias, grad_scale_bias, grad_shift_bias)`：

- 前 5 个为与 `x` 同 shape 的连续 BF16 张量，由接口新分配，不与输入共享存储；
- 后 3 个为与对应 bias 同 shape 的连续 FP32 张量；未提供该 bias 时返回 `None`；
- `grad_shift` 与 `grad_norm_out` 逐位相同。

算子不注册 autograd、不做梯度累加；重复调用结果确定可复现（偏置梯度按核编号固定顺序归约）。

## 实现与约束

- 纯 Vector（AIV）实现，后端由 `TILELANG_DEFAULT_TARGET` 选择（`pto` 为 PTO 后端，`ascend` 为 AscendC 后端；源码不固定 target），本文性能数据与验证使用 PTO 后端：单 kernel 逐行 4 个 64-lane sweep（门控残差与均值、两遍方差、动态调制分支梯度、输入/门控梯度），通过 `T.Persistent` 分配到 56 个向量核并按 UB 预算自动选择 1/2 级流水；存在 bias 时每核写出 FP32 偏和，经 `ascend_sync_inter_arrive/wait` 跨核同步后在同一个 kernel 内按固定核序累加为最终偏置梯度。
- 方差采用两遍法 `Σ(r − mean)² / D`，比前向单遍 `E[r²] − mean²` 更稳定，与 FP32 autograd golden 对齐。
- 输出 BF16 转换按 IEEE 舍入且不饱和（`sat=False`，溢出得到 ±Inf，与 PyTorch cast 语义一致）。
- 接口校验 real 与 fake 共用；注册为 `torch.library.custom_op` 并提供 metadata-only `register_fake`，支持 `torch.compile(..., backend='npugraph_ex', fullgraph=True, dynamic=False)` 捕获/重放。
- 非连续 `x`/`residual`/`grad_*`、stride 不一致的 `gate`/`scale`/`shift`、非法 dtype/shape/eps/hidden 等直接抛 `TypeError` / `ValueError`，不做静默拷贝或回退；设备一致性由 TileLang 调用时检查。

## 调用示例

```python
import torch
import torch_npu  # noqa: F401

from cann_ops_tilelang import fused_dit_gate_residual_layernorm_scale_shift_bwd

batch, num_rows, hidden = 1, 4096, 3072
x = torch.randn((batch, num_rows, hidden), dtype=torch.bfloat16, device='npu')
residual = torch.randn_like(x)
grad_norm_out = torch.randn_like(x)
grad_residual_out = torch.randn_like(x)
temb = torch.randn((batch, num_rows, 6, hidden), dtype=torch.bfloat16, device='npu')
gate, scale, shift = (chunk.squeeze(2) for chunk in temb.chunk(6, dim=2)[:3])

grads = fused_dit_gate_residual_layernorm_scale_shift_bwd(
    grad_norm_out, grad_residual_out, x, residual, gate, scale, shift
)
grad_input, grad_residual, grad_gate, grad_scale, grad_shift = grads[:5]
```

配合 `torch.compile` 使用时（固定输入形状，在 `torch.inference_mode()` 下执行）：

```python
compiled = torch.compile(
    fused_dit_gate_residual_layernorm_scale_shift_bwd,
    backend='npugraph_ex',
    fullgraph=True,
    dynamic=False,
)
with torch.inference_mode():
    grads = compiled(grad_norm_out, grad_residual_out, x, residual, gate, scale, shift)
```

调用 `set_num_ai_cores()`，或修改环境变量 `OPS_TILELANG_NUM_VECTOR_CORES` 后调用 `clear_runtime_caches()`，已编译的图会重新捕获。

## 性能

Ascend950DT_9574（56 AIV，PTO 后端 `TILELANG_DEFAULT_TARGET=pto`，`hidden=3072`，3 个 bias，WAN strided 视图）下 `do_bench(backend='msprof', warmup=0, rep=30)` 基线：

| shape (batch × num_rows) | 耗时 (µs) | 有效带宽 (GB/s) |
|---|---:|---:|
| 1 × 768 | 18.81 | 2763 |
| 1 × 1920 | 37.72 | 3441 |
| 2 × 768 | 31.47 | 3300 |
| 2 × 1920 | 73.94 | 3511 |
| 4 × 1920 | 160.73 | 3230 |
| GEOMEAN | 48.39 | 3238 |

表中数值与 `tests/normalization/benchmark/test_fused_dit_gate_residual_layernorm_scale_shift_bwd.jsonl` 一致；有效带宽按接口逻辑读写字节 / 设备耗时计算（不计内部 partial 工作区）。小 shape 的部分输出命中 L2，因此有效带宽可高于 HBM 饱和带宽（同卡实测饱和带宽 3337.9–3380.1 GB/s，口径见 [logprob_compute README](../logprob_compute/README.md)）。主 kernel 在 `4 × 1920` 上以 `msprof op --warm-up=10 --launch-count=1 --kernel-name=fused_dit_gate_residual_layernorm_scale_shift_bwd_kernel_kernel` 采集：Task Duration 159.79 µs，GM 读 277852 KB、写 232416 KB，按 GM 读写总量折算约 3.27 TB/s，`mte2_ratio=91.9%`、`vec_ratio=79.7%`，为 MTE2 带宽受限；每行读 6 个 BF16 行、写 5 个 BF16 行，加偏置 partial 约 67.6 KB/行。

## 测试

在配置好 Ascend 环境并安装本仓库后，运行完整精度和接口测试：

```bash
TILELANG_DEFAULT_TARGET=pto OPS_TILELANG_TEST_LEVEL=2 pytest tests/normalization/test_fused_dit_gate_residual_layernorm_scale_shift_bwd.py -m 'not benchmark'
```

测试以独立 PyTorch FP32 autograd 参考 `tests/normalization/fused_dit_gate_residual_layernorm_scale_shift_bwd_ref.py` 为 golden，
BF16 输出按 `atol=4e-3, rtol=1e-2`、FP32 偏置梯度按 `atol=rtol=1e-4` 比较，覆盖生产 shape、奇数行、bias 子集与 `[hidden]`/`[1,hidden]` 形状、
strided/contiguous 调制视图、多 hidden 与单/两级流水分支、常数行与数值压力、空输入、输入不变性、root export、opcheck、
`torch.compile` 图捕获重放与核数配置重捕获、非法输入拒绝及 5 组形状的 benchmark。

运行性能测试：

```bash
TILELANG_DEFAULT_TARGET=pto pytest tests/normalization/test_fused_dit_gate_residual_layernorm_scale_shift_bwd.py -m benchmark --run-benchmark
```

刷新显存画像和性能基线：

```bash
TILELANG_DEFAULT_TARGET=pto pytest tests/normalization/test_fused_dit_gate_residual_layernorm_scale_shift_bwd.py -m 'not benchmark' --refresh-mem
TILELANG_DEFAULT_TARGET=pto pytest tests/normalization/test_fused_dit_gate_residual_layernorm_scale_shift_bwd.py -m benchmark --run-benchmark --refresh-baseline
```

计时方式和基线生成方法见 [测试说明](../../tests/README.md)。
