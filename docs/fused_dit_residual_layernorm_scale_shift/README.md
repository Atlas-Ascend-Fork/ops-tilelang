# Fused DiT 残差加法 + LayerNorm + adaLN scale/shift

`fused_dit_residual_layernorm_scale_shift` 在 Ascend NPU 上执行 DiT self-attention 的融合残差加法、LayerNorm 与 adaLN scale/shift，返回新的输出张量；`fused_dit_residual_layernorm_scale_shift_quant` 额外支持 NVFP4 / MXFP8 量化输出。语义对标 DiT self-attention 的融合残差 LayerNorm + adaLN scale/shift 参考实现。

## 数学定义

对每一行 $r$（hidden dim $D = 3072$）：

$$
\text{residual\_out} = \text{cast}_{bf16}\bigl(\text{fp32}(\text{residual}) + \text{fp32}(\text{input\_tensor}) \cdot s_{in}\bigr)
$$

$$
\text{norm\_out} = \text{cast}_{bf16}\Bigl(\text{LayerNorm}_{fp32}(\text{residual} + \text{input\_tensor} \cdot s_{in})\cdot (1 + \text{scale} + \text{scale\_bias}) + (\text{shift} + \text{shift\_bias})\Bigr)
$$

- LayerNorm 的均值/方差与 adaLN 乘加在 fp32 中完成，`residual_out` 为 fp32 和的 bf16 舍入。
- 无 `residual` 时不做残差加法；`input_global_scaling_factor` 默认 1.0。
- 量化模式（`use_nvfp4` / `use_mxfp8`）对 `norm` 结果按 bf16 舍入后的数值量化后写入 `norm_out`（int32 packed），`residual_out` 仍为 bf16。

## 接口

```python
fused_dit_residual_layernorm_scale_shift(
    input_tensor, scale, shift, residual=None, scale_bias=None, shift_bias=None,
    epsilon=1e-6, input_global_scaling_factor=None,
) -> (residual_out, norm_out)

fused_dit_residual_layernorm_scale_shift_quant(
    input_tensor, scale, shift, residual=None, scale_bias=None, shift_bias=None,
    epsilon=1e-6, use_nvfp4=False, use_mxfp8=False, global_scaling_factor=None,
    input_global_scaling_factor=None,
) -> (residual_out, norm_out, sf_out)
```

| 参数 | 要求 |
|---|---|
| `input_tensor` | 三维 `[batch, seqlen, 3072]`，bfloat16，contiguous，位于 NPU |
| `residual` | 可选，与 `input_tensor` 同 shape/dtype/device，contiguous |
| `scale`、`shift` | bfloat16，末维 3072；`[batch, seqlen, 3072]` 视图且行 stride 为 `3072`（contiguous）或 `6 * 3072`（WAN `temb.chunk(6, dim=2)`），或 2D `[seqlen, 3072]`（要求 `batch == 1`）；末维 stride 必须为 1 |
| `scale_bias`、`shift_bias` | 可选，float32，`[3072]` 或 `[1, 3072]` |
| `epsilon` | 有限正数，默认 `1e-6`；转换到 float32 后须不低于最小正规数（≈1.175e-38） |
| `use_nvfp4`、`use_mxfp8` | 互斥；NVFP4 必须提供 `global_scaling_factor` |
| `global_scaling_factor`、`input_global_scaling_factor` | 可选，float32，shape `(1,)`，与输入同设备 |

- 返回值为新分配张量；不支持预分配的 `residual_out` / `norm_out` / `sf_out` 参数（本仓库仅保留返回值路径）。
- 空输入（任一维为 0）在校验后直接返回空输出，不启动 kernel。
- 非法输入抛出 `ValueError` / `TypeError`（dtype、shape、stride、互斥参数、缺失缩放因子等）。
- 支持 `torch.compile(..., backend='npugraph_ex', fullgraph=True, dynamic=False)`，图捕获/重放结果与 eager 一致。

### 量化输出布局

| 模式 | `norm_out` | `sf_out` |
|---|---|---|
| BF16（默认） | bf16 `[batch, seqlen, 3072]` | 不返回（空 uint8 占位） |
| NVFP4 | int32 `[batch, seqlen, 384]`（每 16 元素一组：E2M1 + E4M3 block scale） | uint8 `[batch, ceil(seqlen/128), 48, 32, 4, 4]`（128×4 swizzle） |
| MXFP8 | int32 `[batch, seqlen, 768]`（每 32 元素一组：E4M3 + E8M0 block scale） | uint8 `[batch, ceil(seqlen/128), 24, 32, 4, 4]`（128×4 swizzle） |

## 已知限制

- `hidden_dim` 仅支持 `3072`（WAN 2.2 5B 目标），`input_tensor` 仅支持 bfloat16 contiguous。
- `scale`/`shift` 行 stride 仅支持 `3072` 或 `6 * 3072`，不支持任意 stride。
- 未注册 autograd 公式，仅用于推理。

## 参考

- 语义定义：DiT self-attention 的融合残差 LayerNorm 与 adaLN scale/shift 定义。
