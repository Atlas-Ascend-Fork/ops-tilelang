# Gemma 融合残差加法与 RMSNorm

`gemma_fused_add_rmsnorm` 在 Ascend NPU 上执行 Gemma 风格的融合残差加法与 RMSNorm，**原地**更新 `input_tensor` 和 `residual`，返回 `None`。语义为 Gemma 系列的 RMSNorm（权重按 `1 + w` 缩放）与残差加法的融合实现。

## 数学定义

对每一行 $m$：

$$
x = \text{fp32}(\text{input\_tensor}) + \text{fp32}(\text{residual}), \qquad
\text{residual} \leftarrow \text{cast}_T(x)
$$

$$
\text{rstd} = \frac{1}{\sqrt{\frac{1}{D}\sum_j x_j^2 + \varepsilon}}, \qquad
\text{input\_tensor} \leftarrow \text{cast}_T\bigl(x \cdot \text{rstd} \cdot (1 + \text{fp32}(w))\bigr)
$$

- 与标准 RMSNorm 的两点差异：缩放使用 $1 + w$ 而非 $w$；先在 fp32 中完成乘法，最后整体转换回输入 dtype。
- `residual` 输出等于 $\text{cast}_T(\text{fp32}(\text{input\_tensor}) + \text{fp32}(\text{residual}))$，逐元素确定。

## 接口

```python
gemma_fused_add_rmsnorm(input_tensor, residual, weight, eps=1e-6)  # 返回 None，原地更新 input_tensor 和 residual
```

| 参数 | 要求 |
|---|---|
| `input_tensor`、`residual` | 二维张量 `[M, D]`，形状与 dtype 相同，dtype 为 `float32` / `float16` / `bfloat16`，位于同一 NPU 设备，允许任意 stride |
| `weight` | 一维张量 `[D]`，dtype 与 `input_tensor` 相同，原始权重（不含 +1），允许任意 stride |
| `eps` | 数值稳定项，加在均值之后，默认 `1e-6`；必须为有限正数且转换到 float32 后不低于最小正规数（≈1.175e-38），否则抛 `ValueError` |

- `M >= 0`、`D >= 0`；任一维为 0 的空输入在校验后直接返回 `None`（不启动 kernel）；`D` 不要求是 64 的倍数（末尾不足一个向量长度的部分按尾块掩码处理）。
- 非连续输入会在内部复制为连续张量，计算后写回原张量；传入连续张量时没有额外拷贝。
- 非法输入抛出 `ValueError`。
- 仅用于推理：没有注册 autograd 公式。支持 `torch.compile(..., backend='npugraph_ex', fullgraph=True, dynamic=False)`，形状在编译期特化。

## 已知限制

- 每 AIV 的 UB 预算为 240 KiB（`derive_tiling` 校验），隐藏维会向上取整到 64 的倍数得到 `padded_d`：16 位 dtype 下最大支持 `padded_d = 17536`，`float32` 下最大支持 `padded_d = 10240`，超过时报 UB 预算不足；单行 tile 无法双缓冲的大 `D` 退回单版本缓冲（无流水）。

## 参考

- 语义定义：Gemma 系列模型的 RMSNorm 与残差加法融合定义（权重缩放为 `1 + w`）。
