# DiT 门控残差 LayerNorm（前向与显式反向）

本算子融合门控、残差相加和带固定权重 `gamma`、`beta` 的 LayerNorm，
用于视频生成 DiT 模型。包含 BF16 前向、MXFP8/NVFP4 量化前向和 BF16 显式反向三个接口。
参考 [FlashInfer 实现](https://github.com/flashinfer-ai/flashinfer/blob/f8da1147e7090b0b5afad27f3617c37b5677b786/flashinfer/diffusion_ops/__init__.py)。
反向为本仓自研实现，不包含量化反向，也没有为前向注册自动求导。

## 接口

**支持格式：所有 Tensor 输入仅支持 Ascend ND 物理格式，不支持 FRACTAL_NZ（NZ）；本算子默认不检查物理格式，不做 ND/NZ 转换；设备一致性由 TileLang 框架在内核调用时检查。**

### 前向接口（BF16）

```python
fused_dit_gate_residual_layernorm_gamma_beta(
    input_tensor, residual, gate, gamma, beta,
    gate_bias=None, epsilon=1e-6, input_global_scaling_factor=None,
)
```

| 参数 | 要求 |
|---|---|
| `input_tensor`、`residual` | 同形状 `[B, S, D]`、BF16、连续 ND；`D` 为正的 64 倍数 |
| `gate` | 同形状、BF16、ND；最后一维 stride 为 1，行 stride 为 `D` 或 `6*D`；当 `B>1` 且 `S>0` 时，batch stride 必须等于 `S * 行 stride` |
| `gamma`、`beta` | `[D]`、FP32，stride 为 1；LayerNorm 的缩放权重和偏置 |
| `gate_bias` | 可选 FP32 Tensor，形状 `[D]` 或 `[K,D]`，`K>=1`；只读取展平后的前 `D` 个元素；省略时取 0 |
| `epsilon` | LayerNorm 方差稳定项，默认 `1e-6`；调用方应提供适合归一化的正数 |
| `input_global_scaling_factor` | 可选 `[1]` FP32 Tensor；省略时取 1，只缩放门控输入项，不缩放残差 |

`gate` 的两种行布局分别对应连续张量和 WAN `temb.chunk(6, dim=2)` 视图。
支持 `B=0` 或 `S=0`，返回对应空输出。`B`、`S` 各自不能超过 `2**31-1`，`D=0` 不合法。
前向校验对 `D` 施加上述倍数约束，实际可编译上限还受整行 UB 资源限制，
不能据此推断任意大的 `D` 都已验证；典型生产尺寸为 `D=3072`。

#### 数学定义与输出

每行沿最后一维计算，以下中间量使用 FP32：

```text
g = gate + gate_bias                 # 缺省 gate_bias = 0
r = residual + input_tensor * (g * input_global_scaling_factor)
anchor = max(min(r[..., :64]), min(max(r[..., :64]), 0))
shifted = r - anchor
mean_shifted = sum(shifted) / D
centered = shifted - mean_shifted
var = sum(centered ** 2) / D
y = centered / sqrt(var + epsilon) * gamma + beta
```

返回 `(residual_out, norm_out)`，均为独立分配的连续 `[B,S,D]` BF16 Tensor。
`residual_out = BF16(r)`，`norm_out = BF16(y)`。
**LayerNorm 使用 FP32 的 `r`，不是先读取舍入后的 BF16 `residual_out`。**
统计量将零投影到首个 64 元素块的取值区间，得到移位基准：区间跨零时保留零基准，
同号时取区间内最接近零的值。保留移位坐标计算方差和归一化，避免大常量、低方差行的均值舍入误差被放大。
不修改输入，不支持 `out=` 或原地调用。

### 量化前向

```python
fused_dit_gate_residual_layernorm_gamma_beta_quant(
    input_tensor, residual, gate, gamma, beta,
    gate_bias=None, epsilon=1e-6,
    use_nvfp4=False, use_mxfp8=False,
    global_scaling_factor=None, input_global_scaling_factor=None,
)
```

输入继承 BF16 前向约束，额外要求 `D` 为正的 128 倍数。
`use_nvfp4` 与 `use_mxfp8` 必须且只能有一个为 `True`。
NVFP4 必须提供 `[1]` FP32 的 `global_scaling_factor`；MXFP8 不使用此参数。
量化前先将 LayerNorm 结果舍入为 BF16，再按块计算 scale 和编码。

| 模式 | 量化数据 | 每组元素数 | SF 编码 | `norm_out` |
|---|---|---|---|---|
| MXFP8 | E4M3 | 32 | UE8M0，2 的幂 scale | `[B,S,D//4]`、int32，每个 word 打包 4 个 FP8 字节 |
| NVFP4 | E2M1 | 16 | E4M3，结合全局 scale | `[B,S,D//8]`、int32，每个 word 打包 8 个 FP4 数值 |

返回 `(residual_out, norm_out, sf_out)`：

- `residual_out` 与 BF16 前向一致。
- `norm_out` 是打包字节流，不是普通 int32 数值结果。NVFP4 相邻两个元素分别占一个字节的低、高半字节。
- `sf_out` 为 uint8，形状 `[B, ceil(S/128), ceil((D/group_size)/4), 32, 4, 4]`。
  第 `s` 行、第 `k` 组的 SF 位于 `[b, s//128, k//4, s%32, (s%128)//32, k%4]`。
  只使用有效行、有效分组对应的 SF，不依赖 padding 内容。

MXFP8 以每组绝对值最大值选择覆盖 `amax/448` 的最小 2 的幂 scale，下限为 `2**-127`。
内核先对 `amax/448` 做两倍缩放，再提取指数并处理最小编码，避免在最小 SF 的次正规数边界选错指数。
NVFP4 按 FP32 顺序先计算 `amax * float32(1/6)`，再乘 `global_scale` 并转换为 E4M3，使用解码后的 SF 量化。
此括号顺序与参考源码一致；CUDA 使用近似倒数，跨设备逐 bit 一致性仍需原生 CUDA 对拍确认。
非零 SF 对应的反量化关系为 `value ≈ FP4_value * float(sf) / global_scale`。
调用方应保证全局 scale 为有限正值；此要求不是当前 host 的逐值检查。
这些格式描述的是数据编码和布局，不代表所有其他 NPU 算子都能直接消费该输出。

### BF16 显式反向

```python
fused_dit_gate_residual_layernorm_gamma_beta_bwd(
    grad_residual_out, grad_norm_out,
    input_tensor, residual, gate, gamma, beta,
    gate_bias=None, epsilon=1e-6, input_global_scaling_factor=None,
)
```

前向输入沿用 BF16 接口约束；反向额外要求 `D<=3072`，这是当前整行 UB 实现的范围。
两个上游梯度为连续 ND 格式、BF16、`[B,S,D]`，分别对应前向两个输出。
反向重算 FP32 门控残差、均值和方差，不需要调用方保存统计量。

按顺序返回六项：

| 输出 | shape / dtype / 含义 |
|---|---|
| `grad_input` | `[B,S,D]` BF16，输入梯度 |
| `grad_residual` | `[B,S,D]` BF16，残差梯度 |
| `grad_gate` | `[B,S,D]` BF16，gate 梯度；输出连续，即使原 gate 为跨步视图 |
| `grad_gate_bias` | 未传 gate_bias 时为 `None`；否则与 gate_bias 同形状的 FP32 Tensor，只有前 `D` 个元素参与计算，其余为 0 |
| `grad_gamma` | `[D]` FP32，所有行累加的权重梯度 |
| `grad_beta` | `[D]` FP32，所有行累加的偏置梯度 |

令 `z=centered/sqrt(var+epsilon)`，`h=grad_norm_out*gamma`，则每行：

```text
h_shifted = h - anchor_h  # 与 r 相同的基准选择规则
dr_ln = (h_shifted - mean(h_shifted) - z * mean(h_shifted*z)) / sqrt(var + epsilon)
dr = grad_residual_out + dr_ln
grad_residual = dr
grad_input = dr * (gate + gate_bias) * input_scale
grad_gate = dr * input_tensor * input_scale
```

`grad_gate_bias` 为 `grad_gate` 的 FP32 中间结果跨行归约；
`grad_gamma=sum(grad_norm_out*z)`，`grad_beta=sum(grad_norm_out)`。
反向同时对 `h` 移位归约，利用归一化量的零均值性质消去共同梯度分量；数学上与标准 LayerNorm 梯度等价。
BF16 输出转换按训练中的直通方式求导，梯度中间计算采用 FP32，最终按上表转换。
`input_global_scaling_factor` 作为常量，不返回其梯度。
空输入的逐元素梯度为空，权重、偏置梯度为零。
跨核 FP32 累加顺序可能不同，不承诺梯度逐 bit 一致。

该接口需要调用方显式调用；直接对前向结果执行 `loss.backward()` 不会自动接入此反向。

## 测试

前向按行调度、UB 多版本缓冲与流水搬运；量化路径在内核内完成 scale 编码、打包和 SF 跨步写出。
反向重算统计量，累计 FP32 参数梯度；无输入缩放时通过编译期开关省去对应乘法。
`D=3072` 的反向 UB 布局为 184,416 字节，具体缓冲区及对齐记录见反向内核文件；
修改缓冲区或放宽尺寸前需重新核算和验证。

```bash
# 正确性、契约、fake/schema、捕获/重放及核数变更
OPS_TILELANG_TEST_LEVEL=1 pytest tests/normalization/test_fused_dit_gate_residual_layernorm.py -m 'not benchmark'

# 性能回归：保留已有基线进行比较
pytest tests/normalization/test_fused_dit_gate_residual_layernorm.py -m benchmark --run-benchmark
```

测试规模由 `get_test_level()` 控制，L0 为核心子集，L1/L2 扩展形状。
量化比较包含独立编码参考、有效 SF 和反量化结果检查；BF16 和 FP32 梯度使用各自数值阈值。
性能基线及显存画像通过仓库 pytest 工具生成，刷新方式见
[开发流程](../adding_an_operator.md)，不要手写测量记录。
