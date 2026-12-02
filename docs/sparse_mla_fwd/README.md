# 稀疏 MLA 前向（DeepSeek v3.2 DSA）

`sparse_mla_fwd` 实现 DeepSeek v3.2 DSA 稀疏 MLA 前向：按 `indices` 选出的 topk 行 KV 做因果稀疏注意力。仅提供前向，不参与自动求导。

```text
S   = Q[:, :576] @ gather(KV, Indices)^T     # 按 indices 选出的 topk 行 KV，因果掩码
P   = online_softmax(S * sm_scale)           # 自然 exp，不含 log2(e) 因子
O   = P @ gather(KV, Indices)[:, :512]
Lse = m + ln(l)                             # log 域 softmax 统计
```

接口注册为 `cann_ops_tilelang` 命名空间下唯一的对外 `torch.library.custom_op`（参照 `engram_fused_weight` 机制，注册名与公开函数名一致）。计算粒度为 (batch, query 位置, kv group, head block)。重复调用结果逐位一致（确定性），输入张量永不被修改。

## 接口

```python
sparse_mla_fwd(q, kv, indices, sm_scale=None)
```

| 参数 | 要求 |
|---|---|
| `q` | Ascend NPU 上的连续 bf16 张量 `[batch, seq_len, heads, 576]` |
| `kv` | 与 `q` 同设备的连续 bf16 张量 `[batch, seq_len_kv, kv_group, 576]` |
| `indices` | 与 `q` 同设备的连续 int32 张量 `[batch, seq_len, kv_group, topk]`，`topk` 必须是 64 的整数倍 |
| `sm_scale` | 注意力缩放系数，默认 `576 ** -0.5` |

`indices` 槽位先 clamp 到 `[0, seq_len_kv)` 保证访存安全，掩码同时检查上下界：仅满足 `0 <= idx <= min(query 位置, seq_len_kv - 1)` 的槽位参与 softmax（因果上界与 KV 值域上界取小、下界拒负值）。越上界 padding（含 `seq_len_kv` 填充）与负值填充槽位的概率下溢为精确 0，不会把 clamp 读出的行拉进 softmax。允许重复索引，每个槽位独立计一次贡献。

## 输出

输出为 `(out, lse)` 二元组，与输入在同一设备上。

| 输出 | 形状 | dtype | 说明 |
|---|---|---|---|
| `out` | `[batch, seq_len, heads, 512]` | bf16 | 注意力输出，连续 |
| `lse` | `[batch, seq_len, heads]` | float32 | log 域 softmax 统计，自然对数域 |

`out`/`lse` 由算子内部分配并全新返回，永不与输入重叠（torch 限制单个 custom_op 不能同时把可选 `out` 声明为 mutation 又作为返回值，因此不提供 `out=` 预分配入口）。batch 或 seq_len 为 0 时直接返回空输出、不启动 kernel；此时 `seq_len_kv` 允许为 0 或为任意正值。非空 query 时 `seq_len_kv` 必须为正。

在线 softmax 的运行最大值以 IEEE `-inf` 初始化、掩码 lane 沉 `-inf` 后按 select 置精确 0：任何有限合法分数（含极端大负值，如常数 q=-256/kv=256 行缩放后约 -1.57e6）都不会被截断。整行全掩码时输出 NaN、`lse=-inf`，与 PyTorch reference 一致。

## 约束与已知限制

- `heads` 必须被 `kv_group` 整除，且 `head_kv = heads // kv_group` ≤ 64 时必须是 16/32/64 之一，> 64 时必须是 64 的整数倍：CUDA 参考实现的 H-padding 路径依赖 GPU L2 容忍越界访存，NPU DMA 无此容忍，刻意不移植；
- 仅支持 AscendC 后端：PTO 后端在构建时即被拒绝（其 L0C→UB MTE lowering 要求 `n_size <= ceil(M/16)*16`，本算子的 [heads_per_block, 64/128] 读出 tile 不满足），设置 `TILELANG_DEFAULT_TARGET=ascend` 或保持未设；
- 头维固定 576（= 512 d_nope + 64 d_rope，decoupled RoPE 尾段）与输出 512，不做通用 head_dim；`num_stages` 默认 1（2/3 正确但实测无收益，小突发 gather 占主导）；
- `batch/seq_len/seq_len_kv/heads/topk/kv_group/sm_scale` 参与编译期特化，不同组合生成不同二进制，JIT 缓存随 shape 组合增长；
- persistent 核网格 `num_blocks` 在进入 TileLang JIT 前解析（`derive_num_blocks`：默认取 Cube 核心数，`pick_num_blocks` 封顶为 `num_tiles // 2`——每核恰一个 tile 会触发 auto-schedule 缺陷损坏 PV 输出，Lse 不受影响），并以显式实参进入 JIT 缓存键：`set_num_ai_cores` 变更核数后再次调用会编译/命中不同的内核，不会复用旧核；
- 非连续输入、非法 dtype/device 等直接抛 `TypeError`/`ValueError`，不做静默拷贝或回退；非 Tensor 输入由 custom_op schema 绑定直接拒绝；
- 只提供前向，不参与自动求导；不接受 CPU/CUDA 张量，也不会静默回退；
- 支持固定 shape 的 `torch.compile(..., backend='npugraph_ex', fullgraph=True, dynamic=False)` 推理：`@sparse_mla_fwd.register_fake` 仅做元数据校验与输出分配，不编译/启动 TileLang kernel；`sm_scale=None` 在实现内解析为 `576 ** -0.5`（schema 中为 `float?` 默认参数）。

## 调用示例

```python
import torch
import torch_npu

from cann_ops_tilelang import sparse_mla_fwd

q = torch.randn((1, 128, 16, 576), device='npu', dtype=torch.bfloat16)
kv = torch.randn((1, 256, 1, 576), device='npu', dtype=torch.bfloat16)
indices = torch.randint(0, 128, (1, 128, 1, 64), device='npu', dtype=torch.int32)
out, lse = sparse_mla_fwd(q, kv, indices)
```

`indices` 中的槽位须满足上表的有效性契约；越界填充（如 `seq_len_kv`）与负值填充会被掩码剔除，可安全用于 padding 尾部。

需要配合 `torch.compile` 使用时（固定输入形状）：

```python
compiled = torch.compile(sparse_mla_fwd, backend='npugraph_ex', fullgraph=True, dynamic=False)
out, lse = compiled(q, kv, indices)
```

## 测试

在配置好 Ascend 环境并安装本仓库后，运行完整精度和接口测试：

```bash
OPS_TILELANG_TEST_LEVEL=0 pytest tests/attention/test_sparse_mla_fwd.py -m 'not benchmark'
OPS_TILELANG_TEST_LEVEL=2 pytest tests/attention/test_sparse_mla_fwd.py -m 'not benchmark'
```

测试以 PyTorch reference 为基准（scatter 语义 oracle + 重复索引 per-slot oracle），输出相对误差 < 1e-2（以 reference 最大绝对值为分母）、`lse` 容差 `5e-2 * (1 + |ref|)` 且 `-inf` 位置与 reference 逐位一致；覆盖 hkv=4 分组、重复索引、确定性、空 batch 与 `seq_len=0` 空输入、全掩码行契约（输出 NaN、`lse=-inf`，实机验证 fast-math 下 `vln(0)+(-inf)` 与 `vdiv(0,0)` 行为）、`input_scale=8.0` 大动态范围、自定义 `sm_scale`、越界/负值 padding 掩码回归（63 个有效零索引 + 1 个 padding，输出应为 0）、`num_blocks` 缓存键回归（`set_num_ai_cores(1)` 后内核网格随核数重建）、非法输入拒绝、`torch.compile` 主路径/空 batch/opcheck/组合图与 ACL Graph 捕获重放取证。分级参数集（`OPS_TILELANG_TEST_LEVEL=0/1/2`）覆盖最小/典型/边界 shape 与 topk 64–256。

运行性能测试、显存画像与基线刷新：

```bash
pytest tests/attention/test_sparse_mla_fwd.py -m benchmark --run-benchmark
pytest tests/attention/test_sparse_mla_fwd.py -m 'not benchmark' --refresh-mem
pytest tests/attention/test_sparse_mla_fwd.py -m benchmark --run-benchmark --refresh-baseline
```

性能指标（Ascend950DT_9574，CANN 9.3.0，msprof 后端 warmup=0 rep=30，cluster a5）：shape `b=1,s=128,skv=256,h=16,hkv=1,topk=64` 121.2 us / 39.6 GB/s；`b=1,s=64,skv=128,h=64,hkv=1,topk=64` 98.2 us / 92.6 GB/s；`b=1,s=64,skv=128,h=64,hkv=4,topk=64` 129.6 us / 73.9 GB/s；几何均值 115.6 us / 64.7 GB/s。msprof 流水显示 MTE2（DDR→片上搬入）占比约 98%、MAC 约 6%、Cube 利用率约 73%，为典型访存受限负载，瓶颈在稀疏 KV gather 的搬入带宽。

## 实现要点

AIC/AIV 混合 persistent 1-D 核网格；tile 为 (batch, query, kv group, 64-head block)，head replica 为最快轴使 q chunk 命中 L1。每 tile 将 q 暂存为 L1 的四个 128 宽 chunk + 64 宽尾段，在 `T.Pipelined` 索引块循环（topk/64 块）内：indices 先入 UB（仅供 AIV 侧掩码）；稀疏 gather 为每目标行一次整 chunk `T.copy`、GM 源行为运行期标量并 clamp，每 chunk 各自独立 `T.serial` 循环；gather 结果被 S 相（普通 L1→L0 拷贝）与 PV 相（转置拷贝）共享。S 相经显式 L0A/L0B 操作数做 4×128 GEMM + 64 尾段累入 L0C，`T.dual_copy` 将 L0C 按 M 切分到两个 AIV；在线 softmax 用 SIMD 内建（自然 exp/ln），P tile 以 `vdintlv` 蝶形直接写成 compact-NZ 布局（规避 nd2nz_copy 的 16 整除检查），UB→L1 为普通 dual_copy；PV GEMM 按 chunk 做 N 切分，alpha 缩放累加在 UB 完成。尾段归一化后经字节别名 view 转 bf16，以 flat GM 行写出。kv chunk、S、P、o_tmp 通过 `T.annotate_buffer_versions` 双缓冲。
