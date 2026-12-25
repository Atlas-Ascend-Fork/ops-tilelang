---
name: ops-tilelang-operator
description: 新增、修改或评审本仓库的 Ascend TileLang 算子及其文档时，应用设备管理、输入格式和 Tensor 分配约束。适用于所有算子，包括接入 torch.compile 的算子。
---

# Ops TileLang 算子通用约束

## 1. 设备管理

算子内部禁止设置或切换设备，包括使用 `set_device`、设备上下文管理器等方式。当前设备由调用方管理，输入 Tensor 的设备一致性由 TileLang 框架统一检查，算子不重复校验。

## 2. 输入存储格式

所有算子的输入 Tensor 默认采用 `ND` 物理存储格式，并须在对应算子文档中明确说明。算子内部默认不进行物理存储格式检查或转换。

如需支持 `NZ`（`FRACTAL_NZ`）等特殊存储格式，须单独提出需求，经团队讨论确定支持方案及是否需要新增属性显式指定存储格式。

物理存储格式与 Tensor 的 shape、stride、连续性属于不同约束，后者按算子实际需求校验。

## 3. 设备类型检查

算子内部不校验输入 Tensor 的设备类型是否为 NPU，禁止使用 `tensor.device.type != 'npu'` 等判断逻辑。

## 4. Tensor 分配与初始化

除测试代码外，算子内部仅允许申请输出（output）和工作区（workspace）Tensor，使用 `torch.empty`、`torch.empty_like` 等未初始化的分配方式。

禁止对 Tensor 进行初始化、填充或清零，包括但不限于 `torch.zeros`、`torch.ones`、`torch.full`、`zero_()`、`fill_()` 等操作。

算子实现不得依赖未初始化的 Tensor 数据。若算法正确性依赖初始化操作，须单独提出并讨论解决方案。
