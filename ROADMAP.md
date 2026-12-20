# `shader-verifier` 路线图（Roadmap）

> 本文记录项目的设计目标、`v0.1.0` 公开基线已落地的能力与适用边界，以及后续开发方向。

---

## 项目愿景

构建一个零引擎源码侵入、纯 Rust、Fail-Closed 的多引擎 GPU 着色器与渲染协议形式化验证工具链——直接消费标准着色器产物与离线转储，在 CI 阶段借助 SMT 求解器与模型检验拦截越界、数据竞争、屏障分歧、算术定义域异常、变体缺失、协议状态违例及跨版本渲染回归。

### 核心设计原则
1. **数学保守（Fail-Closed，绝不假证）**：任何 `PROVEN` / `CONDITIONAL_PROVEN` 均由独立 SMT 求解器（支持 Z3 / Bitwuzla / cvc5 独立重放）与前提非空检查背书；遇到未建模特性或缺失宿主信息时诚实返回 `UNKNOWN`。
2. **零引擎侵入**：不要求改动引擎 C++ 源码或手写业务着色器注解，直接验证 DXIL / DXBC / SPIR-V / MSL / GLES / WGSL 与引擎离线转储，并尽可能将反例回溯到原始文件与行号。
3. **多引擎统一内核**：Unreal Engine 5.x、Godot 4、Three.js、Unity（Experimental）与 Generic 共享同一套 `EngineAdapter` 抽象与 Core SSA 验证后端。
4. **可审计的工程底座**：Rust 工作区 13 个 crate 全部启用 `#![forbid(unsafe_code)]`，生产代码禁用 `unwrap`/`expect`/`panic!`/`unreachable!`，不引入 `*-sys` 或 `tokio`，所有外部工具通过独立进程边界调用。

---

## 当前基线：`v0.1.0`（公开预览版）

### 已提供能力
- **六前端与 Pass 1–4 内核**：DXIL（SM 6.0–6.9 + 外部 `dxil.dll` 校验）、DXBC、SPIR-V、MSL、GLES 3 与 `naga` 原生 WGSL / Godot Compute GLSL；覆盖结构/ABI、屏障一致性、越界/竞争/原子、整数与 IEEE-754 算术定义域（含 `OpFRem`/`OpFMod`/`sqrt`/`log2`/`acos`/`asin`/`atan`）、跨版本等价性、`--assert-output` 与 `--remap-cbv-space`。
- **前沿阶段与宿主契约工具链**：Mesh/Amplification（`ms_6_5`–`6_9`、`as_6_5`–`6_9`）、DirectX Raytracing（`lib_6_3`–`6_9`，含部分 PAQ 与单导出模式）、SM 6.6 Bindless 只读堆快照、Wave/Subgroup/2×2 Pixel Quad、O(1) 有界循环摘要、契约感知只读前缀反例恢复、`contract-template`（`STAT` 反射名恢复）、`validate-contract` 与 RenderDoc/PIX 离线转换脚本。
- **管线、变体与协议验证**：`verify-pipeline`（`capabilities.v1` + `pipeline_state.v1`）、`verify-variants`（`variant_space.v1` 全图可达性与死变体检测），以及 10 套内置渲染协议模板（5 套通用 + 5 套基于 Epic 公开文档的 UE5 协议），支持显式 BFS、BMC、归纳、C3 所有权与 Java TLC 对照。
- **多引擎提取、硬件读回与自动化**：UE 5.x / Godot 4 / Three.js 零侵入提取器、两阶段去重、D3D11/D3D12 与零 SDK Vulkan Compute 硬件双哨兵读回与 `repro-readback`、OASIS SARIF 2.1.0 / Markdown 报告、双平台 CI 模板与 12 工具标准库 MCP 服务。

### 当前边界（诚实声明）
- **宿主契约依赖**：Bindless 堆、静态缓冲区长度与完整 DXR 管线需要真实宿主快照（`domain_contract.v1`），未提供时返回 `UNKNOWN`；带假设的结论为 `CONDITIONAL_PROVEN`。
- **控制流与资源语义边界**：不可归约循环、超预算深嵌套动态循环、跨迭代 Wave 参与集、未总结的异步换堆/可写堆历史、纹理过滤/采样足迹及 WorkGraph 节点调度尚未完全建模，继续保持 Fail-Closed `UNKNOWN`。
- Unity 适配器处于 `Experimental` 阶段。Metal 硬件读回目前只提供接口定义。

---

## 后续演进方向

### `v0.2.0` · 产线易用性与宿主契约生态
- **真实引擎语料与自动化基线**：扩充 Three.js（WebGPU/TSL）、Godot 4 与 Unity URP/HDRP 的公开基准语料库与回归集，完善跨版本差分的自动化噪音治理。
- **更丰富的宿主契约捕获**：补充标准化的 RenderDoc / PIX / Vulkan Layer 捕获转换样例与增量契约缓存，降低 Tier 2 / Tier 3 宿主契约接入成本。
- 完善 Linux x64 上的构建与验证流程，覆盖 SPIR-V、WGSL、Vulkan Compute、渲染协议和 MCP。

### `v0.3.0` · 深层建模与高可信基础
- **深层循环与同步摘要**：推进带复杂动态步长、跨迭代 Wave 参与集与多阶段内存写历史的循环不变式与双线程竞争摘要，减少大型计算着色器上的 `UNKNOWN`。
- **WorkGraph 与高级管线阶段**：逐步探索 DXIL WorkGraph 节点调度与跨 AS/MS 联合契约建模。
- **核心规则的离线形式化佐证**：评估在独立的 `proofs/` 目录引入 Lean 4，对核心位向量/浮点重写规则与 Pass 转换不变量提供可机检的离线数学证明（保持运行时 CLI 零依赖）。
