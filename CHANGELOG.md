# 发布记录（Changelog）

本文件记录 `shader-verifier` 公开版本的变更与已知边界。

## v0.1.0 · Initial Public Release

首个公开预览版，提供多引擎 GPU 着色器与渲染协议形式化验证工具链的基础能力。

### 核心前端与验证引擎
- **纯 Rust 工作区**：13 个 crate 统一启用 `#![forbid(unsafe_code)]`，不引入 `*-sys` 或 `tokio`，外部编译器、校验器、求解器与硬件读回器均经独立进程边界调用。
- **六种图形前端**：支持 DXIL（SM 6.0–6.9，含外部 `dxil.dll` 校验）、DXBC（SM 4/5）、SPIR-V、MSL、GLES 3 与纯 Rust `naga` 原生 WGSL / Godot Compute GLSL，全部降级到统一的 `core_ssa_ir.v1`。
- **Pass 1–4 形式化检查**：覆盖结构/ABI 约束、屏障与隐式导数一致性、共享/资源内存越界与竞争、整数除余与最小负数溢出、精确 IEEE-754 `OpFRem` / `OpFMod` / `sqrt` / `log2` / `acos` / `asin` / `atan` 定义域，以及跨版本可观察输出等价性与 `--assert-output` / `--remap-cbv-space`。
- **验证器调用外部 Z3**，检查前提是否可满足，并可导出 SMT-LIB 2.6 查询。支持用 Z3、Bitwuzla 和 cvc5 独立重放，输出 JSON 回执、OASIS SARIF 2.1.0 与 Markdown 报告。Z3 需要单独安装，配置步骤见[五分钟上手](docs/QUICKSTART.md)。

### 前沿 DXIL 与宿主契约闭环
- **前沿管线阶段**：支持 Mesh / Amplification（`ms_6_5`–`6_9`、`as_6_5`–`6_9`，含传统静态 `dx.op.217` 与 Bindless SRV）和 DirectX Raytracing（`lib_6_3`–`6_9`，含 SM 6.7+ 部分 PAQ 字段级可见性与不含 `TraceRay`/`CallShader` 的单导出轻量模式）。
- **SM 6.6 Bindless、Wave/Subgroup/Quad 与 O(1) 有界循环**：支持固定代次只读描述符堆快照（BV64 越界与重叠视图按 `(allocation_id, absolute_byte_address)` 共享）、32/64-lane Wave/Subgroup 与 2×2 Pixel Quad 建模、浮点归约结合次序敏感性检查、共享与资源原子检查、全宽/跨步/多出口/2 层嵌套有界循环摘要、多偏移不交 `groupshared` 写帧与契约感知只读前缀反例恢复。
- **宿主契约工具链**：提供 `contract-template`（含 DXIL `STAT` 反射名恢复与 `host_requirements.v1` 未填充骨架）、`validate-contract`、`byte_length_symbol` 符号缓冲长度、RenderDoc/PIX 离线转换脚本（`tools/capture_to_contract.py`、`tools/renderdoc_export_pass.py`）与[宿主 Pass 契约接入指南](docs/HOST_CONTRACT_INTEGRATION.md)。

### 多引擎适配、管线/变体校验与渲染协议
- **多引擎适配器**：支持 Unreal Engine 5.x（离线转储扫描、自定义虚拟挂载/宏/头目录配置、两阶段去重、`--cbv-mode reflected` 跨版本对齐、Windows 长路径编译暂存与 `ue_dump_extract.py`）、Godot 4（`godot_extract.py`）、Three.js（`threejs_capture_hook.mjs`）、Unity（Experimental）与 Generic。
- **管线契约与变体可达性**：新增 `verify-pipeline`（联合校验 `capabilities.v1`、`pipeline_state.v1` 与着色器）和 `verify-variants`（基于 `QF_BV` 检查 `variant_space.v1` 全图覆盖与死变体）。
- **10 套内置渲染协议模板**：涵盖 5 套通用协议（`async_queue_timeline_semaphore`、`cross_thread_shared_state`、`parallel_encoding_retirement`、`render_graph_aliasing_barrier`、`session_resource_conservation`）与 5 套基于 Epic 公开文档的 [UE5 渲染协议模板](docs/UE_PROTOCOLS.md)（`ue_mesh_draw_commands`、`ue_pso_precache`、`ue_rdg_texture_extraction`、`ue_render_resource_fence`、`ue_texture_readback`），全部配备独立 TLA+ 规约、反例负控与显式 BFS / BMC / 归纳 / C3 所有权 / Java TLC 状态图与活性核对。

### 硬件读回、诊断与 MCP 服务
- **跨后端硬件双哨兵读回**：支持 D3D11/D3D12 与零 Vulkan SDK 的 Vulkan Compute 硬件双哨兵读回，并提供 `repro-readback` 将 Pass 4 SMT 反例物化并在本机硬件 GPU 上复现对比。
- **诊断与 MCP 桥接**：提供 `doctor [--json]` 环境检测与零第三方依赖 Python 标准库 stdio MCP 服务（`0.1.0`，12 项受限工具），提供 GitHub Actions 和 GitLab CI 模板。

### 已知限制与适用边界
- 本版本为早期预览版。缺失宿主资源快照、未建模的复杂动态循环、异步换堆、纹理采样足迹或 WorkGraph 节点调度会严格保持 Fail-Closed `UNKNOWN`。
- `CONDITIONAL_PROVEN` 依赖回执中记录的宿主契约与假设；独立协议模板验证的是抽象模型及其参数范围内的行为，不等同于对特定引擎源码的整库证明。
- Metal 硬件读回仅保留 CLI 与回执接口，当前返回 `APPLE_GPU_UNAVAILABLE`；Unity 适配器处于 `Experimental` 阶段。
