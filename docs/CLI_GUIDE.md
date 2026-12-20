# shader-verifier 0.1.0 命令行参考与进阶示例

[简体中文首页](../README.md) · [English overview](../README.en.md) · [快速上手](QUICKSTART.md) · [变更记录](../CHANGELOG.md)

第一次使用可以先跑[两个 WGSL 示例](../README.md#从一个越界例子开始)。本页供接入引擎、检查宿主契约或复现反例时查阅。

## 开始之前

下面的 PowerShell 示例在仓库根目录运行。安装 Windows x64 Rust 工具链和 Z3 后，先构建 CLI 并在当前会话中设置 `$sv`。

```powershell
cargo build --locked --release -p shader-verifier
$sv = (Resolve-Path ./target/release/shader-verifier.exe).Path
& $sv doctor
```

如果找不到 Z3，请将 `$env:SV_Z3_BIN` 指向可执行文件。需要 DXIL 时，另行安装 Windows SDK 中的 DXC 与 DXIL 校验器。诊断结果、回执和日志可能包含本机路径及硬件信息，分享前请先检查。

[导览](#导览) · [WGSL 与 Godot](#原生-wgsl-与-godot-compute) · [UE 5.x](#ue-5x-快速上手) · [引擎适配器](#适配器与清单) · [完整回归](#构建与运行) · [工具配置](#外部工具和配置)

## 核心能力一览

- **六前端统一验证管线**：支持 DXIL（SM 6.0–6.9）、DXBC（SM 4/5）、SPIR-V、MSL、GLES 3 与纯 Rust `naga` 原生 WGSL / Godot Compute GLSL，涵盖 Pass 1（结构、ABI 与外部 DXIL 校验）、Pass 2（一致性、屏障、隐式导数与非一致索引）、Pass 3（内存越界、共享/资源竞争、整数与 IEEE-754 算术定义域）和 Pass 4（跨版本可观察等价性与输出断言）。
- **多引擎零侵入适配**：内置 Unreal Engine 5.x、Godot 4、Three.js、Unity（Experimental）与 Generic 适配器，支持离线转储发现、自定义虚拟挂载/宏/头目录配置、两阶段字节码去重、并行任务硬超时预算与 SARIF 2.1.0 / Markdown 汇总。
- **前沿阶段与宿主契约闭环**：支持 Mesh/Amplification（`ms_6_5`–`6_9`、`as_6_5`–`6_9`）、DirectX Raytracing（`lib_6_3`–`6_9`，含 SM 6.7+ 部分 PAQ 与单导出轻量模式）、SM 6.6 Bindless 只读堆快照、Wave/Subgroup/2×2 Pixel Quad、O(1) 有界循环摘要与契约感知只读前缀反例恢复；提供 `contract-template`（支持 DXIL `STAT` 反射名恢复）、`validate-contract` 及 RenderDoc/PIX 离线转换脚本 `tools/capture_to_contract.py`。
- **管线契约、变体可达性与渲染协议**：`verify-pipeline` 联合检查平台能力声明（`capabilities.v1`）、PSO 渲染边界（`pipeline_state.v1`）与着色器；`verify-variants` 证明变体空间（`variant_space.v1`）全图覆盖与死变体；`protocol` 内置 5 套通用渲染协议模板与 5 套基于 Epic 公开文档的 [UE5 渲染协议模板](UE_PROTOCOLS.md)，支持显式 BFS、BMC、符号归纳、C3 所有权与 Java TLC 活性核对。
- **硬件双哨兵读回与 MCP 自动化**：提供 D3D11/D3D12 与零 Vulkan SDK 的 Vulkan Compute 硬件双哨兵读回及 `repro-readback` 反例复现桥接；内置零第三方依赖 Python 标准库 MCP stdio 服务（`0.1.0`，12 项受限只读/有界工具）。

## UE5 渲染协议

[UE5 调用顺序与反例](UE_PROTOCOLS.md)提供五套独立模型，覆盖网格绘制命令、PSO 预缓存、RDG 纹理提取、渲染资源释放围栏和 GPU 纹理回读。可以用 `protocol --template ue_rdg_texture_extraction --mode explicit` 从一个跨图资源生命周期开始。验证结论限定在模型及其参数内。

## 导览

| 任务 | 入口和交付物 |
|---|---|
| 宿主契约闭环（符号长度 / RenderDoc & PIX / `validate-contract`） | [宿主 Pass 契约接入](HOST_CONTRACT_INTEGRATION.md) · [集成 Skill](../skills/host-pass-contract-integration/SKILL.md) · [UE 离线转储指南](../engines/ue/README.md) |
| 管线能力、PSO 边界、变体可达性与 10 套渲染协议模板 | [管线契约示例](../examples/pipeline/) · [变体可达性示例](../examples/variants/) · [渲染协议模板套件](../examples/protocols/) · [UE5 协议文档](UE_PROTOCOLS.md) |
| Mesh、Amplification 与 DXR | [实编语料](../examples/frontier/) · [宿主快照](../examples/frontier/raytracing/domain.json) · [Rust 集成](../crates/cli/tests/frontier_mesh_and_dxr.rs) · [验证边界](FRONTIER_STAGES_RFC.md#frontier-stages) |
| SM 6.6 动态堆、Wave 与有界循环摘要 | [可运行样本](../examples/sm66/) · [掩码穷举](../crates/passes/tests/wave_batch.rs) · [DXC 回归](../crates/passes/tests/dx_frontends/bindless_and_induction.rs) |
| 自定义 UE、去重和任务预算 | [零代码配置](../examples/ue/custom/profile.json) · [源码与命令解析](../engines/ue/README.md) · [引擎调度器](../crates/cli/src/engine/schedule.rs) |
| 三引擎正负控与跨版本对拍 | [一键运行](../examples/run_engine_suites.py) · [Godot 4](../examples/godot/project/) · [Three.js](../examples/threejs/project/) · [Unity](../examples/unity/project/) |
| 持续集成 | [接入指南](CI_INTEGRATION.md) · [GitHub Actions](../.github/workflows/shader-verify.yml) · [GitLab CI](../examples/ci/gitlab-ci.yml) |
| Agent 自动化 | [标准库 MCP 服务与客户端配置](../tools/mcp/README.md) · [stdio 实调测试](../tools/mcp/test_mcp_server.py) |
| 证明范围与前沿设计 | [资源堆、Wave、Mesh、Amplification、RayTracing 与深循环 RFC](FRONTIER_STAGES_RFC.md) |

## 复现 Mesh、Amplification 与 DXR

Windows SDK 的 DXC 编译原始 HLSL。每一侧都由外部 `dxil.dll` 重新校验，回执记录 DLL 和输入字节的 SHA-256。下面的脚本覆盖正常、违例和预期未知案例，并输出 `controls.json`、`findings.md`、`findings.sarif`、逐例 DXIL、反汇编、Core IR、命令、回执和可独立回放的 SMT-LIB 2.6 文件。

```powershell
$sv = (Resolve-Path ./target/release/shader-verifier.exe).Path
$dxc = (& $sv doctor --json | ConvertFrom-Json).tools.dxc.path
if (!$dxc) { throw "DXC is required" }
$out = 'target/frontier'
python -B examples/frontier/check.py --exe $sv --dxc $dxc --out $out
& $sv verify-dxil --dxil "$out/as_safe/old.dxil" --receipt-out "$out/amplification.json"
& $sv verify-dxil --dxil "$out/ms_reserve/old.dxil" --compare-dxil "$out/ms_reserve/new.dxil" --receipt-out "$out/mesh.json"
$hostFile = 'examples/frontier/raytracing/domain.json'
& $sv verify-dxil --dxil "$out/rt_safe/old.dxil" --contracts $hostFile --receipt-out "$out/pipeline.json"
& $sv verify-dxil --dxil "$out/rt_hit/old.dxil" --compare-dxil "$out/rt_hit/new.dxil" --contracts $hostFile --export RayGen --receipt-out "$out/ray-edit.json"
```

最后一条故意修改命中着色逻辑，预期退出 1，并在 `pass4.rt.outputs` 附反例。支持 `ms_6_5`–`ms_6_9`、`as_6_5`–`as_6_9` 和 `lib_6_3`–`lib_6_9`。控制套件逐一编译全部 17 个目标。对带 SM 6.7+ 部分 payload 访问限定符（PAQ）的库，按阶段位精确追踪各字段在 `TraceRay` 入口与回传处的可见性，未覆盖写权限的字段按未定义处理。实际证明取决于宿主契约、指令和控制流。新阶段强制执行校验及安全前提，即使只请求 Pass 4。单独回灌 Core IR 缺少经外部校验的位码和类型信息，返回 UNKNOWN。

Mesh 按生效计数比较顶点、图元、索引和裁剪位。使用 `GetMeshPayload` 的证明以有效、已初始化的输入为前提。DXR 默认从 Shader Table 的 raygen 执行，`--export` 可选择单个导出。可选 `raytracing` 对象声明 payload、属性、递归上限、加速结构、派发尺寸、UAV 和四类记录表。缺失绑定、未知目标及超出摘要的遍历保留 UNKNOWN。详见 [范围、契约和算法](FRONTIER_STAGES_RFC.md#frontier-stages) 和 [引擎用法](../engines/ue/README.md)。

### DXIL 建模边界

- **静态契约骨架推导（`contract-template` / `host_requirements.v1`）**　运行 `shader-verifier contract-template --dxil <file> [--contracts <json>] [--out <json>]`（或在 `verify-dxil` 回执的 `inputs.extra_artifacts.host_requirements` 中查看），按静态反射与 `STAT` 反射节列出模块需要的 `resource_heap`/`sampler_heap`/`raytracing` 节、堆位点、注解、静态资源绑定（含恢复的 HLSL 资源名）、导出表、`work_graph_nodes` 及未填充的 `domain_contract.v1` 骨架。所有宿主字段保持 `null`，将未填骨架直接传给 `--contracts` 必然退出 3（Fail-Closed）。
- **契约校验（`validate-contract`）**　运行 `shader-verifier validate-contract --contract domain.json --dxil shader.dxil --out validation.json`。可重复指定 `--contract` 合并多层约束。省略 `--dxil` 时只检查契约及见证。提供 DXIL 时还会调用外部验证器并核对静态资源和宿主必需节。标准输出与报告文件均为 `contract_validation.v1`。退出码 0 表示校验通过，2 表示缺少必需节，3 表示契约、绑定、输入或校验过程有误。缓冲区访问安全性仍由 `verify-dxil` 检查。
- **SM 6.6 Bindless 与 Mesh 协同**　以宿主提供的只读快照解析 `ResourceDescriptorHeap` 和 `SamplerDescriptorHeap`。Pass 2 检查未标注 `NonUniformResourceIndex` 的索引是否一致；Pass 3 检查槽位、初始化、堆和视图类型以及 BV64 字节边界，重叠视图按分配 ID 和绝对字节地址共享数据；Pass 4 要求显式槽映射。支持 `ms_6_6` 常量表达式（`CeCast`、`ResBind`、`ResourceProperties`）、传统静态绑定（`dx.op.217`）、静态单体 CBV 读取、`WaveGetLaneCount`、整数最值、同步有限 `ResourceHeap` 结构化 SRV 读取以及循环体内带 `NonUniformResourceIndex` 标注的只读堆选择。缺失快照、异步换堆、未总结的 UAV 写入或未建模采样足迹保留 UNKNOWN。
- **Wave、Subgroup 与 2×2 Pixel Quad**　在可重放的无环 CS、PS 分支和汇合处，根据各 lane 的到达条件执行 `WaveActiveBallot`、`WaveActiveCountBits`、`WaveReadLaneFirst`、`WaveReadLaneAt`、`WaveActiveBit`（AND/OR/XOR）、`WaveIsFirstLane`、`WaveActiveAnyTrue`、`WaveActiveAllTrue`、`WavePrefixCountBits`、`WaveActiveSum`、`WavePrefixSum` 以及有符号/无符号整数 `WaveActiveMin`/`Max`；支持 2×2 Pixel Quad 精确 4-lane 模型、SPIR-V/WGSL Subgroup 追平、32/64-lane 浮点归约结合次序敏感性检查、零归约恒等式与一致 Wave 折叠。未固定宽度时同时考虑 32 和 64，屏蔽 helper、已执行 discard 和未到达的 lane。前缀与首 lane 谓词绝不当作广播在同伴重放中复用，无法重建参与集时拒证。Wave 归约不提供工作组内存屏障。
- **全宽 O(1) 有界循环、本地数组与契约感知只读前缀反例恢复**　对满足单入口、单回边、无回绕和[访存约束](ARCHITECTURE.md)的 BV32 单位步长或跨步循环，支持拆分锁存边（`loop_test`）、单锁存 2–8 出口规范化、常量 CBV 循环上界外提、全宽 `u32::MAX`（无符号 `<`）任意迭代摘要、受限 2 层嵌套循环以及多偏移不交 `groupshared` / 跨步 UAV 写帧；本地 `alloca`（space 99）保留精确元素界并在安全区间内消除配对 `llvm.lifetime.start/end`。非仿射循环 PHI 与出口未建模局部值标记不透明污点。当 DXIL 在未支持循环、Wave 或 Quad 处触发 `pass3.coverage` UNKNOWN 时，经前提非空性检验与连通分量前提投影后，可在不解除 `pass3.coverage` 的前提下对可达只读前缀（含已证只读有限循环与首访确认）恢复具体定义域反例（反例附 `scope: "read_only_prefix"` 与 `contract_applied`）。
- 对 16、32、64 位浮点与同宽有符号或无符号整数执行逐分量位转换。保留负零和已知 NaN 载荷。浮点到位串的逆关系随依赖切片进入 SMT。未指定位模式的运算 NaN 保留合法的编码选择。非法宽度或向量形状拒证，LLVM i1 的零扩展、符号扩展与低位截断单独处理。
- `bufferLoad` 与 `rawBufferLoad` 对结构化 SRV 按资源、元素下标、字段偏移与分量读取。依据 DXIL 步长、掩码和标量字节宽度确定区间，物理重叠的读共享位串。不可确定的字段、错位、越界和不完整写历史保守处理。描述符范围长度不能推导缓冲区元素个数。
- 对 `dx.op 15/16/17` 生成 `acos`、`asin`、`atan` 定义域义务。前两者接受闭区间 [-1, 1]，后者检查有限实数输入。模型不给输出添加无条件有限性或硬件误差保证。反例仍需结合实际输入与设备精度复核。

## 构建与运行

在仓库根目录打开 PowerShell。完整回归使用 Windows x64、Rust 与 Clippy、Python 3.11+、PyYAML、Node.js 24、Windows SDK 的 DXC、FXC 和验证 DLL、Visual Studio C++ 构建工具、支持 D3D11/12 或 Vulkan 的 GPU、Java、TLC 和三个求解器。离线扫描已有转储无需安装 UE Editor。

```powershell
cargo fetch --locked
python -B scripts/check_rust_policy.py
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
python -B scripts/build_release.py
& ./target/release/shader-verifier.exe --version
$sv = (Resolve-Path ./target/release/shader-verifier.exe).Path
& $sv doctor --json
& $sv list-engines
cargo test --workspace
python -B engines/ue/tools/ue_dump_extract.py --help
python -B -m unittest discover -s engines/ue/tools -v
python -B -m unittest discover -s engines/godot/tools -v
python -B -m unittest discover -s tools/mcp -v
python -B -m unittest discover -s tools -p "test_*.py" -v
python -B -m unittest discover -s scripts -p "test_*.py" -v
node --test engines/threejs/tools/test_threejs_capture.mjs
python -B scripts/check_ci_templates.py
```

`cargo test` 会真正启动求解器、Java TLC、编译器和 GPU 读回器。工具就绪后可以直接重复运行。首次配置请参阅[外部工具和配置](#外部工具和配置)。Rust 工作区禁止不安全代码，编译器、求解器、校验器和原生读回器通过独立进程执行。

## 复现 SM 6.6 检查

用同一套 Windows SDK 的 DXC 和 DXIL 校验器运行 [SM 6.6 正负控套件](../examples/sm66/check.py)（含 `cooperation.hlsl` 协同边界控制）。脚本逐项保存 HLSL 编译命令、DXIL、反汇编、Core SSA、契约、回执和 SMT 查询。`controls.json` 汇总预期结果，负控命中 VIOLATION 或 UNKNOWN 也属于测试成功。

```powershell
$sv = (Resolve-Path ./target/release/shader-verifier.exe).Path
$dxc = (& $sv doctor --json | ConvertFrom-Json).tools.dxc.path
if (!$dxc) { throw "DXC is required" }
python -B examples/sm66/check.py --dxc $dxc --exe $sv --out sv-results/sm66
& $sv verify-dxil --dxil sv-results/sm66/mapped/old.dxil --compare-dxil sv-results/sm66/mapped/new.dxil --contracts examples/sm66/heap4.json --passes pass1,pass2,pass3,pass4 --solver z3 --receipt-out sv-results/mapped.json --export-smt-dir sv-results/mapped-queries
```

[四槽契约](../examples/sm66/heap4.json)把旧槽 0 映射到新槽 2，两者指向分配 A。核实快照的代次、同步和有效范围后再使用条件证明。删除 `heap_mapping` 或将新槽改绑到其他分配，等价性会转为 UNKNOWN。[两槽契约](../examples/sm66/heap2.json)展示最小只读布局。更多字段、验证规则和失败条件见 [RFC](FRONTIER_STAGES_RFC.md)。

## 原生 WGSL 与 Godot Compute

仓库包含 13 个 crate、6 个图形前端。WGSL 经 naga 解析和静态校验，选择一个入口后生成带文件名与 OpLine 的 SPIR-V，再进入 Core SSA IR。Godot 4 计算 GLSL 450 共用同一发射器。验证模式明确关闭下标裁剪及整数除法保护，避免生成额外的初始化屏障。该模式用于分析原始访问和算术风险，输出的 SPIR-V 只用作验证证据。

```powershell
& $sv verify-wgsl --wgsl examples/wgsl/safe.wgsl --entry exchange --passes pass1,pass2,pass3 --enable-sep-heap --enable-symmetry --enable-barrier-perm --enable-k-induction --dump-ir-out sv-results/unit.json --receipt-out sv-results/safe.json
& $sv verify-wgsl --wgsl examples/wgsl/oob.wgsl --export-smt-dir sv-results/queries --receipt-out sv-results/oob.json
& $sv verify-wgsl --wgsl examples/wgsl/fragment.wgsl --compare-wgsl examples/wgsl/tampered.wgsl --cbv-mode equal-input --nan-rule canonical_equal --inf-rule exact_sign --passes pass1,pass4 --receipt-out sv-results/diff.json
& $sv verify-engine --engine godot --dump-dir examples/godot/project --out-dir sv-results/godot --sarif-out sv-results/godot.sarif --md-out sv-results/godot.md
```

第一条预期 PROVEN，第二条在第 6 行越界，第三条在第 3 行发现输出分量从 0.25 改成 0.5。Godot 示例故意包含越界、竞争和片元除零。后三条命令应退出 1。更多输入见 [WGSL 示例](../examples/wgsl/)与 [Godot 说明](../engines/godot/README.md)。

单入口自动选择，多入口文件通过 `--entry` 指定计算、片元或顶点函数。单文件默认 Pass 1–3，对拍默认 Pass 1 和 4。`--receipt-out` 默认写入当前目录的 `receipt.json`。`--profile threejs-default` 可选择求解预算，`--contracts engines/threejs/contracts/threejs_uniforms_domain.json` 可显式加载域。Uniform 输入由组和绑定号对齐，`raw` 按槽位读取，`equal-input` 还要求两侧 Uniform 布局一致。无显式契约的 WGSL 对拍默认将两侧 NaN 视为相等并按符号比较无穷，可用 `disallow_nan`、`disallow_inf` 收紧规则。计算对拍自动启用分离堆，检查单次调用的可观察写入。相同共享内存程序按同一调度比较，跨线程安全仍需单独运行 Pass 2 和 3。

## 引擎导出与 CI

`verify-engine` 和 `compare-engine` 需要显式传入 `--engine`。`verify-ue-dump` 和 `compare-ue-dumps` 默认选择 UE。其他适配器不接受 UE 安装目录、专用编译选项或虚拟挂载。

### 多引擎套件

```powershell
python -B examples/run_engine_suites.py target/engine-suites
```

脚本只需要新输出目录、Release、Node 和上述工具链。可追加 `--engine godot`、`--engine threejs` 或 `--engine unity` 单独运行。它保留两次修订输入、逐次命令、`summary.json`、`findings.sarif`、`findings.md`、回执和查询，并核对退出码。对拍使用同一工具链下的两版源码或捕获产物。

| 套件 | 批量验证 | 原样与候选对拍 |
|---|---|---|
| Godot 4 | 8 线程规约、越界、缺屏障竞争、带 `res://` 映射的画布材质和 GLES3，预期 1 | 映射系数 0.5 → 0.75，退出 0 / 1 |
| Three.js | Node 驱动捕获钩子产出两份清单，WebGL2 Fog 除零定位到 ShaderChunk，WebGPU 计算和片元正控，预期 1 | WGSL 蓝通道 0.25 → 0.375，退出 0 / 1 |
| Unity | URP/HDRP 的 GLES3、Metal、HLSL 共 5 项，含雾宽除零和 GLES 精度未知，预期 2 | DXIL 蓝通道 0.25 → 0.375，退出 0 / 1 |

### 自动化入口

GitHub Actions 和 GitLab CI 模板覆盖 Windows 与 Linux 双平台门禁，包含策略/格式/Clippy/单测以及 `verify-pipeline`、`verify-variants`、`protocol --mode induction` 与 `compute/reduce` 实跑冒烟。使用 `python -B scripts/check_ci_templates.py` 做本地字段检查，该脚本额外依赖 PyYAML。模板失败时仍尝试保留结果。默认域未获宿主认证时应复查条件证明。

```powershell
python -I -B tools/mcp/shader_verifier_mcp.py --output-root target/mcp --timeout 120
```

MCP 0.1.0 通过 stdio 提供 `shader_verifier_doctor`、`list_engines`、`list_protocol_templates`、`verify_protocol`、`verify_pipeline`、`verify_variants`、`verify_wgsl`、`verify_engine_dump`、`compare_engine_dumps`、`summarize_sarif`、`contract_template`、`validate_contract` 共 12 项受限工具。捕获转换和契约示例见[宿主 Pass 契约接入](HOST_CONTRACT_INTEGRATION.md)。读取外部 UE 转储时在服务器启动参数中添加 `--read-root`。每次验证使用独立输出目录。详见 [MCP 指南与客户端配置](../tools/mcp/README.md)。

### 独立导出示例

Three.js 的[零依赖 ESM 钩子](../engines/threejs/README.md)可同时保存 TSL 生成的 WGSL 和 WebGL2 两个阶段的最终源码。下例在根目录用 Node 从样例生成一个新目录。

```powershell
node --input-type=module -e "import {createShaderDumpCollector} from './engines/threejs/tools/threejs_capture_hook.mjs'; import {readFile} from 'node:fs/promises'; const c=createShaderDumpCollector(); c.captureWGSL(await readFile('examples/wgsl/safe.wgsl','utf8')); await c.writeTo('captures/tsl')"
& $sv verify-engine --engine threejs --dump-dir captures/tsl --out-dir sv-results/web --sarif-out sv-results/web.sarif --md-out sv-results/web.md
& $sv verify-engine --engine unity --dump-dir examples/unity/project --out-dir sv-results/unity
& $sv compare-engine --engine threejs --old-dump captures/before --new-dump captures/after --out-dir sv-results/diff --sarif-out sv-results/diff.sarif --md-out sv-results/diff.md
```

`verify-engine`、`compare-engine` 及其 UE 快捷命令均支持两类报告。[SARIF 2.1.0](https://docs.oasis-open.org/sarif/sarif/v2.1.0/os/schemas/sarif-schema-2.1.0.json) 为每项失败义务生成结果。VIOLATION 为 error，UNKNOWN、TIMEOUT、工具错误和覆盖缺失为 warning。Markdown 汇总任务数、不同结论和按严重度排列的反例。优先使用可信行表与指令位置，缺少坐标时保留文件位置。CI 请保存原命令退出码，即使检查失败也应上传 SARIF、Markdown 与 JSON 回执。

可用 `--export-smt-dir` 导出 SMT-LIB，再用已配置的三求解器独立复核。例如在 PowerShell 中执行以下命令。

```powershell
$tools = Join-Path $env:LOCALAPPDATA 'shader-verifier/tools'
$env:SV_Z3_BIN = Join-Path $tools 'venv/bin/z3.exe'
& "$tools/venv/Scripts/python.exe" -B scripts/replay_smt_queries.py sv-results/queries sv-results/replay.json --timeout-ms 15000
```

## UE 5.x 快速上手

**已有转储。** 在 UE 调试配置中启用 `r.DumpShaderDebugInfo=1`，触发目标材质或全局 Shader 重新编译。复制项目的 `Saved/ShaderDebugInfo`。既可以提供整个目录，也可以只给 `PCD3D_SM6` 等平台子目录。下例中的路径由使用者替换。

```powershell
$dump = './captures/5.5/Saved/ShaderDebugInfo'
& $sv verify-ue-dump --dump-dir $dump --jobs 4 --out-dir ./sv-results/5.5
& $sv verify-engine --engine ue --dump-dir $dump --profile ue5-default --passes pass1,pass2,pass3 --out-dir ./sv-results/check --summary-out ./sv-results/check.json
& $sv compare-ue-dumps --old-dump $dump --new-dump ./captures/5.7/Saved/ShaderDebugInfo --out-dir ./sv-results/diff
```

**提取材质与清单。** 可选的 Python 工具将转储复制到新目录，提取 `CalcPixelMaterialInputs`、`Material` cbuffer 和 `#line` 映射，保存相对路径与 SHA-256。输出目录和 `manifest.json` 都能传给 `--dump-dir`。

```powershell
python -B engines/ue/tools/ue_dump_extract.py --dump-dir $dump --out-dir ./captures/indexed
& $sv verify-engine --engine ue --dump-dir ./captures/indexed/manifest.json --out-dir ./sv-results/indexed
```

**隔离 Cook。** 提供包含 `Engine/` 的安装根目录、包含单个 `.uproject` 的工程目录和无扩展名的 `/Game/` 包名。工具解析 `.uasset` 与 `.umap` 的传递导入闭包，在独立临时目录物理复制引擎、项目配置、插件和选定资产，设置 Shader 导出、缓存和日志路径，再用复制出的 `UnrealEditor-Cmd.exe` 运行 `-run=Cook -CookAll`。成功或失败都会清理暂存目录。请预留引擎副本的磁盘空间，使用互不重叠的目录。自定义插件、软引用和动态加载资产可能需要显式补充种子或预先整理为自包含工程。工具拒绝缺失的导入和无法解析的包。

```powershell
python -B engines/ue/tools/ue_dump_extract.py --ue-engine-root "$env:UE_ROOT" --project-root ./MyGame --assets /Game/Materials/M_Rock /Game/Maps/Demo --stage-dir ./scratch --out-dir ./captures/cooked
& $sv verify-ue-dump --dump-dir ./captures/cooked --engine-root "$env:UE_ROOT" --out-dir ./sv-results/cooked
```

**编译与溯源。** 同名现成二进制优先。对 `.usf` 和 `.hlsl`，工具根据阶段、函数名与同目录的 `.bat`、`.rsp` 或 `CompileDXC*` 文件推断 `-E`、`-T` 和 `-D`。伴随命令只作为数据读取。已展开的源码直接交给 DXC。SM5 可直接提供 DXBC。Vulkan 平台或 `--spirv` 使用支持 SPIR-V 的 DXC。

公开版不附带 UE 引擎源码、生成头或预设宏头。建议优先使用已展开的 Debug Shader。若输入仍引用 `/Engine/Generated/`，请用 `--virtual-mount` 指定本机生成头目录。可选的 `--ue-prelude` 只在处理含有包含指令的输入时加载。详见 [UE 本地头文件配置](../engines/ue/README.md#本地头文件)。

每个条目生成 `receipt.json`。含映射的条目另有 `sourcemap.json`，保留预处理行、虚拟路径、源行和模块哈希。SPIR-V 还将可用的 `OpLine` 转成指令字偏移。DXIL 回执引用行表与哈希，没有调试坐标时不会猜测指令的精确行号。默认 View 契约要求尺寸在 [1, 65536]、倒数在 [0.00001, 1] 内，所有分量有限。离线 DXIL 编译通过 DXC 反射绑定具名 float 标量和向量成员并输出 `bound_contract.json`，不会对未知布局猜测固定槽位。宿主尚未证实的假设产生条件证明。

**对拍与解释。** `compare-engine --engine ue` 与 `compare-ue-dumps` 使用相同路径。按材质或着色器类、Shader 类型、阶段、入口配对，忽略路径组件末尾的 ShaderMap 哈希。重复项再用平台和排序后的变体区分。无法唯一配对的条目保留在 `only_in_old` 或 `only_in_new`。同一对需要兼容的后端和接口。标准单目标使用 Core SSA 等价性，四目标 PS 检查 16 个通道，RawBuffer 计算着色器可提供匹配的物理 ABI 域契约。

```powershell
& $sv compare-engine --engine ue --old-dump ./captures/old --new-dump ./captures/new --cbv-mode raw --nan-rule disallow_nan --inf-rule exact_sign --out-dir ./sv-results/diff
```

### UE 5.x 批量扫库与跨版本对拍

隔离 Cook 同时写入旧式和新版的离线缓存图。`-ForceDPCVars` 覆盖 5.6 安装版的调试输出默认值，只在暂存副本中运行编辑器。已有转储可直接扫描。跨版本对拍示例见 [UE 指南](../engines/ue/README.md)。`--old-engine-root` 和 `--new-engine-root` 分别覆盖 `--engine-root`。`--cbv-mode reflected` 先隔离两侧 CBV，再把反射所得的同名同型标量等式与契约一起做可满足性检查。缺失、歧义、维度或类型不匹配的字段保持独立。条件证明依赖宿主实际满足这些等式。未对齐输入下的差异需要用相同业务输入复核。

在 UE 的调试转储中同时导出编译命令。`--dxc-only` 处理明确 DXC 目标与入口的源码，库目标可使用 `-exports MaterialCHS;MaterialAHS`，无需 `-E`。用 `--export MaterialCHS` 指定单个 DXR 导出。要检查混合转储里的预编译二进制和无命令源码，去掉 `--dxc-only`。

```powershell
$ue = '<UE_INSTALL_ROOT>'
$dump = '<UE_PROJECT>\Saved\ShaderDebugInfo\PCD3D_SM6'
& $sv verify-ue-dump --dump-dir $dump --engine-root $ue --dxc-only --dedup auto --jobs 4 --job-timeout-ms 15000 --out-dir sv-results/full --sarif-out sv-results/full.sarif --md-out sv-results/full.md --summary-out sv-results/full.json
& $sv verify-engine --engine ue --dump-dir $dump --engine-root $ue --dxc-only --filter '*NaniteVF*' --filter '*BasicShapeMaterial*' --max-jobs 12 --job-timeout-ms 15000 --out-dir sv-results/sample
```

`--dedup auto` 为默认值，与 `hash` 同时检查 UE `OutputHash.txt` 和可安全复用的输入 SHA-256。短哈希相同而源码或参数不同的条目分别编译。`bytecode` 只在编译完成后去重，`off` 逐条运行。最终指纹包含两侧的输入格式、编译产物格式、模块 SHA-256、阶段、入口和导出表，还包括生效契约、反射对齐、引擎、版本、Pass 集合、`--export`、profile 内容摘要、CBV 模式与绑定摘要、NaN 和 Inf 规则。任务仅在本批内合并。报告保留每项输入和 `dedup_of` 指向的规范项，`total_entries` 统计选中的条目，`unique_verified` 统计真正进入后端的独立任务，`deduplicated` 统计复用项。编译失败也保留回执。`--filter` 匹配逻辑名或相对路径，支持 `*`、`?`，多次指定取并集，过滤后按扫描顺序应用 `--max-jobs`。`--job-timeout-ms` 是每项的编译与验证合计硬预算，同样适用于对拍。

### 自定义 UE 零代码接入

下例可直接在仓库根目录运行。[自定义转储](../examples/ue/custom/)引用项目头、渲染插件及额外头目录。`RenderWidth`、`ExposureScale` 与内置 View 尺寸共同决定三个除数的有效域。

```powershell
$c = 'examples/ue/custom'
& $sv verify-ue-dump --dump-dir "$c/dump" --virtual-mount "/Project/=$c/project" --virtual-mount "/Plugin/MyRenderer/=$c/renderer" --extra-include "$c/headers" --extra-define USE_CUSTOM_VIEW --extra-define QUALITY=2 --contract "$c/RenderWidth.json" --contract "$c/ExposureScale.json" --out-dir sv-results/fork
& $sv verify-ue-dump --dump-dir "$c/dump" --profile "$c/profile.json" --contract "$c/RenderWidth.json" --contract "$c/ExposureScale.json" --job-timeout-ms 15000 --md-out sv-results/profile.md --out-dir sv-results/profile
```

两种配置预期均为 `CONDITIONAL_PROVEN`。省略两份项目契约将触发两个除零反例。默认域始终参与合并，不需要在命令行重复指定内置域。重复符号、类型冲突和非法挂载等配置错误退出 3。所有假设须联合可满足，宿主尚未确认这些范围时仍是条件证明。[UE 说明](../engines/ue/README.md)包含配置结构、预编译溯源、离线 Cook 及回执复核方法。

### DXIL Pass 4 输出断言与 CBV 映射

单着色器使用 `--assert-output` 和 `--contracts`。下例用 Windows SDK 的 DXC 编译仓内夹具，`$dxc` 指向与本机校验器兼容的编译器。输出文件名决定契约中的变体名。

```powershell
$dxc = (& $sv doctor --json | ConvertFrom-Json).tools.dxc.path
if (!$dxc) { throw "DXC is required" }
$fixtures = 'crates/passes/tests/fixtures'
New-Item -ItemType Directory -Force sv-results | Out-Null
& $dxc -E MainCS -T cs_6_0 -Fo sv-results/preintegrated_skin.dxil "$fixtures/UavWordsCS.hlsl"
& $sv verify-dxil --dxil sv-results/preintegrated_skin.dxil --contracts engines/ue/contracts/shading_models_domain.json --assert-output "uav_words[8..11] == 0" --receipt-out sv-results/words.json
& $dxc -E MainPS -T ps_6_6 -Fo sv-results/surface.dxil "$fixtures/CbvSpacesPS.hlsl"
& $sv verify-dxil --dxil sv-results/surface.dxil --compare-dxil sv-results/surface.dxil --remap-cbv-space 0=7 --remap-cbv-space 4=11 --nan-rule canonical_equal --inf-rule exact_sign --receipt-out sv-results/spaces.json
```

断言按每次调用的 `u0, space0` RawBuffer 输出记录计数，从第 0 个 32 位字开始。第一例检查字 8、9、10，对应字节偏移 32、36、40，预期条件证明。编译时加 `-DMUTATE=1` 会把字 9 改成负零，预期退出 1。也可写 `uav_word[8] == 0`、`uav_words[0,1,2] == 0` 或 `uav_words[0..3,7,8..11] == 0`。每个选中字都必须在有效路径写入，`== 0` 要求位模式为 `0x00000000`。`uav_words[0..3] is_finite` 按 IEEE 754 binary32 排除 NaN 和正负无穷。索引为无符号十进制数，区间左闭右开，空区间、重叠项和超出 32 位字节地址的选择均拒绝。断言与 `--compare-dxil` 互斥。两种模式默认执行 Pass 1 和 4，显式选择验证阶段时要包含 Pass 4 才会执行断言或重映射。

`--remap-cbv-space FROM=TO` 仅改变候选侧 CBV 的符号空间，保留槽号。多组映射同时生效，未列出的空间保持原值。第二例把两个输入独立化，因此相同的程序也能在 MRT0.r、MRT0.g 上产生差异，预期退出 1。去掉两个映射后应得到条件证明。目标空间必须互异，不能占用参考侧或候选侧未映射的 CBV 空间。也可用 `--cbv-bindings` 传入 JSON 文件，例如 `{"remap_rhs_cbv_spaces":{"0":7,"4":11}}`。CLI 与文件中的源空间不能重复。参数格式错误、映射冲突和断言语法错误退出 3。

四目标比较的 `equal-input` 和 `serialized-default` 模式用 `lhs_cbv0_floats`、`rhs_cbv0_floats` 约束两侧原始 `b0, space0`。提供绑定文件且使用非 `raw` 模式时，未指定映射的单空间夹具保留默认的 `0=1` 隔离。`symbolic-mapped` 模式下的 `symbolic_equations` 使用重映射后的名称，例如 `(= cbv_s0_b0_r0_c0 cbv_s7_b0_r0_c0)`。还可指定 `canonicalize_ps_inputs` 和 `canonical_interpolant_domain`。回执记录断言原文或显式空间映射以及绑定配置的哈希。

`summary.json` 列出每项输入、编译产物、回执路径和退出码。0 表示 `PROVEN` 或 `CONDITIONAL_PROVEN`，1 表示 `VIOLATION`，2 表示未知、超时、工具错误或覆盖不完整，3 表示参数或配置错误。空目录和只含未匹配条目的对拍不会返回成功。硬件采样与有限状态结论需要结合相应回执的范围解读。

## 适配器与清单

| 引擎 | 支持级别 | 发现与验证范围 |
| --- | --- | --- |
| [Unreal Engine 5.x](../engines/ue/README.md) (`ue`) | Full | DXIL、Substrate、SF_WEBGPU、六种前端及跨版本配对 |
| [Unity](../engines/unity/README.md) | Experimental | 离线拆分 `Temp/Compiled-*.shader` 的阶段与变体，验证可提取源码及独立产物，汇编块报告未支持 |
| [Godot 4](../engines/godot/README.md) | Full | 原生 Compute GLSL 450、RenderingDevice SPIR-V、GLES3、`.gdshader` 元数据与伴随产物 |
| [Three.js](../engines/threejs/README.md) | Full | WebGPU/TSL WGSL、WebGL2 GLSL、清单与 SPIR-V |
| Generic | Full | 任意目录中的 `.dxil`、`.dxbc`、`.spv`、`.metal`、`.glsl` 和 `.wgsl` |

有 `manifest.json` 时只处理所列条目。路径相对清单目录，拒绝 `..`、盘符前缀、UNC、符号链接和目录联接点。`stage` 使用 `cs`、`ps`、`vs`。引擎清单示例可直接用于 `verify-engine --engine generic`。

```json
{
  "schema_version": "shader_dump.v1",
  "engine": "generic",
  "entries": [
    {"path": "water.frag", "logical_name": "Water/Forward", "stage": "ps", "variant_tags": ["FOG"]},
    {"path": "prefix.spv", "stage": "cs", "entry_point": "main"}
  ]
}
```

`batch` 使用另一个格式，接收 `[{"id":"job","args":["verify-spirv","--spv","prefix.spv","--receipt-out","results/job.json"]}]` 这样的底层命令列表。

## 工作区与扩展

| crate | 职责 |
| --- | --- |
| `sv_engines` | EngineAdapter、注册中心、转储扫描、离线编译、溯源、配对 |
| `sv_ir` | Core SSA IR、域契约、配置、工具发现和规范化 JSON |
| `sv_smt` | SMT DAG、求解器分发、前提可满足性检查和证据回执 |
| `sv_wgsl_frontend` | naga 原生 WGSL、Godot 计算 GLSL、无裁剪 SPIR-V 与精确源行 |
| `sv_spirv_frontend` | SPIR-V 解析、指令偏移和源码溯源 |
| `sv_dxil_frontend` | DXIL 容器、LLVM 位码、DXIL 校验器 |
| `sv_dxbc_frontend` | DXBC 指令、反射与资源绑定 |
| `sv_msl_frontend` | Metal 源码、标准 metallib 及配套映射 |
| `sv_gles_frontend` | GLSL ES、阶段和精度限定 |
| `sv_passes` | Pass 1 结构与资源限制，Pass 2 屏障一致性，Pass 3 越界、竞争和算术定义域，Pass 4 属性与等价性 |
| `sv_readback` | D3D11/12 与无 SDK Vulkan 计算/多渲染目标硬件读回及反例复现 |
| `sv_protocol` | 协议 IR、显式搜索、BMC、归纳、所有权验证及 Java TLC 活性核对 |
| `shader-verifier` | CLI、批处理与并发汇总 |

底层入口包括 `verify-wgsl`、`verify-spirv`、`verify-dxil`、`verify-dxbc`、`verify-msl`、`verify-gles`、`verify-ir`、`verify-pipeline`、`verify-variants`、`contract-template`、`validate-contract`、`list-protocol-templates`、`protocol`、`readback`、`repro-readback`、`batch`。`protocols/tla/` 提供十组 TLA+ 与配置，分别对应五套通用模板和五套 [UE5 模板](UE_PROTOCOLS.md)。

新增适配器时，在 `crates/engines/src` 增加 `EngineKind` 及别名，实现 `EngineAdapter` 的信息、发现、编译、溯源、配对与默认契约接口。可复用默认实现。在 `EngineRegistry` 注册后，统一 CLI 自动列出并分发。将平台约定写入 `engines/<name>/README.md`，为真实后端、未支持源码、重复变体和失败路径添加测试。无需修改证明内核。

## 外部工具和配置

- CLI 显式选项、`SV_*` 环境变量、配置文件的 `tool_paths` 和自动发现依次生效。`SV_PROFILE` 选择配置。`profiles/ue5-default.json` 为 UE 预设。
- `SV_Z3_BIN` 指向原生 Z3。`SV_BITWUZLA_BIN`、`SV_CVC5_BIN` 可指定原生程序。全量回归的独立回放还要在 `SV_PYTHON_BIN` 对应环境安装 `bitwuzla` 和 `cvc5`。`SV_SOLVER_TIMEOUT_MS` 和 `SV_JOB_TIMEOUT_MS` 分别限制单次求解与任务耗时。
- `SV_DXC_BIN`、`SV_FXC_BIN`、`SV_DXIL_DLL`、`SV_DXCOMPILER_DLL` 对应 Windows 工具链。`SV_SPIRV_DXC_BIN` 可单独选择带 SPIR-V 后端的 DXC。`SV_DXIL_VALIDATOR_TIMEOUT_MS` 设置校验超时。`SV_GPU_HELPER_BIN` 或 `SV_VCVARS64_BAT` 配置原生读回器或其构建环境。
- `SV_JAVA_BIN` 和 `SV_TLA_JAR` 指向 Java 与支持带参数动作标签的 `tla2tools.jar`。显式状态图对照与活性核对依赖完整的动作标签。
- 可选工具目录由 `SV_TOOLS_DIR` 指定，Windows 默认 `%LOCALAPPDATA%/shader-verifier/tools`。目录内可放 `venv/bin/z3.exe`、`venv/Scripts/python.exe`、`tla2tools.jar` 和 `dxc/bin/x64/dxc.exe`。不需要修改系统 PATH。

另一个可复用的配置方法是在仓库根目录创建本地虚拟环境，单独配置 Java、TLC 和带 SPIR-V 的 DXC。

```powershell
python -m venv .venv
& ./.venv/Scripts/python.exe -m pip install z3-solver bitwuzla cvc5
$env:SV_PYTHON_BIN = (Resolve-Path ./.venv/Scripts/python.exe).Path
$env:SV_Z3_BIN = (Resolve-Path ./.venv/bin/z3.exe).Path
```

`crates/passes/tests/fixtures/ifft512.spv` 是同目录 `ifft512.hlsl` 的可复现夹具，使用 `dxc -spirv -T cs_6_0 -E IFFT512_32F` 生成，测试按哈希绑定屏障契约。外部语料可通过 `SV_IFFT512_SPV`、`SV_REFERENCE_QUERIES` 和 `SV_PROTOCOL_RECEIPTS` 单独接入。默认测试使用仓内着色器、生成的 268 个可移植 SMT 查询和现场生成的协议回执。
