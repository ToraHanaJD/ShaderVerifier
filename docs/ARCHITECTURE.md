# shader-verifier 0.1.0 架构与信任边界

验证从最终编译产物出发。每个结论都限定在所选入口、执行模型、契约、观察点和已覆盖的指令语义内。读一份回执时，先核对输入摘要和判定，再看 `obligations`。单个通过的义务无法替整个模块背书。

## 数据流与责任

```text
离线转储 / manifest / 单文件
  → sv_engines · 发现、编译、配对
  → 六种前端 · 校验格式、恢复接口和来源位置
  → sv_ir · Core SSA、契约、阶段 ABI
  → sv_passes · 检查义务 → sv_smt · 非空性、反例搜索、证据
  → shader-verifier · 回执、批次摘要、SARIF、Markdown

协议 IR → sv_protocol → 显式状态 / SMT / TLC → 协议回执
成对程序 + 具体输入 → sv_readback → 设备读回 → 观测回执
MCP stdio → 本机 CLI → 受限的结构化结果
```

工作区包含 13 个 Rust crate。各 crate 根禁止 `unsafe_code`。本机工具通过进程边界调用，GPU 辅助程序和 DXIL 校验桥有独立的运行时要求。

| crate | 责任与关键数据 |
|---|---|
| `sv_ir` | `core_ssa_ir.v1`、类型和控制流校验、引擎配置、域契约、`capabilities.v1`/`pipeline_state.v1`/`variant_space.v1`、摘要、子进程限时 |
| `sv_smt` | 有类型的 SMT DAG、依赖切片、求解器工作进程、义务状态迁移与证据回执 |
| `sv_dxil_frontend` | 容器、LLVM 位码、SM 6.0–6.9 的受支持阶段、签名、资源、原生类型和外部校验接口 |
| `sv_dxbc_frontend` | SM 4/5 字节码、声明与寄存器操作，按支持范围转换 |
| `sv_spirv_frontend` | SPIR-V 入口、装饰、布局和指令位置，保留 OpLine 与外部映射 |
| `sv_msl_frontend` | Metal 源码、阶段、精度约束、采样足迹与伴随元数据 |
| `sv_gles_frontend` | GLES 3 的 GLSL、精度、统一变量与块布局 |
| `sv_wgsl_frontend` | 用 naga 校验 WGSL 与 Godot 计算 GLSL，生成 SPIR-V 接入共享路径 |
| `sv_engines` | UE、Godot、Three.js、Unity、generic 的发现、编译、源映射、域默认值和配对 |
| `sv_passes` | Pass 1–4、符号执行、能力/PSO 边界与变体可达性验证、前沿阶段 ABI 与专用后端检查 |
| `sv_protocol` | 协议状态空间、参数化渲染协议模板库、反例重放、有限域基数计数（`Expr::Count`）与无界归纳、对称性、所有权与活性检查 |
| `sv_readback` | 设备选择、辅助程序、双哨兵覆盖检查、具体输出比较与硬件无关反例复现桥接（`repro-readback`） |
| `shader-verifier` | 命令行、`doctor`、任务预算、并发隔离、报告与退出码 |

### 输入、去重与回溯

UE 适配器把伴随命令当作文本，用已验证的目标、标识符、定义和选项构造 DXC 参数。源文件的 `#line` 与调试指令位置分开处理。只有调试副本的位码与待验证程序一致时才借用坐标。回读映射时还要核对最终模块的 SHA-256。映射不足时保留文件级位置。

自动去重先检查预展开输入是否可安全复用，输入指纹含源码、目标、入口、导出集合、编译选项等。`OutputHash.txt` 只提供候选信息。两阶段都使用相同的批次选项摘要，覆盖版本、引擎、Pass 集合、`--export`、生效 profile、CBV 模式与绑定文件摘要、NaN/Inf 规则。编译后的指纹再纳入双方输入类型、实际模块格式与摘要、阶段、入口、导出集合、生效域和反射对齐。去重表的生命周期限于一次调用。摘要保留 `dedup_of`、原始条目和规范回执路径。两个版本按逻辑名、阶段与入口配对，歧义时还需要唯一的平台与变体匹配。未配对项会影响退出码。

Core SSA 中的函数由基本块、显式终结指令和带类型的值组成。资源声明、共享内存、执行模型和来源表独立保存。PHI 的选择受控制流约束。无法解释的值或副作用保留为不透明依赖。受影响的义务必须拒证。完整语义还可能需要 DXIL 的原始指针类型、全局绑定和入口元数据，单独提交前沿阶段的 Core IR 无法重建这些证据。

## Pass 1–4

| 检查 | 证明目标 | 必须核对的前提 |
|---|---|---|
| Pass 1 | 结构、接口、资源与阶段预算，DXIL 的外部验证 | `dxil.dll` 真正校验的输入摘要必须对应当前字节。缺失工具、内部校验器或校验失败不能充当成功记录 |
| Pass 2 | 用两个调用的可达路径检查一致性、屏障、隐式导数、Wave 与动态堆索引 | 分支参与、discard、同步位置和非一致索引标志 |
| Pass 3 | 内存边界、竞争、算术定义域以及阶段特有的安全义务 | 访问宽度、写历史、作用域、访问路径、宿主布局与可满足的输入域 |
| Pass 4 | 同一输入域上两份程序的可观察结果，或受支持的输出断言 | 入口、签名、CBV、堆槽和观察点能安全对齐，数值比较规则有效 |

`raw` 使用物理位置。UE DXIL 的 `reflected` 仅对齐两边都能唯一辨认且缓冲区、字段和类型一致的成员。未匹配项不强行相等。严格容差模式必须说明数学依据，NaN、无穷与有符号零按比较规则处理。

### 义务与证据

Core SSA 的整数除法与取余逐分量检查零除数，有符号运算另查最小值与 −1。`OpFRem` 的商向零截断，结果与被除数同号。`OpFMod` 的商向下取整，结果与除数同号，包括精确整除时的零。两者都先按硬件模型处理输入次正规数，再用 IEEE 最近偶数商的余数和一次必要的符号修正求值，最后按同一模型处理输出次正规数。`pass3.domain.fmod` 检查零除数和两侧的非有限操作数。Pass 4 分别检查两个版本的定义域。直接输入的 IR 若缺少除法或余数类型，或操作数和结果的类别、宽度、向量形状不符，验证器会拒绝解析。

Pass 4 将计算着色器的线程范围同时加入非空性、存活性与输出检查。见证值只用于非空性检查。仅请求 Pass 4 时，Core 路径也会先核实两侧整数除法、取余和浮点余数的定义域，无法排除风险时返回 `UNKNOWN`。如需具体的算术反例，请对两侧分别运行 Pass 3。跨线程证明必须覆盖完整工作组，局部约束下找到的真实冲突仍保留为违例。

对需要 SMT 的义务，先审计依赖并检查输入域非空，再在相同前提下搜索坏状态。域检查的 `sat` 只表明前提有解。坏状态查询的 `unsat` 才能排除该坏状态。宿主未独立验证的假设会限制证明等级。不可满足的前提、缺失模型、工具错误或超时均无法产生无条件证明。Z3、Bitwuzla 和 cvc5 可对导出的 SMT-LIB 独立回放，回放一致只能检查已生成的公式。

`PROVEN` 和 `CONDITIONAL_PROVEN` 要分别审阅。`VIOLATION` 应沿反例、契约和来源复核。`UNKNOWN`、`TIMEOUT`、`TOOL_ERROR` 保持区分。批次退出 2 时也可能同时含有违例，必须查看每个任务。整项预算覆盖编译与验证，`validation.json` 是已完成校验的中间记录，最终结论以 `receipt.json` 为准。

## 前沿模块

- **Wave / Subgroup、2×2 Pixel Quad 与浮点结合律检查**。覆盖直线基本块、可重放无环分支与重汇合、Wave 全套 15 种常用原语、计算着色器循环内一致控制流 Wave 重放、SPIR-V / WGSL `OpGroupNonUniform*` 跨后端 Subgroup 追平（含 `enable subgroups;` 严格门禁）和 32/64-lane 浮点归约结合次序敏感性检查（`pass3.wave.fp_associativity`）。支持 2×2 Pixel Quad 精确 4-lane 模型（DXIL `dx.op.122/123` 与 SPIR-V `OpGroupNonUniformQuadSwap`/`Broadcast`、`pass3.wave.quad_read` 活动邻域校验、Pass 2 共享 quad 导数/隐式 LOD 链接）、全控制流活动字面量与 PS 波内一致 Wave 幂等恒等化简（`WaveAnyTrue`/`AllTrue`/`ReadFirst`/`And`/`Or`/`Min`/`Max`）以及精确零归约恒等式（`WaveActiveCountBits(false)`、`WavePrefixCountBits(false)`、`WaveActiveBallot(false)`、整数 `WaveActiveSum(0)`/`WavePrefixSum(0)`）；纯布尔投票未决结果仅局部不透明化而不触发全局 `incomplete_control`。用 32/64 lane 参与掩码检查，helper、discard 和未到达的调用不参与；前缀操作绝不视作广播；纹理数据驱动的 Quad 交换与无法恢复参与集时诚实拒证。
- **共享与资源原子、不交写循环与 `memory_history` 精度**。覆盖 `AtomicShared`（成员路径、`AtomicLoad` 与单调追加索引 `idx = atomicAdd(count, 1)` 越界/无竞争证明）与 `DxilResourceAtomic`（`dx.op.78/79`）/`AtomicResource` 的 BV64 越界、对齐和原子↔非原子竞争（`pass3.race.uav`）校验；无执行同步的内存栅栏不提供跨线程 UAV 序关系。支持多前驱/后支配完整划分重汇合折叠（消除无退出菱形合并后对屏障与算术的虚假 `memory_history` 污点），提供显式可追溯前提 `disjoint_static_srv_uav`（`EngineProfile` / `DomainContract` / `--assume-disjoint-srv-uav`，保留 `CONDITIONAL_PROVEN` 与显式 `allocation_id` 别名优先），并在写后精确保留只读 `cbuffer` 状态、支持对 `structured binding alias` 检索分离分配反例与 DXIL 只读常量全局查表数组（`ConstantDataArray`）动态索引越界校验。
- **静态缓冲区契约**。同步、固定的 `resource_heap.slots` 可用 `static_resource_id` 或区分大小写的 `resource_name` 选择资源。两者同时出现时必须唯一确定同一个绑定。若反射名称已被剥离，请使用静态 ID。视图的 `base_offset_bytes` 和分配的独占字节上界都从分配起点计算。不同外部缓冲区须用不同的 `allocation_id` 证明与写入目标分离。依赖此快照的证明带有宿主前提。见 [SM 6.6 控制套件](../examples/sm66/check.py)。
- **符号长度**。已初始化的非采样器槽位必须二选一填写 `byte_length` 或 `byte_length_symbol`。后者引用未指定 `binding_source` 的 `u32` 或 `bv32` 宿主参数。例如，把 `num_items` 绑定到 `ubo_s0_b0_0_f0`，声明分配大小 `buf_bytes`，并在基址为零时约束 `num_items <= 1024 && buf_bytes >= num_items * 16`。计数上界防止 32 位乘法回绕。可用 `{"num_items": 1, "buf_bytes": 16}` 作为 `vacuity_guard.canonical_witness`。见证只用于检查前提可满足性，访问检查覆盖所有满足约束的输入。
- **深层与多出口有界循环、本地数组与契约感知只读前缀反例恢复**。对已证单入口、单回边、无回绕与受限干扰的循环，支持拆分锁存边、常量 CBV 上界外提、全宽 `u32::MAX`（无符号 `<`）任意迭代证明、非零起点/非单位步长跨步循环、受控提前退出（双侧健全性 `visit_pins`/`confirm_visit`）、受限 2 层嵌套有界循环（`inner_max <= 32`，含位图 `m &= m - 1`）以及循环内不交 `groupshared`（含规范化仿射 `LinearIndex` 多偏移不交写帧，支持 `4*i + 0..3` 等标量化向量写并保留独立跨线程竞争检查）/ 跨步 UAV 写摘要。支持单锁存 2–8 出口自然循环蹦床块规范化、多块单出口 `local_lifetime` 消除、有符号递增与无符号/有符号递减循环、空间 99 私有 `alloca` 局部数组独立写帧、次级 `ISub` 仿射归纳变量、小界只读 `VoteLoop`，以及带 `DomainContract` 前提非空检验、等可满足连通分量前提投影与已证只读有限循环保留的健全前缀反例恢复（覆盖循环/Wave/Quad 阻断，始终保留原 `pass3.coverage = UNKNOWN`）。固定循环体相对迭代次数的图规模为 O(1)，非仿射局部值与未总结出口严格标记不透明污点。
- **Bindless、静态契约骨架与宿主捕获工具链**。`dx.op 218` 创建堆句柄，`216` 补充视图属性，也可能注解传统绑定。Pass 2–4 在进入符号路径前检查所需堆快照。宿主须提供可直接索引、同步且稳定的布局。使用 BV64 检查地址溢出，以分配 ID 和绝对字节地址关联重叠只读视图。`contract-template` 与 `host_requirements.v1` 仅作静态反射与未填充骨架输出（含 `static_resources`、`export_analysis`、`standalone_eligible` 与从 DXIL `STAT` 反射节恢复的真实 HLSL 资源名），配套 `validate-contract`、RenderDoc/PIX 离线转换脚本 `tools/capture_to_contract.py` 与 Tier 3 接入 Skill，禁止伪造宿主字段或绕过 Fail-Closed 校验。
- **Mesh / AS**。解析线程组、输出上限、拓扑、顶点与图元签名。检查派发次数、payload 初始化、计数一致性、写覆盖和索引范围。支持传统非 Bindless `dx.op.217` 静态单例 `SRV`/`UAV`/`Sampler` 与 `dx.op.139 rawBufferLoad`（原始/结构化、标量与多通道、BV64 越界/对齐、`mesh_mem_*` 别名一致与 `nuw`/`nsw` 防回绕），支持 `--passes pass1` 并无条件独立输出 `pass1.mesh.group_size` + `pass1.mesh.abi`（仅使用静态绑定的快照允许 `direct_indexing_enabled: false`）。比较时按有效计数观察顶点、图元、裁剪位和索引。
- **DXR**。库导出表保留阶段、payload、属性大小与绑定。完整名称或唯一短名可选中导出。Shader Table、根参数、加速结构、候选次序和递归界限定执行域。支持 SM 6.7+ 部分 payload 访问限定符（PAQ）字段级跨阶段可见性模型、全库无条件独立输出 `pass1.rt.abi`（对未解析辅助调用保持 Fail-Closed，PAQ 字节和采用 `u64` 防溢出计算）以及不含 `TraceRay`/`CallShader` 的单个 `ClosestHit`/`AnyHit`/`Miss`/`Callable` 轻量单导出验证模式（无需 `acceleration_structure`/`shader_table`）。WorkGraph 节点单独记录于 `work_graph_nodes`，含节点的库不会按纯 DXR 管线认证。
- **内部状态与 SMT 收敛**。符号执行器以统一的 `Bindings`/`Events`/`Checkpoint`/`ExitValues` 管理函数调用、lane 重放与循环回滚状态；共享 `sv_ir::smt_expr` 统一位向量字面量、二元及以上连接词构造与 4,096 层非递归元数校验；批调度器为工作进程预留收尾余量（`worker_budget`），在硬截止前保留已完成检查结果。

具体边界与控制样本见[前沿阶段 RFC](FRONTIER_STAGES_RFC.md)。

## 三种独立接口

**设备读回**。D3D11、D3D12 与跨平台无 SDK Vulkan 1.1+ Compute 路径（`sv_vk_readback.cpp`，运行时动态加载 `vulkan-1.dll`/`libvulkan.so.1`，默认严格拒绝 CPU/软件光栅器）按具体设备、程序和输入记录结果。双哨兵在两次执行前分别填充不同值，用来发现没有覆盖的输出（D3D 报告 `UAV0`/`RTV*`/`DSV`，Vulkan 报告 `SSBO2`）。`repro-readback` 将 Pass 4 SMT 反例（含 DXIL/DXBC/SPIR-V 摘要绑定、`ubo_s0_b0_*`/`buf_s0_b1_*` 与字节偏移 `off*` 映射及 IEEE-754 位串编码）确定性物化为 `cbv.bin`/`input.bin` 并自动驱动本机任意支持 D3D11/D3D12 或 Vulkan 的硬件设备复现对比，不绑定特定显卡型号；设备或驱动不一致、结果依赖初值、写入覆盖不足时需要独立排查。Metal 保留模式与回执接口，当前执行器返回 `APPLE_GPU_UNAVAILABLE`，没有 Metal 实卡结论。设备样本不扩大 SMT 的证明范围。`doctor` 只尝试已有 D3D12/Vulkan helper 的只读硬件探测，不触发编译。

**协议引擎**使用协议 IR 描述初态、动作和安全条件。五套通用模板覆盖时间线信号量、共享状态、并行编码、别名屏障与资源守恒。五套 [UE5 模板](UE_PROTOCOLS.md)覆盖绘制命令、代理创建、纹理提取、资源释放和读回。每套模板都带有独立 TLA+ 规约和 TLC 配置。Java TLC 与 Rust 比较状态图及带动作标签的边，再检查弱公平性下的活性。缺少工具时保留 `TLC_UNAVAILABLE`。

显式 BFS、前缀 BMC、参数化归纳和 C3 所有权检查各自记录证明范围。网格绘制模型含有界序列，拒绝当前不支持的归纳编码。其他九套模板可运行归纳检查。渲染资源围栏另提供 C3 的局部与全局动作义务。回执可导出 SARIF 2.1.0 与 Markdown 报告。

**MCP**。Python 标准库 stdio 服务校验 JSON-RPC 参数和路径，提供 12 项受限工具（含只读 `shader_verifier_doctor`、`contract_template`、`validate_contract`、`verify_pipeline`、`verify_variants`、`list_protocol_templates` 与 `verify_protocol`），只把允许的参数交给固定 CLI。调用者指定的 UE 安装只用于读取，无法通过引擎根选择可执行文件。服务返回退出码、摘要与报告位置，证明信任链仍从最终模块和验证回执开始。接入见 [MCP 指南](../tools/mcp/README.md)。
