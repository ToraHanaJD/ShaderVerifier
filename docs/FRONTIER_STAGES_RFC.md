# RFC　扩展资源、Wave、流水线与循环的证明范围

本文说明 DXIL → Core SSA → SMT 路径在当前版本中的证明范围、设计假设与 Fail-Closed 边界，覆盖 SM 6.6 动态描述符堆、Wave/Subgroup/Quad、有界循环摘要以及 [Mesh、Amplification 和 RayTracing](#frontier-stages)。参考指令语义以 [DirectXShaderCompiler DXIL 规范](https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst)为准。

## 静态契约骨架与控制套件复现

- 运行 `shader-verifier contract-template --dxil <file> [--contracts <json>] [--out <json>]`（或在 `verify-dxil` 回执的 `inputs.extra_artifacts.host_requirements` 中查看），按静态反射与 `STAT` 反射节导出所需宿主节、静态资源（含反射名）、堆位点、导出表、`work_graph_nodes` 与全 `null` 契约骨架。未填骨架回灌 `--contracts` 强制退出 3。
- 从仓库根按 [SM 6.6 复现命令](CLI_GUIDE.md#复现-sm-66-检查) 运行 [SM 6.6 控制套件](../examples/sm66/check.py)，或按 [前沿复现命令](CLI_GUIDE.md#复现-meshamplification-与-dxr) 运行 [前沿控制套件](../examples/frontier/check.py)。每个样例的 DXIL 均经外部 `dxil.dll` 校验，产出 `receipt.json`、`queries/`、`core.json` 与反汇编。回放中的 `sat` 包含前提非空检查，需结合具体义务解释。
- WorkGraph 节点（如 `lib_6_8` 中的节点导出）单独记录于 `work_graph_nodes`，在缺少节点调度模型时保持 Fail-Closed `UNKNOWN`。

## 有界循环分析与 O(1) 归纳摘要

### 有限循环展开证书

[循环分析](../crates/passes/src/k_induction/finite.rs)要求自然循环只有一个外部入口和一条回边，移除回边后子图无环，正常退出汇入同一个块（支持拆分锁存边及单锁存 2–8 出口蹦床规范化）。对 BV32 常量递推逐步计算到首次退出，回绕按位宽执行；对单位或跨步计数器，利用循环外位掩码（如 `lshr` / `and`）或常量 CBV 上界推导严格上界，等值退出还要求入口前驱已排除零界。精确整数转 FP32 再比较的上界在可精确表示区间内推导。对 `x & (x - 1)` 根据置位数下降证明最多 32 次访问。有限展开证书不截断假证，超过搜索上限仍无法证明退出则拒绝候选。

符号执行逐次保留退出值、到达条件、访存和算术义务，只在完成最后一次锁存块后关闭回边。共享访存仍进入跨迭代双线程检查。上界证书不能消除未建模的数据依赖，图节点预算和整项超时分开记录。未总结资源写、复杂同步或不可归约循环不走这条路径。

### O(1) 符号循环摘要

[符号摘要](../crates/passes/src/symexec/induction.rs)用于满足结构的动态计数、大常量界与全宽 `u32::MAX`（无符号严格小于 `i < limit`）循环，支持非零起点、跨步步长、受控提前退出与受限 2 层嵌套循环（内层上限 ≤ 32）。对到达循环的调用，引入新鲜 BV32 变量 `i`，在 `i < n` 下执行一次循环体，`n` 为已验证的实际访问次数。循环体结构固定时，符号图规模相对迭代次数为 O(1)，整份着色器仍受 250,000 节点及时间预算约束。

整数递推 `x' = x + c`（含次级 `ISub`）在步长为常量或循环外值时按模 2³² 重建。其余循环内定义在出口换成新鲜符号（Havoc），绝不将任选一轮的值或路径约束泄露到出口。对于循环内的不交 `groupshared` 写（含多偏移仿射写帧，如 `4*i + 0..3`）与 32 位不交索引 UAV 写，摘要生成独立的跨线程无竞争检查；不可证明不交的写入、未总结调用与逐轮创建的动态堆句柄保持 Fail-Closed。

当模块在未支持循环、Wave 或 Quad 处触发 `pass3.coverage = UNKNOWN` 时，系统在验证输入契约非空并完成等可满足连通分量投影后，仍可对可达只读前缀（含已证只读有限循环与首访确认）搜索具体定义域反例，同时保持原 `pass3.coverage = UNKNOWN` 不解除。

相关回归见 [Bindless 与归纳回归](../crates/passes/tests/dx_frontends/bindless_and_induction.rs) 和 [Wave 与有限循环回归](../crates/passes/tests/dx_frontends/wave_and_finite_loops.rs)。

## 资源堆和动态描述符（SM 6.6 Bindless）

`domain_contract.v1` 支持可选 `resource_heap` 与 `sampler_heap`。每个堆声明 `generation`、`valid_length`、`direct_indexing_enabled` 和 `slots`。默认 `synchronized=true`、`async_replacement=false`，由宿主保证这些前提。每个槽含 `slot`、`initialized`、`view_kind`、`format`、`element_stride`、`base_offset_bytes`、`byte_length`（或符号上界 `byte_length_symbol`）、`writable` 和 `allocation_id`，静态绑定可通过 `static_resource_id` 或唯一反射名 `resource_name` 关联。[契约校验](../crates/ir/src/contract/)拒绝重复或越界槽、Sampler 与资源堆互换、结构步长为零及冲突映射。合并时同一堆的两个快照必须一致。

[DXIL 降级](../crates/dxil_frontend/src/lower.rs)保留 `218 createHandleFromHeap` 的堆类型、索引和 `nonUniform` 标志，用 `216 annotateHandle` 附加资源属性。句柄随 `select` 和 `phi` 选取。[有限分派](../crates/passes/src/symexec/bindless.rs)按可达条件生成以下义务：

| 检查 | 要求 |
|---|---|
| `pass2.bindless.uniform_index` | 缺少 `NonUniformResourceIndex` 时检查可达调用之间的索引一致性。显式标注仅豁免一致性检查。 |
| `pass3.bindless.index / initialized` | 无符号 BV32 索引小于有效长度，命中显式列出且已初始化的槽。可达的空槽会产生反例。 |
| `pass3.bindless.heap_type / view / load_type` | 核对资源堆或采样器堆、注解、实际读取操作及布局。支持的只读缓冲区包括 structured、raw、单分量 R32 和 CBV 的相应读取。 |
| `pass3.bindless.address` | `byte_length`（或符号上界）为底层分配的绝对排他上限。以 BV64 计算零扩展元素下标乘步长，先扣除基址、字段偏移和读取宽度再比较，扣减失败即越界。结构化访问还要落在元素步长内。 |

候选通过 ITE 选择。底层字节只按 `(allocation_id, absolute_byte_address)` 共享，重叠视图即使槽号不同也会读到相同字节。缺失快照、直接索引关闭（针对 `dx.op.218`）、异步替换、缺少同步或未建模的 UAV 写历史均保留 UNKNOWN。可检查采样器句柄与类型，但纹理过滤、采样足迹及结果值仍需独立模型。读写属性和静态槽号都不能代替宿主对快照生命周期的保证。

[Pass 4](../crates/passes/src/pass4_equiv/)要求非空且一对一的 `heap_mapping`，并分别验证两侧所有可达访问均在映射中。映射槽须已初始化且只读，且两侧的分配 ID、视图种类、基址、绝对排他上限、步长与格式名（忽略 ASCII 大小写）均须匹配。使用[四槽样本](../examples/sm66/heap4.json)中 `ResourceHeap` 的 `old_slot=0`、`new_slot=2` 可取得条件证明。缺少映射或改绑另一分配会拒证，验证器不自动推断跨版槽位对应关系。

## Wave、Subgroup 与 2×2 Pixel Quad

[前端](../crates/dxil_frontend/src/lower.rs)与 SPIR-V / WGSL 前端共同映射到统一的 Wave/Subgroup 原语。[编码器](../crates/passes/src/wave.rs)在 32 或 64 个 lane 上对低位优先四字 ballot、平衡 BV32 计数、位归约、前缀操作、最值、求和、首参与者读取、目标读取及 2×2 Quad 交换/广播进行位精确建模，保留负零和 NaN 载荷。

[按 lane 重放](../crates/passes/src/symexec/wave.rs)覆盖 CS 和 PS 入口函数的直线块、无环分支重汇合与计算循环内一致控制流。`active_at_site[i] = entry_active[i] && lane_reaches_site(i)`，PS 排除 helper 和已 `discard` 的调用，CS 按需要构建部分单射线程分配。未固定宽度时同时检查 32 和 64。

| 操作类别 | 建模要点 | 典型反例 |
|---|---|---|
| `WaveActiveBallot` / `WaveAllBitCount` / `WavePrefixCountBits` | 按活动参与掩码计算低位优先 128 位掩码、平衡 popcount 与前缀计数；零归约具备精确恒等化简 | 部分 wave、跨 31/32 位、被遮蔽谓词、前缀不可误当广播 |
| `WaveReadLaneFirst` / `WaveReadLaneAt` | 选择最低置位或目标 lane；`pass3.wave.read_lane_at` 验证目标活动且索引在参与者间一致 | lane 0 非活动、读非活动/越界 lane、发散索引、负零与 NaN 载荷 |
| `WaveActiveBit` / `WaveActiveSum` / `WavePrefixSum` / `Min` / `Max` / `AnyTrue` / `AllTrue` / `IsFirstLane` | 覆盖整数与布尔归约、一致常量折叠与 32/64-lane 浮点归约结合次序敏感性检查（`pass3.wave.fp_associativity`） | 非连续掩码、边界位、浮点结合律敏感差异 |
| 2×2 Pixel Quad（`dx.op.122/123` / `OpGroupNonUniformQuad*`） | 4-lane 精确邻域模型与 `pass3.wave.quad_read` 校验，关联 Pass 2 导数/隐式 LOD | 跨非活动像素读取、纹理驱动发散交换 |

Wave 归约不提供工作组内存屏障，[竞争负控](../examples/sm66/wave.hlsl)仍检出共享访存竞争。无法重建前驱、未闭合回边、未知调用或未建模写入时诚实拒证。穷举差分与真实编译回归见[掩码穷举](../crates/passes/tests/wave_batch.rs)与 [Wave 回归](../crates/passes/tests/dx_frontends/wave_and_finite_loops.rs)。

<a id="frontier-stages"></a>
## Mesh、Amplification 和 RayTracing

### 输入与专用执行器

[容器解析](../crates/dxil_frontend/src/container.rs)识别 Mesh、Amplification 与 Library 程序种类以及 `OSG1`/`PSG1`。[位码读取](../crates/dxil_frontend/src/bitcode/frontier.rs)关联函数体与入口属性，在 Core SSA `frontier` 节保存签名、拓扑、声明容量、payload 字节数、DXR 导出、静态资源绑定与 `work_graph_nodes`。库导出保留链接名并支持唯一 HLSL 短名。

`verify-dxil`、`verify-engine`、`compare-engine` 接纳 `ms_6_5`–`ms_6_9`、`as_6_5`–`as_6_9` 和 `lib_6_3`–`lib_6_9`。[入口测试](../crates/cli/tests/frontier_mesh_and_dxr.rs)与[控制套件](../examples/frontier/check.py)覆盖全部 17 个目标（复现命令见 [进阶示例](CLI_GUIDE.md#复现-meshamplification-与-dxr)）。验证器核对外部 `dxil.dll` 实际校验的字节摘要；即使只指定 `--passes pass4`，仍会先执行外部校验和安全检查。单独提交 Core IR 无法重建前沿阶段的完整证明。

[专用执行器](../crates/passes/src/frontier/execute.rs)保留 LLVM 指针来源，以分配和字段为键追踪标量、结构体与定长数组，沿 CFG 分叉并在所有路径完成后提交义务。支持常量表达式（`CeCast`/`ResBind`/`ResourceProperties`）、静态 `dx.op.217` 绑定、静态单体 CBV 读取、受控 `ResourceHeap` 结构化 SRV 读取与有限控制流。动态 GEP、未总结指针别名、未建模浮点或超预算路径返回 UNKNOWN。

### Mesh 与 Amplification

[组内分析](../crates/passes/src/frontier/mesh.rs)对至多 128 个本地调用逐个回放，组位置和传入 payload 使用共享符号。以第零个调用为参照比较派发、同步和输出计数。支持 `--passes pass1` 无条件独立输出 `pass1.mesh.group_size` 与 `pass1.mesh.abi`。

| 义务 | 检验内容 |
|---|---|
| `pass2.mesh.dispatch_uniform`、`pass3.mesh.dispatch_once` | 组内统一执行同一派发，检查零次、重复和分歧 |
| `pass3.mesh.dispatch_bounds`、`pass3.mesh.payload_init` | 三轴各不超过 65535，合计不超过 2²²，零扩展至 BV64 检查乘积及 BV32 回绕；按组内定义并集检查每个 payload 字段 |
| `pass2.mesh.set_counts_uniform`、`pass3.mesh.set_counts_once`、`counts_bounds`、`counts_before_output` | 一致设置计数，调用至多一次，满足声明上限，先设置再写 |
| `pass3.mesh.vertex_index_bounds`、`primitive_index_bounds`、`emit_index_bounds` | 对每个写事件使用动态计数；线检查两个顶点，三角形检查三个 |
| `pass3.mesh.duplicate_write`、`write_coverage`、`cull_primitive` | 按签名、行、列和动态槽检查同时可达的写冲突，查找漏写并约束裁剪标记为 0 或 1 |
| `pass4.mesh.counts`、`pass4.mesh.outputs` | 仅比较有效动态范围内的顶点/图元属性、索引和裁剪标记 |

引擎 profile 可使用 `max_mesh_dispatch_axis`、`max_mesh_dispatch_groups` 和 `max_workgroup_invocations` 收紧限制，遵循 [Microsoft Mesh Shader 规范](https://microsoft.github.io/DirectX-Specs/d3d/MeshShader.html)。MS 独立入口假设传入 payload 已按声明布局初始化，因而产生条件证明；尚未自动串联任意两份独立 AS/MS 的跨模块绑定。

### DXR 宿主快照与单导出模式

[可运行的完整契约](../examples/frontier/raytracing/domain.json)在 `domain_contract.v1` 内使用可选 `raytracing`，字段规则见[严格解析器](../crates/ir/src/contract/raytracing.rs)：

| 字段 | 约束及含义 |
|---|---|
| `max_payload_bytes`、`max_attribute_bytes` | 4 字节对齐；payload 上限 4096 字节，属性上限 32 字节（对可调用参数同样执行 payload 限制） |
| `max_recursion_depth` | 1 至 31；对 `TraceRay` 与 `CallShader` 组合调用链计数，入口深度为 0 |
| `dispatch_dimensions`、`uavs` | 三个非零维度，乘积至多 2³⁰；UAV 由 `space`、`register`、`byte_length` 标识 |
| `acceleration_structure` | 完整管线模式必需：`space`、`register`、`base_address`（非零且 256 字节对齐）、`byte_length`（非零不回绕）、`geometry_count`、`instance_contribution`、`instance_mask`、`max_candidates`（1 或 2） |
| `shader_table` | 完整管线模式必需：`raygen`（恰一条记录）、`miss_records`、`hit_groups`、`callable_records`，首地址 64 字节对齐、步长 32–4096 的 32 字节倍数、表间不重叠，支持可选 `local_root` 绑定检查 |

- 对不含可达 `TraceRay`/`CallShader` 的单个 `ClosestHit`/`AnyHit`/`Miss`/`Callable` 导出，可使用轻量单导出模式（无需提供 `acceleration_structure` 与 `shader_table`）；全库均支持无条件独立输出 `pass1.rt.abi`。
- SM 6.7+ 的 `[raypayload]` 按字段位精确解码 `caller`、`closesthit`、`miss`、`anyhit` 读写权限（PAQ）：仅来源可写且目标可读的字段可传递已初始化值，返回时丢弃未获准的写入并将 `caller` 无权读取的字段置为未初始化。未识别的标记或保留位返回 UNKNOWN。

### 光线路径与观察点

[路径摘要](../crates/passes/src/frontier/ray.rs)按 [Microsoft DXR 规范](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html)的寻址公式 `instance_contribution + geometry * multiplier + hit` 检查 `pass3.rt.table_index` 与 BV64 `record_address`：

- `pass3.rt.ray_range` 检查有限性与非负有序闭区间，拒绝 NaN、无穷、负值和倒置范围。
- `pass3.rt.recursion_depth` 在进入被调导出前检查深度上界；超过已建模的 8 层展开、动态不可解析目标或超两候选遍历返回 UNKNOWN。
- `IgnoreHit` 保留已写 payload 并恢复上一候选，`AcceptHitAndEndSearch` 提交并终止，未提交候选走 `miss`。多次 `ReportHit` 或未总结的遍历标志拒证。
- `pass3.rt.payload_init` 追踪未初始化值传播；原始 UAV 检查 `uav_address` 与跨派发索引 `uav_conflict`。
- `pass4.rt.outputs` 在相同候选选择下对齐两侧可达路径，比较 UAV 绑定、地址、写入值及返回 payload 位串。SAT 反例需结合实际加速结构复核。

## 后续深循环与同步演进方向

当前尚未完全建模的复杂动态步长循环、跨迭代 Wave 参与集、未总结可写堆历史与跨模块同步，计划沿以下原则逐步演进（始终保持 Fail-Closed）：

1. 为自然循环显式标记入口、回边、早退、嵌套迭代坐标、写集与同步事件，隔离不可归约 SCC。
2. 候选不变式必须在真实位宽下逐条证得初始成立、归纳保持、安全蕴含与退出覆盖，运行轨迹仅用于提议候选。
3. 从内向外构建读写区间、栅栏时代与副作用摘要，双线程乘积检查任意两次动态访存的别名与同步次序；不能证明独立性时禁用切片简化。
4. 每项扩展均附带三求解器独立重放、正负控制回归与明确的超限/未知分列，绝不将超时或部分展开提升为 `PROVEN`。
