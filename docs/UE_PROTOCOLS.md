# UE5 渲染协议验证

这五个独立的示例以 Epic 公开文档为依据，用协议 IR 和 TLA+ 分别描述同一组可观察行为。它们适合在接口接入前检查调用顺序、引用寿命和错误处理。验证对象是下文列明的抽象模型，结论不覆盖未建模的 UE 源码、项目插件、驱动或实际 GPU 执行。无需安装 UE。

## 先试一个正确模型和一个反例

在仓库根目录打开 PowerShell，先运行 `cargo build --locked --release -p shader-verifier`。最后一条命令故意违反协议，预期退出码为 1。

```powershell
$sv = (Resolve-Path ./target/release/shader-verifier.exe).Path
& $sv list-protocol-templates --json
& $sv protocol --template ue_rdg_texture_extraction --mode explicit --receipt-out target/rdg.json
& $sv protocol --model protocols/controls/UERDGTextureExtraction_EarlyPublication.json --mode explicit --receipt-out target/early.json --md-out target/early.md
```

打开 `target/early.md`。反例在 `CreateTexture`、`QueueTextureExtraction` 后违反 `NoEarlyPooledResult`。此时图还没有执行，调用方不应拿到池化纹理。

## 选择模板

| CLI / MCP 模板 | 默认参数 | 不同状态 | 带标签的边 | 最大深度 |
|---|---|---:|---:|---:|
| [`ue_mesh_draw_commands`](../protocols/templates/UEMeshDrawCommands.json) | InstanceLimit=3，DrawCount=5 | 630 | 1,590 | 16 |
| [`ue_pso_precache`](../protocols/templates/UEPSOPrecache.json) | MaxMaterials=4 | 35 | 59 | 10 |
| [`ue_rdg_texture_extraction`](../protocols/templates/UERDGTextureExtraction.json) | MaxGraphs=5 | 23 | 26 | 11 |
| [`ue_render_resource_fence`](../protocols/templates/UERenderResourceFence.json) | NumResources=3，MaxFences=3 | 1,726 | 4,281 | 29 |
| [`ue_texture_readback`](../protocols/templates/UETextureReadback.json) | NumReadbacks=2，Height=3 | 169 | 364 | 15 |

数据取自默认参数、关闭对称约简的 Rust BFS 与 Java TLC 对照。深度按初始状态为第 1 层计算，报告中的动作从第 1 步开始。TLC 活性结果依赖各模块的弱公平性假设。TLC 只在这些有限参数下核对状态、边和时序属性。两份模型一致不能证明它们完整刻画了某一版本的引擎。

### 网格绘制命令与统一缓冲区

[Mesh Drawing Pipeline](https://dev.epicgames.com/documentation/unreal-engine/mesh-drawing-pipeline-in-unreal-engine) 说明了 `FMeshDrawCommand` 引用资源时的生命周期要求，以及动态实例化对着色器绑定一致性的要求。

[示例](../protocols/tla/UEMeshDrawCommands.tla)固定一个 Pass 的管线与顶点工厂，输入已排好可见顺序。绑定 ID 表示具有相同着色器绑定的一类命令。只要未提交的实例或已提交的引用仍在使用统一缓冲区，调用方就不能重建它。重建时要使对应缓存失效。模型还检查每个图元只进入一次绘制流，顺序保持。实例上限和引用按序退役是示例的建模选择，不代表 UE 的固定批量或 GPU 实际完成顺序。

- [提前重建](../protocols/controls/UEMeshDrawCommands_StaleUniform.json)触发 `BoundUniformStillCached`。
- [合并不匹配的绑定](../protocols/controls/UEMeshDrawCommands_MixedBindings.json)触发 `IdenticalBindings`。

这里有两条有界序列，只提供有限检查。请求 `induction` 会报告不支持该编码。可用两个可达见证检查 16 个实例合批后还剩 1 个实例的边界。

```powershell
& $sv protocol --template ue_mesh_draw_commands --mode bmc --bmc-depth 20 --const InstanceLimit=16 --const DrawCount=17 --witness full_instance_run --witness final_partial_run --timeout-ms 120000 --receipt-out target/instances.json
```

### PSO 预缓存与场景代理

[PSO Precaching](https://dev.epicgames.com/documentation/en-us/unreal-engine/pso-precaching-for-unreal-engine)提供等待编译后创建代理、回退材质等策略。[示例](../protocols/tla/UEPSOPrecache.tla)选择等待策略，假设组件必须具备 Base Pass 与 Depth Pass 的 PSO。每次更换材质都会分配新的标识。单个异步请求可能晚于材质切换完成，过期结果不能写入当前代。模型假定最后一次请求的两个编译均能完成，未覆盖编译失败、回退材质或实际着色器缓存命中率。

- [仅等 Base Pass](../protocols/controls/UEPSOPrecache_PartialProxy.json)和[接受旧请求](../protocols/controls/UEPSOPrecache_StaleCompletion.json)均产生可达反例。
- [弱不变量](../protocols/controls/UEPSOPrecache_WeakInvariant.json)仅移除就绪条件与当前材质之间的归纳依据，有限探索仍通过。归纳模式给出 `INDUCTION_FAILED / UNKNOWN`，不能据此认定运行中出现错误。

### RDG 纹理跨图传递

[Render Dependency Graph](https://dev.epicgames.com/documentation/en-us/unreal-engine/render-dependency-graph-in-unreal-engine)区分图内纹理、提取的池化资源和重新注册获得的图内句柄。[示例](../protocols/tla/UERDGTextureExtraction.tla)假设提取结果的存储位置在执行期间持续有效。生产图执行完才发布池化对象，消费图必须用 `RegisterExternalTexture` 获取自己的句柄。图序号标识句柄的作用域。模型包含不提取的执行路径，未建模上传、别名屏障及并行队列的实际调度。

- [提前发布](../protocols/controls/UERDGTextureExtraction_EarlyPublication.json)和[直接复用旧句柄](../protocols/controls/UERDGTextureExtraction_ReusedHandle.json)分别检查结果发布时间及句柄归属。

### 渲染线程释放围栏

[Threaded Rendering](https://dev.epicgames.com/documentation/unreal-engine/threaded-rendering-in-unreal-engine)介绍了 `BeginInitResource`、`BeginReleaseResource` 与 `FRenderCommandFence` 的协作方式。[示例](../protocols/tla/UERenderResourceFence.tla)只模拟一条有序的渲染命令管道，检查游戏线程回收 CPU 对象的时机。渲染线程越过标记和游戏线程观察到完成是两个动作。此处的围栏不保证 GPU 已完成所有访问。

多个释放请求可共用一个标记。最后一个标记等待已启动的资源进入释放流程，避免有限工作负载耗尽标记。弱公平性要求已开始的初始化、释放、轮询与销毁最终推进。C3 检查独占的 CPU 所有权、单资源动作的影响范围，以及全局动作对其他资源的影响。

- [提前销毁](../protocols/controls/UERenderResourceFence_EarlyFinish.json)产生从初态可达的反例。
- [漏记标记](../protocols/controls/UERenderResourceFence_MissingTicket.json)和[未清除渲染引用](../protocols/controls/UERenderResourceFence_DanglingReference.json)分别挑战 `BeginFence` 和 `PassRenderFence` 的全局证明。
- [只给第二个资源开例外](../protocols/controls/UERenderResourceFence_AsymmetricFinish.json)或[跳过第二个资源的安全检查](../protocols/controls/UERenderResourceFence_AsymmetricSafety.json)时，全排列约简应拒绝应用。

### GPU 纹理回读

[FRHIGPUMemoryReadback](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/RHI/FRHIGPUMemoryReadback?application_version=5.8)说明 `IsReady` 的判定和 `Unlock` 的作用。[FRHIGPUTextureReadback](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/RHI/FRHIGPUTextureReadback?application_version=5.8)给出以像素为单位的行距。[示例](../protocols/tla/UETextureReadback.tla)模拟成功的拷贝与映射。读取宽度为两个像素，行距可能为两个或三个像素。第一行不需要偏移，后续行必须使用返回的行距。示例假设单 GPU 和固定像素格式，不验证返回数据内容、设备丢失或映射失败。

- [提前映射](../protocols/controls/UETextureReadback_PrematureLock.json)、[误用紧密行距](../protocols/controls/UETextureReadback_TightStride.json)、[未读完就解锁](../protocols/controls/UETextureReadback_EarlyUnlock.json)均应产生可达反例。
- [三槽轮转](../protocols/controls/UETextureReadback_CyclicAllocation.json)是额外的分配策略。它仅允许循环置换，任意对调两个槽会破坏后继关系。

## 如何重放

```powershell
& $sv protocol --template ue_render_resource_fence --mode c3 --timeout-ms 60000 --receipt-out target/fence.json
& $sv protocol --template ue_texture_readback --mode liveness --const Height=4 --receipt-out target/readback.json
& $sv protocol --template ue_pso_precache --mode induction --receipt-out target/pso.json
python -B examples/protocols/check.py --exe $sv --require-tlc --out-dir target/protocols-ue
```

[协议套件](../examples/protocols/README.md)同时检查通用和 UE 模板。每个模板用默认参数和一组非默认参数核对有限状态图与前 10 步的安全性。除网格绘制外，其余四个 UE 模板还检查声明的符号参数范围内的归纳不变量。模型中的参数上限、动作守卫和公平性都属于结论前提。修改实际调用顺序后，应按新的宿主行为调整模型和参数，再重新验证。
