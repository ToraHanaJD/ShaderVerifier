# 宿主 Pass 契约接入

着色器反射能给出寄存器、资源类型和步长。分配长度、别名关系、描述符堆代次和光追派发表由宿主提供。若回执为 `UNKNOWN`，先读 `obligations[].detail`，确认缺失的是哪项宿主信息。补齐契约后仍可能发现越界或遇到未覆盖的指令。

| 层级 | 已有证据 | 做法 | 结论适用范围 |
|---|---|---|---|
| Tier 1 离线契约 | 资源创建规则、已知长度下界 | 用反射名或静态 ID 编写具体或符号契约 | 满足这些前提的输入 |
| Tier 2 帧捕获 | RenderDoc 事件或 PIX 归一化导出 | 不改引擎代码，离线转换 JSON | 该次绑定，或明确写出的符号下界 |
| Tier 3 CI 导出 | 每次编译和提交时的宿主元数据 | 只读记录 RDG / RHI 或自研引擎的最终绑定 | 与快照匹配的着色器和 Pass |

## 先反射，再校验和验证

在仓库根目录打开 PowerShell，先运行 `cargo build --locked --release -p shader-verifier`。下面的例子假定当前 Pass 使用 `pass.dxil`。

```powershell
$sv = (Resolve-Path ./target/release/shader-verifier.exe).Path
& $sv doctor --json
& $sv contract-template --dxil pass.dxil --out requirements.json
```

核对 `host_requirements.v1` 的 `artifact_sha256`、`stage`、`required_sections`、`heap_sites` 和 `template`。`static_resources` 是反射清单，模板中的静态槽标明哪些资源需要提供长度。保留原始清单，按下文任选一层生成 `domain.json`。模板里的 `null` 代表待填字段。

```powershell
& $sv validate-contract --contract domain.json --dxil pass.dxil --out validation.json
if ($LASTEXITCODE -ne 0) { throw 'Inspect validation.json' }
& $sv verify-dxil --dxil pass.dxil --contracts domain.json --receipt-out receipt.json
```

校验可重复传 `--contract` 合并多层。省略 `--dxil` 只检查契约和见证。只读 [MCP 服务](../tools/mcp/README.md) 提供同样的 `contract_template` 和 `validate_contract`，后者接受单个路径或路径数组，内联返回 `contract_validation.v1` 和 `exit_code`。

## Tier 1 · 用宿主事实填写契约

以下三份 JSON 可分别保存。数值对应示例着色器，接入项目时要从实际分配和绑定取值。`slot` 是堆索引。`static_resource_id` 取自当前 DXIL 的 `static_resources`，无法从寄存器号单独推导。`resource_name` 必须是唯一反射名，二者同时提供时应解析到同一资源。名称已剥离时只用静态 ID。

### Nanite 类静态 Mesh 读取 · `ms_6_6`

示例读取 `StructuredBuffer<uint2> items` 和 `ByteAddressBuffer data` 各两个元素。`byte_length` 是从分配起点计算的排他上界。检查式为 `base_offset_bytes + 相对偏移 + 访问宽度 <= 上界`。同一分配的不同视图保留相同 `allocation_id`。每个已初始化的缓冲区槽在 `byte_length` 与 `byte_length_symbol` 中选一个。

```json
{
  "schema_version": "domain_contract.v1",
  "contract_set_id": "mesh_inputs",
  "symbols": [{"name": "items_bytes", "ty": "u32"}],
  "contracts": [{"contract_id": "extent_items_bytes", "expression": "items_bytes >= 16"}],
  "vacuity_guard": {"canonical_witness": {"items_bytes": 16}},
  "resource_heap": {
    "generation": 1, "valid_length": 2, "direct_indexing_enabled": false,
    "synchronized": true, "async_replacement": false,
    "slots": [
      {
        "slot": 0, "resource_name": "items", "initialized": true, "view_kind": "SRV",
        "format": "structured", "element_stride": 8, "base_offset_bytes": 0,
        "byte_length_symbol": "items_bytes", "writable": false, "allocation_id": "records"
      },
      {
        "slot": 1, "resource_name": "data", "initialized": true, "view_kind": "SRV",
        "format": "raw", "element_stride": 4, "base_offset_bytes": 0,
        "byte_length": 8, "writable": false, "allocation_id": "words"
      }
    ]
  }
}
```

### UAV 原子写 · `cs_6_6`

四个线程分别对 `RWStructuredBuffer<uint> counter` 的第 0 到 3 项执行 `InterlockedAdd`。此处的 ID 对应 `u0, space0` 的首个 UAV。改用 `RWByteAddressBuffer` 时要按字节计算地址，使用 `raw` 和步长 1 或 4。`ps_6_6` 原子写也要核对输出视图和偏移。

```json
{
  "schema_version": "domain_contract.v1",
  "contract_set_id": "atomic_counter",
  "resource_heap": {
    "generation": 2, "valid_length": 1, "direct_indexing_enabled": false,
    "synchronized": true, "async_replacement": false,
    "slots": [{
      "slot": 0, "static_resource_id": "dx_uav_s0_r0_id0", "resource_name": "counter",
      "initialized": true, "view_kind": "UAV", "format": "structured", "element_stride": 4,
      "base_offset_bytes": 0, "byte_length": 16, "writable": true, "allocation_id": "counts"
    }]
  }
}
```

### 独立 DXR 导出 · `lib_6_6`

例中 `ReadMiss` 只写一个 4 字节载荷，无 UAV。检查 `export_analysis`。没有可达 `TraceRay` / `CallShader` 的单个 Miss、Callable、AnyHit 或 ClosestHit 可使用独立模式。多导出库需明确选择入口。将本例保存为 `miss.json`。

```json
{
  "schema_version": "domain_contract.v1",
  "contract_set_id": "read_miss",
  "raytracing": {
    "max_payload_bytes": 4, "max_attribute_bytes": 0, "max_recursion_depth": 1,
    "dispatch_dimensions": [1, 1, 1], "uavs": []
  }
}
```

```powershell
& $sv validate-contract --contract miss.json --dxil rays.dxil --export ReadMiss
if ($LASTEXITCODE -ne 0) { throw 'Check ReadMiss' }
& $sv verify-dxil --dxil rays.dxil --export ReadMiss --contracts miss.json --receipt-out miss-receipt.json
```

转换器按模块级 `standalone_eligible` 判断。值为 `false` 时必须提供 `acceleration_structure` 和 `shader_table`。参照[完整 DXR 契约](../examples/frontier/raytracing/domain.json)和[对应 HLSL](../examples/frontier/raytracing/pipeline.hlsl)，核对几何计数、实例参数、候选数、四组记录的地址与步长、导出名和局部根绑定。每个 `uavs` 条目都要给出 `space`、`register` 和 `byte_length`。

## Tier 2 · 从同一帧的事件提取

[RenderDoc 导出脚本](../tools/renderdoc_export_pass.py) 需要可导入 `renderdoc` 的 Python 环境。[转换脚本](../tools/capture_to_contract.py) 只用 Python 3.11+ 标准库。下面两条路线任选一条，每步检查退出码，失败后停止使用旧输出。

```powershell
python -B tools/renderdoc_export_pass.py --rdc frame.rdc --event 42 --stage ms --out pass.json
if ($LASTEXITCODE -ne 0) { throw 'Check event and replay support' }
python -B tools/capture_to_contract.py --input pass.json --format renderdoc --requirements requirements.json --out domain.json
```

导出脚本从 D3D12 回放读取所选阶段的静态原始或结构化缓冲区。`--stage` 支持 `cs|ps|vs|ms|as|lib`，实际可用性取决于回放端能否提供阶段反射。脚本沿用反射名和资源 ID，检查视图范围与分配长度。直接索引、别名子分配和 DXR 的派发参数需要另外核实。缺少数据时从宿主补齐，不推断堆布局或光追表。

若在 RenderDoc Python Shell 中操作，先选中事件，按当前工作目录调整相对路径。通过[回放线程接口](https://github.com/baldurk/renderdoc/blob/v1.x/qrenderdoc/Code/Interface/QRDInterface.h)读取[管线状态](https://github.com/baldurk/renderdoc/blob/v1.x/renderdoc/api/replay/pipestate.h)，沿用已打开的捕获。

```python
import renderdoc as rd
import runpy

helper = runpy.run_path("tools/renderdoc_export_pass.py")
capture_from_controller = helper["capture_from_controller"]
write_capture = helper["write_capture"]
event_id = pyrenderdoc.CurEvent()

def export_selected(controller):
    payload = capture_from_controller(controller, rd, event_id, "ms")
    write_capture("pass.json", payload)

pyrenderdoc.Replay().BlockInvoke(export_selected)
```

PIX 路线输入 `pix_pass_capture.v1` JSON。也可用含 `pipeline_resources` 或 `descriptor_heaps` 的无版本归一化对象，原生捕获文件须先导出。下面用 `counter` 的绑定说明格式。

```json
{
  "schema_version": "pix_pass_capture.v1", "pass_name": "count", "event_id": 17,
  "pipeline_resources": [{
    "view_kind": "UAV", "space": 0, "register": 0, "name": "counter",
    "resource_id": "counts", "structure_byte_stride": 4,
    "first_element": 0, "num_elements": 4, "size_in_bytes": 16
  }]
}
```

```powershell
python -B tools/capture_to_contract.py --input pix.json --format auto --requirements requirements.json --symbolic-lengths --contract-set-id count_event_17 --out domain.json
```

- 原始视图用 `is_raw=true` 或 `structure_byte_stride=0`，按 4 字节计算。结构化视图采用正步长。基址为 `first_element × 步长`，须按 4 字节对齐。给出 `num_elements` 时以视图末端（`first_element × 步长 + num_elements × 步长`）作为 `byte_length`，若同时给出 `size_in_bytes` 则额外核对视图未超过底层分配总长；仅给出 `size_in_bytes` 时使用该总长。
- `--symbolic-lengths` 将每个已初始化缓冲区的上界写成 `u32` 符号、下界约束和见证。超过 `4294967295` 时退出 3。单帧观察本身不能证明此下界对其他帧成立。只有宿主能保证静态 SRV 与 UAV 不别名时才开 `--disjoint-static-srv-uav`。
- Bindless 需要同代且同步的 `resource_heap` / `sampler_heap`。RenderDoc 归一化 JSON 将堆放在顶层，PIX 放在 `descriptor_heaps`。按[资源堆示例](../examples/sm66/heap4.json)中的 `resource_heap` 对象填写，保留 `generation`、`valid_length`、`direct_indexing_enabled`、`slots`，设置 `synchronized=true`、`async_replacement=false`。保留真实索引和未初始化槽。采样器为 `Sampler`、只读、长度为 0 或省略。动态索引仍需验证所有可达槽位。
- 静态槽可顺序编号。与直接索引混用时，在 `static_buffers` 中提供实际 `slot` 并避免重复占位。若 PIX 只给出寄存器，在 `descriptor_heaps.resource_heap.slots` 中用真实索引和静态选择字段描述混合绑定。无名称且未提供 `--requirements` 时只保留匿名视图，无法满足静态绑定要求。用匹配的反射清单重新转换。
- 堆信息完整也可能出现 `UNKNOWN`。例如 `dx.op.sampleLevel.f32` 的采样范围或写入历史无法建模时，应保留覆盖范围诊断。

## Tier 3 · CI 中只读导出

以下是 C++ 伪代码。观察点和辅助函数由项目实现，接口随引擎分支调整。用构建选项和运行开关同时限制采集，Shipping 编译时移除。只复制已确定的元数据，不读回缓冲区内容、不插入屏障、不延长瞬态资源寿命。

**UE 5.x** 在 `FRDGBuilder` 执行已确定瞬态分配的 `FRDGPass` 时关联 Pass 和着色器，在录制 RHI 命令、最终视图可见时取值。避免在建图阶段把逻辑资源尺寸当作最终分配。

```cpp
#if WITH_CI_PASS_DUMP && !UE_BUILD_SHIPPING
void ObservePass(const FRDGBuilder& Graph, const FRDGPass& Pass,
                 const FBoundViewSnapshot& Bound) {
    if (!IsCiDumpEnabled()) return;
    auto key = CopyPassKey(Graph, Pass, Bound.ShaderHash, Bound.Permutation);
    auto data = CopyFinalBindings(Bound);  // Copy values while transient storage is live.
    QueueCapture(key, MoveTemp(data));
}
#endif
```

**自研 C++ 引擎** 在 draw / dispatch 提交点读取根绑定和分配器记录。别名视图共享分配标识，子分配的偏移统一到同一坐标系。堆代次变化或字段不全时报告缺项。

```cpp
#if defined(CI_PASS_DUMP) && CI_PASS_DUMP && !SHIPPING_BUILD
void ObserveSubmission(const Pass& pass, const CommandState& state) {
    if (!CiDumpEnabled()) return;
    auto snapshot = CopyViewsAndHeapGeneration(state);
    if (state.IsDispatchRays()) CopyRayDispatch(state, snapshot);
    if (!snapshot.Complete()) return ReportMissingFields(pass, snapshot);
    QueueCapture(CopyShaderKey(pass), std::move(snapshot));
}
#endif
```

异步写出 `renderdoc_pass_capture.v1` 或完整 `domain_contract.v1`，与 shader dump 并存。在单独的清单里保存帧号、事件、Pass、阶段、排列、导出名和 DXIL 哈希。禁止向捕获 JSON 添加自定义字段。按相同契约适用范围拆分批次。

```powershell
& $sv verify-ue-dump --dump-dir ./dump/pass --dxc-only --contract domain.json --out-dir ./results/pass --summary-out ./results/pass.json
```

### CI 检查清单

- [ ] 比较 `artifact_sha256`、`validated_input_sha256` 和回执中的 `dxil_sha256`，核对实际入口和每个 `resolved_bindings` 条目。
- [ ] 不编造长度，不关闭非空性检查。符号域应有 `vacuity_checked=true` 和 `vacuity_sat=true`。检查堆代次、同步、别名和 DXR 记录布局。
- [ ] 转换退出 0 表示已生成 JSON。校验退出 0 表示输入一致，2 表示缺少必需节，3 表示输入或校验错误。两者均不能替代访问验证。
- [ ] 验证退出 0 时区分 `PROVEN` 与 `CONDITIONAL_PROVEN` 并保存前提。1 保留违例和反例。2 保留 `UNKNOWN` 或超时原因。3 排查输入与执行环境。批次逐项检查回执。
- [ ] 归档同一输入的清单、契约、校验报告和回执。确认 Shipping 构建中没有导出钩子。

另见[集成技能](../skills/host-pass-contract-integration/SKILL.md)、[快速上手](QUICKSTART.md)和 [CI 接入](CI_INTEGRATION.md)。
