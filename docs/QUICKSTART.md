# 五分钟上手 shader-verifier 0.1.0

以下命令使用 Windows x64 和 PowerShell。先安装 Rust 工具链和 Z3。第一个 WGSL 示例无需游戏编辑器、GPU 或图形 SDK。需要验证 DXIL 时，再准备 Windows SDK 和外部校验器。

## 从源码构建并检查环境

在仓库根目录打开 PowerShell。首次构建会下载并编译依赖。后续示例沿用同一个会话中的 `$sv`。

```powershell
cargo build --locked --release -p shader-verifier
$sv = (Resolve-Path ./target/release/shader-verifier.exe).Path
& $sv --version
& $sv doctor
$envReport = & $sv doctor --json | ConvertFrom-Json
$envReport.tools.z3
& $sv list-engines
```

期望版本为 `shader-verifier 0.1.0`。`doctor.v1` 的 `ready` 表示核心 Z3 探测与配置解析成功。可选工具独立显示 `ready`、`path`、`version`、`mode` 和排查提示 `hint`。缺失 Z3 或指定的 profile 无效时退出 3。若已安装 Z3 但无法发现，将 `$env:SV_Z3_BIN` 指向其可执行文件。也可用 Python 3.11+ 建立本地工具环境，再重复诊断。

```powershell
python -m venv .venv
& ./.venv/Scripts/python.exe -m pip install z3-solver bitwuzla cvc5
$env:SV_PYTHON_BIN = (Resolve-Path ./.venv/Scripts/python.exe).Path
$env:SV_Z3_BIN = (Resolve-Path ./.venv/bin/z3.exe).Path
& $sv doctor --json
```

仓库包含配置、契约、适配器、MCP 服务和样例。外部求解器、DXC、Java/TLC、显卡驱动及平台 SDK 由主机提供。`doctor` 不编译 helper，没有可用 helper 时单独列出 Windows 显示驱动。`tools.d3d12.ready` 与 `tools.vulkan.ready` 仅在已有对应硬件 helper 探测成功时为真（Vulkan 路径无需安装 Vulkan SDK，直接动态加载系统驱动库）。

## 验证 WGSL 并读回执

```powershell
New-Item -ItemType Directory -Force sv-results | Out-Null
& $sv verify-wgsl --wgsl examples/wgsl/safe.wgsl --entry exchange --receipt-out sv-results/safe.json --export-smt-dir sv-results/queries
$LASTEXITCODE
& $sv verify-wgsl --wgsl examples/wgsl/oob.wgsl --receipt-out sv-results/oob.json
$LASTEXITCODE
$r = Get-Content -Raw sv-results/oob.json | ConvertFrom-Json
$r.verdict
$r.obligations | Where-Object verdict -eq VIOLATION | Select-Object check_id,detail,counterexample
```

第一条验证应退出 0，回执为 `PROVEN`。第二条故意访问越界，应退出 1，并显示 `VIOLATION`。实际项目中，`CONDITIONAL_PROVEN` 同样可退出 0，需要核实宿主假设。退出 2 时查看 `UNKNOWN`、超时、工具失败和未配对项。输入错误应先看标准错误流，CLI 参数解析失败也可能退出 2。

当 Pass 4 回执出现 `pass4.preflight.arithmetic` 时，请分别对两侧运行 `--passes pass3` 定位具体的算术定义域问题。

## UE 5.x 转储与跨版本对拍

把 `$env:UE_ROOT` 设置为包含 `Engine/Shaders` 的安装目录，`$env:UE_DUMP` 设置为对应工程的 `Saved/ShaderDebugInfo/PCD3D_SM6`。先选一个已知目录，输出放在转储之外。跨版本对拍时将 `UE_OLD_ROOT` 和 `UE_OLD_DUMP` 换成旧版路径。

```powershell
& $sv verify-ue-dump --engine-root $env:UE_ROOT --dump-dir $env:UE_DUMP --dxc-only --filter '*BasePassPixelShader.usf' --max-jobs 1 --dedup auto --out-dir sv-results/ue
& $sv compare-ue-dumps --old-engine-root $env:UE_OLD_ROOT --new-engine-root $env:UE_ROOT --old-dump $env:UE_OLD_DUMP --new-dump $env:UE_DUMP --dxc-only --filter '*BasePassPixelShader.usf' --cbv-mode reflected --max-jobs 2 --job-timeout-ms 60000 --out-dir sv-results/pair
```

自定义 UE 工程可以用 profile 描述虚拟挂载、附加头文件和宏。下面的样例同时叠加两层宿主域。已有二进制时用 `shader_dump.v1` 清单作为 `--dump-dir`，省略 `--dxc-only`。

```powershell
$custom = 'examples/ue/custom'
& $sv verify-ue-dump --dump-dir "$custom/dump" --profile "$custom/profile.json" --contract "$custom/RenderWidth.json" --contract "$custom/ExposureScale.json" --out-dir sv-results/custom
```

### UE 前沿切片（Mesh / DXR / Bindless）

`$env:UE_FRONTIER` 指向启用了前沿特性的 `PCD3D_SM6` 转储目录。工具只读取批处理文本。过滤器支持相对路径和逻辑名，`*` 可跨目录。不要把 `OutputHash.txt` 或源码中出现的堆名当成最终指令的证据。

```powershell
$common = @('--dump-dir', $env:UE_FRONTIER, '--engine-root', $env:UE_ROOT, '--dxc-only', '--dedup', 'auto', '--job-timeout-ms', '60000')
& $sv verify-ue-dump @common --filter '*HWRasterizeMS*/NaniteRasterizer.usf' --max-jobs 1 --out-dir sv-results/mesh
& $sv verify-ue-dump @common --filter '*RayTracingMaterialHitShaders.usf' --export MaterialCHS --max-jobs 1 --out-dir sv-results/dxr
& $sv verify-ue-dump @common --filter '*RasterizeBricks.usf' --max-jobs 1 --out-dir sv-results/heap --export-smt-dir sv-results/heap-smt
$job = (Get-Content -Raw sv-results/heap/summary.json | ConvertFrom-Json).jobs[0]
& $sv contract-template --dxil $job.artifact.path --out sv-results/heap-requirements.json
& ($envReport.tools.dxc.path) -dumpbin $job.artifact.path | Select-String 'call .*@dx.op.(createHandleFromHeap|annotateHandle)'
```

缺少宿主快照时，这三类检查都可能返回 UNKNOWN。查看回执的 `inputs.extra_artifacts`，核对 `validated_input_sha256` 与 `dxil_sha256`，再检查 `dxil_frontier`、`dxr_export`、`host_requirements` 和各项 `detail`。例如，网格着色器可以独立证得 `pass1.mesh.group_size`，后续堆读取仍可能缺少同步快照。光追检查需要 Shader Table 与加速结构契约。用 `contract-template` 导出骨架与缺失项清单，未填完的骨架传给 `--contracts` 会退出 3。

可用[前沿控制套件](../examples/frontier/check.py)和[SM 6.6 控制套件](../examples/sm66/check.py)单独验证已支持的语义。

## Godot 4、Three.js、Unity 与 CI

```powershell
& $sv verify-engine --engine godot --dump-dir examples/godot/project --filter compute/reduce --out-dir sv-results/godot --sarif-out sv-results/godot/findings.sarif --md-out sv-results/godot/findings.md
& $sv verify-engine --engine threejs --dump-dir examples/threejs/project --filter 'resolve-a*' --out-dir sv-results/three
& $sv verify-engine --engine unity --dump-dir examples/unity/project --filter '*HDRPResolve*' --out-dir sv-results/unity
```

Godot 计算 GLSL 和 Three.js WGSL 经过 naga。Unity 支持静态可提取的代码块，适配器为 Experimental。CI 先运行 `cargo fmt --all -- --check`，构建后执行 `doctor --json`。保存批次退出码、`summary.json`、回执、Markdown 与 SARIF 2.1.0，在上传报告后仍需要传递失败状态。详见 [CI 集成](CI_INTEGRATION.md)。

## 管线契约、变体可达性、渲染协议与反例硬件复现

```powershell
# 1. 能力声明 + PSO 渲染边界 + 着色器联合检查
& $sv verify-pipeline --capabilities examples/pipeline/threejs_webgpu.capabilities.json --pipeline-state examples/pipeline/pipeline_state.json --wgsl examples/wgsl/fragment.wgsl --entry shade --receipt-out sv-results/pipeline.json --sarif-out sv-results/pipeline.sarif

# 2. 零侵入采集工程契约（Godot 4 / UE 5.x / Three.js 均内置提取器）并做变体全图可达性校验
python -B engines/godot/tools/godot_extract.py --project-dir examples/godot/project --emit-capabilities sv-results/godot.capabilities.json --emit-variants sv-results/godot.variants.json
& $sv verify-variants --space examples/variants/space.json --manifest examples/variants/complete.json --receipt-out sv-results/variants.json --sarif-out sv-results/variants.sarif

# 3. 列出 5 套通用协议和 5 套 UE5 模板，运行不同类型的检查
& $sv list-protocol-templates
& $sv protocol --template ue_rdg_texture_extraction --mode explicit --receipt-out sv-results/rdg.json
& $sv protocol --template ue_mesh_draw_commands --mode bmc --bmc-depth 10 --receipt-out sv-results/mesh.json
& $sv protocol --template render_graph_aliasing_barrier --mode induction --receipt-out sv-results/proto-rg.json --sarif-out sv-results/proto-rg.sarif --md-out sv-results/proto-rg.md
& $sv protocol --template async_queue_timeline_semaphore --mode liveness --receipt-out sv-results/proto-tl.json

# 4. 将 Pass 4 SMT 反例直接物化为具体输入并在任意本机硬件 GPU（D3D11/D3D12 或零 SDK Vulkan Compute）双哨兵复现（可加 --dry-run 仅生成输入）
& $sv repro-readback --mode vulkan-compute --receipt sv-results/spv-diff-violation.json --old-shader old.spv --new-shader new.spv --out-dir sv-results/repro --dry-run
```

## MCP

```powershell
python -I -B tools/mcp/shader_verifier_mcp.py --output-root target/mcp
```

客户端完成 `initialize` 与 `notifications/initialized` 后，先用 `shader_verifier_doctor` 获取诊断，再调用 `verify_wgsl`、`verify_pipeline`、`verify_variants`、`verify_protocol` 或只读 `contract_template` / `validate_contract` / `list_protocol_templates`。外部转储与引擎根需在启动时分别加入 `--read-root`。宿主资源快照见[契约接入指南](HOST_CONTRACT_INTEGRATION.md)。12 项工具、协议示例和路径边界见 [MCP 指南](../tools/mcp/README.md)。

[UE5 渲染协议](UE_PROTOCOLS.md)列出参数、故障样例和适用范围。网格绘制序列只支持有限检查。
