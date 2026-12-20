# Unreal Engine 5.x 离线转储

[UE5 渲染协议验证](../../docs/UE_PROTOCOLS.md)可以独立运行。五个模板演示 UE 资源和命令的使用约束，直接读取 Shader 转储不会自动推断宿主调用顺序。

`shader-verifier 0.1.0` 可直接验证已有的 `Saved/ShaderDebugInfo`，支持传入 `--capabilities` / `--pipeline-state` 开展 RHI 能力与 PSO 边界联合校验、使用 `verify-variants --engine ue --dump-dir <dir>` 校验变体清单全图可达性，并通过 `contract-template`（含 DXIL `STAT` 反射名恢复）、`validate-contract`、`tools/capture_to_contract.py` 与[宿主 Pass 契约接入](../../docs/HOST_CONTRACT_INTEGRATION.md)完成静态缓冲符号长度、RenderDoc/PIX 抓帧和 CI RDG/RHI 契约闭环。制作新转储时，在自己的工程中打开 `r.DumpShaderDebugInfo=1`，重新编译目标 Shader。可选的 Python 工具负责提取与生成清单。先运行 `shader-verifier doctor --json`，确认 `z3`、`dxc` 与 `dxil_dll` 均已就绪。

## 提取目标平台和变体契约

```powershell
python -B engines/ue/tools/ue_dump_extract.py --dump-dir captures/ShaderDebugInfo --platform PCD3D_SM6 --engine-ini Config/DefaultEngine.ini --emit-capabilities captures/ue/capabilities.json --emit-variants captures/ue/variant_manifest.json --axes platform stage shader_model shader_type
& $sv verify-variants --space contracts/project_space.json --manifest captures/ue/variant_manifest.json --receipt-out captures/ue/coverage.json
```

`--dump-dir` 也可指向已索引的 `manifest.json`。加上 `--out-dir` 时仍会导出可独立使用的转储。单独生成能力契约只需 `--platform` 和 `--emit-capabilities`。`--axes` 选择与宿主变体空间一致的轴，未提供时保留可提取的条目字段、显式标签和 DXC 定义。缺失的轴留给验证器报告，冲突值会中止提取。

平台决定后端和着色器模型。SM6 目标声明 Wave 操作。未设置的项目开关不会自动启用。通用配置无法表达仅限光追的堆支持，`BindlessConfiguration=RayTracingOnly` 的两个堆标志默认留空。明确验证启用光追的 SM6 库时可加 `--raytracing-only`，生成只含 `lib` 阶段的配置。项目设置无法证明实际设备的内存、格式或波大小限制。

Windows 下，扫描器使用扩展路径读取深层转储。DXC 输入、产物或包装文件路径达到 220 字符，或包含需要暂存的字符时，适配器在系统临时目录中以短文件名编译、反射并对齐调试行号，随后复制产物到任务目录并清理临时文件。源路径、相对逻辑名和虚拟 `#line` 映射保留原值。

## 导出、验证和比较转储

```powershell
$old = 'captures/old/Saved/ShaderDebugInfo'
$new = 'captures/new/Saved/ShaderDebugInfo'
python -B engines/ue/tools/ue_dump_extract.py --dump-dir $new --out-dir captures/indexed
& $sv verify-ue-dump --dump-dir captures/indexed --out-dir sv-results/ue --sarif-out sv-results/ue.sarif --md-out sv-results/ue.md
& $sv compare-ue-dumps --old-dump $old --new-dump $new --out-dir sv-results/ue-diff --sarif-out sv-results/ue-diff.sarif --md-out sv-results/ue-diff.md
```

- `PCD3D_SM6` 目录可混放 DXIL 与 `.usf`。同名二进制优先，伴随命令仅用于提取参数。SM5 可输入 DXBC，Vulkan 可提供 SPIR-V。
- 启用 Substrate 的源码可以使用 `#define SUBSTRATE_ENABLED 1` 或伴随 DXC 参数 `-DSUBSTRATE_ENABLED=1`。通过 `--engine-root` 指定含 `Engine/Shaders` 的根目录，可将 `/Engine/Private/Substrate/` 解析到真实 Shader 目录。项目私有依赖需随转储提供。
- `SF_WEBGPU` 与 `WEBGPU` 目录中的 WGSL 自动选择 naga。多入口模块按入口和阶段展开。混合目录可同时包含 DXIL 与 WGSL，配对仍要求后端兼容。
- [UE View 契约](contracts/ue_view_uniforms_domain.json)要求两个尺寸向量均有限，xy 在 [1, 65536] 内，zw 在 [0.00001, 1] 内。验证器不会凭槽位猜测未反射的布局。默认未认证的宿主前提产生条件证明。通过重复的 `--contract` 叠加项目契约，配置见 [ue5-default](../../profiles/ue5-default.json)。
- 有可用的指令映射时，报告使用源文件和行号。没有指令坐标的 DXIL 保留文件级位置。对于未配对、未支持、超时等情况，CI 应检查退出码及 `summary.json`，不要只统计 SARIF 错误。

如果外部校验器提示 DXIL 元数据版本过高，请先核对编译器和 SDK 校验器版本。例如 DXC 1.10 配合 1.9 校验器时，可显式传入 `-validator-version 1.9`：

```powershell
$dxc = Join-Path $env:LOCALAPPDATA 'shader-verifier/tools/dxc/bin/x64/dxc.exe'
& $dxc -validator-version 1.9 -E MainPS -T ps_6_0 -Fo SurfacePS.dxil SurfacePS.usf
```

## 前沿阶段（Mesh / Amplification / DXR / Bindless）

UE 5.x 的 `lib_6_6` 使用 `-exports MaterialCHS;MaterialAHS` 等导出列表。仅接受以 ASCII 字母或下划线开头、后接字母数字或下划线的标识符。分号之间不得留空，禁止重复、路径、重命名及注入字符。摘要的 `entry.exports` 保留全表，`entry_point` 取第一项供发现和配对。用 `--export` 显式选取一个导出。`lib_6_8` 中的 `-E` 仅保留为元数据，库编译不传 `-E`。

`--filter` 可以在读取 UE 源码前按相对路径筛选，避免无关目标和调试副本干扰。`$ue` 指向 UE 安装根，`$dump` 指向目标工程的 `Saved/ShaderDebugInfo/PCD3D_SM6`。

```powershell
& $sv verify-ue-dump --dump-dir $dump --engine-root $ue --dxc-only --filter '*HWRasterizeMS*/NaniteRasterizer.usf' --out-dir sv-results/mesh --sarif-out sv-results/mesh/findings.sarif --md-out sv-results/mesh/findings.md --export-smt-dir sv-results/mesh/smt
& $sv verify-ue-dump --dump-dir $dump --engine-root $ue --dxc-only --filter '*RayTracingMaterialHitShaders.usf' --max-jobs 1 --export MaterialCHS --out-dir sv-results/hit
& $sv contract-template --dxil sv-results/hit/<artifact>.dxil --out sv-results/hit-requirements.json
```

离线转储的 `CompileDXC.bat` 只作文本解析。Mesh 和 Amplification 接受 `-T ms_6_5` 至 `ms_6_9`、`-T as_6_5` 至 `as_6_9` 与合法的 `-E` 标识符。库接受 `-T lib_6_3` 至 `lib_6_9`，DXC 按多导出库编译，入口由 Shader Table 指定。命令中的校验禁用选项不会被转发。引擎默认的光栅 View 契约不附加到这三种阶段，显式 `--contract` 保持原样。示例中的输出位置应独立于只读转储。

```powershell
$sv = (Resolve-Path ./target/release/shader-verifier.exe).Path
$rt = 'examples/frontier/raytracing/domain.json'
& $sv verify-engine --engine ue --dump-dir $dump --engine-root $ue --dxc-only --contract $rt --out-dir target/ue-frontier
& $sv compare-engine --engine ue --old-dump $old --new-dump $new --engine-root $ue --dxc-only --contract $rt --out-dir target/ue-pair
```

示例快照只适用于对应的[示例库](../../examples/frontier/raytracing/pipeline.hlsl)。实际项目需按宿主的着色器记录地址、步长、局部根描述符、实例贡献、几何数量、候选上限和资源范围填写。单独检查导出时用 `verify-dxil --dxil <库> --export <名字> --contracts <快照>`。核对 `dxil_validator_status`，双侧还需核对 `compare_dxil_validator_status`。宿主缺失、未总结的内存历史、无法配对的射线或复杂求交均拒证。Mesh 比较由动态计数限制槽位。DXR 按相同域、Shader Table 和允许的候选次序比较输出。见[建模边界](../../docs/FRONTIER_STAGES_RFC.md#frontier-stages)。

## 批量扫库、回执解读与跨版本对拍

以下命令在仓库根执行，将占位符替换为实际引擎和工程目录，输出目录与输入工程保持分离：

```powershell
$sv = (Resolve-Path ./target/release/shader-verifier.exe).Path
$ueOld = '<UE_OLD_INSTALL_ROOT>'
$ueNew = '<UE_NEW_INSTALL_ROOT>'
$dumpOld = '<UE_OLD_PROJECT>/Saved/ShaderDebugInfo/PCD3D_SM6'
$dumpNew = '<UE_NEW_PROJECT>/Saved/ShaderDebugInfo/PCD3D_SM6'

& $sv verify-ue-dump --dump-dir $dumpNew --engine-root $ueNew --dxc-only --dedup auto --jobs 4 --job-timeout-ms 15000 --out-dir sv-results/full/jobs --summary-out sv-results/full/summary.json --md-out sv-results/full/findings.md --sarif-out sv-results/full/findings.sarif --export-smt-dir sv-results/full/queries

foreach ($mode in 'raw','reflected') {
    $dest = "sv-results/compare-$mode"
    & $sv compare-ue-dumps --old-dump $dumpOld --new-dump $dumpNew --old-engine-root $ueOld --new-engine-root $ueNew --cbv-mode $mode --nan-rule canonical_equal --inf-rule exact_sign --dxc-only --dedup auto --jobs 4 --job-timeout-ms 15000 --out-dir "$dest/jobs" --summary-out "$dest/summary.json" --md-out "$dest/findings.md" --sarif-out "$dest/findings.sarif" --export-smt-dir "$dest/queries"
}
```

分析批量扫库回执时，先剔除 `dedup_of` 别名，再按 `entry_id` 对齐任务。缺项、单次求解超时、模型 `UNKNOWN` 和有反例的 `VIOLATION` 应分别计数。

| 观察对象 | 回执读法 |
|---|---|
| 有界计数循环 | `inputs.extra_artifacts.finite_loop_bounds` 列出每个已获证明的 Core SSA 循环头上界。只读、单调、无回绕且满足退出约束时，可在 O(1) 符号摘要中检查任意迭代；同模块的其他循环、域错误或读历史缺口仍可能阻断整项证明。 |
| Wave / Subgroup 与 Quad | 32/64 lane 的结构化分支、重汇合、PS `discard` 与 2×2 Quad 均按实际参与集建模。`pass3.wave.read_lane_at` / `quad_read` 的反例需结合目标 lane 与路径复核。 |
| SM 6.6 动态堆 | 直接索引需要宿主提供同时刻、同步完成的只读快照。对单库使用 `--contract path/to/snapshot.json`，直接验证 DXIL 时使用 `--contracts`。检查 `pass2.bindless.uniform_index` 和 `pass3.bindless.*`。槽号、分配 ID 和底层字节偏移分别记录。异步换堆、未总结可写历史或未建模采样足迹拒证。 |

使用[双槽](../../examples/sm66/heap2.json)和[四槽](../../examples/sm66/heap4.json)学习契约布局。实际 UE 材质需自行捕获代次、分配与有效字节范围，不能套用样本数值。跨版验证使用 `heap_mapping` 显式关联槽位，`--cbv-mode reflected` 只对齐常量字段。详见[证明范围](../../docs/FRONTIER_STAGES_RFC.md)和 [SM 6.6 回归](../../examples/sm66/check.py)。

### 编译解析、反射对齐与离线 Cook 细节

- `compare-engine --engine ue` 使用相同参数。两侧未指定的根分别回退到 `--engine-root`。显式工具路径优先。只装有 DLL 的 ShaderConductor 目录不能提供 DXC，自动探测时使用与外部校验器配套的可执行文件。回执保留两侧路径和 DLL 摘要。
- `raw` 按物理输入比较。UE DXIL 的 `reflected` 使用独立的右侧 CBV 命名空间，仅提取 DXC 明确列出、单描述符、四字节对齐且不跨寄存器的 `float`、`uint`、`int` 和同型同维向量分量（允许同名、偏移为零的一层非数组包装），对两侧名称、缓冲区、类型、维度唯一匹配的常量寄存器读建立等式。矩阵、数组、动态下标、歧义和未反射字段不隐式共享。输入或输出签名变化时拒绝自动对齐。回执的 `inputs.extra_artifacts.reflected_cbv` 记录候选映射、`symbolic_equations` 与 `unused_reflected_pairs`。
- `CompileDXC.bat` 只作为文本读入。`--dxc-only` 将目录扫描限定为有 `CompileDXC.bat` 且具备明确目标和入口的源码（DXR 库只需明确目标）。白名单解析 `-T`、`-E`、`-exports`、`-HV`、`-Zpr`、`-Zpc`、`-auto-binding-space`、`-enable-16bit-types`、`-Od`、`-O0` 至 `-O3`、`-Wno-*`、`-disable-lifetime-markers` 和 `-D`，忽略 `-WX`。不使用脚本指定的程序、输出、响应文件、校验开关或头目录。
- 优先使用已展开的 Debug Shader 或现成的 DXIL、SPIR-V。直接编译已展开的源码时会保留原行号，并跳过前导头。含有包含指令的源码可配置[本地头文件](#本地头文件)。
- `--dedup auto` 和 `hash` 识别同目录 `OutputHash.txt` 或清单中的 `output_hash`。相同短哈希只用于发现候选重复项，无外部头依赖且源码哈希与编译上下文一致的条目可提前复用，其余条目比较最终字节码。`bytecode` 跳过前一阶段，`off` 完全关闭。`summary.json` 和 Markdown 同时列出 `total_entries`、`unique_verified`、`deduplicated`。`--filter` 按逻辑名或相对路径匹配，忽略大小写，`*` 可跨路径分隔符，`?` 匹配单字符，多个模式取并集。`--max-jobs` 在去重前限制筛选结果。
- `--job-timeout-ms` 优先于 `SV_JOB_TIMEOUT_MS`。每个任务的编译和验证共享预算，父进程在超时时终止工作进程组并保留已经完成的外部校验信息。`TIMEOUT`、`UNKNOWN` 均表示覆盖不完整。
- 隔离 Cook 需要完整的 `/Game/` 导入闭包和足够存放物理副本的空间。在临时工程的 `DefaultEngine.ini` 同时写入 `[SVOffline]`（适配 5.6 旧式 DDC 与 `Compressed.ddp`）及 `[DerivedDataCacheGraphs]`（适配 5.8+），并通过 `-ForceDPCVars=r.DumpShaderDebugInfo=1,r.DumpShaderDebugShortNames=1,r.DumpShaderDebugWorkerCommandLine=1` 启动 `-ddc=SVOffline -SkipZenStore -NoZenAutoLaunch`，结束时清除暂存副本。示例命令见[命令行参考](../../docs/CLI_GUIDE.md#ue-5x-快速上手)。

## 本地头文件

仓库不附带 UE 引擎源码或生成头。若源码仍包含虚拟路径，请在仓库外准备与本次编译匹配、且你有权使用的本地文件。

| 源码需要的内容 | 对应选项 |
|---|---|
| `/Engine/Generated/…` | 用 `--virtual-mount "/Engine/Generated/=<目录>"` 挂载生成头目录，保留其内部层次。 |
| `/Engine/Private/…`、`/Engine/Public/…`、`/Engine/Shared/…` | 用 `--engine-root` 指定包含 `Engine/Shaders` 的安装目录，或显式挂载对应前缀。 |
| 编译前的宏或类型声明 | 用 `--ue-prelude` 指定本地前导头，或用 `--extra-define` 传递单个宏。 |

以下 PowerShell 示例假设你已设置四个环境变量。只传入当前源码需要的选项。

```powershell
./target/release/shader-verifier.exe verify-ue-dump `
    --dump-dir "$env:UE_SHADER_DUMP" `
    --engine-root "$env:UE_INSTALL_ROOT" `
    --virtual-mount "/Engine/Generated/=$env:UE_GENERATED_HEADERS" `
    --ue-prelude "$env:UE_LOCAL_PRELUDE" `
    --out-dir sv-results/local-ue
```

前导头可以引用同目录文件和显式挂载的虚拟头。包含指令按最长匹配的挂载前缀解析。缺少必需的生成头或宏时，请补齐本地输入或重新导出已展开的源码。编译失败的条目会显示 `TOOL_ERROR`。配置错误（例如前导头路径不存在）会在运行前被拒绝。

验证输出可能包含本地头文件的副本、源映射和路径。请勿提交或公开这些输出，也不要将引擎文件放进源码仓。

## 自定义 UE 零代码接入

[可运行的完整示例](../../examples/ue/custom/)使用如下 `engine_profile.v1`。相对目录按启动命令的工作目录解析。

```json
{
  "schema_version": "engine_profile.v1",
  "profile_name": "custom-view",
  "virtual_mounts": {
    "/Project/": "examples/ue/custom/project",
    "/Plugin/MyRenderer/": "examples/ue/custom/renderer"
  },
  "extra_defines": [
    "USE_CUSTOM_VIEW",
    "QUALITY=2"
  ],
  "extra_includes": [
    "examples/ue/custom/headers"
  ]
}
```

```powershell
$c = 'examples/ue/custom'
& $sv verify-engine --engine ue --dump-dir "$c/dump" --profile "$c/profile.json" --contract "$c/RenderWidth.json" --contract "$c/ExposureScale.json" --out-dir sv-results/custom
& $sv verify-ue-dump --dump-dir "$c/dump" --virtual-mount "/Project/=$c/project" --virtual-mount "/Plugin/MyRenderer/=$c/renderer" --extra-define USE_CUSTOM_VIEW --extra-define QUALITY=2 --extra-include "$c/headers" --contract "$c/RenderWidth.json" --contract "$c/ExposureScale.json" --out-dir sv-results/custom-cli
```

虚拟前缀必须以斜杠起止，各段仅允许 ASCII 字母、数字、下划线和短横线。最长前缀优先。宿主目录必须存在，禁止 `..`、越界链接及同名挂载。嵌套头文件在输出目录中重写，挂载与额外头目录也以 `-I` 传递。宏名使用 C 标识符，值不得含换行或命令注入字符。配置项可与命令行追加项组合。

默认域要求 View 尺寸有限且为正，还要求 `View_PreExposure` 与 `View_OneOverPreExposure` 在 2⁻²⁴ 到 2²⁴ 之间，`View_ResolutionFractionAndInv` 的两个分量分别在 [0.01, 8]、[0.125, 100] 内，均需有限。这些是需要逐项目核实的条件，没有假定所有矩阵可逆或法线长度非零。用 `bound_contract.json` 查看按反射得到的真实标量槽位。项目契约必须使用不同的符号和条款 ID，并提供一致的规范见证。重复符号、类型或比较规则冲突退出 3。若多个名称指向同一物理标量，联合检查也会约束它们相等。规范见证不成立或联合前提不可满足会拒证。例中的两个项目域同时提供时预期条件证明，去掉它们后 `RenderWidth` 和 `ExposureScale` 均可为零。

### 跳过重编译并追溯虚拟行

在同一目录放置如下 `manifest.json` 与实际输入。`path` 选择二进制，`source_path` 只提供含 `#line 64 "/Plugin/MyRenderer/Lighting.ush"` 等指令的伴随展开文本。文件均须位于清单目录内。可用 `sha256` 校验二进制。

```json
{
  "schema_version": "shader_dump.v1",
  "engine": "ue",
  "entries": [
    {"path":"Resolve.dxil","stage":"ps","entry_point":"MainPS","source_path":"Resolve.usf","output_hash":"B4DD405AF740B4B3"},
    {"path":"Tile.spv","stage":"cs","entry_point":"MainCS","source_path":"Tile.usf"}
  ]
}
```

```powershell
& $sv verify-ue-dump --dump-dir captures/custom/manifest.json --dedup bytecode --out-dir sv-results/binary --md-out sv-results/binary.md --sarif-out sv-results/binary.sarif
```

DXIL 可在导出端使用 `-Zi -Qembed_debug`，本地用 DXC 的 `-dumpbin` 读取反射和指令位置。SPIR-V 应保留 `OpLine`，例如 `-fspv-debug=line -fspv-debug=file`。已有虚拟坐标直接使用，物理行通过最近的 `#line` 映射。验证器自行编译展开源码时只在调试副本和正式产物的 DXIL 程序位码相同且指令序列可对齐时采用调试行号。剥离坐标的预编译文件仍可验证，单独的行表无法还原每条机器指令。

## UE ABI 与 DXIL Pass 4

| 用途 | 头文件 | 域契约 | 版本值 |
| --- | --- | --- | --- |
| 点光照 | [BxDF](abi/canonical_bxdf.hlsli) | [PBR](contracts/common_pbr_domain.json) | SVB1 · `0x53564231` |
| 多着色模型光照与透射 | [BxDF v2](abi/canonical_bxdf_v2.hlsli) | [着色模型](contracts/shading_models_domain.json) | SVB2 · `0x53564232` |
| 材质四目标输出 | [MRT v2](abi/canonical_mrt_v2.hlsli) | [材质](contracts/ue_material_mrt_domain.json) | SVM2 · `0x53564D32` |
| 环境光照与后处理 | [EnvPost](abi/canonical_env_post.hlsli) | [环境与后处理](contracts/ue_env_post_domain.json) | SVE1 · `0x53564531` |

基础光栅插值布局见 [MRT](abi/canonical_mrt.hlsli) 与[坐标和 UV 契约](contracts/coord_and_uv.json)。环境与后处理使用 `CanonicalEnvPostInput`、`CanonicalEnvPostOutput` 和 `CANONICAL_ENV_POST_*`。

对 BxDF v2 单模块，`verify-dxil --dxil preintegrated_skin.dxil --contracts engines/ue/contracts/shading_models_domain.json --assert-output "uav_words[8..11] == 0" --receipt-out sv-results/words.json` 要求每条有效路径的透射三个字均为正零。四目标对拍时可重复指定 `--remap-cbv-space 0=1`、`--remap-cbv-space 4=7`，为候选侧输入分配独立符号。重映射后的值可通过绑定文件约束。可运行的[输出断言与 CBV 示例](../../docs/CLI_GUIDE.md#dxil-pass-4-输出断言与-cbv-映射)、隔离 Cook 及工具配置见命令行参考。
