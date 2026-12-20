# 将 shader-verifier 接入持续集成

[GitHub Actions](../.github/workflows/shader-verify.yml) 自动运行 Linux 验证。Windows 硬件验证只能从 `workflow_dispatch` 手动启动。[GitLab CI](../examples/ci/gitlab-ci.yml) 可以复制为 `.gitlab-ci.yml`，也可以通过 `include` 引入。在 GitLab 网页上创建管线后，再手动启动 Windows 任务。

| 平台 | GitHub Actions | GitLab CI | 触发方式 | 覆盖范围 |
|---|---|---|---|---|
| Windows x64 | `verify`，自托管，60 分钟 | `shader-verification`，标签 `windows`、`shader-verifier` | 手动触发 | 全工作区、MCP、真实编译与读回、协议归纳、Godot 报告 |
| Linux | `verify-linux`，`ubuntu-latest`，30 分钟 | `shader-verification-linux`，标签 `linux`、`shader-verifier` | 自动（Push/PR/MR/手动） | IR、SMT、WGSL、SPIR-V、MSL、GLES、协议、读回输入重建和显式状态探索 |

两个任务先获取锁定依赖，再检查工程策略、格式和 Clippy，运行 UE、Godot、Three.js 采集器和发布脚本测试。Release CLI 还要执行以下正控。

- `verify-pipeline` 组合 `examples/pipeline/threejs_webgpu.capabilities.json`、`pipeline_state.json` 和 WGSL 入口 `shade`，生成 `pipeline-receipt.json`。
- `verify-variants` 核对 `examples/variants/space.json` 与 `complete.json` 的 31 个可达组合，生成 `variants-receipt.json`。
- `protocol --template cross_thread_shared_state` 生成 `protocol-receipt.json`、`protocol.sarif` 和 `protocol.md`。Windows 的 `induction` 要求 `PROVEN`，包括读者计数与读者映射一致的归纳不变量。Linux 的 `explicit` 在两个工作线程下检查 20 个可达状态，预期 `FINITE_MODEL_PROVEN`。

## 准备执行器

使用干净、隔离的临时执行器，**不要将个人日常工作机直接接入公开仓库的自托管执行器**。安装 Rust stable、rustfmt、Clippy、Python 3.11+ 和 Node 24。GitHub 的 Windows 任务仅支持手动触发（`workflow_dispatch`），Linux 任务在托管 `ubuntu-latest` 上处理 push 与 fork PR，权限限于 `contents: read`。GitLab 执行器应限制不受信任的任务访问凭据和资产。

Windows 使用 PowerShell 7。在 GitHub 自托管执行器上添加 `shader-verifier` 标签。按[工具链说明](CLI_GUIDE.md#外部工具和配置)准备 Windows SDK、DXC/FXC、DXIL 校验器、C++ 读回器、Java/TLC 和三个求解器。用运行服务的账户确认 D3D11/12 设备可用。全工作区包含实际硬件测试。

## 公开输出与原始证据

- CI 通过 `scripts/ci_hygiene.py run -- <命令>` 执行编译、测试和验证。子进程的 stdout 和 stderr 写入执行器本地的 `target/ci-logs/<log_id>.log`。公开输出包含状态、退出码和日志编号，Cargo 测试还会报告计数。Cargo 测试失败时还会输出出错行号、固定的诊断提示和最多 16 个用例编号。编号取自 Rust 测试全名的 UTF-8 字节，用 SHA-256 的前 16 位十六进制表示。名称与断言内容留在执行器本地，提示仅用于定位。工具无法启动时返回 3。手动排查时按日志编号在受控环境读取原件，避免把完整日志粘贴到 Issue。
- Windows 上的 `doctor` 只发布去敏后的就绪状态、工具版本、模式和退出码。工具路径、设备清单、驱动版本及原始诊断文本不进入摘要。平台和外部 Action 自身的日志仍需由执行器管理员管理。使用通用账号和临时目录，接入执行器前确认没有旧版工作流在排队。
- 每次运行通过 `init` 独占新建 `target/ci/<run>/`。GitHub 使用平台、运行 ID 和尝试次数，GitLab 使用作业 ID。私有原件包含 `summary.json`、任务回执、源映射和二进制。`stage` 仅接受独立的新目录 `target/ci-public/<run>/`。输入不存在、目录嵌套、链接、旧目标、空文件、缺项或检测到本机信息时都会失败，保留原始证据和旧目录。
- 两个平台都要求三个独立 JSON 回执、协议 SARIF 和 Markdown。Windows 另需 `findings.sarif` 和 `findings.md`。通过检查后，一次性发布完整的 5 或 7 个文件。工作流只归档本次目录，不上传父目录或私有日志。

Linux 无需 Windows SDK 或 GPU。GitLab 的 Linux 执行器还需 Bash、Java 21、Python venv、curl 和 sha256sum。模板在工作区虚拟环境安装 Z3、Bitwuzla、cvc5 和 PyYAML，校验下载的 TLC JAR 的 SHA-256。协议集成测试需要带参数的动作标签。更新 JAR 时需同时核对下载地址、摘要和 BFS 与 TLC 的边对应关系。

`scripts/check_ci_templates.py` 依赖 PyYAML，会检查重复键、触发条件、命令顺序、检查强度和发布条件。修改 CI 时同步更新校验器。在仓库根目录用 PowerShell 检查模板并运行一次本地诊断。

```powershell
python -m pip install PyYAML
python -B scripts/check_ci_templates.py
if ($LASTEXITCODE) { exit $LASTEXITCODE }
python -B scripts/ci_hygiene.py run -- cargo build --locked --release -p shader-verifier
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$sv = (Resolve-Path ./target/release/shader-verifier.exe).Path
python -B scripts/ci_hygiene.py doctor --exe $sv
if ($LASTEXITCODE) { exit $LASTEXITCODE }
```

要复测暂存，请按模板在新的运行目录生成全部正控文件。只跑单个示例时，直接查看私有报告，缺少其他正控的目录无法通过整组发布检查。

## 可选的 Rust 测试证据导出

以下变量只供源码仓的集成测试读取。常规运行无需设置。需要保留结果时，为每组测试指定独立的新目录。建议从仓库根目录生成绝对路径，避免测试切换工作目录后把文件写到别处。

| 环境变量 | `cargo test -p shader-verifier --test` 后的测试名 | 保留的内容 |
|---|---|---|
| `SV_PIPELINE_EXPORT_DIR` | `capabilities_and_pipeline_state` | 设备能力与管线状态的 SMT 查询 |
| `SV_VARIANTS_EXPORT_DIR` | `variant_reachability` | 变体可达性的 SMT 查询 |
| `SV_PROTOCOL_EXPORT_DIR` | `protocol_templates_cli` | 协议查询、回执、报告和重放结果 |
| `SV_FMOD_PAQ_EXPORT_DIR` | `fmod_paq_and_uav_loops` | 浮点余数、光追载荷访问和 UAV 循环的 SMT 查询 |

在仓库根目录运行下面的 PowerShell 示例。每次运行会在 `target/` 下使用新目录，结束后恢复原环境变量。该目录默认不由 Git 跟踪，也不在 CI 模板归档的 `target/ci/` 内。

```powershell
$previous = $env:SV_VARIANTS_EXPORT_DIR
try {
    $env:SV_VARIANTS_EXPORT_DIR = Join-Path $PWD ("target/variants-" + [guid]::NewGuid().ToString("N"))
    Write-Output $env:SV_VARIANTS_EXPORT_DIR
    cargo test --locked -p shader-verifier --test variant_reachability
} finally {
    $env:SV_VARIANTS_EXPORT_DIR = $previous
}
```

导出结果可能包含运行环境信息。对外分享前请检查实际内容。直接调用 CLI 时，可用 `--export-smt-dir` 指定查询目录，见[变体示例](../examples/variants/README.md)。

## 从反例重建读回输入

Windows 的 `cargo test --workspace` 包含 [读回桥接测试](../crates/cli/tests/repro_readback_bridge.rs)。测试用 DXC 生成两个计算着色器，取得 Pass 4 的真实 `VIOLATION` 回执，逐字核对干跑生成的常量和输入缓冲区，并在探测到硬件时检查实际差异。Linux 单独执行同一测试文件中的可移植用例。

```powershell
& $sv repro-readback --receipt evidence.json --mode dx12-compute --old-shader old.dxil --new-shader new.dxil --dry-run --deterministic --out-dir target/ci/repro-dry
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $sv repro-readback --receipt evidence.json --mode dx12-compute --old-shader old.dxil --new-shader new.dxil --deterministic --out-dir target/ci/repro-live
exit $LASTEXITCODE
```

可用 `--check-id` 指定一条违例。默认选取首个有非空反例的违例。已有的着色器摘要必须与输入匹配。仅支持空间 0 的 `b0` 和 `t0`，按小端字写入 `cbv.bin` 和 `input.bin`。常量缓冲区按 256 字节对齐，上限 64 KiB。输入缓冲区最少 16 字节，为限制稀疏索引分配，上限 64 MiB。未绑定的符号列入 `repro_plan.json`。没有可重建的字、同一位置的值冲突或调度不能覆盖目标线程时会拒绝执行。默认用每轴坐标加一作为保守的调度组数，最大为 65535。

干跑返回 0 只表示成功重建输入。实际运行将探测设备并写入 `readback_receipt.json`。计划中的 SHA-256 覆盖相应文件的原始字节。返回 0 表示本次比较一致（`TESTED`），1 表示实际差异（`VIOLATION`），2 表示 `NOT_EXECUTED` 或 `TOOL_ERROR`，3 表示输入或参数错误。默认要求硬件，只有显式提供 `--allow-warp` 且未要求硬件时才允许软件执行。请结合计划里的未映射符号、实际设备、比较方式和双哨兵结果解释一次读回。一次相等的读回不能推翻 SMT 反例。

## 更换输入

在仓库根运行。下面共用的 PowerShell 函数为每个批次创建独立报告，调用后读取 `$LASTEXITCODE`。把选定调用放到模板的验证步骤时，保持模板使用的报告路径，或同步更新上传与归档路径。

```powershell
function Invoke-ShaderBatch([string]$Adapter, [string]$Dump, [string]$Name, [string[]]$Options) {
    $dst = "target/ci/$Name"
    & $sv verify-engine --engine $Adapter --dump-dir $Dump --dedup auto --jobs 4 --job-timeout-ms 30000 --out-dir $dst --sarif-out "$dst/findings.sarif" --md-out "$dst/findings.md" @Options
}
```

### UE 5.x 和定制引擎

1. 导出 `Saved/ShaderDebugInfo/PCD3D_SM6` 和相邻编译命令，或生成 [UE 清单](../engines/ue/README.md)。只读挂载转储和可选的引擎目录。默认 View 域需要宿主另行确认。
2. `--dxc-only` 选择有明确目标和入口的 DXC 源码。已有 DXIL/SPIR-V 或混合目标时省略它。`--engine-root` 指向包含 `Engine/Shaders` 的安装目录。批处理作为文本读取。
3. 魔改 UE 把虚拟路径挂载、宏和私有头目录放入 [EngineProfile](../examples/ue/custom/profile.json)。也可用 `--virtual-mount`、`--extra-define`、`--extra-include`。`--contract` 可重复指定，内置域会自动合并。保留 `bound_contract.json` 复查物理绑定和可满足性。

```powershell
Invoke-ShaderBatch ue $env:SHADER_DUMP ue @('--engine-root', $env:UE_ROOT, '--dxc-only')
Invoke-ShaderBatch ue examples/ue/custom/dump custom @('--profile','examples/ue/custom/profile.json','--contract','examples/ue/custom/RenderWidth.json','--contract','examples/ue/custom/ExposureScale.json')
```

### Godot 4、Three.js、Unity

```powershell
Invoke-ShaderBatch godot examples/godot/project godot @('--filter','compute/reduce')
node examples/threejs/project/capture.mjs target/ci/web-input a
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Invoke-ShaderBatch threejs target/ci/web-input/manifest.json web @('--filter','ResolveTSL')
Invoke-ShaderBatch unity examples/unity/project unity @('--profile','profiles/unity-default.json','--filter','*HDRPResolve*')
```

- Godot 4 导出计算 GLSL、Compatibility GLES3 或同名 `.gdshader` 与 `.spv`。保存 `res://` 行标记。只提供 Godot 源语言无法验证后端。
- Three.js 在 WebGL 链接后保存实际顶点和片元源码，对 WebGPU 捕获 TSL 输出的 WGSL。为两次捕获使用新的目录，保留相同逻辑名、关键词和入口。
- Unity 在编译后保存 `Temp/Compiled-*.shader`。核对 SubShader、Pass、图形 API 和关键词。默认 `_ScreenParams.xy` 域约束尺寸，GLES 精度仍需设备证据。Unity 支持为实验性。
- 完整正负控和版本比较运行 `python -B examples/run_engine_suites.py target/ci-controls`。该脚本检查每条命令的预期退出码和反例。生产流水线直接使用 CLI 的原始退出码。

## 门禁与报告

| 退出码 | 意义 | 合并处理 |
|---|---|---|
| 0 | PROVEN 或 CONDITIONAL_PROVEN | 核对宿主域和覆盖范围后接受 |
| 1 | VIOLATION | 保留位置、输入和回执，修复或复核反例 |
| 2 | UNKNOWN、TIMEOUT、工具失败或覆盖不全 | 阻断，分类处理缺口和超时，检查未配对条目 |
| 3 | CLI 参数、模式或配置错误 | 修复配置后重跑，可能没有报告 |

同一回执可能同时包含违例和未知义务。批次中若另有任务退出 2，批次可能返回 2。使用 `summary.json` 的 `jobs` 和每个 `receipt.json` 检查全部结论。子进程失败时保留原退出码，后续发布步骤跳过。GitHub 要求前序步骤成功且 `steps.stage.outcome` 为 `success`。GitLab 在主 `script` 中执行暂存，并限定 `artifacts.when: on_success`。GitHub 需启用 Code Scanning，授予 `security-events: write`。工作流按指定版本使用 `github/codeql-action/upload-sarif@v3`，见 [GitHub 上传说明](https://docs.github.com/en/code-security/code-scanning/integrating-with-code-scanning/uploading-a-sarif-file-to-github)。将 Markdown 追加到 `$env:GITHUB_STEP_SUMMARY`。矩阵任务为每组引擎与平台选择稳定且不同的 `category`。GitLab 将 SARIF、Markdown 和回执作为 [job artifacts](https://docs.gitlab.com/ci/yaml/#artifacts) 保留 14 天，不将 SARIF 冒充其他报告格式。

报告可能含反例与编译产物；原始 `target/ci/` 目录还包含工作目录绝对路径和中间二进制，不应直接公开上传。公开 CI 只归档经 `scripts/ci_hygiene.py stage` 校验的 `target/ci-public/<run>/`，将与哈希绑定的原始证据单独保留在私有审计存储中。对受许可限制的工程收紧 artifact 读取权限并调整保存内容。虚拟路径可以定位引擎片段，托管平台的行内注释则需要能对应仓库实际文件的 URI。大型扫库的 Markdown 可能超过平台摘要长度，建议摘要只写统计和归档链接。

## 控制成本与比较范围

`--dedup auto` 对安全复用的输入和最终模块分组，`hash` 也核对上下文，`bytecode` 只做编译后去重，`off` 用于逐项复核。保留 `total_entries`、`unique_verified`、`deduplicated` 和 `dedup_of`。多个 `--filter` 为并集，`--max-jobs` 在过滤后截断。PR 可选关键变体，发布前移除截断，再跑全部。

`--job-timeout-ms` 覆盖每项编译和验证，对拍时也包括两侧编译。Profile 的求解器预算作用于单次查询。外层执行器超时应为整个队列、回执写出与上传留余量。超时单列，重跑时记录预算、并行度、工具版本及输入指纹。用 `--export-smt-dir` 保留可回放查询。跨版本执行 `compare-engine --engine ue --old-dump captures/a --new-dump captures/b` 并附同一组报告选项，检查 `matched`、`only_in_old` 和 `only_in_new`。对拍结果不能替代两侧各自的安全检查。
