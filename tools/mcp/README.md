# shader-verifier 0.1.0 的 MCP stdio 服务

服务版本 `serverInfo.version` 为 `0.1.0`，提供 12 项受限工具（内置协议模板 10 套，`contract_template` 输出含 `STAT` 恢复的反射名与 `static_resources` / `export_analysis` / `standalone_eligible`，提供只读 `validate_contract`），协议日期仍由客户端与服务端协商。`shader_verifier_doctor` 只调用 `doctor --json`，直接返回 `doctor.v1` 字段和 `exit_code`。Z3 缺失时 `isError` 为真，客户端仍能读取诊断与修复提示。

服务只依赖 Python 3.11+ 标准库。启动时从脚本位置确定仓库根，使用 `target/release/shader-verifier.exe`，在非 Windows 平台寻找同名无扩展名程序。源码环境可在启动服务前通过 `SV_CLI_BIN` 选择本地构建的 CLI。编译器、求解器及平台要求与 [CLI](../../README.md) 相同。服务不监听网络端口，不需要启动 UE Editor。

```powershell
cargo build --locked --release -p shader-verifier
python -B -m unittest discover -s tools/mcp -v
python -I -B tools/mcp/shader_verifier_mcp.py --timeout 120
```

每行传一条 UTF-8 JSON-RPC 2.0 消息。按 [MCP 生命周期](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle) 协商 `2025-11-25`、`2025-06-18`、`2025-03-26` 或 `2024-11-05`。先发 `initialize`，收到应答后发 `notifications/initialized`。服务不回复通知。标准输出只有协议消息。关闭 stdin 结束服务。

```jsonl
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","clientInfo":{"name":"local-review","version":"1"},"capabilities":{}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"shader_verifier_doctor","arguments":{}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"verify_wgsl","arguments":{"wgsl":"examples/wgsl/safe.wgsl","entry":"exchange"}}}
```

## 客户端配置

替换示例中的仓库和 Python 绝对路径。下面的 JSON 适用于接受 `mcpServers` 的宿主。`--read-root` 仅添加读取范围。只运行仓内示例时可去掉两组外部路径。

```json
{
  "mcpServers": {
    "shader-verifier": {
      "command": "python",
      "args": [
        "-I", "-B", "<REPO_ROOT>/tools/mcp/shader_verifier_mcp.py",
        "--read-root", "<UE_INSTALL_ROOT>",
        "--read-root", "<UE_PROJECT>/Saved/ShaderDebugInfo/PCD3D_SM6",
        "--timeout", "1200"
      ]
    }
  }
}
```

- **UE 5.x / Unreal MCP**　若插件提供 stdio 客户端，把上述 `shader-verifier` 条目加入其服务器列表。若 Unreal MCP 本身是服务器，在同一个 Agent 的 `mcpServers` 中与 Unreal MCP 并列注册。由 Agent 将已有转储路径传给验证工具。无需给 Editor 写配置或将两个服务器的 stdin 相连。插件配置位置由宿主决定。
- **其他 stdio 客户端**　将上方条目并入客户端的 MCP 服务器列表。工具进程需要能在本机找到 Python 和求解器。
- **Antigravity**　按 [MCP 配置说明](https://antigravity.google/docs/mcp/) 将同一 JSON 放入工作区 `.agents/mcp_config.json` 或合并到全局配置。刷新 MCP 列表后先调用 `list_engines`。
- **Codex**　将下列本机 stdio 条目放入 [Codex 配置](https://developers.openai.com/codex/mcp/) 的 `config.toml`。长时间全量扫描要让客户端工具超时大于服务进程的截止时间。

```toml
[mcp_servers.shader-verifier]
command = "python"
args = ["-I", "-B", "<REPO_ROOT>/tools/mcp/shader_verifier_mcp.py", "--read-root", "<UE_INSTALL_ROOT>", "--read-root", "<UE_PROJECT>/Saved/ShaderDebugInfo/PCD3D_SM6", "--timeout", "1200"]
tool_timeout_sec = 1250
```

## 工具调用

下表给出 `tools/call` 的 `name` 和 `arguments`。命令行参数在 JSON 中用下划线拼写。`tools/list` 返回完整 JSON Schema。

| name | arguments 示例 |
|---|---|
| `shader_verifier_doctor` | `{}` |
| `list_engines` | `{}` |
| `list_protocol_templates` | `{}` |
| `verify_protocol` | `{"template":"render_graph_aliasing_barrier","mode":"induction"}` |
| `verify_pipeline` | `{"capabilities":"examples/pipeline/threejs_webgpu.capabilities.json","pipeline_state":"examples/pipeline/pipeline_state.json","wgsl":"examples/wgsl/fragment.wgsl","entry":"shade"}` |
| `verify_variants` | `{"space":"examples/variants/space.json","manifest":"examples/variants/incomplete.json","max_missing":16,"max_dead":16,"fail_on_dead_variants":false}` |
| `verify_wgsl` | `{"wgsl":"examples/wgsl/fragment.wgsl","compare_wgsl":"examples/wgsl/tampered.wgsl","entry":"shade","timeout_ms":15000}` |
| `verify_engine_dump` | `{"engine":"godot","dump_dir":"examples/godot/project","dedup":"auto","filter":"compute/*","max_jobs":3,"sarif_out":"target/mcp/run1.sarif","md_out":"target/mcp/run1.md"}` |
| `compare_engine_dumps` | `{"engine":"godot","old_dump":"examples/godot/project","new_dump":"examples/godot/project","filter":"compat/tonemap"}` |
| `summarize_sarif` | `{"sarif":"target/mcp/run1.sarif","limit":20}` |
| `contract_template` | `{"dxil":"target/mcp/run1/shader.dxil","contract":"examples/frontier/raytracing/domain.json"}` |
| `validate_contract` | `{"contract":["examples/frontier/raytracing/domain.json"],"timeout_ms":15000}` |

`verify_pipeline` 内联返回管线契约收据，支持 `capabilities.v1`、`pipeline_state.v1` 与至多一份着色器（`dxil`/`wgsl`/`spv`），并支持可选 `sarif_out`/`md_out` 写入输出目录新路径。参见[管线契约示例](../../examples/pipeline/README.md)。

`verify_protocol` 内联返回协议收据。指定内置 `template` 或允许读取的 `model` JSON 文件，二选一。支持 `explicit`、`bmc`、`induction`、`c3` 和 `liveness`。可选报告必须写入输出目录中的新文件。参见[协议示例](../../examples/protocols/README.md)和 [UE5 模板与边界](../../docs/UE_PROTOCOLS.md)。例如 `{"template":"ue_render_resource_fence","mode":"c3"}` 检查渲染资源围栏的所有权，`ue_mesh_draw_commands` 仅支持有限模式。

`verify_variants` 内联返回收据。输入可以是 `manifest`，也可以同时指定 `engine` 和 `dump_dir`。可选的 `sarif_out` 和 `md_out` 需要使用输出目录中的新路径。参见[变体检查示例](../../examples/variants/README.md)。

真实 UE 输入示例使用前面的两个只读根目录。先限制样本，再根据吞吐量调整进程总预算。

```json
{
  "engine": "ue",
  "dump_dir": "<UE_PROJECT>/Saved/ShaderDebugInfo/PCD3D_SM6",
  "engine_root": "<UE_INSTALL_ROOT>",
  "dxc_only": true,
  "filter": "*DefaultPostMaterial*/GPUSkinVFDefault/VirtualTexturePSBaseColor/*",
  "dedup": "auto",
  "max_jobs": 1,
  "jobs": 1,
  "job_timeout_ms": 15000
}
```

验证未展开的 UE 源码时，用 `virtual_mount` 将 `/Engine/Generated/` 绑定到本地生成头目录。若需要前导头，可用 `ue_prelude` 指定本地 `.hlsli` 或 `.ush` 文件。请通过 `--read-root` 授权读取相应目录，保持引擎文件和生成的验证输出私有。参见 [UE 本地头文件](../../engines/ue/README.md#本地头文件)。

自定义 UE 的 `verify_engine_dump` 也可使用下列参数。将 `virtual_mount`、`extra_include`、`extra_define` 三项换成 `"profile": "examples/ue/custom/profile.json"` 会加载相同配置。保留两份契约。对拍时把 `dump_dir` 换成 `old_dump` 和 `new_dump`。

```json
{
  "engine": "ue",
  "dump_dir": "examples/ue/custom/dump",
  "contract": ["examples/ue/custom/RenderWidth.json", "examples/ue/custom/ExposureScale.json"],
  "virtual_mount": ["/Project/=examples/ue/custom/project", "/Plugin/MyRenderer/=examples/ue/custom/renderer"],
  "extra_include": "examples/ue/custom/headers",
  "extra_define": ["USE_CUSTOM_VIEW", "QUALITY=2"]
}
```

### UE 前沿与对拍参数

`verify_wgsl` 可用 `contract` 指定一份域 JSON。两个引擎工具的 `contract` 可以是路径或路径数组，`export` 是一个 DXR 导出标识符。`compare_engine_dumps` 另接受 `cbv_mode` 的 `raw` 或 `reflected`、`old_engine_root`、`new_engine_root`。两侧路径分别回退到 `engine_root`。反射对齐要求 UE DXIL。每个安装根都要有 `Engine/Shaders`，并在启动时加入只读范围。MCP 不从客户端指定的安装目录选择可执行程序。

```json
{"name":"compare_engine_dumps","arguments":{"engine":"ue","old_dump":"captures/old","new_dump":"captures/new","old_engine_root":"<UE_OLD_INSTALL_ROOT>","new_engine_root":"<UE_NEW_INSTALL_ROOT>","cbv_mode":"reflected","filter":"*BasePassPixelShader.usf","dxc_only":true,"max_jobs":1}}
```

```json
{"name":"verify_engine_dump","arguments":{"engine":"ue","dump_dir":"captures/frontier","filter":"*RayTracingMaterialHitShaders.usf","dxc_only":true,"export":"MaterialCHS","max_jobs":1}}
```

`contract_template` 为只读工具（`readOnlyHint: true`），调用 `shader-verifier contract-template --dxil <path> [--contracts <json>]`，返回 `host_requirements.v1` 静态清点结果与全 `null` 契约骨架（绝不替宿主伪造假设；将未填骨架回灌 `contract` 参数会返回 `exit_code=3` 与 `isError=true`）。

`validate_contract` 只读校验一个或多个 `contract` 路径，支持 `dxil`、`export`（需要 `dxil`）、无工具路径覆盖的 `profile` 和 `timeout_ms`（1–600000）。内联返回 `contract_validation.v1` 与 `exit_code`。0 为通过，2 为缺少必需节，两者的 `isError` 均为假。3 为输入或校验错误，`isError` 为真。接入流程见[宿主 Pass 契约指南](../../docs/HOST_CONTRACT_INTEGRATION.md)。

对于 Mesh、DXR 与 Bindless 等前沿阶段，缺少宿主资源快照或超出当前建模范围的任务会诚实返回 `UNKNOWN` 并自动在回执中附加 `host_requirements.v1` 骨架。见[限制及边界](../../docs/FRONTIER_STAGES_RFC.md)。`exit_code=2` 的验证结果仍可正常读取。

## 输出和边界

- JSON 文本返回于 `content[0].text`。新协议还提供 `structuredContent`。`exit_code` 为 0、1、2 时分别检查证明前提、反例和不完整性。进程失败、配置错误或缺失回执会设置 `isError`。请求参数不合法返回 `-32602`。SARIF 摘要按 `error`、`warning` 和规则计数，返回最多 100 条位置及消息。完整 Schema 验证应在 CI 单独进行。
- 路径相对仓库根。只允许仓内和启动时指定的读取根，拒绝目录穿越、链接和重解析点。报告默认进入 `target/mcp` 内的独立目录，`--output-root` 只能指向仓内 `target/` 的子路径。显式输出也必须在该目录下，扩展名为 `.sarif`、`.md`，且文件尚不存在。每次验证会导出 SMT 查询。
- 固定程序、参数白名单和 argv 调用，不执行 shell。Profile 不得覆盖程序路径。支持重复的选项接受单个字符串或最多 32 项的数组。并行度为 1–8，若显式限量则为 1–4096 个条目。默认单任务 30 秒，外层默认 120 秒，上限 3600 秒。超时会终止进程树。请求行最大 1 MiB，解析报告最大 64 MiB。
- 仅连接受信任的本地工程与工具链。输入和输出目录应由服务所有者控制，扫描期间保持稳定。服务的参数检查无法隔离底层编译器、设备驱动或其他进程对文件系统的并发修改。处理第三方工程时使用独立低权限执行器。
