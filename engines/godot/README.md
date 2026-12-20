# Godot 4 离线验证

支持级别为 **Full**，覆盖 RenderingDevice 的 SPIR-V、Godot Compute GLSL 450 和 Compatibility GLES3。默认使用 [godot4-default](../../profiles/godot4-default.json) 与 [VIEWPORT_SIZE.xy 域契约](contracts/godot_viewport_domain.json)。视口尺寸要求有限且位于 1 到 65536 之间。默认假设未经宿主认证，可能得到条件证明。

[完整工程套件](../../examples/godot/project/) 提供多步规约、GLES3 及带虚拟行映射的材质与 SPIR-V。

## 从工程提取契约

使用 Python 3.11 或更高版本读取工程，无需启动编辑器。下面的命令只在指定输出目录写入 JSON。

```powershell
python -B engines/godot/tools/godot_extract.py --project-root examples/godot/project --capabilities-out captures/godot/capabilities.json --pipeline-state-out captures/godot/pipeline_state.json --variants-out captures/godot/variant_manifest.json
& $sv verify-pipeline --capabilities captures/godot/capabilities.json --pipeline-state captures/godot/pipeline_state.json --receipt-out captures/godot/receipt.json
```

示例工程没有声明窗口宽高，矩形校验预期为 `UNKNOWN`。指定 `display/window/size/viewport_width` 和 `viewport_height` 后，工具才能生成 RT0。默认格式遵循 [Godot 渲染器的颜色精度](https://docs.godotengine.org/en/stable/tutorials/rendering/renderers.html)。Forward+ 和开启 HDR 2D 的 Mobile 使用 `RGBA16_FLOAT`，普通 Mobile 使用 `RGB10A2_UNORM`，Compatibility 使用 `RGBA8_UNORM`。透明背景项目默认保留未知呈现路径，宿主确认后可传入 `--presentation-path offscreen_unpremultiply` 等实际路径。

Forward+ 和 Mobile 输出 Vulkan 配置。Compatibility 的 GLES3 配置只含顶点和片元阶段。用它验证计算 SPIR-V 时，`pass1.cap.stage` 会报告 `VIOLATION`。纹理压缩与抗锯齿偏好仅作为工程设置读取，不据此声明设备能力。

变体按相对逻辑名和阶段排序。每个 `#[compute]` 文件和可识别的材质入口记录 `renderer`、`logical_name`、`stage`，多个同时生效的 `render_mode` 排序后用逗号连接为一个轴值。缺失的轴保留未映射状态。扫描拒绝符号链接和目录联接。使用 `verify-variants --space <项目的变体空间> --manifest captures/godot/variant_manifest.json` 检查覆盖率。


## 运行计算着色器

```powershell
& $sv verify-engine --engine godot --dump-dir examples/godot --filter '*.glsl' --out-dir sv-results/godot --sarif-out sv-results/godot.sarif --md-out sv-results/godot.md --export-smt-dir sv-results/godot-smt
& $sv compare-engine --engine godot --old-dump captures/old --new-dump captures/new --out-dir sv-results/godot-diff
```

以下三个基础文件和新增规约用例可以一同验证，整批预期退出 1。[安全程序](../../examples/godot/safe.glsl)按本地线程编号写共享数组，执行 `barrier()` 后读取其他线程的单元。[越界样例](../../examples/godot/oob.glsl)把写下标加一，[竞争样例](../../examples/godot/race.glsl)移除屏障。

带 `#[compute]`、`#version 450` 或本地工作组布局的计算源码经 naga 的 GLSL 解析器和 SPIR-V 发射器直接进入 Pass 1–4，无需 glslangValidator。以空行替换 Godot 标头和虚拟行标记，保留物理行号。GLSL 的 `barrier()` 按工作组范围验证。验证用 SPIR-V 不插入访问裁剪、额外屏障或整数除零修补，不应用于运行时分发。

## 其他输入

- 直接提供 `.spv`，或在清单中指定 `entry_point`。同名 `.gdshader` 和 `.spv` 可以配套放置。也可在二进制清单条目上填写 `source_path`。
- Compatibility 接受展开后的 `#version 300 es`、310 es、320 es 等源码。只有精度声明且没有版本行的兼容源码按 300 es 处理。阶段不明确时在清单中标注 `ps`、`vs` 或 `cs`。
- `.gdshader` 元数据包括 `shader_type` 的 spatial、canvas_item、particles、sky、fog，逗号分隔的 `render_mode` 和 `#line 42 "res://..."`。没有转译产物时会报告缺少 SPIR-V 或 GLES3，退出 2。自定义 Godot 语言需由引擎先导出后端产物。
