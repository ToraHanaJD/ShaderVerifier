# Unity 离线转储

`list-engines` 将 Unity 标为 **Experimental**。支持编辑器 Compile and show code 可静态提取的源码块，以及独立导出的 DXIL、DXBC、SPIR-V、MSL 和 GLES。无需启动 Unity Editor。

```powershell
& $sv verify-engine --engine unity --dump-dir examples/unity/CompiledShaders --out-dir sv-results/unity --sarif-out sv-results/unity.sarif --md-out sv-results/unity.md
& $sv compare-engine --engine unity --old-dump captures/before --new-dump captures/after --out-dir sv-results/unity-diff
```

[示例文件](../../examples/unity/CompiledShaders/Compiled-Water.shader)生成四项任务。扫描器按 SubShader、Pass、Keywords、阶段、图形 API 和入口区分变体，保留关键字与平台用于配对。支持 `#ifdef VERTEX`、`#ifdef FRAGMENT`、`#pragma vertex/fragment/kernel`、`SHADER_API_GLES3`、`SHADER_API_METAL` 和 `SHADER_API_VULKAN` 等可判定的条件。每个任务将独立源文件写到输出目录下的 `old/` 或 `new/`，通过空行和 `#line` 保持对原始转储及 `Assets/`、`Packages/` 的映射。

GLSL ES 3.x 与 Metal 源码分别进入 GLES 与 MSL 前端，GLSL 450 计算块经 naga 转为 SPIR-V，有确定入口的 HLSL 交由本机 DXC。反汇编、无法静态判定的宏和依赖工程上下文的源码会报告未支持或编译错误。可通过 `shader_dump.v1` 直接提供目标后端的代码。仍需记录 URP/HDRP 版本、管线和关键字，避免多个相同名称和阶段的变体无法唯一配对。

[默认配置](../../profiles/unity-default.json)及[内置变量契约](contracts/unity_builtin_uniforms_domain.json)规定 `_ScreenParams.xy` 为有限正尺寸，`unity_DeltaTime` 的各分量为有界正值。暂停、时间缩放为零等场景应显式提供经过核对的域。契约不对深度方向或投影类型作假设。

[URP 与 HDRP 实战套件](../../examples/unity/project/) 另含 D3D12 变体、尺寸域对照和原样、候选两次对拍。
