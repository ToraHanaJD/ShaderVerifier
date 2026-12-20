# Unity　URP 前向光照与 HDRP 合成

[示例转储](CompiledShaders/) 按 Compile and show code 的可提取源码组织。运行 `python -B examples/run_engine_suites.py target/unity-run --engine unity`，脚本将 [unity-default](../../../profiles/unity-default.json) 传给 Release 程序，使用[内置域](../../../engines/unity/contracts/unity_builtin_uniforms_domain.json)。保留各变体 `old/variant.*` 和 `bound_contract.json`。

- `Compiled-URPForward.shader` 含 GLES3 顶点与片元、Metal 片元以及 FOG_EXP2 负控。`fogWidth` 可为零，反例定位 `Assets/Shaders/ForwardFog.hlsl` 第 78 行。
- FOG_LINEAR 片元使用 `1 / _ScreenParams.x`。默认的设备精度未指定，预期 UNKNOWN，整批退出 2。脚本另外在[示例 FP32 模型](../fp32-example.json)上执行 `verify-gles`。应用已绑定的尺寸域得到条件证明，撤去约束则找到除零。该模型不代表认证过的实际设备。
- `Compiled-HDRPResolve.shader` 的 D3D12 片元由 DXC 编译为 DXIL。对拍使用 `canonical_equal` 和 `exact_sign`，允许两侧 UV 同为 NaN 或相同符号的无穷。原样退出 0。候选仅将蓝通道从 0.25 改为 0.375，退出 1。

脚本为各场景生成独立报告。示例使用两个源代码修订，未启动 Unity Editor。任一预期未满足时脚本自身失败。
