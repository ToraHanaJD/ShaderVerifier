# Three.js　物理材质雾效与 WebGPU 后处理

这里保存的是链接阶段的 GLSL ES 和 TSL 生成风格的 WGSL，使用本地源码代替浏览器采集现场。Node 调用[真实捕获钩子](../../../engines/threejs/tools/threejs_capture_hook.mjs)，不需要安装 npm 包。两版只有 resolve 片元的蓝通道常量不同。

```powershell
cargo build --locked --release -p shader-verifier
node examples/threejs/project/capture.mjs target/web-a a
node examples/threejs/project/capture.mjs target/web-b b
$sv = (Resolve-Path ./target/release/shader-verifier.exe).Path
& $sv verify-engine --engine threejs --dump-dir target/web-a/manifest.json --out-dir target/web-check --sarif-out target/web-check/report.sarif --md-out target/web-check/report.md
& $sv compare-engine --engine threejs --old-dump target/web-a --new-dump target/web-b --filter ResolveTSL --out-dir target/web-diff --sarif-out target/web-diff/report.sarif --md-out target/web-diff/report.md
```

`capture.mjs` 每次生成四项 `shader_dump.v1` 清单。物理材质顶点阶段和使用工作组屏障的曝光计算为正控。雾效片元在 `fogNear == fogFar` 时除零，映射到 `ShaderChunk/fog_fragment.glsl` 第 18 行。`ResolveTSL` 比较从 0.25 改为 0.375 的第 3 个分量。以上两条验证命令都应退出 1。

`python -B examples/run_engine_suites.py target/three-run --engine threejs` 自动执行两次捕获、混合验证、同版对照和跨版对拍，检查退出码 1、0、1。用全新目录运行，避免混入旧的捕获文件。
