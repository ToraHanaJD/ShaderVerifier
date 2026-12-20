# Godot 4　亮度规约与画布材质

从仓库根运行，输出目录需为新目录。

```powershell
python -B examples/run_engine_suites.py target/godot-run --engine godot
```

`project.godot` 给出 Compatibility 配置。计算部分是独立导出的 RenderingDevice 工作组核，用于离线验证。每次派发一个 8 线程工作组。

| 输入 | 预期 |
|---|---|
| `compute/reduce.glsl` | 8 → 4 → 2 → 1 规约，三次工作组屏障，条件证明 |
| `compute/overrun.glsl` | lane 7 写入 tile[8]，`res://compute/overrun.glsl` 第 26 行 |
| `compute/race.glsl` | 删除首个屏障后，两个不同线程的读写发生竞争 |
| `compat/tonemap.frag` | GLES3 正控。候选版将系数 0.5 改为 0.75，Pass 4 报输出差异 |
| `materials/stripe.gdshader` 和 `stripe.spv` | 输入 UV.x 可为零，SPIR-V OpLine 定位 `res://materials/stripe.gdshader` 第 41 行 |

`stripe.spv` 是随库提供的离线后端夹具。使用与 Godot 片元相同的表达式、入口及虚拟行映射，借助带 SPIR-V 后端的 DXC 从 [等价 HLSL](../stripe.hlsl) 编译。没有把 Godot 语言直接交给 DXC。如下命令可将其重建到工作区的临时文件中。

```powershell
& $env:SV_SPIRV_DXC_BIN -spirv -fspv-debug=line -E main -T ps_6_0 -Fo target/stripe.spv examples/godot/stripe.hlsl
```

整批验证预期退出 1。脚本在 `revision-b` 中生成改动，原样对照退出 0，改动对照退出 1。三个批次均保留 `summary.json`、`findings.sarif`、`findings.md`、回执和 SMT 查询。
