# Three.js 离线验证

支持级别为 **Full**。输入是 Three.js 最终提交的着色器源码或 SPIR-V。WebGPU / TSL 使用生成的 WGSL，WebGL2 使用已展开宏和 include 的 GLSL ES 3.x。扫描支持 `.wgsl`、`.vert`、`.frag`、`.glsl`、`.spv` 和 `shader_dump.v1`。多入口 WGSL 会拆成多个任务，清单可显式选择阶段及入口。

[实战套件](../../examples/threejs/project/) 包含可直接运行的两版捕获、物理材质雾效、工作组计算与片元对拍。

## 捕获能力、绘制状态和变体

下面的函数接收宿主实际使用的 WebGPU 设备、最终片元代码和本次绘制的状态。可直接在浏览器中调用。适配器的可用特性可能多于已创建设备实际启用的特性。

```js
import { createShaderDumpCollector } from './engines/threejs/tools/threejs_capture_hook.mjs';

function captureDraw(device, code, target, material, viewport, quality) {
  const dump = createShaderDumpCollector();
  dump.captureWGSL(code, { stage: 'fragment', variantTags: ['quality=' + quality] });
  dump.captureCapabilities(device, { profileId: 'draw_device' });
  dump.capturePipelineState({ renderTarget: target, material, viewport,
    scissorTest: true, scissor: { dynamic: true } });
  dump.exportVariantManifest({ manifestId: 'draw_variants' });
  return dump;
}
```

- WebGL2 可传入 `renderer`，或用第二个参数提供 `{ gl }` 或 `{ extensions }`。无扩展信息时省略可选格式。标准化描述符可显式提供 `backend`、`features`、`formats` 和宿主的 `creation_whitelist`。
- 附件须有宽、高和明确格式。可传入 `{ format: 'RGBA16_FLOAT', width, height }`。未知的数值格式组合需要宿主提供实际格式。颜色写入、混合与深度状态取自本次绘制。透明根窗口未提供呈现路径时使用 `unknown`。没有范围的动态矩形会得到 `UNKNOWN`。捕获器始终保留 `host_verified: false`。
- 可用 `captureVariant({ quality: 'high' }, { id: 'v1' })` 逐项记录。没有显式记录时，调用 `exportVariantManifest()` 会从每个着色器的 `key=value` 标签推导。也可以用 `{ fromTags: true }` 指定这一来源。未声明赋值或同一轴存在多个值时会报错。
- `snapshot()` 的新增字段为 `capabilities`、`pipelineState` 和 `variantManifest`，未捕获时为 `null`。Node 的 `writeTo()` 会按需独占创建对应的 `capabilities.json`、`pipeline_state.json` 和 `variant_manifest.json`，最后写入并返回 `manifest.json` 的路径。四个同名导出函数都以捕获器为首个参数。


## 导出一次可复现的混合转储

在仓库根目录新建 `capture.mjs`，保存下面的代码。Node 仅在写目录时使用内置文件系统模块。请指定新目录以免混入旧文件。

```js
import { readFile } from 'node:fs/promises';
import { createShaderDumpCollector } from './engines/threejs/tools/threejs_capture_hook.mjs';

const dump = createShaderDumpCollector();
dump.captureWGSL(await readFile('examples/wgsl/safe.wgsl', 'utf8'), {
  name: 'Exchange', stage: 'compute', entryPoint: 'exchange'
});
dump.captureWebGLProgram({
  name: 'Fog', variantTags: ['FOG'],
  vertexShader: '#version 300 es\nvoid main(){gl_Position=vec4(0.,0.,0.,1.);}',
  fragmentShader: '#version 300 es\nprecision highp float;\nout vec4 c;\n#line 1 "ShaderChunk/fog"\nvoid main(){c=vec4(1.0);}'
});
await dump.writeTo('captures/web');
```

```powershell
node capture.mjs
node --test engines/threejs/tools/test_threejs_capture.mjs
& $sv verify-engine --engine threejs --dump-dir captures/web/manifest.json --out-dir sv-results/web --sarif-out sv-results/web.sarif --md-out sv-results/web.md
```

实际项目可在 WebGL 程序链接后、分离 Shader 前调用 `dump.captureWebGLProgram(gl, program, { name: 'Fog' })`，直接读取两段源码。WebGPU 将 `GPUShaderModuleDescriptor.code` 传给 `dump.captureWGSL(code, options)`。浏览器内使用 `dump.snapshot()` 取得 `{ manifest, files }`，由项目自己的导出器按相对路径保存源码和 `manifest.json`。命名导出 `captureWGSL(dump, ...args)`、`captureWebGLProgram(dump, ...args)` 与实例方法等价。捕获器不会上传数据。

默认 [threejs-default](../../profiles/threejs-default.json) 与[域契约](contracts/threejs_uniforms_domain.json)为 `resolution.xy` 提供有限尺寸范围，并要求有限的 `0 < cameraNear < cameraFar`。若使用反向深度、正交相机或其他合法域，请传入适合项目的 `--contract`。GLES 中 `#line 1 "ShaderChunk/..."` 的下一行是该文件第 1 行。缺失硬件精度信息时，已有 GLES 验证器会对依赖精度的证明保留 UNKNOWN。
