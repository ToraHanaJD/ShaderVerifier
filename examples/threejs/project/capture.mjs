import { readFile } from 'node:fs/promises';
import { createShaderDumpCollector } from '../../../engines/threejs/tools/threejs_capture_hook.mjs';

const [, , folder, revision = 'a'] = process.argv;
if (!folder || !['a', 'b'].includes(revision)) {
  throw new Error('Usage: node capture.mjs <new output directory> [a|b]');
}
const source = name => readFile(new URL(name, import.meta.url), 'utf8');
const dump = createShaderDumpCollector();
dump.captureWebGLProgram({
  name: 'PhysicalFog', variantTags: ['STANDARD', 'USE_FOG'],
  vertexShader: await source('physical.vert'), fragmentShader: await source('physical.frag')
});
dump.captureWGSL(await source('exposure.wgsl'), {
  name: 'ExposureTile', stage: 'compute', entryPoint: 'exposure'
});
dump.captureWGSL(await source('resolve-' + revision + '.wgsl'), {
  name: 'ResolveTSL', stage: 'fragment', entryPoint: 'resolve'
});
console.log(await dump.writeTo(folder));
