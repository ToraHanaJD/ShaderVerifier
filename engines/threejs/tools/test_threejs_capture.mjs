import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { captureWebGLProgram, captureWGSL, createShaderDumpCollector, captureCapabilities,
  capturePipelineState, captureVariant, exportVariantManifest } from './threejs_capture_hook.mjs';

const vertexShader = '#version 300 es\nvoid main(){gl_Position=vec4(1.0);}';
const fragmentShader = '#version 300 es\nprecision highp float;\n#line 1 "ShaderChunk/fog"\nout vec4 c; void main(){c=vec4(1.0);}';
const wgsl = '@compute @workgroup_size(1) fn update() {}';

test('exports portable paths, variants, stages and exact source bytes', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'sv-web-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const collector = createShaderDumpCollector();
  captureWebGLProgram(collector, { name: '../water', vertexShader, fragmentShader });
  captureWGSL(collector, wgsl, { entryPoint: 'update', stage: 'compute', variantTags: ['Z','A','Z'] });
  const manifest = JSON.parse(await readFile(await collector.writeTo(dir), 'utf8'));
  assert.equal(manifest.schema_version, 'shader_dump.v1');
  assert.equal(manifest.engine, 'threejs');
  assert.deepEqual(manifest.entries.map(e => e.stage), ['vs','ps','cs']);
  assert.deepEqual(manifest.entries[2].variant_tags, ['A','Z']);
  assert.equal(manifest.entries[2].entry_point, 'update');
  for (const [i, e] of manifest.entries.entries()) {
    assert.match(e.path, /^shaders\/\d+\.(vert|frag|wgsl)$/);
    assert.equal(await readFile(join(dir, e.path), 'utf8'), [vertexShader, fragmentShader, wgsl][i]);
  }
  await assert.rejects(collector.writeTo(dir));
});

test('reads WebGL shader objects regardless of attachment order', () => {
  const gl = {
    VERTEX_SHADER: 1, FRAGMENT_SHADER: 2, SHADER_TYPE: 3,
    getAttachedShaders: program => program, getShaderParameter: s => s,
    getShaderSource: s => s === 1 ? vertexShader : fragmentShader
  };
  const c = createShaderDumpCollector();
  c.captureWebGLProgram(gl, [2, 1], { name: 'Material' });
  const { files, manifest } = c.snapshot();
  assert.deepEqual(Object.values(files), [vertexShader, fragmentShader]);
  assert.ok(manifest.entries.every(e => e.logical_name === 'Material'));
  manifest.entries.length = 0;
  assert.equal(c.snapshot().manifest.entries.length, 2);
});

test('invalid and partial captures do not create phantom jobs', () => {
  const c = createShaderDumpCollector();
  assert.throws(() => c.captureWebGLProgram({ vertexShader }));
  assert.throws(() => c.captureWGSL(' '));
  assert.throws(() => c.captureWGSL({ source: wgsl, stage: 'mesh' }));
  assert.equal(c.snapshot().manifest.entries.length, 0);
  assert.equal(c.captureWGSL({ source: wgsl, name: 'tsl' }).logical_name, 'tsl');
});

test('WebGPU iterable, limits, optional formats and independent creation policy', () => {
  const c = createShaderDumpCollector();
  const initial = c.snapshot();
  for (const key of ['capabilities', 'pipelineState', 'variantManifest']) assert.equal(initial[key], null);
  const features = new Set(['shader-f16', 'subgroups', 'float32-filterable',
    'rg11b10ufloat-renderable', 'depth32float-stencil8', 'vendor-extra']);
  const limits = { maxComputeInvocationsPerWorkgroup: 128, maxComputeWorkgroupStorageSize: 8192 };
  const policy = { renderTargetFormats: ['rgba8unorm'], features: ['wave_ops'] };
  const caps = captureCapabilities(c, { features, limits }, { profileId: 'adapter', creationWhitelist: policy });
  assert.equal(caps.schema_version, 'capabilities.v1');
  assert.equal(caps.profile_id, 'adapter');
  assert.deepEqual(caps.supported_stages, ['cs', 'ps', 'vs']);
  assert.equal(caps.closed_feature_set, false);
  assert.deepEqual(caps.features, { native_16bit_types: true, wave_ops: true });
  assert.equal(caps.max_workgroup_invocations, 128);
  assert.equal(caps.max_shared_memory_bytes, 8192);
  assert.equal(caps.formats.RGBA32_FLOAT.filterable, true);
  assert.equal(caps.formats.RGBA16_FLOAT.blendable, true);
  assert.equal(caps.formats.D32_FLOAT_S8_UINT.depth_stencil, true);
  assert.equal(caps.formats.R11G11B10_FLOAT.renderable, true);
  policy.features.length = 0;
  caps.formats.RGBA16_FLOAT.renderable = false;
  assert.deepEqual(c.snapshot().capabilities.creation_whitelist,
    { render_target_formats: ['RGBA8_UNORM'], features: ['wave_ops'] });
  assert.equal(c.snapshot().capabilities.formats.RGBA16_FLOAT.renderable, true);
  const basic = c.captureCapabilities({ features: [] });
  assert.equal(basic.formats.R11G11B10_FLOAT.renderable, false);
  assert.equal(basic.formats.D32_FLOAT_S8_UINT.depth_stencil, false);
  assert.equal(basic.features.wave_ops, false);
  assert.equal(basic.max_workgroup_invocations, undefined);
  assert.equal(basic.creation_whitelist, undefined);
});

test('WebGL2 extension queries distinguish absent inventory, unsupported and supported', () => {
  const c = createShaderDumpCollector();
  const capabilities = { isWebGL2: true, floatFragmentTextures: true,
    floatVertexTextures: false, maxVertexUniforms: 512 };
  const caps = c.captureCapabilities({ capabilities });
  assert.equal(caps.backend, 'webgl2');
  assert.deepEqual(caps.supported_stages, ['ps', 'vs']);
  assert.equal(caps.formats.R11G11B10_FLOAT, undefined);
  assert.equal(caps.features.float_fragment_textures, true);
  assert.equal(caps.features.float_vertex_textures, false);
  assert.equal(caps.max_workgroup_invocations, undefined);
  const gl = { getExtension: name => name === 'EXT_color_buffer_float' ? {} : null };
  assert.equal(c.captureCapabilities({ capabilities, gl }).formats.R11G11B10_FLOAT.renderable, true);
  const base = c.captureCapabilities({ capabilities, extensions: { has: () => false } });
  assert.equal(base.formats.R11G11B10_FLOAT.renderable, false);
  assert.equal(base.formats.RGBA16_FLOAT.renderable, false);
  assert.equal(base.formats.D24_UNORM_S8_UINT.depth_stencil, true);
  assert.equal(c.captureCapabilities({ capabilities }, {
    extensions: ['EXT_color_buffer_float']
  }).formats.RGBA16_FLOAT.blendable, true);
});

test('supported extension inventory is read without enabling extensions', () => {
  const c = createShaderDumpCollector();
  const gl = { getSupportedExtensions: () => ['EXT_color_buffer_float'],
    getExtension: () => assert.fail('unnecessary extension mutation') };
  const caps = c.captureCapabilities({ capabilities: { isWebGL2: true }, getContext: () => gl });
  assert.equal(caps.formats.R11G11B10_FLOAT.renderable, true);
  gl.getSupportedExtensions = () => null;
  assert.equal(c.captureCapabilities({ capabilities: { isWebGL2: true }, gl })
    .formats.R11G11B10_FLOAT, undefined);
});

test('normalized capabilities retain only declared formats and validate nested records', () => {
  const c = createShaderDumpCollector();
  const input = { backend: 'webgpu', profile_id: 'host', features: { local: false },
    formats: { rgba8unorm: { renderable: true, storageWrite: false } },
    closed_feature_set: true, max_workgroup_invocations: 32, wave_sizes: [32, 64] };
  const caps = c.captureCapabilities(input);
  assert.deepEqual(caps.formats, { RGBA8_UNORM: { renderable: true, storage_write: false } });
  assert.equal(caps.closed_feature_set, true);
  for (const bad of [null, {}, { backend: 'vulkan' }, { capabilities: { isWebGL2: false } },
    { features: [false] }, { features: 'shader-f16' }, { limits: { maxComputeInvocationsPerWorkgroup: 0 } },
    ...[{ profile_id: ' ' }, { closed_feature_set: 0 }, { supported_stages: ['mesh'] },
      { features: { wave_ops: 1 } }, { formats: { X: {}, x: {} } }, { formats: { Y: { typo: true } } },
      { formats: { Y: { renderable: 'yes' } } }, { max_shared_memory_bytes: -1 },
      { wave_sizes: [3] }, { creation_whitelist: { bogus: [] } },
      { creation_whitelist: { features: [''] } }].map(v => ({ ...input, ...v }))]) {
    assert.throws(() => c.captureCapabilities(bad), TypeError);
  }
  assert.deepEqual(c.snapshot().capabilities, caps);
});

const rt = { width: 256, height: 64, format: 'rgba8unorm' };
test('pipeline captures Three.js attachments, blend, depth, signed rectangles and composition', () => {
  const c = createShaderDumpCollector();
  const pipeline = capturePipelineState(c, {
    renderTargets: [rt, { width: 256, height: 64, texture: { format: 1023, type: 1016 } }],
    depthStencil: { format: 'depth32float', width: 256, height: 64, depthWrite: false, depthTest: true },
    material: { blending: 1, transparent: true, premultipliedAlpha: true },
    renderer: { outputColorSpace: 'srgb-linear' },
    viewport: { x: 0, y: 0, z: 256, w: 64 }, scissorTest: true,
    scissor: { dynamic: true, x: { min: -1, max: 8 }, y: 0, width: 0, height: 32 },
    skipDrawOnEmptyIntersection: true, transparentRoot: true, host_verified: true
  }, { pipelineId: 'draw' });
  assert.equal(pipeline.schema_version, 'pipeline_state.v1');
  assert.equal(pipeline.pipeline_id, 'draw');
  assert.equal(pipeline.host_verified, false);
  assert.deepEqual(pipeline.render_targets.map(t => t.format), ['RGBA8_UNORM', 'RGBA16_FLOAT']);
  assert.deepEqual(pipeline.render_targets[0].blend, { enabled: true, src_color: 'one',
    dst_color: 'one_minus_src_alpha', premultiplied_alpha: true });
  assert.equal(pipeline.render_targets[1].color_space, 'linear');
  assert.equal(pipeline.depth_stencil.depth_write, false);
  assert.equal(pipeline.viewport.width, 256);
  assert.equal(pipeline.scissor.x.min, -1);
  assert.equal(pipeline.scissor.skip_draw_on_empty_intersection, true);
  assert.deepEqual(pipeline.composition, { transparent_root: true, presentation_path: 'unknown' });
  const p = c.capturePipelineState({ renderTarget: rt, viewport: { dynamic: true }, scissorTest: true });
  assert.deepEqual(p.scissor, { dynamic: true });
  assert.deepEqual(p.viewport, { dynamic: true });
  const disabled = c.capturePipelineState({ renderTarget: rt, scissor: [0, 0, 1, 1],
    scissorTest: false, blend: { enabled: false }, transparentRoot: true,
    presentationPath: 'offscreen_unpremultiply' });
  assert.equal(disabled.scissor, undefined);
  assert.equal(disabled.composition.presentation_path, 'offscreen_unpremultiply');
  assert.equal(disabled.render_targets[0].blend.enabled, false);
});

test('numeric attachment types and explicit composition requirements survive normalization', () => {
  const c = createShaderDumpCollector();
  const p = c.capturePipelineState({
    renderTarget: { width: 2, height: 3, textures: [
      { format: 1023, type: 1009, colorSpace: 'srgb' },
      { format: 1022, type: 35899 }
    ] },
    material: { blending: 'NormalBlending', transparent: false },
    composition: { transparent_root: true, presentation_path: 'offscreen_premultiplied',
      require_offscreen_unpremultiply_for_transparent_root: false }
  });
  assert.deepEqual(p.render_targets.map(t => t.format), ['RGBA8_UNORM_SRGB', 'R11G11B10_FLOAT']);
  assert.equal(p.render_targets[0].blend.enabled, false);
  assert.equal(p.composition.require_offscreen_unpremultiply_for_transparent_root, false);
  assert.throws(() => c.capturePipelineState({ renderTarget: rt, skipDrawOnEmptyIntersection: true,
    scissor: { dynamic: true, skipDrawOnEmptyIntersection: false } }), TypeError);
});

test('invalid pipeline state never replaces a successful capture', () => {
  const c = createShaderDumpCollector();
  const good = c.capturePipelineState({ renderTarget: rt });
  for (const bad of [null, {}, { renderTargets: [rt, { ...rt, slot: 0 }] },
    ...[{ slot: 8 }, { width: -1 }, { height: 1.2 }, { writeMask: 16 }, { format: '' },
      { format: 1023 }, { colorSpace: 'weird' }, { blend: { enabled: 1 } }].map(v =>
      ({ renderTarget: { ...rt, ...v } })),
    { scissorTest: 'yes' }, { viewport: { x: 3 } }, { depthStencil: rt },
    { scissor: { dynamic: true, x: { max: 0 } } }, { transparentRoot: true, presentationPath: 'guess' }]) {
    assert.throws(() => c.capturePipelineState(bad), TypeError);
  }
  assert.deepEqual(c.snapshot().pipelineState, good);
});

test('explicit and tag-derived inventories preserve assignments and reject ambiguity', () => {
  const c = createShaderDumpCollector();
  c.captureWGSL(wgsl, { variantTags: ['MODE=low', 'DEBUG', 'T=A=B'] });
  const tags = exportVariantManifest(c, { manifestId: 'inferred' });
  assert.deepEqual(tags.variants[0].values, { MODE: 'low', T: 'A=B' });
  assert.deepEqual(c.snapshot().variantManifest, tags);
  const row = captureVariant(c, { MODE: 'high' }, { id: 'a' });
  row.values.MODE = 'mutated';
  c.captureVariant([['MODE', 'low']]);
  const explicit = c.exportVariantManifest({ manifestId: 'explicit' });
  assert.deepEqual(explicit, { schema_version: 'variant_manifest.v1', manifest_id: 'explicit',
    variants: [{ id: 'a', values: { MODE: 'high' } }, { values: { MODE: 'low' } }] });
  for (const bad of [{}, { x: ' ' }, { x: 1 }, { '1key': 'v' }, { 'a b': 'v' },
    [['x', 'a'], ['x', 'b']]]) assert.throws(() => c.captureVariant(bad), TypeError);
  assert.throws(() => c.captureVariant({ MODE: 'low' }, { id: 'a' }), TypeError);
  c.captureWGSL(wgsl, { variantTags: ['MODE=low', 'MODE=high'] });
  assert.throws(() => c.exportVariantManifest({ fromTags: true }), TypeError);
  assert.deepEqual(c.snapshot().variantManifest, explicit);
});

test('exclusive sidecar creation publishes the shader index last', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'sv-web-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const c = createShaderDumpCollector();
  c.captureWGSL(wgsl);
  c.captureCapabilities({ features: [] });
  c.capturePipelineState({ renderTarget: rt });
  c.captureVariant({ STYLE: 'base' });
  const index = await c.writeTo(join(dir, 'ok'));
  assert.equal(index, join(dir, 'ok', 'manifest.json'));
  for (const [file, key] of [['capabilities', 'capabilities'], ['pipeline_state', 'pipelineState'],
    ['variant_manifest', 'variantManifest']]) {
    assert.deepEqual(JSON.parse(await readFile(join(dir, 'ok', file + '.json'))), c.snapshot()[key]);
  }
  const occupied = join(dir, 'pipeline_state.json');
  await writeFile(occupied, 'original');
  await assert.rejects(c.writeTo(dir), { code: 'EEXIST' });
  assert.equal(await readFile(occupied, 'utf8'), 'original');
  await assert.rejects(readFile(join(dir, 'manifest.json')), { code: 'ENOENT' });
});
