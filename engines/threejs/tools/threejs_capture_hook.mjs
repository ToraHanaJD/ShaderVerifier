// Browser-safe at import time. Only writeTo() needs Node's filesystem.
const stages = { vertex: 'vs', fragment: 'ps', compute: 'cs', vs: 'vs', ps: 'ps', cs: 'cs' };

function check(ok, field) {
  if (!ok) throw new TypeError('Invalid ' + field);
}
function object(value, field) {
  check(value !== null && typeof value === 'object' && !Array.isArray(value), field);
  return value;
}
function text(value, field) {
  // JSON strings with unpaired UTF-16 surrogates cannot be read by serde_json.
  check(typeof value === 'string' && value.trim() && !/[\0\uD800-\uDFFF]/u.test(value), field);
  return value;
}
function bool(value, field) {
  check(typeof value === 'boolean', field);
  return value;
}
function integer(value, field, min = 0, max = Number.MAX_SAFE_INTEGER) {
  check(Number.isSafeInteger(value) && value >= min && value <= max, field);
  return value;
}
function unique(list, field, convert) {
  check(Array.isArray(list), field);
  const values = Array.from(list, convert);
  check(new Set(values).size === values.length, field);
  return values;
}
// Accept both JS and contract spellings without letting aliases hide conflicts.
function field(obj, name) {
  const camel = name.replace(/_([a-z])/g, (_, c) => c.toUpperCase());
  check(camel === name || obj[name] === undefined || obj[camel] === undefined, name);
  return obj[name] === undefined ? obj[camel] : obj[name];
}
function first(...values) {
  return values.find(v => v !== undefined);
}
function stageName(value) {
  check(typeof value === 'string' && Object.hasOwn(stages, value.toLowerCase()), 'stage');
  return stages[value.toLowerCase()];
}

const aliases = new Map(Object.entries({
  RGBA8: 'RGBA8_UNORM', RGBA8UNORM: 'RGBA8_UNORM', BGRA8UNORM: 'BGRA8_UNORM',
  SRGB8_ALPHA8: 'RGBA8_UNORM_SRGB', 'RGBA8UNORM-SRGB': 'RGBA8_UNORM_SRGB',
  'BGRA8UNORM-SRGB': 'BGRA8_UNORM_SRGB', RGBA16F: 'RGBA16_FLOAT', RGBA16FLOAT: 'RGBA16_FLOAT',
  RGBA32F: 'RGBA32_FLOAT', RGBA32FLOAT: 'RGBA32_FLOAT',
  R11F_G11F_B10F: 'R11G11B10_FLOAT', RG11B10UFLOAT: 'R11G11B10_FLOAT',
  DEPTH16UNORM: 'D16_UNORM', DEPTH_COMPONENT16: 'D16_UNORM',
  DEPTH32FLOAT: 'D32_FLOAT', DEPTH_COMPONENT32F: 'D32_FLOAT',
  DEPTH24_STENCIL8: 'D24_UNORM_S8_UINT', 'DEPTH32FLOAT-STENCIL8': 'D32_FLOAT_S8_UINT'
}));
function formatName(value) {
  const key = text(value, 'format').toUpperCase();
  check(/^[A-Z][A-Z0-9_-]*$/.test(key), 'format');
  return aliases.get(key) ?? key;
}
function whitelist(input) {
  const result = {};
  const formats = ['render_target_formats', 'sampled_formats', 'storage_read_formats',
    'storage_write_formats', 'depth_stencil_formats', 'blendable_formats'];
  for (const [key, values] of Object.entries(object(input, 'creation_whitelist'))) {
    const name = key.replace(/[A-Z]/g, c => '_' + c.toLowerCase());
    check((formats.includes(name) || name === 'features') && !Object.hasOwn(result, name), key);
    result[name] = unique(values, name, name === 'features' ? v => text(v, name) : formatName);
  }
  return result;
}

function hostFormats(input) {
  const result = {};
  for (const [key, caps] of Object.entries(object(input, 'formats'))) {
    const name = formatName(key);
    check(!Object.hasOwn(result, name), 'duplicate format');
    const flags = {};
    for (const [k, v] of Object.entries(object(caps, name))) {
      const flag = k.replace(/[A-Z]/g, c => '_' + c.toLowerCase());
      check(['renderable', 'sampleable', 'storage_read', 'storage_write', 'blendable',
        'filterable', 'depth_stencil'].includes(flag) && !Object.hasOwn(flags, flag), k);
      flags[flag] = bool(v, k);
    }
    result[name] = flags;
  }
  return result;
}

// An unavailable extension inventory differs from an explicitly empty one.
// In capabilities.v1 a missing flag on a *listed* format means false.
function extensions(source, options) {
  let ext = first(options.extensions, source.extensions, source.capabilities?.extensions);
  if (ext === undefined) {
    const gl = options.gl ?? source.gl ?? source.capabilities?.gl ?? source.getContext?.();
    if (gl == null) return () => undefined;
    if (typeof gl.getSupportedExtensions === 'function') {
      ext = gl.getSupportedExtensions();
      if (ext === null) return () => undefined;
    } else {
      check(typeof gl.getExtension === 'function', 'gl');
      return name => Boolean(gl.getExtension(name));
    }
  }
  if (ext !== undefined) {
    if (Array.isArray(ext) || ext instanceof Set) {
      const names = new Set(Array.from(ext, v => text(v, 'extension')));
      return name => names.has(name);
    }
    object(ext, 'extensions');
    if (typeof ext.has === 'function') return name => bool(ext.has(name), name);
    if (typeof ext.get === 'function') return name => Boolean(ext.get(name));
    return name => Object.hasOwn(ext, name) ? bool(ext[name], name) : undefined;
  }
  return () => undefined;
}

function standardFormats(gpu, has) {
  const color = (renderable = true, blendable = renderable, filterable = true) =>
    ({ renderable, blendable, filterable, sampleable: true });
  const depth = { depth_stencil: true, sampleable: true };
  const result = {
    RGBA8_UNORM: color(), RGBA8_UNORM_SRGB: color(),
    D16_UNORM: depth, D32_FLOAT: depth
  };
  if (gpu) {
    result.BGRA8_UNORM = color();
    result.BGRA8_UNORM_SRGB = color();
    result.RGBA16_FLOAT = color();
    result.DEPTH24PLUS = depth;
    result['DEPTH24PLUS-STENCIL8'] = depth;
    for (const key of ['RGBA8_UNORM', 'RGBA16_FLOAT']) result[key].storage_write = true;
    if (has('float32-filterable') !== undefined) {
      for (const key of ['R32_FLOAT', 'RG32_FLOAT', 'RGBA32_FLOAT']) {
        result[key] = { ...color(true, has('float32-blendable'), has('float32-filterable')),
          storage_write: true };
      }
      result.D32_FLOAT_S8_UINT = { depth_stencil: has('depth32float-stencil8'),
        sampleable: has('depth32float-stencil8') };
    }
  } else {
    result.D24_UNORM_S8_UINT = depth;
    const float = has('EXT_color_buffer_float');
    const half = has('EXT_color_buffer_half_float');
    if (float || half || (float === false && half === false)) {
      result.RGBA16_FLOAT = color(float || half);
    }
    if (float !== undefined) {
      result.RGBA32_FLOAT = color(float, float && has('EXT_float_blend') === true,
        has('OES_texture_float_linear') === true);
    }
  }
  const packed = has(gpu ? 'rg11b10ufloat-renderable' : 'EXT_color_buffer_float');
  if (packed !== undefined) result.R11G11B10_FLOAT = color(packed);
  return result;
}

function capabilitiesFor(source, options = {}) {
  object(source, 'source');
  object(options, 'options');
  const read = name => first(field(options, name), field(source, name));
  const renderer = source.capabilities;
  const raw = source.features;
  const iterable = raw != null && typeof raw !== 'string' && typeof raw[Symbol.iterator] === 'function';
  const backend = first(read('backend'), renderer !== undefined ? 'webgl2' :
    iterable || source.limits?.maxComputeInvocationsPerWorkgroup !== undefined ||
    source.limits?.maxComputeWorkgroupStorageSize !== undefined ? 'webgpu' : undefined);
  check(backend === 'webgpu' || backend === 'webgl2', 'backend');
  const gpu = backend === 'webgpu';
  check(source.schema_version === undefined || source.schema_version === 'capabilities.v1', 'schema');
  const features = new Map();
  let has = () => undefined;
  if (renderer !== undefined) {
    check(!gpu && renderer?.isWebGL2 === true, 'WebGL2 capabilities');
    for (const key of ['float_fragment_textures', 'float_vertex_textures']) {
      const value = field(renderer, key);
      if (value !== undefined) features.set(key, bool(value, key));
    }
    if (renderer.maxVertexUniforms !== undefined) integer(renderer.maxVertexUniforms, 'maxVertexUniforms');
  }
  if (iterable) {
    check(gpu, 'WebGPU features');
    const names = new Set(Array.from(raw, v => text(v, 'GPU feature')));
    has = name => names.has(name);
    features.set('native_16bit_types', has('shader-f16'));
    features.set('wave_ops', has('subgroups'));
  } else if (raw !== undefined) {
    for (const [k, v] of Object.entries(object(raw, 'features'))) {
      features.set(text(k, 'feature'), bool(v, k));
    }
  }
  if (!gpu) has = extensions(source, options);
  const stages = gpu ? ['cs', 'ps', 'vs'] : ['ps', 'vs'];
  const supported = unique(first(read('supported_stages'), stages), 'supported_stages', stageName);
  check(supported.every(s => stages.includes(s)), 'supported_stages');
  const result = {
    schema_version: 'capabilities.v1',
    profile_id: text(first(read('profile_id'), 'threejs_' + backend), 'profile_id'),
    backend, supported_stages: supported,
    closed_feature_set: bool(first(read('closed_feature_set'), false), 'closed_feature_set'),
    closed_format_set: bool(first(read('closed_format_set'), false), 'closed_format_set'),
    features: Object.fromEntries(features),
    formats: source.formats === undefined ? standardFormats(gpu, has) : hostFormats(source.formats)
  };
  const limits = object(first(source.limits, {}), 'limits');
  for (const [key, api, min] of [
    ['max_workgroup_invocations', 'maxComputeInvocationsPerWorkgroup', 1],
    ['max_shared_memory_bytes', 'maxComputeWorkgroupStorageSize', 0]
  ]) {
    const value = first(read(key), limits[api]);
    if (value !== undefined) result[key] = integer(value, key, min);
  }
  if (read('wave_sizes') !== undefined) {
    result.wave_sizes = unique(read('wave_sizes'), 'wave_sizes', v => {
      integer(v, 'wave size', 4, 0xffffffff);
      check((v & (v - 1)) === 0, 'wave size');
      return v;
    });
  }
  if (read('max_shader_model') !== undefined) {
    const model = text(read('max_shader_model'), 'max_shader_model');
    check(/^\d+\.\d+$/.test(model) && model.split('.').every(n => Number(n) <= 0xffffffff), 'shader model');
    result.max_shader_model = model;
  }
  const policy = read('creation_whitelist');
  if (policy !== undefined) result.creation_whitelist = whitelist(policy);
  return result;
}

function rect(input, scissor = false) {
  const value = Array.isArray(input)
    ? { x: input[0], y: input[1], width: input[2], height: input[3] }
    : object(input, 'rectangle');
  if (Array.isArray(input)) check(input.length === 4, 'rectangle');
  const result = {};
  if (value.dynamic !== undefined) result.dynamic = bool(value.dynamic, 'dynamic');
  for (const [axis, n] of Object.entries({ x: value.x, y: value.y,
    width: first(value.width, value.z), height: first(value.height, value.w) })) {
    if (n === undefined && result.dynamic) continue;
    const signed = v => integer(v, axis, Number.MIN_SAFE_INTEGER);
    result[axis] = typeof n === 'number' ? signed(n) : { min: signed(n?.min), max: signed(n?.max) };
  }
  const skip = field(value, 'skip_draw_on_empty_intersection');
  if (scissor && skip !== undefined) result.skip_draw_on_empty_intersection = bool(skip, 'skipDraw');
  return result;
}

function blendState(target, state, material) {
  const explicit = first(target.blend, state.blend, material.blend);
  const mode = first(target.blending, state.blending, material.blending);
  if (explicit === undefined && mode === undefined) return undefined;
  const input = explicit === undefined || typeof explicit === 'boolean' ? {} : object(explicit, 'blend');
  const premul = first(...[input, target, state, material].map(o => field(o, 'premultiplied_alpha')));
  const result = {};
  if (premul !== undefined) result.premultiplied_alpha = bool(premul, 'premultipliedAlpha');
  if (explicit !== undefined) {
    result.enabled = bool(typeof explicit === 'boolean' ? explicit : input.enabled, 'blend.enabled');
    for (const k of ['src_color', 'dst_color', 'color_op', 'src_alpha', 'dst_alpha', 'alpha_op']) {
      const v = field(input, k);
      if (v !== undefined) result[k] = text(v, k);
    }
  } else {
    const modes = ['NoBlending', 'NormalBlending', 'AdditiveBlending', 'SubtractiveBlending',
      'MultiplyBlending', 'CustomBlending'];
    const index = typeof mode === 'string' ? modes.indexOf(mode) : mode;
    integer(index, 'blending', 0, modes.length - 1);
    result.enabled = index !== 0 && !(index === 1 && material.transparent === false);
    if (result.enabled && index === 1 && premul !== undefined) {
      result.src_color = premul ? 'one' : 'src_alpha';
      result.dst_color = 'one_minus_src_alpha';
    }
  }
  return result;
}

function attachmentFormat(target, texture) {
  const format = first(target.format, texture.internalFormat ?? undefined, texture.format);
  if (typeof format === 'string') return formatName(format);
  // Three.js numeric pixel formats require a matching data type.
  const type = first(target.type, texture.type);
  if (format === 1023) {
    if (type === 1009) {
      const space = first(field(target, 'color_space'), texture.colorSpace);
      check(space !== undefined, 'RGBA8 color space');
      return space === 'srgb' ? 'RGBA8_UNORM_SRGB' : 'RGBA8_UNORM';
    }
    if (type === 1016) return 'RGBA16_FLOAT';
    if (type === 1015) return 'RGBA32_FLOAT';
  }
  if (format === 1022 && type === 35899) return 'R11G11B10_FLOAT';
  throw new TypeError('Supply the resolved attachment format');
}

function dimensions(target) {
  return { width: integer(target.width, 'width', 1, 0xffffffff),
    height: integer(target.height, 'height', 1, 0xffffffff) };
}

function pipelineFor(state, options = {}) {
  object(state, 'pipeline');
  object(options, 'options');
  check(state.schema_version === undefined || state.schema_version === 'pipeline_state.v1', 'schema');
  const read = name => first(field(options, name), field(state, name));
  const material = object(first(state.material, {}), 'material');
  const renderer = object(first(state.renderer, {}), 'renderer');
  const result = {
    schema_version: 'pipeline_state.v1',
    pipeline_id: text(first(read('pipeline_id'), 'threejs_draw'), 'pipeline_id'),
    stage: stageName(first(read('stage'), 'ps')), host_verified: false, render_targets: []
  };
  if (read('host_verified') !== undefined) bool(read('host_verified'), 'host_verified');
  let targets = read('render_targets');
  const single = first(read('render_target'), targets === undefined ? renderer.renderTarget : undefined);
  check(single === undefined || targets === undefined, 'multiple target sources');
  if (single !== undefined) {
    object(single, 'renderTarget');
    targets = single.textures === undefined ? [single] :
      single.textures.map(texture => ({ width: single.width, height: single.height, texture,
        blend: single.blend, writeMask: field(single, 'write_mask') }));
  }
  const slots = new Set();
  if (targets !== undefined) {
    check(Array.isArray(targets), 'renderTargets');
    for (const [i, target] of targets.entries()) {
      object(target, 'render target');
      const texture = object(first(target.texture, {}), 'texture');
      const slot = integer(first(target.slot, i), 'slot', 0, 7);
      check(!slots.has(slot), 'duplicate slot');
      slots.add(slot);
      const rt = { slot, format: attachmentFormat(target, texture), ...dimensions(target) };
      const mask = field(target, 'write_mask');
      if (mask !== undefined) rt.write_mask = integer(mask, 'writeMask', 0, 15);
      else if (material.colorWrite !== undefined) rt.write_mask = bool(material.colorWrite, 'colorWrite') ? 15 : 0;
      const space = first(field(target, 'color_space'), texture.colorSpace, read('color_space'),
        read('output_color_space'), renderer.outputColorSpace);
      if (space !== undefined && space !== '') {
        check(['srgb', 'srgb-linear', 'linear'].includes(space), 'colorSpace');
        rt.color_space = space === 'srgb-linear' ? 'linear' : space;
      }
      const blend = blendState(target, state, material);
      if (blend !== undefined) rt.blend = blend;
      result.render_targets.push(rt);
    }
  }
  const ds = read('depth_stencil');
  if (ds !== undefined) {
    result.depth_stencil = {
      format: formatName(ds.format), ...dimensions(ds),
      depth_write: bool(first(field(ds, 'depth_write'), material.depthWrite), 'depthWrite'),
      depth_test: bool(first(field(ds, 'depth_test'), material.depthTest), 'depthTest')
    };
  }
  const viewport = first(read('viewport'), single?.viewport, renderer.viewport);
  if (viewport !== undefined) result.viewport = rect(viewport);
  const scissorTest = first(read('scissor_test'), single?.scissorTest, renderer.scissorTest);
  const scissor = first(read('scissor'), single?.scissor, renderer.scissor);
  if (scissorTest !== undefined) bool(scissorTest, 'scissorTest');
  if (scissorTest || (scissor !== undefined && scissorTest !== false)) {
    result.scissor = rect(first(scissor, { dynamic: true }), true);
    const skip = read('skip_draw_on_empty_intersection');
    if (skip !== undefined) {
      const local = result.scissor.skip_draw_on_empty_intersection;
      check(local === undefined || local === skip, 'conflicting skipDraw');
      result.scissor.skip_draw_on_empty_intersection = bool(skip, 'skipDraw');
    }
  }
  const composition = object(first(state.composition, {}), 'composition');
  const transparent = first(read('transparent_root'), field(composition, 'transparent_root'));
  const path = first(read('presentation_path'), field(composition, 'presentation_path'));
  if (transparent !== undefined || path !== undefined || state.composition !== undefined) {
    const presentation = first(path, 'unknown');
    check(['unknown', 'offscreen_unpremultiply', 'offscreen_premultiplied',
      'direct_present'].includes(presentation), 'presentationPath');
    result.composition = { transparent_root: bool(transparent, 'transparentRoot'),
      presentation_path: presentation };
    const key = 'require_offscreen_unpremultiply_for_transparent_root';
    const require = first(read(key), field(composition, key));
    if (require !== undefined) result.composition[key] = bool(require, key);
  }
  check(result.render_targets.length || result.depth_stencil || result.viewport ||
    result.scissor || result.composition, 'empty pipeline');
  return result;
}

function assignment(values, id) {
  const pairs = values instanceof Map || Array.isArray(values)
    ? values : Object.entries(object(values, 'variant'));
  const axes = new Map();
  for (const pair of pairs) {
    check(Array.isArray(pair) && pair.length === 2, 'variant pair');
    const [key, value] = pair;
    check(typeof key === 'string' && /^[a-zA-Z_][a-zA-Z0-9_.-]*$/.test(key) && !axes.has(key), 'axis');
    axes.set(key, text(value, 'axis value'));
  }
  check(axes.size, 'empty variant');
  const result = { values: Object.fromEntries(axes) };
  if (id !== undefined) result.id = text(id, 'variant id');
  return result;
}

export function createShaderDumpCollector() {
  const entries = [];
  const sources = new Map();
  const variants = [];
  let capabilities = null;
  let pipelineState = null;
  let manifestId = 'threejs_variants';
  let deriveTags = false;

  function captureCapabilities(source, options) {
    capabilities = capabilitiesFor(source, options);
    return structuredClone(capabilities);
  }

  function capturePipelineState(state, options) {
    pipelineState = pipelineFor(state, options);
    return structuredClone(pipelineState);
  }

  function captureVariant(values, options = {}) {
    object(options, 'options');
    const row = assignment(values, options.id);
    check(row.id === undefined || !variants.some(v => v.id === row.id), 'duplicate variant id');
    manifestId = text(first(field(options, 'manifest_id'), manifestId), 'manifest_id');
    variants.push(row);
    deriveTags = false;
    return structuredClone(row);
  }

  function manifestFor(id, fromTags) {
    const rows = fromTags ? entries.map(entry => {
      const pairs = [];
      for (const tag of entry.variant_tags) {
        const split = tag.indexOf('=');
        if (split !== -1) pairs.push([tag.slice(0, split), tag.slice(split + 1)]);
      }
      return assignment(pairs, entry.path);
    }) : structuredClone(variants);
    check(rows.length, 'empty variant manifest');
    return { schema_version: 'variant_manifest.v1', manifest_id: id, variants: rows };
  }

  function exportVariantManifest(options = {}) {
    object(options, 'options');
    const id = text(first(field(options, 'manifest_id'), manifestId), 'manifest_id');
    const fromTags = bool(first(options.fromTags, variants.length === 0), 'fromTags');
    const result = manifestFor(id, fromTags);
    manifestId = id;
    deriveTags = fromTags;
    return result;
  }

  function add(source, ext, { name, logicalName, stage, entryPoint, variantTags = [] } = {}) {
    if (typeof source !== 'string' || !source.trim()) throw new TypeError('Missing shader source');
    if (stage !== undefined && !Object.hasOwn(stages, stage)) throw new TypeError('Invalid shader stage');
    if (!Array.isArray(variantTags) || variantTags.some(t => typeof t !== 'string')) {
      throw new TypeError('variantTags must contain strings');
    }
    const id = String(entries.length).padStart(5, '0');
    const path = 'shaders/' + id + '.' + ext;
    const entry = {
      path, logical_name: logicalName ?? name ?? 'shader_' + id,
      platform: ext === 'wgsl' ? 'WebGPU' : 'WebGL2',
      variant_tags: [...new Set(variantTags)].sort()
    };
    if (stage !== undefined) entry.stage = stages[stage];
    if (entryPoint) entry.entry_point = entryPoint;
    sources.set(path, source);
    entries.push(entry);
    return structuredClone(entry);
  }

  function captureWGSL(source, options) {
    if (typeof source === 'object' && source) return add(source.source ?? source.code, 'wgsl', source);
    return add(source, 'wgsl', options);
  }

  function captureWebGLProgram(gl, program, options = {}) {
    let vertexShader, fragmentShader;
    if (typeof gl?.getAttachedShaders === 'function') {
      for (const shader of gl.getAttachedShaders(program) ?? []) {
        const type = gl.getShaderParameter(shader, gl.SHADER_TYPE);
        if (type === gl.VERTEX_SHADER) vertexShader = gl.getShaderSource(shader);
        if (type === gl.FRAGMENT_SHADER) fragmentShader = gl.getShaderSource(shader);
      }
    } else {
      ({ vertexShader, fragmentShader } = gl);
      options = gl;
    }
    if (![vertexShader, fragmentShader].every(s => typeof s === 'string' && s.trim())) {
      throw new TypeError('Need both linked shader sources');
    }
    const name = options.name ?? 'program_' + entries.length;
    return [
      add(vertexShader, 'vert', { ...options, name, stage: 'vs' }),
      add(fragmentShader, 'frag', { ...options, name, stage: 'ps' })
    ];
  }

  function snapshot() {
    return {
      manifest: { schema_version: 'shader_dump.v1', engine: 'threejs', entries: structuredClone(entries) },
      files: Object.fromEntries(sources),
      capabilities: structuredClone(capabilities),
      pipelineState: structuredClone(pipelineState),
      variantManifest: deriveTags || variants.length ? manifestFor(manifestId, deriveTags) : null
    };
  }

  async function writeTo(directory) {
    const fs = await import('node:fs/promises');
    const { join } = await import('node:path');
    const { manifest, files, capabilities, pipelineState, variantManifest } = snapshot();
    if (!manifest.entries.length) throw new Error('Empty shader dump');
    await fs.mkdir(directory, { recursive: true });
    await fs.mkdir(join(directory, 'shaders'));
    for (const [file, text] of Object.entries(files)) {
      await fs.writeFile(join(directory, file), text, { flag: 'wx' });
    }
    // Publish the index last, only once every referenced file is complete.
    for (const [name, value] of [
      ['capabilities.json', capabilities], ['pipeline_state.json', pipelineState],
      ['variant_manifest.json', variantManifest], ['manifest.json', manifest]
    ]) {
      if (value !== null) {
        await fs.writeFile(join(directory, name), JSON.stringify(value, null, 2) + '\n', { flag: 'wx' });
      }
    }
    return join(directory, 'manifest.json');
  }
  return { captureWebGLProgram, captureWGSL, captureCapabilities, capturePipelineState,
    captureVariant, exportVariantManifest, snapshot, writeTo };
}

export function captureWGSL(collector, ...args) {
  return collector.captureWGSL(...args);
}

export function captureWebGLProgram(collector, ...args) {
  return collector.captureWebGLProgram(...args);
}

export function captureCapabilities(collector, ...args) {
  return collector.captureCapabilities(...args);
}

export function capturePipelineState(collector, ...args) {
  return collector.capturePipelineState(...args);
}

export function captureVariant(collector, ...args) {
  return collector.captureVariant(...args);
}

export function exportVariantManifest(collector, ...args) {
  return collector.exportVariantManifest(...args);
}
