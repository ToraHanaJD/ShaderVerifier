@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@fragment
fn shade(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    if (uv.x > 0.0) {
        return textureSample(tex, smp, uv);
    }
    return vec4<f32>(uv, 0.25, 1.0);
}
