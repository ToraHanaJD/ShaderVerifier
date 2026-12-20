@fragment
fn shade(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    if (uv.x > 0.0) {
        return vec4<f32>(dpdx(uv.x));
    }
    return vec4<f32>(uv, 0.25, 1.0);
}
