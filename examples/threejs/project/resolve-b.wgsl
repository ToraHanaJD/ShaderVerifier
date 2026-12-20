@fragment
fn resolve(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let baseColor = vec3<f32>(uv.x, uv.y, 0.375);
    return vec4<f32>(baseColor, 1.0);
}
