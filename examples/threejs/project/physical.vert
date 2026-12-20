#version 300 es
precision highp float;
layout(location = 0) in vec3 position;
out float vFogDepth;
out vec3 vNormal;
#line 11 "ShaderChunk/begin_vertex.glsl"
void main() {
    vec3 transformed = position;
    gl_Position = vec4(transformed, 1.0);
    vNormal = vec3(0.0, 0.0, 1.0);
#line 8 "ShaderChunk/fog_vertex.glsl"
    vFogDepth = -transformed.z;
}
