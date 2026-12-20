Shader "Example/Water" {
SubShader {
Pass {
Keywords: FOG_ON WATER
#ifdef SHADER_API_GLES3
#version 300 es
precision highp float;
#ifdef VERTEX
void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }
#endif
#ifdef FRAGMENT
#line 81 "Assets/Water.shader"
out vec4 color;
void main() { color = vec4(0.25); }
#endif
#endif
#ifdef SHADER_API_METAL
#ifdef FRAGMENT
#include <metal_stdlib>
using namespace metal;
fragment float4 waterPS() { return float4(0.5f); }
#endif
#endif
Keywords: CLEAR
#ifdef SHADER_API_GLES3
#ifdef FRAGMENT
#version 300 es
precision highp float;
out vec4 color;
void main() { color = vec4(1.0); }
#endif
#endif
}
}
}
