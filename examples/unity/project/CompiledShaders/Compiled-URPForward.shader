Shader "Universal Render Pipeline/ForwardTile" {
SubShader {
Pass {
Name "UniversalForward"
Keywords: _MAIN_LIGHT_SHADOWS _ADDITIONAL_LIGHTS FOG_LINEAR
#ifdef SHADER_API_GLES3
#version 300 es
precision highp float;
#ifdef VERTEX
layout(location = 0) in vec3 positionOS;
void main() { gl_Position = vec4(positionOS, 1.0); }
#endif
#ifdef FRAGMENT
uniform highp vec4 _ScreenParams;
out vec4 color;
#line 112 "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Screen.hlsl"
void main() {
    float texel = 1.0 / _ScreenParams.x;
    color = vec4(texel, 0.5, 0.25, 1.0);
}
#endif
#endif
Keywords: _LIGHT_COOKIES _SCREEN_SPACE_OCCLUSION
#if defined(SHADER_API_METAL) && defined(FRAGMENT)
#include <metal_stdlib>
using namespace metal;
fragment float4 cookiePS() {
    float attenuation = 0.75f;
    return float4(0.25f, 0.5f, attenuation, 1.0f);
}
#endif
Keywords: _ADDITIONAL_LIGHTS FOG_EXP2
#if defined(SHADER_API_GLES3) && defined(FRAGMENT)
#version 300 es
precision highp float;
uniform float fogWidth;
out vec4 color;
#line 77 "Assets/Shaders/ForwardFog.hlsl"
void main() {
    float weight = 1.0 / fogWidth;
    color = vec4(weight);
}
#endif
}
}
}
