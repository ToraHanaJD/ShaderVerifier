#version 300 es
precision highp float;
in float vFogDepth;
in vec3 vNormal;
uniform float fogNear;
uniform float fogFar;
out vec4 outColor;
#line 37 "ShaderChunk/lights_physical_fragment.glsl"
void main() {
    vec3 diffuseColor = vec3(0.6, 0.5, 0.2);
    float roughness = 0.45;
    vec3 outgoingLight = diffuseColor * vNormal.z + vec3(0.04 * (1.0 - roughness));
#line 18 "ShaderChunk/fog_fragment.glsl"
    float fogFactor = (vFogDepth - fogNear) / (fogFar - fogNear);
    vec3 fogColor = vec3(0.7, 0.8, 0.9);
    outColor = vec4(outgoingLight + (fogColor - outgoingLight) * fogFactor, 1.0);
}
