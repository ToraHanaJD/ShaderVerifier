#version 300 es
precision highp float;
in vec2 uv;
out vec4 fragColor;
#line 64 "res://compat/tonemap.frag"
void main() {
    vec3 sky = vec3(uv.x, uv.y, 0.25);
    fragColor = vec4(sky * 0.5, 1.0);
}
