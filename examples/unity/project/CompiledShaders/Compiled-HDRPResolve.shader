Shader "HDRP/ResolveLighting" {
SubShader {
Pass {
Name "ForwardOnly"
Keywords: LIGHTLOOP_TILE_PASS SHADOW_HIGH EVALUATE_SH_MIXED
#if defined(SHADER_API_D3D12) && defined(FRAGMENT)
#pragma fragment ResolvePS
#line 89 "Packages/com.unity.render-pipelines.high-definition/Runtime/Resolve.hlsl"
float4 ResolvePS(float2 uv : TEXCOORD0) : SV_Target {
    float3 diffuse = float3(uv, 0.25);
    return float4(diffuse, 1.0);
}
#endif
}
}
}
