Texture2D<float4> Albedo : register(t0);
SamplerState SurfaceSampler : register(s0);
float4 MainPS(float2 uv : TEXCOORD0) : SV_Target0
{
    float4 c = Albedo.Sample(SurfaceSampler, uv);
    return c.a < 0.5 ? float4(0,0,0,1) : c;
}
