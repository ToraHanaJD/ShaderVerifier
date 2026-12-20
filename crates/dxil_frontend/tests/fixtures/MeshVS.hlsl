cbuffer View : register(b0) { float4x4 LocalToClip; };
float4 MainVS(float3 p : POSITION) : SV_Position
{
    return mul(LocalToClip, float4(p, 1));
}
