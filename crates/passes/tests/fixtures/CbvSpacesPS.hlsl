#include "../../../../engines/ue/abi/canonical_mrt.hlsli"

cbuffer Color : register(b0, space0) { float4 color; }
cbuffer Surface : register(b0, space4) { float4 surface; }

CanonicalMRTOutput MainPS()
{
    CanonicalMRTOutput result;
    result.MRT0_BaseColor_Metallic = float4(color.x, surface.x, 0.5, 1);
    result.MRT1_WorldNormal_Roughness = float4(0, 0, 1, 0.5);
    result.MRT2_Emissive_Specular = float4(0, 0, 0, 0.25);
    result.MRT3_AO_ShadingModel_Mask = float4(1, 1, 1, 0);
    return result;
}
