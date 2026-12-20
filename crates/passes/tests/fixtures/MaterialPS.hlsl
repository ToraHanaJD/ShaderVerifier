#include "../../../../engines/ue/abi/canonical_mrt.hlsli"
CanonicalMRTOutput MainPS(float4 uv : TEXCOORD0)
{
    CanonicalMRTOutput result;
    result.MRT0_BaseColor_Metallic = float4(uv.x, 0.25, 0.5, 1.0);
#ifdef MUTATE
    result.MRT0_BaseColor_Metallic.r = 1.0;
#endif
    result.MRT1_WorldNormal_Roughness = float4(0, 0, 1, 0.5);
    result.MRT2_Emissive_Specular = float4(0, 0, 0, 0.25);
    result.MRT3_AO_ShadingModel_Mask = float4(1, 1, 1, 0);
    return result;
}
