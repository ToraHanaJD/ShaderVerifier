// =============================================================================
// canonical_mrt_v2.hlsli  [Material interpolants and four render targets]
// Unreal Engine 5.x offline verification ABI
//
//
// Extensions over abi/canonical_mrt.hlsli:
//   1. 4 canonical UV sets (UVs01.xy/zw, UVs23.xy/zw) for CustomizedUVs & UV0..3.
//   2. Symbolic Canonical ShadingModel ID routing (CANONICAL_MRT_SM_*), never
//      comparing raw engine enum integers.
//   3. Up to 12 texture SRVs and 4 samplers.
//   4. TwoSided SV_IsFrontFace sign & Masked clip() semantics handled cleanly
//      at the Pixel Shader stage with hardware D32_FLOAT depth & dual-sentinel
//      clear verification.
//
// Coordinate Frame Contract (see contracts/coord_and_uv.json &
// contracts/ue_material_mrt_domain.json):
//   - WorldPos_UE_cm, WorldNormal_UE, WorldTangent_UE.xyz, and MRT1.rgb use
//     canonical UE Left-Handed Z-Up. SV_Position is raster space, never swizzled.
//   - Convert directions via P = SwapYZ (no unit scale); positions via P / 100.
//   - Convert Y-up world normals back to canonical UE Z-Up via P.
// =============================================================================

#ifndef SV_CANONICAL_MRT_V2_HLSLI
#define SV_CANONICAL_MRT_V2_HLSLI

#define CANONICAL_MRT_V2_ABI_VERSION 0x53564D32u // 'SVM2'
#define CANONICAL_MRT_V2_MAX_TEXTURES 12
#define CANONICAL_MRT_V2_MAX_SAMPLERS 4
#define CANONICAL_MRT_V2_VERTEX_STRIDE_BYTES 112u

#define CANONICAL_MRT_V2_TEX_BIND(slot)      : register(slot, space0)
#define CANONICAL_MRT_V2_SAMPLER_BIND(slot)  : register(slot, space0)
#define CANONICAL_MRT_V2_CBV_BIND(slot)      : register(slot, space0)
#define CANONICAL_MRT_V2_CBV_FIELD(slot_comp)

// -----------------------------------------------------------------------------
// Symbolic Canonical ShadingModel ID Codes (written to MRT3.b)
// Map symbolic UE shading models to canonical float IDs.
// -----------------------------------------------------------------------------
#define CANONICAL_MRT_SM_UNLIT               0.0f
#define CANONICAL_MRT_SM_DEFAULT_LIT         1.0f
#define CANONICAL_MRT_SM_SUBSURFACE          2.0f
#define CANONICAL_MRT_SM_PREINTEGRATED_SKIN  3.0f
#define CANONICAL_MRT_SM_CLEAR_COAT          4.0f
#define CANONICAL_MRT_SM_SUBSURFACE_PROFILE  5.0f
#define CANONICAL_MRT_SM_TWOSIDED_FOLIAGE    6.0f
#define CANONICAL_MRT_SM_HAIR                7.0f
#define CANONICAL_MRT_SM_CLOTH               8.0f
#define CANONICAL_MRT_SM_EYE                 9.0f
#define CANONICAL_MRT_SM_UNKNOWN            -1.0f

// -----------------------------------------------------------------------------
// Canonical Vertex-to-Pixel Interpolants v2 (UE Z-Up Frame, D3D12 Top-Left UV)
// -----------------------------------------------------------------------------
struct CanonicalVSToPS_V2
{
    float4 SvPosition      : SV_Position;
    float4 UVs01           : TEXCOORD0; // xy = canonical UV0, zw = canonical UV1
    float4 UVs23           : TEXCOORD1; // xy = canonical UV2, zw = canonical UV3
    float3 WorldPos_UE_cm  : TEXCOORD2; // World position in UE Left-Handed Z-Up (cm)
    float3 WorldNormal_UE  : TEXCOORD3; // Post-VS interpolant; not necessarily unit at the pixel
    float4 WorldTangent_UE : TEXCOORD4; // xyz interpolated; w = UV-island sign * instance determinant sign
    float4 VertexColor     : COLOR0;
};

// -----------------------------------------------------------------------------
// Canonical Unquantized Float32 4-MRT Output (4 x R32G32B32A32_FLOAT)
// -----------------------------------------------------------------------------
struct CanonicalMRTOutput_V2
{
    float4 MRT0_BaseColor_Metallic    : SV_Target0; // rgb = Linear BaseColor, a = Metallic
    float4 MRT1_WorldNormal_Roughness : SV_Target1; // rgb = Unit WorldNormal (Canonical UE Z-Up), a = Roughness
    float4 MRT2_Emissive_Specular     : SV_Target2; // rgb = Linear EmissiveColor, a = Specular
    float4 MRT3_AO_ShadingModel_Mask  : SV_Target3; // r = AmbientOcclusion, g = OpacityMask, b = Canonical ShadingModelID, a = Anisotropy
};

// -----------------------------------------------------------------------------
// Optional conversion to a Y-up frame in meters.
// Permutation P = [[1,0,0],[0,0,1],[0,1,0]], P^-1 = P, det(P) = -1, scale = 1/100
// -----------------------------------------------------------------------------
float3 CanonicalDir_UE_to_YUp_V2(float3 dirUE)
{
    return dirUE.xzy;
}

float3 CanonicalDir_YUp_to_UE_V2(float3 dirYUp)
{
    return dirYUp.xzy;
}

float4 CanonicalTangent_UE_to_YUp_V2(float4 tangentUE)
{
    return float4(tangentUE.xzy, tangentUE.w);
}

float3 CanonicalPos_UEcm_to_YUpMeters_V2(float3 posUEcm)
{
    return posUEcm.xzy * 0.01f;
}

float3 CanonicalPos_YUpMeters_to_UEcm_V2(float3 posYUpMeters)
{
    return posYUpMeters.xzy * 100.0f;
}

float CanonicalTwoSidedSign_V2(bool bIsFrontFace)
{
    return bIsFrontFace ? 1.0f : -1.0f;
}

#endif // SV_CANONICAL_MRT_V2_HLSLI
