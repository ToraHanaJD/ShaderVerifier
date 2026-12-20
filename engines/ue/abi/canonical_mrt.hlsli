// =============================================================================
// canonical_mrt.hlsli  [Raster interpolants and material outputs]
// Unreal Engine 5.x offline verification ABI
//
//
// Raster sampling uses implicit quad derivatives in the pixel shader.
//
// Coordinate Frame Contract (see contracts/coord_and_uv.json):
//   - WorldPos_UE_cm, WorldNormal_UE, WorldTangent_UE.xyz and MRT1.rgb use
//     canonical UE Z-Up. SV_Position is the raster position, never a world point.
//   - Convert directions via P=SwapYZ (no unit scale); positions via P/100.
//     MRT1 maps back with P. This is a common post-VS fixture, not a full VF draw.
//     Use the interpolated T,N as-is; build B per pixel and normalize the world
//     sum. UE also normalizes the whole tangent-space sample first (same direction
//     in real arithmetic). Opaque fixtures assume TwoSidedSign=+1 and split mirror seams.
// =============================================================================

#ifndef SV_CANONICAL_MRT_HLSLI
#define SV_CANONICAL_MRT_HLSLI

#define CANONICAL_MRT_TEX_BIND(slot)     : register(slot, space0)
#define CANONICAL_MRT_SAMPLER_BIND(slot) : register(slot, space0)
#define CANONICAL_MRT_CBV_BIND(slot)     : register(slot, space0)
#define CANONICAL_MRT_CBV_FIELD(slot_comp)

#define CANONICAL_MRT_SHADINGMODEL_UNLIT        0.0f
#define CANONICAL_MRT_SHADINGMODEL_DEFAULT_LIT  1.0f

// -----------------------------------------------------------------------------
// Canonical Vertex-to-Pixel Interpolants (UE Z-Up Frame, D3D12 Top-Left UV)
// -----------------------------------------------------------------------------
struct CanonicalVSToPS
{
    float4 SvPosition      : SV_Position;
    float4 UVs             : TEXCOORD0; // xy = canonical material UV0; map the correct UE set before filling zw
    float3 WorldPos_UE_cm  : TEXCOORD1; // World position in UE Left-Handed Z-Up (cm)
    float3 WorldNormal_UE  : TEXCOORD2; // Post-VS interpolant; not necessarily unit at the pixel
    float4 WorldTangent_UE : TEXCOORD3; // xyz interpolated; w = UV-island sign * instance determinant sign
    float4 VertexColor     : COLOR0;
};

// -----------------------------------------------------------------------------
// Canonical Unquantized Float32 MRT Output (4 x R32G32B32A32_FLOAT)
// Eliminates 8-bit/10-bit GBuffer quantization masking while testing full
// material graph, texture filtering / quad derivatives, normal decoding, and
// tangent-to-world basis alignment.
// -----------------------------------------------------------------------------
struct CanonicalMRTOutput
{
    float4 MRT0_BaseColor_Metallic    : SV_Target0; // rgb = Linear BaseColor, a = Metallic
    float4 MRT1_WorldNormal_Roughness : SV_Target1; // rgb = Unit WorldNormal (Canonical UE Z-Up), a = Roughness
    float4 MRT2_Emissive_Specular     : SV_Target2; // rgb = Linear EmissiveColor, a = Specular
    float4 MRT3_AO_ShadingModel_Mask  : SV_Target3; // r = AmbientOcclusion, g = OpacityMask, b = ShadingModelID, a = Anisotropy
};

// -----------------------------------------------------------------------------
// Optional conversion to a Y-up frame in meters.
// Permutation P = [[1,0,0],[0,0,1],[0,1,0]], P^-1 = P, det(P) = -1, scale = 1/100
// -----------------------------------------------------------------------------
float3 CanonicalDir_UE_to_YUp(float3 dirUE)
{
    return dirUE.xzy;
}

float3 CanonicalDir_YUp_to_UE(float3 dirYUp)
{
    return dirYUp.xzy;
}

float4 CanonicalTangent_UE_to_YUp(float4 tangentUE)
{
    // Retain world parity through the axis swap.
    return float4(tangentUE.xzy, tangentUE.w);
}

float3 CanonicalPos_UEcm_to_YUpMeters(float3 posUEcm)
{
    return posUEcm.xzy * 0.01f;
}

float3 CanonicalPos_YUpMeters_to_UEcm(float3 posYUpMeters)
{
    return posYUpMeters.xzy * 100.0f;
}

#endif // SV_CANONICAL_MRT_HLSLI
