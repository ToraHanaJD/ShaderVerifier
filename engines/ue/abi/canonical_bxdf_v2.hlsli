// =============================================================================
// canonical_bxdf_v2.hlsli  [Direct lighting and transmission records]
// Unreal Engine 5.x offline verification ABI
//
// Supported shading models (ClearCoat, TwoSidedFoliage, Cloth, Subsurface,
// SubsurfaceProfile/SSSBxDF, PreintegratedSkin, Eye, Anisotropic, Hair).
//
//
// DXIL resource bindings
//   SRV t0, space0 : ByteAddressBuffer   (RawBuffer, stride 160 bytes / sample)
//   UAV u0, space0 : RWByteAddressBuffer (RawBuffer, stride  80 bytes / sample)
// Optional LUT bindings (ONLY for LUT-backed SubsurfaceProfile / PreintegratedSkin):
//   SRV t1, space0 : Texture2D<float4>   (Deterministic proxy LUT, explicit boundary)
//   SMP s0, space0 : SamplerState        (Linear Clamp)
//
// 160/80 are software record sizes; RAW SRV/UAV descriptors count 4-byte words
// (40 input uint32 words, 20 output uint32 words per sample).
// =============================================================================

#ifndef SV_CANONICAL_BXDF_V2_HLSLI
#define SV_CANONICAL_BXDF_V2_HLSLI

#ifdef CANONICAL_BXDF_V2_INPUT_CBV
    #error BxDF v2 implements only the t0/u0 RawBuffer ABI
#endif

#define CANONICAL_BXDF_V2_SRV_BIND(slot) : register(slot, space0)
#define CANONICAL_BXDF_V2_UAV_BIND(slot) : register(slot, space0)
#define CANONICAL_BXDF_V2_TEX_BIND(slot) : register(slot, space0)
#define CANONICAL_BXDF_V2_SMP_BIND(slot) : register(slot, space0)

#define CANONICAL_BXDF_V2_ABI_VERSION      0x53564232u // 'SVB2'
#define CANONICAL_BXDF_V2_INPUT_STRIDE     160u        // 10 x 16 bytes (40 uint32 words)
#define CANONICAL_BXDF_V2_OUTPUT_STRIDE    80u         //  5 x 16 bytes (20 uint32 words)
#define CANONICAL_BXDF_V2_MIN_ROUGHNESS    0.02f       // Post-decode point-light floor

// -----------------------------------------------------------------------------
// Canonical Frame Conversion (UE Left-Handed +Z Up <-> Right-Handed +Y Up)
// Used for axis-dependent octahedral normal codecs (ClearCoat BottomNormal, Eye
// Iris/Caustic normals) per contracts/coord_and_uv.json (P = SwapYZ, P^-1 = P).
// -----------------------------------------------------------------------------
float3 CanonicalBxDFDir_UE_to_YUp(float3 dirUE)
{
    return dirUE.xzy;
}

float3 CanonicalBxDFDir_YUp_to_UE(float3 dirYUp)
{
    return dirYUp.xzy;
}

// -----------------------------------------------------------------------------
// Canonical 160-byte Input Record (40 uint32 words, rows 0..4 align with v1)
// -----------------------------------------------------------------------------
struct CanonicalBxDFInputV2
{
    // Row 0 (byte offset 0..15, words 0..3)
    float3 N;                     // Primary unit shading normal (or Hair tangent T)
    float  Roughness;             // Perceptual roughness (post-decode [0.02,1] or raw [0,1] for leaf ablation)

    // Row 1 (byte offset 16..31, words 4..7)
    float3 V;                     // Unit view direction (surface -> eye)
    float  Metallic;              // Metallic factor in [0,1] (or Hair Kajiya scatter scalar)

    // Row 2 (byte offset 32..47, words 8..11)
    float3 L;                     // Unit light direction (surface -> light; N.L < 0 valid for backlit models)
    float  Specular;              // Dielectric specular in [0,1] (0.5 -> F0 = 0.04)

    // Row 3 (byte offset 48..63, words 12..15)
    float3 BaseColor;             // Linear sRGB albedo in [0,1]^3
    float  Falloff;               // Punctual attenuation >= 0.0

    // Row 4 (byte offset 64..79, words 16..19)
    float3 FalloffColor;          // Linear HDR light radiance color >= 0.0
    float  SurfaceShadow;         // Direct surface visibility in [0,1]

    // Row 5 (byte offset 80..95, words 20..23)
    float4 CustomData4;           // Model-specific GBuffer CustomData4 (.x/.y/.z/.w in [0,1])

    // Row 6 (byte offset 96..111, words 24..27)
    float3 WorldTangent;          // Unit world tangent X (orthogonal to N for Anisotropic)
    float  Anisotropy;            // Anisotropy parameter in [-1,1]

    // Row 7 (byte offset 112..127, words 28..31)
    float3 SecondaryNormal;       // Unit secondary normal (ClearCoat BottomNormal or Eye Iris/Plane Normal)
    float  TransmissionShadow;    // Separate transmission visibility in [0,1] (UE Shadow.TransmissionShadow)

    // Row 8 (byte offset 128..143, words 32..35)
    float3 SubsurfaceColor;       // Linear subsurface / cloth fuzz color in [0,1]^3
    float  TransmissionThickness; // Normalized thickness / SSSShadow in [0,1]

    // Row 9 (byte offset 144..159, words 36..39)
    float  GBufferAO;             // GBuffer ambient occlusion in [0,1]
    float  Backlit;               // Hair Backlit or Eye IrisDistance in [0,1]
    uint   Checker;               // Checkerboard parity: 0u or 1u
    uint   Flags;                 // Explicit bitmask flags (0..255)
};

// -----------------------------------------------------------------------------
// Canonical 80-byte Output Record (20 uint32 words, unified physical interface)
// -----------------------------------------------------------------------------
struct CanonicalBxDFOutputV2
{
    // Row 0 (byte offset 0..15, lanes 0..3)
    float3 DirectDiffuse;         // Final post-shadow direct diffuse radiance
    float  NoL_Clamped;           // saturate(dot(N, L))

    // Row 1 (byte offset 16..31, lanes 4..7)
    float3 DirectSpecular;        // Final post-shadow direct specular radiance
    float  NoV_Clamped;           // saturate(abs(dot(N, V)) + 1e-5)

    // Row 2 (byte offset 32..47, lanes 8..11)
    float3 Transmission;          // Final post-shadow transmission radiance
    float  EnergyPreservation;    // Active energy preservation scalar (1.0 when EC=0, 1-F on UE Eye)

    // Row 3 (byte offset 48..63, lanes 12..15)
    float3 TotalDirect;           // DirectDiffuse + DirectSpecular + Transmission
    float  EffectiveRoughness;    // Roughness actually consumed (post-dispatcher clamp vs raw leaf)

    // Row 4 (byte offset 64..79, lanes 16..19)
    float3 AuxDiag;               // Model-specific diagnostic vector (F0 / Fuzz / Extracted Subsurface / Hair sinTheta)
    uint   AbiVersion;            // CANONICAL_BXDF_V2_ABI_VERSION (0x53564232u)
};

CanonicalBxDFInputV2 CanonicalLoadBxDFInputV2(ByteAddressBuffer inBuf, uint sampleIdx)
{
    uint baseByte = sampleIdx * CANONICAL_BXDF_V2_INPUT_STRIDE;
    float4 r0  = asfloat(inBuf.Load4(baseByte +   0u));
    float4 r1  = asfloat(inBuf.Load4(baseByte +  16u));
    float4 r2  = asfloat(inBuf.Load4(baseByte +  32u));
    float4 r3  = asfloat(inBuf.Load4(baseByte +  48u));
    float4 r4  = asfloat(inBuf.Load4(baseByte +  64u));
    float4 r5  = asfloat(inBuf.Load4(baseByte +  80u));
    float4 r6  = asfloat(inBuf.Load4(baseByte +  96u));
    float4 r7  = asfloat(inBuf.Load4(baseByte + 112u));
    float4 r8  = asfloat(inBuf.Load4(baseByte + 128u));
    uint4  r9u = inBuf.Load4(baseByte + 144u);

    CanonicalBxDFInputV2 o;
    o.N                     = r0.xyz;
    o.Roughness             = r0.w;
    o.V                     = r1.xyz;
    o.Metallic              = r1.w;
    o.L                     = r2.xyz;
    o.Specular              = r2.w;
    o.BaseColor             = r3.xyz;
    o.Falloff               = r3.w;
    o.FalloffColor          = r4.xyz;
    o.SurfaceShadow         = r4.w;
    o.CustomData4           = r5;
    o.WorldTangent          = r6.xyz;
    o.Anisotropy            = r6.w;
    o.SecondaryNormal       = r7.xyz;
    o.TransmissionShadow    = r7.w;
    o.SubsurfaceColor       = r8.xyz;
    o.TransmissionThickness = r8.w;
    o.GBufferAO             = asfloat(r9u.x);
    o.Backlit               = asfloat(r9u.y);
    o.Checker               = r9u.z;
    o.Flags                 = r9u.w;
    return o;
}

void CanonicalStoreBxDFOutputV2(RWByteAddressBuffer outBuf, uint sampleIdx, CanonicalBxDFOutputV2 v)
{
    uint baseByte = sampleIdx * CANONICAL_BXDF_V2_OUTPUT_STRIDE;
    outBuf.Store4(baseByte +  0u, asuint(float4(v.DirectDiffuse,  v.NoL_Clamped)));
    outBuf.Store4(baseByte + 16u, asuint(float4(v.DirectSpecular, v.NoV_Clamped)));
    outBuf.Store4(baseByte + 32u, asuint(float4(v.Transmission,   v.EnergyPreservation)));
    outBuf.Store4(baseByte + 48u, asuint(float4(v.TotalDirect,    v.EffectiveRoughness)));
    outBuf.Store4(baseByte + 64u, uint4(asuint(v.AuxDiag),        v.AbiVersion));
}

#endif // SV_CANONICAL_BXDF_V2_HLSLI
