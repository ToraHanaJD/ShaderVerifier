// =============================================================================
// canonical_bxdf.hlsli  [Punctual lighting input and output records]
// Unreal Engine 5.x offline verification ABI
//
//
// DXIL resource bindings
//   SRV t0, space0 : ByteAddressBuffer   (RawBuffer, stride 80 bytes / sample)
//   UAV u0, space0 : RWByteAddressBuffer (RawBuffer, stride 64 bytes / sample)
//
// 80/64 are software record sizes; RAW SRV/UAV descriptors count 4-byte words.
// Contract aliases are FP32 views of actual t0 byte offsets,
// not CBufferLoadLegacy register names. No CBV permutation is implemented.
// =============================================================================

#ifndef SV_CANONICAL_BXDF_HLSLI
#define SV_CANONICAL_BXDF_HLSLI

#ifdef CANONICAL_BXDF_INPUT_CBV
    #error Punctual lighting implements only the t0/u0 RawBuffer ABI
#endif

#define CANONICAL_BXDF_SRV_BIND(slot) : register(slot, space0)
#define CANONICAL_BXDF_UAV_BIND(slot) : register(slot, space0)

#define CANONICAL_BXDF_ABI_VERSION      0x53564231u // 'SVB1'
#define CANONICAL_BXDF_INPUT_STRIDE     80u         // 5 x float4 (80 bytes)
#define CANONICAL_BXDF_OUTPUT_STRIDE    64u         // 4 x float4 (64 bytes)
#define CANONICAL_MIN_ROUGHNESS         0.02f       // Post-decode point-light profile

// -----------------------------------------------------------------------------
// Canonical 80-byte Input Record (Physical Direct-Lighting Point Evaluation)
// -----------------------------------------------------------------------------
struct CanonicalBxDFInput
{
    // Row 0 (byte offset 0..15)
    float3 N;             // Unit shading normal in canonical frame
    float  Roughness;     // Linear perceptual roughness in [0.02, 1.0]

    // Row 1 (byte offset 16..31)
    float3 V;             // Unit view vector (surface -> eye)
    float  Metallic;      // Metallic factor in [0.0, 1.0]

    // Row 2 (byte offset 32..47)
    float3 L;             // Unit light direction (surface -> light)
    float  Specular;      // Dielectric specular scalar in [0.0, 1.0] (0.5 -> F0=0.04)

    // Row 3 (byte offset 48..63)
    float3 BaseColor;     // Linear sRGB albedo in [0.0, 1.0]^3
    float  Falloff;       // Punctual distance/spot attenuation >= 0.0

    // Row 4 (byte offset 64..79)
    float3 FalloffColor;  // Linear HDR light radiance color >= 0.0
    float  SurfaceShadow; // Direct surface shadow visibility in [0.0, 1.0]
};

// -----------------------------------------------------------------------------
// Canonical 64-byte Output Record (Unified Physical Radiance Interface)
//
// Output includes surface visibility and diffuse albedo.
// -----------------------------------------------------------------------------
struct CanonicalBxDFOutput
{
    // Row 0 (byte offset 0..15)
    float3 DirectDiffuse;      // Diffuse radiance contribution (includes DiffuseAlbedo/PI * NoL * Falloff * Color * Shadow)
    float  NoL_Clamped;        // saturate(dot(N, L))

    // Row 1 (byte offset 16..31)
    float3 DirectSpecular;     // Specular radiance contribution (includes GGX D*Vis*F * NoL * Falloff * Color * Shadow)
    float  NoV_Clamped;        // saturate(abs(dot(N, V)) + 1e-5)

    // Row 2 (byte offset 32..47)
    float3 TotalDirect;        // DirectDiffuse + DirectSpecular
    float  EnergyPreservation; // 1.0 when USE_ENERGY_CONSERVATION == 0

    // Row 3 (byte offset 48..63)
    float3 F0_Evaluated;       // ComputeF0(Specular, BaseColor, Metallic)
    uint   AbiVersion;         // CANONICAL_BXDF_ABI_VERSION
};

CanonicalBxDFInput CanonicalLoadBxDFInput(ByteAddressBuffer inBuf, uint sampleIdx)
{
    uint baseByte = sampleIdx * CANONICAL_BXDF_INPUT_STRIDE;
    float4 r0 = asfloat(inBuf.Load4(baseByte + 0u));
    float4 r1 = asfloat(inBuf.Load4(baseByte + 16u));
    float4 r2 = asfloat(inBuf.Load4(baseByte + 32u));
    float4 r3 = asfloat(inBuf.Load4(baseByte + 48u));
    float4 r4 = asfloat(inBuf.Load4(baseByte + 64u));

    CanonicalBxDFInput o;
    o.N             = r0.xyz;
    o.Roughness     = r0.w;
    o.V             = r1.xyz;
    o.Metallic      = r1.w;
    o.L             = r2.xyz;
    o.Specular      = r2.w;
    o.BaseColor     = r3.xyz;
    o.Falloff       = r3.w;
    o.FalloffColor  = r4.xyz;
    o.SurfaceShadow = r4.w;
    return o;
}

void CanonicalStoreBxDFOutput(RWByteAddressBuffer outBuf, uint sampleIdx, CanonicalBxDFOutput v)
{
    uint baseByte = sampleIdx * CANONICAL_BXDF_OUTPUT_STRIDE;
    outBuf.Store4(baseByte + 0u,  asuint(float4(v.DirectDiffuse,  v.NoL_Clamped)));
    outBuf.Store4(baseByte + 16u, asuint(float4(v.DirectSpecular, v.NoV_Clamped)));
    outBuf.Store4(baseByte + 32u, asuint(float4(v.TotalDirect,    v.EnergyPreservation)));
    outBuf.Store4(baseByte + 48u, uint4(asuint(v.F0_Evaluated),   v.AbiVersion));
}

#endif // SV_CANONICAL_BXDF_HLSLI
