// =============================================================================
// canonical_env_post.hlsli  [Environment lighting and post-processing records]
// Unreal Engine 5.x offline verification ABI
//
// Shared RawBuffer layout for the following operations.
//   Module 1: IBL & Reflection Environment (EnvBRDFApprox EC=0/EC=1, PreIntegratedGF LUT,
//             ComputeReflectionCaptureMipFromRoughness / RoughnessFromMip)
//   Module 2: ACES Filmic Tonemap & Color Pipeline (AP1 FilmToneMap, ACES_U4, RRT+ODT,
//             sRGB/AP1/AP0/XYZ + D65<->D60 CAT matrices, SDR & HDR PQ transfers)
//   Module 3: AreaLight (Capsule/Sphere/Tube CreateCapsuleIntegrateContext +
//             EnergyNormalization/SpecularGGX, RectLight Diffuse & 64x64 LTC Specular)
//   Module 4: SkyAtmosphere & Exponential HeightFog (CalculateLineIntegralShared,
//             GetExponentialHeightFog / Simplify / ExponentialFogTransmittance,
//             Scattering phase functions and RayIntersectSphere, Medium/UV parameterization, Transmittance/AP LUTs)
//
//
// DXIL resource bindings
//   SRV t0, space0 : ByteAddressBuffer   (RawBuffer, stride 192 bytes / sample = 48 u32)
//   UAV u0, space0 : RWByteAddressBuffer (RawBuffer, stride  64 bytes / sample = 16 u32)
// Optional LUT bindings (ONLY for LUT-backed pairs p03, p15, p20):
//   SRV t1..t2, space0 : Texture2D / Texture2DArray / Texture3D (R32G32B32A32_FLOAT proxy)
//   SMP s0..s1, space0 : SamplerState (Linear Clamp)
// =============================================================================

#ifndef SV_CANONICAL_ENV_POST_HLSLI
#define SV_CANONICAL_ENV_POST_HLSLI

#ifdef CANONICAL_ENV_POST_INPUT_CBV
    #error Environment and post-processing ABI forbids CBV sample input; use RawBuffer t0/u0 only
#endif

#define CANONICAL_ENV_POST_SRV_BIND(slot) : register(slot, space0)
#define CANONICAL_ENV_POST_UAV_BIND(slot) : register(slot, space0)
#define CANONICAL_ENV_POST_TEX_BIND(slot) : register(slot, space0)
#define CANONICAL_ENV_POST_SMP_BIND(slot) : register(slot, space0)

#define CANONICAL_ENV_POST_ABI_VERSION      0x53564531u // 'SVE1'
#define CANONICAL_ENV_POST_INPUT_STRIDE     192u        // 12 x 16 bytes (48 uint32 words)
#define CANONICAL_ENV_POST_OUTPUT_STRIDE    64u         //  4 x 16 bytes (16 uint32 words)
#define CANONICAL_ENV_POST_MIN_ROUGHNESS    0.02f

// -----------------------------------------------------------------------------
// Explicit Coordinate & Unit Mapping Contract (UE LH +Z-up cm <-> RH +Y-up m)
// P(x, y, z) = (x, z, y), P^2 = I, det(P) = -1.
// -----------------------------------------------------------------------------
float3 CanonicalDir_UE_to_YUp_EnvPost(float3 dirUE)
{
    return dirUE.xzy;
}

float3 CanonicalDir_YUp_to_UE_EnvPost(float3 dirYUp)
{
    return dirYUp.xzy;
}

float3 CanonicalPos_UEcm_to_YUpMeters_EnvPost(float3 posUEcm)
{
    return (posUEcm * 0.01f).xzy;
}

float3 CanonicalPos_YUpMeters_to_UEcm_EnvPost(float3 posYUpMeters)
{
    return (posYUpMeters * 100.0f).xzy;
}

// Convert to a Y-up frame while retaining centimeters.
float3 CanonicalPos_UEcm_to_YUpCm_EnvPost(float3 posUEcm)
{
    return posUEcm.xzy;
}

float CanonicalLen_UEcm_to_YUpMeters_EnvPost(float lenCm)
{
    return lenCm * 0.01f;
}

float CanonicalAreaSqr_UEcm2_to_YUpMeters2_EnvPost(float areaCm2)
{
    return areaCm2 * 0.0001f;
}

float CanonicalFalloff_YUpMeters2_to_UEcm2_EnvPost(float falloffInvM2)
{
    return falloffInvM2 * 0.0001f;
}

// -----------------------------------------------------------------------------
// Canonical 192-byte Input Record (48 uint32 words = 12 x Load4)
// -----------------------------------------------------------------------------
struct CanonicalEnvPostInput
{
    // Row 0 (byte offset 0..15, words 0..3)
    float3 N;                     // Unit surface normal (UE Z-up)
    float  Roughness;             // Perceptual roughness

    // Row 1 (byte offset 16..31, words 4..7)
    float3 V;                     // Unit view vector (UE Z-up)
    float  NoV_or_CosTheta;       // Explicit NoV (IBL) or CosTheta (Atmosphere phase)

    // Row 2 (byte offset 32..47, words 8..11)
    float3 PrimaryColor;          // SpecularColor / AP1LinearIn / FogInscatterColor / RayleighScattering
    float  ParamA;                // CubemapMaxMip / FilmSlope / CapsuleLength_or_ExtX / FogDensity / BottomRadiusKm

    // Row 3 (byte offset 48..63, words 12..15)
    float3 SecondaryColor;        // DiffuseColor / DirInscatterColor / MieScattering
    float  ParamB;                // MipLevel / FilmToe / CapsuleRadius_or_ExtY / FogHeightFalloff / TopRadiusKm

    // Row 4 (byte offset 64..79, words 16..19)
    float3 TertiaryColor;         // LightColor / MieAbsorption
    float  ParamC;                // FilmShoulder / CapsuleSoftRadius / FogHeight / MiePhaseG

    // Row 5 (byte offset 80..95, words 20..23)
    float3 Pos0;                  // LightPos0_or_RectOrigin (cm) / WorldCameraOrigin (cm) / WorldPosKm (km)
    float  ParamD;                // FilmBlackClip / CapsuleDistBiasSqr (cm^2) / FogMaxObserverHeight (cm) / RayleighDensityExpScale

    // Row 6 (byte offset 96..111, words 24..27)
    float3 Pos1_or_AxisX;         // LightPos1 (cm) / RectAxisX / CameraToReceiver (cm) / WorldDir
    float  ParamE;                // FilmWhiteClip / FogStartDistance (cm) / MieDensityExpScale

    // Row 7 (byte offset 112..127, words 28..31)
    float3 AxisY_or_LightDir;     // RectAxisY / DirLightDir / MieExtinction
    float  ParamF;                // FogExcludeDistance (cm) / AbsorptionLayerWidth (km)

    // Row 8 (byte offset 128..143, words 32..35)
    float3 AxisZ_or_AbsExt;       // RectAxisZ / AbsorptionExtinction
    float  ParamG;                // FogMinOpacity / AbsorptionLinear0

    // Row 9 (byte offset 144..159, words 36..39)
    float3 ExtraVec;              // FogSecondParams(Density2, Falloff2, Height2) / SkyLutSize(W, H, DepthRes)
    float  ParamH;                // FogCutoffDistance (cm) / AbsorptionConst0

    // Row 10 (byte offset 160..175, words 40..43)
    float4 UV_and_Extra;          // (UV.x, UV.y, DirExp/AbsLin1/APStartDepthKm, DirStartDist/AbsConst1/APSliceLengthKm)

    // Row 11 (byte offset 176..191, words 44..47)
    float  OneOverExposure;       // PreExposure inverse / scalar Aux0
    float  AuxScalar;             // Extra scalar parameter (e.g., RayOriginTerms / SphereSinAlphaSoft)
    uint   ModeSwitch;            // Discrete sub-mode selector
    uint   Flags;                 // Explicit bitmask flags (bit0=bInverseSquared, etc.)
};

// -----------------------------------------------------------------------------
// Canonical 64-byte Output Record (16 uint32 words = 4 x Store4)
// -----------------------------------------------------------------------------
struct CanonicalEnvPostOutput
{
    // Row 0 (byte offset 0..15, lanes 0..3)
    float3 OutPrimary;
    float  OutScalar0;

    // Row 1 (byte offset 16..31, lanes 4..7)
    float3 OutSecondary;
    float  OutScalar1;

    // Row 2 (byte offset 32..47, lanes 8..11)
    float3 OutTertiary;
    float  OutScalar2;

    // Row 3 (byte offset 48..63, lanes 12..15)
    float3 OutAux;
    uint   AbiVersion;
};

CanonicalEnvPostOutput CanonicalInitEnvPostOutput()
{
    CanonicalEnvPostOutput o;
    o.OutPrimary   = float3(0.0f, 0.0f, 0.0f);
    o.OutScalar0   = 0.0f;
    o.OutSecondary = float3(0.0f, 0.0f, 0.0f);
    o.OutScalar1   = 0.0f;
    o.OutTertiary  = float3(0.0f, 0.0f, 0.0f);
    o.OutScalar2   = 0.0f;
    o.OutAux       = float3(0.0f, 0.0f, 0.0f);
    o.AbiVersion   = CANONICAL_ENV_POST_ABI_VERSION;
    return o;
}

CanonicalEnvPostInput CanonicalLoadEnvPostInput(ByteAddressBuffer inBuf, uint sampleIdx)
{
    uint baseByte = sampleIdx * CANONICAL_ENV_POST_INPUT_STRIDE;
    float4 r0  = asfloat(inBuf.Load4(baseByte +   0u));
    float4 r1  = asfloat(inBuf.Load4(baseByte +  16u));
    float4 r2  = asfloat(inBuf.Load4(baseByte +  32u));
    float4 r3  = asfloat(inBuf.Load4(baseByte +  48u));
    float4 r4  = asfloat(inBuf.Load4(baseByte +  64u));
    float4 r5  = asfloat(inBuf.Load4(baseByte +  80u));
    float4 r6  = asfloat(inBuf.Load4(baseByte +  96u));
    float4 r7  = asfloat(inBuf.Load4(baseByte + 112u));
    float4 r8  = asfloat(inBuf.Load4(baseByte + 128u));
    float4 r9  = asfloat(inBuf.Load4(baseByte + 144u));
    float4 r10 = asfloat(inBuf.Load4(baseByte + 160u));
    uint4  r11 = inBuf.Load4(baseByte + 176u);

    CanonicalEnvPostInput o;
    o.N                 = r0.xyz;
    o.Roughness         = r0.w;
    o.V                 = r1.xyz;
    o.NoV_or_CosTheta   = r1.w;
    o.PrimaryColor      = r2.xyz;
    o.ParamA            = r2.w;
    o.SecondaryColor    = r3.xyz;
    o.ParamB            = r3.w;
    o.TertiaryColor     = r4.xyz;
    o.ParamC            = r4.w;
    o.Pos0              = r5.xyz;
    o.ParamD            = r5.w;
    o.Pos1_or_AxisX     = r6.xyz;
    o.ParamE            = r6.w;
    o.AxisY_or_LightDir = r7.xyz;
    o.ParamF            = r7.w;
    o.AxisZ_or_AbsExt   = r8.xyz;
    o.ParamG            = r8.w;
    o.ExtraVec          = r9.xyz;
    o.ParamH            = r9.w;
    o.UV_and_Extra      = r10;
    o.OneOverExposure   = asfloat(r11.x);
    o.AuxScalar         = asfloat(r11.y);
    o.ModeSwitch        = r11.z;
    o.Flags             = r11.w;
    return o;
}

void CanonicalStoreEnvPostOutput(RWByteAddressBuffer outBuf, uint sampleIdx, CanonicalEnvPostOutput v)
{
    uint baseByte = sampleIdx * CANONICAL_ENV_POST_OUTPUT_STRIDE;
    outBuf.Store4(baseByte +  0u, asuint(float4(v.OutPrimary,   v.OutScalar0)));
    outBuf.Store4(baseByte + 16u, asuint(float4(v.OutSecondary, v.OutScalar1)));
    outBuf.Store4(baseByte + 32u, asuint(float4(v.OutTertiary,  v.OutScalar2)));
    outBuf.Store4(baseByte + 48u, uint4(asuint(v.OutAux),       v.AbiVersion));
}

#endif // SV_CANONICAL_ENV_POST_HLSLI
