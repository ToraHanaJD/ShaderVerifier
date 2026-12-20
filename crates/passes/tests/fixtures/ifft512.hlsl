// 512-point inverse Stockham transform. Each lane owns one butterfly.
StructuredBuffer<float2> Frequency : register(t0);
RWStructuredBuffer<float2> Signal : register(u1);
groupshared float2 gsFFTData[512];

[numthreads(256, 1, 1)]
void IFFT512_32F(uint tid : SV_GroupIndex) {
    gsFFTData[tid] = Frequency[tid];
    gsFFTData[tid + 256] = Frequency[tid + 256];
    GroupMemoryBarrierWithGroupSync();
    [loop] for (uint stage = 0; stage < 9; ++stage) {
        uint span = 1u << stage;
        uint k = tid & (span - 1u);
        uint first = 2u * tid - k;
        float2 a = gsFFTData[first];
        float2 b = gsFFTData[first + span];
        float angle = 3.14159265358979323846 * float(k) / float(span);
        float2 t = b * cos(angle) + float2(-b.y, b.x) * sin(angle);
        GroupMemoryBarrierWithGroupSync();
        gsFFTData[tid] = (a + t) * 0.5;
        gsFFTData[tid + 256] = (a - t) * 0.5;
        GroupMemoryBarrierWithGroupSync();
    }
    Signal[tid] = gsFFTData[tid];
    Signal[tid + 256] = gsFFTData[tid + 256];
}
