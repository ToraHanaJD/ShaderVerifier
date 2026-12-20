#if SAMPLE
float4 main(float2 uv : TEXCOORD0) : SV_Target {
    Texture2D<float4> tex = ResourceDescriptorHeap[0];
    SamplerState samp = SamplerDescriptorHeap[0];
    return tex.SampleLevel(samp, uv, 0);
}
#else
cbuffer Parameters : register(b0) { uint choice; uint numerator; };
RWByteAddressBuffer dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint t : SV_GroupIndex) {
#if WRITE
    RWByteAddressBuffer uav = ResourceDescriptorHeap[1];
    uav.Store(4*t, numerator);
#elif ALIAS
    StructuredBuffer<uint> a = ResourceDescriptorHeap[0];
    ByteAddressBuffer b = ResourceDescriptorHeap[1];
    uint diff = a[1] - b.Load(0);
    dst.Store(0, numerator / (diff + 1));
#else
#if UNMARKED
    uint slot = t & 1;
#elif MARKED
    uint slot = NonUniformResourceIndex(t & 1);
#elif OLD
    uint slot = 0;
#elif NEW
    uint slot = 2;
#elif FOUR
    uint slot = choice & 3;
#elif OOB
    uint slot = choice & 7;
#else
    uint slot = choice & 1;
#endif
    StructuredBuffer<uint> input = ResourceDescriptorHeap[slot];
#if OVERFLOW
    uint value = input[choice];
#else
    uint value = input[3];
#endif
    dst.Store(0, value);
#endif
}
#endif
