cbuffer View : register(b0) { uint ElementCount; float Exposure; };
StructuredBuffer<float> Luminance : register(t0);
RWStructuredBuffer<float> Output : register(u0);
groupshared float Tile[64];

[numthreads(64,1,1)]
void MainCS(uint index : SV_GroupIndex, uint3 id : SV_DispatchThreadID)
{
    Tile[index] = id.x < ElementCount ? Luminance[id.x] * Exposure : 0.0;
    GroupMemoryBarrierWithGroupSync();
    if (id.x < ElementCount)
        Output[id.x] = max(Tile[index], Tile[index ^ 1]);
}
