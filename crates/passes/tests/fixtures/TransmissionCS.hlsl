RWByteAddressBuffer Lighting : register(u0);
[numthreads(1,1,1)]
void MainCS(uint3 id : SV_DispatchThreadID)
{
    Lighting.Store3(80 * id.x + 32, asuint(float3(0.0, 0.0, 0.0)));
}
