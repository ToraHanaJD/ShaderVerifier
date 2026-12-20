RWByteAddressBuffer Output : register(u0);

[numthreads(1, 1, 1)]
void MainCS(uint3 id : SV_DispatchThreadID)
{
    uint base = id.x * 48;
    Output.Store4(base, uint4(0, 0, 0, 0x80000000u)); // +0, +0, +0, -0
    Output.Store4(base + 16, uint4(0x7f800000u, 0x7fc00001u, 1, 0)); // Inf, NaN, subnormal, +0
#ifdef MUTATE
    Output.Store3(base + 32, uint3(0, 0x80000000u, 0));
#else
    Output.Store3(base + 32, uint3(0, 0, 0));
#endif
}
