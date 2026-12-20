ByteAddressBuffer inputWords : register(t0);
RWByteAddressBuffer outputWords : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint4 value = inputWords.Load4(tid.x * 32 + 16);
    if (value.x == 0) {
        outputWords.Store4(tid.x * 32, value.wzyx);
        return;
    }
    outputWords.Store4(tid.x * 32, value);
}
