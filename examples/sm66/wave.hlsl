#if PIXEL
float4 main(float x : TEXCOORD0) : SV_Target {
    if (x < 0) discard;
    uint masked = WaveActiveCountBits(x < 0);
    return float(123u / (1 - masked));
}
#else
RWByteAddressBuffer dst : register(u0);
groupshared uint scratch[64];
#if SMALL
[numthreads(3, 1, 1)]
#elif LARGE
[WaveSize(32)]
[numthreads(128, 1, 1)]
#else
[numthreads(64, 1, 1)]
#endif
void main(uint t : SV_GroupIndex) {
    uint i = WaveGetLaneIndex();
    uint x = 0;
#if SMALL || LARGE
    // Physical lane zero may execute the last logical invocation.
#if SMALL
    uint target = 2u;
#else
    uint target = 127u;
#endif
    x = 123u / (target - WaveReadLaneFirst(t));
#elif RACE
    scratch[t] = t;
    x = WaveActiveCountBits(true) + scratch[0];
#elif JOIN
    if (i == 0) return;
    [branch] if ((i & 1) == 0)
        x = WaveActiveBitAnd(i) | 2;
    else
        x = WaveActiveBitOr(i) | 1;
    x = 123u / WaveReadLaneFirst(x);
#elif DIVERGENT
    x = WaveReadLaneAt(i + 1, i);
#elif INVALID
    if (i != 0) x = WaveReadLaneAt(i + 1, 0);
#elif OUTSIDE
    x = WaveReadLaneAt(i, WaveGetLaneCount());
#elif VALID
    if (i != 0) x = WaveReadLaneAt(i + 1, WaveReadLaneFirst(i));
#else
    [branch] if ((i & 1) == 0) {
        uint count = WaveActiveCountBits(true);
        uint4 ballot = WaveActiveBallot(true);
        uint bits = WaveActiveBitXor(i);
        uint odd = (ballot.x | ballot.y) & 0xaaaaaaaau;
        // An extra lane could make count 33 or set just odd bit 1.
        x = (bits + 123) / (33 - count) + (bits + 53) / (2 - odd);
    }
#endif
    dst.Store(t*4, x);
}
#endif
