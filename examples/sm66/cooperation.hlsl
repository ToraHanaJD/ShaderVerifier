// Every variant keeps its safety check live in optimized DXIL.
cbuffer Control : register(b2) { uint count; uint seed; };
RWByteAddressBuffer output : register(u0);
StructuredBuffer<uint> source : register(t3);

#if defined(UAV_SAFE) || defined(UAV_OOB) || defined(UAV_DIV) || \
    defined(UAV_RAW) || defined(UAV_POST) || defined(UAV_RACE) || \
    defined(UAV_SAME) || defined(UAV_WRAP) || defined(UAV_FIXED) || \
    defined(UAV_BYTES) || defined(UAV_BYTES_OOB) || defined(UAV_ATOMIC)
RWStructuredBuffer<uint> dst : register(u1);

[numthreads(32,1,1)]
void main(uint t : SV_GroupIndex) {
    uint n = count & 255u;
#ifdef UAV_RACE
    uint base = t; // Only different iterations of distinct threads collide.
#elif defined(UAV_WRAP)
    uint base = 0xfffffff0u;
#else
    uint base = 255u * t;
#endif
#ifdef UAV_POST
    dst[base] = 1;
#endif
    [loop] for (uint i=0; i<n; ++i) {
#if defined(UAV_BYTES) || defined(UAV_BYTES_OOB)
        output.Store(4u * (base+i), seed);
#elif defined(UAV_ATOMIC)
        InterlockedAdd(dst[base+i], 1u);
#elif defined(UAV_RAW)
        dst[base+i] = dst[base+i-1] + 1;
#elif defined(UAV_DIV)
        dst[base+i] = seed / (n-1-i);
#elif defined(UAV_POST)
        dst[base+i] = 0;
#elif defined(UAV_FIXED)
        dst[base] = i;
#elif defined(UAV_SAME)
        dst[base+i] = dst[base+i] + 1;
#else
        dst[base+i] = source[i];
#endif
    }
#ifdef UAV_POST
    dst[base+254] = seed / dst[base];
#endif
}
#else
[numthreads(32,1,1)]
void main(uint t : SV_GroupIndex, uint3 group : SV_GroupID) {
    uint w = WaveGetLaneIndex();
    uint total = 0;
#if defined(GAP) || defined(GAP_BAD) || defined(GAP_SUFFIX)
    // Prefix predicates vary across lanes. Peer replay cannot treat them
    // as a broadcast. Only hazards before the unsupported chain may survive.
#ifdef GAP_BAD
    total = seed / count;
#else
    total = seed / (count | 1u);
#endif
    uint offset = WavePrefixCountBits((w & 1) == 0);
    total ^= WaveReadLaneFirst(offset);
#ifdef GAP_SUFFIX
    total ^= seed / (count - 4);
#endif
#elif defined(SPLIT) || defined(SPLIT_BAD) || defined(SPLIT_TAINT)
    uint value = seed;
    uint i = 0;
    [loop] for (;;) {
#ifdef SPLIT_TAINT
        [branch] if ((value & 1) != 0) total += value / (i + 1);
#elif defined(SPLIT_BAD)
        [branch] if (i < seed) total += value / (count - 1 - i);
#else
        [branch] if (i < seed) total += value / (i + 1);
#endif
        ++i;
        if (i >= count) break;
        value = source[i & 3];
    }
#elif defined(HEAP) || defined(HEAP_BAD)
    uint n = count >> 22;
    [loop] for (uint i=0; i<n; ++i) {
        uint selected = (WaveReadLaneFirst(group.x) + i) & 1;
        StructuredBuffer<uint> data = ResourceDescriptorHeap[NonUniformResourceIndex(selected)];
#ifdef HEAP_BAD
        total += data[i & 7];
#else
        total += data[i & 3];
#endif
    }
#elif defined(FULL) || defined(FULL_BAD)
    [loop] for (uint i=0; i<count; ++i) {
#ifdef FULL_BAD
        total += seed / (count - 1 - i);
#else
        total += seed / (i + 1);
#endif
    }
#elif defined(LOCAL) || defined(LOCAL_BAD)
    uint table[5] = {seed, count, seed ^ t, t, count + 7};
#ifdef LOCAL_BAD
    total = table[count & 7];
#else
    total = table[count % 5];
#endif
#elif defined(VOTE) || defined(VOTE_BAD)
    bool p = (w & 1) == 0;
    bool any = WaveActiveAnyTrue(p);
    bool all = WaveActiveAllTrue(p);
    uint bits = uint(any) + 2u * uint(all);
#ifdef VOTE_BAD
    total = seed / (3u - bits);
#else
    total = seed / (2u - bits);
#endif
#elif defined(PREFIX) || defined(PREFIX_BAD)
    uint bits = WavePrefixCountBits(true);
    uint sum = WavePrefixSum(1u);
    uint first = uint(WaveIsFirstLane());
#ifdef PREFIX_BAD
    total = seed / (bits + sum + first - 1);
#else
    total = seed / (bits + sum + first);
#endif
#elif defined(REDUCE) || defined(REDUCE_BAD)
    uint lo = WaveActiveMin(w);
    uint hi = WaveActiveMax(w);
    uint n = WaveActiveSum(1u);
#ifdef REDUCE_BAD
    total = seed / (hi - lo + n - 1);
#else
    total = seed / (hi - lo + n);
#endif
#elif defined(SIGNED) || defined(SIGNED_BAD)
    int v = int(w) - 32;
    uint delta = uint(WaveActiveMax(v) - WaveActiveMin(v));
#ifdef SIGNED_BAD
    total = seed / delta;
#else
    total = seed / (delta + 1);
#endif
#endif
    output.Store(4*t, total);
}
#endif
