cbuffer Parameters : register(b0) { uint packed; uint numerator; };
StructuredBuffer<uint> weights : register(t0);
RWByteAddressBuffer dst : register(u0);
groupshared uint scratch[64];

[numthreads(64, 1, 1)]
void main(uint t : SV_GroupIndex) {
#if SKIN
    uint n = packed & 255;
#else
    uint n = packed >> 22;
#endif
    uint sum = 0;
#if HEAP_LOOP
    StructuredBuffer<uint> table = ResourceDescriptorHeap[0];
#endif
#if WRAP
    uint i = 0;
    [loop] do { sum += numerator / (i + 1); } while (++i != n);
#else
    uint total = 1;
    [loop] for (uint i = 0; i < n; ++i) {
#if HEAP_LOOP
        sum += table[i];
#elif LAST
        sum += numerator / (n - 1 - i);
#elif INTERFERENCE
        scratch[(i + t) & 63] = numerator + i;
        sum += scratch[t];
#elif MATH
        sum += asuint(sqrt(float(n - 1) - float(i) - 0.5));
#elif LOG
        sum += asuint(log2(float(n - 1) - float(i)));
#elif RSQRT
        sum += asuint(rsqrt(float(n - 1) - float(i)));
#elif ACOS
        sum += asuint(acos(float(i)));
#else
        sum += weights[i] / (i + 1);
        total += 3;
#endif
    }
#if EXIT_USE
    sum ^= numerator / (total - 3070);
#endif
#endif
    dst.Store(4*t, sum);
}
