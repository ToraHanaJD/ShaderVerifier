#if defined(CB) || defined(CB_BAD) || defined(CB_HEAP) || defined(SNAPSHOT)
cbuffer Root : register(b1, space3) { uint coord; };
#endif
struct V { float4 pos : SV_Position; uint color : COLOR; };
struct P { uint material : MATERIAL; bool culled : SV_CullPrimitive; };
struct Payload { uint x; uint y; };
#ifndef CAP
#define CAP 4
#endif
#ifdef LINE
#define INDICES uint2
[outputtopology("line")]
#else
#define INDICES uint3
[outputtopology("triangle")]
#endif
[numthreads(4,1,1)]
void main(uint i : SV_GroupIndex, in payload Payload data, out vertices V vs[CAP], out indices INDICES tris[2], out primitives P ps[2]) {
#ifdef LATE
    [loop] for (uint step=0; step<2; ++step) {
#endif
#ifdef TWICE
    [loop] for (uint k=0; k<2; ++k)
#endif
#ifdef BRANCH
    [loop] for (uint step=0; step<1+(i&1); ++step)
#endif
#ifdef DIVERGE
    SetMeshOutputCounts(i,1);
#elif defined(LARGE)
    SetMeshOutputCounts(5,3);
#elif defined(COUNT)
    SetMeshOutputCounts(4,1);
#else
    SetMeshOutputCounts(3,1);
#endif
#ifdef HOLE
    if (i < 2)
#elif !defined(COUNT)
    if (i < 3)
#endif
    {
#ifdef DUP
        uint j = i & 1;
#elif defined(OOB)
        uint j = i+1;
#else
        uint j = i;
#endif
        vs[j].pos = float4(0,0,0,1);
#ifdef SAME_LANE
        vs[j].color = 0;
#endif
#ifdef EDIT
        vs[j].color = data.x + i + 1;
#else
        vs[j].color = data.x + i;
#endif
    }
#ifdef PRIM_OOB
    if (i < 2) {
        tris[i] = uint3(0,1,2);
        ps[i].material = 1;
        ps[i].culled = false;
    }
#else
    if (i == 0) {
#ifdef LINE
        tris[0] = uint2(0,1);
#elif defined(CB) || defined(CB_BAD)
        uint value = coord ^ WaveGetLaneCount();
#ifdef CB_BAD
        tris[0] = uint3(0,1,min(value,3u));
#else
        tris[0] = uint3(0,1,min(value,2u));
#endif
#elif defined(SNAPSHOT)
#ifdef SLOT_BAD
        uint selected = coord & 3;
#else
        uint selected = coord & 1;
#endif
        StructuredBuffer<uint> table = ResourceDescriptorHeap[NonUniformResourceIndex(selected)];
#ifdef ADDR_BAD
        uint value = table[4];
#elif defined(ALIAS_SLOTS)
        StructuredBuffer<uint> other = ResourceDescriptorHeap[NonUniformResourceIndex(selected ^ 1)];
        uint value = table[3] ^ other[3];
#else
        uint value = min(table[3], 2u);
#endif
        tris[0] = uint3(0,1,value);
#elif defined(CB_HEAP)
        StructuredBuffer<uint> table = ResourceDescriptorHeap[coord];
        tris[0] = uint3(0,1,table[0]);
#elif defined(INDEX)
        tris[0] = uint3(0,1,3);
#elif defined(ORDER)
        tris[0] = uint3(0,2,1);
#else
        tris[0] = uint3(0,1,2);
#endif
#ifdef EDIT_PRIM
        ps[0].material = 1;
#else
        ps[0].material = 2;
#endif
#ifdef CULL
        ps[0].culled = data.y != 0;
#else
        ps[0].culled = data.y == 0;
#endif
    }
#endif
#ifdef LATE
    }
#endif
}
