struct Payload { uint x; uint y; };
groupshared Payload data;
[numthreads(4,1,1)]
void main(uint i : SV_GroupIndex) {
    if (i == 0) {
        data.x = 7;
#ifndef OMIT
        data.y = 5;
#endif
    }
    GroupMemoryBarrierWithGroupSync();
#ifdef BRANCH
    [loop] for (uint step=0; step<1+(i&1); ++step)
#endif
#ifdef TWICE
    [loop] for (uint j=0; j<2; ++j)
#endif
#ifdef DIVERGE
    DispatchMesh(i+1,1,1,data);
#elif defined(TWO_GROUPS)
    DispatchMesh(2,1,1,data);
#elif defined(AXIS)
    DispatchMesh(65536,1,1,data);
#elif defined(LARGE)
    DispatchMesh(65535,65535,2,data);
#else
    DispatchMesh(1,1,1,data);
#endif
}
