RaytracingAccelerationStructure scene : register(t0);
RWByteAddressBuffer output : register(u0);
#if __SHADER_TARGET_MINOR >= 7
struct [raypayload] Payload {
#ifdef PAQ
    uint a : read(caller) : write(closesthit,miss);
#ifdef PAQ_ANY
    uint b : read(closesthit,anyhit) : write(caller,anyhit);
#elif defined(PAQ_NO_READ)
    uint b : read(anyhit) : write(caller);
#elif defined(PAQ_NO_SEND)
    uint b : read(closesthit) : write(anyhit);
#else
    uint b : read(closesthit) : write(caller);
#endif
#else
    uint a : read(caller,anyhit,closesthit,miss) : write(caller,anyhit,closesthit,miss);
#ifdef PARTIAL
    uint b : read(caller,anyhit,closesthit,miss) : write(caller,anyhit,miss);
#else
    uint b : read(caller,anyhit,closesthit,miss) : write(caller,anyhit,closesthit,miss);
#endif
#endif
};
#else
struct Payload { uint a; uint b; };
#endif
struct Attr { float t; };
#ifndef TMIN
#define TMIN 1.0
#endif
#ifndef TMAX
#define TMAX 10.0
#endif
#ifndef MISS
#define MISS 0
#endif
#ifndef HIT
#define HIT 0
#endif
#ifndef MULT
#define MULT 0
#endif
#ifndef CALL
#define CALL 0
#endif
void trace(inout Payload p) {
    RayDesc r = { float3(0,0,0), TMIN, float3(0,0,1), TMAX };
#ifndef MASK
#define MASK 255
#endif
#ifndef FLAGS
#define FLAGS RAY_FLAG_NONE
#endif
    TraceRay(scene, FLAGS, MASK, HIT, MULT, MISS, r, p);
}
[shader("raygeneration")]
void RayGen() {
    Payload p;
#ifdef PAQ
#ifndef PAQ_UNINIT
    p.b = DispatchRaysIndex().x;
#endif
    trace(p);
#ifdef PAQ_RESUME
    output.Store(4 * DispatchRaysIndex().x,p.b);
#else
    output.Store(4 * DispatchRaysIndex().x,p.a);
#endif
#else
    p.a = DispatchRaysIndex().x;
#ifdef PAQ_PRESERVE
    p.b = 42;
#endif
#ifdef DYNAMIC
    if (p.a == 7) p.a += DispatchRaysDimensions().x;
#endif
    trace(p);
    CallShader(CALL,p);
#ifdef RACE
    output.Store(0,p.b);
#elif defined(EDIT_UAV)
    output.Store(4 * DispatchRaysIndex().x,p.b+1);
#else
    output.Store(4 * DispatchRaysIndex().x,p.b);
#endif
#endif
}
[shader("closesthit")]
void Closest(inout Payload p, in Attr attr) {
#ifdef PAQ
    p.a = p.b + 1;
#elif defined(EDIT)
    p.b = 19;
#elif !defined(OMIT_HIT)
#ifdef SYSTEM_VALUES
    p.b = asuint(WorldRayOrigin().x) ^ asuint(WorldRayDirection().z)
          ^ asuint(ObjectRayOrigin().y) ^ asuint(ObjectRayDirection().y)
          ^ RayFlags() ^ HitKind() ^ PrimitiveIndex() ^ asuint(RayTCurrent());
#else
    p.b = 17;
#endif
#endif
#ifdef GUARDED
    if (DispatchRaysIndex().x >= 64) trace(p);
#endif
#ifdef RECURSE
    trace(p);
#endif
}
[shader("miss")]
void Miss(inout Payload p) {
#ifdef PAQ
    p.a = 3;
#elif defined(EDIT_MISS)
    p.b = 8;
#elif !defined(OMIT_MISS)
    p.b = 3;
#endif
}
[shader("anyhit")]
void Any(inout Payload p, in Attr attr) {
#ifdef PAQ_ANY
    p.b += 5;
#endif
#ifdef IGNORE
    IgnoreHit();
#else
    if (InstanceID() == 1) IgnoreHit();
#endif
    AcceptHitAndEndSearch();
}
[shader("callable")]
void Shade(inout Payload p) {
#ifdef INDIRECT
    CallShader(0,p);
#endif
    p.b += p.a;
}
[shader("intersection")]
void Intersect() {
    Attr a;
#ifndef OMIT_ATTR
    a.t = RayTMin();
#endif
#ifdef BAD_REPORT
    ReportHit(-1.0,0,a);
#else
    ReportHit(RayTMin(),0,a);
#endif
}
