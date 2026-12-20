#![forbid(unsafe_code)]
#[path = "../../engines/tests/support/mod.rs"]
mod support;
use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};
use support::Tree;
const EXE: &str = env!("CARGO_BIN_EXE_shader-verifier");

fn read(p: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(p).unwrap()).unwrap()
}
fn verify(t: &Tree, kind: &str, args: &[&str], expected: &str) -> Value {
    let (mode, file) = match kind {
        "wgsl" => ("verify-wgsl", "--wgsl"),
        "dxil" => ("verify-dxil", "--dxil"),
        "spv" => ("verify-spirv", "--spv"),
        _ => panic!(),
    };
    let mut c = Command::new(EXE);
    c.current_dir(&t.0).args([
        mode,
        file,
        &format!("case.{kind}"),
        "--receipt-out",
        "result.json",
        "--solver",
        "z3",
        "--dump-ir-out",
        "ir.json",
    ]);
    if !args.contains(&"--passes") {
        c.args(["--passes", "pass3"]);
    }
    let out = c.args(args).output().unwrap();
    let receipt = fs::read(t.dir("result.json")).unwrap_or_else(|_| panic!("{c:?} {out:?}"));
    let d: Value = serde_json::from_slice(&receipt).unwrap();
    let code = match expected {
        "VIOLATION" => 1,
        "UNKNOWN" => 2,
        _ => 0,
    };
    let obs = d["obligations"].as_array().unwrap();
    let detail: Vec<_> = obs
        .iter()
        .map(|o| {
            (
                &o["check_id"],
                &o["verdict"],
                &o["detail"],
                &o["opaque_refs"],
            )
        })
        .collect();
    assert_eq!(
        (out.status.code(), d["verdict"].as_str()),
        (Some(code), Some(expected)),
        "{c:?} {out:?} {detail:?}"
    );
    d
}
fn check<'a>(doc: &'a Value, id: &str, verdict: &str) -> &'a Value {
    doc["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["check_id"] == id && o["verdict"] == verdict)
        .unwrap_or_else(|| panic!("missing {id} {verdict}: {}", doc["obligations"]))
}
fn dxc(t: &Tree, source: &str, spv: bool) {
    let compiler = if spv {
        sv_engines::ue::spirv_dxc(&sv_ir::ResolvedToolchain::resolve(
            None,
            &Default::default(),
        ))
    } else {
        sv_ir::discover_windows_sdk_x64_tool("dxc.exe")
    };
    let mut c = Command::new(compiler.unwrap());
    c.current_dir(&t.0)
        .args(["-E", "main", "-T", "cs_6_6", "-O3", "-Fo"]);
    if spv {
        c.args([
            "case.spv",
            "-spirv",
            "-fspv-target-env=vulkan1.1",
            "-enable-16bit-types",
        ]);
    } else {
        c.arg("case.dxil");
    }
    let out = c.arg(t.put("case.hlsl", source)).output().unwrap();
    assert!(out.status.success(), "{out:?}");
}
fn heap(t: &Tree, raw: bool, base: u64, bytes: u64, stride: u32) {
    let mut doc: Value =
        serde_json::from_str(include_str!("../../../examples/sm66/heap2.json")).unwrap();
    let slot = &mut doc["resource_heap"]["slots"][0];
    slot["static_resource_id"] = json!("dx_uav_s0_r0_id0");
    slot["view_kind"] = json!("UAV");
    slot["format"] = json!(if raw { "raw" } else { "structured" });
    slot["element_stride"] = json!(stride);
    slot["writable"] = json!(true);
    slot["base_offset_bytes"] = json!(base);
    slot["byte_length"] = json!(bytes);
    t.put("heap.json", &doc.to_string());
}
const HOST: &[&str] = &["--contracts", "heap.json"];

fn wave(body: &str) -> String {
    format!("enable subgroups;
@group(0) @binding(0) var<storage,read_write> dst:array<u32,65>;
@compute @workgroup_size(32) fn main(@builtin(subgroup_invocation_id) lane:u32,@builtin(subgroup_size) width:u32,@builtin(local_invocation_index) tid:u32){{{body}}}")
}
#[test]
fn wgsl_votes_reductions_and_reconvergence() {
    let t = Tree::new();
    let body = r#"
 let elected=subgroupElect();
 let anyVote=subgroupAny(lane==0u);
 let allVote=subgroupAll(lane<width);
 let ballot=subgroupBallot(lane<width);
 let first=subgroupBroadcastFirst(lane);
 let s=subgroupAdd(1u);
 let p=subgroupExclusiveAdd(1u);
 let i=subgroupInclusiveAdd(1u);
 let lo=subgroupMin(lane);
 let hi=subgroupMax(lane);
 let a=subgroupAnd(lane);
 let b=subgroupOr(lane);
 let c=subgroupXor(lane);
 if (tid<16u){dst[tid]=select(lo,hi,elected);}
 let again=subgroupBroadcastFirst(tid);
 dst[first]=select(0u,ballot.x,anyVote && allVote);
 dst[again]=s+p+i+a+b+c;
 "#;
    t.put("case.wgsl", &wave(body));
    let d = verify(&t, "wgsl", &[], "PROVEN");
    check(&d, "pass3.oob.buffer", "PROVEN");
    let ir = read(t.dir("ir.json")).to_string();
    for op in [
        "is_first",
        "any",
        "all",
        "ballot",
        "read_first",
        "prefix_sum",
        "sum",
        "u_min",
        "u_max",
        "and",
        "or",
        "xor",
    ] {
        assert!(ir.contains(&format!(r#""intrinsic":"{op}""#)), "{op}");
    }
}

#[test]
fn wgsl_ballot_masks_include_only_the_selected_physical_range() {
    let t = Tree::new();
    for (last, verdict) in [("0u", "PROVEN"), ("65u", "VIOLATION")] {
        t.put(
            "case.wgsl",
            &wave(&format!(
                r#"
 let full=vec4<u32>(0xffffffffu);
 let votes=subgroupBallot(lane<width);
 let masked=(votes | full) & full;
 let allBits=subgroupBallotBitCount(masked);
 let before=subgroupBallotExclusiveBitCount(masked);
 let through=subgroupBallotInclusiveBitCount(masked);
 let correct=allBits==width && before==lane && through==lane+1u;
 dst[select(65u,{last},correct)]=votes.x;
 "#
            )),
        );
        let d = verify(&t, "wgsl", &[], verdict);
        check(&d, "pass3.oob.buffer", verdict);
    }
}

#[test]
fn wgsl_read_at_inactive_lane_and_out_of_range() {
    let t = Tree::new();
    for (cond, index, verdict) in [
        ("lane==0u", 0, "PROVEN"),
        ("lane!=0u", 0, "VIOLATION"),
        ("true", 64, "VIOLATION"),
    ] {
        t.put(
            "case.wgsl",
            &wave(&format!(
                "if({cond}){{dst[tid]=subgroupBroadcast(lane,{index}u);}}"
            )),
        );
        let d = verify(&t, "wgsl", &[], verdict);
        check(&d, "pass3.wave.read_lane_at", verdict);
    }
}
#[test]
fn wgsl_inclusive_add_equivalence() {
    let t = Tree::new();
    t.put("case.wgsl", &wave("dst[0]=subgroupInclusiveAdd(lane);"));
    t.put("rhs.wgsl", &wave("dst[0]=subgroupExclusiveAdd(lane)+lane;"));
    verify(
        &t,
        "wgsl",
        &["--passes", "pass4", "--compare-wgsl", "rhs.wgsl"],
        "PROVEN",
    );
}
#[test]
fn godot_private_inputs_and_ballot_peer_replay() {
    for (offset, v) in [(0, "CONDITIONAL_PROVEN"), (64, "VIOLATION")] {
        let t = Tree::new();
        let src = format!(
            r#"#[compute]
#version 450
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_ballot : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
layout(local_size_x=32) in;
layout(set=0,binding=0,std430) buffer B{{uint data[64];}} dst;
void main(){{
 uint lane=gl_SubgroupInvocationID;
 uvec4 votes=subgroupBallot(lane<gl_SubgroupSize);
 uint count=subgroupBallotExclusiveBitCount(votes);
 uint first=subgroupBroadcastFirst(count);
 dst.data[first+{offset}u]=subgroupAdd(gl_LocalInvocationIndex);
}}"#
        );
        let path = t.put("dump/main.glsl", &src);
        sv_wgsl_frontend::compile_godot_compute(&src, &path).unwrap();
        let out = Command::new(EXE)
            .current_dir(&t.0)
            .args(["verify-engine", "--engine", "godot", "--dump-dir", "dump"])
            .output()
            .unwrap();
        assert!(t.dir("sv-results/summary.json").exists(), "{out:?}");
        let summary = read(t.dir("sv-results/summary.json"));
        assert_eq!(summary["jobs"][0]["verdict"], v, "{out:?} {summary}");
    }
}
#[test]
fn dxc_spirv_integer_and_float_reductions() {
    let t = Tree::new();
    for (expr, verdict) in [
        ("WaveActiveSum(i)", "PROVEN"),
        ("uint(WaveActiveSum(float(i)))", "UNKNOWN"),
    ] {
        dxc(&t,&format!("RWStructuredBuffer<uint> dst:register(u0); [numthreads(32,1,1)]void main(uint i:SV_GroupIndex){{dst[i]=37u/({expr}|1u);}}"),true);
        let d = verify(&t, "spv", &[], verdict);
        if verdict == "PROVEN" {
            check(&d, "pass3.domain.udiv", "PROVEN");
        }
    }
}

fn append_wgsl(n: u32, init: &str, delta: &str, more: &str) -> String {
    format!(
        r#"var<workgroup> count:atomic<u32>;
var<workgroup> data:array<u32,{n}>;
@compute @workgroup_size(8) fn main(@builtin(local_invocation_index) tid:u32){{
 {init}
 let idx=atomicAdd(&count,{delta});
 data[idx]=tid;
 {more}
}}"#
    )
}
const INIT: &str = "if(tid==0u){atomicStore(&count,0u);} workgroupBarrier();";
#[test]
fn wgsl_append_bounds_and_distinctness() {
    let t = Tree::new();
    for (n, verdict) in [(8, "PROVEN"), (7, "VIOLATION")] {
        t.put("case.wgsl", &append_wgsl(n, INIT, "1u", ""));
        let d = verify(&t, "wgsl", &[], verdict);
        check(&d, "pass3.race.workgroup", "PROVEN");
        if n == 7 {
            assert_eq!(
                check(&d, "pass3.oob.workgroup", "VIOLATION")["counterexample"]["index"],
                7
            );
        }
    }
    t.put("case.wgsl", &append_wgsl(8, INIT, "1u", ""));
    verify(
        &t,
        "wgsl",
        &["--enable-barrier-perm", "--enable-symmetry"],
        "PROVEN",
    );
}
#[test]
fn wgsl_counter_preconditions_are_required() {
    let t = Tree::new();
    for (init, delta, more) in [
        ("workgroupBarrier();", "1u", ""),
        ("if(tid==0u){atomicStore(&count,0u);}", "1u", ""),
        (
            "if(tid==8u){atomicStore(&count,0u);}workgroupBarrier();",
            "1u",
            "",
        ),
        (INIT, "2u", ""),
        (INIT, "tid", ""),
        (INIT, "1u", "atomicAdd(&count,1u);"),
        (INIT, "1u", "atomicStore(&count,0u);"),
    ] {
        t.put("case.wgsl", &append_wgsl(8, init, delta, more));
        let d = verify(&t, "wgsl", &[], "UNKNOWN");
        check(&d, "pass3.oob.workgroup", "UNKNOWN");
    }
}
#[test]
fn wgsl_shared_atomic_read_write_and_exchange_operands() {
    let t = Tree::new();
    t.put(
        "case.wgsl",
        r#"var<workgroup> count:atomic<u32>;
 @compute @workgroup_size(8) fn main(){
 let x=atomicLoad(&count);
 atomicAdd(&count,1u);
 _=atomicCompareExchangeWeak(&count,17u,31u);
 }"#,
    );
    verify(&t, "wgsl", &[], "PROVEN");
    let ir = read(t.dir("ir.json"));
    let ops = ir["functions"][0]["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|b| b["instructions"].as_array().unwrap())
        .map(|i| &i["op"])
        .collect::<Vec<_>>();
    let cmp = ops
        .iter()
        .find(|o| o["atomic_op"] == "AtomicCompareExchange")
        .unwrap();
    assert_eq!(cmp["value"]["value"], 31);
    assert_eq!(cmp["compare_value"]["value"], 17);
    assert!(ops
        .iter()
        .any(|o| o["atomic_op"] == "AtomicLoad" && o["value"].is_null()));
}
#[test]
fn dxil_append_mixed_races_and_bounds() {
    let t = Tree::new();
    for (n, sync, delta, v) in [
        (8, true, "1", "PROVEN"),
        (7, true, "1", "VIOLATION"),
        (8, false, "1", "VIOLATION"),
        (8, true, "2", "UNKNOWN"),
        (8, true, "tid", "UNKNOWN"),
    ] {
        let barrier = if sync {
            "GroupMemoryBarrierWithGroupSync();"
        } else {
            ""
        };
        dxc(&t,&format!("groupshared uint count; groupshared uint data[{n}]; RWStructuredBuffer<uint> dst:register(u0); [numthreads(8,1,1)]void main(uint tid:SV_GroupIndex){{if(tid==0)count=0;{barrier} uint idx; InterlockedAdd(count,{delta},idx);data[idx]=tid;GroupMemoryBarrierWithGroupSync();dst[tid]=data[tid];}}"),false);
        let d = verify(&t, "dxil", &[], v);
        if !sync {
            check(&d, "pass3.race.workgroup", "VIOLATION");
            verify(&t, "dxil", &["--enable-barrier-perm"], v);
        } else if n == 7 {
            assert_eq!(
                check(&d, "pass3.oob.workgroup", v)["counterexample"]["index"],
                7
            );
        } else {
            check(&d, "pass3.race.workgroup", v);
        }
    }
}

#[test]
fn dxil_raw_atomic_bounds_and_alignment() {
    let t = Tree::new();
    for (addr, base, len, v, check_id) in [
        (0, 4, 8, "CONDITIONAL_PROVEN", "pass3.oob.buffer"),
        (4, 4, 8, "VIOLATION", "pass3.oob.buffer"),
        (2, 0, 16, "VIOLATION", "pass3.alignment.buffer"),
        (4, u64::MAX - 7, u64::MAX, "VIOLATION", "pass3.oob.buffer"),
    ] {
        dxc(&t,&format!("RWByteAddressBuffer dst:register(u0); [numthreads(8,1,1)]void main(){{dst.InterlockedAdd({addr},1);}}"),false);
        heap(&t, true, base, len, 1);
        let d = verify(&t, "dxil", HOST, v);
        let ob = check(&d, check_id, v);
        if v == "VIOLATION" {
            assert_eq!(ob["counterexample"]["byte_offset"], addr);
        }
    }
    verify(&t, "dxil", &[], "UNKNOWN");
}
#[test]
fn dxil_compare_exchange_stride_and_counters() {
    let t = Tree::new();
    for (n, verdict) in [(64, "CONDITIONAL_PROVEN"), (60, "VIOLATION")] {
        heap(&t, false, 0, n, 8);
        dxc(&t,"struct P{uint x;uint y;};RWStructuredBuffer<P> dst:register(u0);[numthreads(8,1,1)]void main(uint i:SV_GroupIndex){uint old;InterlockedCompareExchange(dst[i].y,7,11,old);}",false);
        let d = verify(&t, "dxil", HOST, verdict);
        check(&d, "pass3.oob.buffer", verdict);
        assert!(read(t.dir("ir.json"))
            .to_string()
            .contains(r#""opcode":79"#));
    }
    heap(&t, false, 0, 32, 4);
    dxc(&t,"RWStructuredBuffer<uint> dst:register(u0);[numthreads(8,1,1)]void main(){dst.IncrementCounter();}",false);
    let d = verify(&t, "dxil", HOST, "UNKNOWN");
    check(&d, "pass3.dxil.resource_atomic", "UNKNOWN");
}
#[test]
fn dxil_uav_atomic_plain_pairs_and_opaque_results() {
    let t = Tree::new();
    heap(&t, true, 0, 32, 1);
    for (tail, v, rule) in [
        ("dst.Store(0,1);", "VIOLATION", "pass3.race.uav"),
        (
            "DeviceMemoryBarrier();dst.Store(0,1);",
            "VIOLATION",
            "pass3.race.uav",
        ),
        (
            "DeviceMemoryBarrierWithGroupSync();dst.Store(0,1);",
            "CONDITIONAL_PROVEN",
            "pass3.oob.buffer",
        ),
        ("dst.Store(4,1);", "CONDITIONAL_PROVEN", "pass3.race.uav"),
        ("dst.Store(4,37u/old);", "UNKNOWN", "pass3.domain.udiv"),
        ("dst.Store(old,1);", "UNKNOWN", "pass3.oob.buffer"),
        (
            "DeviceMemoryBarrierWithGroupSync();dst.Store(4,37u/dst.Load(0));",
            "UNKNOWN",
            "pass3.domain.udiv",
        ),
    ] {
        dxc(&t,&format!("RWByteAddressBuffer dst:register(u0);[numthreads(8,1,1)]void main(){{uint old;dst.InterlockedAdd(0,1,old);{tail}}}"),false);
        let d = verify(&t, "dxil", HOST, v);
        check(&d, rule, v);
    }
}
#[test]
fn wgsl_storage_bounds_and_return_opacity() {
    let t = Tree::new();
    for (idx, tail, v, rule) in [
        ("tid", "", "PROVEN", "pass3.oob.buffer"),
        ("tid+1u", "", "VIOLATION", "pass3.oob.buffer"),
        ("0u", "dst[tid]=1u/old;", "UNKNOWN", "pass3.domain.udiv"),
        ("0u", "dst[old]=tid;", "UNKNOWN", "pass3.oob.buffer"),
    ] {
        t.put("case.wgsl",&format!("@group(0) @binding(0) var<storage,read_write> src:array<atomic<u32>,8>;@group(0) @binding(1) var<storage,read_write> dst:array<u32,8>;@compute @workgroup_size(8) fn main(@builtin(local_invocation_index) tid:u32){{let old=atomicAdd(&src[{idx}],1u);{tail}}}"));
        let d = verify(&t, "wgsl", &[], v);
        check(&d, rule, v);
    }
}

#[test]
fn append_to_storage_buffer_uses_two_distinct_ranks() {
    let t = Tree::new();
    for (n, v) in [(8, "PROVEN"), (7, "VIOLATION")] {
        let src = append_wgsl(n, INIT, "1u", "").replace(
            "var<workgroup> data",
            "@group(0) @binding(0) var<storage,read_write> data",
        );
        t.put("case.wgsl", &src);
        let d = verify(&t, "wgsl", &[], v);
        check(&d, "pass3.race.uav", "PROVEN");
        if n == 7 {
            assert_eq!(
                check(&d, "pass3.oob.buffer", v)["counterexample"]["index"],
                7
            )
        }
    }
}

#[test]
fn resource_counter_and_append_loops_are_opaque() {
    let t = Tree::new();
    let src = append_wgsl(8, INIT, "1u", "")
        .replace("let idx", "for(var i=0u;i<2u;i++){ let idx")
        .replace("data[idx]=tid;", "data[idx]=tid; }");
    t.put("case.wgsl", &src);
    verify(&t, "wgsl", &[], "UNKNOWN");
    t.put("case.wgsl","@group(0) @binding(0) var<storage,read_write> dst:array<atomic<u32>>; @compute @workgroup_size(8) fn main(@builtin(local_invocation_index) i:u32){atomicAdd(&dst[i],1u);}");
    let d = verify(&t, "wgsl", &[], "UNKNOWN");
    check(&d, "pass3.spirv.resource_atomic", "UNKNOWN");
    let ir = read(t.dir("ir.json"));
    heap(&t, false, 0, 32, 4);
    let mut h = read(t.dir("heap.json"));
    h["resource_heap"]["slots"][0]["static_resource_id"] = ir["resources"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["kind"] == "storage_buffer")
        .unwrap()["id"]
        .clone();
    t.put("heap.json", &h.to_string());
    verify(&t, "wgsl", HOST, "CONDITIONAL_PROVEN");
}

#[test]
fn dxil_structured_field_overlap_and_unmodeled_views() {
    let t = Tree::new();
    heap(&t, false, 0, 64, 8);
    for (field, v) in [("x", "CONDITIONAL_PROVEN"), ("y", "VIOLATION")] {
        dxc(&t,&format!("struct Pair{{uint x;uint y;}}; RWStructuredBuffer<Pair> dst:register(u0); [numthreads(8,1,1)]void main(uint i:SV_GroupIndex){{InterlockedAdd(dst[0].y,1);dst[i].{field}=1;}}"),false);
        let d = verify(&t, "dxil", HOST, v);
        check(&d, "pass3.race.uav", v);
    }
    for (view, idx) in [("RWTexture2D<uint>", "uint2(0,0)"), ("RWBuffer<uint>", "0")] {
        dxc(&t,&format!("{view} dst:register(u0);[numthreads(8,1,1)]void main(){{InterlockedAdd(dst[{idx}],1);}}"),false);
        verify(&t, "dxil", HOST, "UNKNOWN");
    }
}

#[test]
fn atomic_payload_and_comparator_domain_checks_survive_slicing() {
    let t = Tree::new();
    for (cmp, new) in [("37u/i", "0u"), ("0u", "37u/i")] {
        t.put("case.wgsl",&format!("@group(0) @binding(0) var<storage,read_write> count:atomic<u32>;@compute @workgroup_size(8) fn main(@builtin(local_invocation_index) i:u32){{_=atomicCompareExchangeWeak(&count,{cmp},{new});}}"));
        let d = verify(&t, "wgsl", &[], "VIOLATION");
        check(&d, "pass3.domain.udiv", "VIOLATION");
    }
}

#[test]
fn private_values_and_lane_masks_after_reconvergence() {
    let t = Tree::new();
    let src=wave("var x:u32; if(lane<16u){x=lane;}else{x=2u;} let b=subgroupBallot(lane<width); let m=b & vec4<u32>(x); let p=subgroupBallotInclusiveBitCount(m); dst[subgroupBroadcastFirst(p)]=x;");
    t.put("case.wgsl", &src);
    verify(&t, "wgsl", &[], "PROVEN");
}
#[test]
fn storage_result_branches_and_equivalence_remain_opaque() {
    let t = Tree::new();
    let src="@group(0) @binding(0) var<storage,read_write> count:atomic<u32>;@group(0) @binding(1) var<storage,read_write> dst:array<u32,8>;@compute @workgroup_size(8) fn main(){let x=atomicAdd(&count,1u);if(x==0u){dst[1]=1u;}dst[0]=x;}";
    t.put("case.wgsl", src);
    verify(&t, "wgsl", &[], "UNKNOWN");
    t.put("pair.wgsl", src);
    verify(
        &t,
        "wgsl",
        &["--passes", "pass4", "--compare-wgsl", "pair.wgsl"],
        "UNKNOWN",
    );
}

#[test]
fn wgsl_vector_and_float_reductions_keep_the_coverage_boundary() {
    let t = Tree::new();
    for expr in [
        "subgroupAdd(vec2<u32>(lane))",
        "subgroupExclusiveAdd(f32(lane))",
    ] {
        t.put("case.wgsl", &wave(&format!("_={expr};dst[tid]=tid;")));
        let doc = verify(&t, "wgsl", &[], "UNKNOWN");
        check(&doc, "pass3.coverage", "UNKNOWN");
    }
    t.put("case.wgsl", &wave("_=subgroupAdd(f32(lane));dst[tid]=tid;"));
    let doc = verify(&t, "wgsl", &[], "PROVEN");
    check(&doc, "pass3.wave.fp_associativity", "PROVEN");
}

#[test]
fn dxil_atomic_pairs_and_payload_dependencies() {
    let t = Tree::new();
    dxc(
        &t,
        r#"groupshared uint count;
[numthreads(8,1,1)]void main(){InterlockedAdd(count,1);InterlockedAdd(count,2);}"#,
        false,
    );
    verify(&t, "dxil", &[], "PROVEN");
    heap(&t, false, 0, 32, 4);
    dxc(
        &t,
        r#"RWStructuredBuffer<uint> dst:register(u0);
[numthreads(8,1,1)]void main(uint i:SV_GroupIndex){
    uint old;
    InterlockedCompareExchange(dst[i],37u/i,1u,old);
}"#,
        false,
    );
    let doc = verify(&t, "dxil", HOST, "VIOLATION");
    check(&doc, "pass3.domain.udiv", "VIOLATION");
}

#[test]
fn dxc_spirv_mixed_width_subgroups() {
    let t = Tree::new();
    let source = r#"RWStructuredBuffer<uint> dst : register(u0);
[numthreads(32,1,1)] void main(uint i : SV_GroupIndex) {
    uint16_t x = (uint16_t)i;
    int64_t y = (int64_t)i;
    uint16_t a = WaveActiveSum(x);
    int64_t b = WaveActiveMin(y);
    int64_t c = WaveActiveMax(y);
    uint d = uint(a) + uint(b) + uint(c) + WavePrefixSum(i);
    dst[i] = 37u / (d | 1u);
}"#;
    dxc(&t, source, true);
    let doc = verify(&t, "spv", &[], "PROVEN");
    check(&doc, "pass3.domain.udiv", "PROVEN");
    let ir = read(t.dir("ir.json"));
    let insts = ir["functions"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|f| f["blocks"].as_array().unwrap())
        .flat_map(|b| b["instructions"].as_array().unwrap())
        .collect::<Vec<_>>();
    for (kind, width) in [
        ("sum", 16),
        ("s_min", 64),
        ("s_max", 64),
        ("prefix_sum", 32),
    ] {
        assert!(insts
            .iter()
            .any(|i| i["op"]["intrinsic"] == kind && i["ty"]["width"] == width));
    }
    assert!(insts
        .iter()
        .any(|i| i["op"]["op"] == "trunc" && i["ty"]["width"] == 16));
}
