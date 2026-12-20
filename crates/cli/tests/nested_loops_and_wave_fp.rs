#![forbid(unsafe_code)]
#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::{json, Value};
use std::{fs, process::Command};
use support::Tree;

const OK: &str = "PROVEN";
const HOST: &str = "CONDITIONAL_PROVEN";
const BAD: &str = "VIOLATION";
const GAP: &str = "UNKNOWN";
const FP: &str = "pass3.wave.fp_associativity";
const DIV: &str = "pass3.domain.udiv";
const OOB: &str = "pass3.oob.buffer";
const RACE: &str = "pass3.race.uav";
const SHARED: &str = "pass3.oob.workgroup";
const CONFLICT: &str = "pass3.race.workgroup";
const COVERAGE: &str = "pass3.coverage";

fn compile(t: &Tree, src: &str, spirv: bool) {
    let bin = if spirv {
        sv_engines::ue::spirv_dxc(&sv_ir::ResolvedToolchain::resolve(
            None,
            &Default::default(),
        ))
    } else {
        sv_ir::discover_windows_sdk_x64_tool("dxc.exe")
    };
    let mut cmd = Command::new(bin.unwrap());
    cmd.current_dir(&t.0)
        .args(["-E", "main", "-T", "cs_6_6", "-O3", "-Fo"]);
    if spirv {
        cmd.args(["case.spv", "-spirv", "-fspv-target-env=vulkan1.1"]);
    } else {
        cmd.arg("case.dxil");
    }
    let out = cmd.arg(t.put("case.hlsl", src)).output().unwrap();
    assert!(out.status.success(), "{src}\n{out:?}");
}

fn kernel(t: &Tree, threads: u32, body: &str) {
    compile(
        t,
        &format!(
            r#"
        cbuffer Control : register(b0) {{uint n;uint x;float f;}};
        StructuredBuffer<uint> src:register(t0);
        RWStructuredBuffer<uint> dst:register(u0);
        groupshared uint sh[64];
        [numthreads({threads},1,1)] void main(uint t:SV_GroupIndex,uint3 xyz:SV_GroupThreadID){{{body}}}
    "#
        ),
        false,
    );
}

fn view(t: &Tree, write: bool, len: u64) {
    let mut doc: Value =
        serde_json::from_str(include_str!("../../../examples/sm66/heap2.json")).unwrap();
    let slot = &mut doc["resource_heap"]["slots"][0];
    slot["static_resource_id"] = json!(if write {
        "dx_uav_s0_r0_id0"
    } else {
        "dx_srv_s0_r0_id0"
    });
    slot["view_kind"] = json!(if write { "UAV" } else { "SRV" });
    slot["writable"] = json!(write);
    slot["byte_length"] = json!(len * 4);
    t.put("heap.json", &doc.to_string());
}

fn run(t: &Tree, kind: &str, flags: &[&str], verdict: &str) -> Value {
    let mode = if kind == "spv" { "spirv" } else { kind };
    let mut cli = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
    cli.current_dir(&t.0).args([
        &format!("verify-{mode}"),
        &format!("--{kind}"),
        &format!("case.{kind}"),
        "--solver",
        "z3",
        "--passes",
        "pass3",
        "--receipt-out",
        "receipt.json",
        "--dump-ir-out",
        "ir.json",
    ]);
    if t.dir("heap.json").is_file() {
        cli.args(["--contracts", "heap.json"]);
    }
    let result = cli.args(flags).output().unwrap();
    let bytes = fs::read(t.dir("receipt.json")).unwrap_or_else(|_| panic!("{cli:?} {result:?}"));
    let doc: Value = serde_json::from_slice(&bytes).unwrap();
    let status = match verdict {
        BAD => 1,
        GAP => 2,
        _ => 0,
    };
    let details: Vec<_> = doc["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| (&o["check_id"], &o["verdict"], &o["detail"]))
        .collect();
    assert_eq!(
        (result.status.code(), doc["verdict"].as_str()),
        (Some(status), Some(verdict)),
        "{cli:?} {details:?} {}",
        String::from_utf8_lossy(&result.stderr)
    );
    if verdict != GAP {
        assert_eq!(doc["inputs"]["vacuity_sat"], true);
    }
    doc
}

fn check<'a>(d: &'a Value, rule: &str, v: &str) -> &'a Value {
    let ob = d["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["check_id"] == rule && o["verdict"] == v)
        .unwrap_or_else(|| panic!("missing {rule} {v} in {}", d["obligations"]));
    if v == BAD {
        assert!(ob["counterexample"].is_object());
    }
    if v == GAP {
        assert!(ob["counterexample"].is_null());
    }
    ob
}

fn iterations(cx: &Value) -> Vec<u64> {
    cx.as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| k.starts_with("arbitrary_iteration_"))
        .map(|(_, v)| v.as_u64().unwrap())
        .collect()
}

#[test]
fn strided_reads_include_the_last_element_only() {
    for (start, stride, limit, last) in [
        ("0", "4", 64, 60),
        ("7", "17", 1003, 993),
        ("t", "32", 256, 255),
        ("xyz.x*2+1", "64", 256, 255),
        ("WaveGetLaneIndex()", "WaveGetLaneCount()", 256, 255),
    ] {
        let t = Tree::new();
        kernel(
            &t,
            32,
            &format!(
                "uint a=0; [loop]for(uint i={start};i<{limit};i+={stride})a+=src[i];dst[t]=a;"
            ),
        );
        view(&t, false, last + 1);
        let good = run(&t, "dxil", &[], HOST);
        check(&good, OOB, HOST);
        assert_eq!(
            good["obligations"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|o| o["check_id"] == OOB)
                .count(),
            1
        );
        view(&t, false, last);
        let bad = run(&t, "dxil", &[], BAD);
        let cx = &check(&bad, OOB, BAD)["counterexample"];
        assert_eq!(cx["index"], last);
        assert_eq!(iterations(cx).len(), 1);
    }
}

#[test]
fn full_width_step_fails_closed_and_masked_cbv_is_finite() {
    for (limit, expected) in [("n", GAP), ("n&1023u", OK), ("n>>16", OK)] {
        let t = Tree::new();
        kernel(
            &t,
            32,
            &format!("uint a=0;[loop]for(uint i=t;i<({limit});i+=64)a+=x/(i+1);dst[t]=a;"),
        );
        let r = run(&t, "dxil", &[], expected);
        check(&r, if expected == OK { DIV } else { COVERAGE }, expected);
    }
}

#[test]
fn grid_stride_store_separates_views_and_threads() {
    let t = Tree::new();
    kernel(&t, 32, "[loop]for(uint i=t;i<128;i+=32)dst[i]=x;");
    view(&t, true, 128);
    for flags in [
        &[][..],
        &[
            "--enable-k-induction",
            "--enable-sep-heap",
            "--enable-symmetry",
        ][..],
    ] {
        let r = run(&t, "dxil", flags, HOST);
        check(&r, OOB, HOST);
        check(&r, RACE, OK);
    }
    view(&t, true, 127);
    let r = run(&t, "dxil", &[], BAD);
    let cx = &check(&r, OOB, BAD)["counterexample"];
    assert_eq!(cx["index"], 127);
    assert_eq!(iterations(cx), [3]);
    assert_eq!(cx["tid_x"], 31);
    check(&r, RACE, OK);
    view(&t, true, 128);
    kernel(&t, 32, "[loop]for(uint i=t;i<128;i+=16)dst[i]=x;");
    let r = run(&t, "dxil", &[], BAD);
    let cx = &check(&r, RACE, BAD)["counterexample"];
    let k = iterations(cx);
    assert_eq!(k.len(), 2);
    assert_ne!(k[0], k[1]);
    assert_ne!(cx["tid_x_a"], cx["tid_x_b"]);
}

#[test]
fn break_obligations_require_a_reachable_prefix() {
    for (divisor, v) in [("i+1", OK), ("i", BAD), ("1-i", GAP)] {
        let t = Tree::new();
        kernel(&t,8,&format!("uint a=0;[loop]for(uint i=0;i<1024;i++){{a+=x/({divisor});if(i==n)break;}}dst[t]=a;"));
        let d = run(&t, "dxil", &[], v);
        let o = check(&d, DIV, v);
        if v == BAD {
            assert_eq!(iterations(&o["counterexample"]), [0]);
        }
    }
    let t = Tree::new();
    kernel(
        &t,
        8,
        "uint i=0;[loop]for(;i<1024;++i){if(i==n)break;}dst[t]=x/i;",
    );
    check(&run(&t, "dxil", &[], GAP), DIV, GAP);
}

#[test]
fn break_buffer_and_pair_witnesses_are_confirmed_per_site() {
    for (offset, v) in [(0, HOST), (1, GAP), (64, BAD)] {
        let t = Tree::new();
        kernel(
            &t,
            1,
            &format!("[loop]for(uint i=0;i<64;++i){{dst[i+{offset}]=x;if(i==n)break;}}"),
        );
        view(&t, true, 64);
        let r = run(&t, "dxil", &[], v);
        let o = check(&r, OOB, v);
        if v == BAD {
            assert_eq!(iterations(&o["counterexample"]), [0]);
        }
    }
    for (index, v) in [("i", BAD), ("i+t", GAP)] {
        let t = Tree::new();
        kernel(
            &t,
            8,
            &format!("[loop]for(uint i=0;i<8;++i){{dst[{index}]=t;if(i==n)break;}}"),
        );
        view(&t, true, 16);
        let r = run(&t, "dxil", &[], v);
        check(&r, RACE, v);
    }
}

#[test]
fn two_levels_cover_fixed_inner_visits_and_the_bitmap_tail() {
    for (inner, visits) in [
        ("[loop]for(uint j=0;j<4;j++){a+=x/(BOUND-i-j);}", 4),
        (
            "uint m=n^i;[loop]while(m!=0){a+=x/(BOUND-i-(m&3));m&=m-1;}",
            32,
        ),
    ] {
        for (bound, v) in [("259", OK), ("258", BAD)] {
            let t = Tree::new();
            let body = inner.replace("BOUND", bound);
            kernel(
                &t,
                32,
                &format!("uint a=0;[loop]for(uint i=t;i<256;i+=32){{{body}}}dst[t]=a;"),
            );
            let r = run(&t, "dxil", &[], v);
            let o = check(&r, DIV, v);
            if v == BAD {
                assert_eq!(iterations(&o["counterexample"]), [7]);
                assert_eq!(o["counterexample"]["tid_x"], 31);
            }
            assert_eq!(
                r["obligations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|o| o["check_id"] == DIV)
                    .count(),
                visits
            );
        }
    }
}

#[test]
fn nested_read_frame_and_depth_limits() {
    let t = Tree::new();
    kernel(&t,32,"uint a=0;[loop]for(uint i=t;i<256;i+=32){[loop]for(uint j=0;j<4;j++)a+=src[4*i+j];}dst[t]=a;");
    for (len, v) in [(1024, HOST), (1023, BAD)] {
        view(&t, false, len);
        let r = run(&t, "dxil", &[], v);
        let o = check(&r, OOB, v);
        if v == BAD {
            assert_eq!(o["counterexample"]["index"], 1023);
        }
    }
    for inner in [
        "[loop]for(uint j=0;j<33;j++)a+=x/(i+j+1);",
        "[loop]for(uint j=0;j<4;j++){[loop]for(uint k=0;k<3;k++)a+=x/(i+j+k+1);}",
    ] {
        let t = Tree::new();
        kernel(
            &t,
            32,
            &format!("uint a=0;[loop]for(uint i=t;i<256;i+=32){{{inner}}}dst[t]=a;"),
        );
        check(&run(&t, "dxil", &[], GAP), COVERAGE, GAP);
    }
}

#[test]
fn groupshared_events_survive_the_summary_and_never_supply_exit_values() {
    for (loop_header, v) in [
        ("uint i=t;i<64;i+=8", OK),
        ("uint i=0;i<8;i++", BAD),
        ("uint i=t;i<64;i+=4", BAD),
    ] {
        let t = Tree::new();
        kernel(
            &t,
            8,
            &format!(
                "[loop]for({loop_header})sh[i]=t;GroupMemoryBarrierWithGroupSync();dst[t]=sh[t];"
            ),
        );
        for flags in [&[][..], &["--enable-sep-heap", "--enable-barrier-perm"][..]] {
            let r = run(&t, "dxil", flags, v);
            check(&r, SHARED, OK);
            let o = check(&r, CONFLICT, v);
            if v == BAD {
                assert_eq!(iterations(&o["counterexample"]).len(), 2);
            }
        }
    }
    let t = Tree::new();
    kernel(
        &t,
        8,
        "[loop]for(uint i=t;i<64;i+=8)sh[i]=x|1;GroupMemoryBarrierWithGroupSync();dst[t]=x/sh[t];",
    );
    for flags in [&[][..], &["--enable-sep-heap"][..]] {
        let r = run(&t, "dxil", flags, GAP);
        check(&r, DIV, GAP);
    }
}

#[test]
fn shared_frame_rejects_other_indices_and_multiple_writes() {
    for body in ["sh[i]=sh[i+1]+x;", "sh[i]=x;sh[i+8]=x+t;"] {
        let t = Tree::new();
        kernel(&t,8,&format!("[loop]for(uint i=t;i<48;i+=8){{{body}}}GroupMemoryBarrierWithGroupSync();dst[t]=sh[t];"));
        check(&run(&t, "dxil", &[], GAP), COVERAGE, GAP);
    }
}

#[test]
fn uniform_wave_replay_and_divergent_control() {
    for (start, limit, step, v) in [
        ("0", "512", "1", OK),
        ("0", "512", "WaveGetLaneCount()", OK),
        ("0", "n", "1", OK),
        ("t", "512", "32", GAP),
        ("0", "t", "1", GAP),
    ] {
        let t = Tree::new();
        kernel(
            &t,
            32,
            &format!(
                r#"uint a=0;
        [loop]for(uint i={start};i<{limit};i+={step}){{
            uint s=WaveActiveSum(i+t);
            uint first=WaveReadLaneFirst(t);
            bool b=WaveActiveAnyTrue(t==i);
            a+=x/((s+first+uint(b))|1u);
        }}dst[t]=a;"#
            ),
        );
        let d = run(&t, "dxil", &[], v);
        check(&d, if v == GAP { COVERAGE } else { DIV }, v);
    }
}

#[test]
fn uniform_controls_and_non_idempotent_reductions() {
    let t = Tree::new();
    kernel(
        &t,
        32,
        "uint a=0;[loop]for(uint i=0;i<512;i++)a+=x/(WaveActiveSum(1u)-2u+i);dst[t]=a;",
    );
    let r = run(&t, "dxil", &[], BAD);
    check(&r, DIV, BAD);
    kernel(
        &t,
        32,
        "uint a=0;[loop]for(uint i=0;i<512;i++)a+=x/(WaveReadLaneFirst(i)+1);dst[t]=a;",
    );
    check(&run(&t, "dxil", &[], OK), DIV, OK);
}

fn assert_difference(d: &Value) {
    let cx = &check(d, FP, BAD)["counterexample"];
    assert!(cx["tree_balanced"].is_number() && cx["tree_linear"].is_number());
    assert_ne!(cx["tree_balanced"], cx["tree_linear"]);
}

#[test]
fn wgsl_fp_input_exact_values_and_downstream_opacity() {
    let t = Tree::new();
    for (expr, v) in [("src[t]", BAD), ("f32(lane)", OK), ("0.0", OK)] {
        t.put(
            "case.wgsl",
            &format!(
                r#"enable subgroups;
        @group(0) @binding(0) var<storage,read> src:array<f32,32>;
        @group(0) @binding(1) var<storage,read_write> dst:array<f32,32>;
        @compute @workgroup_size(32) fn main(@builtin(subgroup_invocation_id) lane:u32,
            @builtin(local_invocation_index) t:u32){{dst[t]=subgroupAdd({expr});}}"#
            ),
        );
        let d = run(&t, "wgsl", &[], v);
        check(&d, FP, v);
        if v == BAD {
            assert_difference(&d);
        }
    }
    t.put(
        "case.wgsl",
        r#"enable subgroups;
        @group(0) @binding(0) var<storage,read_write> dst:array<u32,32>;
        @compute @workgroup_size(32) fn main(@builtin(subgroup_invocation_id) lane:u32){
          let s=subgroupAdd(f32(lane)); dst[0]=37u/(u32(s)|1u);}"#,
    );
    let r = run(&t, "wgsl", &[], GAP);
    check(&r, FP, OK);
    check(&r, DIV, GAP);
}

#[test]
fn dxil_and_spirv_fp32_reduction_sites() {
    for spirv in [false, true] {
        let t = Tree::new();
        let kind = if spirv { "spv" } else { "dxil" };
        for (expr, expected) in [("f", BAD), ("float(t)", OK)] {
            compile(&t,&format!("cbuffer C:register(b0){{float f;}};RWStructuredBuffer<float> dst:register(u0);
                [numthreads(32,1,1)]void main(uint t:SV_GroupIndex){{dst[t]=WaveActiveSum({expr});}}"),spirv);
            let d = run(&t, kind, &[], expected);
            check(&d, FP, expected);
            if expected == BAD {
                assert_difference(&d);
            }
        }
        compile(&t,"RWStructuredBuffer<uint> dst:register(u0);
            [numthreads(32,1,1)]void main(uint t:SV_GroupIndex){dst[t]=37u/(uint(WaveActiveSum(float(t)))|1u);}",spirv);
        let r = run(&t, kind, &[], GAP);
        check(&r, FP, OK);
        check(&r, DIV, GAP);
    }
}

#[test]
fn structured_float_sum_has_a_concrete_layout_witness() {
    let t = Tree::new();
    compile(
        &t,
        "StructuredBuffer<float> src:register(t0);RWStructuredBuffer<float> dst:register(u0);
        [numthreads(32,1,1)]void main(uint t:SV_GroupIndex){dst[t]=WaveActiveSum(src[t]);}",
        false,
    );
    let r = run(&t, "dxil", &[], BAD);
    assert_difference(&r);
    assert_eq!(
        check(&r, FP, BAD)["counterexample"]["binding_layout"],
        "distinct physical buffers"
    );
}

#[test]
fn nested_siblings_share_one_arbitrary_outer_visit() {
    let t = Tree::new();
    kernel(
        &t,
        32,
        r#"uint a=0;
        [loop]for(uint i=t;i<256;i+=32){
            [loop]for(uint j=0;j<4;++j) a+=x/(1+i+j);
            [loop]for(uint m=n^i;m!=0;m&=m-1) a+=x/(1+(m&31));
            dst[i]=a;
        }"#,
    );
    view(&t, true, 256);
    let r = run(&t, "dxil", &[], HOST);
    check(&r, RACE, OK);
    check(&r, OOB, HOST);
    let checks = r["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|o| o["check_id"] == DIV)
        .count();
    assert_eq!(checks, 36);
    let mut cli = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
    let result = cli
        .current_dir(&t.0)
        .env("SV_MAX_DAG_NODES", "128")
        .args([
            "verify-dxil",
            "--dxil",
            "case.dxil",
            "--solver",
            "z3",
            "--passes",
            "pass3",
            "--contracts",
            "heap.json",
            "--receipt-out",
            "budget.json",
        ])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(2), "{result:?}");
    let budget: Value = serde_json::from_slice(&fs::read(t.dir("budget.json")).unwrap()).unwrap();
    check(&budget, COVERAGE, GAP);
}

#[test]
fn shared_last_visit_and_early_exit_race_checks() {
    let t = Tree::new();
    kernel(
        &t,
        8,
        "[loop]for(uint i=t;i<65;i+=8)sh[i]=x;GroupMemoryBarrierWithGroupSync();dst[t]=sh[t];",
    );
    let d = run(&t, "dxil", &[], BAD);
    let cx = &check(&d, SHARED, BAD)["counterexample"];
    assert_eq!(cx["index"], 64);
    assert_eq!(iterations(cx), [8]);
    for (idx, v) in [("i", BAD), ("i+t", GAP)] {
        kernel(&t,8,&format!("[loop]for(uint i=0;i<8;i++){{sh[{idx}]=x;if(i==n)break;}}GroupMemoryBarrierWithGroupSync();dst[t]=sh[t];"));
        for flags in [&[][..], &["--enable-barrier-perm"][..]] {
            let d = run(&t, "dxil", flags, v);
            check(&d, SHARED, OK);
            check(&d, CONFLICT, v);
        }
    }
}

#[test]
fn uniform_collectives_replay_divergent_body_predicates_only() {
    let t = Tree::new();
    kernel(
        &t,
        32,
        r#"uint a=0;
        [loop]for(uint i=0;i<512;++i){
            uint lane=WaveGetLaneIndex();
            uint q=lane+i;
            bool all=WaveActiveAllTrue(lane<WaveGetLaneCount());
            uint4 votes=WaveActiveBallot(q>4);
            uint cnt=WaveActiveCountBits(q>4);
            uint b=WaveActiveBitOr(q)^WaveActiveBitXor(q)^WaveActiveBitAnd(q);
            uint lo=WaveActiveMin(q);
            uint hi=WaveActiveMax(q);
            uint first=WaveReadLaneFirst(lane);
            uint value=WaveReadLaneAt(q,first);
            a+=x/((b+votes.x+cnt+uint(all)+hi+lo+value)|1u);
        } dst[t]=a;"#,
    );
    let r = run(&t, "dxil", &[], OK);
    check(&r, "pass3.wave.read_lane_at", OK);
    check(&r, DIV, OK);
    kernel(
        &t,
        32,
        "uint a=0;if(t<16){[loop]for(uint i=0;i<512;i++)a+=x/(WaveActiveSum(i+t)|1);}dst[t]=a;",
    );
    check(&run(&t, "dxil", &[], GAP), COVERAGE, GAP);
}

#[test]
fn sensitivity_and_opaque_downstream_uses_coexist() {
    let t = Tree::new();
    kernel(&t, 32, "dst[t]=37u/(uint(WaveActiveSum(f))|1u);");
    let d = run(&t, "dxil", &[], BAD);
    assert_difference(&d);
    check(&d, DIV, GAP);
    kernel(&t, 1, "dst[t]=asuint(WaveActiveSum(f));");
    check(&run(&t, "dxil", &[], OK), FP, OK);
}
