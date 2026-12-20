#![forbid(unsafe_code)]
//! Replay with SV_FMOD_PAQ_EXPORT_DIR set to an empty directory.
#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use support::Tree;
use sv_ir::{parse_and_validate_core_ir, smt_expr, CoreSsaIr};
use sv_passes::CoreIrSymExec;
use sv_smt::{SmtDag, SmtQuerySpec, SolverChoice, SolverConfig, SolverDispatcher, SolverStatus};

fn export(case: &str) -> Option<PathBuf> {
    std::env::var_os("SV_FMOD_PAQ_EXPORT_DIR").map(|root| PathBuf::from(root).join(case))
}

fn solver(case: &str) -> SolverDispatcher {
    SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        smt_out_dir: export(case),
        ..Default::default()
    })
}

fn verify(
    case: &str,
    kind: &str,
    src: &[u8],
    passes: &str,
    other: Option<&[u8]>,
    code: i32,
) -> Value {
    let t = Tree::new();
    let ext = if kind == "spirv" { "spv" } else { kind };
    let input = t.dir(&format!("test.{ext}"));
    fs::write(&input, src).unwrap();
    let receipt = t.dir("receipt.json");
    let queries = export(case).unwrap_or_else(|| t.dir("queries"));
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
    cmd.arg(format!("verify-{kind}"))
        .arg(format!("--{ext}"))
        .arg(input)
        .args(["--passes", passes, "--solver", "z3", "--receipt-out"])
        .arg(&receipt)
        .arg("--export-smt-dir")
        .arg(&queries);
    if let Some(other) = other {
        let file = t.dir(&format!("other.{ext}"));
        fs::write(&file, other).unwrap();
        cmd.arg(format!("--compare-{ext}")).arg(file);
    }
    let output = cmd.output().unwrap();
    let doc: Value =
        serde_json::from_slice(&fs::read(&receipt).unwrap_or_else(|_| panic!("{output:?}")))
            .unwrap();
    assert_eq!(output.status.code(), Some(code), "{case}: {doc}");
    assert_eq!(
        doc["verdict"],
        ["PROVEN", "VIOLATION", "UNKNOWN"][code as usize]
    );
    let mut count = 0;
    for q in fs::read_dir(queries).unwrap() {
        let p = q.unwrap().path();
        if p.extension().is_some_and(|s| s == "smt2") {
            let source = fs::read_to_string(p).unwrap();
            assert!(sv_smt::validate_portable_smt2(&source).is_empty());
            count += 1;
        }
    }
    assert_ne!(count, 0);
    doc
}

fn check(doc: &Value, rule: &str) {
    assert!(
        doc["obligations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|o| o["check_id"] == rule
                && o["verdict"] == doc["verdict"]
                && (o["verdict"] != "VIOLATION" || o["counterexample"].is_object())),
        "{doc}"
    );
}

fn ir(cases: &[(f32, f32)], op: &str, flush: bool) -> CoreSsaIr {
    let mut instructions = vec![];
    let number = |x: f32| json!({"kind":"const_float","width":32,"bits":x.to_bits()});
    for (i, &(x, y)) in cases.iter().enumerate() {
        let id = format!("r{i}");
        instructions.push(json!({"result":id,"ty":{"kind":"float","width":32},
            "op":{"op":op,"lhs":number(x),"rhs":number(y)}}));
        instructions.push(
            json!({"op":{"op":"store_output","sig_id":i,"semantic":"result",
            "semantic_index":0,"row":0,"col":0,"value":{"kind":"ssa","id":id}}}),
        );
    }
    parse_and_validate_core_ir(&json!({
        "schema_version":"core_ssa_ir.v1","unit_id":"modulus",
        "producer":{"name":"test","version":"1","frontend_sha256":"1".repeat(64),"artifact_sha256":"2".repeat(64)},
        "execution_model":{"stage":"cs","entry_point":"main","local_size":[1,1,1],
            "fp_model":{"mode":if flush {"GPU_FTZ_DAZ"} else {"StrictIEEE"},"allow_contraction":false,
            "native_fp16":false,"min_precision_as_fp16":false,"fp16_denorm":"preserve","fp32_denorm":"preserve"}},
        "shared_memory":[],"resources":[],"provenance_table":[],
        "functions":[{"id":"f","name":"main","is_entry":true,"params":[],"return_type":{"kind":"void"},
            "blocks":[{"id":"entry","phis":[],"instructions":instructions,"terminator":{"kind":"return"}}]}]
    }).to_string()).unwrap()
}

// Compute |x| mod |y| by binary long division. Each doubling and each
// subtraction of nearby magnitudes is exact, even across subnormal exponents.
// This avoids overflowing x/y or rounding the quotient before taking floor.
fn reference(x: f32, y: f32, flush: bool) -> Option<f32> {
    let denorm = |v: f32| {
        if flush && v.is_subnormal() {
            0.0f32.copysign(v)
        } else {
            v
        }
    };
    let (x, y) = (denorm(x), denorm(y));
    if y == 0.0 || !x.is_finite() || !y.is_finite() {
        return None;
    }
    let mut r = x.abs() as f64;
    let mut d = y.abs() as f64;
    while d <= r {
        d *= 2.;
    }
    while d >= (y.abs() as f64) {
        if r >= d {
            r -= d;
        }
        d *= 0.5;
    }
    let r = r as f32;
    let mag = if r != 0. && x.is_sign_negative() != y.is_sign_negative() {
        y.abs() - r
    } else {
        r
    };
    Some(denorm(mag.copysign(y)))
}

#[test]
fn fmod_cartesian_ieee_boundary_oracle() {
    let solver = solver("oracle");
    let grid: Vec<_> = [
        0.,
        f32::from_bits(1),
        f32::from_bits(3),
        f32::from_bits(0x7fffff),
        f32::MIN_POSITIVE,
        f32::from_bits(0x800001),
        0.5,
        1.,
        2.,
        3.,
        4.,
        7.,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
        f32::from_bits(0x7f800001),
    ]
    .into_iter()
    .flat_map(|x| [x, -x])
    .collect();
    for flush in [false, true] {
        for (row, &x) in grid.iter().enumerate() {
            let cases: Vec<_> = grid.iter().map(|&y| (x, y)).collect();
            let shader = ir(&cases, "f_mod", flush);
            let mut dag = SmtDag::new();
            let tr = CoreIrSymExec::execute_entry(&shader, &mut dag, "test", "", 16);
            assert_eq!(tr.domain_hazards.len(), cases.len());
            assert!(tr.incomplete_control.is_empty());
            let mut roots = vec![];
            let mut wrong = vec![];
            for (i, &(_, y)) in cases.iter().enumerate() {
                let h = &tr.domain_hazards[i];
                assert_eq!(h.check_id, "pass3.domain.fmod");
                roots.extend([h.reach_node, h.hazard_cond]);
                wrong.push(format!("(not {})", dag.name(h.reach_node)));
                let bad = dag.name(h.hazard_cond);
                if let Some(expected) = reference(x, y, flush) {
                    wrong.push(bad.to_owned());
                    let value = tr.outputs[&format!("output:sig{i}_r0_c0")]
                        .val
                        .as_scalar()
                        .unwrap();
                    roots.push(value);
                    // SMT equality on FP values distinguishes the two zeros.
                    wrong.push(format!(
                        "(distinct {} ((_ to_fp 8 24) #x{:08x}))",
                        dag.name(value),
                        expected.to_bits()
                    ));
                } else {
                    wrong.push(format!("(not {bad})"));
                }
            }
            let mut slice = dag.collect_slice(&roots);
            assert!(slice.opaque_refs.is_empty());
            slice.assertions.push(smt_expr::or(wrong));
            let query = SmtQuerySpec::new(
                format!("floor_{flush}_{row}"),
                "pass3",
                "pass3.domain.fmod",
                "numeric",
                slice.declarations,
                slice.assertions,
            );
            assert_eq!(
                solver.solve(&query).unwrap().status,
                SolverStatus::Unsat,
                "x={x:?}, flush={flush}"
            );
        }
    }
}

#[test]
fn signed_results_and_both_equivalence_preflights() {
    let shader = |x, y, op| serde_json::to_vec(&ir(&[(x, y)], op, false)).unwrap();
    let floor = shader(-1., 3., "f_mod");
    let trunc = shader(-1., 3., "f_rem");
    for (name, x, y) in [("floor", &floor, 2.), ("trunc", &trunc, -1.)] {
        let expected = shader(y, 4., "f_rem");
        verify(name, "ir", x, "pass3,pass4", Some(&expected), 0);
    }
    verify("different", "ir", &floor, "pass4", Some(&trunc), 1);
    for (n, (x, y)) in [
        (1., 0.),
        (1., -0.),
        (f32::INFINITY, 1.),
        (1., f32::NEG_INFINITY),
        (f32::NAN, 1.),
        (1., f32::NAN),
    ]
    .into_iter()
    .enumerate()
    {
        let bad = shader(x, y, "f_mod");
        check(
            &verify(&format!("domain{n}"), "ir", &bad, "pass3", None, 1),
            "pass3.domain.fmod",
        );
        for (i, (a, b)) in [(&bad, &floor), (&floor, &bad)].into_iter().enumerate() {
            check(
                &verify(&format!("preflight{n}_{i}"), "ir", a, "pass4", Some(b), 2),
                "pass4.preflight.arithmetic",
            );
        }
    }
}

#[test]
fn glsl_mod_and_wgsl_remainder_keep_their_quotients() {
    let glsl = |expr: &str| {
        sv_wgsl_frontend::compile_godot_compute(
            &format!(
                r#"#version 450
        layout(local_size_x=1) in;
        layout(set=0,binding=0,std430) buffer Out {{ float v[1]; }} dst;
        void main() {{ float x=float(gl_LocalInvocationIndex)-1.0; dst.v[0]={expr}; }}"#
            ),
            Path::new("mod.comp"),
        )
        .unwrap()
    };
    let floor = glsl("mod(x,3.0)");
    let expected = glsl("2.0");
    let doc = verify("glsl", "spirv", &floor, "pass3,pass4", Some(&expected), 0);
    // This compiler expands GLSL mod to x - y * floor(x/y).
    check(&doc, "pass3.domain.fdiv");
    let bad = glsl("mod(x,x+1.0)");
    check(
        &verify("glsl_bad", "spirv", &bad, "pass3", None, 1),
        "pass3.domain.fdiv",
    );
    verify(
        "glsl_compare",
        "spirv",
        &floor,
        "pass4",
        Some(&glsl("-1.0")),
        1,
    );
    let wgsl = |expr: &str| {
        format!(
            "@group(0) @binding(0) var<storage,read_write> dst:array<f32,1>;
        @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i:u32){{
        let x=f32(i)-1.0; dst[0]={expr};}}"
        )
    };
    let doc = verify(
        "wgsl",
        "wgsl",
        wgsl("x%3.0").as_bytes(),
        "pass3,pass4",
        Some(wgsl("-1.0").as_bytes()),
        0,
    );
    check(&doc, "pass3.domain.frem");
}

#[test]
fn malformed_paq_never_reaches_a_proof() {
    use sv_dxil_frontend::{
        validate_with_external_dxil_dll, DxilModule, LlvmConst, LlvmValue, MdNode,
    };
    let t = Tree::new();
    let dxc = sv_ir::discover_windows_sdk_x64_tool("dxc.exe").unwrap();
    let src = t.put(
        "ray.hlsl",
        include_str!("../../../examples/frontier/raytracing/pipeline.hlsl"),
    );
    let path = t.dir("ray.dxil");
    assert!(Command::new(&dxc)
        .args(["-T", "lib_6_7", "-D", "PAQ", "-Fo"])
        .arg(&path)
        .arg(src)
        .status()
        .unwrap()
        .success());
    let mut module = DxilModule::from_file(&path).unwrap();
    let validation = validate_with_external_dxil_dll(
        &path,
        module.container.is_retail_signed,
        Some(&dxc.with_file_name("dxil.dll")),
    )
    .unwrap();
    assert_eq!(validation.validator_status, "valid");
    let dc = sv_ir::parse_and_validate_domain_contract(include_str!(
        "../../../examples/frontier/raytracing/domain.json"
    ))
    .unwrap();
    let solver = solver("paq");
    let verify = |m: &DxilModule| {
        sv_passes::frontier::run_frontier(
            m,
            None,
            None,
            Some(&dc),
            "payload",
            &solver,
            std::slice::from_ref(&validation),
            None,
        )
        .unwrap()
    };
    let obs = verify(&module);
    assert!(obs.iter().any(|o| o.check_id == "pass3.rt.payload_init"
        && o.verdict() == sv_ir::Verdict::ConditionalProven));
    // Corrupt the decoded tree in memory, after real validation, to test
    // the independent coverage gate even for an otherwise valid library.
    let tuple = |n: usize| match &module.md_nodes[n] {
        MdNode::Tuple(x) => x.clone(),
        _ => panic!(),
    };
    let root = module.named_md["dx.dxrPayloadAnnotations"][0];
    let fields = tuple(root)[2].unwrap();
    let field = tuple(fields)[0].unwrap();
    let mask = tuple(field)[1].unwrap();
    let MdNode::Value { val_id, .. } = module.md_nodes[mask] else {
        panic!()
    };
    let check_gap = |m: &DxilModule| {
        assert!(m.payload_access().is_none() && !m.has_full_payload_access());
        let obs = verify(m);
        assert_eq!(obs.len(), 1);
        assert_eq!(obs[0].verdict(), sv_ir::Verdict::Unknown);
        assert_eq!(
            obs[0].detail.as_deref(),
            Some("unrecognized DXR payload access qualifiers")
        );
    };
    for bad in [0x4, 0x80, 0x400, 0x8000, 0x10000, -1] {
        let mut m = module.clone();
        let LlvmValue::Constant { val, .. } = &mut m.global_values[val_id] else {
            panic!()
        };
        *val = LlvmConst::Int(bad);
        check_gap(&m);
    }
    for id in [root, fields, field] {
        let mut m = module.clone();
        let MdNode::Tuple(v) = &mut m.md_nodes[id] else {
            panic!()
        };
        v.pop();
        check_gap(&m);
    }
    for id in [root, field] {
        let mut m = module.clone();
        let MdNode::Tuple(v) = &mut m.md_nodes[id] else {
            panic!()
        };
        v[0] = Some(mask);
        check_gap(&m);
    }
    module
        .named_md
        .get_mut("dx.dxrPayloadAnnotations")
        .unwrap()
        .push(root);
    check_gap(&module);
}

#[test]
fn caller_pre_trace_write_without_write_caller_does_not_survive_miss() {
    use sv_dxil_frontend::{validate_with_external_dxil_dll, DxilModule};
    let t = Tree::new();
    let dxc = sv_ir::discover_windows_sdk_x64_tool("dxc.exe").unwrap();
    // `a` has read(caller) and write(closesthit), but neither write(caller) nor write(miss).
    // Even if RayGen assigns p.a before TraceRay, the Miss path must copy out undefined `a`.
    let hlsl = r#"
RaytracingAccelerationStructure scene : register(t0);
RWByteAddressBuffer output : register(u0);
struct [raypayload] Payload {
#ifdef CALLER_WRITES
    uint a : read(caller) : write(caller, closesthit);
#else
    uint a : read(caller) : write(closesthit);
#endif
    uint b : read(closesthit) : write(caller);
};
struct Attr { uint id; };
[shader("raygeneration")]
void RayGen() {
    Payload p;
    p.a = 99u;
    p.b = DispatchRaysIndex().x;
    RayDesc ray;
    ray.Origin = float3(0, 0, 0);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0.01;
    ray.TMax = 100.0;
    TraceRay(scene, 0, 0xff, 0, 1, 0, ray, p);
    output.Store(4 * DispatchRaysIndex().x, p.a);
}
[shader("closesthit")]
void Closest(inout Payload p, in Attr attr) {
    p.a = p.b + 1u;
}
[shader("miss")]
void Miss(inout Payload p) {
}
[shader("anyhit")]
void Any(inout Payload p, in Attr attr) {
}
[shader("intersection")]
void Intersect() {
    Attr attr;
    attr.id = 1u;
    ReportHit(0.5, 0u, attr);
}
[shader("callable")]
void Shade(inout Payload p) {
}
"#;
    let src = t.put("miss_uninit.hlsl", hlsl);
    let dc = sv_ir::parse_and_validate_domain_contract(include_str!(
        "../../../examples/frontier/raytracing/domain.json"
    ))
    .unwrap();
    for (flag, expected, tag) in [
        (None, sv_ir::Verdict::Violation, "paq_miss_uninit"),
        (
            Some("CALLER_WRITES"),
            sv_ir::Verdict::ConditionalProven,
            "paq_caller_writes",
        ),
    ] {
        let path = t.dir(&format!("{tag}.dxil"));
        let mut cmd = Command::new(&dxc);
        cmd.args(["-T", "lib_6_7"]);
        if let Some(def) = flag {
            cmd.args(["-D", def]);
        }
        let build = cmd.arg("-Fo").arg(&path).arg(&src).output().unwrap();
        assert!(build.status.success(), "{build:?}");
        let module = DxilModule::from_file(&path).unwrap();
        let validation = validate_with_external_dxil_dll(
            &path,
            module.container.is_retail_signed,
            Some(&dxc.with_file_name("dxil.dll")),
        )
        .unwrap();
        assert_eq!(validation.validator_status, "valid");
        let obs = sv_passes::frontier::run_frontier(
            &module,
            None,
            None,
            Some(&dc),
            tag,
            &solver(tag),
            std::slice::from_ref(&validation),
            None,
        )
        .unwrap();
        assert!(
            obs.iter()
                .any(|o| o.check_id == "pass3.rt.payload_init" && o.verdict() == expected),
            "{tag}: expected pass3.rt.payload_init {expected:?}, got: {obs:?}"
        );
    }
}

#[test]
fn uav_frame_survives_heap_and_induction_options() {
    let t = Tree::new();
    let dxc = sv_ir::discover_windows_sdk_x64_tool("dxc.exe").unwrap();
    let src = t.put(
        "uav.hlsl",
        include_str!("../../../examples/sm66/cooperation.hlsl"),
    );
    let mut snapshot: Value =
        serde_json::from_str(include_str!("../../../examples/sm66/heap2.json")).unwrap();
    let slots = snapshot["resource_heap"]["slots"].as_array_mut().unwrap();
    slots[0]["static_resource_id"] = json!("dx_srv_s0_r3_id0");
    slots[0]["byte_length"] = json!(4 * 255);
    slots[1]["static_resource_id"] = json!("dx_uav_s0_r1_id0");
    slots[1]["view_kind"] = json!("UAV");
    slots[1]["writable"] = json!(true);
    slots[1]["byte_length"] = json!(4 * 32 * 255);
    let contract = t.put("snapshot.json", &snapshot.to_string());
    for (flag, code, verdict, rule) in [
        ("UAV_SAFE", 0, "CONDITIONAL_PROVEN", "pass3.race.uav"),
        ("UAV_RACE", 1, "VIOLATION", "pass3.race.uav"),
        ("UAV_POST", 2, "UNKNOWN", "pass3.domain.udiv"),
        ("UAV_RAW", 2, "UNKNOWN", "pass3.coverage"),
        ("UAV_ATOMIC", 2, "UNKNOWN", "pass3.coverage"),
    ] {
        let file = t.dir(&format!("{flag}.dxil"));
        let build = Command::new(&dxc)
            .args(["-T", "cs_6_6", "-E", "main", "-O3", "-D", flag, "-Fo"])
            .arg(&file)
            .arg(&src)
            .output()
            .unwrap();
        assert!(build.status.success(), "{build:?}");
        let receipt = t.dir(&format!("{flag}.json"));
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
        cmd.args(["verify-dxil", "--dxil"])
            .arg(file)
            .arg("--contracts")
            .arg(&contract)
            .args([
                "--passes",
                "pass1,pass3",
                "--solver",
                "z3",
                "--enable-sep-heap",
                "--enable-k-induction",
                "--enable-symmetry",
                "--receipt-out",
            ])
            .arg(&receipt);
        if let Some(dir) = export(flag) {
            cmd.arg("--export-smt-dir").arg(dir);
        }
        let result = cmd.output().unwrap();
        let doc: Value =
            serde_json::from_slice(&fs::read(receipt).unwrap_or_else(|_| panic!("{result:?}")))
                .unwrap();
        assert_eq!(result.status.code(), Some(code), "{flag}: {doc}");
        assert_eq!(doc["verdict"], verdict);
        assert_eq!(
            doc["inputs"]["extra_artifacts"]["dxil_validator_status"],
            "valid"
        );
        check(&doc, rule);
    }
}

#[test]
fn dead_vector_lane_and_flush_to_zero_remain_obligations() {
    use sv_ir::{IrInst, IrOp, IrType, ValueRef};
    let mut shader = ir(&[], "f_mod", false);
    let f = IrType::Float { width: 32 };
    let ty = IrType::Vector {
        len: 2,
        elem: Box::new(f),
    };
    let inst = |id: &str, op| IrInst {
        result: Some(id.into()),
        ty: Some(ty.clone()),
        op,
        fp_flags: None,
        provenance_id: None,
    };
    let pair = |x, y| IrOp::CompositeConstruct {
        elements: vec![ValueRef::const_f32(x), ValueRef::const_f32(y)],
    };
    shader.functions[0].blocks[0].instructions = vec![
        inst("x", pair(-1., 2.)),
        inst("y", pair(3., -0.)),
        inst(
            "m",
            IrOp::FMod {
                lhs: ValueRef::ssa("x"),
                rhs: ValueRef::ssa("y"),
            },
        ),
    ];
    let value = verify(
        "vector",
        "ir",
        &serde_json::to_vec(&shader).unwrap(),
        "pass3",
        None,
        1,
    );
    check(&value, "pass3.domain.fmod");
    assert_eq!(
        value["obligations"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|o| o["check_id"] == "pass3.domain.fmod")
            .count(),
        2
    );
    let tiny = ir(&[(2., f32::from_bits(1))], "f_mod", true);
    check(
        &verify(
            "daz",
            "ir",
            &serde_json::to_vec(&tiny).unwrap(),
            "pass3",
            None,
            1,
        ),
        "pass3.domain.fmod",
    );
}

#[test]
fn half_and_double_floor_mod_preserve_the_divisor_zero_sign() {
    use sv_ir::{IrOp, IrType, ValueRef};
    for width in [16, 64] {
        let number = |x: f64| ValueRef::ConstFloat {
            width,
            bits: if width == 16 {
                u64::from(sv_ir::f32_to_f16_bits_rne(x as f32))
            } else {
                x.to_bits()
            },
        };
        let shader = |x, y, expected| {
            let mut m = ir(&[(0., 1.)], "f_mod", false);
            let op = &mut m.functions[0].blocks[0].instructions[0];
            op.ty = Some(IrType::Float { width });
            op.op = if expected {
                IrOp::Const { value: number(x) }
            } else {
                IrOp::FMod {
                    lhs: number(x),
                    rhs: number(y),
                }
            };
            serde_json::to_vec(&m).unwrap()
        };
        for (i, (x, y, z)) in [(-1., 3., 2.), (6., -3., -0.), (-6., 3., 0.)]
            .into_iter()
            .enumerate()
        {
            let doc = verify(
                &format!("width{width}_{i}"),
                "ir",
                &shader(x, y, false),
                "pass3,pass4",
                Some(&shader(z, 1., true)),
                0,
            );
            check(&doc, "pass3.domain.fmod");
        }
    }
}

#[test]
fn helper_loop_cannot_certify_a_cached_caller_divisor() {
    let mut doc = serde_json::to_value(ir(&[], "f_mod", false)).unwrap();
    let uint = json!({"kind":"int","width":32,"signed":false});
    let value = |x| json!({"kind":"const_int","width":32,"signed":false,"value":x});
    let v = |id: &str| json!({"kind":"ssa","id":id});
    let resource = |id: &str, slot| {
        json!({"id":id,"name":id,"binding_or_slot":slot,
        "kind":"storage_buffer","ty":uint,"element_count":2,"byte_size":8,
        "stride_bytes":4,"readable":true,"writable":true})
    };
    doc["resources"] = json!([resource("src", 0), resource("dst", 1)]);
    // A legal alias makes src[0] zero after the call. The helper alone
    // cannot establish which views were cached in the caller.
    doc["functions"][0]["blocks"][0]["instructions"] = json!([
        {"op":{"op":"store_resource","resource_id":"src","index":value(0),"value":value(1),"write_mask":1}},
        {"op":{"op":"call","callee":"helper","args":[]}},
        {"result":"d","ty":uint,"op":{"op":"load_resource","resource_id":"src","index":value(0),"bounds_checked":false}},
        {"result":"q","ty":uint,"op":{"op":"u_div","lhs":value(1),"rhs":v("d")}}
    ]);
    doc["functions"].as_array_mut().unwrap().push(json!({
        "id":"helper","name":"helper","params":[],"return_type":{"kind":"void"},
        "blocks":[
            {"id":"init","terminator":{"kind":"branch","target":"loop"}},
            {"id":"loop","structured_control":{"kind":"loop_merge","merge_block":"exit","continue_block":"loop"},
             "phis":[{"result":"i","ty":uint,"incomings":[{"block":"init","value":value(0)},{"block":"loop","value":v("next")}]}],
             "instructions":[
                {"op":{"op":"store_resource","resource_id":"dst","index":v("i"),"value":value(0),"write_mask":1}},
                {"result":"next","ty":uint,"op":{"op":"i_add","lhs":v("i"),"rhs":value(1)}},
                {"result":"again","ty":{"kind":"bool"},"op":{"op":"i_cmp","pred":"u_lt","lhs":v("next"),"rhs":value(2)}}
             ],"terminator":{"kind":"cond_branch","cond":v("again"),"true_target":"loop","false_target":"exit"}},
            {"id":"exit","terminator":{"kind":"return"}}
        ]
    }));
    let m = parse_and_validate_core_ir(&doc.to_string()).unwrap();
    let obs = sv_passes::run_pass3_core_ir(&m, None, &solver("helper")).unwrap();
    assert!(
        obs.iter()
            .any(|o| o.check_id == "pass3.coverage" && o.verdict() == sv_ir::Verdict::Unknown),
        "{obs:?}"
    );
}
