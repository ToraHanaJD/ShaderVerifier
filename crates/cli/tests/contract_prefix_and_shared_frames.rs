#![forbid(unsafe_code)]
#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::{json, Value};
use std::{fs, process::Command};
use support::Tree;
use sv_dxil_frontend::{lower_dxil_to_core_ir, DxilModule};
use sv_ir::{
    validate_core_ir, BuiltinKind, CoreSsaIr, IrOp, IrType, ResolvedToolchain, StructuredControl,
    ValueRef, Verdict, WaveIntrinsic,
};
use sv_passes::{k_induction::finite_bounds, run_pass3_core_ir};
use sv_smt::{SolverChoice, SolverConfig, SolverDispatcher};

const CS: &str = "cs_6_6";
const PS: &str = "ps_6_6";
const SAFE: &str = "PROVEN";
const HOST: &str = "CONDITIONAL_PROVEN";
const BAD: &str = "VIOLATION";
const GAP: &str = "UNKNOWN";
const COVERAGE: &str = "pass3.coverage";
const FDIV: &str = "pass3.domain.fdiv";
const RACE: &str = "pass3.race.workgroup";
const X: &str = "ubo_s0_b0_0_f0";

fn compile(target: &str, source: &str) -> Tree {
    let t = Tree::new();
    let tools = ResolvedToolchain::resolve(None, &Default::default());
    let out = Command::new(tools.dxc_bin.unwrap())
        .current_dir(&t.0)
        .args([
            "-E",
            "main",
            "-T",
            target,
            "-Gis",
            "-O3",
            "-Fo",
            "case.dxil",
        ])
        .arg(t.put("case.hlsl", source))
        .output()
        .unwrap();
    assert!(out.status.success(), "{target} {source}\n{out:?}");
    t
}

fn lower(t: &Tree) -> CoreSsaIr {
    let module = DxilModule::from_file(&t.dir("case.dxil")).unwrap();
    let ir = lower_dxil_to_core_ir(&module, &Default::default()).unwrap();
    validate_core_ir(&ir).unwrap();
    ir
}

fn ops(ir: &CoreSsaIr) -> impl Iterator<Item = &IrOp> {
    ir.entry_function()
        .unwrap()
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter().map(|i| &i.op))
}

fn verify(t: &Tree, contract: Option<&Value>, expected: &str) -> Vec<Value> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
    cmd.current_dir(&t.0).env_remove("SV_PROFILE").args([
        "verify-dxil",
        "--dxil",
        "case.dxil",
        "--solver",
        "z3",
        "--passes",
        "pass1,pass2,pass3",
        "--receipt-out",
        "receipt.json",
        "--export-smt-dir",
        "queries",
    ]);
    if let Some(dc) = contract {
        cmd.arg("--contracts")
            .arg(t.put("contract.json", &dc.to_string()));
    }
    let out = cmd.output().unwrap();
    let code = match expected {
        BAD => 1,
        GAP => 2,
        _ => 0,
    };
    let doc: Value = serde_json::from_slice(&fs::read(t.dir("receipt.json")).unwrap()).unwrap();
    assert_eq!(
        out.status.code(),
        Some(code),
        "{out:?}\n{}",
        doc["obligations"]
    );
    assert_eq!(
        doc["inputs"]["extra_artifacts"]["dxil_validator_status"],
        "valid"
    );
    assert_eq!(doc["verdict"], expected, "{}", doc["obligations"]);
    let rows: Vec<_> = doc["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|o| o["pass_id"] == "pass3")
        .cloned()
        .collect();
    assert!(!rows.is_empty());
    rows
}

fn statuses(t: &Tree, query: &str) -> Vec<String> {
    let mut results = Vec::new();
    for entry in fs::read_dir(t.dir("queries")).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy();
        if name.starts_with(query) && name.ends_with(".result.json") {
            let result: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            if name.starts_with("p3_dom_") {
                assert!(result["timeout_ms"].as_u64().unwrap() <= 1000);
            }
            results.push(result["status"].as_str().unwrap().to_owned());
        }
    }
    results.sort();
    results
}

fn check<'a>(rows: &'a [Value], id: &str, verdict: &str) -> &'a Value {
    rows.iter()
        .find(|o| o["check_id"] == id && o["verdict"] == verdict)
        .unwrap_or_else(|| panic!("missing {id} {verdict} in {rows:?}"))
}

fn coverage(rows: &[Value]) {
    assert_eq!(rows[0]["check_id"], COVERAGE, "{rows:?}");
    assert_eq!(rows[0]["verdict"], GAP);
    assert!(rows[0]["counterexample"].is_null());
}

fn only_gap(rows: &[Value]) {
    coverage(rows);
    assert_eq!(rows.len(), 1, "{rows:?}");
}

fn prefix<'a>(rows: &'a [Value], rule: &str, applied: bool) -> &'a Value {
    coverage(rows);
    assert_eq!(rows.len(), 2);
    let cx = &check(rows, rule, BAD)["counterexample"];
    assert_eq!(cx["scope"], "read_only_prefix");
    assert_eq!(cx["contract_applied"], applied);
    assert!(cx["prefix_event"].is_u64() && cx["hazard"].is_string());
    cx
}

fn domain(expression: &str, witness: f32) -> Value {
    json!({
        "schema_version":"domain_contract.v1", "contract_set_id":"inputs",
        "symbols":[{"name":"x","ty":"fp32","binding_source":X}],
        "contracts":[{"contract_id":"range","expression":expression}],
        "vacuity_guard":{"canonical_witness":{"x":witness}}
    })
}

fn includes_zero() -> Value {
    // The canonical example is intentionally different from the fault.
    domain("x >= -1.0 && x <= 1.0", 1.0)
}

fn compute(body: &str) -> Tree {
    compile(
        CS,
        &format!(
            r#"
        cbuffer Fields : register(b0) {{float x:packoffset(c0); uint n:packoffset(c1);}};
        cbuffer Later : register(b1) {{float y;}};
        RWStructuredBuffer<float> dst : register(u0);
        [numthreads(8,1,1)] void main(uint t:SV_GroupIndex) {{
            float a=0.0;
            {body}
            dst[t]=a+y;
        }}"#
        ),
    )
}

const DYNAMIC: &str = "[loop] while(a<float(n)) {a=a*1.125+float(t);}";

fn before_loop() -> Tree {
    compute(&format!("a=1.0/x; {DYNAMIC}"))
}

#[test]
fn prefix_respects_the_active_domain_and_keeps_coverage() {
    let t = before_loop();
    let rows = verify(&t, Some(&includes_zero()), BAD);
    let cx = prefix(&rows, FDIV, true);
    let x = cx[X].as_f64().unwrap();
    assert!((-1.0..=1.0).contains(&x));
    assert_eq!(x, 0.0);
    only_gap(&verify(
        &t,
        Some(&domain("x >= 1.0 && x <= 10.0", 2.0)),
        GAP,
    ));
    prefix(&verify(&t, None, BAD), FDIV, false);
}

#[test]
fn prefix_rejects_inconsistent_or_unwitnessed_contracts() {
    let t = before_loop();
    for dc in [
        domain("x >= 1.0 && x <= -1.0", 1.0),
        domain("x >= -1.0 && x <= 1.0", 2.0),
    ] {
        only_gap(&verify(&t, Some(&dc), GAP));
    }
    let mut missing = includes_zero();
    missing["vacuity_guard"]["canonical_witness"] = json!({});
    only_gap(&verify(&t, Some(&missing), GAP));
}

#[test]
fn post_cut_aliases_share_one_physical_input() {
    let t = before_loop();
    let ir = lower(&t);
    let blocks = &ir.entry_function().unwrap().blocks;
    let cut = blocks
        .iter()
        .position(|b| {
            matches!(
                b.structured_control,
                Some(StructuredControl::LoopMerge { .. })
            )
        })
        .unwrap();
    let late = ir.resources.iter().find(|r| r.name == "Later").unwrap();
    let reads_late = |b: &sv_ir::IrBlock| {
        b.instructions.iter().any(
            |i| matches!(&i.op, IrOp::LoadResource {resource_id, ..} if *resource_id == late.id),
        )
    };
    assert!(blocks[cut + 1..].iter().any(reads_late));
    assert!(!blocks[..=cut].iter().any(reads_late));

    let mut dc = includes_zero();
    for name in ["left", "right"] {
        dc["symbols"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name":name,"ty":"fp32","binding_source":"ubo_s0_b1_0_f0"}));
    }
    dc["contracts"]
        .as_array_mut()
        .unwrap()
        .push(json!({"contract_id":"later","expression":"left >= 1.0 && right <= -1.0"}));
    dc["vacuity_guard"]["canonical_witness"] = json!({"x":1,"left":1,"right":-1});
    only_gap(&verify(&t, Some(&dc), GAP));
    // A failed joint witness must stop before the first hazard query.
    assert_eq!(statuses(&t, "pass3_prefix_vacuity"), ["unsat"]);
    assert!(statuses(&t, "p3_dom_").is_empty());
    dc["contracts"][1]["expression"] = json!("left >= 1.0 && right <= 1.0");
    dc["vacuity_guard"]["canonical_witness"]["right"] = json!(1);
    let rows = verify(&t, Some(&dc), BAD);
    let cx = prefix(&rows, FDIV, true);
    assert_eq!(cx["left"], 1.0);
    assert_eq!(cx["right"], 1.0);
    // Aliased post-cut symbols with incompatible sorts must fail closed rather than error.
    let mut mismatched = includes_zero();
    mismatched["symbols"].as_array_mut().unwrap().extend([
        json!({"name":"left","ty":"fp32","binding_source":"ubo_s0_b1_0_f0"}),
        json!({"name":"right","ty":"u32","binding_source":"ubo_s0_b1_0_f0"}),
    ]);
    mismatched["vacuity_guard"]["canonical_witness"] = json!({"x":1,"left":1,"right":1});
    only_gap(&verify(&t, Some(&mismatched), GAP));
}

#[test]
fn counted_prefix_keeps_the_loop_and_stops_at_partial_joins() {
    let t = compute(&format!(
        r#"
        [loop] for(uint i=0; i<(n&7u); ++i) {{a+=float(t)/(i+1);}}
        a+=1.0/x; {DYNAMIC}"#
    ));
    assert_eq!(
        finite_bounds(&lower(&t)).into_values().collect::<Vec<_>>(),
        [7]
    );
    let rows = verify(&t, Some(&includes_zero()), BAD);
    assert_eq!(prefix(&rows, FDIV, true)["prefix_event"], 1);
    // A bypass edge reaches the join, but the loop's exit is missing.
    let after = compute(&format!("a=float(t); {DYNAMIC} a+=1.0/x;"));
    only_gap(&verify(&after, Some(&includes_zero()), GAP));
}

#[test]
fn early_break_requires_a_confirmed_iteration() {
    let dc = json!({
        "schema_version":"domain_contract.v1","contract_set_id":"first",
        "symbols":[{"name":"n","ty":"u32","binding_source":"ubo_s0_b0_1_f0"}],
        "contracts":[{"contract_id":"stop","expression":"n == 0"}],
        "vacuity_guard":{"canonical_witness":{"n":0}}
    });
    for (divisor, expected) in [("1u-i", GAP), ("i", BAD)] {
        let t = compute(&format!(
            r#"
            [loop] for(uint i=0; i<1024; ++i) {{
                a+=float((t+2u)/({divisor}));
                if(i==n) break;
            }} {DYNAMIC}"#
        ));
        assert_eq!(
            finite_bounds(&lower(&t)).into_values().collect::<Vec<_>>(),
            [1024]
        );
        let rows = verify(&t, Some(&dc), expected);
        if expected == GAP {
            only_gap(&rows);
            assert_eq!(statuses(&t, "p3_dom_"), ["sat", "unsat"]);
        } else {
            let cx = prefix(&rows, "pass3.domain.udiv", true);
            assert!(cx
                .as_object()
                .unwrap()
                .iter()
                .any(|(name, v)| name.starts_with("arbitrary_iteration_") && v == 0));
        }
    }
}

#[test]
fn wave_and_quad_cuts_keep_only_prior_hazards() {
    for (op, trigger) in [
        ("WaveActiveBitOr", "dx.op.wave"),
        ("QuadReadAcrossX", "dx.op.quad"),
    ] {
        let t = compute(&format!(
            r#"
            a=1.0/x;
            [loop] for(uint i=t; i<512; i+=32) {{a+=float({op}(t+i));}}"#
        ));
        let rows = verify(&t, Some(&includes_zero()), BAD);
        prefix(&rows, FDIV, true);
        assert!(rows[0]["detail"].as_str().unwrap().contains(trigger));
    }
}

fn shared(writes: &str) -> Tree {
    let t = compile(
        CS,
        &format!(
            r#"
        groupshared uint data[128];
        RWStructuredBuffer<uint> dst:register(u0);
        [numthreads(8,1,1)] void main(uint t:SV_GroupIndex) {{
            [loop] for(uint i=0; i<4; ++i) {{ {writes} }}
            GroupMemoryBarrierWithGroupSync();
            dst[t]=data[t];
        }}"#
        ),
    );
    assert_eq!(
        finite_bounds(&lower(&t)).into_values().collect::<Vec<_>>(),
        [4]
    );
    t
}

#[test]
fn four_shared_offsets_keep_the_cross_thread_race_check() {
    for (base, expected) in [("16*t+4*i", SAFE), ("4*i", BAD)] {
        let t = shared(&format!(
            "uint b={base}; data[b]=t; data[b+1]=i; data[b+2]=t*i; data[b+3]=t+i;"
        ));
        assert_eq!(
            ops(&lower(&t))
                .filter(|op| matches!(op, IrOp::StoreShared { .. }))
                .count(),
            4
        );
        let rows = verify(&t, None, expected);
        check(&rows, "pass3.oob.workgroup", SAFE);
        let race = check(&rows, RACE, expected);
        assert!(rows.iter().all(|r| r["check_id"] != COVERAGE));
        if expected == BAD {
            let cx = &race["counterexample"];
            assert_eq!(cx["conflict_kind"], "write-write");
            assert_ne!(cx["tid_x_a"], cx["tid_x_b"]);
        }
    }
}

#[test]
fn shared_offset_spanning_a_whole_step_is_rejected() {
    let t = shared("uint b=16*t+2*i; data[b]=t; data[b+2]=t*i;");
    let rows = verify(&t, None, GAP);
    only_gap(&rows);
    assert!(rows[0]["detail"]
        .as_str()
        .unwrap()
        .contains("missing disjoint"));
}

fn divergent_wave(expr: &str, add_one: bool, op: WaveIntrinsic) -> Tree {
    let extra = if add_one { "+1.0" } else { "" };
    let t = compute(&format!(
        r#"
        [loop] for(uint i=t; i<512; i+=32) {{
            [branch] if(i&1u) a+=1.0/(float({expr}){extra});
        }}"#
    ));
    let ir = lower(&t);
    assert!(
        ops(&ir).any(|i| matches!(i, IrOp::WaveOp { intrinsic: Some(k), .. } if *k == op)),
        "{expr}"
    );
    t
}

#[test]
fn zero_reductions_are_exact_on_divergent_visits() {
    use WaveIntrinsic::*;
    for (expr, op) in [
        ("WaveActiveCountBits(false)", Count),
        ("WavePrefixCountBits(false)", PrefixCount),
        ("WaveActiveBallot(false).x", Ballot),
        ("WaveActiveBallot(false).w", Ballot),
        ("WaveActiveSum(0u)", Sum),
        ("WavePrefixSum(0u)", PrefixSum),
        ("WaveActiveSum(uint64_t(0))", Sum),
        ("WavePrefixSum(uint64_t(0))", PrefixSum),
    ] {
        for (add_one, verdict) in [(true, SAFE), (false, BAD)] {
            let rows = verify(&divergent_wave(expr, add_one, op), None, verdict);
            check(&rows, FDIV, verdict);
        }
    }
}

#[test]
fn mask_dependent_reductions_stay_unresolved_in_a_varying_loop() {
    use WaveIntrinsic::*;
    for (expr, op) in [
        ("WaveActiveCountBits(true)", Count),
        ("WavePrefixCountBits(true)", PrefixCount),
        ("WaveActiveBallot(true).x", Ballot),
        ("WaveActiveSum(1u)", Sum),
        ("WavePrefixSum(1u)", PrefixSum),
        ("WaveActiveBitXor(1u)", Xor),
        ("WaveReadLaneFirst(t)", ReadFirst),
        ("WaveActiveBitOr(i)", Or),
    ] {
        let rows = verify(&divergent_wave(expr, true, op), None, GAP);
        only_gap(&rows);
        assert!(rows[0]["detail"].as_str().unwrap().contains("dx.op.wave"));
    }
}

fn pixel(arg: &str) -> Tree {
    compile(
        PS,
        &format!(
            r#"
        cbuffer Fields : register(b0) {{float x;}};
        float main(nointerpolation uint t:TEXCOORD, float4 pos:SV_Position):SV_Target {{
            float a=0;
            [loop] for(uint i=0; i<4; ++i) {{
                [branch] if(t>i) a+=1.0/float(WaveReadLaneFirst({arg}));
            }}
            return a;
        }}"#
        ),
    )
}

#[test]
fn pixel_read_first_requires_a_uniform_source() {
    let uniform = pixel("x");
    assert!(ops(&lower(&uniform)).any(|i| matches!(
        i,
        IrOp::WaveOp {
            intrinsic: Some(WaveIntrinsic::ReadFirst),
            ..
        }
    )));
    let dc = domain("x >= 1.0", 1.0);
    check(&verify(&uniform, Some(&dc), HOST), FDIV, HOST);
    check(&verify(&uniform, Some(&includes_zero()), BAD), FDIV, BAD);
    for varying in ["t", "pos.x", "WaveGetLaneIndex()"] {
        only_gap(&verify(&pixel(varying), None, GAP));
    }
}

#[test]
fn pixel_identity_rejects_compute_coordinates_and_undefined_operands() {
    let original = lower(&pixel("WaveGetLaneIndex()"));
    let solver = SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        ..Default::default()
    });
    for source in [
        BuiltinKind::WorkgroupId,
        BuiltinKind::NumWorkgroups,
        BuiltinKind::LocalInvocationId,
        BuiltinKind::LocalInvocationIndex,
        BuiltinKind::SubgroupSize,
    ] {
        let mut ir = original.clone();
        let inst = ir
            .functions
            .iter_mut()
            .flat_map(|f| &mut f.blocks)
            .flat_map(|b| &mut b.instructions)
            .find(|i| {
                matches!(
                    i.op,
                    IrOp::ReadBuiltin {
                        builtin: BuiltinKind::SubgroupInvocationId,
                        ..
                    }
                )
            })
            .unwrap();
        let component = matches!(
            source,
            BuiltinKind::WorkgroupId | BuiltinKind::NumWorkgroups | BuiltinKind::LocalInvocationId
        )
        .then_some(0);
        inst.op = IrOp::ReadBuiltin {
            builtin: source,
            component,
        };
        validate_core_ir(&ir).unwrap();
        let rows = run_pass3_core_ir(&ir, None, &solver).unwrap();
        if source == BuiltinKind::SubgroupSize {
            assert!(rows
                .iter()
                .any(|r| r.check_id == FDIV && r.verdict() == Verdict::Proven));
        } else {
            assert!(
                rows.iter()
                    .any(|r| r.check_id == COVERAGE && r.verdict() == Verdict::Unknown),
                "{source:?} {rows:?}"
            );
        }
    }
    let mut ir = original;
    let args = ir
        .functions
        .iter_mut()
        .flat_map(|f| &mut f.blocks)
        .flat_map(|b| &mut b.instructions)
        .find_map(|i| match &mut i.op {
            IrOp::WaveOp { args, .. } => Some(args),
            _ => None,
        })
        .unwrap();
    args[0] = ValueRef::Undef {
        ty: IrType::Int {
            width: 32,
            signed: false,
        },
    };
    validate_core_ir(&ir).unwrap();
    let rows = run_pass3_core_ir(&ir, None, &solver).unwrap();
    assert!(rows
        .iter()
        .any(|r| r.check_id == COVERAGE && r.verdict() == Verdict::Unknown));
}
