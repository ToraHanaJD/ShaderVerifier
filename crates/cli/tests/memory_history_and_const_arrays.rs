#![forbid(unsafe_code)]

use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
use sv_dxil_frontend::{lower_dxil_to_core_ir, DxilModule, LlvmConst, LlvmType, LlvmValue};
use sv_ir::*;
use sv_passes::symexec::{CoreIrSymExec, SymExecSliceTarget};
use sv_smt::{SmtDag, SolverChoice, SolverConfig, SolverDispatcher};

const ASSUME: &str = "--assume-disjoint-srv-uav";
const BARRIER: &str = "pass2.barrier_uniformity";
const DIV: &str = "pass3.domain.fdiv";
const OOB: &str = "pass3.oob.buffer";
const CONDITIONAL: &str = "CONDITIONAL_PROVEN";
const UNKNOWN: &str = "UNKNOWN";
const PROVEN: &str = "PROVEN";
const BAD: &str = "VIOLATION";

struct Case(PathBuf);

impl Case {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "memhist-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, name: &str, contents: &str) {
        fs::write(self.0.join(name), contents).unwrap();
    }

    fn compile(&self, source: &str) {
        self.write("case.hlsl", source);
        let tools = ResolvedToolchain::resolve(None, &Default::default());
        let out = Command::new(tools.dxc_bin.unwrap())
            .current_dir(&self.0)
            .args([
                "-E",
                "main",
                "-T",
                "cs_6_6",
                "-O3",
                "-Gis",
                "-Fo",
                "case.dxil",
                "case.hlsl",
            ])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
    }

    fn module(&self) -> DxilModule {
        DxilModule::from_file(&self.0.join("case.dxil")).unwrap()
    }

    fn core(&self) -> CoreSsaIr {
        lower_dxil_to_core_ir(&self.module(), &Default::default()).unwrap()
    }

    fn run(&self, passes: &str, flags: &[&str], expected: &str) -> Value {
        let wgsl = self.0.join("case.wgsl").is_file();
        let args = if wgsl {
            ["verify-wgsl", "--wgsl", "case.wgsl"]
        } else {
            ["verify-dxil", "--dxil", "case.dxil"]
        };
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
        let file = self.0.join("out.json");
        if file.exists() {
            fs::remove_file(&file).unwrap();
        }
        let out = cmd
            .current_dir(&self.0)
            .env_remove("SV_PROFILE")
            .args(args)
            .args([
                "--solver",
                "z3",
                "--passes",
                passes,
                "--receipt-out",
                "out.json",
            ])
            .args(flags)
            .output()
            .unwrap();
        let data = fs::read(file).unwrap_or_else(|_| panic!("{cmd:?} {out:?}"));
        let doc: Value = serde_json::from_slice(&data).unwrap();
        let code = match expected {
            BAD => 1,
            UNKNOWN => 2,
            _ => 0,
        };
        assert_eq!(
            (out.status.code(), doc["verdict"].as_str()),
            (Some(code), Some(expected)),
            "{cmd:?} {} {}",
            doc["obligations"],
            String::from_utf8_lossy(&out.stderr)
        );
        doc
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn solver() -> SolverDispatcher {
    SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        ..Default::default()
    })
}

fn check<'a>(doc: &'a Value, rule: &str, expected: &str) -> &'a Value {
    let ob = doc["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["check_id"] == rule && o["verdict"] == expected)
        .unwrap_or_else(|| panic!("missing {rule} {expected} in {}", doc["obligations"]));
    if expected == BAD {
        assert!(ob["counterexample"].is_object());
    }
    ob
}

fn conditional(doc: &Value, rule: &str) {
    assert_eq!(doc["engine_flags"]["disjoint_static_srv_uav"], true);
    let ob = check(doc, rule, CONDITIONAL);
    assert!(ob["detail"]
        .as_str()
        .unwrap()
        .contains("host premise: static SRV/UAV"));
    assert!(doc["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .all(|o| o["verdict"] != PROVEN));
}

const HEAD: &str = r#"
StructuredBuffer<uint> src:register(t0);
RWBuffer<uint> dst:register(u0);
[numthreads(8,1,1)] void main(uint i:SV_GroupIndex) {
    uint v=src[i];
"#;

#[test]
fn dxil_complete_partitions_remove_opaque_control_from_barriers_and_arithmetic() {
    let t = Case::new();
    for (body,branches,switches) in [
        ("[branch] if (v==0) dst[i]=0; else [branch] if (v==1) dst[i]=1; else dst[i]=2;",2,0),
        ("[branch] if (v==0) dst[i]=0; else [branch] if (v<6) { [branch] if (v==3) dst[i]=3; else dst[i]=4; } else dst[i]=5;",3,0),
        ("[forcecase] switch(v){case 1:case 2:dst[i]=2;break;case 3:dst[i]=3;break; case 4:dst[i]=4;break;default:dst[i]=5;break;}",0,1),
        ("[branch] if (v<8) { [forcecase] switch(v) {case 1:dst[i]=1;break;case 2:dst[i]=2;break;case 3:dst[i]=3;break;default:dst[i]=4;break;} } else dst[i]=5;",1,1),
    ] {
        t.compile(&format!("{HEAD} {body} GroupMemoryBarrierWithGroupSync(); dst[i]=23u/(i+1u); }}"));
        let ir=t.core();
        let blocks=&ir.entry_function().unwrap().blocks;
        assert!(blocks.iter().filter(|b| matches!(b.terminator,IrTerminator::CondBranch{..})).count()>=branches);
        assert_eq!(blocks.iter().filter(|b| matches!(b.terminator,IrTerminator::Switch{..})).count(),switches);
        // Exercise the actual sliced trace, including the branch producer.
        let mut dag=SmtDag::new();
        let trace=CoreIrSymExec::execute_entry_with_slice(&ir,&mut dag,"single","",16,false,false,false,SymExecSliceTarget::Pass2Uniformity);
        assert_eq!(trace.uniformity_sites.len(),1);
        let active=trace.uniformity_sites[0].active_after_discard;
        assert_eq!(active,dag.lit_bool(true));
        assert!(dag.collect_slice(&[active]).opaque_refs.is_empty());
        let doc=t.run("pass2,pass3",&[],PROVEN);
        check(&doc,BARRIER,PROVEN);
        check(&doc,"pass3.domain.udiv",PROVEN);
    }
}

#[test]
fn dxil_divergent_barrier_partial_switch_and_return_preserve_guards() {
    let t = Case::new();
    for body in [
        "if(i==0) { GroupMemoryBarrierWithGroupSync(); dst[i]=1; } else if(i==1) dst[i]=2; else dst[i]=3;",
        "if(i==0) return; else if(i==1) dst[i]=1; else dst[i]=2; GroupMemoryBarrierWithGroupSync(); dst[i]=3;",
        "[forcecase] switch(i){case 0:return;case 1:dst[i]=1;break;case 2:dst[i]=2;break;default:dst[i]=3;break;} GroupMemoryBarrierWithGroupSync(); dst[i]=4;"
    ] {
        t.compile(&format!("{HEAD} {body} }}"));
        check(&t.run("pass2",&[],BAD),BARRIER,BAD);
    }
    t.compile(&format!(
        "{HEAD} if (v==0) return; GroupMemoryBarrierWithGroupSync(); dst[i]=1; }}"
    ));
    let doc = t.run("pass2", &[], UNKNOWN);
    assert!(check(&doc, BARRIER, UNKNOWN)["detail"]
        .as_str()
        .unwrap()
        .contains("memory_history"));
}

#[test]
fn wgsl_switch_with_nested_branch_reconverges_after_a_shared_atomic() {
    let t = Case::new();
    t.write(
        "case.wgsl",
        r#"
var<workgroup> count: atomic<u32>;
@group(0) @binding(0) var<storage,read_write> dst:array<u32,8>;
@compute @workgroup_size(8) fn main(@builtin(local_invocation_index) i:u32) {
    let v=atomicAdd(&count,1u);
    switch v {
        case 0u, 1u: { if (v==0u) {dst[i]=0u;} else {dst[i]=1u;} }
        case 2u: {dst[i]=2u;}
        default: {dst[i]=3u;}
    }
    workgroupBarrier();
}"#,
    );
    for flags in [
        &[][..],
        &["--enable-barrier-perm", "--enable-k-induction"][..],
    ] {
        check(&t.run("pass2", flags, PROVEN), BARRIER, PROVEN);
    }
}

fn kernel(kind: &str, add: &str, atomic: bool) -> String {
    let atom = if atomic {
        "InterlockedAdd(count[0],1);"
    } else {
        ""
    };
    let reg = if kind.starts_with("RW") { "u1" } else { "t0" };
    format!(
        r#"
{kind} src:register({reg});
RWBuffer<float> dst:register(u0);
RWStructuredBuffer<uint> count:register(u2);
[numthreads(8,1,1)] void main(uint i:SV_GroupIndex) {{
    {atom}
    float x=src[i].x;
    dst[i]=12.0f / float((asuint(x)&1u)+{add});
}}"#
    )
}

const STRUCTURED: &str = "StructuredBuffer<float4>";

fn snapshot(writer: &str, alias: bool) -> Value {
    let mut doc: Value =
        serde_json::from_str(include_str!("../../../examples/sm66/heap2.json")).unwrap();
    let slots = &mut doc["resource_heap"]["slots"];
    slots[0]["static_resource_id"] = json!("dx_srv_s0_r0_id0");
    slots[0]["element_stride"] = json!(16);
    slots[0]["byte_length"] = json!(128);
    slots[1]["static_resource_id"] = json!(writer);
    slots[1]["view_kind"] = json!("UAV");
    slots[1]["writable"] = json!(true);
    slots[1]["byte_length"] = json!(128);
    if alias {
        slots[1]["allocation_id"] = json!("A");
    }
    doc
}

fn witness(doc: &Value) {
    assert_eq!(
        check(doc, DIV, BAD)["counterexample"]["binding_layout"],
        "distinct physical buffers"
    );
}

#[test]
fn dxil_structured_divisor_needs_explicit_separation_and_reports_its_use() {
    let t = Case::new();
    t.compile(&kernel(STRUCTURED, "1u", false));
    let strict = t.run("pass3", &[], UNKNOWN);
    assert!(strict["engine_flags"]
        .get("disjoint_static_srv_uav")
        .is_none());
    assert!(check(&strict, DIV, UNKNOWN)["detail"]
        .as_str()
        .unwrap()
        .contains("structured binding alias"));
    t.write("premise.json",r#"{"schema_version":"domain_contract.v1","contract_set_id":"separation","disjoint_static_srv_uav":true}"#);
    for flags in [
        &[ASSUME][..],
        &[ASSUME, "--enable-sep-heap"],
        &["--profile", "ue5-default"],
        &["--profile", "threejs-default"],
        &["--contracts", "premise.json"],
    ] {
        conditional(&t.run("pass3", flags, CONDITIONAL), DIV);
    }
    t.compile(&kernel(STRUCTURED, "0u", false));
    witness(&t.run("pass3", &[], BAD));
    check(&t.run("pass3", &[ASSUME], BAD), DIV, BAD);
}

#[test]
fn distinct_witness_preserves_active_clauses_and_does_not_certify_unsat() {
    let t = Case::new();
    t.compile(&kernel(STRUCTURED, "i", false));
    // A zero divisor requires i == 0. The non-vacuity witness i == 1 is
    // deliberately different from any admissible counterexample.
    for (constraint, expected) in [("lane >= 0", BAD), ("lane > 0", UNKNOWN)] {
        let dc = json!({
            "schema_version":"domain_contract.v1","contract_set_id":"lane_range",
            "symbols":[{"name":"lane","ty":"u32","binding_source":"tid_x"}],
            "contracts":[{"contract_id":"range","expression":constraint}],
            "vacuity_guard":{"canonical_witness":{"lane":1}}
        });
        t.write("range.json", &dc.to_string());
        let flags = ["--contracts", "range.json"];
        let doc = t.run("pass3", &flags, expected);
        if expected == BAD {
            witness(&doc);
        } else {
            check(&doc, DIV, UNKNOWN);
            conditional(
                &t.run("pass3", &["--contracts", "range.json", ASSUME], CONDITIONAL),
                DIV,
            );
        }
    }
}

#[test]
fn explicit_or_uncertain_alias_blocks_both_proof_and_distinct_witness() {
    let t = Case::new();
    let mut heap = snapshot("dx_uav_s0_r0_id0", true);
    for add in ["0u", "1u"] {
        t.compile(&kernel(STRUCTURED, add, false));
        t.write("heap.json", &heap.to_string());
        for flags in [
            &["--contracts", "heap.json"][..],
            &["--contracts", "heap.json", ASSUME, "--enable-sep-heap"],
        ] {
            check(&t.run("pass3", flags, UNKNOWN), DIV, UNKNOWN);
        }
    }
    let flags = ["--contracts", "heap.json", ASSUME];
    heap["resource_heap"]["slots"][1]
        .as_object_mut()
        .unwrap()
        .remove("static_resource_id");
    t.write("heap.json", &heap.to_string());
    check(&t.run("pass3", &flags, UNKNOWN), DIV, UNKNOWN);
    t.write(
        "heap.json",
        &snapshot("dx_uav_s0_r0_id0", false).to_string(),
    );
    conditional(&t.run("pass3", &flags, CONDITIONAL), DIV);
}

#[test]
fn typed_srv_atomic_history_and_same_allocation_override() {
    let t = Case::new();
    let flags = ["--contracts", "heap.json"];
    let assume = ["--contracts", "heap.json", ASSUME];
    for add in ["1u", "0u"] {
        let source = kernel("Buffer<float>", add, true).replace("register(u2)", "register(u1)");
        t.compile(&source);
        // The snapshot supplies the independently required bounds on the atomic.
        let mut heap = snapshot("dx_uav_s0_r1_id1", false);
        heap["resource_heap"]["slots"][0]["format"] = json!("r32_float");
        heap["resource_heap"]["slots"][0]["element_stride"] = json!(4);
        t.write("heap.json", &heap.to_string());
        if add == "1u" {
            check(&t.run("pass3", &flags, UNKNOWN), DIV, UNKNOWN);
            conditional(&t.run("pass3", &assume, CONDITIONAL), DIV);
        } else {
            witness(&t.run("pass3", &flags, BAD));
            check(&t.run("pass3", &assume, BAD), DIV, BAD);
        }
        heap["resource_heap"]["slots"][1]["allocation_id"] = json!("A");
        t.write("heap.json", &heap.to_string());
        check(&t.run("pass3", &assume, UNKNOWN), DIV, UNKNOWN);
    }
}

#[test]
fn two_uav_bindings_never_use_the_srv_premise() {
    let t = Case::new();
    t.compile(&kernel("RWBuffer<float>", "1u", false));
    for flags in [&[ASSUME][..], &[ASSUME, "--enable-sep-heap"]] {
        let doc = t.run("pass3", flags, UNKNOWN);
        check(&doc, DIV, UNKNOWN);
        assert!(!doc["obligations"]
            .to_string()
            .contains("host premise: static SRV/UAV"));
    }
}

#[test]
fn uniformity_and_equivalence_inherit_the_used_premise() {
    let t = Case::new();
    t.compile(
        r#"StructuredBuffer<uint> src:register(t0); RWBuffer<uint> dst:register(u0);
        [numthreads(8,1,1)] void main(uint i:SV_GroupIndex){
           if (src[0]==0u) { GroupMemoryBarrierWithGroupSync(); dst[i]=1; }
        }"#,
    );
    check(&t.run("pass2", &[], UNKNOWN), BARRIER, UNKNOWN);
    conditional(&t.run("pass2", &[ASSUME], CONDITIONAL), BARRIER);

    t.compile(
        r#"StructuredBuffer<uint> src:register(t0); RWBuffer<uint> dst:register(u0);
        [numthreads(1,1,1)] void main(){dst[0]=src[0]+1;}"#,
    );
    let ir = t.core();
    let dispatcher = solver();
    for enable_sep_heap in [false, true] {
        let flags = EngineFeatureFlags {
            disjoint_static_srv_uav: true,
            enable_sep_heap,
            ..Default::default()
        };
        let (obs, _, _, _) =
            sv_passes::run_pass4_core_ir_with_flags(&ir, &ir, None, &dispatcher, flags).unwrap();
        assert!(!obs.is_empty());
        for ob in obs {
            assert_eq!(ob.verdict(), Verdict::ConditionalProven, "{ob:?}");
            assert!(ob
                .detail
                .as_ref()
                .unwrap()
                .contains("host premise: static SRV/UAV"));
        }
    }
}

fn table_shader(index: &str, third: &str) -> String {
    format!(
        r#"
cbuffer Params:register(b0) {{ uint idx; float value; }}
static const uint IndexBuffer[18] = {{3,2,1,0,2,1,3,0,1,0,2,1,2,3,1,2,0,2}};
static const float TexCoords[4] = {{0.5f,1.75f,{third},3.0f}};
RWBuffer<float> dst:register(u0);
[numthreads(32,1,1)] void main(uint3 tid:SV_DispatchThreadID) {{
    dst[tid.x]=value/TexCoords[IndexBuffer[{index}]];
}}"#
    )
}

#[test]
fn dxil_constant_tables_preserve_integer_and_float_bits_and_exact_divisor() {
    let t = Case::new();
    t.compile(&table_shader("tid.x & 3u", "-1.25f"));
    let ir = t.core();
    validate_core_ir(&ir).unwrap();
    let ops = ir
        .entry_function()
        .unwrap()
        .blocks
        .iter()
        .flat_map(|b| &b.instructions);
    let tables: Vec<_> = ops
        .clone()
        .filter_map(|i| match &i.op {
            IrOp::ConstantLookup { elements, .. } => Some(elements.as_slice()),
            _ => None,
        })
        .collect();
    assert_eq!(tables.len(), 2);
    assert_eq!(
        tables[0],
        &[3, 2, 1, 0, 2, 1, 3, 0, 1, 0, 2, 1, 2, 3, 1, 2, 0, 2]
    );
    assert_eq!(tables[1], &[0.5f32, 1.75, -1.25, 3.0].map(f32::to_bits));
    assert!(!ops
        .into_iter()
        .any(|i| matches!(&i.op,IrOp::Opaque{op_name,..} if op_name=="dxil.load")));
    let doc = t.run("pass3", &[], PROVEN);
    let bounds: Vec<_> = doc["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|o| o["check_id"] == OOB)
        .collect();
    assert_eq!(bounds.len(), 2);
    assert!(bounds.iter().all(|o| o["verdict"] == PROVEN));
    check(&doc, DIV, PROVEN);

    t.compile(&table_shader("tid.x & 3u", "0.0f"));
    let bad = t.run("pass3", &[], BAD);
    check(&bad, DIV, BAD);
    check(&bad, OOB, PROVEN);

    // IndexBuffer[0] and [2] do not select the zero at TexCoords[2].
    t.compile(&table_shader("tid.x & 2u", "0.0f"));
    check(&t.run("pass3", &[], PROVEN), DIV, PROVEN);
}

#[test]
fn cbv_index_exposes_oob_and_exact_end_boundary() {
    let t = Case::new();
    t.compile(&table_shader("idx", "-1.25f"));
    let doc = t.run("pass3", &[], BAD);
    let cx = &check(&doc, OOB, BAD)["counterexample"];
    assert!(cx["index"].as_u64().unwrap() >= 18, "{cx}");
    for (val, expected) in [(17, PROVEN), (18, BAD)] {
        let dc = json!({
            "schema_version":"domain_contract.v1","contract_set_id":"table",
            "symbols":[{"name":"idx","ty":"u32","binding_source":"ubo_s0_b0_0_f0","host_verified":true}],
            "contracts":[{"contract_id":"fixed","expression":format!("idx == {val}"),"host_verified":true}],
            "vacuity_guard":{"canonical_witness":{"idx":val}}
        });
        t.write("index.json", &dc.to_string());
        check(
            &t.run("pass3", &["--contracts", "index.json"], expected),
            OOB,
            expected,
        );
    }
}

#[test]
fn oversized_tables_and_unmodeled_initializers_are_never_symbolic_inputs() {
    let t = Case::new();
    for (n, expected) in [(256, PROVEN), (257, UNKNOWN)] {
        let data = (0..n)
            .map(|i| (i * 37 % 151 + 1).to_string())
            .collect::<Vec<_>>()
            .join(",");
        t.compile(&format!(r#"static const uint table[{n}]={{{data}}}; RWBuffer<uint> dst:register(u0);
            [numthreads(8,1,1)] void main(uint3 tid:SV_DispatchThreadID){{dst[tid.x]=table[tid.x%{n}u];}}"#));
        let d = t.run("pass3", &[], expected);
        if n == 256 {
            check(&d, OOB, PROVEN);
        } else {
            assert!(d["obligations"]
                .to_string()
                .contains("untracked_pointer_or_access_width"));
        }
    }

    t.compile(&table_shader("tid.x & 3u", "1.25f"));
    let original = t.module();
    let (id, init, ty) = original
        .global_values
        .iter()
        .enumerate()
        .find_map(|(i, g)| {
            let LlvmValue::Global {
                is_constant: true,
                initializer: Some(init),
                ty,
                ..
            } = g
            else {
                return None;
            };
            let LlvmType::Pointer(array, 0) = original.types[*ty] else {
                return None;
            };
            matches!(original.types[array], LlvmType::Array(18, _)).then_some((i, *init, array))
        })
        .unwrap();
    for mutation in 0..5 {
        let mut m = original.clone();
        match mutation {
            0 => {
                if let LlvmValue::Global { is_constant, .. } = &mut m.global_values[id] {
                    *is_constant = false;
                }
            }
            1 => {
                if let LlvmValue::Global { initializer, .. } = &mut m.global_values[id] {
                    *initializer = None;
                }
            }
            2 => {
                if let LlvmValue::Constant { val, .. } = &mut m.global_values[init] {
                    *val = LlvmConst::Aggregate(vec![id; 18]);
                }
            }
            3 => {
                if let LlvmValue::Constant { val, .. } = &mut m.global_values[init] {
                    *val = LlvmConst::Data(vec![1; 17]);
                }
            }
            _ => {
                let LlvmType::Array(_, word) = m.types[ty] else {
                    panic!()
                };
                let inner = m.types.len();
                m.types.push(LlvmType::Array(2, word));
                m.types[ty] = LlvmType::Array(9, inner);
            }
        }
        let ir = lower_dxil_to_core_ir(&m, &Default::default()).unwrap();
        assert!(ir.entry_function().unwrap().blocks.iter().flat_map(|b|&b.instructions).any(|i|
            matches!(&i.op,IrOp::Opaque{op_name,reason,..} if op_name=="dxil.load" && reason=="untracked_pointer_or_access_width")
        ),"mutation {mutation}");
    }
}

#[test]
fn schema_omits_absent_fields_and_rejects_conflicting_layers() {
    for name in [
        "default",
        "strict-hardware",
        "godot4-default",
        "unity-default",
        "cross-platform",
        "ue5-default",
        "threejs-default",
    ] {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../profiles")
            .join(format!("{name}.json"));
        let (profile, hash, _) = load_engine_profile(path.to_str().unwrap()).unwrap();
        let enabled = matches!(name, "ue5-default" | "threejs-default");
        assert_eq!(profile.disjoint_static_srv_uav, enabled.then_some(true));
        let mut legacy = serde_json::to_value(&profile).unwrap();
        legacy
            .as_object_mut()
            .unwrap()
            .remove("disjoint_static_srv_uav");
        assert_eq!(sha256_canonical_json(&legacy).unwrap() == hash, !enabled);
    }
    let base = parse_and_validate_domain_contract(
        r#"{"schema_version":"domain_contract.v1","contract_set_id":"base"}"#,
    )
    .unwrap();
    assert!(base.all_host_verified("test"));
    let legacy = serde_json::to_value(&base).unwrap();
    assert!(legacy.get("disjoint_static_srv_uav").is_none());
    assert_eq!(
        sha256_canonical_json(&legacy).unwrap(),
        base.canonical_sha256().unwrap()
    );
    let mut yes = base.clone();
    yes.disjoint_static_srv_uav = Some(true);
    let mut no = base.clone();
    no.disjoint_static_srv_uav = Some(false);
    assert!(no.all_host_verified("test"));
    assert!(!yes.all_host_verified("test"));
    for layers in [[base.clone(), yes.clone()], [yes.clone(), base.clone()]] {
        assert_eq!(
            merge_domain_contracts(&layers)
                .unwrap()
                .disjoint_static_srv_uav,
            Some(true)
        );
    }
    assert_eq!(
        merge_domain_contracts(&[base, no.clone()])
            .unwrap()
            .disjoint_static_srv_uav,
        Some(false)
    );
    assert!(merge_domain_contracts(&[yes, no])
        .unwrap_err()
        .to_string()
        .contains("disjoint_static_srv_uav"));
}

#[test]
fn core_ir_long_partition_keeps_opaque_guards_after_discard_kill_or_exit() {
    let t = Case::new();
    t.compile(&format!(
        "{HEAD} if(v==0) dst[i]=0; else dst[i]=1; GroupMemoryBarrierWithGroupSync(); dst[i]=2; }}"
    ));
    let mut ir = t.core();
    let blocks = &mut ir.functions[0].blocks;
    let exit = blocks.pop().unwrap();
    let join = exit.id.clone();
    let mut entry = blocks.remove(0);
    let IrTerminator::CondBranch { cond, .. } = entry.terminator.clone() else {
        panic!()
    };
    blocks.clear();
    // Use an opaque condition at each depth. All guards must be present,
    // even though some paths are infeasible for repeated tests of one input.
    for i in 0..64 {
        let mut block = entry.clone();
        if i > 0 {
            block.id = format!("split{i}");
            block.instructions.clear();
        }
        block.terminator = IrTerminator::CondBranch {
            cond: cond.clone(),
            true_target: join.clone(),
            false_target: if i == 63 {
                "last".into()
            } else {
                format!("split{}", i + 1)
            },
        };
        blocks.push(block);
    }
    entry.id = "last".into();
    entry.instructions.clear();
    entry.terminator = IrTerminator::Branch { target: join };
    blocks.push(entry);
    blocks.push(exit);
    let check_reach = |ir: &CoreSsaIr, complete: bool| {
        validate_core_ir(ir).unwrap();
        let mut dag = SmtDag::new();
        let trace = CoreIrSymExec::execute_entry(ir, &mut dag, "single", "", 16);
        assert!(trace.incomplete_control.is_empty());
        let active = trace.uniformity_sites[0].active_after_discard;
        assert_eq!(active == dag.lit_bool(true), complete);
        assert_eq!(
            dag.collect_slice(&[active]).opaque_refs.is_empty(),
            complete
        );
    };
    check_reach(&ir, true);
    for term in [
        IrTerminator::Kill,
        IrTerminator::Return { value: None },
        IrTerminator::Unreachable,
    ] {
        let mut partial = ir.clone();
        partial.functions[0].blocks[64].terminator = term;
        check_reach(&partial, false);
    }
    ir.functions[0].blocks[64].instructions.push(IrInst {
        op: IrOp::Discard { cond: None },
        result: None,
        ty: None,
        fp_flags: None,
        provenance_id: None,
    });
    check_reach(&ir, false);
}

#[test]
fn local_array_never_supplies_external_or_shared_history_and_self_writes_block_separation() {
    let t = Case::new();
    t.compile(&kernel(STRUCTURED, "1u", false));
    let mut ir = t.core();
    ir.execution_model.local_size = Some([1, 1, 1]);
    let dst = ir.resources.iter_mut().find(|r| r.writable).unwrap();
    dst.kind = ResourceKind::Other;
    dst.set_or_space = 99;
    dst.element_count = Some(8);
    let local = dst.id.clone();
    let word = IrType::Int {
        width: 32,
        signed: false,
    };
    ir.shared_memory.push(SharedMemoryDecl {
        id: "shared".into(),
        name: "shared".into(),
        elem_type: word.clone(),
        element_count: Some(1),
        byte_size: Some(4),
        alignment: None,
        provenance_id: None,
    });
    let stmt = |op| IrInst {
        op,
        result: None,
        ty: None,
        fp_flags: None,
        provenance_id: None,
    };
    let store = |id| {
        stmt(IrOp::StoreResource {
            resource_id: id,
            index: ValueRef::const_u32(0),
            component: None,
            write_mask: 1,
            value: ValueRef::const_u32(0),
        })
    };
    ir.functions[0].blocks[0].instructions.splice(
        0..0,
        [
            stmt(IrOp::StoreShared {
                shared_id: "shared".into(),
                index: ValueRef::const_u32(0),
                member_indices: vec![],
                value: ValueRef::const_u32(17),
            }),
            store(local),
            IrInst {
                result: Some("restored".into()),
                ty: Some(word),
                ..stmt(IrOp::LoadShared {
                    shared_id: "shared".into(),
                    index: ValueRef::const_u32(0),
                    member_indices: vec![],
                })
            },
            IrInst {
                result: Some("quotient".into()),
                ty: Some(IrType::Int {
                    width: 32,
                    signed: false,
                }),
                ..stmt(IrOp::UDiv {
                    lhs: ValueRef::const_u32(15),
                    rhs: ValueRef::ssa("restored"),
                })
            },
        ],
    );
    validate_core_ir(&ir).unwrap();
    let dispatcher = solver();
    let flags = EngineFeatureFlags {
        enable_sep_heap: true,
        disjoint_static_srv_uav: true,
        ..Default::default()
    };
    let verify = |ir: &CoreSsaIr| {
        sv_passes::run_pass3_core_ir_with_flags(ir, None, &dispatcher, flags)
            .unwrap()
            .0
    };
    let obs = verify(&ir);
    for id in [DIV, "pass3.domain.udiv"] {
        assert!(
            obs.iter()
                .any(|o| o.check_id == id && o.verdict() == Verdict::Proven),
            "{obs:?}"
        );
    }
    let srv = ir
        .resources
        .iter()
        .find(|r| r.kind == ResourceKind::StructuredBufferSrv)
        .unwrap()
        .id
        .clone();
    ir.functions[0].blocks[0].instructions.insert(0, store(srv));
    assert!(verify(&ir)
        .iter()
        .any(|o| o.check_id == DIV && o.verdict() == Verdict::Unknown));
}

#[test]
fn engine_fingerprints_include_the_effective_separation_flag() {
    let t = Case::new();
    fs::create_dir(t.0.join("input")).unwrap();
    t.write(
        "input/ColorPS.usf",
        "float4 MainPS():SV_Target{return 1.0;}",
    );
    let run = |dir: &str, flags: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
            .current_dir(&t.0)
            .args([
                "verify-ue-dump",
                "--profile",
                "default",
                "--dump-dir",
                "input",
                "--passes",
                "pass1",
                "--out-dir",
                dir,
            ])
            .args(flags)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let report: Value =
            serde_json::from_slice(&fs::read(t.0.join(dir).join("summary.json")).unwrap()).unwrap();
        let job = &report["jobs"][0];
        let receipt: Value =
            serde_json::from_slice(&fs::read(t.0.join(job["receipt"].as_str().unwrap())).unwrap())
                .unwrap();
        assert_eq!(
            receipt["engine_flags"]["disjoint_static_srv_uav"]
                .as_bool()
                .unwrap_or(false),
            !flags.is_empty()
        );
        job["fingerprint"].as_str().unwrap().to_owned()
    };
    assert_ne!(run("strict", &[]), run("assumed", &[ASSUME]));
}

#[test]
fn scalar_tables_preserve_narrow_and_aggregate_initializer_bits() {
    use sv_dxil_frontend::{DxilInst, DxilOp};
    let t = Case::new();
    t.compile(&table_shader("tid.x & 3u", "-1.25f"));
    // Use a real module and isolate GEP + load to exercise encodings which
    // optimizers normally widen, fold or rewrite as dense data.
    let base = t.module();
    for (ty, first, second, expected) in [
        (
            LlvmType::Int(8),
            LlvmConst::Int(-1),
            LlvmConst::Null,
            [255, 0],
        ),
        (
            LlvmType::Int(16),
            LlvmConst::Int(-32768),
            LlvmConst::Int(7),
            [32768, 7],
        ),
        (
            LlvmType::Int(32),
            LlvmConst::Int(-2),
            LlvmConst::Int(9),
            [0xffff_fffe, 9],
        ),
        (
            LlvmType::Half,
            LlvmConst::FloatBits(0x8000),
            LlvmConst::FloatBits(0x7e01),
            [0x8000, 0x7e01],
        ),
        (
            LlvmType::Float,
            LlvmConst::FloatBits(0x8000_0000),
            LlvmConst::FloatBits(0x7fc0_0034),
            [0x8000_0000, 0x7fc0_0034],
        ),
    ] {
        let mut m = base.clone();
        let int = m
            .types
            .iter()
            .position(|ty| ty == &LlvmType::Int(32))
            .unwrap();
        let elem = m.types.len();
        m.types.extend([
            ty.clone(),
            LlvmType::Array(2, elem),
            LlvmType::Pointer(elem + 1, 0),
            LlvmType::Pointer(elem, 0),
        ]);
        let global = m.global_values.len();
        m.global_values.extend([
            LlvmValue::Global {
                name: "table".into(),
                ty: elem + 2,
                is_constant: true,
                initializer: Some(global + 1),
            },
            LlvmValue::Constant {
                ty: elem + 1,
                val: LlvmConst::Aggregate(vec![global + 2, global + 3]),
            },
            LlvmValue::Constant {
                ty: elem,
                val: first,
            },
            LlvmValue::Constant {
                ty: elem,
                val: second,
            },
            LlvmValue::Constant {
                ty: int,
                val: LlvmConst::Null,
            },
        ]);
        let load = global + 6;
        let f = m.functions.get_mut(&m.entry_name).unwrap();
        f.local_values = m.global_values.clone();
        f.local_values.extend([
            LlvmValue::Inst {
                name: "p".into(),
                ty: elem + 3,
            },
            LlvmValue::Inst {
                name: "v".into(),
                ty: elem,
            },
        ]);
        f.blocks.truncate(1);
        f.blocks[0].instructions = vec![
            DxilInst {
                val_id: Some(load - 1),
                result_ty: elem + 3,
                op: DxilOp::Gep {
                    ptr: global,
                    indices: vec![global + 4, global + 4],
                },
                debug_loc: None,
            },
            DxilInst {
                val_id: Some(load),
                result_ty: elem,
                op: DxilOp::Load { ptr: load - 1 },
                debug_loc: None,
            },
            DxilInst {
                val_id: None,
                result_ty: f.ret_ty,
                op: DxilOp::Ret { val: None },
                debug_loc: None,
            },
        ];
        for dense in [false, true] {
            if dense {
                let val = if ty == LlvmType::Int(8) {
                    LlvmConst::Bytes(vec![255, 0])
                } else {
                    LlvmConst::Data(expected.map(u64::from).to_vec())
                };
                m.global_values[global + 1] = LlvmValue::Constant { ty: elem + 1, val };
            }
            let ir = lower_dxil_to_core_ir(&m, &Default::default()).unwrap();
            let lookup = &ir.entry_function().unwrap().blocks[0].instructions[0];
            assert!(
                matches!(&lookup.op,IrOp::ConstantLookup{elements,..} if elements==&expected),
                "{lookup:?}"
            );
            let mut dag = SmtDag::new();
            let trace = CoreIrSymExec::execute_entry(&ir, &mut dag, "single", "", 16);
            assert!(trace.opaque_nodes.is_empty());
            assert_eq!(trace.domain_hazards.len(), 1);
        }
    }
}

#[test]
fn dxil_same_numeric_slot_does_not_unify_initial_srv_and_uav_contents() {
    let t = Case::new();
    t.compile(
        r#"Buffer<uint> src:register(t0); RWBuffer<uint> dst:register(u0);
        [numthreads(1,1,1)] void main(){dst[0]=35u/uint(src[0]==dst[0]);}"#,
    );
    for flags in [&[ASSUME][..], &[ASSUME, "--enable-sep-heap"]] {
        check(&t.run("pass3", flags, BAD), "pass3.domain.udiv", BAD);
    }
    let strict = t.run("pass3", &[], BAD);
    assert_eq!(
        check(&strict, "pass3.domain.udiv", BAD)["counterexample"]["binding_layout"],
        "distinct physical buffers"
    );
}

#[test]
fn dxil_raw_srv_and_unused_host_premise() {
    let t = Case::new();
    t.compile(
        r#"ByteAddressBuffer src:register(t0); RWBuffer<uint> dst:register(u0);
        [numthreads(8,1,1)] void main(uint i:SV_GroupIndex){dst[i]=35u/(src.Load(4*i)|1u);}"#,
    );
    check(&t.run("pass3", &[], UNKNOWN), "pass3.domain.udiv", UNKNOWN);
    conditional(&t.run("pass3", &[ASSUME], CONDITIONAL), "pass3.domain.udiv");
    t.compile(
        r#"RWBuffer<uint> dst:register(u0);
        [numthreads(8,1,1)] void main(uint i:SV_GroupIndex){dst[i]=35u/(i|1u);}"#,
    );
    check(
        &t.run("pass3", &[ASSUME], PROVEN),
        "pass3.domain.udiv",
        PROVEN,
    );
}

#[test]
fn aliased_uav_heap_snapshot_blocks_distinct_witness_under_sep_heap() {
    let t = Case::new();
    t.compile(
        r#"
RWBuffer<float> src:register(u1);
RWBuffer<float> dst:register(u0);
[numthreads(8,1,1)] void main(uint i:SV_GroupIndex) {
    dst[i] = 1.0f;
    float x = src[i];
    dst[i] = 12.0f / x;
}"#,
    );
    let mut heap = snapshot("dx_uav_s0_r0_id0", true);
    heap["resource_heap"]["slots"][0]["static_resource_id"] = json!("dx_uav_s0_r1_id1");
    heap["resource_heap"]["slots"][0]["view_kind"] = json!("UAV");
    heap["resource_heap"]["slots"][0]["writable"] = json!(true);
    heap["resource_heap"]["slots"][0]["element_stride"] = json!(4);
    heap["resource_heap"]["slots"][0]["format"] = json!("r32_float");
    heap["resource_heap"]["slots"][1]["element_stride"] = json!(4);
    heap["resource_heap"]["slots"][1]["format"] = json!("r32_float");
    t.write("heap_alias.json", &heap.to_string());
    // Both UAVs explicitly share allocation_id "A"; distinct witness must stay UNKNOWN.
    check(
        &t.run(
            "pass3",
            &["--contracts", "heap_alias.json", "--enable-sep-heap"],
            UNKNOWN,
        ),
        DIV,
        UNKNOWN,
    );
    // With distinct allocations, src[i] is independent of dst[i] = 1.0f and may be 0.0f.
    heap["resource_heap"]["slots"][1]["allocation_id"] = json!("B");
    t.write("heap_distinct.json", &heap.to_string());
    witness(&t.run(
        "pass3",
        &["--contracts", "heap_distinct.json", "--enable-sep-heap"],
        BAD,
    ));
}

#[test]
fn direct_named_contract_symbol_preserved_in_distinct_witness() {
    let t = Case::new();
    t.compile(&kernel(STRUCTURED, "i", false));
    for (constraint, expected) in [("tid_x >= 0", BAD), ("tid_x > 0", UNKNOWN)] {
        let dc = json!({
            "schema_version":"domain_contract.v1","contract_set_id":"direct_tid",
            "symbols":[{"name":"tid_x","ty":"u32"}],
            "contracts":[{"contract_id":"range","expression":constraint}],
            "vacuity_guard":{"canonical_witness":{"tid_x":1}}
        });
        t.write("direct.json", &dc.to_string());
        let doc = t.run("pass3", &["--contracts", "direct.json"], expected);
        if expected == BAD {
            witness(&doc);
        } else {
            check(&doc, DIV, UNKNOWN);
        }
    }
}

#[test]
fn unvalidated_empty_constant_lookup_stays_opaque() {
    let t = Case::new();
    t.compile(&table_shader("tid.x & 3u", "-1.25f"));
    let mut ir = t.core();
    let mut cleared = false;
    for inst in &mut ir.functions[0].blocks[0].instructions {
        if let IrOp::ConstantLookup { elements, .. } = &mut inst.op {
            elements.clear();
            cleared = true;
            break;
        }
    }
    assert!(cleared);
    let mut dag = SmtDag::new();
    let trace = CoreIrSymExec::execute_entry(&ir, &mut dag, "single", "", 16);
    assert!(trace.domain_hazards.iter().any(|h| {
        !dag.collect_slice(&[h.hazard_cond, h.reach_node])
            .opaque_refs
            .is_empty()
    }));
}

#[test]
fn post_store_cbv_read_under_sep_heap_requires_and_uses_disjoint_premise() {
    let t = Case::new();
    t.compile(
        r#"
cbuffer Params : register(b1) { uint denom; }
RWBuffer<uint> dst : register(u0);
[numthreads(8,1,1)] void main(uint i : SV_GroupIndex) {
    dst[i] = 1u;
    [branch] if (i > 0u) {
        dst[i + 8u] = 42u / (denom | 1u);
    }
}"#,
    );
    // Strict default with --enable-sep-heap stays UNKNOWN on post-store CBV read.
    check(
        &t.run("pass3", &["--enable-sep-heap"], UNKNOWN),
        "pass3.domain.udiv",
        UNKNOWN,
    );
    // With --assume-disjoint-srv-uav (or ue5-default), CBV is disjoint from UAV writes
    // and the proof records the host premise as CONDITIONAL_PROVEN.
    for flags in [
        &[ASSUME, "--enable-sep-heap"][..],
        &["--profile", "ue5-default", "--enable-sep-heap"],
    ] {
        conditional(&t.run("pass3", flags, CONDITIONAL), "pass3.domain.udiv");
    }
}
