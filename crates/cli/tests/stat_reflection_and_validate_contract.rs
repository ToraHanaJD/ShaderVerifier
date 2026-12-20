#![forbid(unsafe_code)]

use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};
use sv_dxil_frontend::DxilModule;
use sv_ir::{parse_and_validate_domain_contract, ResolvedToolchain};

const SAFE: &str = "CONDITIONAL_PROVEN";
const BAD: &str = "VIOLATION";
const GAP: &str = "UNKNOWN";
const OOB: &str = "pass3.oob.buffer";
const MESH: &str = "pass3.mesh.heap_access";
const ATOMIC: &str = r#"RWStructuredBuffer<uint> counter:register(u0);
[numthreads(4,1,1)] void main(uint t:SV_GroupIndex) {InterlockedAdd(counter[t],1);}"#;
const MESH_INPUTS: &str =
    "StructuredBuffer<uint2> items:register(t0); ByteAddressBuffer data:register(t1);";

struct Case(PathBuf);
impl Drop for Case {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
impl Case {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sv-extents-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn compile_as(&self, target: &str, src: &str, file: &str, extra: &[&str]) {
        let tools = ResolvedToolchain::resolve(None, &Default::default());
        fs::write(self.0.join("case.hlsl"), src).unwrap();
        let out = Command::new(tools.dxc_bin.unwrap())
            .current_dir(&self.0)
            .args(["-T", target, "-O3", "-Fo", file])
            .args(extra)
            .arg("case.hlsl")
            .output()
            .unwrap();
        assert!(out.status.success(), "{src}\n{out:?}");
    }
    fn compile(&self, target: &str, src: &str) {
        self.compile_as(target, src, "case.dxil", &[]);
    }
    fn save(&self, name: &str, doc: &Value) {
        fs::write(self.0.join(name), doc.to_string()).unwrap();
    }
    fn command(&self, action: &str) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
        cmd.current_dir(&self.0)
            .env_remove("SV_PROFILE")
            .arg(action);
        cmd
    }
    fn json(&self, out: Output, code: i32) -> Value {
        assert_eq!(out.status.code(), Some(code), "{out:?}");
        serde_json::from_slice(&out.stdout).unwrap_or_else(|_| panic!("{out:?}"))
    }
    fn template(&self, provided: Option<&Value>) -> Value {
        let mut cmd = self.command("contract-template");
        cmd.args(["--dxil", "case.dxil"]);
        if let Some(dc) = provided {
            self.save("dc.json", dc);
            cmd.args(["--contracts", "dc.json"]);
        }
        self.json(cmd.output().unwrap(), 0)
    }
    fn validate(&self, dc: &Value, args: &[&str], code: i32) -> Value {
        self.save("dc.json", dc);
        let result = self
            .command("validate-contract")
            .args(["--contract", "dc.json", "--solver", "z3"])
            .args(args)
            .output()
            .unwrap();
        let doc = self.json(result, code);
        assert_eq!(doc["schema_version"], "contract_validation.v1");
        assert_eq!(doc["valid"], code == 0);
        doc
    }
    fn verify(&self, dc: &Value, args: &[&str], verdict: &str) -> Value {
        self.save("dc.json", dc);
        let path = self.0.join("result.json");
        if path.exists() {
            fs::remove_file(&path).unwrap();
        }
        let out = self
            .command("verify-dxil")
            .args([
                "--dxil",
                "case.dxil",
                "--contracts",
                "dc.json",
                "--solver",
                "z3",
                "--receipt-out",
                "result.json",
            ])
            .args(args)
            .output()
            .unwrap();
        let doc: Value =
            serde_json::from_slice(&fs::read(path).unwrap_or_else(|_| panic!("{out:?}"))).unwrap();
        let expected = match verdict {
            BAD => 1,
            GAP => 2,
            _ => 0,
        };
        assert_eq!(
            (out.status.code(), doc["verdict"].as_str()),
            (Some(expected), Some(verdict)),
            "{out:?}\n{}",
            doc["obligations"]
        );
        let meta = &doc["inputs"]["extra_artifacts"];
        assert_eq!(meta["dxil_validator_status"], "valid");
        assert_eq!(meta["validated_input_sha256"], meta["dxil_sha256"]);
        if args.contains(&"--compare-dxil") {
            assert_eq!(meta["compare_dxil_validator_status"], "valid");
        }
        doc
    }
}

fn check(doc: &Value, id: &str, expected: &str) {
    let row = doc["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["check_id"] == id && r["verdict"] == expected)
        .unwrap_or_else(|| panic!("{id} {expected} missing in {}", doc["obligations"]));
    if expected == BAD {
        assert!(
            row["counterexample"]
                .as_object()
                .is_some_and(|v| !v.is_empty()),
            "{row}"
        );
    }
}
fn empty() -> Value {
    json!({"schema_version":"domain_contract.v1","contract_set_id":"allocation"})
}
fn slot(name: &str, stride: u32, bytes: u64, write: bool) -> Value {
    let mut s = json!({"slot":0,"initialized":true,"view_kind":if write {"UAV"}else{"SRV"},
        "format":if stride==1 {"raw"}else{"structured"},"element_stride":stride,
        "base_offset_bytes":0,"writable":write,"byte_length":bytes,"allocation_id":name});
    if !name.is_empty() {
        s["resource_name"] = json!(name);
    }
    s
}
fn heap(mut slots: Vec<Value>) -> Value {
    let mut dc = empty();
    for (i, s) in slots.iter_mut().enumerate() {
        s["slot"] = json!(i);
    }
    dc["resource_heap"] = json!({"generation":1,"valid_length":slots.len(),"direct_indexing_enabled":false,"slots":slots});
    dc
}
fn symbolic(mut dc: Value, idx: usize, clause: &str, bytes: u32) -> Value {
    let s = &mut dc["resource_heap"]["slots"][idx];
    s.as_object_mut().unwrap().remove("byte_length");
    s["byte_length_symbol"] = json!("buf_bytes");
    dc["symbols"] = json!([{"name":"buf_bytes","ty":"u32"}]);
    dc["vacuity_guard"] = json!({"canonical_witness":{"buf_bytes":bytes}});
    dc["contracts"] = json!([{"contract_id":"extent","expression":clause}]);
    dc
}
fn count(mut dc: Value, input: &str) -> Value {
    dc["symbols"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name":"num_items","ty":"u32","binding_source":input}));
    dc["vacuity_guard"]["canonical_witness"]["num_items"] = json!(1);
    dc
}
fn mesh(resources: &str, body: &str) -> String {
    format!(
        r#"{resources}
struct V {{float4 pos:SV_Position; uint value:COLOR;}};
[outputtopology("triangle")] [numthreads(1,1,1)]
void main(uint3 g:SV_GroupID,out vertices V vs[1],out indices uint3 ts[1]) {{
    SetMeshOutputCounts(1,1);
    uint i=g.x&1;
    {body}
    vs[0].pos=float4(0,0,0,1);
    vs[0].value=value;
    ts[0]=uint3(0,0,0);
}}"#
    )
}

#[test]
fn reflected_static_extents_templates_and_boundaries() {
    let t = Case::new();
    for (target, src, mut dc, id) in [
        (
            "ms_6_6",
            mesh(MESH_INPUTS, "uint value=items[i].y^data.Load(i*4);"),
            heap(vec![slot("items", 8, 16, false), slot("data", 1, 8, false)]),
            MESH,
        ),
        (
            "cs_6_6",
            ATOMIC.into(),
            heap(vec![slot("counter", 4, 16, true)]),
            OOB,
        ),
    ] {
        t.compile(target, &src);
        let req = t.template(None);
        assert_eq!(req["missing_sections"], json!(["resource_heap"]));
        for (i, s) in dc["resource_heap"]["slots"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let entry = &req["static_resources"][i];
            let generated = &req["template"]["resource_heap"]["slots"][i];
            assert_eq!(req["bindings"][i]["name"], s["resource_name"]);
            assert_eq!(entry["name"], s["resource_name"]);
            assert_eq!(generated["resource_name"], s["resource_name"]);
            assert_eq!(generated["static_resource_id"], entry["static_resource_id"]);
            for key in ["byte_length", "allocation_id", "base_offset_bytes"] {
                assert_eq!(generated.get(key), Some(&Value::Null));
            }
        }
        t.validate(&req["template"], &[], 3);
        let unfilled = t
            .command("verify-dxil")
            .args([
                "--dxil",
                "case.dxil",
                "--contracts",
                "dc.json",
                "--receipt-out",
                "unfilled.json",
            ])
            .output()
            .unwrap();
        assert_eq!(unfilled.status.code(), Some(3));
        assert_eq!(t.template(Some(&dc))["missing_sections"], json!([]));
        let ready = t.validate(&dc, &["--dxil", "case.dxil"], 0);
        assert_eq!(ready["resolved_bindings"][0]["length_mode"], "concrete");
        check(&t.verify(&dc, &[], SAFE), id, SAFE);
        dc["resource_heap"]["slots"][0]["byte_length"] = json!(15);
        check(&t.verify(&dc, &[], BAD), id, BAD);
    }
}

#[test]
fn selectors_must_resolve_uniquely_and_exclude_synthetic_names() {
    let t = Case::new();
    t.compile(
        "ms_6_6",
        &mesh(MESH_INPUTS, "uint value=items[i].y^data.Load(i*4);"),
    );
    let dxil = ["--dxil", "case.dxil"];
    let base = heap(vec![slot("items", 8, 16, false), slot("data", 1, 8, false)]);
    let mut both = base.clone();
    both["resource_heap"]["slots"][0]["static_resource_id"] = json!("dx_srv_s0_r0_id0");
    check(&t.verify(&both, &[], SAFE), MESH, SAFE);
    both["resource_heap"]["slots"][0]["static_resource_id"] = json!("dx_srv_s0_r1_id1");
    assert_eq!(t.validate(&both, &dxil, 3)["ambiguous_slots"], json!([0]));
    t.verify(&both, &[], GAP);
    let mut extra = slot("", 8, 16, false);
    extra["allocation_id"] = json!("extra");
    extra["static_resource_id"] = json!("dx_srv_s0_r0_id0");
    let mixed = heap(vec![
        slot("items", 8, 16, false),
        slot("data", 1, 8, false),
        extra,
    ]);
    assert_eq!(
        t.validate(&mixed, &dxil, 3)["ambiguous_slots"],
        json!([0, 2])
    );
    assert_eq!(
        t.template(Some(&mixed))["missing_sections"],
        json!(["resource_heap"])
    );
    t.verify(&mixed, &[], GAP);
    let mut module = DxilModule::from_file(&t.0.join("case.dxil")).unwrap();
    module.resources[1].name = "items".into();
    let dc = parse_and_validate_domain_contract(&base.to_string()).unwrap();
    assert!(module
        .static_bindings(dc.resource_heap.as_ref().unwrap())
        .ambiguous
        .contains(&0));
    assert_eq!(
        module.host_requirements(Some(&dc))["missing_sections"],
        json!(["resource_heap"])
    );
    for name in ["", "   ", "items"] {
        let mut bad = base.clone();
        bad["resource_heap"]["slots"][1]["resource_name"] = json!(name);
        t.validate(&bad, &[], 3);
    }
    t.compile_as(
        "ms_6_6",
        &mesh("StructuredBuffer<uint> x:register(t0);", "uint value=x[i];"),
        "case.dxil",
        &["-Qstrip_reflect"],
    );
    let mut dc = heap(vec![slot("SRV0", 4, 8, false)]);
    assert_eq!(t.template(None)["static_resources"][0]["name"], "");
    assert_eq!(t.validate(&dc, &dxil, 3)["unresolved_slots"], json!([0]));
    t.verify(&dc, &[], GAP);
    let s = &mut dc["resource_heap"]["slots"][0];
    s.as_object_mut().unwrap().remove("resource_name");
    s["static_resource_id"] = json!("dx_srv_s0_r0_id0");
    check(&t.verify(&dc, &[], SAFE), MESH, SAFE);
}

#[test]
fn symbolic_structured_read_and_write_follow_cbv_count() {
    let t = Case::new();
    for (index, scale, expected) in [("i", 16, SAFE), ("num_items", 16, BAD), ("i", 8, BAD)] {
        let src = format!(
            r#"cbuffer Params:register(b0) {{ uint num_items; }}
StructuredBuffer<uint4> items:register(t0);
RWStructuredBuffer<uint4> dst:register(u0);
[numthreads(8,1,1)] void main(uint i:SV_GroupIndex) {{
    if (i<num_items) dst[i]=items[{index}];
}}"#
        );
        t.compile("cs_6_6", &src);
        let mut dc = count(
            symbolic(
                heap(vec![
                    slot("items", 16, 0, false),
                    slot("dst", 16, 128, true),
                ]),
                0,
                &format!("num_items <= 1024 && buf_bytes >= num_items * {scale}"),
                16,
            ),
            "ubo_s0_b0_0_f0",
        );
        dc["resource_heap"]["slots"][1]
            .as_object_mut()
            .unwrap()
            .remove("byte_length");
        dc["resource_heap"]["slots"][1]["byte_length_symbol"] = json!("buf_bytes");
        let result = t.verify(&dc, &[], expected);
        check(&result, OOB, expected);
        assert_eq!(result["inputs"]["vacuity_sat"], true);
        assert!(
            result["obligations"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|r| r["check_id"] == OOB)
                .count()
                >= 2
        );
    }
}

#[test]
fn symbolic_atomic_and_strided_writes_have_independent_counterexamples() {
    let t = Case::new();
    for (src, name, len) in [
        (ATOMIC, "counter", 16),
        (
            r#"RWStructuredBuffer<uint> dst:register(u0);
[numthreads(32,1,1)] void main(uint t:SV_GroupIndex) {
    [loop]for(uint i=t;i<128;i+=32) dst[i]=t;
}"#,
            "dst",
            512,
        ),
    ] {
        t.compile("cs_6_6", src);
        for (limit, expected) in [(len, SAFE), (len - 1, BAD)] {
            let dc = symbolic(
                heap(vec![slot(name, 4, 0, true)]),
                0,
                &format!("buf_bytes >= {limit}"),
                len,
            );
            check(&t.verify(&dc, &[], expected), OOB, expected);
        }
    }
}

#[test]
fn mesh_cbv_static_and_dynamic_heap_access_and_joint_vacuity() {
    let t = Case::new();
    for direct in [false, true] {
        let (res, body, input) = if direct {
            ("","StructuredBuffer<uint> items=ResourceDescriptorHeap[0]; uint value=0; if(i<num_items)value=items[i];","cb_s0_b0_r0_0")
        } else {
            (
                "ByteAddressBuffer items:register(t0);",
                "uint value=0; if(i<num_items)value=items.Load(i*4);",
                "ubo_s0_b0_0_f0",
            )
        };
        t.compile(
            "ms_6_6",
            &mesh(
                &format!("cbuffer Params:register(b0) {{uint num_items;}} {res}"),
                body,
            ),
        );
        for (clause, expected) in [
            ("num_items <= 1024 && buf_bytes >= num_items * 4", SAFE),
            ("num_items <= 1024 && buf_bytes >= num_items * 2", BAD),
            ("buf_bytes >= 100 && buf_bytes <= 50", GAP),
        ] {
            let mut s = slot("items", if direct { 4 } else { 1 }, 0, false);
            if direct {
                s.as_object_mut().unwrap().remove("resource_name");
            }
            let mut dc = count(symbolic(heap(vec![s]), 0, clause, 4), input);
            dc["resource_heap"]["direct_indexing_enabled"] = json!(direct);
            let r = t.verify(&dc, &[], expected);
            assert_eq!(r["inputs"]["vacuity_sat"], expected != GAP);
            if expected != GAP {
                check(&r, MESH, expected);
            }
        }
    }
}

#[test]
fn strict_extent_schema_and_unique_keys() {
    let t = Case::new();
    let concrete = heap(vec![slot("counter", 4, 16, true)]);
    let base = symbolic(concrete.clone(), 0, "buf_bytes >= 16", 16);
    t.validate(&concrete, &[], 0);
    t.validate(&base, &[], 0);
    for (key, value) in [
        ("byte_length", json!(16)),
        ("byte_length_symbol", json!("missing")),
        ("byte_length_symbol", json!("")),
        ("byte_length_symbol", json!("9bytes")),
        ("byte_length_symbol", json!("buf-bytes")),
        ("initialized", json!(false)),
        ("unexpected", json!(true)),
        ("base_offset_bytes", json!(1u64 << 32)),
        ("base_offset_bytes", json!(20)),
        ("allocation_id", Value::Null),
    ] {
        let mut invalid = base.clone();
        invalid["resource_heap"]["slots"][0][key] = value;
        t.validate(&invalid, &[], 3);
    }
    for ty in ["fp32", "i32", "bool"] {
        let mut invalid = base.clone();
        invalid["symbols"][0]["ty"] = json!(ty);
        t.validate(&invalid, &[], 3);
    }
    let mut invalid = base.clone();
    invalid["symbols"][0]["binding_source"] = json!("ubo_s0_b0_0_f0");
    t.validate(&invalid, &[], 3);
    let mut missing = concrete.clone();
    missing["resource_heap"]["slots"][0]
        .as_object_mut()
        .unwrap()
        .remove("byte_length");
    t.validate(&missing, &[], 3);
    missing["resource_heap"]["slots"][0]["initialized"] = json!(false);
    t.validate(&missing, &[], 0);
    for value in [
        json!(-1),
        json!(1.5),
        json!(0),
        json!(1u64 << 32),
        json!(true),
        Value::Null,
    ] {
        let mut d = base.clone();
        d["vacuity_guard"]["canonical_witness"]["buf_bytes"] = value;
        assert!(parse_and_validate_domain_contract(&d.to_string()).is_err());
    }
    let mut d = base.clone();
    d.as_object_mut().unwrap().remove("vacuity_guard");
    t.validate(&d, &[], 3);
    let mut d = base.clone();
    let mut h = d.as_object_mut().unwrap().remove("resource_heap").unwrap();
    let sampler = &mut h["slots"][0];
    sampler.as_object_mut().unwrap().remove("resource_name");
    sampler["view_kind"] = json!("Sampler");
    sampler["format"] = json!("sampler");
    sampler["writable"] = json!(false);
    d["sampler_heap"] = h;
    t.validate(&d, &[], 3);
    d["sampler_heap"]["slots"][0]
        .as_object_mut()
        .unwrap()
        .remove("byte_length_symbol");
    t.validate(&d, &[], 0);
    d["sampler_heap"]["slots"][0]["byte_length"] = json!(1);
    t.validate(&d, &[], 3);
    let mut dup = heap(vec![slot("a", 4, 4, false), slot("b", 4, 4, false)]);
    for i in 0..2 {
        dup["resource_heap"]["slots"][i]["static_resource_id"] = json!("same");
    }
    t.validate(&dup, &[], 3);
    let mut wrong = base.clone();
    wrong["extra"] = json!(false);
    t.validate(&wrong, &[], 3);
    for raw in [
        base.to_string()
            .replace(r#""buf_bytes":16"#, r#""buf_bytes":55,"buf_bytes":16"#),
        base.to_string()
            .replace(r#""slot":0"#, r#""slot":1,"slot":0"#),
        base.to_string()
            .replace(r#""ty":"u32""#, r#""ty":"fp32","ty":"u32""#),
    ] {
        assert_ne!(raw, base.to_string());
        fs::write(t.0.join("dup.json"), raw).unwrap();
        let out = t
            .command("validate-contract")
            .args(["--contract", "dup.json"])
            .output()
            .unwrap();
        assert_eq!(t.json(out, 3)["valid"], false);
    }
}

#[test]
fn validation_layers_report_and_io_guards() {
    let t = Case::new();
    t.compile("cs_6_6", ATOMIC);
    let dxil = ["--dxil", "case.dxil"];
    let missing = t.validate(&empty(), &dxil, 2);
    assert_eq!(missing["missing_sections"], json!(["resource_heap"]));
    let mut dc = symbolic(
        heap(vec![slot("counter", 4, 0, true)]),
        0,
        "buf_bytes >= 16",
        16,
    );
    dc["symbols"][0]["ty"] = json!("bv32");
    let report = t.validate(
        &dc,
        &["--dxil", "case.dxil", "--out", "nested/check.json"],
        0,
    );
    assert_eq!(report["dxil_validator_status"], "valid");
    assert_eq!(report["vacuity_sat"], true);
    let resolved = &report["resolved_bindings"][0];
    assert_eq!(resolved["resource_name"], "counter");
    assert_eq!(resolved["static_resource_id"], "dx_uav_s0_r0_id0");
    assert_eq!(resolved["length_mode"], "symbolic");
    assert_eq!(resolved["symbol_name"], "buf_bytes");
    assert_eq!(
        fs::read_to_string(t.0.join("nested/check.json")).unwrap(),
        sv_ir::to_canonical_json_string(&report).unwrap()
    );
    let mut params = dc.clone();
    let mut snapshot = empty();
    snapshot["resource_heap"] = params
        .as_object_mut()
        .unwrap()
        .remove("resource_heap")
        .unwrap();
    t.save("params.json", &params);
    t.validate(
        &snapshot,
        &["--contract", "params.json", "--dxil", "case.dxil"],
        0,
    );
    for solver in ["bitwuzla", "cvc5"] {
        let out = t
            .command("validate-contract")
            .args([
                "--contract",
                "dc.json",
                "--contract",
                "params.json",
                "--solver",
                solver,
                "--timeout-ms",
                "15000",
            ])
            .output()
            .unwrap();
        assert_eq!(t.json(out, 0)["vacuity_sat"], true);
    }
    let mut layer = empty();
    layer["contracts"] = json!([{"contract_id":"ceiling","expression":"buf_bytes <= 16"}]);
    t.save("layer.json", &layer);
    t.validate(&dc, &["--contract", "layer.json"], 0);
    layer["contracts"][0]["expression"] = json!("buf_bytes < 16");
    t.save("layer.json", &layer);
    assert_eq!(
        t.validate(&dc, &["--contract", "layer.json"], 3)["vacuity_sat"],
        false
    );
    t.validate(&dc, &["--contract", "layer.json", "--out", "layer.json"], 3);
    assert_eq!(
        fs::read_to_string(t.0.join("layer.json")).unwrap(),
        layer.to_string()
    );
    t.validate(&dc, &["--out", "./dc.json"], 3);
    assert_eq!(
        fs::read_to_string(t.0.join("dc.json")).unwrap(),
        dc.to_string()
    );
    let before = fs::read(t.0.join("case.dxil")).unwrap();
    t.validate(&dc, &["--dxil", "case.dxil", "--out", "case.dxil"], 3);
    assert_eq!(fs::read(t.0.join("case.dxil")).unwrap(), before);
    let mut wrong = dc.clone();
    let s = &mut wrong["resource_heap"]["slots"][0];
    s.as_object_mut().unwrap().remove("resource_name");
    s["static_resource_id"] = json!("dx_uav_s0_r8_id0");
    assert_eq!(t.validate(&wrong, &dxil, 3)["unresolved_slots"], json!([0]));
    dc["contracts"][0]["expression"] = json!("buf_bytes >= 100 && buf_bytes <= 50");
    assert_eq!(t.validate(&dc, &[], 3)["vacuity_sat"], false);
    let fail = t.verify(&dc, &[], GAP);
    assert_eq!(fail["inputs"]["vacuity_sat"], false);
    check(&fail, "pass3.vacuity", GAP);
    dc["contracts"][0] =
        json!({"contract_id":"raw","expression":"","smt2_expr":"(bvugt buf_bytes #x00000010)"});
    assert_eq!(t.validate(&dc, &[], 3)["vacuity_sat"], false);
    dc["vacuity_guard"]["canonical_witness"]["buf_bytes"] = json!(17);
    t.validate(&dc, &[], 0);
}

#[test]
fn symbolic_heap_load_and_pass4_require_identical_length_sources() {
    let t = Case::new();
    let source = include_str!("../../../examples/sm66/bindless.hlsl");
    t.compile_as("cs_6_6", source, "case.dxil", &["-DOLD=1"]);
    t.compile_as("cs_6_6", source, "new.dxil", &["-DNEW=1"]);
    let template = serde_json::from_str(include_str!("../../../examples/sm66/heap4.json")).unwrap();
    let mut dc = symbolic(template, 0, "buf_bytes >= 16", 16);
    check(&t.verify(&dc, &[], SAFE), "pass3.bindless.address", SAFE);
    dc["contracts"][0]["expression"] = json!("buf_bytes >= 15");
    check(&t.verify(&dc, &[], BAD), "pass3.bindless.address", BAD);
    dc["contracts"][0]["expression"] = json!("buf_bytes >= 16");
    let compare = [
        "--compare-dxil",
        "new.dxil",
        "--passes",
        "pass1,pass2,pass3,pass4",
    ];
    check(&t.verify(&dc, &compare, GAP), "pass4.dynamic.coverage", GAP);
    dc["resource_heap"]["slots"][2]
        .as_object_mut()
        .unwrap()
        .remove("byte_length");
    dc["resource_heap"]["slots"][2]["byte_length_symbol"] = json!("other_bytes");
    dc["symbols"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name":"other_bytes","ty":"u32"}));
    dc["vacuity_guard"]["canonical_witness"]["other_bytes"] = json!(16);
    check(&t.verify(&dc, &compare, GAP), "pass4.dynamic.coverage", GAP);
    dc["resource_heap"]["slots"][2]["byte_length_symbol"] = json!("buf_bytes");
    let safe = t.verify(&dc, &compare, SAFE);
    assert!(safe["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .any(|o| o["pass_id"] == "pass4" && o["verdict"] == SAFE));
}

#[test]
fn validation_selects_standalone_or_full_ray_requirements() {
    let t = Case::new();
    t.compile(
        "lib_6_6",
        r#"struct P {uint n;};
[shader("miss")] void ReadMiss(inout P p){p.n=0;}"#,
    );
    let mut dc = empty();
    dc["raytracing"] = json!({"max_payload_bytes":4,"max_attribute_bytes":0,
        "max_recursion_depth":1,"dispatch_dimensions":[1,1,1]});
    let template = t.template(Some(&dc));
    assert_eq!(template["standalone_eligible"], true);
    let rt = &template["template"]["raytracing"];
    assert!(rt.get("acceleration_structure").is_none() && rt.get("shader_table").is_none());
    t.validate(&dc, &["--dxil", "case.dxil", "--export", "ReadMiss"], 0);
    t.validate(&dc, &["--dxil", "case.dxil", "--export", "Other"], 3);
    t.compile("lib_6_6", r#"[shader("raygeneration")] void Generate() {}"#);
    let result = t.validate(&dc, &["--dxil", "case.dxil", "--export", "Generate"], 2);
    assert_eq!(
        result["missing_sections"],
        json!([
            "raytracing.acceleration_structure",
            "raytracing.shader_table"
        ])
    );
}

#[test]
fn replay_keeps_host_length_linked_to_the_active_lane_constraint() {
    let t = Case::new();
    t.compile(
        "cs_6_6",
        r#"StructuredBuffer<float4> src:register(t0);
RWStructuredBuffer<float> dst:register(u0);
[numthreads(8,1,1)] void main(uint i:SV_GroupIndex){
    float x=src[i].x;
    dst[i]=12.0f / float((asuint(x)&1u)+i);
}"#,
    );
    for (extra, expected) in [("buf_bytes >= 128", BAD), ("buf_bytes > 128", GAP)] {
        let mut dc = symbolic(
            heap(vec![slot("src", 16, 0, false), slot("dst", 4, 32, true)]),
            0,
            &format!("lane <= 7 && buf_bytes == 128 + lane && {extra}"),
            129,
        );
        dc["symbols"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name":"lane","ty":"u32","binding_source":"tid_x"}));
        dc["vacuity_guard"]["canonical_witness"]["lane"] = json!(1);
        let doc = t.verify(&dc, &[], expected);
        check(&doc, "pass3.domain.fdiv", expected);
        if expected == BAD {
            assert!(doc["obligations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|o| o["counterexample"]["binding_layout"] == "distinct physical buffers"));
        }
    }
}

#[test]
fn reflection_inventory_separates_read_bindings_from_required_writes() {
    let t = Case::new();
    for (stage, src) in [
        (
            "ps_6_6",
            r#"StructuredBuffer<uint> src:register(t1); RWStructuredBuffer<uint> dst:register(u2);
uint main() : SV_Target { uint old; InterlockedAdd(dst[0],src[0],old); return old; }"#,
        ),
        (
            "cs_6_6",
            r#"StructuredBuffer<uint> src:register(t1); RWStructuredBuffer<uint> dst:register(u2);
[numthreads(1,1,1)] void main() { dst[0]=src[0]; }"#,
        ),
    ] {
        t.compile(stage, src);
        let tpl = t.template(None);
        assert_eq!(tpl["static_resources"].as_array().unwrap().len(), 2);
        let slots = tpl["template"]["resource_heap"]["slots"]
            .as_array()
            .unwrap();
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0]["resource_name"], "dst");
        let dc = heap(vec![slot("dst", 4, 4, true)]);
        t.validate(&dc, &["--dxil", "case.dxil"], 0);
    }
    t.compile(
        "vs_6_6",
        r#"StructuredBuffer<float4> positions:register(t0);
float4 main(uint v:SV_VertexID):SV_Position {return positions[v];}"#,
    );
    let tpl = t.template(None);
    assert_eq!(tpl["static_resources"][0]["name"], "positions");
    assert_eq!(tpl["required_sections"], json!([]));
    t.validate(&empty(), &["--dxil", "case.dxil"], 0);
}

#[test]
fn absolute_symbolic_limit_accounts_for_raw_view_base_and_width() {
    let t = Case::new();
    t.compile(
        "cs_6_6",
        r#"RWByteAddressBuffer data:register(u0);
[numthreads(1,1,1)] void main() { data.InterlockedAdd(4,1); }"#,
    );
    let mut raw = slot("data", 1, 0, true);
    raw["element_stride"] = json!(4);
    raw["base_offset_bytes"] = json!(8);
    let mut dc = symbolic(heap(vec![raw]), 0, "buf_bytes >= 16", 16);
    t.validate(&dc, &["--dxil", "case.dxil"], 0);
    check(&t.verify(&dc, &[], SAFE), OOB, SAFE);
    dc["contracts"][0]["expression"] = json!("buf_bytes >= 15");
    check(&t.verify(&dc, &[], BAD), OOB, BAD);
}

#[test]
fn allocation_symbol_never_reuses_a_shader_word() {
    let t = Case::new();
    t.compile(
        "cs_6_6",
        r#"cbuffer Params:register(b0) {uint count;}
RWStructuredBuffer<uint> dst:register(u0);
[numthreads(4,1,1)] void main(uint t:SV_GroupIndex) {
    if(t < (count >> 2)) dst[t]=t;
}"#,
    );
    let dc = symbolic(heap(vec![slot("dst", 4, 0, true)]), 0, "buf_bytes >= 4", 4);
    let dc: Value =
        serde_json::from_str(&dc.to_string().replace("buf_bytes", "ubo_s0_b0_0_f0")).unwrap();
    check(&t.verify(&dc, &[], BAD), OOB, BAD);
}

#[test]
fn guard_rejects_reserved_smt_extent_symbols_and_incompatible_template_slots() {
    let t = Case::new();
    t.compile("cs_6_6", ATOMIC);

    // Reserved SMT-LIB keywords must never be accepted as byte_length_symbol.
    for kw in ["and", "true", "bvadd", "let", "select"] {
        let mut dc = symbolic(
            heap(vec![slot("counter", 4, 0, true)]),
            0,
            &format!("{kw} >= 16"),
            16,
        );
        dc["resource_heap"]["slots"][0]["byte_length_symbol"] = json!(kw);
        dc["symbols"][0]["name"] = json!(kw);
        dc["vacuity_guard"]["canonical_witness"] = json!({ kw: 16 });
        t.validate(&dc, &[], 3);
    }

    // contract-template must not report resource_heap satisfied when the matching slot has
    // wrong view_kind/stride, and must accept a shared pass snapshot carrying an extra unused ID.
    let mut bad_view = heap(vec![slot("counter", 4, 16, false)]);
    assert_eq!(
        t.template(Some(&bad_view))["missing_sections"],
        json!(["resource_heap"])
    );
    bad_view["resource_heap"]["slots"][0]["view_kind"] = json!("UAV");
    bad_view["resource_heap"]["slots"][0]["writable"] = json!(true);
    bad_view["resource_heap"]["slots"][0]["element_stride"] = json!(8);
    assert_eq!(
        t.template(Some(&bad_view))["missing_sections"],
        json!(["resource_heap"])
    );

    let mut unused_id = slot("", 4, 16, false);
    unused_id["allocation_id"] = json!("other_pass_buf");
    unused_id["static_resource_id"] = json!("dx_srv_s0_r9_id9");
    let shared = heap(vec![slot("counter", 4, 16, true), unused_id]);
    assert_eq!(t.template(Some(&shared))["missing_sections"], json!([]));
}
