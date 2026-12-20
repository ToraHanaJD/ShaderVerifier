#![forbid(unsafe_code)]

use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
use sv_dxil_frontend::{validate_with_toolchain, DxilModule, DxilOp, LlvmConst, LlvmValue};
use sv_ir::ResolvedToolchain;
use sv_smt::{SolverChoice, SolverConfig, SolverDispatcher};

const PROVEN: &str = "PROVEN";
const CONDITIONAL: &str = "CONDITIONAL_PROVEN";
const BAD: &str = "VIOLATION";
const GAP: &str = "UNKNOWN";
const HEAP: &str = "pass3.mesh.heap_access";
const MESH_GAP: &str = "pass3.mesh.coverage";
const RT_ABI: &str = "pass1.rt.abi";
const RT_GAP: &str = "pass3.rt.coverage";
const INIT: &str = "pass3.rt.payload_init";
const OUTPUTS: &str = "pass4.rt.outputs";
const PASS1: &[&str] = &["--passes", "pass1"];
const COMPARE: &[&str] = &["--compare-dxil", "new.dxil"];

struct Case(PathBuf);

impl Case {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "meshdxr-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn compile_as(&self, model: &str, source: &str, name: &str, opt: &str) -> String {
        let tools = ResolvedToolchain::resolve(None, &Default::default());
        fs::write(self.0.join("case.hlsl"), source).unwrap();
        let build = Command::new(tools.dxc_bin.unwrap())
            .current_dir(&self.0)
            .args(["-T", model, opt, "-Fo", name, "-Fc", "case.ll", "case.hlsl"])
            .output()
            .unwrap();
        assert!(build.status.success(), "{model} {source} {build:?}");
        fs::read_to_string(self.0.join("case.ll")).unwrap()
    }

    fn compile(&self, model: &str, source: &str) -> String {
        self.compile_as(model, source, "case.dxil", "-O3")
    }

    fn command(&self, action: &str, contract: Option<&Value>) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
        cmd.current_dir(&self.0)
            .env_remove("SV_PROFILE")
            .args([action, "--dxil", "case.dxil"]);
        if let Some(c) = contract {
            fs::write(self.0.join("domain.json"), c.to_string()).unwrap();
            cmd.args(["--contracts", "domain.json"]);
        }
        cmd
    }

    fn template(&self, contract: Option<&Value>) -> Value {
        let result = self
            .command("contract-template", contract)
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        let doc: Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(doc["schema_version"], "host_requirements.v1");
        doc
    }

    fn verify(&self, contract: Option<&Value>, args: &[&str], expected: &str) -> Value {
        self.solve("z3", contract, args, expected)
    }

    fn solve(
        &self,
        solver: &str,
        contract: Option<&Value>,
        args: &[&str],
        expected: &str,
    ) -> Value {
        let receipt = self.0.join("receipt.json");
        if receipt.exists() {
            fs::remove_file(&receipt).unwrap();
        }
        let mut cmd = self.command("verify-dxil", contract);
        let result = cmd
            .args(["--solver", solver, "--receipt-out", "receipt.json"])
            .args(args)
            .output()
            .unwrap();
        let data = fs::read(receipt).unwrap_or_else(|_| panic!("{cmd:?} {result:?}"));
        let doc: Value = serde_json::from_slice(&data).unwrap();
        let code = match expected {
            BAD => 1,
            GAP => 2,
            _ => 0,
        };
        assert_eq!(
            (result.status.code(), doc["verdict"].as_str()),
            (Some(code), Some(expected)),
            "{cmd:?} {} {}",
            doc["obligations"],
            String::from_utf8_lossy(&result.stderr)
        );
        let extra = &doc["inputs"]["extra_artifacts"];
        assert_eq!(extra["dxil_validator_status"], "valid");
        assert_eq!(extra["validated_input_sha256"], extra["dxil_sha256"]);
        if args.contains(&"--compare-dxil") {
            assert_eq!(extra["compare_dxil_validator_status"], "valid");
        }
        if args == PASS1 {
            assert!(doc["obligations"]
                .as_array()
                .unwrap()
                .iter()
                .all(|o| o["pass_id"] == "pass1"));
        }
        doc
    }
}
impl Drop for Case {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn check<'a>(doc: &'a Value, id: &str, expected: &str) -> &'a Value {
    let mut rows = doc["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|o| o["check_id"] == id);
    let row = rows
        .next()
        .unwrap_or_else(|| panic!("missing {id} in {}", doc["obligations"]));
    assert!(rows.next().is_none(), "duplicate {id}");
    assert_eq!(row["verdict"], expected, "{row}");
    if expected == BAD {
        assert!(
            row["counterexample"]
                .as_object()
                .is_some_and(|c| !c.is_empty()),
            "{row}"
        );
    }
    row
}
fn gap(doc: &Value, id: &str, reason: &str) {
    let row = check(doc, id, GAP);
    assert!(row["detail"].as_str().unwrap().contains(reason), "{row}");
}
fn mesh_abi(doc: &Value) {
    check(doc, "pass1.mesh.group_size", PROVEN);
    check(doc, "pass1.mesh.abi", PROVEN);
}
fn slot(i: u32, format: &str, stride: u32, size: u64) -> Value {
    json!({"slot":i,"static_resource_id":format!("dx_srv_s0_r{i}_id{i}"),"initialized":true,
        "view_kind":"SRV","format":format,"element_stride":stride,"base_offset_bytes":0,
        "byte_length":size,"writable":false,"allocation_id":"shared"})
}
fn heap(slots: Vec<Value>) -> Value {
    json!({"schema_version":"domain_contract.v1","contract_set_id":"mesh",
        "resource_heap":{"generation":3,"valid_length":slots.len(),"direct_indexing_enabled":false,"slots":slots}})
}
fn mesh(resources: &str, body: &str, index: &str) -> String {
    format!(
        r#"{resources}
struct V {{ float4 pos:SV_Position; uint value:COLOR; }};
[outputtopology("triangle")] [numthreads(1,1,1)]
void main(uint3 g:SV_GroupID, out vertices V vs[1], out indices uint3 ts[1]) {{
    SetMeshOutputCounts(1,1);
    uint i=g.x & 1;
    {body}
    vs[0].pos=float4(0,0,0,1);
    vs[0].value=value;
    ts[0]=uint3(0,0,{index});
}}"#
    )
}
const BUFFERS: &str = "StructuredBuffer<uint2> a:register(t0); ByteAddressBuffer b:register(t1);";
fn two_buffers() -> Value {
    heap(vec![
        slot(0, "structured", 8, 16),
        slot(1, "byteaddressbuffer", 1, 16),
    ])
}

#[test]
fn static_srv_allocation_identity_across_scalar_and_symbolic_reads() {
    let t = Case::new();
    for source in ["a[i]", "i==0 ? a[0] : a[1]"] {
        let body = format!("uint2 x={source}; uint2 y=b.Load2(i<<3); uint value=x.x;");
        let listing = t.compile("ms_6_6", &mesh(BUFFERS, &body, "(x.x^y.x)|(x.y^y.y)"));
        assert!(
            listing.contains("i32 undef, i8 3, i32 4")
                && listing.contains("createHandleFromBinding")
        );
        assert!(!listing.contains("createHandleFromHeap"));
        let mut dc = two_buffers();
        for solver in ["z3", "bitwuzla", "cvc5"] {
            let doc = t.solve(solver, Some(&dc), &[], CONDITIONAL);
            mesh_abi(&doc);
            check(&doc, HEAP, CONDITIONAL);
            check(&doc, "pass3.mesh.write_coverage", CONDITIONAL);
            let row = check(&doc, "pass3.mesh.emit_index_bounds", CONDITIONAL);
            assert_eq!(row["logic"], "QF_ABV");
            assert_eq!(row["solver"], solver);
        }
        dc["resource_heap"]["slots"][1]["allocation_id"] = json!("separate");
        let doc = t.verify(Some(&dc), &[], BAD);
        check(&doc, HEAP, CONDITIONAL);
        check(&doc, "pass3.mesh.emit_index_bounds", BAD);
    }
}

#[test]
fn absolute_addresses_match_across_static_and_direct_bindings() {
    let t = Case::new();
    let src = mesh(
        "StructuredBuffer<uint> a:register(t0);",
        "StructuredBuffer<uint> b=ResourceDescriptorHeap[1]; uint value=a[i]^(i==0 ? b[1] : b[2]);",
        "value",
    );
    let ll = t.compile("ms_6_6", &src);
    assert!(ll.contains("createHandleFromHeap") && ll.contains("createHandleFromBinding"));
    let mut dc = heap(vec![
        slot(0, "structured", 4, 12),
        slot(1, "structured", 4, 12),
    ]);
    dc["resource_heap"]["direct_indexing_enabled"] = json!(true);
    for (base, expected) in [(4, CONDITIONAL), (0, BAD)] {
        dc["resource_heap"]["slots"][0]["base_offset_bytes"] = json!(base);
        let doc = t.verify(Some(&dc), &[], expected);
        check(&doc, HEAP, CONDITIONAL);
        check(&doc, "pass3.mesh.emit_index_bounds", expected);
    }
}

#[test]
fn decoded_mesh_controls_cover_sparse_masks_and_invalid_metadata() {
    let t = Case::new();
    let src = mesh(
        "ByteAddressBuffer a:register(t0);",
        "uint4 w=a.Load4(0); uint value=w.y^w.w;",
        "0",
    );
    let listing = t.compile("ms_6_6", &src);
    assert!(listing.contains("i32 undef, i8 15, i32 4"));
    let file = t.0.join("case.dxil");
    let module = DxilModule::from_file(&file).unwrap();
    let tools = ResolvedToolchain::resolve(None, &Default::default());
    let validation =
        validate_with_toolchain(&file, module.container.is_retail_signed, &tools, None).unwrap();
    assert_eq!(validation.validator_status, "valid");
    let solver = SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        ..Default::default()
    });
    // Only the original container goes through external validation. The following
    // in-memory variants exercise the independent checks on decoded operands.
    let verify = |m: &DxilModule, bytes| {
        let dc = sv_ir::parse_and_validate_domain_contract(
            &heap(vec![slot(0, "raw", 1, bytes)]).to_string(),
        )
        .unwrap();
        let rows = sv_passes::frontier::run_frontier(
            m,
            None,
            None,
            Some(&dc),
            "decoded",
            &solver,
            std::slice::from_ref(&validation),
            None,
        )
        .unwrap();
        json!({"obligations":rows})
    };
    let mut sparse = module.clone();
    let f = sparse.functions.get_mut(&module.entry_name).unwrap();
    let mask = f
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .find_map(|i| match &i.op {
            DxilOp::Call {
                dx_op_id: Some(139),
                args,
                ..
            } => Some(args[4]),
            _ => None,
        })
        .unwrap();
    let set_mask = |m: &mut DxilModule, bits| {
        let f = m.functions.get_mut(&module.entry_name).unwrap();
        let LlvmValue::Constant { val, .. } = &mut f.local_values[mask] else {
            panic!()
        };
        *val = LlvmConst::Int(bits);
    };
    set_mask(&mut sparse, 0b1010);
    check(&verify(&sparse, 16), HEAP, CONDITIONAL);
    check(&verify(&sparse, 15), HEAP, BAD);
    set_mask(&mut sparse, 0b0010);
    gap(&verify(&sparse, 16), MESH_GAP, "padding or status");
    for bits in [0, 16] {
        set_mask(&mut sparse, bits);
        gap(&verify(&sparse, 16), MESH_GAP, "mask or alignment");
    }
    let invalid: &[fn(&mut DxilModule)] = &[
        |m| m.frontier = None,
        |m| m.frontier.as_mut().unwrap().max_vertex_count = 257,
        |m| m.frontier.as_mut().unwrap().max_primitive_count = 257,
        |m| m.frontier.as_mut().unwrap().topology = None,
        |m| m.frontier.as_mut().unwrap().payload_size_in_bytes = 16388,
        |m| m.frontier.as_mut().unwrap().payload_size_in_bytes = 3,
        |m| m.frontier.as_mut().unwrap().vertex[0].cols = 5,
        |m| m.frontier.as_mut().unwrap().vertex[0].rows = 0,
        |m| {
            let f = m.functions.get_mut(&m.entry_name).unwrap();
            for i in f.blocks.iter_mut().flat_map(|b| &mut b.instructions) {
                if let DxilOp::Call {
                    dx_op_id: Some(op @ 168),
                    ..
                } = &mut i.op
                {
                    *op = 173;
                }
            }
        },
    ];
    for edit in invalid {
        let mut m = module.clone();
        edit(&mut m);
        let doc = verify(&m, 16);
        check(&doc, "pass1.mesh.group_size", PROVEN);
        check(&doc, "pass1.mesh.abi", BAD);
    }
    for d in [None, Some([1, 0, 1]), Some([129, 1, 1])] {
        let mut m = module.clone();
        m.numthreads = d;
        let doc = verify(&m, 16);
        check(&doc, "pass1.mesh.group_size", BAD);
        check(&doc, "pass1.mesh.abi", BAD);
    }
}

#[test]
fn static_extent_requirements_and_independent_mesh_checks() {
    let t = Case::new();
    t.compile(
        "ms_6_6",
        &mesh(BUFFERS, "uint value=a[0].x^b.Load(4);", "0"),
    );
    mesh_abi(&t.verify(None, PASS1, PROVEN));
    let doc = t.template(None);
    assert_eq!(doc["required_sections"], json!(["resource_heap"]));
    assert_eq!(doc["missing_sections"], json!(["resource_heap"]));
    assert_eq!(
        doc["static_resources"],
        json!([
            {"static_resource_id":"dx_srv_s0_r0_id0","name":"a","class":"SRV","space":0,"register":0,"kind":12,"stride":8},
            {"static_resource_id":"dx_srv_s0_r1_id1","name":"b","class":"SRV","space":0,"register":1,"kind":11,"stride":null}
        ])
    );
    let mut dc = two_buffers();
    assert_eq!(t.template(Some(&dc))["missing_sections"], json!([]));
    let doc = t.verify(Some(&dc), &[], CONDITIONAL);
    mesh_abi(&doc);
    check(&doc, HEAP, CONDITIONAL);
    dc["resource_heap"]["slots"][1]["static_resource_id"] = Value::Null;
    assert_eq!(
        t.template(Some(&dc))["missing_sections"],
        json!(["resource_heap"])
    );
    for contract in [None, Some(&dc)] {
        let doc = t.verify(contract, &[], GAP);
        mesh_abi(&doc);
        gap(
            &doc,
            MESH_GAP,
            "missing ResourceHeap static buffer extent for dx_srv_",
        );
        assert!(!doc["obligations"]
            .to_string()
            .contains("expected a static singleton CBV binding"));
    }
    dc["resource_heap"]["synchronized"] = json!(false);
    let doc = t.verify(Some(&dc), &[], GAP);
    mesh_abi(&doc);
    gap(&doc, MESH_GAP, "synchronized finite resource heap");
    mesh_abi(&t.verify(Some(&dc), PASS1, PROVEN));
}

#[test]
fn static_bounds_alignment_multilane_and_absolute_address_overflow() {
    let t = Case::new();
    for (resource, read, format, stride, len, base) in [
        ("ByteAddressBuffer", "a.Load(2)", "raw", 1, 16, 0),
        ("ByteAddressBuffer", "a.Load(16)", "byteaddress", 4, 16, 0),
        ("ByteAddressBuffer", "a.Load(i<<2)", "r32_typeless", 4, 4, 0),
        (
            "ByteAddressBuffer",
            "a.Load(8)",
            "raw",
            1,
            u64::MAX,
            u64::MAX - 7,
        ),
        (
            "ByteAddressBuffer",
            "a.Load(i<<3)",
            "raw",
            4,
            u64::MAX,
            u64::MAX - 7,
        ),
        ("StructuredBuffer<uint>", "a[4]", "structured", 4, 16, 0),
        ("StructuredBuffer<uint>", "a[i]", "structured", 4, 7, 0),
        (
            "StructuredBuffer<uint2>",
            "a[i].y",
            "structuredbuffer",
            8,
            12,
            0,
        ),
        (
            "StructuredBuffer<uint2>",
            "a[1].y",
            "structured",
            8,
            u64::MAX,
            u64::MAX - 7,
        ),
    ] {
        t.compile(
            "ms_6_6",
            &mesh(
                &format!("{resource} a:register(t0);"),
                &format!("uint value={read};"),
                "0",
            ),
        );
        let mut view = slot(0, format, stride, len);
        view["base_offset_bytes"] = json!(base);
        let doc = t.verify(Some(&heap(vec![view])), &[], BAD);
        mesh_abi(&doc);
        check(&doc, HEAP, BAD);
        assert!(!doc["obligations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|o| o["check_id"] == "pass3.mesh.write_coverage"));
    }
}

#[test]
fn static_structured_field_offsets_and_float_words() {
    let t = Case::new();
    let r = "struct Record { uint v[2]; }; StructuredBuffer<Record> a:register(t0);";
    for (index, expected) in [("i", CONDITIONAL), ("g.x & 3", BAD)] {
        let listing = t.compile(
            "ms_6_6",
            &mesh(r, &format!("uint value=a[0].v[{index}];"), "0"),
        );
        assert!(listing
            .lines()
            .any(|s| s.contains("rawBufferLoad.i32") && s.contains("i32 0, i32 %")));
        // Both indices fit in the allocation. Only the first is confined to one record.
        let doc = t.verify(
            Some(&heap(vec![slot(0, "structured", 8, 32)])),
            &[],
            expected,
        );
        check(&doc, HEAP, expected);
    }
    let ll = t.compile(
        "ms_6_6",
        &mesh(
            "StructuredBuffer<float2> a:register(t0);",
            "float2 x=a[i]; uint value=asuint(x.x)^asuint(x.y);",
            "0",
        ),
    );
    assert!(ll.contains("rawBufferLoad.f32"));
    check(
        &t.verify(Some(&two_buffers()), &[], CONDITIONAL),
        HEAP,
        CONDITIONAL,
    );
    for (field, value) in [
        ("format", json!("raw")),
        ("element_stride", json!(4)),
        ("base_offset_bytes", json!(2)),
        ("initialized", json!(false)),
        ("view_kind", json!("UAV")),
    ] {
        let mut dc = two_buffers();
        dc["resource_heap"]["slots"][0][field] = value;
        let doc = t.verify(Some(&dc), &[], GAP);
        mesh_abi(&doc);
        gap(&doc, MESH_GAP, "invalid static buffer layout");
    }
}

#[test]
fn amplification_static_binding_and_profile_limit() {
    let t = Case::new();
    t.compile(
        "as_6_6",
        r#"StructuredBuffer<uint2> a:register(t0);
struct P { uint v; }; groupshared P data;
[numthreads(2,1,1)] void main(uint3 g:SV_GroupID, uint lane:SV_GroupIndex){
    if(lane==0) data.v=a[g.x & 1].x;
    DispatchMesh(1,1,1,data);
}"#,
    );
    mesh_abi(&t.verify(None, PASS1, PROVEN));
    let dc = two_buffers();
    let doc = t.verify(Some(&dc), &[], CONDITIONAL);
    mesh_abi(&doc);
    check(&doc, HEAP, CONDITIONAL);
    check(&doc, "pass3.mesh.payload_init", CONDITIONAL);
    assert_eq!(t.template(Some(&dc))["static_resources"][0]["kind"], 12);
    fs::write(
        t.0.join("profile.json"),
        r#"{"profile_name":"one_lane","max_workgroup_invocations":1}"#,
    )
    .unwrap();
    let doc = t.verify(Some(&dc), &["--profile", "profile.json"], BAD);
    check(&doc, "pass1.mesh.group_size", BAD);
    check(&doc, "pass1.mesh.abi", PROVEN);
}

#[test]
fn heap_indexing_range_and_unmodeled_store_and_sample_are_distinct() {
    let t = Case::new();
    for (resource, body, reason) in [
        (
            "",
            "StructuredBuffer<uint> t=ResourceDescriptorHeap[0]; uint value=t[0];",
            "requires direct_indexing_enabled for createHandleFromHeap",
        ),
        (
            "StructuredBuffer<uint> a[2]:register(t0);",
            "uint value=a[i][0];",
            "static singleton resource binding",
        ),
        (
            "RWStructuredBuffer<uint> u:register(u2);",
            "uint value=3; u[0]=value;",
            "unmodeled mesh dx.op 140",
        ),
        (
            "Texture2D<float4> im:register(t1); SamplerState s:register(s1);",
            "uint value=asuint(im.SampleLevel(s,float2(0,0),0).x);",
            "unmodeled mesh dx.op 62",
        ),
    ] {
        t.compile("ms_6_6", &mesh(resource, body, "0"));
        let doc = t.verify(Some(&two_buffers()), &[], GAP);
        mesh_abi(&doc);
        gap(&doc, MESH_GAP, reason);
    }
}

fn rt() -> Value {
    json!({"schema_version":"domain_contract.v1","contract_set_id":"export",
        "raytracing":{"max_payload_bytes":8,"max_attribute_bytes":4,"max_recursion_depth":1,
                       "dispatch_dimensions":[4,1,1]}})
}
const TYPES: &str = r#"
#if __SHADER_TARGET_MINOR >= 7
struct [raypayload] P {
    uint a:read(caller,anyhit,closesthit,miss):write(caller,anyhit,closesthit,miss);
    uint b:read(caller,anyhit,closesthit,miss):write(caller,anyhit,closesthit,miss);
};
#else
struct P {uint a; uint b;};
#endif
struct A {uint k;};
"#;
fn closest(body: &str) -> String {
    format!(
        r#"{TYPES}
[shader("closesthit")] void PathCHS(inout P p, in A attr) {{ {body} }}"#
    )
}
fn analysis<'a>(doc: &'a Value, stage: &str) -> &'a Value {
    let map = doc["export_analysis"].as_object().unwrap();
    assert_eq!(map.len(), doc["exports"].as_object().unwrap().len());
    let (key, item) = map.iter().find(|(_, v)| v["stage"] == stage).unwrap();
    assert_eq!(doc["exports"][key]["stage"], stage);
    item
}

#[test]
fn independent_library_abi_with_absent_or_partial_contract() {
    let t = Case::new();
    t.compile("lib_6_6", &closest("p.a=attr.k; p.b=3;"));
    let doc = t.verify(None, &["--passes", "pass1,pass2,pass3"], GAP);
    check(&doc, RT_ABI, PROVEN);
    gap(&doc, RT_GAP, "missing raytracing contract");
    check(&t.verify(None, PASS1, PROVEN), RT_ABI, PROVEN);
    let mut dc = rt();
    dc["raytracing"]["dispatch_dimensions"] = Value::Null;
    let doc = t.verify(Some(&dc), &[], GAP);
    gap(&doc, RT_GAP, "missing DispatchRays extent");
    check(&doc, RT_ABI, CONDITIONAL);
    assert_eq!(
        t.template(Some(&dc))["missing_sections"],
        json!(["raytracing.dispatch_dimensions"])
    );
    dc["raytracing"]["max_payload_bytes"] = json!(4);
    check(&t.verify(Some(&dc), &[], BAD), RT_ABI, BAD);
    t.compile(
        "lib_6_6",
        r#"struct Large {uint a[1025];};
[shader("miss")] void LargeMiss(inout Large p){p.a[0]=1;}"#,
    );
    for args in [PASS1, &[]] {
        check(&t.verify(None, args, BAD), RT_ABI, BAD);
    }
}

#[test]
fn standalone_closest_hit_incoming_data_and_undefined_output() {
    let t = Case::new();
    let dc = rt();
    let src = closest("p.a=attr.k; p.b=p.b^asuint(RayTCurrent())^asuint(RayTMin());");
    t.compile("lib_6_6", &src);
    let doc = t.verify(Some(&dc), &[], CONDITIONAL);
    check(&doc, RT_ABI, CONDITIONAL);
    check(&doc, INIT, CONDITIONAL);
    let doc = t.template(Some(&dc));
    assert_eq!(doc["required_sections"], json!(["raytracing"]));
    assert_eq!(doc["missing_sections"], json!([]));
    assert_eq!(doc["standalone_eligible"], true);
    assert_eq!(
        analysis(&doc, "closesthit"),
        &json!({"stage":"closesthit","payload_size_in_bytes":8,
        "attribute_size_in_bytes":4,"calls_trace_ray":false,"calls_shader":false,"standalone_eligible":true})
    );
    // Retaining an initialized inout field is legal. Copying an incomplete local
    // payload over it stores undef, which optimization can otherwise remove.
    t.compile("lib_6_6", &closest("p.a=attr.k;"));
    check(&t.verify(Some(&dc), &[], CONDITIONAL), INIT, CONDITIONAL);
    for (assign, expected) in [("q.b=2;", CONDITIONAL), ("", BAD)] {
        let source = closest(&format!("P q; q.a=attr.k; {assign} p=q;"));
        let listing = t.compile_as("lib_6_6", &source, "case.dxil", "-Od");
        assert_eq!(listing.contains("store i32 undef"), expected == BAD);
        check(&t.verify(Some(&dc), &[], expected), INIT, expected);
    }
}

#[test]
fn standalone_uav_dispatch_bounds_and_writer_conflict() {
    let t = Case::new();
    for (address, length, expected, rule) in [
        (
            "DispatchRaysIndex().x * 4",
            16,
            CONDITIONAL,
            "pass3.rt.uav_address",
        ),
        ("DispatchRaysIndex().x * 4", 15, BAD, "pass3.rt.uav_address"),
        ("0", 16, BAD, "pass3.rt.uav_conflict"),
    ] {
        let mut dc = rt();
        dc["raytracing"]["uavs"] = json!([{"register":0,"space":1,"byte_length":length}]);
        let src = closest(&format!(
            "p.a=attr.k; p.b=DispatchRaysIndex().x; dst.Store({address},p.a);"
        ));
        t.compile(
            "lib_6_6",
            &format!("RWByteAddressBuffer dst:register(u0,space1);\n{src}"),
        );
        let doc = t.verify(Some(&dc), &[], expected);
        check(&doc, INIT, CONDITIONAL);
        check(&doc, rule, expected);
        if expected == CONDITIONAL {
            check(&doc, "pass3.rt.uav_conflict", CONDITIONAL);
        }
    }
}

#[test]
fn standalone_equivalence_and_any_hit_decisions() {
    let t = Case::new();
    let dc = rt();
    let chs = closest("p.a=attr.k; p.b=7;");
    let any = format!(
        r#"{TYPES}
[shader("anyhit")] void Any(inout P p,in A attr) {{ p.a=attr.k; p.b=7; IgnoreHit(); }}"#
    );
    for (model, src, edit) in [
        ("lib_6_6", &chs, chs.replace("b=7", "b=8")),
        (
            "lib_6_7",
            &any,
            any.replace("IgnoreHit", "AcceptHitAndEndSearch"),
        ),
        ("lib_6_6", &any, any.replace("b=7", "b=8")),
    ] {
        t.compile(model, src);
        for (right, expected) in [(src, CONDITIONAL), (&edit, BAD)] {
            t.compile_as(model, right, "new.dxil", "-O3");
            let doc = t.verify(Some(&dc), COMPARE, expected);
            check(&doc, RT_ABI, CONDITIONAL);
            check(&doc, INIT, CONDITIONAL);
            check(&doc, OUTPUTS, expected);
        }
    }
}

#[test]
fn standalone_stage_matrix_and_payload_permissions() {
    let t = Case::new();
    for model in ["lib_6_6", "lib_6_7"] {
        for (stage, params, body) in [
            ("miss", "", "p.a=DispatchRaysIndex().x; p.b=2;"),
            ("callable", "", "p.a^=p.b;"),
            ("anyhit", ",in A attr", "p.a=attr.k; IgnoreHit();"),
            (
                "anyhit",
                ",in A attr",
                "p.a=attr.k; AcceptHitAndEndSearch();",
            ),
            ("closesthit", ",in A attr", "p.a=attr.k; p.b=1;"),
        ] {
            let src = format!(
                r#"{TYPES}
[shader("{stage}")] void Main(inout P p{params}) {{ {body} }}"#
            );
            let listing = t.compile(model, &src);
            assert_eq!(
                listing.contains("!dx.dxrPayloadAnnotations"),
                model == "lib_6_7"
            );
            if stage == "anyhit" {
                let op = if body.contains("IgnoreHit") { 155 } else { 156 };
                assert!(listing.contains(&format!("(i32 {op})")));
            }
            let doc = t.verify(Some(&rt()), &[], CONDITIONAL);
            check(&doc, RT_ABI, CONDITIONAL);
            check(&doc, INIT, CONDITIONAL);
        }
    }
    // Neither incoming field is readable here. Each declared output needs a store.
    for (assign, expected) in [("p.b=2;", CONDITIONAL), ("", BAD)] {
        let src = closest(&format!("p.a=attr.k; {assign}")).replace(
            "read(caller,anyhit,closesthit,miss):write(caller,anyhit,closesthit,miss)",
            "read(caller):write(closesthit)",
        );
        t.compile("lib_6_7", &src);
        check(&t.verify(Some(&rt()), &[], expected), INIT, expected);
    }
}

#[test]
fn standalone_requires_unique_selection_and_checks_whole_module() {
    let t = Case::new();
    let src = closest("p.a=attr.k; p.b=7;")
        + r#"
[shader("anyhit")] void PathAHS(inout P p, in A attr){ p.a=attr.k; IgnoreHit(); }"#;
    t.compile("lib_6_6", &src);
    let dc = rt();
    let doc = t.template(Some(&dc));
    assert_eq!(doc["missing_sections"], json!([]));
    assert_eq!(doc["standalone_eligible"], true);
    assert_eq!(analysis(&doc, "anyhit")["standalone_eligible"], true);
    let doc = t.verify(Some(&dc), &[], GAP);
    check(&doc, RT_ABI, CONDITIONAL);
    gap(
        &doc,
        RT_GAP,
        "multiple DXR exports require --export for standalone verification",
    );
    check(&t.verify(None, PASS1, PROVEN), RT_ABI, PROVEN);
    let select = ["--export", "PathCHS"];
    check(
        &t.verify(Some(&dc), &select, CONDITIONAL),
        INIT,
        CONDITIONAL,
    );
    let larger = src
        + r#"
struct Big {uint x[3];};
[shader("miss")] void Other(inout Big p) { p.x[0]=1; }"#;
    t.compile("lib_6_6", &larger);
    check(&t.verify(Some(&dc), &select, BAD), RT_ABI, BAD);
}

#[test]
fn standalone_profile_follows_helpers_and_rejects_tracing_on_either_side() {
    let t = Case::new();
    let dc = rt();
    let trace_body = "RayDesc ray={float3(0,0,0),0.1,float3(1,0,0),100.0};
                      TraceRay(scene,0,255,0,0,0,ray,p);";
    for (trace, body) in [(true, trace_body), (false, "CallShader(0,p);")] {
        let src = format!(
            r#"{TYPES}
RaytracingAccelerationStructure scene:register(t0);
[noinline] void helper(inout P p) {{ {body} }}
[shader("closesthit")] void PathCHS(inout P p, in A attr) {{ helper(p); }}"#
        );
        let ll = t.compile("lib_6_6", &src);
        assert!(ll
            .lines()
            .any(|l| l.contains("call ") && l.contains("helper")));
        let doc = t.template(Some(&dc));
        let info = analysis(&doc, "closesthit");
        assert_eq!(info["calls_trace_ray"], trace);
        assert_eq!(info["calls_shader"], !trace);
        assert_eq!(info["standalone_eligible"], false);
        assert_eq!(
            doc["missing_sections"],
            json!([
                "raytracing.acceleration_structure",
                "raytracing.shader_table"
            ])
        );
        let doc = t.verify(Some(&dc), &[], GAP);
        check(&doc, RT_ABI, CONDITIONAL);
        gap(&doc, RT_GAP, "missing valid acceleration structure");
        let mut module = DxilModule::from_file(&t.0.join("case.dxil")).unwrap();
        module.functions.retain(|name, _| !name.contains("helper"));
        assert_eq!(
            module.export_call_profile(module.ray_export("PathCHS").unwrap()),
            (true, true)
        );
        // Unresolved helper calls must also fail closed in Pass 1 ABI instead of proving stage legality.
        let tools = ResolvedToolchain::resolve(None, &Default::default());
        let validation = validate_with_toolchain(
            &t.0.join("case.dxil"),
            module.container.is_retail_signed,
            &tools,
            None,
        )
        .unwrap();
        let solver = SolverDispatcher::discover(SolverConfig {
            choice: SolverChoice::Z3,
            ..Default::default()
        });
        let p1 = sv_passes::frontier::run_frontier_pass1(
            &module,
            None,
            None,
            "unresolved_helper",
            &solver,
            std::slice::from_ref(&validation),
            None,
        )
        .unwrap();
        assert!(
            p1.iter().any(|r| r.check_id == "pass1.frontier.coverage"
                && r.verdict() == sv_ir::Verdict::Unknown
                && r.detail
                    .as_deref()
                    .is_some_and(|d| d.contains("unresolved helper call"))),
            "{p1:?}"
        );
        let traced = format!(
            "RaytracingAccelerationStructure scene:register(t0);\n{}",
            closest(body)
        );
        t.compile_as("lib_6_6", &traced, "new.dxil", "-O3");
        t.compile("lib_6_6", &closest("p.a=attr.k; p.b=1;"));
        gap(
            &t.verify(Some(&dc), COMPARE, GAP),
            "pass4.rt.coverage",
            "missing valid acceleration structure",
        );
    }
}

#[test]
fn raygen_intersection_and_optional_table_requirements() {
    let t = Case::new();
    for stage in ["raygeneration", "intersection"] {
        t.compile(
            "lib_6_6",
            &format!(r#"[shader("{stage}")] void Main() {{}}"#),
        );
        assert_eq!(
            analysis(&t.template(Some(&rt())), stage)["standalone_eligible"],
            false
        );
        gap(
            &t.verify(Some(&rt()), &[], GAP),
            RT_GAP,
            "missing valid acceleration structure",
        );
    }
    let src = closest("p.a=attr.k; p.b=7;")
        + r#"
[shader("raygeneration")] void Start() {}"#;
    t.compile("lib_6_6", &src);
    let mut dc = rt();
    let table = |address, records: Value| {
        json!({"base_address":address,"stride_bytes":32,
        "byte_length":32,"records":records})
    };
    dc["raytracing"]["shader_table"] = json!({
        "raygen":table(64,json!([{"export":"Start"}])),
        "miss_records":table(0,json!([])),"hit_groups":table(128,json!([{"closest_hit":"PathCHS"}])),
        "callable_records":table(0,json!([]))});
    let args = ["--export", "PathCHS"];
    check(&t.verify(Some(&dc), &args, CONDITIONAL), INIT, CONDITIONAL);
    dc["raytracing"]["shader_table"]["raygen"]["records"][0]["export"] = json!("PathCHS");
    check(&t.verify(Some(&dc), &args, BAD), RT_ABI, BAD);
}

#[test]
fn distinct_storage_replay_only_supplies_a_counterexample() {
    let t = Case::new();
    for (file, add) in [("old.spv", 1), ("new.spv", 2)] {
        let src = format!(
            r#"
@group(0) @binding(0) var<storage,read> src:array<u32,4>;
@group(0) @binding(1) var<storage,read_write> dst:array<u32,4>;
@compute @workgroup_size(1) fn main() {{ dst[0]=src[0]+{add}u; }}"#
        );
        let bytes = sv_wgsl_frontend::compile_wgsl(
            &src,
            std::path::Path::new("storage.wgsl"),
            Some("main"),
        )
        .unwrap();
        fs::write(t.0.join(file), bytes).unwrap();
    }
    for sep in [false, true] {
        let run = |other: &str, contract: bool, expected: &str| {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_shader-verifier"));
            cmd.current_dir(&t.0).env_remove("SV_PROFILE").args([
                "verify",
                "--spv",
                "old.spv",
                "--compare-spv",
                other,
                "--solver",
                "z3",
                "--dump-ir-out",
                "ir.json",
                "--receipt-out",
                "out.json",
            ]);
            if sep {
                cmd.arg("--enable-sep-heap");
            }
            if contract {
                cmd.args(["--contracts", "aliases.json"]);
            }
            let out = cmd.output().unwrap();
            assert_eq!(
                out.status.code(),
                Some(if expected == GAP { 2 } else { 1 }),
                "{out:?}"
            );
            let doc: Value =
                serde_json::from_slice(&fs::read(t.0.join("out.json")).unwrap()).unwrap();
            assert_eq!(doc["verdict"], expected);
            let ob = doc["obligations"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["pass_id"] == "pass4")
                .unwrap();
            assert_eq!(ob["verdict"], expected);
            if expected == BAD {
                assert_eq!(
                    ob["counterexample"]["binding_layout"],
                    "distinct physical buffers"
                );
                assert!(ob["query_sha256"].is_string());
            } else {
                assert!(ob["detail"]
                    .as_str()
                    .unwrap()
                    .contains("buffer binding alias"));
            }
        };
        run("old.spv", false, GAP);
        run("new.spv", false, BAD);
        let ir: sv_ir::CoreSsaIr =
            serde_json::from_slice(&fs::read(t.0.join("ir.json")).unwrap()).unwrap();
        let mut dc = heap(vec![
            slot(0, "structured", 4, 16),
            slot(1, "structured", 4, 16),
        ]);
        let slots = &mut dc["resource_heap"]["slots"];
        for r in ir
            .resources
            .iter()
            .filter(|r| r.kind == sv_ir::ResourceKind::StorageBuffer)
        {
            slots[r.binding_or_slot as usize]["static_resource_id"] = json!(r.id);
        }
        slots[1]["view_kind"] = json!("UAV");
        slots[1]["writable"] = json!(true);
        fs::write(t.0.join("aliases.json"), dc.to_string()).unwrap();
        run("new.spv", true, GAP);
    }
}
