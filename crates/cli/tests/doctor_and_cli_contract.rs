#[path = "../../engines/tests/support/mod.rs"]
mod support;
use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};
use support::Tree;

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
}

fn read(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn doctor_reports_live_and_missing_tools_without_writing() {
    let t = Tree::new();
    let run = |args: &[&str], missing: bool| {
        let mut cmd = cli();
        cmd.current_dir(&t.0).args(args).env_remove("SV_PROFILE");
        if missing {
            for key in [
                "SV_Z3_BIN",
                "SV_DXC_BIN",
                "SV_DXIL_DLL",
                "SV_JAVA_BIN",
                "SV_TLA_JAR",
                "SV_GPU_HELPER_BIN",
                "SV_VK_HELPER_BIN",
            ] {
                cmd.env(key, t.dir("absent"));
            }
        }
        let result = cmd.output().unwrap();
        assert_eq!(
            result.status.code(),
            Some(if missing { 3 } else { 0 }),
            "{result:?}"
        );
        String::from_utf8(result.stdout).unwrap()
    };
    let text = run(&["doctor"], false);
    for term in [
        concat!("shader-verifier ", env!("CARGO_PKG_VERSION")),
        "doctor.v1",
        "Bindless",
        "GLES 3",
        "godot",
        "z3",
        "ready",
    ] {
        assert!(text.contains(term), "{text}");
    }
    for missing in [true, false] {
        let r: Value = serde_json::from_str(&run(&["doctor", "--json"], missing)).unwrap();
        assert_eq!(r["schema_version"], "doctor.v1");
        assert_eq!(r["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(r["ready"], !missing);
        assert_eq!(r["frontends"].as_array().unwrap().len(), 6);
        assert_eq!(r["engines"].as_array().unwrap().len(), 5);
        for name in [
            "z3",
            "bitwuzla",
            "cvc5",
            "dxc",
            "dxil_dll",
            "spirv_dxc",
            "java",
            "tla2tools_jar",
            "d3d12",
            "vulkan",
            "msvc",
        ] {
            let tool = &r["tools"][name];
            assert!(tool["ready"].is_boolean());
            assert!(tool.get("path").is_some() && tool.get("version").is_some());
            if !tool["ready"].as_bool().unwrap() {
                assert!(tool["hint"].is_string());
            }
        }
        if missing {
            assert!(r["tools"]["z3"]["hint"]
                .as_str()
                .unwrap()
                .contains("SV_Z3_BIN"));
            assert_eq!(r["tools"]["dxil_dll"]["ready"], false);
            assert_eq!(r["tools"]["java"]["ready"], false);
            assert_eq!(r["tools"]["vulkan"]["ready"], false);
            assert!(r.get("vulkan_gpu").is_none());
        } else {
            assert_eq!(r["tools"]["z3"]["ready"], true);
        }
    }
    assert_eq!(fs::read_dir(&t.0).unwrap().count(), 0);
}

fn batch(t: &Tree, filter: &str, argv: &[&str], expected: i32) -> Value {
    let out = t.dir(&format!("out-{filter}"));
    let mut cmd = cli();
    cmd.args(["verify-ue-dump", "--dxc-only", "--dump-dir"])
        .arg(t.dir("input"))
        .arg("--out-dir")
        .arg(&out)
        .arg("--filter")
        .arg(format!("{filter}/*"))
        .args(argv);
    if let Some(root) = std::env::var_os("SV_FRONTIER_EXPORT_DIR") {
        cmd.arg("--export-smt-dir")
            .arg(Path::new(&root).join(format!("ue100-{filter}")));
    }
    let result = cmd.output().unwrap();
    assert_eq!(
        result.status.code(),
        Some(expected),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    if expected == 3 {
        return Value::Null;
    }
    let doc = read(out.join("summary.json"));
    assert_eq!(doc["total_entries"], 1);
    let job = &doc["jobs"][0];
    let rec = read(job["receipt"].as_str().unwrap());
    let extra = &rec["inputs"]["extra_artifacts"];
    assert_eq!(extra["dxil_validator_status"], "valid");
    assert_eq!(extra["dxil_sha256"], extra["validated_input_sha256"]);
    json!({"entry":job["entry"],"receipt":rec,"fingerprint":job["fingerprint"]})
}

#[test]
fn library_exports_are_preserved_and_resolved_without_executing_scripts() {
    let t = Tree::new();
    t.put(
        "input/lib/test.usf",
        r#"struct Payload { uint x; };
[shader("miss")] void MissA(inout Payload p) { p.x=1; }
[shader("miss")] void MissB(inout Payload p) { p.x=2; }
[shader("miss")] void Unlisted(inout Payload p) { p.x=3; }"#,
    );
    t.put("input/lib/test_DebugCompile.usf", "invalid debug copy");
    t.put("input/lib/CompileDXC.bat","%DXC% -HV 2021 -T lib_6_6 -exports MissA;MissB -enable-16bit-types -Fo ignored.dxil test.usf\nexit /b 19");
    t.put("input/bad/test.usf", "unrelated");
    t.put(
        "input/bad/CompileDXC.bat",
        "%DXC% -T lib_6_6 -exports Hit;../foo test.usf",
    );
    let d = batch(&t, "lib", &["--export", "MissB"], 2);
    assert_eq!(d["entry"]["exports"], json!(["MissA", "MissB"]));
    assert_eq!(d["entry"]["stage"], "lib");
    assert_eq!(d["receipt"]["verdict"], "UNKNOWN");
    let meta = &d["receipt"]["inputs"]["extra_artifacts"];
    assert_eq!(meta["dxr_export"], "MissB");
    let f: Value = serde_json::from_str(meta["dxil_frontier"].as_str().unwrap()).unwrap();
    assert_eq!(f["exports"].as_object().unwrap().len(), 2);
    assert!(f["selected_export"]["function"]
        .as_str()
        .unwrap()
        .contains("MissB"));
    let other = batch(&t, "lib", &["--export", "MissA"], 2);
    assert_eq!(
        other["receipt"]["inputs"]["extra_artifacts"]["dxil_sha256"],
        meta["dxil_sha256"]
    );
    assert_eq!(
        other["receipt"]["inputs"]["extra_artifacts"]["dxr_export"],
        "MissA"
    );
    assert_ne!(d["fingerprint"], other["fingerprint"]);
    batch(&t, "bad", &[], 3);
}

#[test]
fn mesh_target_and_nonfatal_warning_policy_compile_in_the_sdk() {
    let t = Tree::new();
    t.put(
        "input/ms/mesh.usf",
        include_str!("../../../examples/frontier/mesh/mesh.hlsl"),
    );
    t.put(
        "input/ms/CompileDXC.bat",
        "%DXC% -T ms_6_6 -E main -HV 2021 -O3 mesh.usf",
    );
    let mesh = batch(&t, "ms", &[], 0);
    assert_eq!(mesh["entry"]["shader_model"], "ms_6_6");
    let m: Value = serde_json::from_str(
        mesh["receipt"]["inputs"]["extra_artifacts"]["dxil_frontier"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(m["numthreads"], json!([4, 1, 1]));
    assert_eq!(m["max_vertex_count"], 4);
    assert_eq!(m["max_primitive_count"], 2);
    assert_eq!(m["topology"], "triangle");
    assert!(m["psg1"].as_u64().unwrap() > 0);
    t.put(
        "input/ps/warn.usf",
        "float4 MainPS() : SV_Target {float2 v=float2(1,2); float x=v;return x;}",
    );
    t.put(
        "input/ps/CompileDXC.bat",
        "%DXC% -T ps_6_6 -E MainPS -Od -WX -HV 2021 warn.usf",
    );
    let ps = batch(&t, "ps", &["--passes", "pass1"], 0);
    assert_eq!(ps["entry"]["dxc_flags"], json!(["-Od", "-HV", "2021"]));
}

#[test]
fn work_graph_nodes_are_not_ray_exports() {
    let t = Tree::new();
    t.put(
        "input/node/main.usf",
        r#"[Shader("node")] [NodeLaunch("broadcasting")]
        [NumThreads(1,1,1)] [NodeDispatchGrid(1,1,1)] void WorkGraphMainCS(){}"#,
    );
    t.put(
        "input/node/CompileDXC.bat",
        "%DXC% -HV 2021 -T lib_6_8 -E WorkGraphMainCS main.usf",
    );
    let d = batch(&t, "node", &[], 2);
    assert_eq!(d["receipt"]["verdict"], "UNKNOWN");
    assert!(d["receipt"]["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .any(|o| o["verdict"] == "UNKNOWN" && o["detail"].as_str().unwrap().contains("WorkGraph")));
}

#[test]
fn missing_heap_stops_semantic_proofs_but_keeps_validation() {
    let t = Tree::new();
    t.put(
        "input/heap/test.usf",
        r#"RWByteAddressBuffer dst:register(u0);
[numthreads(1,1,1)] void main(uint i:SV_GroupIndex) {
 ByteAddressBuffer src=ResourceDescriptorHeap[i];
 dst.Store(0,src.Load(i)); }"#,
    );
    t.put(
        "input/heap/CompileDXC.bat",
        "%DXC% -T cs_6_6 -E main test.usf",
    );
    let d = batch(&t, "heap", &[], 2);
    assert_eq!(d["receipt"]["verdict"], "UNKNOWN");
    for pass in ["pass2", "pass3"] {
        assert!(d["receipt"]["obligations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|ob| ob["check_id"] == format!("{pass}.bindless.coverage")
                && ob["verdict"] == "UNKNOWN"));
    }
}
