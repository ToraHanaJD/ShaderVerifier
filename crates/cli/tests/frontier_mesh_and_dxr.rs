#[path = "../../engines/tests/support/mod.rs"]
mod support;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use support::Tree;
use sv_dxil_frontend::{validate_with_external_dxil_dll, DxilModule};
use sv_ir::{
    parse_and_validate_domain_contract, MeshTopology, RayStage, ResolvedToolchain, ShaderStage,
    ToolOverrides,
};

const DOMAIN: &str = include_str!("../../../examples/frontier/raytracing/domain.json");
fn examples() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/frontier")
}
fn sdk() -> PathBuf {
    ResolvedToolchain::resolve(None, &ToolOverrides::default())
        .dxc_bin
        .expect("Windows SDK DXC")
}
fn compile(t: &Tree, model: &str, flag: &str) -> PathBuf {
    let src = match model.split('_').next().unwrap() {
        "as" => "mesh/amplify.hlsl",
        "ms" => "mesh/mesh.hlsl",
        _ => "raytracing/pipeline.hlsl",
    };
    let path = t.dir(&format!("{model}-{flag}.dxil"));
    let mut cmd = Command::new(sdk());
    cmd.arg("-T")
        .arg(model)
        .arg("-Fo")
        .arg(&path)
        .arg(examples().join(src));
    if !flag.is_empty() {
        cmd.arg("-D").arg(flag);
    }
    assert!(cmd.status().unwrap().success());
    path
}
fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
}
fn queries(cmd: &mut Command, id: &str) {
    if let Some(root) = std::env::var_os("SV_FRONTIER_EXPORT_DIR") {
        cmd.arg("--export-smt-dir").arg(Path::new(&root).join(id));
    }
}
fn read(p: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(p).unwrap()).unwrap()
}

#[test]
fn sdk_entry_abi_and_target_boundaries() {
    let t = Tree::new();
    for (prefix, lo, stage) in [
        ("ms", 5, ShaderStage::Ms),
        ("as", 5, ShaderStage::As),
        ("lib", 3, ShaderStage::Lib),
    ] {
        for i in 0..=10 {
            assert_eq!(
                ShaderStage::frontier_model(&format!("{prefix}_6_{i}")),
                (lo..=9).contains(&i).then_some(stage)
            );
        }
        for suffix in ["_5_9", "_6_66", "_6_06", "_6_6 ", "_6_6_extra"] {
            assert!(ShaderStage::frontier_model(&format!("{prefix}{suffix}")).is_none());
        }
        let file = compile(&t, &format!("{prefix}_6_{lo}"), "");
        let m = DxilModule::from_file(&file).unwrap();
        let valid = validate_with_external_dxil_dll(
            &file,
            m.container.is_retail_signed,
            Some(&sdk().with_file_name("dxil.dll")),
        )
        .unwrap();
        assert_eq!(valid.validator_status, "valid");
        assert_eq!(
            valid.validated_input_sha256.as_ref(),
            Some(&m.container.container_sha256)
        );
        assert_eq!(m.shader_stage, stage);
        let a = m.frontier.as_ref().unwrap();
        if stage == ShaderStage::Lib {
            assert_eq!(a.exports.len(), 6);
            let raygen = m.ray_export("RayGen").unwrap();
            assert_eq!(raygen.stage, RayStage::RayGeneration);
            assert_eq!(raygen.bindings.len(), 2);
            let hit = m.ray_export("Closest").unwrap();
            assert_eq!(
                (hit.payload_size_in_bytes, hit.attribute_size_in_bytes),
                (8, 4)
            );
            assert!(m.ray_export("Close").is_none());
        } else {
            assert_eq!(m.numthreads, Some([4, 1, 1]));
            assert_eq!(a.payload_size_in_bytes, 8);
            if stage == ShaderStage::Ms {
                assert_eq!(
                    (a.max_vertex_count, a.max_primitive_count, a.topology),
                    (4, 2, Some(MeshTopology::Triangle))
                );
                assert_eq!(a.primitive[1].semantic_name, "SV_CullPrimitive");
                assert!(!m.container.primitive_signature.is_empty());
            }
        }
    }
}

#[test]
fn real_frontier_receipts_and_counterexamples() {
    let t = Tree::new();
    for (profile, flag, compare, id, expected) in [
        ("as_6_6", "", false, "pass3.mesh.payload_init", "PROVEN"),
        (
            "lib_6_9",
            "",
            false,
            "pass3.rt.payload_init",
            "CONDITIONAL_PROVEN",
        ),
        (
            "ms_6_6",
            "LATE",
            false,
            "pass3.mesh.counts_before_output",
            "VIOLATION",
        ),
        (
            "as_6_6",
            "OMIT",
            false,
            "pass3.mesh.payload_init",
            "VIOLATION",
        ),
        (
            "as_6_6",
            "TWICE",
            false,
            "pass3.mesh.dispatch_once",
            "VIOLATION",
        ),
        (
            "as_6_6",
            "BRANCH",
            false,
            "pass2.mesh.dispatch_uniform",
            "VIOLATION",
        ),
        (
            "ms_6_6",
            "DIVERGE",
            false,
            "pass2.mesh.set_counts_uniform",
            "VIOLATION",
        ),
        (
            "ms_6_6",
            "LARGE",
            false,
            "pass3.mesh.counts_bounds",
            "VIOLATION",
        ),
        (
            "ms_6_6",
            "INDEX",
            false,
            "pass3.mesh.emit_index_bounds",
            "VIOLATION",
        ),
        (
            "ms_6_6",
            "DUP",
            false,
            "pass3.mesh.duplicate_write",
            "VIOLATION",
        ),
        (
            "ms_6_6",
            "HOLE",
            false,
            "pass3.mesh.write_coverage",
            "VIOLATION",
        ),
        (
            "ms_6_6",
            "CAP=8",
            true,
            "pass4.mesh.outputs",
            "CONDITIONAL_PROVEN",
        ),
        ("ms_6_6", "EDIT", true, "pass4.mesh.outputs", "VIOLATION"),
        (
            "lib_6_6",
            "",
            true,
            "pass4.rt.outputs",
            "CONDITIONAL_PROVEN",
        ),
        ("lib_6_6", "EDIT", true, "pass4.rt.outputs", "VIOLATION"),
        (
            "lib_6_6",
            "OMIT_HIT",
            false,
            "pass3.rt.payload_init",
            "VIOLATION",
        ),
        (
            "lib_6_6",
            "OMIT_MISS",
            false,
            "pass3.rt.payload_init",
            "VIOLATION",
        ),
        (
            "lib_6_6",
            "MISS=3",
            false,
            "pass3.rt.table_index",
            "VIOLATION",
        ),
        (
            "lib_6_6",
            "CALL=2",
            false,
            "pass3.rt.record_address",
            "VIOLATION",
        ),
        (
            "lib_6_6",
            "RECURSE",
            false,
            "pass3.rt.recursion_depth",
            "VIOLATION",
        ),
        (
            "lib_6_6",
            "TMIN=15",
            false,
            "pass3.rt.ray_range",
            "VIOLATION",
        ),
        (
            "lib_6_6",
            "BAD_REPORT",
            false,
            "pass3.rt.report_hit_range",
            "VIOLATION",
        ),
    ] {
        let mut cmd = cli();
        let file = compile(&t, profile, flag);
        cmd.arg("verify-dxil")
            .arg("--dxil")
            .arg(&file)
            .arg("--receipt-out")
            .arg(t.dir("receipt.json"))
            .args(["--passes", if compare { "pass4" } else { "pass3" }]);
        if compare {
            cmd.arg("--compare-dxil").arg(compile(&t, profile, ""));
        }
        if profile.starts_with("lib") {
            cmd.arg("--contracts")
                .arg(t.put("host.json", DOMAIN))
                .args(["--export", "RayGen"]);
        }
        queries(&mut cmd, &format!("{profile}-{flag}"));
        let code = cmd.status().unwrap().code();
        assert_eq!(
            code,
            Some(i32::from(expected == "VIOLATION")),
            "{id} {flag}"
        );
        let receipt = read(t.dir("receipt.json"));
        assert_eq!(receipt["verdict"], expected);
        let artifacts = &receipt["inputs"]["extra_artifacts"];
        assert_eq!(artifacts["dxil_validator_status"], "valid");
        if compare {
            assert_eq!(artifacts["compare_dxil_validator_status"], "valid");
        }
        let row = receipt["obligations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|o| o["check_id"] == id)
            .unwrap();
        assert_eq!(row["verdict"], expected);
        if expected == "VIOLATION" {
            assert!(row["counterexample"].is_object())
        }
    }
}

#[test]
fn partial_access_qualifiers_drop_an_unauthorized_closest_hit_write() {
    let t = Tree::new();
    let file = compile(&t, "lib_6_7", "PARTIAL");
    let mut cmd = cli();
    cmd.arg("verify-dxil")
        .arg("--dxil")
        .arg(file)
        .arg("--contracts")
        .arg(t.put("rt.json", DOMAIN))
        .arg("--receipt-out")
        .arg(t.dir("r.json"));
    queries(&mut cmd, "partial");
    assert_eq!(cmd.status().unwrap().code(), Some(1));
    let r = read(t.dir("r.json"));
    assert_eq!(
        r["inputs"]["extra_artifacts"]["dxil_validator_status"],
        "valid"
    );
    assert_eq!(r["verdict"], "VIOLATION");
    assert!(r["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .any(|o| o["check_id"] == "pass3.rt.payload_init"
            && o["verdict"] == "VIOLATION"
            && o["counterexample"].is_object()));
}

#[test]
fn strict_table_layout_and_snapshot_contract() {
    let duplicate = DOMAIN.replacen(
        "\"stride_bytes\": 64",
        "\"stride_bytes\": 0, \"stride_bytes\": 64",
        1,
    );
    assert!(parse_and_validate_domain_contract(&duplicate).is_err());
    let original: Value = serde_json::from_str(DOMAIN).unwrap();
    assert!(parse_and_validate_domain_contract(DOMAIN).is_ok());
    for (ptr, v) in [
        ("/max_recursion_depth", json!(32)),
        ("/max_recursion_depth", json!(0)),
        ("/max_payload_bytes", json!(65536)),
        ("/max_attribute_bytes", json!(36)),
        ("/dispatch_dimensions", json!([0, 1, 1])),
        ("/shader_table/miss_records/base_address", json!(4096)),
        ("/shader_table/miss_records/stride_bytes", json!(33)),
        ("/shader_table/callable_records/stride_bytes", json!(0)),
        ("/shader_table/hit_groups/base_address", json!(1)),
        ("/shader_table/raygen/records/0/export", json!("")),
        (
            "/shader_table/raygen/records/0/local_root/0/offset_bytes",
            json!(28),
        ),
        ("/shader_table/hit_groups/records", json!([{}])),
    ] {
        let mut bad = original.clone();
        *bad["raytracing"].pointer_mut(ptr).unwrap() = v;
        assert!(
            parse_and_validate_domain_contract(&bad.to_string()).is_err(),
            "{ptr}"
        );
    }
}

#[test]
fn no_validation_or_missing_table_never_proves() {
    let t = Tree::new();
    let file = compile(&t, "lib_6_6", "");
    for mode in ["unknown_export", "no_table", "no_as", "validator"] {
        let mut cmd = cli();
        cmd.arg("verify-dxil")
            .arg("--dxil")
            .arg(&file)
            .arg("--receipt-out")
            .arg(t.dir("r.json"))
            .args(["--passes", "pass3"]);
        let mut d: Value = serde_json::from_str(DOMAIN).unwrap();
        match mode {
            "unknown_export" => {
                cmd.args(["--export", "Unknown"]);
            }
            "no_table" => d["raytracing"]["shader_table"] = Value::Null,
            "no_as" => d["raytracing"]["acceleration_structure"] = Value::Null,
            _ => {
                cmd.arg("--dxil-dll").arg(t.dir("missing.dll"));
            }
        }
        cmd.arg("--contracts")
            .arg(t.put("host.json", &d.to_string()));
        queries(&mut cmd, mode);
        assert_eq!(cmd.status().unwrap().code(), Some(2), "{mode}");
        let r = read(t.dir("r.json"));
        assert_eq!(r["verdict"], "UNKNOWN");
        if mode != "validator" {
            assert_eq!(
                r["inputs"]["extra_artifacts"]["dxil_validator_status"],
                "valid"
            );
        }
    }
}

#[test]
fn engine_frontier_companion_commands_and_comparison() {
    let t = Tree::new();
    for (name, src, profile) in [
        ("mesh", "mesh/mesh.hlsl", "ms_6_6"),
        ("amp", "mesh/amplify.hlsl", "as_6_6"),
        ("ray", "raytracing/pipeline.hlsl", "lib_6_6"),
    ] {
        t.put(
            &format!("dump/{name}/Shader.usf"),
            &fs::read_to_string(examples().join(src)).unwrap(),
        );
        let ep = if name == "ray" { "" } else { "-E main" };
        t.put(
            &format!("dump/{name}/CompileDXC.bat"),
            &format!("dxc -T {profile} {ep} Shader.usf"),
        );
    }
    for (id, cmdline) in [
        ("verify", vec!["verify-engine", "--dump-dir", "dump"]),
        (
            "compare",
            vec!["compare-engine", "--old-dump", "dump", "--new-dump", "dump"],
        ),
    ] {
        let mut cmd = cli();
        cmd.current_dir(&t.0).args(cmdline).args([
            "--engine",
            "ue",
            "--dxc-only",
            "--out-dir",
            id,
            "--contract",
            "host.json",
        ]);
        t.put("host.json", DOMAIN);
        queries(&mut cmd, id);
        assert!(cmd.status().unwrap().success(), "{id}");
        let s = read(t.dir(&format!("{id}/summary.json")));
        assert_eq!(s["total_jobs"], 3);
        for j in s["jobs"].as_array().unwrap() {
            let receipt = read(t.dir(j["receipt"].as_str().unwrap()));
            assert_eq!(
                receipt["inputs"]["extra_artifacts"]["dxil_validator_status"],
                "valid"
            );
            if id == "compare" {
                assert_eq!(
                    receipt["inputs"]["extra_artifacts"]["compare_dxil_validator_status"],
                    "valid"
                );
            }
        }
    }
}
