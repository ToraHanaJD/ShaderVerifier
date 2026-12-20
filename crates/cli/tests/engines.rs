#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::Value;
use std::{fs, path::Path, process::Command};
use support::Tree;

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
}
fn run(cmd: &mut Command, code: i32) {
    let out = cmd.output().unwrap();
    assert_eq!(
        out.status.code(),
        Some(code),
        "{cmd:?}\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}
fn doc(p: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(p).unwrap()).unwrap()
}

#[test]
fn list_version_help_and_aliases() {
    let list = cli().arg("list-engines").output().unwrap();
    assert!(list.status.success());
    let text = String::from_utf8(list.stdout).unwrap();
    for name in ["ue", "unity", "godot", "threejs", "generic"] {
        assert!(text
            .lines()
            .any(|line| line.starts_with(&format!("{name}\t"))));
    }
    assert!(text.contains("ue_view_uniforms_domain.json") && text.contains("Spirv"));
    for name in [
        "verify-engine",
        "verify-ue-dump",
        "compare-engine",
        "compare-ue-dumps",
    ] {
        run(cli().args([name, "--help"]), 0);
    }
    assert_eq!(
        String::from_utf8(cli().arg("--version").output().unwrap().stdout)
            .unwrap()
            .trim(),
        concat!("shader-verifier ", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn verify_ue_source_reflection_and_real_receipts() {
    let tree = Tree::new();
    let base = "dump/Saved/ShaderDebugInfo/PCD3D_SM6";
    let shader = r#"#line 71 "/Game/Materials/Rock.ush"
cbuffer View : register(b3) { float4 Other; float4 View_ViewSizeAndInvSize; };
float4 MainPS() : SV_Target { return float4(1.0/View_ViewSizeAndInvSize.x,0,0,1); }"#;
    tree.put(&format!("{base}/RockPS.usf"), shader);
    tree.put(
        &format!("{base}/OtherPS.hlsl"),
        &shader.replace("1.0/View_ViewSizeAndInvSize", "1.0/Other"),
    );
    let summary = tree.dir("summary.json");
    run(
        cli()
            .arg("verify-ue-dump")
            .arg("--dump-dir")
            .arg(tree.dir("dump"))
            .arg("--out-dir")
            .arg(tree.dir("out"))
            .args(["--jobs", "2", "--summary-out"])
            .arg(&summary),
        1,
    );
    let doc_summary = doc(&summary);
    assert_eq!(doc_summary["total_jobs"], 2);
    for job in doc_summary["jobs"].as_array().unwrap() {
        let receipt = doc(job["receipt"].as_str().unwrap());
        let extra = &receipt["inputs"]["extra_artifacts"];
        assert_eq!(extra["dxil_validator_status"], "valid");
        assert_eq!(extra["profile_name"], "ue5-default");
        assert_eq!(
            doc(extra["engine_sourcemap"].as_str().unwrap())["entries"][0]["file"],
            "/Game/Materials/Rock.ush"
        );
        let expected = if job["entry"]["logical_name"] == "RockPS" {
            "CONDITIONAL_PROVEN"
        } else {
            "VIOLATION"
        };
        assert_eq!(receipt["verdict"], expected);
        assert!(receipt["obligations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|ob| ob["check_id"] == "pass3.domain.fdiv" && ob["verdict"] == expected));
    }
    run(
        cli()
            .args(["verify-engine", "--engine", "unreal", "--dump-dir"])
            .arg(tree.dir("dump"))
            .args(["--passes", "pass1", "--out-dir"])
            .arg(tree.dir("out")),
        0,
    );
}

#[test]
fn compare_hashes_and_report_one_mutation() {
    let tree = Tree::new();
    let shader = r#"struct Targets {float4 a:SV_Target0;float4 b:SV_Target1;float4 c:SV_Target2;float4 d:SV_Target3;};
Targets MainPS(float2 uv:TEXCOORD0){Targets o;o.a=float4(uv.x,0,0,1);o.b=1;o.c=0;o.d=1;return o;}"#;
    let new = "new/Saved/ShaderDebugInfo/PCD3D_SM6/M_Stone_fedcba9876543210/BasePassPS.usf";
    tree.put(
        "old/Saved/ShaderDebugInfo/PCD3D_SM6/M_Stone_0123456789abcdef/BasePassPS.usf",
        shader,
    );
    tree.put(new, shader);
    for mutate in [false, true] {
        let mut cmd = cli();
        if mutate {
            tree.put(new, &shader.replace("uv.x", "1.0"));
            cmd.args(["compare-engine", "--engine", "ue"]);
        } else {
            cmd.arg("compare-ue-dumps");
        }
        run(
            cmd.arg("--old-dump")
                .arg(tree.dir("old"))
                .arg("--new-dump")
                .arg(tree.dir("new"))
                .args([
                    "--cbv-mode",
                    "raw",
                    "--nan-rule",
                    "canonical_equal",
                    "--inf-rule",
                    "exact_sign",
                    "--out-dir",
                ])
                .arg(tree.dir("out")),
            i32::from(mutate),
        );
        let summary = doc(tree.dir("out/summary.json"));
        assert_eq!(summary["matched"], 1);
        let receipt = doc(summary["jobs"][0]["receipt"].as_str().unwrap());
        assert_eq!(
            receipt["verdict"],
            if mutate {
                "VIOLATION"
            } else {
                "CONDITIONAL_PROVEN"
            }
        );
        let checks: Vec<_> = receipt["obligations"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|o| o["check_id"].as_str().unwrap().starts_with("pass4."))
            .collect();
        assert_eq!(checks.len(), 16);
        assert_eq!(
            checks
                .iter()
                .filter(|o| o["verdict"] == "VIOLATION")
                .count(),
            usize::from(mutate)
        );
    }
}

#[test]
fn generic_spirv_and_no_false_success_for_incomplete_dumps() {
    let tree = Tree::new();
    tree.put("new/unrelated.txt", "unrelated");
    let spv =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../passes/tests/fixtures/nested_sample.spv");
    fs::create_dir(tree.dir("old")).unwrap();
    fs::copy(spv, tree.dir("old/compute.spv")).unwrap();
    run(
        cli()
            .args([
                "verify-engine",
                "--engine",
                "generic",
                "--passes",
                "pass1",
                "--dump-dir",
            ])
            .arg(tree.dir("old"))
            .arg("--out-dir")
            .arg(tree.dir("out")),
        0,
    );
    run(
        cli()
            .args(["compare-engine", "--engine", "generic", "--old-dump"])
            .arg(tree.dir("old"))
            .arg("--new-dump")
            .arg(tree.dir("new"))
            .arg("--out-dir")
            .arg(tree.dir("out")),
        2,
    );
    let summary = doc(tree.dir("out/summary.json"));
    assert_eq!(summary["only_in_old"].as_array().unwrap().len(), 1);
    assert_eq!(summary["total_jobs"], 0);
    tree.put("new/BrokenCS.usf", "not valid HLSL");
    run(
        cli()
            .arg("verify-ue-dump")
            .arg("--dump-dir")
            .arg(tree.dir("new"))
            .arg("--out-dir")
            .arg(tree.dir("out")),
        2,
    );
    assert!(doc(tree.dir("out/summary.json"))["jobs"][0]["error"]
        .as_str()
        .unwrap()
        .contains("compilation failed"));
}

#[test]
fn ordinary_single_target_comparison_and_manifest_integrity() {
    let tree = Tree::new();
    let shader = "float4 MainPS() : SV_Target { return float4(0.25,0,0,1); }";
    for v in ["old", "new"] {
        tree.put(&format!("{v}/SurfacePS.usf"), shader);
    }
    for (text, code) in [(shader.to_owned(), 0), (shader.replace("0.25", "0.5"), 1)] {
        tree.put("new/SurfacePS.usf", &text);
        run(
            cli()
                .arg("compare-ue-dumps")
                .arg("--old-dump")
                .arg(tree.dir("old"))
                .arg("--new-dump")
                .arg(tree.dir("new"))
                .arg("--out-dir")
                .arg(tree.dir("out")),
            code,
        );
    }
    let manifest = tree.put(
        "old/manifest.json",
        r#"{"entries":[{"path":"SurfacePS.usf","sha256":"bad"}]}"#,
    );
    run(
        cli()
            .arg("verify-ue-dump")
            .arg("--dump-dir")
            .arg(manifest)
            .arg("--out-dir")
            .arg(tree.dir("out")),
        3,
    );
}
