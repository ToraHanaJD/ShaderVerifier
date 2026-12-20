//! Contract skeleton derivation, prefix witness recovery, and input boundary tests.
#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use support::Tree;
use sv_ir::{ResolvedToolchain, ToolOverrides};
use sv_smt::smt2::validate_portable_smt2;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn sdk_dxc() -> PathBuf {
    ResolvedToolchain::resolve(None, &ToolOverrides::default())
        .dxc_bin
        .expect("Windows SDK DXC")
}

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
}

fn compile_hlsl(
    t: &Tree,
    out_name: &str,
    model: &str,
    entry: Option<&str>,
    src: &Path,
    defs: &[&str],
) -> PathBuf {
    let out = t.dir(out_name);
    let mut cmd = Command::new(sdk_dxc());
    cmd.args(["-nologo", "-O3", "-T", model]);
    if let Some(e) = entry {
        cmd.args(["-E", e]);
    }
    for d in defs {
        cmd.args(["-D", d]);
    }
    cmd.arg("-Fo").arg(&out).arg(src);
    let res = cmd.output().unwrap();
    assert!(
        res.status.success(),
        "DXC failed on {}: {}",
        src.display(),
        String::from_utf8_lossy(&res.stderr)
    );
    out
}

fn export_queries(cmd: &mut Command, case: &str) {
    if let Some(root) = std::env::var_os("SV_FRONTIER_EXPORT_DIR") {
        cmd.arg("--export-smt-dir")
            .arg(Path::new(&root).join(format!("skeleton-{case}")));
    }
}

#[test]
fn contract_template_cli_and_fail_closed_boundaries() {
    let t = Tree::new();
    let root = repo_root();

    let bindless = compile_hlsl(
        &t,
        "bindless.dxil",
        "cs_6_6",
        Some("main"),
        &root.join("examples/sm66/bindless.hlsl"),
        &[],
    );
    let ray = compile_hlsl(
        &t,
        "ray.dxil",
        "lib_6_6",
        None,
        &root.join("examples/frontier/raytracing/pipeline.hlsl"),
        &[],
    );
    let writer = compile_hlsl(
        &t,
        "writer.dxil",
        "cs_6_6",
        Some("main"),
        &root.join("examples/sm66/wave.hlsl"),
        &[],
    );
    let plain = compile_hlsl(
        &t,
        "plain.dxil",
        "cs_6_6",
        Some("main"),
        &t.put("plain.hlsl", "[numthreads(1,1,1)] void main() {}"),
        &[],
    );

    // 1. Bindless DXIL emits host_requirements.v1 with resource_heap requirement and unfilled template.
    let out_file = t.dir("bindless_req.json");
    let res = cli()
        .args(["contract-template", "--dxil"])
        .arg(&bindless)
        .arg("--out")
        .arg(&out_file)
        .output()
        .unwrap();
    assert_eq!(res.status.code(), Some(0), "{res:?}");
    let req: Value = serde_json::from_slice(&fs::read(&out_file).unwrap()).unwrap();
    assert_eq!(req["schema_version"], "host_requirements.v1");
    assert_eq!(req["required_sections"], json!(["resource_heap"]));
    assert_eq!(req["missing_sections"], json!(["resource_heap"]));
    assert!(!req["heap_sites"].as_array().unwrap().is_empty());
    assert!(!req["host_fields"].as_array().unwrap().is_empty());
    assert_eq!(req["template"]["schema_version"], "domain_contract.v1");
    assert!(req["template"]["resource_heap"]["valid_length"].is_null());

    // 2. The two direct reads and the static output all need host extents.
    let res = cli()
        .args(["contract-template", "--dxil"])
        .arg(&bindless)
        .arg("--contracts")
        .arg(root.join("examples/sm66/heap2.json"))
        .output()
        .unwrap();
    assert_eq!(res.status.code(), Some(0), "{res:?}");
    let diffed: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(diffed["required_sections"], json!(["resource_heap"]));
    assert_eq!(diffed["missing_sections"], json!(["resource_heap"]));
    let mut complete: Value =
        serde_json::from_str(include_str!("../../../examples/sm66/heap2.json")).unwrap();
    complete["resource_heap"]["valid_length"] = json!(3);
    complete["resource_heap"]["slots"]
        .as_array_mut()
        .unwrap()
        .push(json!({"slot":2, "resource_name":"dst",
        "view_kind":"UAV","format":"raw","element_stride":1,"base_offset_bytes":0,
        "initialized":true,"byte_length":4,"writable":true,"allocation_id":"output"}));
    let res = cli()
        .args(["contract-template", "--dxil"])
        .arg(&bindless)
        .arg("--contracts")
        .arg(t.put("complete.json", &complete.to_string()))
        .output()
        .unwrap();
    assert!(res.status.success(), "{res:?}");
    let diffed: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(diffed["missing_sections"], json!([]));

    // 3. Fail-closed: feeding either host_requirements.v1 or the unfilled template to --contracts exits 3.
    let raw_template = t.put("unfilled_template.json", &req["template"].to_string());
    for bad_contract in [&out_file, &raw_template] {
        let receipt = t.dir("must_not_exist.json");
        let check = cli()
            .args(["verify-dxil", "--dxil"])
            .arg(&bindless)
            .arg("--contracts")
            .arg(bad_contract)
            .arg("--receipt-out")
            .arg(&receipt)
            .output()
            .unwrap();
        assert_eq!(check.status.code(), Some(3), "{check:?}");
        assert!(!receipt.exists());
    }

    // 4. DXR library emits raytracing template and reports partial contract gaps (missing acceleration_structure).
    let res = cli()
        .args(["contract-template", "--dxil"])
        .arg(&ray)
        .output()
        .unwrap();
    assert_eq!(res.status.code(), Some(0), "{res:?}");
    let ray_req: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(ray_req["required_sections"], json!(["raytracing"]));
    assert_eq!(ray_req["missing_sections"], json!(["raytracing"]));
    assert!(ray_req["exports"].is_object());

    let mut partial: Value = serde_json::from_slice(
        &fs::read(root.join("examples/frontier/raytracing/domain.json")).unwrap(),
    )
    .unwrap();
    partial["raytracing"]["acceleration_structure"] = Value::Null;
    let partial_path = t.put("partial_rt.json", &partial.to_string());
    let res = cli()
        .args(["contract-template", "--dxil"])
        .arg(&ray)
        .arg("--contracts")
        .arg(&partial_path)
        .output()
        .unwrap();
    assert_eq!(res.status.code(), Some(0), "{res:?}");
    let ray_diff: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(
        ray_diff["missing_sections"],
        json!(["raytracing.acceleration_structure"])
    );

    // 5. A static write requires an extent even without direct heap indexing.
    let res = cli()
        .args(["contract-template", "--dxil"])
        .arg(&writer)
        .output()
        .unwrap();
    assert!(res.status.success(), "{res:?}");
    let req: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(req["required_sections"], json!(["resource_heap"]));
    assert_eq!(
        req["template"]["resource_heap"]["slots"][0]["resource_name"],
        "dst"
    );
    let res = cli()
        .args(["contract-template", "--dxil"])
        .arg(&plain)
        .output()
        .unwrap();
    assert_eq!(res.status.code(), Some(0), "{res:?}");
    let plain_req: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(plain_req["required_sections"], json!([]));
    assert!(plain_req["template"].is_null());

    // 6. verify-dxil automatically attaches host_requirements for bindless and omits it for ordinary CS.
    let bindless_receipt = t.dir("bindless_receipt.json");
    let mut cmd = cli();
    cmd.args(["verify-dxil", "--dxil"])
        .arg(&bindless)
        .args([
            "--passes",
            "pass1,pass2,pass3",
            "--solver",
            "z3",
            "--receipt-out",
        ])
        .arg(&bindless_receipt);
    export_queries(&mut cmd, "bindless-req");
    let res = cmd.output().unwrap();
    assert_eq!(res.status.code(), Some(2), "{res:?}");
    let rec: Value = serde_json::from_slice(&fs::read(&bindless_receipt).unwrap()).unwrap();
    let attached: Value = serde_json::from_str(
        rec["inputs"]["extra_artifacts"]["host_requirements"]
            .as_str()
            .expect("host_requirements in extra_artifacts"),
    )
    .unwrap();
    assert_eq!(attached["schema_version"], "host_requirements.v1");
    assert_eq!(attached["missing_sections"], json!(["resource_heap"]));

    // 7. Corrupted or missing DXIL exits 3.
    let corrupt = t.put("corrupt.dxil", "not-a-dxil-container");
    for bad in [&corrupt, &t.dir("absent.dxil")] {
        let res = cli()
            .args(["contract-template", "--dxil"])
            .arg(bad)
            .output()
            .unwrap();
        assert_eq!(res.status.code(), Some(3), "{res:?}");
    }
}

#[test]
fn prefix_witness_recovers_pre_gap_violation_without_discharging_coverage() {
    let t = Tree::new();
    let src = repo_root().join("examples/sm66/cooperation.hlsl");
    for (flag, expected_code, expected_verdict, expect_prefix_violation) in [
        ("GAP_BAD=1", 1, "VIOLATION", true),
        ("GAP=1", 2, "UNKNOWN", false),
        ("GAP_SUFFIX=1", 2, "UNKNOWN", false),
    ] {
        let dxil = compile_hlsl(
            &t,
            &format!("{}.dxil", flag.split('=').next().unwrap()),
            "cs_6_6",
            Some("main"),
            &src,
            &[flag],
        );
        let receipt = t.dir(&format!("{}.json", flag.split('=').next().unwrap()));
        let mut cmd = cli();
        cmd.args(["verify-dxil", "--dxil"])
            .arg(&dxil)
            .args([
                "--passes",
                "pass1,pass2,pass3",
                "--solver",
                "z3",
                "--receipt-out",
            ])
            .arg(&receipt);
        export_queries(&mut cmd, flag.split('=').next().unwrap());
        let res = cmd.output().unwrap();
        assert_eq!(res.status.code(), Some(expected_code), "{flag}: {res:?}");
        let doc: Value = serde_json::from_slice(&fs::read(&receipt).unwrap()).unwrap();
        assert_eq!(doc["verdict"], expected_verdict, "{doc}");
        let obs = doc["obligations"].as_array().unwrap();
        assert!(
            obs.iter()
                .any(|o| o["check_id"] == "pass3.coverage" && o["verdict"] == "UNKNOWN"),
            "{flag}: pass3.coverage UNKNOWN must never be discharged: {doc}"
        );
        let prefix_hit = obs.iter().find(|o| {
            o["check_id"] == "pass3.domain.udiv"
                && o["verdict"] == "VIOLATION"
                && o["counterexample"]["scope"] == "read_only_prefix"
        });
        assert_eq!(
            prefix_hit.is_some(),
            expect_prefix_violation,
            "{flag}: {doc}"
        );
    }
}

#[test]
fn smt_connective_and_depth_input_boundaries() {
    // Verify shared connective arity and 4096-depth limit end-to-end.
    assert!(
        validate_portable_smt2("(set-logic QF_BV)\n(assert (and true false))\n(check-sat)\n")
            .is_empty()
    );
    assert!(
        !validate_portable_smt2("(set-logic QF_BV)\n(assert (and true))\n(check-sat)\n").is_empty()
    );
    assert!(!validate_portable_smt2("(set-logic QF_BV)\n(assert (or))\n(check-sat)\n").is_empty());

    let deep_fail = format!("{}true{}", "(not ".repeat(4097), ")".repeat(4097));
    assert!(!validate_portable_smt2(&format!(
        "(set-logic QF_BV)\n(assert {deep_fail})\n(check-sat)\n"
    ))
    .is_empty());

    let t = Tree::new();
    let contract = t.put(
        "deep.json",
        &json!({
            "schema_version": "domain_contract.v1",
            "contract_set_id": "depth_limit",
            "symbols": [{"name": "lane", "ty": "u32", "binding_source": "tid_x"}],
            "contracts": [{"contract_id": "deep", "expression": "lane == 0", "smt2_expr": deep_fail}],
            "vacuity_guard": {"canonical_witness": {"lane": 0}}
        })
        .to_string(),
    );
    let receipt = t.dir("deep_receipt.json");
    let res = cli()
        .args(["verify-wgsl", "--wgsl"])
        .arg(repo_root().join("examples/wgsl/safe.wgsl"))
        .arg("--contracts")
        .arg(&contract)
        .arg("--receipt-out")
        .arg(&receipt)
        .output()
        .unwrap();
    assert_eq!(res.status.code(), Some(3), "{res:?}");
    assert!(!receipt.exists());
}
