#![forbid(unsafe_code)]
#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};
use support::Tree;
use sv_ir::sha256_hex;
#[cfg(not(target_os = "macos"))]
use sv_readback::GpuReadbackReceipt;
use sv_readback::ReproReadbackPlan;

const EXE: &str = env!("CARGO_BIN_EXE_shader-verifier");

fn run(cmd: &mut Command, code: i32) {
    let out = cmd.output().unwrap();
    assert_eq!(out.status.code(), Some(code), "{cmd:?} {out:?}");
}

fn repro(tree: &Tree, mode: &str, folder: &str) -> Command {
    let mut cmd = Command::new(EXE);
    cmd.args(["repro-readback", "--mode", mode, "--receipt"])
        .arg(tree.dir("source.json"))
        .arg("--old-shader")
        .arg(tree.dir("a.dxil"))
        .arg("--new-shader")
        .arg(tree.dir("b.dxil"))
        .arg("--out-dir")
        .arg(tree.dir(folder))
        .arg("--deterministic");
    cmd
}

fn plan(folder: &Path) -> ReproReadbackPlan {
    serde_json::from_slice(&fs::read(folder.join("repro_plan.json")).unwrap()).unwrap()
}

#[cfg(windows)]
#[test]
fn pass4_counterexample_reproduces_on_the_probed_device() {
    use sv_ir::profile::{ResolvedToolchain, ToolOverrides};
    use sv_readback::{ensure_gpu_helper, probe_gpu_adapter, ReadbackError, ReadbackVerdict};

    let tree = Tree::new();
    let tools = ResolvedToolchain::resolve(None, &ToolOverrides::default());
    let dxc = tools.dxc_bin.as_ref().unwrap();
    let src = tree.put(
        "pair.hlsl",
        r#"
        cbuffer CB : register(b0) { uint key; };
        ByteAddressBuffer src : register(t0);
        RWByteAddressBuffer dst : register(u0);
        [numthreads(1,1,1)] void main() {
            uint x = src.Load(0);
            [unroll] for (uint i = 0; i < 15; ++i) dst.Store(4*i, 0);
            dst.Store(60, (key == 37 && x == 123) ? 7u + DELTA : x);
        }
    "#,
    );
    for (name, flag) in [("a.dxil", "DELTA=0u"), ("b.dxil", "DELTA=1u")] {
        run(
            Command::new(dxc)
                .args(["-T", "cs_6_0", "-E", "main", "-D", flag, "-Fo"])
                .arg(tree.dir(name))
                .arg(&src),
            0,
        );
    }
    let contract = tree.put("domain.json",r#"{"schema_version":"domain_contract.v1","contract_set_id":"repro","symbols":[],"contracts":[]}"#);
    run(
        Command::new(EXE)
            .args(["verify-dxil", "--dxil"])
            .arg(tree.dir("a.dxil"))
            .arg("--compare-dxil")
            .arg(tree.dir("b.dxil"))
            .arg("--contracts")
            .arg(contract)
            .args([
                "--passes",
                "pass4",
                "--comparison",
                "bit-exact",
                "--solver",
                "z3",
                "--deterministic",
                "--receipt-out",
            ])
            .arg(tree.dir("source.json")),
        1,
    );
    let raw = fs::read(tree.dir("source.json")).unwrap();
    let evidence: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(evidence["verdict"], "VIOLATION");
    let ob = evidence["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["verdict"] == "VIOLATION")
        .unwrap();
    let witness = &ob["counterexample"];
    assert_eq!(witness["cbv_s0_b0_r0_c0"], 37);
    assert_eq!(witness["raw_srv_u0"], 123);
    assert_eq!(
        (witness["raw_srv_w0"].as_f64().unwrap() as f32).to_bits(),
        123
    );
    let dry = tree.dir("dry");
    run(repro(&tree, "dx12-compute", "dry").arg("--dry-run"), 0);
    run(
        repro(&tree, "dx12-compute", "repeat").args([
            "--dry-run",
            "--check-id",
            ob["check_id"].as_str().unwrap(),
        ]),
        0,
    );
    for file in ["cbv.bin", "input.bin", "repro_plan.json"] {
        assert_eq!(
            fs::read(dry.join(file)).unwrap(),
            fs::read(tree.dir("repeat").join(file)).unwrap()
        );
    }
    let initial = plan(&dry);
    assert_eq!(
        initial.schema_version,
        sv_readback::READBACK_REPRO_PLAN_SCHEMA
    );
    assert_eq!(initial.source_receipt_sha256, sha256_hex(&raw));
    assert!(!initial.executed && initial.readback_verdict.is_none());
    assert!(!dry.join("readback_receipt.json").exists());
    for (name, len, value, sha) in [
        ("cbv.bin", 256, 37u32, initial.cbv_sha256),
        ("input.bin", 16, 123, initial.input_sha256),
    ] {
        let mut expected = vec![0; len];
        expected[..4].copy_from_slice(&value.to_le_bytes());
        assert_eq!(fs::read(dry.join(name)).unwrap(), expected);
        assert_eq!(sha.unwrap(), sha256_hex(&expected));
    }

    let hardware = match ensure_gpu_helper(&tools)
        .and_then(|h| probe_gpu_adapter(&h.exe_path, false))
    {
        Ok(adapter) if adapter.device_kind == "HW_GPU" && adapter.d3d12_available => Some(adapter),
        Ok(_) | Err(ReadbackError::DeviceUnavailable(_)) => None,
        Err(e) => panic!("adapter probe failed: {e}"),
    };
    run(
        &mut repro(&tree, "dx12-compute", "live"),
        if hardware.is_some() { 1 } else { 2 },
    );
    let live = tree.dir("live");
    let result = plan(&live);
    let gpu_bytes = fs::read(live.join("readback_receipt.json")).unwrap();
    let gpu: GpuReadbackReceipt = serde_json::from_slice(&gpu_bytes).unwrap();
    assert_eq!(result.readback_receipt_sha256, Some(sha256_hex(&gpu_bytes)));
    assert_eq!(result.readback_verdict, Some(gpu.body.verdict));
    assert_eq!(gpu.body.cbv_sha256, result.cbv_sha256);
    assert_eq!(gpu.body.input_sha256, result.input_sha256);
    assert!(!gpu.body.bindings.allow_warp);
    if let Some(adapter) = hardware {
        assert!(result.executed && gpu.body.dual_sentinel_passed);
        assert_eq!(gpu.body.verdict, ReadbackVerdict::Violation);
        assert_eq!(gpu.body.adapter_name, adapter.adapter_name);
        assert_ne!(gpu.body.adapter_name, "NONE");
        assert_eq!(gpu.body.adapter_luid, Some(adapter.adapter_luid));
        assert_eq!(gpu.body.device_kind, "HW_GPU");
        assert_eq!(gpu.body.mismatch_count, 1);
        let mismatch = gpu.body.first_mismatch.unwrap();
        assert_eq!(mismatch.word_index, 15);
        assert_eq!(mismatch.old_u32_hex, "0x00000007");
        assert_eq!(mismatch.new_u32_hex, "0x00000008");
    } else {
        assert!(!result.executed);
        assert_eq!(gpu.body.verdict, ReadbackVerdict::NotExecuted);
    }
    tree.put("a.dxil", "tampered");
    run(repro(&tree, "dx12-compute", "tampered").arg("--dry-run"), 3);
    assert!(!tree.dir("tampered").exists());
}

fn fixture(tree: &Tree, witness: Value) -> Value {
    tree.put("a.dxil", "a");
    tree.put("b.dxil", "b");
    json!({
        "schema_version":"evidence_receipt.v1", "unit_id":"pair",
        "inputs":{"input_sha256":sha256_hex(b"a"),"compare_input_sha256":sha256_hex(b"b")},
        "obligations":[
            {"check_id":"empty","verdict":"VIOLATION","counterexample":{}},
            {"check_id":"diff","verdict":"VIOLATION","counterexample":witness}
        ]
    })
}

#[test]
fn rejects_invalid_evidence_and_file_aliases_before_writing() {
    let tree = Tree::new();
    let valid = fixture(&tree, json!({"ubo_s0_b0_0":1}));
    let mut proven = valid.clone();
    proven["obligations"][1]["verdict"] = json!("PROVEN");
    let mut wrong = valid.clone();
    wrong["schema_version"] = json!("wrong");
    let mut changed = valid.clone();
    changed["inputs"]["compare_input_sha256"] = json!(sha256_hex(b"other"));
    let mut extra = valid.clone();
    extra["inputs"]["extra_artifacts"] = json!({"dxbc_sha256":sha256_hex(b"other")});
    for doc in [
        proven,
        wrong,
        changed,
        extra,
        fixture(&tree, json!({"ubo_s0_b3_0_f0":1,"opaque_x":2})),
        fixture(&tree, json!({"tid_x":1})),
        fixture(&tree, json!({"ubo_s0_b0_0":1,"cbv_s0_b0_r0_c0":2})),
        fixture(&tree, json!({"raw_srv_u1":1,"buf_s0_b0_1":2})),
        fixture(&tree, json!({"raw_srv_u0":1,"tid_z":65535})),
        fixture(&tree, json!({"raw_srv_u0":1,"tid_z":2,"gtid_z":1})),
        fixture(&tree, json!({"ubo_s0_b0_16384":1})),
        fixture(&tree, json!({"buf_s0_b0_18446744073709551615_c1":1})),
    ] {
        tree.put("source.json", &doc.to_string());
        run(repro(&tree, "dx12-compute", "out").arg("--dry-run"), 3);
        assert!(!tree.dir("out").exists());
    }
    tree.put("source.json", &valid.to_string());
    for id in ["empty", "missing"] {
        run(
            repro(&tree, "dx12-compute", "out").args(["--dry-run", "--check-id", id]),
            3,
        );
    }
    fs::create_dir(tree.dir("alias")).unwrap();
    fs::hard_link(tree.dir("a.dxil"), tree.dir("alias/cbv.bin")).unwrap();
    run(repro(&tree, "dx12-compute", "alias").arg("--dry-run"), 3);
    run(
        repro(&tree, "dx12-compute", "source.json").arg("--dry-run"),
        3,
    );
    assert_eq!(fs::read(tree.dir("a.dxil")).unwrap(), b"a");
    assert_eq!(
        fs::read_to_string(tree.dir("source.json")).unwrap(),
        valid.to_string()
    );
}

#[test]
fn dispatch_covers_thread_and_dry_run_needs_no_helper() {
    let tree = Tree::new();
    let doc = fixture(
        &tree,
        json!({"gtid_x":4,"sv_tid_y":2,"dx_tid_93_2":1,"buf_s0_b0_0":true,"opaque":0}),
    );
    tree.put("source.json", &doc.to_string());
    run(
        repro(&tree, "dx11-compute", "out")
            .args(["--dry-run", "--gpu-helper-bin"])
            .arg(tree.dir("missing")),
        0,
    );
    let out = tree.dir("out");
    assert_eq!(plan(&out).dispatch, [5, 3, 2]);
    assert_eq!(plan(&out).unmapped_symbols, ["opaque"]);
    assert!(!out.join("cbv.bin").exists());
    for dims in ["4,3,2", "65536,3,2", "0,1,1"] {
        run(
            repro(&tree, "dx11-compute", "bad").args(["--dry-run", "--dispatch", dims]),
            3,
        );
    }
    run(
        repro(&tree, "dx11-compute", "more").args(["--dry-run", "--dispatch", "6,3,3"]),
        0,
    );
    assert_eq!(plan(&tree.dir("more")).dispatch, [6, 3, 3]);
}

#[cfg(not(target_os = "macos"))]
#[test]
fn unavailable_backends_leave_a_sealed_not_executed_receipt() {
    let tree = Tree::new();
    let doc = fixture(&tree, json!({"fxc_cb0_0_x":"#x80000000"}));
    tree.put("source.json", &doc.to_string());
    for mode in ["metal", "dx12-compute"] {
        run(
            repro(&tree, mode, mode)
                .arg("--gpu-helper-bin")
                .arg(tree.dir("missing")),
            2,
        );
        let folder = tree.dir(mode);
        let result = plan(&folder);
        assert!(!result.executed);
        let receipt: GpuReadbackReceipt =
            serde_json::from_slice(&fs::read(folder.join("readback_receipt.json")).unwrap())
                .unwrap();
        assert_eq!(
            result.readback_verdict,
            Some(sv_readback::ReadbackVerdict::NotExecuted)
        );
        assert_eq!(receipt.body.verdict, result.readback_verdict.unwrap());
        assert!(!receipt.body.bindings.allow_warp);
    }
}

#[test]
fn failed_helper_cannot_masquerade_as_a_successful_repro() {
    let tree = Tree::new();
    let doc = fixture(&tree, json!({"raw_srv_u0": 9}));
    tree.put("source.json", &doc.to_string());
    // The CLI executable rejects the helper probe protocol without using a device.
    run(
        repro(&tree, "dx12-compute", "failed").args(["--gpu-helper-bin", EXE]),
        2,
    );
    let folder = tree.dir("failed");
    let result = plan(&folder);
    assert!(!result.executed);
    let bytes = fs::read(folder.join("readback_receipt.json")).unwrap();
    let receipt: sv_readback::GpuReadbackReceipt = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(result.readback_receipt_sha256, Some(sha256_hex(&bytes)));
    assert_eq!(
        receipt.body.verdict,
        sv_readback::ReadbackVerdict::ToolError
    );
    assert_eq!(result.readback_verdict, Some(receipt.body.verdict));
}
