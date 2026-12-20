use std::path::Path;
use std::process::Command;

#[test]
fn malformed_cbv_maps_are_rejected_before_dxil_io() {
    for value in [
        "0",
        "0:1",
        "0=",
        "=1",
        "2=3=4",
        "+1=2",
        "3=-2",
        "0=0x10",
        "1=4294967296",
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
            .args([
                "verify-dxil",
                "--dxil",
                "absent.dxil",
                "--compare-dxil",
                "other.dxil",
            ])
            .args(["--remap-cbv-space", value, "--receipt-out", "unused.json"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(3), "{value}");
        assert!(String::from_utf8_lossy(&out.stderr).contains("FROM=TO"));
    }
}

#[test]
fn validator_timeout_reaches_the_cli_receipt() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../passes/tests/fixtures/raw_paths.dxil");
    let receipt =
        std::env::temp_dir().join(format!("sv-validator-timeout-{}.json", std::process::id()));
    let output = Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
        .args(["verify-dxil", "--dxil"])
        .arg(fixture)
        .args(["--passes", "pass1", "--receipt-out"])
        .arg(&receipt)
        .env("SV_DXIL_VALIDATOR_TIMEOUT_MS", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let data: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&receipt).unwrap()).unwrap();
    std::fs::remove_file(receipt).unwrap();
    assert_eq!(data["verdict"], "TIMEOUT");
    let obligation = data["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|ob| ob["check_id"] == "pass1.dxil.validator")
        .unwrap();
    assert_eq!(obligation["verdict"], "TIMEOUT");
    assert!(obligation["detail"].as_str().unwrap().contains("1 ms"));
}

#[test]
fn unavailable_validator_does_not_certify_the_module() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../passes/tests/fixtures/raw_paths.dxil");
    let dir = std::env::temp_dir().join(format!("sv-missing-validator-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let receipt = dir.join("receipt.json");
    let output = Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
        .args(["verify-dxil", "--dxil"])
        .arg(fixture)
        .arg("--dxil-dll")
        .arg(dir.join("absent.dll"))
        .args(["--passes", "pass1", "--receipt-out"])
        .arg(&receipt)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .unwrap();
    assert!(
        receipt.is_file(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let data: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&receipt).unwrap()).unwrap();
    let validator = data["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|ob| ob["check_id"] == "pass1.dxil.validator")
        .unwrap();
    assert_eq!(validator["verdict"], "NOT_EXECUTED", "{data}");
    std::fs::remove_file(receipt).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn dxil_reports_unwritable_ir_dump_and_conflicting_pass4_targets() {
    use std::{path::Path, process::Command};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixture = root.join("crates/passes/tests/fixtures/raw_paths.dxil");
    let receipt = std::env::temp_dir().join(format!("dx-dump-{}.json", std::process::id()));
    for (options, code, diagnostic) in [
        (vec!["--dump-ir-out", "."], 2, "Cannot write DXIL IR"),
        (
            vec![
                "--compare-dxil",
                "unused.dxil",
                "--assert-output",
                "uav_words[8..11] == 0",
            ],
            3,
            "--compare-dxil",
        ),
        (
            vec!["--assert-output", "uav_word[0] == 0"],
            3,
            "--contracts",
        ),
        (
            vec![
                "--assert-output",
                "uav_words[3..2] == 0",
                "--contracts",
                "missing.json",
            ],
            3,
            "--assert-output",
        ),
        (
            vec![
                "--assert-output",
                "uav_word[1] == 0",
                "--contracts",
                "missing.json",
                "--passes",
                "pass1",
            ],
            3,
            "requires pass4",
        ),
        (vec!["--remap-cbv-space", "0=1"], 3, "--compare-dxil"),
        (
            vec![
                "--compare-dxil",
                "unused.dxil",
                "--remap-cbv-space",
                "0=1",
                "--remap-cbv-space",
                "0=2",
            ],
            3,
            "Duplicate CBV source",
        ),
        (
            vec![
                "--compare-dxil",
                "unused.dxil",
                "--remap-cbv-space",
                "0=1",
                "--remap-cbv-space",
                "2=1",
            ],
            3,
            "Duplicate CBV target",
        ),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
            .current_dir(&root)
            .args(["verify-dxil", "--dxil"])
            .arg(&fixture)
            .args(options)
            .arg("--receipt-out")
            .arg(&receipt)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(code));
        assert!(String::from_utf8_lossy(&out.stderr).contains(diagnostic));
        assert!(!receipt.exists());
    }
}
