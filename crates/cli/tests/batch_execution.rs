use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};

const FLAGS: [&str; 4] = [
    "--enable-sep-heap",
    "--enable-symmetry",
    "--enable-barrier-perm",
    "--enable-k-induction",
];

#[cfg(windows)]
#[test]
fn cancelling_mixed_batch_releases_native_solver_and_java() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let python = sv_ir::ResolvedToolchain::resolve(None, &Default::default())
        .python_bin
        .expect("Python required");
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("batch-cancel-{}-{nonce}", std::process::id()));
    let proc = Command::new(python)
        .current_dir(&root)
        .args([
            "-I",
            "-B",
            "scripts/test_batch_execution_cancel.py",
            env!("CARGO_BIN_EXE_shader-verifier"),
        ])
        .arg(&dir)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .unwrap();
    assert!(
        proc.status.success(),
        "{}",
        String::from_utf8_lossy(&proc.stderr)
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn protocol_rejects_shader_options_and_duplicate_constants() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = std::env::temp_dir().join(format!("batch-invalid-{}.json", std::process::id()));
    for invalid in [
        vec!["--enable-sep-heap"],
        vec!["--enable-barrier-perm"],
        vec!["--enable-k-induction"],
        vec!["--barrier-contract", "missing.json"],
        vec!["--const", "MaxFences=2", "--const", "MaxFences=3"],
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
            .current_dir(&root)
            .args([
                "protocol",
                "--model",
                "protocols/templates/UERenderResourceFence.json",
            ])
            .args(invalid)
            .arg("--receipt-out")
            .arg(&out)
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(3));
        assert!(!out.exists());
    }
}

#[test]
fn concurrent_mixed_batch_matches_standalone_and_serial_receipts() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = std::env::temp_dir().join(format!("batch-mixed-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let shader = [
        "verify-spirv",
        "--spv",
        "crates/passes/tests/fixtures/nested_sample.spv",
        "--entry",
        "main",
        "--passes",
        "pass1,pass2,pass3",
        "--solver",
        "z3",
    ];
    let proto = [
        "protocol",
        "--model",
        "protocols/controls/TransientStep1RecoverStep2.json",
        "--mode",
        "bmc",
        "--bmc-depth",
        "2",
        "--solver",
        "z3",
    ];
    let mut jobs = Vec::new();
    let mut expected = Vec::new();
    let mut codes = Vec::new();
    for (id, args, direct_flags) in [
        ("shader", shader.as_slice(), FLAGS.as_slice()),
        ("protocol", proto.as_slice(), &["--enable-symmetry"][..]),
    ] {
        let receipt = dir.join(format!("{id}.json"));
        let mut child_args = args.to_vec();
        child_args.extend(["--receipt-out", receipt.to_str().unwrap()]);
        let status = Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
            .current_dir(&root)
            .args(&child_args)
            .args(direct_flags)
            .arg("--deterministic")
            .output()
            .unwrap();
        codes.push(status.status.code().unwrap());
        let raw = fs::read(&receipt).unwrap();
        let record: Value = serde_json::from_slice(&raw).unwrap();
        assert!(record["smt_queries_dispatched"].as_u64().unwrap() > 0);
        if id == "protocol" {
            assert_eq!(record["verdict"], "VIOLATION");
        }
        expected.push((receipt.clone(), raw));
        jobs.push(json!({"id":id,"args":child_args}));
    }
    let manifest = dir.join("jobs.json");
    let summary = dir.join("summary.json");
    fs::write(&manifest, serde_json::to_vec(&jobs).unwrap()).unwrap();
    let mut summaries = Vec::new();
    for workers in ["1", "2", "2"] {
        for (path, _) in &expected {
            fs::remove_file(path).unwrap();
        }
        let result = Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
            .current_dir(&root)
            .args(["batch", "--jobs", workers, "--manifest"])
            .arg(&manifest)
            .arg("--summary-out")
            .arg(&summary)
            .args(FLAGS)
            .arg("--deterministic")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        for (path, bytes) in &expected {
            assert_eq!(&fs::read(path).unwrap(), bytes);
        }
        let raw = fs::read(&summary).unwrap();
        let body: Value = serde_json::from_slice(&raw).unwrap();
        for (i, code) in codes.iter().enumerate() {
            assert_eq!(body["jobs"][i]["exit_code"], *code);
        }
        summaries.push(raw);
    }
    assert!(summaries.windows(2).all(|p| p[0] == p[1]));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn adaptive_light_heavy_batch_preserves_order_and_honors_job_timeout() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("adaptive-batch-{}-{nonce}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();

    // Mix two "heavy" SPIR-V jobs (above forced 256-byte threshold) with two "light" protocol jobs
    // in interleaved order to verify light+heavy two-phase Rayon execution preserves manifest order
    // and produces byte-identical receipts vs serial (--jobs 1).
    let r0 = dir.join("j0.json");
    let r1 = dir.join("j1.json");
    let r2 = dir.join("j2.json");
    let r3 = dir.join("j3.json");
    let jobs = json!([
        {
            "id": "heavy_0",
            "args": [
                "verify-spirv", "--spv", "crates/passes/tests/fixtures/nested_sample.spv",
                "--entry", "main", "--passes", "pass1,pass2,pass3", "--solver", "z3",
                "--receipt-out", r0.to_str().unwrap()
            ]
        },
        {
            "id": "light_1",
            "args": [
                "protocol", "--model", "protocols/controls/TransientStep1RecoverStep2.json",
                "--mode", "bmc", "--bmc-depth", "2", "--solver", "z3",
                "--receipt-out", r1.to_str().unwrap()
            ]
        },
        {
            "id": "heavy_2",
            "args": [
                "verify-spirv", "--spv", "crates/passes/tests/fixtures/nested_sample.spv",
                "--entry", "main", "--passes", "pass1,pass2,pass3", "--solver", "z3",
                "--receipt-out", r2.to_str().unwrap()
            ]
        },
        {
            "id": "light_3",
            "args": [
                "protocol", "--model", "protocols/controls/TransientStep1RecoverStep2.json",
                "--mode", "bmc", "--bmc-depth", "2", "--solver", "z3",
                "--receipt-out", r3.to_str().unwrap()
            ]
        }
    ]);
    let manifest = dir.join("manifest.json");
    let sum_serial = dir.join("summary_serial.json");
    let sum_adaptive = dir.join("summary_adaptive.json");
    fs::write(&manifest, serde_json::to_vec(&jobs).unwrap()).unwrap();

    let serial = Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
        .current_dir(&root)
        .args([
            "batch",
            "--jobs",
            "1",
            "--job-timeout-ms",
            "30000",
            "--manifest",
        ])
        .arg(&manifest)
        .arg("--summary-out")
        .arg(&sum_serial)
        .args(FLAGS)
        .arg("--deterministic")
        .output()
        .unwrap();
    assert!(
        serial.status.success(),
        "{}",
        String::from_utf8_lossy(&serial.stderr)
    );
    let serial_receipts: Vec<Vec<u8>> = [&r0, &r1, &r2, &r3]
        .iter()
        .map(|p| fs::read(p).unwrap())
        .collect();
    let serial_sum = fs::read(&sum_serial).unwrap();

    for p in [&r0, &r1, &r2, &r3] {
        fs::remove_file(p).unwrap();
    }

    let adaptive = Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
        .current_dir(&root)
        .env("SV_BATCH_HEAVY_BYTES", "256")
        .args([
            "batch",
            "--jobs",
            "4",
            "--job-timeout-ms",
            "30000",
            "--manifest",
        ])
        .arg(&manifest)
        .arg("--summary-out")
        .arg(&sum_adaptive)
        .args(FLAGS)
        .arg("--deterministic")
        .output()
        .unwrap();
    assert!(
        adaptive.status.success(),
        "{}",
        String::from_utf8_lossy(&adaptive.stderr)
    );
    for (p, exp) in [&r0, &r1, &r2, &r3].iter().zip(&serial_receipts) {
        assert_eq!(&fs::read(p).unwrap(), exp);
    }
    assert_eq!(fs::read(&sum_adaptive).unwrap(), serial_sum);
    let parsed_sum: Value = serde_json::from_slice(&serial_sum).unwrap();
    let ids: Vec<&str> = parsed_sum["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|j| j["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["heavy_0", "light_1", "heavy_2", "light_3"]);

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn audit_batch_checks_summary_collisions_and_explicit_zero_deadline() {
    let dir = std::env::temp_dir().join(format!("batch-contracts-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let receipt = dir.join("receipt.json");
    let manifest = dir.join("jobs.json");
    let job = json!([{"id":"one","args":["verify-spirv","--spv",
        "crates/passes/tests/fixtures/nested_sample.spv", "--passes","pass1",
        "--solver","z3","--receipt-out",receipt]}]);
    fs::write(&manifest, serde_json::to_vec(&job).unwrap()).unwrap();
    let run = |summary: &Path| {
        Command::new(env!("CARGO_BIN_EXE_shader-verifier"))
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
            .env("SV_JOB_TIMEOUT_MS", "1")
            .args([
                "batch",
                "--deterministic",
                "--job-timeout-ms",
                "0",
                "--manifest",
            ])
            .arg(&manifest)
            .arg("--summary-out")
            .arg(summary)
            .output()
            .unwrap()
    };
    let ok = run(&dir.join("summary.json"));
    assert!(ok.status.success());
    let contents = fs::read(&receipt).unwrap();
    let value: Value = serde_json::from_slice(&contents).unwrap();
    assert_eq!(value["verdict"], "PROVEN");
    let conflict = run(&receipt);
    assert_eq!(conflict.status.code(), Some(3));
    assert_eq!(fs::read(&receipt).unwrap(), contents);
    fs::remove_dir_all(dir).unwrap();
}
