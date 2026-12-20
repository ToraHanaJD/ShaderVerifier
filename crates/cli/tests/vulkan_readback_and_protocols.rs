#![forbid(unsafe_code)]
#[path = "../../engines/tests/support/mod.rs"]
mod support;

use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::OnceLock,
};
use support::Tree;
use sv_ir::{sha256_hex, ResolvedToolchain};
use sv_readback::{
    ensure_vulkan_helper, existing_vulkan_helper, probe_gpu_adapter, GpuReadbackReceipt,
    ReadbackError,
};
use sv_wgsl_frontend::compile_wgsl;

const EXE: &str = env!("CARGO_BIN_EXE_shader-verifier");

fn run(cmd: &mut Command, code: i32) -> Output {
    let out = cmd.output().unwrap();
    assert_eq!(out.status.code(), Some(code), "{cmd:?} {out:?}");
    out
}

fn read(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn receipt(path: impl AsRef<Path>) -> Value {
    let bytes = fs::read(path).unwrap();
    let sealed: GpuReadbackReceipt = serde_json::from_slice(&bytes).unwrap();
    assert!(sealed.verify_digest().unwrap());
    eprintln!(
        "{:?} {:?} {} dual_sentinel_passed={}",
        sealed.body.mode,
        sealed.body.verdict,
        sealed.body.device_kind,
        sealed.body.dual_sentinel_passed
    );
    serde_json::from_slice(&bytes).unwrap()
}

fn helper() -> &'static Path {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        let tc = ResolvedToolchain::default();
        let built = ensure_vulkan_helper(&tc).unwrap();
        assert_eq!(existing_vulkan_helper(&tc).as_ref(), Some(&built.exe_path));
        let mut source = b"sv_vk_readback.v1\0".to_vec();
        source.extend_from_slice(include_bytes!("../../readback/native/sv_vk_readback.cpp"));
        assert_eq!(built.source_hash16, &sha256_hex(&source)[..16]);
        built.exe_path
    })
}

fn hardware() -> bool {
    match probe_gpu_adapter(helper(), false) {
        Ok(adapter) => {
            assert_eq!(adapter.device_kind, "HW_GPU");
            assert!(
                adapter.vulkan_available && !adapter.d3d11_available && !adapter.d3d12_available
            );
            assert_eq!(adapter.adapter_luid.len(), 16);
            assert!(adapter
                .adapter_luid
                .bytes()
                .all(|v| v.is_ascii_hexdigit() && !v.is_ascii_uppercase()));
            assert!(
                adapter.driver_version.starts_with("vk")
                    && adapter.driver_version.contains("/drv0x")
            );
            true
        }
        Err(ReadbackError::DeviceUnavailable(_)) => false,
        Err(error) => panic!("Vulkan probe failed: {error}"),
    }
}

fn shader(t: &Tree, name: &str, body: &str) -> Vec<u8> {
    let src = format!(
        r#"
        @group(0) @binding(0) var<uniform> key: u32;
        @group(0) @binding(1) var<storage, read> src: array<u32, 4>;
        @group(0) @binding(2) var<storage, read_write> dst: array<u32, 16>;
        @compute @workgroup_size(16)
        fn resolve_payload(@builtin(local_invocation_id) tid: vec3<u32>) {{
            let x = src[0];
            {body}
        }}
    "#
    );
    let bytes = compile_wgsl(&src, Path::new("payload.wgsl"), Some("resolve_payload")).unwrap();
    fs::write(t.dir(name), &bytes).unwrap();
    bytes
}

fn pair(t: &Tree, mode: &str) -> Command {
    let mut cmd = Command::new(EXE);
    cmd.current_dir(&t.0)
        .env_remove("SV_PROFILE")
        .args([
            "readback",
            "--mode",
            mode,
            "--old-shader",
            "old.spv",
            "--new-shader",
            "new.spv",
            "--require-hw-gpu",
            "--receipt-out",
            "gpu.json",
            "--vk-helper-bin",
        ])
        .arg(helper());
    cmd
}

#[test]
fn vulkan_pair_and_unwritten_lane() {
    let t = Tree::new();
    let old = shader(&t, "old.spv", "dst[tid.x] = x + key + tid.x;");
    let new = shader(&t, "new.spv", "dst[tid.x] = tid.x + (key + x);");
    assert_ne!(old, new);
    let available = hardware();
    run(
        &mut pair(&t, "vulkan-compute"),
        if available { 0 } else { 2 },
    );
    let doc = receipt(t.dir("gpu.json"));
    assert_eq!(doc["mode"], "vulkan_compute");
    if !available {
        assert_eq!(doc["verdict"], "NOT_EXECUTED");
        assert_eq!(doc["device_kind"], "UNAVAILABLE");
        return;
    }
    assert_eq!(doc["verdict"], "TESTED");
    assert_eq!(doc["dual_sentinel_passed"], true);
    assert_eq!(doc["device_kind"], "HW_GPU");
    assert_eq!(doc["old_shader_sha256"], sha256_hex(&old));
    assert_eq!(doc["new_shader_sha256"], sha256_hex(&new));
    let expected: Vec<_> = (0..16u32).flat_map(u32::to_le_bytes).collect();
    for key in [
        "old_run1_sha256",
        "old_run2_sha256",
        "new_run1_sha256",
        "new_run2_sha256",
    ] {
        assert_eq!(doc[key], sha256_hex(&expected));
    }
    shader(
        &t,
        "new.spv",
        "if tid.x != 9u { dst[tid.x] = x + key + tid.x; }",
    );
    run(&mut pair(&t, "vulkan-compute"), 2);
    let skipped = receipt(t.dir("gpu.json"));
    assert_eq!(skipped["verdict"], "TOOL_ERROR");
    assert_eq!(skipped["dual_sentinel_passed"], false);
    assert!(skipped["old_sentinel_diff"].is_null());
    let diff = &skipped["new_sentinel_diff"];
    assert_eq!(diff["region"], "SSBO2");
    assert_eq!(diff["word_index"], 9);
    assert_eq!(diff["pass1_u32_hex"], skipped["sentinel_pass1_hex"]);
    assert_eq!(diff["pass2_u32_hex"], skipped["sentinel_pass2_hex"]);
}

fn repro(t: &Tree, folder: &str) -> Command {
    let mut cmd = Command::new(EXE);
    cmd.current_dir(&t.0)
        .env_remove("SV_PROFILE")
        .env("SV_VK_HELPER_BIN", helper())
        .args([
            "repro-readback",
            "--mode",
            "vulkan-compute",
            "--receipt",
            "verify.json",
            "--old-shader",
            "old.spv",
            "--new-shader",
            "new.spv",
            "--out-dir",
            folder,
        ]);
    cmd
}

#[test]
fn pass4_witness_to_vulkan_hardware_and_tamper_rejection() {
    check_pass4_repro(false);
}

#[test]
fn byte_addressed_pass4_witness_to_vulkan_hardware() {
    check_pass4_repro(true);
}

fn check_pass4_repro(byte_addressed: bool) {
    let t = Tree::new();
    // Use constant destinations for the default SPIR-V Pass 4 memory model.
    let rest: String = (1..16).map(|i| format!("dst[{i}] = x;\n")).collect();
    let body = |value| {
        if byte_addressed {
            return format!(
                "dst[tid.x] = select(x, {value}u, (key == 37u) & (x == 123u) & (tid.x == 0u));"
            );
        }
        format!(
            "if tid.x == 0u {{ dst[0] = select(x, {value}u, (key == 37u) & (x == 123u)); {rest} }}"
        )
    };
    let old = shader(&t, "old.spv", &body(7));
    let new = shader(&t, "new.spv", &body(8));
    let mut verify = Command::new(EXE);
    verify.current_dir(&t.0).env_remove("SV_PROFILE").args([
        "verify",
        "--spv",
        "old.spv",
        "--compare-spv",
        "new.spv",
        "--receipt-out",
        "verify.json",
    ]);
    if byte_addressed {
        verify.arg("--enable-sep-heap");
    }
    let result = verify.output().unwrap();
    let evidence = read(t.dir("verify.json"));
    let obs = evidence["obligations"].as_array().unwrap();
    assert_eq!(result.status.code(), Some(1), "{result:?} {obs:?}");
    assert_eq!(evidence["verdict"], "VIOLATION");
    let ob = obs
        .iter()
        .find(|o| o["pass_id"] == "pass4" && o["verdict"] == "VIOLATION")
        .unwrap();
    let witness = ob["counterexample"].as_object().unwrap();
    assert_eq!(witness["tid_x"], 0);
    let word = |prefix: &str| {
        witness
            .keys()
            .find(|name| name.starts_with(prefix))
            .unwrap()
    };
    let uniform = word("ubo_s0_b0_");
    let storage = word("buf_s0_b1_");
    if byte_addressed {
        assert_eq!(storage, "buf_s0_b1_off0");
    }
    assert_eq!(witness[uniform], 37);
    assert_eq!(witness[storage], 123);
    let inputs = &evidence["inputs"]["extra_artifacts"];
    assert_eq!(inputs["spv_sha256"], sha256_hex(&old));
    assert_eq!(inputs["compare_spv_sha256"], sha256_hex(&new));
    run(repro(&t, "dry").arg("--dry-run"), 0);
    let dry = read(t.dir("dry/repro_plan.json"));
    assert_eq!(dry["mode"], "vulkan_compute");
    assert_eq!(dry["executed"], false);
    assert_eq!(dry["check_id"], ob["check_id"]);
    assert_eq!(dry["mapped_symbols"]["tid_x"]["target"], "thread");
    assert!(!t.dir("dry/readback_receipt.json").exists());
    for (symbol, name, len, value) in [(uniform, "cbv", 256, 37u32), (storage, "input", 16, 123)] {
        assert_eq!(dry["mapped_symbols"][symbol]["target"], name);
        assert_eq!(dry["mapped_symbols"][symbol]["byte_offset"], 0);
        let mut expected = vec![0; len];
        expected[..4].copy_from_slice(&value.to_le_bytes());
        assert_eq!(
            fs::read(t.dir(&format!("dry/{name}.bin"))).unwrap(),
            expected
        );
    }
    let available = hardware();
    run(
        repro(&t, "live").arg("--require-hw-gpu"),
        if available { 1 } else { 2 },
    );
    let live = read(t.dir("live/repro_plan.json"));
    let path = t.dir("live/readback_receipt.json");
    let gpu = receipt(&path);
    assert_eq!(live["executed"], available);
    assert_eq!(live["readback_verdict"], gpu["verdict"]);
    assert_eq!(
        live["readback_receipt_sha256"],
        sha256_hex(&fs::read(path).unwrap())
    );
    for field in [
        "old_shader_sha256",
        "new_shader_sha256",
        "input_sha256",
        "cbv_sha256",
    ] {
        assert_eq!(gpu[field], dry[field]);
        assert_eq!(gpu[field], live[field]);
    }
    if available {
        assert_eq!(gpu["verdict"], "VIOLATION");
        assert_eq!(gpu["dual_sentinel_passed"], true);
        assert_eq!(gpu["device_kind"], "HW_GPU");
        assert_eq!(gpu["mismatch_count"], 1);
        assert_eq!(gpu["first_mismatch"]["word_index"], 0);
        assert_eq!(gpu["first_mismatch"]["old_u32_hex"], "0x00000007");
        assert_eq!(gpu["first_mismatch"]["new_u32_hex"], "0x00000008");
    } else {
        assert_eq!(gpu["verdict"], "NOT_EXECUTED");
    }
    for (file, bytes) in [("old.spv", old), ("new.spv", new)] {
        t.put(file, "changed");
        let out = run(
            repro(&t, "tampered").args(["--vk-helper-bin", "missing"]),
            3,
        );
        assert!(String::from_utf8_lossy(&out.stderr).contains("digest mismatch"));
        assert!(!t.dir("tampered").exists());
        fs::write(t.dir(file), bytes).unwrap();
    }
    run(
        repro(&t, "alias").args(["--vk-helper-bin", "alias/input.bin", "--dry-run"]),
        3,
    );
    assert!(!t.dir("alias").exists());
}

#[test]
fn doctor_probes_only_existing_helper_and_metal_stays_unavailable() {
    let t = Tree::new();
    let available = hardware();
    let out = run(
        Command::new(EXE)
            .current_dir(&t.0)
            .env_remove("SV_PROFILE")
            .env("SV_GPU_HELPER_BIN", t.dir("absent"))
            .env("SV_VK_HELPER_BIN", helper())
            .args(["doctor", "--json"]),
        0,
    );
    assert_eq!(fs::read_dir(&t.0).unwrap().count(), 0);
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["tools"]["vulkan"]["ready"], available);
    assert_eq!(report["tools"]["d3d12"]["ready"], false);
    if available {
        assert_eq!(report["vulkan_gpu"]["device_kind"], "HW_GPU");
        assert_eq!(report["gpu"], report["vulkan_gpu"]);
        assert_eq!(
            report["tools"]["vulkan"]["version"],
            report["vulkan_gpu"]["driver_version"]
        );
    }
    t.put("old.spv", "old");
    t.put("new.spv", "new");
    run(&mut pair(&t, "metal"), 2);
    let metal = receipt(t.dir("gpu.json"));
    assert_eq!(metal["verdict"], "NOT_EXECUTED");
    assert!(metal["detail"]
        .as_str()
        .unwrap()
        .contains("APPLE_GPU_UNAVAILABLE"));
}

#[test]
fn native_entry_selection_and_invalid_inputs() {
    let t = Tree::new();
    let command = |size: &str, groups: &str| {
        let mut cmd = Command::new(helper());
        cmd.current_dir(&t.0).args([
            "--mode",
            "vulkan_compute",
            "--shader",
            "kernel.spv",
            "--out-bin",
            "out.bin",
            "--output-bytes",
            size,
            "--dispatch",
            groups,
            "--sentinel-u32",
            "0xa1b2c3d4",
        ]);
        cmd
    };
    let reject = |cmd: &mut Command, message: &str| {
        let out = run(cmd, 2);
        assert!(out.stdout.is_empty());
        let error: Value = serde_json::from_slice(&out.stderr).unwrap();
        assert_eq!(error["ok"], false);
        assert!(
            error["error"].as_str().unwrap().contains(message),
            "{error}"
        );
        assert!(!t.dir("out.bin").exists());
    };
    for size in ["0", "1", "6"] {
        reject(&mut command(size, "1,1,1"), "positive multiple");
    }
    for groups in ["0,1,1", "1,0,1", "1,1,0"] {
        reject(&mut command("64", groups), "positive");
    }
    if !hardware() {
        reject(&mut command("64", "1,1,1"), "Vulkan");
        return;
    }
    let valid = shader(&t, "kernel.spv", "dst[tid.x] = x + key + tid.x;");
    let cmd = || command("64", "1,1,1");
    reject(cmd().args(["--entry", "absent"]), "missing or ambiguous");
    let mut malformed = valid[..20].to_vec();
    for (bytes, detail) in [
        (&valid[..16], "size"),
        (&valid[..21], "size"),
        (&[0u8; 20][..], "magic"),
        (&valid[..20], "exactly one"),
    ] {
        fs::write(t.dir("kernel.spv"), bytes).unwrap();
        reject(&mut cmd(), detail);
    }
    for (words, detail) in [
        (vec![0u32], "instruction length"),
        (vec![0x0004000f, 5, 1], "instruction length"),
        (vec![0x0004000f, 5, 1, 0x61616161], "entry name"),
        (vec![0x0004000f, 5, 1, 0xff], "UTF-8"),
        (vec![0x0004000f, 4, 1, 65], "exactly one"),
        (
            vec![0x0004000f, 5, 1, 65, 0x0004000f, 5, 2, 66],
            "exactly one",
        ),
    ] {
        malformed.truncate(20);
        malformed.extend(words.into_iter().flat_map(u32::to_le_bytes));
        fs::write(t.dir("kernel.spv"), &malformed).unwrap();
        reject(&mut cmd(), detail);
    }
    fs::write(t.dir("kernel.spv"), &valid).unwrap();
    fs::write(t.dir("key.bin"), 5u32.to_le_bytes()).unwrap();
    let out = run(
        cmd().args(["--entry", "resolve_payload", "--cbv-bin", "key.bin"]),
        0,
    );
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["shader_sha256"], sha256_hex(&valid));
    assert_eq!(doc["vs_sha256"], "");
    assert_eq!(doc["sentinel_u32"], "0xa1b2c3d4");
    assert_eq!(
        fs::read(t.dir("out.bin")).unwrap(),
        (5..21u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>()
    );
}

fn protocol(t: &Tree, source: &str, mode: &str, verdict: &str) -> Value {
    let mut cmd = Command::new(EXE);
    cmd.current_dir(&t.0).arg("protocol");
    if source.ends_with(".json") {
        cmd.arg("--model").arg(source);
    } else {
        cmd.arg("--template").arg(source);
    }
    let path = t.dir(&format!("{source}-{mode}.json"));
    run(
        cmd.args(["--mode", mode, "--timeout-ms", "60000", "--receipt-out"])
            .arg(&path),
        if verdict == "VIOLATION" { 1 } else { 0 },
    );
    let doc = read(path);
    let sealed: sv_protocol::ProtocolEvidenceReceipt = serde_json::from_value(doc.clone()).unwrap();
    assert!(sealed.verify_digest().unwrap());
    assert_eq!(doc["verdict"], verdict);
    assert_eq!(doc["engine_mode"], mode);
    doc
}

#[test]
fn rendering_templates_prove_symbolic_and_finite_safety() {
    let t = Tree::new();
    for (name, states, edges) in [
        ("async_queue_timeline_semaphore", 35, 55),
        ("render_graph_aliasing_barrier", 225, 420),
    ] {
        let ir = sv_protocol::protocol_template_ir(name).unwrap();
        assert!(ir.constants.values().all(|c| c.unbounded_symbolic));
        let bfs = protocol(&t, name, "explicit", "FINITE_MODEL_PROVEN");
        assert_eq!(bfs["explicit_stats"]["distinct_states"], states);
        assert_eq!(bfs["explicit_stats"]["states_generated"], edges + 1);
        for (mode, verdict) in [("bmc", "BOUNDED_PROVEN"), ("induction", "PROVEN")] {
            let doc = protocol(&t, name, mode, verdict);
            assert_eq!(doc["model_sha256"], bfs["model_sha256"]);
            assert!(doc["smt_queries_dispatched"].as_u64().unwrap() > 0);
            assert!(doc["smt_obligations"]
                .as_array()
                .unwrap()
                .iter()
                .all(|q| q["status"] == q["expected"]));
        }
    }
}

#[test]
fn single_guard_faults_have_validated_traces_to_the_exact_clause() {
    let t = Tree::new();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../protocols");
    for (model, control, action, clause) in [
        (
            "RenderGraphAliasingBarrier",
            "RenderGraphAliasing_MissingBarrier",
            "BeginAliasRead",
            "AliasingBarrierBeforeReuse",
        ),
        (
            "RenderGraphAliasingBarrier",
            "RenderGraphAliasing_PrematureSlotReuse",
            "BeginPass",
            "NoConcurrentAliasedUse",
        ),
        (
            "AsyncQueueTimelineSemaphore",
            "AsyncQueueTimeline_EarlyConsume",
            "ConsumeGraphics",
            "NoEarlyGraphicsConsume",
        ),
        (
            "AsyncQueueTimelineSemaphore",
            "AsyncQueueTimeline_CircularWait",
            "RegisterGraphicsWait",
            "NoCircularOrUnsubmittedWait",
        ),
    ] {
        let canonical = read(root.join(format!("templates/{model}.json")));
        let file = format!("{control}.json");
        let original = fs::read_to_string(root.join("controls").join(&file)).unwrap();
        let mut mutated: Value = serde_json::from_str(&original).unwrap();
        assert_eq!(mutated["model_id"], control);
        mutated["model_id"] = canonical["model_id"].clone();
        let i = canonical["actions"]
            .as_array()
            .unwrap()
            .iter()
            .position(|a| a["id"] == action)
            .unwrap();
        assert_ne!(
            mutated["actions"][i]["guard"],
            canonical["actions"][i]["guard"]
        );
        mutated["actions"][i]["guard"] = canonical["actions"][i]["guard"].clone();
        assert_eq!(mutated, canonical);
        t.put(&file, &original);
        for mode in ["explicit", "bmc"] {
            let doc = protocol(&t, &file, mode, "VIOLATION");
            let trace = &doc["counterexample"];
            assert_eq!(trace["violated_clause"], clause);
            assert_eq!(trace["init_validated"], true);
            assert_eq!(trace["transitions_validated"], true);
            assert!(trace["steps"].as_array().unwrap().last().unwrap()["action"]
                .as_str()
                .unwrap()
                .starts_with(action));
        }
    }
}
