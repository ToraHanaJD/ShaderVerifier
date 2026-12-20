use std::path::{Path, PathBuf};
use std::process::Command;
use sv_ir::profile::{ResolvedToolchain, ToolOverrides};
use sv_readback::{
    execute_readback_pair, ReadbackComparisonKind, ReadbackComparisonSpec, ReadbackMode,
    ReadbackRequest, ReadbackVerdict,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sv_readback_test_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn compile_fxc(fxc: &Path, dir: &Path, name: &str, profile: &str, src: &str) -> PathBuf {
    let hlsl = dir.join(format!("{name}.hlsl"));
    let out = dir.join(format!("{name}.dxbc"));
    std::fs::write(&hlsl, src).expect("write hlsl");
    let res = Command::new(fxc)
        .args(["/nologo", "/T", profile, "/E", "main", "/Fo"])
        .arg(&out)
        .arg(&hlsl)
        .output()
        .expect("run fxc");
    assert!(
        res.status.success(),
        "fxc failed for {name}: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    out
}

fn compile_dxc(dxc: &Path, dir: &Path, name: &str, profile: &str, src: &str) -> PathBuf {
    let hlsl = dir.join(format!("{name}.hlsl"));
    let out = dir.join(format!("{name}.dxil"));
    std::fs::write(&hlsl, src).expect("write hlsl");
    let res = Command::new(dxc)
        .args(["-T", profile, "-E", "main", "-O3", "-Fo"])
        .arg(&out)
        .arg(&hlsl)
        .output()
        .expect("run dxc");
    assert!(
        res.status.success(),
        "dxc failed for {name}: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    out
}

fn write_u32_bin(path: &Path, vals: &[u32]) {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, bytes).expect("write u32 bin");
}

fn write_f32_bin(path: &Path, vals: &[f32]) {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, bytes).expect("write f32 bin");
}

#[test]
fn live_hw_gpu_dx11_dx12_compute_and_mrt4_dual_sentinel() {
    let tc = ResolvedToolchain::resolve(None, &ToolOverrides::default());
    let fxc = tc.fxc_bin.clone().expect("Windows SDK fxc.exe");
    let dxc = tc.dxc_bin.clone().expect("Windows SDK dxc.exe");
    let dir = temp_test_dir("live_gpu");

    // Shared input (16 u32 words) & CBV (16 bytes)
    let in_path = dir.join("input.bin");
    let in_words: Vec<u32> = (0u32..16).map(|i| 0x1020_3000u32 + i * 7).collect();
    write_u32_bin(&in_path, &in_words);

    let cb_u32_path = dir.join("cb_u32.bin");
    write_u32_bin(&cb_u32_path, &[0x0000_005Au32, 0, 0, 0]);

    let cb_f32_path = dir.join("cb_f32.bin");
    write_f32_bin(&cb_f32_path, &[0.5f32, 0.25f32, 0.75f32, 1.0f32]);

    // -------------------------------------------------------------------------
    // 1. DX11 Compute (SM 5.0 DXBC)
    // -------------------------------------------------------------------------
    let cs_ok = r#"
RWStructuredBuffer<uint> dst : register(u0);
StructuredBuffer<uint> src : register(t0);
cbuffer CB : register(b0) { uint k; };
[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    dst[tid.x] = src[tid.x] ^ k;
}
"#;
    let cs_diff = r#"
RWStructuredBuffer<uint> dst : register(u0);
StructuredBuffer<uint> src : register(t0);
cbuffer CB : register(b0) { uint k; };
[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    dst[tid.x] = src[tid.x] ^ (k + 1u);
}
"#;
    let cs_deadbeef = r#"
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    dst[tid.x] = 0xDEADBEEFu;
}
"#;
    let cs_partial = r#"
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < 8u) {
        dst[tid.x] = tid.x + 1u;
    }
}
"#;

    let dx11_ok = compile_fxc(&fxc, &dir, "dx11_ok", "cs_5_0", cs_ok);
    let dx11_diff = compile_fxc(&fxc, &dir, "dx11_diff", "cs_5_0", cs_diff);
    let dx11_db = compile_fxc(&fxc, &dir, "dx11_deadbeef", "cs_5_0", cs_deadbeef);
    let dx11_part = compile_fxc(&fxc, &dir, "dx11_partial", "cs_5_0", cs_partial);

    // 1a. Positive control
    let rec = execute_readback_pair(
        &ReadbackRequest {
            mode: ReadbackMode::Dx11Compute,
            old_shader: dx11_ok.clone(),
            new_shader: dx11_ok.clone(),
            vs_shader: None,
            input_bin: Some(in_path.clone()),
            cbv_bin: Some(cb_u32_path.clone()),
            output_bytes: 64,
            dispatch: [1, 1, 1],
            width: 8,
            height: 8,
            comparison: ReadbackComparisonSpec::default(),
            require_hw_gpu: true,
            allow_warp: false,
            deterministic: true,
        },
        &tc,
    )
    .expect("dx11 positive control");
    println!(
        "[DX11 pos] adapter={} ({}) verdict={:?} sha={}",
        rec.body.adapter_name, rec.body.device_kind, rec.body.verdict, rec.receipt_sha256
    );
    let mut raw = serde_json::to_value(&rec).unwrap();
    assert!(serde_json::from_value::<sv_readback::GpuReadbackReceipt>(raw.clone()).is_ok());
    raw["unsealed_field"] = serde_json::json!(true);
    assert!(serde_json::from_value::<sv_readback::GpuReadbackReceipt>(raw).is_err());
    let mut tampered = rec.clone();
    tampered.body.bindings.dispatch[0] += 1;
    assert!(!tampered.verify_digest().unwrap());
    tampered = rec.clone();
    tampered.body.driver_version.push('x');
    assert!(!tampered.verify_digest().unwrap());
    tampered = rec.clone();
    tampered.elapsed_ms = Some(12345);
    assert!(!tampered.verify_digest().unwrap());
    assert!(rec.verify_digest().expect("digest verify"));
    assert_eq!(rec.body.device_kind, "HW_GPU");
    assert_eq!(rec.body.verdict, ReadbackVerdict::Tested);
    assert!(rec.body.dual_sentinel_passed);
    assert_eq!(rec.body.old_run1_sha256, rec.body.new_run1_sha256);

    // 1b. Intentional diff negative control
    let rec = execute_readback_pair(
        &ReadbackRequest {
            mode: ReadbackMode::Dx11Compute,
            old_shader: dx11_ok.clone(),
            new_shader: dx11_diff,
            vs_shader: None,
            input_bin: Some(in_path.clone()),
            cbv_bin: Some(cb_u32_path.clone()),
            output_bytes: 64,
            dispatch: [1, 1, 1],
            width: 8,
            height: 8,
            comparison: ReadbackComparisonSpec::default(),
            require_hw_gpu: true,
            allow_warp: false,
            deterministic: true,
        },
        &tc,
    )
    .expect("dx11 negative diff");
    assert!(rec.verify_digest().expect("digest verify"));
    assert_eq!(rec.body.verdict, ReadbackVerdict::Violation);
    assert!(rec.body.dual_sentinel_passed);
    assert_eq!(rec.body.mismatch_count, 16);
    assert!(rec.body.first_mismatch.is_some());

    // 1c. Literal 0xDEADBEEF collision test (must NOT false-positive!)
    let rec = execute_readback_pair(
        &ReadbackRequest {
            mode: ReadbackMode::Dx11Compute,
            old_shader: dx11_db.clone(),
            new_shader: dx11_db,
            vs_shader: None,
            input_bin: None,
            cbv_bin: None,
            output_bytes: 64,
            dispatch: [1, 1, 1],
            width: 8,
            height: 8,
            comparison: ReadbackComparisonSpec::default(),
            require_hw_gpu: true,
            allow_warp: false,
            deterministic: true,
        },
        &tc,
    )
    .expect("dx11 literal 0xDEADBEEF");
    assert_eq!(rec.body.verdict, ReadbackVerdict::Tested);
    assert!(rec.body.dual_sentinel_passed);

    // 1d. Partial-write sentinel retention negative control
    let rec = execute_readback_pair(
        &ReadbackRequest {
            mode: ReadbackMode::Dx11Compute,
            old_shader: dx11_ok,
            new_shader: dx11_part,
            vs_shader: None,
            input_bin: Some(in_path.clone()),
            cbv_bin: Some(cb_u32_path.clone()),
            output_bytes: 64,
            dispatch: [1, 1, 1],
            width: 8,
            height: 8,
            comparison: ReadbackComparisonSpec::default(),
            require_hw_gpu: true,
            allow_warp: false,
            deterministic: true,
        },
        &tc,
    )
    .expect("dx11 partial write sentinel");
    assert_eq!(rec.body.verdict, ReadbackVerdict::ToolError);
    assert!(!rec.body.dual_sentinel_passed);
    let diff = rec.body.new_sentinel_diff.as_ref().expect("sentinel diff");
    assert_eq!(diff.word_index, 8);
    assert_eq!(diff.pass1_u32_hex, "0xdeadbeef");
    assert_eq!(diff.pass2_u32_hex, "0x5a5aa5a5");

    // -------------------------------------------------------------------------
    // 2. DX12 Compute (SM 6.0 signed DXIL via Windows SDK dxc.exe)
    // -------------------------------------------------------------------------
    let dx12_ok = compile_dxc(&dxc, &dir, "dx12_ok", "cs_6_0", cs_ok);
    let dx12_diff = compile_dxc(&dxc, &dir, "dx12_diff", "cs_6_0", cs_diff);
    let dx12_part = compile_dxc(&dxc, &dir, "dx12_partial", "cs_6_0", cs_partial);

    let rec = execute_readback_pair(
        &ReadbackRequest {
            mode: ReadbackMode::Dx12Compute,
            old_shader: dx12_ok.clone(),
            new_shader: dx12_ok.clone(),
            vs_shader: None,
            input_bin: Some(in_path.clone()),
            cbv_bin: Some(cb_u32_path.clone()),
            output_bytes: 64,
            dispatch: [1, 1, 1],
            width: 8,
            height: 8,
            comparison: ReadbackComparisonSpec::default(),
            require_hw_gpu: true,
            allow_warp: false,
            deterministic: true,
        },
        &tc,
    )
    .expect("dx12 compute positive");
    println!(
        "[DX12 CS pos] adapter={} ({}) verdict={:?} sha={}",
        rec.body.adapter_name, rec.body.device_kind, rec.body.verdict, rec.receipt_sha256
    );
    assert!(rec.verify_digest().expect("digest verify"));
    assert_eq!(rec.body.device_kind, "HW_GPU");
    assert_eq!(rec.body.verdict, ReadbackVerdict::Tested);
    assert!(rec.body.dual_sentinel_passed);

    let rec = execute_readback_pair(
        &ReadbackRequest {
            mode: ReadbackMode::Dx12Compute,
            old_shader: dx12_ok.clone(),
            new_shader: dx12_diff,
            vs_shader: None,
            input_bin: Some(in_path.clone()),
            cbv_bin: Some(cb_u32_path.clone()),
            output_bytes: 64,
            dispatch: [1, 1, 1],
            width: 8,
            height: 8,
            comparison: ReadbackComparisonSpec::default(),
            require_hw_gpu: true,
            allow_warp: false,
            deterministic: true,
        },
        &tc,
    )
    .expect("dx12 compute diff");
    assert_eq!(rec.body.verdict, ReadbackVerdict::Violation);
    assert!(rec.body.dual_sentinel_passed);

    let rec = execute_readback_pair(
        &ReadbackRequest {
            mode: ReadbackMode::Dx12Compute,
            old_shader: dx12_ok,
            new_shader: dx12_part,
            vs_shader: None,
            input_bin: Some(in_path),
            cbv_bin: Some(cb_u32_path),
            output_bytes: 64,
            dispatch: [1, 1, 1],
            width: 8,
            height: 8,
            comparison: ReadbackComparisonSpec::default(),
            require_hw_gpu: true,
            allow_warp: false,
            deterministic: true,
        },
        &tc,
    )
    .expect("dx12 compute partial");
    assert_eq!(rec.body.verdict, ReadbackVerdict::ToolError);
    assert!(!rec.body.dual_sentinel_passed);

    // -------------------------------------------------------------------------
    // 3. DX12 4-RTV MRT + DSV (both ps_5_0 DXBC & ps_6_0 DXIL!)
    // -------------------------------------------------------------------------
    let ps_mrt_ok = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
struct PSOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
};
cbuffer CB : register(b0) { float4 tint; };
PSOut main(VSOut i) {
    PSOut o;
    o.rt0 = float4(i.uv, tint.x, 1.0);
    o.rt1 = float4(0.25, 0.5, 0.75, 1.0);
    o.rt2 = float4(tint.y, 0.125, 0.0, 1.0);
    o.rt3 = float4(i.uv.x * 0.5, i.uv.y * 0.5, tint.z, 1.0);
    return o;
}
"#;
    let ps_mrt_diff = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
struct PSOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
};
cbuffer CB : register(b0) { float4 tint; };
PSOut main(VSOut i) {
    PSOut o;
    o.rt0 = float4(i.uv, tint.x, 1.0);
    o.rt1 = float4(0.25, 0.5, 0.75, 1.0);
    o.rt2 = float4(tint.y, 0.375, 0.0, 1.0);
    o.rt3 = float4(i.uv.x * 0.5, i.uv.y * 0.5, tint.z, 1.0);
    return o;
}
"#;
    let ps_mrt_discard = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
struct PSOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
};
cbuffer CB : register(b0) { float4 tint; };
PSOut main(VSOut i) {
    if (i.pos.x < 4.0) discard;
    PSOut o;
    o.rt0 = float4(i.uv, tint.x, 1.0);
    o.rt1 = float4(0.25, 0.5, 0.75, 1.0);
    o.rt2 = float4(tint.y, 0.125, 0.0, 1.0);
    o.rt3 = float4(i.uv.x * 0.5, i.uv.y * 0.5, tint.z, 1.0);
    return o;
}
"#;

    let mrt_ok_sm5 = compile_fxc(&fxc, &dir, "mrt_ok_sm5", "ps_5_0", ps_mrt_ok);
    let mrt_ok_sm6 = compile_dxc(&dxc, &dir, "mrt_ok_sm6", "ps_6_0", ps_mrt_ok);
    let mrt_diff_sm6 = compile_dxc(&dxc, &dir, "mrt_diff_sm6", "ps_6_0", ps_mrt_diff);
    let mrt_disc_sm6 = compile_dxc(&dxc, &dir, "mrt_disc_sm6", "ps_6_0", ps_mrt_discard);

    // 3a. SM 5.0 DXBC MRT4 positive
    let rec = execute_readback_pair(
        &ReadbackRequest {
            mode: ReadbackMode::Dx12Mrt4,
            old_shader: mrt_ok_sm5.clone(),
            new_shader: mrt_ok_sm5,
            vs_shader: None,
            input_bin: None,
            cbv_bin: Some(cb_f32_path.clone()),
            output_bytes: 0,
            dispatch: [1, 1, 1],
            width: 8,
            height: 8,
            comparison: ReadbackComparisonSpec::default(),
            require_hw_gpu: true,
            allow_warp: false,
            deterministic: true,
        },
        &tc,
    )
    .expect("dx12 mrt4 sm5 positive");
    let actual_vs = rec
        .body
        .bindings
        .old_vs_sha256
        .as_deref()
        .expect("hash of in-memory SM5 vertex bytecode");
    assert_eq!(actual_vs.len(), 64);
    assert_eq!(Some(actual_vs), rec.body.bindings.new_vs_sha256.as_deref());
    assert_eq!(rec.body.verdict, ReadbackVerdict::Tested);
    assert!(rec.body.dual_sentinel_passed);
    assert_eq!(rec.body.output_bytes, 8 * 8 * (4 * 16 + 4));

    // 3b. SM 6.0 DXIL MRT4 positive (auto-builds SM 6.0 DXIL fullscreen VS!)
    let rec = execute_readback_pair(
        &ReadbackRequest {
            mode: ReadbackMode::Dx12Mrt4,
            old_shader: mrt_ok_sm6.clone(),
            new_shader: mrt_ok_sm6.clone(),
            vs_shader: None,
            input_bin: None,
            cbv_bin: Some(cb_f32_path.clone()),
            output_bytes: 0,
            dispatch: [1, 1, 1],
            width: 8,
            height: 8,
            comparison: ReadbackComparisonSpec::default(),
            require_hw_gpu: true,
            allow_warp: false,
            deterministic: true,
        },
        &tc,
    )
    .expect("dx12 mrt4 sm6 positive");
    println!(
        "[DX12 MRT4 SM6 pos] adapter={} ({}) bytes={} verdict={:?} sha={}",
        rec.body.adapter_name,
        rec.body.device_kind,
        rec.body.output_bytes,
        rec.body.verdict,
        rec.receipt_sha256
    );
    assert!(rec.verify_digest().expect("digest verify"));
    assert_eq!(rec.body.device_kind, "HW_GPU");
    assert_eq!(rec.body.verdict, ReadbackVerdict::Tested);
    assert!(rec.body.dual_sentinel_passed);
    assert_eq!(rec.body.output_bytes, 4352);

    // 3c. SM 6.0 MRT4 intentional diff: bit_exact -> Violation, strict_epsilon(0.5) -> Tested
    let rec = execute_readback_pair(
        &ReadbackRequest {
            mode: ReadbackMode::Dx12Mrt4,
            old_shader: mrt_ok_sm6.clone(),
            new_shader: mrt_diff_sm6.clone(),
            vs_shader: None,
            input_bin: None,
            cbv_bin: Some(cb_f32_path.clone()),
            output_bytes: 0,
            dispatch: [1, 1, 1],
            width: 8,
            height: 8,
            comparison: ReadbackComparisonSpec::default(),
            require_hw_gpu: true,
            allow_warp: false,
            deterministic: true,
        },
        &tc,
    )
    .expect("dx12 mrt4 diff bit_exact");
    assert_eq!(rec.body.verdict, ReadbackVerdict::Violation);
    assert_eq!(rec.body.mismatch_count, 64);
    assert!((rec.body.max_abs_diff - 0.25).abs() < 1e-5);

    let rec = execute_readback_pair(
        &ReadbackRequest {
            mode: ReadbackMode::Dx12Mrt4,
            old_shader: mrt_ok_sm6.clone(),
            new_shader: mrt_diff_sm6,
            vs_shader: None,
            input_bin: None,
            cbv_bin: Some(cb_f32_path.clone()),
            output_bytes: 0,
            dispatch: [1, 1, 1],
            width: 8,
            height: 8,
            comparison: ReadbackComparisonSpec {
                kind: ReadbackComparisonKind::StrictEpsilon,
                epsilon: 0.5,
                quantization: None,
            },
            require_hw_gpu: true,
            allow_warp: false,
            deterministic: true,
        },
        &tc,
    )
    .expect("dx12 mrt4 diff strict_epsilon");
    assert_eq!(rec.body.verdict, ReadbackVerdict::Tested);

    // 3d. SM 6.0 MRT4 discard sentinel retention negative control
    let rec = execute_readback_pair(
        &ReadbackRequest {
            mode: ReadbackMode::Dx12Mrt4,
            old_shader: mrt_ok_sm6.clone(),
            new_shader: mrt_disc_sm6,
            vs_shader: None,
            input_bin: None,
            cbv_bin: Some(cb_f32_path),
            output_bytes: 0,
            dispatch: [1, 1, 1],
            width: 8,
            height: 8,
            comparison: ReadbackComparisonSpec::default(),
            require_hw_gpu: true,
            allow_warp: false,
            deterministic: true,
        },
        &tc,
    )
    .expect("dx12 mrt4 discard sentinel");
    assert_eq!(rec.body.verdict, ReadbackVerdict::ToolError);
    assert!(!rec.body.dual_sentinel_passed);
    assert!(rec.body.new_sentinel_diff.is_some());

    // -------------------------------------------------------------------------
    // 4. Metal mode on Windows: honest NOT_EXECUTED / APPLE_GPU_UNAVAILABLE
    // -------------------------------------------------------------------------
    let rec = execute_readback_pair(
        &ReadbackRequest {
            mode: ReadbackMode::Metal,
            old_shader: mrt_ok_sm6.clone(),
            new_shader: mrt_ok_sm6,
            vs_shader: None,
            input_bin: None,
            cbv_bin: None,
            output_bytes: 64,
            dispatch: [1, 1, 1],
            width: 8,
            height: 8,
            comparison: ReadbackComparisonSpec::default(),
            require_hw_gpu: false,
            allow_warp: false,
            deterministic: true,
        },
        &tc,
    )
    .expect("metal honest skip");
    assert!(rec.verify_digest().expect("digest verify"));
    assert_eq!(rec.body.verdict, ReadbackVerdict::NotExecuted);
    assert!(rec.body.detail.contains("APPLE_GPU_UNAVAILABLE"));

    let _ = std::fs::remove_dir_all(&dir);
}
