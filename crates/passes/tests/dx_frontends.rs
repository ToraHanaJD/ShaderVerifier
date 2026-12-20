use sv_dxbc_frontend::DxbcModule;
use sv_dxil_frontend::{lower_dxil_to_core_ir, DxilLowerOptions, DxilModule};
use sv_ir::*;
use sv_passes::*;
use sv_smt::*;

fn compile_dxc_with_path(
    name: &str,
    profile: &str,
    hlsl: &str,
    extra_args: &[&str],
) -> Option<(DxilModule, std::path::PathBuf)> {
    let dxc = discover_windows_sdk_x64_tool("dxc.exe").expect("Windows SDK dxc.exe required");
    let dir = std::env::temp_dir();
    let name = format!("sv_dxil_{}_{name}", std::process::id());
    let src = dir.join(format!("{name}.hlsl"));
    let out = dir.join(format!("{name}.dxil"));
    std::fs::write(&src, hlsl).unwrap();
    let mut cmd = std::process::Command::new(&dxc);
    cmd.args([
        "-nologo",
        "-T",
        profile,
        "-E",
        "main",
        "-Fo",
        out.to_str().unwrap(),
    ]);
    cmd.args(extra_args);
    cmd.arg(&src);
    let res = cmd.output().unwrap();
    assert!(
        res.status.success(),
        "dxc failed for {name} ({profile}): {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let m = DxilModule::from_file(&out).unwrap();
    let _ = std::fs::remove_file(&src);
    Some((m, out))
}

fn compile_dxc(name: &str, profile: &str, hlsl: &str, extra_args: &[&str]) -> Option<DxilModule> {
    let (m, out) = compile_dxc_with_path(name, profile, hlsl, extra_args)?;
    let _ = std::fs::remove_file(&out);
    Some(m)
}

fn compile_fxc(name: &str, profile: &str, hlsl: &str) -> Option<DxbcModule> {
    let fxc = discover_windows_sdk_x64_tool("fxc.exe").expect("Windows SDK fxc.exe required");
    let dir = std::env::temp_dir();
    let name = format!("sv_dxbc_{}_{name}", std::process::id());
    let src = dir.join(format!("{name}.hlsl"));
    let out = dir.join(format!("{name}.dxbc"));
    std::fs::write(&src, hlsl).unwrap();
    let res = std::process::Command::new(&fxc)
        .args([
            "/nologo",
            "/T",
            profile,
            "/E",
            "main",
            "/Fo",
            out.to_str().unwrap(),
            src.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "fxc failed for {name} ({profile}): {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let m = DxbcModule::from_file(&out).unwrap();
    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&out);
    Some(m)
}

#[path = "support/dispatch.rs"]
mod dispatch;

fn solver() -> dispatch::ControlDispatcher {
    dispatch::ControlDispatcher::discover(SolverConfig {
        smt_out_dir: std::env::var_os("SV_DX_EXPORT_DIR").map(Into::into),
        choice: SolverChoice::Z3,
        ..Default::default()
    })
}

#[test]
fn dxil_pass1_shader_models_and_structured_buffer_offsets() {
    let disp = solver();
    let Some((vs60, vs60_p)) = compile_dxc_with_path(
        "dx_vs60",
        "vs_6_0",
        "float4 main(float3 p : POSITION) : SV_Position { return float4(p, 1.0); }",
        &[],
    ) else {
        return;
    };
    let (obs_vs, _) = run_pass1_dxil(&vs60, Some(&vs60_p), None, "dx_vs60", &disp).unwrap();
    let _ = std::fs::remove_file(&vs60_p);
    assert!(
        obs_vs
            .iter()
            .any(|o| o.check_id == "pass1.dxil.structural" && o.verdict() == Verdict::Proven),
        "vs_6_0 should pass Pass 1 structural: {obs_vs:?}"
    );

    let (ps65, ps65_p) = compile_dxc_with_path(
        "dx_ps65",
        "ps_6_5",
        "float4 main(float4 p : SV_Position) : SV_Target { return p; }",
        &[],
    )
    .unwrap();
    let (obs_ps, _) = run_pass1_dxil(&ps65, Some(&ps65_p), None, "dx_ps65", &disp).unwrap();
    let _ = std::fs::remove_file(&ps65_p);
    assert!(
        obs_ps
            .iter()
            .any(|o| o.check_id == "pass1.dxil.structural" && o.verdict() == Verdict::Proven),
        "ps_6_5 should pass Pass 1 structural: {obs_ps:?}"
    );

    // StructuredBuffer non-zero field offsets (elementOffset = 12) MUST be PROVEN (not misclassified as RawBuffer!)
    let (sbuf, sbuf_p) = compile_dxc_with_path(
        "dx_struct_buf",
        "cs_6_0",
        "struct Elem { uint a; uint b; uint c; uint d; }; \
         StructuredBuffer<Elem> src : register(t0); \
         RWStructuredBuffer<Elem> dst : register(u0); \
         [numthreads(8,1,1)] void main(uint3 tid : SV_DispatchThreadID) { \
             dst[tid.x].d = src[tid.x].c + src[tid.x].d; \
         }",
        &[],
    )
    .unwrap();
    let (obs_sb, _) = run_pass1_dxil(&sbuf, Some(&sbuf_p), None, "dx_struct_buf", &disp).unwrap();
    let _ = std::fs::remove_file(&sbuf_p);
    assert!(
        obs_sb
            .iter()
            .any(|o| o.check_id == "pass1.dxil.structural" && o.verdict() == Verdict::Proven),
        "StructuredBuffer field offsets should pass Pass 1: {obs_sb:?}"
    );

    // Negative control: invalid SM5 shader model string must be rejected by Pass 1
    let mut bad_model = vs60.clone();
    bad_model.shader_model = "vs_5_0".to_string();
    let (obs_bad, _) = run_pass1_dxil(&bad_model, None, None, "dx_bad_model", &disp).unwrap();
    assert!(
        obs_bad
            .iter()
            .any(|o| o.check_id == "pass1.dxil.structural" && o.verdict() == Verdict::Violation),
        "vs_5_0 should be rejected by DXIL Pass 1: {obs_bad:?}"
    );
}

#[test]
fn dxil_atomicrmw_tgsm_loops_pass2_and_pass3() {
    let disp = solver();
    // 1. atomicrmw on addrspace(3) groupshared + barrier -> must parse, lower, and run Pass 2/3!
    let Some(atomic_m) = compile_dxc(
        "dx_atomicrmw",
        "cs_6_0",
        "groupshared uint gHist[16]; \
         RWStructuredBuffer<uint> dst : register(u0); \
         [numthreads(16,1,1)] void main(uint tid : SV_GroupIndex) { \
             gHist[tid] = 0; \
             GroupMemoryBarrierWithGroupSync(); \
             uint prev; \
             InterlockedAdd(gHist[tid & 7u], 1u, prev); \
             GroupMemoryBarrierWithGroupSync(); \
             dst[tid] = gHist[tid]; \
         }",
        &[],
    ) else {
        return;
    };
    let atomic_ir = lower_dxil_to_core_ir(
        &atomic_m,
        &DxilLowerOptions {
            unit_id: "dx_atomicrmw".into(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(atomic_ir.shared_memory.len(), 1);
    assert_eq!(atomic_ir.shared_memory[0].element_count, Some(16));
    let has_atomic_shared = atomic_ir.functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.instructions
                .iter()
                .any(|i| matches!(i.op, IrOp::AtomicShared { .. }))
        })
    });
    assert!(
        has_atomic_shared,
        "expected AtomicShared in lowered DXIL IR"
    );
    let p2_at = run_pass2_core_ir(&atomic_ir, &disp).unwrap();
    assert!(
        p2_at.iter().all(|o| o.verdict() != Verdict::Violation),
        "safe atomicrmw barrier should not violate Pass 2: {p2_at:?}"
    );

    // 2. Safe TGSM with barrier -> PROVEN in Pass 2 & Pass 3
    let safe_m = compile_dxc(
        "dx_tgsm_safe",
        "cs_6_0",
        "groupshared float s[64]; \
         RWStructuredBuffer<float> dst : register(u0); \
         [numthreads(64,1,1)] void main(uint tid : SV_GroupIndex) { \
             s[tid] = (float)tid; \
             GroupMemoryBarrierWithGroupSync(); \
             dst[tid] = s[tid ^ 1u]; \
         }",
        &[],
    )
    .unwrap();
    let safe_ir = lower_dxil_to_core_ir(
        &safe_m,
        &DxilLowerOptions {
            unit_id: "dx_tgsm_safe".into(),
            ..Default::default()
        },
    )
    .unwrap();
    let p2_safe = run_pass2_core_ir(&safe_ir, &disp).unwrap();
    let p3_safe = run_pass3_core_ir(&safe_ir, None, &disp).unwrap();
    assert!(
        p2_safe
            .iter()
            .any(|o| o.check_id == "pass2.barrier_uniformity" && o.verdict() == Verdict::Proven),
        "safe barrier should be PROVEN: {p2_safe:?}"
    );
    assert!(
        p3_safe.iter().all(|o| o.verdict() != Verdict::Violation),
        "safe TGSM shader should have 0 violations: {p3_safe:?}"
    );

    // 3. Missing barrier TGSM race (HZB.fx pattern) -> VIOLATION on pass3.race.shared!
    let race_m = compile_dxc(
        "dx_tgsm_race",
        "cs_6_0",
        "groupshared float s[64]; \
         RWStructuredBuffer<float> dst : register(u0); \
         [numthreads(64,1,1)] void main(uint tid : SV_GroupIndex) { \
             s[tid] = (float)tid; \
             dst[tid] = s[tid ^ 1u]; \
         }",
        &[],
    )
    .unwrap();
    let race_ir = lower_dxil_to_core_ir(
        &race_m,
        &DxilLowerOptions {
            unit_id: "dx_tgsm_race".into(),
            ..Default::default()
        },
    )
    .unwrap();
    let p3_race = run_pass3_core_ir(&race_ir, None, &disp).unwrap();
    assert!(
        p3_race
            .iter()
            .any(|o| o.check_id == "pass3.race.workgroup" && o.verdict() == Verdict::Violation),
        "missing barrier TGSM race must be caught on DXIL: {p3_race:?}"
    );

    // 4. Divergent barrier in CS -> VIOLATION on pass2.barrier_uniformity!
    let div_bar = compile_dxc(
        "dx_div_barrier",
        "cs_6_0",
        "groupshared float s[64]; \
         RWStructuredBuffer<float> dst : register(u0); \
         [numthreads(64,1,1)] void main(uint tid : SV_GroupIndex) { \
             s[tid] = (float)tid; \
             [branch] if (tid < 32u) { GroupMemoryBarrierWithGroupSync(); } \
             dst[tid] = s[tid]; \
         }",
        &[],
    )
    .unwrap();
    let div_ir = lower_dxil_to_core_ir(
        &div_bar,
        &DxilLowerOptions {
            unit_id: "dx_div_barrier".into(),
            ..Default::default()
        },
    )
    .unwrap();
    let p2_div = run_pass2_core_ir(&div_ir, &disp).unwrap();
    assert!(
        p2_div
            .iter()
            .any(|o| o.check_id == "pass2.barrier_uniformity" && o.verdict() == Verdict::Violation),
        "divergent DXIL barrier must be caught by Pass 2: {p2_div:?}"
    );

    // 5. Natural loop structuring ([loop] for with dynamic bound) -> lowers cleanly without unstructured backedge!
    let loop_m = compile_dxc(
        "dx_natural_loop",
        "cs_6_0",
        "cbuffer Params : register(b0) { uint cCount; }; \
         groupshared uint s[16]; \
         RWStructuredBuffer<uint> dst : register(u0); \
         [numthreads(16,1,1)] void main(uint tid : SV_GroupIndex) { \
             uint acc = 0; \
             [loop] for (uint k = 0; k < cCount; ++k) { acc = (acc * 3u) ^ (tid + k); } \
             s[tid] = acc; \
             GroupMemoryBarrierWithGroupSync(); \
             dst[tid] = s[tid ^ 1u]; \
         }",
        &[],
    )
    .unwrap();
    let loop_ir = lower_dxil_to_core_ir(
        &loop_m,
        &DxilLowerOptions {
            unit_id: "dx_natural_loop".into(),
            ..Default::default()
        },
    )
    .unwrap();
    let has_loop_merge = loop_ir.functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            matches!(
                b.structured_control,
                Some(StructuredControl::LoopMerge { .. })
            )
        })
    });
    assert!(
        has_loop_merge,
        "expected StructuredControl::LoopMerge on DXIL loop"
    );
    let p3_loop = run_pass3_core_ir(&loop_ir, None, &disp).unwrap();
    assert!(
        p3_loop.iter().all(|o| o.verdict() != Verdict::Violation),
        "safe loop shader should have 0 violations: {p3_loop:?}"
    );
}

#[test]
fn dxil_pass4_equal_input_cbv_and_inf_exact_sign() {
    let disp = solver();
    let src = "cbuffer Batch : register(b0) { float4 cClearColor : packoffset(c0); }; \
               float4 main(float4 pos : SV_Position) : SV_Target { return cClearColor; }";
    let Some(ps60) = compile_dxc("dx_clear_60", "ps_6_0", src, &[]) else {
        return;
    };
    let ps65 = compile_dxc("dx_clear_65", "ps_6_5", src, &[]).unwrap();

    let opts = DxilEquivOptions {
        unit_id: "dx_clear_equiv".into(),
        min_precision_as_fp16: false,
        cbv_mode: CbvBindingMode::EqualInput,
        cbv_bindings: None,
        comparison: ComparisonSpec {
            mode: ComparisonMode::BitExact,
            nan_rule: "canonical_equal".into(),
            inf_rule: "exact_sign".into(),
            ..Default::default()
        },
        engine_flags: EngineFeatureFlags::default(),
    };
    let (obs, _, _) = run_dxil_ps_mrt_equivalence(&ps60, &ps65, None, &opts, &disp).unwrap();
    for lane in ["MRT0.r", "MRT0.g", "MRT0.b", "MRT0.a"] {
        let r = obs.iter().find(|o| o.check_id.ends_with(lane)).unwrap();
        assert_eq!(
            r.verdict(),
            Verdict::ConditionalProven,
            "identical CBV ps_6_0 vs ps_6_5 should prove {lane}: {r:?}"
        );
    }

    // Negative control: changed output must still report VIOLATION!
    let ps65_bad = compile_dxc(
        "dx_clear_65_bad",
        "ps_6_5",
        "cbuffer Batch : register(b0) { float4 cClearColor : packoffset(c0); }; \
         float4 main(float4 pos : SV_Position) : SV_Target { return cClearColor + float4(1,0,0,0); }",
        &[],
    )
    .unwrap();
    let (obs_bad, _, _) =
        run_dxil_ps_mrt_equivalence(&ps60, &ps65_bad, None, &opts, &disp).unwrap();
    let r_bad = obs_bad
        .iter()
        .find(|o| o.check_id.ends_with("MRT0.r"))
        .unwrap();
    assert_eq!(
        r_bad.verdict(),
        Verdict::Violation,
        "mutated output must violate: {r_bad:?}"
    );
}

#[test]
fn dxbc_bitfield_switch_bounded_loop_and_post_barrier_tgsm_uniformity() {
    let disp = solver();
    // 1. SM5 bfi + ubfe TGSM indexing -> PROVEN bounds & race-free (0 unmodeled opcode UNKNOWNs!)
    let Some(bfi_safe) = compile_fxc(
        "dx_bfi_safe",
        "cs_5_0",
        "groupshared uint tile[64]; \
         RWStructuredBuffer<uint> dst : register(u0); \
         [numthreads(8,8,1)] void main(uint3 gtid : SV_GroupThreadID) { \
             uint idx = (gtid.x & 7u) | ((gtid.y & 7u) << 3u); \
             tile[idx] = countbits(idx); \
             GroupMemoryBarrierWithGroupSync(); \
             uint peer = ((gtid.x ^ 1u) & 7u) | ((gtid.y & 7u) << 3u); \
             dst[idx] = tile[peer]; \
         }",
    ) else {
        return;
    };
    let (_, p3_bfi) = run_dxbc_safety(&bfi_safe, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(
        p3_bfi
            .iter()
            .any(|o| o.check_id == "pass3.dxbc.shared_bounds" && o.verdict() == Verdict::Proven),
        "bfi/ubfe TGSM bounds must be PROVEN: {p3_bfi:?}"
    );
    assert!(
        p3_bfi
            .iter()
            .any(|o| o.check_id == "pass3.dxbc.shared_race" && o.verdict() == Verdict::Proven),
        "bfi/ubfe TGSM race check must be PROVEN: {p3_bfi:?}"
    );

    // 2. Bounded [loop] & [forcecase] switch: safe -> PROVEN, deep-iter OOB -> VIOLATION
    let loop_ok = compile_fxc(
        "dx_loop_ok",
        "cs_5_0",
        "groupshared uint s[16]; \
         RWStructuredBuffer<uint> dst : register(u0); \
         [numthreads(8,1,1)] void main(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) { \
             uint acc = 0; \
             [loop] for (uint k = 0; k < 4u; ++k) { acc += k; } \
             [forcecase] switch (gid.x & 3u) { \
                 case 0u: acc += 1u; break; \
                 case 1u: acc += 2u; break; \
                 default: acc += 3u; break; \
             } \
             s[tid] = acc; \
             GroupMemoryBarrierWithGroupSync(); \
             dst[tid] = s[tid ^ 1u]; \
         }",
    )
    .unwrap();
    let (p2_lk, p3_lk) =
        run_dxbc_safety(&loop_ok, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(
        p2_lk
            .iter()
            .any(|o| o.check_id == "pass2.dxbc.uniform_control" && o.verdict() == Verdict::Proven),
        "bounded loop + switch Pass 2 must be PROVEN: {p2_lk:?}"
    );
    assert!(
        p3_lk
            .iter()
            .any(|o| o.check_id == "pass3.dxbc.shared_bounds" && o.verdict() == Verdict::Proven),
        "bounded loop + switch TGSM bounds must be PROVEN: {p3_lk:?}"
    );

    let loop_oob = compile_fxc(
        "dx_loop_oob",
        "cs_5_0",
        "groupshared uint s[10]; \
         RWStructuredBuffer<uint> dst : register(u0); \
         [numthreads(8,1,1)] void main(uint tid : SV_GroupIndex) { \
             s[tid] = tid; \
             if (tid < 2u) { s[tid + 8u] = tid; } \
             GroupMemoryBarrierWithGroupSync(); \
             uint sum = 0; \
             [loop] for (uint k = 0; k < 4u; ++k) { sum += s[tid + k]; } \
             dst[tid] = sum; \
         }",
    )
    .unwrap();
    let (_, p3_loob) =
        run_dxbc_safety(&loop_oob, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(
        p3_loob
            .iter()
            .any(|o| o.check_id == "pass3.dxbc.shared_bounds" && o.verdict() == Verdict::Violation),
        "bounded loop OOB at k=3, tid=7 (index 10 >= 10) must be VIOLATION: {p3_loob:?}"
    );

    // A racing shared flag cannot establish uniformity after the barrier.
    // Pass 3 must still report the conflicting non-atomic writes in epoch 1.
    let shared_flag = compile_fxc(
        "dx_shared_flag",
        "cs_5_0",
        "groupshared uint LdsEarlyOut; \
         groupshared float DepthData[64]; \
         RWStructuredBuffer<float> dst : register(u0); \
         [numthreads(64,1,1)] void main(uint tid : SV_GroupIndex) { \
             if (tid == 0u) { LdsEarlyOut = 1u; } \
             GroupMemoryBarrierWithGroupSync(); \
             if (tid < 32u) { LdsEarlyOut = 0u; } \
             GroupMemoryBarrierWithGroupSync(); \
             if (LdsEarlyOut != 0u) { return; } \
             DepthData[tid] = (float)tid; \
             GroupMemoryBarrierWithGroupSync(); \
             dst[tid] = DepthData[tid ^ 1u]; \
         }",
    )
    .unwrap();
    for enable_sep in [false, true] {
        let mut opts = DxbcPassOptions::default();
        opts.engine_flags.enable_sep_heap = enable_sep;
        let (flag_uniformity, flag_safety) =
            run_dxbc_safety(&shared_flag, None, &opts, &disp).unwrap();
        assert!(
            flag_uniformity.iter().any(|o| o.verdict() == Verdict::Unknown),
            "a post-barrier agreement proof requires a race-free producing epoch (enable_sep={enable_sep}): {flag_uniformity:?}"
        );
        assert!(
            flag_safety
                .iter()
                .any(|o| o.check_id == "pass3.dxbc.shared_race" && o.verdict() == Verdict::Violation),
            "non-atomic WAW race on LdsEarlyOut in epoch 1 must still be caught (enable_sep={enable_sep}): {flag_safety:?}"
        );
    }
}

#[test]
fn dxbc_integer_neg_modifier_prefix_sum_bounds() {
    let disp = solver();
    // FXC compiles `tid - stride` inside a loop into `iadd r0, tid, -r1` (integer `op.neg` modifier!).
    // Must apply two's-complement `bvneg`, NOT FP sign-bit flip `fp.neg`!
    let Some(prefix_safe) = compile_fxc(
        "dx_prefix_safe",
        "cs_5_0",
        "groupshared uint s[16]; \
         RWStructuredBuffer<uint> dst : register(u0); \
         [numthreads(16,1,1)] void main(uint tid : SV_GroupIndex) { \
             s[tid] = tid + 1u; \
             GroupMemoryBarrierWithGroupSync(); \
             [loop] for (uint stride = 1u; stride < 16u; stride <<= 1u) { \
                 uint v = s[tid]; \
                 if (tid >= stride) { v += s[tid - stride]; } \
                 GroupMemoryBarrierWithGroupSync(); \
                 s[tid] = v; \
                 GroupMemoryBarrierWithGroupSync(); \
             } \
             dst[tid] = s[tid]; \
         }",
    ) else {
        return;
    };
    let (p2_safe, p3_safe) =
        run_dxbc_safety(&prefix_safe, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(
        p2_safe.iter().all(|o| o.verdict() == Verdict::Proven),
        "prefix sum Pass 2 barriers must be PROVEN: {p2_safe:?}"
    );
    assert!(
        p3_safe
            .iter()
            .any(|o| o.check_id == "pass3.dxbc.shared_bounds")
            && p3_safe
                .iter()
                .filter(|o| o.check_id == "pass3.dxbc.shared_bounds")
                .all(|o| o.verdict() == Verdict::Proven),
        "prefix sum tid - stride bounds must ALL be PROVEN (no fp.neg corruption!): {p3_safe:?}"
    );

    // Negative control: unguarded `tid - stride` underflows to 0xffff_ffff and MUST report VIOLATION!
    let prefix_oob = compile_fxc(
        "dx_prefix_oob",
        "cs_5_0",
        "groupshared uint s[16]; \
         RWStructuredBuffer<uint> dst : register(u0); \
         [numthreads(16,1,1)] void main(uint tid : SV_GroupIndex) { \
             s[tid] = tid + 1u; \
             GroupMemoryBarrierWithGroupSync(); \
             uint sum = 0u; \
             [loop] for (uint stride = 1u; stride < 8u; stride <<= 1u) { \
                 sum += s[tid - stride]; \
             } \
             dst[tid] = sum; \
         }",
    )
    .unwrap();
    let (_, p3_oob) =
        run_dxbc_safety(&prefix_oob, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(
        p3_oob
            .iter()
            .any(|o| o.check_id == "pass3.dxbc.shared_bounds" && o.verdict() == Verdict::Violation),
        "unguarded tid - stride underflow must report VIOLATION: {p3_oob:?}"
    );
}

#[test]
fn dxil_texture_store_cos_sin_and_legacy_f16_unblock_pass2_pass3() {
    let disp = solver();
    // 1. Safe compute shader using RWTexture2D (dx.op.textureStore 67), f16tof32 (131), cos (12), sin (13)
    let Some(safe_dxil) = compile_dxc(
        "dx_texstore_safe",
        "cs_6_0",
        "groupshared float tile[64]; \
         StructuredBuffer<uint> src : register(t0); \
         RWTexture2D<float> outTex : register(u0); \
         [numthreads(8,8,1)] void main(uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) { \
             float v = f16tof32(src[gidx]); \
             tile[gidx] = cos(v) + sin(v); \
             GroupMemoryBarrierWithGroupSync(); \
             float peer = tile[gidx ^ 1u]; \
             outTex[gtid.xy] = peer; \
         }",
        &[],
    ) else {
        return;
    };
    let safe_ir = lower_dxil_to_core_ir(
        &safe_dxil,
        &DxilLowerOptions {
            unit_id: "dx_texstore_safe".into(),
            ..Default::default()
        },
    )
    .unwrap();
    let p2_safe = run_pass2_core_ir(&safe_ir, &disp).unwrap();
    let p3_safe = run_pass3_core_ir(&safe_ir, None, &disp).unwrap();
    assert!(
        p2_safe
            .iter()
            .any(|o| o.check_id == "pass2.barrier_uniformity" && o.verdict() == Verdict::Proven),
        "RWTexture2D + f16tof32 + cos/sin Pass 2 must prove barrier uniformity (no textureStore abort): {p2_safe:?}"
    );
    assert!(
        p3_safe
            .iter()
            .any(|o| o.check_id == "pass3.oob.workgroup" && o.verdict() == Verdict::Proven),
        "RWTexture2D shader TGSM bounds must be PROVEN: {p3_safe:?}"
    );
    assert!(
        p3_safe
            .iter()
            .any(|o| o.check_id == "pass3.race.workgroup" && o.verdict() == Verdict::Proven),
        "RWTexture2D shader TGSM race check must be PROVEN: {p3_safe:?}"
    );
    assert!(
        p2_safe
            .iter()
            .chain(p3_safe.iter())
            .all(|o| !o.check_id.ends_with(".coverage")),
        "textureStore must not abort into coverage UNKNOWN: p2={p2_safe:?} p3={p3_safe:?}"
    );

    // 2. Negative control (HZB pattern): RWTexture2D + missing barrier TGSM race MUST be caught!
    let race_dxil = compile_dxc(
        "dx_texstore_race",
        "cs_6_0",
        "groupshared float tile[64]; \
         RWTexture2D<float> outTex : register(u0); \
         [numthreads(8,8,1)] void main(uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) { \
             tile[gidx] = (float)gidx; \
             float peer = tile[gidx ^ 1u]; \
             outTex[gtid.xy] = peer; \
         }",
        &[],
    )
    .unwrap();
    let race_ir = lower_dxil_to_core_ir(
        &race_dxil,
        &DxilLowerOptions {
            unit_id: "dx_texstore_race".into(),
            ..Default::default()
        },
    )
    .unwrap();
    let p3_race = run_pass3_core_ir(&race_ir, None, &disp).unwrap();
    assert!(
        p3_race
            .iter()
            .any(|o| o.check_id == "pass3.race.workgroup" && o.verdict() == Verdict::Violation),
        "RWTexture2D shader with TGSM race must report VIOLATION (HZB pattern): {p3_race:?}"
    );
}

#[path = "dx_frontends/audit.rs"]
mod audit;

#[path = "dx_frontends/sm5.rs"]
mod sm5;
