use serde_json::json;
use std::path::PathBuf;
use sv_dxbc_frontend::DxbcModule;
use sv_ir::*;
use sv_passes::*;
use sv_smt::*;

fn compile_fxc(name: &str, profile: &str, hlsl: &str) -> Option<DxbcModule> {
    let fxc = discover_windows_sdk_x64_tool("fxc.exe").expect("Windows SDK fxc.exe required");
    let dir = std::env::temp_dir();
    let name = format!("sv_dxbc_passes_{}_{name}", std::process::id());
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
        "fxc failed for {name}: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let m = DxbcModule::from_file(&out).unwrap();
    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&out);
    Some(m)
}

fn solver() -> SolverDispatcher {
    SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        ..Default::default()
    })
}

fn make_contract(expr: &str, host_verified: bool, witness: serde_json::Value) -> DomainContract {
    parse_and_validate_domain_contract(
        &json!({
            "schema_version": DOMAIN_CONTRACT_SCHEMA_VERSION,
            "contract_set_id": "dxbc_test",
            "symbols": [],
            "contracts": [{
                "contract_id": "c1",
                "expression": expr,
                "host_verified": host_verified
            }],
            "vacuity_guard": { "required": true, "canonical_witness": witness }
        })
        .to_string(),
    )
    .unwrap()
}

#[test]
fn dxbc_safety_tgsm_bounds_race_init_divzero_cbuffer_ddx_and_loops() {
    let disp = solver();
    let compute = |name: &str, body: &str| {
        compile_fxc(
            name,
            "cs_5_0",
            &format!(
                "groupshared uint bank[6]; RWStructuredBuffer<uint> dst : register(u2); \
                 [numthreads(3,2,1)] void main(uint i:SV_GroupIndex, uint3 g:SV_GroupID) {{ {body} }}"
            ),
        )
    };
    let Some(safe_m) = compute(
        "group_safe",
        "bank[i]=i; GroupMemoryBarrierWithGroupSync(); dst[i]=bank[i^1u];",
    ) else {
        return;
    };
    let (p2, p3) = run_dxbc_safety(&safe_m, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(p2
        .iter()
        .any(|o| o.check_id == "pass2.dxbc.uniform_control" && o.verdict() == Verdict::Proven));
    assert!(p3
        .iter()
        .any(|o| o.check_id == "pass3.dxbc.shared_bounds" && o.verdict() == Verdict::Proven));
    assert!(p3
        .iter()
        .any(|o| o.check_id == "pass3.dxbc.shared_initialized" && o.verdict() == Verdict::Proven));
    assert!(p3
        .iter()
        .any(|o| o.check_id == "pass3.dxbc.resource_bounds" && o.verdict() == Verdict::Unknown));

    let race_m = compute(
        "group_race",
        "bank[i>>1]=i; GroupMemoryBarrierWithGroupSync(); dst[i]=bank[i^1u];",
    )
    .unwrap();
    let (_, p3_r) = run_dxbc_safety(&race_m, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(p3_r
        .iter()
        .any(|o| o.check_id == "pass3.dxbc.shared_race" && o.verdict() == Verdict::Violation));

    let oob_m = compute(
        "group_oob",
        "bank[i+1]=i; GroupMemoryBarrierWithGroupSync(); dst[i]=bank[i^1u];",
    )
    .unwrap();
    let (_, p3_o) = run_dxbc_safety(&oob_m, None, &DxbcPassOptions::default(), &disp).unwrap();
    let hit = p3_o
        .iter()
        .find(|o| o.check_id == "pass3.dxbc.shared_bounds" && o.verdict() == Verdict::Violation)
        .unwrap();
    assert_eq!(hit.counterexample.as_ref().unwrap()["element"], json!(6));

    // Partial thread contract MUST NOT mask TGSM OOB!
    let lane_dc = make_contract("SV_GroupIndex < 4", false, json!({"SV_GroupIndex": 0}));
    let (_, p3_masked) =
        run_dxbc_safety(&oob_m, Some(&lane_dc), &DxbcPassOptions::default(), &disp).unwrap();
    assert!(p3_masked
        .iter()
        .any(|o| o.check_id == "pass3.dxbc.shared_bounds" && o.verdict() == Verdict::Violation));

    // Reflected cbuffer + structured view bounds
    let cb_m = compile_fxc(
        "cb_view",
        "cs_5_0",
        "cbuffer Params:register(b3){uint2 offset;}; RWStructuredBuffer<uint> dst:register(u2); \
         [numthreads(8,1,1)] void main(uint3 i:SV_GroupThreadID){dst[i.x+offset.y]=i.x;}",
    )
    .unwrap();
    for (val, hv, expected) in [
        (1, false, Verdict::ConditionalProven),
        (1, true, Verdict::Proven),
        (2, false, Verdict::Violation),
    ] {
        let dc = make_contract(
            &format!("Params.offset.y == {val} && dst.length == 9"),
            hv,
            json!({"Params.offset.y": val, "dst.length": 9}),
        );
        let (_, p3_cb) =
            run_dxbc_safety(&cb_m, Some(&dc), &DxbcPassOptions::default(), &disp).unwrap();
        let bound = p3_cb
            .iter()
            .find(|o| o.check_id == "pass3.dxbc.resource_bounds")
            .unwrap();
        assert_eq!(bound.verdict(), expected, "val={val} hv={hv}");
    }

    // udiv zero vs odd
    let div_bad = compute("div_zero", "dst[i]=31u/g.x;").unwrap();
    let div_ok = compute("div_odd", "dst[i]=31u/(g.x|1u);").unwrap();
    let (_, p3_db) = run_dxbc_safety(&div_bad, None, &DxbcPassOptions::default(), &disp).unwrap();
    let (_, p3_do) = run_dxbc_safety(&div_ok, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(p3_db
        .iter()
        .any(|o| o.check_id == "pass3.dxbc.div_zero" && o.verdict() == Verdict::Violation));
    assert!(p3_do
        .iter()
        .any(|o| o.check_id == "pass3.dxbc.div_zero" && o.verdict() == Verdict::Proven));

    // PS ddx uniform vs divergent + vs_4_0
    let ddx_ok = compile_fxc(
        "ddx_ok",
        "ps_5_0",
        "float main(float4 pos:SV_Position):SV_Target{return ddx(sin(pos.x));}",
    )
    .unwrap();
    let ddx_bad = compile_fxc(
        "ddx_bad",
        "ps_5_0",
        "float main(float4 pos:SV_Position):SV_Target{[branch] if(pos.x>1.0){return ddx(sin(pos.x));} return 0.0;}",
    )
    .unwrap();
    let (p2_ok, _) = run_dxbc_safety(&ddx_ok, None, &DxbcPassOptions::default(), &disp).unwrap();
    let (p2_bad, _) = run_dxbc_safety(&ddx_bad, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(p2_ok
        .iter()
        .any(|o| o.check_id == "pass2.dxbc.uniform_control" && o.verdict() == Verdict::Proven));
    assert!(p2_bad
        .iter()
        .any(|o| o.check_id == "pass2.dxbc.uniform_control" && o.verdict() == Verdict::Violation));

    // Dynamic loop & atomic fail closed to UNKNOWN
    let dyn_m = compute(
        "dyn_loop",
        "for(uint z=0;z<g.x;z++){bank[(i+z)%6]=i;GroupMemoryBarrierWithGroupSync();} dst[i]=bank[i^1u];",
    )
    .unwrap();
    let (p2_dyn, p3_dyn) =
        run_dxbc_safety(&dyn_m, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(p2_dyn.iter().any(|o| o.verdict() == Verdict::Unknown));
    assert!(p3_dyn.iter().any(|o| o.verdict() == Verdict::Unknown));

    let atom_m = compute(
        "atomic_g",
        "bank[i]=i; GroupMemoryBarrierWithGroupSync(); uint old; InterlockedAdd(bank[0],i,old); dst[i]=old;",
    )
    .unwrap();
    let (_, p3_at) = run_dxbc_safety(&atom_m, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(p3_at
        .iter()
        .any(|o| o.check_id == "pass3.dxbc.atomic" && o.verdict() == Verdict::Unknown));
}

#[test]
fn dxbc_equivalence_biteq_branch_float_rtz_ps_and_sample_level() {
    let disp = solver();
    let mk_cs = |name: &str, ty: &str, body: &str| {
        compile_fxc(
            name,
            "cs_5_0",
            &format!(
                "RWStructuredBuffer<{ty}> dst : register(u0); \
                 [numthreads(64,1,1)] void main(uint3 id:SV_GroupThreadID){{ uint x = id.x; {body} }}"
            ),
        )
    };
    let Some(old) = mk_cs("eq_old", "uint", "dst[x] = x + 64u;") else {
        return;
    };
    let equiv = mk_cs("eq_new", "uint", "dst[x] = x | 64u;").unwrap();
    let buggy = mk_cs("eq_bad", "uint", "dst[x] = x + 63u;").unwrap();

    let (r_eq, _, _) =
        run_pass4_dxbc(&old, &equiv, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(r_eq.iter().all(|o| o.verdict() == Verdict::Proven));

    let (r_bad, _, _) =
        run_pass4_dxbc(&old, &buggy, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(r_bad.iter().any(|o| o.verdict() == Verdict::Violation));

    // f32tof16 RTZ: 2051.0 -> 2050.0 != 2051.0
    let wide = mk_cs("eq_wide", "float", "dst[x] = float(x) + 2051.0;").unwrap();
    let packed = mk_cs(
        "eq_packed",
        "float",
        "dst[x] = f16tof32(f32tof16(float(x) + 2051.0));",
    )
    .unwrap();
    let (r_rtz, _, _) =
        run_pass4_dxbc(&wide, &packed, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(r_rtz.iter().any(|o| o.verdict() == Verdict::Violation));

    // Float strict epsilon boundary: |0.25390625 - 0.25| == 1/256
    let flt = mk_cs("eq_flt", "float", "dst[x] = float(x) * 0.5 + 0.25;").unwrap();
    let flt_near = mk_cs("eq_fltn", "float", "dst[x] = float(x) * 0.5 + 0.25390625;").unwrap();
    let opts_ok = DxbcPassOptions {
        comparison: ComparisonSpec {
            mode: ComparisonMode::StrictEpsilon,
            epsilon: Some(0.005),
            ..Default::default()
        },
        ..Default::default()
    };
    let (r_eps_ok, _, _) = run_pass4_dxbc(&flt, &flt_near, None, &opts_ok, &disp).unwrap();
    assert!(r_eps_ok.iter().all(|o| o.verdict() == Verdict::Proven));

    let opts_tight = DxbcPassOptions {
        comparison: ComparisonSpec {
            mode: ComparisonMode::StrictEpsilon,
            epsilon: Some(1.0 / 256.0),
            ..Default::default()
        },
        ..Default::default()
    };
    let (r_eps_bad, _, _) = run_pass4_dxbc(&flt, &flt_near, None, &opts_tight, &disp).unwrap();
    assert!(r_eps_bad.iter().any(|o| o.verdict() == Verdict::Violation));
    for (mut opts, expected) in [(opts_ok, Verdict::Proven), (opts_tight, Verdict::Violation)] {
        opts.engine_flags.enable_sep_heap = true;
        let (obs, _, _) = run_pass4_dxbc(&flt, &flt_near, None, &opts, &disp).unwrap();
        assert_eq!(
            obs.iter().map(|o| o.verdict()).collect::<Vec<_>>(),
            vec![expected]
        );
    }

    // Overflowing index guard: x vs x | 0x40000000u must NOT prove!
    let idx_ok = mk_cs("eq_idx", "uint", "dst[x] = x;").unwrap();
    let idx_ov = mk_cs("eq_idxov", "uint", "dst[x | 0x40000000u] = x;").unwrap();
    let (r_ov, _, _) =
        run_pass4_dxbc(&idx_ok, &idx_ov, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(r_ov
        .iter()
        .any(|o| !matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven)));

    // PS SV_Position pixel center witness
    let ps_old = compile_fxc(
        "ps_a_old",
        "ps_5_0",
        "float4 main(float4 p:SV_Position):SV_Target0 { return float4(p.xy, 1.0, 0.25); }",
    )
    .unwrap();
    let ps_bad = compile_fxc(
        "ps_a_bad",
        "ps_5_0",
        "float4 main(float4 p:SV_Position):SV_Target0 { return float4(p.xy, 1.0, 0.5); }",
    )
    .unwrap();
    let (r_ps, _, _) =
        run_pass4_dxbc(&ps_old, &ps_bad, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(r_ps.iter().any(|o| o.verdict() == Verdict::Violation));

    // GenMipR32F SampleLevel: equiv -> PROVEN, bad -> VIOLATION, other texture -> UNKNOWN
    let mip_old = compile_fxc(
        "mip_old",
        "cs_5_0",
        "Texture2D<float> SrcTex : register(t0); SamplerState LinearClamp : register(s0); \
         RWTexture2D<float> DstTex : register(u0); \
         [numthreads(8,8,1)] void main(uint3 dtid : SV_DispatchThreadID) { \
             float2 uv = (float2(dtid.xy) + 0.5) * 0.125; \
             DstTex[dtid.xy] = SrcTex.SampleLevel(LinearClamp, uv, 0.0); \
         }",
    )
    .unwrap();
    let mip_equiv = compile_fxc(
        "mip_equiv",
        "cs_5_0",
        "Texture2D<float> SrcTex : register(t0); SamplerState LinearClamp : register(s0); \
         RWTexture2D<float> DstTex : register(u0); \
         [numthreads(8,8,1)] void main(uint3 dtid : SV_DispatchThreadID) { \
             float2 uv = (float2(dtid.xy) + float2(0.5, 0.5)) * float2(0.125, 0.125); \
             DstTex[dtid.xy] = SrcTex.SampleLevel(LinearClamp, uv, 0.0); \
         }",
    )
    .unwrap();
    let mip_bad = compile_fxc(
        "mip_bad",
        "cs_5_0",
        "Texture2D<float> SrcTex : register(t0); SamplerState LinearClamp : register(s0); \
         RWTexture2D<float> DstTex : register(u0); \
         [numthreads(8,8,1)] void main(uint3 dtid : SV_DispatchThreadID) { \
             float2 uv = (float2(dtid.xy) + 0.5) * 0.125; \
             DstTex[dtid.xy] = SrcTex.SampleLevel(LinearClamp, uv, 1.0); \
         }",
    )
    .unwrap();
    let mip_other = compile_fxc(
        "mip_other",
        "cs_5_0",
        "Texture2D<float> SrcTex : register(t0); Texture2D<float> OtherTex : register(t1); \
         SamplerState LinearClamp : register(s0); RWTexture2D<float> DstTex : register(u0); \
         [numthreads(8,8,1)] void main(uint3 dtid : SV_DispatchThreadID) { \
             float2 uv = (float2(dtid.xy) + 0.5) * 0.125; \
             DstTex[dtid.xy] = OtherTex.SampleLevel(LinearClamp, uv, 0.0); \
         }",
    )
    .unwrap();
    let (r_mip_eq, _, _) = run_pass4_dxbc(
        &mip_old,
        &mip_equiv,
        None,
        &DxbcPassOptions::default(),
        &disp,
    )
    .unwrap();
    assert!(
        r_mip_eq.iter().all(|o| o.verdict() == Verdict::Proven),
        "mip_equiv got: {r_mip_eq:?}"
    );
    let (r_mip_bad, _, _) =
        run_pass4_dxbc(&mip_old, &mip_bad, None, &DxbcPassOptions::default(), &disp).unwrap();
    assert!(
        r_mip_bad.iter().any(|o| o.verdict() == Verdict::Violation),
        "mip_bad got: {r_mip_bad:?}"
    );
    let (r_mip_oth, _, _) = run_pass4_dxbc(
        &mip_old,
        &mip_other,
        None,
        &DxbcPassOptions::default(),
        &disp,
    )
    .unwrap();
    assert!(
        r_mip_oth
            .iter()
            .any(|o| !matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven)),
        "mip_other got: {r_mip_oth:?}"
    );
    // Negative control: differs only when tid.x != 0 -> fixed witness at tid=(0,0,0) must NOT promote to PROVEN!
    let mip_tid_mutant = compile_fxc(
        "mip_tid_mut",
        "cs_5_0",
        "Texture2D<float> SrcTex : register(t0); SamplerState LinearClamp : register(s0); \
         RWTexture2D<float> DstTex : register(u0); \
         [numthreads(8,8,1)] void main(uint3 dtid : SV_DispatchThreadID) { \
             float2 uv = (float2(dtid.xy) + (dtid.x == 0u ? 0.5 : 0.25)) * 0.125; \
             DstTex[dtid.xy] = SrcTex.SampleLevel(LinearClamp, uv, 0.0); \
         }",
    )
    .unwrap();
    let (r_mip_mut, _, _) = run_pass4_dxbc(
        &mip_old,
        &mip_tid_mutant,
        None,
        &DxbcPassOptions::default(),
        &disp,
    )
    .unwrap();
    assert!(
        r_mip_mut.iter().any(|o| o.verdict() == Verdict::Unknown),
        "mip_tid_mutant got: {r_mip_mut:?}"
    );

    // Cbuffer contract equivalence: CONDITIONAL_PROVEN when contract ensures offset==0, VIOLATION when violated
    let cb_old = compile_fxc(
        "cb_eq_old",
        "cs_5_0",
        "cbuffer Params : register(b0) { uint shift; }; RWStructuredBuffer<uint> dst : register(u0); \
         [numthreads(8,1,1)] void main(uint3 id : SV_GroupThreadID) { dst[id.x] = id.x + shift; }",
    )
    .unwrap();
    let cb_new = compile_fxc(
        "cb_eq_new",
        "cs_5_0",
        "cbuffer Params : register(b0) { uint shift; }; RWStructuredBuffer<uint> dst : register(u0); \
         [numthreads(8,1,1)] void main(uint3 id : SV_GroupThreadID) { dst[id.x] = id.x; }",
    )
    .unwrap();
    let dc_zero = make_contract("Params.shift == 0", false, json!({"Params.shift": 0}));
    let (r_cb_ok, _, _) = run_pass4_dxbc(
        &cb_old,
        &cb_new,
        Some(&dc_zero),
        &DxbcPassOptions::default(),
        &disp,
    )
    .unwrap();
    assert!(
        r_cb_ok
            .iter()
            .any(|o| o.verdict() == Verdict::ConditionalProven),
        "cb_ok got: {r_cb_ok:?}"
    );
    let dc_one = make_contract("Params.shift == 1", false, json!({"Params.shift": 1}));
    let (r_cb_bad, _, _) = run_pass4_dxbc(
        &cb_old,
        &cb_new,
        Some(&dc_one),
        &DxbcPassOptions::default(),
        &disp,
    )
    .unwrap();
    assert!(
        r_cb_bad.iter().any(|o| o.verdict() == Verdict::Violation),
        "cb_bad got: {r_cb_bad:?}"
    );

    let _ = PathBuf::new();
}

#[test]
fn raw_uav_bounds_include_every_written_lane_and_forward_prior_stores() {
    let Some(vector) = compile_fxc("span_probe", "cs_5_0",
        "RWByteAddressBuffer b : register(u0); [numthreads(1,1,1)] void main(){ b.Store2(4, uint2(7,9)); }") else { return };
    let disp = solver();
    for (bytes, expected) in [(8, Verdict::Violation), (12, Verdict::Proven)] {
        let dc = make_contract(
            &format!("b.byte_length == {bytes}"),
            true,
            json!({"b.byte_length":bytes}),
        );
        let (_, obs) =
            run_dxbc_safety(&vector, Some(&dc), &DxbcPassOptions::default(), &disp).unwrap();
        assert!(
            obs.iter()
                .any(|o| o.check_id == "pass3.dxbc.resource_bounds" && o.verdict() == expected),
            "{obs:?}"
        );
    }
    let shader = |name, value| {
        compile_fxc(name, "cs_5_0", &format!(
        "cbuffer Ctrl:register(b0){{uint src; uint at;}} RWByteAddressBuffer b:register(u0); RWStructuredBuffer<uint> dst:register(u1); [numthreads(1,1,1)] void main(){{b.Store(src,123u); dst[0]={value};}}")).unwrap()
    };
    let load = shader("load_probe", "b.Load(at)");
    assert!(load.bytecode.instructions.iter().any(|i| i.opcode == 165));
    let direct = shader("literal_probe", "123u");
    let dc = make_contract(
        "Ctrl.src == 0 && Ctrl.at == 0",
        true,
        json!({"Ctrl.src":0,"Ctrl.at":0}),
    );
    let (obs, _, _) = run_pass4_dxbc(
        &load,
        &direct,
        Some(&dc),
        &DxbcPassOptions::default(),
        &disp,
    )
    .unwrap();
    assert!(
        !obs.is_empty() && obs.iter().all(|o| o.verdict() == Verdict::Proven),
        "{obs:?}"
    );
}
