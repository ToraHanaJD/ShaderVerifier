use serde_json::json;
use sv_ir::*;
use sv_msl_frontend::*;
use sv_passes::*;
use sv_smt::*;

const HDR: &str = "#include <metal_stdlib>\nusing namespace metal;\n";

fn solver() -> SolverDispatcher {
    SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        ..Default::default()
    })
}

fn parse_msl(src: &str, local_size: Option<[u32; 3]>, fast_math: bool) -> MslModule {
    parse_msl_source(
        &format!("{HDR}{src}"),
        "test.metal",
        MslMetadata {
            os_target: Some("macos".into()),
            msl_version: Some("2.0".into()),
            fast_math: Some(fast_math),
            local_size,
            ..Default::default()
        },
    )
    .unwrap()
}

fn agg_verdict(obs: &[ObligationReceipt]) -> Verdict {
    let mut v = Verdict::Proven;
    for o in obs {
        let ov = o.verdict();
        if ov == Verdict::Violation {
            return Verdict::Violation;
        }
        if matches!(ov, Verdict::ToolError | Verdict::Timeout) {
            return ov;
        }
        if ov == Verdict::Unknown {
            v = Verdict::Unknown;
        } else if ov == Verdict::ConditionalProven && v == Verdict::Proven {
            v = Verdict::ConditionalProven;
        }
    }
    v
}

#[test]
fn msl_argument_buffer_footprints_and_physical_indices() {
    let disp = solver();
    // 1. Argument buffer IDs are parent-scoped (`buffer:0:id2/buffer:0:id3`), NOT global texture bindings
    let src = "struct Resources { texture2d<float> img [[id(2)]]; sampler smp [[id(3)]]; }; \
               kernel void main0(constant Resources& a [[buffer(0)]], constant Resources& b [[buffer(1)]], device float* out [[buffer(2)]]) { \
               out[0] = a.img.sample(a.smp, float2(0.5f), level(0.0f)).x; }";
    let changed = src.replace("a.img.sample(a.smp", "b.img.sample(b.smp");
    let m_old = parse_msl(src, Some([1, 1, 1]), false);
    let m_chg = parse_msl(&changed, Some([1, 1, 1]), false);
    let cert_val = json!({
        "msl:buffer:0:id2/buffer:0:id3": {
            "id": "one-view",
            "texture_view_sha256": "1".repeat(64),
            "sampler_state_sha256": "2".repeat(64),
            "global_normalized_uv": true,
            "view_kind": "color_float_2d",
            "max_abs_derivative_uv": [1, 1],
            "max_uv_delta": 0,
            "per_side_abs_error": 0,
            "max_abs_result": 2
        }
    });
    let opts = MslPassOptions {
        dispatch_groups: Some([1, 1, 1]),
        sample_footprints: parse_sample_footprints_map(&cert_val),
        ..Default::default()
    };
    let (r_chg, _, _) = run_pass4_msl(&m_old, &m_chg, None, &opts, &disp).unwrap();
    assert!(!matches!(
        agg_verdict(&r_chg),
        Verdict::Proven | Verdict::ConditionalProven
    ));
    let (r_same, _, _) = run_pass4_msl(&m_old, &m_old, None, &opts, &disp).unwrap();
    assert_eq!(agg_verdict(&r_same), Verdict::ConditionalProven);

    // 2. Physical texture bindings (not names) and parent buffer slot identity
    let mk_tex = |slot: &str, name: &str, val: u32, parent: Option<u32>| {
        if let Some(p) = parent {
            parse_msl(
                &format!(
                    "struct Resources {{ texture2d<uint, access::write> {name} [[id({slot})]]; }}; \
                     kernel void main0(constant Resources& r [[buffer({p})]]) {{ r.{name}.write(uint4({val}u), uint2(0u)); }}"
                ),
                Some([1, 1, 1]),
                false,
            )
        } else {
            parse_msl(
                &format!(
                    "kernel void main0(texture2d<uint, access::write> {name} [[texture({slot})]]) {{ {name}.write(uint4({val}u), uint2(0u)); }}"
                ),
                Some([1, 1, 1]),
                false,
            )
        }
    };
    let opts_unit = MslPassOptions {
        dispatch_groups: Some([1, 1, 1]),
        ..Default::default()
    };
    for parent in [None, Some(2)] {
        let base = mk_tex("0", "dst", 7, parent);
        let moved = mk_tex("1", "dst", 7, parent);
        let renamed = mk_tex("0", "renamed", 7, parent);
        let diff_val = mk_tex("0", "dst", 6, parent);
        assert_eq!(
            agg_verdict(
                &run_pass4_msl(&base, &moved, None, &opts_unit, &disp)
                    .unwrap()
                    .0
            ),
            Verdict::Violation
        );
        assert_eq!(
            agg_verdict(
                &run_pass4_msl(&base, &renamed, None, &opts_unit, &disp)
                    .unwrap()
                    .0
            ),
            Verdict::Proven
        );
        assert_eq!(
            agg_verdict(
                &run_pass4_msl(&base, &diff_val, None, &opts_unit, &disp)
                    .unwrap()
                    .0
            ),
            Verdict::Violation
        );
        if parent.is_some() {
            let diff_parent = mk_tex("0", "dst", 7, Some(3));
            assert_eq!(
                agg_verdict(
                    &run_pass4_msl(&base, &diff_parent, None, &opts_unit, &disp)
                        .unwrap()
                        .0
                ),
                Verdict::Violation
            );
        }
    }

    // 3. Attribute index literals: `0+1` -> UNKNOWN, `0` vs `0x1` -> VIOLATION, `8` vs `010` -> PROVEN, `1u` vs `0x1` -> PROVEN
    let mk_buf = |idx: &str| {
        parse_msl(
            &format!("kernel void main0(device uint* dst [[buffer({idx})]]) {{ dst[0]=7u; }}"),
            Some([1, 1, 1]),
            false,
        )
    };
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&mk_buf("0"), &mk_buf("0+1"), None, &opts_unit, &disp)
                .unwrap()
                .0
        ),
        Verdict::Unknown
    );
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&mk_buf("0"), &mk_buf("0x1"), None, &opts_unit, &disp)
                .unwrap()
                .0
        ),
        Verdict::Violation
    );
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&mk_buf("8"), &mk_buf("010"), None, &opts_unit, &disp)
                .unwrap()
                .0
        ),
        Verdict::Proven
    );
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&mk_buf("1u"), &mk_buf("0x1"), None, &opts_unit, &disp)
                .unwrap()
                .0
        ),
        Verdict::Proven
    );
}

#[test]
fn msl_integer_abi_half_ftz_return_conversion_and_fast_math() {
    let disp = solver();
    let cmp_frag = |ty: &str, a: &str, b: &str| {
        let ma = parse_msl(
            &format!("fragment {ty} main0() {{ return {a}; }}"),
            None,
            false,
        );
        let mb = parse_msl(
            &format!("fragment {ty} main0() {{ return {b}; }}"),
            None,
            false,
        );
        let (obs, _, _) = run_pass4_msl(&ma, &mb, None, &MslPassOptions::default(), &disp).unwrap();
        obs
    };

    // Integer ABI widening/signedness rules
    for (ty, expr, exact, wrong) in [
        ("int", "ushort(65535u)", "65535", "-1"),
        ("uint", "short(-1)", "0xffffffffu", "65535u"),
        (
            "uint",
            "uint(short(ushort(65535u)))",
            "0xffffffffu",
            "65535u",
        ),
        ("int", "int(ushort(short(-1)))", "65535", "-1"),
        ("float", "float(uint(-1))", "4294967296.0f", "-1.0f"),
        ("float", "float(int(0xffffffffu))", "-1.0f", "4294967296.0f"),
        ("int", "ushort(0x12340001u)", "1", "2"),
    ] {
        assert_eq!(
            agg_verdict(&cmp_frag(ty, expr, exact)),
            Verdict::Proven,
            "{ty}: {expr} == {exact}"
        );
        assert_eq!(
            agg_verdict(&cmp_frag(ty, expr, wrong)),
            Verdict::Violation,
            "{ty}: {expr} != {wrong}"
        );
    }

    // Direct return conversion & float-to-int representability guard
    assert_eq!(
        agg_verdict(&cmp_frag("half", "1.0001f", "1.0002f")),
        Verdict::Proven
    );
    assert_eq!(
        agg_verdict(&cmp_frag("half", "1.0001f", "1.001f")),
        Verdict::Violation
    );
    assert_eq!(
        agg_verdict(&cmp_frag("int", "1.25f", "1.75f")),
        Verdict::Proven
    );
    assert_eq!(
        agg_verdict(&cmp_frag("int", "1.75f", "2.25f")),
        Verdict::Violation
    );
    let oob_ret = cmp_frag("int", "1.0e20f", "0");
    assert_eq!(agg_verdict(&oob_ret), Verdict::Unknown);
    assert!(oob_ret.iter().all(|o| o.counterexample.is_none()));

    // Convert before merging returns in branches
    let br_a = parse_msl(
        "fragment half main0(float4 p [[position]]) { if(p.x==0.5f){return 1.0001f;} return half(1.0f); }",
        None,
        false,
    );
    let br_b = parse_msl(
        "fragment half main0(float4 p [[position]]) { return half(1.0f); }",
        None,
        false,
    );
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&br_a, &br_b, None, &MslPassOptions::default(), &disp)
                .unwrap()
                .0
        ),
        Verdict::Proven
    );

    // Half subnormal FTZ: dual-mode -> VIOLATION unless named (device, compiler, ftz_fp16=true)!
    let h_a = parse_msl(
        "kernel void main0(device float* v [[buffer(0)]]) { half h = half(0.000030517578125f); v[0] = float(h); }",
        Some([1, 1, 1]),
        false,
    );
    let h_b = parse_msl(
        "kernel void main0(device float* v [[buffer(0)]]) { half h = half(0.000030517578125f); v[0] = 0.0f; }",
        Some([1, 1, 1]),
        false,
    );
    let opts_dual = MslPassOptions {
        dispatch_groups: Some([1, 1, 1]),
        fp_mode: FpModeKind::DualModeSymbolic,
        precision_contract: None,
        ..Default::default()
    };
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&h_a, &h_b, None, &opts_dual, &disp)
                .unwrap()
                .0
        ),
        Verdict::Violation
    );
    let opts_ftz = MslPassOptions {
        dispatch_groups: Some([1, 1, 1]),
        precision_contract: Some(MetalPrecisionContract {
            device: "D".into(),
            compiler: "C".into(),
            ftz_fp16: true,
        }),
        ..Default::default()
    };
    assert_eq!(
        agg_verdict(&run_pass4_msl(&h_a, &h_b, None, &opts_ftz, &disp).unwrap().0),
        Verdict::Proven
    );

    // Fast-math guard: FP kernel fails closed UNKNOWN; integer kernel exempt -> PROVEN!
    let fp_fm = parse_msl(
        "kernel void main0(device float* v [[buffer(0)]]) { v[0] = 1.0f + 2.0f; }",
        Some([1, 1, 1]),
        true,
    );
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&fp_fm, &fp_fm, None, &opts_dual, &disp)
                .unwrap()
                .0
        ),
        Verdict::Unknown
    );
    let int_fm = parse_msl(
        "kernel void main0(device uint* v [[buffer(0)]]) { v[0] = 1u + 2u; }",
        Some([1, 1, 1]),
        true,
    );
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&int_fm, &int_fm, None, &opts_dual, &disp)
                .unwrap()
                .0
        ),
        Verdict::Proven
    );
}

#[test]
fn msl_local_initialization_and_stage_inputs_outputs() {
    let disp = solver();
    let opts = MslPassOptions {
        dispatch_groups: Some([1, 1, 1]),
        ..Default::default()
    };
    let mk_init = |body: &str| {
        parse_msl(
            &format!(
                "struct Pair {{ uint a; uint b; }}; \
                 kernel void main0(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {{ {body} }}"
            ),
            Some([2, 1, 1]),
            false,
        )
    };
    let ref_m = mk_init("out[tid] = 0u;");
    for (body, expected) in [
        ("uint x; out[tid]=x;", Verdict::Unknown),
        ("uint x; if(tid==0u) x=0u; out[tid]=x;", Verdict::Unknown),
        ("uint x; x=0u; out[tid]=x;", Verdict::Proven),
        ("uint x; out[tid]=0u;", Verdict::Proven),
        ("uint2 v; v.x=0u; out[tid]=v.y;", Verdict::Unknown),
        ("uint2 v; v.x=0u; out[tid]=v.x;", Verdict::Proven),
        ("Pair p; p.a=0u; out[tid]=p.b;", Verdict::Unknown),
        ("Pair p; p.a=0u; out[tid]=p.a;", Verdict::Proven),
    ] {
        let (obs, _, _) = run_pass4_msl(&mk_init(body), &ref_m, None, &opts, &disp).unwrap();
        assert_eq!(agg_verdict(&obs), expected, "body={body}");
        if expected == Verdict::Unknown {
            assert!(obs.iter().all(|o| o.counterexample.is_none()));
        }
    }

    // Stage inputs: rename preserves PROVEN, different location/full user label -> VIOLATION,
    // mismatched type or interpolation -> UNKNOWN with counterexample=None
    let stage_in = |fields: &str, expr: &str, stage: &str, st: &str, par: &str| {
        parse_msl(
            &format!("struct {st} {{ {fields} }}; {stage} float4 main0({st} {par} [[stage_in]]) {{ return float4({expr}); }}"),
            None,
            false,
        )
    };
    let f0 = stage_in("float4 x [[user(locn7)]];", "p.x", "fragment", "In", "p");
    let f0_ren = stage_in(
        "float4 renamed [[user(locn7)]];",
        "q.renamed",
        "fragment",
        "Renamed",
        "q",
    );
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&f0, &f0_ren, None, &MslPassOptions::default(), &disp)
                .unwrap()
                .0
        ),
        Verdict::Proven
    );
    let u_a = stage_in("float x [[user(locn0)]];", "p.x", "fragment", "In", "p");
    let u_b = stage_in("float x [[user(locn00)]];", "p.x", "fragment", "In", "p");
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&u_a, &u_b, None, &MslPassOptions::default(), &disp)
                .unwrap()
                .0
        ),
        Verdict::Violation
    );
    let u_flat = stage_in(
        "float x [[user(locn0), flat]];",
        "p.x",
        "fragment",
        "In",
        "p",
    );
    let u_persp = stage_in(
        "float x [[user(locn0), center_perspective]];",
        "p.x",
        "fragment",
        "In",
        "p",
    );
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&u_a, &u_flat, None, &MslPassOptions::default(), &disp)
                .unwrap()
                .0
        ),
        Verdict::Unknown
    );
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&u_a, &u_persp, None, &MslPassOptions::default(), &disp)
                .unwrap()
                .0
        ),
        Verdict::Proven
    );

    // Direct vs struct output signature equivalence & half4 mismatch -> UNKNOWN
    let dir_ps = parse_msl(
        "fragment float4 main0() { return float4(1.0f); }",
        None,
        false,
    );
    let st_ps = parse_msl("struct R { float4 f [[color(0)]]; }; fragment R main0() { R r; r.f=float4(1.0f); return r; }", None, false);
    let h_ps = parse_msl("struct R { half4 f [[color(0)]]; }; fragment R main0() { R r; r.f=half4(1.0f); return r; }", None, false);
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&dir_ps, &st_ps, None, &MslPassOptions::default(), &disp)
                .unwrap()
                .0
        ),
        Verdict::Proven
    );
    assert_eq!(
        agg_verdict(
            &run_pass4_msl(&dir_ps, &h_ps, None, &MslPassOptions::default(), &disp)
                .unwrap()
                .0
        ),
        Verdict::Unknown
    );
}

#[test]
fn unbound_local_size_and_empty_dispatch_cannot_certify_a_kernel() {
    let src = "kernel void main0(device uint* out [[buffer(0)]], uint lid [[thread_position_in_threadgroup]]) { out[0] = lid; }";
    let unknown_size = parse_msl(src, None, false);
    let known_size = parse_msl(src, Some([4, 1, 1]), false);
    let disp = solver();
    for (module, dispatch) in [(&unknown_size, [1, 1, 1]), (&known_size, [1, 0, 1])] {
        let opts = MslPassOptions {
            dispatch_groups: Some(dispatch),
            ..Default::default()
        };
        let (obs, _, _) = run_pass4_msl(module, module, None, &opts, &disp).unwrap();
        assert_eq!(obs[0].verdict(), Verdict::Unknown);
        let (_, obs) = run_msl_safety(module, None, &opts, &disp).unwrap();
        assert_eq!(obs[0].verdict(), Verdict::Unknown);
    }
}
