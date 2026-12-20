use serde_json::json;
use sv_gles_frontend::*;
use sv_ir::*;
use sv_passes::*;
use sv_smt::*;

fn solver() -> SolverDispatcher {
    SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        ..Default::default()
    })
}

fn agg(obs: &[ObligationReceipt]) -> Verdict {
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
fn gles_buffer_precision_mediump_exp2_unknown_and_highp_conditional_proven() {
    let disp = solver();
    let mk_shader = |surface: &str, precision: &str, field: &str| {
        let storage = if surface == "ubo" {
            "std140,binding=1) uniform"
        } else {
            "std430,binding=1) readonly buffer"
        };
        let local = if surface == "local" {
            format!("{precision} float v = p.{field};")
        } else {
            String::new()
        };
        let arg = if surface == "local" {
            "v".to_string()
        } else {
            format!("p.{field}")
        };
        let src = format!(
            "#version 310 es\nprecision highp float;\nprecision highp int;\n\
             layout(local_size_x=1) in;\n\
             layout({storage} P {{ {precision} float x; {precision} float y; }} p;\n\
             layout(std430,binding=0) buffer O {{ highp float data[]; }} o;\n\
             void main() {{ {local} o.data[0] = exp2({arg}); }}\n"
        );
        parse_gles_source(&src, "w1.comp", ShaderStage::Cs).unwrap()
    };

    let dc = parse_and_validate_domain_contract(
        &json!({
            "schema_version": DOMAIN_CONTRACT_SCHEMA_VERSION,
            "contract_set_id": "gles_w1",
            "symbols": [],
            "contracts": [{
                "contract_id": "values",
                "expression": "x == 0.700873076915741 && y == 0.7008731961250305",
                "host_verified": false
            }],
            "vacuity_guard": {
                "required": true,
                "canonical_witness": {
                    "x": 0.700873076915741,
                    "y": 0.7008731961250305
                }
            },
            "comparison_spec": {
                "mode": "strict_epsilon",
                "epsilon": 0.0001,
                "math_justification": "highp exp2 envelope tolerance",
                "signed_zero_rule": "ignore_sign"
            }
        })
        .to_string(),
    )
    .unwrap();

    let pc = GlesPrecisionContract::parse_json(&json!({
        "device": "fixture",
        "compiler": "reference",
        "mediump_float": "fp32"
    }));
    let opts = GlesPassOptions {
        unit_id: "gles_w1".into(),
        comparison: dc.comparison_spec.clone(),
        dispatch_groups: Some([1, 1, 1]),
        precision_contract: pc,
        ..Default::default()
    };

    // mediump MUST stay UNKNOWN across ssbo, ubo, local even under fp32 realization!
    for surface in ["ssbo", "ubo", "local"] {
        let a = mk_shader(surface, "mediump", "x");
        let b = mk_shader(surface, "mediump", "y");
        let (obs, _, _) = run_pass4_gles(&a, &b, Some(&dc), &opts, &disp).unwrap();
        assert_eq!(agg(&obs), Verdict::Unknown, "mediump {surface} got {obs:?}");
        assert!(obs.iter().all(|o| o.counterexample.is_none()));
    }

    // highp exp2 gets CONDITIONAL_PROVEN across ssbo, ubo, local!
    for surface in ["ssbo", "ubo", "local"] {
        let a = mk_shader(surface, "highp", "x");
        let b = mk_shader(surface, "highp", "y");
        let (obs, _, _) = run_pass4_gles(&a, &b, Some(&dc), &opts, &disp).unwrap();
        assert_eq!(
            agg(&obs),
            Verdict::ConditionalProven,
            "highp {surface} got {obs:?}"
        );
    }
}

#[test]
fn gles_safety_profiles_native_fp16_guard_and_malformed_contracts() {
    let disp = solver();
    let mk_div = |sub: u32| {
        let src = format!(
            "#version 310 es\nprecision highp float;\nlayout(local_size_x=1) in;\n\
             layout(std430,binding=0) buffer Out {{ highp float x[]; }} o;\n\
             void main() {{ mediump float y = 2049.0; highp float wide = y; highp float den = wide - {sub}.0; o.x[0] = 1.0/den; }}\n"
        );
        parse_gles_source(&src, "div.comp", ShaderStage::Cs).unwrap()
    };

    // Unnamed profiles catch BOTH 2048 (fp16) and 2049 (fp32) as VIOLATION, and 2047 as UNKNOWN!
    for sub in [2048u32, 2049] {
        let (_, p3) = run_gles_safety(
            &mk_div(sub),
            None,
            &GlesPassOptions {
                dispatch_groups: Some([1, 1, 1]),
                ..Default::default()
            },
            &disp,
        )
        .unwrap();
        assert!(
            p3.iter()
                .any(|o| o.check_id == "pass3.domain.fp_div_zero"
                    && o.verdict() == Verdict::Violation)
        );
    }
    let (_, p3_safe_unnamed) = run_gles_safety(
        &mk_div(2047),
        None,
        &GlesPassOptions {
            dispatch_groups: Some([1, 1, 1]),
            ..Default::default()
        },
        &disp,
    )
    .unwrap();
    assert!(p3_safe_unnamed
        .iter()
        .any(|o| o.check_id == "pass3.domain.fp_div_zero" && o.verdict() == Verdict::Unknown));

    // Named widths distinguish 2048 vs 2049!
    for width in ["fp32", "fp16"] {
        for sub in [2047u32, 2048, 2049] {
            let bad = sub == if width == "fp16" { 2048 } else { 2049 };
            let pc = GlesPrecisionContract::parse_json(&json!({
                "device": "D",
                "compiler": "C",
                "mediump_float": width
            }));
            let (_, p3) = run_gles_safety(
                &mk_div(sub),
                None,
                &GlesPassOptions {
                    dispatch_groups: Some([1, 1, 1]),
                    precision_contract: pc,
                    ..Default::default()
                },
                &disp,
            )
            .unwrap();
            let site = p3
                .iter()
                .find(|o| o.check_id == "pass3.domain.fp_div_zero")
                .unwrap();
            assert_eq!(
                site.verdict(),
                if bad {
                    Verdict::Violation
                } else {
                    Verdict::Proven
                },
                "width={width} sub={sub}"
            );
        }
    }

    // Malformed precision_contract -> UNKNOWN
    let bad_pc = GlesPrecisionContract::parse_json(&json!({
        "device": "D", "compiler": "C", "mediump_float": "float16"
    }));
    let (_, p3_mal) = run_gles_safety(
        &mk_div(2049),
        None,
        &GlesPassOptions {
            dispatch_groups: Some([1, 1, 1]),
            precision_contract: bad_pc,
            ..Default::default()
        },
        &disp,
    )
    .unwrap();
    assert_eq!(agg(&p3_mal), Verdict::Unknown);

    // native_fp16_only requires named (device, compiler) -> pass4.equiv.gles.native_fp16_guard!
    let ps_a = parse_gles_source(
        "#version 310 es\nprecision highp float;\nlayout(location=0) out highp vec4 color;\nvoid main(){ color=vec4(1.0); }\n",
        "a.frag",
        ShaderStage::Ps,
    )
    .unwrap();
    let ps_b = parse_gles_source(
        "#version 310 es\nprecision highp float;\nlayout(location=0) out highp vec4 color;\nvoid main(){ color=vec4(1.0009765625); }\n",
        "b.frag",
        ShaderStage::Ps,
    )
    .unwrap();
    let eps_spec = ComparisonSpec {
        mode: ComparisonMode::StrictEpsilon,
        epsilon: Some(0.01),
        ..Default::default()
    };
    let (obs_anon, _, _) = run_pass4_gles(
        &ps_a,
        &ps_b,
        None,
        &GlesPassOptions {
            comparison: eps_spec.clone(),
            native_fp16_only: true,
            precision_contract: GlesPrecisionContract::parse_json(
                &json!({"device": "  ", "compiler": "C", "mediump_float": "fp16"}),
            ),
            ..Default::default()
        },
        &disp,
    )
    .unwrap();
    assert_eq!(agg(&obs_anon), Verdict::Unknown);
    assert_eq!(obs_anon[0].check_id, "pass4.equiv.gles.native_fp16_guard");

    let (obs_named, _, _) = run_pass4_gles(
        &ps_a,
        &ps_b,
        None,
        &GlesPassOptions {
            comparison: eps_spec,
            native_fp16_only: true,
            precision_contract: GlesPrecisionContract::parse_json(
                &json!({"device": "D", "compiler": "C", "mediump_float": "fp16"}),
            ),
            ..Default::default()
        },
        &disp,
    )
    .unwrap();
    assert_eq!(agg(&obs_named), Verdict::Proven);
}

#[test]
fn gles_builtin_outputs_and_helper_storage() {
    let disp = solver();
    let pair_builtin = |stage: ShaderStage, before: &str, after: &str, h_a: &str, h_b: &str| {
        let (iface, pref) = if stage == ShaderStage::Ps {
            ("layout(location=0) out highp vec4 c;", "c=vec4(1.0);")
        } else {
            ("out highp float v;", "v=3.0;")
        };
        let hdr = "#version 310 es\nprecision highp float; precision highp int;\n";
        let ma = parse_gles_source(
            &format!("{hdr}{iface}{h_a}void main(){{{pref}{before}}}"),
            "a",
            stage,
        )
        .unwrap();
        let mb = parse_gles_source(
            &format!("{hdr}{iface}{h_b}void main(){{{pref}{after}}}"),
            "b",
            stage,
        )
        .unwrap();
        run_pass4_gles(&ma, &mb, None, &GlesPassOptions::default(), &disp)
            .unwrap()
            .0
    };

    // 1. Default depth is gl_FragCoord.z (PROVEN) and 0.5 vs 0.25 (VIOLATION)
    assert_eq!(
        agg(&pair_builtin(
            ShaderStage::Ps,
            "",
            "gl_FragDepth=gl_FragCoord.z;",
            "",
            ""
        )),
        Verdict::Proven
    );
    let fd_diff = pair_builtin(ShaderStage::Ps, "", "gl_FragDepth=0.25;", "", "");
    assert_eq!(agg(&fd_diff), Verdict::Violation);

    // 2. Partial branch / unwritten component -> UNKNOWN
    assert_eq!(
        agg(&pair_builtin(
            ShaderStage::Ps,
            "if(gl_FrontFacing)gl_FragDepth=0.25;",
            "gl_FragDepth=0.25;",
            "",
            ""
        )),
        Verdict::Unknown
    );
    assert_eq!(
        agg(&pair_builtin(
            ShaderStage::Ps,
            "if(false)gl_FragDepth=0.25;",
            "gl_FragDepth=gl_FragCoord.z;",
            "",
            ""
        )),
        Verdict::Unknown
    );
    assert_eq!(
        agg(&pair_builtin(
            ShaderStage::Vs,
            "gl_Position.xyz=vec3(0.0);",
            "gl_Position=vec4(0.0);",
            "",
            ""
        )),
        Verdict::Unknown
    );
    assert_eq!(
        agg(&pair_builtin(
            ShaderStage::Vs,
            "gl_Position=vec4(0.0,0.0,0.0,1.0);gl_PointSize=1.0;",
            "gl_Position=vec4(0.0,0.0,0.0,1.0);",
            "",
            ""
        )),
        Verdict::Unknown
    );

    // 3. Branch vs ternary equivalence on gl_FragDepth and gl_Position -> PROVEN
    assert_eq!(
        agg(&pair_builtin(
            ShaderStage::Ps,
            "if(gl_FrontFacing) gl_FragDepth=0.25; else gl_FragDepth=0.5;",
            "gl_FragDepth=(gl_FrontFacing?0.25:0.5);",
            "",
            ""
        )),
        Verdict::Proven
    );
    // out parameter copy-back to gl_FragDepth -> VIOLATION
    assert_eq!(
        agg(&pair_builtin(
            ShaderStage::Ps,
            "f(gl_FragDepth);",
            "gl_FragDepth=0.25;",
            "void f(out highp float x){x=0.75;}",
            ""
        )),
        Verdict::Violation
    );

    // 4. Helper lexical globals, out/inout, partial struct/vec out, aliasing, overloads, private global
    let mk_cs = |helpers: &str, body: &str| {
        let src = format!(
            "#version 310 es\nprecision highp float; precision highp int;\n\
             layout(local_size_x=1) in; layout(std430,binding=1) buffer B {{ uint v; }};\n\
             {helpers} void main(){{ v=3u; {body} }}\n"
        );
        parse_gles_source(&src, "h.comp", ShaderStage::Cs).unwrap()
    };
    let opts_cs = GlesPassOptions {
        dispatch_groups: Some([1, 1, 1]),
        ..Default::default()
    };
    let cmp_cs = |a: &GlesModule, b: &GlesModule| {
        agg(&run_pass4_gles(a, b, None, &opts_cs, &disp).unwrap().0)
    };
    let inline4 = mk_cs("", "v=4u;");
    let unchanged = mk_cs("", "");

    // Helper writes module storage, NOT caller locals
    let nested = mk_cs(
        "void touch(){v=4u;} void outer(uint v){touch();}",
        "{ uint v=6u; outer(v); }",
    );
    assert_eq!(cmp_cs(&nested, &inline4), Verdict::Proven);
    assert_eq!(cmp_cs(&nested, &unchanged), Verdict::Violation);
    // Helper param shadows module storage
    assert_eq!(
        cmp_cs(
            &mk_cs("void touch(uint v){v=4u;}", "touch(5u);"),
            &unchanged
        ),
        Verdict::Proven
    );
    // out undefined vs inout preserves
    assert_eq!(
        cmp_cs(&mk_cs("void f(out uint x){}", "f(v);"), &unchanged),
        Verdict::Unknown
    );
    assert_eq!(
        cmp_cs(&mk_cs("void f(inout uint x){}", "f(v);"), &unchanged),
        Verdict::Proven
    );
    assert_eq!(
        cmp_cs(&mk_cs("void f(out uint x){x=4u;}", "f(v);"), &inline4),
        Verdict::Proven
    );
    // Per-component out initializedness (uvec2 & struct Pair)
    assert_eq!(
        cmp_cs(
            &mk_cs(
                "void f(out uvec2 p){p.x=4u;}",
                "uvec2 p=uvec2(7u,8u); f(p); v=p.x;"
            ),
            &inline4
        ),
        Verdict::Proven
    );
    assert_eq!(
        cmp_cs(
            &mk_cs(
                "void f(out uvec2 p){p.x=4u;}",
                "uvec2 p=uvec2(7u,8u); f(p); v=p.y;"
            ),
            &mk_cs("", "v=8u;")
        ),
        Verdict::Unknown
    );
    // Aliased out arguments: f(v,v) and same-binding f(v,alt) -> UNKNOWN; distinct local f(other,v) -> PROVEN
    assert_eq!(
        cmp_cs(
            &mk_cs("void f(out uint a, out uint b){a=3u;b=4u;}", "f(v,v);"),
            &inline4
        ),
        Verdict::Unknown
    );
    assert_eq!(
        cmp_cs(
            &mk_cs("layout(std430,binding=1) buffer C { uint alt; }; void f(out uint a, out uint b){a=3u;b=4u;}", "f(v,alt);"),
            &inline4
        ),
        Verdict::Unknown
    );
    assert_eq!(
        cmp_cs(
            &mk_cs(
                "void f(out uint a, out uint b){a=3u;b=4u;}",
                "uint other; f(other,v);"
            ),
            &inline4
        ),
        Verdict::Proven
    );
    // Overload resolution: f(1u) binds uint overload (4), NOT float overload (5)
    let ovl = mk_cs("void f(uint x){v=4u;} void f(float x){v=5u;}", "f(1u);");
    assert_eq!(cmp_cs(&ovl, &inline4), Verdict::Proven);
    assert_eq!(cmp_cs(&ovl, &mk_cs("", "v=5u;")), Verdict::Violation);
    // Mutable private global write is NOT erased
    let priv_g = mk_cs(
        "uint privateWord=3u; void touch(){privateWord=4u;}",
        "touch(); v=privateWord;",
    );
    assert_eq!(cmp_cs(&priv_g, &unchanged), Verdict::Violation);
}
