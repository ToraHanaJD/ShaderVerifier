#[path = "../../dxil_frontend/tests/support/mod.rs"]
mod support;
use support::Fixture;
use sv_dxil_frontend::DxilModule;
use sv_ir::*;
use sv_passes::*;
use sv_smt::*;

#[test]
fn zero_word_range_is_conditionally_proven() {
    let shader = Fixture::compile("TransmissionCS.hlsl", "MainCS", "cs_6_0", &[]);
    let module = DxilModule::from_file(&shader.0).unwrap();
    let contract = parse_and_validate_domain_contract(include_str!(
        "../../../engines/ue/contracts/shading_models_domain.json"
    ))
    .unwrap();
    let (obs, checked, sat) = run_dxil_output_assertion(
        &module,
        "uav_words[8..11] == 0",
        &contract,
        "preintegrated_skin",
        false,
        &SolverDispatcher::discover(SolverConfig::default()),
    )
    .unwrap();
    assert!(checked && sat == Some(true));
    assert_eq!(obs.len(), 1);
    assert_eq!(obs[0].check_id, "pass4.dxil.output.zero");
    assert_eq!(obs[0].verdict(), Verdict::ConditionalProven, "{:?}", obs[0]);
}

#[test]
fn output_assertions_check_every_selected_word_and_preserve_zero_sign() {
    let contract = parse_and_validate_domain_contract(include_str!(
        "../../../engines/ue/contracts/shading_models_domain.json"
    ))
    .unwrap();
    let disp = SolverDispatcher::discover(SolverConfig::default());
    let shader = Fixture::compile("UavWordsCS.hlsl", "MainCS", "cs_6_0", &[]);
    let module = DxilModule::from_file(&shader.0).unwrap();
    for (expr, expected, enable_sep_heap) in [
        (
            "uav_words[0..3,7,8..11] == 0",
            Verdict::ConditionalProven,
            false,
        ),
        ("uav_words[0,1,2] == 0", Verdict::ConditionalProven, true),
        ("uav_word[8] == 0", Verdict::ConditionalProven, false),
        ("uav_words[0..3,6..9] == 0", Verdict::Violation, true),
        ("uav_word[3] == 0", Verdict::Violation, false),
        (
            "uav_words[0..4,6..11] is_finite",
            Verdict::ConditionalProven,
            false,
        ),
        ("uav_word[4] is_finite", Verdict::Violation, false),
        ("uav_word[5] is_finite", Verdict::Violation, true),
    ] {
        let flags = EngineFeatureFlags {
            enable_sep_heap,
            ..Default::default()
        };
        let (obs, checked, sat, stats) = run_dxil_output_assertion_with_flags(
            &module,
            &expr.parse().unwrap(),
            &contract,
            "preintegrated_skin",
            false,
            &disp,
            flags,
        )
        .unwrap();
        assert!(checked && sat == Some(true));
        assert_eq!(stats.enabled, enable_sep_heap);
        assert_eq!(obs.len(), 1);
        assert_eq!(obs[0].verdict(), expected, "{expr}: {:?}", obs[0]);
        assert_eq!(obs[0].detail.as_deref(), Some(expr));
    }
    // Missing stores must fail, including very large but addressable selections.
    let missing = run_dxil_output_assertion(
        &module,
        "uav_words[0..1073741824] == 0",
        &contract,
        "preintegrated_skin",
        false,
        &disp,
    )
    .unwrap_err();
    assert!(missing.to_string().contains("word 11"));

    let mutated = Fixture::compile("UavWordsCS.hlsl", "MainCS", "cs_6_0", &["-DMUTATE=1"]);
    let bad = DxilModule::from_file(&mutated.0).unwrap();
    let (obs, _, _) = run_dxil_output_assertion(
        &bad,
        "uav_words[8..11] == 0",
        &contract,
        "preintegrated_skin",
        false,
        &disp,
    )
    .unwrap();
    assert_eq!(obs[0].verdict(), Verdict::Violation);
}

#[test]
fn finite_output_depends_on_both_branch_inputs_and_a_valid_witness() {
    // When x is zero the first output word comes from w, otherwise from x.
    let module = DxilModule::from_bytes(include_bytes!("fixtures/raw_paths.dxil")).unwrap();
    let mut dc = parse_and_validate_domain_contract(
        r#"{
        "schema_version":"domain_contract.v1", "contract_set_id":"finite_branches",
        "symbols":[
            {"name":"x","ty":"fp32","binding_source":"raw_srv_t0_byte_16"},
            {"name":"w","ty":"fp32","binding_source":"raw_srv_t0_byte_28"}
        ],
        "contracts":[{"contract_id":"finite","expression":"isfinite(x) && isfinite(w)"}],
        "vacuity_guard":{"canonical_witness":{"x":0,"w":1}}
    }"#,
    )
    .unwrap();
    let disp = SolverDispatcher::discover(SolverConfig::default());
    let check = |dc: &DomainContract, enable_sep_heap| {
        run_dxil_output_assertion_with_flags(
            &module,
            &"uav_word[0] is_finite".parse().unwrap(),
            dc,
            "branches",
            false,
            &disp,
            EngineFeatureFlags {
                enable_sep_heap,
                ..Default::default()
            },
        )
        .unwrap()
    };
    for sep in [false, true] {
        let (obs, checked, sat, _) = check(&dc, sep);
        assert!(checked && sat == Some(true));
        assert_eq!(obs[0].verdict(), Verdict::ConditionalProven, "{obs:?}");
    }
    dc.contracts[0].expression = "isfinite(x)".into();
    assert_eq!(check(&dc, false).0[0].verdict(), Verdict::Violation);
    dc.contracts[0].expression = "x > 0".into();
    let (obs, checked, sat, _) = check(&dc, false);
    assert!(checked && sat == Some(false));
    assert_eq!(obs[0].check_id, "pass4.dxil.output.vacuity");
}

#[test]
fn cbv_maps_are_simultaneous_and_preserve_handle_resolution() {
    for json in [
        r#"{"remap_rhs_cbv_spaces":{"0":7,"0":11}}"#,
        r#"{"remap_rhs_cbv_spaces":{"4":-1}}"#,
        r#"{"remap_rhs_cbv_spaces":{"4":4294967296}}"#,
        r#"{"remap_rhs_cbv_spaces":{"bad":7}}"#,
    ] {
        assert!(
            serde_json::from_str::<CbvBindingSpec>(json).is_err(),
            "{json}"
        );
    }
    let spec: CbvBindingSpec =
        serde_json::from_str(r#"{"remap_rhs_cbv_spaces":{"0":7,"4":11}}"#).unwrap();
    let map = &spec.remap_rhs_cbv_spaces;
    assert_eq!(*map, [(0, 7), (4, 11)].into());
    for model in ["ps_6_0", "ps_6_6"] {
        let compiled = Fixture::compile("CbvSpacesPS.hlsl", "MainPS", model, &[]);
        let original = DxilModule::from_file(&compiled.0).unwrap();
        let names = |m: &DxilModule| {
            execute_dxil_symbolic(m, &mut SmtDag::new(), "rhs", false)
                .unwrap()
                .cbv_inputs
        };
        let remapped = original.with_cbv_spaces(map).unwrap();
        let inputs = names(&remapped);
        assert!(inputs.contains("cbv_s7_b0_r0_c0") && inputs.contains("cbv_s11_b0_r0_c0"));
        assert_eq!(inputs.len(), 8);
        let partial = original.with_cbv_spaces(&[(0, 2)].into()).unwrap();
        assert!(names(&partial).contains("cbv_s4_b0_r0_c0"));
        assert!(names(&original).contains("cbv_s0_b0_r0_c0"));
        let swap = original.with_cbv_spaces(&[(0, 4), (4, 0)].into()).unwrap();
        for (old, new) in original.resources.iter().zip(&swap.resources) {
            assert_eq!(new.space, 4 - old.space);
        }
        assert_eq!(names(&original), names(&swap));
        assert!(original.with_cbv_spaces(&[(0, 4)].into()).is_err());
        assert!(original.with_cbv_spaces(&[(0, 7), (4, 7)].into()).is_err());
    }
}

#[test]
fn remapped_cbvs_are_independent_until_constrained() {
    let shader = Fixture::compile("CbvSpacesPS.hlsl", "MainPS", "ps_6_6", &[]);
    let module = DxilModule::from_file(&shader.0).unwrap();
    let disp = SolverDispatcher::discover(SolverConfig::default());
    let mut bindings = CbvBindingSpec {
        remap_rhs_cbv_spaces: [(0, 7), (4, 11)].into(),
        ..Default::default()
    };
    for constrained in [false, true] {
        if constrained {
            bindings.symbolic_equations = vec![
                "(= cbv_s0_b0_r0_c0 cbv_s7_b0_r0_c0)".into(),
                "(= cbv_s4_b0_r0_c0 cbv_s11_b0_r0_c0)".into(),
            ];
        }
        let opts = DxilEquivOptions {
            unit_id: "spaces".into(),
            min_precision_as_fp16: false,
            cbv_mode: CbvBindingMode::SymbolicMapped,
            cbv_bindings: Some(bindings.clone()),
            comparison: ComparisonSpec {
                nan_rule: "canonical_equal".into(),
                inf_rule: "exact_sign".into(),
                ..Default::default()
            },
            engine_flags: EngineFeatureFlags::default(),
        };
        let (obs, checked, sat) =
            run_dxil_ps_mrt_equivalence(&module, &module, None, &opts, &disp).unwrap();
        assert!(checked && sat == Some(true));
        assert_eq!(obs.len(), 16);
        for ob in obs {
            let changed = ob.check_id.ends_with("MRT0.r") || ob.check_id.ends_with("MRT0.g");
            let expected = if changed && !constrained {
                Verdict::Violation
            } else {
                Verdict::ConditionalProven
            };
            assert_eq!(ob.verdict(), expected, "{ob:?}");
        }
    }
}

#[test]
fn four_mrt_equivalence_and_mutation() {
    let left = Fixture::compile("MaterialPS.hlsl", "MainPS", "ps_6_0", &[]);
    let lhs = DxilModule::from_file(&left.0).unwrap();
    assert_eq!(lhs.entry_output_sig.len(), 4);
    let disp = SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Bitwuzla,
        ..Default::default()
    });
    let opts = DxilEquivOptions {
        unit_id: "material".into(),
        min_precision_as_fp16: false,
        cbv_mode: CbvBindingMode::EqualInput,
        cbv_bindings: Some(CbvBindingSpec {
            lhs_cbv0_floats: vec![0.0; 16],
            rhs_cbv0_floats: vec![0.0; 16],
            remap_rhs_cbv_spaces: [(0, 1)].into(),
            canonicalize_ps_inputs: true,
            canonical_interpolant_domain: true,
            ..Default::default()
        }),
        comparison: ComparisonSpec::default(),
        engine_flags: EngineFeatureFlags::default(),
    };
    for mutated in [false, true] {
        let right = Fixture::compile(
            "MaterialPS.hlsl",
            "MainPS",
            "ps_6_0",
            if mutated { &["-DMUTATE=1"] } else { &["-O1"] },
        );
        let rhs = DxilModule::from_file(&right.0).unwrap();
        let (obs, checked, sat) =
            run_dxil_ps_mrt_equivalence(&lhs, &rhs, None, &opts, &disp).unwrap();
        assert!(checked && sat == Some(true), "{obs:?}");
        assert_eq!(obs.len(), 16);
        for (_, _, lane, _) in MRT_LANES {
            let r = obs.iter().find(|o| o.check_id.ends_with(lane)).unwrap();
            let expected = if mutated && lane == "MRT0.r" {
                Verdict::Violation
            } else {
                Verdict::ConditionalProven
            };
            assert_eq!(r.verdict(), expected, "{lane}: {r:?}");
        }
        if mutated {
            // The same signature is also valid for a non-material render pass.
            let mut plain = opts.clone();
            let bindings = plain.cbv_bindings.as_mut().unwrap();
            bindings.canonicalize_ps_inputs = false;
            bindings.canonical_interpolant_domain = false;
            let (generic, _, _) =
                run_dxil_ps_mrt_equivalence(&lhs, &rhs, None, &plain, &disp).unwrap();
            for (lanes, field) in [(&obs, "BaseColor.r"), (&generic, "MRT0.r")] {
                let mismatch = lanes
                    .iter()
                    .find(|o| o.check_id.ends_with("MRT0.r"))
                    .unwrap();
                assert_eq!(mismatch.verdict(), Verdict::Violation);
                assert_eq!(mismatch.counterexample.as_ref().unwrap()["field"], field);
            }
        }
    }
}
