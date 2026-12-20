use serde_json::json;
use std::collections::BTreeMap;
use sv_ir::*;
use sv_smt::*;

#[test]
fn all_three_solvers_run_real_queries_and_parse_models() {
    let disp = SolverDispatcher::discover(SolverConfig::default());
    assert!(disp.z3.available, "z3.exe must be discovered");
    assert_eq!(disp.z3.execution_mode, "native_cli");
    assert!(disp.bitwuzla.available, "bitwuzla must be discovered");
    assert!(disp.cvc5.available, "cvc5 must be discovered");

    // 1. QF_BV SAT + counterexample query
    let sat_bv = SmtQuerySpec::new(
        "test_bv_sat",
        "pass3",
        "test.bv_sat",
        "unit_test",
        vec!["(declare-const tid (_ BitVec 32))".to_string()],
        vec![
            "(bvult tid #x00000100)".to_string(),
            "(bvuge (bvadd tid #x00000100) #x000001ff)".to_string(),
        ],
    );
    assert_eq!(sat_bv.logic, "QF_BV");
    assert!(validate_portable_smt2(&sat_bv.to_portable_smt2().unwrap()).is_empty());

    for kind in [SolverKind::Z3, SolverKind::Bitwuzla, SolverKind::Cvc5] {
        let out = disp.solve_on(&sat_bv, kind, 10_000).unwrap();
        assert_eq!(
            out.status,
            SolverStatus::Sat,
            "solver {} failed SAT",
            kind.as_str()
        );
        assert_eq!(
            out.model.get("tid").and_then(|v| v.as_u64()),
            Some(255),
            "solver {} returned wrong tid model: {:?}",
            kind.as_str(),
            out.model
        );
    }

    // 2. QF_BVFP UNSAT query across all 3 solvers
    let unsat_fp = SmtQuerySpec::new(
        "test_fp_unsat",
        "pass4",
        "test.fp_unsat",
        "unit_test",
        vec!["(declare-const x (_ FloatingPoint 8 24))".to_string()],
        vec![
            "(not (fp.isNaN x))".to_string(),
            "(fp.geq x ((_ to_fp 8 24) #x3f800000))".to_string(),
            "(fp.lt x ((_ to_fp 8 24) #x3f000000))".to_string(),
        ],
    );
    assert!(validate_portable_smt2(&unsat_fp.to_portable_smt2().unwrap()).is_empty());
    for kind in [SolverKind::Z3, SolverKind::Bitwuzla, SolverKind::Cvc5] {
        let out = disp.solve_on(&unsat_fp, kind, 10_000).unwrap();
        assert_eq!(
            out.status,
            SolverStatus::Unsat,
            "solver {} failed UNSAT",
            kind.as_str()
        );
    }
}

#[test]
fn typestate_gate_enforces_vacuity_host_verified_and_opaque() {
    let disp = SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        ..Default::default()
    });

    // 1. Opaque fail-closed -> UNKNOWN
    let opaque_err = UncheckedObligation::new("pass4", "check.opaque", "u1")
        .audit_opaque(&[OpaqueRef {
            node: "op_1".into(),
            op_name: "vendor.magic".into(),
            reason: "unmodeled".into(),
        }])
        .unwrap_err();
    let rec = opaque_err.into_receipt(vec![]);
    assert_eq!(rec.verdict(), Verdict::Unknown);

    // 2. Contradictory contract -> rejected before main proof (never vacuous PROVEN!)
    let contra_query = SmtQuerySpec::new(
        "vac_contra",
        "vacuity",
        "vacuity.contra",
        "u1",
        vec!["(declare-const x (_ FloatingPoint 8 24))".into()],
        vec![
            "(fp.geq x ((_ to_fp 8 24) #x41200000))".into(), // x >= 10.0
            "(fp.leq x ((_ to_fp 8 24) #x40a00000))".into(), // x <= 5.0
        ],
    );
    let vac_in_contra = VacuityCheckInput {
        unit_id: "u1".into(),
        variant_id: "default".into(),
        contract: None,
        premise_sat_query: contra_query,
        host_verified: true,
        has_conditional_assumptions: false,
    };
    let clean = UncheckedObligation::new("pass4", "check.contra", "u1")
        .audit_opaque(&[])
        .unwrap();
    let vac_err = clean
        .verify_vacuity(&vac_in_contra, &disp)
        .unwrap_err()
        .unwrap();
    let rec_contra = vac_err.into_receipt(vec![]);
    assert_eq!(rec_contra.verdict(), Verdict::Violation);

    // 3. Valid contract with host_verified=false -> locked to CONDITIONAL_PROVEN
    let mut witness = BTreeMap::new();
    witness.insert("x".into(), json!(0.5));
    let dc_unverified = DomainContract {
        disjoint_static_srv_uav: None,
        raytracing: None,
        resource_heap: None,
        sampler_heap: None,
        heap_mapping: vec![],
        schema_version: DOMAIN_CONTRACT_SCHEMA_VERSION.into(),
        contract_set_id: "unverified_set".into(),
        symbols: vec![ContractSymbol {
            name: "x".into(),
            ty: "fp32".into(),
            binding_source: None,
            host_verified: false,
        }],
        contracts: vec![ContractClause {
            contract_id: "c1".into(),
            expression: "isfinite(x) && x >= 0.0 && x <= 1.0".into(),
            smt2_expr: None,
            host_verified: false,
            applicable_variants: vec!["*".into()],
        }],
        vacuity_guard: VacuityGuard {
            required: true,
            canonical_witness: witness.clone(),
            require_finite_inputs: true,
            reject_unsat_premises: true,
        },
        comparison_spec: ComparisonSpec::default(),
    };
    let vac_sat = SmtQuerySpec::new(
        "vac_ok",
        "vacuity",
        "vacuity.ok",
        "u1",
        vec!["(declare-const x (_ FloatingPoint 8 24))".into()],
        vec![
            "(fp.geq x ((_ to_fp 8 24) #x00000000))".into(),
            "(fp.leq x ((_ to_fp 8 24) #x3f800000))".into(),
        ],
    );
    let main_unsat = SmtQuerySpec::new(
        "main_ok",
        "pass4",
        "check.equiv",
        "u1",
        vec!["(declare-const x (_ FloatingPoint 8 24))".into()],
        vec![
            "(fp.geq x ((_ to_fp 8 24) #x00000000))".into(),
            "(fp.leq x ((_ to_fp 8 24) #x3f800000))".into(),
            "(fp.gt x ((_ to_fp 8 24) #x40000000))".into(),
        ],
    );
    let checked_unv = UncheckedObligation::new("pass4", "check.equiv", "u1")
        .audit_opaque(&[])
        .unwrap()
        .verify_vacuity(
            &VacuityCheckInput {
                unit_id: "u1".into(),
                variant_id: "default".into(),
                contract: Some(dc_unverified),
                premise_sat_query: vac_sat.clone(),
                host_verified: true, // even if caller tries passing true, contract host_verified=false overrides!
                has_conditional_assumptions: false,
            },
            &disp,
        )
        .unwrap();
    let cert_unv = checked_unv
        .verify_with_solver(&main_unsat, &disp)
        .unwrap()
        .bind_provenance(vec![], None)
        .finalize();
    assert_eq!(cert_unv.verdict(), Verdict::ConditionalProven);

    // 4. Valid contract with host_verified=true -> PROVEN
    let dc_verified = DomainContract {
        disjoint_static_srv_uav: None,
        raytracing: None,
        resource_heap: None,
        sampler_heap: None,
        heap_mapping: vec![],
        schema_version: DOMAIN_CONTRACT_SCHEMA_VERSION.into(),
        contract_set_id: "verified_set".into(),
        symbols: vec![ContractSymbol {
            name: "x".into(),
            ty: "fp32".into(),
            binding_source: None,
            host_verified: true,
        }],
        contracts: vec![ContractClause {
            contract_id: "c1".into(),
            expression: "isfinite(x) && x >= 0.0 && x <= 1.0".into(),
            smt2_expr: None,
            host_verified: true,
            applicable_variants: vec!["*".into()],
        }],
        vacuity_guard: VacuityGuard {
            required: true,
            canonical_witness: witness,
            require_finite_inputs: true,
            reject_unsat_premises: true,
        },
        comparison_spec: ComparisonSpec::default(),
    };
    let checked_v = UncheckedObligation::new("pass4", "check.equiv_verified", "u1")
        .audit_opaque(&[])
        .unwrap()
        .verify_vacuity(
            &VacuityCheckInput {
                unit_id: "u1".into(),
                variant_id: "default".into(),
                contract: Some(dc_verified),
                premise_sat_query: vac_sat,
                host_verified: true,
                has_conditional_assumptions: false,
            },
            &disp,
        )
        .unwrap();
    let mut main_unsat = main_unsat;
    assert!(checked_v
        .clone()
        .verify_with_solver(&main_unsat, &disp)
        .is_err());
    main_unsat.check_id = "check.equiv_verified".into();
    let cert_v = checked_v
        .verify_with_solver(&main_unsat, &disp)
        .unwrap()
        .bind_provenance(vec![], None)
        .finalize();
    assert_eq!(cert_v.verdict(), Verdict::Proven);
}

#[test]
fn receipt_determinism_without_timestamp() {
    let inputs = ReceiptInputs {
        ir_sha256: "1".repeat(64),
        compare_ir_sha256: None,
        contract_sha256: None,
        vacuity_checked: true,
        vacuity_sat: Some(true),
        extra_artifacts: BTreeMap::new(),
    };
    let ob = ObligationEvidence {
        pass_id: "pass3".to_string(),
        check_id: "pass3.oob.workgroup".to_string(),
        solver: "z3".to_string(),
        solver_version: "5.4.2".to_string(),
        execution_mode: "native_cli".to_string(),
        logic: "QF_BV".to_string(),
        query_sha256: Some("2".repeat(64)),
        elapsed_ms: 17,
        counterexample: None,
        provenance: vec![],
        detail: None,
    }
    .violation();
    let r = EvidenceReceipt::new("u1", inputs, "final_target", vec![ob], true);
    let b1 = to_canonical_json_string(&r).unwrap();
    let mut altered = serde_json::to_value(r).unwrap();
    altered["timestamp_utc"] = json!("another time");
    let b2 = to_canonical_json_string(&altered).unwrap();
    let digest = receipt_digest_without_timestamp(b1.as_bytes()).unwrap();
    assert_eq!(
        digest,
        receipt_digest_without_timestamp(b2.as_bytes()).unwrap()
    );
    altered["obligations"][0]["query_sha256"] = json!("3".repeat(64));
    assert_ne!(
        digest,
        receipt_digest_without_timestamp(&serde_json::to_vec(&altered).unwrap()).unwrap()
    );
}

#[test]
fn fp16_rounding_signed_zero_nan_and_rsqrt_boundaries() {
    assert_eq!(f32_to_f16_bits_rne(-0.0), 0x8000);
    assert_eq!(f32_to_f16_bits_rne(1.0 + 2f32.powi(-11)), 0x3c00);
    assert_eq!(f32_to_f16_bits_rne(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
    assert_eq!(f32_to_f16_bits_rne(2f32.powi(-25)), 0);
    for bits in 0u16..=u16::MAX {
        let x = f16_bits_to_f32(bits);
        if x.is_nan() {
            assert!(f16_bits_to_f32(f32_to_f16_bits_rne(x)).is_nan());
        } else {
            assert_eq!(f32_to_f16_bits_rne(x), bits);
        }
    }
    for x in [
        0.25,
        1.0,
        2.0,
        4.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
    ] {
        assert_eq!(
            rn_rsqrt32(x).to_bits(),
            ((1.0 / f64::from(x).sqrt()) as f32).to_bits()
        );
    }
    assert!(rn_rsqrt32(-1.0).is_nan());
}

#[test]
fn fp_comparison_matches_strict_threshold_and_quantizer_ties() {
    let mut spec = ComparisonSpec {
        mode: ComparisonMode::StrictEpsilon,
        epsilon: Some(0.5),
        ..Default::default()
    };
    assert!(!check_fp_pair_concrete(0.0, 0.5, 32, &spec));
    assert!(!check_fp_pair_concrete(0.0, -0.0, 32, &spec));
    spec.mode = ComparisonMode::QuantizedCode;
    let solver = SolverDispatcher::discover(SolverConfig::default());
    for (quant, width, a, b) in [
        ("UNORM8", 32, 0.5, 128.0 / 255.0),
        ("SNORM8", 32, -0.5, -64.0 / 127.0),
        ("UNORM10", 32, 0.5, 512.0 / 1023.0),
        ("UNORM16", 16, 1.0, 1.0),
        ("SNORM16", 32, -1.0, -1.0),
    ] {
        spec.quantization = Some(quant.into());
        assert!(check_fp_pair_concrete(a, b, width, &spec));
        let condition = build_fp_violation_smt2(
            &fp_lit(a.into(), width),
            &fp_lit(b.into(), width),
            width,
            &spec,
        );
        let q = SmtQuerySpec::new("quant", "test", "tie", "controls", vec![], vec![condition]);
        assert_eq!(solver.solve(&q).unwrap().status, SolverStatus::Unsat);
    }
}

#[test]
fn portable_export_corpus() {
    // Keep the external corpus option. The bundled control exercises the same
    // serializer/validator over BV and FP queries even on a clean checkout.
    let generated = std::env::temp_dir().join(format!("sv-portability-{}", std::process::id()));
    let external = std::env::var_os("SV_REFERENCE_QUERIES");
    if external.is_none() {
        std::fs::create_dir(&generated).unwrap();
        for i in 0u32..134 {
            for (kind, sort, assertion) in [
                ("bv", "(_ BitVec 32)", format!("(bvult x #x{i:08x})")),
                (
                    "fp",
                    "(_ FloatingPoint 8 24)",
                    format!("(fp.lt x ((_ to_fp 8 24) #x{:08x}))", (i as f32).to_bits()),
                ),
            ] {
                let id = format!("{kind}_{i}");
                let q = SmtQuerySpec::new(
                    &id,
                    "pass3",
                    "export",
                    "control",
                    vec![format!("(declare-const x {sort})")],
                    vec![assertion],
                );
                std::fs::write(
                    generated.join(format!("{id}.smt2")),
                    q.to_portable_smt2().unwrap(),
                )
                .unwrap();
            }
        }
    }
    let root = external
        .clone()
        .unwrap_or_else(|| generated.clone().into_os_string());
    let mut pending = vec![std::path::PathBuf::from(root)];
    let mut count = 0;
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|ext| ext == "smt2") {
                assert!(
                    validate_portable_smt2(&std::fs::read_to_string(&path).unwrap()).is_empty(),
                    "{}",
                    path.display()
                );
                count += 1;
            }
        }
    }
    if external.is_none() {
        std::fs::remove_dir_all(generated).unwrap();
    }
    assert_eq!(count, 268);
}

#[test]
fn trivial_external_query_cannot_certify_a_false_raw_witness() {
    let dc=parse_and_validate_domain_contract(&json!({"schema_version":"domain_contract.v1","contract_set_id":"raw",
        "symbols":[{"name":"n","ty":"u32"}],"contracts":[{"contract_id":"c","expression":"","smt2_expr":"(= n #x00000001)"}],
        "vacuity_guard":{"canonical_witness":{"n":2}}}).to_string()).unwrap();
    let input = VacuityCheckInput {
        unit_id: "new".into(),
        variant_id: "new".into(),
        contract: Some(dc),
        premise_sat_query: build_trivial_sat_vacuity_query("new", "arbitrary"),
        host_verified: true,
        has_conditional_assumptions: false,
    };
    let solver = SolverDispatcher::discover(SolverConfig::default());
    assert!(matches!(
        UncheckedObligation::new("pass3", "bounds", "new")
            .audit_opaque(&[])
            .unwrap()
            .verify_vacuity(&input, &solver),
        Err(Ok(VacuityFailure::ContradictoryContract { .. }))
    ));
}

#[test]
fn dual_denormal_mode_and_fma_witnesses_match_the_reference() {
    let solver = SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        ..Default::default()
    });
    for (width, a_bits, b_bits, residual) in [
        (16, 0x3c01, 0x3bfe, 0x8010),
        (32, 0x3f800001, 0x3f7ffffe, 0xa8800000),
    ] {
        let mut dag = SmtDag::new();
        let profile = HardwareFpLowering::new(FpModel {
            mode: FpModeKind::DualModeSymbolic,
            ..Default::default()
        });
        let tiny = dag.lit_fp_bits(1u64 << (width - 1) | 1, width);
        let input = profile.flush_subnormal_if_mode(&mut dag, tiny, width, true);
        let output = profile.flush_subnormal_if_mode(&mut dag, tiny, width, false);
        assert_eq!(input, output);
        let a = dag.lit_fp_bits(a_bits, width);
        let b = dag.lit_fp_bits(b_bits, width);
        let c = dag.lit_fp_bits(if width == 16 { 0xbc00 } else { 0xbf800000 }, width);
        let hardware = HardwareFpLowering::new(FpModel {
            allow_contraction: true,
            ..Default::default()
        });
        let fused = hardware.fmul_add_contractable(&mut dag, a, b, c, width, false);
        let separate = hardware.fmul_add_contractable(&mut dag, a, b, c, width, true);
        let expect = dag.lit_fp_bits(residual, width);
        let zero = dag.lit_fp_bits(0, width);
        let neg_zero = dag.lit_fp_bits(1u64 << (width - 1), width);
        let slice = dag.collect_slice(&[fused, separate, expect, zero, input, neg_zero]);
        let mut conditions = slice.assertions;
        conditions.push(format!(
            "(or (distinct {} {}) (distinct {} {}) (distinct {} (ite hw_ftz_fp{width} {} {})))",
            dag.name(fused),
            dag.name(expect),
            dag.name(separate),
            dag.name(zero),
            dag.name(input),
            dag.name(neg_zero),
            dag.name(tiny)
        ));
        let query = SmtQuerySpec::new(
            "fp_modes",
            "test",
            "rounding",
            "fixture",
            slice.declarations,
            conditions,
        );
        assert_eq!(solver.solve(&query).unwrap().status, SolverStatus::Unsat);
    }
}

#[test]
fn initial_memory_read_preserves_alias_order_and_cache_hits() {
    let mut dag = SmtDag::new();
    let sort = SmtSort::Bv(32);
    let a = dag.declare_const("a", sort);
    let b = dag.declare_const("b", sort);
    let idx = dag.declare_const("idx", sort);
    let cell_a = dag.initial_memory_read("mem", "cell_a", a, Some(0), sort);
    assert_eq!(dag.name(cell_a), "cell_a");
    let cell_b = dag.initial_memory_read("mem", "cell_b", b, Some(1), sort);
    assert_eq!(dag.name(cell_b), "cell_b");
    let value = dag.initial_memory_read("mem", "load", idx, None, sort);
    let size = dag.len();
    assert_eq!(
        dag.initial_memory_read("mem", "another", idx, None, sort),
        value
    );
    assert_eq!(dag.len(), size);
    assert_eq!(
        dag.collect_slice(&[value]).assertions,
        [
            "(= initial_read_2 (ite (= idx a) cell_a load_1))",
            "(= initial_read_3 (ite (= idx b) cell_b initial_read_2))",
        ]
    );
}

#[test]
fn slicing_preserves_implicit_dependencies_and_invalid_ids_fail_closed() {
    let mut dag = SmtDag::new();
    let sort = SmtSort::Bool;
    let clean = dag.define("result", sort, "true", vec![]);
    let opaque = dag.declare_opaque("unknown", sort, "load", "dynamic address", vec![]);
    let tainted = dag.define("result", sort, "true", vec![opaque]);
    assert_ne!(clean, tainted);
    assert!(dag.collect_slice(&[clean]).opaque_refs.is_empty());
    assert_eq!(dag.collect_slice(&[tainted]).opaque_refs.len(), 1);
    assert_eq!(dag.collect_slice(&[NodeId(u32::MAX)]).opaque_refs.len(), 1);
    let conflict = dag.declare_const(dag.name(clean).to_owned(), SmtSort::Bv(8));
    assert_eq!(dag.collect_slice(&[conflict]).opaque_refs.len(), 1);
    let mut last = tainted;
    for _ in 0..12_000 {
        last = dag.define("pass", sort, "true", vec![last]);
    }
    assert_eq!(dag.collect_slice(&[last]).opaque_refs.len(), 1);
}

#[test]
fn portable_query_slots_reject_session_commands() {
    for command in [
        "(reset)",
        "(set-option :timeout 1)",
        "(declare-const a Bool) (exit)",
    ] {
        let spec = SmtQuerySpec::new("q", "p", "c", "u", vec![command.into()], vec![]);
        assert!(spec.to_portable_smt2().is_err());
    }
    let mut spec = SmtQuerySpec::new("q", "p", "c", "u", vec![], vec![]);
    spec.logic = "QF_BV) (reset".into();
    assert!(spec.to_portable_smt2().is_err());
}

#[test]
fn different_obligation_names_cannot_overwrite_the_same_export() {
    let dir = std::env::temp_dir().join(format!("audit-smt-names-{}", std::process::id()));
    let solver = SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        smt_out_dir: Some(dir.clone()),
        ..Default::default()
    });
    let run = |id| {
        solver
            .solve(&SmtQuerySpec::new(
                id,
                "p",
                "c",
                "u",
                vec![],
                vec!["false".into()],
            ))
            .unwrap()
    };
    let a = run("a/b");
    let b = run("a_b");
    assert_eq!(a.query_sha256, b.query_sha256);
    assert_ne!(a.exported_smt2_path, b.exported_smt2_path);
    for (result, name) in [(a, "a/b"), (b, "a_b")] {
        let file = result.exported_smt2_path.unwrap();
        assert!(std::fs::read_to_string(&file)
            .unwrap()
            .contains(&format!("; query_id: {name}\n")));
        assert!(file.with_extension("result.json").is_file());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_first_memory_read_and_a_fixed_address_cache_hit_keep_address_taint() {
    let mut dag = SmtDag::new();
    let bv = SmtSort::Bv(32);
    let tainted = dag.declare_opaque("index", bv, "external", "unknown address", vec![]);
    let clean = dag.lit_bv(0, 32);
    let first = dag.initial_memory_read("bufferA", "cell", tainted, None, bv);
    assert_eq!(dag.collect_slice(&[first]).opaque_refs.len(), 1);
    let zero = dag.initial_memory_read("bufferB", "zero", clean, Some(0), bv);
    let hit = dag.initial_memory_read("bufferB", "zero", tainted, Some(0), bv);
    assert_ne!(zero, hit);
    assert_eq!(dag.collect_slice(&[hit]).opaque_refs.len(), 1);
    let other = dag.initial_memory_read("bufferC", "zero", clean, Some(0), bv);
    assert_ne!(zero, other);
}
