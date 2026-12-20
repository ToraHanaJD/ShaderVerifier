use serde_json::json;
use std::path::Path;
use sv_ir::*;

fn sample_valid_ir() -> CoreSsaIr {
    CoreSsaIr {
        frontier: None,
        schema_version: CORE_SSA_IR_SCHEMA_VERSION.to_string(),
        producer: ProducerInfo {
            name: "test_frontend".to_string(),
            version: "0.1.0".to_string(),
            frontend_sha256: "a".repeat(64),
            artifact_sha256: "b".repeat(64),
        },
        unit_id: "unit_demo_cs".to_string(),
        execution_model: ExecutionModel {
            stage: ShaderStage::Cs,
            entry_point: "CSMain".to_string(),
            local_size: Some([64, 1, 1]),
            wave_size: Some(32),
            fp_model: FpModel::default(),
        },
        resources: vec![],
        shared_memory: vec![SharedMemoryDecl {
            id: "sh0".to_string(),
            name: "gsData".to_string(),
            elem_type: IrType::Float { width: 32 },
            element_count: Some(64),
            byte_size: Some(256),
            alignment: Some(4),
            provenance_id: Some("p0".to_string()),
        }],
        provenance_table: vec![ProvenanceEntry {
            id: "p0".to_string(),
            file: "demo.hlsl".to_string(),
            line: 10,
            col: 5,
            role: "primary".to_string(),
            ..Default::default()
        }],
        functions: vec![IrFunction {
            id: "f0".to_string(),
            name: "CSMain".to_string(),
            is_entry: true,
            params: vec![],
            return_type: IrType::Void,
            blocks: vec![IrBlock {
                id: "b0".to_string(),
                phis: vec![],
                structured_control: None,
                instructions: vec![
                    IrInst {
                        result: Some("tid".to_string()),
                        ty: Some(IrType::Int {
                            width: 32,
                            signed: false,
                        }),
                        op: IrOp::ReadBuiltin {
                            builtin: BuiltinKind::LocalInvocationId,
                            component: Some(0),
                        },
                        fp_flags: None,
                        provenance_id: Some("p0".to_string()),
                    },
                    IrInst {
                        result: None,
                        ty: None,
                        op: IrOp::StoreShared {
                            shared_id: "sh0".to_string(),
                            index: ValueRef::ssa("tid"),
                            member_indices: vec![],
                            value: ValueRef::const_f32(1.0),
                        },
                        fp_flags: None,
                        provenance_id: Some("p0".to_string()),
                    },
                ],
                terminator: IrTerminator::Return { value: None },
            }],
        }],
    }
}

#[test]
fn canonical_json_sorts_keys_and_uses_lf() {
    let ir = sample_valid_ir();
    let s = to_canonical_json_string(&ir).unwrap();
    assert!(!s.contains('\r'));
    assert!(s.ends_with('\n'));
    // Top-level keys must be sorted alphabetically: execution_model < functions < producer < provenance_table < resources < schema_version < shared_memory < unit_id
    let p_exec = s.find("\"execution_model\"").unwrap();
    let p_funcs = s.find("\"functions\"").unwrap();
    let p_prod = s.find("\"producer\"").unwrap();
    let p_schema = s.find("\"schema_version\"").unwrap();
    let p_unit = s.find("\"unit_id\"").unwrap();
    assert!(p_exec < p_funcs && p_funcs < p_prod && p_prod < p_schema && p_schema < p_unit);
    let parsed = parse_and_validate_core_ir(&s).unwrap();
    assert_eq!(
        parsed.canonical_sha256().unwrap(),
        ir.canonical_sha256().unwrap()
    );
}

#[test]
fn rejects_timestamp_in_core_ir_and_ssa_violations() {
    let ir = sample_valid_ir();
    let mut val = serde_json::to_value(&ir).unwrap();
    val.as_object_mut()
        .unwrap()
        .insert("timestamp_utc".to_string(), json!("2026-01-01T00:00:00Z"));
    let err = parse_and_validate_core_ir(&serde_json::to_string(&val).unwrap()).unwrap_err();
    assert!(err.to_string().contains("timestamp"));

    // Duplicate SSA definition must fail
    let mut bad = sample_valid_ir();
    bad.functions[0].blocks[0].instructions.push(IrInst {
        result: Some("tid".to_string()),
        ty: Some(IrType::Int {
            width: 32,
            signed: false,
        }),
        op: IrOp::Const {
            value: ValueRef::const_u32(0),
        },
        fp_flags: None,
        provenance_id: None,
    });
    assert!(validate_core_ir(&bad).is_err());
}

#[test]
fn domain_contract_validation_and_structured_suite_adapter() {
    // strict_epsilon without math_justification must be rejected
    let bad = DomainContract {
        disjoint_static_srv_uav: None,
        raytracing: None,
        resource_heap: None,
        sampler_heap: None,
        heap_mapping: vec![],
        schema_version: DOMAIN_CONTRACT_SCHEMA_VERSION.to_string(),
        contract_set_id: "bad_eps".to_string(),
        symbols: vec![],
        contracts: vec![],
        vacuity_guard: VacuityGuard::default(),
        comparison_spec: ComparisonSpec {
            mode: ComparisonMode::StrictEpsilon,
            epsilon: Some(1e-5),
            math_justification: None,
            ..Default::default()
        },
    };
    assert!(validate_domain_contract(&bad).is_err());

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engines/ue/contracts");
    for (file, variant) in [
        ("common_pbr_domain.json", "default_lit"),
        ("shading_models_domain.json", "preintegrated_skin"),
    ] {
        let txt = std::fs::read_to_string(dir.join(file)).unwrap();
        let dc = parse_and_validate_domain_contract(&txt).unwrap();
        assert!(!dc.active_contracts(variant).is_empty());
        assert!(!dc.all_host_verified(variant));
        assert!(dc.evaluate_canonical_witness(variant).unwrap());
    }
}

#[test]
fn ue_domain_suites_match_their_abi_headers() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engines/ue/contracts");
    for (file, suite, tag) in [
        ("common_pbr_domain", "ue55_common_pbr_domain", Some(b"SVB1")),
        (
            "shading_models_domain",
            "ue_shading_models_domain",
            Some(b"SVB2"),
        ),
        (
            "ue_material_mrt_domain",
            "ue_material_mrt_domain",
            Some(b"SVM2"),
        ),
        ("ue_env_post_domain", "ue_env_post_domain", Some(b"SVE1")),
        ("coord_and_uv", "ue5_coord_and_uv", None),
        ("ue_view_uniforms_domain", "ue5_view_uniforms", None),
    ] {
        let text = std::fs::read_to_string(dir.join(format!("{file}.json"))).unwrap();
        let dc =
            parse_and_validate_domain_contract(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(dc.contract_set_id, suite);
        let json: serde_json::Value = serde_json::from_str(&text).unwrap();
        if json.get("contract_suite").is_some() {
            let header =
                std::fs::read_to_string(dir.join(json["abi_ref"].as_str().unwrap())).unwrap();
            if let Some(tag) = tag {
                let version = format!("0x{:08X}", u32::from_be_bytes(*tag));
                assert_eq!(json["abi_version_hex"], version);
                assert!(header.lines().any(|line| line.starts_with("#define ")
                    && line.contains("_ABI_VERSION ")
                    && line.contains(&format!("{version}u"))));
            }
        }
    }
}

#[test]
fn rejects_forward_and_nondominating_uses_and_invalid_phi_edges() {
    let mut ir = sample_valid_ir();
    ir.functions[0].blocks[0].instructions.swap(0, 1);
    assert!(validate_core_ir(&ir).is_err());
    let mut ir = sample_valid_ir();
    let src = ir.functions[0].blocks[0].clone();
    let block = |id: &str| IrBlock {
        id: id.into(),
        instructions: vec![],
        phis: vec![],
        structured_control: None,
        terminator: IrTerminator::Branch {
            target: "join".into(),
        },
    };
    let mut entry = block("entry");
    entry.terminator = IrTerminator::CondBranch {
        cond: ValueRef::const_bool(true),
        true_target: "yes".into(),
        false_target: "no".into(),
    };
    let mut yes = block("yes");
    yes.instructions.push(src.instructions[0].clone());
    let mut join = block("join");
    join.terminator = IrTerminator::Return { value: None };
    join.instructions.push(src.instructions[1].clone());
    ir.functions[0].blocks = vec![entry, yes, block("no"), join];
    assert!(validate_core_ir(&ir).is_err());
    let join = &mut ir.functions[0].blocks[3];
    join.instructions.clear();
    join.phis = vec![PhiNode {
        result: "r".into(),
        ty: IrType::Int {
            width: 32,
            signed: false,
        },
        provenance_id: None,
        incomings: vec![
            PhiIncoming {
                block: "yes".into(),
                value: ValueRef::ssa("tid"),
            },
            PhiIncoming {
                block: "no".into(),
                value: ValueRef::const_u32(0),
            },
        ],
    }];
    assert!(validate_core_ir(&ir).is_ok());
    ir.functions[0].blocks[3].phis[0].incomings[1].value = ValueRef::ssa("tid");
    assert!(validate_core_ir(&ir).is_err());
    ir.functions[0].blocks[3].phis[0].incomings[1].block = "yes".into();
    assert!(validate_core_ir(&ir).is_err());
    ir.functions[0].blocks[3].phis[0].incomings.pop();
    assert!(validate_core_ir(&ir).is_err());
}

#[test]
fn rejects_malformed_loop_and_nested_timestamp() {
    let mut ir = sample_valid_ir();
    let mut raw = serde_json::to_value(&ir).unwrap();
    raw["functions"][0]["blocks"][0]["debug"] = json!({"build_timestamp":"yesterday"});
    assert!(parse_and_validate_core_ir(&raw.to_string()).is_err());
    ir.functions[0].blocks[0].structured_control = Some(StructuredControl::LoopMerge {
        merge_block: "b0".into(),
        continue_block: "b0".into(),
        max_unroll_hint: Some(2),
    });
    assert!(validate_core_ir(&ir).is_err());
}

#[test]
fn integer_half_and_boolean_contracts_use_the_declared_sort() {
    let raw = serde_json::json!({"schema_version":"domain_contract.v1","contract_set_id":"typed",
        "symbols":[{"name":"u","ty":"u32"},{"name":"i","ty":"i32"},{"name":"h","ty":"fp16"},{"name":"b","ty":"bool"}],
        "contracts":[{"contract_id":"bounds","expression":"u + 1 == 16777218 && i < 0 && h == 1.0 && b"}],
        "vacuity_guard":{"canonical_witness":{"u":16777217,"i":-1,"h":1.0001,"b":true}}});
    let mut dc = parse_and_validate_domain_contract(&raw.to_string()).unwrap();
    assert!(dc.evaluate_canonical_witness("any").unwrap());
    let expr = parse_contract_expr(&dc.contracts[0].expression).unwrap();
    let term = dc.compile_clause(&expr, &Default::default()).unwrap();
    for operator in ["bvadd", "bvslt", "to_fp 5 11"] {
        assert!(term.contains(operator));
    }
    dc.vacuity_guard
        .canonical_witness
        .insert("u".into(), serde_json::json!(16777216));
    assert!(!dc.evaluate_canonical_witness("any").unwrap());
}

#[test]
fn physical_lane_domain_and_duplicate_ir_keys_are_checked_at_input() {
    let mut ir = sample_valid_ir();
    let json = serde_json::to_string(&ir).unwrap();
    let repeated = json.replacen(
        "\"local_size\":",
        "\"local_size\":[1,1,1],\"local_size\":",
        1,
    );
    assert!(parse_and_validate_core_ir(&repeated).is_err());
    ir.execution_model.local_size = Some([1, 0, 1]);
    assert!(validate_core_ir(&ir).is_err());
}

#[test]
fn deeply_nested_or_non_ascii_contract_expr_fails_without_stack_overflow() {
    let deep_parens = format!("{}x{}", "(".repeat(200), ")".repeat(200));
    assert!(parse_contract_expr(&deep_parens).is_err());
    let deep_unary = format!("{}x", "!".repeat(200));
    assert!(parse_contract_expr(&deep_unary).is_err());
    assert!(parse_contract_expr("x == 1 \u{4e2d}").is_err());
    assert!(parse_contract_expr("((x >= 0.0) && (x <= 1.0))").is_ok());
}

#[test]
fn domain_merging_rejects_duplicate_smt_names_types_guards_and_witness_aliases() {
    let layer = |name: &str, ty: &str, id: &str| {
        parse_and_validate_domain_contract(
            &json!({
                "schema_version": DOMAIN_CONTRACT_SCHEMA_VERSION,
                "contract_set_id": id,
                "symbols":[{"name":name,"ty":ty,"binding_source":"ubo_s0_b0_0_f0"}],
                "contracts":[{"contract_id":id,"expression":format!("{name} > 0")}],
                "vacuity_guard":{"required":false, "reject_unsat_premises":false,
                    "canonical_witness":{(name):1}}
            })
            .to_string(),
        )
        .unwrap()
    };
    let a = layer("A.x", "fp32", "a");
    let b = layer("B", "fp32", "b");
    let joint = merge_domain_contracts(&[a.clone(), b.clone()]).unwrap();
    assert_eq!(joint.symbols.len(), 2);
    assert_eq!(joint.contracts.len(), 2);
    assert!(joint.vacuity_guard.required && joint.vacuity_guard.reject_unsat_premises);
    assert!(joint.evaluate_canonical_witness("shader").unwrap());
    assert!(merge_domain_contracts(&[]).is_err());
    for bad in [
        layer("A.x", "fp32", "b"),
        layer("A_x", "fp32", "b"),
        layer("B", "i32", "b"),
        layer("B", "fp32", "a"),
    ] {
        assert!(merge_domain_contracts(&[a.clone(), bad]).is_err());
    }
    let mut vector = b.clone();
    vector
        .vacuity_guard
        .canonical_witness
        .insert("A".into(), json!([1, 2]));
    assert!(merge_domain_contracts(&[a.clone(), vector]).is_err());
    let mut different = b;
    different.comparison_spec.nan_rule = "canonical_equal".into();
    assert!(merge_domain_contracts(&[a, different]).is_err());
}
