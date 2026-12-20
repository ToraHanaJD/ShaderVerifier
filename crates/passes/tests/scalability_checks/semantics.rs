use super::*;

fn numeric_observation(ops: Vec<IrInst>, denominator: ValueRef) -> CoreSsaIr {
    let mut ops = ops;
    ops.push(inst(
        Some("quotient"),
        Some(u32_ty()),
        IrOp::UDiv {
            lhs: ValueRef::const_u32(1),
            rhs: denominator,
        },
    ));
    make_compute_ir(
        "aggregate_arithmetic",
        [1, 1, 1],
        vec![],
        vec![],
        vec![blk(
            "entry",
            vec![],
            None,
            ops,
            IrTerminator::Return { value: None },
        )],
    )
}

#[test]
fn nested_insert_updates_only_the_selected_scalar() {
    let pair = IrType::Vector {
        elem: Box::new(u32_ty()),
        len: 2,
    };
    let array = IrType::Array {
        elem: Box::new(pair.clone()),
        len: Some(2),
        stride: None,
    };
    let disp = z3_dispatcher();
    for (lane, expected) in [(0, Verdict::Violation), (1, Verdict::Proven)] {
        let ops = vec![
            inst(
                Some("pair"),
                Some(pair.clone()),
                IrOp::CompositeConstruct {
                    elements: vec![ValueRef::const_u32(0), ValueRef::const_u32(0)],
                },
            ),
            inst(
                Some("array"),
                Some(array.clone()),
                IrOp::CompositeConstruct {
                    elements: vec![ValueRef::ssa("pair"); 2],
                },
            ),
            inst(
                Some("updated"),
                Some(array.clone()),
                IrOp::CompositeInsert {
                    composite: ValueRef::ssa("array"),
                    value: ValueRef::const_u32(7),
                    indices: vec![0, 1],
                },
            ),
            inst(
                Some("lane"),
                Some(u32_ty()),
                IrOp::CompositeExtract {
                    composite: ValueRef::ssa("updated"),
                    indices: vec![0, lane],
                },
            ),
        ];
        let ir = numeric_observation(ops, ValueRef::ssa("lane"));
        let out = run_pass3_core_ir_with_options(&ir, None, None, &disp, flags_all()).unwrap();
        assert_eq!(agg_verdict(&out.obligations), expected, "lane {lane}");
    }
}

#[test]
fn vector_integer_comparison_preserves_each_lane() {
    let pair = IrType::Vector {
        elem: Box::new(u32_ty()),
        len: 2,
    };
    let bools = IrType::Vector {
        elem: Box::new(IrType::Bool),
        len: 2,
    };
    let disp = z3_dispatcher();
    for (lane, expected) in [(0, Verdict::Proven), (1, Verdict::Violation)] {
        let ops = vec![
            inst(
                Some("a"),
                Some(pair.clone()),
                IrOp::CompositeConstruct {
                    elements: vec![ValueRef::const_u32(2), ValueRef::const_u32(5)],
                },
            ),
            inst(
                Some("b"),
                Some(pair.clone()),
                IrOp::CompositeConstruct {
                    elements: vec![ValueRef::const_u32(3), ValueRef::const_u32(4)],
                },
            ),
            inst(
                Some("cmp"),
                Some(bools.clone()),
                IrOp::ICmp {
                    pred: CmpPred::ULt,
                    lhs: ValueRef::ssa("a"),
                    rhs: ValueRef::ssa("b"),
                },
            ),
            inst(
                Some("lane"),
                Some(IrType::Bool),
                IrOp::CompositeExtract {
                    composite: ValueRef::ssa("cmp"),
                    indices: vec![lane],
                },
            ),
            inst(
                Some("value"),
                Some(u32_ty()),
                IrOp::Select {
                    cond: ValueRef::ssa("lane"),
                    true_val: ValueRef::const_u32(1),
                    false_val: ValueRef::const_u32(0),
                },
            ),
        ];
        let ir = numeric_observation(ops, ValueRef::ssa("value"));
        let out = run_pass3_core_ir_with_options(&ir, None, None, &disp, flags_all()).unwrap();
        assert_eq!(agg_verdict(&out.obligations), expected, "lane {lane}");
    }
}

#[test]
fn external_write_dependencies_match_the_full_trace() {
    for writes in [false, true] {
        let mut ops = Vec::new();
        if writes {
            ops.push(inst(
                None,
                None,
                IrOp::StoreResource {
                    resource_id: "writer".into(),
                    index: ValueRef::const_u32(0),
                    component: None,
                    value: ValueRef::const_f32(3.0),
                    write_mask: 1,
                },
            ));
        }
        ops.push(inst(
            Some("input"),
            Some(f32_ty()),
            IrOp::LoadResource {
                resource_id: "reader".into(),
                index: ValueRef::const_u32(0),
                component: None,
                bounds_checked: false,
            },
        ));
        ops.push(inst(
            Some("value"),
            Some(f32_ty()),
            IrOp::FDiv {
                lhs: ValueRef::const_f32(1.0),
                rhs: ValueRef::ssa("input"),
            },
        ));
        let mut ir = make_compute_ir(
            "resource_views",
            [1, 1, 1],
            vec![
                unbounded_uav_f32("writer", 0),
                unbounded_uav_f32("reader", 1),
            ],
            vec![],
            vec![blk(
                "entry",
                vec![],
                None,
                ops,
                IrTerminator::Return { value: None },
            )],
        );
        let observe = |target| {
            let mut dag = SmtDag::new();
            let tr = CoreIrSymExec::execute_entry_with_slice(
                &ir, &mut dag, "single", "", 16, true, true, true, target,
            );
            let hz = &tr.domain_hazards[0];
            dag.collect_slice(&[hz.hazard_cond])
                .opaque_refs
                .into_iter()
                .map(|o| o.op_name)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            observe(SymExecSliceTarget::Pass3Safety),
            observe(SymExecSliceTarget::Full),
            "write={writes}"
        );
        let disp = z3_dispatcher();
        let run = |ir: &CoreSsaIr| {
            run_pass3_core_ir_with_options(ir, None, None, &disp, flags_all())
                .unwrap()
                .obligations
                .into_iter()
                .find(|o| o.check_id == "pass3.domain.fdiv")
                .unwrap()
        };
        let hazard = run(&ir);
        assert_eq!(hazard.verdict(), Verdict::Violation);
        let witness = hazard
            .counterexample
            .as_ref()
            .and_then(|cx| cx.get("binding_layout"));
        assert_eq!(
            witness.and_then(|s| s.as_str()),
            writes.then_some("distinct physical buffers")
        );

        let ops = &mut ir.functions[0].blocks[0].instructions;
        ops.pop();
        ops.extend([
            inst(
                Some("choose"),
                Some(IrType::Bool),
                IrOp::FCmp {
                    pred: CmpPred::OEq,
                    lhs: ValueRef::ssa("input"),
                    rhs: ValueRef::const_f32(0.0),
                },
            ),
            inst(
                Some("nonzero"),
                Some(f32_ty()),
                IrOp::Select {
                    cond: ValueRef::ssa("choose"),
                    true_val: ValueRef::const_f32(1.0),
                    false_val: ValueRef::const_f32(2.0),
                },
            ),
            inst(
                Some("safe"),
                Some(f32_ty()),
                IrOp::FDiv {
                    lhs: ValueRef::const_f32(1.0),
                    rhs: ValueRef::ssa("nonzero"),
                },
            ),
        ]);
        assert_eq!(
            run(&ir).verdict(),
            if writes {
                Verdict::Unknown
            } else {
                Verdict::Proven
            }
        );
    }
}

#[test]
fn explicit_solver_calls_observe_expiry_and_restore_the_worker() {
    let disp = z3_dispatcher();
    let q = SmtQuerySpec::new(
        "worker_deadline",
        "pass3",
        "pass3.test",
        "deadline",
        vec!["(declare-const v Bool)".into()],
        vec!["v".into()],
    );
    {
        let _guard = enter_job_deadline(Some(Duration::ZERO));
        assert_eq!(
            disp.solve_on(&q, SolverKind::Z3, 500).unwrap().status,
            SolverStatus::Timeout
        );
    }
    assert_eq!(
        disp.solve_on(&q, SolverKind::Z3, 500).unwrap().status,
        SolverStatus::Sat
    );
}

#[test]
fn counted_breaks_keep_the_value_at_each_exit() {
    let jump = |name: &str| IrTerminator::Branch {
        target: name.into(),
    };
    let branch = |cond: &str, yes: &str, no: &str| IrTerminator::CondBranch {
        cond: ValueRef::ssa(cond),
        true_target: yes.into(),
        false_target: no.into(),
    };
    let phi = |name: &str, values: Vec<(&str, ValueRef)>| PhiNode {
        result: name.into(),
        ty: u32_ty(),
        provenance_id: None,
        incomings: values
            .into_iter()
            .map(|(block, value)| PhiIncoming {
                block: block.into(),
                value,
            })
            .collect(),
    };
    let cmp = |id: &str, pred, lhs, rhs| {
        inst(Some(id), Some(IrType::Bool), IrOp::ICmp { pred, lhs, rhs })
    };
    let disp = z3_dispatcher();
    for (comparison, expected) in [
        (CmpPred::Eq, Verdict::Proven),
        (CmpPred::Ne, Verdict::Violation),
    ] {
        let ir = make_compute_ir(
            "loop_values",
            [2, 1, 1],
            vec![],
            vec![],
            vec![
                blk(
                    "entry",
                    vec![],
                    None,
                    vec![inst(
                        Some("x"),
                        Some(u32_ty()),
                        IrOp::ReadBuiltin {
                            builtin: BuiltinKind::LocalInvocationId,
                            component: Some(0),
                        },
                    )],
                    jump("head"),
                ),
                blk(
                    "head",
                    vec![phi(
                        "i",
                        vec![
                            ("entry", ValueRef::const_u32(0)),
                            ("latch", ValueRef::ssa("next")),
                        ],
                    )],
                    Some(StructuredControl::LoopMerge {
                        merge_block: "exit".into(),
                        continue_block: "latch".into(),
                        max_unroll_hint: None,
                    }),
                    vec![cmp(
                        "more",
                        CmpPred::ULt,
                        ValueRef::ssa("i"),
                        ValueRef::const_u32(3),
                    )],
                    branch("more", "body", "exit"),
                ),
                blk(
                    "body",
                    vec![],
                    None,
                    vec![cmp(
                        "done",
                        CmpPred::Eq,
                        ValueRef::ssa("i"),
                        ValueRef::ssa("x"),
                    )],
                    branch("done", "exit", "latch"),
                ),
                blk(
                    "latch",
                    vec![],
                    None,
                    vec![inst(
                        Some("next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("i"),
                            rhs: ValueRef::const_u32(1),
                        },
                    )],
                    jump("head"),
                ),
                blk(
                    "exit",
                    vec![phi(
                        "final",
                        vec![("head", ValueRef::ssa("i")), ("body", ValueRef::ssa("i"))],
                    )],
                    None,
                    vec![
                        cmp(
                            "matches",
                            comparison,
                            ValueRef::ssa("final"),
                            ValueRef::ssa("x"),
                        ),
                        inst(
                            Some("denominator"),
                            Some(u32_ty()),
                            IrOp::Select {
                                cond: ValueRef::ssa("matches"),
                                true_val: ValueRef::const_u32(1),
                                false_val: ValueRef::const_u32(0),
                            },
                        ),
                        inst(
                            Some("q"),
                            Some(u32_ty()),
                            IrOp::UDiv {
                                lhs: ValueRef::const_u32(1),
                                rhs: ValueRef::ssa("denominator"),
                            },
                        ),
                    ],
                    IrTerminator::Return { value: None },
                ),
            ],
        );
        let out = run_pass3_core_ir_with_options(&ir, None, None, &disp, flags_all()).unwrap();
        assert_eq!(agg_verdict(&out.obligations), expected);
    }
}

#[test]
fn vector_select_uses_the_corresponding_boolean_component() {
    let pair = IrType::Vector {
        elem: Box::new(u32_ty()),
        len: 2,
    };
    let mask = IrType::Vector {
        elem: Box::new(IrType::Bool),
        len: 2,
    };
    let disp = z3_dispatcher();
    for (lane, expected) in [(0, Verdict::Proven), (1, Verdict::Violation)] {
        let construct =
            |id, ty, elements| inst(Some(id), Some(ty), IrOp::CompositeConstruct { elements });
        let ir = numeric_observation(
            vec![
                construct(
                    "mask",
                    mask.clone(),
                    vec![
                        ValueRef::ConstBool { value: true },
                        ValueRef::ConstBool { value: false },
                    ],
                ),
                construct("yes", pair.clone(), vec![ValueRef::const_u32(1); 2]),
                construct("no", pair.clone(), vec![ValueRef::const_u32(0); 2]),
                inst(
                    Some("out"),
                    Some(pair.clone()),
                    IrOp::Select {
                        cond: ValueRef::ssa("mask"),
                        true_val: ValueRef::ssa("yes"),
                        false_val: ValueRef::ssa("no"),
                    },
                ),
                inst(
                    Some("den"),
                    Some(u32_ty()),
                    IrOp::CompositeExtract {
                        composite: ValueRef::ssa("out"),
                        indices: vec![lane],
                    },
                ),
            ],
            ValueRef::ssa("den"),
        );
        let out = run_pass3_core_ir_with_options(&ir, None, None, &disp, flags_all()).unwrap();
        assert_eq!(agg_verdict(&out.obligations), expected);
    }
}

#[test]
fn single_lane_domain_result_survives_partial_workgroup_coverage() {
    let disp = z3_dispatcher();
    let contract = parse_and_validate_domain_contract(
        &serde_json::json!({
            "schema_version": DOMAIN_CONTRACT_SCHEMA_VERSION, "contract_set_id":"first_lane",
            "symbols":[{"name":"tid_x_a","ty":"u32"}],
            "contracts":[{"contract_id":"lane","expression":"tid_x_a == 0",
                "smt2_expr":"(= tid_x_a #x00000000)","host_verified":true}],
            "vacuity_guard":{"required":true,"canonical_witness":{"tid_x_a":0}}
        })
        .to_string(),
    )
    .unwrap();
    for (den, expected) in [(0, Verdict::Violation), (1, Verdict::ConditionalProven)] {
        let mut ir = numeric_observation(vec![], ValueRef::const_u32(den));
        ir.shared_memory.push(shared_u32("scratch", 4));
        let out =
            run_pass3_core_ir_with_options(&ir, Some(&contract), None, &disp, flags_all()).unwrap();
        assert!(out
            .obligations
            .iter()
            .any(|o| o.verdict() == Verdict::Unknown));
        assert!(
            out.obligations
                .iter()
                .any(|o| o.verdict() == expected && o.check_id == "pass3.domain.udiv"),
            "{:?}",
            out.obligations
        );
    }
}

fn check_spirv(module: rspirv::dr::Module, name: &str) -> Verdict {
    use rspirv::binary::Assemble;
    let bytes: Vec<_> = module
        .assemble()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let view = SpirvModuleView::from_bytes(&bytes).unwrap();
    let ir = lower_spirv_to_core_ir(
        &view,
        &SourceMapResolver::empty(view.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: name.into(),
            entry_name: Some("main".into()),
            fp_mode_override: None,
        },
    )
    .unwrap();
    let out =
        run_pass3_core_ir_with_options(&ir, None, None, &z3_dispatcher(), flags_all()).unwrap();
    agg_verdict(&out.obligations)
}

#[test]
fn rectangular_matrix_products_and_boolean_reductions_match_numeric_oracle() {
    use rspirv::{dr::Builder, spirv::*};
    for (expected_entry, verdict) in [(20.0f32, Verdict::Proven), (19.0, Verdict::Violation)] {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let f = b.type_float(32, None);
        let u = b.type_int(32, 0);
        let bl = b.type_bool();
        let v2 = b.type_vector(f, 2);
        let v3 = b.type_vector(f, 3);
        let vb = b.type_vector(bl, 2);
        let a_ty = b.type_matrix(v2, 3);
        let b_ty = b.type_matrix(v3, 2);
        let product = b.type_matrix(v2, 2);
        let fc: Vec<_> = (0..=28)
            .map(|i| b.constant_bit32(f, (i as f32).to_bits()))
            .collect();
        let zero = b.constant_bit32(u, 0);
        let one = b.constant_bit32(u, 1);
        let yes = b.constant_true(bl);
        let no = b.constant_false(bl);
        let void = b.type_void();
        let sig = b.type_function(void, []);
        let entry = b
            .begin_function(void, None, FunctionControl::NONE, sig)
            .unwrap();
        b.begin_block(None).unwrap();
        let mut col = |xs: &[usize]| {
            b.composite_construct(
                if xs.len() == 2 { v2 } else { v3 },
                None,
                xs.iter().map(|&i| fc[i]),
            )
            .unwrap()
        };
        let c0 = col(&[1, 2]);
        let c1 = col(&[3, 4]);
        let c2 = col(&[5, 6]);
        let d0 = col(&[2, 0, 1]);
        let d1 = col(&[1, 3, 2]);
        let x = col(&[1, 2, 3]);
        let y = col(&[2, 1]);
        let a = b.composite_construct(a_ty, None, [c0, c1, c2]).unwrap();
        let right = b.composite_construct(b_ty, None, [d0, d1]).unwrap();
        let mv = b.matrix_times_vector(v2, None, a, x).unwrap();
        let vm = b.vector_times_matrix(v3, None, y, a).unwrap();
        let ms = b.matrix_times_scalar(a_ty, None, a, fc[2]).unwrap();
        let mm = b.matrix_times_matrix(product, None, a, right).unwrap();
        let mut checks = vec![];
        for (id, path, want) in [
            (mv, vec![0], 22),
            (mv, vec![1], 28),
            (vm, vec![1], 10),
            (vm, vec![2], 16),
            (ms, vec![2, 1], 12),
            (mm, vec![0, 1], 10),
            (mm, vec![1, 0], expected_entry as usize),
        ] {
            let value = b.composite_extract(f, None, id, path).unwrap();
            checks.push(b.f_ord_equal(bl, None, value, fc[want]).unwrap());
        }
        let mask = b.composite_construct(vb, None, [yes, no]).unwrap();
        let all = b.all(bl, None, mask).unwrap();
        checks.push(b.logical_not(bl, None, all).unwrap());
        checks.push(b.any(bl, None, mask).unwrap());
        let ok = checks
            .into_iter()
            .reduce(|a, c| b.logical_and(bl, None, a, c).unwrap())
            .unwrap();
        let den = b.select(u, None, ok, one, zero).unwrap();
        b.u_div(u, None, one, den).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(ExecutionModel::GLCompute, entry, "main", []);
        b.execution_mode(entry, ExecutionMode::LocalSize, [1, 1, 1]);
        assert_eq!(check_spirv(b.module(), "rectangular_matrix"), verdict);
    }
}

#[test]
fn glsl_integer_domains_respect_signed_bounds_and_no_signed_wrap() {
    use rspirv::{
        dr::{Builder, Operand},
        spirv::*,
    };
    for (op, x, lo, hi, nowrap, expected) in [
        (45, 0, -3, 5, false, Verdict::Violation),
        (45, 2, 5, 1, false, Verdict::Unknown),
        (44, 0, 0, -1, false, Verdict::Violation),
        (44, 0, -1, 1, false, Verdict::Unknown),
        (5, i32::MIN, 0, 0, false, Verdict::Proven),
        (5, i32::MIN, 0, 0, true, Verdict::Unknown),
        (5, -7, 0, 0, true, Verdict::Proven),
        (7, 0, 0, 0, false, Verdict::Violation),
    ] {
        let mut b = Builder::new();
        b.set_version(1, 4);
        b.capability(Capability::Shader);
        let set = b.ext_inst_import("GLSL.std.450");
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let it = b.type_int(32, u32::from(op != 44));
        let val = b.constant_bit32(it, x as u32);
        let low = b.constant_bit32(it, lo as u32);
        let high = b.constant_bit32(it, hi as u32);
        let one = b.constant_bit32(it, 1);
        let void = b.type_void();
        let sig = b.type_function(void, []);
        let entry = b
            .begin_function(void, None, FunctionControl::NONE, sig)
            .unwrap();
        b.begin_block(None).unwrap();
        let operands = if op == 5 || op == 7 {
            vec![val]
        } else {
            vec![val, low, high]
        };
        let result = b
            .ext_inst(it, None, set, op, operands.into_iter().map(Operand::IdRef))
            .unwrap();
        if nowrap {
            b.decorate(result, Decoration::NoSignedWrap, []);
        }
        b.u_div(it, None, one, result).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(ExecutionModel::GLCompute, entry, "main", []);
        b.execution_mode(entry, ExecutionMode::LocalSize, [1, 1, 1]);
        assert_eq!(
            check_spirv(b.module(), "glsl_integer"),
            expected,
            "opcode {op}, {x}, {lo}, {hi}, {nowrap}"
        );
    }
}

#[test]
fn vector_division_checks_each_lane_and_preserves_its_value() {
    let vector = IrType::Vector {
        elem: Box::new(u32_ty()),
        len: 2,
    };
    let disp = z3_dispatcher();
    for (high, want) in [(0, Verdict::Violation), (2, Verdict::Proven)] {
        let composite = |id, lo, hi| {
            inst(
                Some(id),
                Some(vector.clone()),
                IrOp::CompositeConstruct {
                    elements: vec![ValueRef::const_u32(lo), ValueRef::const_u32(hi)],
                },
            )
        };
        let ir = numeric_observation(
            vec![
                composite("numerator", 8, 4),
                composite("divisor", 2, high),
                inst(
                    Some("quotients"),
                    Some(vector.clone()),
                    IrOp::UDiv {
                        lhs: ValueRef::ssa("numerator"),
                        rhs: ValueRef::ssa("divisor"),
                    },
                ),
                inst(
                    Some("high"),
                    Some(u32_ty()),
                    IrOp::CompositeExtract {
                        composite: ValueRef::ssa("quotients"),
                        indices: vec![1],
                    },
                ),
            ],
            ValueRef::ssa("high"),
        );
        let out = run_pass3_core_ir_with_options(&ir, None, None, &disp, flags_all()).unwrap();
        assert_eq!(agg_verdict(&out.obligations), want);
        assert_eq!(
            out.obligations
                .iter()
                .filter(|o| o.check_id == "pass3.domain.udiv")
                .count(),
            3
        );
    }
}

#[test]
fn binary64_bitcast_and_mixed_width_bounds_preserve_high_bits() {
    let disp = z3_dispatcher();
    let wide = IrType::Int {
        width: 64,
        signed: false,
    };
    let fp = IrType::Float { width: 64 };
    for (bits, expect) in [
        (0x3ff0000000000000i64, Verdict::Proven),
        (0, Verdict::Violation),
    ] {
        let ir = numeric_observation(
            vec![
                inst(
                    Some("d"),
                    Some(fp.clone()),
                    IrOp::Bitcast {
                        src: ValueRef::ConstInt {
                            value: bits,
                            width: 64,
                            signed: false,
                        },
                    },
                ),
                inst(
                    Some("b"),
                    Some(wide.clone()),
                    IrOp::Bitcast {
                        src: ValueRef::ssa("d"),
                    },
                ),
                inst(
                    Some("larger"),
                    Some(IrType::Bool),
                    IrOp::ICmp {
                        pred: CmpPred::UGt,
                        lhs: ValueRef::ssa("b"),
                        rhs: ValueRef::const_u32(0),
                    },
                ),
                inst(
                    Some("den"),
                    Some(u32_ty()),
                    IrOp::Select {
                        cond: ValueRef::ssa("larger"),
                        true_val: ValueRef::const_u32(1),
                        false_val: ValueRef::const_u32(0),
                    },
                ),
            ],
            ValueRef::ssa("den"),
        );
        let out = run_pass3_core_ir_with_options(&ir, None, None, &disp, flags_all()).unwrap();
        assert_eq!(agg_verdict(&out.obligations), expect);
    }
}

#[test]
fn switch_64_bit_case_retains_the_high_word_from_binary_spirv() {
    use rspirv::{
        dr::{Builder, Operand},
        spirv::*,
    };
    for (selector, verdict) in [(1u64 << 32, Verdict::Violation), (0, Verdict::Proven)] {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.capability(Capability::Int64);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let u = b.type_int(32, 0);
        let wide = b.type_int(64, 0);
        let key = b.constant_bit64(wide, selector);
        let one = b.constant_bit32(u, 1);
        let zero = b.constant_bit32(u, 0);
        let void = b.type_void();
        let sig = b.type_function(void, []);
        let entry = b
            .begin_function(void, None, FunctionControl::NONE, sig)
            .unwrap();
        b.begin_block(None).unwrap();
        let danger = b.id();
        let end = b.id();
        b.selection_merge(end, SelectionControl::NONE).unwrap();
        b.switch(key, end, [(Operand::LiteralBit64(1u64 << 32), danger)])
            .unwrap();
        b.begin_block(Some(danger)).unwrap();
        b.u_div(u, None, one, zero).unwrap();
        b.branch(end).unwrap();
        b.begin_block(Some(end)).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(ExecutionModel::GLCompute, entry, "main", []);
        b.execution_mode(entry, ExecutionMode::LocalSize, [1, 1, 1]);
        assert_eq!(check_spirv(b.module(), "switch_64"), verdict);
    }
}

#[test]
fn switch_control_keeps_divergent_early_returns_and_rejects_composite_selectors() {
    let disp = z3_dispatcher();
    let zero = ValueRef::const_u32(0);
    let one = ValueRef::const_u32(1);
    for (selector, p2, p3) in [
        (zero.clone(), Verdict::Proven, Verdict::Violation),
        (one.clone(), Verdict::Proven, Verdict::Proven),
        (ValueRef::ssa("tid"), Verdict::Violation, Verdict::Violation),
        (
            ValueRef::ssa("invalid_selector"),
            Verdict::Unknown,
            Verdict::Unknown,
        ),
    ] {
        let ir = make_compute_ir(
            "switch_paths",
            [2, 1, 1],
            vec![],
            vec![],
            vec![
                blk(
                    "entry",
                    vec![],
                    None,
                    vec![
                        inst(
                            Some("tid"),
                            Some(u32_ty()),
                            IrOp::ReadBuiltin {
                                builtin: BuiltinKind::LocalInvocationId,
                                component: Some(0),
                            },
                        ),
                        inst(
                            Some("invalid_selector"),
                            Some(IrType::Vector {
                                elem: Box::new(u32_ty()),
                                len: 2,
                            }),
                            IrOp::CompositeConstruct {
                                elements: vec![zero.clone(), one.clone()],
                            },
                        ),
                    ],
                    IrTerminator::Switch {
                        selector,
                        cases: vec![(0, "site".into())],
                        default_target: "early".into(),
                    },
                ),
                blk(
                    "early",
                    vec![],
                    None,
                    vec![],
                    IrTerminator::Return { value: None },
                ),
                blk(
                    "site",
                    vec![],
                    None,
                    vec![
                        wg_barrier(),
                        inst(
                            Some("q"),
                            Some(u32_ty()),
                            IrOp::UDiv {
                                lhs: one.clone(),
                                rhs: zero.clone(),
                            },
                        ),
                    ],
                    IrTerminator::Return { value: None },
                ),
            ],
        );
        assert_eq!(
            agg_verdict(
                &run_pass2_core_ir_with_options(&ir, None, &disp, flags_all())
                    .unwrap()
                    .0
            ),
            p2
        );
        assert_eq!(
            agg_verdict(
                &run_pass3_core_ir_with_options(&ir, None, None, &disp, flags_all())
                    .unwrap()
                    .obligations
            ),
            p3
        );
    }
}

#[test]
fn boundary_fdiv_witnesses_have_stable_hashes_and_preserve_general_sat() {
    let disp = z3_dispatcher();
    let base_query = SmtQuerySpec::new(
        "domain",
        "pass3",
        "pass3.domain.fdiv",
        "stable_witness",
        vec!["(declare-const in_sig0 (_ FloatingPoint 8 24))".into()],
        vec![],
    );
    for (condition, pinned) in [
        ("(fp.isZero in_sig0)", true),
        ("(= in_sig0 ((_ to_fp 8 24) #x40000000))", false),
    ] {
        let mut query = base_query.clone();
        query.assertions.push(condition.into());
        let mut expected = query.clone();
        if pinned {
            expected
                .assertions
                .push("(= in_sig0 (_ +zero 8 24))".into());
        }
        let clean = UncheckedObligation::new("pass3", "pass3.domain.fdiv", "stable_witness")
            .audit_opaque(&[])
            .unwrap()
            .verify_vacuity(
                &VacuityCheckInput {
                    unit_id: "stable_witness".into(),
                    variant_id: "default".into(),
                    contract: None,
                    premise_sat_query: build_trivial_sat_vacuity_query(
                        "stable_witness",
                        "pass3.domain.fdiv",
                    ),
                    host_verified: false,
                    has_conditional_assumptions: false,
                },
                &disp,
            )
            .unwrap();
        let outcome = clean
            .verify_with_solver(&query, &disp)
            .unwrap_err()
            .unwrap();
        assert_eq!(outcome.outcome().status, SolverStatus::Sat);
        assert_eq!(
            outcome.outcome().query_sha256,
            sv_ir::sha256_hex(expected.core_script().as_bytes())
        );
    }
}

#[test]
fn spirv_frem_and_fmod_have_different_quotients() {
    use rspirv::{dr::Builder, spirv::*};
    for (floor, expected) in [(false, Verdict::Violation), (true, Verdict::Proven)] {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let f = b.type_float(32, None);
        let x = b.constant_bit32(f, (-7.0_f32).to_bits());
        let y = b.constant_bit32(f, 4.0_f32.to_bits());
        let z = b.constant_bit32(f, (-3.0_f32).to_bits());
        let void = b.type_void();
        let sig = b.type_function(void, []);
        let entry = b
            .begin_function(void, None, FunctionControl::NONE, sig)
            .unwrap();
        b.begin_block(None).unwrap();
        let value = if floor {
            b.f_mod(f, None, x, y).unwrap()
        } else {
            b.f_rem(f, None, x, y).unwrap()
        };
        let den = b.f_sub(f, None, value, z).unwrap();
        b.f_div(f, None, x, den).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(ExecutionModel::GLCompute, entry, "main", []);
        b.execution_mode(entry, ExecutionMode::LocalSize, [1, 1, 1]);
        assert_eq!(
            check_spirv(b.module(), if floor { "floor_mod" } else { "trunc_rem" }),
            expected
        );
    }
}

#[test]
fn spirv_floor_mod_outputs_and_definedness_on_both_sides() {
    use rspirv::{binary::Assemble, dr::Instruction, spirv::Op};
    let shader = |expr: &str, floor: bool| {
        let src = format!(
            "@group(0) @binding(0) var<storage,read_write> outbuf:array<f32,1>;
            @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i:u32){{
            let x=f32(i)-1.; outbuf[0]={expr};}}"
        );
        let bytes =
            sv_wgsl_frontend::compile_wgsl(&src, std::path::Path::new("test.wgsl"), None).unwrap();
        let mut module = SpirvModuleView::from_bytes(&bytes).unwrap().module;
        // Construct a paired binary differing only in the quotient opcode.
        if floor {
            let inst = module
                .all_inst_iter_mut()
                .find(|i| i.class.opcode == Op::FRem)
                .unwrap();
            *inst = Instruction::new(
                Op::FMod,
                inst.result_type,
                inst.result_id,
                inst.operands.clone(),
            );
        }
        let bytes: Vec<_> = module
            .assemble()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let view = SpirvModuleView::from_bytes(&bytes).unwrap();
        lower_spirv_to_core_ir(
            &view,
            &SourceMapResolver::empty(view.sha256.clone()),
            &SpirvLowerOptions {
                unit_id: "mod".into(),
                entry_name: Some("main".into()),
                fp_mode_override: Some(FpModeKind::StrictIeee),
            },
        )
        .unwrap()
    };
    let floor = shader("x%3.", true);
    let bad = shader("x%(x+1.)", true);
    let expected = shader("2.", false);
    let trunc = shader("x%3.", false);
    let disp = z3_dispatcher();
    for (module, verdict) in [(&floor, Verdict::Proven), (&bad, Verdict::Violation)] {
        let obs = run_pass3_core_ir(module, None, &disp).unwrap();
        assert!(
            obs.iter()
                .any(|o| o.check_id == "pass3.domain.fmod" && o.verdict() == verdict),
            "{obs:?}"
        );
    }
    for (left, right, expected) in [
        (&floor, &expected, Verdict::Proven),
        (&floor, &trunc, Verdict::Violation),
        (&floor, &bad, Verdict::Unknown),
        (&bad, &floor, Verdict::Unknown),
    ] {
        let (obs, _, _) = run_pass4_core_ir(left, right, None, &disp).unwrap();
        assert_eq!(agg_verdict(&obs), expected, "{obs:?}");
        if expected == Verdict::Unknown {
            assert_eq!(obs[0].check_id, "pass4.preflight.arithmetic");
        }
    }
}
