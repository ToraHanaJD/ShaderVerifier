use super::*;

fn cast(f: &mut DxilFunction, src: usize, dst_ty: usize, cast_op: u32) -> usize {
    inst(
        f,
        0,
        dst_ty,
        DxilOp::Cast {
            cast_op,
            src,
            dst_ty,
        },
    )
}

fn check(ir: &CoreSsaIr, suffix: &str, verdict: Verdict) {
    let obs = run_pass3_core_ir(ir, None, &solver()).unwrap();
    let hits: Vec<_> = obs
        .iter()
        .filter(|o| o.check_id.ends_with(suffix))
        .map(ObligationReceipt::verdict)
        .collect();
    assert_eq!(hits, [verdict], "{obs:?}");
}

fn divide_on_mismatch(f: &mut DxilFunction, a: usize, b: usize) {
    let eq = inst(
        f,
        0,
        BOOL,
        DxilOp::Cmp {
            is_fp: false,
            pred: 32,
            lhs: a,
            rhs: b,
        },
    );
    let d = cast(f, eq, U32, 1);
    let one = uint(f, 1);
    let yes = constant(f, BOOL, LlvmConst::Int(1));
    let denom = inst(
        f,
        0,
        U32,
        DxilOp::Select {
            cond: yes,
            true_val: d,
            false_val: one,
        },
    );
    inst(
        f,
        0,
        U32,
        DxilOp::BinOp {
            opcode: 3,
            is_fp: false,
            flags: 0,
            lhs: one,
            rhs: denom,
        },
    );
    end(f);
}

#[test]
fn vector_bitcast_lanes_nan_payload_and_negative_zero() {
    for (ty, ft, nan, zero) in [
        (4, LlvmType::Half, 0x7e15, 0x8000),
        (U32, LlvmType::Float, 0x7fc00015, 0x80000000),
        (5, LlvmType::Double, 0x7ff8000000000015, 1u64 << 63),
    ] {
        for lane in [0, 1] {
            for mismatch in [false, true] {
                let mut m = module();
                let float = m.types.len();
                m.types.extend([
                    ft.clone(),
                    LlvmType::Vector(2, ty),
                    LlvmType::Vector(2, float),
                ]);
                let f = m.functions.get_mut("main").unwrap();
                let v = constant(f, float + 1, LlvmConst::Data(vec![nan, zero]));
                let fp = cast(f, v, float + 2, 11);
                let bits = cast(f, fp, float + 1, 11);
                let idx = uint(f, lane);
                let actual = inst(f, 0, ty, DxilOp::ExtractElt { vec: bits, idx });
                let expected = constant(
                    f,
                    ty,
                    LlvmConst::Int(([nan, zero][lane as usize] ^ u64::from(mismatch)) as i64),
                );
                divide_on_mismatch(f, actual, expected);
                check(
                    &lower(&m),
                    ".udiv",
                    if mismatch {
                        Verdict::Violation
                    } else {
                        Verdict::Proven
                    },
                );
            }
        }
    }
}

#[test]
fn scalar_signed_reinterpretation_carries_inverse_and_rejects_bad_shapes() {
    for w in [16, 32, 64] {
        let mut dag = SmtDag::new();
        let fp = dag.declare_const("input", SmtSort::Fp(w));
        let a = dag.bitcast(fp, SmtSort::Bv(w));
        assert_eq!(dag.bitcast(fp, SmtSort::Bv(w)), a);
        let slice = dag.collect_slice(&[a]);
        assert!(slice
            .assertions
            .iter()
            .any(|x| x.contains("to_fp") && x.contains("input")));
        let bad = dag.bitcast(fp, SmtSort::Bv(w + 1));
        assert_eq!(dag.collect_slice(&[bad]).opaque_refs[0].op_name, "bitcast");
        let mut m = module();
        end(m.functions.get_mut("main").unwrap());
        let mut ir = lower(&m);
        let b = &mut ir.functions[0].blocks[0];
        let integer = IrType::Int {
            width: w,
            signed: true,
        };
        b.instructions.push(IrInst {
            ty: Some(integer),
            result: Some("neg".into()),
            op: IrOp::Bitcast {
                src: ValueRef::ConstFloat {
                    bits: 1 << (w - 1),
                    width: w,
                },
            },
            fp_flags: None,
            provenance_id: None,
        });
        b.instructions.push(IrInst {
            ty: Some(IrType::Float { width: w }),
            result: Some("d".into()),
            op: IrOp::Bitcast {
                src: ValueRef::ssa("neg"),
            },
            fp_flags: None,
            provenance_id: None,
        });
        b.instructions.push(IrInst {
            ty: Some(IrType::Float { width: w }),
            result: Some("div".into()),
            op: IrOp::FDiv {
                lhs: ValueRef::ConstFloat { bits: 0, width: w },
                rhs: ValueRef::ssa("d"),
            },
            fp_flags: None,
            provenance_id: None,
        });
        validate_core_ir(&ir).unwrap();
        check(&ir, ".fdiv", Verdict::Violation);
        ir.functions[0].blocks[0].instructions[0].ty = Some(IrType::Int {
            width: w + 1,
            signed: false,
        });
        assert!(validate_core_ir(&ir).is_err());
    }
    for target in [4, 5, 12] {
        let mut m = module();
        m.types.push(LlvmType::Vector(2, 4));
        let f = m.functions.get_mut("main").unwrap();
        let x = constant(f, F32, LlvmConst::Null);
        cast(f, x, target, 11);
        end(f);
        assert!(lower_dxil_to_core_ir(&m, &Default::default()).is_err());
    }
}

#[test]
fn i1_extensions_and_truncation_reach_select_with_integer_sort() {
    for (x, op, expected) in [(3, 1, 1), (2, 1, 0), (3, 2, u32::MAX), (2, 2, 0)] {
        let mut m = module();
        let f = m.functions.get_mut("main").unwrap();
        let src = uint(f, x);
        let bit = cast(f, src, BOOL, 0);
        let n = cast(f, bit, U32, op);
        let cond = constant(f, BOOL, LlvmConst::Null);
        let selected = inst(
            f,
            0,
            U32,
            DxilOp::Select {
                cond,
                true_val: src,
                false_val: n,
            },
        );
        let want = uint(f, expected);
        divide_on_mismatch(f, selected, want);
        check(&lower(&m), ".udiv", Verdict::Proven);
    }
}

fn call(f: &mut DxilFunction, ty: usize, op: u32, operands: &[usize]) -> usize {
    let mut args = vec![uint(f, op)];
    args.extend_from_slice(operands);
    inst(
        f,
        0,
        ty,
        DxilOp::Call {
            callee_id: 0,
            callee_name: format!("dx.op.test.{op}"),
            dx_op_id: Some(op),
            args,
        },
    )
}

#[test]
fn inverse_trig_closed_domain_and_unconstrained_output() {
    for (op, name) in [(15, "acos"), (16, "asin"), (17, "atan")] {
        for x in [-1.0f32, 1.0, 1.0001, -2.0, f32::INFINITY, f32::NAN] {
            let mut m = module();
            let f = m.functions.get_mut("main").unwrap();
            let input = constant(f, F32, LlvmConst::FloatBits(u64::from(x.to_bits())));
            let y = call(f, F32, op, &[input]);
            inst(
                f,
                0,
                F32,
                DxilOp::BinOp {
                    opcode: 4,
                    is_fp: true,
                    flags: 0,
                    lhs: input,
                    rhs: y,
                },
            );
            end(f);
            let ir = lower(&m);
            let valid = x.is_finite() && (op == 17 || x.abs() <= 1.0);
            check(
                &ir,
                name,
                if valid {
                    Verdict::Proven
                } else {
                    Verdict::Violation
                },
            );
            let mut dag = SmtDag::new();
            let trace = CoreIrSymExec::execute_entry(&ir, &mut dag, "old", "", 16);
            let slice = dag.collect_slice(&[trace.domain_hazards[1].hazard_cond]);
            assert_eq!(slice.math_sites[0].op, name);
            assert!(instantiate_math_envelopes(&dag, &slice.math_sites)
                .assertions
                .is_empty());
        }
    }
}

#[test]
fn real_dxil_structured_stride_nonzero_offset_and_math() {
    for model in ["ps_6_0", "ps_6_6"] {
        let m=compile_dxc("structured_trig",model,
            "struct Pixel { float2 uv; float a; float b; };
             StructuredBuffer<Pixel> pixels : register(t1);
             float4 main(uint i:SV_PrimitiveID):SV_Target {
                return float4(acos(pixels[i].a),asin(pixels[i].b),atan(pixels[i].a),1.0 / pixels[i].b);
             }",&[]).unwrap();
        let ir = lower(&m);
        assert_eq!(ir.resources[0].stride_bytes, Some(16));
        assert!(ir
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.instructions)
            .any(|i| matches!(
                i.op,
                IrOp::LoadStructured {
                    field_offset: 8,
                    ..
                }
            )));
        for suffix in ["acos", "asin", "atan", "fdiv"] {
            check(&ir, suffix, Verdict::Violation);
        }
    }
}

fn structured_pair(op: u32, offset: Option<u32>, lane: u32, other_binding: bool) -> CoreSsaIr {
    let mut m = module();
    m.types.push(LlvmType::Struct {
        name: None,
        fields: vec![U32; 5],
    });
    for slot in 0..2 {
        m.resources.push(sv_dxil_frontend::DxilResourceBinding {
            resource_class: "SRV".into(),
            local_id: slot,
            name: format!("field{slot}"),
            space: 0,
            lower_bound: slot,
            range_size: 1,
            shape_kind: 12,
            structured_stride: Some(16),
        });
    }
    let f = m.functions.get_mut("main").unwrap();
    let z = uint(f, 0);
    let o = uint(f, 1);
    let i = constant(f, U32, LlvmConst::Undef);
    // Two different SSA terms for the same runtime subscript.
    let index = inst(
        f,
        0,
        U32,
        DxilOp::BinOp {
            opcode: 0,
            is_fp: false,
            flags: 0,
            lhs: i,
            rhs: z,
        },
    );
    let alias = inst(
        f,
        0,
        U32,
        DxilOp::BinOp {
            opcode: 0,
            is_fp: false,
            flags: 0,
            lhs: index,
            rhs: z,
        },
    );
    let h = call(f, U32, 57, &[z, z, z, z]);
    let k = if other_binding {
        call(f, U32, 57, &[z, o, o, z])
    } else {
        h
    };
    let four = uint(f, 4);
    let mask = uint(f, 15);
    let args = [h, index, z, mask, four];
    let a = call(f, 12, op, &args[..if op == 68 { 3 } else { 5 }]);
    let a = inst(
        f,
        0,
        U32,
        DxilOp::ExtractVal {
            agg: a,
            indices: vec![lane],
        },
    );
    let off = match offset {
        Some(x) => {
            let n = uint(f, x);
            inst(
                f,
                0,
                U32,
                DxilOp::BinOp {
                    opcode: 0,
                    is_fp: false,
                    flags: 0,
                    lhs: n,
                    rhs: z,
                },
            )
        }
        None => i,
    };
    let args = [k, alias, off, o, four];
    let b = call(f, 12, op, &args[..if op == 68 { 3 } else { 5 }]);
    let b = inst(
        f,
        0,
        U32,
        DxilOp::ExtractVal {
            agg: b,
            indices: vec![0],
        },
    );
    divide_on_mismatch(f, a, b);
    lower(&m)
}

#[test]
fn structured_overlap_distinguishes_field_lane_index_and_resource() {
    for op in [68, 139] {
        for (off, lane, other, verdict) in [
            (Some(4), 1, false, Verdict::Proven),
            (Some(8), 1, false, Verdict::Violation),
            (Some(4), 1, true, Verdict::Violation),
            (Some(4), 0, false, Verdict::Violation),
            (Some(4), 4, false, Verdict::Unknown),
            (Some(16), 1, false, Verdict::Unknown),
            (Some(1), 1, false, Verdict::Unknown),
            (Some(u32::MAX), 1, false, Verdict::Unknown),
            (None, 1, false, Verdict::Unknown),
        ] {
            check(&structured_pair(op, off, lane, other), ".udiv", verdict);
        }
        let mut ir = structured_pair(op, Some(4), 1, false);
        ir.resources[0].element_count = Some(8);
        let read = ir.functions[0].blocks[0]
            .instructions
            .iter_mut()
            .rev()
            .find(|i| matches!(i.op, IrOp::LoadStructured { .. }))
            .unwrap();
        if let IrOp::LoadStructured { index, .. } = &mut read.op {
            *index = ValueRef::const_u32(8);
        }
        check(&ir, ".udiv", Verdict::Violation);
        let obs = run_pass3_core_ir(&ir, None, &solver()).unwrap();
        assert!(obs
            .iter()
            .any(|o| o.check_id == "pass3.oob.buffer" && o.verdict() == Verdict::Violation));
    }
}

#[test]
fn real_scalar_fp_to_bits_needs_the_inverse_in_the_solver_slice() {
    let m = compile_dxc(
        "scalar_to_bits",
        "ps_6_6",
        "uint main(float x:TEXCOORD0):SV_Target { return 7u / asuint(x); }",
        &[],
    )
    .unwrap();
    let ir = lower(&m);
    let mut dag = SmtDag::new();
    let trace = CoreIrSymExec::execute_entry(&ir, &mut dag, "single", "", 16);
    let slice = dag.collect_slice(&[trace.domain_hazards[0].hazard_cond]);
    assert!(slice
        .assertions
        .iter()
        .any(|x| x.contains("to_fp 8 24") && x.contains("fp_bits")));
    assert!(slice.opaque_refs.is_empty());
    check(&ir, ".udiv", Verdict::Violation);
}

#[test]
fn structured_masked_lane_and_unknown_stride_are_not_values() {
    let mut ir = structured_pair(139, Some(4), 1, false);
    let b = &mut ir.functions[0].blocks[0];
    let read = b
        .instructions
        .iter_mut()
        .find(|i| matches!(i.op, IrOp::LoadStructured { .. }))
        .unwrap();
    if let IrOp::LoadStructured { mask, .. } = &mut read.op {
        *mask = Some(1);
    }
    check(&ir, ".udiv", Verdict::Unknown);
    ir.resources[0].stride_bytes = None;
    assert!(validate_core_ir(&ir).is_err());
}
