use super::*;
#[path = "bindless_and_induction.rs"]
mod bindless_and_induction;
#[path = "bitcast_and_structured_loads.rs"]
mod bitcast_and_structured_loads;
#[path = "wave_and_finite_loops.rs"]
mod wave_and_finite_loops;
use std::collections::BTreeMap;
use sv_dxil_frontend::{
    DxilBlock, DxilContainer, DxilFunction, DxilInst, DxilOp, LlvmConst, LlvmType, LlvmValue,
};

const U32: usize = 1;
const BOOL: usize = 2;
const F32: usize = 3;
const PTR_WORD: usize = 9;

fn module() -> DxilModule {
    let types = vec![
        LlvmType::Void,
        LlvmType::Int(32),
        LlvmType::Int(1),
        LlvmType::Float,
        LlvmType::Int(16),
        LlvmType::Int(64),
        LlvmType::Array(3, U32),
        LlvmType::Array(2, 6),
        LlvmType::Pointer(7, 3),
        LlvmType::Pointer(U32, 3),
        LlvmType::Pointer(4, 3),
        LlvmType::Pointer(F32, 3),
    ];
    let globals = vec![LlvmValue::Global {
        name: "words".into(),
        ty: 8,
        is_constant: false,
        initializer: None,
    }];
    let f = DxilFunction {
        name: "main".into(),
        fn_val_id: 0,
        ret_ty: 0,
        param_tys: vec![],
        local_values: globals.clone(),
        blocks: vec![block(0)],
    };
    let container = DxilContainer {
        container_sha256: "a".repeat(64),
        retail_digest: [0; 16],
        is_retail_signed: false,
        parts: BTreeMap::new(),
        shader_stage: ShaderStage::Cs,
        shader_model: "cs_6_0".into(),
        dxil_version: (1, 0),
        sfi0_flags: 0,
        native_fp16: false,
        input_signature: vec![],
        primitive_signature: vec![],
        output_signature: vec![],
        bitcode: vec![],
    };
    DxilModule {
        frontier: None,
        container,
        entry_name: "main".into(),
        shader_stage: ShaderStage::Cs,
        shader_model: "cs_6_0".into(),
        numthreads: Some([1, 1, 1]),
        types,
        global_values: globals,
        md_nodes: vec![],
        named_md: BTreeMap::new(),
        resources: vec![],
        entry_input_sig: BTreeMap::new(),
        entry_output_sig: BTreeMap::new(),
        functions: BTreeMap::from([("main".into(), f)]),
    }
}

fn block(index: usize) -> DxilBlock {
    DxilBlock {
        index,
        name: format!("bb{index}"),
        instructions: vec![],
    }
}
fn constant(f: &mut DxilFunction, ty: usize, val: LlvmConst) -> usize {
    let id = f.local_values.len();
    f.local_values.push(LlvmValue::Constant { ty, val });
    id
}
fn uint(f: &mut DxilFunction, value: u32) -> usize {
    constant(f, U32, LlvmConst::Int(i64::from(value)))
}
fn inst(f: &mut DxilFunction, block: usize, ty: usize, op: DxilOp) -> usize {
    let id = f.local_values.len();
    if ty != 0 {
        f.local_values.push(LlvmValue::Inst {
            name: format!("v{id}"),
            ty,
        });
    }
    f.blocks[block].instructions.push(DxilInst {
        val_id: (ty != 0).then_some(id),
        result_ty: ty,
        op,
        debug_loc: None,
    });
    id
}
fn lower(m: &DxilModule) -> CoreSsaIr {
    lower_dxil_to_core_ir(
        m,
        &DxilLowerOptions {
            unit_id: "dx_audit".into(),
            ..Default::default()
        },
    )
    .unwrap()
}
fn end(f: &mut DxilFunction) {
    inst(f, 0, 0, DxilOp::Ret { val: None });
}
fn bounds(ir: &CoreSsaIr, wanted: Verdict) {
    let obs = run_pass3_core_ir(ir, None, &solver()).unwrap();
    let hits: Vec<_> = obs
        .iter()
        .filter(|o| o.check_id == "pass3.oob.workgroup")
        .map(ObligationReceipt::verdict)
        .collect();
    assert_eq!(hits, vec![wanted], "{obs:?}");
}

#[test]
fn dx_audit_gep_first_index_width_and_address_space() {
    for ce in [false, true] {
        for (lead, row, col, expected) in [
            (0, 1, 2, Verdict::Proven),
            (1, 0, 0, Verdict::Violation),
            (-1, 0, 0, Verdict::Violation),
        ] {
            let mut m = module();
            let f = m.functions.get_mut("main").unwrap();
            let indices = [lead, row, col]
                .map(|v| constant(f, U32, LlvmConst::Int(v)))
                .to_vec();
            let p = if ce {
                constant(f, PTR_WORD, LlvmConst::CeGep { ptr: 0, indices })
            } else {
                inst(f, 0, PTR_WORD, DxilOp::Gep { ptr: 0, indices })
            };
            let value = uint(f, 2);
            inst(f, 0, 0, DxilOp::Store { ptr: p, val: value });
            end(f);
            bounds(&lower(&m), expected);
        }
    }
    for (dest, load_ty, precise) in [(10, 4, false), (11, F32, true)] {
        let mut m = module();
        let f = m.functions.get_mut("main").unwrap();
        let z = uint(f, 0);
        let p = inst(
            f,
            0,
            PTR_WORD,
            DxilOp::Gep {
                ptr: 0,
                indices: vec![z, z, z],
            },
        );
        let cast = inst(
            f,
            0,
            dest,
            DxilOp::Cast {
                cast_op: 11,
                src: p,
                dst_ty: dest,
            },
        );
        inst(f, 0, load_ty, DxilOp::Load { ptr: cast });
        end(f);
        let ir = lower(&m);
        let ops = &ir.functions[0].blocks[0].instructions;
        assert_eq!(
            ops.iter().any(|i| matches!(i.op, IrOp::LoadShared { .. })),
            precise
        );
        assert_eq!(
            ops.iter().any(|i| matches!(
                i.op,
                IrOp::Opaque {
                    has_side_effects: true,
                    ..
                }
            )),
            !precise
        );
        assert_eq!(
            ops.iter().any(|i| matches!(i.op, IrOp::Bitcast { .. })),
            precise
        );
    }
    let mut m = module();
    let f = m.functions.get_mut("main").unwrap();
    let z = uint(f, 0);
    let wide = constant(f, 5, LlvmConst::Int(1 << 40));
    let p = inst(
        f,
        0,
        PTR_WORD,
        DxilOp::Gep {
            ptr: 0,
            indices: vec![wide, z, z],
        },
    );
    inst(f, 0, U32, DxilOp::Load { ptr: p });
    end(f);
    let obs = run_pass3_core_ir(&lower(&m), None, &solver()).unwrap();
    assert!(obs.iter().any(|o| o.verdict() == Verdict::Unknown));
}

#[test]
fn dx_audit_source_dominance_and_multi_exit_loops() {
    for valid in [false, true] {
        let mut m = module();
        let f = m.functions.get_mut("main").unwrap();
        f.blocks.extend([block(1), block(2), block(3)]);
        let c = constant(f, BOOL, LlvmConst::Int(1));
        let z = uint(f, 0);
        inst(
            f,
            0,
            0,
            DxilOp::CondBr {
                cond: c,
                true_bb: 1,
                false_bb: 2,
            },
        );
        let x = inst(
            f,
            1,
            U32,
            DxilOp::BinOp {
                opcode: 0,
                is_fp: false,
                flags: 0,
                lhs: z,
                rhs: z,
            },
        );
        inst(f, 1, 0, DxilOp::Br { target_bb: 3 });
        inst(f, 2, 0, DxilOp::Br { target_bb: 3 });
        let y = if valid {
            inst(
                f,
                3,
                U32,
                DxilOp::Phi {
                    ty: U32,
                    incomings: vec![(x, 1), (z, 2)],
                },
            )
        } else {
            x
        };
        inst(
            f,
            3,
            U32,
            DxilOp::BinOp {
                opcode: 0,
                is_fp: false,
                flags: 0,
                lhs: y,
                rhs: z,
            },
        );
        inst(f, 3, 0, DxilOp::Ret { val: None });
        assert_eq!(
            lower_dxil_to_core_ir(&m, &Default::default()).is_ok(),
            valid
        );
    }
    let mut m = module();
    let f = m.functions.get_mut("main").unwrap();
    f.blocks.extend((1..5).map(block));
    let c = constant(f, BOOL, LlvmConst::Int(1));
    inst(f, 0, 0, DxilOp::Br { target_bb: 1 });
    inst(
        f,
        1,
        0,
        DxilOp::CondBr {
            cond: c,
            true_bb: 2,
            false_bb: 3,
        },
    );
    inst(
        f,
        2,
        0,
        DxilOp::CondBr {
            cond: c,
            true_bb: 1,
            false_bb: 4,
        },
    );
    for b in [3, 4] {
        inst(f, b, 0, DxilOp::Ret { val: None });
    }
    let ir = lower(&m);
    for obs in [
        run_pass2_core_ir(&ir, &solver()).unwrap(),
        run_pass3_core_ir(&ir, None, &solver()).unwrap(),
    ] {
        assert!(
            obs.iter().any(|o| o.verdict() == Verdict::Unknown),
            "{obs:?}"
        );
    }
}

fn check_result(
    m: &mut DxilModule,
    op: u32,
    arguments: &[(usize, LlvmConst)],
    expected: u32,
    mismatch: bool,
) {
    let f = m.functions.get_mut("main").unwrap();
    let mut args = vec![uint(f, op)];
    args.extend(arguments.iter().map(|(ty, v)| constant(f, *ty, v.clone())));
    let result = inst(
        f,
        0,
        U32,
        DxilOp::Call {
            callee_id: 0,
            callee_name: format!("dx.op.audit.{op}"),
            dx_op_id: Some(op),
            args,
        },
    );
    let want = uint(f, expected);
    let ok = inst(
        f,
        0,
        BOOL,
        DxilOp::Cmp {
            is_fp: false,
            pred: 32,
            lhs: result,
            rhs: want,
        },
    );
    let z = uint(f, 0);
    let past = uint(f, 6);
    let idx = inst(
        f,
        0,
        U32,
        DxilOp::Select {
            cond: ok,
            true_val: z,
            false_val: past,
        },
    );
    let p = inst(
        f,
        0,
        PTR_WORD,
        DxilOp::Gep {
            ptr: 0,
            indices: vec![z, z, idx],
        },
    );
    inst(f, 0, 0, DxilOp::Store { ptr: p, val: z });
    end(f);
    bounds(
        &lower(m),
        if mismatch {
            Verdict::Violation
        } else {
            Verdict::Proven
        },
    );
}

#[test]
fn dx_audit_dxil_bitfield_opcode_and_edges() {
    for (op, args, expected) in [
        (31, vec![0x8000_0011], 3),
        (31, vec![u32::MAX], 32),
        (32, vec![0], u32::MAX),
        (32, vec![0x8000_0000], 31),
        (32, vec![0x118], 3),
        (51, vec![1, 0, 1], u32::MAX),
        (52, vec![1, 0, 1], 1),
        (51, vec![31, 1, 0x80000000], 0xc0000000),
        (52, vec![31, 3, 0x80000000], 0x10000000),
        (51, vec![32, 53, u32::MAX], 0),
        (53, vec![33, 33, 1, 0], 2),
        (53, vec![31, 31, 1, 7], 0x80000007),
        (37, vec![u32::MAX, 1], 1),
        (38, vec![u32::MAX, 1], u32::MAX),
        (39, vec![u32::MAX, 1], u32::MAX),
        (40, vec![u32::MAX, 1], 1),
    ] {
        let a: Vec<_> = args
            .into_iter()
            .map(|v| (U32, LlvmConst::Int(i64::from(v))))
            .collect();
        check_result(&mut module(), op, &a, expected, false);
    }
    check_result(
        &mut module(),
        51,
        &[
            (U32, LlvmConst::Int(1)),
            (U32, LlvmConst::Null),
            (U32, LlvmConst::Int(1)),
        ],
        1,
        true,
    );
}

#[test]
fn dx_audit_legacy_half_rtz_finite_overflow_infinity_and_subnormal() {
    for (x, h) in [
        (1.0008f32, 0x3c00),
        (-1.0008, 0xbc00),
        (100000.0, 0x7bff),
        (f32::INFINITY, 0x7c00),
        (f32::NEG_INFINITY, 0xfc00),
        (2.0f32.powi(-24), 1),
        (-0.0, 0x8000),
    ] {
        check_result(
            &mut module(),
            130,
            &[(F32, LlvmConst::FloatBits(u64::from(x.to_bits())))],
            h,
            false,
        );
    }
    check_result(
        &mut module(),
        130,
        &[(F32, LlvmConst::FloatBits(u64::from(1.0008f32.to_bits())))],
        0x3c01,
        true,
    );
}

#[test]
fn dx_audit_barrier_modes_preserve_memory_and_execution_scopes() {
    for (mode, mem, semantics, control) in [
        (1, "Workgroup", 0, true),
        (2, "Device", 0x48, false),
        (4, "Workgroup", 0x48, false),
        (8, "Workgroup", 0x108, false),
        (9, "Workgroup", 0x108, true),
        (15, "Device", 0x148, true),
    ] {
        let mut m = module();
        let f = m.functions.get_mut("main").unwrap();
        let args = vec![uint(f, 80), uint(f, mode)];
        inst(
            f,
            0,
            0,
            DxilOp::Call {
                callee_id: 0,
                callee_name: "dx.op.barrier".into(),
                dx_op_id: Some(80),
                args,
            },
        );
        end(f);
        let ir = lower(&m);
        let op = &ir.functions[0].blocks[0].instructions[0].op;
        match op {
            IrOp::ControlBarrier {
                exec_scope,
                mem_scope,
                semantics: s,
            } => {
                assert!(control && exec_scope == "Workgroup" && mem_scope == mem && *s == semantics)
            }
            IrOp::MemoryBarrier {
                mem_scope,
                semantics: s,
            } => assert!(!control && mem_scope == mem && *s == semantics),
            _ => panic!("mode {mode} lowered to {op:?}"),
        }
    }
}

#[test]
fn dx_audit_sm66_physical_cbv_spaces_and_special_values() {
    fn opts() -> DxilEquivOptions {
        DxilEquivOptions {
            unit_id: "dx_physical".into(),
            min_precision_as_fp16: false,
            cbv_mode: CbvBindingMode::EqualInput,
            cbv_bindings: None,
            comparison: ComparisonSpec {
                nan_rule: "canonical_equal".into(),
                inf_rule: "exact_sign".into(),
                ..Default::default()
            },
            engine_flags: EngineFeatureFlags::default(),
        }
    }
    let make = |name: &str, expr: &str| {
        compile_dxc(name, "ps_6_6", &format!(
        "cbuffer A:register(b0,space0){{float4 a;}}; cbuffer B:register(b0,space1){{float4 b;}}; float4 main():SV_Target{{return {expr};}}"), &[])
    };
    let Some(left) = make("dx_spaces_a", "a") else {
        return;
    };
    let right = make("dx_spaces_b", "b").unwrap();
    let disp = solver();
    let red = |a: &DxilModule, b: &DxilModule, opts: &DxilEquivOptions| {
        let (rows, _, _) = run_dxil_ps_mrt_equivalence(a, b, None, opts, &disp).unwrap();
        rows.iter()
            .find(|r| r.check_id.ends_with("MRT0.r"))
            .unwrap()
            .verdict()
    };
    assert_eq!(red(&left, &left, &opts()), Verdict::ConditionalProven);
    assert_eq!(red(&left, &right, &opts()), Verdict::Violation);
    let mapped = DxilEquivOptions {
        cbv_bindings: Some(CbvBindingSpec {
            remap_rhs_cbv_spaces: [(0, 1)].into(),
            lhs_cbv0_floats: vec![1.0; 4],
            rhs_cbv0_floats: vec![1.0; 4],
            ..Default::default()
        }),
        ..opts()
    };
    assert_eq!(red(&left, &left, &mapped), Verdict::ConditionalProven);
    assert!(run_dxil_ps_mrt_equivalence(&right, &left, None, &mapped, &disp).is_err());
    for (value, expected) in [(1.0, Verdict::ConditionalProven), (2.0, Verdict::Violation)] {
        let other_space = DxilEquivOptions {
            cbv_bindings: Some(CbvBindingSpec {
                remap_rhs_cbv_spaces: [(0, 37)].into(),
                lhs_cbv0_floats: vec![1.0; 4],
                rhs_cbv0_floats: vec![value; 4],
                ..Default::default()
            }),
            ..opts()
        };
        assert_eq!(red(&left, &left, &other_space), expected);
    }
    let plus = make("dx_plus_inf", "asfloat(0x7f800000u)").unwrap();
    let minus = make("dx_minus_inf", "asfloat(0xff800000u)").unwrap();
    let nan = make("dx_audit_nan", "asfloat(0x7fc00000u)").unwrap();
    let mut rules = opts();
    rules.comparison.nan_rule = "canonical_equal".into();
    rules.comparison.inf_rule = "exact_sign".into();
    assert_eq!(red(&plus, &plus, &rules), Verdict::ConditionalProven);
    assert_eq!(red(&plus, &minus, &rules), Verdict::Violation);
    assert_eq!(red(&nan, &nan, &rules), Verdict::ConditionalProven);
    rules.comparison.nan_rule = "disallow_nan".into();
    rules.comparison.inf_rule = "disallow_inf".into();
    assert_eq!(red(&plus, &plus, &rules), Verdict::Violation);
    assert_eq!(red(&nan, &nan, &rules), Verdict::Violation);
}

#[test]
fn dx_audit_sm66_raw_offset_and_unresolved_annotation() {
    let Some((raw,path))=compile_dxc_with_path("dx_raw66","cs_6_6",
        "ByteAddressBuffer src:register(t0,space2); RWStructuredBuffer<uint> dst:register(u0); [numthreads(4,1,1)] void main(uint i:SV_GroupIndex){ dst[i]=src.Load(i*4); }",&[]) else {return;};
    let disp = solver();
    let rows = |m: &DxilModule| run_pass1_dxil(m, None, None, "dx_raw", &disp).unwrap().0;
    let (validated, _) = run_pass1_dxil(&raw, Some(&path), None, "dx_raw", &disp).unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(validated
        .iter()
        .any(|r| r.check_id == "pass1.dxil.structural" && r.verdict() == Verdict::Proven));
    for field in ["dynamic", "nonzero", "handle", "annotation"] {
        let mut changed = raw.clone();
        let f = changed.functions.get_mut(&raw.entry_name).unwrap();
        let id = f.local_values.len();
        f.local_values.push(LlvmValue::Constant {
            ty: 0,
            val: LlvmConst::Int(4),
        });
        let mut hits = 0;
        for ins in f.blocks.iter_mut().flat_map(|b| &mut b.instructions) {
            if let DxilOp::Call {
                dx_op_id: Some(op),
                args,
                ..
            } = &mut ins.op
            {
                if *op == 139 && field != "annotation" {
                    match field {
                        "dynamic" => args[3] = args[2],
                        "nonzero" => args[3] = id,
                        _ => args[1] = args[0],
                    }
                    hits += 1;
                } else if *op == 216 && field == "annotation" {
                    args[2] = args[0];
                    hits += 1;
                }
            }
        }
        assert!(hits > 0);
        let obs = rows(&changed);
        let (check, want) = if matches!(field, "dynamic" | "nonzero") {
            ("pass1.dxil.structural", Verdict::Violation)
        } else {
            ("pass1.dxil.resource_shape", Verdict::Unknown)
        };
        assert!(
            obs.iter()
                .any(|r| r.check_id == check && r.verdict() == want),
            "{field}: {obs:?}"
        );
    }
}

#[test]
fn dx_audit_texture_operands_and_independent_atomic_race() {
    let Some(tex)=compile_dxc("dx_audit_texture","ps_6_0",
      "Texture2D<float4> t:register(t0); SamplerState s:register(s0); RWTexture2D<float4> u:register(u0); float4 main(float4 p:SV_Position):SV_Target{float4 v=t.SampleBias(s,p.xy,0.75,int2(1,2));u[int2(p.xy)]=float4(v.x,2,3,4);return v+t.SampleLevel(s,p.xy,2.5,int2(1,2));}",&[]) else {return;};
    let ir = lower(&tex);
    let ops: Vec<_> = ir
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .map(|i| &i.op)
        .collect();
    assert!(ops.iter().any(|op|matches!(op,IrOp::TextureSampleImplicitLod{bias:Some(b),coord,image_operands,..} if *b==ValueRef::const_f32(0.75) && coord.len()==4 && image_operands.len()==4)));
    assert!(ops.iter().any(|op|matches!(op,IrOp::TextureSampleExplicitLod{lod:Some(l),coord,image_operands,..} if *l==ValueRef::const_f32(2.5) && coord.len()==4 && image_operands.len()==3)));
    assert!(ops.iter().any(|op|matches!(op,IrOp::TextureStore{coord,values,write_mask:15,..} if coord.len()==3 && values.len()==4 && values[1]==ValueRef::const_f32(2.0) && values[3]==ValueRef::const_f32(4.0))));
    let atomic=compile_dxc("dx_audit_atomic_race","cs_6_0",
        "groupshared uint sharedWord; RWByteAddressBuffer buf:register(u0); [numthreads(2,1,1)] void main(uint tid:SV_GroupIndex){sharedWord=tid; uint prev;buf.InterlockedAdd(tid*4,1,prev);GroupMemoryBarrierWithGroupSync();buf.Store(16+tid*4,sharedWord+prev);}",&[]).unwrap();
    let obs = run_pass3_core_ir(&lower(&atomic), None, &solver()).unwrap();
    assert!(
        obs.iter()
            .any(|o| o.check_id == "pass3.dxil.resource_atomic" && o.verdict() == Verdict::Unknown),
        "{obs:?}"
    );
    assert!(
        obs.iter()
            .any(|o| o.check_id == "pass3.race.workgroup" && o.verdict() == Verdict::Violation),
        "{obs:?}"
    );
}

#[test]
fn dxil_dot_pairs_all_components_before_rsqrt() {
    for n in 2..=4 {
        for (last, expected) in [(1.0f32, Verdict::Proven), (0.0, Verdict::Violation)] {
            let mut m = module();
            let f = m.functions.get_mut("main").unwrap();
            let mut args = vec![uint(f, 52 + n)];
            for _ in 0..2 {
                for i in 0..n {
                    let value = if i + 1 == n { last } else { 0.0 };
                    args.push(constant(
                        f,
                        F32,
                        LlvmConst::FloatBits(u64::from(value.to_bits())),
                    ));
                }
            }
            let dot = inst(
                f,
                0,
                F32,
                DxilOp::Call {
                    callee_id: 0,
                    callee_name: format!("dx.op.dot{n}.f32"),
                    dx_op_id: Some(52 + n),
                    args,
                },
            );
            let op = uint(f, 25);
            inst(
                f,
                0,
                F32,
                DxilOp::Call {
                    callee_id: 0,
                    callee_name: "dx.op.unary.f32".into(),
                    dx_op_id: Some(25),
                    args: vec![op, dot],
                },
            );
            end(f);
            let obs = run_pass3_core_ir(&lower(&m), None, &solver()).unwrap();
            let hits: Vec<_> = obs
                .iter()
                .filter(|o| o.check_id == "pass3.domain.rsqrt")
                .map(ObligationReceipt::verdict)
                .collect();
            assert_eq!(hits, [expected], "dot{n}: {obs:?}");
        }
    }
}
