use sv_ir::*;
use sv_spirv_frontend::*;

#[test]
fn parses_and_lowers_compressed_spirv_with_unreachable_loop_latches() {
    use flate2::{write::GzEncoder, Compression};
    use rspirv::{binary::Assemble, dr::Builder, spirv::*};
    use std::io::Write;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let sig = b.type_function(void, []);
    let fun = b
        .begin_function(void, None, FunctionControl::NONE, sig)
        .unwrap();
    b.begin_block(None).unwrap();
    let mut loops = Vec::new();
    for _ in 0..2 {
        let header = b.id();
        let latch = b.id();
        let merge = b.id();
        b.branch(header).unwrap();
        b.begin_block(Some(header)).unwrap();
        b.loop_merge(merge, latch, LoopControl::NONE, []).unwrap();
        b.branch(merge).unwrap();
        b.begin_block(Some(latch)).unwrap();
        b.branch(header).unwrap();
        b.begin_block(Some(merge)).unwrap();
        loops.push((format!("bb_{header}"), format!("bb_{latch}")));
    }
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::Fragment, fun, "main", []);
    b.execution_mode(fun, ExecutionMode::OriginUpperLeft, []);
    let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
    for word in b.module().assemble() {
        gz.write_all(&word.to_le_bytes()).unwrap();
    }
    let spv_gz = std::env::temp_dir().join(format!("sv-loops-{}.spv.gz", std::process::id()));
    std::fs::write(&spv_gz, gz.finish().unwrap()).unwrap();
    let parsed = SpirvModuleView::from_file(&spv_gz);
    std::fs::remove_file(spv_gz).unwrap();
    let view = parsed.unwrap();
    assert!(!view.entry_points.is_empty());
    assert!(!view.inst_word_offsets.is_empty());
    let resolver = SourceMapResolver::empty(view.sha256.clone());
    let ir = lower_spirv_to_core_ir(
        &view,
        &resolver,
        &SpirvLowerOptions {
            unit_id: "compressed_fragment_loops".into(),
            entry_name: None,
            fp_mode_override: None,
        },
    )
    .unwrap();
    validate_core_ir(&ir).unwrap();
    let blocks: Vec<_> = ir.functions.iter().flat_map(|f| &f.blocks).collect();
    for (header, latch) in loops {
        let h = blocks.iter().find(|b| b.id == header).unwrap();
        let c = blocks.iter().find(|b| b.id == latch).unwrap();
        assert!(h.structured_control.is_none());
        assert!(matches!(&c.terminator, IrTerminator::Branch { target } if target == &header));
        assert!(!blocks
            .iter()
            .any(|b| b.terminator.targets().contains(&latch.as_str())));
    }
    let json = to_canonical_json_string(&ir).unwrap();
    assert!(json.contains("\"core_ssa_ir.v1\""));
}

#[test]
fn unfixed_specialization_cannot_certify_the_group_or_its_barrier() {
    use rspirv::{binary::Assemble, dr::Builder, spirv::*};
    for (size_id, specialized_builtin, specialize_scope) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let uint = b.type_int(32, 0);
        let spec = b.spec_constant_bit32(uint, 2);
        let one = b.constant_bit32(uint, 1);
        let group = b.constant_bit32(uint, 2);
        let sem = b.constant_bit32(uint, 0x108);
        if specialized_builtin {
            let size_type = b.type_vector(uint, 3);
            let size = b.spec_constant_composite(size_type, [spec, one, one]);
            b.decorate(
                size,
                Decoration::BuiltIn,
                [rspirv::dr::Operand::BuiltIn(BuiltIn::WorkgroupSize)],
            );
        }
        let void = b.type_void();
        let sig = b.type_function(void, []);
        let fun = b
            .begin_function(void, None, FunctionControl::NONE, sig)
            .unwrap();
        b.begin_block(None).unwrap();
        b.control_barrier(if specialize_scope { spec } else { group }, group, sem)
            .unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(ExecutionModel::GLCompute, fun, "main", []);
        if size_id {
            b.execution_mode_id(fun, ExecutionMode::LocalSizeId, [spec, one, one]);
        } else {
            b.execution_mode(fun, ExecutionMode::LocalSize, [2, 1, 1]);
        }
        let bytes: Vec<_> = b
            .module()
            .assemble()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let view = match SpirvModuleView::from_bytes(&bytes) {
            // The pinned rspirv loader rejects ExecutionModeId before lowering.
            // A decoder that supports it still must not certify the default size.
            Err(SpirvError::Parse(message)) if size_id => {
                assert!(
                    message.contains("DetachedInstruction") && message.contains("ExecutionModeId")
                );
                continue;
            }
            result => result.unwrap(),
        };
        let result = lower_spirv_to_core_ir(
            &view,
            &SourceMapResolver::empty(view.sha256.clone()),
            &SpirvLowerOptions {
                unit_id: "scope".into(),
                entry_name: Some("main".into()),
                fp_mode_override: None,
            },
        );
        if specialize_scope || specialized_builtin {
            assert!(result.unwrap_err().to_string().contains("specialize"));
        } else {
            let expected = (!size_id).then_some([2, 1, 1]);
            assert_eq!(
                view.select_entry(Some("main")).unwrap().local_size,
                expected
            );
            assert_eq!(result.unwrap().execution_model.local_size, expected);
        }
    }
}

#[test]
fn dynamic_local_member_retains_opaque_read_and_write_dependencies() {
    use rspirv::{binary::Assemble, dr::Builder, spirv::*};
    // Case A: Fixed-size local array with len > 16 falls back to opaque dynamic load/store
    // while preserving operand dependencies.
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let uint = b.type_int(32, 0);
    let zero = b.constant_bit32(uint, 0);
    let one = b.constant_bit32(uint, 1);
    let thirty_two = b.constant_bit32(uint, 32);
    let array = b.type_array(uint, thirty_two);
    let ptr = b.type_pointer(None, StorageClass::Function, array);
    let elem = b.type_pointer(None, StorageClass::Function, uint);
    let void = b.type_void();
    let sig = b.type_function(void, []);
    let fun = b
        .begin_function(void, None, FunctionControl::NONE, sig)
        .unwrap();
    b.begin_block(None).unwrap();
    let local = b.variable(ptr, None, StorageClass::Function, None);
    let index = b.i_add(uint, None, zero, one).unwrap();
    let addr = b.access_chain(elem, None, local, [index]).unwrap();
    let loaded = b.load(uint, None, addr, None, []).unwrap();
    b.store(addr, loaded, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, fun, "main", []);
    b.execution_mode(fun, ExecutionMode::LocalSize, [1, 1, 1]);
    let bytes: Vec<_> = b
        .module()
        .assemble()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let view = SpirvModuleView::from_bytes(&bytes).unwrap();
    let ir = lower_spirv_to_core_ir(
        &view,
        &SourceMapResolver::empty(view.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: "local_member_large".into(),
            entry_name: Some("main".into()),
            fp_mode_override: None,
        },
    )
    .unwrap();
    let events: Vec<_> = ir
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter_map(|i| match &i.op {
            IrOp::Opaque {
                op_name, operands, ..
            } => Some((op_name.as_str(), operands.len())),
            _ => None,
        })
        .collect();
    assert!(events.contains(&("spirv.local.dynamic_load", 1)));
    assert!(events.contains(&("spirv.local.dynamic_store", 2)));

    // Case B: Small fixed-size local array (len <= 16) lowers exactly to Core IR selects/inserts
    // with zero opaque dynamic_load/store nodes.
    let mut b2 = Builder::new();
    b2.set_version(1, 3);
    b2.capability(Capability::Shader);
    b2.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let u2 = b2.type_int(32, 0);
    let z2 = b2.constant_bit32(u2, 0);
    let o2 = b2.constant_bit32(u2, 1);
    let four = b2.constant_bit32(u2, 4);
    let arr4 = b2.type_array(u2, four);
    let ptr4 = b2.type_pointer(None, StorageClass::Function, arr4);
    let elem4 = b2.type_pointer(None, StorageClass::Function, u2);
    let v2 = b2.type_void();
    let s2 = b2.type_function(v2, []);
    let f2 = b2
        .begin_function(v2, None, FunctionControl::NONE, s2)
        .unwrap();
    b2.begin_block(None).unwrap();
    let loc4 = b2.variable(ptr4, None, StorageClass::Function, None);
    let idx4 = b2.i_add(u2, None, z2, o2).unwrap();
    let addr4 = b2.access_chain(elem4, None, loc4, [idx4]).unwrap();
    let ld4 = b2.load(u2, None, addr4, None, []).unwrap();
    b2.store(addr4, ld4, None, []).unwrap();
    b2.ret().unwrap();
    b2.end_function().unwrap();
    b2.entry_point(ExecutionModel::GLCompute, f2, "main", []);
    b2.execution_mode(f2, ExecutionMode::LocalSize, [1, 1, 1]);
    let bytes2: Vec<_> = b2
        .module()
        .assemble()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let view2 = SpirvModuleView::from_bytes(&bytes2).unwrap();
    let ir2 = lower_spirv_to_core_ir(
        &view2,
        &SourceMapResolver::empty(view2.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: "local_member_exact".into(),
            entry_name: Some("main".into()),
            fp_mode_override: None,
        },
    )
    .unwrap();
    validate_core_ir(&ir2).unwrap();
    let has_opaque = ir2
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .any(|i| matches!(i.op, IrOp::Opaque { .. }));
    assert!(
        !has_opaque,
        "small local dynamic array should lower without opaque ops"
    );
}

#[test]
fn lowers_2d_shared_array_and_matrix_all_any_glsl_int_ops_without_opaque() {
    use rspirv::{binary::Assemble, dr::Builder, dr::Operand, spirv::*};
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);

    let f32_ty = b.type_float(32, None);
    let u32_ty = b.type_int(32, 0);
    let i32_ty = b.type_int(32, 1);
    let bool_ty = b.type_bool();
    let vec2_f = b.type_vector(f32_ty, 2);
    let vec2_i = b.type_vector(i32_ty, 2);
    let vec2_b = b.type_vector(bool_ty, 2);
    let mat2 = b.type_matrix(vec2_f, 2);

    let c4 = b.constant_bit32(u32_ty, 4);
    let row_ty = b.type_array(f32_ty, c4);
    let arr2d_ty = b.type_array(row_ty, c4);
    let ptr_wg_arr = b.type_pointer(None, StorageClass::Workgroup, arr2d_ty);
    let ptr_wg_f = b.type_pointer(None, StorageClass::Workgroup, f32_ty);
    let shared_2d = b.variable(ptr_wg_arr, None, StorageClass::Workgroup, None);

    let c0_u = b.constant_bit32(u32_ty, 0);
    let c1_u = b.constant_bit32(u32_ty, 1);
    let c2_u = b.constant_bit32(u32_ty, 2);
    let cm3_i = b.constant_bit32(i32_ty, (-3i32) as u32);
    let c5_i = b.constant_bit32(i32_ty, 5);
    let c1_f = b.constant_bit32(f32_ty, 1.0f32.to_bits());
    let c2_f = b.constant_bit32(f32_ty, 2.0f32.to_bits());
    let v_f = b.constant_composite(vec2_f, [c1_f, c2_f]);
    let m_f = b.constant_composite(mat2, [v_f, v_f]);
    let v_i1 = b.constant_composite(vec2_i, [cm3_i, c5_i]);
    let v_i2 = b.constant_composite(vec2_i, [c5_i, cm3_i]);
    let bt = b.constant_true(bool_ty);
    let bf = b.constant_false(bool_ty);
    let v_b = b.constant_composite(vec2_b, [bt, bf]);

    let void = b.type_void();
    let sig = b.type_function(void, []);
    let fun = b
        .begin_function(void, None, FunctionControl::NONE, sig)
        .unwrap();
    b.begin_block(None).unwrap();

    // 2D groupshared dynamic access [r][c]
    let r = b.i_add(u32_ty, None, c0_u, c1_u).unwrap();
    let c = b.i_add(u32_ty, None, c1_u, c1_u).unwrap();
    let cell_ptr = b.access_chain(ptr_wg_f, None, shared_2d, [r, c]).unwrap();
    let _loaded = b.load(f32_ty, None, cell_ptr, None, []).unwrap();

    // Matrix ops
    let mv = b.matrix_times_vector(vec2_f, None, m_f, v_f).unwrap();
    let _vm = b.vector_times_matrix(vec2_f, None, mv, m_f).unwrap();
    let ms = b.matrix_times_scalar(mat2, None, m_f, c2_f).unwrap();
    let _mm = b.matrix_times_matrix(mat2, None, m_f, ms).unwrap();

    // All / Any
    let _all_b = b.all(bool_ty, None, v_b).unwrap();
    let _any_b = b.any(bool_ty, None, v_b).unwrap();

    // GLSL.std.450 integer ops: SAbs(5), SSign(7), UMin(38), SMin(39), UMax(41), SMax(42), UClamp(44), SClamp(45)
    let _sabs = b
        .ext_inst(i32_ty, None, glsl, 5, [Operand::IdRef(cm3_i)])
        .unwrap();
    let _ssign = b
        .ext_inst(i32_ty, None, glsl, 7, [Operand::IdRef(cm3_i)])
        .unwrap();
    let _umin = b
        .ext_inst(
            u32_ty,
            None,
            glsl,
            38,
            [Operand::IdRef(c1_u), Operand::IdRef(c2_u)],
        )
        .unwrap();
    let _smin = b
        .ext_inst(
            vec2_i,
            None,
            glsl,
            39,
            [Operand::IdRef(v_i1), Operand::IdRef(v_i2)],
        )
        .unwrap();
    let _umax = b
        .ext_inst(
            u32_ty,
            None,
            glsl,
            41,
            [Operand::IdRef(c1_u), Operand::IdRef(c2_u)],
        )
        .unwrap();
    let _smax = b
        .ext_inst(
            vec2_i,
            None,
            glsl,
            42,
            [Operand::IdRef(v_i1), Operand::IdRef(v_i2)],
        )
        .unwrap();
    let _uclamp = b
        .ext_inst(
            u32_ty,
            None,
            glsl,
            44,
            [
                Operand::IdRef(c2_u),
                Operand::IdRef(c0_u),
                Operand::IdRef(c1_u),
            ],
        )
        .unwrap();
    let _sclamp = b
        .ext_inst(
            i32_ty,
            None,
            glsl,
            45,
            [
                Operand::IdRef(cm3_i),
                Operand::IdRef(cm3_i),
                Operand::IdRef(c5_i),
            ],
        )
        .unwrap();

    b.store(cell_ptr, c1_f, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, fun, "main", []);
    b.execution_mode(fun, ExecutionMode::LocalSize, [4, 4, 1]);

    let bytes: Vec<_> = b
        .module()
        .assemble()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let view = SpirvModuleView::from_bytes(&bytes).unwrap();
    let ir = lower_spirv_to_core_ir(
        &view,
        &SourceMapResolver::empty(view.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: "spirv_2d_and_pure_ops".into(),
            entry_name: Some("main".into()),
            fp_mode_override: None,
        },
    )
    .unwrap();
    validate_core_ir(&ir).unwrap();
    assert_eq!(ir.shared_memory.len(), 1);
    assert_eq!(ir.shared_memory[0].element_count, Some(16));
    let opaques: Vec<_> = ir
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter_map(|i| match &i.op {
            IrOp::Opaque { op_name, .. } => Some(op_name.clone()),
            _ => None,
        })
        .collect();
    assert!(opaques.is_empty(), "expected 0 opaques, got {opaques:?}");
}

#[test]
fn cyclic_spirv_types_and_constant_composites_do_not_overflow_stack() {
    // Hand-assembled minimal SPIR-V 1.3 binary with:
    // - %10 = OpTypeStruct %10 (self-cyclic type)
    // - %11 = OpConstantComposite %10 %11 (self-cyclic constant composite)
    // - %12 = OpTypePointer Function %10
    // - %13 = OpVariable %12 Function + OpStore %13 %11
    let mut words: Vec<u32> = vec![
        0x0723_0203, // Magic
        0x0001_0300, // Version 1.3
        0,           // Generator
        20,          // Bound
        0,           // Schema
        // OpCapability Shader (17)
        (2 << 16) | 17,
        1,
        // OpMemoryModel Logical GLSL450 (14)
        (3 << 16) | 14,
        0,
        1,
        // OpEntryPoint GLCompute %4 "main" (15)
        (5 << 16) | 15,
        5,
        4,
        u32::from_le_bytes(*b"main"),
        0,
        // OpExecutionMode %4 LocalSize 1 1 1 (16)
        (6 << 16) | 16,
        4,
        17,
        1,
        1,
        1,
        // %1 = OpTypeVoid (19)
        (2 << 16) | 19,
        1,
        // %2 = OpTypeFunction %1 (33)
        (3 << 16) | 33,
        2,
        1,
        // %10 = OpTypeStruct %10 (30) — cyclic type!
        (3 << 16) | 30,
        10,
        10,
        // %12 = OpTypePointer Function %10 (32)
        (4 << 16) | 32,
        12,
        7,
        10,
        // %11 = OpConstantComposite %10 %11 (44) — cyclic constant composite!
        (4 << 16) | 44,
        10,
        11,
        11,
        // %4 = OpFunction %1 None %2 (54)
        (5 << 16) | 54,
        1,
        4,
        0,
        2,
        // %5 = OpLabel (248)
        (2 << 16) | 248,
        5,
        // %13 = OpVariable %12 Function (59)
        (4 << 16) | 59,
        12,
        13,
        7,
        // OpStore %13 %11 (62)
        (3 << 16) | 62,
        13,
        11,
        // OpReturn (253)
        (1 << 16) | 253,
        // OpFunctionEnd (56)
        (1 << 16) | 56,
    ];
    let bytes: Vec<u8> = words.drain(..).flat_map(u32::to_le_bytes).collect();
    let view = SpirvModuleView::from_bytes(&bytes).unwrap();
    assert_eq!(view.type_byte_size(10), None);
    let lowered = lower_spirv_to_core_ir(
        &view,
        &SourceMapResolver::empty(view.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: "cyclic_spv".into(),
            entry_name: Some("main".into()),
            fp_mode_override: None,
        },
    );
    // Cyclic OpConstantComposite cannot form a valid SSA definition and must fail closed
    // without overflowing the stack.
    assert!(lowered.is_err());

    // Also verify a module with a cyclic OpTypeStruct (without cyclic constant) lowers cleanly
    // with an opaque recursive type placeholder and no stack overflow.
    let mut words_ty_only: Vec<u32> = vec![
        0x0723_0203,
        0x0001_0300,
        0,
        20,
        0,
        (2 << 16) | 17,
        1,
        (3 << 16) | 14,
        0,
        1,
        (5 << 16) | 15,
        5,
        4,
        u32::from_le_bytes(*b"main"),
        0,
        (6 << 16) | 16,
        4,
        17,
        1,
        1,
        1,
        (2 << 16) | 19,
        1,
        (3 << 16) | 33,
        2,
        1,
        (3 << 16) | 30,
        10,
        10,
        (4 << 16) | 32,
        12,
        7,
        10,
        (5 << 16) | 54,
        1,
        4,
        0,
        2,
        (2 << 16) | 248,
        5,
        (4 << 16) | 59,
        12,
        13,
        7,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ];
    let bytes_ty: Vec<u8> = words_ty_only.drain(..).flat_map(u32::to_le_bytes).collect();
    let view_ty = SpirvModuleView::from_bytes(&bytes_ty).unwrap();
    assert_eq!(view_ty.type_byte_size(10), None);
    let ir_ty = lower_spirv_to_core_ir(
        &view_ty,
        &SourceMapResolver::empty(view_ty.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: "cyclic_spv_ty".into(),
            entry_name: Some("main".into()),
            fp_mode_override: None,
        },
    )
    .unwrap();
    assert_eq!(ir_ty.functions.len(), 1);
}
