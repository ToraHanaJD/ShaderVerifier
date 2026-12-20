use std::time::{Duration, Instant};
use sv_ir::*;
use sv_passes::*;
use sv_smt::*;
use sv_spirv_frontend::{
    lower_spirv_to_core_ir, SourceMapResolver, SpirvLowerOptions, SpirvModuleView,
};

#[path = "support/dispatch.rs"]
mod dispatch;

fn z3_dispatcher() -> dispatch::ControlDispatcher {
    dispatch::ControlDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        timeout_ms: 15_000,
        smt_out_dir: std::env::var_os("SV_SCALABILITY_EXPORT_DIR").map(Into::into),
        ..Default::default()
    })
}

fn agg_verdict(obs: &[ObligationReceipt]) -> Verdict {
    Verdict::combine(
        &obs.iter()
            .map(ObligationReceipt::verdict)
            .collect::<Vec<_>>(),
    )
}

fn flags_all() -> EngineFeatureFlags {
    EngineFeatureFlags {
        enable_sep_heap: true,
        enable_symmetry: true,
        enable_barrier_perm: true,
        enable_k_induction: true,
        ..Default::default()
    }
}

fn u32_ty() -> IrType {
    IrType::Int {
        width: 32,
        signed: false,
    }
}

fn i32_ty() -> IrType {
    IrType::Int {
        width: 32,
        signed: true,
    }
}

fn f32_ty() -> IrType {
    IrType::Float { width: 32 }
}

fn vec3_u32_ty() -> IrType {
    IrType::Vector {
        elem: Box::new(u32_ty()),
        len: 3,
    }
}

fn vec3_i32_ty() -> IrType {
    IrType::Vector {
        elem: Box::new(i32_ty()),
        len: 3,
    }
}

fn make_compute_ir(
    unit_id: &str,
    local_size: [u32; 3],
    resources: Vec<ResourceDecl>,
    shared_memory: Vec<SharedMemoryDecl>,
    blocks: Vec<IrBlock>,
) -> CoreSsaIr {
    let ir = CoreSsaIr {
        frontier: None,
        schema_version: CORE_SSA_IR_SCHEMA_VERSION.to_string(),
        producer: ProducerInfo {
            name: "scalability_and_precision".to_string(),
            version: "0.1.0".to_string(),
            frontend_sha256: "0".repeat(64),
            artifact_sha256: "0".repeat(64),
        },
        unit_id: unit_id.to_string(),
        execution_model: ExecutionModel {
            stage: ShaderStage::Cs,
            entry_point: "main".to_string(),
            local_size: Some(local_size),
            wave_size: None,
            fp_model: FpModel::default(),
        },
        resources,
        shared_memory,
        provenance_table: vec![],
        functions: vec![IrFunction {
            id: "main".to_string(),
            name: "main".to_string(),
            is_entry: true,
            params: vec![],
            return_type: IrType::Void,
            blocks,
        }],
    };
    validate_core_ir(&ir).expect("test CoreSsaIr must pass SSA & schema validation");
    ir
}

fn shared_u32(id: &str, len: u64) -> SharedMemoryDecl {
    SharedMemoryDecl {
        id: id.to_string(),
        name: id.to_string(),
        elem_type: u32_ty(),
        element_count: Some(len),
        byte_size: Some(len * 4),
        alignment: Some(4),
        provenance_id: None,
    }
}

fn unbounded_uav_f32(id: &str, binding: u32) -> ResourceDecl {
    ResourceDecl {
        reflected_name: None,
        id: id.to_string(),
        name: id.to_string(),
        kind: ResourceKind::StructuredBufferUav,
        set_or_space: 0,
        binding_or_slot: binding,
        ty: IrType::Array {
            elem: Box::new(f32_ty()),
            len: None,
            stride: Some(4),
        },
        byte_size: None,
        element_count: None,
        stride_bytes: Some(4),
        readable: true,
        writable: true,
        missing_layout_decorations: vec![],
        provenance_id: None,
    }
}

fn ubo_u32(id: &str, binding: u32) -> ResourceDecl {
    ResourceDecl {
        reflected_name: None,
        id: id.to_string(),
        name: id.to_string(),
        kind: ResourceKind::UniformBuffer,
        set_or_space: 0,
        binding_or_slot: binding,
        ty: IrType::Array {
            elem: Box::new(u32_ty()),
            len: Some(16),
            stride: Some(4),
        },
        byte_size: Some(64),
        element_count: Some(16),
        stride_bytes: Some(4),
        readable: true,
        writable: false,
        missing_layout_decorations: vec![],
        provenance_id: None,
    }
}

fn inst(result: Option<&str>, ty: Option<IrType>, op: IrOp) -> IrInst {
    IrInst {
        result: result.map(str::to_string),
        ty,
        op,
        fp_flags: None,
        provenance_id: None,
    }
}

fn wg_barrier() -> IrInst {
    inst(
        None,
        None,
        IrOp::ControlBarrier {
            exec_scope: "Workgroup".into(),
            mem_scope: "Workgroup".into(),
            semantics: 0x108,
        },
    )
}

fn blk(
    id: &str,
    phis: Vec<PhiNode>,
    structured_control: Option<StructuredControl>,
    instructions: Vec<IrInst>,
    terminator: IrTerminator,
) -> IrBlock {
    IrBlock {
        id: id.to_string(),
        phis,
        structured_control,
        instructions,
        terminator,
    }
}

// 1. Bitcast vector lane preservation: eliminates GaussianBlurV false positive while still
// catching a genuine cross-lane collision on `tid.x` for a `[1, 16, 1]` workgroup.
#[test]
fn bitcast_preserves_vector_lanes_for_safe_blur_and_catches_real_race() {
    let disp = z3_dispatcher();
    let make_blur = |unit_id: &str, lane_idx: u32| {
        make_compute_ir(
            unit_id,
            [1, 16, 1],
            vec![],
            vec![shared_u32("s_cache", 16)],
            vec![blk(
                "bb_entry",
                vec![],
                None,
                vec![
                    inst(
                        Some("tid_u3"),
                        Some(vec3_u32_ty()),
                        IrOp::ReadBuiltin {
                            builtin: BuiltinKind::LocalInvocationId,
                            component: None,
                        },
                    ),
                    inst(
                        Some("tid_i3"),
                        Some(vec3_i32_ty()),
                        IrOp::Bitcast {
                            src: ValueRef::ssa("tid_u3"),
                        },
                    ),
                    inst(
                        Some("idx"),
                        Some(i32_ty()),
                        IrOp::CompositeExtract {
                            composite: ValueRef::ssa("tid_i3"),
                            indices: vec![lane_idx],
                        },
                    ),
                    inst(
                        None,
                        None,
                        IrOp::StoreShared {
                            shared_id: "s_cache".into(),
                            index: ValueRef::ssa("idx"),
                            member_indices: vec![],
                            value: ValueRef::const_u32(7),
                        },
                    ),
                ],
                IrTerminator::Return { value: None },
            )],
        )
    };

    // Positive control: `tid.y` (lane 1) on `[1, 16, 1]` is injective -> PROVEN.
    let ir_safe = make_blur("bitcast_vec3_blur_v_safe", 1);
    let out_safe =
        run_pass3_core_ir_with_options(&ir_safe, None, None, &disp, flags_all()).unwrap();
    assert_eq!(
        agg_verdict(&out_safe.obligations),
        Verdict::Proven,
        "expected PROVEN when bitcast preserves vec3 lane 1 (tid.y)"
    );

    // Negative control: `tid.x` (lane 0) on `[1, 16, 1]` is always 0 -> all 16 threads collide -> VIOLATION.
    let ir_race = make_blur("bitcast_vec3_blur_v_race", 0);
    let out_race =
        run_pass3_core_ir_with_options(&ir_race, None, None, &disp, flags_all()).unwrap();
    assert_eq!(
        agg_verdict(&out_race.obligations),
        Verdict::Violation,
        "expected VIOLATION when all 16 Y-threads write shared[tid.x]"
    );
}

// 2. Loop-control PHI filtering for dynamic barriers: proves HZB-like 1-mip loop with a
// thread-private accumulator PHI, while catching real missing-barrier race at mip=2 and
// cross-iteration barrier skew.
#[test]
fn loop_control_phi_filter_proves_hzb_1mip_and_catches_missing_barrier_2mip() {
    let disp = z3_dispatcher();
    let make_hzb_loop = |unit_id: &str, mip_limit: u32, barrier_on_tid_skew: bool| {
        make_compute_ir(
            unit_id,
            [8, 1, 1],
            vec![],
            vec![shared_u32("s_min", 8)],
            vec![
                blk(
                    "bb_entry",
                    vec![],
                    None,
                    vec![
                        inst(
                            Some("tid_v"),
                            Some(vec3_u32_ty()),
                            IrOp::ReadBuiltin {
                                builtin: BuiltinKind::LocalInvocationId,
                                component: None,
                            },
                        ),
                        inst(
                            Some("tid_x"),
                            Some(u32_ty()),
                            IrOp::CompositeExtract {
                                composite: ValueRef::ssa("tid_v"),
                                indices: vec![0],
                            },
                        ),
                        inst(
                            Some("peer"),
                            Some(u32_ty()),
                            IrOp::BitXor {
                                lhs: ValueRef::ssa("tid_x"),
                                rhs: ValueRef::const_u32(1),
                            },
                        ),
                    ],
                    IrTerminator::Branch {
                        target: "bb_hdr".into(),
                    },
                ),
                blk(
                    "bb_hdr",
                    vec![
                        PhiNode {
                            result: "mip".into(),
                            ty: u32_ty(),
                            incomings: vec![
                                PhiIncoming {
                                    block: "bb_entry".into(),
                                    value: ValueRef::const_u32(1),
                                },
                                PhiIncoming {
                                    block: "bb_cont".into(),
                                    value: ValueRef::ssa("mip_next"),
                                },
                            ],
                            provenance_id: None,
                        },
                        // Thread-private data accumulator (does NOT control loop exit or barrier!)
                        PhiNode {
                            result: "acc_z".into(),
                            ty: u32_ty(),
                            incomings: vec![
                                PhiIncoming {
                                    block: "bb_entry".into(),
                                    value: ValueRef::ssa("tid_x"),
                                },
                                PhiIncoming {
                                    block: "bb_cont".into(),
                                    value: ValueRef::ssa("acc_next"),
                                },
                            ],
                            provenance_id: None,
                        },
                    ],
                    Some(StructuredControl::LoopMerge {
                        merge_block: "bb_exit".into(),
                        continue_block: "bb_cont".into(),
                        max_unroll_hint: None,
                    }),
                    vec![inst(
                        Some("loop_cond"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::ULt,
                            lhs: ValueRef::ssa("mip"),
                            rhs: ValueRef::const_u32(mip_limit),
                        },
                    )],
                    IrTerminator::CondBranch {
                        cond: ValueRef::ssa("loop_cond"),
                        true_target: "bb_body".into(),
                        false_target: "bb_exit".into(),
                    },
                ),
                blk(
                    "bb_body",
                    vec![],
                    None,
                    vec![
                        inst(
                            None,
                            None,
                            IrOp::StoreShared {
                                shared_id: "s_min".into(),
                                index: ValueRef::ssa("tid_x"),
                                member_indices: vec![],
                                value: ValueRef::ssa("acc_z"),
                            },
                        ),
                        inst(
                            Some("bar_cond"),
                            Some(IrType::Bool),
                            if barrier_on_tid_skew {
                                IrOp::ICmp {
                                    pred: CmpPred::ULt,
                                    lhs: ValueRef::ssa("tid_x"),
                                    rhs: ValueRef::ssa("mip"),
                                }
                            } else {
                                IrOp::ICmp {
                                    pred: CmpPred::Eq,
                                    lhs: ValueRef::ssa("mip"),
                                    rhs: ValueRef::const_u32(1),
                                }
                            },
                        ),
                    ],
                    IrTerminator::CondBranch {
                        cond: ValueRef::ssa("bar_cond"),
                        true_target: "bb_bar".into(),
                        false_target: "bb_after_bar".into(),
                    },
                ),
                blk(
                    "bb_bar",
                    vec![],
                    None,
                    vec![wg_barrier()],
                    IrTerminator::Branch {
                        target: "bb_after_bar".into(),
                    },
                ),
                blk(
                    "bb_after_bar",
                    vec![],
                    None,
                    vec![inst(
                        Some("peer_v"),
                        Some(u32_ty()),
                        IrOp::LoadShared {
                            shared_id: "s_min".into(),
                            index: ValueRef::ssa("peer"),
                            member_indices: vec![],
                        },
                    )],
                    IrTerminator::Branch {
                        target: "bb_cont".into(),
                    },
                ),
                blk(
                    "bb_cont",
                    vec![],
                    None,
                    vec![
                        inst(
                            Some("acc_next"),
                            Some(u32_ty()),
                            IrOp::IAdd {
                                lhs: ValueRef::ssa("acc_z"),
                                rhs: ValueRef::ssa("peer_v"),
                            },
                        ),
                        inst(
                            Some("mip_next"),
                            Some(u32_ty()),
                            IrOp::IAdd {
                                lhs: ValueRef::ssa("mip"),
                                rhs: ValueRef::const_u32(1),
                            },
                        ),
                    ],
                    IrTerminator::Branch {
                        target: "bb_hdr".into(),
                    },
                ),
                blk(
                    "bb_exit",
                    vec![],
                    None,
                    vec![],
                    IrTerminator::Return { value: None },
                ),
            ],
        )
    };

    // Positive control: mipLimit=2 executes mip=1 with barrier for ALL threads, despite divergent acc_z phi.
    let ir_1mip = make_hzb_loop("hzb_1mip_safe", 2, false);
    let out_1mip =
        run_pass3_core_ir_with_options(&ir_1mip, None, None, &disp, flags_all()).unwrap();
    assert_eq!(
        agg_verdict(&out_1mip.obligations),
        Verdict::Proven,
        "1-mip HZB loop with thread-private accumulator phi must be PROVEN"
    );

    // Negative control 1: mipLimit=3 skips barrier on mip=2 -> real workgroup race -> VIOLATION.
    let ir_2mip = make_hzb_loop("hzb_2mip_missing_barrier", 3, false);
    let out_2mip =
        run_pass3_core_ir_with_options(&ir_2mip, None, None, &disp, flags_all()).unwrap();
    assert_eq!(
        agg_verdict(&out_2mip.obligations),
        Verdict::Violation,
        "2-mip HZB loop missing barrier on mip=2 must report VIOLATION"
    );

    // Negative control 2: divergent barrier condition `tid_x < mip` -> MUST report VIOLATION.
    let ir_skew = make_hzb_loop("hzb_divergent_barrier", 3, true);
    let out_skew =
        run_pass3_core_ir_with_options(&ir_skew, None, None, &disp, flags_all()).unwrap();
    assert_eq!(
        agg_verdict(&out_skew.obligations),
        Verdict::Violation,
        "divergent barrier inside loop must report VIOLATION"
    );
}

// 3. End-to-end SPIR-V 2D groupshared array `[4][4]` per-dimension OOB guard + exact local
// dynamic array load/store verified through Pass 3 SMT.
#[test]
fn spirv_2d_shared_oob_and_local_dynamic_array_end_to_end_smt() {
    use rspirv::{binary::Assemble, dr::Builder, dr::Operand, spirv::*};
    let disp = z3_dispatcher();

    let build_2d_shared_spv = |oob_col: bool| -> Vec<u8> {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);

        let u32_t = b.type_int(32, 0);
        let vec3_u = b.type_vector(u32_t, 3);
        let ptr_in_v3 = b.type_pointer(None, StorageClass::Input, vec3_u);
        let tid_var = b.variable(ptr_in_v3, None, StorageClass::Input, None);
        b.decorate(
            tid_var,
            Decoration::BuiltIn,
            [Operand::BuiltIn(BuiltIn::LocalInvocationId)],
        );

        let c0 = b.constant_bit32(u32_t, 0);
        let c1 = b.constant_bit32(u32_t, 1);
        let c4 = b.constant_bit32(u32_t, 4);
        let row_t = b.type_array(u32_t, c4);
        let arr2d_t = b.type_array(row_t, c4);
        let ptr_wg_2d = b.type_pointer(None, StorageClass::Workgroup, arr2d_t);
        let ptr_wg_u = b.type_pointer(None, StorageClass::Workgroup, u32_t);
        let shared = b.variable(ptr_wg_2d, None, StorageClass::Workgroup, None);

        let void = b.type_void();
        let sig = b.type_function(void, []);
        let fun = b
            .begin_function(void, None, FunctionControl::NONE, sig)
            .unwrap();
        b.begin_block(None).unwrap();
        let tid = b.load(vec3_u, None, tid_var, None, []).unwrap();
        let tx = b.composite_extract(u32_t, None, tid, [0]).unwrap();
        let ty = b.composite_extract(u32_t, None, tid, [1]).unwrap();
        let (row, col) = if oob_col {
            // Access shared[0][tx + 1] with tx in 0..4 => col=4 overflows dim 1 even though flat 4 < 16!
            let col_oob = b.i_add(u32_t, None, tx, c1).unwrap();
            (c0, col_oob)
        } else {
            (tx, ty)
        };
        let cell = b.access_chain(ptr_wg_u, None, shared, [row, col]).unwrap();
        b.store(cell, c1, None, []).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(ExecutionModel::GLCompute, fun, "main", [tid_var]);
        if oob_col {
            b.execution_mode(fun, ExecutionMode::LocalSize, [4, 1, 1]);
        } else {
            b.execution_mode(fun, ExecutionMode::LocalSize, [4, 4, 1]);
        }
        b.module()
            .assemble()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect()
    };

    // Positive control: shared[tx][ty] on [4,4,1] -> PROVEN (both OOB and Race!)
    let spv_ok = build_2d_shared_spv(false);
    let view_ok = SpirvModuleView::from_bytes(&spv_ok).unwrap();
    let ir_ok = lower_spirv_to_core_ir(
        &view_ok,
        &SourceMapResolver::empty(view_ok.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: "shared_2d_safe".into(),
            entry_name: Some("main".into()),
            fp_mode_override: None,
        },
    )
    .unwrap();
    let out_ok = run_pass3_core_ir_with_options(&ir_ok, None, None, &disp, flags_all()).unwrap();
    assert_eq!(agg_verdict(&out_ok.obligations), Verdict::Proven);

    // Negative control: shared[0][tx + 1] overflows dim 1 (col=4 >= 4) -> MUST be VIOLATION!
    let spv_oob = build_2d_shared_spv(true);
    let view_oob = SpirvModuleView::from_bytes(&spv_oob).unwrap();
    let ir_oob = lower_spirv_to_core_ir(
        &view_oob,
        &SourceMapResolver::empty(view_oob.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: "shared_2d_dim1_oob".into(),
            entry_name: Some("main".into()),
            fp_mode_override: None,
        },
    )
    .unwrap();
    let out_oob = run_pass3_core_ir_with_options(&ir_oob, None, None, &disp, flags_all()).unwrap();
    assert_eq!(
        agg_verdict(&out_oob.obligations),
        Verdict::Violation,
        "2D groupshared dim-1 overflow [0][4] must not silently alias [1][0]"
    );

    // Local dynamic array exact semantics: store [1,1,1,last_val] into local[4], divide 10 / local[tid.x]
    let build_local_dyn_spv = |lane3_val: u32| -> Vec<u8> {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);

        let u32_t = b.type_int(32, 0);
        let vec3_u = b.type_vector(u32_t, 3);
        let ptr_in_v3 = b.type_pointer(None, StorageClass::Input, vec3_u);
        let tid_var = b.variable(ptr_in_v3, None, StorageClass::Input, None);
        b.decorate(
            tid_var,
            Decoration::BuiltIn,
            [Operand::BuiltIn(BuiltIn::LocalInvocationId)],
        );

        let c0 = b.constant_bit32(u32_t, 0);
        let c1 = b.constant_bit32(u32_t, 1);
        let c2 = b.constant_bit32(u32_t, 2);
        let c3 = b.constant_bit32(u32_t, 3);
        let c4 = b.constant_bit32(u32_t, 4);
        let c10 = b.constant_bit32(u32_t, 10);
        let c_last = b.constant_bit32(u32_t, lane3_val);

        let arr4 = b.type_array(u32_t, c4);
        let ptr_fn_arr = b.type_pointer(None, StorageClass::Function, arr4);
        let ptr_fn_u = b.type_pointer(None, StorageClass::Function, u32_t);

        let void = b.type_void();
        let sig = b.type_function(void, []);
        let fun = b
            .begin_function(void, None, FunctionControl::NONE, sig)
            .unwrap();
        b.begin_block(None).unwrap();
        let local = b.variable(ptr_fn_arr, None, StorageClass::Function, None);
        for (idx_c, val_c) in [(c0, c1), (c1, c1), (c2, c1), (c3, c_last)] {
            let p = b.access_chain(ptr_fn_u, None, local, [idx_c]).unwrap();
            b.store(p, val_c, None, []).unwrap();
        }
        let tid = b.load(vec3_u, None, tid_var, None, []).unwrap();
        let tx = b.composite_extract(u32_t, None, tid, [0]).unwrap();
        let dyn_p = b.access_chain(ptr_fn_u, None, local, [tx]).unwrap();
        let denom = b.load(u32_t, None, dyn_p, None, []).unwrap();
        let _q = b.u_div(u32_t, None, c10, denom).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(ExecutionModel::GLCompute, fun, "main", [tid_var]);
        b.execution_mode(fun, ExecutionMode::LocalSize, [4, 1, 1]);
        b.module()
            .assemble()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect()
    };

    let spv_loc_ok = build_local_dyn_spv(1);
    let view_loc_ok = SpirvModuleView::from_bytes(&spv_loc_ok).unwrap();
    let ir_loc_ok = lower_spirv_to_core_ir(
        &view_loc_ok,
        &SourceMapResolver::empty(view_loc_ok.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: "local_dyn_div_safe".into(),
            entry_name: Some("main".into()),
            fp_mode_override: None,
        },
    )
    .unwrap();
    let out_loc_ok =
        run_pass3_core_ir_with_options(&ir_loc_ok, None, None, &disp, flags_all()).unwrap();
    assert_eq!(agg_verdict(&out_loc_ok.obligations), Verdict::Proven);

    let spv_loc_zero = build_local_dyn_spv(0);
    let view_loc_zero = SpirvModuleView::from_bytes(&spv_loc_zero).unwrap();
    let ir_loc_zero = lower_spirv_to_core_ir(
        &view_loc_zero,
        &SourceMapResolver::empty(view_loc_zero.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: "local_dyn_div_zero".into(),
            entry_name: Some("main".into()),
            fp_mode_override: None,
        },
    )
    .unwrap();
    let out_loc_zero =
        run_pass3_core_ir_with_options(&ir_loc_zero, None, None, &disp, flags_all()).unwrap();
    assert_eq!(agg_verdict(&out_loc_zero.obligations), Verdict::Violation);
}

// 4. SmtDag hard node budget fails closed to UNKNOWN (never panics, never PROVEN).
#[test]
fn smt_dag_node_budget_exhaustion_fails_closed() {
    let mut dag = SmtDag::with_max_nodes(24);
    let mut cur = dag.declare_const("x", SmtSort::Bv(32));
    let one = dag.lit_bv(1, 32);
    for _ in 0..40 {
        let expr = format!("(bvadd {} {})", dag.name(cur), dag.name(one));
        cur = dag.define("step", SmtSort::Bv(32), expr, vec![cur, one]);
    }
    assert!(dag.is_budget_exhausted());
    let sliced = dag.collect_slice(&[cur]);
    assert!(
        sliced
            .opaque_refs
            .iter()
            .any(|o| o.op_name == "dag_node_budget"),
        "exhausted DAG slice must record dag_node_budget opaque ref"
    );

    // Also verify CoreIrSymExec halts early and records incomplete_control when DAG budget is hit.
    let mut insts = Vec::new();
    let mut prev = ValueRef::const_u32(1);
    for i in 0..30 {
        let name = format!("v{i}");
        insts.push(inst(
            Some(&name),
            Some(u32_ty()),
            IrOp::IAdd {
                lhs: prev,
                rhs: ValueRef::const_u32(1),
            },
        ));
        prev = ValueRef::ssa(&name);
    }
    let ir = make_compute_ir(
        "dag_budget_halt",
        [4, 1, 1],
        vec![],
        vec![],
        vec![blk(
            "bb_entry",
            vec![],
            None,
            insts,
            IrTerminator::Return { value: None },
        )],
    );
    let mut small_dag = SmtDag::with_max_nodes(16);
    let tr = CoreIrSymExec::execute_entry_with_slice(
        &ir,
        &mut small_dag,
        "single",
        "",
        16,
        true,
        true,
        true,
        SymExecSliceTarget::Full,
    );
    assert!(tr.budget_exhausted);
    assert!(tr
        .incomplete_control
        .iter()
        .any(|o| o.op_name == "dag_node_budget"));
}

// 5. COI static backward slicing cuts dead ALU & dead counted loops dramatically while
// preserving every real VIOLATION and every non-ImageWrite opaque in pass3.safety.clean.
#[test]
fn coi_backward_slicing_cuts_dead_work_and_preserves_violations_and_opaques() {
    let disp = z3_dispatcher();

    // Build shader with 60 dead FP instructions feeding an unbounded UAV + 1 real FDiv check.
    let build_shader = |div_zero: bool| {
        let mut insts = vec![inst(
            Some("tid_v"),
            Some(vec3_u32_ty()),
            IrOp::ReadBuiltin {
                builtin: BuiltinKind::LocalInvocationId,
                component: None,
            },
        )];
        insts.push(inst(
            Some("tid_x"),
            Some(u32_ty()),
            IrOp::CompositeExtract {
                composite: ValueRef::ssa("tid_v"),
                indices: vec![0],
            },
        ));
        let mut dead = ValueRef::const_f32(1.25);
        for i in 0..60 {
            let nm = format!("dead_{i}");
            insts.push(inst(
                Some(&nm),
                Some(f32_ty()),
                IrOp::FMul {
                    lhs: dead,
                    rhs: ValueRef::const_f32(1.01),
                },
            ));
            dead = ValueRef::ssa(&nm);
        }
        insts.push(inst(
            None,
            None,
            IrOp::StoreResource {
                resource_id: "out_uav".into(),
                index: ValueRef::ssa("tid_x"),
                component: None,
                value: dead,
                write_mask: 0x1,
            },
        ));
        insts.push(inst(
            Some("q"),
            Some(f32_ty()),
            IrOp::FDiv {
                lhs: ValueRef::const_f32(1.0),
                rhs: ValueRef::const_f32(if div_zero { 0.0 } else { 2.0 }),
            },
        ));
        make_compute_ir(
            if div_zero {
                "coi_dead_alu_div_zero"
            } else {
                "coi_dead_alu_safe"
            },
            [8, 1, 1],
            vec![unbounded_uav_f32("out_uav", 0)],
            vec![],
            vec![blk(
                "bb_entry",
                vec![],
                None,
                insts,
                IrTerminator::Return { value: None },
            )],
        )
    };

    let ir_safe = build_shader(false);
    let mut dag_full = SmtDag::new();
    let tr_full = CoreIrSymExec::execute_entry_with_slice(
        &ir_safe,
        &mut dag_full,
        "full",
        "",
        16,
        true,
        true,
        true,
        SymExecSliceTarget::Full,
    );
    let mut dag_p3 = SmtDag::new();
    let tr_p3 = CoreIrSymExec::execute_entry_with_slice(
        &ir_safe,
        &mut dag_p3,
        "p3",
        "",
        16,
        true,
        true,
        true,
        SymExecSliceTarget::Pass3Safety,
    );
    let mut dag_p2 = SmtDag::new();
    let tr_p2 = CoreIrSymExec::execute_entry_with_slice(
        &ir_safe,
        &mut dag_p2,
        "p2",
        "",
        16,
        true,
        true,
        true,
        SymExecSliceTarget::Pass2Uniformity,
    );
    assert_eq!(tr_full.sliced_insts_skipped, 0);
    assert!(
        tr_p3.sliced_insts_skipped >= 60,
        "COI Pass3Safety should skip >=60 dead ALU insts, got {}",
        tr_p3.sliced_insts_skipped
    );
    assert!(
        dag_p3.len() * 3 < dag_full.len(),
        "COI Pass3Safety DAG ({}) must be <1/3 of Full DAG ({})",
        dag_p3.len(),
        dag_full.len()
    );
    assert!(
        tr_p2.sliced_insts_skipped > tr_p3.sliced_insts_skipped,
        "COI Pass2Uniformity should skip even the FDiv when no uniformity sites exist"
    );

    // Pass 3 end-to-end: safe -> PROVEN, div_zero -> VIOLATION
    let out_safe =
        run_pass3_core_ir_with_options(&ir_safe, None, None, &disp, flags_all()).unwrap();
    assert_eq!(agg_verdict(&out_safe.obligations), Verdict::Proven);

    let ir_bad = build_shader(true);
    let out_bad = run_pass3_core_ir_with_options(&ir_bad, None, None, &disp, flags_all()).unwrap();
    assert_eq!(
        agg_verdict(&out_bad.obligations),
        Verdict::Violation,
        "COI slicing must NEVER drop a real FDiv-by-zero VIOLATION"
    );

    // Negative control: unmodeled pure Opaque in a shader with no div/shared MUST keep pass3.safety.clean UNKNOWN,
    // while hardware-safe spirv.ImageWrite (`storage_image_write`) cleanly proves PROVEN!
    let ir_opaque = make_compute_ir(
        "coi_preserves_unmodeled_opaque",
        [4, 1, 1],
        vec![],
        vec![],
        vec![blk(
            "bb_entry",
            vec![],
            None,
            vec![inst(
                Some("unk"),
                Some(f32_ty()),
                IrOp::Opaque {
                    op_name: "spirv.UnknownIntrinsic".into(),
                    operands: vec![],
                    has_side_effects: false,
                    reason: "unmodeled_test_op".into(),
                },
            )],
            IrTerminator::Return { value: None },
        )],
    );
    let out_op =
        run_pass3_core_ir_with_options(&ir_opaque, None, None, &disp, flags_all()).unwrap();
    assert_eq!(
        agg_verdict(&out_op.obligations),
        Verdict::Unknown,
        "COI Pass3Safety must preserve non-ImageWrite Opaque for pass3.safety.clean"
    );

    let ir_imgw = make_compute_ir(
        "coi_allows_hw_safe_image_write",
        [4, 1, 1],
        vec![],
        vec![],
        vec![blk(
            "bb_entry",
            vec![],
            None,
            vec![inst(
                None,
                None,
                IrOp::Opaque {
                    op_name: "spirv.ImageWrite".into(),
                    operands: vec![ValueRef::const_u32(0)],
                    has_side_effects: true,
                    reason: "storage_image_write".into(),
                },
            )],
            IrTerminator::Return { value: None },
        )],
    );
    let out_imgw =
        run_pass3_core_ir_with_options(&ir_imgw, None, None, &disp, flags_all()).unwrap();
    assert_eq!(
        agg_verdict(&out_imgw.obligations),
        Verdict::Proven,
        "hardware bounds-checked spirv.ImageWrite alone should not cause UNKNOWN in Pass 3"
    );
}

// 6. Automatic sound havoc for 3-level nested non-counted loops prevents exponential blowup,
// finishes in milliseconds with bounded DAG, and fails closed to UNKNOWN (never false PROVEN
// or false VIOLATION). Also ensures nested loops with shared/barrier emit incomplete_control.
#[test]
fn nested_non_counted_loop_auto_havoc_bounds_dag_and_fails_closed() {
    let disp = z3_dispatcher();
    let build_3level_nested = |unit_id: &str, with_shared_write: bool| {
        let mut inner_body_insts = vec![inst(
            Some("k_next"),
            Some(u32_ty()),
            IrOp::IAdd {
                lhs: ValueRef::ssa("k"),
                rhs: ValueRef::const_u32(1),
            },
        )];
        if with_shared_write {
            inner_body_insts.push(inst(
                None,
                None,
                IrOp::StoreShared {
                    shared_id: "s_buf".into(),
                    index: ValueRef::const_u32(0),
                    member_indices: vec![],
                    value: ValueRef::ssa("k"),
                },
            ));
        }
        make_compute_ir(
            unit_id,
            [4, 1, 1],
            vec![ubo_u32("params", 0)],
            if with_shared_write {
                vec![shared_u32("s_buf", 8)]
            } else {
                vec![]
            },
            vec![
                blk(
                    "bb_entry",
                    vec![],
                    None,
                    vec![inst(
                        Some("dyn_n"),
                        Some(u32_ty()),
                        IrOp::LoadResource {
                            resource_id: "params".into(),
                            index: ValueRef::const_u32(0),
                            component: None,
                            bounds_checked: false,
                        },
                    )],
                    IrTerminator::Branch {
                        target: "bb_o_hdr".into(),
                    },
                ),
                // Outer loop (depth 0, dynamic bound dyn_n)
                blk(
                    "bb_o_hdr",
                    vec![PhiNode {
                        result: "o".into(),
                        ty: u32_ty(),
                        incomings: vec![
                            PhiIncoming {
                                block: "bb_entry".into(),
                                value: ValueRef::const_u32(0),
                            },
                            PhiIncoming {
                                block: "bb_o_cont".into(),
                                value: ValueRef::ssa("o_next"),
                            },
                        ],
                        provenance_id: None,
                    }],
                    Some(StructuredControl::LoopMerge {
                        merge_block: "bb_exit".into(),
                        continue_block: "bb_o_cont".into(),
                        max_unroll_hint: None,
                    }),
                    vec![inst(
                        Some("o_cond"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::ULt,
                            lhs: ValueRef::ssa("o"),
                            rhs: ValueRef::ssa("dyn_n"),
                        },
                    )],
                    IrTerminator::CondBranch {
                        cond: ValueRef::ssa("o_cond"),
                        true_target: "bb_m_hdr".into(),
                        false_target: "bb_exit".into(),
                    },
                ),
                // Middle loop (depth 1, dynamic bound dyn_n)
                blk(
                    "bb_m_hdr",
                    vec![PhiNode {
                        result: "m".into(),
                        ty: u32_ty(),
                        incomings: vec![
                            PhiIncoming {
                                block: "bb_o_hdr".into(),
                                value: ValueRef::const_u32(0),
                            },
                            PhiIncoming {
                                block: "bb_m_cont".into(),
                                value: ValueRef::ssa("m_next"),
                            },
                        ],
                        provenance_id: None,
                    }],
                    Some(StructuredControl::LoopMerge {
                        merge_block: "bb_o_cont".into(),
                        continue_block: "bb_m_cont".into(),
                        max_unroll_hint: None,
                    }),
                    vec![inst(
                        Some("m_cond"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::ULt,
                            lhs: ValueRef::ssa("m"),
                            rhs: ValueRef::ssa("dyn_n"),
                        },
                    )],
                    IrTerminator::CondBranch {
                        cond: ValueRef::ssa("m_cond"),
                        true_target: "bb_k_hdr".into(),
                        false_target: "bb_o_cont".into(),
                    },
                ),
                // Innermost loop (depth 2, dynamic bound dyn_n — triggers automatic havoc!)
                blk(
                    "bb_k_hdr",
                    vec![PhiNode {
                        result: "k".into(),
                        ty: u32_ty(),
                        incomings: vec![
                            PhiIncoming {
                                block: "bb_m_hdr".into(),
                                value: ValueRef::const_u32(0),
                            },
                            PhiIncoming {
                                block: "bb_k_body".into(),
                                value: ValueRef::ssa("k_next"),
                            },
                        ],
                        provenance_id: None,
                    }],
                    Some(StructuredControl::LoopMerge {
                        merge_block: "bb_m_cont".into(),
                        continue_block: "bb_k_body".into(),
                        max_unroll_hint: None,
                    }),
                    vec![inst(
                        Some("k_cond"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::ULt,
                            lhs: ValueRef::ssa("k"),
                            rhs: ValueRef::ssa("dyn_n"),
                        },
                    )],
                    IrTerminator::CondBranch {
                        cond: ValueRef::ssa("k_cond"),
                        true_target: "bb_k_body".into(),
                        false_target: "bb_m_cont".into(),
                    },
                ),
                blk(
                    "bb_k_body",
                    vec![],
                    None,
                    inner_body_insts,
                    IrTerminator::Branch {
                        target: "bb_k_hdr".into(),
                    },
                ),
                blk(
                    "bb_m_cont",
                    vec![],
                    None,
                    vec![inst(
                        Some("m_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("m"),
                            rhs: ValueRef::const_u32(1),
                        },
                    )],
                    IrTerminator::Branch {
                        target: "bb_m_hdr".into(),
                    },
                ),
                blk(
                    "bb_o_cont",
                    vec![],
                    None,
                    vec![inst(
                        Some("o_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("o"),
                            rhs: ValueRef::const_u32(1),
                        },
                    )],
                    IrTerminator::Branch {
                        target: "bb_o_hdr".into(),
                    },
                ),
                blk(
                    "bb_exit",
                    vec![],
                    None,
                    vec![inst(
                        Some("post_div"),
                        Some(u32_ty()),
                        IrOp::UDiv {
                            lhs: ValueRef::const_u32(10),
                            rhs: ValueRef::ssa("o"),
                        },
                    )],
                    IrTerminator::Return { value: None },
                ),
            ],
        )
    };

    // Pure math 3-level nested loop: havoc keeps DAG tiny & execution fast, and post-loop div by `o` -> UNKNOWN.
    let ir_pure = build_3level_nested("nested_3level_havoc_pure", false);
    let t0 = Instant::now();
    let mut dag = SmtDag::new();
    let tr = CoreIrSymExec::execute_entry_with_slice(
        &ir_pure,
        &mut dag,
        "single",
        "",
        16,
        true,
        true,
        true,
        SymExecSliceTarget::Pass3Safety,
    );
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "3-level nested non-counted loop took too long: {elapsed:?}"
    );
    assert!(
        tr.havoc_loops_abstracted >= 1,
        "expected automatic loop havoc to fire on 3-level nested non-counted loop"
    );
    assert!(
        dag.len() < 2_000,
        "expected bounded DAG size under havoc, got {}",
        dag.len()
    );
    let out_pure =
        run_pass3_core_ir_with_options(&ir_pure, None, None, &disp, flags_all()).unwrap();
    assert_eq!(
        agg_verdict(&out_pure.obligations),
        Verdict::Unknown,
        "havoc'd non-counted loop must fail closed to UNKNOWN (never false PROVEN or VIOLATION)"
    );

    // Negative control: 3-level nested non-counted loop with shared memory write MUST fail closed via incomplete_control.
    let ir_shared = build_3level_nested("nested_3level_havoc_shared", true);
    let out_shared =
        run_pass3_core_ir_with_options(&ir_shared, None, None, &disp, flags_all()).unwrap();
    assert_eq!(agg_verdict(&out_shared.obligations), Verdict::Unknown);

    for terminator in [
        None,
        Some(IrTerminator::Kill),
        Some(IrTerminator::Return { value: None }),
    ] {
        let mut ir = ir_pure.clone();
        let body = ir.functions[0]
            .blocks
            .iter_mut()
            .find(|b| b.id == "bb_k_body")
            .unwrap();
        if let Some(terminator) = terminator {
            body.terminator = terminator;
        } else {
            body.instructions.push(inst(
                None,
                None,
                IrOp::Opaque {
                    op_name: "spirv.ImageWrite".into(),
                    reason: "storage_image_write".into(),
                    operands: vec![],
                    has_side_effects: true,
                },
            ));
        }
        let mut dag = SmtDag::new();
        let trace = CoreIrSymExec::execute_entry_with_slice(
            &ir,
            &mut dag,
            "single",
            "",
            16,
            true,
            true,
            true,
            SymExecSliceTarget::Pass3Safety,
        );
        assert!(!trace.incomplete_control.is_empty());
    }
}

// 7. Cooperative per-job deadline guard aborts both CoreIrSymExec and SolverDispatcher cleanly.
#[test]
fn job_deadline_guard_aborts_symexec_and_solver_cleanly() {
    let disp = z3_dispatcher();
    let ir = make_compute_ir(
        "deadline_test",
        [4, 1, 1],
        vec![],
        vec![],
        vec![blk(
            "bb_entry",
            vec![],
            None,
            vec![inst(
                Some("q"),
                Some(u32_ty()),
                IrOp::UDiv {
                    lhs: ValueRef::const_u32(10),
                    rhs: ValueRef::const_u32(2),
                },
            )],
            IrTerminator::Return { value: None },
        )],
    );

    let _guard = enter_job_deadline(Some(Duration::from_nanos(1)));
    std::thread::sleep(Duration::from_millis(2));
    assert!(job_deadline_expired());

    let mut dag = SmtDag::new();
    let tr = CoreIrSymExec::execute_entry_with_slice(
        &ir,
        &mut dag,
        "single",
        "",
        16,
        true,
        true,
        true,
        SymExecSliceTarget::Pass3Safety,
    );
    assert!(tr.budget_exhausted);
    assert!(tr
        .incomplete_control
        .iter()
        .any(|o| o.op_name == "job_deadline"));

    let q = SmtQuerySpec::new(
        "deadline_q",
        "pass3",
        "pass3.domain.udiv",
        "deadline_test",
        vec!["(declare-const a Bool)".into()],
        vec!["a".into()],
    );
    let out = disp.solve(&q).unwrap();
    assert_eq!(out.status, SolverStatus::Timeout);
    assert_eq!(out.execution_mode, "deadline_guard");
}

// 8. Select/Phi merging FP32 with Undef(Bv32) stays well-typed SMT-LIB2 (zero TOOL_ERROR),
// and 3D groupshared OpAtomicIAdd lowers with per-dimension OOB checking.
#[test]
fn select_undef_fp_sort_coercion_and_3d_shared_atomic_lower_cleanly() {
    use rspirv::{binary::Assemble, dr::Builder, dr::Operand, spirv::*};
    let disp = z3_dispatcher();

    // Case A: Select(cond, f32(2.0), Undef(u32)) used as FDiv divisor must emit well-typed SMT2 (VIOLATION, NOT TOOL_ERROR).
    let ir_sel = make_compute_ir(
        "select_fp_undef_bv32_coercion",
        [4, 1, 1],
        vec![ubo_u32("params", 0)],
        vec![],
        vec![blk(
            "bb_entry",
            vec![],
            None,
            vec![
                inst(
                    Some("flag"),
                    Some(u32_ty()),
                    IrOp::LoadResource {
                        resource_id: "params".into(),
                        index: ValueRef::const_u32(0),
                        component: None,
                        bounds_checked: false,
                    },
                ),
                inst(
                    Some("c"),
                    Some(IrType::Bool),
                    IrOp::ICmp {
                        pred: CmpPred::Ne,
                        lhs: ValueRef::ssa("flag"),
                        rhs: ValueRef::const_u32(0),
                    },
                ),
                inst(
                    Some("den"),
                    Some(f32_ty()),
                    IrOp::Select {
                        cond: ValueRef::ssa("c"),
                        true_val: ValueRef::const_f32(2.0),
                        false_val: ValueRef::Undef { ty: u32_ty() },
                    },
                ),
                inst(
                    Some("q"),
                    Some(f32_ty()),
                    IrOp::FDiv {
                        lhs: ValueRef::const_f32(1.0),
                        rhs: ValueRef::ssa("den"),
                    },
                ),
            ],
            IrTerminator::Return { value: None },
        )],
    );
    let out_sel = run_pass3_core_ir_with_options(&ir_sel, None, None, &disp, flags_all()).unwrap();
    assert_eq!(
        agg_verdict(&out_sel.obligations),
        Verdict::Violation,
        "well-typed bitcast coercion of Undef(Bv32) to Fp(32) must produce VIOLATION, never TOOL_ERROR"
    );

    // Case B: SPIR-V 3D groupshared uint[2][2][2] with OpAtomicIAdd on [tx][ty][tz]
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);

    let u32_t = b.type_int(32, 0);
    let vec3_u = b.type_vector(u32_t, 3);
    let ptr_in_v3 = b.type_pointer(None, StorageClass::Input, vec3_u);
    let tid_var = b.variable(ptr_in_v3, None, StorageClass::Input, None);
    b.decorate(
        tid_var,
        Decoration::BuiltIn,
        [Operand::BuiltIn(BuiltIn::LocalInvocationId)],
    );

    let c1 = b.constant_bit32(u32_t, 1);
    let c2 = b.constant_bit32(u32_t, 2);
    let scope_wg = b.constant_bit32(u32_t, 2);
    let sem_none = b.constant_bit32(u32_t, 0);
    let d2 = b.type_array(u32_t, c2);
    let d1 = b.type_array(d2, c2);
    let d0 = b.type_array(d1, c2);
    let ptr_wg_3d = b.type_pointer(None, StorageClass::Workgroup, d0);
    let ptr_wg_u = b.type_pointer(None, StorageClass::Workgroup, u32_t);
    let shared = b.variable(ptr_wg_3d, None, StorageClass::Workgroup, None);

    let void = b.type_void();
    let sig = b.type_function(void, []);
    let fun = b
        .begin_function(void, None, FunctionControl::NONE, sig)
        .unwrap();
    b.begin_block(None).unwrap();
    let tid = b.load(vec3_u, None, tid_var, None, []).unwrap();
    let tx = b.composite_extract(u32_t, None, tid, [0]).unwrap();
    let ty = b.composite_extract(u32_t, None, tid, [1]).unwrap();
    let tz = b.composite_extract(u32_t, None, tid, [2]).unwrap();
    let cell = b
        .access_chain(ptr_wg_u, None, shared, [tx, ty, tz])
        .unwrap();
    let _old = b
        .atomic_i_add(u32_t, None, cell, scope_wg, sem_none, c1)
        .unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, fun, "main", [tid_var]);
    b.execution_mode(fun, ExecutionMode::LocalSize, [2, 2, 2]);

    let bytes: Vec<u8> = b
        .module()
        .assemble()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let view = SpirvModuleView::from_bytes(&bytes).unwrap();
    let ir_3d = lower_spirv_to_core_ir(
        &view,
        &SourceMapResolver::empty(view.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: "shared_3d_atomic_safe".into(),
            entry_name: Some("main".into()),
            fp_mode_override: None,
        },
    )
    .unwrap();
    assert_eq!(ir_3d.shared_memory[0].element_count, Some(8));
    let out_3d = run_pass3_core_ir_with_options(&ir_3d, None, None, &disp, flags_all()).unwrap();
    assert_eq!(agg_verdict(&out_3d.obligations), Verdict::Proven);

    // Case C: COI Pass2Uniformity must keep finite non-simple-counted loop exit branches alive
    // (e.g. `for (i = tid.x; i < 16; i += 4) shared[i] = 0; barrier();`), proving PROVEN instead
    // of turning the dead loop into an infinite loop via `skip_branch_cond`.
    let ir_strided = make_compute_ir(
        "coi_pass2_finite_strided_loop_then_barrier",
        [4, 1, 1],
        vec![],
        vec![shared_u32("s_hist", 16)],
        vec![
            blk(
                "bb_entry",
                vec![],
                None,
                vec![inst(
                    Some("tid_x"),
                    Some(u32_ty()),
                    IrOp::ReadBuiltin {
                        builtin: BuiltinKind::LocalInvocationId,
                        component: Some(0),
                    },
                )],
                IrTerminator::Branch {
                    target: "bb_hdr".into(),
                },
            ),
            blk(
                "bb_hdr",
                vec![PhiNode {
                    result: "i".into(),
                    ty: u32_ty(),
                    incomings: vec![
                        PhiIncoming {
                            block: "bb_entry".into(),
                            value: ValueRef::ssa("tid_x"),
                        },
                        PhiIncoming {
                            block: "bb_body".into(),
                            value: ValueRef::ssa("i_next"),
                        },
                    ],
                    provenance_id: None,
                }],
                Some(StructuredControl::LoopMerge {
                    merge_block: "bb_exit".into(),
                    continue_block: "bb_body".into(),
                    max_unroll_hint: None,
                }),
                vec![inst(
                    Some("cond"),
                    Some(IrType::Bool),
                    IrOp::ICmp {
                        pred: CmpPred::ULt,
                        lhs: ValueRef::ssa("i"),
                        rhs: ValueRef::const_u32(16),
                    },
                )],
                IrTerminator::CondBranch {
                    cond: ValueRef::ssa("cond"),
                    true_target: "bb_body".into(),
                    false_target: "bb_exit".into(),
                },
            ),
            blk(
                "bb_body",
                vec![],
                None,
                vec![
                    inst(
                        None,
                        None,
                        IrOp::StoreShared {
                            shared_id: "s_hist".into(),
                            index: ValueRef::ssa("i"),
                            member_indices: vec![],
                            value: ValueRef::const_u32(0),
                        },
                    ),
                    inst(
                        Some("i_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("i"),
                            rhs: ValueRef::const_u32(4),
                        },
                    ),
                ],
                IrTerminator::Branch {
                    target: "bb_hdr".into(),
                },
            ),
            blk(
                "bb_exit",
                vec![],
                None,
                vec![wg_barrier()],
                IrTerminator::Return { value: None },
            ),
        ],
    );
    let (p2_obs, _, _, _) =
        run_pass2_core_ir_with_options(&ir_strided, None, &disp, flags_all()).unwrap();
    assert_eq!(
        agg_verdict(&p2_obs),
        Verdict::Proven,
        "Pass 2 COI must preserve strided finite loop exit condition so post-loop barrier proves PROVEN"
    );
}

#[path = "scalability_checks/semantics.rs"]
mod scalability_checks;
