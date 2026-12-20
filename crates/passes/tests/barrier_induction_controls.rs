use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use sv_ir::*;
use sv_passes::*;
use sv_smt::*;
use sv_spirv_frontend::{
    lower_spirv_to_core_ir, SourceMapResolver, SpirvLowerOptions, SpirvModuleView,
};

#[path = "support/dispatch.rs"]
mod dispatch;

fn z3_dispatcher(export_dir: Option<PathBuf>) -> dispatch::ControlDispatcher {
    dispatch::ControlDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        smt_out_dir: export_dir
            .or_else(|| std::env::var_os("SV_BARRIER_INDUCTION_EXPORT_DIR").map(Into::into)),
        timeout_ms: 15_000,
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

fn flags_off() -> EngineFeatureFlags {
    EngineFeatureFlags::default()
}

fn flags_c2() -> EngineFeatureFlags {
    EngineFeatureFlags {
        enable_barrier_perm: true,
        ..Default::default()
    }
}

fn flags_b() -> EngineFeatureFlags {
    EngineFeatureFlags {
        enable_k_induction: true,
        ..Default::default()
    }
}

fn flags_c2_b() -> EngineFeatureFlags {
    EngineFeatureFlags {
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
            name: "barrier_induction_controls".to_string(),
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
    validate_core_ir(&ir).expect("test CoreSsaIr must satisfy SSA and schema validation");
    ir
}

fn buf_u32(id: &str, binding: u32, len: u64) -> ResourceDecl {
    ResourceDecl {
        reflected_name: None,
        id: id.to_string(),
        name: id.to_string(),
        kind: ResourceKind::StructuredBufferUav,
        set_or_space: 0,
        binding_or_slot: binding,
        ty: IrType::Array {
            elem: Box::new(u32_ty()),
            len: Some(len),
            stride: Some(4),
        },
        byte_size: Some(len * 4),
        element_count: Some(len),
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
            semantics: 0x108, // WorkgroupMemory (0x100) | AcquireRelease (0x8)
        },
    )
}

fn mem_barrier_no_sync() -> IrInst {
    inst(
        None,
        None,
        IrOp::MemoryBarrier {
            mem_scope: "Workgroup".into(),
            semantics: 0x108,
        },
    )
}

fn blk(
    id: &str,
    phis: Vec<PhiNode>,
    sc: Option<StructuredControl>,
    instructions: Vec<IrInst>,
    terminator: IrTerminator,
) -> IrBlock {
    IrBlock {
        id: id.to_string(),
        phis,
        structured_control: sc,
        instructions,
        terminator,
    }
}

/// Build a 2-phase butterfly shader (`local_size = [64, 1, 1]`, `gsData[128]`):
/// Epoch 0: write `gsData[tid]` and `gsData[tid + 64]`
/// Barrier 0: GroupMemoryBarrierWithGroupSync
/// Epoch 1: read `gsData[tid]`, `gsData[tid ^ 1]`, `gsData[tid + 64]`, `gsData[(tid + 64) ^ 1]`
/// Barrier 1: GroupMemoryBarrierWithGroupSync
/// Epoch 2: write `gsData[tid]` and `gsData[tid + 64]`
fn make_butterfly_shader(unit_id: &str) -> CoreSsaIr {
    make_compute_ir(
        unit_id,
        [64, 1, 1],
        vec![buf_u32("out_buf", 0, 128)],
        vec![shared_u32("gsData", 128)],
        vec![blk(
            "bb_entry",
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
                    Some("tid_hi"),
                    Some(u32_ty()),
                    IrOp::IAdd {
                        lhs: ValueRef::ssa("tid"),
                        rhs: ValueRef::const_u32(64),
                    },
                ),
                inst(
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "gsData".into(),
                        index: ValueRef::ssa("tid"),
                        value: ValueRef::ssa("tid"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "gsData".into(),
                        index: ValueRef::ssa("tid_hi"),
                        value: ValueRef::ssa("tid_hi"),
                        member_indices: vec![],
                    },
                ),
                wg_barrier(),
                inst(
                    Some("tid_xor"),
                    Some(u32_ty()),
                    IrOp::BitXor {
                        lhs: ValueRef::ssa("tid"),
                        rhs: ValueRef::const_u32(1),
                    },
                ),
                inst(
                    Some("hi_xor"),
                    Some(u32_ty()),
                    IrOp::BitXor {
                        lhs: ValueRef::ssa("tid_hi"),
                        rhs: ValueRef::const_u32(1),
                    },
                ),
                inst(
                    Some("r0"),
                    Some(u32_ty()),
                    IrOp::LoadShared {
                        shared_id: "gsData".into(),
                        index: ValueRef::ssa("tid"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    Some("r1"),
                    Some(u32_ty()),
                    IrOp::LoadShared {
                        shared_id: "gsData".into(),
                        index: ValueRef::ssa("tid_xor"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    Some("r2"),
                    Some(u32_ty()),
                    IrOp::LoadShared {
                        shared_id: "gsData".into(),
                        index: ValueRef::ssa("tid_hi"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    Some("r3"),
                    Some(u32_ty()),
                    IrOp::LoadShared {
                        shared_id: "gsData".into(),
                        index: ValueRef::ssa("hi_xor"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    Some("s0"),
                    Some(u32_ty()),
                    IrOp::IAdd {
                        lhs: ValueRef::ssa("r0"),
                        rhs: ValueRef::ssa("r1"),
                    },
                ),
                inst(
                    Some("s1"),
                    Some(u32_ty()),
                    IrOp::IAdd {
                        lhs: ValueRef::ssa("r2"),
                        rhs: ValueRef::ssa("r3"),
                    },
                ),
                wg_barrier(),
                inst(
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "gsData".into(),
                        index: ValueRef::ssa("tid"),
                        value: ValueRef::ssa("s0"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "gsData".into(),
                        index: ValueRef::ssa("tid_hi"),
                        value: ValueRef::ssa("s1"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    None,
                    None,
                    IrOp::StoreResource {
                        resource_id: "out_buf".into(),
                        index: ValueRef::ssa("tid"),
                        component: None,
                        value: ValueRef::ssa("s0"),
                        write_mask: 0x1,
                    },
                ),
            ],
            IrTerminator::Return { value: None },
        )],
    )
}

/// Build a 2D Tile `[8, 8, 1]` shader with 4 exclusive tile writes per thread before barrier
/// and halo reads after barrier (`baseline = 10` pairwise queries per write epoch -> C2 cuts to 1).
fn make_2d_tile_shader(unit_id: &str) -> CoreSsaIr {
    make_compute_ir(
        unit_id,
        [8, 8, 1],
        vec![],
        vec![shared_u32("tileMem", 256)],
        vec![blk(
            "bb_entry",
            vec![],
            None,
            vec![
                inst(
                    Some("tx"),
                    Some(u32_ty()),
                    IrOp::ReadBuiltin {
                        builtin: BuiltinKind::LocalInvocationId,
                        component: Some(0),
                    },
                ),
                inst(
                    Some("ty"),
                    Some(u32_ty()),
                    IrOp::ReadBuiltin {
                        builtin: BuiltinKind::LocalInvocationId,
                        component: Some(1),
                    },
                ),
                inst(
                    Some("row"),
                    Some(u32_ty()),
                    IrOp::IMul {
                        lhs: ValueRef::ssa("ty"),
                        rhs: ValueRef::const_u32(8),
                    },
                ),
                inst(
                    Some("flat"),
                    Some(u32_ty()),
                    IrOp::IAdd {
                        lhs: ValueRef::ssa("row"),
                        rhs: ValueRef::ssa("tx"),
                    },
                ),
                inst(
                    Some("i1"),
                    Some(u32_ty()),
                    IrOp::IAdd {
                        lhs: ValueRef::ssa("flat"),
                        rhs: ValueRef::const_u32(64),
                    },
                ),
                inst(
                    Some("i2"),
                    Some(u32_ty()),
                    IrOp::IAdd {
                        lhs: ValueRef::ssa("flat"),
                        rhs: ValueRef::const_u32(128),
                    },
                ),
                inst(
                    Some("i3"),
                    Some(u32_ty()),
                    IrOp::IAdd {
                        lhs: ValueRef::ssa("flat"),
                        rhs: ValueRef::const_u32(192),
                    },
                ),
                inst(
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "tileMem".into(),
                        index: ValueRef::ssa("flat"),
                        value: ValueRef::ssa("tx"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "tileMem".into(),
                        index: ValueRef::ssa("i1"),
                        value: ValueRef::ssa("tx"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "tileMem".into(),
                        index: ValueRef::ssa("i2"),
                        value: ValueRef::ssa("ty"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "tileMem".into(),
                        index: ValueRef::ssa("i3"),
                        value: ValueRef::ssa("ty"),
                        member_indices: vec![],
                    },
                ),
                wg_barrier(),
                inst(
                    Some("nbr"),
                    Some(u32_ty()),
                    IrOp::BitXor {
                        lhs: ValueRef::ssa("flat"),
                        rhs: ValueRef::const_u32(1),
                    },
                ),
                inst(
                    Some("v_nbr"),
                    Some(u32_ty()),
                    IrOp::LoadShared {
                        shared_id: "tileMem".into(),
                        index: ValueRef::ssa("nbr"),
                        member_indices: vec![],
                    },
                ),
                wg_barrier(),
                inst(
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "tileMem".into(),
                        index: ValueRef::ssa("flat"),
                        value: ValueRef::ssa("v_nbr"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "tileMem".into(),
                        index: ValueRef::ssa("i1"),
                        value: ValueRef::ssa("v_nbr"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "tileMem".into(),
                        index: ValueRef::ssa("i2"),
                        value: ValueRef::ssa("v_nbr"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "tileMem".into(),
                        index: ValueRef::ssa("i3"),
                        value: ValueRef::ssa("v_nbr"),
                        member_indices: vec![],
                    },
                ),
            ],
            IrTerminator::Return { value: None },
        )],
    )
}

/// Build a counted deep loop `for (i = 0; i < trip_bound; i += 1) { buf[i] = tid; }`
fn make_counted_deep_loop_ir(unit_id: &str, trip_bound: u32, buf_len: u64) -> CoreSsaIr {
    make_compute_ir(
        unit_id,
        [64, 1, 1],
        vec![buf_u32("out_buf", 0, buf_len)],
        vec![],
        vec![
            blk(
                "bb_entry",
                vec![],
                None,
                vec![inst(
                    Some("tid"),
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
                            value: ValueRef::const_u32(0),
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
                        rhs: ValueRef::const_u32(trip_bound),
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
                        IrOp::StoreResource {
                            resource_id: "out_buf".into(),
                            index: ValueRef::ssa("i"),
                            component: None,
                            value: ValueRef::ssa("tid"),
                            write_mask: 0x1,
                        },
                    ),
                    inst(
                        Some("i_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("i"),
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
}

/// Build a nested `outer_bound x inner_bound` deep loop accessing `out_buf[o * inner_bound + j]`
fn make_nested_deep_loop_ir(
    unit_id: &str,
    outer_bound: u32,
    inner_bound: u32,
    buf_len: u64,
) -> CoreSsaIr {
    make_compute_ir(
        unit_id,
        [64, 1, 1],
        vec![buf_u32("out_buf", 0, buf_len)],
        vec![],
        vec![
            blk(
                "bb_entry",
                vec![],
                None,
                vec![inst(
                    Some("tid"),
                    Some(u32_ty()),
                    IrOp::ReadBuiltin {
                        builtin: BuiltinKind::LocalInvocationId,
                        component: Some(0),
                    },
                )],
                IrTerminator::Branch {
                    target: "bb_outer_hdr".into(),
                },
            ),
            blk(
                "bb_outer_hdr",
                vec![PhiNode {
                    result: "o".into(),
                    ty: u32_ty(),
                    incomings: vec![
                        PhiIncoming {
                            block: "bb_entry".into(),
                            value: ValueRef::const_u32(0),
                        },
                        PhiIncoming {
                            block: "bb_outer_latch".into(),
                            value: ValueRef::ssa("o_next"),
                        },
                    ],
                    provenance_id: None,
                }],
                Some(StructuredControl::LoopMerge {
                    merge_block: "bb_exit".into(),
                    continue_block: "bb_outer_latch".into(),
                    max_unroll_hint: None,
                }),
                vec![inst(
                    Some("o_cond"),
                    Some(IrType::Bool),
                    IrOp::ICmp {
                        pred: CmpPred::ULt,
                        lhs: ValueRef::ssa("o"),
                        rhs: ValueRef::const_u32(outer_bound),
                    },
                )],
                IrTerminator::CondBranch {
                    cond: ValueRef::ssa("o_cond"),
                    true_target: "bb_inner_pre".into(),
                    false_target: "bb_exit".into(),
                },
            ),
            blk(
                "bb_inner_pre",
                vec![],
                None,
                vec![inst(
                    Some("row_base"),
                    Some(u32_ty()),
                    IrOp::IMul {
                        lhs: ValueRef::ssa("o"),
                        rhs: ValueRef::const_u32(inner_bound),
                    },
                )],
                IrTerminator::Branch {
                    target: "bb_inner_hdr".into(),
                },
            ),
            blk(
                "bb_inner_hdr",
                vec![PhiNode {
                    result: "j".into(),
                    ty: u32_ty(),
                    incomings: vec![
                        PhiIncoming {
                            block: "bb_inner_pre".into(),
                            value: ValueRef::const_u32(0),
                        },
                        PhiIncoming {
                            block: "bb_inner_body".into(),
                            value: ValueRef::ssa("j_next"),
                        },
                    ],
                    provenance_id: None,
                }],
                Some(StructuredControl::LoopMerge {
                    merge_block: "bb_outer_latch".into(),
                    continue_block: "bb_inner_body".into(),
                    max_unroll_hint: None,
                }),
                vec![inst(
                    Some("j_cond"),
                    Some(IrType::Bool),
                    IrOp::ICmp {
                        pred: CmpPred::ULt,
                        lhs: ValueRef::ssa("j"),
                        rhs: ValueRef::const_u32(inner_bound),
                    },
                )],
                IrTerminator::CondBranch {
                    cond: ValueRef::ssa("j_cond"),
                    true_target: "bb_inner_body".into(),
                    false_target: "bb_outer_latch".into(),
                },
            ),
            blk(
                "bb_inner_body",
                vec![],
                None,
                vec![
                    inst(
                        Some("idx"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("row_base"),
                            rhs: ValueRef::ssa("j"),
                        },
                    ),
                    inst(
                        None,
                        None,
                        IrOp::StoreResource {
                            resource_id: "out_buf".into(),
                            index: ValueRef::ssa("idx"),
                            component: None,
                            value: ValueRef::ssa("tid"),
                            write_mask: 0x1,
                        },
                    ),
                    inst(
                        Some("j_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("j"),
                            rhs: ValueRef::const_u32(1),
                        },
                    ),
                ],
                IrTerminator::Branch {
                    target: "bb_inner_hdr".into(),
                },
            ),
            blk(
                "bb_outer_latch",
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
                    target: "bb_outer_hdr".into(),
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
}

/// Build a 64-stage iterative butterfly compute loop (`C2+B` synergy benchmark).
fn make_deep_64stage_butterfly_ir(unit_id: &str) -> CoreSsaIr {
    make_compute_ir(
        unit_id,
        [64, 1, 1],
        vec![buf_u32("out_buf", 0, 128)],
        vec![shared_u32("gsData", 128)],
        vec![
            blk(
                "bb_entry",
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
                        Some("tid_hi"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("tid"),
                            rhs: ValueRef::const_u32(64),
                        },
                    ),
                    inst(
                        Some("tid_xor"),
                        Some(u32_ty()),
                        IrOp::BitXor {
                            lhs: ValueRef::ssa("tid"),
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
                vec![PhiNode {
                    result: "stage".into(),
                    ty: u32_ty(),
                    incomings: vec![
                        PhiIncoming {
                            block: "bb_entry".into(),
                            value: ValueRef::const_u32(0),
                        },
                        PhiIncoming {
                            block: "bb_body".into(),
                            value: ValueRef::ssa("stage_next"),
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
                        lhs: ValueRef::ssa("stage"),
                        rhs: ValueRef::const_u32(64),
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
                            shared_id: "gsData".into(),
                            index: ValueRef::ssa("tid"),
                            value: ValueRef::ssa("stage"),
                            member_indices: vec![],
                        },
                    ),
                    inst(
                        None,
                        None,
                        IrOp::StoreShared {
                            shared_id: "gsData".into(),
                            index: ValueRef::ssa("tid_hi"),
                            value: ValueRef::ssa("stage"),
                            member_indices: vec![],
                        },
                    ),
                    wg_barrier(),
                    inst(
                        Some("v_pair"),
                        Some(u32_ty()),
                        IrOp::LoadShared {
                            shared_id: "gsData".into(),
                            index: ValueRef::ssa("tid_xor"),
                            member_indices: vec![],
                        },
                    ),
                    inst(
                        None,
                        None,
                        IrOp::StoreResource {
                            resource_id: "out_buf".into(),
                            index: ValueRef::ssa("tid"),
                            component: None,
                            value: ValueRef::ssa("v_pair"),
                            write_mask: 0x1,
                        },
                    ),
                    wg_barrier(),
                    inst(
                        Some("stage_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("stage"),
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
}

// ===========================================================================
// C2 Negative Controls 1..6 + C2 Positive Control
// ===========================================================================

#[test]
fn c2_neg1_early_return_and_conditional_branch_skip_barrier() {
    let disp = z3_dispatcher(None);

    // 1a. Early return skips barrier: tid == 0 writes gs[0] and returns early, tid >= 1 hit barrier & read gs[tid ^ 1]
    let ir_early_ret = make_compute_ir(
        "c2_neg1_early_return",
        [64, 1, 1],
        vec![],
        vec![shared_u32("gsData", 64)],
        vec![
            blk(
                "bb_entry",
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
                        None,
                        None,
                        IrOp::StoreShared {
                            shared_id: "gsData".into(),
                            index: ValueRef::ssa("tid"),
                            value: ValueRef::ssa("tid"),
                            member_indices: vec![],
                        },
                    ),
                    inst(
                        Some("is_zero"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::Eq,
                            lhs: ValueRef::ssa("tid"),
                            rhs: ValueRef::const_u32(0),
                        },
                    ),
                ],
                IrTerminator::CondBranch {
                    cond: ValueRef::ssa("is_zero"),
                    true_target: "bb_ret".into(),
                    false_target: "bb_sync".into(),
                },
            ),
            blk(
                "bb_ret",
                vec![],
                None,
                vec![],
                IrTerminator::Return { value: None },
            ),
            blk(
                "bb_sync",
                vec![],
                None,
                vec![
                    wg_barrier(),
                    inst(
                        Some("tid_xor"),
                        Some(u32_ty()),
                        IrOp::BitXor {
                            lhs: ValueRef::ssa("tid"),
                            rhs: ValueRef::const_u32(1),
                        },
                    ),
                    inst(
                        Some("val"),
                        Some(u32_ty()),
                        IrOp::LoadShared {
                            shared_id: "gsData".into(),
                            index: ValueRef::ssa("tid_xor"),
                            member_indices: vec![],
                        },
                    ),
                ],
                IrTerminator::Return { value: None },
            ),
        ],
    );
    let out1 = run_pass3_core_ir_with_options(&ir_early_ret, None, None, &disp, flags_c2())
        .expect("pass3 must succeed");
    assert_eq!(agg_verdict(&out1.obligations), Verdict::Violation);
    assert!(out1.barrier_perm_stats.dynamic_barriers_sync_rejected >= 1);
    assert_eq!(out1.barrier_perm_stats.perm_redistributions_applied, 0);

    // 1b. Conditional branch skips barrier: `if ((tid & 1) == 0) barrier();` then read `gs[tid ^ 1]`
    let ir_cond_skip = make_compute_ir(
        "c2_neg1_cond_branch_skip",
        [64, 1, 1],
        vec![],
        vec![shared_u32("gsData", 64)],
        vec![
            blk(
                "bb_entry",
                vec![],
                Some(StructuredControl::SelectionMerge {
                    merge_block: "bb_after".into(),
                }),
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
                        None,
                        None,
                        IrOp::StoreShared {
                            shared_id: "gsData".into(),
                            index: ValueRef::ssa("tid"),
                            value: ValueRef::ssa("tid"),
                            member_indices: vec![],
                        },
                    ),
                    inst(
                        Some("parity"),
                        Some(u32_ty()),
                        IrOp::BitAnd {
                            lhs: ValueRef::ssa("tid"),
                            rhs: ValueRef::const_u32(1),
                        },
                    ),
                    inst(
                        Some("is_even"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::Eq,
                            lhs: ValueRef::ssa("parity"),
                            rhs: ValueRef::const_u32(0),
                        },
                    ),
                ],
                IrTerminator::CondBranch {
                    cond: ValueRef::ssa("is_even"),
                    true_target: "bb_bar".into(),
                    false_target: "bb_after".into(),
                },
            ),
            blk(
                "bb_bar",
                vec![],
                None,
                vec![wg_barrier()],
                IrTerminator::Branch {
                    target: "bb_after".into(),
                },
            ),
            blk(
                "bb_after",
                vec![],
                None,
                vec![
                    inst(
                        Some("tid_xor"),
                        Some(u32_ty()),
                        IrOp::BitXor {
                            lhs: ValueRef::ssa("tid"),
                            rhs: ValueRef::const_u32(1),
                        },
                    ),
                    inst(
                        Some("v"),
                        Some(u32_ty()),
                        IrOp::LoadShared {
                            shared_id: "gsData".into(),
                            index: ValueRef::ssa("tid_xor"),
                            member_indices: vec![],
                        },
                    ),
                ],
                IrTerminator::Return { value: None },
            ),
        ],
    );
    let out2 = run_pass3_core_ir_with_options(&ir_cond_skip, None, None, &disp, flags_c2())
        .expect("pass3 must succeed");
    assert_eq!(agg_verdict(&out2.obligations), Verdict::Violation);
    assert!(out2.barrier_perm_stats.dynamic_barriers_sync_rejected >= 1);
    assert_eq!(out2.barrier_perm_stats.perm_redistributions_applied, 0);
}

#[test]
fn c2_neg2_cross_iteration_dynamic_barrier_skew() {
    let disp = z3_dispatcher(None);
    // Two threads arrive at the SAME static barrier on DIFFERENT loop iterations:
    // i starts at (tid & 1); while (i < 2) { gs[tid] = i; GroupMemoryBarrierWithGroupSync(); v = gs[tid ^ 1]; i++; }
    // On unroll step 0, tid=0 has i=0 while tid=1 has i=1 -> cross-iteration dynamic barrier skew!
    let ir = make_compute_ir(
        "c2_neg2_cross_iter_skew",
        [64, 1, 1],
        vec![],
        vec![shared_u32("gsData", 64)],
        vec![
            blk(
                "bb_entry",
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
                        Some("init_i"),
                        Some(u32_ty()),
                        IrOp::BitAnd {
                            lhs: ValueRef::ssa("tid"),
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
                vec![PhiNode {
                    result: "i".into(),
                    ty: u32_ty(),
                    incomings: vec![
                        PhiIncoming {
                            block: "bb_entry".into(),
                            value: ValueRef::ssa("init_i"),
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
                        rhs: ValueRef::const_u32(2),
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
                            shared_id: "gsData".into(),
                            index: ValueRef::ssa("tid"),
                            value: ValueRef::ssa("i"),
                            member_indices: vec![],
                        },
                    ),
                    wg_barrier(),
                    inst(
                        Some("tid_xor"),
                        Some(u32_ty()),
                        IrOp::BitXor {
                            lhs: ValueRef::ssa("tid"),
                            rhs: ValueRef::const_u32(1),
                        },
                    ),
                    inst(
                        Some("v"),
                        Some(u32_ty()),
                        IrOp::LoadShared {
                            shared_id: "gsData".into(),
                            index: ValueRef::ssa("tid_xor"),
                            member_indices: vec![],
                        },
                    ),
                    inst(
                        Some("i_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("i"),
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
    );
    let out = run_pass3_core_ir_with_options(&ir, None, None, &disp, flags_c2())
        .expect("pass3 must succeed");
    assert_eq!(agg_verdict(&out.obligations), Verdict::Violation);
    assert!(
        out.barrier_perm_stats.dynamic_barriers_sync_rejected >= 1,
        "cross-iteration dynamic barrier skew must be rejected"
    );
    assert_eq!(out.barrier_perm_stats.perm_redistributions_applied, 0);
    assert!(
        out.obligations
            .iter()
            .any(|o| o.check_id == "pass3.barrier_perm.dynamic_sync"
                && o.verdict() == Verdict::Violation),
        "must report dynamic_sync VIOLATION for cross-iteration skew"
    );
}

#[test]
fn c2_neg3_group_memory_barrier_without_group_sync_rejected() {
    let disp = z3_dispatcher(None);
    // Uses GroupMemoryBarrier (MemoryBarrier, NO WithGroupSync!) between gs[tid] write and gs[tid ^ 1] read
    let ir = make_compute_ir(
        "c2_neg3_mem_barrier_no_sync",
        [64, 1, 1],
        vec![],
        vec![shared_u32("gsData", 64)],
        vec![blk(
            "bb_entry",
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
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "gsData".into(),
                        index: ValueRef::ssa("tid"),
                        value: ValueRef::ssa("tid"),
                        member_indices: vec![],
                    },
                ),
                mem_barrier_no_sync(),
                inst(
                    Some("tid_xor"),
                    Some(u32_ty()),
                    IrOp::BitXor {
                        lhs: ValueRef::ssa("tid"),
                        rhs: ValueRef::const_u32(1),
                    },
                ),
                inst(
                    Some("v"),
                    Some(u32_ty()),
                    IrOp::LoadShared {
                        shared_id: "gsData".into(),
                        index: ValueRef::ssa("tid_xor"),
                        member_indices: vec![],
                    },
                ),
            ],
            IrTerminator::Return { value: None },
        )],
    );

    // Even with a valid-looking JSON contract trying to redistribute at ordinal 0, C2 MUST refuse!
    let contract_json = r#"{
        "schema_version": "barrier_contract.v1",
        "contract_id": "illegal_mem_barrier_redistrib",
        "unit_match": "c2_neg3_*",
        "local_size": [64, 1, 1],
        "entry_permissions": [
            { "shared": "gsData", "footprint": { "kind": "single", "index": "tid" }, "fraction": { "kind": "full" } }
        ],
        "barriers": [
            {
                "anchor": { "anchor_id": "mem_only_bar", "barrier_ordinal": 0 },
                "post_permissions": [
                    { "shared": "gsData", "footprint": { "kind": "single", "index": "tid ^ 1" }, "fraction": { "kind": "rational", "num": 1, "den": 2 } }
                ]
            }
        ]
    }"#;
    let bc = parse_and_validate_barrier_contract_json(contract_json).expect("schema valid");

    let out = run_pass3_core_ir_with_options(&ir, None, Some(&bc), &disp, flags_c2())
        .expect("pass3 must succeed");
    assert_eq!(agg_verdict(&out.obligations), Verdict::Violation);
    assert_eq!(out.barrier_perm_stats.dynamic_barriers_sync_proven, 0);
    assert_eq!(out.barrier_perm_stats.dynamic_barriers_sync_rejected, 1);
    assert_eq!(out.barrier_perm_stats.perm_redistributions_applied, 0);
    assert!(
        out.obligations
            .iter()
            .any(|o| o.check_id == "pass3.race.workgroup" && o.verdict() == Verdict::Violation),
        "MemoryBarrier without GroupSync must NOT suppress write-read data race"
    );
}

#[test]
fn c2_neg4_permission_sum_exceeds_one_double_write_and_rw_conflict() {
    let disp = z3_dispatcher(None);

    // 4a. Double-write conflict in same epoch: gs[tid & 1] = tid (tid=0 and tid=2 both claim π=1 on slot 0 -> sum=2 > 1)
    let ir_ww = make_compute_ir(
        "c2_neg4_double_write",
        [64, 1, 1],
        vec![],
        vec![shared_u32("gsData", 64)],
        vec![blk(
            "bb_entry",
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
                    Some("slot"),
                    Some(u32_ty()),
                    IrOp::BitAnd {
                        lhs: ValueRef::ssa("tid"),
                        rhs: ValueRef::const_u32(1),
                    },
                ),
                inst(
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "gsData".into(),
                        index: ValueRef::ssa("slot"),
                        value: ValueRef::ssa("tid"),
                        member_indices: vec![],
                    },
                ),
            ],
            IrTerminator::Return { value: None },
        )],
    );
    let out_ww = run_pass3_core_ir_with_options(&ir_ww, None, None, &disp, flags_c2())
        .expect("pass3 must succeed");
    assert_eq!(agg_verdict(&out_ww.obligations), Verdict::Violation);
    assert!(out_ww.barrier_perm_stats.perm_conservation_failures >= 1);

    // 4b. Read-Write conflict in same epoch (no barrier): gs[tid] = tid; v = gs[tid ^ 1];
    let ir_rw = make_compute_ir(
        "c2_neg4_rw_conflict",
        [64, 1, 1],
        vec![],
        vec![shared_u32("gsData", 64)],
        vec![blk(
            "bb_entry",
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
                    None,
                    None,
                    IrOp::StoreShared {
                        shared_id: "gsData".into(),
                        index: ValueRef::ssa("tid"),
                        value: ValueRef::ssa("tid"),
                        member_indices: vec![],
                    },
                ),
                inst(
                    Some("tid_xor"),
                    Some(u32_ty()),
                    IrOp::BitXor {
                        lhs: ValueRef::ssa("tid"),
                        rhs: ValueRef::const_u32(1),
                    },
                ),
                inst(
                    Some("v"),
                    Some(u32_ty()),
                    IrOp::LoadShared {
                        shared_id: "gsData".into(),
                        index: ValueRef::ssa("tid_xor"),
                        member_indices: vec![],
                    },
                ),
            ],
            IrTerminator::Return { value: None },
        )],
    );
    let out_rw = run_pass3_core_ir_with_options(&ir_rw, None, None, &disp, flags_c2())
        .expect("pass3 must succeed");
    assert_eq!(agg_verdict(&out_rw.obligations), Verdict::Violation);
    assert!(out_rw.barrier_perm_stats.perm_conservation_failures >= 1);

    // 4c. Fractional permission sum overflow in external JSON contract:
    // Every thread claims `1/2` of `gsData[0]` with local_size=[64,1,1] -> 3 distinct threads sum to 3/2 > 1!
    let ir_safe_code = make_butterfly_shader("butterfly_bad_frac");
    let bad_frac_json = r#"{
        "schema_version": "barrier_contract.v1",
        "contract_id": "bad_three_half_sum",
        "unit_match": "butterfly_*",
        "local_size": [64, 1, 1],
        "entry_permissions": [
            { "shared": "gsData", "footprint": { "kind": "single", "index": "tid" }, "fraction": { "kind": "full" } },
            { "shared": "gsData", "footprint": { "kind": "single", "index": "tid + 64" }, "fraction": { "kind": "full" } }
        ],
        "barriers": [
            {
                "anchor": { "anchor_id": "b0_overflow", "barrier_ordinal": 0 },
                "post_permissions": [
                    { "shared": "gsData", "footprint": { "kind": "single", "index": "0" }, "fraction": { "kind": "rational", "num": 1, "den": 2 } }
                ]
            }
        ]
    }"#;
    let bad_bc = parse_and_validate_barrier_contract_json(bad_frac_json).expect("schema valid");
    let out_frac =
        run_pass3_core_ir_with_options(&ir_safe_code, None, Some(&bad_bc), &disp, flags_c2())
            .expect("pass3 must succeed");
    assert_eq!(agg_verdict(&out_frac.obligations), Verdict::Violation);
    assert!(out_frac.barrier_perm_stats.perm_conservation_failures >= 1);
    assert!(
        out_frac
            .obligations
            .iter()
            .any(|o| o.check_id == "pass3.barrier_perm.conservation"
                && o.verdict() == Verdict::Violation),
        "3 threads x 1/2 = 3/2 > 1 must trigger conservation VIOLATION"
    );
}

#[test]
fn c2_neg5_nested_loop_round2_divergence_and_race() {
    let disp = z3_dispatcher(None);

    // 5a. 2x2 nested loop: outer round o=0 is fully uniform, outer round o=1 (round 2) diverges at inner barrier (`if (o == 1 && tid == 0) skip barrier`)
    let ir_div_r2 = make_compute_ir(
        "c2_neg5_nested_r2_div",
        [32, 1, 1],
        vec![],
        vec![shared_u32("gsData", 32)],
        vec![
            blk(
                "bb_entry",
                vec![],
                None,
                vec![inst(
                    Some("tid"),
                    Some(u32_ty()),
                    IrOp::ReadBuiltin {
                        builtin: BuiltinKind::LocalInvocationId,
                        component: Some(0),
                    },
                )],
                IrTerminator::Branch {
                    target: "bb_o_hdr".into(),
                },
            ),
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
                            block: "bb_o_latch".into(),
                            value: ValueRef::ssa("o_next"),
                        },
                    ],
                    provenance_id: None,
                }],
                Some(StructuredControl::LoopMerge {
                    merge_block: "bb_exit".into(),
                    continue_block: "bb_o_latch".into(),
                    max_unroll_hint: None,
                }),
                vec![inst(
                    Some("o_cond"),
                    Some(IrType::Bool),
                    IrOp::ICmp {
                        pred: CmpPred::ULt,
                        lhs: ValueRef::ssa("o"),
                        rhs: ValueRef::const_u32(2),
                    },
                )],
                IrTerminator::CondBranch {
                    cond: ValueRef::ssa("o_cond"),
                    true_target: "bb_i_hdr".into(),
                    false_target: "bb_exit".into(),
                },
            ),
            blk(
                "bb_i_hdr",
                vec![PhiNode {
                    result: "j".into(),
                    ty: u32_ty(),
                    incomings: vec![
                        PhiIncoming {
                            block: "bb_o_hdr".into(),
                            value: ValueRef::const_u32(0),
                        },
                        PhiIncoming {
                            block: "bb_i_latch".into(),
                            value: ValueRef::ssa("j_next"),
                        },
                    ],
                    provenance_id: None,
                }],
                Some(StructuredControl::LoopMerge {
                    merge_block: "bb_o_latch".into(),
                    continue_block: "bb_i_latch".into(),
                    max_unroll_hint: None,
                }),
                vec![inst(
                    Some("j_cond"),
                    Some(IrType::Bool),
                    IrOp::ICmp {
                        pred: CmpPred::ULt,
                        lhs: ValueRef::ssa("j"),
                        rhs: ValueRef::const_u32(2),
                    },
                )],
                IrTerminator::CondBranch {
                    cond: ValueRef::ssa("j_cond"),
                    true_target: "bb_i_body".into(),
                    false_target: "bb_o_latch".into(),
                },
            ),
            blk(
                "bb_i_body",
                vec![],
                Some(StructuredControl::SelectionMerge {
                    merge_block: "bb_i_latch".into(),
                }),
                vec![
                    inst(
                        None,
                        None,
                        IrOp::StoreShared {
                            shared_id: "gsData".into(),
                            index: ValueRef::ssa("tid"),
                            value: ValueRef::ssa("j"),
                            member_indices: vec![],
                        },
                    ),
                    inst(
                        Some("is_r2"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::Eq,
                            lhs: ValueRef::ssa("o"),
                            rhs: ValueRef::const_u32(1),
                        },
                    ),
                    inst(
                        Some("is_t0"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::Eq,
                            lhs: ValueRef::ssa("tid"),
                            rhs: ValueRef::const_u32(0),
                        },
                    ),
                    inst(
                        Some("skip_bar"),
                        Some(IrType::Bool),
                        IrOp::LogicalAnd {
                            lhs: ValueRef::ssa("is_r2"),
                            rhs: ValueRef::ssa("is_t0"),
                        },
                    ),
                ],
                IrTerminator::CondBranch {
                    cond: ValueRef::ssa("skip_bar"),
                    true_target: "bb_i_latch".into(),
                    false_target: "bb_i_bar".into(),
                },
            ),
            blk(
                "bb_i_bar",
                vec![],
                None,
                vec![wg_barrier()],
                IrTerminator::Branch {
                    target: "bb_i_latch".into(),
                },
            ),
            blk(
                "bb_i_latch",
                vec![],
                None,
                vec![
                    inst(
                        Some("tid_xor"),
                        Some(u32_ty()),
                        IrOp::BitXor {
                            lhs: ValueRef::ssa("tid"),
                            rhs: ValueRef::const_u32(1),
                        },
                    ),
                    inst(
                        Some("v"),
                        Some(u32_ty()),
                        IrOp::LoadShared {
                            shared_id: "gsData".into(),
                            index: ValueRef::ssa("tid_xor"),
                            member_indices: vec![],
                        },
                    ),
                    inst(
                        Some("j_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("j"),
                            rhs: ValueRef::const_u32(1),
                        },
                    ),
                ],
                IrTerminator::Branch {
                    target: "bb_i_hdr".into(),
                },
            ),
            blk(
                "bb_o_latch",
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
                vec![],
                IrTerminator::Return { value: None },
            ),
        ],
    );
    let out_div = run_pass3_core_ir_with_options(&ir_div_r2, None, None, &disp, flags_c2())
        .expect("pass3 must succeed");
    assert_eq!(agg_verdict(&out_div.obligations), Verdict::Violation);
    assert!(out_div.barrier_perm_stats.dynamic_barriers_sync_rejected >= 1);

    // 5b. 2x2 nested loop: outer round o=0 is race-free (`idx = tid`), outer round o=1 (round 2) writes `idx = 0` -> race!
    let ir_race_r2 = make_compute_ir(
        "c2_neg5_nested_r2_race",
        [32, 1, 1],
        vec![],
        vec![shared_u32("gsData", 32)],
        vec![
            blk(
                "bb_entry",
                vec![],
                None,
                vec![inst(
                    Some("tid"),
                    Some(u32_ty()),
                    IrOp::ReadBuiltin {
                        builtin: BuiltinKind::LocalInvocationId,
                        component: Some(0),
                    },
                )],
                IrTerminator::Branch {
                    target: "bb_o_hdr".into(),
                },
            ),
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
                            block: "bb_o_latch".into(),
                            value: ValueRef::ssa("o_next"),
                        },
                    ],
                    provenance_id: None,
                }],
                Some(StructuredControl::LoopMerge {
                    merge_block: "bb_exit".into(),
                    continue_block: "bb_o_latch".into(),
                    max_unroll_hint: None,
                }),
                vec![inst(
                    Some("o_cond"),
                    Some(IrType::Bool),
                    IrOp::ICmp {
                        pred: CmpPred::ULt,
                        lhs: ValueRef::ssa("o"),
                        rhs: ValueRef::const_u32(2),
                    },
                )],
                IrTerminator::CondBranch {
                    cond: ValueRef::ssa("o_cond"),
                    true_target: "bb_i_hdr".into(),
                    false_target: "bb_exit".into(),
                },
            ),
            blk(
                "bb_i_hdr",
                vec![PhiNode {
                    result: "j".into(),
                    ty: u32_ty(),
                    incomings: vec![
                        PhiIncoming {
                            block: "bb_o_hdr".into(),
                            value: ValueRef::const_u32(0),
                        },
                        PhiIncoming {
                            block: "bb_i_body".into(),
                            value: ValueRef::ssa("j_next"),
                        },
                    ],
                    provenance_id: None,
                }],
                Some(StructuredControl::LoopMerge {
                    merge_block: "bb_o_latch".into(),
                    continue_block: "bb_i_body".into(),
                    max_unroll_hint: None,
                }),
                vec![inst(
                    Some("j_cond"),
                    Some(IrType::Bool),
                    IrOp::ICmp {
                        pred: CmpPred::ULt,
                        lhs: ValueRef::ssa("j"),
                        rhs: ValueRef::const_u32(2),
                    },
                )],
                IrTerminator::CondBranch {
                    cond: ValueRef::ssa("j_cond"),
                    true_target: "bb_i_body".into(),
                    false_target: "bb_o_latch".into(),
                },
            ),
            blk(
                "bb_i_body",
                vec![],
                None,
                vec![
                    inst(
                        Some("is_r2"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::Eq,
                            lhs: ValueRef::ssa("o"),
                            rhs: ValueRef::const_u32(1),
                        },
                    ),
                    inst(
                        Some("w_idx"),
                        Some(u32_ty()),
                        IrOp::Select {
                            cond: ValueRef::ssa("is_r2"),
                            true_val: ValueRef::const_u32(0),
                            false_val: ValueRef::ssa("tid"),
                        },
                    ),
                    inst(
                        None,
                        None,
                        IrOp::StoreShared {
                            shared_id: "gsData".into(),
                            index: ValueRef::ssa("w_idx"),
                            value: ValueRef::ssa("j"),
                            member_indices: vec![],
                        },
                    ),
                    wg_barrier(),
                    inst(
                        Some("j_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("j"),
                            rhs: ValueRef::const_u32(1),
                        },
                    ),
                ],
                IrTerminator::Branch {
                    target: "bb_i_hdr".into(),
                },
            ),
            blk(
                "bb_o_latch",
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
                vec![],
                IrTerminator::Return { value: None },
            ),
        ],
    );
    let out_race = run_pass3_core_ir_with_options(&ir_race_r2, None, None, &disp, flags_c2())
        .expect("pass3 must succeed");
    assert_eq!(agg_verdict(&out_race.obligations), Verdict::Violation);
    assert!(out_race.barrier_perm_stats.perm_conservation_failures >= 1);
}

#[test]
fn c2_neg6_external_json_contract_anchor_mismatch_rejected() {
    let disp = z3_dispatcher(None);
    let ir = make_butterfly_shader("butterfly_anchor_test");

    let mismatch_cases = [
        // Wrong block_id
        r#"{
            "schema_version": "barrier_contract.v1",
            "contract_id": "bad_block_id",
            "unit_match": "butterfly_*",
            "barriers": [{
                "anchor": { "anchor_id": "wrong_blk", "block_id": "bb_nonexistent", "barrier_ordinal": 0 },
                "post_permissions": [{ "shared": "gsData", "footprint": { "kind": "single", "index": "tid" }, "fraction": { "kind": "full" } }]
            }]
        }"#,
        // Wrong barrier_ordinal
        r#"{
            "schema_version": "barrier_contract.v1",
            "contract_id": "bad_ordinal",
            "unit_match": "butterfly_*",
            "barriers": [{
                "anchor": { "anchor_id": "wrong_ord", "barrier_ordinal": 99 },
                "post_permissions": [{ "shared": "gsData", "footprint": { "kind": "single", "index": "tid" }, "fraction": { "kind": "full" } }]
            }]
        }"#,
        // Wrong loop_depth
        r#"{
            "schema_version": "barrier_contract.v1",
            "contract_id": "bad_loop_depth",
            "unit_match": "butterfly_*",
            "barriers": [{
                "anchor": { "anchor_id": "wrong_depth", "barrier_ordinal": 0, "loop_depth": 3 },
                "post_permissions": [{ "shared": "gsData", "footprint": { "kind": "single", "index": "tid" }, "fraction": { "kind": "full" } }]
            }]
        }"#,
        // Wrong shared symbol name
        r#"{
            "schema_version": "barrier_contract.v1",
            "contract_id": "bad_shared_sym",
            "unit_match": "butterfly_*",
            "barriers": [{
                "anchor": { "anchor_id": "wrong_shared", "barrier_ordinal": 0 },
                "post_permissions": [{ "shared": "gsMissingBuffer", "footprint": { "kind": "single", "index": "tid" }, "fraction": { "kind": "full" } }]
            }]
        }"#,
    ];

    for (idx, raw) in mismatch_cases.iter().enumerate() {
        let bc = parse_and_validate_barrier_contract_json(raw).expect("valid JSON schema");
        let out = run_pass3_core_ir_with_options(&ir, None, Some(&bc), &disp, flags_c2())
            .expect("pass3 must succeed");
        assert_eq!(
            agg_verdict(&out.obligations),
            Verdict::Violation,
            "mismatch case {idx} must be forcibly rejected as VIOLATION"
        );
        assert_eq!(out.barrier_perm_stats.contract_anchor_mismatches, 1);
        assert_eq!(out.barrier_perm_stats.contract_json_hits, 0);
        assert!(out
            .obligations
            .iter()
            .any(|o| o.check_id == "pass3.barrier_perm.contract_anchor"
                && o.verdict() == Verdict::Violation));
    }
}

#[test]
fn c2_pos_butterfly_stride_tile_and_dual_contract_frontends_reduce_queries() {
    // (a) Butterfly Auto Fast-Path vs off/off
    let bfly = make_butterfly_shader("butterfly_auto");
    let disp_off = z3_dispatcher(None);
    let out_off = run_pass3_core_ir_with_options(&bfly, None, None, &disp_off, flags_off())
        .expect("off/off pass3");
    let q_off = disp_off.solve_calls();

    let disp_c2 = z3_dispatcher(None);
    let out_c2 =
        run_pass3_core_ir_with_options(&bfly, None, None, &disp_c2, flags_c2()).expect("c2 pass3");
    let q_c2 = disp_c2.solve_calls();
    assert_eq!(agg_verdict(&out_off.obligations), Verdict::Proven);
    assert_eq!(agg_verdict(&out_c2.obligations), Verdict::Proven);
    assert!(
        q_c2 < q_off,
        "C2 auto fast-path must reduce SMT queries on butterfly (c2={q_c2} vs off={q_off})"
    );
    assert!(out_c2.barrier_perm_stats.auto_fast_path_hits >= 2);
    assert!(out_c2.barrier_perm_stats.pairwise_queries_eliminated >= 4);

    // (b) 2D Tile `[8, 8, 1]` Auto Fast-Path vs off/off (2 write epochs x 10 pairs = 20 baseline -> 2 C2 queries!)
    let tile = make_2d_tile_shader("tile_2d_auto");
    let disp_tile_off = z3_dispatcher(None);
    let out_tile_off =
        run_pass3_core_ir_with_options(&tile, None, None, &disp_tile_off, flags_off())
            .expect("tile off");
    let q_tile_off = disp_tile_off.solve_calls();

    let disp_tile_c2 = z3_dispatcher(None);
    let out_tile_c2 = run_pass3_core_ir_with_options(&tile, None, None, &disp_tile_c2, flags_c2())
        .expect("tile c2");
    let q_tile_c2 = disp_tile_c2.solve_calls();
    assert_eq!(agg_verdict(&out_tile_off.obligations), Verdict::Proven);
    assert_eq!(agg_verdict(&out_tile_c2.obligations), Verdict::Proven);
    assert!(
        q_tile_c2 + 10 < q_tile_off,
        "C2 must dramatically cut 2D tile pairwise queries (c2={q_tile_c2} vs off={q_tile_off})"
    );
    assert!(out_tile_c2.barrier_perm_stats.pairwise_queries_eliminated >= 18);

    // (c) Primary External JSON Contract (`contracts/butterfly_tile_perm.json`)
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bfly_json = std::fs::read_to_string(root.join("contracts/butterfly_tile_perm.json"))
        .expect("read butterfly_tile_perm.json");
    let bfly_bc =
        parse_and_validate_barrier_contract_json(&bfly_json).expect("valid JSON contract");
    let disp_json = z3_dispatcher(None);
    let out_json =
        run_pass3_core_ir_with_options(&bfly, None, Some(&bfly_bc), &disp_json, flags_c2())
            .expect("json contract pass3");
    assert_eq!(agg_verdict(&out_json.obligations), Verdict::Proven);
    assert_eq!(out_json.barrier_perm_stats.contract_anchor_mismatches, 0);
    assert!(out_json.barrier_perm_stats.contract_json_hits >= 3);
    assert!(out_json.barrier_perm_stats.perm_redistributions_applied >= 2);

    // (d) Compatible Comment Frontend (`//@ barrier_pre / //@ barrier_post`) mapped into SAME internal IR!
    let hlsl_src = r#"
//@ barrier_pre perm(gsData[tid], 1), perm(gsData[tid + 64], 1)
//@ barrier_post perm(gsData[tid], 1/2), perm(gsData[tid ^ 1], 1/2), perm(gsData[tid + 64], 1/2), perm(gsData[(tid + 64) ^ 1], 1/2)
GroupMemoryBarrierWithGroupSync();
//@ barrier_post perm(gsData[tid], 1), perm(gsData[tid + 64], 1)
GroupMemoryBarrierWithGroupSync();
"#;
    let comment_bc = extract_barrier_contract_from_shader_comments(
        "butterfly_auto",
        Some("main"),
        "butterfly.hlsl",
        hlsl_src,
    )
    .expect("extract comment contract")
    .expect("must find comment annotations");
    let mut comment_ir = bfly.clone();
    for (rule, inst) in comment_bc.barriers.iter().zip(
        comment_ir.functions[0].blocks[0]
            .instructions
            .iter_mut()
            .filter(|i| matches!(i.op, IrOp::ControlBarrier { .. })),
    ) {
        let id = rule.anchor.anchor_id.clone();
        inst.provenance_id = Some(id.clone());
        comment_ir.provenance_table.push(
            serde_json::from_value(serde_json::json!({
                "id":id,"file":"butterfly.hlsl","line":rule.anchor.source_line
            }))
            .unwrap(),
        );
    }
    let disp_cmt = z3_dispatcher(None);
    let out_cmt =
        run_pass3_core_ir_with_options(&comment_ir, None, Some(&comment_bc), &disp_cmt, flags_c2())
            .expect("comment contract pass3");
    assert_eq!(agg_verdict(&out_cmt.obligations), Verdict::Proven);
    assert!(out_cmt.barrier_perm_stats.contract_comment_hits >= 3);
    assert!(out_cmt.barrier_perm_stats.perm_redistributions_applied >= 2);

    // (e) A real 512-point transform with 19 dynamic barriers. Keep the
    // optional external shader paired with its own hash-bound contract.
    let configured = std::env::var_os("SV_IFFT512_SPV");
    let ifft_spv = configured
        .as_ref()
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("crates/passes/tests/fixtures/ifft512.spv"));
    let perm_path = if configured.is_some() {
        root.join("contracts/ifft512_barrier_perm.json")
    } else {
        root.join("crates/passes/tests/fixtures/ifft512_barrier_perm.json")
    };
    {
        let view = SpirvModuleView::from_file(&ifft_spv).expect("parse ifft_512.spv");
        let res = SourceMapResolver::from_files(None, None, &view.sha256).expect("resolver");
        let ifft_ir = lower_spirv_to_core_ir(
            &view,
            &res,
            &SpirvLowerOptions {
                unit_id: "IFFT512_32F_control".into(),
                entry_name: None,
                fp_mode_override: None,
            },
        )
        .expect("lower ifft_512");

        let d_off = z3_dispatcher(None);
        let r_off = run_pass3_core_ir_with_options(&ifft_ir, None, None, &d_off, flags_off())
            .expect("ifft off");
        let q_ifft_off = d_off.solve_calls();

        let d_auto = z3_dispatcher(None);
        let r_auto = run_pass3_core_ir_with_options(&ifft_ir, None, None, &d_auto, flags_c2())
            .expect("ifft c2 auto");
        let q_ifft_auto = d_auto.solve_calls();

        assert_eq!(agg_verdict(&r_off.obligations), Verdict::Proven);
        assert_eq!(agg_verdict(&r_auto.obligations), Verdict::Proven);
        assert!(
            q_ifft_auto + 20 <= q_ifft_off,
            "C2 Auto Fast-Path must cut >= 20 queries on IFFT512_32F (auto={q_ifft_auto} vs off={q_ifft_off})"
        );
        assert_eq!(r_auto.barrier_perm_stats.dynamic_barriers_sync_proven, 19);
        assert!(r_auto.barrier_perm_stats.pairwise_queries_eliminated >= 28);

        let ifft_json = std::fs::read_to_string(perm_path).expect("read ifft512_barrier_perm.json");
        let ifft_bc =
            parse_and_validate_barrier_contract_json(&ifft_json).expect("valid ifft json");
        let d_jc = z3_dispatcher(None);
        let r_jc =
            run_pass3_core_ir_with_options(&ifft_ir, None, Some(&ifft_bc), &d_jc, flags_c2())
                .expect("ifft c2 json contract");
        assert_eq!(agg_verdict(&r_jc.obligations), Verdict::Proven);
        assert_eq!(r_jc.barrier_perm_stats.contract_anchor_mismatches, 0);
        assert!(r_jc.barrier_perm_stats.contract_json_hits >= 10);
    }
}

// ===========================================================================
// k-induction Positive & Negative Controls + Live 3-Solver Replay
// ===========================================================================

#[test]
fn b_pos_deep_counted_parameterized_and_nested_loops_upgraded_with_3solver_replay() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let capture = std::env::var_os("SV_BARRIER_INDUCTION_EXPORT_DIR");
    let export_dir = capture
        .as_ref()
        .map(|p| Path::new(p).with_file_name("induction"))
        .unwrap_or_else(|| root.join("target/induction_smt_replay"));
    if capture.is_none() {
        let _ = std::fs::remove_dir_all(&export_dir);
    }
    std::fs::create_dir_all(&export_dir).expect("mkdir export_dir");

    // 1. Constant deep loop `0..1024`: off/off -> UNKNOWN, B-only -> PROVEN
    let ir_const = make_counted_deep_loop_ir("b_pos_const_1024", 1024, 1024);
    let d_off = z3_dispatcher(None);
    let r_off = run_pass3_core_ir_with_options(&ir_const, None, None, &d_off, flags_off())
        .expect("const off");
    assert_eq!(agg_verdict(&r_off.obligations), Verdict::Unknown);

    let d_b = z3_dispatcher(Some(export_dir.clone()));
    let r_b =
        run_pass3_core_ir_with_options(&ir_const, None, None, &d_b, flags_b()).expect("const b");
    assert_eq!(agg_verdict(&r_b.obligations), Verdict::Proven);
    assert_eq!(r_b.k_induction_stats.loops_proven_inductive, 1);

    // 2. Parameterized symbolic bound `i < N` with host-verified DomainContract (`N <= 2048`)
    let ir_param = make_compute_ir(
        "b_pos_param_n",
        [64, 1, 1],
        vec![ubo_u32("cb0", 0), buf_u32("out_buf", 1, 2048)],
        vec![],
        vec![
            blk(
                "bb_entry",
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
                        Some("n_bound"),
                        Some(u32_ty()),
                        IrOp::LoadResource {
                            resource_id: "cb0".into(),
                            index: ValueRef::const_u32(0),
                            component: None,
                            bounds_checked: false,
                        },
                    ),
                ],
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
                            value: ValueRef::const_u32(0),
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
                        rhs: ValueRef::ssa("n_bound"),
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
                        IrOp::StoreResource {
                            resource_id: "out_buf".into(),
                            index: ValueRef::ssa("i"),
                            component: None,
                            value: ValueRef::ssa("tid"),
                            write_mask: 0x1,
                        },
                    ),
                    inst(
                        Some("i_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("i"),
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
    );
    let dc_json = r#"{
        "schema_version": "domain_contract.v1",
        "contract_set_id": "b_pos_param_n_bound",
        "symbols": [{ "name": "ubo_s0_b0_0", "ty": "u32", "host_verified": true }],
        "vacuity_guard": {
            "required": true,
            "canonical_witness": { "ubo_s0_b0_0": 256 }
        },
        "contracts": [
            {
                "contract_id": "n_bound_le_2048",
                "applicable_variants": ["b_pos_param_n"],
                "host_verified": true,
                "expression": "ubo_s0_b0_0 <= 2048"
            }
        ]
    }"#;
    let dc = parse_and_validate_domain_contract(dc_json).expect("valid domain contract");
    let r_param_off =
        run_pass3_core_ir_with_options(&ir_param, Some(&dc), None, &d_off, flags_off())
            .expect("param off");
    assert_eq!(agg_verdict(&r_param_off.obligations), Verdict::Unknown);

    let r_param_b = run_pass3_core_ir_with_options(&ir_param, Some(&dc), None, &d_b, flags_b())
        .expect("param b");
    assert_eq!(agg_verdict(&r_param_b.obligations), Verdict::Proven);
    assert_eq!(r_param_b.k_induction_stats.loops_proven_inductive, 1);

    // 3. Nested `64 x 64` deep loop (`buf[o * 64 + j]`, `buf_len = 4096`): UNKNOWN -> PROVEN
    let ir_nested = make_nested_deep_loop_ir("b_pos_nested_64x64", 64, 64, 4096);
    let r_nest_off = run_pass3_core_ir_with_options(&ir_nested, None, None, &d_off, flags_off())
        .expect("nested off");
    assert_eq!(agg_verdict(&r_nest_off.obligations), Verdict::Unknown);

    let r_nest_b =
        run_pass3_core_ir_with_options(&ir_nested, None, None, &d_b, flags_b()).expect("nested b");
    assert_eq!(agg_verdict(&r_nest_b.obligations), Verdict::Proven);
    assert!(r_nest_b.k_induction_stats.loops_proven_inductive >= 2);

    // 4. `C2 + B` Synergy: 64-stage iterative shared-memory butterfly loop
    let ir_syn = make_deep_64stage_butterfly_ir("barrier_induction_64stage");
    let r_syn_off =
        run_pass3_core_ir_with_options(&ir_syn, None, None, &d_off, flags_off()).expect("syn off");
    assert_eq!(agg_verdict(&r_syn_off.obligations), Verdict::Unknown);

    let d_syn_b = z3_dispatcher(None);
    let r_syn_b =
        run_pass3_core_ir_with_options(&ir_syn, None, None, &d_syn_b, flags_b()).expect("syn b");
    let q_syn_b = d_syn_b.solve_calls();
    assert_eq!(agg_verdict(&r_syn_b.obligations), Verdict::Proven);

    let d_syn_c2b = z3_dispatcher(Some(export_dir.clone()));
    let (p2_syn, _, _, p2_kind) =
        run_pass2_core_ir_with_options(&ir_syn, None, &d_syn_c2b, flags_c2_b())
            .expect("syn p2 c2+b");
    assert_eq!(agg_verdict(&p2_syn), Verdict::Proven);
    assert_eq!(p2_kind.loops_proven_inductive, 1);

    let d_syn_p3 = z3_dispatcher(Some(export_dir.clone()));
    let r_syn_c2b = run_pass3_core_ir_with_options(&ir_syn, None, None, &d_syn_p3, flags_c2_b())
        .expect("syn p3 c2+b");
    let q_syn_c2b = d_syn_p3.solve_calls();
    assert_eq!(agg_verdict(&r_syn_c2b.obligations), Verdict::Proven);
    assert!(r_syn_c2b.barrier_perm_stats.auto_fast_path_hits >= 1);
    assert!(r_syn_c2b.k_induction_stats.loops_proven_inductive >= 2);
    assert!(
        q_syn_c2b <= q_syn_b,
        "C2+B synergy should not exceed B-only queries (c2b={q_syn_c2b} vs b={q_syn_b})"
    );

    // 5. Independent 3-solver replay (Z3 + Bitwuzla + cvc5) on EVERY exported .smt2 query!
    let replay_script = root.join("scripts/replay_smt_queries.py");
    let tools = ResolvedToolchain::resolve(None, &Default::default());
    let py_bin = tools.python_bin.expect("Python required");
    let replay_out = root.join("target/induction_smt_replay_report.json");
    {
        let status = std::process::Command::new(py_bin)
            .env("SV_Z3_BIN", tools.z3_bin.expect("Z3 required"))
            .args([
                "-I",
                "-B",
                replay_script.to_str().expect("utf8"),
                export_dir.to_str().expect("utf8"),
                replay_out.to_str().expect("utf8"),
                "--workers",
                "4",
                "--timeout-ms",
                "5000",
            ])
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .status()
            .expect("spawn replay_smt_queries.py");
        assert!(status.success(), "3-solver replay script failed");
        let rep_txt = std::fs::read_to_string(&replay_out).expect("read replay report");
        let rep: serde_json::Value = serde_json::from_str(&rep_txt).expect("parse replay json");
        let total = rep["total"].as_u64().unwrap_or(0);
        let errors = rep["failures"].as_u64().unwrap_or(999);
        let conflicts = rep["conflicts"].as_u64().unwrap_or(999);
        assert!(
            total >= 10,
            "expected >= 10 exported k-induction/C2 queries, got {total}"
        );
        assert_eq!(errors, 0, "3-solver replay had execution errors: {rep_txt}");
        assert_eq!(
            conflicts, 0,
            "3-solver replay had SAT/UNSAT conflicts: {rep_txt}"
        );
    }
    if capture.is_none() {
        let _ = std::fs::remove_dir_all(&export_dir);
    }
    let _ = std::fs::remove_file(&replay_out);
}

#[test]
fn b_neg1_unreachable_cti_strictly_preserves_unknown_never_violation() {
    let disp = z3_dispatcher(None);

    // 1a. Classic unreachable CTI state machine:
    // Entry: i = 0, s = 0
    // While i < 1024:
    //   idx = (s == 105) ? 999 : (i & 15)  // buf size = 16!
    //   out_buf[idx] = tid
    //   s' = (s == 0) ? 1 : ((s == 1) ? 0 : ((s == 105) ? 100 : s + 1))
    //   i' = i + 1
    // Reachable states from entry: s ∈ {0, 1} forever (100% SAFE, never hits 105!).
    // Unreachable cycle: 100 -> 101 -> 102 -> 103 -> 104 -> 105 -> 100 produces a CTI for all k <= 4!
    // k-induction MUST return INDUCTION_FAILED / UNKNOWN — NEVER VIOLATION and NEVER PROVEN!
    let ir_cti = make_compute_ir(
        "b_neg1_unreachable_cti",
        [32, 1, 1],
        vec![buf_u32("out_buf", 0, 16)],
        vec![],
        vec![
            blk(
                "bb_entry",
                vec![],
                None,
                vec![inst(
                    Some("tid"),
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
                vec![
                    PhiNode {
                        result: "i".into(),
                        ty: u32_ty(),
                        incomings: vec![
                            PhiIncoming {
                                block: "bb_entry".into(),
                                value: ValueRef::const_u32(0),
                            },
                            PhiIncoming {
                                block: "bb_body".into(),
                                value: ValueRef::ssa("i_next"),
                            },
                        ],
                        provenance_id: None,
                    },
                    PhiNode {
                        result: "s".into(),
                        ty: u32_ty(),
                        incomings: vec![
                            PhiIncoming {
                                block: "bb_entry".into(),
                                value: ValueRef::const_u32(0),
                            },
                            PhiIncoming {
                                block: "bb_body".into(),
                                value: ValueRef::ssa("s_next"),
                            },
                        ],
                        provenance_id: None,
                    },
                ],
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
                        rhs: ValueRef::const_u32(1024),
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
                        Some("safe_idx"),
                        Some(u32_ty()),
                        IrOp::BitAnd {
                            lhs: ValueRef::ssa("i"),
                            rhs: ValueRef::const_u32(15),
                        },
                    ),
                    inst(
                        Some("is_bad"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::Eq,
                            lhs: ValueRef::ssa("s"),
                            rhs: ValueRef::const_u32(105),
                        },
                    ),
                    inst(
                        Some("idx"),
                        Some(u32_ty()),
                        IrOp::Select {
                            cond: ValueRef::ssa("is_bad"),
                            true_val: ValueRef::const_u32(999),
                            false_val: ValueRef::ssa("safe_idx"),
                        },
                    ),
                    inst(
                        None,
                        None,
                        IrOp::StoreResource {
                            resource_id: "out_buf".into(),
                            index: ValueRef::ssa("idx"),
                            component: None,
                            value: ValueRef::ssa("tid"),
                            write_mask: 0x1,
                        },
                    ),
                    inst(
                        Some("s_plus_1"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("s"),
                            rhs: ValueRef::const_u32(1),
                        },
                    ),
                    inst(
                        Some("s_cyc"),
                        Some(u32_ty()),
                        IrOp::Select {
                            cond: ValueRef::ssa("is_bad"),
                            true_val: ValueRef::const_u32(100),
                            false_val: ValueRef::ssa("s_plus_1"),
                        },
                    ),
                    inst(
                        Some("is_s1"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::Eq,
                            lhs: ValueRef::ssa("s"),
                            rhs: ValueRef::const_u32(1),
                        },
                    ),
                    inst(
                        Some("s_mid"),
                        Some(u32_ty()),
                        IrOp::Select {
                            cond: ValueRef::ssa("is_s1"),
                            true_val: ValueRef::const_u32(0),
                            false_val: ValueRef::ssa("s_cyc"),
                        },
                    ),
                    inst(
                        Some("is_s0"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::Eq,
                            lhs: ValueRef::ssa("s"),
                            rhs: ValueRef::const_u32(0),
                        },
                    ),
                    inst(
                        Some("s_next"),
                        Some(u32_ty()),
                        IrOp::Select {
                            cond: ValueRef::ssa("is_s0"),
                            true_val: ValueRef::const_u32(1),
                            false_val: ValueRef::ssa("s_mid"),
                        },
                    ),
                    inst(
                        Some("i_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("i"),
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
    );

    let out_cti =
        run_pass3_core_ir_with_options(&ir_cti, None, None, &disp, flags_b()).expect("cti pass3");
    assert_eq!(
        agg_verdict(&out_cti.obligations),
        Verdict::Unknown,
        "unreachable CTI MUST stay UNKNOWN (never VIOLATION, never PROVEN)"
    );
    assert!(out_cti
        .obligations
        .iter()
        .all(|o| o.verdict() != Verdict::Violation));
    assert_eq!(out_cti.k_induction_stats.loops_induction_failed_cti, 1);
    assert_eq!(out_cti.k_induction_stats.loops_base_violation, 0);
    assert!(out_cti
        .k_induction_stats
        .decisions
        .iter()
        .any(|d| d.status == KInductionStatus::InductionFailed));

    // 1b. External opaque LUT semantic gap inside deep loop: MUST NOT be falsely inducted to PROVEN!
    let ir_lut = make_compute_ir(
        "b_neg1_opaque_lut_excluded",
        [32, 1, 1],
        vec![buf_u32("out_buf", 0, 1024)],
        vec![],
        vec![
            blk(
                "bb_entry",
                vec![],
                None,
                vec![],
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
                            value: ValueRef::const_u32(0),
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
                        rhs: ValueRef::const_u32(1024),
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
                        Some("lut_idx"),
                        Some(u32_ty()),
                        IrOp::Opaque {
                            op_name: "external_lut_lookup".into(),
                            operands: vec![ValueRef::ssa("i")],
                            has_side_effects: false,
                            reason: "external LUT table contents not modeled".into(),
                        },
                    ),
                    inst(
                        None,
                        None,
                        IrOp::StoreResource {
                            resource_id: "out_buf".into(),
                            index: ValueRef::ssa("lut_idx"),
                            component: None,
                            value: ValueRef::ssa("i"),
                            write_mask: 0x1,
                        },
                    ),
                    inst(
                        Some("i_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("i"),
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
    );
    let out_lut =
        run_pass3_core_ir_with_options(&ir_lut, None, None, &disp, flags_b()).expect("lut pass3");
    assert_eq!(agg_verdict(&out_lut.obligations), Verdict::Unknown);
    assert_eq!(out_lut.k_induction_stats.loops_proven_inductive, 0);
}

#[test]
fn b_neg2_real_step1_and_deep_iteration_oob_report_violation() {
    let disp = z3_dispatcher(None);

    // 2a. Real step-0 / step-1 OOB in deep `0..1024` loop: writes `out_buf[i + 100]` on `len = 100`
    let ir_step1 = make_compute_ir(
        "b_neg2_step1_oob",
        [32, 1, 1],
        vec![buf_u32("out_buf", 0, 100)],
        vec![],
        vec![
            blk(
                "bb_entry",
                vec![],
                None,
                vec![],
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
                            value: ValueRef::const_u32(0),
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
                        rhs: ValueRef::const_u32(1024),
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
                        Some("idx"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("i"),
                            rhs: ValueRef::const_u32(100),
                        },
                    ),
                    inst(
                        None,
                        None,
                        IrOp::StoreResource {
                            resource_id: "out_buf".into(),
                            index: ValueRef::ssa("idx"),
                            component: None,
                            value: ValueRef::ssa("i"),
                            write_mask: 0x1,
                        },
                    ),
                    inst(
                        Some("i_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("i"),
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
    );
    let out_s1 =
        run_pass3_core_ir_with_options(&ir_step1, None, None, &disp, flags_b()).expect("step1 oob");
    assert_eq!(agg_verdict(&out_s1.obligations), Verdict::Violation);
    assert_eq!(out_s1.k_induction_stats.loops_base_violation, 1);

    // 2b. Deep iteration-512 OOB in `0..1024` counted loop (`buf_len = 512`)
    let ir_deep512 = make_counted_deep_loop_ir("b_neg2_deep_iter512_oob", 1024, 512);
    let out_512 = run_pass3_core_ir_with_options(&ir_deep512, None, None, &disp, flags_b())
        .expect("deep512 oob");
    assert_eq!(agg_verdict(&out_512.obligations), Verdict::Violation);
    assert_eq!(out_512.k_induction_stats.loops_base_violation, 1);

    // 2c. Deep iteration-48 OOB in non-affine loop (Select triggers OOB specifically at `i == 48`)
    let ir_deep48 = make_compute_ir(
        "b_neg2_deep_iter48_nonaffine_oob",
        [32, 1, 1],
        vec![buf_u32("out_buf", 0, 16)],
        vec![],
        vec![
            blk(
                "bb_entry",
                vec![],
                None,
                vec![],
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
                            value: ValueRef::const_u32(0),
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
                        rhs: ValueRef::const_u32(128),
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
                        Some("hit48"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::Eq,
                            lhs: ValueRef::ssa("i"),
                            rhs: ValueRef::const_u32(48),
                        },
                    ),
                    inst(
                        Some("safe_slot"),
                        Some(u32_ty()),
                        IrOp::BitAnd {
                            lhs: ValueRef::ssa("i"),
                            rhs: ValueRef::const_u32(15),
                        },
                    ),
                    inst(
                        Some("idx"),
                        Some(u32_ty()),
                        IrOp::Select {
                            cond: ValueRef::ssa("hit48"),
                            true_val: ValueRef::const_u32(99),
                            false_val: ValueRef::ssa("safe_slot"),
                        },
                    ),
                    inst(
                        None,
                        None,
                        IrOp::StoreResource {
                            resource_id: "out_buf".into(),
                            index: ValueRef::ssa("idx"),
                            component: None,
                            value: ValueRef::ssa("i"),
                            write_mask: 0x1,
                        },
                    ),
                    inst(
                        Some("i_next"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("i"),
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
    );
    let out_48 = run_pass3_core_ir_with_options(&ir_deep48, None, None, &disp, flags_b())
        .expect("deep48 oob");
    assert_eq!(agg_verdict(&out_48.obligations), Verdict::Violation);
    assert_eq!(out_48.k_induction_stats.loops_base_violation, 1);

    // 2d. Nested `64 x 64` deep OOB at `o = 48, j = 63` (`buf_len = 3100 < 4096`)
    let ir_nested_oob = make_nested_deep_loop_ir("b_neg2_nested_oob", 64, 64, 3100);
    let out_noob = run_pass3_core_ir_with_options(&ir_nested_oob, None, None, &disp, flags_b())
        .expect("nested oob");
    assert_eq!(agg_verdict(&out_noob.obligations), Verdict::Violation);
    assert!(out_noob.k_induction_stats.loops_base_violation >= 1);
}

#[test]
fn barrier_induction_receipts_are_deterministic() {
    let ir = make_deep_64stage_butterfly_ir("barrier_determinism_unit");
    let ir_sha = ir.canonical_sha256().expect("ir sha");

    for (label, flags) in [("off_off", flags_off()), ("c2_plus_b", flags_c2_b())] {
        let mut serialized = Vec::new();
        for _ in 0..2 {
            let disp = z3_dispatcher(None);
            let (p2_obs, p2_sep, p2_sym, p2_kind) =
                run_pass2_core_ir_with_options(&ir, None, &disp, flags).expect("p2");
            let p3 = run_pass3_core_ir_with_options(&ir, None, None, &disp, flags).expect("p3");
            let mut sep = p2_sep;
            sep.merge_from(&p3.sep_heap_stats);
            let mut sym = p2_sym;
            sym.merge_from(&p3.symmetry_stats);
            let mut kind = p2_kind;
            kind.merge_from(&p3.k_induction_stats);
            let mut all_obs = p2_obs;
            all_obs.extend(p3.obligations);

            let receipt = EvidenceReceipt::new(
                ir.unit_id.clone(),
                ReceiptInputs {
                    ir_sha256: ir_sha.clone(),
                    compare_ir_sha256: None,
                    contract_sha256: None,
                    vacuity_checked: false,
                    vacuity_sat: None,
                    extra_artifacts: BTreeMap::new(),
                },
                "core_ssa_ir",
                all_obs,
                true,
            )
            .with_heap_symmetry_telemetry(flags, disp.solve_calls(), sep, sym)
            .with_barrier_induction_telemetry(p3.barrier_perm_stats, kind);

            serialized.push(to_canonical_json_string(&receipt).expect("canonical json"));
        }
        if flags.enable_barrier_perm {
            let parsed: serde_json::Value = serde_json::from_str(&serialized[0]).unwrap();
            fn leaves(v: &serde_json::Value, path: String, out: &mut Vec<String>) {
                match v {
                    serde_json::Value::Array(a) if !a.is_empty() => {
                        for (i, item) in a.iter().enumerate() {
                            leaves(item, format!("{path}/{i}"), out);
                        }
                    }
                    serde_json::Value::Object(map) => {
                        for (key, item) in map {
                            leaves(item, format!("{path}/{key}"), out);
                        }
                    }
                    _ => out.push(path),
                }
            }
            let digest = receipt_digest_without_timing(serialized[0].as_bytes()).unwrap();
            let mut paths = Vec::new();
            for key in ["engine_flags", "barrier_perm_stats", "k_induction_stats"] {
                leaves(&parsed[key], format!("/{key}"), &mut paths);
            }
            for key in ["barrier_perm_stats", "k_induction_stats"] {
                assert!(!parsed[key]["decisions"].as_array().unwrap().is_empty());
            }
            for p in paths {
                let mut altered = parsed.clone();
                *altered.pointer_mut(&p).unwrap() = serde_json::json!({"mutation":true});
                assert_ne!(
                    digest,
                    receipt_digest_without_timing(&serde_json::to_vec(&altered).unwrap()).unwrap(),
                    "{p}"
                );
            }
        }
        assert_eq!(
            serialized[0], serialized[1],
            "deterministic receipt must be byte-identical under {label}"
        );
    }
}

#[test]
fn c2_checked_byte_ranges_wrap_and_partial_width_race() {
    for partial in [true, false] {
        let mut ir = make_butterfly_shader("byte_alias");
        let code = &mut ir.functions[0].blocks[0].instructions;
        if partial {
            if let IrOp::StoreShared { value, .. } = &mut code[2].op {
                *value = ValueRef::ConstInt {
                    value: 0,
                    width: 64,
                    signed: false,
                };
            }
        } else {
            code[1].op = IrOp::IAdd {
                lhs: ValueRef::ssa("tid"),
                rhs: ValueRef::const_u32(0x4000_0001),
            };
        }
        let d = z3_dispatcher(None);
        let out = run_pass3_core_ir_with_options(&ir, None, None, &d, flags_c2()).unwrap();
        assert!(out
            .obligations
            .iter()
            .any(|o| o.check_id == "pass3.race.workgroup" && o.verdict() == Verdict::Violation));
    }
}

#[test]
fn c2_invalid_shadowed_precondition_hash_and_barrier_semantics() {
    let ir = make_butterfly_shader("butterfly_mutations");
    let raw = include_str!("../../../contracts/butterfly_tile_perm.json");
    let mut bc = parse_and_validate_barrier_contract_json(raw).unwrap();
    let doubled = bc.barriers[0].pre_permissions[0].clone();
    bc.barriers[0].pre_permissions.push(doubled);
    let d = z3_dispatcher(None);
    let out = run_pass3_core_ir_with_options(&ir, None, Some(&bc), &d, flags_c2()).unwrap();
    assert_eq!(out.barrier_perm_stats.perm_conservation_failures, 1);
    assert_eq!(agg_verdict(&out.obligations), Verdict::Violation);
    for artifact in [true, false] {
        let mut bad = bc.clone();
        let digest = if artifact {
            &mut bad.expected_artifact_sha256
        } else {
            &mut bad.expected_ir_sha256
        };
        *digest = Some("a".repeat(64));
        assert!(bind_barrier_contract_to_ir(&ir, &bad).is_err());
    }
    for (exec, mem, sem) in [
        ("Subgroup", "Workgroup", 0x108),
        ("Workgroup", "Subgroup", 0x108),
        ("Workgroup", "Workgroup", 8),
        ("Workgroup", "Workgroup", 0x106),
    ] {
        let mut mutated = ir.clone();
        mutated.functions[0].blocks[0].instructions[4].op = IrOp::ControlBarrier {
            exec_scope: exec.into(),
            mem_scope: mem.into(),
            semantics: sem,
        };
        let out =
            run_pass3_core_ir_with_options(&mutated, None, Some(&bc), &d, flags_c2()).unwrap();
        assert_eq!(out.barrier_perm_stats.perm_redistributions_applied, 0);
        assert!(out.barrier_perm_stats.dynamic_barriers_sync_rejected >= 1);
    }
}

#[test]
fn b_zero_trips_wrapping_counter_and_signed_guard() {
    let d = z3_dispatcher(None);
    for (start, limit, stride, pred, expected) in [
        (0, 0, 1, CmpPred::ULt, Verdict::Proven),
        (u32::MAX - 1, u32::MAX, 2, CmpPred::ULt, Verdict::Violation),
        (0, 0x8000_0000, 1, CmpPred::SLt, Verdict::Proven),
    ] {
        let mut ir = make_counted_deep_loop_ir("bv_edges", limit, 1);
        let blocks = &mut ir.functions[0].blocks;
        blocks[1].phis[0].incomings[0].value = ValueRef::const_u32(start);
        if let IrOp::ICmp { pred: p, .. } = &mut blocks[1].instructions[0].op {
            *p = pred;
        }
        if let IrOp::IAdd { rhs, .. } = &mut blocks[2].instructions[1].op {
            *rhs = ValueRef::const_u32(stride);
        }
        if start > 0 {
            blocks[2].instructions.insert(
                0,
                inst(
                    Some("dist"),
                    Some(u32_ty()),
                    IrOp::ISub {
                        lhs: ValueRef::ssa("i"),
                        rhs: ValueRef::const_u32(start),
                    },
                ),
            );
            if let IrOp::StoreResource { index, .. } = &mut blocks[2].instructions[1].op {
                *index = ValueRef::ssa("dist");
            }
        }
        let out = run_pass3_core_ir_with_options(&ir, None, None, &d, flags_b()).unwrap();
        assert_eq!(agg_verdict(&out.obligations), expected);
    }
}

#[test]
fn b_nested_prior_writes_cannot_be_replaced_by_entry_memory() {
    let d = z3_dispatcher(None);
    for local in [false, true] {
        let mut ir = make_nested_deep_loop_ir("nested_history", 64, 64, 4096);
        let mut state = buf_u32("state", 1, 1);
        if local {
            state.kind = ResourceKind::Other;
            state.set_or_space = 99;
        }
        ir.resources.push(state);
        let body = &mut ir.functions[0]
            .blocks
            .iter_mut()
            .find(|b| b.id == "bb_inner_body")
            .unwrap()
            .instructions;
        body.insert(
            0,
            inst(
                Some("from_prior"),
                Some(u32_ty()),
                IrOp::LoadResource {
                    resource_id: "state".into(),
                    index: ValueRef::const_u32(0),
                    component: None,
                    bounds_checked: false,
                },
            ),
        );
        if let IrOp::StoreResource { index, .. } = &mut body[2].op {
            *index = ValueRef::ssa("from_prior");
        }
        body.push(inst(
            None,
            None,
            IrOp::StoreResource {
                resource_id: "state".into(),
                index: ValueRef::const_u32(0),
                component: None,
                write_mask: 1,
                value: ValueRef::const_u32(4096),
            },
        ));
        // First access is safe, the next reads the previous iteration's OOB value.
        ir.functions[0].blocks[0].instructions.push(inst(
            None,
            None,
            IrOp::StoreResource {
                resource_id: "state".into(),
                index: ValueRef::const_u32(0),
                component: None,
                write_mask: 1,
                value: ValueRef::const_u32(0),
            },
        ));
        let out = run_pass3_core_ir_with_options(&ir, None, None, &d, flags_b()).unwrap();
        assert_eq!(agg_verdict(&out.obligations), Verdict::Unknown);
        assert_eq!(out.k_induction_stats.loops_base_violation, 0);
    }
}

#[test]
fn b_shared_rounds_need_a_proved_phase_boundary() {
    let mut ir = make_deep_64stage_butterfly_ir("cross_round");
    ir.functions[0].blocks[2].instructions.retain(|i| {
        !matches!(
            i.op,
            IrOp::ControlBarrier { .. } | IrOp::LoadShared { .. } | IrOp::StoreResource { .. }
        )
    });
    let body = &mut ir.functions[0].blocks[2].instructions;
    body.retain(
        |i| !matches!(&i.op, IrOp::StoreShared { index, .. } if *index == ValueRef::ssa("tid_hi")),
    );
    for instruction in body.iter_mut() {
        if let IrOp::StoreShared { index, .. } = &mut instruction.op {
            *index = ValueRef::ssa("round_address");
        }
    }
    let addresses = [
        (
            "bank_bit",
            IrOp::BitAnd {
                lhs: ValueRef::ssa("stage"),
                rhs: ValueRef::const_u32(1),
            },
        ),
        (
            "bank",
            IrOp::IMul {
                lhs: ValueRef::ssa("bank_bit"),
                rhs: ValueRef::const_u32(64),
            },
        ),
        (
            "flip_bit",
            IrOp::BitAnd {
                lhs: ValueRef::ssa("stage"),
                rhs: ValueRef::const_u32(2),
            },
        ),
        (
            "permuted",
            IrOp::BitXor {
                lhs: ValueRef::ssa("tid"),
                rhs: ValueRef::ssa("flip_bit"),
            },
        ),
        (
            "round_address",
            IrOp::IAdd {
                lhs: ValueRef::ssa("bank"),
                rhs: ValueRef::ssa("permuted"),
            },
        ),
    ];
    body.splice(
        0..0,
        addresses
            .into_iter()
            .map(|(name, op)| inst(Some(name), Some(u32_ty()), op)),
    );
    for flags in [flags_b(), flags_c2_b()] {
        let d = z3_dispatcher(None);
        let out = run_pass3_core_ir_with_options(&ir, None, None, &d, flags).unwrap();
        assert!(out
            .obligations
            .iter()
            .any(|o| o.verdict() == Verdict::Unknown
                && o.detail.as_deref().is_some_and(|s| s.contains("window"))));
    }
}

#[test]
fn c2_opaque_shared_value_used_as_address_stays_unknown() {
    let mut ir = make_butterfly_shader("indirect_shared_address");
    let code = &mut ir.functions[0].blocks[0].instructions;
    for instruction in code {
        if let IrOp::StoreResource { index, .. } = &mut instruction.op {
            *index = ValueRef::ssa("r1");
        }
    }
    let dispatcher = z3_dispatcher(None);
    let out = run_pass3_core_ir_with_options(&ir, None, None, &dispatcher, flags_c2()).unwrap();
    assert_eq!(agg_verdict(&out.obligations), Verdict::Unknown);
    assert!(out
        .obligations
        .iter()
        .any(|o| o.check_id.contains("oob") && o.verdict() == Verdict::Unknown));
}

#[test]
fn c2_shared_store_width_uses_the_owning_ssa_function() {
    let mut ir = make_butterfly_shader("scoped_store_width");
    let mut helper = ir.functions[0].clone();
    helper.id = "unused_helper".into();
    helper.name = "unused_helper".into();
    helper.is_entry = false;
    let code = &mut ir.functions[0].blocks[0].instructions;
    if let IrOp::StoreShared { value, .. } = &mut code[2].op {
        *value = ValueRef::ssa("stored");
    }
    let define = |width| {
        inst(
            Some("stored"),
            Some(IrType::Int {
                width,
                signed: false,
            }),
            IrOp::IAdd {
                lhs: ValueRef::ConstInt {
                    width,
                    value: 0,
                    signed: false,
                },
                rhs: ValueRef::ConstInt {
                    width,
                    value: 1,
                    signed: false,
                },
            },
        )
    };
    code.insert(0, define(64));
    helper.blocks[0].instructions.insert(0, define(32));
    ir.functions.insert(0, helper);
    let dispatcher = z3_dispatcher(None);
    let out = run_pass3_core_ir_with_options(&ir, None, None, &dispatcher, flags_c2()).unwrap();
    assert!(out
        .obligations
        .iter()
        .any(|o| o.check_id == "pass3.race.workgroup" && o.verdict() == Verdict::Violation));
}

#[test]
fn c2_lane_restricted_host_contract_cannot_certify_group_rendezvous() {
    let ir = make_butterfly_shader("restricted_group");
    let contract = parse_and_validate_domain_contract(
        &serde_json::json!({
            "schema_version": DOMAIN_CONTRACT_SCHEMA_VERSION, "contract_set_id":"lane_subset",
            "symbols":[{"name":"tid_x","ty":"u32","host_verified":true}],
            "contracts":[{"contract_id":"first","expression":"tid_x == 0",
                "smt2_expr":"(= tid_x #x00000000)","host_verified":true}],
            "vacuity_guard":{"required":true,"canonical_witness":{"tid_x":0}}
        })
        .to_string(),
    )
    .unwrap();
    let d = z3_dispatcher(None);
    let out = run_pass3_core_ir_with_options(&ir, Some(&contract), None, &d, flags_c2()).unwrap();
    assert_eq!(out.barrier_perm_stats.perm_redistributions_applied, 0);
    assert!(out
        .obligations
        .iter()
        .any(|o| o.verdict() == Verdict::Unknown
            && o.detail
                .as_deref()
                .is_some_and(|s| s.contains("physical workgroup"))));
}

#[test]
fn c2_opaque_branch_reconverges_only_with_both_live_edges() {
    for early_return in [false, true] {
        let join = || IrTerminator::Branch {
            target: "join".into(),
        };
        let mut ir = make_butterfly_shader("opaque_postdominator");
        let code = vec![
            inst(
                Some("r"),
                Some(u32_ty()),
                IrOp::LoadShared {
                    shared_id: "gsData".into(),
                    index: ValueRef::const_u32(0),
                    member_indices: vec![],
                },
            ),
            inst(
                Some("p"),
                Some(IrType::Bool),
                IrOp::ICmp {
                    pred: CmpPred::Ne,
                    lhs: ValueRef::ssa("r"),
                    rhs: ValueRef::const_u32(0),
                },
            ),
        ];
        ir.functions[0].blocks = vec![
            blk(
                "entry",
                vec![],
                None,
                code,
                IrTerminator::CondBranch {
                    cond: ValueRef::ssa("p"),
                    true_target: "yes".into(),
                    false_target: "no".into(),
                },
            ),
            blk("yes", vec![], None, vec![], join()),
            blk(
                "no",
                vec![],
                None,
                vec![],
                if early_return {
                    IrTerminator::Return { value: None }
                } else {
                    join()
                },
            ),
            blk(
                "join",
                vec![],
                None,
                vec![
                    wg_barrier(),
                    inst(
                        None,
                        None,
                        IrOp::StoreShared {
                            shared_id: "gsData".into(),
                            index: ValueRef::const_u32(0),
                            value: ValueRef::const_u32(0),
                            member_indices: vec![],
                        },
                    ),
                ],
                IrTerminator::Return { value: None },
            ),
        ];
        let d = z3_dispatcher(None);
        let out = run_pass3_core_ir_with_options(&ir, None, None, &d, flags_c2()).unwrap();
        assert_eq!(
            out.barrier_perm_stats.dynamic_barriers_sync_proven,
            u64::from(!early_return)
        );
        assert_eq!(
            out.barrier_perm_stats.dynamic_barriers_sync_rejected,
            u64::from(early_return)
        );
    }
}

fn all_engines() -> EngineFeatureFlags {
    EngineFeatureFlags {
        enable_sep_heap: true,
        enable_symmetry: true,
        enable_barrier_perm: true,
        enable_k_induction: true,
        ..Default::default()
    }
}

#[test]
fn heap_and_permissions_use_the_same_cross_barrier_bytes() {
    let d = z3_dispatcher(None);
    for (member, expected) in [(6, Verdict::Proven), (7, Verdict::Violation)] {
        let mut shared = shared_u32("tile", 2);
        shared.elem_type = IrType::Vector {
            elem: Box::new(u32_ty()),
            len: 8,
        };
        shared.byte_size = Some(64);
        // Element 1 starts at byte 32. The high word of the 8-byte store at
        // byte 28 overwrites it, while the same store at byte 24 leaves it intact.
        let code = vec![
            inst(
                None,
                None,
                IrOp::StoreShared {
                    shared_id: "tile".into(),
                    index: ValueRef::const_u32(1),
                    member_indices: vec![0],
                    value: ValueRef::const_u32(0),
                },
            ),
            wg_barrier(),
            inst(
                None,
                None,
                IrOp::StoreShared {
                    shared_id: "tile".into(),
                    index: ValueRef::const_u32(0),
                    member_indices: vec![member],
                    value: ValueRef::ConstInt {
                        width: 64,
                        signed: false,
                        value: 1i64 << 32,
                    },
                },
            ),
            inst(
                Some("index"),
                Some(u32_ty()),
                IrOp::LoadShared {
                    shared_id: "tile".into(),
                    index: ValueRef::const_u32(1),
                    member_indices: vec![0],
                },
            ),
            inst(
                None,
                None,
                IrOp::StoreResource {
                    resource_id: "out".into(),
                    index: ValueRef::ssa("index"),
                    component: None,
                    value: ValueRef::const_u32(0),
                    write_mask: 1,
                },
            ),
        ];
        let ir = make_compute_ir(
            "physical_bytes",
            [1, 1, 1],
            vec![buf_u32("out", 0, 1)],
            vec![shared],
            vec![blk(
                "entry",
                vec![],
                None,
                code,
                IrTerminator::Return { value: None },
            )],
        );
        let out = run_pass3_core_ir_with_options(&ir, None, None, &d, all_engines()).unwrap();
        assert_eq!(
            agg_verdict(&out.obligations),
            expected,
            "{:?}",
            out.obligations
        );
    }
}

#[test]
fn peer_overlap_requires_a_workgroup_rendezvous() {
    let d = z3_dispatcher(None);
    for (barrier, expected) in [
        (wg_barrier(), Verdict::Proven),
        (mem_barrier_no_sync(), Verdict::Violation),
    ] {
        let code = vec![
            inst(
                Some("tid"),
                Some(u32_ty()),
                IrOp::ReadBuiltin {
                    builtin: BuiltinKind::LocalInvocationId,
                    component: Some(0),
                },
            ),
            inst(
                Some("even"),
                Some(u32_ty()),
                IrOp::IMul {
                    lhs: ValueRef::ssa("tid"),
                    rhs: ValueRef::const_u32(2),
                },
            ),
            inst(
                Some("other_odd"),
                Some(u32_ty()),
                IrOp::BitXor {
                    lhs: ValueRef::ssa("even"),
                    rhs: ValueRef::const_u32(3),
                },
            ),
            inst(
                None,
                None,
                IrOp::StoreShared {
                    shared_id: "tile".into(),
                    index: ValueRef::ssa("even"),
                    member_indices: vec![],
                    value: ValueRef::ConstInt {
                        value: 0,
                        width: 64,
                        signed: false,
                    },
                },
            ),
            barrier,
            inst(
                None,
                None,
                IrOp::StoreShared {
                    shared_id: "tile".into(),
                    index: ValueRef::ssa("other_odd"),
                    member_indices: vec![],
                    value: ValueRef::const_u32(0),
                },
            ),
        ];
        let ir = make_compute_ir(
            "peer_bytes",
            [2, 1, 1],
            vec![],
            vec![shared_u32("tile", 4)],
            vec![blk(
                "entry",
                vec![],
                None,
                code,
                IrTerminator::Return { value: None },
            )],
        );
        let out = run_pass3_core_ir_with_options(&ir, None, None, &d, all_engines()).unwrap();
        assert_eq!(agg_verdict(&out.obligations), expected);
    }
}

#[test]
fn induction_preserves_loop_carried_view_aliasing() {
    let d = z3_dispatcher(None);
    for (alias_write, expected) in [(false, Verdict::Proven), (true, Verdict::Unknown)] {
        let mut ir = make_counted_deep_loop_ir("loop_carried_views", 1024, 1);
        ir.resources[0].kind = ResourceKind::StructuredBufferSrv;
        ir.resources[0].writable = false;
        let mut view = buf_u32("srv", 1, 1);
        view.kind = ResourceKind::StructuredBufferSrv;
        view.writable = false;
        ir.resources.push(view);
        ir.resources.push(buf_u32("uav", 2, 1));
        let load = |id| {
            inst(
                Some(id),
                Some(u32_ty()),
                IrOp::LoadResource {
                    resource_id: "srv".into(),
                    index: ValueRef::const_u32(0),
                    component: None,
                    bounds_checked: false,
                },
            )
        };
        let blocks = &mut ir.functions[0].blocks;
        blocks[0].instructions.push(load("entry_value"));
        let body = &mut blocks[2].instructions;
        body[0] = inst(
            Some("sample"),
            Some(u32_ty()),
            IrOp::LoadResource {
                resource_id: "out_buf".into(),
                index: ValueRef::ssa("index"),
                component: None,
                bounds_checked: false,
            },
        );
        body.splice(
            ..0,
            [
                load("now"),
                inst(
                    Some("same"),
                    Some(IrType::Bool),
                    IrOp::ICmp {
                        pred: CmpPred::Eq,
                        lhs: ValueRef::ssa("now"),
                        rhs: ValueRef::ssa("entry_value"),
                    },
                ),
                inst(
                    Some("index"),
                    Some(u32_ty()),
                    IrOp::Select {
                        cond: ValueRef::ssa("same"),
                        true_val: ValueRef::const_u32(0),
                        false_val: ValueRef::const_u32(1),
                    },
                ),
            ],
        );
        if alias_write {
            body.push(inst(
                None,
                None,
                IrOp::StoreResource {
                    resource_id: "uav".into(),
                    index: ValueRef::const_u32(0),
                    component: None,
                    value: ValueRef::const_u32(7),
                    write_mask: 1,
                },
            ));
        }
        let out = run_pass3_core_ir_with_options(&ir, None, None, &d, all_engines()).unwrap();
        assert_eq!(
            agg_verdict(&out.obligations),
            expected,
            "{:?}",
            out.obligations
        );
    }
}

#[test]
fn asymmetric_deep_loop_races_survive_symmetry_and_epoch_reduction() {
    let d = z3_dispatcher(None);
    for (bad_round, expected) in [
        (None, Verdict::Proven),
        (Some(0), Verdict::Violation),
        (Some(41), Verdict::Unknown),
    ] {
        let mut ir = make_deep_64stage_butterfly_ir("deep_directional_race");
        if let Some(round) = bad_round {
            let body = &mut ir.functions[0].blocks[2].instructions;
            if let IrOp::StoreShared { index, .. } = &mut body[1].op {
                *index = ValueRef::ssa("address");
            }
            body.splice(
                ..0,
                [
                    inst(
                        Some("next_lane"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ValueRef::ssa("tid"),
                            rhs: ValueRef::const_u32(1),
                        },
                    ),
                    inst(
                        Some("bad"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::Eq,
                            lhs: ValueRef::ssa("stage"),
                            rhs: ValueRef::const_u32(round),
                        },
                    ),
                    inst(
                        Some("address"),
                        Some(u32_ty()),
                        IrOp::Select {
                            cond: ValueRef::ssa("bad"),
                            true_val: ValueRef::ssa("next_lane"),
                            false_val: ValueRef::ssa("tid_hi"),
                        },
                    ),
                ],
            );
        }
        let out = run_pass3_core_ir_with_options(&ir, None, None, &d, all_engines()).unwrap();
        assert_eq!(
            agg_verdict(&out.obligations),
            expected,
            "{:?}",
            out.k_induction_stats.decisions
        );
        assert!(out.k_induction_stats.loops_inspected > 0);
    }
}
