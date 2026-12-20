use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use sv_gles_frontend::parse_gles_source;
use sv_ir::*;
use sv_msl_frontend::{parse_msl_source, MslMetadata};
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
        smt_out_dir: std::env::var_os("SV_HEAP_SYMMETRY_EXPORT_DIR").map(Into::into),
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
    functions: Vec<IrFunction>,
) -> CoreSsaIr {
    let entry_id = functions[0].id.clone();
    CoreSsaIr {
        frontier: None,
        schema_version: CORE_SSA_IR_SCHEMA_VERSION.to_string(),
        producer: ProducerInfo {
            name: "heap_symmetry_test".to_string(),
            version: "0.1.0".to_string(),
            frontend_sha256: "0".repeat(64),
            artifact_sha256: "0".repeat(64),
        },
        unit_id: unit_id.to_string(),
        execution_model: ExecutionModel {
            stage: ShaderStage::Cs,
            entry_point: entry_id,
            local_size: Some(local_size),
            wave_size: None,
            fp_model: FpModel::default(),
        },
        resources,
        shared_memory,
        provenance_table: vec![],
        functions,
    }
}

fn u32_buf_resource(id: &str, binding: u32, raw: bool) -> ResourceDecl {
    ResourceDecl {
        reflected_name: None,
        id: id.to_string(),
        name: id.to_string(),
        kind: if raw {
            ResourceKind::RawBufferUav
        } else {
            ResourceKind::StructuredBufferUav
        },
        set_or_space: 0,
        binding_or_slot: binding,
        ty: IrType::Array {
            elem: Box::new(u32_ty()),
            len: Some(64),
            stride: Some(if raw { 1 } else { 4 }),
        },
        byte_size: Some(256),
        element_count: Some(64),
        stride_bytes: Some(if raw { 1 } else { 4 }),
        readable: true,
        writable: true,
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

fn block(
    id: &str,
    structured_control: Option<StructuredControl>,
    instructions: Vec<IrInst>,
    terminator: IrTerminator,
) -> IrBlock {
    IrBlock {
        id: id.to_string(),
        phis: vec![],
        structured_control,
        instructions,
        terminator,
    }
}

fn c_u32(v: i64) -> ValueRef {
    ValueRef::ConstInt {
        value: v,
        width: 32,
        signed: false,
    }
}

fn c_u64(v: i64) -> ValueRef {
    ValueRef::ConstInt {
        value: v,
        width: 64,
        signed: false,
    }
}

fn ssa(id: &str) -> ValueRef {
    ValueRef::Ssa { id: id.to_string() }
}

fn read_tid(axis: u32) -> IrOp {
    IrOp::ReadBuiltin {
        builtin: BuiltinKind::LocalInvocationId,
        component: Some(axis),
    }
}

fn parse_msl_cs(src: &str, local_size: [u32; 3]) -> sv_msl_frontend::MslModule {
    parse_msl_source(
        &format!("#include <metal_stdlib>\nusing namespace metal;\n{src}"),
        "heap_symmetry_test.metal",
        MslMetadata {
            os_target: Some("macos".into()),
            msl_version: Some("2.0".into()),
            fast_math: Some(false),
            local_size: Some(local_size),
            ..Default::default()
        },
    )
    .unwrap()
}

// ===========================================================================
// C1 NEGATIVE CONTROL 1: RAW Non-Commutativity (`a=1; b=a;` vs `b=a; a=1;`)
// ===========================================================================
#[test]
fn c1_neg1_raw_non_commutative_core_ir_msl_gles() {
    let disp = z3_dispatcher();
    let flags_c1 = EngineFeatureFlags {
        enable_sep_heap: true,
        enable_symmetry: false,
        ..Default::default()
    };

    // 1A. Core IR: initial buf[0] = 0; compare `buf[0]=1; buf[1]=buf[0];` vs `buf[1]=buf[0]; buf[0]=1;`
    // Write sets {buf[0]} and {buf[1]} are disjoint, yet RAW exists!
    let mk_ir = |unit: &str, reorder_raw: bool| {
        let mut insns = vec![inst(
            None,
            None,
            IrOp::StoreResource {
                resource_id: "buf0".into(),
                index: c_u32(0),
                component: None,
                write_mask: 0x1,
                value: c_u32(0),
            },
        )];
        if !reorder_raw {
            // a = 1; b = a;
            insns.push(inst(
                None,
                None,
                IrOp::StoreResource {
                    resource_id: "buf0".into(),
                    index: c_u32(0),
                    component: None,
                    write_mask: 0x1,
                    value: c_u32(1),
                },
            ));
            insns.push(inst(
                Some("v_a"),
                Some(u32_ty()),
                IrOp::LoadResource {
                    resource_id: "buf0".into(),
                    index: c_u32(0),
                    component: None,
                    bounds_checked: true,
                },
            ));
            insns.push(inst(
                None,
                None,
                IrOp::StoreResource {
                    resource_id: "buf0".into(),
                    index: c_u32(1),
                    component: None,
                    write_mask: 0x1,
                    value: ssa("v_a"),
                },
            ));
        } else {
            // b = a; a = 1;
            insns.push(inst(
                Some("v_a"),
                Some(u32_ty()),
                IrOp::LoadResource {
                    resource_id: "buf0".into(),
                    index: c_u32(0),
                    component: None,
                    bounds_checked: true,
                },
            ));
            insns.push(inst(
                None,
                None,
                IrOp::StoreResource {
                    resource_id: "buf0".into(),
                    index: c_u32(1),
                    component: None,
                    write_mask: 0x1,
                    value: ssa("v_a"),
                },
            ));
            insns.push(inst(
                None,
                None,
                IrOp::StoreResource {
                    resource_id: "buf0".into(),
                    index: c_u32(0),
                    component: None,
                    write_mask: 0x1,
                    value: c_u32(1),
                },
            ));
        }
        make_compute_ir(
            unit,
            [1, 1, 1],
            vec![u32_buf_resource("buf0", 0, false)],
            vec![],
            vec![IrFunction {
                id: "main".into(),
                name: "main".into(),
                is_entry: true,
                params: vec![],
                return_type: IrType::Void,
                blocks: vec![block(
                    "entry",
                    None,
                    insns,
                    IrTerminator::Return { value: None },
                )],
            }],
        )
    };
    let ir_old = mk_ir("raw_neg1", false);
    let ir_new = mk_ir("raw_neg1", true);
    let (obs, _, _, stats) =
        run_pass4_core_ir_with_flags(&ir_old, &ir_new, None, &disp, flags_c1).unwrap();
    assert_eq!(
        agg_verdict(&obs),
        Verdict::Violation,
        "Core IR RAW must VIOLATION: {obs:?}"
    );
    assert!(
        obs.iter()
            .any(|o| o.verdict() == Verdict::Violation && o.counterexample.is_some()),
        "Core IR RAW VIOLATION must attach a counterexample"
    );
    assert!(stats.enabled);
    assert!(
        stats.dependent_effects_preserved >= 1,
        "expected RAW/WAR/WAW dependent effect preservation, got {stats:?}"
    );

    // 1B. MSL: same RAW violation under `--enable-sep-heap`
    let msl_old = parse_msl_cs(
        "kernel void main0(device uint* buf [[buffer(0)]]) { buf[0] = 0u; buf[0] = 1u; uint t = buf[0]; buf[1] = t; }",
        [1, 1, 1],
    );
    let msl_new = parse_msl_cs(
        "kernel void main0(device uint* buf [[buffer(0)]]) { buf[0] = 0u; uint t = buf[0]; buf[1] = t; buf[0] = 1u; }",
        [1, 1, 1],
    );
    let msl_opts = MslPassOptions {
        unit_id: "msl_raw_neg1".into(),
        dispatch_groups: Some([1, 1, 1]),
        engine_flags: flags_c1,
        ..Default::default()
    };
    let (obs_msl, _, _, stats_msl) =
        run_pass4_msl_with_stats(&msl_old, &msl_new, None, &msl_opts, &disp).unwrap();
    assert_eq!(
        agg_verdict(&obs_msl),
        Verdict::Violation,
        "MSL RAW must VIOLATION: {obs_msl:?}"
    );
    assert!(obs_msl
        .iter()
        .any(|o| o.verdict() == Verdict::Violation && o.counterexample.is_some()));
    assert!(stats_msl.enabled && stats_msl.dependent_effects_preserved >= 1);

    // 1C. GLES: same RAW violation under `--enable-sep-heap`
    let gles_old = parse_gles_source(
        "#version 310 es\nprecision highp int;\nlayout(local_size_x=1) in;\n\
         layout(std430,binding=0) buffer O { uint data[4]; } o;\n\
         void main() { o.data[0] = 0u; o.data[0] = 1u; uint t = o.data[0]; o.data[1] = t; }\n",
        "old.comp",
        ShaderStage::Cs,
    )
    .unwrap();
    let gles_new = parse_gles_source(
        "#version 310 es\nprecision highp int;\nlayout(local_size_x=1) in;\n\
         layout(std430,binding=0) buffer O { uint data[4]; } o;\n\
         void main() { o.data[0] = 0u; uint t = o.data[0]; o.data[1] = t; o.data[0] = 1u; }\n",
        "new.comp",
        ShaderStage::Cs,
    )
    .unwrap();
    let gles_opts = GlesPassOptions {
        unit_id: "gles_raw_neg1".into(),
        dispatch_groups: Some([1, 1, 1]),
        engine_flags: flags_c1,
        ..Default::default()
    };
    let (obs_gles, _, _, stats_gles) =
        run_pass4_gles_with_stats(&gles_old, &gles_new, None, &gles_opts, &disp).unwrap();
    assert_eq!(
        agg_verdict(&obs_gles),
        Verdict::Violation,
        "GLES RAW must VIOLATION: {obs_gles:?}"
    );
    assert!(obs_gles
        .iter()
        .any(|o| o.verdict() == Verdict::Violation && o.counterexample.is_some()));
    assert!(stats_gles.enabled && stats_gles.dependent_effects_preserved >= 1);
}

// ===========================================================================
// C1 NEGATIVE CONTROL 2: Overlapping Bytes (`[0..8)` vs `[4..8)`) & View Alias
// ===========================================================================
#[test]
fn c1_neg2_overlapping_bytes_and_view_aliasing() {
    let disp = z3_dispatcher();
    let flags_c1 = EngineFeatureFlags {
        enable_sep_heap: true,
        enable_symmetry: false,
        ..Default::default()
    };

    // 2A. 64-bit write `[0..8)` vs 32-bit write `[4..8)` swapped on raw byte-addressed UAV
    let mk_overlap_ir = |swap: bool| {
        let w64 = inst(
            None,
            None,
            IrOp::StoreResource {
                resource_id: "raw0".into(),
                index: c_u32(0),
                component: None,
                write_mask: 0x3,
                value: c_u64(0x2222_2222_1111_1111i64),
            },
        );
        let w32 = inst(
            None,
            None,
            IrOp::StoreResource {
                resource_id: "raw0".into(),
                index: c_u32(4),
                component: None,
                write_mask: 0x1,
                value: c_u32(0x9999_9999u32 as i64),
            },
        );
        let insns = if !swap {
            vec![w64, w32]
        } else {
            vec![w32, w64]
        };
        make_compute_ir(
            "c1_neg2_overlap",
            [1, 1, 1],
            vec![u32_buf_resource("raw0", 0, true)],
            vec![],
            vec![IrFunction {
                id: "main".into(),
                name: "main".into(),
                is_entry: true,
                params: vec![],
                return_type: IrType::Void,
                blocks: vec![block(
                    "entry",
                    None,
                    insns,
                    IrTerminator::Return { value: None },
                )],
            }],
        )
    };
    let (obs_ov, _, _, stats_ov) = run_pass4_core_ir_with_flags(
        &mk_overlap_ir(false),
        &mk_overlap_ir(true),
        None,
        &disp,
        flags_c1,
    )
    .unwrap();
    assert_eq!(
        agg_verdict(&obs_ov),
        Verdict::Violation,
        "64b [0..8) vs 32b [4..8) must VIOLATION: {obs_ov:?}"
    );
    assert!(obs_ov
        .iter()
        .any(|o| o.verdict() == Verdict::Violation && o.counterexample.is_some()));
    assert!(
        stats_ov.dependent_effects_preserved >= 1,
        "expected overlap dependent-effect preservation, got {stats_ov:?}"
    );

    // 2B. 64-bit write `[0..8)` + 32-bit read `[4..8)` cross-reordering
    let mk_overlap_rw = |swap: bool| {
        let w64 = inst(
            None,
            None,
            IrOp::StoreResource {
                resource_id: "raw0".into(),
                index: c_u32(0),
                component: None,
                write_mask: 0x3,
                value: c_u64(0x5555_5555_1111_1111i64),
            },
        );
        let r32 = inst(
            Some("hi"),
            Some(u32_ty()),
            IrOp::LoadResource {
                resource_id: "raw0".into(),
                index: c_u32(4),
                component: None,
                bounds_checked: true,
            },
        );
        let out_hi = inst(
            None,
            None,
            IrOp::StoreResource {
                resource_id: "raw0".into(),
                index: c_u32(8),
                component: None,
                write_mask: 0x1,
                value: ssa("hi"),
            },
        );
        let insns = if !swap {
            vec![w64, r32, out_hi]
        } else {
            vec![r32, out_hi, w64]
        };
        make_compute_ir(
            "c1_neg2_overlap_rw",
            [1, 1, 1],
            vec![u32_buf_resource("raw0", 0, true)],
            vec![],
            vec![IrFunction {
                id: "main".into(),
                name: "main".into(),
                is_entry: true,
                params: vec![],
                return_type: IrType::Void,
                blocks: vec![block(
                    "entry",
                    None,
                    insns,
                    IrTerminator::Return { value: None },
                )],
            }],
        )
    };
    let (obs_rw, _, _, stats_rw) = run_pass4_core_ir_with_flags(
        &mk_overlap_rw(false),
        &mk_overlap_rw(true),
        None,
        &disp,
        flags_c1,
    )
    .unwrap();
    assert_eq!(
        agg_verdict(&obs_rw),
        Verdict::Violation,
        "64b write + 32b overlap read swap must VIOLATION: {obs_rw:?}"
    );
    assert!(
        stats_rw.byte_slice_reconstructions >= 1 || stats_rw.dependent_effects_preserved >= 1,
        "expected byte-slice reconstruction or dependent effect preservation, got {stats_rw:?}"
    );

    // 2C. Symbolic view aliasing (`buf[i]=1; out[0]=buf[j];` vs `out[0]=buf[j]; buf[i]=1;`)
    let msl_alias_old = parse_msl_cs(
        "kernel void main0(device uint* buf [[buffer(0)]], device uint* out [[buffer(1)]], \
         constant uint* idx [[buffer(2)]]) { uint i = idx[0]; uint j = idx[1]; buf[i] = 1u; out[0] = buf[j]; }",
        [1, 1, 1],
    );
    let msl_alias_new = parse_msl_cs(
        "kernel void main0(device uint* buf [[buffer(0)]], device uint* out [[buffer(1)]], \
         constant uint* idx [[buffer(2)]]) { uint i = idx[0]; uint j = idx[1]; out[0] = buf[j]; buf[i] = 1u; }",
        [1, 1, 1],
    );
    let msl_opts = MslPassOptions {
        unit_id: "msl_alias_neg2".into(),
        dispatch_groups: Some([1, 1, 1]),
        engine_flags: flags_c1,
        ..Default::default()
    };
    let (obs_al, _, _, stats_al) =
        run_pass4_msl_with_stats(&msl_alias_old, &msl_alias_new, None, &msl_opts, &disp).unwrap();
    assert_eq!(
        agg_verdict(&obs_al),
        Verdict::Violation,
        "Symbolic alias swap must VIOLATION: {obs_al:?}"
    );
    assert!(obs_al
        .iter()
        .any(|o| o.verdict() == Verdict::Violation && o.counterexample.is_some()));
    assert!(
        stats_al.may_alias_fallbacks >= 1 || stats_al.dependent_effects_preserved >= 1,
        "expected MayAlias fallback on symbolic index aliasing, got {stats_al:?}"
    );
}

// ===========================================================================
// C1 NEGATIVE CONTROL 3: Helper Out-of-Frame Write (Global & `inout`/`thread&`)
// ===========================================================================
#[test]
fn c1_neg3_helper_out_of_frame_write_inout_and_global() {
    let disp = z3_dispatcher();
    let flags_c1 = EngineFeatureFlags {
        enable_sep_heap: true,
        enable_symmetry: false,
        ..Default::default()
    };

    // 3A. Core IR: helper mutates buf0[1] = 99 while buf0[0] = 10 stays in Frame R
    let helper_fn = IrFunction {
        id: "mutate_slot1".into(),
        name: "mutate_slot1".into(),
        is_entry: false,
        params: vec![],
        return_type: IrType::Void,
        blocks: vec![block(
            "h_entry",
            None,
            vec![inst(
                None,
                None,
                IrOp::StoreResource {
                    resource_id: "buf0".into(),
                    index: c_u32(1),
                    component: None,
                    write_mask: 0x1,
                    value: c_u32(99),
                },
            )],
            IrTerminator::Return { value: None },
        )],
    };
    let ir_with_helper = make_compute_ir(
        "c1_neg3_helper",
        [1, 1, 1],
        vec![u32_buf_resource("buf0", 0, false)],
        vec![],
        vec![
            IrFunction {
                id: "main".into(),
                name: "main".into(),
                is_entry: true,
                params: vec![],
                return_type: IrType::Void,
                blocks: vec![block(
                    "entry",
                    None,
                    vec![
                        inst(
                            None,
                            None,
                            IrOp::StoreResource {
                                resource_id: "buf0".into(),
                                index: c_u32(0),
                                component: None,
                                write_mask: 0x1,
                                value: c_u32(10),
                            },
                        ),
                        inst(
                            None,
                            None,
                            IrOp::StoreResource {
                                resource_id: "buf0".into(),
                                index: c_u32(1),
                                component: None,
                                write_mask: 0x1,
                                value: c_u32(20),
                            },
                        ),
                        inst(
                            None,
                            None,
                            IrOp::Call {
                                callee: "mutate_slot1".into(),
                                args: vec![],
                            },
                        ),
                        inst(
                            Some("after_1"),
                            Some(u32_ty()),
                            IrOp::LoadResource {
                                resource_id: "buf0".into(),
                                index: c_u32(1),
                                component: None,
                                bounds_checked: true,
                            },
                        ),
                        inst(
                            None,
                            None,
                            IrOp::StoreResource {
                                resource_id: "buf0".into(),
                                index: c_u32(2),
                                component: None,
                                write_mask: 0x1,
                                value: ssa("after_1"),
                            },
                        ),
                    ],
                    IrTerminator::Return { value: None },
                )],
            },
            helper_fn,
        ],
    );
    let mk_flat_ir = |slot1: i64, slot2: i64| {
        make_compute_ir(
            "c1_neg3_helper",
            [1, 1, 1],
            vec![u32_buf_resource("buf0", 0, false)],
            vec![],
            vec![IrFunction {
                id: "main".into(),
                name: "main".into(),
                is_entry: true,
                params: vec![],
                return_type: IrType::Void,
                blocks: vec![block(
                    "entry",
                    None,
                    vec![
                        inst(
                            None,
                            None,
                            IrOp::StoreResource {
                                resource_id: "buf0".into(),
                                index: c_u32(0),
                                component: None,
                                write_mask: 0x1,
                                value: c_u32(10),
                            },
                        ),
                        inst(
                            None,
                            None,
                            IrOp::StoreResource {
                                resource_id: "buf0".into(),
                                index: c_u32(1),
                                component: None,
                                write_mask: 0x1,
                                value: c_u32(slot1),
                            },
                        ),
                        inst(
                            None,
                            None,
                            IrOp::StoreResource {
                                resource_id: "buf0".into(),
                                index: c_u32(2),
                                component: None,
                                write_mask: 0x1,
                                value: c_u32(slot2),
                            },
                        ),
                    ],
                    IrTerminator::Return { value: None },
                )],
            }],
        )
    };
    let (obs_stale, _, _, stats_h) =
        run_pass4_core_ir_with_flags(&ir_with_helper, &mk_flat_ir(20, 20), None, &disp, flags_c1)
            .unwrap();
    assert_eq!(
        agg_verdict(&obs_stale),
        Verdict::Violation,
        "Helper write must NOT stay stale in Frame R: {obs_stale:?}"
    );
    assert!(obs_stale
        .iter()
        .any(|o| o.verdict() == Verdict::Violation && o.counterexample.is_some()));
    assert!(stats_h.helper_calls_analyzed >= 1);
    assert!(
        stats_h.frame_cells_preserved >= 1,
        "buf0[0] should stay in frame R: {stats_h:?}"
    );
    assert!(
        stats_h.frame_cells_evicted >= 1,
        "buf0[1] must be evicted from frame R: {stats_h:?}"
    );

    let (obs_exact, _, _, _) =
        run_pass4_core_ir_with_flags(&ir_with_helper, &mk_flat_ir(99, 99), None, &disp, flags_c1)
            .unwrap();
    assert_eq!(
        agg_verdict(&obs_exact),
        Verdict::Proven,
        "Helper post-state must match 99: {obs_exact:?}"
    );

    // 3B. MSL: helper mutates BOTH `device uint* dst` and `thread uint& acc`
    let msl_helper = parse_msl_cs(
        "void mutate_dev(device uint* dst, thread uint& acc) { dst[1] = 99u; acc = 77u; }\n\
         kernel void main0(device uint* dst [[buffer(0)]]) { dst[0] = 10u; dst[1] = 20u; uint a = 5u; mutate_dev(dst, a); dst[2] = a; }",
        [1, 1, 1],
    );
    let msl_stale = parse_msl_cs(
        "kernel void main0(device uint* dst [[buffer(0)]]) { dst[0] = 10u; dst[1] = 20u; dst[2] = 5u; }",
        [1, 1, 1],
    );
    let msl_exact = parse_msl_cs(
        "kernel void main0(device uint* dst [[buffer(0)]]) { dst[0] = 10u; dst[1] = 99u; dst[2] = 77u; }",
        [1, 1, 1],
    );
    let msl_opts = MslPassOptions {
        unit_id: "msl_helper_neg3".into(),
        dispatch_groups: Some([1, 1, 1]),
        engine_flags: flags_c1,
        ..Default::default()
    };
    let (obs_m_stale, _, _, stats_m_h) =
        run_pass4_msl_with_stats(&msl_helper, &msl_stale, None, &msl_opts, &disp).unwrap();
    assert_eq!(
        agg_verdict(&obs_m_stale),
        Verdict::Violation,
        "MSL helper out-of-frame write must VIOLATION: {obs_m_stale:?}"
    );
    assert!(stats_m_h.helper_calls_analyzed >= 1);
    assert!(
        stats_m_h.frame_cells_evicted >= 1,
        "MSL helper must evict dst[1]: {stats_m_h:?}"
    );
    let (obs_m_ok, _, _, _) =
        run_pass4_msl_with_stats(&msl_helper, &msl_exact, None, &msl_opts, &disp).unwrap();
    assert_eq!(
        agg_verdict(&obs_m_ok),
        Verdict::Proven,
        "MSL helper exact post-state must PROVEN: {obs_m_ok:?}"
    );

    // 3C. GLES: helper mutates BOTH `inout uint acc` and global SSBO `o.data[1]`
    let gles_helper = parse_gles_source(
        "#version 310 es\nprecision highp int;\nlayout(local_size_x=1) in;\n\
         layout(std430,binding=0) buffer O { uint data[4]; } o;\n\
         void mutate_gles(inout uint acc) { o.data[1] = 99u; acc = 77u; }\n\
         void main() { o.data[0] = 10u; o.data[1] = 20u; uint a = 5u; mutate_gles(a); o.data[2] = a; }\n",
        "h.comp",
        ShaderStage::Cs,
    )
    .unwrap();
    let gles_stale = parse_gles_source(
        "#version 310 es\nprecision highp int;\nlayout(local_size_x=1) in;\n\
         layout(std430,binding=0) buffer O { uint data[4]; } o;\n\
         void main() { o.data[0] = 10u; o.data[1] = 20u; o.data[2] = 5u; }\n",
        "s.comp",
        ShaderStage::Cs,
    )
    .unwrap();
    let gles_exact = parse_gles_source(
        "#version 310 es\nprecision highp int;\nlayout(local_size_x=1) in;\n\
         layout(std430,binding=0) buffer O { uint data[4]; } o;\n\
         void main() { o.data[0] = 10u; o.data[1] = 99u; o.data[2] = 77u; }\n",
        "e.comp",
        ShaderStage::Cs,
    )
    .unwrap();
    let gles_opts = GlesPassOptions {
        unit_id: "gles_helper_neg3".into(),
        dispatch_groups: Some([1, 1, 1]),
        engine_flags: flags_c1,
        ..Default::default()
    };
    let (obs_g_stale, _, _, stats_g_h) =
        run_pass4_gles_with_stats(&gles_helper, &gles_stale, None, &gles_opts, &disp).unwrap();
    assert_eq!(
        agg_verdict(&obs_g_stale),
        Verdict::Violation,
        "GLES helper out-of-frame write must VIOLATION: {obs_g_stale:?}"
    );
    assert!(stats_g_h.helper_calls_analyzed >= 1);
    assert!(
        stats_g_h.frame_cells_evicted >= 1,
        "GLES helper must evict o.data[1]: {stats_g_h:?}"
    );
    let (obs_g_ok, _, _, _) =
        run_pass4_gles_with_stats(&gles_helper, &gles_exact, None, &gles_opts, &disp).unwrap();
    assert_eq!(
        agg_verdict(&obs_g_ok),
        Verdict::Proven,
        "GLES helper exact post-state must PROVEN: {obs_g_ok:?}"
    );
}

// ===========================================================================
// C1 POSITIVE CONTROL: Disjoint Multi-Slot/Strided Reordering, Frame R & Opaque Taint
// ===========================================================================
#[test]
fn c1_pos_disjoint_reordering_frame_passthrough_and_opaque_taint() {
    let disp = z3_dispatcher();
    let flags_off = EngineFeatureFlags::default();
    let flags_c1 = EngineFeatureFlags {
        enable_sep_heap: true,
        enable_symmetry: false,
        ..Default::default()
    };

    // 4A. 8 disjoint slots written in forward vs reverse order + load-after-7-disjoint-writes
    let mk_multi = |reverse: bool| {
        let mut insns = vec![inst(Some("tid"), Some(u32_ty()), read_tid(0))];
        let order: Vec<i64> = if reverse {
            (0..8).rev().collect()
        } else {
            (0..8).collect()
        };
        for slot in order {
            let val_name = format!("v_{slot}");
            insns.push(inst(
                Some(&val_name),
                Some(u32_ty()),
                IrOp::IAdd {
                    lhs: ssa("tid"),
                    rhs: c_u32(slot * 7 + 1),
                },
            ));
            insns.push(inst(
                None,
                None,
                IrOp::StoreResource {
                    resource_id: "buf0".into(),
                    index: c_u32(slot),
                    component: None,
                    write_mask: 0x1,
                    value: ssa(&val_name),
                },
            ));
        }
        // Read slot 0 back (bypassing 7 disjoint writes) and store to slot 8
        insns.push(inst(
            Some("r0"),
            Some(u32_ty()),
            IrOp::LoadResource {
                resource_id: "buf0".into(),
                index: c_u32(0),
                component: None,
                bounds_checked: true,
            },
        ));
        insns.push(inst(
            None,
            None,
            IrOp::StoreResource {
                resource_id: "buf0".into(),
                index: c_u32(8),
                component: None,
                write_mask: 0x1,
                value: ssa("r0"),
            },
        ));
        make_compute_ir(
            "c1_pos_multi",
            [8, 1, 1],
            vec![u32_buf_resource("buf0", 0, false)],
            vec![],
            vec![IrFunction {
                id: "main".into(),
                name: "main".into(),
                is_entry: true,
                params: vec![],
                return_type: IrType::Void,
                blocks: vec![block(
                    "entry",
                    None,
                    insns,
                    IrTerminator::Return { value: None },
                )],
            }],
        )
    };
    let ir_fwd = mk_multi(false);
    let ir_rev = mk_multi(true);
    let (obs_c1, _, _, stats_c1) =
        run_pass4_core_ir_with_flags(&ir_fwd, &ir_rev, None, &disp, flags_c1).unwrap();
    assert_eq!(
        agg_verdict(&obs_c1),
        Verdict::Proven,
        "Disjoint 8-slot reorder must PROVEN: {obs_c1:?}"
    );
    assert!(stats_c1.enabled);
    assert!(
        stats_c1.disjoint_commutations >= 1,
        "expected spatial cell commutations: {stats_c1:?}"
    );
    assert!(
        stats_c1.disjoint_load_bypasses >= 7,
        "expected >=7 disjoint load bypasses: {stats_c1:?}"
    );

    // Quantify DAG slice reduction on load-after-7-disjoint-writes (C1 vs OFF)
    let mut dag_off = SmtDag::new();
    let tr_off = CoreIrSymExec::execute_entry_with_flags(
        &ir_fwd,
        &mut dag_off,
        "s",
        "",
        32,
        flags_off.enable_sep_heap,
    );
    let mut dag_on = SmtDag::new();
    let tr_on = CoreIrSymExec::execute_entry_with_flags(
        &ir_fwd,
        &mut dag_on,
        "s",
        "",
        32,
        flags_c1.enable_sep_heap,
    );
    let mut roots_off = Vec::new();
    for out in tr_off.outputs.values() {
        out.val.flatten_scalars(&mut roots_off);
    }
    let mut roots_on = Vec::new();
    for out in tr_on.outputs.values() {
        out.val.flatten_scalars(&mut roots_on);
    }
    let slice_off = dag_off.collect_slice(&roots_off);
    let slice_on = dag_on.collect_slice(&roots_on);
    assert!(
        slice_on.assertions.len() < slice_off.assertions.len(),
        "C1 must strictly reduce constraint assertions on disjoint load bypass: on={} vs off={}",
        slice_on.assertions.len(),
        slice_off.assertions.len()
    );

    // 4B. Strided symbolic disjointness (`buf[2*tid]` vs `buf[2*tid + 1]`)
    let msl_strided_a = parse_msl_cs(
        "kernel void main0(device uint* dst [[buffer(0)]], uint tid [[thread_position_in_threadgroup]]) \
         { dst[tid * 2u] = tid + 1u; dst[tid * 2u + 1u] = tid + 2u; }",
        [8, 1, 1],
    );
    let msl_strided_b = parse_msl_cs(
        "kernel void main0(device uint* dst [[buffer(0)]], uint tid [[thread_position_in_threadgroup]]) \
         { dst[tid * 2u + 1u] = tid + 2u; dst[tid * 2u] = tid + 1u; }",
        [8, 1, 1],
    );
    let msl_opts = MslPassOptions {
        unit_id: "msl_strided_pos".into(),
        dispatch_groups: Some([1, 1, 1]),
        engine_flags: flags_c1,
        ..Default::default()
    };
    let (obs_str, _, _, stats_str) =
        run_pass4_msl_with_stats(&msl_strided_a, &msl_strided_b, None, &msl_opts, &disp).unwrap();
    assert_eq!(
        agg_verdict(&obs_str),
        Verdict::Proven,
        "Strided disjoint reorder must PROVEN: {obs_str:?}"
    );
    assert!(
        stats_str.disjoint_commutations >= 1,
        "expected strided cell commutation: {stats_str:?}"
    );

    // 4C. opaque dependency taint preservation under C1 (MUST fail closed to UNKNOWN!)
    let ir_opaque = make_compute_ir(
        "c1_pos_opaque_taint",
        [1, 1, 1],
        vec![u32_buf_resource("buf0", 0, false)],
        vec![],
        vec![IrFunction {
            id: "main".into(),
            name: "main".into(),
            is_entry: true,
            params: vec![],
            return_type: IrType::Void,
            blocks: vec![block(
                "entry",
                None,
                vec![
                    inst(
                        Some("opq"),
                        Some(u32_ty()),
                        IrOp::Opaque {
                            op_name: "vendor.special_read".into(),
                            operands: vec![],
                            has_side_effects: false,
                            reason: "unmodeled vendor intrinsic".into(),
                        },
                    ),
                    inst(
                        None,
                        None,
                        IrOp::StoreResource {
                            resource_id: "buf0".into(),
                            index: c_u32(0),
                            component: None,
                            write_mask: 0x1,
                            value: ssa("opq"),
                        },
                    ),
                ],
                IrTerminator::Return { value: None },
            )],
        }],
    );
    let (obs_opq, _, _, _) =
        run_pass4_core_ir_with_flags(&ir_opaque, &ir_opaque, None, &disp, flags_c1).unwrap();
    assert_eq!(
        agg_verdict(&obs_opq),
        Verdict::Unknown,
        "Opaque-tainted heap cell MUST remain UNKNOWN under C1: {obs_opq:?}"
    );
}

// ===========================================================================
// A NEGATIVE CONTROL 1: Directional `tid1 > tid2` Race & Asymmetric Pair
// ===========================================================================
#[test]
fn a_neg1_directional_tid_race_and_asymmetric_pair() {
    let disp = z3_dispatcher();
    let flags_off = EngineFeatureFlags::default();
    let flags_sym = EngineFeatureFlags {
        enable_sep_heap: false,
        enable_symmetry: true,
        ..Default::default()
    };

    // 1A. Direct unit test of `apply_2safety_symmetry_breaking` on directional query (`tid_a == 5 && tid_b == 2`)
    let mut dir_q = SmtQuerySpec::new(
        "dir_tid_a_gt_b",
        "pass3",
        "pass3.race.workgroup",
        "a_neg1_unit",
        vec![
            "(declare-const tid_x_a (_ BitVec 32))".into(),
            "(declare-const tid_x_b (_ BitVec 32))".into(),
        ],
        vec![
            "(bvult tid_x_a #x00000008)".into(),
            "(bvult tid_x_b #x00000008)".into(),
            "(not (= tid_x_a tid_x_b))".into(),
            "(= tid_x_a #x00000005)".into(),
            "(= tid_x_b #x00000002)".into(),
        ],
    );
    let orig_assert_len = dir_q.assertions.len();
    let ctx = TwoSafetySymmetryContext::core_ir("pass3", "pass3.race.workgroup", [8, 1, 1]);
    let dec = apply_2safety_symmetry_breaking(&mut dir_q, &ctx);
    assert!(
        !dec.admissible,
        "directional tid_a>tid_b query must fail admissibility: {dec:?}"
    );
    assert!(!dec.thread_lex_applied);
    assert!(dec.rejection_reason.is_some());
    assert_eq!(
        dir_q.assertions.len(),
        orig_assert_len,
        "rejected query must remain unmodified"
    );
    let res = disp.solve(&dir_q).unwrap();
    assert_eq!(
        res.status,
        SolverStatus::Sat,
        "directional tid_a=5 > tid_b=2 must remain SAT"
    );

    // 1B. Full Pass 3 IR kernel with two asymmetric sites:
    //     if (tid.x == 5) { smem[0] = 1; }   // site 0 (write)
    //     if (tid.x == 2) { v = smem[0]; }   // site 1 (read)
    // Cross-site pair (0 on a, 1 on b) ONLY triggers when tid_a=5 > tid_b=2!
    let ir_dir_race = make_compute_ir(
        "a_neg1_directional_race",
        [8, 1, 1],
        vec![u32_buf_resource("out0", 0, false)],
        vec![shared_u32("smem", 8)],
        vec![IrFunction {
            id: "main".into(),
            name: "main".into(),
            is_entry: true,
            params: vec![],
            return_type: IrType::Void,
            blocks: vec![
                block(
                    "entry",
                    Some(StructuredControl::SelectionMerge {
                        merge_block: "check2".into(),
                    }),
                    vec![
                        inst(Some("tid"), Some(u32_ty()), read_tid(0)),
                        inst(
                            Some("is5"),
                            Some(IrType::Bool),
                            IrOp::ICmp {
                                pred: CmpPred::Eq,
                                lhs: ssa("tid"),
                                rhs: c_u32(5),
                            },
                        ),
                    ],
                    IrTerminator::CondBranch {
                        cond: ssa("is5"),
                        true_target: "write_blk".into(),
                        false_target: "check2".into(),
                    },
                ),
                block(
                    "write_blk",
                    None,
                    vec![inst(
                        None,
                        None,
                        IrOp::StoreShared {
                            shared_id: "smem".into(),
                            index: c_u32(0),
                            member_indices: vec![],
                            value: c_u32(1),
                        },
                    )],
                    IrTerminator::Branch {
                        target: "check2".into(),
                    },
                ),
                block(
                    "check2",
                    Some(StructuredControl::SelectionMerge {
                        merge_block: "exit".into(),
                    }),
                    vec![inst(
                        Some("is2"),
                        Some(IrType::Bool),
                        IrOp::ICmp {
                            pred: CmpPred::Eq,
                            lhs: ssa("tid"),
                            rhs: c_u32(2),
                        },
                    )],
                    IrTerminator::CondBranch {
                        cond: ssa("is2"),
                        true_target: "read_blk".into(),
                        false_target: "exit".into(),
                    },
                ),
                block(
                    "read_blk",
                    None,
                    vec![
                        inst(
                            Some("ld"),
                            Some(u32_ty()),
                            IrOp::LoadShared {
                                shared_id: "smem".into(),
                                index: c_u32(0),
                                member_indices: vec![],
                            },
                        ),
                        inst(
                            None,
                            None,
                            IrOp::StoreResource {
                                resource_id: "out0".into(),
                                index: c_u32(0),
                                component: None,
                                write_mask: 0x1,
                                value: ssa("ld"),
                            },
                        ),
                    ],
                    IrTerminator::Branch {
                        target: "exit".into(),
                    },
                ),
                block("exit", None, vec![], IrTerminator::Return { value: None }),
            ],
        }],
    );

    let (obs_off, _, _) =
        run_pass3_core_ir_with_flags(&ir_dir_race, None, &disp, flags_off).unwrap();
    let (obs_sym, _, sym_stats) =
        run_pass3_core_ir_with_flags(&ir_dir_race, None, &disp, flags_sym).unwrap();
    assert_eq!(agg_verdict(&obs_off), Verdict::Violation);
    assert_eq!(
        agg_verdict(&obs_sym),
        Verdict::Violation,
        "Directional race MUST NOT be missed with symmetry reduction: {obs_sym:?}"
    );
    // Only lane B can be the writer; a triangular enumeration alone loses this race.
    let contract = parse_and_validate_domain_contract(&json!({
        "schema_version": DOMAIN_CONTRACT_SCHEMA_VERSION, "contract_set_id": "reverse",
        "symbols": [{"name":"tid_x_a","ty":"u32"},{"name":"tid_x_b","ty":"u32"}],
        "contracts":[{"contract_id":"lanes","expression":"tid_x_a == 2 && tid_x_b == 5",
            "smt2_expr":"(and (= tid_x_a #x00000002) (= tid_x_b #x00000005))","host_verified":false}],
        "vacuity_guard":{"required":true,"canonical_witness":{"tid_x_a":2,"tid_x_b":5}}
    }).to_string()).unwrap();
    let (reverse, _, _) =
        run_pass3_core_ir_with_flags(&ir_dir_race, Some(&contract), &disp, flags_sym).unwrap();
    assert!(
        reverse
            .iter()
            .any(|o| o.check_id == "pass3.race.workgroup" && o.verdict() == Verdict::Violation),
        "{reverse:?}"
    );
    assert!(sym_stats.enabled);
    assert!(
        sym_stats.rejected_count >= 1,
        "Asymmetric cross-site race query must be rejected by Admissibility: {sym_stats:?}"
    );
}

// ===========================================================================
// A NEGATIVE CONTROL 2: Asymmetric `if (tid.x == 2)` & `tid1`-Only Contract
// ===========================================================================
#[test]
fn a_neg2_asymmetric_tid_branch_and_domain_contract() {
    let disp = z3_dispatcher();
    let flags_off = EngineFeatureFlags::default();
    let flags_sym = EngineFeatureFlags {
        enable_sep_heap: false,
        enable_symmetry: true,
        ..Default::default()
    };

    // 2A. 2D `[4, 4, 1]` shader with `if (tid.x == 2) { barrier(); smem[tid.y] = tid.x; }`
    // Axis permutation `x <-> y` MUST be rejected (`axis_perm_applied_count == 0`), and VIOLATIONs preserved!
    let ir_asym_2d = make_compute_ir(
        "a_neg2_asym_tidx_2d",
        [4, 4, 1],
        vec![],
        vec![shared_u32("smem", 4)],
        vec![IrFunction {
            id: "main".into(),
            name: "main".into(),
            is_entry: true,
            params: vec![],
            return_type: IrType::Void,
            blocks: vec![
                block(
                    "entry",
                    Some(StructuredControl::SelectionMerge {
                        merge_block: "exit".into(),
                    }),
                    vec![
                        inst(Some("tx"), Some(u32_ty()), read_tid(0)),
                        inst(Some("ty"), Some(u32_ty()), read_tid(1)),
                        inst(
                            Some("is2"),
                            Some(IrType::Bool),
                            IrOp::ICmp {
                                pred: CmpPred::Eq,
                                lhs: ssa("tx"),
                                rhs: c_u32(2),
                            },
                        ),
                    ],
                    IrTerminator::CondBranch {
                        cond: ssa("is2"),
                        true_target: "then_b".into(),
                        false_target: "exit".into(),
                    },
                ),
                block(
                    "then_b",
                    None,
                    vec![
                        inst(
                            None,
                            None,
                            IrOp::ControlBarrier {
                                exec_scope: "Workgroup".into(),
                                mem_scope: "Workgroup".into(),
                                semantics: 0x108,
                            },
                        ),
                        inst(
                            None,
                            None,
                            IrOp::StoreShared {
                                shared_id: "smem".into(),
                                index: ssa("ty"),
                                member_indices: vec![],
                                value: ssa("tx"),
                            },
                        ),
                    ],
                    IrTerminator::Branch {
                        target: "exit".into(),
                    },
                ),
                block("exit", None, vec![], IrTerminator::Return { value: None }),
            ],
        }],
    );

    let (p2_off, _, _) = run_pass2_core_ir_with_flags(&ir_asym_2d, None, &disp, flags_off).unwrap();
    let (p2_sym, _, sym2) =
        run_pass2_core_ir_with_flags(&ir_asym_2d, None, &disp, flags_sym).unwrap();
    assert_eq!(agg_verdict(&p2_off), Verdict::Violation);
    assert_eq!(
        agg_verdict(&p2_sym),
        Verdict::Violation,
        "Asymmetric tid.x==2 barrier divergence must VIOLATION"
    );
    assert_eq!(
        sym2.axis_perm_applied_count, 0,
        "Asymmetric tid.x==2 MUST reject workgroup axis permutation: {sym2:?}"
    );

    // 2B. `tid1`-only DomainContract (`(= tid_x_a #x00000005)`) on a symmetric shared-race shader:
    // Admissibility MUST reject with `asymmetric_domain_contract:*`, fall back, and report VIOLATION!
    let ir_sym_race = make_compute_ir(
        "a_neg2_asym_contract",
        [8, 1, 1],
        vec![],
        vec![shared_u32("smem", 4)],
        vec![IrFunction {
            id: "main".into(),
            name: "main".into(),
            is_entry: true,
            params: vec![],
            return_type: IrType::Void,
            blocks: vec![block(
                "entry",
                None,
                vec![
                    inst(Some("tx"), Some(u32_ty()), read_tid(0)),
                    inst(
                        None,
                        None,
                        IrOp::StoreShared {
                            shared_id: "smem".into(),
                            index: c_u32(0),
                            member_indices: vec![],
                            value: ssa("tx"),
                        },
                    ),
                ],
                IrTerminator::Return { value: None },
            )],
        }],
    );
    let asym_contract = parse_and_validate_domain_contract(
        &json!({
            "schema_version": DOMAIN_CONTRACT_SCHEMA_VERSION,
            "contract_set_id": "a_neg2_tid1_only",
            "symbols": [{"name": "tid_x_a", "ty": "u32"}],
            "contracts": [{
                "contract_id": "tid_a_pin",
                "expression": "tid_x_a == 5",
                "smt2_expr": "(= tid_x_a #x00000005)",
                "host_verified": false
            }],
            "vacuity_guard": {
                "required": true,
                "canonical_witness": { "tid_x_a": 5 }
            }
        })
        .to_string(),
    )
    .unwrap();
    let (p3_c_off, _, _) =
        run_pass3_core_ir_with_flags(&ir_sym_race, Some(&asym_contract), &disp, flags_off).unwrap();
    let (p3_c_sym, _, sym3_c) =
        run_pass3_core_ir_with_flags(&ir_sym_race, Some(&asym_contract), &disp, flags_sym).unwrap();
    assert_eq!(agg_verdict(&p3_c_off), Verdict::Violation);
    assert_eq!(
        agg_verdict(&p3_c_sym),
        Verdict::Violation,
        "tid1-only contract race must VIOLATION"
    );
    assert!(
        sym3_c.rejected_count >= 1
            && sym3_c.decisions.iter().any(|d| !d.admissible
                && d.rejection_reason.as_deref().is_some_and(|r| {
                    r.contains("asymmetric_domain_contract") || r.contains("not_invariant")
                })),
        "tid1-only DomainContract must be rejected by Admissibility: {sym3_c:?}"
    );
}

// ===========================================================================
// Symmetry controls for 2D dispatch, MSL/GLES barriers and SPIR-V shared-memory races
// ===========================================================================
#[test]
fn symmetric_two_lane_checks_across_frontends() {
    let disp = z3_dispatcher();
    let flags_off = EngineFeatureFlags::default();
    let flags_sym = EngineFeatureFlags {
        enable_sep_heap: false,
        enable_symmetry: true,
        ..Default::default()
    };

    // 1. Fully symmetric 2D `[4, 4, 1]` shared race: `smem[(tid.x + tid.y) & 3] = 1`
    // Symmetric under BOTH `a <-> b` AND `x <-> y`!
    let ir_sym_2d = make_compute_ir(
        "a_pos_sym_2d",
        [4, 4, 1],
        vec![],
        vec![shared_u32("smem", 4)],
        vec![IrFunction {
            id: "main".into(),
            name: "main".into(),
            is_entry: true,
            params: vec![],
            return_type: IrType::Void,
            blocks: vec![block(
                "entry",
                None,
                vec![
                    inst(Some("tx"), Some(u32_ty()), read_tid(0)),
                    inst(Some("ty"), Some(u32_ty()), read_tid(1)),
                    inst(
                        Some("sum"),
                        Some(u32_ty()),
                        IrOp::IAdd {
                            lhs: ssa("tx"),
                            rhs: ssa("ty"),
                        },
                    ),
                    inst(
                        Some("idx"),
                        Some(u32_ty()),
                        IrOp::BitAnd {
                            lhs: ssa("sum"),
                            rhs: c_u32(3),
                        },
                    ),
                    inst(
                        None,
                        None,
                        IrOp::StoreShared {
                            shared_id: "smem".into(),
                            index: ssa("idx"),
                            member_indices: vec![],
                            value: c_u32(1),
                        },
                    ),
                ],
                IrTerminator::Return { value: None },
            )],
        }],
    );
    let (obs_2d_off, _, _) =
        run_pass3_core_ir_with_flags(&ir_sym_2d, None, &disp, flags_off).unwrap();
    let (obs_2d_sym, _, sym_2d) =
        run_pass3_core_ir_with_flags(&ir_sym_2d, None, &disp, flags_sym).unwrap();
    assert_eq!(agg_verdict(&obs_2d_off), Verdict::Violation);
    assert_eq!(agg_verdict(&obs_2d_sym), Verdict::Violation);
    assert!(sym_2d.enabled && sym_2d.admissible_count >= 1 && sym_2d.thread_lex_applied_count >= 1);
    assert!(
        sym_2d.axis_perm_applied_count >= 1,
        "Fully x/y symmetric 2D kernel must apply Crawford-Luks axis normalization: {sym_2d:?}"
    );

    // 2. MSL & GLES symmetric barrier uniformity with symmetry reduction
    let msl_div = parse_msl_cs(
        "kernel void main0(uint tid [[thread_position_in_threadgroup]]) { if (tid < 4u) { threadgroup_barrier(mem_flags::mem_threadgroup); } }",
        [8, 1, 1],
    );
    let msl_opts_sym = MslPassOptions {
        unit_id: "msl_sym_bar".into(),
        dispatch_groups: Some([1, 1, 1]),
        engine_flags: flags_sym,
        ..Default::default()
    };
    let (mp2, _, _, msym) =
        run_msl_safety_with_stats(&msl_div, None, &msl_opts_sym, &disp).unwrap();
    assert_eq!(agg_verdict(&mp2), Verdict::Violation);
    assert!(msym.enabled && msym.admissible_count >= 1);

    let gles_div = parse_gles_source(
        "#version 310 es\nlayout(local_size_x=8) in;\nvoid main() { if (gl_LocalInvocationID.x < 4u) { barrier(); } }\n",
        "gles_sym_bar.comp",
        ShaderStage::Cs,
    )
    .unwrap();
    let gles_opts_sym = GlesPassOptions {
        unit_id: "gles_sym_bar".into(),
        dispatch_groups: Some([1, 1, 1]),
        engine_flags: flags_sym,
        ..Default::default()
    };
    let (gp2, _, _, gsym) =
        run_gles_safety_with_stats(&gles_div, None, &gles_opts_sym, &disp).unwrap();
    assert_eq!(agg_verdict(&gp2), Verdict::Violation);
    assert!(gsym.enabled && gsym.admissible_count >= 1);

    // Exercise the SPIR-V path on every run, including in a fresh checkout.
    let bytes = sv_wgsl_frontend::compile_wgsl(
        include_str!("../../../examples/wgsl/race.wgsl"),
        Path::new("race.wgsl"),
        None,
    )
    .unwrap();
    let view = SpirvModuleView::from_bytes(&bytes).unwrap();
    let ir = lower_spirv_to_core_ir(
        &view,
        &SourceMapResolver::empty(view.sha256.clone()),
        &SpirvLowerOptions {
            unit_id: "shared_exchange".into(),
            entry_name: None,
            fp_mode_override: None,
        },
    )
    .unwrap();
    let (off_obs, _, _) = run_pass3_core_ir_with_flags(&ir, None, &disp, flags_off).unwrap();
    let (sym_obs, _, sym_st) = run_pass3_core_ir_with_flags(&ir, None, &disp, flags_sym).unwrap();
    for obs in [&off_obs, &sym_obs] {
        assert_eq!(agg_verdict(obs), Verdict::Violation);
        assert!(obs
            .iter()
            .any(|o| o.check_id == "pass3.race.workgroup" && o.verdict() == Verdict::Violation));
    }
    assert!(sym_st.enabled && sym_st.queries_inspected >= 1);
    assert!(sym_st.admissible_count >= 1, "{sym_st:?}");
}

// ===========================================================================
// RECEIPT DETERMINISM & FEATURE TELEMETRY CONTROL (`off/off` and `C1+A`)
// ===========================================================================
#[test]
fn heap_symmetry_receipts_are_deterministic() {
    for flags in [
        EngineFeatureFlags::default(),
        EngineFeatureFlags {
            enable_sep_heap: true,
            enable_symmetry: true,
            ..Default::default()
        },
    ] {
        let ir = make_compute_ir(
            "heap_symmetry_determinism",
            [4, 1, 1],
            vec![u32_buf_resource("buf0", 0, false)],
            vec![shared_u32("smem", 4)],
            vec![IrFunction {
                id: "main".into(),
                name: "main".into(),
                is_entry: true,
                params: vec![],
                return_type: IrType::Void,
                blocks: vec![block(
                    "entry",
                    None,
                    vec![
                        inst(Some("tx"), Some(u32_ty()), read_tid(0)),
                        inst(
                            None,
                            None,
                            IrOp::StoreShared {
                                shared_id: "smem".into(),
                                index: ssa("tx"),
                                member_indices: vec![],
                                value: ssa("tx"),
                            },
                        ),
                        inst(
                            None,
                            None,
                            IrOp::StoreResource {
                                resource_id: "buf0".into(),
                                index: c_u32(0),
                                component: None,
                                write_mask: 0x1,
                                value: ssa("tx"),
                            },
                        ),
                    ],
                    IrTerminator::Return { value: None },
                )],
            }],
        );
        let run_once = || {
            let disp = z3_dispatcher();
            let (obs, sep_s, sym_s) =
                run_pass3_core_ir_with_flags(&ir, None, &disp, flags).unwrap();
            let rec = EvidenceReceipt::new(
                ir.unit_id.clone(),
                ReceiptInputs {
                    ir_sha256: ir.canonical_sha256().unwrap(),
                    compare_ir_sha256: None,
                    contract_sha256: None,
                    vacuity_checked: false,
                    vacuity_sat: None,
                    extra_artifacts: BTreeMap::new(),
                },
                "core_ssa_ir",
                obs,
                true,
            )
            .with_heap_symmetry_telemetry(flags, disp.solve_calls(), sep_s, sym_s);
            to_canonical_json_string(&rec).unwrap()
        };
        let j1 = run_once();
        let j2 = run_once();
        assert_eq!(j1, j2, "Receipt must be byte-identical under {flags:?}");
        let parsed: serde_json::Value = serde_json::from_str(&j1).unwrap();
        fn mutations(value: &serde_json::Value) -> Vec<serde_json::Value> {
            use serde_json::Value;
            match value {
                Value::Object(fields) => fields
                    .iter()
                    .flat_map(|(key, val)| {
                        mutations(val).into_iter().map(move |v| {
                            let mut obj = fields.clone();
                            obj.insert(key.clone(), v);
                            Value::Object(obj)
                        })
                    })
                    .collect(),
                Value::Array(a) if !a.is_empty() => a
                    .iter()
                    .enumerate()
                    .flat_map(|(i, val)| {
                        mutations(val).into_iter().map(move |v| {
                            let mut list = a.clone();
                            list[i] = v;
                            Value::Array(list)
                        })
                    })
                    .collect(),
                Value::Array(_) => vec![json!(["xy"])],
                Value::Bool(b) => vec![json!(!b)],
                Value::Number(n) => vec![json!(n.as_u64().unwrap() + 1)],
                Value::String(s) => vec![json!(format!("{s}_changed"))],
                Value::Null => vec![json!("reason")],
            }
        }
        let digest = receipt_digest_without_timing(j1.as_bytes()).unwrap();
        for key in [
            "engine_flags",
            "smt_queries_dispatched",
            "sep_heap_stats",
            "symmetry_stats",
        ] {
            for mutated in mutations(&parsed[key]) {
                let mut rec = parsed.clone();
                rec[key] = mutated;
                let bytes = serde_json::to_vec(&rec).unwrap();
                assert_ne!(
                    digest,
                    receipt_digest_without_timing(&bytes).unwrap(),
                    "{key}"
                );
            }
        }
        assert_eq!(
            parsed["engine_flags"]["enable_sep_heap"],
            json!(flags.enable_sep_heap)
        );
        assert_eq!(
            parsed["engine_flags"]["enable_symmetry"],
            json!(flags.enable_symmetry)
        );
        assert_eq!(
            parsed["sep_heap_stats"]["enabled"],
            json!(flags.enable_sep_heap)
        );
        assert_eq!(
            parsed["symmetry_stats"]["enabled"],
            json!(flags.enable_symmetry)
        );
    }
}

#[test]
fn c1_conditional_symbolic_partial_word_and_wrap() {
    let mut dag = SmtDag::new();
    let mut heap = SepHeap::new();
    let reg = HeapRegionId::Buffer("raw".into());
    let t = dag.lit_bool(true);
    let on = dag.declare_const("on", SmtSort::Bool);
    let i = dag.declare_const("i", SmtSort::Bv(32));
    let r0 = SymByteRange::from_const_bytes(&mut dag, 0, 4);
    let ri = SymByteRange::from_dag_byte_addr(&dag, i, 4, vec![]);
    for (r, bits, reach) in [(&r0, 0x44332211, t), (&ri, 0xaabbccdd, on)] {
        let val = dag.lit_bv(bits, 32);
        heap.write(
            &dag,
            reg.clone(),
            r.clone(),
            val,
            reach,
            EffectFootprint::write_only(reg.clone(), r.clone()),
            vec![],
        );
    }
    let got = heap.read(&mut dag, &reg, &r0, t, SmtSort::Bv(32), "raw");
    let solver = z3_dispatcher();
    for (addr, flag, expected) in [
        (1u32, true, 0xbbccdd11u32),
        (1, false, 0x44332211),
        (u32::MAX, true, 0x44aabbcc),
    ] {
        let slice = dag.collect_slice(&[got]);
        let mut predicates = slice.assertions;
        predicates.extend([
            format!("(= i #x{addr:08x})"),
            format!("(= on {flag})"),
            format!("(distinct {} #x{expected:08x})", dag.name(got)),
        ]);
        let q = SmtQuerySpec::new(
            format!("conditional_word_{addr}_{flag}"),
            "pass4",
            "byte_overlap",
            "audit",
            slice.declarations,
            predicates,
        );
        assert_eq!(solver.solve(&q).unwrap().status, SolverStatus::Unsat);
    }
    let top = SymByteRange::from_const_bytes(&mut dag, u32::MAX, 4);
    assert!(!classify_spatial_relation(&reg, &top, &reg, &r0).is_provably_disjoint());
    let val = dag.lit_bv(42, 32);
    heap.write(
        &dag,
        reg.clone(),
        top.clone(),
        val,
        t,
        EffectFootprint::write_only(reg.clone(), top),
        vec![],
    );
    let probes = SepHeap::build_equivalence_probes(&mut dag, &heap, &SepHeap::new(), |_| true);
    assert!(probes.iter().any(|p| p.label.contains("4294967299")));
}

#[test]
fn c1_opaque_index_dependency_and_symbolic_footprints() {
    let mut dag = SmtDag::new();
    let reg = HeapRegionId::Buffer("storage".into());
    let (i, j) = (
        dag.declare_const("i", SmtSort::Bv(32)),
        dag.declare_const("j", SmtSort::Bv(32)),
    );
    let ri = SymByteRange::from_dag_elem_index(&mut dag, i, 4, 0, 4, vec![]);
    let rj = SymByteRange::from_dag_elem_index(&mut dag, j, 4, 0, 4, vec![]);
    let write = EffectFootprint::write_only(reg.clone(), ri);
    let dep = EffectFootprint::write_only(HeapRegionId::Buffer("output".into()), rj.clone())
        .with_reads(vec![AccessSpan {
            region: reg.clone(),
            range: rj,
        }]);
    assert!(!are_effects_independent(&write, &dep));
    let opq = dag.declare_opaque("offset", SmtSort::Bv(32), "native", "unmodeled", vec![]);
    let zero = dag.lit_bv(0, 32);
    let r = SymByteRange::from_dag_elem_index(&mut dag, zero, 4, 0, 4, vec![opq]);
    let other = SymByteRange::from_const_bytes(&mut dag, 4, 4);
    assert_eq!(
        classify_spatial_relation(&reg, &r, &reg, &other),
        SpatialRelation::MayAlias
    );
    let t = dag.lit_bool(true);
    let mut heap = SepHeap::new();
    heap.write(
        &dag,
        reg.clone(),
        r.clone(),
        zero,
        t,
        EffectFootprint::write_only(reg.clone(), r),
        vec![],
    );
    let loaded = heap.read(&mut dag, &reg, &other, t, SmtSort::Bv(32), "storage");
    assert!(!dag.collect_slice(&[loaded]).opaque_refs.is_empty());
}

#[test]
fn c1_nested_helper_reads_outer_frame_and_rejects_reference_aliases() {
    let flags = EngineFeatureFlags {
        enable_sep_heap: true,
        enable_symmetry: false,
        ..Default::default()
    };
    let opts = MslPassOptions {
        unit_id: "nested".into(),
        dispatch_groups: Some([1, 1, 1]),
        engine_flags: flags,
        ..Default::default()
    };
    let solver = z3_dispatcher();
    let kernel = |helpers: &str, body: &str| {
        parse_msl_cs(
            &format!("{helpers} kernel void main0(device uint* d [[buffer(0)]]) {{ {body} }}"),
            [1, 1, 1],
        )
    };
    let nested = kernel(
        "void inner(device uint* p){p[1]=p[0]+1u;} void outer(device uint* q){inner(q);}",
        "d[0]=10u; d[1]=0u; outer(d);",
    );
    for (val, want) in [(11, Verdict::Proven), (0, Verdict::Violation)] {
        let flat = kernel("", &format!("d[0]=10u; d[1]={val}u;"));
        let (obs, _, _, st) =
            run_pass4_msl_with_stats(&nested, &flat, None, &opts, &solver).unwrap();
        assert_eq!(agg_verdict(&obs), want);
        assert!(st.helper_calls_analyzed >= 2 && st.frame_cells_evicted >= 2);
    }
    let alias = kernel(
        "void f(thread uint& a,thread uint& b){a=17u;b=a+1u;}",
        "uint x=0u; f(x,x); d[0]=x;",
    );
    let unknown = kernel(
        "void f(device uint* p){vendor_unknown(p);}",
        "d[0]=10u; f(d);",
    );
    for m in [&alias, &unknown] {
        let (obs, _, _, _) =
            run_pass4_msl_with_stats(m, &kernel("", "d[0]=0u;"), None, &opts, &solver).unwrap();
        assert_eq!(agg_verdict(&obs), Verdict::Unknown);
    }
    let gl = |helpers: &str, body: &str| {
        parse_gles_source(&format!("#version 310 es\nprecision highp int;\nlayout(local_size_x=1) in; layout(std430,binding=0) buffer O {{ uint data[4]; }} o; {helpers} void main(){{{body}}}"),"nested.comp",ShaderStage::Cs).unwrap()
    };
    let lhs = gl(
        "void inner(){o.data[1]=o.data[0]+1u;} void outer(){inner();}",
        "o.data[0]=10u; outer();",
    );
    let opts = GlesPassOptions {
        unit_id: "nested".into(),
        dispatch_groups: Some([1, 1, 1]),
        engine_flags: flags,
        ..Default::default()
    };
    for (val, want) in [(11, Verdict::Proven), (0, Verdict::Violation)] {
        let rhs = gl("", &format!("o.data[0]=10u; o.data[1]={val}u;"));
        let (obs, _, _, _) = run_pass4_gles_with_stats(&lhs, &rhs, None, &opts, &solver).unwrap();
        assert_eq!(agg_verdict(&obs), want);
    }
}

#[test]
fn c1_fence_preserves_store_order_and_wide_indices_fail_closed() {
    let mut dag = SmtDag::new();
    let mut heap = SepHeap::new();
    let reg = HeapRegionId::Buffer("fenced".into());
    let t = dag.lit_bool(true);
    let val = dag.lit_bv(12, 32);
    for off in [4, 0] {
        let r = SymByteRange::from_const_bytes(&mut dag, off, 4);
        heap.write(
            &dag,
            reg.clone(),
            r.clone(),
            val,
            t,
            EffectFootprint::write_only(reg.clone(), r),
            vec![],
        );
        heap.fence();
    }
    assert_eq!(heap.stats.disjoint_commutations, 0);
    let idx = dag.lit_bv(1u64 << 32, 64);
    let r = SymByteRange::from_dag_elem_index(&mut dag, idx, 4, 0, 4, vec![]);
    let output = heap.read(&mut dag, &reg, &r, t, SmtSort::Bv(32), "fenced");
    assert!(!dag.collect_slice(&[output]).opaque_refs.is_empty());
}

#[test]
fn c1_cross_binding_waw_and_raw_need_backing_separation() {
    let run = |a: &str, b: &str| {
        let kernel = |body: &str| {
            parse_msl_cs(&format!(
            "kernel void main0(device uint* a [[buffer(0)]], device uint* b [[buffer(1)]]) {{ {body} }}"
        ), [1,1,1])
        };
        let opts = MslPassOptions {
            unit_id: "binding_alias".into(),
            dispatch_groups: Some([1, 1, 1]),
            engine_flags: EngineFeatureFlags {
                enable_sep_heap: true,
                enable_symmetry: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let (obs, _, _, _) =
            run_pass4_msl_with_stats(&kernel(a), &kernel(b), None, &opts, &z3_dispatcher())
                .unwrap();
        agg_verdict(&obs)
    };
    // Binding the same physical word to a and b distinguishes these shaders.
    assert_eq!(
        run("a[0]=1u; b[0]=2u;", "b[0]=2u; a[0]=1u;"),
        Verdict::Unknown
    );
    assert_eq!(
        run("a[0]=1u; a[1]=b[0];", "uint v=b[0]; a[0]=1u; a[1]=v;"),
        Verdict::Unknown
    );
}

#[test]
fn c1_gles_uses_physical_array_stride() {
    use sv_gles_frontend::parse_gles_source;
    let module = |layout: &str| {
        parse_gles_source(&format!(
        "#version 310 es\nprecision highp int;\nlayout(local_size_x=1) in; layout({layout},binding=0) buffer O {{ uint data[4]; }} o; void main() {{ o.data[1]=17u; }}"
    ), "strided.comp", ShaderStage::Cs).unwrap()
    };
    let opts = GlesPassOptions {
        unit_id: "strided".into(),
        engine_flags: EngineFeatureFlags {
            enable_sep_heap: true,
            enable_symmetry: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let (obs, _, _, _) = run_pass4_gles_with_stats(
        &module("std140"),
        &module("std430"),
        None,
        &opts,
        &z3_dispatcher(),
    )
    .unwrap();
    assert_eq!(agg_verdict(&obs), Verdict::Violation, "{obs:?}");
}

#[test]
fn c1_signature_output_keeps_same_slot_uniform_contract_input() {
    let mut input = u32_buf_resource("weight", 0, false);
    input.kind = ResourceKind::UniformBuffer;
    input.writable = false;
    let mut output = u32_buf_resource("color", 0, false);
    output.kind = ResourceKind::OutputSignature;
    let func = IrFunction {
        id: "main".into(),
        name: "main".into(),
        is_entry: true,
        params: vec![],
        return_type: IrType::Void,
        blocks: vec![block(
            "entry",
            None,
            vec![
                inst(
                    Some("w"),
                    Some(u32_ty()),
                    IrOp::LoadResource {
                        resource_id: "weight".into(),
                        index: c_u32(0),
                        component: None,
                        bounds_checked: true,
                    },
                ),
                inst(
                    None,
                    None,
                    IrOp::StoreOutput {
                        sig_id: 0,
                        semantic: "SV_TARGET0".into(),
                        semantic_index: 0,
                        row: 0,
                        col: 0,
                        value: ssa("w"),
                    },
                ),
            ],
            IrTerminator::Return { value: None },
        )],
    };
    let ir = make_compute_ir(
        "same_slot_uniform",
        [1, 1, 1],
        vec![input, output],
        vec![],
        vec![func],
    );
    let mut dag = SmtDag::new();
    let tr = CoreIrSymExec::execute_entry_with_flags(&ir, &mut dag, "old", "", 16, true);
    let value = tr.outputs.values().next().unwrap().val.as_scalar().unwrap();
    let slice = dag.collect_slice(&[value]);
    assert!(slice
        .visited
        .iter()
        .any(|&id| dag.name(id) == "ubo_s0_b0_0"));
}

#[test]
fn last_store_cannot_hide_an_earlier_observable() {
    let d = z3_dispatcher();
    let gl = |first| {
        parse_gles_source(&format!("#version 310 es\nprecision highp int;\nlayout(local_size_x=1) in;\nlayout(std430,binding=0) buffer B {{ uint a[2]; }} b;\nvoid main() {{ b.a[0]={first}u; b.a[1]=3u; }}"),
        "buffer.comp", ShaderStage::Cs).unwrap()
    };
    let metal = |first| {
        parse_msl_cs(
            &format!(
                "kernel void main0(device uint* a [[buffer(0)]]) {{ a[0]={first}u; a[1]=3u; }}"
            ),
            [1, 1, 1],
        )
    };
    for (enabled, expected) in [(false, Verdict::Unknown), (true, Verdict::Violation)] {
        let flags = EngineFeatureFlags {
            enable_sep_heap: enabled,
            ..Default::default()
        };
        let gl_opts = GlesPassOptions {
            engine_flags: flags,
            dispatch_groups: Some([1, 1, 1]),
            ..Default::default()
        };
        let msl_opts = MslPassOptions {
            engine_flags: flags,
            dispatch_groups: Some([1, 1, 1]),
            ..Default::default()
        };
        let (a, _, _, _) = run_pass4_gles_with_stats(&gl(1), &gl(2), None, &gl_opts, &d).unwrap();
        let (b, _, _, _) =
            run_pass4_msl_with_stats(&metal(1), &metal(2), None, &msl_opts, &d).unwrap();
        assert_eq!(agg_verdict(&a), expected);
        assert_eq!(agg_verdict(&b), expected);
    }
}
