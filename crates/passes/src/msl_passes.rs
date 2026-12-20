use crate::error::PassError;
use crate::pass4_equiv::merge_decls;
use crate::sep_heap::{
    bv_bits_to_sort, node_is_opaque_tainted, value_to_bv_bits, AccessSpan, EffectFootprint,
    HeapRegionId, HelperFootprintSummary, SepHeap, SymByteRange, SymOffset, ValFootprintMap,
};
use crate::symmetry::{apply_2safety_symmetry_breaking, TwoSafetySymmetryContext};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::*;
use sv_msl_frontend::*;
use sv_smt::*;

#[derive(Debug, Clone)]
pub struct MslPassOptions {
    pub unit_id: String,
    pub comparison: ComparisonSpec,
    pub dispatch_groups: Option<[u32; 3]>,
    pub precision_contract: Option<MetalPrecisionContract>,
    pub sample_footprints: BTreeMap<String, SampleFootprintCert>,
    pub fp_mode: FpModeKind,
    pub engine_flags: EngineFeatureFlags,
}

impl Default for MslPassOptions {
    fn default() -> Self {
        Self {
            unit_id: "msl_unit".into(),
            comparison: ComparisonSpec::default(),
            dispatch_groups: None,
            precision_contract: None,
            sample_footprints: BTreeMap::new(),
            fp_mode: FpModeKind::DualModeSymbolic,
            engine_flags: EngineFeatureFlags::default(),
        }
    }
}

/// Pass 1: MSL structural parse check, optional companion/metallib verification, and profile budgets.
pub fn run_pass1_msl(
    unit_id: &str,
    module: &MslModule,
    companion: Option<&VerifiedCompanionReceipt>,
    profile: Option<&EngineProfile>,
    contract: Option<&DomainContract>,
    dispatcher: &SolverDispatcher,
) -> Result<Vec<ObligationReceipt>, PassError> {
    let unit = unit_id;
    let vac_in = crate::pass4_equiv::structural_vacuity(unit, "pass1.msl.vacuity", contract)?;
    let vac = match UncheckedObligation::new("pass1", "pass1.msl.vacuity", unit)
        .audit_empty_opaque([])
        .verify_vacuity(&vac_in, dispatcher)
    {
        Ok(v) => v,
        Err(Ok(fail)) => return Ok(vec![fail.into_receipt(vec![])]),
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    let mut obs = Vec::new();
    let has_entry = module.entry_function().is_some();
    let parse_ok = module.parse_errors.is_empty() && has_entry;
    obs.push(
        UncheckedObligation::new("pass1", "pass1.msl.parse", unit)
            .audit_empty_opaque([])
            .inherit_verified_vacuity(&vac, false)?
            .verify_structural(
                !parse_ok,
                dispatcher,
                format!(
                    "MSL parsed cleanly (sha256={}, structs={}, funcs={})",
                    &module.source_sha256[..12],
                    module.structs.len(),
                    module.functions.len()
                ),
            )?,
    );

    if let Some(comp) = companion {
        obs.push(
            UncheckedObligation::new("pass1", "pass1.msl.companion_identity", unit)
                .audit_empty_opaque([])
                .inherit_verified_vacuity(&vac, false)?
                .verify_structural(
                    comp.msl_sha256 != module.source_sha256,
                    dispatcher,
                    format!(
                        "MSL companion verified (os={}, fast_math={}, flags={:?})",
                        comp.os_target, comp.fast_math, comp.offline_target_flags
                    ),
                )?,
        );
    }

    if let (Some(prof), Some(entry)) = (profile, module.entry_function()) {
        let mut bufs = 0u64;
        let mut texs = 0u64;
        let mut smps = 0u64;
        for p in &entry.params {
            for a in &p.attrs {
                match a.name.as_str() {
                    "buffer" => bufs += 1,
                    "texture" => texs += 1,
                    "sampler" => smps += 1,
                    _ => {}
                }
            }
        }
        let mut checks = Vec::new();
        if let Some(rb) = &prof.register_budgets {
            if let Some(lim) = rb.max_uavs {
                checks.push(("max_buffers", bufs, u64::from(lim)));
            }
            if let Some(lim) = rb.max_srvs {
                checks.push(("max_textures", texs, u64::from(lim)));
            }
            if let Some(lim) = rb.max_samplers {
                checks.push(("max_samplers", smps, u64::from(lim)));
            }
        }
        if let (Some([lx, ly, lz]), Some(lim)) =
            (module.metadata.local_size, prof.max_workgroup_invocations)
        {
            let inv = u64::from(lx) * u64::from(ly) * u64::from(lz);
            checks.push(("max_workgroup_invocations", inv, lim));
        }
        for (metric, actual, lim) in checks {
            let cid = format!("pass1.msl.budget.{metric}");
            obs.push(
                UncheckedObligation::new("pass1", &cid, unit)
                    .audit_empty_opaque([])
                    .inherit_verified_vacuity(&vac, false)?
                    .verify_structural(
                        actual > lim,
                        dispatcher,
                        format!("{metric}: {actual} <= {lim}"),
                    )?,
            );
        }
    }

    Ok(obs)
}

// ---------------------------------------------------------------------------
// Stage Input / Output Physical ABI Signature Resolution (Fail-Closed!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct StageInputEntry {
    key: String, // "position" | "attribute:N" | "user:FULL_LABEL"
    ty: MslType,
    interp: String, // "center_perspective" (default), "flat", etc.
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StageOutputEntry {
    key: String, // "position" | "color:N" | "user:FULL_LABEL" | "point_size" | "depth"
    ty: MslType,
    field_name: Option<String>,
}

const VALID_INTERP_ATTRS: &[&str] = &[
    "center_perspective",
    "center_no_perspective",
    "centroid_perspective",
    "centroid_no_perspective",
    "sample_perspective",
    "sample_no_perspective",
    "flat",
];

fn is_valid_stage_io_type(ty: &MslType) -> bool {
    matches!(ty, MslType::Scalar(_) | MslType::Vector { .. })
}

fn audit_stage_inputs(
    module: &MslModule,
    entry: &MslFunction,
) -> Result<BTreeMap<String, StageInputEntry>, Vec<OpaqueRef>> {
    let stage = entry.stage.unwrap_or(ShaderStage::Cs);
    let mut map: BTreeMap<String, StageInputEntry> = BTreeMap::new();
    let mut errs: Vec<OpaqueRef> = Vec::new();

    let push_err = |errs: &mut Vec<OpaqueRef>, reason: String| {
        errs.push(OpaqueRef {
            node: "stage_input_signature".into(),
            op_name: "stage_input_signature".into(),
            reason,
        });
    };

    for param in &entry.params {
        if param.attrs.is_empty() {
            push_err(
                &mut errs,
                format!("entry param '{}' missing attribute", param.name),
            );
            continue;
        }
        let has_stage_in = param.attrs.iter().any(|a| a.name == "stage_in");
        if has_stage_in {
            if param.attrs.len() != 1 {
                push_err(
                    &mut errs,
                    format!(
                        "param '{}' has extra/unknown attributes alongside [[stage_in]]",
                        param.name
                    ),
                );
                continue;
            }
            let MslType::Struct(st_name) = &param.ty else {
                push_err(
                    &mut errs,
                    format!(
                        "[[stage_in]] param '{}' must have struct type, got {:?}",
                        param.name, param.ty
                    ),
                );
                continue;
            };
            let Some(st) = module.structs.get(st_name) else {
                push_err(
                    &mut errs,
                    format!("unknown [[stage_in]] struct '{st_name}'"),
                );
                continue;
            };
            for field in &st.fields {
                if !is_valid_stage_io_type(&field.ty) {
                    push_err(
                        &mut errs,
                        format!(
                            "unsupported [[stage_in]] field '{}' type {:?}",
                            field.name, field.ty
                        ),
                    );
                    continue;
                }
                if field.attrs.is_empty() {
                    push_err(
                        &mut errs,
                        format!("[[stage_in]] field '{}' missing attribute", field.name),
                    );
                    continue;
                }
                let mut key: Option<String> = None;
                let mut interp: Option<String> = None;
                let mut field_ok = true;
                for a in &field.attrs {
                    if a.bad_index_expr {
                        push_err(
                            &mut errs,
                            format!(
                                "[[stage_in]] field '{}' has non-literal index in [[{}]]",
                                field.name, a.name
                            ),
                        );
                        field_ok = false;
                        continue;
                    }
                    match a.name.as_str() {
                        "attribute" => {
                            if stage != ShaderStage::Vs {
                                push_err(
                                    &mut errs,
                                    format!(
                                        "[[attribute]] is invalid on fragment stage_in field '{}'",
                                        field.name
                                    ),
                                );
                                field_ok = false;
                            } else if key.is_some() {
                                push_err(
                                    &mut errs,
                                    format!("duplicate location attribute on '{}'", field.name),
                                );
                                field_ok = false;
                            } else if let Some(idx) = a.parsed_index {
                                key = Some(format!("attribute:{idx}"));
                            } else {
                                push_err(
                                    &mut errs,
                                    format!("missing index in [[attribute]] on '{}'", field.name),
                                );
                                field_ok = false;
                            }
                        }
                        "user" => {
                            if key.is_some() {
                                push_err(
                                    &mut errs,
                                    format!("duplicate [[user]] attribute on '{}'", field.name),
                                );
                                field_ok = false;
                            } else if let Some(lbl) = &a.arg_raw {
                                if lbl.is_empty() {
                                    push_err(
                                        &mut errs,
                                        format!("empty [[user()]] on '{}'", field.name),
                                    );
                                    field_ok = false;
                                } else {
                                    key = Some(format!("user:{lbl}"));
                                }
                            } else {
                                push_err(
                                    &mut errs,
                                    format!("missing label in [[user]] on '{}'", field.name),
                                );
                                field_ok = false;
                            }
                        }
                        "position" => {
                            if key.is_some() {
                                push_err(
                                    &mut errs,
                                    format!("duplicate semantic on '{}'", field.name),
                                );
                                field_ok = false;
                            } else {
                                key = Some("position".into());
                            }
                        }
                        other if VALID_INTERP_ATTRS.contains(&other) => {
                            if interp.is_some() {
                                push_err(
                                    &mut errs,
                                    format!(
                                        "conflicting interpolation qualifiers on '{}'",
                                        field.name
                                    ),
                                );
                                field_ok = false;
                            } else {
                                interp = Some(other.to_string());
                            }
                        }
                        other => {
                            push_err(
                                &mut errs,
                                format!(
                                    "unknown [[stage_in]] attribute '{other}' on '{}'",
                                    field.name
                                ),
                            );
                            field_ok = false;
                        }
                    }
                }
                if !field_ok {
                    continue;
                }
                let Some(k) = key else {
                    push_err(
                        &mut errs,
                        format!(
                            "[[stage_in]] field '{}' has no physical binding",
                            field.name
                        ),
                    );
                    continue;
                };
                if map.contains_key(&k) {
                    push_err(
                        &mut errs,
                        format!("duplicate [[stage_in]] physical key '{k}'"),
                    );
                    continue;
                }
                map.insert(
                    k.clone(),
                    StageInputEntry {
                        key: k,
                        ty: field.ty.clone(),
                        interp: interp.unwrap_or_else(|| "center_perspective".to_string()),
                    },
                );
            }
            continue;
        }

        // Direct non-stage_in entry parameter
        for a in &param.attrs {
            if a.bad_index_expr {
                push_err(
                    &mut errs,
                    format!(
                        "param '{}' has non-literal attribute index in [[{}]]",
                        param.name, a.name
                    ),
                );
                continue;
            }
            match a.name.as_str() {
                "buffer" => {
                    // If this is an argument buffer (`constant Struct& r [[buffer(P)]]`), audit its fields!
                    if let MslType::Pointer { pointee, .. } = &param.ty {
                        if let MslType::Struct(st_name) = pointee.as_ref() {
                            if let Some(st) = module.structs.get(st_name) {
                                for f in &st.fields {
                                    for fa in &f.attrs {
                                        if fa.bad_index_expr {
                                            push_err(
                                                &mut errs,
                                                format!("argument buffer field '{}' has non-literal [[{}]] index", f.name, fa.name),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                "texture"
                | "sampler"
                | "thread_position_in_grid"
                | "thread_position_in_threadgroup"
                | "threadgroup_position_in_grid"
                | "thread_index_in_threadgroup"
                | "threads_per_threadgroup"
                | "threads_per_grid"
                | "vertex_id"
                | "instance_id"
                | "front_facing"
                | "sample_id" => {}
                "position" => {
                    if map.contains_key("position") {
                        push_err(&mut errs, "duplicate [[position]] input".into());
                    } else {
                        map.insert(
                            "position".into(),
                            StageInputEntry {
                                key: "position".into(),
                                ty: param.ty.clone(),
                                interp: "center_perspective".into(),
                            },
                        );
                    }
                }
                other => {
                    push_err(
                        &mut errs,
                        format!(
                            "unknown entry parameter attribute '{other}' on '{}'",
                            param.name
                        ),
                    );
                }
            }
        }
    }

    if errs.is_empty() {
        Ok(map)
    } else {
        Err(errs)
    }
}

fn audit_stage_outputs(
    module: &MslModule,
    entry: &MslFunction,
) -> Result<BTreeMap<String, StageOutputEntry>, Vec<OpaqueRef>> {
    let stage = entry.stage.unwrap_or(ShaderStage::Cs);
    if stage == ShaderStage::Cs {
        return Ok(BTreeMap::new());
    }
    let mut map: BTreeMap<String, StageOutputEntry> = BTreeMap::new();
    let mut errs: Vec<OpaqueRef> = Vec::new();
    let push_err = |errs: &mut Vec<OpaqueRef>, reason: String| {
        errs.push(OpaqueRef {
            node: "stage_output_signature".into(),
            op_name: "stage_output_signature".into(),
            reason,
        });
    };

    match &entry.return_type {
        MslType::Void => {}
        MslType::Scalar(_) | MslType::Vector { .. } => {
            let default_key = if stage == ShaderStage::Vs {
                "position".to_string()
            } else {
                "color:0".to_string()
            };
            let mut key = default_key;
            for a in &entry.return_attrs {
                if a.bad_index_expr {
                    push_err(
                        &mut errs,
                        format!("non-literal return attribute [[{}]]", a.name),
                    );
                } else if a.name == "color" {
                    if let Some(idx) = a.parsed_index {
                        key = format!("color:{idx}");
                    } else {
                        push_err(&mut errs, "missing index in [[color]]".into());
                    }
                } else if a.name == "position" {
                    key = "position".into();
                } else {
                    push_err(&mut errs, format!("unknown return attribute '{}'", a.name));
                }
            }
            map.insert(
                key.clone(),
                StageOutputEntry {
                    key,
                    ty: entry.return_type.clone(),
                    field_name: None,
                },
            );
        }
        MslType::Struct(st_name) => {
            let Some(st) = module.structs.get(st_name) else {
                push_err(&mut errs, format!("unknown return struct '{st_name}'"));
                return Err(errs);
            };
            for f in &st.fields {
                if !is_valid_stage_io_type(&f.ty) {
                    push_err(
                        &mut errs,
                        format!(
                            "unsupported stage output field '{}' type {:?}",
                            f.name, f.ty
                        ),
                    );
                    continue;
                }
                if f.attrs.is_empty() {
                    push_err(
                        &mut errs,
                        format!("stage output field '{}' missing attribute", f.name),
                    );
                    continue;
                }
                let mut key: Option<String> = None;
                let mut ok = true;
                for a in &f.attrs {
                    if a.bad_index_expr {
                        push_err(
                            &mut errs,
                            format!("non-literal index in [[{}]] on '{}'", a.name, f.name),
                        );
                        ok = false;
                        continue;
                    }
                    match a.name.as_str() {
                        "position" => key = Some("position".into()),
                        "point_size" => key = Some("point_size".into()),
                        "depth" => key = Some("depth".into()),
                        "color" => {
                            if let Some(idx) = a.parsed_index {
                                key = Some(format!("color:{idx}"));
                            } else {
                                push_err(
                                    &mut errs,
                                    format!("missing index in [[color]] on '{}'", f.name),
                                );
                                ok = false;
                            }
                        }
                        "user" => {
                            if let Some(lbl) = &a.arg_raw {
                                key = Some(format!("user:{lbl}"));
                            } else {
                                push_err(
                                    &mut errs,
                                    format!("missing label in [[user]] on '{}'", f.name),
                                );
                                ok = false;
                            }
                        }
                        other if VALID_INTERP_ATTRS.contains(&other) => {}
                        other => {
                            push_err(
                                &mut errs,
                                format!("unknown stage output attribute '{other}' on '{}'", f.name),
                            );
                            ok = false;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                let Some(k) = key else {
                    push_err(
                        &mut errs,
                        format!("stage output field '{}' missing physical key", f.name),
                    );
                    continue;
                };
                if map.contains_key(&k) {
                    push_err(&mut errs, format!("duplicate stage output key '{k}'"));
                    continue;
                }
                map.insert(
                    k.clone(),
                    StageOutputEntry {
                        key: k,
                        ty: f.ty.clone(),
                        field_name: Some(f.name.clone()),
                    },
                );
            }
        }
        other => {
            push_err(
                &mut errs,
                format!("unsupported stage return type {other:?}"),
            );
        }
    }

    if errs.is_empty() {
        Ok(map)
    } else {
        Err(errs)
    }
}

// ---------------------------------------------------------------------------
// Bit-Exact Symbolic Executor for MSL on SmtDag (NodeId(u32))
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct SymScalar {
    node: NodeId,
    ty: MslScalar,
    init: NodeId, // Bool node: true iff initialized on active path
}

#[derive(Debug, Clone)]
enum SymVal {
    Scalar(SymScalar),
    Vector {
        elem: MslScalar,
        comps: Vec<SymScalar>,
    },
    Struct {
        name: String,
        fields: BTreeMap<String, SymVal>,
    },
    ResourceRef {
        physical_key: String, // e.g. "buffer:0", "texture:1", "sampler:3", "buffer:0:id2"
        ty: MslType,
    },
    StageInParam {
        struct_name: String,
    },
}

#[derive(Debug, Clone)]
struct MslWriteEvent {
    physical_key: String, // "buffer:0", "texture:0", "buffer:2:id0"
    index_x: NodeId,
    index_y: Option<NodeId>,
    values: Vec<SymScalar>,
    reach: NodeId,
}

#[derive(Debug, Clone)]
struct MslSampleCall {
    footprint_key: String, // "msl:buffer:0:id2/buffer:0:id3"
    u: NodeId,
    v: NodeId,
    lod: NodeId,
    res: [NodeId; 4],
}

#[derive(Debug, Clone)]
struct MslDomainHazard {
    check_id: &'static str,
    cond: NodeId,
    reach: NodeId,
    detail: String,
}

struct MslExecTrace {
    tid: [NodeId; 3],
    gtid: [NodeId; 3],
    gid: [NodeId; 3],
    thread_bounds: Vec<String>,
    writes: Vec<MslWriteEvent>,
    stage_outputs: BTreeMap<String, (Vec<SymScalar>, NodeId)>,
    sample_calls: Vec<MslSampleCall>,
    uninit_reads: Vec<NodeId>,
    range_guards: Vec<(NodeId, String)>, // (bad_cond && reach, reason)
    domain_hazards: Vec<MslDomainHazard>,
    opaques: Vec<OpaqueRef>,
    barrier_reaches: Vec<NodeId>,
    used_half: bool,
    sep_heap_stats: SepHeapReceiptStats,
    sep_heap: Option<SepHeap>,
}

struct MslSymExec<'a> {
    module: &'a MslModule,
    entry: &'a MslFunction,
    dag: &'a mut SmtDag,
    side: &'a str,
    lane_tag: &'a str,
    ftz_fp16: bool,
    #[allow(dead_code)]
    dispatch_groups: Option<[u32; 3]>,
    enable_sep_heap: bool,
    sep_heap: SepHeap,
    var_footprints: ValFootprintMap,
    stmt_read_spans: Vec<AccessSpan>,
    call_depth: usize,
    locals: BTreeMap<String, SymVal>,
    reach: NodeId,
    has_returned: NodeId,
    return_val: Option<SymVal>,
    return_reach: NodeId,
    trace: MslExecTrace,
}

impl<'a> MslSymExec<'a> {
    #[allow(clippy::too_many_arguments)]
    fn execute_with_flags(
        module: &'a MslModule,
        entry: &'a MslFunction,
        dag: &'a mut SmtDag,
        side: &'a str,
        lane_tag: &'a str,
        ftz_fp16: bool,
        dispatch_groups: Option<[u32; 3]>,
        stage_inputs: &BTreeMap<String, StageInputEntry>,
        stage_outputs_sig: &BTreeMap<String, StageOutputEntry>,
        enable_sep_heap: bool,
    ) -> MslExecTrace {
        let suf = if lane_tag.is_empty() {
            String::new()
        } else {
            format!("_{lane_tag}")
        };
        let gtid = [
            dag.declare_const(format!("msl_gtid_x{suf}"), SmtSort::Bv(32)),
            dag.declare_const(format!("msl_gtid_y{suf}"), SmtSort::Bv(32)),
            dag.declare_const(format!("msl_gtid_z{suf}"), SmtSort::Bv(32)),
        ];
        let gid = [
            dag.declare_const("msl_gid_x", SmtSort::Bv(32)),
            dag.declare_const("msl_gid_y", SmtSort::Bv(32)),
            dag.declare_const("msl_gid_z", SmtSort::Bv(32)),
        ];
        let mut thread_bounds = Vec::new();
        let [lx, ly, lz] = module.metadata.local_size.unwrap_or([1, 1, 1]);
        if entry.stage == Some(ShaderStage::Cs) {
            thread_bounds.push(format!("(bvult {} #x{lx:08x})", dag.name(gtid[0])));
            thread_bounds.push(format!("(bvult {} #x{ly:08x})", dag.name(gtid[1])));
            thread_bounds.push(format!("(bvult {} #x{lz:08x})", dag.name(gtid[2])));
            if let Some([gx, gy, gz]) = dispatch_groups {
                thread_bounds.push(format!("(bvult {} #x{gx:08x})", dag.name(gid[0])));
                thread_bounds.push(format!("(bvult {} #x{gy:08x})", dag.name(gid[1])));
                thread_bounds.push(format!("(bvult {} #x{gz:08x})", dag.name(gid[2])));
            }
        }
        let mk_tid = |dag: &mut SmtDag, g: NodeId, l: NodeId, lsz: u32, ax: &str| {
            if lsz == 1 && dispatch_groups.is_some_and(|d| d == [1, 1, 1]) {
                let c = dag.lit_bv(0, 32);
                let _ = (g, l, ax);
                return c;
            }
            let lb = dag.lit_bv(u64::from(lsz), 32);
            let me = format!("(bvmul {} {})", dag.name(g), dag.name(lb));
            let m = dag.define(&format!("msl_tm_{ax}"), SmtSort::Bv(32), me, vec![g, lb]);
            let ae = format!("(bvadd {} {})", dag.name(m), dag.name(l));
            dag.define(&format!("msl_tid_{ax}"), SmtSort::Bv(32), ae, vec![m, l])
        };
        let tid = [
            mk_tid(dag, gid[0], gtid[0], lx, "x"),
            mk_tid(dag, gid[1], gtid[1], ly, "y"),
            mk_tid(dag, gid[2], gtid[2], lz, "z"),
        ];

        let init_true = dag.lit_bool(true);
        let init_false = dag.lit_bool(false);

        let mut exec = Self {
            module,
            entry,
            dag,
            side,
            lane_tag,
            ftz_fp16,
            dispatch_groups,
            enable_sep_heap,
            sep_heap: if enable_sep_heap {
                SepHeap::new()
            } else {
                SepHeap::default()
            },
            var_footprints: ValFootprintMap::new(),
            stmt_read_spans: Vec::new(),
            call_depth: 0,
            locals: BTreeMap::new(),
            reach: init_true,
            has_returned: init_false,
            return_val: None,
            return_reach: init_false,
            trace: MslExecTrace {
                tid,
                gtid,
                gid,
                thread_bounds,
                writes: Vec::new(),
                stage_outputs: BTreeMap::new(),
                sample_calls: Vec::new(),
                uninit_reads: Vec::new(),
                range_guards: Vec::new(),
                domain_hazards: Vec::new(),
                opaques: Vec::new(),
                barrier_reaches: Vec::new(),
                used_half: false,
                sep_heap_stats: if enable_sep_heap {
                    SepHeapReceiptStats::enabled_empty()
                } else {
                    SepHeapReceiptStats::disabled()
                },
                sep_heap: None,
            },
        };

        exec.bind_entry_params(stage_inputs);
        exec.exec_stmts(&entry.body);
        exec.finalize_stage_outputs(stage_outputs_sig);
        if exec.enable_sep_heap {
            exec.trace.sep_heap_stats = exec.sep_heap.stats.clone();
            exec.trace.sep_heap = Some(exec.sep_heap);
        }
        exec.trace
    }

    fn active_reach(&mut self) -> NodeId {
        let t = self.dag.lit_bool(true);
        let f = self.dag.lit_bool(false);
        if self.reach == t && self.has_returned == f {
            return t;
        }
        if self.reach == f || self.has_returned == t {
            return f;
        }
        if self.has_returned == f {
            return self.reach;
        }
        let e = format!(
            "(and {} (not {}))",
            self.dag.name(self.reach),
            self.dag.name(self.has_returned)
        );
        self.dag.define(
            "msl_act",
            SmtSort::Bool,
            e,
            vec![self.reach, self.has_returned],
        )
    }

    fn bind_entry_params(&mut self, stage_inputs: &BTreeMap<String, StageInputEntry>) {
        let t = self.dag.lit_bool(true);
        for param in &self.entry.params {
            let mut bound = false;
            for a in &param.attrs {
                match a.name.as_str() {
                    "buffer" => {
                        if let Some(idx) = a.parsed_index {
                            self.locals.insert(
                                param.name.clone(),
                                SymVal::ResourceRef {
                                    physical_key: format!("buffer:{idx}"),
                                    ty: param.ty.clone(),
                                },
                            );
                            bound = true;
                        }
                    }
                    "texture" => {
                        if let Some(idx) = a.parsed_index {
                            self.locals.insert(
                                param.name.clone(),
                                SymVal::ResourceRef {
                                    physical_key: format!("texture:{idx}"),
                                    ty: param.ty.clone(),
                                },
                            );
                            bound = true;
                        }
                    }
                    "sampler" => {
                        if let Some(idx) = a.parsed_index {
                            self.locals.insert(
                                param.name.clone(),
                                SymVal::ResourceRef {
                                    physical_key: format!("sampler:{idx}"),
                                    ty: param.ty.clone(),
                                },
                            );
                            bound = true;
                        }
                    }
                    "stage_in" => {
                        if let MslType::Struct(st_name) = &param.ty {
                            self.locals.insert(
                                param.name.clone(),
                                SymVal::StageInParam {
                                    struct_name: st_name.clone(),
                                },
                            );
                            bound = true;
                        }
                    }
                    "position" => {
                        let v = self.make_physical_input("position", &param.ty);
                        self.locals.insert(param.name.clone(), v);
                        bound = true;
                    }
                    "thread_position_in_grid" => {
                        let v = self.make_thread_vec(&param.ty, self.trace.tid, t);
                        self.locals.insert(param.name.clone(), v);
                        bound = true;
                    }
                    "thread_position_in_threadgroup" => {
                        let v = self.make_thread_vec(&param.ty, self.trace.gtid, t);
                        self.locals.insert(param.name.clone(), v);
                        bound = true;
                    }
                    "threadgroup_position_in_grid" => {
                        let v = self.make_thread_vec(&param.ty, self.trace.gid, t);
                        self.locals.insert(param.name.clone(), v);
                        bound = true;
                    }
                    "thread_index_in_threadgroup" => {
                        let [lx, ly, _] = self.module.metadata.local_size.unwrap_or([1, 1, 1]);
                        let lx_b = self.dag.lit_bv(u64::from(lx), 32);
                        let lxy_b = self.dag.lit_bv(u64::from(lx) * u64::from(ly), 32);
                        let ye = format!(
                            "(bvmul {} {})",
                            self.dag.name(self.trace.gtid[1]),
                            self.dag.name(lx_b)
                        );
                        let y = self.dag.define(
                            "msl_giy",
                            SmtSort::Bv(32),
                            ye,
                            vec![self.trace.gtid[1], lx_b],
                        );
                        let ze = format!(
                            "(bvmul {} {})",
                            self.dag.name(self.trace.gtid[2]),
                            self.dag.name(lxy_b)
                        );
                        let z = self.dag.define(
                            "msl_giz",
                            SmtSort::Bv(32),
                            ze,
                            vec![self.trace.gtid[2], lxy_b],
                        );
                        let xye = format!(
                            "(bvadd {} {})",
                            self.dag.name(self.trace.gtid[0]),
                            self.dag.name(y)
                        );
                        let xy = self.dag.define(
                            "msl_gixy",
                            SmtSort::Bv(32),
                            xye,
                            vec![self.trace.gtid[0], y],
                        );
                        let fe = format!("(bvadd {} {})", self.dag.name(xy), self.dag.name(z));
                        let gidx = self
                            .dag
                            .define("msl_gidx", SmtSort::Bv(32), fe, vec![xy, z]);
                        self.locals.insert(
                            param.name.clone(),
                            SymVal::Scalar(SymScalar {
                                node: gidx,
                                ty: MslScalar::UInt,
                                init: t,
                            }),
                        );
                        bound = true;
                    }
                    _ => {}
                }
            }
            if !bound {
                let _ = stage_inputs;
            }
        }
    }

    fn make_thread_vec(&mut self, ty: &MslType, axes: [NodeId; 3], init: NodeId) -> SymVal {
        match ty {
            MslType::Scalar(_) => SymVal::Scalar(SymScalar {
                node: axes[0],
                ty: MslScalar::UInt,
                init,
            }),
            MslType::Vector { len, .. } => {
                let comps = (0..usize::from(*len))
                    .map(|i| SymScalar {
                        node: axes[i.min(2)],
                        ty: MslScalar::UInt,
                        init,
                    })
                    .collect();
                SymVal::Vector {
                    elem: MslScalar::UInt,
                    comps,
                }
            }
            _ => SymVal::Scalar(SymScalar {
                node: axes[0],
                ty: MslScalar::UInt,
                init,
            }),
        }
    }

    fn make_physical_input(&mut self, key: &str, ty: &MslType) -> SymVal {
        let t = self.dag.lit_bool(true);
        let safe_k: String = key
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let suf = if self.lane_tag.is_empty() {
            String::new()
        } else {
            format!("_{}", self.lane_tag)
        };
        match ty {
            MslType::Scalar(sc) => {
                if *sc == MslScalar::Half {
                    self.trace.used_half = true;
                }
                let sort = scalar_to_sort(*sc);
                let n = self
                    .dag
                    .declare_const(format!("msl_in_{safe_k}{suf}"), sort);
                SymVal::Scalar(SymScalar {
                    node: n,
                    ty: *sc,
                    init: t,
                })
            }
            MslType::Vector { elem, len, .. } => {
                if *elem == MslScalar::Half {
                    self.trace.used_half = true;
                }
                let sort = scalar_to_sort(*elem);
                let comps = (0..usize::from(*len))
                    .map(|c| {
                        let n = self
                            .dag
                            .declare_const(format!("msl_in_{safe_k}_c{c}{suf}"), sort);
                        SymScalar {
                            node: n,
                            ty: *elem,
                            init: t,
                        }
                    })
                    .collect();
                SymVal::Vector { elem: *elem, comps }
            }
            _ => {
                let n = self.dag.declare_opaque(
                    "msl_in_unsup",
                    SmtSort::Fp(32),
                    "stage_input_signature",
                    format!("unsupported stage_in type {ty:?}"),
                    vec![],
                );
                self.trace.opaques.push(OpaqueRef {
                    node: self.dag.name(n).to_owned(),
                    op_name: "stage_input_signature".into(),
                    reason: format!("unsupported stage_in type {ty:?}"),
                });
                SymVal::Scalar(SymScalar {
                    node: n,
                    ty: MslScalar::Float,
                    init: t,
                })
            }
        }
    }

    fn make_uninit_val(&mut self, ty: &MslType) -> SymVal {
        let f = self.dag.lit_bool(false);
        match ty {
            MslType::Scalar(sc) => {
                if *sc == MslScalar::Half {
                    self.trace.used_half = true;
                }
                SymVal::Scalar(SymScalar {
                    node: self.zero_of_scalar(*sc),
                    ty: *sc,
                    init: f,
                })
            }
            MslType::Vector { elem, len, .. } => {
                if *elem == MslScalar::Half {
                    self.trace.used_half = true;
                }
                let z = self.zero_of_scalar(*elem);
                SymVal::Vector {
                    elem: *elem,
                    comps: vec![
                        SymScalar {
                            node: z,
                            ty: *elem,
                            init: f,
                        };
                        usize::from(*len)
                    ],
                }
            }
            MslType::Struct(st_name) => {
                let mut fields = BTreeMap::new();
                if let Some(st) = self.module.structs.get(st_name).cloned() {
                    for fl in st.fields {
                        fields.insert(fl.name, self.make_uninit_val(&fl.ty));
                    }
                }
                SymVal::Struct {
                    name: st_name.clone(),
                    fields,
                }
            }
            _ => SymVal::Scalar(SymScalar {
                node: self.dag.lit_bv(0, 32),
                ty: MslScalar::UInt,
                init: f,
            }),
        }
    }

    fn zero_of_scalar(&mut self, sc: MslScalar) -> NodeId {
        match sc {
            MslScalar::Bool => self.dag.lit_bool(false),
            MslScalar::Char | MslScalar::UChar => self.dag.lit_bv(0, 8),
            MslScalar::Short | MslScalar::UShort => self.dag.lit_bv(0, 16),
            MslScalar::Int | MslScalar::UInt => self.dag.lit_bv(0, 32),
            MslScalar::Half => self.lit_f16(0.0),
            MslScalar::Float => self.dag.lit_f32(0.0),
        }
    }

    fn lit_f16(&mut self, v: f32) -> NodeId {
        self.trace.used_half = true;
        let bits = f32_to_f16_bits_rne(v);
        let expr = format!("((_ to_fp 5 11) #x{bits:04x})");
        self.dag.define("msl_h", SmtSort::Fp(16), expr, vec![])
    }

    fn flush_fp16(&mut self, h: NodeId) -> NodeId {
        if !self.ftz_fp16 {
            return h;
        }
        let ze = format!(
            "(ite (fp.isNegative {}) (_ -zero 5 11) (_ +zero 5 11))",
            self.dag.name(h)
        );
        let z = self.dag.define("msl_hz", SmtSort::Fp(16), ze, vec![h]);
        let fe = format!(
            "(ite (fp.isSubnormal {}) {} {})",
            self.dag.name(h),
            self.dag.name(z),
            self.dag.name(h)
        );
        self.dag.define("msl_hftz", SmtSort::Fp(16), fe, vec![h, z])
    }

    fn record_read_init(&mut self, v: &SymVal) {
        let act = self.active_reach();
        let t = self.dag.lit_bool(true);
        match v {
            SymVal::Scalar(s) => {
                if s.init != t {
                    let ge = format!(
                        "(and {} (not {}))",
                        self.dag.name(act),
                        self.dag.name(s.init)
                    );
                    let g = self
                        .dag
                        .define("msl_uninit", SmtSort::Bool, ge, vec![act, s.init]);
                    self.trace.uninit_reads.push(g);
                }
            }
            SymVal::Vector { comps, .. } => {
                for c in comps {
                    if c.init != t {
                        let ge = format!(
                            "(and {} (not {}))",
                            self.dag.name(act),
                            self.dag.name(c.init)
                        );
                        let g = self
                            .dag
                            .define("msl_uninit", SmtSort::Bool, ge, vec![act, c.init]);
                        self.trace.uninit_reads.push(g);
                    }
                }
            }
            SymVal::Struct { fields, .. } => {
                for fv in fields.values() {
                    self.record_read_init(fv);
                }
            }
            SymVal::ResourceRef { .. } | SymVal::StageInParam { .. } => {}
        }
    }

    fn convert_scalar(&mut self, src: SymScalar, dst: MslScalar) -> SymScalar {
        if dst == MslScalar::Half || src.ty == MslScalar::Half {
            self.trace.used_half = true;
        }
        if src.ty == dst {
            let n = if dst == MslScalar::Half {
                self.flush_fp16(src.node)
            } else {
                src.node
            };
            return SymScalar {
                node: n,
                ty: dst,
                init: src.init,
            };
        }

        let act = self.active_reach();
        let node = match (src.ty, dst) {
            // Integer -> Integer: widen/truncate by SOURCE signedness, re-tag DESTINATION signedness!
            (s, d) if s.is_int() && d.is_int() => {
                let sw = s.bit_width();
                let dw = d.bit_width();
                if dw == sw {
                    src.node
                } else if dw > sw {
                    let diff = dw - sw;
                    let op = if s.is_signed_int() {
                        "sign_extend"
                    } else {
                        "zero_extend"
                    };
                    let e = format!("((_ {op} {diff}) {})", self.dag.name(src.node));
                    self.dag
                        .define("msl_ext", SmtSort::Bv(dw), e, vec![src.node])
                } else {
                    let hi = dw - 1;
                    let e = format!("((_ extract {hi} 0) {})", self.dag.name(src.node));
                    self.dag
                        .define("msl_trunc", SmtSort::Bv(dw), e, vec![src.node])
                }
            }
            // Bool -> Int
            (MslScalar::Bool, d) if d.is_int() => {
                let dw = d.bit_width();
                let one = self.dag.lit_bv(1, dw);
                let zero = self.dag.lit_bv(0, dw);
                let e = format!(
                    "(ite {} {} {})",
                    self.dag.name(src.node),
                    self.dag.name(one),
                    self.dag.name(zero)
                );
                self.dag
                    .define("msl_b2i", SmtSort::Bv(dw), e, vec![src.node, one, zero])
            }
            // Int -> Bool
            (s, MslScalar::Bool) if s.is_int() => {
                let z = self.dag.lit_bv(0, s.bit_width());
                let e = format!(
                    "(distinct {} {})",
                    self.dag.name(src.node),
                    self.dag.name(z)
                );
                self.dag
                    .define("msl_i2b", SmtSort::Bool, e, vec![src.node, z])
            }
            // Int -> Float / Half (respects SOURCE signedness!)
            (s, d) if s.is_int() && d.is_float() => {
                let (eb, sb, dw) = if d == MslScalar::Half {
                    (5, 11, 16)
                } else {
                    (8, 24, 32)
                };
                let conv = if s.is_signed_int() {
                    format!("((_ to_fp {eb} {sb}) RNE {})", self.dag.name(src.node))
                } else {
                    format!(
                        "((_ to_fp_unsigned {eb} {sb}) RNE {})",
                        self.dag.name(src.node)
                    )
                };
                let f = self
                    .dag
                    .define("msl_i2f", SmtSort::Fp(dw), conv, vec![src.node]);
                if d == MslScalar::Half {
                    self.flush_fp16(f)
                } else {
                    f
                }
            }
            // Float -> Half (RNE + optional FP16 FTZ)
            (MslScalar::Float, MslScalar::Half) => {
                let e = format!("((_ to_fp 5 11) RNE {})", self.dag.name(src.node));
                let h = self
                    .dag
                    .define("msl_f2h", SmtSort::Fp(16), e, vec![src.node]);
                self.flush_fp16(h)
            }
            // Half -> Float (DAZ on FP16 input when ftz_fp16=true!)
            (MslScalar::Half, MslScalar::Float) => {
                let h = self.flush_fp16(src.node);
                let e = format!("((_ to_fp 8 24) RNE {})", self.dag.name(h));
                self.dag.define("msl_h2f", SmtSort::Fp(32), e, vec![h])
            }
            // Float / Half -> Int (RTZ + STRICT representable-range guard -> fail-closed UNKNOWN if out of range!)
            (s, d) if s.is_float() && d.is_int() => {
                let f32_n = if s == MslScalar::Half {
                    let h = self.flush_fp16(src.node);
                    let e = format!("((_ to_fp 8 24) RNE {})", self.dag.name(h));
                    self.dag.define("msl_h2f", SmtSort::Fp(32), e, vec![h])
                } else {
                    src.node
                };
                let dw = d.bit_width();
                let (min_f, max_f) = match d {
                    MslScalar::Char => (-128.0f32, 127.0f32),
                    MslScalar::UChar => (0.0f32, 255.0f32),
                    MslScalar::Short => (-32768.0f32, 32767.0f32),
                    MslScalar::UShort => (0.0f32, 65535.0f32),
                    MslScalar::Int => (-2_147_483_648.0f32, 2_147_483_520.0f32),
                    MslScalar::UInt => (0.0f32, 4_294_967_040.0f32),
                    _ => (0.0, 0.0),
                };
                let lo = self.dag.lit_f32(min_f);
                let hi = self.dag.lit_f32(max_f);
                let fn_ = self.dag.name(f32_n);
                let bad_e = format!(
                    "(and {} (or (fp.isNaN {fn_}) (fp.isInfinite {fn_}) (fp.lt {fn_} {}) (fp.gt {fn_} {})))",
                    self.dag.name(act),
                    self.dag.name(lo),
                    self.dag.name(hi)
                );
                let bad = self.dag.define(
                    "msl_f2i_oob",
                    SmtSort::Bool,
                    bad_e,
                    vec![act, f32_n, lo, hi],
                );
                self.trace.range_guards.push((
                    bad,
                    format!(
                        "float-to-{} conversion out of representable range",
                        d.canonical_name()
                    ),
                ));
                let op = if d.is_signed_int() {
                    "fp.to_sbv"
                } else {
                    "fp.to_ubv"
                };
                let e = format!("((_ {op} {dw}) RTZ {})", self.dag.name(f32_n));
                self.dag.define("msl_f2i", SmtSort::Bv(dw), e, vec![f32_n])
            }
            // Float -> Bool
            (s, MslScalar::Bool) if s.is_float() => {
                let e = format!("(not (fp.isZero {}))", self.dag.name(src.node));
                self.dag.define("msl_f2b", SmtSort::Bool, e, vec![src.node])
            }
            // Bool -> Float
            (MslScalar::Bool, d) if d.is_float() => {
                let (one, zero) = if d == MslScalar::Half {
                    (self.lit_f16(1.0), self.lit_f16(0.0))
                } else {
                    (self.dag.lit_f32(1.0), self.dag.lit_f32(0.0))
                };
                let e = format!(
                    "(ite {} {} {})",
                    self.dag.name(src.node),
                    self.dag.name(one),
                    self.dag.name(zero)
                );
                self.dag.define(
                    "msl_b2f",
                    SmtSort::Fp(d.bit_width()),
                    e,
                    vec![src.node, one, zero],
                )
            }
            _ => src.node,
        };

        SymScalar {
            node,
            ty: dst,
            init: src.init,
        }
    }

    fn convert_val(&mut self, val: SymVal, target: &MslType) -> SymVal {
        match (val, target) {
            (SymVal::Scalar(s), MslType::Scalar(dst)) => {
                SymVal::Scalar(self.convert_scalar(s, *dst))
            }
            (SymVal::Scalar(s), MslType::Vector { elem, len, .. }) => {
                let c = self.convert_scalar(s, *elem);
                SymVal::Vector {
                    elem: *elem,
                    comps: vec![c; usize::from(*len)],
                }
            }
            (SymVal::Vector { comps, .. }, MslType::Vector { elem, len, .. }) => {
                let mut out = Vec::with_capacity(usize::from(*len));
                for i in 0..usize::from(*len) {
                    let src = comps.get(i).copied().or_else(|| comps.first().copied());
                    if let Some(sc) = src {
                        out.push(self.convert_scalar(sc, *elem));
                    }
                }
                SymVal::Vector {
                    elem: *elem,
                    comps: out,
                }
            }
            (SymVal::Vector { comps, .. }, MslType::Scalar(dst)) => {
                if let Some(first) = comps.first().copied() {
                    SymVal::Scalar(self.convert_scalar(first, *dst))
                } else {
                    self.make_uninit_val(target)
                }
            }
            (other, _) => other,
        }
    }

    fn select_scalar(&mut self, cond: NodeId, t: SymScalar, f: SymScalar) -> SymScalar {
        let bt = self.dag.lit_bool(true);
        let bf = self.dag.lit_bool(false);
        if cond == bt {
            return t;
        }
        if cond == bf {
            return f;
        }
        let f_conv = if f.ty != t.ty {
            self.convert_scalar(f, t.ty)
        } else {
            f
        };
        let sort = scalar_to_sort(t.ty);
        let ve = format!(
            "(ite {} {} {})",
            self.dag.name(cond),
            self.dag.name(t.node),
            self.dag.name(f_conv.node)
        );
        let node = self
            .dag
            .define("msl_sel", sort, ve, vec![cond, t.node, f_conv.node]);
        let init = if t.init == f_conv.init {
            t.init
        } else {
            let ie = format!(
                "(ite {} {} {})",
                self.dag.name(cond),
                self.dag.name(t.init),
                self.dag.name(f_conv.init)
            );
            self.dag.define(
                "msl_seli",
                SmtSort::Bool,
                ie,
                vec![cond, t.init, f_conv.init],
            )
        };
        SymScalar {
            node,
            ty: t.ty,
            init,
        }
    }

    fn select_val(&mut self, cond: NodeId, t: SymVal, f: SymVal) -> SymVal {
        let bt = self.dag.lit_bool(true);
        let bf = self.dag.lit_bool(false);
        if cond == bt {
            return t;
        }
        if cond == bf {
            return f;
        }
        match (t, f) {
            (SymVal::Scalar(a), SymVal::Scalar(b)) => {
                SymVal::Scalar(self.select_scalar(cond, a, b))
            }
            (SymVal::Vector { elem, comps: ca }, SymVal::Vector { comps: cb, .. }) => {
                let mut comps = Vec::with_capacity(ca.len());
                for (a, b) in ca.into_iter().zip(cb) {
                    comps.push(self.select_scalar(cond, a, b));
                }
                SymVal::Vector { elem, comps }
            }
            (SymVal::Struct { name, fields: fa }, SymVal::Struct { fields: mut fb, .. }) => {
                let mut fields = BTreeMap::new();
                for (k, va) in fa {
                    if let Some(vb) = fb.remove(&k) {
                        fields.insert(k, self.select_val(cond, va, vb));
                    } else {
                        fields.insert(k, va);
                    }
                }
                SymVal::Struct { name, fields }
            }
            (a, _) => a,
        }
    }

    fn exec_stmts(&mut self, stmts: &[MslStmt]) {
        for st in stmts {
            self.exec_stmt(st);
        }
    }

    fn exec_stmt(&mut self, st: &MslStmt) {
        match st {
            MslStmt::Block(b) => self.exec_stmts(b),
            MslStmt::Unsupported { kind, detail } => {
                self.trace.opaques.push(OpaqueRef {
                    node: kind.clone(),
                    op_name: kind.clone(),
                    reason: detail.clone(),
                });
            }
            MslStmt::VarDecl {
                ty,
                name,
                init,
                is_threadgroup,
            } => {
                if *is_threadgroup {
                    self.locals.insert(
                        name.clone(),
                        SymVal::ResourceRef {
                            physical_key: format!("tg:{name}"),
                            ty: ty.clone(),
                        },
                    );
                    return;
                }
                let val = if let Some(init_e) = init {
                    self.stmt_read_spans.clear();
                    let evaluated = self.eval_expr(init_e);
                    self.record_read_init(&evaluated);
                    if self.enable_sep_heap {
                        let mut spans = std::mem::take(&mut self.stmt_read_spans);
                        spans.extend(self.collect_expr_read_footprints(init_e));
                        self.var_footprints.record(name.clone(), spans);
                    }
                    self.convert_val(evaluated, ty)
                } else {
                    self.make_uninit_val(ty)
                };
                self.locals.insert(name.clone(), val);
            }
            MslStmt::Assign { lhs, op, rhs } => {
                self.stmt_read_spans.clear();
                let rval = self.eval_expr(rhs);
                self.record_read_init(&rval);
                let final_rhs = if op == "=" {
                    rval
                } else {
                    let cur = self.eval_expr(lhs);
                    self.record_read_init(&cur);
                    let bin = op.trim_end_matches('=');
                    self.eval_binary_val(bin, cur, rval)
                };
                if self.enable_sep_heap {
                    let extra = self.collect_expr_read_footprints(rhs);
                    self.stmt_read_spans.extend(extra);
                    if let MslExpr::Ident(vname) = lhs {
                        let spans = std::mem::take(&mut self.stmt_read_spans);
                        self.var_footprints.record(vname.clone(), spans);
                    }
                }
                self.assign_lvalue(lhs, final_rhs);
            }
            MslStmt::Expr(e) => {
                let _ = self.eval_expr(e);
            }
            MslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cval = self.eval_expr(cond);
                self.record_read_init(&cval);
                let cbool = self.val_as_bool(&cval);
                let saved_reach = self.reach;
                let saved_locals = self.locals.clone();

                // Then branch
                let then_r_e = format!(
                    "(and {} {})",
                    self.dag.name(saved_reach),
                    self.dag.name(cbool)
                );
                self.reach =
                    self.dag
                        .define("msl_th", SmtSort::Bool, then_r_e, vec![saved_reach, cbool]);
                self.exec_stmts(then_body);
                let then_locals = self.locals.clone();

                // Else branch
                self.locals = saved_locals;
                let else_r_e = format!(
                    "(and {} (not {}))",
                    self.dag.name(saved_reach),
                    self.dag.name(cbool)
                );
                self.reach =
                    self.dag
                        .define("msl_el", SmtSort::Bool, else_r_e, vec![saved_reach, cbool]);
                self.exec_stmts(else_body);
                let else_locals = self.locals.clone();

                // Merge locals per-leaf using `cbool`!
                self.reach = saved_reach;
                let mut merged = BTreeMap::new();
                for (k, ev) in else_locals {
                    if let Some(tv) = then_locals.get(&k) {
                        merged.insert(k, self.select_val(cbool, tv.clone(), ev));
                    } else {
                        merged.insert(k, ev);
                    }
                }
                self.locals = merged;
            }
            MslStmt::Return(expr_opt) => {
                let act = self.active_reach();
                if let Some(expr) = expr_opt {
                    let raw = self.eval_expr(expr);
                    self.record_read_init(&raw);
                    // CRITICAL: convert direct return value to declared return type BEFORE branch merge!
                    let ret_ty = self.entry.return_type.clone();
                    let converted = self.convert_val(raw, &ret_ty);
                    if let Some(prev) = self.return_val.take() {
                        self.return_val = Some(self.select_val(act, converted, prev));
                    } else {
                        self.return_val = Some(converted);
                    }
                    let rr_e = format!(
                        "(or {} {})",
                        self.dag.name(self.return_reach),
                        self.dag.name(act)
                    );
                    self.return_reach = self.dag.define(
                        "msl_retr",
                        SmtSort::Bool,
                        rr_e,
                        vec![self.return_reach, act],
                    );
                }
                let hr_e = format!(
                    "(or {} {})",
                    self.dag.name(self.has_returned),
                    self.dag.name(act)
                );
                self.has_returned =
                    self.dag
                        .define("msl_ret", SmtSort::Bool, hr_e, vec![self.has_returned, act]);
            }
        }
    }

    fn assign_lvalue(&mut self, lhs: &MslExpr, rhs: SymVal) {
        let act = self.active_reach();
        let t = self.dag.lit_bool(true);
        match lhs {
            MslExpr::Ident(name) => {
                let cur = self.locals.get(name).cloned();
                let rhs_marked = mark_initialized(rhs, t);
                let next = match cur {
                    Some(prev) => {
                        let ty_hint = symval_type_hint(&prev);
                        let conv = self.convert_val(rhs_marked, &ty_hint);
                        self.select_val(act, conv, prev)
                    }
                    None => rhs_marked,
                };
                self.locals.insert(name.clone(), next);
            }
            MslExpr::Member { base, field } => {
                if let MslExpr::Ident(var_name) = base.as_ref() {
                    if let Some(cur) = self.locals.get(var_name).cloned() {
                        let rhs_marked = mark_initialized(rhs, t);
                        match cur {
                            SymVal::Vector { elem, mut comps } => {
                                let rhs_sc = self.val_to_scalars(&rhs_marked);
                                let lanes = swizzle_indices(field);
                                for (k, lane_idx) in lanes.into_iter().enumerate() {
                                    if let Some(slot) = comps.get_mut(lane_idx) {
                                        if let Some(src) = rhs_sc.get(k).or_else(|| rhs_sc.first())
                                        {
                                            let conv = self.convert_scalar(*src, elem);
                                            let init_val = SymScalar { init: t, ..conv };
                                            *slot = self.select_scalar(act, init_val, *slot);
                                        }
                                    }
                                }
                                self.locals
                                    .insert(var_name.clone(), SymVal::Vector { elem, comps });
                            }
                            SymVal::Struct {
                                name: sname,
                                mut fields,
                            } => {
                                if let Some(prev_f) = fields.get(field).cloned() {
                                    let f_ty = symval_type_hint(&prev_f);
                                    let conv = self.convert_val(rhs_marked, &f_ty);
                                    let merged = self.select_val(act, conv, prev_f);
                                    fields.insert(field.clone(), merged);
                                }
                                self.locals.insert(
                                    var_name.clone(),
                                    SymVal::Struct {
                                        name: sname,
                                        fields,
                                    },
                                );
                            }
                            _ => {}
                        }
                    }
                }
            }
            MslExpr::Index { base, index } => {
                let idx_v = self.eval_expr(index);
                self.record_read_init(&idx_v);
                let idx_bv = self.val_as_bv32(&idx_v);
                if let Some((phys_key, elem_ty)) = self.resolve_buffer_target(base) {
                    let conv = self.convert_val(rhs, &elem_ty);
                    let values = self.val_to_scalars(&conv);
                    if self.enable_sep_heap {
                        let region = HeapRegionId::Buffer(phys_key.clone());
                        let elem_bytes = elem_ty
                            .byte_size_and_align(&self.module.structs)
                            .map(|(sz, _)| sz)
                            .unwrap_or(4)
                            .clamp(1, 16);
                        let range = SymByteRange::from_dag_elem_index(
                            self.dag,
                            idx_bv,
                            elem_bytes,
                            0,
                            elem_bytes,
                            vec![],
                        );
                        let mut read_spans = std::mem::take(&mut self.stmt_read_spans);
                        read_spans.extend(self.collect_expr_read_footprints(index));
                        self.msl_sep_heap_write(region, range, &values, act, read_spans);
                    }
                    self.trace.writes.push(MslWriteEvent {
                        physical_key: phys_key,
                        index_x: idx_bv,
                        index_y: None,
                        values,
                        reach: act,
                    });
                }
            }
            _ => {}
        }
    }

    fn resolve_buffer_target(&mut self, expr: &MslExpr) -> Option<(String, MslType)> {
        match expr {
            MslExpr::Ident(name) => {
                if let Some(SymVal::ResourceRef { physical_key, ty }) = self.locals.get(name) {
                    let elem = match ty {
                        MslType::Pointer { pointee, .. } => pointee.as_ref().clone(),
                        other => other.clone(),
                    };
                    return Some((physical_key.clone(), elem));
                }
                None
            }
            MslExpr::Member { base, field } => {
                let MslExpr::Ident(parent_name) = base.as_ref() else {
                    return None;
                };
                let (parent_key, st_name) = match self.locals.get(parent_name) {
                    Some(SymVal::ResourceRef {
                        physical_key,
                        ty: MslType::Pointer { pointee, .. },
                    }) => {
                        if let MslType::Struct(sn) = pointee.as_ref() {
                            (physical_key.clone(), sn.clone())
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                };
                let st = self.module.structs.get(&st_name)?;
                let fl = st.fields.iter().find(|f| f.name == *field)?;
                let id_idx = fl
                    .attrs
                    .iter()
                    .find(|a| a.name == "id")
                    .and_then(|a| a.parsed_index)?;
                let elem = match &fl.ty {
                    MslType::Pointer { pointee, .. } => pointee.as_ref().clone(),
                    other => other.clone(),
                };
                Some((format!("{parent_key}:id{id_idx}"), elem))
            }
            _ => None,
        }
    }

    fn resolve_resource_key(&self, expr: &MslExpr) -> Option<(String, MslType)> {
        match expr {
            MslExpr::Ident(name) => match self.locals.get(name) {
                Some(SymVal::ResourceRef { physical_key, ty }) => {
                    Some((physical_key.clone(), ty.clone()))
                }
                _ => None,
            },
            MslExpr::Member { base, field } => {
                let MslExpr::Ident(parent_name) = base.as_ref() else {
                    return None;
                };
                let (parent_key, st_name) = match self.locals.get(parent_name) {
                    Some(SymVal::ResourceRef {
                        physical_key,
                        ty: MslType::Pointer { pointee, .. },
                    }) => {
                        if let MslType::Struct(sn) = pointee.as_ref() {
                            (physical_key.clone(), sn.clone())
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                };
                let st = self.module.structs.get(&st_name)?;
                let fl = st.fields.iter().find(|f| f.name == *field)?;
                let id_idx = fl
                    .attrs
                    .iter()
                    .find(|a| a.name == "id")
                    .and_then(|a| a.parsed_index)?;
                Some((format!("{parent_key}:id{id_idx}"), fl.ty.clone()))
            }
            _ => None,
        }
    }

    fn eval_expr(&mut self, expr: &MslExpr) -> SymVal {
        let t = self.dag.lit_bool(true);
        match expr {
            MslExpr::BoolLit(b) => SymVal::Scalar(SymScalar {
                node: self.dag.lit_bool(*b),
                ty: MslScalar::Bool,
                init: t,
            }),
            MslExpr::IntLit {
                value, unsigned, ..
            } => {
                let ty = if *unsigned {
                    MslScalar::UInt
                } else {
                    MslScalar::Int
                };
                SymVal::Scalar(SymScalar {
                    node: self.dag.lit_bv(*value, 32),
                    ty,
                    init: t,
                })
            }
            MslExpr::FloatLit { value, is_half } => {
                if *is_half {
                    let h = self.lit_f16(*value as f32);
                    let h = self.flush_fp16(h);
                    SymVal::Scalar(SymScalar {
                        node: h,
                        ty: MslScalar::Half,
                        init: t,
                    })
                } else {
                    SymVal::Scalar(SymScalar {
                        node: self.dag.lit_f32(*value as f32),
                        ty: MslScalar::Float,
                        init: t,
                    })
                }
            }
            MslExpr::Ident(name) => {
                if let Some(v) = self.locals.get(name).cloned() {
                    return v;
                }
                let n = self.dag.declare_opaque(
                    "msl_unk_id",
                    SmtSort::Bv(32),
                    "unknown_ident",
                    format!("unresolved MSL identifier '{name}'"),
                    vec![],
                );
                self.trace.opaques.push(OpaqueRef {
                    node: self.dag.name(n).to_owned(),
                    op_name: "unknown_ident".into(),
                    reason: format!("unresolved MSL identifier '{name}'"),
                });
                SymVal::Scalar(SymScalar {
                    node: n,
                    ty: MslScalar::UInt,
                    init: t,
                })
            }
            MslExpr::Member { base, field } => {
                // Check argument buffer resource member first
                if let Some((key, ty)) = self.resolve_resource_key(expr) {
                    return SymVal::ResourceRef {
                        physical_key: key,
                        ty,
                    };
                }
                let bv = self.eval_expr(base);
                match bv {
                    SymVal::StageInParam { struct_name } => {
                        if let Some(st) = self.module.structs.get(&struct_name).cloned() {
                            if let Some(fl) = st.fields.iter().find(|f| f.name == *field) {
                                let phys_key = stage_in_field_physical_key(fl);
                                return self.make_physical_input(&phys_key, &fl.ty);
                            }
                        }
                        self.make_uninit_val(&MslType::Scalar(MslScalar::Float))
                    }
                    SymVal::ResourceRef {
                        physical_key,
                        ty: MslType::Pointer { pointee, .. },
                    } => {
                        // Constant buffer struct field access: `Shader.dims` -> shared physical const!
                        if let MslType::Struct(st_name) = pointee.as_ref() {
                            if let Some(st) = self.module.structs.get(st_name).cloned() {
                                if let Some(fl) = st.fields.iter().find(|f| f.name == *field) {
                                    let fidx = st
                                        .fields
                                        .iter()
                                        .position(|x| x.name == *field)
                                        .unwrap_or(0);
                                    return self.make_physical_input(
                                        &format!("{physical_key}_f{fidx}"),
                                        &fl.ty,
                                    );
                                }
                            }
                        }
                        self.make_uninit_val(&MslType::Scalar(MslScalar::Float))
                    }
                    SymVal::Struct { fields, .. } => fields
                        .get(field)
                        .cloned()
                        .unwrap_or_else(|| self.make_uninit_val(&MslType::Scalar(MslScalar::UInt))),
                    SymVal::Vector { elem, comps } => {
                        let lanes = swizzle_indices(field);
                        if lanes.len() == 1 {
                            let s = comps.get(lanes[0]).copied().unwrap_or(SymScalar {
                                node: self.zero_of_scalar(elem),
                                ty: elem,
                                init: t,
                            });
                            SymVal::Scalar(s)
                        } else {
                            let out = lanes
                                .into_iter()
                                .map(|i| {
                                    comps.get(i).copied().unwrap_or(SymScalar {
                                        node: self.zero_of_scalar(elem),
                                        ty: elem,
                                        init: t,
                                    })
                                })
                                .collect();
                            SymVal::Vector { elem, comps: out }
                        }
                    }
                    SymVal::Scalar(s) => {
                        // Broadcast swizzle like `x.xxx`
                        let lanes = swizzle_indices(field);
                        if lanes.len() <= 1 {
                            SymVal::Scalar(s)
                        } else {
                            SymVal::Vector {
                                elem: s.ty,
                                comps: vec![s; lanes.len()],
                            }
                        }
                    }
                    SymVal::ResourceRef { .. } => {
                        self.make_uninit_val(&MslType::Scalar(MslScalar::UInt))
                    }
                }
            }
            MslExpr::Index { base, index } => {
                let idx_v = self.eval_expr(index);
                self.record_read_init(&idx_v);
                let idx_bv = self.val_as_bv32(&idx_v);
                if let Some((phys_key, elem_ty)) = self.resolve_buffer_target(base) {
                    return self.read_physical_buffer(&phys_key, idx_bv, &elem_ty);
                }
                let bv = self.eval_expr(base);
                if let SymVal::Vector { comps, .. } = bv {
                    if let MslExpr::IntLit { value, .. } = index.as_ref() {
                        if let Some(&sc) = comps.get(*value as usize) {
                            return SymVal::Scalar(sc);
                        }
                    }
                }
                self.make_uninit_val(&MslType::Scalar(MslScalar::UInt))
            }
            MslExpr::Unary { op, operand } => {
                let v = self.eval_expr(operand);
                self.record_read_init(&v);
                self.eval_unary_val(op, v)
            }
            MslExpr::Binary { op, lhs, rhs } => {
                let lv = self.eval_expr(lhs);
                let rv = self.eval_expr(rhs);
                self.record_read_init(&lv);
                self.record_read_init(&rv);
                self.eval_binary_val(op, lv, rv)
            }
            MslExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => {
                let cv = self.eval_expr(cond);
                self.record_read_init(&cv);
                let cb = self.val_as_bool(&cv);
                let tv = self.eval_expr(then_e);
                let ev = self.eval_expr(else_e);
                self.select_val(cb, tv, ev)
            }
            MslExpr::Cast { target, expr } => {
                let inner = self.eval_expr(expr);
                self.record_read_init(&inner);
                self.convert_val(inner, target)
            }
            MslExpr::Call { callee, args } => self.eval_call(callee, args),
            MslExpr::MethodCall {
                receiver,
                method,
                args,
            } => self.eval_method_call(receiver, method, args),
            MslExpr::InitList(items) => {
                let mut scs = Vec::new();
                for it in items {
                    let v = self.eval_expr(it);
                    self.record_read_init(&v);
                    scs.extend(self.val_to_scalars(&v));
                }
                let elem = scs.first().map(|s| s.ty).unwrap_or(MslScalar::Float);
                if scs.len() == 1 {
                    SymVal::Scalar(scs[0])
                } else {
                    SymVal::Vector { elem, comps: scs }
                }
            }
        }
    }

    fn read_physical_buffer(
        &mut self,
        phys_key: &str,
        idx_bv: NodeId,
        elem_ty: &MslType,
    ) -> SymVal {
        let t = self.dag.lit_bool(true);
        let safe_k: String = phys_key
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        if !self.enable_sep_heap
            && self.trace.writes.iter().any(|w| {
                w.physical_key == phys_key
                    || (!phys_key.starts_with("tg:") && !w.physical_key.starts_with("tg:"))
            })
        {
            self.trace.opaques.push(OpaqueRef {
                node: phys_key.into(),
                op_name: "buffer read after write".into(),
                reason: "prior buffer writes may supply the indexed value".into(),
            });
            return self.make_uninit_val(elem_ty);
        }
        if self.enable_sep_heap
            && phys_key.starts_with("tg:")
            && self.module.metadata.local_size != Some([1, 1, 1])
        {
            let node = self.dag.declare_opaque(
                "msl_shared",
                SmtSort::Bv(32),
                "threadgroup load",
                "inter-invocation threadgroup state is not modeled",
                vec![idx_bv, self.reach],
            );
            self.trace.opaques.push(OpaqueRef {
                node: self.dag.name(node).into(),
                op_name: "threadgroup load".into(),
                reason: "inter-invocation threadgroup state is not modeled".into(),
            });
            return self.make_uninit_val(elem_ty);
        }
        if self.enable_sep_heap {
            let act = self.active_reach();
            let region = HeapRegionId::Buffer(phys_key.to_string());
            let elem_bytes = elem_ty
                .byte_size_and_align(&self.module.structs)
                .map(|(sz, _)| sz)
                .unwrap_or(4)
                .clamp(1, 16);
            let range = SymByteRange::from_dag_elem_index(
                self.dag,
                idx_bv,
                elem_bytes,
                0,
                elem_bytes,
                vec![],
            );
            self.stmt_read_spans.push(AccessSpan {
                region: region.clone(),
                range: range.clone(),
            });
            let mem_name = format!("msl_buf_{safe_k}");
            return match elem_ty {
                MslType::Scalar(sc) => {
                    if *sc == MslScalar::Half {
                        self.trace.used_half = true;
                    }
                    let n = self.sep_heap.read(
                        self.dag,
                        &region,
                        &range,
                        act,
                        scalar_to_sort(*sc),
                        &mem_name,
                    );
                    SymVal::Scalar(SymScalar {
                        node: n,
                        ty: *sc,
                        init: t,
                    })
                }
                MslType::Vector { elem, len, .. } => {
                    if *elem == MslScalar::Half {
                        self.trace.used_half = true;
                    }
                    let sc_bytes = elem.byte_size().max(1);
                    let total_bytes = (sc_bytes * u32::from(*len)).clamp(1, 16);
                    if sc_bytes == 4 && *len >= 2 && *len <= 4 {
                        let mut prange = range;
                        prange.byte_len = total_bytes;
                        let bv = self.sep_heap.read(
                            self.dag,
                            &region,
                            &prange,
                            act,
                            SmtSort::Bv((total_bytes * 8) as u16),
                            &mem_name,
                        );
                        let elem_sort = scalar_to_sort(*elem);
                        let mut comps = Vec::with_capacity(usize::from(*len));
                        for c in 0..u32::from(*len) {
                            let lo = c * 32;
                            let hi = lo + 31;
                            let expr = format!("((_ extract {hi} {lo}) {})", self.dag.name(bv));
                            let lane_bv =
                                self.dag
                                    .define("msl_sep_ext", SmtSort::Bv(32), expr, vec![bv]);
                            let lane = bv_bits_to_sort(self.dag, lane_bv, elem_sort, &[]);
                            comps.push(SymScalar {
                                node: lane,
                                ty: *elem,
                                init: t,
                            });
                        }
                        SymVal::Vector { elem: *elem, comps }
                    } else {
                        let mut comps = Vec::with_capacity(usize::from(*len));
                        for c in 0..u32::from(*len) {
                            let crange = SymByteRange::from_dag_elem_index(
                                self.dag,
                                idx_bv,
                                elem_bytes,
                                c * sc_bytes,
                                sc_bytes,
                                vec![],
                            );
                            let n = self.sep_heap.read(
                                self.dag,
                                &region,
                                &crange,
                                act,
                                scalar_to_sort(*elem),
                                &mem_name,
                            );
                            comps.push(SymScalar {
                                node: n,
                                ty: *elem,
                                init: t,
                            });
                        }
                        SymVal::Vector { elem: *elem, comps }
                    }
                }
                _ => {
                    let n = self.sep_heap.read(
                        self.dag,
                        &region,
                        &range,
                        act,
                        SmtSort::Bv(32),
                        &mem_name,
                    );
                    SymVal::Scalar(SymScalar {
                        node: n,
                        ty: MslScalar::UInt,
                        init: t,
                    })
                }
            };
        }
        match elem_ty {
            MslType::Scalar(sc) => {
                if *sc == MslScalar::Half {
                    self.trace.used_half = true;
                }
                let n = self.dag.initial_memory_read(
                    &format!("msl_buf_{safe_k}"),
                    &format!("msl_buf_{safe_k}"),
                    idx_bv,
                    None,
                    scalar_to_sort(*sc),
                );
                SymVal::Scalar(SymScalar {
                    node: n,
                    ty: *sc,
                    init: t,
                })
            }
            MslType::Vector { elem, len, .. } => {
                if *elem == MslScalar::Half {
                    self.trace.used_half = true;
                }
                let comps = (0..usize::from(*len))
                    .map(|c| {
                        let n = self.dag.initial_memory_read(
                            &format!("msl_buf_{safe_k}_c{c}"),
                            &format!("msl_buf_{safe_k}_c{c}"),
                            idx_bv,
                            None,
                            scalar_to_sort(*elem),
                        );
                        SymScalar {
                            node: n,
                            ty: *elem,
                            init: t,
                        }
                    })
                    .collect();
                SymVal::Vector { elem: *elem, comps }
            }
            _ => {
                let n = self.dag.initial_memory_read(
                    &format!("msl_buf_{safe_k}"),
                    &format!("msl_buf_{safe_k}"),
                    idx_bv,
                    None,
                    SmtSort::Bv(32),
                );
                SymVal::Scalar(SymScalar {
                    node: n,
                    ty: MslScalar::UInt,
                    init: t,
                })
            }
        }
    }

    fn eval_call(&mut self, callee: &str, args: &[MslExpr]) -> SymVal {
        let t = self.dag.lit_bool(true);
        if callee == "threadgroup_barrier" {
            let act = self.active_reach();
            self.sep_heap.fence();
            self.trace.barrier_reaches.push(act);
            return SymVal::Scalar(SymScalar {
                node: self.dag.lit_bv(0, 32),
                ty: MslScalar::UInt,
                init: t,
            });
        }
        if callee == "discard_fragment" {
            let act = self.active_reach();
            let hr_e = format!(
                "(or {} {})",
                self.dag.name(self.has_returned),
                self.dag.name(act)
            );
            self.has_returned = self.dag.define(
                "msl_disc",
                SmtSort::Bool,
                hr_e,
                vec![self.has_returned, act],
            );
            return SymVal::Scalar(SymScalar {
                node: self.dag.lit_bool(false),
                ty: MslScalar::Bool,
                init: t,
            });
        }
        if callee == "level" {
            // `level(0.0f)` wrapper in texture2d::sample
            if let Some(a0) = args.first() {
                return self.eval_expr(a0);
            }
        }
        // Vector/scalar type constructors (`float4(...)`, `uint4(7u)`, `uint2(0u)`, `half2(...)`)
        if let Some(ty) = parse_builtin_value_type(callee) {
            let mut flat = Vec::new();
            for a in args {
                let v = self.eval_expr(a);
                self.record_read_init(&v);
                flat.extend(self.val_to_scalars(&v));
            }
            match ty {
                MslType::Scalar(sc) => {
                    let s = flat
                        .first()
                        .copied()
                        .map(|x| self.convert_scalar(x, sc))
                        .unwrap_or(SymScalar {
                            node: self.zero_of_scalar(sc),
                            ty: sc,
                            init: t,
                        });
                    return SymVal::Scalar(s);
                }
                MslType::Vector { elem, len, .. } => {
                    let mut comps = Vec::with_capacity(usize::from(len));
                    if flat.len() == 1 {
                        let c = self.convert_scalar(flat[0], elem);
                        comps.resize(usize::from(len), c);
                    } else {
                        for i in 0..usize::from(len) {
                            let s = flat
                                .get(i)
                                .copied()
                                .map(|x| self.convert_scalar(x, elem))
                                .unwrap_or(SymScalar {
                                    node: self.zero_of_scalar(elem),
                                    ty: elem,
                                    init: t,
                                });
                            comps.push(s);
                        }
                    }
                    return SymVal::Vector { elem, comps };
                }
                _ => {}
            }
        }

        // Standard math intrinsics
        if matches!(
            callee,
            "abs" | "min" | "max" | "clamp" | "saturate" | "fma" | "sqrt"
        ) {
            let vals: Vec<SymVal> = args
                .iter()
                .map(|a| {
                    let v = self.eval_expr(a);
                    self.record_read_init(&v);
                    v
                })
                .collect();
            return self.eval_math_builtin(callee, &vals);
        }

        // User-defined MSL helper functions (separation heap Helper Call Frame Rule)
        if self.enable_sep_heap {
            if let Some(helper_fn) = self
                .module
                .functions
                .iter()
                .find(|f| f.name == callee && f.stage.is_none())
            {
                return self.exec_msl_helper_call(helper_fn, args);
            }
        }

        // Derivative or atomic -> fail closed opaque
        let opq = self.dag.declare_opaque(
            "msl_call",
            SmtSort::Fp(32),
            callee,
            format!("unmodeled MSL call '{callee}'"),
            vec![],
        );
        self.trace.opaques.push(OpaqueRef {
            node: self.dag.name(opq).to_owned(),
            op_name: callee.to_string(),
            reason: format!("unmodeled MSL call '{callee}'"),
        });
        SymVal::Scalar(SymScalar {
            node: opq,
            ty: MslScalar::Float,
            init: t,
        })
    }

    fn msl_sep_heap_write(
        &mut self,
        region: HeapRegionId,
        range: SymByteRange,
        values: &[SymScalar],
        reach: NodeId,
        read_spans: Vec<AccessSpan>,
    ) {
        if values.is_empty() {
            return;
        }
        if values.len() == 1 {
            let s = values[0];
            let has_opq =
                range.is_addr_opaque_tainted(self.dag) || node_is_opaque_tainted(self.dag, reach);
            let eff = EffectFootprint::write_only(region.clone(), range.clone())
                .with_reads(read_spans)
                .with_barrier_or_opaque(has_opq);
            self.sep_heap
                .write(self.dag, region, range, s.node, reach, eff, vec![]);
            return;
        }
        let all_32 = values.len() <= 4 && values.iter().all(|s| s.ty.byte_size() == 4);
        if all_32 {
            let mut bvs = Vec::with_capacity(values.len());
            for s in values {
                bvs.push(value_to_bv_bits(self.dag, s.node, 4, &[]));
            }
            let mut acc = bvs[bvs.len() - 1];
            let mut acc_bits: u16 = 32;
            for &lo in bvs[..bvs.len() - 1].iter().rev() {
                acc_bits = acc_bits.saturating_add(32);
                let expr = format!("(concat {} {})", self.dag.name(acc), self.dag.name(lo));
                acc = self
                    .dag
                    .define("msl_sep_pack", SmtSort::Bv(acc_bits), expr, vec![acc, lo]);
            }
            let mut prange = range;
            prange.byte_len = (values.len() as u32) * 4;
            let has_opq =
                prange.is_addr_opaque_tainted(self.dag) || node_is_opaque_tainted(self.dag, reach);
            let eff = EffectFootprint::write_only(region.clone(), prange.clone())
                .with_reads(read_spans)
                .with_barrier_or_opaque(has_opq);
            self.sep_heap
                .write(self.dag, region, prange, acc, reach, eff, vec![]);
            return;
        }
        for (i, s) in values.iter().enumerate() {
            let sb = s.ty.byte_size().max(1);
            let delta = (i as u32) * sb;
            let lrange = if let SymOffset::Const(c) = range.offset {
                let mut r = SymByteRange::from_const_bytes(self.dag, c.wrapping_add(delta), sb);
                r.addr_deps = range.addr_deps.clone();
                r
            } else {
                let base_addr = range.materialize_addr(self.dag);
                let off_lit = self.dag.lit_bv(u64::from(delta), 32);
                let expr = format!(
                    "(bvadd {} {})",
                    self.dag.name(base_addr),
                    self.dag.name(off_lit)
                );
                let mut deps = range.addr_deps.clone();
                if !deps.contains(&base_addr) {
                    deps.push(base_addr);
                }
                deps.push(off_lit);
                let laddr = self
                    .dag
                    .define("msl_sep_waddr", SmtSort::Bv(32), expr, deps);
                SymByteRange::from_dag_byte_addr(self.dag, laddr, sb, vec![])
            };
            let has_opq =
                lrange.is_addr_opaque_tainted(self.dag) || node_is_opaque_tainted(self.dag, reach);
            let eff = EffectFootprint::write_only(region.clone(), lrange.clone())
                .with_reads(read_spans.clone())
                .with_barrier_or_opaque(has_opq);
            self.sep_heap
                .write(self.dag, region.clone(), lrange, s.node, reach, eff, vec![]);
        }
    }

    fn collect_expr_read_footprints(&self, expr: &MslExpr) -> Vec<AccessSpan> {
        let mut out = Vec::new();
        let mut stack = vec![expr];
        while let Some(e) = stack.pop() {
            match e {
                MslExpr::Ident(name) => {
                    for s in self.var_footprints.get(name) {
                        out.push(s.clone());
                    }
                }
                MslExpr::Member { base, .. }
                | MslExpr::Unary { operand: base, .. }
                | MslExpr::Cast { expr: base, .. } => stack.push(base),
                MslExpr::Binary { lhs, rhs, .. } => {
                    stack.push(lhs);
                    stack.push(rhs);
                }
                MslExpr::Index { base, index } => {
                    stack.push(base);
                    stack.push(index);
                }
                MslExpr::Ternary {
                    cond,
                    then_e,
                    else_e,
                } => {
                    stack.push(cond);
                    stack.push(then_e);
                    stack.push(else_e);
                }
                MslExpr::Call { args, .. } | MslExpr::InitList(args) => {
                    for a in args {
                        stack.push(a);
                    }
                }
                MslExpr::MethodCall { receiver, args, .. } => {
                    stack.push(receiver);
                    for a in args {
                        stack.push(a);
                    }
                }
                _ => {}
            }
        }
        out
    }

    fn summarize_msl_helper_footprint(
        &self,
        helper_fn: &MslFunction,
        arg_regions: &BTreeMap<String, HeapRegionId>,
    ) -> HelperFootprintSummary {
        // Pointer arguments can be read through local aliases and argument-buffer fields.
        // Keep the entire heap visible if this body can reach additional effects.
        let mut summary = HelperFootprintSummary::default();
        for (idx, p) in helper_fn.params.iter().enumerate() {
            if let MslType::Pointer { is_const, .. } = &p.ty {
                if let Some(reg) = arg_regions.get(&p.name) {
                    summary.add_read(reg.clone(), None);
                    if !is_const {
                        summary.add_write(reg.clone(), None);
                    }
                }
                if !is_const {
                    summary.mutated_param_indices.insert(idx);
                }
            }
        }
        fn direct(e: &MslExpr) -> bool {
            match e {
                MslExpr::Ident(_)
                | MslExpr::BoolLit(_)
                | MslExpr::IntLit { .. }
                | MslExpr::FloatLit { .. } => true,
                MslExpr::Index { base, index } => {
                    matches!(base.as_ref(), MslExpr::Ident(_)) && direct(index)
                }
                MslExpr::Binary { lhs, rhs, .. } => direct(lhs) && direct(rhs),
                MslExpr::Unary { operand, .. } | MslExpr::Cast { expr: operand, .. } => {
                    direct(operand)
                }
                _ => false,
            }
        }
        summary.has_unknown_effect = !helper_fn.body.iter().all(|st| match st {
            MslStmt::Assign { lhs, rhs, .. } => direct(lhs) && direct(rhs),
            MslStmt::VarDecl {
                is_threadgroup: false,
                init,
                ..
            }
            | MslStmt::Return(init) => init.as_ref().is_none_or(direct),
            _ => false,
        });
        summary
    }

    fn exec_msl_helper_call(&mut self, helper_fn: &'a MslFunction, args: &[MslExpr]) -> SymVal {
        let t = self.dag.lit_bool(true);
        if self.call_depth >= 8 {
            let opq = self.dag.declare_opaque(
                "msl_rec",
                SmtSort::Bv(32),
                &helper_fn.name,
                "MSL helper recursion depth exceeded",
                vec![],
            );
            self.trace.opaques.push(OpaqueRef {
                node: self.dag.name(opq).to_owned(),
                op_name: helper_fn.name.clone(),
                reason: "MSL helper recursion depth exceeded".into(),
            });
            return SymVal::Scalar(SymScalar {
                node: opq,
                ty: MslScalar::UInt,
                init: t,
            });
        }
        // Resolve argument values and buffer/pointer regions for Frame Rule
        let mut arg_vals = Vec::with_capacity(args.len());
        let mut arg_regions: BTreeMap<String, HeapRegionId> = BTreeMap::new();
        let mut ref_writebacks: Vec<(usize, MslExpr)> = Vec::new();
        for (i, (param, arg_expr)) in helper_fn.params.iter().zip(args.iter()).enumerate() {
            match &param.ty {
                MslType::Pointer {
                    is_ref: true,
                    is_const: false,
                    pointee,
                    ..
                } => {
                    if let Some((pkey, _)) = self.resolve_buffer_target(arg_expr) {
                        arg_regions.insert(param.name.clone(), HeapRegionId::Buffer(pkey));
                    } else if let MslExpr::Index { base, .. } = arg_expr {
                        if let Some((pkey, _)) = self.resolve_buffer_target(base) {
                            arg_regions.insert(param.name.clone(), HeapRegionId::Buffer(pkey));
                        }
                    }
                    let v = self.eval_expr(arg_expr);
                    self.record_read_init(&v);
                    arg_vals.push(self.convert_val(v, pointee));
                    ref_writebacks.push((i, arg_expr.clone()));
                }
                MslType::Pointer { .. } => {
                    if let Some((pkey, _)) = self.resolve_buffer_target(arg_expr) {
                        arg_regions.insert(param.name.clone(), HeapRegionId::Buffer(pkey));
                    }
                    arg_vals.push(self.eval_expr(arg_expr));
                }
                _ => {
                    let v = self.eval_expr(arg_expr);
                    self.record_read_init(&v);
                    arg_vals.push(self.convert_val(v, &param.ty));
                }
            }
        }

        // MSL references alias immediately. Copy-in/copy-out models only independent
        // scalar locals. Buffer elements and overlapping locals need actual reference semantics.
        let mut refs = BTreeSet::new();
        let unresolved_pointer = helper_fn.params.iter().any(|p| {
            matches!(p.ty, MslType::Pointer { is_ref: false, .. })
                && !arg_regions.contains_key(&p.name)
        });
        if unresolved_pointer
            || (!ref_writebacks.is_empty()
                && helper_fn
                    .params
                    .iter()
                    .zip(args)
                    .filter(|(p, _)| matches!(p.ty, MslType::Pointer { is_ref: true, .. }))
                    .any(|(_, arg)| match arg {
                        MslExpr::Ident(name)
                            if !matches!(
                                self.locals.get(name),
                                Some(SymVal::ResourceRef { .. }) | None
                            ) =>
                        {
                            !refs.insert(name)
                        }
                        _ => true,
                    }))
        {
            let reason = "possibly aliased or indirect MSL reference argument";
            let opq = self.dag.declare_opaque(
                "msl_ref",
                SmtSort::Bv(32),
                &helper_fn.name,
                reason,
                vec![],
            );
            self.trace.opaques.push(OpaqueRef {
                node: self.dag.name(opq).into(),
                op_name: helper_fn.name.clone(),
                reason: reason.into(),
            });
            return SymVal::Scalar(SymScalar {
                node: opq,
                ty: MslScalar::UInt,
                init: t,
            });
        }
        let summary = self.summarize_msl_helper_footprint(helper_fn, &arg_regions);
        let frame = self.sep_heap.split_frame_for_helper(&summary);

        let saved_locals = std::mem::take(&mut self.locals);
        let saved_entry = self.entry;
        let saved_ret_val = self.return_val.take();
        let saved_ret_reach = self.return_reach;
        let saved_has_ret = self.has_returned;
        let saved_reach = self.reach;

        self.entry = helper_fn;
        self.reach = self.active_reach();
        self.has_returned = self.dag.lit_bool(false);
        self.return_reach = self.dag.lit_bool(false);
        self.call_depth += 1;

        for (param, val) in helper_fn.params.iter().zip(arg_vals) {
            self.locals.insert(param.name.clone(), val);
        }
        self.exec_stmts(&helper_fn.body);

        let mut updated_refs = Vec::new();
        for (pidx, lval_expr) in ref_writebacks {
            if let Some(p) = helper_fn.params.get(pidx) {
                if let Some(v) = self.locals.get(&p.name).cloned() {
                    updated_refs.push((lval_expr, v));
                }
            }
        }
        let helper_ret = self.return_val.take();

        self.call_depth -= 1;
        self.locals = saved_locals;
        self.entry = saved_entry;
        self.return_val = saved_ret_val;
        self.return_reach = saved_ret_reach;
        self.has_returned = saved_has_ret;
        self.reach = saved_reach;

        // Recombine preserved frame R before applying reference writebacks (targets were evicted from R)
        self.sep_heap.recombine_frame(frame);
        for (lval_expr, updated_val) in updated_refs {
            self.assign_lvalue(&lval_expr, updated_val);
        }

        helper_ret.unwrap_or_else(|| {
            SymVal::Scalar(SymScalar {
                node: self.dag.lit_bv(0, 32),
                ty: MslScalar::UInt,
                init: t,
            })
        })
    }

    fn eval_math_builtin(&mut self, name: &str, vals: &[SymVal]) -> SymVal {
        let t = self.dag.lit_bool(true);
        let s0 = vals
            .first()
            .and_then(|v| self.val_to_scalars(v).into_iter().next())
            .unwrap_or(SymScalar {
                node: self.dag.lit_f32(0.0),
                ty: MslScalar::Float,
                init: t,
            });
        match name {
            "abs" if s0.ty.is_float() => {
                let e = format!("(fp.abs {})", self.dag.name(s0.node));
                let n = self
                    .dag
                    .define("msl_abs", scalar_to_sort(s0.ty), e, vec![s0.node]);
                SymVal::Scalar(SymScalar { node: n, ..s0 })
            }
            "sqrt" if s0.ty.is_float() => {
                let e = format!("(fp.sqrt RNE {})", self.dag.name(s0.node));
                let n = self
                    .dag
                    .define("msl_sqrt", scalar_to_sort(s0.ty), e, vec![s0.node]);
                SymVal::Scalar(SymScalar { node: n, ..s0 })
            }
            "min" | "max" if vals.len() >= 2 && s0.ty.is_float() => {
                let s1 = self
                    .val_to_scalars(&vals[1])
                    .into_iter()
                    .next()
                    .map(|x| self.convert_scalar(x, s0.ty))
                    .unwrap_or(s0);
                let op = if name == "min" { "fp.min" } else { "fp.max" };
                let e = format!(
                    "({op} {} {})",
                    self.dag.name(s0.node),
                    self.dag.name(s1.node)
                );
                let n = self
                    .dag
                    .define("msl_mm", scalar_to_sort(s0.ty), e, vec![s0.node, s1.node]);
                SymVal::Scalar(SymScalar { node: n, ..s0 })
            }
            "fma" if vals.len() >= 3 && s0.ty.is_float() => {
                let s1 = self
                    .val_to_scalars(&vals[1])
                    .into_iter()
                    .next()
                    .map(|x| self.convert_scalar(x, s0.ty))
                    .unwrap_or(s0);
                let s2 = self
                    .val_to_scalars(&vals[2])
                    .into_iter()
                    .next()
                    .map(|x| self.convert_scalar(x, s0.ty))
                    .unwrap_or(s0);
                let e = format!(
                    "(fp.fma RNE {} {} {})",
                    self.dag.name(s0.node),
                    self.dag.name(s1.node),
                    self.dag.name(s2.node)
                );
                let n = self.dag.define(
                    "msl_fma",
                    scalar_to_sort(s0.ty),
                    e,
                    vec![s0.node, s1.node, s2.node],
                );
                SymVal::Scalar(SymScalar { node: n, ..s0 })
            }
            _ => SymVal::Scalar(s0),
        }
    }

    fn eval_method_call(&mut self, receiver: &MslExpr, method: &str, args: &[MslExpr]) -> SymVal {
        let t = self.dag.lit_bool(true);
        let Some((tex_key, tex_ty)) = self.resolve_resource_key(receiver) else {
            let opq = self.dag.declare_opaque(
                "msl_meth",
                SmtSort::Fp(32),
                method,
                format!("unmodeled method call '.{method}' on non-resource"),
                vec![],
            );
            self.trace.opaques.push(OpaqueRef {
                node: self.dag.name(opq).to_owned(),
                op_name: method.to_string(),
                reason: format!("unmodeled method call '.{method}'"),
            });
            return SymVal::Scalar(SymScalar {
                node: opq,
                ty: MslScalar::Float,
                init: t,
            });
        };

        match method {
            "write" => {
                // `tex.write(val, coord)`
                if let (Some(val_e), Some(coord_e)) = (args.first(), args.get(1)) {
                    let val = self.eval_expr(val_e);
                    let coord = self.eval_expr(coord_e);
                    self.record_read_init(&val);
                    self.record_read_init(&coord);
                    let elem_sc = match tex_ty {
                        MslType::Texture { elem, .. } => elem,
                        _ => MslScalar::Float,
                    };
                    let conv = self.convert_val(
                        val,
                        &MslType::Vector {
                            elem: elem_sc,
                            len: 4,
                            packed: false,
                        },
                    );
                    let values = self.val_to_scalars(&conv);
                    let c_scs = self.val_to_scalars(&coord);
                    let cx = c_scs
                        .first()
                        .map(|s| self.convert_scalar(*s, MslScalar::UInt).node)
                        .unwrap_or_else(|| self.dag.lit_bv(0, 32));
                    let cy = c_scs
                        .get(1)
                        .map(|s| self.convert_scalar(*s, MslScalar::UInt).node);
                    let act = self.active_reach();
                    self.trace.writes.push(MslWriteEvent {
                        physical_key: tex_key,
                        index_x: cx,
                        index_y: cy,
                        values,
                        reach: act,
                    });
                }
                SymVal::Scalar(SymScalar {
                    node: self.dag.lit_bv(0, 32),
                    ty: MslScalar::UInt,
                    init: t,
                })
            }
            "sample" => {
                // `tex.sample(smp, uv[, level(lod)])`
                let smp_key = args
                    .first()
                    .and_then(|a| self.resolve_resource_key(a))
                    .map(|(k, _)| k)
                    .unwrap_or_else(|| "sampler:unknown".into());
                let uv_v = args
                    .get(1)
                    .map(|a| {
                        let v = self.eval_expr(a);
                        self.record_read_init(&v);
                        v
                    })
                    .unwrap_or_else(|| self.make_uninit_val(&MslType::Scalar(MslScalar::Float)));
                let uv_sc = self.val_to_scalars(&uv_v);
                let u = uv_sc
                    .first()
                    .map(|s| self.convert_scalar(*s, MslScalar::Float).node)
                    .unwrap_or_else(|| self.dag.lit_f32(0.0));
                let v = uv_sc
                    .get(1)
                    .map(|s| self.convert_scalar(*s, MslScalar::Float).node)
                    .unwrap_or(u);
                let lod = args
                    .get(2)
                    .map(|a| {
                        let lv = self.eval_expr(a);
                        self.record_read_init(&lv);
                        self.val_to_scalars(&lv)
                            .first()
                            .map(|s| self.convert_scalar(*s, MslScalar::Float).node)
                            .unwrap_or_else(|| self.dag.lit_f32(0.0))
                    })
                    .unwrap_or_else(|| self.dag.lit_f32(0.0));
                let fp_key = format!("msl:{tex_key}/{smp_key}");
                let safe: String = fp_key
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                let mut res = [self.dag.lit_f32(0.0); 4];
                for (c, slot_out) in res.iter_mut().enumerate() {
                    let nm = self
                        .dag
                        .fresh_name(&format!("smp_{}_{safe}_c{c}", self.side));
                    *slot_out =
                        self.dag
                            .declare_const_with_deps(nm, SmtSort::Fp(32), vec![u, v, lod]);
                }
                self.trace.sample_calls.push(MslSampleCall {
                    footprint_key: fp_key,
                    u,
                    v,
                    lod,
                    res,
                });
                SymVal::Vector {
                    elem: MslScalar::Float,
                    comps: res
                        .into_iter()
                        .map(|n| SymScalar {
                            node: n,
                            ty: MslScalar::Float,
                            init: t,
                        })
                        .collect(),
                }
            }
            _ => {
                let opq = self.dag.declare_opaque(
                    "msl_meth",
                    SmtSort::Fp(32),
                    method,
                    format!("unmodeled texture method '{method}'"),
                    vec![],
                );
                self.trace.opaques.push(OpaqueRef {
                    node: self.dag.name(opq).to_owned(),
                    op_name: method.to_string(),
                    reason: format!("unmodeled texture method '{method}'"),
                });
                SymVal::Scalar(SymScalar {
                    node: opq,
                    ty: MslScalar::Float,
                    init: t,
                })
            }
        }
    }

    fn eval_unary_val(&mut self, op: &str, val: SymVal) -> SymVal {
        match val {
            SymVal::Scalar(s) => SymVal::Scalar(self.eval_unary_scalar(op, s)),
            SymVal::Vector { elem, comps } => {
                let out: Vec<SymScalar> = comps
                    .into_iter()
                    .map(|c| self.eval_unary_scalar(op, c))
                    .collect();
                let out_elem = out.first().map(|s| s.ty).unwrap_or(elem);
                SymVal::Vector {
                    elem: out_elem,
                    comps: out,
                }
            }
            other => other,
        }
    }

    fn eval_unary_scalar(&mut self, op: &str, s: SymScalar) -> SymScalar {
        match op {
            "-" => {
                if s.ty.is_float() {
                    let e = format!("(fp.neg {})", self.dag.name(s.node));
                    let n = self
                        .dag
                        .define("msl_fneg", scalar_to_sort(s.ty), e, vec![s.node]);
                    SymScalar { node: n, ..s }
                } else {
                    let e = format!("(bvneg {})", self.dag.name(s.node));
                    let n = self
                        .dag
                        .define("msl_ineg", scalar_to_sort(s.ty), e, vec![s.node]);
                    SymScalar { node: n, ..s }
                }
            }
            "~" if s.ty.is_int() => {
                let e = format!("(bvnot {})", self.dag.name(s.node));
                let n = self
                    .dag
                    .define("msl_bnot", scalar_to_sort(s.ty), e, vec![s.node]);
                SymScalar { node: n, ..s }
            }
            "!" => {
                let b = self.convert_scalar(s, MslScalar::Bool);
                let e = format!("(not {})", self.dag.name(b.node));
                let n = self.dag.define("msl_lnot", SmtSort::Bool, e, vec![b.node]);
                SymScalar {
                    node: n,
                    ty: MslScalar::Bool,
                    init: s.init,
                }
            }
            _ => s,
        }
    }

    fn eval_binary_val(&mut self, op: &str, lhs: SymVal, rhs: SymVal) -> SymVal {
        let lsc = self.val_to_scalars(&lhs);
        let rsc = self.val_to_scalars(&rhs);
        let n = lsc.len().max(rsc.len()).max(1);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let a = lsc
                .get(i)
                .copied()
                .or_else(|| lsc.first().copied())
                .unwrap_or(SymScalar {
                    node: self.dag.lit_bv(0, 32),
                    ty: MslScalar::UInt,
                    init: self.dag.lit_bool(true),
                });
            let b = rsc
                .get(i)
                .copied()
                .or_else(|| rsc.first().copied())
                .unwrap_or(a);
            out.push(self.eval_binary_scalar(op, a, b));
        }
        if out.len() == 1 {
            SymVal::Scalar(out[0])
        } else {
            let elem = out[0].ty;
            SymVal::Vector { elem, comps: out }
        }
    }

    fn eval_binary_scalar(&mut self, op: &str, a: SymScalar, b: SymScalar) -> SymScalar {
        let init = if a.init == b.init {
            a.init
        } else {
            let ie = format!("(and {} {})", self.dag.name(a.init), self.dag.name(b.init));
            self.dag
                .define("msl_bi", SmtSort::Bool, ie, vec![a.init, b.init])
        };
        if matches!(op, "&&" | "||") {
            let ba = self.convert_scalar(a, MslScalar::Bool);
            let bb = self.convert_scalar(b, MslScalar::Bool);
            let sop = if op == "&&" { "and" } else { "or" };
            let e = format!(
                "({sop} {} {})",
                self.dag.name(ba.node),
                self.dag.name(bb.node)
            );
            let n = self
                .dag
                .define("msl_log", SmtSort::Bool, e, vec![ba.node, bb.node]);
            return SymScalar {
                node: n,
                ty: MslScalar::Bool,
                init,
            };
        }
        let common = promote_scalar(a.ty, b.ty);
        let ca = self.convert_scalar(a, common);
        let cb = self.convert_scalar(b, common);
        let an = self.dag.name(ca.node).to_owned();
        let bn = self.dag.name(cb.node).to_owned();

        if common.is_float() {
            let sort = scalar_to_sort(common);
            let node = match op {
                "+" => {
                    let r = self.dag.define(
                        "msl_fadd",
                        sort,
                        format!("(fp.add RNE {an} {bn})"),
                        vec![ca.node, cb.node],
                    );
                    if common == MslScalar::Half {
                        self.flush_fp16(r)
                    } else {
                        r
                    }
                }
                "-" => {
                    let r = self.dag.define(
                        "msl_fsub",
                        sort,
                        format!("(fp.sub RNE {an} {bn})"),
                        vec![ca.node, cb.node],
                    );
                    if common == MslScalar::Half {
                        self.flush_fp16(r)
                    } else {
                        r
                    }
                }
                "*" => {
                    let r = self.dag.define(
                        "msl_fmul",
                        sort,
                        format!("(fp.mul RNE {an} {bn})"),
                        vec![ca.node, cb.node],
                    );
                    if common == MslScalar::Half {
                        self.flush_fp16(r)
                    } else {
                        r
                    }
                }
                "/" => {
                    let hz = self.dag.define(
                        "msl_fdiv0",
                        SmtSort::Bool,
                        format!("(fp.isZero {bn})"),
                        vec![cb.node],
                    );
                    let act = self.active_reach();
                    self.trace.domain_hazards.push(MslDomainHazard {
                        check_id: "pass3.msl.fp_div_zero",
                        cond: hz,
                        reach: act,
                        detail: "MSL floating-point division by zero".into(),
                    });
                    let r = self.dag.define(
                        "msl_fdiv",
                        sort,
                        format!("(fp.div RNE {an} {bn})"),
                        vec![ca.node, cb.node],
                    );
                    if common == MslScalar::Half {
                        self.flush_fp16(r)
                    } else {
                        r
                    }
                }
                "==" => {
                    return SymScalar {
                        node: self.dag.define(
                            "msl_feq",
                            SmtSort::Bool,
                            format!("(fp.eq {an} {bn})"),
                            vec![ca.node, cb.node],
                        ),
                        ty: MslScalar::Bool,
                        init,
                    };
                }
                "!=" => {
                    return SymScalar {
                        node: self.dag.define(
                            "msl_fne",
                            SmtSort::Bool,
                            format!("(not (fp.eq {an} {bn}))"),
                            vec![ca.node, cb.node],
                        ),
                        ty: MslScalar::Bool,
                        init,
                    };
                }
                "<" => {
                    return SymScalar {
                        node: self.dag.define(
                            "msl_flt",
                            SmtSort::Bool,
                            format!("(fp.lt {an} {bn})"),
                            vec![ca.node, cb.node],
                        ),
                        ty: MslScalar::Bool,
                        init,
                    };
                }
                "<=" => {
                    return SymScalar {
                        node: self.dag.define(
                            "msl_fle",
                            SmtSort::Bool,
                            format!("(fp.leq {an} {bn})"),
                            vec![ca.node, cb.node],
                        ),
                        ty: MslScalar::Bool,
                        init,
                    };
                }
                ">" => {
                    return SymScalar {
                        node: self.dag.define(
                            "msl_fgt",
                            SmtSort::Bool,
                            format!("(fp.gt {an} {bn})"),
                            vec![ca.node, cb.node],
                        ),
                        ty: MslScalar::Bool,
                        init,
                    };
                }
                ">=" => {
                    return SymScalar {
                        node: self.dag.define(
                            "msl_fge",
                            SmtSort::Bool,
                            format!("(fp.geq {an} {bn})"),
                            vec![ca.node, cb.node],
                        ),
                        ty: MslScalar::Bool,
                        init,
                    };
                }
                _ => ca.node,
            };
            return SymScalar {
                node,
                ty: common,
                init,
            };
        }

        // Integer / BitVec ops
        let w = common.bit_width();
        let signed = common.is_signed_int();
        let sort = SmtSort::Bv(w);
        if matches!(op, "==" | "!=" | "<" | "<=" | ">" | ">=") {
            let cmp = match op {
                "==" => format!("(= {an} {bn})"),
                "!=" => format!("(distinct {an} {bn})"),
                "<" => format!("({} {an} {bn})", if signed { "bvslt" } else { "bvult" }),
                "<=" => format!("({} {an} {bn})", if signed { "bvsle" } else { "bvule" }),
                ">" => format!("({} {an} {bn})", if signed { "bvsgt" } else { "bvugt" }),
                _ => format!("({} {an} {bn})", if signed { "bvsge" } else { "bvuge" }),
            };
            let n = self
                .dag
                .define("msl_icmp", SmtSort::Bool, cmp, vec![ca.node, cb.node]);
            return SymScalar {
                node: n,
                ty: MslScalar::Bool,
                init,
            };
        }
        let expr = match op {
            "+" => format!("(bvadd {an} {bn})"),
            "-" => format!("(bvsub {an} {bn})"),
            "*" => format!("(bvmul {an} {bn})"),
            "/" | "%" => {
                let z = self.dag.lit_bv(0, w);
                let hz = self.dag.define(
                    "msl_idiv0",
                    SmtSort::Bool,
                    format!("(= {bn} {})", self.dag.name(z)),
                    vec![cb.node, z],
                );
                let act = self.active_reach();
                self.trace.domain_hazards.push(MslDomainHazard {
                    check_id: "pass3.msl.div_zero",
                    cond: hz,
                    reach: act,
                    detail: "MSL integer division/modulo by zero".into(),
                });
                let sop = match (op, signed) {
                    ("/", true) => "bvsdiv",
                    ("/", false) => "bvudiv",
                    ("%", true) => "bvsrem",
                    _ => "bvurem",
                };
                format!("({sop} {an} {bn})")
            }
            "&" => format!("(bvand {an} {bn})"),
            "|" => format!("(bvor {an} {bn})"),
            "^" => format!("(bvxor {an} {bn})"),
            "<<" => format!("(bvshl {an} {bn})"),
            ">>" => format!("({} {an} {bn})", if signed { "bvashr" } else { "bvlshr" }),
            _ => an,
        };
        let n = self
            .dag
            .define("msl_iop", sort, expr, vec![ca.node, cb.node]);
        SymScalar {
            node: n,
            ty: common,
            init,
        }
    }

    fn val_as_bool(&mut self, v: &SymVal) -> NodeId {
        match v {
            SymVal::Scalar(s) => self.convert_scalar(*s, MslScalar::Bool).node,
            SymVal::Vector { comps, .. } => comps
                .first()
                .map(|s| self.convert_scalar(*s, MslScalar::Bool).node)
                .unwrap_or_else(|| self.dag.lit_bool(false)),
            _ => self.dag.lit_bool(false),
        }
    }

    fn val_as_bv32(&mut self, v: &SymVal) -> NodeId {
        match v {
            SymVal::Scalar(s) => self.convert_scalar(*s, MslScalar::UInt).node,
            SymVal::Vector { comps, .. } => comps
                .first()
                .map(|s| self.convert_scalar(*s, MslScalar::UInt).node)
                .unwrap_or_else(|| self.dag.lit_bv(0, 32)),
            _ => self.dag.lit_bv(0, 32),
        }
    }

    #[allow(clippy::only_used_in_recursion)]
    fn val_to_scalars(&self, v: &SymVal) -> Vec<SymScalar> {
        match v {
            SymVal::Scalar(s) => vec![*s],
            SymVal::Vector { comps, .. } => comps.clone(),
            SymVal::Struct { fields, .. } => {
                let mut out = Vec::new();
                for fv in fields.values() {
                    out.extend(self.val_to_scalars(fv));
                }
                out
            }
            SymVal::ResourceRef { .. } | SymVal::StageInParam { .. } => vec![],
        }
    }

    fn finalize_stage_outputs(&mut self, sig: &BTreeMap<String, StageOutputEntry>) {
        let Some(ret) = self.return_val.clone() else {
            return;
        };
        let rr = self.return_reach;
        match &ret {
            SymVal::Struct { fields, .. } => {
                for (key, out_sig) in sig {
                    if let Some(fname) = &out_sig.field_name {
                        if let Some(fv) = fields.get(fname) {
                            let conv = self.convert_val(fv.clone(), &out_sig.ty);
                            self.trace
                                .stage_outputs
                                .insert(key.clone(), (self.val_to_scalars(&conv), rr));
                        }
                    }
                }
            }
            _ => {
                if let Some((key, out_sig)) = sig.iter().next() {
                    let conv = self.convert_val(ret, &out_sig.ty);
                    self.trace
                        .stage_outputs
                        .insert(key.clone(), (self.val_to_scalars(&conv), rr));
                }
            }
        }
    }
}

fn scalar_to_sort(sc: MslScalar) -> SmtSort {
    match sc {
        MslScalar::Bool => SmtSort::Bool,
        MslScalar::Half => SmtSort::Fp(16),
        MslScalar::Float => SmtSort::Fp(32),
        other => SmtSort::Bv(other.bit_width()),
    }
}

fn promote_scalar(a: MslScalar, b: MslScalar) -> MslScalar {
    if a == MslScalar::Float || b == MslScalar::Float {
        MslScalar::Float
    } else if a == MslScalar::Half || b == MslScalar::Half {
        MslScalar::Half
    } else if a.is_int() && b.is_int() {
        let w = a.bit_width().max(b.bit_width()).max(32);
        let unsigned = a.is_unsigned_int() || b.is_unsigned_int();
        match (w, unsigned) {
            (_, true) => MslScalar::UInt,
            _ => MslScalar::Int,
        }
    } else {
        a
    }
}

fn symval_type_hint(v: &SymVal) -> MslType {
    match v {
        SymVal::Scalar(s) => MslType::Scalar(s.ty),
        SymVal::Vector { elem, comps } => MslType::Vector {
            elem: *elem,
            len: comps.len() as u8,
            packed: false,
        },
        SymVal::Struct { name, .. } => MslType::Struct(name.clone()),
        SymVal::ResourceRef { ty, .. } => ty.clone(),
        SymVal::StageInParam { struct_name } => MslType::Struct(struct_name.clone()),
    }
}

fn mark_initialized(v: SymVal, t: NodeId) -> SymVal {
    match v {
        SymVal::Scalar(s) => SymVal::Scalar(SymScalar { init: t, ..s }),
        SymVal::Vector { elem, comps } => SymVal::Vector {
            elem,
            comps: comps
                .into_iter()
                .map(|s| SymScalar { init: t, ..s })
                .collect(),
        },
        SymVal::Struct { name, fields } => SymVal::Struct {
            name,
            fields: fields
                .into_iter()
                .map(|(k, fv)| (k, mark_initialized(fv, t)))
                .collect(),
        },
        other => other,
    }
}

fn swizzle_indices(field: &str) -> Vec<usize> {
    field
        .chars()
        .filter_map(|c| match c {
            'x' | 'r' | 's' => Some(0),
            'y' | 'g' | 't' => Some(1),
            'z' | 'b' | 'p' => Some(2),
            'w' | 'a' | 'q' => Some(3),
            _ => None,
        })
        .collect()
}

fn stage_in_field_physical_key(fl: &MslStructField) -> String {
    for a in &fl.attrs {
        match a.name.as_str() {
            "position" => return "position".into(),
            "attribute" => {
                if let Some(i) = a.parsed_index {
                    return format!("attribute:{i}");
                }
            }
            "user" => {
                if let Some(lbl) = &a.arg_raw {
                    return format!("user:{lbl}");
                }
            }
            _ => {}
        }
    }
    format!("field:{}", fl.name)
}

// ---------------------------------------------------------------------------
// Pass 2 / Pass 3 Safety & Pass 4 Equivalence Entry Points
// ---------------------------------------------------------------------------

pub fn run_msl_safety(
    module: &MslModule,
    contract: Option<&DomainContract>,
    opts: &MslPassOptions,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, Vec<ObligationReceipt>), PassError> {
    let (p2, p3, _sep, _sym) = run_msl_safety_with_stats(module, contract, opts, dispatcher)?;
    Ok((p2, p3))
}

pub fn run_msl_safety_with_stats(
    module: &MslModule,
    contract: Option<&DomainContract>,
    opts: &MslPassOptions,
    dispatcher: &SolverDispatcher,
) -> Result<
    (
        Vec<ObligationReceipt>,
        Vec<ObligationReceipt>,
        SepHeapReceiptStats,
        SymmetryReceiptStats,
    ),
    PassError,
> {
    let enable_sep = opts.engine_flags.enable_sep_heap;
    let enable_sym = opts.engine_flags.enable_symmetry;
    let empty_sep = || {
        if enable_sep {
            SepHeapReceiptStats::enabled_empty()
        } else {
            SepHeapReceiptStats::disabled()
        }
    };
    let empty_sym = || {
        if enable_sym {
            SymmetryReceiptStats::enabled_empty()
        } else {
            SymmetryReceiptStats::disabled()
        }
    };
    if opts.dispatch_groups.is_some_and(|size| size.contains(&0)) {
        return Ok((
            vec![],
            vec![mk_msl_unknown(
                "pass3",
                "pass3.msl.dispatch",
                "empty dispatch domain".into(),
            )],
            empty_sep(),
            empty_sym(),
        ));
    }
    let unit = &opts.unit_id;
    let Some(entry) = module.entry_function() else {
        return Ok((
            vec![],
            vec![mk_msl_unknown(
                "pass3",
                "pass3.msl.entry",
                "no entry function".into(),
            )],
            empty_sep(),
            empty_sym(),
        ));
    };

    if entry.stage == Some(ShaderStage::Cs) && module.metadata.local_size.is_none() {
        return Ok((
            vec![],
            vec![mk_msl_unknown(
                "pass3",
                "pass3.msl.local_size",
                "compute threadgroup size is unbound".into(),
            )],
            empty_sep(),
            empty_sym(),
        ));
    }
    let stage_in = match audit_stage_inputs(module, entry) {
        Ok(m) => m,
        Err(errs) => {
            let fail = UncheckedObligation::new("pass3", "pass3.msl.stage_input_signature", unit)
                .audit_opaque(&errs)
                .err();
            return Ok((
                vec![],
                fail.into_iter().map(|f| f.into_receipt(vec![])).collect(),
                empty_sep(),
                empty_sym(),
            ));
        }
    };
    let stage_out = match audit_stage_outputs(module, entry) {
        Ok(m) => m,
        Err(errs) => {
            let fail = UncheckedObligation::new("pass3", "pass3.msl.stage_output_signature", unit)
                .audit_opaque(&errs)
                .err();
            return Ok((
                vec![],
                fail.into_iter().map(|f| f.into_receipt(vec![])).collect(),
                empty_sep(),
                empty_sym(),
            ));
        }
    };

    let vac_in = crate::pass4_equiv::structural_vacuity(unit, "pass3.msl.vacuity", contract)?;
    let vac = match UncheckedObligation::new("pass3", "pass3.msl.vacuity", unit)
        .audit_empty_opaque([])
        .verify_vacuity(&vac_in, dispatcher)
    {
        Ok(v) => v,
        Err(Ok(fail)) => {
            return Ok((
                vec![],
                vec![fail.into_receipt(vec![])],
                empty_sep(),
                empty_sym(),
            ))
        }
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    let mut dag = SmtDag::new();
    let tr = MslSymExec::execute_with_flags(
        module,
        entry,
        &mut dag,
        "single",
        "",
        false,
        opts.dispatch_groups,
        &stage_in,
        &stage_out,
        enable_sep,
    );
    let mut sep_stats = if enable_sep {
        tr.sep_heap_stats.clone()
    } else {
        SepHeapReceiptStats::disabled()
    };
    let mut sym_stats = empty_sym();

    let mut p2 = Vec::new();
    let mut p3 = Vec::new();

    if !tr.opaques.is_empty() {
        if let Err(fail) =
            UncheckedObligation::new("pass3", "pass3.msl.opaque", unit).audit_opaque(&tr.opaques)
        {
            p3.push(fail.into_receipt(vec![]));
        }
    }

    // Pass 2: barrier uniformity (2-lane comparison)
    if !tr.barrier_reaches.is_empty() {
        let mut dag2 = SmtDag::new();
        let tr_a = MslSymExec::execute_with_flags(
            module,
            entry,
            &mut dag2,
            "lane_a",
            "a",
            false,
            opts.dispatch_groups,
            &stage_in,
            &stage_out,
            enable_sep,
        );
        let tr_b = MslSymExec::execute_with_flags(
            module,
            entry,
            &mut dag2,
            "lane_b",
            "b",
            false,
            opts.dispatch_groups,
            &stage_in,
            &stage_out,
            enable_sep,
        );
        if enable_sep {
            sep_stats.merge_from(&tr_a.sep_heap_stats);
            sep_stats.merge_from(&tr_b.sep_heap_stats);
        }
        let vac2_in = crate::pass4_equiv::structural_vacuity(unit, "pass2.msl.vacuity", contract)?;
        let vac2 = match UncheckedObligation::new("pass2", "pass2.msl.vacuity", unit)
            .audit_empty_opaque([])
            .verify_vacuity(&vac2_in, dispatcher)
        {
            Ok(v) => v,
            Err(Ok(fail)) => {
                return Ok((vec![fail.into_receipt(vec![])], p3, sep_stats, sym_stats))
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };
        let local_size = module.metadata.local_size.unwrap_or([1, 1, 1]);
        for (bi, (&ra, &rb)) in tr_a
            .barrier_reaches
            .iter()
            .zip(tr_b.barrier_reaches.iter())
            .enumerate()
        {
            let mut roots = vec![ra, rb];
            roots.extend(tr_a.gtid);
            roots.extend(tr_a.gid);
            roots.extend(tr_b.gtid);
            roots.extend(tr_b.gid);
            let sliced = dag2.collect_slice(&roots);
            let clean = match UncheckedObligation::new("pass2", "pass2.msl.uniform_control", unit)
                .audit_opaque(&sliced.opaque_refs)
            {
                Ok(c) => c,
                Err(fail) => {
                    p2.push(fail.into_receipt(vec![]));
                    continue;
                }
            };
            let definition_count = sliced.assertions.len();
            let mut asserts = sliced.assertions;
            asserts.extend(tr_a.thread_bounds.clone());
            asserts.extend(tr_b.thread_bounds.clone());
            asserts.push(format!("(distinct {} {})", dag2.name(ra), dag2.name(rb)));
            let mut q = SmtQuerySpec::new(
                format!("msl_p2_bar_{bi}"),
                "pass2",
                "pass2.msl.uniform_control",
                unit,
                sliced.declarations,
                asserts,
            );
            if enable_sym && entry.stage == Some(ShaderStage::Cs) {
                let ctx =
                    TwoSafetySymmetryContext::msl("pass2", "pass2.msl.uniform_control", local_size)
                        .with_dag_definitions(definition_count)
                        .reject_if(
                            contract.is_some_and(|dc| !dc.active_contracts(unit).is_empty()),
                            "domain_contract_not_bound_to_native_pair",
                        );
                let dec = apply_2safety_symmetry_breaking(&mut q, &ctx);
                sym_stats.record_decision(dec);
            }
            let ob = match clean
                .inherit_verified_vacuity(&vac2, false)?
                .verify_with_solver(&q, dispatcher)
            {
                Ok(v) => v
                    .bind_provenance(vec![], Some("uniform MSL threadgroup_barrier".into()))
                    .finalize()
                    .into_receipt(),
                Err(Ok(np)) => np.into_receipt(
                    None,
                    vec![],
                    Some("divergent MSL threadgroup_barrier".into()),
                ),
                Err(Err(e)) => return Err(PassError::Smt(e)),
            };
            p2.push(ob);
        }
    }

    // Pass 3: domain hazards (integer/FP div-zero)
    for (hi, hz) in tr.domain_hazards.iter().enumerate() {
        let mut roots = vec![hz.cond, hz.reach];
        roots.extend(tr.gtid);
        roots.extend(tr.gid);
        let sliced = dag.collect_slice(&roots);
        let clean = match UncheckedObligation::new("pass3", hz.check_id, unit)
            .audit_opaque(&sliced.opaque_refs)
        {
            Ok(c) => c,
            Err(fail) => {
                p3.push(fail.into_receipt(vec![]));
                continue;
            }
        };
        let mut asserts = sliced.assertions;
        asserts.extend(tr.thread_bounds.clone());
        asserts.push(dag.name(hz.reach).to_owned());
        asserts.push(dag.name(hz.cond).to_owned());
        let q = SmtQuerySpec::new(
            format!("msl_dom_{hi}"),
            "pass3",
            hz.check_id,
            unit,
            sliced.declarations,
            asserts,
        );
        let ob = match clean
            .inherit_verified_vacuity(&vac, false)?
            .verify_with_solver(&q, dispatcher)
        {
            Ok(v) => v
                .bind_provenance(vec![], Some(format!("safe: {}", hz.detail)))
                .finalize()
                .into_receipt(),
            Err(Ok(np)) => np.into_receipt(None, vec![], Some(hz.detail.clone())),
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };
        p3.push(ob);
    }

    if p3.is_empty() {
        p3.push(
            UncheckedObligation::new("pass3", "pass3.msl.no_obligation", unit)
                .audit_empty_opaque([])
                .inherit_verified_vacuity(&vac, false)?
                .verify_structural(false, dispatcher, "no MSL Pass 3 safety violations")?,
        );
    }

    Ok((p2, p3, sep_stats, sym_stats))
}

/// Pass 4: Bit-exact / epsilon / quantized equivalence of two pure-Rust parsed MSL shaders.
pub fn run_pass4_msl(
    old_mod: &MslModule,
    new_mod: &MslModule,
    contract: Option<&DomainContract>,
    opts: &MslPassOptions,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, bool, Option<bool>), PassError> {
    let (obs, vc, vs, _stats) =
        run_pass4_msl_with_stats(old_mod, new_mod, contract, opts, dispatcher)?;
    Ok((obs, vc, vs))
}

pub fn run_pass4_msl_with_stats(
    old_mod: &MslModule,
    new_mod: &MslModule,
    contract: Option<&DomainContract>,
    opts: &MslPassOptions,
    dispatcher: &SolverDispatcher,
) -> Result<
    (
        Vec<ObligationReceipt>,
        bool,
        Option<bool>,
        SepHeapReceiptStats,
    ),
    PassError,
> {
    let empty_stats = || {
        if opts.engine_flags.enable_sep_heap {
            SepHeapReceiptStats::enabled_empty()
        } else {
            SepHeapReceiptStats::disabled()
        }
    };
    if opts.dispatch_groups.is_some_and(|size| size.contains(&0))
        || old_mod.metadata.local_size != new_mod.metadata.local_size
    {
        return Ok((
            vec![mk_msl_unknown(
                "pass4",
                "pass4.msl.dispatch",
                "empty dispatch or different local sizes".into(),
            )],
            false,
            None,
            empty_stats(),
        ));
    }
    let unit = &opts.unit_id;
    let (Some(old_entry), Some(new_entry)) = (old_mod.entry_function(), new_mod.entry_function())
    else {
        return Ok((
            vec![mk_msl_unknown(
                "pass4",
                "pass4.msl.entry",
                "missing entry function in MSL module".into(),
            )],
            false,
            None,
            empty_stats(),
        ));
    };

    if old_entry.stage == Some(ShaderStage::Cs) && old_mod.metadata.local_size.is_none() {
        return Ok((
            vec![mk_msl_unknown(
                "pass4",
                "pass4.msl.local_size",
                "compute threadgroup size is unbound".into(),
            )],
            false,
            None,
            empty_stats(),
        ));
    }

    if old_entry.stage != new_entry.stage {
        return Ok((
            vec![ObligationEvidence {
                pass_id: "pass4".into(),
                check_id: "pass4.msl.stage".into(),
                solver: "msl_equiv".into(),
                solver_version: env!("CARGO_PKG_VERSION").into(),
                execution_mode: "static_check".into(),
                logic: "N/A".into(),
                query_sha256: None,
                elapsed_ms: 0,
                counterexample: None,
                provenance: vec![],
                detail: Some(format!(
                    "MSL stage mismatch: {:?} vs {:?}",
                    old_entry.stage, new_entry.stage
                )),
            }
            .violation()],
            false,
            None,
            empty_stats(),
        ));
    }

    // 1. Fast-math guard (integer-only kernels are exempt!)
    let uses_fp = old_mod.uses_float_ops || new_mod.uses_float_ops;
    if uses_fp
        && (old_mod.metadata.fast_math == Some(true) || new_mod.metadata.fast_math == Some(true))
    {
        return Ok((
            vec![mk_msl_unknown(
                "pass4",
                "pass4.msl.fast_math_guard",
                "Metal fast_math=true on floating-point shader forbids bit-exact equivalence"
                    .into(),
            )],
            false,
            None,
            empty_stats(),
        ));
    }

    // 2. Audit Stage Input & Stage Output Signatures (fail closed -> UNKNOWN, counterexample: None!)
    let (old_in, new_in) = match (
        audit_stage_inputs(old_mod, old_entry),
        audit_stage_inputs(new_mod, new_entry),
    ) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            if let Err(fail) =
                UncheckedObligation::new("pass4", "pass4.msl.stage_input_signature", unit)
                    .audit_opaque(&e)
            {
                return Ok((vec![fail.into_receipt(vec![])], false, None, empty_stats()));
            }
            return Ok((
                vec![mk_msl_unknown(
                    "pass4",
                    "pass4.msl.stage_input_signature",
                    "stage_input_signature error".into(),
                )],
                false,
                None,
                empty_stats(),
            ));
        }
    };

    // Shared stage_in physical keys MUST agree on type & interpolation qualifier!
    for (k, oe) in &old_in {
        if let Some(ne) = new_in.get(k) {
            if oe.ty != ne.ty || oe.interp != ne.interp {
                let err = vec![OpaqueRef {
                    node: "stage_input_signature".into(),
                    op_name: "stage_input_signature".into(),
                    reason: format!(
                        "stage_input_signature mismatch at '{k}': ({:?}, {}) vs ({:?}, {})",
                        oe.ty, oe.interp, ne.ty, ne.interp
                    ),
                }];
                if let Err(fail) =
                    UncheckedObligation::new("pass4", "pass4.msl.stage_input_signature", unit)
                        .audit_opaque(&err)
                {
                    return Ok((vec![fail.into_receipt(vec![])], false, None, empty_stats()));
                }
            }
        }
    }

    let (old_out, new_out) = match (
        audit_stage_outputs(old_mod, old_entry),
        audit_stage_outputs(new_mod, new_entry),
    ) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            if let Err(fail) =
                UncheckedObligation::new("pass4", "pass4.msl.stage_output_signature", unit)
                    .audit_opaque(&e)
            {
                return Ok((vec![fail.into_receipt(vec![])], false, None, empty_stats()));
            }
            return Ok((
                vec![mk_msl_unknown(
                    "pass4",
                    "pass4.msl.stage_output_signature",
                    "stage_output_signature error".into(),
                )],
                false,
                None,
                empty_stats(),
            ));
        }
    };

    for (k, oe) in &old_out {
        if let Some(ne) = new_out.get(k) {
            if oe.ty != ne.ty {
                let err = vec![OpaqueRef {
                    node: "stage_output_signature".into(),
                    op_name: "stage_output_signature".into(),
                    reason: format!(
                        "stage_output_signature type mismatch at '{k}': {:?} vs {:?}",
                        oe.ty, ne.ty
                    ),
                }];
                if let Err(fail) =
                    UncheckedObligation::new("pass4", "pass4.msl.stage_output_signature", unit)
                        .audit_opaque(&err)
                {
                    return Ok((vec![fail.into_receipt(vec![])], false, None, empty_stats()));
                }
            }
        }
    }

    // 3. Determine FP16 FTZ mode schedule:
    //    - Valid named precision_contract -> run ONLY contracted ftz_fp16.
    //    - Otherwise (DualModeSymbolic / missing or invalid contract) -> run [false, true] if half is used!
    let ftz_schedule: Vec<bool> = if let Some(pc) = &opts.precision_contract {
        vec![pc.ftz_fp16]
    } else if opts.fp_mode == FpModeKind::StrictIeee {
        vec![false]
    } else if opts.fp_mode == FpModeKind::GpuFtzDaz {
        vec![true]
    } else {
        vec![false, true]
    };

    let mut combined_obs = Vec::new();
    let mut any_vac_checked = false;
    let mut last_vac_sat = None;
    let mut total_sep_stats = empty_stats();

    for (run_idx, &ftz_fp16) in ftz_schedule.iter().enumerate() {
        let (obs, vc, vs, used_half, run_sep) = eval_msl_pair_once(
            old_mod, old_entry, new_mod, new_entry, &old_in, &new_in, &old_out, &new_out, contract,
            opts, ftz_fp16, dispatcher,
        )?;
        total_sep_stats.merge_from(&run_sep);
        any_vac_checked = any_vac_checked || vc;
        last_vac_sat = vs;
        let has_non_proven = obs
            .iter()
            .any(|o| !matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven));
        if has_non_proven {
            return Ok((obs, any_vac_checked, last_vac_sat, total_sep_stats));
        }
        if run_idx == 0 {
            combined_obs = obs;
            if !used_half {
                break;
            }
        } else {
            combined_obs.extend(obs);
        }
    }

    Ok((combined_obs, any_vac_checked, last_vac_sat, total_sep_stats))
}

type MslPairEvalResult = (
    Vec<ObligationReceipt>,
    bool,
    Option<bool>,
    bool,
    SepHeapReceiptStats,
);

#[allow(clippy::too_many_arguments)]
fn eval_msl_pair_once(
    old_mod: &MslModule,
    old_entry: &MslFunction,
    new_mod: &MslModule,
    new_entry: &MslFunction,
    old_in: &BTreeMap<String, StageInputEntry>,
    new_in: &BTreeMap<String, StageInputEntry>,
    old_out: &BTreeMap<String, StageOutputEntry>,
    new_out: &BTreeMap<String, StageOutputEntry>,
    contract: Option<&DomainContract>,
    opts: &MslPassOptions,
    ftz_fp16: bool,
    dispatcher: &SolverDispatcher,
) -> Result<MslPairEvalResult, PassError> {
    let unit = &opts.unit_id;
    let enable_sep = opts.engine_flags.enable_sep_heap;
    let mut dag = SmtDag::new();
    let mut tr_old = MslSymExec::execute_with_flags(
        old_mod,
        old_entry,
        &mut dag,
        "old",
        "",
        ftz_fp16,
        opts.dispatch_groups,
        old_in,
        old_out,
        enable_sep,
    );
    let mut tr_new = MslSymExec::execute_with_flags(
        new_mod,
        new_entry,
        &mut dag,
        "new",
        "",
        ftz_fp16,
        opts.dispatch_groups,
        new_in,
        new_out,
        enable_sep,
    );
    let used_half = tr_old.used_half || tr_new.used_half;
    let mut sep_stats = if enable_sep {
        let mut st = SepHeapReceiptStats::enabled_empty();
        st.merge_from(&tr_old.sep_heap_stats);
        st.merge_from(&tr_new.sep_heap_stats);
        st
    } else {
        SepHeapReceiptStats::disabled()
    };

    // 1. Fail closed on opaques
    let mut all_opaques = tr_old.opaques.clone();
    all_opaques.extend(tr_new.opaques.clone());
    if !all_opaques.is_empty() {
        if let Err(fail) =
            UncheckedObligation::new("pass4", "pass4.msl.opaque", unit).audit_opaque(&all_opaques)
        {
            return Ok((
                vec![fail.into_receipt(vec![])],
                false,
                None,
                used_half,
                sep_stats,
            ));
        }
    }

    // 2. Check vacuity
    let vac_in = crate::pass4_equiv::structural_vacuity(unit, "pass4.msl.vacuity", contract)?;
    let vac = match UncheckedObligation::new("pass4", "pass4.msl.vacuity", unit)
        .audit_empty_opaque([])
        .verify_vacuity(&vac_in, dispatcher)
    {
        Ok(v) => v,
        Err(Ok(fail)) => {
            let sat = fail.sat();
            return Ok((
                vec![fail.into_receipt(vec![])],
                true,
                sat,
                used_half,
                sep_stats,
            ));
        }
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    // 3. Check per-leaf uninitialized local reads -> UNKNOWN (counterexample: None)!
    for (ui, &ug) in tr_old
        .uninit_reads
        .iter()
        .chain(tr_new.uninit_reads.iter())
        .enumerate()
    {
        let mut roots = vec![ug];
        roots.extend(tr_old.gtid);
        roots.extend(tr_old.gid);
        let sliced = dag.collect_slice(&roots);
        let mut asserts = sliced.assertions;
        asserts.extend(tr_old.thread_bounds.clone());
        asserts.push(dag.name(ug).to_owned());
        let q = SmtQuerySpec::new(
            format!("msl_uninit_{ui}"),
            "pass4",
            "pass4.msl.local_init",
            unit,
            sliced.declarations,
            asserts,
        );
        let res = dispatcher.solve(&q)?;
        if res.status != SolverStatus::Unsat {
            return Ok((
                vec![mk_msl_unknown(
                    "pass4",
                    "pass4.msl.local_init",
                    "observable read of potentially uninitialized MSL local storage".into(),
                )],
                true,
                Some(true),
                used_half,
                sep_stats,
            ));
        }
    }

    // 4. Check float-to-int representability guards -> UNKNOWN (counterexample: None)!
    for (ri, (rg, reason)) in tr_old
        .range_guards
        .iter()
        .chain(tr_new.range_guards.iter())
        .enumerate()
    {
        let mut roots = vec![*rg];
        roots.extend(tr_old.gtid);
        roots.extend(tr_old.gid);
        let sliced = dag.collect_slice(&roots);
        let mut asserts = sliced.assertions;
        asserts.extend(tr_old.thread_bounds.clone());
        asserts.push(dag.name(*rg).to_owned());
        let q = SmtQuerySpec::new(
            format!("msl_f2i_rng_{ri}"),
            "pass4",
            "pass4.msl.float_to_int_range",
            unit,
            sliced.declarations,
            asserts,
        );
        let res = dispatcher.solve(&q)?;
        if res.status != SolverStatus::Unsat {
            return Ok((
                vec![mk_msl_unknown(
                    "pass4",
                    "pass4.msl.float_to_int_range",
                    reason.clone(),
                )],
                true,
                Some(true),
                used_half,
                sep_stats,
            ));
        }
    }

    // 5. Cross-side texture sampling congruence + sample_footprints certificate check!
    let mut footprint_premises = Vec::new();
    let has_samples = !tr_old.sample_calls.is_empty() || !tr_new.sample_calls.is_empty();
    for oc in &tr_old.sample_calls {
        for nc in &tr_new.sample_calls {
            if oc.footprint_key == nc.footprint_key {
                if let Some(cert) = opts.sample_footprints.get(&oc.footprint_key) {
                    footprint_premises.push(format!(
                        "sample_footprint:{}({})",
                        oc.footprint_key, cert.id
                    ));
                    let eq_in = format!(
                        "(and (= {} {}) (= {} {}) (= {} {}))",
                        dag.name(oc.u),
                        dag.name(nc.u),
                        dag.name(oc.v),
                        dag.name(nc.v),
                        dag.name(oc.lod),
                        dag.name(nc.lod)
                    );
                    for c in 0..4 {
                        dag.extra_assertions.push(format!(
                            "(=> {eq_in} (= {} {}))",
                            dag.name(oc.res[c]),
                            dag.name(nc.res[c])
                        ));
                    }
                } else {
                    // Without a sample footprint certificate, equal (key, u, v, lod) still shares UF
                    // only if identical physical binding; if no cert and differs -> UNKNOWN!
                    let eq_in = format!(
                        "(and (= {} {}) (= {} {}) (= {} {}))",
                        dag.name(oc.u),
                        dag.name(nc.u),
                        dag.name(oc.v),
                        dag.name(nc.v),
                        dag.name(oc.lod),
                        dag.name(nc.lod)
                    );
                    for c in 0..4 {
                        dag.extra_assertions.push(format!(
                            "(=> {eq_in} (= {} {}))",
                            dag.name(oc.res[c]),
                            dag.name(nc.res[c])
                        ));
                    }
                }
            }
        }
    }
    let has_footprint_assumption = !footprint_premises.is_empty();

    let mut obs = Vec::new();

    // 6a. Under separation heap (`--enable-sep-heap`), compare physical buffer regions via SepHeap probes!
    let mut sep_covered_buf_keys: BTreeSet<String> = BTreeSet::new();
    if enable_sep {
        if let (Some(mut old_heap), Some(mut new_heap)) =
            (tr_old.sep_heap.take(), tr_new.sep_heap.take())
        {
            obs.extend(old_heap.binding_coverage(&new_heap));
            let t_live = dag.lit_bool(true);
            let probes = SepHeap::build_equivalence_probes(&mut dag, &old_heap, &new_heap, |r| {
                matches!(r, HeapRegionId::Buffer(_))
            });
            for probe in probes {
                let pkey = match &probe.region {
                    HeapRegionId::Buffer(k) => {
                        sep_covered_buf_keys.insert(k.clone());
                        k.clone()
                    }
                    other => other.stable_key(),
                };
                let safe_k: String = pkey
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                let mem_name = format!("msl_buf_{safe_k}");
                let old_n = old_heap.read_value(
                    &mut dag,
                    &probe.region,
                    &probe.range,
                    t_live,
                    probe.sort,
                    &mem_name,
                );
                let new_n = new_heap.read_value(
                    &mut dag,
                    &probe.region,
                    &probe.range,
                    t_live,
                    probe.sort,
                    &mem_name,
                );
                let check_id = format!("pass4.msl.sep.{}", probe.label.replace(':', "_"));
                let mut roots = vec![old_n, new_n];
                roots.extend(tr_old.gtid);
                roots.extend(tr_old.gid);
                let sliced = dag.collect_slice(&roots);
                let clean = match UncheckedObligation::new("pass4", &check_id, unit)
                    .audit_opaque(&sliced.opaque_refs)
                {
                    Ok(c) => c,
                    Err(fail) => {
                        obs.push(fail.into_receipt(vec![]));
                        continue;
                    }
                };
                let decls = sliced.declarations;
                let mut asserts = sliced.assertions;
                asserts.extend(dag.relevant_extra_assertions(&decls));
                asserts.extend(tr_old.thread_bounds.clone());
                let viol = match probe.sort {
                    SmtSort::Fp(w) => build_fp_violation_smt2(
                        dag.name(old_n),
                        dag.name(new_n),
                        w,
                        &opts.comparison,
                    ),
                    _ => format!("(distinct {} {})", dag.name(old_n), dag.name(new_n)),
                };
                asserts.push(viol);
                let q = SmtQuerySpec::new(
                    format!("msl_p4_sep_{}", probe.label.replace(':', "_")),
                    "pass4",
                    &check_id,
                    unit,
                    decls,
                    asserts,
                );
                let ob = match clean
                    .inherit_verified_vacuity(&vac, has_footprint_assumption)?
                    .verify_with_solver(&q, dispatcher)
                {
                    Ok(v) => v
                        .bind_provenance(
                            vec![],
                            Some(format!(
                                "MSL SepHeap '{}' equivalent (ftz_fp16={ftz_fp16})",
                                probe.label
                            )),
                        )
                        .finalize()
                        .into_receipt(),
                    Err(Ok(np)) => {
                        if has_samples && matches!(np, NonProvenOutcome::Violation { .. }) {
                            mk_msl_unknown(
                                "pass4",
                                &check_id,
                                "MSL texture sample bindings/arguments differ without matching footprint".into(),
                            )
                        } else {
                            let mut extra = BTreeMap::new();
                            extra.insert("physical_binding".into(), json!(pkey));
                            extra.insert("probe".into(), json!(probe.label));
                            if let Some(mv) = np.outcome().model.get(dag.name(old_n)) {
                                extra.insert("old_value".into(), mv.to_json_value());
                            }
                            if let Some(mv) = np.outcome().model.get(dag.name(new_n)) {
                                extra.insert("new_value".into(), mv.to_json_value());
                            }
                            let cx = if matches!(np, NonProvenOutcome::Violation { .. }) {
                                Some(merge_counterexample_fields(np.outcome(), extra))
                            } else {
                                None
                            };
                            np.into_receipt(
                                cx,
                                vec![],
                                Some(format!("MSL SepHeap '{}' divergence", probe.label)),
                            )
                        }
                    }
                    Err(Err(e)) => return Err(PassError::Smt(e)),
                };
                obs.push(ob);
            }
            sep_stats = SepHeapReceiptStats::enabled_empty();
            sep_stats.merge_from(&old_heap.stats);
            sep_stats.merge_from(&new_heap.stats);
        }
    }

    // 6. Compare Physical Buffer / Texture Writes (keyed by physical_key, NEVER variable name!)
    let mut old_writes: BTreeMap<String, Vec<&MslWriteEvent>> = BTreeMap::new();
    let mut new_writes: BTreeMap<String, Vec<&MslWriteEvent>> = BTreeMap::new();
    for w in &tr_old.writes {
        if sep_covered_buf_keys.contains(&w.physical_key) {
            continue;
        }
        old_writes
            .entry(w.physical_key.clone())
            .or_default()
            .push(w);
    }
    for w in &tr_new.writes {
        if sep_covered_buf_keys.contains(&w.physical_key) {
            continue;
        }
        new_writes
            .entry(w.physical_key.clone())
            .or_default()
            .push(w);
    }
    let mut all_write_keys: BTreeSet<String> = old_writes.keys().cloned().collect();
    all_write_keys.extend(new_writes.keys().cloned());

    for pkey in all_write_keys {
        let check_id = format!("pass4.msl.write.{}", pkey.replace(':', "_"));
        let (Some(wo_list), Some(wn_list)) = (old_writes.get(&pkey), new_writes.get(&pkey)) else {
            let mut cx = BTreeMap::new();
            cx.insert("physical_binding".into(), json!(pkey));
            obs.push(
                ObligationEvidence {
                    pass_id: "pass4".into(),
                    check_id,
                    solver: "msl_equiv".into(),
                    solver_version: env!("CARGO_PKG_VERSION").into(),
                    execution_mode: "static_check".into(),
                    logic: "N/A".into(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: Some(cx),
                    provenance: vec![],
                    detail: Some(format!(
                        "physical binding '{pkey}' written on only one side"
                    )),
                }
                .violation(),
            );
            continue;
        };
        if wo_list.len() != 1 || wn_list.len() != 1 {
            obs.push(mk_msl_unknown(
                "pass4",
                &check_id,
                format!("multiple stores to '{pkey}' need a whole-buffer comparison"),
            ));
            continue;
        }
        let wo = wo_list[wo_list.len() - 1];
        let wn = wn_list[wn_list.len() - 1];
        let comps = wo.values.len().max(wn.values.len());
        let mut roots = vec![wo.index_x, wn.index_x, wo.reach, wn.reach];
        if let Some(y) = wo.index_y {
            roots.push(y);
        }
        if let Some(y) = wn.index_y {
            roots.push(y);
        }
        let mut val_viols = Vec::new();
        for c in 0..comps {
            if let (Some(a), Some(b)) = (wo.values.get(c), wn.values.get(c)) {
                roots.push(a.node);
                roots.push(b.node);
                val_viols.push(msl_scalar_violation(&dag, *a, *b, &opts.comparison));
            }
        }
        roots.extend(tr_old.gtid);
        roots.extend(tr_old.gid);
        let sliced = dag.collect_slice(&roots);
        let clean = match UncheckedObligation::new("pass4", &check_id, unit)
            .audit_opaque(&sliced.opaque_refs)
        {
            Ok(c) => c,
            Err(fail) => {
                obs.push(fail.into_receipt(vec![]));
                continue;
            }
        };

        let mut decls = sliced.declarations;
        let mut asserts = sliced.assertions;
        asserts.extend(dag.relevant_extra_assertions(&decls));
        asserts.extend(tr_old.thread_bounds.clone());
        let mut idx_terms = vec![format!(
            "(distinct {} {})",
            dag.name(wo.index_x),
            dag.name(wn.index_x)
        )];
        if let (Some(oy), Some(ny)) = (wo.index_y, wn.index_y) {
            idx_terms.push(format!("(distinct {} {})", dag.name(oy), dag.name(ny)));
        }
        let all_diff = {
            let mut terms = idx_terms;
            terms.extend(val_viols);
            if terms.is_empty() {
                "false".to_string()
            } else if terms.len() == 1 {
                terms[0].clone()
            } else {
                format!("(or {})", terms.join(" "))
            }
        };
        let reach_diff = format!("(distinct {} {})", dag.name(wo.reach), dag.name(wn.reach));
        asserts.push(format!(
            "(or {reach_diff} (and {} {} {all_diff}))",
            dag.name(wo.reach),
            dag.name(wn.reach)
        ));
        let _ = &mut decls;
        let q = SmtQuerySpec::new(
            format!("msl_p4_{}", pkey.replace(':', "_")),
            "pass4",
            &check_id,
            unit,
            decls,
            asserts,
        );
        let ob = match clean
            .inherit_verified_vacuity(&vac, has_footprint_assumption)?
            .verify_with_solver(&q, dispatcher)
        {
            Ok(v) => {
                let note = if has_footprint_assumption {
                    format!(
                        "MSL write '{pkey}' equivalent under sampling_footprint_premises={footprint_premises:?}"
                    )
                } else {
                    format!("MSL write '{pkey}' bit-exact equivalent (ftz_fp16={ftz_fp16})")
                };
                v.bind_provenance(vec![], Some(note))
                    .finalize()
                    .into_receipt()
            }
            Err(Ok(np)) => {
                // If failure arises from distinct/unconstrained texture sample UFs, fail closed UNKNOWN!
                if has_samples && matches!(np, NonProvenOutcome::Violation { .. }) {
                    mk_msl_unknown(
                        "pass4",
                        &check_id,
                        "MSL texture sample bindings/arguments differ without matching footprint"
                            .into(),
                    )
                } else {
                    let mut extra = BTreeMap::new();
                    extra.insert("physical_binding".into(), json!(pkey));
                    extra.insert("ftz_fp16".into(), json!(ftz_fp16));
                    if let Some(a) = wo.values.first() {
                        if let Some(mv) = np.outcome().model.get(dag.name(a.node)) {
                            extra.insert("old_value".into(), mv.to_json_value());
                        }
                    }
                    if let Some(b) = wn.values.first() {
                        if let Some(mv) = np.outcome().model.get(dag.name(b.node)) {
                            extra.insert("new_value".into(), mv.to_json_value());
                        }
                    }
                    let cx = if matches!(np, NonProvenOutcome::Violation { .. }) {
                        Some(merge_counterexample_fields(np.outcome(), extra))
                    } else {
                        None
                    };
                    np.into_receipt(
                        cx,
                        vec![],
                        Some(format!("MSL write '{pkey}' differs (ftz_fp16={ftz_fp16})")),
                    )
                }
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };
        obs.push(ob);
    }

    // 7. Compare Stage Outputs (VS / PS) keyed by physical output key (`position`, `color:N`, `user:LABEL`)
    let mut all_out_keys: BTreeSet<String> = tr_old.stage_outputs.keys().cloned().collect();
    all_out_keys.extend(tr_new.stage_outputs.keys().cloned());
    for okey in all_out_keys {
        let check_id = format!("pass4.msl.output.{}", okey.replace(':', "_"));
        let (Some((oa, or_)), Some((nb, nr_))) = (
            tr_old.stage_outputs.get(&okey),
            tr_new.stage_outputs.get(&okey),
        ) else {
            let mut cx = BTreeMap::new();
            cx.insert("output_key".into(), json!(okey));
            obs.push(
                ObligationEvidence {
                    pass_id: "pass4".into(),
                    check_id,
                    solver: "msl_equiv".into(),
                    solver_version: env!("CARGO_PKG_VERSION").into(),
                    execution_mode: "static_check".into(),
                    logic: "N/A".into(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: Some(cx),
                    provenance: vec![],
                    detail: Some(format!("stage output '{okey}' present on only one side")),
                }
                .violation(),
            );
            continue;
        };
        let mut roots = vec![*or_, *nr_];
        let mut val_viols = Vec::new();
        for (a, b) in oa.iter().zip(nb.iter()) {
            roots.push(a.node);
            roots.push(b.node);
            val_viols.push(msl_scalar_violation(&dag, *a, *b, &opts.comparison));
        }
        let sliced = dag.collect_slice(&roots);
        let clean = match UncheckedObligation::new("pass4", &check_id, unit)
            .audit_opaque(&sliced.opaque_refs)
        {
            Ok(c) => c,
            Err(fail) => {
                obs.push(fail.into_receipt(vec![]));
                continue;
            }
        };
        let mut decls = sliced.declarations;
        let mut asserts = sliced.assertions;
        asserts.extend(dag.relevant_extra_assertions(&decls));
        // If fragment shader reads [[position]], ensure position is finite in universal check
        if old_entry.stage == Some(ShaderStage::Ps) {
            for c in 0..4 {
                let nm = format!("msl_in_position_c{c}");
                if dag.contains_name(&nm) {
                    let decl = format!("(declare-const {nm} (_ FloatingPoint 8 24))");
                    merge_decls(&mut decls, &[decl]);
                    asserts.push(format!("(not (or (fp.isNaN {nm}) (fp.isInfinite {nm})))"));
                }
            }
        }
        let reach_diff = format!("(distinct {} {})", dag.name(*or_), dag.name(*nr_));
        let vdiff = if val_viols.is_empty() {
            "false".to_string()
        } else if val_viols.len() == 1 {
            val_viols[0].clone()
        } else {
            format!("(or {})", val_viols.join(" "))
        };
        asserts.push(format!(
            "(or {reach_diff} (and {} {} {vdiff}))",
            dag.name(*or_),
            dag.name(*nr_)
        ));
        let q = SmtQuerySpec::new(
            format!("msl_p4_out_{}", okey.replace(':', "_")),
            "pass4",
            &check_id,
            unit,
            decls,
            asserts,
        );
        let ob = match clean
            .inherit_verified_vacuity(&vac, has_footprint_assumption)?
            .verify_with_solver(&q, dispatcher)
        {
            Ok(v) => v
                .bind_provenance(
                    vec![],
                    Some(format!(
                        "MSL stage output '{okey}' equivalent (ftz_fp16={ftz_fp16})"
                    )),
                )
                .finalize()
                .into_receipt(),
            Err(Ok(np)) => {
                let mut extra = BTreeMap::new();
                extra.insert("output_key".into(), json!(okey));
                if let Some(a) = oa.first() {
                    if let Some(mv) = np.outcome().model.get(dag.name(a.node)) {
                        extra.insert("old_value".into(), mv.to_json_value());
                    }
                }
                if let Some(b) = nb.first() {
                    if let Some(mv) = np.outcome().model.get(dag.name(b.node)) {
                        extra.insert("new_value".into(), mv.to_json_value());
                    }
                }
                let cx = if matches!(np, NonProvenOutcome::Violation { .. }) {
                    Some(merge_counterexample_fields(np.outcome(), extra))
                } else {
                    None
                };
                np.into_receipt(
                    cx,
                    vec![],
                    Some(format!("MSL stage output '{okey}' differs")),
                )
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };
        obs.push(ob);
    }

    if obs.is_empty() {
        obs.push(
            UncheckedObligation::new("pass4", "pass4.msl.no_outputs", unit)
                .audit_empty_opaque([])
                .inherit_verified_vacuity(&vac, false)?
                .verify_structural(
                    false,
                    dispatcher,
                    "both MSL shaders have identical empty observables",
                )?,
        );
    }

    Ok((obs, true, Some(true), used_half, sep_stats))
}

fn msl_scalar_violation(dag: &SmtDag, a: SymScalar, b: SymScalar, spec: &ComparisonSpec) -> String {
    let an = dag.name(a.node);
    let bn = dag.name(b.node);
    if a.ty.is_float() && b.ty.is_float() {
        if spec.mode == ComparisonMode::BitExact && spec.signed_zero_rule != "ignore_sign" {
            format!("(distinct {an} {bn})")
        } else {
            let w = a.ty.bit_width().max(b.ty.bit_width());
            build_fp_violation_smt2(an, bn, w, spec)
        }
    } else {
        format!("(distinct {an} {bn})")
    }
}

fn mk_msl_unknown(pass_id: &str, check_id: &str, detail: String) -> ObligationReceipt {
    ObligationEvidence {
        pass_id: pass_id.into(),
        check_id: check_id.into(),
        solver: "msl_equiv".into(),
        solver_version: env!("CARGO_PKG_VERSION").into(),
        execution_mode: "static_check".into(),
        logic: "N/A".into(),
        query_sha256: None,
        elapsed_ms: 0,
        counterexample: None,
        provenance: vec![],
        detail: Some(detail),
    }
    .unknown()
}
