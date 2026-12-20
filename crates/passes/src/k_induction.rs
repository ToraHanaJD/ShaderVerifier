mod finite;
use crate::barrier_perm::run_c2_barrier_permission_pass;
use crate::error::PassError;
use crate::symexec::{
    is_provably_false_reach, CoreIrSymExec, ExecTrace, LoopStepResult, PendingDeepLoop, SymVal,
    UniformitySiteKind,
};
pub(crate) use finite::{certificate, loop_test, Finite, Induction, InductionOrder};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::*;
use sv_smt::*;

const K_SCHEDULE: &[u32] = &[1, 2, 4];
const CONCRETE_PREFIX_LIMIT: usize = 64;
const MAX_NESTING_RECURSION: u32 = 4;

/// Independently reproducible bounds for eligible natural loops. The bound
/// does not by itself discharge any safety or equivalence obligation.
pub fn finite_bounds(ir: &CoreSsaIr) -> BTreeMap<String, usize> {
    let Some(f) = ir.entry_function() else {
        return BTreeMap::new();
    };
    f.blocks
        .iter()
        .filter_map(|b| certificate(ir, f, b).map(|cert| (b.id.clone(), cert.max)))
        .collect()
}

pub struct KInductionSingleLaneOutput {
    pub obligations: Vec<ObligationReceipt>,
    pub stats: KInductionReceiptStats,
}

pub struct KInductionTwoLaneOutput {
    pub obligations: Vec<ObligationReceipt>,
    pub stats: KInductionReceiptStats,
    pub barrier_perm_stats: BarrierPermReceiptStats,
    pub sym_decisions: Vec<SymmetryQueryDecision>,
    pub coalesced_duplicate_sites: u64,
}

#[derive(Debug, Clone)]
struct StepObligation {
    check_id: String,
    reach_node: NodeId,
    viol_expr: String,
    roots: Vec<NodeId>,
    provenance: Vec<ProvenanceEntry>,
    detail: String,
    safe_detail: String,
    extra_meta: BTreeMap<String, serde_json::Value>,
    unknown_extent_shared: Option<String>,
}

#[derive(Debug, Clone)]
struct AffinePhiInfo {
    phi_id: String,
    init_node: NodeId,
    init_const: Option<u32>,
    stride: u32,
}

#[derive(Debug, Clone)]
struct LoopGuardInfo {
    iv_phi: String,
    bound_node: NodeId,
    bound_const: Option<u32>,
    is_strict_ult: bool,
    trip_bound_kind: String,
}

#[derive(Debug, Clone)]
struct InvCandidate {
    /// Template evaluated at any state map `phi_id -> NodeId` (single-lane).
    kind: InvCandidateKind,
}

#[derive(Debug, Clone)]
enum InvCandidateKind {
    EqInit {
        phi_id: String,
        init_node: NodeId,
    },
    UgeInit {
        phi_id: String,
        init_node: NodeId,
    },
    UleBound {
        phi_id: String,
        bound_node: NodeId,
    },
    StrideMask {
        phi_id: String,
        mask: u32,
        rem: u32,
    },
    AffineCoupled {
        iv_phi: String,
        iv_init: NodeId,
        aux_phi: String,
        aux_init: NodeId,
        iv_stride: u32,
        aux_stride: u32,
    },
}

impl InvCandidate {
    fn instantiate(
        &self,
        dag: &SmtDag,
        state: &BTreeMap<String, SymVal>,
        roots: &mut Vec<NodeId>,
    ) -> Option<String> {
        match &self.kind {
            InvCandidateKind::EqInit { phi_id, init_node } => {
                let p = state.get(phi_id)?.as_scalar()?;
                roots.extend([p, *init_node]);
                Some(format!("(= {} {})", dag.name(p), dag.name(*init_node)))
            }
            InvCandidateKind::UgeInit { phi_id, init_node } => {
                let p = state.get(phi_id)?.as_scalar()?;
                roots.extend([p, *init_node]);
                Some(format!("(bvuge {} {})", dag.name(p), dag.name(*init_node)))
            }
            InvCandidateKind::UleBound { phi_id, bound_node } => {
                let p = state.get(phi_id)?.as_scalar()?;
                roots.extend([p, *bound_node]);
                Some(format!("(bvule {} {})", dag.name(p), dag.name(*bound_node)))
            }
            InvCandidateKind::StrideMask { phi_id, mask, rem } => {
                let p = state.get(phi_id)?.as_scalar()?;
                roots.push(p);
                Some(format!(
                    "(= (bvand {} #x{mask:08x}) #x{rem:08x})",
                    dag.name(p)
                ))
            }
            InvCandidateKind::AffineCoupled {
                iv_phi,
                iv_init,
                aux_phi,
                aux_init,
                iv_stride,
                aux_stride,
            } => {
                let iv = state.get(iv_phi)?.as_scalar()?;
                let aux = state.get(aux_phi)?.as_scalar()?;
                roots.extend([iv, *iv_init, aux, *aux_init]);
                let diff_iv = format!("(bvsub {} {})", dag.name(iv), dag.name(*iv_init));
                let scaled = if *iv_stride == 1 && *aux_stride == 1 {
                    diff_iv
                } else if *iv_stride == 1 {
                    format!("(bvmul {diff_iv} #x{aux_stride:08x})")
                } else if aux_stride.is_multiple_of(*iv_stride) {
                    let ratio = aux_stride / iv_stride;
                    format!("(bvmul {diff_iv} #x{ratio:08x})")
                } else {
                    format!("(bvmul (bvudiv {diff_iv} #x{iv_stride:08x}) #x{aux_stride:08x})")
                };
                let expected = format!("(bvadd {} {scaled})", dag.name(*aux_init));
                Some(format!("(= {} {expected})", dag.name(aux)))
            }
        }
    }
}

fn out_of_bounds_bv32(index: &str, count: u64) -> String {
    if count > u64::from(u32::MAX) {
        "false".to_string()
    } else {
        format!("(bvuge {index} #x{count:08x})")
    }
}

fn ir_type_to_smt_sort(ty: &IrType) -> SmtSort {
    match ty {
        IrType::Bool => SmtSort::Bool,
        IrType::Int { width, .. } => SmtSort::Bv(*width),
        IrType::Float { width } => SmtSort::Fp(*width),
        IrType::Vector { elem, .. } => ir_type_to_smt_sort(elem),
        _ => SmtSort::Bv(32),
    }
}

fn parse_const_bv32(dag: &SmtDag, node: NodeId) -> Option<u32> {
    let dn = dag.node(node)?;
    if let DagNodeKind::Def { expr } = &dn.kind {
        let hex = expr.trim().strip_prefix("#x")?;
        if hex.len() <= 8 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return u32::from_str_radix(hex, 16).ok();
        }
    }
    None
}

fn find_func<'a>(ir: &'a CoreSsaIr, func_id: &str) -> Option<&'a IrFunction> {
    ir.functions.iter().find(|f| f.id == func_id)
}

fn find_block<'a>(func: &'a IrFunction, bid: &str) -> Option<&'a IrBlock> {
    func.blocks.iter().find(|b| b.id == bid)
}

fn to_borrowed_edges_from_func<'b>(
    func: &'b IrFunction,
    edges: &BTreeMap<(String, String), NodeId>,
) -> BTreeMap<(&'b str, &'b str), NodeId> {
    let mut out = BTreeMap::new();
    for ((s, d), &r) in edges {
        if let (Some(sb), Some(db)) = (find_block(func, s), find_block(func, d)) {
            out.insert((sb.id.as_str(), db.id.as_str()), r);
        }
    }
    out
}

fn body_block_refs<'b>(func: &'b IrFunction, body_blocks: &[String]) -> Vec<&'b str> {
    body_blocks
        .iter()
        .filter_map(|id| find_block(func, id).map(|b| b.id.as_str()))
        .collect()
}

/// Analyze header PHIs and loop continuation condition to discover affine induction variables,
/// constant/symbolic trip bounds, and eligibility for exact closed-form reachability checks.
fn analyze_loop_structure(
    func: &IrFunction,
    pending: &PendingDeepLoop,
    dag: &SmtDag,
    init_phis: &BTreeMap<String, SymVal>,
) -> (Vec<AffinePhiInfo>, Option<LoopGuardInfo>, bool) {
    let Some(hdr_blk) = find_block(func, &pending.header_id) else {
        return (Vec::new(), None, false);
    };
    let body_set: BTreeSet<&str> = pending.body_blocks.iter().map(String::as_str).collect();
    let block_map: BTreeMap<&str, &IrBlock> =
        func.blocks.iter().map(|b| (b.id.as_str(), b)).collect();

    // Check single backedge, no early exits from body, no nested loops, no loop-carried memory ops
    let mut backedge_sources = Vec::new();
    let mut has_early_exit = false;
    let mut has_nested_loop = false;
    let mut has_body_branch_or_select = false;
    let mut has_loop_carried_mem_read = false;

    for &bid in &body_set {
        if let Some(blk) = block_map.get(bid) {
            if blk.structured_control.is_some() {
                has_nested_loop = true;
            }
            for tgt in blk.terminator.targets() {
                if tgt == pending.header_id.as_str() {
                    backedge_sources.push(bid);
                } else if tgt == pending.merge_block.as_str() || !body_set.contains(tgt) {
                    has_early_exit = true;
                }
            }
            if !matches!(blk.terminator, IrTerminator::Branch { .. }) {
                has_body_branch_or_select = true;
            }
            for inst in &blk.instructions {
                if matches!(inst.op, IrOp::Select { .. }) {
                    has_body_branch_or_select = true;
                }
                if matches!(
                    inst.op,
                    IrOp::LoadShared { .. }
                        | IrOp::LoadResource { .. }
                        | IrOp::LoadStructured { .. }
                        | IrOp::AtomicShared { .. }
                        | IrOp::AtomicResource { .. }
                ) {
                    has_loop_carried_mem_read = true;
                }
            }
        }
    }

    // Collect instructions across header + body for stride detection
    let mut inst_by_res: BTreeMap<&str, &IrInst> = BTreeMap::new();
    for inst in &hdr_blk.instructions {
        if let Some(r) = inst.result.as_deref() {
            inst_by_res.insert(r, inst);
        }
    }
    for &bid in &body_set {
        if let Some(blk) = block_map.get(bid) {
            for inst in &blk.instructions {
                if let Some(r) = inst.result.as_deref() {
                    inst_by_res.insert(r, inst);
                }
            }
        }
    }

    let mut affine_phis = Vec::new();
    let mut all_phis_pure_affine = !hdr_blk.phis.is_empty();

    for phi in &hdr_blk.phis {
        let Some(init_node) = init_phis.get(&phi.result).and_then(SymVal::as_scalar) else {
            all_phis_pure_affine = false;
            continue;
        };
        if !matches!(phi.ty, IrType::Int { width: 32, .. }) {
            all_phis_pure_affine = false;
            continue;
        }
        let back_incs: Vec<&PhiIncoming> = phi
            .incomings
            .iter()
            .filter(|inc| {
                body_set.contains(inc.block.as_str()) || inc.block == pending.continue_block
            })
            .collect();
        if back_incs.len() != 1 {
            all_phis_pure_affine = false;
            continue;
        }
        let stride_opt = match &back_incs[0].value {
            ValueRef::Ssa { id } if id == &phi.result => Some(0u32),
            ValueRef::Ssa { id } => {
                if let Some(inst) = inst_by_res.get(id.as_str()) {
                    match &inst.op {
                        IrOp::IAdd {
                            lhs: ValueRef::Ssa { id: base },
                            rhs:
                                ValueRef::ConstInt {
                                    value: c,
                                    width: 32,
                                    ..
                                },
                        }
                        | IrOp::IAdd {
                            lhs:
                                ValueRef::ConstInt {
                                    value: c,
                                    width: 32,
                                    ..
                                },
                            rhs: ValueRef::Ssa { id: base },
                        } if base == &phi.result && *c >= 0 => u32::try_from(*c).ok(),
                        _ => None,
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(stride) = stride_opt {
            affine_phis.push(AffinePhiInfo {
                phi_id: phi.result.clone(),
                init_node,
                init_const: parse_const_bv32(dag, init_node),
                stride,
            });
        } else {
            all_phis_pure_affine = false;
        }
    }

    // Analyze header terminator condition for monotone upper bound `iv < bound` or `iv <= bound`
    let mut guard_info: Option<LoopGuardInfo> = None;
    if let IrTerminator::CondBranch {
        cond: ValueRef::Ssa { id: cond_id },
        false_target,
        ..
    } = &hdr_blk.terminator
    {
        if false_target == &pending.merge_block {
            if let Some(cmp_inst) = inst_by_res.get(cond_id.as_str()) {
                if let IrOp::ICmp {
                    pred,
                    lhs: ValueRef::Ssa { id: iv_id },
                    rhs,
                } = &cmp_inst.op
                {
                    let strict_opt = match pred {
                        CmpPred::ULt => Some(true),
                        CmpPred::ULe => Some(false),
                        _ => None,
                    };
                    if let Some(is_strict_ult) = strict_opt {
                        if affine_phis
                            .iter()
                            .any(|p| p.phi_id == *iv_id && p.stride > 0)
                        {
                            match rhs {
                                ValueRef::ConstInt {
                                    value: bval,
                                    width: 32,
                                    ..
                                } if *bval >= 0 => {
                                    if let Ok(b32) = u32::try_from(*bval) {
                                        let kind = if pending.nesting_depth > 1 {
                                            format!("nested_const({b32})")
                                        } else {
                                            format!("const({b32})")
                                        };
                                        // Find/reuse bound node if present; placeholder resolved below
                                        if let Some(iv_info) =
                                            affine_phis.iter().find(|p| p.phi_id == *iv_id)
                                        {
                                            guard_info = Some(LoopGuardInfo {
                                                iv_phi: iv_id.clone(),
                                                bound_node: iv_info.init_node,
                                                bound_const: Some(b32),
                                                is_strict_ult,
                                                trip_bound_kind: kind,
                                            });
                                        }
                                    }
                                }
                                ValueRef::Ssa { id: b_ssa } => {
                                    if let Some(b_node) = pending
                                        .preheader_vals
                                        .get(b_ssa)
                                        .and_then(SymVal::as_scalar)
                                    {
                                        let b_const = parse_const_bv32(dag, b_node);
                                        let kind = if let Some(bc) = b_const {
                                            format!("const({bc})")
                                        } else if pending.nesting_depth > 1 {
                                            "nested_symbolic".to_string()
                                        } else {
                                            "parameterized_symbolic".to_string()
                                        };
                                        guard_info = Some(LoopGuardInfo {
                                            iv_phi: iv_id.clone(),
                                            bound_node: b_node,
                                            bound_const: b_const,
                                            is_strict_ult,
                                            trip_bound_kind: kind,
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    let closed_form_eligible = backedge_sources.len() == 1
        && !has_early_exit
        && !has_nested_loop
        && !has_body_branch_or_select
        && !has_loop_carried_mem_read
        && all_phis_pure_affine
        && guard_info.is_some();

    (affine_phis, guard_info, closed_form_eligible)
}

fn extract_step_obligations(
    ir: &CoreSsaIr,
    dag: &SmtDag,
    trace: &ExecTrace,
) -> Vec<StepObligation> {
    let mut out = Vec::new();
    for acc in &trace.shared_accesses {
        if let Some(ec) = ir
            .shared_by_id(&acc.shared_id)
            .zip(acc.byte_layout)
            .and_then(|(d, l)| crate::symexec::shared_index_limit(d, l))
        {
            let mut extra = BTreeMap::new();
            extra.insert("shared_buffer".to_string(), json!(acc.shared_name));
            extra.insert("element_count".to_string(), json!(ec));
            extra.insert("max_valid".to_string(), json!(ec.saturating_sub(1)));
            out.push(StepObligation {
                check_id: "pass3.oob.workgroup".to_string(),
                reach_node: acc.reach_node,
                viol_expr: out_of_bounds_bv32(dag.name(acc.index_node), ec),
                roots: vec![acc.index_node, acc.reach_node],
                provenance: acc.provenance.clone(),
                detail: format!(
                    "workgroup shared memory '{}' OOB (element_count={}, max_valid={})",
                    acc.shared_name,
                    ec,
                    ec.saturating_sub(1)
                ),
                safe_detail: format!(
                    "shared '{}' access in bounds (< {}) [k-induction]",
                    acc.shared_name, ec
                ),
                extra_meta: extra,
                unknown_extent_shared: None,
            });
        } else {
            out.push(StepObligation {
                check_id: "pass3.oob.workgroup".to_string(),
                reach_node: acc.reach_node,
                viol_expr: "true".to_string(),
                roots: vec![acc.reach_node],
                provenance: acc.provenance.clone(),
                detail: format!("shared '{}' extent unknown", acc.shared_name),
                safe_detail: String::new(),
                extra_meta: BTreeMap::new(),
                unknown_extent_shared: Some(acc.shared_name.clone()),
            });
        }
    }
    for acc in &trace.buffer_accesses {
        let mut extra = BTreeMap::new();
        extra.insert("resource".to_string(), json!(acc.resource_name));
        if let Some(n) = acc.element_count {
            extra.insert("element_count".into(), json!(n));
            extra.insert("max_valid".into(), json!(n.checked_sub(1)));
        }
        let mut roots = vec![acc.index_node, acc.reach_node];
        roots.extend(acc.view_fits);
        out.push(StepObligation {
            check_id: "pass3.oob.buffer".to_string(),
            reach_node: acc.reach_node,
            viol_expr: acc.out_of_bounds(dag),
            roots,
            provenance: acc.provenance.clone(),
            detail: format!("buffer '{}' out of bounds", acc.resource_name),
            safe_detail: format!(
                "buffer '{}' access in bounds [k-induction]",
                acc.resource_name
            ),
            extra_meta: extra,
            unknown_extent_shared: None,
        });
    }
    for hz in &trace.domain_hazards {
        let mut extra = BTreeMap::new();
        extra.insert("hazard".to_string(), json!(hz.detail));
        out.push(StepObligation {
            check_id: hz.check_id.clone(),
            reach_node: hz.reach_node,
            viol_expr: dag.name(hz.hazard_cond).to_string(),
            roots: vec![hz.hazard_cond, hz.reach_node],
            provenance: hz.provenance.clone(),
            detail: hz.detail.clone(),
            safe_detail: format!("safe: {} [k-induction]", hz.detail),
            extra_meta: extra,
            unknown_extent_shared: None,
        });
    }
    out
}

fn cti_to_unknown_receipt(
    pass_id: &str,
    check_id: &str,
    outcome: &SolverOutcome,
    provenance: Vec<ProvenanceEntry>,
    k_depth: u32,
    header_id: &str,
) -> ObligationReceipt {
    ObligationEvidence {
        pass_id: pass_id.to_string(),
        check_id: check_id.to_string(),
        solver: outcome.solver.as_str().to_string(),
        solver_version: outcome.solver_version.clone(),
        execution_mode: outcome.execution_mode.clone(),
        logic: outcome.logic.clone(),
        query_sha256: Some(outcome.query_sha256.clone()),
        elapsed_ms: outcome.elapsed_ms,
        counterexample: None,
        provenance,
        detail: Some(format!(
            "INDUCTION_FAILED (k={k_depth}, loop={header_id}): inductive step returned CTI not proven reachable from loop entry; preserved as UNKNOWN (never VIOLATION)"
        )),
    }
    .unknown()
}

fn build_houdini_candidates(
    dag: &mut SmtDag,
    affine_phis: &[AffinePhiInfo],
    guard_info: Option<&LoopGuardInfo>,
) -> Vec<InvCandidate> {
    let mut cands = Vec::new();
    for p in affine_phis {
        if p.stride == 0 {
            cands.push(InvCandidate {
                kind: InvCandidateKind::EqInit {
                    phi_id: p.phi_id.clone(),
                    init_node: p.init_node,
                },
            });
        } else {
            cands.push(InvCandidate {
                kind: InvCandidateKind::UgeInit {
                    phi_id: p.phi_id.clone(),
                    init_node: p.init_node,
                },
            });
            if p.stride > 1 && p.stride.is_power_of_two() {
                if let Some(c0) = p.init_const {
                    let mask = p.stride - 1;
                    cands.push(InvCandidate {
                        kind: InvCandidateKind::StrideMask {
                            phi_id: p.phi_id.clone(),
                            mask,
                            rem: c0 & mask,
                        },
                    });
                }
            }
        }
    }
    if let Some(g) = guard_info {
        let bound_node = if let Some(bc) = g.bound_const {
            dag.lit_bv(u64::from(bc), 32)
        } else {
            g.bound_node
        };
        cands.push(InvCandidate {
            kind: InvCandidateKind::UleBound {
                phi_id: g.iv_phi.clone(),
                bound_node,
            },
        });
    }
    // Pairwise affine coupling candidates between induction variables
    for i in 0..affine_phis.len() {
        for j in 0..affine_phis.len() {
            if i == j || affine_phis[i].stride == 0 || affine_phis[j].stride == 0 {
                continue;
            }
            if affine_phis[j].stride.is_multiple_of(affine_phis[i].stride) {
                cands.push(InvCandidate {
                    kind: InvCandidateKind::AffineCoupled {
                        iv_phi: affine_phis[i].phi_id.clone(),
                        iv_init: affine_phis[i].init_node,
                        aux_phi: affine_phis[j].phi_id.clone(),
                        aux_init: affine_phis[j].init_node,
                        iv_stride: affine_phis[i].stride,
                        aux_stride: affine_phis[j].stride,
                    },
                });
            }
        }
    }
    cands
}

#[allow(clippy::too_many_arguments)]
fn check_smt_unsat(
    dag: &SmtDag,
    unit_id: &str,
    pass_id: &str,
    query_id: &str,
    roots: &[NodeId],
    extra_decls: &[String],
    extra_asserts: &[String],
    thread_bounds: &[String],
    contract_premises: &[String],
    dispatcher: &SolverDispatcher,
    dispatched: &mut u64,
) -> Result<bool, PassError> {
    let sliced = dag.collect_slice(roots);
    if !sliced.opaque_refs.is_empty() {
        return Ok(false);
    }
    let mut decls = sliced.declarations;
    crate::pass4_equiv::merge_decls(&mut decls, extra_decls);
    let mut asserts = sliced.assertions;
    asserts.extend(dag.relevant_extra_assertions(&decls));
    asserts.extend(thread_bounds.iter().cloned());
    asserts.extend(contract_premises.iter().cloned());
    asserts.extend(extra_asserts.iter().cloned());

    let query = SmtQuerySpec::new(
        query_id,
        pass_id,
        format!("{pass_id}.k_induction.houdini"),
        unit_id,
        decls,
        asserts,
    );
    let out = dispatcher.solve(&query)?;
    *dispatched += 1;
    Ok(out.status == SolverStatus::Unsat)
}

/// Run SMT-verified Houdini greatest-fixpoint invariant synthesis over `candidates`.
/// Every surviving invariant is proven to hold at loop entry (Base UNSAT) AND be preserved
/// across every backedge transition (Step UNSAT).
#[allow(clippy::too_many_arguments)]
fn run_houdini_single_lane(
    ir: &CoreSsaIr,
    dag: &SmtDag,
    pending: &PendingDeepLoop,
    init_phis: &BTreeMap<String, SymVal>,
    sym_state: &BTreeMap<String, SymVal>,
    next_state: &BTreeMap<String, SymVal>,
    back_reach: Option<NodeId>,
    tid_nodes: [NodeId; 3],
    thread_bounds: &[String],
    contract_decls: &[String],
    contract_premises: &[String],
    outer_context_decls: &[String],
    outer_context_asserts: &[String],
    outer_context_roots: &[NodeId],
    candidates: Vec<InvCandidate>,
    dispatcher: &SolverDispatcher,
    queries_counter: &mut u64,
) -> Result<Vec<InvCandidate>, PassError> {
    let Some(back_r) = back_reach else {
        return Ok(Vec::new());
    };
    if candidates.is_empty() || next_state.is_empty() {
        return Ok(Vec::new());
    }
    let mut active = candidates;
    let mut combined_decls = contract_decls.to_vec();
    crate::pass4_equiv::merge_decls(&mut combined_decls, outer_context_decls);

    // Filter candidates by the base case (`preheader_reach => cand(init)`)
    let mut base_kept = Vec::new();
    for (ci, cand) in active.into_iter().enumerate() {
        let mut roots = vec![pending.preheader_reach];
        roots.extend(tid_nodes);
        roots.extend_from_slice(outer_context_roots);
        let Some(c_expr) = cand.instantiate(dag, init_phis, &mut roots) else {
            continue;
        };
        let mut asserts = outer_context_asserts.to_vec();
        asserts.push(dag.name(pending.preheader_reach).to_string());
        asserts.push(format!("(not {c_expr})"));
        if check_smt_unsat(
            dag,
            &ir.unit_id,
            "pass3",
            &format!("p3_kind_houdini_base_{}_{ci}", pending.header_id),
            &roots,
            &combined_decls,
            &asserts,
            thread_bounds,
            contract_premises,
            dispatcher,
            queries_counter,
        )? {
            base_kept.push(cand);
        }
    }
    active = base_kept;

    // Preserve the greatest fixed point (`Inv(S) ∧ back_reach(S) => cand(S')`)
    let mut round = 0usize;
    while !active.is_empty() {
        round += 1;
        let mut step_kept = Vec::new();
        let mut dropped = false;
        let mut inv_roots = vec![back_r, pending.preheader_reach];
        inv_roots.extend(tid_nodes);
        inv_roots.extend_from_slice(outer_context_roots);
        let mut inv_exprs = Vec::with_capacity(active.len());
        for c in &active {
            if let Some(e) = c.instantiate(dag, sym_state, &mut inv_roots) {
                inv_exprs.push(e);
            }
        }
        for (ci, cand) in active.iter().enumerate() {
            let mut roots = inv_roots.clone();
            let Some(next_expr) = cand.instantiate(dag, next_state, &mut roots) else {
                dropped = true;
                continue;
            };
            let mut asserts = outer_context_asserts.to_vec();
            asserts.push(dag.name(pending.preheader_reach).to_string());
            asserts.push(dag.name(back_r).to_string());
            asserts.extend(inv_exprs.iter().cloned());
            asserts.push(format!("(not {next_expr})"));
            if check_smt_unsat(
                dag,
                &ir.unit_id,
                "pass3",
                &format!("p3_kind_houdini_step_{}_r{round}_{ci}", pending.header_id),
                &roots,
                &combined_decls,
                &asserts,
                thread_bounds,
                contract_premises,
                dispatcher,
                queries_counter,
            )? {
                step_kept.push(cand.clone());
            } else {
                dropped = true;
            }
        }
        active = step_kept;
        if !dropped {
            break;
        }
    }
    Ok(active)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_single_obligation(
    ir: &CoreSsaIr,
    dag: &SmtDag,
    ob: &StepObligation,
    query_id: &str,
    tid_nodes: [NodeId; 3],
    thread_bounds: &[String],
    contract_decls: &[String],
    contract_premises: &[String],
    extra_decls: &[String],
    extra_asserts: &[String],
    extra_roots: &[NodeId],
    vac: &VacuityChecked<Sat>,
    dispatcher: &SolverDispatcher,
    iter_hint: Option<u64>,
) -> Result<SingleObOutcome, PassError> {
    if let Some(shared_name) = &ob.unknown_extent_shared {
        return Ok(SingleObOutcome::NonProven(
            crate::pass1_abi::unknown_shared_extent(
                "pass3",
                "pass3.oob.workgroup",
                shared_name,
                ob.provenance.clone(),
            ),
        ));
    }
    let mut roots = ob.roots.clone();
    roots.extend_from_slice(extra_roots);
    roots.extend(tid_nodes);
    let sliced = dag.collect_slice(&roots);

    let gate = UncheckedObligation::new("pass3", &ob.check_id, &ir.unit_id);
    let clean = match gate.audit_opaque(&sliced.opaque_refs) {
        Ok(c) => c,
        Err(fail) => {
            return Ok(SingleObOutcome::Opaque(
                fail.into_receipt(ob.provenance.clone()),
            ))
        }
    };

    let mut decls = sliced.declarations;
    crate::pass4_equiv::merge_decls(&mut decls, contract_decls);
    crate::pass4_equiv::merge_decls(&mut decls, extra_decls);
    let mut asserts = sliced.assertions;
    asserts.extend(dag.relevant_extra_assertions(&decls));
    asserts.extend(thread_bounds.iter().cloned());
    asserts.extend(contract_premises.iter().cloned());
    asserts.extend(extra_asserts.iter().cloned());
    asserts.push(dag.name(ob.reach_node).to_string());
    asserts.push(ob.viol_expr.clone());

    let query = SmtQuerySpec::new(query_id, "pass3", &ob.check_id, &ir.unit_id, decls, asserts);
    match clean
        .inherit_verified_vacuity(vac, false)?
        .verify_with_solver(&query, dispatcher)
    {
        Ok(verified) => Ok(SingleObOutcome::Proven(
            verified
                .bind_provenance(ob.provenance.clone(), Some(ob.safe_detail.clone()))
                .finalize()
                .into_receipt(),
        )),
        Err(Ok(non_proven)) => {
            let mut extra = ob.extra_meta.clone();
            if let Some(it) = iter_hint {
                extra.insert("iteration".to_string(), json!(it));
            }
            if let Some(tid_x) = non_proven
                .outcome()
                .model
                .get(dag.name(tid_nodes[0]))
                .and_then(|v| v.as_u64())
            {
                extra.insert("tid".to_string(), json!(tid_x));
            }
            if let Some(idx_root) = ob.roots.first() {
                if let Some(idx_v) = non_proven
                    .outcome()
                    .model
                    .get(dag.name(*idx_root))
                    .and_then(|v| v.as_u64())
                {
                    extra.insert("index".to_string(), json!(idx_v));
                }
            }
            let is_viol = matches!(non_proven, NonProvenOutcome::Violation { .. });
            let raw_outcome = non_proven.outcome().clone();
            let cx = if is_viol {
                Some(merge_counterexample_fields(&raw_outcome, extra))
            } else {
                None
            };
            let receipt =
                non_proven.into_receipt(cx, ob.provenance.clone(), Some(ob.detail.clone()));
            if is_viol {
                Ok(SingleObOutcome::Violation(receipt, Box::new(raw_outcome)))
            } else {
                Ok(SingleObOutcome::NonProven(receipt))
            }
        }
        Err(Err(e)) => Err(PassError::Smt(e)),
    }
}

enum SingleObOutcome {
    Proven(ObligationReceipt),
    Violation(ObligationReceipt, Box<SolverOutcome>),
    Opaque(ObligationReceipt),
    NonProven(ObligationReceipt),
}

/// Core single-lane recursive k-Induction solver for Pass 3 (OOB & Domain Hazards).
#[allow(clippy::too_many_arguments)]
fn verify_single_deep_loop_recursive(
    ir: &CoreSsaIr,
    dag: &mut SmtDag,
    pending: &PendingDeepLoop,
    tid_nodes: [NodeId; 3],
    thread_bounds: &[String],
    contract_decls: &[String],
    contract_premises: &[String],
    outer_context_decls: &[String],
    outer_context_asserts: &[String],
    outer_context_roots: &[NodeId],
    vac: &VacuityChecked<Sat>,
    dispatcher: &SolverDispatcher,
    flags: EngineFeatureFlags,
    recursion_depth: u32,
    stats: &mut KInductionReceiptStats,
) -> Result<(KInductionStatus, Vec<ObligationReceipt>), PassError> {
    stats.loops_inspected = stats.loops_inspected.saturating_add(1);
    stats.candidate_deep_loops = stats.candidate_deep_loops.saturating_add(1);

    let Some(func) = find_func(ir, &pending.func_id) else {
        stats.loops_unsupported_fallback = stats.loops_unsupported_fallback.saturating_add(1);
        let ob = ObligationEvidence {
            pass_id: "pass3".into(),
            check_id: "pass3.coverage".into(),
            solver: "k_induction".into(),
            solver_version: env!("CARGO_PKG_VERSION").into(),
            execution_mode: "static_check".into(),
            logic: "N/A".into(),
            query_sha256: None,
            elapsed_ms: 0,
            counterexample: None,
            provenance: vec![],
            detail: Some(format!("loop function '{}' not found", pending.func_id)),
        }
        .unknown();
        return Ok((KInductionStatus::UnsupportedShape, vec![ob]));
    };
    let Some(hdr_blk) = find_block(func, &pending.header_id) else {
        stats.loops_unsupported_fallback = stats.loops_unsupported_fallback.saturating_add(1);
        let ob = ObligationEvidence {
            pass_id: "pass3".into(),
            check_id: "pass3.coverage".into(),
            solver: "k_induction".into(),
            solver_version: env!("CARGO_PKG_VERSION").into(),
            execution_mode: "static_check".into(),
            logic: "N/A".into(),
            query_sha256: None,
            elapsed_ms: 0,
            counterexample: None,
            provenance: vec![],
            detail: Some(format!("loop header '{}' not found", pending.header_id)),
        }
        .unknown();
        return Ok((KInductionStatus::UnsupportedShape, vec![ob]));
    };

    if recursion_depth > MAX_NESTING_RECURSION {
        stats.loops_unsupported_fallback = stats.loops_unsupported_fallback.saturating_add(1);
        let ob = ObligationEvidence {
            pass_id: "pass3".into(),
            check_id: "pass3.coverage".into(),
            solver: "k_induction".into(),
            solver_version: env!("CARGO_PKG_VERSION").into(),
            execution_mode: "static_check".into(),
            logic: "N/A".into(),
            query_sha256: None,
            elapsed_ms: 0,
            counterexample: None,
            provenance: vec![],
            detail: Some(format!(
                "loop '{}' exceeded maximum k-induction nesting depth {}",
                pending.header_id, MAX_NESTING_RECURSION
            )),
        }
        .unknown();
        return Ok((KInductionStatus::UnsupportedShape, vec![ob]));
    }

    let body_refs = body_block_refs(func, &pending.body_blocks);
    let init_edges = to_borrowed_edges_from_func(func, &pending.preheader_edge_reach);

    // Probe step 0 from entry to obtain exact initial header PHI values
    let mut probe_exec = CoreIrSymExec::new_for_subregion(
        ir,
        dag,
        "kind_probe",
        "",
        tid_nodes,
        thread_bounds.to_vec(),
        pending.preheader_vals.clone(),
        pending.preheader_ever_discarded,
        flags.enable_sep_heap,
        flags.enable_barrier_perm,
        true,
        16,
        pending.enclosing_loop_stack.clone(),
    );
    let probe_res = probe_exec.exec_one_loop_step(
        func,
        hdr_blk.id.as_str(),
        pending.merge_block.as_str(),
        &body_refs,
        pending.preheader_reach,
        &init_edges,
        None,
        0,
        true,
    );
    let init_phis = probe_res.hdr_phi_vals;
    let _ = probe_exec;

    let (affine_phis, guard_info, closed_form_eligible) =
        analyze_loop_structure(func, pending, dag, &init_phis);
    let trip_bound_kind = guard_info
        .as_ref()
        .map(|g| g.trip_bound_kind.clone())
        .unwrap_or_else(|| {
            if pending.nesting_depth > 1 {
                "nested_general".to_string()
            } else {
                "general_counted".to_string()
            }
        });

    // Build Houdini candidate invariants and verify them via 1-step symbolic transition
    let houdini_cands = build_houdini_candidates(dag, &affine_phis, guard_info.as_ref());
    let mut sym_probe_state = BTreeMap::new();
    for phi in &hdr_blk.phis {
        let sort = ir_type_to_smt_sort(&phi.ty);
        let name = dag.fresh_name(&format!("kh_{}_{}", pending.header_id, phi.result));
        let n = dag.declare_const(name, sort);
        sym_probe_state.insert(phi.result.clone(), SymVal::Scalar(n));
    }
    let mut h_exec = CoreIrSymExec::new_for_subregion(
        ir,
        dag,
        "kind_houdini",
        "",
        tid_nodes,
        thread_bounds.to_vec(),
        pending.preheader_vals.clone(),
        pending.preheader_ever_discarded,
        flags.enable_sep_heap,
        flags.enable_barrier_perm,
        true,
        16,
        pending.enclosing_loop_stack.clone(),
    );
    let h_step = h_exec.exec_one_loop_step(
        func,
        hdr_blk.id.as_str(),
        pending.merge_block.as_str(),
        &body_refs,
        pending.preheader_reach,
        &BTreeMap::new(),
        Some(&sym_probe_state),
        0,
        true,
    );
    let _ = h_exec;

    let mut base_checks_dispatched = 0u64;
    let mut step_checks_dispatched = 0u64;

    let proven_invs = run_houdini_single_lane(
        ir,
        dag,
        pending,
        &init_phis,
        &sym_probe_state,
        &h_step.next_phi_vals,
        h_step.back_reach,
        tid_nodes,
        thread_bounds,
        contract_decls,
        contract_premises,
        outer_context_decls,
        outer_context_asserts,
        outer_context_roots,
        houdini_cands,
        dispatcher,
        &mut step_checks_dispatched,
    )?;

    // Persistent Base Case stepper across k ∈ [1, 2, 4] (and concrete prefix up to 64 if CTI)
    let mut base_vals = pending.preheader_vals.clone();
    let mut base_ever_disc = pending.preheader_ever_discarded;
    let mut base_reach = pending.preheader_reach;
    let mut base_edges: BTreeMap<(&str, &str), NodeId> = init_edges.clone();
    let mut base_steps_executed = 0usize;
    let mut base_terminated = false;
    let mut base_proven_receipts: Vec<ObligationReceipt> = Vec::new();
    let mut last_step_cti: Option<(StepObligation, SolverOutcome)> = None;
    let mut nested_cti_receipt: Option<ObligationReceipt> = None;
    let mut last_k = 1u32;

    for &k in K_SCHEDULE {
        last_k = k;
        // 1. Advance Base Case up to `k` concrete steps (0..k)
        while base_steps_executed < (k as usize) && !base_terminated {
            let step_idx = base_steps_executed;
            let mut b_exec = CoreIrSymExec::new_for_subregion(
                ir,
                dag,
                "kind_base",
                "",
                tid_nodes,
                thread_bounds.to_vec(),
                base_vals,
                base_ever_disc,
                flags.enable_sep_heap,
                flags.enable_barrier_perm,
                true,
                16,
                pending.enclosing_loop_stack.clone(),
            );
            let step_res = b_exec.exec_one_loop_step(
                func,
                hdr_blk.id.as_str(),
                pending.merge_block.as_str(),
                &body_refs,
                base_reach,
                &base_edges,
                None,
                step_idx,
                true,
            );
            base_vals = b_exec.vals;
            base_ever_disc = b_exec.trace.ever_discarded;
            let step_trace = b_exec.trace;

            if !step_res.step_ok || !step_trace.incomplete_control.is_empty() {
                stats.loops_unsupported_fallback =
                    stats.loops_unsupported_fallback.saturating_add(1);
                let ob = UncheckedObligation::new("pass3", "pass3.coverage", &ir.unit_id)
                    .audit_opaque(&step_trace.incomplete_control)
                    .err()
                    .map(|f| f.into_receipt(vec![]))
                    .unwrap_or_else(|| {
                        ObligationEvidence {
                            pass_id: "pass3".into(),
                            check_id: "pass3.coverage".into(),
                            solver: "k_induction".into(),
                            solver_version: env!("CARGO_PKG_VERSION").into(),
                            execution_mode: "static_check".into(),
                            logic: "N/A".into(),
                            query_sha256: None,
                            elapsed_ms: 0,
                            counterexample: None,
                            provenance: vec![],
                            detail: Some(format!(
                                "loop '{}' step {} could not complete symbolic execution",
                                pending.header_id, step_idx
                            )),
                        }
                        .unknown()
                    });
                stats.decisions.push(KInductionLoopDecision {
                    loop_header: pending.header_id.clone(),
                    nesting_depth: pending.nesting_depth,
                    trip_bound_kind,
                    k_depth: k,
                    status: KInductionStatus::UnsupportedShape,
                    base_checks_dispatched,
                    step_checks_dispatched,
                    proven_obligations: 0,
                    base_violations: 0,
                    cti_unknowns: 0,
                    detail: Some("incomplete_control_inside_loop_step".into()),
                });
                return Ok((KInductionStatus::UnsupportedShape, vec![ob]));
            }

            // Check any nested deep loops encountered in Base step `step_idx`
            for inner in &step_trace.pending_deep_loops {
                let (inner_status, inner_obs) = verify_single_deep_loop_recursive(
                    ir,
                    dag,
                    inner,
                    tid_nodes,
                    thread_bounds,
                    contract_decls,
                    contract_premises,
                    outer_context_decls,
                    outer_context_asserts,
                    outer_context_roots,
                    vac,
                    dispatcher,
                    flags,
                    recursion_depth + 1,
                    stats,
                )?;
                if inner_status == KInductionStatus::BaseViolation {
                    stats.loops_base_violation = stats.loops_base_violation.saturating_add(1);
                    stats.decisions.push(KInductionLoopDecision {
                        loop_header: pending.header_id.clone(),
                        nesting_depth: pending.nesting_depth,
                        trip_bound_kind,
                        k_depth: k,
                        status: KInductionStatus::BaseViolation,
                        base_checks_dispatched,
                        step_checks_dispatched,
                        proven_obligations: 0,
                        base_violations: 1,
                        cti_unknowns: 0,
                        detail: Some(format!(
                            "nested inner loop '{}' violated in base step {step_idx}",
                            inner.header_id
                        )),
                    });
                    return Ok((KInductionStatus::BaseViolation, inner_obs));
                }
                if inner_status != KInductionStatus::ProvenInductive {
                    stats.loops_induction_failed_cti =
                        stats.loops_induction_failed_cti.saturating_add(1);
                    stats.decisions.push(KInductionLoopDecision {
                        loop_header: pending.header_id.clone(),
                        nesting_depth: pending.nesting_depth,
                        trip_bound_kind,
                        k_depth: k,
                        status: inner_status,
                        base_checks_dispatched,
                        step_checks_dispatched,
                        proven_obligations: 0,
                        base_violations: 0,
                        cti_unknowns: 1,
                        detail: Some(format!(
                            "nested inner loop '{}' unresolved in base step {step_idx}",
                            inner.header_id
                        )),
                    });
                    return Ok((inner_status, inner_obs));
                }
                base_proven_receipts.extend(inner_obs);
            }

            let step_obs = extract_step_obligations(ir, dag, &step_trace);
            for (oi, ob) in step_obs.iter().enumerate() {
                let dispatched_before = dispatcher.solve_calls();
                let outcome = evaluate_single_obligation(
                    ir,
                    dag,
                    ob,
                    &format!("p3_kind_base_{}_s{step_idx}_{oi}", pending.header_id),
                    tid_nodes,
                    thread_bounds,
                    contract_decls,
                    contract_premises,
                    outer_context_decls,
                    outer_context_asserts,
                    outer_context_roots,
                    vac,
                    dispatcher,
                    Some(step_idx as u64),
                )?;
                base_checks_dispatched += dispatcher.solve_calls() - dispatched_before;
                match outcome {
                    SingleObOutcome::Proven(r) => {
                        base_proven_receipts.push(r);
                    }
                    SingleObOutcome::Violation(r, _) => {
                        stats.loops_base_violation = stats.loops_base_violation.saturating_add(1);
                        stats.max_k_depth_used = stats.max_k_depth_used.max(k);
                        stats.decisions.push(KInductionLoopDecision {
                            loop_header: pending.header_id.clone(),
                            nesting_depth: pending.nesting_depth,
                            trip_bound_kind,
                            k_depth: k,
                            status: KInductionStatus::BaseViolation,
                            base_checks_dispatched,
                            step_checks_dispatched,
                            proven_obligations: 0,
                            base_violations: 1,
                            cti_unknowns: 0,
                            detail: Some(format!(
                                "concrete entry-reachable violation at iteration {step_idx}"
                            )),
                        });
                        return Ok((KInductionStatus::BaseViolation, vec![r]));
                    }
                    SingleObOutcome::Opaque(r) | SingleObOutcome::NonProven(r) => {
                        stats.loops_induction_failed_cti =
                            stats.loops_induction_failed_cti.saturating_add(1);
                        stats.max_k_depth_used = stats.max_k_depth_used.max(k);
                        stats.decisions.push(KInductionLoopDecision {
                            loop_header: pending.header_id.clone(),
                            nesting_depth: pending.nesting_depth,
                            trip_bound_kind,
                            k_depth: k,
                            status: KInductionStatus::InductionFailed,
                            base_checks_dispatched,
                            step_checks_dispatched,
                            proven_obligations: 0,
                            base_violations: 0,
                            cti_unknowns: 1,
                            detail: Some(format!(
                                "opaque or unresolved obligation in base step {step_idx}"
                            )),
                        });
                        return Ok((KInductionStatus::InductionFailed, vec![r]));
                    }
                }
            }

            base_steps_executed += 1;
            if let Some(br) = step_res.back_reach {
                if is_provably_false_reach(dag, br, tid_nodes, ir.execution_model.local_size) {
                    base_terminated = true;
                } else {
                    base_reach = br;
                    base_edges = step_res.backedges;
                }
            } else {
                base_terminated = true;
            }
        }

        // If the loop already terminated within Base Case `0..k`, no Inductive Step is needed!
        if base_terminated {
            stats.loops_proven_inductive = stats.loops_proven_inductive.saturating_add(1);
            stats.max_k_depth_used = stats.max_k_depth_used.max(k);
            let proven_cnt = base_proven_receipts.len() as u64;
            stats.obligations_upgraded_to_proven = stats
                .obligations_upgraded_to_proven
                .saturating_add(proven_cnt);
            stats.decisions.push(KInductionLoopDecision {
                loop_header: pending.header_id.clone(),
                nesting_depth: pending.nesting_depth,
                trip_bound_kind,
                k_depth: k,
                status: KInductionStatus::ProvenInductive,
                base_checks_dispatched,
                step_checks_dispatched,
                proven_obligations: proven_cnt,
                base_violations: 0,
                cti_unknowns: 0,
                detail: Some("loop terminated within base unrolling window".into()),
            });
            return Ok((KInductionStatus::ProvenInductive, base_proven_receipts));
        }

        // 2. Inductive Step (`k -> k+1`) starting from fresh symbolic header state S_0
        let mut s0_state = BTreeMap::new();
        for phi in &hdr_blk.phis {
            let sort = ir_type_to_smt_sort(&phi.ty);
            let name = dag.fresh_name(&format!("ks{k}_{}_{}", pending.header_id, phi.result));
            let n = dag.declare_const(name, sort);
            s0_state.insert(phi.result.clone(), SymVal::Scalar(n));
        }

        let mut step_extra_asserts = outer_context_asserts.to_vec();
        let mut step_extra_roots = outer_context_roots.to_vec();
        step_extra_roots.push(pending.preheader_reach);
        step_extra_asserts.push(dag.name(pending.preheader_reach).to_string());
        for inv in &proven_invs {
            if let Some(expr) = inv.instantiate(dag, &s0_state, &mut step_extra_roots) {
                step_extra_asserts.push(expr);
            }
        }

        let mut cur_vals = pending.preheader_vals.clone();
        let mut cur_ever_disc = pending.preheader_ever_discarded;
        let mut cur_reach = pending.preheader_reach;
        let mut cur_edges: BTreeMap<(&str, &str), NodeId> = BTreeMap::new();
        let mut final_step_obs: Vec<StepObligation> = Vec::new();
        let mut final_step_nested: Vec<PendingDeepLoop> = Vec::new();
        let mut step_chain_ok = true;

        for step_j in 0..=(k as usize) {
            let mut s_exec = CoreIrSymExec::new_for_subregion(
                ir,
                dag,
                "kind_step",
                "",
                tid_nodes,
                thread_bounds.to_vec(),
                cur_vals,
                cur_ever_disc,
                flags.enable_sep_heap,
                flags.enable_barrier_perm,
                true,
                16,
                pending.enclosing_loop_stack.clone(),
            );
            let phi_override = if step_j == 0 { Some(&s0_state) } else { None };
            let res: LoopStepResult<'_> = s_exec.exec_one_loop_step(
                func,
                hdr_blk.id.as_str(),
                pending.merge_block.as_str(),
                &body_refs,
                cur_reach,
                &cur_edges,
                phi_override,
                step_j,
                true,
            );
            cur_vals = s_exec.vals;
            cur_ever_disc = s_exec.trace.ever_discarded;
            let trace_j = s_exec.trace;

            if !res.step_ok || !trace_j.incomplete_control.is_empty() {
                step_chain_ok = false;
                break;
            }
            let obs_j = extract_step_obligations(ir, dag, &trace_j);
            if step_j < (k as usize) {
                // Inductive hypothesis: assume steps 0..k-1 are safe!
                for ob in &obs_j {
                    if ob.unknown_extent_shared.is_none() {
                        step_extra_roots.extend_from_slice(&ob.roots);
                        step_extra_asserts.push(format!(
                            "(not (and {} {}))",
                            dag.name(ob.reach_node),
                            ob.viol_expr
                        ));
                    }
                }
                if let Some(br) = res.back_reach {
                    cur_reach = br;
                    cur_edges = res.backedges;
                } else {
                    // Unreachable step k: loop exits in <= k steps from any state!
                    final_step_obs.clear();
                    final_step_nested.clear();
                    break;
                }
            } else {
                final_step_obs = obs_j;
                final_step_nested = trace_j.pending_deep_loops;
            }
        }

        if !step_chain_ok {
            break;
        }

        // Check all obligations (and nested deep loops!) in final inductive step `k`
        let mut step_proven_receipts = Vec::new();
        let mut step_all_proven = true;
        let mut step_opaque_receipt: Option<ObligationReceipt> = None;

        for inner in &final_step_nested {
            let mut nested_stats = KInductionReceiptStats::enabled_empty();
            let (inner_status, inner_obs) = verify_single_deep_loop_recursive(
                ir,
                dag,
                inner,
                tid_nodes,
                thread_bounds,
                contract_decls,
                contract_premises,
                outer_context_decls,
                &step_extra_asserts,
                &step_extra_roots,
                vac,
                dispatcher,
                flags,
                recursion_depth + 1,
                &mut nested_stats,
            )?;
            // This inner base starts from a symbolic outer iteration.
            for decision in &mut nested_stats.decisions {
                if decision.status == KInductionStatus::BaseViolation {
                    decision.status = KInductionStatus::InductionFailed;
                    decision.cti_unknowns += decision.base_violations;
                    decision.base_violations = 0;
                }
            }
            nested_stats.loops_induction_failed_cti += nested_stats.loops_base_violation;
            nested_stats.loops_base_violation = 0;
            stats.merge_from(&nested_stats);
            if inner_status == KInductionStatus::ProvenInductive {
                step_proven_receipts.extend(inner_obs);
            } else {
                step_all_proven = false;
                // Record nested failure as CTI candidate (never turn inductive CTI directly into VIOLATION unless base-verified)
                if let Some(first_ob) = inner_obs.first() {
                    if first_ob.verdict() == Verdict::Violation {
                        // A nested loop violated inside symbolic outer step `o_sym`: preserve as CTI
                        // so outer k-schedule can proceed to concrete entry-prefix reachability checks!
                        nested_cti_receipt = Some(ObligationEvidence {
                            pass_id: "pass3".into(),
                            check_id: first_ob.check_id.clone(),
                            solver: first_ob.solver.clone(),
                            solver_version: first_ob.solver_version.clone(),
                            execution_mode: first_ob.execution_mode.clone(),
                            logic: first_ob.logic.clone(),
                            query_sha256: first_ob.query_sha256.clone(),
                            elapsed_ms: first_ob.elapsed_ms,
                            counterexample: None,
                            provenance: first_ob.provenance.clone(),
                            detail: Some(format!(
                                "INDUCTION_FAILED (k={k}, outer={}, inner={}): nested inductive step found CTI",
                                pending.header_id, inner.header_id
                            )),
                        }
                        .unknown());
                    } else {
                        step_opaque_receipt = Some(first_ob.clone());
                    }
                }
                break;
            }
        }

        if step_all_proven {
            for (oi, ob) in final_step_obs.iter().enumerate() {
                let dispatched_before = dispatcher.solve_calls();
                let outcome = evaluate_single_obligation(
                    ir,
                    dag,
                    ob,
                    &format!("p3_kind_step_{}_k{k}_{oi}", pending.header_id),
                    tid_nodes,
                    thread_bounds,
                    contract_decls,
                    contract_premises,
                    outer_context_decls,
                    &step_extra_asserts,
                    &step_extra_roots,
                    vac,
                    dispatcher,
                    None,
                )?;
                step_checks_dispatched += dispatcher.solve_calls() - dispatched_before;
                match outcome {
                    SingleObOutcome::Proven(r) => {
                        step_proven_receipts.push(r);
                    }
                    SingleObOutcome::Violation(_, raw_outcome) => {
                        // CRITICAL: Inductive Step SAT is a CTI, NEVER a direct VIOLATION!
                        step_all_proven = false;
                        last_step_cti = Some((ob.clone(), *raw_outcome));
                        break;
                    }
                    SingleObOutcome::Opaque(r) | SingleObOutcome::NonProven(r) => {
                        step_all_proven = false;
                        step_opaque_receipt = Some(r);
                        break;
                    }
                }
            }
        }

        if step_all_proven {
            // PROVEN BY k-INDUCTION!
            if step_proven_receipts.is_empty() && !base_proven_receipts.is_empty() {
                step_proven_receipts = base_proven_receipts;
            }
            let proven_cnt = step_proven_receipts.len() as u64;
            stats.loops_proven_inductive = stats.loops_proven_inductive.saturating_add(1);
            stats.max_k_depth_used = stats.max_k_depth_used.max(k);
            stats.obligations_upgraded_to_proven = stats
                .obligations_upgraded_to_proven
                .saturating_add(proven_cnt);
            stats.decisions.push(KInductionLoopDecision {
                loop_header: pending.header_id.clone(),
                nesting_depth: pending.nesting_depth,
                trip_bound_kind,
                k_depth: k,
                status: KInductionStatus::ProvenInductive,
                base_checks_dispatched,
                step_checks_dispatched,
                proven_obligations: proven_cnt,
                base_violations: 0,
                cti_unknowns: 0,
                detail: Some(format!(
                    "proven inductive at k={k} with {} Houdini invariant(s)",
                    proven_invs.len()
                )),
            });
            return Ok((KInductionStatus::ProvenInductive, step_proven_receipts));
        }

        // If opaque dependency caused failure (e.g., external LUT), stop immediately fail-closed!
        if let Some(op_r) = step_opaque_receipt {
            if last_step_cti.is_none() && nested_cti_receipt.is_none() {
                stats.loops_induction_failed_cti =
                    stats.loops_induction_failed_cti.saturating_add(1);
                stats.max_k_depth_used = stats.max_k_depth_used.max(k);
                stats.decisions.push(KInductionLoopDecision {
                    loop_header: pending.header_id.clone(),
                    nesting_depth: pending.nesting_depth,
                    trip_bound_kind,
                    k_depth: k,
                    status: KInductionStatus::InductionFailed,
                    base_checks_dispatched,
                    step_checks_dispatched,
                    proven_obligations: 0,
                    base_violations: 0,
                    cti_unknowns: 1,
                    detail: Some("opaque_or_unresolved_in_inductive_step".into()),
                });
                return Ok((KInductionStatus::InductionFailed, vec![op_r]));
            }
        }
    }

    // 3. Inductive Step had CTI even at k_max = 4.
    // Check 100% entry-reachable concrete witnesses BEFORE classifying as INDUCTION_FAILED / UNKNOWN!

    // 3a. Exact closed-form bijective affine progression witness check (catches deep OOB e.g. iter 512)
    if closed_form_eligible {
        if let Some(g) = &guard_info {
            let n_name = dag.fresh_name(&format!("k_cf_n_{}", pending.header_id));
            let n_node = dag.declare_const(n_name, SmtSort::Bv(32));
            let mut cf_state = BTreeMap::new();
            let mut cf_asserts = outer_context_asserts.to_vec();
            let mut cf_roots = outer_context_roots.to_vec();
            cf_roots.push(n_node);
            cf_roots.push(pending.preheader_reach);
            cf_asserts.push(dag.name(pending.preheader_reach).to_string());

            let bound_node = if let Some(bc) = g.bound_const {
                dag.lit_bv(u64::from(bc), 32)
            } else {
                g.bound_node
            };
            cf_roots.push(bound_node);

            let mut no_overflow_ok = true;
            for p in &affine_phis {
                if p.stride == 0 {
                    cf_state.insert(p.phi_id.clone(), SymVal::Scalar(p.init_node));
                    continue;
                }
                let stride_bv = dag.lit_bv(u64::from(p.stride), 32);
                let mul_expr = format!("(bvmul {} {})", dag.name(n_node), dag.name(stride_bv));
                let mul_node = dag.define(
                    "k_cf_mul",
                    SmtSort::Bv(32),
                    mul_expr,
                    vec![n_node, stride_bv],
                );
                let val_expr = format!("(bvadd {} {})", dag.name(p.init_node), dag.name(mul_node));
                let val_node = dag.define(
                    "k_cf_val",
                    SmtSort::Bv(32),
                    val_expr,
                    vec![p.init_node, mul_node],
                );
                cf_state.insert(p.phi_id.clone(), SymVal::Scalar(val_node));
                cf_roots.extend([p.init_node, val_node]);

                // Strictly forbid BV32 wraparound on `(init + n * stride)` for every affine PHI
                let max_n = u32::MAX / p.stride;
                cf_asserts.push(format!("(bvule {} #x{max_n:08x})", dag.name(n_node)));
                cf_asserts.push(format!(
                    "(bvuge {} {})",
                    dag.name(val_node),
                    dag.name(p.init_node)
                ));

                if p.phi_id == g.iv_phi {
                    let guard_cmp = if g.is_strict_ult { "bvult" } else { "bvule" };
                    cf_asserts.push(format!(
                        "({guard_cmp} {} {})",
                        dag.name(val_node),
                        dag.name(bound_node)
                    ));
                }
            }
            if cf_state.len() != hdr_blk.phis.len() {
                no_overflow_ok = false;
            }

            if no_overflow_ok {
                let mut cf_exec = CoreIrSymExec::new_for_subregion(
                    ir,
                    dag,
                    "kind_cf",
                    "",
                    tid_nodes,
                    thread_bounds.to_vec(),
                    pending.preheader_vals.clone(),
                    pending.preheader_ever_discarded,
                    flags.enable_sep_heap,
                    flags.enable_barrier_perm,
                    false,
                    16,
                    pending.enclosing_loop_stack.clone(),
                );
                let cf_res = cf_exec.exec_one_loop_step(
                    func,
                    hdr_blk.id.as_str(),
                    pending.merge_block.as_str(),
                    &body_refs,
                    pending.preheader_reach,
                    &BTreeMap::new(),
                    Some(&cf_state),
                    0,
                    false,
                );
                let cf_trace = cf_exec.trace;
                if cf_res.step_ok && cf_trace.incomplete_control.is_empty() {
                    let cf_obs = extract_step_obligations(ir, dag, &cf_trace);
                    for (oi, ob) in cf_obs.iter().enumerate() {
                        let dispatched_before = dispatcher.solve_calls();
                        let outcome = evaluate_single_obligation(
                            ir,
                            dag,
                            ob,
                            &format!("p3_kind_cf_{}_{oi}", pending.header_id),
                            tid_nodes,
                            thread_bounds,
                            contract_decls,
                            contract_premises,
                            outer_context_decls,
                            &cf_asserts,
                            &cf_roots,
                            vac,
                            dispatcher,
                            None,
                        )?;
                        base_checks_dispatched += dispatcher.solve_calls() - dispatched_before;
                        if let SingleObOutcome::Violation(mut r, raw_out) = outcome {
                            let concrete_iter =
                                raw_out.model.get(dag.name(n_node)).and_then(|v| v.as_u64());
                            let _ = &mut r;
                            let detail_msg = match concrete_iter {
                                Some(it) => format!(
                                    "entry-reachable deep-loop violation at iteration {it}: {}",
                                    ob.detail
                                ),
                                None => {
                                    format!("entry-reachable deep-loop violation: {}", ob.detail)
                                }
                            };
                            stats.loops_base_violation =
                                stats.loops_base_violation.saturating_add(1);
                            stats.max_k_depth_used = stats.max_k_depth_used.max(last_k);
                            stats.decisions.push(KInductionLoopDecision {
                                loop_header: pending.header_id.clone(),
                                nesting_depth: pending.nesting_depth,
                                trip_bound_kind,
                                k_depth: last_k,
                                status: KInductionStatus::BaseViolation,
                                base_checks_dispatched,
                                step_checks_dispatched,
                                proven_obligations: 0,
                                base_violations: 1,
                                cti_unknowns: 0,
                                detail: Some(detail_msg),
                            });
                            return Ok((KInductionStatus::BaseViolation, vec![r]));
                        }
                    }
                }
            }
        }
    }

    // 3b. Concrete entry-anchored prefix check (`steps 4..64`) for non-affine loops with real deep bugs
    while base_steps_executed < CONCRETE_PREFIX_LIMIT && !base_terminated {
        let step_idx = base_steps_executed;
        let mut b_exec = CoreIrSymExec::new_for_subregion(
            ir,
            dag,
            "kind_prefix",
            "",
            tid_nodes,
            thread_bounds.to_vec(),
            base_vals,
            base_ever_disc,
            flags.enable_sep_heap,
            flags.enable_barrier_perm,
            true,
            16,
            pending.enclosing_loop_stack.clone(),
        );
        let step_res = b_exec.exec_one_loop_step(
            func,
            hdr_blk.id.as_str(),
            pending.merge_block.as_str(),
            &body_refs,
            base_reach,
            &base_edges,
            None,
            step_idx,
            true,
        );
        base_vals = b_exec.vals;
        base_ever_disc = b_exec.trace.ever_discarded;
        let step_trace = b_exec.trace;
        if !step_res.step_ok || !step_trace.incomplete_control.is_empty() {
            break;
        }
        // Also verify any nested deep loops at this concrete outer iteration
        for inner in &step_trace.pending_deep_loops {
            let (inner_status, inner_obs) = verify_single_deep_loop_recursive(
                ir,
                dag,
                inner,
                tid_nodes,
                thread_bounds,
                contract_decls,
                contract_premises,
                outer_context_decls,
                outer_context_asserts,
                outer_context_roots,
                vac,
                dispatcher,
                flags,
                recursion_depth + 1,
                stats,
            )?;
            if inner_status == KInductionStatus::BaseViolation {
                stats.loops_base_violation = stats.loops_base_violation.saturating_add(1);
                stats.max_k_depth_used = stats.max_k_depth_used.max(last_k);
                stats.decisions.push(KInductionLoopDecision {
                    loop_header: pending.header_id.clone(),
                    nesting_depth: pending.nesting_depth,
                    trip_bound_kind,
                    k_depth: last_k,
                    status: KInductionStatus::BaseViolation,
                    base_checks_dispatched,
                    step_checks_dispatched,
                    proven_obligations: 0,
                    base_violations: 1,
                    cti_unknowns: 0,
                    detail: Some(format!(
                        "concrete nested inner loop '{}' violated at outer iteration {step_idx}",
                        inner.header_id
                    )),
                });
                return Ok((KInductionStatus::BaseViolation, inner_obs));
            }
        }
        let step_obs = extract_step_obligations(ir, dag, &step_trace);
        for (oi, ob) in step_obs.iter().enumerate() {
            let dispatched_before = dispatcher.solve_calls();
            let outcome = evaluate_single_obligation(
                ir,
                dag,
                ob,
                &format!("p3_kind_pfx_{}_s{step_idx}_{oi}", pending.header_id),
                tid_nodes,
                thread_bounds,
                contract_decls,
                contract_premises,
                outer_context_decls,
                outer_context_asserts,
                outer_context_roots,
                vac,
                dispatcher,
                Some(step_idx as u64),
            )?;
            base_checks_dispatched += dispatcher.solve_calls() - dispatched_before;
            if let SingleObOutcome::Violation(r, _) = outcome {
                stats.loops_base_violation = stats.loops_base_violation.saturating_add(1);
                stats.max_k_depth_used = stats.max_k_depth_used.max(last_k);
                stats.decisions.push(KInductionLoopDecision {
                    loop_header: pending.header_id.clone(),
                    nesting_depth: pending.nesting_depth,
                    trip_bound_kind,
                    k_depth: last_k,
                    status: KInductionStatus::BaseViolation,
                    base_checks_dispatched,
                    step_checks_dispatched,
                    proven_obligations: 0,
                    base_violations: 1,
                    cti_unknowns: 0,
                    detail: Some(format!(
                        "concrete entry-reachable violation found in prefix at iteration {step_idx}"
                    )),
                });
                return Ok((KInductionStatus::BaseViolation, vec![r]));
            }
        }
        base_steps_executed += 1;
        if let Some(br) = step_res.back_reach {
            if is_provably_false_reach(dag, br, tid_nodes, ir.execution_model.local_size) {
                base_terminated = true;
            } else {
                base_reach = br;
                base_edges = step_res.backedges;
            }
        } else {
            base_terminated = true;
        }
    }

    // 4. Strictly classify unreachable / unproved CTI as INDUCTION_FAILED -> Verdict::Unknown (NEVER VIOLATION!)
    let unknown_receipt = if let Some((cti_ob, cti_out)) = last_step_cti {
        cti_to_unknown_receipt(
            "pass3",
            &cti_ob.check_id,
            &cti_out,
            cti_ob.provenance,
            last_k,
            &pending.header_id,
        )
    } else if let Some(nested_unk) = nested_cti_receipt {
        nested_unk
    } else {
        ObligationEvidence {
            pass_id: "pass3".into(),
            check_id: "pass3.k_induction".into(),
            solver: "k_induction".into(),
            solver_version: env!("CARGO_PKG_VERSION").into(),
            execution_mode: "static_check".into(),
            logic: "N/A".into(),
            query_sha256: None,
            elapsed_ms: 0,
            counterexample: None,
            provenance: vec![],
            detail: Some(format!(
                "INDUCTION_FAILED (k={last_k}, loop={}): could not prove loop safety inductively; preserved as UNKNOWN",
                pending.header_id
            )),
        }
        .unknown()
    };

    stats.loops_induction_failed_cti = stats.loops_induction_failed_cti.saturating_add(1);
    stats.max_k_depth_used = stats.max_k_depth_used.max(last_k);
    stats.decisions.push(KInductionLoopDecision {
        loop_header: pending.header_id.clone(),
        nesting_depth: pending.nesting_depth,
        trip_bound_kind,
        k_depth: last_k,
        status: KInductionStatus::InductionFailed,
        base_checks_dispatched,
        step_checks_dispatched,
        proven_obligations: 0,
        base_violations: 0,
        cti_unknowns: 1,
        detail: Some(format!(
            "INDUCTION_FAILED at k={last_k}: inductive CTI not entry-reachable; strictly preserved as UNKNOWN"
        )),
    });
    Ok((KInductionStatus::InductionFailed, vec![unknown_receipt]))
}

/// Public k-induction entry point for Pass 3 single-lane deep loops (OOB & Domain Hazards).
#[allow(clippy::too_many_arguments)]
pub fn verify_pending_deep_loops_single_lane(
    ir: &CoreSsaIr,
    dag: &mut SmtDag,
    trace: &ExecTrace,
    contract_decls: &[String],
    contract_premises: &[String],
    vac: &VacuityChecked<Sat>,
    dispatcher: &SolverDispatcher,
    flags: EngineFeatureFlags,
) -> Result<KInductionSingleLaneOutput, PassError> {
    let mut stats = KInductionReceiptStats::enabled_empty();
    let mut obligations = Vec::new();
    for pending in &trace.pending_deep_loops {
        let (_status, obs) = verify_single_deep_loop_recursive(
            ir,
            dag,
            pending,
            trace.tid_nodes,
            &trace.thread_bounds_assertions,
            contract_decls,
            contract_premises,
            &[],
            &[],
            &[],
            vac,
            dispatcher,
            flags,
            0,
            &mut stats,
        )?;
        obligations.extend(obs);
    }
    Ok(KInductionSingleLaneOutput { obligations, stats })
}

// ---------------------------------------------------------------------------
// Two-Lane k-Induction (Pass 2 Uniformity + Pass 3B Races with fractional permissions)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_houdini_two_lane_uniform_phis(
    ir: &CoreSsaIr,
    dag: &SmtDag,
    hdr_blk: &IrBlock,
    pending_a: &PendingDeepLoop,
    pending_b: &PendingDeepLoop,
    init_a: &BTreeMap<String, SymVal>,
    init_b: &BTreeMap<String, SymVal>,
    sym_a: &BTreeMap<String, SymVal>,
    sym_b: &BTreeMap<String, SymVal>,
    next_a: &BTreeMap<String, SymVal>,
    next_b: &BTreeMap<String, SymVal>,
    back_a: Option<NodeId>,
    back_b: Option<NodeId>,
    tid_a: [NodeId; 3],
    tid_b: [NodeId; 3],
    bounds_a: &[String],
    bounds_b: &[String],
    pair_decls: &[String],
    pair_conditions: &[String],
    dispatcher: &SolverDispatcher,
    queries_counter: &mut u64,
) -> Result<Vec<String>, PassError> {
    let (Some(ba), Some(bb)) = (back_a, back_b) else {
        return Ok(Vec::new());
    };
    let mut thread_bounds = bounds_a.to_vec();
    thread_bounds.extend(bounds_b.iter().cloned());

    // Candidate set: all scalar header PHIs `phi_a == phi_b`
    let mut active: Vec<String> = hdr_blk.phis.iter().map(|p| p.result.clone()).collect();

    // Base check: preheader_a ∧ preheader_b => init_a[p] == init_b[p]
    let mut base_kept = Vec::new();
    for (ci, pid) in active.into_iter().enumerate() {
        let (Some(na), Some(nb)) = (
            init_a.get(&pid).and_then(SymVal::as_scalar),
            init_b.get(&pid).and_then(SymVal::as_scalar),
        ) else {
            continue;
        };
        let mut roots = vec![pending_a.preheader_reach, pending_b.preheader_reach, na, nb];
        roots.extend(tid_a);
        roots.extend(tid_b);
        let asserts = vec![
            dag.name(pending_a.preheader_reach).to_string(),
            dag.name(pending_b.preheader_reach).to_string(),
            format!("(distinct {} {})", dag.name(na), dag.name(nb)),
        ];
        if check_smt_unsat(
            dag,
            &ir.unit_id,
            "pass2",
            &format!("p2_kind_unif_base_{}_{ci}", pending_a.header_id),
            &roots,
            pair_decls,
            &asserts,
            &thread_bounds,
            pair_conditions,
            dispatcher,
            queries_counter,
        )? {
            base_kept.push(pid);
        }
    }
    active = base_kept;

    // Greatest-fixpoint preservation
    let mut round = 0usize;
    while !active.is_empty() {
        round += 1;
        let mut kept = Vec::new();
        let mut dropped = false;
        let mut inv_roots = vec![pending_a.preheader_reach, pending_b.preheader_reach, ba, bb];
        inv_roots.extend(tid_a);
        inv_roots.extend(tid_b);
        let mut inv_eqs = Vec::new();
        for pid in &active {
            if let (Some(sa), Some(sb)) = (
                sym_a.get(pid).and_then(SymVal::as_scalar),
                sym_b.get(pid).and_then(SymVal::as_scalar),
            ) {
                inv_roots.extend([sa, sb]);
                inv_eqs.push(format!("(= {} {})", dag.name(sa), dag.name(sb)));
            }
        }
        for (ci, pid) in active.iter().enumerate() {
            let (Some(na), Some(nb)) = (
                next_a.get(pid).and_then(SymVal::as_scalar),
                next_b.get(pid).and_then(SymVal::as_scalar),
            ) else {
                dropped = true;
                continue;
            };
            let mut roots = inv_roots.clone();
            roots.extend([na, nb]);
            let mut asserts = vec![
                dag.name(pending_a.preheader_reach).to_string(),
                dag.name(pending_b.preheader_reach).to_string(),
                dag.name(ba).to_string(),
                dag.name(bb).to_string(),
            ];
            asserts.extend(inv_eqs.iter().cloned());
            asserts.push(format!("(distinct {} {})", dag.name(na), dag.name(nb)));
            if check_smt_unsat(
                dag,
                &ir.unit_id,
                "pass2",
                &format!("p2_kind_unif_step_{}_r{round}_{ci}", pending_a.header_id),
                &roots,
                pair_decls,
                &asserts,
                &thread_bounds,
                pair_conditions,
                dispatcher,
                queries_counter,
            )? {
                kept.push(pid.clone());
            } else {
                dropped = true;
            }
        }
        active = kept;
        if !dropped {
            break;
        }
    }
    Ok(active)
}

/// k-induction for Pass 2 Uniformity on deep loops (barriers, derivatives, implicit LOD, wave ops).
#[allow(clippy::too_many_arguments)]
pub fn verify_pending_deep_loops_uniformity(
    ir: &CoreSsaIr,
    dag: &mut SmtDag,
    trace_a: &ExecTrace,
    trace_b: &ExecTrace,
    pair_decls: &[String],
    pair_conditions: &[String],
    vac: &VacuityChecked<Sat>,
    dispatcher: &SolverDispatcher,
    flags: EngineFeatureFlags,
) -> Result<KInductionSingleLaneOutput, PassError> {
    let mut stats = KInductionReceiptStats::enabled_empty();
    let mut obligations = Vec::new();
    let pair_count = trace_a
        .pending_deep_loops
        .len()
        .min(trace_b.pending_deep_loops.len());
    let [ax, ay, az] = trace_a.tid_nodes;
    let [bx, by, bz] = trace_b.tid_nodes;
    let diff_tid = format!(
        "(or (distinct {} {}) (distinct {} {}) (distinct {} {}))",
        dag.name(ax),
        dag.name(bx),
        dag.name(ay),
        dag.name(by),
        dag.name(az),
        dag.name(bz)
    );

    for li in 0..pair_count {
        stats.loops_inspected = stats.loops_inspected.saturating_add(1);
        stats.candidate_deep_loops = stats.candidate_deep_loops.saturating_add(1);
        let pending_a = &trace_a.pending_deep_loops[li];
        let pending_b = &trace_b.pending_deep_loops[li];
        let Some(func) = find_func(ir, &pending_a.func_id) else {
            continue;
        };
        let Some(hdr_blk) = find_block(func, &pending_a.header_id) else {
            continue;
        };
        let body_refs = body_block_refs(func, &pending_a.body_blocks);
        let init_edges_a = to_borrowed_edges_from_func(func, &pending_a.preheader_edge_reach);
        let init_edges_b = to_borrowed_edges_from_func(func, &pending_b.preheader_edge_reach);

        // Probe initial PHIs & symbolic 1-step transition for 2-lane Houdini
        let mut pa_exec = CoreIrSymExec::new_for_subregion(
            ir,
            dag,
            "p2_probe_a",
            "a",
            trace_a.tid_nodes,
            trace_a.thread_bounds_assertions.clone(),
            pending_a.preheader_vals.clone(),
            pending_a.preheader_ever_discarded,
            flags.enable_sep_heap,
            flags.enable_barrier_perm,
            true,
            16,
            pending_a.enclosing_loop_stack.clone(),
        );
        let probe_a = pa_exec.exec_one_loop_step(
            func,
            hdr_blk.id.as_str(),
            pending_a.merge_block.as_str(),
            &body_refs,
            pending_a.preheader_reach,
            &init_edges_a,
            None,
            0,
            true,
        );
        let _ = pa_exec;

        let mut pb_exec = CoreIrSymExec::new_for_subregion(
            ir,
            dag,
            "p2_probe_b",
            "b",
            trace_b.tid_nodes,
            trace_b.thread_bounds_assertions.clone(),
            pending_b.preheader_vals.clone(),
            pending_b.preheader_ever_discarded,
            flags.enable_sep_heap,
            flags.enable_barrier_perm,
            true,
            16,
            pending_b.enclosing_loop_stack.clone(),
        );
        let probe_b = pb_exec.exec_one_loop_step(
            func,
            hdr_blk.id.as_str(),
            pending_b.merge_block.as_str(),
            &body_refs,
            pending_b.preheader_reach,
            &init_edges_b,
            None,
            0,
            true,
        );
        let _ = pb_exec;

        let mut sym_a = BTreeMap::new();
        let mut sym_b = BTreeMap::new();
        for phi in &hdr_blk.phis {
            let sort = ir_type_to_smt_sort(&phi.ty);
            let na = dag.fresh_name(&format!("p2ka_{}_{}", pending_a.header_id, phi.result));
            let nb = dag.fresh_name(&format!("p2kb_{}_{}", pending_b.header_id, phi.result));
            let ida = dag.declare_const(na, sort);
            let idb = dag.declare_const(nb, sort);
            sym_a.insert(phi.result.clone(), SymVal::Scalar(ida));
            sym_b.insert(phi.result.clone(), SymVal::Scalar(idb));
        }

        let mut ha_exec = CoreIrSymExec::new_for_subregion(
            ir,
            dag,
            "p2_ha",
            "a",
            trace_a.tid_nodes,
            trace_a.thread_bounds_assertions.clone(),
            pending_a.preheader_vals.clone(),
            pending_a.preheader_ever_discarded,
            flags.enable_sep_heap,
            flags.enable_barrier_perm,
            true,
            16,
            pending_a.enclosing_loop_stack.clone(),
        );
        let h_res_a = ha_exec.exec_one_loop_step(
            func,
            hdr_blk.id.as_str(),
            pending_a.merge_block.as_str(),
            &body_refs,
            pending_a.preheader_reach,
            &BTreeMap::new(),
            Some(&sym_a),
            0,
            true,
        );
        let step_tr_a = ha_exec.trace;

        let mut hb_exec = CoreIrSymExec::new_for_subregion(
            ir,
            dag,
            "p2_hb",
            "b",
            trace_b.tid_nodes,
            trace_b.thread_bounds_assertions.clone(),
            pending_b.preheader_vals.clone(),
            pending_b.preheader_ever_discarded,
            flags.enable_sep_heap,
            flags.enable_barrier_perm,
            true,
            16,
            pending_b.enclosing_loop_stack.clone(),
        );
        let h_res_b = hb_exec.exec_one_loop_step(
            func,
            hdr_blk.id.as_str(),
            pending_b.merge_block.as_str(),
            &body_refs,
            pending_b.preheader_reach,
            &BTreeMap::new(),
            Some(&sym_b),
            0,
            true,
        );
        let step_tr_b = hb_exec.trace;

        let mut base_checks = 0u64;
        let mut step_checks = 0u64;

        let uniform_phis = run_houdini_two_lane_uniform_phis(
            ir,
            dag,
            hdr_blk,
            pending_a,
            pending_b,
            &probe_a.hdr_phi_vals,
            &probe_b.hdr_phi_vals,
            &sym_a,
            &sym_b,
            &h_res_a.next_phi_vals,
            &h_res_b.next_phi_vals,
            h_res_a.back_reach,
            h_res_b.back_reach,
            trace_a.tid_nodes,
            trace_b.tid_nodes,
            &trace_a.thread_bounds_assertions,
            &trace_b.thread_bounds_assertions,
            pair_decls,
            pair_conditions,
            dispatcher,
            &mut step_checks,
        )?;

        let site_count = step_tr_a
            .uniformity_sites
            .len()
            .min(step_tr_b.uniformity_sites.len());
        if site_count == 0 {
            stats.loops_proven_inductive = stats.loops_proven_inductive.saturating_add(1);
            stats.decisions.push(KInductionLoopDecision {
                loop_header: pending_a.header_id.clone(),
                nesting_depth: pending_a.nesting_depth,
                trip_bound_kind: "uniformity_no_sites".into(),
                k_depth: 1,
                status: KInductionStatus::ProvenInductive,
                base_checks_dispatched: 0,
                step_checks_dispatched: step_checks,
                proven_obligations: 0,
                base_violations: 0,
                cti_unknowns: 0,
                detail: Some("no uniformity-sensitive sites inside deep loop".into()),
            });
            continue;
        }

        if let (Some(ba), Some(bb)) = (h_res_a.back_reach, h_res_b.back_reach) {
            let mut roots = vec![pending_a.preheader_reach, pending_b.preheader_reach, ba, bb];
            roots.extend(trace_a.tid_nodes);
            roots.extend(trace_b.tid_nodes);
            let mut conditions = Vec::new();
            for id in &uniform_phis {
                if let (Some(a), Some(b)) = (
                    sym_a.get(id).and_then(SymVal::as_scalar),
                    sym_b.get(id).and_then(SymVal::as_scalar),
                ) {
                    roots.extend([a, b]);
                    conditions.push(format!("(= {} {})", dag.name(a), dag.name(b)));
                }
            }
            conditions.push(format!("(distinct {} {})", dag.name(ba), dag.name(bb)));
            let skew = if conditions.len() == 1 {
                conditions.remove(0)
            } else {
                format!("(and {})", conditions.join(" "))
            };
            let violation = format!(
                "(or (distinct {} {}) {skew})",
                dag.name(pending_a.preheader_reach),
                dag.name(pending_b.preheader_reach)
            );
            let mut bounds = trace_a.thread_bounds_assertions.clone();
            bounds.extend_from_slice(&trace_b.thread_bounds_assertions);
            if !check_smt_unsat(
                dag,
                &ir.unit_id,
                "pass2",
                &format!("p2_kind_round_{}", pending_a.header_id),
                &roots,
                pair_decls,
                &[violation],
                &bounds,
                pair_conditions,
                dispatcher,
                &mut step_checks,
            )? {
                stats.loops_induction_failed_cti += 1;
                obligations.push(
                    ObligationEvidence {
                        pass_id: "pass2".into(),
                        check_id: "pass2.coverage".into(),
                        solver: "k_induction".into(),
                        solver_version: "s2".into(),
                        execution_mode: "static_check".into(),
                        logic: "N/A".into(),
                        query_sha256: None,
                        elapsed_ms: 0,
                        counterexample: None,
                        provenance: vec![],
                        detail: Some(
                            "lane entry or loop backedge equivalence not established".into(),
                        ),
                    }
                    .unknown(),
                );
                continue;
            }
        }
        // Base check (step 0) + Inductive Step (k=1 with uniform_phis) for each uniformity site
        let mut all_proven = true;
        let mut found_violation = false;
        let mut loop_obs = Vec::new();
        let mut cti_unknowns = 0u64;

        // First execute Base step 0 cleanly to check concrete uniformity
        let mut ba_exec = CoreIrSymExec::new_for_subregion(
            ir,
            dag,
            "p2_base_a",
            "a",
            trace_a.tid_nodes,
            trace_a.thread_bounds_assertions.clone(),
            pending_a.preheader_vals.clone(),
            pending_a.preheader_ever_discarded,
            flags.enable_sep_heap,
            flags.enable_barrier_perm,
            true,
            16,
            pending_a.enclosing_loop_stack.clone(),
        );
        let _ = ba_exec.exec_one_loop_step(
            func,
            hdr_blk.id.as_str(),
            pending_a.merge_block.as_str(),
            &body_refs,
            pending_a.preheader_reach,
            &init_edges_a,
            None,
            0,
            true,
        );
        let base_tr_a = ba_exec.trace;

        let mut bb_exec = CoreIrSymExec::new_for_subregion(
            ir,
            dag,
            "p2_base_b",
            "b",
            trace_b.tid_nodes,
            trace_b.thread_bounds_assertions.clone(),
            pending_b.preheader_vals.clone(),
            pending_b.preheader_ever_discarded,
            flags.enable_sep_heap,
            flags.enable_barrier_perm,
            true,
            16,
            pending_b.enclosing_loop_stack.clone(),
        );
        let _ = bb_exec.exec_one_loop_step(
            func,
            hdr_blk.id.as_str(),
            pending_b.merge_block.as_str(),
            &body_refs,
            pending_b.preheader_reach,
            &init_edges_b,
            None,
            0,
            true,
        );
        let base_tr_b = bb_exec.trace;

        let base_site_count = base_tr_a
            .uniformity_sites
            .len()
            .min(base_tr_b.uniformity_sites.len());
        for si in 0..base_site_count {
            let sa = &base_tr_a.uniformity_sites[si];
            let sb = &base_tr_b.uniformity_sites[si];
            let check_id = match sa.kind {
                UniformitySiteKind::ControlBarrierWorkgroup
                | UniformitySiteKind::ControlBarrierSubgroup => "pass2.barrier_uniformity",
                UniformitySiteKind::Derivative => "pass2.derivative_uniformity",
                UniformitySiteKind::ImplicitLod => "pass2.implicit_lod_uniformity",
                UniformitySiteKind::WaveOp => "pass2.wave_uniformity",
                UniformitySiteKind::Bindless(_) => "pass2.bindless.uniform_index",
            };
            let mut roots = vec![sa.active_after_discard, sb.active_after_discard];
            if ir.execution_model.stage == ShaderStage::Cs {
                roots.extend(trace_a.tid_nodes);
                roots.extend(trace_b.tid_nodes);
            }
            let sliced = dag.collect_slice(&roots);
            let clean = match UncheckedObligation::new("pass2", check_id, &ir.unit_id)
                .audit_opaque(&sliced.opaque_refs)
            {
                Ok(c) => c,
                Err(fail) => {
                    all_proven = false;
                    cti_unknowns += 1;
                    loop_obs.push(fail.into_receipt(sa.provenance.clone()));
                    continue;
                }
            };
            let mut decls = sliced.declarations;
            crate::pass4_equiv::merge_decls(&mut decls, pair_decls);
            let mut asserts = sliced.assertions;
            asserts.extend(dag.relevant_extra_assertions(&decls));
            asserts.extend(pair_conditions.iter().cloned());
            if ir.execution_model.stage == ShaderStage::Cs {
                asserts.extend(trace_a.thread_bounds_assertions.clone());
                asserts.extend(trace_b.thread_bounds_assertions.clone());
                asserts.push(diff_tid.clone());
            }
            asserts.push(format!(
                "(distinct {} {})",
                dag.name(sa.active_after_discard),
                dag.name(sb.active_after_discard)
            ));
            let q = SmtQuerySpec::new(
                format!("p2_kind_base_{}_{si}", pending_a.header_id),
                "pass2",
                check_id,
                &ir.unit_id,
                decls,
                asserts,
            );
            base_checks += 1;
            match clean
                .inherit_verified_vacuity(vac, false)?
                .verify_with_solver(&q, dispatcher)
            {
                Ok(_) => {}
                Err(Ok(non_proven)) => {
                    let is_v = matches!(non_proven, NonProvenOutcome::Violation { .. });
                    let mut extra = BTreeMap::new();
                    extra.insert("site_detail".to_string(), json!(sa.detail));
                    extra.insert("iteration".to_string(), json!(0));
                    let cx = if is_v {
                        Some(merge_counterexample_fields(non_proven.outcome(), extra))
                    } else {
                        None
                    };
                    loop_obs.push(non_proven.into_receipt(
                        cx,
                        sa.provenance.clone(),
                        Some(format!(
                            "non-uniform execution in deep loop step 0 at {}",
                            sa.detail
                        )),
                    ));
                    all_proven = false;
                    if is_v {
                        found_violation = true;
                        break;
                    }
                    cti_unknowns += 1;
                }
                Err(Err(e)) => return Err(PassError::Smt(e)),
            }
        }

        if !found_violation && all_proven {
            for si in 0..site_count {
                let sa = &step_tr_a.uniformity_sites[si];
                let sb = &step_tr_b.uniformity_sites[si];
                let check_id = match sa.kind {
                    UniformitySiteKind::ControlBarrierWorkgroup
                    | UniformitySiteKind::ControlBarrierSubgroup => "pass2.barrier_uniformity",
                    UniformitySiteKind::Derivative => "pass2.derivative_uniformity",
                    UniformitySiteKind::ImplicitLod => "pass2.implicit_lod_uniformity",
                    UniformitySiteKind::WaveOp => "pass2.wave_uniformity",
                    UniformitySiteKind::Bindless(_) => "pass2.bindless.uniform_index",
                };
                let mut roots = vec![
                    sa.active_after_discard,
                    sb.active_after_discard,
                    pending_a.preheader_reach,
                    pending_b.preheader_reach,
                ];
                let mut unif_eqs = Vec::new();
                for pid in &uniform_phis {
                    if let (Some(na), Some(nb)) = (
                        sym_a.get(pid).and_then(SymVal::as_scalar),
                        sym_b.get(pid).and_then(SymVal::as_scalar),
                    ) {
                        roots.extend([na, nb]);
                        unif_eqs.push(format!("(= {} {})", dag.name(na), dag.name(nb)));
                    }
                }
                if ir.execution_model.stage == ShaderStage::Cs {
                    roots.extend(trace_a.tid_nodes);
                    roots.extend(trace_b.tid_nodes);
                }
                let sliced = dag.collect_slice(&roots);
                let clean = match UncheckedObligation::new("pass2", check_id, &ir.unit_id)
                    .audit_opaque(&sliced.opaque_refs)
                {
                    Ok(c) => c,
                    Err(fail) => {
                        all_proven = false;
                        cti_unknowns += 1;
                        loop_obs.push(fail.into_receipt(sa.provenance.clone()));
                        continue;
                    }
                };
                let mut decls = sliced.declarations;
                crate::pass4_equiv::merge_decls(&mut decls, pair_decls);
                let mut asserts = sliced.assertions;
                asserts.extend(dag.relevant_extra_assertions(&decls));
                asserts.extend(pair_conditions.iter().cloned());
                asserts.push(dag.name(pending_a.preheader_reach).to_string());
                asserts.push(dag.name(pending_b.preheader_reach).to_string());
                asserts.extend(unif_eqs);
                if ir.execution_model.stage == ShaderStage::Cs {
                    asserts.extend(trace_a.thread_bounds_assertions.clone());
                    asserts.extend(trace_b.thread_bounds_assertions.clone());
                    asserts.push(diff_tid.clone());
                }
                asserts.push(format!(
                    "(distinct {} {})",
                    dag.name(sa.active_after_discard),
                    dag.name(sb.active_after_discard)
                ));
                let q = SmtQuerySpec::new(
                    format!("p2_kind_step_{}_{si}", pending_a.header_id),
                    "pass2",
                    check_id,
                    &ir.unit_id,
                    decls,
                    asserts,
                );
                step_checks += 1;
                match clean
                    .inherit_verified_vacuity(vac, false)?
                    .verify_with_solver(&q, dispatcher)
                {
                    Ok(verified) => {
                        loop_obs.push(
                            verified
                                .bind_provenance(
                                    sa.provenance.clone(),
                                    Some(format!("{} [k-induction]", sa.detail)),
                                )
                                .finalize()
                                .into_receipt(),
                        );
                    }
                    Err(Ok(non_proven)) => {
                        // Inductive Step CTI -> UNKNOWN (NEVER VIOLATION)
                        all_proven = false;
                        cti_unknowns += 1;
                        loop_obs.push(cti_to_unknown_receipt(
                            "pass2",
                            check_id,
                            non_proven.outcome(),
                            sa.provenance.clone(),
                            1,
                            &pending_a.header_id,
                        ));
                    }
                    Err(Err(e)) => return Err(PassError::Smt(e)),
                }
            }
        }

        let status = if found_violation {
            stats.loops_base_violation = stats.loops_base_violation.saturating_add(1);
            KInductionStatus::BaseViolation
        } else if all_proven {
            stats.loops_proven_inductive = stats.loops_proven_inductive.saturating_add(1);
            KInductionStatus::ProvenInductive
        } else {
            stats.loops_induction_failed_cti = stats.loops_induction_failed_cti.saturating_add(1);
            KInductionStatus::InductionFailed
        };
        stats.max_k_depth_used = stats.max_k_depth_used.max(1);
        if status == KInductionStatus::ProvenInductive {
            stats.obligations_upgraded_to_proven = stats
                .obligations_upgraded_to_proven
                .saturating_add(loop_obs.len() as u64);
        }
        stats.decisions.push(KInductionLoopDecision {
            loop_header: pending_a.header_id.clone(),
            nesting_depth: pending_a.nesting_depth,
            trip_bound_kind: "uniformity_2lane".into(),
            k_depth: 1,
            status,
            base_checks_dispatched: base_checks,
            step_checks_dispatched: step_checks,
            proven_obligations: if status == KInductionStatus::ProvenInductive {
                loop_obs.len() as u64
            } else {
                0
            },
            base_violations: if found_violation { 1 } else { 0 },
            cti_unknowns,
            detail: Some(format!(
                "2-lane uniformity k-induction with {} uniform PHI invariant(s)",
                uniform_phis.len()
            )),
        });
        obligations.extend(loop_obs);
    }

    Ok(KInductionSingleLaneOutput { obligations, stats })
}

/// k-induction for Pass 3B Workgroup Shared-Memory Data Races on deep loops with fractional permissions.
///
/// Executes 2 consecutive symbolic iterations (`s` followed by `s + 1`) so cross-iteration
/// loop-carried shared-memory races are soundly detected unless separated by a proven barrier.
/// When `flags.enable_barrier_perm` is also enabled, delegates the inductive step's 2-iteration
/// trace directly to the barrier permission checker (`run_c2_barrier_permission_pass`) for fractional permission proof!
#[allow(clippy::too_many_arguments)]
pub fn verify_pending_deep_loops_races(
    ir: &CoreSsaIr,
    dag2: &mut SmtDag,
    tr_a: &ExecTrace,
    tr_b: &ExecTrace,
    contract: Option<&DomainContract>,
    barrier_contract: Option<&BarrierContractSet>,
    pair_decls: &[String],
    pair_conditions: &[String],
    vac: &VacuityChecked<Sat>,
    dispatcher: &SolverDispatcher,
    flags: EngineFeatureFlags,
) -> Result<KInductionTwoLaneOutput, PassError> {
    let mut stats = KInductionReceiptStats::enabled_empty();
    let mut barrier_perm_stats = if flags.enable_barrier_perm {
        BarrierPermReceiptStats::enabled_empty()
    } else {
        BarrierPermReceiptStats::disabled()
    };
    let mut obligations = Vec::new();
    let mut sym_decisions = Vec::new();
    let mut coalesced_duplicate_sites = 0u64;

    let pair_count = tr_a
        .pending_deep_loops
        .len()
        .min(tr_b.pending_deep_loops.len());
    let [ax, ay, az] = tr_a.tid_nodes;
    let [bx, by, bz] = tr_b.tid_nodes;
    let diff_tid = format!(
        "(or (distinct {} {}) (distinct {} {}) (distinct {} {}))",
        dag2.name(ax),
        dag2.name(bx),
        dag2.name(ay),
        dag2.name(by),
        dag2.name(az),
        dag2.name(bz)
    );

    for li in 0..pair_count {
        stats.loops_inspected = stats.loops_inspected.saturating_add(1);
        stats.candidate_deep_loops = stats.candidate_deep_loops.saturating_add(1);
        let pending_a = &tr_a.pending_deep_loops[li];
        let pending_b = &tr_b.pending_deep_loops[li];
        let Some(func) = find_func(ir, &pending_a.func_id) else {
            continue;
        };
        let Some(hdr_blk) = find_block(func, &pending_a.header_id) else {
            continue;
        };
        let body_refs = body_block_refs(func, &pending_a.body_blocks);
        let init_edges_a = to_borrowed_edges_from_func(func, &pending_a.preheader_edge_reach);
        let init_edges_b = to_borrowed_edges_from_func(func, &pending_b.preheader_edge_reach);

        // Execute 2 concrete Base iterations (steps 0 and 1) into one continuous trace per lane
        let mut ba_exec = CoreIrSymExec::new_for_subregion(
            ir,
            dag2,
            "p3r_base_a",
            "a",
            tr_a.tid_nodes,
            tr_a.thread_bounds_assertions.clone(),
            pending_a.preheader_vals.clone(),
            pending_a.preheader_ever_discarded,
            flags.enable_sep_heap,
            true,
            true,
            16,
            pending_a.enclosing_loop_stack.clone(),
        );
        let b0_a = ba_exec.exec_one_loop_step(
            func,
            hdr_blk.id.as_str(),
            pending_a.merge_block.as_str(),
            &body_refs,
            pending_a.preheader_reach,
            &init_edges_a,
            None,
            0,
            true,
        );
        if let Some(br) = b0_a.back_reach {
            if !is_provably_false_reach(
                ba_exec.dag,
                br,
                tr_a.tid_nodes,
                ir.execution_model.local_size,
            ) {
                let _ = ba_exec.exec_one_loop_step(
                    func,
                    hdr_blk.id.as_str(),
                    pending_a.merge_block.as_str(),
                    &body_refs,
                    br,
                    &b0_a.backedges,
                    None,
                    1,
                    true,
                );
            }
        }
        let base_tr_a = ba_exec.trace;

        let mut bb_exec = CoreIrSymExec::new_for_subregion(
            ir,
            dag2,
            "p3r_base_b",
            "b",
            tr_b.tid_nodes,
            tr_b.thread_bounds_assertions.clone(),
            pending_b.preheader_vals.clone(),
            pending_b.preheader_ever_discarded,
            flags.enable_sep_heap,
            true,
            true,
            16,
            pending_b.enclosing_loop_stack.clone(),
        );
        let b0_b = bb_exec.exec_one_loop_step(
            func,
            hdr_blk.id.as_str(),
            pending_b.merge_block.as_str(),
            &body_refs,
            pending_b.preheader_reach,
            &init_edges_b,
            None,
            0,
            true,
        );
        if let Some(br) = b0_b.back_reach {
            if !is_provably_false_reach(
                bb_exec.dag,
                br,
                tr_b.tid_nodes,
                ir.execution_model.local_size,
            ) {
                let _ = bb_exec.exec_one_loop_step(
                    func,
                    hdr_blk.id.as_str(),
                    pending_b.merge_block.as_str(),
                    &body_refs,
                    br,
                    &b0_b.backedges,
                    None,
                    1,
                    true,
                );
            }
        }
        let base_tr_b = bb_exec.trace;

        if base_tr_a.shared_accesses.is_empty() {
            continue;
        }

        // Execute 2 consecutive symbolic Inductive Step iterations (`S_0` -> `S_1`) per lane
        let mut sym_a = BTreeMap::new();
        let mut sym_b = BTreeMap::new();
        for phi in &hdr_blk.phis {
            let sort = ir_type_to_smt_sort(&phi.ty);
            let na = dag2.fresh_name(&format!("p3rka_{}_{}", pending_a.header_id, phi.result));
            let nb = dag2.fresh_name(&format!("p3rkb_{}_{}", pending_b.header_id, phi.result));
            let ida = dag2.declare_const(na, sort);
            let idb = dag2.declare_const(nb, sort);
            sym_a.insert(phi.result.clone(), SymVal::Scalar(ida));
            sym_b.insert(phi.result.clone(), SymVal::Scalar(idb));
        }

        let mut sa_exec = CoreIrSymExec::new_for_subregion(
            ir,
            dag2,
            "p3r_step_a",
            "a",
            tr_a.tid_nodes,
            tr_a.thread_bounds_assertions.clone(),
            pending_a.preheader_vals.clone(),
            pending_a.preheader_ever_discarded,
            flags.enable_sep_heap,
            true,
            true,
            16,
            pending_a.enclosing_loop_stack.clone(),
        );
        let s0_a = sa_exec.exec_one_loop_step(
            func,
            hdr_blk.id.as_str(),
            pending_a.merge_block.as_str(),
            &body_refs,
            pending_a.preheader_reach,
            &BTreeMap::new(),
            Some(&sym_a),
            0,
            true,
        );
        if let Some(br) = s0_a.back_reach {
            let _ = sa_exec.exec_one_loop_step(
                func,
                hdr_blk.id.as_str(),
                pending_a.merge_block.as_str(),
                &body_refs,
                br,
                &s0_a.backedges,
                None,
                1,
                true,
            );
        }
        let step_tr_a = sa_exec.trace;

        let mut sb_exec = CoreIrSymExec::new_for_subregion(
            ir,
            dag2,
            "p3r_step_b",
            "b",
            tr_b.tid_nodes,
            tr_b.thread_bounds_assertions.clone(),
            pending_b.preheader_vals.clone(),
            pending_b.preheader_ever_discarded,
            flags.enable_sep_heap,
            true,
            true,
            16,
            pending_b.enclosing_loop_stack.clone(),
        );
        let s0_b = sb_exec.exec_one_loop_step(
            func,
            hdr_blk.id.as_str(),
            pending_b.merge_block.as_str(),
            &body_refs,
            pending_b.preheader_reach,
            &BTreeMap::new(),
            Some(&sym_b),
            0,
            true,
        );
        if let Some(br) = s0_b.back_reach {
            let _ = sb_exec.exec_one_loop_step(
                func,
                hdr_blk.id.as_str(),
                pending_b.merge_block.as_str(),
                &body_refs,
                br,
                &s0_b.backedges,
                None,
                1,
                true,
            );
        }
        let step_tr_b = sb_exec.trace;

        let mut base_checks = 0u64;
        let mut step_checks = 0u64;

        // 2-Lane Houdini uniformity invariants (`phi_a == phi_b`) + single-lane affine invariants
        let uniform_phis = run_houdini_two_lane_uniform_phis(
            ir,
            dag2,
            hdr_blk,
            pending_a,
            pending_b,
            &b0_a.hdr_phi_vals,
            &b0_b.hdr_phi_vals,
            &sym_a,
            &sym_b,
            &s0_a.next_phi_vals,
            &s0_b.next_phi_vals,
            s0_a.back_reach,
            s0_b.back_reach,
            tr_a.tid_nodes,
            tr_b.tid_nodes,
            &tr_a.thread_bounds_assertions,
            &tr_b.thread_bounds_assertions,
            pair_decls,
            pair_conditions,
            dispatcher,
            &mut step_checks,
        )?;

        let mut step_pair_decls = pair_decls.to_vec();
        let mut step_pair_conds = pair_conditions.to_vec();
        let mut extra_inv_roots = vec![pending_a.preheader_reach, pending_b.preheader_reach];
        step_pair_conds.push(dag2.name(pending_a.preheader_reach).to_string());
        step_pair_conds.push(dag2.name(pending_b.preheader_reach).to_string());
        for pid in &uniform_phis {
            if let (Some(na), Some(nb)) = (
                sym_a.get(pid).and_then(SymVal::as_scalar),
                sym_b.get(pid).and_then(SymVal::as_scalar),
            ) {
                extra_inv_roots.extend([na, nb]);
                step_pair_conds.push(format!("(= {} {})", dag2.name(na), dag2.name(nb)));
            }
        }
        let boundary = step_tr_a
            .dynamic_barriers
            .iter()
            .zip(&step_tr_b.dynamic_barriers)
            .find(|(a, b)| {
                a.loop_iter_steps
                    .last()
                    .is_some_and(|(_, round)| *round == 0)
                    && a.dynamic_id == b.dynamic_id
                    && crate::barrier_perm::barrier_has_workgroup_sync_semantics(a).is_ok()
                    && crate::barrier_perm::barrier_has_workgroup_sync_semantics(b).is_ok()
            });
        let mut phase_proven = false;
        if let (Some((a, b)), Some(ga), Some(gb), Some(ba), Some(bb)) = (
            boundary,
            s0_a.body_entry_reach,
            s0_b.body_entry_reach,
            s0_a.back_reach,
            s0_b.back_reach,
        ) {
            let mut roots = extra_inv_roots.clone();
            roots.extend([ga, gb, ba, bb, a.active_node, b.active_node]);
            roots.extend(tr_a.tid_nodes);
            roots.extend(tr_b.tid_nodes);
            let mut asserts = step_pair_conds.clone();
            // Include singly-entering lanes in the proof. Phi equalities only hold when both enter.
            asserts.truncate(pair_conditions.len());
            let equal = step_pair_conds
                .iter()
                .skip(pair_conditions.len() + 2)
                .cloned()
                .collect::<Vec<_>>();
            let eqs = match equal.as_slice() {
                [] => "true".into(),
                [one] => one.clone(),
                many => format!("(and {})", many.join(" ")),
            };
            let (pa, pb) = (
                dag2.name(pending_a.preheader_reach),
                dag2.name(pending_b.preheader_reach),
            );
            asserts.push(format!("(or (distinct {pa} {pb}) (and {pa} {pb} {eqs} (or (distinct {} {}) (distinct {} {}) (and {} (not (and {} {}))))))",
                dag2.name(ga), dag2.name(gb), dag2.name(ba), dag2.name(bb), dag2.name(ga), dag2.name(a.active_node), dag2.name(b.active_node)));
            let mut bounds = tr_a.thread_bounds_assertions.clone();
            bounds.extend_from_slice(&tr_b.thread_bounds_assertions);
            phase_proven = check_smt_unsat(
                dag2,
                &ir.unit_id,
                "pass3",
                &format!("p3_kind_round_barrier_{}", pending_a.header_id),
                &roots,
                pair_decls,
                &asserts,
                &bounds,
                &[],
                dispatcher,
                &mut step_checks,
            )?;
        }
        // Assert `s0` header guard holds for `S_0` (only states inside the loop body!)
        if let (Some(be_a), Some(be_b)) = (s0_a.body_entry_reach, s0_b.body_entry_reach) {
            extra_inv_roots.extend([be_a, be_b]);
            step_pair_conds.push(dag2.name(be_a).to_string());
            step_pair_conds.push(dag2.name(be_b).to_string());
        }
        let inv_slice = dag2.collect_slice(&extra_inv_roots);
        crate::pass4_equiv::merge_decls(&mut step_pair_decls, &inv_slice.declarations);
        step_pair_conds.extend(inv_slice.assertions);

        // Run Base Case check first (catches real step-0/step-1 races directly as VIOLATION!)
        let base_obs = if flags.enable_barrier_perm {
            let dispatched_before = dispatcher.solve_calls();
            let out = run_c2_barrier_permission_pass(
                ir,
                dag2,
                &base_tr_a,
                &base_tr_b,
                contract,
                barrier_contract,
                pair_decls,
                pair_conditions,
                vac,
                dispatcher,
                flags,
            )?;
            base_checks = base_checks.saturating_add(dispatcher.solve_calls() - dispatched_before);
            out.obligations
        } else {
            let (obs, qcnt) = run_2lane_pairwise_on_traces(
                ir,
                dag2,
                &base_tr_a,
                &base_tr_b,
                pair_decls,
                pair_conditions,
                &diff_tid,
                vac,
                dispatcher,
                &format!("p3r_kind_base_{}", pending_a.header_id),
            )?;
            base_checks = base_checks.saturating_add(qcnt);
            obs
        };

        if base_obs.iter().any(|o| o.verdict() == Verdict::Violation) {
            stats.loops_base_violation = stats.loops_base_violation.saturating_add(1);
            stats.max_k_depth_used = stats.max_k_depth_used.max(1);
            stats.decisions.push(KInductionLoopDecision {
                loop_header: pending_a.header_id.clone(),
                nesting_depth: pending_a.nesting_depth,
                trip_bound_kind: "shared_race_2lane".into(),
                k_depth: 1,
                status: KInductionStatus::BaseViolation,
                base_checks_dispatched: base_checks,
                step_checks_dispatched: step_checks,
                proven_obligations: 0,
                base_violations: 1,
                cti_unknowns: 0,
                detail: Some("concrete workgroup race detected in base iterations 0..1".into()),
            });
            obligations.extend(base_obs);
            continue;
        }

        if base_obs
            .iter()
            .any(|o| !matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven))
        {
            stats.loops_induction_failed_cti += 1;
            obligations.extend(base_obs);
            continue;
        }
        if !phase_proven {
            stats.loops_induction_failed_cti += 1;
            obligations.push(crate::barrier_perm::coverage_unknown(
                &ir.unit_id,
                "shared race window is unbounded: full-group barrier per active iteration unproved",
            ));
            continue;
        }
        // Run Inductive Step on 2 consecutive symbolic iterations (`S_0` -> `S_1`)
        if flags.enable_barrier_perm {
            let dispatched_before = dispatcher.solve_calls();
            let c2_out = run_c2_barrier_permission_pass(
                ir,
                dag2,
                &step_tr_a,
                &step_tr_b,
                contract,
                barrier_contract,
                &step_pair_decls,
                &step_pair_conds,
                vac,
                dispatcher,
                flags,
            )?;
            barrier_perm_stats.merge_from(&c2_out.stats);
            sym_decisions.extend(c2_out.sym_decisions);
            coalesced_duplicate_sites =
                coalesced_duplicate_sites.saturating_add(c2_out.coalesced_duplicate_sites);
            step_checks = step_checks.saturating_add(dispatcher.solve_calls() - dispatched_before);

            let has_step_viol = c2_out
                .obligations
                .iter()
                .any(|o| o.verdict() == Verdict::Violation);
            let all_ok = c2_out
                .obligations
                .iter()
                .all(|o| matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven));

            if all_ok {
                stats.loops_proven_inductive = stats.loops_proven_inductive.saturating_add(1);
                stats.max_k_depth_used = stats.max_k_depth_used.max(1);
                stats.obligations_upgraded_to_proven = stats
                    .obligations_upgraded_to_proven
                    .saturating_add(c2_out.obligations.len() as u64);
                stats.decisions.push(KInductionLoopDecision {
                    loop_header: pending_a.header_id.clone(),
                    nesting_depth: pending_a.nesting_depth,
                    trip_bound_kind: "shared_race_c2_synergy".into(),
                    k_depth: 1,
                    status: KInductionStatus::ProvenInductive,
                    base_checks_dispatched: base_checks,
                    step_checks_dispatched: step_checks,
                    proven_obligations: c2_out.obligations.len() as u64,
                    base_violations: 0,
                    cti_unknowns: 0,
                    detail: Some("Deep loop race freedom proven via fractional permissions in the induction step".into()),
                });
                obligations.extend(c2_out.obligations);
            } else {
                // Convert Inductive Step CTI violations strictly to UNKNOWN (never mislabel CTI as VIOLATION!)
                let mut converted = Vec::with_capacity(c2_out.obligations.len());
                let mut cti_cnt = 0u64;
                for ob in c2_out.obligations {
                    if ob.verdict() == Verdict::Violation
                        && ob.check_id != "pass3.barrier_perm.contract_anchor"
                    {
                        cti_cnt += 1;
                        converted.push(
                            ObligationEvidence {
                                pass_id: ob.pass_id.clone(),
                                check_id: ob.check_id.clone(),
                                solver: ob.solver.clone(),
                                solver_version: ob.solver_version.clone(),
                                execution_mode: ob.execution_mode.clone(),
                                logic: ob.logic.clone(),
                                query_sha256: ob.query_sha256.clone(),
                                elapsed_ms: ob.elapsed_ms,
                                counterexample: None,
                                provenance: ob.provenance.clone(),
                                detail: Some(format!(
                                    "INDUCTION_FAILED (k=1, loop={}): inductive race/sync CTI not proven entry-reachable; preserved as UNKNOWN",
                                    pending_a.header_id
                                )),
                            }
                            .unknown(),
                        );
                    } else {
                        converted.push(ob);
                    }
                }
                let _ = has_step_viol;
                stats.loops_induction_failed_cti =
                    stats.loops_induction_failed_cti.saturating_add(1);
                stats.max_k_depth_used = stats.max_k_depth_used.max(1);
                stats.decisions.push(KInductionLoopDecision {
                    loop_header: pending_a.header_id.clone(),
                    nesting_depth: pending_a.nesting_depth,
                    trip_bound_kind: "shared_race_c2_synergy".into(),
                    k_depth: 1,
                    status: KInductionStatus::InductionFailed,
                    base_checks_dispatched: base_checks,
                    step_checks_dispatched: step_checks,
                    proven_obligations: 0,
                    base_violations: 0,
                    cti_unknowns: cti_cnt.max(1),
                    detail: Some("inductive step returned CTI; preserved as UNKNOWN".into()),
                });
                obligations.extend(converted);
            }
        } else {
            // B-only pairwise 2-Safety on 2-iteration inductive step
            let (step_obs, qcnt) = run_2lane_pairwise_on_traces(
                ir,
                dag2,
                &step_tr_a,
                &step_tr_b,
                &step_pair_decls,
                &step_pair_conds,
                &diff_tid,
                vac,
                dispatcher,
                &format!("p3r_kind_step_{}", pending_a.header_id),
            )?;
            step_checks = step_checks.saturating_add(qcnt);
            let all_ok = step_obs
                .iter()
                .all(|o| matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven));
            if all_ok {
                stats.loops_proven_inductive = stats.loops_proven_inductive.saturating_add(1);
                stats.max_k_depth_used = stats.max_k_depth_used.max(1);
                stats.obligations_upgraded_to_proven = stats
                    .obligations_upgraded_to_proven
                    .saturating_add(step_obs.len() as u64);
                stats.decisions.push(KInductionLoopDecision {
                    loop_header: pending_a.header_id.clone(),
                    nesting_depth: pending_a.nesting_depth,
                    trip_bound_kind: "shared_race_2lane_pairwise".into(),
                    k_depth: 1,
                    status: KInductionStatus::ProvenInductive,
                    base_checks_dispatched: base_checks,
                    step_checks_dispatched: step_checks,
                    proven_obligations: step_obs.len() as u64,
                    base_violations: 0,
                    cti_unknowns: 0,
                    detail: Some(
                        "deep loop race freedom proven via 2-iteration k-induction".into(),
                    ),
                });
                obligations.extend(step_obs);
            } else {
                let mut converted = Vec::with_capacity(step_obs.len());
                let mut cti_cnt = 0u64;
                for ob in step_obs {
                    if ob.verdict() == Verdict::Violation {
                        cti_cnt += 1;
                        converted.push(
                            ObligationEvidence {
                                pass_id: ob.pass_id.clone(),
                                check_id: ob.check_id.clone(),
                                solver: ob.solver.clone(),
                                solver_version: ob.solver_version.clone(),
                                execution_mode: ob.execution_mode.clone(),
                                logic: ob.logic.clone(),
                                query_sha256: ob.query_sha256.clone(),
                                elapsed_ms: ob.elapsed_ms,
                                counterexample: None,
                                provenance: ob.provenance.clone(),
                                detail: Some(format!(
                                    "INDUCTION_FAILED (k=1, loop={}): inductive race CTI not proven entry-reachable; preserved as UNKNOWN",
                                    pending_a.header_id
                                )),
                            }
                            .unknown(),
                        );
                    } else {
                        converted.push(ob);
                    }
                }
                stats.loops_induction_failed_cti =
                    stats.loops_induction_failed_cti.saturating_add(1);
                stats.max_k_depth_used = stats.max_k_depth_used.max(1);
                stats.decisions.push(KInductionLoopDecision {
                    loop_header: pending_a.header_id.clone(),
                    nesting_depth: pending_a.nesting_depth,
                    trip_bound_kind: "shared_race_2lane_pairwise".into(),
                    k_depth: 1,
                    status: KInductionStatus::InductionFailed,
                    base_checks_dispatched: base_checks,
                    step_checks_dispatched: step_checks,
                    proven_obligations: 0,
                    base_violations: 0,
                    cti_unknowns: cti_cnt.max(1),
                    detail: Some("inductive race step returned CTI; preserved as UNKNOWN".into()),
                });
                obligations.extend(converted);
            }
        }
    }

    Ok(KInductionTwoLaneOutput {
        obligations,
        stats,
        barrier_perm_stats,
        sym_decisions,
        coalesced_duplicate_sites,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_2lane_pairwise_on_traces(
    ir: &CoreSsaIr,
    dag2: &SmtDag,
    tr_a: &ExecTrace,
    tr_b: &ExecTrace,
    pair_decls: &[String],
    pair_conditions: &[String],
    diff_tid: &str,
    vac: &VacuityChecked<Sat>,
    dispatcher: &SolverDispatcher,
    prefix: &str,
) -> Result<(Vec<ObligationReceipt>, u64), PassError> {
    let dispatched_before = dispatcher.solve_calls();
    let mut pairs = Vec::new();
    for (ia, a) in tr_a.shared_accesses.iter().enumerate() {
        for (ib, b) in tr_b.shared_accesses.iter().enumerate() {
            if a.shared_id != b.shared_id || a.epoch != b.epoch {
                continue;
            }
            let conflict = (a.is_write || b.is_write) && !(a.is_atomic && b.is_atomic);
            if conflict {
                pairs.push((ia, ib));
            }
        }
    }
    let mut obs = Vec::with_capacity(pairs.len());
    for (pi, &(ia, ib)) in pairs.iter().enumerate() {
        let a = &tr_a.shared_accesses[ia];
        let b = &tr_b.shared_accesses[ib];
        let mut roots = vec![a.index_node, a.reach_node, b.index_node, b.reach_node];
        let mut barrier_conditions = Vec::new();
        for (bi, (&(position, ra), &(_, rb))) in tr_a
            .conditional_barriers
            .iter()
            .zip(&tr_b.conditional_barriers)
            .enumerate()
        {
            if ia.min(ib) < position && position <= ia.max(ib) {
                roots.extend([ra, rb]);
                let mut sync_terms = vec![dag2.name(ra).to_string(), dag2.name(rb).to_string()];
                if let (Some(ita_v), Some(itb_v)) = (
                    tr_a.conditional_barrier_iters.get(bi),
                    tr_b.conditional_barrier_iters.get(bi),
                ) {
                    if ita_v.len() == itb_v.len() {
                        for (&ita, &itb) in ita_v.iter().zip(itb_v.iter()) {
                            roots.extend([ita, itb]);
                            sync_terms.push(format!("(= {} {})", dag2.name(ita), dag2.name(itb)));
                        }
                    }
                }
                barrier_conditions.push(format!("(not (and {}))", sync_terms.join(" ")));
            }
        }
        roots.extend(tr_a.tid_nodes);
        roots.extend(tr_b.tid_nodes);
        let sliced = dag2.collect_slice(&roots);

        let clean = match UncheckedObligation::new("pass3", "pass3.race.workgroup", &ir.unit_id)
            .audit_opaque(&sliced.opaque_refs)
        {
            Ok(c) => c,
            Err(fail) => {
                obs.push(fail.into_receipt(a.provenance.clone()));
                continue;
            }
        };
        let mut declarations = sliced.declarations;
        crate::pass4_equiv::merge_decls(&mut declarations, pair_decls);
        let mut asserts = sliced.assertions;
        asserts.extend(tr_a.thread_bounds_assertions.clone());
        asserts.extend(tr_b.thread_bounds_assertions.clone());
        asserts.extend(dag2.relevant_extra_assertions(&declarations));
        asserts.extend(pair_conditions.iter().cloned());
        asserts.extend(barrier_conditions);
        asserts.push(diff_tid.to_string());
        asserts.push(dag2.name(a.reach_node).to_string());
        asserts.push(dag2.name(b.reach_node).to_string());
        let (Some(la), Some(lb)) = (a.byte_layout, b.byte_layout) else {
            obs.push(crate::barrier_perm::coverage_unknown(
                &ir.unit_id,
                "unknown byte layout in deep loop",
            ));
            continue;
        };
        asserts.push(la.overlaps(dag2.name(a.index_node), lb, dag2.name(b.index_node)));
        let query = SmtQuerySpec::new(
            format!("{prefix}_{}_{pi}", a.shared_id),
            "pass3",
            "pass3.race.workgroup",
            &ir.unit_id,
            declarations,
            asserts,
        );
        match clean
            .inherit_verified_vacuity(vac, false)?
            .verify_with_solver(&query, dispatcher)
        {
            Ok(verified) => obs.push(
                verified
                    .bind_provenance(
                        a.provenance.clone(),
                        Some("deep loop race-free [k-induction]".into()),
                    )
                    .finalize()
                    .into_receipt(),
            ),
            Err(Ok(non_proven)) => {
                let mut extra = BTreeMap::new();
                extra.insert("shared_buffer".to_string(), json!(a.shared_name));
                let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                    Some(merge_counterexample_fields(non_proven.outcome(), extra))
                } else {
                    None
                };
                obs.push(non_proven.into_receipt(
                    cx,
                    a.provenance.clone(),
                    Some(format!(
                        "workgroup data race on '{}' in deep loop",
                        a.shared_name
                    )),
                ));
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        }
    }
    let qcnt = dispatcher.solve_calls() - dispatched_before;
    Ok((obs, qcnt))
}
