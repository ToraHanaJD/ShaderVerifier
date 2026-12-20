use crate::error::PassError;
use crate::symexec::{DynamicBarrierEvent, ExecTrace, SharedAccessEvent, SharedByteLayout};
use crate::symmetry::{
    apply_2safety_symmetry_breaking, coalesce_at_barriers, TwoSafetySymmetryContext,
};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::*;
use sv_smt::*;

pub struct BarrierPermPassOutput {
    pub obligations: Vec<ObligationReceipt>,
    pub stats: BarrierPermReceiptStats,
    pub sym_decisions: Vec<SymmetryQueryDecision>,
    pub coalesced_duplicate_sites: u64,
}

type UnprovenBarrierGuard = (usize, NodeId, NodeId, Vec<NodeId>, Vec<NodeId>);
type IndexedSharedAccess<'a> = (&'a SharedAccessEvent, usize);

#[derive(Debug, Clone)]
struct SyncBarrierOutcome {
    index: usize,
    sync_proven: bool,
    diverged_or_skewed: bool,
    phase_diverged_before: bool,
    reject_reason: Option<String>,
}

#[derive(Debug, Clone)]
struct CompiledGrant {
    guard_expr: Option<PermBoolExpr>,
    index_expr: Option<PermExpr>,
    fraction: PermFraction,
}

type AccessSite = (NodeId, NodeId, SharedByteLayout);
type AutoEpochSignature = (String, Vec<(AccessSite, AccessSite)>);

fn auto_signature(
    shared_id: &str,
    ep_a: &[IndexedSharedAccess],
    ep_b: &[IndexedSharedAccess],
) -> AutoEpochSignature {
    let sites = |events: &[IndexedSharedAccess]| {
        events
            .iter()
            .filter_map(|(a, _)| {
                a.byte_layout
                    .map(|layout| ((a.reach_node, a.index_node, layout), a.is_write))
            })
            .collect::<BTreeSet<_>>()
    };
    let a_sites = sites(ep_a);
    let b_sites = sites(ep_b);
    let mut conflicts = Vec::new();
    for &(a, write_a) in &a_sites {
        for &(b, write_b) in &b_sites {
            if write_a || write_b {
                conflicts.push((a, b));
            }
        }
    }
    (shared_id.to_owned(), conflicts)
}

pub(crate) fn barrier_has_workgroup_sync_semantics(
    b: &DynamicBarrierEvent,
) -> Result<(), &'static str> {
    if !b.is_control_barrier {
        return Err("memory_barrier_without_group_sync");
    }
    if !b.exec_scope.eq_ignore_ascii_case("Workgroup") {
        return Err("non_workgroup_execution_scope");
    }
    let mem_ok = ["Workgroup", "Device", "CrossDevice"]
        .iter()
        .any(|s| b.mem_scope.eq_ignore_ascii_case(s));
    if !mem_ok {
        return Err("insufficient_memory_scope");
    }
    if (b.semantics & 0x100) == 0 {
        return Err("missing_workgroup_memory_semantics");
    }
    let ordering_ok = matches!(b.semantics & 0x1e, 0x08 | 0x10);
    if !ordering_ok {
        return Err("missing_acquire_release_memory_semantics");
    }
    Ok(())
}

fn workgroup_size_u32(ir: &CoreSsaIr) -> Option<u32> {
    ir.execution_model
        .local_size?
        .into_iter()
        .try_fold(1u32, u32::checked_mul)
        .filter(|n| *n > 0)
}

fn diff_tid_expr(dag: &SmtDag, tid_a: [NodeId; 3], tid_b: [NodeId; 3]) -> String {
    smt_expr::or(
        tid_a
            .into_iter()
            .zip(tid_b)
            .map(|(a, b)| format!("(distinct {} {})", dag.name(a), dag.name(b))),
    )
}

fn build_barrier_convergence_violation(
    dag: &SmtDag,
    ba: &DynamicBarrierEvent,
    bb: &DynamicBarrierEvent,
    roots: &mut Vec<NodeId>,
) -> String {
    roots.push(ba.active_node);
    roots.push(bb.active_node);
    let mut disj = vec![
        format!("(not {})", dag.name(ba.active_node)),
        format!("(not {})", dag.name(bb.active_node)),
    ];
    for (&ia, &ib) in ba.loop_iter_nodes.iter().zip(&bb.loop_iter_nodes) {
        roots.push(ia);
        roots.push(ib);
        disj.push(format!("(distinct {} {})", dag.name(ia), dag.name(ib)));
    }
    if disj.len() == 1 {
        disj.remove(0)
    } else {
        format!("(or {})", disj.join(" "))
    }
}

fn build_barrier_divergence_or_skew_violation(
    dag: &SmtDag,
    ba: &DynamicBarrierEvent,
    bb: &DynamicBarrierEvent,
    roots: &mut Vec<NodeId>,
) -> String {
    roots.push(ba.active_node);
    roots.push(bb.active_node);
    format!(
        "(distinct {} {})",
        dag.name(ba.active_node),
        dag.name(bb.active_node)
    )
}

fn count_baseline_pairs(
    accesses_a: &[IndexedSharedAccess],
    accesses_b: &[IndexedSharedAccess],
    contract_present: bool,
    enable_symmetry: bool,
) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for (ia, (a, _)) in accesses_a.iter().enumerate() {
        for (ib, (b, _)) in accesses_b.iter().enumerate() {
            let conflict = (a.is_write || b.is_write) && !(a.is_atomic && b.is_atomic);
            if conflict && (ia <= ib || (enable_symmetry && contract_present)) {
                pairs.push((ia, ib));
            }
        }
    }
    pairs
}

fn split_sexpr_head(expr: &str) -> Option<&str> {
    let inner = expr.trim().strip_prefix('(')?.strip_suffix(')')?.trim();
    inner.split_whitespace().next()
}

/// Classify whether a shared-memory index DAG expression belongs to a supported C2 Fast-Path
/// fractional-permission template (affine/stride, XOR/Cooley-Tukey butterfly, or 2D/3D Tile).
/// Rejects opaque or non-thread-deterministic expressions fail-closed.
fn classify_auto_index_template(
    dag: &SmtDag,
    root: NodeId,
    tid_nodes: [NodeId; 3],
) -> Option<&'static str> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root];
    let mut saw_xor = false;
    let mut saw_mul_or_tile = false;
    let mut saw_shift_or_mask = false;
    let mut saw_tid_y_or_z = false;

    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        if visited.len() > 256 {
            return None;
        }
        if id == tid_nodes[1] || id == tid_nodes[2] {
            saw_tid_y_or_z = true;
            continue;
        }
        if id == tid_nodes[0] {
            continue;
        }
        let node = dag.node(id)?;
        match &node.kind {
            DagNodeKind::FloatBits { .. }
            | DagNodeKind::Opaque { .. }
            | DagNodeKind::MathSite(_) => return None,
            DagNodeKind::ConstDecl => {
                // Only uniform/workgroup constants or thread builtins are safe fast-path templates;
                // data-dependent memory loads (`sh_`, `buf_`, `tex_`) fall back to 2-Safety.
                let n = node.name.as_str();
                if n.starts_with("buf_")
                    || n.starts_with("sh_")
                    || n.starts_with("tex_")
                    || n.starts_with("atomic_")
                    || n.starts_with("local_")
                {
                    return None;
                }
            }
            DagNodeKind::Def { expr } => {
                let trimmed = expr.trim();
                if let Some(op) = split_sexpr_head(trimmed) {
                    match op {
                        "bvxor" => saw_xor = true,
                        "bvmul" => saw_mul_or_tile = true,
                        "bvand" | "bvor" | "bvshl" | "bvlshr" | "bvashr" => {
                            saw_shift_or_mask = true;
                        }
                        "bvadd" | "bvsub" | "bvudiv" | "bvurem" | "ite" | "=" | "distinct"
                        | "bvult" | "bvule" | "bvugt" | "bvuge" | "and" | "or" | "not"
                        | "bvnot" => {}
                        _ => {
                            if !trimmed.starts_with("((_ zero_extend")
                                && !trimmed.starts_with("((_ sign_extend")
                                && !trimmed.starts_with("((_ extract")
                            {
                                return None;
                            }
                        }
                    }
                }
                for &dep in &node.deps {
                    stack.push(dep);
                }
            }
        }
    }

    if saw_xor {
        Some("xor_butterfly")
    } else if saw_tid_y_or_z || saw_mul_or_tile {
        Some("tile_strided")
    } else if saw_shift_or_mask {
        Some("cooley_tukey_butterfly")
    } else {
        Some("affine_stride")
    }
}

fn compile_grants_for_shared(
    grants: &[&PermGrantSpec],
    shared_id_map: &BTreeMap<String, String>,
    target_shared_id: &str,
    group_size: u32,
) -> Result<Vec<CompiledGrant>, String> {
    let mut out = Vec::new();
    for g in grants {
        let Some(mapped) = shared_id_map.get(&g.shared) else {
            continue;
        };
        if mapped != target_shared_id {
            continue;
        }
        let frac = g
            .fraction
            .resolve(group_size)
            .map_err(|e| format!("fraction resolution failed: {e}"))?;
        let guard_expr = match &g.guard {
            Some(s) if !s.trim().is_empty() => {
                Some(parse_perm_bool_expr(s).map_err(|e| format!("guard parse failed: {e}"))?)
            }
            _ => None,
        };
        match &g.footprint {
            PermFootprintSpec::Single { index } => {
                let idx_expr =
                    parse_perm_expr(index).map_err(|e| format!("index parse failed: {e}"))?;
                out.push(CompiledGrant {
                    guard_expr,
                    index_expr: Some(idx_expr),
                    fraction: frac,
                });
            }
            PermFootprintSpec::Range {
                base,
                count,
                stride,
            } => {
                let base_expr =
                    parse_perm_expr(base).map_err(|e| format!("range base parse failed: {e}"))?;
                for j in 0..*count {
                    let offset = j.wrapping_mul(*stride);
                    let idx_expr = if offset == 0 {
                        base_expr.clone()
                    } else {
                        PermExpr::Binary {
                            op: PermBinOp::Add,
                            lhs: Box::new(base_expr.clone()),
                            rhs: Box::new(PermExpr::Const(offset)),
                        }
                    };
                    out.push(CompiledGrant {
                        guard_expr: guard_expr.clone(),
                        index_expr: Some(idx_expr),
                        fraction: frac,
                    });
                }
            }
            PermFootprintSpec::AllSlots => {
                out.push(CompiledGrant {
                    guard_expr,
                    index_expr: None,
                    fraction: frac,
                });
            }
        }
    }
    Ok(out)
}

fn bv64_lit(v: u64) -> String {
    format!("#x{v:016x}")
}

fn build_thread_weight_expr(
    grants: &[CompiledGrant],
    common_den: u64,
    env: &PermSmtEnv,
    slot_sym: &str,
    slot_stride: u32,
) -> Result<String, String> {
    let mut terms = Vec::with_capacity(grants.len());
    for g in grants {
        let weight = u64::from(g.fraction.num)
            .checked_mul(common_den / u64::from(g.fraction.den))
            .ok_or_else(|| "permission weight overflow".to_string())?;
        let mut conds = Vec::new();
        if let Some(guard) = &g.guard_expr {
            let gs = compile_perm_bool_to_smt2(guard, env)
                .map_err(|e| format!("guard compile error: {e}"))?;
            if gs != "true" {
                conds.push(gs);
            }
        }
        if let Some(idx_expr) = &g.index_expr {
            let is = compile_perm_expr_to_smt2(idx_expr, env)
                .map_err(|e| format!("index compile error: {e}"))?;
            conds.push(format!(
                "(= (bvmul {slot_sym} #x{slot_stride:08x}) (bvmul {is} #x{slot_stride:08x}))"
            ));
        }
        let term = if conds.is_empty() {
            bv64_lit(weight)
        } else {
            let cond = if conds.len() == 1 {
                conds.remove(0)
            } else {
                format!("(and {})", conds.join(" "))
            };
            format!("(ite {cond} {} {})", bv64_lit(weight), bv64_lit(0))
        };
        terms.push(term);
    }
    if terms.is_empty() {
        return Ok(bv64_lit(0));
    }
    let mut acc = terms.remove(0);
    for t in terms {
        acc = format!("(bvadd {acc} {t})");
    }
    Ok(acc)
}

fn bv64_sum_expr(terms: &[String]) -> String {
    if terms.is_empty() {
        return bv64_lit(0);
    }
    let mut acc = terms[0].clone();
    for t in &terms[1..] {
        acc = format!("(bvadd {acc} {t})");
    }
    acc
}

fn thread_distinct_smt2(a: (&str, &str, &str), b: (&str, &str, &str)) -> String {
    format!(
        "(or (distinct {} {}) (distinct {} {}) (distinct {} {}))",
        a.0, b.0, a.1, b.1, a.2, b.2
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_contract_epoch_permissions(
    ir: &CoreSsaIr,
    dag2: &SmtDag,
    tr_a: &ExecTrace,
    shared_id: &str,
    shared_name: &str,
    c2_epoch_id: usize,
    entry_barrier: Option<&DynamicBarrierEvent>,
    epoch_accesses_a: &[IndexedSharedAccess],
    compiled_grants: &[CompiledGrant],
    source_kind: BarrierContractSourceKind,
    pair_decls: &[String],
    pair_conditions: &[String],
    vac: &VacuityChecked<Sat>,
    dispatcher: &SolverDispatcher,
    has_writes: bool,
) -> Result<ContractEpochOutcome, PassError> {
    if compiled_grants.is_empty() {
        return Ok(ContractEpochOutcome::Fallback(
            "no_contract_grants_for_shared".to_string(),
        ));
    }
    let Some(local_size) = ir.execution_model.local_size else {
        return Ok(ContractEpochOutcome::Fallback(
            "missing_workgroup_dimensions".into(),
        ));
    };
    let Some(slot_stride) = ir
        .shared_by_id(shared_id)
        .and_then(|d| d.elem_type.byte_size())
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| n.is_power_of_two())
    else {
        return Ok(ContractEpochOutcome::Fallback(
            "unknown_or_unaligned_shared_layout".into(),
        ));
    };
    if !epoch_accesses_a
        .iter()
        .all(|(a, _)| a.byte_layout.is_some_and(SharedByteLayout::fits_slot))
    {
        return Ok(ContractEpochOutcome::Fallback(
            "access_spans_permission_slots".into(),
        ));
    }
    let Some(group_size) = workgroup_size_u32(ir) else {
        return Ok(ContractEpochOutcome::Fallback(
            "invalid_workgroup_size".into(),
        ));
    };

    // Compute exact common denominator D = lcm(den_i)
    let mut common_den = 1u64;
    for g in compiled_grants {
        let Some(next) = lcm_u64(common_den, u64::from(g.fraction.den)) else {
            return Ok(ContractEpochOutcome::Fallback(
                "permission_denominator_overflow".to_string(),
            ));
        };
        if next > u64::from(u32::MAX) {
            return Ok(ContractEpochOutcome::Fallback(
                "permission_denominator_too_large".to_string(),
            ));
        }
        common_den = next;
    }

    let mut min_weight = common_den;
    let mut max_sum_per_thread = 0u64;
    for g in compiled_grants {
        let w = u64::from(g.fraction.num).saturating_mul(common_den / u64::from(g.fraction.den));
        if w > 0 && w < min_weight {
            min_weight = w;
        }
        max_sum_per_thread = max_sum_per_thread.saturating_add(w);
    }
    if min_weight == 0 {
        return Ok(ContractEpochOutcome::Fallback(
            "zero_permission_weight".to_string(),
        ));
    }

    // Minimal number of distinct threads whose sum can exceed D:
    // k_max = floor(D / min_weight) + 1.
    let k_needed = (common_den / min_weight).saturating_add(1);
    let use_uniform_inv_bound = k_needed > 12 && u64::from(group_size) > 12;
    let num_threads: usize = if use_uniform_inv_bound {
        2.min(group_size as usize)
    } else {
        (k_needed.min(u64::from(group_size))) as usize
    };
    if num_threads == 0 {
        return Ok(ContractEpochOutcome::Fallback(
            "empty_workgroup".to_string(),
        ));
    }
    if max_sum_per_thread.saturating_mul(num_threads as u64) > (1u64 << 60) {
        return Ok(ContractEpochOutcome::Fallback(
            "bv64_sum_bound_exceeded".to_string(),
        ));
    }

    // Build slice roots for loop iteration nodes and epoch accesses
    let mut roots: Vec<NodeId> = Vec::new();
    let mut loop_iter_names = Vec::new();
    if let Some(eb) = entry_barrier {
        for (_, step) in &eb.loop_iter_steps {
            let Ok(round) = u32::try_from(*step) else {
                return Ok(ContractEpochOutcome::Fallback(
                    "unrepresentable_loop_round".into(),
                ));
            };
            loop_iter_names.push(format!("#x{round:08x}"));
        }
    }
    for (acc, _) in epoch_accesses_a {
        roots.push(acc.index_node);
        roots.push(acc.reach_node);
    }
    roots.extend(tr_a.tid_nodes);
    let sliced = dag2.collect_slice(&roots);
    if !sliced.opaque_refs.is_empty() {
        return Ok(ContractEpochOutcome::Fallback(
            "opaque_dependency_in_contract_epoch".to_string(),
        ));
    }

    // 1. Build Conservation Violation Query (QF_BV over `c2_slot` and `num_threads` threads)
    let mut cons_decls = sliced.declarations.clone();
    crate::pass4_equiv::merge_decls(&mut cons_decls, pair_decls);
    let mut cons_asserts = sliced.assertions.clone();
    cons_asserts.extend(dag2.relevant_extra_assertions(&cons_decls));
    cons_asserts.extend(pair_conditions.iter().cloned());
    cons_asserts.extend(tr_a.thread_bounds_assertions.clone());

    let slot_sym = "c2_perm_slot";
    let slot_decl = format!("(declare-const {slot_sym} (_ BitVec 32))");
    if !cons_decls.contains(&slot_decl) {
        cons_decls.push(slot_decl);
    }

    // Fresh lanes range over the whole physical group, independent of the access used for coverage.
    let mut thread_syms: Vec<(String, String, String)> = Vec::with_capacity(num_threads);
    for t_idx in 0..num_threads {
        let tx = format!("c2_tx_{t_idx}");
        let ty = format!("c2_ty_{t_idx}");
        let tz = format!("c2_tz_{t_idx}");
        cons_decls.push(format!("(declare-const {tx} (_ BitVec 32))"));
        cons_decls.push(format!("(declare-const {ty} (_ BitVec 32))"));
        cons_decls.push(format!("(declare-const {tz} (_ BitVec 32))"));
        cons_asserts.push(format!("(bvult {tx} #x{:08x})", local_size[0]));
        cons_asserts.push(format!("(bvult {ty} #x{:08x})", local_size[1]));
        cons_asserts.push(format!("(bvult {tz} #x{:08x})", local_size[2]));
        thread_syms.push((tx, ty, tz));
    }
    for i in 0..thread_syms.len() {
        for j in (i + 1)..thread_syms.len() {
            cons_asserts.push(thread_distinct_smt2(
                (&thread_syms[i].0, &thread_syms[i].1, &thread_syms[i].2),
                (&thread_syms[j].0, &thread_syms[j].1, &thread_syms[j].2),
            ));
        }
    }

    let mut per_thread_weights = Vec::with_capacity(thread_syms.len());
    for (tx, ty, tz) in &thread_syms {
        let env = PermSmtEnv {
            tid_x: tx.clone(),
            tid_y: ty.clone(),
            tid_z: tz.clone(),
            local_size,
            loop_iters: loop_iter_names.clone(),
        };
        let w_expr = match build_thread_weight_expr(
            compiled_grants,
            common_den,
            &env,
            slot_sym,
            slot_stride,
        ) {
            Ok(e) => e,
            Err(msg) => return Ok(ContractEpochOutcome::Fallback(msg)),
        };
        per_thread_weights.push(w_expr);
    }

    let total_weight = bv64_sum_expr(&per_thread_weights);
    let cons_violation = if use_uniform_inv_bound {
        // Sound sufficient check for large W & small fractions (e.g. 1/W):
        // either 2-thread sum > D OR single-thread weight * W > D.
        format!(
            "(or (bvugt {total_weight} {}) (bvugt {} {}))",
            bv64_lit(common_den),
            per_thread_weights[0],
            bv64_lit(common_den / u64::from(group_size))
        )
    } else {
        format!("(bvugt {total_weight} {})", bv64_lit(common_den))
    };

    // 2. Build Coverage Violation Disjunction for all accesses of `shared_id` in this epoch
    let env_a = PermSmtEnv {
        tid_x: dag2.name(tr_a.tid_nodes[0]).to_string(),
        tid_y: dag2.name(tr_a.tid_nodes[1]).to_string(),
        tid_z: dag2.name(tr_a.tid_nodes[2]).to_string(),
        local_size,
        loop_iters: loop_iter_names,
    };
    let mut cov_violations = Vec::new();
    for (acc, _) in epoch_accesses_a {
        let acc_idx_sym = dag2.name(acc.index_node);
        let acc_reach_sym = dag2.name(acc.reach_node);
        let w_at_acc = match build_thread_weight_expr(
            compiled_grants,
            common_den,
            &env_a,
            acc_idx_sym,
            slot_stride,
        ) {
            Ok(e) => e,
            Err(msg) => return Ok(ContractEpochOutcome::Fallback(msg)),
        };
        let need_viol = if acc.is_write {
            // Write requires exclusive permission π == 1 (weight == D)
            format!("(distinct {w_at_acc} {})", bv64_lit(common_den))
        } else {
            // Read requires shared or exclusive permission π > 0 (weight > 0)
            format!("(= {w_at_acc} {})", bv64_lit(0))
        };
        cov_violations.push(format!("(and {acc_reach_sym} {need_viol})"));
    }

    let mut combined_disj = vec![cons_violation.clone()];
    combined_disj.extend(cov_violations);
    let combined_viol = if combined_disj.len() == 1 {
        combined_disj.remove(0)
    } else {
        format!("(or {})", combined_disj.join(" "))
    };

    let mut combined_asserts = cons_asserts.clone();
    combined_asserts.push(combined_viol);

    let check_id = if has_writes {
        "pass3.race.workgroup"
    } else {
        "pass3.barrier_perm.conservation"
    };
    let combined_query = SmtQuerySpec::new(
        format!("p3_c2_contract_{shared_id}_ep{c2_epoch_id}"),
        "pass3",
        check_id,
        &ir.unit_id,
        cons_decls.clone(),
        combined_asserts,
    );

    let clean = match UncheckedObligation::new("pass3", check_id, &ir.unit_id)
        .audit_opaque(&sliced.opaque_refs)
    {
        Ok(c) => c,
        Err(_) => {
            return Ok(ContractEpochOutcome::Fallback(
                "opaque_gate_failed".to_string(),
            ))
        }
    };
    let prov = epoch_accesses_a
        .first()
        .map(|(a, _)| a.provenance.clone())
        .or_else(|| entry_barrier.map(|b| b.provenance.clone()))
        .unwrap_or_default();

    match clean
        .inherit_verified_vacuity(vac, false)?
        .verify_with_solver(&combined_query, dispatcher)
    {
        Ok(verified) => {
            let src_label = match source_kind {
                BarrierContractSourceKind::Json => "contract_json",
                BarrierContractSourceKind::ShaderComment => "contract_comment",
            };
            let receipt = verified
                .bind_provenance(
                    prov,
                    Some(format!(
                        "{src_label} fractional permission conservation & access coverage verified on '{shared_name}' epoch {c2_epoch_id} (D={common_den})"
                    )),
                )
                .finalize()
                .into_receipt();
            Ok(ContractEpochOutcome::Proven(receipt))
        }
        Err(Ok(NonProvenOutcome::Violation { .. })) => {
            // Distinguish genuine permission conservation overflow (> 1) from insufficient contract coverage!
            let mut cons_only_asserts = cons_asserts;
            let exact_cons_viol = if use_uniform_inv_bound {
                // Only report hard conservation violation if 2-thread sum literally exceeds D
                format!("(bvugt {total_weight} {})", bv64_lit(common_den))
            } else {
                cons_violation
            };
            cons_only_asserts.push(exact_cons_viol);
            let cons_query = SmtQuerySpec::new(
                format!("p3_c2_cons_check_{shared_id}_ep{c2_epoch_id}"),
                "pass3",
                "pass3.barrier_perm.conservation",
                &ir.unit_id,
                cons_decls,
                cons_only_asserts,
            );
            let cons_clean =
                UncheckedObligation::new("pass3", "pass3.barrier_perm.conservation", &ir.unit_id)
                    .audit_empty_opaque([]);
            match cons_clean
                .inherit_verified_vacuity(vac, false)?
                .verify_with_solver(&cons_query, dispatcher)
            {
                Err(Ok(non_proven @ NonProvenOutcome::Violation { .. })) => {
                    let mut extra = BTreeMap::new();
                    extra.insert("shared_buffer".to_string(), json!(shared_name));
                    extra.insert("barrier_epoch".to_string(), json!(c2_epoch_id));
                    extra.insert("common_denominator".to_string(), json!(common_den));
                    extra.insert(
                        "violation_kind".to_string(),
                        json!("permission_sum_exceeds_one"),
                    );
                    let cx = Some(merge_counterexample_fields(non_proven.outcome(), extra));
                    let receipt = non_proven.into_receipt(
                        cx,
                        prov,
                        Some(format!(
                            "Fractional permission conservation violated on '{shared_name}' epoch {c2_epoch_id}: sum of thread permissions exceeds 1"
                        )),
                    );
                    Ok(ContractEpochOutcome::ConservationViolated(receipt))
                }
                Ok(_) => Ok(ContractEpochOutcome::Fallback(
                    "contract_access_coverage_incomplete".to_string(),
                )),
                Err(Ok(_)) => Ok(ContractEpochOutcome::Fallback(
                    "contract_conservation_unresolved".to_string(),
                )),
                Err(Err(e)) => Err(PassError::Smt(e)),
            }
        }
        Err(Ok(_)) => Ok(ContractEpochOutcome::Fallback(
            "contract_solver_unresolved".to_string(),
        )),
        Err(Err(e)) => Err(PassError::Smt(e)),
    }
}

enum ContractEpochOutcome {
    Proven(ObligationReceipt),
    ConservationViolated(ObligationReceipt),
    Fallback(String),
}

pub(crate) fn coverage_unknown(unit: &str, detail: &str) -> ObligationReceipt {
    ObligationEvidence {
        pass_id: "pass3".into(),
        check_id: "pass3.barrier_perm.coverage".into(),
        solver: "structural".into(),
        solver_version: "s2".into(),
        execution_mode: "static_check".into(),
        logic: "N/A".into(),
        query_sha256: None,
        elapsed_ms: 0,
        counterexample: None,
        provenance: Vec::new(),
        detail: Some(format!("{unit}: {detail}")),
    }
    .unknown()
}

#[allow(clippy::too_many_arguments)]
fn run_2safety_fallback_for_epoch(
    ir: &CoreSsaIr,
    dag2: &SmtDag,
    tr_a: &ExecTrace,
    tr_b: &ExecTrace,
    contract: Option<&DomainContract>,
    pair_decls: &[String],
    pair_conditions: &[String],
    vac: &VacuityChecked<Sat>,
    dispatcher: &SolverDispatcher,
    flags: EngineFeatureFlags,
    epoch_accesses_a: &[IndexedSharedAccess],
    epoch_accesses_b: &[IndexedSharedAccess],
    unproven_barriers: &[UnprovenBarrierGuard],
    c2_epoch_id: usize,
) -> Result<(Vec<ObligationReceipt>, Vec<SymmetryQueryDecision>, u64), PassError> {
    let pairs = count_baseline_pairs(
        epoch_accesses_a,
        epoch_accesses_b,
        contract.is_some() || !pair_conditions.is_empty(),
        true,
    );
    if pairs.is_empty() {
        return Ok((Vec::new(), Vec::new(), 0));
    }
    let diff_tid = diff_tid_expr(dag2, tr_a.tid_nodes, tr_b.tid_nodes);
    let Some(local_size) = ir.execution_model.local_size else {
        return Ok((
            vec![coverage_unknown(
                &ir.unit_id,
                "missing workgroup dimensions",
            )],
            Vec::new(),
            0,
        ));
    };

    let dispatch_start = dispatcher.solve_calls();
    let race_outcomes: Result<Vec<(ObligationReceipt, Option<SymmetryQueryDecision>)>, PassError> =
        crate::try_map_indexed(&pairs, |pi, &(ia, ib)| {
            let (a, orig_ia) = &epoch_accesses_a[ia];
            let (b, orig_ib) = &epoch_accesses_b[ib];
            let mut roots = vec![a.index_node, a.reach_node, b.index_node, b.reach_node];
            let mut barrier_conditions = Vec::new();
            for (position, ra, rb, iters_a, iters_b) in unproven_barriers {
                if *orig_ia.min(orig_ib) < *position && *position <= *orig_ia.max(orig_ib) {
                    roots.extend([*ra, *rb]);
                    let mut sync_terms =
                        vec![dag2.name(*ra).to_string(), dag2.name(*rb).to_string()];
                    if iters_a.len() == iters_b.len() {
                        for (&ita, &itb) in iters_a.iter().zip(iters_b.iter()) {
                            roots.extend([ita, itb]);
                            sync_terms.push(format!("(= {} {})", dag2.name(ita), dag2.name(itb)));
                        }
                    }
                    barrier_conditions.push(format!("(not {})", smt_expr::and(sync_terms)));
                }
            }
            roots.extend(tr_a.tid_nodes);
            roots.extend(tr_b.tid_nodes);
            let sliced = dag2.collect_slice(&roots);
            let pins = crate::pass3_safety::visit_pins(dag2, &sliced, &[tr_a, tr_b]);

            let gate = UncheckedObligation::new("pass3", "pass3.race.workgroup", &ir.unit_id);
            let clean = match gate.audit_opaque(&sliced.opaque_refs) {
                Ok(c) => c,
                Err(fail) => {
                    let mut provenance = a.provenance.clone();
                    for p in &b.provenance {
                        if !provenance.contains(p) {
                            provenance.push(p.clone());
                        }
                    }
                    return Ok((fail.into_receipt(provenance), None));
                }
            };

            let definition_count = sliced.assertions.len();
            let mut asserts = sliced.assertions;
            asserts.extend(tr_a.thread_bounds_assertions.clone());
            asserts.extend(tr_b.thread_bounds_assertions.clone());
            let mut declarations = sliced.declarations;
            crate::pass4_equiv::merge_decls(&mut declarations, pair_decls);
            asserts.extend(dag2.relevant_extra_assertions(&declarations));
            asserts.extend(pair_conditions.iter().cloned());
            asserts.extend(barrier_conditions);
            asserts.push(diff_tid.clone());
            asserts.push(dag2.name(a.reach_node).to_owned());
            asserts.push(dag2.name(b.reach_node).to_owned());
            let (Some(la), Some(lb)) = (a.byte_layout, b.byte_layout) else {
                return Ok((
                    coverage_unknown(&ir.unit_id, "shared access byte layout unavailable"),
                    None,
                ));
            };
            asserts.push(la.overlaps(dag2.name(a.index_node), lb, dag2.name(b.index_node)));

            let mut query = SmtQuerySpec::new(
                format!("p3_race_{}_ep{}_{}", a.shared_id, c2_epoch_id, pi),
                "pass3",
                "pass3.race.workgroup",
                &ir.unit_id,
                declarations,
                asserts,
            );
            let sym_dec = if flags.enable_symmetry {
                let lane = |s: &SharedAccessEvent| {
                    let mut terms = vec![s.reach_node, s.index_node];
                    terms.extend_from_slice(&s.values);
                    terms
                };
                let ctx =
                    TwoSafetySymmetryContext::core_ir("pass3", "pass3.race.workgroup", local_size)
                        .with_dag_definitions(definition_count)
                        .with_access_pair(dag2, &lane(a), &lane(b))
                        .with_contract_assertions(pair_conditions.to_vec())
                        .reject_if(
                            a.is_write != b.is_write
                                || a.is_atomic
                                || b.is_atomic
                                || a.members != b.members
                                || a.byte_layout != b.byte_layout,
                            "asymmetric_thread_pair_query:access_direction_or_layout",
                        );
                Some(apply_2safety_symmetry_breaking(&mut query, &ctx))
            } else {
                None
            };

            match clean
                .inherit_verified_vacuity(vac, false)?
                .verify_with_solver(&query, dispatcher)
            {
                Ok(verified) => Ok((
                    verified
                        .bind_provenance(a.provenance.clone(), None)
                        .finalize()
                        .into_receipt(),
                    sym_dec,
                )),
                Err(Ok(non_proven)) => {
                    let non_proven =
                        crate::pass3_safety::confirm_visit(non_proven, &query, dispatcher, pins)?;
                    let mut extra = BTreeMap::new();
                    extra.insert("shared_buffer".to_string(), json!(a.shared_name));
                    extra.insert("barrier_epoch".to_string(), json!(c2_epoch_id));
                    extra.insert(
                        "conflict_kind".to_string(),
                        json!(if a.is_write && b.is_write {
                            "write-write"
                        } else {
                            "write-read"
                        }),
                    );
                    if let Some(addr) = non_proven
                        .outcome()
                        .model
                        .get(dag2.name(a.index_node))
                        .and_then(|v| v.as_u64())
                    {
                        extra.insert("addr".to_string(), json!(addr));
                    }
                    let mut provs = a.provenance.clone();
                    for p in &b.provenance {
                        if !provs.iter().any(|x| x.file == p.file && x.line == p.line) {
                            provs.push(p.clone());
                        }
                    }
                    let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                        Some(merge_counterexample_fields(non_proven.outcome(), extra))
                    } else {
                        None
                    };
                    Ok((
                        non_proven.into_receipt(
                            cx,
                            provs,
                            Some(format!(
                                "workgroup data race on '{}' in barrier epoch {}",
                                a.shared_name, c2_epoch_id
                            )),
                        ),
                        sym_dec,
                    ))
                }
                Err(Err(e)) => Err(PassError::Smt(e)),
            }
        });

    let pairs_len = dispatcher.solve_calls() - dispatch_start;
    let mut obs = Vec::new();
    let mut syms = Vec::new();
    for (ob, dec) in race_outcomes? {
        obs.push(ob);
        if let Some(d) = dec {
            syms.push(d);
        }
    }
    Ok((obs, syms, pairs_len))
}

/// Check fractional permissions and their redistribution across dynamic barriers.
///
/// Enforces the hard soundness prerequisite: permission redistribution across any dynamic barrier
/// requires first proving full-workgroup execution convergence at the exact same dynamic barrier
/// instance (including loop iteration vector, execution scope, memory scope, and memory semantics).
#[allow(clippy::too_many_arguments)]
pub fn run_c2_barrier_permission_pass(
    ir: &CoreSsaIr,
    dag2: &SmtDag,
    tr_a: &ExecTrace,
    tr_b: &ExecTrace,
    contract: Option<&DomainContract>,
    barrier_contract: Option<&BarrierContractSet>,
    pair_decls: &[String],
    pair_conditions: &[String],
    vac: &VacuityChecked<Sat>,
    dispatcher: &SolverDispatcher,
    flags: EngineFeatureFlags,
) -> Result<BarrierPermPassOutput, PassError> {
    let mut stats = BarrierPermReceiptStats::enabled_empty();
    let mut obligations = Vec::new();
    let mut sym_decisions = Vec::new();

    let diff_tid = diff_tid_expr(dag2, tr_a.tid_nodes, tr_b.tid_nodes);

    let aligned = tr_a
        .shared_accesses
        .iter()
        .map(|a| (&a.shared_id, a.is_write, a.is_atomic, a.byte_layout))
        .eq(tr_b
            .shared_accesses
            .iter()
            .map(|a| (&a.shared_id, a.is_write, a.is_atomic, a.byte_layout)))
        && tr_a
            .dynamic_barriers
            .iter()
            .map(|b| {
                (
                    &b.dynamic_id,
                    b.static_barrier_ordinal,
                    &b.loop_iter_steps,
                    b.loop_iter_nodes.len(),
                    b.shared_access_cursor,
                )
            })
            .eq(tr_b.dynamic_barriers.iter().map(|b| {
                (
                    &b.dynamic_id,
                    b.static_barrier_ordinal,
                    &b.loop_iter_steps,
                    b.loop_iter_nodes.len(),
                    b.shared_access_cursor,
                )
            }));
    let Some(group_size) =
        workgroup_size_u32(ir).filter(|_| ir.execution_model.stage == ShaderStage::Cs && aligned)
    else {
        obligations.push(coverage_unknown(
            &ir.unit_id,
            "missing workgroup domain or unmatched two-lane trace",
        ));
        return Ok(BarrierPermPassOutput {
            obligations,
            stats,
            sym_decisions,
            coalesced_duplicate_sites: 0,
        });
    };

    // 1. Strict external/comment contract anchor binding (Neg 6: anchor mismatch forcibly intercepted)
    let bound_contract: Option<BoundBarrierContract> = if let Some(bc) = barrier_contract {
        match bind_barrier_contract_to_ir(ir, bc) {
            Ok(bound) => Some(bound),
            Err(mismatch) => {
                stats.contract_anchor_mismatches =
                    stats.contract_anchor_mismatches.saturating_add(1);
                let detail = format!(
                    "barrier permission contract '{}' anchor mismatch: {}",
                    bc.contract_id, mismatch
                );
                let ob = UncheckedObligation::new(
                    "pass3",
                    "pass3.barrier_perm.contract_anchor",
                    &ir.unit_id,
                )
                .audit_empty_opaque([])
                .inherit_verified_vacuity(vac, false)?
                .verify_structural(true, dispatcher, detail.clone())?;
                obligations.push(ob);
                stats.decisions.push(BarrierEpochDecision {
                    epoch_id: 0,
                    shared_id: "*".to_string(),
                    entry_barrier_id: Some(mismatch.anchor_id.clone()),
                    barrier_sync_verified: false,
                    strategy: "contract_anchor_mismatch".to_string(),
                    perm_conservation_verified: false,
                    pairwise_queries_baseline: 0,
                    c2_queries_dispatched: 1,
                    pairwise_queries_eliminated: 0,
                    fallback_reason: Some(detail),
                });
                None
            }
        }
    } else {
        None
    };

    // 2. Hard Soundness Gate: Dynamic Barrier Sync Convergence & Semantics Proof
    let traces_aligned = tr_a.dynamic_barriers.len() == tr_b.dynamic_barriers.len();
    let bar_count = tr_a.dynamic_barriers.len().min(tr_b.dynamic_barriers.len());
    let mut sync_outcomes: Vec<SyncBarrierOutcome> = Vec::with_capacity(bar_count);
    let mut candidate_indices: Vec<usize> = Vec::new();

    for r in 0..bar_count {
        stats.dynamic_barriers_inspected = stats.dynamic_barriers_inspected.saturating_add(1);
        let ba = &tr_a.dynamic_barriers[r];
        let bb = &tr_b.dynamic_barriers[r];
        let structurally_aligned = traces_aligned
            && ba.static_block_id == bb.static_block_id
            && ba.static_inst_index == bb.static_inst_index
            && ba.loop_iter_steps == bb.loop_iter_steps
            && ba.loop_iter_nodes.len() == bb.loop_iter_nodes.len()
            && ba.shared_access_cursor == bb.shared_access_cursor;
        if !structurally_aligned {
            stats.dynamic_barriers_sync_rejected =
                stats.dynamic_barriers_sync_rejected.saturating_add(1);
            sync_outcomes.push(SyncBarrierOutcome {
                index: r,
                sync_proven: false,
                diverged_or_skewed: true,
                phase_diverged_before: false,
                reject_reason: Some("dynamic_barrier_trace_misaligned".to_string()),
            });
            continue;
        }
        match barrier_has_workgroup_sync_semantics(ba)
            .and_then(|()| barrier_has_workgroup_sync_semantics(bb))
        {
            Ok(()) => {
                candidate_indices.push(r);
                sync_outcomes.push(SyncBarrierOutcome {
                    index: r,
                    sync_proven: false,
                    diverged_or_skewed: false,
                    phase_diverged_before: false,
                    reject_reason: None,
                });
            }
            Err(reason) => {
                stats.dynamic_barriers_sync_rejected =
                    stats.dynamic_barriers_sync_rejected.saturating_add(1);
                sync_outcomes.push(SyncBarrierOutcome {
                    index: r,
                    sync_proven: false,
                    diverged_or_skewed: false,
                    phase_diverged_before: false,
                    reject_reason: Some(reason.to_string()),
                });
            }
        }
    }

    if let Some(first) = sync_outcomes.iter().position(|s| {
        s.reject_reason.is_some() && tr_a.dynamic_barriers[s.index].is_control_barrier
    }) {
        candidate_indices.retain(|r| *r < first);
        for st in sync_outcomes.iter_mut().skip(first + 1) {
            if st.reject_reason.is_none() {
                stats.dynamic_barriers_sync_rejected += 1;
            }
            st.reject_reason = Some("prior_unverified_control_barrier".into());
            st.phase_diverged_before = true;
        }
    }
    // Batch convergence check across all statically-valid ControlBarriers (1 query in the common safe case)
    let mut batch_proven = false;
    if !candidate_indices.is_empty() {
        let mut batch_roots: Vec<NodeId> = Vec::new();
        let mut batch_disj: Vec<String> = Vec::with_capacity(candidate_indices.len());
        for &r in &candidate_indices {
            let ba = &tr_a.dynamic_barriers[r];
            let bb = &tr_b.dynamic_barriers[r];
            batch_disj.push(build_barrier_convergence_violation(
                dag2,
                ba,
                bb,
                &mut batch_roots,
            ));
        }
        batch_roots.extend(tr_a.tid_nodes);
        batch_roots.extend(tr_b.tid_nodes);
        let sliced = dag2.collect_slice(&batch_roots);
        if sliced.opaque_refs.is_empty() {
            let mut decls = sliced.declarations;
            crate::pass4_equiv::merge_decls(&mut decls, pair_decls);
            let mut asserts = sliced.assertions;
            asserts.extend(tr_a.thread_bounds_assertions.clone());
            asserts.extend(tr_b.thread_bounds_assertions.clone());
            asserts.extend(dag2.relevant_extra_assertions(&decls));
            asserts.extend(pair_conditions.iter().cloned());
            let any_fail = if batch_disj.len() == 1 {
                batch_disj.remove(0)
            } else {
                format!("(or {})", batch_disj.join(" "))
            };
            asserts.push(any_fail);

            let query = SmtQuerySpec::new(
                "p3_c2_sync_batch",
                "pass3",
                "pass3.barrier_perm.dynamic_sync",
                &ir.unit_id,
                decls,
                asserts,
            );
            let clean =
                UncheckedObligation::new("pass3", "pass3.barrier_perm.dynamic_sync", &ir.unit_id)
                    .audit_empty_opaque([]);
            match clean
                .inherit_verified_vacuity(vac, false)?
                .verify_with_solver(&query, dispatcher)
            {
                Ok(verified) => {
                    batch_proven = true;
                    for &r in &candidate_indices {
                        if let Some(st) = sync_outcomes.get_mut(r) {
                            st.sync_proven = true;
                        }
                    }
                    stats.dynamic_barriers_sync_proven = stats
                        .dynamic_barriers_sync_proven
                        .saturating_add(candidate_indices.len() as u64);
                    let prov = candidate_indices
                        .first()
                        .and_then(|&r| tr_a.dynamic_barriers.get(r))
                        .map(|b| b.provenance.clone())
                        .unwrap_or_default();
                    obligations.push(
                        verified
                            .bind_provenance(
                                prov,
                                Some(format!(
                                    "all {} dynamic workgroup barrier instance(s) proven full-group convergent with aligned loop iterations",
                                    candidate_indices.len()
                                )),
                            )
                            .finalize()
                            .into_receipt(),
                    );
                }
                Err(Ok(_)) => {
                    // Pinpoint individually below
                }
                Err(Err(e)) => return Err(PassError::Smt(e)),
            }
        }
    }

    if !batch_proven && !candidate_indices.is_empty() {
        let mut phase_diverged = false;
        for &r in &candidate_indices {
            let ba = &tr_a.dynamic_barriers[r];
            let bb = &tr_b.dynamic_barriers[r];
            if phase_diverged {
                stats.dynamic_barriers_sync_rejected =
                    stats.dynamic_barriers_sync_rejected.saturating_add(1);
                if let Some(st) = sync_outcomes.get_mut(r) {
                    st.sync_proven = false;
                    st.phase_diverged_before = true;
                    st.reject_reason = Some("prior_dynamic_barrier_phase_diverged".to_string());
                }
                continue;
            }

            let mut roots = Vec::new();
            let conv_viol = build_barrier_convergence_violation(dag2, ba, bb, &mut roots);
            roots.extend(tr_a.tid_nodes);
            roots.extend(tr_b.tid_nodes);
            let sliced = dag2.collect_slice(&roots);
            if !sliced.opaque_refs.is_empty() {
                stats.dynamic_barriers_sync_rejected =
                    stats.dynamic_barriers_sync_rejected.saturating_add(1);
                phase_diverged = true;
                if let Some(st) = sync_outcomes.get_mut(r) {
                    st.reject_reason = Some("opaque_barrier_reach_or_iter".to_string());
                }
                continue;
            }

            let mut decls = sliced.declarations;
            crate::pass4_equiv::merge_decls(&mut decls, pair_decls);
            let mut asserts = sliced.assertions;
            asserts.extend(tr_a.thread_bounds_assertions.clone());
            asserts.extend(tr_b.thread_bounds_assertions.clone());
            asserts.extend(dag2.relevant_extra_assertions(&decls));
            asserts.extend(pair_conditions.iter().cloned());
            asserts.push(conv_viol);

            let conv_q = SmtQuerySpec::new(
                format!("p3_c2_sync_conv_{r}"),
                "pass3",
                "pass3.barrier_perm.dynamic_sync",
                &ir.unit_id,
                decls,
                asserts,
            );
            let conv_clean =
                UncheckedObligation::new("pass3", "pass3.barrier_perm.dynamic_sync", &ir.unit_id)
                    .audit_empty_opaque([]);
            match conv_clean
                .inherit_verified_vacuity(vac, false)?
                .verify_with_solver(&conv_q, dispatcher)
            {
                Ok(_) => {
                    stats.dynamic_barriers_sync_proven =
                        stats.dynamic_barriers_sync_proven.saturating_add(1);
                    if let Some(st) = sync_outcomes.get_mut(r) {
                        st.sync_proven = true;
                    }
                }
                Err(Ok(NonProvenOutcome::Violation { .. })) => {
                    stats.dynamic_barriers_sync_rejected =
                        stats.dynamic_barriers_sync_rejected.saturating_add(1);
                    // Distinguish genuine thread divergence / cross-iteration skew from benign uniform skip
                    let mut div_roots = Vec::new();
                    let div_viol =
                        build_barrier_divergence_or_skew_violation(dag2, ba, bb, &mut div_roots);
                    div_roots.extend(tr_a.tid_nodes);
                    div_roots.extend(tr_b.tid_nodes);
                    let div_sliced = dag2.collect_slice(&div_roots);
                    let mut div_decls = div_sliced.declarations;
                    crate::pass4_equiv::merge_decls(&mut div_decls, pair_decls);
                    let mut div_asserts = div_sliced.assertions;
                    div_asserts.extend(tr_a.thread_bounds_assertions.clone());
                    div_asserts.extend(tr_b.thread_bounds_assertions.clone());
                    div_asserts.extend(dag2.relevant_extra_assertions(&div_decls));
                    div_asserts.extend(pair_conditions.iter().cloned());
                    if group_size > 1 {
                        div_asserts.push(diff_tid.clone());
                    }
                    div_asserts.push(div_viol);

                    let div_q = SmtQuerySpec::new(
                        format!("p3_c2_sync_div_{r}"),
                        "pass3",
                        "pass3.barrier_perm.dynamic_sync",
                        &ir.unit_id,
                        div_decls,
                        div_asserts,
                    );
                    let div_clean = UncheckedObligation::new(
                        "pass3",
                        "pass3.barrier_perm.dynamic_sync",
                        &ir.unit_id,
                    )
                    .audit_empty_opaque([]);
                    match div_clean
                        .inherit_verified_vacuity(vac, false)?
                        .verify_with_solver(&div_q, dispatcher)
                    {
                        Err(Ok(non_proven @ NonProvenOutcome::Violation { .. })) => {
                            phase_diverged = true;
                            if let Some(st) = sync_outcomes.get_mut(r) {
                                st.diverged_or_skewed = true;
                                st.reject_reason =
                                    Some("divergent_or_cross_iter_skewed_barrier".to_string());
                            }
                            let mut extra = BTreeMap::new();
                            extra.insert("dynamic_barrier_id".to_string(), json!(ba.dynamic_id));
                            extra.insert("block_id".to_string(), json!(ba.static_block_id));
                            extra.insert("loop_depth".to_string(), json!(ba.loop_nesting_depth));
                            extra.insert(
                                "reason".to_string(),
                                json!("threads diverge or arrive at different loop iterations of barrier"),
                            );
                            let cx = Some(merge_counterexample_fields(non_proven.outcome(), extra));
                            obligations.push(non_proven.into_receipt(
                                cx,
                                ba.provenance.clone(),
                                Some(format!(
                                    "dynamic barrier '{}' failed workgroup convergence (thread skip or cross-iteration skew)",
                                    ba.dynamic_id
                                )),
                            ));
                        }
                        Ok(_) => {
                            // Uniformly guarded barrier: not divergent, simply refuse permission redistribution
                            if let Some(st) = sync_outcomes.get_mut(r) {
                                st.reject_reason =
                                    Some("uniform_conditional_barrier_skip".to_string());
                            }
                        }
                        Err(Ok(_)) => {
                            phase_diverged = true;
                            if let Some(st) = sync_outcomes.get_mut(r) {
                                st.reject_reason = Some("sync_check_unresolved".to_string());
                            }
                        }
                        Err(Err(e)) => return Err(PassError::Smt(e)),
                    }
                }
                Err(Ok(_)) => {
                    stats.dynamic_barriers_sync_rejected =
                        stats.dynamic_barriers_sync_rejected.saturating_add(1);
                    phase_diverged = true;
                    if let Some(st) = sync_outcomes.get_mut(r) {
                        st.reject_reason = Some("sync_check_unresolved".to_string());
                    }
                }
                Err(Err(e)) => return Err(PassError::Smt(e)),
            }
        }
    }

    // 3. Partition shared accesses ONLY at sync-proven barriers
    let sync_proven_barriers: Vec<&DynamicBarrierEvent> = sync_outcomes
        .iter()
        .filter(|s| s.sync_proven)
        .filter_map(|s| tr_a.dynamic_barriers.get(s.index))
        .collect();

    // Unproven ControlBarriers that happened BEFORE any phase divergence can still act as
    // exact conditional guards in 2-Safety fallback (MemoryBarriers & post-divergence barriers never do!).
    let mut unproven_control_barriers: Vec<UnprovenBarrierGuard> = Vec::new();
    for st in &sync_outcomes {
        if st.sync_proven || st.phase_diverged_before {
            continue;
        }
        let (Some(ba), Some(bb)) = (
            tr_a.dynamic_barriers.get(st.index),
            tr_b.dynamic_barriers.get(st.index),
        ) else {
            continue;
        };
        if st.reject_reason.as_deref() == Some("uniform_conditional_barrier_skip") {
            unproven_control_barriers.push((
                ba.shared_access_cursor,
                ba.active_node,
                bb.active_node,
                ba.loop_iter_nodes.clone(),
                bb.loop_iter_nodes.clone(),
            ));
        }
    }

    if let Some(bound) = &bound_contract {
        for st in sync_outcomes.iter().filter(|s| !s.sync_proven) {
            if let Some(b) = tr_a.dynamic_barriers.get(st.index) {
                if bound.by_ordinal.contains_key(&b.static_barrier_ordinal) {
                    obligations.push(coverage_unknown(
                        &ir.unit_id,
                        &format!(
                            "contract at {} requires a convergent workgroup barrier",
                            b.dynamic_id
                        ),
                    ));
                }
            }
        }
    }
    // Optional symmetry coalescing (only if enable_symmetry is also active)
    let mut coalesced_duplicate_sites = 0u64;
    let coalesced = flags.enable_symmetry.then(|| {
        (
            coalesce_at_barriers(
                &tr_a.shared_accesses,
                tr_a.dynamic_barriers.iter().map(|b| b.shared_access_cursor),
            ),
            coalesce_at_barriers(
                &tr_b.shared_accesses,
                tr_b.dynamic_barriers.iter().map(|b| b.shared_access_cursor),
            ),
        )
    });
    fn indexed(events: &[SharedAccessEvent]) -> Vec<IndexedSharedAccess<'_>> {
        events.iter().enumerate().map(|(i, e)| (e, i)).collect()
    }
    let (accesses_a, accesses_b) = match &coalesced {
        Some(((a, n), (b, _))) if a.iter().map(|(_, i)| i).eq(b.iter().map(|(_, i)| i)) => {
            coalesced_duplicate_sites = *n;
            (
                a.iter().map(|(e, i)| (e, *i)).collect(),
                b.iter().map(|(e, i)| (e, *i)).collect(),
            )
        }
        _ => (
            indexed(&tr_a.shared_accesses),
            indexed(&tr_b.shared_accesses),
        ),
    };

    // Map each shared access to its C2 sync-proven epoch
    let c2_epoch_of_cursor = |cursor: usize| -> usize {
        sync_proven_barriers
            .iter()
            .take_while(|b| b.shared_access_cursor <= cursor)
            .count()
    };

    let mut buckets_a: BTreeMap<(String, usize), Vec<IndexedSharedAccess>> = BTreeMap::new();
    let mut buckets_b: BTreeMap<(String, usize), Vec<IndexedSharedAccess>> = BTreeMap::new();
    for (acc, orig_idx) in accesses_a {
        let ep = c2_epoch_of_cursor(orig_idx);
        buckets_a
            .entry((acc.shared_id.clone(), ep))
            .or_default()
            .push((acc, orig_idx));
    }
    for (acc, orig_idx) in accesses_b {
        let ep = c2_epoch_of_cursor(orig_idx);
        buckets_b
            .entry((acc.shared_id.clone(), ep))
            .or_default()
            .push((acc, orig_idx));
    }

    // Ensure any shared_id/epoch referenced by a bound contract (even read-only or write-free)
    // is still checked for fractional permission conservation!
    let mut all_keys: BTreeSet<(String, usize)> = buckets_a.keys().cloned().collect();
    if let Some(bound) = &bound_contract {
        for sid in bound.shared_id_map.values() {
            if !bound.entry_permissions.is_empty() {
                all_keys.insert((sid.clone(), 0));
            }
            for (ep_idx, sb) in sync_proven_barriers.iter().enumerate() {
                if let Some(br) = bound.by_ordinal.get(&sb.static_barrier_ordinal) {
                    if !br.rule.pre_permissions.is_empty() {
                        all_keys.insert((sid.clone(), ep_idx));
                    }
                    if !br.rule.post_permissions.is_empty() {
                        all_keys.insert((sid.clone(), ep_idx + 1));
                    }
                }
            }
        }
    }

    // 4. Three-tier verification per `(shared_id, c2_epoch_id)`
    let auto_query = |query_id: String, conflicts: &[(AccessSite, AccessSite)]| {
        let mut roots = Vec::new();
        let mut conflict_disj = Vec::new();
        for &((ra, ia, la), (rb, ib, lb)) in conflicts {
            roots.extend([ra, ia, rb, ib]);
            conflict_disj.push(smt_expr::and([
                dag2.name(ra).to_owned(),
                dag2.name(rb).to_owned(),
                la.overlaps(dag2.name(ia), lb, dag2.name(ib)),
            ]));
        }
        roots.extend(tr_a.tid_nodes);
        roots.extend(tr_b.tid_nodes);
        let sliced = dag2.collect_slice(&roots);
        if sliced.opaque_refs.is_empty() && !conflict_disj.is_empty() {
            let mut decls = sliced.declarations;
            crate::pass4_equiv::merge_decls(&mut decls, pair_decls);
            let mut asserts = sliced.assertions;
            asserts.extend(tr_a.thread_bounds_assertions.clone());
            asserts.extend(tr_b.thread_bounds_assertions.clone());
            asserts.extend(dag2.relevant_extra_assertions(&decls));
            asserts.extend(pair_conditions.iter().cloned());
            asserts.push(diff_tid.clone());
            let any_conflict = if conflict_disj.len() == 1 {
                conflict_disj.remove(0)
            } else {
                smt_expr::balanced_or(&conflict_disj)
            };
            asserts.push(any_conflict);

            Some(SmtQuerySpec::new(
                query_id,
                "pass3",
                "pass3.race.workgroup",
                &ir.unit_id,
                decls,
                asserts,
            ))
        } else {
            None
        }
    };
    let mut auto_proven_cache: BTreeSet<AutoEpochSignature> = BTreeSet::new();

    let mut batch_charge = 0;
    if barrier_contract.is_none()
        && all_keys.len() >= 3
        && sync_outcomes.iter().all(|s| s.sync_proven)
    {
        let signatures: BTreeSet<_> = buckets_a
            .iter()
            .filter_map(|(key, ea)| {
                let eb = buckets_b.get(key)?;
                if !ea.iter().any(|(a, _)| a.is_write)
                    || ea
                        .iter()
                        .chain(eb)
                        .any(|(a, _)| a.is_atomic || a.byte_layout.is_none())
                    || ea.iter().any(|(a, _)| {
                        classify_auto_index_template(dag2, a.index_node, tr_a.tid_nodes).is_none()
                    })
                {
                    return None;
                }
                Some(auto_signature(&key.0, ea, eb))
            })
            .collect();
        if signatures.len() > 1 {
            // Each disjunct is an ordered, same-binding conflict within a verified epoch.
            // UNSAT of their union proves every constituent. SAT/opaque falls back per epoch.
            let pairs: Vec<_> = signatures
                .iter()
                .flat_map(|(_, p)| p.iter().copied())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            if let Some(query) = auto_query("p3_c2_auto_batch".into(), &pairs) {
                let clean = UncheckedObligation::new("pass3", "pass3.race.workgroup", &ir.unit_id)
                    .audit_empty_opaque([])
                    .inherit_verified_vacuity(vac, false)?;
                match clean.verify_with_solver(&query, dispatcher) {
                    Ok(proof) => {
                        obligations.push(proof.bind_provenance(Vec::new(), Some(format!(
                            "ordered byte-overlap refutation across {} distinct epoch footprints", signatures.len())))
                            .finalize().into_receipt());
                        auto_proven_cache = signatures;
                        batch_charge = 1;
                    }
                    Err(Ok(_)) => {}
                    Err(Err(error)) => return Err(PassError::Smt(error)),
                }
            }
        }
    }
    for (shared_id, c2_epoch_id) in all_keys {
        let ep_a = buckets_a
            .get(&(shared_id.clone(), c2_epoch_id))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let ep_b = buckets_b
            .get(&(shared_id.clone(), c2_epoch_id))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let epoch_dispatch_start = dispatcher.solve_calls();
        let baseline_pairs = count_baseline_pairs(
            ep_a,
            ep_b,
            contract.is_some() || !pair_conditions.is_empty(),
            true,
        );
        let baseline_count = baseline_pairs.len() as u64;
        let has_writes = baseline_count > 0;
        let entry_barrier = if c2_epoch_id == 0 {
            None
        } else {
            sync_proven_barriers.get(c2_epoch_id - 1).copied()
        };
        let exit_barrier = sync_proven_barriers.get(c2_epoch_id).copied();
        let entry_barrier_id = entry_barrier
            .map(|b| b.dynamic_id.clone())
            .or_else(|| exit_barrier.map(|b| format!("pre:{}", b.dynamic_id)));
        let shared_name = ep_a
            .first()
            .map(|(a, _)| a.shared_name.clone())
            .or_else(|| ir.shared_by_id(&shared_id).map(|s| s.name.clone()))
            .unwrap_or_else(|| shared_id.clone());

        let mut grant_sets = Vec::new();
        if let Some(bound) = &bound_contract {
            let entry = (c2_epoch_id == 0).then_some((bound.entry_permissions.as_slice(), None));
            let post = entry_barrier.and_then(|b| {
                bound
                    .by_ordinal
                    .get(&b.static_barrier_ordinal)
                    .map(|r| (r.rule.post_permissions.as_slice(), Some(b)))
            });
            let pre = exit_barrier.and_then(|b| {
                bound
                    .by_ordinal
                    .get(&b.static_barrier_ordinal)
                    .map(|r| (r.rule.pre_permissions.as_slice(), Some(b)))
            });
            for (grants, site) in [entry, post, pre].into_iter().flatten() {
                let grants: Vec<_> = grants
                    .iter()
                    .filter(|g| bound.shared_id_map.get(&g.shared) == Some(&shared_id))
                    .collect();
                if grants.is_empty() {
                    continue;
                }
                let iters = site.map_or(&[][..], |b| b.loop_iter_nodes.as_slice());
                if !grant_sets
                    .iter()
                    .any(|(prior, _, nodes)| prior == &grants && nodes == &iters)
                {
                    grant_sets.push((grants, site, iters));
                }
            }
        }
        if !has_writes && grant_sets.is_empty() {
            continue;
        }

        stats.epochs_analyzed = stats.epochs_analyzed.saturating_add(1);
        stats.pairwise_queries_baseline = stats
            .pairwise_queries_baseline
            .saturating_add(baseline_count);

        // Tier (b): Bound Barrier Permission Contract (JSON or //@ barrier_pre/post comment)
        let mut contract_failed = false;
        if let Some(bound) = &bound_contract {
            for (grants, site, _) in &grant_sets {
                if flags.enable_k_induction
                    && site.is_some_and(|b| !b.loop_iter_steps.is_empty())
                    && grants.iter().any(|g| {
                        g.guard.as_ref().is_some_and(|s| s.contains("iter"))
                            || match &g.footprint {
                                PermFootprintSpec::Single { index } => index.contains("iter"),
                                PermFootprintSpec::Range { base, .. } => base.contains("iter"),
                                PermFootprintSpec::AllSlots => false,
                            }
                    })
                {
                    obligations.push(coverage_unknown(
                        &ir.unit_id,
                        "symbolic loop round in explicit permission contract",
                    ));
                    contract_failed = true;
                    continue;
                }
                let compiled = match compile_grants_for_shared(
                    grants,
                    &bound.shared_id_map,
                    &shared_id,
                    group_size,
                ) {
                    Ok(c) => c,
                    Err(reason) => {
                        obligations.push(coverage_unknown(&ir.unit_id, &reason));
                        contract_failed = true;
                        continue;
                    }
                };
                let result = verify_contract_epoch_permissions(
                    ir,
                    dag2,
                    tr_a,
                    &shared_id,
                    &shared_name,
                    c2_epoch_id,
                    *site,
                    ep_a,
                    &compiled,
                    bound.source_kind,
                    pair_decls,
                    pair_conditions,
                    vac,
                    dispatcher,
                    has_writes,
                )?;
                match result {
                    ContractEpochOutcome::Proven(receipt) => obligations.push(receipt),
                    ContractEpochOutcome::ConservationViolated(receipt) => {
                        obligations.push(receipt);
                        stats.perm_conservation_failures += 1;
                        contract_failed = true;
                    }
                    ContractEpochOutcome::Fallback(reason) => {
                        obligations.push(coverage_unknown(&ir.unit_id, &reason));
                        contract_failed = true;
                    }
                }
            }
            if !grant_sets.is_empty() && !contract_failed {
                let strategy = match bound.source_kind {
                    BarrierContractSourceKind::Json => {
                        stats.contract_json_hits += 1;
                        "contract_json"
                    }
                    BarrierContractSourceKind::ShaderComment => {
                        stats.contract_comment_hits += 1;
                        "contract_comment"
                    }
                };
                stats.perm_redistributions_applied += u64::from(c2_epoch_id > 0);
                let dispatched = dispatcher.solve_calls() - epoch_dispatch_start;
                let eliminated = baseline_count.saturating_sub(dispatched);
                stats.pairwise_queries_eliminated += eliminated;
                stats.decisions.push(BarrierEpochDecision {
                    epoch_id: c2_epoch_id,
                    shared_id,
                    entry_barrier_id,
                    barrier_sync_verified: true,
                    strategy: strategy.into(),
                    perm_conservation_verified: true,
                    pairwise_queries_baseline: baseline_count,
                    c2_queries_dispatched: dispatched,
                    pairwise_queries_eliminated: eliminated,
                    fallback_reason: None,
                });
                continue;
            }
        }
        if !has_writes {
            continue;
        }

        // Tier (a): Fast-Path Automatic Fractional Permission Inference
        let has_atomic = ep_a.iter().any(|(a, _)| a.is_atomic);
        let has_interleaved_unproven_barrier =
            ep_a.first()
                .zip(ep_a.last())
                .is_some_and(|((_, first_idx), (_, last_idx))| {
                    sync_outcomes
                        .iter()
                        .filter(|s| !s.sync_proven)
                        .filter_map(|s| tr_a.dynamic_barriers.get(s.index))
                        .any(|b| {
                            *first_idx < b.shared_access_cursor
                                && b.shared_access_cursor <= *last_idx
                        })
                });

        let auto_template_ok = stats.contract_anchor_mismatches == 0
            && !contract_failed
            && ep_a
                .iter()
                .chain(ep_b)
                .all(|(a, _)| a.byte_layout.is_some())
            && !has_atomic
            && !has_interleaved_unproven_barrier
            && ep_a.len() == ep_b.len();
        let mut template_label: Option<&'static str> = None;
        if auto_template_ok {
            let mut all_ok = true;
            for (acc, _) in ep_a {
                if let Some(lbl) =
                    classify_auto_index_template(dag2, acc.index_node, tr_a.tid_nodes)
                {
                    if template_label.is_none() || lbl == "xor_butterfly" {
                        template_label = Some(lbl);
                    }
                } else {
                    all_ok = false;
                    break;
                }
            }
            if !all_ok {
                template_label = None;
            }
        }

        if let Some(tpl) = template_label {
            // Use the complete ordered product, including both directions under asymmetric premises.
            let sig = auto_signature(&shared_id, ep_a, ep_b);

            // Epoch proof reuse when an identical `(shared_id, footprint_nodes)` signature was
            // already certified UNSAT in an earlier sync-proven epoch of the same DAG!
            if auto_proven_cache.contains(&sig) {
                let charged = std::mem::take(&mut batch_charge);
                let eliminated = baseline_count.saturating_sub(charged);
                stats.auto_fast_path_hits = stats.auto_fast_path_hits.saturating_add(1);
                if c2_epoch_id > 0 {
                    stats.perm_redistributions_applied =
                        stats.perm_redistributions_applied.saturating_add(1);
                }
                stats.pairwise_queries_eliminated =
                    stats.pairwise_queries_eliminated.saturating_add(eliminated);
                stats.decisions.push(BarrierEpochDecision {
                    epoch_id: c2_epoch_id,
                    shared_id: shared_id.clone(),
                    entry_barrier_id,
                    barrier_sync_verified: true,
                    strategy: format!("auto_fast_path_reuse:{tpl}"),
                    perm_conservation_verified: true,
                    pairwise_queries_baseline: baseline_count,
                    c2_queries_dispatched: charged,
                    pairwise_queries_eliminated: eliminated,
                    fallback_reason: None,
                });
                continue;
            }

            // Build 1 unified epoch permission conservation SMT query:
            // Every write claims π = 1, every read claims π = 1/W.
            // Conservation fails iff ∃ tid_a != tid_b hitting same slot with (W,W) or (W,R).
            if let Some(auto_query) =
                auto_query(format!("p3_c2_auto_{shared_id}_ep{c2_epoch_id}"), &sig.1)
            {
                let clean = UncheckedObligation::new("pass3", "pass3.race.workgroup", &ir.unit_id)
                    .audit_empty_opaque([]);
                let prov = ep_a
                    .first()
                    .map(|(a, _)| a.provenance.clone())
                    .unwrap_or_default();
                match clean
                    .inherit_verified_vacuity(vac, false)?
                    .verify_with_solver(&auto_query, dispatcher)
                {
                    Ok(verified) => {
                        auto_proven_cache.insert(sig);
                        obligations.push(
                            verified
                                .bind_provenance(
                                    prov,
                                    Some(format!(
                                        "Barrier permission fast path ({tpl}) fractional permission conservation verified on '{shared_name}' epoch {c2_epoch_id}"
                                    )),
                                )
                                .finalize()
                                .into_receipt(),
                        );
                        stats.auto_fast_path_hits = stats.auto_fast_path_hits.saturating_add(1);
                        if c2_epoch_id > 0 {
                            stats.perm_redistributions_applied =
                                stats.perm_redistributions_applied.saturating_add(1);
                        }
                        let eliminated = baseline_count.saturating_sub(1);
                        stats.pairwise_queries_eliminated =
                            stats.pairwise_queries_eliminated.saturating_add(eliminated);
                        stats.decisions.push(BarrierEpochDecision {
                            epoch_id: c2_epoch_id,
                            shared_id: shared_id.clone(),
                            entry_barrier_id,
                            barrier_sync_verified: true,
                            strategy: format!("auto_fast_path:{tpl}"),
                            perm_conservation_verified: true,
                            pairwise_queries_baseline: baseline_count,
                            c2_queries_dispatched: 1,
                            pairwise_queries_eliminated: eliminated,
                            fallback_reason: None,
                        });
                        continue;
                    }
                    Err(Ok(NonProvenOutcome::Violation { .. })) => {
                        // Permission sum > 1 detected: fall through to Tier (c) to pinpoint exact conflicting pair(s)
                        stats.perm_conservation_failures =
                            stats.perm_conservation_failures.saturating_add(1);
                    }
                    Err(Ok(_)) => {
                        // Solver unknown/timeout: fail-closed fallback to Tier (c)
                    }
                    Err(Err(e)) => return Err(PassError::Smt(e)),
                }
            }
        }

        // Tier (c): Fail-Closed Fallback to 2-Safety Pairwise SMT
        stats.fallback_2safety_epochs = stats.fallback_2safety_epochs.saturating_add(1);
        let fallback_reason = if contract_failed {
            "contract_permissions_unverified"
        } else if has_atomic {
            "atomic_access_present"
        } else if has_interleaved_unproven_barrier {
            "unproven_or_diverged_barrier_in_epoch"
        } else if template_label.is_some() {
            "auto_perm_conservation_failed_pinpointing_race"
        } else {
            "unsupported_index_template_or_opaque"
        };
        let (fb_obs, fb_syms, _fb_q) = run_2safety_fallback_for_epoch(
            ir,
            dag2,
            tr_a,
            tr_b,
            contract,
            pair_decls,
            pair_conditions,
            vac,
            dispatcher,
            flags,
            ep_a,
            ep_b,
            &unproven_control_barriers,
            c2_epoch_id,
        )?;
        obligations.extend(fb_obs);
        sym_decisions.extend(fb_syms);
        stats.decisions.push(BarrierEpochDecision {
            epoch_id: c2_epoch_id,
            shared_id,
            entry_barrier_id,
            barrier_sync_verified: !has_interleaved_unproven_barrier,
            strategy: "fallback_2safety".to_string(),
            perm_conservation_verified: false,
            pairwise_queries_baseline: baseline_count,
            c2_queries_dispatched: dispatcher.solve_calls() - epoch_dispatch_start,
            pairwise_queries_eliminated: 0,
            fallback_reason: Some(fallback_reason.to_string()),
        });
    }

    Ok(BarrierPermPassOutput {
        obligations,
        stats,
        sym_decisions,
        coalesced_duplicate_sites,
    })
}
