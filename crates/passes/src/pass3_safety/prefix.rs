//! Recover only concrete domain violations preceding an unsupported region.
//! No assertion obtained from a truncated program can discharge a safety check.
use super::*;
use crate::symexec::collect_loop_region_blocks;
use std::collections::{BTreeSet, VecDeque};
use std::time::{Duration, Instant};

fn stops_prefix(inst: &IrInst) -> bool {
    matches!(
        inst.op,
        IrOp::WaveOp { .. }
            | IrOp::Call { .. }
            | IrOp::Discard { .. }
            | IrOp::ControlBarrier { .. }
            | IrOp::MemoryBarrier { .. }
            | IrOp::LoadShared { .. }
            | IrOp::StoreShared { .. }
            | IrOp::AtomicShared { .. }
            | IrOp::StoreResource { .. }
            | IrOp::AtomicResource { .. }
            | IrOp::DxilResourceAtomic { .. }
            | IrOp::TextureStore { .. }
            | IrOp::Frontier { .. }
            | IrOp::Opaque {
                has_side_effects: true,
                ..
            }
    )
}

/// A partially reached join is a stop. Only a complete certified loop
/// can carry a backedge and its original PHIs into the prefix.
fn read_only_prefix(ir: &CoreSsaIr) -> Option<CoreSsaIr> {
    if ir.producer.name != "sv_dxil_frontend" || ir.uses_descriptor_heap() {
        return None;
    }
    let entry = ir.entry_function()?;
    if entry.return_type != IrType::Void || !entry.params.is_empty() {
        return None;
    }
    let mut needed = BTreeMap::<&str, BTreeSet<&str>>::new();
    let blocks: BTreeMap<_, _> = entry.blocks.iter().map(|b| (b.id.as_str(), b)).collect();
    let order: Vec<_> = entry.blocks.iter().map(|b| b.id.as_str()).collect();
    for b in &entry.blocks {
        for dst in b.terminator.targets() {
            needed.entry(dst).or_default().insert(&b.id);
        }
    }
    let start = *order.first()?;
    if needed.contains_key(start) {
        return None;
    }
    let mut todo = VecDeque::from([start]);
    let mut reached = BTreeSet::from([start]);
    let mut kept = BTreeMap::new();
    let mut stopped = false;
    while let Some(id) = todo.pop_front() {
        if job_deadline_expired() {
            return None;
        }
        let b = *blocks.get(id)?;
        let mut body = Vec::new();
        if let Some(StructuredControl::LoopMerge { merge_block, .. }) = &b.structured_control {
            // The certificate also checks the unique latch and rejects any
            // edge from outside the region into a non-header block.
            if !crate::k_induction::certificate(ir, entry, b)
                .is_some_and(|c| c.counted.is_some() && !c.nested)
            {
                stopped = true;
                continue;
            }
            body = collect_loop_region_blocks(id, merge_block, &blocks, &order);
            if b.instructions.iter().any(stops_prefix)
                || body.iter().any(|member| {
                    let block = blocks[member];
                    matches!(
                        block.structured_control,
                        Some(StructuredControl::LoopMerge { .. })
                    ) || block.instructions.iter().any(stops_prefix)
                })
            {
                stopped = true;
                continue;
            }
            for &member in &body {
                reached.insert(member);
                kept.insert(member, None);
            }
        } else if let Some(limit) = b.instructions.iter().position(stops_prefix) {
            kept.insert(id, Some(limit));
            stopped = true;
            continue;
        }
        kept.insert(id, None);
        for src in std::iter::once(id).chain(body) {
            for dst in blocks[src].terminator.targets() {
                if kept.contains_key(dst) {
                    continue;
                }
                reached.insert(dst);
                let pending = needed.get_mut(dst)?;
                if !pending.remove(src) {
                    continue;
                }
                // Defer the backedge until the whole loop is checked. All
                // other incoming edges, including bypasses, must be present.
                if pending.is_empty()
                    || matches!(&blocks.get(dst)?.structured_control,
                        Some(StructuredControl::LoopMerge { continue_block, .. })
                        if pending.len() == 1 && pending.contains(continue_block.as_str()))
                {
                    todo.push_back(dst);
                }
            }
        }
    }
    if !stopped && kept.len() == reached.len() {
        return None;
    }
    let mut prefix = ir.clone();
    prefix.functions.retain(|f| f.is_entry);
    let [func] = prefix.functions.as_mut_slice() else {
        return None;
    };
    func.blocks.retain(|b| reached.contains(b.id.as_str()));
    for b in &mut func.blocks {
        match kept.get(b.id.as_str()) {
            Some(None) => {
                if !matches!(
                    b.structured_control,
                    Some(StructuredControl::LoopMerge { .. })
                ) {
                    b.structured_control = None;
                }
                continue;
            }
            Some(Some(n)) => b.instructions.truncate(*n),
            None => {
                b.phis.clear();
                b.instructions.clear();
            }
        }
        b.structured_control = None;
        b.terminator = IrTerminator::Return { value: None };
    }
    validate_core_ir(&prefix).ok()?;
    Some(prefix)
}

#[derive(Default)]
struct PrefixDomain {
    decls: Vec<String>,
    premises: Vec<String>,
    vacuity_model: BTreeMap<String, serde_json::Value>,
}

fn decl_symbol(decl: &str) -> Option<&str> {
    decl.strip_prefix("(declare-const ")?
        .split_whitespace()
        .next()
}

fn smt_tokens(expr: &str) -> impl Iterator<Item = &str> {
    expr.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|tok| !tok.is_empty())
}

impl PrefixDomain {
    /// After non-vacuity of the full contract has been proven, any contract
    /// component whose variables are disjoint from the hazard slice is
    /// independently satisfiable (witnessed by `vacuity_model`). Projecting to
    /// the reachable variable component is equisatisfiable and avoids sending
    /// unrelated FP32/BV constraints into bounded prefix queries.
    fn project(
        &self,
        slice_decls: &[String],
        thread_bounds: &[String],
    ) -> (Vec<String>, Vec<String>) {
        if self.premises.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let host_names: BTreeSet<&str> = self.decls.iter().filter_map(|d| decl_symbol(d)).collect();
        let mut reachable: BTreeSet<&str> =
            slice_decls.iter().filter_map(|d| decl_symbol(d)).collect();
        for bound in thread_bounds {
            for tok in smt_tokens(bound) {
                if host_names.contains(tok) {
                    reachable.insert(tok);
                }
            }
        }
        let clause_vars: Vec<BTreeSet<&str>> = self
            .premises
            .iter()
            .map(|p| smt_tokens(p).filter(|t| host_names.contains(t)).collect())
            .collect();
        let mut keep = vec![false; self.premises.len()];
        let mut changed = true;
        while changed {
            changed = false;
            for (i, vars) in clause_vars.iter().enumerate() {
                if keep[i] {
                    continue;
                }
                if vars.is_empty() || vars.iter().any(|v| reachable.contains(v)) {
                    keep[i] = true;
                    changed = true;
                    for &v in vars {
                        reachable.insert(v);
                    }
                }
            }
        }
        let decls = self
            .decls
            .iter()
            .filter(|d| decl_symbol(d).is_none_or(|name| reachable.contains(name)))
            .cloned()
            .collect();
        let premises = self
            .premises
            .iter()
            .enumerate()
            .filter(|&(i, _)| keep[i])
            .map(|(_, p)| p.clone())
            .collect();
        (decls, premises)
    }
}

/// A canonical witness checks non-vacuity only. The hazard query is free
/// to find any input satisfying the same premises and binding equalities.
fn witnessed_premises(
    ir: &CoreSsaIr,
    dc: &DomainContract,
    dag: &SmtDag,
    trace: &crate::symexec::ExecTrace,
    dispatcher: &SolverDispatcher,
) -> Result<Option<PrefixDomain>, PassError> {
    let (decls, mut premises, names) =
        crate::pass4_equiv::build_contract_premises(dc, &ir.unit_id, dag)?;
    // A post-cut input has no DAG node. Its aliases still denote one scalar.
    let mut aliases = BTreeMap::<&str, (&str, &str)>::new();
    for symbol in &dc.symbols {
        if let (Some(source), Some((name, _))) = (&symbol.binding_source, names.get(&symbol.name)) {
            if let Some((prev, prev_ty)) =
                aliases.insert(source.as_str(), (name.as_str(), symbol.ty.as_str()))
            {
                if prev_ty != symbol.ty.as_str() {
                    return Ok(None);
                }
                if prev != name {
                    premises.push(format!("(= {prev} {name})"));
                }
            }
        }
    }
    let mut vac_decls = decls.clone();
    for &tid in &trace.tid_nodes {
        let decl = format!("(declare-const {} (_ BitVec 32))", dag.name(tid));
        if !vac_decls.contains(&decl) {
            vac_decls.push(decl);
        }
    }
    let mut assertions = trace.thread_bounds_assertions.clone();
    assertions.extend(premises.iter().cloned());
    let Ok(pins) = dc.witness_pins(&names) else {
        return Ok(None);
    };
    assertions.extend(pins);
    if assertions.is_empty() {
        vac_decls.push("(declare-const vac_ok Bool)".into());
        assertions.push("vac_ok".into());
    }
    let input = VacuityCheckInput {
        unit_id: ir.unit_id.clone(),
        variant_id: ir.unit_id.clone(),
        contract: Some(dc.clone()),
        premise_sat_query: SmtQuerySpec::new(
            "pass3_prefix_vacuity",
            "pass3",
            "pass3.vacuity",
            &ir.unit_id,
            vac_decls,
            assertions,
        ),
        host_verified: dc.all_host_verified(&ir.unit_id),
        has_conditional_assumptions: false,
    };
    match UncheckedObligation::new("pass3", "pass3.vacuity", &ir.unit_id)
        .audit_empty_opaque([])
        .verify_vacuity(&input, dispatcher)
    {
        Ok(proof) => Ok(Some(PrefixDomain {
            decls,
            premises,
            vacuity_model: proof
                .vacuity_outcome()
                .model
                .iter()
                .map(|(k, v)| (k.clone(), v.to_json_value()))
                .collect(),
        })),
        Err(Ok(_)) => Ok(None),
        Err(Err(e)) => Err(PassError::Smt(e)),
    }
}

/// A prefix can only add a concrete violation alongside the coverage gap.
pub(super) fn witness(
    ir: &CoreSsaIr,
    contract: Option<&DomainContract>,
    flags: EngineFeatureFlags,
    dispatcher: &SolverDispatcher,
) -> Result<Option<ObligationReceipt>, PassError> {
    let deadline = Instant::now() + Duration::from_millis(3000);
    let deadline = current_job_deadline().map_or(deadline, |job| job.min(deadline));
    let _budget = enter_absolute_job_deadline(Some(deadline));
    if let Some(dc) = contract {
        // Domain validation includes both descriptor heaps.
        if validate_domain_contract(dc).is_err()
            || dc
                .resource_heap
                .as_ref()
                .is_some_and(|heap| !ir.static_bindings(heap).consistent(heap))
        {
            return Ok(None);
        }
    }
    let Some(prefix) = read_only_prefix(ir) else {
        return Ok(None);
    };
    let mut dag = SmtDag::new();
    let trace = CoreIrSymExec::execute_entry_with_heap(
        &prefix,
        &mut dag,
        "single",
        "",
        16,
        EngineFeatureFlags {
            enable_sep_heap: flags.enable_sep_heap,
            disjoint_static_srv_uav: flags.disjoint_static_srv_uav,
            ..Default::default()
        },
        SymExecSliceTarget::Pass3Safety,
        crate::sep_heap::SepHeap::new(),
        contract,
    );
    if trace.budget_exhausted
        || !trace.incomplete_control.is_empty()
        || !trace.pending_deep_loops.is_empty()
        || !trace.unknown_effects.is_empty()
    {
        return Ok(None);
    }
    let host = if let Some(dc) = contract {
        let Some(domain) = witnessed_premises(ir, dc, &dag, &trace, dispatcher)? else {
            return Ok(None);
        };
        domain
    } else {
        PrefixDomain::default()
    };
    let limit = match dispatcher.config.timeout_ms {
        0 => 1000,
        ms => ms.min(1000),
    };
    for (i, hz) in trace
        .domain_hazards
        .iter()
        .enumerate()
        .filter(|(_, hz)| hz.check_id.starts_with("pass3.domain."))
        .take(32)
    {
        if job_deadline_expired() {
            break;
        }
        // The initial solve and any required replay share one allowance.
        let until = Instant::now() + Duration::from_millis(limit);
        let _hazard_budget = enter_absolute_job_deadline(Some(deadline.min(until)));
        let mut roots = vec![hz.hazard_cond, hz.reach_node];
        roots.extend(trace.tid_nodes);
        let sliced = dag.collect_slice(&roots);
        if !sliced.opaque_refs.is_empty() {
            continue;
        }
        let pins = visit_pins(&dag, &sliced, &[&trace]);
        let (rel_decls, rel_premises) =
            host.project(&sliced.declarations, &trace.thread_bounds_assertions);
        let mut q = domain::query(
            ir,
            &dag,
            &trace,
            hz,
            sliced,
            i,
            "_prefix",
            &rel_decls,
            &rel_premises,
        );
        let mut outcome = dispatcher.solve_with_timeout(&q, limit)?;
        if outcome.status == SolverStatus::Sat && !pins.is_empty() {
            q.query_id.push_str("_first_visit");
            q.assertions.extend(pins);
            outcome = dispatcher.solve_with_timeout(&q, limit)?;
        }
        if outcome.status == SolverStatus::Sat {
            let mut extra = BTreeMap::from([
                ("hazard".into(), json!(hz.detail)),
                ("scope".into(), json!("read_only_prefix")),
                ("contract_applied".into(), json!(contract.is_some())),
                ("prefix_event".into(), json!(i)),
            ]);
            for (name, val) in &host.vacuity_model {
                if !outcome.model.contains_key(name) {
                    extra.entry(name.clone()).or_insert_with(|| val.clone());
                }
            }
            let cx = merge_counterexample_fields(&outcome, extra);
            return Ok(Some(
                NonProvenOutcome::Violation {
                    pass_id: "pass3".into(),
                    check_id: hz.check_id.clone(),
                    outcome,
                }
                .into_receipt(
                    Some(cx),
                    hz.provenance.clone(),
                    Some(format!(
                        "{} in reachable read-only prefix with later control unresolved",
                        hz.detail
                    )),
                ),
            ));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_keeps_transitive_components_and_ground_clauses_only() {
        let domain = PrefixDomain {
            decls: vec![
                "(declare-const ubo_x (_ FloatingPoint 8 24))".into(),
                "(declare-const mid (_ FloatingPoint 8 24))".into(),
                "(declare-const view_unused (_ FloatingPoint 8 24))".into(),
            ],
            premises: vec![
                "(fp.geq ubo_x mid)".into(),
                "(fp.geq mid ((_ to_fp 8 24) #x3f800000))".into(),
                "(fp.geq view_unused ((_ to_fp 8 24) #x3f800000))".into(),
                "(= #x00000001 #x00000001)".into(),
            ],
            vacuity_model: BTreeMap::new(),
        };
        let slice_decls = vec!["(declare-const ubo_x (_ FloatingPoint 8 24))".into()];
        let (decls, premises) = domain.project(&slice_decls, &[]);
        assert_eq!(decls.len(), 2);
        assert!(!decls.iter().any(|d| d.contains("view_unused")));
        assert_eq!(premises.len(), 3);
        assert!(!premises.iter().any(|p| p.contains("view_unused")));
    }
}
