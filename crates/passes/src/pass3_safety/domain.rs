use super::*;
use crate::sep_heap::SepHeap;
use crate::symexec::{DomainHazardEvent, ExecTrace};

#[allow(clippy::too_many_arguments)]
pub(super) fn query(
    ir: &CoreSsaIr,
    dag: &SmtDag,
    trace: &ExecTrace,
    hz: &DomainHazardEvent,
    sliced: SlicedDag,
    i: usize,
    suffix: &str,
    contract_sym_decls: &[String],
    contract_premises: &[String],
) -> SmtQuerySpec {
    let mut decls = sliced.declarations;
    for d in contract_sym_decls {
        if !decls.contains(d) {
            decls.push(d.clone());
        }
    }
    let mut asserts = sliced.assertions;
    asserts.extend(dag.relevant_extra_assertions(&decls));
    asserts.extend(contract_premises.iter().cloned());
    asserts.extend(trace.thread_bounds_assertions.iter().cloned());
    asserts.push(dag.name(hz.reach_node).to_owned());
    asserts.push(dag.name(hz.hazard_cond).to_owned());

    SmtQuerySpec::new(
        format!("p3_dom_{}_{i}{suffix}", hz.check_id),
        "pass3",
        &hz.check_id,
        &ir.unit_id,
        decls,
        asserts,
    )
}

// Probe rounding accumulation, then cancellation with three participants.
// Every probe strengthens the full IEEE query. Only SAT can be reused.
pub(super) fn fp_witness(
    query: &SmtQuerySpec,
    dag: &SmtDag,
    trace: &ExecTrace,
    hz: &DomainHazardEvent,
    dispatcher: &SolverDispatcher,
) -> Result<Option<SolverOutcome>, PassError> {
    let Some(probe) = trace
        .fp_orders
        .iter()
        .find(|p| p.orders.different == hz.hazard_cond)
    else {
        return Ok(None);
    };
    let timeout = match dispatcher.config.timeout_ms {
        0 => 5000,
        ms => ms.min(5000),
    };
    for count in [32, 8, 3] {
        if job_deadline_expired() {
            break;
        }
        let mut witness = query.clone();
        witness.query_id.push_str(&format!("_active_{count}"));
        witness
            .assertions
            .push(format!("(= {} #x00000000)", dag.name(probe.lane)));
        // Give the current invocation physical lane zero. Map active
        // peers injectively to the corresponding local invocation index.
        for tid in trace.tid_nodes {
            witness
                .assertions
                .push(format!("(= {} #x00000000)", dag.name(tid)));
        }
        for (i, &flat) in probe.mapping.iter().enumerate() {
            witness.assertions.push(format!(
                "(= {} #x{:08x})",
                dag.name(flat),
                i.saturating_sub(1)
            ));
        }
        for (i, (&a, &v)) in probe.active.iter().zip(&probe.values).enumerate() {
            if i < count {
                witness.assertions.push(dag.name(a).into());
                let bits = if count == 3 {
                    [1.0e20f32, -1.0e20, 1.0][i]
                } else {
                    0.1f32
                }
                .to_bits();
                witness
                    .assertions
                    .push(format!("(= {} ((_ to_fp 8 24) #x{bits:08x}))", dag.name(v)));
            } else {
                witness.assertions.push(format!("(not {})", dag.name(a)));
            }
        }
        let result = dispatcher.solve_with_timeout(&witness, timeout)?;
        if result.status == SolverStatus::Sat {
            return Ok(Some(result));
        }
    }
    Ok(None)
}

pub(super) fn fp_details(
    dag: &SmtDag,
    trace: &ExecTrace,
    hz: &DomainHazardEvent,
    outcome: &SolverOutcome,
    extra: &mut BTreeMap<String, serde_json::Value>,
) {
    if let Some(p) = trace
        .fp_orders
        .iter()
        .find(|p| p.orders.different == hz.hazard_cond)
    {
        for (key, id) in [
            ("tree_balanced", p.orders.balanced),
            ("tree_linear", p.orders.linear),
        ] {
            if let Some(v) = outcome.model.get(dag.name(id)) {
                extra.insert(key.into(), v.to_json_value());
            }
        }
    }
}

// A concrete disjoint allocation is one admissible host layout. SAT in that layout
// witnesses the general hazard. UNSAT in that layout says nothing about aliasing layouts.
#[allow(clippy::too_many_arguments)]
pub(super) fn check_distinct_buffer_witnesses(
    ir: &CoreSsaIr,
    contract: Option<&DomainContract>,
    bound_contract_names: &[String],
    flags: EngineFeatureFlags,
    dispatcher: &SolverDispatcher,
    aliases: &[bool],
    obligations: &mut [ObligationReceipt],
) -> Result<(), PassError> {
    if job_deadline_expired() {
        return Ok(());
    }
    // A concrete snapshot cannot be replaced by a conflicting layout.
    if let Some(heap) = contract.and_then(|dc| dc.resource_heap.as_ref()) {
        let mut allocations = std::collections::BTreeSet::new();
        let bindings = ir.static_bindings(heap);
        if !bindings.consistent(heap)
            || heap.async_replacement
            || !heap.synchronized
            || heap.slots.iter().any(|slot| {
                slot.is_static()
                    && (!slot.initialized
                        || slot.allocation_id.trim().is_empty()
                        || !allocations.insert(&slot.allocation_id))
            })
        {
            return Ok(());
        }
    }
    // Equal numeric slots in different DXIL register classes are distinct
    // bindings. Within a class a slot still denotes just one resource.
    let mut slots = std::collections::BTreeSet::new();
    for r in &ir.resources {
        if matches!(
            r.kind,
            ResourceKind::InputSignature
                | ResourceKind::OutputSignature
                | ResourceKind::PushConstant
        ) || (r.kind == ResourceKind::Other && r.set_or_space == 99)
        {
            continue;
        }
        let class = if ir.producer.name == "sv_dxil_frontend" {
            match r.kind {
                ResourceKind::UniformBuffer => 1,
                ResourceKind::Sampler => 2,
                _ if crate::symexec::static_srv(r) => 3,
                _ => 0,
            }
        } else {
            0
        };
        if !slots.insert((class, r.set_or_space, r.binding_or_slot)) {
            return Ok(());
        }
    }
    let mut dag = SmtDag::new();
    let trace = CoreIrSymExec::execute_entry_with_heap(
        ir,
        &mut dag,
        "single",
        "",
        16,
        flags,
        SymExecSliceTarget::Pass3Safety,
        SepHeap::for_distinct_buffer_witness(),
        contract,
    );
    if !trace.incomplete_control.is_empty() || !trace.pending_deep_loops.is_empty() {
        return Ok(());
    }
    // Rebind symbols against this execution. The distinct heap may change DAG
    // names. Witness pins check non-vacuity, only active clauses constrain inputs.
    let (decls, premises, _) = match contract {
        Some(dc) => {
            // An explicit or previously resolved host binding cannot silently turn
            // into an independent free input if the replay changes read names.
            if bound_contract_names
                .iter()
                .any(|source| !dag.contains_name(source))
            {
                return Ok(());
            }
            crate::pass4_equiv::build_contract_premises(dc, &ir.unit_id, &dag)?
        }
        None => Default::default(),
    };
    for (i, ((ob, &aliased), hz)) in obligations
        .iter_mut()
        .zip(aliases)
        .zip(&trace.domain_hazards)
        .enumerate()
    {
        if !aliased
            || ob.verdict() != Verdict::Unknown
            || ob.check_id != hz.check_id
            || ob.provenance != hz.provenance
        {
            continue;
        }
        let mut roots = vec![hz.hazard_cond, hz.reach_node];
        roots.extend(trace.tid_nodes);
        let sliced = dag.collect_slice(&roots);
        if !sliced.opaque_refs.is_empty() {
            continue;
        }
        let pins = visit_pins(&dag, &sliced, &[&trace]);
        let mut q = query(
            ir,
            &dag,
            &trace,
            hz,
            sliced,
            i,
            "_distinct",
            &decls,
            &premises,
        );
        q.assertions.extend(pins);
        let outcome = match fp_witness(&q, &dag, &trace, hz, dispatcher)? {
            Some(result) => result,
            None => dispatcher.solve(&q)?,
        };
        if outcome.status == SolverStatus::Sat {
            let mut extra = BTreeMap::from([
                ("hazard".into(), json!(hz.detail)),
                ("binding_layout".into(), json!("distinct physical buffers")),
            ]);
            fp_details(&dag, &trace, hz, &outcome, &mut extra);
            let cx = merge_counterexample_fields(&outcome, extra);
            *ob = NonProvenOutcome::Violation {
                pass_id: "pass3".into(),
                check_id: hz.check_id.clone(),
                outcome,
            }
            .into_receipt(
                Some(cx),
                hz.provenance.clone(),
                Some(format!("{} with distinct buffer allocations", hz.detail)),
            );
        }
    }
    Ok(())
}
