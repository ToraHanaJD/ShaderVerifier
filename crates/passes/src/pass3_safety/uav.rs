//! Two invocations, each with its own arbitrary iteration. Shared-memory
//! epochs and permission certificates never discharge external buffer races.
use super::*;
use crate::symexec::ExecTrace;

#[allow(clippy::too_many_arguments)]
pub(super) fn check(
    ir: &CoreSsaIr,
    dag: &SmtDag,
    a: &ExecTrace,
    b: &ExecTrace,
    ids: &[String],
    decls: &[String],
    premises: &[String],
    partial: bool,
    vac: &VacuityChecked<Sat>,
    dispatcher: &SolverDispatcher,
) -> Result<Vec<ObligationReceipt>, PassError> {
    let distinct = smt_expr::or(
        a.tid_nodes
            .into_iter()
            .zip(b.tid_nodes)
            .map(|(x, y)| format!("(distinct {} {})", dag.name(x), dag.name(y))),
    );
    let mut out = vec![];
    for id in ids.iter().collect::<std::collections::BTreeSet<_>>() {
        if [a, b].iter().any(|t| {
            !t.summarized_uavs.contains(id)
                || !t
                    .buffer_accesses
                    .iter()
                    .any(|e| e.resource_id == *id && e.is_write)
        }) {
            return Ok(vec![crate::barrier_perm::coverage_unknown(
                &ir.unit_id,
                "incomplete UAV race trace",
            )]);
        }
    }
    if a.uav_accesses.len() != b.uav_accesses.len() {
        return Ok(vec![crate::barrier_perm::coverage_unknown(
            &ir.unit_id,
            "unaligned UAV access traces",
        )]);
    }
    for (i, x) in a
        .uav_accesses
        .iter()
        .enumerate()
        .filter(|(_, x)| x.is_write)
    {
        for (j, y) in b.uav_accesses.iter().enumerate() {
            let id = &x.resource_id;
            let same =
                id == &y.resource_id || x.allocation.is_some() && x.allocation == y.allocation;
            if !same || x.epoch != y.epoch || x.is_atomic && y.is_atomic {
                continue;
            }
            // Include plain pairs for summarized loops and append destinations.
            if !x.is_atomic && !y.is_atomic && !ids.contains(id) && a.append_sites.is_empty() {
                continue;
            }
            // A single, statically typed store to one view can be compared
            // in relative bytes. Neither length nor placement occurs in
            // this proof. Check its thread domain independently of the heap.
            let independent = ids.len() == 1
                && ids.contains(id)
                && a.uav_accesses.len() == 1
                && premises.is_empty()
                && decls.is_empty()
                && !partial
                && !x.is_atomic
                && !y.is_atomic
                && x.resource_id == y.resource_id
                && ir
                    .resources
                    .iter()
                    .all(|r| r.id == *id || r.kind == ResourceKind::UniformBuffer)
                && !ir.uses_descriptor_heap();
            let (left, right) = if independent {
                (x.relative, y.relative)
            } else {
                (x.address, y.address)
            };
            let mut roots = vec![x.reach_node, y.reach_node, left, right];
            roots.extend(a.tid_nodes);
            roots.extend(b.tid_nodes);
            let mut slice = dag.collect_slice(&roots);
            let pins = visit_pins(dag, &slice, &[a, b]);
            let rule = "pass3.race.uav";
            let gate = UncheckedObligation::new("pass3", rule, &ir.unit_id);
            let clean = match gate.audit_opaque(&slice.opaque_refs) {
                Ok(c) => c,
                Err(fail) => {
                    out.push(fail.into_receipt(x.provenance.clone()));
                    continue;
                }
            };
            crate::pass4_equiv::merge_decls(&mut slice.declarations, decls);
            let mut asserts = slice.assertions;
            asserts.extend(dag.relevant_extra_assertions(&slice.declarations));
            asserts.extend(premises.iter().cloned());
            asserts.extend(
                a.thread_bounds_assertions
                    .iter()
                    .chain(&b.thread_bounds_assertions)
                    .cloned(),
            );
            asserts.extend([
                distinct.clone(),
                dag.name(x.reach_node).into(),
                dag.name(y.reach_node).into(),
            ]);
            let (p, q) = (dag.name(left), dag.name(right));
            // Ordered unsigned differences avoid overflowing either end.
            let (wx, wy) = (smt_expr::wide(x.bytes), smt_expr::wide(y.bytes));
            asserts.push(format!("(or (and (bvule {p} {q}) (bvult (bvsub {q} {p}) {wx})) (and (bvult {q} {p}) (bvult (bvsub {p} {q}) {wy})))"));
            let query = SmtQuerySpec::new(
                format!("p3_uav_{i}_{j}"),
                "pass3",
                rule,
                &ir.unit_id,
                slice.declarations,
                asserts,
            );
            let checked = if independent && !vac.host_verified() {
                let domain = SmtQuerySpec::new(
                    "uav_thread_domain",
                    "pass3",
                    "pass3.vacuity",
                    &ir.unit_id,
                    a.tid_nodes
                        .into_iter()
                        .chain(b.tid_nodes)
                        .map(|t| format!("(declare-const {} (_ BitVec 32))", dag.name(t)))
                        .collect(),
                    a.thread_bounds_assertions
                        .iter()
                        .chain(&b.thread_bounds_assertions)
                        .cloned()
                        .collect(),
                );
                match clean.verify_vacuity(
                    &VacuityCheckInput {
                        unit_id: ir.unit_id.clone(),
                        variant_id: ir.unit_id.clone(),
                        contract: None,
                        premise_sat_query: domain,
                        host_verified: true,
                        has_conditional_assumptions: false,
                    },
                    dispatcher,
                ) {
                    Ok(v) => v,
                    Err(Ok(fail)) => {
                        out.push(fail.into_receipt(vec![]));
                        continue;
                    }
                    Err(Err(e)) => return Err(PassError::Smt(e)),
                }
            } else {
                clean.inherit_verified_vacuity(vac, false)?
            };
            let receipt = match checked.verify_with_solver(&query, dispatcher) {
                Ok(verified) => verified
                    .bind_provenance(x.provenance.clone(), None)
                    .finalize()
                    .into_receipt(),
                Err(Ok(fail)) => {
                    let fail = confirm_visit(fail, &query, dispatcher, pins)?;
                    let cx = matches!(fail, NonProvenOutcome::Violation { .. }).then(|| {
                        merge_counterexample_fields(
                            fail.outcome(),
                            BTreeMap::from([
                                ("resource".into(), json!(id)),
                                (
                                    "conflict_kind".into(),
                                    json!(if y.is_write {
                                        "write-write"
                                    } else {
                                        "write-read"
                                    }),
                                ),
                            ]),
                        )
                    });
                    fail.into_receipt(
                        cx,
                        x.provenance.clone(),
                        Some("overlapping workgroup UAV accesses".into()),
                    )
                }
                Err(Err(e)) => return Err(PassError::Smt(e)),
            };
            out.push(crate::pass4_equiv::workgroup_result(receipt, partial));
        }
    }
    Ok(out)
}
