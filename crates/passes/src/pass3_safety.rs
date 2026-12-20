mod domain;
mod prefix;
mod uav;
use crate::error::PassError;
use crate::symexec::{CoreIrSymExec, HazardAddress, SymExecSliceTarget};
use crate::symmetry::{
    apply_2safety_symmetry_breaking, coalesce_symmetric_shared_accesses, TwoSafetySymmetryContext,
};
use serde_json::json;
use std::collections::BTreeMap;
use sv_ir::*;
use sv_smt::*;

// Ignoring earlier breaks expands the visit domain. UNSAT on that domain
// is sufficient, but SAT must also hold on a visit with a known prefix.
// Only iterations present in this obligation's slice need confirmation.
pub(crate) fn visit_pins(
    dag: &SmtDag,
    slice: &SlicedDag,
    traces: &[&crate::symexec::ExecTrace],
) -> Vec<String> {
    traces
        .iter()
        .flat_map(|t| &t.break_iterations)
        .filter(|k| slice.visited.contains(k))
        .map(|&k| format!("(= {} #x00000000)", dag.name(k)))
        .chain(
            traces
                .iter()
                .flat_map(|t| &t.vote_witnesses)
                .filter(|(visit, _)| slice.visited.contains(visit))
                .map(|&(_, prefix)| dag.name(prefix).to_owned()),
        )
        .collect()
}

pub(crate) fn confirm_visit(
    result: NonProvenOutcome,
    query: &SmtQuerySpec,
    dispatcher: &SolverDispatcher,
    pins: Vec<String>,
) -> Result<NonProvenOutcome, PassError> {
    if pins.is_empty() || !matches!(result, NonProvenOutcome::Violation { .. }) {
        return Ok(result);
    }
    let mut first = query.clone();
    first.query_id.push_str("_first_visit");
    first.assertions.extend(pins);
    let mut outcome = dispatcher.solve(&first)?;
    let pass_id = first.pass_id;
    let check_id = first.check_id;
    Ok(if outcome.status == SolverStatus::Sat {
        NonProvenOutcome::Violation {
            pass_id,
            check_id,
            outcome,
        }
    } else {
        outcome.model.clear();
        NonProvenOutcome::Unknown {
            pass_id,
            check_id,
            outcome,
        }
    })
}

fn out_of_bounds(index: &str, count: u64) -> String {
    if count > u64::from(u32::MAX) {
        "false".into()
    } else {
        format!("(bvuge {index} #x{count:08x})")
    }
}

/// Pass 3: Memory OOB (`pass3.oob.workgroup` / `pass3.oob.buffer`),
/// 2-Safety Workgroup Data Races (`pass3.race.workgroup`), and FP/Int Domain Safety (`pass3.domain.*`).
pub fn run_pass3_core_ir(
    ir: &CoreSsaIr,
    contract: Option<&DomainContract>,
    dispatcher: &SolverDispatcher,
) -> Result<Vec<ObligationReceipt>, PassError> {
    let (obs, _sep, _sym) =
        run_pass3_core_ir_with_flags(ir, contract, dispatcher, EngineFeatureFlags::default())?;
    Ok(obs)
}

pub struct Pass3S2Output {
    pub obligations: Vec<ObligationReceipt>,
    pub sep_heap_stats: SepHeapReceiptStats,
    pub symmetry_stats: SymmetryReceiptStats,
    pub barrier_perm_stats: BarrierPermReceiptStats,
    pub k_induction_stats: KInductionReceiptStats,
}

/// Pass 3 Safety with feature flags (SepHeap & symmetry breaking).
pub fn run_pass3_core_ir_with_flags(
    ir: &CoreSsaIr,
    contract: Option<&DomainContract>,
    dispatcher: &SolverDispatcher,
    flags: EngineFeatureFlags,
) -> Result<
    (
        Vec<ObligationReceipt>,
        SepHeapReceiptStats,
        SymmetryReceiptStats,
    ),
    PassError,
> {
    let out = run_pass3_core_ir_with_options(ir, contract, None, dispatcher, flags)?;
    Ok((out.obligations, out.sep_heap_stats, out.symmetry_stats))
}

/// Pass 3 Safety with all options (barrier permissions & k-induction).
pub fn run_pass3_core_ir_with_options(
    ir: &CoreSsaIr,
    contract: Option<&DomainContract>,
    barrier_contract: Option<&BarrierContractSet>,
    dispatcher: &SolverDispatcher,
    flags: EngineFeatureFlags,
) -> Result<Pass3S2Output, PassError> {
    let mut sep_stats = if flags.enable_sep_heap {
        SepHeapReceiptStats::enabled_empty()
    } else {
        SepHeapReceiptStats::disabled()
    };
    let mut sym_stats = if flags.enable_symmetry {
        SymmetryReceiptStats::enabled_empty()
    } else {
        SymmetryReceiptStats::disabled()
    };
    let mut barrier_perm_stats = if flags.enable_barrier_perm {
        BarrierPermReceiptStats::enabled_empty()
    } else {
        BarrierPermReceiptStats::disabled()
    };
    let mut k_ind_stats = if flags.enable_k_induction {
        KInductionReceiptStats::enabled_empty()
    } else {
        KInductionReceiptStats::disabled()
    };

    if let Some(gap) = crate::frontier::missing_semantics("pass3", ir, contract) {
        return Ok(Pass3S2Output {
            obligations: vec![gap],
            sep_heap_stats: sep_stats,
            symmetry_stats: sym_stats,
            barrier_perm_stats,
            k_induction_stats: k_ind_stats,
        });
    }
    // Scoped single-lane epoch: run Pass 3A (shared/buffer OOB) + Pass 3C (domain hazards) +
    // single-lane k-induction inside a COI-sliced SmtDag, then drop `dag` and `trace`
    // BEFORE allocating `dag2` for Pass 3B (2-Safety workgroup races) to minimize peak RSS.
    let (
        mut obligations,
        mut dom_obs,
        aliases,
        bound_contract_names,
        mut vac,
        safety_opaques,
        has_single_lane_sites,
        uavs,
        check_uavs,
    ) = {
        let mut dag = SmtDag::new();
        let trace = CoreIrSymExec::execute_entry_with_heap(
            ir,
            &mut dag,
            "single",
            "",
            16,
            flags,
            SymExecSliceTarget::Pass3Safety,
            crate::sep_heap::SepHeap::new(),
            contract,
        );
        if flags.enable_sep_heap {
            sep_stats = trace.sep_heap_stats.clone();
        }

        if let Err(fail) = UncheckedObligation::new("pass3", "pass3.coverage", &ir.unit_id)
            .audit_opaque(&trace.incomplete_control)
        {
            let mut obligations = vec![fail.into_receipt(vec![])];
            if barrier_contract.is_none()
                && !trace.budget_exhausted
                && trace.incomplete_control.first().is_some_and(|r| {
                    r.op_name == "loop"
                        || r.op_name.starts_with("dx.op.wave")
                        || r.op_name.starts_with("dx.op.quad")
                })
            {
                if let Some(witness) = prefix::witness(ir, contract, flags, dispatcher)? {
                    obligations.push(witness);
                }
            }
            return Ok(Pass3S2Output {
                obligations,
                sep_heap_stats: sep_stats,
                symmetry_stats: sym_stats,
                barrier_perm_stats,
                k_induction_stats: k_ind_stats,
            });
        }
        // 1. Vacuity check over thread domain + optional contract premises
        let mut vac_decls = Vec::new();
        let mut vac_asserts = Vec::new();
        for &t in &trace.tid_nodes {
            vac_decls.push(format!("(declare-const {} (_ BitVec 32))", dag.name(t)));
        }
        vac_asserts.extend(trace.thread_bounds_assertions.clone());
        if vac_asserts.is_empty() {
            vac_decls.push("(declare-const vac_ok Bool)".to_string());
            vac_asserts.push("vac_ok".to_string());
        }
        let mut host_verified = true;
        let mut contract_premises = Vec::new();
        let mut contract_sym_decls = Vec::new();
        if let Some(dc) = contract {
            host_verified = dc.all_host_verified(&ir.unit_id);
            let (decls, clauses, names) =
                crate::pass4_equiv::build_contract_premises(dc, &ir.unit_id, &dag)?;
            contract_sym_decls = decls;
            contract_premises = clauses;
            vac_asserts.extend(dc.witness_pins(&names)?);
            for d in &contract_sym_decls {
                if !vac_decls.contains(d) {
                    vac_decls.push(d.clone());
                }
            }
            vac_asserts.extend(contract_premises.clone());
        }

        let vac_q = SmtQuerySpec::new(
            "pass3_vacuity",
            "pass3",
            "pass3.vacuity",
            &ir.unit_id,
            vac_decls,
            vac_asserts,
        );
        let mut vac = match UncheckedObligation::new("pass3", "pass3.vacuity", &ir.unit_id)
            .audit_empty_opaque([])
            .verify_vacuity(
                &VacuityCheckInput {
                    unit_id: ir.unit_id.clone(),
                    variant_id: ir.unit_id.clone(),
                    contract: contract.cloned(),
                    premise_sat_query: vac_q,
                    host_verified,
                    has_conditional_assumptions: false,
                },
                dispatcher,
            ) {
            Ok(v) => v,
            Err(Ok(fail)) => {
                return Ok(Pass3S2Output {
                    obligations: vec![fail.into_contract_receipt(contract)],
                    sep_heap_stats: sep_stats,
                    symmetry_stats: sym_stats,
                    barrier_perm_stats,
                    k_induction_stats: k_ind_stats,
                });
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };

        trace.apply_host_premises(&mut vac);
        let mut single_obs = Vec::new();
        // Slicing away an unsupported intrinsic cannot certify its behavior.
        // Retain independent, modeled violations as separate evidence.
        let unsupported: Vec<_> = ir
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.instructions)
            .filter_map(|inst| {
                let (op, reason) = match &inst.op {
                    IrOp::Opaque {
                        op_name, reason, ..
                    } if op_name.starts_with("dx.op.") => (op_name, reason.as_str()),
                    IrOp::WaveOp {
                        wave_kind,
                        intrinsic: None,
                        ..
                    } if wave_kind.starts_with("dx.op.") => {
                        (wave_kind, "wave semantics not modeled")
                    }
                    _ => return None,
                };
                Some(OpaqueRef {
                    node: inst.result.clone().unwrap_or_default(),
                    op_name: op.clone(),
                    reason: reason.to_owned(),
                })
            })
            .collect();
        if let Err(fail) = UncheckedObligation::new("pass3", "pass3.dxil.coverage", &ir.unit_id)
            .audit_opaque(&unsupported)
        {
            single_obs.push(fail.into_receipt(vec![]));
        }
        let unresolved: Vec<_> = trace
            .unknown_effects
            .iter()
            .filter(|e| e.op_name == "bindless")
            .cloned()
            .collect();
        if let Err(fail) = UncheckedObligation::new("pass3", "pass3.bindless.coverage", &ir.unit_id)
            .audit_opaque(&unresolved)
        {
            single_obs.push(fail.into_receipt(vec![]));
        }
        // A separate, safe access must not hide an unmodeled floor remainder.
        let floor_mod: Vec<_> = trace
            .opaque_nodes
            .iter()
            .filter(|o| o.op_name == "spirv.FMod")
            .cloned()
            .collect();
        if let Err(fail) = UncheckedObligation::new("pass3", "pass3.spirv.coverage", &ir.unit_id)
            .audit_opaque(&floor_mod)
        {
            single_obs.push(fail.into_receipt(vec![]));
        }
        for (name, rule) in [
            ("dxil.resource_atomic", "pass3.dxil.resource_atomic"),
            ("spirv.resource_atomic", "pass3.spirv.resource_atomic"),
            ("atomic_payload", "pass3.atomic.payload"),
            ("atomic_control", "pass3.atomic.dependency"),
        ] {
            let refs: Vec<_> = trace
                .unknown_effects
                .iter()
                .filter(|e| e.op_name == name)
                .cloned()
                .collect();
            if let Err(fail) =
                UncheckedObligation::new("pass3", rule, &ir.unit_id).audit_opaque(&refs)
            {
                single_obs.push(fail.into_receipt(vec![]));
            }
        }

        // Single-lane induction must precede the queries that consume exit invariants.
        if flags.enable_k_induction && !trace.pending_deep_loops.is_empty() {
            let k_out = crate::k_induction::verify_pending_deep_loops_single_lane(
                ir,
                &mut dag,
                &trace,
                &contract_sym_decls,
                &contract_premises,
                &vac,
                dispatcher,
                flags,
            )?;
            if let Err(fail) = UncheckedObligation::new("pass3", "pass3.coverage", &ir.unit_id)
                .audit_opaque(&dag.collect_slice(&[]).opaque_refs)
            {
                return Ok(Pass3S2Output {
                    obligations: vec![fail.into_receipt(vec![])],
                    sep_heap_stats: sep_stats,
                    symmetry_stats: sym_stats,
                    barrier_perm_stats,
                    k_induction_stats: k_out.stats,
                });
            }
            single_obs.extend(k_out.obligations);
            k_ind_stats.merge_from(&k_out.stats);
        }

        // 2. Pass 3A: Workgroup Shared Memory OOB (`pass3.oob.workgroup`)
        let oob_results: Result<Vec<ObligationReceipt>, PassError> =
            crate::try_map_indexed(&trace.shared_accesses, |i, acc| {
                let limit = if flags.enable_barrier_perm
                    || flags.enable_k_induction
                    || acc.is_atomic
                {
                    ir.shared_by_id(&acc.shared_id)
                        .zip(acc.byte_layout)
                        .and_then(|(decl, layout)| crate::symexec::shared_index_limit(decl, layout))
                } else {
                    acc.element_count
                };
                let Some(element_count) = limit else {
                    return Ok(crate::pass1_abi::unknown_shared_extent(
                        "pass3",
                        "pass3.oob.workgroup",
                        &acc.shared_name,
                        acc.provenance.clone(),
                    ));
                };
                let mut roots = vec![acc.index_node, acc.reach_node];
                roots.extend(trace.tid_nodes);
                let sliced = dag.collect_slice(&roots);
                let pins = visit_pins(&dag, &sliced, &[&trace]);

                let gate = UncheckedObligation::new("pass3", "pass3.oob.workgroup", &ir.unit_id);
                let clean = match gate.audit_opaque(&sliced.opaque_refs) {
                    Ok(c) => c,
                    Err(fail) => return Ok(fail.into_receipt(acc.provenance.clone())),
                };

                let mut decls = sliced.declarations;
                for d in &contract_sym_decls {
                    if !decls.contains(d) {
                        decls.push(d.clone());
                    }
                }
                let mut asserts = sliced.assertions;
                asserts.extend(dag.relevant_extra_assertions(&decls));
                asserts.extend(trace.thread_bounds_assertions.clone());
                asserts.extend(contract_premises.clone());
                asserts.push(dag.name(acc.reach_node).to_owned());
                asserts.push(out_of_bounds(dag.name(acc.index_node), element_count));

                let query = SmtQuerySpec::new(
                    format!("p3_oob_wg_{}_{}", acc.shared_id, i),
                    "pass3",
                    "pass3.oob.workgroup",
                    &ir.unit_id,
                    decls,
                    asserts,
                );

                match clean
                    .inherit_verified_vacuity(&vac, false)?
                    .verify_with_solver(&query, dispatcher)
                {
                    Ok(verified) => Ok(verified
                        .bind_provenance(
                            acc.provenance.clone(),
                            Some(format!(
                                "shared '{}' access in bounds (< {})",
                                acc.shared_name, element_count
                            )),
                        )
                        .finalize()
                        .into_receipt()),
                    Err(Ok(non_proven)) => {
                        let non_proven = confirm_visit(non_proven, &query, dispatcher, pins)?;
                        let mut extra = BTreeMap::new();
                        extra.insert("shared_buffer".to_string(), json!(acc.shared_name));
                        extra.insert("element_count".to_string(), json!(element_count));
                        extra.insert(
                            "max_valid".to_string(),
                            json!(element_count.saturating_sub(1)),
                        );
                        if let Some(tid_x) = non_proven
                            .outcome()
                            .model
                            .get(dag.name(trace.tid_nodes[0]))
                            .and_then(|v| v.as_u64())
                        {
                            extra.insert("tid".to_string(), json!(tid_x));
                        }
                        if let Some(idx_v) = non_proven
                            .outcome()
                            .model
                            .get(dag.name(acc.index_node))
                            .and_then(|v| v.as_u64())
                        {
                            extra.insert("index".to_string(), json!(idx_v));
                        }
                        let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                            Some(merge_counterexample_fields(non_proven.outcome(), extra))
                        } else {
                            None
                        };
                        let detail = format!(
                            "workgroup shared memory '{}' OOB (element_count={}, max_valid={})",
                            acc.shared_name,
                            element_count,
                            element_count.saturating_sub(1)
                        );
                        Ok(non_proven.into_receipt(cx, acc.provenance.clone(), Some(detail)))
                    }
                    Err(Err(e)) => Err(PassError::Smt(e)),
                }
            });
        single_obs.extend(oob_results?);

        // 3. Pass 3A-buf: IR and host buffer extents (`pass3.oob.buffer`)
        let buf_results: Result<Vec<ObligationReceipt>, PassError> =
            crate::try_map_indexed(&trace.buffer_accesses, |i, acc| {
                let mut roots = vec![acc.index_node, acc.reach_node];
                roots.extend(acc.view_fits);
                roots.extend(trace.tid_nodes);
                let sliced = dag.collect_slice(&roots);
                let pins = visit_pins(&dag, &sliced, &[&trace]);

                let gate = UncheckedObligation::new("pass3", "pass3.oob.buffer", &ir.unit_id);
                let clean = match gate.audit_opaque(&sliced.opaque_refs) {
                    Ok(c) => c,
                    Err(fail) => return Ok(fail.into_receipt(acc.provenance.clone())),
                };

                let mut declarations = sliced.declarations;
                crate::pass4_equiv::merge_decls(&mut declarations, &contract_sym_decls);
                let mut asserts = sliced.assertions;
                asserts.extend(dag.relevant_extra_assertions(&declarations));
                asserts.extend(contract_premises.clone());
                asserts.extend(trace.thread_bounds_assertions.clone());
                asserts.push(dag.name(acc.reach_node).to_owned());
                asserts.push(acc.out_of_bounds(&dag));

                let query = SmtQuerySpec::new(
                    format!("p3_oob_buf_{}_{}", acc.resource_id, i),
                    "pass3",
                    "pass3.oob.buffer",
                    &ir.unit_id,
                    declarations,
                    asserts,
                );
                match clean
                    .inherit_verified_vacuity(&vac, false)?
                    .verify_with_solver(&query, dispatcher)
                {
                    Ok(verified) => Ok(verified
                        .bind_provenance(acc.provenance.clone(), None)
                        .finalize()
                        .into_receipt()),
                    Err(Ok(non_proven)) => {
                        let non_proven = confirm_visit(non_proven, &query, dispatcher, pins)?;
                        let mut extra = BTreeMap::new();
                        extra.insert("resource".to_string(), json!(acc.resource_name));
                        if let Some(idx) = non_proven.outcome().model.get(dag.name(acc.index_node))
                        {
                            extra.insert("index".to_owned(), json!(idx.as_u64()));
                        }
                        if let Some(max) = acc.element_count.and_then(|n| n.checked_sub(1)) {
                            extra.insert("max_valid".to_string(), json!(max));
                        }
                        let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                            Some(merge_counterexample_fields(non_proven.outcome(), extra))
                        } else {
                            None
                        };
                        Ok(non_proven.into_receipt(cx, acc.provenance.clone(), None))
                    }
                    Err(Err(e)) => Err(PassError::Smt(e)),
                }
            });
        single_obs.extend(buf_results?);

        // 5 (executed now so `dag` and `trace` can be dropped before Pass 3B allocates `dag2`,
        // then appended after Pass 3B to preserve canonical obligation ordering):
        // Pass 3C: FP & Integer Domain Safety (`pass3.domain.*` — covers DualMode_Symbolic!)
        let dom_results: Result<Vec<(ObligationReceipt, bool)>, PassError> =
            crate::try_map_indexed(&trace.domain_hazards, |i, hz| {
                let mut roots = vec![hz.hazard_cond, hz.reach_node];
                roots.extend(trace.tid_nodes);
                let sliced = dag.collect_slice(&roots);
                let pins = visit_pins(&dag, &sliced, &[&trace]);

                let gate = UncheckedObligation::new("pass3", &hz.check_id, &ir.unit_id);
                let clean = match gate.audit_opaque(&sliced.opaque_refs) {
                    Ok(c) => c,
                    Err(fail) => {
                        let alias = fail.opaque_refs.iter().any(|r| {
                            r.op_name == "buffer binding alias"
                                || (r.op_name == "structured binding alias"
                                    && (hz.check_id.starts_with("pass3.domain.")
                                        || hz.check_id == "pass3.wave.fp_associativity"))
                        });
                        return Ok((fail.into_receipt(hz.provenance.clone()), alias));
                    }
                };

                let query = domain::query(
                    ir,
                    &dag,
                    &trace,
                    hz,
                    sliced,
                    i,
                    "",
                    &contract_sym_decls,
                    &contract_premises,
                );
                let checked = clean.inherit_verified_vacuity(&vac, false)?;
                let result = if let Some(outcome) =
                    domain::fp_witness(&query, &dag, &trace, hz, dispatcher)?
                {
                    Err(Ok(NonProvenOutcome::Violation {
                        pass_id: "pass3".into(),
                        check_id: hz.check_id.clone(),
                        outcome,
                    }))
                } else {
                    checked.verify_with_solver(&query, dispatcher)
                };
                let receipt = match result {
                    Ok(verified) => Ok(verified
                        .bind_provenance(
                            hz.provenance.clone(),
                            Some(format!("safe: {}", hz.detail)),
                        )
                        .finalize()
                        .into_receipt()),
                    Err(Ok(non_proven)) => {
                        let non_proven = confirm_visit(non_proven, &query, dispatcher, pins)?;
                        let mut extra = BTreeMap::new();
                        extra.insert("hazard".to_string(), json!(hz.detail));
                        domain::fp_details(&dag, &trace, hz, non_proven.outcome(), &mut extra);
                        if let Some(address) = hz.address {
                            let (key, node) = match address {
                                HazardAddress::ByteOffset(offset) => ("byte_offset", offset),
                                HazardAddress::TableIndex { index, count } => {
                                    extra
                                        .insert("max_valid".into(), json!(count.saturating_sub(1)));
                                    ("index", index)
                                }
                            };
                            if let Some(value) = non_proven.outcome().model.get(dag.name(node)) {
                                extra.insert(key.into(), json!(value.as_u64()));
                            }
                        }
                        let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                            Some(merge_counterexample_fields(non_proven.outcome(), extra))
                        } else {
                            None
                        };
                        Ok(non_proven.into_receipt(
                            cx,
                            hz.provenance.clone(),
                            Some(hz.detail.clone()),
                        ))
                    }
                    Err(Err(e)) => Err(PassError::Smt(e)),
                }?;
                Ok((receipt, false))
            });
        let (dom_obs, aliases): (Vec<_>, Vec<_>) = dom_results?.into_iter().unzip();

        let safety_opaques: Vec<OpaqueRef> = trace
            .opaque_nodes
            .iter()
            .filter(|o| !(o.op_name == "spirv.ImageWrite" && o.reason == "storage_image_write"))
            .cloned()
            .collect();
        let has_single_lane_sites = !trace.shared_accesses.is_empty()
            || !trace.buffer_accesses.is_empty()
            || !trace.domain_hazards.is_empty();

        let bound_contract_names: Vec<String> = contract
            .map(|dc| {
                dc.symbols
                    .iter()
                    .filter_map(|s| {
                        if let Some(src) = s.binding_source.as_deref() {
                            Some(src.to_owned())
                        } else {
                            let san = sanitize_smt_ident(&s.name);
                            dag.contains_name(&san).then_some(san)
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        (
            single_obs,
            dom_obs,
            aliases,
            bound_contract_names,
            vac,
            safety_opaques,
            has_single_lane_sites,
            // Private arrays share the post-loop memory abstraction only.
            trace
                .summarized_uavs
                .into_iter()
                .filter(|id| {
                    !ir.resource_by_id(id)
                        .is_some_and(|r| r.kind == ResourceKind::Other && r.set_or_space == 99)
                })
                .collect::<Vec<_>>(),
            trace.uav_accesses.iter().any(|a| a.is_atomic) || !trace.append_sites.is_empty(),
        )
    };

    if aliases.contains(&true) {
        domain::check_distinct_buffer_witnesses(
            ir,
            contract,
            &bound_contract_names,
            flags,
            dispatcher,
            &aliases,
            &mut dom_obs,
        )?;
    }

    // 4. Pass 3B: Workgroup Data Races (fractional permissions, two-lane fallback, loop induction)
    // Runs in a fresh COI-sliced SmtDag after the single-lane SmtDag has been dropped.
    if check_uavs
        || !uavs.is_empty()
        || (!ir.shared_memory.is_empty() && ir.execution_model.stage == ShaderStage::Cs)
        || (flags.enable_barrier_perm && barrier_contract.is_some())
    {
        let mut dag2 = SmtDag::new();
        let tr_a = CoreIrSymExec::execute_entry_with_heap(
            ir,
            &mut dag2,
            "race_a",
            "a",
            16,
            flags,
            SymExecSliceTarget::Pass3WorkgroupRaces,
            crate::sep_heap::SepHeap::new(),
            contract,
        );
        let tr_b = CoreIrSymExec::execute_entry_with_heap(
            ir,
            &mut dag2,
            "race_b",
            "b",
            16,
            flags,
            SymExecSliceTarget::Pass3WorkgroupRaces,
            crate::sep_heap::SepHeap::new(),
            contract,
        );
        tr_a.apply_host_premises(&mut vac);
        tr_b.apply_host_premises(&mut vac);
        // Each rank is local to one static site in one workgroup epoch.
        // The reach dependencies follow the ranks into each sliced query.
        let diff = smt_expr::or(
            tr_a.tid_nodes
                .into_iter()
                .zip(tr_b.tid_nodes)
                .map(|(x, y)| format!("(distinct {} {})", dag2.name(x), dag2.name(y))),
        );
        for a in &tr_a.append_sites {
            if let Some(b) = tr_b
                .append_sites
                .iter()
                .find(|b| a.shared == b.shared && a.epoch == b.epoch)
            {
                let guard = smt_expr::and([
                    dag2.name(a.reach).into(),
                    dag2.name(b.reach).into(),
                    diff.clone(),
                ]);
                dag2.extra_assertions.push(format!(
                    "(=> {guard} (distinct {} {}))",
                    dag2.name(a.index),
                    dag2.name(b.index)
                ));
            }
        }
        if flags.enable_sep_heap {
            sep_stats.merge_from(&tr_a.sep_heap_stats);
            sep_stats.merge_from(&tr_b.sep_heap_stats);
        }
        if !tr_a.incomplete_control.is_empty() || !tr_b.incomplete_control.is_empty() {
            let mut incomp = tr_a.incomplete_control.clone();
            if incomp.is_empty() {
                incomp.extend(tr_b.incomplete_control.clone());
            }
            if let Err(fail) = UncheckedObligation::new("pass3", "pass3.coverage", &ir.unit_id)
                .audit_opaque(&incomp)
            {
                obligations.push(fail.into_receipt(vec![]));
                obligations.extend(dom_obs);
                return Ok(Pass3S2Output {
                    obligations,
                    sep_heap_stats: sep_stats,
                    symmetry_stats: sym_stats,
                    barrier_perm_stats,
                    k_induction_stats: k_ind_stats,
                });
            }
        }

        let (mut pair_decls, mut pair_conditions, _) =
            crate::pass4_equiv::lane_premises(contract, &ir.unit_id, &dag2, "a")?;
        let (decl_b, cond_b, _) =
            crate::pass4_equiv::lane_premises(contract, &ir.unit_id, &dag2, "b")?;
        crate::pass4_equiv::merge_decls(&mut pair_decls, &decl_b);
        pair_conditions.extend(cond_b);
        let partial = crate::pass4_equiv::restricts_workgroup(&pair_conditions, &dag2);
        if partial && (flags.enable_barrier_perm || flags.enable_k_induction) {
            obligations.push(crate::barrier_perm::coverage_unknown(
                &ir.unit_id,
                "lane-specific host premises do not cover the physical workgroup",
            ));
            obligations.extend(dom_obs);
            return Ok(Pass3S2Output {
                obligations,
                sep_heap_stats: sep_stats,
                symmetry_stats: sym_stats,
                barrier_perm_stats,
                k_induction_stats: k_ind_stats,
            });
        }

        if check_uavs || !uavs.is_empty() {
            obligations.extend(uav::check(
                ir,
                &dag2,
                &tr_a,
                &tr_b,
                &uavs,
                &pair_decls,
                &pair_conditions,
                partial,
                &vac,
                dispatcher,
            )?);
        }
        let mut deep_race_handled = false;
        if flags.enable_k_induction && !tr_a.pending_deep_loops.is_empty() {
            let k2_out = crate::k_induction::verify_pending_deep_loops_races(
                ir,
                &mut dag2,
                &tr_a,
                &tr_b,
                contract,
                barrier_contract,
                &pair_decls,
                &pair_conditions,
                &vac,
                dispatcher,
                flags,
            )?;
            if let Err(fail) = UncheckedObligation::new("pass3", "pass3.coverage", &ir.unit_id)
                .audit_opaque(&dag2.collect_slice(&[]).opaque_refs)
            {
                obligations.push(fail.into_receipt(vec![]));
                obligations.extend(dom_obs);
                k_ind_stats.merge_from(&k2_out.stats);
                return Ok(Pass3S2Output {
                    obligations,
                    sep_heap_stats: sep_stats,
                    symmetry_stats: sym_stats,
                    barrier_perm_stats,
                    k_induction_stats: k_ind_stats,
                });
            }
            if !k2_out.obligations.is_empty() {
                deep_race_handled = true;
            }
            obligations.extend(k2_out.obligations);
            k_ind_stats.merge_from(&k2_out.stats);
            if flags.enable_barrier_perm {
                barrier_perm_stats.merge_from(&k2_out.barrier_perm_stats);
            }
            sym_stats.coalesced_duplicate_sites = sym_stats
                .coalesced_duplicate_sites
                .saturating_add(k2_out.coalesced_duplicate_sites);
            for d in k2_out.sym_decisions {
                sym_stats.record_decision(d);
            }
        }

        if flags.enable_barrier_perm {
            let skip_empty_top_level = deep_race_handled
                && tr_a.shared_accesses.is_empty()
                && tr_a.dynamic_barriers.is_empty();
            if !skip_empty_top_level {
                let c2_out = crate::barrier_perm::run_c2_barrier_permission_pass(
                    ir,
                    &dag2,
                    &tr_a,
                    &tr_b,
                    contract,
                    barrier_contract,
                    &pair_decls,
                    &pair_conditions,
                    &vac,
                    dispatcher,
                    flags,
                )?;
                obligations.extend(c2_out.obligations);
                barrier_perm_stats.merge_from(&c2_out.stats);
                sym_stats.coalesced_duplicate_sites = sym_stats
                    .coalesced_duplicate_sites
                    .saturating_add(c2_out.coalesced_duplicate_sites);
                for d in c2_out.sym_decisions {
                    sym_stats.record_decision(d);
                }
            }
        } else {
            let (accesses_a, accesses_b) = if flags.enable_symmetry {
                let (ca, dup_a) = coalesce_symmetric_shared_accesses(
                    &tr_a.shared_accesses,
                    &tr_a.conditional_barriers,
                );
                let (cb, _dup_b) = coalesce_symmetric_shared_accesses(
                    &tr_b.shared_accesses,
                    &tr_b.conditional_barriers,
                );
                if ca.iter().map(|(_, i)| i).eq(cb.iter().map(|(_, i)| i)) {
                    sym_stats.coalesced_duplicate_sites =
                        sym_stats.coalesced_duplicate_sites.saturating_add(dup_a);
                    (ca, cb)
                } else {
                    (
                        tr_a.shared_accesses
                            .iter()
                            .cloned()
                            .enumerate()
                            .map(|(i, e)| (e, i))
                            .collect(),
                        tr_b.shared_accesses
                            .iter()
                            .cloned()
                            .enumerate()
                            .map(|(i, e)| (e, i))
                            .collect(),
                    )
                }
            } else {
                (
                    tr_a.shared_accesses
                        .iter()
                        .cloned()
                        .enumerate()
                        .map(|(i, e)| (e, i))
                        .collect(),
                    tr_b.shared_accesses
                        .iter()
                        .cloned()
                        .enumerate()
                        .map(|(i, e)| (e, i))
                        .collect(),
                )
            };

            // Group accesses by (shared_id, epoch)
            let mut pairs: Vec<(usize, usize)> = Vec::new();
            for (ia, (a, _)) in accesses_a.iter().enumerate() {
                for (ib, (b, _)) in accesses_b.iter().enumerate() {
                    if a.shared_id != b.shared_id || a.epoch != b.epoch {
                        continue;
                    }
                    // Both atomic accesses are ordered. Mixed pairs conflict on any write.
                    let conflict = (a.is_write || b.is_write) && !(a.is_atomic && b.is_atomic);
                    if conflict
                        && (ia <= ib
                            || partial
                            || ((flags.enable_symmetry || flags.enable_k_induction)
                                && contract.is_some()))
                    {
                        pairs.push((ia, ib));
                    }
                }
            }

            if !pairs.is_empty() {
                let diff_tid = diff.clone();
                let local_size = ir.execution_model.local_size.unwrap_or([1024, 1, 1]);

                // Solve all conflicting pairs
                let race_outcomes: Result<
                    Vec<(ObligationReceipt, Option<SymmetryQueryDecision>)>,
                    PassError,
                > = crate::try_map_indexed(&pairs, |pi, &(ia, ib)| {
                    let (a, orig_ia) = &accesses_a[ia];
                    let (b, orig_ib) = &accesses_b[ib];
                    let mut roots = vec![a.index_node, a.reach_node, b.index_node, b.reach_node];
                    let mut barrier_conditions = Vec::new();
                    for (bi, (&(position, ra), &(_, rb))) in tr_a
                        .conditional_barriers
                        .iter()
                        .zip(&tr_b.conditional_barriers)
                        .enumerate()
                    {
                        if *orig_ia.min(orig_ib) < position && position <= *orig_ia.max(orig_ib) {
                            roots.extend([ra, rb]);
                            if flags.enable_k_induction {
                                let mut sync_terms =
                                    vec![dag2.name(ra).to_string(), dag2.name(rb).to_string()];
                                if let (Some(ita_v), Some(itb_v)) = (
                                    tr_a.conditional_barrier_iters.get(bi),
                                    tr_b.conditional_barrier_iters.get(bi),
                                ) {
                                    if ita_v.len() == itb_v.len() {
                                        for (&ita, &itb) in ita_v.iter().zip(itb_v.iter()) {
                                            roots.extend([ita, itb]);
                                            sync_terms.push(format!(
                                                "(= {} {})",
                                                dag2.name(ita),
                                                dag2.name(itb)
                                            ));
                                        }
                                    }
                                }
                                barrier_conditions
                                    .push(format!("(not {})", smt_expr::and(sync_terms)));
                            } else {
                                barrier_conditions.push(format!(
                                    "(not (and {} {}))",
                                    dag2.name(ra),
                                    dag2.name(rb)
                                ));
                            }
                        }
                    }
                    roots.extend(tr_a.tid_nodes);
                    roots.extend(tr_b.tid_nodes);
                    let sliced = dag2.collect_slice(&roots);
                    let pins = visit_pins(&dag2, &sliced, &[&tr_a, &tr_b]);

                    let gate =
                        UncheckedObligation::new("pass3", "pass3.race.workgroup", &ir.unit_id);
                    let clean = match gate.audit_opaque(&sliced.opaque_refs) {
                        Ok(c) => c,
                        Err(fail) => return Ok((fail.into_receipt(a.provenance.clone()), None)),
                    };

                    let definition_count = sliced.assertions.len();
                    let mut asserts = sliced.assertions;
                    asserts.extend(tr_a.thread_bounds_assertions.clone());
                    asserts.extend(tr_b.thread_bounds_assertions.clone());
                    let mut declarations = sliced.declarations;
                    crate::pass4_equiv::merge_decls(&mut declarations, &pair_decls);
                    asserts.extend(dag2.relevant_extra_assertions(&declarations));
                    asserts.extend(pair_conditions.clone());
                    asserts.extend(barrier_conditions);
                    asserts.push(diff_tid.clone());
                    asserts.push(dag2.name(a.reach_node).to_owned());
                    asserts.push(dag2.name(b.reach_node).to_owned());
                    if flags.enable_k_induction || a.is_atomic || b.is_atomic {
                        let (Some(la), Some(lb)) = (a.byte_layout, b.byte_layout) else {
                            return Ok((
                                crate::barrier_perm::coverage_unknown(
                                    &ir.unit_id,
                                    "unknown shared byte layout",
                                ),
                                None,
                            ));
                        };
                        asserts.push(la.overlaps(
                            dag2.name(a.index_node),
                            lb,
                            dag2.name(b.index_node),
                        ));
                    } else {
                        asserts.push(format!(
                            "(= {} {})",
                            dag2.name(a.index_node),
                            dag2.name(b.index_node)
                        ));
                    }

                    let mut query = SmtQuerySpec::new(
                        format!("p3_race_{}_ep{}_{}", a.shared_id, a.epoch, pi),
                        "pass3",
                        "pass3.race.workgroup",
                        &ir.unit_id,
                        declarations,
                        asserts,
                    );
                    let sym_dec = if flags.enable_symmetry {
                        let lane = |s: &crate::symexec::SharedAccessEvent| {
                            let mut terms = vec![s.reach_node, s.index_node];
                            terms.extend_from_slice(&s.values);
                            terms
                        };
                        let ctx = TwoSafetySymmetryContext::core_ir(
                            "pass3",
                            "pass3.race.workgroup",
                            local_size,
                        )
                        .with_dag_definitions(definition_count)
                        .with_access_pair(&dag2, &lane(a), &lane(b))
                        .with_contract_assertions(pair_conditions.clone())
                        .reject_if(
                            a.is_write != b.is_write
                                || a.is_atomic
                                || b.is_atomic
                                || a.members != b.members,
                            "asymmetric_thread_pair_query:access_direction_or_layout",
                        );
                        Some(apply_2safety_symmetry_breaking(&mut query, &ctx))
                    } else {
                        None
                    };

                    match clean
                        .inherit_verified_vacuity(&vac, false)?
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
                            let non_proven = confirm_visit(non_proven, &query, dispatcher, pins)?;
                            let mut extra = BTreeMap::new();
                            extra.insert("shared_buffer".to_string(), json!(a.shared_name));
                            extra.insert("barrier_epoch".to_string(), json!(a.epoch));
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
                                        a.shared_name, a.epoch
                                    )),
                                ),
                                sym_dec,
                            ))
                        }
                        Err(Err(e)) => Err(PassError::Smt(e)),
                    }
                });

                for (ob, dec) in race_outcomes? {
                    obligations.push(crate::pass4_equiv::workgroup_result(ob, partial));
                    if let Some(d) = dec {
                        sym_stats.record_decision(d);
                    }
                }
            }
        }
    }

    // 5. Append Pass 3C (FP & Integer Domain Safety) obligations in canonical order.
    obligations.extend(dom_obs);

    // If no Pass 3 obligations were emitted (e.g. pure ALU shader with no shared memory or div/rcp), emit certified safe.
    // Hardware-bounds-checked storage image writes (`spirv.ImageWrite` / `storage_image_write`) cannot trigger Pass 3
    // OOB/race/domain hazards on their own (their coordinate/texel arithmetic is still checked above; Pass 4 still tracks
    // them via `unknown_effects`).
    if obligations.is_empty() {
        let clean = UncheckedObligation::new("pass3", "pass3.safety.clean", &ir.unit_id)
            .audit_opaque(&safety_opaques);
        let cert = match clean {
            Ok(clean) => clean
                .inherit_verified_vacuity(&vac, false)?
                .verify_structural(
                    has_single_lane_sites,
                    dispatcher,
                    "no memory OOB, race, or domain hazard sites",
                )?,
            Err(fail) => fail.into_receipt(vec![]),
        };
        obligations.push(cert);
    }

    Ok(Pass3S2Output {
        obligations,
        sep_heap_stats: sep_stats,
        symmetry_stats: sym_stats,
        barrier_perm_stats,
        k_induction_stats: k_ind_stats,
    })
}
