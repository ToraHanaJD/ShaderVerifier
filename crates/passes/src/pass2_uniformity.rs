use crate::error::PassError;
use crate::symexec::{CoreIrSymExec, SymExecSliceTarget, UniformitySiteKind};
use crate::symmetry::{apply_2safety_symmetry_breaking, TwoSafetySymmetryContext};
use serde_json::json;
use std::collections::BTreeMap;
use sv_ir::*;
use sv_smt::*;

/// Pass 2 (Uniformity, Post-Discard Implicit LOD, Barrier/Quad/Wave Divergence)
/// using 2-Safety two-lane product symbolic execution + SMT confirmation!
pub fn run_pass2_core_ir(
    ir: &CoreSsaIr,
    dispatcher: &SolverDispatcher,
) -> Result<Vec<ObligationReceipt>, PassError> {
    run_pass2_core_ir_with_contract(ir, None, dispatcher)
}

pub fn run_pass2_core_ir_with_contract(
    ir: &CoreSsaIr,
    contract: Option<&DomainContract>,
    dispatcher: &SolverDispatcher,
) -> Result<Vec<ObligationReceipt>, PassError> {
    let (obs, _sep, _sym) =
        run_pass2_core_ir_with_flags(ir, contract, dispatcher, EngineFeatureFlags::default())?;
    Ok(obs)
}

/// Pass 2 Uniformity with feature flags (SepHeap & symmetry breaking).
pub fn run_pass2_core_ir_with_flags(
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
    let (obs, sep, sym, _kind) = run_pass2_core_ir_with_options(ir, contract, dispatcher, flags)?;
    Ok((obs, sep, sym))
}

/// Pass 2 Uniformity with all feature flags (adds k-induction for deep loops).
pub fn run_pass2_core_ir_with_options(
    ir: &CoreSsaIr,
    contract: Option<&DomainContract>,
    dispatcher: &SolverDispatcher,
    flags: EngineFeatureFlags,
) -> Result<
    (
        Vec<ObligationReceipt>,
        SepHeapReceiptStats,
        SymmetryReceiptStats,
        KInductionReceiptStats,
    ),
    PassError,
> {
    if let Some(gap) = crate::frontier::missing_semantics("pass2", ir, contract) {
        return Ok((
            vec![gap],
            SepHeapReceiptStats::disabled(),
            SymmetryReceiptStats::disabled(),
            KInductionReceiptStats::disabled(),
        ));
    }
    let mut dag = SmtDag::new();
    let trace_a = CoreIrSymExec::execute_entry_with_heap(
        ir,
        &mut dag,
        "lane_a",
        "a",
        16,
        flags,
        SymExecSliceTarget::Pass2Uniformity,
        crate::sep_heap::SepHeap::new(),
        contract,
    );
    let trace_b = CoreIrSymExec::execute_entry_with_heap(
        ir,
        &mut dag,
        "lane_b",
        "b",
        16,
        flags,
        SymExecSliceTarget::Pass2Uniformity,
        crate::sep_heap::SepHeap::new(),
        contract,
    );
    let mut sep_stats = if flags.enable_sep_heap {
        let mut st = SepHeapReceiptStats::enabled_empty();
        st.merge_from(&trace_a.sep_heap_stats);
        st.merge_from(&trace_b.sep_heap_stats);
        st
    } else {
        SepHeapReceiptStats::disabled()
    };
    let mut sym_stats = if flags.enable_symmetry {
        SymmetryReceiptStats::enabled_empty()
    } else {
        SymmetryReceiptStats::disabled()
    };
    let mut k_ind_stats = if flags.enable_k_induction {
        KInductionReceiptStats::enabled_empty()
    } else {
        KInductionReceiptStats::disabled()
    };

    let mut incomplete = trace_a.incomplete_control.clone();
    if trace_a.incomplete_control.is_empty() {
        incomplete.extend(trace_b.incomplete_control.clone());
    }
    if let Err(fail) =
        UncheckedObligation::new("pass2", "pass2.coverage", &ir.unit_id).audit_opaque(&incomplete)
    {
        return Ok((
            vec![fail.into_receipt(vec![])],
            sep_stats,
            sym_stats,
            k_ind_stats,
        ));
    }
    let (mut decls, mut conditions, mut pins) =
        crate::pass4_equiv::lane_premises(contract, &ir.unit_id, &dag, "a")?;
    let (dev_b, cond_b, pins_b) =
        crate::pass4_equiv::lane_premises(contract, &ir.unit_id, &dag, "b")?;
    crate::pass4_equiv::merge_decls(&mut decls, &dev_b);
    conditions.extend(cond_b);
    let partial = crate::pass4_equiv::restricts_workgroup(&conditions, &dag);
    if partial && !trace_a.pending_deep_loops.is_empty() {
        let limitation = OpaqueRef {
            node: ir.unit_id.clone(),
            op_name: "workgroup_domain".into(),
            reason: "lane-specific host premises cannot establish whole-workgroup rendezvous"
                .into(),
        };
        if let Err(fail) = UncheckedObligation::new("pass2", "pass2.coverage", &ir.unit_id)
            .audit_opaque(&[limitation])
        {
            return Ok((
                vec![fail.into_receipt(vec![])],
                sep_stats,
                sym_stats,
                k_ind_stats,
            ));
        }
    }
    pins.extend(pins_b);
    let mut vac_decls = decls.clone();
    let mut vac_asserts = conditions.clone();
    vac_asserts.extend(pins);
    for tr in [&trace_a, &trace_b] {
        let tids: Vec<_> = tr
            .tid_nodes
            .iter()
            .map(|&n| format!("(declare-const {} (_ BitVec 32))", dag.name(n)))
            .collect();
        crate::pass4_equiv::merge_decls(&mut vac_decls, &tids);
        vac_asserts.extend(tr.thread_bounds_assertions.clone());
    }
    let input = VacuityCheckInput {
        unit_id: ir.unit_id.clone(),
        variant_id: ir.unit_id.clone(),
        contract: contract.cloned(),
        host_verified: contract.is_none_or(|dc| dc.all_host_verified(&ir.unit_id)),
        has_conditional_assumptions: false,
        premise_sat_query: SmtQuerySpec::new(
            "p2_vacuity",
            "pass2",
            "pass2.uniformity.vacuity",
            &ir.unit_id,
            vac_decls,
            vac_asserts,
        ),
    };
    let mut vac = match UncheckedObligation::new("pass2", "pass2.uniformity.vacuity", &ir.unit_id)
        .audit_empty_opaque([])
        .verify_vacuity(&input, dispatcher)
    {
        Ok(v) => v,
        Err(Ok(fail)) => {
            return Ok((
                vec![fail.into_contract_receipt(contract)],
                sep_stats,
                sym_stats,
                k_ind_stats,
            ))
        }
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    trace_a.apply_host_premises(&mut vac);
    trace_b.apply_host_premises(&mut vac);
    let mut deep_obs = Vec::new();
    if flags.enable_k_induction && !trace_a.pending_deep_loops.is_empty() {
        let k_out = crate::k_induction::verify_pending_deep_loops_uniformity(
            ir,
            &mut dag,
            &trace_a,
            &trace_b,
            &decls,
            &conditions,
            &vac,
            dispatcher,
            flags,
        )?;
        deep_obs.extend(k_out.obligations);
        k_ind_stats.merge_from(&k_out.stats);
    }

    if trace_a.uniformity_sites.is_empty() && deep_obs.is_empty() {
        let cert = UncheckedObligation::new("pass2", "pass2.uniformity.none", &ir.unit_id)
            .audit_empty_opaque([])
            .inherit_verified_vacuity(&vac, false)?
            .verify_structural(
                !trace_a.uniformity_sites.is_empty(),
                dispatcher,
                "no barrier, derivative, implicit-LOD sample, or wave-op sites present",
            )?;
        return Ok((vec![cert], sep_stats, sym_stats, k_ind_stats));
    }

    // Build parallel SMT obligations for each uniformity-sensitive site
    let pair_count = trace_a
        .uniformity_sites
        .len()
        .min(trace_b.uniformity_sites.len());

    let local_size = ir.execution_model.local_size.unwrap_or([1024, 1, 1]);
    let site_indices: Vec<usize> = (0..pair_count).collect();
    let results: Result<Vec<(ObligationReceipt, Option<SymmetryQueryDecision>)>, PassError> =
        crate::try_map_indexed(&site_indices, |_, &idx| {
            let sa = &trace_a.uniformity_sites[idx];
            let sb = &trace_b.uniformity_sites[idx];
            let check_id = match sa.kind {
                UniformitySiteKind::ControlBarrierWorkgroup
                | UniformitySiteKind::ControlBarrierSubgroup => "pass2.barrier_uniformity",
                UniformitySiteKind::Derivative => "pass2.derivative_uniformity",
                UniformitySiteKind::ImplicitLod => "pass2.implicit_lod_uniformity",
                UniformitySiteKind::Bindless(_) => "pass2.bindless.uniform_index",
                UniformitySiteKind::WaveOp => "pass2.wave_uniformity",
            };

            // For implicit LOD and derivatives, active_after_discard captures BOTH divergent branches
            // AND conditional post-discard execution (e.g. WaterWave_Ocean.fx)!
            let (ra, rb) = (sa.active_after_discard, sb.active_after_discard);

            let mut roots = vec![ra, rb];
            let indices = match (sa.kind, sb.kind) {
                (UniformitySiteKind::Bindless(a), UniformitySiteKind::Bindless(b)) => {
                    roots.extend([a, b]);
                    Some((a, b))
                }
                _ => None,
            };
            if ir.execution_model.stage == ShaderStage::Cs {
                roots.extend(trace_a.tid_nodes);
                roots.extend(trace_b.tid_nodes);
            }
            // Derivatives and implicit LOD compare two members of *one*
            // quad. Share q0..q3 by equating the two projections of each
            // replay. Keep independent quads for group barriers and indices.
            let mut quad_links = Vec::new();
            if matches!(
                sa.kind,
                UniformitySiteKind::Derivative | UniformitySiteKind::ImplicitLod
            ) {
                for (a, b) in trace_a.quad_sites.iter().zip(&trace_b.quad_sites) {
                    roots.extend([a.lane, b.lane]);
                    quad_links.push(format!(
                        "(distinct {} {})",
                        dag.name(a.lane),
                        dag.name(b.lane)
                    ));
                    for (q, (&x, &y)) in a.active.iter().zip(&b.active).enumerate() {
                        roots.extend([x, y]);
                        quad_links.push(format!("(= {} {})", dag.name(x), dag.name(y)));
                        for (left, right) in [(&a.values, &b.values), (&a.indices, &b.indices)] {
                            if let (Some(&u), Some(&v)) = (left.get(q), right.get(q)) {
                                roots.extend([u, v]);
                                quad_links.push(format!(
                                    "(=> {} (= {} {}))",
                                    dag.name(x),
                                    dag.name(u),
                                    dag.name(v)
                                ));
                            }
                        }
                    }
                }
            }
            let paired_quad = !quad_links.is_empty();
            let sliced = dag.collect_slice(&roots);

            let definition_count = sliced.assertions.len();
            let mut asserts = sliced.assertions;
            let mut declarations = sliced.declarations;
            crate::pass4_equiv::merge_decls(&mut declarations, &decls);
            asserts.extend(dag.relevant_extra_assertions(&declarations));
            asserts.extend(conditions.clone());
            asserts.extend(quad_links);
            if ir.execution_model.stage == ShaderStage::Cs {
                asserts.extend(trace_a.thread_bounds_assertions.clone());
                asserts.extend(trace_b.thread_bounds_assertions.clone());
                let [ax, ay, az] = trace_a.tid_nodes;
                let [bx, by, bz] = trace_b.tid_nodes;
                asserts.push(format!(
                    "(or (distinct {} {}) (distinct {} {}) (distinct {} {}))",
                    dag.name(ax),
                    dag.name(bx),
                    dag.name(ay),
                    dag.name(by),
                    dag.name(az),
                    dag.name(bz)
                ));
            }
            // 2-Safety non-uniformity: lane A reaches (alive) while lane B does not (or vice versa)
            if let Some((a, b)) = indices {
                asserts.push(format!(
                    "(and {} {} (distinct {} {}))",
                    dag.name(ra),
                    dag.name(rb),
                    dag.name(a),
                    dag.name(b)
                ));
            } else {
                asserts.push(format!("(distinct {} {})", dag.name(ra), dag.name(rb)));
            }

            let mut query = SmtQuerySpec::new(
                format!("p2_{check_id}_{idx}"),
                "pass2",
                check_id,
                &ir.unit_id,
                declarations,
                asserts,
            );

            let sym_dec = if !paired_quad
                && indices.is_none()
                && flags.enable_symmetry
                && ir.execution_model.stage == ShaderStage::Cs
            {
                let ctx = TwoSafetySymmetryContext::core_ir("pass2", check_id, local_size)
                    .with_dag_definitions(definition_count)
                    .with_contract_assertions(conditions.clone());
                Some(apply_2safety_symmetry_breaking(&mut query, &ctx))
            } else {
                None
            };

            let clean = match UncheckedObligation::new("pass2", check_id, &ir.unit_id)
                .audit_opaque(&sliced.opaque_refs)
            {
                Ok(clean) => clean,
                Err(fail) => return Ok((fail.into_receipt(sa.provenance.clone()), sym_dec)),
            };
            let gate = clean.inherit_verified_vacuity(&vac, false)?;

            match gate.verify_with_solver(&query, dispatcher) {
                Ok(verified) => Ok((
                    verified
                        .bind_provenance(sa.provenance.clone(), Some(sa.detail.clone()))
                        .finalize()
                        .into_receipt(),
                    sym_dec,
                )),
                Err(Ok(non_proven)) => {
                    let mut extra = BTreeMap::new();
                    extra.insert("site_detail".to_string(), json!(sa.detail));
                    extra.insert("divergent_lanes".to_string(), json!(true));
                    let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                        Some(merge_counterexample_fields(non_proven.outcome(), extra))
                    } else {
                        None
                    };
                    Ok((
                        non_proven.into_receipt(
                            cx,
                            sa.provenance.clone(),
                            Some(format!("non-uniform execution at {}", sa.detail)),
                        ),
                        sym_dec,
                    ))
                }
                Err(Err(e)) => Err(PassError::Smt(e)),
            }
        });

    let pairs = results?;
    let mut obs = Vec::with_capacity(pairs.len() + deep_obs.len());
    for (ob, dec) in pairs {
        obs.push(crate::pass4_equiv::workgroup_result(ob, partial));
        if let Some(d) = dec {
            sym_stats.record_decision(d);
        }
    }
    obs.extend(deep_obs);
    let _ = &mut sep_stats;
    Ok((obs, sep_stats, sym_stats, k_ind_stats))
}
