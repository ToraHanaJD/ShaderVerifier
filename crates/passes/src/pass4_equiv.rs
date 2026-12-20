mod descriptors;
use crate::error::PassError;
use crate::sep_heap::{HeapRegionId, SepHeap};
use crate::symexec::{CoreIrSymExec, HazardAddress, SymExecSliceTarget};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::*;
use sv_smt::*;

pub type CompiledContractPremises = (Vec<String>, Vec<String>, BTreeMap<String, (String, bool)>);

/// Build contract symbol declarations & SMT-LIB2 premises from `DomainContract`,
/// binding contract symbol names to matching `SmtDag` input constants where present.
pub fn build_contract_premises(
    dc: &DomainContract,
    variant_id: &str,
    dag: &SmtDag,
) -> Result<CompiledContractPremises, PassError> {
    let mut sym_map: BTreeMap<String, (String, bool)> = BTreeMap::new();
    let mut decls = Vec::new();
    let mut declared = BTreeSet::new();

    for sym in &dc.symbols {
        let is_u32 = matches!(sym.ty.as_str(), "u32" | "i32" | "bv32");
        let sort = if is_u32 {
            "(_ BitVec 32)"
        } else if sym.ty == "fp16" {
            "(_ FloatingPoint 5 11)"
        } else if sym.ty == "bool" {
            "Bool"
        } else {
            "(_ FloatingPoint 8 24)"
        };
        // Resolve symbol to matching DAG input node if specified by binding_source or sanitized name
        let smt_name = sym
            .binding_source
            .as_deref()
            .filter(|b| dag.contains_name(b))
            .map_or_else(|| sanitize_smt_ident(&sym.name), String::from);

        if declared.insert(smt_name.clone()) {
            decls.push(format!("(declare-const {smt_name} {sort})"));
        }
        sym_map.insert(sym.name.clone(), (smt_name, is_u32));
    }

    let mut premises = Vec::new();
    for clause in dc.active_contracts(variant_id) {
        if let Some(raw_smt) = &clause.smt2_expr {
            if !raw_smt.trim().is_empty() {
                let mut term = String::new();
                let mut ident = String::new();
                let bindings: BTreeMap<_, _> = sym_map
                    .iter()
                    .map(|(name, (smt, _))| (sanitize_smt_ident(name), smt))
                    .collect();
                for c in raw_smt.chars().chain(std::iter::once(' ')) {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        ident.push(c);
                        continue;
                    }
                    term.push_str(bindings.get(&ident).map_or(ident.as_str(), |s| s.as_str()));
                    ident.clear();
                    term.push(c);
                }
                premises.push(term.trim_end().into());
            }
        }
        if !clause.expression.trim().is_empty() {
            let ast = parse_contract_expr(&clause.expression)?;
            // Auto-declare any referenced symbol not explicitly in dc.symbols as FP32
            let mut idents = BTreeSet::new();
            collect_expr_idents(&ast, &mut idents);
            for ident in idents {
                let san = sanitize_smt_ident(&ident);
                sym_map.entry(ident).or_insert_with(|| {
                    if declared.insert(san.clone()) {
                        decls.push(format!("(declare-const {san} (_ FloatingPoint 8 24))"));
                    }
                    (san, false)
                });
            }
            premises.push(dc.compile_clause(&ast, &sym_map)?);
        }
    }

    Ok((decls, premises, sym_map))
}

type LanePremises = (Vec<String>, Vec<String>, Vec<String>);

/// An invocation-specific host premise cannot certify rendezvous for the entire group.
pub(crate) fn restricts_workgroup(premises: &[String], dag: &SmtDag) -> bool {
    let roots: Vec<_> = premises
        .iter()
        .flat_map(|p| p.split(|c: char| !c.is_ascii_alphanumeric() && c != '_'))
        .filter_map(|name| dag.node_by_name(name))
        .collect();
    let slice = dag.collect_slice(&roots);
    !slice.opaque_refs.is_empty()
        || slice
            .declarations
            .iter()
            .filter_map(|d| d.strip_prefix("(declare-const ")?.split_whitespace().next())
            .any(|name| name.ends_with("_a") || name.ends_with("_b"))
}

/// A counterexample in a restricted set of lane pairs is also a real
/// counterexample in the full group. UNSAT on that subset is insufficient.
pub(crate) fn workgroup_result(ob: ObligationReceipt, partial: bool) -> ObligationReceipt {
    if partial && matches!(ob.verdict(), Verdict::Proven | Verdict::ConditionalProven) {
        ObligationEvidence {
            detail: Some("lane-specific premises do not cover the physical workgroup".into()),
            ..(*ob).clone()
        }
        .unknown()
    } else {
        ob
    }
}

pub(crate) fn lane_premises(
    dc: Option<&DomainContract>,
    unit: &str,
    dag: &SmtDag,
    lane: &str,
) -> Result<LanePremises, PassError> {
    let Some(dc) = dc else {
        return Ok(Default::default());
    };
    let mut bound = dc.clone();
    for sym in &mut bound.symbols {
        if dc.is_byte_length_symbol(&sym.name) {
            continue;
        }
        let base = sym
            .binding_source
            .clone()
            .unwrap_or_else(|| sanitize_smt_ident(&sym.name));
        let local = format!("{base}_{lane}");
        if dag.contains_name(&local) {
            sym.binding_source = Some(local);
        }
    }
    let (decls, premises, names) = build_contract_premises(&bound, unit, dag)?;
    Ok((decls, premises, dc.witness_pins(&names)?))
}

pub fn structural_vacuity(
    unit: &str,
    check: &str,
    contract: Option<&DomainContract>,
) -> Result<VacuityCheckInput, PassError> {
    let mut q = build_trivial_sat_vacuity_query(unit, check);
    if let Some(dc) = contract {
        let (decls, mut premises, names) = build_contract_premises(dc, unit, &SmtDag::new())?;
        q.declarations.extend(decls);
        // A physical scalar shared by multiple layers must have a joint
        // witness even before that input is referenced by a particular pass.
        let mut aliases = BTreeMap::new();
        for symbol in &dc.symbols {
            if let (Some(binding), Some((name, _))) =
                (&symbol.binding_source, names.get(&symbol.name))
            {
                if let Some(prev) = aliases.insert(binding, name) {
                    premises.push(format!("(= {prev} {name})"));
                }
            }
        }
        premises.extend(dc.witness_pins(&names)?);
        q.assertions.extend(premises);
        q = SmtQuerySpec::new(
            q.query_id,
            q.pass_id,
            q.check_id,
            q.unit_id,
            q.declarations,
            q.assertions,
        );
    }
    Ok(VacuityCheckInput {
        unit_id: unit.into(),
        variant_id: unit.into(),
        contract: contract.cloned(),
        premise_sat_query: q,
        host_verified: contract.is_none_or(|dc| dc.all_host_verified(unit)),
        has_conditional_assumptions: false,
    })
}

/// Pass 4 (Old vs New Core IR / SPIR-V Equivalence) with preflight vacuity/havoc gates,
/// math call-site envelopes + concrete replay, and Typestate certification.
pub fn run_pass4_core_ir(
    old_ir: &CoreSsaIr,
    new_ir: &CoreSsaIr,
    contract: Option<&DomainContract>,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, bool, Option<bool>), PassError> {
    let (obs, vac_checked, vac_sat, _stats) = run_pass4_core_ir_with_flags(
        old_ir,
        new_ir,
        contract,
        dispatcher,
        EngineFeatureFlags::default(),
    )?;
    Ok((obs, vac_checked, vac_sat))
}

/// Pass 4 Core IR equivalence with feature flags (symbolic separation heap).
pub fn run_pass4_core_ir_with_flags(
    old_ir: &CoreSsaIr,
    new_ir: &CoreSsaIr,
    contract: Option<&DomainContract>,
    dispatcher: &SolverDispatcher,
    flags: EngineFeatureFlags,
) -> Result<
    (
        Vec<ObligationReceipt>,
        bool,
        Option<bool>,
        SepHeapReceiptStats,
    ),
    PassError,
> {
    run_pass4_with_alignment(old_ir, new_ir, contract, dispatcher, flags, None)
}

/// Each entry is (declared type, old word, new word). Only actual constant
/// register reads of the reflected type are eligible for a host equation.
#[derive(Default)]
pub struct ReflectedInputs {
    pub candidates: BTreeMap<String, [String; 3]>,
    pub symbolic_equations: BTreeMap<String, String>,
}

// A single admissible layout can witness a difference. It cannot establish
// equivalence for a host that may bind overlapping buffers.
fn distinct_storage_layout(ir: &CoreSsaIr) -> bool {
    let mut output = None;
    let mut inputs = BTreeSet::new();
    for i in ir
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
    {
        match &i.op {
            IrOp::LoadResource { resource_id, .. } => {
                inputs.insert(resource_id);
            }
            IrOp::StoreResource { resource_id, .. } => {
                if output
                    .replace(resource_id)
                    .is_some_and(|id| id != resource_id)
                {
                    return false;
                }
            }
            IrOp::AtomicResource { .. } | IrOp::DxilResourceAtomic { .. } => return false,
            _ => {}
        }
    }
    let mut bindings = BTreeSet::new();
    ir.producer.name == "sv_spirv_frontend"
        && ir.execution_model.stage == ShaderStage::Cs
        && ir.shared_memory.is_empty()
        && !ir.uses_descriptor_heap()
        && output.is_some_and(|id| !inputs.contains(id))
        && ir.resources.iter().all(|r| match r.kind {
            ResourceKind::InputSignature | ResourceKind::PushConstant => true,
            ResourceKind::UniformBuffer | ResourceKind::StorageBuffer => {
                r.missing_layout_decorations.is_empty()
                    && bindings.insert((r.set_or_space, r.binding_or_slot))
            }
            _ => false,
        })
}

pub fn run_pass4_with_alignment(
    old_ir: &CoreSsaIr,
    new_ir: &CoreSsaIr,
    contract: Option<&DomainContract>,
    dispatcher: &SolverDispatcher,
    flags: EngineFeatureFlags,
    alignment: Option<&mut ReflectedInputs>,
) -> Result<
    (
        Vec<ObligationReceipt>,
        bool,
        Option<bool>,
        SepHeapReceiptStats,
    ),
    PassError,
> {
    let unrestricted = contract.is_none() && alignment.is_none();
    let mut full = compare_layout(
        old_ir,
        new_ir,
        contract,
        dispatcher,
        flags,
        alignment,
        SepHeap::new(),
    )?;
    let unresolved = |r: &ObligationReceipt| {
        r.verdict() == Verdict::Unknown
            && r.query_sha256.is_none()
            && r.check_id.starts_with("pass4.equiv.buf")
    };
    if unrestricted
        && !job_deadline_expired()
        && full.0.iter().any(unresolved)
        && old_ir.resources == new_ir.resources
        && distinct_storage_layout(old_ir)
        && distinct_storage_layout(new_ir)
    {
        let (trial, _, _, stats) = compare_layout(
            old_ir,
            new_ir,
            None,
            dispatcher,
            flags,
            None,
            SepHeap::for_distinct_buffer_witness(),
        )?;
        full.3.merge_from(&stats);
        for (general, candidate) in full.0.iter_mut().zip(trial) {
            if unresolved(general)
                && general.check_id == candidate.check_id
                && general.provenance == candidate.provenance
                && candidate.verdict() == Verdict::Violation
                && candidate.query_sha256.is_some()
                && candidate
                    .counterexample
                    .as_ref()
                    .is_some_and(|cx| cx.contains_key("binding_layout"))
            {
                *general = candidate;
            }
        }
    }
    Ok(full)
}

fn compare_layout(
    old_ir: &CoreSsaIr,
    new_ir: &CoreSsaIr,
    contract: Option<&DomainContract>,
    dispatcher: &SolverDispatcher,
    flags: EngineFeatureFlags,
    mut alignment: Option<&mut ReflectedInputs>,
    heap: SepHeap,
) -> Result<
    (
        Vec<ObligationReceipt>,
        bool,
        Option<bool>,
        SepHeapReceiptStats,
    ),
    PassError,
> {
    let distinct = heap.distinct_witness();
    if let Some(gap) = [old_ir, new_ir]
        .into_iter()
        .find_map(|ir| crate::frontier::missing_semantics("pass4", ir, contract))
    {
        return Ok((vec![gap], false, None, SepHeapReceiptStats::disabled()));
    }
    // 1. Structural alignment check
    if old_ir.execution_model.stage != new_ir.execution_model.stage
        || old_ir.execution_model.local_size != new_ir.execution_model.local_size
    {
        return Ok((
            vec![ObligationEvidence {
                pass_id: "pass4".to_string(),
                check_id: "pass4.equiv.alignment".to_string(),
                solver: "structural_static".to_string(),
                solver_version: concat!("pass4_equiv:", env!("CARGO_PKG_VERSION")).to_string(),
                execution_mode: "static_check".to_string(),
                logic: "N/A".to_string(),
                query_sha256: None,
                elapsed_ms: 0,
                counterexample: None,
                provenance: vec![],
                detail: Some(format!(
                    "stage/local_size mismatch: {:?}/{:?} vs {:?}/{:?}",
                    old_ir.execution_model.stage,
                    old_ir.execution_model.local_size,
                    new_ir.execution_model.stage,
                    new_ir.execution_model.local_size
                )),
            }
            .violation()],
            false,
            None,
            if flags.enable_sep_heap {
                SepHeapReceiptStats::enabled_empty()
            } else {
                SepHeapReceiptStats::disabled()
            },
        ));
    }

    // The two sides may share bytes only after host correspondence and
    // safety are established for every reachable selector, on both sides.
    if let Some(reason) = descriptors::preflight(old_ir, new_ir, contract, dispatcher)? {
        let refs = [OpaqueRef {
            node: old_ir.unit_id.clone(),
            op_name: "dynamic access".into(),
            reason,
        }];
        if let Err(fail) =
            UncheckedObligation::new("pass4", "pass4.dynamic.coverage", &old_ir.unit_id)
                .audit_opaque(&refs)
        {
            return Ok((
                vec![fail.into_receipt(vec![])],
                false,
                None,
                SepHeapReceiptStats::disabled(),
            ));
        }
    }
    // 2. Execute both modules onto ONE shared SmtDag so shared inputs unify automatically!
    let mut dag = SmtDag::new();
    let mut tr_old = CoreIrSymExec::execute_entry_with_heap(
        old_ir,
        &mut dag,
        "old",
        "",
        16,
        EngineFeatureFlags {
            enable_sep_heap: flags.enable_sep_heap,
            disjoint_static_srv_uav: flags.disjoint_static_srv_uav,
            ..Default::default()
        },
        SymExecSliceTarget::Full,
        heap.clone(),
        contract,
    );
    // For identical compute programs compare the same execution schedule.
    // A second independent havoc of peer stores would produce spurious
    // counterexamples even for reflexivity. Never couple changed programs.
    let same_schedule = alignment.is_none()
        && flags.enable_sep_heap
        && !old_ir.shared_memory.is_empty()
        && old_ir.execution_model == new_ir.execution_model
        && old_ir.shared_memory == new_ir.shared_memory
        && old_ir.resources == new_ir.resources
        && old_ir.functions == new_ir.functions;
    let mut tr_new = if same_schedule {
        tr_old.clone()
    } else {
        CoreIrSymExec::execute_entry_with_heap(
            new_ir,
            &mut dag,
            if alignment.is_some() {
                "reflected_rhs"
            } else {
                "new"
            },
            "",
            16,
            EngineFeatureFlags {
                enable_sep_heap: flags.enable_sep_heap,
                disjoint_static_srv_uav: flags.disjoint_static_srv_uav,
                ..Default::default()
            },
            SymExecSliceTarget::Full,
            heap,
            contract,
        )
    };

    let mut sep_stats = if flags.enable_sep_heap {
        let mut st = SepHeapReceiptStats::enabled_empty();
        st.merge_from(&tr_old.sep_heap_stats);
        st.merge_from(&tr_new.sep_heap_stats);
        st
    } else {
        SepHeapReceiptStats::disabled()
    };

    for trace in [&tr_old, &tr_new] {
        for refs in [&trace.incomplete_control, &trace.unknown_effects] {
            if let Err(fail) = UncheckedObligation::new("pass4", "pass4.coverage", &old_ir.unit_id)
                .audit_opaque(refs)
            {
                return Ok((vec![fail.into_receipt(vec![])], false, None, sep_stats));
            }
        }
    }

    // When separation heap (`--enable-sep-heap`) is active, materialize spatial buffer equivalence probes
    // from both separating heaps directly into observable outputs so every modified spatial cell
    // (including partial byte overlaps, RAW hazards, and disjoint reorderings) is checked cleanly.
    let mut binding_coverage = None;
    if flags.enable_sep_heap {
        if let (Some(mut old_heap), Some(mut new_heap)) =
            (tr_old.sep_heap.take(), tr_new.sep_heap.take())
        {
            binding_coverage = old_heap.binding_coverage(&new_heap);
            let probes = SepHeap::build_equivalence_probes(&mut dag, &old_heap, &new_heap, |r| {
                matches!(r, HeapRegionId::Buffer(_))
            });
            for probe in probes {
                let mem_name = match &probe.region {
                    HeapRegionId::Buffer(tag) => format!("buf_{tag}"),
                    other => other.stable_key(),
                };
                let old_val = old_heap.read_value(
                    &mut dag,
                    &probe.region,
                    &probe.range,
                    tr_old.live_at_end,
                    probe.sort,
                    &mem_name,
                );
                let new_val = new_heap.read_value(
                    &mut dag,
                    &probe.region,
                    &probe.range,
                    tr_new.live_at_end,
                    probe.sort,
                    &mem_name,
                );
                let store_sites = |ir: &CoreSsaIr| {
                    ir.functions
                        .iter()
                        .flat_map(|f| &f.blocks)
                        .flat_map(|b| &b.instructions)
                        .filter_map(|i| {
                            let IrOp::StoreResource { resource_id, .. } = &i.op else {
                                return None;
                            };
                            let r = ir.resource_by_id(resource_id)?;
                            let tag = format!("s{}_b{}", r.set_or_space, r.binding_or_slot);
                            if probe.region != HeapRegionId::Buffer(tag) {
                                return None;
                            }
                            ir.provenance_by_id(i.provenance_id.as_deref()?).cloned()
                        })
                        .collect()
                };
                tr_old.outputs.insert(
                    probe.label.clone(),
                    crate::symexec::ObservableOutput {
                        key: probe.label.clone(),
                        val: crate::symexec::SymVal::Scalar(old_val),
                        reach_node: tr_old.live_at_end,
                        after_discard_node: tr_old.live_at_end,
                        provenance: store_sites(old_ir),
                    },
                );
                tr_new.outputs.insert(
                    probe.label.clone(),
                    crate::symexec::ObservableOutput {
                        key: probe.label,
                        val: crate::symexec::SymVal::Scalar(new_val),
                        reach_node: tr_new.live_at_end,
                        after_discard_node: tr_new.live_at_end,
                        provenance: store_sites(new_ir),
                    },
                );
            }
            // Refresh merged stats after probe reads
            sep_stats = SepHeapReceiptStats::enabled_empty();
            sep_stats.merge_from(&old_heap.stats);
            sep_stats.merge_from(&new_heap.stats);
        }
    }
    let comp_spec = contract
        .map(|c| c.comparison_spec.clone())
        .unwrap_or_default();
    let host_verified = contract
        .map(|c| c.all_host_verified(&new_ir.unit_id))
        .unwrap_or(true);

    let (mut contract_decls, mut contract_premises, sym_map) = if let Some(dc) = contract {
        build_contract_premises(dc, &new_ir.unit_id, &dag)?
    } else {
        (vec![], vec![], BTreeMap::new())
    };

    if let Some(map) = alignment.as_deref_mut() {
        for (field, [ty, left, right]) in &map.candidates {
            let sort = if ty.starts_with("float") {
                SmtSort::Fp(32)
            } else {
                SmtSort::Bv(32)
            };
            if dag.sort_of_name(left) != Some(sort) || dag.sort_of_name(right) != Some(sort) {
                continue;
            }
            let equation = format!("(= {left} {right})");
            merge_decls(
                &mut contract_decls,
                &[
                    format!("(declare-const {left} {})", sort.smt2()),
                    format!("(declare-const {right} {})", sort.smt2()),
                ],
            );
            contract_premises.push(equation.clone());
            map.symbolic_equations.insert(field.clone(), equation);
        }
    }
    // The hardware domain is part of both the joint SAT test and every
    // counterexample query. Witness pins belong to the SAT test only.
    if old_ir.execution_model.stage == ShaderStage::Cs {
        let tids = tr_old
            .tid_nodes
            .map(|n| format!("(declare-const {} (_ BitVec 32))", dag.name(n)));
        merge_decls(&mut contract_decls, &tids);
        contract_premises.extend(tr_old.thread_bounds_assertions.iter().cloned());
    }
    // 3. Preflight Gate 1: Contract Joint SAT & canonical_witness check (via Typestate!)
    let mut vac_decls = contract_decls.clone();
    let mut vac_asserts = contract_premises.clone();
    if vac_asserts.is_empty() {
        vac_decls.push("(declare-const vac_ok Bool)".to_string());
        vac_asserts.push("vac_ok".to_string());
    }
    if let Some(dc) = contract {
        vac_asserts.extend(dc.witness_pins(&sym_map)?);
    }
    let vac_query = SmtQuerySpec::new(
        "p4_vacuity_preflight",
        "pass4",
        "pass4.preflight.contract_vacuity",
        &old_ir.unit_id,
        vac_decls,
        vac_asserts,
    );

    let mut vac_token = match UncheckedObligation::new(
        "pass4",
        "pass4.preflight.contract_conflict",
        &old_ir.unit_id,
    )
    .audit_empty_opaque([])
    .verify_vacuity(
        &VacuityCheckInput {
            unit_id: old_ir.unit_id.clone(),
            variant_id: new_ir.unit_id.clone(),
            contract: contract.cloned(),
            premise_sat_query: vac_query,
            host_verified,
            has_conditional_assumptions: alignment.is_some() || distinct,
        },
        dispatcher,
    ) {
        Ok(tok) => tok,
        Err(Ok(fail)) => {
            let vac_sat = fail.sat();
            return Ok((
                vec![fail.into_contract_receipt(contract)],
                true,
                vac_sat,
                sep_stats,
            ));
        }
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    tr_old.apply_host_premises(&mut vac_token);
    tr_new.apply_host_premises(&mut vac_token);

    // Equality of two SMT-totalized undefined operations is not evidence
    // of source-level equivalence. Check both sides, including pass4-only
    // invocations, under the same premises as the output comparison.
    for (side, trace) in [("old", &tr_old), ("new", &tr_new)] {
        for (i, event) in trace.domain_hazards.iter().enumerate() {
            let table = matches!(event.address, Some(HazardAddress::TableIndex { .. }));
            if !table
                && !matches!(
                    event.check_id.as_str(),
                    "pass3.domain.udiv"
                        | "pass3.domain.sdiv"
                        | "pass3.domain.umod"
                        | "pass3.domain.srem"
                        | "pass3.domain.smod"
                        | "pass3.domain.frem"
                        | "pass3.domain.fmod"
                )
            {
                continue;
            }
            let mut slice = dag.collect_slice(&[event.reach_node, event.hazard_cond]);
            merge_decls(&mut slice.declarations, &contract_decls);
            slice
                .assertions
                .extend(dag.relevant_extra_assertions(&slice.declarations));
            slice.assertions.extend(contract_premises.iter().cloned());
            slice.assertions.push(dag.name(event.reach_node).to_owned());
            slice
                .assertions
                .push(dag.name(event.hazard_cond).to_owned());
            let check = if table {
                "pass4.preflight.table_bounds"
            } else {
                "pass4.preflight.arithmetic"
            };
            let query = SmtQuerySpec::new(
                format!("p4_domain_{side}_{i}"),
                "pass4",
                check,
                &old_ir.unit_id,
                slice.declarations,
                slice.assertions,
            );
            if !slice.opaque_refs.is_empty()
                || dispatcher.solve(&query)?.status != SolverStatus::Unsat
            {
                let gap = OpaqueRef {
                    node: side.into(),
                    op_name: event.check_id.clone(),
                    reason: if table {
                        "constant table bounds not established for equivalence"
                    } else {
                        "arithmetic definedness not established for equivalence"
                    }
                    .into(),
                };
                if let Err(fail) =
                    UncheckedObligation::new("pass4", check, &old_ir.unit_id).audit_opaque(&[gap])
                {
                    return Ok((
                        vec![fail.into_receipt(event.provenance.clone())],
                        true,
                        Some(true),
                        sep_stats,
                    ));
                }
            }
        }
    }

    // 4. Preflight Gate 2: Active non-discarded permutation check (`VACUOUS_PERMUTATION`)
    {
        let roots = [tr_old.live_at_end, tr_new.live_at_end];
        let sliced = dag.collect_slice(&roots);
        let mut decls = sliced.declarations;
        merge_decls(&mut decls, &contract_decls);
        let mut asserts = sliced.assertions;
        asserts.extend(contract_premises.clone());
        asserts.push(format!(
            "(or {} {})",
            dag.name(tr_old.live_at_end),
            dag.name(tr_new.live_at_end)
        ));
        let alive_q = SmtQuerySpec::new(
            "p4_preflight_alive",
            "pass4",
            "pass4.preflight.vacuous_permutation",
            &old_ir.unit_id,
            decls,
            asserts,
        );
        let out = dispatcher.solve(&alive_q)?;
        if out.status != SolverStatus::Sat {
            return Ok((
                vec![ObligationEvidence {
                    pass_id: "pass4".to_string(),
                    check_id: "pass4.preflight.vacuous_permutation".to_string(),
                    solver: out.solver.as_str().to_string(),
                    solver_version: out.solver_version,
                    execution_mode: out.execution_mode,
                    logic: out.logic,
                    query_sha256: Some(out.query_sha256),
                    elapsed_ms: out.elapsed_ms,
                    counterexample: None,
                    provenance: vec![],
                    detail: Some(
                        "VACUOUS_PERMUTATION: 100% of threads/fragments are discarded under active premises"
                            .to_string(),
                    ),
                }.unknown()],
                true,
                Some(true),
                sep_stats,
            ));
        }
    }

    // 5. Align observable outputs
    let mut keys: BTreeSet<String> = BTreeSet::new();
    for k in tr_old.outputs.keys() {
        keys.insert(k.clone());
    }
    for k in tr_new.outputs.keys() {
        keys.insert(k.clone());
    }

    if keys.is_empty() {
        // If no outputs, check if opaque instructions exist in either IR
        let mut all_opaques = tr_old.opaque_nodes.clone();
        all_opaques.extend(tr_new.opaque_nodes.clone());
        let ob = match UncheckedObligation::new("pass4", "pass4.equiv.no_outputs", &old_ir.unit_id)
            .audit_opaque(&all_opaques)
        {
            Ok(clean) => {
                let slice = dag.collect_slice(&[tr_old.live_at_end, tr_new.live_at_end]);
                let mut decls = slice.declarations;
                merge_decls(&mut decls, &contract_decls);
                let mut asserts = slice.assertions;
                asserts.extend(contract_premises);
                asserts.push(format!(
                    "(distinct {} {})",
                    dag.name(tr_old.live_at_end),
                    dag.name(tr_new.live_at_end)
                ));
                let q = SmtQuerySpec::new(
                    "p4_liveness",
                    "pass4",
                    "pass4.equiv.no_outputs",
                    &old_ir.unit_id,
                    decls,
                    asserts,
                );
                match clean
                    .inherit_verified_vacuity(&vac_token, false)?
                    .verify_with_solver(&q, dispatcher)
                {
                    Ok(v) => v.bind_provenance(vec![], None).finalize().into_receipt(),
                    Err(Ok(fail)) => fail.into_receipt(None, vec![], None),
                    Err(Err(e)) => return Err(e.into()),
                }
            }
            Err(fail) => fail.into_receipt(vec![]),
        };
        return Ok((vec![ob], true, Some(true), sep_stats));
    }

    let key_vec: Vec<String> = keys.into_iter().collect();

    // 6. Verification of every observable output (small batches stay on calling thread)
    let lane_obs: Result<Vec<ObligationReceipt>, PassError> = crate::try_map_indexed(
        &key_vec,
        |_, key| {
            let check_id = format!("pass4.equiv.{key}");
            let (Some(old_ob), Some(new_ob)) = (tr_old.outputs.get(key), tr_new.outputs.get(key))
            else {
                return Ok(ObligationEvidence {
                    pass_id: "pass4".to_string(),
                    check_id,
                    solver: "structural_static".to_string(),
                    solver_version: concat!("pass4_equiv:", env!("CARGO_PKG_VERSION")).to_string(),
                    execution_mode: "static_check".to_string(),
                    logic: "N/A".to_string(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: None,
                    provenance: vec![],
                    detail: Some(format!("observable '{key}' present on only one side")),
                }
                .violation());
            };

            let mut old_scalars = Vec::new();
            let mut new_scalars = Vec::new();
            old_ob.val.flatten_scalars(&mut old_scalars);
            new_ob.val.flatten_scalars(&mut new_scalars);
            if old_scalars.len() != new_scalars.len() || old_scalars.is_empty() {
                return Ok(ObligationEvidence {
                    pass_id: "pass4".to_string(),
                    check_id,
                    solver: "structural_static".to_string(),
                    solver_version: concat!("pass4_equiv:", env!("CARGO_PKG_VERSION")).to_string(),
                    execution_mode: "static_check".to_string(),
                    logic: "N/A".to_string(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: None,
                    provenance: new_ob.provenance.clone(),
                    detail: Some(format!(
                        "observable '{key}' arity mismatch ({} vs {})",
                        old_scalars.len(),
                        new_scalars.len()
                    )),
                }
                .violation());
            }

            let mut roots = vec![old_ob.after_discard_node, new_ob.after_discard_node];
            roots.extend_from_slice(&old_scalars);
            roots.extend_from_slice(&new_scalars);
            let sliced = dag.collect_slice(&roots);

            // Fail-closed Opaque gate!
            let clean = match UncheckedObligation::new("pass4", &check_id, &old_ir.unit_id)
                .audit_opaque(&sliced.opaque_refs)
            {
                Ok(c) => c,
                Err(fail) => return Ok(fail.into_receipt(new_ob.provenance.clone())),
            };

            // Instantiate call-site math envelopes if any math sites exist
            let env = instantiate_math_envelopes(&dag, &sliced.math_sites);

            let mut decls = sliced.declarations;
            merge_decls(&mut decls, &contract_decls);
            let mut base_asserts = sliced.assertions;
            base_asserts.extend(dag.relevant_extra_assertions(&decls));
            base_asserts.extend(contract_premises.clone());
            base_asserts.extend(env.assertions.clone());

            // Preflight Gate 3: NO_FINITE_REFERENCE check (if FP output is never finite)
            if let Some(&first_old) = old_scalars.first() {
                if let Some(SmtSort::Fp(w)) = dag.sort_of(first_old) {
                    if comp_spec.nan_rule == "disallow_nan" || comp_spec.inf_rule == "disallow_inf"
                    {
                        let mut fin_asserts = base_asserts.clone();
                        fin_asserts.push(dag.name(old_ob.after_discard_node).to_owned());
                        let fo = dag.name(first_old);
                        fin_asserts.push(format!(
                            "(and (not (fp.isNaN {fo})) (not (fp.isInfinite {fo})))"
                        ));
                        let fin_q = SmtQuerySpec::new(
                            format!("p4_finref_{key}"),
                            "pass4",
                            "pass4.preflight.no_finite_reference",
                            &old_ir.unit_id,
                            decls.clone(),
                            fin_asserts,
                        );
                        let fin_out = dispatcher.solve(&fin_q)?;
                        if fin_out.status != SolverStatus::Sat {
                            return Ok(ObligationEvidence {
                                pass_id: "pass4".to_string(),
                                check_id: "pass4.preflight.no_finite_reference".to_string(),
                                solver: fin_out.solver.as_str().to_string(),
                                solver_version: fin_out.solver_version,
                                execution_mode: fin_out.execution_mode,
                                logic: fin_out.logic,
                                query_sha256: Some(fin_out.query_sha256),
                                elapsed_ms: fin_out.elapsed_ms,
                                counterexample: None,
                                provenance: new_ob.provenance.clone(),
                                detail: Some(format!(
                                    "NO_FINITE_REFERENCE: reference FP{w} output '{key}' is never finite"
                                )),
                            }.unknown());
                        }
                    }

                    // Preflight Gate 4: UNFALSIFIABLE_COMPARATOR probe
                    if comp_spec.mode == ComparisonMode::StrictEpsilon {
                        if let Some(eps) = comp_spec.epsilon {
                            if eps >= 1e38 {
                                return Ok(ObligationEvidence {
                                    pass_id: "pass4".to_string(),
                                    check_id: "pass4.preflight.unfalsifiable_comparator".to_string(),
                                    solver: "preflight_comparator_probe".to_string(),
                                    solver_version: env!("CARGO_PKG_VERSION").to_string(),
                                    execution_mode: "static_check".to_string(),
                                    logic: "N/A".to_string(),
                                    query_sha256: None,
                                    elapsed_ms: 0,
                                    counterexample: None,
                                    provenance: new_ob.provenance.clone(),
                                    detail: Some(format!(
                                        "UNFALSIFIABLE_COMPARATOR: epsilon {eps} saturates binary{w} range"
                                    )),
                                }.unknown());
                            }
                        }
                    }
                }
            }

            // Build violation predicate across all scalar lanes of this observable
            let mut lane_viols = Vec::new();
            for (&a, &b) in old_scalars.iter().zip(new_scalars.iter()) {
                let (an, bn) = (dag.name(a), dag.name(b));
                let viol = match (dag.sort_of(a), dag.sort_of(b)) {
                    (Some(SmtSort::Fp(wa)), Some(SmtSort::Fp(wb))) if wa == wb => {
                        build_fp_violation_smt2(an, bn, wa, &comp_spec)
                    }
                    _ => format!("(distinct {an} {bn})"),
                };
                lane_viols.push(viol);
            }
            let val_viol = if let [only] = lane_viols.as_mut_slice() {
                std::mem::take(only)
            } else {
                format!("(or {})", lane_viols.join(" "))
            };
            let old_ad = dag.name(old_ob.after_discard_node);
            let new_ad = dag.name(new_ob.after_discard_node);
            let reach_diff = format!("(distinct {old_ad} {new_ad})");
            let both_live_viol = format!("(and {old_ad} {new_ad} {val_viol})");
            let full_viol = format!("(or {reach_diff} {both_live_viol})");

            let mut main_asserts = base_asserts;
            main_asserts.push(full_viol);

            let query = SmtQuerySpec::new(
                if distinct {
                    format!("p4_distinct_{key}")
                } else {
                    format!("p4_equiv_{key}")
                },
                "pass4",
                &check_id,
                &old_ir.unit_id,
                decls,
                main_asserts,
            );

            match clean
                .inherit_verified_vacuity(&vac_token, false)?
                .verify_with_solver(&query, dispatcher)
            {
                Ok(verified) => Ok(verified
                    .bind_provenance(
                        new_ob.provenance.clone(),
                        Some(format!(
                            "observable '{key}' equivalent under {:?}",
                            comp_spec.mode
                        )),
                    )
                    .finalize()
                    .into_receipt()),
                Err(Ok(non_proven)) => {
                    if env.has_approx_envelope
                        && matches!(non_proven, NonProvenOutcome::Violation { .. })
                    {
                        return Ok(confirm_math_witness(
                            dispatcher,
                            &query,
                            non_proven.outcome(),
                            &sliced.math_sites,
                            new_ob.provenance.clone(),
                            None,
                        )?);
                    }
                    let mut extra = BTreeMap::new();
                    extra.insert("observable".to_string(), json!(key));
                    if distinct {
                        extra.insert("binding_layout".into(), json!("distinct physical buffers"));
                    }
                    let model = &non_proven.outcome().model;
                    let lanes = old_scalars.iter().zip(&new_scalars).enumerate().filter_map(
                        |(i, (&a, &b))| Some((i, model.get(dag.name(a))?, model.get(dag.name(b))?)),
                    );
                    if let Some((lane, av, bv)) = lanes
                        .clone()
                        .find(|(_, a, b)| a != b)
                        .or_else(|| lanes.into_iter().next())
                    {
                        extra.insert("lane".into(), json!(lane));
                        extra.insert("old_value".into(), av.to_json_value());
                        extra.insert("new_value".into(), bv.to_json_value());
                    }
                    let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                        Some(merge_counterexample_fields(non_proven.outcome(), extra))
                    } else {
                        None
                    };
                    Ok(non_proven.into_receipt(
                        cx,
                        new_ob.provenance.clone(),
                        Some(format!("observable '{key}' divergence detected")),
                    ))
                }
                Err(Err(e)) => Err(PassError::Smt(e)),
            }
        },
    );

    let mut obs = lane_obs?;
    obs.extend(binding_coverage);
    Ok((obs, true, Some(true), sep_stats))
}

pub(crate) fn merge_decls(dst: &mut Vec<String>, extra: &[String]) {
    let mut existing: BTreeSet<String> = dst.iter().filter_map(|d| extract_decl_name(d)).collect();
    for d in extra {
        if let Some(name) = extract_decl_name(d) {
            if existing.insert(name) {
                dst.push(d.clone());
            }
        }
    }
}

pub fn extract_decl_name(decl: &str) -> Option<String> {
    let t = decl.trim();
    let rest = t
        .strip_prefix("(declare-const ")
        .or_else(|| t.strip_prefix("(declare-fun "))
        .or_else(|| t.strip_prefix("(define-fun "))?;
    let name = rest.split_whitespace().next()?;
    Some(name.trim_matches('|').to_string())
}
