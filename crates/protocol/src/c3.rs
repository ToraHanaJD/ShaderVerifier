use crate::error::ProtocolError;
use crate::induction::solve_implication;
use crate::ir::{C3OwnershipSpec, GhostMonoKind, ProtocolIr, VarType};
use crate::receipt::{C3FramingSummary, CtiWitness, ProtocolSmtObligation, ProtocolVerdict};
use crate::smt_encode::{bv64_lit, smt_and, SmtTerm, UnboundedContext};
use std::collections::{BTreeMap, BTreeSet};
use sv_smt::{SmtQuerySpec, SolverDispatcher, SolverOutcome, SolverStatus};

#[derive(Debug, Clone)]
pub struct C3RunOutput {
    pub verdict: ProtocolVerdict,
    pub verdict_banner: String,
    pub obligations: Vec<ProtocolSmtObligation>,
    pub summary: C3FramingSummary,
    pub cti_witness: Option<CtiWitness>,
    pub detail: String,
}

fn to_ob(
    id: &str,
    phase: &str,
    expected: &str,
    out: &SolverOutcome,
    detail: Option<String>,
) -> ProtocolSmtObligation {
    ProtocolSmtObligation {
        obligation_id: id.to_string(),
        phase: phase.to_string(),
        expected: expected.to_string(),
        status: format!("{:?}", out.status).to_ascii_lowercase(),
        solver: out.solver.as_str().to_string(),
        solver_version: out.solver_version.clone(),
        execution_mode: out.execution_mode.clone(),
        logic: out.logic.clone(),
        query_sha256: out.query_sha256.clone(),
        elapsed_ms: out.elapsed_ms,
        detail,
    }
}

fn encode_ghost_monotonic(spec: &C3OwnershipSpec, pre: &str, post: &str) -> String {
    let mut parts = Vec::with_capacity(spec.ghost_vars.len());
    for gv in &spec.ghost_vars {
        let a = format!("{pre}__{}", gv.var);
        let b = format!("{post}__{}", gv.var);
        match gv.kind {
            GhostMonoKind::NonDecreasingInt => {
                parts.push(format!("(bvule {a} {b})"));
            }
            GhostMonoKind::MonotoneFalseToTrue => {
                parts.push(format!("(=> {a} {b})"));
            }
        }
    }
    smt_and(parts)
}

fn encode_ghost_inv(
    ctx: &mut UnboundedContext<'_>,
    spec: &C3OwnershipSpec,
    prefix: &str,
) -> Result<String, ProtocolError> {
    let empty = BTreeMap::new();
    let mut parts = Vec::with_capacity(spec.ghost_invariants.len());
    for gi in &spec.ghost_invariants {
        parts.push(ctx.encode_expr(prefix, &empty, &gi.expr, true)?.code);
    }
    Ok(smt_and(parts))
}

fn encode_slot_inv(
    ctx: &mut UnboundedContext<'_>,
    spec: &C3OwnershipSpec,
    prefix: &str,
    slot_term: &str,
) -> Result<String, ProtocolError> {
    let mut env = BTreeMap::new();
    env.insert(spec.slot_var.clone(), SmtTerm::bv_term(slot_term));
    let mut parts = Vec::with_capacity(spec.slot_invariants.len());
    for si in &spec.slot_invariants {
        parts.push(ctx.encode_expr(prefix, &env, &si.expr, true)?.code);
    }
    Ok(smt_and(parts))
}

fn encode_slot_maps_equal(
    ir: &ProtocolIr,
    domain: &str,
    pre: &str,
    post: &str,
    slot_term: &str,
) -> String {
    let mut eqs = Vec::new();
    for v in &ir.variables {
        if let VarType::Map { domain: md, .. } = &v.ty {
            if md == domain {
                eqs.push(format!(
                    "(= ({post}__{} {slot_term}) ({pre}__{} {slot_term}))",
                    v.name, v.name
                ));
            }
        }
    }
    smt_and(eqs)
}

fn ownership_state(
    ctx: &mut UnboundedContext<'_>,
    spec: &C3OwnershipSpec,
    prefix: &str,
    slot: &str,
) -> Result<(String, String), ProtocolError> {
    let env = BTreeMap::from([(spec.slot_var.clone(), SmtTerm::bv_term(slot))]);
    Ok((
        ctx.encode_expr(prefix, &env, &spec.ownership_token.owned_predicate, true)?
            .code,
        ctx.encode_expr(prefix, &env, &spec.ownership_token.retired_predicate, true)?
            .code,
    ))
}
fn encode_no_double_alloc_token(
    ctx: &mut UnboundedContext<'_>,
    spec: &C3OwnershipSpec,
    prefix: &str,
    slot_term: &str,
    owner_fn: &str,
) -> Result<String, ProtocolError> {
    let mut env = BTreeMap::new();
    env.insert(spec.slot_var.clone(), SmtTerm::bv_term(slot_term));
    let owned = ctx
        .encode_expr(prefix, &env, &spec.ownership_token.owned_predicate, true)?
        .code;
    let retired = ctx
        .encode_expr(prefix, &env, &spec.ownership_token.retired_predicate, true)?
        .code;
    // Exclusive linear ownership token: cpuOwners(t) == (if owned && !retired then 1 else 0),
    // guaranteeing cpuOwners(t) <= 1 (NoDoubleAllocation) and retired => cpuOwners(t) == 0.
    let expected = format!(
        "(ite (and {owned} (not {retired})) {} {})",
        bv64_lit(1),
        bv64_lit(0)
    );
    Ok(format!(
        "(and (= ({owner_fn} {slot_term}) {expected}) (and (bvule ({owner_fn} {slot_term}) {}) (=> {retired} (= ({owner_fn} {slot_term}) {}))))",
        bv64_lit(1),
        bv64_lit(0)
    ))
}

/// Single-resource ownership proof with monotonic ghost state
/// + Disjoint Local Frame Rule + Global Pool-Wide Action Framing.
pub fn run_c3_ownership_framing(
    ir: &ProtocolIr,
    dispatcher: &SolverDispatcher,
) -> Result<C3RunOutput, ProtocolError> {
    let spec = ir.c3_spec.as_ref().ok_or_else(|| {
        ProtocolError::Validation(format!(
            "protocol '{}' does not declare a c3_spec ownership/framing specification",
            ir.model_id
        ))
    })?;

    // Fail-closed coverage check: every declared protocol action must be classified in c3_spec.
    let classified: BTreeSet<&str> = spec
        .local_actions
        .iter()
        .chain(spec.ghost_actions.iter())
        .chain(spec.global_actions.iter())
        .map(String::as_str)
        .collect();
    for act in &ir.actions {
        if !classified.contains(act.id.as_str()) {
            return Err(ProtocolError::Validation(format!(
                "c3_spec omits action '{}': every protocol action must be verified under local, ghost, or global framing",
                act.id
            )));
        }
    }

    let token = &spec.ownership_token;
    if ![&token.acquire_action, &token.release_action]
        .iter()
        .all(|id| spec.local_actions.contains(id))
        || token.acquire_action == token.release_action
        || classified.len()
            != spec.local_actions.len() + spec.ghost_actions.len() + spec.global_actions.len()
    {
        return Err(ProtocolError::Validation(
            "ownership requires distinct, classified acquire and release actions".into(),
        ));
    }
    for a in &ir.actions {
        let local = spec.local_actions.contains(&a.id);
        if (local
            && !matches!(a.params.as_slice(), [crate::ActionParam::Domain{domain,..}] if domain == &spec.domain))
            || (!local && !a.params.is_empty())
        {
            return Err(ProtocolError::Validation(format!(
                "unsupported C3 footprint for {}",
                a.id
            )));
        }
    }
    for v in &ir.variables {
        if !matches!(&v.ty, VarType::Map{domain,..} if domain == &spec.domain)
            && !spec.ghost_vars.iter().any(|g| g.var == v.name)
        {
            return Err(ProtocolError::Validation(format!(
                "unclassified C3 state component {}",
                v.name
            )));
        }
    }
    let mut obligations = Vec::new();
    let mut local_verified = Vec::new();
    let mut ghost_verified = Vec::new();
    let mut global_verified = Vec::new();
    let mut failed_obligations = Vec::new();
    let mut first_cti: Option<CtiWitness> = None;

    let mut record_fail =
        |ob_id: &str, action: &str, clause: &str, out: &SolverOutcome, msg: String| {
            failed_obligations.push(ob_id.to_string());
            if first_cti.is_none() && out.status == SolverStatus::Sat {
                first_cti = Some(CtiWitness {
                    is_reachable_violation: false,
                    obligation_id: ob_id.to_string(),
                    action: action.to_string(),
                    broken_clause: clause.to_string(),
                    model: out.raw_model.clone(),
                    detail: msg,
                });
            }
        };

    // 1. Vacuity: Init is SAT under unbounded symbolic bounds.
    {
        let mut ctx = UnboundedContext::new(ir)?;
        ctx.declare_state("s0")?;
        let (_, in_d) = ctx.fresh_domain_const("t_vac", &spec.domain)?;
        let mut asserts = ctx.param_bounds.clone();
        asserts.push(in_d);
        asserts.push(ctx.encode_state_type_ok("s0")?);
        asserts.push(ctx.encode_init("s0")?);
        asserts.extend(ctx.default_parameters()?);
        for a in &ir.assumptions {
            asserts.push(ctx.encode_expr("s0", &BTreeMap::new(), &a.expr, true)?.code);
        }
        asserts.extend(ctx.count_axioms(true, None)?);
        let q = SmtQuerySpec::new(
            format!("{}__c3_vacuity_init", ir.model_id),
            "protocol_c3",
            "c3.vacuity_init",
            &ir.model_id,
            ctx.decls,
            asserts,
        );
        let out = dispatcher.solve(&q)?;
        obligations.push(to_ob("c3.vacuity_init", "c3_vacuity", "sat", &out, None));
        if out.status != SolverStatus::Sat {
            record_fail(
                "c3.vacuity_init",
                "Init",
                "Vacuity",
                &out,
                "C3 Init vacuity check failed".into(),
            );
        }
    }

    // 2. Base Case: Init(s0) => I_ghost(s0) /\ I_slot(t, s0) /\ OwnershipToken(t, s0).
    {
        let mut ctx = UnboundedContext::new(ir)?;
        ctx.declare_state("s0")?;
        ctx.decls
            .push("(declare-fun owner_s0 ((_ BitVec 65)) (_ BitVec 65))".to_string());
        let (t_base, in_d) = ctx.fresh_domain_const("t_base", &spec.domain)?;
        let g_inv = encode_ghost_inv(&mut ctx, spec, "s0")?;
        let s_inv = encode_slot_inv(&mut ctx, spec, "s0", &t_base)?;
        let own = encode_no_double_alloc_token(&mut ctx, spec, "s0", &t_base, "owner_s0")?;
        let mut asserts = ctx.param_bounds.clone();
        asserts.push(in_d);
        asserts.push(ctx.encode_init("s0")?);
        asserts.push(format!("(= (owner_s0 {t_base}) {})", bv64_lit(0)));
        asserts.extend(ctx.count_axioms(true, None)?);
        asserts.push(format!(
            "(not (and (and {g_inv} {s_inv}) (and {own} {})))",
            ctx.encode_state_type_ok("s0")?
        ));
        let q = SmtQuerySpec::new(
            format!("{}__c3_base_case", ir.model_id),
            "protocol_c3",
            "c3.base_case",
            &ir.model_id,
            ctx.decls,
            asserts,
        );
        let out = solve_implication(ir, dispatcher, &q, &mut obligations, "c3_base")?;
        if out.status != SolverStatus::Unsat {
            record_fail(
                "c3.base_case",
                "Init",
                "GhostAndSlotBase",
                &out,
                "C3 base case failed".into(),
            );
        }
    }

    // 3. Monotonic Ghost Frame Stability:
    // Any framed slot t_frame with unchanged local maps preserves I_slot(t_frame) under monotonic ghost advance (same retirement regime).
    {
        let mut ctx = UnboundedContext::new(ir)?;
        ctx.declare_state("s0")?;
        ctx.declare_state("s1")?;
        let (t_frame, in_d) = ctx.fresh_domain_const("t_frame", &spec.domain)?;
        let g0 = encode_ghost_inv(&mut ctx, spec, "s0")?;
        let g1 = encode_ghost_inv(&mut ctx, spec, "s1")?;
        let mono = encode_ghost_monotonic(spec, "s0", "s1");
        let s0_inv = encode_slot_inv(&mut ctx, spec, "s0", &t_frame)?;
        let s1_inv = encode_slot_inv(&mut ctx, spec, "s1", &t_frame)?;
        let maps_eq = encode_slot_maps_equal(ir, &spec.domain, "s0", "s1", &t_frame);

        let mut asserts = ctx.param_bounds.clone();
        asserts.push(in_d);
        asserts.push(ctx.encode_state_type_ok("s0")?);
        asserts.push(ctx.encode_state_type_ok("s1")?);
        asserts.push(g0);
        asserts.push(g1);
        asserts.push(mono);
        if let Some(ret_v) = &spec.global_retire_var {
            asserts.push(format!("(= s1__{ret_v} s0__{ret_v})"));
        }
        asserts.push(maps_eq);
        asserts.push(s0_inv);
        asserts.extend(ctx.count_axioms(false, None)?);
        asserts.push(format!("(not {s1_inv})"));

        let q = SmtQuerySpec::new(
            format!("{}__c3_monotonic_frame_stability", ir.model_id),
            "protocol_c3",
            "c3.monotonic_frame_stability",
            &ir.model_id,
            ctx.decls,
            asserts,
        );
        let out = solve_implication(ir, dispatcher, &q, &mut obligations, "c3_frame_rule")?;
        if out.status != SolverStatus::Unsat {
            record_fail(
                "c3.monotonic_frame_stability",
                "MonotonicGhostAdvance",
                "FrameStability",
                &out,
                "Slot invariant is not stable under monotonic ghost advance".into(),
            );
        }
    }

    // 4. Exclusive Ownership Token NoDoubleAllocation(t):
    // If slot t already holds ownership token (`owned_predicate(t)` == true), `acquire_action(t)` MUST be disabled!
    if let Some(acq) = ir
        .actions
        .iter()
        .find(|a| a.id == spec.ownership_token.acquire_action)
    {
        let mut ctx = UnboundedContext::new(ir)?;
        ctx.declare_state("s0")?;
        ctx.declare_state("s1")?;
        let (t_own, in_d) = ctx.fresh_domain_const("t_own", &spec.domain)?;
        let mut env = BTreeMap::new();
        env.insert(spec.slot_var.clone(), SmtTerm::bv_term(t_own.clone()));
        let already_owned = ctx
            .encode_expr("s0", &env, &spec.ownership_token.owned_predicate, true)?
            .code;
        let mut args = BTreeMap::new();
        args.insert(
            acq.params[0].name().to_string(),
            SmtTerm::bv_term(t_own.clone()),
        );
        let act_f = ctx.encode_action(acq, "s0", "s1", &args)?;
        let g0 = encode_ghost_inv(&mut ctx, spec, "s0")?;
        let s0_inv = encode_slot_inv(&mut ctx, spec, "s0", &t_own)?;

        let mut asserts = ctx.param_bounds.clone();
        asserts.push(in_d);
        asserts.push(ctx.encode_state_type_ok("s0")?);
        asserts.push(g0);
        asserts.push(s0_inv);
        asserts.push(act_f);
        asserts.extend(ctx.count_axioms(false, Some(acq))?);
        asserts.push(already_owned);

        let ob_id = format!("c3.ownership.no_double_allocation.{}", acq.id);
        let q = SmtQuerySpec::new(
            format!("{}__{ob_id}", ir.model_id),
            "protocol_c3",
            &ob_id,
            &ir.model_id,
            ctx.decls,
            asserts,
        );
        let out = solve_implication(ir, dispatcher, &q, &mut obligations, "c3_ownership")?;
        if out.status != SolverStatus::Unsat {
            record_fail(
                &ob_id,
                &acq.id,
                "NoDoubleAllocation",
                &out,
                "Already-owned slot could be double-acquired".into(),
            );
        }
    }

    // 5. Pure Ghost Actions (e.g. GpuCompleteFence): preserve ghost inv, advance monotonically, leave all slots untouched.
    for gname in &spec.ghost_actions {
        let act =
            ir.actions.iter().find(|a| a.id == *gname).ok_or_else(|| {
                ProtocolError::Validation(format!("missing ghost action '{gname}'"))
            })?;
        let mut ctx = UnboundedContext::new(ir)?;
        ctx.declare_state("s0")?;
        ctx.declare_state("s1")?;
        let (t_frame, in_d) = ctx.fresh_domain_const("t_frame", &spec.domain)?;
        let empty = BTreeMap::new();
        let act_f = ctx.encode_action(act, "s0", "s1", &empty)?;
        let g0 = encode_ghost_inv(&mut ctx, spec, "s0")?;
        let g1 = encode_ghost_inv(&mut ctx, spec, "s1")?;
        let mono = encode_ghost_monotonic(spec, "s0", "s1");
        let maps_eq = encode_slot_maps_equal(ir, &spec.domain, "s0", "s1", &t_frame);
        let (o0, _) = ownership_state(&mut ctx, spec, "s0", &t_frame)?;
        let (o1, _) = ownership_state(&mut ctx, spec, "s1", &t_frame)?;
        let mut goal = vec![
            g1,
            mono,
            maps_eq,
            format!("(= {o0} {o1})"),
            ctx.encode_state_type_ok("s1")?,
        ];
        if let Some(ret_v) = &spec.global_retire_var {
            goal.push(format!("(= s1__{ret_v} s0__{ret_v})"));
        }

        let mut asserts = ctx.param_bounds.clone();
        asserts.push(in_d);
        asserts.push(ctx.encode_state_type_ok("s0")?);
        asserts.push(g0);
        asserts.push(act_f);
        asserts.extend(ctx.count_axioms(false, Some(act))?);
        asserts.push(format!("(not {})", smt_and(goal)));

        let ob_id = format!("c3.ghost_action.{gname}");
        let q = SmtQuerySpec::new(
            format!("{}__{ob_id}", ir.model_id),
            "protocol_c3",
            &ob_id,
            &ir.model_id,
            ctx.decls,
            asserts,
        );
        let out = solve_implication(ir, dispatcher, &q, &mut obligations, "c3_ghost_action")?;
        if out.status == SolverStatus::Unsat {
            ghost_verified.push(gname.clone());
        } else {
            record_fail(
                &ob_id,
                gname,
                "GhostActionMonotonicityAndFraming",
                &out,
                format!("Pure ghost action '{gname}' violated ghost invariant, monotonicity, or slot frame"),
            );
        }
    }

    // 6. Local single-resource actions:
    // Active slot t_act preserves ghost inv, monotonic ghost advance, and I_slot(t_act);
    // Any disjoint slot t_other != t_act has unchanged local maps (hence framed via monotonic_frame_stability!).
    for lname in &spec.local_actions {
        let act =
            ir.actions.iter().find(|a| a.id == *lname).ok_or_else(|| {
                ProtocolError::Validation(format!("missing local action '{lname}'"))
            })?;
        let mut ctx = UnboundedContext::new(ir)?;
        ctx.declare_state("s0")?;
        ctx.declare_state("s1")?;
        let (t_act, in_act) = ctx.fresh_domain_const("t_act", &spec.domain)?;
        let (t_other, in_other) = ctx.fresh_domain_const("t_other", &spec.domain)?;

        let mut env = BTreeMap::new();
        if let Some(first_param) = act.params.first() {
            env.insert(
                first_param.name().to_string(),
                SmtTerm::bv_term(t_act.clone()),
            );
        }
        let act_f = ctx.encode_action(act, "s0", "s1", &env)?;
        let g0 = encode_ghost_inv(&mut ctx, spec, "s0")?;
        let g1 = encode_ghost_inv(&mut ctx, spec, "s1")?;
        let mono = encode_ghost_monotonic(spec, "s0", "s1");
        let s0_act = encode_slot_inv(&mut ctx, spec, "s0", &t_act)?;
        let s1_act = encode_slot_inv(&mut ctx, spec, "s1", &t_act)?;
        let other_unchanged = encode_slot_maps_equal(ir, &spec.domain, "s0", "s1", &t_other);

        let (owned0, _) = ownership_state(&mut ctx, spec, "s0", &t_act)?;
        let (owned1, retired1) = ownership_state(&mut ctx, spec, "s1", &t_act)?;
        let transfer = if lname == &token.acquire_action {
            format!("(and (not {owned0}) {owned1})")
        } else if lname == &token.release_action {
            format!("(and {owned0} (not {owned1}))")
        } else {
            format!("(= {owned0} {owned1})")
        };
        let other_pre = encode_slot_inv(&mut ctx, spec, "s0", &t_other)?;
        let other_post = encode_slot_inv(&mut ctx, spec, "s1", &t_other)?;
        let (other0, _) = ownership_state(&mut ctx, spec, "s0", &t_other)?;
        let (other1, _) = ownership_state(&mut ctx, spec, "s1", &t_other)?;
        let mut goal = vec![
            format!("(=> (distinct {t_act} {t_other}) (and {other_post} (= {other0} {other1})))"),
            transfer,
            format!("(=> {retired1} (not {owned1}))"),
            ctx.encode_state_type_ok("s1")?,
            g1,
            mono,
            s1_act,
            format!("(=> (not (= {t_other} {t_act})) {other_unchanged})"),
        ];
        if let Some(ret_v) = &spec.global_retire_var {
            goal.push(format!("(= s1__{ret_v} s0__{ret_v})"));
        }

        let mut asserts = ctx.param_bounds.clone();
        asserts.push(in_act);
        asserts.push(in_other);
        asserts.push(ctx.encode_state_type_ok("s0")?);
        asserts.push(g0);
        asserts.push(s0_act);
        asserts.push(other_pre);
        asserts.push(act_f);
        asserts.extend(ctx.count_axioms(false, Some(act))?);
        asserts.push(format!("(not {})", smt_and(goal)));

        let ob_id = format!("c3.local_action.{lname}");
        let q = SmtQuerySpec::new(
            format!("{}__{ob_id}", ir.model_id),
            "protocol_c3",
            &ob_id,
            &ir.model_id,
            ctx.decls,
            asserts,
        );
        let out = solve_implication(ir, dispatcher, &q, &mut obligations, "c3_local_action")?;
        if out.status == SolverStatus::Unsat {
            local_verified.push(lname.clone());
        } else {
            record_fail(
                &ob_id,
                lname,
                "LocalFootprintAndDisjointFrame",
                &out,
                format!("Local action '{lname}' failed active slot or disjoint frame proof"),
            );
        }
    }

    // 7. Global actions that may update multiple resources:
    // Explicit global framing proof over an arbitrary slot `t_any in Domain` (simultaneously checking
    // both modified slots AND framed non-modified slots!).
    for gname in &spec.global_actions {
        let act =
            ir.actions.iter().find(|a| a.id == *gname).ok_or_else(|| {
                ProtocolError::Validation(format!("missing global action '{gname}'"))
            })?;
        let mut ctx = UnboundedContext::new(ir)?;
        ctx.declare_state("s0")?;
        ctx.declare_state("s1")?;
        let (t_any, in_any) = ctx.fresh_domain_const("t_any", &spec.domain)?;
        let empty = BTreeMap::new();
        let act_f = ctx.encode_action(act, "s0", "s1", &empty)?;
        let g0 = encode_ghost_inv(&mut ctx, spec, "s0")?;
        let g1 = encode_ghost_inv(&mut ctx, spec, "s1")?;
        let mono = encode_ghost_monotonic(spec, "s0", "s1");

        // Instantiate pre-state slot invariant on ALL ground terms in Domain (t_any + any witness slots)
        let terms = ctx
            .ground_terms
            .get(&spec.domain)
            .cloned()
            .unwrap_or_default();
        let mut pre_slot_invs = Vec::with_capacity(terms.len());
        for t in terms {
            let in_d = ctx.in_domain(&t, &spec.domain)?;
            let si = encode_slot_inv(&mut ctx, spec, "s0", &t)?;
            pre_slot_invs.push(format!("(=> {in_d} {si})"));
        }
        let s1_any = encode_slot_inv(&mut ctx, spec, "s1", &t_any)?;

        let mut asserts = ctx.param_bounds.clone();
        asserts.push(in_any);
        asserts.push(ctx.encode_state_type_ok("s0")?);
        asserts.push(g0);
        asserts.extend(pre_slot_invs);
        asserts.push(act_f);
        let (owned0, _) = ownership_state(&mut ctx, spec, "s0", &t_any)?;
        let (owned1, retired1) = ownership_state(&mut ctx, spec, "s1", &t_any)?;
        asserts.extend(ctx.count_axioms(false, Some(act))?);
        asserts.push(format!(
            "(not (and (and {g1} {mono}) (and (and {s1_any} {}) (= {owned1} (and {owned0} (not {retired1}))))))",
            ctx.encode_state_type_ok("s1")?
        ));

        let ob_id = format!("c3.global_frame.{gname}");
        let q = SmtQuerySpec::new(
            format!("{}__{ob_id}", ir.model_id),
            "protocol_c3",
            &ob_id,
            &ir.model_id,
            ctx.decls,
            asserts,
        );
        let out = solve_implication(ir, dispatcher, &q, &mut obligations, "c3_global_frame")?;
        if out.status == SolverStatus::Unsat {
            global_verified.push(gname.clone());
        } else {
            record_fail(
                &ob_id,
                gname,
                "GlobalPoolFraming",
                &out,
                format!(
                    "Global pool action '{gname}' broke C3 ghost/slot framing invariant (status={:?})",
                    out.status
                ),
            );
        }
    }

    // 8. Safety Entailment: I_ghost(s0) /\ (\forall t. I_slot(t, s0)) => Safety(s0).
    let defined = crate::validate::unbounded_definedness(ir)?;
    for sf in ir.safety.iter().chain([&defined]) {
        let mut ctx = UnboundedContext::new(ir)?;
        ctx.declare_state("s0")?;
        let empty = BTreeMap::new();
        let sf_t = ctx.encode_expr("s0", &empty, &sf.expr, false)?;
        let g0 = encode_ghost_inv(&mut ctx, spec, "s0")?;
        let terms = ctx
            .ground_terms
            .get(&spec.domain)
            .cloned()
            .unwrap_or_default();
        let mut slot_hyps = Vec::new();
        for t in terms {
            let in_d = ctx.in_domain(&t, &spec.domain)?;
            let si = encode_slot_inv(&mut ctx, spec, "s0", &t)?;
            slot_hyps.push(format!("(=> {in_d} {si})"));
        }
        let mut asserts = ctx.param_bounds.clone();
        asserts.push(ctx.encode_state_type_ok("s0")?);
        asserts.push(g0);
        asserts.extend(slot_hyps);
        asserts.extend(ctx.count_axioms(false, None)?);
        asserts.push(format!("(not {})", sf_t.code));

        let ob_id = format!("c3.safety_entail.{}", sf.id);
        let q = SmtQuerySpec::new(
            format!("{}__{ob_id}", ir.model_id),
            "protocol_c3",
            &ob_id,
            &ir.model_id,
            ctx.decls,
            asserts,
        );
        let out = solve_implication(ir, dispatcher, &q, &mut obligations, "c3_safety_entailment")?;
        if out.status != SolverStatus::Unsat {
            record_fail(
                &ob_id,
                "SafetyEntailment",
                &sf.id,
                &out,
                format!("C3 invariants do not entail Safety clause '{}'", sf.id),
            );
        }
    }

    let summary = C3FramingSummary {
        domain: spec.domain.clone(),
        ghost_vars: spec.ghost_vars.iter().map(|g| g.var.clone()).collect(),
        ownership_token: spec.ownership_token.token_name.clone(),
        local_actions_verified: local_verified,
        ghost_actions_verified: ghost_verified,
        global_actions_verified: global_verified,
        failed_obligations: failed_obligations.clone(),
    };

    if failed_obligations.is_empty() {
        Ok(C3RunOutput {
            verdict: ProtocolVerdict::Proven,
            verdict_banner: "PROVEN".to_string(),
            obligations,
            summary,
            cti_witness: None,
            detail: format!(
                "C3 single-resource ownership ({}) + monotonic ghost state + local/global framing proved Safety across arbitrary {} slots",
                spec.ownership_token.token_name, spec.domain
            ),
        })
    } else {
        Ok(C3RunOutput {
            verdict: ProtocolVerdict::InductionFailed,
            verdict_banner: "INDUCTION_FAILED / UNKNOWN".to_string(),
            obligations,
            summary,
            cti_witness: first_cti,
            detail: format!(
                "C3 framing proof intercepted broken obligation(s): {}",
                failed_obligations.join(", ")
            ),
        })
    }
}
