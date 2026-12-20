use crate::error::ProtocolError;
use crate::ir::{NamedFormula, ProtocolIr};
use crate::receipt::{CtiWitness, ProtocolSmtObligation, ProtocolVerdict};
use crate::smt_encode::UnboundedContext;
use std::collections::BTreeMap;
use sv_smt::{SmtQuerySpec, SolverDispatcher, SolverOutcome, SolverStatus};

#[derive(Debug, Clone)]
pub struct InductionRunOutput {
    pub verdict: ProtocolVerdict,
    pub verdict_banner: String,
    pub obligations: Vec<ProtocolSmtObligation>,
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

/// The final assertion is the negated conclusion. Check exactly the remaining antecedent
/// before accepting UNSAT as a proof. Both dispatches enter the evidence ledger.
pub(crate) fn solve_implication(
    ir: &ProtocolIr,
    dispatcher: &SolverDispatcher,
    q: &SmtQuerySpec,
    obligations: &mut Vec<ProtocolSmtObligation>,
    phase: &str,
) -> Result<SolverOutcome, ProtocolError> {
    let mut premise = q.clone();
    if premise.assertions.pop().is_none() {
        return Err(ProtocolError::Smt("missing proof conclusion".into()));
    }
    premise
        .assertions
        .extend(UnboundedContext::new(ir)?.default_parameters()?);
    premise.check_id.push_str(".premise");
    premise.query_id.push_str(".premise");
    let mut sat = dispatcher.solve(&premise)?;
    obligations.push(to_ob(
        &premise.check_id,
        "premise_nonempty",
        "sat",
        &sat,
        None,
    ));
    if sat.status != SolverStatus::Sat {
        sat.status = SolverStatus::Unknown;
        sat.raw_model.clear();
        return Ok(sat);
    }
    let out = dispatcher.solve(q)?;
    obligations.push(to_ob(&q.check_id, phase, "unsat", &out, None));
    Ok(out)
}

/// Unbounded Parameterized Induction (`QF_UFBV` via Ackermann ground-term Skolemization):
/// 1. `vacuity_init`: `ParamBounds /\ Init(s0)` -> SAT
/// 2. `base_case`: `ParamBounds /\ Init(s0) /\ ~Inv_c(s0)` -> UNSAT
/// 3. `inductive_step`: for every action `A` and invariant clause `c`:
///    `ParamBounds /\ TypeOK(s0) /\ Inv(s0) /\ Action_A(s0, s1) /\ ~Inv_c(s1)` -> UNSAT
///    (If SAT: MUST return honest `INDUCTION_FAILED / UNKNOWN` CTI — NEVER `VIOLATION`!)
/// 4. `safety_entailment`: for every Safety clause `s`:
///    `ParamBounds /\ TypeOK(s0) /\ Inv(s0) /\ ~Safety_s(s0)` -> UNSAT
pub fn run_unbounded_induction(
    ir: &ProtocolIr,
    dispatcher: &SolverDispatcher,
) -> Result<InductionRunOutput, ProtocolError> {
    let invs: &[NamedFormula] = if ir.inductive_invariants.is_empty() {
        &ir.safety
    } else {
        &ir.inductive_invariants
    };
    if invs.is_empty() {
        return Err(ProtocolError::Validation(
            "no invariant clauses available for unbounded induction".into(),
        ));
    }

    let mut obligations = Vec::new();
    let empty_env = BTreeMap::new();

    // 1. Vacuity check on Init with symbolic unbounded bounds.
    {
        let mut ctx = UnboundedContext::new(ir)?;
        ctx.declare_state("s0")?;
        for dom in ir.domains.keys() {
            let _ = ctx.fresh_domain_const("vac_elem", dom)?;
        }
        let mut asserts = ctx.param_bounds.clone();
        // Register the same cardinalities without assuming any invariant.
        for inv in invs {
            ctx.encode_expr("s0", &empty_env, &inv.expr, true)?;
        }
        for a in &ir.assumptions {
            asserts.push(ctx.encode_expr("s0", &empty_env, &a.expr, true)?.code);
        }
        asserts.push(ctx.encode_state_type_ok("s0")?);
        asserts.push(ctx.encode_init("s0")?);
        asserts.extend(ctx.count_axioms(true, None)?);
        asserts.extend(ctx.default_parameters()?);
        let spec = SmtQuerySpec::new(
            format!("{}__ind_vacuity_init", ir.model_id),
            "protocol_induction",
            "ind.vacuity_init",
            &ir.model_id,
            ctx.decls,
            asserts,
        );
        let out = dispatcher.solve(&spec)?;
        obligations.push(to_ob("ind.vacuity_init", "vacuity", "sat", &out, None));
        if out.status != SolverStatus::Sat {
            return Ok(InductionRunOutput {
                verdict: ProtocolVerdict::ToolError,
                verdict_banner: "TOOL_ERROR(vacuous_init)".to_string(),
                obligations,
                cti_witness: None,
                detail: format!("Unbounded induction Init vacuity failed ({:?})", out.status),
            });
        }
    }

    // 2. Base Case: Init(s0) => Inv_c(s0) for every clause c.
    for clause in invs {
        let mut ctx = UnboundedContext::new(ir)?;
        ctx.declare_state("s0")?;
        for d in ir.domains.keys() {
            ctx.fresh_domain_const("type_slot", d)?;
        }
        // Encode negated conclusion FIRST so Skolem constants enter `ground_terms` before encoding `Init`!
        let pos_clause = ctx.encode_expr("s0", &empty_env, &clause.expr, false)?;
        let mut asserts = ctx.param_bounds.clone();
        for a in &ir.assumptions {
            asserts.push(ctx.encode_expr("s0", &empty_env, &a.expr, true)?.code);
        }
        asserts.push(ctx.encode_init("s0")?);
        asserts.extend(ctx.count_axioms(true, None)?);
        asserts.push(format!(
            "(not (and {} {}))",
            pos_clause.code,
            ctx.encode_state_type_ok("s0")?
        ));

        let ob_id = format!("ind.base.{}", clause.id);
        let spec = SmtQuerySpec::new(
            format!("{}__{ob_id}", ir.model_id),
            "protocol_induction",
            &ob_id,
            &ir.model_id,
            ctx.decls,
            asserts,
        );
        let out = solve_implication(ir, dispatcher, &spec, &mut obligations, "base_case")?;
        if out.status != SolverStatus::Unsat {
            return Ok(InductionRunOutput {
                verdict: ProtocolVerdict::InductionFailed,
                verdict_banner: "INDUCTION_FAILED / UNKNOWN".to_string(),
                obligations,
                cti_witness: (out.status == SolverStatus::Sat).then(|| CtiWitness {
                    is_reachable_violation: false,
                    obligation_id: ob_id,
                    action: "Init".to_string(),
                    broken_clause: clause.id.clone(),
                    model: out.raw_model,
                    detail: format!(
                        "Base case failed for invariant clause '{}' (status={:?})",
                        clause.id, out.status
                    ),
                }),
                detail: format!("Induction base case failed on clause '{}'", clause.id),
            });
        }
    }

    // 3. Inductive Step: Inv(s0) /\ Action_A(s0, s1) => Inv_c(s1) for every action A and clause c.
    for act in &ir.actions {
        for clause in invs {
            let mut ctx = UnboundedContext::new(ir)?;
            ctx.declare_state("s0")?;
            ctx.declare_state("s1")?;

            // Encode negated post-state clause FIRST so post-state Skolem index enters `ground_terms`!
            for d in ir.domains.keys() {
                ctx.fresh_domain_const("type_slot", d)?;
            }
            let post_clause = ctx.encode_expr("s1", &empty_env, &clause.expr, false)?;
            // Encode action SECOND so action params & existential witnesses enter `ground_terms`!
            let act_formula = ctx.encode_action(act, "s0", "s1", &empty_env)?;

            let mut asserts = ctx.param_bounds.clone();
            // Encode pre-state assumptions and all pre-state invariant clauses over the complete ground term universe!
            for assum in &ir.assumptions {
                asserts.push(ctx.encode_expr("s0", &empty_env, &assum.expr, true)?.code);
            }
            for pre_inv in invs {
                asserts.push(ctx.encode_expr("s0", &empty_env, &pre_inv.expr, true)?.code);
            }
            asserts.push(act_formula);
            asserts.push(ctx.encode_state_type_ok("s0")?);
            asserts.extend(ctx.count_axioms(false, Some(act))?);
            asserts.push(format!(
                "(not (and {} {}))",
                post_clause.code,
                ctx.encode_state_type_ok("s1")?
            ));

            let ob_id = format!("ind.step.{}.{}", act.id, clause.id);
            let spec = SmtQuerySpec::new(
                format!("{}__{ob_id}", ir.model_id),
                "protocol_induction",
                &ob_id,
                &ir.model_id,
                ctx.decls,
                asserts,
            );
            let out = solve_implication(ir, dispatcher, &spec, &mut obligations, "inductive_step")?;

            match out.status {
                SolverStatus::Unsat => {}
                SolverStatus::Sat => {
                    // HONEST VERDICT REDLINE: Inductive step SAT is a Counterexample-To-Induction (CTI),
                    // NOT a proven Init-reachable VIOLATION!
                    return Ok(InductionRunOutput {
                        verdict: ProtocolVerdict::InductionFailed,
                        verdict_banner: "INDUCTION_FAILED / UNKNOWN".to_string(),
                        obligations,
                        cti_witness: (out.status == SolverStatus::Sat).then(|| CtiWitness {
                            is_reachable_violation: false,
                            obligation_id: ob_id.clone(),
                            action: act.id.clone(),
                            broken_clause: clause.id.clone(),
                            model: out.raw_model,
                            detail: format!(
                                "Inductive step SAT on action '{}' / clause '{}': spurious or unrooted CTI (not proven reachable from Init; never mislabeled VIOLATION)",
                                act.id, clause.id
                            ),
                        }),
                        detail: format!(
                            "INDUCTION_FAILED / UNKNOWN: Counterexample-To-Induction (CTI) found on action '{}' for clause '{}'",
                            act.id, clause.id
                        ),
                    });
                }
                SolverStatus::Timeout => {
                    return Ok(InductionRunOutput {
                        verdict: ProtocolVerdict::Timeout,
                        verdict_banner: "TIMEOUT".to_string(),
                        obligations,
                        cti_witness: None,
                        detail: format!("Inductive step timed out on {ob_id}"),
                    });
                }
                SolverStatus::Unknown => {
                    return Ok(InductionRunOutput {
                        verdict: ProtocolVerdict::Unknown,
                        verdict_banner: "UNKNOWN".to_string(),
                        obligations,
                        cti_witness: None,
                        detail: format!("Inductive step returned UNKNOWN on {ob_id}"),
                    });
                }
                SolverStatus::Error => {
                    return Ok(InductionRunOutput {
                        verdict: ProtocolVerdict::ToolError,
                        verdict_banner: "TOOL_ERROR".to_string(),
                        obligations,
                        cti_witness: None,
                        detail: out
                            .error_message
                            .unwrap_or_else(|| format!("SMT error on {ob_id}")),
                    });
                }
            }
        }
    }

    // 4. Safety Entailment: Inv(s0) => Safety_s(s0) for every Safety clause s.
    let defined = crate::validate::unbounded_definedness(ir)?;
    for sf in ir.safety.iter().chain([&defined]) {
        let mut ctx = UnboundedContext::new(ir)?;
        ctx.declare_state("s0")?;
        for d in ir.domains.keys() {
            ctx.fresh_domain_const("type_slot", d)?;
        }
        let sf_term = ctx.encode_expr("s0", &empty_env, &sf.expr, false)?;
        let mut asserts = ctx.param_bounds.clone();
        for assum in &ir.assumptions {
            asserts.push(ctx.encode_expr("s0", &empty_env, &assum.expr, true)?.code);
        }
        for pre_inv in invs {
            asserts.push(ctx.encode_expr("s0", &empty_env, &pre_inv.expr, true)?.code);
        }
        asserts.push(ctx.encode_state_type_ok("s0")?);
        asserts.extend(ctx.count_axioms(false, None)?);
        asserts.push(format!("(not {})", sf_term.code));

        let ob_id = format!("ind.entail.{}", sf.id);
        let spec = SmtQuerySpec::new(
            format!("{}__{ob_id}", ir.model_id),
            "protocol_induction",
            &ob_id,
            &ir.model_id,
            ctx.decls,
            asserts,
        );
        let out = solve_implication(ir, dispatcher, &spec, &mut obligations, "safety_entailment")?;
        if out.status != SolverStatus::Unsat {
            return Ok(InductionRunOutput {
                verdict: ProtocolVerdict::InductionFailed,
                verdict_banner: "INDUCTION_FAILED / UNKNOWN".to_string(),
                obligations,
                cti_witness: (out.status == SolverStatus::Sat).then(|| CtiWitness {
                    is_reachable_violation: false,
                    obligation_id: ob_id,
                    action: "SafetyEntailment".to_string(),
                    broken_clause: sf.id.clone(),
                    model: out.raw_model,
                    detail: format!(
                        "Inductive invariant does not entail Safety clause '{}' (status={:?})",
                        sf.id, out.status
                    ),
                }),
                detail: format!("Safety entailment failed on clause '{}'", sf.id),
            });
        }
    }

    let ob_count = obligations.len();
    Ok(InductionRunOutput {
        verdict: ProtocolVerdict::Proven,
        verdict_banner: "PROVEN".to_string(),
        obligations,
        cti_witness: None,
        detail: format!(
            "Parameterized induction proved Safety over symbolic BV64 bounds ({ob_count} recorded premise and proof queries)"
        ),
    })
}
