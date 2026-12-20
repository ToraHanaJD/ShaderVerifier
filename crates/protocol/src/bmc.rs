use crate::error::ProtocolError;
use crate::explicit::replay_and_validate_bmc_action_trace;
use crate::ir::ProtocolIr;
use crate::receipt::{ProtocolSmtObligation, ProtocolVerdict, ValidatedTrace, WitnessResult};
use crate::smt_encode::{
    declare_finite_state, decode_bmc_action_trace_from_outcome, encode_finite_assumptions,
    encode_finite_bmc_ssa_prefix, encode_finite_expr, encode_finite_init, encode_finite_type_ok,
    smt_or,
};
use std::collections::BTreeMap;
use sv_smt::{
    SmtQuerySpec, SolverChoice, SolverDispatcher, SolverKind, SolverOutcome, SolverStatus,
};

#[derive(Debug, Clone)]
pub struct BmcRunOutput {
    pub verdict: ProtocolVerdict,
    pub verdict_banner: String,
    pub bound_k: usize,
    pub obligations: Vec<ProtocolSmtObligation>,
    pub witnesses: Vec<WitnessResult>,
    pub counterexample: Option<ValidatedTrace>,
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

/// Route `QF_BV` BMC queries in `SolverChoice::Auto` to Bitwuzla when available
/// (respecting any explicit `--solver z3|bitwuzla|cvc5` override).
fn solve_bmc_query(
    dispatcher: &SolverDispatcher,
    spec: &SmtQuerySpec,
) -> Result<SolverOutcome, ProtocolError> {
    if dispatcher.config.choice == SolverChoice::Auto
        && spec.logic == "QF_BV"
        && dispatcher.bitwuzla.available
    {
        return Ok(dispatcher.solve_on(
            spec,
            SolverKind::Bitwuzla,
            dispatcher.config.timeout_ms,
        )?);
    }
    Ok(dispatcher.solve(spec)?)
}

/// Full-Prefix `0..k` Symbolic BMC (`QF_BV`) via COI-clean functional SSA `define-fun` unrolling:
/// For every Safety clause `S_c`, proves
/// `Init(s_0) /\ (/\_{i=0}^{k-1} [Next]_vars(s_i, s_{i+1})) /\ (\/_{j=0}^{k} ~S_c(s_j))`
/// plus non-vacuity `Init` check and optional concretely validated reachability witness queries.
pub fn run_full_prefix_bmc(
    ir: &ProtocolIr,
    bound_k: usize,
    requested_witnesses: &[String],
    dispatcher: &SolverDispatcher,
) -> Result<BmcRunOutput, ProtocolError> {
    crate::ir::validate_protocol_ir(ir)?;
    crate::validate::check(ir, crate::validate::Mode::FiniteSmt)?;
    if bound_k > 4096 {
        return Err(ProtocolError::Validation("BMC horizon exceeds 4096".into()));
    }
    for name in requested_witnesses {
        if name != "*" && name != "all" && !ir.witnesses.iter().any(|w| &w.id == name) {
            return Err(ProtocolError::Validation(format!(
                "unknown requested witness '{name}'"
            )));
        }
    }
    let mut obligations = Vec::new();
    let mut witnesses_out = Vec::new();

    // 1. Non-vacuity check: Init(s_0) /\ TypeOK(s_0) /\ Assumptions(s_0) must be SAT.
    let mut init_decls = Vec::new();
    declare_finite_state(ir, "s0", &mut init_decls)?;
    let init_assertions = vec![
        encode_finite_type_ok(ir, "s0")?,
        encode_finite_init(ir, "s0", None)?,
        encode_finite_assumptions(ir, "s0", None)?,
    ];
    let vac_spec = SmtQuerySpec::new(
        format!("{}__bmc_vacuity_init", ir.model_id),
        "protocol_bmc",
        "bmc.vacuity_init",
        &ir.model_id,
        init_decls,
        init_assertions,
    );
    let vac_out = solve_bmc_query(dispatcher, &vac_spec)?;
    obligations.push(to_ob("bmc.vacuity_init", "vacuity", "sat", &vac_out, None));
    if vac_out.status != SolverStatus::Sat {
        return Ok(BmcRunOutput {
            verdict: ProtocolVerdict::ToolError,
            verdict_banner: "TOOL_ERROR(vacuous_init)".to_string(),
            bound_k,
            obligations,
            witnesses: witnesses_out,
            counterexample: None,
            detail: format!("Init vacuity check failed (status={:?})", vac_out.status),
        });
    }

    // 2. Build shared COI-clean functional SSA `define-fun` prefix for steps 0..=bound_k.
    let ssa = encode_finite_bmc_ssa_prefix(ir, bound_k)?;
    let empty_env = BTreeMap::new();

    // Query evaluation errors before interpreting UNSAT as evidence of Safety.
    let valid = crate::validate::definedness(ir)?;
    let mut first_undefined = Vec::new();
    for j in 0..=bound_k {
        let ok = encode_finite_expr(ir, &format!("s{j}"), None, &empty_env, &valid)?.code;
        first_undefined.push(format!("(not {ok})"));
    }
    let mut asserts = ssa.assertions.clone();
    asserts.push(smt_or(first_undefined));
    let check = SmtQuerySpec::new(
        format!("{}__bmc_defined", ir.model_id),
        "protocol_bmc",
        "bmc.defined",
        &ir.model_id,
        ssa.decls.clone(),
        asserts,
    );
    let result = solve_bmc_query(dispatcher, &check)?;
    obligations.push(to_ob("bmc.defined", "definedness", "unsat", &result, None));
    if result.status != SolverStatus::Unsat {
        return Ok(BmcRunOutput {
            verdict: if result.status == SolverStatus::Sat {
                ProtocolVerdict::ToolError
            } else {
                ProtocolVerdict::Unknown
            },
            verdict_banner: "UNVERIFIED(bmc_definedness)".into(),
            bound_k,
            obligations,
            witnesses: witnesses_out,
            counterexample: None,
            detail: format!(
                "Reachable IR operations could not be certified in range ({:?})",
                result.status
            ),
        });
    }

    // 3. Per-Safety-clause full-prefix disjunction `\/_{j=0}^{k} ~S_c(s_j)` (exact De Morgan split).
    let mut any_timeout = false;
    let mut any_unknown = false;
    let mut first_error: Option<String> = None;

    for sf in &ir.safety {
        let mut neg_disj = Vec::with_capacity(bound_k + 1);
        for step in 0..=bound_k {
            let p = format!("s{step}");
            let safe_j = encode_finite_expr(ir, &p, None, &empty_env, &sf.expr)?.code;
            neg_disj.push(format!("(not {safe_j})"));
        }
        let mut clause_asserts = ssa.assertions.clone();
        clause_asserts.push(smt_or(neg_disj));

        let cid = format!("bmc.full_prefix_0_to_{bound_k}.{}", sf.id);
        let clause_spec = SmtQuerySpec::new(
            format!("{}__{cid}", ir.model_id),
            "protocol_bmc",
            &cid,
            &ir.model_id,
            ssa.decls.clone(),
            clause_asserts,
        );
        let clause_out = solve_bmc_query(dispatcher, &clause_spec)?;
        obligations.push(to_ob(
            &cid,
            "bmc_safety",
            "unsat",
            &clause_out,
            sf.description.clone(),
        ));

        match clause_out.status {
            SolverStatus::Unsat => {}
            SolverStatus::Sat => {
                let decoded = decode_bmc_action_trace_from_outcome(
                    ir,
                    &clause_out,
                    &ssa.init_choice_vars,
                    bound_k,
                )?;
                match replay_and_validate_bmc_action_trace(
                    ir,
                    &decoded.init_choices,
                    &decoded.action_steps,
                    "safety_violation",
                    Some(&sf.expr),
                ) {
                    Ok(trace) => {
                        let violated_step = trace.steps.len().saturating_sub(1);
                        let clause_name = trace
                            .violated_clause
                            .clone()
                            .unwrap_or_else(|| sf.id.clone());
                        return Ok(BmcRunOutput {
                            verdict: ProtocolVerdict::Violation,
                            verdict_banner: "VIOLATION".to_string(),
                            bound_k,
                            obligations,
                            witnesses: witnesses_out,
                            counterexample: Some(trace),
                            detail: format!(
                                "Full-prefix BMC 0..{bound_k} found concretely validated Init-reachable Safety violation ({clause_name}) at step {violated_step}"
                            ),
                        });
                    }
                    Err(e) => {
                        return Ok(BmcRunOutput {
                            verdict: ProtocolVerdict::ToolError,
                            verdict_banner: "TOOL_ERROR(bmc_trace_validation_failed)".to_string(),
                            bound_k,
                            obligations,
                            witnesses: witnesses_out,
                            counterexample: None,
                            detail: format!(
                                "SMT BMC returned SAT on clause '{}', but concrete trace validation from Init failed ({e}); refusing unvalidated VIOLATION",
                                sf.id
                            ),
                        });
                    }
                }
            }
            SolverStatus::Timeout => {
                any_timeout = true;
            }
            SolverStatus::Unknown => {
                any_unknown = true;
            }
            SolverStatus::Error => {
                if first_error.is_none() {
                    first_error = Some(
                        clause_out
                            .error_message
                            .unwrap_or_else(|| format!("SMT solver error on clause '{}'", sf.id)),
                    );
                }
            }
        }
    }

    // 4. Run requested reachability witness queries (or all declared witnesses if "*" / "all").
    let witness_targets: Vec<_> = if requested_witnesses.iter().any(|w| w == "*" || w == "all") {
        ir.witnesses.iter().collect()
    } else {
        ir.witnesses
            .iter()
            .filter(|w| requested_witnesses.iter().any(|req| req == &w.id))
            .collect()
    };

    for w in witness_targets {
        let mut w_disj = Vec::with_capacity(bound_k + 1);
        for step in 0..=bound_k {
            let p = format!("s{step}");
            w_disj.push(encode_finite_expr(ir, &p, None, &empty_env, &w.expr)?.code);
        }
        let mut w_asserts = ssa.assertions.clone();
        w_asserts.push(smt_or(w_disj));
        let wid = format!("bmc.witness.{}", w.id);
        let w_spec = SmtQuerySpec::new(
            format!("{}__{wid}", ir.model_id),
            "protocol_bmc",
            &wid,
            &ir.model_id,
            ssa.decls.clone(),
            w_asserts,
        );
        let w_out = solve_bmc_query(dispatcher, &w_spec)?;
        obligations.push(to_ob(
            &wid,
            "bmc_witness",
            "sat",
            &w_out,
            w.description.clone(),
        ));

        let trace = if w_out.status == SolverStatus::Sat {
            let decoded =
                decode_bmc_action_trace_from_outcome(ir, &w_out, &ssa.init_choice_vars, bound_k)?;
            replay_and_validate_bmc_action_trace(
                ir,
                &decoded.init_choices,
                &decoded.action_steps,
                "reachability_witness",
                Some(&w.expr),
            )
            .ok()
        } else {
            None
        };

        witnesses_out.push(WitnessResult {
            witness_id: w.id.clone(),
            reachable: w_out.status == SolverStatus::Sat && trace.is_some(),
            query_sha256: w_out.query_sha256.clone(),
            trace,
        });
    }

    // 5. Honest graded verdict classification.
    if let Some(err) = first_error {
        return Ok(BmcRunOutput {
            verdict: ProtocolVerdict::ToolError,
            verdict_banner: "TOOL_ERROR".to_string(),
            bound_k,
            obligations,
            witnesses: witnesses_out,
            counterexample: None,
            detail: err,
        });
    }
    if any_timeout {
        return Ok(BmcRunOutput {
            verdict: ProtocolVerdict::Timeout,
            verdict_banner: format!("TIMEOUT(0..{bound_k})"),
            bound_k,
            obligations,
            witnesses: witnesses_out,
            counterexample: None,
            detail: format!("Full-prefix BMC 0..{bound_k} timed out on one or more Safety clauses"),
        });
    }
    if any_unknown {
        return Ok(BmcRunOutput {
            verdict: ProtocolVerdict::Unknown,
            verdict_banner: format!("UNKNOWN(0..{bound_k})"),
            bound_k,
            obligations,
            witnesses: witnesses_out,
            counterexample: None,
            detail: format!(
                "Full-prefix BMC 0..{bound_k} returned UNKNOWN on one or more Safety clauses"
            ),
        });
    }
    if !witnesses_out.is_empty() && witnesses_out.iter().any(|w| !w.reachable) {
        return Ok(BmcRunOutput {
            verdict: ProtocolVerdict::Unknown,
            verdict_banner: format!("UNKNOWN(witness_unreachable_within_0..{bound_k})"),
            bound_k,
            obligations,
            witnesses: witnesses_out,
            counterexample: None,
            detail: format!(
                "Full-prefix BMC 0..{bound_k} was UNSAT for all Safety clauses, but one or more required non-vacuity reachability witnesses failed to fire within 0..{bound_k}"
            ),
        });
    }

    Ok(BmcRunOutput {
        verdict: ProtocolVerdict::BoundedProven,
        verdict_banner: format!("BOUNDED_PROVEN(0..{bound_k})"),
        bound_k,
        obligations,
        witnesses: witnesses_out,
        counterexample: None,
        detail: format!(
            "Full-prefix BMC proved all {} Safety clauses across prefixes 0..{bound_k} (honestly bounded; not unbounded PROVEN)",
            ir.safety.len()
        ),
    })
}
