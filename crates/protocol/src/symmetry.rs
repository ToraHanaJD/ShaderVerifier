use crate::error::ProtocolError;
use crate::explicit::SymmetryOrbitTable;
use crate::ir::{ProtocolIr, SymmetryGroupKind};
use crate::receipt::{ProtocolEngineMode, ProtocolSmtObligation, SymmetryReport};
use crate::smt_encode::{
    declare_finite_state, encode_finite_assumptions, encode_finite_init, encode_finite_next,
    encode_finite_safety, encode_finite_type_ok, PermView,
};
use sv_smt::{SmtQuerySpec, SolverDispatcher, SolverOutcome, SolverStatus};

const MAX_SYM_DOMAIN: usize = 8;

fn inverse_perm(perm: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; perm.len()];
    for (i, &p) in perm.iter().enumerate() {
        if p >= 1 && p <= perm.len() {
            inv[p - 1] = i + 1;
        }
    }
    inv
}

/// Minimal generating set for `S_N` (swap (1 2) + full N-cycle) or `Z_N` (full N-cycle).
pub fn group_generators(group: SymmetryGroupKind, n: usize) -> Vec<(String, Vec<usize>)> {
    if n <= 1 || group == SymmetryGroupKind::None {
        return Vec::new();
    }
    let mut gens = Vec::new();
    let mut cycle: Vec<usize> = (1..=n).map(|k| if k == n { 1 } else { k + 1 }).collect();
    if group == SymmetryGroupKind::FullSymmetric && n >= 3 {
        let mut swap: Vec<usize> = (1..=n).collect();
        swap.swap(0, 1);
        gens.push(("swap_1_2".to_string(), swap));
        gens.push((format!("cycle_{n}"), cycle));
    } else if group == SymmetryGroupKind::FullSymmetric && n == 2 {
        cycle = vec![2, 1];
        gens.push(("swap_1_2".to_string(), cycle));
    } else {
        gens.push((format!("cycle_{n}"), cycle));
    }
    gens
}

fn generate_all_group_elements(
    group: SymmetryGroupKind,
    n: usize,
) -> Result<Vec<Vec<usize>>, ProtocolError> {
    if n == 0 || n > MAX_SYM_DOMAIN {
        return Err(ProtocolError::Validation(format!(
            "symmetry domain size {n} outside supported 1..={MAX_SYM_DOMAIN}"
        )));
    }
    match group {
        SymmetryGroupKind::None => Ok(vec![(1..=n).collect()]),
        SymmetryGroupKind::Cyclic => {
            let mut elems = Vec::with_capacity(n);
            for shift in 0..n {
                let p: Vec<usize> = (0..n).map(|i| ((i + shift) % n) + 1).collect();
                elems.push(p);
            }
            Ok(elems)
        }
        SymmetryGroupKind::FullSymmetric => {
            if n > 5 {
                return Err(ProtocolError::Validation(format!(
                    "explicit full orbit enumeration S_{n} exceeds safety bound N<=5"
                )));
            }
            let mut cur: Vec<usize> = (1..=n).collect();
            let mut out = Vec::new();
            heap_permute(n, &mut cur, &mut out);
            out.sort();
            Ok(out)
        }
    }
}

fn heap_permute(k: usize, arr: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
    if k <= 1 {
        out.push(arr.clone());
        return;
    }
    heap_permute(k - 1, arr, out);
    for i in 0..(k - 1) {
        if k.is_multiple_of(2) {
            arr.swap(i, k - 1);
        } else {
            arr.swap(0, k - 1);
        }
        heap_permute(k - 1, arr, out);
    }
}

pub fn build_orbit_table(
    domain: &str,
    domain_size: usize,
    group: SymmetryGroupKind,
) -> Result<SymmetryOrbitTable, ProtocolError> {
    let raw_elems = generate_all_group_elements(group, domain_size)?;
    let mut perms = Vec::with_capacity(raw_elems.len());
    let mut inv_perms = Vec::with_capacity(raw_elems.len());
    for elem in &raw_elems {
        let inv = inverse_perm(elem);
        let mut p_arr = [0u8; MAX_SYM_DOMAIN];
        let mut i_arr = [0u8; MAX_SYM_DOMAIN];
        for (idx, (&pv, &iv)) in elem.iter().zip(inv.iter()).enumerate() {
            p_arr[idx] = (pv - 1) as u8;
            i_arr[idx] = (iv - 1) as u8;
        }
        perms.push(p_arr);
        inv_perms.push(i_arr);
    }
    Ok(SymmetryOrbitTable {
        domain: domain.to_string(),
        domain_size,
        perms,
        inv_perms,
    })
}

fn outcome_to_obligation(
    id: &str,
    phase: &str,
    outcome: &SolverOutcome,
    detail: Option<String>,
) -> ProtocolSmtObligation {
    ProtocolSmtObligation {
        obligation_id: id.to_string(),
        phase: phase.to_string(),
        expected: "unsat".to_string(),
        status: format!("{:?}", outcome.status).to_ascii_lowercase(),
        solver: outcome.solver.as_str().to_string(),
        solver_version: outcome.solver_version.clone(),
        execution_mode: outcome.execution_mode.clone(),
        logic: outcome.logic.clone(),
        query_sha256: outcome.query_sha256.clone(),
        elapsed_ms: outcome.elapsed_ms,
        detail,
    }
}

/// Mandatory Admissibility Side-Condition gate (symmetry reduction):
/// Verifies via SMT (`QF_BV`) that every generator `pi in Gen(G)` leaves:
/// 1. `Init`,
/// 2. `Assumptions/Contracts`,
/// 3. `Safety`, and
/// 4. `Next`
///
/// strictly equivariant (`xor == UNSAT`), and unconditionally rejects symmetry in Liveness mode.
pub fn check_symmetry_admissibility(
    ir: &ProtocolIr,
    mode: ProtocolEngineMode,
    requested_domain: Option<&str>,
    requested_group: Option<SymmetryGroupKind>,
    dispatcher: &SolverDispatcher,
) -> Result<(SymmetryReport, Option<SymmetryOrbitTable>), ProtocolError> {
    if mode == ProtocolEngineMode::Liveness {
        return Ok((
            SymmetryReport {
                requested: true,
                domain: requested_domain
                    .map(str::to_owned)
                    .or_else(|| ir.symmetry.as_ref().map(|s| s.domain.clone())),
                group: "FORBIDDEN_IN_LIVENESS".to_string(),
                admissible: false,
                applied: false,
                generators_checked: 0,
                rejection_reason: Some(
                    "Symmetry reduction is strictly Safety-only and forbidden for temporal Liveness checking"
                        .to_string(),
                ),
                obligations: Vec::new(),
            },
            None,
        ));
    }

    let (domain, group) = match (requested_domain, requested_group) {
        (Some(d), Some(g)) => (d.to_string(), g),
        (None, Some(g)) => {
            let d = ir
                .symmetry
                .as_ref()
                .map(|s| s.domain.clone())
                .or_else(|| ir.domains.keys().next().cloned())
                .ok_or_else(|| {
                    ProtocolError::Validation("no domain available for symmetry check".into())
                })?;
            (d, g)
        }
        (Some(d), None) => {
            let g = ir
                .symmetry
                .as_ref()
                .filter(|s| s.domain == d)
                .map(|s| s.group)
                .unwrap_or(SymmetryGroupKind::FullSymmetric);
            (d.to_string(), g)
        }
        (None, None) => match &ir.symmetry {
            Some(s) => (s.domain.clone(), s.group),
            None => {
                return Ok((
                    SymmetryReport {
                        requested: true,
                        domain: None,
                        group: "NONE".to_string(),
                        admissible: false,
                        applied: false,
                        generators_checked: 0,
                        rejection_reason: Some("protocol declares no symmetry group".to_string()),
                        obligations: Vec::new(),
                    },
                    None,
                ));
            }
        },
    };

    if group == SymmetryGroupKind::None {
        return Ok((
            SymmetryReport {
                requested: true,
                domain: Some(domain),
                group: "NONE".to_string(),
                admissible: false,
                applied: false,
                generators_checked: 0,
                rejection_reason: Some(
                    ir.symmetry
                        .as_ref()
                        .map(|s| s.rationale.clone())
                        .filter(|r| !r.is_empty())
                        .unwrap_or_else(|| {
                            "symmetry group is declared NONE (asymmetric monotonic identifiers)"
                                .to_string()
                        }),
                ),
                obligations: Vec::new(),
            },
            None,
        ));
    }

    crate::ir::validate_protocol_ir(ir)?;
    crate::validate::check(ir, crate::validate::Mode::FiniteSmt)?;
    let dom_size = ir.domain_size(&domain)? as usize;
    if dom_size > MAX_SYM_DOMAIN {
        return Err(ProtocolError::Validation(
            "symmetry domain exceeds implementation limit".into(),
        ));
    }
    let generators = group_generators(group, dom_size);
    if generators.is_empty() {
        return Ok((
            SymmetryReport {
                requested: true,
                domain: Some(domain),
                group: group.as_str().to_string(),
                admissible: false,
                applied: false,
                generators_checked: 0,
                rejection_reason: Some(format!(
                    "trivial domain size {dom_size} has no non-identity symmetry generators"
                )),
                obligations: Vec::new(),
            },
            None,
        ));
    }

    let mut decls_1 = Vec::new();
    declare_finite_state(ir, "s0", &mut decls_1)?;
    let type_ok_0 = encode_finite_type_ok(ir, "s0")?;
    let init_0 = encode_finite_init(ir, "s0", None)?;
    let contract_0 = encode_finite_assumptions(ir, "s0", None)?;
    let safety_0 = encode_finite_safety(ir, "s0", None)?;

    let mut decls_2 = decls_1.clone();
    declare_finite_state(ir, "s1", &mut decls_2)?;
    let type_ok_1 = encode_finite_type_ok(ir, "s1")?;
    let next_01 = encode_finite_next(ir, "s0", "s1", None)?;

    let semantics = crate::validate::definedness(ir)?;
    let defined = |p: Option<&PermView>| {
        crate::smt_encode::encode_finite_expr(ir, "s0", p, &Default::default(), &semantics)
            .map(|t| t.code)
    };
    let defined_0 = defined(None)?;
    let mut obligations = Vec::new();
    let mut rejection: Option<String> = None;

    for (gen_name, perm) in &generators {
        let inv = inverse_perm(perm);
        let pv = PermView {
            domain: &domain,
            perm,
            inv: &inv,
        };

        let init_pi = encode_finite_init(ir, "s0", Some(&pv))?;
        let contract_pi = encode_finite_assumptions(ir, "s0", Some(&pv))?;
        let safety_pi = encode_finite_safety(ir, "s0", Some(&pv))?;
        let next_pi = encode_finite_next(ir, "s0", "s1", Some(&pv))?;

        let single_checks = [
            ("init", format!("(xor {init_0} {init_pi})")),
            (
                "contract",
                format!(
                    "(or (xor {contract_0} {contract_pi}) (xor {defined_0} {}))",
                    defined(Some(&pv))?
                ),
            ),
            ("safety", format!("(xor {safety_0} {safety_pi})")),
        ];

        for (tag, xor_formula) in single_checks {
            let check_id = format!("sym.{}.{}.{tag}", group.as_str(), gen_name);
            let spec = SmtQuerySpec::new(
                format!("{}__{check_id}", ir.model_id),
                "protocol_symmetry",
                &check_id,
                &ir.model_id,
                decls_1.clone(),
                vec![type_ok_0.clone(), xor_formula],
            );
            let out = dispatcher.solve(&spec)?;
            let ok = out.status == SolverStatus::Unsat;
            obligations.push(outcome_to_obligation(
                &check_id,
                "symmetry_admissibility",
                &out,
                if ok {
                    None
                } else {
                    Some(format!(
                        "{tag} is NOT invariant under generator {gen_name} of {} on domain {domain}",
                        group.as_str()
                    ))
                },
            ));
            if !ok && rejection.is_none() {
                rejection = Some(format!(
                    "admissibility side-condition failed: {tag} not invariant under {} generator {gen_name} (status={:?})",
                    group.as_str(),
                    out.status
                ));
            }
        }

        let next_id = format!("sym.{}.{}.next", group.as_str(), gen_name);
        let next_spec = SmtQuerySpec::new(
            format!("{}__{next_id}", ir.model_id),
            "protocol_symmetry",
            &next_id,
            &ir.model_id,
            decls_2.clone(),
            vec![
                type_ok_0.clone(),
                type_ok_1.clone(),
                format!("(xor {next_01} {next_pi})"),
            ],
        );
        let next_out = dispatcher.solve(&next_spec)?;
        let next_ok = next_out.status == SolverStatus::Unsat;
        obligations.push(outcome_to_obligation(
            &next_id,
            "symmetry_admissibility",
            &next_out,
            if next_ok {
                None
            } else {
                Some(format!(
                    "Next transition relation is NOT equivariant under generator {gen_name} of {} on domain {domain}",
                    group.as_str()
                ))
            },
        ));
        if !next_ok && rejection.is_none() {
            rejection = Some(format!(
                "admissibility side-condition failed: Next not equivariant under {} generator {gen_name} (status={:?})",
                group.as_str(),
                next_out.status
            ));
        }
    }

    if let Some(reason) = rejection {
        return Ok((
            SymmetryReport {
                requested: true,
                domain: Some(domain),
                group: group.as_str().to_string(),
                admissible: false,
                applied: false,
                generators_checked: generators.len(),
                rejection_reason: Some(reason),
                obligations,
            },
            None,
        ));
    }

    let orbit = build_orbit_table(&domain, dom_size, group)?;
    Ok((
        SymmetryReport {
            requested: true,
            domain: Some(domain),
            group: group.as_str().to_string(),
            admissible: true,
            applied: true,
            generators_checked: generators.len(),
            rejection_reason: None,
            obligations,
        },
        Some(orbit),
    ))
}
