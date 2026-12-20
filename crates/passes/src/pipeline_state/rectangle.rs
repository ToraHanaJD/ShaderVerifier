use crate::{capabilities::Checks, PassError};
use serde_json::json;
use sv_ir::{
    smt_expr::{and, or, wide},
    IntOrRange,
};
use sv_smt::*;

const EMPTY: &str = "pass1.pso.scissor_empty_intersection_skip";
const VARS: [&str; 4] = ["x", "y", "w", "h"];

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Viewport,
    Scissor(Option<bool>),
}

pub(super) fn check(
    c: &mut Checks<'_>,
    coords: [Option<IntOrRange>; 4],
    dynamic: bool,
    size: Option<(u32, u32)>,
    kind: Kind,
) -> Result<(), PassError> {
    let id = match kind {
        Kind::Viewport => "pass1.pso.viewport_bounds",
        Kind::Scissor(_) => "pass1.pso.scissor_bounds",
    };
    let mut domain = SmtQuerySpec::new(
        format!("{id}.vacuity"),
        "pass1",
        format!("{id}.vacuity"),
        c.unit,
        VARS.map(|v| format!("(declare-const {v} (_ BitVec 64))"))
            .to_vec(),
        vec![],
    );
    for (var, coord) in VARS.into_iter().zip(coords) {
        let premise = match coord {
            Some(IntOrRange::Exact(n)) => format!("(= {var} {})", wide(n as u64)),
            Some(IntOrRange::Range { min, max }) => and([
                format!("(bvsle {} {var})", wide(min as u64)),
                format!("(bvsle {var} {})", wide(max as u64)),
            ]),
            None => continue,
        };
        domain.assertions.push(premise);
    }
    let input = VacuityCheckInput {
        unit_id: c.unit.into(),
        variant_id: c.unit.into(),
        contract: None,
        premise_sat_query: domain.clone(),
        host_verified: c.baseline.host_verified(),
        has_conditional_assumptions: false,
    };
    let gate = UncheckedObligation::new("pass1", &domain.check_id, c.unit).audit_empty_opaque([]);
    let vac = match gate.verify_vacuity(&input, c.dispatcher) {
        Ok(v) => v,
        Err(Ok(f)) => {
            c.receipts.push(f.into_domain_receipt());
            return Ok(());
        }
        Err(Err(e)) => return Err(e.into()),
    };
    let unresolved = |c: &mut Checks<'_>, reason: &str| {
        c.receipts.push(vac.unresolved(id, reason));
        if matches!(kind, Kind::Scissor(_)) {
            c.receipts.push(vac.unresolved(EMPTY, reason));
        }
    };
    if coords.iter().any(Option::is_none) {
        unresolved(
            c,
            if dynamic {
                "dynamic rectangle lacks coordinate bounds"
            } else {
                "missing rectangle coordinates"
            },
        );
        return Ok(());
    }
    let Some((aw, ah)) = size else {
        unresolved(c, "missing or inconsistent attachment dimensions");
        return Ok(());
    };

    // Sign-extend both operands before adding. Even MIN + MIN fits exactly.
    let end =
        |a: &str, b: &str| format!("(bvadd ((_ sign_extend 64) {a}) ((_ sign_extend 64) {b}))");
    let right = end("x", "w");
    let bottom = end("y", "h");
    let zero = wide(0);
    let extent = if matches!(kind, Kind::Viewport) {
        "bvsgt"
    } else {
        "bvsge"
    };
    let bounds = [
        format!("(bvsge x {zero})"),
        format!("(bvsge y {zero})"),
        format!("({extent} w {zero})"),
        format!("({extent} h {zero})"),
        format!("(bvsle {right} (_ bv{aw} 128))"),
        format!("(bvsle {bottom} (_ bv{ah} 128))"),
    ]
    .into_iter()
    .fold("true".into(), |a, b| and([a, b]));

    let mut active = "true".into();
    if let Kind::Scissor(skip) = kind {
        let empty = [
            format!("(bvsle w {zero})"),
            format!("(bvsle h {zero})"),
            format!("(bvsge x {})", wide(aw.into())),
            format!("(bvsge y {})", wide(ah.into())),
            format!("(bvsle {right} (_ bv0 128))"),
            format!("(bvsle {bottom} (_ bv0 128))"),
        ]
        .into_iter()
        .fold("false".into(), |a, b| or([a, b]));
        if skip == Some(true) {
            active = format!("(not {empty})");
        }
        let symbolic = coords
            .iter()
            .any(|v| matches!(v, Some(IntOrRange::Range { .. })));
        let reach = solve(
            c,
            &vac,
            &domain,
            EMPTY,
            &empty,
            symbolic,
            "empty scissor intersection",
        )?;
        let receipt = if reach.verdict() == sv_ir::Verdict::Violation {
            match skip {
                Some(false) => reach,
                None => {
                    let mut evidence = (*reach).clone();
                    evidence.detail = Some(
                        "empty intersection reachable, skip_draw_on_empty_intersection unspecified"
                            .into(),
                    );
                    evidence.unknown()
                }
                // The reachability query is SAT. Certify the distinct claim
                // that no empty draw is active under the declared guard.
                Some(true) => solve(
                    c,
                    &vac,
                    &domain,
                    EMPTY,
                    &and([empty, active.clone()]),
                    false,
                    "host skips draws on empty intersection",
                )?,
            }
        } else {
            reach
        };
        c.receipts.push(receipt);
    }
    let hazard = and([active, format!("(not {bounds})")]);
    let receipt = solve(
        c,
        &vac,
        &domain,
        id,
        &hazard,
        false,
        "active rectangle must fit the attachments",
    )?;
    c.receipts.push(receipt);
    Ok(())
}

fn solve(
    c: &Checks<'_>,
    vac: &VacuityChecked<Sat>,
    domain: &SmtQuerySpec,
    id: &str,
    hazard: &str,
    conditional: bool,
    detail: &str,
) -> Result<ObligationReceipt, PassError> {
    let token = UncheckedObligation::new("pass1", id, c.unit)
        .audit_empty_opaque([])
        .inherit_verified_vacuity(vac, conditional)?;
    let mut q = domain.clone();
    q.query_id = id.into();
    q.check_id = id.into();
    q.assertions.push(hazard.into());
    match token.verify_with_solver(&q, c.dispatcher) {
        Ok(p) => Ok(p
            .bind_provenance(vec![], Some(detail.into()))
            .finalize()
            .into_receipt()),
        Err(Ok(f @ NonProvenOutcome::Violation { .. })) => {
            let model = &f.outcome().model;
            let cx = VARS
                .into_iter()
                .map(|v| {
                    let SmtModelValue::Bv {
                        value, width: 64, ..
                    } = model.get(v)?
                    else {
                        return None;
                    };
                    Some((v.to_string(), json!(*value as i64)))
                })
                .collect::<Option<_>>();
            let Some(cx) = cx else {
                let result = f.into_receipt(
                    None,
                    vec![],
                    Some("SAT with incomplete rectangle model".into()),
                );
                return Ok((*result).clone().unknown());
            };
            Ok(f.into_receipt(Some(cx), vec![], Some(detail.into())))
        }
        Err(Ok(f)) => Ok(f.into_receipt(None, vec![], None)),
        Err(Err(e)) => Err(e.into()),
    }
}
