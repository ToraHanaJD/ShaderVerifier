use crate::dag::OpaqueRef;
use crate::error::SmtError;
use crate::receipt::{ObligationEvidence, ObligationReceipt};
use crate::smt2::SmtQuerySpec;
use crate::solver::{SolverDispatcher, SolverOutcome, SolverStatus};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::marker::PhantomData;
use sv_ir::{DomainContract, ProvenanceEntry, Verdict};

/// Compile-time typestate marker proving non-vacuity (`SAT` + valid `canonical_witness`).
#[derive(Debug, Clone, Copy)]
pub struct Sat;

/// Input specification for the non-vacuity gate.
#[derive(Debug, Clone)]
pub struct VacuityCheckInput {
    pub unit_id: String,
    pub variant_id: String,
    pub contract: Option<DomainContract>,
    /// SMT query asserting the conjunction of all premises/domain bounds (`(and P1 P2 ...)`).
    pub premise_sat_query: SmtQuerySpec,
    /// True if all active domain assumptions are host-verified (`host_verified == true`).
    pub host_verified: bool,
    /// True if any approximate math envelope or conditional assumption is active.
    pub has_conditional_assumptions: bool,
}

/// Stage 1: Initial unchecked obligation. Cannot construct any `PROVEN`/`CONDITIONAL_PROVEN` receipt.
#[derive(Debug, Clone)]
pub struct UncheckedObligation {
    pass_id: String,
    check_id: String,
    unit_id: String,
}

/// Stage 2: Audited free of any `Opaque` / unmodeled instructions in its dependency cone.
#[derive(Debug, Clone)]
pub struct OpaqueFreeObligation {
    pass_id: String,
    check_id: String,
    unit_id: String,
    _seal: (),
}

/// Stage 3: Passed non-vacuity check (`VacuityChecked<Sat>`) — both concrete `canonical_witness`
/// evaluation AND SMT solver `SAT` on the premise set succeeded.
#[derive(Debug, Clone)]
pub struct VacuityChecked<State> {
    pass_id: String,
    check_id: String,
    unit_id: String,
    host_verified: bool,
    has_conditional_assumptions: bool,
    host_premise: Option<&'static str>,
    vacuity_outcome: std::sync::Arc<SolverOutcome>,
    _state: PhantomData<State>,
    _seal: (),
}

/// Stage 4: Main negated obligation discharged as `UNSAT` by a real SMT solver.
#[derive(Debug, Clone)]
pub struct SolverVerified {
    pass_id: String,
    check_id: String,
    unit_id: String,
    host_verified: bool,
    has_conditional_assumptions: bool,
    host_premise: Option<&'static str>,
    solver_outcome: SolverOutcome,
    _seal: (),
}

/// Stage 5: Bound to source/artifact provenance.
#[derive(Debug, Clone)]
pub struct ProvenanceBound {
    pass_id: String,
    check_id: String,
    unit_id: String,
    host_verified: bool,
    has_conditional_assumptions: bool,
    solver_outcome: SolverOutcome,
    provenance: Vec<ProvenanceEntry>,
    detail: Option<String>,
    _seal: (),
}

/// The ONLY token that carries a certified `PROVEN` or `CONDITIONAL_PROVEN` verdict.
/// Private fields prevent external forging at compile time!
#[derive(Debug, Clone)]
pub struct CertifiedVerdict {
    unit_id: String,
    pass_id: String,
    check_id: String,
    verdict: Verdict,
    solver_outcome: SolverOutcome,
    provenance: Vec<ProvenanceEntry>,
    detail: Option<String>,
    _seal: (),
}

#[derive(Debug, Clone)]
pub struct OpaqueFailClosed {
    pub pass_id: String,
    pub check_id: String,
    pub opaque_refs: Vec<OpaqueRef>,
}

impl OpaqueFailClosed {
    pub fn into_receipt(self, provenance: Vec<ProvenanceEntry>) -> ObligationReceipt {
        let ops: Vec<String> = self
            .opaque_refs
            .iter()
            .map(|r| format!("{} ({})", r.op_name, r.reason))
            .collect();
        ObligationEvidence {
            pass_id: self.pass_id,
            check_id: self.check_id,
            solver: "fail_closed_opaque_gate".to_string(),
            solver_version: env!("CARGO_PKG_VERSION").to_string(),
            execution_mode: "static_check".to_string(),
            logic: "N/A".to_string(),
            query_sha256: None,
            elapsed_ms: 0,
            counterexample: None,
            provenance,
            detail: Some(format!("fail-closed opaque dependency: {}", ops.join("; "))),
        }
        .with_verdict(Verdict::Unknown)
    }
}

#[derive(Debug, Clone)]
pub enum VacuityFailure {
    WitnessFalsified {
        pass_id: String,
        check_id: String,
        reason: String,
    },
    ContradictoryContract {
        pass_id: String,
        check_id: String,
        outcome: SolverOutcome,
    },
    Unresolved {
        pass_id: String,
        check_id: String,
        outcome: SolverOutcome,
    },
}

impl VacuityFailure {
    /// Empty symbolic input domains leave the property undecided. Retain
    /// the failed SAT gate, including its query digest, in the aggregate.
    pub fn into_domain_receipt(self) -> ObligationReceipt {
        self.receipt(vec![], Verdict::Unknown)
    }

    /// An inconsistent allocation domain supplies no shader counterexample.
    pub fn into_contract_receipt(self, dc: Option<&DomainContract>) -> ObligationReceipt {
        if dc.is_some_and(DomainContract::has_symbolic_extent) {
            self.into_domain_receipt()
        } else {
            self.into_receipt(vec![])
        }
    }

    pub fn into_receipt(self, provenance: Vec<ProvenanceEntry>) -> ObligationReceipt {
        self.receipt(provenance, Verdict::Violation)
    }

    fn receipt(
        self,
        provenance: Vec<ProvenanceEntry>,
        contradiction: Verdict,
    ) -> ObligationReceipt {
        let result = self.sat();
        match self {
            VacuityFailure::WitnessFalsified {
                pass_id,
                check_id,
                reason,
            } => ObligationEvidence {
                pass_id,
                check_id,
                solver: "vacuity_witness_evaluator".to_string(),
                solver_version: env!("CARGO_PKG_VERSION").to_string(),
                execution_mode: "static_check".to_string(),
                logic: "N/A".to_string(),
                query_sha256: None,
                elapsed_ms: 0,
                counterexample: None,
                provenance,
                detail: Some(format!("canonical_witness rejected: {reason}")),
            }.with_verdict(contradiction),
            VacuityFailure::ContradictoryContract {
                pass_id,
                check_id,
                outcome,
            } => ObligationEvidence {
                pass_id,
                check_id,
                solver: outcome.solver.as_str().to_string(),
                solver_version: outcome.solver_version,
                execution_mode: outcome.execution_mode,
                logic: outcome.logic,
                query_sha256: Some(outcome.query_sha256),
                elapsed_ms: outcome.elapsed_ms,
                counterexample: None,
                provenance,
                detail: Some(
                    "contradictory contract premises (Joint SAT returned UNSAT); vacuous PROVEN rejected"
                        .to_string(),
                ),
            }.with_verdict(contradiction),
            VacuityFailure::Unresolved {
                pass_id,
                check_id,
                outcome,
            } => ObligationEvidence {
                pass_id,
                check_id,
                solver: outcome.solver.as_str().to_string(),
                solver_version: outcome.solver_version,
                execution_mode: outcome.execution_mode,
                logic: outcome.logic,
                query_sha256: Some(outcome.query_sha256),
                elapsed_ms: outcome.elapsed_ms,
                counterexample: None,
                provenance,
                detail: outcome.error_message.or_else(|| {
                    Some("vacuity Joint SAT check did not conclude SAT".to_string())
                }),
            }.with_verdict(match outcome.status {
                    SolverStatus::Timeout => Verdict::Timeout,
                    SolverStatus::Error => Verdict::ToolError,
                    _ => Verdict::Unknown,
                }),
        }.with_vacuity(result)
    }

    pub fn sat(&self) -> Option<bool> {
        match self {
            Self::Unresolved { .. } => None,
            Self::ContradictoryContract { .. } | Self::WitnessFalsified { .. } => Some(false),
        }
    }
}

#[derive(Debug, Clone)]
pub enum NonProvenOutcome {
    Violation {
        pass_id: String,
        check_id: String,
        outcome: SolverOutcome,
    },
    Timeout {
        pass_id: String,
        check_id: String,
        outcome: SolverOutcome,
    },
    Unknown {
        pass_id: String,
        check_id: String,
        outcome: SolverOutcome,
    },
    ToolError {
        pass_id: String,
        check_id: String,
        outcome: SolverOutcome,
    },
}

impl NonProvenOutcome {
    pub fn outcome(&self) -> &SolverOutcome {
        match self {
            NonProvenOutcome::Violation { outcome, .. }
            | NonProvenOutcome::Timeout { outcome, .. }
            | NonProvenOutcome::Unknown { outcome, .. }
            | NonProvenOutcome::ToolError { outcome, .. } => outcome,
        }
    }

    pub fn into_receipt(
        self,
        counterexample: Option<BTreeMap<String, Value>>,
        provenance: Vec<ProvenanceEntry>,
        detail: Option<String>,
    ) -> ObligationReceipt {
        let (pass_id, check_id, verdict, outcome) = match self {
            NonProvenOutcome::Violation {
                pass_id,
                check_id,
                outcome,
            } => (pass_id, check_id, Verdict::Violation, outcome),
            NonProvenOutcome::Timeout {
                pass_id,
                check_id,
                outcome,
            } => (pass_id, check_id, Verdict::Timeout, outcome),
            NonProvenOutcome::Unknown {
                pass_id,
                check_id,
                outcome,
            } => (pass_id, check_id, Verdict::Unknown, outcome),
            NonProvenOutcome::ToolError {
                pass_id,
                check_id,
                outcome,
            } => (pass_id, check_id, Verdict::ToolError, outcome),
        };
        let cx = counterexample.or_else(|| {
            if outcome.model.is_empty() {
                None
            } else {
                Some(
                    outcome
                        .model
                        .iter()
                        .map(|(k, v)| (k.clone(), v.to_json_value()))
                        .collect(),
                )
            }
        });
        ObligationEvidence {
            pass_id,
            check_id,
            solver: outcome.solver.as_str().to_string(),
            solver_version: outcome.solver_version,
            execution_mode: outcome.execution_mode,
            logic: outcome.logic,
            query_sha256: Some(outcome.query_sha256),
            elapsed_ms: outcome.elapsed_ms,
            counterexample: cx,
            provenance,
            detail: detail.or(outcome.error_message),
        }
        .with_verdict(verdict)
        .with_vacuity(Some(true))
    }
}

impl UncheckedObligation {
    pub fn new(
        pass_id: impl Into<String>,
        check_id: impl Into<String>,
        unit_id: impl Into<String>,
    ) -> Self {
        Self {
            pass_id: pass_id.into(),
            check_id: check_id.into(),
            unit_id: unit_id.into(),
        }
    }

    /// Stage 1 -> Stage 2: Fail closed if ANY opaque/unmodeled instruction is in the cone.
    pub fn audit_opaque(
        self,
        opaque_refs: &[OpaqueRef],
    ) -> Result<OpaqueFreeObligation, OpaqueFailClosed> {
        if !opaque_refs.is_empty() {
            return Err(OpaqueFailClosed {
                pass_id: self.pass_id,
                check_id: self.check_id,
                opaque_refs: opaque_refs.to_vec(),
            });
        }
        Ok(self.audit_empty_opaque([]))
    }

    /// Structural checks have an empty cone. The array type enforces that this path
    /// cannot accept a nonempty or dynamically sized set of references.
    ///
    /// ```compile_fail
    /// use sv_smt::{OpaqueRef, UncheckedObligation};
    /// fn nonempty(node: OpaqueRef) {
    ///     UncheckedObligation::new("pass3", "bounds", "unit").audit_empty_opaque([node]);
    /// }
    /// ```
    pub fn audit_empty_opaque(self, _refs: [OpaqueRef; 0]) -> OpaqueFreeObligation {
        OpaqueFreeObligation {
            pass_id: self.pass_id,
            check_id: self.check_id,
            unit_id: self.unit_id,
            _seal: (),
        }
    }
}

impl OpaqueFreeObligation {
    /// Stage 2 -> Stage 3: Verify non-vacuity (`canonical_witness` + solver `SAT`).
    #[allow(clippy::result_large_err)]
    pub fn verify_vacuity(
        self,
        input: &VacuityCheckInput,
        dispatcher: &SolverDispatcher,
    ) -> Result<VacuityChecked<Sat>, Result<VacuityFailure, SmtError>> {
        if self.unit_id != input.unit_id || self.unit_id != input.premise_sat_query.unit_id {
            return Err(Err(SmtError::Dag(
                "vacuity query belongs to a different unit".into(),
            )));
        }
        // 1. Concrete canonical_witness check when contract is provided
        let mut effective_host_verified = input.host_verified;
        let mut invalid_extent_witness = false;
        if let Some(dc) = &input.contract {
            if !dc.all_host_verified(&input.variant_id) {
                effective_host_verified = false;
            }
            if !dc.active_contracts(&input.variant_id).is_empty() {
                match dc.evaluate_canonical_witness(&input.variant_id) {
                    Ok(true) => {}
                    // Keep the actual solver result for an inconsistent allocation
                    // domain, even if its canonical example already fails locally.
                    Ok(false) if dc.has_symbolic_extent() => invalid_extent_witness = true,
                    Ok(false) => {
                        return Err(Ok(VacuityFailure::WitnessFalsified {
                            pass_id: self.pass_id,
                            check_id: self.check_id,
                            reason: "canonical_witness failed active domain contract clauses or is missing"
                                .to_string(),
                        }));
                    }
                    Err(e) => {
                        return Err(Ok(VacuityFailure::WitnessFalsified {
                            pass_id: self.pass_id,
                            check_id: self.check_id,
                            reason: format!("canonical_witness evaluation error: {e}"),
                        }));
                    }
                }
            }
        }

        // Raw clauses have no host evaluator. Check the supplied witness even when an API
        // caller supplies its own SAT query with an incomplete set of premises.
        let mut canonical = None;
        if let Some(dc) = &input.contract {
            let active = dc.active_contracts(&input.variant_id);
            if active
                .iter()
                .any(|c| c.smt2_expr.as_ref().is_some_and(|t| !t.trim().is_empty()))
            {
                let mut names = BTreeMap::new();
                let mut decls = Vec::new();
                for symbol in &dc.symbols {
                    let name = sv_ir::sanitize_smt_ident(&symbol.name);
                    let bv = matches!(symbol.ty.as_str(), "u32" | "i32" | "bv32");
                    let sort = match symbol.ty.as_str() {
                        "bool" => "Bool",
                        "fp16" => "(_ FloatingPoint 5 11)",
                        "u32" | "i32" | "bv32" => "(_ BitVec 32)",
                        _ => "(_ FloatingPoint 8 24)",
                    };
                    decls.push(format!("(declare-const {name} {sort})"));
                    names.insert(symbol.name.clone(), (name, bv));
                }
                let mut asserts = dc.witness_pins(&names).map_err(|e| Err(SmtError::Ir(e)))?;
                for clause in active {
                    if let Some(raw) = &clause.smt2_expr {
                        if !raw.trim().is_empty() {
                            asserts.push(raw.clone());
                        }
                    }
                }
                canonical = Some(SmtQuerySpec::new(
                    format!("{}_raw_witness", input.premise_sat_query.query_id),
                    &self.pass_id,
                    &self.check_id,
                    &self.unit_id,
                    decls,
                    asserts,
                ));
            }
        }
        let vac_out = if let Some(query) = canonical {
            let raw = dispatcher.solve(&query).map_err(Err)?;
            if raw.status == SolverStatus::Sat {
                dispatcher.solve(&input.premise_sat_query).map_err(Err)?
            } else {
                raw
            }
        } else {
            dispatcher.solve(&input.premise_sat_query).map_err(Err)?
        };
        match vac_out.status {
            SolverStatus::Sat if invalid_extent_witness => {
                Err(Ok(VacuityFailure::WitnessFalsified {
                    pass_id: self.pass_id,
                    check_id: self.check_id,
                    reason: "canonical witness missing or incompatible with allocation clauses"
                        .into(),
                }))
            }
            SolverStatus::Sat => Ok(VacuityChecked {
                pass_id: self.pass_id,
                check_id: self.check_id,
                unit_id: self.unit_id,
                host_verified: effective_host_verified,
                has_conditional_assumptions: input.has_conditional_assumptions,
                host_premise: None,
                vacuity_outcome: std::sync::Arc::new(vac_out),
                _state: PhantomData,
                _seal: (),
            }),
            SolverStatus::Unsat => Err(Ok(VacuityFailure::ContradictoryContract {
                pass_id: self.pass_id,
                check_id: self.check_id,
                outcome: vac_out,
            })),
            _ => Err(Ok(VacuityFailure::Unresolved {
                pass_id: self.pass_id,
                check_id: self.check_id,
                outcome: vac_out,
            })),
        }
    }

    /// Reuse an already-verified `VacuityChecked<Sat>` witness token from the same unit/contract
    /// batch (avoids re-running identical premise SAT queries 100x while still requiring compile-time
    /// proof that `VacuityChecked<Sat>` was constructed by `verify_vacuity`!).
    pub fn inherit_verified_vacuity(
        self,
        parent: &VacuityChecked<Sat>,
        extra_conditional_assumptions: bool,
    ) -> Result<VacuityChecked<Sat>, SmtError> {
        if self.unit_id != parent.unit_id || self.pass_id != parent.pass_id {
            return Err(SmtError::Dag(
                "vacuity token belongs to a different unit or pass".into(),
            ));
        }
        Ok(VacuityChecked {
            pass_id: self.pass_id,
            check_id: self.check_id,
            unit_id: self.unit_id,
            host_verified: parent.host_verified,
            host_premise: parent.host_premise,
            has_conditional_assumptions: parent.has_conditional_assumptions
                || extra_conditional_assumptions,
            vacuity_outcome: std::sync::Arc::clone(&parent.vacuity_outcome),
            _state: PhantomData,
            _seal: (),
        })
    }
}

/// Restrict only shader inputs. Each returned formula implies the original
/// counterexample query. An UNSAT specialization has no proof value.
fn boundary_input_domain_witnesses(
    query: &SmtQuerySpec,
) -> impl Iterator<Item = SmtQuerySpec> + '_ {
    let mut inputs = Vec::new();
    let mut uniform_vectors = std::collections::BTreeSet::new();
    if query.check_id == "pass3.domain.fdiv" {
        for declaration in &query.declarations {
            let Some((name, sort)) = declaration
                .strip_prefix("(declare-const ")
                .and_then(|s| s.split_once(' '))
            else {
                continue;
            };
            if !name.starts_with("in_sig") && !name.starts_with("ubo_") {
                continue;
            }
            let (zero, one) = match sort {
                "(_ FloatingPoint 5 11))" => ("(_ +zero 5 11)", "((_ to_fp 5 11) #x3c00)"),
                "(_ FloatingPoint 8 24))" => ("(_ +zero 8 24)", "((_ to_fp 8 24) #x3f800000)"),
                "(_ FloatingPoint 11 53))" => {
                    ("(_ +zero 11 53)", "((_ to_fp 11 53) #x3ff0000000000000)")
                }
                _ => continue,
            };
            let group = name
                .rsplit_once("_c")
                .filter(|(_, lane)| lane.parse::<u32>().is_ok())
                .map_or(name, |(base, _)| base);
            if name.starts_with("ubo_") {
                uniform_vectors.insert(group);
            }
            inputs.push((name, group, zero, one));
        }
    }
    let has_inputs = !inputs.is_empty();
    std::iter::once(None)
        .filter(move |_| has_inputs)
        .chain(uniform_vectors.into_iter().take(4).map(Some))
        .map(move |unit_group| {
            let mut witness = query.clone();
            witness.query_id.push_str("_boundary_inputs");
            for &(name, group, zero, one) in &inputs {
                let value = if Some(group) == unit_group { one } else { zero };
                witness.assertions.push(format!("(= {name} {value})"));
            }
            witness
        })
}

/// Use a fixed order so an unrestricted solver finishing near its wall limit
/// cannot change which of two valid counterexamples goes into the receipt.
fn solve_hazard(
    query: &SmtQuerySpec,
    dispatcher: &SolverDispatcher,
) -> Result<SolverOutcome, SmtError> {
    for witness in boundary_input_domain_witnesses(query) {
        if crate::job_deadline_expired() {
            break;
        }
        let outcome =
            dispatcher.solve_with_timeout(&witness, dispatcher.config.timeout_ms.min(800))?;
        if outcome.status == SolverStatus::Sat {
            return Ok(outcome);
        }
    }
    dispatcher.solve(query)
}

impl VacuityChecked<Sat> {
    /// Strengthening the host assumptions can only lower the proof ceiling.
    /// Inherit the explanation together with the conditional bit.
    pub fn require_host_premise(&mut self, premise: &'static str) {
        self.has_conditional_assumptions = true;
        self.host_premise = Some(premise);
    }

    pub fn vacuity_outcome(&self) -> &SolverOutcome {
        &self.vacuity_outcome
    }

    pub fn host_verified(&self) -> bool {
        self.host_verified
    }

    /// A successful domain query can precede a missing input. Record that
    /// SAT gate even when no property query can be constructed.
    pub fn unresolved(&self, check_id: &str, detail: impl Into<String>) -> ObligationReceipt {
        let out = self.vacuity_outcome();
        ObligationEvidence {
            pass_id: self.pass_id.clone(),
            check_id: check_id.into(),
            solver: out.solver.as_str().into(),
            solver_version: out.solver_version.clone(),
            execution_mode: out.execution_mode.clone(),
            logic: out.logic.clone(),
            query_sha256: Some(out.query_sha256.clone()),
            elapsed_ms: out.elapsed_ms,
            counterexample: None,
            provenance: vec![],
            detail: Some(detail.into()),
        }
        .unknown()
        .with_vacuity(Some(true))
        .bind_unit(self.unit_id.clone())
    }

    /// Stage 3 -> Stage 4: Discharge negated safety/equivalence query on the SMT solver.
    #[allow(clippy::result_large_err)]
    pub fn verify_with_solver(
        self,
        negated_query: &SmtQuerySpec,
        dispatcher: &SolverDispatcher,
    ) -> Result<SolverVerified, Result<NonProvenOutcome, SmtError>> {
        if self.unit_id != negated_query.unit_id
            || self.pass_id != negated_query.pass_id
            || self.check_id != negated_query.check_id
        {
            return Err(Err(SmtError::Dag(
                "proof query does not match the obligation".into(),
            )));
        }
        let out = solve_hazard(negated_query, dispatcher).map_err(Err)?;
        match out.status {
            SolverStatus::Unsat => Ok(SolverVerified {
                pass_id: self.pass_id,
                check_id: self.check_id,
                unit_id: self.unit_id,
                host_verified: self.host_verified,
                has_conditional_assumptions: self.has_conditional_assumptions,
                host_premise: self.host_premise,
                solver_outcome: out,
                _seal: (),
            }),
            SolverStatus::Sat => Err(Ok(NonProvenOutcome::Violation {
                pass_id: self.pass_id,
                check_id: self.check_id,
                outcome: out,
            })),
            SolverStatus::Timeout => Err(Ok(NonProvenOutcome::Timeout {
                pass_id: self.pass_id,
                check_id: self.check_id,
                outcome: out,
            })),
            SolverStatus::Unknown => Err(Ok(NonProvenOutcome::Unknown {
                pass_id: self.pass_id,
                check_id: self.check_id,
                outcome: out,
            })),
            SolverStatus::Error => Err(Ok(NonProvenOutcome::ToolError {
                pass_id: self.pass_id,
                check_id: self.check_id,
                outcome: out,
            })),
        }
    }

    /// Discharge the negation of a finite structural check through the same solver transition.
    pub fn verify_structural(
        self,
        violation: bool,
        dispatcher: &SolverDispatcher,
        detail: impl Into<String>,
    ) -> Result<ObligationReceipt, SmtError> {
        let query = SmtQuerySpec::new(
            format!("structural_{}", self.check_id),
            &self.pass_id,
            &self.check_id,
            &self.unit_id,
            vec![],
            vec![violation.to_string()],
        );
        let detail = Some(detail.into());
        match self.verify_with_solver(&query, dispatcher) {
            Ok(proof) => Ok(proof
                .bind_provenance(vec![], detail)
                .finalize()
                .into_receipt()),
            Err(Ok(failure)) => Ok(failure.into_receipt(None, vec![], detail)),
            Err(Err(error)) => Err(error),
        }
    }
}

impl SolverVerified {
    /// Stage 4 -> Stage 5: Bind source/artifact provenance before verdict finalization.
    pub fn bind_provenance(
        self,
        provenance: Vec<ProvenanceEntry>,
        detail: Option<String>,
    ) -> ProvenanceBound {
        let detail = match (detail, self.host_premise) {
            (Some(d), Some(p)) => Some(format!("{d} ({p})")),
            (None, Some(p)) => Some(p.to_owned()),
            (d, None) => d,
        };
        ProvenanceBound {
            pass_id: self.pass_id,
            check_id: self.check_id,
            unit_id: self.unit_id,
            host_verified: self.host_verified,
            has_conditional_assumptions: self.has_conditional_assumptions,
            solver_outcome: self.solver_outcome,
            provenance,
            detail,
            _seal: (),
        }
    }
}

impl ProvenanceBound {
    /// Finalize into `CertifiedVerdict`:
    /// - `host_verified == false` OR `has_conditional_assumptions == true` -> LOCKED to `CONDITIONAL_PROVEN`!
    /// - `host_verified == true` AND `!has_conditional_assumptions` -> `PROVEN`.
    pub fn finalize(self) -> CertifiedVerdict {
        let verdict = if self.host_verified && !self.has_conditional_assumptions {
            Verdict::Proven
        } else {
            Verdict::ConditionalProven
        };
        CertifiedVerdict {
            unit_id: self.unit_id,
            pass_id: self.pass_id,
            check_id: self.check_id,
            verdict,
            solver_outcome: self.solver_outcome,
            provenance: self.provenance,
            detail: self.detail,
            _seal: (),
        }
    }
}

impl CertifiedVerdict {
    pub fn verdict(&self) -> Verdict {
        self.verdict
    }

    pub fn into_receipt(self) -> ObligationReceipt {
        let is_static = self.solver_outcome.execution_mode == "static_check";
        ObligationEvidence {
            pass_id: self.pass_id,
            check_id: self.check_id,
            solver: if is_static {
                "structural_static".to_string()
            } else {
                self.solver_outcome.solver.as_str().to_string()
            },
            solver_version: self.solver_outcome.solver_version,
            execution_mode: self.solver_outcome.execution_mode,
            logic: self.solver_outcome.logic,
            query_sha256: if is_static {
                None
            } else {
                Some(self.solver_outcome.query_sha256)
            },
            elapsed_ms: self.solver_outcome.elapsed_ms,
            counterexample: None,
            provenance: self.provenance,
            detail: self.detail.or_else(|| {
                if self.verdict == Verdict::ConditionalProven {
                    Some("certified under unverified host contract or conditional assumption (capped at CONDITIONAL_PROVEN)".to_string())
                } else {
                    None
                }
            }),
        }.with_verdict(self.verdict).with_vacuity(Some(true)).bind_unit(self.unit_id)
    }
}

/// Build a simple non-vacuity query for unconditional shader obligations (e.g. `0 <= tid < local_size`).
pub fn build_trivial_sat_vacuity_query(unit_id: &str, check_id: &str) -> SmtQuerySpec {
    SmtQuerySpec::new(
        format!("vacuity_{check_id}"),
        "vacuity",
        format!("{check_id}.vacuity"),
        unit_id,
        vec!["(declare-const vac_ok Bool)".to_string()],
        vec!["vac_ok".to_string()],
    )
}

/// Helper to build a counterexample map merging solver model values with named diagnostic fields.
pub fn merge_counterexample_fields(
    outcome: &SolverOutcome,
    extra: BTreeMap<String, Value>,
) -> BTreeMap<String, Value> {
    let mut cx: BTreeMap<String, Value> = outcome
        .model
        .iter()
        .map(|(k, v)| (k.clone(), v.to_json_value()))
        .collect();
    for (k, v) in extra {
        cx.insert(k, v);
    }
    if cx.is_empty() {
        cx.insert("model_status".to_string(), json!("sat"));
    }
    cx
}

#[cfg(test)]
mod boundary_witness_tests {
    use super::*;

    #[test]
    fn specializations_keep_the_original_constraints_and_only_pin_shader_inputs() {
        let fp = "(_ FloatingPoint 8 24)";
        let mut q = SmtQuerySpec::new(
            "domain",
            "pass3",
            "pass3.domain.fdiv",
            "input_groups",
            ["ubo_a_c0", "ubo_a_c1", "ubo_b_c0", "in_sig0", "local"]
                .map(|name| format!("(declare-const {name} {fp})"))
                .to_vec(),
            vec!["(fp.isZero local)".into()],
        );
        let attempts: Vec<_> = boundary_input_domain_witnesses(&q).collect();
        assert_eq!(attempts.len(), 3);
        for (index, attempt) in attempts.iter().enumerate() {
            assert_eq!(attempt.declarations, q.declarations);
            assert_eq!(attempt.assertions[0], q.assertions[0]);
            assert_eq!(attempt.assertions.len(), 5);
            for (slot, name) in ["ubo_a_c0", "ubo_a_c1", "ubo_b_c0", "in_sig0"]
                .iter()
                .enumerate()
            {
                let unit = (slot < 2 && index == 1) || (slot == 2 && index == 2);
                let value = if unit {
                    "((_ to_fp 8 24) #x3f800000)"
                } else {
                    "(_ +zero 8 24)"
                };
                assert_eq!(attempt.assertions[slot + 1], format!("(= {name} {value})"));
            }
        }
        q.check_id = "pass3.oob.buffer".into();
        assert_eq!(boundary_input_domain_witnesses(&q).count(), 0);
    }
}
