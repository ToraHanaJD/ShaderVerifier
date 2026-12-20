use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::ops::Deref;
use sv_ir::{
    utc_now_rfc3339, BarrierPermReceiptStats, DeviceReplayInfo, EngineFeatureFlags, EngineInfo,
    KInductionReceiptStats, ProvenanceEntry, ReceiptInputs, SepHeapReceiptStats,
    SymmetryReceiptStats, Verdict, EVIDENCE_RECEIPT_SCHEMA_VERSION,
};

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ObligationEvidence {
    pub pass_id: String,
    pub check_id: String,
    pub solver: String,
    pub solver_version: String,
    pub execution_mode: String,
    pub logic: String,
    #[serde(default)]
    pub query_sha256: Option<String>,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub counterexample: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub provenance: Vec<ProvenanceEntry>,
    #[serde(default)]
    pub detail: Option<String>,
}

/// Evidence can be inspected but never mutated through a certified receipt.
///
/// ```compile_fail
/// use sv_smt::ObligationReceipt;
/// use sv_ir::Verdict;
/// fn overwrite(mut receipt: ObligationReceipt) { receipt.verdict = Verdict::Proven; }
/// ```
///
/// ```compile_fail
/// let forged = serde_json::from_str::<sv_smt::ObligationReceipt>("{}");
/// ```
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ObligationReceipt {
    verdict: Verdict,
    #[serde(skip)]
    certified_unit: Option<String>,
    #[serde(skip)]
    vacuity: Option<Option<bool>>,
    #[serde(flatten)]
    evidence: ObligationEvidence,
}
impl Deref for ObligationReceipt {
    type Target = ObligationEvidence;
    fn deref(&self) -> &Self::Target {
        &self.evidence
    }
}
impl ObligationReceipt {
    pub(crate) fn with_vacuity(mut self, result: Option<bool>) -> Self {
        self.vacuity = Some(result);
        self
    }
    pub(crate) fn bind_unit(mut self, unit: String) -> Self {
        self.certified_unit = Some(unit);
        self
    }
    pub fn verdict(&self) -> Verdict {
        self.verdict
    }
}
impl ObligationEvidence {
    pub fn violation(self) -> ObligationReceipt {
        self.with_verdict(Verdict::Violation)
    }
    pub fn not_executed(self) -> ObligationReceipt {
        self.with_verdict(Verdict::NotExecuted)
    }

    pub fn unknown(self) -> ObligationReceipt {
        self.with_verdict(Verdict::Unknown)
    }
    pub fn timeout(self) -> ObligationReceipt {
        self.with_verdict(Verdict::Timeout)
    }
    pub fn tool_error(self) -> ObligationReceipt {
        self.with_verdict(Verdict::ToolError)
    }
    pub(crate) fn with_verdict(self, verdict: Verdict) -> ObligationReceipt {
        ObligationReceipt {
            evidence: self,
            verdict,
            vacuity: None,
            certified_unit: None,
        }
    }
}
/// Serialized metadata cannot instantiate an aggregate proof token.
/// ```compile_fail
/// let forged = serde_json::from_str::<sv_smt::EvidenceReceipt>("{}");
/// ```
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EvidenceReceipt {
    schema_version: String,
    timestamp_utc: String,
    engine: EngineInfo,
    engine_flags: EngineFeatureFlags,
    smt_queries_dispatched: u64,
    sep_heap_stats: SepHeapReceiptStats,
    symmetry_stats: SymmetryReceiptStats,
    barrier_perm_stats: BarrierPermReceiptStats,
    k_induction_stats: KInductionReceiptStats,
    unit_id: String,
    inputs: ReceiptInputs,
    verdict: Verdict,
    proof_scope: String,
    obligations: Vec<ObligationReceipt>,
    device_replay: DeviceReplayInfo,
}

impl EvidenceReceipt {
    pub fn verdict(&self) -> Verdict {
        self.verdict
    }

    pub fn engine_flags(&self) -> EngineFeatureFlags {
        self.engine_flags
    }

    pub fn smt_queries_dispatched(&self) -> u64 {
        self.smt_queries_dispatched
    }

    pub fn sep_heap_stats(&self) -> &SepHeapReceiptStats {
        &self.sep_heap_stats
    }

    pub fn symmetry_stats(&self) -> &SymmetryReceiptStats {
        &self.symmetry_stats
    }

    pub fn barrier_perm_stats(&self) -> &BarrierPermReceiptStats {
        &self.barrier_perm_stats
    }

    pub fn k_induction_stats(&self) -> &KInductionReceiptStats {
        &self.k_induction_stats
    }

    pub fn with_barrier_induction_telemetry(
        mut self,
        mut barrier_perm_stats: BarrierPermReceiptStats,
        mut k_induction_stats: KInductionReceiptStats,
    ) -> Self {
        if !self.engine_flags.enable_barrier_perm {
            barrier_perm_stats = BarrierPermReceiptStats::disabled();
        } else {
            barrier_perm_stats.enabled = true;
        }
        if !self.engine_flags.enable_k_induction {
            k_induction_stats = KInductionReceiptStats::disabled();
        } else {
            k_induction_stats.enabled = true;
        }
        self.barrier_perm_stats = barrier_perm_stats;
        self.k_induction_stats = k_induction_stats;
        self
    }

    pub fn obligations(&self) -> &[ObligationReceipt] {
        &self.obligations
    }

    pub fn with_heap_symmetry_telemetry(
        mut self,
        engine_flags: EngineFeatureFlags,
        smt_queries_dispatched: u64,
        mut sep_heap_stats: SepHeapReceiptStats,
        mut symmetry_stats: SymmetryReceiptStats,
    ) -> Self {
        sep_heap_stats.enabled = engine_flags.enable_sep_heap;
        symmetry_stats.enabled = engine_flags.enable_symmetry;
        const SEP_SCOPE: &str = " (per-invocation equivalence with distinct modeled backing regions and no external interfering writes)";
        if let Some(base) = self.proof_scope.strip_suffix(SEP_SCOPE) {
            self.proof_scope.truncate(base.len());
        }
        if engine_flags.enable_sep_heap && self.obligations.iter().any(|o| o.pass_id == "pass4") {
            // The compared final stores belong to one invocation. Descriptor keys name
            // modeled physical storage. No dispatch-wide interleaving proof is produced.
            self.proof_scope.push_str(SEP_SCOPE);
        }
        self.engine_flags = engine_flags;
        self.smt_queries_dispatched = smt_queries_dispatched;
        self.sep_heap_stats = sep_heap_stats;
        self.symmetry_stats = symmetry_stats;
        self
    }

    pub fn new(
        unit_id: impl Into<String>,
        mut inputs: ReceiptInputs,
        proof_scope: impl Into<String>,
        mut obligations: Vec<ObligationReceipt>,
        deterministic_timing: bool,
    ) -> Self {
        let unit_id = unit_id.into();
        for ob in &mut obligations {
            if ob
                .certified_unit
                .as_ref()
                .is_some_and(|unit| unit != &unit_id)
            {
                ob.verdict = Verdict::ToolError;
                ob.evidence.detail =
                    Some("certified obligation belongs to a different unit".into());
            }
        }
        if deterministic_timing {
            for ob in &mut obligations {
                ob.evidence.elapsed_ms = 0;
            }
        }
        let checks: Vec<_> = obligations.iter().filter_map(|ob| ob.vacuity).collect();
        inputs.vacuity_checked = !checks.is_empty();
        inputs.vacuity_sat = if checks.contains(&Some(false)) {
            Some(false)
        } else if checks.is_empty() || checks.contains(&None) {
            None
        } else {
            Some(true)
        };
        let verdict = Verdict::combine(&obligations.iter().map(|o| o.verdict).collect::<Vec<_>>());
        Self {
            schema_version: EVIDENCE_RECEIPT_SCHEMA_VERSION.to_string(),
            timestamp_utc: if deterministic_timing {
                "1970-01-01T00:00:00Z".into()
            } else {
                utc_now_rfc3339()
            },
            engine: EngineInfo::current(),
            engine_flags: EngineFeatureFlags::default(),
            smt_queries_dispatched: 0,
            sep_heap_stats: SepHeapReceiptStats::disabled(),
            symmetry_stats: SymmetryReceiptStats::disabled(),
            barrier_perm_stats: BarrierPermReceiptStats::disabled(),
            k_induction_stats: KInductionReceiptStats::disabled(),
            unit_id,
            inputs,
            verdict,
            proof_scope: proof_scope.into(),
            obligations,
            device_replay: DeviceReplayInfo::default(),
        }
    }
}
