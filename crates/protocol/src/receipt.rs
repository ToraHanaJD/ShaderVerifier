use crate::error::ProtocolError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use sv_ir::canonical_json::{sha256_canonical_json, sha256_hex, utc_now_rfc3339};

pub const PROTOCOL_RECEIPT_SCHEMA_VERSION: &str = "protocol_evidence_receipt.v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ProtocolVerdict {
    FiniteModelProven,
    GraphEnumerated,
    BoundedProven,
    InductionFailed,
    Proven,
    FiniteLivenessProven,
    Violation,
    Unknown,
    Timeout,
    TlcUnavailable,
    ToolError,
}

impl ProtocolVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            ProtocolVerdict::GraphEnumerated => "GRAPH_ENUMERATED",
            ProtocolVerdict::FiniteModelProven => "FINITE_MODEL_PROVEN",
            ProtocolVerdict::BoundedProven => "BOUNDED_PROVEN",
            ProtocolVerdict::InductionFailed => "INDUCTION_FAILED",
            ProtocolVerdict::Proven => "PROVEN",
            ProtocolVerdict::FiniteLivenessProven => "FINITE_LIVENESS_PROVEN",
            ProtocolVerdict::Violation => "VIOLATION",
            ProtocolVerdict::Unknown => "UNKNOWN",
            ProtocolVerdict::Timeout => "TIMEOUT",
            ProtocolVerdict::TlcUnavailable => "TLC_UNAVAILABLE",
            ProtocolVerdict::ToolError => "TOOL_ERROR",
        }
    }

    /// Exit code contract for `shader-verifier protocol`:
    /// - 0: requested engine mode proved within its honest grade
    /// - 1: concrete `Init`-reachable `VIOLATION`
    /// - 2: `INDUCTION_FAILED` / `UNKNOWN` / `TIMEOUT` / `TLC_UNAVAILABLE` / `TOOL_ERROR`
    pub fn exit_code(self) -> i32 {
        match self {
            ProtocolVerdict::Proven
            | ProtocolVerdict::GraphEnumerated
            | ProtocolVerdict::FiniteModelProven
            | ProtocolVerdict::BoundedProven
            | ProtocolVerdict::FiniteLivenessProven => 0,
            ProtocolVerdict::Violation => 1,
            ProtocolVerdict::InductionFailed
            | ProtocolVerdict::Unknown
            | ProtocolVerdict::Timeout
            | ProtocolVerdict::TlcUnavailable
            | ProtocolVerdict::ToolError => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProtocolEngineMode {
    Explicit,
    Bmc,
    Induction,
    C3,
    Liveness,
}

impl ProtocolEngineMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ProtocolEngineMode::Explicit => "explicit",
            ProtocolEngineMode::Bmc => "bmc",
            ProtocolEngineMode::Induction => "induction",
            ProtocolEngineMode::C3 => "c3",
            ProtocolEngineMode::Liveness => "liveness",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtocolEngineInfo {
    pub name: String,
    pub implementation: String,
    pub version_digest: String,
}

impl ProtocolEngineInfo {
    pub fn current() -> Self {
        let digest = sha256_hex(
            format!(
                "shader-verifier:rust_protocol:{}",
                env!("CARGO_PKG_VERSION")
            )
            .as_bytes(),
        );
        Self {
            name: "shader-verifier".to_string(),
            implementation: "rust_protocol".to_string(),
            version_digest: digest,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceStep {
    pub step: usize,
    pub action: Option<String>,
    pub state: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedTrace {
    pub kind: String,
    pub violated_clause: Option<String>,
    pub init_validated: bool,
    pub transitions_validated: bool,
    pub depth: usize,
    pub steps: Vec<TraceStep>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtiWitness {
    pub is_reachable_violation: bool,
    pub obligation_id: String,
    pub action: String,
    pub broken_clause: String,
    pub model: BTreeMap<String, String>,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtocolSmtObligation {
    pub obligation_id: String,
    pub phase: String,
    pub expected: String,
    pub status: String,
    pub solver: String,
    pub solver_version: String,
    pub execution_mode: String,
    pub logic: String,
    pub query_sha256: String,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymmetryReport {
    pub requested: bool,
    pub domain: Option<String>,
    pub group: String,
    pub admissible: bool,
    pub applied: bool,
    pub generators_checked: usize,
    #[serde(default)]
    pub rejection_reason: Option<String>,
    pub obligations: Vec<ProtocolSmtObligation>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplicitStats {
    pub bit_width: usize,
    pub packed_words: usize,
    pub shards: usize,
    pub states_generated: u64,
    pub distinct_states: u64,
    pub max_depth: u64,
    pub symmetry_applied: bool,
    pub check_deadlock: bool,
    pub safety_checked: bool,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WitnessResult {
    pub witness_id: String,
    pub reachable: bool,
    pub query_sha256: String,
    pub trace: Option<ValidatedTrace>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct C3FramingSummary {
    pub domain: String,
    pub ghost_vars: Vec<String>,
    pub ownership_token: String,
    pub local_actions_verified: Vec<String>,
    pub ghost_actions_verified: Vec<String>,
    pub global_actions_verified: Vec<String>,
    pub failed_obligations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LivenessTlcReport {
    pub property_id: String,
    pub symmetry_forced_off: bool,
    pub cfg_symmetry_absent: bool,
    pub fairness_actions_checked: BTreeMap<String, u64>,
    pub tla_sha256: String,
    pub cfg_sha256: String,
    pub tlc_jar_sha256: Option<String>,
    pub java_version: Option<String>,
    pub tlc_available: bool,
    pub tlc_temporal_checked: bool,
    pub rust_states_generated: u64,
    pub rust_distinct_states: u64,
    pub rust_depth: u64,
    pub tlc_states_generated: Option<u64>,
    pub tlc_distinct_states: Option<u64>,
    pub tlc_depth: Option<u64>,
    pub transition_counts_match: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labelled_edges_checked: Option<u64>,
    #[serde(default)]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtocolEvidenceBody {
    pub schema_version: String,
    pub timestamp_utc: String,
    pub engine: ProtocolEngineInfo,
    pub model_id: String,
    pub model_sha256: String,
    pub engine_mode: ProtocolEngineMode,
    pub verdict: ProtocolVerdict,
    pub verdict_banner: String,
    pub honest_scope: String,
    pub bounds: BTreeMap<String, u64>,
    pub smt_queries_dispatched: u64,
    #[serde(default)]
    pub symmetry: Option<SymmetryReport>,
    #[serde(default)]
    pub explicit_stats: Option<ExplicitStats>,
    #[serde(default)]
    pub bmc_bound: Option<usize>,
    #[serde(default)]
    pub smt_obligations: Vec<ProtocolSmtObligation>,
    #[serde(default)]
    pub witnesses: Vec<WitnessResult>,
    #[serde(default)]
    pub c3_summary: Option<C3FramingSummary>,
    #[serde(default)]
    pub liveness_report: Option<LivenessTlcReport>,
    #[serde(default)]
    pub counterexample: Option<ValidatedTrace>,
    #[serde(default)]
    pub cti_witness: Option<CtiWitness>,
    pub evidence_sha256: String,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "serde_json::Value")]
pub struct ProtocolEvidenceReceipt {
    #[serde(flatten)]
    pub body: ProtocolEvidenceBody,
    pub elapsed_ms: u64,
    pub receipt_sha256: String,
}

impl TryFrom<Value> for ProtocolEvidenceReceipt {
    type Error = String;

    fn try_from(mut raw: Value) -> Result<Self, Self::Error> {
        let digest = {
            let obj = raw
                .as_object_mut()
                .ok_or_else(|| "protocol receipt must be a JSON object".to_string())?;
            obj.remove("receipt_sha256")
                .and_then(|v| v.as_str().map(str::to_owned))
                .ok_or_else(|| "missing receipt_sha256".to_string())?
        };
        let computed = sha256_canonical_json(&raw).map_err(|e| e.to_string())?;
        if computed != digest {
            return Err("protocol receipt digest mismatch".to_string());
        }
        let elapsed_ms = {
            let obj = raw
                .as_object_mut()
                .ok_or_else(|| "protocol receipt must be a JSON object".to_string())?;
            obj.remove("elapsed_ms")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| "missing or invalid elapsed_ms".to_string())?
        };
        let body: ProtocolEvidenceBody = serde_json::from_value(raw).map_err(|e| e.to_string())?;
        let receipt = Self {
            body,
            elapsed_ms,
            receipt_sha256: digest,
        };
        if !receipt.verify_digest().map_err(|e| e.to_string())? {
            return Err("protocol receipt verification failed".to_string());
        }
        Ok(receipt)
    }
}

impl ProtocolEvidenceReceipt {
    pub fn seal(
        mut body: ProtocolEvidenceBody,
        elapsed_ms: u64,
        deterministic: bool,
    ) -> Result<Self, ProtocolError> {
        // Enforce strict fail-closed honest verdict invariant:
        // VIOLATION is ONLY permitted with a validated Init-reachable counterexample (or TLC temporal counterexample).
        if body.verdict == ProtocolVerdict::Violation {
            let has_valid_trace = body
                .counterexample
                .as_ref()
                .is_some_and(|t| t.init_validated && t.transitions_validated);
            let is_tlc_liveness_violation = body.engine_mode == ProtocolEngineMode::Liveness
                && body
                    .liveness_report
                    .as_ref()
                    .is_some_and(|l| l.tlc_temporal_checked);
            if !has_valid_trace && !is_tlc_liveness_violation {
                return Err(ProtocolError::Receipt(
                    "refusing to seal VIOLATION without a validated Init-reachable counterexample trace"
                        .into(),
                ));
            }
        }
        if deterministic {
            body.timestamp_utc = "1970-01-01T00:00:00Z".to_string();
            if let Some(ex) = &mut body.explicit_stats {
                ex.elapsed_ms = 0;
            }
            for ob in &mut body.smt_obligations {
                ob.elapsed_ms = 0;
            }
            if let Some(sym) = &mut body.symmetry {
                for ob in &mut sym.obligations {
                    ob.elapsed_ms = 0;
                }
            }
        } else if body.timestamp_utc.is_empty() {
            body.timestamp_utc = utc_now_rfc3339();
        }
        body.schema_version = PROTOCOL_RECEIPT_SCHEMA_VERSION.to_string();
        let evidence_sha256 = Self::compute_evidence_hash(&body)?;
        body.evidence_sha256 = evidence_sha256;
        let elapsed_ms = if deterministic { 0 } else { elapsed_ms };
        let receipt_sha256 = Self::digest(&body, elapsed_ms)?;
        Ok(Self {
            body,
            elapsed_ms,
            receipt_sha256,
        })
    }

    fn compute_evidence_hash(body: &ProtocolEvidenceBody) -> Result<String, ProtocolError> {
        #[derive(Serialize)]
        struct EvidencePayload<'a> {
            model_sha256: &'a str,
            engine_mode: ProtocolEngineMode,
            verdict: ProtocolVerdict,
            verdict_banner: &'a str,
            bounds: &'a BTreeMap<String, u64>,
            explicit_stats: &'a Option<ExplicitStats>,
            bmc_bound: Option<usize>,
            smt_obligations: &'a [ProtocolSmtObligation],
            symmetry: &'a Option<SymmetryReport>,
            witnesses: &'a [WitnessResult],
            c3_summary: &'a Option<C3FramingSummary>,
            liveness_report: &'a Option<LivenessTlcReport>,
            counterexample: &'a Option<ValidatedTrace>,
            cti_witness: &'a Option<CtiWitness>,
        }
        Ok(sha256_canonical_json(&EvidencePayload {
            model_sha256: &body.model_sha256,
            engine_mode: body.engine_mode,
            verdict: body.verdict,
            verdict_banner: &body.verdict_banner,
            bounds: &body.bounds,
            explicit_stats: &body.explicit_stats,
            bmc_bound: body.bmc_bound,
            smt_obligations: &body.smt_obligations,
            symmetry: &body.symmetry,
            witnesses: &body.witnesses,
            c3_summary: &body.c3_summary,
            liveness_report: &body.liveness_report,
            counterexample: &body.counterexample,
            cti_witness: &body.cti_witness,
        })?)
    }

    fn digest(body: &ProtocolEvidenceBody, elapsed_ms: u64) -> Result<String, ProtocolError> {
        #[derive(Serialize)]
        struct SealedFields<'a> {
            #[serde(flatten)]
            body: &'a ProtocolEvidenceBody,
            elapsed_ms: u64,
        }
        Ok(sha256_canonical_json(&SealedFields { body, elapsed_ms })?)
    }

    pub fn verify_digest(&self) -> Result<bool, ProtocolError> {
        let ev_ok = Self::compute_evidence_hash(&self.body)? == self.body.evidence_sha256;
        let rec_ok = Self::digest(&self.body, self.elapsed_ms)? == self.receipt_sha256;
        Ok(ev_ok && rec_ok)
    }
}
