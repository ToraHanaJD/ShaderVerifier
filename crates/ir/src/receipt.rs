use crate::canonical_json::sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const EVIDENCE_RECEIPT_SCHEMA_VERSION: &str = "evidence_receipt.v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Verdict {
    Proven,
    ConditionalProven,
    Violation,
    Unknown,
    Timeout,
    Bounded,
    Tested,
    NotExecuted,
    ToolError,
}

impl Verdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Verdict::Proven => "PROVEN",
            Verdict::ConditionalProven => "CONDITIONAL_PROVEN",
            Verdict::Violation => "VIOLATION",
            Verdict::Unknown => "UNKNOWN",
            Verdict::Timeout => "TIMEOUT",
            Verdict::Bounded => "BOUNDED",
            Verdict::Tested => "TESTED",
            Verdict::NotExecuted => "NOT_EXECUTED",
            Verdict::ToolError => "TOOL_ERROR",
        }
    }

    /// Exit code contract for `shader-verifier.exe`:
    /// - 0 = PROVEN / accepted CONDITIONAL_PROVEN
    /// - 1 = VIOLATION
    /// - 2 = strict-mode UNKNOWN / TIMEOUT / TOOL_ERROR / NOT_EXECUTED / BOUNDED / TESTED
    pub fn exit_code(&self) -> i32 {
        match self {
            Verdict::Proven | Verdict::ConditionalProven => 0,
            Verdict::Violation => 1,
            Verdict::Unknown
            | Verdict::Timeout
            | Verdict::ToolError
            | Verdict::NotExecuted
            | Verdict::Bounded
            | Verdict::Tested => 2,
        }
    }

    /// Worst-case aggregation across obligations.
    pub fn combine(verdicts: &[Verdict]) -> Verdict {
        if verdicts.is_empty() {
            return Verdict::Unknown;
        }
        if verdicts.contains(&Verdict::ToolError) {
            return Verdict::ToolError;
        }
        if verdicts.contains(&Verdict::Violation) {
            return Verdict::Violation;
        }
        if verdicts.contains(&Verdict::Timeout) {
            return Verdict::Timeout;
        }
        if verdicts.contains(&Verdict::Unknown) {
            return Verdict::Unknown;
        }
        if verdicts.contains(&Verdict::NotExecuted) {
            return Verdict::NotExecuted;
        }
        if verdicts.contains(&Verdict::Bounded) {
            return Verdict::Bounded;
        }
        if verdicts.contains(&Verdict::Tested) {
            return Verdict::Tested;
        }
        if verdicts.contains(&Verdict::ConditionalProven) {
            return Verdict::ConditionalProven;
        }
        Verdict::Proven
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineInfo {
    pub name: String,
    pub implementation: String,
    pub version_digest: String,
}

impl EngineInfo {
    pub fn current() -> Self {
        let digest =
            sha256_hex(format!("shader-verifier:rust:{}", env!("CARGO_PKG_VERSION")).as_bytes());
        Self {
            name: "shader-verifier".to_string(),
            implementation: "rust".to_string(),
            version_digest: digest,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptInputs {
    pub ir_sha256: String,
    #[serde(default)]
    pub compare_ir_sha256: Option<String>,
    #[serde(default)]
    pub contract_sha256: Option<String>,
    pub vacuity_checked: bool,
    pub vacuity_sat: Option<bool>,
    #[serde(default)]
    pub extra_artifacts: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct EngineFeatureFlags {
    pub enable_sep_heap: bool,
    pub enable_symmetry: bool,
    #[serde(default)]
    pub enable_barrier_perm: bool,
    #[serde(default)]
    pub enable_k_induction: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub disjoint_static_srv_uav: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BarrierEpochDecision {
    pub epoch_id: usize,
    pub shared_id: String,
    #[serde(default)]
    pub entry_barrier_id: Option<String>,
    pub barrier_sync_verified: bool,
    pub strategy: String,
    pub perm_conservation_verified: bool,
    pub pairwise_queries_baseline: u64,
    pub c2_queries_dispatched: u64,
    pub pairwise_queries_eliminated: u64,
    #[serde(default)]
    pub fallback_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BarrierPermReceiptStats {
    pub enabled: bool,
    pub dynamic_barriers_inspected: u64,
    pub dynamic_barriers_sync_proven: u64,
    pub dynamic_barriers_sync_rejected: u64,
    pub epochs_analyzed: u64,
    pub auto_fast_path_hits: u64,
    pub contract_json_hits: u64,
    pub contract_comment_hits: u64,
    pub contract_anchor_mismatches: u64,
    pub perm_redistributions_applied: u64,
    pub perm_conservation_failures: u64,
    pub fallback_2safety_epochs: u64,
    pub pairwise_queries_baseline: u64,
    pub pairwise_queries_eliminated: u64,
    #[serde(default)]
    pub decisions: Vec<BarrierEpochDecision>,
}

impl BarrierPermReceiptStats {
    pub fn disabled() -> Self {
        Self::default()
    }

    pub fn enabled_empty() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    pub fn merge_from(&mut self, other: &Self) {
        self.enabled |= other.enabled;
        self.dynamic_barriers_inspected = self
            .dynamic_barriers_inspected
            .saturating_add(other.dynamic_barriers_inspected);
        self.dynamic_barriers_sync_proven = self
            .dynamic_barriers_sync_proven
            .saturating_add(other.dynamic_barriers_sync_proven);
        self.dynamic_barriers_sync_rejected = self
            .dynamic_barriers_sync_rejected
            .saturating_add(other.dynamic_barriers_sync_rejected);
        self.epochs_analyzed = self.epochs_analyzed.saturating_add(other.epochs_analyzed);
        self.auto_fast_path_hits = self
            .auto_fast_path_hits
            .saturating_add(other.auto_fast_path_hits);
        self.contract_json_hits = self
            .contract_json_hits
            .saturating_add(other.contract_json_hits);
        self.contract_comment_hits = self
            .contract_comment_hits
            .saturating_add(other.contract_comment_hits);
        self.contract_anchor_mismatches = self
            .contract_anchor_mismatches
            .saturating_add(other.contract_anchor_mismatches);
        self.perm_redistributions_applied = self
            .perm_redistributions_applied
            .saturating_add(other.perm_redistributions_applied);
        self.perm_conservation_failures = self
            .perm_conservation_failures
            .saturating_add(other.perm_conservation_failures);
        self.fallback_2safety_epochs = self
            .fallback_2safety_epochs
            .saturating_add(other.fallback_2safety_epochs);
        self.pairwise_queries_baseline = self
            .pairwise_queries_baseline
            .saturating_add(other.pairwise_queries_baseline);
        self.pairwise_queries_eliminated = self
            .pairwise_queries_eliminated
            .saturating_add(other.pairwise_queries_eliminated);
        self.decisions.extend(other.decisions.iter().cloned());
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum KInductionStatus {
    NotApplicable,
    ProvenInductive,
    BaseViolation,
    InductionFailed,
    FallbackUnrolled,
    UnsupportedShape,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KInductionLoopDecision {
    pub loop_header: String,
    pub nesting_depth: u32,
    pub trip_bound_kind: String,
    pub k_depth: u32,
    pub status: KInductionStatus,
    pub base_checks_dispatched: u64,
    pub step_checks_dispatched: u64,
    pub proven_obligations: u64,
    pub base_violations: u64,
    pub cti_unknowns: u64,
    #[serde(default)]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct KInductionReceiptStats {
    pub enabled: bool,
    pub loops_inspected: u64,
    pub candidate_deep_loops: u64,
    pub loops_proven_inductive: u64,
    pub loops_base_violation: u64,
    pub loops_induction_failed_cti: u64,
    pub loops_unsupported_fallback: u64,
    pub max_k_depth_used: u32,
    pub obligations_upgraded_to_proven: u64,
    #[serde(default)]
    pub decisions: Vec<KInductionLoopDecision>,
}

impl KInductionReceiptStats {
    pub fn disabled() -> Self {
        Self::default()
    }

    pub fn enabled_empty() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    pub fn merge_from(&mut self, other: &Self) {
        self.enabled |= other.enabled;
        self.loops_inspected = self.loops_inspected.saturating_add(other.loops_inspected);
        self.candidate_deep_loops = self
            .candidate_deep_loops
            .saturating_add(other.candidate_deep_loops);
        self.loops_proven_inductive = self
            .loops_proven_inductive
            .saturating_add(other.loops_proven_inductive);
        self.loops_base_violation = self
            .loops_base_violation
            .saturating_add(other.loops_base_violation);
        self.loops_induction_failed_cti = self
            .loops_induction_failed_cti
            .saturating_add(other.loops_induction_failed_cti);
        self.loops_unsupported_fallback = self
            .loops_unsupported_fallback
            .saturating_add(other.loops_unsupported_fallback);
        self.max_k_depth_used = self.max_k_depth_used.max(other.max_k_depth_used);
        self.obligations_upgraded_to_proven = self
            .obligations_upgraded_to_proven
            .saturating_add(other.obligations_upgraded_to_proven);
        self.decisions.extend(other.decisions.iter().cloned());
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SepHeapReceiptStats {
    pub enabled: bool,
    pub spatial_cells_tracked: u64,
    pub disjoint_commutations: u64,
    pub disjoint_load_bypasses: u64,
    pub exact_store_forwards: u64,
    pub byte_slice_reconstructions: u64,
    pub dependent_effects_preserved: u64,
    pub may_alias_fallbacks: u64,
    pub helper_calls_analyzed: u64,
    pub frame_cells_preserved: u64,
    pub frame_cells_evicted: u64,
}

impl SepHeapReceiptStats {
    pub fn disabled() -> Self {
        Self::default()
    }

    pub fn enabled_empty() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    pub fn merge_from(&mut self, other: &Self) {
        self.enabled |= other.enabled;
        self.spatial_cells_tracked = self
            .spatial_cells_tracked
            .saturating_add(other.spatial_cells_tracked);
        self.disjoint_commutations = self
            .disjoint_commutations
            .saturating_add(other.disjoint_commutations);
        self.disjoint_load_bypasses = self
            .disjoint_load_bypasses
            .saturating_add(other.disjoint_load_bypasses);
        self.exact_store_forwards = self
            .exact_store_forwards
            .saturating_add(other.exact_store_forwards);
        self.byte_slice_reconstructions = self
            .byte_slice_reconstructions
            .saturating_add(other.byte_slice_reconstructions);
        self.dependent_effects_preserved = self
            .dependent_effects_preserved
            .saturating_add(other.dependent_effects_preserved);
        self.may_alias_fallbacks = self
            .may_alias_fallbacks
            .saturating_add(other.may_alias_fallbacks);
        self.helper_calls_analyzed = self
            .helper_calls_analyzed
            .saturating_add(other.helper_calls_analyzed);
        self.frame_cells_preserved = self
            .frame_cells_preserved
            .saturating_add(other.frame_cells_preserved);
        self.frame_cells_evicted = self
            .frame_cells_evicted
            .saturating_add(other.frame_cells_evicted);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymmetryQueryDecision {
    pub pass_id: String,
    pub check_id: String,
    pub query_id: String,
    pub admissible: bool,
    pub thread_lex_applied: bool,
    pub axis_perm_applied: bool,
    #[serde(default)]
    pub axis_groups: Vec<String>,
    #[serde(default)]
    pub rejection_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SymmetryReceiptStats {
    pub enabled: bool,
    pub queries_inspected: u64,
    pub admissible_count: u64,
    pub rejected_count: u64,
    pub thread_lex_applied_count: u64,
    pub axis_perm_applied_count: u64,
    pub coalesced_duplicate_sites: u64,
    #[serde(default)]
    pub decisions: Vec<SymmetryQueryDecision>,
}

impl SymmetryReceiptStats {
    pub fn disabled() -> Self {
        Self::default()
    }

    pub fn enabled_empty() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    pub fn record_decision(&mut self, decision: SymmetryQueryDecision) {
        self.enabled = true;
        self.queries_inspected = self.queries_inspected.saturating_add(1);
        if decision.admissible {
            self.admissible_count = self.admissible_count.saturating_add(1);
        } else {
            self.rejected_count = self.rejected_count.saturating_add(1);
        }
        if decision.thread_lex_applied {
            self.thread_lex_applied_count = self.thread_lex_applied_count.saturating_add(1);
        }
        if decision.axis_perm_applied {
            self.axis_perm_applied_count = self.axis_perm_applied_count.saturating_add(1);
        }
        self.decisions.push(decision);
    }

    pub fn merge_from(&mut self, other: &Self) {
        self.enabled |= other.enabled;
        self.queries_inspected = self
            .queries_inspected
            .saturating_add(other.queries_inspected);
        self.admissible_count = self.admissible_count.saturating_add(other.admissible_count);
        self.rejected_count = self.rejected_count.saturating_add(other.rejected_count);
        self.thread_lex_applied_count = self
            .thread_lex_applied_count
            .saturating_add(other.thread_lex_applied_count);
        self.axis_perm_applied_count = self
            .axis_perm_applied_count
            .saturating_add(other.axis_perm_applied_count);
        self.coalesced_duplicate_sites = self
            .coalesced_duplicate_sites
            .saturating_add(other.coalesced_duplicate_sites);
        self.decisions.extend(other.decisions.iter().cloned());
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceReplayInfo {
    pub status: Verdict,
    pub device_kind: String,
    pub reason: String,
}

impl Default for DeviceReplayInfo {
    fn default() -> Self {
        Self {
            status: Verdict::NotExecuted,
            device_kind: "NOT_EXECUTED".to_string(),
            reason: "device_replay_not_requested".to_string(),
        }
    }
}
