#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unreachable
    )
)]

pub mod bmc;
pub mod c3;
pub mod error;
pub mod explicit;
pub mod induction;
pub mod ir;
pub mod liveness;
pub mod receipt;
pub mod smt_encode;
pub mod symmetry;
pub mod templates;
pub mod tlc;
pub mod tlc_graph;
mod validate;

pub use bmc::{run_full_prefix_bmc, BmcRunOutput};
pub use c3::{run_c3_ownership_framing, C3RunOutput};
pub use error::ProtocolError;
pub use explicit::{
    replay_and_validate_bmc_action_trace, run_explicit_bfs, validate_concrete_json_trace,
    BitLayout, CompiledProtocol, ExplicitOptions, ExplicitOutcome, PackedState, SymmetryOrbitTable,
    NUM_SHARDS,
};
pub use induction::{run_unbounded_induction, InductionRunOutput};
pub use ir::{
    validate_protocol_ir, ActionDecl, ActionParam, ActionRole, BoundExpr, C3OwnershipSpec,
    ConstantDecl, DomainDecl, Expr, FairActionRef, GhostMonoKind, GhostMonoVar, LetBinding,
    LivenessDecl, NamedFormula, OwnershipTokenSpec, ProtocolIr, QuantDomain, RecordFieldDecl,
    ScalarType, SeqExpr, StateVarDecl, SymmetryDecl, SymmetryGroupKind, VarInit, VarType,
    VarUpdate, PROTOCOL_IR_SCHEMA_VERSION,
};
pub use liveness::{run_liveness_split_track, LivenessRunOutput};
pub use receipt::{
    C3FramingSummary, CtiWitness, ExplicitStats, LivenessTlcReport, ProtocolEngineInfo,
    ProtocolEngineMode, ProtocolEvidenceBody, ProtocolEvidenceReceipt, ProtocolSmtObligation,
    ProtocolVerdict, SymmetryReport, TraceStep, ValidatedTrace, WitnessResult,
    PROTOCOL_RECEIPT_SCHEMA_VERSION,
};
pub use symmetry::{build_orbit_table, check_symmetry_admissibility, group_generators};
pub use templates::{
    list_protocol_templates, protocol_template_info, protocol_template_ir, ProtocolTemplateInfo,
};
pub use tlc::{
    default_tlc_work_root, discover_tlc_paths, discover_tlc_toolchain, parse_tlc_output,
    run_tlc_isolated, TlcOverrides, TlcRunResult, TlcToolchain,
};

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;
use sv_smt::SolverDispatcher;

#[derive(Debug, Clone)]
pub struct ProtocolRunRequest {
    pub mode: ProtocolEngineMode,
    pub const_overrides: BTreeMap<String, u64>,
    pub enable_symmetry: bool,
    pub symmetry_domain_override: Option<String>,
    pub symmetry_group_override: Option<SymmetryGroupKind>,
    pub check_deadlock: bool,
    pub skip_safety: bool,
    pub bmc_depth: usize,
    pub witnesses: Vec<String>,
    pub tla_spec: Option<PathBuf>,
    pub tla_cfg: Option<PathBuf>,
    pub tlc_overrides: TlcOverrides,
    pub deterministic: bool,
}

impl Default for ProtocolRunRequest {
    fn default() -> Self {
        Self {
            mode: ProtocolEngineMode::Explicit,
            const_overrides: BTreeMap::new(),
            enable_symmetry: false,
            symmetry_domain_override: None,
            symmetry_group_override: None,
            check_deadlock: false,
            skip_safety: false,
            bmc_depth: 10,
            witnesses: Vec::new(),
            tla_spec: None,
            tla_cfg: None,
            tlc_overrides: TlcOverrides::default(),
            deterministic: false,
        }
    }
}

pub fn execute_protocol_verification(
    base_ir: &ProtocolIr,
    req: &ProtocolRunRequest,
    dispatcher: &SolverDispatcher,
) -> Result<ProtocolEvidenceReceipt, ProtocolError> {
    let t0 = Instant::now();
    let mut ir = base_ir.clone();
    validate_protocol_ir(base_ir)?;
    if !req.const_overrides.is_empty() {
        ir.apply_const_overrides(&req.const_overrides)?;
    }
    let model_sha256 = ir.canonical_sha256()?;
    let bounds = ir.bounds_map()?;
    let bounds_str = ir.bounds_summary()?;
    let calls_before = dispatcher.solve_calls();

    let (
        verdict,
        verdict_banner,
        honest_scope,
        symmetry,
        explicit_stats,
        bmc_bound,
        smt_obligations,
        witnesses,
        c3_summary,
        liveness_report,
        counterexample,
        cti_witness,
        detail,
    ) = match req.mode {
        ProtocolEngineMode::Explicit => {
            let (sym_report, orbit) = if req.enable_symmetry {
                let (rep, orb) = check_symmetry_admissibility(
                    &ir,
                    ProtocolEngineMode::Explicit,
                    req.symmetry_domain_override.as_deref(),
                    req.symmetry_group_override,
                    dispatcher,
                )?;
                (Some(rep), orb)
            } else {
                (None, None)
            };
            let ex = run_explicit_bfs(
                &ir,
                orbit.as_ref(),
                &ExplicitOptions {
                    check_deadlock: req.check_deadlock,
                    skip_safety: req.skip_safety,
                    deterministic: req.deterministic,
                    max_depth_limit: None,
                },
            )?;
            let sym_note = match &sym_report {
                Some(r) if r.applied => format!(" with {} orbit reduction", r.group),
                Some(r) => format!(
                    " (symmetry {} rejected: {}; fell back to unreduced explicit BFS)",
                    r.group,
                    r.rejection_reason.as_deref().unwrap_or("inadmissible")
                ),
                None => String::new(),
            };
            if let Some(trace) = ex.violation {
                let clause = trace
                    .violated_clause
                    .clone()
                    .unwrap_or_else(|| "Safety".to_string());
                (
                    ProtocolVerdict::Violation,
                    "VIOLATION".to_string(),
                    format!("Finite explicit state exploration ({bounds_str}){sym_note}"),
                    sym_report,
                    Some(ex.stats),
                    None,
                    Vec::new(),
                    Vec::new(),
                    None,
                    None,
                    Some(trace),
                    None,
                    format!(
                        "Explicit Bit-Packed BFS found validated Init-reachable violation ({clause}){sym_note}"
                    ),
                )
            } else {
                let (verdict, banner) = if req.skip_safety {
                    (
                        ProtocolVerdict::GraphEnumerated,
                        format!("GRAPH_ENUMERATED({bounds_str}, safety=off)"),
                    )
                } else {
                    (
                        ProtocolVerdict::FiniteModelProven,
                        format!("FINITE_MODEL_PROVEN({bounds_str})"),
                    )
                };
                (
                    verdict,
                    banner,
                    format!("Finite explicit state exploration ({bounds_str}){sym_note}"),
                    sym_report,
                    Some(ex.stats),
                    None,
                    Vec::new(),
                    Vec::new(),
                    None,
                    None,
                    None,
                    None,
                    format!(
                        "Explicit BFS exhausted the finite graph (safety_checked={}){sym_note}",
                        !req.skip_safety
                    ),
                )
            }
        }
        ProtocolEngineMode::Bmc => {
            let out = run_full_prefix_bmc(&ir, req.bmc_depth, &req.witnesses, dispatcher)?;
            (
                out.verdict,
                out.verdict_banner,
                format!("Full-prefix symbolic BMC 0..{} ({bounds_str})", out.bound_k),
                None,
                None,
                Some(out.bound_k),
                out.obligations,
                out.witnesses,
                None,
                None,
                out.counterexample,
                None,
                out.detail,
            )
        }
        ProtocolEngineMode::Induction => {
            let out = run_unbounded_induction(&ir, dispatcher)?;
            (
                out.verdict,
                out.verdict_banner,
                "Unbounded parameterized induction (symbolic 64-bit domain & counter parameters in QF_UFBV)".to_string(),
                None,
                None,
                None,
                out.obligations,
                Vec::new(),
                None,
                None,
                None,
                out.cti_witness,
                out.detail,
            )
        }
        ProtocolEngineMode::C3 => {
            let out = run_c3_ownership_framing(&ir, dispatcher)?;
            (
                out.verdict,
                out.verdict_banner,
                "C3 Single-Resource Ownership Token + Monotonic Ghost State + Local/Global Framing (unbounded QF_UFBV)".to_string(),
                None,
                None,
                None,
                out.obligations,
                Vec::new(),
                Some(out.summary),
                None,
                None,
                out.cti_witness,
                out.detail,
            )
        }
        ProtocolEngineMode::Liveness => {
            let out = run_liveness_split_track(
                &ir,
                req.enable_symmetry,
                req.tla_spec.as_deref(),
                req.tla_cfg.as_deref(),
                &req.tlc_overrides,
                req.deterministic,
            )?;
            let sym_rep = if req.enable_symmetry {
                Some(SymmetryReport {
                    requested: true,
                    domain: ir.symmetry.as_ref().map(|s| s.domain.clone()),
                    group: "FORBIDDEN_IN_LIVENESS".to_string(),
                    admissible: false,
                    applied: false,
                    generators_checked: 0,
                    rejection_reason: Some(
                        "Symmetry is strictly forbidden in Liveness split-track mode; forced SYMMETRY=OFF".to_string(),
                    ),
                    obligations: Vec::new(),
                })
            } else {
                None
            };
            (
                out.verdict,
                out.verdict_banner,
                format!("Native Java TLC Liveness split-track (SYMMETRY=OFF, {bounds_str})"),
                sym_rep,
                None,
                None,
                Vec::new(),
                Vec::new(),
                None,
                Some(out.report),
                None,
                None,
                out.detail,
            )
        }
    };

    let smt_queries_dispatched = dispatcher.solve_calls().saturating_sub(calls_before);
    let body = ProtocolEvidenceBody {
        schema_version: PROTOCOL_RECEIPT_SCHEMA_VERSION.to_string(),
        timestamp_utc: String::new(),
        engine: ProtocolEngineInfo::current(),
        model_id: ir.model_id,
        model_sha256,
        engine_mode: req.mode,
        verdict,
        verdict_banner,
        honest_scope,
        bounds,
        smt_queries_dispatched,
        symmetry,
        explicit_stats,
        bmc_bound,
        smt_obligations,
        witnesses,
        c3_summary,
        liveness_report,
        counterexample,
        cti_witness,
        evidence_sha256: String::new(),
        detail,
    };
    ProtocolEvidenceReceipt::seal(body, t0.elapsed().as_millis() as u64, req.deterministic)
}
