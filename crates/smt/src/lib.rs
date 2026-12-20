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
pub mod dag;
pub mod envelopes;
pub mod error;
mod receipt;
pub mod smt2;
pub use receipt::{EvidenceReceipt, ObligationEvidence, ObligationReceipt};
pub mod solver;
pub mod typestate;

pub use dag::{
    DagNode, DagNodeKind, HardwareFpLowering, MathSiteInfo, NodeId, OpaqueRef, SlicedDag, SmtDag,
    SmtSort, DEFAULT_MAX_DAG_NODES,
};
pub use envelopes::{
    build_fp_violation_smt2, check_fp_pair_concrete, confirm_math_witness, eval_reference_math_f32,
    fp_lit, instantiate_math_envelopes, rn_rsqrt32, EnvelopeInstantiation,
};
pub use error::SmtError;
pub use smt2::{
    f16_bits_to_f32, f32_to_f16_bits_rne, infer_smt2_logic, parse_smt_model_sexpr, parse_smt_term,
    strip_smt2_comments, validate_portable_smt2, SmtModelValue, SmtQuerySpec,
};
pub use solver::{
    current_job_deadline, current_thread_worker_pid, enter_absolute_job_deadline,
    enter_job_deadline, job_deadline_expired, reset_current_thread_workers, JobDeadlineGuard,
    SolverCapability, SolverChoice, SolverConfig, SolverDispatcher, SolverKind, SolverOutcome,
    SolverStatus,
};
pub use typestate::{
    build_trivial_sat_vacuity_query, merge_counterexample_fields, CertifiedVerdict,
    NonProvenOutcome, OpaqueFailClosed, OpaqueFreeObligation, ProvenanceBound, Sat, SolverVerified,
    UncheckedObligation, VacuityCheckInput, VacuityChecked, VacuityFailure,
};
