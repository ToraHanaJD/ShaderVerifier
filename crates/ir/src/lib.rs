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
mod float;
pub use float::{f16_bits_to_f32, f32_to_f16_bits_rne};
pub mod barrier_contract;
pub mod canonical_json;
pub mod capabilities;
pub mod pipeline_state;
pub mod variant_space;
pub use capabilities::*;
pub use pipeline_state::*;
pub use variant_space::*;
pub mod contract;
pub mod core_ir;
mod frontier;
pub mod profile;
pub mod smt_expr;
pub use contract::raytracing::*;
pub use frontier::*;
pub mod error;
pub mod receipt;
pub mod subprocess;

pub use barrier_contract::{
    bind_barrier_contract_to_ir, compile_perm_bool_to_smt2, compile_perm_expr_to_smt2,
    enumerate_static_barriers, extract_barrier_contract_from_shader_comments, gcd_u32, lcm_u64,
    parse_and_validate_barrier_contract_json, parse_perm_bool_expr, parse_perm_expr,
    validate_barrier_contract, BarrierAnchor, BarrierAnchorMismatch, BarrierContractSet,
    BarrierContractSourceKind, BarrierRedistributionRule, BoundBarrierContract, BoundBarrierRule,
    PermBinOp, PermBoolExpr, PermCmpOp, PermExpr, PermFootprintSpec, PermFraction,
    PermFractionSpec, PermGrantSpec, PermSmtEnv, StaticBarrierSite,
    BARRIER_CONTRACT_SCHEMA_VERSION,
};
pub use canonical_json::{
    is_valid_sha256_hex, receipt_digest_without_timestamp, receipt_digest_without_timing,
    sha256_canonical_json, sha256_file, sha256_hex, to_canonical_json_string,
    to_compact_canonical_bytes, utc_now_rfc3339,
};
pub use contract::{
    collect_expr_idents, compile_expr_to_smt2, eval_expr_bool, f32_to_smt2_lit, glob_matches,
    merge_domain_contracts, parse_and_validate_domain_contract, parse_contract_expr,
    sanitize_smt_ident, validate_comparison_spec, validate_domain_contract, ComparisonMode,
    ComparisonSpec, ContractClause, ContractExpr, ContractSymbol, DescriptorHeap, DescriptorSlot,
    DescriptorView, DomainContract, HeapMapping, StaticBindings, VacuityGuard,
    DOMAIN_CONTRACT_SCHEMA_VERSION,
};
pub use core_ir::{
    parse_and_validate_core_ir, validate_core_ir, BuiltinKind, CmpPred, CoreSsaIr, DerivativeAxis,
    DescriptorHeapKind, ExecutionModel, FpFlags, FpModeKind, FpModel, IncludeFrame, IrBlock,
    IrFunction, IrInst, IrOp, IrParam, IrTerminator, IrType, MacroFrame, MathFunc, PhiIncoming,
    PhiNode, ProducerInfo, ProvenanceEntry, ResourceDecl, ResourceKind, ShaderStage,
    SharedMemoryDecl, StructuredControl, ValueRef, WaveIntrinsic, CORE_SSA_IR_SCHEMA_VERSION,
};
pub use error::IrError;
pub use profile::{
    discover_dxil_dll_pair, discover_venv_relative_tool, discover_windows_sdk_x64_tool,
    find_on_path, load_engine_profile, parse_and_validate_engine_profile, resolve_profile_path,
    validate_engine_profile, EngineProfile, RegisterBudgets, ResolvedToolchain, SolverBudgets,
    ToolOverrides, ToolPathsConfig, ENGINE_PROFILE_SCHEMA_VERSION,
};
pub use receipt::{
    BarrierEpochDecision, BarrierPermReceiptStats, DeviceReplayInfo, EngineFeatureFlags,
    EngineInfo, KInductionLoopDecision, KInductionReceiptStats, KInductionStatus, ReceiptInputs,
    SepHeapReceiptStats, SymmetryQueryDecision, SymmetryReceiptStats, Verdict,
    EVIDENCE_RECEIPT_SCHEMA_VERSION,
};
