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
#[cfg(windows)]
mod batch_process;
mod doctor;
mod engine;
mod pipeline;
mod validate_contract;
mod variants;
mod wgsl;

use clap::{Args, Parser, Subcommand, ValueEnum};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use sv_dxbc_frontend::{lower_dxbc_to_core_ir, DxbcModule};
use sv_dxil_frontend::{lower_dxil_to_core_ir, DxilLowerOptions, DxilModule};
use sv_gles_frontend::{lower_gles_to_core_ir, GlesModule, GlesPrecisionContract};
use sv_ir::*;
use sv_msl_frontend::{
    lower_msl_to_core_ir, parse_msl_source_bytes, parse_sample_footprints_map,
    verify_strict_companion, MetalPrecisionContract, MslMetadata,
};
use sv_passes::*;
use sv_protocol::{
    execute_protocol_verification, list_protocol_templates, protocol_template_ir,
    ProtocolEngineMode, ProtocolIr, ProtocolRunRequest, SymmetryGroupKind, TlcOverrides,
};
use sv_readback::{
    execute_readback_pair, ReadbackComparisonKind, ReadbackComparisonSpec, ReadbackMode,
    ReadbackQuantFormat, ReadbackRequest, ReadbackVerdict,
};
use sv_smt::*;
use sv_spirv_frontend::{
    lower_spirv_to_core_ir, SourceMapResolver, SpirvLowerOptions, SpirvModuleView,
};

#[derive(Debug, Parser)]
#[command(
    name = "shader-verifier",
    version,
    about = "Engine-agnostic GPU shader & rendering protocol formal verifier"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSolver {
    Auto,
    Z3,
    Bitwuzla,
    Cvc5,
}

impl From<CliSolver> for SolverChoice {
    fn from(s: CliSolver) -> Self {
        match s {
            CliSolver::Auto => SolverChoice::Auto,
            CliSolver::Z3 => SolverChoice::Z3,
            CliSolver::Bitwuzla => SolverChoice::Bitwuzla,
            CliSolver::Cvc5 => SolverChoice::Cvc5,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliFpMode {
    #[value(name = "StrictIEEE")]
    StrictIeee,
    #[value(name = "GPU_FTZ_DAZ")]
    GpuFtzDaz,
    #[value(name = "DualMode_Symbolic")]
    DualModeSymbolic,
}

impl From<CliFpMode> for FpModeKind {
    fn from(m: CliFpMode) -> Self {
        match m {
            CliFpMode::StrictIeee => FpModeKind::StrictIeee,
            CliFpMode::GpuFtzDaz => FpModeKind::GpuFtzDaz,
            CliFpMode::DualModeSymbolic => FpModeKind::DualModeSymbolic,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliCbvMode {
    Raw,
    Reflected,
    EqualInput,
    SymbolicMapped,
    SerializedDefault,
}

impl From<CliCbvMode> for CbvBindingMode {
    fn from(m: CliCbvMode) -> Self {
        match m {
            CliCbvMode::Raw => CbvBindingMode::Raw,
            CliCbvMode::Reflected => CbvBindingMode::Reflected,
            CliCbvMode::EqualInput => CbvBindingMode::EqualInput,
            CliCbvMode::SymbolicMapped => CbvBindingMode::SymbolicMapped,
            CliCbvMode::SerializedDefault => CbvBindingMode::SerializedDefault,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMinPrec {
    Fp32,
    Fp16,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliComparison {
    BitExact,
    StrictEpsilon,
    QuantizedCode,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliReadbackMode {
    Dx11Compute,
    Dx12Compute,
    Dx12Mrt4,
    VulkanCompute,
    Metal,
}

impl From<CliReadbackMode> for ReadbackMode {
    fn from(m: CliReadbackMode) -> Self {
        match m {
            CliReadbackMode::Dx11Compute => ReadbackMode::Dx11Compute,
            CliReadbackMode::Dx12Compute => ReadbackMode::Dx12Compute,
            CliReadbackMode::Dx12Mrt4 => ReadbackMode::Dx12Mrt4,
            CliReadbackMode::VulkanCompute => ReadbackMode::VulkanCompute,
            CliReadbackMode::Metal => ReadbackMode::Metal,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliProtocolMode {
    Explicit,
    Bmc,
    Induction,
    C3,
    Liveness,
}

impl From<CliProtocolMode> for ProtocolEngineMode {
    fn from(m: CliProtocolMode) -> Self {
        match m {
            CliProtocolMode::Explicit => ProtocolEngineMode::Explicit,
            CliProtocolMode::Bmc => ProtocolEngineMode::Bmc,
            CliProtocolMode::Induction => ProtocolEngineMode::Induction,
            CliProtocolMode::C3 => ProtocolEngineMode::C3,
            CliProtocolMode::Liveness => ProtocolEngineMode::Liveness,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSymmetryGroup {
    #[value(name = "sn")]
    Sn,
    #[value(name = "zn")]
    Zn,
    #[value(name = "none")]
    None,
}

impl From<CliSymmetryGroup> for SymmetryGroupKind {
    fn from(g: CliSymmetryGroup) -> Self {
        match g {
            CliSymmetryGroup::Sn => SymmetryGroupKind::FullSymmetric,
            CliSymmetryGroup::Zn => SymmetryGroupKind::Cyclic,
            CliSymmetryGroup::None => SymmetryGroupKind::None,
        }
    }
}

#[derive(Debug, Args)]
struct SolverOptions {
    #[arg(long, value_enum)]
    solver: Option<CliSolver>,

    #[arg(long)]
    timeout_ms: Option<u64>,

    #[arg(long)]
    profile: Option<String>,

    #[arg(long)]
    z3_bin: Option<PathBuf>,

    #[arg(long)]
    bitwuzla_bin: Option<PathBuf>,

    #[arg(long)]
    cvc5_bin: Option<PathBuf>,

    #[arg(long)]
    python_bin: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct CommonSolverArgs {
    #[command(flatten)]
    options: SolverOptions,

    #[arg(long = "export-smt-dir", visible_alias = "smt-out-dir")]
    smt_out_dir: Option<PathBuf>,

    #[arg(long, default_value_t = false)]
    deterministic: bool,

    #[arg(long, default_value_t = false)]
    enable_symmetry: bool,

    #[arg(long)]
    receipt_out: PathBuf,
}

#[derive(Debug, Args)]
struct ShaderSolverArgs {
    #[command(flatten)]
    pipeline: pipeline::Inputs,
    #[arg(skip)]
    pipeline_contracts: Option<Box<pipeline::Contracts>>,
    #[command(flatten)]
    solver_args: CommonSolverArgs,

    #[arg(long, default_value_t = false)]
    enable_sep_heap: bool,

    #[arg(long, default_value_t = false)]
    enable_barrier_perm: bool,

    #[arg(long, default_value_t = false)]
    enable_k_induction: bool,

    /// Assume read-only static SRVs and writable UAVs use disjoint storage.
    #[arg(long)]
    assume_disjoint_srv_uav: bool,

    #[arg(long)]
    barrier_contract: Option<PathBuf>,

    #[arg(skip)]
    engine_artifacts: BTreeMap<String, String>,
}

impl std::ops::Deref for ShaderSolverArgs {
    type Target = CommonSolverArgs;

    fn deref(&self) -> &Self::Target {
        &self.solver_args
    }
}

impl ShaderSolverArgs {
    fn engine_flags(
        &self,
        profile: Option<&EngineProfile>,
        contract: Option<&DomainContract>,
    ) -> EngineFeatureFlags {
        EngineFeatureFlags {
            disjoint_static_srv_uav: self.assume_disjoint_srv_uav
                || profile.and_then(|p| p.disjoint_static_srv_uav) == Some(true)
                || contract.and_then(|c| c.disjoint_static_srv_uav) == Some(true),
            enable_sep_heap: self.enable_sep_heap,
            enable_symmetry: self.enable_symmetry,
            enable_barrier_perm: self.enable_barrier_perm,
            enable_k_induction: self.enable_k_induction,
        }
    }
}

impl std::ops::Deref for CommonSolverArgs {
    type Target = SolverOptions;

    fn deref(&self) -> &Self::Target {
        &self.options
    }
}

impl CommonSolverArgs {
    fn to_solver_config(&self, profile: Option<&EngineProfile>) -> SolverConfig {
        SolverConfig {
            smt_out_dir: self.smt_out_dir.clone(),
            deterministic_timing: self.deterministic,
            ..self.options.config(profile)
        }
    }
}

impl SolverOptions {
    fn resolve_profile(&self) -> Result<Option<(EngineProfile, String)>, String> {
        let name = self.profile.clone().or_else(|| {
            std::env::var("SV_PROFILE")
                .ok()
                .filter(|s| !s.trim().is_empty())
        });
        let Some(name_or_path) = name else {
            return Ok(None);
        };
        let (prof, sha, _) = load_engine_profile(&name_or_path)
            .map_err(|e| format!("engine_profile.v1 error: {e}"))?;
        Ok(Some((prof, sha)))
    }

    fn config(&self, profile: Option<&EngineProfile>) -> SolverConfig {
        let env_timeout = std::env::var("SV_SOLVER_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&ms| ms > 0);
        let timeout_ms = self
            .timeout_ms
            .or(env_timeout)
            .or_else(|| profile.and_then(|p| p.solver_budgets.timeout_ms))
            .unwrap_or(15_000);
        let choice = self
            .solver
            .map(SolverChoice::from)
            .or_else(|| {
                profile
                    .and_then(|p| p.solver_budgets.preferred_solver.as_deref())
                    .and_then(|s| match s.to_ascii_lowercase().as_str() {
                        "auto" => Some(SolverChoice::Auto),
                        "z3" => Some(SolverChoice::Z3),
                        "bitwuzla" => Some(SolverChoice::Bitwuzla),
                        "cvc5" => Some(SolverChoice::Cvc5),
                        _ => None,
                    })
            })
            .unwrap_or(SolverChoice::Auto);
        let resolved = ResolvedToolchain::resolve_solver_tools(
            profile,
            &ToolOverrides {
                z3_bin: self.z3_bin.clone(),
                bitwuzla_bin: self.bitwuzla_bin.clone(),
                cvc5_bin: self.cvc5_bin.clone(),
                python_bin: self.python_bin.clone(),
                ..Default::default()
            },
            matches!(choice, SolverChoice::Auto | SolverChoice::Z3),
            matches!(choice, SolverChoice::Auto | SolverChoice::Bitwuzla),
            matches!(choice, SolverChoice::Auto | SolverChoice::Cvc5),
        );
        SolverConfig {
            choice,
            timeout_ms,
            memory_limit_mb: profile
                .and_then(|p| p.solver_budgets.memory_limit_mb)
                .unwrap_or(2_048),
            cvc5_rlimit: profile
                .and_then(|p| p.solver_budgets.cvc5_rlimit)
                .unwrap_or(10_000_000),
            z3_bin: resolved.z3_bin,
            bitwuzla_bin: resolved.bitwuzla_bin,
            cvc5_bin: resolved.cvc5_bin,
            python_bin: resolved.python_bin,
            smt_out_dir: None,
            deterministic_timing: false,
        }
    }
}

#[derive(Debug, Subcommand)]
#[allow(clippy::enum_variant_names)]
enum Commands {
    /// Verify a device profile or pipeline state, optionally against one shader.
    VerifyPipeline(pipeline::Verify),
    /// Verify reachable variant coverage and audit packaged variants against a finite rule space.
    VerifyVariants(variants::Verify),
    /// Probe solver, compiler and readback availability without building or writing files.
    Doctor {
        /// Emit a doctor.v1 report for automation.
        #[arg(long)]
        json: bool,
    },
    #[command(flatten)]
    Engine(engine::EngineCommand),
    /// Verify a Core SSA IR (`core_ssa_ir.v1`) JSON unit (single or old/new pair)
    VerifyIr {
        #[arg(long)]
        ir: PathBuf,

        #[arg(long)]
        compare_ir: Option<PathBuf>,

        #[arg(long)]
        contracts: Option<PathBuf>,

        #[arg(long)]
        passes: Option<String>,

        #[command(flatten)]
        common: ShaderSolverArgs,
    },

    /// Validate WGSL and verify a single entry or an old/new pair.
    #[command(mut_arg("receipt_out", |arg| arg.required(false).default_value("receipt.json")))]
    VerifyWgsl {
        #[arg(long)]
        wgsl: PathBuf,
        #[arg(long)]
        compare_wgsl: Option<PathBuf>,
        #[arg(long)]
        entry: Option<String>,
        #[arg(long)]
        passes: Option<String>,
        #[arg(long)]
        contracts: Option<PathBuf>,
        #[arg(long)]
        dump_ir_out: Option<PathBuf>,
        #[command(flatten)]
        comparison: wgsl::Comparison,
        #[command(flatten)]
        common: ShaderSolverArgs,
    },

    /// Verify a SPIR-V `.spv` binary (single or old/new pair) with optional sourcemap & macro_map
    #[command(alias = "verify")]
    VerifySpirv {
        #[arg(long)]
        spv: PathBuf,

        #[command(flatten)]
        comparison: wgsl::Comparison,

        #[arg(long)]
        preopt_spv: Option<PathBuf>,

        #[arg(long)]
        sourcemap: Option<PathBuf>,

        #[arg(long)]
        macro_map: Option<PathBuf>,

        #[arg(long)]
        compare_spv: Option<PathBuf>,

        #[arg(long)]
        compare_sourcemap: Option<PathBuf>,

        #[arg(long)]
        compare_macro_map: Option<PathBuf>,

        #[arg(long)]
        entry: Option<String>,

        #[arg(long, value_enum)]
        fp_mode: Option<CliFpMode>,

        #[arg(long)]
        contracts: Option<PathBuf>,

        #[arg(long)]
        passes: Option<String>,

        #[arg(long)]
        dump_ir_out: Option<PathBuf>,

        #[command(flatten)]
        common: ShaderSolverArgs,
    },

    /// Check domain layers, witness satisfiability and optional shader bindings.
    ValidateContract(validate_contract::Validate),

    /// Print a non-authoritative JSON inventory and unfilled host contract template
    ContractTemplate {
        #[arg(long)]
        dxil: PathBuf,

        /// Optional existing domain contract JSON to diff against static requirements
        #[arg(long)]
        contracts: Option<PathBuf>,

        /// Optional file path to write the JSON output instead of stdout
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Verify one DXIL binary, assert UAV outputs, or compare two binaries
    VerifyDxil {
        #[arg(long)]
        dxil: PathBuf,

        /// Select a DXR export (defaults to the shader table raygen).
        #[arg(long, value_name = "NAME")]
        export: Option<String>,

        #[arg(long)]
        compare_dxil: Option<PathBuf>,

        #[arg(long)]
        contracts: Option<PathBuf>,

        #[arg(long)]
        cbv_bindings: Option<PathBuf>,

        #[arg(long, value_enum, default_value_t = CliCbvMode::Raw)]
        cbv_mode: CliCbvMode,

        #[arg(long, value_enum, default_value_t = CliMinPrec::Fp32)]
        min_precision: CliMinPrec,

        #[arg(long, value_enum)]
        comparison: Option<CliComparison>,

        #[arg(long)]
        epsilon: Option<f64>,

        #[arg(long)]
        math_justification: Option<String>,

        #[arg(long)]
        quantization: Option<String>,

        #[arg(long)]
        nan_rule: Option<String>,

        #[arg(long)]
        inf_rule: Option<String>,

        /// Check u0 words, e.g. "uav_words[0..3,8] == 0" or "uav_word[2] is_finite".
        #[arg(
            long,
            value_name = "EXPR",
            conflicts_with = "compare_dxil",
            requires = "contracts"
        )]
        assert_output: Option<DxilOutputAssertion>,

        /// Rename a candidate CBV space for Pass 4. Repeat for simultaneous mappings.
        #[arg(long, value_name = "FROM=TO", value_parser = parse_cbv_space, requires = "compare_dxil")]
        remap_cbv_space: Vec<(u32, u32)>,

        #[arg(long)]
        dxil_dll: Option<PathBuf>,

        #[arg(long)]
        passes: Option<String>,

        #[arg(long)]
        dump_ir_out: Option<PathBuf>,

        #[command(flatten)]
        common: ShaderSolverArgs,
    },

    /// Verify a DXBC SM4/SM5 `.dxbc` binary (single safety or old/new equivalence)
    VerifyDxbc {
        #[arg(long)]
        dxbc: PathBuf,

        #[arg(long)]
        compare_dxbc: Option<PathBuf>,

        #[arg(long)]
        contracts: Option<PathBuf>,

        #[arg(long, value_enum)]
        comparison: Option<CliComparison>,

        #[arg(long)]
        epsilon: Option<f64>,

        #[arg(long)]
        quantization: Option<String>,

        #[arg(long)]
        passes: Option<String>,

        #[arg(long)]
        dump_ir_out: Option<PathBuf>,

        #[command(flatten)]
        common: ShaderSolverArgs,
    },

    /// Verify a Metal `.metal` shader (with optional strict companion `.metallib` & `resmap.json`)
    VerifyMsl {
        #[arg(long)]
        msl: PathBuf,

        #[arg(long)]
        compare_msl: Option<PathBuf>,

        #[arg(long)]
        metallib: Option<PathBuf>,

        #[arg(long)]
        compare_metallib: Option<PathBuf>,

        #[arg(long)]
        resmap: Option<PathBuf>,

        #[arg(long)]
        compare_resmap: Option<PathBuf>,

        #[arg(long, default_value = "macos")]
        os_target: String,

        #[arg(long)]
        fast_math: Option<bool>,

        #[arg(long)]
        local_size: Option<String>,

        #[arg(long)]
        dispatch_groups: Option<String>,

        #[arg(long)]
        precision_contract: Option<PathBuf>,

        #[arg(long)]
        sample_footprints: Option<PathBuf>,

        #[arg(long)]
        contracts: Option<PathBuf>,

        #[arg(long, value_enum)]
        comparison: Option<CliComparison>,

        #[arg(long)]
        epsilon: Option<f64>,

        #[arg(long)]
        quantization: Option<String>,

        #[arg(long)]
        passes: Option<String>,

        #[arg(long)]
        dump_ir_out: Option<PathBuf>,

        #[command(flatten)]
        common: ShaderSolverArgs,
    },

    /// Verify a GLSL ES 3.x shader (single safety or old/new equivalence)
    VerifyGles {
        #[arg(long)]
        gles: PathBuf,

        #[arg(long)]
        compare_gles: Option<PathBuf>,

        #[arg(long, default_value = "cs")]
        stage: String,

        #[arg(long)]
        dispatch_groups: Option<String>,

        #[arg(long)]
        precision_contract: Option<PathBuf>,

        #[arg(long)]
        native_fp16_only: bool,

        #[arg(long)]
        contracts: Option<PathBuf>,

        #[arg(long, value_enum)]
        comparison: Option<CliComparison>,

        #[arg(long)]
        epsilon: Option<f64>,

        #[arg(long)]
        quantization: Option<String>,

        #[arg(long)]
        passes: Option<String>,

        #[arg(long)]
        dump_ir_out: Option<PathBuf>,

        #[command(flatten)]
        common: ShaderSolverArgs,
    },
    /// Run physical GPU dual-sentinel differential readback.
    Readback {
        #[command(flatten)]
        options: ReadbackOptions,
        #[arg(long)]
        input_bin: Option<PathBuf>,
        #[arg(long)]
        cbv_bin: Option<PathBuf>,
        #[arg(long)]
        receipt_out: PathBuf,
    },
    /// Reconstruct input buffers from a VIOLATION and optionally run differential readback.
    ReproReadback {
        #[command(flatten)]
        options: ReadbackOptions,
        #[arg(long)]
        receipt: PathBuf,
        #[arg(long)]
        check_id: Option<String>,
        #[arg(long)]
        out_dir: PathBuf,
        /// Write the deterministic plan and buffers without probing or running a GPU.
        #[arg(long)]
        dry_run: bool,
    },
    /// List built-in rendering protocol models and their default constants.
    ListProtocolTemplates {
        #[arg(long)]
        json: bool,
    },
    /// Verify a protocol_ir.v1 file or a built-in rendering protocol.
    Protocol(ProtocolCliArgs),
    /// Run a JSON manifest of CLI subcommands in a single persistent worker-pool process.
    Batch {
        #[arg(long)]
        manifest: PathBuf,

        /// Run independent manifest entries concurrently; results retain manifest order.
        #[arg(long, default_value_t = std::num::NonZeroUsize::MIN)]
        jobs: std::num::NonZeroUsize,

        #[arg(long)]
        summary_out: Option<PathBuf>,

        /// Make child receipts and the batch summary byte-reproducible.
        #[arg(long, default_value_t = false)]
        deterministic: bool,

        /// Optional per-job cooperative wall-clock deadline in milliseconds (also honors SV_JOB_TIMEOUT_MS).
        #[arg(long)]
        job_timeout_ms: Option<u64>,

        #[arg(long, default_value_t = false)]
        enable_sep_heap: bool,

        #[arg(long, default_value_t = false)]
        enable_symmetry: bool,

        #[arg(long, default_value_t = false)]
        enable_barrier_perm: bool,

        #[arg(long, default_value_t = false)]
        enable_k_induction: bool,
    },
}

fn main() -> ExitCode {
    // Windows' main stack is small for debug builds of the CLI parser and Naga.
    match std::thread::Builder::new()
        .name("verifier".into())
        .stack_size(8 << 20)
        .spawn(|| {
            #[cfg(windows)]
            if let Some(code) = batch_process::entry() {
                return code;
            }
            if let Some(code) = engine::worker() {
                return code;
            }
            run_cli(std::env::args_os())
        }) {
        Ok(worker) => worker.join().unwrap_or(ExitCode::from(2)),
        Err(e) => {
            eprintln!("cannot start verifier: {e}");
            ExitCode::from(2)
        }
    }
}

fn run_cli(args: impl IntoIterator<Item = std::ffi::OsString>) -> ExitCode {
    let cli = match Cli::try_parse_from(args) {
        Ok(c) => c,
        Err(e) => {
            let _ = e.print();
            return ExitCode::from(if e.use_stderr() { 3 } else { 0 });
        }
    };

    let _env_deadline_guard =
        if !matches!(cli.command, Commands::Batch { .. } | Commands::Engine(_)) {
            let env_budget = std::env::var("SV_JOB_TIMEOUT_MS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|&ms| ms > 0)
                .map(std::time::Duration::from_millis);
            env_budget.map(|dur| sv_smt::enter_job_deadline(Some(dur)))
        } else {
            None
        };
    ExitCode::from(dispatch_command(cli.command) as u8)
}

fn dispatch_command(mut command: Commands) -> i32 {
    let shader = match &mut command {
        Commands::VerifyIr { common, .. } => Some((common, None)),
        Commands::VerifyWgsl {
            common,
            dump_ir_out,
            ..
        }
        | Commands::VerifySpirv {
            common,
            dump_ir_out,
            ..
        }
        | Commands::VerifyDxil {
            common,
            dump_ir_out,
            ..
        }
        | Commands::VerifyDxbc {
            common,
            dump_ir_out,
            ..
        }
        | Commands::VerifyMsl {
            common,
            dump_ir_out,
            ..
        }
        | Commands::VerifyGles {
            common,
            dump_ir_out,
            ..
        } => Some((common, dump_ir_out.as_deref())),
        _ => None,
    };
    if let Some((common, dump)) = shader {
        if let Err(e) = common.load_pipeline(dump) {
            eprintln!("{e}");
            return 3;
        }
    }
    match &command {
        Commands::VerifyDxil { common, .. }
        | Commands::VerifyDxbc { common, .. }
        | Commands::VerifyMsl { common, .. }
        | Commands::VerifyGles { common, .. }
            if common.barrier_contract.is_some() =>
        {
            eprintln!("--barrier-contract requires verify-ir or verify-spirv with Pass 3");
            return 3;
        }
        _ => {}
    }
    match command {
        Commands::VerifyPipeline(options) => pipeline::run(options),
        Commands::VerifyVariants(options) => variants::run(options),
        Commands::ValidateContract(args) => args.run(),
        Commands::ContractTemplate {
            dxil,
            contracts,
            out,
        } => {
            let provided = match load_contract_checked(contracts.as_deref()) {
                Ok((dc, _)) => dc,
                Err(msg) => {
                    eprintln!("{msg}");
                    return 3;
                }
            };
            match DxilModule::from_file(&dxil) {
                Ok(m) => {
                    let rendered = format!("{:#}\n", m.host_requirements(provided.as_ref()));
                    if let Some(path) = out {
                        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                            if let Err(e) = std::fs::create_dir_all(parent) {
                                eprintln!("Failed to create output directory: {e}");
                                return 3;
                            }
                        }
                        if let Err(e) = std::fs::write(&path, rendered) {
                            eprintln!("Failed to write {}: {e}", path.display());
                            return 3;
                        }
                    } else {
                        print!("{rendered}");
                    }
                    0
                }
                Err(e) => {
                    eprintln!("DXIL reflection failed: {e}");
                    3
                }
            }
        }
        Commands::Doctor { json } => doctor::run(json),
        Commands::Engine(job) => engine::dispatch(job),
        Commands::VerifyIr {
            ir,
            compare_ir,
            contracts,
            passes,
            common,
        } => cmd_verify_ir(
            &ir,
            compare_ir.as_deref(),
            contracts.as_deref(),
            passes.as_deref(),
            &common,
        ),
        Commands::VerifyWgsl {
            wgsl,
            compare_wgsl,
            entry,
            passes,
            contracts,
            dump_ir_out,
            comparison,
            common,
        } => cmd_verify_spirv(
            &wgsl,
            None,
            None,
            None,
            compare_wgsl.as_deref(),
            None,
            None,
            entry.as_deref(),
            None,
            contracts.as_deref(),
            passes.as_deref(),
            dump_ir_out.as_deref(),
            &common,
            true,
            &comparison,
        ),
        Commands::VerifySpirv {
            spv,
            comparison,
            preopt_spv,
            sourcemap,
            macro_map,
            compare_spv,
            compare_sourcemap,
            compare_macro_map,
            entry,
            fp_mode,
            contracts,
            passes,
            dump_ir_out,
            common,
        } => cmd_verify_spirv(
            &spv,
            preopt_spv.as_deref(),
            sourcemap.as_deref(),
            macro_map.as_deref(),
            compare_spv.as_deref(),
            compare_sourcemap.as_deref(),
            compare_macro_map.as_deref(),
            entry.as_deref(),
            fp_mode.map(Into::into),
            contracts.as_deref(),
            passes.as_deref(),
            dump_ir_out.as_deref(),
            &common,
            false,
            &comparison,
        ),
        Commands::VerifyDxil {
            dxil,
            export,
            compare_dxil,
            contracts,
            cbv_bindings,
            cbv_mode,
            min_precision,
            comparison,
            epsilon,
            math_justification,
            quantization,
            nan_rule,
            inf_rule,
            assert_output,
            remap_cbv_space,
            dxil_dll,
            passes,
            dump_ir_out,
            common,
        } => cmd_verify_dxil(
            &dxil,
            export.as_deref(),
            compare_dxil.as_deref(),
            contracts.as_deref(),
            cbv_bindings.as_deref(),
            cbv_mode.into(),
            matches!(min_precision, CliMinPrec::Fp16),
            comparison,
            epsilon,
            math_justification,
            quantization,
            nan_rule,
            inf_rule,
            assert_output.as_ref(),
            &remap_cbv_space,
            dxil_dll.as_deref(),
            passes.as_deref(),
            dump_ir_out.as_deref(),
            &common,
        ),
        Commands::VerifyDxbc {
            dxbc,
            compare_dxbc,
            contracts,
            comparison,
            epsilon,
            quantization,
            passes,
            dump_ir_out,
            common,
        } => cmd_verify_dxbc(
            &dxbc,
            compare_dxbc.as_deref(),
            contracts.as_deref(),
            comparison,
            epsilon,
            quantization.as_deref(),
            passes.as_deref(),
            dump_ir_out.as_deref(),
            &common,
        ),
        Commands::VerifyMsl {
            msl,
            compare_msl,
            metallib,
            compare_metallib,
            resmap,
            compare_resmap,
            os_target,
            fast_math,
            local_size,
            dispatch_groups,
            precision_contract,
            sample_footprints,
            contracts,
            comparison,
            epsilon,
            quantization,
            passes,
            dump_ir_out,
            common,
        } => cmd_verify_msl(VerifyMslArgs {
            msl: &msl,
            compare_msl: compare_msl.as_deref(),
            metallib: metallib.as_deref(),
            compare_metallib: compare_metallib.as_deref(),
            resmap: resmap.as_deref(),
            compare_resmap: compare_resmap.as_deref(),
            os_target: &os_target,
            fast_math,
            local_size: local_size.as_deref(),
            dispatch_groups: dispatch_groups.as_deref(),
            precision_contract: precision_contract.as_deref(),
            sample_footprints: sample_footprints.as_deref(),
            contracts: contracts.as_deref(),
            comparison,
            epsilon,
            quantization: quantization.as_deref(),
            passes: passes.as_deref(),
            dump_ir_out: dump_ir_out.as_deref(),
            common: &common,
        }),
        Commands::VerifyGles {
            gles,
            compare_gles,
            stage,
            dispatch_groups,
            precision_contract,
            native_fp16_only,
            contracts,
            comparison,
            epsilon,
            quantization,
            passes,
            dump_ir_out,
            common,
        } => cmd_verify_gles(VerifyGlesArgs {
            gles: &gles,
            compare_gles: compare_gles.as_deref(),
            stage: &stage,
            dispatch_groups: dispatch_groups.as_deref(),
            precision_contract: precision_contract.as_deref(),
            native_fp16_only,
            contracts: contracts.as_deref(),
            comparison,
            epsilon,
            quantization: quantization.as_deref(),
            passes: passes.as_deref(),
            dump_ir_out: dump_ir_out.as_deref(),
            common: &common,
        }),
        Commands::Readback {
            options,
            input_bin,
            cbv_bin,
            receipt_out,
        } => cmd_readback(
            options,
            ReadbackSource::Files {
                input_bin,
                cbv_bin,
                receipt_out,
            },
        ),
        Commands::ReproReadback {
            options,
            receipt,
            check_id,
            out_dir,
            dry_run,
        } => cmd_readback(
            options,
            ReadbackSource::Witness {
                receipt,
                check_id,
                out_dir,
                dry_run,
            },
        ),
        Commands::ListProtocolTemplates { json } => cmd_list_protocol_templates(json),
        Commands::Protocol(args) => cmd_protocol(args),
        Commands::Batch {
            manifest,
            jobs,
            summary_out,
            deterministic,
            job_timeout_ms,
            enable_sep_heap,
            enable_symmetry,
            enable_barrier_perm,
            enable_k_induction,
        } => cmd_batch(
            &manifest,
            summary_out.as_deref(),
            jobs.get(),
            deterministic,
            job_timeout_ms,
            EngineFeatureFlags {
                enable_sep_heap,
                enable_symmetry,
                enable_barrier_perm,
                enable_k_induction,
                ..Default::default()
            },
        ),
    }
}

fn init_heap_symmetry_stats(
    flags: EngineFeatureFlags,
) -> (SepHeapReceiptStats, SymmetryReceiptStats) {
    let sep = if flags.enable_sep_heap {
        SepHeapReceiptStats::enabled_empty()
    } else {
        SepHeapReceiptStats::disabled()
    };
    let sym = if flags.enable_symmetry {
        SymmetryReceiptStats::enabled_empty()
    } else {
        SymmetryReceiptStats::disabled()
    };
    (sep, sym)
}

fn init_barrier_induction_stats(
    flags: EngineFeatureFlags,
) -> (BarrierPermReceiptStats, KInductionReceiptStats) {
    let bp = if flags.enable_barrier_perm {
        BarrierPermReceiptStats::enabled_empty()
    } else {
        BarrierPermReceiptStats::disabled()
    };
    let ki = if flags.enable_k_induction {
        KInductionReceiptStats::enabled_empty()
    } else {
        KInductionReceiptStats::disabled()
    };
    (bp, ki)
}

fn load_barrier_contract_checked(
    common: &ShaderSolverArgs,
    ir: &CoreSsaIr,
    source_hints: &[&Path],
    passes: &BTreeSet<String>,
) -> Result<(Option<BarrierContractSet>, Option<String>), String> {
    if let Some(ref p) = common.barrier_contract {
        if !common.enable_barrier_perm || !passes.contains("pass3") {
            return Err("--barrier-contract requires --enable-barrier-perm and Pass 3".into());
        }
        let txt = std::fs::read_to_string(p)
            .map_err(|e| format!("failed reading barrier contract {}: {e}", p.display()))?;
        let bc = parse_and_validate_barrier_contract_json(&txt)
            .map_err(|e| format!("barrier_contract.v1 schema error: {e}"))?;
        let hash = bc
            .canonical_sha256()
            .map_err(|e| format!("barrier contract hash error: {e}"))?;
        return Ok((Some(bc), Some(hash)));
    }
    if common.enable_barrier_perm {
        let mut candidates: BTreeSet<PathBuf> = BTreeSet::new();
        for &hint in source_hints {
            if hint.is_file() {
                candidates.insert(hint.to_path_buf());
            }
        }
        for prov in &ir.provenance_table {
            if !prov.file.is_empty() {
                let p = PathBuf::from(&prov.file);
                if p.is_file() {
                    candidates.insert(p);
                }
            }
        }
        let mut found = None;
        for p in candidates {
            {
                let Ok(bytes) = std::fs::read(&p) else {
                    return Err(format!("cannot read shader source {}", p.display()));
                };
                let Ok(src) = std::str::from_utf8(&bytes) else {
                    if bytes.windows(3).any(|w| w == b"//@") {
                        return Err(format!("annotated source {} must be UTF-8", p.display()));
                    }
                    continue;
                };
                if src.contains("//@") && src.contains("barrier_") {
                    let resolved = p.canonicalize().map_err(|e| e.to_string())?;
                    let fname = ir
                        .provenance_table
                        .iter()
                        .find(|loc| {
                            std::path::Path::new(&loc.file)
                                .canonicalize()
                                .is_ok_and(|v| v == resolved)
                        })
                        .map(|loc| loc.file.clone())
                        .unwrap_or_else(|| p.display().to_string());
                    let extracted = extract_barrier_contract_from_shader_comments(
                        &ir.unit_id,
                        Some(&ir.execution_model.entry_point),
                        &fname,
                        src,
                    )
                    .map_err(|e| format!("//@ barrier_* annotation error in {fname}: {e}"))?;
                    if let Some(mut bc) = extracted {
                        if found.is_some() {
                            return Err(
                                "multiple annotated sources apply to this entry point".into()
                            );
                        }
                        bc.expected_ir_sha256 =
                            Some(ir.canonical_sha256().map_err(|e| e.to_string())?);
                        bc.expected_artifact_sha256 = Some(ir.producer.artifact_sha256.clone());
                        let hash = bc
                            .canonical_sha256()
                            .map_err(|e| format!("barrier contract hash error: {e}"))?;
                        // Bind the original source bytes as well as the parsed rules to the receipt.
                        found = Some((
                            Some(bc),
                            Some(sha256_hex(
                                format!("{hash}:{}", sha256_hex(&bytes)).as_bytes(),
                            )),
                        ));
                    }
                }
            }
        }
        if let Some(bound) = found {
            return Ok(bound);
        }
    }
    Ok((None, None))
}

fn parse_passes(raw: Option<&str>, has_compare: bool) -> Result<BTreeSet<String>, String> {
    let default = if has_compare {
        "pass1,pass4"
    } else {
        "pass1,pass2,pass3"
    };
    let s = raw.unwrap_or(default);
    let mut set = BTreeSet::new();
    for part in s.split(',') {
        let p = part.trim().to_ascii_lowercase();
        if p.is_empty() {
            continue;
        }
        if !matches!(p.as_str(), "pass1" | "pass2" | "pass3" | "pass4") {
            return Err(format!("unknown pass '{p}' (expected pass1..pass4)"));
        }
        set.insert(p);
    }
    if set.is_empty() {
        return Err("at least one pass is required".into());
    }
    Ok(set)
}

fn write_receipt(path: &Path, receipt: &impl serde::Serialize) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
    }
    let json = to_canonical_json_string(receipt).map_err(|e| format!("serialize receipt: {e}"))?;
    std::fs::write(path, json.as_bytes()).map_err(|e| format!("write receipt: {e}"))?;
    Ok(())
}

fn load_contract_checked(
    path: Option<&Path>,
) -> Result<(Option<DomainContract>, Option<String>), String> {
    let Some(p) = path else {
        return Ok((None, None));
    };
    let txt = std::fs::read_to_string(p)
        .map_err(|e| format!("failed reading contract {}: {e}", p.display()))?;
    let dc = parse_and_validate_domain_contract(&txt)
        .map_err(|e| format!("domain_contract.v1 schema error: {e}"))?;
    let hash = dc
        .canonical_sha256()
        .map_err(|e| format!("contract hash error: {e}"))?;
    Ok((Some(dc), Some(hash)))
}

fn cmd_verify_ir(
    ir_path: &Path,
    compare_ir_path: Option<&Path>,
    contracts_path: Option<&Path>,
    passes_str: Option<&str>,
    common: &ShaderSolverArgs,
) -> i32 {
    let passes = match parse_passes(passes_str, compare_ir_path.is_some()) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("Schema/CLI error: {msg}");
            return 3;
        }
    };

    let ir_txt = match std::fs::read_to_string(ir_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Failed reading IR {}: {e}", ir_path.display());
            return 3;
        }
    };
    let ir = match parse_and_validate_core_ir(&ir_txt) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("core_ssa_ir.v1 schema/SSA error: {e}");
            return 3;
        }
    };
    let ir_sha = ir.canonical_sha256().unwrap_or_default();

    let (compare_ir, compare_sha) = if let Some(cp) = compare_ir_path {
        let txt = match std::fs::read_to_string(cp) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("Failed reading compare IR {}: {e}", cp.display());
                return 3;
            }
        };
        match parse_and_validate_core_ir(&txt) {
            Ok(c) => {
                let h = c.canonical_sha256().unwrap_or_default();
                (Some(c), Some(h))
            }
            Err(e) => {
                eprintln!("compare core_ssa_ir.v1 schema/SSA error: {e}");
                return 3;
            }
        }
    } else {
        (None, None)
    };

    let (contract, contract_sha) = match load_contract_checked(contracts_path) {
        Ok(pair) => pair,
        Err(msg) => {
            eprintln!("{msg}");
            return 3;
        }
    };

    let (barrier_contract, barrier_contract_sha) =
        match load_barrier_contract_checked(common, &ir, &[], &passes) {
            Ok(pair) => pair,
            Err(msg) => {
                eprintln!("{msg}");
                return 3;
            }
        };

    let profile_loaded = match common.resolve_profile() {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("Schema/CLI error: {msg}");
            return 3;
        }
    };
    let disp = SolverDispatcher::discover(
        common.to_solver_config(profile_loaded.as_ref().map(|(p, _)| p)),
    );
    let flags = common.engine_flags(profile_loaded.as_ref().map(|(p, _)| p), contract.as_ref());
    let (mut sep_stats, mut sym_stats) = init_heap_symmetry_stats(flags);
    let (mut bp_stats, mut kind_stats) = init_barrier_induction_stats(flags);
    let mut obligations = match pipeline::core_checks(
        common,
        &ir,
        compare_ir
            .as_ref()
            .and_then(|i| common.pipeline_requirements(i)),
        &disp,
    ) {
        Ok(obs) => obs,
        Err(code) => return code,
    };

    if passes.contains("pass1") {
        match run_pass1_core_ir_with_contract(&ir, contract.as_ref(), &disp) {
            Ok((obs, _)) => {
                obligations.extend(obs);
            }
            Err(e) => {
                eprintln!("Pass 1 error: {e}");
                return 2;
            }
        }
    }

    if passes.contains("pass2") {
        match run_pass2_core_ir_with_options(&ir, contract.as_ref(), &disp, flags) {
            Ok((obs, sep_s, sym_s, kind_s)) => {
                sep_stats.merge_from(&sep_s);
                sym_stats.merge_from(&sym_s);
                kind_stats.merge_from(&kind_s);
                obligations.extend(obs);
            }
            Err(e) => {
                eprintln!("Pass 2 error: {e}");
                return 2;
            }
        }
    }

    if passes.contains("pass3") {
        match run_pass3_core_ir_with_options(
            &ir,
            contract.as_ref(),
            barrier_contract.as_ref(),
            &disp,
            flags,
        ) {
            Ok(out) => {
                sep_stats.merge_from(&out.sep_heap_stats);
                sym_stats.merge_from(&out.symmetry_stats);
                bp_stats.merge_from(&out.barrier_perm_stats);
                kind_stats.merge_from(&out.k_induction_stats);
                obligations.extend(out.obligations);
            }
            Err(e) => {
                eprintln!("Pass 3 error: {e}");
                return 2;
            }
        }
    }

    if passes.contains("pass4") {
        let Some(ref new_ir) = compare_ir else {
            eprintln!("Schema/CLI error: pass4 requires --compare-ir");
            return 3;
        };
        match run_pass4_core_ir_with_flags(&ir, new_ir, contract.as_ref(), &disp, flags) {
            Ok((obs, _, _, sep_s)) => {
                sep_stats.merge_from(&sep_s);
                obligations.extend(obs);
            }
            Err(e) => {
                eprintln!("Pass 4 error: {e}");
                return 2;
            }
        }
    }

    let mut extra_artifacts = common.engine_artifacts.clone();
    if let Some((ref prof, ref psha)) = profile_loaded {
        extra_artifacts.insert("profile_name".into(), prof.profile_name.clone());
        extra_artifacts.insert("profile_sha256".into(), psha.clone());
    }
    if let Some(bc_sha) = barrier_contract_sha {
        extra_artifacts.insert("barrier_contract_sha256".into(), bc_sha);
    }
    let receipt = EvidenceReceipt::new(
        ir.unit_id.clone(),
        ReceiptInputs {
            ir_sha256: ir_sha,
            compare_ir_sha256: compare_sha,
            contract_sha256: contract_sha,
            vacuity_checked: false,
            vacuity_sat: None,
            extra_artifacts,
        },
        "core_ssa_ir",
        obligations,
        common.deterministic,
    )
    .with_heap_symmetry_telemetry(flags, disp.solve_calls(), sep_stats, sym_stats)
    .with_barrier_induction_telemetry(bp_stats, kind_stats);

    if let Err(msg) = write_receipt(&common.receipt_out, &receipt) {
        eprintln!("{msg}");
        return 2;
    }
    receipt.verdict().exit_code()
}

#[allow(clippy::too_many_arguments)]
fn cmd_verify_spirv(
    spv_path: &Path,
    preopt_spv_path: Option<&Path>,
    sourcemap_path: Option<&Path>,
    macro_map_path: Option<&Path>,
    compare_spv_path: Option<&Path>,
    compare_sourcemap_path: Option<&Path>,
    compare_macro_map_path: Option<&Path>,
    entry_name: Option<&str>,
    fp_mode_override: Option<FpModeKind>,
    contracts_path: Option<&Path>,
    passes_str: Option<&str>,
    dump_ir_out: Option<&Path>,
    common: &ShaderSolverArgs,
    wgsl: bool,
    comparison: &wgsl::Comparison,
) -> i32 {
    let passes = match parse_passes(passes_str, compare_spv_path.is_some()) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("Schema/CLI error: {msg}");
            return 3;
        }
    };
    let (mut contract, contract_sha) = match load_contract_checked(contracts_path) {
        Ok(pair) => pair,
        Err(msg) => {
            eprintln!("{msg}");
            return 3;
        }
    };

    if wgsl {
        let receipt = batch_path_key(&common.receipt_out);
        let dump = dump_ir_out.map(batch_path_key);
        if dump.as_ref() == Some(&receipt)
            || [Some(spv_path), compare_spv_path, contracts_path]
                .into_iter()
                .flatten()
                .map(batch_path_key)
                .any(|k| k == receipt || dump.as_ref() == Some(&k))
        {
            eprintln!("WGSL output paths conflict with inputs or each other");
            return 3;
        }
    }
    let mut extra_artifacts = common.engine_artifacts.clone();
    let naga_input = wgsl || extra_artifacts.contains_key("naga_source");
    if compare_spv_path.is_some() {
        comparison.apply(
            naga_input
                && (contract.is_none() || extra_artifacts.contains_key("engine_default_contract")),
            &mut contract,
            &mut extra_artifacts,
        );
    }
    let view = match wgsl::load(spv_path, wgsl, entry_name, "", common, &mut extra_artifacts) {
        Ok(v) => v,
        Err(code) => return code,
    };
    let resolver = match SourceMapResolver::from_files(sourcemap_path, macro_map_path, &view.sha256)
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SourceMap error: {e}");
            return 3;
        }
    };
    let stem = spv_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("spirv_unit");
    let unit_id = match entry_name {
        Some(en) => format!("{stem}::{en}"),
        None => stem.to_string(),
    };
    let ir = match lower_spirv_to_core_ir(
        &view,
        &resolver,
        &SpirvLowerOptions {
            unit_id: unit_id.clone(),
            entry_name: entry_name.map(String::from),
            fp_mode_override,
        },
    ) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("SPIR-V lower error: {e}");
            return 2;
        }
    };
    if let Some(out_ir) = dump_ir_out {
        if let Some(parent) = out_ir.parent().filter(|p| !p.as_os_str().is_empty()) {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("create IR directory: {e}");
                return 2;
            }
        }
        if let Err(e) = to_canonical_json_string(&ir)
            .map_err(|e| e.to_string())
            .and_then(|js| std::fs::write(out_ir, js).map_err(|e| e.to_string()))
        {
            eprintln!("write IR: {e}");
            return 2;
        }
    }
    let ir_sha = ir.canonical_sha256().unwrap_or_default();
    extra_artifacts.insert("spv_sha256".to_string(), view.sha256.clone());
    if let Some(po) = preopt_spv_path {
        if let Ok(h) = sha256_file(po) {
            extra_artifacts.insert("preopt_spv_sha256".to_string(), h);
        }
    }

    let mut bindings = view.uniform_bindings();
    let (compare_ir, compare_sha) = if let Some(cspv) = compare_spv_path {
        let cview = match wgsl::load(
            cspv,
            wgsl,
            entry_name,
            "compare_",
            common,
            &mut extra_artifacts,
        ) {
            Ok(v) => v,
            Err(code) => return code,
        };
        if bindings != cview.uniform_bindings() {
            bindings.clear();
        }
        extra_artifacts.insert("compare_spv_sha256".to_string(), cview.sha256.clone());
        let cres = match SourceMapResolver::from_files(
            compare_sourcemap_path,
            compare_macro_map_path,
            &cview.sha256,
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("compare SourceMap error: {e}");
                return 3;
            }
        };
        match lower_spirv_to_core_ir(
            &cview,
            &cres,
            &SpirvLowerOptions {
                unit_id: unit_id.clone(),
                entry_name: entry_name.map(String::from),
                fp_mode_override,
            },
        ) {
            Ok(ci) => {
                let h = ci.canonical_sha256().unwrap_or_default();
                (Some(ci), Some(h))
            }
            Err(e) => {
                eprintln!("compare SPIR-V lower error: {e}");
                return 2;
            }
        }
    } else {
        (None, None)
    };

    if compare_ir
        .as_ref()
        .is_some_and(|other| !comparison.check_bindings(&ir, other))
    {
        eprintln!("--cbv-mode equal-input requires matching uniform buffer layouts");
        return 3;
    }
    if wgsl {
        if let Some(dc) = &mut contract {
            for s in &mut dc.symbols {
                if s.binding_source.is_none() {
                    s.binding_source = bindings.get(&s.name).cloned();
                }
            }
            if let Ok(hash) = dc.canonical_sha256() {
                extra_artifacts.insert("effective_contract_sha256".into(), hash);
            }
        }
    }
    let (barrier_contract, barrier_contract_sha) =
        match load_barrier_contract_checked(common, &ir, &[], &passes) {
            Ok(pair) => pair,
            Err(msg) => {
                eprintln!("{msg}");
                return 3;
            }
        };

    let profile_loaded = match common.resolve_profile() {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("Schema/CLI error: {msg}");
            return 3;
        }
    };
    let disp = SolverDispatcher::discover(
        common.to_solver_config(profile_loaded.as_ref().map(|(p, _)| p)),
    );
    let mut flags = common.engine_flags(profile_loaded.as_ref().map(|(p, _)| p), contract.as_ref());
    // Dynamic buffer destinations require byte-addressed heap equivalence.
    if naga_input && passes.contains("pass4") && ir.execution_model.stage == ShaderStage::Cs {
        flags.enable_sep_heap = true;
    }
    let (mut sep_stats, mut sym_stats) = init_heap_symmetry_stats(flags);
    let (mut bp_stats, mut kind_stats) = init_barrier_induction_stats(flags);
    let mut obligations = match pipeline::core_checks(
        common,
        &ir,
        compare_ir
            .as_ref()
            .and_then(|i| common.pipeline_requirements(i)),
        &disp,
    ) {
        Ok(obs) => obs,
        Err(code) => return code,
    };

    if passes.contains("pass1") {
        match run_pass1_core_ir_with_contract(&ir, contract.as_ref(), &disp) {
            Ok((obs, _)) => {
                obligations.extend(obs);
            }
            Err(e) => {
                eprintln!("Pass 1 error: {e}");
                return 2;
            }
        }
    }
    if passes.contains("pass2") {
        match run_pass2_core_ir_with_options(&ir, contract.as_ref(), &disp, flags) {
            Ok((obs, sep_s, sym_s, kind_s)) => {
                sep_stats.merge_from(&sep_s);
                sym_stats.merge_from(&sym_s);
                kind_stats.merge_from(&kind_s);
                obligations.extend(obs);
            }
            Err(e) => {
                eprintln!("Pass 2 error: {e}");
                return 2;
            }
        }
    }
    if passes.contains("pass3") {
        match run_pass3_core_ir_with_options(
            &ir,
            contract.as_ref(),
            barrier_contract.as_ref(),
            &disp,
            flags,
        ) {
            Ok(out) => {
                sep_stats.merge_from(&out.sep_heap_stats);
                sym_stats.merge_from(&out.symmetry_stats);
                bp_stats.merge_from(&out.barrier_perm_stats);
                kind_stats.merge_from(&out.k_induction_stats);
                obligations.extend(out.obligations);
            }
            Err(e) => {
                eprintln!("Pass 3 error: {e}");
                return 2;
            }
        }
    }
    if passes.contains("pass4") {
        let Some(ref new_ir) = compare_ir else {
            eprintln!("Schema/CLI error: pass4 requires a comparison input");
            return 3;
        };
        match run_pass4_core_ir_with_flags(&ir, new_ir, contract.as_ref(), &disp, flags) {
            Ok((obs, _, _, sep_s)) => {
                sep_stats.merge_from(&sep_s);
                obligations.extend(obs);
            }
            Err(e) => {
                eprintln!("Pass 4 error: {e}");
                return 2;
            }
        }
    }

    if let Some((ref prof, ref psha)) = profile_loaded {
        extra_artifacts.insert("profile_name".into(), prof.profile_name.clone());
        extra_artifacts.insert("profile_sha256".into(), psha.clone());
    }
    if let Some(bc_sha) = barrier_contract_sha {
        extra_artifacts.insert("barrier_contract_sha256".into(), bc_sha);
    }
    let receipt = EvidenceReceipt::new(
        unit_id,
        ReceiptInputs {
            ir_sha256: ir_sha,
            compare_ir_sha256: compare_sha,
            contract_sha256: contract_sha,
            vacuity_checked: false,
            vacuity_sat: None,
            extra_artifacts,
        },
        "final_target",
        obligations,
        common.deterministic,
    )
    .with_heap_symmetry_telemetry(flags, disp.solve_calls(), sep_stats, sym_stats)
    .with_barrier_induction_telemetry(bp_stats, kind_stats);
    if let Err(msg) = write_receipt(&common.receipt_out, &receipt) {
        eprintln!("{msg}");
        return 2;
    }
    if wgsl {
        println!("{}", receipt.verdict().as_str());
        for ob in receipt
            .obligations()
            .iter()
            .filter(|ob| ob.verdict() == Verdict::Violation)
        {
            for p in ob.provenance.iter().filter(|p| !p.mapping_missing) {
                println!("{} {}:{}:{}", ob.check_id, p.file, p.line, p.col);
            }
        }
    }
    receipt.verdict().exit_code()
}

fn parse_cbv_space(input: &str) -> Result<(u32, u32), String> {
    let invalid = || "expected FROM=TO with two unsigned decimal u32 spaces".to_owned();
    let space = |s: &str| {
        if !s.bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid());
        }
        s.parse::<u32>().map_err(|_| invalid())
    };
    let (from, to) = input.split_once('=').ok_or_else(invalid)?;
    Ok((space(from)?, space(to)?))
}

#[allow(clippy::too_many_arguments)]
fn cmd_verify_dxil(
    dxil_path: &Path,
    export: Option<&str>,
    compare_dxil_path: Option<&Path>,
    contracts_path: Option<&Path>,
    cbv_bindings_path: Option<&Path>,
    cbv_mode: CbvBindingMode,
    min_precision_as_fp16: bool,
    comparison: Option<CliComparison>,
    epsilon: Option<f64>,
    math_justification: Option<String>,
    quantization: Option<String>,
    nan_rule: Option<String>,
    inf_rule: Option<String>,
    assert_output: Option<&DxilOutputAssertion>,
    remap_cbv_space: &[(u32, u32)],
    dxil_dll: Option<&Path>,
    passes_str: Option<&str>,
    dump_ir_out: Option<&Path>,
    common: &ShaderSolverArgs,
) -> i32 {
    let passes = match parse_passes(
        passes_str,
        compare_dxil_path.is_some() || assert_output.is_some(),
    ) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("Schema/CLI error: {msg}");
            return 3;
        }
    };
    if passes.contains("pass4") && compare_dxil_path.is_none() && assert_output.is_none() {
        eprintln!("DXIL pass4 requires --compare-dxil or --assert-output");
        return 3;
    }
    if assert_output.is_some() && !passes.contains("pass4") {
        eprintln!("--assert-output requires pass4");
        return 3;
    }
    let (mut contract, contract_sha) = match load_contract_checked(contracts_path) {
        Ok(pair) => pair,
        Err(msg) => {
            eprintln!("{msg}");
            return 3;
        }
    };

    // Resolve ComparisonSpec override from CLI flags (enforcing strict_epsilon math_justification!)
    let mut comp_spec = contract
        .as_ref()
        .map(|c| c.comparison_spec.clone())
        .unwrap_or_default();
    if let Some(cm) = comparison {
        comp_spec.mode = match cm {
            CliComparison::BitExact => ComparisonMode::BitExact,
            CliComparison::StrictEpsilon => ComparisonMode::StrictEpsilon,
            CliComparison::QuantizedCode => ComparisonMode::QuantizedCode,
        };
    }
    if let Some(e) = epsilon {
        comp_spec.epsilon = Some(e);
    }
    if let Some(j) = math_justification {
        comp_spec.math_justification = Some(j);
    }
    if let Some(q) = quantization {
        comp_spec.quantization = Some(q);
    }
    if let Some(nr) = nan_rule {
        if !matches!(nr.as_str(), "disallow_nan" | "canonical_equal") {
            eprintln!("Schema/CLI error: --nan-rule must be 'disallow_nan' or 'canonical_equal'");
            return 3;
        }
        comp_spec.nan_rule = nr;
    }
    if let Some(ir_rule) = inf_rule {
        if !matches!(ir_rule.as_str(), "disallow_inf" | "exact_sign") {
            eprintln!("Schema/CLI error: --inf-rule must be 'disallow_inf' or 'exact_sign'");
            return 3;
        }
        comp_spec.inf_rule = ir_rule;
    }
    if let Some(dc) = &mut contract {
        dc.comparison_spec = comp_spec.clone();
        if let Err(e) = validate_domain_contract(dc) {
            eprintln!("domain_contract.v1 validation error: {e}");
            return 3;
        }
    } else if let Err(e) = validate_comparison_spec(&comp_spec) {
        eprintln!("comparison spec: {e}");
        return 3;
    }

    let mut cbv_bindings: Option<CbvBindingSpec> = if let Some(bp) = cbv_bindings_path {
        let txt = match std::fs::read_to_string(bp) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("Failed reading cbv bindings {}: {e}", bp.display());
                return 3;
            }
        };
        match serde_json::from_str(&txt) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("CBV bindings JSON error: {e}");
                return 3;
            }
        }
    } else {
        None
    };

    for &(from, to) in remap_cbv_space {
        let bindings = cbv_bindings.get_or_insert_with(CbvBindingSpec::default);
        if bindings.remap_rhs_cbv_spaces.insert(from, to).is_some() {
            eprintln!("Duplicate CBV source space {from}");
            return 3;
        }
    }
    if let Some(bindings) = &cbv_bindings {
        let spaces = &bindings.remap_rhs_cbv_spaces;
        if !spaces.is_empty() && (compare_dxil_path.is_none() || !passes.contains("pass4")) {
            eprintln!("CBV remapping requires --compare-dxil and pass4");
            return 3;
        }
        if spaces.values().collect::<BTreeSet<_>>().len() != spaces.len() {
            eprintln!("Duplicate CBV target space");
            return 3;
        }
    }

    let reflected = cbv_mode == CbvBindingMode::Reflected;
    let mut alignment = if reflected {
        let Some(mapping) = common
            .engine_artifacts
            .get("reflected_cbv")
            .and_then(|text| serde_json::from_str::<sv_engines::ue::Alignment>(text).ok())
            .filter(|_| cbv_bindings.is_none() && compare_dxil_path.is_some())
        else {
            eprintln!(
                "--cbv-mode reflected requires a UE engine comparison without manual bindings"
            );
            return 3;
        };
        Some(sv_passes::pass4_equiv::ReflectedInputs {
            candidates: mapping.matched,
            ..Default::default()
        })
    } else {
        None
    };
    let mut old_mod = match DxilModule::from_file(dxil_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("DXIL parse error {}: {e}", dxil_path.display());
            return 2;
        }
    };
    if let Some(f) = export.and_then(|name| old_mod.ray_export(name)) {
        old_mod.entry_name = f.function.clone();
    }
    if export.is_some() && old_mod.shader_stage != ShaderStage::Lib {
        eprintln!("--export requires lib_6_3 through lib_6_9");
        return 3;
    }
    let unit_id = dxil_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("dxil_unit")
        .to_string();
    let lines = match sv_engines::ue::LineTable::load(
        &mut old_mod,
        common.engine_artifacts.get("engine_sourcemap"),
    ) {
        Ok(table) => table,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let mut ir = match lower_dxil_to_core_ir(
        &old_mod,
        &DxilLowerOptions {
            unit_id: unit_id.clone(),
            min_precision_as_fp16,
            fp_mode: FpModeKind::StrictIeee,
        },
    ) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("DXIL lower error: {e}");
            return 2;
        }
    };
    if let Some(table) = lines {
        table.remap(&mut ir);
    }
    let (barrier_contract, barrier_contract_sha) =
        match load_barrier_contract_checked(common, &ir, &[dxil_path], &passes) {
            Ok(pair) => pair,
            Err(msg) => {
                eprintln!("{msg}");
                return 3;
            }
        };
    if let Some(out_ir) = dump_ir_out {
        let json = match to_canonical_json_string(&ir) {
            Ok(json) => json,
            Err(e) => {
                eprintln!("Cannot serialize DXIL IR: {e}");
                return 2;
            }
        };
        if let Err(e) = std::fs::write(out_ir, json) {
            eprintln!("Cannot write DXIL IR {}: {e}", out_ir.display());
            return 2;
        }
    }
    let ir_sha = match ir.canonical_sha256() {
        Ok(hash) => hash,
        Err(e) => {
            eprintln!("Cannot hash DXIL IR: {e}");
            return 2;
        }
    };
    let mut extra_artifacts = common.engine_artifacts.clone();
    extra_artifacts.insert(
        "dxil_sha256".to_string(),
        old_mod.container.container_sha256.clone(),
    );

    extra_artifacts.insert(
        "comparison_sha256".into(),
        match sha256_canonical_json(&comp_spec) {
            Ok(hash) => hash,
            Err(e) => {
                eprintln!("Cannot hash validated comparison: {e}");
                return 3;
            }
        },
    );
    extra_artifacts.insert("cbv_mode".into(), format!("{cbv_mode:?}"));
    if ir
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .any(|i| matches!(i.op, IrOp::WaveOp { .. }))
    {
        extra_artifacts.insert("wave_widths".into(), "32,64".into());
        extra_artifacts.insert(
            "wave_scope".into(),
            "non-helper participants, acyclic lane replay with discard".into(),
        );
    }
    let bounds = sv_passes::k_induction::finite_bounds(&ir);
    if !bounds.is_empty() {
        extra_artifacts.insert(
            "finite_loop_bounds".into(),
            serde_json::json!(bounds).to_string(),
        );
    }
    extra_artifacts.insert(
        "min_precision_as_fp16".into(),
        min_precision_as_fp16.to_string(),
    );
    if let Some(assertion) = assert_output {
        extra_artifacts.insert("assert_output".into(), assertion.expression().to_owned());
    }
    if let Some(bind) = &cbv_bindings {
        if !bind.remap_rhs_cbv_spaces.is_empty() {
            let mapping = bind
                .remap_rhs_cbv_spaces
                .iter()
                .map(|(from, to)| format!("{from}={to}"))
                .collect::<Vec<_>>()
                .join(",");
            extra_artifacts.insert("remap_rhs_cbv_spaces".into(), mapping);
        }
        extra_artifacts.insert(
            "cbv_bindings_sha256".into(),
            match sha256_canonical_json(bind) {
                Ok(hash) => hash,
                Err(e) => {
                    eprintln!("Cannot hash parsed CBV bindings: {e}");
                    return 3;
                }
            },
        );
    }
    let (new_mod, compare_sha) = if let Some(cdx) = compare_dxil_path {
        let mut m = match DxilModule::from_file(cdx) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("compare DXIL parse error: {e}");
                return 2;
            }
        };
        if let Some(f) = export.and_then(|name| m.ray_export(name)) {
            m.entry_name = f.function.clone();
        }
        extra_artifacts.insert(
            "compare_dxil_sha256".to_string(),
            m.container.container_sha256.clone(),
        );
        let lines = match sv_engines::ue::LineTable::load(
            &mut m,
            common.engine_artifacts.get("compare_engine_sourcemap"),
        ) {
            Ok(table) => table,
            Err(e) => {
                eprintln!("{e}");
                return 2;
            }
        };
        let mut lowered = match lower_dxil_to_core_ir(
            &m,
            &DxilLowerOptions {
                unit_id: unit_id.clone(),
                min_precision_as_fp16,
                fp_mode: FpModeKind::StrictIeee,
            },
        ) {
            Ok(ir) => ir,
            Err(e) => {
                eprintln!("Compare DXIL lower error: {e}");
                return 2;
            }
        };
        if let Some(table) = lines {
            table.remap(&mut lowered);
        }
        let hash = match lowered.canonical_sha256() {
            Ok(hash) => hash,
            Err(e) => {
                eprintln!("Cannot hash validated comparison IR: {e}");
                return 3;
            }
        };
        (Some((m, lowered)), Some(hash))
    } else {
        (None, None)
    };

    let profile_loaded = match common.resolve_profile() {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("Schema/CLI error: {msg}");
            return 3;
        }
    };
    let disp = SolverDispatcher::discover(
        common.to_solver_config(profile_loaded.as_ref().map(|(p, _)| p)),
    );
    let flags = common.engine_flags(profile_loaded.as_ref().map(|(p, _)| p), contract.as_ref());
    let (mut sep_stats, mut sym_stats) = init_heap_symmetry_stats(flags);
    let (mut bp_stats, mut kind_stats) = init_barrier_induction_stats(flags);
    let mut obligations = Vec::new();

    for (prefix, module) in
        std::iter::once(("", &old_mod)).chain(new_mod.as_ref().map(|(m, _)| ("compare_", m)))
    {
        let requirements = module.host_requirements(contract.as_ref());
        if let Some(inputs) = &common.pipeline_contracts {
            let reqs = ShaderCapabilityRequirements::from_dxil(module);
            match inputs.check(Some(&reqs), &unit_id, &disp) {
                Ok(obs) => obligations.extend(obs),
                Err(code) => return code,
            }
        }
        if requirements["required_sections"]
            .as_array()
            .is_some_and(|v| !v.is_empty())
        {
            extra_artifacts.insert(
                format!("{prefix}host_requirements"),
                requirements.to_string(),
            );
        }
    }
    let frontier = old_mod.shader_stage.is_frontier()
        || new_mod
            .as_ref()
            .is_some_and(|(m, _)| m.shader_stage.is_frontier());
    let mut validation = Vec::new();
    if frontier {
        if let Some(meta) = &old_mod.frontier {
            extra_artifacts.insert("dxil_frontier".into(), serde_json::json!({
                "shader_model": old_mod.shader_model, "numthreads": old_mod.numthreads,
                "max_vertex_count": meta.max_vertex_count, "max_primitive_count": meta.max_primitive_count,
                "topology": meta.topology, "psg1": old_mod.container.primitive_signature.len(),
                "exports": meta.exports, "work_graph_nodes": meta.work_graph_nodes,
                "selected_export": export.and_then(|name| old_mod.ray_export(name))
            }).to_string());
        }
        if assert_output.is_some() || !remap_cbv_space.is_empty() || cbv_bindings_path.is_some() {
            eprintln!("Frontier stages require the native output ABI");
            return 3;
        }
        if let Some(name) = export {
            extra_artifacts.insert("dxr_export".into(), name.into());
        }
    }
    if frontier || passes.contains("pass1") {
        let profile = profile_loaded.as_ref().map(|(p, _)| p);
        let resolve = |key: &str| {
            ResolvedToolchain::resolve(
                profile,
                &ToolOverrides {
                    dxil_dll: dxil_dll
                        .map(Path::to_owned)
                        .or_else(|| common.engine_artifacts.get(key).map(PathBuf::from)),
                    python_bin: common.python_bin.clone(),
                    ..Default::default()
                },
            )
        };
        let tools = resolve("dxil_dll");
        let timeout = profile.and_then(|p| p.solver_budgets.dxil_validator_timeout_ms);
        match run_pass1_dxil_with_tools(&old_mod, Some(dxil_path), &tools, timeout, &unit_id, &disp)
        {
            Ok((obs, val_rec)) => {
                if let Some(vr) = val_rec {
                    validation.push(vr.clone());
                    if let Some(hash) = vr.validated_input_sha256 {
                        extra_artifacts.insert("validated_input_sha256".into(), hash);
                    }
                    extra_artifacts.insert("dxil_dll_sha256".to_string(), vr.dll_sha256);
                    extra_artifacts
                        .insert("dxil_validator_status".to_string(), vr.validator_status);
                    extra_artifacts.insert("dxil_validator_version".into(), vr.validator_version);
                }

                obligations.extend(obs);
            }
            Err(e) => {
                eprintln!("Pass 1 DXIL error: {e}");
                return 2;
            }
        }
        if let (Some((nm, _)), Some(cdx)) = (&new_mod, compare_dxil_path) {
            let tools = resolve("compare_dxil_dll");
            match run_pass1_dxil_with_tools(nm, Some(cdx), &tools, timeout, &unit_id, &disp) {
                Ok((obs, Some(v))) => {
                    validation.push(v.clone());
                    extra_artifacts
                        .insert("compare_dxil_validator_status".into(), v.validator_status);
                    extra_artifacts.insert("compare_dxil_dll_sha256".into(), v.dll_sha256);
                    extra_artifacts
                        .insert("compare_dxil_validator_version".into(), v.validator_version);
                    obligations.extend(obs);
                }
                Ok(_) => {
                    eprintln!("Compare DXIL validation unavailable");
                    return 2;
                }
                Err(e) => {
                    eprintln!("Compare DXIL validation failed: {e}");
                    return 2;
                }
            }
        }
    }

    // Retain the completed external validation if the parent has to terminate
    // the worker during a later SMT obligation. This file is not a verdict.
    if common.engine_artifacts.contains_key("engine")
        && extra_artifacts.contains_key("dxil_validator_status")
    {
        if let Ok(bytes) = serde_json::to_vec(&extra_artifacts) {
            if let Err(e) =
                std::fs::write(common.receipt_out.with_file_name("validation.json"), bytes)
            {
                eprintln!("DXIL validation checkpoint: {e}");
                return 2;
            }
        }
    }

    if frontier {
        let compare = new_mod.as_ref().map(|(m, _)| m);
        let profile = profile_loaded.as_ref().map(|(p, _)| p);
        let result = if compare.is_none() && passes.len() == 1 && passes.contains("pass1") {
            frontier::run_frontier_pass1(
                &old_mod,
                export,
                contract.as_ref(),
                &unit_id,
                &disp,
                &validation,
                profile,
            )
        } else {
            frontier::run_frontier(
                &old_mod,
                compare,
                export,
                contract.as_ref(),
                &unit_id,
                &disp,
                &validation,
                profile,
            )
        };
        match result {
            Ok(obs) => obligations.extend(obs),
            Err(e) => {
                eprintln!("Frontier verification failed: {e}");
                return 2;
            }
        }
    } else if passes.contains("pass2") {
        match run_pass2_core_ir_with_options(&ir, contract.as_ref(), &disp, flags) {
            Ok((obs, sep_s, sym_s, kind_s)) => {
                sep_stats.merge_from(&sep_s);
                sym_stats.merge_from(&sym_s);
                kind_stats.merge_from(&kind_s);
                obligations.extend(obs);
            }
            Err(e) => {
                eprintln!("DXIL Pass 2 error: {e}");
                return 2;
            }
        }
    }

    if !frontier && passes.contains("pass3") {
        match run_pass3_core_ir_with_options(
            &ir,
            contract.as_ref(),
            barrier_contract.as_ref(),
            &disp,
            flags,
        ) {
            Ok(out) => {
                sep_stats.merge_from(&out.sep_heap_stats);
                sym_stats.merge_from(&out.symmetry_stats);
                bp_stats.merge_from(&out.barrier_perm_stats);
                kind_stats.merge_from(&out.k_induction_stats);
                obligations.extend(out.obligations);
            }
            Err(e) => {
                eprintln!("DXIL Pass 3 error: {e}");
                return 2;
            }
        }
    }

    if !frontier && passes.contains("pass4") {
        if let Some(assertion) = assert_output {
            let Some(ref dc) = contract else {
                eprintln!("Schema/CLI error: --assert-output requires --contracts");
                return 3;
            };
            match run_dxil_output_assertion_with_flags(
                &old_mod,
                assertion,
                dc,
                &unit_id,
                min_precision_as_fp16,
                &disp,
                flags,
            ) {
                Ok((obs, _, _, sep_s)) => {
                    sep_stats.merge_from(&sep_s);
                    obligations.extend(obs);
                }
                Err(e) => {
                    eprintln!("DXIL output assertion error: {e}");
                    return if matches!(e, PassError::Config(_)) {
                        3
                    } else {
                        2
                    };
                }
            }
        } else if let Some((nm, new_ir)) = &new_mod {
            let opts = DxilEquivOptions {
                unit_id: unit_id.clone(),
                min_precision_as_fp16,
                cbv_mode,
                cbv_bindings,
                comparison: comp_spec,
                engine_flags: flags,
            };
            // The specialized kernels assume a raw t0/u0 ABI or four full
            // render targets. General engine dumps also contain ordinary VS,
            // single-target PS and compute shaders with other resource layouts.
            let is_mrt = |m: &DxilModule| {
                m.shader_stage == ShaderStage::Ps
                    && m.entry_output_sig.len() == 4
                    && m.entry_output_sig.values().all(|sig| {
                        sig.cols == 4 && sig.semantic_name.eq_ignore_ascii_case("SV_Target")
                    })
            };
            let raw_contract = contract.as_ref().is_some_and(|c| {
                c.symbols.iter().any(|s| {
                    s.binding_source
                        .as_deref()
                        .is_some_and(|b| b.starts_with("raw_srv_t0_byte_"))
                })
            });
            let generic = ir.uses_descriptor_heap()
                || new_ir.uses_descriptor_heap()
                || reflected
                || (opts.cbv_mode == CbvBindingMode::Raw
                    && opts.cbv_bindings.is_none()
                    && common.engine_artifacts.contains_key("compare_engine_root")
                    && common.engine_artifacts.get("compare_engine_root")
                        != common.engine_artifacts.get("engine_root"))
                || common.engine_artifacts.contains_key("engine")
                    && !(is_mrt(&old_mod) && is_mrt(nm))
                    && !(old_mod.shader_stage == ShaderStage::Cs && raw_contract);
            let res = if (ir.uses_descriptor_heap()
                || new_ir.uses_descriptor_heap()
                || common.engine_artifacts.contains_key("engine"))
                && (old_mod.entry_input_sig != nm.entry_input_sig
                    || old_mod.entry_output_sig != nm.entry_output_sig)
            {
                Ok((
                    vec![ObligationEvidence {
                        pass_id: "pass4".into(),
                        check_id: "pass4.equiv.alignment".into(),
                        solver: "structural_static".into(),
                        solver_version: "DXIL".into(),
                        execution_mode: "static_check".into(),
                        logic: "N/A".into(),
                        query_sha256: None,
                        elapsed_ms: 0,
                        counterexample: None,
                        provenance: vec![],
                        detail: Some(
                            "DXIL input or output signature changed; no safe lane alignment".into(),
                        ),
                    }
                    .unknown()],
                    false,
                    None,
                    SepHeapReceiptStats::disabled(),
                ))
            } else if generic {
                if opts.cbv_bindings.is_some()
                    || (!reflected && opts.cbv_mode != CbvBindingMode::Raw)
                {
                    eprintln!("Explicit CBV mapping requires a four-target DXIL comparison");
                    return 3;
                }
                let defaults = DomainContract {
                    disjoint_static_srv_uav: None,
                    raytracing: None,
                    resource_heap: None,
                    sampler_heap: None,
                    heap_mapping: vec![],
                    schema_version: DOMAIN_CONTRACT_SCHEMA_VERSION.into(),
                    contract_set_id: "engine_comparison".into(),
                    symbols: vec![],
                    contracts: vec![],
                    vacuity_guard: VacuityGuard::default(),
                    comparison_spec: opts.comparison.clone(),
                };
                sv_passes::pass4_equiv::run_pass4_with_alignment(
                    &ir,
                    new_ir,
                    Some(contract.as_ref().unwrap_or(&defaults)),
                    &disp,
                    flags,
                    alignment.as_mut(),
                )
            } else if old_mod.shader_stage == ShaderStage::Cs {
                let Some(ref dc) = contract else {
                    eprintln!("Schema/CLI error: cs_6_0 DXIL equivalence requires --contracts");
                    return 3;
                };
                run_dxil_cs_equivalence_with_stats(&old_mod, nm, dc, &opts, &disp)
            } else {
                run_dxil_ps_mrt_equivalence_with_stats(
                    &old_mod,
                    nm,
                    contract.as_ref(),
                    &opts,
                    &disp,
                )
            };
            if let Some(map) = &alignment {
                extra_artifacts.insert(
                    "symbolic_equations".into(),
                    serde_json::json!(map.symbolic_equations).to_string(),
                );
                extra_artifacts.insert(
                    "unused_reflected_pairs".into(),
                    (map.candidates.len() - map.symbolic_equations.len()).to_string(),
                );
            }
            match res {
                Ok((obs, _, _, sep_s)) => {
                    sep_stats.merge_from(&sep_s);
                    obligations.extend(obs);
                }
                Err(e) => {
                    eprintln!("DXIL Pass 4 error: {e}");
                    return if matches!(e, PassError::Config(_)) {
                        3
                    } else {
                        2
                    };
                }
            }
        }
    }

    if let Some((ref prof, ref psha)) = profile_loaded {
        extra_artifacts.insert("profile_name".into(), prof.profile_name.clone());
        extra_artifacts.insert("profile_sha256".into(), psha.clone());
    }
    if let Some(bc_sha) = barrier_contract_sha {
        extra_artifacts.insert("barrier_contract_sha256".into(), bc_sha);
    }
    let receipt = EvidenceReceipt::new(
        unit_id,
        ReceiptInputs {
            ir_sha256: ir_sha,
            compare_ir_sha256: compare_sha,
            contract_sha256: contract_sha,
            vacuity_checked: false,
            vacuity_sat: None,
            extra_artifacts,
        },
        "final_target",
        obligations,
        common.deterministic,
    )
    .with_heap_symmetry_telemetry(flags, disp.solve_calls(), sep_stats, sym_stats)
    .with_barrier_induction_telemetry(bp_stats, kind_stats);
    if let Err(msg) = write_receipt(&common.receipt_out, &receipt) {
        eprintln!("{msg}");
        return 2;
    }
    receipt.verdict().exit_code()
}

#[allow(clippy::too_many_arguments)]
fn cmd_verify_dxbc(
    dxbc_path: &Path,
    compare_dxbc_path: Option<&Path>,
    contracts_path: Option<&Path>,
    comparison: Option<CliComparison>,
    epsilon: Option<f64>,
    quantization: Option<&str>,
    passes_arg: Option<&str>,
    dump_ir_out: Option<&Path>,
    common: &ShaderSolverArgs,
) -> i32 {
    let passes = match parse_passes(passes_arg, compare_dxbc_path.is_some()) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("CLI error: {msg}");
            return 3;
        }
    };
    let unit_id = dxbc_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("dxbc_unit")
        .to_string();

    let (contract, contract_sha) = match load_contract_checked(contracts_path) {
        Ok(x) => x,
        Err(msg) => {
            eprintln!("{msg}");
            return 3;
        }
    };
    let mut comp_spec = contract
        .as_ref()
        .map(|c| c.comparison_spec.clone())
        .unwrap_or_default();
    if let Some(c) = comparison {
        comp_spec.mode = match c {
            CliComparison::BitExact => ComparisonMode::BitExact,
            CliComparison::StrictEpsilon => ComparisonMode::StrictEpsilon,
            CliComparison::QuantizedCode => ComparisonMode::QuantizedCode,
        };
    }
    if let Some(eps) = epsilon {
        comp_spec.epsilon = Some(eps);
        if comparison.is_none() {
            comp_spec.mode = ComparisonMode::StrictEpsilon;
        }
    }
    if let Some(q) = quantization {
        comp_spec.quantization = Some(q.to_string());
        if comparison.is_none() {
            comp_spec.mode = ComparisonMode::QuantizedCode;
        }
    }

    let old_mod = match DxbcModule::from_file(dxbc_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("DXBC parse error: {e}");
            return 2;
        }
    };
    let old_ir = match lower_dxbc_to_core_ir(&old_mod, &unit_id) {
        Ok(ir) => ir,
        Err(e) => {
            eprintln!("DXBC lower error: {e}");
            return 2;
        }
    };
    if let Some(dump_p) = dump_ir_out {
        if let Ok(js) = to_canonical_json_string(&old_ir) {
            let _ = std::fs::write(dump_p, js);
        }
    }
    let ir_sha = match old_ir.canonical_sha256() {
        Ok(h) => h,
        Err(e) => {
            eprintln!("Cannot hash DXBC Core IR: {e}");
            return 3;
        }
    };

    let mut extra_artifacts = common.engine_artifacts.clone();
    extra_artifacts.insert(
        "dxbc_sha256".into(),
        old_mod.container.container_sha256.clone(),
    );
    extra_artifacts.insert(
        "dxbc_token_sha256".into(),
        old_mod.bytecode.token_sha256.clone(),
    );
    extra_artifacts.insert("dxbc_profile".into(), old_mod.bytecode.shader_model.clone());

    let mut pipeline_compare = None;
    let (new_mod, compare_sha) = if let Some(cp) = compare_dxbc_path {
        let nm = match DxbcModule::from_file(cp) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("Compare DXBC parse error: {e}");
                return 2;
            }
        };
        extra_artifacts.insert(
            "compare_dxbc_sha256".into(),
            nm.container.container_sha256.clone(),
        );
        extra_artifacts.insert(
            "compare_dxbc_token_sha256".into(),
            nm.bytecode.token_sha256.clone(),
        );
        let h = match lower_dxbc_to_core_ir(&nm, &unit_id).and_then(|ir| {
            pipeline_compare = common.pipeline_requirements(&ir);
            ir.canonical_sha256()
                .map_err(|e| sv_dxbc_frontend::DxbcError::Lowering(e.to_string()))
        }) {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("Compare DXBC lower error: {e}");
                return 2;
            }
        };
        (Some(nm), h)
    } else {
        (None, None)
    };

    let profile_loaded = match common.resolve_profile() {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("Schema/CLI error: {msg}");
            return 3;
        }
    };
    let disp = SolverDispatcher::discover(
        common.to_solver_config(profile_loaded.as_ref().map(|(p, _)| p)),
    );
    let profile_ref = profile_loaded.as_ref().map(|(p, _)| p);
    let budgets = profile_ref.and_then(|p| p.register_budgets.clone());
    let flags = common.engine_flags(profile_ref, contract.as_ref());
    let (mut sep_stats, mut sym_stats) = init_heap_symmetry_stats(flags);
    let (bp_stats, kind_stats) = init_barrier_induction_stats(flags);
    let opts = DxbcPassOptions {
        unit_id: unit_id.clone(),
        comparison: comp_spec,
        budgets,
        engine_flags: flags,
    };

    let mut obligations = match pipeline::core_checks(common, &old_ir, pipeline_compare, &disp) {
        Ok(obs) => obs,
        Err(code) => return code,
    };
    let mut vac_checked = false;
    let mut vac_sat = None;

    if passes.contains("pass1") {
        match run_pass1_dxbc(&unit_id, &old_mod, profile_ref, contract.as_ref(), &disp) {
            Ok(obs) => obligations.extend(obs),
            Err(e) => {
                eprintln!("DXBC Pass 1 error: {e}");
                return 2;
            }
        }
        if let Some(ref nm) = new_mod {
            match run_pass1_dxbc(&unit_id, nm, profile_ref, contract.as_ref(), &disp) {
                Ok(obs) => obligations.extend(obs),
                Err(e) => {
                    eprintln!("Compare DXBC Pass 1 error: {e}");
                    return 2;
                }
            }
        }
    }

    if passes.contains("pass2") || passes.contains("pass3") {
        match run_dxbc_safety_with_stats(&old_mod, contract.as_ref(), &opts, &disp) {
            Ok((p2, p3, sep_s, sym_s)) => {
                sep_stats.merge_from(&sep_s);
                sym_stats.merge_from(&sym_s);
                if passes.contains("pass2") {
                    obligations.extend(p2);
                }
                if passes.contains("pass3") {
                    obligations.extend(p3);
                }
            }
            Err(e) => {
                eprintln!("DXBC Pass 2/3 error: {e}");
                return 2;
            }
        }
    }

    if passes.contains("pass4") {
        if let Some(ref nm) = new_mod {
            match run_pass4_dxbc_with_stats(&old_mod, nm, contract.as_ref(), &opts, &disp) {
                Ok((obs, vc, vs, sep_s)) => {
                    sep_stats.merge_from(&sep_s);
                    obligations.extend(obs);
                    vac_checked = vc;
                    vac_sat = vs;
                }
                Err(e) => {
                    eprintln!("DXBC Pass 4 error: {e}");
                    return 2;
                }
            }
        }
    }

    if let Some((ref prof, ref psha)) = profile_loaded {
        extra_artifacts.insert("profile_name".into(), prof.profile_name.clone());
        extra_artifacts.insert("profile_sha256".into(), psha.clone());
    }
    let receipt = EvidenceReceipt::new(
        unit_id,
        ReceiptInputs {
            ir_sha256: ir_sha,
            compare_ir_sha256: compare_sha,
            contract_sha256: contract_sha,
            vacuity_checked: vac_checked,
            vacuity_sat: vac_sat,
            extra_artifacts,
        },
        "final_target",
        obligations,
        common.deterministic,
    )
    .with_heap_symmetry_telemetry(flags, disp.solve_calls(), sep_stats, sym_stats)
    .with_barrier_induction_telemetry(bp_stats, kind_stats);
    if let Err(msg) = write_receipt(&common.receipt_out, &receipt) {
        eprintln!("{msg}");
        return 2;
    }
    receipt.verdict().exit_code()
}

fn parse_u32_triple(raw: &str) -> Result<[u32; 3], String> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        return Err(format!("expected 'x,y,z' triple, got '{raw}'"));
    }
    let x = parts[0]
        .parse::<u32>()
        .map_err(|_| format!("invalid u32 '{}'", parts[0]))?;
    let y = parts[1]
        .parse::<u32>()
        .map_err(|_| format!("invalid u32 '{}'", parts[1]))?;
    let z = parts[2]
        .parse::<u32>()
        .map_err(|_| format!("invalid u32 '{}'", parts[2]))?;
    if [x, y, z].contains(&0) {
        return Err(format!(
            "dispatch and local-size axes must be positive: {raw}"
        ));
    }
    Ok([x, y, z])
}

struct VerifyMslArgs<'a> {
    msl: &'a Path,
    compare_msl: Option<&'a Path>,
    metallib: Option<&'a Path>,
    compare_metallib: Option<&'a Path>,
    resmap: Option<&'a Path>,
    compare_resmap: Option<&'a Path>,
    os_target: &'a str,
    fast_math: Option<bool>,
    local_size: Option<&'a str>,
    dispatch_groups: Option<&'a str>,
    precision_contract: Option<&'a Path>,
    sample_footprints: Option<&'a Path>,
    contracts: Option<&'a Path>,
    comparison: Option<CliComparison>,
    epsilon: Option<f64>,
    quantization: Option<&'a str>,
    passes: Option<&'a str>,
    dump_ir_out: Option<&'a Path>,
    common: &'a ShaderSolverArgs,
}

fn cmd_verify_msl(args: VerifyMslArgs<'_>) -> i32 {
    let passes = match parse_passes(args.passes, args.compare_msl.is_some()) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("CLI error: {msg}");
            return 3;
        }
    };
    let unit_id = args
        .msl
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("msl_unit")
        .to_string();

    let local_size = match args.local_size {
        Some(s) => match parse_u32_triple(s) {
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("--local-size error: {e}");
                return 3;
            }
        },
        None => None,
    };
    let dispatch_groups = match args.dispatch_groups {
        Some(s) => match parse_u32_triple(s) {
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("--dispatch-groups error: {e}");
                return 3;
            }
        },
        None => None,
    };

    let (contract, contract_sha) = match load_contract_checked(args.contracts) {
        Ok(x) => x,
        Err(msg) => {
            eprintln!("{msg}");
            return 3;
        }
    };
    let mut comp_spec = contract
        .as_ref()
        .map(|c| c.comparison_spec.clone())
        .unwrap_or_default();
    if let Some(c) = args.comparison {
        comp_spec.mode = match c {
            CliComparison::BitExact => ComparisonMode::BitExact,
            CliComparison::StrictEpsilon => ComparisonMode::StrictEpsilon,
            CliComparison::QuantizedCode => ComparisonMode::QuantizedCode,
        };
    }
    if let Some(eps) = args.epsilon {
        comp_spec.epsilon = Some(eps);
        if args.comparison.is_none() {
            comp_spec.mode = ComparisonMode::StrictEpsilon;
        }
    }
    if let Some(q) = args.quantization {
        comp_spec.quantization = Some(q.to_string());
        if args.comparison.is_none() {
            comp_spec.mode = ComparisonMode::QuantizedCode;
        }
    }

    let precision_contract = if let Some(pc_path) = args.precision_contract {
        let raw = match std::fs::read_to_string(pc_path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Failed reading precision contract: {e}");
                return 3;
            }
        };
        let val: serde_json::Value = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("Invalid precision contract JSON: {e}");
                return 3;
            }
        };
        MetalPrecisionContract::parse_strict(&val)
    } else {
        None
    };

    let sample_footprints = if let Some(sf_path) = args.sample_footprints {
        let raw = match std::fs::read_to_string(sf_path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Failed reading sample footprints: {e}");
                return 3;
            }
        };
        let val: serde_json::Value = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("Invalid sample footprints JSON: {e}");
                return 3;
            }
        };
        parse_sample_footprints_map(&val)
    } else {
        BTreeMap::new()
    };

    let old_raw = match std::fs::read(args.msl) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Failed reading MSL {}: {e}", args.msl.display());
            return 2;
        }
    };
    let mut old_meta = MslMetadata {
        entry_point: args.common.engine_artifacts.get("entry_point").cloned(),
        os_target: Some(args.os_target.to_string()),
        fast_math: args.fast_math,
        local_size,
        ..Default::default()
    };
    let old_companion = if args.metallib.is_some() || args.resmap.is_some() {
        match verify_strict_companion(&old_raw, args.metallib, args.resmap, &old_meta) {
            Ok(c) => {
                old_meta.fast_math = Some(c.fast_math);
                if old_meta.local_size.is_none() {
                    old_meta.local_size = c.local_size;
                }
                Some(c)
            }
            Err(e) => {
                eprintln!("MSL strict companion error: {e}");
                return 2;
            }
        }
    } else {
        None
    };

    let old_mod = match parse_msl_source_bytes(&old_raw, &args.msl.display().to_string(), old_meta)
    {
        Ok(m) => m,
        Err(e) => {
            eprintln!("MSL parse error: {e}");
            return 2;
        }
    };
    let old_ir = match lower_msl_to_core_ir(&old_mod, &unit_id) {
        Ok(ir) => ir,
        Err(e) => {
            eprintln!("MSL lower error: {e}");
            return 2;
        }
    };
    if let Some(dump_p) = args.dump_ir_out {
        if let Ok(js) = to_canonical_json_string(&old_ir) {
            let _ = std::fs::write(dump_p, js);
        }
    }
    let ir_sha = match old_ir.canonical_sha256() {
        Ok(h) => h,
        Err(e) => {
            eprintln!("Cannot hash MSL Core IR: {e}");
            return 3;
        }
    };

    let mut extra_artifacts = args.common.engine_artifacts.clone();
    extra_artifacts.insert("msl_sha256".into(), old_mod.source_sha256.clone());
    extra_artifacts.insert("os_target".into(), args.os_target.to_string());
    if let Some(ref c) = old_companion {
        if let Some(ref ls) = c.metallib_sha256 {
            extra_artifacts.insert("metallib_sha256".into(), ls.clone());
        }
        if let Some(ref rs) = c.resmap_sha256 {
            extra_artifacts.insert("resmap_sha256".into(), rs.clone());
        }
    }

    let mut pipeline_compare = None;
    let (new_mod, new_companion, compare_sha) = if let Some(cp) = args.compare_msl {
        let nr = match std::fs::read(cp) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("Failed reading compare MSL {}: {e}", cp.display());
                return 2;
            }
        };
        let mut nm_meta = MslMetadata {
            entry_point: args
                .common
                .engine_artifacts
                .get("compare_entry_point")
                .cloned(),
            os_target: Some(args.os_target.to_string()),
            fast_math: args.fast_math,
            local_size,
            ..Default::default()
        };
        let nc = if args.compare_metallib.is_some() || args.compare_resmap.is_some() {
            match verify_strict_companion(&nr, args.compare_metallib, args.compare_resmap, &nm_meta)
            {
                Ok(c) => {
                    nm_meta.fast_math = Some(c.fast_math);
                    if nm_meta.local_size.is_none() {
                        nm_meta.local_size = c.local_size;
                    }
                    Some(c)
                }
                Err(e) => {
                    eprintln!("Compare MSL strict companion error: {e}");
                    return 2;
                }
            }
        } else {
            None
        };
        let nm = match parse_msl_source_bytes(&nr, &cp.display().to_string(), nm_meta) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("Compare MSL parse error: {e}");
                return 2;
            }
        };
        extra_artifacts.insert("compare_msl_sha256".into(), nm.source_sha256.clone());
        let h = match lower_msl_to_core_ir(&nm, &unit_id).and_then(|ir| {
            pipeline_compare = args.common.pipeline_requirements(&ir);
            ir.canonical_sha256()
                .map_err(|e| sv_msl_frontend::MslError::Lowering(e.to_string()))
        }) {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("Compare MSL lower error: {e}");
                return 2;
            }
        };
        (Some(nm), nc, h)
    } else {
        (None, None, None)
    };

    let profile_loaded = match args.common.resolve_profile() {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("Schema/CLI error: {msg}");
            return 3;
        }
    };
    let profile_ref = profile_loaded.as_ref().map(|(p, _)| p);
    let disp = SolverDispatcher::discover(args.common.to_solver_config(profile_ref));

    let flags = args.common.engine_flags(profile_ref, contract.as_ref());
    let (mut sep_stats, mut sym_stats) = init_heap_symmetry_stats(flags);
    let (bp_stats, kind_stats) = init_barrier_induction_stats(flags);
    let opts = MslPassOptions {
        unit_id: unit_id.clone(),
        comparison: comp_spec,
        dispatch_groups,
        precision_contract,
        sample_footprints,
        fp_mode: profile_ref
            .and_then(|p| p.fp_mode)
            .unwrap_or(FpModeKind::DualModeSymbolic),
        engine_flags: flags,
    };

    let mut obligations = match pipeline::core_checks(args.common, &old_ir, pipeline_compare, &disp)
    {
        Ok(obs) => obs,
        Err(code) => return code,
    };
    let mut vac_checked = false;
    let mut vac_sat = None;

    if passes.contains("pass1") {
        match run_pass1_msl(
            &unit_id,
            &old_mod,
            old_companion.as_ref(),
            profile_ref,
            contract.as_ref(),
            &disp,
        ) {
            Ok(obs) => obligations.extend(obs),
            Err(e) => {
                eprintln!("MSL Pass 1 error: {e}");
                return 2;
            }
        }
        if let Some(ref nm) = new_mod {
            match run_pass1_msl(
                &unit_id,
                nm,
                new_companion.as_ref(),
                profile_ref,
                contract.as_ref(),
                &disp,
            ) {
                Ok(obs) => obligations.extend(obs),
                Err(e) => {
                    eprintln!("Compare MSL Pass 1 error: {e}");
                    return 2;
                }
            }
        }
    }

    if passes.contains("pass2") || passes.contains("pass3") {
        match run_msl_safety_with_stats(&old_mod, contract.as_ref(), &opts, &disp) {
            Ok((p2, p3, sep_s, sym_s)) => {
                sep_stats.merge_from(&sep_s);
                sym_stats.merge_from(&sym_s);
                if passes.contains("pass2") {
                    obligations.extend(p2);
                }
                if passes.contains("pass3") {
                    obligations.extend(p3);
                }
            }
            Err(e) => {
                eprintln!("MSL Pass 2/3 error: {e}");
                return 2;
            }
        }
    }

    if passes.contains("pass4") {
        if let Some(ref nm) = new_mod {
            match run_pass4_msl_with_stats(&old_mod, nm, contract.as_ref(), &opts, &disp) {
                Ok((obs, vc, vs, sep_s)) => {
                    sep_stats.merge_from(&sep_s);
                    obligations.extend(obs);
                    vac_checked = vc;
                    vac_sat = vs;
                }
                Err(e) => {
                    eprintln!("MSL Pass 4 error: {e}");
                    return 2;
                }
            }
        }
    }

    if let Some((ref prof, ref psha)) = profile_loaded {
        extra_artifacts.insert("profile_name".into(), prof.profile_name.clone());
        extra_artifacts.insert("profile_sha256".into(), psha.clone());
    }
    #[cfg(not(target_os = "macos"))]
    {
        extra_artifacts.insert("metal_gpu_replay_status".into(), "NOT_EXECUTED".into());
        extra_artifacts.insert(
            "metal_gpu_replay_reason".into(),
            "APPLE_GPU_UNAVAILABLE".into(),
        );
    }

    let receipt = EvidenceReceipt::new(
        unit_id,
        ReceiptInputs {
            ir_sha256: ir_sha,
            compare_ir_sha256: compare_sha,
            contract_sha256: contract_sha,
            vacuity_checked: vac_checked,
            vacuity_sat: vac_sat,
            extra_artifacts,
        },
        "final_target",
        obligations,
        args.common.deterministic,
    )
    .with_heap_symmetry_telemetry(flags, disp.solve_calls(), sep_stats, sym_stats)
    .with_barrier_induction_telemetry(bp_stats, kind_stats);
    if let Err(msg) = write_receipt(&args.common.receipt_out, &receipt) {
        eprintln!("{msg}");
        return 2;
    }
    receipt.verdict().exit_code()
}

struct VerifyGlesArgs<'a> {
    gles: &'a Path,
    compare_gles: Option<&'a Path>,
    stage: &'a str,
    dispatch_groups: Option<&'a str>,
    precision_contract: Option<&'a Path>,
    native_fp16_only: bool,
    contracts: Option<&'a Path>,
    comparison: Option<CliComparison>,
    epsilon: Option<f64>,
    quantization: Option<&'a str>,
    passes: Option<&'a str>,
    dump_ir_out: Option<&'a Path>,
    common: &'a ShaderSolverArgs,
}

fn parse_stage_arg(s: &str) -> Result<ShaderStage, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "cs" | "comp" | "compute" => Ok(ShaderStage::Cs),
        "ps" | "fs" | "frag" | "fragment" => Ok(ShaderStage::Ps),
        "vs" | "vert" | "vertex" => Ok(ShaderStage::Vs),
        other => Err(format!(
            "unsupported GLES stage '{other}' (expected cs, ps, vs)"
        )),
    }
}

fn cmd_verify_gles(args: VerifyGlesArgs<'_>) -> i32 {
    let stage = match parse_stage_arg(args.stage) {
        Ok(st) => st,
        Err(e) => {
            eprintln!("CLI error: {e}");
            return 3;
        }
    };
    let passes = match parse_passes(args.passes, args.compare_gles.is_some()) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("CLI error: {msg}");
            return 3;
        }
    };
    let unit_id = args
        .gles
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("gles_unit")
        .to_string();

    let dispatch_groups = match args.dispatch_groups {
        Some(s) => match parse_u32_triple(s) {
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("--dispatch-groups error: {e}");
                return 3;
            }
        },
        None => None,
    };

    let (contract, contract_sha) = match load_contract_checked(args.contracts) {
        Ok(x) => x,
        Err(msg) => {
            eprintln!("{msg}");
            return 3;
        }
    };
    let mut comp_spec = contract
        .as_ref()
        .map(|c| c.comparison_spec.clone())
        .unwrap_or_default();
    if let Some(c) = args.comparison {
        comp_spec.mode = match c {
            CliComparison::BitExact => ComparisonMode::BitExact,
            CliComparison::StrictEpsilon => ComparisonMode::StrictEpsilon,
            CliComparison::QuantizedCode => ComparisonMode::QuantizedCode,
        };
    }
    if let Some(eps) = args.epsilon {
        comp_spec.epsilon = Some(eps);
        if args.comparison.is_none() {
            comp_spec.mode = ComparisonMode::StrictEpsilon;
        }
    }
    if let Some(q) = args.quantization {
        comp_spec.quantization = Some(q.to_string());
        if args.comparison.is_none() {
            comp_spec.mode = ComparisonMode::QuantizedCode;
        }
    }

    let precision_contract = if let Some(pc_p) = args.precision_contract {
        let raw = match std::fs::read_to_string(pc_p) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Failed reading GLES precision contract: {e}");
                return 3;
            }
        };
        match serde_json::from_str::<serde_json::Value>(&raw) {
            Ok(v) => GlesPrecisionContract::parse_json(&v),
            Err(e) => {
                eprintln!("Invalid GLES precision contract JSON: {e}");
                return 3;
            }
        }
    } else {
        GlesPrecisionContract::default()
    };

    let old_mod = match GlesModule::from_file(args.gles, stage) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("GLES parse error: {e}");
            return 2;
        }
    };
    let old_ir = match lower_gles_to_core_ir(&old_mod, &unit_id) {
        Ok(ir) => ir,
        Err(e) => {
            eprintln!("GLES lower error: {e}");
            return 2;
        }
    };
    if let Some(dp) = args.dump_ir_out {
        if let Ok(js) = to_canonical_json_string(&old_ir) {
            let _ = std::fs::write(dp, js);
        }
    }
    let ir_sha = match old_ir.canonical_sha256() {
        Ok(h) => h,
        Err(e) => {
            eprintln!("Cannot hash GLES Core IR: {e}");
            return 3;
        }
    };

    let mut extra_artifacts = args.common.engine_artifacts.clone();
    extra_artifacts.insert("gles_sha256".into(), old_mod.source_sha256.clone());
    extra_artifacts.insert("gles_version".into(), old_mod.version.to_string());
    extra_artifacts.insert("gles_stage".into(), stage.as_str().to_string());

    let mut pipeline_compare = None;
    let (new_mod, compare_sha) = if let Some(cp) = args.compare_gles {
        let nm = match GlesModule::from_file(cp, stage) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("Compare GLES parse error: {e}");
                return 2;
            }
        };
        extra_artifacts.insert("compare_gles_sha256".into(), nm.source_sha256.clone());
        let h = match lower_gles_to_core_ir(&nm, &unit_id).and_then(|ir| {
            pipeline_compare = args.common.pipeline_requirements(&ir);
            ir.canonical_sha256()
                .map_err(|e| sv_gles_frontend::GlesError::Lowering(e.to_string()))
        }) {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("Compare GLES lower error: {e}");
                return 2;
            }
        };
        (Some(nm), h)
    } else {
        (None, None)
    };

    let profile_loaded = match args.common.resolve_profile() {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("Schema/CLI error: {msg}");
            return 3;
        }
    };
    let profile_ref = profile_loaded.as_ref().map(|(p, _)| p);
    let disp = SolverDispatcher::discover(args.common.to_solver_config(profile_ref));

    let flags = args.common.engine_flags(profile_ref, contract.as_ref());
    let (mut sep_stats, mut sym_stats) = init_heap_symmetry_stats(flags);
    let (bp_stats, kind_stats) = init_barrier_induction_stats(flags);
    let opts = GlesPassOptions {
        unit_id: unit_id.clone(),
        comparison: comp_spec,
        dispatch_groups,
        precision_contract,
        native_fp16_only: args.native_fp16_only,
        fp_mode: profile_ref
            .and_then(|p| p.fp_mode)
            .unwrap_or(FpModeKind::DualModeSymbolic),
        engine_flags: flags,
    };

    let mut obligations = match pipeline::core_checks(args.common, &old_ir, pipeline_compare, &disp)
    {
        Ok(obs) => obs,
        Err(code) => return code,
    };
    let mut vac_checked = false;
    let mut vac_sat = None;

    if passes.contains("pass1") {
        match run_pass1_gles(&unit_id, &old_mod, profile_ref, contract.as_ref(), &disp) {
            Ok(obs) => obligations.extend(obs),
            Err(e) => {
                eprintln!("GLES Pass 1 error: {e}");
                return 2;
            }
        }
        if let Some(ref nm) = new_mod {
            match run_pass1_gles(&unit_id, nm, profile_ref, contract.as_ref(), &disp) {
                Ok(obs) => obligations.extend(obs),
                Err(e) => {
                    eprintln!("Compare GLES Pass 1 error: {e}");
                    return 2;
                }
            }
        }
    }

    if passes.contains("pass2") || passes.contains("pass3") {
        match run_gles_safety_with_stats(&old_mod, contract.as_ref(), &opts, &disp) {
            Ok((p2, p3, sep_s, sym_s)) => {
                sep_stats.merge_from(&sep_s);
                sym_stats.merge_from(&sym_s);
                if passes.contains("pass2") {
                    obligations.extend(p2);
                }
                if passes.contains("pass3") {
                    obligations.extend(p3);
                }
            }
            Err(e) => {
                eprintln!("GLES Pass 2/3 error: {e}");
                return 2;
            }
        }
    }

    if passes.contains("pass4") {
        if let Some(ref nm) = new_mod {
            match run_pass4_gles_with_stats(&old_mod, nm, contract.as_ref(), &opts, &disp) {
                Ok((obs, vc, vs, sep_s)) => {
                    sep_stats.merge_from(&sep_s);
                    obligations.extend(obs);
                    vac_checked = vc;
                    vac_sat = vs;
                }
                Err(e) => {
                    eprintln!("GLES Pass 4 error: {e}");
                    return 2;
                }
            }
        }
    }

    if let Some((ref prof, ref psha)) = profile_loaded {
        extra_artifacts.insert("profile_name".into(), prof.profile_name.clone());
        extra_artifacts.insert("profile_sha256".into(), psha.clone());
    }
    let receipt = EvidenceReceipt::new(
        unit_id,
        ReceiptInputs {
            ir_sha256: ir_sha,
            compare_ir_sha256: compare_sha,
            contract_sha256: contract_sha,
            vacuity_checked: vac_checked,
            vacuity_sat: vac_sat,
            extra_artifacts,
        },
        "final_target",
        obligations,
        args.common.deterministic,
    )
    .with_heap_symmetry_telemetry(flags, disp.solve_calls(), sep_stats, sym_stats)
    .with_barrier_induction_telemetry(bp_stats, kind_stats);
    if let Err(msg) = write_receipt(&args.common.receipt_out, &receipt) {
        eprintln!("{msg}");
        return 2;
    }
    receipt.verdict().exit_code()
}

#[derive(Debug, Args)]
struct ReadbackOptions {
    #[arg(long, value_enum)]
    mode: CliReadbackMode,

    #[arg(long)]
    old_shader: PathBuf,

    #[arg(long)]
    new_shader: PathBuf,

    #[arg(long)]
    vs_shader: Option<PathBuf>,

    #[arg(long, default_value_t = 64)]
    output_bytes: u32,

    #[arg(long)]
    dispatch: Option<String>,

    #[arg(long, default_value_t = 8)]
    width: u32,

    #[arg(long, default_value_t = 8)]
    height: u32,

    #[arg(long, value_enum, default_value_t = CliComparison::BitExact)]
    comparison: CliComparison,

    #[arg(long, default_value_t = 0.0)]
    epsilon: f64,

    #[arg(long)]
    quantization: Option<String>,

    #[arg(long)]
    profile: Option<String>,

    #[arg(long)]
    gpu_helper_bin: Option<PathBuf>,

    #[arg(long)]
    vk_helper_bin: Option<PathBuf>,

    #[arg(long)]
    dxc_bin: Option<PathBuf>,

    #[arg(long, default_value_t = false)]
    require_hw_gpu: bool,

    #[arg(long, default_value_t = false)]
    allow_warp: bool,

    #[arg(long, default_value_t = false)]
    deterministic: bool,
}

enum ReadbackSource {
    Files {
        input_bin: Option<PathBuf>,
        cbv_bin: Option<PathBuf>,
        receipt_out: PathBuf,
    },
    Witness {
        receipt: PathBuf,
        check_id: Option<String>,
        out_dir: PathBuf,
        dry_run: bool,
    },
}

fn parse_dispatch_xyz(raw: &str) -> Result<[u32; 3], String> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        return Err(format!("invalid --dispatch '{raw}' (expected X,Y,Z)"));
    }
    let parse_u = |s: &str| -> Result<u32, String> {
        let v = s
            .parse::<u32>()
            .map_err(|_| format!("invalid --dispatch component '{s}'"))?;
        if v == 0 {
            return Err("dispatch dimensions must be >= 1".to_string());
        }
        Ok(v)
    };
    Ok([parse_u(parts[0])?, parse_u(parts[1])?, parse_u(parts[2])?])
}

fn parse_readback_quant(raw: Option<&str>) -> Result<Option<ReadbackQuantFormat>, String> {
    let Some(s) = raw else {
        return Ok(None);
    };
    match s.trim().to_ascii_uppercase().as_str() {
        "UNORM8" => Ok(Some(ReadbackQuantFormat::Unorm8)),
        "SNORM8" => Ok(Some(ReadbackQuantFormat::Snorm8)),
        "UNORM16" => Ok(Some(ReadbackQuantFormat::Unorm16)),
        "FP16" => Ok(Some(ReadbackQuantFormat::Fp16)),
        other => Err(format!(
            "unsupported --quantization '{other}' (expected UNORM8|SNORM8|UNORM16|FP16)"
        )),
    }
}

fn write_repro_inputs(
    req: &mut ReadbackRequest,
    dir: &Path,
    cbv: &[u8],
    input: &[u8],
) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    for (name, bytes, binding) in [
        ("cbv.bin", cbv, &mut req.cbv_bin),
        ("input.bin", input, &mut req.input_bin),
    ] {
        if !bytes.is_empty() {
            let path = dir.join(name);
            std::fs::write(&path, bytes)?;
            *binding = Some(path);
        }
    }
    Ok(())
}

fn cmd_readback(args: ReadbackOptions, source: ReadbackSource) -> i32 {
    let dispatch = match parse_dispatch_xyz(args.dispatch.as_deref().unwrap_or("1,1,1")) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("{e}");
            return 3;
        }
    };
    let quantization = match parse_readback_quant(args.quantization.as_deref()) {
        Ok(q) => q,
        Err(e) => {
            eprintln!("{e}");
            return 3;
        }
    };
    let profile_name = args.profile.or_else(|| {
        std::env::var("SV_PROFILE")
            .ok()
            .filter(|s| !s.trim().is_empty())
    });
    let loaded_profile = match profile_name {
        Some(ref name) => match load_engine_profile(name) {
            Ok((p, _, _)) => Some(p),
            Err(e) => {
                eprintln!("engine_profile.v1 error: {e}");
                return 3;
            }
        },
        None => None,
    };

    let overrides = ToolOverrides {
        dxc_bin: args.dxc_bin,
        gpu_helper_bin: args.gpu_helper_bin,
        vk_helper_bin: args.vk_helper_bin,
        ..ToolOverrides::default()
    };
    let toolchain = ResolvedToolchain::resolve(loaded_profile.as_ref(), &overrides);

    let comp_kind = match args.comparison {
        CliComparison::BitExact => ReadbackComparisonKind::BitExact,
        CliComparison::StrictEpsilon => ReadbackComparisonKind::StrictEpsilon,
        CliComparison::QuantizedCode => ReadbackComparisonKind::QuantizedCode,
    };
    let require_hw_gpu = args.require_hw_gpu
        || loaded_profile
            .as_ref()
            .and_then(|p| p.require_hw_gpu)
            .unwrap_or(false);

    let mut req = ReadbackRequest {
        mode: args.mode.into(),
        old_shader: args.old_shader,
        new_shader: args.new_shader,
        vs_shader: args.vs_shader,
        input_bin: None,
        cbv_bin: None,
        output_bytes: args.output_bytes,
        dispatch,
        width: args.width,
        height: args.height,
        comparison: ReadbackComparisonSpec {
            kind: comp_kind,
            epsilon: args.epsilon,
            quantization,
        },
        require_hw_gpu,
        allow_warp: args.allow_warp,
        deterministic: args.deterministic,
    };

    let mut repro = None;
    let receipt_out = match source {
        ReadbackSource::Files {
            input_bin,
            cbv_bin,
            receipt_out,
        } => {
            req.input_bin = input_bin;
            req.cbv_bin = cbv_bin;
            receipt_out
        }
        ReadbackSource::Witness {
            receipt,
            check_id,
            out_dir,
            dry_run,
        } => {
            let profile = profile_name.as_deref().and_then(resolve_profile_path);
            let mut protected: Vec<_> = [&receipt, &req.old_shader, &req.new_shader]
                .into_iter()
                .chain(&req.vs_shader)
                .chain(&profile)
                .chain(&toolchain.dxc_bin)
                .chain(&toolchain.gpu_helper_bin)
                .chain(&toolchain.vk_helper_bin)
                .map(|p| batch_path_key(p))
                .collect();
            for name in [
                "cbv.bin",
                "input.bin",
                "repro_plan.json",
                "readback_receipt.json",
            ] {
                let path = out_dir.join(name);
                if let Err(e) = check_output_path(&path, &protected) {
                    eprintln!("{e}");
                    return 3;
                }
                protected.push(batch_path_key(&path));
            }
            req.require_hw_gpu |= !req.allow_warp;
            let result = sv_readback::synthesize_repro(&receipt, check_id.as_deref(), &req);
            let sv_readback::SynthesizedRepro { plan, cbv, input } = match result {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("Cannot reconstruct witness: {e}");
                    return 3;
                }
            };
            if args.dispatch.is_some() && req.dispatch != plan.dispatch {
                eprintln!("--dispatch does not cover the witness");
                return 3;
            }
            req.dispatch = plan.dispatch;
            let plan_path = out_dir.join("repro_plan.json");
            if let Err(e) = write_repro_inputs(&mut req, &out_dir, &cbv, &input) {
                eprintln!("Cannot write repro buffers: {e}");
                return 2;
            }
            if let Err(e) = write_receipt(&plan_path, &plan) {
                eprintln!("{e}");
                return 2;
            }
            if dry_run {
                return 0;
            }
            repro = Some((plan_path, plan));
            out_dir.join("readback_receipt.json")
        }
    };

    let result = match &mut repro {
        Some((_, plan)) => plan.execute(&req, &toolchain),
        None => execute_readback_pair(&req, &toolchain),
    };
    let receipt = match result {
        Ok(r) => r,
        Err(e) => {
            eprintln!("GPU readback error: {e}");
            return 2;
        }
    };
    if let Err(e) = write_receipt(&receipt_out, &receipt) {
        eprintln!("{e}");
        return 2;
    }
    if let Some((path, plan)) = repro {
        if let Err(e) = write_receipt(&path, &plan) {
            eprintln!("{e}");
            return 2;
        }
    }
    match receipt.body.verdict {
        ReadbackVerdict::Tested => 0,
        ReadbackVerdict::Violation => 1,
        ReadbackVerdict::ToolError | ReadbackVerdict::NotExecuted => 2,
    }
}

#[derive(Debug, serde::Deserialize)]
struct BatchJobSpec {
    id: String,
    args: Vec<String>,
}

#[derive(Debug, serde::Serialize)]
struct BatchJobResult {
    id: String,
    exit_code: i32,
    elapsed_ms: u64,
}

#[derive(Debug, serde::Serialize)]
struct BatchSummary {
    total_jobs: usize,
    total_elapsed_ms: u64,
    jobs: Vec<BatchJobResult>,
}

fn batch_path_key(path: &Path) -> PathBuf {
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    let resolved = absolute
        .ancestors()
        .find_map(|ancestor| {
            let mut base = ancestor.canonicalize().ok()?;
            for part in absolute.strip_prefix(ancestor).ok()?.components() {
                match part {
                    std::path::Component::ParentDir => {
                        base.pop();
                    }
                    std::path::Component::Normal(name) => base.push(name),
                    _ => {}
                }
            }
            Some(base)
        })
        .unwrap_or(absolute);
    if cfg!(windows) {
        PathBuf::from(resolved.to_string_lossy().to_lowercase())
    } else {
        resolved
    }
}

fn apply_batch_options(command: &mut Commands, flags: EngineFeatureFlags, deterministic: bool) {
    match command {
        Commands::VerifyIr { common, .. }
        | Commands::VerifyWgsl { common, .. }
        | Commands::VerifySpirv { common, .. }
        | Commands::VerifyDxil { common, .. }
        | Commands::VerifyDxbc { common, .. }
        | Commands::VerifyMsl { common, .. }
        | Commands::VerifyGles { common, .. } => {
            common.enable_sep_heap |= flags.enable_sep_heap;
            common.solver_args.enable_symmetry |= flags.enable_symmetry;
            common.solver_args.deterministic |= deterministic;
            common.enable_barrier_perm |= flags.enable_barrier_perm;
            common.enable_k_induction |= flags.enable_k_induction;
        }
        Commands::VerifyPipeline(pipeline::Verify { common, .. })
        | Commands::VerifyVariants(variants::Verify { common, .. })
        | Commands::Protocol(ProtocolCliArgs { common, .. }) => {
            common.enable_symmetry |= flags.enable_symmetry;
            common.deterministic |= deterministic;
        }
        Commands::Readback { options, .. } | Commands::ReproReadback { options, .. } => {
            options.deterministic |= deterministic
        }
        Commands::ValidateContract(_)
        | Commands::ContractTemplate { .. }
        | Commands::ListProtocolTemplates { .. }
        | Commands::Doctor { .. }
        | Commands::Batch { .. }
        | Commands::Engine(_) => {}
    }
}

#[derive(Debug, Args)]
#[command(group(clap::ArgGroup::new("source").required(true).multiple(false).args(["model", "template"])))]
struct ProtocolCliArgs {
    #[arg(long)]
    model: Option<PathBuf>,

    /// Built-in name from list-protocol-templates.
    #[arg(long)]
    template: Option<String>,

    #[arg(long)]
    sarif_out: Option<PathBuf>,

    #[arg(long)]
    md_out: Option<PathBuf>,

    #[arg(long, value_enum, default_value_t = CliProtocolMode::Explicit)]
    mode: CliProtocolMode,

    #[arg(long = "const")]
    const_overrides: Vec<String>,

    #[arg(long, default_value_t = 10)]
    bmc_depth: usize,

    #[arg(long = "witness")]
    witnesses: Vec<String>,

    #[arg(long)]
    symmetry_domain: Option<String>,

    #[arg(long, value_enum)]
    symmetry_group: Option<CliSymmetryGroup>,

    #[arg(long, default_value_t = false)]
    check_deadlock: bool,

    #[arg(long, default_value_t = false)]
    skip_safety: bool,

    #[arg(long)]
    tla_spec: Option<PathBuf>,

    #[arg(long)]
    tla_cfg: Option<PathBuf>,

    #[arg(long)]
    java_bin: Option<PathBuf>,

    #[arg(long)]
    tla_jar: Option<PathBuf>,

    #[arg(long)]
    tlc_work_dir: Option<PathBuf>,

    #[command(flatten)]
    common: CommonSolverArgs,
}

fn cmd_list_protocol_templates(json: bool) -> i32 {
    let templates = list_protocol_templates();
    if json {
        match serde_json::to_string_pretty(&templates) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("serialize protocol templates: {e}");
                return 2;
            }
        }
    } else {
        for info in templates {
            let defaults = info
                .default_constants
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(", ");
            println!("{}\t{}\t{}", info.name, info.description, defaults);
        }
    }
    0
}

fn parse_const_overrides(raw: &[String]) -> Result<BTreeMap<String, u64>, String> {
    let mut map = BTreeMap::new();
    for item in raw {
        let Some((k, v)) = item.split_once('=') else {
            return Err(format!("invalid --const '{item}', expected KEY=VALUE"));
        };
        let key = k.trim();
        if key.is_empty() {
            return Err(format!("empty constant name in --const '{item}'"));
        }
        let val = v
            .trim()
            .parse::<u64>()
            .map_err(|e| format!("invalid integer in --const '{item}': {e}"))?;
        if map.insert(key.to_string(), val).is_some() {
            return Err(format!("duplicate --const override for '{key}'"));
        }
    }
    Ok(map)
}

// Canonical names cover relative paths, symlinks and case aliases. Separate
// handles to an existing hard link also conflict under a nonblocking file lock.
fn check_output_path(output: &Path, files: &[PathBuf]) -> Result<(), String> {
    let key = batch_path_key(output);
    let conflict = "output conflicts with an input or another output";
    if output.is_dir()
        || output.is_symlink()
        || files
            .iter()
            .any(|p| key.starts_with(p) || p.starts_with(&key))
    {
        return Err(conflict.into());
    }
    if output.is_file() {
        let file = std::fs::File::open(output).map_err(|e| e.to_string())?;
        file.try_lock().map_err(|e| e.to_string())?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        for other in files {
            if other
                .metadata()
                .is_ok_and(|m| m.is_file() && m.len() == len)
            {
                let input = std::fs::File::open(other).map_err(|e| e.to_string())?;
                input.try_lock_shared().map_err(|_| conflict.to_string())?;
            }
        }
    }
    Ok(())
}

impl ProtocolCliArgs {
    fn check_paths(&self, ir: &ProtocolIr, solver: &SolverConfig) -> Result<(), String> {
        let profile = self
            .common
            .profile
            .clone()
            .or_else(|| std::env::var("SV_PROFILE").ok())
            .as_deref()
            .and_then(resolve_profile_path);
        let mut files: Vec<_> = [
            &self.model,
            &self.tla_spec,
            &self.tla_cfg,
            &self.java_bin,
            &self.tla_jar,
            &profile,
            &solver.z3_bin,
            &solver.bitwuzla_bin,
            &solver.cvc5_bin,
            &solver.python_bin,
        ]
        .into_iter()
        .flatten()
        .map(|p| batch_path_key(p))
        .collect();
        if matches!(self.mode, CliProtocolMode::Liveness) {
            let (spec, cfg) = sv_protocol::liveness::locate_tla_pair(
                ir,
                self.tla_spec.as_deref(),
                self.tla_cfg.as_deref(),
            )
            .map_err(|e| e.to_string())?;
            files.extend([batch_path_key(&spec), batch_path_key(&cfg)]);
            let (java, jar) = sv_protocol::discover_tlc_paths(&TlcOverrides {
                java_bin: self.java_bin.clone(),
                tla_jar: self.tla_jar.clone(),
                work_root: None,
            });
            files.extend(java.iter().chain(&jar).map(|p| batch_path_key(p)));
        }
        if self.template.is_some() {
            let model = format!("protocols/templates/{}.json", ir.model_id);
            files.push(batch_path_key(Path::new(&model)));
            if let Ok((spec, cfg)) = sv_protocol::liveness::locate_tla_pair(ir, None, None) {
                files.extend([batch_path_key(&spec), batch_path_key(&cfg)]);
                if let Some(root) = spec.ancestors().nth(3) {
                    files.push(batch_path_key(&root.join(model)));
                }
            }
        }
        for out in std::iter::once(&self.common.receipt_out)
            .chain(&self.sarif_out)
            .chain(&self.md_out)
        {
            check_output_path(out, &files)?;
            files.push(batch_path_key(out));
        }
        for dir in self.common.smt_out_dir.iter().chain(&self.tlc_work_dir) {
            let key = batch_path_key(dir);
            if dir.is_file()
                || files.iter().any(|p| {
                    key.starts_with(p)
                        || (p.parent() == Some(&key)
                            && p.file_name().is_some_and(|s| {
                                let name = s.to_string_lossy();
                                name.ends_with(".smt2") || name.ends_with(".result.json")
                            }))
                })
            {
                return Err("protocol work directory conflicts with an input or report".into());
            }
        }
        Ok(())
    }
}

fn cmd_protocol(args: ProtocolCliArgs) -> i32 {
    let (source, loaded) = match (&args.model, &args.template) {
        (Some(path), None) => (
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            ProtocolIr::from_file(path),
        ),
        (None, Some(name)) => (name.clone(), protocol_template_ir(name)),
        _ => return 3,
    };
    let ir = match loaded {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Protocol IR load error ({source}): {e}");
            return 3;
        }
    };
    let const_overrides = match parse_const_overrides(&args.const_overrides) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            return 3;
        }
    };
    if args.template.is_some() || ir.model_id == "ParallelEncodingRetirement" {
        let mut configured = ir.clone();
        if let Err(e) = configured.apply_const_overrides(&const_overrides) {
            eprintln!("{e}");
            return 3;
        }
        if let (Some(delay), Some(frame)) = (
            configured.constants.get("RetireDelay"),
            configured.constants.get("MaxFrame"),
        ) {
            if delay.value > frame.value {
                eprintln!("RetireDelay exceeds MaxFrame, so no object can retire");
                return 3;
            }
        }
        if args.template.is_some()
            && const_overrides
                .keys()
                .any(|k| !ir.constants.contains_key(k))
        {
            eprintln!("Template overrides must name a declared constant");
            return 3;
        }
    }
    let loaded_profile = match args.common.resolve_profile() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            return 3;
        }
    };
    let solver_cfg = args
        .common
        .to_solver_config(loaded_profile.as_ref().map(|(p, _)| p));
    if let Err(e) = args.check_paths(&ir, &solver_cfg) {
        eprintln!("{e}");
        return 3;
    }
    let dispatcher = SolverDispatcher::discover(solver_cfg);
    let req = ProtocolRunRequest {
        mode: args.mode.into(),
        const_overrides,
        enable_symmetry: args.common.enable_symmetry,
        symmetry_domain_override: args.symmetry_domain,
        symmetry_group_override: args.symmetry_group.map(Into::into),
        check_deadlock: args.check_deadlock,
        skip_safety: args.skip_safety,
        bmc_depth: args.bmc_depth,
        witnesses: args.witnesses,
        tla_spec: args.tla_spec,
        tla_cfg: args.tla_cfg,
        tlc_overrides: TlcOverrides {
            java_bin: args.java_bin,
            tla_jar: args.tla_jar,
            work_root: args.tlc_work_dir,
        },
        deterministic: args.common.deterministic,
    };

    let receipt = match execute_protocol_verification(&ir, &req, &dispatcher) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Protocol verification error: {e}");
            return 2;
        }
    };

    if let Err(e) = write_receipt(&args.common.receipt_out, &receipt) {
        eprintln!("{e}");
        return 2;
    }
    if let Err(e) = engine::report::protocol(
        &receipt,
        &source,
        args.sarif_out.as_deref(),
        args.md_out.as_deref(),
    ) {
        eprintln!("write protocol reports: {e}");
        return 2;
    }

    receipt.body.verdict.exit_code()
}

const DEFAULT_BATCH_HEAVY_INPUT_BYTES: u64 = 48 * 1024;

fn batch_heavy_threshold_bytes() -> u64 {
    std::env::var("SV_BATCH_HEAVY_BYTES")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_BATCH_HEAVY_INPUT_BYTES)
}

fn file_size_bytes(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn classify_command_input_bytes(command: &Commands) -> u64 {
    match command {
        Commands::VerifyPipeline(p) => p.shader().map_or(0, file_size_bytes),
        Commands::VerifyVariants(p) => p.input_bytes(),
        Commands::VerifyWgsl {
            wgsl: spv,
            compare_wgsl: compare_spv,
            ..
        }
        | Commands::VerifySpirv {
            spv, compare_spv, ..
        } => file_size_bytes(spv).saturating_add(compare_spv.as_deref().map_or(0, file_size_bytes)),
        Commands::VerifyIr { ir, compare_ir, .. } => {
            file_size_bytes(ir).saturating_add(compare_ir.as_deref().map_or(0, file_size_bytes))
        }
        Commands::VerifyDxil {
            dxil, compare_dxil, ..
        } => {
            file_size_bytes(dxil).saturating_add(compare_dxil.as_deref().map_or(0, file_size_bytes))
        }
        Commands::VerifyDxbc {
            dxbc, compare_dxbc, ..
        } => {
            file_size_bytes(dxbc).saturating_add(compare_dxbc.as_deref().map_or(0, file_size_bytes))
        }
        Commands::VerifyMsl {
            msl, compare_msl, ..
        } => file_size_bytes(msl).saturating_add(compare_msl.as_deref().map_or(0, file_size_bytes)),
        Commands::VerifyGles {
            gles, compare_gles, ..
        } => {
            file_size_bytes(gles).saturating_add(compare_gles.as_deref().map_or(0, file_size_bytes))
        }
        Commands::ValidateContract(_)
        | Commands::ContractTemplate { .. }
        | Commands::ListProtocolTemplates { .. }
        | Commands::Doctor { .. }
        | Commands::Engine(_)
        | Commands::Readback { .. }
        | Commands::ReproReadback { .. }
        | Commands::Protocol(_)
        | Commands::Batch { .. } => 0,
    }
}

fn cmd_batch(
    manifest: &Path,
    summary_out: Option<&Path>,
    workers: usize,
    deterministic: bool,
    job_timeout_ms: Option<u64>,
    batch_flags: EngineFeatureFlags,
) -> i32 {
    let raw = match std::fs::read_to_string(manifest) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Failed reading batch manifest {}: {e}", manifest.display());
            return 3;
        }
    };
    let jobs: Vec<BatchJobSpec> = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Invalid batch manifest JSON: {e}");
            return 3;
        }
    };
    let resolved_job_timeout = job_timeout_ms
        .or_else(|| {
            std::env::var("SV_JOB_TIMEOUT_MS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
        })
        .filter(|&ms| ms > 0)
        .map(std::time::Duration::from_millis);
    let t_all = std::time::Instant::now();
    use clap::{CommandFactory, FromArgMatches};
    let manifest_key = batch_path_key(manifest);
    let summary_key = summary_out.map(batch_path_key);
    if summary_key.as_ref() == Some(&manifest_key) {
        eprintln!("batch summary conflicts with its manifest");
        return 3;
    }
    let mut seen_paths = BTreeMap::<PathBuf, bool>::new();
    let mut ordered = workers == 1;
    let mut commands = Vec::with_capacity(jobs.len());
    for job in jobs {
        if job
            .args
            .first()
            .is_some_and(|a| a.eq_ignore_ascii_case("batch"))
        {
            eprintln!("Nested 'batch' subcommand rejected in job '{}'", job.id);
            return 3;
        }
        let mut argv = Vec::with_capacity(job.args.len() + 1);
        argv.push("shader-verifier".to_string());
        argv.extend(job.args);
        let mut parsed = match Cli::command()
            .try_get_matches_from(&argv)
            .and_then(|matches| {
                if let Some((_, sub)) = matches.subcommand() {
                    for id in sub.ids() {
                        if let Ok(Some(path)) = sub.try_get_one::<PathBuf>(id.as_str()) {
                            let writes = matches!(
                                id.as_str(),
                                "receipt_out"
                                    | "out_dir"
                                    | "dump_ir_out"
                                    | "smt_out_dir"
                                    | "tlc_work_dir"
                                    | "sarif_out"
                                    | "md_out"
                            );
                            let key = batch_path_key(path);
                            if summary_key
                                .as_ref()
                                .is_some_and(|p| p.starts_with(&key) || key.starts_with(p))
                                || (writes && manifest_key.starts_with(&key))
                            {
                                return Err(clap::Error::raw(
                                    clap::error::ErrorKind::ArgumentConflict,
                                    format!(
                                        "batch manifest or summary conflicts with {}",
                                        path.display()
                                    ),
                                ));
                            }
                            if !ordered {
                                ordered = key
                                    .ancestors()
                                    .any(|p| seen_paths.get(p).is_some_and(|w| *w || writes))
                                    || seen_paths
                                        .range(key.clone()..)
                                        .take_while(|(p, _)| p.starts_with(&key))
                                        .any(|(_, w)| *w || writes);
                                seen_paths
                                    .entry(key)
                                    .and_modify(|w| *w |= writes)
                                    .or_insert(writes);
                            }
                        }
                    }
                }
                Cli::from_arg_matches(&matches)
            }) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Batch job '{}' argument error: {e}", job.id);
                return 3;
            }
        };
        if matches!(
            parsed.command,
            Commands::ValidateContract(_)
                | Commands::ContractTemplate { .. }
                | Commands::ListProtocolTemplates { .. }
                | Commands::Doctor { .. }
                | Commands::Batch { .. }
                | Commands::Engine(_)
        ) {
            eprintln!("Batch expects individual verifier jobs, got '{}'", job.id);
            return 3;
        }
        apply_batch_options(&mut parsed.command, batch_flags, deterministic);
        commands.push((job.id, parsed.command));
    }
    let execute = |(id, command)| {
        let _deadline_guard = sv_smt::enter_job_deadline(resolved_job_timeout);
        let start = std::time::Instant::now();
        BatchJobResult {
            id,
            exit_code: dispatch_command(command),
            elapsed_ms: if deterministic {
                0
            } else {
                start.elapsed().as_millis() as u64
            },
        }
    };
    let results: Vec<_> = if ordered || commands.len() < 2 {
        commands.into_iter().map(execute).collect()
    } else {
        use rayon::prelude::*;
        let heavy_threshold = batch_heavy_threshold_bytes();
        let (heavy, light): (Vec<_>, Vec<_>) = commands
            .into_iter()
            .enumerate()
            .partition(|(_, (_, command))| classify_command_input_bytes(command) > heavy_threshold);
        let mut indexed_results = Vec::with_capacity(light.len() + heavy.len());
        for (jobs, limit) in [(light, workers), (heavy, (workers / 4).clamp(1, 2))] {
            let threads = limit.min(jobs.len());
            if threads <= 1 {
                indexed_results.extend(jobs.into_iter().map(|(i, job)| (i, execute(job))));
            } else {
                let pool = match rayon::ThreadPoolBuilder::new()
                    .stack_size(8 << 20)
                    .num_threads(threads)
                    .build()
                {
                    Ok(pool) => pool,
                    Err(e) => {
                        eprintln!("could not start batch workers: {e}");
                        return 2;
                    }
                };
                let phase: Vec<_> = pool.install(|| {
                    jobs.into_par_iter()
                        .map(|(i, job)| (i, execute(job)))
                        .collect()
                });
                indexed_results.extend(phase);
            }
        }
        indexed_results.sort_by_key(|(idx, _)| *idx);
        indexed_results.into_iter().map(|(_, res)| res).collect()
    };
    let summary = BatchSummary {
        total_jobs: results.len(),
        total_elapsed_ms: if deterministic {
            0
        } else {
            t_all.elapsed().as_millis() as u64
        },
        jobs: results,
    };
    if let Some(out_p) = summary_out {
        if let Some(parent) = out_p.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    eprintln!("create_dir_all: {e}");
                    return 2;
                }
            }
        }
        match to_canonical_json_string(&summary) {
            Ok(js) => {
                if let Err(e) = std::fs::write(out_p, js.as_bytes()) {
                    eprintln!("write batch summary: {e}");
                    return 2;
                }
            }
            Err(e) => {
                eprintln!("serialize batch summary: {e}");
                return 2;
            }
        }
    }
    0
}
