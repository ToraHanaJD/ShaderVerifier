pub(super) mod report;
mod schedule;
use super::*;
use rayon::prelude::*;
pub(super) use schedule::worker;
use schedule::{Dedup, Prepared};
use serde_json::{json, Value};
use std::time::Duration;
use std::{ffi::OsString, fs, num::NonZeroUsize};
use sv_engines::*;

#[derive(Debug, Subcommand)]
pub(super) enum EngineCommand {
    /// Show registered adapters, backend formats and default domain contracts.
    ListEngines,
    /// Scan, compile and verify an engine dump or a manifest.
    VerifyEngine(Verify),
    /// Verify an Unreal Engine dump.
    #[command(mut_arg("engine", |arg| arg.required(false).default_value("ue")))]
    VerifyUeDump(Verify),
    /// Match dumps and run validation and Pass 4 on corresponding entries.
    CompareEngine(Compare),
    /// Compare two Unreal Engine dumps.
    #[command(mut_arg("engine", |arg| arg.required(false).default_value("ue")))]
    CompareUeDumps(Compare),
}

#[derive(Debug, Args)]
pub(super) struct Verify {
    #[arg(long)]
    dump_dir: PathBuf,
    #[command(flatten)]
    options: Options,
    /// Comma-separated selection (default pass1,pass2,pass3).
    #[arg(long)]
    passes: Option<String>,
}

#[derive(Debug, Args)]
pub(super) struct Compare {
    #[arg(long)]
    old_dump: PathBuf,
    #[arg(long)]
    new_dump: PathBuf,
    #[command(flatten)]
    comparison: Comparison,
    #[command(flatten)]
    options: Options,
}

#[derive(Debug, Args)]
pub(super) struct Options {
    #[command(flatten)]
    pipeline: pipeline::Inputs,
    /// Registered engine or alias. See list-engines.
    #[arg(long)]
    engine: EngineKind,
    /// Optional UE installation containing Engine/Shaders.
    #[arg(long)]
    engine_root: Option<PathBuf>,
    #[arg(long)]
    profile: Option<String>,
    /// Assume read-only static SRVs and writable UAVs use disjoint storage.
    #[arg(long)]
    assume_disjoint_srv_uav: bool,
    #[arg(long, alias = "contracts")]
    contract: Vec<PathBuf>,
    /// Merge equivalent jobs using the final module, entry and effective contract.
    #[arg(long, value_enum, default_value = "auto")]
    dedup: Dedup,
    /// Select logical names or relative paths. Multiple patterns are alternatives.
    #[arg(long)]
    filter: Vec<String>,
    #[arg(long)]
    max_jobs: Option<NonZeroUsize>,
    /// Hard wall-clock budget per job, including both compilation and verification.
    #[arg(long)]
    job_timeout_ms: Option<std::num::NonZeroU64>,
    /// Only UE DXC commands with a target and entry (libraries can use -exports).
    #[arg(long)]
    dxc_only: bool,
    /// Verify this DXR library export on both sides of a comparison.
    #[arg(long)]
    export: Option<String>,
    /// Local macro header for UE sources with includes. Ignored for expanded dumps.
    #[arg(long, value_name = "FILE")]
    ue_prelude: Option<PathBuf>,
    /// Map virtual paths such as /Engine/Generated/ to a local header directory.
    #[arg(long, value_name = "PREFIX=HOST_DIR")]
    virtual_mount: Vec<String>,
    #[arg(long, value_name = "KEY[=VAL]")]
    extra_define: Vec<String>,
    #[arg(long, value_name = "DIR")]
    extra_include: Vec<PathBuf>,
    #[arg(long, default_value = "sv-results")]
    out_dir: PathBuf,
    #[arg(long)]
    summary_out: Option<PathBuf>,
    /// SARIF 2.1.0 for code scanning.
    #[arg(long)]
    sarif_out: Option<PathBuf>,
    /// Markdown summary and counterexamples.
    #[arg(long)]
    md_out: Option<PathBuf>,
    /// Save portable SMT queries for independent replay.
    #[arg(long, visible_alias = "smt-out-dir")]
    export_smt_dir: Option<PathBuf>,
    #[arg(long,default_value_t=NonZeroUsize::MIN)]
    jobs: NonZeroUsize,
    /// Compile HLSL to SPIR-V (automatic for SF_VULKAN_*).
    #[arg(long)]
    spirv: bool,
}

#[derive(Debug, Args)]
pub(super) struct Comparison {
    /// UE installation for the old dump (defaults to --engine-root).
    #[arg(long)]
    old_engine_root: Option<PathBuf>,
    /// UE installation for the new dump (defaults to --engine-root).
    #[arg(long)]
    new_engine_root: Option<PathBuf>,
    #[arg(long, value_enum)]
    cbv_mode: Option<CliCbvMode>,
    #[arg(long)]
    cbv_bindings: Option<PathBuf>,
    #[arg(long,value_parser=["canonical_equal","disallow_nan"])]
    nan_rule: Option<String>,
    #[arg(long,value_parser=["exact_sign","disallow_inf"])]
    inf_rule: Option<String>,
}

pub(super) fn list() -> i32 {
    for adapter in EngineRegistry::new().iter() {
        let i = adapter.info();
        let contracts = adapter.default_domain_contract_paths(Path::new(""));
        println!(
            "{}\t{}\t{:?}\t{:?}\tprofile={}\tcontracts={}",
            i.kind,
            i.name,
            i.support,
            i.frontends,
            i.default_profile.unwrap_or("-"),
            contracts
                .iter()
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .collect::<Vec<_>>()
                .join(",")
        );
    }
    0
}

fn workspace() -> PathBuf {
    let candidates = [
        std::env::current_dir().ok(),
        std::env::current_exe().ok(),
        std::env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from),
    ];
    for start in candidates.into_iter().flatten() {
        for root in start.ancestors() {
            if root.join("profiles/ue5-default.json").is_file() && root.join("engines/ue").is_dir()
            {
                return root.to_owned();
            }
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."))
}

// Engine presets describe many optional built-ins. Only select clauses for
// symbols declared in this export. Explicit user contracts are never reduced.
fn scope_defaults(
    dc: &mut DomainContract,
    a: &CompiledArtifact,
    stage: ShaderStage,
) -> Result<(), EngineError> {
    let mut names = BTreeSet::new();
    if a.kind == ShaderArtifactKind::Gles {
        let module = GlesModule::from_file(&a.path, stage)
            .map_err(|e| EngineError::Invalid(e.to_string()))?;
        names.extend(
            module
                .globals
                .into_iter()
                .filter(|g| g.storage == "uniform")
                .map(|g| g.name),
        );
        names.extend(
            module
                .blocks
                .into_iter()
                .filter(|b| b.storage == "uniform")
                .flat_map(|b| b.fields.into_iter().map(|f| f.name)),
        );
    } else {
        let text = fs::read_to_string(&a.path)?;
        names.extend(
            text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .map(String::from),
        );
    }
    let declared = |id: &str| names.contains(id.split('.').next().unwrap_or_default());
    dc.symbols.retain(|s| declared(&s.name));
    dc.vacuity_guard
        .canonical_witness
        .retain(|k, _| declared(k));
    dc.contracts.retain(|c| {
        let mut ids = BTreeSet::new();
        if let Ok(expr) = parse_contract_expr(&c.expression) {
            collect_expr_idents(&expr, &mut ids);
        }
        ids.iter().all(|id| declared(id))
    });
    Ok(())
}

struct Run<'a> {
    adapter: &'a dyn EngineAdapter,
    ctx: CompileContext,
    rhs_ctx: CompileContext,
    profile: Option<String>,
    verification_options: String,
    assume_disjoint_srv_uav: bool,
    pipeline: pipeline::Contracts,
    contracts: Vec<DomainContract>,
    defaults: usize,
    timeout: Option<Duration>,
    passes: Option<String>,
    compare: Option<Comparison>,
    export_smt_dir: Option<PathBuf>,
    default_contract: bool,
    export: Option<String>,
}
type Job = (ShaderDumpEntry, Option<ShaderDumpEntry>);

impl Run<'_> {
    fn bind(
        &self,
        a: &CompiledArtifact,
        b: Option<&CompiledArtifact>,
        stage: ShaderStage,
        dir: &Path,
    ) -> Result<Option<(PathBuf, String)>, EngineError> {
        use ShaderArtifactKind::*;
        if self.contracts.is_empty() {
            return Ok(None);
        }
        // View uniforms are not a shader table. Preserve explicit layers
        // unchanged, and do not attach unrelated raster defaults to DXR/MS/AS.
        let mut layers = if a.kind == Dxil && stage.is_frontier() {
            self.contracts[self.defaults..].to_vec()
        } else {
            self.contracts.clone()
        };
        if layers.is_empty() {
            return Ok(None);
        }
        if matches!(a.kind, Gles | Msl) {
            for dc in &mut layers[..self.defaults] {
                scope_defaults(dc, a, stage)?;
            }
        }
        for dc in &mut layers {
            for symbol in &mut dc.symbols {
                if symbol.binding_source.is_none() {
                    let binding = a.uniform_bindings.get(&symbol.name);
                    if b.is_none_or(|right| right.uniform_bindings.get(&symbol.name) == binding) {
                        symbol.binding_source = binding.cloned();
                    }
                }
            }
        }
        let dc =
            merge_domain_contracts(&layers).map_err(|e| EngineError::Invalid(e.to_string()))?;
        let hash = dc
            .canonical_sha256()
            .map_err(|e| EngineError::Invalid(e.to_string()))?;
        let path = dir.join("bound_contract.json");
        fs::write(&path, serde_json::to_vec_pretty(&dc)?)?;
        Ok(Some((path, hash)))
    }

    fn verify(
        &self,
        (entry, rhs): &Job,
        dir: &Path,
        prepared: &Prepared,
    ) -> Result<(i32, Value), EngineError> {
        use ShaderArtifactKind::*;
        let a = &prepared.a;
        let b = &prepared.b;
        let (command, input, compare) = match a.kind {
            Dxil => ("verify-dxil", "--dxil", "--compare-dxil"),
            Dxbc => ("verify-dxbc", "--dxbc", "--compare-dxbc"),
            Spirv => ("verify-spirv", "--spv", "--compare-spv"),
            Msl => ("verify-msl", "--msl", "--compare-msl"),
            Gles => ("verify-gles", "--gles", "--compare-gles"),
            _ => return Err(EngineError::Invalid("source needs compilation".into())),
        };
        let receipt = dir.join("receipt.json");
        let mut args: Vec<OsString> = vec![
            "shader-verifier".into(),
            command.into(),
            input.into(),
            a.path.clone().into(),
        ];
        let mut add = |name: &str, value: &std::ffi::OsStr| {
            args.push(name.into());
            args.push(value.into())
        };
        add("--receipt-out", receipt.as_os_str());
        // Give each worker the normalized snapshots used for deduplication.
        if let Some(caps) = &self.pipeline.caps {
            let path = dir.join("capabilities.json");
            fs::write(&path, serde_json::to_vec(caps)?)?;
            add("--capabilities", path.as_os_str());
        }
        if let Some(pso) = &self.pipeline.pso {
            let path = dir.join("pipeline_state.json");
            fs::write(&path, serde_json::to_vec(pso)?)?;
            add("--pipeline-state", path.as_os_str());
        }
        if let Some(root) = &self.export_smt_dir {
            add("--export-smt-dir", root.join(&entry.entry_id).as_os_str());
        }
        if let Some(v) = &self.passes {
            add("--passes", v.as_ref())
        }
        if let Some(v) = &self.profile {
            add("--profile", v.as_ref())
        }
        if let Some(name) = &self.export {
            if a.kind != Dxil
                || entry.stage != ShaderStage::Lib
                || rhs.as_ref().is_some_and(|e| e.stage != ShaderStage::Lib)
            {
                return Err(EngineError::Invalid(
                    "--export requires DXIL libraries".into(),
                ));
            }
            add("--export", name.as_ref());
        }
        if let Some((path, _)) = &prepared.contract {
            add("--contracts", path.as_os_str());
        }
        if a.kind == Gles {
            add("--stage", entry.stage.as_str().as_ref())
        }
        if a.kind == Spirv {
            add("--entry", entry.entry_point.as_ref());
            if let Some(map) = &a.sourcemap {
                add("--sourcemap", map.as_os_str())
            }
        }
        if let (Some(b), Some(c)) = (&b, &self.compare) {
            add(compare, b.path.as_os_str());
            if a.kind == Spirv {
                if let Some(map) = &b.sourcemap {
                    add("--compare-sourcemap", map.as_os_str())
                }
            }
            if (a.kind != Dxil && c.cbv_bindings.is_some())
                || (!matches!(a.kind, Dxil | Spirv)
                    && (c.cbv_mode.is_some()
                        || c.cbv_bindings.is_some()
                        || c.nan_rule.is_some()
                        || c.inf_rule.is_some()))
            {
                return Err(EngineError::Invalid(
                    "unsupported comparison overrides for this backend".into(),
                ));
            }
            if let Some(mode) = c.cbv_mode.and_then(|v| v.to_possible_value()) {
                add("--cbv-mode", mode.get_name().as_ref());
            }
            if let Some(v) = &c.cbv_bindings {
                add("--cbv-bindings", v.as_os_str())
            }
            if let Some(v) = &c.nan_rule {
                add("--nan-rule", v.as_ref())
            }
            if let Some(v) = &c.inf_rule {
                add("--inf-rule", v.as_ref())
            }
        }
        if self.assume_disjoint_srv_uav {
            args.push("--assume-disjoint-srv-uav".into());
        }
        let mut artifacts = self.pipeline.hashes.clone();
        if let Some(mapping) = &prepared.alignment {
            artifacts.insert("reflected_cbv".into(), serde_json::to_string(mapping)?);
        }
        for (prefix, ctx) in [("", &self.ctx), ("compare_", &self.rhs_ctx)] {
            if !prefix.is_empty() && b.is_none() {
                continue;
            }
            for (key, path) in [
                ("engine_root", &ctx.engine_root),
                ("dxc", &ctx.tools.dxc_bin),
                ("dxil_dll", &ctx.tools.dxil_dll),
            ] {
                if let Some(p) = path {
                    artifacts.insert(format!("{prefix}{key}"), p.to_string_lossy().into_owned());
                }
            }
        }
        if self.contracts.len() > 1 {
            artifacts.insert("merged_domains".into(), self.contracts.len().to_string());
        }
        if matches!(entry.artifact_kind, Wgsl | GlslSource) && a.kind == Spirv {
            if self.default_contract {
                artifacts.insert("engine_default_contract".into(), "true".into());
            }
            artifacts.insert("naga_source".into(), format!("{:?}", entry.artifact_kind));
        }
        artifacts.insert("engine".into(), self.adapter.info().kind.to_string());
        artifacts.insert("logical_name".into(), entry.logical_name.clone());
        for (prefix, source, product) in [
            ("", Some(entry), Some(a)),
            ("compare_", rhs.as_ref(), b.as_ref()),
        ] {
            if let (Some(e), Some(p)) = (source, product) {
                artifacts.insert(format!("{prefix}entry_id"), e.entry_id.clone());
                artifacts.insert(format!("{prefix}entry_point"), e.entry_point.clone());
                if !e.exports.is_empty() {
                    artifacts.insert(format!("{prefix}dxc_exports"), e.exports.join(";"));
                }
                if let Some(map) = &p.sourcemap {
                    artifacts.insert(
                        format!("{prefix}engine_sourcemap"),
                        map.display().to_string(),
                    );
                    artifacts.insert(
                        format!("{prefix}engine_sourcemap_sha256"),
                        sha256_file(map).map_err(|e| EngineError::Invalid(e.to_string()))?,
                    );
                }
                if let Some(path) = &e.source_path {
                    artifacts.insert(
                        format!("{prefix}engine_source_sha256"),
                        sha256_file(path).map_err(|e| EngineError::Invalid(e.to_string()))?,
                    );
                }
            }
        }
        let code = self.backend(args, artifacts, prepared)?;
        if !receipt.is_file() {
            return Err(EngineError::Compile(format!(
                "backend exited {code} without a receipt"
            )));
        }
        let doc: Value = serde_json::from_slice(&fs::read(&receipt)?)?;
        Ok((
            code,
            json!({"receipt":receipt,"verdict":doc["verdict"],"artifact":a,"compare_artifact":b}),
        ))
    }
}

pub(super) fn dispatch(command: EngineCommand) -> i32 {
    use EngineCommand::*;
    match command {
        ListEngines => list(),
        VerifyEngine(job) | VerifyUeDump(job) => run(job.options, job.dump_dir, None, job.passes),
        CompareEngine(job) | CompareUeDumps(job) => run(
            job.options,
            job.old_dump,
            Some((job.new_dump, job.comparison)),
            None,
        ),
    }
}

fn run(
    options: Options,
    old: PathBuf,
    new: Option<(PathBuf, Comparison)>,
    passes: Option<String>,
) -> i32 {
    match execute(options, old, new, passes) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("engine: {e}");
            3
        }
    }
}

fn execute(
    options: Options,
    old: PathBuf,
    new: Option<(PathBuf, Comparison)>,
    passes: Option<String>,
) -> Result<i32, EngineError> {
    let pipeline = options
        .pipeline
        .load()
        .map_err(|e| EngineError::Invalid(e.to_string()))?;
    if options.engine != EngineKind::Unreal
        && (options.dxc_only
            || options.engine_root.is_some()
            || options.ue_prelude.is_some()
            || !options.virtual_mount.is_empty()
            || !options.extra_define.is_empty()
            || !options.extra_include.is_empty()
            || new
                .as_ref()
                .is_some_and(|(_, c)| c.old_engine_root.is_some() || c.new_engine_root.is_some()))
    {
        return Err(EngineError::Invalid(
            "UE roots, --ue-prelude, --dxc-only, virtual mounts, extra defines and includes require --engine ue"
                .into(),
        ));
    }
    let registry = EngineRegistry::new();
    let adapter = registry
        .get(options.engine)
        .ok_or_else(|| EngineError::Invalid("unknown engine".into()))?;
    let root = workspace();
    let out_dir = std::path::absolute(&options.out_dir)?;
    let summary = options
        .summary_out
        .unwrap_or_else(|| out_dir.join("summary.json"));
    let opts = DiscoverOptions {
        exclude_dir: Some(out_dir.clone()),
        dxc_only: options.dxc_only,
        filter: options.filter,
    };
    let profile = options
        .profile
        .or_else(|| std::env::var("SV_PROFILE").ok().filter(|s| !s.is_empty()))
        .or_else(|| {
            adapter
                .info()
                .default_profile
                .map(|p| root.join(p).to_string_lossy().into_owned())
        });
    let loaded = profile
        .as_deref()
        .map(load_engine_profile)
        .transpose()
        .map_err(|e| EngineError::Invalid(e.to_string()))?;
    let preset = loaded.as_ref().map(|p| &p.0);
    let mut ue = ue::CompileOptions {
        prelude: options.ue_prelude,
        ..Default::default()
    };
    if let Some(profile) = preset {
        ue.virtual_mounts.clone_from(&profile.virtual_mounts);
        ue.extra_defines.clone_from(&profile.extra_defines);
        ue.extra_includes.clone_from(&profile.extra_includes);
    }
    for mount in &options.virtual_mount {
        let (prefix, dir) = mount
            .split_once('=')
            .ok_or_else(|| EngineError::Invalid("expected PREFIX=HOST_DIR".into()))?;
        if ue
            .virtual_mounts
            .insert(prefix.into(), dir.into())
            .is_some()
        {
            return Err(EngineError::Invalid(format!(
                "duplicate virtual mount {prefix}"
            )));
        }
    }
    ue.extra_defines.extend(options.extra_define);
    ue.extra_includes.extend(options.extra_include);
    if options.engine != EngineKind::Unreal
        && (!ue.virtual_mounts.is_empty()
            || !ue.extra_defines.is_empty()
            || !ue.extra_includes.is_empty())
    {
        return Err(EngineError::Invalid(
            "UE profile overrides require --engine ue".into(),
        ));
    }
    ue.validate()?;
    let resolve_tools = |engine: &Option<PathBuf>| -> Result<ResolvedToolchain, EngineError> {
        let mut tools = ResolvedToolchain::resolve(preset, &ToolOverrides::default());
        if let Some(engine) = engine {
            if !engine.join("Engine/Shaders").is_dir() {
                return Err(EngineError::Invalid("missing Engine/Shaders".into()));
            }
            if std::env::var_os("SV_DXC_BIN").is_none()
                && preset.is_none_or(|p| p.tool_paths.dxc_bin.is_none())
            {
                // Prefer the compiler shipped with the external validator. Arbitrary
                // DXC/validator mixes can emit metadata newer than dxil.dll supports.
                let paired = tools.dxil_dll.as_ref().map(|p| p.with_file_name("dxc.exe"));
                let bundled =
                    engine.join("Engine/Binaries/ThirdParty/ShaderConductor/Win64/dxc.exe");
                // An MCP caller may supply include roots but never a compiler.
                if std::env::var_os("SV_DISABLE_ENGINE_TOOLS").is_none()
                    && bundled.is_file()
                    && bundled.with_file_name("dxil.dll").is_file()
                    && bundled.with_file_name("dxcompiler.dll").is_file()
                    && std::env::var_os("SV_DXIL_DLL").is_none()
                    && preset.is_none_or(|p| p.tool_paths.dxil_dll.is_none())
                {
                    tools.dxil_dll = Some(bundled.with_file_name("dxil.dll"));
                    tools.dxcompiler_dll = Some(bundled.with_file_name("dxcompiler.dll"));
                    tools.dxc_bin = Some(bundled);
                } else {
                    tools.dxc_bin = paired.filter(|p| p.is_file()).or(tools.dxc_bin);
                }
            }
        }
        Ok(tools)
    };
    let old_engine = new
        .as_ref()
        .and_then(|(_, c)| c.old_engine_root.clone())
        .or_else(|| options.engine_root.clone());
    let new_engine = new
        .as_ref()
        .and_then(|(_, c)| c.new_engine_root.clone())
        .or(options.engine_root);
    let tools = resolve_tools(&old_engine)?;
    let rhs_tools = resolve_tools(&new_engine)?;
    if let Some((_, c)) = &new {
        if matches!(c.cbv_mode, Some(CliCbvMode::Reflected))
            && (options.engine != EngineKind::Unreal || c.cbv_bindings.is_some() || options.spirv)
        {
            return Err(EngineError::Invalid(
                "reflected requires UE DXIL without manual CBV bindings".into(),
            ));
        }
    }
    let default_contract = options.contract.is_empty();
    let mut paths = adapter.default_domain_contract_paths(&root);
    let defaults = paths.len();
    paths.extend(options.contract);
    let mut contracts = Vec::new();
    for path in &paths {
        if let (Some(dc), _) = load_contract_checked(Some(path)).map_err(EngineError::Invalid)? {
            contracts.push(dc);
        }
    }
    if !contracts.is_empty() {
        merge_domain_contracts(&contracts).map_err(|e| EngineError::Invalid(e.to_string()))?;
    }
    let timeout = options
        .job_timeout_ms
        .map(|n| n.get())
        .or_else(|| {
            std::env::var("SV_JOB_TIMEOUT_MS")
                .ok()?
                .parse()
                .ok()
                .filter(|n| *n > 0)
        })
        .map(Duration::from_millis);
    let selected = parse_passes(passes.as_deref(), new.is_some()).map_err(EngineError::Invalid)?;
    if new.is_none() && selected.contains("pass4") {
        return Err(EngineError::Invalid("use compare-engine for pass4".into()));
    }
    let mut keys = BTreeSet::new();
    for path in [
        Some(&summary),
        options.sarif_out.as_ref(),
        options.md_out.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        let key = batch_path_key(path);
        if keys
            .iter()
            .any(|k: &PathBuf| key.starts_with(k) || k.starts_with(&key))
            || key == batch_path_key(&out_dir)
            || paths.iter().any(|p| batch_path_key(p) == key)
            || loaded.as_ref().is_some_and(|p| batch_path_key(&p.2) == key)
        {
            return Err(EngineError::Invalid(
                "conflicting report or configuration paths".into(),
            ));
        }
        for input in std::iter::once(&old).chain(new.as_ref().map(|p| &p.0)) {
            let root = batch_path_key(input);
            if root.starts_with(&key)
                || root.starts_with(batch_path_key(&out_dir))
                || key == batch_path_key(&input.join("manifest.json"))
                || (key.starts_with(&root)
                    && !key.starts_with(batch_path_key(&out_dir))
                    && path
                        .extension()
                        .is_none_or(|s| !matches!(s.to_str(), Some("json" | "sarif" | "md"))))
            {
                return Err(EngineError::Invalid(
                    "output conflicts with input dump".into(),
                ));
            }
        }
        keys.insert(key);
    }
    let discover = |path: &Path| adapter.discover_dumps(path, &opts);
    let left = discover(&old)?;
    let mut jobs: Vec<Job> = vec![];
    let mut only_old = vec![];
    let mut only_new = vec![];
    let compare = if let Some((path, comparison)) = new {
        let right = discover(&path)?;
        for pair in adapter.pair_dumps(&left, &right) {
            match pair {
                DumpComparisonPair::Matched { old, new } => jobs.push((old, Some(*new))),
                DumpComparisonPair::OnlyInOld { old } => only_old.push(old),
                DumpComparisonPair::OnlyInNew { new } => only_new.push(new),
            }
        }
        Some(comparison)
    } else {
        jobs.extend(left.entries.into_iter().map(|entry| (entry, None)));
        None
    };
    if let Some(limit) = options.max_jobs {
        jobs.truncate(limit.get());
    }
    if jobs.iter().any(|(entry, rhs)| {
        keys.iter().any(|key| {
            key.starts_with(batch_path_key(&out_dir.join(&entry.entry_id)))
                || std::iter::once(entry)
                    .chain(rhs.iter())
                    .flat_map(|e| [&e.source_path, &e.binary_path])
                    .flatten()
                    .any(|p| batch_path_key(p) == *key)
        })
    }) {
        return Err(EngineError::Invalid(
            "summary conflicts with job artifacts".into(),
        ));
    }
    fs::create_dir_all(&out_dir)?;
    let ctx = CompileContext {
        workspace_root: root,
        engine_root: old_engine,
        out_dir: out_dir.clone(),
        tools,
        spirv: options.spirv,
        ue,
    };
    // These settings are fixed for a batch. Include their semantic values
    // once so reported fingerprints are meaningful across CLI invocations.
    let overrides = compare.as_ref();
    let bindings_digest = overrides
        .and_then(|c| c.cbv_bindings.as_deref())
        .map(sha256_file)
        .transpose()
        .map_err(|e| EngineError::Invalid(e.to_string()))?;
    let verification_options = sha256_hex(&serde_json::to_vec(&(
        env!("CARGO_PKG_VERSION"),
        options.engine,
        &selected,
        &options.export,
        loaded.as_ref().map(|p| &p.1),
        options.assume_disjoint_srv_uav
            || preset.and_then(|p| p.disjoint_static_srv_uav) == Some(true)
            || contracts
                .iter()
                .any(|dc| dc.disjoint_static_srv_uav == Some(true)),
        overrides
            .and_then(|c| c.cbv_mode)
            .and_then(|mode| mode.to_possible_value())
            .map(|mode| mode.get_name().to_owned()),
        bindings_digest,
        overrides.and_then(|c| c.nan_rule.as_ref()),
        overrides.and_then(|c| c.inf_rule.as_ref()),
    ))?);
    let verification_options = if pipeline.hashes.is_empty() {
        verification_options
    } else {
        sha256_hex(&serde_json::to_vec(&(
            verification_options,
            &pipeline.hashes,
        ))?)
    };
    let run = Run {
        pipeline,
        verification_options,
        assume_disjoint_srv_uav: options.assume_disjoint_srv_uav,
        adapter,
        rhs_ctx: CompileContext {
            engine_root: new_engine,
            tools: rhs_tools,
            ..ctx.clone()
        },
        ctx,
        profile,
        contracts,
        defaults,
        timeout,
        default_contract,
        export_smt_dir: options.export_smt_dir,
        export: options.export,
        passes,
        compare,
    };
    let (results, candidates) = run.schedule(&jobs, options.jobs.get(), options.dedup)?;
    let deduplicated = results
        .iter()
        .filter(|(_, job)| job["dedup_of"].is_string())
        .count();
    let unique_verified = results
        .iter()
        .filter(|(_, j)| !j["dedup_of"].is_string() && j["verification_started"] == true)
        .count();
    let mut code = results.iter().map(|r| r.0).max().unwrap_or(2);
    if !only_old.is_empty() || !only_new.is_empty() {
        code = code.max(2)
    }
    let jobs: Vec<_> = results.into_iter().map(|r| r.1).collect();
    let doc = json!({"schema_version":"engine_summary.v1","engine":options.engine,"exit_code":code,
        "total_entries":jobs.len(), "unique_verified":unique_verified, "deduplicated":deduplicated,
        "dedup":options.dedup,"output_hash_candidates":candidates,
        "job_timeout_ms":timeout.map(|d|d.as_millis()),"dxc":run.ctx.tools.dxc_bin,
        "engine_root":run.ctx.engine_root,"compare_engine_root":run.rhs_ctx.engine_root,
        "compare_dxc":run.rhs_ctx.tools.dxc_bin,
        "total_jobs":jobs.len(),"matched":if run.compare.is_some(){jobs.len()}else{0},
        "only_in_old":only_old,"only_in_new":only_new,"jobs":jobs});
    if let Some(p) = summary.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(p)?
    }
    fs::write(&summary, serde_json::to_vec_pretty(&doc)?)?;
    report::write(
        &doc,
        options.sarif_out.as_deref(),
        options.md_out.as_deref(),
    )?;
    println!(
        "engine={} jobs={} only_in_old={} only_in_new={} exit_code={} summary={}",
        options.engine,
        jobs.len(),
        only_old.len(),
        only_new.len(),
        code,
        summary.display()
    );
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn general_commands_require_an_engine_and_reject_ue_only_options() {
        for args in [
            vec!["sv", "verify-engine", "--dump-dir", "in"],
            vec!["sv", "compare-engine", "--old-dump", "a", "--new-dump", "b"],
        ] {
            assert_eq!(
                Cli::try_parse_from(args).unwrap_err().kind(),
                clap::error::ErrorKind::MissingRequiredArgument
            );
        }
        let cli = Cli::try_parse_from([
            "sv",
            "verify-engine",
            "--engine",
            "generic",
            "--dump-dir",
            "in",
            "--engine-root",
            "unused",
        ])
        .unwrap();
        let Commands::Engine(EngineCommand::VerifyEngine(job)) = cli.command else {
            panic!("expected verification")
        };
        assert!(execute(job.options, job.dump_dir, None, None)
            .unwrap_err()
            .to_string()
            .contains("--engine ue"));
    }

    #[test]
    fn aliases_default_to_ue_and_reject_bad_parameters() {
        for args in [
            vec!["sv", "verify-ue-dump", "--dump-dir", "in"],
            vec![
                "sv",
                "compare-ue-dumps",
                "--old-dump",
                "a",
                "--new-dump",
                "b",
            ],
        ] {
            match Cli::try_parse_from(args).unwrap().command {
                Commands::Engine(
                    EngineCommand::VerifyUeDump(Verify { options, .. })
                    | EngineCommand::CompareUeDumps(Compare { options, .. }),
                ) => assert_eq!(options.engine, EngineKind::Unreal),
                _ => panic!("expected an engine job"),
            }
        }
        assert!(Cli::try_parse_from([
            "sv",
            "verify-engine",
            "--engine",
            "missing",
            "--dump-dir",
            "x"
        ])
        .is_err());
        assert!(
            Cli::try_parse_from(["sv", "verify-ue-dump", "--jobs", "0", "--dump-dir", "x"])
                .is_err()
        );
    }
}
