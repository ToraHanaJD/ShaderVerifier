//! Deterministic two-stage grouping. Each supervised phase consumes the same
//! per-job budget. Time spent in the queue for the other phase is excluded.
use super::*;
use serde::{Deserialize, Serialize};
use std::{process::Command, time::Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Dedup {
    Auto,
    Hash,
    Bytecode,
    Off,
}

type Outcome = (i32, Value);
type Metadata = BTreeMap<String, String>;
const COMPILE: &str = "__sv_engine_compile";
const VERIFY: &str = "__sv_engine_verify";

pub(super) struct Prepared {
    pub a: CompiledArtifact,
    pub b: Option<CompiledArtifact>,
    pub contract: Option<(PathBuf, String)>,
    pub alignment: Option<ue::Alignment>,
    fingerprint: String,
    elapsed: Duration,
}

fn digest(path: &Path) -> Result<String, EngineError> {
    sha256_file(path).map_err(|e| EngineError::Invalid(e.to_string()))
}

// OutputHash is a UE cache hint, not an attestation of the current source.
// Different inputs in one hash bucket must go through compilation independently.
fn input_fingerprint(entry: &ShaderDumpEntry) -> Result<Option<String>, EngineError> {
    let Some(path) = entry.binary_path.as_ref().or(entry.source_path.as_ref()) else {
        return Ok(None);
    };
    if entry.binary_path.is_none()
        && !(entry.artifact_kind == ShaderArtifactKind::HlslSource && entry.preprocessed)
    {
        return Ok(None);
    }
    if entry.binary_path.is_none() {
        let text = fs::read_to_string(path)?;
        if ["__FILE__", "__DATE__", "__TIME__", "#include", "##"]
            .iter()
            .any(|s| text.contains(s))
            || text.lines().any(|s| {
                s.trim_start()
                    .strip_prefix('#')
                    .is_some_and(|t| t.trim_start().starts_with("include"))
            })
        {
            return Ok(None);
        }
    }
    let source = entry.source_path.as_deref().map(digest).transpose()?;
    Ok(Some(sha256_hex(&serde_json::to_vec(&(
        digest(path)?,
        source,
        entry.artifact_kind,
        entry.stage,
        &entry.entry_point,
        &entry.exports,
        &entry.shader_model,
        &entry.platform,
        &entry.variant_tags,
        &entry.dxc_flags,
        entry.binary_path.as_ref().and_then(|p| p.file_stem()),
    ))?)))
}

fn module_key(
    e: &ShaderDumpEntry,
    a: &CompiledArtifact,
    variant_sensitive: bool,
) -> Result<Value, EngineError> {
    Ok(json!([
        e.artifact_kind,
        a.kind,
        digest(&a.path)?,
        e.stage,
        e.entry_point,
        e.exports,
        variant_sensitive.then(|| a.path.file_stem().and_then(|v| v.to_str()))
    ]))
}

#[derive(Serialize, Deserialize)]
struct CompileRequest {
    kind: EngineKind,
    ctx: CompileContext,
    entry: ShaderDumpEntry,
    extracted: Option<String>,
}

fn compile_worker() -> Result<i32, EngineError> {
    let mut req: CompileRequest = serde_json::from_reader(std::io::stdin().lock())?;
    req.entry.extracted_source = req.extracted;
    let registry = EngineRegistry::new();
    let adapter = registry
        .get(req.kind)
        .ok_or_else(|| EngineError::Invalid("invalid worker engine".into()))?;
    match adapter.compile_if_needed(&req.entry, &req.ctx) {
        Ok(a) => {
            serde_json::to_writer(std::io::stdout().lock(), &a)?;
            Ok(0)
        }
        Err(EngineError::Validation {
            path,
            message,
            line,
            col,
        }) => {
            serde_json::to_writer(std::io::stdout().lock(), &(path, message, line, col))?;
            Ok(1)
        }
        Err(e) => Err(e),
    }
}

fn dispatch(
    args: impl IntoIterator<Item = OsString>,
    artifacts: Metadata,
) -> Result<i32, EngineError> {
    let args: Vec<_> = args.into_iter().collect();
    let unit = args
        .get(3)
        .and_then(|s| Path::new(s).file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("shader")
        .to_owned();
    let contract = args
        .windows(2)
        .find(|a| a[0] == "--contracts")
        .map(|a| PathBuf::from(&a[1]));
    let mut command = Cli::try_parse_from(args)
        .map_err(|e| EngineError::Invalid(e.to_string()))?
        .command;
    let common = match &mut command {
        Commands::VerifyDxil { common, .. }
        | Commands::VerifyDxbc { common, .. }
        | Commands::VerifySpirv { common, .. }
        | Commands::VerifyMsl { common, .. }
        | Commands::VerifyGles { common, .. } => common,
        _ => return Err(EngineError::Invalid("invalid verification worker".into())),
    };
    common.engine_artifacts = artifacts;
    if common.engine_artifacts.contains_key("merged_domains") {
        let (domain, hash) =
            load_contract_checked(contract.as_deref()).map_err(EngineError::Invalid)?;
        let profile = common.resolve_profile().map_err(EngineError::Invalid)?;
        let solver =
            SolverDispatcher::discover(common.to_solver_config(profile.as_ref().map(|p| &p.0)));
        let input =
            sv_passes::pass4_equiv::structural_vacuity(&unit, "engine.contracts", domain.as_ref())
                .map_err(|e| EngineError::Invalid(e.to_string()))?;
        let gate = UncheckedObligation::new("engine", "engine.contracts.vacuity", &unit)
            .audit_empty_opaque([]);
        match gate.verify_vacuity(&input, &solver) {
            Ok(_) => {}
            Err(Err(e)) => return Err(EngineError::Compile(e.to_string())),
            Err(Ok(failure)) => {
                let report = EvidenceReceipt::new(
                    unit,
                    ReceiptInputs {
                        ir_sha256: String::new(),
                        compare_ir_sha256: None,
                        contract_sha256: hash,
                        vacuity_checked: true,
                        vacuity_sat: None,
                        extra_artifacts: common.engine_artifacts.clone(),
                    },
                    "joint domain preflight",
                    vec![failure.into_receipt(vec![])],
                    false,
                );
                write_receipt(&common.receipt_out, &report).map_err(EngineError::Invalid)?;
                return Ok(report.verdict().exit_code());
            }
        }
    }
    Ok(dispatch_command(command))
}

fn worker_entry() -> Option<Result<i32, EngineError>> {
    let mut args = std::env::args_os();
    let exe = args.next()?;
    match args.next()?.to_str()? {
        COMPILE => Some(compile_worker()),
        VERIFY => Some(
            serde_json::from_reader(std::io::stdin().lock())
                .map_err(EngineError::from)
                .and_then(|metadata| {
                    let budget = std::env::var("SV_JOB_TIMEOUT_MS")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .map(Duration::from_millis);
                    let _guard = enter_job_deadline(budget);
                    dispatch(std::iter::once(exe).chain(args), metadata)
                }),
        ),
        _ => None,
    }
}

pub(crate) fn worker() -> Option<ExitCode> {
    Some(match worker_entry()? {
        Ok(n) => ExitCode::from(n as u8),
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(if matches!(e, EngineError::Invalid(_)) {
                3
            } else {
                2
            })
        }
    })
}

// The parent's hard deadline includes process startup, receipt serialization
// and worker teardown. Preserve already solved checks even when later ones
// hit their deadline. The remaining checks receive explicit TIMEOUT results.
fn worker_budget(remaining: Duration) -> Duration {
    remaining - (remaining / 20).min(Duration::from_secs(1))
}

fn bounded(
    cmd: &mut Command,
    input: Vec<u8>,
    remaining: Duration,
) -> Result<std::process::Output, EngineError> {
    if remaining.is_zero() {
        return Err(EngineError::Timeout);
    }
    cmd.env(
        "SV_JOB_TIMEOUT_MS",
        worker_budget(remaining).as_millis().max(1).to_string(),
    );
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        cmd.env("RAYON_NUM_THREADS", "2");
    }
    sv_ir::subprocess::run_bounded(cmd, input, remaining, 16 << 20)?.ok_or(EngineError::Timeout)
}

impl Run<'_> {
    fn compile(
        &self,
        context: &CompileContext,
        e: &ShaderDumpEntry,
        dir: PathBuf,
        start: Instant,
    ) -> Result<CompiledArtifact, EngineError> {
        let ctx = CompileContext {
            out_dir: dir,
            ..context.clone()
        };
        let Some(limit) = self.timeout else {
            return self.adapter.compile_if_needed(e, &ctx);
        };
        let mut cmd = Command::new(std::env::current_exe()?);
        cmd.arg(COMPILE);
        let req = CompileRequest {
            kind: self.adapter.info().kind,
            ctx,
            entry: e.clone(),
            extracted: e.extracted_source.clone(),
        };
        let output = bounded(
            &mut cmd,
            serde_json::to_vec(&req)?,
            limit.saturating_sub(start.elapsed()),
        )?;
        let error = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        match output.status.code() {
            Some(0) => Ok(serde_json::from_slice(&output.stdout)?),
            Some(1) => {
                let (path, message, line, col) = serde_json::from_slice(&output.stdout)?;
                Err(EngineError::Validation {
                    path,
                    message,
                    line,
                    col,
                })
            }
            Some(3) => Err(EngineError::Invalid(error)),
            _ => Err(EngineError::Compile(error)),
        }
    }

    pub(super) fn backend(
        &self,
        args: Vec<OsString>,
        artifacts: Metadata,
        prepared: &Prepared,
    ) -> Result<i32, EngineError> {
        let Some(limit) = self.timeout else {
            return dispatch(args, artifacts);
        };
        let mut cmd = Command::new(std::env::current_exe()?);
        cmd.arg(VERIFY).args(args.into_iter().skip(1));
        let output = bounded(
            &mut cmd,
            serde_json::to_vec(&artifacts)?,
            limit.saturating_sub(prepared.elapsed),
        )?;
        let code = output.status.code().unwrap_or(2);
        if code == 3 {
            return Err(EngineError::Invalid(
                String::from_utf8_lossy(&output.stderr).into_owned(),
            ));
        }
        if !output.stderr.is_empty() {
            eprintln!("{}", String::from_utf8_lossy(&output.stderr));
        }
        Ok(code)
    }

    fn prepare(&self, (entry, rhs): &Job, dir: &Path) -> Result<Prepared, EngineError> {
        let start = Instant::now();
        let mut a = self.compile(&self.ctx, entry, dir.join("old"), start)?;
        let mut b = rhs
            .as_ref()
            .map(|e| self.compile(&self.rhs_ctx, e, dir.join("new"), start))
            .transpose()?;
        if b.as_ref().is_some_and(|right| right.kind != a.kind) {
            return Err(EngineError::Invalid(
                "cannot compare different backend formats".into(),
            ));
        }
        let alignment = if matches!(
            self.compare.as_ref().and_then(|c| c.cbv_mode),
            Some(CliCbvMode::Reflected)
        ) {
            if a.kind != ShaderArtifactKind::Dxil {
                return Err(EngineError::Invalid("reflected requires DXIL".into()));
            }
            b.as_ref().map(|right| {
                ue::Alignment::from_fields(&a.reflected_fields, &right.reflected_fields)
            })
        } else {
            None
        };
        // Large UE layouts contain hundreds of padding and unrelated fields.
        // Persist only the names considered by the active domain layers.
        if a.kind == ShaderArtifactKind::Dxil {
            let names: BTreeSet<_> = self
                .contracts
                .iter()
                .flat_map(|dc| &dc.symbols)
                .map(|s| s.name.as_str())
                .collect();
            for product in std::iter::once(&mut a).chain(b.iter_mut()) {
                product.reflected_fields.clear();
                product
                    .uniform_bindings
                    .retain(|name, _| names.contains(name.as_str()));
            }
        }
        let contract = self.bind(&a, b.as_ref(), entry.stage, dir)?;
        let variant_sensitive = self.contracts.iter().flat_map(|c| &c.contracts).any(|c| {
            !c.applicable_variants.is_empty() && !c.applicable_variants.iter().any(|p| p == "*")
        });
        let old = module_key(entry, &a, variant_sensitive)?;
        let new = rhs
            .as_ref()
            .zip(b.as_ref())
            .map(|(e, a)| module_key(e, a, variant_sensitive))
            .transpose()?;
        let fingerprint = sha256_hex(&serde_json::to_vec(&(
            &self.verification_options,
            old,
            new,
            contract.as_ref().map(|p| &p.1),
            &alignment,
        ))?);
        Ok(Prepared {
            a,
            b,
            contract,
            alignment,
            fingerprint,
            elapsed: start.elapsed(),
        })
    }

    fn failed(
        &self,
        e: &ShaderDumpEntry,
        dir: &Path,
        err: &EngineError,
    ) -> Result<Outcome, EngineError> {
        let receipt = dir.join("receipt.json");
        let mut metadata = BTreeMap::from([
            ("engine".into(), self.adapter.info().kind.to_string()),
            ("entry_id".into(), e.entry_id.clone()),
        ]);
        metadata.extend(self.pipeline.hashes.clone());
        if let EngineError::Validation {
            path,
            message,
            line,
            col,
        } = err
        {
            let hash = digest(path)?;
            metadata.insert("engine_source_sha256".into(), hash.clone());
            let invalid =
                wgsl::invalid_source(path, message.clone(), *line, *col, &hash, &metadata, false);
            write_receipt(&receipt, &invalid).map_err(EngineError::Invalid)?;
            return Ok((1, json!({"receipt":receipt,"verdict":"VIOLATION"})));
        }
        eprintln!("{}: {err}", e.logical_name);
        let timed_out = matches!(err, EngineError::Timeout);
        let checkpoint = dir.join("validation.json");
        if let Some(saved) = fs::read(checkpoint)
            .ok()
            .and_then(|b| serde_json::from_slice::<Metadata>(&b).ok())
        {
            metadata.extend(saved);
        }
        let ob = ObligationEvidence {
            pass_id: "engine".into(),
            check_id: "engine.verification".into(),
            solver: "none".into(),
            solver_version: "".into(),
            execution_mode: "worker".into(),
            logic: "N/A".into(),
            query_sha256: None,
            elapsed_ms: if timed_out {
                self.timeout.map_or(0, |t| t.as_millis() as u64)
            } else {
                0
            },
            counterexample: None,
            provenance: vec![],
            detail: Some(err.to_string()),
        };
        let failure = EvidenceReceipt::new(
            &e.logical_name,
            ReceiptInputs {
                ir_sha256: String::new(),
                compare_ir_sha256: None,
                contract_sha256: None,
                vacuity_checked: false,
                vacuity_sat: None,
                extra_artifacts: metadata,
            },
            "engine job",
            vec![if timed_out {
                ob.timeout()
            } else {
                ob.tool_error()
            }],
            false,
        );
        write_receipt(&receipt, &failure).map_err(EngineError::Invalid)?;
        let code = if matches!(err, EngineError::Invalid(_)) {
            3
        } else {
            2
        };
        Ok((
            code,
            json!({"receipt":receipt,"error":err.to_string(),"verdict":failure.verdict()}),
        ))
    }

    pub(super) fn schedule(
        &self,
        jobs: &[Job],
        threads: usize,
        dedup: Dedup,
    ) -> Result<(Vec<Outcome>, usize), EngineError> {
        let pool = rayon::ThreadPoolBuilder::new()
            .stack_size(8 << 20)
            .num_threads(threads.min(jobs.len().max(1)))
            .build()
            .map_err(|e| EngineError::Invalid(e.to_string()))?;
        let dirs: Vec<_> = jobs
            .iter()
            .map(|j| self.ctx.out_dir.join(&j.0.entry_id))
            .collect();
        let mut groups: Vec<_> = (0..jobs.len()).collect();
        let mut inputs = BTreeMap::new();
        let mut hashes = BTreeSet::new();
        let mut candidates = 0;
        for (i, (entry, rhs)) in jobs.iter().enumerate() {
            fs::create_dir_all(&dirs[i])?;
            for file in ["receipt.json", "validation.json"] {
                let p = dirs[i].join(file);
                if p.exists() {
                    fs::remove_file(p)?
                }
            }
            if matches!(dedup, Dedup::Auto | Dedup::Hash) && rhs.is_none() {
                if let Some(hash) = &entry.output_hash {
                    if !hashes.insert(hash.to_ascii_lowercase()) {
                        candidates += 1;
                    }
                }
                if let Some(key) = input_fingerprint(entry)? {
                    groups[i] = *inputs.entry((&self.verification_options, key)).or_insert(i);
                }
            }
        }
        let prepared: Vec<_> = pool.install(|| {
            jobs.par_iter()
                .enumerate()
                .map(|(i, job)| (groups[i] == i).then(|| self.prepare(job, &dirs[i])))
                .collect()
        });
        let mut modules = BTreeMap::new();
        if dedup != Dedup::Off {
            for (i, p) in prepared.iter().enumerate() {
                if let Some(Ok(product)) = p {
                    groups[i] = *modules.entry(&product.fingerprint).or_insert(i);
                } else {
                    groups[i] = groups[groups[i]];
                }
            }
        }
        let results: Vec<Option<Outcome>> = pool.install(|| {
            jobs.par_iter()
                .enumerate()
                .map(|(i, job)| {
                    if groups[i] != i {
                        return Ok(None);
                    }
                    let p = prepared[i]
                        .as_ref()
                        .ok_or_else(|| EngineError::Invalid("missing prepared job".into()))?;
                    let (code, mut result) = match p {
                        Err(err) => self.failed(&job.0, &dirs[i], err)?,
                        Ok(p) => match self.verify(job, &dirs[i], p) {
                            Ok(pair) => pair,
                            Err(err) => self.failed(&job.0, &dirs[i], &err)?,
                        },
                    };
                    result["verification_started"] = json!(p.is_ok());
                    Ok(Some((code, result)))
                })
                .collect::<Result<_, EngineError>>()
        })?;
        let mut output = Vec::with_capacity(jobs.len());
        for (i, (entry, rhs)) in jobs.iter().enumerate() {
            let id = groups[i];
            let (code, mut result) = results[id]
                .clone()
                .ok_or_else(|| EngineError::Invalid("missing canonical verdict".into()))?;
            if i != id {
                result["dedup_of"] = json!(jobs[id].0.entry_id);
                result["verification_started"] = json!(false);
            }
            if let Some(Ok(p)) = prepared[i].as_ref().or(prepared[id].as_ref()) {
                result["fingerprint"] = json!(p.fingerprint);
                result["artifact"] = json!(p.a);
                result["compare_artifact"] = json!(p.b);
                result["compile_reused"] = json!(prepared[i].is_none());
            }
            result["entry"] = json!(entry);
            result["compare_entry"] = json!(rhs);
            result["exit_code"] = json!(code);
            output.push((code, result));
        }
        Ok((output, candidates))
    }
}
