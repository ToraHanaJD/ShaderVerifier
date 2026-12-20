//! Shared Pass 1 contract loading and standalone pipeline verification.
use super::*;

#[derive(Debug, Args)]
pub(super) struct Inputs {
    /// Device capabilities.v1 JSON.
    #[arg(long)]
    capabilities: Option<PathBuf>,
    /// Attachment and draw state in pipeline_state.v1 JSON.
    #[arg(long)]
    pipeline_state: Option<PathBuf>,
}

#[derive(Debug)]
pub(super) struct Contracts {
    pub caps: Option<CapabilityContract>,
    pub pso: Option<PipelineStateContract>,
    pub hashes: BTreeMap<String, String>,
}

impl Inputs {
    pub fn is_empty(&self) -> bool {
        self.capabilities.is_none() && self.pipeline_state.is_none()
    }
    pub fn load(&self) -> Result<Contracts, IrError> {
        let caps = self
            .capabilities
            .as_deref()
            .map(load_capability_contract)
            .transpose()?;
        let pso = self
            .pipeline_state
            .as_deref()
            .map(load_pipeline_state_contract)
            .transpose()?;
        let mut hashes = BTreeMap::new();
        if let Some(input) = &caps {
            hashes.insert("capabilities_sha256".into(), input.canonical_sha256()?);
        }
        if let Some(input) = &pso {
            hashes.insert("pipeline_state_sha256".into(), input.canonical_sha256()?);
        }
        Ok(Contracts { caps, pso, hashes })
    }
    pub fn paths(&self) -> impl Iterator<Item = &Path> {
        self.capabilities
            .iter()
            .chain(&self.pipeline_state)
            .map(PathBuf::as_path)
    }
}
impl Contracts {
    pub fn check(
        &self,
        r: Option<&ShaderCapabilityRequirements>,
        unit: &str,
        disp: &SolverDispatcher,
    ) -> Result<Vec<ObligationReceipt>, i32> {
        let error = |e: PassError| {
            eprintln!("Pipeline verification: {e}");
            2
        };
        let mut obs = vec![];
        if let Some(caps) = &self.caps {
            obs.extend(
                run_capability_checks(r, caps, self.pso.as_ref(), unit, disp).map_err(error)?,
            );
        }
        if let Some(pso) = &self.pso {
            obs.extend(
                run_pipeline_state_checks(r, pso, self.caps.as_ref(), unit, disp).map_err(error)?,
            );
        }
        Ok(obs)
    }
}

impl ShaderSolverArgs {
    pub(super) fn load_pipeline(&mut self, dump: Option<&Path>) -> Result<(), IrError> {
        if self.pipeline.is_empty() {
            return Ok(());
        }
        let receipt = batch_path_key(&self.receipt_out);
        let dump = dump.map(batch_path_key);
        if self
            .pipeline
            .paths()
            .map(batch_path_key)
            .any(|p| p == receipt || Some(&p) == dump.as_ref())
        {
            return Err(IrError::Schema(
                "pipeline contract conflicts with a shader output".into(),
            ));
        }
        let config = self.pipeline.load()?;
        self.engine_artifacts.extend(config.hashes.clone());
        self.pipeline_contracts = Some(Box::new(config));
        Ok(())
    }

    pub(super) fn pipeline_requirements(
        &self,
        ir: &CoreSsaIr,
    ) -> Option<ShaderCapabilityRequirements> {
        self.pipeline_contracts
            .as_ref()
            .map(|_| ShaderCapabilityRequirements::from_core_ir(ir))
    }
}

pub(super) fn core_checks(
    common: &ShaderSolverArgs,
    ir: &CoreSsaIr,
    compare: Option<ShaderCapabilityRequirements>,
    disp: &SolverDispatcher,
) -> Result<Vec<ObligationReceipt>, i32> {
    let Some(inputs) = &common.pipeline_contracts else {
        return Ok(vec![]);
    };
    let mut obs = vec![];
    for reqs in std::iter::once(ShaderCapabilityRequirements::from_core_ir(ir)).chain(compare) {
        obs.extend(inputs.check(Some(&reqs), &ir.unit_id, disp)?);
    }
    Ok(obs)
}

#[derive(Debug, Args)]
pub(super) struct Verify {
    #[command(flatten)]
    inputs: Inputs,
    #[arg(long, group = "shader")]
    dxil: Option<PathBuf>,
    #[arg(long, group = "shader")]
    wgsl: Option<PathBuf>,
    #[arg(long, group = "shader")]
    spv: Option<PathBuf>,
    #[arg(long, requires = "shader", conflicts_with = "export")]
    entry: Option<String>,
    #[arg(long, requires = "dxil")]
    export: Option<String>,
    #[arg(long)]
    sarif_out: Option<PathBuf>,
    #[arg(long)]
    md_out: Option<PathBuf>,
    #[command(flatten)]
    pub common: CommonSolverArgs,
}
impl Verify {
    pub fn shader(&self) -> Option<&Path> {
        self.dxil
            .as_deref()
            .or(self.wgsl.as_deref())
            .or(self.spv.as_deref())
    }
    fn reflect(
        &self,
        path: &Path,
        unit: &str,
        artifacts: &mut BTreeMap<String, String>,
    ) -> Result<(ShaderCapabilityRequirements, String), String> {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let hash = sha256_hex(&bytes);
        if self.dxil.is_some() {
            let m = DxilModule::from_bytes(&bytes).map_err(|e| e.to_string())?;
            if let Some(name) = &self.export {
                if m.shader_stage != ShaderStage::Lib || m.ray_export(name).is_none() {
                    return Err("unknown DXIL library export".into());
                }
                artifacts.insert("dxr_export".into(), name.clone());
            }
            if self.entry.as_ref().is_some_and(|s| s != &m.entry_name) {
                return Err("DXIL entry name does not match".into());
            }
            artifacts.insert("dxil_sha256".into(), hash.clone());
            artifacts.insert("entry_point".into(), m.entry_name.clone());
            return Ok((ShaderCapabilityRequirements::from_dxil(&m), hash));
        }
        let spv = if self.wgsl.is_some() {
            artifacts.insert("wgsl_sha256".into(), hash);
            let text = std::str::from_utf8(&bytes).map_err(|e| e.to_string())?;
            sv_wgsl_frontend::compile_wgsl(text, path, self.entry.as_deref())
                .map_err(|e| e.to_string())?
        } else {
            bytes
        };
        let view = SpirvModuleView::from_bytes(&spv).map_err(|e| e.to_string())?;
        let ir = lower_spirv_to_core_ir(
            &view,
            &SourceMapResolver::empty(view.sha256.clone()),
            &SpirvLowerOptions {
                unit_id: unit.into(),
                entry_name: self.entry.clone(),
                fp_mode_override: None,
            },
        )
        .map_err(|e| e.to_string())?;
        artifacts.insert("spv_sha256".into(), view.sha256);
        artifacts.insert("entry_point".into(), ir.execution_model.entry_point.clone());
        Ok((
            ShaderCapabilityRequirements::from_core_ir(&ir),
            ir.canonical_sha256().map_err(|e| e.to_string())?,
        ))
    }

    fn execute(&self) -> Result<i32, String> {
        if self.inputs.is_empty() {
            return Err("supply --capabilities or --pipeline-state".into());
        }
        let mut paths: BTreeSet<_> = self
            .inputs
            .paths()
            .chain(self.shader())
            .map(batch_path_key)
            .collect();
        for path in std::iter::once(&self.common.receipt_out)
            .chain(&self.sarif_out)
            .chain(&self.md_out)
        {
            if !paths.insert(batch_path_key(path)) {
                return Err("pipeline output conflicts with another input or output".into());
            }
        }
        let config = self.inputs.load().map_err(|e| e.to_string())?;
        let profile = self.common.resolve_profile()?;
        let unit = config
            .pso
            .as_ref()
            .map(|p| p.pipeline_id.as_str())
            .or_else(|| config.caps.as_ref().map(|c| c.profile_id.as_str()))
            .unwrap_or("pipeline");
        let contract_sha = sha256_canonical_json(&config.hashes).map_err(|e| e.to_string())?;
        let mut artifacts = config.hashes.clone();
        if let Some((p, digest)) = &profile {
            artifacts.insert("profile_name".into(), p.profile_name.clone());
            artifacts.insert("profile_sha256".into(), digest.clone());
        }
        let (requirements, ir_sha256) = match self.shader() {
            None => (None, contract_sha.clone()),
            Some(path) => {
                let (r, sha) = self.reflect(path, unit, &mut artifacts)?;
                (Some(r), sha)
            }
        };
        let disp = SolverDispatcher::discover(
            self.common
                .to_solver_config(profile.as_ref().map(|(p, _)| p)),
        );
        let obligations = match config.check(requirements.as_ref(), unit, &disp) {
            Ok(obs) => obs,
            Err(code) => return Ok(code),
        };
        let inputs = ReceiptInputs {
            ir_sha256,
            compare_ir_sha256: None,
            contract_sha256: Some(contract_sha),
            vacuity_checked: false,
            vacuity_sat: None,
            extra_artifacts: artifacts,
        };
        let flags = EngineFeatureFlags {
            enable_symmetry: self.common.enable_symmetry,
            ..Default::default()
        };
        let receipt = EvidenceReceipt::new(
            unit,
            inputs,
            "pipeline_state",
            obligations,
            self.common.deterministic,
        )
        .with_heap_symmetry_telemetry(
            flags,
            disp.solve_calls(),
            Default::default(),
            Default::default(),
        );
        write_receipt(&self.common.receipt_out, &receipt)?;
        let verdict = receipt.verdict();
        engine::report::pipeline(
            &receipt,
            self.inputs.capabilities.as_deref(),
            self.inputs.pipeline_state.as_deref(),
            self.sarif_out.as_deref(),
            self.md_out.as_deref(),
        )
        .map_err(|e| e.to_string())?;
        println!("{}", verdict.as_str());
        Ok(verdict.exit_code())
    }
}

pub(super) fn run(args: Verify) -> i32 {
    args.execute().unwrap_or_else(|e| {
        eprintln!("verify-pipeline: {e}");
        3
    })
}
