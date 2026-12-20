use super::*;
use sv_wgsl_frontend::{compile_wgsl, Error};

#[derive(Debug, Args)]
pub(super) struct Comparison {
    /// Core IR shares uniform inputs by descriptor set and binding.
    #[arg(long, value_parser=["raw","equal-input"], default_value="raw")]
    cbv_mode: String,
    #[arg(long, value_parser=["canonical_equal","disallow_nan"])]
    nan_rule: Option<String>,
    #[arg(long, value_parser=["exact_sign","disallow_inf"])]
    inf_rule: Option<String>,
}
impl Comparison {
    pub fn check_bindings(&self, old: &CoreSsaIr, new: &CoreSsaIr) -> bool {
        fn layout(ir: &CoreSsaIr) -> BTreeMap<(u32, u32), &IrType> {
            ir.resources
                .iter()
                .filter(|r| r.kind == ResourceKind::UniformBuffer)
                .map(|r| ((r.set_or_space, r.binding_or_slot), &r.ty))
                .collect()
        }
        self.cbv_mode == "raw" || layout(old) == layout(new)
    }
    pub fn apply(
        &self,
        source_defaults: bool,
        dc: &mut Option<DomainContract>,
        artifacts: &mut BTreeMap<String, String>,
    ) {
        artifacts.insert("cbv_mode".into(), self.cbv_mode.clone());
        if !source_defaults && self.nan_rule.is_none() && self.inf_rule.is_none() {
            return;
        }
        let spec = &mut dc
            .get_or_insert_with(|| DomainContract {
                disjoint_static_srv_uav: None,
                raytracing: None,
                resource_heap: None,
                sampler_heap: None,
                heap_mapping: vec![],
                schema_version: DOMAIN_CONTRACT_SCHEMA_VERSION.into(),
                contract_set_id: "comparison".into(),
                symbols: vec![],
                contracts: vec![],
                vacuity_guard: Default::default(),
                comparison_spec: Default::default(),
            })
            .comparison_spec;
        if source_defaults {
            spec.nan_rule = "canonical_equal".into();
            spec.inf_rule = "exact_sign".into();
        }
        if let Some(rule) = &self.nan_rule {
            spec.nan_rule.clone_from(rule);
        }
        if let Some(rule) = &self.inf_rule {
            spec.inf_rule.clone_from(rule);
        }
        artifacts.insert("nan_rule".into(), spec.nan_rule.clone());
        artifacts.insert("inf_rule".into(), spec.inf_rule.clone());
    }
}

pub(super) fn load(
    path: &Path,
    wgsl: bool,
    entry: Option<&str>,
    prefix: &str,
    common: &ShaderSolverArgs,
    artifacts: &mut BTreeMap<String, String>,
) -> Result<SpirvModuleView, i32> {
    let view = if wgsl {
        let source = std::fs::read_to_string(path).map_err(|e| {
            eprintln!("{}: {e}", path.display());
            2
        })?;
        let hash = sha256_hex(source.as_bytes());
        artifacts.insert(format!("{prefix}wgsl_sha256"), hash.clone());
        let bytes = compile_wgsl(&source, path, entry).map_err(|err| {
            eprintln!("{err}");
            match err {
                Error::Entry(_) => 3,
                Error::Invalid { message, line, col } => {
                    let receipt = invalid_source(
                        path,
                        message,
                        line,
                        col,
                        &hash,
                        artifacts,
                        common.deterministic,
                    );
                    if let Err(e) = write_receipt(&common.receipt_out, &receipt) {
                        eprintln!("{e}");
                        return 2;
                    }
                    println!("VIOLATION {}:{line}:{col}", path.display());
                    1
                }
                _ => 2,
            }
        })?;
        SpirvModuleView::from_bytes(&bytes)
    } else {
        SpirvModuleView::from_file(path)
    };
    view.map_err(|e| {
        eprintln!("SPIR-V parse error {}: {e}", path.display());
        2
    })
}

pub(super) fn invalid_source(
    path: &Path,
    message: String,
    line: u32,
    col: u32,
    hash: &str,
    artifacts: &BTreeMap<String, String>,
    deterministic: bool,
) -> EvidenceReceipt {
    let language = if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("wgsl"))
    {
        "wgsl"
    } else {
        "glsl"
    };
    let evidence = ObligationEvidence {
        pass_id: "pass1".into(),
        check_id: format!("pass1.{language}.validation"),
        solver: "naga".into(),
        solver_version: "31.0.1".into(),
        execution_mode: "static_check".into(),
        logic: "N/A".into(),
        query_sha256: None,
        elapsed_ms: 0,
        counterexample: None,
        detail: Some(message),
        provenance: vec![ProvenanceEntry {
            id: language.into(),
            file: path.to_string_lossy().into_owned(),
            line,
            col,
            role: "primary".into(),
            backend_kind: language.into(),
            artifact_sha256: hash.into(),
            mapping_missing: line == 0,
            ..Default::default()
        }],
    };
    EvidenceReceipt::new(
        path.to_string_lossy(),
        ReceiptInputs {
            ir_sha256: String::new(),
            compare_ir_sha256: None,
            contract_sha256: None,
            vacuity_checked: false,
            vacuity_sat: None,
            extra_artifacts: artifacts.clone(),
        },
        "source validation",
        vec![evidence.violation()],
        deterministic,
    )
}
