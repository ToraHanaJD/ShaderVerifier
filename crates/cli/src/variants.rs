//! Standalone variant verification. Discovery never compiles or runs a shader.
use super::*;
use serde::{Deserialize, Serialize};
use sv_engines::{DiscoverOptions, EngineKind, EngineRegistry, ShaderDumpEntry};

#[derive(Debug, Args)]
#[command(group(clap::ArgGroup::new("inventory").required(true).args(["manifest","engine"])))]
pub(super) struct Verify {
    /// Finite axes and reachability rules in variant_space.v1 JSON.
    #[arg(long)]
    space: PathBuf,
    /// Packaged assignments (variant_manifest.v1) or dump metadata (shader_dump.v1).
    #[arg(long)]
    manifest: Option<PathBuf>,
    #[arg(long, requires = "dump_dir")]
    engine: Option<EngineKind>,
    #[arg(long, requires = "engine")]
    dump_dir: Option<PathBuf>,
    /// Select by logical name or relative path glob. Repeat for alternatives.
    #[arg(long, requires = "engine")]
    filter: Vec<String>,
    #[arg(long, requires = "engine")]
    dxc_only: bool,
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u8).range(1..=64))]
    max_missing: u8,
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u8).range(1..=64))]
    max_dead: u8,
    /// Make unreachable and out-of-domain entries violations.
    #[arg(long)]
    fail_on_dead_variants: bool,
    #[arg(long)]
    sarif_out: Option<PathBuf>,
    #[arg(long)]
    md_out: Option<PathBuf>,
    #[command(flatten)]
    pub common: CommonSolverArgs,
}

// The dump format also carries artifact paths, hashes and compiler metadata.
// Direct inventory verification reads only explicit fields. Discovery obtains
// the same projection from the adapter after entry expansion and filtering.
#[derive(Deserialize)]
struct Header {
    schema_version: String,
}
#[derive(Deserialize)]
struct Dump {
    #[serde(alias = "shaders")]
    entries: Vec<DumpRow>,
}

#[derive(Deserialize, Serialize)]
struct DumpRow {
    #[serde(alias = "id")]
    entry_id: Option<String>,
    logical_name: Option<String>,
    stage: Option<String>,
    platform: Option<String>,
    entry_point: Option<String>,
    shader_model: Option<String>,
    #[serde(default)]
    variant_tags: Vec<String>,
}

impl From<ShaderDumpEntry> for DumpRow {
    fn from(e: ShaderDumpEntry) -> Self {
        Self {
            entry_id: Some(e.entry_id),
            logical_name: Some(e.logical_name),
            stage: Some(e.stage.as_str().into()),
            platform: Some(e.platform),
            entry_point: Some(e.entry_point),
            shader_model: e.shader_model,
            variant_tags: e.variant_tags,
        }
    }
}

impl DumpRow {
    fn packaged(&self, space: &VariantSpaceContract, index: usize) -> PackagedVariantItem {
        let mapping = &space.manifest_mapping;
        let mut row = PackagedVariantItem {
            source_id: self
                .entry_id
                .as_ref()
                .or(self.logical_name.as_ref())
                .cloned()
                .unwrap_or_else(|| format!("entries[{index}]")),
            ..Default::default()
        };
        let mut errors = vec![];
        let mut tags: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for tag in &self.variant_tags {
            let (key, value) = tag.split_once(&mapping.tag_separator).unwrap_or((tag, ""));
            tags.entry(key).or_default().push(value);
        }
        let mut used = BTreeSet::new();
        for axis in &space.axes {
            let value = match mapping.source(&axis.name) {
                "@stage" => self
                    .stage
                    .as_deref()
                    .filter(|v| !v.eq_ignore_ascii_case("unknown")),
                "@platform" => self.platform.as_deref(),
                "@logical_name" => self.logical_name.as_deref(),
                "@entry_point" => self.entry_point.as_deref(),
                "@shader_model" => self.shader_model.as_deref(),
                source => {
                    let key = source.strip_prefix("tag:").unwrap_or(source);
                    used.insert(key);
                    tags.get(key).and_then(|vs| {
                        let first = vs.first()?;
                        if vs.iter().any(|v| v != first) {
                            errors.push(format!("conflicting values for tag {key}"));
                            return None;
                        }
                        Some(*first)
                    })
                }
            };
            if let Some(value) = value {
                row.values.insert(axis.name.clone(), value.into());
            }
        }
        if !mapping.ignore_unknown_tags {
            for key in tags.keys().filter(|k| !used.contains(**k)) {
                errors.push(format!("unknown tag {key}"));
            }
        }
        if !errors.is_empty() {
            row.mapping_error = Some(errors.join(", "));
        }
        row
    }
}

struct Inventory {
    items: Vec<PackagedVariantItem>,
    digest: String,
}

impl Inventory {
    fn dump(rows: &[DumpRow], digest: String, space: &VariantSpaceContract) -> Self {
        Self {
            digest,
            items: rows
                .iter()
                .enumerate()
                .map(|(i, row)| row.packaged(space, i))
                .collect(),
        }
    }

    fn from_file(path: &Path, space: &VariantSpaceContract) -> Result<Self, IrError> {
        // Deserialize from the original bytes so duplicate fields remain visible.
        let bytes = std::fs::read(path)?;
        let header: Header = serde_json::from_slice(&bytes)?;
        match header.schema_version.as_str() {
            VARIANT_MANIFEST_SCHEMA_VERSION => {
                let manifest: VariantManifest = serde_json::from_slice(&bytes)?;
                let digest = manifest.canonical_sha256()?;
                let items = manifest
                    .variants
                    .into_iter()
                    .enumerate()
                    .map(|(i, row)| PackagedVariantItem {
                        source_id: row.id.unwrap_or_else(|| format!("variants[{i}]")),
                        values: row.values,
                        mapping_error: None,
                    })
                    .collect();
                Ok(Self { items, digest })
            }
            "shader_dump.v1" => {
                let dump: Dump = serde_json::from_slice(&bytes)?;
                let doc: serde_json::Value = serde_json::from_slice(&bytes)?;
                Ok(Self::dump(
                    &dump.entries,
                    sha256_canonical_json(&doc)?,
                    space,
                ))
            }
            _ => Err(IrError::Schema(
                "expected variant_manifest.v1 or shader_dump.v1".into(),
            )),
        }
    }
}

impl Verify {
    pub fn input_bytes(&self) -> u64 {
        file_size_bytes(&self.space)
            .saturating_add(self.manifest.as_deref().map_or(0, file_size_bytes))
    }

    fn reports(&self) -> impl Iterator<Item = &Path> {
        std::iter::once(&self.common.receipt_out)
            .chain(&self.md_out)
            .chain(&self.sarif_out)
            .map(PathBuf::as_path)
    }

    fn check_paths(&self) -> Result<(), String> {
        let common = &self.common;
        let profile = common
            .profile
            .clone()
            .or_else(|| std::env::var("SV_PROFILE").ok())
            .as_deref()
            .and_then(resolve_profile_path);
        let mut paths: BTreeSet<_> = std::iter::once(&self.space)
            .chain(&self.manifest)
            .chain(&profile)
            .chain(&common.z3_bin)
            .chain(&common.bitwuzla_bin)
            .chain(&common.cvc5_bin)
            .chain(&common.python_bin)
            .map(|p| batch_path_key(p))
            .collect();
        if let Some(root) = &self.dump_dir {
            paths.insert(batch_path_key(&root.join("manifest.json")));
        }
        for output in self.reports() {
            let key = batch_path_key(output);
            if output.is_dir()
                || paths
                    .iter()
                    .any(|p| key.starts_with(p) || p.starts_with(&key))
            {
                return Err("variant output conflicts with another input or output".into());
            }
            paths.insert(key);
        }
        if let Some(export) = &common.smt_out_dir {
            let key = batch_path_key(export);
            if export.is_file()
                || self
                    .dump_dir
                    .as_deref()
                    .is_some_and(|p| key == batch_path_key(p))
                || paths.iter().any(|p| {
                    key.starts_with(p)
                        || (p.parent() == Some(&key)
                            && p.file_name().and_then(|f| f.to_str()).is_some_and(|f| {
                                f.starts_with("pass1_variants_")
                                    && (f.ends_with(".smt2") || f.ends_with(".result.json"))
                            }))
                })
            {
                return Err("SMT export directory conflicts with an input or output".into());
            }
        }
        Ok(())
    }

    fn inventory(&self, space: &VariantSpaceContract) -> Result<Inventory, String> {
        if let Some(path) = &self.manifest {
            return Inventory::from_file(path, space).map_err(|e| e.to_string());
        }
        let (Some(engine), Some(dir)) = (self.engine, &self.dump_dir) else {
            return Err("supply --manifest or --engine with --dump-dir".into());
        };
        if !dir.is_dir() || self.dxc_only && engine != EngineKind::Unreal {
            return Err("expected a dump directory, with --dxc-only available for ue".into());
        }
        let opts = DiscoverOptions {
            filter: self.filter.clone(),
            dxc_only: self.dxc_only,
            ..Default::default()
        };
        let registry = EngineRegistry::new();
        let scan = registry
            .get(engine)
            .ok_or("unknown engine")?
            .discover_dumps(dir, &opts)
            .map_err(|e| e.to_string())?;
        let existing: BTreeSet<_> = self
            .reports()
            .filter(|p| p.exists())
            .map(batch_path_key)
            .collect();
        if !existing.is_empty()
            && scan
                .entries
                .iter()
                .flat_map(|e| e.source_path.iter().chain(&e.binary_path))
                .any(|p| existing.contains(&batch_path_key(p)))
        {
            return Err("variant output conflicts with a discovered shader".into());
        }
        let rows: Vec<_> = scan.entries.into_iter().map(DumpRow::from).collect();
        let digest = sha256_canonical_json(&(engine, &self.filter, self.dxc_only, &rows))
            .map_err(|e| e.to_string())?;
        Ok(Inventory::dump(&rows, digest, space))
    }

    fn execute(&self) -> Result<i32, String> {
        self.check_paths()?;
        let space = load_variant_space(&self.space).map_err(|e| e.to_string())?;
        let digest = space.canonical_sha256().map_err(|e| e.to_string())?;
        let inventory = self.inventory(&space)?;
        let profile = self.common.resolve_profile()?;
        let dispatcher = SolverDispatcher::discover(
            self.common
                .to_solver_config(profile.as_ref().map(|(p, _)| p)),
        );
        let opts = VariantCheckOptions {
            max_missing: self.max_missing.into(),
            max_dead: self.max_dead.into(),
            fail_on_dead_variants: self.fail_on_dead_variants,
        };
        let output = match run_variant_reachability_checks(
            &space,
            &inventory.items,
            &opts,
            &space.space_id,
            &dispatcher,
        ) {
            Ok(out) => out,
            Err(e) => {
                eprintln!("Variant verification: {e}");
                return Ok(2);
            }
        };
        let mut artifacts = BTreeMap::from([
            ("variant_space_sha256".into(), digest.clone()),
            ("manifest_sha256".into(), inventory.digest.clone()),
            (
                "variant_summary".into(),
                serde_json::to_string(&output.summary).map_err(|e| e.to_string())?,
            ),
        ]);
        if let Some((p, hash)) = &profile {
            artifacts.insert("profile_name".into(), p.profile_name.clone());
            artifacts.insert("profile_sha256".into(), hash.clone());
        }
        let inputs = ReceiptInputs {
            ir_sha256: inventory.digest,
            compare_ir_sha256: None,
            contract_sha256: Some(digest),
            vacuity_checked: false,
            vacuity_sat: None,
            extra_artifacts: artifacts,
        };
        let scope = if opts.fail_on_dead_variants {
            "variant reachability coverage and packaged variant reachability"
        } else {
            "variant reachability coverage (dead variants are advisory)"
        };
        let receipt = EvidenceReceipt::new(
            &space.space_id,
            inputs,
            scope,
            output.obligations,
            self.common.deterministic,
        )
        .with_heap_symmetry_telemetry(
            EngineFeatureFlags {
                enable_symmetry: self.common.enable_symmetry,
                ..Default::default()
            },
            dispatcher.solve_calls(),
            Default::default(),
            Default::default(),
        );
        write_receipt(&self.common.receipt_out, &receipt)?;
        engine::report::variants(
            &receipt,
            &output.summary,
            self.sarif_out.as_deref(),
            self.md_out.as_deref(),
        )
        .map_err(|e| e.to_string())?;
        let verdict = receipt.verdict();
        println!("{}", verdict.as_str());
        Ok(verdict.exit_code())
    }
}

pub(super) fn run(args: Verify) -> i32 {
    args.execute().unwrap_or_else(|e| {
        eprintln!("verify-variants: {e}");
        3
    })
}
