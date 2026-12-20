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
//! Offline dump discovery, compilation and pairing. The proof kernel only sees artifacts.
pub mod generic;
pub mod godot;
mod scan;
pub mod threejs;
pub mod ue;
pub mod unity;

use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
};
use sv_ir::{ResolvedToolchain, ShaderStage};

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("engine job hard deadline exceeded")]
    Timeout,
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("invalid dump manifest: {0}")]
    Json(#[from] serde_json::Error),
    #[error("compilation failed: {0}")]
    Compile(String),
    #[error("Pass 1: {message}")]
    Validation {
        path: PathBuf,
        message: String,
        line: u32,
        col: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineKind {
    #[serde(rename = "ue", alias = "unreal")]
    Unreal,
    Unity,
    Godot,
    ThreeJs,
    Generic,
}
impl fmt::Display for EngineKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Unreal => "ue",
            Self::Unity => "unity",
            Self::Godot => "godot",
            Self::ThreeJs => "threejs",
            Self::Generic => "generic",
        })
    }
}
impl FromStr for EngineKind {
    type Err = EngineError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ue" | "unreal" | "ue5" | "unrealengine" | "unreal-engine" => Ok(Self::Unreal),
            "unity" | "unity3d" => Ok(Self::Unity),
            "godot" | "godot4" => Ok(Self::Godot),
            "three" | "threejs" | "three.js" | "three-js" => Ok(Self::ThreeJs),
            "generic" | "raw" => Ok(Self::Generic),
            _ => Err(EngineError::Invalid(format!(
                "unknown engine '{s}' (see list-engines)"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum SupportLevel {
    Full,
    Experimental,
    Planned,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShaderArtifactKind {
    Dxil,
    Dxbc,
    Spirv,
    Msl,
    Gles,
    HlslSource,
    GlslSource,
    #[serde(alias = "wgsl_source")]
    Wgsl,
    UnsupportedSource,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceLineMapping {
    /// First physical line after a #line directive, one-based.
    pub pp_line: u32,
    pub file: String,
    pub line: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShaderDumpEntry {
    pub entry_id: String,
    pub logical_name: String,
    pub stage: ShaderStage,
    pub artifact_kind: ShaderArtifactKind,
    pub binary_path: Option<PathBuf>,
    pub source_path: Option<PathBuf>,
    pub entry_point: String,
    /// Exact, ordered library exports from DXC metadata.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exports: Vec<String>,
    pub shader_model: Option<String>,
    pub platform: String,
    pub variant_tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dxc_flags: Vec<String>,
    #[serde(default)]
    pub preprocessed: bool,
    #[serde(default)]
    pub has_dxc_command: bool,
    pub source_map: Vec<SourceLineMapping>,
    /// Isolated Unity variant; persisted only in the job's output directory.
    #[serde(skip)]
    pub extracted_source: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DumpScanResult {
    pub engine: EngineKind,
    pub entries: Vec<ShaderDumpEntry>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum DumpComparisonPair {
    Matched {
        old: ShaderDumpEntry,
        new: Box<ShaderDumpEntry>,
    },
    OnlyInOld {
        old: ShaderDumpEntry,
    },
    OnlyInNew {
        new: ShaderDumpEntry,
    },
}

#[derive(Clone, Debug, Default)]
pub struct DiscoverOptions {
    pub exclude_dir: Option<PathBuf>,
    pub dxc_only: bool,
    pub filter: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompileContext {
    pub workspace_root: PathBuf,
    pub engine_root: Option<PathBuf>,
    pub out_dir: PathBuf,
    pub tools: ResolvedToolchain,
    pub spirv: bool,
    pub ue: ue::CompileOptions,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledArtifact {
    pub kind: ShaderArtifactKind,
    pub path: PathBuf,
    pub sourcemap: Option<PathBuf>,
    /// Reflected scalar-to-uniform aliases, never inferred from a fixed slot.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub uniform_bindings: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reflected_fields: Vec<ue::UniformField>,
}

#[derive(Debug, Serialize)]
pub struct EngineAdapterInfo {
    pub kind: EngineKind,
    pub name: &'static str,
    pub support: SupportLevel,
    pub frontends: &'static [ShaderArtifactKind],
    pub default_profile: Option<&'static str>,
}

pub trait EngineAdapter: Send + Sync {
    fn info(&self) -> EngineAdapterInfo;
    fn discover_dumps(
        &self,
        dump_dir: &Path,
        opts: &DiscoverOptions,
    ) -> Result<DumpScanResult, EngineError> {
        scan::discover(self.info().kind, dump_dir, opts)
    }
    fn compile_if_needed(
        &self,
        entry: &ShaderDumpEntry,
        ctx: &CompileContext,
    ) -> Result<CompiledArtifact, EngineError> {
        let path = entry
            .binary_path
            .as_deref()
            .or(entry.source_path.as_deref())
            .ok_or_else(|| EngineError::Invalid("missing artifact path".into()))?;
        if !self.info().frontends.contains(&entry.artifact_kind) {
            return Err(EngineError::Invalid(format!(
                "{} needs an exported backend artifact ({:?})",
                path.display(),
                entry.artifact_kind
            )));
        }
        if entry.artifact_kind == ShaderArtifactKind::Wgsl {
            return scan::naga_artifact(entry, ctx, path);
        }
        scan::artifact(entry, ctx, entry.artifact_kind, path.to_owned())
    }
    fn extract_sourcemap(&self, source_text: &str) -> Vec<SourceLineMapping> {
        scan::lines(source_text)
    }
    fn pair_dumps(&self, old: &DumpScanResult, new: &DumpScanResult) -> Vec<DumpComparisonPair> {
        pair(old, new)
    }
    fn default_domain_contract_paths(&self, _workspace_root: &Path) -> Vec<PathBuf> {
        Vec::new()
    }
}

/// Group by logical path, shader stage and entry. Platform and explicit variant
/// tags disambiguate permutations. Never arbitrarily zip duplicate ShaderMaps.
fn pair(old: &DumpScanResult, new: &DumpScanResult) -> Vec<DumpComparisonPair> {
    type Group<'a> = (Vec<&'a ShaderDumpEntry>, Vec<&'a ShaderDumpEntry>);
    let mut groups: BTreeMap<_, Group<'_>> = BTreeMap::new();
    for (scan, right) in [(old, false), (new, true)] {
        for e in &scan.entries {
            let key = (
                e.logical_name.clone(),
                e.stage.as_str(),
                e.entry_point.clone(),
            );
            let group = groups.entry(key).or_default();
            if right {
                group.1.push(e)
            } else {
                group.0.push(e)
            }
        }
    }
    let mut pairs = vec![];
    // A unique logical match survives version-specific changes to defines.
    // For several variants, require an unambiguous platform + tag match.
    let mut disambiguated = vec![];
    for (a, b) in groups.into_values() {
        if a.len() <= 1 && b.len() <= 1 {
            disambiguated.push((a, b));
            continue;
        }
        let mut variants: BTreeMap<_, Group<'_>> = BTreeMap::new();
        for (entries, right) in [(a, false), (b, true)] {
            for e in entries {
                let mut tags = e.variant_tags.clone();
                tags.sort();
                let group = variants.entry((&e.platform, tags)).or_default();
                if right {
                    group.1.push(e)
                } else {
                    group.0.push(e)
                }
            }
        }
        disambiguated.extend(variants.into_values());
    }
    for (a, b) in disambiguated {
        if let ([left], [right]) = (a.as_slice(), b.as_slice()) {
            pairs.push(DumpComparisonPair::Matched {
                old: (*left).clone(),
                new: Box::new((*right).clone()),
            });
        } else {
            pairs.extend(
                a.into_iter()
                    .cloned()
                    .map(|old| DumpComparisonPair::OnlyInOld { old }),
            );
            pairs.extend(
                b.into_iter()
                    .cloned()
                    .map(|new| DumpComparisonPair::OnlyInNew { new }),
            );
        }
    }
    pairs
}

pub struct EngineRegistry {
    adapters: BTreeMap<EngineKind, Box<dyn EngineAdapter>>,
}
impl Default for EngineRegistry {
    fn default() -> Self {
        let mut registry = Self {
            adapters: BTreeMap::new(),
        };
        registry.register(ue::UnrealAdapter);
        registry.register(unity::UnityAdapter);
        registry.register(godot::GodotAdapter);
        registry.register(threejs::ThreeJsAdapter);
        registry.register(generic::GenericAdapter);
        registry
    }
}
impl EngineRegistry {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn register(&mut self, adapter: impl EngineAdapter + 'static) {
        self.adapters.insert(adapter.info().kind, Box::new(adapter));
    }
    pub fn get(&self, kind: EngineKind) -> Option<&dyn EngineAdapter> {
        self.adapters.get(&kind).map(Box::as_ref)
    }
    pub fn iter(&self) -> impl Iterator<Item = &dyn EngineAdapter> {
        self.adapters.values().map(Box::as_ref)
    }
}
