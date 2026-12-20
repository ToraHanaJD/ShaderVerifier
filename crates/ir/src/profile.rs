use crate::canonical_json::sha256_canonical_json;
use crate::core_ir::FpModeKind;
use crate::error::IrError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;

pub const ENGINE_PROFILE_SCHEMA_VERSION: &str = "engine_profile.v1";

fn default_profile_schema_version() -> String {
    ENGINE_PROFILE_SCHEMA_VERSION.to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RegisterBudgets {
    #[serde(default)]
    pub max_uavs: Option<u32>,
    #[serde(default)]
    pub max_srvs: Option<u32>,
    #[serde(default)]
    pub max_samplers: Option<u32>,
    #[serde(default)]
    pub max_cbvs: Option<u32>,
    #[serde(default)]
    pub max_varyings: Option<u32>,
    #[serde(default)]
    pub disallow_spills: Option<bool>,
    #[serde(flatten)]
    pub vendor_limits: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct SolverBudgets {
    #[serde(default)]
    pub preferred_solver: Option<String>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub memory_limit_mb: Option<u32>,
    #[serde(default)]
    pub cvc5_rlimit: Option<u64>,
    #[serde(default)]
    pub dxil_validator_timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ToolPathsConfig {
    #[serde(default)]
    pub z3_bin: Option<String>,
    #[serde(default)]
    pub bitwuzla_bin: Option<String>,
    #[serde(default)]
    pub cvc5_bin: Option<String>,
    #[serde(default)]
    pub python_bin: Option<String>,
    #[serde(default)]
    pub dxc_bin: Option<String>,
    #[serde(default)]
    pub dxil_dll: Option<String>,
    #[serde(default)]
    pub dxcompiler_dll: Option<String>,
    #[serde(default)]
    pub expected_dxil_sha256: Option<String>,
    #[serde(default)]
    pub fxc_bin: Option<String>,
    #[serde(default)]
    pub metal_tools_dir: Option<String>,
    #[serde(default)]
    pub gpu_helper_bin: Option<String>,
    // Preserve canonical hashes for profiles written before this optional backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vk_helper_bin: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineProfile {
    #[serde(default = "default_profile_schema_version")]
    pub schema_version: String,
    pub profile_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disjoint_static_srv_uav: Option<bool>,
    #[serde(default)]
    pub fp_mode: Option<FpModeKind>,
    #[serde(default)]
    pub finite_cbuffer_inputs: Option<bool>,
    #[serde(default)]
    pub export_targets: Vec<String>,
    #[serde(default)]
    pub required_pass1_tools: Vec<String>,
    #[serde(default)]
    pub shared_memory_budget_bytes: Option<u64>,
    #[serde(default)]
    pub max_workgroup_invocations: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_mesh_dispatch_axis: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_mesh_dispatch_groups: Option<u32>,
    #[serde(default)]
    pub register_budgets: Option<RegisterBudgets>,
    #[serde(default)]
    pub solver_budgets: SolverBudgets,
    #[serde(default)]
    pub tool_paths: ToolPathsConfig,
    #[serde(default)]
    pub require_hw_gpu: Option<bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub virtual_mounts: BTreeMap<String, PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_defines: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_includes: Vec<PathBuf>,
}

impl Default for EngineProfile {
    fn default() -> Self {
        Self {
            schema_version: ENGINE_PROFILE_SCHEMA_VERSION.to_string(),
            profile_name: "default".to_string(),
            disjoint_static_srv_uav: None,
            fp_mode: None,
            finite_cbuffer_inputs: None,
            export_targets: Vec::new(),
            required_pass1_tools: Vec::new(),
            shared_memory_budget_bytes: Some(32_768),
            max_workgroup_invocations: Some(1_024),
            max_mesh_dispatch_axis: None,
            max_mesh_dispatch_groups: None,
            register_budgets: None,
            solver_budgets: SolverBudgets {
                preferred_solver: Some("auto".to_string()),
                timeout_ms: Some(15_000),
                memory_limit_mb: Some(2_048),
                cvc5_rlimit: Some(10_000_000),
                dxil_validator_timeout_ms: Some(15_000),
            },
            tool_paths: ToolPathsConfig::default(),
            require_hw_gpu: None,
            virtual_mounts: BTreeMap::new(),
            extra_defines: Vec::new(),
            extra_includes: Vec::new(),
        }
    }
}

impl EngineProfile {
    pub fn canonical_sha256(&self) -> Result<String, IrError> {
        sha256_canonical_json(self)
    }

    pub fn effective_shared_memory_budget(&self) -> u64 {
        self.shared_memory_budget_bytes.unwrap_or(32_768)
    }

    pub fn effective_max_workgroup_invocations(&self) -> u64 {
        self.max_workgroup_invocations.unwrap_or(1_024)
    }
}

pub fn parse_and_validate_engine_profile(json_str: &str) -> Result<EngineProfile, IrError> {
    let profile: EngineProfile = serde_json::from_str(json_str)?;
    validate_engine_profile(&profile)?;
    Ok(profile)
}

pub fn validate_engine_profile(profile: &EngineProfile) -> Result<(), IrError> {
    if profile.schema_version != ENGINE_PROFILE_SCHEMA_VERSION {
        return Err(IrError::Schema(format!(
            "unsupported engine profile schema_version '{}', expected '{}'",
            profile.schema_version, ENGINE_PROFILE_SCHEMA_VERSION
        )));
    }
    if profile.profile_name.trim().is_empty() {
        return Err(IrError::Schema("profile_name must not be empty".into()));
    }
    if let Some(ms) = profile.solver_budgets.timeout_ms {
        if ms == 0 {
            return Err(IrError::Schema(
                "solver_budgets.timeout_ms must be > 0".into(),
            ));
        }
    }
    if let Some(mb) = profile.solver_budgets.memory_limit_mb {
        if mb == 0 {
            return Err(IrError::Schema(
                "solver_budgets.memory_limit_mb must be > 0".into(),
            ));
        }
    }
    if let Some(rlimit) = profile.solver_budgets.cvc5_rlimit {
        if rlimit == 0 {
            return Err(IrError::Schema(
                "solver_budgets.cvc5_rlimit must be > 0".into(),
            ));
        }
    }
    if let Some(ms) = profile.solver_budgets.dxil_validator_timeout_ms {
        if ms == 0 {
            return Err(IrError::Schema(
                "solver_budgets.dxil_validator_timeout_ms must be > 0".into(),
            ));
        }
    }
    if let Some(pref) = &profile.solver_budgets.preferred_solver {
        let lower = pref.to_ascii_lowercase();
        if !matches!(lower.as_str(), "auto" | "z3" | "bitwuzla" | "cvc5") {
            return Err(IrError::Schema(format!(
                "invalid preferred_solver '{pref}' (expected auto|z3|bitwuzla|cvc5)"
            )));
        }
    }
    if let Some(b) = profile.shared_memory_budget_bytes {
        if b == 0 {
            return Err(IrError::Schema(
                "shared_memory_budget_bytes must be > 0".into(),
            ));
        }
    }
    if profile
        .max_mesh_dispatch_axis
        .is_some_and(|n| !(1..=65535).contains(&n))
        || profile
            .max_mesh_dispatch_groups
            .is_some_and(|n| !(1..=1 << 22).contains(&n))
    {
        return Err(IrError::Schema("invalid mesh dispatch limit".into()));
    }
    if let Some(inv) = profile.max_workgroup_invocations {
        if inv == 0 {
            return Err(IrError::Schema(
                "max_workgroup_invocations must be > 0".into(),
            ));
        }
    }
    if let Some(rb) = &profile.register_budgets {
        for (k, v) in &rb.vendor_limits {
            if !(v.is_u64() || v.is_boolean() || v.is_string()) {
                return Err(IrError::Schema(format!(
                    "register_budgets.{k} must be an unsigned integer, boolean, or string"
                )));
            }
        }
    }
    Ok(())
}

/// Resolve an explicit profile path or profile short name (e.g. `"cross-platform"` -> `profiles/cross-platform.json`).
pub fn resolve_profile_path(name_or_path: &str) -> Option<PathBuf> {
    let direct = PathBuf::from(name_or_path);
    if direct.is_file() {
        return Some(direct);
    }
    let file_name = if name_or_path.ends_with(".json") {
        name_or_path.to_string()
    } else {
        format!("{name_or_path}.json")
    };
    let mut search_roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        search_roots.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            search_roots.push(dir.to_path_buf());
            if let Some(p1) = dir.parent() {
                search_roots.push(p1.to_path_buf());
                if let Some(p2) = p1.parent() {
                    search_roots.push(p2.to_path_buf());
                }
            }
        }
    }
    for root in search_roots {
        let cand = root.join("profiles").join(&file_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

pub fn load_engine_profile(
    name_or_path: &str,
) -> Result<(EngineProfile, String, PathBuf), IrError> {
    let path = resolve_profile_path(name_or_path)
        .ok_or_else(|| IrError::Schema(format!("engine profile '{name_or_path}' not found")))?;
    let text = std::fs::read_to_string(&path)?;
    let profile = parse_and_validate_engine_profile(&text)?;
    let sha = profile.canonical_sha256()?;
    Ok((profile, sha, path))
}

pub fn find_on_path(exe_name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn parse_sdk_version_tuple(name: &str) -> Option<(u32, u32, u32, u32)> {
    let mut parts = name.split('.');
    let a = parts.next()?.parse::<u32>().ok()?;
    let b = parts.next()?.parse::<u32>().ok()?;
    let c = parts.next()?.parse::<u32>().ok()?;
    let d = parts.next()?.parse::<u32>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((a, b, c, d))
}

fn windows_kits_x64_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(vbin) = std::env::var_os("WindowsSdkVerBinPath") {
        let p = PathBuf::from(vbin).join("x64");
        if p.is_dir() {
            dirs.push(p);
        }
    }
    if let (Some(sdk_dir), Some(sdk_ver)) = (
        std::env::var_os("WindowsSdkDir"),
        std::env::var_os("WindowsSDKVersion"),
    ) {
        let p = PathBuf::from(sdk_dir).join("bin").join(sdk_ver).join("x64");
        if p.is_dir() && !dirs.contains(&p) {
            dirs.push(p);
        }
    }

    let mut kit_roots = Vec::new();
    for env_key in ["ProgramFiles(x86)", "ProgramFiles"] {
        if let Some(pf) = std::env::var_os(env_key) {
            let bin = PathBuf::from(pf)
                .join("Windows Kits")
                .join("10")
                .join("bin");
            if bin.is_dir() && !kit_roots.contains(&bin) {
                kit_roots.push(bin);
            }
        }
    }
    let mut versioned: Vec<((u32, u32, u32, u32), PathBuf)> = Vec::new();
    for bin_root in kit_roots {
        if let Ok(entries) = std::fs::read_dir(&bin_root) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    if let Some(ver) = parse_sdk_version_tuple(name) {
                        let x64 = path.join("x64");
                        if x64.is_dir() {
                            versioned.push((ver, x64));
                        }
                    }
                }
            }
        }
    }
    versioned.sort_by_key(|a| std::cmp::Reverse(a.0));
    for (_, p) in versioned {
        if !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    dirs
}

/// Auto-discover an x64 Windows SDK tool (`dxc.exe`, `fxc.exe`, `dxil.dll`, `dxcompiler.dll`)
/// without any hardcoded drive letter or engine tree dependency.
pub fn discover_windows_sdk_x64_tool(tool_name: &str) -> Option<PathBuf> {
    for dir in windows_kits_x64_dirs() {
        let cand = dir.join(tool_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    find_on_path(tool_name)
}

/// Discover a co-located `(dxil.dll, dxcompiler.dll)` pair from the highest installed Windows SDK.
pub fn discover_dxil_dll_pair() -> Option<(PathBuf, PathBuf)> {
    for dir in windows_kits_x64_dirs() {
        let dxil = dir.join("dxil.dll");
        let comp = dir.join("dxcompiler.dll");
        if dxil.is_file() && comp.is_file() {
            return Some((dxil, comp));
        }
    }
    None
}

/// Discover a relative/venv Python or solver binary without hardcoded drive letters.
pub fn discover_venv_relative_tool(rel_candidates: &[&str]) -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Some(venv) = std::env::var_os("VIRTUAL_ENV") {
        roots.push(PathBuf::from(venv));
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        if let Some(p) = cwd.parent() {
            roots.push(p.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            if let Some(dir) = cur {
                roots.push(dir.to_path_buf());
                cur = dir.parent();
            }
        }
    }
    for root in roots {
        for rel in rel_candidates {
            let cand = root.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

#[derive(Debug, Clone, Default)]
pub struct ToolOverrides {
    pub z3_bin: Option<PathBuf>,
    pub bitwuzla_bin: Option<PathBuf>,
    pub cvc5_bin: Option<PathBuf>,
    pub python_bin: Option<PathBuf>,
    pub dxc_bin: Option<PathBuf>,
    pub dxil_dll: Option<PathBuf>,
    pub fxc_bin: Option<PathBuf>,
    pub gpu_helper_bin: Option<PathBuf>,
    pub vk_helper_bin: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResolvedToolchain {
    pub z3_bin: Option<PathBuf>,
    pub bitwuzla_bin: Option<PathBuf>,
    pub cvc5_bin: Option<PathBuf>,
    pub python_bin: Option<PathBuf>,
    pub dxc_bin: Option<PathBuf>,
    pub dxil_dll: Option<PathBuf>,
    pub dxcompiler_dll: Option<PathBuf>,
    pub fxc_bin: Option<PathBuf>,
    pub gpu_helper_bin: Option<PathBuf>,
    pub vk_helper_bin: Option<PathBuf>,
    pub expected_dxil_sha256: Option<String>,
}

fn env_file(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn cfg_file(opt: &Option<String>) -> Option<PathBuf> {
    opt.as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
}

/// Optional per-user tool bundle. Explicit overrides and project tools take precedence.
pub fn cached_tool(relative: &str) -> Option<PathBuf> {
    let base = env_file("SV_TOOLS_DIR")
        .or_else(|| env_file("LOCALAPPDATA").map(|p| p.join("shader-verifier").join("tools")))?;
    let path = base.join(relative);
    path.is_file().then_some(path)
}

impl ResolvedToolchain {
    /// Precedence: CLI override > `SV_*` env var > `EngineProfile.tool_paths` > auto-discovery.
    pub fn resolve_solver_tools(
        profile: Option<&EngineProfile>,
        cli: &ToolOverrides,
        want_z3: bool,
        want_bitwuzla: bool,
        want_cvc5: bool,
    ) -> Self {
        let tp = profile.map(|p| &p.tool_paths);
        let z3_bin = if want_z3 {
            cli.z3_bin
                .clone()
                .or_else(|| env_file("SV_Z3_BIN"))
                .or_else(|| tp.and_then(|t| cfg_file(&t.z3_bin)))
                .or_else(|| find_on_path("z3.exe"))
                .or_else(|| find_on_path("z3"))
                .or_else(|| {
                    discover_venv_relative_tool(&[
                        ".venv/bin/z3.exe",
                        "bin/z3.exe",
                        "bin/z3",
                        ".venv/bin/z3",
                    ])
                })
                .or_else(|| cached_tool("venv/bin/z3.exe"))
        } else {
            None
        };

        let bitwuzla_bin = if want_bitwuzla {
            cli.bitwuzla_bin
                .clone()
                .or_else(|| env_file("SV_BITWUZLA_BIN"))
                .or_else(|| tp.and_then(|t| cfg_file(&t.bitwuzla_bin)))
                .or_else(|| find_on_path("bitwuzla.exe"))
                .or_else(|| find_on_path("bitwuzla"))
        } else {
            None
        };

        let cvc5_bin = if want_cvc5 {
            cli.cvc5_bin
                .clone()
                .or_else(|| env_file("SV_CVC5_BIN"))
                .or_else(|| tp.and_then(|t| cfg_file(&t.cvc5_bin)))
                .or_else(|| find_on_path("cvc5.exe"))
                .or_else(|| find_on_path("cvc5"))
        } else {
            None
        };

        let python_bin = cli
            .python_bin
            .clone()
            .or_else(|| env_file("SV_PYTHON_BIN"))
            .or_else(|| tp.and_then(|t| cfg_file(&t.python_bin)))
            .or_else(|| {
                discover_venv_relative_tool(&[
                    ".venv/Scripts/python.exe",
                    "Scripts/python.exe",
                    ".venv/bin/python",
                    "bin/python",
                ])
            })
            .or_else(|| cached_tool("venv/Scripts/python.exe"))
            .or_else(|| find_on_path("python.exe"))
            .or_else(|| find_on_path("python3"));

        Self {
            z3_bin,
            bitwuzla_bin,
            cvc5_bin,
            python_bin,
            ..Self::default()
        }
    }

    pub fn resolve(profile: Option<&EngineProfile>, cli: &ToolOverrides) -> Self {
        let solver = Self::resolve_solver_tools(profile, cli, true, true, true);
        let tp = profile.map(|p| &p.tool_paths);
        let dxc_bin = cli
            .dxc_bin
            .clone()
            .or_else(|| env_file("SV_DXC_BIN"))
            .or_else(|| tp.and_then(|t| cfg_file(&t.dxc_bin)))
            .or_else(|| discover_windows_sdk_x64_tool("dxc.exe"));

        let fxc_bin = cli
            .fxc_bin
            .clone()
            .or_else(|| env_file("SV_FXC_BIN"))
            .or_else(|| tp.and_then(|t| cfg_file(&t.fxc_bin)))
            .or_else(|| discover_windows_sdk_x64_tool("fxc.exe"));

        let sdk_pair = discover_dxil_dll_pair();
        let dxil_dll = cli
            .dxil_dll
            .clone()
            .or_else(|| env_file("SV_DXIL_DLL"))
            .or_else(|| tp.and_then(|t| cfg_file(&t.dxil_dll)))
            .or_else(|| sdk_pair.as_ref().map(|(d, _)| d.clone()));

        let dxcompiler_dll = env_file("SV_DXCOMPILER_DLL")
            .or_else(|| tp.and_then(|t| cfg_file(&t.dxcompiler_dll)))
            .or_else(|| {
                dxil_dll
                    .as_ref()
                    .and_then(|p| p.parent())
                    .map(|dir| dir.join("dxcompiler.dll"))
                    .filter(|p| p.is_file())
            });

        let gpu_helper_bin = cli
            .gpu_helper_bin
            .clone()
            .or_else(|| env_file("SV_GPU_HELPER_BIN"))
            .or_else(|| tp.and_then(|t| cfg_file(&t.gpu_helper_bin)));
        let vk_helper_bin = cli
            .vk_helper_bin
            .clone()
            .or_else(|| env_file("SV_VK_HELPER_BIN"))
            .or_else(|| tp.and_then(|t| cfg_file(&t.vk_helper_bin)));

        let expected_dxil_sha256 = tp.and_then(|t| t.expected_dxil_sha256.clone());

        Self {
            dxc_bin,
            dxil_dll,
            dxcompiler_dll,
            fxc_bin,
            gpu_helper_bin,
            vk_helper_bin,
            expected_dxil_sha256,
            ..solver
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_helper_override_is_independent_of_the_direct3d_helper() {
        let mut p = EngineProfile::default();
        assert!(serde_json::to_value(&p.tool_paths)
            .unwrap()
            .get("vk_helper_bin")
            .is_none());
        p.tool_paths = serde_json::from_str(
            r#"{"vk_helper_bin":"profile-vk","gpu_helper_bin":"profile-gpu"}"#,
        )
        .unwrap();
        let profile = ResolvedToolchain::resolve(Some(&p), &ToolOverrides::default());
        assert_eq!(
            profile.vk_helper_bin,
            env_file("SV_VK_HELPER_BIN").or_else(|| Some("profile-vk".into()))
        );
        let cli = ToolOverrides {
            vk_helper_bin: Some("cli-vk".into()),
            ..Default::default()
        };
        let resolved = ResolvedToolchain::resolve(Some(&p), &cli);
        assert_eq!(resolved.vk_helper_bin, cli.vk_helper_bin);
        assert_eq!(resolved.gpu_helper_bin, profile.gpu_helper_bin);
    }

    #[test]
    fn parses_cross_platform_profile_and_rejects_unknown_keys() {
        let json = r#"{
            "profile_name": "cross-platform",
            "fp_mode": "DualMode_Symbolic",
            "finite_cbuffer_inputs": true,
            "export_targets": ["vulkan", "dx11", "dx12", "metal_ios", "metal_macos", "gles310"],
            "shared_memory_budget_bytes": 16384,
            "max_workgroup_invocations": 256,
            "register_budgets": {
                "max_uavs": 8,
                "max_srvs": 16,
                "max_samplers": 16,
                "max_cbvs": 12,
                "max_varyings": 15,
                "Mali-G710": 64,
                "disallow_spills": true
            }
        }"#;
        let p = parse_and_validate_engine_profile(json).unwrap();
        assert_eq!(p.profile_name, "cross-platform");
        assert_eq!(p.fp_mode, Some(FpModeKind::DualModeSymbolic));
        assert_eq!(p.effective_shared_memory_budget(), 16_384);
        assert_eq!(p.effective_max_workgroup_invocations(), 256);
        assert_eq!(p.canonical_sha256().unwrap().len(), 64);

        let bad = r#"{"profile_name": "bad", "bogus_field": 123}"#;
        assert!(parse_and_validate_engine_profile(bad).is_err());

        let zero_timeout = r#"{"profile_name": "zero", "solver_budgets": {"timeout_ms": 0}}"#;
        assert!(parse_and_validate_engine_profile(zero_timeout).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn auto_discovers_windows_sdk_tools() {
        let dxc = discover_windows_sdk_x64_tool("dxc.exe").expect("Windows SDK dxc.exe");
        let fxc = discover_windows_sdk_x64_tool("fxc.exe").expect("Windows SDK fxc.exe");
        let (dxil, comp) = discover_dxil_dll_pair().expect("Windows SDK dxil.dll pair");
        for p in [&dxc, &fxc, &dxil, &comp] {
            assert!(p.is_file(), "missing {}", p.display());
        }
        assert_eq!(dxil.parent(), comp.parent());
    }
}
