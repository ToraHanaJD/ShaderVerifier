use crate::error::ReadbackError;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use sv_ir::profile::ResolvedToolchain;
use sv_ir::subprocess::run_bounded;

static BUILD_NONCE: AtomicU64 = AtomicU64::new(0);
const BUILD_TIMEOUT_SECS: u64 = 120;
const BUILD_LOG_LIMIT: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct BuiltGpuHelper {
    pub exe_path: PathBuf,
    pub exe_sha256: String,
    pub source_hash16: String,
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

pub fn sha256_file(path: &Path) -> Result<String, ReadbackError> {
    let bytes = std::fs::read(path)?;
    Ok(sha256_bytes(&bytes))
}

const NATIVE_DIR: &str = "crates/readback/native";

fn readback_root_from<'a>(exe_dir: Option<&'a Path>, cwd: Option<&'a Path>) -> Option<&'a Path> {
    // A standalone installation has sources next to the CLI but no Cargo manifests.
    // For Cargo builds, identify the workspace independently of target layout/depth.
    // The working directory also covers a target directory outside the checkout.
    [exe_dir, cwd].into_iter().flatten().find_map(|start| {
        start.ancestors().find(|root| {
            (*root == start
                || (root.join("Cargo.toml").is_file()
                    && root.join("crates/readback/Cargo.toml").is_file()))
                && root.join(NATIVE_DIR).is_dir()
        })
    })
}

fn readback_root() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok();
    let cwd = std::env::current_dir().ok();
    readback_root_from(exe.as_deref().and_then(Path::parent), cwd.as_deref()).map(Path::to_path_buf)
}

fn find_native_source_dir(source: &str) -> Option<PathBuf> {
    let dir = readback_root()?.join(NATIVE_DIR);
    dir.join(source).is_file().then_some(dir)
}

pub fn helper_cache_dir() -> PathBuf {
    readback_root()
        .map(|root| root.join("target"))
        .filter(|target| target.is_dir())
        .map(|target| target.join("gpu_helper"))
        .unwrap_or_else(|| std::env::temp_dir().join("shader_verifier_gpu_helper"))
}

#[cfg(windows)]
pub fn discover_vcvars64() -> Option<PathBuf> {
    if let Ok(v) = std::env::var("SV_VCVARS64_BAT") {
        let p = PathBuf::from(v.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let vs_roots: Vec<_> = ["ProgramFiles(x86)", "ProgramFiles"]
        .into_iter()
        .filter_map(std::env::var_os)
        .map(|pf| PathBuf::from(pf).join("Microsoft Visual Studio"))
        .collect();
    for root in &vs_roots {
        let vswhere = root.join("Installer").join("vswhere.exe");
        if !vswhere.is_file() {
            continue;
        }
        let mut cmd = Command::new(vswhere);
        cmd.args([
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ]);
        if let Ok(Some(out)) = run_bounded(&mut cmd, Vec::new(), Duration::from_secs(15), 65_536) {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                for line in text.lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let cand = PathBuf::from(trimmed)
                        .join("VC")
                        .join("Auxiliary")
                        .join("Build")
                        .join("vcvars64.bat");
                    if cand.is_file() {
                        return Some(cand);
                    }
                }
            }
        }
    }
    for root_path in vs_roots.iter().rev() {
        let Ok(entries) = std::fs::read_dir(root_path) else {
            continue;
        };
        let mut years: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        years.sort();
        years.reverse();
        for year_dir in years {
            for edition in ["Enterprise", "Professional", "Community", "BuildTools"] {
                let cand = year_dir
                    .join(edition)
                    .join("VC")
                    .join("Auxiliary")
                    .join("Build")
                    .join("vcvars64.bat");
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
enum Backend {
    Direct3D,
    Vulkan,
}

impl Backend {
    fn stem(self) -> &'static str {
        match self {
            Self::Direct3D => "sv_gpu_readback",
            Self::Vulkan => "sv_vk_readback",
        }
    }

    fn sources(self) -> Result<(PathBuf, String), ReadbackError> {
        let filename = format!("{}.cpp", self.stem());
        let dir = find_native_source_dir(&filename).ok_or_else(|| {
            ReadbackError::DeviceUnavailable(format!(
                "could not locate crates/readback/native/{filename}"
            ))
        })?;
        let cpp = dir.join(filename);
        let mut hash = Sha256::new();
        hash.update(format!("{}.v1\0", self.stem()));
        hash.update(std::fs::read(&cpp)?);
        if matches!(self, Self::Direct3D) {
            hash.update(b"\0");
            hash.update(std::fs::read(dir.join("dx12_fence.h"))?);
        }
        Ok((cpp, hex::encode(hash.finalize())[..16].to_owned()))
    }

    fn cached(self, hash: &str) -> PathBuf {
        helper_cache_dir().join(format!(
            "{}_{hash}{}",
            self.stem(),
            std::env::consts::EXE_SUFFIX
        ))
    }

    fn existing(self, explicit: &Option<PathBuf>) -> Option<PathBuf> {
        if let Some(path) = explicit {
            return Some(path.clone());
        }
        if !cfg!(windows) && matches!(self, Self::Direct3D) {
            return None;
        }
        let (_, hash) = self.sources().ok()?;
        let cached = self.cached(&hash);
        cached.is_file().then_some(cached)
    }

    fn ensure(self, explicit: &Option<PathBuf>) -> Result<BuiltGpuHelper, ReadbackError> {
        if let Some(path) = explicit {
            if !path.is_file() {
                return Err(ReadbackError::DeviceUnavailable(format!(
                    "GPU helper missing: {}",
                    path.display()
                )));
            }
            return Ok(BuiltGpuHelper {
                exe_path: path.clone(),
                exe_sha256: sha256_file(path)?,
                source_hash16: "external".into(),
            });
        }
        if !cfg!(windows) && matches!(self, Self::Direct3D) {
            return Err(ReadbackError::DeviceUnavailable(
                "Windows D3D11/D3D12 GPU readback helper is only supported on Windows".into(),
            ));
        }
        let (cpp, hash) = self.sources()?;
        let path = self.cached(&hash);
        if !path.is_file() {
            std::fs::create_dir_all(helper_cache_dir())?;
            let nonce = BUILD_NONCE.fetch_add(1, Ordering::Relaxed);
            let temp = path.with_file_name(format!(
                "{}_{hash}_{}_{nonce}{}",
                self.stem(),
                std::process::id(),
                std::env::consts::EXE_SUFFIX
            ));
            let result = self.compile(&cpp, &temp).and_then(|()| {
                // A concurrent builder may already have published the same source hash.
                match std::fs::rename(&temp, &path) {
                    Err(e) if !path.is_file() => Err(e.into()),
                    _ => Ok(()),
                }
            });
            let _ = std::fs::remove_file(&temp);
            result?;
        }
        Ok(BuiltGpuHelper {
            exe_sha256: sha256_file(&path)?,
            exe_path: path,
            source_hash16: hash,
        })
    }

    #[cfg(windows)]
    fn compile(self, cpp: &Path, temp: &Path) -> Result<(), ReadbackError> {
        let vcvars = discover_vcvars64().ok_or_else(|| {
            ReadbackError::DeviceUnavailable(
                "MSVC vcvars64.bat not found via vswhere.exe or standard Visual Studio directories"
                    .into(),
            )
        })?;
        let libs = match self {
            Self::Direct3D => "d3d11.lib d3d12.lib dxgi.lib d3dcompiler.lib dxguid.lib ole32.lib",
            Self::Vulkan => "kernel32.lib",
        };
        let obj = temp.with_extension("obj");
        let script = temp.with_extension("cmd");
        let batch = format!(
            "@echo off\ncall \"%SV_BUILD_ENV%\" >nul || exit /b 1\ncl.exe /nologo /std:c++17 /EHsc /O2 /W3 \"%SV_BUILD_CPP%\" /Fe:\"%SV_BUILD_EXE%\" /Fo:\"%SV_BUILD_OBJ%\" /link {libs}\n"
        );
        std::fs::write(&script, batch)?;
        let mut cmd = Command::new("cmd.exe");
        cmd.args(["/D", "/C"])
            .arg(&script)
            .env("SV_BUILD_ENV", vcvars)
            .env("SV_BUILD_CPP", cpp)
            .env("SV_BUILD_EXE", temp)
            .env("SV_BUILD_OBJ", &obj);
        let result = run_compiler(&mut cmd, temp);
        let _ = std::fs::remove_file(script);
        let _ = std::fs::remove_file(obj);
        result
    }

    #[cfg(not(windows))]
    fn compile(self, cpp: &Path, temp: &Path) -> Result<(), ReadbackError> {
        for compiler in ["c++", "g++", "clang++"] {
            let mut cmd = Command::new(compiler);
            cmd.args(["-std=c++17", "-O2", "-Wall", "-Wextra", "-o"])
                .arg(temp)
                .arg(cpp)
                .arg("-ldl");
            match run_compiler(&mut cmd, temp) {
                Err(ReadbackError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => continue,
                result => return result,
            }
        }
        Err(ReadbackError::DeviceUnavailable(
            "no C++17 compiler found for Vulkan readback".into(),
        ))
    }
}

fn run_compiler(cmd: &mut Command, temp: &Path) -> Result<(), ReadbackError> {
    let out = run_bounded(
        cmd,
        Vec::new(),
        Duration::from_secs(BUILD_TIMEOUT_SECS),
        BUILD_LOG_LIMIT,
    )?
    .ok_or_else(|| ReadbackError::Build("native helper build timed out".into()))?;
    if !out.status.success() || !temp.is_file() {
        return Err(ReadbackError::Build(format!(
            "native helper build failed (exit={:?}): stdout={} stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).trim(),
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    Ok(())
}

/// Locate a configured helper or a cache entry matching these sources without building.
pub fn existing_gpu_helper(tools: &ResolvedToolchain) -> Option<PathBuf> {
    Backend::Direct3D.existing(&tools.gpu_helper_bin)
}

pub fn existing_vulkan_helper(tools: &ResolvedToolchain) -> Option<PathBuf> {
    Backend::Vulkan.existing(&tools.vk_helper_bin)
}

pub fn ensure_gpu_helper(toolchain: &ResolvedToolchain) -> Result<BuiltGpuHelper, ReadbackError> {
    Backend::Direct3D.ensure(&toolchain.gpu_helper_bin)
}

pub fn ensure_vulkan_helper(
    toolchain: &ResolvedToolchain,
) -> Result<BuiltGpuHelper, ReadbackError> {
    Backend::Vulkan.ensure(&toolchain.vk_helper_bin)
}

/// Ensures a compiled SM 6.0 DXIL fullscreen triangle VS exists for `dx12_mrt4` DXIL pixel shaders.
pub fn ensure_dxil_fullscreen_vs(toolchain: &ResolvedToolchain) -> Result<PathBuf, ReadbackError> {
    const VS_HLSL: &str = "\
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
VSOut main(uint id : SV_VertexID) {
    VSOut o;
    float2 p = float2((id == 1) ? 3.0 : -1.0, (id == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.5, 1.0);
    o.uv = p * 0.5 + 0.5;
    return o;
}
";
    let cache_dir = helper_cache_dir();
    std::fs::create_dir_all(&cache_dir)?;
    let vs_hash = sha256_bytes(VS_HLSL.as_bytes());
    let h16 = vs_hash.get(0..16).unwrap_or(&vs_hash);
    let final_dxil = cache_dir.join(format!("fs_vs_sm60_{h16}.dxil"));
    if final_dxil.is_file() {
        return Ok(final_dxil);
    }
    let dxc = toolchain.dxc_bin.as_ref().ok_or_else(|| {
        ReadbackError::DeviceUnavailable(
            "dxc.exe not found in Windows SDK or profile; required to build SM 6.0 fullscreen VS for DXIL MRT4"
                .to_string(),
        )
    })?;
    let nonce = BUILD_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_hlsl = cache_dir.join(format!("fs_vs_sm60_{h16}_{pid}_{nonce}.hlsl"));
    let tmp_dxil = cache_dir.join(format!("fs_vs_sm60_{h16}_{pid}_{nonce}.dxil"));
    std::fs::write(&tmp_hlsl, VS_HLSL.as_bytes())?;

    let mut cmd = Command::new(dxc);
    cmd.args(["-T", "vs_6_0", "-E", "main", "-O3", "-Fo"])
        .arg(&tmp_dxil)
        .arg(&tmp_hlsl);
    let out = run_bounded(&mut cmd, Vec::new(), Duration::from_secs(30), 262_144)?
        .ok_or_else(|| ReadbackError::Build("dxc.exe timed out compiling SM 6.0 VS".to_string()))?;
    let _ = std::fs::remove_file(&tmp_hlsl);
    if !out.status.success() || !tmp_dxil.is_file() {
        let _ = std::fs::remove_file(&tmp_dxil);
        return Err(ReadbackError::Build(format!(
            "dxc.exe failed compiling SM 6.0 VS: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    if std::fs::rename(&tmp_dxil, &final_dxil).is_err() {
        if !final_dxil.is_file() {
            std::fs::copy(&tmp_dxil, &final_dxil)?;
        }
        let _ = std::fs::remove_file(&tmp_dxil);
    }
    Ok(final_dxil)
}

/// Returns true if `bytes` is a DXBC container holding a `DXIL` or `ILDB` chunk (SM 6.x).
pub fn is_dxil_container(bytes: &[u8]) -> bool {
    if bytes.len() < 32 || bytes.get(0..4) != Some(b"DXBC") {
        return false;
    }
    let Some(cnt_bytes) = bytes.get(28..32) else {
        return false;
    };
    let chunk_count =
        u32::from_le_bytes([cnt_bytes[0], cnt_bytes[1], cnt_bytes[2], cnt_bytes[3]]) as usize;
    if chunk_count > 64 {
        return false;
    }
    for i in 0..chunk_count {
        let off_pos = 32usize.saturating_add(i.saturating_mul(4));
        let Some(ob) = bytes.get(off_pos..off_pos.saturating_add(4)) else {
            return false;
        };
        let chunk_off = u32::from_le_bytes([ob[0], ob[1], ob[2], ob[3]]) as usize;
        let Some(fourcc) = bytes.get(chunk_off..chunk_off.saturating_add(4)) else {
            return false;
        };
        if fourcc == b"DXIL" || fourcc == b"ILDB" {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locate_sources_from_both_cargo_layouts_and_an_external_target() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .unwrap();
        for layout in [
            "target/debug/deps",
            "target/debug/build/shader-verifier/test-hash/out",
            "target/x86_64-pc-windows-msvc/debug/build/sv_readback/test-hash/out",
        ] {
            assert_eq!(
                readback_root_from(Some(&root.join(layout)), None),
                Some(root)
            );
        }
        let caller = root.join("crates/cli");
        assert_eq!(readback_root_from(None, Some(&caller)), Some(root));
    }

    #[test]
    fn standalone_sources_are_local_to_the_installation() {
        let dir = std::env::temp_dir().join(format!("sv-native-root-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let native = dir.join(NATIVE_DIR);
        std::fs::create_dir_all(&native).unwrap();
        let nested = dir.join("other/bin");
        let checkout = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert_eq!(
            readback_root_from(Some(&dir), Some(checkout)),
            Some(dir.as_path())
        );
        assert_ne!(readback_root_from(Some(&nested), None), Some(dir.as_path()));
        for p in native.ancestors().take_while(|p| p.starts_with(&dir)) {
            std::fs::remove_dir(p).unwrap();
        }
    }
}
