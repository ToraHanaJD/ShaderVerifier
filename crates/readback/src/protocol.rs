use crate::builder::{ensure_dxil_fullscreen_vs, is_dxil_container, sha256_bytes};
use crate::error::ReadbackError;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use sv_ir::profile::ResolvedToolchain;
use sv_ir::subprocess::run_bounded;

pub const SENTINEL_PASS1_U32: u32 = 0xDEAD_BEEF;
pub const SENTINEL_PASS2_U32: u32 = 0x5A5A_A5A5;
pub const DEPTH_SENTINEL_PASS1: f32 = 1.0;
pub const DEPTH_SENTINEL_PASS2: f32 = 0.875;
const GPU_EXEC_TIMEOUT_SECS: u64 = 30;
const GPU_STDOUT_LIMIT: usize = 512 * 1024;

static RUN_NONCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadbackMode {
    Dx11Compute,
    Dx12Compute,
    Dx12Mrt4,
    VulkanCompute,
    Metal,
}

impl ReadbackMode {
    pub fn as_helper_arg(self) -> &'static str {
        match self {
            Self::Dx11Compute => "dx11_compute",
            Self::Dx12Compute => "dx12_compute",
            Self::Dx12Mrt4 => "dx12_mrt4",
            Self::VulkanCompute => "vulkan_compute",
            Self::Metal => "metal",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    pub adapter_name: String,
    pub adapter_luid: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: String,
    pub device_kind: String,
    pub d3d11_available: bool,
    pub d3d12_available: bool,
    #[serde(default)]
    pub vulkan_available: bool,
}

#[derive(Debug, Deserialize)]
struct HelperProbeJson {
    ok: bool,
    adapter_name: String,
    adapter_luid: String,
    vendor_id: u32,
    device_id: u32,
    driver_version: String,
    device_kind: String,
    d3d11_available: bool,
    d3d12_available: bool,
    #[serde(default)]
    vulkan_available: bool,
}

#[derive(Debug, Deserialize)]
struct HelperRunJson {
    ok: bool,
    mode: String,
    sentinel_u32: String,
    shader_sha256: String,
    vs_sha256: String,
    adapter_name: String,
    adapter_luid: String,
    vendor_id: u32,
    device_id: u32,
    driver_version: String,
    device_kind: String,
    elapsed_ms: u64,
    output_bytes: u32,
}

#[derive(Debug, Clone)]
pub struct SinglePassOutput {
    pub shader_sha256: String,
    pub vs_sha256: String,
    pub bytes: Vec<u8>,
    pub sha256: String,
    pub adapter: GpuAdapterInfo,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SentinelDiff {
    pub word_index: usize,
    pub pass1_u32_hex: String,
    pub pass2_u32_hex: String,
    pub region: String,
}

#[derive(Debug, Clone)]
pub struct DualSentinelOutput {
    pub shader_sha256: String,
    pub pass1_bytes: Vec<u8>,
    pub vs_sha256: Option<String>,
    pub pass1_sha256: String,
    pub pass2_sha256: String,
    pub adapter: GpuAdapterInfo,
    pub total_elapsed_ms: u64,
    pub dual_sentinel_passed: bool,
    pub first_sentinel_diff: Option<SentinelDiff>,
}

pub struct SingleShaderRunParams<'a> {
    pub helper_exe: &'a Path,
    pub toolchain: &'a ResolvedToolchain,
    pub mode: ReadbackMode,
    pub shader_path: &'a Path,
    pub vs_shader_path: Option<&'a Path>,
    pub input_bin: Option<&'a Path>,
    pub cbv_bin: Option<&'a Path>,
    pub output_bytes: u32,
    pub dispatch: [u32; 3],
    pub width: u32,
    pub height: u32,
    pub allow_warp: bool,
}

pub fn probe_gpu_adapter(
    helper_exe: &Path,
    allow_warp: bool,
) -> Result<GpuAdapterInfo, ReadbackError> {
    let mut cmd = Command::new(helper_exe);
    cmd.arg("--probe");
    if allow_warp {
        cmd.arg("--allow-warp");
    }
    let out = run_bounded(
        &mut cmd,
        Vec::new(),
        Duration::from_secs(GPU_EXEC_TIMEOUT_SECS),
        GPU_STDOUT_LIMIT,
    )?
    .ok_or_else(|| ReadbackError::Tool("GPU helper --probe timed out".to_string()))?;

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        if err.contains("no hardware D3D12 GPU adapter available")
            || err.contains("no hardware Vulkan GPU adapter available")
            || err.contains("Vulkan loader library unavailable")
        {
            return Err(ReadbackError::DeviceUnavailable(err.trim().into()));
        }
        return Err(ReadbackError::Tool(format!(
            "GPU probe failed (exit={:?}): {}",
            out.status.code(),
            err.trim()
        )));
    }
    let parsed: HelperProbeJson = serde_json::from_slice(&out.stdout)?;
    if !parsed.ok {
        return Err(ReadbackError::DeviceUnavailable(
            "GPU probe returned ok=false".to_string(),
        ));
    }
    Ok(GpuAdapterInfo {
        adapter_name: parsed.adapter_name,
        adapter_luid: parsed.adapter_luid,
        vendor_id: parsed.vendor_id,
        device_id: parsed.device_id,
        driver_version: parsed.driver_version,
        device_kind: parsed.device_kind,
        d3d11_available: parsed.d3d11_available,
        d3d12_available: parsed.d3d12_available,
        vulkan_available: parsed.vulkan_available,
    })
}

impl GpuAdapterInfo {
    pub fn same_device(&self, other: &Self) -> bool {
        self.adapter_luid == other.adapter_luid
            && self.vendor_id == other.vendor_id
            && self.device_id == other.device_id
            && self.adapter_name == other.adapter_name
            && self.driver_version == other.driver_version
            && self.device_kind == other.device_kind
    }
}

fn expected_bytes(params: &SingleShaderRunParams<'_>) -> Result<u32, ReadbackError> {
    match params.mode {
        ReadbackMode::Dx11Compute | ReadbackMode::Dx12Compute | ReadbackMode::VulkanCompute
            if params.output_bytes > 0 && params.output_bytes.is_multiple_of(4) =>
        {
            Ok(params.output_bytes)
        }
        ReadbackMode::Dx12Mrt4
            if (1..=256).contains(&params.width) && (1..=256).contains(&params.height) =>
        {
            Ok(params.width * params.height * 68)
        }
        _ => Err(ReadbackError::Protocol(
            "invalid readback dimensions or output length".into(),
        )),
    }
}

struct OutputFile(PathBuf);

impl Drop for OutputFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn run_single_pass(
    params: &SingleShaderRunParams<'_>,
    resolved_vs: Option<&Path>,
    sentinel_u32: u32,
    depth_sentinel: f32,
) -> Result<SinglePassOutput, ReadbackError> {
    let nonce = RUN_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let expected = expected_bytes(params)?;
    let cleanup = OutputFile(std::env::temp_dir().join(format!("sv_rb_{pid}_{nonce}.bin")));
    let out_file = &cleanup.0;

    let mut cmd = Command::new(params.helper_exe);
    cmd.arg("--mode")
        .arg(params.mode.as_helper_arg())
        .arg("--shader")
        .arg(params.shader_path)
        .arg("--out-bin")
        .arg(out_file)
        .arg("--sentinel-u32")
        .arg(format!("0x{sentinel_u32:08x}"));

    if params.allow_warp {
        cmd.arg("--allow-warp");
    }
    if let Some(vs) = resolved_vs {
        cmd.arg("--vs-shader").arg(vs);
    }
    if let Some(inp) = params.input_bin {
        cmd.arg("--input-bin").arg(inp);
    }
    if let Some(cbv) = params.cbv_bin {
        cmd.arg("--cbv-bin").arg(cbv);
    }
    match params.mode {
        ReadbackMode::Dx11Compute | ReadbackMode::Dx12Compute | ReadbackMode::VulkanCompute => {
            cmd.arg("--output-bytes")
                .arg(params.output_bytes.to_string())
                .arg("--dispatch")
                .arg(format!(
                    "{},{},{}",
                    params.dispatch[0], params.dispatch[1], params.dispatch[2]
                ));
        }
        ReadbackMode::Dx12Mrt4 => {
            cmd.arg("--width")
                .arg(params.width.to_string())
                .arg("--height")
                .arg(params.height.to_string())
                .arg("--depth-sentinel")
                .arg(format!("{depth_sentinel}"));
        }
        ReadbackMode::Metal => {
            return Err(ReadbackError::DeviceUnavailable(
                "APPLE_GPU_UNAVAILABLE".to_string(),
            ));
        }
    }

    let out = run_bounded(
        &mut cmd,
        Vec::new(),
        Duration::from_secs(GPU_EXEC_TIMEOUT_SECS),
        GPU_STDOUT_LIMIT,
    )?;

    let out = match out {
        Some(o) => o,
        None => {
            return Err(ReadbackError::Tool(
                "GPU readback helper timed out (30s)".to_string(),
            ));
        }
    };

    if !out.status.success() {
        let stderr_s = String::from_utf8_lossy(&out.stderr);
        return Err(ReadbackError::Tool(format!(
            "GPU helper failed (exit={:?}): {}",
            out.status.code(),
            stderr_s.trim()
        )));
    }

    let parsed: HelperRunJson = serde_json::from_slice(&out.stdout)?;
    if !parsed.ok {
        return Err(ReadbackError::Tool(
            "GPU helper returned ok=false".to_string(),
        ));
    }

    if parsed.mode != params.mode.as_helper_arg()
        || parsed.sentinel_u32 != format!("0x{sentinel_u32:08x}")
    {
        return Err(ReadbackError::Protocol(
            "helper response does not match requested mode/sentinel".into(),
        ));
    }
    if parsed.output_bytes != expected || std::fs::metadata(out_file)?.len() != u64::from(expected)
    {
        return Err(ReadbackError::Protocol(format!(
            "expected {expected} bytes of readback"
        )));
    }
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(out_file)?
        .take(u64::from(expected) + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() != expected as usize {
        return Err(ReadbackError::Protocol(format!(
            "readback output size mismatch: file has {} bytes, helper reported {}",
            bytes.len(),
            parsed.output_bytes
        )));
    }
    let sha = sha256_bytes(&bytes);
    Ok(SinglePassOutput {
        shader_sha256: parsed.shader_sha256,
        vs_sha256: parsed.vs_sha256,
        bytes,
        sha256: sha,
        adapter: GpuAdapterInfo {
            adapter_name: parsed.adapter_name,
            adapter_luid: parsed.adapter_luid,
            vendor_id: parsed.vendor_id,
            device_id: parsed.device_id,
            driver_version: parsed.driver_version,
            device_kind: parsed.device_kind,
            d3d11_available: params.mode == ReadbackMode::Dx11Compute,
            d3d12_available: matches!(
                params.mode,
                ReadbackMode::Dx12Compute | ReadbackMode::Dx12Mrt4
            ),
            vulkan_available: params.mode == ReadbackMode::VulkanCompute,
        },
        elapsed_ms: parsed.elapsed_ms,
    })
}

fn classify_mrt4_word_region(word_index: usize, width: u32, height: u32) -> String {
    let pixels = (width as usize).saturating_mul(height as usize);
    let rtv_words = pixels.saturating_mul(4);
    if rtv_words == 0 {
        return "unknown".to_string();
    }
    let slice = word_index / rtv_words;
    if slice < 4 {
        format!("RTV{slice}")
    } else {
        "DSV".to_string()
    }
}

/// Executes a shader TWICE with two distinct sentinel patterns (`0xDEADBEEF` / `1.0f` and
/// `0x5A5AA5A5` / `0.875f`) and enforces exact word-for-word equality across both passes.
/// Any unwritten lane retains its respective sentinel and fails the dual-sentinel check,
/// while a shader that legitimately writes `0xDEADBEEF` passes because both runs write `0xDEADBEEF`.
pub fn run_dual_sentinel_single(
    params: &SingleShaderRunParams<'_>,
) -> Result<DualSentinelOutput, ReadbackError> {
    let auto_vs: Option<PathBuf> =
        if params.mode == ReadbackMode::Dx12Mrt4 && params.vs_shader_path.is_none() {
            let ps_bytes = std::fs::read(params.shader_path)?;
            if is_dxil_container(&ps_bytes) {
                Some(ensure_dxil_fullscreen_vs(params.toolchain)?)
            } else {
                None
            }
        } else {
            None
        };
    let resolved_vs = params.vs_shader_path.or(auto_vs.as_deref());

    let vs_sha256 = resolved_vs.map(crate::sha256_file).transpose()?;
    let p1 = run_single_pass(
        params,
        resolved_vs,
        SENTINEL_PASS1_U32,
        DEPTH_SENTINEL_PASS1,
    )?;
    let p2 = run_single_pass(
        params,
        resolved_vs,
        SENTINEL_PASS2_U32,
        DEPTH_SENTINEL_PASS2,
    )?;

    if p1.shader_sha256 != p2.shader_sha256 || p1.vs_sha256 != p2.vs_sha256 {
        return Err(ReadbackError::Protocol(
            "shader bytes changed between sentinel passes".into(),
        ));
    }
    if params.mode == ReadbackMode::Dx12Mrt4
        && (p1.vs_sha256.len() != 64
            || !p1.vs_sha256.bytes().all(|b| b.is_ascii_hexdigit())
            || vs_sha256
                .as_ref()
                .is_some_and(|expected| expected != &p1.vs_sha256))
    {
        return Err(ReadbackError::Protocol(
            "MRT vertex shader digest mismatch".into(),
        ));
    }
    let vs_sha256 = (params.mode == ReadbackMode::Dx12Mrt4).then_some(p1.vs_sha256);
    if !p1.adapter.same_device(&p2.adapter) {
        return Err(ReadbackError::Protocol(
            "adapter changed between sentinel passes".into(),
        ));
    }
    if p1.bytes.len() != p2.bytes.len() || !p1.bytes.len().is_multiple_of(4) {
        return Err(ReadbackError::Protocol(format!(
            "dual-sentinel length mismatch: pass1={} pass2={}",
            p1.bytes.len(),
            p2.bytes.len()
        )));
    }

    let words = p1.bytes.len() / 4;
    let mut first_diff: Option<SentinelDiff> = None;
    for i in 0..words {
        let start = i * 4;
        let (Some(s1), Some(s2)) = (
            p1.bytes.get(start..start + 4),
            p2.bytes.get(start..start + 4),
        ) else {
            break;
        };
        let w1 = u32::from_le_bytes([s1[0], s1[1], s1[2], s1[3]]);
        let w2 = u32::from_le_bytes([s2[0], s2[1], s2[2], s2[3]]);
        if w1 != w2 {
            let region = match params.mode {
                ReadbackMode::Dx12Mrt4 => classify_mrt4_word_region(i, params.width, params.height),
                ReadbackMode::Dx11Compute | ReadbackMode::Dx12Compute => "UAV0".to_string(),
                ReadbackMode::VulkanCompute => "SSBO2".to_string(),
                ReadbackMode::Metal => "METAL".to_string(),
            };
            first_diff = Some(SentinelDiff {
                word_index: i,
                pass1_u32_hex: format!("0x{w1:08x}"),
                pass2_u32_hex: format!("0x{w2:08x}"),
                region,
            });
            break;
        }
    }

    let dual_sentinel_passed = first_diff.is_none();
    Ok(DualSentinelOutput {
        shader_sha256: p1.shader_sha256,
        pass1_bytes: p1.bytes,
        vs_sha256,
        pass1_sha256: p1.sha256,
        pass2_sha256: p2.sha256,
        adapter: p1.adapter,
        total_elapsed_ms: p1.elapsed_ms.saturating_add(p2.elapsed_ms),
        dual_sentinel_passed,
        first_sentinel_diff: first_diff,
    })
}
