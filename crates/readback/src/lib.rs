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

pub mod builder;
pub mod compare;
pub mod error;
pub mod protocol;
pub mod receipt;
pub mod repro;

pub use builder::{
    ensure_gpu_helper, ensure_vulkan_helper, existing_vulkan_helper, sha256_bytes, sha256_file,
    BuiltGpuHelper,
};
pub use compare::{
    compare_readback_bytes, ReadbackCompareResult, ReadbackComparisonKind, ReadbackComparisonSpec,
    ReadbackMismatch, ReadbackQuantFormat,
};
pub use error::ReadbackError;
pub use protocol::{
    probe_gpu_adapter, run_dual_sentinel_single, DualSentinelOutput, GpuAdapterInfo, ReadbackMode,
    SentinelDiff, SingleShaderRunParams, DEPTH_SENTINEL_PASS1, DEPTH_SENTINEL_PASS2,
    SENTINEL_PASS1_U32, SENTINEL_PASS2_U32,
};
pub use receipt::{
    GpuReadbackReceipt, GpuReadbackReceiptBody, ReadbackVerdict, GPU_READBACK_RECEIPT_SCHEMA,
};
pub use repro::{
    synthesize_repro, MappedSymbolEntry, ReproReadbackPlan, SynthesizedRepro,
    READBACK_REPRO_PLAN_SCHEMA,
};

use std::path::PathBuf;
use sv_ir::profile::ResolvedToolchain;

#[derive(Debug, Clone)]
pub struct ReadbackRequest {
    pub mode: ReadbackMode,
    pub old_shader: PathBuf,
    pub new_shader: PathBuf,
    pub vs_shader: Option<PathBuf>,
    pub input_bin: Option<PathBuf>,
    pub cbv_bin: Option<PathBuf>,
    pub output_bytes: u32,
    pub dispatch: [u32; 3],
    pub width: u32,
    pub height: u32,
    pub comparison: ReadbackComparisonSpec,
    pub require_hw_gpu: bool,
    pub allow_warp: bool,
    pub deterministic: bool,
}

fn sha_opt(path: &Option<PathBuf>) -> Result<Option<String>, ReadbackError> {
    match path {
        Some(p) => Ok(Some(sha256_file(p)?)),
        None => Ok(None),
    }
}

/// Runs the unified hardware GPU dual-sentinel differential readback loop for an old/new shader pair.
pub fn execute_readback_pair(
    req: &ReadbackRequest,
    toolchain: &ResolvedToolchain,
) -> Result<GpuReadbackReceipt, ReadbackError> {
    execute_pair(req, toolchain, None)
}

fn is_eligible_adapter(mode: ReadbackMode, device_kind: &str, allow_warp: bool) -> bool {
    device_kind == "HW_GPU"
        || (allow_warp
            && match mode {
                ReadbackMode::VulkanCompute => device_kind == "CPU_SW",
                _ => device_kind == "WARP",
            })
}

fn execute_pair(
    req: &ReadbackRequest,
    toolchain: &ResolvedToolchain,
    plan: Option<&ReproReadbackPlan>,
) -> Result<GpuReadbackReceipt, ReadbackError> {
    let old_shader_sha = sha256_file(&req.old_shader)?;
    let new_shader_sha = sha256_file(&req.new_shader)?;
    let input_sha = sha_opt(&req.input_bin)?;
    let cbv_sha = sha_opt(&req.cbv_bin)?;
    if plan.is_some_and(|p| {
        p.mode != req.mode
            || p.dispatch != req.dispatch
            || p.output_bytes != req.output_bytes
            || p.width != req.width
            || p.height != req.height
            || p.old_shader_sha256 != old_shader_sha
            || p.new_shader_sha256 != new_shader_sha
            || p.input_sha256 != input_sha
            || p.cbv_sha256 != cbv_sha
    }) {
        return Err(ReadbackError::Protocol(
            "readback inputs changed after synthesis".into(),
        ));
    }

    let vs = sha_opt(&req.vs_shader)?;
    let mut bindings = receipt::ReadbackBindings {
        dispatch: req.dispatch,
        width: req.width,
        height: req.height,
        requested_output_bytes: req.output_bytes,
        require_hw_gpu: req.require_hw_gpu,
        allow_warp: req.allow_warp,
        old_vs_sha256: vs.clone(),
        new_vs_sha256: vs,
    };

    let (depth_p1, depth_p2) = if req.mode == ReadbackMode::Dx12Mrt4 {
        (Some(DEPTH_SENTINEL_PASS1), Some(DEPTH_SENTINEL_PASS2))
    } else {
        (None, None)
    };

    let allow_warp = req.allow_warp && !req.require_hw_gpu;
    let mut helper_sha256 = "none".to_owned();
    let device = match req.mode {
        ReadbackMode::Metal => Err(ReadbackError::DeviceUnavailable(
            "APPLE_GPU_UNAVAILABLE: Metal hardware backend unavailable".into(),
        )),
        ReadbackMode::VulkanCompute => ensure_vulkan_helper(toolchain),
        _ => ensure_gpu_helper(toolchain),
    }
    .and_then(|helper| {
        helper_sha256 = helper.exe_sha256.clone();
        let adapter = probe_gpu_adapter(&helper.exe_path, allow_warp)?;
        let supported = match req.mode {
            ReadbackMode::Dx11Compute => adapter.d3d11_available,
            ReadbackMode::Dx12Compute | ReadbackMode::Dx12Mrt4 => adapter.d3d12_available,
            ReadbackMode::VulkanCompute => adapter.vulkan_available,
            ReadbackMode::Metal => false,
        };
        let eligible = is_eligible_adapter(req.mode, &adapter.device_kind, allow_warp);
        if !supported || !eligible {
            return Err(ReadbackError::DeviceUnavailable(format!(
                "no eligible adapter for {}",
                req.mode.as_helper_arg()
            )));
        }
        let old_params = SingleShaderRunParams {
            helper_exe: &helper.exe_path,
            toolchain,
            mode: req.mode,
            shader_path: &req.old_shader,
            vs_shader_path: req.vs_shader.as_deref(),
            input_bin: req.input_bin.as_deref(),
            cbv_bin: req.cbv_bin.as_deref(),
            output_bytes: req.output_bytes,
            dispatch: req.dispatch,
            width: req.width,
            height: req.height,
            allow_warp,
        };
        let old_res = run_dual_sentinel_single(&old_params)?;
        let new_params = SingleShaderRunParams {
            shader_path: &req.new_shader,
            ..old_params
        };
        let new_res = run_dual_sentinel_single(&new_params)?;
        if old_res.shader_sha256 != old_shader_sha || new_res.shader_sha256 != new_shader_sha {
            return Err(ReadbackError::Protocol(
                "executed shader digest differs from requested bytes".into(),
            ));
        }
        if !adapter.same_device(&old_res.adapter) || !adapter.same_device(&new_res.adapter) {
            return Err(ReadbackError::Protocol(
                "readback device differs from probed device".into(),
            ));
        }
        Ok((adapter, old_res, new_res))
    });
    let (adapter, old_res, new_res) = match device {
        Ok(pair) => pair,
        Err(error) => {
            // A repro plan also needs a sealed outcome on helper failure. Keep
            // helper diagnostics (which can include local paths) out of that file.
            let (verdict, detail) = match error {
                ReadbackError::DeviceUnavailable(reason) => (
                    ReadbackVerdict::NotExecuted,
                    if plan.is_some() && req.mode != ReadbackMode::Metal {
                        format!(
                            "{} backend or requested adapter unavailable",
                            req.mode.as_helper_arg()
                        )
                    } else {
                        reason
                    },
                ),
                e if plan.is_some() => {
                    eprintln!("GPU readback error: {e}");
                    (
                        ReadbackVerdict::ToolError,
                        "readback helper or result validation failed".into(),
                    )
                }
                e => return Err(e),
            };
            let body = GpuReadbackReceiptBody {
                bindings,
                schema_version: GPU_READBACK_RECEIPT_SCHEMA.to_string(),
                mode: req.mode,
                verdict,
                adapter_luid: None,
                adapter_name: "NONE".to_string(),
                vendor_id: "0x0000".to_string(),
                device_id: "0x0000".to_string(),
                driver_version: "unavailable".to_string(),
                device_kind: "UNAVAILABLE".to_string(),
                helper_sha256,
                old_shader_sha256: old_shader_sha,
                new_shader_sha256: new_shader_sha,
                input_sha256: input_sha,
                cbv_sha256: cbv_sha,
                sentinel_pass1_hex: format!("0x{SENTINEL_PASS1_U32:08x}"),
                sentinel_pass2_hex: format!("0x{SENTINEL_PASS2_U32:08x}"),
                depth_sentinel_pass1: depth_p1,
                depth_sentinel_pass2: depth_p2,
                old_run1_sha256: None,
                old_run2_sha256: None,
                new_run1_sha256: None,
                new_run2_sha256: None,
                dual_sentinel_passed: false,
                old_sentinel_diff: None,
                new_sentinel_diff: None,
                output_bytes: 0,
                comparison: req.comparison.clone(),
                compared_words: 0,
                mismatch_count: 0,
                max_abs_diff: 0.0,
                first_mismatch: None,
                detail,
            };
            return GpuReadbackReceipt::seal(body, None, req.deterministic);
        }
    };
    bindings.old_vs_sha256 = old_res.vs_sha256;
    bindings.new_vs_sha256 = new_res.vs_sha256;

    let total_ms = old_res
        .total_elapsed_ms
        .saturating_add(new_res.total_elapsed_ms);
    let dual_ok = old_res.dual_sentinel_passed && new_res.dual_sentinel_passed;
    let effective_bytes = old_res.pass1_bytes.len() as u32;

    if !dual_ok {
        let mut reasons = Vec::new();
        if let Some(d) = &old_res.first_sentinel_diff {
            reasons.push(format!(
                "old shader retained sentinel / non-deterministic write at {} word {} (pass1={}, pass2={})",
                d.region, d.word_index, d.pass1_u32_hex, d.pass2_u32_hex
            ));
        }
        if let Some(d) = &new_res.first_sentinel_diff {
            reasons.push(format!(
                "new shader retained sentinel / non-deterministic write at {} word {} (pass1={}, pass2={})",
                d.region, d.word_index, d.pass1_u32_hex, d.pass2_u32_hex
            ));
        }
        let body = GpuReadbackReceiptBody {
            bindings,
            schema_version: GPU_READBACK_RECEIPT_SCHEMA.to_string(),
            mode: req.mode,
            verdict: ReadbackVerdict::ToolError,
            adapter_luid: Some(adapter.adapter_luid),
            adapter_name: adapter.adapter_name,
            vendor_id: format!("0x{:04x}", adapter.vendor_id),
            device_id: format!("0x{:04x}", adapter.device_id),
            driver_version: adapter.driver_version,
            device_kind: adapter.device_kind,
            helper_sha256,
            old_shader_sha256: old_shader_sha,
            new_shader_sha256: new_shader_sha,
            input_sha256: input_sha,
            cbv_sha256: cbv_sha,
            sentinel_pass1_hex: format!("0x{SENTINEL_PASS1_U32:08x}"),
            sentinel_pass2_hex: format!("0x{SENTINEL_PASS2_U32:08x}"),
            depth_sentinel_pass1: depth_p1,
            depth_sentinel_pass2: depth_p2,
            old_run1_sha256: Some(old_res.pass1_sha256),
            old_run2_sha256: Some(old_res.pass2_sha256),
            new_run1_sha256: Some(new_res.pass1_sha256),
            new_run2_sha256: Some(new_res.pass2_sha256),
            dual_sentinel_passed: false,
            old_sentinel_diff: old_res.first_sentinel_diff,
            new_sentinel_diff: new_res.first_sentinel_diff,
            output_bytes: effective_bytes,
            comparison: req.comparison.clone(),
            compared_words: 0,
            mismatch_count: 0,
            max_abs_diff: 0.0,
            first_mismatch: None,
            detail: format!("DUAL_SENTINEL_FAILED: {}", reasons.join("; ")),
        };
        return GpuReadbackReceipt::seal(body, Some(total_ms), req.deterministic);
    }

    let cmp = compare_readback_bytes(&old_res.pass1_bytes, &new_res.pass1_bytes, &req.comparison);
    let verdict = if cmp.matched {
        ReadbackVerdict::Tested
    } else {
        ReadbackVerdict::Violation
    };
    let detail = if cmp.matched {
        format!(
            "dual-sentinel verified ({} words, max_abs_diff={:.6e}) on {} [{}]",
            cmp.compared_words, cmp.max_abs_diff, adapter.adapter_name, adapter.device_kind
        )
    } else {
        format!(
            "differential mismatch ({}/{} words differ, max_abs_diff={:.6e}) on {} [{}]",
            cmp.mismatch_count,
            cmp.compared_words,
            cmp.max_abs_diff,
            adapter.adapter_name,
            adapter.device_kind
        )
    };

    let body = GpuReadbackReceiptBody {
        bindings,
        schema_version: GPU_READBACK_RECEIPT_SCHEMA.to_string(),
        mode: req.mode,
        verdict,
        adapter_luid: Some(adapter.adapter_luid),
        adapter_name: adapter.adapter_name,
        vendor_id: format!("0x{:04x}", adapter.vendor_id),
        device_id: format!("0x{:04x}", adapter.device_id),
        driver_version: adapter.driver_version,
        device_kind: adapter.device_kind,
        helper_sha256,
        old_shader_sha256: old_shader_sha,
        new_shader_sha256: new_shader_sha,
        input_sha256: input_sha,
        cbv_sha256: cbv_sha,
        sentinel_pass1_hex: format!("0x{SENTINEL_PASS1_U32:08x}"),
        sentinel_pass2_hex: format!("0x{SENTINEL_PASS2_U32:08x}"),
        depth_sentinel_pass1: depth_p1,
        depth_sentinel_pass2: depth_p2,
        old_run1_sha256: Some(old_res.pass1_sha256),
        old_run2_sha256: Some(old_res.pass2_sha256),
        new_run1_sha256: Some(new_res.pass1_sha256),
        new_run2_sha256: Some(new_res.pass2_sha256),
        dual_sentinel_passed: true,
        old_sentinel_diff: None,
        new_sentinel_diff: None,
        output_bytes: effective_bytes,
        comparison: req.comparison.clone(),
        compared_words: cmp.compared_words,
        mismatch_count: cmp.mismatch_count,
        max_abs_diff: cmp.max_abs_diff,
        first_mismatch: cmp.first_mismatch,
        detail,
    };
    GpuReadbackReceipt::seal(body, Some(total_ms), req.deterministic)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_eligibility_uses_explicit_software_allowlist() {
        assert!(is_eligible_adapter(
            ReadbackMode::VulkanCompute,
            "HW_GPU",
            false
        ));
        assert!(!is_eligible_adapter(
            ReadbackMode::VulkanCompute,
            "CPU_SW",
            false
        ));
        assert!(is_eligible_adapter(
            ReadbackMode::VulkanCompute,
            "CPU_SW",
            true
        ));
        assert!(!is_eligible_adapter(
            ReadbackMode::VulkanCompute,
            "WARP",
            true
        ));
        assert!(!is_eligible_adapter(
            ReadbackMode::VulkanCompute,
            "UNKNOWN_KIND",
            true
        ));
        assert!(is_eligible_adapter(ReadbackMode::Dx12Compute, "WARP", true));
        assert!(!is_eligible_adapter(
            ReadbackMode::Dx12Compute,
            "CPU_SW",
            true
        ));
    }
}
