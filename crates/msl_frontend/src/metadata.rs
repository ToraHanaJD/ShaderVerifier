use crate::error::MslError;
use crate::metallib::parse_metallib_file;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use sv_ir::is_valid_sha256_hex;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MslMetadata {
    #[serde(default)]
    pub os_target: Option<String>, // "macos" | "ios"
    #[serde(default)]
    pub msl_version: Option<String>, // e.g. "2.0", "2.3"
    #[serde(default)]
    pub fast_math: Option<bool>,
    #[serde(default)]
    pub invariant_float_math: Option<bool>,
    #[serde(default)]
    pub local_size: Option<[u32; 3]>,
    #[serde(default)]
    pub msl_sha256: Option<String>,
    #[serde(default)]
    pub metallib_sha256: Option<String>,
    #[serde(default)]
    pub metal_compiler_args: Vec<String>,
    #[serde(default)]
    pub min_os_flag: Option<String>,
    #[serde(default)]
    pub entry_point: Option<String>,
    #[serde(default)]
    pub stage: Option<String>,
}

impl Default for MslMetadata {
    fn default() -> Self {
        Self {
            os_target: Some("macos".into()),
            msl_version: Some("2.0".into()),
            fast_math: Some(false),
            invariant_float_math: None,
            local_size: None,
            msl_sha256: None,
            metallib_sha256: None,
            metal_compiler_args: Vec::new(),
            min_os_flag: None,
            entry_point: None,
            stage: None,
        }
    }
}

/// Strictly validated sampling footprint certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampleFootprintCert {
    pub id: String,
    pub texture_view_sha256: String,
    pub sampler_state_sha256: String,
    pub global_normalized_uv: bool,
    pub view_kind: String,
    pub max_abs_derivative_uv: [f64; 2],
    pub max_uv_delta: f64,
    pub per_side_abs_error: f64,
    pub max_abs_result: f64,
}

impl SampleFootprintCert {
    /// Strict typed parser matching `fp_envelopes.Footprint.parse` (rejects non-string hashes,
    /// stringified derivative arrays, NaN/Inf/negative bounds, etc.).
    pub fn parse_strict(val: &Value) -> Option<Self> {
        let obj = val.as_object()?;
        let id = obj.get("id")?.as_str()?.trim();
        if id.is_empty() {
            return None;
        }
        let tex_sha = obj.get("texture_view_sha256")?.as_str()?;
        let smp_sha = obj.get("sampler_state_sha256")?.as_str()?;
        if !is_valid_sha256_hex(tex_sha) || !is_valid_sha256_hex(smp_sha) {
            return None;
        }
        let global_norm = obj.get("global_normalized_uv")?.as_bool()?;
        let view_kind = obj.get("view_kind")?.as_str()?.trim();
        if view_kind.is_empty() {
            return None;
        }
        let deriv_arr = obj.get("max_abs_derivative_uv")?.as_array()?;
        if deriv_arr.len() != 2 {
            return None;
        }
        let d0 = deriv_arr[0].as_f64()?;
        let d1 = deriv_arr[1].as_f64()?;
        if !d0.is_finite() || !d1.is_finite() || d0 < 0.0 || d1 < 0.0 {
            return None;
        }
        let max_uv_delta = obj.get("max_uv_delta")?.as_f64()?;
        let per_side_abs_error = obj.get("per_side_abs_error")?.as_f64()?;
        let max_abs_result = obj.get("max_abs_result")?.as_f64()?;
        if !max_uv_delta.is_finite()
            || max_uv_delta < 0.0
            || !per_side_abs_error.is_finite()
            || per_side_abs_error < 0.0
            || !max_abs_result.is_finite()
            || max_abs_result < 0.0
        {
            return None;
        }
        Some(Self {
            id: id.to_string(),
            texture_view_sha256: tex_sha.to_ascii_lowercase(),
            sampler_state_sha256: smp_sha.to_ascii_lowercase(),
            global_normalized_uv: global_norm,
            view_kind: view_kind.to_string(),
            max_abs_derivative_uv: [d0, d1],
            max_uv_delta,
            per_side_abs_error,
            max_abs_result,
        })
    }
}

/// Named device + compiler FP16 FTZ precision contract (`test_shared_half_flush_requires_a_named_device_and_compiler`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalPrecisionContract {
    pub device: String,
    pub compiler: String,
    pub ftz_fp16: bool,
}

impl MetalPrecisionContract {
    /// Strict validation: `device` and `compiler` MUST be non-empty JSON strings (not bools/ints/whitespace).
    pub fn parse_strict(val: &Value) -> Option<Self> {
        let obj = val.as_object()?;
        let dev = obj.get("device")?.as_str()?.trim();
        let comp = obj.get("compiler")?.as_str()?.trim();
        let ftz = obj.get("ftz_fp16")?.as_bool()?;
        if dev.is_empty() || comp.is_empty() {
            return None;
        }
        Some(Self {
            device: dev.to_string(),
            compiler: comp.to_string(),
            ftz_fp16: ftz,
        })
    }
}

/// Validated offline deployment flags extracted from `metal_compiler_args` / `min_os_flag`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedDeploymentFlags {
    pub os_target: String,
    pub offline_target_flags: Vec<String>,
    pub preserve_invariance: bool,
    pub fast_math_flag: Option<bool>,
}

/// Strictly validate offline Metal compiler flags against the allow-list.
/// Rejects `-D...`, conflicting deployment targets, wrong OS target flags, and unknown flags.
pub fn validate_metal_compiler_flags(
    os_target: &str,
    compiler_args: &[String],
    min_os_flag: Option<&str>,
) -> Result<ValidatedDeploymentFlags, MslError> {
    let os_norm = os_target.trim().to_ascii_lowercase();
    if !matches!(os_norm.as_str(), "macos" | "ios") {
        return Err(MslError::Companion(format!(
            "unsupported Metal os_target '{os_target}' (expected 'macos' or 'ios')"
        )));
    }

    let mut min_flags: Vec<String> = Vec::new();
    let mut preserve_invariance = false;
    let mut fast_math_flag: Option<bool> = None;

    let mut all_flags: Vec<&str> = compiler_args.iter().map(String::as_str).collect();
    if let Some(mf) = min_os_flag {
        if !mf.trim().is_empty() {
            all_flags.push(mf.trim());
        }
    }

    for raw in all_flags {
        let flag = raw.trim();
        if flag.is_empty() {
            continue;
        }
        if flag == "-c" {
            continue;
        }
        if flag == "-fpreserve-invariance" {
            preserve_invariance = true;
            continue;
        }
        if flag == "-fno-fast-math" {
            if fast_math_flag == Some(true) {
                return Err(MslError::Companion(
                    "conflicting -ffast-math and -fno-fast-math flags".into(),
                ));
            }
            fast_math_flag = Some(false);
            continue;
        }
        if flag == "-ffast-math" {
            if fast_math_flag == Some(false) {
                return Err(MslError::Companion(
                    "conflicting -ffast-math and -fno-fast-math flags".into(),
                ));
            }
            fast_math_flag = Some(true);
            continue;
        }
        if let Some(ver) = flag.strip_prefix("-mmacosx-version-min=") {
            if os_norm != "macos" {
                return Err(MslError::Companion(format!(
                    "flag '{flag}' is incompatible with os_target='{os_norm}'"
                )));
            }
            if !is_valid_version_token(ver) {
                return Err(MslError::Companion(format!(
                    "invalid deployment version in '{flag}'"
                )));
            }
            if !min_flags.contains(&flag.to_string()) {
                min_flags.push(flag.to_string());
            }
            continue;
        }
        if let Some(ver) = flag
            .strip_prefix("-mios-version-min=")
            .or_else(|| flag.strip_prefix("-miphoneos-version-min="))
        {
            if os_norm != "ios" {
                return Err(MslError::Companion(format!(
                    "flag '{flag}' is incompatible with os_target='{os_norm}'"
                )));
            }
            if !is_valid_version_token(ver) {
                return Err(MslError::Companion(format!(
                    "invalid deployment version in '{flag}'"
                )));
            }
            if !min_flags.contains(&flag.to_string()) {
                min_flags.push(flag.to_string());
            }
            continue;
        }
        if let Some(std_arg) = flag.strip_prefix("-std=") {
            if (os_norm == "macos" && std_arg.starts_with("macos-metal"))
                || (os_norm == "ios" && std_arg.starts_with("ios-metal"))
            {
                continue;
            }
            return Err(MslError::Companion(format!(
                "standard flag '{flag}' conflicts with os_target='{os_norm}'"
            )));
        }
        // Reject preprocessor defines (-D...) and any unrecognized/unreproducible flag!
        return Err(MslError::Companion(format!(
            "unreproducible or disallowed Metal compiler flag '{flag}'"
        )));
    }

    if min_flags.len() > 1 {
        return Err(MslError::Companion(format!(
            "conflicting deployment target flags: {}",
            min_flags.join(", ")
        )));
    }

    Ok(ValidatedDeploymentFlags {
        os_target: os_norm,
        offline_target_flags: min_flags,
        preserve_invariance,
        fast_math_flag,
    })
}

fn is_valid_version_token(v: &str) -> bool {
    let parts: Vec<&str> = v.split('.').collect();
    !parts.is_empty()
        && parts.len() <= 3
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedCompanionReceipt {
    pub msl_sha256: String,
    pub metallib_sha256: Option<String>,
    pub resmap_sha256: Option<String>,
    pub os_target: String,
    pub msl_version: Option<String>,
    pub fast_math: bool,
    pub invariant_float_math: bool,
    pub offline_target_flags: Vec<String>,
    pub local_size: Option<[u32; 3]>,
}

/// Strictly verify companion `resmap.json` and optional `.metallib` identity bindings against
/// the raw `.metal` bytes and declared metadata.
pub fn verify_strict_companion(
    msl_raw_bytes: &[u8],
    metallib_path: Option<&Path>,
    resmap_path: Option<&Path>,
    declared: &MslMetadata,
) -> Result<VerifiedCompanionReceipt, MslError> {
    let actual_msl_sha = hex::encode(Sha256::digest(msl_raw_bytes));
    if let Some(exp) = &declared.msl_sha256 {
        if !exp.eq_ignore_ascii_case(&actual_msl_sha) {
            return Err(MslError::Companion(format!(
                "msl_sha256 mismatch: declared {exp} != actual {actual_msl_sha}"
            )));
        }
    }

    if declared.metallib_sha256.is_some() && metallib_path.is_none() {
        return Err(MslError::Companion("declared metallib is missing".into()));
    }
    if metallib_path.is_some() && declared.metallib_sha256.is_none() && resmap_path.is_none() {
        return Err(MslError::Companion(
            "missing expected metallib_sha256".into(),
        ));
    }
    let actual_lib_sha = if let Some(lp) = metallib_path {
        let lib = parse_metallib_file(lp)?;
        if let Some(exp) = &declared.metallib_sha256 {
            if !exp.eq_ignore_ascii_case(&lib.sha256) {
                return Err(MslError::Companion(format!(
                    "metallib_sha256 mismatch: declared {exp} != actual {}",
                    lib.sha256
                )));
            }
        }
        Some(lib.sha256)
    } else {
        None
    };

    let mut eff_os = declared
        .os_target
        .clone()
        .unwrap_or_else(|| "macos".to_string());
    let mut eff_msl_ver = declared.msl_version.clone();
    let mut eff_fast_math = declared.fast_math.unwrap_or(false);
    let mut eff_invariant = declared.invariant_float_math.unwrap_or(true);
    let mut eff_local_size = declared.local_size;
    let mut all_args = declared.metal_compiler_args.clone();
    let mut resmap_sha = None;

    if let Some(rp) = resmap_path {
        let raw = std::fs::read(rp).map_err(|e| {
            MslError::Companion(format!("failed reading resmap {}: {e}", rp.display()))
        })?;
        resmap_sha = Some(hex::encode(Sha256::digest(&raw)));
        let val: Value = serde_json::from_slice(&raw)
            .map_err(|e| MslError::Companion(format!("invalid resmap JSON: {e}")))?;
        let obj = val
            .as_object()
            .ok_or_else(|| MslError::Companion("resmap JSON root must be an object".into()))?;

        // Must bind to at least msl_sha256 or metallib_sha256!
        let map_msl = obj.get("msl_sha256").and_then(Value::as_str);
        let map_lib = obj.get("metallib_sha256").and_then(Value::as_str);
        if map_msl.is_none() && map_lib.is_none() {
            return Err(MslError::Companion(
                "resmap.json is unbound (missing both msl_sha256 and metallib_sha256)".into(),
            ));
        }
        if actual_lib_sha.is_some() && map_msl.is_none() && declared.msl_sha256.is_none() {
            return Err(MslError::Companion(
                "companion does not bind the provided MSL source".into(),
            ));
        }
        if let Some(ms) = map_msl {
            if !ms.eq_ignore_ascii_case(&actual_msl_sha) {
                return Err(MslError::Companion(format!(
                    "resmap.json msl_sha256 {ms} != actual {actual_msl_sha}"
                )));
            }
        }
        if let Some(ls) = map_lib {
            let Some(ref actual_lib) = actual_lib_sha else {
                return Err(MslError::Companion(
                    "resmap.json binds metallib_sha256 but no .metallib artifact was provided"
                        .into(),
                ));
            };
            if !ls.eq_ignore_ascii_case(actual_lib) {
                return Err(MslError::Companion(format!(
                    "resmap.json metallib_sha256 {ls} != actual {actual_lib}"
                )));
            }
        } else if actual_lib_sha.is_some() && declared.metallib_sha256.is_none() {
            return Err(MslError::Companion(
                "resmap.json does not bind provided .metallib".into(),
            ));
        }

        // Strict boolean typing for invariant_float_math and fast_math (reject strings like "false"!)
        if let Some(iv) = obj.get("invariant_float_math") {
            let b = iv.as_bool().ok_or_else(|| {
                MslError::Companion("resmap invariant_float_math must be a JSON boolean".into())
            })?;
            if let Some(decl_inv) = declared.invariant_float_math {
                if decl_inv != b {
                    return Err(MslError::Companion(format!(
                        "resmap invariant_float_math={b} contradicts declared {decl_inv}"
                    )));
                }
            }
            eff_invariant = b;
        }
        if let Some(fm) = obj.get("fast_math") {
            let b = fm.as_bool().ok_or_else(|| {
                MslError::Companion("resmap fast_math must be a JSON boolean".into())
            })?;
            if let Some(decl_fm) = declared.fast_math {
                if decl_fm != b {
                    return Err(MslError::Companion(format!(
                        "resmap fast_math={b} contradicts declared {decl_fm}"
                    )));
                }
            }
            eff_fast_math = b;
        }
        if let Some(ot) = obj.get("os_target") {
            let s = ot
                .as_str()
                .ok_or_else(|| MslError::Companion("resmap os_target must be a string".into()))?;
            if let Some(decl_os) = &declared.os_target {
                if !decl_os.eq_ignore_ascii_case(s) {
                    return Err(MslError::Companion(format!(
                        "resmap os_target='{s}' cannot retarget declared '{decl_os}'"
                    )));
                }
            }
            eff_os = s.to_ascii_lowercase();
        }
        if let Some(mv) = obj.get("msl_version") {
            let s = mv
                .as_str()
                .ok_or_else(|| MslError::Companion("resmap msl_version must be a string".into()))?;
            if let Some(decl_mv) = &declared.msl_version {
                if decl_mv != s {
                    return Err(MslError::Companion(format!(
                        "resmap msl_version='{s}' cannot retarget declared '{decl_mv}'"
                    )));
                }
            }
            eff_msl_ver = Some(s.to_string());
        }
        if let Some(ls) = obj.get("local_size") {
            let arr = ls
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or_else(|| MslError::Companion("resmap local_size must be [x,y,z]".into()))?;
            let x = arr[0]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| MslError::Companion("invalid local_size[0]".into()))?;
            let y = arr[1]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| MslError::Companion("invalid local_size[1]".into()))?;
            let z = arr[2]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| MslError::Companion("invalid local_size[2]".into()))?;
            if let Some(dl) = declared.local_size {
                if dl != [x, y, z] {
                    return Err(MslError::Companion(format!(
                        "resmap local_size {:?} contradicts declared {:?}",
                        [x, y, z],
                        dl
                    )));
                }
            }
            eff_local_size = Some([x, y, z]);
        }
        if let Some(args_v) = obj.get("metal_compiler_args") {
            let arr = args_v.as_array().ok_or_else(|| {
                MslError::Companion("resmap metal_compiler_args must be an array of strings".into())
            })?;
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    MslError::Companion(
                        "resmap metal_compiler_args element must be a string".into(),
                    )
                })?;
                all_args.push(s.to_string());
            }
        }
    }

    if actual_lib_sha.is_some() && resmap_path.is_none() && declared.msl_sha256.is_none() {
        return Err(MslError::Companion(
            "missing expected msl_sha256 for companion".into(),
        ));
    }
    if eff_local_size.is_some_and(|size| size.contains(&0)) {
        return Err(MslError::Companion(
            "local_size axes must be positive".into(),
        ));
    }
    let flags = validate_metal_compiler_flags(&eff_os, &all_args, declared.min_os_flag.as_deref())?;
    if let Some(fm_flag) = flags.fast_math_flag {
        if fm_flag && !eff_fast_math {
            return Err(MslError::Companion(
                "resmap metal_compiler_args contains -ffast-math contradicting fast_math=false"
                    .into(),
            ));
        }
        eff_fast_math = eff_fast_math || fm_flag;
    }

    Ok(VerifiedCompanionReceipt {
        msl_sha256: actual_msl_sha,
        metallib_sha256: actual_lib_sha,
        resmap_sha256: resmap_sha,
        os_target: flags.os_target,
        msl_version: eff_msl_ver,
        fast_math: eff_fast_math,
        invariant_float_math: eff_invariant || flags.preserve_invariance,
        offline_target_flags: flags.offline_target_flags,
        local_size: eff_local_size,
    })
}

/// Parse a `sample_footprints` JSON object (`{ "msl:buffer:0:id2/buffer:0:id3": { ... } }`).
pub fn parse_sample_footprints_map(val: &Value) -> BTreeMap<String, SampleFootprintCert> {
    let mut out = BTreeMap::new();
    if let Some(obj) = val.as_object() {
        for (k, v) in obj {
            if let Some(cert) = SampleFootprintCert::parse_strict(v) {
                out.insert(k.clone(), cert);
            }
        }
    }
    out
}
