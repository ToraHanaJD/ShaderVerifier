use crate::error::IrError;
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Serialize any `Serialize` value into deterministic pretty JSON:
/// - All object keys at every nesting depth sorted lexicographically (via `serde_json::Value` `BTreeMap`)
/// - UTF-8 encoded
/// - LF (`\n`) line endings with a single trailing LF
pub fn to_canonical_json_string<T: Serialize>(value: &T) -> Result<String, IrError> {
    let v = serde_json::to_value(value)?;
    let mut s = serde_json::to_string_pretty(&v)?;
    if s.contains('\r') {
        s = s.replace("\r\n", "\n");
    }
    s.push('\n');
    Ok(s)
}

/// Serialize any `Serialize` value into compact deterministic JSON bytes for hashing.
pub fn to_compact_canonical_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>, IrError> {
    let v = serde_json::to_value(value)?;
    let bytes = serde_json::to_vec(&v)?;
    Ok(bytes)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

pub fn sha256_file(path: &Path) -> Result<String, IrError> {
    #[cfg(windows)]
    let bytes = {
        use std::os::windows::ffi::OsStrExt;
        if path.is_absolute() && path.as_os_str().encode_wide().count() >= 220 {
            let full = std::path::absolute(path)?;
            if let Some(s) = full.to_str() {
                if !s.starts_with(r"\\?\") && !s.starts_with(r"\\.\") {
                    let extended = match s.strip_prefix(r"\\") {
                        Some(unc) => format!(r"\\?\UNC\{unc}"),
                        None => format!(r"\\?\{s}"),
                    };
                    std::fs::read(extended)?
                } else {
                    std::fs::read(path)?
                }
            } else {
                std::fs::read(path)?
            }
        } else {
            std::fs::read(path)?
        }
    };
    #[cfg(not(windows))]
    let bytes = std::fs::read(path)?;
    Ok(sha256_hex(&bytes))
}

pub fn sha256_canonical_json<T: Serialize>(value: &T) -> Result<String, IrError> {
    let bytes = to_compact_canonical_bytes(value)?;
    Ok(sha256_hex(&bytes))
}

pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Format current UTC wall-clock time as RFC-3339 `YYYY-MM-DDTHH:MM:SSZ` using pure Rust `std`.
pub fn utc_now_rfc3339() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs() as i64;
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400);
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant civil_from_days algorithm (exact proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Strip ONLY top-level `timestamp_utc` from an `evidence_receipt.v1` JSON document and return
/// the SHA-256 digest of the canonical bytes.
pub fn receipt_digest_without_timestamp(receipt_json_bytes: &[u8]) -> Result<String, IrError> {
    let mut val: Value = serde_json::from_slice(receipt_json_bytes)?;
    if let Some(obj) = val.as_object_mut() {
        obj.remove("timestamp_utc");
    } else {
        return Err(IrError::Schema(
            "evidence_receipt.v1 root must be a JSON object".into(),
        ));
    }
    let canonical = to_canonical_json_string(&val)?;
    Ok(sha256_hex(canonical.as_bytes()))
}

/// Strip both `timestamp_utc` and `obligations[].elapsed_ms` for non-deterministic timing mode checks.
pub fn receipt_digest_without_timing(receipt_json_bytes: &[u8]) -> Result<String, IrError> {
    let mut val: Value = serde_json::from_slice(receipt_json_bytes)?;
    if let Some(obj) = val.as_object_mut() {
        obj.remove("timestamp_utc");
        if let Some(obs) = obj.get_mut("obligations").and_then(Value::as_array_mut) {
            for ob in obs {
                if let Some(ob_obj) = ob.as_object_mut() {
                    ob_obj.remove("elapsed_ms");
                }
            }
        }
    } else {
        return Err(IrError::Schema(
            "evidence_receipt.v1 root must be a JSON object".into(),
        ));
    }
    let canonical = to_canonical_json_string(&val)?;
    Ok(sha256_hex(canonical.as_bytes()))
}
