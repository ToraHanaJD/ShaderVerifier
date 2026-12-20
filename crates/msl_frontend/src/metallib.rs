use crate::error::MslError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

/// Magic bytes for Apple Metal library container (`MTLB`).
pub const MTLB_MAGIC: &[u8; 4] = b"MTLB";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetallibSummary {
    pub container_kind: String, // "apple_mtlb"
    pub byte_len: usize,
    pub sha256: String,
    pub file_version: Option<(u16, u16)>,
    pub function_names: Vec<String>,
    pub embedded_msl_sha256: Option<String>,
    pub embedded_mtlb_sha256: Option<String>,
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, MslError> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| MslError::Metallib(format!("truncated u16 at offset {off}")))?;
    let arr: [u8; 2] = slice
        .try_into()
        .map_err(|_| MslError::Metallib("invalid u16 slice".into()))?;
    Ok(u16::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, MslError> {
    let slice = bytes
        .get(off..off + 8)
        .ok_or_else(|| MslError::Metallib(format!("truncated u64 at offset {off}")))?;
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|_| MslError::Metallib("invalid u64 slice".into()))?;
    Ok(u64::from_le_bytes(arr))
}

/// Pure-Rust bounded parser for Apple `.metallib` (`MTLB`) binaries.
pub fn parse_metallib_bytes(bytes: &[u8]) -> Result<MetallibSummary, MslError> {
    if bytes.len() < 4 {
        return Err(MslError::Metallib(format!(
            "metallib too short ({} bytes, need >= 4)",
            bytes.len()
        )));
    }
    let sha256 = hex::encode(Sha256::digest(bytes));

    if bytes.get(0..4) == Some(MTLB_MAGIC.as_slice()) {
        // Apple MTLB header:
        // [0..4]   = "MTLB"
        // [4..12]  = version/platform/type metadata (optional if opaque identity fixture < 88 bytes)
        // [16..24] = file_size (u64) on full Apple metallib (>= 88 bytes)
        let mut file_version = None;
        let mut function_names = Vec::new();
        if bytes.len() >= 88 {
            let maj = read_u16_le(bytes, 6)?;
            let min = read_u16_le(bytes, 8)?;
            file_version = Some((maj, min));
            let declared_size = read_u64_le(bytes, 16)? as usize;
            if declared_size > 0 && declared_size > bytes.len() {
                return Err(MslError::Metallib(format!(
                    "MTLB declared size {declared_size} exceeds actual byte length {}",
                    bytes.len()
                )));
            }
            // Function list section at header offsets [24..32] (offset) and [32..40] (size)
            let fn_off = read_u64_le(bytes, 24)? as usize;
            let fn_size = read_u64_le(bytes, 32)? as usize;
            if fn_size > 0 {
                let fn_end = fn_off
                    .checked_add(fn_size)
                    .filter(|&e| e <= bytes.len())
                    .ok_or_else(|| {
                        MslError::Metallib(format!(
                            "MTLB function list [{fn_off}..+{fn_size}] out of bounds ({})",
                            bytes.len()
                        ))
                    })?;
                // Scan bounded NAME tags inside function list section
                let sec = &bytes[fn_off..fn_end];
                let mut i = 0usize;
                while i + 6 <= sec.len() {
                    if &sec[i..i + 4] == b"NAME" {
                        let tlen = u16::from_le_bytes([sec[i + 4], sec[i + 5]]) as usize;
                        if let Some(raw_name) = sec.get(i + 6..i + 6 + tlen) {
                            let trimmed = raw_name
                                .iter()
                                .copied()
                                .take_while(|&b| b != 0)
                                .collect::<Vec<u8>>();
                            if let Ok(s) = String::from_utf8(trimmed) {
                                if !s.is_empty() && !function_names.contains(&s) {
                                    function_names.push(s);
                                }
                            }
                            i += 6 + tlen;
                            continue;
                        }
                    }
                    i += 1;
                }
            }
        }
        return Ok(MetallibSummary {
            container_kind: "apple_mtlb".into(),
            byte_len: bytes.len(),
            sha256,
            file_version,
            function_names,
            embedded_msl_sha256: None,
            embedded_mtlb_sha256: None,
        });
    }

    Err(MslError::Metallib(format!(
        "unrecognized Metal binary header bytes {:02x?} (expected 'MTLB')",
        &bytes[..4]
    )))
}

pub fn parse_metallib_file(path: &Path) -> Result<MetallibSummary, MslError> {
    let bytes = std::fs::read(path)
        .map_err(|e| MslError::Io(format!("failed reading {}: {e}", path.display())))?;
    parse_metallib_bytes(&bytes)
}
