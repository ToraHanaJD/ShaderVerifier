use crate::error::DxbcError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// All 7 DXBC signature chunk tags tracked for exact signature identity comparison.
pub const SIGNATURE_CHUNK_TAGS: [&str; 7] =
    ["ISGN", "OSGN", "PCSG", "ISG1", "OSG1", "OSG5", "PSG1"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DxbcChunk {
    pub tag: String,
    pub offset: usize,
    pub payload_size: usize,
    pub sha256: String,
}

#[derive(Debug, Clone)]
pub struct DxbcContainer {
    pub container_sha256: String,
    pub total_size: usize,
    pub version: u32,
    pub chunks: Vec<DxbcChunk>,
    pub section_hashes: BTreeMap<String, String>,
    pub payloads: BTreeMap<String, Vec<u8>>,
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, DxbcError> {
    let slice = bytes
        .get(off..off.saturating_add(4))
        .ok_or_else(|| DxbcError::Container(format!("truncated u32 at offset {off}")))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| DxbcError::Container(format!("invalid u32 slice at offset {off}")))?;
    Ok(u32::from_le_bytes(arr))
}

/// Pure-Rust bounded DXBC container parser.
/// Rejects truncated headers, bad magic/version/size, misaligned/overlapping/duplicate chunks,
/// embedded DXIL/ILDB chunks, and missing or multiple SHDR/SHEX program chunks.
pub fn parse_dxbc_container(bytes: &[u8]) -> Result<DxbcContainer, DxbcError> {
    if bytes.len() < 32 {
        return Err(DxbcError::Container(format!(
            "DXBC container truncated: {} bytes (< 32)",
            bytes.len()
        )));
    }
    if bytes.get(0..4) != Some(b"DXBC") {
        return Err(DxbcError::Container(
            "invalid DXBC magic (expected 'DXBC')".into(),
        ));
    }
    let version = read_u32_le(bytes, 20)?;
    if version != 1 {
        return Err(DxbcError::Container(format!(
            "unsupported DXBC container version {version} (expected 1)"
        )));
    }
    let declared_size = read_u32_le(bytes, 24)? as usize;
    if declared_size != bytes.len() {
        return Err(DxbcError::Container(format!(
            "DXBC declared size {declared_size} != actual length {}",
            bytes.len()
        )));
    }
    let chunk_count = read_u32_le(bytes, 28)? as usize;
    let max_chunks = (declared_size - 32) / 4;
    if chunk_count == 0 || chunk_count > max_chunks {
        return Err(DxbcError::Container(format!(
            "invalid DXBC chunk count {chunk_count} (max {max_chunks})"
        )));
    }
    let dir_end = 32usize
        .checked_add(
            chunk_count
                .checked_mul(4)
                .ok_or_else(|| DxbcError::Container("chunk directory overflow".into()))?,
        )
        .ok_or_else(|| DxbcError::Container("chunk directory end overflow".into()))?;

    let mut offsets = Vec::with_capacity(chunk_count);
    for i in 0..chunk_count {
        let off = read_u32_le(bytes, 32 + 4 * i)? as usize;
        if off < dir_end || off >= declared_size {
            return Err(DxbcError::Container(format!(
                "chunk {i} offset {off} out of bounds [{dir_end}, {declared_size})"
            )));
        }
        if !off.is_multiple_of(4) {
            return Err(DxbcError::Container(format!(
                "chunk {i} offset {off} is not 4-byte aligned"
            )));
        }
        offsets.push(off);
    }

    let mut intervals: Vec<(usize, usize, String)> = Vec::with_capacity(chunk_count);
    let mut chunks = Vec::with_capacity(chunk_count);
    let mut section_hashes = BTreeMap::new();
    let mut payloads = BTreeMap::new();

    for (i, &off) in offsets.iter().enumerate() {
        let header_end = off
            .checked_add(8)
            .ok_or_else(|| DxbcError::Container("chunk header offset overflow".into()))?;
        if header_end > declared_size {
            return Err(DxbcError::Container(format!(
                "chunk {i} header truncated at offset {off}"
            )));
        }
        let tag_bytes = bytes
            .get(off..off + 4)
            .ok_or_else(|| DxbcError::Container("chunk tag out of bounds".into()))?;
        if !tag_bytes.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
            return Err(DxbcError::Container(format!(
                "chunk {i} has non-ASCII FourCC tag {:02x?}",
                tag_bytes
            )));
        }
        let tag = String::from_utf8_lossy(tag_bytes).into_owned();
        let payload_size = read_u32_le(bytes, off + 4)? as usize;
        let payload_end = header_end
            .checked_add(payload_size)
            .ok_or_else(|| DxbcError::Container("chunk payload end overflow".into()))?;
        if payload_end > declared_size {
            return Err(DxbcError::Container(format!(
                "chunk '{tag}' payload [{header_end}, {payload_end}) exceeds container size {declared_size}"
            )));
        }
        if payloads.contains_key(&tag) {
            return Err(DxbcError::Container(format!(
                "duplicate DXBC chunk tag '{tag}'"
            )));
        }
        if tag == "DXIL" || tag == "ILDB" {
            return Err(DxbcError::Container(format!(
                "unexpected DX12 chunk '{tag}' inside SM4/SM5 DXBC container"
            )));
        }
        let payload = bytes
            .get(header_end..payload_end)
            .ok_or_else(|| DxbcError::Container(format!("chunk '{tag}' slice failed")))?;
        let digest = hex::encode(Sha256::digest(payload));
        intervals.push((off, payload_end, tag.clone()));
        section_hashes.insert(tag.clone(), digest.clone());
        payloads.insert(tag.clone(), payload.to_vec());
        chunks.push(DxbcChunk {
            tag,
            offset: off,
            payload_size,
            sha256: digest,
        });
    }

    // Check strictly non-overlapping intervals
    intervals.sort_by_key(|(start, end, _)| (*start, *end));
    for pair in intervals.windows(2) {
        if let [prev, next] = pair {
            if prev.1 > next.0 {
                return Err(DxbcError::Container(format!(
                    "Overlapping DXBC chunks '{}' [{}..{}] and '{}' [{}..{}]",
                    prev.2, prev.0, prev.1, next.2, next.0, next.1
                )));
            }
        }
    }

    let program_chunks = ["SHDR", "SHEX"]
        .iter()
        .filter(|t| payloads.contains_key(**t))
        .count();
    if program_chunks != 1 {
        return Err(DxbcError::Container(format!(
            "DXBC container must contain exactly one SHDR or SHEX chunk (found {program_chunks})"
        )));
    }

    let container_sha256 = hex::encode(Sha256::digest(bytes));
    Ok(DxbcContainer {
        container_sha256,
        total_size: declared_size,
        version,
        chunks,
        section_hashes,
        payloads,
    })
}

impl DxbcContainer {
    pub fn program_chunk(&self) -> Option<(&'static str, &[u8])> {
        if let Some(p) = self.payloads.get("SHEX") {
            Some(("SHEX", p.as_slice()))
        } else if let Some(p) = self.payloads.get("SHDR") {
            Some(("SHDR", p.as_slice()))
        } else {
            None
        }
    }

    pub fn signature_hashes(&self) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for tag in SIGNATURE_CHUNK_TAGS {
            if let Some(h) = self.section_hashes.get(tag) {
                out.insert(tag.to_string(), h.clone());
            }
        }
        out
    }
}
