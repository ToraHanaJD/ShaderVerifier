use crate::error::DxbcError;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DxbcSignatureElement {
    pub stream: u32,
    pub semantic_name: String,
    pub semantic_index: u32,
    pub system_value_type: u32,
    pub component_type: u32,
    pub register: u32,
    pub mask: u8,
    pub rw_mask: u8,
    pub min_precision: u32,
}

impl DxbcSignatureElement {
    pub fn is_system_value(&self) -> bool {
        self.system_value_type != 0 || self.semantic_name.to_ascii_uppercase().starts_with("SV_")
    }

    pub fn component_type_name(&self) -> &'static str {
        match self.component_type {
            1 => "uint",
            2 => "int",
            3 => "float",
            _ => "unknown",
        }
    }
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, DxbcError> {
    let slice = bytes
        .get(off..off.saturating_add(4))
        .ok_or_else(|| DxbcError::Signature(format!("truncated signature u32 at {off}")))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| DxbcError::Signature("invalid u32 slice".into()))?;
    Ok(u32::from_le_bytes(arr))
}

pub(crate) fn read_cstr(bytes: &[u8], off: usize, max_len: usize) -> Result<String, DxbcError> {
    if off >= bytes.len() {
        return Err(DxbcError::Signature(format!(
            "string offset {off} exceeds payload length {}",
            bytes.len()
        )));
    }
    let tail = &bytes[off..];
    let limit = tail.len().min(max_len);
    let nul = tail[..limit]
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| DxbcError::Signature(format!("unterminated string at offset {off}")))?;
    Ok(String::from_utf8_lossy(&tail[..nul]).into_owned())
}

/// Parse `ISGN`/`OSGN`/`PCSG` (24-byte entries) or `ISG1`/`OSG1`/`OSG5`/`PSG1` (32-byte entries).
pub fn parse_signature_chunk(
    tag: &str,
    payload: &[u8],
) -> Result<Vec<DxbcSignatureElement>, DxbcError> {
    if payload.len() < 8 {
        return Err(DxbcError::Signature(format!(
            "signature chunk '{tag}' truncated ({} < 8 bytes)",
            payload.len()
        )));
    }
    let count = read_u32(payload, 0)? as usize;
    let _flags = read_u32(payload, 4)?;
    let (has_stream, has_min_prec, entry_size) = match tag {
        "ISGN" | "OSGN" | "PCSG" => (false, false, 24usize),
        "OSG5" => (true, false, 28usize),
        "ISG1" | "OSG1" | "PSG1" => (true, true, 32usize),
        _ => (false, false, 24usize),
    };
    let table_bytes = count
        .checked_mul(entry_size)
        .and_then(|n| n.checked_add(8))
        .ok_or_else(|| DxbcError::Signature(format!("signature '{tag}' table overflow")))?;
    if table_bytes > payload.len() {
        return Err(DxbcError::Signature(format!(
            "signature '{tag}' declares {count} elements ({table_bytes}B) > payload ({}B)",
            payload.len()
        )));
    }
    let mut elems = Vec::with_capacity(count);
    for i in 0..count {
        let mut off = 8 + i * entry_size;
        let stream = if has_stream {
            let s = read_u32(payload, off)?;
            off += 4;
            s
        } else {
            0
        };
        let name_offset = read_u32(payload, off)? as usize;
        let semantic_index = read_u32(payload, off + 4)?;
        let system_value_type = read_u32(payload, off + 8)?;
        let component_type = read_u32(payload, off + 12)?;
        let register = read_u32(payload, off + 16)?;
        let mask = *payload
            .get(off + 20)
            .ok_or_else(|| DxbcError::Signature("missing mask byte".into()))?;
        let rw_mask = *payload
            .get(off + 21)
            .ok_or_else(|| DxbcError::Signature("missing rw_mask byte".into()))?;
        let min_precision = if has_min_prec {
            read_u32(payload, off + 24)?
        } else {
            0
        };
        let semantic_name = read_cstr(payload, name_offset, 256)?;
        elems.push(DxbcSignatureElement {
            stream,
            semantic_name,
            semantic_index,
            system_value_type,
            component_type,
            register,
            mask,
            rw_mask,
            min_precision,
        });
    }
    Ok(elems)
}
