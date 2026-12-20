use crate::error::DxilError;
use std::collections::BTreeMap;
use sv_ir::{sha256_hex, ShaderStage};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxilSigElement {
    pub sig_id: u32,
    pub stream: u32,
    pub semantic_name: String,
    pub semantic_index: u32,
    pub system_value: u32,
    pub component_type: u32,
    pub register: u32,
    pub mask: u8,
    pub rw_mask: u8,
    pub min_precision: u32,
}

#[derive(Debug, Clone)]
pub struct DxilContainer {
    pub container_sha256: String,
    pub retail_digest: [u8; 16],
    pub is_retail_signed: bool,
    pub parts: BTreeMap<String, Vec<u8>>,
    pub shader_stage: ShaderStage,
    pub shader_model: String,
    pub dxil_version: (u32, u32),
    pub sfi0_flags: u64,
    pub native_fp16: bool,
    pub input_signature: Vec<DxilSigElement>,
    pub primitive_signature: Vec<DxilSigElement>,
    pub output_signature: Vec<DxilSigElement>,
    pub bitcode: Vec<u8>,
}

fn region(data: &[u8], offset: usize, size: usize) -> Result<&[u8], DxilError> {
    offset
        .checked_add(size)
        .and_then(|end| data.get(offset..end))
        .ok_or_else(|| {
            DxilError::Bitcode(format!(
                "DXContainer range at {offset} of length {size} exceeds {}",
                data.len()
            ))
        })
}

fn field<const N: usize>(data: &[u8], offset: usize) -> Result<[u8; N], DxilError> {
    region(data, offset, N)?
        .try_into()
        .map_err(|_| DxilError::Bitcode("truncated DXContainer field".into()))
}

fn read_u32_le(data: &[u8], off: usize) -> Result<u32, DxilError> {
    Ok(u32::from_le_bytes(field(data, off)?))
}

fn parse_sig_part(part: &[u8]) -> Result<Vec<DxilSigElement>, DxilError> {
    let count = read_u32_le(part, 0)? as usize;
    let base = read_u32_le(part, 4)? as usize;
    let size = count
        .checked_mul(32)
        .ok_or_else(|| DxilError::Bitcode("signature size overflow".into()))?;
    let table = region(part, base, size)?;
    let mut elems = Vec::new();
    elems
        .try_reserve(count)
        .map_err(|e| DxilError::Bitcode(e.to_string()))?;
    for (i, row) in table.as_chunks::<32>().0.iter().enumerate() {
        let name_off = read_u32_le(row, 4)? as usize;
        let name = part
            .get(name_off..)
            .and_then(|s| s.split_inclusive(|&b| b == 0).next())
            .and_then(|name| name.strip_suffix(&[0]))
            .ok_or_else(|| DxilError::Bitcode("invalid signature name".into()))?;
        let [mask, rw_mask] = field(row, 24)?;
        elems.push(DxilSigElement {
            sig_id: i as u32,
            stream: read_u32_le(row, 0)?,
            semantic_name: String::from_utf8_lossy(name).into_owned(),
            semantic_index: read_u32_le(row, 8)?,
            system_value: read_u32_le(row, 12)?,
            component_type: read_u32_le(row, 16)?,
            register: read_u32_le(row, 20)?,
            mask,
            rw_mask,
            min_precision: read_u32_le(row, 28)?,
        });
    }
    Ok(elems)
}

pub(super) fn program_bitcode(part: &[u8]) -> Result<&[u8], DxilError> {
    if region(part, 8, 4)? != b"DXIL" {
        return Err(DxilError::Container("invalid DXIL program magic".into()));
    }
    let offset = read_u32_le(part, 16)? as usize;
    let size = read_u32_le(part, 20)? as usize;
    let start = 8usize
        .checked_add(offset)
        .ok_or_else(|| DxilError::Bitcode("bitcode offset overflow".into()))?;
    region(part, start, size)
}

pub fn parse_dxil_container(bytes: &[u8]) -> Result<DxilContainer, DxilError> {
    if region(bytes, 0, 4)? != b"DXBC" {
        return Err(DxilError::Container(
            "invalid DXContainer magic (expected DXBC)".into(),
        ));
    }
    let container_sha256 = sha256_hex(bytes);
    let retail_digest: [u8; 16] = field(bytes, 4)?;
    let is_retail_signed = retail_digest.iter().any(|&b| b != 0);
    let declared_size = read_u32_le(bytes, 24)? as usize;
    let bytes = region(bytes, 0, declared_size)?;
    let count = read_u32_le(bytes, 28)? as usize;
    let table_size = count
        .checked_mul(4)
        .ok_or_else(|| DxilError::Bitcode("part table overflow".into()))?;
    let table = region(bytes, 32, table_size)?;
    let mut parts = BTreeMap::new();
    for entry in table.as_chunks::<4>().0 {
        let offset = read_u32_le(entry, 0)? as usize;
        let part = bytes
            .get(offset..)
            .ok_or_else(|| DxilError::Bitcode("invalid part offset".into()))?;
        let fourcc = String::from_utf8_lossy(region(part, 0, 4)?).into_owned();
        let size = read_u32_le(part, 4)? as usize;
        if parts
            .insert(fourcc.clone(), region(part, 8, size)?.to_vec())
            .is_some()
        {
            return Err(DxilError::Bitcode(format!(
                "duplicate DXContainer part {fourcc}"
            )));
        }
    }

    let dxil_part = parts
        .get("DXIL")
        .or_else(|| parts.get("ILDB"))
        .ok_or_else(|| DxilError::Container("DXContainer missing DXIL/ILDB part".into()))?;
    if dxil_part.len() < 24 {
        return Err(DxilError::Bitcode("DXIL part shorter than 24 bytes".into()));
    }
    let prog_ver = read_u32_le(dxil_part, 0)?;
    let kind_code = prog_ver >> 16;
    let major = (prog_ver >> 4) & 0xf;
    let minor = prog_ver & 0xf;
    let (stage_prefix, shader_stage) = match kind_code {
        0 => ("ps", ShaderStage::Ps),
        1 => ("vs", ShaderStage::Vs),
        2 => ("gs", ShaderStage::Gs),
        3 => ("hs", ShaderStage::Hs),
        4 => ("ds", ShaderStage::Ds),
        5 => ("cs", ShaderStage::Cs),
        6 => ("lib", ShaderStage::Lib),
        13 => ("ms", ShaderStage::Ms),
        14 => ("as", ShaderStage::As),
        _ => ("unknown", ShaderStage::Unknown),
    };
    let shader_model = format!("{stage_prefix}_{major}_{minor}");
    let dxil_ver_raw = read_u32_le(dxil_part, 12)?;
    let dxil_version = ((dxil_ver_raw >> 8) & 0xff, dxil_ver_raw & 0xff);
    let bitcode = program_bitcode(dxil_part)?.to_vec();
    let sfi0_flags = match parts.get("SFI0") {
        Some(sfi) => u64::from_le_bytes(field(sfi, 0)?),
        None => 0,
    };
    let native_fp16 = (sfi0_flags & (1u64 << 19)) != 0;

    let input_signature = match parts.get("ISG1") {
        Some(p) => parse_sig_part(p)?,
        None => vec![],
    };
    let output_signature = match parts.get("OSG1") {
        Some(p) => parse_sig_part(p)?,
        None => vec![],
    };

    let primitive_signature = parts
        .get("PSG1")
        .map(|p| parse_sig_part(p))
        .transpose()?
        .unwrap_or_default();
    Ok(DxilContainer {
        primitive_signature,
        container_sha256,
        retail_digest,
        is_retail_signed,
        parts,
        shader_stage,
        shader_model,
        dxil_version,
        sfi0_flags,
        native_fp16,
        input_signature,
        output_signature,
        bitcode,
    })
}
