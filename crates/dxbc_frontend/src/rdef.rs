use crate::error::DxbcError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DxbcResourceBinding {
    pub name: String,
    pub input_type: u32,
    pub resource_class: String, // "CBV" | "SRV" | "UAV" | "Sampler" | "Other"
    pub view_kind: String, // "cbuffer" | "texture" | "structured" | "raw" | "typed_uav" | "sampler" | "other"
    pub return_type: u32,
    pub dimension: u32,
    pub num_samples: u32,
    pub bind_point: u32,
    pub bind_count: u32,
    pub flags: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DxbcCBufferVar {
    pub name: String,
    pub byte_offset: u32,
    pub byte_size: u32,
    pub scalar_type: String, // "float" | "uint" | "int" | "bool" | "other"
    pub rows: u16,
    pub cols: u16,
    pub elements: u16,
    pub is_min_precision: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DxbcCBufferDesc {
    pub name: String,
    pub cb_type: u32, // 0=CBUFFER, 1=TBUFFER, 3=RESOURCE_BIND_INFO (StructuredBuffer $Element)
    pub byte_size: u32,
    pub bind_point: Option<u32>,
    pub variables: Vec<DxbcCBufferVar>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DxbcReflection {
    pub shader_model_major: u8,
    pub shader_model_minor: u8,
    pub program_type: u16,
    pub flags: u32,
    pub creator: String,
    pub bindings: Vec<DxbcResourceBinding>,
    pub cbuffers: Vec<DxbcCBufferDesc>,
    /// Map resource name -> structured `$Element` scalar type (`"float"` / `"uint"` / `"int"`).
    pub structured_element_types: BTreeMap<String, String>,
    /// Map `(cb_slot, byte_offset)` -> `(cbuffer_name, var_name, scalar_type)` for contract symbol binding.
    pub cbuffer_field_map: BTreeMap<String, (u32, u32, u32, String)>, // alias -> (cb_slot, reg, comp, scalar_type)
    pub has_min_precision: bool,
}

fn read_u16(bytes: &[u8], off: usize) -> Result<u16, DxbcError> {
    let slice = bytes
        .get(off..off.saturating_add(2))
        .ok_or_else(|| DxbcError::Reflection(format!("truncated RDEF u16 at {off}")))?;
    let arr: [u8; 2] = slice
        .try_into()
        .map_err(|_| DxbcError::Reflection("invalid u16 slice".into()))?;
    Ok(u16::from_le_bytes(arr))
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, DxbcError> {
    let slice = bytes
        .get(off..off.saturating_add(4))
        .ok_or_else(|| DxbcError::Reflection(format!("truncated RDEF u32 at {off}")))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| DxbcError::Reflection("invalid u32 slice".into()))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_cstr(bytes: &[u8], off: usize) -> Result<String, DxbcError> {
    if off >= bytes.len() {
        return Err(DxbcError::Reflection(format!(
            "RDEF string offset {off} out of bounds ({})",
            bytes.len()
        )));
    }
    let tail = &bytes[off..];
    let limit = tail.len().min(512);
    let nul = tail[..limit]
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| DxbcError::Reflection(format!("unterminated RDEF string at {off}")))?;
    Ok(String::from_utf8_lossy(&tail[..nul]).into_owned())
}

fn classify_binding(input_type: u32) -> (&'static str, &'static str) {
    match input_type {
        0 => ("CBV", "cbuffer"),
        1 => ("SRV", "tbuffer"),
        2 => ("SRV", "texture"),
        3 => ("Sampler", "sampler"),
        4 => ("UAV", "typed_uav"),
        5 => ("SRV", "structured"),
        6 => ("UAV", "structured"),
        7 => ("SRV", "raw"),
        8 => ("UAV", "raw"),
        9..=11 => ("UAV", "structured"),
        _ => ("Other", "other"),
    }
}

fn classify_var_base_type(base_type: u32) -> (&'static str, bool) {
    match base_type {
        1 => ("bool", false),
        2 => ("int", false),
        3 => ("float", false),
        19 | 20 => ("uint", false),
        38 | 39 => ("float", true), // MIN16FLOAT / MIN10FLOAT
        40 | 41 => ("int", true),   // MIN12INT / MIN16INT
        42 => ("uint", true),       // MIN16UINT
        _ => ("other", false),
    }
}

pub fn parse_rdef_chunk(payload: &[u8]) -> Result<DxbcReflection, DxbcError> {
    if payload.len() < 28 {
        return Err(DxbcError::Reflection(format!(
            "RDEF chunk truncated ({} < 28 bytes)",
            payload.len()
        )));
    }
    let cb_count = read_u32(payload, 0)? as usize;
    let cb_offset = read_u32(payload, 4)? as usize;
    let bind_count = read_u32(payload, 8)? as usize;
    let bind_offset = read_u32(payload, 12)? as usize;
    let minor = payload[16];
    let major = payload[17];
    let program_type = read_u16(payload, 18)?;
    let flags = read_u32(payload, 20)?;
    let creator_offset = read_u32(payload, 24)? as usize;
    let creator = if creator_offset > 0 && creator_offset < payload.len() {
        read_cstr(payload, creator_offset)?
    } else {
        String::new()
    };

    let is_rd11 = payload.get(28..32) == Some(b"RD11");
    let var_stride = if is_rd11 { 40usize } else { 24usize };

    let mut bindings = Vec::with_capacity(bind_count.min(256));
    let mut cb_name_to_slot: BTreeMap<String, u32> = BTreeMap::new();
    if bind_count > 0 {
        let end = bind_offset
            .checked_add(
                bind_count
                    .checked_mul(32)
                    .ok_or_else(|| DxbcError::Reflection("RDEF binding table overflow".into()))?,
            )
            .ok_or_else(|| DxbcError::Reflection("RDEF binding end overflow".into()))?;
        if end > payload.len() {
            return Err(DxbcError::Reflection(format!(
                "RDEF binding table [{bind_offset}..{end}) exceeds payload ({})",
                payload.len()
            )));
        }
        for i in 0..bind_count {
            let off = bind_offset + i * 32;
            let name_off = read_u32(payload, off)? as usize;
            let input_type = read_u32(payload, off + 4)?;
            let return_type = read_u32(payload, off + 8)?;
            let dimension = read_u32(payload, off + 12)?;
            let num_samples = read_u32(payload, off + 16)?;
            let bind_point = read_u32(payload, off + 20)?;
            let bind_count_range = read_u32(payload, off + 24)?;
            let u_flags = read_u32(payload, off + 28)?;
            let name = read_cstr(payload, name_off)?;
            let (cls, view) = classify_binding(input_type);
            if cls == "CBV" {
                cb_name_to_slot.insert(name.clone(), bind_point);
            }
            bindings.push(DxbcResourceBinding {
                name,
                input_type,
                resource_class: cls.to_string(),
                view_kind: view.to_string(),
                return_type,
                dimension,
                num_samples,
                bind_point,
                bind_count: bind_count_range,
                flags: u_flags,
            });
        }
    }

    let mut cbuffers = Vec::with_capacity(cb_count.min(128));
    let mut structured_element_types = BTreeMap::new();
    let mut cbuffer_field_map = BTreeMap::new();
    let mut has_min_precision = false;

    if cb_count > 0 {
        let end = cb_offset
            .checked_add(
                cb_count
                    .checked_mul(24)
                    .ok_or_else(|| DxbcError::Reflection("RDEF cbuffer table overflow".into()))?,
            )
            .ok_or_else(|| DxbcError::Reflection("RDEF cbuffer end overflow".into()))?;
        if end > payload.len() {
            return Err(DxbcError::Reflection(format!(
                "RDEF cbuffer table [{cb_offset}..{end}) exceeds payload ({})",
                payload.len()
            )));
        }
        for i in 0..cb_count {
            let off = cb_offset + i * 24;
            let name_off = read_u32(payload, off)? as usize;
            let var_count = read_u32(payload, off + 4)? as usize;
            let var_offset = read_u32(payload, off + 8)? as usize;
            let byte_size = read_u32(payload, off + 12)?;
            let _cb_flags = read_u32(payload, off + 16)?;
            let cb_type = read_u32(payload, off + 20)?;
            let name = read_cstr(payload, name_off)?;
            let bind_point = cb_name_to_slot.get(&name).copied();

            let mut vars = Vec::with_capacity(var_count.min(256));
            if var_count > 0 {
                let vend = var_offset
                    .checked_add(var_count.checked_mul(var_stride).ok_or_else(|| {
                        DxbcError::Reflection("RDEF variable table overflow".into())
                    })?)
                    .ok_or_else(|| DxbcError::Reflection("RDEF variable end overflow".into()))?;
                if vend > payload.len() {
                    return Err(DxbcError::Reflection(format!(
                        "RDEF variable table [{var_offset}..{vend}) exceeds payload ({})",
                        payload.len()
                    )));
                }
                for j in 0..var_count {
                    let voff = var_offset + j * var_stride;
                    let vname_off = read_u32(payload, voff)? as usize;
                    let start_offset = read_u32(payload, voff + 4)?;
                    let vsize = read_u32(payload, voff + 8)?;
                    if start_offset
                        .checked_add(vsize)
                        .is_none_or(|end| end > byte_size)
                    {
                        return Err(DxbcError::Reflection(
                            "variable exceeds declared buffer size".into(),
                        ));
                    }
                    let _vflags = read_u32(payload, voff + 12)?;
                    let type_off = read_u32(payload, voff + 16)? as usize;
                    let vname = read_cstr(payload, vname_off)?;

                    let (scalar_type, rows, cols, elements, is_min) = if type_off.saturating_add(16)
                        <= payload.len()
                    {
                        let _tclass = read_u16(payload, type_off)?;
                        let tbase = u32::from(read_u16(payload, type_off + 2)?);
                        let trows = read_u16(payload, type_off + 4)?;
                        let tcols = read_u16(payload, type_off + 6)?;
                        let telems = read_u16(payload, type_off + 8)?;
                        let (st, minp) = classify_var_base_type(tbase);
                        (st.to_string(), trows, tcols, telems, minp)
                    } else {
                        return Err(DxbcError::Reflection("type descriptor outside RDEF".into()));
                    };
                    if is_min {
                        has_min_precision = true;
                    }
                    if cb_type == 3 && vname == "$Element" && vsize == 4 * u32::from(cols.max(1)) {
                        structured_element_types.insert(name.clone(), scalar_type.clone());
                    }
                    if cb_type == 0 {
                        if let Some(slot) = bind_point {
                            let comps = usize::from(cols.max(1)).min(4);
                            let axes = ['x', 'y', 'z', 'w'];
                            if comps == 1 && rows <= 1 && elements == 0 {
                                let reg = start_offset / 16;
                                let comp = (start_offset % 16) / 4;
                                cbuffer_field_map.insert(
                                    format!("{name}.{vname}"),
                                    (slot, reg, comp, scalar_type.clone()),
                                );
                                cbuffer_field_map.entry(vname.clone()).or_insert((
                                    slot,
                                    reg,
                                    comp,
                                    scalar_type.clone(),
                                ));
                            } else if rows <= 1 && elements == 0 {
                                for (c, &ax) in axes.iter().take(comps).enumerate() {
                                    let boff = start_offset
                                        .checked_add((c as u32) * 4)
                                        .ok_or_else(|| {
                                            DxbcError::Reflection("field offset overflow".into())
                                        })?;
                                    let reg = boff / 16;
                                    let comp = (boff % 16) / 4;
                                    cbuffer_field_map.insert(
                                        format!("{name}.{vname}.{ax}"),
                                        (slot, reg, comp, scalar_type.clone()),
                                    );
                                    cbuffer_field_map.entry(format!("{vname}.{ax}")).or_insert((
                                        slot,
                                        reg,
                                        comp,
                                        scalar_type.clone(),
                                    ));
                                }
                            }
                        }
                    }
                    vars.push(DxbcCBufferVar {
                        name: vname,
                        byte_offset: start_offset,
                        byte_size: vsize,
                        scalar_type,
                        rows,
                        cols,
                        elements,
                        is_min_precision: is_min,
                    });
                }
            }
            cbuffers.push(DxbcCBufferDesc {
                name,
                cb_type,
                byte_size,
                bind_point,
                variables: vars,
            });
        }
    }

    Ok(DxbcReflection {
        shader_model_major: major,
        shader_model_minor: minor,
        program_type,
        flags,
        creator,
        bindings,
        cbuffers,
        structured_element_types,
        cbuffer_field_map,
        has_min_precision,
    })
}
