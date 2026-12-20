use crate::ast::*;
use crate::error::GlesError;
use std::collections::BTreeMap;

fn round_up(val: u32, align: u32) -> Result<u32, GlesError> {
    if align <= 1 {
        return Ok(val);
    }
    let rem = val % align;
    if rem == 0 {
        Ok(val)
    } else {
        val.checked_add(align - rem)
            .ok_or_else(|| GlesError::Layout("layout byte offset overflow".into()))
    }
}

/// Compute exact GLSL ES `std140` or `std430` `(byte_size, byte_align, array_stride)` for a type.
/// Note: in BOTH `std140` and `std430`, `vec3` has alignment 16 bytes (4 words) and size 12 bytes (3 words)!
/// In `std140`, array element stride and struct alignment are rounded up to a multiple of 16 bytes (`vec4`).
pub fn compute_type_layout(
    ty: &GlesType,
    is_std140: bool,
    structs: &BTreeMap<String, GlesStructDecl>,
    depth: usize,
) -> Result<(Option<u32>, u32, Option<u32>), GlesError> {
    if depth > 16 {
        return Err(GlesError::Layout(
            "recursive struct layout depth exceeded".into(),
        ));
    }
    match ty {
        GlesType::Scalar(_) => Ok((Some(4), 4, None)),
        GlesType::Vector { len, .. } => match *len {
            2 => Ok((Some(8), 8, None)),
            3 => Ok((Some(12), 16, None)),
            4 => Ok((Some(16), 16, None)),
            other => Err(GlesError::Layout(format!(
                "invalid GLSL vector length {other}"
            ))),
        },
        GlesType::Matrix { cols, rows } => {
            let col_ty = GlesType::Vector {
                elem: GlesScalar::Float,
                len: *rows,
            };
            let (csz_opt, calign, _) = compute_type_layout(&col_ty, is_std140, structs, depth + 1)?;
            let csz = csz_opt.unwrap_or(16);
            let align = if is_std140 { calign.max(16) } else { calign };
            let stride = round_up(csz, align)?;
            let total = stride
                .checked_mul(u32::from(*cols))
                .ok_or_else(|| GlesError::Layout("matrix layout size overflow".into()))?;
            Ok((Some(total), align, Some(stride)))
        }
        GlesType::Array { elem, len } => {
            let (esz_opt, ealign, _) = compute_type_layout(elem, is_std140, structs, depth + 1)?;
            let esz = esz_opt
                .ok_or_else(|| GlesError::Layout("nested unsized array is illegal".into()))?;
            let align = if is_std140 { ealign.max(16) } else { ealign };
            let stride = round_up(esz, align)?;
            let total = match len {
                Some(n) => Some(
                    stride
                        .checked_mul(*n)
                        .ok_or_else(|| GlesError::Layout("array layout size overflow".into()))?,
                ),
                None => None, // runtime-sized SSBO tail array (`float data[]`)
            };
            Ok((total, align, Some(stride)))
        }
        GlesType::Struct(name) => {
            let st = structs
                .get(name)
                .ok_or_else(|| GlesError::Layout(format!("unknown struct '{name}' in layout")))?;
            let mut cursor = 0u32;
            let mut max_align = if is_std140 { 16u32 } else { 1u32 };
            for f in &st.fields {
                let (fsz_opt, fa, _) = compute_type_layout(&f.ty, is_std140, structs, depth + 1)?;
                let fsz = fsz_opt.ok_or_else(|| {
                    GlesError::Layout(format!("unsized field '{}' inside struct '{name}'", f.name))
                })?;
                max_align = max_align.max(fa);
                cursor = round_up(cursor, fa)?;
                cursor = cursor
                    .checked_add(fsz)
                    .ok_or_else(|| GlesError::Layout("struct layout overflow".into()))?;
            }
            let total = round_up(cursor, max_align)?;
            Ok((Some(total), max_align, None))
        }
        other => Err(GlesError::Layout(format!(
            "unsupported type {:?} in interface block layout",
            other
        ))),
    }
}

/// Compute and validate byte offsets for every field of a UBO/SSBO interface block.
/// Rejects `shared`/`packed`/missing explicit layout qualifier (`layout_error = Some(...)` -> fail closed `UNKNOWN`).
pub fn compute_block_layout(block: &mut GlesBlockDecl, structs: &BTreeMap<String, GlesStructDecl>) {
    let packing = block.layout.packing.as_deref().unwrap_or("");
    let is_std140 = match packing {
        "std140" => true,
        "std430" => {
            if block.storage == "uniform" {
                block.layout_error = Some("std430 is invalid on GLSL ES uniform blocks".into());
                return;
            }
            false
        }
        "" => {
            block.layout_error = Some(format!(
                "interface block '{}' missing explicit std140/std430 layout qualifier",
                block.block_name
            ));
            return;
        }
        other => {
            block.layout_error = Some(format!(
                "interface block '{}' uses unsupported/implementation-defined packing '{other}'",
                block.block_name
            ));
            return;
        }
    };

    let mut cursor = 0u32;
    let mut max_align = if is_std140 { 16u32 } else { 4u32 };
    let field_count = block.fields.len();

    for (idx, field) in block.fields.iter_mut().enumerate() {
        let (fsz_opt, fa, stride) = match compute_type_layout(&field.ty, is_std140, structs, 0) {
            Ok(x) => x,
            Err(e) => {
                block.layout_error = Some(e.to_string());
                return;
            }
        };
        if fsz_opt.is_none() && idx + 1 != field_count {
            block.layout_error = Some(format!(
                "runtime-sized array '{}' must be the last member of block '{}'",
                field.name, block.block_name
            ));
            return;
        }
        max_align = max_align.max(fa);
        let aligned = match round_up(cursor, fa) {
            Ok(v) => v,
            Err(e) => {
                block.layout_error = Some(e.to_string());
                return;
            }
        };
        let off = if let Some(exp) = field.explicit_offset {
            if exp < aligned || !exp.is_multiple_of(fa) {
                block.layout_error = Some(format!(
                    "explicit layout(offset={exp}) on '{}' violates alignment {fa} or overlaps previous field (cursor={aligned})",
                    field.name
                ));
                return;
            }
            exp
        } else {
            aligned
        };
        field.computed_byte_offset = Some(off);
        field.computed_byte_size = fsz_opt;
        field.array_stride = stride;
        if let Some(fsz) = fsz_opt {
            match off.checked_add(fsz) {
                Some(next) => cursor = next,
                None => {
                    block.layout_error = Some("block byte size overflow".into());
                    return;
                }
            }
        } else {
            cursor = off;
        }
    }

    block.total_byte_size = round_up(cursor, max_align).ok();
}
