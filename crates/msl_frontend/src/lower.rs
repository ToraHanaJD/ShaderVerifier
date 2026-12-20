use crate::ast::*;
use crate::error::MslError;
use std::collections::BTreeMap;
use sv_ir::*;

fn msl_scalar_to_ir(s: MslScalar) -> IrType {
    match s {
        MslScalar::Bool => IrType::Bool,
        MslScalar::Char => IrType::Int {
            width: 8,
            signed: true,
        },
        MslScalar::UChar => IrType::Int {
            width: 8,
            signed: false,
        },
        MslScalar::Short => IrType::Int {
            width: 16,
            signed: true,
        },
        MslScalar::UShort => IrType::Int {
            width: 16,
            signed: false,
        },
        MslScalar::Int => IrType::Int {
            width: 32,
            signed: true,
        },
        MslScalar::UInt => IrType::Int {
            width: 32,
            signed: false,
        },
        MslScalar::Half => IrType::Float { width: 16 },
        MslScalar::Float => IrType::Float { width: 32 },
    }
}

fn msl_type_to_ir(ty: &MslType, structs: &BTreeMap<String, MslStructDecl>, depth: usize) -> IrType {
    if depth > 8 {
        return IrType::Opaque {
            name: ty.canonical_sig(),
        };
    }
    match ty {
        MslType::Void => IrType::Void,
        MslType::Scalar(s) => msl_scalar_to_ir(*s),
        MslType::Vector { elem, len, .. } => IrType::Vector {
            elem: Box::new(msl_scalar_to_ir(*elem)),
            len: u32::from(*len),
        },
        MslType::Array { elem, len } => IrType::Array {
            elem: Box::new(msl_type_to_ir(elem, structs, depth + 1)),
            len: Some(u64::from(*len)),
            stride: elem
                .byte_size_and_align(structs)
                .map(|(sz, a)| sz.div_ceil(a) * a),
        },
        MslType::Struct(name) => {
            let fields = structs
                .get(name)
                .map(|st| {
                    st.fields
                        .iter()
                        .map(|f| msl_type_to_ir(&f.ty, structs, depth + 1))
                        .collect()
                })
                .unwrap_or_default();
            IrType::Struct {
                name: Some(name.clone()),
                fields,
            }
        }
        MslType::Pointer { space, pointee, .. } => IrType::Pointer {
            storage_class: space.clone(),
            pointee: Box::new(msl_type_to_ir(pointee, structs, depth + 1)),
        },
        _ => IrType::Opaque {
            name: ty.canonical_sig(),
        },
    }
}

/// Lower a parsed `MslModule` into validated `CoreSsaIr` for unified Pass 1–4 integration.
pub fn lower_msl_to_core_ir(module: &MslModule, unit_id: &str) -> Result<CoreSsaIr, MslError> {
    let entry = module.entry_function().ok_or_else(|| {
        MslError::Lowering("no kernel/vertex/fragment entry function in MSL".into())
    })?;
    let stage = entry.stage.unwrap_or(ShaderStage::Cs);

    let mut resources = Vec::new();
    let mut shared_memory = Vec::new();
    let mut provenance_table = Vec::new();
    let mut insts = Vec::new();

    for (idx, param) in entry.params.iter().enumerate() {
        let mut kind = ResourceKind::Other;
        let mut slot = idx as u32;
        let mut readable = true;
        let mut writable = false;
        let mut record_res = false;

        for a in &param.attrs {
            match a.name.as_str() {
                "buffer" => {
                    slot = a.parsed_index.unwrap_or(idx as u32);
                    record_res = true;
                    match &param.ty {
                        MslType::Pointer {
                            space, is_const, ..
                        } if space == "constant" || *is_const => {
                            kind = ResourceKind::UniformBuffer;
                            writable = false;
                        }
                        _ => {
                            kind = ResourceKind::StorageBuffer;
                            writable = true;
                        }
                    }
                }
                "texture" => {
                    slot = a.parsed_index.unwrap_or(idx as u32);
                    record_res = true;
                    if let MslType::Texture { access, .. } = &param.ty {
                        if access == "write" || access == "read_write" {
                            kind = ResourceKind::StorageImage;
                            writable = true;
                            readable = access != "write";
                        } else {
                            kind = ResourceKind::SampledImage;
                        }
                    } else {
                        kind = ResourceKind::SampledImage;
                    }
                }
                "sampler" => {
                    slot = a.parsed_index.unwrap_or(idx as u32);
                    kind = ResourceKind::Sampler;
                    record_res = true;
                }
                "stage_in" | "position" => {
                    kind = ResourceKind::InputSignature;
                    record_res = true;
                }
                _ => {}
            }
        }
        if record_res {
            let byte_size = match &param.ty {
                MslType::Pointer { pointee, .. } => pointee
                    .byte_size_and_align(&module.structs)
                    .map(|(s, _)| u64::from(s)),
                t => t
                    .byte_size_and_align(&module.structs)
                    .map(|(s, _)| u64::from(s)),
            };
            resources.push(ResourceDecl {
                reflected_name: None,
                id: format!("msl_p{idx}_{}", param.name),
                name: param.name.clone(),
                kind,
                set_or_space: 0,
                binding_or_slot: slot,
                ty: msl_type_to_ir(&param.ty, &module.structs, 0),
                byte_size,
                element_count: None,
                stride_bytes: None,
                readable,
                writable,
                missing_layout_decorations: vec![],
                provenance_id: None,
            });
        }
    }

    // Collect threadgroup shared memory declarations in entry body
    for st in &entry.body {
        if let MslStmt::VarDecl {
            ty,
            name,
            is_threadgroup: true,
            ..
        } = st
        {
            let (elem_ty, count) = match ty {
                MslType::Array { elem, len } => (
                    msl_type_to_ir(elem, &module.structs, 0),
                    Some(u64::from(*len)),
                ),
                other => (msl_type_to_ir(other, &module.structs, 0), Some(1)),
            };
            let bsz = ty
                .byte_size_and_align(&module.structs)
                .map(|(s, _)| u64::from(s));
            shared_memory.push(SharedMemoryDecl {
                id: format!("tg_{name}"),
                name: name.clone(),
                elem_type: elem_ty,
                element_count: count,
                byte_size: bsz,
                alignment: ty.byte_size_and_align(&module.structs).map(|(_, a)| a),
                provenance_id: None,
            });
        }
    }

    for (ci, unsup) in module.unsupported_constructs.iter().enumerate() {
        let pid = format!("msl_unsup_{ci}");
        provenance_table.push(ProvenanceEntry {
            id: pid.clone(),
            file: module.source_path.clone(),
            line: (ci as u32) + 1,
            col: 1,
            end_line: None,
            end_col: None,
            role: "primary".into(),
            symbol: entry.name.clone(),
            macro_stack: vec![],
            include_chain: vec![],
            backend_kind: "msl".into(),
            backend_inst_ref: unsup.clone(),
            artifact_sha256: module.source_sha256.clone(),
            mapping_missing: false,
            mapping_missing_reason: String::new(),
        });
        insts.push(IrInst {
            result: Some(format!("u{ci}")),
            ty: Some(IrType::Int {
                width: 32,
                signed: false,
            }),
            op: IrOp::Opaque {
                op_name: unsup.clone(),
                reason: format!("unsupported MSL construct: {unsup}"),
                operands: vec![],
                has_side_effects: true,
            },
            fp_flags: None,
            provenance_id: Some(pid),
        });
    }

    let entry_fn = IrFunction {
        id: entry.name.clone(),
        name: entry.name.clone(),
        is_entry: true,
        params: vec![],
        return_type: msl_type_to_ir(&entry.return_type, &module.structs, 0),
        blocks: vec![IrBlock {
            id: "entry".into(),
            phis: vec![],
            instructions: insts,
            terminator: IrTerminator::Return { value: None },
            structured_control: None,
        }],
    };

    let ir = CoreSsaIr {
        frontier: None,
        schema_version: CORE_SSA_IR_SCHEMA_VERSION.into(),
        unit_id: unit_id.into(),
        producer: ProducerInfo {
            name: "sv_msl_frontend".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            frontend_sha256: module.source_sha256.clone(),
            artifact_sha256: module.source_sha256.clone(),
        },
        execution_model: ExecutionModel {
            stage,
            entry_point: entry.name.clone(),
            local_size: module.metadata.local_size,
            wave_size: None,
            fp_model: FpModel {
                mode: FpModeKind::DualModeSymbolic,
                fp16_denorm: "preserve".into(),
                fp32_denorm: "preserve".into(),
                denorm_pins: BTreeMap::new(),
                allow_contraction: module.metadata.fast_math.unwrap_or(false),
                min_precision_as_fp16: false,
                native_fp16: true,
            },
        },
        resources,
        shared_memory,
        provenance_table,
        functions: vec![entry_fn],
    };
    validate_core_ir(&ir).map_err(|e| MslError::Lowering(e.to_string()))?;
    Ok(ir)
}
