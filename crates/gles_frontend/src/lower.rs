use crate::ast::*;
use crate::error::GlesError;
use std::collections::BTreeMap;
use sv_ir::*;

fn gles_scalar_to_ir(s: GlesScalar) -> IrType {
    match s {
        GlesScalar::Bool => IrType::Bool,
        GlesScalar::Int => IrType::Int {
            width: 32,
            signed: true,
        },
        GlesScalar::UInt => IrType::Int {
            width: 32,
            signed: false,
        },
        GlesScalar::Float => IrType::Float { width: 32 },
    }
}

fn gles_type_to_ir(
    ty: &GlesType,
    structs: &BTreeMap<String, GlesStructDecl>,
    depth: usize,
) -> IrType {
    if depth > 8 {
        return IrType::Opaque {
            name: ty.canonical_sig(),
        };
    }
    match ty {
        GlesType::Void => IrType::Void,
        GlesType::Scalar(s) => gles_scalar_to_ir(*s),
        GlesType::Vector { elem, len } => IrType::Vector {
            elem: Box::new(gles_scalar_to_ir(*elem)),
            len: u32::from(*len),
        },
        GlesType::Array { elem, len } => IrType::Array {
            elem: Box::new(gles_type_to_ir(elem, structs, depth + 1)),
            len: len.map(u64::from),
            stride: None,
        },
        GlesType::Struct(n) => {
            let fields = structs
                .get(n)
                .map(|st| {
                    st.fields
                        .iter()
                        .map(|f| gles_type_to_ir(&f.ty, structs, depth + 1))
                        .collect()
                })
                .unwrap_or_default();
            IrType::Struct {
                name: Some(n.clone()),
                fields,
            }
        }
        _ => IrType::Opaque {
            name: ty.canonical_sig(),
        },
    }
}

pub fn lower_gles_to_core_ir(module: &GlesModule, unit_id: &str) -> Result<CoreSsaIr, GlesError> {
    let entry = module
        .entry_function()
        .ok_or_else(|| GlesError::Lowering("missing 'void main()' in GLSL ES shader".into()))?;

    let mut resources = Vec::new();
    let mut shared_memory = Vec::new();
    let mut provenance_table = Vec::new();
    let mut insts = Vec::new();

    for (bi, blk) in module.blocks.iter().enumerate() {
        let kind = if blk.storage == "uniform" {
            ResourceKind::UniformBuffer
        } else {
            ResourceKind::StorageBuffer
        };
        let mut missing = Vec::new();
        if let Some(ref err) = blk.layout_error {
            missing.push(err.clone());
        }
        resources.push(ResourceDecl {
            reflected_name: None,
            id: format!("gles_blk_{bi}_{}", blk.block_name),
            name: blk
                .instance_name
                .clone()
                .unwrap_or_else(|| blk.block_name.clone()),
            kind,
            set_or_space: 0,
            binding_or_slot: blk.layout.binding.unwrap_or(bi as u32),
            ty: IrType::Struct {
                name: Some(blk.block_name.clone()),
                fields: blk
                    .fields
                    .iter()
                    .map(|f| gles_type_to_ir(&f.ty, &module.structs, 0))
                    .collect(),
            },
            byte_size: blk.total_byte_size.map(u64::from),
            element_count: None,
            stride_bytes: blk.fields.last().and_then(|f| f.array_stride),
            readable: !blk.writeonly,
            writable: blk.storage == "buffer" && !blk.readonly,
            missing_layout_decorations: missing,
            provenance_id: None,
        });
    }

    for (gi, g) in module.globals.iter().enumerate() {
        match g.storage.as_str() {
            "shared" => {
                let (ety, cnt) = match &g.ty {
                    GlesType::Array { elem, len } => (
                        gles_type_to_ir(elem, &module.structs, 0),
                        len.map(u64::from),
                    ),
                    other => (gles_type_to_ir(other, &module.structs, 0), Some(1)),
                };
                let bsz = ety
                    .byte_size()
                    .and_then(|es| cnt.and_then(|c| es.checked_mul(c)));
                shared_memory.push(SharedMemoryDecl {
                    id: format!("gles_sh_{gi}_{}", g.name),
                    name: g.name.clone(),
                    elem_type: ety,
                    element_count: cnt,
                    byte_size: bsz,
                    alignment: Some(4),
                    provenance_id: None,
                });
            }
            "uniform" | "in" | "out" => {
                let kind = match g.storage.as_str() {
                    "uniform" => match &g.ty {
                        GlesType::Sampler { .. } => ResourceKind::SampledImage,
                        GlesType::Image { .. } => ResourceKind::StorageImage,
                        _ => ResourceKind::UniformBuffer,
                    },
                    "in" => ResourceKind::InputSignature,
                    _ => ResourceKind::OutputSignature,
                };
                resources.push(ResourceDecl {
                    reflected_name: None,
                    id: format!("gles_g_{gi}_{}", g.name),
                    name: g.name.clone(),
                    kind,
                    set_or_space: 0,
                    binding_or_slot: g.layout.binding.or(g.layout.location).unwrap_or(gi as u32),
                    ty: gles_type_to_ir(&g.ty, &module.structs, 0),
                    byte_size: None,
                    element_count: None,
                    stride_bytes: None,
                    readable: g.storage != "out",
                    writable: g.storage == "out",
                    missing_layout_decorations: vec![],
                    provenance_id: None,
                });
            }
            _ => {}
        }
    }

    for (ci, u) in module.unsupported_constructs.iter().enumerate() {
        let pid = format!("gles_u_{ci}");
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
            backend_kind: "gles".into(),
            backend_inst_ref: u.clone(),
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
                op_name: u.clone(),
                reason: format!("unsupported GLES construct: {u}"),
                operands: vec![],
                has_side_effects: true,
            },
            fp_flags: None,
            provenance_id: Some(pid),
        });
    }

    let entry_fn = IrFunction {
        id: "main".into(),
        name: "main".into(),
        is_entry: true,
        params: vec![],
        return_type: IrType::Void,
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
            name: "sv_gles_frontend".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            frontend_sha256: module.source_sha256.clone(),
            artifact_sha256: module.source_sha256.clone(),
        },
        execution_model: ExecutionModel {
            stage: module.stage,
            entry_point: "main".into(),
            local_size: module.local_size,
            wave_size: None,
            fp_model: FpModel {
                mode: FpModeKind::DualModeSymbolic,
                fp16_denorm: "preserve".into(),
                fp32_denorm: "preserve".into(),
                denorm_pins: BTreeMap::new(),
                allow_contraction: false,
                min_precision_as_fp16: false,
                native_fp16: false,
            },
        },
        resources,
        shared_memory,
        provenance_table,
        functions: vec![entry_fn],
    };
    validate_core_ir(&ir).map_err(|e| GlesError::Lowering(e.to_string()))?;
    Ok(ir)
}
