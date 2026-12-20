use crate::bytecode::{is_atomic_opcode, is_declaration_opcode};
use crate::error::DxbcError;
use crate::DxbcModule;
use std::collections::BTreeMap;
use sv_ir::*;

/// Lower a parsed SM4/SM5 `DxbcModule` into unified `CoreSsaIr` (with complete resource,
/// shared-memory, signature, and provenance metadata) for Pass 1–4 integration.
pub fn lower_dxbc_to_core_ir(module: &DxbcModule, unit_id: &str) -> Result<CoreSsaIr, DxbcError> {
    let mut resources = Vec::new();
    for (idx, b) in module.reflection.bindings.iter().enumerate() {
        let kind = match (b.resource_class.as_str(), b.view_kind.as_str()) {
            ("CBV", _) => ResourceKind::UniformBuffer,
            ("SRV", "texture") => ResourceKind::SampledImage,
            ("SRV", "structured_srv") => ResourceKind::StructuredBufferSrv,
            ("SRV", "raw_srv") => ResourceKind::RawBufferSrv,
            ("SRV", _) => ResourceKind::StorageBuffer,
            ("UAV", "typed_uav") => ResourceKind::StorageImage,
            ("UAV", "structured_uav") => ResourceKind::StructuredBufferUav,
            ("UAV", "raw_uav") => ResourceKind::RawBufferUav,
            ("UAV", _) => ResourceKind::StorageBuffer,
            ("Sampler", _) => ResourceKind::Sampler,
            _ => ResourceKind::Other,
        };
        let writable = b.resource_class == "UAV";
        let ty = match module
            .reflection
            .structured_element_types
            .get(&b.name)
            .map(String::as_str)
        {
            Some("float") => IrType::Float { width: 32 },
            Some("int") => IrType::Int {
                width: 32,
                signed: true,
            },
            _ => IrType::Int {
                width: 32,
                signed: false,
            },
        };
        let stride_bytes = match b.resource_class.as_str() {
            "SRV" => module.bytecode.srv_strides.get(&b.bind_point).copied(),
            "UAV" => module.bytecode.uav_strides.get(&b.bind_point).copied(),
            _ => None,
        };
        let byte_size = if b.resource_class == "CBV" {
            module
                .reflection
                .cbuffers
                .iter()
                .find(|cb| cb.name == b.name)
                .map(|cb| u64::from(cb.byte_size))
        } else {
            None
        };
        resources.push(ResourceDecl {
            reflected_name: None,
            id: format!("{}_{}", b.resource_class.to_ascii_lowercase(), idx),
            name: b.name.clone(),
            kind,
            set_or_space: 0,
            binding_or_slot: b.bind_point,
            ty,
            byte_size,
            element_count: None,
            stride_bytes,
            readable: true,
            writable,
            missing_layout_decorations: vec![],
            provenance_id: None,
        });
    }

    for (idx, s) in module.input_signature.iter().enumerate() {
        let cols = s.mask.count_ones().max(1);
        let elem = match s.component_type {
            3 => IrType::Float { width: 32 },
            2 => IrType::Int {
                width: 32,
                signed: true,
            },
            _ => IrType::Int {
                width: 32,
                signed: false,
            },
        };
        let ty = if cols > 1 {
            IrType::Vector {
                elem: Box::new(elem),
                len: cols,
            }
        } else {
            elem
        };
        resources.push(ResourceDecl {
            reflected_name: None,
            id: format!("in_sig_{idx}"),
            name: format!("{}{}", s.semantic_name, s.semantic_index),
            kind: ResourceKind::InputSignature,
            set_or_space: 0,
            binding_or_slot: s.register,
            ty,
            byte_size: Some(u64::from(cols) * 4),
            element_count: Some(1),
            stride_bytes: None,
            readable: true,
            writable: false,
            missing_layout_decorations: vec![],
            provenance_id: None,
        });
    }

    for (idx, s) in module.output_signature.iter().enumerate() {
        let cols = s.mask.count_ones().max(1);
        let elem = match s.component_type {
            3 => IrType::Float { width: 32 },
            2 => IrType::Int {
                width: 32,
                signed: true,
            },
            _ => IrType::Int {
                width: 32,
                signed: false,
            },
        };
        let ty = if cols > 1 {
            IrType::Vector {
                elem: Box::new(elem),
                len: cols,
            }
        } else {
            elem
        };
        resources.push(ResourceDecl {
            reflected_name: None,
            id: format!("out_sig_{idx}"),
            name: format!("{}{}", s.semantic_name, s.semantic_index),
            kind: ResourceKind::OutputSignature,
            set_or_space: 0,
            binding_or_slot: s.register,
            ty,
            byte_size: Some(u64::from(cols) * 4),
            element_count: Some(1),
            stride_bytes: None,
            readable: false,
            writable: true,
            missing_layout_decorations: vec![],
            provenance_id: None,
        });
    }

    let mut shared_memory = Vec::new();
    for (&slot, tg) in &module.bytecode.tgsm {
        let elem_count = match tg.stride {
            Some(_) => Some(u64::from(tg.count_or_bytes)),
            None => Some(u64::from(tg.count_or_bytes) / 4),
        };
        shared_memory.push(SharedMemoryDecl {
            id: format!("g{slot}"),
            name: format!("g{slot}"),
            elem_type: IrType::Int {
                width: 32,
                signed: false,
            },
            element_count: elem_count,
            byte_size: Some(tg.total_bytes()),
            alignment: Some(4),
            provenance_id: None,
        });
    }

    // Emit canonical provenance + structural ops in entry block so CoreSsaIr validates cleanly
    // while full bit-exact SM4/SM5 analysis runs through dxbc_passes.
    let mut provenance_table = Vec::new();
    let mut insts = Vec::new();
    let mut next_ssa = 0usize;
    for inst in &module.bytecode.instructions {
        if is_declaration_opcode(inst.opcode) {
            continue;
        }
        let pid = format!("dxbc_i{}", inst.index);
        provenance_table.push(ProvenanceEntry {
            id: pid.clone(),
            file: module.source_path.clone(),
            line: inst.index as u32 + 1,
            col: 1,
            end_line: None,
            end_col: None,
            role: "primary".into(),
            symbol: inst.name.clone(),
            macro_stack: vec![],
            include_chain: vec![],
            backend_kind: "dxbc".into(),
            backend_inst_ref: format!("{}@w{}", inst.name, inst.word_offset),
            artifact_sha256: module.container.container_sha256.clone(),
            mapping_missing: true,
            mapping_missing_reason: "dxbc_bytecode_no_debug_info".into(),
        });
        if matches!(
            inst.opcode,
            4 | 5 | 44 | 48 | 76 // call/callc/label/loop/switch
        ) || is_atomic_opcode(inst.opcode)
            || inst.has_min_precision
        {
            next_ssa += 1;
            insts.push(IrInst {
                result: Some(format!("v{next_ssa}")),
                ty: Some(IrType::Int {
                    width: 32,
                    signed: false,
                }),
                op: IrOp::Opaque {
                    op_name: format!("dxbc.{}", inst.name),
                    reason: if is_atomic_opcode(inst.opcode) {
                        "dxbc atomic operation".into()
                    } else if inst.has_min_precision {
                        "dxbc min_precision operand".into()
                    } else {
                        format!("dxbc control-flow op {}", inst.name)
                    },
                    operands: vec![],
                    has_side_effects: is_atomic_opcode(inst.opcode),
                },
                fp_flags: None,
                provenance_id: Some(pid),
            });
        }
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
            name: "sv_dxbc_frontend".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            frontend_sha256: module.bytecode.token_sha256.clone(),
            artifact_sha256: module.container.container_sha256.clone(),
        },
        execution_model: ExecutionModel {
            stage: module.bytecode.stage,
            entry_point: "main".into(),
            local_size: module.bytecode.num_threads,
            wave_size: None,
            fp_model: FpModel {
                mode: FpModeKind::GpuFtzDaz,
                fp32_denorm: "ftz".into(),
                fp16_denorm: "ftz".into(),
                allow_contraction: false,
                denorm_pins: BTreeMap::new(),
                min_precision_as_fp16: module.bytecode.has_min_precision,
                native_fp16: false,
            },
        },
        resources,
        shared_memory,
        functions: vec![entry_fn],
        provenance_table,
    };
    validate_core_ir(&ir).map_err(|e| DxbcError::Lowering(e.to_string()))?;
    Ok(ir)
}
