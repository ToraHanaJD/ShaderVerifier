use std::collections::{BTreeMap, BTreeSet};
use sv_dxil_frontend::DxilModule;
use sv_ir::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PsOutputSignature {
    pub slot: u32,
    pub component_type: FormatNumericKind,
    pub written_mask: u8,
}

#[derive(Debug, Clone, Default)]
pub struct ShaderCapabilityRequirements {
    pub shader_model: Option<(u32, u32)>,
    pub stage: Option<ShaderStage>,
    pub required_features: BTreeSet<String>,
    pub wave_size: Option<u32>,
    pub workgroup_invocations: Option<u64>,
    pub shared_memory_bytes: Option<u64>,
    pub required_formats: Vec<(String, String)>,
    pub ps_outputs: Vec<PsOutputSignature>,
    /// Distinguish unavailable reflection from a shader that has no such requirement.
    pub unresolved: BTreeSet<&'static str>,
}

impl ShaderCapabilityRequirements {
    fn workgroup(&mut self, dims: Option<[u32; 3]>, shared: Option<u64>) {
        self.workgroup_invocations = dims.and_then(|v| {
            v.into_iter()
                .try_fold(1u64, |n, d| n.checked_mul(u64::from(d)))
        });
        self.shared_memory_bytes = shared;
        if (dims.is_some()
            || matches!(
                self.stage,
                Some(ShaderStage::Cs | ShaderStage::As | ShaderStage::Ms)
            ))
            && self.workgroup_invocations.is_none_or(|n| n == 0)
        {
            self.unresolved.insert("workgroup_invocations");
        }
        if shared.is_none() {
            self.unresolved.insert("shared_memory_bytes");
        }
    }

    pub fn from_dxil(m: &DxilModule) -> Self {
        let (required_features, incomplete) = m.feature_inventory();
        let mut req = Self {
            stage: Some(m.shader_stage),
            required_features,
            ..Self::default()
        };
        if incomplete {
            req.unresolved.insert("features");
        }
        req.shader_model = m.shader_model.split_once('_').and_then(|(_, s)| {
            let (major, minor) = s.split_once('_')?;
            Some((major.parse().ok()?, minor.parse().ok()?))
        });
        if req.shader_model.is_none() {
            req.unresolved.insert("shader_model");
        }
        match m.declared_wave_size() {
            Ok(n) => req.wave_size = n,
            Err(_) => {
                req.unresolved.insert("wave_size");
            }
        }
        req.workgroup(m.numthreads, m.shared_memory_bytes());
        if m.shader_stage == ShaderStage::Ps {
            if !m.container.parts.contains_key("OSG1") {
                req.unresolved.insert("output_signature");
            }
            for sig in m.output_signature() {
                if !sig.semantic_name.eq_ignore_ascii_case("sv_target") {
                    continue;
                }
                // OSG1 ReadWriteMask bits designate channels never written.
                let kind = match sig.component_type {
                    1 | 4 | 7 => FormatNumericKind::Uint,
                    2 | 5 | 8 => FormatNumericKind::Sint,
                    3 | 6 | 9 => FormatNumericKind::Float,
                    _ => FormatNumericKind::Unknown,
                };
                if sig.mask == 0 || sig.mask > 15 {
                    req.unresolved.insert("output_signature");
                }
                req.ps_outputs.push(PsOutputSignature {
                    slot: sig.semantic_index,
                    component_type: kind,
                    written_mask: sig.mask & !sig.rw_mask,
                });
            }
        }
        req
    }

    pub fn from_core_ir(ir: &CoreSsaIr) -> Self {
        let stage = ir.execution_model.stage;
        let mut req = Self {
            stage: Some(stage),
            wave_size: ir.execution_model.wave_size,
            ..Self::default()
        };
        req.workgroup(
            ir.execution_model.local_size,
            ir.shared_memory
                .iter()
                .try_fold(0u64, |sum, m| sum.checked_add(m.byte_size?)),
        );
        let features = &mut req.required_features;
        if stage == ShaderStage::Ms {
            features.insert("mesh_shader".into());
        }
        if stage == ShaderStage::As {
            features.insert("amplification_shader".into());
        }
        if let Some(meta) = &ir.frontier {
            if !meta.work_graph_nodes.is_empty() {
                features.insert("work_graph".into());
            }
            if !meta.exports.is_empty() {
                features.insert("raytracing".into());
            }
        }
        for m in &ir.shared_memory {
            type_features(&m.elem_type, features);
        }
        for r in &ir.resources {
            type_features(&r.ty, features);
            if r.kind == ResourceKind::StorageImage {
                let IrType::Opaque { name } = &r.ty else {
                    req.unresolved.insert("storage_image_format");
                    continue;
                };
                if format_info(name).is_none() || !(r.readable || r.writable) {
                    req.unresolved.insert("storage_image_format");
                    continue;
                }
                if r.readable {
                    req.required_formats
                        .push((name.clone(), "storage_read".into()));
                }
                if r.writable {
                    req.required_formats
                        .push((name.clone(), "storage_write".into()));
                }
            }
            if stage != ShaderStage::Ps || r.kind != ResourceKind::OutputSignature {
                continue;
            }
            let (scalar, n) = match &r.ty {
                IrType::Vector { elem, len } => (elem.as_ref(), *len),
                ty => (ty, 1),
            };
            let kind = match scalar {
                IrType::Float { width: 16 | 32 } => FormatNumericKind::Float,
                IrType::Int {
                    width: 16 | 32,
                    signed: true,
                } => FormatNumericKind::Sint,
                IrType::Int {
                    width: 16 | 32,
                    signed: false,
                } => FormatNumericKind::Uint,
                _ => FormatNumericKind::Unknown,
            };
            let component = r.set_or_space;
            if r.binding_or_slot == u32::MAX
                || n == 0
                || n > 4
                || component > 4 - n
                || kind == FormatNumericKind::Unknown
            {
                req.unresolved.insert("output_signature");
                continue;
            }
            let mask = ((1u8 << n) - 1) << component;
            if let Some(prev) = req
                .ps_outputs
                .iter_mut()
                .find(|s| s.slot == r.binding_or_slot)
            {
                if prev.component_type != kind || prev.written_mask & mask != 0 {
                    req.unresolved.insert("output_signature");
                }
                prev.written_mask |= mask;
            } else {
                req.ps_outputs.push(PsOutputSignature {
                    slot: r.binding_or_slot,
                    component_type: kind,
                    written_mask: mask,
                });
            }
        }
        for f in &ir.functions {
            type_features(&f.return_type, features);
            for p in &f.params {
                type_features(&p.ty, features);
            }
            for b in &f.blocks {
                for p in &b.phis {
                    type_features(&p.ty, features);
                }
                for i in &b.instructions {
                    if let Some(ty) = &i.ty {
                        type_features(ty, features);
                    }
                    match &i.op {
                        IrOp::WaveOp {
                            intrinsic: None, ..
                        } => {
                            features.insert("wave_ops".into());
                            req.unresolved.insert("features");
                        }
                        // All modeled signatures, including scalar FP32 reductions,
                        // require wave operations even when their result is opaque.
                        IrOp::WaveOp {
                            intrinsic: Some(_), ..
                        }
                        | IrOp::ReadBuiltin {
                            builtin: BuiltinKind::SubgroupInvocationId | BuiltinKind::SubgroupSize,
                            ..
                        } => {
                            features.insert("wave_ops".into());
                        }
                        IrOp::CreateHeapHandle {
                            heap, non_uniform, ..
                        } => {
                            features.insert(
                                match heap {
                                    DescriptorHeapKind::ResourceHeap => "bindless_resource_heap",
                                    DescriptorHeapKind::SamplerHeap => "bindless_sampler_heap",
                                }
                                .into(),
                            );
                            if *non_uniform {
                                features.insert("non_uniform_resource_index".into());
                            }
                        }
                        IrOp::Opaque { .. } => {
                            req.unresolved.insert("features");
                        }
                        _ => {}
                    }
                }
            }
        }
        if stage == ShaderStage::Ps
            && ir.producer.name == "sv_spirv_frontend"
            && restrict_to_stores(ir, &mut req.ps_outputs).is_none()
        {
            req.unresolved.insert("output_signature");
        }
        req
    }
}

// A declared vector can be written through scalar component pointers. As in
// OSG1, remove never-written lanes. This is static interface reflection.
fn restrict_to_stores(ir: &CoreSsaIr, outputs: &mut [PsOutputSignature]) -> Option<()> {
    let entry = ir.entry_function()?;
    let mut types = BTreeMap::new();
    for block in &entry.blocks {
        for phi in &block.phis {
            types.insert(&phi.result, &phi.ty);
        }
        for i in &block.instructions {
            if let (Some(id), Some(ty)) = (&i.result, &i.ty) {
                types.insert(id, ty);
            }
        }
    }
    let mut masks = BTreeMap::new();
    for inst in entry.blocks.iter().flat_map(|b| &b.instructions) {
        let IrOp::StoreOutput {
            semantic,
            semantic_index,
            col,
            value,
            ..
        } = &inst.op
        else {
            continue;
        };
        if semantic.starts_with("BuiltIn.") {
            continue;
        }
        let width = match value {
            ValueRef::Ssa { id } => types.get(id)?.bitcast_shape()?.0.unwrap_or(1),
            ValueRef::ConstFloat { .. } | ValueRef::ConstInt { .. } => 1,
            _ => return None,
        };
        if width == 0 || width > 4 || *col > 4 - width {
            return None;
        }
        let mask = ((1u8 << width) - 1) << col;
        *masks.entry(*semantic_index).or_insert(0u8) |= mask;
    }
    for output in outputs {
        let mask = masks.remove(&output.slot)?;
        if mask & !output.written_mask != 0 {
            return None;
        }
        output.written_mask = mask;
    }
    masks.is_empty().then_some(())
}

fn type_features(ty: &IrType, features: &mut BTreeSet<String>) {
    match ty {
        IrType::Float { width: 16 } | IrType::Int { width: 16, .. } => {
            features.insert("native_16bit_types".into());
        }
        IrType::Float { width: 64 } => {
            features.insert("float64".into());
        }
        IrType::Int { width: 64, .. } => {
            features.insert("int64".into());
        }
        IrType::Array { elem, .. }
        | IrType::Vector { elem, .. }
        | IrType::Pointer { pointee: elem, .. } => type_features(elem, features),
        IrType::Struct { fields, .. } => {
            for field in fields {
                type_features(field, features);
            }
        }
        _ => {}
    }
}
