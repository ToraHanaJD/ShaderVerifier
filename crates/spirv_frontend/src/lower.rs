mod aggregates;
mod glsl_int;
mod subgroup;
use crate::error::SpirvError;
use crate::module::{op_bits64, op_id, op_u32, SpirvConst, SpirvModuleView, SpirvType};
use crate::sourcemap::SourceMapResolver;
use aggregates::{
    describe_shared_type_dims, lower_local_dynamic_load, lower_local_dynamic_store,
    lower_shared_indices,
};
use glsl_int::try_lower_glsl_int_ext;
use rspirv::dr::Instruction;
use rspirv::spirv::{BuiltIn, Op, StorageClass};
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::*;

const FRONTEND_VERSION: &str = env!("CARGO_PKG_VERSION");

// SPIR-V permits a syntactic continue block after every path in the body
// breaks. An orphan latch cannot execute. Retain every block and edge, but
// do not present that annotation to Core IR as an executable induction loop.
fn remove_dead_continue_annotations(blocks: &mut [IrBlock]) {
    let targets: BTreeSet<_> = blocks.iter().flat_map(|b| b.terminator.targets()).collect();
    let orphan_latches: BTreeMap<_, _> = blocks
        .iter()
        .skip(1)
        .filter_map(|b| match &b.terminator {
            IrTerminator::Branch { target } if !targets.contains(b.id.as_str()) => {
                Some((b.id.as_str(), target.as_str()))
            }
            _ => None,
        })
        .collect();
    if orphan_latches.is_empty() {
        return;
    }
    let headers: Vec<_> = blocks
        .iter()
        .enumerate()
        .filter_map(|(index, b)| {
            let Some(StructuredControl::LoopMerge {
                merge_block,
                continue_block,
                ..
            }) = &b.structured_control
            else {
                return None;
            };
            (merge_block != &b.id
                && merge_block != continue_block
                && targets.contains(merge_block.as_str())
                && orphan_latches.get(continue_block.as_str()) == Some(&b.id.as_str()))
            .then_some(index)
        })
        .collect();
    for header in headers {
        blocks[header].structured_control = None;
    }
}

#[derive(Debug, Clone)]
enum PtrOrigin {
    Shared {
        shared_id: String,
        indices: Vec<ValueRef>,
        /// Optional SPIR-V result_id of the index expression / AccessChain for multi-source provenance.
        index_spv_id: Option<u32>,
    },
    Resource {
        resource_id: String,
        indices: Vec<ValueRef>,
        is_input: bool,
        is_output: bool,
        location: Option<u32>,
        component: Option<u32>,
        builtin: Option<BuiltIn>,
    },
    LocalAlloca {
        slot_id: String,
        indices: Vec<ValueRef>,
    },
}

pub struct SpirvLowerOptions {
    pub unit_id: String,
    pub entry_name: Option<String>,
    pub fp_mode_override: Option<FpModeKind>,
}

pub fn lower_spirv_to_core_ir(
    view: &SpirvModuleView,
    resolver: &SourceMapResolver,
    opts: &SpirvLowerOptions,
) -> Result<CoreSsaIr, SpirvError> {
    let ep = view.select_entry(opts.entry_name.as_deref())?;

    let unfixed: BTreeSet<u32> = view
        .module
        .types_global_values
        .iter()
        .filter(|i| {
            matches!(
                i.class.opcode,
                Op::SpecConstant
                    | Op::SpecConstantTrue
                    | Op::SpecConstantFalse
                    | Op::SpecConstantComposite
                    | Op::SpecConstantOp
            )
        })
        .filter_map(|i| i.result_id)
        .collect();
    if unfixed
        .iter()
        .any(|id| view.decorations.get(id).and_then(|d| d.builtin) == Some(BuiltIn::WorkgroupSize))
    {
        return Err(SpirvError::Parse(
            "specialize the module's WorkgroupSize before verification".into(),
        ));
    }
    let mut fp_model = FpModel::default();
    if let Some(mode) = opts.fp_mode_override {
        fp_model.mode = mode;
    }
    for (width, flush, preserve) in [
        (16, ep.denorm_ftz_16, ep.denorm_preserve_16),
        (32, ep.denorm_ftz_32, ep.denorm_preserve_32),
    ] {
        if !flush && !preserve {
            continue;
        }
        let conflicts = match opts.fp_mode_override {
            Some(FpModeKind::StrictIeee) => flush,
            Some(FpModeKind::GpuFtzDaz) => preserve,
            _ => flush && preserve,
        };
        if conflicts {
            return Err(SpirvError::Parse(format!(
                "conflicting fp{width} denormal execution modes"
            )));
        }
        fp_model.denorm_pins.insert(width, flush);
        let label = if flush { "ftz" } else { "preserve" };
        if width == 16 {
            fp_model.fp16_denorm = label.into();
        } else {
            fp_model.fp32_denorm = label.into();
        }
    }

    let mut prov_table: Vec<ProvenanceEntry> = Vec::new();
    let mut prov_index: BTreeMap<String, usize> = BTreeMap::new();
    let mut add_prov = |entries: Vec<ProvenanceEntry>| -> Option<String> {
        let mut first_id = None;
        for mut e in entries {
            if e.id.is_empty() {
                e.id = format!("p_{}", prov_table.len());
            }
            if prov_index.contains_key(&e.id) {
                if first_id.is_none() {
                    first_id = Some(e.id.clone());
                }
                continue;
            }
            let idx = prov_table.len();
            let id = e.id.clone();
            prov_index.insert(id.clone(), idx);
            prov_table.push(e);
            if first_id.is_none() {
                first_id = Some(id);
            }
        }
        first_id
    };

    let mut resources = Vec::new();
    let mut shared_memory = Vec::new();
    let mut shared_dims: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    let mut global_ptrs: BTreeMap<u32, PtrOrigin> = BTreeMap::new();

    for (&vid, vinfo) in &view.global_vars {
        let deco = view.decorations.get(&vid);
        let pid = add_prov(resolver.resolve(
            &format!("var_{vid}"),
            vinfo.word_offset,
            Some(vid),
            "declaration",
            &vinfo.name,
            None,
        ));
        match vinfo.storage_class {
            StorageClass::Workgroup => {
                let (elem_ty, elem_count, byte_size, dims) =
                    describe_shared_type_dims(view, vinfo.pointee_type_id)?;
                let sid = format!("sh_{vid}");
                if dims.len() >= 2
                    || dims.is_empty()
                        && matches!(elem_ty, IrType::Struct { .. } | IrType::Vector { .. })
                {
                    shared_dims.insert(sid.clone(), dims);
                }
                shared_memory.push(SharedMemoryDecl {
                    id: sid.clone(),
                    name: vinfo.name.clone(),
                    elem_type: elem_ty,
                    element_count: elem_count,
                    byte_size,
                    alignment: None,
                    provenance_id: pid,
                });
                global_ptrs.insert(
                    vid,
                    PtrOrigin::Shared {
                        shared_id: sid,
                        indices: vec![],
                        index_spv_id: None,
                    },
                );
            }
            sc => {
                let builtin = deco.and_then(|d| d.builtin);
                // Naga's GLSL entry stub copies builtins into private globals.
                // These are invocation registers, not observable storage buffers.
                let set = if sc == StorageClass::Private {
                    99
                } else {
                    deco.and_then(|d| d.descriptor_set).unwrap_or(0)
                };
                let binding = deco.and_then(|d| d.binding).unwrap_or(0);
                let location = deco.and_then(|d| d.location);
                let component = deco.and_then(|d| d.component);
                let kind = classify_resource_kind(view, sc, vinfo.pointee_type_id);
                // Color outputs use (component, location) in place of descriptor
                // coordinates. Never treat a built-in or another entry as MRT 0.
                let (kind, set, binding) =
                    if sc == StorageClass::Output && ep.stage == ShaderStage::Ps {
                        if builtin.is_some() || !ep.interface_ids.contains(&vid) {
                            (ResourceKind::Other, set, binding)
                        } else {
                            let slot =
                                location.filter(|_| deco.and_then(|d| d.index).unwrap_or(0) == 0);
                            (kind, component.unwrap_or(0), slot.unwrap_or(u32::MAX))
                        }
                    } else {
                        (kind, set, binding)
                    };
                let mut missing_layout = check_missing_layout(view, sc, vinfo.pointee_type_id);
                let rid = format!("res_{vid}");
                let ir_ty = lower_type(view, vinfo.pointee_type_id);
                // SPIR-V interface blocks wrap a single storage array in a struct.
                // For scalar arrays the last access-chain operand is the element
                // index even when preceded by the block's member ordinal.
                let mut array_type = vinfo.pointee_type_id;
                // Naga may wrap both the GLSL block and its sole array member.
                for _ in 0..2 {
                    match view.types.get(&array_type) {
                        Some(SpirvType::Struct { member_ids }) if member_ids.len() == 1 => {
                            if kind == ResourceKind::StorageBuffer
                                && view
                                    .member_decorations
                                    .get(&(array_type, 0))
                                    .and_then(|m| m.offset)
                                    != Some(0)
                            {
                                missing_layout.push("storage block base offset".into());
                            }
                            array_type = member_ids[0]
                        }
                        _ => break,
                    }
                }
                if !matches!(view.types.get(&array_type),Some(SpirvType::Array{elem_id,..} | SpirvType::RuntimeArray{elem_id})
                    if matches!(view.types.get(elem_id),Some(SpirvType::Int{..}|SpirvType::Float{..})))
                    && !matches!(view.types.get(&array_type),Some(SpirvType::Int{width:32,..}) if kind==ResourceKind::StorageBuffer)
                {
                    array_type = vinfo.pointee_type_id;
                }
                let scalar_storage = kind == ResourceKind::StorageBuffer
                    && matches!(
                        view.types.get(&array_type),
                        Some(SpirvType::Int { width: 32, .. })
                    );
                let elem_count = match view.types.get(&array_type) {
                    _ if scalar_storage => Some(1),
                    Some(SpirvType::Array { len_const_id, .. }) => {
                        view.fixed_array_length(*len_const_id)
                    }
                    _ => None,
                };
                let byte_size = view.type_byte_size(vinfo.pointee_type_id);
                let writable = (matches!(sc, StorageClass::StorageBuffer | StorageClass::Output)
                    || kind == ResourceKind::StorageImage)
                    && !deco.is_some_and(|d| d.non_writable);
                let readable = !deco.is_some_and(|d| d.non_readable);

                resources.push(ResourceDecl {
                    reflected_name: view.names.get(&vid).filter(|n| !n.is_empty()).cloned(),
                    id: rid.clone(),
                    name: vinfo.name.clone(),
                    kind,
                    set_or_space: set,
                    binding_or_slot: binding,
                    ty: ir_ty,
                    byte_size,
                    element_count: elem_count,
                    stride_bytes: view
                        .decorations
                        .get(&array_type)
                        .and_then(|d| d.array_stride)
                        .or(scalar_storage.then_some(4)),
                    readable,
                    writable,
                    missing_layout_decorations: missing_layout,
                    provenance_id: pid,
                });
                global_ptrs.insert(
                    vid,
                    PtrOrigin::Resource {
                        resource_id: rid,
                        indices: vec![],
                        is_input: sc == StorageClass::Input,
                        is_output: sc == StorageClass::Output,
                        location,
                        component,
                        builtin,
                    },
                );
            }
        }
    }

    // Lower all functions in the SPIR-V module
    let mut functions = Vec::new();
    let mut local_slot_counter = 0usize;

    for func in &view.module.functions {
        let Some(def) = &func.def else {
            continue;
        };
        let fid = def.result_id.unwrap_or(0);
        let fname = if fid == ep.func_id {
            ep.name.clone()
        } else {
            view.names
                .get(&fid)
                .cloned()
                .unwrap_or_else(|| format!("fn_{fid}"))
        };
        let ret_ty = def
            .result_type
            .map(|t| lower_type(view, t))
            .unwrap_or(IrType::Void);

        let mut params = Vec::new();
        let mut ptr_map = global_ptrs.clone();
        let mut slot_types: BTreeMap<String, IrType> = BTreeMap::new();
        let mut entry_prologue: Vec<IrInst> = Vec::new();
        let mut synth_id: u32 = 900_000_000 + (fid % 1000) * 100_000;

        for p in &func.parameters {
            if let Some(pid) = p.result_id {
                let pname = view
                    .names
                    .get(&pid)
                    .cloned()
                    .unwrap_or_else(|| format!("arg_{pid}"));
                let fn_ptr_pointee = p.result_type.and_then(|pt| match view.types.get(&pt) {
                    Some(SpirvType::Pointer {
                        storage_class: StorageClass::Function,
                        pointee_id,
                    }) => Some(*pointee_id),
                    _ => None,
                });
                if let Some(pointee_id) = fn_ptr_pointee {
                    let pointee_ty = lower_type(view, pointee_id);
                    params.push(IrParam {
                        id: format!("v{pid}"),
                        name: pname.clone(),
                        ty: pointee_ty.clone(),
                    });
                    local_slot_counter += 1;
                    let slot_id = format!("param_slot_{fid}_{pid}_{local_slot_counter}");
                    resources.push(ResourceDecl {
                        reflected_name: None,
                        id: slot_id.clone(),
                        name: pname,
                        kind: ResourceKind::Other,
                        set_or_space: 99,
                        binding_or_slot: local_slot_counter as u32,
                        ty: pointee_ty.clone(),
                        byte_size: None,
                        element_count: None,
                        stride_bytes: None,
                        readable: true,
                        writable: true,
                        missing_layout_decorations: vec![],
                        provenance_id: None,
                    });
                    slot_types.insert(slot_id.clone(), pointee_ty);
                    ptr_map.insert(
                        pid,
                        PtrOrigin::LocalAlloca {
                            slot_id: slot_id.clone(),
                            indices: vec![],
                        },
                    );
                    entry_prologue.push(IrInst {
                        result: None,
                        ty: None,
                        op: IrOp::StoreResource {
                            resource_id: slot_id,
                            index: ValueRef::const_u32(0),
                            component: None,
                            write_mask: 0xf,
                            value: ValueRef::ssa(format!("v{pid}")),
                        },
                        fp_flags: None,
                        provenance_id: None,
                    });
                } else {
                    let pty =
                        p.result_type
                            .map(|t| lower_type(view, t))
                            .unwrap_or(IrType::Opaque {
                                name: "param".into(),
                            });
                    params.push(IrParam {
                        id: format!("v{pid}"),
                        name: pname,
                        ty: pty,
                    });
                }
            }
        }

        // First scan function-local OpVariable allocas & OpAccessChain chains
        let mut sampled_image_map: BTreeMap<u32, (u32, u32)> = BTreeMap::new(); // sampled_img -> (img, sampler)
        let mut loaded_resource_map: BTreeMap<u32, String> = BTreeMap::new(); // loaded image/sampler value -> resource_id
        let mut id_types: BTreeMap<u32, u32> = BTreeMap::new();
        for p in &func.parameters {
            if let (Some(pid), Some(pt)) = (p.result_id, p.result_type) {
                id_types.insert(pid, pt);
            }
        }
        for blk in &func.blocks {
            for inst in &blk.instructions {
                if let (Some(rid), Some(rt)) = (inst.result_id, inst.result_type) {
                    id_types.insert(rid, rt);
                }
            }
        }
        for inst in &view.module.types_global_values {
            if let (Some(rid), Some(rt)) = (inst.result_id, inst.result_type) {
                id_types.insert(rid, rt);
            }
        }
        let mut const_val_ref = |id: u32| -> ValueRef { resolve_value_ref(view, id) };

        // Map all block labels for phi predecessor matching
        let mut defined_in_fn: BTreeSet<u32> = BTreeSet::new();
        for p in &func.parameters {
            if let Some(pid) = p.result_id {
                defined_in_fn.insert(pid);
            }
        }
        // Pre-pass 1: materialize any OpConstantComposite referenced in this function
        for blk in &func.blocks {
            for inst in &blk.instructions {
                for opnd in &inst.operands {
                    if let Some(cid) = op_id(Some(opnd)) {
                        materialize_const_composite(
                            view,
                            cid,
                            &mut defined_in_fn,
                            &mut entry_prologue,
                        );
                    }
                }
            }
        }
        // Pre-pass 2: register function-local OpVariable as ResourceKind::Other slots
        for blk in &func.blocks {
            for inst in &blk.instructions {
                if inst.class.opcode == Op::Variable {
                    if let Some(rid) = inst.result_id {
                        local_slot_counter += 1;
                        let slot_id = format!("local_{fid}_{rid}_{local_slot_counter}");
                        let pointee_ty = inst
                            .result_type
                            .and_then(|pt| match view.types.get(&pt) {
                                Some(SpirvType::Pointer { pointee_id, .. }) => Some(*pointee_id),
                                _ => None,
                            })
                            .map(|t| lower_type(view, t))
                            .unwrap_or(IrType::Int {
                                width: 32,
                                signed: false,
                            });
                        resources.push(ResourceDecl {
                            reflected_name: None,
                            id: slot_id.clone(),
                            name: view
                                .names
                                .get(&rid)
                                .cloned()
                                .unwrap_or_else(|| slot_id.clone()),
                            kind: ResourceKind::Other,
                            set_or_space: 99,
                            binding_or_slot: local_slot_counter as u32,
                            ty: pointee_ty.clone(),
                            byte_size: None,
                            element_count: None,
                            stride_bytes: None,
                            readable: true,
                            writable: true,
                            missing_layout_decorations: vec![],
                            provenance_id: None,
                        });
                        slot_types.insert(slot_id.clone(), pointee_ty);
                        ptr_map.insert(
                            rid,
                            PtrOrigin::LocalAlloca {
                                slot_id,
                                indices: vec![],
                            },
                        );
                    }
                }
            }
        }

        // Pre-pass: collect valid block IDs & predecessors to sanitize unreachable phi incomings if any
        let block_id_set: BTreeSet<u32> = func.blocks.iter().filter_map(|b| b.label_id()).collect();

        let mut ir_blocks = Vec::new();
        for blk in &func.blocks {
            let bid = blk.label_id().unwrap_or(0);
            let mut phis = Vec::new();
            let mut structured_control = None;
            let mut ir_insts = Vec::new();
            let mut terminator = IrTerminator::Unreachable;

            let mut raw_idx = 0usize;
            for inst in &blk.instructions {
                let op = inst.class.opcode;
                if matches!(op, Op::Line | Op::NoLine) {
                    continue;
                }
                if !unfixed.is_empty()
                    && inst
                        .operands
                        .iter()
                        // Subgroup execution scope is checked by classify, including specialization.
                        .filter(|o| {
                            !matches!(o, rspirv::dr::Operand::IdScope(_))
                                || !(Op::GroupNonUniformElect as u32
                                    ..=Op::GroupNonUniformQuadSwap as u32)
                                    .contains(&(op as u32))
                        })
                        .filter_map(|o| op_id(Some(o)))
                        .any(|id| unfixed.contains(&id))
                {
                    return Err(SpirvError::Parse(format!(
                        "specialize operands of {op:?} before verification"
                    )));
                }
                let this_raw_idx = raw_idx;
                raw_idx += 1;

                let word_offset = view
                    .inst_word_offsets
                    .get(&(fid, bid, this_raw_idx))
                    .copied();
                let opline = view
                    .inst_oplines
                    .get(&(fid, bid, this_raw_idx))
                    .map(|(f, l, c)| (f.as_str(), *l, *c));
                let res_id = inst.result_id;
                let fp_flags = extract_fp_flags(view, res_id);

                // Resolve provenance for this instruction
                let prov_id = {
                    let entries = resolver.resolve(
                        &format!("i_{fid}_{bid}_{this_raw_idx}"),
                        word_offset,
                        res_id,
                        "primary",
                        res_id
                            .and_then(|r| view.names.get(&r))
                            .map(String::as_str)
                            .unwrap_or(""),
                        opline,
                    );
                    if entries.iter().all(|e| e.mapping_missing)
                        && word_offset.is_none()
                        && opline.is_none()
                    {
                        None
                    } else {
                        add_prov(entries)
                    }
                };

                match op {
                    Op::Variable => {
                        // Already lowered to local slot; skip emitting instruction
                        continue;
                    }
                    Op::LoopMerge => {
                        if let (Some(merge), Some(cont)) =
                            (op_id(inst.operands.first()), op_id(inst.operands.get(1)))
                        {
                            structured_control = Some(StructuredControl::LoopMerge {
                                merge_block: format!("bb_{merge}"),
                                continue_block: format!("bb_{cont}"),
                                max_unroll_hint: None,
                            });
                        }
                        continue;
                    }
                    Op::SelectionMerge => {
                        if let Some(merge) = op_id(inst.operands.first()) {
                            structured_control = Some(StructuredControl::SelectionMerge {
                                merge_block: format!("bb_{merge}"),
                            });
                        }
                        continue;
                    }
                    Op::Phi => {
                        if let Some(rid) = res_id {
                            defined_in_fn.insert(rid);
                            let ty = inst.result_type.map(|t| lower_type(view, t)).unwrap_or(
                                IrType::Int {
                                    width: 32,
                                    signed: false,
                                },
                            );
                            let mut incomings = Vec::new();
                            let mut k = 0;
                            while k + 1 < inst.operands.len() {
                                if let (Some(vid), Some(pred_bid)) =
                                    (op_id(inst.operands.get(k)), op_id(inst.operands.get(k + 1)))
                                {
                                    if block_id_set.contains(&pred_bid) {
                                        incomings.push(PhiIncoming {
                                            block: format!("bb_{pred_bid}"),
                                            value: const_val_ref(vid),
                                        });
                                    }
                                }
                                k += 2;
                            }
                            phis.push(PhiNode {
                                result: format!("v{rid}"),
                                ty,
                                incomings,
                                provenance_id: prov_id,
                            });
                        }
                        continue;
                    }
                    // Terminators
                    Op::Return => {
                        terminator = IrTerminator::Return { value: None };
                        continue;
                    }
                    Op::ReturnValue => {
                        let v = op_id(inst.operands.first()).map(&mut const_val_ref);
                        terminator = IrTerminator::Return { value: v };
                        continue;
                    }
                    Op::Branch => {
                        if let Some(t) = op_id(inst.operands.first()) {
                            terminator = IrTerminator::Branch {
                                target: format!("bb_{t}"),
                            };
                        }
                        continue;
                    }
                    Op::BranchConditional => {
                        if let (Some(c), Some(t), Some(f)) = (
                            op_id(inst.operands.first()),
                            op_id(inst.operands.get(1)),
                            op_id(inst.operands.get(2)),
                        ) {
                            terminator = IrTerminator::CondBranch {
                                cond: const_val_ref(c),
                                true_target: format!("bb_{t}"),
                                false_target: format!("bb_{f}"),
                            };
                        }
                        continue;
                    }
                    Op::Switch => {
                        let error = || {
                            SpirvError::Parse("malformed OpSwitch selector, target or case".into())
                        };
                        let mut operands = inst.operands.iter();
                        let selector = op_id(operands.next()).ok_or_else(error)?;
                        let default = op_id(operands.next()).ok_or_else(error)?;
                        let mut cases = Vec::new();
                        while let Some(literal) = operands.next() {
                            let bits = op_bits64(Some(literal)).ok_or_else(error)?;
                            let target = op_id(operands.next()).ok_or_else(error)?;
                            cases.push((bits as i64, format!("bb_{target}")));
                        }
                        terminator = IrTerminator::Switch {
                            selector: const_val_ref(selector),
                            default_target: format!("bb_{default}"),
                            cases,
                        };
                        continue;
                    }
                    Op::Kill | Op::TerminateInvocation => {
                        ir_insts.push(IrInst {
                            result: None,
                            ty: None,
                            op: IrOp::Discard { cond: None },
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                        terminator = IrTerminator::Kill;
                        continue;
                    }
                    Op::DemoteToHelperInvocation => {
                        ir_insts.push(IrInst {
                            result: None,
                            ty: None,
                            op: IrOp::Discard { cond: None },
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                        continue;
                    }
                    Op::Unreachable => {
                        terminator = IrTerminator::Unreachable;
                        continue;
                    }
                    Op::AccessChain | Op::InBoundsAccessChain => {
                        if let (Some(rid), Some(base_id)) = (res_id, op_id(inst.operands.first())) {
                            let extra_indices: Vec<ValueRef> = inst.operands[1..]
                                .iter()
                                .filter_map(|o| op_id(Some(o)).map(&mut const_val_ref))
                                .collect();
                            let first_idx_id = op_id(inst.operands.get(1));
                            if let Some(base_ptr) = ptr_map.get(&base_id).cloned() {
                                let derived = match base_ptr {
                                    PtrOrigin::Shared {
                                        shared_id,
                                        mut indices,
                                        index_spv_id,
                                    } => {
                                        indices.extend(extra_indices);
                                        PtrOrigin::Shared {
                                            shared_id,
                                            indices,
                                            index_spv_id: index_spv_id
                                                .or(first_idx_id)
                                                .or(Some(rid)),
                                        }
                                    }
                                    PtrOrigin::Resource {
                                        resource_id,
                                        mut indices,
                                        is_input,
                                        is_output,
                                        location,
                                        component,
                                        builtin,
                                    } => {
                                        indices.extend(extra_indices);
                                        PtrOrigin::Resource {
                                            resource_id,
                                            indices,
                                            is_input,
                                            is_output,
                                            location,
                                            component,
                                            builtin,
                                        }
                                    }
                                    PtrOrigin::LocalAlloca {
                                        slot_id,
                                        mut indices,
                                    } => {
                                        indices.extend(extra_indices);
                                        PtrOrigin::LocalAlloca { slot_id, indices }
                                    }
                                };
                                ptr_map.insert(rid, derived);
                            }
                        }
                        continue;
                    }
                    Op::SampledImage => {
                        if let (Some(rid), Some(img), Some(samp)) = (
                            res_id,
                            op_id(inst.operands.first()),
                            op_id(inst.operands.get(1)),
                        ) {
                            sampled_image_map.insert(rid, (img, samp));
                        }
                        continue;
                    }
                    Op::Load => {
                        if let (Some(rid), Some(ptr_id)) = (res_id, op_id(inst.operands.first())) {
                            let ty = inst.result_type.map(|t| lower_type(view, t)).unwrap_or(
                                IrType::Int {
                                    width: 32,
                                    signed: false,
                                },
                            );
                            if let Some(origin) = ptr_map.get(&ptr_id).cloned() {
                                // Track loaded opaque image/sampler handles for OpImageSample*
                                if matches!(ty, IrType::Opaque { .. }) {
                                    if let PtrOrigin::Resource { resource_id, .. } = &origin {
                                        loaded_resource_map.insert(rid, resource_id.clone());
                                        continue;
                                    }
                                }
                                let ir_op = match origin {
                                    PtrOrigin::Shared {
                                        shared_id,
                                        indices,
                                        index_spv_id,
                                    } => {
                                        // Attach multi-source provenance from index expression if present
                                        if let Some(idx_id) = index_spv_id {
                                            let idx_wo =
                                                view.word_offset_by_result_id.get(&idx_id).copied();
                                            let idx_entries = resolver.resolve(
                                                &format!("idx_{fid}_{bid}_{this_raw_idx}_{idx_id}"),
                                                idx_wo,
                                                Some(idx_id),
                                                "index_expr",
                                                view.names
                                                    .get(&idx_id)
                                                    .map(String::as_str)
                                                    .unwrap_or(""),
                                                None,
                                            );
                                            let _ = add_prov(idx_entries);
                                        }
                                        let (idx, mem) = lower_shared_indices(
                                            &shared_id,
                                            &indices,
                                            &shared_dims,
                                            &mut synth_id,
                                            &mut defined_in_fn,
                                            &mut ir_insts,
                                            &prov_id,
                                        )?;
                                        IrOp::LoadShared {
                                            shared_id,
                                            index: idx,
                                            member_indices: mem,
                                        }
                                    }
                                    PtrOrigin::Resource {
                                        resource_id,
                                        indices,
                                        is_input,
                                        location,
                                        component,
                                        builtin,
                                        ..
                                    } => {
                                        if let Some(bi) = builtin {
                                            let comp =
                                                indices.first().and_then(value_ref_const_u32);
                                            match map_builtin(bi) {
                                                Some(builtin) => IrOp::ReadBuiltin {
                                                    builtin,
                                                    component: comp,
                                                },
                                                None => IrOp::Opaque {
                                                    op_name: format!("spirv.builtin.{bi:?}"),
                                                    reason: "builtin not modeled".into(),
                                                    operands: indices,
                                                    has_side_effects: false,
                                                },
                                            }
                                        } else if is_input {
                                            let col = indices
                                                .first()
                                                .and_then(value_ref_const_u32)
                                                .or(component)
                                                .unwrap_or(0);
                                            IrOp::LoadInput {
                                                sig_id: location.unwrap_or(0),
                                                semantic: format!("LOC{}", location.unwrap_or(0)),
                                                semantic_index: location.unwrap_or(0),
                                                row: 0,
                                                col,
                                            }
                                        } else {
                                            let r = resources.iter().find(|r| r.id == resource_id);
                                            let mut idx = indices
                                                .last()
                                                .cloned()
                                                .unwrap_or_else(|| ValueRef::const_u32(0));
                                            let mut comp = if indices.len() > 1
                                                && !r.is_some_and(|r| r.element_count.is_some())
                                            {
                                                value_ref_const_u32(&idx)
                                            } else {
                                                None
                                            };
                                            // Address vector components within their uniform field,
                                            // including the extra interface block emitted by Naga.
                                            if let Some(r) =
                                                r.filter(|r| r.kind == ResourceKind::UniformBuffer)
                                            {
                                                let mut ty = &r.ty;
                                                for i in &indices {
                                                    match (ty, value_ref_const_u32(i)) {
                                                        (
                                                            IrType::Struct { fields, .. },
                                                            Some(n),
                                                        ) => {
                                                            let Some(field) =
                                                                fields.get(n as usize)
                                                            else {
                                                                break;
                                                            };
                                                            ty = field;
                                                            if matches!(
                                                                ty,
                                                                IrType::Vector { .. }
                                                                    | IrType::Float { .. }
                                                                    | IrType::Int { .. }
                                                            ) {
                                                                idx = i.clone();
                                                                comp = None;
                                                            }
                                                        }
                                                        (IrType::Vector { .. }, Some(c)) => {
                                                            comp = Some(c);
                                                            break;
                                                        }
                                                        (IrType::Vector { .. }, None) => {
                                                            idx = i.clone();
                                                            break;
                                                        }
                                                        _ => break,
                                                    }
                                                }
                                            }
                                            IrOp::LoadResource {
                                                resource_id,
                                                index: idx,
                                                component: comp,
                                                bounds_checked: false,
                                            }
                                        }
                                    }
                                    PtrOrigin::LocalAlloca { slot_id, indices }
                                        if indices
                                            .iter()
                                            .any(|index| value_ref_const_u32(index).is_none()) =>
                                    {
                                        if let Some(full_ty) = slot_types.get(&slot_id).cloned() {
                                            if let Some(sel_op) = lower_local_dynamic_load(
                                                &slot_id,
                                                &full_ty,
                                                &ty,
                                                &indices,
                                                &mut synth_id,
                                                &mut defined_in_fn,
                                                &mut ir_insts,
                                                &prov_id,
                                            ) {
                                                sel_op
                                            } else {
                                                IrOp::Opaque {
                                                    op_name: "spirv.local.dynamic_load".into(),
                                                    reason:
                                                        "dynamic local aggregate member not modeled"
                                                            .into(),
                                                    operands: indices,
                                                    has_side_effects: false,
                                                }
                                            }
                                        } else {
                                            IrOp::Opaque {
                                                op_name: "spirv.local.dynamic_load".into(),
                                                reason:
                                                    "dynamic local aggregate member not modeled"
                                                        .into(),
                                                operands: indices,
                                                has_side_effects: false,
                                            }
                                        }
                                    }
                                    PtrOrigin::LocalAlloca { slot_id, indices } => {
                                        let c_idxs = constant_indices(indices.iter())?;
                                        if c_idxs.is_empty() {
                                            IrOp::LoadResource {
                                                resource_id: slot_id,
                                                index: ValueRef::const_u32(0),
                                                component: None,
                                                bounds_checked: true,
                                            }
                                        } else {
                                            synth_id += 1;
                                            let tmp_id = synth_id;
                                            defined_in_fn.insert(tmp_id);
                                            let full_ty = slot_types
                                                .get(&slot_id)
                                                .cloned()
                                                .unwrap_or_else(|| ty.clone());
                                            ir_insts.push(IrInst {
                                                result: Some(format!("v{tmp_id}")),
                                                ty: Some(full_ty),
                                                op: IrOp::LoadResource {
                                                    resource_id: slot_id,
                                                    index: ValueRef::const_u32(0),
                                                    component: None,
                                                    bounds_checked: true,
                                                },
                                                fp_flags: None,
                                                provenance_id: prov_id.clone(),
                                            });
                                            IrOp::CompositeExtract {
                                                composite: ValueRef::ssa(format!("v{tmp_id}")),
                                                indices: c_idxs,
                                            }
                                        }
                                    }
                                };
                                defined_in_fn.insert(rid);
                                ir_insts.push(IrInst {
                                    result: Some(format!("v{rid}")),
                                    ty: Some(ty),
                                    op: ir_op,
                                    fp_flags,
                                    provenance_id: prov_id,
                                });
                            }
                        }
                        continue;
                    }
                    Op::Store => {
                        if let (Some(ptr_id), Some(val_id)) =
                            (op_id(inst.operands.first()), op_id(inst.operands.get(1)))
                        {
                            let val_ref = const_val_ref(val_id);
                            if let Some(origin) = ptr_map.get(&ptr_id).cloned() {
                                let ir_op = match origin {
                                    PtrOrigin::Shared {
                                        shared_id,
                                        indices,
                                        index_spv_id,
                                    } => {
                                        if let Some(idx_id) = index_spv_id {
                                            let idx_wo =
                                                view.word_offset_by_result_id.get(&idx_id).copied();
                                            let idx_entries = resolver.resolve(
                                                &format!("idx_{fid}_{bid}_{this_raw_idx}_{idx_id}"),
                                                idx_wo,
                                                Some(idx_id),
                                                "index_expr",
                                                view.names
                                                    .get(&idx_id)
                                                    .map(String::as_str)
                                                    .unwrap_or(""),
                                                None,
                                            );
                                            let _ = add_prov(idx_entries);
                                        }
                                        let (idx, mem) = lower_shared_indices(
                                            &shared_id,
                                            &indices,
                                            &shared_dims,
                                            &mut synth_id,
                                            &mut defined_in_fn,
                                            &mut ir_insts,
                                            &prov_id,
                                        )?;
                                        IrOp::StoreShared {
                                            shared_id,
                                            index: idx,
                                            member_indices: mem,
                                            value: val_ref,
                                        }
                                    }
                                    PtrOrigin::Resource {
                                        resource_id,
                                        indices,
                                        is_output,
                                        location,
                                        component,
                                        builtin,
                                        ..
                                    } => {
                                        if is_output {
                                            let base = component.unwrap_or(0);
                                            let col = match indices.as_slice() {
                                                [] => Some(base),
                                                [index] => value_ref_const_u32(index)
                                                    .and_then(|i| base.checked_add(i)),
                                                _ => None,
                                            };
                                            if col.is_none() && ep.stage == ShaderStage::Ps {
                                                if let Some(output) = resources
                                                    .iter_mut()
                                                    .find(|r| r.id == resource_id)
                                                {
                                                    output.binding_or_slot = u32::MAX;
                                                }
                                            }
                                            IrOp::StoreOutput {
                                                sig_id: location.unwrap_or(0),
                                                semantic: match builtin {
                                                    Some(b) if ep.stage == ShaderStage::Ps => {
                                                        format!("BuiltIn.{b:?}")
                                                    }
                                                    _ => format!(
                                                        "SV_TARGET{}",
                                                        location.unwrap_or(0)
                                                    ),
                                                },
                                                semantic_index: location.unwrap_or(0),
                                                row: 0,
                                                col: col.unwrap_or(base),
                                                value: val_ref,
                                            }
                                        } else {
                                            let idx = indices
                                                .last()
                                                .cloned()
                                                .unwrap_or_else(|| ValueRef::const_u32(0));
                                            IrOp::StoreResource {
                                                resource_id,
                                                index: idx,
                                                component: None,
                                                write_mask: 0xf,
                                                value: val_ref,
                                            }
                                        }
                                    }
                                    PtrOrigin::LocalAlloca { slot_id, indices }
                                        if indices
                                            .iter()
                                            .any(|index| value_ref_const_u32(index).is_none()) =>
                                    {
                                        if let Some(full_ty) = slot_types.get(&slot_id).cloned() {
                                            if let Some(store_op) = lower_local_dynamic_store(
                                                &slot_id,
                                                &full_ty,
                                                &indices,
                                                &val_ref,
                                                &mut synth_id,
                                                &mut defined_in_fn,
                                                &mut ir_insts,
                                                &prov_id,
                                            ) {
                                                store_op
                                            } else {
                                                synth_id += 1;
                                                defined_in_fn.insert(synth_id);
                                                let mut operands = indices;
                                                operands.push(val_ref);
                                                ir_insts.push(IrInst {
                                                    result: Some(format!("v{synth_id}")),
                                                    ty: Some(full_ty),
                                                    op: IrOp::Opaque {
                                                        op_name: "spirv.local.dynamic_store".into(),
                                                        reason: "dynamic local aggregate member not modeled".into(),
                                                        operands,
                                                        has_side_effects: false,
                                                    },
                                                    fp_flags: None,
                                                    provenance_id: prov_id.clone(),
                                                });
                                                IrOp::StoreResource {
                                                    resource_id: slot_id,
                                                    index: ValueRef::const_u32(0),
                                                    component: None,
                                                    write_mask: 0xf,
                                                    value: ValueRef::ssa(format!("v{synth_id}")),
                                                }
                                            }
                                        } else {
                                            synth_id += 1;
                                            defined_in_fn.insert(synth_id);
                                            let mut operands = indices;
                                            operands.push(val_ref);
                                            ir_insts.push(IrInst {
                                                result: Some(format!("v{synth_id}")),
                                                ty: slot_types.get(&slot_id).cloned(),
                                                op: IrOp::Opaque {
                                                    op_name: "spirv.local.dynamic_store".into(),
                                                    reason:
                                                        "dynamic local aggregate member not modeled"
                                                            .into(),
                                                    operands,
                                                    has_side_effects: false,
                                                },
                                                fp_flags: None,
                                                provenance_id: prov_id.clone(),
                                            });
                                            IrOp::StoreResource {
                                                resource_id: slot_id,
                                                index: ValueRef::const_u32(0),
                                                component: None,
                                                write_mask: 0xf,
                                                value: ValueRef::ssa(format!("v{synth_id}")),
                                            }
                                        }
                                    }
                                    PtrOrigin::LocalAlloca { slot_id, indices } => {
                                        let path = constant_indices(indices.iter())?;
                                        let value = if path.is_empty() {
                                            val_ref
                                        } else {
                                            let full_ty = slot_types
                                                .get(&slot_id)
                                                .cloned()
                                                .ok_or_else(|| {
                                                    SpirvError::Parse(format!(
                                                        "missing local slot type for {slot_id}"
                                                    ))
                                                })?;
                                            let whole = push_synth(
                                                &mut synth_id,
                                                &mut defined_in_fn,
                                                &mut ir_insts,
                                                Some(full_ty.clone()),
                                                IrOp::LoadResource {
                                                    resource_id: slot_id.clone(),
                                                    index: ValueRef::const_u32(0),
                                                    component: None,
                                                    bounds_checked: true,
                                                },
                                                None,
                                                &prov_id,
                                            );
                                            push_synth(
                                                &mut synth_id,
                                                &mut defined_in_fn,
                                                &mut ir_insts,
                                                Some(full_ty),
                                                IrOp::CompositeInsert {
                                                    composite: whole,
                                                    value: val_ref,
                                                    indices: path,
                                                },
                                                None,
                                                &prov_id,
                                            )
                                        };
                                        IrOp::StoreResource {
                                            resource_id: slot_id,
                                            index: ValueRef::const_u32(0),
                                            component: None,
                                            write_mask: 0xf,
                                            value,
                                        }
                                    }
                                };
                                ir_insts.push(IrInst {
                                    result: None,
                                    ty: None,
                                    op: ir_op,
                                    fp_flags,
                                    provenance_id: prov_id,
                                });
                            }
                        }
                        continue;
                    }
                    Op::AtomicLoad
                    | Op::AtomicStore
                    | Op::AtomicExchange
                    | Op::AtomicCompareExchange
                    | Op::AtomicCompareExchangeWeak
                    | Op::AtomicIIncrement
                    | Op::AtomicIDecrement
                    | Op::AtomicIAdd
                    | Op::AtomicISub
                    | Op::AtomicSMin
                    | Op::AtomicUMin
                    | Op::AtomicSMax
                    | Op::AtomicUMax
                    | Op::AtomicAnd
                    | Op::AtomicOr
                    | Op::AtomicXor => {
                        if let Some(ptr_id) = op_id(inst.operands.first()) {
                            let (val_ref, compare_value) =
                                atomic_payload(inst, &mut const_val_ref)?;
                            let op_name = format!("{op:?}");
                            if let Some(PtrOrigin::Shared {
                                shared_id, indices, ..
                            }) = ptr_map.get(&ptr_id).cloned()
                            {
                                let (idx, mem) = lower_shared_indices(
                                    &shared_id,
                                    &indices,
                                    &shared_dims,
                                    &mut synth_id,
                                    &mut defined_in_fn,
                                    &mut ir_insts,
                                    &prov_id,
                                )?;
                                if let Some(rid) = res_id {
                                    defined_in_fn.insert(rid);
                                }
                                ir_insts.push(IrInst {
                                    result: res_id.map(|r| format!("v{r}")),
                                    ty: inst.result_type.map(|t| lower_type(view, t)),
                                    op: IrOp::AtomicShared {
                                        shared_id,
                                        index: idx,
                                        member_indices: mem,
                                        atomic_op: op_name,
                                        value: val_ref,
                                        compare_value,
                                    },
                                    fp_flags,
                                    provenance_id: prov_id,
                                });
                                continue;
                            }
                            if let Some(PtrOrigin::Resource {
                                resource_id,
                                indices,
                                ..
                            }) = ptr_map.get(&ptr_id)
                            {
                                if let Some(rid) = res_id {
                                    defined_in_fn.insert(rid);
                                }
                                ir_insts.push(IrInst {
                                    result: res_id.map(|rid| format!("v{rid}")),
                                    ty: inst.result_type.map(|t| lower_type(view, t)),
                                    op: IrOp::AtomicResource {
                                        resource_id: resource_id.clone(),
                                        index: indices
                                            .last()
                                            .cloned()
                                            .unwrap_or_else(|| ValueRef::const_u32(0)),
                                        atomic_op: op_name,
                                        value: val_ref,
                                        compare_value,
                                    },
                                    fp_flags,
                                    provenance_id: prov_id,
                                });
                                continue;
                            }
                        }
                        // Unknown pointer provenance: neither storage class nor effects are known.
                        if let Some(rid) = res_id {
                            defined_in_fn.insert(rid);
                        }
                        ir_insts.push(IrInst {
                            result: res_id.map(|r| format!("v{r}")),
                            ty: inst.result_type.map(|t| lower_type(view, t)),
                            op: IrOp::Opaque {
                                op_name: format!("spirv.{op:?}"),
                                reason: "unknown atomic pointer".into(),
                                operands: vec![],
                                has_side_effects: true,
                            },
                            fp_flags,
                            provenance_id: prov_id,
                        });
                        continue;
                    }
                    Op::ControlBarrier => {
                        let exec_id = op_id(inst.operands.first()).unwrap_or(0);
                        let mem_id = op_id(inst.operands.get(1)).unwrap_or(0);
                        let sem_id = op_id(inst.operands.get(2)).unwrap_or(0);
                        let exec_scope = fixed_scope(view, exec_id);
                        let mem_scope = fixed_scope(view, mem_id);
                        let semantics = view.const_u64(sem_id).unwrap_or(0) as u32;
                        ir_insts.push(IrInst {
                            result: None,
                            ty: None,
                            op: IrOp::ControlBarrier {
                                exec_scope,
                                mem_scope,
                                semantics,
                            },
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                        continue;
                    }
                    Op::MemoryBarrier => {
                        let mem_id = op_id(inst.operands.first()).unwrap_or(0);
                        let sem_id = op_id(inst.operands.get(1)).unwrap_or(0);
                        ir_insts.push(IrInst {
                            result: None,
                            ty: None,
                            op: IrOp::MemoryBarrier {
                                mem_scope: fixed_scope(view, mem_id),
                                semantics: view.const_u64(sem_id).unwrap_or(0) as u32,
                            },
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                        continue;
                    }
                    Op::FunctionCall => {
                        if let Some(callee_id) = op_id(inst.operands.first()) {
                            let mut call_args = Vec::new();
                            for arg_op in &inst.operands[1..] {
                                if let Some(aid) = op_id(Some(arg_op)) {
                                    if let Some(PtrOrigin::LocalAlloca { slot_id, indices }) =
                                        ptr_map.get(&aid).cloned()
                                    {
                                        synth_id += 1;
                                        let ld_id = synth_id;
                                        defined_in_fn.insert(ld_id);
                                        let full_ty = slot_types.get(&slot_id).cloned().unwrap_or(
                                            IrType::Int {
                                                width: 32,
                                                signed: false,
                                            },
                                        );
                                        ir_insts.push(IrInst {
                                            result: Some(format!("v{ld_id}")),
                                            ty: Some(full_ty),
                                            op: IrOp::LoadResource {
                                                resource_id: slot_id,
                                                index: ValueRef::const_u32(0),
                                                component: None,
                                                bounds_checked: true,
                                            },
                                            fp_flags: None,
                                            provenance_id: prov_id.clone(),
                                        });
                                        let c_idxs = constant_indices(indices.iter())?;
                                        if c_idxs.is_empty() {
                                            call_args.push(ValueRef::ssa(format!("v{ld_id}")));
                                        } else {
                                            synth_id += 1;
                                            let ex_id = synth_id;
                                            defined_in_fn.insert(ex_id);
                                            ir_insts.push(IrInst {
                                                result: Some(format!("v{ex_id}")),
                                                ty: None,
                                                op: IrOp::CompositeExtract {
                                                    composite: ValueRef::ssa(format!("v{ld_id}")),
                                                    indices: c_idxs,
                                                },
                                                fp_flags: None,
                                                provenance_id: prov_id.clone(),
                                            });
                                            call_args.push(ValueRef::ssa(format!("v{ex_id}")));
                                        }
                                    } else {
                                        call_args.push(const_val_ref(aid));
                                    }
                                }
                            }
                            if let Some(rid) = res_id {
                                defined_in_fn.insert(rid);
                            }
                            ir_insts.push(IrInst {
                                result: res_id.map(|r| format!("v{r}")),
                                ty: inst.result_type.map(|t| lower_type(view, t)),
                                op: IrOp::Call {
                                    callee: format!("fn_{callee_id}"),
                                    args: call_args,
                                },
                                fp_flags,
                                provenance_id: prov_id,
                            });
                        }
                        continue;
                    }
                    Op::All | Op::Any => {
                        if let (Some(rid), Some(vec_id)) = (res_id, op_id(inst.operands.first())) {
                            let vec_len =
                                id_types
                                    .get(&vec_id)
                                    .and_then(|tid| match view.types.get(tid) {
                                        Some(SpirvType::Vector { count, .. })
                                            if *count >= 2 && *count <= 16 =>
                                        {
                                            Some(*count)
                                        }
                                        _ => None,
                                    });
                            if let Some(len) = vec_len {
                                let vref = const_val_ref(vec_id);
                                let is_all = inst.class.opcode == Op::All;
                                lower_bool_vec_reduce(
                                    rid,
                                    &vref,
                                    len,
                                    is_all,
                                    &mut synth_id,
                                    &mut defined_in_fn,
                                    &mut ir_insts,
                                    &prov_id,
                                );
                                continue;
                            }
                        }
                    }
                    Op::MatrixTimesVector
                    | Op::VectorTimesMatrix
                    | Op::MatrixTimesScalar
                    | Op::MatrixTimesMatrix => {
                        if let Some(rid) = res_id {
                            if try_lower_matrix_op(
                                view,
                                inst,
                                rid,
                                &id_types,
                                &mut const_val_ref,
                                &mut synth_id,
                                &mut defined_in_fn,
                                &mut ir_insts,
                                &fp_flags,
                                &prov_id,
                            ) {
                                continue;
                            }
                        }
                    }
                    Op::ExtInst => {
                        if let (Some(rid), Some(set_id), Some(ext_op)) = (
                            res_id,
                            op_id(inst.operands.first()),
                            op_u32(inst.operands.get(1)),
                        ) {
                            if view.ext_glsl_ids.contains(&set_id)
                                && matches!(ext_op, 5 | 7 | 38 | 39 | 41 | 42 | 44 | 45)
                            {
                                let res_ty = inst
                                    .result_type
                                    .map(|t| lower_type(view, t))
                                    .unwrap_or(IrType::Int {
                                        width: 32,
                                        signed: false,
                                    });
                                if try_lower_glsl_int_ext(
                                    view,
                                    rid,
                                    ext_op,
                                    &res_ty,
                                    &inst.operands[2..],
                                    &mut synth_id,
                                    &mut defined_in_fn,
                                    &mut ir_insts,
                                    &prov_id,
                                ) {
                                    continue;
                                }
                            }
                        }
                    }
                    _ => {}
                }

                // General value-producing or side-effecting SPIR-V instruction lowering
                if let Some(mut lowered) = lower_general_inst(
                    view,
                    inst,
                    &id_types,
                    &sampled_image_map,
                    &loaded_resource_map,
                    &mut const_val_ref,
                ) {
                    if let IrOp::WaveOp {
                        intrinsic, args, ..
                    } = &mut lowered
                    {
                        if let Some((kind, inclusive)) = subgroup::classify(view, inst, &id_types) {
                            *intrinsic = Some(kind);
                            if inst.class.opcode == Op::GroupNonUniformQuadSwap {
                                args.truncate(1);
                            }
                            if inclusive {
                                let rhs = args[0].clone();
                                let lhs = push_synth(
                                    &mut synth_id,
                                    &mut defined_in_fn,
                                    &mut ir_insts,
                                    inst.result_type.map(|t| lower_type(view, t)),
                                    lowered,
                                    None,
                                    &prov_id,
                                );
                                lowered = IrOp::IAdd { lhs, rhs };
                            }
                        }
                    }
                    if let Some(rid) = res_id {
                        defined_in_fn.insert(rid);
                    }
                    ir_insts.push(IrInst {
                        result: res_id.map(|r| format!("v{r}")),
                        ty: inst.result_type.map(|t| lower_type(view, t)),
                        op: lowered,
                        fp_flags,
                        provenance_id: prov_id,
                    });
                }
            }

            ir_blocks.push(IrBlock {
                id: format!("bb_{bid}"),
                phis,
                structured_control,
                instructions: ir_insts,
                terminator,
            });
        }

        // Prepend entry prologue (param slot stores & materialized OpConstantComposite) to entry block
        if let Some(first_blk) = ir_blocks.first_mut() {
            if !entry_prologue.is_empty() {
                entry_prologue.append(&mut first_blk.instructions);
                first_blk.instructions = entry_prologue;
            }
        }

        // Sanitize any value references that were skipped (e.g. pointer/image handles passed as args)
        sanitize_block_ssa_refs(&mut ir_blocks, &defined_in_fn);
        remove_dead_continue_annotations(&mut ir_blocks);

        functions.push(IrFunction {
            id: format!("fn_{fid}"),
            name: fname,
            is_entry: fid == ep.func_id,
            params,
            return_type: ret_ty,
            blocks: ir_blocks,
        });
    }

    subgroup::entry_wrapper(&mut functions, &resources);
    let ir = CoreSsaIr {
        frontier: None,
        schema_version: CORE_SSA_IR_SCHEMA_VERSION.to_string(),
        producer: ProducerInfo {
            name: "sv_spirv_frontend".to_string(),
            version: FRONTEND_VERSION.to_string(),
            frontend_sha256: sha256_hex(format!("sv_spirv_frontend:{FRONTEND_VERSION}").as_bytes()),
            artifact_sha256: view.sha256.clone(),
        },
        unit_id: opts.unit_id.clone(),
        execution_model: ExecutionModel {
            stage: ep.stage,
            entry_point: ep.name.clone(),
            local_size: ep.local_size,
            wave_size: ep.subgroup_size,
            fp_model,
        },
        resources,
        shared_memory,
        provenance_table: prov_table,
        functions,
    };
    validate_core_ir(&ir)?;
    Ok(ir)
}

fn atomic_payload(
    inst: &Instruction,
    mut val: impl FnMut(u32) -> ValueRef,
) -> Result<(Option<ValueRef>, Option<ValueRef>), SpirvError> {
    let invalid = || SpirvError::Parse(format!("invalid {:?} operands", inst.class.opcode));
    let mut operand = |i| {
        op_id(inst.operands.get(i))
            .map(&mut val)
            .ok_or_else(invalid)
    };
    match (inst.class.opcode, inst.operands.len()) {
        (Op::AtomicLoad | Op::AtomicIIncrement | Op::AtomicIDecrement, 3) => Ok((None, None)),
        (Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak, 6) => {
            // Operand 3 is the memory semantics for an unequal comparison.
            Ok((Some(operand(4)?), Some(operand(5)?)))
        }
        (
            Op::AtomicStore
            | Op::AtomicExchange
            | Op::AtomicIAdd
            | Op::AtomicISub
            | Op::AtomicSMin
            | Op::AtomicUMin
            | Op::AtomicSMax
            | Op::AtomicUMax
            | Op::AtomicAnd
            | Op::AtomicOr
            | Op::AtomicXor,
            4,
        ) => Ok((Some(operand(3)?), None)),
        _ => Err(invalid()),
    }
}

fn lower_general_inst<F>(
    view: &SpirvModuleView,
    inst: &Instruction,
    id_types: &BTreeMap<u32, u32>,
    sampled_image_map: &BTreeMap<u32, (u32, u32)>,
    loaded_resource_map: &BTreeMap<u32, String>,
    val: &mut F,
) -> Option<IrOp>
where
    F: FnMut(u32) -> ValueRef,
{
    let op = inst.class.opcode;
    let id0 = || op_id(inst.operands.first());
    let id1 = || op_id(inst.operands.get(1));
    let id2 = || op_id(inst.operands.get(2));
    let bin = |val: &mut F| -> Option<(ValueRef, ValueRef)> { Some((val(id0()?), val(id1()?))) };
    let un = |val: &mut F| -> Option<ValueRef> { Some(val(id0()?)) };

    match op {
        Op::CopyObject => Some(IrOp::Copy { src: un(val)? }),
        Op::IAdd => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::IAdd { lhs, rhs })
        }
        Op::ISub => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::ISub { lhs, rhs })
        }
        Op::IMul => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::IMul { lhs, rhs })
        }
        Op::UDiv => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::UDiv { lhs, rhs })
        }
        Op::SDiv => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::SDiv { lhs, rhs })
        }
        Op::UMod => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::UMod { lhs, rhs })
        }
        Op::SRem => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::SRem { lhs, rhs })
        }
        Op::SMod => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::SMod { lhs, rhs })
        }
        Op::BitwiseAnd => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::BitAnd { lhs, rhs })
        }
        Op::BitwiseOr => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::BitOr { lhs, rhs })
        }
        Op::BitwiseXor => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::BitXor { lhs, rhs })
        }
        Op::Not => Some(IrOp::BitNot { src: un(val)? }),
        Op::ShiftLeftLogical => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::Shl { lhs, rhs })
        }
        Op::ShiftRightLogical => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::LShr { lhs, rhs })
        }
        Op::ShiftRightArithmetic => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::AShr { lhs, rhs })
        }
        Op::FAdd => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FAdd { lhs, rhs })
        }
        Op::FSub => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FSub { lhs, rhs })
        }
        Op::FMul | Op::VectorTimesScalar => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FMul { lhs, rhs })
        }
        Op::FDiv => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FDiv { lhs, rhs })
        }
        Op::FMod => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FMod { lhs, rhs })
        }
        Op::FRem => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FRem { lhs, rhs })
        }
        Op::FNegate => Some(IrOp::FNeg { src: un(val)? }),
        Op::SNegate => Some(IrOp::ISub {
            lhs: ValueRef::const_i32(0),
            rhs: un(val)?,
        }),
        Op::IEqual | Op::LogicalEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::ICmp {
                pred: CmpPred::Eq,
                lhs,
                rhs,
            })
        }
        Op::INotEqual | Op::LogicalNotEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::ICmp {
                pred: CmpPred::Ne,
                lhs,
                rhs,
            })
        }
        Op::ULessThan => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::ICmp {
                pred: CmpPred::ULt,
                lhs,
                rhs,
            })
        }
        Op::ULessThanEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::ICmp {
                pred: CmpPred::ULe,
                lhs,
                rhs,
            })
        }
        Op::UGreaterThan => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::ICmp {
                pred: CmpPred::UGt,
                lhs,
                rhs,
            })
        }
        Op::UGreaterThanEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::ICmp {
                pred: CmpPred::UGe,
                lhs,
                rhs,
            })
        }
        Op::SLessThan => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::ICmp {
                pred: CmpPred::SLt,
                lhs,
                rhs,
            })
        }
        Op::SLessThanEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::ICmp {
                pred: CmpPred::SLe,
                lhs,
                rhs,
            })
        }
        Op::SGreaterThan => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::ICmp {
                pred: CmpPred::SGt,
                lhs,
                rhs,
            })
        }
        Op::SGreaterThanEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::ICmp {
                pred: CmpPred::SGe,
                lhs,
                rhs,
            })
        }
        Op::FOrdEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FCmp {
                pred: CmpPred::OEq,
                lhs,
                rhs,
            })
        }
        Op::FOrdNotEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FCmp {
                pred: CmpPred::ONe,
                lhs,
                rhs,
            })
        }
        Op::FOrdLessThan => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FCmp {
                pred: CmpPred::OLt,
                lhs,
                rhs,
            })
        }
        Op::FOrdLessThanEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FCmp {
                pred: CmpPred::OLe,
                lhs,
                rhs,
            })
        }
        Op::FOrdGreaterThan => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FCmp {
                pred: CmpPred::OGt,
                lhs,
                rhs,
            })
        }
        Op::FOrdGreaterThanEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FCmp {
                pred: CmpPred::OGe,
                lhs,
                rhs,
            })
        }
        Op::FUnordEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FCmp {
                pred: CmpPred::UEq,
                lhs,
                rhs,
            })
        }
        Op::FUnordNotEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FCmp {
                pred: CmpPred::UNe,
                lhs,
                rhs,
            })
        }
        Op::FUnordLessThan => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FCmp {
                pred: CmpPred::ULtFp,
                lhs,
                rhs,
            })
        }
        Op::FUnordLessThanEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FCmp {
                pred: CmpPred::ULeFp,
                lhs,
                rhs,
            })
        }
        Op::FUnordGreaterThan => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FCmp {
                pred: CmpPred::UGtFp,
                lhs,
                rhs,
            })
        }
        Op::FUnordGreaterThanEqual => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::FCmp {
                pred: CmpPred::UGeFp,
                lhs,
                rhs,
            })
        }
        Op::LogicalAnd => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::LogicalAnd { lhs, rhs })
        }
        Op::LogicalOr => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::LogicalOr { lhs, rhs })
        }
        Op::LogicalNot => Some(IrOp::LogicalNot { src: un(val)? }),
        Op::Select => Some(IrOp::Select {
            cond: val(id0()?),
            true_val: val(id1()?),
            false_val: val(id2()?),
        }),
        Op::IsNan => Some(IrOp::IsNan { src: un(val)? }),
        Op::IsInf => Some(IrOp::IsInf { src: un(val)? }),
        Op::Bitcast => Some(IrOp::Bitcast { src: un(val)? }),
        Op::UConvert | Op::SConvert => {
            // Both integer conversions retain the low bits when narrowing.
            // Only widening depends on the signedness of the operation.
            let source = id0()?;
            let src = val(source);
            let from = id_types
                .get(&source)
                .and_then(|&t| lower_type(view, t).bitcast_shape());
            let to = inst
                .result_type
                .and_then(|t| lower_type(view, t).bitcast_shape());
            Some(match (from, to) {
                (Some((a, w)), Some((b, n))) if a == b && w > n => IrOp::Trunc { src },
                (Some((a, w)), Some((b, n))) if a == b && w < n => {
                    if op == Op::SConvert {
                        IrOp::SExt { src }
                    } else {
                        IrOp::ZExt { src }
                    }
                }
                _ => IrOp::Opaque {
                    op_name: format!("spirv.{op:?}"),
                    reason: "unknown integer conversion shape".into(),
                    operands: vec![src],
                    has_side_effects: false,
                },
            })
        }
        Op::ConvertFToU => Some(IrOp::FpToUi { src: un(val)? }),
        Op::ConvertFToS => Some(IrOp::FpToSi { src: un(val)? }),
        Op::ConvertUToF => Some(IrOp::UiToFp { src: un(val)? }),
        Op::ConvertSToF => Some(IrOp::SiToFp { src: un(val)? }),
        Op::FConvert => {
            // Determine widen vs narrow by result type width
            let dst_w = inst
                .result_type
                .and_then(|t| match view.types.get(&t) {
                    Some(SpirvType::Float { width }) => Some(*width),
                    _ => None,
                })
                .unwrap_or(32);
            if dst_w >= 32 {
                Some(IrOp::FpExt { src: un(val)? })
            } else {
                Some(IrOp::FpTrunc { src: un(val)? })
            }
        }
        Op::CompositeConstruct => {
            let elements = inst
                .operands
                .iter()
                .filter_map(|o| op_id(Some(o)).map(&mut *val))
                .collect();
            Some(IrOp::CompositeConstruct { elements })
        }
        Op::CompositeExtract => {
            let comp = val(id0()?);
            let indices = inst.operands[1..]
                .iter()
                .filter_map(|o| op_u32(Some(o)))
                .collect();
            Some(IrOp::CompositeExtract {
                composite: comp,
                indices,
            })
        }
        Op::CompositeInsert => {
            let value = val(id0()?);
            let composite = val(id1()?);
            let indices = inst.operands[2..]
                .iter()
                .filter_map(|o| op_u32(Some(o)))
                .collect();
            Some(IrOp::CompositeInsert {
                composite,
                value,
                indices,
            })
        }
        Op::VectorShuffle => {
            let v1 = val(id0()?);
            let v2 = val(id1()?);
            let components = inst.operands[2..]
                .iter()
                .filter_map(|o| op_u32(Some(o)))
                .collect();
            Some(IrOp::VectorShuffle { v1, v2, components })
        }
        Op::Dot => {
            let (lhs, rhs) = bin(val)?;
            Some(IrOp::ExtMath {
                func: MathFunc::Dot,
                args: vec![lhs, rhs],
            })
        }
        Op::ExtInst => {
            let set_id = id0()?;
            let ext_op = op_u32(inst.operands.get(1))?;
            let args: Vec<ValueRef> = inst.operands[2..]
                .iter()
                .filter_map(|o| op_id(Some(o)).map(&mut *val))
                .collect();
            if view.ext_glsl_ids.contains(&set_id) {
                if let Some(m) = map_glsl_std_450(ext_op) {
                    if m == MathFunc::Fma && args.len() >= 3 {
                        return Some(IrOp::Fma {
                            a: args[0].clone(),
                            b: args[1].clone(),
                            c: args[2].clone(),
                        });
                    }
                    if m == MathFunc::Abs && args.len() == 1 {
                        return Some(IrOp::FAbs {
                            src: args[0].clone(),
                        });
                    }
                    return Some(IrOp::ExtMath { func: m, args });
                }
            }
            Some(IrOp::Opaque {
                op_name: format!("spirv.ExtInst.{ext_op}"),
                reason: "unmodeled_ext_inst".into(),
                operands: args,
                has_side_effects: false,
            })
        }
        // Implicit-LOD texture sampling (Pass 2 uniformity target!)
        Op::ImageSampleImplicitLod
        | Op::ImageSampleDrefImplicitLod
        | Op::ImageSampleProjImplicitLod
        | Op::ImageSampleProjDrefImplicitLod => {
            let si = id0().unwrap_or(0);
            let (tex_id, samp_id) =
                resolve_sampled_image(si, sampled_image_map, loaded_resource_map);
            let coord = id1().map(&mut *val).into_iter().collect();
            Some(IrOp::TextureSampleImplicitLod {
                texture_id: tex_id,
                sampler_id: samp_id,
                coord,
                image_operands: Vec::new(),
                bias: None,
            })
        }
        // Explicit-LOD texture sampling & fetch
        Op::ImageSampleExplicitLod
        | Op::ImageSampleDrefExplicitLod
        | Op::ImageSampleProjExplicitLod
        | Op::ImageSampleProjDrefExplicitLod => {
            let si = id0().unwrap_or(0);
            let (tex_id, samp_id) =
                resolve_sampled_image(si, sampled_image_map, loaded_resource_map);
            let coord = id1().map(&mut *val).into_iter().collect();
            let lod = id2()
                .map(&mut *val)
                .unwrap_or_else(|| ValueRef::const_f32(0.0));
            Some(IrOp::TextureSampleExplicitLod {
                texture_id: tex_id,
                sampler_id: samp_id,
                coord,
                image_operands: Vec::new(),
                lod: Some(lod),
            })
        }
        Op::ImageFetch | Op::ImageRead => {
            let img = id0().unwrap_or(0);
            let tex_id = loaded_resource_map
                .get(&img)
                .cloned()
                .unwrap_or_else(|| format!("img_{img}"));
            let coord = id1().map(&mut *val).into_iter().collect();
            Some(IrOp::TextureLoad {
                texture_id: tex_id,
                coord,
                image_operands: Vec::new(),
                lod: None,
            })
        }
        Op::DPdx => Some(IrOp::Derivative {
            axis: DerivativeAxis::Dpdx,
            value: un(val)?,
        }),
        Op::DPdy => Some(IrOp::Derivative {
            axis: DerivativeAxis::Dpdy,
            value: un(val)?,
        }),
        Op::Fwidth => Some(IrOp::Derivative {
            axis: DerivativeAxis::Fwidth,
            value: un(val)?,
        }),
        Op::DPdxFine => Some(IrOp::Derivative {
            axis: DerivativeAxis::DpdxFine,
            value: un(val)?,
        }),
        Op::DPdyFine => Some(IrOp::Derivative {
            axis: DerivativeAxis::DpdyFine,
            value: un(val)?,
        }),
        Op::DPdxCoarse => Some(IrOp::Derivative {
            axis: DerivativeAxis::DpdxCoarse,
            value: un(val)?,
        }),
        Op::DPdyCoarse => Some(IrOp::Derivative {
            axis: DerivativeAxis::DpdyCoarse,
            value: un(val)?,
        }),
        Op::GroupNonUniformElect
        | Op::GroupNonUniformAll
        | Op::GroupNonUniformAny
        | Op::GroupNonUniformAllEqual
        | Op::GroupNonUniformBroadcast
        | Op::GroupNonUniformBroadcastFirst
        | Op::GroupNonUniformBallot
        | Op::GroupNonUniformInverseBallot
        | Op::GroupNonUniformBallotBitExtract
        | Op::GroupNonUniformBallotBitCount
        | Op::GroupNonUniformBallotFindLSB
        | Op::GroupNonUniformBallotFindMSB
        | Op::GroupNonUniformShuffle
        | Op::GroupNonUniformShuffleXor
        | Op::GroupNonUniformShuffleUp
        | Op::GroupNonUniformShuffleDown
        | Op::GroupNonUniformIAdd
        | Op::GroupNonUniformFAdd
        | Op::GroupNonUniformIMul
        | Op::GroupNonUniformFMul
        | Op::GroupNonUniformSMin
        | Op::GroupNonUniformUMin
        | Op::GroupNonUniformFMin
        | Op::GroupNonUniformSMax
        | Op::GroupNonUniformUMax
        | Op::GroupNonUniformFMax
        | Op::GroupNonUniformBitwiseAnd
        | Op::GroupNonUniformBitwiseOr
        | Op::GroupNonUniformBitwiseXor
        | Op::GroupNonUniformLogicalAnd
        | Op::GroupNonUniformLogicalOr
        | Op::GroupNonUniformLogicalXor
        | Op::GroupNonUniformQuadBroadcast
        | Op::GroupNonUniformQuadSwap => {
            let args: Vec<ValueRef> = inst
                .operands
                .iter()
                .skip(1)
                .filter_map(|o| op_id(Some(o)).map(&mut *val))
                .collect();
            Some(IrOp::WaveOp {
                intrinsic: None,
                wave_kind: format!("{op:?}"),
                args,
            })
        }
        Op::FunctionCall => {
            let callee_id = id0()?;
            let args = inst.operands[1..]
                .iter()
                .filter_map(|o| op_id(Some(o)).map(&mut *val))
                .collect();
            Some(IrOp::Call {
                callee: format!("fn_{callee_id}"),
                args,
            })
        }
        Op::ImageWrite => {
            let args = inst
                .operands
                .iter()
                .skip(1)
                .filter_map(|o| op_id(Some(o)).map(&mut *val))
                .collect();
            Some(IrOp::Opaque {
                op_name: "spirv.ImageWrite".into(),
                reason: "storage_image_write".into(),
                operands: args,
                has_side_effects: true,
            })
        }
        Op::Nop => None,
        other => {
            let operands = inst
                .operands
                .iter()
                .filter_map(|o| op_id(Some(o)).map(&mut *val))
                .collect();
            Some(IrOp::Opaque {
                op_name: format!("spirv.{other:?}"),
                reason: "unmodeled_spirv_opcode".into(),
                operands,
                has_side_effects: inst.result_id.is_none()
                    || matches!(
                        other,
                        Op::AtomicFlagTestAndSet
                            | Op::AtomicFlagClear
                            | Op::AtomicFAddEXT
                            | Op::AtomicFMinEXT
                            | Op::AtomicFMaxEXT
                    ),
            })
        }
    }
}

fn resolve_sampled_image(
    si: u32,
    sampled_image_map: &BTreeMap<u32, (u32, u32)>,
    loaded_resource_map: &BTreeMap<u32, String>,
) -> (String, Option<String>) {
    if let Some((img, samp)) = sampled_image_map.get(&si) {
        let t = loaded_resource_map
            .get(img)
            .cloned()
            .unwrap_or_else(|| format!("img_{img}"));
        let s = loaded_resource_map
            .get(samp)
            .cloned()
            .or_else(|| Some(format!("samp_{samp}")));
        (t, s)
    } else {
        let t = loaded_resource_map
            .get(&si)
            .cloned()
            .unwrap_or_else(|| format!("img_{si}"));
        (t, None)
    }
}

fn map_glsl_std_450(ext_op: u32) -> Option<MathFunc> {
    match ext_op {
        1 => Some(MathFunc::RoundEven),
        2 => Some(MathFunc::RoundEven),
        3 => Some(MathFunc::Trunc),
        4 => Some(MathFunc::Abs),
        8 => Some(MathFunc::Floor),
        9 => Some(MathFunc::Ceil),
        10 => Some(MathFunc::Fract),
        13 => Some(MathFunc::Sin),
        14 => Some(MathFunc::Cos),
        26 => Some(MathFunc::Pow),
        29 => Some(MathFunc::Exp2),
        30 => Some(MathFunc::Log2),
        31 => Some(MathFunc::Sqrt),
        32 => Some(MathFunc::Rsqrt),
        37 => Some(MathFunc::FMin),
        40 => Some(MathFunc::FMax),
        43 => Some(MathFunc::FClamp),
        50 => Some(MathFunc::Fma),
        66 => Some(MathFunc::Length),
        69 => Some(MathFunc::Normalize),
        79 => Some(MathFunc::FMin),   // NMin
        80 => Some(MathFunc::FMax),   // NMax
        81 => Some(MathFunc::FClamp), // NClamp
        _ => None,
    }
}

fn map_builtin(bi: BuiltIn) -> Option<BuiltinKind> {
    Some(match bi {
        BuiltIn::LocalInvocationId => BuiltinKind::LocalInvocationId,
        BuiltIn::LocalInvocationIndex => BuiltinKind::LocalInvocationIndex,
        BuiltIn::WorkgroupId => BuiltinKind::WorkgroupId,
        BuiltIn::GlobalInvocationId => BuiltinKind::GlobalInvocationId,
        BuiltIn::NumWorkgroups => BuiltinKind::NumWorkgroups,
        BuiltIn::SubgroupLocalInvocationId => BuiltinKind::SubgroupInvocationId,
        BuiltIn::SubgroupSize => BuiltinKind::SubgroupSize,
        BuiltIn::FragCoord => BuiltinKind::FragCoord,
        BuiltIn::FrontFacing => BuiltinKind::FrontFacing,
        BuiltIn::HelperInvocation => BuiltinKind::HelperInvocation,
        BuiltIn::SampleId => BuiltinKind::SampleId,
        _ => return None,
    })
}

fn fixed_scope(view: &SpirvModuleView, id: u32) -> String {
    let Some(v) = view.const_u64(id) else {
        return "Unresolved".into();
    };
    match v {
        0 => "CrossDevice".to_string(),
        1 => "Device".to_string(),
        2 => "Workgroup".to_string(),
        3 => "Subgroup".to_string(),
        4 => "Invocation".to_string(),
        _ => format!("Scope({v})"),
    }
}

fn materialize_const_composite(
    view: &SpirvModuleView,
    cid: u32,
    defined_in_fn: &mut BTreeSet<u32>,
    out_insts: &mut Vec<IrInst>,
) {
    let mut visiting = Vec::new();
    materialize_const_composite_inner(view, cid, defined_in_fn, out_insts, &mut visiting);
}

fn materialize_const_composite_inner(
    view: &SpirvModuleView,
    cid: u32,
    defined_in_fn: &mut BTreeSet<u32>,
    out_insts: &mut Vec<IrInst>,
    visiting: &mut Vec<u32>,
) {
    const MAX_CONST_DEPTH: usize = 64;
    if defined_in_fn.contains(&cid) || visiting.len() >= MAX_CONST_DEPTH || visiting.contains(&cid)
    {
        return;
    }
    if let Some(SpirvConst::Null(t)) = view.constants.get(&cid) {
        if let Some(SpirvType::Vector { elem_id, count: 4 }) = view.types.get(t) {
            if let Some(SpirvType::Int { width: 32, signed }) = view.types.get(elem_id) {
                defined_in_fn.insert(cid);
                out_insts.push(IrInst {
                    result: Some(format!("v{cid}")),
                    ty: Some(lower_type(view, *t)),
                    op: IrOp::CompositeConstruct {
                        elements: vec![
                            ValueRef::ConstInt {
                                width: 32,
                                value: 0,
                                signed: *signed
                            };
                            4
                        ],
                    },
                    fp_flags: None,
                    provenance_id: None,
                });
            }
        }
        return;
    }
    let Some(SpirvConst::Composite(elem_ids)) = view.constants.get(&cid) else {
        return;
    };
    visiting.push(cid);
    let mut elements = Vec::with_capacity(elem_ids.len());
    for &eid in elem_ids {
        materialize_const_composite_inner(view, eid, defined_in_fn, out_insts, visiting);
        elements.push(resolve_value_ref(view, eid));
    }
    visiting.pop();
    let elem_ty = elements.first().map(|e| match e {
        ValueRef::ConstFloat { width, .. } => IrType::Float { width: *width },
        ValueRef::ConstInt { width, signed, .. } => IrType::Int {
            width: *width,
            signed: *signed,
        },
        ValueRef::ConstBool { .. } => IrType::Bool,
        _ => IrType::Float { width: 32 },
    });
    let comp_ty = elem_ty.map(|et| IrType::Vector {
        elem: Box::new(et),
        len: elements.len() as u32,
    });
    defined_in_fn.insert(cid);
    out_insts.push(IrInst {
        result: Some(format!("v{cid}")),
        ty: comp_ty,
        op: IrOp::CompositeConstruct { elements },
        fp_flags: None,
        provenance_id: None,
    });
}

fn resolve_value_ref(view: &SpirvModuleView, id: u32) -> ValueRef {
    match view.constants.get(&id) {
        Some(SpirvConst::Bool(b)) => ValueRef::ConstBool { value: *b },
        Some(SpirvConst::Int {
            value,
            width,
            signed,
            ..
        }) => ValueRef::ConstInt {
            value: *value,
            width: *width as u16,
            signed: *signed,
        },
        Some(SpirvConst::Float { bits, width, .. }) => ValueRef::ConstFloat {
            bits: *bits,
            width: *width as u16,
        },
        Some(SpirvConst::Null(ty_id)) => match view.types.get(ty_id) {
            Some(SpirvType::Vector { elem_id, count: 4 })
                if matches!(
                    view.types.get(elem_id),
                    Some(SpirvType::Int { width: 32, .. })
                ) =>
            {
                ValueRef::ssa(format!("v{id}"))
            }
            Some(SpirvType::Bool) => ValueRef::ConstBool { value: false },
            Some(SpirvType::Int { width, signed }) => ValueRef::ConstInt {
                value: 0,
                width: *width as u16,
                signed: *signed,
            },
            Some(SpirvType::Float { width }) => ValueRef::ConstFloat {
                bits: 0,
                width: *width as u16,
            },
            _ => ValueRef::Undef {
                ty: lower_type(view, *ty_id),
            },
        },
        _ => ValueRef::Ssa {
            id: format!("v{id}"),
        },
    }
}

fn constant_indices<'a>(
    indices: impl Iterator<Item = &'a ValueRef>,
) -> Result<Vec<u32>, SpirvError> {
    indices
        .map(value_ref_const_u32)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
            SpirvError::Parse(
                "dynamic aggregate member index cannot be represented in Core IR".into(),
            )
        })
}

fn value_ref_const_u32(v: &ValueRef) -> Option<u32> {
    match v {
        ValueRef::ConstInt { value, .. } => u32::try_from(*value).ok(),
        _ => None,
    }
}

fn extract_fp_flags(view: &SpirvModuleView, res_id: Option<u32>) -> Option<FpFlags> {
    let rid = res_id?;
    let deco = view.decorations.get(&rid)?;
    if !deco.no_contraction && !deco.relaxed_precision {
        return None;
    }
    Some(FpFlags {
        no_contraction: deco.no_contraction,
        relaxed_precision: deco.relaxed_precision,
        ..Default::default()
    })
}

fn push_synth(
    synth_id: &mut u32,
    defined_in_fn: &mut BTreeSet<u32>,
    ir_insts: &mut Vec<IrInst>,
    ty: Option<IrType>,
    op: IrOp,
    fp_flags: Option<FpFlags>,
    prov_id: &Option<String>,
) -> ValueRef {
    *synth_id += 1;
    let id = *synth_id;
    defined_in_fn.insert(id);
    ir_insts.push(IrInst {
        result: Some(format!("v{id}")),
        ty,
        op,
        fp_flags,
        provenance_id: prov_id.clone(),
    });
    ValueRef::ssa(format!("v{id}"))
}

#[allow(clippy::too_many_arguments)]
fn lower_bool_vec_reduce(
    rid: u32,
    vref: &ValueRef,
    len: u32,
    is_all: bool,
    synth_id: &mut u32,
    defined_in_fn: &mut BTreeSet<u32>,
    ir_insts: &mut Vec<IrInst>,
    prov_id: &Option<String>,
) {
    let mut lanes = Vec::with_capacity(len as usize);
    for i in 0..len {
        lanes.push(push_synth(
            synth_id,
            defined_in_fn,
            ir_insts,
            Some(IrType::Bool),
            IrOp::CompositeExtract {
                composite: vref.clone(),
                indices: vec![i],
            },
            None,
            prov_id,
        ));
    }
    let mut acc = lanes[0].clone();
    for (idx, lane) in lanes.iter().enumerate().skip(1) {
        let op = if is_all {
            IrOp::LogicalAnd {
                lhs: acc,
                rhs: lane.clone(),
            }
        } else {
            IrOp::LogicalOr {
                lhs: acc,
                rhs: lane.clone(),
            }
        };
        if idx + 1 == lanes.len() {
            defined_in_fn.insert(rid);
            ir_insts.push(IrInst {
                result: Some(format!("v{rid}")),
                ty: Some(IrType::Bool),
                op,
                fp_flags: None,
                provenance_id: prov_id.clone(),
            });
            return;
        }
        acc = push_synth(
            synth_id,
            defined_in_fn,
            ir_insts,
            Some(IrType::Bool),
            op,
            None,
            prov_id,
        );
    }
}

fn matrix_shape(view: &SpirvModuleView, ty_id: u32) -> Option<(u32, u32, u16)> {
    let SpirvType::Matrix { col_id, cols } = view.types.get(&ty_id)? else {
        return None;
    };
    let SpirvType::Vector { elem_id, count } = view.types.get(col_id)? else {
        return None;
    };
    let SpirvType::Float { width } = view.types.get(elem_id)? else {
        return None;
    };
    if *cols >= 2 && *cols <= 4 && *count >= 2 && *count <= 4 {
        Some((*cols, *count, *width as u16))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn try_lower_matrix_op<F>(
    view: &SpirvModuleView,
    inst: &rspirv::dr::Instruction,
    rid: u32,
    id_types: &BTreeMap<u32, u32>,
    val: &mut F,
    synth_id: &mut u32,
    defined_in_fn: &mut BTreeSet<u32>,
    ir_insts: &mut Vec<IrInst>,
    fp_flags: &Option<FpFlags>,
    prov_id: &Option<String>,
) -> bool
where
    F: FnMut(u32) -> ValueRef,
{
    let Some(lhs_id) = op_id(inst.operands.first()) else {
        return false;
    };
    let Some(rhs_id) = op_id(inst.operands.get(1)) else {
        return false;
    };
    let lhs_ref = val(lhs_id);
    let rhs_ref = val(rhs_id);
    match inst.class.opcode {
        Op::MatrixTimesVector => {
            let Some((cols, rows, w)) = id_types.get(&lhs_id).and_then(|&t| matrix_shape(view, t))
            else {
                return false;
            };
            let f_ty = IrType::Float { width: w };
            let mut v_lanes = Vec::with_capacity(cols as usize);
            for c in 0..cols {
                v_lanes.push(push_synth(
                    synth_id,
                    defined_in_fn,
                    ir_insts,
                    Some(f_ty.clone()),
                    IrOp::CompositeExtract {
                        composite: rhs_ref.clone(),
                        indices: vec![c],
                    },
                    fp_flags.clone(),
                    prov_id,
                ));
            }
            let mut out_rows = Vec::with_capacity(rows as usize);
            for r in 0..rows {
                let mut acc: Option<ValueRef> = None;
                for (c, v_c) in v_lanes.iter().enumerate() {
                    let m_cr = push_synth(
                        synth_id,
                        defined_in_fn,
                        ir_insts,
                        Some(f_ty.clone()),
                        IrOp::CompositeExtract {
                            composite: lhs_ref.clone(),
                            indices: vec![c as u32, r],
                        },
                        fp_flags.clone(),
                        prov_id,
                    );
                    let prod = push_synth(
                        synth_id,
                        defined_in_fn,
                        ir_insts,
                        Some(f_ty.clone()),
                        IrOp::FMul {
                            lhs: m_cr,
                            rhs: v_c.clone(),
                        },
                        fp_flags.clone(),
                        prov_id,
                    );
                    acc = Some(match acc {
                        None => prod,
                        Some(prev) => push_synth(
                            synth_id,
                            defined_in_fn,
                            ir_insts,
                            Some(f_ty.clone()),
                            IrOp::FAdd {
                                lhs: prev,
                                rhs: prod,
                            },
                            fp_flags.clone(),
                            prov_id,
                        ),
                    });
                }
                if let Some(sum_r) = acc {
                    out_rows.push(sum_r);
                }
            }
            defined_in_fn.insert(rid);
            ir_insts.push(IrInst {
                result: Some(format!("v{rid}")),
                ty: Some(IrType::Vector {
                    elem: Box::new(f_ty),
                    len: rows,
                }),
                op: IrOp::CompositeConstruct { elements: out_rows },
                fp_flags: fp_flags.clone(),
                provenance_id: prov_id.clone(),
            });
            true
        }
        Op::VectorTimesMatrix => {
            let Some((cols, rows, w)) = id_types.get(&rhs_id).and_then(|&t| matrix_shape(view, t))
            else {
                return false;
            };
            let f_ty = IrType::Float { width: w };
            let mut v_lanes = Vec::with_capacity(rows as usize);
            for r in 0..rows {
                v_lanes.push(push_synth(
                    synth_id,
                    defined_in_fn,
                    ir_insts,
                    Some(f_ty.clone()),
                    IrOp::CompositeExtract {
                        composite: lhs_ref.clone(),
                        indices: vec![r],
                    },
                    fp_flags.clone(),
                    prov_id,
                ));
            }
            let mut out_cols = Vec::with_capacity(cols as usize);
            for c in 0..cols {
                let mut acc: Option<ValueRef> = None;
                for (r, v_r) in v_lanes.iter().enumerate() {
                    let m_cr = push_synth(
                        synth_id,
                        defined_in_fn,
                        ir_insts,
                        Some(f_ty.clone()),
                        IrOp::CompositeExtract {
                            composite: rhs_ref.clone(),
                            indices: vec![c, r as u32],
                        },
                        fp_flags.clone(),
                        prov_id,
                    );
                    let prod = push_synth(
                        synth_id,
                        defined_in_fn,
                        ir_insts,
                        Some(f_ty.clone()),
                        IrOp::FMul {
                            lhs: v_r.clone(),
                            rhs: m_cr,
                        },
                        fp_flags.clone(),
                        prov_id,
                    );
                    acc = Some(match acc {
                        None => prod,
                        Some(prev) => push_synth(
                            synth_id,
                            defined_in_fn,
                            ir_insts,
                            Some(f_ty.clone()),
                            IrOp::FAdd {
                                lhs: prev,
                                rhs: prod,
                            },
                            fp_flags.clone(),
                            prov_id,
                        ),
                    });
                }
                if let Some(dot_c) = acc {
                    out_cols.push(dot_c);
                }
            }
            defined_in_fn.insert(rid);
            ir_insts.push(IrInst {
                result: Some(format!("v{rid}")),
                ty: Some(IrType::Vector {
                    elem: Box::new(f_ty),
                    len: cols,
                }),
                op: IrOp::CompositeConstruct { elements: out_cols },
                fp_flags: fp_flags.clone(),
                provenance_id: prov_id.clone(),
            });
            true
        }
        Op::MatrixTimesScalar => {
            let Some((cols, rows, w)) = id_types.get(&lhs_id).and_then(|&t| matrix_shape(view, t))
            else {
                return false;
            };
            let f_ty = IrType::Float { width: w };
            let col_ty = IrType::Vector {
                elem: Box::new(f_ty.clone()),
                len: rows,
            };
            let mut out_cols = Vec::with_capacity(cols as usize);
            for c in 0..cols {
                let mut elems = Vec::with_capacity(rows as usize);
                for r in 0..rows {
                    let m_cr = push_synth(
                        synth_id,
                        defined_in_fn,
                        ir_insts,
                        Some(f_ty.clone()),
                        IrOp::CompositeExtract {
                            composite: lhs_ref.clone(),
                            indices: vec![c, r],
                        },
                        fp_flags.clone(),
                        prov_id,
                    );
                    elems.push(push_synth(
                        synth_id,
                        defined_in_fn,
                        ir_insts,
                        Some(f_ty.clone()),
                        IrOp::FMul {
                            lhs: m_cr,
                            rhs: rhs_ref.clone(),
                        },
                        fp_flags.clone(),
                        prov_id,
                    ));
                }
                out_cols.push(push_synth(
                    synth_id,
                    defined_in_fn,
                    ir_insts,
                    Some(col_ty.clone()),
                    IrOp::CompositeConstruct { elements: elems },
                    fp_flags.clone(),
                    prov_id,
                ));
            }
            defined_in_fn.insert(rid);
            ir_insts.push(IrInst {
                result: Some(format!("v{rid}")),
                ty: Some(IrType::Array {
                    elem: Box::new(col_ty),
                    len: Some(u64::from(cols)),
                    stride: None,
                }),
                op: IrOp::CompositeConstruct { elements: out_cols },
                fp_flags: fp_flags.clone(),
                provenance_id: prov_id.clone(),
            });
            true
        }
        Op::MatrixTimesMatrix => {
            let Some((lhs_cols, lhs_rows, w)) =
                id_types.get(&lhs_id).and_then(|&t| matrix_shape(view, t))
            else {
                return false;
            };
            let Some((rhs_cols, rhs_rows, rw)) =
                id_types.get(&rhs_id).and_then(|&t| matrix_shape(view, t))
            else {
                return false;
            };
            if lhs_cols != rhs_rows || w != rw {
                return false;
            }
            let f_ty = IrType::Float { width: w };
            let col_ty = IrType::Vector {
                elem: Box::new(f_ty.clone()),
                len: lhs_rows,
            };
            let mut out_cols = Vec::with_capacity(rhs_cols as usize);
            for j in 0..rhs_cols {
                let mut col_elems = Vec::with_capacity(lhs_rows as usize);
                for i in 0..lhs_rows {
                    let mut acc: Option<ValueRef> = None;
                    for k in 0..lhs_cols {
                        let a_ik = push_synth(
                            synth_id,
                            defined_in_fn,
                            ir_insts,
                            Some(f_ty.clone()),
                            IrOp::CompositeExtract {
                                composite: lhs_ref.clone(),
                                indices: vec![k, i],
                            },
                            fp_flags.clone(),
                            prov_id,
                        );
                        let b_kj = push_synth(
                            synth_id,
                            defined_in_fn,
                            ir_insts,
                            Some(f_ty.clone()),
                            IrOp::CompositeExtract {
                                composite: rhs_ref.clone(),
                                indices: vec![j, k],
                            },
                            fp_flags.clone(),
                            prov_id,
                        );
                        let prod = push_synth(
                            synth_id,
                            defined_in_fn,
                            ir_insts,
                            Some(f_ty.clone()),
                            IrOp::FMul {
                                lhs: a_ik,
                                rhs: b_kj,
                            },
                            fp_flags.clone(),
                            prov_id,
                        );
                        acc = Some(match acc {
                            None => prod,
                            Some(prev) => push_synth(
                                synth_id,
                                defined_in_fn,
                                ir_insts,
                                Some(f_ty.clone()),
                                IrOp::FAdd {
                                    lhs: prev,
                                    rhs: prod,
                                },
                                fp_flags.clone(),
                                prov_id,
                            ),
                        });
                    }
                    if let Some(cell) = acc {
                        col_elems.push(cell);
                    }
                }
                out_cols.push(push_synth(
                    synth_id,
                    defined_in_fn,
                    ir_insts,
                    Some(col_ty.clone()),
                    IrOp::CompositeConstruct {
                        elements: col_elems,
                    },
                    fp_flags.clone(),
                    prov_id,
                ));
            }
            defined_in_fn.insert(rid);
            ir_insts.push(IrInst {
                result: Some(format!("v{rid}")),
                ty: Some(IrType::Array {
                    elem: Box::new(col_ty),
                    len: Some(u64::from(rhs_cols)),
                    stride: None,
                }),
                op: IrOp::CompositeConstruct { elements: out_cols },
                fp_flags: fp_flags.clone(),
                provenance_id: prov_id.clone(),
            });
            true
        }
        _ => false,
    }
}

fn classify_resource_kind(
    view: &SpirvModuleView,
    sc: StorageClass,
    pointee_id: u32,
) -> ResourceKind {
    match sc {
        StorageClass::Uniform => {
            if view
                .decorations
                .get(&pointee_id)
                .is_some_and(|d| d.is_buffer_block)
            {
                ResourceKind::StorageBuffer
            } else {
                ResourceKind::UniformBuffer
            }
        }
        StorageClass::StorageBuffer => ResourceKind::StorageBuffer,
        StorageClass::PushConstant => ResourceKind::PushConstant,
        StorageClass::Input => ResourceKind::InputSignature,
        StorageClass::Output => ResourceKind::OutputSignature,
        StorageClass::UniformConstant => match view.types.get(&pointee_id) {
            Some(SpirvType::StorageImage { .. }) => ResourceKind::StorageImage,
            Some(SpirvType::Sampler) => ResourceKind::Sampler,
            Some(SpirvType::Image) | Some(SpirvType::SampledImage { .. }) => {
                ResourceKind::SampledImage
            }
            _ => ResourceKind::Other,
        },
        _ => ResourceKind::Other,
    }
}

fn check_missing_layout(view: &SpirvModuleView, sc: StorageClass, pointee_id: u32) -> Vec<String> {
    let mut missing = Vec::new();
    if !matches!(
        sc,
        StorageClass::Uniform | StorageClass::StorageBuffer | StorageClass::PushConstant
    ) {
        return missing;
    }
    if let Some(SpirvType::Struct { member_ids }) = view.types.get(&pointee_id) {
        let d = view.decorations.get(&pointee_id);
        if !d.is_some_and(|x| x.is_block || x.is_buffer_block) {
            missing.push("Block/BufferBlock".to_string());
        }
        for (idx, mid) in member_ids.iter().enumerate() {
            let md = view.member_decorations.get(&(pointee_id, idx as u32));
            if md.and_then(|x| x.offset).is_none() {
                missing.push(format!("Member[{idx}].Offset"));
            }
            if matches!(
                view.types.get(mid),
                Some(SpirvType::Array { .. } | SpirvType::RuntimeArray { .. })
            ) && view
                .decorations
                .get(mid)
                .and_then(|x| x.array_stride)
                .is_none()
            {
                missing.push(format!("Member[{idx}].ArrayStride"));
            }
        }
    }
    missing
}

// The storage image type itself fixes the format. Preserve it on the opaque
// resource type without changing the serialized Core SSA schema.
fn storage_image_format(f: rspirv::spirv::ImageFormat) -> &'static str {
    use rspirv::spirv::ImageFormat::*;
    match f {
        Rgba32f => "RGBA32_FLOAT",
        Rgba16f => "RGBA16_FLOAT",
        R32f => "R32_FLOAT",
        Rgba8 => "RGBA8_UNORM",
        Rgba8Snorm => "RGBA8_SNORM",
        Rg32f => "RG32_FLOAT",
        Rg16f => "RG16_FLOAT",
        R11fG11fB10f => "R11G11B10_FLOAT",
        R16f => "R16_FLOAT",
        Rgba16 => "RGBA16_UNORM",
        Rgb10A2 => "RGB10A2_UNORM",
        Rg16 => "RG16_UNORM",
        Rg8 => "RG8_UNORM",
        R16 => "R16_UNORM",
        R8 => "R8_UNORM",
        Rgba32i => "RGBA32_SINT",
        Rgba16i => "RGBA16_SINT",
        Rgba8i => "RGBA8_SINT",
        R32i => "R32_SINT",
        Rg32i => "RG32_SINT",
        R16i => "R16_SINT",
        Rgba32ui => "RGBA32_UINT",
        Rgba16ui => "RGBA16_UINT",
        Rgba8ui => "RGBA8_UINT",
        R32ui => "R32_UINT",
        Rgb10a2ui => "RGB10A2_UINT",
        Rg32ui => "RG32_UINT",
        R16ui => "R16_UINT",
        _ => "UnknownStorageImage",
    }
}

fn lower_type(view: &SpirvModuleView, ty_id: u32) -> IrType {
    let mut visiting = Vec::new();
    lower_type_inner(view, ty_id, &mut visiting)
}

fn lower_type_inner(view: &SpirvModuleView, ty_id: u32, visiting: &mut Vec<u32>) -> IrType {
    const MAX_TYPE_DEPTH: usize = 64;
    if visiting.len() >= MAX_TYPE_DEPTH || visiting.contains(&ty_id) {
        return IrType::Opaque {
            name: format!("spv_recursive_ty_{ty_id}"),
        };
    }
    visiting.push(ty_id);
    let lowered = match view.types.get(&ty_id) {
        Some(SpirvType::Void) => IrType::Void,
        Some(SpirvType::Bool) => IrType::Bool,
        Some(SpirvType::Int { width, signed }) => IrType::Int {
            width: *width as u16,
            signed: *signed,
        },
        Some(SpirvType::Float { width }) => IrType::Float {
            width: *width as u16,
        },
        Some(SpirvType::Vector { elem_id, count }) => IrType::Vector {
            elem: Box::new(lower_type_inner(view, *elem_id, visiting)),
            len: *count,
        },
        Some(SpirvType::Matrix { col_id, cols }) => IrType::Array {
            elem: Box::new(lower_type_inner(view, *col_id, visiting)),
            len: Some(u64::from(*cols)),
            stride: None,
        },
        Some(SpirvType::Array {
            elem_id,
            len_const_id,
        }) => IrType::Array {
            elem: Box::new(lower_type_inner(view, *elem_id, visiting)),
            len: view.fixed_array_length(*len_const_id),
            stride: view.decorations.get(&ty_id).and_then(|d| d.array_stride),
        },
        Some(SpirvType::RuntimeArray { elem_id }) => IrType::Array {
            elem: Box::new(lower_type_inner(view, *elem_id, visiting)),
            len: None,
            stride: view.decorations.get(&ty_id).and_then(|d| d.array_stride),
        },
        Some(SpirvType::Struct { member_ids }) => IrType::Struct {
            name: view.names.get(&ty_id).cloned(),
            fields: member_ids
                .iter()
                .map(|m| lower_type_inner(view, *m, visiting))
                .collect(),
        },
        Some(SpirvType::Pointer {
            storage_class,
            pointee_id,
        }) => IrType::Pointer {
            storage_class: format!("{storage_class:?}"),
            pointee: Box::new(lower_type_inner(view, *pointee_id, visiting)),
        },
        Some(SpirvType::StorageImage { format }) => IrType::Opaque {
            name: storage_image_format(*format).into(),
        },
        Some(SpirvType::Image) => IrType::Opaque {
            name: "Image".into(),
        },
        Some(SpirvType::Sampler) => IrType::Opaque {
            name: "Sampler".into(),
        },
        Some(SpirvType::SampledImage { .. }) => IrType::Opaque {
            name: "SampledImage".into(),
        },
        _ => IrType::Opaque {
            name: format!("spv_ty_{ty_id}"),
        },
    };
    visiting.pop();
    lowered
}

fn sanitize_ref(v: &mut ValueRef, defined: &BTreeSet<u32>) {
    if let ValueRef::Ssa { id } = v {
        if let Some(num_str) = id.strip_prefix('v') {
            if let Ok(num) = num_str.parse::<u32>() {
                if !defined.contains(&num) {
                    *v = ValueRef::Undef {
                        ty: IrType::Int {
                            width: 32,
                            signed: false,
                        },
                    };
                }
            }
        }
    }
}

fn sanitize_block_ssa_refs(blocks: &mut [IrBlock], defined: &BTreeSet<u32>) {
    for blk in blocks {
        blk.visit_operands_mut(|v| sanitize_ref(v, defined));
    }
}

#[cfg(test)]
mod fmod_tests {
    use super::*;
    use rspirv::{
        binary::Assemble,
        dr::Builder,
        spirv::{
            AddressingModel, Capability, ExecutionMode, ExecutionModel, FunctionControl,
            MemoryModel,
        },
    };

    #[test]
    fn vector_mod_and_rem_lower_to_distinct_typed_operations() {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let f = b.type_float(32, None);
        let pair = b.type_vector(f, 2);
        let x = b.constant_bit32(f, (-1f32).to_bits());
        let y = b.constant_bit32(f, 3f32.to_bits());
        let a = b.constant_composite(pair, [x, y]);
        let z = b.constant_composite(pair, [y, x]);
        let void = b.type_void();
        let sig = b.type_function(void, []);
        let entry = b
            .begin_function(void, None, FunctionControl::NONE, sig)
            .unwrap();
        b.begin_block(None).unwrap();
        let t = b.f_rem(pair, None, a, z).unwrap();
        b.f_mod(pair, None, t, z).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(ExecutionModel::GLCompute, entry, "main", []);
        b.execution_mode(entry, ExecutionMode::LocalSize, [1, 1, 1]);
        let bytes: Vec<_> = b
            .module()
            .assemble()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let view = SpirvModuleView::from_bytes(&bytes).unwrap();
        let ir = lower_spirv_to_core_ir(
            &view,
            &SourceMapResolver::empty(view.sha256.clone()),
            &SpirvLowerOptions {
                unit_id: "vector".into(),
                entry_name: None,
                fp_mode_override: None,
            },
        )
        .unwrap();
        let ops = &ir.entry_function().unwrap().blocks[0].instructions;
        let rem = ops
            .iter()
            .find(|i| matches!(i.op, IrOp::FRem { .. }))
            .unwrap();
        let m = ops
            .iter()
            .find(|i| matches!(i.op, IrOp::FMod { .. }))
            .unwrap();
        assert_eq!(m.ty, rem.ty);
        assert!(matches!(m.ty, Some(IrType::Vector { len: 2, .. })));
        assert_eq!(m.op.referenced_ssa_ids()[0], rem.result.as_deref().unwrap());
    }
}
