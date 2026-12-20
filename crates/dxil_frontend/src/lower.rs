use crate::bitcode::{DxilFunction, DxilModule, DxilOp, LlvmConst, LlvmType, LlvmValue};
use crate::error::DxilError;
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::*;

const DXIL_FRONTEND_VERSION: &str = env!("CARGO_PKG_VERSION");

pub struct DxilLowerOptions {
    pub unit_id: String,
    pub min_precision_as_fp16: bool,
    pub fp_mode: FpModeKind,
}

impl Default for DxilLowerOptions {
    fn default() -> Self {
        Self {
            unit_id: "dxil_unit".to_string(),
            min_precision_as_fp16: false,
            fp_mode: FpModeKind::StrictIeee,
        }
    }
}

mod cfg;
use cfg::{finalize_dxil_cfg_and_ssa, materialize_opaque_values};
mod pointer;
use pointer::{flat_layout, Allocation, PtrOrigin};

impl DxilModule {
    /// Use the same layout restrictions as Core SSA lowering.
    pub fn shared_memory_bytes(&self) -> Option<u64> {
        let mut total = 0u64;
        for v in &self.global_values {
            if let LlvmValue::Global { ty, .. } = v {
                if let LlvmType::Pointer(elem, 3) = self.types.get(*ty)? {
                    let (scalar, count) = flat_layout(&self.types, *elem)?;
                    let size = lower_llvm_type(&self.types, scalar).byte_size()?;
                    total = total.checked_add(size.checked_mul(u64::from(count))?)?;
                }
            }
        }
        Some(total)
    }
}

/// Lower a parsed `DxilModule` to validated `core_ssa_ir.v1`.
pub fn lower_dxil_to_core_ir(
    dxil: &DxilModule,
    opts: &DxilLowerOptions,
) -> Result<CoreSsaIr, DxilError> {
    crate::bitcode::validate_types(&dxil.types)?;
    let mut resources = Vec::new();
    let mut res_id_by_key: BTreeMap<(String, u32), String> = BTreeMap::new();
    for r in &dxil.resources {
        let id = r.static_resource_id();
        let kind = match (r.resource_class.as_str(), r.shape_kind) {
            ("CBV", _) => ResourceKind::UniformBuffer,
            ("SRV", 11) => ResourceKind::RawBufferSrv,
            ("SRV", 12) => ResourceKind::StructuredBufferSrv,
            ("SRV", _) => ResourceKind::SampledImage,
            ("UAV", 11) => ResourceKind::RawBufferUav,
            ("UAV", 12) => ResourceKind::StructuredBufferUav,
            ("UAV", _) => ResourceKind::StorageBuffer,
            ("Sampler", _) => ResourceKind::Sampler,
            _ => ResourceKind::Other,
        };
        res_id_by_key.insert((r.resource_class.clone(), r.local_id), id.clone());
        resources.push(ResourceDecl {
            reflected_name: (!r.name.is_empty()).then(|| r.name.clone()),
            id,
            name: if r.name.is_empty() {
                format!("{}{}", r.resource_class, r.lower_bound)
            } else {
                r.name.clone()
            },
            kind,
            set_or_space: r.space,
            binding_or_slot: r.lower_bound,
            ty: IrType::Float { width: 32 },
            byte_size: None,
            element_count: None,
            stride_bytes: r.structured_stride,
            readable: true,
            writable: r.resource_class == "UAV",
            missing_layout_decorations: vec![],
            provenance_id: None,
        });
    }

    // Collect groupshared (addrspace(3)) globals into CoreSsaIr::shared_memory.
    let mut shared_memory = Vec::new();
    let mut global_ptrs: BTreeMap<usize, PtrOrigin> = BTreeMap::new();
    for (gid, gv) in dxil.global_values.iter().enumerate() {
        if let Some(table) = PtrOrigin::constant_array(dxil, gv) {
            global_ptrs.insert(gid, table);
        }
        if let LlvmValue::Global { name, ty, .. } = gv {
            if let Some(LlvmType::Pointer(elem_ty, 3)) = dxil.types.get(*ty) {
                let layout = flat_layout(&dxil.types, *elem_ty);
                let sid = format!("dx_shared_{gid}");
                let elem = layout.map_or(*elem_ty, |(scalar, _)| scalar);
                let elem_type = lower_llvm_type(&dxil.types, elem);
                let element_count = layout.map(|(_, count)| u64::from(count));
                let byte_size = element_count.and_then(|n| elem_type.byte_size()?.checked_mul(n));
                shared_memory.push(SharedMemoryDecl {
                    id: sid.clone(),
                    name: name.clone(),
                    elem_type,
                    element_count,
                    byte_size,
                    alignment: None,
                    provenance_id: None,
                });
                if let Some((scalar, _)) = layout {
                    global_ptrs.insert(
                        gid,
                        PtrOrigin::new(Allocation::Shared(sid), *elem_ty, scalar),
                    );
                }
            }
        }
    }

    let mut prov_table = Vec::new();
    let mut prov_seen = BTreeSet::new();
    let mut functions = Vec::new();

    for func in dxil.functions.values() {
        let ir_fn = lower_dxil_function(
            dxil,
            func,
            &res_id_by_key,
            &global_ptrs,
            &mut resources,
            &mut prov_table,
            &mut prov_seen,
        )?;
        functions.push(ir_fn);
    }

    let ir = CoreSsaIr {
        frontier: dxil.frontier.clone(),
        schema_version: CORE_SSA_IR_SCHEMA_VERSION.to_string(),
        producer: ProducerInfo {
            name: "sv_dxil_frontend".to_string(),
            version: DXIL_FRONTEND_VERSION.to_string(),
            frontend_sha256: sha256_hex(
                format!("sv_dxil_frontend:{DXIL_FRONTEND_VERSION}").as_bytes(),
            ),
            artifact_sha256: dxil.container.container_sha256.clone(),
        },
        unit_id: opts.unit_id.clone(),
        execution_model: ExecutionModel {
            stage: dxil.shader_stage,
            entry_point: dxil.entry_name.clone(),
            local_size: dxil.numthreads,
            wave_size: None,
            fp_model: FpModel {
                denorm_pins: Default::default(),
                mode: opts.fp_mode,
                fp16_denorm: "preserve".to_string(),
                fp32_denorm: "preserve".to_string(),
                allow_contraction: false,
                min_precision_as_fp16: opts.min_precision_as_fp16,
                native_fp16: dxil.container.native_fp16,
            },
        },
        resources,
        shared_memory,
        provenance_table: prov_table,
        functions,
    };
    validate_core_ir(&ir)?;
    Ok(ir)
}

fn emit_synth_inst(
    ir_insts: &mut Vec<IrInst>,
    synth_counter: &mut usize,
    ty: IrType,
    op: IrOp,
    prov_id: &Option<String>,
) -> ValueRef {
    let id = format!("v_dx_{}", *synth_counter);
    *synth_counter = synth_counter.saturating_add(1);
    ir_insts.push(IrInst {
        result: Some(id.clone()),
        ty: Some(ty),
        op,
        fp_flags: None,
        provenance_id: prov_id.clone(),
    });
    ValueRef::Ssa { id }
}

fn emit_synth_binop(
    ir_insts: &mut Vec<IrInst>,
    synth_counter: &mut usize,
    op: IrOp,
    prov_id: &Option<String>,
) -> ValueRef {
    emit_synth_inst(
        ir_insts,
        synth_counter,
        IrType::Int {
            width: 32,
            signed: false,
        },
        op,
        prov_id,
    )
}

fn is_pointer_llvm_type(types: &[LlvmType], ty: usize) -> bool {
    matches!(types.get(ty), Some(LlvmType::Pointer(_, _)))
}

fn lower_dxil_function(
    dxil: &DxilModule,
    func: &DxilFunction,
    res_id_by_key: &BTreeMap<(String, u32), String>,
    global_ptrs: &BTreeMap<usize, PtrOrigin>,
    resources: &mut Vec<ResourceDecl>,
    prov_table: &mut Vec<ProvenanceEntry>,
    prov_seen: &mut BTreeSet<String>,
) -> Result<IrFunction, DxilError> {
    let mut handle_to_res: BTreeMap<usize, String> = BTreeMap::new();
    let mut ptr_map: BTreeMap<usize, PtrOrigin> = global_ptrs.clone();
    let mut synth_counter = 0;

    // Seed pointer provenance through module/function constant expressions (CeCast / CeGep).
    loop {
        let mut changed = false;
        for (vid, lv) in func.local_values.iter().enumerate() {
            if ptr_map.contains_key(&vid) {
                continue;
            }
            if let LlvmValue::Constant { val, .. } = lv {
                match val {
                    LlvmConst::CeCast { opcode: 11, src } => {
                        if let Some(orig) = ptr_map.get(src).and_then(|p| p.cast(dxil, lv.ty())) {
                            ptr_map.insert(vid, orig);
                            changed = true;
                        }
                    }
                    LlvmConst::CeGep { ptr, indices } => {
                        if let Some(origin) =
                            ptr_map.get(ptr).and_then(|p| p.step(dxil, func, indices))
                        {
                            ptr_map.insert(vid, origin);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    let params: Vec<IrParam> = func
        .param_tys
        .iter()
        .enumerate()
        .map(|(i, &ty)| {
            let vid = dxil
                .global_values
                .len()
                .checked_add(i)
                .ok_or_else(|| DxilError::Bitcode("parameter ID overflow".into()))?;
            let id = format!("v{vid}");

            Ok(IrParam {
                id,
                name: format!("arg{i}"),
                ty: lower_llvm_type(&dxil.types, ty),
            })
        })
        .collect::<Result<_, DxilError>>()?;

    // Pre-scan createHandle / createHandleFromBinding / annotateHandle & allocas.
    for blk in &func.blocks {
        for inst in &blk.instructions {
            match &inst.op {
                DxilOp::Call {
                    dx_op_id: Some(op @ (57 | 217)),
                    args,
                    ..
                } => {
                    if let (Some(vid), Some(resource)) =
                        (inst.val_id, dxil.resource_for_handle(func, *op, args))
                    {
                        let ix = if *op == 57 { 3 } else { 2 };
                        if resource.range_size == 1
                            && const_int(func, args.get(ix).copied())
                                == Some(i64::from(resource.lower_bound))
                        {
                            if let Some(id) = res_id_by_key
                                .get(&(resource.resource_class.clone(), resource.local_id))
                            {
                                handle_to_res.insert(vid, id.clone());
                            }
                        }
                    }
                }
                DxilOp::Alloca { elem_ty } => {
                    if let Some(vid) = inst.val_id {
                        let Some((scalar, count)) = flat_layout(&dxil.types, *elem_ty) else {
                            continue;
                        };
                        let sid = format!("dx_alloca_{}_{vid}", func.fn_val_id);
                        resources.push(ResourceDecl {
                            reflected_name: None,
                            id: sid.clone(),
                            name: sid.clone(),
                            kind: ResourceKind::Other,
                            set_or_space: 99,
                            binding_or_slot: vid as u32,
                            ty: lower_llvm_type(&dxil.types, *elem_ty),
                            byte_size: lower_llvm_type(&dxil.types, scalar)
                                .byte_size()
                                .and_then(|s| s.checked_mul(count.into())),
                            element_count: Some(count.into()),
                            stride_bytes: None,
                            readable: true,
                            writable: true,
                            missing_layout_decorations: vec![],
                            provenance_id: None,
                        });
                        ptr_map.insert(
                            vid,
                            PtrOrigin::new(Allocation::Local(sid), *elem_ty, scalar),
                        );
                    }
                }
                _ => {}
            }
        }
    }

    let kinds: BTreeMap<_, _> = dxil
        .resources
        .iter()
        .filter_map(|r| {
            res_id_by_key
                .get(&(r.resource_class.clone(), r.local_id))
                .map(|id| (id.as_str(), r.resource_kind()))
        })
        .collect();
    let heap_handles = func.heap_handles(&dxil.types);

    // Propagate handle_to_res through Phi / Select / annotateHandle if uniform.
    loop {
        let mut changed = false;
        for blk in &func.blocks {
            for inst in &blk.instructions {
                let Some(vid) = inst.val_id else { continue };
                if handle_to_res.contains_key(&vid) {
                    continue;
                }
                match &inst.op {
                    DxilOp::Call {
                        dx_op_id: Some(216),
                        args,
                        ..
                    } => {
                        if let Some(res_id) = args
                            .get(1)
                            .and_then(|h| handle_to_res.get(h))
                            .filter(|id| {
                                kinds.get(id.as_str()).copied() == func.annotation_kind(args)
                            })
                            .cloned()
                        {
                            handle_to_res.insert(vid, res_id);
                            changed = true;
                        }
                    }
                    DxilOp::Select {
                        true_val,
                        false_val,
                        ..
                    } => {
                        let a = handle_to_res.get(true_val);
                        let b = handle_to_res.get(false_val);
                        if let (Some(ra), Some(rb)) = (a, b) {
                            if ra == rb {
                                handle_to_res.insert(vid, ra.clone());
                                changed = true;
                            }
                        }
                    }
                    DxilOp::Phi { incomings, .. } => {
                        let mut uniq: Option<&String> = None;
                        let mut consistent = !incomings.is_empty();
                        for &(v, _) in incomings {
                            if let Some(r) = handle_to_res.get(&v) {
                                if let Some(u) = uniq {
                                    if u != r {
                                        consistent = false;
                                        break;
                                    }
                                } else {
                                    uniq = Some(r);
                                }
                            } else if v != vid {
                                consistent = false;
                                break;
                            }
                        }
                        if consistent {
                            if let Some(r) = uniq.cloned() {
                                handle_to_res.insert(vid, r);
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    let lifetime = pointer::local_lifetime(&dxil.types, func, &ptr_map, resources);
    let mut ir_blocks = Vec::new();
    for blk in &func.blocks {
        let mut phis = Vec::new();
        let mut ir_insts = Vec::new();
        let mut terminator = IrTerminator::Return { value: None };

        for (ii, inst) in blk.instructions.iter().enumerate() {
            let prov_id = inst.debug_loc.map(|(line, col)| {
                let pid = format!("dx_loc_{}_{}_{ii}", func.name, blk.index);
                if prov_seen.insert(pid.clone()) {
                    prov_table.push(ProvenanceEntry {
                        id: pid.clone(),
                        file: format!("{}.dxil", func.name),
                        line,
                        col,
                        role: "primary".to_string(),
                        backend_kind: "dxil".to_string(),
                        backend_inst_ref: format!("{}:bb{}:{}", func.name, blk.index, ii),
                        artifact_sha256: dxil.container.container_sha256.clone(),
                        ..Default::default()
                    });
                }
                pid
            });

            match &inst.op {
                DxilOp::Phi { ty, incomings } => {
                    if let Some(vid) = inst.val_id {
                        // Pointer-typed phis only propagate provenance when every incoming arm
                        // unanimously resolves to the exact same Alloca or Shared location;
                        // diverging pointer phis stay untracked (fail-closed Opaque on load/store).
                        if is_pointer_llvm_type(&dxil.types, *ty) {
                            let mut unanimous: Option<PtrOrigin> = None;
                            let mut ok = !incomings.is_empty();
                            for &(v, _) in incomings {
                                if v == vid {
                                    continue;
                                }
                                let Some(cand) = ptr_map.get(&v) else {
                                    ok = false;
                                    break;
                                };
                                if unanimous.as_ref().is_some_and(|p| p != cand) {
                                    ok = false;
                                    break;
                                }
                                unanimous = Some(cand.clone());
                            }
                            if ok {
                                if let Some(u) = unanimous {
                                    ptr_map.insert(vid, u);
                                }
                            }
                            continue;
                        }
                        let id = format!("v{vid}");
                        phis.push(PhiNode {
                            result: id,
                            ty: lower_llvm_type(&dxil.types, *ty),
                            incomings: incomings
                                .iter()
                                .map(|&(v, pbb)| PhiIncoming {
                                    block: format!("bb{pbb}"),
                                    value: dx_val_ref(dxil, func, v),
                                })
                                .collect(),
                            provenance_id: prov_id,
                        });
                    }
                }
                DxilOp::Ret { val } => {
                    terminator = IrTerminator::Return {
                        value: val.map(|v| dx_val_ref(dxil, func, v)),
                    };
                }
                DxilOp::Br { target_bb } => {
                    terminator = IrTerminator::Branch {
                        target: format!("bb{target_bb}"),
                    };
                }
                DxilOp::CondBr {
                    cond,
                    true_bb,
                    false_bb,
                } => {
                    terminator = IrTerminator::CondBranch {
                        cond: dx_val_ref(dxil, func, *cond),
                        true_target: format!("bb{true_bb}"),
                        false_target: format!("bb{false_bb}"),
                    };
                }
                DxilOp::Switch {
                    cond,
                    default_bb,
                    cases,
                } => {
                    terminator = IrTerminator::Switch {
                        selector: dx_val_ref(dxil, func, *cond),
                        default_target: format!("bb{default_bb}"),
                        cases: cases.iter().map(|&(c, t)| (c, format!("bb{t}"))).collect(),
                    };
                }
                DxilOp::Unreachable => {
                    terminator = IrTerminator::Unreachable;
                }
                DxilOp::Alloca { .. } => {}
                DxilOp::Gep { ptr, indices } => {
                    if let (Some(vid), Some(base)) = (inst.val_id, ptr_map.get(ptr).cloned()) {
                        if let Some(derived) = base.step(dxil, func, indices) {
                            ptr_map.insert(vid, derived);
                        }
                    }
                }
                DxilOp::BinOp {
                    opcode,
                    is_fp,
                    lhs,
                    rhs,
                    ..
                } => {
                    let l = dx_val_ref(dxil, func, *lhs);
                    let r = dx_val_ref(dxil, func, *rhs);
                    let predicate =
                        matches!(dxil.types.get(inst.result_ty), Some(LlvmType::Int(1)));
                    let op = match (*is_fp, *opcode) {
                        (false, 10) if predicate => IrOp::LogicalAnd { lhs: l, rhs: r },
                        (false, 11) if predicate => IrOp::LogicalOr { lhs: l, rhs: r },
                        (false, 12) if predicate => IrOp::ICmp {
                            pred: CmpPred::Ne,
                            lhs: l,
                            rhs: r,
                        },
                        (true, 0) => IrOp::FAdd { lhs: l, rhs: r },
                        (true, 1) => IrOp::FSub { lhs: l, rhs: r },
                        (true, 2) => IrOp::FMul { lhs: l, rhs: r },
                        (true, 4) => IrOp::FDiv { lhs: l, rhs: r },
                        (true, 6) => IrOp::FRem { lhs: l, rhs: r },
                        (false, 0) => IrOp::IAdd { lhs: l, rhs: r },
                        (false, 1) => IrOp::ISub { lhs: l, rhs: r },
                        (false, 2) => IrOp::IMul { lhs: l, rhs: r },
                        (false, 3) => IrOp::UDiv { lhs: l, rhs: r },
                        (false, 4) => IrOp::SDiv { lhs: l, rhs: r },
                        (false, 5) => IrOp::UMod { lhs: l, rhs: r },
                        (false, 6) => IrOp::SRem { lhs: l, rhs: r },
                        (false, 7) => IrOp::Shl { lhs: l, rhs: r },
                        (false, 8) => IrOp::LShr { lhs: l, rhs: r },
                        (false, 9) => IrOp::AShr { lhs: l, rhs: r },
                        (false, 10) => IrOp::BitAnd { lhs: l, rhs: r },
                        (false, 11) => IrOp::BitOr { lhs: l, rhs: r },
                        (false, 12) => IrOp::BitXor { lhs: l, rhs: r },
                        _ => IrOp::Opaque {
                            op_name: format!("dxil.binop.{opcode}"),
                            reason: "unmodeled_binop".into(),
                            operands: vec![l, r],
                            has_side_effects: false,
                        },
                    };
                    if let Some(vid) = inst.val_id {
                        let id = format!("v{vid}");

                        ir_insts.push(IrInst {
                            result: Some(id),
                            ty: Some(lower_llvm_type(&dxil.types, inst.result_ty)),
                            op,
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                    }
                }
                DxilOp::Cast {
                    cast_op,
                    src,
                    dst_ty,
                } => {
                    if *cast_op == 11 && is_pointer_llvm_type(&dxil.types, *dst_ty) {
                        if let (Some(vid), Some(orig)) = (
                            inst.val_id,
                            ptr_map.get(src).and_then(|p| p.cast(dxil, *dst_ty)),
                        ) {
                            ptr_map.insert(vid, orig);
                        }
                        continue;
                    }
                    let s = dx_val_ref(dxil, func, *src);
                    let op = match *cast_op {
                        0 => IrOp::Trunc { src: s },
                        1 => IrOp::ZExt { src: s },
                        2 => IrOp::SExt { src: s },
                        3 => IrOp::FpToUi { src: s },
                        4 => IrOp::FpToSi { src: s },
                        5 => IrOp::UiToFp { src: s },
                        6 => IrOp::SiToFp { src: s },
                        7 => IrOp::FpTrunc { src: s },
                        8 => IrOp::FpExt { src: s },
                        11 => {
                            let from = func
                                .local_values
                                .get(*src)
                                .and_then(|v| lower_llvm_type(&dxil.types, v.ty()).bitcast_shape());
                            let to = lower_llvm_type(&dxil.types, *dst_ty).bitcast_shape();
                            if from.is_none() || from != to || inst.result_ty != *dst_ty {
                                return Err(DxilError::Bitcode(format!(
                                    "invalid bitcast v{src}: component shapes {from:?} -> {to:?}"
                                )));
                            }
                            IrOp::Bitcast { src: s }
                        }
                        _ => IrOp::Opaque {
                            op_name: format!("llvm.cast.{cast_op}"),
                            reason: "unmodeled_cast".into(),
                            operands: vec![s],
                            has_side_effects: false,
                        },
                    };
                    if let Some(vid) = inst.val_id {
                        let id = format!("v{vid}");

                        ir_insts.push(IrInst {
                            result: Some(id),
                            ty: Some(lower_llvm_type(&dxil.types, inst.result_ty)),
                            op,
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                    }
                }
                DxilOp::Cmp {
                    is_fp,
                    pred,
                    lhs,
                    rhs,
                } => {
                    let l = dx_val_ref(dxil, func, *lhs);
                    let r = dx_val_ref(dxil, func, *rhs);
                    let op = if *is_fp {
                        let p = match *pred {
                            1 => CmpPred::OEq,
                            2 => CmpPred::OGt,
                            3 => CmpPred::OGe,
                            4 => CmpPred::OLt,
                            5 => CmpPred::OLe,
                            6 => CmpPred::ONe,
                            7 => CmpPred::Ord,
                            8 => CmpPred::Uno,
                            9 => CmpPred::UEq,
                            10 => CmpPred::UGtFp,
                            11 => CmpPred::UGeFp,
                            12 => CmpPred::ULtFp,
                            13 => CmpPred::ULeFp,
                            14 => CmpPred::UNe,
                            _ => CmpPred::OEq,
                        };
                        IrOp::FCmp {
                            pred: p,
                            lhs: l,
                            rhs: r,
                        }
                    } else {
                        let p = match *pred {
                            32 => CmpPred::Eq,
                            33 => CmpPred::Ne,
                            34 => CmpPred::UGt,
                            35 => CmpPred::UGe,
                            36 => CmpPred::ULt,
                            37 => CmpPred::ULe,
                            38 => CmpPred::SGt,
                            39 => CmpPred::SGe,
                            40 => CmpPred::SLt,
                            41 => CmpPred::SLe,
                            _ => CmpPred::Eq,
                        };
                        IrOp::ICmp {
                            pred: p,
                            lhs: l,
                            rhs: r,
                        }
                    };
                    if let Some(vid) = inst.val_id {
                        let id = format!("v{vid}");

                        ir_insts.push(IrInst {
                            result: Some(id),
                            ty: Some(IrType::Bool),
                            op,
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                    }
                }
                DxilOp::Select {
                    cond,
                    true_val,
                    false_val,
                } => {
                    if let Some(vid) = inst.val_id {
                        if is_pointer_llvm_type(&dxil.types, inst.result_ty) {
                            if let (Some(a), Some(b)) =
                                (ptr_map.get(true_val), ptr_map.get(false_val))
                            {
                                if a.allocation == b.allocation
                                    && a.pointee == b.pointee
                                    && a.scalar == b.scalar
                                {
                                    let mut p = a.clone();
                                    if a.index != b.index {
                                        p.index = emit_synth_binop(
                                            &mut ir_insts,
                                            &mut synth_counter,
                                            IrOp::Select {
                                                cond: dx_val_ref(dxil, func, *cond),
                                                true_val: a.index.clone(),
                                                false_val: b.index.clone(),
                                            },
                                            &prov_id,
                                        );
                                    }
                                    ptr_map.insert(vid, p);
                                }
                            }
                            continue;
                        }
                        let id = format!("v{vid}");

                        ir_insts.push(IrInst {
                            result: Some(id),
                            ty: Some(lower_llvm_type(&dxil.types, inst.result_ty)),
                            op: IrOp::Select {
                                cond: dx_val_ref(dxil, func, *cond),
                                true_val: dx_val_ref(dxil, func, *true_val),
                                false_val: dx_val_ref(dxil, func, *false_val),
                            },
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                    }
                }
                DxilOp::ExtractVal { agg, indices } => {
                    if let Some(vid) = inst.val_id {
                        let id = format!("v{vid}");

                        ir_insts.push(IrInst {
                            result: Some(id),
                            ty: Some(lower_llvm_type(&dxil.types, inst.result_ty)),
                            op: IrOp::CompositeExtract {
                                composite: dx_val_ref(dxil, func, *agg),
                                indices: indices.clone(),
                            },
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                    }
                }
                DxilOp::InsertVal { agg, val, indices } => {
                    if let Some(vid) = inst.val_id {
                        let id = format!("v{vid}");

                        ir_insts.push(IrInst {
                            result: Some(id),
                            ty: Some(lower_llvm_type(&dxil.types, inst.result_ty)),
                            op: IrOp::CompositeInsert {
                                composite: dx_val_ref(dxil, func, *agg),
                                value: dx_val_ref(dxil, func, *val),
                                indices: indices.clone(),
                            },
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                    }
                }
                DxilOp::ExtractElt { vec, idx } => {
                    if let Some(vid) = inst.val_id {
                        let id = format!("v{vid}");

                        let op = match const_int(func, Some(*idx)) {
                            Some(ci) if ci >= 0 => IrOp::CompositeExtract {
                                composite: dx_val_ref(dxil, func, *vec),
                                indices: vec![ci as u32],
                            },
                            _ => IrOp::Opaque {
                                op_name: "dxil.extractelement".into(),
                                reason: "dynamic_vector_extract".into(),
                                operands: vec![
                                    dx_val_ref(dxil, func, *vec),
                                    dx_val_ref(dxil, func, *idx),
                                ],
                                has_side_effects: false,
                            },
                        };
                        ir_insts.push(IrInst {
                            result: Some(id),
                            ty: Some(lower_llvm_type(&dxil.types, inst.result_ty)),
                            op,
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                    }
                }
                DxilOp::InsertElt { vec, val, idx } => {
                    if let Some(vid) = inst.val_id {
                        let id = format!("v{vid}");

                        let op = match const_int(func, Some(*idx)) {
                            Some(ci) if ci >= 0 => IrOp::CompositeInsert {
                                composite: dx_val_ref(dxil, func, *vec),
                                value: dx_val_ref(dxil, func, *val),
                                indices: vec![ci as u32],
                            },
                            _ => IrOp::Opaque {
                                op_name: "dxil.insertelement".into(),
                                reason: "dynamic_vector_insert".into(),
                                operands: vec![
                                    dx_val_ref(dxil, func, *vec),
                                    dx_val_ref(dxil, func, *val),
                                    dx_val_ref(dxil, func, *idx),
                                ],
                                has_side_effects: false,
                            },
                        };
                        ir_insts.push(IrInst {
                            result: Some(id),
                            ty: Some(lower_llvm_type(&dxil.types, inst.result_ty)),
                            op,
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                    }
                }
                DxilOp::ShuffleVec { v1, v2, mask } => {
                    if let Some(vid) = inst.val_id {
                        let id = format!("v{vid}");

                        ir_insts.push(IrInst {
                            result: Some(id),
                            ty: Some(lower_llvm_type(&dxil.types, inst.result_ty)),
                            op: IrOp::Opaque {
                                op_name: "dxil.shufflevector".into(),
                                reason: "unmodeled_shufflevector".into(),
                                operands: vec![
                                    dx_val_ref(dxil, func, *v1),
                                    dx_val_ref(dxil, func, *v2),
                                    dx_val_ref(dxil, func, *mask),
                                ],
                                has_side_effects: false,
                            },
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                    }
                }
                DxilOp::Load { ptr } => {
                    if let Some(vid) = inst.val_id {
                        let id = format!("v{vid}");

                        let op = match ptr_map
                            .get(ptr)
                            .filter(|p| p.scalar_access(dxil, inst.result_ty))
                        {
                            Some(p) => {
                                let load = p.load();
                                if p.scalar == inst.result_ty {
                                    load
                                } else {
                                    let src = emit_synth_inst(
                                        &mut ir_insts,
                                        &mut synth_counter,
                                        lower_llvm_type(&dxil.types, p.scalar),
                                        load,
                                        &prov_id,
                                    );
                                    IrOp::Bitcast { src }
                                }
                            }
                            None => IrOp::Opaque {
                                op_name: "dxil.load".into(),
                                reason: "untracked_pointer_or_access_width".into(),
                                operands: vec![],
                                has_side_effects: true,
                            },
                        };
                        ir_insts.push(IrInst {
                            result: Some(id),
                            ty: Some(lower_llvm_type(&dxil.types, inst.result_ty)),
                            op,
                            fp_flags: None,
                            provenance_id: prov_id,
                        });
                    }
                }
                DxilOp::Store { ptr, val } => {
                    let value = dx_val_ref(dxil, func, *val);
                    let ty = func.local_values.get(*val).map(LlvmValue::ty);
                    let op = match ptr_map
                        .get(ptr)
                        .filter(|p| ty.is_some_and(|t| p.scalar_access(dxil, t)))
                    {
                        Some(p) => {
                            let value = if Some(p.scalar) == ty {
                                value
                            } else {
                                emit_synth_inst(
                                    &mut ir_insts,
                                    &mut synth_counter,
                                    lower_llvm_type(&dxil.types, p.scalar),
                                    IrOp::Bitcast { src: value },
                                    &prov_id,
                                )
                            };
                            p.store(value)
                        }
                        None => IrOp::Opaque {
                            op_name: "dxil.store".into(),
                            reason: "untracked_pointer_or_access_width".into(),
                            operands: vec![value],
                            has_side_effects: true,
                        },
                    };
                    ir_insts.push(IrInst {
                        result: None,
                        ty: None,
                        op,
                        fp_flags: None,
                        provenance_id: prov_id,
                    });
                }
                DxilOp::AtomicAccess { store, .. } => {
                    ir_insts.push(IrInst {
                        result: inst.val_id.map(|v| format!("v{v}")),
                        ty: inst
                            .val_id
                            .map(|_| lower_llvm_type(&dxil.types, inst.result_ty)),
                        op: IrOp::Opaque {
                            op_name: "dxil.atomic_access".into(),
                            reason: "unmodeled_atomic_ordering".into(),
                            operands: store.iter().map(|&v| dx_val_ref(dxil, func, v)).collect(),
                            has_side_effects: true,
                        },
                        fp_flags: None,
                        provenance_id: prov_id,
                    });
                }
                DxilOp::Fence {
                    ordering,
                    synchscope,
                } => {
                    ir_insts.push(IrInst {
                        result: None,
                        ty: None,
                        op: IrOp::MemoryBarrier {
                            mem_scope: if *synchscope == 0 {
                                "Invocation"
                            } else {
                                "Device"
                            }
                            .into(),
                            semantics: 0x140
                                | match ordering {
                                    3 => 2,
                                    4 => 4,
                                    5 => 8,
                                    _ => 16,
                                },
                        },
                        fp_flags: None,
                        provenance_id: prov_id,
                    });
                }
                DxilOp::AtomicRmw {
                    ptr,
                    val,
                    operation,
                    ..
                } => {
                    let op_name = match *operation {
                        0 => "xchg",
                        1 => "add",
                        2 => "sub",
                        3 => "and",
                        4 => "nand",
                        5 => "or",
                        6 => "xor",
                        7 => "smax",
                        8 => "smin",
                        9 => "umax",
                        10 => "umin",
                        _ => "rmw",
                    };
                    let op = match ptr_map.get(ptr) {
                        Some(PtrOrigin {
                            allocation: Allocation::Shared(shared_id),
                            index,
                            pointee,
                            scalar,
                        }) if pointee == scalar => IrOp::AtomicShared {
                            shared_id: shared_id.clone(),
                            index: index.clone(),
                            member_indices: vec![],
                            atomic_op: op_name.into(),
                            value: Some(dx_val_ref(dxil, func, *val)),
                            compare_value: None,
                        },
                        _ => IrOp::Opaque {
                            op_name: format!("dxil.atomicrmw.{op_name}"),
                            reason: "untracked_atomicrmw".into(),
                            operands: vec![dx_val_ref(dxil, func, *val)],
                            has_side_effects: true,
                        },
                    };
                    let result = inst.val_id.map(|v| {
                        let id = format!("v{v}");

                        id
                    });
                    ir_insts.push(IrInst {
                        result,
                        ty: inst
                            .val_id
                            .map(|_| lower_llvm_type(&dxil.types, inst.result_ty)),
                        op,
                        fp_flags: None,
                        provenance_id: prov_id,
                    });
                }
                DxilOp::CmpXchg {
                    ptr, cmp, new_val, ..
                } => {
                    let op = match ptr_map.get(ptr) {
                        Some(PtrOrigin {
                            allocation: Allocation::Shared(shared_id),
                            index,
                            pointee,
                            scalar,
                        }) if pointee == scalar => IrOp::AtomicShared {
                            shared_id: shared_id.clone(),
                            index: index.clone(),
                            member_indices: vec![],
                            atomic_op: "cmpxchg".into(),
                            value: Some(dx_val_ref(dxil, func, *new_val)),
                            compare_value: Some(dx_val_ref(dxil, func, *cmp)),
                        },
                        _ => IrOp::Opaque {
                            op_name: "dxil.cmpxchg".into(),
                            reason: "untracked_cmpxchg".into(),
                            operands: vec![
                                dx_val_ref(dxil, func, *cmp),
                                dx_val_ref(dxil, func, *new_val),
                            ],
                            has_side_effects: true,
                        },
                    };
                    let result = inst.val_id.map(|v| {
                        let id = format!("v{v}");

                        id
                    });
                    ir_insts.push(IrInst {
                        result,
                        ty: inst
                            .val_id
                            .map(|_| lower_llvm_type(&dxil.types, inst.result_ty)),
                        op,
                        fp_flags: None,
                        provenance_id: prov_id,
                    });
                }
                DxilOp::Call {
                    callee_name,
                    dx_op_id,
                    args,
                    ..
                } => {
                    if lifetime
                        .as_ref()
                        .is_some_and(|markers| markers.contains(&(blk.index, ii)))
                        || callee_name.starts_with("llvm.dbg.")
                        || matches!(*dx_op_id, Some(57) | Some(217))
                        || *dx_op_id == Some(216)
                            && !inst.val_id.is_some_and(|v| heap_handles.contains_key(&v))
                    {
                        // createHandle / annotateHandle already mapped
                        continue;
                    }
                    let lowered = lower_dx_op_call(
                        dxil,
                        func,
                        callee_name,
                        *dx_op_id,
                        inst.result_ty,
                        resources,
                        args,
                        &handle_to_res,
                        &heap_handles,
                        &mut ir_insts,
                        &mut synth_counter,
                        &prov_id,
                    );
                    let result = inst.val_id.map(|v| {
                        let id = format!("v{v}");

                        id
                    });
                    ir_insts.push(IrInst {
                        result,
                        ty: inst
                            .val_id
                            .map(|_| lower_llvm_type(&dxil.types, inst.result_ty)),
                        op: lowered,
                        fp_flags: None,
                        provenance_id: prov_id,
                    });
                }
                DxilOp::Other {
                    record_code: 33 | 35,
                    ..
                } => {}
                DxilOp::Other { record_code, .. } => {
                    ir_insts.push(IrInst {
                        result: inst.val_id.map(|v| format!("v{v}")),
                        ty: inst
                            .val_id
                            .map(|_| lower_llvm_type(&dxil.types, inst.result_ty)),
                        op: IrOp::Opaque {
                            op_name: format!("llvm.record.{record_code}"),
                            reason: "unmodeled_function_record".into(),
                            operands: vec![],
                            has_side_effects: true,
                        },
                        fp_flags: None,
                        provenance_id: prov_id,
                    });
                }
            }
        }

        ir_blocks.push(IrBlock {
            id: format!("bb{}", blk.index),
            phis,
            structured_control: None,
            instructions: ir_insts,
            terminator,
        });
    }

    materialize_opaque_values(dxil, func, &mut ir_blocks);

    // Prune unreachable blocks, normalize Phi predecessors, structure natural loops,
    // and ensure every SSA reference is defined and dominates its use.
    let mut lowered = IrFunction {
        id: format!("fn_{}", func.fn_val_id),
        name: func.name.clone(),
        is_entry: func.name == dxil.entry_name,
        params,
        return_type: lower_llvm_type(&dxil.types, func.ret_ty),
        blocks: ir_blocks,
    };
    finalize_dxil_cfg_and_ssa(&mut lowered, func)?;
    Ok(lowered)
}

#[allow(clippy::too_many_arguments)]
fn lower_dx_op_call(
    dxil: &DxilModule,
    func: &DxilFunction,
    callee_name: &str,
    dx_op_id: Option<u32>,
    result_ty: usize,
    resources: &[ResourceDecl],
    args: &[usize],
    handle_to_res: &BTreeMap<usize, String>,
    heap_handles: &BTreeMap<usize, bool>,
    ir_insts: &mut Vec<IrInst>,
    synth_counter: &mut usize,
    prov_id: &Option<String>,
) -> IrOp {
    let arg_ref = |i: usize| -> ValueRef {
        args.get(i)
            .map(|&a| dx_val_ref(dxil, func, a))
            .unwrap_or(ValueRef::Undef {
                ty: IrType::Int {
                    width: 32,
                    signed: false,
                },
            })
    };
    let resolve_handle = |arg_idx: usize| -> Option<String> {
        args.get(arg_idx)
            .and_then(|h| handle_to_res.get(h))
            .cloned()
    };
    // Keep the byte displacement of a scalar UAV field when checking an
    // atomic/plain pair. Reads in this context retain opaque memory contents.
    let uav_field = |id: &str, mask: Option<i64>| -> Option<Option<u32>> {
        let coord = *args.get(3)?;
        if matches!(
            func.local_values.get(coord),
            Some(LlvmValue::Constant {
                val: LlvmConst::Null | LlvmConst::Int(0) | LlvmConst::Undef,
                ..
            })
        ) {
            return Some(None);
        }
        let r = resources
            .iter()
            .find(|r| r.id == id && r.kind == ResourceKind::StructuredBufferUav)?;
        let offset = field_offset(dxil, func, coord, 16)?;
        if mask != Some(1)
            || !offset.is_multiple_of(4)
            || offset.checked_add(4)? > r.stride_bytes?
            || !func.blocks.iter().flat_map(|b| &b.instructions).any(|i| {
                matches!(
                    i.op,
                    DxilOp::Call {
                        dx_op_id: Some(78 | 79),
                        ..
                    }
                )
            })
        {
            return None;
        }
        Some((offset != 0).then_some(offset / 4))
    };
    let opaque = |reason: &str, effects: bool| IrOp::Opaque {
        op_name: callee_name.to_owned(),
        reason: reason.into(),
        operands: args
            .iter()
            .skip(1)
            .map(|&v| dx_val_ref(dxil, func, v))
            .collect(),
        has_side_effects: effects,
    };
    if let Some(intrinsic) = dx_op_id
        .and_then(FrontierOp::from_dxil)
        .filter(|_| dxil.shader_stage.is_frontier())
    {
        return IrOp::Frontier {
            intrinsic,
            operands: (1..args.len()).map(arg_ref).collect(),
        };
    }
    match dx_op_id {
        Some(60..=67 | 69 | 140)
            if args
                .iter()
                .skip(1)
                .take(2)
                .any(|v| heap_handles.contains_key(v)) =>
        {
            opaque("heap footprint or write history unavailable", true)
        }
        Some(218) => {
            let Some((sampler, non_uniform)) = func.heap_flags(&dxil.types, args) else {
                return opaque("malformed heap handle", true);
            };
            IrOp::CreateHeapHandle {
                heap: if sampler {
                    DescriptorHeapKind::SamplerHeap
                } else {
                    DescriptorHeapKind::ResourceHeap
                },
                index: arg_ref(1),
                non_uniform,
            }
        }
        Some(216) => {
            let Some(properties) = func.annotation_words(args) else {
                return opaque("missing heap properties", true);
            };
            IrOp::AnnotateHeapHandle {
                handle: arg_ref(1),
                properties,
            }
        }
        Some(opcode @ (58 | 59 | 68 | 139))
            if args.get(1).is_some_and(|v| heap_handles.contains_key(v)) =>
        {
            let field_offset = if matches!(opcode, 68 | 139) {
                match args.get(3).and_then(|&v| func.local_values.get(v)) {
                    Some(LlvmValue::Constant {
                        val: LlvmConst::Undef,
                        ..
                    }) => 0,
                    _ => match args.get(3).and_then(|&v| field_offset(dxil, func, v, 16)) {
                        Some(offset) => offset,
                        None => return opaque("dynamic heap field offset", true),
                    },
                }
            } else {
                0
            };
            let mask = if opcode == 139 {
                let Some(m @ 1..=15) = const_int(func, args.get(4).copied()) else {
                    return opaque("invalid heap mask", true);
                };
                Some(m as u8)
            } else {
                None
            };
            IrOp::HeapLoad {
                handle: arg_ref(1),
                opcode,
                index: arg_ref(2),
                field_offset,
                mask,
            }
        }
        Some(4) => {
            // loadInput(4, sig_id, row, col, gs_vertex)
            let sig_id = const_int(func, args.get(1).copied()).unwrap_or(0) as u32;
            let row = const_int(func, args.get(2).copied()).unwrap_or(0) as u32;
            let col = const_int(func, args.get(3).copied()).unwrap_or(0) as u32;
            let (sem, sidx) = dxil
                .entry_input_sig
                .get(&sig_id)
                .map(|l| {
                    (
                        l.semantic_name.clone(),
                        l.semantic_indices.first().copied().unwrap_or(0),
                    )
                })
                .unwrap_or_else(|| (format!("IN{sig_id}"), 0));
            IrOp::LoadInput {
                sig_id,
                semantic: sem,
                semantic_index: sidx,
                row,
                col,
            }
        }
        Some(5) => {
            // storeOutput(5, sig_id, row, col, val)
            let sig_id = const_int(func, args.get(1).copied()).unwrap_or(0) as u32;
            let row = const_int(func, args.get(2).copied()).unwrap_or(0) as u32;
            let col = const_int(func, args.get(3).copied()).unwrap_or(0) as u32;
            let (sem, sidx) = dxil
                .entry_output_sig
                .get(&sig_id)
                .map(|l| {
                    (
                        l.semantic_name.clone(),
                        l.semantic_indices.first().copied().unwrap_or(0),
                    )
                })
                .unwrap_or_else(|| ("SV_TARGET".to_string(), sig_id));
            IrOp::StoreOutput {
                sig_id,
                semantic: sem,
                semantic_index: sidx,
                row,
                col,
                value: arg_ref(4),
            }
        }
        Some(6) => IrOp::FAbs { src: arg_ref(1) },
        Some(7) => IrOp::ExtMath {
            func: MathFunc::Saturate,
            args: vec![arg_ref(1)],
        },
        Some(8) => IrOp::IsNan { src: arg_ref(1) },
        Some(9) => IrOp::IsInf { src: arg_ref(1) },
        Some(12) => IrOp::ExtMath {
            func: MathFunc::Cos,
            args: vec![arg_ref(1)],
        },
        Some(14) => IrOp::ExtMath {
            func: MathFunc::Tan,
            args: vec![arg_ref(1)],
        },
        Some(13) => IrOp::ExtMath {
            func: MathFunc::Sin,
            args: vec![arg_ref(1)],
        },
        Some(op @ 15..=17) => {
            if args.len() != 2
                || !matches!(
                    dxil.types.get(result_ty),
                    Some(LlvmType::Half | LlvmType::Float | LlvmType::Double)
                )
                || func
                    .local_values
                    .get(args[1])
                    .is_none_or(|v| v.ty() != result_ty)
            {
                return opaque("invalid_inverse_trig_signature", false);
            }
            let func = match op {
                15 => MathFunc::Acos,
                16 => MathFunc::Asin,
                _ => MathFunc::Atan,
            };
            IrOp::ExtMath {
                func,
                args: vec![arg_ref(1)],
            }
        }
        Some(21) => IrOp::ExtMath {
            func: MathFunc::Exp2,
            args: vec![arg_ref(1)],
        },
        Some(22) => IrOp::ExtMath {
            func: MathFunc::Fract,
            args: vec![arg_ref(1)],
        },
        Some(23) => IrOp::ExtMath {
            func: MathFunc::Log2,
            args: vec![arg_ref(1)],
        },
        Some(24) => IrOp::ExtMath {
            func: MathFunc::Sqrt,
            args: vec![arg_ref(1)],
        },
        Some(25) => IrOp::ExtMath {
            func: MathFunc::Rsqrt,
            args: vec![arg_ref(1)],
        },
        Some(26) => IrOp::ExtMath {
            func: MathFunc::RoundEven,
            args: vec![arg_ref(1)],
        },
        Some(27) => IrOp::ExtMath {
            func: MathFunc::Floor,
            args: vec![arg_ref(1)],
        },
        Some(28) => IrOp::ExtMath {
            func: MathFunc::Ceil,
            args: vec![arg_ref(1)],
        },
        Some(29) => IrOp::ExtMath {
            func: MathFunc::Trunc,
            args: vec![arg_ref(1)],
        },
        Some(op @ (31 | 32)) => {
            // Parallel sums of 1, 2, 4, 8 and 16-bit fields implement ctpop.
            // FirstbitLo(x) = ctpop((x & -x) - 1), except that zero yields -1.
            let Some(v) = args.get(1).and_then(|&i| func.local_values.get(i)) else {
                return opaque("missing_bit_operand", false);
            };
            if !matches!(dxil.types.get(v.ty()), Some(LlvmType::Int(32))) {
                return opaque("unsupported_bit_width", false);
            }
            let mut emit = |op| emit_synth_binop(ir_insts, synth_counter, op, prov_id);
            let src = arg_ref(1);
            let mut x = src.clone();
            if op == 32 {
                let neg = emit(IrOp::ISub {
                    lhs: ValueRef::const_u32(0),
                    rhs: x.clone(),
                });
                let bit = emit(IrOp::BitAnd { lhs: x, rhs: neg });
                x = emit(IrOp::ISub {
                    lhs: bit,
                    rhs: ValueRef::const_u32(1),
                });
            }
            for (shift, mask) in [
                (1, 0x55555555),
                (2, 0x33333333),
                (4, 0x0f0f0f0f),
                (8, 0x00ff00ff),
                (16, 0x0000ffff),
            ] {
                let hi = emit(IrOp::LShr {
                    lhs: x.clone(),
                    rhs: ValueRef::const_u32(shift),
                });
                let lhs = emit(IrOp::BitAnd {
                    lhs: x,
                    rhs: ValueRef::const_u32(mask),
                });
                let rhs = emit(IrOp::BitAnd {
                    lhs: hi,
                    rhs: ValueRef::const_u32(mask),
                });
                x = emit(IrOp::IAdd { lhs, rhs });
            }
            if op == 31 {
                IrOp::Copy { src: x }
            } else {
                let cond = emit_synth_inst(
                    ir_insts,
                    synth_counter,
                    IrType::Bool,
                    IrOp::ICmp {
                        pred: CmpPred::Eq,
                        lhs: src,
                        rhs: ValueRef::const_u32(0),
                    },
                    prov_id,
                );
                IrOp::Select {
                    cond,
                    true_val: ValueRef::const_u32(u32::MAX),
                    false_val: x,
                }
            }
        }
        Some(35) => IrOp::ExtMath {
            func: MathFunc::FMax,
            args: vec![arg_ref(1), arg_ref(2)],
        },
        Some(36) => IrOp::ExtMath {
            func: MathFunc::FMin,
            args: vec![arg_ref(1), arg_ref(2)],
        },
        Some(37..=40) => {
            // IMax(37), IMin(38), UMax(39), UMin(40)
            let a = arg_ref(1);
            let b = arg_ref(2);
            let pred = match dx_op_id {
                Some(37) => CmpPred::SGt,
                Some(38) => CmpPred::SLt,
                Some(39) => CmpPred::UGt,
                _ => CmpPred::ULt,
            };
            let cmp = emit_synth_inst(
                ir_insts,
                synth_counter,
                IrType::Bool,
                IrOp::ICmp {
                    pred,
                    lhs: a.clone(),
                    rhs: b.clone(),
                },
                prov_id,
            );
            IrOp::Select {
                cond: cmp,
                true_val: a,
                false_val: b,
            }
        }
        Some(46) | Some(47) => IrOp::Fma {
            a: arg_ref(1),
            b: arg_ref(2),
            c: arg_ref(3),
        },
        Some(51) | Some(52) => {
            // Ibfe(51) / Ubfe(52): (width, offset, src)
            let signed = dx_op_id == Some(51);
            let w_raw = arg_ref(1);
            let o_raw = arg_ref(2);
            let src = arg_ref(3);
            let w = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::BitAnd {
                    lhs: w_raw,
                    rhs: ValueRef::const_u32(31),
                },
                prov_id,
            );
            let o = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::BitAnd {
                    lhs: o_raw,
                    rhs: ValueRef::const_u32(31),
                },
                prov_id,
            );
            let w_is_zero = emit_synth_inst(
                ir_insts,
                synth_counter,
                IrType::Bool,
                IrOp::ICmp {
                    pred: CmpPred::Eq,
                    lhs: w.clone(),
                    rhs: ValueRef::const_u32(0),
                },
                prov_id,
            );
            let wo = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::IAdd {
                    lhs: w.clone(),
                    rhs: o.clone(),
                },
                prov_id,
            );
            let wo_lt_32 = emit_synth_inst(
                ir_insts,
                synth_counter,
                IrType::Bool,
                IrOp::ICmp {
                    pred: CmpPred::ULt,
                    lhs: wo.clone(),
                    rhs: ValueRef::const_u32(32),
                },
                prov_id,
            );
            let shl_amt = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::ISub {
                    lhs: ValueRef::const_u32(32),
                    rhs: wo,
                },
                prov_id,
            );
            let shr_amt = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::ISub {
                    lhs: ValueRef::const_u32(32),
                    rhs: w,
                },
                prov_id,
            );
            let shifted_l = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::Shl {
                    lhs: src.clone(),
                    rhs: shl_amt,
                },
                prov_id,
            );
            let in_range = emit_synth_binop(
                ir_insts,
                synth_counter,
                if signed {
                    IrOp::AShr {
                        lhs: shifted_l,
                        rhs: shr_amt,
                    }
                } else {
                    IrOp::LShr {
                        lhs: shifted_l,
                        rhs: shr_amt,
                    }
                },
                prov_id,
            );
            let high_end = emit_synth_binop(
                ir_insts,
                synth_counter,
                if signed {
                    IrOp::AShr { lhs: src, rhs: o }
                } else {
                    IrOp::LShr { lhs: src, rhs: o }
                },
                prov_id,
            );
            let nonzero_res = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::Select {
                    cond: wo_lt_32,
                    true_val: in_range,
                    false_val: high_end,
                },
                prov_id,
            );
            IrOp::Select {
                cond: w_is_zero,
                true_val: ValueRef::const_u32(0),
                false_val: nonzero_res,
            }
        }
        Some(53) => {
            // Bfi(53, width, offset, insert_val, base_val)
            let w = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::BitAnd {
                    lhs: arg_ref(1),
                    rhs: ValueRef::const_u32(31),
                },
                prov_id,
            );
            let o = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::BitAnd {
                    lhs: arg_ref(2),
                    rhs: ValueRef::const_u32(31),
                },
                prov_id,
            );
            let one_shl_w = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::Shl {
                    lhs: ValueRef::const_u32(1),
                    rhs: w,
                },
                prov_id,
            );
            let low_mask = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::ISub {
                    lhs: one_shl_w,
                    rhs: ValueRef::const_u32(1),
                },
                prov_id,
            );
            let mask = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::Shl {
                    lhs: low_mask,
                    rhs: o.clone(),
                },
                prov_id,
            );
            let not_mask = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::BitNot { src: mask.clone() },
                prov_id,
            );
            let shifted_ins = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::Shl {
                    lhs: arg_ref(3),
                    rhs: o,
                },
                prov_id,
            );
            let lhs_part = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::BitAnd {
                    lhs: shifted_ins,
                    rhs: mask,
                },
                prov_id,
            );
            let rhs_part = emit_synth_binop(
                ir_insts,
                synth_counter,
                IrOp::BitAnd {
                    lhs: arg_ref(4),
                    rhs: not_mask,
                },
                prov_id,
            );
            IrOp::BitOr {
                lhs: lhs_part,
                rhs: rhs_part,
            }
        }
        Some(op @ 54..=56) => {
            // DXIL passes ax, ay, ..., bx, by, ... as scalars. The shared
            // executor expects exactly two vectors, not a flat operand list.
            let len = op - 52;
            if args.len() != 1 + 2 * len as usize {
                return opaque("invalid_dot_arity", false);
            }
            let Some(first) = func.local_values.get(args[1]) else {
                return opaque("missing_dot_operand", false);
            };
            let elem = lower_llvm_type(&dxil.types, first.ty());
            if !matches!(elem, IrType::Float { width: 16 | 32 })
                || args[1..].iter().any(|&v| {
                    func.local_values
                        .get(v)
                        .is_none_or(|x| x.ty() != first.ty())
                })
            {
                return opaque("unsupported_dot_type", false);
            }
            let ty = IrType::Vector {
                elem: Box::new(elem),
                len,
            };
            let vectors = args[1..]
                .chunks_exact(len as usize)
                .map(|components| {
                    let elements = components
                        .iter()
                        .map(|&a| dx_val_ref(dxil, func, a))
                        .collect();
                    emit_synth_inst(
                        ir_insts,
                        synth_counter,
                        ty.clone(),
                        IrOp::CompositeConstruct { elements },
                        prov_id,
                    )
                })
                .collect();
            IrOp::ExtMath {
                func: MathFunc::Dot,
                args: vectors,
            }
        }
        Some(58) | Some(59) => {
            // cbufferLoad(58) / cbufferLoadLegacy(59, handle, reg_idx)
            if let Some(res_id) = resolve_handle(1) {
                IrOp::LoadResource {
                    resource_id: res_id,
                    index: arg_ref(2),
                    component: None,
                    bounds_checked: true,
                }
            } else {
                IrOp::Opaque {
                    op_name: callee_name.to_string(),
                    reason: "unresolved_cbv_handle".into(),
                    operands: vec![arg_ref(2)],
                    has_side_effects: false,
                }
            }
        }
        Some(op @ 60..=65) => {
            let (Some(texture_id), Some(sampler_id)) = (resolve_handle(1), resolve_handle(2))
            else {
                return opaque("unresolved_texture_or_sampler_handle", true);
            };
            let coord = (3..7).map(arg_ref).collect();
            // Offsets, comparison, explicit gradients and clamp retain the DXIL operand order.
            let image_operands = (7..args.len())
                .filter(|&i| !(i == 10 && matches!(op, 61 | 62)))
                .map(arg_ref)
                .collect();
            if matches!(op, 60 | 61 | 64) {
                IrOp::TextureSampleImplicitLod {
                    texture_id,
                    sampler_id: Some(sampler_id),
                    coord,
                    bias: (op == 61).then(|| arg_ref(10)),
                    image_operands,
                }
            } else {
                let lod = match op {
                    62 => Some(arg_ref(10)),
                    65 => Some(ValueRef::const_f32(0.0)),
                    _ => None,
                };
                IrOp::TextureSampleExplicitLod {
                    texture_id,
                    sampler_id: Some(sampler_id),
                    coord,
                    lod,
                    image_operands,
                }
            }
        }
        Some(66) => {
            let Some(texture_id) = resolve_handle(1) else {
                return opaque("unresolved_texture_handle", true);
            };
            IrOp::TextureLoad {
                texture_id,
                coord: (3..6).map(arg_ref).collect(),
                lod: Some(arg_ref(2)),
                image_operands: (6..args.len()).map(arg_ref).collect(),
            }
        }
        Some(67) => {
            // textureStore(67, handle, coord0, coord1, coord2, v0, v1, v2, v3, mask)
            let Some(id) = resolve_handle(1) else {
                return opaque("unresolved_uav_handle", true);
            };
            let Some(mask @ 1..=15) = const_int(func, args.get(9).copied()) else {
                return opaque("invalid_texture_mask", true);
            };
            IrOp::TextureStore {
                texture_id: id,
                coord: (2..5).map(arg_ref).collect(),
                values: (5..9).map(arg_ref).collect(),
                write_mask: mask as u8,
            }
        }
        Some(68) | Some(139) => {
            // bufferLoad(68) / rawBufferLoad(139, handle, index, elem_off, ...)
            if let Some(resource) = resolve_handle(1)
                .and_then(|id| resources.iter().find(|r| r.id == id))
                .filter(|r| r.kind == ResourceKind::StructuredBufferSrv)
            {
                let Some(offset) = args.get(3).and_then(|&v| field_offset(dxil, func, v, 16))
                else {
                    return opaque("buffer_field_offset_unresolved", false);
                };
                let mask = if dx_op_id == Some(139) {
                    let Some(m @ 1..=15) = const_int(func, args.get(4).copied()) else {
                        return opaque("invalid_structured_mask", false);
                    };
                    Some(m as u8)
                } else {
                    None
                };
                let ty = lower_llvm_type(&dxil.types, result_ty);
                if !matches!(
                    args.get(2)
                        .and_then(|&id| func.local_values.get(id))
                        .and_then(|v| dxil.types.get(v.ty())),
                    Some(LlvmType::Int(32))
                ) || ty.structured_layout(resource, offset, mask).is_none()
                {
                    return opaque("buffer_field_offset_out_of_bounds_or_unknown_layout", false);
                }
                return IrOp::LoadStructured {
                    resource_id: resource.id.clone(),
                    index: arg_ref(2),
                    field_offset: offset,
                    mask,
                };
            }
            if let Some(res_id) = resolve_handle(1) {
                let mask = if dx_op_id == Some(139) {
                    const_int(func, args.get(4).copied())
                } else {
                    None
                };
                let Some(component) = uav_field(&res_id, mask) else {
                    return opaque("buffer_field_offset", false);
                };
                IrOp::LoadResource {
                    resource_id: res_id,
                    index: arg_ref(2),
                    component,
                    bounds_checked: false,
                }
            } else {
                IrOp::Opaque {
                    op_name: callee_name.to_string(),
                    reason: "unresolved_srv_handle".into(),
                    operands: vec![arg_ref(2)],
                    has_side_effects: false,
                }
            }
        }
        Some(69) | Some(140) => {
            // bufferStore(69) / rawBufferStore(140, handle, index, elem_off, v0, v1, v2, v3, mask, ...)
            if let Some(res_id) = resolve_handle(1) {
                let Some(mask @ 1..=15) = const_int(func, args.get(8).copied()) else {
                    return opaque("invalid_buffer_mask", true);
                };
                let Some(component) = uav_field(&res_id, Some(mask)) else {
                    return opaque("buffer_store_field_offset", true);
                };
                let value = if mask == 1 {
                    arg_ref(4)
                } else {
                    let elem = args
                        .get(4)
                        .and_then(|&v| func.local_values.get(v))
                        .map(|v| lower_llvm_type(&dxil.types, v.ty()));
                    let Some(elem) = elem else {
                        return opaque("missing_buffer_value", true);
                    };
                    emit_synth_inst(
                        ir_insts,
                        synth_counter,
                        IrType::Vector {
                            elem: Box::new(elem),
                            len: 4,
                        },
                        IrOp::CompositeConstruct {
                            elements: (4..8).map(arg_ref).collect(),
                        },
                        prov_id,
                    )
                };
                IrOp::StoreResource {
                    resource_id: res_id,
                    index: arg_ref(2),
                    component,
                    write_mask: mask as u8,
                    value,
                }
            } else {
                IrOp::Opaque {
                    op_name: callee_name.to_string(),
                    reason: "unresolved_uav_handle".into(),
                    operands: vec![arg_ref(2), arg_ref(4)],
                    has_side_effects: true,
                }
            }
        }
        Some(opcode @ (70 | 78 | 79)) => {
            let Some(resource_id) = resolve_handle(1) else {
                return opaque("unresolved_resource_atomic_handle", true);
            };
            // 78 carries operation, c0, c1, c2, value. 79 carries
            // c0, c1, c2, comparator, value. Keep unused coordinates in place.
            IrOp::DxilResourceAtomic {
                resource_id,
                opcode,
                operands: (2..args.len()).map(arg_ref).collect(),
            }
        }
        Some(80) => {
            // dx.op.barrier(80, barrierMode):
            // bit 0 (1) = SyncThreadGroup, bit 1 (2) = UAVFenceGlobal,
            // bit 2 (4) = UAVFenceThreadGroup, bit 3 (8) = TGSMFence.
            let Some(mode @ 1..=15) = const_int(func, args.get(1).copied()) else {
                return IrOp::Opaque {
                    op_name: "dxil.barrier".into(),
                    reason: "invalid_barrier_mode".into(),
                    operands: vec![arg_ref(1)],
                    has_side_effects: true,
                };
            };
            let mem_scope = if (mode & 2) != 0 {
                "Device"
            } else {
                "Workgroup"
            };
            let mut semantics = if mode & 14 == 0 { 0 } else { 0x08u32 }; // AcquireRelease
            if (mode & 8) != 0 {
                semantics |= 0x100; // WorkgroupMemory (TGSM)
            }
            if (mode & 6) != 0 {
                semantics |= 0x40; // UniformMemory / UAV
            }
            if (mode & 1) != 0 {
                IrOp::ControlBarrier {
                    exec_scope: "Workgroup".into(),
                    mem_scope: mem_scope.into(),
                    semantics,
                }
            } else {
                IrOp::MemoryBarrier {
                    mem_scope: mem_scope.into(),
                    semantics,
                }
            }
        }
        Some(82) => IrOp::Discard {
            cond: Some(arg_ref(1)),
        },
        Some(83) => IrOp::Derivative {
            axis: DerivativeAxis::DpdxCoarse,
            value: arg_ref(1),
        },
        Some(84) => IrOp::Derivative {
            axis: DerivativeAxis::DpdyCoarse,
            value: arg_ref(1),
        },
        Some(85) => IrOp::Derivative {
            axis: DerivativeAxis::DpdxFine,
            value: arg_ref(1),
        },
        Some(86) => IrOp::Derivative {
            axis: DerivativeAxis::DpdyFine,
            value: arg_ref(1),
        },
        // SV_Coverage is a per-pixel input mask outside the signature table.
        Some(91) if dxil.shader_stage == ShaderStage::Ps => IrOp::LoadInput {
            sig_id: u32::MAX,
            semantic: "SV_Coverage".into(),
            semantic_index: 0,
            row: 0,
            col: 0,
        },
        Some(93) => IrOp::ReadBuiltin {
            builtin: BuiltinKind::GlobalInvocationId,
            component: const_int(func, args.get(1).copied()).map(|v| v as u32),
        },
        Some(94) => IrOp::ReadBuiltin {
            builtin: BuiltinKind::WorkgroupId,
            component: const_int(func, args.get(1).copied()).map(|v| v as u32),
        },
        Some(95) => IrOp::ReadBuiltin {
            builtin: BuiltinKind::LocalInvocationId,
            component: const_int(func, args.get(1).copied()).map(|v| v as u32),
        },
        Some(96) => IrOp::ReadBuiltin {
            builtin: BuiltinKind::LocalInvocationIndex,
            component: None,
        },
        Some(op @ (111 | 112)) => IrOp::ReadBuiltin {
            builtin: if op == 111 {
                BuiltinKind::SubgroupInvocationId
            } else {
                BuiltinKind::SubgroupSize
            },
            component: None,
        },
        Some(op @ (110..=125 | 135 | 136)) => IrOp::WaveOp {
            wave_kind: callee_name.to_string(),
            intrinsic: match (op, args.len()) {
                (110, 1) => Some(WaveIntrinsic::IsFirst),
                (113, 2) => Some(WaveIntrinsic::Any),
                (114, 2) => Some(WaveIntrinsic::All),
                (136, 2) => Some(WaveIntrinsic::PrefixCount),
                (119, 4)
                    if const_int(func, args.get(2).copied()) == Some(0)
                        && matches!(const_int(func, args.get(3).copied()), Some(0 | 1))
                        && args
                            .get(1)
                            .and_then(|&id| func.local_values.get(id))
                            .is_some_and(|v| {
                                matches!(dxil.types.get(v.ty()), Some(LlvmType::Float))
                            }) =>
                {
                    Some(WaveIntrinsic::FSum)
                }
                (119 | 121, 4)
                    if args
                        .get(1)
                        .and_then(|&id| func.local_values.get(id))
                        .is_some_and(|v| {
                            matches!(dxil.types.get(v.ty()), Some(LlvmType::Int(16 | 32 | 64)))
                        }) =>
                {
                    match (
                        op,
                        const_int(func, args.get(2).copied()),
                        const_int(func, args.get(3).copied()),
                    ) {
                        (119, Some(0), Some(0 | 1)) => Some(WaveIntrinsic::Sum),
                        (121, Some(0), Some(0 | 1)) => Some(WaveIntrinsic::PrefixSum),
                        (119, Some(2), Some(1)) => Some(WaveIntrinsic::UMin),
                        (119, Some(2), Some(0)) => Some(WaveIntrinsic::SMin),
                        (119, Some(3), Some(1)) => Some(WaveIntrinsic::UMax),
                        (119, Some(3), Some(0)) => Some(WaveIntrinsic::SMax),
                        _ => None,
                    }
                }
                (122, 3) => Some(WaveIntrinsic::QuadReadLaneAt),
                (123, 3) => match const_int(func, args.get(2).copied()) {
                    Some(0) => Some(WaveIntrinsic::QuadReadAcrossX),
                    Some(1) => Some(WaveIntrinsic::QuadReadAcrossY),
                    Some(2) => Some(WaveIntrinsic::QuadReadAcrossDiagonal),
                    _ => None,
                },
                (116, 2) => Some(WaveIntrinsic::Ballot),
                (117, 3) => Some(WaveIntrinsic::ReadAt),
                (118, 2) => Some(WaveIntrinsic::ReadFirst),
                (135, 2) => Some(WaveIntrinsic::Count),
                (120, 3) => match const_int(func, args.get(2).copied()) {
                    Some(0) => Some(WaveIntrinsic::And),
                    Some(1) => Some(WaveIntrinsic::Or),
                    Some(2) => Some(WaveIntrinsic::Xor),
                    _ => None,
                },
                _ => None,
            },
            args: args
                .iter()
                .skip(1)
                .take(if matches!(op, 119..=121 | 123) {
                    1
                } else {
                    usize::MAX
                })
                .map(|&a| dx_val_ref(dxil, func, a))
                .collect(),
        },
        Some(130) => {
            // legacyF32ToF16(130, f32_val) -> i32 (zero-extended binary16 bits)
            let f16_val = emit_synth_inst(
                ir_insts,
                synth_counter,
                IrType::Float { width: 16 },
                IrOp::FpTruncRtz { src: arg_ref(1) },
                prov_id,
            );
            let b16_val = emit_synth_inst(
                ir_insts,
                synth_counter,
                IrType::Int {
                    width: 16,
                    signed: false,
                },
                IrOp::Bitcast { src: f16_val },
                prov_id,
            );
            IrOp::ZExt { src: b16_val }
        }
        Some(131) => {
            // legacyF16ToF32(131, i32_val) -> f32 (low 16 bits reinterpreted as binary16)
            let b16_val = emit_synth_inst(
                ir_insts,
                synth_counter,
                IrType::Int {
                    width: 16,
                    signed: false,
                },
                IrOp::Trunc { src: arg_ref(1) },
                prov_id,
            );
            let f16_val = emit_synth_inst(
                ir_insts,
                synth_counter,
                IrType::Float { width: 16 },
                IrOp::Bitcast { src: b16_val },
                prov_id,
            );
            IrOp::FpExt { src: f16_val }
        }
        _ => IrOp::Opaque {
            op_name: callee_name.to_string(),
            reason: format!(
                "unmodeled_dx_op_{}",
                dx_op_id
                    .map(|d| d.to_string())
                    .unwrap_or_else(|| "call".into())
            ),
            operands: args
                .iter()
                .skip(1)
                .map(|&a| dx_val_ref(dxil, func, a))
                .collect(),
            has_side_effects: dx_op_id.is_none()
                || matches!(dx_op_id, Some(67 | 69 | 70 | 78..=80 | 140)),
        },
    }
}

// Fold a bounded subset of pure i32 SSA without assuming anything about
// runtime indices, poison, overflow, PHI back-edges or undefined operands.
fn field_offset(dxil: &DxilModule, func: &DxilFunction, id: usize, depth: usize) -> Option<u32> {
    let value = func.local_values.get(id)?;
    if depth == 0 || !matches!(dxil.types.get(value.ty()), Some(LlvmType::Int(32))) {
        return None;
    }
    if let Some(n) = const_int(func, Some(id)) {
        return u32::try_from(n).ok();
    }
    let op = &func
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .find(|i| i.val_id == Some(id))?
        .op;
    let fold = |v| field_offset(dxil, func, v, depth - 1);
    match *op {
        DxilOp::BinOp {
            opcode,
            is_fp: false,
            flags: 0,
            lhs,
            rhs,
        } => {
            let (a, b) = (fold(lhs)?, fold(rhs)?);
            match opcode {
                0 => a.checked_add(b),
                1 => a.checked_sub(b),
                2 => a.checked_mul(b),
                7 => a.checked_shl(b),
                8 => a.checked_shr(b),
                10 => Some(a & b),
                11 => Some(a | b),
                12 => Some(a ^ b),
                _ => None,
            }
        }
        DxilOp::Select {
            cond,
            true_val,
            false_val,
        } => match const_int(func, Some(cond)) {
            Some(0) => fold(false_val),
            Some(_) => fold(true_val),
            None => {
                let a = fold(true_val)?;
                (fold(false_val)? == a).then_some(a)
            }
        },
        _ => None,
    }
}

fn const_int(func: &DxilFunction, vid: Option<usize>) -> Option<i64> {
    match func.local_values.get(vid?) {
        Some(LlvmValue::Constant {
            val: LlvmConst::Int(v),
            ..
        }) => Some(*v),
        Some(LlvmValue::Constant {
            val: LlvmConst::Null,
            ..
        }) => Some(0),
        _ => None,
    }
}

fn dx_val_ref(dxil: &DxilModule, func: &DxilFunction, vid: usize) -> ValueRef {
    match func.local_values.get(vid) {
        Some(LlvmValue::Constant { ty, val }) => match (val, dxil.types.get(*ty)) {
            (LlvmConst::Null, Some(LlvmType::Int(1))) => ValueRef::ConstBool { value: false },
            (LlvmConst::Null, Some(LlvmType::Int(w))) => ValueRef::ConstInt {
                value: 0,
                width: *w as u16,
                signed: false,
            },
            (LlvmConst::Null, Some(LlvmType::Half)) => ValueRef::ConstFloat { bits: 0, width: 16 },
            (LlvmConst::Null, Some(LlvmType::Float)) => ValueRef::ConstFloat { bits: 0, width: 32 },
            (LlvmConst::Null, Some(LlvmType::Double)) => {
                ValueRef::ConstFloat { bits: 0, width: 64 }
            }
            (LlvmConst::Int(v), Some(LlvmType::Int(1))) => ValueRef::ConstBool { value: *v != 0 },
            (LlvmConst::Int(v), Some(LlvmType::Int(w))) => ValueRef::ConstInt {
                value: *v,
                width: *w as u16,
                signed: false,
            },
            (LlvmConst::FloatBits(b), Some(LlvmType::Half)) => ValueRef::ConstFloat {
                bits: *b & 0xffff,
                width: 16,
            },
            (LlvmConst::FloatBits(b), Some(LlvmType::Float)) => ValueRef::ConstFloat {
                bits: *b & 0xffff_ffff,
                width: 32,
            },
            (LlvmConst::FloatBits(b), Some(LlvmType::Double)) => ValueRef::ConstFloat {
                bits: *b,
                width: 64,
            },
            (LlvmConst::Undef, _) => ValueRef::Undef {
                ty: lower_llvm_type(&dxil.types, *ty),
            },
            _ => ValueRef::Ssa {
                id: format!("v{vid}"),
            },
        },
        _ => ValueRef::Ssa {
            id: format!("v{vid}"),
        },
    }
}

fn lower_llvm_type(types: &[LlvmType], ty: usize) -> IrType {
    match types.get(ty) {
        Some(LlvmType::Void) => IrType::Void,
        Some(LlvmType::Half) => IrType::Float { width: 16 },
        Some(LlvmType::Float) => IrType::Float { width: 32 },
        Some(LlvmType::Double) => IrType::Float { width: 64 },
        Some(LlvmType::Int(1)) => IrType::Bool,
        Some(LlvmType::Int(w)) => IrType::Int {
            width: *w as u16,
            signed: false,
        },
        Some(LlvmType::Vector(n, elem)) => IrType::Vector {
            elem: Box::new(lower_llvm_type(types, *elem)),
            len: *n as u32,
        },
        Some(LlvmType::Array(n, elem)) => IrType::Array {
            elem: Box::new(lower_llvm_type(types, *elem)),
            len: Some(*n),
            stride: None,
        },
        Some(LlvmType::Struct { name, fields }) => IrType::Struct {
            name: name.clone(),
            fields: fields.iter().map(|&f| lower_llvm_type(types, f)).collect(),
        },
        Some(LlvmType::Pointer(inner, _)) => IrType::Pointer {
            storage_class: "dxil".into(),
            pointee: Box::new(lower_llvm_type(types, *inner)),
        },
        _ => IrType::Opaque {
            name: format!("llvm_ty_{ty}"),
        },
    }
}
