use crate::error::PassError;
use std::collections::BTreeMap;
use std::path::Path;
use sv_dxil_frontend::{
    validate_with_toolchain, DxilModule, DxilOp, DxilValidationReceipt, LlvmConst, LlvmValue,
};
use sv_ir::*;
use sv_smt::*;

const MAX_WORKGROUP_INVOCATIONS: u64 = 1024;
const MAX_SHARED_MEMORY_BYTES: u64 = 32_768;

/// Pass 1 (ABI & Resource Bounds) over `core_ssa_ir.v1`.
pub fn run_pass1_core_ir(
    ir: &CoreSsaIr,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, bool), PassError> {
    run_pass1_core_ir_with_contract(ir, None, dispatcher)
}

pub fn run_pass1_core_ir_with_contract(
    ir: &CoreSsaIr,
    contract: Option<&DomainContract>,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, bool), PassError> {
    if ir.execution_model.stage.is_frontier() {
        return Ok((vec![crate::frontier::requires_dxil("pass1")], false));
    }
    let mut obligations = Vec::new();
    let input = crate::pass4_equiv::structural_vacuity(&ir.unit_id, "pass1.abi", contract)?;
    let vac_token = UncheckedObligation::new("pass1", "pass1.abi.vacuity", &ir.unit_id)
        .audit_opaque(&[])
        .map_err(|e| PassError::Config(format!("unexpected opaque in pass1: {:?}", e.opaque_refs)))?
        .verify_vacuity(&input, dispatcher);
    let vac = match vac_token {
        Ok(v) => v,
        Err(Ok(fail)) => return Ok((vec![fail.into_contract_receipt(contract)], false)),
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    // 1. Entry point & execution model local_size check
    let mut violations = Vec::new();
    if ir.entry_function().is_none() {
        violations.push((
            "pass1.abi.entry_point",
            format!(
                "missing entry function '{}'",
                ir.execution_model.entry_point
            ),
            vec![],
        ));
    }
    if ir.execution_model.stage == ShaderStage::Cs {
        if let Some([x, y, z]) = ir.execution_model.local_size {
            let prod = u128::from(x) * u128::from(y) * u128::from(z);
            if prod == 0 || prod > u128::from(MAX_WORKGROUP_INVOCATIONS) {
                violations.push((
                    "pass1.abi.local_size",
                    format!(
                        "compute local_size [{x}, {y}, {z}] (total {prod}) exceeds limit {MAX_WORKGROUP_INVOCATIONS}"
                    ),
                    vec![],
                ));
            }
        }
    }

    // 2. Shared memory total byte budget check
    let total_shared_bytes: u128 = ir
        .shared_memory
        .iter()
        .filter_map(|s| s.byte_size)
        .map(u128::from)
        .sum();
    if total_shared_bytes > u128::from(MAX_SHARED_MEMORY_BYTES) {
        let provs: Vec<ProvenanceEntry> = ir
            .shared_memory
            .iter()
            .filter_map(|s| {
                s.provenance_id
                    .as_deref()
                    .and_then(|id| ir.provenance_by_id(id))
            })
            .cloned()
            .collect();
        violations.push((
            "pass1.abi.shared_memory_budget",
            format!(
                "workgroup shared memory {total_shared_bytes}B exceeds budget {MAX_SHARED_MEMORY_BYTES}B"
            ),
            provs,
        ));
    }

    // 3. Descriptor (set, binding) collision & layout decoration checks
    let mut seen_bindings: BTreeMap<(u32, u32), &ResourceDecl> = BTreeMap::new();
    for res in &ir.resources {
        if matches!(
            res.kind,
            ResourceKind::InputSignature
                | ResourceKind::OutputSignature
                | ResourceKind::PushConstant
                | ResourceKind::Other
        ) {
            continue;
        }
        // Only check collisions among explicit descriptor resources (exclude internal local allocas at set 99)
        if res.set_or_space == 99 {
            continue;
        }
        let key = (res.set_or_space, res.binding_or_slot);
        if let Some(prev) = seen_bindings.get(&key) {
            // In Vulkan/HLSL combined image+sampler or aliased same-class views can share binding only if same resource;
            // distinct UBO/SSBO colliding on (set, binding) is an ABI violation.
            let both_buffers = matches!(
                prev.kind,
                ResourceKind::UniformBuffer | ResourceKind::StorageBuffer
            ) && matches!(
                res.kind,
                ResourceKind::UniformBuffer | ResourceKind::StorageBuffer
            );
            if both_buffers {
                let mut provs = Vec::new();
                if let Some(p) = res
                    .provenance_id
                    .as_deref()
                    .and_then(|id| ir.provenance_by_id(id))
                {
                    provs.push(p.clone());
                }
                violations.push((
                    "pass1.abi.descriptor_collision",
                    format!(
                        "descriptor collision at (set={}, binding={}) between '{}' and '{}'",
                        key.0, key.1, prev.name, res.name
                    ),
                    provs,
                ));
            }
        } else {
            seen_bindings.insert(key, res);
        }

        if !res.missing_layout_decorations.is_empty() {
            let mut provs = Vec::new();
            if let Some(p) = res
                .provenance_id
                .as_deref()
                .and_then(|id| ir.provenance_by_id(id))
            {
                provs.push(p.clone());
            }
            violations.push((
                "pass1.abi.layout_decorations",
                format!(
                    "resource '{}' missing layout decorations: {}",
                    res.name,
                    res.missing_layout_decorations.join(", ")
                ),
                provs,
            ));
        }
    }

    for shared in &ir.shared_memory {
        if shared.element_count.is_none() || shared.byte_size.is_none() {
            let provenance = shared
                .provenance_id
                .as_deref()
                .and_then(|id| ir.provenance_by_id(id))
                .cloned();
            obligations.push(unknown_shared_extent(
                "pass1",
                "pass1.abi.shared_memory_budget",
                &shared.name,
                provenance.into_iter().collect(),
            ));
        }
    }
    if violations.is_empty() && obligations.is_empty() {
        let cert = UncheckedObligation::new("pass1", "pass1.abi.structural", &ir.unit_id)
            .audit_empty_opaque([])
            .inherit_verified_vacuity(&vac, false)?
            .verify_structural(
                !violations.is_empty(),
                dispatcher,
                format!(
                    "entry='{}', resources={}, shared_bytes={}",
                    ir.execution_model.entry_point,
                    ir.resources.len(),
                    total_shared_bytes
                ),
            )?;
        obligations.push(cert);
    } else {
        for (cid, msg, provs) in violations {
            obligations.push(
                ObligationEvidence {
                    pass_id: "pass1".to_string(),
                    check_id: cid.to_string(),
                    solver: "structural_static".to_string(),
                    solver_version: concat!("pass1_abi:", env!("CARGO_PKG_VERSION")).to_string(),
                    execution_mode: "static_check".to_string(),
                    logic: "N/A".to_string(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: None,
                    provenance: provs,
                    detail: Some(msg),
                }
                .violation(),
            );
        }
    }

    Ok((obligations, true))
}

/// Pass 1 structural & external `dxil.dll` validation for a DXIL module.
pub fn run_pass1_dxil(
    dxil: &DxilModule,
    dxil_path: Option<&Path>,
    explicit_dxil_dll: Option<&Path>,
    unit_id: &str,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, Option<DxilValidationReceipt>), PassError> {
    let resolved = sv_ir::ResolvedToolchain::resolve(
        None,
        &sv_ir::ToolOverrides {
            dxil_dll: explicit_dxil_dll.map(Path::to_owned),
            ..Default::default()
        },
    );
    run_pass1_dxil_with_tools(dxil, dxil_path, &resolved, None, unit_id, dispatcher)
}

pub fn run_pass1_dxil_with_tools(
    dxil: &DxilModule,
    dxil_path: Option<&Path>,
    tools: &sv_ir::ResolvedToolchain,
    timeout_ms: Option<u64>,
    unit_id: &str,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, Option<DxilValidationReceipt>), PassError> {
    let mut obligations = Vec::new();
    let vac_q = build_trivial_sat_vacuity_query(unit_id, "pass1.dxil");
    let vac = match UncheckedObligation::new("pass1", "pass1.dxil.vacuity", unit_id)
        .audit_empty_opaque([])
        .verify_vacuity(
            &VacuityCheckInput {
                unit_id: unit_id.to_string(),
                variant_id: unit_id.to_string(),
                contract: None,
                premise_sat_query: vac_q,
                host_verified: true,
                has_conditional_assumptions: false,
            },
            dispatcher,
        ) {
        Ok(v) => v,
        Err(Ok(fail)) => return Ok((vec![fail.into_receipt(vec![])], None)),
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    let mut errors = Vec::new();
    if dxil.entry_function().is_none() {
        errors.push(format!("DXIL missing entry function '{}'", dxil.entry_name));
    }
    if !is_valid_dxil_shader_model(&dxil.shader_model) {
        errors.push(format!(
            "DXIL shader model '{}' is not a valid Shader Model 6.x profile",
            dxil.shader_model
        ));
    }

    // Map createHandle/annotateHandle SSA IDs -> DXIL resource shape_kind so RawBuffer (11)
    // vs StructuredBuffer (12) are strictly distinguished.
    let mut unresolved = std::collections::BTreeSet::new();
    for func in dxil.functions.values() {
        let mut handle_shape = BTreeMap::new();
        let dynamic = func.heap_handles(&dxil.types);
        if let Some(meta) = &dxil.frontier {
            for inst in func.blocks.iter().flat_map(|b| &b.instructions) {
                if let (Some(id), DxilOp::Load { ptr }) = (inst.val_id, &inst.op) {
                    if let Some(binding) = meta.resource_globals.get(ptr) {
                        if let Some(r) = dxil.resources.iter().find(|r| {
                            r.resource_class == binding.class
                                && r.space == binding.space
                                && r.lower_bound == binding.register
                        }) {
                            handle_shape.insert(id, r.resource_kind());
                        }
                    }
                }
                if let (
                    Some(id),
                    DxilOp::Call {
                        dx_op_id: Some(160),
                        args,
                        ..
                    },
                ) = (inst.val_id, &inst.op)
                {
                    if let Some(k) = args.get(1).and_then(|a| handle_shape.get(a)).copied() {
                        handle_shape.insert(id, k);
                    }
                }
            }
        }
        for inst in func.blocks.iter().flat_map(|b| &b.instructions) {
            if let (
                Some(id),
                DxilOp::Call {
                    dx_op_id: Some(op @ (57 | 217)),
                    args,
                    ..
                },
            ) = (inst.val_id, &inst.op)
            {
                if let Some(r) = dxil.resource_for_handle(func, *op, args) {
                    handle_shape.insert(id, r.resource_kind());
                }
            }
        }
        loop {
            let size = handle_shape.len();
            for inst in func.blocks.iter().flat_map(|b| &b.instructions) {
                if let Some(id) = inst.val_id.filter(|v| dynamic.contains_key(v)) {
                    let shape = match &inst.op {
                        DxilOp::Call {
                            dx_op_id: Some(216),
                            args,
                            ..
                        } => func
                            .annotation_kind(args)
                            .filter(|k| (*k == 14) == dynamic[&id]),
                        DxilOp::Select {
                            true_val,
                            false_val,
                            ..
                        } => handle_shape
                            .get(true_val)
                            .filter(|k| Some(*k) == handle_shape.get(false_val))
                            .copied(),
                        DxilOp::Phi { incomings, .. } => incomings
                            .first()
                            .and_then(|(v, _)| handle_shape.get(v))
                            .filter(|k| {
                                incomings
                                    .iter()
                                    .all(|(v, _)| handle_shape.get(v) == Some(*k))
                            })
                            .copied(),
                        _ => None,
                    };
                    if let Some(k) = shape {
                        handle_shape.insert(id, k);
                    }
                    continue;
                }
                if let (
                    Some(id),
                    DxilOp::Call {
                        dx_op_id: Some(216),
                        args,
                        ..
                    },
                ) = (inst.val_id, &inst.op)
                {
                    if let Some(shape) = args.get(1).and_then(|v| handle_shape.get(v)).copied() {
                        if func.annotation_kind(args) == Some(shape) {
                            handle_shape.insert(id, shape);
                        } else {
                            unresolved.insert(format!(
                                "{}: annotation kind at v{id} disagrees with the binding",
                                func.name
                            ));
                        }
                    }
                }
            }
            if size == handle_shape.len() {
                break;
            }
        }
        // Check rawBufferLoad (139) / rawBufferStore (140) / bufferLoad (68) / bufferStore (69):
        // ONLY on RawBuffer / ByteAddressBuffer (shape_kind == 11) must arg[3] (elementOffset)
        // be undef (or 0). On StructuredBuffer (shape_kind == 12), elementOffset is a legal
        // struct-field byte offset.
        for blk in &func.blocks {
            for inst in &blk.instructions {
                if let DxilOp::Call {
                    dx_op_id: Some(op_id @ (68 | 69 | 139 | 140)),
                    args,
                    ..
                } = &inst.op
                {
                    let Some(shape) = args.get(1).and_then(|h| handle_shape.get(h)) else {
                        unresolved.insert(format!(
                            "{}: unresolved resource shape at dx.op.{op_id}",
                            func.name
                        ));
                        continue;
                    };
                    if *shape == 11
                        && !matches!(
                            args.get(3).and_then(|&v| func.local_values.get(v)),
                            Some(LlvmValue::Constant {
                                val: LlvmConst::Undef | LlvmConst::Null | LlvmConst::Int(0),
                                ..
                            })
                        )
                    {
                        errors.push(format!(
                            "dx.op.{op_id} requires an absent or zero RawBuffer elementOffset"
                        ));
                    }
                }
            }
        }
    }

    // External Windows Kits dxil.dll validation & signing check
    let val_receipt = if let Some(p) = dxil_path {
        let vr = validate_with_toolchain(p, dxil.container.is_retail_signed, tools, timeout_ms)?;
        if vr.validator_status == "valid"
            && vr.validated_input_sha256.as_ref() != Some(&dxil.container.container_sha256)
        {
            return Err(PassError::Config(
                "validated DXIL bytes differ from parsed artifact".into(),
            ));
        }
        if vr.validator_status == "invalid" {
            errors.push(format!(
                "external dxil.dll ({}) rejected container: {}",
                vr.dll_sha256,
                vr.diagnostics.join("; ")
            ));
        }
        Some(vr)
    } else {
        None
    };

    if let Some(vr) = val_receipt
        .as_ref()
        .filter(|r| r.validator_status == "timeout")
    {
        obligations.push(
            ObligationEvidence {
                pass_id: "pass1".into(),
                check_id: "pass1.dxil.validator".into(),
                solver: "dxil.dll".into(),
                solver_version: vr.validator_version.clone(),
                execution_mode: "external_validator".into(),
                logic: "N/A".into(),
                query_sha256: None,
                elapsed_ms: 0,
                counterexample: None,
                provenance: vec![],
                detail: Some(vr.diagnostics.join("; ")),
            }
            .timeout(),
        );
    }
    if val_receipt
        .as_ref()
        .is_none_or(|r| !matches!(r.validator_status.as_str(), "valid" | "invalid" | "timeout"))
    {
        obligations.push(
            ObligationEvidence {
                pass_id: "pass1".into(),
                check_id: "pass1.dxil.validator".into(),
                solver: "dxil.dll".into(),
                solver_version: "unavailable".into(),
                execution_mode: "skipped_unavailable".into(),
                logic: "N/A".into(),
                query_sha256: None,
                elapsed_ms: 0,
                counterexample: None,
                provenance: vec![],
                detail: Some("external DXIL validator unavailable".into()),
            }
            .not_executed(),
        );
    }
    if !unresolved.is_empty() {
        obligations.push(
            ObligationEvidence {
                pass_id: "pass1".into(),
                check_id: "pass1.dxil.resource_shape".into(),
                solver: "structural_static".into(),
                solver_version: "pass1_dxil".into(),
                execution_mode: "static_check".into(),
                logic: "N/A".into(),
                query_sha256: None,
                elapsed_ms: 0,
                counterexample: None,
                provenance: vec![],
                detail: Some(unresolved.into_iter().collect::<Vec<_>>().join(", ")),
            }
            .unknown(),
        );
    }
    if errors.is_empty() && obligations.is_empty() {
        let detail = if let Some(vr) = &val_receipt {
            format!(
                "model={}, entry={}, signed={}, dxil_dll_sha256={}, validator_status={}",
                dxil.shader_model,
                dxil.entry_name,
                dxil.container.is_retail_signed,
                vr.dll_sha256,
                vr.validator_status
            )
        } else {
            format!(
                "model={}, entry={}, signed={}",
                dxil.shader_model, dxil.entry_name, dxil.container.is_retail_signed
            )
        };
        let cert = UncheckedObligation::new("pass1", "pass1.dxil.structural", unit_id)
            .audit_empty_opaque([])
            .inherit_verified_vacuity(&vac, false)?
            .verify_structural(!errors.is_empty(), dispatcher, detail)?;
        obligations.push(cert);
    } else if !errors.is_empty() {
        obligations.push(
            ObligationEvidence {
                pass_id: "pass1".to_string(),
                check_id: "pass1.dxil.structural".to_string(),
                solver: "structural_static".to_string(),
                solver_version: concat!("pass1_dxil:", env!("CARGO_PKG_VERSION")).to_string(),
                execution_mode: "static_check".to_string(),
                logic: "N/A".to_string(),
                query_sha256: None,
                elapsed_ms: 0,
                counterexample: None,
                provenance: vec![],
                detail: Some(errors.join("; ")),
            }
            .violation(),
        );
    }

    Ok((obligations, val_receipt))
}

pub(crate) fn is_valid_dxil_shader_model(model: &str) -> bool {
    let mut parts = model.split('_');
    let (Some(stage), Some(major), Some(minor), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    let valid_stage = matches!(
        stage,
        "vs" | "ps" | "cs" | "gs" | "hs" | "ds" | "ms" | "as" | "lib"
    );
    valid_stage
        && major == "6"
        && minor.len() == 1
        && minor.as_bytes()[0].is_ascii_digit()
        && match stage {
            "ms" | "as" => minor >= "5",
            "lib" => minor >= "3",
            _ => true,
        }
}

pub(crate) fn unknown_shared_extent(
    pass: &str,
    check: &str,
    name: &str,
    provenance: Vec<ProvenanceEntry>,
) -> ObligationReceipt {
    ObligationEvidence {
        pass_id: pass.into(),
        check_id: check.into(),
        solver: "structural_static".into(),
        solver_version: env!("CARGO_PKG_VERSION").into(),
        execution_mode: "static_check".into(),
        logic: "N/A".into(),
        query_sha256: None,
        elapsed_ms: 0,
        counterexample: None,
        provenance,
        detail: Some(format!(
            "workgroup shared memory '{name}' has unknown extent or byte size"
        )),
    }
    .unknown()
}
