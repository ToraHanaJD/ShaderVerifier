use super::*;

type SharedShape = (IrType, Option<u64>, Option<u64>, Vec<u64>);

pub(super) fn describe_shared_type_dims(
    view: &SpirvModuleView,
    ty_id: u32,
) -> Result<SharedShape, SpirvError> {
    let mut dims = Vec::new();
    let mut cur = ty_id;
    let mut seen = BTreeSet::new();
    while let Some(SpirvType::Array {
        elem_id,
        len_const_id,
    }) = view.types.get(&cur)
    {
        if !seen.insert(cur) || seen.len() > 64 {
            return Err(SpirvError::Parse(
                "cyclic or excessively deep workgroup array".into(),
            ));
        }
        if matches!(view.types.get(elem_id), Some(SpirvType::Array { .. })) {
            if let Some(stride) = view.decorations.get(&cur).and_then(|d| d.array_stride) {
                if view.type_byte_size(*elem_id) != Some(u64::from(stride)) {
                    return Err(SpirvError::Parse(format!(
                        "padded workgroup array row in type %{cur}"
                    )));
                }
            }
        }
        let Some(len) = view.fixed_array_length(*len_const_id) else {
            if !dims.is_empty() || matches!(view.types.get(elem_id), Some(SpirvType::Array { .. }))
            {
                return Err(SpirvError::Parse(
                    "unknown multidimensional workgroup extent".into(),
                ));
            }
            return Ok((
                lower_type(view, *elem_id),
                None,
                view.type_byte_size(ty_id),
                Vec::new(),
            ));
        };
        if len == 0 {
            return Err(SpirvError::Parse("zero workgroup array extent".into()));
        }
        dims.push(len);
        cur = *elem_id;
    }
    if !dims.is_empty() {
        let total = dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d));
        return Ok((
            lower_type(view, cur),
            total,
            view.type_byte_size(ty_id),
            dims,
        ));
    }
    Ok(match view.types.get(&ty_id) {
        Some(SpirvType::RuntimeArray { elem_id }) => (
            lower_type(view, *elem_id),
            None,
            view.type_byte_size(ty_id),
            Vec::new(),
        ),
        _ => (
            lower_type(view, ty_id),
            Some(1),
            view.type_byte_size(ty_id),
            Vec::new(),
        ),
    })
}

pub(super) fn lower_shared_indices(
    shared_id: &str,
    indices: &[ValueRef],
    shared_dims: &BTreeMap<String, Vec<u64>>,
    synth_id: &mut u32,
    defined_in_fn: &mut BTreeSet<u32>,
    ir_insts: &mut Vec<IrInst>,
    prov_id: &Option<String>,
) -> Result<(ValueRef, Vec<u32>), SpirvError> {
    if let Some(dims) = shared_dims.get(shared_id) {
        if dims.is_empty() {
            return Ok((ValueRef::const_u32(0), constant_indices(indices.iter())?));
        }
        if indices.len() < dims.len() {
            return Err(SpirvError::Parse(format!(
                "partial multidimensional workgroup access to {shared_id}"
            )));
        }
        let total_u32 = dims
            .iter()
            .try_fold(1u32, |acc, &dim| acc.checked_mul(u32::try_from(dim).ok()?))
            .ok_or_else(|| {
                SpirvError::Parse(format!(
                    "workgroup array {shared_id} exceeds the BV32 index domain"
                ))
            })?;
        let u32_ty = Some(IrType::Int {
            width: 32,
            signed: false,
        });
        let mut flat = indices[0].clone();
        let mut any_oob: Option<ValueRef> = None;
        for (k, &dim_u64) in dims.iter().enumerate() {
            let dim_u32 = u32::try_from(dim_u64).map_err(|_| {
                SpirvError::Parse(format!("workgroup extent exceeds BV32 in {shared_id}"))
            })?;
            let dim_oob = push_synth(
                synth_id,
                defined_in_fn,
                ir_insts,
                Some(IrType::Bool),
                IrOp::ICmp {
                    pred: CmpPred::UGe,
                    lhs: indices[k].clone(),
                    rhs: ValueRef::const_u32(dim_u32),
                },
                None,
                prov_id,
            );
            any_oob = Some(match any_oob {
                None => dim_oob,
                Some(prev) => push_synth(
                    synth_id,
                    defined_in_fn,
                    ir_insts,
                    Some(IrType::Bool),
                    IrOp::LogicalOr {
                        lhs: prev,
                        rhs: dim_oob,
                    },
                    None,
                    prov_id,
                ),
            });
            if k > 0 {
                let scaled = push_synth(
                    synth_id,
                    defined_in_fn,
                    ir_insts,
                    u32_ty.clone(),
                    IrOp::IMul {
                        lhs: flat,
                        rhs: ValueRef::const_u32(dim_u32),
                    },
                    None,
                    prov_id,
                );
                flat = push_synth(
                    synth_id,
                    defined_in_fn,
                    ir_insts,
                    u32_ty.clone(),
                    IrOp::IAdd {
                        lhs: scaled,
                        rhs: indices[k].clone(),
                    },
                    None,
                    prov_id,
                );
            }
        }
        let guarded = if let Some(oob) = any_oob {
            push_synth(
                synth_id,
                defined_in_fn,
                ir_insts,
                u32_ty,
                IrOp::Select {
                    cond: oob,
                    true_val: ValueRef::const_u32(total_u32),
                    false_val: flat,
                },
                None,
                prov_id,
            )
        } else {
            flat
        };
        let mem = constant_indices(indices.iter().skip(dims.len()))?;
        return Ok((guarded, mem));
    }
    let idx = indices
        .first()
        .cloned()
        .unwrap_or_else(|| ValueRef::const_u32(0));
    let mem = constant_indices(indices.iter().skip(1))?;
    Ok((idx, mem))
}

fn step_ir_type(ty: &IrType, const_idx: u32) -> Option<IrType> {
    match ty {
        IrType::Vector { elem, len } if const_idx < *len => Some(elem.as_ref().clone()),
        IrType::Array { elem, len, .. } if len.is_none_or(|n| u64::from(const_idx) < n) => {
            Some(elem.as_ref().clone())
        }
        IrType::Struct { fields, .. } => fields.get(const_idx as usize).cloned(),
        _ => None,
    }
}

/// Enumerate the complete paths through one small dynamic array or vector.
fn local_dynamic_paths(
    full: &IrType,
    indices: &[ValueRef],
) -> Option<(ValueRef, Vec<Vec<u32>>, IrType)> {
    let mut ty = full.clone();
    let mut dynamic = None;
    let mut path = Vec::with_capacity(indices.len());
    for (pos, index) in indices.iter().enumerate() {
        let component = if let Some(k) = value_ref_const_u32(index) {
            k
        } else {
            if dynamic.is_some() {
                return None;
            }
            let len = match &ty {
                IrType::Array { len: Some(n), .. } => *n,
                IrType::Vector { len, .. } => u64::from(*len),
                _ => return None,
            };
            if !(1..=16).contains(&len) {
                return None;
            }
            dynamic = Some((pos, index.clone(), len as u32));
            0
        };
        ty = step_ir_type(&ty, component)?;
        path.push(component);
    }
    let (pos, index, count) = dynamic?;
    let paths = (0..count)
        .map(|k| {
            let mut p = path.clone();
            p[pos] = k;
            p
        })
        .collect();
    Some((index, paths, ty))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_local_dynamic_load(
    slot_id: &str,
    full_ty: &IrType,
    result_ty: &IrType,
    indices: &[ValueRef],
    synth_id: &mut u32,
    defined_in_fn: &mut BTreeSet<u32>,
    ir_insts: &mut Vec<IrInst>,
    prov_id: &Option<String>,
) -> Option<IrOp> {
    let (dyn_idx, paths, leaf_ty) = local_dynamic_paths(full_ty, indices)?;
    if &leaf_ty != result_ty {
        return None;
    }
    let loaded = push_synth(
        synth_id,
        defined_in_fn,
        ir_insts,
        Some(full_ty.clone()),
        IrOp::LoadResource {
            resource_id: slot_id.to_string(),
            index: ValueRef::const_u32(0),
            component: None,
            bounds_checked: true,
        },
        None,
        prov_id,
    );
    let mut acc = ValueRef::Undef {
        ty: leaf_ty.clone(),
    };
    for (k, path) in paths.into_iter().enumerate().rev() {
        let item = push_synth(
            synth_id,
            defined_in_fn,
            ir_insts,
            Some(leaf_ty.clone()),
            IrOp::CompositeExtract {
                composite: loaded.clone(),
                indices: path,
            },
            None,
            prov_id,
        );
        let eq = push_synth(
            synth_id,
            defined_in_fn,
            ir_insts,
            Some(IrType::Bool),
            IrOp::ICmp {
                pred: CmpPred::Eq,
                lhs: dyn_idx.clone(),
                rhs: ValueRef::const_u32(k as u32),
            },
            None,
            prov_id,
        );
        acc = push_synth(
            synth_id,
            defined_in_fn,
            ir_insts,
            Some(leaf_ty.clone()),
            IrOp::Select {
                cond: eq,
                true_val: item,
                false_val: acc,
            },
            None,
            prov_id,
        );
    }
    Some(IrOp::Copy { src: acc })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_local_dynamic_store(
    slot_id: &str,
    full_ty: &IrType,
    indices: &[ValueRef],
    val_ref: &ValueRef,
    synth_id: &mut u32,
    defined_in_fn: &mut BTreeSet<u32>,
    ir_insts: &mut Vec<IrInst>,
    prov_id: &Option<String>,
) -> Option<IrOp> {
    let (dyn_idx, paths, leaf_ty) = local_dynamic_paths(full_ty, indices)?;
    let cur = push_synth(
        synth_id,
        defined_in_fn,
        ir_insts,
        Some(full_ty.clone()),
        IrOp::LoadResource {
            resource_id: slot_id.to_string(),
            index: ValueRef::const_u32(0),
            component: None,
            bounds_checked: true,
        },
        None,
        prov_id,
    );
    let mut rebuilt = cur.clone();
    for (k, path) in paths.into_iter().enumerate() {
        let old_k = push_synth(
            synth_id,
            defined_in_fn,
            ir_insts,
            Some(leaf_ty.clone()),
            IrOp::CompositeExtract {
                composite: cur.clone(),
                indices: path.clone(),
            },
            None,
            prov_id,
        );
        let eq = push_synth(
            synth_id,
            defined_in_fn,
            ir_insts,
            Some(IrType::Bool),
            IrOp::ICmp {
                pred: CmpPred::Eq,
                lhs: dyn_idx.clone(),
                rhs: ValueRef::const_u32(k as u32),
            },
            None,
            prov_id,
        );
        let updated_k = push_synth(
            synth_id,
            defined_in_fn,
            ir_insts,
            Some(leaf_ty.clone()),
            IrOp::Select {
                cond: eq,
                true_val: val_ref.clone(),
                false_val: old_k,
            },
            None,
            prov_id,
        );
        rebuilt = push_synth(
            synth_id,
            defined_in_fn,
            ir_insts,
            Some(full_ty.clone()),
            IrOp::CompositeInsert {
                composite: rebuilt,
                indices: path,
                value: updated_k,
            },
            None,
            prov_id,
        );
    }
    Some(IrOp::StoreResource {
        resource_id: slot_id.to_string(),
        index: ValueRef::const_u32(0),
        component: None,
        write_mask: 0xf,
        value: rebuilt,
    })
}

#[cfg(test)]
mod scalability_checks {
    use super::*;

    #[test]
    fn padded_rows_cannot_be_interpreted_as_uniform_leaf_stride() {
        use rspirv::{
            binary::Assemble,
            dr::{Builder, Operand},
            spirv::*,
        };
        for (stride, ok) in [(16, true), (32, false)] {
            let mut b = Builder::new();
            b.set_version(1, 3);
            b.capability(Capability::Shader);
            b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
            let word = b.type_int(32, 0);
            let four = b.constant_bit32(word, 4);
            let row = b.type_array(word, four);
            let grid = b.type_array(row, four);
            b.decorate(
                grid,
                Decoration::ArrayStride,
                [Operand::LiteralBit32(stride)],
            );
            let void = b.type_void();
            let sig = b.type_function(void, []);
            let e = b
                .begin_function(void, None, FunctionControl::NONE, sig)
                .unwrap();
            b.begin_block(None).unwrap();
            b.ret().unwrap();
            b.end_function().unwrap();
            b.entry_point(ExecutionModel::GLCompute, e, "main", []);
            b.execution_mode(e, ExecutionMode::LocalSize, [1, 1, 1]);
            let bytes = b
                .module()
                .assemble()
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            let view = SpirvModuleView::from_bytes(&bytes).unwrap();
            assert_eq!(describe_shared_type_dims(&view, grid).is_ok(), ok);
        }
    }

    #[test]
    fn multidimensional_bounds_must_fit_the_flat_index() {
        let mut ids = BTreeSet::new();
        let mut next = 100;
        for (dims, ranks, accepted) in [
            (vec![4, 4], 2, true),
            (vec![4, 4], 1, false),
            (vec![65536, 65536], 2, false),
        ] {
            let sizes = BTreeMap::from([("tile".into(), dims)]);
            let result = lower_shared_indices(
                "tile",
                &vec![ValueRef::const_u32(0); ranks],
                &sizes,
                &mut next,
                &mut ids,
                &mut Vec::new(),
                &None,
            );
            assert_eq!(result.is_ok(), accepted);
        }
    }

    #[test]
    fn dynamic_store_preserves_the_static_prefix_and_suffix() {
        let scalar = IrType::Int {
            width: 32,
            signed: false,
        };
        let pair = IrType::Vector {
            elem: Box::new(scalar.clone()),
            len: 2,
        };
        let array = IrType::Array {
            elem: Box::new(pair),
            len: Some(3),
            stride: None,
        };
        let ty = IrType::Struct {
            name: None,
            fields: vec![scalar, array],
        };
        let mut insts = Vec::new();
        let mut ids = BTreeSet::new();
        let mut next = 100;
        for (suffix, accepted) in [(0, true), (1, true), (2, false)] {
            let idx = [
                ValueRef::const_u32(1),
                ValueRef::ssa("index"),
                ValueRef::const_u32(suffix),
            ];
            let op = lower_local_dynamic_store(
                "slot",
                &ty,
                &idx,
                &ValueRef::const_u32(42),
                &mut next,
                &mut ids,
                &mut insts,
                &None,
            );
            assert_eq!(op.is_some(), accepted);
        }
    }
}
