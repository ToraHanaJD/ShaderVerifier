use super::*;

fn signed_literal(value: i64, width: u16) -> Option<(i64, i64, i64)> {
    let shift = 64u32.checked_sub(u32::from(width))?;
    (shift < 64).then(|| {
        (
            (value << shift) >> shift,
            i64::MIN >> shift,
            i64::MAX >> shift,
        )
    })
}

fn clamp_bounds_ordered(lo: &ValueRef, hi: &ValueRef, width: u16, signed: bool) -> bool {
    if lo == hi {
        return true;
    }
    let bounds = |v: &ValueRef| match v {
        ValueRef::ConstInt { value, .. } => signed_literal(*value, width).map(|(x, min, max)| {
            if signed {
                (i128::from(x), i128::from(min), i128::from(max))
            } else {
                let mask = (1i128 << width) - 1;
                (i128::from(x) & mask, 0, mask)
            }
        }),
        _ => None,
    };
    match (bounds(lo), bounds(hi)) {
        (Some((a, _, _)), Some((b, _, _))) => a <= b,
        (Some((a, min, _)), _) => a == min,
        (_, Some((b, _, max))) => b == max,
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_glsl_int_scalar(
    ext_op: u32,
    no_signed_wrap: bool,
    width: u16,
    signed: bool,
    args: &[ValueRef],
    synth_id: &mut u32,
    defined_in_fn: &mut BTreeSet<u32>,
    ir_insts: &mut Vec<IrInst>,
    prov_id: &Option<String>,
) -> Option<ValueRef> {
    let i_ty = Some(IrType::Int { width, signed });
    if ext_op == 5
        && no_signed_wrap
        && !matches!(args.first(), Some(ValueRef::ConstInt { value, .. })
        if signed_literal(*value, width).is_some_and(|(x, min, _)| x != min))
    {
        return Some(push_synth(
            synth_id,
            defined_in_fn,
            ir_insts,
            i_ty,
            IrOp::Opaque {
                op_name: "GLSL.SAbs".into(),
                reason: "NoSignedWrap SAbs may overflow at INT_MIN".into(),
                operands: args.to_vec(),
                has_side_effects: false,
            },
            None,
            prov_id,
        ));
    }
    let const_i = |v: i64| ValueRef::ConstInt {
        value: v,
        width,
        signed,
    };
    let mut cmp_select = |pred: CmpPred, a: ValueRef, b: ValueRef| -> ValueRef {
        let c = push_synth(
            synth_id,
            defined_in_fn,
            ir_insts,
            Some(IrType::Bool),
            IrOp::ICmp {
                pred,
                lhs: a.clone(),
                rhs: b.clone(),
            },
            None,
            prov_id,
        );
        push_synth(
            synth_id,
            defined_in_fn,
            ir_insts,
            i_ty.clone(),
            IrOp::Select {
                cond: c,
                true_val: a,
                false_val: b,
            },
            None,
            prov_id,
        )
    };
    match ext_op {
        5 => {
            // SAbs(x) = x < 0 ? 0 - x : x
            let x = args.first()?.clone();
            let neg = push_synth(
                synth_id,
                defined_in_fn,
                ir_insts,
                i_ty.clone(),
                IrOp::ISub {
                    lhs: const_i(0),
                    rhs: x.clone(),
                },
                None,
                prov_id,
            );
            let is_neg = push_synth(
                synth_id,
                defined_in_fn,
                ir_insts,
                Some(IrType::Bool),
                IrOp::ICmp {
                    pred: CmpPred::SLt,
                    lhs: x.clone(),
                    rhs: const_i(0),
                },
                None,
                prov_id,
            );
            Some(push_synth(
                synth_id,
                defined_in_fn,
                ir_insts,
                i_ty,
                IrOp::Select {
                    cond: is_neg,
                    true_val: neg,
                    false_val: x,
                },
                None,
                prov_id,
            ))
        }
        7 => {
            // SSign(x) = x < 0 ? -1 : (x > 0 ? 1 : 0)
            let x = args.first()?.clone();
            let is_pos = push_synth(
                synth_id,
                defined_in_fn,
                ir_insts,
                Some(IrType::Bool),
                IrOp::ICmp {
                    pred: CmpPred::SGt,
                    lhs: x.clone(),
                    rhs: const_i(0),
                },
                None,
                prov_id,
            );
            let pos_or_zero = push_synth(
                synth_id,
                defined_in_fn,
                ir_insts,
                i_ty.clone(),
                IrOp::Select {
                    cond: is_pos,
                    true_val: const_i(1),
                    false_val: const_i(0),
                },
                None,
                prov_id,
            );
            let is_neg = push_synth(
                synth_id,
                defined_in_fn,
                ir_insts,
                Some(IrType::Bool),
                IrOp::ICmp {
                    pred: CmpPred::SLt,
                    lhs: x,
                    rhs: const_i(0),
                },
                None,
                prov_id,
            );
            Some(push_synth(
                synth_id,
                defined_in_fn,
                ir_insts,
                i_ty,
                IrOp::Select {
                    cond: is_neg,
                    true_val: const_i(-1),
                    false_val: pos_or_zero,
                },
                None,
                prov_id,
            ))
        }
        38 => Some(cmp_select(
            CmpPred::ULt,
            args.first()?.clone(),
            args.get(1)?.clone(),
        )),
        39 => Some(cmp_select(
            CmpPred::SLt,
            args.first()?.clone(),
            args.get(1)?.clone(),
        )),
        41 => Some(cmp_select(
            CmpPred::UGt,
            args.first()?.clone(),
            args.get(1)?.clone(),
        )),
        42 => Some(cmp_select(
            CmpPred::SGt,
            args.first()?.clone(),
            args.get(1)?.clone(),
        )),
        44 | 45 => {
            let x = args.first()?;
            let lo = args.get(1)?;
            let hi = args.get(2)?;
            let (gt, lt) = if ext_op == 45 {
                (CmpPred::SGt, CmpPred::SLt)
            } else {
                (CmpPred::UGt, CmpPred::ULt)
            };
            let lower = cmp_select(gt, x.clone(), lo.clone());
            let clamped = cmp_select(lt, lower, hi.clone());
            if clamp_bounds_ordered(lo, hi, width, ext_op == 45) {
                return Some(clamped);
            }
            // A reversed pair of bounds yields poison, even when min(max(x, lo), hi) is concrete.
            let reversed = push_synth(
                synth_id,
                defined_in_fn,
                ir_insts,
                Some(IrType::Bool),
                IrOp::ICmp {
                    pred: gt,
                    lhs: lo.clone(),
                    rhs: hi.clone(),
                },
                None,
                prov_id,
            );
            let poison = push_synth(
                synth_id,
                defined_in_fn,
                ir_insts,
                i_ty.clone(),
                IrOp::Opaque {
                    op_name: "GLSL.Clamp".into(),
                    reason: "reversed integer clamp bounds".into(),
                    operands: vec![lo.clone(), hi.clone()],
                    has_side_effects: false,
                },
                None,
                prov_id,
            );
            Some(push_synth(
                synth_id,
                defined_in_fn,
                ir_insts,
                i_ty,
                IrOp::Select {
                    cond: reversed,
                    true_val: poison,
                    false_val: clamped,
                },
                None,
                prov_id,
            ))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_lower_glsl_int_ext(
    view: &SpirvModuleView,
    rid: u32,
    ext_op: u32,
    res_ty: &IrType,
    operands: &[rspirv::dr::Operand],
    synth_id: &mut u32,
    defined_in_fn: &mut BTreeSet<u32>,
    ir_insts: &mut Vec<IrInst>,
    prov_id: &Option<String>,
) -> bool {
    let Some(ids) = operands
        .iter()
        .map(|o| op_id(Some(o)))
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let args: Vec<_> = ids.iter().map(|&id| resolve_value_ref(view, id)).collect();
    let nowrap = view.decorations.get(&rid).is_some_and(|d| d.no_signed_wrap);
    match res_ty {
        IrType::Int { width, signed } => {
            let Some(val) = lower_glsl_int_scalar(
                ext_op,
                nowrap,
                *width,
                *signed,
                &args,
                synth_id,
                defined_in_fn,
                ir_insts,
                prov_id,
            ) else {
                return false;
            };
            defined_in_fn.insert(rid);
            ir_insts.push(IrInst {
                result: Some(format!("v{rid}")),
                ty: Some(res_ty.clone()),
                op: IrOp::Copy { src: val },
                fp_flags: None,
                provenance_id: prov_id.clone(),
            });
            true
        }
        IrType::Vector { elem, len } if *len >= 2 && *len <= 16 => {
            let IrType::Int { width, signed } = elem.as_ref() else {
                return false;
            };
            let mut out_lanes = Vec::with_capacity(*len as usize);
            for lane in 0..*len {
                let mut lane_args = Vec::with_capacity(args.len());
                for (&id, a) in ids.iter().zip(&args) {
                    if let Some(SpirvConst::Composite(elements)) = view.constants.get(&id) {
                        let Some(&element) = elements.get(lane as usize) else {
                            return false;
                        };
                        lane_args.push(resolve_value_ref(view, element));
                        continue;
                    }
                    lane_args.push(push_synth(
                        synth_id,
                        defined_in_fn,
                        ir_insts,
                        Some(elem.as_ref().clone()),
                        IrOp::CompositeExtract {
                            composite: a.clone(),
                            indices: vec![lane],
                        },
                        None,
                        prov_id,
                    ));
                }
                let Some(val) = lower_glsl_int_scalar(
                    ext_op,
                    nowrap,
                    *width,
                    *signed,
                    &lane_args,
                    synth_id,
                    defined_in_fn,
                    ir_insts,
                    prov_id,
                ) else {
                    return false;
                };
                out_lanes.push(val);
            }
            defined_in_fn.insert(rid);
            ir_insts.push(IrInst {
                result: Some(format!("v{rid}")),
                ty: Some(res_ty.clone()),
                op: IrOp::CompositeConstruct {
                    elements: out_lanes,
                },
                fp_flags: None,
                provenance_id: prov_id.clone(),
            });
            true
        }
        _ => false,
    }
}
