//! Check the complete SPIR-V operand signature before attaching wave semantics.
use super::*;
use rspirv::{
    dr::Operand,
    spirv::{GroupOperation, Scope},
};

fn ballot(t: &IrType) -> bool {
    matches!(t,IrType::Vector { elem,len:4 } if matches!(**elem,IrType::Int{width:32,..}))
}

// The second result requests the final modular addition of an inclusive scan.
pub(super) fn classify(
    view: &SpirvModuleView,
    i: &Instruction,
    types: &BTreeMap<u32, u32>,
) -> Option<(WaveIntrinsic, bool)> {
    use GroupOperation::{ExclusiveScan, InclusiveScan, Reduce};
    use Op::{
        GroupNonUniformAll, GroupNonUniformAny, GroupNonUniformBallot,
        GroupNonUniformBallotBitCount, GroupNonUniformBitwiseAnd, GroupNonUniformBitwiseOr,
        GroupNonUniformBitwiseXor, GroupNonUniformBroadcast, GroupNonUniformBroadcastFirst,
        GroupNonUniformElect, GroupNonUniformIAdd, GroupNonUniformSMax, GroupNonUniformSMin,
        GroupNonUniformShuffle, GroupNonUniformUMax, GroupNonUniformUMin,
    };
    use Operand::{IdRef, IdScope};
    use WaveIntrinsic::*;
    let [IdScope(scope), rest @ ..] = i.operands.as_slice() else {
        return None;
    };
    if view.const_u64(*scope)? != Scope::Subgroup as u64 {
        return None;
    }
    let ty = |id: &u32| Some(lower_type(view, *types.get(id)?));
    let result = lower_type(view, i.result_type?);
    let word = |t: &IrType| matches!(t, IrType::Int { width: 32, .. });
    let integer = matches!(
        result,
        IrType::Int {
            width: 16 | 32 | 64,
            ..
        }
    );
    let scalar = integer
        || matches!(
            result,
            IrType::Bool
                | IrType::Float {
                    width: 16 | 32 | 64
                }
        );
    let op = i.class.opcode;
    let kind = match (op, rest) {
        (Op::GroupNonUniformQuadSwap, [IdRef(v), IdRef(dir)])
            if scalar && ty(v)? == result && word(&ty(dir)?) =>
        {
            match view.const_u64(*dir)? {
                0 => QuadReadAcrossX,
                1 => QuadReadAcrossY,
                2 => QuadReadAcrossDiagonal,
                _ => return None,
            }
        }
        (Op::GroupNonUniformQuadBroadcast, [IdRef(v), IdRef(idx)])
            if scalar && ty(v)? == result && word(&ty(idx)?) =>
        {
            QuadReadLaneAt
        }
        (GroupNonUniformElect, []) if result == IrType::Bool => IsFirst,
        (GroupNonUniformAny | GroupNonUniformAll, [IdRef(v)])
            if result == IrType::Bool && ty(v)? == result =>
        {
            if op == GroupNonUniformAny {
                Any
            } else {
                All
            }
        }
        (GroupNonUniformBallot, [IdRef(v)]) if ballot(&result) && ty(v)? == IrType::Bool => Ballot,
        (GroupNonUniformBroadcastFirst, [IdRef(v)]) if scalar && ty(v)? == result => ReadFirst,
        (GroupNonUniformBroadcast, [IdRef(v), IdRef(idx)])
            if scalar && ty(v)? == result && word(&ty(idx)?) =>
        {
            ReadAt
        }
        // Naga emits a shuffle for WGSL broadcast on SPIR-V 1.3.
        // Only a fixed index supplies the same uniform-lane guarantee.
        (GroupNonUniformShuffle, [IdRef(v), IdRef(idx)])
            if scalar && ty(v)? == result && word(&ty(idx)?) && view.const_u64(*idx).is_some() =>
        {
            ReadAt
        }
        (GroupNonUniformBallotBitCount, [Operand::GroupOperation(mode), IdRef(v)])
            if word(&result) && ballot(&ty(v)?) =>
        {
            match mode {
                Reduce => BallotBitCount,
                ExclusiveScan => BallotPrefixBitCount,
                InclusiveScan => BallotInclusiveBitCount,
                _ => return None,
            }
        }
        (Op::GroupNonUniformFAdd, [Operand::GroupOperation(Reduce), IdRef(v)])
            if matches!(result, IrType::Float { width: 32 }) && ty(v)? == result =>
        {
            FSum
        }
        (_, [Operand::GroupOperation(mode), IdRef(v)]) if integer && ty(v)? == result => {
            match (op, mode) {
                (GroupNonUniformIAdd, Reduce) => Sum,
                (GroupNonUniformIAdd, ExclusiveScan) => PrefixSum,
                (GroupNonUniformIAdd, InclusiveScan) => return Some((PrefixSum, true)),
                (GroupNonUniformSMin, Reduce) => SMin,
                (GroupNonUniformSMax, Reduce) => SMax,
                (GroupNonUniformUMin, Reduce) => UMin,
                (GroupNonUniformUMax, Reduce) => UMax,
                (GroupNonUniformBitwiseAnd, Reduce) => And,
                (GroupNonUniformBitwiseOr, Reduce) => Or,
                (GroupNonUniformBitwiseXor, Reduce) => Xor,
                _ => return None,
            }
        }
        _ => return None,
    };
    Some((kind, false))
}

// The GLSL entry stub has a single void tail call after copying the input
// interface. SPIR-V IDs are module-wide. Preserve all CFG edges of the body.
fn inline_tail(functions: &mut [IrFunction]) {
    let Some(entry) = functions.iter().position(|f| f.is_entry) else {
        return;
    };
    let f = &functions[entry];
    let Some(last) = f.blocks.last() else { return };
    if !matches!(last.terminator, IrTerminator::Return { value: None })
        || !f
            .blocks
            .windows(2)
            .all(|p| matches!(&p[0].terminator,IrTerminator::Branch{target} if target==&p[1].id))
    {
        return;
    }
    let Some(IrOp::Call { callee, args }) = last.instructions.last().map(|i| &i.op) else {
        return;
    };
    let Some(body) = functions.iter().find(|g| {
        g.id == *callee && !g.is_entry && g.params.is_empty() && g.return_type == IrType::Void
    }) else {
        return;
    };
    if !args.is_empty()
        || !body
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|i| matches!(i.op, IrOp::WaveOp { .. }))
    {
        return;
    }
    let Some(head) = body.blocks.first() else {
        return;
    };
    if !head.phis.is_empty() {
        return;
    }
    let target = head.id.clone();
    let blocks = body.blocks.clone();
    let entry = &mut functions[entry];
    if let Some(tail) = entry.blocks.last_mut() {
        tail.instructions.pop();
        tail.terminator = IrTerminator::Branch { target };
        entry.blocks.extend(blocks);
    }
}

// For complete register stores, merge incoming SSA definitions at joins.
// A missing predecessor, partial store or unknown call invalidates the copy.
// Loop-carried registers intentionally have no forward proof.
pub(super) fn entry_wrapper(functions: &mut [IrFunction], resources: &[ResourceDecl]) {
    inline_tail(functions);
    let Some(entry) = functions.iter_mut().find(|f| f.is_entry) else {
        return;
    };
    if !entry
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .any(|i| matches!(i.op, IrOp::WaveOp { .. }))
    {
        return;
    }
    let private: BTreeMap<_, _> = resources
        .iter()
        .filter(|r| r.kind == ResourceKind::Other && r.set_or_space == 99)
        .map(|r| (r.id.as_str(), r))
        .collect();
    if private.is_empty() {
        return;
    }
    // A scalar store to component zero must not be promoted as a vector.
    let types: BTreeMap<_, _> = entry
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter_map(|i| Some((i.result.clone()?, i.ty.clone()?)))
        .collect();
    let mut incoming: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for b in &entry.blocks {
        for t in b.terminator.targets() {
            incoming
                .entry(t.to_owned())
                .or_default()
                .insert(b.id.clone());
        }
    }
    let mut exits: BTreeMap<String, BTreeMap<String, ValueRef>> = BTreeMap::new();
    for b in &mut entry.blocks {
        let mut values = BTreeMap::new();
        if let Some(preds) = incoming.get(&b.id) {
            if let Some(first) = preds.first().and_then(|pred| exits.get(pred)) {
                for (slot, v) in first {
                    let Some(inputs) = preds
                        .iter()
                        .map(|block| {
                            Some(PhiIncoming {
                                block: block.clone(),
                                value: exits.get(block)?.get(slot)?.clone(),
                            })
                        })
                        .collect::<Option<Vec<_>>>()
                    else {
                        continue;
                    };
                    let value = if inputs.iter().all(|p| p.value == *v) {
                        v.clone()
                    } else {
                        let result = format!("private_{}_{}", b.id, slot);
                        b.phis.push(PhiNode {
                            result: result.clone(),
                            ty: private[slot.as_str()].ty.clone(),
                            incomings: inputs,
                            provenance_id: None,
                        });
                        ValueRef::ssa(result)
                    };
                    values.insert(slot.clone(), value);
                }
            }
        }
        for i in &mut b.instructions {
            match &i.op {
                IrOp::StoreResource {
                    resource_id,
                    index,
                    value,
                    component,
                    write_mask,
                    ..
                } if private.contains_key(resource_id.as_str()) => {
                    values.remove(resource_id);
                    if component.is_none()
                        && *write_mask == 15
                        && value_ref_const_u32(index) == Some(0)
                        && match value {
                            ValueRef::Ssa { id } => {
                                types.get(id) == Some(&private[resource_id.as_str()].ty)
                            }
                            ValueRef::Undef { .. } => false,
                            _ => matches!(
                                private[resource_id.as_str()].ty,
                                IrType::Int { .. } | IrType::Bool | IrType::Float { .. }
                            ),
                        }
                    {
                        values.insert(resource_id.clone(), value.clone());
                    }
                }
                IrOp::LoadResource {
                    resource_id,
                    index,
                    component: None,
                    ..
                } => {
                    if let (Some(v), Some(r), Some(k)) = (
                        values.get(resource_id),
                        private.get(resource_id.as_str()),
                        value_ref_const_u32(index),
                    ) {
                        if i.ty.as_ref() == Some(&r.ty) && k == 0 {
                            i.op = IrOp::Copy { src: v.clone() };
                        } else if matches!(&r.ty,IrType::Vector{elem,len} if k<*len && Some(elem.as_ref())==i.ty.as_ref())
                        {
                            i.op = IrOp::CompositeExtract {
                                composite: v.clone(),
                                indices: vec![k],
                            };
                        }
                    }
                }
                IrOp::Call { .. }
                | IrOp::Opaque {
                    has_side_effects: true,
                    ..
                } => values.clear(),
                _ => {}
            }
        }
        if !b.terminator.targets().is_empty() {
            exits.insert(b.id.clone(), values);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rspirv::{binary::Assemble, dr::Builder, spirv::*};

    #[test]
    fn subgroup_signatures_and_modular_inclusive_scan() {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.capability(Capability::GroupNonUniformArithmetic);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let uint = b.type_int(32, 0);
        let vec = b.type_vector(uint, 2);
        let scalar = b.type_float(32, None);
        let x = b.constant_bit32(uint, u32::MAX);
        let pair = b.constant_composite(vec, [x, x]);
        let f = b.constant_bit32(scalar, 1f32.to_bits());
        let group = b.constant_bit32(uint, 2);
        let sub = b.constant_bit32(uint, 3);
        let variable = b.spec_constant_bit32(uint, 3);
        let void = b.type_void();
        let sig = b.type_function(void, []);
        let entry = b
            .begin_function(void, None, FunctionControl::NONE, sig)
            .unwrap();
        b.begin_block(None).unwrap();
        let sum = b
            .group_non_uniform_i_add(uint, None, sub, GroupOperation::InclusiveScan, x, None)
            .unwrap();
        for scope in [group, variable, sum] {
            b.group_non_uniform_i_add(uint, None, scope, GroupOperation::Reduce, x, None)
                .unwrap();
        }
        b.group_non_uniform_i_add(vec, None, sub, GroupOperation::Reduce, pair, None)
            .unwrap();
        b.group_non_uniform_i_add(
            uint,
            None,
            sub,
            GroupOperation::ClusteredReduce,
            x,
            Some(group),
        )
        .unwrap();
        b.group_non_uniform_f_add(scalar, None, sub, GroupOperation::Reduce, f, None)
            .unwrap();
        b.group_non_uniform_f_add(scalar, None, sub, GroupOperation::ExclusiveScan, f, None)
            .unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(rspirv::spirv::ExecutionModel::GLCompute, entry, "main", []);
        b.execution_mode(entry, ExecutionMode::LocalSize, [32, 1, 1]);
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
                unit_id: "scope".into(),
                entry_name: None,
                fp_mode_override: None,
            },
        )
        .unwrap();
        let items = &ir.entry_function().unwrap().blocks[0].instructions;
        let n = items
            .iter()
            .position(|i| {
                matches!(
                    i.op,
                    IrOp::WaveOp {
                        intrinsic: Some(WaveIntrinsic::PrefixSum),
                        ..
                    }
                )
            })
            .unwrap();
        assert!(
            matches!(&items[n+1].op,IrOp::IAdd{lhs:ValueRef::Ssa{id},rhs:ValueRef::ConstInt{width:32,value:4294967295,..}} if Some(id)==items[n].result.as_ref())
        );
        assert_eq!(items[n + 1].result, Some(format!("v{sum}")));
        assert!(items.iter().any(|i| matches!(
            i.op,
            IrOp::WaveOp {
                intrinsic: Some(WaveIntrinsic::FSum),
                ..
            }
        )));
        assert_eq!(
            items
                .iter()
                .filter(|i| matches!(
                    i.op,
                    IrOp::WaveOp {
                        intrinsic: None,
                        ..
                    }
                ))
                .count(),
            6
        );
    }

    #[test]
    fn integer_atomic_operand_layouts() {
        use Operand::*;
        let payload = |op, tail: &[u32]| {
            let mut args = vec![IdRef(1), IdScope(2), IdMemorySemantics(3)];
            if matches!(
                op,
                Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak
            ) {
                args.push(IdMemorySemantics(4))
            }
            args.extend(tail.iter().copied().map(IdRef));
            atomic_payload(&Instruction::new(op, None, None, args), ValueRef::const_u32)
        };
        for op in [Op::AtomicLoad, Op::AtomicIIncrement, Op::AtomicIDecrement] {
            assert_eq!(payload(op, &[]).unwrap(), (None, None));
        }
        for op in [
            Op::AtomicStore,
            Op::AtomicExchange,
            Op::AtomicIAdd,
            Op::AtomicISub,
            Op::AtomicSMin,
            Op::AtomicUMin,
            Op::AtomicSMax,
            Op::AtomicUMax,
            Op::AtomicAnd,
            Op::AtomicOr,
            Op::AtomicXor,
        ] {
            assert_eq!(
                payload(op, &[5]).unwrap(),
                (Some(ValueRef::const_u32(5)), None)
            );
        }
        for op in [Op::AtomicCompareExchange, Op::AtomicCompareExchangeWeak] {
            assert_eq!(
                payload(op, &[5, 6]).unwrap(),
                (Some(ValueRef::const_u32(5)), Some(ValueRef::const_u32(6)))
            );
            assert!(payload(op, &[5]).is_err());
        }
    }
}
