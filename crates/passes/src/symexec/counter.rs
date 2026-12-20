//! Sufficient conditions for a workgroup append rank. Check the complete
//! entry CFG, including writes lexically after the add and untaken arms.
use super::*;

fn literal(v: &ValueRef, n: i64) -> bool {
    matches!(v, ValueRef::ConstInt{value,width:32,..} if *value==n)
}

fn definition<'a>(defs: &BTreeMap<&str, &'a IrOp>, v: &ValueRef) -> Option<&'a IrOp> {
    let ValueRef::Ssa { id } = v else { return None };
    defs.get(id.as_str()).copied()
}

// Only prune edges for which invocation (0,0,0) has a fixed predicate.
fn first_condition(defs: &BTreeMap<&str, &IrOp>, cond: &ValueRef) -> Option<bool> {
    let IrOp::ICmp { pred, lhs, rhs } = definition(defs, cond)? else {
        return None;
    };
    let v = if literal(lhs, 0) {
        rhs
    } else if literal(rhs, 0) {
        lhs
    } else {
        return None;
    };
    match definition(defs, v)? {
        IrOp::ReadBuiltin {
            builtin: BuiltinKind::LocalInvocationIndex,
            ..
        }
        | IrOp::ReadBuiltin {
            builtin: BuiltinKind::LocalInvocationId,
            component: Some(0..=2),
        } => {}
        IrOp::CompositeExtract { composite, indices }
            if matches!(indices.as_slice(), [0..=2])
                && matches!(
                    definition(defs, composite),
                    Some(IrOp::ReadBuiltin {
                        builtin: BuiltinKind::LocalInvocationId,
                        component: None
                    })
                ) => {}
        _ => return None,
    }
    match pred {
        CmpPred::Eq => Some(true),
        CmpPred::Ne => Some(false),
        _ => None,
    }
}

fn synchronizes(op: &IrOp) -> bool {
    matches!(op,IrOp::ControlBarrier{exec_scope,mem_scope,semantics}
        if exec_scope=="Workgroup" && matches!(mem_scope.as_str(),"Workgroup"|"Device"|"CrossDevice")
        && semantics & 0x100 != 0 && matches!(semantics & 0x1e, 8 | 16))
}

impl CoreIrSymExec<'_> {
    fn append_limit(&self, func: &IrFunction, site: &IrInst, shared: &str) -> Option<u32> {
        let decl = self.ir.shared_by_id(shared)?;
        let size = self
            .ir
            .execution_model
            .local_size?
            .into_iter()
            .try_fold(1u32, u32::checked_mul)?;
        if !func.is_entry
            || !self.loop_stack.is_empty()
            || self.epoch == 0
            || self.ir.execution_model.stage != ShaderStage::Cs
            || !(1..=1024).contains(&size)
            || decl.element_count != Some(1)
            || !matches!(decl.elem_type, IrType::Int { width: 32, .. })
            || !matches!(site.ty, Some(IrType::Int { width: 32, .. }))
        {
            return None;
        }
        let IrOp::AtomicShared {
            atomic_op,
            index,
            member_indices,
            value,
            compare_value: None,
            ..
        } = &site.op
        else {
            return None;
        };
        if !member_indices.is_empty()
            || !literal(index, 0)
            || !matches!(
                (atomic_op.as_str(), value),
                ("AtomicIIncrement", None)
                    | (
                        "add" | "AtomicIAdd",
                        Some(ValueRef::ConstInt {
                            value: 1,
                            width: 32,
                            ..
                        })
                    )
            )
        {
            return None;
        }

        let blocks: BTreeMap<_, _> = func.blocks.iter().map(|b| (b.id.as_str(), b)).collect();
        let entry = func.blocks.first()?.id.as_str();
        let order = compute_rpo(entry, &blocks);
        let defs: BTreeMap<_, _> = func
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .filter_map(|i| Some((i.result.as_deref()?, &i.op)))
            .collect();
        let mut seen = BTreeSet::new();
        let mut epoch = 0;
        let mut initialized = false;
        let mut zero_blocks = BTreeSet::new();
        let mut invalid = false;
        let mut found = false;
        // An acyclic region admits a universal path check. A barrier must
        // occur on every path. At least one lane must execute a zero store.
        let covers = |targets: &BTreeSet<&str>, first: bool| {
            let mut todo = vec![entry];
            let mut visited = BTreeSet::new();
            while let Some(id) = todo.pop() {
                if targets.contains(id) || !visited.insert(id) {
                    continue;
                }
                let term = &blocks[id].terminator;
                if first {
                    if let IrTerminator::CondBranch {
                        cond,
                        true_target,
                        false_target,
                    } = term
                    {
                        if let Some(test) = first_condition(&defs, cond) {
                            todo.push(if test { true_target } else { false_target });
                            continue;
                        }
                    }
                }
                let edges = term.targets();
                if edges.is_empty() {
                    return false;
                }
                todo.extend(edges);
            }
            true
        };
        for id in order {
            let b = blocks[id];
            seen.insert(id);
            if b.terminator.targets().iter().any(|t| seen.contains(t))
                || matches!(
                    b.structured_control,
                    Some(StructuredControl::LoopMerge { .. })
                )
                || matches!(b.terminator, IrTerminator::Kill | IrTerminator::Unreachable)
            {
                return None;
            }
            for i in &b.instructions {
                if matches!(
                    i.op,
                    IrOp::Call { .. }
                        | IrOp::Discard { .. }
                        | IrOp::Opaque {
                            has_side_effects: true,
                            ..
                        }
                ) {
                    return None;
                }
                if synchronizes(&i.op) {
                    if !covers(&BTreeSet::from([id]), false) {
                        return None;
                    }
                    if invalid {
                        initialized = false
                    } else if !zero_blocks.is_empty() {
                        initialized = covers(&zero_blocks, true)
                    }
                    invalid = false;
                    zero_blocks.clear();
                    epoch += 1;
                    continue;
                }
                let init = match &i.op {
                    IrOp::StoreShared {
                        shared_id,
                        index,
                        member_indices,
                        value,
                    } if shared_id == shared => {
                        literal(index, 0) && member_indices.is_empty() && literal(value, 0)
                    }
                    IrOp::AtomicShared {
                        shared_id,
                        index,
                        member_indices,
                        atomic_op,
                        value,
                        ..
                    } if shared_id == shared => {
                        atomic_op == "AtomicStore"
                            && literal(index, 0)
                            && member_indices.is_empty()
                            && value.as_ref().is_some_and(|v| literal(v, 0))
                    }
                    _ => continue,
                };
                if epoch == self.epoch {
                    if !std::ptr::eq(i, site) || !initialized {
                        return None;
                    }
                    found = true;
                } else if init {
                    zero_blocks.insert(id);
                } else {
                    invalid = true;
                }
            }
        }
        found.then_some(size)
    }

    pub(super) fn append_index(
        &mut self,
        func: &IrFunction,
        inst: &IrInst,
        shared: &str,
        reach: NodeId,
    ) -> Option<SymVal> {
        let limit = self.append_limit(func, inst, shared)?;
        let name = self.dag.fresh_name("append_idx");
        let index = self
            .dag
            .declare_const_with_deps(&name, SmtSort::Bv(32), vec![reach]);
        self.dag
            .extra_assertions
            .push(format!("(bvult {name} #x{limit:08x})"));
        self.trace.append_sites.push(AppendSite {
            shared: shared.into(),
            epoch: self.epoch,
            reach,
            index,
        });
        Some(SymVal::Scalar(index))
    }
}
