use super::*;

// Validate the original operands before any address or handle can disappear during lowering.
pub(super) fn validate_source_uses(
    func: &DxilFunction,
    reachable: &BTreeSet<String>,
    dom: &BTreeMap<String, BTreeSet<String>>,
) -> Result<(), DxilError> {
    let mut defs = BTreeMap::new();
    for b in &func.blocks {
        for (pos, i) in b.instructions.iter().enumerate() {
            if let Some(id) = i.val_id {
                defs.insert(id, (format!("bb{}", b.index), pos));
            }
        }
    }
    let check = |vid: usize, block: &str, pos: usize| {
        let valid = match func.local_values.get(vid) {
            Some(LlvmValue::Inst { .. } | LlvmValue::ForwardRef { .. }) => {
                defs.get(&vid).is_some_and(|(def, i)| {
                    if def == block {
                        *i < pos
                    } else {
                        dom.get(block).is_some_and(|ds| ds.contains(def))
                    }
                })
            }
            Some(_) => true,
            None => false,
        };
        if valid {
            Ok(())
        } else {
            Err(DxilError::Bitcode(format!(
                "undefined or non-dominating v{vid} in {block} instruction {pos}"
            )))
        }
    };
    for b in &func.blocks {
        let block = format!("bb{}", b.index);
        if !reachable.contains(&block) {
            continue;
        }
        for (pos, i) in b.instructions.iter().enumerate() {
            use DxilOp::*;
            let operands = match &i.op {
                Phi { incomings, .. } => {
                    for &(v, p) in incomings {
                        let pred = format!("bb{p}");
                        if reachable.contains(&pred) {
                            check(v, &pred, usize::MAX)?;
                        }
                    }
                    vec![]
                }
                BinOp { lhs, rhs, .. } | Cmp { lhs, rhs, .. } => vec![*lhs, *rhs],
                Cast { src, .. } => vec![*src],
                Select {
                    cond,
                    true_val,
                    false_val,
                } => vec![*cond, *true_val, *false_val],
                ExtractVal { agg, .. } => vec![*agg],
                InsertVal { agg, val, .. } => vec![*agg, *val],
                ExtractElt { vec, idx } => vec![*vec, *idx],
                InsertElt { vec, val, idx } => vec![*vec, *val, *idx],
                ShuffleVec { v1, v2, mask } => vec![*v1, *v2, *mask],
                Load { ptr } => vec![*ptr],
                Store { ptr, val } | AtomicRmw { ptr, val, .. } => vec![*ptr, *val],
                Gep { ptr, indices } => std::iter::once(ptr).chain(indices).copied().collect(),
                AtomicAccess { ptr, store, .. } => {
                    std::iter::once(ptr).chain(store).copied().collect()
                }
                CmpXchg {
                    ptr, cmp, new_val, ..
                } => vec![*ptr, *cmp, *new_val],
                Call {
                    args, callee_name, ..
                } if !callee_name.starts_with("llvm.dbg.") => args.clone(),
                CondBr { cond, .. } | Switch { cond, .. } => vec![*cond],
                Ret { val } => val.iter().copied().collect(),
                _ => vec![],
            };
            for v in operands {
                check(v, &block, pos)?;
            }
        }
    }
    Ok(())
}

fn vector_constant(dxil: &DxilModule, func: &DxilFunction, v: &LlvmValue) -> Option<IrOp> {
    let LlvmValue::Constant { ty, val } = v else {
        return None;
    };
    let LlvmType::Vector(n @ 1..=1024, elem) = dxil.types.get(*ty)? else {
        return None;
    };
    let ty = lower_llvm_type(&dxil.types, *elem);
    let scalar = |bits: u64| match ty {
        IrType::Int {
            width: w @ 1..=64, ..
        } => Some(ValueRef::ConstInt {
            width: w,
            signed: false,
            value: bits as i64,
        }),
        IrType::Float {
            width: w @ (16 | 32 | 64),
        } => Some(ValueRef::ConstFloat { bits, width: w }),
        _ => None,
    };
    let elements = match val {
        LlvmConst::Null => vec![scalar(0)?; *n as usize],
        LlvmConst::Data(v) if v.len() == *n as usize => {
            v.iter().copied().map(scalar).collect::<Option<Vec<_>>>()?
        }
        LlvmConst::Aggregate(ids) if ids.len() == *n as usize => ids
            .iter()
            .map(|&id| {
                let v = dx_val_ref(dxil, func, id);
                (func.local_values.get(id)?.ty() == *elem && !matches!(v, ValueRef::Ssa { .. }))
                    .then_some(v)
            })
            .collect::<Option<Vec<_>>>()?,
        _ => return None,
    };
    Some(IrOp::CompositeConstruct { elements })
}

pub(super) fn materialize_opaque_values(
    dxil: &DxilModule,
    func: &DxilFunction,
    blocks: &mut [IrBlock],
) {
    // Some LLVM values are tracked as addresses rather than Core SSA. If observed as data,
    // define an opaque value of their actual type. The source dominance check covers these too.
    let mut used = BTreeSet::new();
    let mut defined = BTreeSet::new();
    for b in blocks.iter() {
        for phi in &b.phis {
            defined.insert(phi.result.as_str());
            for inc in &phi.incomings {
                if let ValueRef::Ssa { id } = &inc.value {
                    used.insert(id.as_str());
                }
            }
        }
        for i in &b.instructions {
            if let Some(id) = &i.result {
                defined.insert(id);
            }
            used.extend(i.op.referenced_ssa_ids());
        }
        used.extend(b.terminator.referenced_ssa_ids());
    }
    let mut prefix = Vec::new();
    for id in used.difference(&defined) {
        let Some(v) = id
            .strip_prefix('v')
            .and_then(|n| n.parse::<usize>().ok())
            .and_then(|n| func.local_values.get(n))
        else {
            continue;
        };
        if matches!(v, LlvmValue::Param { .. }) {
            continue;
        }
        prefix.push(IrInst {
            result: Some(id.to_string()),
            ty: Some(lower_llvm_type(&dxil.types, v.ty())),
            op: vector_constant(dxil, func, v).unwrap_or_else(|| IrOp::Opaque {
                op_name: "dxil.value".into(),
                reason: format!("unmodeled LLVM value {id}"),
                operands: vec![],
                has_side_effects: false,
            }),
            fp_flags: None,
            provenance_id: None,
        });
    }
    if let Some(entry) = blocks.first_mut() {
        prefix.append(&mut entry.instructions);
        entry.instructions = prefix;
    }
}

pub(super) fn finalize_dxil_cfg_and_ssa(
    lowered: &mut IrFunction,
    func: &DxilFunction,
) -> Result<(), DxilError> {
    let ir_blocks = &mut lowered.blocks;
    if ir_blocks.is_empty() {
        return Ok(());
    }

    // 1. Reachability from entry block (blocks[0])
    let entry_id = ir_blocks[0].id.clone();
    let succ_map: BTreeMap<String, Vec<String>> = ir_blocks
        .iter()
        .map(|b| {
            (
                b.id.clone(),
                b.terminator
                    .targets()
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
            )
        })
        .collect();
    let mut reachable = BTreeSet::new();
    let mut stack = vec![entry_id.clone()];
    while let Some(bid) = stack.pop() {
        if reachable.insert(bid.clone()) {
            if let Some(tgts) = succ_map.get(&bid) {
                for t in tgts {
                    if !reachable.contains(t) {
                        stack.push(t.clone());
                    }
                }
            }
        }
    }
    ir_blocks.retain(|b| reachable.contains(&b.id));

    // A reachable phi must still account for each incoming edge. Only prune dead predecessors.
    for b in ir_blocks.iter_mut() {
        for phi in &mut b.phis {
            phi.incomings.retain(|inc| reachable.contains(&inc.block));
            phi.incomings
                .dedup_by(|a, b| a.block == b.block && a.value == b.value);
        }
    }

    let (preds, dom) = graph(ir_blocks, &entry_id);
    validate_source_uses(func, &reachable, &dom)?;

    // 5. Attach StructuredControl::LoopMerge to every natural loop header so backedges are structured.
    let mut latches_by_header: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for b in ir_blocks.iter() {
        for tgt in b.terminator.targets() {
            if dom.get(&b.id).is_some_and(|d| d.contains(tgt)) {
                latches_by_header
                    .entry(tgt.to_string())
                    .or_default()
                    .push(b.id.clone());
            }
        }
    }

    let mut loops = Vec::new();
    for (header, mut latches) in latches_by_header {
        latches.sort();
        latches.dedup();
        let mut body = BTreeSet::from([header.clone()]);
        let mut work = latches.clone();
        while let Some(cur) = work.pop() {
            if body.insert(cur.clone()) {
                work.extend(preds[&cur].iter().cloned());
            }
        }
        loops.push(NaturalLoop {
            header,
            latches,
            body,
        });
    }
    loops.sort_by_key(|l| l.body.len());
    let mut dom = dom;
    for i in 0..loops.len() {
        let (done, pending) = loops.split_at_mut(i + 1);
        let current = &done[i];
        let exits: Vec<_> = ir_blocks
            .iter()
            .filter(|b| current.body.contains(&b.id))
            .flat_map(|b| b.terminator.targets())
            .filter(|&t| !current.body.contains(t))
            .map(str::to_owned)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let returns_inside = ir_blocks
            .iter()
            .any(|b| current.body.contains(&b.id) && b.terminator.targets().is_empty());
        let unsupported = || {
            format!(
                "unsupported loop {}: {} latches and {} exits",
                current.header,
                current.latches.len(),
                exits.len()
            )
        };
        if current.latches.len() != 1 || !(1..=8).contains(&exits.len()) || returns_inside {
            opaque_loop(ir_blocks, unsupported());
            return Ok(());
        }
        let merge_block = if exits.len() == 1 {
            exits[0].clone()
        } else {
            // A child dispatch may not introduce a second entry or bypass an
            // enclosing latch. Include all new blocks in every containing body.
            if pending.iter().any(|outer| {
                !current.body.is_disjoint(&outer.body)
                    && (!current.body.is_subset(&outer.body)
                        || exits.iter().any(|e| !outer.body.contains(e)))
            }) {
                opaque_loop(ir_blocks, unsupported());
                return Ok(());
            }
            let before = ir_blocks.len();
            let Some(merge) = normalize_exits(ir_blocks, current, &exits, &dom) else {
                opaque_loop(ir_blocks, unsupported());
                return Ok(());
            };
            for outer in pending
                .iter_mut()
                .filter(|o| o.body.contains(&current.header))
            {
                outer
                    .body
                    .extend(ir_blocks[before..].iter().map(|b| b.id.clone()));
            }
            if !pending.is_empty() {
                dom = graph(ir_blocks, &entry_id).1;
            }
            merge
        };
        if let Some(b) = ir_blocks.iter_mut().find(|b| b.id == current.header) {
            b.structured_control = Some(StructuredControl::LoopMerge {
                merge_block,
                continue_block: current.latches[0].clone(),
                max_unroll_hint: None,
            });
        }
    }
    // Recompute dominance, checking PHI operands at their actual predecessor,
    // and reject any remaining unstructured cycles.
    if let Err(err) = sv_ir::core_ir::validate_function_cfg(lowered) {
        opaque_loop(&mut lowered.blocks, err.to_string());
    }
    Ok(())
}

type BlockSets = BTreeMap<String, BTreeSet<String>>;

fn graph(ir_blocks: &[IrBlock], entry_id: &str) -> (BlockSets, BlockSets) {
    // 2. Predecessor sets over reachable blocks
    let mut preds: BTreeMap<String, BTreeSet<String>> = ir_blocks
        .iter()
        .map(|b| (b.id.clone(), BTreeSet::new()))
        .collect();
    for b in ir_blocks.iter() {
        for t in b.terminator.targets() {
            if let Some(ps) = preds.get_mut(t) {
                ps.insert(b.id.clone());
            }
        }
    }

    // 4. Compute dominator sets dom[b] over reachable blocks
    let all_ids: BTreeSet<String> = ir_blocks.iter().map(|b| b.id.clone()).collect();
    let mut dom: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for id in &all_ids {
        dom.insert(
            id.clone(),
            if *id == entry_id {
                BTreeSet::from([id.clone()])
            } else {
                all_ids.clone()
            },
        );
    }
    loop {
        let mut changed = false;
        for id in &all_ids {
            if *id == entry_id {
                continue;
            }
            let mut common = all_ids.clone();
            if let Some(ps) = preds.get(id) {
                for p in ps {
                    if let Some(dp) = dom.get(p) {
                        common.retain(|k| dp.contains(k));
                    }
                }
            }
            common.insert(id.clone());
            if dom.get(id) != Some(&common) {
                dom.insert(id.clone(), common);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    (preds, dom)
}

fn opaque_loop(blocks: &mut Vec<IrBlock>, reason: String) {
    blocks.truncate(1);
    let block = &mut blocks[0];
    block.structured_control = None;
    block.instructions = vec![IrInst {
        result: None,
        ty: None,
        fp_flags: None,
        provenance_id: None,
        op: IrOp::Opaque {
            op_name: "dxil.loop".into(),
            reason,
            operands: vec![],
            has_side_effects: true,
        },
    }];
    block.phis.clear();
    block.terminator = IrTerminator::Return { value: None };
}

struct NaturalLoop {
    header: String,
    latches: Vec<String>,
    body: BTreeSet<String>,
}

struct ExitEdge {
    original: String,
    source: String,
    destination: usize,
}

fn zero_const_for_type(ty: &IrType) -> Option<ValueRef> {
    Some(match *ty {
        IrType::Bool => ValueRef::ConstBool { value: false },
        IrType::Int { width, signed } => ValueRef::ConstInt {
            value: 0,
            width,
            signed,
        },
        IrType::Float { width } => ValueRef::ConstFloat { bits: 0, width },
        _ => return None,
    })
}

fn retarget(term: &mut IrTerminator, from: &str, to: &str) {
    let replace = |t: &mut String| {
        if t == from {
            *t = to.to_owned();
        }
    };
    match term {
        IrTerminator::Branch { target } => replace(target),
        IrTerminator::CondBranch {
            true_target,
            false_target,
            ..
        } => {
            replace(true_target);
            replace(false_target);
        }
        IrTerminator::Switch {
            default_target,
            cases,
            ..
        } => {
            replace(default_target);
            for (_, t) in cases {
                replace(t);
            }
        }
        _ => {}
    }
}

fn normalize_exits(
    blocks: &mut Vec<IrBlock>,
    natural: &NaturalLoop,
    exits: &[String],
    dom: &BlockSets,
) -> Option<String> {
    let NaturalLoop { header, body, .. } = natural;
    // Original DXIL blocks use bb<index> and values use v<index> or
    // frontend temporaries. Each synthetic namespace includes the header.
    let merge = format!("loop_merge_{header}");
    let selector = format!("loop_exit_sel_{header}");
    let mut edges = Vec::new();
    let mut split = Vec::new();
    let mut defs = BTreeMap::new();
    for b in blocks.iter_mut().filter(|b| body.contains(&b.id)) {
        for (id, ty) in b.phis.iter().map(|p| (&p.result, Some(&p.ty))).chain(
            b.instructions
                .iter()
                .filter_map(|i| Some((i.result.as_ref()?, i.ty.as_ref()))),
        ) {
            defs.insert(id.clone(), (b.id.clone(), ty.cloned()));
        }
        let targets: BTreeSet<_> = b
            .terminator
            .targets()
            .into_iter()
            .filter_map(|t| exits.binary_search_by(|s| s.as_str().cmp(t)).ok())
            .collect();
        for &destination in &targets {
            let source = if targets.len() == 1 {
                retarget(&mut b.terminator, &exits[destination], &merge);
                b.id.clone()
            } else {
                let id = format!("loop_exit_{header}_{}", split.len());
                retarget(&mut b.terminator, &exits[destination], &id);
                split.push(IrBlock {
                    id: id.clone(),
                    phis: vec![],
                    instructions: vec![],
                    structured_control: None,
                    terminator: IrTerminator::Branch {
                        target: merge.clone(),
                    },
                });
                id
            };
            edges.push(ExitEdge {
                original: b.id.clone(),
                source,
                destination,
            });
        }
    }
    let mut phis = vec![PhiNode {
        result: selector.clone(),
        ty: IrType::Int {
            width: 32,
            signed: false,
        },
        incomings: edges
            .iter()
            .map(|e| PhiIncoming {
                block: e.source.clone(),
                value: ValueRef::const_u32(e.destination as u32),
            })
            .collect(),
        provenance_id: None,
    }];
    let dominates = |def: &str| edges.iter().all(|e| dom[&e.original].contains(def));
    let mut forward = |ty: &IrType, values: Vec<PhiIncoming>| {
        let result = format!("loop_fwd_{header}_{}", phis.len());
        phis.push(PhiNode {
            result: result.clone(),
            ty: ty.clone(),
            incomings: values,
            provenance_id: None,
        });
        ValueRef::ssa(result)
    };

    // Preserve every external predecessor. For the loop predecessors the
    // dispatch selector makes padding on unrelated edges unobservable.
    for (j, exit) in exits.iter().enumerate() {
        let b = blocks.iter_mut().find(|b| b.id == *exit)?;
        for phi in &mut b.phis {
            let incoming: BTreeMap<_, _> = phi
                .incomings
                .iter()
                .filter(|p| body.contains(&p.block))
                .map(|p| (&p.block, &p.value))
                .collect();
            let first = *incoming.values().next()?;
            let value = if incoming.values().all(|&v| v == first)
                && !matches!(first, ValueRef::Ssa{id} if defs.get(id).is_some_and(|(def,_)| !dominates(def)))
            {
                first.clone()
            } else {
                let zero = zero_const_for_type(&phi.ty)?;
                let mut values = vec![];
                for e in &edges {
                    let value = if e.destination == j {
                        (*incoming.get(&e.original)?).clone()
                    } else {
                        zero.clone()
                    };
                    values.push(PhiIncoming {
                        block: e.source.clone(),
                        value,
                    });
                }
                forward(&phi.ty, values)
            };
            phi.incomings.retain(|p| !body.contains(&p.block));
            phi.incomings.push(PhiIncoming {
                block: merge.clone(),
                value,
            });
        }
    }
    // Live-outs can also occur on later PHI edges, not just in the
    // immediate exit block. Only use the old definition on dominated edges.
    let mut replacements = BTreeMap::new();
    let mut supported = true;
    for b in blocks.iter_mut().filter(|b| !body.contains(&b.id)) {
        b.visit_operands_mut(|v| {
            let ValueRef::Ssa { id } = v else { return };
            let Some((def, ty)) = defs.get(id) else {
                return;
            };
            if dominates(def) {
                return;
            }
            let Some((ty, zero)) = ty.as_ref().and_then(|t| Some((t, zero_const_for_type(t)?)))
            else {
                supported = false;
                return;
            };
            *v = replacements
                .entry(id.clone())
                .or_insert_with(|| {
                    let values = edges
                        .iter()
                        .map(|e| PhiIncoming {
                            block: e.source.clone(),
                            value: if dom[&e.original].contains(def) {
                                ValueRef::ssa(id.clone())
                            } else {
                                zero.clone()
                            },
                        })
                        .collect();
                    forward(ty, values)
                })
                .clone();
        });
    }
    if !supported {
        return None;
    }
    let mut instructions = vec![];
    let terminator = if exits.len() == 2 {
        let cond = format!("loop_exit_cmp_{header}");
        instructions.push(IrInst {
            result: Some(cond.clone()),
            ty: Some(IrType::Bool),
            fp_flags: None,
            provenance_id: None,
            op: IrOp::ICmp {
                pred: CmpPred::Eq,
                lhs: ValueRef::ssa(selector),
                rhs: ValueRef::const_u32(0),
            },
        });
        IrTerminator::CondBranch {
            cond: ValueRef::ssa(cond),
            true_target: exits[0].clone(),
            false_target: exits[1].clone(),
        }
    } else {
        IrTerminator::Switch {
            selector: ValueRef::ssa(selector),
            default_target: exits.last()?.clone(),
            cases: exits[..exits.len() - 1]
                .iter()
                .enumerate()
                .map(|(i, t)| (i as i64, t.clone()))
                .collect(),
        }
    };
    blocks.extend(split);
    blocks.push(IrBlock {
        id: merge.clone(),
        phis,
        instructions,
        terminator,
        structured_control: None,
    });
    Some(merge)
}
