//! Universal safety of a post-tested counted loop. The predecessor and
//! latch proofs live in k_induction::finite. No symbolic backedge is cut
//! until those proofs, a single normal exit and the frame have been checked.
use super::*;

/// Two bounds for a small read-only loop whose only optional exit is
/// a positive vote. Ignoring the vote covers every possible visit. For a
/// witness, the current invocation must force every preceding vote true.
/// Keep the real opaque vote for data flow, other branches and live-outs.
pub(super) struct VoteLoop<'a> {
    arg: &'a ValueRef,
    before_body: bool,
    any: bool,
    prefix: NodeId,
}

impl<'a> VoteLoop<'a> {
    pub(super) fn recognize(
        header: &'a IrBlock,
        latch: &'a IrBlock,
        body: &[&str],
        initial: NodeId,
        cert: &crate::k_induction::Finite<'_>,
    ) -> Option<Self> {
        let iv = cert.counted?;
        if !cert.early_break
            || cert.nested
            || cert.max > 16
            || iv.stride.is_none()
            || !matches!(iv.init, ValueRef::ConstInt { .. })
            || !matches!(iv.bound, ValueRef::ConstInt { .. })
        {
            return None;
        }
        let blocks = std::iter::once(header).chain((latch.id != header.id).then_some(latch));
        if blocks.clone().flat_map(|b| &b.instructions).any(|i| {
            matches!(
                i.op,
                IrOp::StoreShared { .. }
                    | IrOp::StoreResource { .. }
                    | IrOp::LoadShared { .. }
                    | IrOp::Discard { .. }
            )
        }) {
            return None;
        }
        let op = |v: &ValueRef| {
            let ValueRef::Ssa { id } = v else { return None };
            blocks
                .clone()
                .flat_map(|b| &b.instructions)
                .find(|i| i.result.as_ref() == Some(id))
                .map(|i| &i.op)
        };
        let vote = |v: &ValueRef| match op(v)? {
            IrOp::WaveOp {
                intrinsic: Some(kind @ (WaveIntrinsic::Any | WaveIntrinsic::All)),
                args,
                ..
            } if args.len() == 1 && !matches!(args[0], ValueRef::Undef { .. }) => {
                Some((&args[0], *kind == WaveIntrinsic::Any))
            }
            _ => None,
        };
        let IrTerminator::CondBranch {
            cond, true_target, ..
        } = &header.terminator
        else {
            return None;
        };
        let ((arg, any), before_body) = match body {
            [] if latch.id == header.id && *true_target == header.id => {
                let IrOp::LogicalAnd { lhs, rhs } = op(cond)? else {
                    return None;
                };
                (vote(lhs).or_else(|| vote(rhs))?, false)
            }
            [id] if *id == latch.id => {
                let IrTerminator::CondBranch {
                    cond: tail,
                    true_target: back,
                    ..
                } = &latch.terminator
                else {
                    return None;
                };
                if *true_target == latch.id && matches!(op(tail)?, IrOp::ICmp { .. }) {
                    (vote(cond)?, true)
                } else if *back == header.id && matches!(op(cond)?, IrOp::ICmp { .. }) {
                    (vote(tail)?, false)
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        Some(Self {
            arg,
            before_body,
            any,
            prefix: initial,
        })
    }

    pub(super) fn record_visit(
        &mut self,
        exec: &mut CoreIrSymExec<'_>,
        initial: NodeId,
        start: usize,
        after_header: usize,
    ) {
        let previous = self.prefix;
        // A single true input suffices for Any. It cannot certify All.
        let input = match exec.eval_val_ref(self.arg, Some(&IrType::Bool)) {
            SymVal::Scalar(v)
                if (self.any || matches!(self.arg, ValueRef::ConstBool { value: true }))
                    && exec.dag.sort_of(v) == Some(SmtSort::Bool)
                    && !node_is_opaque_tainted(exec.dag, v) =>
            {
                v
            }
            _ => exec.dag.lit_bool(false),
        };
        self.prefix = exec.dag.define(
            "vote_prefix",
            SmtSort::Bool,
            format!("(and {} {})", exec.dag.name(previous), exec.dag.name(input)),
            vec![previous, input],
        );
        let live_initial = exec.active_reach(initial);
        for i in start..exec.trace.domain_hazards.len() {
            let hz = &mut exec.trace.domain_hazards[i];
            // In a split post-test the final visit can skip the vote
            // block entirely. Its own hazards retain their original reach.
            if (!self.before_body && i >= after_header)
                || !hz.check_id.starts_with("pass3.domain.")
                || !node_is_opaque_tainted(exec.dag, hz.reach_node)
            {
                continue;
            }
            let witness = if self.before_body && i >= after_header {
                self.prefix
            } else {
                previous
            };
            // Include the witness in the slice without assuming it for
            // safety. Every SAT replay (including a distinct heap) pins it.
            let visit = exec.dag.define(
                "vote_visit",
                SmtSort::Bool,
                exec.dag.name(live_initial).to_owned(),
                vec![live_initial, witness],
            );
            hz.reach_node = visit;
            exec.trace.vote_witnesses.push((visit, witness));
        }
    }
}

impl CoreIrSymExec<'_> {
    fn invariant_cbv(
        &mut self,
        func: &IrFunction,
        bound: &ValueRef,
        reach: NodeId,
        depth: usize,
        fuel: u8,
    ) -> Option<NodeId> {
        let def = |v: &ValueRef| {
            func.blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .find(|i| matches!(v,ValueRef::Ssa{id} if i.result.as_ref()==Some(id)))
        };
        let fuel = fuel.checked_sub(1)?;
        let op = &def(bound)?.op;
        if let IrOp::BitAnd { lhs, rhs } | IrOp::LShr { lhs, rhs } = op {
            let (src, c) = match (lhs, rhs) {
                (_, ValueRef::ConstInt { width: 32, .. }) => (lhs, rhs),
                (ValueRef::ConstInt { width: 32, .. }, _) if matches!(op, IrOp::BitAnd { .. }) => {
                    (rhs, lhs)
                }
                _ => return None,
            };
            if matches!(op, IrOp::LShr { .. })
                && !matches!(c, ValueRef::ConstInt { value: 0..=31, .. })
            {
                return None;
            }
            let input = self.invariant_cbv(func, src, reach, depth, fuel)?;
            let mask = self.eval_bv(c, 32);
            let op = if matches!(op, IrOp::BitAnd { .. }) {
                "bvand"
            } else {
                "bvlshr"
            };
            return Some(self.dag.define(
                "invariant_limit",
                SmtSort::Bv(32),
                format!("({op} {} {})", self.dag.name(input), self.dag.name(mask)),
                vec![input, mask],
            ));
        }
        let IrOp::CompositeExtract { composite, indices } = op else {
            return None;
        };
        let load = def(composite)?;
        let IrOp::LoadResource {
            resource_id,
            index: ValueRef::ConstInt { width: 32, .. },
            ..
        } = &load.op
        else {
            return None;
        };
        let res = self.ir.resource_by_id(resource_id)?;
        if res.kind != ResourceKind::UniformBuffer || res.writable || res.element_count.is_some() {
            return None;
        }
        self.eval_inst(func, load, load.ty.as_ref(), reach, false, depth)?
            .extract(indices)?
            .as_scalar()
    }

    fn negate_step(&mut self, step: NodeId) -> NodeId {
        self.dag.define(
            "negative_stride",
            SmtSort::Bv(32),
            format!("(bvneg {})", self.dag.name(step)),
            vec![step],
        )
    }

    fn affine_at(&mut self, init: NodeId, step: NodeId, k: NodeId) -> SymVal {
        let expr = format!(
            "(bvadd {} (bvmul {} {}))",
            self.dag.name(init),
            self.dag.name(step),
            self.dag.name(k)
        );
        SymVal::Scalar(self.dag.define(
            "induction_value",
            SmtSort::Bv(32),
            expr,
            vec![init, step, k],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn summarize_counted<'b>(
        &mut self,
        func: &'b IrFunction,
        header: &'b IrBlock,
        latch: &'b IrBlock,
        merge: &'b str,
        body: &[&'b str],
        blocks: &BTreeMap<&'b str, &'b IrBlock>,
        initial: NodeId,
        edges: &mut BTreeMap<(&'b str, &'b str), NodeId>,
        depth: usize,
        cert: &crate::k_induction::Finite<'b>,
        iv: crate::k_induction::Induction<'b>,
    ) -> bool {
        let (counter, bound) = (iv.counter, iv.bound);
        let Some((test, _)) = crate::k_induction::loop_test(func, header, latch) else {
            return false;
        };
        let region: Vec<_> = std::iter::once(header)
            .chain(body.iter().map(|id| blocks[id]))
            .collect();
        let Some(uav::WriteFrame {
            uavs: written,
            local_arrays,
            shared,
        }) = self.write_frame(func, &region, iv)
        else {
            return false;
        };
        // The frame covers one function. A helper cannot exclude aliases
        // cached by its caller, even if its own accesses are all disjoint.
        if depth != 0 && (!written.is_empty() || !shared.is_empty()) {
            return false;
        }
        let mut local = BTreeMap::new();
        for b in &region {
            for phi in &b.phis {
                local.insert(&phi.result, Some(&phi.ty));
            }
            for inst in &b.instructions {
                match &inst.op {
                    IrOp::Derivative { .. } | IrOp::TextureSampleImplicitLod { .. } => {
                        return false
                    }
                    IrOp::LoadResource { resource_id, .. }
                    | IrOp::LoadStructured { resource_id, .. }
                        if !written.contains(resource_id)
                            && !self.ir.resource_by_id(resource_id).is_some_and(|r| {
                                matches!(
                                    r.kind,
                                    ResourceKind::UniformBuffer
                                        | ResourceKind::PushConstant
                                        | ResourceKind::RawBufferSrv
                                        | ResourceKind::StructuredBufferSrv
                                        | ResourceKind::SampledImage
                                ) || (r.kind == ResourceKind::Other
                                    && r.set_or_space == 99
                                    && r.element_count.is_some_and(|n| n > 0))
                            }) =>
                    {
                        return false
                    }
                    _ => {}
                }
                if let Some(id) = &inst.result {
                    local.insert(id, inst.ty.as_ref());
                }
            }
        }
        // For a post-test using <, zero still visits the body once.
        // Equality tests have already proved the zero case unreachable.
        // A repeated load may be the loop bound itself. Only a constant
        // row of an immutable CBV, extracted at a fixed field, can be
        // hoisted. Never evaluate a local SSA name as a fresh free limit.
        let limit = if matches!(bound,ValueRef::Ssa{id} if local.contains_key(id)) {
            let Some(v) = self.invariant_cbv(func, bound, initial, depth, 10) else {
                return false;
            };
            v
        } else {
            if matches!(bound,ValueRef::Ssa{id} if !self.vals.contains_key(id)) {
                return false;
            }
            self.eval_bv(bound, 32)
        };
        if self.dag.sort_of(limit) != Some(SmtSort::Bv(32))
            || node_is_opaque_tainted(self.dag, limit)
        {
            return false;
        }
        if matches!(iv.init, ValueRef::Ssa{id} if !self.vals.contains_key(id)) {
            return false;
        }
        let limit = match iv.limit_adjust {
            0 => limit,
            d => self.dag.define(
                "strict_limit",
                SmtSort::Bv(32),
                format!("(bvadd {} #x{:08x})", self.dag.name(limit), d as u32),
                vec![limit],
            ),
        };
        let start = self.eval_bv(iv.init, 32);
        let stride = match iv.stride {
            Some(s) => self.dag.lit_bv(u64::from(s), 32),
            None => self.wave_width(),
        };
        if [start, stride].iter().any(|&v| {
            self.dag.sort_of(v) != Some(SmtSort::Bv(32)) || node_is_opaque_tainted(self.dag, v)
        }) {
            return false;
        }
        let step = if iv.order.down() {
            self.negate_step(stride)
        } else {
            stride
        };
        let trips = if cert.early_break || iv.stride.is_none() {
            None
        } else {
            let n = if iv.unit() {
                self.dag.define(
                    "trip_count",
                    SmtSort::Bv(32),
                    format!(
                        "(ite (= {0} #x00000000) #x00000001 {0})",
                        self.dag.name(limit)
                    ),
                    vec![limit],
                )
            } else {
                let (l, b, s) = (
                    self.dag.name(limit),
                    self.dag.name(start),
                    self.dag.name(stride),
                );
                // Once ordered, the positive distance fits an unsigned
                // word even if its endpoints straddle the signed origin.
                let (lo, hi) = if iv.order.down() { (l, b) } else { (b, l) };
                let cmp = if iv.order.signed() { "bvsle" } else { "bvule" };
                let distance = format!("(bvsub (bvsub {hi} #x00000001) {lo})");
                let ceil = format!("(bvadd #x00000001 (bvudiv {distance} {s}))");
                self.dag.define(
                    "trip_count",
                    SmtSort::Bv(32),
                    format!("(ite ({cmp} {hi} {lo}) #x00000001 {ceil})"),
                    vec![limit, start, stride],
                )
            };
            let last = self.dag.define(
                "final_iteration",
                SmtSort::Bv(32),
                format!("(bvsub {} #x00000001)", self.dag.name(n)),
                vec![n],
            );
            Some((last, n))
        };
        let fresh = self.dag.fresh_name("arbitrary_iteration");
        let i = self.dag.declare_const(fresh, SmtSort::Bv(32));
        // The exact sum fits in 64 bits even for k=stride=UINT_MAX.
        // No modular product can re-enter the visit domain.
        let reach = if let Some((_, n)) = trips.filter(|_| iv.unit()) {
            self.dag.define(
                "iteration_reach",
                SmtSort::Bool,
                format!(
                    "(and {} (bvult {} {}))",
                    self.dag.name(initial),
                    self.dag.name(i),
                    self.dag.name(n)
                ),
                vec![initial, i, n],
            )
        } else {
            use crate::k_induction::InductionOrder::*;
            let extend = if iv.order.signed() {
                "sign_extend"
            } else {
                "zero_extend"
            };
            let b = format!("((_ {extend} 32) {})", self.dag.name(start));
            let l = format!("((_ {extend} 32) {})", self.dag.name(limit));
            let k = format!("((_ zero_extend 32) {})", self.dag.name(i));
            let offset = format!("(bvmul {k} ((_ zero_extend 32) {}))", self.dag.name(stride));
            let test = match iv.order {
                UnsignedUp => format!("(bvult (bvadd {b} {offset}) {l})"),
                UnsignedDown => {
                    format!("(and (bvuge {b} {offset}) (bvugt (bvsub {b} {offset}) {l}))")
                }
                SignedUp | SignedDown => {
                    let (cmp, op) = if iv.order.down() {
                        ("bvsgt", "bvsub")
                    } else {
                        ("bvslt", "bvadd")
                    };
                    format!(
                        "(and (bvult {k} #x{:016x}) ({cmp} ({op} {b} {offset}) {l}))",
                        iv.max
                    )
                }
            };
            let expr = format!(
                "(and {} (or (= {} #x00000000) {test}))",
                self.dag.name(initial),
                self.dag.name(i)
            );
            self.dag.define(
                "iteration_reach",
                SmtSort::Bool,
                expr,
                vec![initial, i, start, stride, limit],
            )
        };
        if cert.early_break {
            self.trace.break_iterations.push(i);
            // The merge can also choose between constants or external values.
            self.trace
                .opaque_join_phis
                .extend(blocks[merge].phis.iter().map(|p| p.result.clone()));
        }
        let mut exits = BTreeMap::new();
        for phi in &header.phis {
            let Some(base) = phi.incomings.iter().find(|a| a.block != latch.id) else {
                return false;
            };
            let Some(next) = phi.incomings.iter().find(|a| a.block == latch.id) else {
                return false;
            };
            // x(0)=init, x(i+1)=x(i)+c implies x(i)=init+i*c in Z/2^32.
            // Both the last PHI and its latch update can be live at exit.
            let value = if phi.result == counter {
                if let (Some((last, n)), ValueRef::Ssa { id }) = (trips, &next.value) {
                    if iv.unit() {
                        exits.insert(&phi.result, SymVal::Scalar(last));
                        exits.insert(id, SymVal::Scalar(n));
                    } else {
                        exits.insert(&phi.result, self.affine_at(start, step, last));
                        exits.insert(id, self.affine_at(start, step, n));
                    }
                }
                if iv.unit() {
                    SymVal::Scalar(i)
                } else {
                    self.affine_at(start, step, i)
                }
            } else if let Some((id, delta, subtract)) =
                affine_update(phi, &next.value, &region, &local)
            {
                let init = self.eval_bv(&base.value, 32);
                let step = self.eval_bv(delta, 32);
                let step = if subtract {
                    self.negate_step(step)
                } else {
                    step
                };
                if let Some((last, n)) = trips {
                    exits.insert(&phi.result, self.affine_at(init, step, last));
                    exits.insert(id, self.affine_at(init, step, n));
                }
                self.affine_at(init, step, i)
            } else {
                let name = self.dag.fresh_name("induction_havoc");
                self.symbolic_memory_value(&name, Some(&phi.ty), &[], true)
            };
            self.vals.insert(phi.result.clone(), value);
        }
        // Never install an arbitrary iteration as the final memory state.
        // Force subsequent reads through the opaque history path even with
        // the separation heap enabled and on zero-trip bypass joins.
        self.resource_writes
            .retain(|(id, _), _| !written.contains(id) && !local_arrays.contains(id));
        self.trace.summarized_uavs.extend(local_arrays);
        self.trace.summarized_uavs.extend(written);
        for id in shared {
            self.shared_mem_state.remove(&id);
            self.sep_heap.forget_shared(&id);
            self.trace.summarized_shared.push(id);
        }
        self.loop_wave = Some(LoopWave {
            header: header.id.clone(),
            counter: counter.into(),
            reach,
            uniform: !cert.early_break && !cert.nested && self.uniform_loop(func, iv, initial),
        });
        let mut inside = BTreeMap::new();
        self.exec_block_body_and_terminator(func, header, reach, false, &mut inside, depth);
        let mut done = BTreeSet::new();
        let mut reaches = BTreeMap::new();
        let mut complete = true;
        for &bid in body {
            if !done.insert(bid) {
                continue;
            }
            let block = blocks[bid];
            if let Some(StructuredControl::LoopMerge {
                merge_block,
                continue_block,
                ..
            }) = &block.structured_control
            {
                complete = self.exec_structured_loop(
                    func,
                    bid,
                    merge_block,
                    continue_block,
                    blocks,
                    body,
                    &header.id,
                    reach,
                    false,
                    &mut inside,
                    &mut reaches,
                    &mut done,
                    depth,
                );
                if !complete {
                    break;
                }
            } else {
                let r = self.compute_block_reach(bid, &header.id, reach, &inside, &reaches);
                self.exec_block(func, block, r, false, &mut inside, depth);
            }
            if self.check_budget_or_deadline(bid) {
                complete = false;
                break;
            }
        }
        self.loop_wave = None;
        if !complete {
            return false;
        }
        // No assumption about the arbitrary i is allowed to constrain the
        // continuation. Kill every local definition, including non-PHI values.
        for (id, ty) in local {
            self.fmul_origins.remove(id);
            self.val_footprints.record(id, Vec::new());
            self.vals.remove(id);
            if let Some(v) = exits.remove(id) {
                self.vals.insert(id.clone(), v);
            } else if let Some(ty) = ty {
                let name = self.dag.fresh_name("exit_havoc");
                let v = self.symbolic_memory_value(&name, Some(ty), &[], true);
                self.vals.insert(id.clone(), v);
            }
        }
        edges.insert((&test.id, merge), initial);
        true
    }
}

fn affine_update<'a>(
    phi: &PhiNode,
    next: &'a ValueRef,
    region: &[&'a IrBlock],
    locals: &BTreeMap<&String, Option<&IrType>>,
) -> Option<(&'a String, &'a ValueRef, bool)> {
    let ValueRef::Ssa { id } = next else {
        return None;
    };
    if !matches!(phi.ty, IrType::Int { width: 32, .. }) {
        return None;
    }
    let update = region
        .iter()
        .flat_map(|b| &b.instructions)
        .find(|i| i.result.as_ref() == Some(id))?;
    let current = ValueRef::ssa(&phi.result);
    let (c, subtract) = match &update.op {
        IrOp::IAdd { lhs, rhs } if *lhs == current => (rhs, false),
        IrOp::IAdd { lhs, rhs } if *rhs == current => (lhs, false),
        IrOp::ISub { lhs, rhs } if *lhs == current => (rhs, true),
        _ => return None,
    };
    match c {
        ValueRef::ConstInt { width: 32, .. } => Some((id, c, subtract)),
        ValueRef::Ssa { id: src } if !locals.contains_key(src) => Some((id, c, subtract)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Use SSA directly to keep the optimizer from folding the post-loop
    // counters to constants or rewriting the unsigned exit polarity.
    #[test]
    fn post_test_exit_values_and_symbolic_width() {
        let mut ir = sv_wgsl_frontend::lower_wgsl_to_core_ir(
            "@compute @workgroup_size(8) fn main(){}",
            std::path::Path::new("exit.wgsl"),
            &sv_spirv_frontend::SpirvLowerOptions {
                unit_id: "exit".into(),
                entry_name: None,
                fp_mode_override: None,
            },
        )
        .unwrap();
        let solver = SolverDispatcher::discover(SolverConfig {
            choice: SolverChoice::Z3,
            ..Default::default()
        });
        let word = IrType::Int {
            width: 32,
            signed: false,
        };
        let c = ValueRef::const_u32;
        let v = |id: &str| ValueRef::ssa(id);
        let phi = |name: &str, base, update: &str| PhiNode {
            result: name.into(),
            ty: word.clone(),
            provenance_id: None,
            incomings: vec![
                PhiIncoming {
                    block: "entry".into(),
                    value: c(base),
                },
                PhiIncoming {
                    block: "body".into(),
                    value: v(update),
                },
            ],
        };
        let inst = |name: &str, ty: &IrType, op| IrInst {
            result: Some(name.into()),
            ty: Some(ty.clone()),
            op,
            provenance_id: None,
            fp_flags: None,
        };
        for (limit, delta, last, following, acc, verdict) in [
            (3, c(4), 7, 11, 10, Verdict::Proven),
            (18, c(4), 15, 19, 16, Verdict::Proven),
            (18, c(4), 15, 19, 17, Verdict::Violation),
            (128, v("width"), 7, 39, 10, Verdict::Unknown),
        ] {
            let entry = IrBlock {
                id: "entry".into(),
                phis: vec![],
                structured_control: None,
                instructions: vec![],
                terminator: IrTerminator::Branch {
                    target: "body".into(),
                },
            };
            let body = IrBlock {
                id: "body".into(),
                phis: vec![phi("i", 7, "next"), phi("acc", 10, "updated")],
                structured_control: Some(StructuredControl::LoopMerge {
                    merge_block: "exit".into(),
                    continue_block: "body".into(),
                    max_unroll_hint: None,
                }),
                instructions: vec![
                    inst(
                        "width",
                        &word,
                        IrOp::ReadBuiltin {
                            builtin: BuiltinKind::SubgroupSize,
                            component: None,
                        },
                    ),
                    inst(
                        "next",
                        &word,
                        IrOp::IAdd {
                            lhs: v("i"),
                            rhs: delta,
                        },
                    ),
                    inst(
                        "updated",
                        &word,
                        IrOp::IAdd {
                            lhs: v("acc"),
                            rhs: c(3),
                        },
                    ),
                    inst(
                        "done",
                        &IrType::Bool,
                        IrOp::ICmp {
                            pred: CmpPred::UGe,
                            lhs: v("next"),
                            rhs: c(limit),
                        },
                    ),
                ],
                terminator: IrTerminator::CondBranch {
                    cond: v("done"),
                    true_target: "exit".into(),
                    false_target: "body".into(),
                },
            };
            let mut checks = vec![];
            for (id, expected) in [
                ("i", last),
                ("next", following),
                ("acc", acc),
                ("updated", acc + 3),
            ] {
                let ok = format!("ok_{id}");
                let divisor = format!("divisor_{id}");
                checks.push(inst(
                    &ok,
                    &IrType::Bool,
                    IrOp::ICmp {
                        pred: CmpPred::Eq,
                        lhs: v(id),
                        rhs: c(expected),
                    },
                ));
                checks.push(inst(
                    &divisor,
                    &word,
                    IrOp::Select {
                        cond: v(&ok),
                        true_val: c(1),
                        false_val: c(0),
                    },
                ));
                checks.push(inst(
                    &format!("result_{id}"),
                    &word,
                    IrOp::UDiv {
                        lhs: c(7),
                        rhs: v(&divisor),
                    },
                ));
            }
            let exit = IrBlock {
                id: "exit".into(),
                phis: vec![],
                structured_control: None,
                instructions: checks,
                terminator: IrTerminator::Return { value: None },
            };
            ir.functions.iter_mut().find(|f| f.is_entry).unwrap().blocks = vec![entry, body, exit];
            validate_core_ir(&ir).unwrap();
            let obs = crate::run_pass3_core_ir(&ir, None, &solver).unwrap();
            let actual: Vec<_> = obs
                .iter()
                .filter(|o| o.check_id == "pass3.domain.udiv")
                .map(|o| o.verdict())
                .collect();
            assert_eq!(actual.len(), 4, "{obs:?}");
            let counter = if verdict == Verdict::Violation {
                Verdict::Proven
            } else {
                verdict
            };
            assert_eq!(actual, [counter, counter, verdict, verdict], "{obs:?}");
        }
    }
}
