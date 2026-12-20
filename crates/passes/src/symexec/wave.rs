use super::*;
use crate::wave::WaveInstance;
use SmtSort::{Bool, Bv};

#[derive(Debug, Clone)]
pub(crate) struct FpProbe {
    pub orders: crate::wave::FpOrders,
    pub active: Vec<NodeId>,
    pub values: Vec<NodeId>,
    pub lane: NodeId,
    pub mapping: Vec<NodeId>,
}

// Any partial sum of at most 64 nonnegative integers of this magnitude
// is exact in binary32. This certificate is independent of the active mask.
fn exact_integers(ir: &CoreSsaIr, func: &IrFunction, arg: &ValueRef) -> bool {
    let max = (1u32 << 24) / 64;
    match arg {
        ValueRef::ConstFloat { width: 32, bits } => {
            let v = f32::from_bits(*bits as u32);
            v.abs() <= max as f32 && v.fract() == 0.0
        }
        ValueRef::Ssa { id } => {
            let Some(inst) = func
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .find(|i| i.result.as_ref() == Some(id))
            else {
                return false;
            };
            let IrOp::UiToFp { src } = &inst.op else {
                return false;
            };
            coordinate_bounds(ir, func, &BTreeSet::new(), src).is_some_and(|(hi, _)| hi <= max)
        }
        _ => false,
    }
}

#[derive(Clone, Debug)]
pub(crate) struct QuadSite {
    id: String,
    pub lane: NodeId,
    pub active: Vec<NodeId>,
    pub values: Vec<NodeId>,
    pub indices: Vec<NodeId>,
}

pub(super) struct Prefix {
    active: Vec<NodeId>,
    values: Vec<NodeId>,
}

impl CoreIrSymExec<'_> {
    pub(super) fn wave_width(&mut self) -> NodeId {
        match self.ir.execution_model.wave_size {
            Some(w @ (32 | 64)) => self.dag.lit_bv(u64::from(w), 32),
            None => {
                let wide = self.dag.declare_const("wave_is_64", Bool);
                let a = self.dag.lit_bv(64, 32);
                let b = self.dag.lit_bv(32, 32);
                self.dag.select(wide, a, b, Bv(32))
            }
            _ => self
                .dag
                .declare_opaque("wave_width", Bv(32), "wave", "unsupported width", vec![]),
        }
    }

    pub(super) fn physical_lane(&mut self) -> NodeId {
        let w = self.wave_width();
        let raw = self
            .dag
            .declare_const(format!("wave_lane_{}", self.thread_tag), Bv(32));
        let expr = format!(
            "(bvand {} (bvsub {} #x00000001))",
            self.dag.name(raw),
            self.dag.name(w)
        );
        self.dag.define("physical_lane", Bv(32), expr, vec![raw, w])
    }

    fn count_ballot(
        &mut self,
        op: WaveIntrinsic,
        args: &[ValueRef],
        ty: Option<&IrType>,
        lane: NodeId,
    ) -> Option<SymVal> {
        let [arg] = args else { return None };
        if matches!(arg, ValueRef::Undef { .. }) {
            return None;
        }
        if !matches!(ty, Some(IrType::Int { width: 32, .. })) {
            return None;
        }
        let SymVal::Composite(fields) = self.eval_val_ref(arg, None) else {
            return None;
        };
        let words = fields
            .iter()
            .map(SymVal::as_scalar)
            .collect::<Option<Vec<_>>>()?;
        let width = self.wave_width();
        crate::wave::ballot_count(self.dag, op, &words, lane, width).map(SymVal::Scalar)
    }

    // Replay only dependencies of control, discards and site operands.
    // Every predecessor edge is reconstructed, including both arms of a PHI.
    fn peer(
        &mut self,
        func: &IrFunction,
        plan: &Replay<'_>,
        args: &[ValueRef],
        lane: NodeId,
        tag: String,
        tids: [NodeId; 3],
    ) -> Option<(NodeId, Vec<NodeId>)> {
        // A subgroup invocation ID need not equal a quad coordinate.
        let physical = if plan.quad_physical {
            let me = self.quad_lane();
            let own = self.physical_lane();
            let width = self.wave_width();
            let members = self.quad_members(own, width, "physical");
            self.quad_member(me, lane, members)
        } else {
            lane
        };
        let caller = Bindings::enter(self);
        self.thread_tag = tag;
        self.trace.tid_nodes = tids;
        // Replay may read resources but must never publish accesses or checks.
        let mark = frame::Events::capture(&self.trace);
        let result = (|| {
            let yes = self.dag.lit_bool(true);
            let mut edges = BTreeMap::new();
            for &(block, prefix) in &plan.blocks {
                let mut path = self.compute_block_reach(
                    &block.id,
                    &func.blocks.first()?.id,
                    yes,
                    &edges,
                    &BTreeMap::new(),
                );
                let entry = self
                    .loop_wave
                    .as_ref()
                    .filter(|c| c.header == block.id)
                    .map(|c| c.reach);
                if let Some(c) = entry {
                    path = self.filtered(path, c, true);
                }
                for phi in &block.phis {
                    if plan.live.contains(phi.result.as_str()) {
                        if entry.is_some() {
                            self.vals
                                .insert(phi.result.clone(), caller.vals.get(&phi.result)?.clone());
                            continue;
                        }
                        if phi
                            .incomings
                            .iter()
                            .any(|i| !edges.contains_key(&(i.block.as_str(), block.id.as_str())))
                        {
                            return None;
                        }
                        let v = self.eval_phi(phi, &block.id, &edges)?;
                        self.vals.insert(phi.result.clone(), v);
                    }
                }
                for inst in prefix {
                    if let IrOp::Discard { cond } = &inst.op {
                        let test = self.eval_bool(cond.as_ref()?);
                        path = self.filtered(path, test, false);
                        continue;
                    }
                    let Some(id) = &inst.result else { continue };
                    if !plan.live.contains(id.as_str()) {
                        continue;
                    }
                    let v = match &inst.op {
                        IrOp::WaveOp {
                            intrinsic: Some(op),
                            args,
                            ..
                        } if op.is_ballot_count() => {
                            self.count_ballot(*op, args, inst.ty.as_ref(), lane)?
                        }
                        IrOp::WaveOp {
                            intrinsic:
                                Some(op @ (WaveIntrinsic::IsFirst | WaveIntrinsic::PrefixSum)),
                            ..
                        } => {
                            let data = self.prefixes.get(id)?;
                            let wave = WaveInstance {
                                site: id,
                                active: &data.active,
                            };
                            SymVal::Scalar(
                                *wave
                                    .encode_at(self.dag, *op, &data.values, &[], Some(lane))?
                                    .words
                                    .first()?,
                            )
                        }
                        IrOp::WaveOp {
                            intrinsic: Some(op),
                            ..
                        } if op.is_quad() => {
                            let data = self.trace.quad_sites.iter().rev().find(|q| &q.id == id)?;
                            let wave = WaveInstance {
                                site: id,
                                active: &data.active,
                            };
                            let result = wave.encode_at(
                                self.dag,
                                *op,
                                &data.values,
                                &data.indices,
                                Some(lane),
                            )?;
                            SymVal::Scalar(*result.words.first()?)
                        }
                        IrOp::WaveOp {
                            intrinsic: Some(_), ..
                        } => caller.vals.get(id)?.clone(),
                        IrOp::ReadBuiltin {
                            builtin: BuiltinKind::SubgroupInvocationId,
                            ..
                        } => SymVal::Scalar(physical),
                        _ => {
                            self.exec_inst(func, inst, path, true, 0);
                            continue;
                        }
                    };
                    self.vals.insert(id.clone(), v);
                }
                if block.id == self.cur_block_id {
                    let values = args
                        .iter()
                        .map(|a| self.eval_val_ref(a, None).as_scalar())
                        .collect::<Option<_>>()?;
                    return Some((path, values));
                }
                match &block.terminator {
                    // A single-target selection wrapper is a straight edge.
                    IrTerminator::Switch {
                        default_target,
                        cases,
                        ..
                    } if cases.is_empty() => {
                        edges.insert((block.id.as_str(), default_target.as_str()), path);
                    }
                    IrTerminator::Branch { target } => {
                        edges.insert((block.id.as_str(), target.as_str()), path);
                    }
                    IrTerminator::CondBranch {
                        cond,
                        true_target,
                        false_target,
                    } if true_target != false_target => {
                        let c = self.eval_bool(cond);
                        edges.insert(
                            (block.id.as_str(), true_target.as_str()),
                            self.filtered(path, c, true),
                        );
                        edges.insert(
                            (block.id.as_str(), false_target.as_str()),
                            self.filtered(path, c, false),
                        );
                    }
                    _ => return None,
                }
            }
            None
        })();
        mark.restore(&mut self.trace);
        caller.restore(self);
        result
    }

    fn filtered(&mut self, path: NodeId, test: NodeId, positive: bool) -> NodeId {
        let cond = if positive {
            self.dag.name(test).to_string()
        } else {
            format!("(not {})", self.dag.name(test))
        };
        self.dag.define(
            "lane_edge",
            Bool,
            format!("(and {} {cond})", self.dag.name(path)),
            vec![path, test],
        )
    }

    fn quad_lane(&mut self) -> NodeId {
        let raw = self
            .dag
            .declare_const(format!("quad_lane_{}", self.thread_tag), Bv(32));
        self.dag.define(
            "quad_lane_index",
            Bv(32),
            format!("(bvand {} #x00000003)", self.dag.name(raw)),
            vec![raw],
        )
    }

    fn quad_threads(&mut self, dims: [u32; 3], group: u32) -> [NodeId; 4] {
        let [x, y, z] = self.trace.tid_nodes;
        let [dx, dy, _] = dims;
        let own = self.dag.define(
            "quad_flat",
            Bv(32),
            format!(
                "(bvadd {} (bvmul #x{dx:08x} (bvadd {} (bvmul #x{dy:08x} {}))))",
                self.dag.name(x),
                self.dag.name(y),
                self.dag.name(z)
            ),
            vec![x, y, z],
        );
        let size = self.dag.lit_bv(u64::from(group), 32);
        self.quad_members(own, size, "thread")
    }

    // Sample without replacement. The first swap puts this invocation
    // at relative slot zero. Each subsequent choice ranges over all
    // remaining members, independently of physical wave numbering.
    fn quad_members(&mut self, own: NodeId, size: NodeId, name: &str) -> [NodeId; 4] {
        let mut swaps = vec![(self.dag.lit_bv(0, 32), own)];
        let mut flat = [own; 4];
        for (i, slot) in flat.iter_mut().enumerate().skip(1) {
            let raw = self
                .dag
                .declare_const(format!("quad_{name}_{}_{i}", self.thread_tag), Bv(32));
            let choice = self.dag.define(
                "quad_pick",
                Bv(32),
                format!(
                    "(bvadd #x{i:08x} (bvurem {} (bvsub {} #x{i:08x})))",
                    self.dag.name(raw),
                    self.dag.name(size)
                ),
                vec![raw, size],
            );
            let mut p = choice;
            for &(a, b) in swaps.iter().rev() {
                let (name, left, right) = (self.dag.name(p), self.dag.name(a), self.dag.name(b));
                p = self.dag.define(
                    "quad_swap",
                    Bv(32),
                    format!(
                        "(ite (= {name} {left}) {right} (ite (= {name} {right}) {left} {name}))"
                    ),
                    vec![p, a, b],
                );
            }
            *slot = p;
            swaps.push((self.dag.lit_bv(i as u64, 32), choice));
        }
        flat
    }

    fn quad_member(&mut self, me: NodeId, q: NodeId, members: [NodeId; 4]) -> NodeId {
        let relative = self.dag.define(
            "quad_relative",
            Bv(32),
            format!("(bvxor {} {})", self.dag.name(me), self.dag.name(q)),
            vec![me, q],
        );
        let mut flat = members[3];
        for i in (0..3).rev() {
            let test = self.dag.define(
                "quad_match",
                Bool,
                format!("(= {} #x{i:08x})", self.dag.name(relative)),
                vec![relative],
            );
            flat = self.dag.select(test, members[i], flat, Bv(32));
        }
        flat
    }

    fn quad_tid(&mut self, flat: NodeId, dims: [u32; 3]) -> [NodeId; 3] {
        let mut stride = 1;
        dims.map(|dim| {
            let id = self.dag.define(
                "quad_tid",
                Bv(32),
                format!(
                    "(bvurem (bvudiv {} #x{stride:08x}) #x{dim:08x})",
                    self.dag.name(flat)
                ),
                vec![flat],
            );
            stride *= dim;
            id
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn quad_at_site(
        &mut self,
        func: &IrFunction,
        plan: &Replay<'_>,
        op: WaveIntrinsic,
        args: &[ValueRef],
        ty: &IrType,
        reach: NodeId,
        prov: &[ProvenanceEntry],
    ) -> Option<SymVal> {
        let members = match self.ir.execution_model.stage {
            ShaderStage::Ps if !plan.needs_tid => None,
            ShaderStage::Cs => {
                let dims = self.ir.execution_model.local_size?;
                let size = dims.into_iter().try_fold(1u32, u32::checked_mul)?;
                if size < 4 || !size.is_multiple_of(4) {
                    return None;
                }
                plan.needs_tid
                    .then(|| (self.quad_threads(dims, size), dims))
            }
            _ => return None,
        };
        let id = plan
            .blocks
            .last()?
            .0
            .instructions
            .get(self.cur_inst_index)?
            .result
            .clone()?;
        let own = args
            .iter()
            .map(|a| self.eval_val_ref(a, None).as_scalar())
            .collect::<Option<Vec<_>>>()?;
        let sort = self.dag.sort_of(own[0])?;
        if !matches!(ty, IrType::Int { .. } | IrType::Float { .. } | IrType::Bool)
            || ir_type_to_sort(Some(ty)) != Some(sort)
            || own
                .get(1)
                .is_some_and(|&idx| self.dag.sort_of(idx) != Some(Bv(32)))
        {
            return None;
        }
        let me = self.quad_lane();
        let mut data = QuadSite {
            id,
            lane: me,
            active: vec![],
            values: vec![],
            indices: vec![],
        };
        // Pixel derivative queries replay the same four input slots.
        // A wider uniformity check needs separate peer namespaces.
        let shared_inputs = self.slice_target == SymExecSliceTarget::Pass2Uniformity
            && self.ir.execution_model.stage == ShaderStage::Ps
            && !self.ir.uses_descriptor_heap()
            && !func
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .any(|i| matches!(i.op, IrOp::ControlBarrier { .. } | IrOp::Call { .. }));
        for i in 0..4 {
            let lane = self.dag.lit_bv(i, 32);
            let tids = if let Some((flat, dims)) = members {
                let member = self.quad_member(me, lane, flat);
                self.quad_tid(member, dims)
            } else {
                self.trace.tid_nodes
            };
            let tag = if shared_inputs {
                format!("quad_q{i}")
            } else {
                format!("{}_quad_q{i}", self.thread_tag)
            };
            let (path, peer) = self.peer(func, plan, args, lane, tag, tids)?;
            if self.dag.sort_of(peer[0]) != Some(sort)
                || peer
                    .get(1)
                    .is_some_and(|&idx| self.dag.sort_of(idx) != Some(Bv(32)))
            {
                return None;
            }
            let current = self.dag.define(
                "quad_current",
                Bool,
                format!("(= {} {})", self.dag.name(me), self.dag.name(lane)),
                vec![me, lane],
            );
            data.active
                .push(self.dag.select(current, reach, path, Bool));
            data.values
                .push(self.dag.select(current, own[0], peer[0], sort));
            if own.len() == 2 {
                data.indices
                    .push(self.dag.select(current, own[1], peer[1], Bv(32)));
            }
        }
        let wave = WaveInstance {
            site: &data.id,
            active: &data.active,
        };
        let result = wave.encode_at(self.dag, op, &data.values, &data.indices, Some(me))?;
        let value = *result.words.first()?;
        if [value, result.valid]
            .into_iter()
            .any(|v| node_is_opaque_tainted(self.dag, v))
        {
            return None;
        }
        let bad = self.dag.define(
            "illegal_quad_lane",
            Bool,
            format!("(not {})", self.dag.name(result.valid)),
            vec![result.valid],
        );
        self.trace.domain_hazards.push(DomainHazardEvent {
            address: None,
            check_id: "pass3.wave.quad_read".into(),
            hazard_cond: bad,
            reach_node: reach,
            provenance: prov.to_vec(),
            detail: format!(
                "{}: {op:?} requires an active target and a uniform in-range lane index",
                data.id
            ),
        });
        self.trace.quad_sites.push(data);
        Some(SymVal::Scalar(value))
    }

    pub(super) fn wave_at_site(
        &mut self,
        func: &IrFunction,
        op: WaveIntrinsic,
        args: &[ValueRef],
        ty: Option<&IrType>,
        reach: NodeId,
        prov: &[ProvenanceEntry],
    ) -> Option<SymVal> {
        if op.is_ballot_count() {
            let lane = self.physical_lane();
            return self.count_ballot(op, args, ty, lane);
        }
        let first = [ValueRef::ConstBool { value: true }];
        let args = if op == WaveIntrinsic::IsFirst && args.is_empty() {
            &first[..]
        } else {
            args
        };
        let indexed = matches!(op, WaveIntrinsic::ReadAt | WaveIntrinsic::QuadReadLaneAt);
        if !func.is_entry || args.len() != if indexed { 2 } else { 1 } {
            return None;
        }
        let plan = Replay::build(
            self.ir,
            func,
            &self.cur_block_id,
            self.cur_inst_index,
            args,
            self.loop_wave.as_ref(),
        )?;
        if op.is_quad() {
            return self.quad_at_site(func, &plan, op, args, ty?, reach, prov);
        }
        let n = match self.ir.execution_model.wave_size {
            Some(32) => 32,
            None | Some(64) => 64,
            _ => return None,
        };
        let dims = match self.ir.execution_model.stage {
            ShaderStage::Cs => self.ir.execution_model.local_size?,
            ShaderStage::Ps => [64, 1, 1],
            _ => return None,
        };
        let group = dims.into_iter().try_fold(1u32, u32::checked_mul)?;
        if group == 0 {
            return None;
        }
        let own = args
            .iter()
            .map(|a| self.eval_val_ref(a, None).as_scalar())
            .collect::<Option<Vec<_>>>()?;
        let sort = self.dag.sort_of(own[0])?;
        let me = self.physical_lane();
        let width = self.wave_width();
        let tag = self.thread_tag.clone();
        let mut active = Vec::new();
        let mut values = Vec::new();
        let mut indices = Vec::new();
        let mut assigned = Vec::new();
        // A physical lane is not SV_GroupIndex. Quantify partial injective
        // assignments when a site observes local IDs or a wave may be short.
        let map_threads = self.ir.execution_model.stage == ShaderStage::Cs
            && group != 1
            && (plan.needs_tid || group < n);
        if map_threads {
            let [x, y, z] = self.trace.tid_nodes;
            let [dx, dy, _] = dims;
            let expr = format!(
                "(bvadd {} (bvmul #x{dx:08x} (bvadd {} (bvmul #x{dy:08x} {}))))",
                self.dag.name(x),
                self.dag.name(y),
                self.dag.name(z)
            );
            assigned.push(self.dag.define("own_flat", Bv(32), expr, vec![x, y, z]));
        }
        for i in 0..n {
            let lane = self.dag.lit_bv(u64::from(i), 32);
            let current = self.dag.define(
                "wave_current",
                Bool,
                format!("(= {} {})", self.dag.name(lane), self.dag.name(me)),
                vec![lane, me],
            );
            if group == 1 {
                active.push(self.filtered(current, reach, true));
                values.push(own[0]);
                if own.len() == 2 {
                    indices.push(own[1]);
                }
                continue;
            }
            let enabled = self
                .dag
                .declare_const(format!("wave_enabled_{tag}_{i}"), Bool);
            let helper = if self.ir.execution_model.stage == ShaderStage::Ps {
                self.dag
                    .declare_const(format!("wave_helper_{tag}_{i}"), Bool)
            } else {
                self.dag.lit_bool(false)
            };
            let mut eligible = self.dag.define(
                "wave_entry",
                Bool,
                format!(
                    "(and (bvult {} {}) (and {} (not {})))",
                    self.dag.name(lane),
                    self.dag.name(width),
                    self.dag.name(enabled),
                    self.dag.name(helper)
                ),
                vec![lane, width, enabled, helper],
            );
            let mut tids = self.trace.tid_nodes;
            if map_threads {
                let flat = self
                    .dag
                    .declare_const(format!("wave_flat_{tag}_{i}"), Bv(32));
                let f = self.dag.name(flat).to_owned();
                let mut deps = assigned.clone();
                deps.push(flat);
                let expr = smt_expr::and(
                    std::iter::once(format!("(bvult {f} #x{group:08x})")).chain(
                        assigned
                            .iter()
                            .map(|&id| format!("(distinct {f} {})", self.dag.name(id))),
                    ),
                );
                let ok = self.dag.define("wave_unique", Bool, expr, deps);
                eligible = self.filtered(eligible, ok, true);
                assigned.push(flat);
                let mut stride = 1;
                for (slot, dim) in tids.iter_mut().zip(dims) {
                    *slot = self.dag.define(
                        "peer_id",
                        Bv(32),
                        format!("(bvurem (bvudiv {f} #x{stride:08x}) #x{dim:08x})"),
                        vec![flat],
                    );
                    stride *= dim;
                }
            }
            let (path, peer) =
                self.peer(func, &plan, args, lane, format!("{tag}_peer{i}"), tids)?;
            let other = self.filtered(eligible, path, true);
            active.push(self.dag.select(current, reach, other, Bool));
            if self.dag.sort_of(peer[0]) != Some(sort) {
                return None;
            }
            values.push(self.dag.select(current, own[0], peer[0], sort));
            if own.len() == 2 {
                if self.dag.sort_of(peer[1]) != Some(Bv(32))
                    || self.dag.sort_of(own[1]) != Some(Bv(32))
                {
                    return None;
                }
                indices.push(self.dag.select(current, own[1], peer[1], Bv(32)));
            }
        }
        let site = format!("{}:{}:{}", func.id, self.cur_block_id, self.cur_inst_index);
        if op == WaveIntrinsic::FSum {
            if !matches!(ty, Some(IrType::Float { width: 32 })) {
                return None;
            }
            let orders = WaveInstance {
                site: &site,
                active: &active,
            }
            .fp_orders(self.dag, &self.hw_fp, &values)?;
            let clean_inputs = !values
                .iter()
                .chain(&active)
                .any(|&n| node_is_opaque_tainted(self.dag, n));
            let exact = clean_inputs && (group <= 2 || exact_integers(self.ir, func, &args[0]));
            let bad = if exact {
                self.dag.lit_bool(false)
            } else {
                let bad = orders.different;
                self.trace.fp_orders.push(FpProbe {
                    orders,
                    active,
                    values,
                    lane: me,
                    mapping: assigned,
                });
                bad
            };
            self.trace.domain_hazards.push(DomainHazardEvent {
                address: None,
                check_id: "pass3.wave.fp_associativity".into(),
                hazard_cond: bad,
                reach_node: reach,
                provenance: prov.to_vec(),
                detail: if exact {
                    format!("{site}: reduction has at most two operands or all partial sums are exact integers")
                } else { format!("{site}: balanced and linear FP32 sums differ") },
            });
            return Some(SymVal::Scalar(self.dag.declare_opaque(
                "wave_sum",
                SmtSort::Fp(32),
                "wave.fp_reduction",
                "floating-point wave reduction order is hardware-dependent",
                vec![reach],
            )));
        }
        let broadcast = WaveInstance {
            site: &site,
            active: &active,
        }
        .encode_at(self.dag, op, &values, &indices, Some(me))?;
        if broadcast
            .words
            .iter()
            .chain([&broadcast.valid])
            .any(|&w| node_is_opaque_tainted(self.dag, w))
        {
            return None;
        }
        if op == WaveIntrinsic::ReadAt {
            let bad = self.dag.define(
                "illegal_lane",
                Bool,
                format!("(not {})", self.dag.name(broadcast.valid)),
                vec![broadcast.valid],
            );
            self.trace.domain_hazards.push(DomainHazardEvent {
                address: None,
                check_id: "pass3.wave.read_lane_at".into(),
                hazard_cond: bad,
                reach_node: reach,
                provenance: prov.to_vec(),
                detail: format!("{site}: index must be uniform and name an active lane"),
            });
        }
        if matches!(op, WaveIntrinsic::IsFirst | WaveIntrinsic::PrefixSum) {
            let id = plan
                .blocks
                .last()?
                .0
                .instructions
                .get(self.cur_inst_index)?
                .result
                .clone()?;
            self.prefixes.insert(id, Prefix { active, values });
        }
        let words = broadcast.words;
        match ty? {
            IrType::Vector { elem, len: 4 }
                if words.len() == 4 && matches!(**elem, IrType::Int { width: 32, .. }) =>
            {
                Some(SymVal::Composite(
                    words.into_iter().map(SymVal::Scalar).collect(),
                ))
            }
            IrType::Struct { fields, .. }
                if fields.len() == 4
                    && words.len() == 4
                    && fields
                        .iter()
                        .all(|f| matches!(f, IrType::Int { width: 32, .. })) =>
            {
                Some(SymVal::Composite(
                    words.into_iter().map(SymVal::Scalar).collect(),
                ))
            }
            t if words.len() == 1 && ir_type_to_sort(Some(t)) == self.dag.sort_of(words[0]) => {
                Some(SymVal::Scalar(words[0]))
            }
            _ => None,
        }
    }
}

struct Replay<'a> {
    blocks: Vec<(&'a IrBlock, &'a [IrInst])>,
    live: BTreeSet<&'a str>,
    needs_tid: bool,
    quad_physical: bool,
}

fn need<'a>(v: &'a ValueRef, live: &mut BTreeSet<&'a str>) -> Option<()> {
    match v {
        ValueRef::Ssa { id } => {
            live.insert(id);
        }
        ValueRef::Undef { .. } => return None,
        _ => {}
    }
    Some(())
}

impl<'a> Replay<'a> {
    fn build(
        ir: &CoreSsaIr,
        func: &'a IrFunction,
        site: &str,
        index: usize,
        args: &'a [ValueRef],
        current: Option<&LoopWave>,
    ) -> Option<Self> {
        let map: BTreeMap<_, _> = func.blocks.iter().map(|b| (b.id.as_str(), b)).collect();
        let quad = matches!(&map.get(site)?.instructions.get(index)?.op,
            IrOp::WaveOp {intrinsic:Some(kind),..} if kind.is_quad());
        let order = compute_rpo(&func.blocks.first()?.id, &map);
        // Replay the acyclic input definitions and this visit only. The
        // header receives the caller's exact uniform counter, never k-1.
        let header = current.map(|c| c.header.as_str());
        let backedge = match header {
            Some(h) => {
                let Some(StructuredControl::LoopMerge { continue_block, .. }) =
                    &map.get(h)?.structured_control
                else {
                    return None;
                };
                Some(continue_block.as_str())
            }
            None => None,
        };
        let mut ancestors = BTreeSet::new();
        let mut todo = vec![map.get(site)?.id.as_str()];
        while let Some(at) = todo.pop() {
            if !ancestors.insert(at) {
                continue;
            }
            if ancestors.len() > 64 {
                return None;
            }
            for b in &func.blocks {
                if b.terminator.targets().contains(&at)
                    && !(Some(at) == header && Some(b.id.as_str()) == backedge)
                {
                    todo.push(&b.id);
                }
            }
        }
        let mut seen = BTreeSet::new();
        let mut blocks = Vec::new();
        for id in order.into_iter().filter(|b| ancestors.contains(b)) {
            let b = map[id];
            seen.insert(id);
            if b.terminator
                .targets()
                .iter()
                .any(|t| seen.contains(t) && !(Some(*t) == header && Some(id) == backedge))
                || Some(id) != header
                    && matches!(
                        b.structured_control,
                        Some(StructuredControl::LoopMerge { .. })
                    )
            {
                return None;
            }
            let prefix = if id == site {
                b.instructions.get(..index)?
            } else {
                &b.instructions
            };
            blocks.push((b, prefix));
        }
        if blocks.first()?.0.id != func.blocks.first()?.id || blocks.last()?.0.id != site {
            return None;
        }
        let mut live = BTreeSet::new();
        for a in args {
            need(a, &mut live)?;
        }
        let mut needed = live.clone();
        let mut needs_tid = false;
        let mut quad_physical = false;
        for &(b, prefix) in blocks.iter().rev() {
            if b.id != site {
                match &b.terminator {
                    IrTerminator::CondBranch { cond, .. } => need(cond, &mut needed)?,
                    IrTerminator::Switch { cases, .. } if cases.is_empty() => {}
                    IrTerminator::Branch { .. } => {}
                    _ => return None,
                }
            }
            for inst in prefix.iter().rev() {
                match &inst.op {
                    IrOp::Call { .. }
                    | IrOp::Opaque {
                        has_side_effects: true,
                        ..
                    }
                    | IrOp::AtomicResource { .. }
                    | IrOp::DxilResourceAtomic { .. }
                    | IrOp::TextureStore { .. }
                    | IrOp::AtomicShared { .. } => return None,
                    // Replaying register copies and control is independent
                    // of external writes. Memory-dependent operands still
                    // require a read-only source.
                    IrOp::StoreResource { .. } => continue,
                    IrOp::Discard { cond } => {
                        need(cond.as_ref()?, &mut needed)?;
                        continue;
                    }
                    _ => {}
                }
                let Some(id) = inst.result.as_deref() else {
                    continue;
                };
                if !needed.remove(id) {
                    continue;
                }
                live.insert(id);
                if live.len() > 256 {
                    return None;
                }
                if matches!(
                    inst.op,
                    IrOp::ReadBuiltin {
                        builtin: BuiltinKind::LocalInvocationId
                            | BuiltinKind::LocalInvocationIndex
                            | BuiltinKind::GlobalInvocationId,
                        ..
                    }
                ) {
                    needs_tid = true
                }
                match &inst.op {
                    // A physical wave lane and a quad coordinate are different
                    // domains. Never replay one using the other's lane number.
                    IrOp::WaveOp {
                        intrinsic: Some(op),
                        ..
                    } if op.is_quad() != quad => return None,
                    IrOp::ReadBuiltin {
                        builtin: BuiltinKind::SubgroupInvocationId,
                        ..
                    } if quad => quad_physical = true,
                    // Prefixes are re-evaluated at the peer lane from the
                    // recorded active mask. Counts also need the peer input.
                    IrOp::WaveOp {
                        intrinsic: Some(WaveIntrinsic::PrefixCount),
                        ..
                    } => return None,
                    IrOp::WaveOp {
                        intrinsic: Some(op),
                        ..
                    } if op.is_ballot_count() => {}
                    IrOp::WaveOp {
                        intrinsic: Some(_), ..
                    } => continue,
                    IrOp::ReadBuiltin {
                        builtin:
                            BuiltinKind::SubgroupInvocationId
                            | BuiltinKind::SubgroupSize
                            | BuiltinKind::FragCoord
                            | BuiltinKind::NumWorkgroups
                            | BuiltinKind::WorkgroupId
                            | BuiltinKind::LocalInvocationId
                            | BuiltinKind::LocalInvocationIndex
                            | BuiltinKind::GlobalInvocationId,
                        ..
                    }
                    | IrOp::LoadInput { .. }
                    | IrOp::Bitcast { .. }
                    | IrOp::FpToUi { .. }
                    | IrOp::FpToSi { .. }
                    | IrOp::FAbs { .. }
                    | IrOp::FNeg { .. }
                    | IrOp::ExtMath {
                        func:
                            MathFunc::Abs
                            | MathFunc::Saturate
                            | MathFunc::FMin
                            | MathFunc::FMax
                            | MathFunc::FClamp,
                        ..
                    }
                    | IrOp::UiToFp { .. }
                    | IrOp::SiToFp { .. }
                    | IrOp::FAdd { .. }
                    | IrOp::FSub { .. }
                    | IrOp::FMul { .. }
                    | IrOp::CompositeExtract { .. }
                    | IrOp::CompositeConstruct { .. }
                    | IrOp::CompositeInsert { .. }
                    | IrOp::VectorShuffle { .. }
                    | IrOp::LoadStructured { .. }
                    | IrOp::IAdd { .. }
                    | IrOp::ISub { .. }
                    | IrOp::IMul { .. }
                    | IrOp::BitAnd { .. }
                    | IrOp::BitOr { .. }
                    | IrOp::BitXor { .. }
                    | IrOp::BitNot { .. }
                    | IrOp::LShr { .. }
                    | IrOp::Shl { .. }
                    | IrOp::AShr { .. }
                    | IrOp::ICmp { .. }
                    | IrOp::FCmp { .. }
                    | IrOp::LogicalAnd { .. }
                    | IrOp::LogicalOr { .. }
                    | IrOp::LogicalNot { .. }
                    | IrOp::Select { .. }
                    | IrOp::ZExt { .. }
                    | IrOp::Trunc { .. }
                    | IrOp::SExt { .. }
                    | IrOp::Copy { .. }
                    | IrOp::Const { .. } => {}
                    IrOp::LoadResource { resource_id, .. }
                        if matches!(
                            ir.resource_by_id(resource_id)?.kind,
                            ResourceKind::UniformBuffer
                                | ResourceKind::RawBufferSrv
                                | ResourceKind::StructuredBufferSrv
                                | ResourceKind::StorageBuffer
                        ) && !ir.resource_by_id(resource_id)?.writable => {}

                    _ => return None,
                }
                needed.extend(inst.op.referenced_ssa_ids());
            }
            for phi in &b.phis {
                if needed.remove(phi.result.as_str()) {
                    live.insert(&phi.result);
                    if Some(b.id.as_str()) == header {
                        if current?.counter != phi.result {
                            return None;
                        }
                        continue;
                    }
                    for inc in &phi.incomings {
                        need(&inc.value, &mut needed)?;
                    }
                }
            }
        }
        needed.is_empty().then_some(Self {
            blocks,
            live,
            needs_tid,
            quad_physical,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rspirv::{
        dr::Operand,
        spirv::{GroupOperation, Op},
    };
    use sv_spirv_frontend::{
        lower_spirv_to_core_ir, SourceMapResolver, SpirvLowerOptions, SpirvModuleView,
    };

    #[test]
    fn subgroup_scope_and_cluster_are_checked_through_pass_three() {
        let source="enable subgroups; @compute @workgroup_size(32) fn main(@builtin(local_invocation_index) i:u32){ _=subgroupAdd(i);}";
        let bytes = sv_wgsl_frontend::compile_wgsl(source, std::path::Path::new("case.wgsl"), None)
            .unwrap();
        for clustered in [false, true] {
            let mut view = SpirvModuleView::from_bytes(&bytes).unwrap();
            let op = view
                .module
                .functions
                .iter_mut()
                .flat_map(|f| &mut f.blocks)
                .flat_map(|b| &mut b.instructions)
                .find(|i| i.class.opcode == Op::GroupNonUniformIAdd)
                .unwrap();
            if clustered {
                op.operands[1] = Operand::GroupOperation(GroupOperation::ClusteredReduce);
                op.operands.push(op.operands[2].clone());
            } else {
                let Operand::IdScope(id) = op.operands[0] else {
                    panic!()
                };
                let sv_spirv_frontend::SpirvConst::Int { value, .. } =
                    view.constants.get_mut(&id).unwrap()
                else {
                    panic!()
                };
                *value = 2;
            }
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
            let requirements = crate::ShaderCapabilityRequirements::from_core_ir(&ir);
            assert!(requirements.required_features.contains("wave_ops"));
            assert!(requirements.unresolved.contains("features"));
            let out = crate::run_pass3_core_ir(
                &ir,
                None,
                &SolverDispatcher::discover(SolverConfig {
                    choice: SolverChoice::Z3,
                    ..Default::default()
                }),
            )
            .unwrap();
            assert!(out
                .iter()
                .any(|o| o.check_id == "pass3.coverage" && o.verdict() == Verdict::Unknown));
        }
    }

    #[test]
    fn fp32_reduction_requires_wave_support_and_leaves_features_resolved() {
        let ir = sv_wgsl_frontend::lower_wgsl_to_core_ir(
            "enable subgroups; @compute @workgroup_size(32) fn main(){_=subgroupAdd(0.0);}",
            std::path::Path::new("case.wgsl"),
            &SpirvLowerOptions {
                unit_id: "fp".into(),
                entry_name: None,
                fp_mode_override: None,
            },
        )
        .unwrap();
        let req = crate::ShaderCapabilityRequirements::from_core_ir(&ir);
        assert!(req.required_features.contains("wave_ops"));
        assert!(!req.unresolved.contains("features"));
    }

    #[test]
    fn fp32_reduction_preserves_opaque_taint_even_for_single_lane_group() {
        let ir = sv_wgsl_frontend::lower_wgsl_to_core_ir(
            "enable subgroups; @group(0) @binding(0) var<storage,read> src:array<f32,1>; @group(0) @binding(1) var<storage,read_write> dst:array<f32,1>; @compute @workgroup_size(1) fn main(){dst[0]=1.0;dst[0]=subgroupAdd(src[0]);}",
            std::path::Path::new("case.wgsl"),
            &SpirvLowerOptions {
                unit_id: "fp_opaque".into(),
                entry_name: None,
                fp_mode_override: None,
            },
        )
        .unwrap();
        let (out, _, _) = crate::run_pass3_core_ir_with_flags(
            &ir,
            None,
            &SolverDispatcher::discover(SolverConfig {
                choice: SolverChoice::Z3,
                ..Default::default()
            }),
            EngineFeatureFlags {
                enable_sep_heap: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            out.iter()
                .any(|o| o.check_id == "pass3.wave.fp_associativity"
                    && o.verdict() == Verdict::Unknown),
            "{out:?}"
        );
    }

    #[test]
    fn ballot_counts_require_wave_features() {
        let ir=sv_wgsl_frontend::lower_wgsl_to_core_ir("enable subgroups; @compute @workgroup_size(32) fn main(){_=subgroupBallotBitCount(vec4<u32>(1u));}",std::path::Path::new("case.wgsl"),&SpirvLowerOptions{unit_id:"count".into(),entry_name:None,fp_mode_override:None}).unwrap();
        let req = crate::ShaderCapabilityRequirements::from_core_ir(&ir);
        assert!(req.required_features.contains("wave_ops"));
        assert!(!req.unresolved.contains("features"));
    }
}
