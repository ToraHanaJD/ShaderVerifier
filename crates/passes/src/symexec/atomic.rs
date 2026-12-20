//! Buffer addresses are relative to a fixed view. The exclusive end of
//! its allocation is absolute. Check overflow before accepting the end.
use super::*;
use SmtSort::{Bool, Bv};

#[derive(Debug, Clone)]
pub struct UavAccess {
    pub resource_id: String,
    pub allocation: Option<String>,
    pub address: NodeId,
    pub relative: NodeId,
    pub bytes: u64,
    pub is_atomic: bool,
    pub is_write: bool,
    pub epoch: usize,
    pub reach_node: NodeId,
    pub provenance: Vec<ProvenanceEntry>,
}

pub(super) fn uav_fence(scope: &str, semantics: u32) -> bool {
    matches!(scope, "Device" | "Workgroup" | "CrossDevice")
        && semantics & 0x40 != 0
        && matches!(semantics & 0x1e, 8 | 16)
}

fn stride(r: &ResourceDecl) -> Option<u32> {
    match r.kind {
        ResourceKind::RawBufferUav => Some(1),
        ResourceKind::StructuredBufferUav => {
            r.stride_bytes.filter(|&s| s >= 4 && s.is_multiple_of(4))
        }
        ResourceKind::StorageBuffer => {
            let mut t = &r.ty;
            while let IrType::Struct { fields, .. } = t {
                let [field] = fields.as_slice() else {
                    return None;
                };
                t = field;
            }
            if let IrType::Array { elem, .. } = t {
                t = elem;
            }
            matches!(
                t,
                IrType::Int { width: 32, .. } | IrType::Float { width: 32 }
            )
            .then_some(r.stride_bytes.unwrap_or(4))
            .filter(|s| *s >= 4 && s.is_multiple_of(4))
        }
        _ => None,
    }
}

impl CoreIrSymExec<'_> {
    // An opaque branch remains a safety dependency even when its arms
    // reconverge before the next bounded access.
    pub(super) fn atomic_dependency(&mut self, n: NodeId) {
        if self.slice_target != SymExecSliceTarget::Pass3Safety
            || (!self.writes.has_resource_atomic && self.ir.shared_memory.is_empty())
            || !node_is_opaque_tainted(self.dag, n)
        {
            return;
        }
        for o in self.dag.collect_slice(&[n]).opaque_refs {
            if matches!(
                o.op_name.as_str(),
                "dxil.resource_atomic" | "spirv.resource_atomic" | "shared.atomic_result"
            ) {
                self.trace.unknown_effects.push(OpaqueRef {
                    op_name: "atomic_control".into(),
                    ..o
                });
            }
        }
    }

    // BV32 * BV32 + BV32 fits BV64. The address is only used for
    // overlap after the separate view-relative bounds obligation.
    fn offset(&mut self, idx: NodeId, pitch: u32, field: NodeId) -> NodeId {
        let expr = format!(
            "(bvadd (bvmul ((_ zero_extend 32) {}) {}) ((_ zero_extend 32) {}))",
            self.dag.name(idx),
            smt_expr::wide(u64::from(pitch)),
            self.dag.name(field)
        );
        self.dag
            .define("byte_offset", Bv(64), expr, vec![idx, field])
    }

    #[allow(clippy::too_many_arguments)]
    fn record_uav(
        &mut self,
        r: &ResourceDecl,
        offset: NodeId,
        bytes: u64,
        atomic: bool,
        write: bool,
        active: NodeId,
        prov: &[ProvenanceEntry],
    ) {
        let slot = self.static_view(r);
        let allocation = slot.map(|s| s.allocation_id.clone());
        let base = slot.map_or(0, |s| s.base_offset_bytes);
        let address = if base == 0 {
            offset
        } else {
            self.dag.define(
                "absolute_byte",
                Bv(64),
                // An out-of-view start already has its own bounds check.
                // Never wrap it into the low bytes of another valid view.
                format!(
                    "(ite (bvule {0} {1}) (bvadd {2} {0}) {3})",
                    self.dag.name(offset),
                    smt_expr::wide(u64::MAX - base),
                    smt_expr::wide(base),
                    smt_expr::wide(u64::MAX)
                ),
                vec![offset],
            )
        };
        self.trace.uav_accesses.push(UavAccess {
            resource_id: r.id.clone(),
            allocation,
            address,
            relative: offset,
            bytes,
            is_atomic: atomic,
            is_write: write,
            epoch: self.uav_epoch,
            reach_node: active,
            provenance: prov.to_vec(),
        });
    }

    pub(super) fn plain_access(
        &mut self,
        func: &IrFunction,
        i: &IrInst,
        r: &ResourceDecl,
        idx: NodeId,
        active: NodeId,
        prov: &[ProvenanceEntry],
    ) -> u64 {
        let uav = matches!(
            r.kind,
            ResourceKind::RawBufferUav
                | ResourceKind::StructuredBufferUav
                | ResourceKind::StorageBuffer
        );
        if uav {
            self.atomic_dependency(idx);
        }
        let race = uav && self.slice_target == SymExecSliceTarget::Pass3WorkgroupRaces;
        if !race
            && !(matches!(
                r.kind,
                ResourceKind::RawBufferUav | ResourceKind::RawBufferSrv
            ) && self.bindings.slot(&r.id).is_some())
        {
            return 4;
        }
        let (component, bytes, write) = match &i.op {
            IrOp::StoreResource {
                component,
                value,
                write_mask,
                ..
            } => {
                let width = infer_val_ref_byte_size(func, value).unwrap_or(4);
                let span = u64::from(8 - write_mask.leading_zeros()) * 4;
                (*component, width.min(span), true)
            }
            IrOp::LoadResource { component, .. } => {
                // The fifth DXIL result field carries residency status.
                let width = if matches!(&i.ty,Some(IrType::Struct{fields,..}) if fields.len()==5) {
                    let mut end = 4;
                    for user in func.blocks.iter().flat_map(|b| &b.instructions) {
                        if let IrOp::CompositeExtract {
                            composite: ValueRef::Ssa { id },
                            indices,
                        } = &user.op
                        {
                            if Some(id) == i.result.as_ref() {
                                if let [lane @ 0..=3] = indices.as_slice() {
                                    end = end.max(4 * (u64::from(*lane) + 1))
                                }
                            }
                        }
                    }
                    end
                } else {
                    i.ty.as_ref().and_then(IrType::byte_size).unwrap_or(4)
                };
                (*component, width, false)
            }
            _ => return 4,
        };
        if !race {
            return bytes;
        }
        let address = if let (Some(pitch), Some(field)) =
            (stride(r), component.unwrap_or(0).checked_mul(4))
        {
            let f = self.dag.lit_bv(u64::from(field), 32);
            self.offset(idx, pitch, f)
        } else {
            self.dag.declare_opaque(
                "uav_address",
                Bv(64),
                "uav",
                "unknown byte layout",
                vec![idx],
            )
        };
        self.record_uav(r, address, bytes, false, write, active, prov);
        bytes
    }

    pub(super) fn resource_atomic(
        &mut self,
        i: &IrInst,
        id: &str,
        active: NodeId,
        prov: Vec<ProvenanceEntry>,
    ) -> SymVal {
        self.sep_heap.fence();
        let mut deps = vec![active];
        let dxil = matches!(i.op, IrOp::DxilResourceAtomic { .. });
        let name = if dxil {
            "dxil.resource_atomic"
        } else {
            "spirv.resource_atomic"
        };
        let result = self.checked_atomic(i, id, active, &prov, &mut deps);
        let reason = "atomic contents depend on invocation order";
        let node = self.dag.declare_opaque(
            "atomic_result",
            ir_type_to_sort(i.ty.as_ref()).unwrap_or(Bv(32)),
            name,
            reason,
            deps,
        );
        // Pass 4 also needs a relational model of the externally visible
        // memory update. Pass 3 only depends on its safety obligations.
        if result.is_none() || self.slice_target == SymExecSliceTarget::Full {
            self.trace.unknown_effects.push(OpaqueRef {
                node: self.dag.name(node).into(),
                op_name: name.into(),
                reason: if result.is_none() {
                    format!("{id}: unresolved buffer extent, layout, operation or payload")
                } else {
                    reason.into()
                },
            });
        }
        SymVal::Scalar(node)
    }

    fn checked_atomic(
        &mut self,
        i: &IrInst,
        id: &str,
        active: NodeId,
        prov: &[ProvenanceEntry],
        deps: &mut Vec<NodeId>,
    ) -> Option<()> {
        let r = self.ir.resource_by_id(id)?;
        let (index, field, write, values) = match &i.op {
            IrOp::DxilResourceAtomic {
                opcode, operands, ..
            } if matches!(
                r.kind,
                ResourceKind::RawBufferUav | ResourceKind::StructuredBufferUav
            ) =>
            {
                match (opcode, operands.as_slice()) {
                    (
                        78,
                        [ValueRef::ConstInt {
                            value: 0..=8,
                            width: 32,
                            ..
                        }, c0, c1, _, v],
                    ) => (c0, Some(c1), true, vec![v]),
                    (79, [c0, c1, _, cmp, v]) => (c0, Some(c1), true, vec![cmp, v]),
                    _ => return None,
                }
            }
            IrOp::AtomicResource {
                index,
                atomic_op,
                value,
                compare_value,
                ..
            } if r.kind == ResourceKind::StorageBuffer => {
                match (atomic_op.as_str(), value, compare_value) {
                    ("AtomicLoad" | "AtomicIIncrement" | "AtomicIDecrement", None, None)
                    | ("AtomicCompareExchange" | "AtomicCompareExchangeWeak", Some(_), Some(_))
                    | (
                        "AtomicStore" | "AtomicExchange" | "AtomicIAdd" | "AtomicISub"
                        | "AtomicSMin" | "AtomicSMax" | "AtomicUMin" | "AtomicUMax" | "AtomicAnd"
                        | "AtomicOr" | "AtomicXor",
                        Some(_),
                        None,
                    ) => {}
                    _ => return None,
                }
                (
                    index,
                    None,
                    atomic_op != "AtomicLoad",
                    value.iter().chain(compare_value).collect(),
                )
            }
            _ => return None,
        };
        let mut known = true;
        for v in values {
            let x = self.eval_val_ref(v, None);
            known &= !matches!(v, ValueRef::Undef { .. })
                && x.as_scalar().is_some_and(|n| {
                    self.dag.sort_of(n) == Some(Bv(32)) && !node_is_opaque_tainted(self.dag, n)
                });
            x.flatten_scalars(deps);
        }
        if self.ir.execution_model.stage != ShaderStage::Cs
            || !r.writable
            || !r.missing_layout_decorations.is_empty()
            || i.ty
                .as_ref()
                .is_some_and(|t| !matches!(t, IrType::Int { width: 32, .. }))
            || matches!(index, ValueRef::Undef { .. })
        {
            return None;
        }
        let pitch = stride(r)?;
        if r.kind == ResourceKind::StorageBuffer {
            let mut element = &r.ty;
            while let IrType::Struct { fields, .. } = element {
                element = fields.first()?;
            }
            if let IrType::Array { elem, .. } = element {
                element = elem;
            }
            if !matches!(element, IrType::Int { width: 32, .. }) {
                return None;
            }
        }
        let idx = self.eval_val_ref(index, None).as_scalar()?;
        let member = if r.kind == ResourceKind::StructuredBufferUav {
            let v = field?;
            if matches!(v, ValueRef::Undef { .. }) {
                return None;
            }
            self.eval_val_ref(v, None).as_scalar()?
        } else {
            self.dag.lit_bv(0, 32)
        };
        if self.dag.sort_of(idx) != Some(Bv(32)) || self.dag.sort_of(member) != Some(Bv(32)) {
            return None;
        }
        let offset = self.offset(idx, pitch, member);
        deps.push(offset);
        self.record_uav(r, offset, 4, true, write, active, prov);
        let view = self.static_view(r);
        if view.is_none() && self.bindings.slot(id).is_some() {
            return None;
        }
        if view.is_none() && r.element_count.is_none() {
            return None;
        }
        let base = view.map_or(0, |s| s.base_offset_bytes);
        let fits = if let Some(slot) = view {
            Some(self.view_fits(slot, offset, 4)?)
        } else {
            None
        };
        let available = r.byte_size.unwrap_or(u64::MAX).min(
            r.element_count
                .map_or(u64::MAX, |n| n.saturating_mul(u64::from(pitch))),
        );
        let off = self.dag.name(offset);
        let mut bad = vec![available.checked_sub(4).map_or_else(
            || "true".into(),
            |limit| format!("(bvugt {off} {})", smt_expr::wide(limit)),
        )];
        if let Some(fits) = fits {
            bad.push(format!("(not {})", self.dag.name(fits)));
        }
        if r.kind == ResourceKind::StructuredBufferUav {
            bad.push(format!(
                "(bvugt ((_ zero_extend 32) {}) {})",
                self.dag.name(member),
                smt_expr::wide(u64::from(pitch) - 4)
            ));
        }
        let misaligned = if base.is_multiple_of(4) {
            format!("(distinct ((_ extract 1 0) {off}) #b00)")
        } else {
            "true".into()
        };
        for (check, expr) in [
            ("pass3.oob.buffer", smt_expr::or(bad)),
            ("pass3.alignment.buffer", misaligned),
        ] {
            let mut roots = vec![offset];
            roots.extend(fits);
            let hazard_cond = self.dag.define("atomic_address", Bool, expr, roots);
            self.trace.domain_hazards.push(DomainHazardEvent {
                address: Some(HazardAddress::ByteOffset(offset)),
                check_id: check.into(),
                hazard_cond,
                reach_node: active,
                provenance: prov.to_vec(),
                detail: format!(
                    "{id}: four-byte atomic at byte offset {}",
                    self.dag.name(offset)
                ),
            });
        }
        known.then_some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sv_spirv_frontend::SpirvLowerOptions;
    fn lower(source: &str) -> CoreSsaIr {
        sv_wgsl_frontend::lower_wgsl_to_core_ir(
            source,
            std::path::Path::new("compute.wgsl"),
            &SpirvLowerOptions {
                unit_id: "unit".into(),
                entry_name: None,
                fp_mode_override: None,
            },
        )
        .unwrap()
    }
    fn run(ir: &CoreSsaIr) -> Vec<ObligationReceipt> {
        crate::run_pass3_core_ir(
            ir,
            None,
            &SolverDispatcher::discover(SolverConfig {
                choice: SolverChoice::Z3,
                ..Default::default()
            }),
        )
        .unwrap()
    }

    #[test]
    fn atomic_load_is_read_and_full_barrier_is_required() {
        let mut ir=lower("var<workgroup> count:atomic<u32>;@compute @workgroup_size(8) fn main(){ _=atomicLoad(&count); atomicStore(&count,0u); }");
        let mut dag = SmtDag::new();
        let trace = CoreIrSymExec::execute_entry(&ir, &mut dag, "main", "a", 8);
        assert_eq!(
            trace
                .shared_accesses
                .iter()
                .map(|e| (e.is_atomic, e.is_write))
                .collect::<Vec<_>>(),
            [(true, false), (true, true)]
        );
        let op = ir
            .functions
            .iter_mut()
            .flat_map(|f| &mut f.blocks)
            .flat_map(|b| &mut b.instructions)
            .find(|i| matches!(&i.op,IrOp::AtomicShared{atomic_op,..} if atomic_op=="AtomicStore"))
            .unwrap();
        op.op = IrOp::StoreShared {
            shared_id: ir.shared_memory[0].id.clone(),
            index: ValueRef::const_u32(0),
            member_indices: vec![],
            value: ValueRef::const_u32(0),
        };
        assert!(run(&ir)
            .iter()
            .any(|o| o.check_id == "pass3.race.workgroup" && o.verdict() == Verdict::Violation));
    }

    #[test]
    fn storage_load_and_plain_write_observe_uav_epochs() {
        for (fence, conflict) in [
            ("", true),
            ("workgroupBarrier();", true),
            ("storageBarrier();", false),
        ] {
            let mut ir=lower(&format!("@group(0) @binding(0) var<storage,read_write> dst:array<atomic<u32>,8>;@compute @workgroup_size(8) fn main(@builtin(local_invocation_index) t:u32){{_=atomicLoad(&dst[0]);{fence}atomicStore(&dst[t],1u);}}"));
            let store=ir.functions.iter_mut().flat_map(|f|&mut f.blocks).flat_map(|b|&mut b.instructions)
                .find(|i|matches!(&i.op,IrOp::AtomicResource{atomic_op,..} if atomic_op=="AtomicStore")).unwrap();
            if let IrOp::AtomicResource {
                resource_id,
                index,
                value: Some(v),
                ..
            } = &store.op
            {
                store.op = IrOp::StoreResource {
                    resource_id: resource_id.clone(),
                    index: index.clone(),
                    component: None,
                    write_mask: 1,
                    value: v.clone(),
                };
            }
            let result = run(&ir);
            assert_eq!(
                result
                    .iter()
                    .any(|o| o.check_id == "pass3.race.uav" && o.verdict() == Verdict::Violation),
                conflict,
                "{result:?}"
            );
            if !conflict {
                assert!(result.iter().all(|o| o.verdict() == Verdict::Proven))
            }
        }
    }

    #[test]
    fn implicit_increment_and_workgroup_size_bound() {
        for (width, expected) in [(16, true), (1024, true), (1025, false)] {
            let mut ir=lower("var<workgroup> count:atomic<u32>;var<workgroup> dst:array<u32,1024>;@compute @workgroup_size(8,2,1) fn main(){atomicStore(&count,0u);workgroupBarrier();let i=atomicAdd(&count,1u);dst[i]=i;}");
            if width != 16 {
                ir.execution_model.local_size = Some([width, 1, 1]);
            }
            for i in ir
                .functions
                .iter_mut()
                .flat_map(|f| &mut f.blocks)
                .flat_map(|b| &mut b.instructions)
            {
                if let IrOp::AtomicShared {
                    atomic_op, value, ..
                } = &mut i.op
                {
                    if atomic_op == "AtomicIAdd" {
                        *atomic_op = "AtomicIIncrement".into();
                        *value = None;
                    }
                }
            }
            let mut dag = SmtDag::new();
            let trace = CoreIrSymExec::execute_entry(&ir, &mut dag, "main", "a", 8);
            assert_eq!(trace.append_sites.len(), usize::from(expected));
            if let Some(site) = trace.append_sites.first() {
                assert!(dag
                    .extra_assertions
                    .contains(&format!("(bvult {} #x{width:08x})", dag.name(site.index))));
            }
        }
    }
}
