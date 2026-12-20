//! Frame rules for shared offsets and scalar buffer elements or raw byte spans.
//! All bounds and reachability predicates still go through ordinary execution.
use super::*;

fn word(ty: &IrType) -> bool {
    ty.bitcast_shape() == Some((None, 32))
}

fn literal(v: &ValueRef) -> Option<u32> {
    match v {
        ValueRef::ConstInt {
            width: 32, value, ..
        } => u32::try_from(*value)
            .ok()
            .or_else(|| i32::try_from(*value).ok().map(i32::cast_unsigned)),
        _ => None,
    }
}

struct IndexProof<'a> {
    defs: BTreeMap<&'a str, &'a IrInst>,
    counter: Option<&'a str>,
    range: Affine,
    size: [u32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Affine {
    max: u32,
    step: u32,
    // Guaranteed trailing zeros for every possible invocation and iteration.
    zeros: u32,
}

impl Affine {
    fn scaled(self, k: u32) -> Option<Self> {
        Some(Self {
            max: self.max.checked_mul(k)?,
            step: self.step.checked_mul(k)?,
            zeros: self.zeros.checked_add(k.trailing_zeros())?.min(32),
        })
    }
    fn disjoint(&self, kind: &ResourceKind) -> bool {
        match kind {
            ResourceKind::RawBufferUav => {
                self.zeros >= 2 && self.step >= 4 && self.max.checked_add(3).is_some()
            }
            ResourceKind::StructuredBufferUav | ResourceKind::StorageBuffer => self.step > 0,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum BaseAtom {
    LocalIndex,
    LocalId(u32),
    SubgroupLane,
}

/// A non-wrapping index is the sum of its coordinate terms, step * counter
/// and offset. Unlike the counter coefficient, bounds.step includes the
/// minimum stride of the induction variable.
struct LinearIndex {
    terms: BTreeMap<BaseAtom, u32>,
    step: u32,
    offset: u32,
    bounds: Affine,
}

impl LinearIndex {
    fn constant(&self) -> Option<u32> {
        (self.terms.is_empty() && self.step == 0).then_some(self.offset)
    }

    fn coordinate(atom: BaseAtom, max: u32) -> Self {
        Self {
            terms: BTreeMap::from([(atom, 1)]),
            step: 0,
            offset: 0,
            bounds: Affine {
                max,
                step: 0,
                zeros: 0,
            },
        }
    }

    fn scaled(mut self, k: u32) -> Option<Self> {
        self.bounds = self.bounds.scaled(k)?;
        self.step = self.step.checked_mul(k)?;
        self.offset = self.offset.checked_mul(k)?;
        if k == 0 {
            self.terms.clear();
        } else {
            for coeff in self.terms.values_mut() {
                *coeff = coeff.checked_mul(k)?;
            }
        }
        Some(self)
    }

    fn add(mut self, rhs: Self, bit_or: bool) -> Option<Self> {
        let (a, b) = (self.bounds, rhs.bounds);
        // DXC may replace addition with OR when the fields cannot overlap.
        if bit_or && u64::from(a.max) >= 1u64 << b.zeros && u64::from(b.max) >= 1u64 << a.zeros {
            return None;
        }
        self.bounds = Affine {
            max: a.max.checked_add(b.max)?,
            step: a.step.checked_add(b.step)?,
            zeros: a.zeros.min(b.zeros),
        };
        self.step = self.step.checked_add(rhs.step)?;
        self.offset = self.offset.checked_add(rhs.offset)?;
        for (atom, coeff) in rhs.terms {
            let entry = self.terms.entry(atom).or_default();
            *entry = entry.checked_add(coeff)?;
        }
        Some(self)
    }
}

impl IndexProof<'_> {
    fn affine(&self, v: &ValueRef, depth: u8) -> Option<Affine> {
        Some(self.linear(v, depth)?.bounds)
    }

    // Every intermediate must fit BV32 before applying modular semantics.
    fn linear(&self, v: &ValueRef, depth: u8) -> Option<LinearIndex> {
        let next = depth.checked_sub(1)?;
        if let Some(c) = literal(v) {
            return Some(LinearIndex {
                terms: BTreeMap::new(),
                step: 0,
                offset: c,
                bounds: Affine {
                    max: c,
                    step: 0,
                    zeros: c.trailing_zeros(),
                },
            });
        }
        let ValueRef::Ssa { id } = v else { return None };
        if Some(id.as_str()) == self.counter {
            return Some(LinearIndex {
                terms: BTreeMap::new(),
                step: 1,
                offset: 0,
                bounds: self.range,
            });
        }
        let inst = self.defs.get(id.as_str())?;
        if !matches!(inst.ty, Some(IrType::Int { width: 32, .. })) {
            return None;
        }
        let visit = |x: &ValueRef| self.linear(x, next);
        let local_id = |axis: u32| {
            Some(LinearIndex::coordinate(
                BaseAtom::LocalId(axis),
                self.size.get(axis as usize)?.checked_sub(1)?,
            ))
        };
        match &inst.op {
            IrOp::ReadBuiltin {
                builtin: BuiltinKind::LocalInvocationIndex,
                ..
            } => Some(LinearIndex::coordinate(
                BaseAtom::LocalIndex,
                self.size
                    .into_iter()
                    .try_fold(1u32, u32::checked_mul)?
                    .checked_sub(1)?,
            )),
            IrOp::ReadBuiltin {
                builtin: BuiltinKind::LocalInvocationId,
                component: Some(axis),
            } => local_id(*axis),
            IrOp::ReadBuiltin {
                builtin: BuiltinKind::SubgroupInvocationId,
                component: None,
            } => Some(LinearIndex::coordinate(BaseAtom::SubgroupLane, 63)),
            IrOp::CompositeExtract {
                composite: ValueRef::Ssa { id },
                indices,
            } if matches!(
                self.defs.get(id.as_str())?.op,
                IrOp::ReadBuiltin {
                    builtin: BuiltinKind::LocalInvocationId,
                    component: None
                }
            ) =>
            {
                let [axis] = indices.as_slice() else {
                    return None;
                };
                local_id(*axis)
            }
            IrOp::Copy { src } | IrOp::Const { value: src } => visit(src),
            IrOp::IAdd { lhs, rhs } | IrOp::BitOr { lhs, rhs } => {
                visit(lhs)?.add(visit(rhs)?, matches!(inst.op, IrOp::BitOr { .. }))
            }
            IrOp::IMul { lhs, rhs } => {
                let (a, b) = (visit(lhs)?, visit(rhs)?);
                match b.constant() {
                    Some(k) => a.scaled(k),
                    None => b.scaled(a.constant()?),
                }
            }
            IrOp::Shl { lhs, rhs } => {
                visit(lhs)?.scaled(1u32.checked_shl(visit(rhs)?.constant()?)?)
            }
            _ => None,
        }
    }

    fn shared_frame(&self, stores: &[&ValueRef], loads: &[&ValueRef]) -> Option<()> {
        let (first, rest) = stores.split_first()?;
        if rest.is_empty() && loads.iter().all(|index| index == first) {
            return (self.affine(first, 16)?.step > 0).then_some(());
        }
        let base = self.linear(first, 16)?;
        if base.step == 0 || base.bounds.step == 0 {
            return None;
        }
        let offset = |index| {
            let value = self.linear(index, 16)?;
            (value.terms == base.terms && value.step == base.step).then_some(value.offset)
        };
        let mut offsets = BTreeSet::from([base.offset]);
        for index in rest {
            if !offsets.insert(offset(index)?) {
                return None;
            }
        }
        // Even the largest offset precedes the smallest in the next
        // iteration. The separate two-lane race check still applies.
        if offsets.last()?.checked_sub(*offsets.first()?)? >= base.step {
            return None;
        }
        for index in loads {
            if !offsets.contains(&offset(index)?) {
                return None;
            }
        }
        Some(())
    }
}

pub(crate) fn coordinate_bounds(
    ir: &CoreSsaIr,
    func: &IrFunction,
    region: &BTreeSet<&str>,
    init: &ValueRef,
) -> Option<(u32, u32)> {
    let size = ir.execution_model.local_size?;
    let group = size.into_iter().try_fold(1u32, u32::checked_mul)?;
    if ir.execution_model.stage != ShaderStage::Cs
        || !(1..=1024).contains(&group)
        || !matches!(ir.execution_model.wave_size, None | Some(32 | 64))
    {
        return None;
    }
    let proof = IndexProof {
        defs: func
            .blocks
            .iter()
            .filter(|b| !region.contains(b.id.as_str()))
            .flat_map(|b| &b.instructions)
            .filter_map(|i| Some((i.result.as_deref()?, i)))
            .collect(),
        counter: None,
        range: Affine {
            max: 0,
            step: 0,
            zeros: 0,
        },
        size,
    };
    let range = proof.affine(init, 16)?;
    Some((range.max, range.zeros))
}

pub(super) struct WriteFrame {
    pub uavs: BTreeSet<String>,
    pub local_arrays: BTreeSet<String>,
    pub shared: BTreeSet<String>,
}

fn scalar_store(func: &IrFunction, proof: &IndexProof<'_>, v: &ValueRef) -> bool {
    match v {
        ValueRef::ConstInt { width: 32, .. } | ValueRef::ConstFloat { width: 32, .. } => true,
        ValueRef::Ssa { id } => {
            proof
                .defs
                .get(id.as_str())
                .and_then(|i| i.ty.as_ref())
                .is_some_and(word)
                || func
                    .blocks
                    .iter()
                    .flat_map(|b| &b.phis)
                    .any(|p| &p.result == id && word(&p.ty))
        }
        _ => false,
    }
}

// DXIL ResRet for a scalar structured load includes four data lanes and
// status. A four-byte stride permits only lane zero in this frame.
fn scalar_load(r: &ResourceDecl, ty: &IrType) -> bool {
    word(ty)
        || (r.kind == ResourceKind::StructuredBufferUav
            && r.stride_bytes == Some(4)
            && matches!(ty,IrType::Struct{fields,..} if fields.len()==5 && fields.iter().all(word)))
}

impl CoreIrSymExec<'_> {
    pub(super) fn access_limit(&self, r: &ResourceDecl) -> Option<u64> {
        let count = self.buffer_count(r)?;
        if matches!(
            r.kind,
            ResourceKind::RawBufferUav | ResourceKind::RawBufferSrv
        ) {
            // Raw indices denote bytes. Include the trailing three bytes.
            return Some(
                count
                    .min(r.byte_size.unwrap_or(u64::MAX))
                    .min(1u64 << 32)
                    .saturating_sub(3),
            );
        }
        if !matches!(
            r.kind,
            ResourceKind::StructuredBufferUav
                | ResourceKind::StructuredBufferSrv
                | ResourceKind::StorageBuffer
        ) {
            return Some(count);
        }
        Some(match (r.byte_size, r.stride_bytes) {
            (Some(n), Some(s)) if s > 0 => count.min(n / u64::from(s)),
            _ => count,
        })
    }

    fn has_extent(&self, r: &ResourceDecl) -> bool {
        self.static_buffer(r).is_some() || self.access_limit(r).is_some_and(|n| n > 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn buffer_access(
        &mut self,
        r: &ResourceDecl,
        index: &ValueRef,
        idx: NodeId,
        active: NodeId,
        is_write: bool,
        raw_bytes: u64,
        prov: &[ProvenanceEntry],
    ) {
        let element_count = self.access_limit(r);
        let view_fits = if let Some(slot) = self.static_buffer(r) {
            // A structured index selects a whole element. Raw indices count bytes.
            let (stride, span) = if matches!(
                r.kind,
                ResourceKind::RawBufferSrv | ResourceKind::RawBufferUav
            ) {
                (1, raw_bytes)
            } else {
                (slot.element_stride, u64::from(slot.element_stride))
            };
            let offset = self.byte_product(idx, stride);
            self.view_fits(slot, offset, span)
        } else {
            None
        };
        if view_fits.is_none()
            && self.bindings.slot(&r.id).is_some()
            && matches!(
                r.kind,
                ResourceKind::RawBufferSrv
                    | ResourceKind::RawBufferUav
                    | ResourceKind::StructuredBufferSrv
                    | ResourceKind::StructuredBufferUav
            )
        {
            self.trace.incomplete_control.push(OpaqueRef {
                node: r.id.clone(),
                op_name: "static buffer".into(),
                reason: "incompatible static buffer descriptor".into(),
            });
            return;
        }
        if view_fits.is_some()
            || element_count.is_some_and(|n| {
                check_index(r, index, n)
                    || (local_array(r) && self.trace.summarized_uavs.contains(&r.id))
            })
        {
            self.trace.buffer_accesses.push(BufferAccessEvent {
                resource_id: r.id.clone(),
                resource_name: r.name.clone(),
                element_count,
                view_fits,
                is_write,
                index_node: idx,
                reach_node: active,
                provenance: prov.to_vec(),
            });
        }
    }

    pub(super) fn write_frame(
        &self,
        func: &IrFunction,
        region: &[&IrBlock],
        iv: crate::k_induction::Induction<'_>,
    ) -> Option<WriteFrame> {
        let mut shared = BTreeMap::<&String, Vec<&ValueRef>>::new();
        let mut loads = BTreeMap::<&String, Vec<&ValueRef>>::new();
        let mut stores = BTreeMap::new();
        let mut local_arrays = BTreeSet::new();
        for i in region.iter().flat_map(|b| &b.instructions) {
            if let IrOp::StoreShared {
                shared_id, index, ..
            } = &i.op
            {
                shared.entry(shared_id).or_default().push(index);
            }
            if let IrOp::LoadShared {
                shared_id, index, ..
            } = &i.op
            {
                loads.entry(shared_id).or_default().push(index);
            }
            if let IrOp::StoreResource {
                resource_id, index, ..
            } = &i.op
            {
                let r = self.ir.resource_by_id(resource_id)?;
                if local_array(r) {
                    if !r.element_count.is_some_and(|n| n > 0) {
                        return None;
                    }
                    local_arrays.insert(resource_id.clone());
                } else if stores.insert(resource_id, index).is_some() {
                    return None;
                }
            }
        }
        if !local_arrays.is_empty()
            && !matches!(
                self.ir.execution_model.stage,
                ShaderStage::Cs | ShaderStage::Ps
            )
        {
            return None;
        }
        if stores.is_empty() && shared.is_empty() {
            return Some(WriteFrame {
                local_arrays,
                uavs: BTreeSet::new(),
                shared: BTreeSet::new(),
            });
        }
        if iv.order != crate::k_induction::InductionOrder::UnsignedUp
            || self.slice_target == SymExecSliceTarget::Full
            || self.ir.execution_model.stage != ShaderStage::Cs
            || self.ir.uses_descriptor_heap()
            || self
                .descriptors
                .is_some_and(|d| d.validate_heaps().is_err())
        {
            return None;
        }
        let proof = IndexProof {
            defs: func
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .filter_map(|i| Some((i.result.as_deref()?, i)))
                .collect(),
            counter: Some(iv.counter),
            range: Affine {
                max: iv.counter_max,
                step: iv.stride.unwrap_or(32),
                zeros: iv.zeros,
            },
            size: self.ir.execution_model.local_size?,
        };
        for (id, indices) in &shared {
            proof.shared_frame(indices, loads.get(id).map_or(&[], Vec::as_slice))?;
        }
        let shared = shared.into_keys().cloned().collect();
        if stores.is_empty() {
            return Some(WriteFrame {
                local_arrays,
                uavs: BTreeSet::new(),
                shared,
            });
        }
        let mut allocations = BTreeSet::new();
        for (&id, &index) in &stores {
            let r = self.ir.resource_by_id(id)?;
            if !r.writable
                || !r.missing_layout_decorations.is_empty()
                || !self.has_extent(r)
                || !proof.affine(index, 16)?.disjoint(&r.kind)
            {
                return None;
            }
            if r.kind != ResourceKind::RawBufferUav
                && !r
                    .stride_bytes
                    .is_some_and(|s| s >= 4 && s.is_multiple_of(4))
            {
                return None;
            }
            if let Some(slot) = self.static_buffer(r) {
                if !allocations.insert(&slot.allocation_id) {
                    return None;
                }
            } else if self.bindings.slot(id).is_some() {
                // An invalid host mapping cannot be discarded in favor of the IR extent.
                return None;
            }
        }
        if stores.len() > 1 && allocations.len() != stores.len() {
            return None;
        }
        // Include preheader/continuation views: an alias there could bypass
        // the havoc or race with the loop. Never infer separation from IDs.
        for b in &func.blocks {
            let inside = region.iter().any(|block| block.id == b.id);
            for inst in &b.instructions {
                let (id, index) = match &inst.op {
                    IrOp::LoadResource {
                        resource_id, index, ..
                    }
                    | IrOp::LoadStructured {
                        resource_id, index, ..
                    }
                    | IrOp::StoreResource {
                        resource_id, index, ..
                    } => (resource_id, index),
                    IrOp::AtomicResource { .. }
                    | IrOp::DxilResourceAtomic { .. }
                    | IrOp::Call { .. }
                    | IrOp::TextureStore { .. }
                    | IrOp::TextureLoad { .. }
                    | IrOp::TextureSampleExplicitLod { .. }
                    | IrOp::TextureSampleImplicitLod { .. }
                    | IrOp::Opaque { .. } => return None,
                    _ => continue,
                };
                let r = self.ir.resource_by_id(id)?;
                if !stores.contains_key(id) {
                    if (matches!(
                        r.kind,
                        ResourceKind::PushConstant | ResourceKind::UniformBuffer
                    ) && !r.writable)
                        || (r.kind == ResourceKind::Other && r.set_or_space == 99)
                    {
                        continue;
                    }
                    let src = self.static_buffer(r)?;
                    if allocations.len() != stores.len() || allocations.contains(&src.allocation_id)
                    {
                        return None;
                    }
                    if inside {
                        if !self.has_extent(r) || !r.readable || r.writable {
                            return None;
                        }
                        match &inst.op {
                            IrOp::LoadStructured { .. } => {}
                            IrOp::LoadResource {
                                component: None, ..
                            } if word(inst.ty.as_ref()?) => {}
                            _ => return None,
                        }
                    }
                    continue;
                }
                if inside && stores[id] != index {
                    return None;
                }
                // Other sites on this resource also participate in the two-lane check.
                if !inside
                    && literal(index).is_none()
                    && !matches!(index,ValueRef::Ssa{id}
                    if matches!(proof.defs.get(id.as_str())?.ty,Some(IrType::Int{width:32,..})))
                {
                    return None;
                }
                match &inst.op {
                    IrOp::StoreResource {
                        value,
                        component: None,
                        write_mask,
                        ..
                    } if (*write_mask == 1
                        || (*write_mask == 15 && r.kind == ResourceKind::StorageBuffer))
                        && scalar_store(func, &proof, value) => {}
                    IrOp::LoadResource {
                        component: None, ..
                    } if r.readable && scalar_load(r, inst.ty.as_ref()?) => {}
                    _ => return None,
                }
            }
        }
        Some(WriteFrame {
            local_arrays,
            uavs: stores.into_keys().cloned().collect(),
            shared,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(op: IrOp) -> IrInst {
        IrInst {
            result: None,
            ty: Some(IrType::Int {
                width: 32,
                signed: false,
            }),
            op,
            fp_flags: None,
            provenance_id: None,
        }
    }

    fn shared_indices(max: u32, stores: &[&str], loads: &[&str]) -> bool {
        let arg = ValueRef::ssa;
        let c = ValueRef::const_u32;
        let mul = |id, k| {
            op(IrOp::IMul {
                lhs: arg(id),
                rhs: c(k),
            })
        };
        let add = |lhs, rhs| op(IrOp::IAdd { lhs: arg(lhs), rhs });
        let or = |id, k| {
            op(IrOp::BitOr {
                lhs: arg(id),
                rhs: c(k),
            })
        };
        let tid = op(IrOp::ReadBuiltin {
            builtin: BuiltinKind::LocalInvocationIndex,
            component: None,
        });
        let coord = |component| {
            op(IrOp::ReadBuiltin {
                builtin: BuiltinKind::LocalInvocationId,
                component,
            })
        };
        let mut xyz = coord(None);
        xyz.ty = Some(IrType::Vector {
            elem: Box::new(IrType::Int {
                width: 32,
                signed: false,
            }),
            len: 3,
        });
        let defs = [
            ("tid", tid),
            ("xyz", xyz),
            ("axis", coord(Some(0))),
            ("other", coord(Some(1))),
            (
                "extract",
                op(IrOp::CompositeExtract {
                    composite: arg("xyz"),
                    indices: vec![0],
                }),
            ),
            (
                "lane",
                op(IrOp::ReadBuiltin {
                    builtin: BuiltinKind::SubgroupInvocationId,
                    component: None,
                }),
            ),
            ("base", mul("tid", 16)),
            ("a", mul("i", 4)),
            ("b", mul("i", 4)),
            ("c", mul("i", 4)),
            ("d", mul("i", 4)),
            ("x", add("a", c(0))),
            ("y", add("b", c(1))),
            ("z", add("c", c(2))),
            ("w", add("d", c(3))),
            ("tx", add("base", arg("x"))),
            ("ty", add("y", arg("base"))),
            ("tz", add("base", arg("z"))),
            ("tw", add("w", arg("base"))),
            ("sx", add("axis", arg("x"))),
            ("sy", add("extract", arg("y"))),
            ("oy", add("other", arg("y"))),
            ("ly", add("lane", arg("y"))),
            ("zero", mul("tid", 0)),
            ("plain", add("zero", arg("x"))),
            ("two", mul("i", 2)),
            (
                "three",
                op(IrOp::IMul {
                    lhs: arg("fixed"),
                    rhs: arg("i"),
                }),
            ),
            ("three1", add("three", c(1))),
            ("three2", add("three", c(2))),
            ("next", add("two", c(2))),
            ("duplicate", add("d", c(1))),
            ("varying", add("a", arg("tid"))),
            (
                "shift",
                op(IrOp::Shl {
                    lhs: arg("i"),
                    rhs: c(2),
                }),
            ),
            ("low", or("shift", 3)),
            ("overlap", or("shift", 4)),
            ("past", add("d", c(4))),
            ("fixed", op(IrOp::Const { value: c(3) })),
            ("copy", op(IrOp::Copy { src: arg("shift") })),
            ("read", add("copy", arg("fixed"))),
        ];
        let proof = IndexProof {
            counter: Some("i"),
            range: Affine {
                max,
                step: 1,
                zeros: 0,
            },
            size: [8, 1, 1],
            defs: defs.iter().map(|(name, inst)| (*name, inst)).collect(),
        };
        let refs = |names: &[&str]| names.iter().copied().map(ValueRef::ssa).collect::<Vec<_>>();
        let (stores, loads) = (refs(stores), refs(loads));
        proof
            .shared_frame(
                &stores.iter().collect::<Vec<_>>(),
                &loads.iter().collect::<Vec<_>>(),
            )
            .is_some()
    }

    #[test]
    fn shared_frame_canonicalizes_independent_products_and_loads() {
        let stores = ["x", "y", "z", "w"];
        assert!(shared_indices(3, &stores, &["x", "read", "low"]));
        assert!(shared_indices(3, &["tx", "ty", "tz", "tw"], &["ty"]));
        assert!(shared_indices(
            3,
            &["three", "three1", "three2"],
            &["three1"]
        ));
        assert!(shared_indices(3, &["sx", "sy"], &["sy"]));
        assert!(shared_indices(3, &["plain", "y"], &["x"]));
        assert!(shared_indices(3, &["w"], &["read"]));
        assert!(!shared_indices(3, &stores, &["past"]));
        assert!(!shared_indices(3, &stores, &["unknown"]));
    }

    #[test]
    fn shared_frame_rejects_overlap_duplicates_and_different_bases() {
        for pair in [
            ["two", "next"],
            ["y", "duplicate"],
            ["varying", "y"],
            ["x", "fixed"],
            ["x", "three1"],
            ["sx", "oy"],
            ["sx", "ly"],
        ] {
            assert!(!shared_indices(3, &pair, &[]), "{pair:?}");
        }
    }

    #[test]
    fn shared_frame_checks_each_upper_bound_and_bit_field() {
        let max = u32::MAX >> 2;
        assert!(shared_indices(max, &["x", "low"], &["w"]));
        assert!(!shared_indices(max + 1, &["x", "low"], &[]));
        assert!(!shared_indices(max, &["y", "past"], &[]));
        assert!(!shared_indices(3, &["y", "overlap"], &[]));
        assert!(!shared_indices(3, &["x", "w"], &["overlap"]));
    }

    #[test]
    fn affine_certificate_excludes_wrap_misalignment_and_overlap() {
        let arg = ValueRef::ssa;
        let shift = op(IrOp::Shl {
            lhs: arg("i"),
            rhs: ValueRef::const_u32(2),
        });
        let add = op(IrOp::IAdd {
            lhs: arg("offset"),
            rhs: ValueRef::const_u32(4),
        });
        let or = op(IrOp::BitOr {
            lhs: arg("i"),
            rhs: ValueRef::const_u32(256),
        });
        let mut proof = IndexProof {
            counter: Some("i"),
            range: Affine {
                max: 254,
                step: 1,
                zeros: 0,
            },
            size: [1; 3],
            defs: BTreeMap::from([("offset", &shift), ("sum", &add), ("or", &or)]),
        };
        let raw = &ResourceKind::RawBufferUav;
        assert!(!proof.affine(&arg("i"), 16).unwrap().disjoint(raw));
        assert!(proof.affine(&arg("sum"), 16).unwrap().disjoint(raw));
        assert!(proof.affine(&arg("or"), 16).is_some());
        proof.range.max = 256;
        assert!(proof.affine(&arg("or"), 16).is_none());
        proof.range.max = u32::MAX >> 2;
        assert!(proof.affine(&arg("offset"), 16).unwrap().disjoint(raw));
        assert!(proof.affine(&arg("sum"), 16).is_none());
        proof.range.max += 1;
        assert!(proof.affine(&arg("offset"), 16).is_none());
        assert!(!Affine {
            max: 9,
            step: 4,
            zeros: 0
        }
        .disjoint(raw));
    }
}
