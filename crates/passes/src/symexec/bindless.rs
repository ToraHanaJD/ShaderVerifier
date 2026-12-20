//! Finite descriptors select views. Only allocation identity and absolute
//! BV64 address identify a byte. All invalid candidates have separate checks.
use super::*;
use SmtSort::{Bool, Bv};

fn property_matches(slot: &DescriptorSlot, [flags, layout]: [u32; 2]) -> bool {
    let kind = flags & 255;
    let expected = match kind {
        14 => DescriptorView::Sampler,
        13 => DescriptorView::CBV,
        _ if flags & 4096 != 0 => DescriptorView::UAV,
        _ => DescriptorView::SRV,
    };
    if slot.view_kind != expected {
        return false;
    }
    let fmt = slot.format.to_ascii_lowercase();
    match kind {
        14 => fmt == "sampler",
        13 => fmt == "cbv",
        12 => {
            matches!(fmt.as_str(), "structured" | "structuredbuffer")
                && slot.element_stride == layout
                && layout != 0
        }
        11 => matches!(fmt.as_str(), "raw" | "byteaddressbuffer") && slot.element_stride == 1,
        10 => {
            slot.element_stride == 4
                && matches!(
                    (fmt.as_str(), layout),
                    ("r32_uint", 261) | ("r32_sint", 260) | ("r32_float", 265)
                )
        }
        1..=9 => fmt.starts_with("texture"),
        _ => false,
    }
}

fn handle_words(v: SymVal) -> Option<[NodeId; 4]> {
    let SymVal::Composite(items) = v else {
        return None;
    };
    let [idx, sampler, flags, layout] = items.as_slice() else {
        return None;
    };
    Some([
        idx.as_scalar()?,
        sampler.as_scalar()?,
        flags.as_scalar()?,
        layout.as_scalar()?,
    ])
}

impl<'a> CoreIrSymExec<'a> {
    /// Static DXIL registers do not encode a length or guarantee distinct
    /// allocations. Accept only an explicit, fixed host correspondence.
    pub(super) fn static_buffer(&self, r: &ResourceDecl) -> Option<&'a DescriptorSlot> {
        self.static_view(r)
            .filter(|s| s.base_offset_bytes.is_multiple_of(4))
    }

    pub(super) fn static_view(&self, r: &ResourceDecl) -> Option<&'a DescriptorSlot> {
        let heap = self.descriptors?.resource_heap.as_ref()?;
        if !heap.synchronized || heap.async_replacement {
            return None;
        }
        let number = self.bindings.slot(&r.id)?;
        let slot = heap.slots.iter().find(|s| s.slot == number)?;
        let stride = match r.kind {
            ResourceKind::StructuredBufferSrv if !r.writable => Some(r.stride_bytes?),
            ResourceKind::StructuredBufferUav | ResourceKind::StorageBuffer if r.writable => {
                Some(r.stride_bytes?)
            }
            ResourceKind::RawBufferSrv if !r.writable => None,
            ResourceKind::RawBufferUav if r.writable => None,
            _ => return None,
        };
        (slot.slot < heap.valid_length && slot.matches_static_buffer(r.writable, stride))
            .then_some(slot)
    }

    pub(super) fn buffer_count(&self, r: &ResourceDecl) -> Option<u64> {
        let Some((slot, length)) = self
            .static_buffer(r)
            .and_then(|s| Some((s, s.byte_length?)))
        else {
            return r.element_count;
        };
        let stride = if matches!(
            r.kind,
            ResourceKind::RawBufferSrv | ResourceKind::RawBufferUav
        ) {
            1
        } else {
            slot.element_stride
        };
        let available = length.saturating_sub(slot.base_offset_bytes) / u64::from(stride);
        Some(available.min(r.element_count.unwrap_or(u64::MAX)))
    }

    fn slot_byte_limit_bv64(&mut self, slot: &DescriptorSlot) -> Option<NodeId> {
        match (slot.byte_length, &slot.byte_length_symbol) {
            (Some(len), None) => Some(self.dag.lit_bv(len, 64)),
            (None, Some(name)) => {
                // The contract compiler and witness pins use this same global
                // constant across both lanes and distinct-allocation replay.
                let n = self.dag.declare_host_bv32(sanitize_smt_ident(name));
                Some(self.dag.define(
                    "allocation_limit",
                    Bv(64),
                    format!("((_ zero_extend 32) {})", self.dag.name(n)),
                    vec![n],
                ))
            }
            _ => None,
        }
    }

    pub(super) fn view_fits(
        &mut self,
        slot: &DescriptorSlot,
        offset: NodeId,
        span: u64,
    ) -> Option<NodeId> {
        let limit = self.slot_byte_limit_bv64(slot)?;
        let expr = smt_expr::byte_range_fits(
            slot.base_offset_bytes,
            self.dag.name(offset),
            span,
            self.dag.name(limit),
        );
        Some(
            self.dag
                .define("fits_view", Bool, expr, vec![offset, limit]),
        )
    }

    pub(super) fn byte_product(&mut self, index: NodeId, stride: u32) -> NodeId {
        self.dag.define(
            "byte_product",
            Bv(64),
            format!(
                "(bvmul ((_ zero_extend 32) {}) #x{stride:016x})",
                self.dag.name(index)
            ),
            vec![index],
        )
    }

    fn heap_check(&mut self, name: &str, valid: NodeId, reach: NodeId, prov: &[ProvenanceEntry]) {
        let bad = self.dag.define(
            "descriptor_error",
            Bool,
            format!("(not {})", self.dag.name(valid)),
            vec![valid],
        );
        self.trace.domain_hazards.push(DomainHazardEvent {
            address: None,
            check_id: format!("pass3.bindless.{name}"),
            hazard_cond: bad,
            reach_node: reach,
            provenance: prov.to_vec(),
            detail: format!("descriptor heap {name}"),
        });
    }

    fn slot_match(&mut self, idx: NodeId, slot: u32) -> NodeId {
        self.dag.define(
            "matches_slot",
            Bool,
            format!("(= {} #x{slot:08x})", self.dag.name(idx)),
            vec![idx],
        )
    }

    fn any_slot(&mut self, indices: Vec<NodeId>) -> NodeId {
        match indices.as_slice() {
            [] => self.dag.lit_bool(false),
            [only] => *only,
            _ => self.dag.define(
                "slot_set",
                Bool,
                sv_ir::smt_expr::or(indices.iter().map(|&n| self.dag.name(n).to_owned())),
                indices,
            ),
        }
    }

    pub(super) fn descriptor_op(
        &mut self,
        inst: &IrInst,
        reach: NodeId,
        prov: Vec<ProvenanceEntry>,
    ) -> SymVal {
        if let Some(v) = self.try_descriptor(inst, reach, &prov) {
            return v;
        }
        self.trace.unknown_effects.push(OpaqueRef {
            node: inst.result.clone().unwrap_or_default(),
            op_name: "bindless".into(),
            reason:
                "requires a synchronized directly indexed snapshot and a supported read-only layout"
                    .into(),
        });
        self.symbolic_memory_value("unresolved_descriptor", inst.ty.as_ref(), &[reach], true)
    }

    fn try_descriptor(
        &mut self,
        inst: &IrInst,
        reach: NodeId,
        prov: &[ProvenanceEntry],
    ) -> Option<SymVal> {
        let dc = self.descriptors;
        match &inst.op {
            IrOp::CreateHeapHandle {
                heap,
                index,
                non_uniform,
            } => {
                let idx = self.eval_val_ref(index, None).as_scalar()?;
                if self.dag.sort_of(idx) != Some(Bv(32)) {
                    return None;
                }
                if !non_uniform {
                    self.trace.uniformity_sites.push(UniformitySiteEvent {
                        kind: UniformitySiteKind::Bindless(idx),
                        reach_node: reach,
                        active_after_discard: reach,
                        provenance: prov.to_vec(),
                        detail: format!("{heap:?} without NonUniformResourceIndex"),
                    });
                }
                let snapshot = dc?.heap(*heap)?;
                if !snapshot.direct_indexing_enabled
                    || snapshot.async_replacement
                    || !snapshot.synchronized
                    || dc?.validate_heaps().is_err()
                {
                    return None;
                }
                let in_range = self.dag.define(
                    "heap_range",
                    Bool,
                    format!(
                        "(bvult {} #x{:08x})",
                        self.dag.name(idx),
                        snapshot.valid_length
                    ),
                    vec![idx],
                );
                self.heap_check("index", in_range, reach, prov);
                let slots = snapshot
                    .slots
                    .iter()
                    .filter(|s| s.initialized)
                    .map(|s| self.slot_match(idx, s.slot))
                    .collect();
                let initialized = self.any_slot(slots);
                self.heap_check("initialized", initialized, reach, prov);
                let sampler = self.dag.lit_bool(*heap == DescriptorHeapKind::SamplerHeap);
                let zero = self.dag.lit_bv(0, 32);
                Some(SymVal::Composite(
                    [idx, sampler, zero, zero].map(SymVal::Scalar).to_vec(),
                ))
            }
            IrOp::AnnotateHeapHandle { handle, properties } => {
                let [idx, sampler, _, _] = handle_words(self.eval_val_ref(handle, None))?;
                let is_sampler = properties[0] & 255 == 14;
                let kind = if is_sampler {
                    DescriptorHeapKind::SamplerHeap
                } else {
                    DescriptorHeapKind::ResourceHeap
                };
                let correct = if is_sampler {
                    sampler
                } else {
                    self.dag.define(
                        "resource_type",
                        Bool,
                        format!("(not {})", self.dag.name(sampler)),
                        vec![sampler],
                    )
                };
                self.heap_check("heap_type", correct, reach, prov);
                let slots = dc?
                    .heap(kind)?
                    .slots
                    .iter()
                    .filter(|s| s.initialized && property_matches(s, *properties))
                    .map(|s| self.slot_match(idx, s.slot))
                    .collect();
                let valid = self.any_slot(slots);
                self.heap_check("view", valid, reach, prov);
                if properties[0] & 4096 != 0 {
                    return None;
                }
                let [a, b] = properties.map(|v| self.dag.lit_bv(u64::from(v), 32));
                Some(SymVal::Composite(
                    [idx, sampler, a, b].map(SymVal::Scalar).to_vec(),
                ))
            }
            IrOp::HeapLoad {
                handle,
                opcode,
                index,
                field_offset,
                mask,
            } => {
                let [idx, sampler, flags, layout] = handle_words(self.eval_val_ref(handle, None))?;
                let element = self.eval_val_ref(index, None).as_scalar()?;
                if self.dag.sort_of(element) != Some(Bv(32)) {
                    return None;
                }
                let IrType::Struct { fields, .. } = inst.ty.as_ref()? else {
                    return None;
                };
                let slots = &dc?.resource_heap.as_ref()?.slots;
                let count = match opcode {
                    58 | 59 => 4,
                    68 => 1,
                    139 => 8 - (*mask)?.leading_zeros(),
                    _ => return None,
                };
                if count == 0 || count > 4 || fields.len() < count as usize {
                    return None;
                }
                let mut components = Vec::new();
                let mut valid = Vec::new();
                for s in slots.iter().filter(|s| s.initialized && !s.writable) {
                    let fmt = s.format.to_ascii_lowercase();
                    let (kind, stride) = match (*opcode, fmt.as_str()) {
                        (139, "structured" | "structuredbuffer") => (12, s.element_stride),
                        (139, "raw" | "byteaddressbuffer") => (11, 1),
                        (68, "r32_uint" | "r32_sint" | "r32_float") => (10, 4),
                        (59, "cbv") => (13, 16),
                        (58, "cbv") => (13, 1),
                        _ => continue,
                    };
                    if !matches!(
                        (kind, s.view_kind),
                        (13, DescriptorView::CBV) | (10..=12, DescriptorView::SRV)
                    ) {
                        continue;
                    }
                    let hit = self.slot_match(idx, s.slot);
                    let mut test = format!(
                        "(and {} (not {}) (= {} #x{kind:08x})",
                        self.dag.name(hit),
                        self.dag.name(sampler),
                        self.dag.name(flags)
                    );
                    if kind == 12 {
                        test.push_str(&format!(" (= {} #x{stride:08x})", self.dag.name(layout)));
                    }
                    test.push(')');
                    let take = self.dag.define(
                        "heap_candidate",
                        Bool,
                        test,
                        vec![hit, sampler, flags, layout],
                    );
                    valid.push(take);
                    let active = self.dag.define(
                        "access_slot",
                        Bool,
                        format!("(and {} {})", self.dag.name(reach), self.dag.name(take)),
                        vec![reach, take],
                    );
                    let bytes = u64::from(count) * 4;
                    let span = u64::from(*field_offset) + bytes;
                    let base = s.base_offset_bytes.checked_add(u64::from(*field_offset));
                    let product = self.byte_product(element, stride);
                    let fits = if kind != 12 || span <= u64::from(stride) {
                        self.view_fits(s, product, span)?
                    } else {
                        self.dag.lit_bool(false)
                    };
                    self.heap_check("address", fits, active, prov);
                    components.push((take, product, base.unwrap_or(0), &s.allocation_id));
                }
                let compatible = self.any_slot(valid);
                self.heap_check("load_type", compatible, reach, prov);
                let mut result = Vec::new();
                for (j, ty) in fields.iter().enumerate() {
                    let sort = ir_type_to_sort(Some(ty))?;
                    if j >= count as usize || mask.is_some_and(|m| m & (1 << j) == 0) {
                        result.push(SymVal::Scalar(self.dag.declare_opaque(
                            "heap_status",
                            sort,
                            "bindless",
                            "masked component or status",
                            vec![idx],
                        )));
                        continue;
                    }
                    if !matches!(sort, Bv(32) | SmtSort::Fp(32)) {
                        return None;
                    }
                    let mut bits = self.dag.lit_bv(0, 32);
                    for &(take, product, base, allocation) in &components {
                        let mut bytes = Vec::new();
                        for byte in (0..4).rev() {
                            let off = base.wrapping_add((j * 4 + byte) as u64);
                            let address = self.dag.define(
                                "absolute_byte",
                                Bv(64),
                                format!("(bvadd {} #x{off:016x})", self.dag.name(product)),
                                vec![product],
                            );
                            bytes.push(self.dag.initial_memory_read(
                                &format!("heap:{allocation}"),
                                "snapshot_byte",
                                address,
                                None,
                                Bv(8),
                            ));
                        }
                        let expr = format!(
                            "(concat {} (concat {} (concat {} {})))",
                            self.dag.name(bytes[0]),
                            self.dag.name(bytes[1]),
                            self.dag.name(bytes[2]),
                            self.dag.name(bytes[3])
                        );
                        let word = self.dag.define("heap_word", Bv(32), expr, bytes);
                        bits = self.dag.select(take, word, bits, Bv(32));
                    }
                    result.push(SymVal::Scalar(if sort == Bv(32) {
                        bits
                    } else {
                        self.dag.bitcast(bits, sort)
                    }));
                }
                Some(SymVal::Composite(result))
            }
            _ => None,
        }
    }
}
