use super::*;

fn mapping(dc: &DomainContract) -> bool {
    !dc.heap_mapping.is_empty()
        && dc.validate_heaps().is_ok()
        && dc.heap_mapping.iter().all(|m| {
            let slot = |i| {
                dc.heap(m.heap)?
                    .slots
                    .iter()
                    .find(|s| s.slot == i && s.initialized && !s.writable)
            };
            matches!((slot(m.old_slot),slot(m.new_slot)),(Some(a),Some(b))
            if a.allocation_id == b.allocation_id && a.view_kind == b.view_kind
                && a.base_offset_bytes == b.base_offset_bytes
                && a.byte_length == b.byte_length
                && a.byte_length_symbol == b.byte_length_symbol
                && a.element_stride == b.element_stride
                && a.format.eq_ignore_ascii_case(&b.format))
        })
}

pub(super) fn preflight(
    old: &CoreSsaIr,
    new: &CoreSsaIr,
    dc: Option<&DomainContract>,
    dispatcher: &SolverDispatcher,
) -> Result<Option<String>, PassError> {
    let heaps = old.uses_descriptor_heap() || new.uses_descriptor_heap();
    if heaps && !dc.is_some_and(mapping) {
        return Ok(Some("missing or inconsistent explicit heap mapping".into()));
    }
    for (ir, lhs) in [(old, true), (new, false)] {
        let reads_lane = ir
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.instructions)
            .any(|i| {
                matches!(
                    i.op,
                    IrOp::WaveOp {
                        intrinsic: Some(WaveIntrinsic::ReadAt),
                        ..
                    }
                )
            });
        if !heaps && !reads_lane {
            continue;
        }
        // Removing unmapped candidates makes pass3.initialized a proof
        // that the whole reachable selection is covered by the mapping.
        let mut side = dc.cloned();
        if let Some(c) = &mut side {
            if c.active_contracts(&ir.unit_id) != c.active_contracts(&new.unit_id) {
                return Ok(Some("different dynamic safety premises".into()));
            }
            for (kind, h) in [
                (DescriptorHeapKind::ResourceHeap, &mut c.resource_heap),
                (DescriptorHeapKind::SamplerHeap, &mut c.sampler_heap),
            ] {
                if let Some(h) = h {
                    h.slots.retain(|s| {
                        c.heap_mapping.iter().any(|m| {
                            m.heap == kind && (if lhs { m.old_slot } else { m.new_slot }) == s.slot
                        })
                    });
                }
            }
        }
        let mut checks = crate::pass3_safety::run_pass3_core_ir(ir, side.as_ref(), dispatcher)?;
        if heaps {
            checks.extend(crate::pass2_uniformity::run_pass2_core_ir_with_contract(
                ir,
                side.as_ref(),
                dispatcher,
            )?);
        }
        if let Some(f) = checks
            .iter()
            .find(|o| !matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven))
        {
            return Ok(Some(format!(
                "{}: dynamic access or mapping not established ({}, {:?})",
                ir.unit_id,
                f.check_id,
                f.verdict()
            )));
        }
    }
    Ok(None)
}
