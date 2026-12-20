use super::*;

impl CoreIrSymExec<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn structured_read(
        &mut self,
        inst: &IrInst,
        id: &str,
        index: &ValueRef,
        offset: u32,
        mask: Option<u8>,
        active: NodeId,
        prov: Vec<ProvenanceEntry>,
    ) -> SymVal {
        let ty = inst.ty.as_ref();
        let index_value = self.eval_val_ref(index, None);
        let mut deps = vec![active];
        index_value.flatten_scalars(&mut deps);
        let layout = self.ir.resource_by_id(id).and_then(|res| {
            let (bytes, enabled) = ty?.structured_layout(res, offset, mask)?;
            Some((res, res.stride_bytes?, bytes, enabled))
        });
        let (
            Some((res, stride, bytes, enabled)),
            Some(IrType::Struct { fields, .. }),
            SymVal::Scalar(idx),
        ) = (layout, ty, index_value)
        else {
            return self.symbolic_memory_value("structured_layout", ty, &deps, true);
        };
        if self.dag.sort_of(idx) != Some(SmtSort::Bv(32)) {
            return self.symbolic_memory_value("structured_index", ty, &deps, true);
        }
        self.buffer_access(res, index, idx, active, false, 4, &prov);
        let region = self.resource_heap_region(res);
        if !self.initial_srv_available(res) {
            deps.push(self.dag.declare_opaque(
                "structured_alias",
                SmtSort::Bool,
                "structured binding alias",
                "structured inputs may share backing with an output",
                vec![idx],
            ));
            return self.symbolic_memory_value("structured_history", ty, &deps, true);
        }
        let fixed = match index {
            ValueRef::ConstInt { value, .. } => Some(i64::from(*value as u32)),
            _ => None,
        };
        let mut spans = Vec::new();
        let mut values = Vec::with_capacity(fields.len());
        for (lane, field) in fields.iter().enumerate() {
            let sort = ir_type_to_sort(Some(field)).unwrap_or(SmtSort::Bv(32));
            if enabled & (1 << lane) == 0 {
                let reason = if lane == 4 {
                    "residency status"
                } else {
                    "masked or out-of-stride lane"
                };
                values.push(SymVal::Scalar(self.dag.declare_opaque(
                    "structured_lane",
                    sort,
                    "structured_load",
                    reason,
                    vec![idx],
                )));
                continue;
            }
            // structured_layout checked the entire interval before arithmetic.
            let byte = offset + lane as u32 * bytes;
            if self.enable_sep_heap {
                spans.push(AccessSpan {
                    region: region.clone(),
                    range: SymByteRange::from_dag_elem_index(
                        self.dag,
                        idx,
                        stride,
                        byte,
                        bytes,
                        vec![],
                    ),
                });
            }
            let bits = structured_bits(self.dag, id, idx, fixed, byte, bytes);
            values.push(SymVal::Scalar(self.dag.bitcast(bits, sort)));
        }
        if let Some(result) = inst.result.as_ref().filter(|_| self.enable_sep_heap) {
            self.val_footprints.record(result.clone(), spans);
        }
        SymVal::Composite(values)
    }
}

/// Canonical little-endian words: e.g. lane 1 at offset 0 and lane 0
/// at offset 4 share bits. Equal symbolic indices share the same word
/// through initial_memory_read's read-consistency ITEs.
fn structured_bits(
    dag: &mut SmtDag,
    id: &str,
    idx: NodeId,
    fixed: Option<i64>,
    byte: u32,
    bytes: u32,
) -> NodeId {
    let mut word = |address| {
        let memory = format!("structured_{id}_byte{address}");
        let name = fixed.map_or_else(|| memory.clone(), |n| format!("{memory}_i{n}"));
        dag.initial_memory_read(&memory, &name, idx, fixed, SmtSort::Bv(32))
    };
    let low = word(byte & !3);
    match bytes {
        2 => {
            let start = (byte & 2) * 8;
            let expr = format!("((_ extract {} {start}) {})", start + 15, dag.name(low));
            dag.define("field16", SmtSort::Bv(16), expr, vec![low])
        }
        8 => {
            let high = word(byte + 4);
            let expr = format!("(concat {} {})", dag.name(high), dag.name(low));
            dag.define("field64", SmtSort::Bv(64), expr, vec![high, low])
        }
        _ => low,
    }
}
