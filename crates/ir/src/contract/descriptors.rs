use super::*;
use crate::DescriptorHeapKind;
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DescriptorView {
    SRV,
    CBV,
    UAV,
    Sampler,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DescriptorSlot {
    pub slot: u32,
    /// Host correspondence to a static Core IR buffer binding, if known.
    /// Slot numbers alone never imply a shader register or an allocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub static_resource_id: Option<String>,
    /// Optional reflected name for a static buffer. Generated labels are excluded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_name: Option<String>,
    pub initialized: bool,
    pub view_kind: DescriptorView,
    pub format: String,
    pub element_stride: u32,
    pub base_offset_bytes: u64,
    /// Exclusive byte limit of the backing allocation, in absolute coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub byte_length: Option<u64>,
    /// Host allocation limit expressed by an unsigned 32-bit contract symbol.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub byte_length_symbol: Option<String>,
    pub writable: bool,
    pub allocation_id: String,
}

impl DescriptorSlot {
    pub fn is_static(&self) -> bool {
        self.static_resource_id.is_some() || self.resource_name.is_some()
    }

    /// A raw buffer is byte addressed even when its view describes 32-bit words.
    /// Structured views require the exact stride of the reflected element.
    pub fn matches_static_buffer(&self, writable: bool, structured_stride: Option<u32>) -> bool {
        let view = if writable {
            DescriptorView::UAV
        } else {
            DescriptorView::SRV
        };
        if !self.initialized
            || self.writable != writable
            || self.view_kind != view
            || self.allocation_id.trim().is_empty()
        {
            return false;
        }
        let format = self.format.to_ascii_lowercase();
        match structured_stride {
            Some(stride) => {
                stride != 0
                    && self.element_stride == stride
                    && matches!(format.as_str(), "structured" | "structuredbuffer")
            }
            None => {
                matches!(self.element_stride, 1 | 4)
                    && matches!(
                        format.as_str(),
                        "raw" | "byteaddress" | "byteaddressbuffer" | "r32_typeless"
                    )
            }
        }
    }

    fn validate_length(&self, dc: &DomainContract) -> Result<(), IrError> {
        let invalid = || IrError::Schema(format!("invalid buffer extent for slot {}", self.slot));
        if self.view_kind == DescriptorView::Sampler || !self.initialized {
            if self.byte_length_symbol.is_some()
                || (self.view_kind == DescriptorView::Sampler && self.byte_length.unwrap_or(0) != 0)
            {
                return Err(invalid());
            }
            return Ok(());
        }
        let name = match (&self.byte_length, &self.byte_length_symbol) {
            (Some(_), None) => return Ok(()),
            (None, Some(name)) => name,
            _ => return Err(invalid()),
        };
        if name.is_empty()
            || sanitize_smt_ident(name) != *name
            || is_reserved_smt_token(name)
            || self.base_offset_bytes > u64::from(u32::MAX)
            || dc
                .symbols
                .iter()
                .any(|s| s.binding_source.as_ref() == Some(name))
            || !dc.symbols.iter().any(|s| {
                s.name == *name
                    && s.binding_source.is_none()
                    && matches!(s.ty.as_str(), "u32" | "bv32")
            })
        {
            return Err(IrError::Schema(format!(
                "invalid byte_length_symbol '{name}'"
            )));
        }
        let witness = dc.vacuity_guard.canonical_witness.get(name);
        if dc.vacuity_guard.required || witness.is_some() {
            let valid = witness.and_then(Value::as_u64).is_some_and(|v| {
                v <= u64::from(u32::MAX)
                    && v >= self.base_offset_bytes
                    && (!self.is_static() || v > 0)
            });
            if !valid {
                return Err(IrError::Schema(format!(
                    "invalid allocation witness for {name}"
                )));
            }
        }
        Ok(())
    }
}

/// One module-wide correspondence shared by reflection, execution and replay.
/// Any conflicting selectors invalidate the whole correspondence for proofs.
#[derive(Debug, Default)]
pub struct StaticBindings {
    by_slot: BTreeMap<u32, String>,
    by_id: BTreeMap<String, u32>,
    pub unresolved: BTreeSet<u32>,
    pub ambiguous: BTreeSet<u32>,
}

impl StaticBindings {
    pub fn resolve<'a>(
        heap: &DescriptorHeap,
        resources: impl IntoIterator<Item = (String, Option<&'a str>)>,
    ) -> Self {
        let mut ids = BTreeSet::new();
        let mut names = BTreeMap::new();
        for (id, name) in resources {
            if let Some(name) = name.filter(|n| !n.is_empty()) {
                names
                    .entry(name)
                    .and_modify(|v| *v = None)
                    .or_insert_with(|| Some(id.clone()));
            }
            ids.insert(id);
        }
        let mut result = Self::default();
        for s in heap.slots.iter().filter(|s| s.is_static()) {
            let explicit = s.static_resource_id.as_ref();
            let named = s.resource_name.as_deref().and_then(|name| names.get(name));
            if matches!(named, Some(None))
                || (explicit.is_some()
                    && s.resource_name.is_some()
                    && named.and_then(Option::as_ref) != explicit)
            {
                result.ambiguous.insert(s.slot);
                continue;
            }
            let Some(id) = explicit
                .filter(|id| ids.contains(*id))
                .or_else(|| named.and_then(Option::as_ref))
            else {
                result.unresolved.insert(s.slot);
                continue;
            };
            if let Some(previous) = result.by_id.insert(id.clone(), s.slot) {
                result.ambiguous.extend([previous, s.slot]);
            }
            result.by_slot.insert(s.slot, id.clone());
        }
        result
    }

    pub fn valid(&self) -> bool {
        self.unresolved.is_empty() && self.ambiguous.is_empty()
    }

    /// Snapshots can also describe registers unused by this shader. An
    /// unmatched ID alone never selects a view. Name selectors must resolve.
    pub fn consistent(&self, heap: &DescriptorHeap) -> bool {
        self.ambiguous.is_empty()
            && !heap
                .slots
                .iter()
                .any(|s| s.resource_name.is_some() && self.unresolved.contains(&s.slot))
    }

    pub fn resource_id(&self, slot: u32) -> Option<&str> {
        self.by_slot
            .get(&slot)
            .filter(|_| !self.ambiguous.contains(&slot))
            .map(String::as_str)
    }

    pub fn slot(&self, id: &str) -> Option<u32> {
        self.by_id
            .get(id)
            .copied()
            .filter(|i| !self.ambiguous.contains(i))
    }
}

impl crate::CoreSsaIr {
    pub fn static_bindings(&self, heap: &DescriptorHeap) -> StaticBindings {
        StaticBindings::resolve(
            heap,
            self.resources
                .iter()
                .map(|r| (r.id.clone(), r.reflected_name.as_deref())),
        )
    }
}

fn fixed() -> bool {
    true
}

fn is_reserved_smt_token(name: &str) -> bool {
    matches!(
        name,
        "_" | "as"
            | "par"
            | "let"
            | "forall"
            | "exists"
            | "match"
            | "assert"
            | "distinct"
            | "true"
            | "false"
            | "not"
            | "and"
            | "or"
            | "xor"
            | "ite"
            | "select"
            | "store"
            | "div"
            | "mod"
            | "abs"
            | "concat"
            | "extract"
            | "bvadd"
            | "bvsub"
            | "bvmul"
            | "bvudiv"
            | "bvurem"
            | "bvsdiv"
            | "bvsrem"
            | "bvand"
            | "bvor"
            | "bvxor"
            | "bvnot"
            | "bvneg"
            | "bvshl"
            | "bvlshr"
            | "bvashr"
            | "bvult"
            | "bvule"
            | "bvugt"
            | "bvuge"
            | "bvslt"
            | "bvsle"
            | "bvsgt"
            | "bvsge"
    )
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DescriptorHeap {
    pub generation: u64,
    pub valid_length: u32,
    pub direct_indexing_enabled: bool,
    pub slots: Vec<DescriptorSlot>,
    /// Each contract describes one fixed generation by default.
    #[serde(default)]
    pub async_replacement: bool,
    #[serde(default = "fixed")]
    pub synchronized: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeapMapping {
    pub heap: DescriptorHeapKind,
    pub old_slot: u32,
    pub new_slot: u32,
}

pub(super) fn merge_heap(
    dst: &mut Option<DescriptorHeap>,
    src: &Option<DescriptorHeap>,
) -> Result<(), IrError> {
    if let Some(heap) = src {
        if dst.as_ref().is_some_and(|previous| previous != heap) {
            return Err(IrError::Schema("conflicting descriptor snapshots".into()));
        }
        *dst = Some(heap.clone());
    }
    Ok(())
}

impl DomainContract {
    pub fn heap(&self, heap: DescriptorHeapKind) -> Option<&DescriptorHeap> {
        match heap {
            DescriptorHeapKind::ResourceHeap => self.resource_heap.as_ref(),
            DescriptorHeapKind::SamplerHeap => self.sampler_heap.as_ref(),
        }
    }

    pub fn validate_heaps(&self) -> Result<(), IrError> {
        for kind in [
            DescriptorHeapKind::ResourceHeap,
            DescriptorHeapKind::SamplerHeap,
        ] {
            let Some(heap) = self.heap(kind) else {
                continue;
            };
            let mut slots = BTreeSet::new();
            let mut bindings = BTreeSet::new();
            let mut names = BTreeSet::new();
            for s in &heap.slots {
                s.validate_length(self)?;
                if let Some(name) = &s.resource_name {
                    if name.trim().is_empty()
                        || !names.insert(name)
                        || !matches!(s.view_kind, DescriptorView::SRV | DescriptorView::UAV)
                    {
                        return Err(IrError::Schema(
                            "invalid or duplicate reflected resource name".into(),
                        ));
                    }
                }
                if let Some(id) = &s.static_resource_id {
                    if id.trim().is_empty()
                        || !bindings.insert(id)
                        || !matches!(s.view_kind, DescriptorView::SRV | DescriptorView::UAV)
                    {
                        return Err(IrError::Schema("ambiguous static buffer binding".into()));
                    }
                }
                if s.slot >= heap.valid_length || !slots.insert(s.slot) {
                    return Err(IrError::Schema(format!(
                        "duplicate or out of range {kind:?} slot {}",
                        s.slot
                    )));
                }
                if (s.view_kind == DescriptorView::Sampler)
                    != (kind == DescriptorHeapKind::SamplerHeap)
                    || s.writable && s.view_kind != DescriptorView::UAV
                    || s.initialized
                        && (s.allocation_id.trim().is_empty() || s.format.trim().is_empty())
                    || s.element_stride == 0
                        && s.format.to_ascii_lowercase().starts_with("structured")
                {
                    return Err(IrError::Schema(format!(
                        "invalid {kind:?} descriptor {}",
                        s.slot
                    )));
                }
            }
        }
        let mut old = BTreeSet::new();
        let mut new = BTreeSet::new();
        for m in &self.heap_mapping {
            if !old.insert((m.heap, m.old_slot))
                || !new.insert((m.heap, m.new_slot))
                || self
                    .heap(m.heap)
                    .is_none_or(|h| m.old_slot.max(m.new_slot) >= h.valid_length)
            {
                return Err(IrError::Schema(
                    "conflicting or out of range heap mapping".into(),
                ));
            }
        }
        Ok(())
    }
}
