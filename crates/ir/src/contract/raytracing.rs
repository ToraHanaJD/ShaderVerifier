//! Finite host snapshot. Record addresses are GPU addresses, never host pointers.
use crate::{IrError, RayBinding};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Raytracing {
    pub max_payload_bytes: u32,
    pub max_attribute_bytes: u32,
    pub max_recursion_depth: u32,
    pub acceleration_structure: Option<AccelerationStructure>,
    pub shader_table: Option<ShaderTable>,
    pub dispatch_dimensions: Option<[u32; 3]>,
    #[serde(default)]
    pub uavs: Vec<RayUav>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RayUav {
    pub space: u32,
    pub register: u32,
    pub byte_length: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccelerationStructure {
    pub space: u32,
    pub register: u32,
    pub base_address: u64,
    pub byte_length: u64,
    pub geometry_count: u32,
    pub instance_contribution: u32,
    pub instance_mask: u8,
    pub max_candidates: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShaderTable {
    pub raygen: RecordTable<ShaderRecord>,
    pub miss_records: RecordTable<ShaderRecord>,
    pub hit_groups: RecordTable<HitGroup>,
    pub callable_records: RecordTable<ShaderRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordTable<T> {
    pub base_address: u64,
    pub stride_bytes: u32,
    pub byte_length: u64,
    pub records: Vec<T>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShaderRecord {
    pub export: String,
    #[serde(default)]
    pub local_root: Vec<LocalRoot>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HitGroup {
    pub closest_hit: Option<String>,
    pub any_hit: Option<String>,
    pub intersection: Option<String>,
    #[serde(default)]
    pub local_root: Vec<LocalRoot>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalRoot {
    pub binding: RayBinding,
    pub offset_bytes: u32,
    pub size_bytes: u32,
}

fn schema(reason: &str) -> IrError {
    IrError::Schema(format!("raytracing: {reason}"))
}

impl<T> RecordTable<T> {
    fn validate(
        &self,
        ranges: &mut Vec<(u128, u128)>,
        layout: impl Fn(&T) -> &[LocalRoot],
    ) -> Result<(), IrError> {
        if !self.base_address.is_multiple_of(64)
            || !(32..=4096).contains(&self.stride_bytes)
            || !self.stride_bytes.is_multiple_of(32)
            || self.records.len() > 65536
            || (!self.records.is_empty() && self.base_address == 0)
        {
            return Err(schema("invalid shader table alignment, stride or count"));
        }
        // An undersized view and a wrapping record are access violations. Use
        // mathematical addresses for overlap detection so Pass 3 can witness both.
        if !self.records.is_empty() {
            let lo = self.base_address as u128;
            let hi = lo + self.byte_length as u128;
            if ranges.iter().any(|&(a, b)| lo < b && a < hi) {
                return Err(schema("overlapping shader tables"));
            }
            ranges.push((lo, hi));
        }
        for record in &self.records {
            let mut bindings = BTreeSet::new();
            let mut used = BTreeSet::new();
            for p in layout(record) {
                let end = p
                    .offset_bytes
                    .checked_add(p.size_bytes)
                    .ok_or_else(|| schema("root size overflow"))?;
                if p.offset_bytes < 32
                    || !p.offset_bytes.is_multiple_of(8)
                    || p.size_bytes != 8
                    || end > self.stride_bytes
                    || !matches!(p.binding.class.as_str(), "SRV" | "UAV" | "CBV")
                    || !bindings.insert(&p.binding)
                    || !used.insert(p.offset_bytes)
                {
                    return Err(schema("invalid or overlapping local root descriptor"));
                }
            }
        }
        Ok(())
    }
}
impl Raytracing {
    pub fn validate(&self) -> Result<(), IrError> {
        if self.max_payload_bytes > 4096
            || self.max_attribute_bytes > 32
            || !self.max_payload_bytes.is_multiple_of(4)
            || !self.max_attribute_bytes.is_multiple_of(4)
            || !(1..=31).contains(&self.max_recursion_depth)
        {
            return Err(schema("payload, attribute or recursion limit"));
        }
        if let Some(d) = self.dispatch_dimensions {
            if d.contains(&0) || d.into_iter().map(u128::from).product::<u128>() > 1 << 30 {
                return Err(schema("invalid DispatchRays extent"));
            }
        }
        let mut used = BTreeSet::new();
        if self
            .uavs
            .iter()
            .any(|u| u.byte_length == 0 || !used.insert((u.space, u.register)))
        {
            return Err(schema("invalid UAV range or duplicate binding"));
        }
        if let Some(a) = &self.acceleration_structure {
            if a.instance_contribution >= 1 << 24 || a.geometry_count > 1 << 24 {
                return Err(schema("acceleration structure index width"));
            }
        }
        let Some(t) = &self.shader_table else {
            return Ok(());
        };
        if t.raygen.records.len() != 1 {
            return Err(schema("one raygen record required"));
        }
        let mut ranges = Vec::new();
        for table in [&t.raygen, &t.miss_records, &t.callable_records] {
            table.validate(&mut ranges, |r| &r.local_root)?;
            for r in &table.records {
                if r.export.trim().is_empty() {
                    return Err(schema("missing shader export"));
                }
            }
        }
        t.hit_groups.validate(&mut ranges, |r| &r.local_root)?;
        for g in &t.hit_groups.records {
            let mut names = [&g.closest_hit, &g.any_hit, &g.intersection]
                .into_iter()
                .flatten()
                .peekable();
            if names.peek().is_none() || names.any(|s| s.trim().is_empty()) {
                return Err(schema("empty hit group or missing export"));
            }
        }
        Ok(())
    }
}
