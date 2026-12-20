use crate::error::ProtocolError;
use crate::ir::{
    ActionParam, Expr, ProtocolIr, QuantDomain, ScalarType, SeqExpr, VarInit, VarType, VarUpdate,
};
use crate::receipt::{ExplicitStats, TraceStep, ValidatedTrace};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Instant;

pub const NUM_SHARDS: usize = 64;
const MAX_SEQ_CAPACITY: usize = 32;
const MAX_SEQ_FIELDS: usize = 4;
const MAX_ENV_SLOTS: usize = 16;
const MAX_SYM_DOMAIN: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackedState<const W: usize>(pub [u64; W]);

impl<const W: usize> PackedState<W> {
    #[inline]
    pub const fn zero() -> Self {
        Self([0u64; W])
    }

    #[inline]
    pub fn read_bits(&self, offset: usize, width: usize) -> u64 {
        if width == 0 {
            return 0;
        }
        let word_idx = offset >> 6;
        let bit_idx = offset & 63;
        let mask = if width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        let lo = self.0[word_idx] >> bit_idx;
        if bit_idx + width <= 64 {
            lo & mask
        } else {
            let hi_bits = self.0[word_idx + 1] << (64 - bit_idx);
            (lo | hi_bits) & mask
        }
    }

    #[inline]
    pub fn write_bits(&mut self, offset: usize, width: usize, value: u64) {
        if width == 0 {
            return;
        }
        let word_idx = offset >> 6;
        let bit_idx = offset & 63;
        let mask = if width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        let v = value & mask;
        let lo_mask = mask << bit_idx;
        self.0[word_idx] = (self.0[word_idx] & !lo_mask) | (v << bit_idx);
        if bit_idx + width > 64 {
            let shift = 64 - bit_idx;
            let hi_mask = mask >> shift;
            self.0[word_idx + 1] = (self.0[word_idx + 1] & !hi_mask) | (v >> shift);
        }
    }

    #[inline]
    pub fn hash64(&self) -> u64 {
        let mut h = 0x9e37_79b9_7f4a_7c15u64;
        for &w in &self.0 {
            let mut z = w.wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            h ^= z;
            h = h.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
        }
        h ^ (h >> 33)
    }
}

#[inline]
fn bits_for_span(min: u64, max: u64) -> usize {
    let span = max.saturating_sub(min);
    if span == 0 {
        1
    } else {
        (64 - span.leading_zeros()) as usize
    }
}

#[derive(Debug, Clone)]
pub struct SeqFieldLayout {
    pub name: String,
    pub rel_offset: usize,
    pub width: usize,
    pub min: u64,
    pub max: u64,
    pub is_bool: bool,
    pub enum_name: Option<String>,
    pub domain_ref: Option<(String, bool)>,
}

#[derive(Debug, Clone)]
pub enum VarLayout {
    Scalar {
        name: String,
        offset: usize,
        width: usize,
        min: u64,
        max: u64,
        is_bool: bool,
        enum_name: Option<String>,
        domain_ref: Option<(String, bool)>,
    },
    Map {
        name: String,
        domain: String,
        domain_size: usize,
        base_offset: usize,
        elem_width: usize,
        elem_min: u64,
        elem_max: u64,
        is_bool: bool,
        enum_name: Option<String>,
        codomain_domain_ref: Option<(String, bool)>,
    },
    Seq {
        name: String,
        max_len: usize,
        len_offset: usize,
        len_width: usize,
        elem_stride: usize,
        fields: Vec<SeqFieldLayout>,
    },
}

#[derive(Debug, Clone)]
pub struct BitLayout {
    pub total_bits: usize,
    pub vars: Vec<VarLayout>,
    pub var_index: BTreeMap<String, usize>,
    pub domains: BTreeMap<String, usize>,
    pub enums: BTreeMap<String, Vec<String>>,
}

impl BitLayout {
    pub fn compile(ir: &ProtocolIr) -> Result<Self, ProtocolError> {
        let mut domains = BTreeMap::new();
        for dom in ir.domains.keys() {
            let sz = ir.domain_size(dom)? as usize;
            domains.insert(dom.clone(), sz);
        }
        let mut vars = Vec::with_capacity(ir.variables.len());
        let mut var_index = BTreeMap::new();
        let mut cursor = 0usize;

        for (idx, decl) in ir.variables.iter().enumerate() {
            var_index.insert(decl.name.clone(), idx);
            match &decl.ty {
                VarType::Bool => {
                    vars.push(VarLayout::Scalar {
                        name: decl.name.clone(),
                        offset: cursor,
                        width: 1,
                        min: 0,
                        max: 1,
                        is_bool: true,
                        enum_name: None,
                        domain_ref: None,
                    });
                    cursor += 1;
                }
                VarType::BoundedInt { min, max } => {
                    let hi = max.eval_finite(ir)?;
                    let w = bits_for_span(*min, hi);
                    vars.push(VarLayout::Scalar {
                        name: decl.name.clone(),
                        offset: cursor,
                        width: w,
                        min: *min,
                        max: hi,
                        is_bool: false,
                        enum_name: None,
                        domain_ref: None,
                    });
                    cursor += w;
                }
                VarType::Enum { enum_name } => {
                    let variants = ir.enums.get(enum_name).ok_or_else(|| {
                        ProtocolError::BitPack(format!("missing enum '{enum_name}'"))
                    })?;
                    let hi = (variants.len().saturating_sub(1)) as u64;
                    let w = bits_for_span(0, hi);
                    vars.push(VarLayout::Scalar {
                        name: decl.name.clone(),
                        offset: cursor,
                        width: w,
                        min: 0,
                        max: hi,
                        is_bool: false,
                        enum_name: Some(enum_name.clone()),
                        domain_ref: None,
                    });
                    cursor += w;
                }
                VarType::DomainRef {
                    domain,
                    allow_zero_none,
                } => {
                    let sz = ir.domain_size(domain)?;
                    let min = if *allow_zero_none { 0 } else { 1 };
                    let w = bits_for_span(min, sz);
                    vars.push(VarLayout::Scalar {
                        name: decl.name.clone(),
                        offset: cursor,
                        width: w,
                        min,
                        max: sz,
                        is_bool: false,
                        enum_name: None,
                        domain_ref: Some((domain.clone(), *allow_zero_none)),
                    });
                    cursor += w;
                }
                VarType::Map { domain, codomain } => {
                    let dom_sz = ir.domain_size(domain)? as usize;
                    let sb = scalar_bounds(ir, codomain)?;
                    let ew = bits_for_span(sb.min, sb.max);
                    vars.push(VarLayout::Map {
                        name: decl.name.clone(),
                        domain: domain.clone(),
                        domain_size: dom_sz,
                        base_offset: cursor,
                        elem_width: ew,
                        elem_min: sb.min,
                        elem_max: sb.max,
                        is_bool: sb.is_bool,
                        enum_name: sb.enum_name,
                        codomain_domain_ref: sb.domain_ref,
                    });
                    cursor = dom_sz
                        .checked_mul(ew)
                        .and_then(|n| cursor.checked_add(n))
                        .ok_or_else(|| {
                            ProtocolError::BitPack("map layout exceeds address space".into())
                        })?;
                }
                VarType::BoundedSeq {
                    max_len,
                    record_fields,
                } => {
                    let ml = max_len.eval_finite(ir)? as usize;
                    if ml > MAX_SEQ_CAPACITY {
                        return Err(ProtocolError::BitPack(format!(
                            "sequence '{}' max_len {ml} exceeds bit-packed limit {MAX_SEQ_CAPACITY}",
                            decl.name
                        )));
                    }
                    if record_fields.len() > MAX_SEQ_FIELDS {
                        return Err(ProtocolError::BitPack(format!(
                            "sequence '{}' field count {} exceeds limit {MAX_SEQ_FIELDS}",
                            decl.name,
                            record_fields.len()
                        )));
                    }
                    let len_offset = cursor;
                    let len_width = bits_for_span(0, ml as u64);
                    cursor += len_width;
                    let mut fields = Vec::with_capacity(record_fields.len());
                    let mut rel = 0usize;
                    for rf in record_fields {
                        let sb = scalar_bounds(ir, &rf.ty)?;
                        let fw = bits_for_span(sb.min, sb.max);
                        fields.push(SeqFieldLayout {
                            name: rf.name.clone(),
                            rel_offset: rel,
                            width: fw,
                            min: sb.min,
                            max: sb.max,
                            is_bool: sb.is_bool,
                            enum_name: sb.enum_name,
                            domain_ref: sb.domain_ref,
                        });
                        rel += fw;
                    }
                    let elem_stride = rel;
                    cursor += ml * elem_stride;
                    vars.push(VarLayout::Seq {
                        name: decl.name.clone(),
                        max_len: ml,
                        len_offset,
                        len_width,
                        elem_stride,
                        fields,
                    });
                }
            }
            if cursor > 384 {
                return Err(ProtocolError::BitPack(format!(
                    "packed state width {cursor} bits exceeds 384-bit stack limit"
                )));
            }
        }

        Ok(Self {
            total_bits: cursor,
            vars,
            var_index,
            domains,
            enums: ir.enums.clone(),
        })
    }

    #[inline]
    pub fn read_scalar<const W: usize>(&self, st: &PackedState<W>, var_idx: usize) -> u64 {
        match &self.vars[var_idx] {
            VarLayout::Scalar {
                offset, width, min, ..
            } => st.read_bits(*offset, *width) + *min,
            _ => 0,
        }
    }

    #[inline]
    pub fn write_scalar<const W: usize>(
        &self,
        st: &mut PackedState<W>,
        var_idx: usize,
        val: u64,
    ) -> Result<(), ProtocolError> {
        match &self.vars[var_idx] {
            VarLayout::Scalar {
                name,
                offset,
                width,
                min,
                max,
                ..
            } => {
                if val < *min || val > *max {
                    return Err(ProtocolError::Eval(format!(
                        "scalar '{name}' value {val} out of range [{min}, {max}]"
                    )));
                }
                st.write_bits(*offset, *width, val - *min);
                Ok(())
            }
            _ => Err(ProtocolError::Eval("expected scalar var".into())),
        }
    }

    #[inline]
    pub fn read_map<const W: usize>(
        &self,
        st: &PackedState<W>,
        var_idx: usize,
        one_based_key: u64,
    ) -> Result<u64, ProtocolError> {
        match &self.vars[var_idx] {
            VarLayout::Map {
                name,
                domain_size,
                base_offset,
                elem_width,
                elem_min,
                ..
            } => {
                if one_based_key == 0 || (one_based_key as usize) > *domain_size {
                    return Err(ProtocolError::Eval(format!(
                        "map '{name}' index {one_based_key} out of domain 1..={domain_size}"
                    )));
                }
                let bit_off = *base_offset + ((one_based_key as usize) - 1) * *elem_width;
                Ok(st.read_bits(bit_off, *elem_width) + *elem_min)
            }
            _ => Err(ProtocolError::Eval("expected map var".into())),
        }
    }

    #[inline]
    pub fn write_map<const W: usize>(
        &self,
        st: &mut PackedState<W>,
        var_idx: usize,
        one_based_key: u64,
        val: u64,
    ) -> Result<(), ProtocolError> {
        match &self.vars[var_idx] {
            VarLayout::Map {
                name,
                domain_size,
                base_offset,
                elem_width,
                elem_min,
                elem_max,
                ..
            } => {
                if one_based_key == 0 || (one_based_key as usize) > *domain_size {
                    return Err(ProtocolError::Eval(format!(
                        "map '{name}' index {one_based_key} out of domain 1..={domain_size}"
                    )));
                }
                if val < *elem_min || val > *elem_max {
                    return Err(ProtocolError::Eval(format!(
                        "map '{name}'[{one_based_key}] value {val} out of range [{elem_min}, {elem_max}]"
                    )));
                }
                let bit_off = *base_offset + ((one_based_key as usize) - 1) * *elem_width;
                st.write_bits(bit_off, *elem_width, val - *elem_min);
                Ok(())
            }
            _ => Err(ProtocolError::Eval("expected map var".into())),
        }
    }

    #[inline]
    pub fn read_seq_len<const W: usize>(&self, st: &PackedState<W>, var_idx: usize) -> usize {
        match &self.vars[var_idx] {
            VarLayout::Seq {
                len_offset,
                len_width,
                ..
            } => st.read_bits(*len_offset, *len_width) as usize,
            _ => 0,
        }
    }

    #[inline]
    pub fn read_seq_field<const W: usize>(
        &self,
        st: &PackedState<W>,
        var_idx: usize,
        one_based_idx: u64,
        field_idx: usize,
    ) -> Result<u64, ProtocolError> {
        match &self.vars[var_idx] {
            VarLayout::Seq {
                name,
                len_offset,
                len_width,
                elem_stride,
                fields,
                ..
            } => {
                let len = st.read_bits(*len_offset, *len_width);
                if one_based_idx == 0 || one_based_idx > len {
                    return Err(ProtocolError::Eval(format!(
                        "seq '{name}' index {one_based_idx} out of 1..={len}"
                    )));
                }
                let f = &fields[field_idx];
                let off = *len_offset
                    + *len_width
                    + ((one_based_idx as usize) - 1) * *elem_stride
                    + f.rel_offset;
                Ok(st.read_bits(off, f.width) + f.min)
            }
            _ => Err(ProtocolError::Eval("expected seq var".into())),
        }
    }

    pub fn write_seq<const W: usize>(
        &self,
        st: &mut PackedState<W>,
        var_idx: usize,
        scratch: &SeqScratch,
    ) -> Result<(), ProtocolError> {
        match &self.vars[var_idx] {
            VarLayout::Seq {
                name,
                max_len,
                len_offset,
                len_width,
                elem_stride,
                fields,
            } => {
                if scratch.len > *max_len {
                    return Err(ProtocolError::Eval(format!(
                        "seq '{name}' length {} exceeds max_len {max_len}",
                        scratch.len
                    )));
                }
                st.write_bits(*len_offset, *len_width, scratch.len as u64);
                let data_base = *len_offset + *len_width;
                for pos in 0..*max_len {
                    let elem_base = data_base + pos * *elem_stride;
                    if pos < scratch.len {
                        for (fi, f) in fields.iter().enumerate() {
                            let val = scratch.elems[pos][fi];
                            if val < f.min || val > f.max {
                                return Err(ProtocolError::Eval(format!(
                                    "seq '{name}'[{pos}].{} value {val} out of range [{}, {}]",
                                    f.name, f.min, f.max
                                )));
                            }
                            st.write_bits(elem_base + f.rel_offset, f.width, val - f.min);
                        }
                    } else {
                        for f in fields {
                            st.write_bits(elem_base + f.rel_offset, f.width, 0);
                        }
                    }
                }
                Ok(())
            }
            _ => Err(ProtocolError::Eval("expected seq var".into())),
        }
    }

    pub fn decode_to_json<const W: usize>(
        &self,
        st: &PackedState<W>,
    ) -> Result<BTreeMap<String, Value>, ProtocolError> {
        let mut out = BTreeMap::new();
        for (vi, v) in self.vars.iter().enumerate() {
            match v {
                VarLayout::Scalar {
                    name,
                    is_bool,
                    enum_name,
                    ..
                } => {
                    let raw = self.read_scalar(st, vi);
                    out.insert(
                        name.clone(),
                        self.format_scalar(raw, *is_bool, enum_name.as_deref()),
                    );
                }
                VarLayout::Map {
                    name,
                    domain_size,
                    is_bool,
                    enum_name,
                    ..
                } => {
                    let mut m = serde_json::Map::new();
                    for k in 1..=(*domain_size as u64) {
                        let raw = self.read_map(st, vi, k)?;
                        m.insert(
                            k.to_string(),
                            self.format_scalar(raw, *is_bool, enum_name.as_deref()),
                        );
                    }
                    out.insert(name.clone(), Value::Object(m));
                }
                VarLayout::Seq { name, fields, .. } => {
                    let len = self.read_seq_len(st, vi);
                    let mut arr = Vec::with_capacity(len);
                    for i in 1..=(len as u64) {
                        let mut rec = serde_json::Map::new();
                        for (fi, f) in fields.iter().enumerate() {
                            let raw = self.read_seq_field(st, vi, i, fi)?;
                            rec.insert(
                                f.name.clone(),
                                self.format_scalar(raw, f.is_bool, f.enum_name.as_deref()),
                            );
                        }
                        arr.push(Value::Object(rec));
                    }
                    out.insert(name.clone(), Value::Array(arr));
                }
            }
        }
        Ok(out)
    }

    fn format_scalar(&self, raw: u64, is_bool: bool, enum_name: Option<&str>) -> Value {
        if is_bool {
            return Value::Bool(raw != 0);
        }
        if let Some(en) = enum_name {
            if let Some(variants) = self.enums.get(en) {
                if let Some(label) = variants.get(raw as usize) {
                    return Value::String(label.clone());
                }
            }
        }
        json!(raw)
    }
}

struct ScalarBoundsInfo {
    min: u64,
    max: u64,
    is_bool: bool,
    enum_name: Option<String>,
    domain_ref: Option<(String, bool)>,
}

fn scalar_bounds(ir: &ProtocolIr, ty: &ScalarType) -> Result<ScalarBoundsInfo, ProtocolError> {
    match ty {
        ScalarType::Bool => Ok(ScalarBoundsInfo {
            min: 0,
            max: 1,
            is_bool: true,
            enum_name: None,
            domain_ref: None,
        }),
        ScalarType::BoundedInt { min, max } => Ok(ScalarBoundsInfo {
            min: *min,
            max: max.eval_finite(ir)?,
            is_bool: false,
            enum_name: None,
            domain_ref: None,
        }),
        ScalarType::Enum { enum_name } => {
            let variants = ir
                .enums
                .get(enum_name)
                .ok_or_else(|| ProtocolError::BitPack(format!("unknown enum '{enum_name}'")))?;
            Ok(ScalarBoundsInfo {
                min: 0,
                max: variants.len().saturating_sub(1) as u64,
                is_bool: false,
                enum_name: Some(enum_name.clone()),
                domain_ref: None,
            })
        }
        ScalarType::DomainRef {
            domain,
            allow_zero_none,
        } => {
            let sz = ir.domain_size(domain)?;
            let min = if *allow_zero_none { 0 } else { 1 };
            Ok(ScalarBoundsInfo {
                min,
                max: sz,
                is_bool: false,
                enum_name: None,
                domain_ref: Some((domain.clone(), *allow_zero_none)),
            })
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SeqScratch {
    pub len: usize,
    pub field_count: usize,
    pub elems: [[u64; MAX_SEQ_FIELDS]; MAX_SEQ_CAPACITY],
}

impl SeqScratch {
    #[inline]
    pub const fn empty(field_count: usize) -> Self {
        Self {
            len: 0,
            field_count,
            elems: [[0u64; MAX_SEQ_FIELDS]; MAX_SEQ_CAPACITY],
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct EnvStack {
    slots: [(usize, u64); MAX_ENV_SLOTS],
    len: usize,
}

impl EnvStack {
    #[inline]
    const fn new() -> Self {
        Self {
            slots: [(0, 0); MAX_ENV_SLOTS],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, sym: usize, val: u64) -> Result<(), ProtocolError> {
        if self.len >= MAX_ENV_SLOTS {
            return Err(ProtocolError::Eval("local env stack overflow".into()));
        }
        self.slots[self.len] = (sym, val);
        self.len += 1;
        Ok(())
    }

    #[inline]
    fn pop(&mut self) {
        if self.len > 0 {
            self.len -= 1;
        }
    }

    #[inline]
    fn get(&self, sym: usize) -> Result<u64, ProtocolError> {
        for i in (0..self.len).rev() {
            if self.slots[i].0 == sym {
                return Ok(self.slots[i].1);
            }
        }
        Err(ProtocolError::Eval(format!(
            "unbound local symbol id {sym}"
        )))
    }
}

#[derive(Debug, Clone)]
enum CompiledQuantDomain {
    Named { size: u64 },
    SeqIndices { var_idx: usize, exclude_last: bool },
}

#[derive(Debug, Clone)]
enum CompiledSeqExpr {
    Empty {
        field_count: usize,
    },
    Var {
        var_idx: usize,
        field_count: usize,
    },
    AppendRecord {
        seq: Box<CompiledSeqExpr>,
        fields: Vec<CompiledExpr>,
    },
    Concat {
        left: Box<CompiledSeqExpr>,
        right: Box<CompiledSeqExpr>,
    },
    Tail {
        var_idx: usize,
        field_count: usize,
    },
    Ite {
        cond: Box<CompiledExpr>,
        then_seq: Box<CompiledSeqExpr>,
        else_seq: Box<CompiledSeqExpr>,
    },
}

#[derive(Debug, Clone)]
enum CompiledExpr {
    Lit(u64),
    StateScalar(usize),
    Local(usize),
    Not(Box<CompiledExpr>),
    And(Vec<CompiledExpr>),
    Or(Vec<CompiledExpr>),
    Implies(Box<CompiledExpr>, Box<CompiledExpr>),
    Iff(Box<CompiledExpr>, Box<CompiledExpr>),
    Eq(Box<CompiledExpr>, Box<CompiledExpr>),
    Ne(Box<CompiledExpr>, Box<CompiledExpr>),
    Lt(Box<CompiledExpr>, Box<CompiledExpr>),
    Le(Box<CompiledExpr>, Box<CompiledExpr>),
    Gt(Box<CompiledExpr>, Box<CompiledExpr>),
    Ge(Box<CompiledExpr>, Box<CompiledExpr>),
    InSet(Box<CompiledExpr>, Vec<CompiledExpr>),
    Add(Box<CompiledExpr>, Box<CompiledExpr>),
    Sub(Box<CompiledExpr>, Box<CompiledExpr>),
    Ite(Box<CompiledExpr>, Box<CompiledExpr>, Box<CompiledExpr>),
    Let(usize, Box<CompiledExpr>, Box<CompiledExpr>),
    MapIndex {
        var_idx: usize,
        index: Box<CompiledExpr>,
    },
    Count {
        sym: usize,
        domain: u64,
        body: Box<CompiledExpr>,
    },
    Forall {
        sym: usize,
        domain: CompiledQuantDomain,
        body: Box<CompiledExpr>,
    },
    Exists {
        sym: usize,
        domain: CompiledQuantDomain,
        body: Box<CompiledExpr>,
    },
    SeqLen(Box<CompiledSeqExpr>),
    SeqIsEmpty(Box<CompiledSeqExpr>),
    SeqHeadField {
        var_idx: usize,
        field_idx: usize,
    },
    SeqIndexField {
        var_idx: usize,
        index: Box<CompiledExpr>,
        field_idx: usize,
    },
}

#[derive(Debug, Clone)]
enum CompiledUpdate {
    Scalar {
        var_idx: usize,
        value: CompiledExpr,
    },
    MapPoint {
        var_idx: usize,
        index: CompiledExpr,
        value: CompiledExpr,
    },
    MapCondPoint {
        var_idx: usize,
        cond: CompiledExpr,
        index: CompiledExpr,
        value: CompiledExpr,
    },
    MapTotal {
        var_idx: usize,
        elem_sym: usize,
        domain_size: u64,
        value: CompiledExpr,
    },
    Seq {
        var_idx: usize,
        value: CompiledSeqExpr,
    },
}

#[derive(Debug, Clone)]
pub struct AtomicActionInstance {
    pub action_id: String,
    pub display_label: String,
    pub action_idx: usize,
    param_bindings: Vec<(usize, u64)>,
}

#[derive(Debug, Clone)]
struct CompiledAction {
    id: String,
    let_bindings: Vec<(usize, CompiledExpr)>,
    guard: CompiledExpr,
    updates: Vec<CompiledUpdate>,
}

#[derive(Debug, Clone)]
pub struct CompiledProtocol {
    pub layout: BitLayout,
    actions: Vec<CompiledAction>,
    pub atomic_instances: Vec<AtomicActionInstance>,
    safety_clauses: Vec<(String, CompiledExpr)>,
    contracts: Vec<CompiledExpr>,
    init_states_spec: Vec<InitChoice>,
}

#[derive(Debug, Clone)]
enum InitChoice {
    FixedScalar(usize, u64),
    DomainChoiceScalar(usize, u64),
    FixedMapAll(usize, u64),
    EmptySeq(usize),
}

struct SymTable {
    names: Vec<String>,
}

impl SymTable {
    fn new() -> Self {
        Self { names: Vec::new() }
    }

    fn intern(&mut self, name: &str) -> usize {
        if let Some(pos) = self.names.iter().position(|n| n == name) {
            pos
        } else {
            let id = self.names.len();
            self.names.push(name.to_string());
            id
        }
    }

    fn lookup(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }
}

impl CompiledProtocol {
    pub fn compile(ir: &ProtocolIr) -> Result<Self, ProtocolError> {
        crate::ir::validate_protocol_ir(ir)?;
        let layout = BitLayout::compile(ir)?;

        let mut init_states_spec = Vec::with_capacity(ir.init.len());
        for item in &ir.init {
            let vidx = *layout.var_index.get(item.var_name()).ok_or_else(|| {
                ProtocolError::Validation(format!("init unknown var '{}'", item.var_name()))
            })?;
            match item {
                VarInit::Bool { value, .. } => {
                    init_states_spec.push(InitChoice::FixedScalar(vidx, u64::from(*value)));
                }
                VarInit::Int { value, .. } => {
                    init_states_spec.push(InitChoice::FixedScalar(vidx, *value));
                }
                VarInit::Enum { variant, .. } => {
                    let en = match &layout.vars[vidx] {
                        VarLayout::Scalar {
                            enum_name: Some(en),
                            ..
                        } => en.as_str(),
                        _ => {
                            return Err(ProtocolError::Validation(format!(
                                "enum init for non-enum var '{}'",
                                item.var_name()
                            )))
                        }
                    };
                    let idx = ir.enum_index(en, variant)?;
                    init_states_spec.push(InitChoice::FixedScalar(vidx, idx));
                }
                VarInit::DomainChoice { domain, .. } => {
                    let sz = ir.domain_size(domain)?;
                    init_states_spec.push(InitChoice::DomainChoiceScalar(vidx, sz));
                }
                VarInit::MapConstBool { value, .. } => {
                    init_states_spec.push(InitChoice::FixedMapAll(vidx, u64::from(*value)));
                }
                VarInit::MapConstInt { value, .. } => {
                    init_states_spec.push(InitChoice::FixedMapAll(vidx, *value));
                }
                VarInit::MapConstEnum { variant, .. } => {
                    let en = match &layout.vars[vidx] {
                        VarLayout::Map {
                            enum_name: Some(en),
                            ..
                        } => en.as_str(),
                        _ => {
                            return Err(ProtocolError::Validation(format!(
                                "map enum init for non-enum map '{}'",
                                item.var_name()
                            )))
                        }
                    };
                    let idx = ir.enum_index(en, variant)?;
                    init_states_spec.push(InitChoice::FixedMapAll(vidx, idx));
                }
                VarInit::SeqEmpty { .. } => {
                    init_states_spec.push(InitChoice::EmptySeq(vidx));
                }
            }
        }

        let mut actions = Vec::with_capacity(ir.actions.len());
        let mut atomic_instances = Vec::new();
        for (a_idx, act) in ir.actions.iter().enumerate() {
            let mut syms = SymTable::new();
            type ParamDomainEntry = (String, usize, Vec<(u64, String)>);
            let mut param_domains: Vec<ParamDomainEntry> = Vec::new();
            for p in &act.params {
                match p {
                    ActionParam::Domain { name, domain } => {
                        let sym = syms.intern(name);
                        let sz = ir.domain_size(domain)?;
                        let vals = (1..=sz).map(|v| (v, v.to_string())).collect();
                        param_domains.push((name.clone(), sym, vals));
                    }
                    ActionParam::Bool { name } => {
                        let sym = syms.intern(name);
                        param_domains.push((
                            name.clone(),
                            sym,
                            vec![(1, "TRUE".to_string()), (0, "FALSE".to_string())],
                        ));
                    }
                }
            }
            let mut let_bindings = Vec::with_capacity(act.let_bindings.len());
            for lb in &act.let_bindings {
                let cval = compile_expr(ir, &layout, &mut syms, &lb.value)?;
                let sym = syms.intern(&lb.name);
                let_bindings.push((sym, cval));
            }
            let guard = compile_expr(ir, &layout, &mut syms, &act.guard)?;
            let mut updates = Vec::with_capacity(act.updates.len());
            for upd in &act.updates {
                updates.push(compile_update(ir, &layout, &mut syms, upd)?);
            }
            actions.push(CompiledAction {
                id: act.id.clone(),
                let_bindings,
                guard,
                updates,
            });

            // Expand Cartesian product of action parameters in declaration order.
            type ParamCombo = (Vec<(usize, u64)>, Vec<String>);
            let mut combos: Vec<ParamCombo> = vec![(Vec::new(), Vec::new())];
            for (_, sym, vals) in &param_domains {
                let mut next_combos = Vec::with_capacity(combos.len() * vals.len());
                for (binds, labels) in &combos {
                    for (v, lbl) in vals {
                        let mut nb = binds.clone();
                        nb.push((*sym, *v));
                        let mut nl = labels.clone();
                        nl.push(lbl.clone());
                        next_combos.push((nb, nl));
                    }
                }
                combos = next_combos;
            }
            for (binds, labels) in combos {
                let display_label = if labels.is_empty() {
                    act.id.clone()
                } else {
                    format!("{}({})", act.id, labels.join(", "))
                };
                atomic_instances.push(AtomicActionInstance {
                    action_id: act.id.clone(),
                    display_label,
                    action_idx: a_idx,
                    param_bindings: binds,
                });
            }
        }

        let mut safety_clauses = Vec::with_capacity(ir.safety.len());
        for sf in &ir.safety {
            let mut syms = SymTable::new();
            let ce = compile_expr(ir, &layout, &mut syms, &sf.expr)?;
            safety_clauses.push((sf.id.clone(), ce));
        }

        let contracts = ir
            .assumptions
            .iter()
            .map(|a| compile_expr(ir, &layout, &mut SymTable::new(), &a.expr))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            contracts,
            layout,
            actions,
            atomic_instances,
            safety_clauses,
            init_states_spec,
        })
    }

    pub fn build_init_states<const W: usize>(&self) -> Result<Vec<PackedState<W>>, ProtocolError> {
        if self.layout.total_bits > W.saturating_mul(64) {
            return Err(ProtocolError::BitPack(
                "insufficient packed words for Init".into(),
            ));
        }
        let mut states = vec![PackedState::<W>::zero()];
        for choice in &self.init_states_spec {
            match choice {
                InitChoice::FixedScalar(vidx, val) => {
                    for s in &mut states {
                        self.layout.write_scalar(s, *vidx, *val)?;
                    }
                }
                InitChoice::DomainChoiceScalar(vidx, sz) => {
                    let mut next = Vec::with_capacity(states.len() * (*sz as usize));
                    for s in &states {
                        for v in 1..=*sz {
                            let mut c = *s;
                            self.layout.write_scalar(&mut c, *vidx, v)?;
                            next.push(c);
                        }
                    }
                    states = next;
                }
                InitChoice::FixedMapAll(vidx, val) => {
                    let dom_sz = match &self.layout.vars[*vidx] {
                        VarLayout::Map { domain_size, .. } => *domain_size,
                        _ => return Err(ProtocolError::Eval("expected map layout".into())),
                    };
                    for s in &mut states {
                        for k in 1..=(dom_sz as u64) {
                            self.layout.write_map(s, *vidx, k, *val)?;
                        }
                    }
                }
                InitChoice::EmptySeq(vidx) => {
                    let fcnt = match &self.layout.vars[*vidx] {
                        VarLayout::Seq { fields, .. } => fields.len(),
                        _ => return Err(ProtocolError::Eval("expected seq layout".into())),
                    };
                    let empty = SeqScratch::empty(fcnt);
                    for s in &mut states {
                        self.layout.write_seq(s, *vidx, &empty)?;
                    }
                }
            }
        }
        if !self.contracts.is_empty() {
            let mut accepted = Vec::new();
            for st in states {
                if self.satisfies_contract(&st)? {
                    accepted.push(st);
                }
            }
            states = accepted;
        }
        if states.is_empty() {
            return Err(ProtocolError::Validation(
                "empty Init under assumptions".into(),
            ));
        }
        Ok(states)
    }

    fn satisfies_contract<const W: usize>(
        &self,
        st: &PackedState<W>,
    ) -> Result<bool, ProtocolError> {
        for expr in &self.contracts {
            if self.eval_expr(expr, st, &mut EnvStack::new())? == 0 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn check_safety<const W: usize>(
        &self,
        st: &PackedState<W>,
    ) -> Result<Option<String>, ProtocolError> {
        let mut env = EnvStack::new();
        for (id, expr) in &self.safety_clauses {
            if self.eval_expr(expr, st, &mut env)? == 0 {
                return Ok(Some(id.clone()));
            }
        }
        Ok(None)
    }

    pub fn eval_formula<const W: usize>(
        &self,
        ir: &ProtocolIr,
        expr: &Expr,
        st: &PackedState<W>,
    ) -> Result<bool, ProtocolError> {
        let mut syms = SymTable::new();
        let ce = compile_expr(ir, &self.layout, &mut syms, expr)?;
        let mut env = EnvStack::new();
        Ok(self.eval_expr(&ce, st, &mut env)? != 0)
    }

    pub fn apply_instance_with_mult<const W: usize>(
        &self,
        st: &PackedState<W>,
        inst_idx: usize,
    ) -> Result<Option<(PackedState<W>, u64)>, ProtocolError> {
        let inst = &self.atomic_instances[inst_idx];
        let act = &self.actions[inst.action_idx];
        let mut env = EnvStack::new();
        for &(sym, val) in &inst.param_bindings {
            env.push(sym, val)?;
        }
        for (sym, expr) in &act.let_bindings {
            let v = self.eval_expr(expr, st, &mut env)?;
            env.push(*sym, v)?;
        }
        let mult = self.eval_guard_multiplicity(&act.guard, st, &mut env)?;
        if mult == 0 {
            return Ok(None);
        }
        let mut next = *st;
        for upd in &act.updates {
            match upd {
                CompiledUpdate::Scalar { var_idx, value } => {
                    let v = self.eval_expr(value, st, &mut env)?;
                    self.layout.write_scalar(&mut next, *var_idx, v)?;
                }
                CompiledUpdate::MapPoint {
                    var_idx,
                    index,
                    value,
                } => {
                    let idx = self.eval_expr(index, st, &mut env)?;
                    let v = self.eval_expr(value, st, &mut env)?;
                    self.layout.write_map(&mut next, *var_idx, idx, v)?;
                }
                CompiledUpdate::MapCondPoint {
                    var_idx,
                    cond,
                    index,
                    value,
                } => {
                    if self.eval_expr(cond, st, &mut env)? != 0 {
                        let idx = self.eval_expr(index, st, &mut env)?;
                        let v = self.eval_expr(value, st, &mut env)?;
                        self.layout.write_map(&mut next, *var_idx, idx, v)?;
                    }
                }
                CompiledUpdate::MapTotal {
                    var_idx,
                    elem_sym,
                    domain_size,
                    value,
                } => {
                    for k in 1..=*domain_size {
                        env.push(*elem_sym, k)?;
                        let v = self.eval_expr(value, st, &mut env)?;
                        env.pop();
                        self.layout.write_map(&mut next, *var_idx, k, v)?;
                    }
                }
                CompiledUpdate::Seq { var_idx, value } => {
                    let scratch = self.eval_seq(value, st, &mut env)?;
                    self.layout.write_seq(&mut next, *var_idx, &scratch)?;
                }
            }
        }
        Ok(self.satisfies_contract(&next)?.then_some((next, mult)))
    }

    pub fn apply_instance<const W: usize>(
        &self,
        st: &PackedState<W>,
        inst_idx: usize,
    ) -> Result<Option<PackedState<W>>, ProtocolError> {
        Ok(self.apply_instance_with_mult(st, inst_idx)?.map(|(s, _)| s))
    }

    /// Computes exact TLA+/TLC action-guard nondeterministic branch multiplicity (`\/` sums branches,
    /// `\E x \in D` sums witnesses, `/\` multiplies branch counts) so `states_generated` matches
    /// Java TLC's `NextStateFunctor` 1-to-1.
    fn eval_guard_multiplicity<const W: usize>(
        &self,
        expr: &CompiledExpr,
        st: &PackedState<W>,
        env: &mut EnvStack,
    ) -> Result<u64, ProtocolError> {
        match expr {
            CompiledExpr::And(items) => {
                let mut prod = 1u64;
                for it in items {
                    let m = self.eval_guard_multiplicity(it, st, env)?;
                    if m == 0 {
                        return Ok(0);
                    }
                    prod = prod
                        .checked_mul(m)
                        .ok_or_else(|| ProtocolError::Eval("guard multiplicity overflow".into()))?;
                }
                Ok(prod)
            }
            CompiledExpr::Or(items) => {
                let mut sum = 0u64;
                for it in items {
                    sum = sum
                        .checked_add(self.eval_guard_multiplicity(it, st, env)?)
                        .ok_or_else(|| ProtocolError::Eval("guard multiplicity overflow".into()))?;
                }
                Ok(sum)
            }
            CompiledExpr::Exists { sym, domain, body } => {
                let hi = match domain {
                    CompiledQuantDomain::Named { size } => *size,
                    CompiledQuantDomain::SeqIndices {
                        var_idx,
                        exclude_last,
                    } => {
                        let len = self.layout.read_seq_len(st, *var_idx) as u64;
                        if *exclude_last {
                            len.saturating_sub(1)
                        } else {
                            len
                        }
                    }
                };
                let mut sum = 0u64;
                for k in 1..=hi {
                    env.push(*sym, k)?;
                    let m = self.eval_guard_multiplicity(body, st, env)?;
                    env.pop();
                    sum = sum
                        .checked_add(m)
                        .ok_or_else(|| ProtocolError::Eval("guard multiplicity overflow".into()))?;
                }
                Ok(sum)
            }
            CompiledExpr::Ite(c, t, e) => {
                if self.eval_expr(c, st, env)? != 0 {
                    self.eval_guard_multiplicity(t, st, env)
                } else {
                    self.eval_guard_multiplicity(e, st, env)
                }
            }
            CompiledExpr::Let(sym, val, body) => {
                let v = self.eval_expr(val, st, env)?;
                env.push(*sym, v)?;
                let m = self.eval_guard_multiplicity(body, st, env);
                env.pop();
                m
            }
            _ => Ok(u64::from(self.eval_expr(expr, st, env)? != 0)),
        }
    }

    fn eval_seq<const W: usize>(
        &self,
        seq: &CompiledSeqExpr,
        st: &PackedState<W>,
        env: &mut EnvStack,
    ) -> Result<SeqScratch, ProtocolError> {
        match seq {
            CompiledSeqExpr::Empty { field_count } => Ok(SeqScratch::empty(*field_count)),
            CompiledSeqExpr::Var {
                var_idx,
                field_count,
            } => {
                let mut sc = SeqScratch::empty(*field_count);
                let len = self.layout.read_seq_len(st, *var_idx);
                sc.len = len;
                for (pos, elem) in sc.elems.iter_mut().enumerate().take(len) {
                    for (fi, slot) in elem.iter_mut().enumerate().take(*field_count) {
                        *slot = self
                            .layout
                            .read_seq_field(st, *var_idx, (pos + 1) as u64, fi)?;
                    }
                }
                Ok(sc)
            }
            CompiledSeqExpr::AppendRecord { seq, fields } => {
                let mut sc = self.eval_seq(seq, st, env)?;
                if sc.len >= MAX_SEQ_CAPACITY {
                    return Err(ProtocolError::Eval("seq append exceeds capacity".into()));
                }
                let pos = sc.len;
                for (fi, fexpr) in fields.iter().enumerate() {
                    sc.elems[pos][fi] = self.eval_expr(fexpr, st, env)?;
                }
                sc.len += 1;
                Ok(sc)
            }
            CompiledSeqExpr::Concat { left, right } => {
                let mut l = self.eval_seq(left, st, env)?;
                let r = self.eval_seq(right, st, env)?;
                if l.len + r.len > MAX_SEQ_CAPACITY {
                    return Err(ProtocolError::Eval("seq concat exceeds capacity".into()));
                }
                for p in 0..r.len {
                    l.elems[l.len + p] = r.elems[p];
                }
                l.len += r.len;
                Ok(l)
            }
            CompiledSeqExpr::Tail {
                var_idx,
                field_count,
            } => {
                let mut sc = SeqScratch::empty(*field_count);
                let len = self.layout.read_seq_len(st, *var_idx);
                if len == 0 {
                    return Err(ProtocolError::Eval("Tail of empty seq".into()));
                }
                sc.len = len - 1;
                for (pos, elem) in sc.elems.iter_mut().enumerate().take(sc.len) {
                    for (fi, slot) in elem.iter_mut().enumerate().take(*field_count) {
                        *slot = self
                            .layout
                            .read_seq_field(st, *var_idx, (pos + 2) as u64, fi)?;
                    }
                }
                Ok(sc)
            }
            CompiledSeqExpr::Ite {
                cond,
                then_seq,
                else_seq,
            } => {
                if self.eval_expr(cond, st, env)? != 0 {
                    self.eval_seq(then_seq, st, env)
                } else {
                    self.eval_seq(else_seq, st, env)
                }
            }
        }
    }

    fn eval_expr<const W: usize>(
        &self,
        expr: &CompiledExpr,
        st: &PackedState<W>,
        env: &mut EnvStack,
    ) -> Result<u64, ProtocolError> {
        match expr {
            CompiledExpr::Lit(v) => Ok(*v),
            CompiledExpr::StateScalar(vidx) => Ok(self.layout.read_scalar(st, *vidx)),
            CompiledExpr::Local(sym) => env.get(*sym),
            CompiledExpr::Not(e) => Ok(u64::from(self.eval_expr(e, st, env)? == 0)),
            CompiledExpr::And(items) => {
                for it in items {
                    if self.eval_expr(it, st, env)? == 0 {
                        return Ok(0);
                    }
                }
                Ok(1)
            }
            CompiledExpr::Or(items) => {
                for it in items {
                    if self.eval_expr(it, st, env)? != 0 {
                        return Ok(1);
                    }
                }
                Ok(0)
            }
            CompiledExpr::Implies(a, b) => {
                if self.eval_expr(a, st, env)? == 0 {
                    Ok(1)
                } else {
                    Ok(u64::from(self.eval_expr(b, st, env)? != 0))
                }
            }
            CompiledExpr::Iff(a, b) => {
                let va = self.eval_expr(a, st, env)? != 0;
                let vb = self.eval_expr(b, st, env)? != 0;
                Ok(u64::from(va == vb))
            }
            CompiledExpr::Eq(a, b) => Ok(u64::from(
                self.eval_expr(a, st, env)? == self.eval_expr(b, st, env)?,
            )),
            CompiledExpr::Ne(a, b) => Ok(u64::from(
                self.eval_expr(a, st, env)? != self.eval_expr(b, st, env)?,
            )),
            CompiledExpr::Lt(a, b) => Ok(u64::from(
                self.eval_expr(a, st, env)? < self.eval_expr(b, st, env)?,
            )),
            CompiledExpr::Le(a, b) => Ok(u64::from(
                self.eval_expr(a, st, env)? <= self.eval_expr(b, st, env)?,
            )),
            CompiledExpr::Gt(a, b) => Ok(u64::from(
                self.eval_expr(a, st, env)? > self.eval_expr(b, st, env)?,
            )),
            CompiledExpr::Ge(a, b) => Ok(u64::from(
                self.eval_expr(a, st, env)? >= self.eval_expr(b, st, env)?,
            )),
            CompiledExpr::InSet(e, cands) => {
                let v = self.eval_expr(e, st, env)?;
                for c in cands {
                    if self.eval_expr(c, st, env)? == v {
                        return Ok(1);
                    }
                }
                Ok(0)
            }
            CompiledExpr::Add(a, b) => {
                let va = self.eval_expr(a, st, env)?;
                let vb = self.eval_expr(b, st, env)?;
                va.checked_add(vb)
                    .ok_or_else(|| ProtocolError::Eval("integer overflow in add".into()))
            }
            CompiledExpr::Sub(a, b) => {
                let va = self.eval_expr(a, st, env)?;
                let vb = self.eval_expr(b, st, env)?;
                va.checked_sub(vb)
                    .ok_or_else(|| ProtocolError::Eval("integer underflow in sub".into()))
            }
            CompiledExpr::Ite(c, t, e) => {
                if self.eval_expr(c, st, env)? != 0 {
                    self.eval_expr(t, st, env)
                } else {
                    self.eval_expr(e, st, env)
                }
            }
            CompiledExpr::Let(sym, val, body) => {
                let v = self.eval_expr(val, st, env)?;
                env.push(*sym, v)?;
                let res = self.eval_expr(body, st, env);
                env.pop();
                res
            }
            CompiledExpr::MapIndex { var_idx, index } => {
                let idx = self.eval_expr(index, st, env)?;
                self.layout.read_map(st, *var_idx, idx)
            }
            CompiledExpr::Count { sym, domain, body } => {
                let mut count = 0;
                for k in 1..=*domain {
                    env.push(*sym, k)?;
                    let value = self.eval_expr(body, st, env);
                    env.pop();
                    count += u64::from(value? != 0);
                }
                Ok(count)
            }
            CompiledExpr::Forall { sym, domain, body } => {
                let hi = match domain {
                    CompiledQuantDomain::Named { size } => *size,
                    CompiledQuantDomain::SeqIndices {
                        var_idx,
                        exclude_last,
                    } => {
                        let len = self.layout.read_seq_len(st, *var_idx) as u64;
                        if *exclude_last {
                            len.saturating_sub(1)
                        } else {
                            len
                        }
                    }
                };
                for k in 1..=hi {
                    env.push(*sym, k)?;
                    let ok = self.eval_expr(body, st, env)?;
                    env.pop();
                    if ok == 0 {
                        return Ok(0);
                    }
                }
                Ok(1)
            }
            CompiledExpr::Exists { sym, domain, body } => {
                let hi = match domain {
                    CompiledQuantDomain::Named { size } => *size,
                    CompiledQuantDomain::SeqIndices {
                        var_idx,
                        exclude_last,
                    } => {
                        let len = self.layout.read_seq_len(st, *var_idx) as u64;
                        if *exclude_last {
                            len.saturating_sub(1)
                        } else {
                            len
                        }
                    }
                };
                for k in 1..=hi {
                    env.push(*sym, k)?;
                    let ok = self.eval_expr(body, st, env)?;
                    env.pop();
                    if ok != 0 {
                        return Ok(1);
                    }
                }
                Ok(0)
            }
            CompiledExpr::SeqLen(s) => Ok(self.eval_seq(s, st, env)?.len as u64),
            CompiledExpr::SeqIsEmpty(s) => Ok(u64::from(self.eval_seq(s, st, env)?.len == 0)),
            CompiledExpr::SeqHeadField { var_idx, field_idx } => {
                self.layout.read_seq_field(st, *var_idx, 1, *field_idx)
            }
            CompiledExpr::SeqIndexField {
                var_idx,
                index,
                field_idx,
            } => {
                let idx = self.eval_expr(index, st, env)?;
                self.layout.read_seq_field(st, *var_idx, idx, *field_idx)
            }
        }
    }
}

fn find_seq_field(
    layout: &BitLayout,
    seq_name: &str,
    field_name: &str,
) -> Result<(usize, usize), ProtocolError> {
    let vidx = *layout
        .var_index
        .get(seq_name)
        .ok_or_else(|| ProtocolError::Validation(format!("unknown seq var '{seq_name}'")))?;
    match &layout.vars[vidx] {
        VarLayout::Seq { fields, .. } => {
            let fidx = fields
                .iter()
                .position(|f| f.name == field_name)
                .ok_or_else(|| {
                    ProtocolError::Validation(format!(
                        "seq '{seq_name}' has no field '{field_name}'"
                    ))
                })?;
            Ok((vidx, fidx))
        }
        _ => Err(ProtocolError::Validation(format!(
            "variable '{seq_name}' is not a bounded sequence"
        ))),
    }
}

fn compile_seq_expr(
    ir: &ProtocolIr,
    layout: &BitLayout,
    syms: &mut SymTable,
    seq: &SeqExpr,
    expected_var_idx: Option<usize>,
) -> Result<CompiledSeqExpr, ProtocolError> {
    match seq {
        SeqExpr::Empty => {
            let fcnt = match expected_var_idx {
                Some(vidx) => match &layout.vars[vidx] {
                    VarLayout::Seq { fields, .. } => fields.len(),
                    _ => 0,
                },
                None => 0,
            };
            Ok(CompiledSeqExpr::Empty { field_count: fcnt })
        }
        SeqExpr::Var { name } => {
            let vidx = *layout
                .var_index
                .get(name)
                .ok_or_else(|| ProtocolError::Validation(format!("unknown seq var '{name}'")))?;
            let fcnt = match &layout.vars[vidx] {
                VarLayout::Seq { fields, .. } => fields.len(),
                _ => {
                    return Err(ProtocolError::Validation(format!(
                        "variable '{name}' is not a bounded sequence"
                    )))
                }
            };
            Ok(CompiledSeqExpr::Var {
                var_idx: vidx,
                field_count: fcnt,
            })
        }
        SeqExpr::AppendRecord { seq, fields } => {
            let inner = compile_seq_expr(ir, layout, syms, seq, expected_var_idx)?;
            let target_vidx = match expected_var_idx {
                Some(v) => v,
                None => match &inner {
                    CompiledSeqExpr::Var { var_idx, .. } => *var_idx,
                    _ => {
                        return Err(ProtocolError::Validation(
                            "cannot infer record field order for AppendRecord".into(),
                        ))
                    }
                },
            };
            let field_layouts = match &layout.vars[target_vidx] {
                VarLayout::Seq { fields: fl, .. } => fl,
                _ => {
                    return Err(ProtocolError::Validation(
                        "AppendRecord target is not a seq".into(),
                    ))
                }
            };
            let mut compiled_fields = Vec::with_capacity(field_layouts.len());
            for fl in field_layouts {
                let expr = fields.get(&fl.name).ok_or_else(|| {
                    ProtocolError::Validation(format!("AppendRecord missing field '{}'", fl.name))
                })?;
                compiled_fields.push(compile_expr(ir, layout, syms, expr)?);
            }
            Ok(CompiledSeqExpr::AppendRecord {
                seq: Box::new(inner),
                fields: compiled_fields,
            })
        }
        SeqExpr::Concat { left, right } => Ok(CompiledSeqExpr::Concat {
            left: Box::new(compile_seq_expr(ir, layout, syms, left, expected_var_idx)?),
            right: Box::new(compile_seq_expr(ir, layout, syms, right, expected_var_idx)?),
        }),
        SeqExpr::Tail { seq } => {
            let vidx = *layout
                .var_index
                .get(seq)
                .ok_or_else(|| ProtocolError::Validation(format!("unknown seq var '{seq}'")))?;
            let fcnt = match &layout.vars[vidx] {
                VarLayout::Seq { fields, .. } => fields.len(),
                _ => {
                    return Err(ProtocolError::Validation(format!(
                        "variable '{seq}' is not a bounded sequence"
                    )))
                }
            };
            Ok(CompiledSeqExpr::Tail {
                var_idx: vidx,
                field_count: fcnt,
            })
        }
        SeqExpr::Ite {
            cond,
            then_seq,
            else_seq,
        } => Ok(CompiledSeqExpr::Ite {
            cond: Box::new(compile_expr(ir, layout, syms, cond)?),
            then_seq: Box::new(compile_seq_expr(
                ir,
                layout,
                syms,
                then_seq,
                expected_var_idx,
            )?),
            else_seq: Box::new(compile_seq_expr(
                ir,
                layout,
                syms,
                else_seq,
                expected_var_idx,
            )?),
        }),
    }
}

fn compile_expr(
    ir: &ProtocolIr,
    layout: &BitLayout,
    syms: &mut SymTable,
    expr: &Expr,
) -> Result<CompiledExpr, ProtocolError> {
    match expr {
        Expr::BoolLit { value } => Ok(CompiledExpr::Lit(u64::from(*value))),
        Expr::IntLit { value } => Ok(CompiledExpr::Lit(*value)),
        Expr::EnumLit { enum_name, variant } => {
            Ok(CompiledExpr::Lit(ir.enum_index(enum_name, variant)?))
        }
        Expr::ConstRef { name } => {
            let v =
                ir.constants.get(name).map(|c| c.value).ok_or_else(|| {
                    ProtocolError::Validation(format!("unknown constant '{name}'"))
                })?;
            Ok(CompiledExpr::Lit(v))
        }
        Expr::DomainSize { domain } => Ok(CompiledExpr::Lit(ir.domain_size(domain)?)),
        Expr::VarRef { name } => {
            if let Some(sym) = syms.lookup(name) {
                Ok(CompiledExpr::Local(sym))
            } else if let Some(&vidx) = layout.var_index.get(name) {
                Ok(CompiledExpr::StateScalar(vidx))
            } else {
                Err(ProtocolError::Validation(format!(
                    "unknown identifier '{name}'"
                )))
            }
        }
        Expr::Not { expr } => Ok(CompiledExpr::Not(Box::new(compile_expr(
            ir, layout, syms, expr,
        )?))),
        Expr::And { items } => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                out.push(compile_expr(ir, layout, syms, it)?);
            }
            Ok(CompiledExpr::And(out))
        }
        Expr::Or { items } => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                out.push(compile_expr(ir, layout, syms, it)?);
            }
            Ok(CompiledExpr::Or(out))
        }
        Expr::Implies { lhs, rhs } => Ok(CompiledExpr::Implies(
            Box::new(compile_expr(ir, layout, syms, lhs)?),
            Box::new(compile_expr(ir, layout, syms, rhs)?),
        )),
        Expr::Iff { lhs, rhs } => Ok(CompiledExpr::Iff(
            Box::new(compile_expr(ir, layout, syms, lhs)?),
            Box::new(compile_expr(ir, layout, syms, rhs)?),
        )),
        Expr::Eq { lhs, rhs } => Ok(CompiledExpr::Eq(
            Box::new(compile_expr(ir, layout, syms, lhs)?),
            Box::new(compile_expr(ir, layout, syms, rhs)?),
        )),
        Expr::Ne { lhs, rhs } => Ok(CompiledExpr::Ne(
            Box::new(compile_expr(ir, layout, syms, lhs)?),
            Box::new(compile_expr(ir, layout, syms, rhs)?),
        )),
        Expr::Lt { lhs, rhs } => Ok(CompiledExpr::Lt(
            Box::new(compile_expr(ir, layout, syms, lhs)?),
            Box::new(compile_expr(ir, layout, syms, rhs)?),
        )),
        Expr::Le { lhs, rhs } => Ok(CompiledExpr::Le(
            Box::new(compile_expr(ir, layout, syms, lhs)?),
            Box::new(compile_expr(ir, layout, syms, rhs)?),
        )),
        Expr::Gt { lhs, rhs } => Ok(CompiledExpr::Gt(
            Box::new(compile_expr(ir, layout, syms, lhs)?),
            Box::new(compile_expr(ir, layout, syms, rhs)?),
        )),
        Expr::Ge { lhs, rhs } => Ok(CompiledExpr::Ge(
            Box::new(compile_expr(ir, layout, syms, lhs)?),
            Box::new(compile_expr(ir, layout, syms, rhs)?),
        )),
        Expr::InSet { elem, candidates } => {
            let ce = compile_expr(ir, layout, syms, elem)?;
            let mut cc = Vec::with_capacity(candidates.len());
            for c in candidates {
                cc.push(compile_expr(ir, layout, syms, c)?);
            }
            Ok(CompiledExpr::InSet(Box::new(ce), cc))
        }
        Expr::Add { lhs, rhs } => Ok(CompiledExpr::Add(
            Box::new(compile_expr(ir, layout, syms, lhs)?),
            Box::new(compile_expr(ir, layout, syms, rhs)?),
        )),
        Expr::Sub { lhs, rhs } => Ok(CompiledExpr::Sub(
            Box::new(compile_expr(ir, layout, syms, lhs)?),
            Box::new(compile_expr(ir, layout, syms, rhs)?),
        )),
        Expr::Ite {
            cond,
            then_expr,
            else_expr,
        } => Ok(CompiledExpr::Ite(
            Box::new(compile_expr(ir, layout, syms, cond)?),
            Box::new(compile_expr(ir, layout, syms, then_expr)?),
            Box::new(compile_expr(ir, layout, syms, else_expr)?),
        )),
        Expr::Let { name, value, body } => {
            let cv = compile_expr(ir, layout, syms, value)?;
            let sym = syms.intern(name);
            let cb = compile_expr(ir, layout, syms, body)?;
            Ok(CompiledExpr::Let(sym, Box::new(cv), Box::new(cb)))
        }
        Expr::MapIndex { map, index } => {
            let vidx = *layout
                .var_index
                .get(map)
                .ok_or_else(|| ProtocolError::Validation(format!("unknown map '{map}'")))?;
            Ok(CompiledExpr::MapIndex {
                var_idx: vidx,
                index: Box::new(compile_expr(ir, layout, syms, index)?),
            })
        }
        Expr::Count { var, domain, body } => Ok(CompiledExpr::Count {
            sym: syms.intern(var),
            domain: ir.domain_size(domain)?,
            body: Box::new(compile_expr(ir, layout, syms, body)?),
        }),
        Expr::Forall { var, domain, body } => {
            let cd = compile_quant_domain(ir, layout, domain)?;
            let sym = syms.intern(var);
            let cb = compile_expr(ir, layout, syms, body)?;
            Ok(CompiledExpr::Forall {
                sym,
                domain: cd,
                body: Box::new(cb),
            })
        }
        Expr::Exists { var, domain, body } => {
            let cd = compile_quant_domain(ir, layout, domain)?;
            let sym = syms.intern(var);
            let cb = compile_expr(ir, layout, syms, body)?;
            Ok(CompiledExpr::Exists {
                sym,
                domain: cd,
                body: Box::new(cb),
            })
        }
        Expr::SeqLen { seq } => Ok(CompiledExpr::SeqLen(Box::new(compile_seq_expr(
            ir, layout, syms, seq, None,
        )?))),
        Expr::SeqIsEmpty { seq } => Ok(CompiledExpr::SeqIsEmpty(Box::new(compile_seq_expr(
            ir, layout, syms, seq, None,
        )?))),
        Expr::SeqHeadField { seq, field } => {
            let (var_idx, field_idx) = find_seq_field(layout, seq, field)?;
            Ok(CompiledExpr::SeqHeadField { var_idx, field_idx })
        }
        Expr::SeqIndexField { seq, index, field } => {
            let (var_idx, field_idx) = find_seq_field(layout, seq, field)?;
            Ok(CompiledExpr::SeqIndexField {
                var_idx,
                index: Box::new(compile_expr(ir, layout, syms, index)?),
                field_idx,
            })
        }
    }
}

fn compile_quant_domain(
    ir: &ProtocolIr,
    layout: &BitLayout,
    dom: &QuantDomain,
) -> Result<CompiledQuantDomain, ProtocolError> {
    match dom {
        QuantDomain::Named { domain } => Ok(CompiledQuantDomain::Named {
            size: ir.domain_size(domain)?,
        }),
        QuantDomain::SeqIndices { seq, exclude_last } => {
            let vidx = *layout
                .var_index
                .get(seq)
                .ok_or_else(|| ProtocolError::Validation(format!("unknown seq '{seq}'")))?;
            Ok(CompiledQuantDomain::SeqIndices {
                var_idx: vidx,
                exclude_last: *exclude_last,
            })
        }
    }
}

fn compile_update(
    ir: &ProtocolIr,
    layout: &BitLayout,
    syms: &mut SymTable,
    upd: &VarUpdate,
) -> Result<CompiledUpdate, ProtocolError> {
    let vidx = *layout.var_index.get(upd.var_name()).ok_or_else(|| {
        ProtocolError::Validation(format!("unknown update var '{}'", upd.var_name()))
    })?;
    match upd {
        VarUpdate::Scalar { value, .. } => Ok(CompiledUpdate::Scalar {
            var_idx: vidx,
            value: compile_expr(ir, layout, syms, value)?,
        }),
        VarUpdate::MapPoint { index, value, .. } => Ok(CompiledUpdate::MapPoint {
            var_idx: vidx,
            index: compile_expr(ir, layout, syms, index)?,
            value: compile_expr(ir, layout, syms, value)?,
        }),
        VarUpdate::MapCondPoint {
            cond, index, value, ..
        } => Ok(CompiledUpdate::MapCondPoint {
            var_idx: vidx,
            cond: compile_expr(ir, layout, syms, cond)?,
            index: compile_expr(ir, layout, syms, index)?,
            value: compile_expr(ir, layout, syms, value)?,
        }),
        VarUpdate::MapTotal {
            elem_var,
            domain,
            value,
            ..
        } => {
            let sz = ir.domain_size(domain)?;
            let sym = syms.intern(elem_var);
            let cv = compile_expr(ir, layout, syms, value)?;
            Ok(CompiledUpdate::MapTotal {
                var_idx: vidx,
                elem_sym: sym,
                domain_size: sz,
                value: cv,
            })
        }
        VarUpdate::Seq { value, .. } => Ok(CompiledUpdate::Seq {
            var_idx: vidx,
            value: compile_seq_expr(ir, layout, syms, value, Some(vidx))?,
        }),
    }
}

/// Precomputed stack-only symmetry orbit table for canonicalizing `PackedState<W>`.
#[derive(Debug, Clone)]
pub struct SymmetryOrbitTable {
    pub domain: String,
    pub domain_size: usize,
    /// Permutations: `perm[x]` = `pi(x + 1) - 1` for 0-based `x in 0..domain_size`.
    pub perms: Vec<[u8; MAX_SYM_DOMAIN]>,
    pub inv_perms: Vec<[u8; MAX_SYM_DOMAIN]>,
}

impl SymmetryOrbitTable {
    pub fn apply_perm<const W: usize>(
        &self,
        layout: &BitLayout,
        st: &PackedState<W>,
        perm_idx: usize,
    ) -> Result<PackedState<W>, ProtocolError> {
        let perm = &self.perms[perm_idx];
        let inv = &self.inv_perms[perm_idx];
        let mut out = *st;
        let dom = self.domain.as_str();
        let n = self.domain_size;

        for (vi, v) in layout.vars.iter().enumerate() {
            match v {
                VarLayout::Scalar {
                    domain_ref: Some((d, allow_zero)),
                    ..
                } if d == dom => {
                    let raw = layout.read_scalar(st, vi);
                    if raw == 0 && *allow_zero {
                        layout.write_scalar(&mut out, vi, 0)?;
                    } else if raw >= 1 && (raw as usize) <= n {
                        let mapped = (perm[(raw as usize) - 1] as u64) + 1;
                        layout.write_scalar(&mut out, vi, mapped)?;
                    }
                }
                VarLayout::Map {
                    domain: map_dom,
                    domain_size,
                    codomain_domain_ref,
                    ..
                } => {
                    let key_is_sym = map_dom == dom;
                    let val_is_sym = codomain_domain_ref.as_ref().is_some_and(|(d, _)| d == dom);
                    if !key_is_sym && !val_is_sym {
                        continue;
                    }
                    let allow_zero = codomain_domain_ref.as_ref().is_some_and(|(_, z)| *z);
                    for k in 1..=(*domain_size as u64) {
                        let src_k = if key_is_sym {
                            (inv[(k as usize) - 1] as u64) + 1
                        } else {
                            k
                        };
                        let mut val = layout.read_map(st, vi, src_k)?;
                        if val_is_sym
                            && !(val == 0 && allow_zero)
                            && val >= 1
                            && (val as usize) <= n
                        {
                            val = (perm[(val as usize) - 1] as u64) + 1;
                        }
                        layout.write_map(&mut out, vi, k, val)?;
                    }
                }
                VarLayout::Seq { fields, .. } => {
                    let has_sym_field = fields
                        .iter()
                        .any(|f| f.domain_ref.as_ref().is_some_and(|(d, _)| d == dom));
                    if !has_sym_field {
                        continue;
                    }
                    let len = layout.read_seq_len(st, vi);
                    let mut sc = SeqScratch::empty(fields.len());
                    sc.len = len;
                    for (pos, elem) in sc.elems.iter_mut().enumerate().take(len) {
                        for (fi, (f, slot)) in fields.iter().zip(elem.iter_mut()).enumerate() {
                            let mut val = layout.read_seq_field(st, vi, (pos + 1) as u64, fi)?;
                            if let Some((d, allow_zero)) = &f.domain_ref {
                                if d == dom
                                    && !(val == 0 && *allow_zero)
                                    && val >= 1
                                    && (val as usize) <= n
                                {
                                    val = (perm[(val as usize) - 1] as u64) + 1;
                                }
                            }
                            *slot = val;
                        }
                    }
                    layout.write_seq(&mut out, vi, &sc)?;
                }
                _ => {}
            }
        }
        Ok(out)
    }

    pub fn canonicalize<const W: usize>(
        &self,
        layout: &BitLayout,
        st: &PackedState<W>,
    ) -> Result<PackedState<W>, ProtocolError> {
        let mut best = *st;
        for pidx in 0..self.perms.len() {
            let cand = self.apply_perm(layout, st, pidx)?;
            if cand.0 < best.0 {
                best = cand;
            }
        }
        Ok(best)
    }
}

#[derive(Debug, Clone, Copy)]
struct ParentLink<const W: usize> {
    parent: PackedState<W>,
    action_inst_idx: u16,
    has_parent: bool,
}

impl<const W: usize> ParentLink<W> {
    const fn none() -> Self {
        Self {
            parent: PackedState::zero(),
            action_inst_idx: 0,
            has_parent: false,
        }
    }
}

struct FlatStateShard<const W: usize> {
    cap: usize,
    len: usize,
    occupied: Vec<u64>,
    keys: Vec<PackedState<W>>,
    parents: Vec<ParentLink<W>>,
}

impl<const W: usize> FlatStateShard<W> {
    fn with_capacity(initial_pow2: usize) -> Self {
        let cap = initial_pow2.max(64).next_power_of_two();
        Self {
            cap,
            len: 0,
            occupied: vec![0u64; cap / 64],
            keys: vec![PackedState::zero(); cap],
            parents: vec![ParentLink::none(); cap],
        }
    }

    #[inline]
    fn is_occupied(&self, idx: usize) -> bool {
        (self.occupied[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    fn set_occupied(&mut self, idx: usize) {
        self.occupied[idx >> 6] |= 1u64 << (idx & 63);
    }

    fn grow(&mut self) {
        let new_cap = self.cap * 2;
        let old_cap = self.cap;
        let old_occ = std::mem::replace(&mut self.occupied, vec![0u64; new_cap / 64]);
        let old_keys = std::mem::replace(&mut self.keys, vec![PackedState::zero(); new_cap]);
        let old_parents = std::mem::replace(&mut self.parents, vec![ParentLink::none(); new_cap]);
        self.cap = new_cap;
        let mask = new_cap - 1;
        for i in 0..old_cap {
            if (old_occ[i >> 6] & (1u64 << (i & 63))) != 0 {
                let k = old_keys[i];
                let p = old_parents[i];
                let mut pos = (k.hash64() as usize) & mask;
                while self.is_occupied(pos) {
                    pos = (pos + 1) & mask;
                }
                self.set_occupied(pos);
                self.keys[pos] = k;
                self.parents[pos] = p;
            }
        }
    }

    fn insert(&mut self, key: PackedState<W>, parent: ParentLink<W>) -> bool {
        if (self.len + 1) * 10 >= self.cap * 7 {
            self.grow();
        }
        let mask = self.cap - 1;
        let mut pos = (key.hash64() as usize) & mask;
        while self.is_occupied(pos) {
            if self.keys[pos] == key {
                return false;
            }
            pos = (pos + 1) & mask;
        }
        self.set_occupied(pos);
        self.keys[pos] = key;
        self.parents[pos] = parent;
        self.len += 1;
        true
    }

    fn lookup_parent(&self, key: PackedState<W>) -> Option<ParentLink<W>> {
        let mask = self.cap - 1;
        let mut pos = (key.hash64() as usize) & mask;
        while self.is_occupied(pos) {
            if self.keys[pos] == key {
                return Some(self.parents[pos]);
            }
            pos = (pos + 1) & mask;
        }
        None
    }
}

#[derive(Debug, Clone, Default)]
pub struct ExplicitOptions {
    pub check_deadlock: bool,
    pub skip_safety: bool,
    pub deterministic: bool,
    pub max_depth_limit: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct ExplicitOutcome {
    pub stats: ExplicitStats,
    pub violation: Option<ValidatedTrace>,
    pub action_enabled_counts: BTreeMap<String, u64>,
}

pub fn run_explicit_bfs(
    ir: &ProtocolIr,
    orbit: Option<&SymmetryOrbitTable>,
    opts: &ExplicitOptions,
) -> Result<ExplicitOutcome, ProtocolError> {
    let compiled = CompiledProtocol::compile(ir)?;
    let bits = compiled.layout.total_bits;
    if bits <= 64 {
        run_explicit_typed::<1>(&compiled, orbit, opts)
    } else if bits <= 128 {
        run_explicit_typed::<2>(&compiled, orbit, opts)
    } else {
        run_explicit_typed::<6>(&compiled, orbit, opts)
    }
}

fn add_state_count(total: &mut u64, increment: u64) -> Result<(), ProtocolError> {
    *total = total
        .checked_add(increment)
        .ok_or_else(|| ProtocolError::Eval("explicit exploration count exceeds u64".into()))?;
    Ok(())
}

fn run_explicit_typed<const W: usize>(
    compiled: &CompiledProtocol,
    orbit: Option<&SymmetryOrbitTable>,
    opts: &ExplicitOptions,
) -> Result<ExplicitOutcome, ProtocolError> {
    let t0 = Instant::now();
    let mut shards: Vec<FlatStateShard<W>> = (0..NUM_SHARDS)
        .map(|_| FlatStateShard::<W>::with_capacity(256))
        .collect();

    let raw_inits = compiled.build_init_states::<W>()?;
    let mut states_generated = 0u64;
    let mut distinct_states = 0u64;
    let mut frontier: Vec<PackedState<W>> = Vec::with_capacity(raw_inits.len());
    let mut action_counts = vec![0u64; compiled.actions.len()];

    for init_st in &raw_inits {
        add_state_count(&mut states_generated, 1)?;
        let key = match orbit {
            Some(orb) => orb.canonicalize(&compiled.layout, init_st)?,
            None => *init_st,
        };
        let shard_idx = (key.hash64() as usize) & (NUM_SHARDS - 1);
        if shards[shard_idx].insert(key, ParentLink::none()) {
            add_state_count(&mut distinct_states, 1)?;
            if !opts.skip_safety {
                if let Some(clause) = compiled.check_safety(&key)? {
                    let trace = build_and_validate_trace(
                        compiled,
                        &raw_inits,
                        &shards,
                        orbit,
                        key,
                        "safety_violation",
                        Some(clause),
                    )?;
                    return Ok(ExplicitOutcome {
                        stats: ExplicitStats {
                            bit_width: compiled.layout.total_bits,
                            packed_words: W,
                            shards: NUM_SHARDS,
                            states_generated,
                            distinct_states,
                            max_depth: 1,
                            symmetry_applied: orbit.is_some(),
                            check_deadlock: opts.check_deadlock,
                            safety_checked: !opts.skip_safety,
                            elapsed_ms: if opts.deterministic {
                                0
                            } else {
                                t0.elapsed().as_millis() as u64
                            },
                        },
                        violation: Some(trace),
                        action_enabled_counts: summarize_action_counts(compiled, &action_counts),
                    });
                }
            }
            frontier.push(key);
        }
    }

    let mut current_depth = 1u64;
    let mut max_depth = if distinct_states > 0 { 1u64 } else { 0u64 };

    while !frontier.is_empty() {
        if let Some(limit) = opts.max_depth_limit {
            if current_depth >= limit {
                break;
            }
        }
        let n_threads = rayon::current_num_threads().max(1);
        let chunk_size = (frontier.len() / (n_threads * 4)).clamp(16, 512);
        let num_actions = compiled.actions.len();
        let num_instances = compiled.atomic_instances.len();

        let chunk_results: Vec<Result<ChunkExpansion<W>, ProtocolError>> = frontier
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut buckets: Vec<Vec<(PackedState<W>, PackedState<W>, u16)>> =
                    (0..NUM_SHARDS).map(|_| Vec::new()).collect();
                let mut local_generated = 0u64;
                let mut local_action_counts = vec![0u64; num_actions];
                let mut local_deadlock: Option<PackedState<W>> = None;

                for &st in chunk {
                    let mut enabled = false;
                    for inst_idx in 0..num_instances {
                        if let Some((next_st, mult)) =
                            compiled.apply_instance_with_mult(&st, inst_idx)?
                        {
                            add_state_count(&mut local_generated, mult)?;
                            enabled = true;
                            let action = compiled.atomic_instances[inst_idx].action_idx;
                            add_state_count(&mut local_action_counts[action], mult)?;
                            let next_key = match orbit {
                                Some(orb) => orb.canonicalize(&compiled.layout, &next_st)?,
                                None => next_st,
                            };
                            let sidx = (next_key.hash64() as usize) & (NUM_SHARDS - 1);
                            buckets[sidx].push((next_key, st, inst_idx as u16));
                        }
                    }
                    if opts.check_deadlock && !enabled && local_deadlock.is_none() {
                        local_deadlock = Some(st);
                    }
                }
                Ok(ChunkExpansion {
                    states_generated: local_generated,
                    buckets,
                    deadlock: local_deadlock,
                    action_counts: local_action_counts,
                })
            })
            .collect();

        let mut chunks = Vec::with_capacity(chunk_results.len());
        let mut first_deadlock: Option<PackedState<W>> = None;
        for res in chunk_results {
            let c = res?;
            add_state_count(&mut states_generated, c.states_generated)?;
            for (ai, cnt) in c.action_counts.iter().enumerate() {
                add_state_count(&mut action_counts[ai], *cnt)?;
            }
            if first_deadlock.is_none() && c.deadlock.is_some() {
                first_deadlock = c.deadlock;
            }
            chunks.push(c);
        }

        if let Some(dl_state) = first_deadlock {
            let trace = build_and_validate_trace(
                compiled,
                &raw_inits,
                &shards,
                orbit,
                dl_state,
                "deadlock",
                Some("DeadlockFreedom".to_string()),
            )?;
            return Ok(ExplicitOutcome {
                stats: ExplicitStats {
                    bit_width: compiled.layout.total_bits,
                    packed_words: W,
                    shards: NUM_SHARDS,
                    states_generated,
                    distinct_states,
                    max_depth,
                    symmetry_applied: orbit.is_some(),
                    check_deadlock: opts.check_deadlock,
                    safety_checked: !opts.skip_safety,
                    elapsed_ms: if opts.deterministic {
                        0
                    } else {
                        t0.elapsed().as_millis() as u64
                    },
                },
                violation: Some(trace),
                action_enabled_counts: summarize_action_counts(compiled, &action_counts),
            });
        }

        let skip_safety = opts.skip_safety;
        type ShardStepOut<const N: usize> = (Vec<PackedState<N>>, Option<(PackedState<N>, String)>);
        let shard_outputs: Vec<Result<ShardStepOut<W>, ProtocolError>> = shards
            .par_iter_mut()
            .enumerate()
            .map(|(shard_idx, shard)| {
                let mut next_part = Vec::new();
                let mut first_viol: Option<(PackedState<W>, String)> = None;
                for chunk in &chunks {
                    for &(key, parent, action_inst_idx) in &chunk.buckets[shard_idx] {
                        let pl = ParentLink {
                            parent,
                            action_inst_idx,
                            has_parent: true,
                        };
                        if shard.insert(key, pl) {
                            if !skip_safety && first_viol.is_none() {
                                if let Some(clause) = compiled.check_safety(&key)? {
                                    first_viol = Some((key, clause));
                                }
                            }
                            next_part.push(key);
                        }
                    }
                }
                Ok((next_part, first_viol))
            })
            .collect();

        let mut next_frontier = Vec::new();
        let mut violation_hit: Option<(PackedState<W>, String)> = None;
        for out in shard_outputs {
            let (part, viol) = out?;
            add_state_count(&mut distinct_states, part.len() as u64)?;
            next_frontier.extend(part);
            if violation_hit.is_none() && viol.is_some() {
                violation_hit = viol;
            }
        }

        if !next_frontier.is_empty() {
            add_state_count(&mut current_depth, 1)?;
            max_depth = current_depth;
        }

        if let Some((bad_key, clause)) = violation_hit {
            let trace = build_and_validate_trace(
                compiled,
                &raw_inits,
                &shards,
                orbit,
                bad_key,
                "safety_violation",
                Some(clause),
            )?;
            return Ok(ExplicitOutcome {
                stats: ExplicitStats {
                    bit_width: compiled.layout.total_bits,
                    packed_words: W,
                    shards: NUM_SHARDS,
                    states_generated,
                    distinct_states,
                    max_depth,
                    symmetry_applied: orbit.is_some(),
                    check_deadlock: opts.check_deadlock,
                    safety_checked: !opts.skip_safety,
                    elapsed_ms: if opts.deterministic {
                        0
                    } else {
                        t0.elapsed().as_millis() as u64
                    },
                },
                violation: Some(trace),
                action_enabled_counts: summarize_action_counts(compiled, &action_counts),
            });
        }

        frontier = next_frontier;
    }

    Ok(ExplicitOutcome {
        stats: ExplicitStats {
            bit_width: compiled.layout.total_bits,
            packed_words: W,
            shards: NUM_SHARDS,
            states_generated,
            distinct_states,
            max_depth,
            symmetry_applied: orbit.is_some(),
            check_deadlock: opts.check_deadlock,
            safety_checked: !opts.skip_safety,
            elapsed_ms: if opts.deterministic {
                0
            } else {
                t0.elapsed().as_millis() as u64
            },
        },
        violation: None,
        action_enabled_counts: summarize_action_counts(compiled, &action_counts),
    })
}

struct ChunkExpansion<const W: usize> {
    states_generated: u64,
    buckets: Vec<Vec<(PackedState<W>, PackedState<W>, u16)>>,
    deadlock: Option<PackedState<W>>,
    action_counts: Vec<u64>,
}

fn summarize_action_counts(compiled: &CompiledProtocol, counts: &[u64]) -> BTreeMap<String, u64> {
    let mut map = BTreeMap::new();
    for (idx, act) in compiled.actions.iter().enumerate() {
        map.insert(act.id.clone(), counts.get(idx).copied().unwrap_or(0));
    }
    map
}

fn build_and_validate_trace<const W: usize>(
    compiled: &CompiledProtocol,
    raw_inits: &[PackedState<W>],
    shards: &[FlatStateShard<W>],
    orbit: Option<&SymmetryOrbitTable>,
    target_key: PackedState<W>,
    kind: &str,
    violated_clause: Option<String>,
) -> Result<ValidatedTrace, ProtocolError> {
    let mut rev_chain: Vec<(PackedState<W>, Option<u16>)> = Vec::new();
    let mut cur = target_key;
    loop {
        let sidx = (cur.hash64() as usize) & (NUM_SHARDS - 1);
        let link = shards[sidx]
            .lookup_parent(cur)
            .ok_or_else(|| ProtocolError::Eval("parent link missing during trace unwind".into()))?;
        if link.has_parent {
            rev_chain.push((cur, Some(link.action_inst_idx)));
            cur = link.parent;
        } else {
            rev_chain.push((cur, None));
            break;
        }
    }
    rev_chain.reverse();

    // Unfold into a 100% concrete unpermuted execution trace starting from a true Init state.
    let mut concrete_steps: Vec<(PackedState<W>, Option<String>)> = Vec::new();
    let first_canon = rev_chain
        .first()
        .map(|(s, _)| *s)
        .ok_or_else(|| ProtocolError::Eval("empty trace chain".into()))?;

    let concrete_init = match orbit {
        None => raw_inits
            .iter()
            .copied()
            .find(|s| *s == first_canon)
            .ok_or_else(|| ProtocolError::Eval("trace start is not in Init".into()))?,
        Some(orb) => {
            let mut found = None;
            for &cand in raw_inits {
                if orb.canonicalize(&compiled.layout, &cand)? == first_canon {
                    found = Some(cand);
                    break;
                }
            }
            found.ok_or_else(|| ProtocolError::Eval("orbit trace start is not in Init".into()))?
        }
    };
    concrete_steps.push((concrete_init, None));
    let mut cur_concrete = concrete_init;

    for &(target_canon, act_hint) in rev_chain.iter().skip(1) {
        let mut matched: Option<(PackedState<W>, String)> = None;
        if orbit.is_none() {
            if let Some(aidx) = act_hint {
                let idx = aidx as usize;
                if let Some(nxt) = compiled.apply_instance(&cur_concrete, idx)? {
                    if nxt == target_canon {
                        matched = Some((nxt, compiled.atomic_instances[idx].display_label.clone()));
                    }
                }
            }
        }
        if matched.is_none() {
            for idx in 0..compiled.atomic_instances.len() {
                if let Some(nxt) = compiled.apply_instance(&cur_concrete, idx)? {
                    let nxt_key = match orbit {
                        Some(orb) => orb.canonicalize(&compiled.layout, &nxt)?,
                        None => nxt,
                    };
                    if nxt_key == target_canon {
                        matched = Some((nxt, compiled.atomic_instances[idx].display_label.clone()));
                        break;
                    }
                }
            }
        }
        let (next_concrete, label) = matched.ok_or_else(|| {
            ProtocolError::Eval(
                "failed to validate concrete transition step during trace unfold".into(),
            )
        })?;
        concrete_steps.push((next_concrete, Some(label)));
        cur_concrete = next_concrete;
    }

    // Final concrete validation of violation condition at terminal state!
    let final_st = concrete_steps
        .last()
        .map(|(s, _)| *s)
        .ok_or_else(|| ProtocolError::Eval("empty concrete trace".into()))?;
    let violated_clause = if kind == "safety_violation" {
        compiled.check_safety(&final_st)?
    } else {
        violated_clause
    };
    if kind == "safety_violation" && violated_clause.is_none() {
        return Err(ProtocolError::Eval(
            "concrete unfolded trace did not falsify Safety".into(),
        ));
    }

    let mut steps = Vec::with_capacity(concrete_steps.len());
    for (idx, (st, action)) in concrete_steps.into_iter().enumerate() {
        steps.push(TraceStep {
            step: idx,
            action,
            state: compiled.layout.decode_to_json(&st)?,
        });
    }

    Ok(ValidatedTrace {
        kind: kind.to_string(),
        violated_clause,
        init_validated: true,
        transitions_validated: true,
        depth: steps.len(),
        steps,
    })
}

/// Concrete independent validator for traces extracted by SMT BMC or witness queries.
pub fn validate_concrete_json_trace(
    ir: &ProtocolIr,
    raw_states: &[BTreeMap<String, u64>],
    kind: &str,
    expected_violation_or_witness: Option<&Expr>,
) -> Result<ValidatedTrace, ProtocolError> {
    let compiled = CompiledProtocol::compile(ir)?;
    let bits = compiled.layout.total_bits;
    if bits <= 64 {
        validate_json_trace_typed::<1>(
            &compiled,
            ir,
            raw_states,
            kind,
            expected_violation_or_witness,
        )
    } else if bits <= 128 {
        validate_json_trace_typed::<2>(
            &compiled,
            ir,
            raw_states,
            kind,
            expected_violation_or_witness,
        )
    } else {
        validate_json_trace_typed::<6>(
            &compiled,
            ir,
            raw_states,
            kind,
            expected_violation_or_witness,
        )
    }
}

pub(crate) fn pack_from_flat_map<const W: usize>(
    layout: &BitLayout,
    flat: &BTreeMap<String, u64>,
) -> Result<PackedState<W>, ProtocolError> {
    let required = |name: &str| {
        flat.get(name)
            .copied()
            .ok_or_else(|| ProtocolError::Eval(format!("missing trace component {name}")))
    };
    let mut st = PackedState::<W>::zero();
    for (vi, v) in layout.vars.iter().enumerate() {
        match v {
            VarLayout::Scalar { name, .. } => {
                let val = required(name)?;
                layout.write_scalar(&mut st, vi, val)?;
            }
            VarLayout::Map {
                name, domain_size, ..
            } => {
                for k in 1..=(*domain_size as u64) {
                    let key = format!("{name}__{k}");
                    let val = required(&key)?;
                    layout.write_map(&mut st, vi, k, val)?;
                }
            }
            VarLayout::Seq {
                name,
                max_len,
                fields,
                ..
            } => {
                let len_key = format!("{name}__len");
                let len = required(&len_key)? as usize;
                if len > *max_len {
                    return Err(ProtocolError::Eval(
                        "trace sequence exceeds declared capacity".into(),
                    ));
                }
                let mut sc = SeqScratch::empty(fields.len());
                sc.len = len;
                for pos in 0..sc.len {
                    for (fi, f) in fields.iter().enumerate() {
                        let fk = format!("{name}__{}__{}", pos + 1, f.name);
                        sc.elems[pos][fi] = required(&fk)?;
                    }
                }
                layout.write_seq(&mut st, vi, &sc)?;
            }
        }
    }
    Ok(st)
}

fn validate_json_trace_typed<const W: usize>(
    compiled: &CompiledProtocol,
    ir: &ProtocolIr,
    raw_states: &[BTreeMap<String, u64>],
    kind: &str,
    target_predicate: Option<&Expr>,
) -> Result<ValidatedTrace, ProtocolError> {
    if raw_states.is_empty() {
        return Err(ProtocolError::Eval(
            "empty state sequence from SMT model".into(),
        ));
    }
    let inits = compiled.build_init_states::<W>()?;
    let mut packed_seq = Vec::with_capacity(raw_states.len());
    for flat in raw_states {
        packed_seq.push(pack_from_flat_map::<W>(&compiled.layout, flat)?);
    }

    let first = packed_seq[0];
    if !inits.contains(&first) {
        return Err(ProtocolError::Eval(
            "SMT extracted trace s_0 does not satisfy Init".into(),
        ));
    }

    let mut steps = Vec::new();
    steps.push(TraceStep {
        step: 0,
        action: None,
        state: compiled.layout.decode_to_json(&first)?,
    });
    let mut cur = first;

    for &nxt in packed_seq.iter().skip(1) {
        if nxt == cur {
            // Stutter step in [Next]_vars — strip from concrete trace while keeping reachability valid.
            continue;
        }
        let mut action_label = None;
        for idx in 0..compiled.atomic_instances.len() {
            if let Some(cand) = compiled.apply_instance(&cur, idx)? {
                if cand == nxt {
                    action_label = Some(compiled.atomic_instances[idx].display_label.clone());
                    break;
                }
            }
        }
        let Some(lbl) = action_label else {
            return Err(ProtocolError::Eval(
                "SMT extracted step does not match any valid concrete protocol action".into(),
            ));
        };
        steps.push(TraceStep {
            step: steps.len(),
            action: Some(lbl),
            state: compiled.layout.decode_to_json(&nxt)?,
        });
        cur = nxt;
    }

    let violated_clause = if kind == "safety_violation" {
        let Some(clause) = compiled.check_safety(&cur)? else {
            return Err(ProtocolError::Eval(
                "SMT extracted trace final state satisfies Safety (false violation rejected)"
                    .into(),
            ));
        };
        Some(clause)
    } else {
        if let Some(pred) = target_predicate {
            if !compiled.eval_formula(ir, pred, &cur)? {
                return Err(ProtocolError::Eval(
                    "SMT extracted witness trace final state does not satisfy witness predicate"
                        .into(),
                ));
            }
        }
        None
    };

    Ok(ValidatedTrace {
        kind: kind.to_string(),
        violated_clause,
        init_validated: true,
        transitions_validated: true,
        depth: steps.len(),
        steps,
    })
}

/// Concrete independent forward replay validator for functional SSA BMC action traces.
///
/// Replays `(action_id, param_values)` from a concretely matched `Init` state through
/// `CompiledProtocol::apply_instance`, rejecting disabled steps and stopping at the
/// earliest state satisfying the violation or reachability witness target.
pub fn replay_and_validate_bmc_action_trace(
    ir: &ProtocolIr,
    init_choices: &BTreeMap<String, u64>,
    action_steps: &[(usize, Vec<u64>)],
    kind: &str,
    target_predicate: Option<&Expr>,
) -> Result<ValidatedTrace, ProtocolError> {
    let compiled = CompiledProtocol::compile(ir)?;
    let bits = compiled.layout.total_bits;
    if bits <= 64 {
        replay_bmc_action_trace_typed::<1>(
            &compiled,
            ir,
            init_choices,
            action_steps,
            kind,
            target_predicate,
        )
    } else if bits <= 128 {
        replay_bmc_action_trace_typed::<2>(
            &compiled,
            ir,
            init_choices,
            action_steps,
            kind,
            target_predicate,
        )
    } else {
        replay_bmc_action_trace_typed::<6>(
            &compiled,
            ir,
            init_choices,
            action_steps,
            kind,
            target_predicate,
        )
    }
}

fn replay_bmc_action_trace_typed<const W: usize>(
    compiled: &CompiledProtocol,
    ir: &ProtocolIr,
    init_choices: &BTreeMap<String, u64>,
    action_steps: &[(usize, Vec<u64>)],
    kind: &str,
    target_predicate: Option<&Expr>,
) -> Result<ValidatedTrace, ProtocolError> {
    let expected: Vec<_> = ir
        .init
        .iter()
        .filter_map(|init| match init {
            VarInit::DomainChoice { var, .. } => Some(var),
            _ => None,
        })
        .collect();
    if expected.len() != init_choices.len()
        || expected.iter().any(|var| !init_choices.contains_key(*var))
    {
        return Err(ProtocolError::Eval(
            "BMC initial choices differ from the declared Init choices".into(),
        ));
    }
    let inits = compiled.build_init_states::<W>()?;
    let first = inits
        .iter()
        .copied()
        .find(|st| {
            init_choices.iter().all(|(var_name, expected_val)| {
                compiled
                    .layout
                    .var_index
                    .get(var_name)
                    .is_some_and(|&vi| compiled.layout.read_scalar(st, vi) == *expected_val)
            })
        })
        .ok_or_else(|| {
            ProtocolError::Eval("SMT BMC init_choices did not match any concrete Init state".into())
        })?;

    let mut steps = vec![TraceStep {
        step: 0,
        action: None,
        state: compiled.layout.decode_to_json(&first)?,
    }];
    let mut cur = first;

    let check_hit = |st: &PackedState<W>| -> Result<Option<Option<String>>, ProtocolError> {
        if kind == "safety_violation" {
            if let Some(pred) = target_predicate {
                let clause = ir
                    .safety
                    .iter()
                    .find(|f| &f.expr == pred)
                    .ok_or_else(|| ProtocolError::Eval("unknown safety target".into()))?;
                return Ok((!compiled.eval_formula(ir, pred, st)?).then(|| Some(clause.id.clone())));
            }
            if let Some(clause) = compiled.check_safety(st)? {
                return Ok(Some(Some(clause)));
            }
            Ok(None)
        } else if let Some(pred) = target_predicate {
            if compiled.eval_formula(ir, pred, st)? {
                return Ok(Some(None));
            }
            Ok(None)
        } else {
            Ok(Some(None))
        }
    };

    if let Some(violated_clause) = check_hit(&cur)? {
        return Ok(ValidatedTrace {
            kind: kind.to_string(),
            violated_clause,
            init_validated: true,
            transitions_validated: true,
            depth: steps.len(),
            steps,
        });
    }

    for (act_id, param_vals) in action_steps {
        if *act_id == 0 {
            continue;
        }
        let a_idx = act_id.saturating_sub(1);
        let Some(inst_idx) = compiled.atomic_instances.iter().position(|inst| {
            inst.action_idx == a_idx
                && inst.param_bindings.len() == param_vals.len()
                && inst
                    .param_bindings
                    .iter()
                    .zip(param_vals.iter())
                    .all(|(&(_, bv), &pv)| bv == pv)
        }) else {
            return Err(ProtocolError::Eval(format!(
                "SMT BMC decoded invalid action instance (action_idx={a_idx}, params={param_vals:?})"
            )));
        };

        let nxt = compiled
            .apply_instance(&cur, inst_idx)?
            .ok_or_else(|| ProtocolError::Eval("selected BMC action is disabled".into()))?;
        if nxt != cur {
            steps.push(TraceStep {
                step: steps.len(),
                action: Some(compiled.atomic_instances[inst_idx].display_label.clone()),
                state: compiled.layout.decode_to_json(&nxt)?,
            });
            cur = nxt;
        }

        if let Some(violated_clause) = check_hit(&cur)? {
            return Ok(ValidatedTrace {
                kind: kind.to_string(),
                violated_clause,
                init_validated: true,
                transitions_validated: true,
                depth: steps.len(),
                steps,
            });
        }
    }

    Err(ProtocolError::Eval(format!(
        "SMT BMC action replay ({kind}) completed without reaching target condition"
    )))
}
