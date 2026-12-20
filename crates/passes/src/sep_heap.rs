use std::collections::{BTreeMap, BTreeSet};
use sv_ir::SepHeapReceiptStats;
use sv_smt::{DagNodeKind, NodeId, SmtDag, SmtSort};

/// Identifies a disjoint physical memory space in the separating spatial heap
/// `H = *(res_i @ [off_i, off_i + len_i) -> v_i)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HeapRegionId {
    /// Physical buffer / UAV / SSBO / ArgumentBuffer / MSL device buffer.
    Buffer(String),
    /// Workgroup / groupshared / TGSM / threadgroup shared memory.
    Shared(String),
    /// Indexable register slot / local array / output slot.
    RegisterSlot { space: String, index: u32 },
}

impl HeapRegionId {
    fn is_external_buffer(&self) -> bool {
        matches!(self, Self::Buffer(key) if !key.starts_with("tg:"))
    }

    pub fn stable_key(&self) -> String {
        match self {
            HeapRegionId::Buffer(name) => format!("buf:{name}"),
            HeapRegionId::Shared(name) => format!("shared:{name}"),
            HeapRegionId::RegisterSlot { space, index } => format!("reg:{space}:{index}"),
        }
    }
}

/// Symbolic byte offset within a `HeapRegionId`, interpreted modulo `2^32`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymOffset {
    /// Concrete byte offset in `[0, 2^32)`.
    Const(u32),
    /// Affine byte offset `(base * scale + addend) mod 2^32`.
    /// `tainted == true` means `base` (or any transitive dependency) reaches an `Opaque` node
    /// and MUST never be classified as `Disjoint` or `ExactSame` without preserving taint.
    Affine {
        base: NodeId,
        scale: u32,
        addend: u32,
        tainted: bool,
    },
    /// Arbitrary non-affine or opaque-tainted byte offset.
    Opaque { node: NodeId },
}

/// A symbolic byte interval `[offset, offset + byte_len)` inside a heap region,
/// retaining the SMT address node and all implicit dependency edges (opaque taint redline).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymByteRange {
    pub offset: SymOffset,
    pub byte_len: u32,
    pub addr_node: Option<NodeId>,
    pub addr_deps: Vec<NodeId>,
}

impl SymByteRange {
    pub fn from_const_bytes(_dag: &mut SmtDag, byte_offset: u32, byte_len: u32) -> Self {
        Self {
            offset: SymOffset::Const(byte_offset),
            byte_len,
            addr_node: None,
            addr_deps: Vec::new(),
        }
    }

    fn aligned_to(&self, alignment: u32) -> bool {
        alignment.is_power_of_two()
            && match self.offset {
                SymOffset::Const(c) => c.is_multiple_of(alignment),
                SymOffset::Affine {
                    scale,
                    addend,
                    tainted: false,
                    ..
                } => scale.is_multiple_of(alignment) && addend.is_multiple_of(alignment),
                _ => alignment == 1,
            }
    }

    pub fn materialize_addr(&self, dag: &mut SmtDag) -> NodeId {
        if let Some(n) = self.addr_node {
            if dag.sort_of(n) != Some(SmtSort::Bv(32)) {
                return dag.declare_opaque(
                    "sep_address_width",
                    SmtSort::Bv(32),
                    "sep_heap.address",
                    "address is not BV32",
                    vec![n],
                );
            }
            return n;
        }
        match self.offset {
            SymOffset::Const(c) => dag.lit_bv(u64::from(c), 32),
            SymOffset::Affine {
                base,
                scale,
                addend,
                ..
            } => {
                let scaled = if scale == 1 {
                    base
                } else {
                    let s_lit = dag.lit_bv(u64::from(scale), 32);
                    let expr = format!("(bvmul {} {})", dag.name(base), dag.name(s_lit));
                    dag.define("sep_mscale", SmtSort::Bv(32), expr, vec![base, s_lit])
                };
                if addend == 0 {
                    scaled
                } else {
                    let a_lit = dag.lit_bv(u64::from(addend), 32);
                    let expr = format!("(bvadd {} {})", dag.name(scaled), dag.name(a_lit));
                    dag.define("sep_madd", SmtSort::Bv(32), expr, vec![scaled, a_lit])
                }
            }
            SymOffset::Opaque { node } => node,
        }
    }

    pub fn is_addr_opaque_tainted(&self, dag: &SmtDag) -> bool {
        self.addr_node
            .is_some_and(|n| node_is_opaque_tainted(dag, n))
            || self
                .addr_deps
                .iter()
                .any(|&d| node_is_opaque_tainted(dag, d))
    }

    pub fn from_dag_byte_addr(
        dag: &SmtDag,
        addr_node: NodeId,
        byte_len: u32,
        extra_deps: Vec<NodeId>,
    ) -> Self {
        let offset = if extra_deps.iter().any(|&d| node_is_opaque_tainted(dag, d)) {
            SymOffset::Opaque { node: addr_node }
        } else {
            analyze_sym_offset(dag, addr_node)
        };
        let mut addr_deps = vec![addr_node];
        for d in extra_deps {
            if !addr_deps.contains(&d) {
                addr_deps.push(d);
            }
        }
        Self {
            offset,
            byte_len,
            addr_node: Some(addr_node),
            addr_deps,
        }
    }

    pub fn from_dag_elem_index(
        dag: &mut SmtDag,
        elem_idx_node: NodeId,
        elem_stride_bytes: u32,
        member_byte_offset: u32,
        byte_len: u32,
        extra_deps: Vec<NodeId>,
    ) -> Self {
        if dag.sort_of(elem_idx_node) != Some(SmtSort::Bv(32)) {
            let n = dag.declare_opaque(
                "sep_index_width",
                SmtSort::Bv(32),
                "sep_heap.index",
                "index is not BV32",
                vec![elem_idx_node],
            );
            return Self::from_dag_byte_addr(dag, n, byte_len, extra_deps);
        }
        let analyzed = analyze_sym_offset(dag, elem_idx_node);
        let extra_tainted = extra_deps.iter().any(|&d| node_is_opaque_tainted(dag, d));
        if let SymOffset::Const(c) = analyzed {
            if !extra_tainted {
                let byte_c = c
                    .wrapping_mul(elem_stride_bytes)
                    .wrapping_add(member_byte_offset);
                return Self {
                    offset: SymOffset::Const(byte_c),
                    byte_len,
                    addr_node: None,
                    addr_deps: extra_deps,
                };
            }
        }
        let byte_addr_node = if elem_stride_bytes == 1 && member_byte_offset == 0 {
            elem_idx_node
        } else {
            let scaled = if elem_stride_bytes == 1 {
                elem_idx_node
            } else {
                let s_lit = dag.lit_bv(u64::from(elem_stride_bytes), 32);
                let expr = format!("(bvmul {} {})", dag.name(elem_idx_node), dag.name(s_lit));
                dag.define(
                    "sep_bscale",
                    SmtSort::Bv(32),
                    expr,
                    vec![elem_idx_node, s_lit],
                )
            };
            if member_byte_offset == 0 {
                scaled
            } else {
                let off_lit = dag.lit_bv(u64::from(member_byte_offset), 32);
                let expr = format!("(bvadd {} {})", dag.name(scaled), dag.name(off_lit));
                dag.define("sep_boff", SmtSort::Bv(32), expr, vec![scaled, off_lit])
            }
        };
        let mut deps = vec![elem_idx_node, byte_addr_node];
        for d in extra_deps {
            if !deps.contains(&d) {
                deps.push(d);
            }
        }
        let offset = if extra_tainted {
            SymOffset::Opaque {
                node: byte_addr_node,
            }
        } else {
            match analyzed {
                SymOffset::Const(c) => {
                    let byte_c = c
                        .wrapping_mul(elem_stride_bytes)
                        .wrapping_add(member_byte_offset);
                    SymOffset::Const(byte_c)
                }
                SymOffset::Affine {
                    base,
                    scale,
                    addend,
                    tainted,
                } => SymOffset::Affine {
                    base,
                    scale: scale.wrapping_mul(elem_stride_bytes),
                    addend: addend
                        .wrapping_mul(elem_stride_bytes)
                        .wrapping_add(member_byte_offset),
                    tainted,
                },
                SymOffset::Opaque { .. } => SymOffset::Opaque {
                    node: byte_addr_node,
                },
            }
        };
        Self {
            offset,
            byte_len,
            addr_node: Some(byte_addr_node),
            addr_deps: deps,
        }
    }
}

/// Exact spatial relationship between two `(HeapRegionId, SymByteRange)` accesses in `Z_{2^32}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpatialRelation {
    /// Distinct physical memory regions.
    DifferentRegion,
    /// Same region, provably disjoint byte intervals for every 32-bit valuation.
    Disjoint,
    /// Same region, identical byte offset and identical byte length for every valuation.
    ExactSame,
    /// Same region, deterministic overlapping intervals where `b.offset - a.offset == rel_offset_b_minus_a`.
    DefinitePartialOverlap { rel_offset_b_minus_a: i64 },
    /// Cannot prove disjointness or exact alignment (conservative fallback required).
    MayAlias,
}

impl SpatialRelation {
    #[inline]
    pub fn is_provably_disjoint(self) -> bool {
        matches!(
            self,
            SpatialRelation::DifferentRegion | SpatialRelation::Disjoint
        )
    }
}

/// Analyze whether a `NodeId` transitively depends on an `Opaque` node in `dag`.
pub fn node_is_opaque_tainted(dag: &SmtDag, root: NodeId) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(node) = dag.node(id) else {
            return true;
        };
        if matches!(node.kind, DagNodeKind::Opaque { .. }) {
            return true;
        }
        stack.extend(node.deps.iter().copied());
    }
    false
}

/// Recognize constant or affine `(base * scale + addend) mod 2^32` byte offsets from `SmtDag`.
pub fn analyze_sym_offset(dag: &SmtDag, node: NodeId) -> SymOffset {
    let tainted = node_is_opaque_tainted(dag, node);
    if tainted || dag.sort_of(node) != Some(SmtSort::Bv(32)) {
        return SymOffset::Opaque { node };
    }
    analyze_affine_inner(dag, node, 0).unwrap_or(SymOffset::Affine {
        base: node,
        scale: 1,
        addend: 0,
        tainted: false,
    })
}

fn parse_bv_literal_u32(expr: &str) -> Option<u32> {
    let t = expr.trim();
    if let Some(hex) = t.strip_prefix("#x") {
        let v = u64::from_str_radix(hex, 16).ok()?;
        return Some(v as u32);
    }
    if let Some(bin) = t.strip_prefix("#b") {
        let v = u64::from_str_radix(bin, 2).ok()?;
        return Some(v as u32);
    }
    None
}

fn parse_binary_sexpr(expr: &str) -> Option<(&str, &str, &str)> {
    let inner = expr.trim().strip_prefix('(')?.strip_suffix(')')?.trim();
    let mut parts = inner.split_whitespace();
    let op = parts.next()?;
    let lhs = parts.next()?;
    let rhs = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    Some((op, lhs, rhs))
}

fn analyze_affine_inner(dag: &SmtDag, node: NodeId, depth: usize) -> Option<SymOffset> {
    if depth > 12 {
        return Some(SymOffset::Opaque { node });
    }
    let dn = dag.node(node)?;
    match &dn.kind {
        DagNodeKind::ConstDecl => Some(SymOffset::Affine {
            base: node,
            scale: 1,
            addend: 0,
            tainted: false,
        }),
        DagNodeKind::FloatBits { .. } | DagNodeKind::Opaque { .. } | DagNodeKind::MathSite(_) => {
            Some(SymOffset::Opaque { node })
        }
        DagNodeKind::Def { expr } => {
            if let Some(c) = parse_bv_literal_u32(expr) {
                return Some(SymOffset::Const(c));
            }
            if let Some(alias_id) = dag.node_by_name(expr.trim()) {
                if alias_id != node {
                    return analyze_affine_inner(dag, alias_id, depth + 1);
                }
            }
            if let Some((op, lhs_s, rhs_s)) = parse_binary_sexpr(expr) {
                let lhs = parse_bv_literal_u32(lhs_s)
                    .map(SymOffset::Const)
                    .or_else(|| {
                        dag.node_by_name(lhs_s)
                            .and_then(|id| analyze_affine_inner(dag, id, depth + 1))
                    });
                let rhs = parse_bv_literal_u32(rhs_s)
                    .map(SymOffset::Const)
                    .or_else(|| {
                        dag.node_by_name(rhs_s)
                            .and_then(|id| analyze_affine_inner(dag, id, depth + 1))
                    });
                match (op, lhs, rhs) {
                    ("bvadd", Some(SymOffset::Const(a)), Some(SymOffset::Const(b))) => {
                        return Some(SymOffset::Const(a.wrapping_add(b)));
                    }
                    (
                        "bvadd",
                        Some(SymOffset::Affine {
                            base,
                            scale,
                            addend,
                            tainted,
                        }),
                        Some(SymOffset::Const(c)),
                    )
                    | (
                        "bvadd",
                        Some(SymOffset::Const(c)),
                        Some(SymOffset::Affine {
                            base,
                            scale,
                            addend,
                            tainted,
                        }),
                    ) => {
                        return Some(SymOffset::Affine {
                            base,
                            scale,
                            addend: addend.wrapping_add(c),
                            tainted,
                        });
                    }
                    ("bvsub", Some(SymOffset::Const(a)), Some(SymOffset::Const(b))) => {
                        return Some(SymOffset::Const(a.wrapping_sub(b)));
                    }
                    (
                        "bvsub",
                        Some(SymOffset::Affine {
                            base,
                            scale,
                            addend,
                            tainted,
                        }),
                        Some(SymOffset::Const(c)),
                    ) => {
                        return Some(SymOffset::Affine {
                            base,
                            scale,
                            addend: addend.wrapping_sub(c),
                            tainted,
                        });
                    }
                    ("bvmul", Some(SymOffset::Const(a)), Some(SymOffset::Const(b))) => {
                        return Some(SymOffset::Const(a.wrapping_mul(b)));
                    }
                    (
                        "bvmul",
                        Some(SymOffset::Affine {
                            base,
                            scale,
                            addend,
                            tainted,
                        }),
                        Some(SymOffset::Const(c)),
                    )
                    | (
                        "bvmul",
                        Some(SymOffset::Const(c)),
                        Some(SymOffset::Affine {
                            base,
                            scale,
                            addend,
                            tainted,
                        }),
                    ) => {
                        return Some(SymOffset::Affine {
                            base,
                            scale: scale.wrapping_mul(c),
                            addend: addend.wrapping_mul(c),
                            tainted,
                        });
                    }
                    ("bvshl", Some(SymOffset::Const(a)), Some(SymOffset::Const(sh))) => {
                        let v = if sh < 32 { a.wrapping_shl(sh) } else { 0 };
                        return Some(SymOffset::Const(v));
                    }
                    (
                        "bvshl",
                        Some(SymOffset::Affine {
                            base,
                            scale,
                            addend,
                            tainted,
                        }),
                        Some(SymOffset::Const(sh)),
                    ) if sh < 32 => {
                        let factor = 1u32 << sh;
                        return Some(SymOffset::Affine {
                            base,
                            scale: scale.wrapping_mul(factor),
                            addend: addend.wrapping_mul(factor),
                            tainted,
                        });
                    }
                    _ => {}
                }
            }
            Some(SymOffset::Affine {
                base: node,
                scale: 1,
                addend: 0,
                tainted: false,
            })
        }
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Sound modular spatial overlap classification in `Z_{2^32}`.
pub fn classify_spatial_relation(
    reg_a: &HeapRegionId,
    a: &SymByteRange,
    reg_b: &HeapRegionId,
    b: &SymByteRange,
) -> SpatialRelation {
    if reg_a != reg_b {
        // Separate descriptors can bind overlapping ranges of one host allocation.
        return if reg_a.is_external_buffer() && reg_b.is_external_buffer() {
            SpatialRelation::MayAlias
        } else {
            SpatialRelation::DifferentRegion
        };
    }
    let len_a = u64::from(a.byte_len);
    let len_b = u64::from(b.byte_len);
    const MOD32: u64 = 1u64 << 32;
    if len_a == 0 || len_b == 0 || len_a + len_b > MOD32 {
        return SpatialRelation::MayAlias;
    }

    match (&a.offset, &b.offset) {
        (SymOffset::Opaque { .. }, _) | (_, SymOffset::Opaque { .. }) => SpatialRelation::MayAlias,
        (SymOffset::Const(c1), SymOffset::Const(c2)) => {
            classify_same_base_mod32(*c1, a.byte_len, *c2, b.byte_len, true)
        }
        (
            SymOffset::Affine {
                base: b1,
                scale: s1,
                addend: d1,
                tainted: t1,
            },
            SymOffset::Affine {
                base: b2,
                scale: s2,
                addend: d2,
                tainted: t2,
            },
        ) => {
            if *t1 || *t2 {
                return SpatialRelation::MayAlias;
            }
            if *s1 == 0 && *s2 == 0 {
                return classify_same_base_mod32(*d1, a.byte_len, *d2, b.byte_len, true);
            }
            if b1 == b2 && s1 == s2 {
                // Same symbolic base and scale: `(base*s + d1)` vs `(base*s + d2)` mod 2^32.
                return classify_same_base_mod32(*d1, a.byte_len, *d2, b.byte_len, false);
            }
            // Different symbolic bases: check strided residue disjointness mod gcd(s1, s2, 2^32).
            let g = gcd_u64(gcd_u64(u64::from(*s1), u64::from(*s2)), MOD32);
            if g > 1 && len_a + len_b <= g {
                let r1 = u64::from(*d1) % g;
                let r2 = u64::from(*d2) % g;
                let delta = (r2 + g - r1) % g;
                if delta >= len_a && (g - delta) >= len_b {
                    return SpatialRelation::Disjoint;
                }
            }
            SpatialRelation::MayAlias
        }
        (
            SymOffset::Const(c1),
            SymOffset::Affine {
                scale: s2,
                addend: d2,
                tainted: t2,
                ..
            },
        ) => {
            if *t2 {
                return SpatialRelation::MayAlias;
            }
            if *s2 == 0 {
                return classify_same_base_mod32(*c1, a.byte_len, *d2, b.byte_len, true);
            }
            let g = gcd_u64(u64::from(*s2), MOD32);
            if g > 1 && len_a + len_b <= g {
                let r1 = u64::from(*c1) % g;
                let r2 = u64::from(*d2) % g;
                let delta = (r2 + g - r1) % g;
                if delta >= len_a && (g - delta) >= len_b {
                    return SpatialRelation::Disjoint;
                }
            }
            SpatialRelation::MayAlias
        }
        (
            SymOffset::Affine {
                scale: s1,
                addend: d1,
                tainted: t1,
                ..
            },
            SymOffset::Const(c2),
        ) => {
            if *t1 {
                return SpatialRelation::MayAlias;
            }
            if *s1 == 0 {
                return classify_same_base_mod32(*d1, a.byte_len, *c2, b.byte_len, true);
            }
            let g = gcd_u64(u64::from(*s1), MOD32);
            if g > 1 && len_a + len_b <= g {
                let r1 = u64::from(*d1) % g;
                let r2 = u64::from(*c2) % g;
                let delta = (r2 + g - r1) % g;
                if delta >= len_a && (g - delta) >= len_b {
                    return SpatialRelation::Disjoint;
                }
            }
            SpatialRelation::MayAlias
        }
    }
}

fn classify_same_base_mod32(
    d1: u32,
    len1_u32: u32,
    d2: u32,
    len2_u32: u32,
    concrete: bool,
) -> SpatialRelation {
    const MOD32: u64 = 1u64 << 32;
    let len1 = u64::from(len1_u32);
    let len2 = u64::from(len2_u32);
    let delta = u64::from(d2.wrapping_sub(d1));
    if delta == 0 && len1 == len2 {
        return SpatialRelation::ExactSame;
    }
    if delta >= len1 && (MOD32 - delta) >= len2 {
        return SpatialRelation::Disjoint;
    }
    // Intervals overlap in Z_{2^32}. Determine exact signed relative offset if non-wrapping.
    if concrete {
        let end1 = u64::from(d1) + len1;
        let end2 = u64::from(d2) + len2;
        if end1 <= MOD32 && end2 <= MOD32 {
            return SpatialRelation::DefinitePartialOverlap {
                rel_offset_b_minus_a: i64::from(d2) - i64::from(d1),
            };
        }
        return SpatialRelation::MayAlias;
    }
    // Same symbolic base: if delta < len1, b starts `delta` bytes after a;
    // if MOD32 - delta < len2, a starts `MOD32 - delta` bytes after b.
    if delta < len1 {
        SpatialRelation::DefinitePartialOverlap {
            rel_offset_b_minus_a: delta as i64,
        }
    } else if (MOD32 - delta) < len2 {
        SpatialRelation::DefinitePartialOverlap {
            rel_offset_b_minus_a: -((MOD32 - delta) as i64),
        }
    } else {
        SpatialRelation::MayAlias
    }
}

/// Single spatial memory access span `(region, byte_range)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessSpan {
    pub region: HeapRegionId,
    pub range: SymByteRange,
}

/// Full read/write effect footprint of a statement or operation.
#[derive(Debug, Clone, Default)]
pub struct EffectFootprint {
    pub reads: Vec<AccessSpan>,
    pub writes: Vec<AccessSpan>,
    pub has_barrier_or_opaque: bool,
}

impl EffectFootprint {
    pub fn write_only(region: HeapRegionId, range: SymByteRange) -> Self {
        Self {
            reads: Vec::new(),
            writes: vec![AccessSpan { region, range }],
            has_barrier_or_opaque: false,
        }
    }

    pub fn with_reads(mut self, reads: Vec<AccessSpan>) -> Self {
        self.reads.extend(reads);
        self
    }

    pub fn with_barrier_or_opaque(mut self, flag: bool) -> Self {
        self.has_barrier_or_opaque |= flag;
        self
    }
}

/// Transitive SSA / variable read-footprint tracker so `t = load(a); store(b, t)` carries
/// `R = {a}` and `W = {b}`, blocking unsound RAW commutation with `store(a, 1)`.
#[derive(Debug, Clone, Default)]
pub struct ValFootprintMap {
    map: BTreeMap<String, Vec<AccessSpan>>,
}

impl ValFootprintMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, key: impl Into<String>, spans: Vec<AccessSpan>) {
        if spans.is_empty() {
            self.map.remove(&key.into());
        } else {
            self.map.insert(key.into(), spans);
        }
    }

    pub fn get(&self, key: &str) -> &[AccessSpan] {
        self.map.get(key).map_or(&[], Vec::as_slice)
    }

    pub fn union_keys<'a>(&self, keys: impl IntoIterator<Item = &'a str>) -> Vec<AccessSpan> {
        let mut out = Vec::new();
        for k in keys {
            if let Some(spans) = self.map.get(k) {
                for s in spans {
                    if !out.iter().any(|existing: &AccessSpan| {
                        existing.region == s.region
                            && existing.range.offset == s.range.offset
                            && existing.range.addr_node == s.range.addr_node
                            && existing.range.byte_len == s.range.byte_len
                    }) {
                        out.push(s.clone());
                    }
                }
            }
        }
        out
    }

    pub fn clear(&mut self) {
        self.map.clear();
    }
}

/// Full read/write footprint independence check (never commutes solely because write addresses differ):
/// `E1` and `E2` commute iff provably `W1 ∩ (R2 ∪ W2) = ∅` AND `W2 ∩ (R1 ∪ W1) = ∅`
/// (excluding RAW, WAR, WAW, partial byte overlaps, and view aliases) and neither carries a barrier/opaque effect.
pub fn are_effects_independent(e1: &EffectFootprint, e2: &EffectFootprint) -> bool {
    if e1.has_barrier_or_opaque || e2.has_barrier_or_opaque {
        return false;
    }
    let spans_disjoint = |a: &AccessSpan, b: &AccessSpan| {
        classify_spatial_relation(&a.region, &a.range, &b.region, &b.range).is_provably_disjoint()
    };
    // W1 ∩ (R2 ∪ W2) = ∅
    for w1 in &e1.writes {
        for r2 in &e2.reads {
            if !spans_disjoint(w1, r2) {
                return false;
            }
        }
        for w2 in &e2.writes {
            if !spans_disjoint(w1, w2) {
                return false;
            }
        }
    }
    // W2 ∩ (R1 ∪ W1) = ∅ (W2 ∩ W1 already covered above, verify W2 ∩ R1)
    for w2 in &e2.writes {
        for r1 in &e1.reads {
            if !spans_disjoint(w2, r1) {
                return false;
            }
        }
    }
    true
}

/// Helper function static read/write footprint summary used by the Frame Rule:
/// `{P} f {Q} => {P * R} f {Q * R}`.
#[derive(Debug, Clone, Default)]
pub struct HelperFootprintSummary {
    /// Regions read by the helper (None byte range = whole-region dynamic footprint).
    pub reads: Vec<(HeapRegionId, Option<SymByteRange>)>,
    /// Regions written by the helper (None byte range = whole-region dynamic footprint).
    pub writes: Vec<(HeapRegionId, Option<SymByteRange>)>,
    /// Parameter indices declared `out` / `inout` / mutable pointer/reference.
    pub mutated_param_indices: BTreeSet<usize>,
    /// True if helper contains unmodeled/opaque/barrier/unknown-alias side effects.
    pub has_unknown_effect: bool,
}

impl HelperFootprintSummary {
    pub fn add_read(&mut self, region: HeapRegionId, range: Option<SymByteRange>) {
        self.reads.push((region, range));
    }

    pub fn add_write(&mut self, region: HeapRegionId, range: Option<SymByteRange>) {
        self.writes.push((region, range));
    }

    /// True iff `cell` is proven completely disjoint from every read/write span of the helper.
    pub fn cell_is_in_frame(&self, region: &HeapRegionId, range: &SymByteRange) -> bool {
        if self.has_unknown_effect {
            return false;
        }
        for (h_reg, h_range) in self.reads.iter().chain(self.writes.iter()) {
            if h_reg != region {
                if region.is_external_buffer() && h_reg.is_external_buffer() {
                    return false;
                }
                continue;
            }
            match h_range {
                None => return false,
                Some(hr) => {
                    if !classify_spatial_relation(region, range, h_reg, hr).is_provably_disjoint() {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Single separating heap spatial unit `(region @ [off, u64::from(off) + u64::from(len)) -> value)`.
#[derive(Debug, Clone)]
pub struct HeapCell {
    pub region: HeapRegionId,
    pub range: SymByteRange,
    pub value: NodeId,
    pub value_sort: SmtSort,
    pub reach: NodeId,
    pub effect: EffectFootprint,
    pub deps: Vec<NodeId>,
    pub seq: usize,
}

impl HeapCell {
    fn can_forward_as(&self, target: SmtSort) -> bool {
        self.value_sort == target
            && match target {
                SmtSort::Bv(w) | SmtSort::Fp(w) => {
                    u64::from(w) == u64::from(self.range.byte_len) * 8
                }
                SmtSort::Bool => true,
                SmtSort::Array { .. } => false,
            }
    }
}

/// Preserved frame `R` separated out across a helper call under the Frame Rule.
#[derive(Debug, Clone, Default)]
pub struct SepFrame {
    preserved_cells: BTreeMap<HeapRegionId, Vec<HeapCell>>,
}

impl SepFrame {
    pub fn preserved_count(&self) -> usize {
        self.preserved_cells.values().map(Vec::len).sum()
    }
}

/// Spatial probe point for Pass 4 equivalence checking across two symbolic heaps.
#[derive(Debug, Clone)]
pub struct SpatialProbePoint {
    pub region: HeapRegionId,
    pub label: String,
    pub range: SymByteRange,
    pub sort: SmtSort,
}

/// Unified Symbolic Separation Heap `H = *(res_i @ [off_i, off_i + len_i) -> v_i)`.
#[derive(Debug, Clone, Default)]
pub struct SepHeap {
    regions: BTreeMap<HeapRegionId, Vec<HeapCell>>,
    reads_by_value: BTreeMap<NodeId, Vec<AccessSpan>>,
    written_buffers: BTreeSet<HeapRegionId>,
    distinct_buffer_witness: bool,
    next_seq: usize,
    fence_seq: usize,
    pub stats: SepHeapReceiptStats,
}

fn is_literal_true(dag: &SmtDag, node: NodeId) -> bool {
    let Some(dn) = dag.node(node) else {
        return false;
    };
    if !dn.deps.is_empty() {
        return false;
    }
    matches!(&dn.kind, DagNodeKind::Def { expr } if expr.trim() == "true")
}

fn merge_deps(dst: &mut Vec<NodeId>, extra: &[NodeId]) {
    for &d in extra {
        if !dst.contains(&d) {
            dst.push(d);
        }
    }
}

/// Convert a scalar `NodeId` to a little-endian bitvector of width `byte_len * 8` portably across
/// Z3, Bitwuzla, and cvc5 (preserving `deps` for opaque taint).
pub fn value_to_bv_bits(
    dag: &mut SmtDag,
    value: NodeId,
    byte_len: u32,
    extra_deps: &[NodeId],
) -> NodeId {
    let Some(target_bits) = byte_len
        .checked_mul(8)
        .and_then(|n| u16::try_from(n).ok())
        .filter(|&n| n > 0)
    else {
        return dag.declare_opaque(
            "sep_width",
            SmtSort::Bv(8),
            "sep_heap.width",
            "unsupported bit width",
            vec![value],
        );
    };
    let Some(cur_sort) = dag.sort_of(value) else {
        return dag.declare_opaque(
            "sep_value",
            SmtSort::Bv(target_bits),
            "sep_heap.value",
            "missing value sort",
            vec![value],
        );
    };
    let mut deps = vec![value];
    merge_deps(&mut deps, extra_deps);
    match cur_sort {
        SmtSort::Bv(w) if w == target_bits => {
            if extra_deps.is_empty() {
                value
            } else {
                let n = dag.name(value).to_owned();
                dag.define("sep_bv", SmtSort::Bv(target_bits), n, deps)
            }
        }
        SmtSort::Bv(w) if w < target_bits => {
            let ext = target_bits - w;
            let expr = format!("((_ zero_extend {ext}) {})", dag.name(value));
            dag.define("sep_zext", SmtSort::Bv(target_bits), expr, deps)
        }
        SmtSort::Bv(w) if w > target_bits => {
            let expr = format!(
                "((_ extract {} 0) {})",
                target_bits.saturating_sub(1),
                dag.name(value)
            );
            dag.define("sep_trunc", SmtSort::Bv(target_bits), expr, deps)
        }
        SmtSort::Fp(w) if w == 16 || w == 32 || w == 64 => {
            let bv_name = dag.fresh_name("sep_fp_bits");
            let bvn = dag.declare_const_with_deps(bv_name, SmtSort::Bv(w), deps.clone());
            let (eb, sb) = match w {
                16 => (5, 11),
                32 => (8, 24),
                _ => (11, 53),
            };
            let eq = format!(
                "(= ((_ to_fp {eb} {sb}) {}) {})",
                dag.name(bvn),
                dag.name(value)
            );
            dag.extra_assertions.push(eq);
            if w == target_bits {
                bvn
            } else {
                value_to_bv_bits(dag, bvn, byte_len, extra_deps)
            }
        }
        SmtSort::Bool => {
            let one = dag.lit_bv(1, target_bits);
            let zero = dag.lit_bv(0, target_bits);
            let expr = format!(
                "(ite {} {} {})",
                dag.name(value),
                dag.name(one),
                dag.name(zero)
            );
            deps.push(one);
            deps.push(zero);
            dag.define("sep_b2bv", SmtSort::Bv(target_bits), expr, deps)
        }
        _ => dag.declare_opaque(
            "sep_unhandled_sort",
            SmtSort::Bv(target_bits),
            "sep_heap.value_to_bv_bits",
            "unsupported sort for spatial byte-slice conversion",
            deps,
        ),
    }
}

/// Convert a little-endian bitvector of width `byte_len * 8` to `target_sort` portably.
pub fn bv_bits_to_sort(
    dag: &mut SmtDag,
    bits: NodeId,
    target_sort: SmtSort,
    extra_deps: &[NodeId],
) -> NodeId {
    let Some(cur_sort) = dag.sort_of(bits) else {
        return dag.declare_opaque(
            "sep_bits",
            target_sort,
            "sep_heap.bits",
            "missing bit sort",
            vec![bits],
        );
    };
    let mut deps = vec![bits];
    merge_deps(&mut deps, extra_deps);
    if cur_sort == target_sort {
        if extra_deps.is_empty() {
            return bits;
        }
        let n = dag.name(bits).to_owned();
        return dag.define("sep_taint_keep", target_sort, n, deps);
    }
    match (cur_sort, target_sort) {
        (SmtSort::Bv(16), SmtSort::Fp(16)) => {
            let expr = format!("((_ to_fp 5 11) {})", dag.name(bits));
            dag.define("sep_bv2f16", SmtSort::Fp(16), expr, deps)
        }
        (SmtSort::Bv(32), SmtSort::Fp(32)) => {
            let expr = format!("((_ to_fp 8 24) {})", dag.name(bits));
            dag.define("sep_bv2f32", SmtSort::Fp(32), expr, deps)
        }
        (SmtSort::Bv(64), SmtSort::Fp(64)) => {
            let expr = format!("((_ to_fp 11 53) {})", dag.name(bits));
            dag.define("sep_bv2f64", SmtSort::Fp(64), expr, deps)
        }
        (SmtSort::Bv(w), SmtSort::Bv(tw)) if w > tw => {
            let expr = format!(
                "((_ extract {} 0) {})",
                tw.saturating_sub(1),
                dag.name(bits)
            );
            dag.define("sep_bv_trunc", SmtSort::Bv(tw), expr, deps)
        }
        (SmtSort::Bv(w), SmtSort::Bv(tw)) if w < tw => {
            let ext = tw - w;
            let expr = format!("((_ zero_extend {ext}) {})", dag.name(bits));
            dag.define("sep_bv_zext", SmtSort::Bv(tw), expr, deps)
        }
        (SmtSort::Bv(w), SmtSort::Bool) => {
            let zero = dag.lit_bv(0, w);
            deps.push(zero);
            let expr = format!("(distinct {} {})", dag.name(bits), dag.name(zero));
            dag.define("sep_bv2b", SmtSort::Bool, expr, deps)
        }
        (SmtSort::Fp(fw), SmtSort::Bv(tw)) => {
            let bv = value_to_bv_bits(dag, bits, u32::from(fw / 8), extra_deps);
            bv_bits_to_sort(dag, bv, SmtSort::Bv(tw), extra_deps)
        }
        _ => dag.declare_opaque(
            "sep_sort_conv",
            target_sort,
            "sep_heap.bv_bits_to_sort",
            "incompatible sort conversion in spatial heap",
            deps,
        ),
    }
}

/// Extract little-endian byte `byte_idx` (`0` = lowest byte) from a bitvector node.
fn extract_byte(dag: &mut SmtDag, bv: NodeId, byte_idx: u32, extra_deps: &[NodeId]) -> NodeId {
    let lo = byte_idx.saturating_mul(8);
    let hi = lo.saturating_add(7);
    let expr = format!("((_ extract {hi} {lo}) {})", dag.name(bv));
    let mut deps = vec![bv];
    merge_deps(&mut deps, extra_deps);
    dag.define("sep_byte", SmtSort::Bv(8), expr, deps)
}

/// Concatenate little-endian byte nodes `[b0, b1, ..., b_{k-1}]` into `Bv(8 * k)`
/// where `b0` occupies bits `[7:0]` and `b_{k-1}` occupies bits `[8k-1:8k-8]`.
fn concat_le_bytes(dag: &mut SmtDag, le_bytes: &[NodeId], extra_deps: &[NodeId]) -> NodeId {
    if le_bytes.is_empty() {
        return dag.lit_bv(0, 8);
    }
    if le_bytes.len() == 1 {
        let b0 = le_bytes[0];
        if extra_deps.is_empty() {
            return b0;
        }
        let mut deps = vec![b0];
        merge_deps(&mut deps, extra_deps);
        let name = dag.name(b0).to_owned();
        return dag.define("sep_b1", SmtSort::Bv(8), name, deps);
    }
    let mut acc = le_bytes[le_bytes.len() - 1];
    let mut acc_bits: u16 = 8;
    for &b in le_bytes[..le_bytes.len() - 1].iter().rev() {
        acc_bits = acc_bits.saturating_add(8);
        let expr = format!("(concat {} {})", dag.name(acc), dag.name(b));
        let mut deps = vec![acc, b];
        merge_deps(&mut deps, extra_deps);
        acc = dag.define("sep_cat", SmtSort::Bv(acc_bits), expr, deps);
    }
    acc
}

impl SepHeap {
    pub fn new() -> Self {
        Self {
            stats: SepHeapReceiptStats::enabled_empty(),
            ..Self::default()
        }
    }

    /// Memory effects on opposite sides of a fence cannot commute.
    pub(crate) fn note_buffer_write(&mut self, region: &HeapRegionId) {
        if region.is_external_buffer() && !self.written_buffers.contains(region) {
            self.written_buffers.insert(region.clone());
        }
    }

    pub(crate) fn for_distinct_buffer_witness() -> Self {
        Self {
            distinct_buffer_witness: true,
            ..Self::new()
        }
    }

    pub(crate) fn distinct_witness(&self) -> bool {
        self.distinct_buffer_witness
    }

    pub(crate) fn readonly_input_unchanged(&self, region: &HeapRegionId) -> bool {
        if self.distinct_buffer_witness {
            !self.written_buffers.contains(region)
        } else {
            !self.has_external_writes()
        }
    }

    pub(crate) fn has_external_writes(&self) -> bool {
        !self.written_buffers.is_empty()
    }

    pub(crate) fn may_read_another_binding(&self, region: &HeapRegionId) -> bool {
        !self.distinct_buffer_witness
            && region.is_external_buffer()
            && self.written_buffers.iter().any(|w| w != region)
    }

    pub(crate) fn binding_coverage(&self, other: &Self) -> Option<sv_smt::ObligationReceipt> {
        let mut keys = self.written_buffers.union(&other.written_buffers);
        keys.next()?;
        keys.next()?;
        Some(
            sv_smt::ObligationEvidence {
                pass_id: "pass4".into(),
                check_id: "pass4.sep.binding_alias".into(),
                solver: "sep_heap".into(),
                solver_version: env!("CARGO_PKG_VERSION").into(),
                execution_mode: "static_check".into(),
                logic: "N/A".into(),
                query_sha256: None,
                elapsed_ms: 0,
                counterexample: None,
                provenance: vec![],
                detail: Some(
                    "Multiple written buffer bindings lack a proven host allocation separation."
                        .into(),
                ),
            }
            .unknown(),
        )
    }

    pub(crate) fn forget_shared(&mut self, id: &str) {
        let region = HeapRegionId::Shared(id.to_owned());
        self.regions.remove(&region);
        self.reads_by_value.retain(|_, spans| {
            spans.retain(|span| span.region != region);
            !spans.is_empty()
        });
    }

    pub fn fence(&mut self) {
        self.fence_seq = self.next_seq;
    }

    pub fn regions(&self) -> impl Iterator<Item = &HeapRegionId> {
        self.regions.keys()
    }

    pub fn cells_in(&self, region: &HeapRegionId) -> &[HeapCell] {
        self.regions.get(region).map_or(&[], Vec::as_slice)
    }

    /// Record a write cell `(region @ range -> value)` guarded by `reach` and full `effect` footprint.
    ///
    /// Commutes spatially independent cells into canonical order ONLY when
    /// `are_effects_independent(&prev.effect, &new_effect)` holds (verifying `W1 ∩ (R2 ∪ W2) = ∅`
    /// and `W2 ∩ (R1 ∪ W1) = ∅`). Whenever RAW/WAR/WAW, partial overlap, or MayAlias exists,
    /// strict program order is preserved conservatively.
    #[allow(clippy::too_many_arguments)]
    pub fn write(
        &mut self,
        dag: &SmtDag,
        region: HeapRegionId,
        range: SymByteRange,
        value: NodeId,
        reach: NodeId,
        mut effect: EffectFootprint,
        extra_deps: Vec<NodeId>,
    ) {
        self.stats.enabled = true;
        self.stats.spatial_cells_tracked = self.stats.spatial_cells_tracked.saturating_add(1);
        // An invalid node stays in deps and fails the solver's opaque audit.
        self.note_buffer_write(&region);
        let value_sort = dag.sort_of(value).unwrap_or(SmtSort::Bv(8));
        if !effect
            .writes
            .iter()
            .any(|s| s.region == region && s.range == range)
        {
            effect.writes.push(AccessSpan {
                region: region.clone(),
                range: range.clone(),
            });
        }
        let mut deps = vec![value, reach];
        if let Some(addr) = range.addr_node {
            merge_deps(&mut deps, &[addr]);
        }
        merge_deps(&mut deps, &range.addr_deps);
        merge_deps(&mut deps, &extra_deps);
        // Reach predicates, address computations and returned helper values are reads too.
        // A forwarded literal can name several reads. Taking their union is conservative.
        let mut todo = deps.clone();
        let mut seen = BTreeSet::new();
        while let Some(id) = todo.pop() {
            if !seen.insert(id) {
                continue;
            }
            if let Some(spans) = self.reads_by_value.get(&id) {
                for span in spans {
                    if !effect.reads.contains(span) {
                        effect.reads.push(span.clone());
                    }
                }
            }
            if let Some(node) = dag.node(id) {
                effect.has_barrier_or_opaque |= matches!(node.kind, DagNodeKind::Opaque { .. });
                todo.extend(node.deps.iter().copied());
            } else {
                effect.has_barrier_or_opaque = true;
            }
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);

        let new_cell = HeapCell {
            region: region.clone(),
            range,
            value,
            value_sort,
            reach,
            effect,
            deps,
            seq,
        };

        let cells = self.regions.entry(region).or_default();
        let uncond_new = is_literal_true(dag, new_cell.reach);

        // Check if we can safely coalesce an unconditional exact overwrite on the latest matching cell
        // ONLY when no subsequent cell after it can conflict (we scan backwards from the tail).
        if uncond_new {
            let mut overwrite_idx = None;
            let mut blocked = false;
            for idx in (0..cells.len()).rev() {
                if cells[idx].seq < self.fence_seq {
                    break;
                }
                let rel = classify_spatial_relation(
                    &cells[idx].region,
                    &cells[idx].range,
                    &new_cell.region,
                    &new_cell.range,
                );
                match rel {
                    SpatialRelation::ExactSame => {
                        overwrite_idx = Some(idx);
                        break;
                    }
                    SpatialRelation::DifferentRegion | SpatialRelation::Disjoint => {
                        if !are_effects_independent(&cells[idx].effect, &new_cell.effect) {
                            blocked = true;
                            break;
                        }
                    }
                    SpatialRelation::DefinitePartialOverlap { .. } | SpatialRelation::MayAlias => {
                        blocked = true;
                        break;
                    }
                }
            }
            if !blocked {
                if let Some(idx) = overwrite_idx {
                    // Preserve transitive opaque deps from overwritten cell so opaque taint is never dropped.
                    let mut replacement = new_cell;
                    merge_deps(&mut replacement.deps, &cells[idx].deps);
                    replacement
                        .effect
                        .reads
                        .extend_from_slice(&cells[idx].effect.reads);
                    replacement.effect.has_barrier_or_opaque |=
                        cells[idx].effect.has_barrier_or_opaque;
                    cells[idx] = replacement;
                    return;
                }
            }
        }

        // Canonical spatial insertion: bubble `new_cell` left ONLY past trailing cells that are
        // strictly effect-independent AND have a larger canonical concrete offset.
        cells.push(new_cell);
        let mut pos = cells.len() - 1;
        while pos > 0 {
            let independent = cells[pos - 1].seq >= self.fence_seq
                && are_effects_independent(&cells[pos - 1].effect, &cells[pos].effect);
            if !independent {
                self.stats.dependent_effects_preserved =
                    self.stats.dependent_effects_preserved.saturating_add(1);
                let rel = classify_spatial_relation(
                    &cells[pos - 1].region,
                    &cells[pos - 1].range,
                    &cells[pos].region,
                    &cells[pos].range,
                );
                if matches!(rel, SpatialRelation::MayAlias) {
                    self.stats.may_alias_fallbacks =
                        self.stats.may_alias_fallbacks.saturating_add(1);
                }
                break;
            }
            let should_swap = match (&cells[pos - 1].range.offset, &cells[pos].range.offset) {
                (SymOffset::Const(a), SymOffset::Const(b)) => b < a,
                (
                    SymOffset::Affine {
                        base: ba,
                        scale: sa,
                        addend: oa,
                        tainted: false,
                    },
                    SymOffset::Affine {
                        base: bb,
                        scale: sb,
                        addend: ob,
                        tainted: false,
                    },
                ) => ba == bb && sa == sb && ob < oa,
                _ => false,
            };
            if should_swap {
                cells.swap(pos - 1, pos);
                self.stats.disjoint_commutations =
                    self.stats.disjoint_commutations.saturating_add(1);
                pos -= 1;
            } else {
                break;
            }
        }
    }

    /// Resolve a read of `(region @ range)` under `reach` returning a node of `target_sort`.
    ///
    /// - Skips `Disjoint` cells (`disjoint_load_bypasses += 1`, zero redundant `ite` nodes).
    /// - Forwards `ExactSame` unconditional cells directly (`exact_store_forwards += 1`), preserving
    ///   all address/reach/cell `deps` (opaque taint redline).
    /// - Reconstructs exact byte slices for `DefinitePartialOverlap` (`byte_slice_reconstructions += 1`).
    /// - Emits conservative symbolic guarded muxes for `MayAlias` (`may_alias_fallbacks += 1`).
    pub fn read(
        &mut self,
        dag: &mut SmtDag,
        region: &HeapRegionId,
        range: &SymByteRange,
        reach: NodeId,
        target_sort: SmtSort,
        initial_mem_name: &str,
    ) -> NodeId {
        if self.may_read_another_binding(region) {
            let mut deps = range.addr_deps.clone();
            deps.extend([reach, range.materialize_addr(dag)]);
            return dag.declare_opaque(
                "sep_binding_alias",
                target_sort,
                "buffer binding alias",
                "a prior write through another binding may overlap this read",
                deps,
            );
        }
        let value = self.read_value(dag, region, range, reach, target_sort, initial_mem_name);
        let spans = self.reads_by_value.entry(value).or_default();
        if !spans
            .iter()
            .any(|s| &s.region == region && &s.range == range)
        {
            spans.push(AccessSpan {
                region: region.clone(),
                range: range.clone(),
            });
        }
        value
    }

    // Final probes observe the distinct-backing execution after the trace. A proof
    // additionally requires binding_coverage. In-shader loads always use read().
    pub(crate) fn read_value(
        &mut self,
        dag: &mut SmtDag,
        region: &HeapRegionId,
        range: &SymByteRange,
        reach: NodeId,
        target_sort: SmtSort,
        initial_mem_name: &str,
    ) -> NodeId {
        self.stats.enabled = true;
        let mut load_deps = range.addr_deps.clone();
        merge_deps(&mut load_deps, &[reach]);

        let cells = self.regions.get(region).map_or(&[][..], Vec::as_slice);
        if !(1..=16).contains(&range.byte_len)
            || cells.iter().any(|cell| {
                !(1..=16).contains(&cell.range.byte_len)
                    && !classify_spatial_relation(&cell.region, &cell.range, region, range)
                        .is_provably_disjoint()
            })
        {
            return dag.declare_opaque(
                "sep_width",
                target_sort,
                "sep_heap.width",
                "unsupported overlapping cell or load width",
                load_deps,
            );
        }
        if cells.is_empty() {
            return Self::read_initial(dag, initial_mem_name, range, target_sort, &load_deps);
        }

        // Fast path: check if an unconditional ExactSame cell is reachable from the tail
        // crossing only provably Disjoint cells.
        let mut bypassed = 0u64;
        let mut saw_partial_or_alias = false;
        for cell in cells.iter().rev() {
            let rel = classify_spatial_relation(&cell.region, &cell.range, region, range);
            match rel {
                SpatialRelation::DifferentRegion | SpatialRelation::Disjoint => {
                    bypassed += 1;
                }
                SpatialRelation::ExactSame => {
                    if is_literal_true(dag, cell.reach) || cell.reach == reach {
                        self.stats.disjoint_load_bypasses =
                            self.stats.disjoint_load_bypasses.saturating_add(bypassed);
                        self.stats.exact_store_forwards =
                            self.stats.exact_store_forwards.saturating_add(1);
                        let mut deps = cell.deps.clone();
                        merge_deps(&mut deps, &load_deps);
                        return if cell.can_forward_as(target_sort) {
                            if !deps.iter().any(|&d| node_is_opaque_tainted(dag, d)) {
                                cell.value
                            } else {
                                let val_name = dag.name(cell.value).to_owned();
                                dag.define("sep_fwd", target_sort, val_name, deps)
                            }
                        } else {
                            let bits =
                                value_to_bv_bits(dag, cell.value, cell.range.byte_len, &deps);
                            bv_bits_to_sort(dag, bits, target_sort, &deps)
                        };
                    }
                    saw_partial_or_alias = true;
                    break;
                }
                SpatialRelation::DefinitePartialOverlap { .. } | SpatialRelation::MayAlias => {
                    saw_partial_or_alias = true;
                    break;
                }
            }
        }

        if !saw_partial_or_alias {
            // Every cell in the region was provably disjoint from `range`!
            self.stats.disjoint_load_bypasses =
                self.stats.disjoint_load_bypasses.saturating_add(bypassed);
            return Self::read_initial(dag, initial_mem_name, range, target_sort, &load_deps);
        }

        // Check whether any non-disjoint cell requires byte-level slicing (partial overlap or differing byte_len).
        let needs_byte_level = cells.iter().any(|cell| {
            let rel = classify_spatial_relation(&cell.region, &cell.range, region, range);
            match rel {
                SpatialRelation::DifferentRegion | SpatialRelation::Disjoint => false,
                SpatialRelation::DefinitePartialOverlap { .. } => true,
                SpatialRelation::MayAlias => {
                    cell.range.byte_len != range.byte_len
                        || !cell.range.aligned_to(range.byte_len)
                        || !range.aligned_to(range.byte_len)
                }
                SpatialRelation::ExactSame => false,
            }
        });

        if !needs_byte_level {
            // Uniform-width guarded resolution (only over non-disjoint cells).
            let mut acc = Self::read_initial(dag, initial_mem_name, range, target_sort, &load_deps);
            for cell in cells {
                let rel = classify_spatial_relation(&cell.region, &cell.range, region, range);
                match rel {
                    SpatialRelation::DifferentRegion | SpatialRelation::Disjoint => {
                        self.stats.disjoint_load_bypasses =
                            self.stats.disjoint_load_bypasses.saturating_add(1);
                    }
                    SpatialRelation::ExactSame => {
                        let mut deps = cell.deps.clone();
                        merge_deps(&mut deps, &load_deps);
                        let cell_val = if cell.can_forward_as(target_sort) {
                            cell.value
                        } else {
                            let bits =
                                value_to_bv_bits(dag, cell.value, cell.range.byte_len, &deps);
                            bv_bits_to_sort(dag, bits, target_sort, &deps)
                        };
                        if is_literal_true(dag, cell.reach) || cell.reach == reach {
                            self.stats.exact_store_forwards =
                                self.stats.exact_store_forwards.saturating_add(1);
                            if !deps.iter().any(|&d| node_is_opaque_tainted(dag, d)) {
                                acc = cell_val;
                            } else {
                                let n = dag.name(cell_val).to_owned();
                                acc = dag.define("sep_fwd", target_sort, n, deps);
                            }
                        } else {
                            let expr = format!(
                                "(ite {} {} {})",
                                dag.name(cell.reach),
                                dag.name(cell_val),
                                dag.name(acc)
                            );
                            deps.push(cell_val);
                            deps.push(acc);
                            acc = dag.define("sep_cond_fwd", target_sort, expr, deps);
                        }
                    }
                    SpatialRelation::MayAlias => {
                        self.stats.may_alias_fallbacks =
                            self.stats.may_alias_fallbacks.saturating_add(1);
                        let mut deps = cell.deps.clone();
                        merge_deps(&mut deps, &load_deps);
                        let cell_val = if cell.can_forward_as(target_sort) {
                            cell.value
                        } else {
                            let bits =
                                value_to_bv_bits(dag, cell.value, cell.range.byte_len, &deps);
                            bv_bits_to_sort(dag, bits, target_sort, &deps)
                        };
                        let load_addr = range.materialize_addr(dag);
                        let cell_addr = cell.range.materialize_addr(dag);
                        let cond_expr = format!(
                            "(and {} (= {} {}))",
                            dag.name(cell.reach),
                            dag.name(load_addr),
                            dag.name(cell_addr)
                        );
                        let cond = dag.define(
                            "sep_alias_eq",
                            SmtSort::Bool,
                            cond_expr,
                            vec![cell.reach, load_addr, cell_addr],
                        );
                        let ite_expr = format!(
                            "(ite {} {} {})",
                            dag.name(cond),
                            dag.name(cell_val),
                            dag.name(acc)
                        );
                        deps.push(cond);
                        deps.push(cell_val);
                        deps.push(acc);
                        acc = dag.define("sep_alias_sel", target_sort, ite_expr, deps);
                    }
                    SpatialRelation::DefinitePartialOverlap { .. } => {}
                }
            }
            return acc;
        }

        // Exact byte-level spatial reconstruction (handles 64-bit/vec2 [0..8) vs 32-bit [4..8),
        // multi-view aliasing, and mixed-width symbolic byte overlaps).
        self.stats.byte_slice_reconstructions =
            self.stats.byte_slice_reconstructions.saturating_add(1);
        let nbytes = range.byte_len;
        if nbytes == 0 || nbytes > 16 {
            return dag.declare_opaque(
                "sep_wide_slice",
                target_sort,
                "sep_heap.byte_slice",
                "byte-slice width outside supported [1..16] range",
                load_deps,
            );
        }

        // Initialize every target byte from the region's aligned 32-bit initial word memory so
        // partial byte-slice reads and aligned 32-bit word reads share identical initial contents!
        let mut le_bytes = Vec::with_capacity(nbytes as usize);
        for k in 0..nbytes {
            let (byte_addr, fixed) = Self::offset_plus_const(dag, range, k);
            let init_b = Self::read_initial_byte_from_word32(
                dag,
                initial_mem_name,
                byte_addr,
                fixed,
                &load_deps,
            );
            le_bytes.push(init_b);
        }

        for cell in cells {
            let rel = classify_spatial_relation(&cell.region, &cell.range, region, range);
            match rel {
                SpatialRelation::DifferentRegion | SpatialRelation::Disjoint => {
                    self.stats.disjoint_load_bypasses =
                        self.stats.disjoint_load_bypasses.saturating_add(1);
                    continue;
                }
                SpatialRelation::ExactSame => {
                    let mut deps = cell.deps.clone();
                    merge_deps(&mut deps, &load_deps);
                    let cell_bv = value_to_bv_bits(dag, cell.value, cell.range.byte_len, &deps);
                    let uncond = is_literal_true(dag, cell.reach);
                    for (k, cur_byte) in le_bytes.iter_mut().enumerate() {
                        let cb = extract_byte(dag, cell_bv, k as u32, &deps);
                        if uncond {
                            *cur_byte = cb;
                        } else {
                            let expr = format!(
                                "(ite {} {} {})",
                                dag.name(cell.reach),
                                dag.name(cb),
                                dag.name(*cur_byte)
                            );
                            let mut bdeps = vec![cell.reach, cb, *cur_byte];
                            merge_deps(&mut bdeps, &deps);
                            *cur_byte = dag.define("sep_bsel", SmtSort::Bv(8), expr, bdeps);
                        }
                    }
                }
                SpatialRelation::DefinitePartialOverlap {
                    rel_offset_b_minus_a,
                } => {
                    // `rel_offset_b_minus_a` = `range.offset - cell.range.offset`.
                    // So byte `k` of `range` corresponds to byte `j = k + rel_offset_b_minus_a` of `cell`.
                    let mut deps = cell.deps.clone();
                    merge_deps(&mut deps, &load_deps);
                    let cell_bv = value_to_bv_bits(dag, cell.value, cell.range.byte_len, &deps);
                    let uncond = is_literal_true(dag, cell.reach);
                    for (k, cur_byte) in le_bytes.iter_mut().enumerate() {
                        let j = (k as i64) + rel_offset_b_minus_a;
                        if j >= 0 && j < i64::from(cell.range.byte_len) {
                            let cb = extract_byte(dag, cell_bv, j as u32, &deps);
                            if uncond {
                                *cur_byte = cb;
                            } else {
                                let expr = format!(
                                    "(ite {} {} {})",
                                    dag.name(cell.reach),
                                    dag.name(cb),
                                    dag.name(*cur_byte)
                                );
                                let mut bdeps = vec![cell.reach, cb, *cur_byte];
                                merge_deps(&mut bdeps, &deps);
                                *cur_byte = dag.define("sep_psel", SmtSort::Bv(8), expr, bdeps);
                            }
                        }
                    }
                }
                SpatialRelation::MayAlias => {
                    self.stats.may_alias_fallbacks =
                        self.stats.may_alias_fallbacks.saturating_add(1);
                    if cell.range.byte_len == 0 || cell.range.byte_len > 16 {
                        return dag.declare_opaque(
                            "sep_may_alias_wide",
                            target_sort,
                            "sep_heap.may_alias",
                            "symbolic overlapping cell exceeds 16-byte mux bound",
                            load_deps,
                        );
                    }
                    let mut deps = cell.deps.clone();
                    merge_deps(&mut deps, &load_deps);
                    let cell_bv = value_to_bv_bits(dag, cell.value, cell.range.byte_len, &deps);
                    let cell_bytes: Vec<NodeId> = (0..cell.range.byte_len)
                        .map(|m| extract_byte(dag, cell_bv, m, &deps))
                        .collect();
                    for (k, cur_byte) in le_bytes.iter_mut().enumerate() {
                        let (load_bk_addr, _) = Self::offset_plus_const(dag, range, k as u32);
                        for (m, &cb) in cell_bytes.iter().enumerate() {
                            let (store_bm_addr, _) =
                                Self::offset_plus_const(dag, &cell.range, m as u32);
                            let cond_expr = format!(
                                "(and {} (= {} {}))",
                                dag.name(cell.reach),
                                dag.name(load_bk_addr),
                                dag.name(store_bm_addr)
                            );
                            let cond = dag.define(
                                "sep_bmatch",
                                SmtSort::Bool,
                                cond_expr,
                                vec![cell.reach, load_bk_addr, store_bm_addr],
                            );
                            let ite_expr = format!(
                                "(ite {} {} {})",
                                dag.name(cond),
                                dag.name(cb),
                                dag.name(*cur_byte)
                            );
                            let mut bdeps = vec![cond, cb, *cur_byte];
                            merge_deps(&mut bdeps, &deps);
                            *cur_byte = dag.define("sep_bmx", SmtSort::Bv(8), ite_expr, bdeps);
                        }
                    }
                }
            }
        }

        let full_bv = concat_le_bytes(dag, &le_bytes, &load_deps);
        bv_bits_to_sort(dag, full_bv, target_sort, &load_deps)
    }

    fn offset_plus_const(
        dag: &mut SmtDag,
        range: &SymByteRange,
        delta: u32,
    ) -> (NodeId, Option<i64>) {
        if let SymOffset::Const(c) = range.offset {
            let shifted = c.wrapping_add(delta);
            let node = if delta == 0 {
                range.materialize_addr(dag)
            } else {
                dag.lit_bv(u64::from(shifted), 32)
            };
            return (node, Some(i64::from(shifted)));
        }
        let base_addr = range.materialize_addr(dag);
        if delta == 0 {
            return (base_addr, None);
        }
        let d_lit = dag.lit_bv(u64::from(delta), 32);
        let expr = format!("(bvadd {} {})", dag.name(base_addr), dag.name(d_lit));
        let mut deps = range.addr_deps.clone();
        if !deps.contains(&base_addr) {
            deps.push(base_addr);
        }
        deps.push(d_lit);
        let node = dag.define("sep_baddr", SmtSort::Bv(32), expr, deps);
        (node, None)
    }

    fn read_initial_byte_from_word32(
        dag: &mut SmtDag,
        initial_mem_name: &str,
        byte_addr: NodeId,
        fixed: Option<i64>,
        load_deps: &[NodeId],
    ) -> NodeId {
        if let Some(off) = fixed {
            let off_u = off as u32;
            let aligned = off_u & !3u32;
            let lane = off_u & 3u32;
            let aligned_node = dag.lit_bv(u64::from(aligned), 32);
            let sym_name = format!("{initial_mem_name}_off{aligned}");
            let word = dag.initial_memory_read(
                initial_mem_name,
                &sym_name,
                aligned_node,
                Some(i64::from(aligned)),
                SmtSort::Bv(32),
            );
            return extract_byte(dag, word, lane, load_deps);
        }
        let mask = dag.lit_bv(0xffff_fffc, 32);
        let aligned_expr = format!("(bvand {} {})", dag.name(byte_addr), dag.name(mask));
        let mut adeps = vec![byte_addr, mask];
        merge_deps(&mut adeps, load_deps);
        let aligned_addr = dag.define("sep_walign", SmtSort::Bv(32), aligned_expr, adeps);
        let word = dag.initial_memory_read(
            initial_mem_name,
            &format!("{initial_mem_name}_dyn"),
            aligned_addr,
            None,
            SmtSort::Bv(32),
        );
        let b0 = extract_byte(dag, word, 0, load_deps);
        let b1 = extract_byte(dag, word, 1, load_deps);
        let b2 = extract_byte(dag, word, 2, load_deps);
        let b3 = extract_byte(dag, word, 3, load_deps);
        let lane_expr = format!("((_ extract 1 0) {})", dag.name(byte_addr));
        let lane = dag.define("sep_wlane", SmtSort::Bv(2), lane_expr, vec![byte_addr]);
        let l0 = dag.lit_bv(0, 2);
        let l1 = dag.lit_bv(1, 2);
        let l2 = dag.lit_bv(2, 2);
        let sel_expr = format!(
            "(ite (= {l} {k0}) {b0} (ite (= {l} {k1}) {b1} (ite (= {l} {k2}) {b2} {b3})))",
            l = dag.name(lane),
            k0 = dag.name(l0),
            k1 = dag.name(l1),
            k2 = dag.name(l2),
            b0 = dag.name(b0),
            b1 = dag.name(b1),
            b2 = dag.name(b2),
            b3 = dag.name(b3),
        );
        let mut sdeps = vec![lane, l0, l1, l2, b0, b1, b2, b3];
        merge_deps(&mut sdeps, load_deps);
        dag.define("sep_wbyte", SmtSort::Bv(8), sel_expr, sdeps)
    }

    fn read_initial(
        dag: &mut SmtDag,
        initial_mem_name: &str,
        range: &SymByteRange,
        target_sort: SmtSort,
        load_deps: &[NodeId],
    ) -> NodeId {
        // All views share aligned little-endian BV32 words, including unaligned loads.
        if range.byte_len != 4 || !range.aligned_to(4) {
            if !(1..=16).contains(&range.byte_len) {
                return dag.declare_opaque(
                    "sep_init_width",
                    target_sort,
                    "sep_heap.initial",
                    "unsupported byte width",
                    load_deps.to_vec(),
                );
            }
            let mut bytes = Vec::with_capacity(range.byte_len as usize);
            for k in 0..range.byte_len {
                let (addr, fixed) = Self::offset_plus_const(dag, range, k);
                bytes.push(Self::read_initial_byte_from_word32(
                    dag,
                    initial_mem_name,
                    addr,
                    fixed,
                    load_deps,
                ));
            }
            let bits = concat_le_bytes(dag, &bytes, load_deps);
            return bv_bits_to_sort(dag, bits, target_sort, load_deps);
        }
        let fixed = match range.offset {
            SymOffset::Const(c) => Some(i64::from(c)),
            _ => None,
        };
        let sym_name = match fixed {
            Some(c) => format!("{initial_mem_name}_off{c}"),
            None => format!("{initial_mem_name}_dyn"),
        };
        let addr_node = range.materialize_addr(dag);
        let init = dag.initial_memory_read(
            initial_mem_name,
            &sym_name,
            addr_node,
            fixed,
            SmtSort::Bv(32),
        );
        if target_sort != SmtSort::Bv(32) {
            return bv_bits_to_sort(dag, init, target_sort, load_deps);
        }
        if load_deps.is_empty() {
            init
        } else {
            let mut deps = vec![init];
            merge_deps(&mut deps, load_deps);
            let n = dag.name(init).to_owned();
            dag.define("sep_init", target_sort, n, deps)
        }
    }

    /// Helper Call Frame Rule (`{P} f {Q} => {P * R} f {Q * R}`):
    ///
    /// Separates active heap cells into:
    /// - `frame_R`: cells proven completely disjoint from every read & write span in `summary`
    ///   (passed through untouched across the helper call).
    /// - `footprint_P`: cells that may be read or modified by `f` (evicted from `R` and left
    ///   active in `self` during helper execution).
    pub fn split_frame_for_helper(&mut self, summary: &HelperFootprintSummary) -> SepFrame {
        self.stats.enabled = true;
        self.stats.helper_calls_analyzed = self.stats.helper_calls_analyzed.saturating_add(1);
        let mut preserved_cells = BTreeMap::new();
        for (reg, cells) in std::mem::take(&mut self.regions) {
            let (moved_to_r, kept_in_p): (Vec<_>, Vec<_>) = cells
                .into_iter()
                .partition(|cell| summary.cell_is_in_frame(&cell.region, &cell.range));
            self.stats.frame_cells_preserved = self
                .stats
                .frame_cells_preserved
                .saturating_add(moved_to_r.len() as u64);
            self.stats.frame_cells_evicted = self
                .stats
                .frame_cells_evicted
                .saturating_add(kept_in_p.len() as u64);
            if !kept_in_p.is_empty() {
                self.regions.insert(reg.clone(), kept_in_p);
            }
            if !moved_to_r.is_empty() {
                preserved_cells.insert(reg, moved_to_r);
            }
        }
        SepFrame { preserved_cells }
    }

    /// Re-attach preserved frame `R` after helper execution (`P' * R`).
    pub fn recombine_frame(&mut self, frame: SepFrame) {
        for (reg, mut r_cells) in frame.preserved_cells {
            let entry = self.regions.entry(reg).or_default();
            // Frame cells are proven disjoint from all cells written during the helper call;
            // keep deterministic sequence ordering.
            entry.append(&mut r_cells);
            entry.sort_by_key(|c| c.seq);
        }
    }

    /// Build canonical spatial probe points covering every written byte interval across two heaps
    /// (`old_heap` vs `new_heap`).
    ///
    /// - When all writes in a region have concrete non-overlapping or overlapping concrete offsets,
    ///   emits minimal 4-byte (or exact cell width) probes covering every modified byte interval,
    ///   so `[0..8)` vs `[4..8)` overlap is probed at both `[0..4)` and `[4..8)`!
    /// - When writes share an affine offset (e.g. `8*i + 0` vs `8*i + 4`), probes each distinct
    ///   `(base, scale, addend, len)` interval.
    /// - When any region contains `MayAlias`/dynamic writes that cannot be covered solely by
    ///   concrete/exact-affine probes, adds a universal symbolic probe `sep_probe_<region>` so
    ///   any aliasing mismatch (e.g. `buf[i]=1; x=buf[j]` vs `x=buf[j]; buf[i]=1`) is caught!
    pub fn build_equivalence_probes(
        dag: &mut SmtDag,
        old_heap: &SepHeap,
        new_heap: &SepHeap,
        include_regions: impl Fn(&HeapRegionId) -> bool,
    ) -> Vec<SpatialProbePoint> {
        let mut all_regions = BTreeSet::new();
        for r in old_heap.regions().chain(new_heap.regions()) {
            if include_regions(r) {
                all_regions.insert(r.clone());
            }
        }
        let mut probes = Vec::new();
        for region in all_regions {
            let mut combined: Vec<&HeapCell> = Vec::new();
            combined.extend(old_heap.cells_in(&region));
            combined.extend(new_heap.cells_in(&region));
            if combined.is_empty() {
                continue;
            }
            let mut has_dynamic_or_alias = false;
            let mut has_partial_concrete = false;
            let mut concrete_cells: Vec<(u32, u32, SmtSort)> = Vec::new();
            let mut seen_affine: Vec<(SymByteRange, SmtSort)> = Vec::new();

            for cell in &combined {
                if !(1..=16).contains(&cell.range.byte_len) {
                    has_dynamic_or_alias = true;
                    continue;
                }
                match &cell.range.offset {
                    SymOffset::Const(off) => {
                        concrete_cells.push((*off, cell.range.byte_len, cell.value_sort));
                    }
                    SymOffset::Affine { tainted: false, .. } => {
                        let dup = seen_affine.iter().any(|(existing, _)| {
                            matches!(
                                classify_spatial_relation(&region, existing, &region, &cell.range),
                                SpatialRelation::ExactSame
                            )
                        });
                        if !dup {
                            seen_affine.push((cell.range.clone(), cell.value_sort));
                        }
                    }
                    _ => {
                        has_dynamic_or_alias = true;
                    }
                }
            }

            // Detect partial overlaps among concrete cells (e.g. [0..8) and [4..8))
            for i in 0..concrete_cells.len() {
                for j in (i + 1)..concrete_cells.len() {
                    let (o1, l1, _) = concrete_cells[i];
                    let (o2, l2, _) = concrete_cells[j];
                    let rel = classify_same_base_mod32(o1, l1, o2, l2, true);
                    if matches!(rel, SpatialRelation::DefinitePartialOverlap { .. }) {
                        has_partial_concrete = true;
                    }
                }
            }

            if has_partial_concrete {
                // Decompose all covered concrete byte ranges into canonical 4-byte aligned slots
                // (or 1-byte slices if unaligned) so every overlapping byte is probed bit-exactly.
                let mut byte_set = BTreeSet::new();
                for &(off, len, _) in &concrete_cells {
                    for k in 0..len {
                        byte_set.insert(off.wrapping_add(k));
                    }
                }
                let iter_bytes: Vec<u32> = byte_set.into_iter().collect();
                let mut idx = 0usize;
                while idx < iter_bytes.len() {
                    let start = iter_bytes[idx];
                    let mut span = 1u32;
                    while span < 4
                        && idx + (span as usize) < iter_bytes.len()
                        && iter_bytes[idx + (span as usize)] == start.wrapping_add(span)
                        && start.is_multiple_of(4)
                    {
                        span += 1;
                    }
                    let range = SymByteRange::from_const_bytes(dag, start, span);
                    probes.push(SpatialProbePoint {
                        region: region.clone(),
                        label: format!(
                            "{}@b{start}..{}",
                            region.stable_key(),
                            u64::from(start) + u64::from(span)
                        ),
                        range,
                        sort: SmtSort::Bv((span * 8) as u16),
                    });
                    idx += span as usize;
                }
            } else {
                // Deduplicate identical concrete `(off, len)` cells cleanly while preserving sort!
                let mut dedup: BTreeMap<(u32, u32), SmtSort> = BTreeMap::new();
                for (off, len, sort) in concrete_cells {
                    dedup
                        .entry((off, len))
                        .and_modify(|existing| {
                            if *existing != sort {
                                *existing = SmtSort::Bv((len * 8) as u16);
                            }
                        })
                        .or_insert(sort);
                }
                for ((off, len), sort) in dedup {
                    let range = SymByteRange::from_const_bytes(dag, off, len);
                    probes.push(SpatialProbePoint {
                        region: region.clone(),
                        label: format!(
                            "{}@b{off}..{}",
                            region.stable_key(),
                            u64::from(off) + u64::from(len)
                        ),
                        range,
                        sort,
                    });
                }
            }

            // Probe each distinct non-tainted affine write offset
            for (k, (aff_range, sort)) in seen_affine.iter().enumerate() {
                // Check if any two affine cells might alias each other (different bases)
                for (m, (other_range, _)) in seen_affine.iter().enumerate() {
                    if k < m
                        && !classify_spatial_relation(&region, aff_range, &region, other_range)
                            .is_provably_disjoint()
                    {
                        has_dynamic_or_alias = true;
                    }
                }
                probes.push(SpatialProbePoint {
                    region: region.clone(),
                    label: format!("{}@aff{k}", region.stable_key()),
                    range: aff_range.clone(),
                    sort: *sort,
                });
            }

            if has_dynamic_or_alias {
                let san: String = region
                    .stable_key()
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                let name = dag.fresh_name(&format!("sep_probe_{san}"));
                let probe_addr = dag.declare_const(name, SmtSort::Bv(32));
                let max_len = combined
                    .iter()
                    .map(|c| c.range.byte_len)
                    .min()
                    .unwrap_or(4)
                    .clamp(1, 4);
                let uniform_fp = combined.first().and_then(|first| {
                    let SmtSort::Fp(w) = first.value_sort else {
                        return None;
                    };
                    if u32::from(w / 8) != max_len {
                        return None;
                    }
                    combined
                        .iter()
                        .all(|c| c.value_sort == SmtSort::Fp(w) && c.range.byte_len == max_len)
                        .then_some(SmtSort::Fp(w))
                });
                let range = SymByteRange {
                    offset: SymOffset::Affine {
                        base: probe_addr,
                        scale: 1,
                        addend: 0,
                        tainted: false,
                    },
                    byte_len: max_len,
                    addr_node: Some(probe_addr),
                    addr_deps: vec![probe_addr],
                };
                probes.push(SpatialProbePoint {
                    region: region.clone(),
                    label: format!("{}@sym_probe", region.stable_key()),
                    range,
                    sort: uniform_fp.unwrap_or(SmtSort::Bv((max_len * 8) as u16)),
                });
            }
        }
        probes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modular_spatial_disjointness_and_partial_overlap() {
        let mut dag = SmtDag::new();
        let reg = HeapRegionId::Buffer("uav0".into());

        // [0..8) vs [4..8) -> DefinitePartialOverlap (rel = +4)
        let r08 = SymByteRange::from_const_bytes(&mut dag, 0, 8);
        let r48 = SymByteRange::from_const_bytes(&mut dag, 4, 4);
        assert_eq!(
            classify_spatial_relation(&reg, &r08, &reg, &r48),
            SpatialRelation::DefinitePartialOverlap {
                rel_offset_b_minus_a: 4
            }
        );

        // [0..4) vs [4..8) -> Disjoint
        let r04 = SymByteRange::from_const_bytes(&mut dag, 0, 4);
        assert_eq!(
            classify_spatial_relation(&reg, &r04, &reg, &r48),
            SpatialRelation::Disjoint
        );

        // Strided symbolic: 8*i + 0 [4B] vs 8*j + 4 [4B] -> Disjoint (mod gcd(8,8)=8)
        let i = dag.declare_const("i", SmtSort::Bv(32));
        let j = dag.declare_const("j", SmtSort::Bv(32));
        let r_even = SymByteRange::from_dag_elem_index(&mut dag, i, 8, 0, 4, vec![]);
        let r_odd = SymByteRange::from_dag_elem_index(&mut dag, j, 8, 4, 4, vec![]);
        assert_eq!(
            classify_spatial_relation(&reg, &r_even, &reg, &r_odd),
            SpatialRelation::Disjoint
        );

        // Unstrided symbolic: 4*i vs 4*j -> MayAlias (could be equal when i == j)
        let r_i = SymByteRange::from_dag_elem_index(&mut dag, i, 4, 0, 4, vec![]);
        let r_j = SymByteRange::from_dag_elem_index(&mut dag, j, 4, 0, 4, vec![]);
        assert_eq!(
            classify_spatial_relation(&reg, &r_i, &reg, &r_j),
            SpatialRelation::MayAlias
        );

        // Wrap-around check: [0xFFFF_FFFE .. +4) overlaps [0..4) in Z_{2^32}!
        let r_wrap = SymByteRange::from_const_bytes(&mut dag, u32::MAX - 1, 4);
        assert!(!classify_spatial_relation(&reg, &r_wrap, &reg, &r04).is_provably_disjoint());
    }

    #[test]
    fn raw_dependency_rejects_commutation_even_with_distinct_write_targets() {
        let mut dag = SmtDag::new();
        let reg = HeapRegionId::Buffer("buf".into());
        let span_a = AccessSpan {
            region: reg.clone(),
            range: SymByteRange::from_const_bytes(&mut dag, 0, 4),
        };
        let span_b = AccessSpan {
            region: reg.clone(),
            range: SymByteRange::from_const_bytes(&mut dag, 4, 4),
        };
        // E1: a = 1  (R={}, W={a})
        let e1 = EffectFootprint::write_only(span_a.region.clone(), span_a.range.clone());
        // E2: b = a  (R={a}, W={b})
        let e2 = EffectFootprint::write_only(span_b.region.clone(), span_b.range.clone())
            .with_reads(vec![span_a.clone()]);
        assert!(!are_effects_independent(&e1, &e2));
        assert!(!are_effects_independent(&e2, &e1));

        // E3: b = 2  (R={}, W={b}) -> independent of E1!
        let e3 = EffectFootprint::write_only(span_b.region, span_b.range);
        assert!(are_effects_independent(&e1, &e3));
    }

    #[test]
    fn frame_rule_preserves_disjoint_and_evicts_conflicting_cells() {
        let mut dag = SmtDag::new();
        let mut heap = SepHeap::new();
        let r_a = HeapRegionId::Buffer("a".into());
        let r_b = HeapRegionId::Shared("b".into());
        let v10 = dag.lit_bv(10, 32);
        let v20 = dag.lit_bv(20, 32);
        let t = dag.lit_bool(true);
        let ra = SymByteRange::from_const_bytes(&mut dag, 0, 4);
        let rb = SymByteRange::from_const_bytes(&mut dag, 0, 4);
        heap.write(
            &dag,
            r_a.clone(),
            ra.clone(),
            v10,
            t,
            EffectFootprint::write_only(r_a.clone(), ra.clone()),
            vec![],
        );
        heap.write(
            &dag,
            r_b.clone(),
            rb.clone(),
            v20,
            t,
            EffectFootprint::write_only(r_b.clone(), rb.clone()),
            vec![],
        );

        let mut summary = HelperFootprintSummary::default();
        summary.add_write(r_a.clone(), None);
        let another_binding = HeapRegionId::Buffer("b".into());
        assert!(!summary.cell_is_in_frame(&another_binding, &rb));
        assert_eq!(
            classify_spatial_relation(&r_a, &ra, &another_binding, &rb),
            SpatialRelation::MayAlias
        );
        let frame = heap.split_frame_for_helper(&summary);
        assert_eq!(frame.preserved_count(), 1);
        assert_eq!(heap.stats.frame_cells_preserved, 1);
        assert_eq!(heap.stats.frame_cells_evicted, 1);
        assert_eq!(heap.cells_in(&r_a).len(), 1);
        assert!(heap.cells_in(&r_b).is_empty());

        let v99 = dag.lit_bv(99, 32);
        heap.write(
            &dag,
            r_a.clone(),
            ra.clone(),
            v99,
            t,
            EffectFootprint::write_only(r_a.clone(), ra.clone()),
            vec![],
        );
        heap.recombine_frame(frame);
        assert_eq!(heap.cells_in(&r_b).len(), 1);
        assert_eq!(heap.cells_in(&r_a).len(), 1);
    }

    #[test]
    fn opaque_taint_is_preserved_across_sep_heap_forward_and_bypass() {
        let mut dag = SmtDag::new();
        let mut heap = SepHeap::new();
        let reg = HeapRegionId::Buffer("uav0".into());
        let t = dag.lit_bool(true);
        let opq = dag.declare_opaque("opq_val", SmtSort::Bv(32), "vendor.op", "opaque", vec![]);
        let r0 = SymByteRange::from_const_bytes(&mut dag, 0, 4);
        heap.write(
            &dag,
            reg.clone(),
            r0.clone(),
            opq,
            t,
            EffectFootprint::write_only(reg.clone(), r0.clone()),
            vec![],
        );
        // Overwrite with clean value: opaque taint redline keeps prior opaque dep if unconditional overwrite!
        let clean = dag.lit_bv(7, 32);
        heap.write(
            &dag,
            reg.clone(),
            r0.clone(),
            clean,
            t,
            EffectFootprint::write_only(reg.clone(), r0.clone()),
            vec![],
        );
        let got = heap.read(&mut dag, &reg, &r0, t, SmtSort::Bv(32), "uav0");
        assert_eq!(dag.collect_slice(&[got]).opaque_refs.len(), 1);

        // Tainted load address must also keep opaque taint on bypass!
        let opq_addr =
            dag.declare_opaque("opq_idx", SmtSort::Bv(32), "vendor.idx", "opaque", vec![]);
        let r_opq = SymByteRange::from_dag_byte_addr(&dag, opq_addr, 4, vec![]);
        let got_opq = heap.read(&mut dag, &reg, &r_opq, t, SmtSort::Bv(32), "uav0");
        assert!(!dag.collect_slice(&[got_opq]).opaque_refs.is_empty());
    }
}
