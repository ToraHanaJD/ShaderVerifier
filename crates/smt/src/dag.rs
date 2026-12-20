use crate::smt2::f32_to_f16_bits_rne;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::{FpModeKind, FpModel};

/// Lightweight interned handle into an [`SmtDag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct NodeId(pub u32);

impl NodeId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SmtSort {
    Bool,
    Bv(u16),
    Fp(u16),
    Array { idx_w: u16, val_w: u16 },
}

impl SmtSort {
    pub fn smt2(&self) -> String {
        match self {
            SmtSort::Bool => "Bool".to_string(),
            SmtSort::Bv(w) => format!("(_ BitVec {w})"),
            SmtSort::Fp(16) => "(_ FloatingPoint 5 11)".to_string(),
            SmtSort::Fp(32) => "(_ FloatingPoint 8 24)".to_string(),
            SmtSort::Fp(64) => "(_ FloatingPoint 11 53)".to_string(),
            SmtSort::Fp(w) => format!("(_ BitVec {w})"),
            SmtSort::Array { idx_w, val_w } => {
                format!("(Array (_ BitVec {idx_w}) (_ BitVec {val_w}))")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpaqueRef {
    pub node: String,
    pub op_name: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MathSiteInfo {
    pub value_node: String,
    pub op: String,
    pub width: u16,
    pub args: Vec<String>,
    pub const_exp: Option<f64>,
    pub side: String,
}

#[derive(Debug, Clone)]
pub enum DagNodeKind {
    ConstDecl,
    FloatBits { relation: String },
    Def { expr: String },
    Opaque { op_name: String, reason: String },
    MathSite(MathSiteInfo),
}

#[derive(Debug, Clone)]
pub struct DagNode {
    pub id: NodeId,
    pub name: String,
    pub sort: SmtSort,
    pub kind: DagNodeKind,
    pub deps: Vec<NodeId>,
}

#[derive(Debug, Clone, Default)]
pub struct SlicedDag {
    pub declarations: Vec<String>,
    pub assertions: Vec<String>,
    pub opaque_refs: Vec<OpaqueRef>,
    pub math_sites: Vec<MathSiteInfo>,
    pub free_consts: Vec<String>,
    pub visited: Vec<NodeId>,
}

#[derive(Debug, Clone, Copy)]
struct InitialRead {
    address: NodeId,
    constant: Option<i64>,
    value: NodeId,
}

pub const DEFAULT_MAX_DAG_NODES: usize = 250_000;

fn default_max_dag_nodes() -> usize {
    std::env::var("SV_MAX_DAG_NODES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= 128)
        .unwrap_or(DEFAULT_MAX_DAG_NODES)
}

#[derive(Debug, Clone)]
pub struct SmtDag {
    ieee_bits: BTreeMap<NodeId, NodeId>,
    fp_selects: BTreeMap<NodeId, [NodeId; 3]>,
    memory_reads: BTreeMap<(String, SmtSort), Vec<InitialRead>>,
    nodes: Vec<DagNode>,
    name_to_id: BTreeMap<String, NodeId>,
    host_parameters: BTreeSet<NodeId>,
    pub extra_assertions: Vec<String>,
    counter: usize,
    cse: BTreeMap<SmtSort, BTreeMap<String, NodeId>>,
    max_nodes: usize,
    budget_exhausted: bool,
}

impl Default for SmtDag {
    fn default() -> Self {
        Self::with_max_nodes(default_max_dag_nodes())
    }
}

impl SmtDag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_nodes(max_nodes: usize) -> Self {
        Self {
            ieee_bits: BTreeMap::new(),
            fp_selects: BTreeMap::new(),
            memory_reads: BTreeMap::new(),
            nodes: Vec::new(),
            name_to_id: BTreeMap::new(),
            host_parameters: BTreeSet::new(),
            extra_assertions: Vec::new(),
            counter: 0,
            cse: BTreeMap::new(),
            max_nodes: max_nodes.max(16),
            budget_exhausted: false,
        }
    }

    #[inline]
    pub fn set_max_nodes(&mut self, max_nodes: usize) {
        self.max_nodes = max_nodes.max(16);
        if self.nodes.len() >= self.max_nodes {
            self.budget_exhausted = true;
        }
    }

    #[inline]
    pub fn max_nodes(&self) -> usize {
        self.max_nodes
    }

    #[inline]
    pub fn is_budget_exhausted(&self) -> bool {
        self.budget_exhausted
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn name(&self, id: NodeId) -> &str {
        self.nodes.get(id.index()).map_or("", |n| n.name.as_str())
    }

    #[inline]
    pub fn node(&self, id: NodeId) -> Option<&DagNode> {
        self.nodes.get(id.index())
    }

    #[inline]
    pub fn node_by_name(&self, name: &str) -> Option<NodeId> {
        self.name_to_id.get(name).copied()
    }

    #[inline]
    pub fn contains_name(&self, name: &str) -> bool {
        self.name_to_id.contains_key(name)
    }

    pub fn join_names(&self, ids: &[NodeId]) -> String {
        let mut out = String::new();
        for (i, &id) in ids.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(self.name(id));
        }
        out
    }

    pub fn fresh_name(&mut self, prefix: &str) -> String {
        loop {
            self.counter += 1;
            let name = format!("{prefix}_{}", self.counter);
            if !self.contains_name(&name) {
                return name;
            }
        }
    }

    fn alloc_node(
        &mut self,
        name: String,
        sort: SmtSort,
        kind: DagNodeKind,
        deps: Vec<NodeId>,
    ) -> NodeId {
        if self.budget_exhausted || self.nodes.len() >= self.max_nodes {
            self.budget_exhausted = true;
            return NodeId(u32::MAX);
        }
        let id = NodeId(u32::try_from(self.nodes.len()).unwrap_or(u32::MAX));
        if id.0 == u32::MAX {
            // This reserved invalid ID is reported as opaque by the slicer.
            self.budget_exhausted = true;
            return id;
        }
        self.name_to_id.insert(name.clone(), id);
        self.nodes.push(DagNode {
            id,
            name,
            sort,
            kind,
            deps,
        });
        id
    }

    /// Finite array reads: equal addresses observe the same initial cell, including across compared shaders.
    pub fn initial_memory_read(
        &mut self,
        memory: &str,
        name: &str,
        index: NodeId,
        fixed: Option<i64>,
        sort: SmtSort,
    ) -> NodeId {
        if self.budget_exhausted {
            return NodeId(u32::MAX);
        }
        let key = (memory.to_owned(), sort);
        if let Some(read) = self
            .memory_reads
            .get(&key)
            .and_then(|reads| {
                reads
                    .iter()
                    .find(|r| r.address == index || (fixed.is_some() && fixed == r.constant))
            })
            .copied()
        {
            if read.address == index {
                return read.value;
            }
            return self.define(
                "initial_alias",
                sort,
                self.name(read.value).to_owned(),
                vec![read.value, index],
            );
        }
        let mut reads = self.memory_reads.remove(&key).unwrap_or_default();
        let fresh = if fixed.is_some() && !self.contains_name(name) {
            name.to_owned()
        } else {
            self.fresh_name(name)
        };
        let mut value = self.declare_const_with_deps(fresh, sort, vec![index]);
        for previous in &reads {
            if self.budget_exhausted {
                break;
            }
            if fixed.is_some() && previous.constant.is_some() {
                continue;
            }
            let expr = format!(
                "(ite (= {} {}) {} {})",
                self.name(index),
                self.name(previous.address),
                self.name(previous.value),
                self.name(value)
            );
            value = self.define(
                "initial_read",
                sort,
                expr,
                vec![index, previous.address, previous.value, value],
            );
        }
        reads.push(InitialRead {
            address: index,
            constant: fixed,
            value,
        });
        self.memory_reads.insert(key, reads);
        value
    }

    /// Reserve a host parameter before generating shader inputs. An identically
    /// named shader value must never silently constrain an allocation parameter.
    pub fn declare_host_bv32(&mut self, name: String) -> NodeId {
        if let Some(id) = self.node_by_name(&name) {
            if self.host_parameters.contains(&id) {
                return id;
            }
            return self.declare_opaque(
                "host_conflict",
                SmtSort::Bv(32),
                name,
                "host parameter conflicts with a shader value",
                vec![id],
            );
        }
        let id = self.declare_const(name, SmtSort::Bv(32));
        self.host_parameters.insert(id);
        id
    }

    pub fn declare_const(&mut self, name: impl Into<String>, sort: SmtSort) -> NodeId {
        self.declare_const_with_deps(name, sort, Vec::new())
    }

    pub fn declare_const_with_deps(
        &mut self,
        name: impl Into<String>,
        sort: SmtSort,
        deps: Vec<NodeId>,
    ) -> NodeId {
        let n = name.into();
        if let Some(&id) = self.name_to_id.get(&n) {
            if self.host_parameters.contains(&id)
                || !self
                    .node(id)
                    .is_some_and(|n| n.sort == sort && matches!(n.kind, DagNodeKind::ConstDecl))
            {
                return self.declare_opaque(
                    "conflicting_symbol",
                    sort,
                    n,
                    "incompatible declaration",
                    deps,
                );
            }
            if let Some(existing) = self.nodes.get_mut(id.index()) {
                for d in deps {
                    if !existing.deps.contains(&d) {
                        existing.deps.push(d);
                    }
                }
            }
            return id;
        }
        self.alloc_node(n, sort, DagNodeKind::ConstDecl, deps)
    }

    pub fn select(&mut self, cond: NodeId, a: NodeId, b: NodeId, sort: SmtSort) -> NodeId {
        let expr = format!(
            "(ite {} {} {})",
            self.name(cond),
            self.name(a),
            self.name(b)
        );
        let node = self.define("sel", sort, expr, vec![cond, a, b]);
        if matches!(sort, SmtSort::Fp(_)) && !self.budget_exhausted {
            self.fp_selects.insert(node, [cond, a, b]);
        }
        node
    }

    /// SMT has a single NaN. Preserve the original BV for loads, literals and
    /// round trips instead of choosing a new NaN payload on every read.
    pub fn bitcast(&mut self, value: NodeId, dst: SmtSort) -> NodeId {
        match (self.sort_of(value), dst) {
            (Some(src), SmtSort::Bv(1..) | SmtSort::Fp(16 | 32 | 64)) if src == dst => value,
            (Some(SmtSort::Bv(w @ (16 | 32 | 64))), SmtSort::Fp(n)) if w == n => {
                let (e, s) = match w {
                    16 => (5, 11),
                    32 => (8, 24),
                    _ => (11, 53),
                };
                let expr = format!("((_ to_fp {e} {s}) {})", self.name(value));
                let fp = self.define("bc_fp", dst, expr, vec![value]);
                self.ieee_bits.insert(fp, value);
                fp
            }
            (Some(SmtSort::Fp(w)), SmtSort::Bv(n)) if w == n => self.float_bits(value, w),
            _ => self.declare_opaque(
                "bitcast",
                dst,
                "bitcast",
                "unsupported change of component width or sort",
                vec![value],
            ),
        }
    }

    /// Reinterpret a floating-point value using a portable inverse of SMT's bit-vector to_fp.
    /// Each slice that uses the bits includes this relation, including for NaNs and signed zeros.
    pub fn float_bits(&mut self, value: NodeId, width: u16) -> NodeId {
        if self.sort_of(value) != Some(SmtSort::Fp(width)) {
            return self.declare_opaque(
                "fp_bits",
                SmtSort::Bv(width),
                "float_bits",
                "source sort mismatch",
                vec![value],
            );
        }
        if let Some(&bits) = self.ieee_bits.get(&value) {
            return bits;
        }
        let (eb, sb) = match width {
            16 => (5, 11),
            32 => (8, 24),
            64 => (11, 53),
            _ => {
                return self.declare_opaque(
                    "fp_bits",
                    SmtSort::Bv(width),
                    "float_bits",
                    "unsupported float width",
                    vec![value],
                )
            }
        };
        // Only build a parallel BV select for PHIs/selects whose bits are
        // observed. Use a worklist for long chains of conditional updates.
        let mut pending = vec![value];
        while let Some(id) = pending.pop() {
            if self.ieee_bits.contains_key(&id) {
                continue;
            }
            if self.budget_exhausted {
                return NodeId(u32::MAX);
            }
            let bits = if let Some([cond, a, b]) = self.fp_selects.get(&id).copied() {
                let (Some(&x), Some(&y)) = (self.ieee_bits.get(&a), self.ieee_bits.get(&b)) else {
                    pending.extend([id, a, b]);
                    continue;
                };
                self.select(cond, x, y, SmtSort::Bv(width))
            } else {
                let name = self.fresh_name("fp_bits");
                let relation = format!("(= ((_ to_fp {eb} {sb}) {name}) {})", self.name(id));
                self.alloc_node(
                    name,
                    SmtSort::Bv(width),
                    DagNodeKind::FloatBits { relation },
                    vec![id],
                )
            };
            self.ieee_bits.insert(id, bits);
        }
        self.ieee_bits
            .get(&value)
            .copied()
            .unwrap_or(NodeId(u32::MAX))
    }

    pub fn define(
        &mut self,
        prefix: &str,
        sort: SmtSort,
        expr: impl Into<String>,
        deps: Vec<NodeId>,
    ) -> NodeId {
        let expr_str = expr.into();
        if let Some(&existing) = self
            .cse
            .get(&sort)
            .and_then(|bucket| bucket.get(expr_str.as_str()))
        {
            // The same SMT expression can carry different implicit address/control dependencies.
            if self.node(existing).is_some_and(|n| n.deps == deps) {
                return existing;
            }
        }
        let name = self.fresh_name(prefix);
        let id = self.alloc_node(
            name,
            sort,
            DagNodeKind::Def {
                expr: expr_str.clone(),
            },
            deps,
        );
        if !self.budget_exhausted {
            self.cse.entry(sort).or_default().insert(expr_str, id);
        }
        id
    }

    pub fn declare_opaque(
        &mut self,
        prefix: &str,
        sort: SmtSort,
        op_name: impl Into<String>,
        reason: impl Into<String>,
        deps: Vec<NodeId>,
    ) -> NodeId {
        let name = self.fresh_name(prefix);
        self.alloc_node(
            name,
            sort,
            DagNodeKind::Opaque {
                op_name: op_name.into(),
                reason: reason.into(),
            },
            deps,
        )
    }

    pub fn declare_math_site(
        &mut self,
        op: impl Into<String>,
        width: u16,
        args: Vec<NodeId>,
        const_exp: Option<f64>,
        side: impl Into<String>,
    ) -> NodeId {
        let op_s = op.into();
        let name = self.fresh_name(&format!("math_{op_s}"));
        let arg_names = args.iter().map(|&id| self.name(id).to_owned()).collect();
        let info = MathSiteInfo {
            value_node: name.clone(),
            op: op_s,
            width,
            args: arg_names,
            const_exp,
            side: side.into(),
        };
        self.alloc_node(name, SmtSort::Fp(width), DagNodeKind::MathSite(info), args)
    }

    pub fn lit_bool(&mut self, v: bool) -> NodeId {
        self.define(
            "b",
            SmtSort::Bool,
            if v { "true" } else { "false" },
            Vec::new(),
        )
    }

    pub fn lit_bv(&mut self, val: u64, width: u16) -> NodeId {
        let Some(nonzero) = std::num::NonZeroU16::new(width) else {
            return self.declare_opaque(
                "invalid_width",
                SmtSort::Bv(1),
                "literal",
                "zero-width bit-vector",
                vec![],
            );
        };
        let expr = sv_ir::smt_expr::bits(val, nonzero);
        self.define("bv", SmtSort::Bv(width), expr, Vec::new())
    }

    pub fn lit_fp_bits(&mut self, bits: u64, width: u16) -> NodeId {
        let expr = match width {
            16 => format!("((_ to_fp 5 11) #x{:04x})", bits as u16),
            32 => format!("((_ to_fp 8 24) #x{:08x})", bits as u32),
            64 => format!("((_ to_fp 11 53) #x{bits:016x})"),
            _ => format!("#x{bits:08x}"),
        };
        let fp = self.define("fp", SmtSort::Fp(width), expr, Vec::new());
        if matches!(width, 16 | 32 | 64) && !self.ieee_bits.contains_key(&fp) {
            let raw = self.lit_bv(bits, width);
            self.ieee_bits.insert(fp, raw);
        }
        fp
    }

    pub fn lit_f32(&mut self, v: f32) -> NodeId {
        self.lit_fp_bits(u64::from(v.to_bits()), 32)
    }

    pub fn lit_f16(&mut self, v: f32) -> NodeId {
        self.lit_fp_bits(u64::from(f32_to_f16_bits_rne(v)), 16)
    }

    #[inline]
    pub fn sort_of(&self, id: NodeId) -> Option<SmtSort> {
        self.nodes.get(id.index()).map(|n| n.sort)
    }

    #[inline]
    pub fn sort_of_name(&self, name: &str) -> Option<SmtSort> {
        self.node_by_name(name).and_then(|id| self.sort_of(id))
    }

    /// Return only `extra_assertions` whose referenced DAG nodes are all present in `decls`.
    pub fn relevant_extra_assertions(&self, decls: &[String]) -> Vec<String> {
        let declared: BTreeSet<&str> = decls
            .iter()
            .filter_map(|d| {
                d.trim()
                    .strip_prefix("(declare-const ")?
                    .split_whitespace()
                    .next()
            })
            .collect();
        self.extra_assertions
            .iter()
            .filter(|a| {
                a.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .filter(|tok| !tok.is_empty() && self.contains_name(tok))
                    .all(|tok| declared.contains(tok))
            })
            .cloned()
            .collect()
    }

    pub fn collect_slice(&self, roots: &[NodeId]) -> SlicedDag {
        if self.budget_exhausted {
            return SlicedDag {
                opaque_refs: vec![OpaqueRef {
                    node: "dag_budget".into(),
                    op_name: "dag_node_budget".into(),
                    reason: format!("symbolic DAG node budget ({}) exhausted", self.max_nodes),
                }],
                ..Default::default()
            };
        }
        let mut seen = vec![false; self.nodes.len()];
        let mut topo = Vec::new();
        let mut opaque_refs = Vec::new();
        let mut stack: Vec<_> = roots.iter().rev().map(|&id| (id, false)).collect();
        while let Some((id, visited_deps)) = stack.pop() {
            if visited_deps {
                topo.push(id);
            } else if let Some(node) = self.node(id) {
                if !seen[id.index()] {
                    seen[id.index()] = true;
                    stack.push((id, true));
                    stack.extend(node.deps.iter().rev().map(|&dep| (dep, false)));
                }
            } else {
                opaque_refs.push(OpaqueRef {
                    node: format!("node_{}", id.0),
                    op_name: "invalid_node".into(),
                    reason: "dependency is outside the SMT arena".into(),
                });
            }
        }
        let mut declarations = Vec::with_capacity(topo.len());
        let mut assertions = Vec::new();
        let mut math_sites = Vec::new();
        let mut free_consts = Vec::new();

        for &id in &topo {
            if let Some(node) = self.nodes.get(id.index()) {
                let sort_s = node.sort.smt2();
                match &node.kind {
                    DagNodeKind::ConstDecl => {
                        declarations.push(format!("(declare-const {} {sort_s})", node.name));
                        free_consts.push(node.name.clone());
                    }
                    DagNodeKind::FloatBits { relation } => {
                        declarations.push(format!("(declare-const {} {sort_s})", node.name));
                        assertions.push(relation.clone());
                    }
                    DagNodeKind::Def { expr } => {
                        declarations.push(format!("(declare-const {} {sort_s})", node.name));
                        assertions.push(format!("(= {} {expr})", node.name));
                    }
                    DagNodeKind::Opaque { op_name, reason } => {
                        declarations.push(format!("(declare-const {} {sort_s})", node.name));
                        opaque_refs.push(OpaqueRef {
                            node: node.name.clone(),
                            op_name: op_name.clone(),
                            reason: reason.clone(),
                        });
                    }
                    DagNodeKind::MathSite(info) => {
                        declarations.push(format!("(declare-const {} {sort_s})", node.name));
                        math_sites.push(info.clone());
                    }
                }
            }
        }

        SlicedDag {
            declarations,
            assertions,
            opaque_refs,
            math_sites,
            free_consts,
            visited: topo,
        }
    }
}

/// Hardware floating-point arithmetic lowered onto `SmtDag` honoring `StrictIEEE`, `GPU_FTZ_DAZ`,
/// and `DualMode_Symbolic` (for contraction, half rcp, output FTZ, signed DAZ checks).
#[derive(Debug, Clone)]
pub struct HardwareFpLowering {
    pub model: FpModel,
}

impl HardwareFpLowering {
    pub fn new(model: FpModel) -> Self {
        Self { model }
    }

    fn zero_preserving_sign(&self, dag: &mut SmtDag, x: NodeId, width: u16) -> NodeId {
        let (eb, sb) = match width {
            16 => (5, 11),
            32 => (8, 24),
            _ => (11, 53),
        };
        let expr = format!(
            "(ite (fp.isNegative {}) (_ -zero {eb} {sb}) (_ +zero {eb} {sb}))",
            dag.name(x)
        );
        dag.define("zsign", SmtSort::Fp(width), expr, vec![x])
    }

    pub fn flush_subnormal_if_mode(
        &self,
        dag: &mut SmtDag,
        x: NodeId,
        width: u16,
        _is_input_daz: bool,
    ) -> NodeId {
        if !matches!(width, 16 | 32) {
            return x;
        }
        let explicit = self.model.denorm_pins.get(&width).copied();
        let flush = explicit.or_else(|| match self.model.mode {
            FpModeKind::StrictIeee => Some(
                if width == 16 {
                    &self.model.fp16_denorm
                } else {
                    &self.model.fp32_denorm
                } == "ftz",
            ),
            FpModeKind::GpuFtzDaz => Some(true),
            FpModeKind::DualModeSymbolic => None,
        });
        if flush == Some(false) {
            return x;
        }
        let zero = self.zero_preserving_sign(dag, x, width);
        let mut deps = vec![x, zero];
        let mut test = format!("(fp.isSubnormal {})", dag.name(x));
        if flush.is_none() {
            // The device has one denormal mode per precision for both inputs and outputs.
            let flag = dag.declare_const(format!("hw_ftz_fp{width}"), SmtSort::Bool);
            test = format!("(and {} {test})", dag.name(flag));
            deps.push(flag);
        }
        let expr = format!("(ite {test} {} {})", dag.name(zero), dag.name(x));
        dag.define("ftz", SmtSort::Fp(width), expr, deps)
    }

    pub fn fadd(&self, dag: &mut SmtDag, a: NodeId, b: NodeId, width: u16) -> NodeId {
        let a1 = self.flush_subnormal_if_mode(dag, a, width, true);
        let b1 = self.flush_subnormal_if_mode(dag, b, width, true);
        let expr = format!("(fp.add RNE {} {})", dag.name(a1), dag.name(b1));
        let raw = dag.define("fadd", SmtSort::Fp(width), expr, vec![a1, b1]);
        self.flush_subnormal_if_mode(dag, raw, width, false)
    }

    pub fn fsub(&self, dag: &mut SmtDag, a: NodeId, b: NodeId, width: u16) -> NodeId {
        let a1 = self.flush_subnormal_if_mode(dag, a, width, true);
        let b1 = self.flush_subnormal_if_mode(dag, b, width, true);
        let expr = format!("(fp.sub RNE {} {})", dag.name(a1), dag.name(b1));
        let raw = dag.define("fsub", SmtSort::Fp(width), expr, vec![a1, b1]);
        self.flush_subnormal_if_mode(dag, raw, width, false)
    }

    pub fn fmul(&self, dag: &mut SmtDag, a: NodeId, b: NodeId, width: u16) -> NodeId {
        let a1 = self.flush_subnormal_if_mode(dag, a, width, true);
        let b1 = self.flush_subnormal_if_mode(dag, b, width, true);
        let expr = format!("(fp.mul RNE {} {})", dag.name(a1), dag.name(b1));
        let raw = dag.define("fmul", SmtSort::Fp(width), expr, vec![a1, b1]);
        self.flush_subnormal_if_mode(dag, raw, width, false)
    }

    pub fn fdiv(&self, dag: &mut SmtDag, a: NodeId, b: NodeId, width: u16) -> NodeId {
        let a1 = self.flush_subnormal_if_mode(dag, a, width, true);
        let b1 = self.flush_subnormal_if_mode(dag, b, width, true);
        let expr = format!("(fp.div RNE {} {})", dag.name(a1), dag.name(b1));
        let raw = dag.define("fdiv", SmtSort::Fp(width), expr, vec![a1, b1]);
        self.flush_subnormal_if_mode(dag, raw, width, false)
    }

    pub fn fma(&self, dag: &mut SmtDag, a: NodeId, b: NodeId, c: NodeId, width: u16) -> NodeId {
        let a1 = self.flush_subnormal_if_mode(dag, a, width, true);
        let b1 = self.flush_subnormal_if_mode(dag, b, width, true);
        let c1 = self.flush_subnormal_if_mode(dag, c, width, true);
        let expr = format!(
            "(fp.fma RNE {} {} {})",
            dag.name(a1),
            dag.name(b1),
            dag.name(c1)
        );
        let raw = dag.define("fma", SmtSort::Fp(width), expr, vec![a1, b1, c1]);
        self.flush_subnormal_if_mode(dag, raw, width, false)
    }

    /// Optional FMA contraction when `a * b + c` lacks `NoContraction` under `DualMode_Symbolic`.
    pub fn fmul_add_contractable(
        &self,
        dag: &mut SmtDag,
        a: NodeId,
        b: NodeId,
        c: NodeId,
        width: u16,
        no_contraction: bool,
    ) -> NodeId {
        let sep = {
            let m = self.fmul(dag, a, b, width);
            self.fadd(dag, m, c, width)
        };
        if no_contraction {
            return sep;
        }
        match self.model.mode {
            FpModeKind::DualModeSymbolic => {
                let flag = dag.fresh_name("contract_fma");
                let flag_node = dag.declare_const(flag, SmtSort::Bool);
                let fused = self.fma(dag, a, b, c, width);
                let expr = format!(
                    "(ite {} {} {})",
                    dag.name(flag_node),
                    dag.name(fused),
                    dag.name(sep)
                );
                dag.define(
                    "fma_choice",
                    SmtSort::Fp(width),
                    expr,
                    vec![flag_node, fused, sep],
                )
            }
            _ if self.model.allow_contraction => self.fma(dag, a, b, c, width),
            _ => sep,
        }
    }

    pub fn fsqrt(&self, dag: &mut SmtDag, a: NodeId, width: u16) -> NodeId {
        let a1 = self.flush_subnormal_if_mode(dag, a, width, true);
        let expr = format!("(fp.sqrt RNE {})", dag.name(a1));
        let raw = dag.define("fsqrt", SmtSort::Fp(width), expr, vec![a1]);
        self.flush_subnormal_if_mode(dag, raw, width, false)
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    #[test]
    fn ieee_select_keeps_distinct_nan_payloads_and_signed_zero() {
        for (w, nan) in [(16, 0x7e01), (32, 0x7fc00001), (64, 0x7ff8000000000001)] {
            let mut dag = SmtDag::new();
            let cond = dag.declare_const("condition", SmtSort::Bool);
            let a = dag.lit_fp_bits(nan, w);
            let b = dag.lit_fp_bits(nan + 1, w);
            let zero = dag.lit_fp_bits(1 << (w - 1), w);
            let f = dag.select(cond, a, b, SmtSort::Fp(w));
            let g = dag.select(cond, f, zero, SmtSort::Fp(w));
            let raw = dag.float_bits(g, w);
            let slice = dag.collect_slice(&[raw]);
            assert!(slice.opaque_refs.is_empty());
            assert_eq!(
                slice
                    .assertions
                    .iter()
                    .filter(|a| a.contains("ite condition"))
                    .count(),
                2
            );
            for bits in [nan, nan + 1, 1 << (w - 1)] {
                let word = dag.lit_bv(bits, w);
                assert!(slice
                    .declarations
                    .iter()
                    .any(|d| d.contains(dag.name(word))));
            }
            assert_eq!(dag.float_bits(g, w), raw);
        }
    }

    #[test]
    fn audit_exhaustion_bounds_interning_and_invalidates_complete_slices() {
        let mut dag = SmtDag::with_max_nodes(16);
        let first = dag.lit_bv(0, 32);
        for value in 1..16 {
            dag.lit_bv(value, 32);
        }
        assert!(dag.collect_slice(&[first]).opaque_refs.is_empty());
        for value in 16..64 {
            dag.lit_bv(value, 32);
        }
        assert_eq!(dag.cse[&SmtSort::Bv(32)].len(), 16);
        assert!(dag
            .collect_slice(&[first])
            .opaque_refs
            .iter()
            .any(|o| o.op_name == "dag_node_budget"));
        assert!(dag.sort_of(NodeId(u32::MAX)).is_none());
    }
}
