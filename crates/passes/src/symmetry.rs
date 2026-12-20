use crate::symexec::SharedAccessEvent;
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::{DomainContract, ProvenanceEntry, SymmetryQueryDecision};
use sv_smt::{NodeId, SmtDag, SmtQuerySpec};

/// Context describing the two symbolic threads `(tid_a, tid_b)` and workgroup dimensions
/// for a 2-Safety SMT query (barrier/derivative uniformity or shared-memory data race).
#[derive(Debug, Clone)]
pub struct TwoSafetySymmetryContext {
    pub pass_id: String,
    pub check_id: String,
    pub tid_a: [String; 3],
    pub tid_b: [String; 3],
    pub local_size: [u32; 3],
    /// Additional explicitly paired per-lane symbols `(sym_a, sym_b)`.
    pub explicit_pairs: Vec<(String, String)>,
    /// Explicitly known uniform symbols shared across both threads (e.g., `wg_id_x`, CBVs, contract uniforms).
    pub uniform_symbols: BTreeSet<String>,
    /// Optional assertions originating from a `DomainContract`, inspected alongside the main query
    /// to emit an explicit `asymmetric_domain_contract:*` rejection reason when violated.
    pub contract_assertions: Vec<String>,
    // Only equations emitted by SmtDag::collect_slice are definitions.
    dag_definitions: usize,
    access_definitions: Vec<String>,
    access_terms: Vec<String>,
    unavailable: Option<&'static str>,
}

impl TwoSafetySymmetryContext {
    pub fn core_ir(
        pass_id: impl Into<String>,
        check_id: impl Into<String>,
        local_size: [u32; 3],
    ) -> Self {
        let mut uniform_symbols = BTreeSet::new();
        for u in [
            "wg_id_x",
            "wg_id_y",
            "wg_id_z",
            "wg_id_0",
            "wg_id_1",
            "wg_id_2",
            "num_workgroups_x",
            "num_workgroups_y",
            "num_workgroups_z",
            "front_facing",
            "hw_ftz_fp16",
            "hw_ftz_fp32",
        ] {
            uniform_symbols.insert(u.to_string());
        }
        Self {
            pass_id: pass_id.into(),
            check_id: check_id.into(),
            tid_a: ["tid_x_a".into(), "tid_y_a".into(), "tid_z_a".into()],
            tid_b: ["tid_x_b".into(), "tid_y_b".into(), "tid_z_b".into()],
            local_size,
            explicit_pairs: Vec::new(),
            uniform_symbols,
            contract_assertions: Vec::new(),
            dag_definitions: 0,
            access_definitions: Vec::new(),
            access_terms: Vec::new(),
            unavailable: None,
        }
    }

    pub fn dxbc(
        pass_id: impl Into<String>,
        check_id: impl Into<String>,
        local_size: [u32; 3],
    ) -> Self {
        let mut uniform_symbols = BTreeSet::new();
        for u in ["gid_x", "gid_y", "gid_z"] {
            uniform_symbols.insert(u.to_string());
        }
        Self {
            pass_id: pass_id.into(),
            check_id: check_id.into(),
            tid_a: ["gtid_x_a".into(), "gtid_y_a".into(), "gtid_z_a".into()],
            tid_b: ["gtid_x_b".into(), "gtid_y_b".into(), "gtid_z_b".into()],
            local_size,
            explicit_pairs: Vec::new(),
            uniform_symbols,
            contract_assertions: Vec::new(),
            dag_definitions: 0,
            access_definitions: Vec::new(),
            access_terms: Vec::new(),
            unavailable: None,
        }
    }

    pub fn msl(
        pass_id: impl Into<String>,
        check_id: impl Into<String>,
        local_size: [u32; 3],
    ) -> Self {
        let mut uniform_symbols = BTreeSet::new();
        for u in ["msl_gid_x", "msl_gid_y", "msl_gid_z"] {
            uniform_symbols.insert(u.to_string());
        }
        Self {
            pass_id: pass_id.into(),
            check_id: check_id.into(),
            tid_a: [
                "msl_gtid_x_a".into(),
                "msl_gtid_y_a".into(),
                "msl_gtid_z_a".into(),
            ],
            tid_b: [
                "msl_gtid_x_b".into(),
                "msl_gtid_y_b".into(),
                "msl_gtid_z_b".into(),
            ],
            local_size,
            explicit_pairs: Vec::new(),
            uniform_symbols,
            contract_assertions: Vec::new(),
            dag_definitions: 0,
            access_definitions: Vec::new(),
            access_terms: Vec::new(),
            unavailable: None,
        }
    }

    pub fn gles(
        pass_id: impl Into<String>,
        check_id: impl Into<String>,
        local_size: [u32; 3],
    ) -> Self {
        let mut uniform_symbols = BTreeSet::new();
        for u in ["gles_gid_x", "gles_gid_y", "gles_gid_z"] {
            uniform_symbols.insert(u.to_string());
        }
        Self {
            pass_id: pass_id.into(),
            check_id: check_id.into(),
            tid_a: [
                "gles_gtid_x_a".into(),
                "gles_gtid_y_a".into(),
                "gles_gtid_z_a".into(),
            ],
            tid_b: [
                "gles_gtid_x_b".into(),
                "gles_gtid_y_b".into(),
                "gles_gtid_z_b".into(),
            ],
            local_size,
            explicit_pairs: Vec::new(),
            uniform_symbols,
            contract_assertions: Vec::new(),
            dag_definitions: 0,
            access_definitions: Vec::new(),
            access_terms: Vec::new(),
            unavailable: None,
        }
    }

    pub(crate) fn with_dag_definitions(mut self, count: usize) -> Self {
        self.dag_definitions = count;
        self
    }

    pub(crate) fn reject_if(mut self, condition: bool, reason: &'static str) -> Self {
        if condition {
            self.unavailable = Some(reason);
        }
        self
    }

    pub(crate) fn with_access_pair(mut self, dag: &SmtDag, a: &[NodeId], b: &[NodeId]) -> Self {
        let roots: Vec<_> = a.iter().chain(b).copied().collect();
        let slice = dag.collect_slice(&roots);
        if !slice.opaque_refs.is_empty() || a.len() != b.len() {
            self.unavailable = Some("opaque_or_mismatched_access_payload");
        }
        self.access_definitions = slice.assertions;
        // Audit both oriented access payloads as an unordered pair. These terms
        // never enter the race query: a race does not require different values.
        for lane in [a, b] {
            let args: Vec<_> = lane.iter().map(|&id| dag.name(id)).collect();
            self.access_terms
                .push(format!("(@access {})", args.join(" ")));
        }
        self
    }

    pub fn with_contract_assertions(mut self, assertions: Vec<String>) -> Self {
        self.contract_assertions = assertions;
        self
    }
}

/// Inspect whether a `DomainContract` mentions explicit thread-indexed symbols (e.g. `tid_x_a`,
/// `tid_x_b`, `gtid_x_a`, `tid1`, `tid2`) so Pass 3 can enforce & check thread-level contracts
/// without altering non-thread contracts on existing shaders.
pub fn contract_mentions_thread_symbols(dc: &DomainContract, variant_id: &str) -> bool {
    let is_tid_tok = |s: &str| {
        s.starts_with("tid_x")
            || s.starts_with("tid_y")
            || s.starts_with("tid_z")
            || s.starts_with("gtid_")
            || s.starts_with("msl_gtid_")
            || s.starts_with("gles_gtid_")
            || s == "tid1"
            || s == "tid2"
    };
    if dc
        .symbols
        .iter()
        .any(|s| is_tid_tok(&s.name) || s.binding_source.as_deref().is_some_and(is_tid_tok))
    {
        return true;
    }
    for clause in dc.active_contracts(variant_id) {
        if let Some(raw) = &clause.smt2_expr {
            if raw
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .any(is_tid_tok)
            {
                return true;
            }
        }
        if clause
            .expression
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .any(is_tid_tok)
        {
            return true;
        }
    }
    false
}

/// Coalesce component-identical symmetric `SharedAccessEvent`s sharing identical
/// `(shared_id, epoch, cond_barrier_count, is_write, is_atomic, index_node, reach_node)`
/// while merging deduplicated provenance entries in source order.
///
/// Returns `(coalesced_events, coalesced_duplicate_count)`.
pub fn coalesce_symmetric_shared_accesses(
    accesses: &[SharedAccessEvent],
    cond_barrier_positions: &[(usize, NodeId)],
) -> (Vec<(SharedAccessEvent, usize)>, u64) {
    coalesce_at_barriers(accesses, cond_barrier_positions.iter().map(|(pos, _)| *pos))
}

pub(crate) fn coalesce_at_barriers(
    accesses: &[SharedAccessEvent],
    barrier_cursors: impl Iterator<Item = usize>,
) -> (Vec<(SharedAccessEvent, usize)>, u64) {
    let mut cursors = barrier_cursors.peekable();
    let mut barriers_before = 0;
    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    struct Key {
        shared_id: String,
        epoch: usize,
        cond_barriers_before: usize,
        is_write: bool,
        is_atomic: bool,
        values: Vec<NodeId>,
        members: Vec<u32>,
        byte_layout: Option<crate::symexec::SharedByteLayout>,
        index_node: NodeId,
        reach_node: NodeId,
    }

    let mut out: Vec<(SharedAccessEvent, usize)> = Vec::with_capacity(accesses.len());
    let mut seen: BTreeMap<Key, usize> = BTreeMap::new();
    let mut coalesced = 0u64;

    for (orig_idx, acc) in accesses.iter().enumerate() {
        while cursors.next_if(|pos| *pos <= orig_idx).is_some() {
            barriers_before += 1;
        }
        let key = Key {
            shared_id: acc.shared_id.clone(),
            epoch: acc.epoch,
            cond_barriers_before: barriers_before,
            is_write: acc.is_write,
            is_atomic: acc.is_atomic,
            values: acc.values.clone(),
            members: acc.members.clone(),
            byte_layout: acc.byte_layout,
            index_node: acc.index_node,
            reach_node: acc.reach_node,
        };
        if let Some(&slot_idx) = seen.get(&key) {
            coalesced = coalesced.saturating_add(1);
            let existing = &mut out[slot_idx].0;
            for p in &acc.provenance {
                if !existing.provenance.contains(p) {
                    existing.provenance.push(p.clone());
                }
            }
            // Keep canonical sorted line provenance order for deterministic receipts
            existing.provenance.sort_by(|a, b| {
                (&a.file, a.line, a.col, &a.id).cmp(&(&b.file, b.line, b.col, &b.id))
            });
        } else {
            let slot_idx = out.len();
            seen.insert(key, slot_idx);
            out.push((acc.clone(), orig_idx));
        }
    }

    (out, coalesced)
}

/// Merge provenance lists preserving deduplicated deterministic order.
pub fn merge_provenance_dedup(
    a: &[ProvenanceEntry],
    b: &[ProvenanceEntry],
) -> Vec<ProvenanceEntry> {
    let mut out = a.to_vec();
    for p in b {
        if !out.contains(p) {
            out.push(p.clone());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Iterative S-Expression Parser & Hash-Consed AC-Normalized Term Arena
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum SExpr {
    Atom(String),
    List(Vec<SExpr>),
}

/// Non-recursive iterative S-expression parser for portable SMT-LIB2 terms.
fn parse_sexpr_iterative(input: &str) -> Result<SExpr, String> {
    if input.contains(['|', '"', ';']) {
        return Err("unsupported SMT quoting or comment".into());
    }
    let mut stack: Vec<Vec<SExpr>> = Vec::new();
    let mut root: Vec<SExpr> = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let n = bytes.len();

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b';' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'(' {
            if stack.len() >= 256 {
                return Err("SMT nesting limit".into());
            }
            stack.push(Vec::new());
            i += 1;
            continue;
        }
        if b == b')' {
            let Some(list) = stack.pop() else {
                return Err("unmatched ')' in SMT-LIB2 assertion".into());
            };
            let item = SExpr::List(list);
            if let Some(parent) = stack.last_mut() {
                parent.push(item);
            } else {
                root.push(item);
            }
            i += 1;
            continue;
        }
        if b == b'|' {
            let start = i;
            i += 1;
            while i < n && bytes[i] != b'|' {
                i += 1;
            }
            if i >= n {
                return Err("unterminated quoted symbol".into());
            }
            i += 1;
            let atom = input[start..i].to_string();
            if let Some(parent) = stack.last_mut() {
                parent.push(SExpr::Atom(atom));
            } else {
                root.push(SExpr::Atom(atom));
            }
            continue;
        }
        let start = i;
        while i < n
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'('
            && bytes[i] != b')'
            && bytes[i] != b';'
        {
            i += 1;
        }
        let atom = input[start..i].to_string();
        if let Some(parent) = stack.last_mut() {
            parent.push(SExpr::Atom(atom));
        } else {
            root.push(SExpr::Atom(atom));
        }
    }

    if !stack.is_empty() {
        return Err("unclosed '(' in SMT-LIB2 assertion".into());
    }
    if root.len() != 1 {
        return Err(format!("expected 1 SMT-LIB2 term, found {}", root.len()));
    }
    match root.pop() {
        Some(expr) => Ok(expr),
        None => Err("empty SMT-LIB2 term".into()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct TermId(u32);

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum CanonNode {
    Atom(String),
    App {
        op: String,
        args: Vec<TermId>,
    },
    /// Indexed operator application like `((_ extract 31 0) x)` or `((_ to_fp 8 24) x)`.
    IndexedApp {
        head: Vec<String>,
        args: Vec<TermId>,
    },
}

struct CanonTermArena {
    nodes: Vec<CanonNode>,
    intern: BTreeMap<CanonNode, TermId>,
}

impl CanonTermArena {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            intern: BTreeMap::new(),
        }
    }

    fn intern_node(&mut self, node: CanonNode) -> TermId {
        if let Some(&id) = self.intern.get(&node) {
            return id;
        }
        let id = TermId(self.nodes.len() as u32);
        self.nodes.push(node.clone());
        self.intern.insert(node, id);
        id
    }

    fn atom(&mut self, s: impl Into<String>) -> TermId {
        self.intern_node(CanonNode::Atom(s.into()))
    }

    fn app(&mut self, op: &str, mut args: Vec<TermId>) -> TermId {
        // Double negation & `(not (not x))` -> `x`
        if op == "not" && args.len() == 1 {
            if let Some(CanonNode::App {
                op: inner_op,
                args: inner_args,
            }) = self.nodes.get(args[0].0 as usize)
            {
                if inner_op == "not" && inner_args.len() == 1 {
                    return inner_args[0];
                }
            }
        }
        // `(distinct a b)` -> `(not (= min max))` so `(distinct b a)` == `(not (= a b))`!
        if op == "distinct" && args.len() == 2 {
            args.sort_unstable();
            let eq = self.intern_node(CanonNode::App {
                op: "=".into(),
                args,
            });
            return self.intern_node(CanonNode::App {
                op: "not".into(),
                args: vec![eq],
            });
        }
        // Relational orientation canonicalization so `(bvugt a b)` == `(bvult b a)` etc.
        let (norm_op, norm_args) = match (op, args.as_slice()) {
            ("bvugt", &[x, y]) => ("bvult", vec![y, x]),
            ("bvuge", &[x, y]) => ("bvule", vec![y, x]),
            ("bvsgt", &[x, y]) => ("bvslt", vec![y, x]),
            ("bvsge", &[x, y]) => ("bvsle", vec![y, x]),
            (">", &[x, y]) => ("<", vec![y, x]),
            (">=", &[x, y]) => ("<=", vec![y, x]),
            ("fp.gt", &[x, y]) => ("fp.lt", vec![y, x]),
            ("fp.geq", &[x, y]) => ("fp.leq", vec![y, x]),
            ("=>", &[x, y]) => {
                let nx = self.app("not", vec![x]);
                return self.app("or", vec![nx, y]);
            }
            _ => (op, args),
        };
        let mut args = norm_args;

        // Associative-commutative flattening for `and` / `or`
        if norm_op == "and" || norm_op == "or" {
            let mut flat = Vec::with_capacity(args.len());
            for a in args {
                if let Some(CanonNode::App {
                    op: cop,
                    args: cargs,
                }) = self.nodes.get(a.0 as usize)
                {
                    if cop == norm_op {
                        flat.extend_from_slice(cargs);
                        continue;
                    }
                }
                flat.push(a);
            }
            flat.sort_unstable();
            flat.dedup();
            if flat.len() == 1 {
                return flat[0];
            }
            return self.intern_node(CanonNode::App {
                op: norm_op.into(),
                args: flat,
            });
        }

        // Commutative operators: sort children canonically
        if matches!(
            norm_op,
            "=" | "distinct" | "bvadd" | "bvmul" | "bvand" | "bvor" | "bvxor" | "fp.eq" | "+" | "*"
        ) {
            args.sort_unstable();
        }
        // `(ite c x x)` -> `x`
        if norm_op == "ite" && args.len() == 3 && args[1] == args[2] {
            return args[1];
        }
        self.intern_node(CanonNode::App {
            op: norm_op.into(),
            args,
        })
    }

    fn build_from_sexpr(
        &mut self,
        expr: &SExpr,
        defs: &BTreeMap<String, SExpr>,
        memo: &mut BTreeMap<String, TermId>,
        in_progress: &mut BTreeSet<String>,
        depth: usize,
    ) -> Result<TermId, String> {
        if depth > 256 {
            return Err("SMT term nesting depth exceeded".into());
        }
        match expr {
            SExpr::Atom(s) => {
                if let Some(&cached) = memo.get(s) {
                    return Ok(cached);
                }
                if let Some(rhs) = defs.get(s) {
                    if in_progress.insert(s.clone()) {
                        let id = self.build_from_sexpr(rhs, defs, memo, in_progress, depth + 1)?;
                        in_progress.remove(s);
                        memo.insert(s.clone(), id);
                        return Ok(id);
                    }
                    return Err("cyclic SMT definition".into());
                }
                Ok(self.atom(s.clone()))
            }
            SExpr::List(items) => {
                let Some(head) = items.first() else {
                    return Err("empty S-expression list".into());
                };
                match head {
                    SExpr::Atom(op) => {
                        // Treat `(_ ...)` bare indexed literals like `(_ +zero 8 24)` as compound atoms
                        if matches!(
                            op.as_str(),
                            "let" | "forall" | "exists" | "lambda" | "!" | "as" | "match"
                        ) {
                            return Err("unsupported SMT binder or annotation".into());
                        }
                        if op == "_" {
                            let mut parts = Vec::with_capacity(items.len());
                            for it in items {
                                match it {
                                    SExpr::Atom(a) => parts.push(a.clone()),
                                    _ => return Err("nested list inside indexed identifier".into()),
                                }
                            }
                            return Ok(self.intern_node(CanonNode::IndexedApp {
                                head: parts,
                                args: Vec::new(),
                            }));
                        }
                        let mut cargs = Vec::with_capacity(items.len().saturating_sub(1));
                        for a in &items[1..] {
                            cargs.push(self.build_from_sexpr(
                                a,
                                defs,
                                memo,
                                in_progress,
                                depth + 1,
                            )?);
                        }
                        Ok(self.app(op, cargs))
                    }
                    SExpr::List(indexed_head) => {
                        let mut head_atoms = Vec::with_capacity(indexed_head.len());
                        for it in indexed_head {
                            match it {
                                SExpr::Atom(a) => head_atoms.push(a.clone()),
                                _ => return Err("unsupported nested operator head".into()),
                            }
                        }
                        let mut cargs = Vec::with_capacity(items.len().saturating_sub(1));
                        for a in &items[1..] {
                            cargs.push(self.build_from_sexpr(
                                a,
                                defs,
                                memo,
                                in_progress,
                                depth + 1,
                            )?);
                        }
                        Ok(self.intern_node(CanonNode::IndexedApp {
                            head: head_atoms,
                            args: cargs,
                        }))
                    }
                }
            }
        }
    }

    fn collect_atoms(&self, roots: &[TermId], out: &mut BTreeSet<String>) {
        let mut visited = BTreeSet::new();
        let mut stack: Vec<TermId> = roots.to_vec();
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            if let Some(node) = self.nodes.get(id.0 as usize) {
                match node {
                    CanonNode::Atom(s) => {
                        out.insert(s.clone());
                    }
                    CanonNode::App { args, .. } | CanonNode::IndexedApp { args, .. } => {
                        stack.extend(args.iter().copied());
                    }
                }
            }
        }
    }

    fn substitute_all(
        &mut self,
        roots: &[TermId],
        subst: &BTreeMap<String, String>,
    ) -> Vec<TermId> {
        let mut memo = BTreeMap::new();
        roots
            .iter()
            .map(|&r| self.subst_inner(r, subst, &mut memo))
            .collect()
    }

    fn substitute(&mut self, root: TermId, subst: &BTreeMap<String, String>) -> TermId {
        let mut memo: BTreeMap<TermId, TermId> = BTreeMap::new();
        self.subst_inner(root, subst, &mut memo)
    }

    fn subst_inner(
        &mut self,
        id: TermId,
        subst: &BTreeMap<String, String>,
        memo: &mut BTreeMap<TermId, TermId>,
    ) -> TermId {
        if let Some(&cached) = memo.get(&id) {
            return cached;
        }
        let Some(node) = self.nodes.get(id.0 as usize).cloned() else {
            return id;
        };
        let mapped = match node {
            CanonNode::Atom(s) => {
                if let Some(repl) = subst.get(&s) {
                    self.atom(repl.clone())
                } else {
                    id
                }
            }
            CanonNode::App { op, args } => {
                let new_args: Vec<TermId> = args
                    .into_iter()
                    .map(|a| self.subst_inner(a, subst, memo))
                    .collect();
                self.app(&op, new_args)
            }
            CanonNode::IndexedApp { head, args } => {
                let new_args: Vec<TermId> = args
                    .into_iter()
                    .map(|a| self.subst_inner(a, subst, memo))
                    .collect();
                self.intern_node(CanonNode::IndexedApp {
                    head,
                    args: new_args,
                })
            }
        };
        memo.insert(id, mapped);
        mapped
    }

    fn obviously_false(&self, id: TermId) -> bool {
        match self.nodes.get(id.0 as usize) {
            Some(CanonNode::Atom(a)) => a == "false",
            Some(CanonNode::App { op, args }) if op == "not" => {
                matches!(args.as_slice(), [e] if matches!(self.nodes.get(e.0 as usize),
                    Some(CanonNode::App { op, args }) if op == "=" && args.len() >= 2 && args.windows(2).all(|p| p[0] == p[1])))
            }
            Some(CanonNode::App { op, args }) if op == "or" => {
                args.iter().all(|&n| self.obviously_false(n))
            }
            Some(CanonNode::App { op, args }) if op == "and" => {
                args.iter().any(|&n| self.obviously_false(n))
            }
            _ => false,
        }
    }

    fn flatten_conjunction(&self, ids: &[TermId]) -> Vec<TermId> {
        let mut out = Vec::new();
        let mut stack: Vec<TermId> = ids.to_vec();
        while let Some(id) = stack.pop() {
            match self.nodes.get(id.0 as usize) {
                Some(CanonNode::Atom(s)) if s == "true" => {}
                Some(CanonNode::App { op, args }) if op == "and" => {
                    stack.extend(args.iter().copied());
                }
                _ => out.push(id),
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

fn is_smt_literal_or_keyword(tok: &str) -> bool {
    matches!(
        tok,
        "true" | "false" | "RNE" | "RNA" | "RTP" | "RTN" | "RTZ"
    ) || tok.starts_with("#x")
        || tok.starts_with("#b")
        || tok.chars().all(|c| c.is_ascii_digit())
}

fn is_fresh_per_lane_opaque_symbol(tok: &str) -> bool {
    tok.starts_with("sh_ld_")
        || tok.starts_with("tex_")
        || tok.starts_with("deriv_")
        || tok.starts_with("wave_")
        || tok.starts_with("atomic_")
        || tok.starts_with("opaque_")
        || tok.starts_with("smp_")
}

fn extract_declared_consts(decls: &[String]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for d in decls {
        let t = d.trim();
        if let Some(rest) = t.strip_prefix("(declare-const ") {
            if let Some(name) = rest.split_whitespace().next() {
                out.insert(name.to_string());
            }
        }
    }
    out
}

/// Apply two-lane symmetry breaking with mandatory Admissibility Side-Condition pre-check!
///
/// - Automatically verifies that the ENTIRE query (both lanes' reachability predicates, access
///   addresses/expressions, access-pair relation, barrier guards, and attached `DomainContract`
///   constraints) is strictly invariant under exchanging `(tid_a, tid_b)`.
/// - Enables Crawford-Luks Lex-Leader workgroup axis normalization ONLY when `local_size` axes
///   match (`> 1`) AND the entire query is strictly invariant under the axis transposition(s).
/// - On ANY admissibility failure, records `admissible: false` with deterministic `rejection_reason`
///   and leaves `query` completely unmodified (never missing directional counterexamples!).
pub fn apply_2safety_symmetry_breaking(
    query: &mut SmtQuerySpec,
    ctx: &TwoSafetySymmetryContext,
) -> SymmetryQueryDecision {
    let mk_reject = |reason: String| SymmetryQueryDecision {
        pass_id: ctx.pass_id.clone(),
        check_id: ctx.check_id.clone(),
        query_id: query.query_id.clone(),
        admissible: false,
        thread_lex_applied: false,
        axis_perm_applied: false,
        axis_groups: Vec::new(),
        rejection_reason: Some(reason),
    };

    if let Some(reason) = ctx.unavailable {
        return mk_reject(reason.into());
    }
    if query.declarations.iter().any(|d| {
        !d.trim_start().starts_with("(declare-const ")
            && !d.trim_start().starts_with("(declare-fun ")
    }) {
        return mk_reject("unsupported_smt_declaration".into());
    }
    let declared = extract_declared_consts(&query.declarations);
    let Some((dag_defs, predicates)) = query.assertions.split_at_checked(ctx.dag_definitions)
    else {
        return mk_reject("invalid_definition_boundary".into());
    };
    let mut defs = BTreeMap::new();
    for d in dag_defs.iter().chain(&ctx.access_definitions) {
        let Ok(SExpr::List(items)) = parse_sexpr_iterative(d) else {
            return mk_reject("invalid_dag_definition".into());
        };
        let [SExpr::Atom(op), SExpr::Atom(lhs), rhs] = items.as_slice() else {
            return mk_reject("invalid_dag_definition".into());
        };
        if op != "="
            || ctx.tid_a.contains(lhs)
            || ctx.tid_b.contains(lhs)
            || defs
                .insert(lhs.clone(), rhs.clone())
                .is_some_and(|other| other != *rhs)
        {
            return mk_reject("conflicting_dag_definition".into());
        }
    }
    let mut arena = CanonTermArena::new();
    let mut memo = BTreeMap::new();
    let mut in_prog = BTreeSet::new();
    let mut normalize = |term: &str| {
        let expr = parse_sexpr_iterative(term)?;
        arena.build_from_sexpr(&expr, &defs, &mut memo, &mut in_prog, 0)
    };
    let mut raw_roots = Vec::new();
    for a in predicates {
        match normalize(a) {
            Ok(id) => raw_roots.push(id),
            Err(e) => return mk_reject(format!("normalize_error:{e}")),
        }
    }
    let query_roots = raw_roots.clone();
    let mut access_roots = Vec::new();
    for a in &ctx.access_terms {
        match normalize(a) {
            Ok(id) => {
                access_roots.push(id);
                raw_roots.push(id);
            }
            Err(e) => return mk_reject(format!("access_error:{e}")),
        }
    }
    let mut contract_roots = Vec::new();
    for a in &ctx.contract_assertions {
        match normalize(a) {
            Ok(id) => contract_roots.push(id),
            Err(e) => return mk_reject(format!("domain_contract_error:{e}")),
        }
    }
    let root_conjuncts = arena.flatten_conjunction(&raw_roots);
    if root_conjuncts.is_empty() {
        return mk_reject("empty_query_assertions".into());
    }

    // 4. Collect all free leaf symbols appearing in the expanded query
    let mut free_atoms = BTreeSet::new();
    arena.collect_atoms(&root_conjuncts, &mut free_atoms);
    let free_leaves: BTreeSet<String> = free_atoms
        .into_iter()
        .filter(|tok| !is_smt_literal_or_keyword(tok))
        .collect();

    // Verify at least one thread-pair symbol actually participates in the query
    let has_tid = ctx
        .tid_a
        .iter()
        .chain(ctx.tid_b.iter())
        .any(|t| free_leaves.contains(t));
    if !has_tid {
        return mk_reject("no_thread_id_symbols_in_query".into());
    }

    // Reject trivial single-thread workgroups (`[1, 1, 1]`) where `tid_a <_lex tid_b` is vacuous/empty
    if ctx.local_size[0]
        .saturating_mul(ctx.local_size[1])
        .saturating_mul(ctx.local_size[2])
        <= 1
    {
        return mk_reject("trivial_single_thread_workgroup".into());
    }

    // 5. Build thread-swap involution `sigma_{a <-> b}` and enforce fail-closed leaf audit
    let mut swap_ab: BTreeMap<String, String> = BTreeMap::new();
    for i in 0..3 {
        swap_ab.insert(ctx.tid_a[i].clone(), ctx.tid_b[i].clone());
        swap_ab.insert(ctx.tid_b[i].clone(), ctx.tid_a[i].clone());
    }
    for (a, b) in &ctx.explicit_pairs {
        swap_ab.insert(a.clone(), b.clone());
        swap_ab.insert(b.clone(), a.clone());
    }

    for leaf in &free_leaves {
        if swap_ab.contains_key(leaf) || ctx.uniform_symbols.contains(leaf) {
            continue;
        }
        if let Some(prefix) = leaf.strip_suffix("_a") {
            let twin = format!("{prefix}_b");
            if free_leaves.contains(&twin) {
                return mk_reject(format!("non_tid_paired_lane_symbol:{leaf}"));
            }
            return mk_reject(format!("unpaired_lane_symbol:{leaf}"));
        }
        if let Some(prefix) = leaf.strip_suffix("_b") {
            let twin = format!("{prefix}_a");
            if free_leaves.contains(&twin) {
                return mk_reject(format!("non_tid_paired_lane_symbol:{leaf}"));
            }
            return mk_reject(format!("unpaired_lane_symbol:{leaf}"));
        }
        if is_fresh_per_lane_opaque_symbol(leaf) {
            return mk_reject(format!("unpaired_per_lane_symbol:{leaf}"));
        }
    }

    // Also inspect attached DomainContract assertions individually for clear diagnostics!
    if !swap_ab
        .iter()
        .all(|(a, b)| a != b && swap_ab.get(b) == Some(a))
    {
        return mk_reject("non_bijective_lane_symbols".into());
    }
    if let [a, b] = access_roots.as_slice() {
        if arena.substitute(*a, &swap_ab) != *b || arena.substitute(*b, &swap_ab) != *a {
            return mk_reject("asymmetric_thread_pair_query:access_payload".into());
        }
    }
    if !ctx.contract_assertions.is_empty() {
        let c_flat = arena.flatten_conjunction(&contract_roots);
        let c_swapped: Vec<TermId> = arena.substitute_all(&c_flat, &swap_ab);
        let c_swapped_flat = arena.flatten_conjunction(&c_swapped);
        if c_flat != c_swapped_flat {
            return mk_reject("asymmetric_domain_contract:not_invariant_under_tid_swap".into());
        }
    }

    // 6. Whole-query multiset invariance check under `sigma_{a <-> b}`: `sigma(F) == F`!
    let swapped_roots: Vec<TermId> = arena.substitute_all(&root_conjuncts, &swap_ab);
    let swapped_conjuncts = arena.flatten_conjunction(&swapped_roots);
    if root_conjuncts != swapped_conjuncts {
        return mk_reject(
            "asymmetric_thread_pair_query:reachability_or_access_pair_not_invariant".into(),
        );
    }

    // 7. Thread-swap symmetry is ADMISSIBLE! Now check workgroup axis normalization invariance.
    // A strict lex leader cannot represent a singleton orbit on the diagonal.
    let diagonal: BTreeMap<_, _> = ctx
        .tid_b
        .iter()
        .cloned()
        .zip(ctx.tid_a.iter().cloned())
        .collect();
    if !query_roots.iter().any(|&r| {
        let diag = arena.substitute(r, &diagonal);
        arena.obviously_false(diag)
    }) {
        return mk_reject("equal_thread_pair_not_excluded".into());
    }
    let mut sym_axis_pairs: Vec<(usize, usize)> = Vec::new();
    for &(i, j) in &[(0usize, 1usize), (0, 2), (1, 2)] {
        if ctx.local_size[i] > 1 && ctx.local_size[i] == ctx.local_size[j] {
            // Only test axis swap if both axis symbols appear in the query (avoid vacuous unused-axis claims)
            let uses_i = free_leaves.contains(&ctx.tid_a[i]) || free_leaves.contains(&ctx.tid_b[i]);
            let uses_j = free_leaves.contains(&ctx.tid_a[j]) || free_leaves.contains(&ctx.tid_b[j]);
            if !uses_i || !uses_j {
                continue;
            }
            let mut perm_ij = BTreeMap::new();
            perm_ij.insert(ctx.tid_a[i].clone(), ctx.tid_a[j].clone());
            perm_ij.insert(ctx.tid_a[j].clone(), ctx.tid_a[i].clone());
            perm_ij.insert(ctx.tid_b[i].clone(), ctx.tid_b[j].clone());
            perm_ij.insert(ctx.tid_b[j].clone(), ctx.tid_b[i].clone());
            let perm_roots: Vec<TermId> = arena.substitute_all(&root_conjuncts, &perm_ij);
            let perm_conjuncts = arena.flatten_conjunction(&perm_roots);
            let perm_contract: Vec<_> = contract_roots
                .iter()
                .map(|&n| arena.substitute(n, &perm_ij))
                .collect();
            if access_roots
                .iter()
                .all(|&r| arena.substitute(r, &perm_ij) == r)
                && perm_conjuncts == root_conjuncts
                && arena.flatten_conjunction(&perm_contract)
                    == arena.flatten_conjunction(&contract_roots)
            {
                sym_axis_pairs.push((i, j));
            }
        }
    }

    // 8. Emit sound Crawford-Luks Lex-Leader symmetry-breaking predicates!
    // Ensure all active tid symbols are declared in `query.declarations` before asserting constraints.
    let active_axes: Vec<usize> = (0..3)
        .filter(|&i| {
            ctx.local_size[i] > 1
                || free_leaves.contains(&ctx.tid_a[i])
                || free_leaves.contains(&ctx.tid_b[i])
        })
        .collect();
    let axes = if active_axes.is_empty() {
        vec![0usize]
    } else {
        active_axes
    };
    for &ax in &axes {
        for sym in [&ctx.tid_a[ax], &ctx.tid_b[ax]] {
            if !declared.contains(sym)
                || !query
                    .declarations
                    .iter()
                    .any(|d| d.trim() == format!("(declare-const {sym} (_ BitVec 32))"))
            {
                return mk_reject("missing_thread_id_declaration".into());
            }
        }
    }

    // Strict thread-pair lexicographic order `tid_a <_lex tid_b` (valid because 2-Safety asserts `tid_a != tid_b`)
    let a_vec: Vec<&str> = axes.iter().map(|&i| ctx.tid_a[i].as_str()).collect();
    let b_vec: Vec<&str> = axes.iter().map(|&i| ctx.tid_b[i].as_str()).collect();
    query.assertions.push(lex_lt_tuple(&a_vec, &b_vec));

    // Axis normalization Crawford-Luks Lex-Leader constraints on `v = (ax, ay, az, bx, by, bz)`:
    // Require `v <=_lex g(v)` for EVERY non-identity group element `g` in `<sigma, axis_perms>`
    // so EVERY orbit has a guaranteed canonical representative (zero empty-orbit trap!).
    let mut axis_groups = Vec::new();
    let has_xy = sym_axis_pairs.contains(&(0, 1));
    let has_xz = sym_axis_pairs.contains(&(0, 2));
    let has_yz = sym_axis_pairs.contains(&(1, 2));

    let mut axis_perms: Vec<[usize; 3]> = Vec::new();
    if has_xy && has_yz && has_xz {
        axis_groups.push("xyz".to_string());
        // All 5 non-identity permutations of S_3
        axis_perms.extend([[1, 0, 2], [0, 2, 1], [2, 1, 0], [1, 2, 0], [2, 0, 1]]);
    } else if has_xy {
        axis_groups.push("xy".to_string());
        axis_perms.push([1, 0, 2]);
    } else if has_xz {
        axis_groups.push("xz".to_string());
        axis_perms.push([2, 1, 0]);
    } else if has_yz {
        axis_groups.push("yz".to_string());
        axis_perms.push([0, 2, 1]);
    }

    let axis_perm_applied = !axis_perms.is_empty();
    if axis_perm_applied {
        // Ensure every active axis coordinate symbol is declared, and project lex-leader tuples onto `axes`!
        let v_proj: Vec<&str> = axes
            .iter()
            .map(|&i| ctx.tid_a[i].as_str())
            .chain(axes.iter().map(|&i| ctx.tid_b[i].as_str()))
            .collect();
        for p in axis_perms {
            let g_pi: Vec<&str> = axes
                .iter()
                .map(|&i| ctx.tid_a[p[i]].as_str())
                .chain(axes.iter().map(|&i| ctx.tid_b[p[i]].as_str()))
                .collect();
            query.assertions.push(lex_le_tuple(&v_proj, &g_pi));
            let g_pi_sig: Vec<&str> = axes
                .iter()
                .map(|&i| ctx.tid_b[p[i]].as_str())
                .chain(axes.iter().map(|&i| ctx.tid_a[p[i]].as_str()))
                .collect();
            query.assertions.push(lex_le_tuple(&v_proj, &g_pi_sig));
        }
    }

    // Recompute query logic just in case (stays QF_BV / QF_BVFP cleanly)
    let mut combined = String::new();
    for d in &query.declarations {
        combined.push_str(d);
        combined.push('\n');
    }
    for a in &query.assertions {
        combined.push_str(a);
        combined.push('\n');
    }
    query.logic = sv_smt::infer_smt2_logic(&combined);

    SymmetryQueryDecision {
        pass_id: ctx.pass_id.clone(),
        check_id: ctx.check_id.clone(),
        query_id: query.query_id.clone(),
        admissible: true,
        thread_lex_applied: true,
        axis_perm_applied,
        axis_groups,
        rejection_reason: None,
    }
}

/// Generate portable QF_BV strict lexicographic comparison `lhs <_lex rhs`.
fn lex_lt_tuple(lhs: &[&str], rhs: &[&str]) -> String {
    let mut acc = "false".to_string();
    for (&a, &b) in lhs.iter().zip(rhs.iter()).rev() {
        if a == b {
            continue;
        }
        if acc == "false" {
            acc = format!("(bvult {a} {b})");
        } else {
            acc = format!("(or (bvult {a} {b}) (and (= {a} {b}) {acc}))");
        }
    }
    acc
}

/// Generate portable QF_BV non-strict lexicographic comparison `lhs <=_lex rhs`.
fn lex_le_tuple(lhs: &[&str], rhs: &[&str]) -> String {
    let mut acc = "true".to_string();
    for (&a, &b) in lhs.iter().zip(rhs.iter()).rev() {
        if a == b {
            continue;
        }
        if acc == "true" {
            acc = format!("(bvule {a} {b})");
        } else {
            acc = format!("(or (bvult {a} {b}) (and (= {a} {b}) {acc}))");
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_query_is_admissible_and_asymmetric_directional_query_is_rejected() {
        // 1. Symmetric 1D shared race: `tid_x_a != tid_x_b && idx_a == idx_b`
        let mut sym_q = SmtQuerySpec::new(
            "q_sym",
            "pass3",
            "pass3.race.shared",
            "u_sym",
            vec![
                "(declare-const tid_x_a (_ BitVec 32))".into(),
                "(declare-const tid_x_b (_ BitVec 32))".into(),
            ],
            vec![
                "(bvult tid_x_a #x00000040)".into(),
                "(bvult tid_x_b #x00000040)".into(),
                "(distinct tid_x_a tid_x_b)".into(),
                "(= (bvand tid_x_a #x00000007) (bvand tid_x_b #x00000007))".into(),
            ],
        );
        let ctx = TwoSafetySymmetryContext::core_ir("pass3", "pass3.race.shared", [64, 1, 1]);
        let dec = apply_2safety_symmetry_breaking(&mut sym_q, &ctx);
        assert!(dec.admissible);
        assert!(dec.thread_lex_applied);
        assert!(!dec.axis_perm_applied);
        assert!(sym_q
            .assertions
            .iter()
            .any(|a| a == "(bvult tid_x_a tid_x_b)"));

        // 2. Directional race ONLY triggered when `tid_x_a > tid_x_b` (tid_x_a == 5, tid_x_b == 2)!
        let mut asym_q = SmtQuerySpec::new(
            "q_asym",
            "pass3",
            "pass3.race.shared",
            "u_asym",
            vec![
                "(declare-const tid_x_a (_ BitVec 32))".into(),
                "(declare-const tid_x_b (_ BitVec 32))".into(),
            ],
            vec![
                "(bvult tid_x_a #x00000040)".into(),
                "(bvult tid_x_b #x00000040)".into(),
                "(distinct tid_x_a tid_x_b)".into(),
                "(= tid_x_a #x00000005)".into(),
                "(= tid_x_b #x00000002)".into(),
            ],
        );
        let orig_len = asym_q.assertions.len();
        let dec2 = apply_2safety_symmetry_breaking(&mut asym_q, &ctx);
        assert!(!dec2.admissible);
        assert!(!dec2.thread_lex_applied);
        assert!(dec2.rejection_reason.is_some());
        assert_eq!(asym_q.assertions.len(), orig_len);
    }

    #[test]
    fn symmetric_2d_enables_crawford_luks_and_tid_x_branch_rejects_axis_perm() {
        // Symmetric 2D: `(tid_x_a + tid_y_a) == (tid_x_b + tid_y_b)` on [4, 4, 1]
        let mut q_2d = SmtQuerySpec::new(
            "q_2d",
            "pass3",
            "pass3.race.shared",
            "u_2d",
            vec![
                "(declare-const tid_x_a (_ BitVec 32))".into(),
                "(declare-const tid_y_a (_ BitVec 32))".into(),
                "(declare-const tid_x_b (_ BitVec 32))".into(),
                "(declare-const tid_y_b (_ BitVec 32))".into(),
            ],
            vec![
                "(bvult tid_x_a #x00000004)".into(),
                "(bvult tid_y_a #x00000004)".into(),
                "(bvult tid_x_b #x00000004)".into(),
                "(bvult tid_y_b #x00000004)".into(),
                "(or (distinct tid_x_a tid_x_b) (distinct tid_y_a tid_y_b))".into(),
                "(= (bvadd tid_x_a tid_y_a) (bvadd tid_x_b tid_y_b))".into(),
            ],
        );
        let ctx = TwoSafetySymmetryContext::core_ir("pass3", "pass3.race.shared", [4, 4, 1]);
        let dec = apply_2safety_symmetry_breaking(&mut q_2d, &ctx);
        assert!(dec.admissible);
        assert!(dec.thread_lex_applied);
        assert!(dec.axis_perm_applied);
        assert_eq!(dec.axis_groups, vec!["xy".to_string()]);

        // Asymmetric `if (tid.x == 2)` breaks x <-> y symmetry -> axis_perm MUST be false!
        let mut q_tidx = SmtQuerySpec::new(
            "q_tidx",
            "pass3",
            "pass3.race.shared",
            "u_tidx",
            vec![
                "(declare-const tid_x_a (_ BitVec 32))".into(),
                "(declare-const tid_y_a (_ BitVec 32))".into(),
                "(declare-const tid_x_b (_ BitVec 32))".into(),
                "(declare-const tid_y_b (_ BitVec 32))".into(),
            ],
            vec![
                "(bvult tid_x_a #x00000004)".into(),
                "(bvult tid_y_a #x00000004)".into(),
                "(bvult tid_x_b #x00000004)".into(),
                "(bvult tid_y_b #x00000004)".into(),
                "(or (distinct tid_x_a tid_x_b) (distinct tid_y_a tid_y_b))".into(),
                "(= tid_x_a #x00000002)".into(),
                "(= tid_x_b #x00000002)".into(),
            ],
        );
        let dec_tidx = apply_2safety_symmetry_breaking(&mut q_tidx, &ctx);
        assert!(dec_tidx.admissible); // still symmetric under a <-> b
        assert!(dec_tidx.thread_lex_applied);
        assert!(!dec_tidx.axis_perm_applied); // MUST reject x <-> y!
    }

    #[test]
    fn asymmetric_domain_contract_on_tid1_is_rejected() {
        let mut q = SmtQuerySpec::new(
            "q_dc",
            "pass3",
            "pass3.race.shared",
            "u_dc",
            vec![
                "(declare-const tid_x_a (_ BitVec 32))".into(),
                "(declare-const tid_x_b (_ BitVec 32))".into(),
            ],
            vec![
                "(bvult tid_x_a #x00000008)".into(),
                "(bvult tid_x_b #x00000008)".into(),
                "(distinct tid_x_a tid_x_b)".into(),
                "(= tid_x_a #x00000005)".into(),
            ],
        );
        let ctx = TwoSafetySymmetryContext::core_ir("pass3", "pass3.race.shared", [8, 1, 1])
            .with_contract_assertions(vec!["(= tid_x_a #x00000005)".into()]);
        let dec = apply_2safety_symmetry_breaking(&mut q, &ctx);
        assert!(!dec.admissible);
        assert!(dec
            .rejection_reason
            .as_deref()
            .is_some_and(|r| r.contains("asymmetric_domain_contract")));
    }
    #[test]
    fn raw_equality_diagonal_and_declaration_bodies_fail_closed() {
        let declarations: Vec<_> = ["tid_x_a", "tid_x_b", "input"]
            .iter()
            .map(|s| format!("(declare-const {s} (_ BitVec 32))"))
            .collect();
        let ctx = TwoSafetySymmetryContext::core_ir("pass3", "race", [8, 1, 1]);
        for clauses in [
            vec!["(= tid_x_a tid_x_b)"],
            vec![
                "(distinct tid_x_a tid_x_b)",
                "(= input (ite (= tid_x_a #x00000005) input (bvnot input)))",
            ],
            vec![
                "(distinct tid_x_a tid_x_b)",
                "(let ((x tid_x_a)) (= x #x00000005))",
            ],
        ] {
            let mut q = SmtQuerySpec::new(
                "q",
                "pass3",
                "race",
                "unit",
                declarations.clone(),
                clauses.iter().map(ToString::to_string).collect(),
            );
            let before = q.core_script();
            assert!(!apply_2safety_symmetry_breaking(&mut q, &ctx).admissible);
            assert_eq!(before, q.core_script());
        }
        let mut q = SmtQuerySpec::new(
            "q",
            "pass3",
            "race",
            "unit",
            declarations,
            vec!["(distinct tid_x_a tid_x_b)".into()],
        );
        q.declarations
            .push("(define-fun side () Bool (= tid_x_a #x00000005))".into());
        assert!(!apply_2safety_symmetry_breaking(&mut q, &ctx).admissible);
        q.declarations.pop();
        assert!(
            !apply_2safety_symmetry_breaking(
                &mut q,
                &ctx.with_contract_assertions(vec!["(".into()])
            )
            .admissible
        );
    }

    #[test]
    fn axis_specific_raw_contract_and_value_prevent_axis_leader() {
        let names = ["tid_x_a", "tid_y_a", "tid_x_b", "tid_y_b"];
        let mut dag = SmtDag::new();
        let nodes = names.map(|s| dag.declare_const(s, sv_smt::SmtSort::Bv(32)));
        let mut base = SmtQuerySpec::new(
            "q",
            "pass3",
            "race",
            "unit",
            names
                .map(|s| format!("(declare-const {s} (_ BitVec 32))"))
                .to_vec(),
            vec!["(or (distinct tid_x_a tid_x_b) (distinct tid_y_a tid_y_b))".into()],
        );
        let ctx = TwoSafetySymmetryContext::core_ir("pass3", "race", [8, 8, 1]);
        for c in [
            ctx.clone()
                .with_contract_assertions(vec!["(= tid_x_a tid_x_b)".into()]),
            ctx.clone().with_access_pair(&dag, &[nodes[0]], &[nodes[2]]),
        ] {
            let decision = apply_2safety_symmetry_breaking(&mut base.clone(), &c);
            assert!(decision.thread_lex_applied && !decision.axis_perm_applied);
        }
        let c = ctx.with_access_pair(&dag, &[nodes[0]], &[nodes[3]]);
        assert!(!apply_2safety_symmetry_breaking(&mut base, &c).admissible);
    }

    #[test]
    fn coalescing_keeps_values_members_and_conditional_barrier_positions() {
        let mut dag = SmtDag::new();
        let zero = dag.lit_bv(0, 32);
        let one = dag.lit_bv(1, 32);
        let reach = dag.lit_bool(true);
        let a = SharedAccessEvent {
            shared_id: "sm".into(),
            shared_name: "sm".into(),
            element_count: Some(4),
            byte_layout: None,
            is_write: true,
            is_atomic: false,
            index_node: zero,
            values: vec![zero],
            members: vec![0],
            reach_node: reach,
            epoch: 0,
            provenance: vec![],
        };
        let mut b = a.clone();
        b.values = vec![one];
        let mut c = a.clone();
        c.members = vec![1];
        let mut read = a.clone();
        read.is_write = false;
        let (sites, removed) = coalesce_symmetric_shared_accesses(
            &[a.clone(), a.clone(), b, c, read, a],
            &[(5, reach)],
        );
        assert_eq!(removed, 1);
        assert_eq!(
            sites.iter().map(|(_, i)| *i).collect::<Vec<_>>(),
            [0, 2, 3, 4, 5]
        );
    }
}
