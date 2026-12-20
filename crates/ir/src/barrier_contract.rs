use crate::canonical_json::sha256_canonical_json;
use crate::contract::glob_matches;
use crate::core_ir::{CoreSsaIr, IrBlock, IrOp, StructuredControl};
use crate::error::IrError;
use serde::{Deserialize, Serialize};

use std::collections::{BTreeMap, BTreeSet};

pub const BARRIER_CONTRACT_SCHEMA_VERSION: &str = "barrier_contract.v1";

pub fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

pub fn lcm_u64(a: u64, b: u64) -> Option<u64> {
    if a == 0 || b == 0 {
        return None;
    }
    let mut x = a;
    let mut y = b;
    while y != 0 {
        let r = x % y;
        x = y;
        y = r;
    }
    (a / x).checked_mul(b)
}

/// Exact normalized rational fractional permission `num / den` with `0 < num <= den`.
/// - `num == den` (normalized `1/1`): exclusive read/write permission (`π = 1`).
/// - `0 < num < den`: shared read-only permission (`0 < π < 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PermFraction {
    pub num: u32,
    pub den: u32,
}

impl PermFraction {
    pub fn new(num: u32, den: u32) -> Result<Self, IrError> {
        if den == 0 || num == 0 || num > den {
            return Err(IrError::ContractExpr(format!(
                "invalid fractional permission {num}/{den} (must satisfy 0 < num <= den)"
            )));
        }
        let g = gcd_u32(num, den);
        Ok(Self {
            num: num / g,
            den: den / g,
        })
    }

    pub const fn full() -> Self {
        Self { num: 1, den: 1 }
    }

    pub const fn is_exclusive_write(self) -> bool {
        self.num == self.den
    }

    pub const fn is_shared_read(self) -> bool {
        self.num > 0 && self.num < self.den
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PermFractionSpec {
    Full,
    Rational {
        num: u32,
        den: u32,
    },
    InvGroupSize {
        #[serde(default = "default_one_u32")]
        mul: u32,
    },
}

fn default_one_u32() -> u32 {
    1
}

impl PermFractionSpec {
    pub fn validate(&self) -> Result<(), IrError> {
        match *self {
            PermFractionSpec::Full => Ok(()),
            PermFractionSpec::Rational { num, den } => {
                let _ = PermFraction::new(num, den)?;
                Ok(())
            }
            PermFractionSpec::InvGroupSize { mul } => {
                if mul == 0 {
                    return Err(IrError::ContractExpr(
                        "inv_group_size multiplier must be >= 1".into(),
                    ));
                }
                Ok(())
            }
        }
    }

    pub fn resolve(&self, group_size: u32) -> Result<PermFraction, IrError> {
        match *self {
            PermFractionSpec::Full => Ok(PermFraction::full()),
            PermFractionSpec::Rational { num, den } => PermFraction::new(num, den),
            PermFractionSpec::InvGroupSize { mul } => {
                if group_size == 0 || mul == 0 || mul > group_size {
                    return Err(IrError::ContractExpr(format!(
                        "cannot resolve {mul}/group_size for group_size={group_size}"
                    )));
                }
                PermFraction::new(mul, group_size)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermBinOp {
    Add,
    Sub,
    Mul,
    UDiv,
    UMod,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    LShr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermCmpOp {
    Eq,
    Ne,
    ULt,
    ULe,
    UGt,
    UGe,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PermExpr {
    Const(u32),
    TidX,
    TidY,
    TidZ,
    FlatTid,
    LocalSizeX,
    LocalSizeY,
    LocalSizeZ,
    GroupSize,
    LoopIter(usize),
    BitNot(Box<PermExpr>),
    Binary {
        op: PermBinOp,
        lhs: Box<PermExpr>,
        rhs: Box<PermExpr>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PermBoolExpr {
    True,
    False,
    Not(Box<PermBoolExpr>),
    And(Box<PermBoolExpr>, Box<PermBoolExpr>),
    Or(Box<PermBoolExpr>, Box<PermBoolExpr>),
    Cmp {
        op: PermCmpOp,
        lhs: PermExpr,
        rhs: PermExpr,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PermSmtEnv {
    pub tid_x: String,
    pub tid_y: String,
    pub tid_z: String,
    pub local_size: [u32; 3],
    pub loop_iters: Vec<String>,
}

impl PermSmtEnv {
    pub fn flat_tid_smt2(&self) -> String {
        let [lx, ly, _] = self.local_size;
        if ly <= 1 && self.local_size[2] <= 1 {
            return self.tid_x.clone();
        }
        let lxy = u64::from(lx).saturating_mul(u64::from(ly)) as u32;
        format!(
            "(bvadd (bvadd {} (bvmul {} #x{lx:08x})) (bvmul {} #x{lxy:08x}))",
            self.tid_x, self.tid_y, self.tid_z
        )
    }
}

pub fn compile_perm_expr_to_smt2(expr: &PermExpr, env: &PermSmtEnv) -> Result<String, IrError> {
    match expr {
        PermExpr::Const(v) => Ok(format!("#x{v:08x}")),
        PermExpr::TidX => Ok(env.tid_x.clone()),
        PermExpr::TidY => Ok(env.tid_y.clone()),
        PermExpr::TidZ => Ok(env.tid_z.clone()),
        PermExpr::FlatTid => Ok(env.flat_tid_smt2()),
        PermExpr::LocalSizeX => Ok(format!("#x{:08x}", env.local_size[0])),
        PermExpr::LocalSizeY => Ok(format!("#x{:08x}", env.local_size[1])),
        PermExpr::LocalSizeZ => Ok(format!("#x{:08x}", env.local_size[2])),
        PermExpr::GroupSize => {
            let g = u64::from(env.local_size[0])
                .saturating_mul(u64::from(env.local_size[1]))
                .saturating_mul(u64::from(env.local_size[2])) as u32;
            Ok(format!("#x{g:08x}"))
        }
        PermExpr::LoopIter(idx) => env.loop_iters.get(*idx).cloned().ok_or_else(|| {
            IrError::ContractExpr(format!(
                "permission expression references iter{idx}, but enclosing loop depth is {}",
                env.loop_iters.len()
            ))
        }),
        PermExpr::BitNot(inner) => Ok(format!(
            "(bvnot {})",
            compile_perm_expr_to_smt2(inner, env)?
        )),
        PermExpr::Binary { op, lhs, rhs } => {
            let l = compile_perm_expr_to_smt2(lhs, env)?;
            let r = compile_perm_expr_to_smt2(rhs, env)?;
            let smt_op = match op {
                PermBinOp::Add => "bvadd",
                PermBinOp::Sub => "bvsub",
                PermBinOp::Mul => "bvmul",
                PermBinOp::UDiv => "bvudiv",
                PermBinOp::UMod => "bvurem",
                PermBinOp::BitAnd => "bvand",
                PermBinOp::BitOr => "bvor",
                PermBinOp::BitXor => "bvxor",
                PermBinOp::Shl => "bvshl",
                PermBinOp::LShr => "bvlshr",
            };
            Ok(format!("({smt_op} {l} {r})"))
        }
    }
}

pub fn compile_perm_bool_to_smt2(expr: &PermBoolExpr, env: &PermSmtEnv) -> Result<String, IrError> {
    match expr {
        PermBoolExpr::True => Ok("true".to_string()),
        PermBoolExpr::False => Ok("false".to_string()),
        PermBoolExpr::Not(inner) => Ok(format!("(not {})", compile_perm_bool_to_smt2(inner, env)?)),
        PermBoolExpr::And(a, b) => Ok(format!(
            "(and {} {})",
            compile_perm_bool_to_smt2(a, env)?,
            compile_perm_bool_to_smt2(b, env)?
        )),
        PermBoolExpr::Or(a, b) => Ok(format!(
            "(or {} {})",
            compile_perm_bool_to_smt2(a, env)?,
            compile_perm_bool_to_smt2(b, env)?
        )),
        PermBoolExpr::Cmp { op, lhs, rhs } => {
            let l = compile_perm_expr_to_smt2(lhs, env)?;
            let r = compile_perm_expr_to_smt2(rhs, env)?;
            match op {
                PermCmpOp::Eq => Ok(format!("(= {l} {r})")),
                PermCmpOp::Ne => Ok(format!("(distinct {l} {r})")),
                PermCmpOp::ULt => Ok(format!("(bvult {l} {r})")),
                PermCmpOp::ULe => Ok(format!("(bvule {l} {r})")),
                PermCmpOp::UGt => Ok(format!("(bvugt {l} {r})")),
                PermCmpOp::UGe => Ok(format!("(bvuge {l} {r})")),
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PermFootprintSpec {
    Single {
        index: String,
    },
    Range {
        base: String,
        count: u32,
        #[serde(default = "default_one_u32")]
        stride: u32,
    },
    AllSlots,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermGrantSpec {
    pub shared: String,
    pub footprint: PermFootprintSpec,
    pub fraction: PermFractionSpec,
    #[serde(default)]
    pub guard: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BarrierAnchor {
    pub anchor_id: String,
    #[serde(default)]
    pub block_id: Option<String>,
    #[serde(default)]
    pub barrier_ordinal: Option<usize>,
    #[serde(default)]
    pub source_file: Option<String>,
    #[serde(default)]
    pub source_line: Option<u32>,
    #[serde(default)]
    pub loop_depth: Option<u32>,
}

impl BarrierAnchor {
    pub fn has_any_locator(&self) -> bool {
        self.block_id.is_some() || self.barrier_ordinal.is_some() || self.source_line.is_some()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BarrierRedistributionRule {
    pub anchor: BarrierAnchor,
    #[serde(default)]
    pub pre_permissions: Vec<PermGrantSpec>,
    #[serde(default)]
    pub post_permissions: Vec<PermGrantSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BarrierContractSourceKind {
    #[default]
    Json,
    ShaderComment,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BarrierContractSet {
    pub schema_version: String,
    pub contract_id: String,
    pub unit_match: String,
    #[serde(default)]
    pub expected_ir_sha256: Option<String>,
    #[serde(default)]
    pub expected_artifact_sha256: Option<String>,
    #[serde(default)]
    pub entry_point: Option<String>,
    #[serde(default)]
    pub local_size: Option<[u32; 3]>,
    #[serde(default)]
    pub source_kind: BarrierContractSourceKind,
    #[serde(default)]
    pub entry_permissions: Vec<PermGrantSpec>,
    #[serde(default)]
    pub barriers: Vec<BarrierRedistributionRule>,
}

impl BarrierContractSet {
    pub fn canonical_sha256(&self) -> Result<String, IrError> {
        sha256_canonical_json(self)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticBarrierSite {
    pub static_ordinal: usize,
    pub block_id: String,
    pub inst_index: usize,
    pub is_control_barrier: bool,
    pub exec_scope: String,
    pub mem_scope: String,
    pub semantics: u32,
    pub loop_depth: u32,
    pub source_locations: Vec<(String, u32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundBarrierRule {
    pub static_ordinal: usize,
    pub block_id: String,
    pub inst_index: usize,
    pub rule: BarrierRedistributionRule,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundBarrierContract {
    pub contract_id: String,
    pub source_kind: BarrierContractSourceKind,
    pub entry_permissions: Vec<PermGrantSpec>,
    /// Map from static barrier ordinal -> bound redistribution rule.
    pub by_ordinal: BTreeMap<usize, BoundBarrierRule>,
    /// Map from shared symbol name/id in contract -> canonical CoreSsaIr shared_id.
    pub shared_id_map: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarrierAnchorMismatch {
    pub anchor_id: String,
    pub reason: String,
}

impl std::fmt::Display for BarrierAnchorMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "anchor '{}': {}", self.anchor_id, self.reason)
    }
}

pub fn parse_and_validate_barrier_contract_json(
    json_str: &str,
) -> Result<BarrierContractSet, IrError> {
    let mut set: BarrierContractSet = serde_json::from_str(json_str)?;
    set.source_kind = BarrierContractSourceKind::Json;
    validate_barrier_contract(&set)?;
    Ok(set)
}

pub fn validate_barrier_contract(set: &BarrierContractSet) -> Result<(), IrError> {
    if set.schema_version != BARRIER_CONTRACT_SCHEMA_VERSION {
        return Err(IrError::Schema(format!(
            "expected schema_version '{}', got '{}'",
            BARRIER_CONTRACT_SCHEMA_VERSION, set.schema_version
        )));
    }
    if set.contract_id.trim().is_empty() {
        return Err(IrError::Schema(
            "barrier contract_id must be non-empty".into(),
        ));
    }
    if set.unit_match.trim().is_empty() {
        return Err(IrError::Schema(
            "barrier contract unit_match must be non-empty".into(),
        ));
    }
    for digest in [&set.expected_ir_sha256, &set.expected_artifact_sha256]
        .into_iter()
        .flatten()
    {
        if !crate::is_valid_sha256_hex(digest) {
            return Err(IrError::Schema(
                "expected content hash must be a 64-hex SHA-256".into(),
            ));
        }
    }
    if let Some(ls) = set.local_size {
        if ls.contains(&0) {
            return Err(IrError::Schema(
                "barrier contract local_size axes must be >= 1".into(),
            ));
        }
    }
    for grant in &set.entry_permissions {
        validate_perm_grant(grant)?;
    }
    let mut seen_anchors = BTreeSet::new();
    for rule in &set.barriers {
        if rule.anchor.anchor_id.trim().is_empty() {
            return Err(IrError::Schema(
                "barrier anchor_id must be non-empty".into(),
            ));
        }
        if !seen_anchors.insert(rule.anchor.anchor_id.clone()) {
            return Err(IrError::Schema(format!(
                "duplicate barrier anchor_id '{}'",
                rule.anchor.anchor_id
            )));
        }
        if !rule.anchor.has_any_locator() {
            return Err(IrError::Schema(format!(
                "barrier anchor '{}' must specify at least one locator (block_id, barrier_ordinal, or source_line)",
                rule.anchor.anchor_id
            )));
        }
        if rule.pre_permissions.is_empty() && rule.post_permissions.is_empty() {
            return Err(IrError::Schema(format!(
                "barrier anchor '{}' must specify pre_permissions and/or post_permissions",
                rule.anchor.anchor_id
            )));
        }
        for g in &rule.pre_permissions {
            validate_perm_grant(g)?;
        }
        for g in &rule.post_permissions {
            validate_perm_grant(g)?;
        }
    }
    Ok(())
}

fn validate_perm_grant(grant: &PermGrantSpec) -> Result<(), IrError> {
    if grant.shared.trim().is_empty() {
        return Err(IrError::Schema(
            "permission grant shared memory name must be non-empty".into(),
        ));
    }
    grant.fraction.validate()?;
    match &grant.footprint {
        PermFootprintSpec::Single { index } => {
            let _ = parse_perm_expr(index)?;
        }
        PermFootprintSpec::Range {
            base,
            count,
            stride,
        } => {
            let _ = parse_perm_expr(base)?;
            if *count == 0 || *count > 64 {
                return Err(IrError::ContractExpr(format!(
                    "permission range count must be in 1..=64, got {count}"
                )));
            }
            if *stride == 0 {
                return Err(IrError::ContractExpr(
                    "permission range stride must be >= 1".into(),
                ));
            }
        }
        PermFootprintSpec::AllSlots => {}
    }
    if let Some(guard) = &grant.guard {
        let _ = parse_perm_bool_expr(guard)?;
    }
    Ok(())
}

/// Compute static loop nesting depth per basic block in the entry function.
fn compute_block_loop_depths(blocks: &[IrBlock]) -> BTreeMap<String, u32> {
    let mut depths: BTreeMap<String, u32> = blocks.iter().map(|b| (b.id.clone(), 0)).collect();
    let mut preds: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for b in blocks {
        preds.entry(b.id.as_str()).or_default();
    }
    for b in blocks {
        for tgt in b.terminator.targets() {
            preds.entry(tgt).or_default().insert(b.id.as_str());
        }
    }

    for hdr in blocks {
        let Some(StructuredControl::LoopMerge {
            merge_block,
            continue_block,
            ..
        }) = &hdr.structured_control
        else {
            continue;
        };
        let mut in_loop: BTreeSet<&str> = BTreeSet::new();
        in_loop.insert(hdr.id.as_str());
        let mut stack: Vec<&str> = Vec::new();
        if continue_block != &hdr.id && continue_block != merge_block {
            in_loop.insert(continue_block.as_str());
            stack.push(continue_block.as_str());
        }
        // Also seed from all backedge predecessors of hdr that are dominated by continue_block
        if let Some(hdr_preds) = preds.get(hdr.id.as_str()) {
            for &p in hdr_preds {
                if p != hdr.id.as_str() && p != merge_block.as_str() && in_loop.insert(p) {
                    stack.push(p);
                }
            }
        }
        while let Some(cur) = stack.pop() {
            if let Some(ps) = preds.get(cur) {
                for &p in ps {
                    if p != merge_block.as_str() && in_loop.insert(p) {
                        stack.push(p);
                    }
                }
            }
        }
        // Only count blocks that are actually reachable from hdr without passing through merge_block
        let block_map: BTreeMap<&str, &IrBlock> =
            blocks.iter().map(|b| (b.id.as_str(), b)).collect();
        let mut fwd_reach = BTreeSet::new();
        let mut fstack = vec![hdr.id.as_str()];
        while let Some(cur) = fstack.pop() {
            if cur == merge_block.as_str() || !fwd_reach.insert(cur) {
                continue;
            }
            if let Some(blk) = block_map.get(cur) {
                for tgt in blk.terminator.targets() {
                    if tgt != merge_block.as_str() {
                        fstack.push(tgt);
                    }
                }
            }
        }
        for b_id in in_loop.intersection(&fwd_reach) {
            if let Some(d) = depths.get_mut(*b_id) {
                *d = d.saturating_add(1);
            }
        }
    }
    depths
}

pub fn enumerate_static_barriers(ir: &CoreSsaIr) -> Vec<StaticBarrierSite> {
    let Some(entry) = ir.entry_function() else {
        return Vec::new();
    };
    let depths = compute_block_loop_depths(&entry.blocks);
    let mut sites = Vec::new();
    let mut ordinal = 0usize;
    for blk in &entry.blocks {
        let loop_depth = depths.get(&blk.id).copied().unwrap_or(0);
        for (inst_index, inst) in blk.instructions.iter().enumerate() {
            let (is_control, exec_scope, mem_scope, semantics) = match &inst.op {
                IrOp::ControlBarrier {
                    exec_scope,
                    mem_scope,
                    semantics,
                } => (true, exec_scope.clone(), mem_scope.clone(), *semantics),
                IrOp::MemoryBarrier {
                    mem_scope,
                    semantics,
                } => (false, String::new(), mem_scope.clone(), *semantics),
                _ => continue,
            };
            let mut source_locations = Vec::new();
            if let Some(pid) = inst.provenance_id.as_deref() {
                if let Some(p) = ir.provenance_by_id(pid) {
                    if p.line > 0 {
                        source_locations.push((p.file.replace('\\', "/"), p.line));
                    }
                }
            }
            sites.push(StaticBarrierSite {
                static_ordinal: ordinal,
                block_id: blk.id.clone(),
                inst_index,
                is_control_barrier: is_control,
                exec_scope,
                mem_scope,
                semantics,
                loop_depth,
                source_locations,
            });
            ordinal += 1;
        }
    }
    sites
}

fn source_file_matches(expected: &str, actual: &str) -> bool {
    let exp = expected.replace('\\', "/").to_ascii_lowercase();
    let act = actual.replace('\\', "/").to_ascii_lowercase();
    act == exp || act.ends_with(&format!("/{exp}"))
}

pub fn bind_barrier_contract_to_ir(
    ir: &CoreSsaIr,
    contract: &BarrierContractSet,
) -> Result<BoundBarrierContract, BarrierAnchorMismatch> {
    validate_barrier_contract(contract).map_err(|e| BarrierAnchorMismatch {
        anchor_id: contract.contract_id.clone(),
        reason: e.to_string(),
    })?;
    if !glob_matches(&contract.unit_match, &ir.unit_id) {
        return Err(BarrierAnchorMismatch {
            anchor_id: contract.contract_id.clone(),
            reason: format!(
                "shader unit_id '{}' does not match contract unit_match '{}'",
                ir.unit_id, contract.unit_match
            ),
        });
    }
    if let Some(ep) = &contract.entry_point {
        if ep != &ir.execution_model.entry_point {
            return Err(BarrierAnchorMismatch {
                anchor_id: contract.contract_id.clone(),
                reason: format!(
                    "entry_point mismatch: shader has '{}', contract expects '{ep}'",
                    ir.execution_model.entry_point
                ),
            });
        }
    }
    if let Some(ls) = contract.local_size {
        if ir.execution_model.local_size != Some(ls) {
            return Err(BarrierAnchorMismatch {
                anchor_id: contract.contract_id.clone(),
                reason: format!(
                    "local_size mismatch: shader has {:?}, contract expects {:?}",
                    ir.execution_model.local_size, ls
                ),
            });
        }
    }
    if let Some(exp_art) = &contract.expected_artifact_sha256 {
        if !exp_art.eq_ignore_ascii_case(&ir.producer.artifact_sha256) {
            return Err(BarrierAnchorMismatch {
                anchor_id: contract.contract_id.clone(),
                reason: format!(
                    "artifact_sha256 mismatch: shader has '{}', contract expects '{exp_art}'",
                    ir.producer.artifact_sha256
                ),
            });
        }
    }
    if let Some(exp_ir) = &contract.expected_ir_sha256 {
        let actual_ir = ir.canonical_sha256().map_err(|e| BarrierAnchorMismatch {
            anchor_id: contract.contract_id.clone(),
            reason: format!("cannot hash bound IR: {e}"),
        })?;
        if !exp_ir.eq_ignore_ascii_case(&actual_ir) {
            return Err(BarrierAnchorMismatch {
                anchor_id: contract.contract_id.clone(),
                reason: format!(
                    "ir_sha256 mismatch: shader has '{actual_ir}', contract expects '{exp_ir}'"
                ),
            });
        }
    }

    // Resolve and verify every referenced shared memory symbol
    let mut shared_id_map = BTreeMap::new();
    let resolve_shared = |sym: &str, anchor_id: &str| -> Result<String, BarrierAnchorMismatch> {
        let matches: Vec<&str> = ir
            .shared_memory
            .iter()
            .filter(|s| s.id == sym || s.name == sym)
            .map(|s| s.id.as_str())
            .collect();
        if matches.len() == 1 {
            Ok(matches[0].to_string())
        } else {
            Err(BarrierAnchorMismatch {
                anchor_id: anchor_id.to_string(),
                reason: format!(
                    "shared memory symbol '{sym}' resolved to {} declarations in shader '{}' (expected 1)",
                    matches.len(),
                    ir.unit_id
                ),
            })
        }
    };
    for g in &contract.entry_permissions {
        let sid = resolve_shared(&g.shared, &contract.contract_id)?;
        shared_id_map.insert(g.shared.clone(), sid);
    }
    for rule in &contract.barriers {
        for g in rule
            .pre_permissions
            .iter()
            .chain(rule.post_permissions.iter())
        {
            let sid = resolve_shared(&g.shared, &rule.anchor.anchor_id)?;
            shared_id_map.insert(g.shared.clone(), sid);
        }
    }

    let static_sites = enumerate_static_barriers(ir);
    let mut by_ordinal = BTreeMap::new();

    for rule in &contract.barriers {
        let anchor = &rule.anchor;
        let matched: Vec<&StaticBarrierSite> = static_sites
            .iter()
            .filter(|s| {
                if let Some(ord) = anchor.barrier_ordinal {
                    if s.static_ordinal != ord {
                        return false;
                    }
                }
                if let Some(ref bid) = anchor.block_id {
                    if &s.block_id != bid {
                        return false;
                    }
                }
                if let Some(ld) = anchor.loop_depth {
                    if s.loop_depth != ld {
                        return false;
                    }
                }
                if let Some(line) = anchor.source_line {
                    let loc_ok = s.source_locations.iter().any(|(file, l)| {
                        *l == line
                            && anchor
                                .source_file
                                .as_deref()
                                .is_none_or(|ef| source_file_matches(ef, file))
                    });
                    if !loc_ok {
                        return false;
                    }
                } else if let Some(ref ef) = anchor.source_file {
                    if !s
                        .source_locations
                        .iter()
                        .any(|(file, _)| source_file_matches(ef, file))
                    {
                        return false;
                    }
                }
                true
            })
            .collect();

        if matched.len() != 1 {
            return Err(BarrierAnchorMismatch {
                anchor_id: anchor.anchor_id.clone(),
                reason: format!(
                    "barrier anchor matched {} static barrier sites (expected uniquely 1; total barriers in shader={})",
                    matched.len(),
                    static_sites.len()
                ),
            });
        }
        let site = matched[0];
        if by_ordinal.contains_key(&site.static_ordinal) {
            return Err(BarrierAnchorMismatch {
                anchor_id: anchor.anchor_id.clone(),
                reason: format!(
                    "multiple contract rules bound to the same static barrier ordinal {}",
                    site.static_ordinal
                ),
            });
        }
        by_ordinal.insert(
            site.static_ordinal,
            BoundBarrierRule {
                static_ordinal: site.static_ordinal,
                block_id: site.block_id.clone(),
                inst_index: site.inst_index,
                rule: rule.clone(),
            },
        );
    }

    Ok(BoundBarrierContract {
        contract_id: contract.contract_id.clone(),
        source_kind: contract.source_kind,
        entry_permissions: contract.entry_permissions.clone(),
        by_ordinal,
        shared_id_map,
    })
}

// ---------------------------------------------------------------------------
// Compatible Comment Frontend: `//@ barrier_entry / barrier_pre / barrier_post`
// ---------------------------------------------------------------------------

fn barrier_calls_on_line(line: &str, in_comment: &mut bool) -> usize {
    const NAMES: &[&str] = &[
        "GroupMemoryBarrierWithGroupSync",
        "AllMemoryBarrierWithGroupSync",
        "DeviceMemoryBarrierWithGroupSync",
        "GroupMemoryBarrier",
        "AllMemoryBarrier",
        "DeviceMemoryBarrier",
        "threadgroup_barrier",
        "memoryBarrierShared",
        "barrier",
    ];
    let mut code = line.as_bytes();
    let mut calls = 0;
    while !code.is_empty() {
        if *in_comment {
            let Some(end) = code.windows(2).position(|p| p == b"*/") else {
                break;
            };
            code = &code[end + 2..];
            *in_comment = false;
        } else if code.starts_with(b"/*") {
            *in_comment = true;
            code = &code[2..];
        } else if code.starts_with(b"//") {
            break;
        } else if matches!(code[0], b'"' | 39) {
            let quote = code[0];
            code = &code[1..];
            while let Some((&ch, rest)) = code.split_first() {
                code = rest;
                if ch == 92 {
                    code = code.get(1..).unwrap_or(&[]);
                } else if ch == quote {
                    break;
                }
            }
        } else if code[0].is_ascii_alphanumeric() || code[0] == b'_' {
            let n = code
                .iter()
                .take_while(|c| c.is_ascii_alphanumeric() || **c == b'_')
                .count();
            let (word, rest) = code.split_at(n);
            code = rest.trim_ascii_start();
            if code.starts_with(b"(") && NAMES.iter().any(|s| s.as_bytes() == word) {
                calls += 1;
            }
        } else {
            code = &code[1..];
        }
    }
    calls
}

fn split_top_level_commas(input: &str) -> Result<Vec<&str>, IrError> {
    let mut out = Vec::new();
    let mut stack = Vec::new();
    let mut start = 0;
    for (i, ch) in input.char_indices() {
        match ch {
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            ')' | ']' if stack.pop() != Some(ch) => {
                return Err(IrError::ContractExpr(
                    "mismatched permission delimiters".into(),
                ))
            }
            ',' if stack.is_empty() => {
                out.push(input[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(input[start..].trim());
    if !stack.is_empty() || out.iter().any(|s| s.is_empty()) {
        return Err(IrError::ContractExpr(
            "empty or unterminated permission argument".into(),
        ));
    }
    Ok(out)
}

fn parse_fraction_spec_text(raw: &str) -> Result<PermFractionSpec, IrError> {
    let s = raw.trim();
    if s == "1" || s.eq_ignore_ascii_case("full") {
        return Ok(PermFractionSpec::Full);
    }
    if let Some((num_s, den_s)) = s.split_once('/') {
        let num = num_s
            .trim()
            .parse::<u32>()
            .map_err(|_| IrError::ContractExpr(format!("invalid permission numerator in '{s}'")))?;
        let den_t = den_s.trim();
        if den_t.eq_ignore_ascii_case("group_size") || den_t.eq_ignore_ascii_case("N") {
            let spec = PermFractionSpec::InvGroupSize { mul: num };
            spec.validate()?;
            return Ok(spec);
        }
        let den = den_t.parse::<u32>().map_err(|_| {
            IrError::ContractExpr(format!("invalid permission denominator in '{s}'"))
        })?;
        let spec = PermFractionSpec::Rational { num, den };
        spec.validate()?;
        return Ok(spec);
    }
    Err(IrError::ContractExpr(format!(
        "unsupported permission fraction '{s}' (expected 1, num/den, or mul/group_size)"
    )))
}

fn parse_comment_grant_list(raw: &str) -> Result<Vec<PermGrantSpec>, IrError> {
    let parts = split_top_level_commas(raw)?;
    if parts.is_empty() {
        return Err(IrError::ContractExpr(
            "empty //@ barrier_* permission list".into(),
        ));
    }
    let mut grants = Vec::with_capacity(parts.len());
    for part in parts {
        let (core, guard) = if let Some((before, after)) = part.split_once(" if ") {
            let g = after.trim().to_string();
            let _ = parse_perm_bool_expr(&g)?;
            (before.trim(), Some(g))
        } else {
            (part.trim(), None)
        };
        if let Some(inner) = core.strip_prefix("perm(").and_then(|s| s.strip_suffix(')')) {
            let args = split_top_level_commas(inner)?;
            if args.len() != 2 {
                return Err(IrError::ContractExpr(format!(
                    "perm(...) expects 2 arguments (shared[idx], frac), got '{core}'"
                )));
            }
            let target = args[0].trim();
            let frac = parse_fraction_spec_text(args[1])?;
            if let Some(open) = target.find('[') {
                if !target.ends_with(']') {
                    return Err(IrError::ContractExpr(format!(
                        "malformed shared slot '{target}'"
                    )));
                }
                let shared = target[..open].trim().to_string();
                let idx_str = target[open + 1..target.len() - 1].trim().to_string();
                if idx_str == "*" {
                    grants.push(PermGrantSpec {
                        shared,
                        footprint: PermFootprintSpec::AllSlots,
                        fraction: frac,
                        guard,
                    });
                } else {
                    let _ = parse_perm_expr(&idx_str)?;
                    grants.push(PermGrantSpec {
                        shared,
                        footprint: PermFootprintSpec::Single { index: idx_str },
                        fraction: frac,
                        guard,
                    });
                }
            } else {
                return Err(IrError::ContractExpr(format!(
                    "perm target '{target}' must use shared[index] or shared[*] syntax"
                )));
            }
        } else if let Some(inner) = core
            .strip_prefix("perm_range(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let args = split_top_level_commas(inner)?;
            if args.len() != 5 {
                return Err(IrError::ContractExpr(format!(
                    "perm_range(...) expects 5 arguments (shared, base, count, stride, frac), got '{core}'"
                )));
            }
            let shared = args[0].trim().to_string();
            let base = args[1].trim().to_string();
            let _ = parse_perm_expr(&base)?;
            let count = args[2].trim().parse::<u32>().map_err(|_| {
                IrError::ContractExpr(format!("invalid perm_range count '{}'", args[2]))
            })?;
            let stride = args[3].trim().parse::<u32>().map_err(|_| {
                IrError::ContractExpr(format!("invalid perm_range stride '{}'", args[3]))
            })?;
            let fraction = parse_fraction_spec_text(args[4])?;
            let g = PermGrantSpec {
                shared,
                footprint: PermFootprintSpec::Range {
                    base,
                    count,
                    stride,
                },
                fraction,
                guard,
            };
            validate_perm_grant(&g)?;
            grants.push(g);
        } else {
            return Err(IrError::ContractExpr(format!(
                "expected perm(...) or perm_range(...) in //@ barrier_* annotation, got '{core}'"
            )));
        }
    }
    Ok(grants)
}

/// Compatible frontend: extract `//@ barrier_entry`, `//@ barrier_pre`, and `//@ barrier_post`
/// annotations from shader source comments into the unified `BarrierContractSet` internal IR.
pub fn extract_barrier_contract_from_shader_comments(
    unit_id: &str,
    entry_point: Option<&str>,
    source_file: &str,
    shader_source: &str,
) -> Result<Option<BarrierContractSet>, IrError> {
    let mut entry_permissions = Vec::new();
    let mut rules = Vec::new();
    let mut pending_pre: Vec<PermGrantSpec> = Vec::new();
    let mut pending_post: Vec<PermGrantSpec> = Vec::new();
    let mut barrier_ordinal = 0usize;
    let mut saw_annotation = false;
    let mut in_comment = false;

    for (idx, line) in shader_source.lines().enumerate() {
        let line_no = (idx + 1) as u32;
        let trimmed = line.trim();
        if let Some(after_tag) = trimmed.strip_prefix("//@").filter(|_| !in_comment) {
            let body = after_tag.trim();
            if let Some(rest) = body
                .strip_prefix("barrier_entry")
                .filter(|s| s.starts_with(char::is_whitespace))
            {
                saw_annotation = true;
                entry_permissions.extend(parse_comment_grant_list(rest.trim())?);
                continue;
            }
            if let Some(rest) = body
                .strip_prefix("barrier_pre")
                .filter(|s| s.starts_with(char::is_whitespace))
            {
                saw_annotation = true;
                pending_pre.extend(parse_comment_grant_list(rest.trim())?);
                continue;
            }
            if let Some(rest) = body
                .strip_prefix("barrier_post")
                .filter(|s| s.starts_with(char::is_whitespace))
            {
                saw_annotation = true;
                pending_post.extend(parse_comment_grant_list(rest.trim())?);
                continue;
            }
            if body.starts_with("barrier_") {
                return Err(IrError::ContractExpr(format!(
                    "unrecognized barrier annotation on line {line_no}: '//@ {body}'"
                )));
            }
            continue;
        }
        let calls = barrier_calls_on_line(line, &mut in_comment);
        if calls > 0 {
            if calls > 1 && (!pending_pre.is_empty() || !pending_post.is_empty()) {
                return Err(IrError::Schema(format!(
                    "ambiguous annotated barrier line {line_no}"
                )));
            }
            if !pending_pre.is_empty() || !pending_post.is_empty() {
                rules.push(BarrierRedistributionRule {
                    anchor: BarrierAnchor {
                        anchor_id: format!("comment_barrier_{barrier_ordinal}_line_{line_no}"),
                        block_id: None,
                        barrier_ordinal: Some(barrier_ordinal),
                        source_file: if source_file.is_empty() {
                            None
                        } else {
                            Some(source_file.replace('\\', "/"))
                        },
                        source_line: Some(line_no),
                        loop_depth: None,
                    },
                    pre_permissions: std::mem::take(&mut pending_pre),
                    post_permissions: std::mem::take(&mut pending_post),
                });
            }
            barrier_ordinal += calls;
        }
    }

    if !pending_pre.is_empty() || !pending_post.is_empty() {
        return Err(IrError::Schema(
            "dangling //@ barrier_pre or //@ barrier_post annotation without a following barrier statement"
                .into(),
        ));
    }

    if !saw_annotation {
        return Ok(None);
    }

    let set = BarrierContractSet {
        schema_version: BARRIER_CONTRACT_SCHEMA_VERSION.to_string(),
        contract_id: format!("{unit_id}_comment_contract"),
        unit_match: unit_id.to_string(),
        expected_ir_sha256: None,
        expected_artifact_sha256: None,
        entry_point: entry_point.map(String::from),
        local_size: None,
        source_kind: BarrierContractSourceKind::ShaderComment,
        entry_permissions,
        barriers: rules,
    };
    validate_barrier_contract(&set)?;
    Ok(Some(set))
}

// ---------------------------------------------------------------------------
// Recursive-Descent Parser for BV32 Permission Index & Guard Expressions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum PTok {
    Ident(String),
    Num(u32),
    LParen,
    RParen,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Shl,
    Shr,
    Bang,
    AmpAmp,
    PipePipe,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
}

fn tokenize_perm(input: &str) -> Result<Vec<PTok>, IrError> {
    if input.len() > 4096 || !input.is_ascii() {
        return Err(IrError::ContractExpr(
            "permission expression exceeds the ASCII grammar limits".into(),
        ));
    }
    let b = input.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if input[i..].starts_with("<<") {
            out.push(PTok::Shl);
            i += 2;
        } else if input[i..].starts_with(">>") {
            out.push(PTok::Shr);
            i += 2;
        } else if input[i..].starts_with("&&") {
            out.push(PTok::AmpAmp);
            i += 2;
        } else if input[i..].starts_with("||") {
            out.push(PTok::PipePipe);
            i += 2;
        } else if input[i..].starts_with("==") {
            out.push(PTok::EqEq);
            i += 2;
        } else if input[i..].starts_with("!=") {
            out.push(PTok::BangEq);
            i += 2;
        } else if input[i..].starts_with("<=") {
            out.push(PTok::Le);
            i += 2;
        } else if input[i..].starts_with(">=") {
            out.push(PTok::Ge);
            i += 2;
        } else if c == '(' {
            out.push(PTok::LParen);
            i += 1;
        } else if c == ')' {
            out.push(PTok::RParen);
            i += 1;
        } else if c == '+' {
            out.push(PTok::Plus);
            i += 1;
        } else if c == '-' {
            out.push(PTok::Minus);
            i += 1;
        } else if c == '*' {
            out.push(PTok::Star);
            i += 1;
        } else if c == '/' {
            out.push(PTok::Slash);
            i += 1;
        } else if c == '%' {
            out.push(PTok::Percent);
            i += 1;
        } else if c == '&' {
            out.push(PTok::Amp);
            i += 1;
        } else if c == '|' {
            out.push(PTok::Pipe);
            i += 1;
        } else if c == '^' {
            out.push(PTok::Caret);
            i += 1;
        } else if c == '~' {
            out.push(PTok::Tilde);
            i += 1;
        } else if c == '!' {
            out.push(PTok::Bang);
            i += 1;
        } else if c == '<' {
            out.push(PTok::Lt);
            i += 1;
        } else if c == '>' {
            out.push(PTok::Gt);
            i += 1;
        } else if c.is_ascii_digit() {
            let start = i;
            if input[i..].starts_with("0x") || input[i..].starts_with("0X") {
                i += 2;
                while i < b.len() && (b[i] as char).is_ascii_hexdigit() {
                    i += 1;
                }
                let val = u32::from_str_radix(&input[start + 2..i], 16).map_err(|e| {
                    IrError::ContractExpr(format!("invalid hex literal in '{input}': {e}"))
                })?;
                if i < b.len() && matches!(b[i], b'u' | b'U') {
                    i += 1;
                }
                out.push(PTok::Num(val));
            } else {
                while i < b.len() && (b[i] as char).is_ascii_digit() {
                    i += 1;
                }
                let val = input[start..i].parse::<u32>().map_err(|e| {
                    IrError::ContractExpr(format!("invalid integer literal in '{input}': {e}"))
                })?;
                if i < b.len() && matches!(b[i], b'u' | b'U') {
                    i += 1;
                }
                out.push(PTok::Num(val));
            }
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < b.len()
                && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'.')
            {
                i += 1;
            }
            out.push(PTok::Ident(input[start..i].to_string()));
        } else {
            return Err(IrError::ContractExpr(format!(
                "unexpected character '{c}' in permission expression '{input}'"
            )));
        }
    }
    let mut depth = 0usize;
    if out.len() > 128
        || out.iter().any(|t| {
            match t {
                PTok::LParen => depth += 1,
                PTok::RParen => depth = depth.saturating_sub(1),
                _ => {}
            }
            depth > 16
        })
    {
        return Err(IrError::ContractExpr(
            "permission expression exceeds parser depth or token limit".into(),
        ));
    }
    Ok(out)
}

struct PermParser {
    toks: Vec<PTok>,
    pos: usize,
}

impl PermParser {
    fn peek(&self) -> Option<&PTok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<PTok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn parse_bitor(&mut self) -> Result<PermExpr, IrError> {
        let mut lhs = self.parse_bitxor()?;
        while matches!(self.peek(), Some(PTok::Pipe)) {
            self.next();
            let rhs = self.parse_bitxor()?;
            lhs = PermExpr::Binary {
                op: PermBinOp::BitOr,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<PermExpr, IrError> {
        let mut lhs = self.parse_bitand()?;
        while matches!(self.peek(), Some(PTok::Caret)) {
            self.next();
            let rhs = self.parse_bitand()?;
            lhs = PermExpr::Binary {
                op: PermBinOp::BitXor,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<PermExpr, IrError> {
        let mut lhs = self.parse_shift()?;
        while matches!(self.peek(), Some(PTok::Amp)) {
            self.next();
            let rhs = self.parse_shift()?;
            lhs = PermExpr::Binary {
                op: PermBinOp::BitAnd,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<PermExpr, IrError> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Some(PTok::Shl) => PermBinOp::Shl,
                Some(PTok::Shr) => PermBinOp::LShr,
                _ => break,
            };
            self.next();
            let rhs = self.parse_add()?;
            lhs = PermExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<PermExpr, IrError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Some(PTok::Plus) => PermBinOp::Add,
                Some(PTok::Minus) => PermBinOp::Sub,
                _ => break,
            };
            self.next();
            let rhs = self.parse_mul()?;
            lhs = PermExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<PermExpr, IrError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(PTok::Star) => PermBinOp::Mul,
                Some(PTok::Slash) => PermBinOp::UDiv,
                Some(PTok::Percent) => PermBinOp::UMod,
                _ => break,
            };
            self.next();
            let rhs = self.parse_unary()?;
            lhs = PermExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<PermExpr, IrError> {
        if matches!(self.peek(), Some(PTok::Tilde)) {
            self.next();
            let inner = self.parse_unary()?;
            return Ok(PermExpr::BitNot(Box::new(inner)));
        }
        self.parse_atom()
    }

    fn parse_atom(&mut self) -> Result<PermExpr, IrError> {
        match self.next() {
            Some(PTok::Num(v)) => Ok(PermExpr::Const(v)),
            Some(PTok::LParen) => {
                let inner = self.parse_bitor()?;
                if !matches!(self.next(), Some(PTok::RParen)) {
                    return Err(IrError::ContractExpr(
                        "missing ')' in permission expression".into(),
                    ));
                }
                Ok(inner)
            }
            Some(PTok::Ident(id)) => match id.as_str() {
                "tid" | "tid_x" | "tid.x" | "gtid_x" => Ok(PermExpr::TidX),
                "tid_y" | "tid.y" | "gtid_y" => Ok(PermExpr::TidY),
                "tid_z" | "tid.z" | "gtid_z" => Ok(PermExpr::TidZ),
                "flat_tid" | "gid_flat" | "local_index" => Ok(PermExpr::FlatTid),
                "local_size_x" | "wg_x" => Ok(PermExpr::LocalSizeX),
                "local_size_y" | "wg_y" => Ok(PermExpr::LocalSizeY),
                "local_size_z" | "wg_z" => Ok(PermExpr::LocalSizeZ),
                "group_size" | "wg_size" => Ok(PermExpr::GroupSize),
                other => {
                    let rest = other
                        .strip_prefix("iter_")
                        .or_else(|| other.strip_prefix("iter"));
                    if let Some(num_s) = rest {
                        if let Ok(idx) = num_s.parse::<usize>() {
                            if idx < 8 {
                                return Ok(PermExpr::LoopIter(idx));
                            }
                        }
                    }
                    Err(IrError::ContractExpr(format!(
                        "unsupported identifier '{other}' in permission expression"
                    )))
                }
            },
            other => Err(IrError::ContractExpr(format!(
                "unexpected token {other:?} in permission expression"
            ))),
        }
    }

    fn parse_bool_or(&mut self) -> Result<PermBoolExpr, IrError> {
        let mut lhs = self.parse_bool_and()?;
        while matches!(self.peek(), Some(PTok::PipePipe)) {
            self.next();
            let rhs = self.parse_bool_and()?;
            lhs = PermBoolExpr::Or(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bool_and(&mut self) -> Result<PermBoolExpr, IrError> {
        let mut lhs = self.parse_bool_atom()?;
        while matches!(self.peek(), Some(PTok::AmpAmp)) {
            self.next();
            let rhs = self.parse_bool_atom()?;
            lhs = PermBoolExpr::And(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bool_atom(&mut self) -> Result<PermBoolExpr, IrError> {
        if matches!(self.peek(), Some(PTok::Bang)) {
            self.next();
            return Ok(PermBoolExpr::Not(Box::new(self.parse_bool_atom()?)));
        }
        if let Some(PTok::Ident(id)) = self.peek() {
            if id == "true" {
                self.next();
                return Ok(PermBoolExpr::True);
            }
            if id == "false" {
                self.next();
                return Ok(PermBoolExpr::False);
            }
        }
        if matches!(self.peek(), Some(PTok::LParen)) {
            let saved = self.pos;
            self.next();
            if let Ok(inner) = self.parse_bool_or() {
                if matches!(self.peek(), Some(PTok::RParen)) {
                    self.next();
                    return Ok(inner);
                }
            }
            self.pos = saved;
        }
        let lhs = self.parse_bitor()?;
        let op = match self.next() {
            Some(PTok::EqEq) => PermCmpOp::Eq,
            Some(PTok::BangEq) => PermCmpOp::Ne,
            Some(PTok::Lt) => PermCmpOp::ULt,
            Some(PTok::Le) => PermCmpOp::ULe,
            Some(PTok::Gt) => PermCmpOp::UGt,
            Some(PTok::Ge) => PermCmpOp::UGe,
            other => {
                return Err(IrError::ContractExpr(format!(
                    "expected comparison operator in permission guard, got {other:?}"
                )));
            }
        };
        let rhs = self.parse_bitor()?;
        Ok(PermBoolExpr::Cmp { op, lhs, rhs })
    }
}

pub fn parse_perm_expr(input: &str) -> Result<PermExpr, IrError> {
    let toks = tokenize_perm(input)?;
    if toks.is_empty() {
        return Err(IrError::ContractExpr("empty permission expression".into()));
    }
    let mut parser = PermParser { toks, pos: 0 };
    let expr = parser.parse_bitor()?;
    if parser.pos != parser.toks.len() {
        return Err(IrError::ContractExpr(format!(
            "trailing tokens in permission expression '{input}'"
        )));
    }
    Ok(expr)
}

pub fn parse_perm_bool_expr(input: &str) -> Result<PermBoolExpr, IrError> {
    let toks = tokenize_perm(input)?;
    if toks.is_empty() {
        return Err(IrError::ContractExpr("empty permission guard".into()));
    }
    let mut parser = PermParser { toks, pos: 0 };
    let expr = parser.parse_bool_or()?;
    if parser.pos != parser.toks.len() {
        return Err(IrError::ContractExpr(format!(
            "trailing tokens in permission guard '{input}'"
        )));
    }
    Ok(expr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_and_comment_into_same_ir() {
        let src = r#"
//@ barrier_entry perm(gsData[tid], 1)
void main() {
    gsData[tid] = tid;
//@ barrier_pre perm(gsData[tid], 1)
//@ barrier_post perm(gsData[tid ^ 1], 1/2), perm(gsData[tid], 1/2)
    GroupMemoryBarrierWithGroupSync();
}
"#;
        let from_comment = extract_barrier_contract_from_shader_comments(
            "demo_unit",
            Some("main"),
            "demo.hlsl",
            src,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            from_comment.source_kind,
            BarrierContractSourceKind::ShaderComment
        );
        assert_eq!(from_comment.entry_permissions.len(), 1);
        assert_eq!(from_comment.barriers.len(), 1);
        assert_eq!(from_comment.barriers[0].anchor.source_line, Some(7));
        assert_eq!(from_comment.barriers[0].anchor.barrier_ordinal, Some(0));
        assert_eq!(from_comment.barriers[0].post_permissions.len(), 2);

        let json_str = serde_json::to_string_pretty(&from_comment).unwrap();
        let from_json = parse_and_validate_barrier_contract_json(&json_str).unwrap();
        assert_eq!(from_json.source_kind, BarrierContractSourceKind::Json);
        assert_eq!(from_json.entry_permissions, from_comment.entry_permissions);
        assert_eq!(from_json.barriers, from_comment.barriers);
    }

    #[test]
    fn rejects_invalid_fraction_and_dangling_comment() {
        assert!(PermFraction::new(0, 2).is_err());
        assert!(PermFraction::new(3, 2).is_err());
        assert!(PermFraction::new(1, 0).is_err());
        let bad = "//@ barrier_post perm(gs[tid], 1)\nvoid f() {}\n";
        assert!(extract_barrier_contract_from_shader_comments("u", None, "f.hlsl", bad).is_err());
    }
    #[test]
    fn rejects_malformed_nested_rules_and_ambiguous_source_anchors() {
        let base = include_str!("../../../contracts/butterfly_tile_perm.json");
        assert!(parse_and_validate_barrier_contract_json(
            &base.replace("barrier_ordinal", "barrier_ordina1")
        )
        .is_err());
        assert!(parse_and_validate_barrier_contract_json(&base.replace(
            "\"barrier_ordinal\": 0",
            "\"barrier_ordinal\": 1, \"barrier_ordinal\": 0"
        ))
        .is_err());
        for s in [
            "perm(gs[tid],,1)",
            "perm(gs[tid],1),",
            "perm(gs[tid],1) if ",
            "perm(gs[tid)],1)",
        ] {
            let text = format!("//@ barrier_pre {s}\nGroupMemoryBarrierWithGroupSync();");
            assert!(
                extract_barrier_contract_from_shader_comments("u", None, "a.hlsl", &text).is_err()
            );
        }
        let src = "//@ barrier_pre perm(gs[tid],1)\n/* barrier(); */\nmy_barrier();\nbarrier(); barrier();";
        assert!(extract_barrier_contract_from_shader_comments("u", None, "a.hlsl", src).is_err());
        assert!(
            parse_perm_bool_expr(&format!("{}tid == 0{}", "(".repeat(1000), ")".repeat(1000)))
                .is_err()
        );
    }
}
