use crate::error::ProtocolError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::sha256_canonical_json;

pub const PROTOCOL_IR_SCHEMA_VERSION: &str = "protocol_ir.v1";

// Serde normally accepts duplicate BTreeMap keys using the last value. Check all
// object boundaries while the original JSON token stream is still available.
struct UniqueJson(serde_json::Value);
impl<'de> Deserialize<'de> for UniqueJson {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = UniqueJson;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("protocol JSON")
            }
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<UniqueJson, E> {
                Ok(UniqueJson(v.into()))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<UniqueJson, E> {
                Ok(UniqueJson(v.into()))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<UniqueJson, E> {
                Ok(UniqueJson(v.into()))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<UniqueJson, E> {
                Ok(UniqueJson(v.into()))
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<UniqueJson, E> {
                Ok(UniqueJson(serde_json::Value::Null))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut a: A,
            ) -> Result<UniqueJson, A::Error> {
                let mut rows = Vec::new();
                while let Some(UniqueJson(v)) = a.next_element()? {
                    rows.push(v);
                }
                Ok(UniqueJson(rows.into()))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut a: A,
            ) -> Result<UniqueJson, A::Error> {
                let mut obj = serde_json::Map::new();
                while let Some((k, UniqueJson(v))) = a.next_entry::<String, UniqueJson>()? {
                    if obj.insert(k.clone(), v).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate JSON key '{k}'"
                        )));
                    }
                }
                Ok(UniqueJson(obj.into()))
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConstantDecl {
    pub value: u64,
    #[serde(default)]
    pub unbounded_symbolic: bool,
    #[serde(default)]
    pub min_value: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum BoundExpr {
    Const { value: u64 },
    Param { name: String },
    ParamPlus { name: String, offset: u64 },
    DomainSize { domain: String },
}

impl BoundExpr {
    pub fn eval_finite(&self, ir: &ProtocolIr) -> Result<u64, ProtocolError> {
        match self {
            BoundExpr::Const { value } => Ok(*value),
            BoundExpr::Param { name } => ir
                .constants
                .get(name)
                .map(|c| c.value)
                .ok_or_else(|| ProtocolError::Validation(format!("unknown constant '{name}'"))),
            BoundExpr::ParamPlus { name, offset } => {
                let base = ir.constants.get(name).map(|c| c.value).ok_or_else(|| {
                    ProtocolError::Validation(format!("unknown constant '{name}'"))
                })?;
                base.checked_add(*offset).ok_or_else(|| {
                    ProtocolError::Validation(format!("constant overflow: {name} + {offset}"))
                })
            }
            BoundExpr::DomainSize { domain } => ir.domain_size(domain),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DomainDecl {
    pub size: BoundExpr,
    #[serde(default)]
    pub unbounded_symbolic: bool,
    #[serde(default)]
    pub symmetric_elements: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScalarType {
    Bool,
    BoundedInt {
        min: u64,
        max: BoundExpr,
    },
    Enum {
        enum_name: String,
    },
    DomainRef {
        domain: String,
        #[serde(default)]
        allow_zero_none: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordFieldDecl {
    pub name: String,
    pub ty: ScalarType,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum VarType {
    Bool,
    BoundedInt {
        min: u64,
        max: BoundExpr,
    },
    Enum {
        enum_name: String,
    },
    DomainRef {
        domain: String,
        #[serde(default)]
        allow_zero_none: bool,
    },
    Map {
        domain: String,
        codomain: ScalarType,
    },
    BoundedSeq {
        max_len: BoundExpr,
        record_fields: Vec<RecordFieldDecl>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateVarDecl {
    pub name: String,
    pub ty: VarType,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum VarInit {
    Bool { var: String, value: bool },
    Int { var: String, value: u64 },
    Enum { var: String, variant: String },
    DomainChoice { var: String, domain: String },
    MapConstBool { var: String, value: bool },
    MapConstInt { var: String, value: u64 },
    MapConstEnum { var: String, variant: String },
    SeqEmpty { var: String },
}

impl VarInit {
    pub fn var_name(&self) -> &str {
        match self {
            VarInit::Bool { var, .. }
            | VarInit::Int { var, .. }
            | VarInit::Enum { var, .. }
            | VarInit::DomainChoice { var, .. }
            | VarInit::MapConstBool { var, .. }
            | VarInit::MapConstInt { var, .. }
            | VarInit::MapConstEnum { var, .. }
            | VarInit::SeqEmpty { var } => var,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum QuantDomain {
    Named {
        domain: String,
    },
    SeqIndices {
        seq: String,
        #[serde(default)]
        exclude_last: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum SeqExpr {
    Empty,
    Var {
        name: String,
    },
    AppendRecord {
        seq: Box<SeqExpr>,
        fields: BTreeMap<String, Expr>,
    },
    Concat {
        left: Box<SeqExpr>,
        right: Box<SeqExpr>,
    },
    Tail {
        seq: String,
    },
    Ite {
        cond: Box<Expr>,
        then_seq: Box<SeqExpr>,
        else_seq: Box<SeqExpr>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Expr {
    BoolLit {
        value: bool,
    },
    IntLit {
        value: u64,
    },
    EnumLit {
        enum_name: String,
        variant: String,
    },
    ConstRef {
        name: String,
    },
    DomainSize {
        domain: String,
    },
    VarRef {
        name: String,
    },
    Not {
        expr: Box<Expr>,
    },
    And {
        items: Vec<Expr>,
    },
    Or {
        items: Vec<Expr>,
    },
    Implies {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Iff {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Eq {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Ne {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Lt {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Le {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Gt {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Ge {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    InSet {
        elem: Box<Expr>,
        candidates: Vec<Expr>,
    },
    Add {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Sub {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Ite {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
    Let {
        name: String,
        value: Box<Expr>,
        body: Box<Expr>,
    },
    MapIndex {
        map: String,
        index: Box<Expr>,
    },
    Count {
        var: String,
        domain: String,
        body: Box<Expr>,
    },
    Forall {
        var: String,
        domain: QuantDomain,
        body: Box<Expr>,
    },
    Exists {
        var: String,
        domain: QuantDomain,
        body: Box<Expr>,
    },
    SeqLen {
        seq: Box<SeqExpr>,
    },
    SeqIsEmpty {
        seq: Box<SeqExpr>,
    },
    SeqHeadField {
        seq: String,
        field: String,
    },
    SeqIndexField {
        seq: String,
        index: Box<Expr>,
        field: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ActionParam {
    Domain { name: String, domain: String },
    Bool { name: String },
}

impl ActionParam {
    pub fn name(&self) -> &str {
        match self {
            ActionParam::Domain { name, .. } | ActionParam::Bool { name } => name,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LetBinding {
    pub name: String,
    pub value: Expr,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum VarUpdate {
    Scalar {
        var: String,
        value: Expr,
    },
    MapPoint {
        var: String,
        index: Expr,
        value: Expr,
    },
    MapCondPoint {
        var: String,
        cond: Expr,
        index: Expr,
        value: Expr,
    },
    MapTotal {
        var: String,
        elem_var: String,
        domain: String,
        value: Expr,
    },
    Seq {
        var: String,
        value: SeqExpr,
    },
}

impl VarUpdate {
    pub fn var_name(&self) -> &str {
        match self {
            VarUpdate::Scalar { var, .. }
            | VarUpdate::MapPoint { var, .. }
            | VarUpdate::MapCondPoint { var, .. }
            | VarUpdate::MapTotal { var, .. }
            | VarUpdate::Seq { var, .. } => var,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ActionRole {
    Local { param: String },
    PureGhost,
    GlobalPool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionDecl {
    pub id: String,
    #[serde(default)]
    pub params: Vec<ActionParam>,
    #[serde(default)]
    pub let_bindings: Vec<LetBinding>,
    pub guard: Expr,
    #[serde(default)]
    pub updates: Vec<VarUpdate>,
    #[serde(default)]
    pub role: Option<ActionRole>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedFormula {
    pub id: String,
    pub expr: Expr,
    #[serde(default)]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymmetryGroupKind {
    FullSymmetric,
    Cyclic,
    None,
}

impl SymmetryGroupKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SymmetryGroupKind::FullSymmetric => "S_N",
            SymmetryGroupKind::Cyclic => "Z_N",
            SymmetryGroupKind::None => "NONE",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SymmetryDecl {
    pub domain: String,
    pub group: SymmetryGroupKind,
    #[serde(default)]
    pub rationale: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GhostMonoKind {
    NonDecreasingInt,
    MonotoneFalseToTrue,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GhostMonoVar {
    pub var: String,
    pub kind: GhostMonoKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OwnershipTokenSpec {
    pub token_name: String,
    pub owned_predicate: Expr,
    pub retired_predicate: Expr,
    pub acquire_action: String,
    pub release_action: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct C3OwnershipSpec {
    pub domain: String,
    pub slot_var: String,
    pub ghost_vars: Vec<GhostMonoVar>,
    pub ghost_invariants: Vec<NamedFormula>,
    pub slot_invariants: Vec<NamedFormula>,
    pub ownership_token: OwnershipTokenSpec,
    pub local_actions: Vec<String>,
    pub ghost_actions: Vec<String>,
    pub global_actions: Vec<String>,
    #[serde(default)]
    pub global_retire_var: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FairActionRef {
    pub action_id: String,
    #[serde(default)]
    pub quantified_domain: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LivenessDecl {
    pub property_id: String,
    pub weak_fairness: Vec<FairActionRef>,
    pub tla_module: String,
    pub tla_config: String,
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProtocolIr {
    pub schema_version: String,
    pub model_id: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub check_deadlock_default: bool,
    #[serde(default)]
    pub constants: BTreeMap<String, ConstantDecl>,
    #[serde(default)]
    pub domains: BTreeMap<String, DomainDecl>,
    #[serde(default)]
    pub enums: BTreeMap<String, Vec<String>>,
    pub variables: Vec<StateVarDecl>,
    pub init: Vec<VarInit>,
    #[serde(default)]
    pub assumptions: Vec<NamedFormula>,
    pub actions: Vec<ActionDecl>,
    pub safety: Vec<NamedFormula>,
    #[serde(default)]
    pub inductive_invariants: Vec<NamedFormula>,
    #[serde(default)]
    pub c3_spec: Option<C3OwnershipSpec>,
    #[serde(default)]
    pub symmetry: Option<SymmetryDecl>,
    #[serde(default)]
    pub witnesses: Vec<NamedFormula>,
    #[serde(default)]
    pub liveness: Option<LivenessDecl>,
}

impl ProtocolIr {
    pub fn parse_json(raw: &str) -> Result<Self, ProtocolError> {
        let UniqueJson(value) = serde_json::from_str(raw)?;
        let ir: Self = serde_json::from_value(value)?;
        validate_protocol_ir(&ir)?;
        Ok(ir)
    }

    pub fn from_file(path: &std::path::Path) -> Result<Self, ProtocolError> {
        let raw = std::fs::read_to_string(path)?;
        Self::parse_json(&raw)
    }

    pub fn apply_const_overrides(
        &mut self,
        overrides: &BTreeMap<String, u64>,
    ) -> Result<(), ProtocolError> {
        let mut candidate = self.clone();
        for (k, v) in overrides {
            if let Some(c) = candidate.constants.get_mut(k) {
                c.value = *v;
            } else if let Some(d) = candidate.domains.get_mut(k) {
                d.size = BoundExpr::Const { value: *v };
            } else {
                return Err(ProtocolError::Validation(format!(
                    "override '{k}={v}' matches neither a declared constant nor domain"
                )));
            }
        }
        validate_protocol_ir(&candidate)?;
        *self = candidate;
        Ok(())
    }

    pub fn canonical_sha256(&self) -> Result<String, ProtocolError> {
        Ok(sha256_canonical_json(self)?)
    }

    pub fn domain_size(&self, domain: &str) -> Result<u64, ProtocolError> {
        let mut seen = BTreeSet::new();
        let mut current = domain;
        loop {
            if seen.len() >= 128 {
                return Err(ProtocolError::Validation(
                    "domain alias nesting exceeds 128".into(),
                ));
            }
            if !seen.insert(current) {
                return Err(ProtocolError::Validation(format!(
                    "cyclic domain size at '{current}'"
                )));
            }
            let decl = self
                .domains
                .get(current)
                .ok_or_else(|| ProtocolError::Validation(format!("unknown domain '{current}'")))?;
            if let BoundExpr::DomainSize { domain: next } = &decl.size {
                current = next;
            } else {
                return decl.size.eval_finite(self);
            }
        }
    }

    pub fn enum_index(&self, enum_name: &str, variant: &str) -> Result<u64, ProtocolError> {
        let variants = self
            .enums
            .get(enum_name)
            .ok_or_else(|| ProtocolError::Validation(format!("unknown enum '{enum_name}'")))?;
        variants
            .iter()
            .position(|v| v == variant)
            .map(|idx| idx as u64)
            .ok_or_else(|| {
                ProtocolError::Validation(format!(
                    "unknown variant '{variant}' in enum '{enum_name}'"
                ))
            })
    }

    pub fn var_decl(&self, name: &str) -> Option<&StateVarDecl> {
        self.variables.iter().find(|v| v.name == name)
    }

    pub fn bounds_map(&self) -> Result<BTreeMap<String, u64>, ProtocolError> {
        let mut out = BTreeMap::new();
        for (k, c) in &self.constants {
            out.insert(k.clone(), c.value);
        }
        for d in self.domains.keys() {
            let sz = self.domain_size(d)?;
            out.insert(format!("|{}|", d), sz);
        }
        Ok(out)
    }

    pub fn bounds_summary(&self) -> Result<String, ProtocolError> {
        let mut parts = Vec::new();
        for d in self.domains.keys() {
            let sz = self.domain_size(d)?;
            parts.push(format!("{d}=1..{sz}"));
        }
        for (k, c) in &self.constants {
            parts.push(format!("{k}={}", c.value));
        }
        Ok(parts.join(", "))
    }
}

fn validate_scalar_type(ir: &ProtocolIr, ty: &ScalarType, ctx: &str) -> Result<(), ProtocolError> {
    match ty {
        ScalarType::Bool => Ok(()),
        ScalarType::BoundedInt { min, max } => {
            let hi = max.eval_finite(ir)?;
            if hi < *min {
                return Err(ProtocolError::Validation(format!(
                    "{ctx}: bounded int max ({hi}) < min ({min})"
                )));
            }
            Ok(())
        }
        ScalarType::Enum { enum_name } => {
            let Some(variants) = ir.enums.get(enum_name) else {
                return Err(ProtocolError::Validation(format!(
                    "{ctx}: unknown enum '{enum_name}'"
                )));
            };
            if variants.is_empty() {
                return Err(ProtocolError::Validation(format!(
                    "{ctx}: enum '{enum_name}' must have at least one variant"
                )));
            }
            Ok(())
        }
        ScalarType::DomainRef { domain, .. } => {
            let sz = ir.domain_size(domain)?;
            if sz == 0 {
                return Err(ProtocolError::Validation(format!(
                    "{ctx}: domain '{domain}' must be non-empty"
                )));
            }
            Ok(())
        }
    }
}

pub fn validate_protocol_ir(ir: &ProtocolIr) -> Result<(), ProtocolError> {
    if ir.schema_version != PROTOCOL_IR_SCHEMA_VERSION {
        return Err(ProtocolError::Schema(format!(
            "unsupported protocol schema_version '{}', expected '{}'",
            ir.schema_version, PROTOCOL_IR_SCHEMA_VERSION
        )));
    }
    if ir.model_id.trim().is_empty() {
        return Err(ProtocolError::Schema("model_id must not be empty".into()));
    }
    for (name, c) in &ir.constants {
        if c.value < c.min_value {
            return Err(ProtocolError::Validation(format!(
                "{name} below declared minimum {}",
                c.min_value
            )));
        }
    }
    for (name, variants) in &ir.enums {
        if variants.is_empty() {
            return Err(ProtocolError::Validation(format!(
                "enum '{name}' must not be empty"
            )));
        }
        let mut seen = BTreeSet::new();
        for v in variants {
            if !seen.insert(v.as_str()) {
                return Err(ProtocolError::Validation(format!(
                    "duplicate variant '{v}' in enum '{name}'"
                )));
            }
        }
    }
    for (dom, decl) in &ir.domains {
        let sz = decl.size.eval_finite(ir)?;
        if sz == 0 {
            return Err(ProtocolError::Validation(format!(
                "domain '{dom}' size must be >= 1"
            )));
        }
    }

    let mut var_names = BTreeSet::new();
    for var in &ir.variables {
        if !var_names.insert(var.name.as_str()) {
            return Err(ProtocolError::Validation(format!(
                "duplicate state variable '{}'",
                var.name
            )));
        }
        match &var.ty {
            VarType::Bool => {}
            VarType::BoundedInt { min, max } => {
                let hi = max.eval_finite(ir)?;
                if hi < *min {
                    return Err(ProtocolError::Validation(format!(
                        "var '{}': max ({hi}) < min ({min})",
                        var.name
                    )));
                }
            }
            VarType::Enum { enum_name } => {
                validate_scalar_type(
                    ir,
                    &ScalarType::Enum {
                        enum_name: enum_name.clone(),
                    },
                    &var.name,
                )?;
            }
            VarType::DomainRef {
                domain,
                allow_zero_none,
            } => {
                validate_scalar_type(
                    ir,
                    &ScalarType::DomainRef {
                        domain: domain.clone(),
                        allow_zero_none: *allow_zero_none,
                    },
                    &var.name,
                )?;
            }
            VarType::Map { domain, codomain } => {
                let sz = ir.domain_size(domain)?;
                if sz == 0 {
                    return Err(ProtocolError::Validation(format!(
                        "var '{}': domain '{domain}' must be non-empty",
                        var.name
                    )));
                }
                validate_scalar_type(ir, codomain, &var.name)?;
            }
            VarType::BoundedSeq {
                max_len,
                record_fields,
            } => {
                let ml = max_len.eval_finite(ir)?;
                if ml == 0 {
                    return Err(ProtocolError::Validation(format!(
                        "var '{}': bounded sequence max_len must be >= 1",
                        var.name
                    )));
                }
                if record_fields.is_empty() {
                    return Err(ProtocolError::Validation(format!(
                        "var '{}': bounded sequence must declare at least one field",
                        var.name
                    )));
                }
                let mut fseen = BTreeSet::new();
                for f in record_fields {
                    if !fseen.insert(f.name.as_str()) {
                        return Err(ProtocolError::Validation(format!(
                            "var '{}': duplicate record field '{}'",
                            var.name, f.name
                        )));
                    }
                    validate_scalar_type(ir, &f.ty, &format!("{}.{}", var.name, f.name))?;
                }
            }
        }
    }

    let mut init_vars = BTreeSet::new();
    for item in &ir.init {
        let vname = item.var_name();
        if !var_names.contains(vname) {
            return Err(ProtocolError::Validation(format!(
                "init references unknown variable '{vname}'"
            )));
        }
        if !init_vars.insert(vname) {
            return Err(ProtocolError::Validation(format!(
                "duplicate init clause for variable '{vname}'"
            )));
        }
    }
    if init_vars.len() != var_names.len() {
        return Err(ProtocolError::Validation(
            "every state variable must have an init clause".into(),
        ));
    }

    let mut action_ids = BTreeSet::new();
    for act in &ir.actions {
        if !action_ids.insert(act.id.as_str()) {
            return Err(ProtocolError::Validation(format!(
                "duplicate action id '{}'",
                act.id
            )));
        }
        for p in &act.params {
            if let ActionParam::Domain { domain, .. } = p {
                let _ = ir.domain_size(domain)?;
            }
        }
        let mut updated = BTreeSet::new();
        for upd in &act.updates {
            let vn = upd.var_name();
            if !var_names.contains(vn) {
                return Err(ProtocolError::Validation(format!(
                    "action '{}' updates unknown variable '{vn}'",
                    act.id
                )));
            }
            if !updated.insert(vn) {
                return Err(ProtocolError::Validation(format!(
                    "action '{}' assigns variable '{vn}' more than once",
                    act.id
                )));
            }
        }
    }

    crate::validate::check(ir, crate::validate::Mode::Explicit)?;
    if let Some(sym) = &ir.symmetry {
        let _ = ir.domain_size(&sym.domain)?;
    }

    if let Some(c3) = &ir.c3_spec {
        let _ = ir.domain_size(&c3.domain)?;
        for gv in &c3.ghost_vars {
            if !var_names.contains(gv.var.as_str()) {
                return Err(ProtocolError::Validation(format!(
                    "c3_spec ghost var '{}' not declared",
                    gv.var
                )));
            }
        }
        for a in c3
            .local_actions
            .iter()
            .chain(c3.ghost_actions.iter())
            .chain(c3.global_actions.iter())
        {
            if !action_ids.contains(a.as_str()) {
                return Err(ProtocolError::Validation(format!(
                    "c3_spec references unknown action '{a}'"
                )));
            }
        }
    }

    if let Some(live) = &ir.liveness {
        for wf in &live.weak_fairness {
            if !action_ids.contains(wf.action_id.as_str()) {
                return Err(ProtocolError::Validation(format!(
                    "liveness weak_fairness references unknown action '{}'",
                    wf.action_id
                )));
            }
            if let Some(dom) = &wf.quantified_domain {
                let _ = ir.domain_size(dom)?;
            }
        }
    }

    Ok(())
}
