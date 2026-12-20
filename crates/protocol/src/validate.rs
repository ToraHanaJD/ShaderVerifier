//! Shared front-end checks. Numeric intervals also bound every intermediate in the SMT backend.
use crate::error::ProtocolError;
use crate::ir::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Explicit,
    FiniteSmt,
    Induction,
}

type Result<T> = std::result::Result<T, ProtocolError>;
fn invalid<T>(msg: impl Into<String>) -> Result<T> {
    Err(ProtocolError::Validation(msg.into()))
}
fn require(ok: bool, msg: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        invalid(msg)
    }
}
fn ident(s: &str) -> Result<()> {
    require(
        !s.is_empty()
            && !s.starts_with(|c: char| c.is_ascii_digit())
            && !s.contains("__")
            && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'),
        &format!("invalid or ambiguous IR identifier '{s}'"),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sort {
    Bool,
    Nat(u128, u128),
}
impl Sort {
    fn range(self) -> Result<(u128, u128)> {
        if let Self::Nat(l, h) = self {
            Ok((l, h))
        } else {
            invalid("expected an unsigned integer")
        }
    }
    fn compatible(self, other: Self) -> Result<()> {
        require(
            matches!(
                (self, other),
                (Self::Bool, Self::Bool) | (Self::Nat(..), Self::Nat(..))
            ),
            "incompatible expression sorts",
        )
    }
}
mod defined;
pub(crate) use defined::{definedness, unbounded_definedness};
type Env = BTreeMap<String, Sort>;
struct Checker<'a> {
    ir: &'a ProtocolIr,
    mode: Mode,
}
impl Checker<'_> {
    fn interval(&self, lo: u128, hi: u128) -> Result<Sort> {
        let limit = match self.mode {
            Mode::Explicit => u128::MAX,
            Mode::FiniteSmt => 255,
            Mode::Induction => (1u128 << 65) - 1,
        };
        require(
            hi <= limit,
            "numeric literal, bound or intermediate exceeds supported SMT width",
        )?;
        Ok(Sort::Nat(lo, hi))
    }
    fn bound(&self, b: &BoundExpr) -> Result<u128> {
        let h = if self.mode == Mode::Induction {
            match b {
                BoundExpr::Param { name } | BoundExpr::ParamPlus { name, .. }
                    if self
                        .ir
                        .constants
                        .get(name)
                        .is_some_and(|c| c.unbounded_symbolic) =>
                {
                    require(
                        !matches!(b,BoundExpr::ParamPlus{offset,..} if *offset!=0),
                        "symbolic parameter plus offset could exceed BV64",
                    )?;
                    u64::MAX
                }
                BoundExpr::DomainSize { domain } => self.domain(domain)?,
                _ => b.eval_finite(self.ir)?,
            }
        } else {
            b.eval_finite(self.ir)?
        };
        Ok(u128::from(h))
    }
    fn domain(&self, d: &str) -> Result<u64> {
        let finite = self.ir.domain_size(d)?;
        let decl = &self.ir.domains[d];
        if self.mode != Mode::Induction {
            return Ok(finite);
        }
        if decl.unbounded_symbolic && matches!(decl.size, BoundExpr::Const { .. }) {
            return Ok(u64::MAX);
        }
        Ok(self.bound(&decl.size)? as u64)
    }
    fn num(&self, n: u64) -> Result<Sort> {
        self.interval(n.into(), n.into())
    }
    fn scalar(&self, t: &ScalarType) -> Result<Sort> {
        match t {
            ScalarType::Bool => Ok(Sort::Bool),
            ScalarType::BoundedInt { min, max } => self.interval((*min).into(), self.bound(max)?),
            ScalarType::DomainRef {
                domain,
                allow_zero_none,
            } => self.interval(u128::from(!allow_zero_none), self.domain(domain)?.into()),
            ScalarType::Enum { enum_name } => {
                let n = self
                    .ir
                    .enums
                    .get(enum_name)
                    .ok_or_else(|| ProtocolError::Validation(format!("unknown enum {enum_name}")))?
                    .len();
                self.interval(0, (n - 1) as u128)
            }
        }
    }
    fn var(&self, n: &str) -> Result<&VarType> {
        self.ir
            .var_decl(n)
            .map(|v| &v.ty)
            .ok_or_else(|| ProtocolError::Validation(format!("unknown variable '{n}'")))
    }
    fn value(&self, n: &str) -> Result<Sort> {
        match self.var(n)? {
            VarType::Bool => Ok(Sort::Bool),
            // The induction context constrains scalar ParamPlus bounds to the
            // same checked-add parameter range as BoundExpr::eval_finite.
            VarType::BoundedInt {
                min,
                max: BoundExpr::ParamPlus { name, .. },
            } if self.mode == Mode::Induction
                && self
                    .ir
                    .constants
                    .get(name)
                    .is_some_and(|c| c.unbounded_symbolic) =>
            {
                self.interval((*min).into(), u64::MAX.into())
            }
            VarType::BoundedInt { min, max } => self.interval((*min).into(), self.bound(max)?),
            VarType::DomainRef {
                domain,
                allow_zero_none,
            } => self.interval(u128::from(!allow_zero_none), self.domain(domain)?.into()),
            VarType::Enum { enum_name } => self.scalar(&ScalarType::Enum {
                enum_name: enum_name.clone(),
            }),
            _ => invalid(format!("'{n}' is not scalar")),
        }
    }
    fn map(&self, n: &str) -> Result<(&str, &ScalarType)> {
        if let VarType::Map { domain, codomain } = self.var(n)? {
            Ok((domain, codomain))
        } else {
            invalid(format!("'{n}' is not a map"))
        }
    }
    fn seq(&self, n: &str) -> Result<(u128, &[RecordFieldDecl])> {
        if let VarType::BoundedSeq {
            max_len,
            record_fields,
        } = self.var(n)?
        {
            Ok((self.bound(max_len)?, record_fields))
        } else {
            invalid(format!("'{n}' is not a sequence"))
        }
    }
    fn field(&self, s: &str, f: &str) -> Result<Sort> {
        let (_, fs) = self.seq(s)?;
        self.scalar(
            &fs.iter()
                .find(|v| v.name == f)
                .ok_or_else(|| ProtocolError::Validation(format!("unknown field {s}.{f}")))?
                .ty,
        )
    }
    fn bind(&self, e: &mut Env, n: &str, t: Sort) -> Result<()> {
        ident(n)?;
        require(
            self.ir.var_decl(n).is_none(),
            "local binder shadows a state variable",
        )?;
        e.insert(n.into(), t);
        Ok(())
    }
    fn sequence(&self, s: &SeqExpr, e: &Env, shape: Option<&[RecordFieldDecl]>) -> Result<u128> {
        match s {
            SeqExpr::Empty => Ok(0),
            SeqExpr::Var { name } | SeqExpr::Tail { seq: name } => {
                let (hi, fields) = self.seq(name)?;
                require(
                    shape.is_none_or(|v| v == fields),
                    "incompatible sequence record schemas",
                )?;
                Ok(hi)
            }
            SeqExpr::AppendRecord { seq, fields } => {
                let fs = match shape {
                    Some(fs) => fs,
                    None => {
                        if let SeqExpr::Var { name } = &**seq {
                            self.seq(name)?.1
                        } else {
                            return invalid("ambiguous append record type");
                        }
                    }
                };
                require(
                    fields.len() == fs.len(),
                    "append record has wrong field count",
                )?;
                for f in fs {
                    let v = fields.get(&f.name).ok_or_else(|| {
                        ProtocolError::Validation(format!("missing record field {}", f.name))
                    })?;
                    self.scalar(&f.ty)?.compatible(self.expr(v, e)?)?;
                }
                Ok(self.sequence(seq, e, Some(fs))? + 1)
            }
            SeqExpr::Concat { left, right } => {
                Ok(self.sequence(left, e, shape)? + self.sequence(right, e, shape)?)
            }
            SeqExpr::Ite {
                cond,
                then_seq,
                else_seq,
            } => {
                self.boolean(cond, e)?;
                Ok(self
                    .sequence(then_seq, e, shape)?
                    .max(self.sequence(else_seq, e, shape)?))
            }
        }
    }
    fn boolean(&self, x: &Expr, e: &Env) -> Result<()> {
        self.expr(x, e)?.compatible(Sort::Bool)
    }
    fn expr(&self, x: &Expr, e: &Env) -> Result<Sort> {
        use Expr::*;
        match x {
            BoolLit { .. } => Ok(Sort::Bool),
            IntLit { value } => self.num(*value),
            EnumLit { enum_name, variant } => self.num(self.ir.enum_index(enum_name, variant)?),
            ConstRef { name } => {
                let v = self.bound(&BoundExpr::Param { name: name.clone() })?;
                self.interval(if self.mode == Mode::Induction { 0 } else { v }, v)
            }
            DomainSize { domain } => self.interval(1, self.domain(domain)?.into()),
            VarRef { name } => e
                .get(name)
                .copied()
                .map(Ok)
                .unwrap_or_else(|| self.value(name)),
            Not { expr } => {
                self.boolean(expr, e)?;
                Ok(Sort::Bool)
            }
            And { items } | Or { items } => {
                for it in items {
                    self.boolean(it, e)?;
                }
                Ok(Sort::Bool)
            }
            Implies { lhs, rhs } | Iff { lhs, rhs } => {
                self.boolean(lhs, e)?;
                self.boolean(rhs, e)?;
                Ok(Sort::Bool)
            }
            Eq { lhs, rhs } | Ne { lhs, rhs } => {
                self.expr(lhs, e)?.compatible(self.expr(rhs, e)?)?;
                Ok(Sort::Bool)
            }
            Lt { lhs, rhs } | Le { lhs, rhs } | Gt { lhs, rhs } | Ge { lhs, rhs } => {
                self.expr(lhs, e)?.range()?;
                self.expr(rhs, e)?.range()?;
                Ok(Sort::Bool)
            }
            Add { lhs, rhs } | Sub { lhs, rhs } => {
                let (l, h) = self.expr(lhs, e)?.range()?;
                let (r, s) = self.expr(rhs, e)?.range()?;
                if matches!(x, Add { .. }) {
                    self.interval(l.saturating_add(r), h.saturating_add(s))
                } else {
                    require(
                        self.mode == Mode::Explicit || l >= s,
                        "cannot establish unsigned subtraction is defined",
                    )?;
                    self.interval(l.saturating_sub(s), h.saturating_sub(r))
                }
            }
            InSet { elem, candidates } => {
                let ty = self.expr(elem, e)?;
                for c in candidates {
                    ty.compatible(self.expr(c, e)?)?;
                }
                Ok(Sort::Bool)
            }
            Ite {
                cond,
                then_expr,
                else_expr,
            } => {
                self.boolean(cond, e)?;
                let a = self.expr(then_expr, e)?;
                let b = self.expr(else_expr, e)?;
                a.compatible(b)?;
                if let (Sort::Nat(l, h), Sort::Nat(r, s)) = (a, b) {
                    self.interval(l.min(r), h.max(s))
                } else {
                    Ok(a)
                }
            }
            Let { name, value, body } => {
                let mut sub = e.clone();
                self.bind(&mut sub, name, self.expr(value, e)?)?;
                self.expr(body, &sub)
            }
            MapIndex { map, index } => {
                let (d, t) = self.map(map)?;
                let (l, h) = self.expr(index, e)?.range()?;
                require(
                    h >= 1 && l <= self.domain(d)?.into(),
                    "map index is outside its domain",
                )?;
                self.scalar(t)
            }
            Count { var, domain, body } => {
                let hi = self.domain(domain)?.into();
                require(
                    !e.contains_key(var)
                        && !self.ir.constants.contains_key(var)
                        && !self.ir.domains.contains_key(var)
                        && !self.ir.enums.contains_key(var),
                    "count binder shadows an existing identifier",
                )?;
                let mut sub = e.clone();
                self.bind(&mut sub, var, self.interval(1, hi)?)?;
                self.boolean(body, &sub)?;
                self.interval(0, hi)
            }
            Forall { var, domain, body } | Exists { var, domain, body } => {
                let hi = match domain {
                    QuantDomain::Named { domain } => u128::from(self.domain(domain)?),
                    QuantDomain::SeqIndices { seq, .. } => self.seq(seq)?.0,
                };
                let mut sub = e.clone();
                self.bind(&mut sub, var, self.interval(1, hi)?)?;
                self.boolean(body, &sub)?;
                Ok(Sort::Bool)
            }
            SeqLen { seq } => self.interval(0, self.sequence(seq, e, None)?),
            SeqIsEmpty { seq } => {
                self.sequence(seq, e, None)?;
                Ok(Sort::Bool)
            }
            SeqHeadField { seq, field } => self.field(seq, field),
            SeqIndexField { seq, index, field } => {
                self.expr(index, e)?.range()?;
                self.field(seq, field)
            }
        }
    }

    fn init(&self, i: &VarInit) -> Result<()> {
        use VarInit::*;
        let n = i.var_name();
        let (ty, v) = match i {
            Bool { .. } => return self.value(n)?.compatible(Sort::Bool),
            MapConstBool { .. } => return self.scalar(self.map(n)?.1)?.compatible(Sort::Bool),
            SeqEmpty { .. } => return self.seq(n).map(|_| ()),
            Enum { variant, .. } => {
                if let VarType::Enum { enum_name } = self.var(n)? {
                    self.ir.enum_index(enum_name, variant)?;
                    return Ok(());
                }
                return invalid("enum initializer on non-enum");
            }
            MapConstEnum { variant, .. } => {
                if let ScalarType::Enum { enum_name } = self.map(n)?.1 {
                    self.ir.enum_index(enum_name, variant)?;
                    return Ok(());
                }
                return invalid("enum initializer on non-enum map");
            }
            DomainChoice { domain, .. } => {
                return require(
                    matches!(self.var(n)?,VarType::DomainRef{domain:d,..} if d==domain),
                    "domain choice has wrong domain",
                )
            }
            Int { value, .. } => (self.value(n)?, *value),
            MapConstInt { value, .. } => (self.scalar(self.map(n)?.1)?, *value),
        };
        let (lo, hi) = ty.range()?;
        require(
            (lo..=hi).contains(&u128::from(v)),
            "initial value outside declared range",
        )
    }
    // A zero-based counter's predecessor fits its type iff the old value
    // is positive. Prove this under the action guard in model_definedness.
    fn unit_decrement(&self, var: &str, value: &Expr) -> Result<bool> {
        Ok(matches!(value, Expr::Sub { lhs, rhs }
            if matches!(lhs.as_ref(), Expr::VarRef { name } if name == var)
            && matches!(rhs.as_ref(), Expr::IntLit { value: 1 }))
            && matches!(self.var(var)?, VarType::BoundedInt { min: 0, .. }))
    }
    fn update(&self, u: &VarUpdate, e: &Env) -> Result<()> {
        match u {
            VarUpdate::Scalar { var, value } if self.unit_decrement(var, value)? => Ok(()),
            VarUpdate::Scalar { var, value } => self.value(var)?.compatible(self.expr(value, e)?),
            VarUpdate::MapPoint { var, index, value }
            | VarUpdate::MapCondPoint {
                var, index, value, ..
            } => {
                if let VarUpdate::MapCondPoint { cond, .. } = u {
                    self.boolean(cond, e)?;
                }
                let (d, t) = self.map(var)?;
                let (l, h) = self.expr(index, e)?.range()?;
                require(
                    h >= 1 && l <= self.domain(d)?.into(),
                    "map write outside domain",
                )?;
                self.scalar(t)?.compatible(self.expr(value, e)?)
            }
            VarUpdate::MapTotal {
                var,
                domain,
                elem_var,
                value,
            } => {
                let (d, t) = self.map(var)?;
                require(d == domain, "map_total has wrong domain")?;
                let mut sub = e.clone();
                self.bind(
                    &mut sub,
                    elem_var,
                    self.interval(1, self.domain(d)?.into())?,
                )?;
                self.scalar(t)?.compatible(self.expr(value, &sub)?)
            }
            VarUpdate::Seq { var, value } => {
                let (_, fs) = self.seq(var)?;
                let hi = self.sequence(value, e, Some(fs))?;
                self.interval(0, hi).map(|_| ())
            }
        }
    }
}
// Polarity-directed grounding is sound in formula position. An equality, term
// binding or conditional test cannot substitute a one-sided quantifier approximation.
fn quantifier_context(value: &serde_json::Value, formula: bool) -> Result<()> {
    if let Some(xs) = value.as_array() {
        for x in xs {
            quantifier_context(x, formula)?;
        }
        return Ok(());
    }
    if let Some(obj) = value.as_object() {
        let op = obj.get("op").and_then(|o| o.as_str()).unwrap_or("");
        require(
            formula || !matches!(op, "forall" | "exists"),
            "quantifier in non-monotone term context",
        )?;
        for (key, v) in obj {
            // Quantifiers in a counted predicate are lowered to inner counts.
            let child = (op == "count" && key == "body")
                || formula
                    && match op {
                        "forall" | "exists" | "let" => key == "body",
                        "and" | "or" => key == "items",
                        "not" => key == "expr",
                        "implies" => key == "lhs" || key == "rhs",
                        "ite" => key == "then_expr" || key == "else_expr",
                        _ => false,
                    };
            quantifier_context(v, child)?;
        }
    }
    Ok(())
}
fn qcheck(x: &Expr, formula: bool) -> Result<()> {
    quantifier_context(&serde_json::to_value(x)?, formula)
}

pub(crate) fn check(ir: &ProtocolIr, mode: Mode) -> Result<()> {
    if mode == Mode::Induction {
        for f in ir
            .assumptions
            .iter()
            .chain(&ir.safety)
            .chain(&ir.inductive_invariants)
        {
            qcheck(&f.expr, true)?;
        }
        for a in &ir.actions {
            qcheck(&a.guard, true)?;
            for lb in &a.let_bindings {
                qcheck(&lb.value, false)?;
            }
            for u in &a.updates {
                quantifier_context(&serde_json::to_value(u)?, false)?;
            }
        }
        if let Some(s) = &ir.c3_spec {
            for f in s.ghost_invariants.iter().chain(&s.slot_invariants) {
                qcheck(&f.expr, false)?;
            }
            qcheck(&s.ownership_token.owned_predicate, false)?;
            qcheck(&s.ownership_token.retired_predicate, false)?;
        }
    }
    let c = Checker { ir, mode };
    let empty = Env::new();
    for name in ir
        .constants
        .keys()
        .chain(ir.enums.keys())
        .chain(ir.domains.keys())
    {
        ident(name)?;
    }
    for name in ir.domains.keys() {
        require(
            ir.domain_size(name)? <= 65535,
            "finite domain exceeds supported enumeration size",
        )?;
        c.interval(1, c.domain(name)?.into())?;
    }
    if mode == Mode::FiniteSmt {
        require(
            ir.actions.len() <= 255 && ir.enums.values().all(|v| v.len() <= 255),
            "action or enum count exceeds BV8",
        )?;
    }
    require(!ir.safety.is_empty(), "missing Safety clauses")?;
    for v in &ir.variables {
        ident(&v.name)?;
        match &v.ty {
            VarType::Map { domain, codomain } => {
                c.domain(domain)?;
                c.scalar(codomain)?;
            }
            VarType::BoundedSeq { record_fields, .. } => {
                let (hi, _) = c.seq(&v.name)?;
                require(
                    hi <= 32 && record_fields.len() <= 4,
                    "sequence exceeds supported layout",
                )?;
                for f in record_fields {
                    ident(&f.name)?;
                    c.scalar(&f.ty)?;
                }
            }
            _ => {
                c.value(&v.name)?;
            }
        }
    }
    let mut init_count = 1u64;
    for i in &ir.init {
        c.init(i)?;
        if let VarInit::DomainChoice { domain, .. } = i {
            init_count = init_count.saturating_mul(ir.domain_size(domain)?);
        }
    }
    require(
        init_count <= 65536,
        "initial Cartesian product exceeds 65536 states",
    )?;
    let mut total = 0u64;
    for a in &ir.actions {
        ident(&a.id)?;
        let mut e = empty.clone();
        let mut n = 1u64;
        for p in &a.params {
            require(!e.contains_key(p.name()), "duplicate action parameter")?;
            let t = match p {
                ActionParam::Bool { .. } => {
                    n = n.saturating_mul(2);
                    Sort::Bool
                }
                ActionParam::Domain { domain, .. } => {
                    n = n.saturating_mul(ir.domain_size(domain)?);
                    c.interval(1, c.domain(domain)?.into())?
                }
            };
            c.bind(&mut e, p.name(), t)?;
        }
        total = total.saturating_add(n);
        for b in &a.let_bindings {
            let t = c.expr(&b.value, &e)?;
            c.bind(&mut e, &b.name, t)?;
        }
        c.boolean(&a.guard, &e)?;
        for u in &a.updates {
            c.update(u, &e)?;
        }
    }
    require(total <= 65536, "action instance count exceeds 65536")?;
    for fs in [
        &ir.safety,
        &ir.inductive_invariants,
        &ir.assumptions,
        &ir.witnesses,
    ] {
        let mut seen = BTreeSet::new();
        for f in fs {
            ident(&f.id)?;
            require(seen.insert(&f.id), "duplicate formula identifier")?;
            c.boolean(&f.expr, &empty)?;
        }
    }
    if let Some(s) = &ir.c3_spec {
        let mut local = empty.clone();
        c.bind(
            &mut local,
            &s.slot_var,
            c.interval(1, c.domain(&s.domain)?.into())?,
        )?;
        for f in &s.ghost_invariants {
            c.boolean(&f.expr, &empty)?;
        }
        for f in &s.slot_invariants {
            c.boolean(&f.expr, &local)?;
        }
        c.boolean(&s.ownership_token.owned_predicate, &local)?;
        c.boolean(&s.ownership_token.retired_predicate, &local)?;
    }
    Ok(())
}
