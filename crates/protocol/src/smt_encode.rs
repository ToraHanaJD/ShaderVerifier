use crate::error::ProtocolError;
use crate::ir::{
    ActionDecl, ActionParam, BoundExpr, Expr, ProtocolIr, QuantDomain, ScalarType, SeqExpr,
    VarInit, VarType, VarUpdate,
};
use std::collections::BTreeMap;
use sv_smt::{SmtModelValue, SolverOutcome};

pub const FINITE_BV_BITS: usize = 8;
pub const UNBOUNDED_BV_BITS: usize = 65;

#[inline]
pub fn bv16_lit(v: u64) -> String {
    format!("#x{:02x}", v & 0xff)
}

#[inline]
pub fn bv64_lit(v: u64) -> String {
    format!("(_ bv{v} 65)")
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct SmtTerm {
    pub code: String,
    pub is_bool: bool,
}

impl SmtTerm {
    pub fn bool_term(code: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            is_bool: true,
        }
    }

    pub fn bv_term(code: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            is_bool: false,
        }
    }
}

mod cardinality;

pub fn smt_and(items: Vec<String>) -> String {
    sv_ir::smt_expr::balanced_and(&items)
}

pub fn smt_or(items: Vec<String>) -> String {
    sv_ir::smt_expr::balanced_or(&items)
}

fn bv_sum(terms: &[String], zero: &str) -> String {
    match terms {
        [] => zero.into(),
        [only] => only.clone(),
        _ => {
            let (a, b) = terms.split_at(terms.len() / 2);
            format!("(bvadd {} {})", bv_sum(a, zero), bv_sum(b, zero))
        }
    }
}

/// Optional permutation view over a single symmetric domain for symmetry equivariance proofs.
#[derive(Debug, Clone)]
pub struct PermView<'a> {
    pub domain: &'a str,
    /// `perm[k - 1] = pi(k)` (1-based) for `k in 1..=N`.
    pub perm: &'a [usize],
    /// `inv[k - 1] = pi^{-1}(k)` (1-based) for `k in 1..=N`.
    pub inv: &'a [usize],
}

impl<'a> PermView<'a> {
    fn map_value_expr(&self, raw_bv: &str, _allow_zero: bool) -> String {
        let n = self.perm.len();
        // Map every domain element k in 1..=n to pi(k), preserving 0 (unused seq tail / none) as raw_bv!
        let mut acc = raw_bv.to_string();
        for i in (0..n).rev() {
            let k = (i + 1) as u64;
            let mapped = self.perm[i] as u64;
            acc = format!(
                "(ite (= {raw_bv} {}) {} {acc})",
                bv16_lit(k),
                bv16_lit(mapped)
            );
        }
        acc
    }
}

fn scalar_is_bool(ty: &ScalarType) -> bool {
    matches!(ty, ScalarType::Bool)
}

fn scalar_sort_bv16(ty: &ScalarType) -> &'static str {
    if scalar_is_bool(ty) {
        "Bool"
    } else {
        "(_ BitVec 8)"
    }
}

fn var_type_is_bool(ty: &VarType) -> bool {
    matches!(ty, VarType::Bool)
}

fn scalar_bounds_finite(ir: &ProtocolIr, ty: &ScalarType) -> Result<(u64, u64), ProtocolError> {
    match ty {
        ScalarType::Bool => Ok((0, 1)),
        ScalarType::BoundedInt { min, max } => Ok((*min, max.eval_finite(ir)?)),
        ScalarType::Enum { enum_name } => {
            let vs = ir
                .enums
                .get(enum_name)
                .ok_or_else(|| ProtocolError::Smt(format!("unknown enum '{enum_name}'")))?;
            Ok((0, vs.len().saturating_sub(1) as u64))
        }
        ScalarType::DomainRef {
            domain,
            allow_zero_none,
        } => {
            let sz = ir.domain_size(domain)?;
            Ok((if *allow_zero_none { 0 } else { 1 }, sz))
        }
    }
}

/// Declare all `QF_BV` state variables for state prefix `prefix` (e.g. `"s0"`).
pub fn declare_finite_state(
    ir: &ProtocolIr,
    prefix: &str,
    decls: &mut Vec<String>,
) -> Result<(), ProtocolError> {
    for v in &ir.variables {
        match &v.ty {
            VarType::Bool => {
                decls.push(format!("(declare-const {prefix}__{} Bool)", v.name));
            }
            VarType::BoundedInt { .. } | VarType::Enum { .. } | VarType::DomainRef { .. } => {
                decls.push(format!("(declare-const {prefix}__{} (_ BitVec 8))", v.name));
            }
            VarType::Map { domain, codomain } => {
                let sz = ir.domain_size(domain)?;
                let sort = scalar_sort_bv16(codomain);
                for k in 1..=sz {
                    decls.push(format!("(declare-const {prefix}__{}__{k} {sort})", v.name));
                }
            }
            VarType::BoundedSeq {
                max_len,
                record_fields,
            } => {
                let ml = max_len.eval_finite(ir)?;
                decls.push(format!(
                    "(declare-const {prefix}__{}__len (_ BitVec 8))",
                    v.name
                ));
                for pos in 1..=ml {
                    for f in record_fields {
                        let sort = scalar_sort_bv16(&f.ty);
                        decls.push(format!(
                            "(declare-const {prefix}__{}__{pos}__{} {sort})",
                            v.name, f.name
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Domain & range TypeOK constraint for a `QF_BV` state `prefix`.
pub fn encode_finite_type_ok(ir: &ProtocolIr, prefix: &str) -> Result<String, ProtocolError> {
    let mut parts = Vec::new();
    for v in &ir.variables {
        match &v.ty {
            VarType::Bool => {}
            VarType::BoundedInt { min, max } => {
                let hi = max.eval_finite(ir)?;
                let sym = format!("{prefix}__{}", v.name);
                if *min > 0 {
                    parts.push(format!("(bvuge {sym} {})", bv16_lit(*min)));
                }
                parts.push(format!("(bvule {sym} {})", bv16_lit(hi)));
            }
            VarType::Enum { enum_name } => {
                let vs = ir
                    .enums
                    .get(enum_name)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown enum '{enum_name}'")))?;
                let sym = format!("{prefix}__{}", v.name);
                parts.push(format!("(bvult {sym} {})", bv16_lit(vs.len() as u64)));
            }
            VarType::DomainRef {
                domain,
                allow_zero_none,
            } => {
                let sz = ir.domain_size(domain)?;
                let sym = format!("{prefix}__{}", v.name);
                if !allow_zero_none {
                    parts.push(format!("(bvuge {sym} {})", bv16_lit(1)));
                }
                parts.push(format!("(bvule {sym} {})", bv16_lit(sz)));
            }
            VarType::Map { domain, codomain } => {
                if !scalar_is_bool(codomain) {
                    let sz = ir.domain_size(domain)?;
                    let (lo, hi) = scalar_bounds_finite(ir, codomain)?;
                    for k in 1..=sz {
                        let sym = format!("{prefix}__{}__{k}", v.name);
                        if lo > 0 {
                            parts.push(format!("(bvuge {sym} {})", bv16_lit(lo)));
                        }
                        parts.push(format!("(bvule {sym} {})", bv16_lit(hi)));
                    }
                }
            }
            VarType::BoundedSeq {
                max_len,
                record_fields,
            } => {
                let ml = max_len.eval_finite(ir)?;
                let lsym = format!("{prefix}__{}__len", v.name);
                parts.push(format!("(bvule {lsym} {})", bv16_lit(ml)));
                for pos in 1..=ml {
                    let in_range = format!("(bvule {} {lsym})", bv16_lit(pos));
                    for f in record_fields {
                        let fsym = format!("{prefix}__{}__{pos}__{}", v.name, f.name);
                        if scalar_is_bool(&f.ty) {
                            parts.push(format!("(=> (not {in_range}) (not {fsym}))"));
                        } else {
                            let (lo, hi) = scalar_bounds_finite(ir, &f.ty)?;
                            let mut active_b = Vec::new();
                            if lo > 0 {
                                active_b.push(format!("(bvuge {fsym} {})", bv16_lit(lo)));
                            }
                            active_b.push(format!("(bvule {fsym} {})", bv16_lit(hi)));
                            parts.push(format!("(=> {in_range} {})", smt_and(active_b)));
                            parts.push(format!("(=> (not {in_range}) (= {fsym} {}))", bv16_lit(0)));
                        }
                    }
                }
            }
        }
    }
    Ok(smt_and(parts))
}

fn read_finite_scalar(
    ir: &ProtocolIr,
    prefix: &str,
    perm: Option<&PermView<'_>>,
    var_name: &str,
) -> Result<SmtTerm, ProtocolError> {
    let decl = ir
        .var_decl(var_name)
        .ok_or_else(|| ProtocolError::Smt(format!("unknown state var '{var_name}'")))?;
    let raw = format!("{prefix}__{var_name}");
    if var_type_is_bool(&decl.ty) {
        return Ok(SmtTerm::bool_term(raw));
    }
    if let VarType::DomainRef {
        domain,
        allow_zero_none,
    } = &decl.ty
    {
        if let Some(pv) = perm {
            if pv.domain == domain {
                return Ok(SmtTerm::bv_term(pv.map_value_expr(&raw, *allow_zero_none)));
            }
        }
    }
    Ok(SmtTerm::bv_term(raw))
}

fn read_finite_map_at_const(
    ir: &ProtocolIr,
    prefix: &str,
    perm: Option<&PermView<'_>>,
    map_name: &str,
    k: u64,
) -> Result<SmtTerm, ProtocolError> {
    let decl = ir
        .var_decl(map_name)
        .ok_or_else(|| ProtocolError::Smt(format!("unknown map '{map_name}'")))?;
    let VarType::Map { domain, codomain } = &decl.ty else {
        return Err(ProtocolError::Smt(format!("'{map_name}' is not a map")));
    };
    let src_k = match perm {
        Some(pv) if pv.domain == domain => pv.inv[(k as usize) - 1] as u64,
        _ => k,
    };
    let raw = format!("{prefix}__{map_name}__{src_k}");
    if scalar_is_bool(codomain) {
        return Ok(SmtTerm::bool_term(raw));
    }
    if let ScalarType::DomainRef {
        domain: val_dom,
        allow_zero_none,
    } = codomain
    {
        if let Some(pv) = perm {
            if pv.domain == val_dom {
                return Ok(SmtTerm::bv_term(pv.map_value_expr(&raw, *allow_zero_none)));
            }
        }
    }
    Ok(SmtTerm::bv_term(raw))
}

fn read_finite_seq_field_at_const(
    ir: &ProtocolIr,
    prefix: &str,
    perm: Option<&PermView<'_>>,
    seq_name: &str,
    pos: u64,
    field_name: &str,
) -> Result<SmtTerm, ProtocolError> {
    let decl = ir
        .var_decl(seq_name)
        .ok_or_else(|| ProtocolError::Smt(format!("unknown seq '{seq_name}'")))?;
    let VarType::BoundedSeq { record_fields, .. } = &decl.ty else {
        return Err(ProtocolError::Smt(format!("'{seq_name}' is not a seq")));
    };
    let f = record_fields
        .iter()
        .find(|f| f.name == field_name)
        .ok_or_else(|| {
            ProtocolError::Smt(format!("seq '{seq_name}' missing field '{field_name}'"))
        })?;
    let raw = format!("{prefix}__{seq_name}__{pos}__{field_name}");
    if scalar_is_bool(&f.ty) {
        return Ok(SmtTerm::bool_term(raw));
    }
    if let ScalarType::DomainRef {
        domain: val_dom,
        allow_zero_none,
    } = &f.ty
    {
        if let Some(pv) = perm {
            if pv.domain == val_dom {
                return Ok(SmtTerm::bv_term(pv.map_value_expr(&raw, *allow_zero_none)));
            }
        }
    }
    Ok(SmtTerm::bv_term(raw))
}

fn try_const_u64(ir: &ProtocolIr, env: &BTreeMap<String, SmtTerm>, expr: &Expr) -> Option<u64> {
    match expr {
        Expr::IntLit { value } => Some(*value),
        Expr::ConstRef { name } => ir.constants.get(name).map(|c| c.value),
        Expr::DomainSize { domain } => ir.domain_size(domain).ok(),
        Expr::VarRef { name } => {
            let t = env.get(name)?;
            if t.is_bool {
                return None;
            }
            t.code
                .strip_prefix("#x")
                .and_then(|h| u64::from_str_radix(h, 16).ok())
        }
        Expr::Add { lhs, rhs } => {
            try_const_u64(ir, env, lhs)?.checked_add(try_const_u64(ir, env, rhs)?)
        }
        Expr::Sub { lhs, rhs } => {
            try_const_u64(ir, env, lhs)?.checked_sub(try_const_u64(ir, env, rhs)?)
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_finite_seq_update_clauses(
    ir: &ProtocolIr,
    pre: &str,
    post: &str,
    perm: Option<&PermView<'_>>,
    env: &BTreeMap<String, SmtTerm>,
    var_name: &str,
    ml: usize,
    record_fields: &[crate::ir::RecordFieldDecl],
    value: &SeqExpr,
) -> Result<String, ProtocolError> {
    if let SeqExpr::Ite {
        cond,
        then_seq,
        else_seq,
    } = value
    {
        let c = encode_finite_expr(ir, pre, perm, env, cond)?;
        let t_cl = encode_finite_seq_update_clauses(
            ir,
            pre,
            post,
            perm,
            env,
            var_name,
            ml,
            record_fields,
            then_seq,
        )?;
        let e_cl = encode_finite_seq_update_clauses(
            ir,
            pre,
            post,
            perm,
            env,
            var_name,
            ml,
            record_fields,
            else_seq,
        )?;
        return Ok(format!(
            "(and (=> {} {t_cl}) (=> (not {}) {e_cl}))",
            c.code, c.code
        ));
    }
    if let SeqExpr::Var { name } = value {
        if name == var_name {
            let mut eqs = Vec::with_capacity(1 + ml * record_fields.len());
            eqs.push(format!(
                "(= {post}__{var_name}__len {pre}__{var_name}__len)"
            ));
            for pos in 1..=ml {
                for f in record_fields {
                    let a = read_finite_seq_field_at_const(
                        ir, pre, perm, var_name, pos as u64, &f.name,
                    )?;
                    let b = read_finite_seq_field_at_const(
                        ir, post, perm, var_name, pos as u64, &f.name,
                    )?;
                    eqs.push(format!("(= {} {})", b.code, a.code));
                }
            }
            return Ok(smt_and(eqs));
        }
    }
    if let SeqExpr::Concat { left, right } = value {
        let l = encode_finite_seq(ir, pre, perm, env, left, ml, record_fields)?;
        let r = encode_finite_seq(ir, pre, perm, env, right, ml, record_fields)?;
        let mut lets = Vec::new();
        lets.push(format!("(__clen {})", l.len_term));
        lets.push(format!("(__nlen (bvadd {} {}))", l.len_term, r.len_term));
        for rp in 1..=r.slots.len() {
            for f in record_fields {
                lets.push(format!(
                    "(__r_{rp}_{} {})",
                    f.name,
                    r.slots[rp - 1][&f.name].code
                ));
            }
        }
        let mut eqs = Vec::with_capacity(1 + ml * record_fields.len());
        eqs.push(format!("(= {post}__{var_name}__len __nlen)"));
        for pos in 1..=ml {
            let pos_bv = bv16_lit(pos as u64);
            let in_left = format!("(bvule {pos_bv} __clen)");
            let in_total = format!("(bvule {pos_bv} __nlen)");
            let rp_max = pos.min(r.slots.len());
            for f in record_fields {
                let post_f =
                    read_finite_seq_field_at_const(ir, post, perm, var_name, pos as u64, &f.name)?;
                let zero_t = if post_f.is_bool {
                    "false".to_string()
                } else {
                    bv16_lit(0)
                };
                let mut r_pick = zero_t.clone();
                for rp in (1..=rp_max).rev() {
                    let expected_l = (pos - rp) as u64;
                    r_pick = format!(
                        "(ite (= __clen {}) __r_{rp}_{} {r_pick})",
                        bv16_lit(expected_l),
                        f.name
                    );
                }
                let rhs = format!(
                    "(ite {in_left} {} (ite {in_total} {r_pick} {zero_t}))",
                    l.slots[pos - 1][&f.name].code
                );
                eqs.push(format!("(= {} {rhs})", post_f.code));
            }
        }
        return Ok(format!("(let ({}) {})", lets.join(" "), smt_and(eqs)));
    }
    let sval = encode_finite_seq(ir, pre, perm, env, value, ml, record_fields)?;
    let mut eqs = Vec::with_capacity(1 + ml * record_fields.len());
    eqs.push(format!("(= {post}__{var_name}__len {})", sval.len_term));
    for pos in 1..=ml {
        for f in record_fields {
            let post_f =
                read_finite_seq_field_at_const(ir, post, perm, var_name, pos as u64, &f.name)?;
            let rhs = &sval.slots[pos - 1][&f.name];
            eqs.push(format!("(= {} {})", post_f.code, rhs.code));
        }
    }
    Ok(smt_and(eqs))
}

#[derive(Debug, Clone)]
struct FiniteSeqVal {
    len_term: String,
    /// `slots[pos - 1][field_name]` = `SmtTerm` for `pos in 1..=cap`
    slots: Vec<BTreeMap<String, SmtTerm>>,
}

fn encode_finite_seq(
    ir: &ProtocolIr,
    prefix: &str,
    perm: Option<&PermView<'_>>,
    env: &BTreeMap<String, SmtTerm>,
    seq: &SeqExpr,
    target_cap: usize,
    record_fields: &[crate::ir::RecordFieldDecl],
) -> Result<FiniteSeqVal, ProtocolError> {
    match seq {
        SeqExpr::Empty => {
            let mut slots = Vec::with_capacity(target_cap);
            for _ in 0..target_cap {
                let mut m = BTreeMap::new();
                for f in record_fields {
                    let fnm = &f.name;
                    m.insert(fnm.clone(), zero_term_for_field(f));
                }
                slots.push(m);
            }
            Ok(FiniteSeqVal {
                len_term: bv16_lit(0),
                slots,
            })
        }
        SeqExpr::Var { name } => {
            let decl = ir
                .var_decl(name)
                .ok_or_else(|| ProtocolError::Smt(format!("unknown seq '{name}'")))?;
            let VarType::BoundedSeq {
                max_len,
                record_fields,
            } = &decl.ty
            else {
                return Err(ProtocolError::Smt(format!("'{name}' is not a seq")));
            };
            let ml = max_len.eval_finite(ir)? as usize;
            let cap = target_cap.max(ml);
            let mut slots = Vec::with_capacity(cap);
            for pos in 1..=cap {
                let mut m = BTreeMap::new();
                for f in record_fields {
                    if pos <= ml {
                        m.insert(
                            f.name.clone(),
                            read_finite_seq_field_at_const(
                                ir, prefix, perm, name, pos as u64, &f.name,
                            )?,
                        );
                    } else if scalar_is_bool(&f.ty) {
                        m.insert(f.name.clone(), SmtTerm::bool_term("false"));
                    } else {
                        m.insert(f.name.clone(), SmtTerm::bv_term(bv16_lit(0)));
                    }
                }
                slots.push(m);
            }
            Ok(FiniteSeqVal {
                len_term: format!("{prefix}__{name}__len"),
                slots,
            })
        }
        SeqExpr::AppendRecord { seq, fields } => {
            let base = encode_finite_seq(ir, prefix, perm, env, seq, target_cap, record_fields)?;
            let mut enc_fields = BTreeMap::new();
            for (fnm, fexpr) in fields {
                enc_fields.insert(
                    fnm.clone(),
                    encode_finite_expr(ir, prefix, perm, env, fexpr)?,
                );
            }
            let new_len = format!("(bvadd {} {})", base.len_term, bv16_lit(1));
            let mut slots = Vec::with_capacity(target_cap);
            for pos in 1..=target_cap {
                let mut m = BTreeMap::new();
                let is_append_pos = format!("(= {} {})", bv16_lit(pos as u64), new_len);
                for f in record_fields {
                    let fnm = &f.name;
                    let old_t = &base.slots[pos - 1][fnm];
                    let new_t = enc_fields.get(fnm).ok_or_else(|| {
                        ProtocolError::Smt(format!("AppendRecord missing field '{fnm}'"))
                    })?;
                    let code = format!("(ite {is_append_pos} {} {})", new_t.code, old_t.code);
                    m.insert(
                        fnm.clone(),
                        SmtTerm {
                            code,
                            is_bool: new_t.is_bool,
                        },
                    );
                }
                slots.push(m);
            }
            Ok(FiniteSeqVal {
                len_term: new_len,
                slots,
            })
        }
        SeqExpr::Concat { left, right } => {
            let l = encode_finite_seq(ir, prefix, perm, env, left, target_cap, record_fields)?;
            let r = encode_finite_seq(ir, prefix, perm, env, right, target_cap, record_fields)?;
            let new_len = format!("(bvadd {} {})", l.len_term, r.len_term);
            let mut slots = Vec::with_capacity(target_cap);
            for pos in 1..=target_cap {
                let pos_bv = bv16_lit(pos as u64);
                let in_left = format!("(bvule {pos_bv} {})", l.len_term);
                let in_total = format!("(bvule {pos_bv} {new_len})");
                let mut m = BTreeMap::new();
                for f in record_fields {
                    let fnm = &f.name;
                    let is_bool = l.slots[0][fnm].is_bool;
                    let zero_t = if is_bool {
                        "false".to_string()
                    } else {
                        bv16_lit(0)
                    };
                    let mut r_pick = zero_t.clone();
                    // pos - left.len == rp  <=>  left.len == pos - rp (for 1 <= rp <= min(pos, r.len_cap))!
                    // Zero bvsub hardware subtractors and half the branching depth!
                    let rp_max = pos.min(r.slots.len());
                    for rp in (1..=rp_max).rev() {
                        let expected_left_len = (pos - rp) as u64;
                        r_pick = format!(
                            "(ite (= {} {}) {} {r_pick})",
                            l.len_term,
                            bv16_lit(expected_left_len),
                            r.slots[rp - 1][fnm].code
                        );
                    }
                    let code = format!(
                        "(ite {in_left} {} (ite {in_total} {r_pick} {zero_t}))",
                        l.slots[pos - 1][fnm].code
                    );
                    m.insert(fnm.clone(), SmtTerm { code, is_bool });
                }
                slots.push(m);
            }
            Ok(FiniteSeqVal {
                len_term: new_len,
                slots,
            })
        }
        SeqExpr::Tail { seq } => {
            let base = encode_finite_seq(
                ir,
                prefix,
                perm,
                env,
                &SeqExpr::Var { name: seq.clone() },
                target_cap,
                record_fields,
            )?;
            let new_len = format!("(bvsub {} {})", base.len_term, bv16_lit(1));
            let mut slots = Vec::with_capacity(target_cap);
            for pos in 1..=target_cap {
                let mut m = BTreeMap::new();
                for f in record_fields {
                    let fnm = &f.name;
                    let is_bool = base.slots[0][fnm].is_bool;
                    let zero_t = if is_bool {
                        "false".to_string()
                    } else {
                        bv16_lit(0)
                    };
                    if pos < base.slots.len() {
                        let keep = format!("(bvule {} {new_len})", bv16_lit(pos as u64));
                        let code = format!("(ite {keep} {} {zero_t})", base.slots[pos][fnm].code);
                        m.insert(fnm.clone(), SmtTerm { code, is_bool });
                    } else {
                        m.insert(
                            fnm.clone(),
                            SmtTerm {
                                code: zero_t,
                                is_bool,
                            },
                        );
                    }
                }
                slots.push(m);
            }
            Ok(FiniteSeqVal {
                len_term: new_len,
                slots,
            })
        }
        SeqExpr::Ite {
            cond,
            then_seq,
            else_seq,
        } => {
            let ct = encode_finite_expr(ir, prefix, perm, env, cond)?;
            let ts = encode_finite_seq(ir, prefix, perm, env, then_seq, target_cap, record_fields)?;
            let es = encode_finite_seq(ir, prefix, perm, env, else_seq, target_cap, record_fields)?;
            let len_term = format!("(ite {} {} {})", ct.code, ts.len_term, es.len_term);
            let mut slots = Vec::with_capacity(target_cap);
            for pos in 0..target_cap {
                let mut m = BTreeMap::new();
                for f in record_fields {
                    let fnm = &f.name;
                    let tt = &ts.slots[pos][fnm];
                    let et = &es.slots[pos][fnm];
                    let code = format!("(ite {} {} {})", ct.code, tt.code, et.code);
                    m.insert(
                        fnm.clone(),
                        SmtTerm {
                            code,
                            is_bool: tt.is_bool,
                        },
                    );
                }
                slots.push(m);
            }
            Ok(FiniteSeqVal { len_term, slots })
        }
    }
}

fn seq_len_term_finite(
    ir: &ProtocolIr,
    prefix: &str,
    perm: Option<&PermView<'_>>,
    env: &BTreeMap<String, SmtTerm>,
    seq: &SeqExpr,
) -> Result<String, ProtocolError> {
    match seq {
        SeqExpr::Empty => Ok(bv16_lit(0)),
        SeqExpr::Var { name } => Ok(format!("{prefix}__{name}__len")),
        SeqExpr::AppendRecord { seq, .. } => Ok(format!(
            "(bvadd {} {})",
            seq_len_term_finite(ir, prefix, perm, env, seq)?,
            bv16_lit(1)
        )),
        SeqExpr::Concat { left, right } => Ok(format!(
            "(bvadd {} {})",
            seq_len_term_finite(ir, prefix, perm, env, left)?,
            seq_len_term_finite(ir, prefix, perm, env, right)?
        )),
        SeqExpr::Tail { seq } => Ok(format!("(bvsub {prefix}__{seq}__len {})", bv16_lit(1))),
        SeqExpr::Ite {
            cond,
            then_seq,
            else_seq,
        } => {
            let c = encode_finite_expr(ir, prefix, perm, env, cond)?;
            let t = seq_len_term_finite(ir, prefix, perm, env, then_seq)?;
            let e = seq_len_term_finite(ir, prefix, perm, env, else_seq)?;
            Ok(format!("(ite {} {t} {e})", c.code))
        }
    }
}

pub fn encode_finite_expr(
    ir: &ProtocolIr,
    prefix: &str,
    perm: Option<&PermView<'_>>,
    env: &BTreeMap<String, SmtTerm>,
    expr: &Expr,
) -> Result<SmtTerm, ProtocolError> {
    match expr {
        Expr::BoolLit { value } => Ok(SmtTerm::bool_term(if *value { "true" } else { "false" })),
        Expr::IntLit { value } => Ok(SmtTerm::bv_term(bv16_lit(*value))),
        Expr::EnumLit { enum_name, variant } => Ok(SmtTerm::bv_term(bv16_lit(
            ir.enum_index(enum_name, variant)?,
        ))),
        Expr::ConstRef { name } => {
            let v = ir
                .constants
                .get(name)
                .map(|c| c.value)
                .ok_or_else(|| ProtocolError::Smt(format!("unknown constant '{name}'")))?;
            Ok(SmtTerm::bv_term(bv16_lit(v)))
        }
        Expr::DomainSize { domain } => Ok(SmtTerm::bv_term(bv16_lit(ir.domain_size(domain)?))),
        Expr::VarRef { name } => {
            if let Some(t) = env.get(name) {
                Ok(t.clone())
            } else {
                read_finite_scalar(ir, prefix, perm, name)
            }
        }
        Expr::Not { expr } => {
            let t = encode_finite_expr(ir, prefix, perm, env, expr)?;
            Ok(SmtTerm::bool_term(format!("(not {})", t.code)))
        }
        Expr::And { items } => {
            let mut parts = Vec::with_capacity(items.len());
            for it in items {
                parts.push(encode_finite_expr(ir, prefix, perm, env, it)?.code);
            }
            Ok(SmtTerm::bool_term(smt_and(parts)))
        }
        Expr::Or { items } => {
            let mut parts = Vec::with_capacity(items.len());
            for it in items {
                parts.push(encode_finite_expr(ir, prefix, perm, env, it)?.code);
            }
            Ok(SmtTerm::bool_term(smt_or(parts)))
        }
        Expr::Implies { lhs, rhs } => {
            let l = encode_finite_expr(ir, prefix, perm, env, lhs)?;
            let r = encode_finite_expr(ir, prefix, perm, env, rhs)?;
            Ok(SmtTerm::bool_term(format!("(=> {} {})", l.code, r.code)))
        }
        Expr::Iff { lhs, rhs } => {
            let l = encode_finite_expr(ir, prefix, perm, env, lhs)?;
            let r = encode_finite_expr(ir, prefix, perm, env, rhs)?;
            Ok(SmtTerm::bool_term(format!("(= {} {})", l.code, r.code)))
        }
        Expr::Eq { lhs, rhs } => {
            let l = encode_finite_expr(ir, prefix, perm, env, lhs)?;
            let r = encode_finite_expr(ir, prefix, perm, env, rhs)?;
            Ok(SmtTerm::bool_term(format!("(= {} {})", l.code, r.code)))
        }
        Expr::Ne { lhs, rhs } => {
            let l = encode_finite_expr(ir, prefix, perm, env, lhs)?;
            let r = encode_finite_expr(ir, prefix, perm, env, rhs)?;
            Ok(SmtTerm::bool_term(format!(
                "(not (= {} {}))",
                l.code, r.code
            )))
        }
        Expr::Lt { lhs, rhs } => {
            let l = encode_finite_expr(ir, prefix, perm, env, lhs)?;
            let r = encode_finite_expr(ir, prefix, perm, env, rhs)?;
            Ok(SmtTerm::bool_term(format!("(bvult {} {})", l.code, r.code)))
        }
        Expr::Le { lhs, rhs } => {
            let l = encode_finite_expr(ir, prefix, perm, env, lhs)?;
            let r = encode_finite_expr(ir, prefix, perm, env, rhs)?;
            Ok(SmtTerm::bool_term(format!("(bvule {} {})", l.code, r.code)))
        }
        Expr::Gt { lhs, rhs } => {
            let l = encode_finite_expr(ir, prefix, perm, env, lhs)?;
            let r = encode_finite_expr(ir, prefix, perm, env, rhs)?;
            Ok(SmtTerm::bool_term(format!("(bvugt {} {})", l.code, r.code)))
        }
        Expr::Ge { lhs, rhs } => {
            let l = encode_finite_expr(ir, prefix, perm, env, lhs)?;
            let r = encode_finite_expr(ir, prefix, perm, env, rhs)?;
            Ok(SmtTerm::bool_term(format!("(bvuge {} {})", l.code, r.code)))
        }
        Expr::InSet { elem, candidates } => {
            let e = encode_finite_expr(ir, prefix, perm, env, elem)?;
            let mut parts = Vec::with_capacity(candidates.len());
            for c in candidates {
                let ct = encode_finite_expr(ir, prefix, perm, env, c)?;
                parts.push(format!("(= {} {})", e.code, ct.code));
            }
            Ok(SmtTerm::bool_term(smt_or(parts)))
        }
        Expr::Add { lhs, rhs } => {
            let l = encode_finite_expr(ir, prefix, perm, env, lhs)?;
            let r = encode_finite_expr(ir, prefix, perm, env, rhs)?;
            Ok(SmtTerm::bv_term(format!("(bvadd {} {})", l.code, r.code)))
        }
        Expr::Sub { lhs, rhs } => {
            let l = encode_finite_expr(ir, prefix, perm, env, lhs)?;
            let r = encode_finite_expr(ir, prefix, perm, env, rhs)?;
            Ok(SmtTerm::bv_term(format!("(bvsub {} {})", l.code, r.code)))
        }
        Expr::Ite {
            cond,
            then_expr,
            else_expr,
        } => {
            let c = encode_finite_expr(ir, prefix, perm, env, cond)?;
            let t = encode_finite_expr(ir, prefix, perm, env, then_expr)?;
            let e = encode_finite_expr(ir, prefix, perm, env, else_expr)?;
            Ok(SmtTerm {
                code: format!("(ite {} {} {})", c.code, t.code, e.code),
                is_bool: t.is_bool,
            })
        }
        Expr::Let { name, value, body } => {
            let v = encode_finite_expr(ir, prefix, perm, env, value)?;
            let mut env2 = env.clone();
            env2.insert(name.clone(), v);
            encode_finite_expr(ir, prefix, perm, &env2, body)
        }
        Expr::MapIndex { map, index } => {
            let decl = ir
                .var_decl(map)
                .ok_or_else(|| ProtocolError::Smt(format!("unknown map '{map}'")))?;
            let VarType::Map { domain, codomain } = &decl.ty else {
                return Err(ProtocolError::Smt(format!("'{map}' is not a map")));
            };
            let sz = ir.domain_size(domain)?;
            if let Some(k) = try_const_u64(ir, env, index) {
                if k >= 1 && k <= sz {
                    return read_finite_map_at_const(ir, prefix, perm, map, k);
                }
            }
            let idx_t = encode_finite_expr(ir, prefix, perm, env, index)?;
            let mut acc = read_finite_map_at_const(ir, prefix, perm, map, sz)?.code;
            for k in (1..sz).rev() {
                let vk = read_finite_map_at_const(ir, prefix, perm, map, k)?.code;
                acc = format!("(ite (= {} {}) {vk} {acc})", idx_t.code, bv16_lit(k));
            }
            Ok(SmtTerm {
                code: acc,
                is_bool: scalar_is_bool(codomain),
            })
        }
        Expr::Count { var, domain, body } => {
            let size = ir.domain_size(domain)?;
            let mut parts = Vec::with_capacity(size as usize);
            let mut local = env.clone();
            // Enumerate the entire domain in either view. Map reads apply the inverse permutation.
            for k in 1..=size {
                local.insert(var.clone(), SmtTerm::bv_term(bv16_lit(k)));
                let predicate = encode_finite_expr(ir, prefix, perm, &local, body)?;
                parts.push(format!("(ite {} #x01 #x00)", predicate.code));
            }
            Ok(SmtTerm::bv_term(bv_sum(&parts, "#x00")))
        }
        Expr::Forall { var, domain, body } => match domain {
            QuantDomain::Named { domain } => {
                let sz = ir.domain_size(domain)?;
                let mut parts = Vec::with_capacity(sz as usize);
                for k in 1..=sz {
                    let mut env2 = env.clone();
                    env2.insert(var.clone(), SmtTerm::bv_term(bv16_lit(k)));
                    parts.push(encode_finite_expr(ir, prefix, perm, &env2, body)?.code);
                }
                Ok(SmtTerm::bool_term(smt_and(parts)))
            }
            QuantDomain::SeqIndices { seq, exclude_last } => {
                let decl = ir
                    .var_decl(seq)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown seq '{seq}'")))?;
                let VarType::BoundedSeq { max_len, .. } = &decl.ty else {
                    return Err(ProtocolError::Smt(format!("'{seq}' is not a seq")));
                };
                let ml = max_len.eval_finite(ir)?;
                let len_sym = format!("{prefix}__{seq}__len");
                let hi = if *exclude_last {
                    ml.saturating_sub(1)
                } else {
                    ml
                };
                let mut parts = Vec::with_capacity(hi as usize);
                for k in 1..=hi {
                    let guard = if *exclude_last {
                        format!("(bvult {} {len_sym})", bv16_lit(k))
                    } else {
                        format!("(bvule {} {len_sym})", bv16_lit(k))
                    };
                    let mut env2 = env.clone();
                    env2.insert(var.clone(), SmtTerm::bv_term(bv16_lit(k)));
                    let b = encode_finite_expr(ir, prefix, perm, &env2, body)?.code;
                    parts.push(format!("(=> {guard} {b})"));
                }
                Ok(SmtTerm::bool_term(smt_and(parts)))
            }
        },
        Expr::Exists { var, domain, body } => match domain {
            QuantDomain::Named { domain } => {
                let sz = ir.domain_size(domain)?;
                let mut parts = Vec::with_capacity(sz as usize);
                for k in 1..=sz {
                    let mut env2 = env.clone();
                    env2.insert(var.clone(), SmtTerm::bv_term(bv16_lit(k)));
                    parts.push(encode_finite_expr(ir, prefix, perm, &env2, body)?.code);
                }
                Ok(SmtTerm::bool_term(smt_or(parts)))
            }
            QuantDomain::SeqIndices { seq, exclude_last } => {
                let decl = ir
                    .var_decl(seq)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown seq '{seq}'")))?;
                let VarType::BoundedSeq { max_len, .. } = &decl.ty else {
                    return Err(ProtocolError::Smt(format!("'{seq}' is not a seq")));
                };
                let ml = max_len.eval_finite(ir)?;
                let len_sym = format!("{prefix}__{seq}__len");
                let hi = if *exclude_last {
                    ml.saturating_sub(1)
                } else {
                    ml
                };
                let mut parts = Vec::with_capacity(hi as usize);
                for k in 1..=hi {
                    let guard = if *exclude_last {
                        format!("(bvult {} {len_sym})", bv16_lit(k))
                    } else {
                        format!("(bvule {} {len_sym})", bv16_lit(k))
                    };
                    let mut env2 = env.clone();
                    env2.insert(var.clone(), SmtTerm::bv_term(bv16_lit(k)));
                    let b = encode_finite_expr(ir, prefix, perm, &env2, body)?.code;
                    parts.push(format!("(and {guard} {b})"));
                }
                Ok(SmtTerm::bool_term(smt_or(parts)))
            }
        },
        Expr::SeqLen { seq } => Ok(SmtTerm::bv_term(seq_len_term_finite(
            ir, prefix, perm, env, seq,
        )?)),
        Expr::SeqIsEmpty { seq } => {
            let l = seq_len_term_finite(ir, prefix, perm, env, seq)?;
            Ok(SmtTerm::bool_term(format!("(= {l} {})", bv16_lit(0))))
        }
        Expr::SeqHeadField { seq, field } => {
            read_finite_seq_field_at_const(ir, prefix, perm, seq, 1, field)
        }
        Expr::SeqIndexField { seq, index, field } => {
            let decl = ir
                .var_decl(seq)
                .ok_or_else(|| ProtocolError::Smt(format!("unknown seq '{seq}'")))?;
            let VarType::BoundedSeq {
                max_len,
                record_fields,
            } = &decl.ty
            else {
                return Err(ProtocolError::Smt(format!("'{seq}' is not a seq")));
            };
            let ml = max_len.eval_finite(ir)?;
            if let Some(pos) = try_const_u64(ir, env, index) {
                if pos >= 1 && pos <= ml {
                    return read_finite_seq_field_at_const(ir, prefix, perm, seq, pos, field);
                }
            }
            let f = record_fields
                .iter()
                .find(|f| f.name == *field)
                .ok_or_else(|| {
                    ProtocolError::Smt(format!("seq '{seq}' missing field '{field}'"))
                })?;
            let idx_t = encode_finite_expr(ir, prefix, perm, env, index)?;
            let mut acc = read_finite_seq_field_at_const(ir, prefix, perm, seq, ml, field)?.code;
            for pos in (1..ml).rev() {
                let vp = read_finite_seq_field_at_const(ir, prefix, perm, seq, pos, field)?.code;
                acc = format!("(ite (= {} {}) {vp} {acc})", idx_t.code, bv16_lit(pos));
            }
            Ok(SmtTerm {
                code: acc,
                is_bool: scalar_is_bool(&f.ty),
            })
        }
    }
}

pub fn encode_finite_init(
    ir: &ProtocolIr,
    prefix: &str,
    perm: Option<&PermView<'_>>,
) -> Result<String, ProtocolError> {
    let mut parts = Vec::new();
    for item in &ir.init {
        match item {
            VarInit::Bool { var, value } => {
                let s = read_finite_scalar(ir, prefix, perm, var)?;
                parts.push(if *value {
                    s.code
                } else {
                    format!("(not {})", s.code)
                });
            }
            VarInit::Int { var, value } => {
                let s = read_finite_scalar(ir, prefix, perm, var)?;
                parts.push(format!("(= {} {})", s.code, bv16_lit(*value)));
            }
            VarInit::Enum { var, variant } => {
                let decl = ir
                    .var_decl(var)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown var '{var}'")))?;
                let VarType::Enum { enum_name } = &decl.ty else {
                    return Err(ProtocolError::Smt(format!("var '{var}' is not enum")));
                };
                let idx = ir.enum_index(enum_name, variant)?;
                let s = read_finite_scalar(ir, prefix, perm, var)?;
                parts.push(format!("(= {} {})", s.code, bv16_lit(idx)));
            }
            VarInit::DomainChoice { var, domain } => {
                let sz = ir.domain_size(domain)?;
                let s = read_finite_scalar(ir, prefix, perm, var)?;
                parts.push(format!(
                    "(and (bvuge {} {}) (bvule {} {}))",
                    s.code,
                    bv16_lit(1),
                    s.code,
                    bv16_lit(sz)
                ));
            }
            VarInit::MapConstBool { var, value } => {
                let decl = ir
                    .var_decl(var)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown map '{var}'")))?;
                let VarType::Map { domain, .. } = &decl.ty else {
                    return Err(ProtocolError::Smt(format!("'{var}' is not map")));
                };
                let sz = ir.domain_size(domain)?;
                for k in 1..=sz {
                    let m = read_finite_map_at_const(ir, prefix, perm, var, k)?;
                    parts.push(if *value {
                        m.code
                    } else {
                        format!("(not {})", m.code)
                    });
                }
            }
            VarInit::MapConstInt { var, value } => {
                let decl = ir
                    .var_decl(var)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown map '{var}'")))?;
                let VarType::Map { domain, .. } = &decl.ty else {
                    return Err(ProtocolError::Smt(format!("'{var}' is not map")));
                };
                let sz = ir.domain_size(domain)?;
                for k in 1..=sz {
                    let m = read_finite_map_at_const(ir, prefix, perm, var, k)?;
                    parts.push(format!("(= {} {})", m.code, bv16_lit(*value)));
                }
            }
            VarInit::MapConstEnum { var, variant } => {
                let decl = ir
                    .var_decl(var)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown map '{var}'")))?;
                let VarType::Map {
                    domain,
                    codomain: ScalarType::Enum { enum_name },
                } = &decl.ty
                else {
                    return Err(ProtocolError::Smt(format!("'{var}' is not enum map")));
                };
                let idx = ir.enum_index(enum_name, variant)?;
                let sz = ir.domain_size(domain)?;
                for k in 1..=sz {
                    let m = read_finite_map_at_const(ir, prefix, perm, var, k)?;
                    parts.push(format!("(= {} {})", m.code, bv16_lit(idx)));
                }
            }
            VarInit::SeqEmpty { var } => {
                let decl = ir
                    .var_decl(var)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown seq '{var}'")))?;
                let VarType::BoundedSeq {
                    max_len,
                    record_fields,
                } = &decl.ty
                else {
                    return Err(ProtocolError::Smt(format!("'{var}' is not seq")));
                };
                parts.push(format!("(= {prefix}__{var}__len {})", bv16_lit(0)));
                let ml = max_len.eval_finite(ir)?;
                for pos in 1..=ml {
                    for f in record_fields {
                        let fv =
                            read_finite_seq_field_at_const(ir, prefix, perm, var, pos, &f.name)?;
                        if fv.is_bool {
                            parts.push(format!("(not {})", fv.code));
                        } else {
                            parts.push(format!("(= {} {})", fv.code, bv16_lit(0)));
                        }
                    }
                }
            }
        }
    }
    Ok(smt_and(parts))
}

pub fn encode_finite_safety(
    ir: &ProtocolIr,
    prefix: &str,
    perm: Option<&PermView<'_>>,
) -> Result<String, ProtocolError> {
    let empty = BTreeMap::new();
    let mut parts = Vec::with_capacity(ir.safety.len());
    for sf in &ir.safety {
        parts.push(encode_finite_expr(ir, prefix, perm, &empty, &sf.expr)?.code);
    }
    Ok(smt_and(parts))
}

pub fn encode_finite_assumptions(
    ir: &ProtocolIr,
    prefix: &str,
    perm: Option<&PermView<'_>>,
) -> Result<String, ProtocolError> {
    let empty = BTreeMap::new();
    let mut parts = Vec::with_capacity(ir.assumptions.len());
    for a in &ir.assumptions {
        parts.push(encode_finite_expr(ir, prefix, perm, &empty, &a.expr)?.code);
    }
    Ok(smt_and(parts))
}

pub fn encode_finite_stutter(
    ir: &ProtocolIr,
    pre: &str,
    post: &str,
    perm: Option<&PermView<'_>>,
) -> Result<String, ProtocolError> {
    let mut eqs = Vec::new();
    for v in &ir.variables {
        match &v.ty {
            VarType::Bool
            | VarType::BoundedInt { .. }
            | VarType::Enum { .. }
            | VarType::DomainRef { .. } => {
                let a = read_finite_scalar(ir, pre, perm, &v.name)?;
                let b = read_finite_scalar(ir, post, perm, &v.name)?;
                eqs.push(format!("(= {} {})", b.code, a.code));
            }
            VarType::Map { domain, .. } => {
                let sz = ir.domain_size(domain)?;
                for k in 1..=sz {
                    let a = read_finite_map_at_const(ir, pre, perm, &v.name, k)?;
                    let b = read_finite_map_at_const(ir, post, perm, &v.name, k)?;
                    eqs.push(format!("(= {} {})", b.code, a.code));
                }
            }
            VarType::BoundedSeq {
                max_len,
                record_fields,
            } => {
                eqs.push(format!(
                    "(= {post}__{}__len {pre}__{}__len)",
                    v.name, v.name
                ));
                let ml = max_len.eval_finite(ir)?;
                for pos in 1..=ml {
                    for f in record_fields {
                        let a =
                            read_finite_seq_field_at_const(ir, pre, perm, &v.name, pos, &f.name)?;
                        let b =
                            read_finite_seq_field_at_const(ir, post, perm, &v.name, pos, &f.name)?;
                        eqs.push(format!("(= {} {})", b.code, a.code));
                    }
                }
            }
        }
    }
    Ok(smt_and(eqs))
}

pub fn encode_finite_action_instance(
    ir: &ProtocolIr,
    act: &ActionDecl,
    param_env: &BTreeMap<String, SmtTerm>,
    pre: &str,
    post: &str,
    perm: Option<&PermView<'_>>,
) -> Result<String, ProtocolError> {
    let mut env = param_env.clone();
    for lb in &act.let_bindings {
        let v = encode_finite_expr(ir, pre, perm, &env, &lb.value)?;
        env.insert(lb.name.clone(), v);
    }
    let mut clauses = Vec::new();
    clauses.push(encode_finite_expr(ir, pre, perm, &env, &act.guard)?.code);

    let mut updated_vars = BTreeMap::new();
    for upd in &act.updates {
        updated_vars.insert(upd.var_name(), upd);
    }

    for v in &ir.variables {
        if let Some(upd) = updated_vars.get(v.name.as_str()) {
            match upd {
                VarUpdate::Scalar { value, .. } => {
                    let post_s = read_finite_scalar(ir, post, perm, &v.name)?;
                    let rhs = encode_finite_expr(ir, pre, perm, &env, value)?;
                    clauses.push(format!("(= {} {})", post_s.code, rhs.code));
                }
                VarUpdate::MapPoint { index, value, .. } => {
                    let VarType::Map { domain, .. } = &v.ty else {
                        return Err(ProtocolError::Smt("MapPoint on non-map".into()));
                    };
                    let sz = ir.domain_size(domain)?;
                    let idx_t = encode_finite_expr(ir, pre, perm, &env, index)?;
                    let val_t = encode_finite_expr(ir, pre, perm, &env, value)?;
                    for k in 1..=sz {
                        let pre_k = read_finite_map_at_const(ir, pre, perm, &v.name, k)?;
                        let post_k = read_finite_map_at_const(ir, post, perm, &v.name, k)?;
                        clauses.push(format!(
                            "(= {} (ite (= {} {}) {} {}))",
                            post_k.code,
                            idx_t.code,
                            bv16_lit(k),
                            val_t.code,
                            pre_k.code
                        ));
                    }
                }
                VarUpdate::MapCondPoint {
                    cond, index, value, ..
                } => {
                    let VarType::Map { domain, .. } = &v.ty else {
                        return Err(ProtocolError::Smt("MapCondPoint on non-map".into()));
                    };
                    let sz = ir.domain_size(domain)?;
                    let cond_t = encode_finite_expr(ir, pre, perm, &env, cond)?;
                    let idx_t = encode_finite_expr(ir, pre, perm, &env, index)?;
                    let val_t = encode_finite_expr(ir, pre, perm, &env, value)?;
                    for k in 1..=sz {
                        let pre_k = read_finite_map_at_const(ir, pre, perm, &v.name, k)?;
                        let post_k = read_finite_map_at_const(ir, post, perm, &v.name, k)?;
                        clauses.push(format!(
                            "(= {} (ite (and {} (= {} {})) {} {}))",
                            post_k.code,
                            cond_t.code,
                            idx_t.code,
                            bv16_lit(k),
                            val_t.code,
                            pre_k.code
                        ));
                    }
                }
                VarUpdate::MapTotal {
                    elem_var,
                    domain,
                    value,
                    ..
                } => {
                    let sz = ir.domain_size(domain)?;
                    for k in 1..=sz {
                        let mut env2 = env.clone();
                        env2.insert(elem_var.clone(), SmtTerm::bv_term(bv16_lit(k)));
                        let val_k = encode_finite_expr(ir, pre, perm, &env2, value)?;
                        let post_k = read_finite_map_at_const(ir, post, perm, &v.name, k)?;
                        clauses.push(format!("(= {} {})", post_k.code, val_k.code));
                    }
                }
                VarUpdate::Seq { value, .. } => {
                    let VarType::BoundedSeq {
                        max_len,
                        record_fields,
                    } = &v.ty
                    else {
                        return Err(ProtocolError::Smt("Seq update on non-seq".into()));
                    };
                    let ml = max_len.eval_finite(ir)? as usize;
                    clauses.push(encode_finite_seq_update_clauses(
                        ir,
                        pre,
                        post,
                        perm,
                        &env,
                        &v.name,
                        ml,
                        record_fields,
                        value,
                    )?);
                }
            }
        } else {
            // UNCHANGED variable
            match &v.ty {
                VarType::Bool
                | VarType::BoundedInt { .. }
                | VarType::Enum { .. }
                | VarType::DomainRef { .. } => {
                    let a = read_finite_scalar(ir, pre, perm, &v.name)?;
                    let b = read_finite_scalar(ir, post, perm, &v.name)?;
                    clauses.push(format!("(= {} {})", b.code, a.code));
                }
                VarType::Map { domain, .. } => {
                    let sz = ir.domain_size(domain)?;
                    for k in 1..=sz {
                        let a = read_finite_map_at_const(ir, pre, perm, &v.name, k)?;
                        let b = read_finite_map_at_const(ir, post, perm, &v.name, k)?;
                        clauses.push(format!("(= {} {})", b.code, a.code));
                    }
                }
                VarType::BoundedSeq {
                    max_len,
                    record_fields,
                } => {
                    clauses.push(format!(
                        "(= {post}__{}__len {pre}__{}__len)",
                        v.name, v.name
                    ));
                    let ml = max_len.eval_finite(ir)?;
                    for pos in 1..=ml {
                        for f in record_fields {
                            let a = read_finite_seq_field_at_const(
                                ir, pre, perm, &v.name, pos, &f.name,
                            )?;
                            let b = read_finite_seq_field_at_const(
                                ir, post, perm, &v.name, pos, &f.name,
                            )?;
                            clauses.push(format!("(= {} {})", b.code, a.code));
                        }
                    }
                }
            }
        }
    }

    Ok(smt_and(clauses))
}

pub fn encode_finite_next_branches(
    ir: &ProtocolIr,
    pre: &str,
    post: &str,
    perm: Option<&PermView<'_>>,
) -> Result<Vec<String>, ProtocolError> {
    let mut disjuncts = Vec::new();
    for act in &ir.actions {
        let mut envs: Vec<BTreeMap<String, SmtTerm>> = vec![BTreeMap::new()];
        for p in &act.params {
            let mut next_envs = Vec::new();
            match p {
                ActionParam::Domain { name, domain } => {
                    let sz = ir.domain_size(domain)?;
                    for e in &envs {
                        for k in 1..=sz {
                            let mut e2 = e.clone();
                            e2.insert(name.clone(), SmtTerm::bv_term(bv16_lit(k)));
                            next_envs.push(e2);
                        }
                    }
                }
                ActionParam::Bool { name } => {
                    for e in &envs {
                        for b in [true, false] {
                            let mut e2 = e.clone();
                            e2.insert(
                                name.clone(),
                                SmtTerm::bool_term(if b { "true" } else { "false" }),
                            );
                            next_envs.push(e2);
                        }
                    }
                }
            }
            envs = next_envs;
        }
        for env in &envs {
            disjuncts.push(encode_finite_action_instance(
                ir, act, env, pre, post, perm,
            )?);
        }
    }
    Ok(disjuncts)
}

pub fn encode_finite_next(
    ir: &ProtocolIr,
    pre: &str,
    post: &str,
    perm: Option<&PermView<'_>>,
) -> Result<String, ProtocolError> {
    Ok(smt_or(encode_finite_next_branches(ir, pre, post, perm)?))
}

/// Decode step `step_idx` (`s{step_idx}__...`) from an SMT SAT `SolverOutcome` into flat `u64` values.
pub fn decode_finite_state_from_outcome(
    ir: &ProtocolIr,
    outcome: &SolverOutcome,
    prefix: &str,
) -> Result<BTreeMap<String, u64>, ProtocolError> {
    let mut out = BTreeMap::new();
    let get_val = |sym: &str| -> Option<u64> {
        if let Some(mv) = outcome.model.get(sym) {
            match mv {
                SmtModelValue::Bool(b) => return Some(u64::from(*b)),
                SmtModelValue::Bv { value, .. } => return Some(*value),
                _ => {}
            }
        }
        if let Some(raw) = outcome.raw_model.get(sym) {
            let t = raw.trim();
            if t == "true" {
                return Some(1);
            }
            if t == "false" {
                return Some(0);
            }
            if let Some(hex) = t.strip_prefix("#x") {
                return u64::from_str_radix(hex, 16).ok();
            }
            if let Some(bin) = t.strip_prefix("#b") {
                return u64::from_str_radix(bin, 2).ok();
            }
            if let Ok(v) = t.parse::<u64>() {
                return Some(v);
            }
        }
        None
    };

    let mut read = |name: String| -> Result<u64, ProtocolError> {
        let symbol = format!("{prefix}__{name}");
        let value = get_val(&symbol).ok_or_else(|| {
            ProtocolError::Eval(format!("missing or invalid SMT state component {symbol}"))
        })?;
        out.insert(name, value);
        Ok(value)
    };
    for v in &ir.variables {
        match &v.ty {
            VarType::Map { domain, .. } => {
                for k in 1..=ir.domain_size(domain)? {
                    read(format!("{}__{k}", v.name))?;
                }
            }
            VarType::BoundedSeq {
                max_len,
                record_fields,
            } => {
                let len = read(format!("{}__len", v.name))?;
                if len > max_len.eval_finite(ir)? {
                    return Err(ProtocolError::Eval(format!(
                        "SMT sequence {} exceeds its bound",
                        v.name
                    )));
                }
                for pos in 1..=len {
                    for field in record_fields {
                        read(format!("{}__{pos}__{}", v.name, field.name))?;
                    }
                }
            }
            _ => {
                read(v.name.clone())?;
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Part A2: COI-Clean Functional SSA `define-fun` Finite BMC Unroller (`QF_BV`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct BmcSsaPrefix {
    pub decls: Vec<String>,
    pub assertions: Vec<String>,
    pub init_choice_vars: Vec<String>,
}

struct SsaSeqResult {
    len_term: String,
    slots: Vec<BTreeMap<String, SmtTerm>>,
    effective_cap: usize,
}

fn zero_term_for_field(f: &crate::ir::RecordFieldDecl) -> SmtTerm {
    if scalar_is_bool(&f.ty) {
        SmtTerm::bool_term("false")
    } else {
        SmtTerm::bv_term(bv16_lit(0))
    }
}

fn natural_seq_cap(
    ir: &ProtocolIr,
    seq: &SeqExpr,
    fallback: usize,
) -> Result<usize, ProtocolError> {
    match seq {
        SeqExpr::Empty => Ok(0),
        SeqExpr::Var { name } | SeqExpr::Tail { seq: name } => {
            if let Some(d) = ir.var_decl(name) {
                if let VarType::BoundedSeq { max_len, .. } = &d.ty {
                    return Ok((max_len.eval_finite(ir)? as usize).min(fallback));
                }
            }
            Ok(fallback)
        }
        SeqExpr::AppendRecord { seq, .. } => {
            Ok((natural_seq_cap(ir, seq, fallback)? + 1).min(fallback))
        }
        SeqExpr::Concat { .. } | SeqExpr::Ite { .. } => Ok(fallback),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_ssa_seq_expr(
    ir: &ProtocolIr,
    pre: &str,
    env: &BTreeMap<String, SmtTerm>,
    seq: &SeqExpr,
    target_cap: usize,
    record_fields: &[crate::ir::RecordFieldDecl],
    tmp_prefix: &str,
    tmp_counter: &mut usize,
    decls: &mut Vec<String>,
) -> Result<SsaSeqResult, ProtocolError> {
    match seq {
        SeqExpr::Empty => {
            let mut slots = Vec::with_capacity(target_cap);
            for _ in 0..target_cap {
                let mut m = BTreeMap::new();
                for f in record_fields {
                    m.insert(f.name.clone(), zero_term_for_field(f));
                }
                slots.push(m);
            }
            Ok(SsaSeqResult {
                len_term: bv16_lit(0),
                slots,
                effective_cap: 0,
            })
        }
        SeqExpr::Var { name } => {
            let decl = ir
                .var_decl(name)
                .ok_or_else(|| ProtocolError::Smt(format!("unknown seq '{name}'")))?;
            let VarType::BoundedSeq { max_len, .. } = &decl.ty else {
                return Err(ProtocolError::Smt(format!("'{name}' is not a seq")));
            };
            let ml = max_len.eval_finite(ir)? as usize;
            let eff = ml.min(target_cap);
            let mut slots = Vec::with_capacity(target_cap);
            for pos in 1..=target_cap {
                let mut m = BTreeMap::new();
                for f in record_fields {
                    if pos <= ml {
                        m.insert(
                            f.name.clone(),
                            read_finite_seq_field_at_const(
                                ir, pre, None, name, pos as u64, &f.name,
                            )?,
                        );
                    } else {
                        m.insert(f.name.clone(), zero_term_for_field(f));
                    }
                }
                slots.push(m);
            }
            Ok(SsaSeqResult {
                len_term: format!("{pre}__{name}__len"),
                slots,
                effective_cap: eff,
            })
        }
        SeqExpr::Tail { seq } => {
            let base = emit_ssa_seq_expr(
                ir,
                pre,
                env,
                &SeqExpr::Var { name: seq.clone() },
                target_cap,
                record_fields,
                tmp_prefix,
                tmp_counter,
                decls,
            )?;
            let id = *tmp_counter;
            *tmp_counter += 1;
            let len_sym = format!("{tmp_prefix}__t{id}__len");
            decls.push(format!(
                "(define-fun {len_sym} () (_ BitVec 8) (bvsub {} {}))",
                base.len_term,
                bv16_lit(1)
            ));
            let eff = base.effective_cap.saturating_sub(1);
            let mut slots = Vec::with_capacity(target_cap);
            for pos in 1..=target_cap {
                let mut m = BTreeMap::new();
                for f in record_fields {
                    let z = zero_term_for_field(f);
                    if pos <= eff && pos < base.slots.len() {
                        let keep = format!("(bvule {} {len_sym})", bv16_lit(pos as u64));
                        let sym = format!("{tmp_prefix}__t{id}__{pos}__{}", f.name);
                        let sort = scalar_sort_bv16(&f.ty);
                        decls.push(format!(
                            "(define-fun {sym} () {sort} (ite {keep} {} {}))",
                            base.slots[pos][&f.name].code, z.code
                        ));
                        m.insert(
                            f.name.clone(),
                            SmtTerm {
                                code: sym,
                                is_bool: z.is_bool,
                            },
                        );
                    } else {
                        m.insert(f.name.clone(), z);
                    }
                }
                slots.push(m);
            }
            Ok(SsaSeqResult {
                len_term: len_sym,
                slots,
                effective_cap: eff,
            })
        }
        SeqExpr::AppendRecord { seq, fields } => {
            let base = emit_ssa_seq_expr(
                ir,
                pre,
                env,
                seq,
                target_cap,
                record_fields,
                tmp_prefix,
                tmp_counter,
                decls,
            )?;
            let id = *tmp_counter;
            *tmp_counter += 1;
            let len_sym = format!("{tmp_prefix}__a{id}__len");
            decls.push(format!(
                "(define-fun {len_sym} () (_ BitVec 8) (bvadd {} {}))",
                base.len_term,
                bv16_lit(1)
            ));
            let mut field_syms = BTreeMap::new();
            for f in record_fields {
                let fexpr = fields.get(&f.name).ok_or_else(|| {
                    ProtocolError::Smt(format!("AppendRecord missing field '{}'", f.name))
                })?;
                let ft = encode_finite_expr(ir, pre, None, env, fexpr)?;
                let fsym = format!("{tmp_prefix}__a{id}__fv__{}", f.name);
                let sort = scalar_sort_bv16(&f.ty);
                decls.push(format!("(define-fun {fsym} () {sort} {})", ft.code));
                field_syms.insert(
                    f.name.clone(),
                    SmtTerm {
                        code: fsym,
                        is_bool: ft.is_bool,
                    },
                );
            }
            let eff = (base.effective_cap + 1).min(target_cap);
            let mut slots = Vec::with_capacity(target_cap);
            for pos in 1..=target_cap {
                let mut m = BTreeMap::new();
                if pos <= eff {
                    let is_pos = format!("(= {} {len_sym})", bv16_lit(pos as u64));
                    for f in record_fields {
                        let old_t = &base.slots[pos - 1][&f.name];
                        let new_t = &field_syms[&f.name];
                        let sym = format!("{tmp_prefix}__a{id}__{pos}__{}", f.name);
                        let sort = scalar_sort_bv16(&f.ty);
                        decls.push(format!(
                            "(define-fun {sym} () {sort} (ite {is_pos} {} {}))",
                            new_t.code, old_t.code
                        ));
                        m.insert(
                            f.name.clone(),
                            SmtTerm {
                                code: sym,
                                is_bool: new_t.is_bool,
                            },
                        );
                    }
                } else {
                    for f in record_fields {
                        m.insert(f.name.clone(), zero_term_for_field(f));
                    }
                }
                slots.push(m);
            }
            Ok(SsaSeqResult {
                len_term: len_sym,
                slots,
                effective_cap: eff,
            })
        }
        SeqExpr::Concat { left, right } => {
            let l_cap = natural_seq_cap(ir, left, target_cap)?;
            let r_cap = natural_seq_cap(ir, right, target_cap)?;
            let l = emit_ssa_seq_expr(
                ir,
                pre,
                env,
                left,
                target_cap,
                record_fields,
                tmp_prefix,
                tmp_counter,
                decls,
            )?;
            let r = emit_ssa_seq_expr(
                ir,
                pre,
                env,
                right,
                r_cap.max(1).min(target_cap),
                record_fields,
                tmp_prefix,
                tmp_counter,
                decls,
            )?;
            let id = *tmp_counter;
            *tmp_counter += 1;
            let len_sym = format!("{tmp_prefix}__c{id}__len");
            decls.push(format!(
                "(define-fun {len_sym} () (_ BitVec 8) (bvadd {} {}))",
                l.len_term, r.len_term
            ));
            let eff = (l_cap.saturating_add(r.effective_cap)).min(target_cap);
            let mut slots = Vec::with_capacity(target_cap);
            for pos in 1..=target_cap {
                let mut m = BTreeMap::new();
                if pos <= eff {
                    let pos_bv = bv16_lit(pos as u64);
                    let in_left = format!("(bvule {pos_bv} {})", l.len_term);
                    let in_total = format!("(bvule {pos_bv} {len_sym})");
                    let rp_max = pos.min(r.effective_cap);
                    for f in record_fields {
                        let z = zero_term_for_field(f);
                        let mut r_pick = z.code.clone();
                        for rp in (1..=rp_max).rev() {
                            let expected_l = (pos - rp) as u64;
                            r_pick = format!(
                                "(ite (= {} {}) {} {r_pick})",
                                l.len_term,
                                bv16_lit(expected_l),
                                r.slots[rp - 1][&f.name].code
                            );
                        }
                        let sym = format!("{tmp_prefix}__c{id}__{pos}__{}", f.name);
                        let sort = scalar_sort_bv16(&f.ty);
                        let rhs = format!(
                            "(ite {in_left} {} (ite {in_total} {r_pick} {}))",
                            l.slots[pos - 1][&f.name].code,
                            z.code
                        );
                        decls.push(format!("(define-fun {sym} () {sort} {rhs})"));
                        m.insert(
                            f.name.clone(),
                            SmtTerm {
                                code: sym,
                                is_bool: z.is_bool,
                            },
                        );
                    }
                } else {
                    for f in record_fields {
                        m.insert(f.name.clone(), zero_term_for_field(f));
                    }
                }
                slots.push(m);
            }
            Ok(SsaSeqResult {
                len_term: len_sym,
                slots,
                effective_cap: eff,
            })
        }
        SeqExpr::Ite {
            cond,
            then_seq,
            else_seq,
        } => {
            let ct = encode_finite_expr(ir, pre, None, env, cond)?;
            let ts = emit_ssa_seq_expr(
                ir,
                pre,
                env,
                then_seq,
                target_cap,
                record_fields,
                tmp_prefix,
                tmp_counter,
                decls,
            )?;
            let es = emit_ssa_seq_expr(
                ir,
                pre,
                env,
                else_seq,
                target_cap,
                record_fields,
                tmp_prefix,
                tmp_counter,
                decls,
            )?;
            let id = *tmp_counter;
            *tmp_counter += 1;
            let csym = format!("{tmp_prefix}__i{id}__c");
            decls.push(format!("(define-fun {csym} () Bool {})", ct.code));
            let len_sym = format!("{tmp_prefix}__i{id}__len");
            decls.push(format!(
                "(define-fun {len_sym} () (_ BitVec 8) (ite {csym} {} {}))",
                ts.len_term, es.len_term
            ));
            let eff = ts.effective_cap.max(es.effective_cap).min(target_cap);
            let mut slots = Vec::with_capacity(target_cap);
            for pos in 1..=target_cap {
                let mut m = BTreeMap::new();
                for f in record_fields {
                    let tt = &ts.slots[pos - 1][&f.name];
                    let et = &es.slots[pos - 1][&f.name];
                    if tt.code == et.code {
                        m.insert(f.name.clone(), tt.clone());
                    } else {
                        let sym = format!("{tmp_prefix}__i{id}__{pos}__{}", f.name);
                        let sort = scalar_sort_bv16(&f.ty);
                        decls.push(format!(
                            "(define-fun {sym} () {sort} (ite {csym} {} {}))",
                            tt.code, et.code
                        ));
                        m.insert(
                            f.name.clone(),
                            SmtTerm {
                                code: sym,
                                is_bool: tt.is_bool,
                            },
                        );
                    }
                }
                slots.push(m);
            }
            Ok(SsaSeqResult {
                len_term: len_sym,
                slots,
                effective_cap: eff,
            })
        }
    }
}

/// Build COI-clean functional SSA `define-fun` BMC unrolling for steps `0..=bound_k`.
///
/// Key properties:
/// - Deterministic `Init` components are emitted as zero-arg `define-fun`s; only `DomainChoice`
///   initial scalars plus `(act_id__t, act_p__t__a__p)` are `declare-const`.
/// - Actions are parameterized symbolically (not flattened by domain element).
/// - No cross-action guard side-assertions: a disabled chosen action falls through to valid
///   `[Next]_vars` stutter, preserving exact Cone-Of-Influence pruning for per-clause Safety queries.
pub fn encode_finite_bmc_ssa_prefix(
    ir: &ProtocolIr,
    bound_k: usize,
) -> Result<BmcSsaPrefix, ProtocolError> {
    let mut decls = Vec::new();
    let mut assertions = Vec::new();
    let mut init_choice_vars = Vec::new();

    // 1. Step 0 (`s0`) via deterministic `define-fun` (or `declare-const` for `DomainChoice`).
    for item in &ir.init {
        match item {
            VarInit::Bool { var, value } => {
                decls.push(format!(
                    "(define-fun s0__{var} () Bool {})",
                    if *value { "true" } else { "false" }
                ));
            }
            VarInit::Int { var, value } => {
                decls.push(format!(
                    "(define-fun s0__{var} () (_ BitVec 8) {})",
                    bv16_lit(*value)
                ));
            }
            VarInit::Enum { var, variant } => {
                let decl = ir
                    .var_decl(var)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown var '{var}'")))?;
                let VarType::Enum { enum_name } = &decl.ty else {
                    return Err(ProtocolError::Smt(format!("var '{var}' is not enum")));
                };
                let idx = ir.enum_index(enum_name, variant)?;
                decls.push(format!(
                    "(define-fun s0__{var} () (_ BitVec 8) {})",
                    bv16_lit(idx)
                ));
            }
            VarInit::DomainChoice { var, domain } => {
                let sz = ir.domain_size(domain)?;
                decls.push(format!("(declare-const s0__{var} (_ BitVec 8))"));
                assertions.push(format!(
                    "(and (bvuge s0__{var} {}) (bvule s0__{var} {}))",
                    bv16_lit(1),
                    bv16_lit(sz)
                ));
                init_choice_vars.push(var.clone());
            }
            VarInit::MapConstBool { var, value } => {
                let decl = ir
                    .var_decl(var)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown map '{var}'")))?;
                let VarType::Map { domain, .. } = &decl.ty else {
                    return Err(ProtocolError::Smt(format!("'{var}' is not map")));
                };
                let sz = ir.domain_size(domain)?;
                let lit = if *value { "true" } else { "false" };
                for k in 1..=sz {
                    decls.push(format!("(define-fun s0__{var}__{k} () Bool {lit})"));
                }
            }
            VarInit::MapConstInt { var, value } => {
                let decl = ir
                    .var_decl(var)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown map '{var}'")))?;
                let VarType::Map { domain, .. } = &decl.ty else {
                    return Err(ProtocolError::Smt(format!("'{var}' is not map")));
                };
                let sz = ir.domain_size(domain)?;
                let lit = bv16_lit(*value);
                for k in 1..=sz {
                    decls.push(format!("(define-fun s0__{var}__{k} () (_ BitVec 8) {lit})"));
                }
            }
            VarInit::MapConstEnum { var, variant } => {
                let decl = ir
                    .var_decl(var)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown map '{var}'")))?;
                let VarType::Map {
                    domain,
                    codomain: ScalarType::Enum { enum_name },
                } = &decl.ty
                else {
                    return Err(ProtocolError::Smt(format!("'{var}' is not enum map")));
                };
                let idx = ir.enum_index(enum_name, variant)?;
                let sz = ir.domain_size(domain)?;
                let lit = bv16_lit(idx);
                for k in 1..=sz {
                    decls.push(format!("(define-fun s0__{var}__{k} () (_ BitVec 8) {lit})"));
                }
            }
            VarInit::SeqEmpty { var } => {
                let decl = ir
                    .var_decl(var)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown seq '{var}'")))?;
                let VarType::BoundedSeq {
                    max_len,
                    record_fields,
                } = &decl.ty
                else {
                    return Err(ProtocolError::Smt(format!("'{var}' is not seq")));
                };
                decls.push(format!(
                    "(define-fun s0__{var}__len () (_ BitVec 8) {})",
                    bv16_lit(0)
                ));
                let ml = max_len.eval_finite(ir)?;
                for pos in 1..=ml {
                    for f in record_fields {
                        let z = zero_term_for_field(f);
                        let sort = scalar_sort_bv16(&f.ty);
                        decls.push(format!(
                            "(define-fun s0__{var}__{pos}__{} () {sort} {})",
                            f.name, z.code
                        ));
                    }
                }
            }
        }
    }

    let assum0 = encode_finite_assumptions(ir, "s0", None)?;
    if assum0 != "true" {
        assertions.push(assum0);
    }

    // 2. Unroll functional SSA transitions for `step in 0..bound_k`.
    for step in 0..bound_k {
        let pre = format!("s{step}");
        let post = format!("s{}", step + 1);
        let act_id_sym = format!("act_id__{step}");
        decls.push(format!("(declare-const {act_id_sym} (_ BitVec 8))"));
        assertions.push(format!(
            "(bvule {act_id_sym} {})",
            bv16_lit(ir.actions.len() as u64)
        ));
        if step > 0 {
            assertions.push(format!(
                "(=> (= act_id__{} {}) (= {act_id_sym} {}))",
                step - 1,
                bv16_lit(0),
                bv16_lit(0)
            ));
        }

        let mut action_envs: Vec<BTreeMap<String, SmtTerm>> = Vec::with_capacity(ir.actions.len());
        let mut action_guards: Vec<String> = Vec::with_capacity(ir.actions.len());

        for (a_idx, act) in ir.actions.iter().enumerate() {
            let mut env = BTreeMap::new();
            for (p_idx, p) in act.params.iter().enumerate() {
                let psym = format!("act_p__{step}__{a_idx}__{p_idx}");
                match p {
                    ActionParam::Domain { name, domain } => {
                        let sz = ir.domain_size(domain)?;
                        decls.push(format!("(declare-const {psym} (_ BitVec 8))"));
                        assertions.push(format!(
                            "(and (bvuge {psym} {}) (bvule {psym} {}))",
                            bv16_lit(1),
                            bv16_lit(sz)
                        ));
                        env.insert(name.clone(), SmtTerm::bv_term(psym));
                    }
                    ActionParam::Bool { name } => {
                        decls.push(format!("(declare-const {psym} Bool)"));
                        env.insert(name.clone(), SmtTerm::bool_term(psym));
                    }
                }
            }
            for (l_idx, lb) in act.let_bindings.iter().enumerate() {
                let vt = encode_finite_expr(ir, &pre, None, &env, &lb.value)?;
                let lsym = format!("let__{step}__{a_idx}__{l_idx}");
                let sort = if vt.is_bool { "Bool" } else { "(_ BitVec 8)" };
                decls.push(format!("(define-fun {lsym} () {sort} {})", vt.code));
                env.insert(
                    lb.name.clone(),
                    SmtTerm {
                        code: lsym,
                        is_bool: vt.is_bool,
                    },
                );
            }
            let guard_t = encode_finite_expr(ir, &pre, None, &env, &act.guard)?;
            let gsym = format!("g__{step}__{a_idx}");
            decls.push(format!(
                "(define-fun {gsym} () Bool (and (= {act_id_sym} {}) {}))",
                bv16_lit((a_idx + 1) as u64),
                guard_t.code
            ));
            assertions.push(format!(
                "(=> (= {act_id_sym} {}) {gsym})",
                bv16_lit((a_idx + 1) as u64)
            ));
            action_envs.push(env);
            action_guards.push(gsym);
        }

        // Emit next-state component `define-fun`s, touching only actions that update each variable.
        let mut seq_tmp_counter = 0usize;
        for v in &ir.variables {
            let mut updaters: Vec<(usize, &VarUpdate)> = Vec::new();
            for (a_idx, act) in ir.actions.iter().enumerate() {
                for upd in &act.updates {
                    if upd.var_name() == v.name {
                        updaters.push((a_idx, upd));
                    }
                }
            }
            match &v.ty {
                VarType::Bool
                | VarType::BoundedInt { .. }
                | VarType::Enum { .. }
                | VarType::DomainRef { .. } => {
                    let sort = if var_type_is_bool(&v.ty) {
                        "Bool"
                    } else {
                        "(_ BitVec 8)"
                    };
                    let mut acc = format!("{pre}__{}", v.name);
                    for &(a_idx, upd) in updaters.iter().rev() {
                        let VarUpdate::Scalar { value, .. } = upd else {
                            return Err(ProtocolError::Smt(format!(
                                "non-scalar update on scalar '{}'",
                                v.name
                            )));
                        };
                        let rhs =
                            encode_finite_expr(ir, &pre, None, &action_envs[a_idx], value)?.code;
                        acc = format!("(ite {} {rhs} {acc})", action_guards[a_idx]);
                    }
                    decls.push(format!("(define-fun {post}__{} () {sort} {acc})", v.name));
                }
                VarType::Map { domain, codomain } => {
                    let sz = ir.domain_size(domain)?;
                    let sort = scalar_sort_bv16(codomain);

                    // Pre-hoist per-action MapPoint / MapCondPoint index, value, and cond expressions.
                    enum PreMapUpd<'a> {
                        Point {
                            a_idx: usize,
                            const_idx: Option<u64>,
                            idx_sym: String,
                            val_sym: String,
                        },
                        CondPoint {
                            a_idx: usize,
                            cond_sym: String,
                            const_idx: Option<u64>,
                            idx_sym: String,
                            val_sym: String,
                        },
                        Total {
                            a_idx: usize,
                            elem_var: &'a str,
                            value: &'a Expr,
                        },
                    }
                    let mut pre_upds = Vec::with_capacity(updaters.len());
                    for &(a_idx, upd) in &updaters {
                        match upd {
                            VarUpdate::MapPoint { index, value, .. } => {
                                let const_idx = try_const_u64(ir, &action_envs[a_idx], index);
                                let idx_sym = if const_idx.is_none() {
                                    let it = encode_finite_expr(
                                        ir,
                                        &pre,
                                        None,
                                        &action_envs[a_idx],
                                        index,
                                    )?;
                                    let s = format!("mi__{step}__{a_idx}__{}", v.name);
                                    decls.push(format!(
                                        "(define-fun {s} () (_ BitVec 8) {})",
                                        it.code
                                    ));
                                    s
                                } else {
                                    String::new()
                                };
                                let vt =
                                    encode_finite_expr(ir, &pre, None, &action_envs[a_idx], value)?;
                                let val_sym = format!("mv__{step}__{a_idx}__{}", v.name);
                                decls.push(format!("(define-fun {val_sym} () {sort} {})", vt.code));
                                pre_upds.push(PreMapUpd::Point {
                                    a_idx,
                                    const_idx,
                                    idx_sym,
                                    val_sym,
                                });
                            }
                            VarUpdate::MapCondPoint {
                                cond, index, value, ..
                            } => {
                                let ct =
                                    encode_finite_expr(ir, &pre, None, &action_envs[a_idx], cond)?;
                                let cond_sym = format!("mc__{step}__{a_idx}__{}", v.name);
                                decls.push(format!("(define-fun {cond_sym} () Bool {})", ct.code));
                                let const_idx = try_const_u64(ir, &action_envs[a_idx], index);
                                let idx_sym = if const_idx.is_none() {
                                    let it = encode_finite_expr(
                                        ir,
                                        &pre,
                                        None,
                                        &action_envs[a_idx],
                                        index,
                                    )?;
                                    let s = format!("mi__{step}__{a_idx}__{}", v.name);
                                    decls.push(format!(
                                        "(define-fun {s} () (_ BitVec 8) {})",
                                        it.code
                                    ));
                                    s
                                } else {
                                    String::new()
                                };
                                let vt =
                                    encode_finite_expr(ir, &pre, None, &action_envs[a_idx], value)?;
                                let val_sym = format!("mv__{step}__{a_idx}__{}", v.name);
                                decls.push(format!("(define-fun {val_sym} () {sort} {})", vt.code));
                                pre_upds.push(PreMapUpd::CondPoint {
                                    a_idx,
                                    cond_sym,
                                    const_idx,
                                    idx_sym,
                                    val_sym,
                                });
                            }
                            VarUpdate::MapTotal {
                                elem_var, value, ..
                            } => {
                                pre_upds.push(PreMapUpd::Total {
                                    a_idx,
                                    elem_var,
                                    value,
                                });
                            }
                            _ => {
                                return Err(ProtocolError::Smt(format!(
                                    "non-map update on map '{}'",
                                    v.name
                                )));
                            }
                        }
                    }

                    for k in 1..=sz {
                        let mut acc = format!("{pre}__{}__{k}", v.name);
                        for pu in pre_upds.iter().rev() {
                            match pu {
                                PreMapUpd::Point {
                                    a_idx,
                                    const_idx,
                                    idx_sym,
                                    val_sym,
                                } => match const_idx {
                                    Some(ck) if *ck == k => {
                                        acc = format!(
                                            "(ite {} {val_sym} {acc})",
                                            action_guards[*a_idx]
                                        );
                                    }
                                    Some(_) => {}
                                    None => {
                                        acc = format!(
                                            "(ite (and {} (= {idx_sym} {})) {val_sym} {acc})",
                                            action_guards[*a_idx],
                                            bv16_lit(k)
                                        );
                                    }
                                },
                                PreMapUpd::CondPoint {
                                    a_idx,
                                    cond_sym,
                                    const_idx,
                                    idx_sym,
                                    val_sym,
                                } => match const_idx {
                                    Some(ck) if *ck == k => {
                                        acc = format!(
                                            "(ite (and {} {cond_sym}) {val_sym} {acc})",
                                            action_guards[*a_idx]
                                        );
                                    }
                                    Some(_) => {}
                                    None => {
                                        acc = format!(
                                            "(ite (and {} (and {cond_sym} (= {idx_sym} {}))) {val_sym} {acc})",
                                            action_guards[*a_idx],
                                            bv16_lit(k)
                                        );
                                    }
                                },
                                PreMapUpd::Total {
                                    a_idx,
                                    elem_var,
                                    value,
                                } => {
                                    let mut env2 = action_envs[*a_idx].clone();
                                    env2.insert(
                                        (*elem_var).to_string(),
                                        SmtTerm::bv_term(bv16_lit(k)),
                                    );
                                    let vk = encode_finite_expr(ir, &pre, None, &env2, value)?.code;
                                    acc = format!("(ite {} {vk} {acc})", action_guards[*a_idx]);
                                }
                            }
                        }
                        decls.push(format!(
                            "(define-fun {post}__{}__{k} () {sort} {acc})",
                            v.name
                        ));
                    }
                }
                VarType::BoundedSeq {
                    max_len,
                    record_fields,
                } => {
                    let ml = max_len.eval_finite(ir)? as usize;
                    let tmp_prefix = format!("sq__{step}__{}", v.name);
                    let mut seq_branches: Vec<(String, SsaSeqResult)> =
                        Vec::with_capacity(updaters.len());
                    for &(a_idx, upd) in &updaters {
                        let VarUpdate::Seq { value, .. } = upd else {
                            return Err(ProtocolError::Smt(format!(
                                "non-seq update on seq '{}'",
                                v.name
                            )));
                        };
                        // Avoid redundant ITE layer when else_seq (or then_seq) is unchanged Var(v.name).
                        match value {
                            SeqExpr::Ite {
                                cond,
                                then_seq,
                                else_seq,
                            } if matches!(else_seq.as_ref(), SeqExpr::Var { name } if name == &v.name) =>
                            {
                                let ct =
                                    encode_finite_expr(ir, &pre, None, &action_envs[a_idx], cond)?;
                                let cg = format!("{tmp_prefix}__cg__{a_idx}");
                                decls.push(format!(
                                    "(define-fun {cg} () Bool (and {} {}))",
                                    action_guards[a_idx], ct.code
                                ));
                                let sv = emit_ssa_seq_expr(
                                    ir,
                                    &pre,
                                    &action_envs[a_idx],
                                    then_seq,
                                    ml,
                                    record_fields,
                                    &tmp_prefix,
                                    &mut seq_tmp_counter,
                                    &mut decls,
                                )?;
                                seq_branches.push((cg, sv));
                            }
                            SeqExpr::Ite {
                                cond,
                                then_seq,
                                else_seq,
                            } if matches!(then_seq.as_ref(), SeqExpr::Var { name } if name == &v.name) =>
                            {
                                let ct =
                                    encode_finite_expr(ir, &pre, None, &action_envs[a_idx], cond)?;
                                let cg = format!("{tmp_prefix}__cg__{a_idx}");
                                decls.push(format!(
                                    "(define-fun {cg} () Bool (and {} (not {})))",
                                    action_guards[a_idx], ct.code
                                ));
                                let sv = emit_ssa_seq_expr(
                                    ir,
                                    &pre,
                                    &action_envs[a_idx],
                                    else_seq,
                                    ml,
                                    record_fields,
                                    &tmp_prefix,
                                    &mut seq_tmp_counter,
                                    &mut decls,
                                )?;
                                seq_branches.push((cg, sv));
                            }
                            _ => {
                                let sv = emit_ssa_seq_expr(
                                    ir,
                                    &pre,
                                    &action_envs[a_idx],
                                    value,
                                    ml,
                                    record_fields,
                                    &tmp_prefix,
                                    &mut seq_tmp_counter,
                                    &mut decls,
                                )?;
                                seq_branches.push((action_guards[a_idx].clone(), sv));
                            }
                        }
                    }

                    let mut len_acc = format!("{pre}__{}__len", v.name);
                    for (gsym, sv) in seq_branches.iter().rev() {
                        len_acc = format!("(ite {gsym} {} {len_acc})", sv.len_term);
                    }
                    decls.push(format!(
                        "(define-fun {post}__{}__len () (_ BitVec 8) {len_acc})",
                        v.name
                    ));

                    for pos in 1..=ml {
                        for f in record_fields {
                            let sort = scalar_sort_bv16(&f.ty);
                            let mut acc = format!("{pre}__{}__{pos}__{}", v.name, f.name);
                            for (gsym, sv) in seq_branches.iter().rev() {
                                let rhs = &sv.slots[pos - 1][&f.name].code;
                                if rhs != &acc {
                                    acc = format!("(ite {gsym} {rhs} {acc})");
                                }
                            }
                            decls.push(format!(
                                "(define-fun {post}__{}__{pos}__{} () {sort} {acc})",
                                v.name, f.name
                            ));
                        }
                    }
                }
            }
        }

        let assum_post = encode_finite_assumptions(ir, &post, None)?;
        if assum_post != "true" {
            assertions.push(assum_post);
        }
    }

    Ok(BmcSsaPrefix {
        decls,
        assertions,
        init_choice_vars,
    })
}

fn read_model_u64(outcome: &SolverOutcome, sym: &str) -> Option<u64> {
    if let Some(mv) = outcome.model.get(sym) {
        match mv {
            SmtModelValue::Bool(b) => return Some(u64::from(*b)),
            SmtModelValue::Bv { value, .. } => return Some(*value),
            _ => {}
        }
    }
    if let Some(raw) = outcome.raw_model.get(sym) {
        let t = raw.trim();
        if t == "true" {
            return Some(1);
        }
        if t == "false" {
            return Some(0);
        }
        if let Some(hex) = t.strip_prefix("#x") {
            return u64::from_str_radix(hex, 16).ok();
        }
        if let Some(bin) = t.strip_prefix("#b") {
            return u64::from_str_radix(bin, 2).ok();
        }
        if let Ok(v) = t.parse::<u64>() {
            return Some(v);
        }
    }
    None
}

#[derive(Debug, Clone)]
pub struct DecodedBmcTrace {
    pub init_choices: BTreeMap<String, u64>,
    pub action_steps: Vec<(usize, Vec<u64>)>,
}

/// Decode initial `DomainChoice` selections and `(act_id, param_vals)` steps from a functional SSA BMC SAT model.
pub fn decode_bmc_action_trace_from_outcome(
    ir: &ProtocolIr,
    outcome: &SolverOutcome,
    init_choice_vars: &[String],
    bound_k: usize,
) -> Result<DecodedBmcTrace, ProtocolError> {
    let required = |name: &str| {
        read_model_u64(outcome, name)
            .ok_or_else(|| ProtocolError::Smt(format!("SAT model omits {name}")))
    };
    let mut init_choices = BTreeMap::new();
    for var in init_choice_vars {
        init_choices.insert(var.clone(), required(&format!("s0__{var}"))?);
    }
    let mut action_steps = Vec::with_capacity(bound_k);
    for step in 0..bound_k {
        let act_id = required(&format!("act_id__{step}"))? as usize;
        if act_id > ir.actions.len() {
            return Err(ProtocolError::Smt("invalid decoded action selector".into()));
        }
        if act_id == 0 {
            action_steps.push((0, Vec::new()));
            continue;
        }
        let a_idx = act_id - 1;
        let act = &ir.actions[a_idx];
        let mut pvals = Vec::with_capacity(act.params.len());
        for p_idx in 0..act.params.len() {
            let sym = format!("act_p__{step}__{a_idx}__{p_idx}");
            pvals.push(required(&sym)?);
        }
        action_steps.push((act_id, pvals));
    }
    Ok(DecodedBmcTrace {
        init_choices,
        action_steps,
    })
}

// ============================================================================
// Part B: Unbounded Parameterized QF_UFBV Encoder (64-bit symbolic bounds + UF)
// ============================================================================

// One extra expression bit represents the exact sum of two BV64 counters.

pub struct UnboundedContext<'a> {
    pub ir: &'a ProtocolIr,
    pub decls: Vec<String>,
    pub param_bounds: Vec<String>,
    /// Ground index terms per domain name (Ackermann reduction universe).
    pub ground_terms: BTreeMap<String, Vec<String>>,
    counts: cardinality::Counts,
    point_indices: BTreeMap<String, String>,
    next_witness_id: usize,
}

impl<'a> UnboundedContext<'a> {
    pub fn new(ir: &'a ProtocolIr) -> Result<Self, ProtocolError> {
        crate::validate::check(ir, crate::validate::Mode::Induction)?;
        let mut decls = Vec::new();
        let mut param_bounds = Vec::new();
        let mut ground_terms = BTreeMap::new();

        for (name, c) in &ir.constants {
            if c.unbounded_symbolic {
                let sym = format!("C__{name}");
                decls.push(format!("(declare-const {sym} (_ BitVec 65))"));
                if c.min_value > 0 {
                    param_bounds.push(format!("(bvuge {sym} {})", bv64_lit(c.min_value)));
                }
                param_bounds.push(format!("(bvule {sym} {})", bv64_lit(u64::MAX)));
            }
        }

        // A scalar maximum of P + k exists only when checked_add succeeds.
        // Arithmetic is 65-bit, but each resulting IR bound must fit u64.
        for v in &ir.variables {
            if let VarType::BoundedInt {
                max: BoundExpr::ParamPlus { name, offset },
                ..
            } = &v.ty
            {
                if ir.constants.get(name).is_some_and(|c| c.unbounded_symbolic) {
                    param_bounds.push(format!("(bvule C__{name} {})", bv64_lit(u64::MAX - offset)));
                }
            }
        }
        for (dom, ddecl) in &ir.domains {
            let n = ir.domain_size(dom)?;
            if n > 1024 {
                return Err(ProtocolError::Smt(
                    "default domain exceeds exact premise-witness enumeration limit".into(),
                ));
            }
            ground_terms.insert(dom.clone(), (1..=n).map(bv64_lit).collect());
            if ddecl.unbounded_symbolic && matches!(ddecl.size, BoundExpr::Const { .. }) {
                let sym = format!("DOM__{dom}");
                decls.push(format!("(declare-const {sym} (_ BitVec 65))"));
                param_bounds.push(format!("(bvuge {sym} {})", bv64_lit(1)));
                param_bounds.push(format!("(bvule {sym} {})", bv64_lit(u64::MAX)));
            }
        }

        let mut ctx = Self {
            ir,
            decls,
            param_bounds,
            ground_terms,
            counts: cardinality::Counts::default(),
            point_indices: BTreeMap::new(),
            next_witness_id: 0,
        };
        for dom in ir.domains.keys() {
            let bound = ctx.domain_max_term(dom)?;
            ctx.param_bounds
                .push(format!("(bvuge {bound} {})", bv64_lit(1)));
        }
        Ok(ctx)
    }

    // Pin a concrete, fully instantiated parameter assignment for SAT premise witnesses.
    // Counterexample searches keep every parameter symbolic over its full BV64 interval.
    pub fn default_parameters(&self) -> Result<Vec<String>, ProtocolError> {
        let mut terms = Vec::new();
        for (k, c) in &self.ir.constants {
            if c.unbounded_symbolic {
                terms.push(format!("(= C__{k} {})", bv64_lit(c.value)));
            }
        }
        for k in self.ir.domains.keys() {
            terms.push(format!(
                "(= {} {})",
                self.domain_max_term(k)?,
                bv64_lit(self.ir.domain_size(k)?)
            ));
        }
        Ok(terms)
    }
    pub fn const_term(&self, name: &str) -> Result<String, ProtocolError> {
        let c = self
            .ir
            .constants
            .get(name)
            .ok_or_else(|| ProtocolError::Smt(format!("unknown constant '{name}'")))?;
        if c.unbounded_symbolic {
            Ok(format!("C__{name}"))
        } else {
            Ok(bv64_lit(c.value))
        }
    }

    pub fn bound_term(&self, b: &BoundExpr) -> Result<String, ProtocolError> {
        match b {
            BoundExpr::Const { value } => Ok(bv64_lit(*value)),
            BoundExpr::Param { name } => self.const_term(name),
            BoundExpr::ParamPlus { name, offset } => Ok(format!(
                "(bvadd {} {})",
                self.const_term(name)?,
                bv64_lit(*offset)
            )),
            BoundExpr::DomainSize { domain } => self.domain_max_term(domain),
        }
    }

    pub fn domain_max_term(&self, domain: &str) -> Result<String, ProtocolError> {
        let d = self
            .ir
            .domains
            .get(domain)
            .ok_or_else(|| ProtocolError::Smt(format!("unknown domain '{domain}'")))?;
        if d.unbounded_symbolic && matches!(d.size, BoundExpr::Const { .. }) {
            Ok(format!("DOM__{domain}"))
        } else {
            self.bound_term(&d.size)
        }
    }

    pub fn in_domain(&self, term: &str, domain: &str) -> Result<String, ProtocolError> {
        let hi = self.domain_max_term(domain)?;
        Ok(format!(
            "(and (bvuge {term} {}) (bvule {term} {hi}))",
            bv64_lit(1)
        ))
    }

    pub fn add_ground_term(&mut self, domain: &str, term: String) {
        let entry = self.ground_terms.entry(domain.to_string()).or_default();
        if !entry.contains(&term) {
            entry.push(term);
        }
    }

    pub fn declare_state(&mut self, prefix: &str) -> Result<(), ProtocolError> {
        for v in &self.ir.variables {
            match &v.ty {
                VarType::Bool => {
                    self.decls
                        .push(format!("(declare-const {prefix}__{} Bool)", v.name));
                }
                VarType::BoundedInt { .. } | VarType::Enum { .. } => {
                    self.decls.push(format!(
                        "(declare-const {prefix}__{} (_ BitVec 65))",
                        v.name
                    ));
                }
                VarType::DomainRef { domain, .. } => {
                    let sym = format!("{prefix}__{}", v.name);
                    self.decls
                        .push(format!("(declare-const {sym} (_ BitVec 65))"));
                    self.add_ground_term(domain, sym);
                }
                VarType::Map { codomain, .. } => {
                    let sort = if scalar_is_bool(codomain) {
                        "Bool"
                    } else {
                        "(_ BitVec 65)"
                    };
                    self.decls.push(format!(
                        "(declare-fun {prefix}__{} ((_ BitVec 65)) {sort})",
                        v.name
                    ));
                }
                VarType::BoundedSeq { .. } => {
                    return Err(ProtocolError::Smt(format!(
                        "unbounded QF_UFBV encoder does not support bounded seq '{}'",
                        v.name
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn encode_state_type_ok(&self, prefix: &str) -> Result<String, ProtocolError> {
        let mut parts = Vec::new();
        for v in &self.ir.variables {
            let sym = format!("{prefix}__{}", v.name);
            match &v.ty {
                VarType::Bool => {}
                VarType::BoundedInt { min, max } => {
                    if *min > 0 {
                        parts.push(format!("(bvuge {sym} {})", bv64_lit(*min)));
                    }
                    parts.push(format!("(bvule {sym} {})", self.bound_term(max)?));
                }
                VarType::Enum { enum_name } => {
                    let vs =
                        self.ir.enums.get(enum_name).ok_or_else(|| {
                            ProtocolError::Smt(format!("unknown enum '{enum_name}'"))
                        })?;
                    parts.push(format!("(bvult {sym} {})", bv64_lit(vs.len() as u64)));
                }
                VarType::DomainRef {
                    domain,
                    allow_zero_none,
                } => {
                    if !allow_zero_none {
                        parts.push(format!("(bvuge {sym} {})", bv64_lit(1)));
                    }
                    parts.push(format!("(bvule {sym} {})", self.domain_max_term(domain)?));
                }
                VarType::Map { domain, codomain } => {
                    if !scalar_is_bool(codomain) {
                        if let Some(terms) = self.ground_terms.get(domain) {
                            for t in terms {
                                let app = format!("({sym} {t})");
                                let in_d = self.in_domain(t, domain)?;
                                let c = self.scalar_range_constraint(&app, codomain)?;
                                parts.push(format!("(=> {in_d} {c})"));
                            }
                        }
                    }
                }
                VarType::BoundedSeq { .. } => {}
            }
        }
        Ok(smt_and(parts))
    }

    fn scalar_range_constraint(
        &self,
        term: &str,
        ty: &ScalarType,
    ) -> Result<String, ProtocolError> {
        match ty {
            ScalarType::Bool => Ok("true".to_string()),
            ScalarType::BoundedInt { min, max } => {
                let mut p = Vec::new();
                if *min > 0 {
                    p.push(format!("(bvuge {term} {})", bv64_lit(*min)));
                }
                p.push(format!("(bvule {term} {})", self.bound_term(max)?));
                Ok(smt_and(p))
            }
            ScalarType::Enum { enum_name } => {
                let vs = self
                    .ir
                    .enums
                    .get(enum_name)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown enum '{enum_name}'")))?;
                Ok(format!("(bvult {term} {})", bv64_lit(vs.len() as u64)))
            }
            ScalarType::DomainRef {
                domain,
                allow_zero_none,
            } => {
                let mut p = Vec::new();
                if !allow_zero_none {
                    p.push(format!("(bvuge {term} {})", bv64_lit(1)));
                }
                p.push(format!("(bvule {term} {})", self.domain_max_term(domain)?));
                Ok(smt_and(p))
            }
        }
    }

    pub fn fresh_domain_const(
        &mut self,
        base: &str,
        domain: &str,
    ) -> Result<(String, String), ProtocolError> {
        self.next_witness_id += 1;
        let sym = format!("{base}__{}", self.next_witness_id);
        self.decls
            .push(format!("(declare-const {sym} (_ BitVec 65))"));
        self.add_ground_term(domain, sym.clone());
        let bound = self.in_domain(&sym, domain)?;
        Ok((sym, bound))
    }

    /// Encode an expression in `QF_UFBV`.
    /// - `positive_polarity == true`: `Forall` instantiates over `ground_terms[domain]`, `Exists` Skolemizes to a fresh constant.
    /// - `positive_polarity == false` (for negated conclusion `~P`): `Forall` Skolemizes to a fresh constant `skolem_x` (negated universal = existential counterexample).
    pub fn encode_expr(
        &mut self,
        prefix: &str,
        env: &BTreeMap<String, SmtTerm>,
        expr: &Expr,
        positive_polarity: bool,
    ) -> Result<SmtTerm, ProtocolError> {
        match expr {
            Expr::BoolLit { value } => {
                Ok(SmtTerm::bool_term(if *value { "true" } else { "false" }))
            }
            Expr::IntLit { value } => Ok(SmtTerm::bv_term(bv64_lit(*value))),
            Expr::EnumLit { enum_name, variant } => Ok(SmtTerm::bv_term(bv64_lit(
                self.ir.enum_index(enum_name, variant)?,
            ))),
            Expr::ConstRef { name } => Ok(SmtTerm::bv_term(self.const_term(name)?)),
            Expr::DomainSize { domain } => Ok(SmtTerm::bv_term(self.domain_max_term(domain)?)),
            Expr::VarRef { name } => {
                if let Some(t) = env.get(name) {
                    Ok(t.clone())
                } else {
                    let decl = self
                        .ir
                        .var_decl(name)
                        .ok_or_else(|| ProtocolError::Smt(format!("unknown var '{name}'")))?;
                    let sym = format!("{prefix}__{name}");
                    if var_type_is_bool(&decl.ty) {
                        Ok(SmtTerm::bool_term(sym))
                    } else {
                        Ok(SmtTerm::bv_term(sym))
                    }
                }
            }
            Expr::Not { expr } => {
                let t = self.encode_expr(prefix, env, expr, !positive_polarity)?;
                Ok(SmtTerm::bool_term(format!("(not {})", t.code)))
            }
            Expr::And { items } => {
                let mut parts = Vec::with_capacity(items.len());
                for it in items {
                    parts.push(self.encode_expr(prefix, env, it, positive_polarity)?.code);
                }
                Ok(SmtTerm::bool_term(smt_and(parts)))
            }
            Expr::Or { items } => {
                let mut parts = Vec::with_capacity(items.len());
                for it in items {
                    parts.push(self.encode_expr(prefix, env, it, positive_polarity)?.code);
                }
                Ok(SmtTerm::bool_term(smt_or(parts)))
            }
            Expr::Implies { lhs, rhs } => {
                let l = self.encode_expr(prefix, env, lhs, !positive_polarity)?;
                let r = self.encode_expr(prefix, env, rhs, positive_polarity)?;
                Ok(SmtTerm::bool_term(format!("(=> {} {})", l.code, r.code)))
            }
            Expr::Iff { lhs, rhs } => {
                let l = self.encode_expr(prefix, env, lhs, positive_polarity)?;
                let r = self.encode_expr(prefix, env, rhs, positive_polarity)?;
                Ok(SmtTerm::bool_term(format!("(= {} {})", l.code, r.code)))
            }
            Expr::Eq { lhs, rhs } => {
                let l = self.encode_expr(prefix, env, lhs, positive_polarity)?;
                let r = self.encode_expr(prefix, env, rhs, positive_polarity)?;
                Ok(SmtTerm::bool_term(format!("(= {} {})", l.code, r.code)))
            }
            Expr::Ne { lhs, rhs } => {
                let l = self.encode_expr(prefix, env, lhs, positive_polarity)?;
                let r = self.encode_expr(prefix, env, rhs, positive_polarity)?;
                Ok(SmtTerm::bool_term(format!(
                    "(not (= {} {}))",
                    l.code, r.code
                )))
            }
            Expr::Lt { lhs, rhs } => {
                let l = self.encode_expr(prefix, env, lhs, positive_polarity)?;
                let r = self.encode_expr(prefix, env, rhs, positive_polarity)?;
                Ok(SmtTerm::bool_term(format!("(bvult {} {})", l.code, r.code)))
            }
            Expr::Le { lhs, rhs } => {
                let l = self.encode_expr(prefix, env, lhs, positive_polarity)?;
                let r = self.encode_expr(prefix, env, rhs, positive_polarity)?;
                Ok(SmtTerm::bool_term(format!("(bvule {} {})", l.code, r.code)))
            }
            Expr::Gt { lhs, rhs } => {
                let l = self.encode_expr(prefix, env, lhs, positive_polarity)?;
                let r = self.encode_expr(prefix, env, rhs, positive_polarity)?;
                Ok(SmtTerm::bool_term(format!("(bvugt {} {})", l.code, r.code)))
            }
            Expr::Ge { lhs, rhs } => {
                let l = self.encode_expr(prefix, env, lhs, positive_polarity)?;
                let r = self.encode_expr(prefix, env, rhs, positive_polarity)?;
                Ok(SmtTerm::bool_term(format!("(bvuge {} {})", l.code, r.code)))
            }
            Expr::InSet { elem, candidates } => {
                let e = self.encode_expr(prefix, env, elem, positive_polarity)?;
                let mut parts = Vec::with_capacity(candidates.len());
                for c in candidates {
                    let ct = self.encode_expr(prefix, env, c, positive_polarity)?;
                    parts.push(format!("(= {} {})", e.code, ct.code));
                }
                Ok(SmtTerm::bool_term(smt_or(parts)))
            }
            Expr::Add { lhs, rhs } => {
                let l = self.encode_expr(prefix, env, lhs, positive_polarity)?;
                let r = self.encode_expr(prefix, env, rhs, positive_polarity)?;
                Ok(SmtTerm::bv_term(format!("(bvadd {} {})", l.code, r.code)))
            }
            Expr::Sub { lhs, rhs } => {
                let l = self.encode_expr(prefix, env, lhs, positive_polarity)?;
                let r = self.encode_expr(prefix, env, rhs, positive_polarity)?;
                Ok(SmtTerm::bv_term(format!("(bvsub {} {})", l.code, r.code)))
            }
            Expr::Ite {
                cond,
                then_expr,
                else_expr,
            } => {
                let c = self.encode_expr(prefix, env, cond, positive_polarity)?;
                let t = self.encode_expr(prefix, env, then_expr, positive_polarity)?;
                let e = self.encode_expr(prefix, env, else_expr, positive_polarity)?;
                Ok(SmtTerm {
                    code: format!("(ite {} {} {})", c.code, t.code, e.code),
                    is_bool: t.is_bool,
                })
            }
            Expr::Let { name, value, body } => {
                let v = self.encode_expr(prefix, env, value, positive_polarity)?;
                let mut env2 = env.clone();
                env2.insert(name.clone(), v);
                self.encode_expr(prefix, &env2, body, positive_polarity)
            }
            Expr::MapIndex { map, index } => {
                let decl = self
                    .ir
                    .var_decl(map)
                    .ok_or_else(|| ProtocolError::Smt(format!("unknown map '{map}'")))?;
                let VarType::Map { codomain, .. } = &decl.ty else {
                    return Err(ProtocolError::Smt(format!("'{map}' is not map")));
                };
                let idx_t = self.encode_expr(prefix, env, index, positive_polarity)?;
                Ok(SmtTerm {
                    code: format!("({prefix}__{map} {})", idx_t.code),
                    is_bool: scalar_is_bool(codomain),
                })
            }
            Expr::Count { var, domain, body } => {
                self.register_count(prefix, env, var, domain, body)
            }
            Expr::Forall { var, domain, body } => {
                let QuantDomain::Named { domain } = domain else {
                    return Err(ProtocolError::Smt(
                        "unbounded QF_UFBV encoder only supports named domains in Forall".into(),
                    ));
                };
                if positive_polarity {
                    let terms = self.ground_terms.get(domain).cloned().unwrap_or_default();
                    let mut parts = Vec::with_capacity(terms.len());
                    for t in terms {
                        let in_d = self.in_domain(&t, domain)?;
                        let mut env2 = env.clone();
                        env2.insert(var.clone(), SmtTerm::bv_term(t));
                        let b = self.encode_expr(prefix, &env2, body, true)?;
                        parts.push(format!("(=> {in_d} {})", b.code));
                    }
                    Ok(SmtTerm::bool_term(smt_and(parts)))
                } else {
                    // Under negation `~(Forall x in D. body)` <=> `Exists sk in D. ~body(sk)`
                    // Express directly as `(=> (in_dom sk D) (body sk))` so wrapping `(not ...)` produces `(and (in_dom sk D) (not (body sk)))`!
                    let (sk, in_d) = self.fresh_domain_const(&format!("sk_{var}"), domain)?;
                    let mut env2 = env.clone();
                    env2.insert(var.clone(), SmtTerm::bv_term(sk));
                    let b = self.encode_expr(prefix, &env2, body, false)?;
                    Ok(SmtTerm::bool_term(format!("(=> {in_d} {})", b.code)))
                }
            }
            Expr::Exists { var, domain, body } => {
                let QuantDomain::Named { domain } = domain else {
                    return Err(ProtocolError::Smt(
                        "unbounded QF_UFBV encoder only supports named domains in Exists".into(),
                    ));
                };
                if positive_polarity {
                    let (wit, in_d) = self.fresh_domain_const(&format!("wit_{var}"), domain)?;
                    let mut env2 = env.clone();
                    env2.insert(var.clone(), SmtTerm::bv_term(wit));
                    let b = self.encode_expr(prefix, &env2, body, true)?;
                    Ok(SmtTerm::bool_term(format!("(and {in_d} {})", b.code)))
                } else {
                    let terms = self.ground_terms.get(domain).cloned().unwrap_or_default();
                    let mut parts = Vec::with_capacity(terms.len());
                    for t in terms {
                        let in_d = self.in_domain(&t, domain)?;
                        let mut env2 = env.clone();
                        env2.insert(var.clone(), SmtTerm::bv_term(t));
                        let b = self.encode_expr(prefix, &env2, body, false)?;
                        parts.push(format!("(and {in_d} {})", b.code));
                    }
                    Ok(SmtTerm::bool_term(smt_or(parts)))
                }
            }
            Expr::SeqLen { .. }
            | Expr::SeqIsEmpty { .. }
            | Expr::SeqHeadField { .. }
            | Expr::SeqIndexField { .. } => Err(ProtocolError::Smt(
                "unbounded QF_UFBV encoder does not support bounded sequences".into(),
            )),
        }
    }

    pub fn encode_init(&self, prefix: &str) -> Result<String, ProtocolError> {
        let mut parts = Vec::new();
        for item in &self.ir.init {
            match item {
                VarInit::Bool { var, value } => {
                    parts.push(if *value {
                        format!("{prefix}__{var}")
                    } else {
                        format!("(not {prefix}__{var})")
                    });
                }
                VarInit::Int { var, value } => {
                    parts.push(format!("(= {prefix}__{var} {})", bv64_lit(*value)));
                }
                VarInit::Enum { var, variant } => {
                    let decl = self
                        .ir
                        .var_decl(var)
                        .ok_or_else(|| ProtocolError::Smt(format!("unknown var '{var}'")))?;
                    let VarType::Enum { enum_name } = &decl.ty else {
                        return Err(ProtocolError::Smt(format!("'{var}' is not enum")));
                    };
                    let idx = self.ir.enum_index(enum_name, variant)?;
                    parts.push(format!("(= {prefix}__{var} {})", bv64_lit(idx)));
                }
                VarInit::DomainChoice { var, domain } => {
                    parts.push(self.in_domain(&format!("{prefix}__{var}"), domain)?);
                }
                VarInit::MapConstBool { var, value } => {
                    let decl = self
                        .ir
                        .var_decl(var)
                        .ok_or_else(|| ProtocolError::Smt(format!("unknown map '{var}'")))?;
                    let VarType::Map { domain, .. } = &decl.ty else {
                        return Err(ProtocolError::Smt(format!("'{var}' is not map")));
                    };
                    if let Some(terms) = self.ground_terms.get(domain) {
                        for t in terms {
                            let in_d = self.in_domain(t, domain)?;
                            let app = format!("({prefix}__{var} {t})");
                            let val_c = if *value { app } else { format!("(not {app})") };
                            parts.push(format!("(=> {in_d} {val_c})"));
                        }
                    }
                }
                VarInit::MapConstInt { var, value } => {
                    let decl = self
                        .ir
                        .var_decl(var)
                        .ok_or_else(|| ProtocolError::Smt(format!("unknown map '{var}'")))?;
                    let VarType::Map { domain, .. } = &decl.ty else {
                        return Err(ProtocolError::Smt(format!("'{var}' is not map")));
                    };
                    if let Some(terms) = self.ground_terms.get(domain) {
                        for t in terms {
                            let in_d = self.in_domain(t, domain)?;
                            parts.push(format!(
                                "(=> {in_d} (= ({prefix}__{var} {t}) {}))",
                                bv64_lit(*value)
                            ));
                        }
                    }
                }
                VarInit::MapConstEnum { var, variant } => {
                    let decl = self
                        .ir
                        .var_decl(var)
                        .ok_or_else(|| ProtocolError::Smt(format!("unknown map '{var}'")))?;
                    let VarType::Map {
                        domain,
                        codomain: ScalarType::Enum { enum_name },
                    } = &decl.ty
                    else {
                        return Err(ProtocolError::Smt(format!("'{var}' is not enum map")));
                    };
                    let idx = self.ir.enum_index(enum_name, variant)?;
                    if let Some(terms) = self.ground_terms.get(domain) {
                        for t in terms {
                            let in_d = self.in_domain(t, domain)?;
                            parts.push(format!(
                                "(=> {in_d} (= ({prefix}__{var} {t}) {}))",
                                bv64_lit(idx)
                            ));
                        }
                    }
                }
                VarInit::SeqEmpty { .. } => {}
            }
        }
        Ok(smt_and(parts))
    }

    pub fn encode_action(
        &mut self,
        act: &ActionDecl,
        pre: &str,
        post: &str,
        bound_params: &BTreeMap<String, SmtTerm>,
    ) -> Result<String, ProtocolError> {
        let mut env = bound_params.clone();
        let mut clauses = Vec::new();

        for p in &act.params {
            if env.contains_key(p.name()) {
                continue;
            }
            match p {
                ActionParam::Domain { name, domain } => {
                    let (sym, in_d) =
                        self.fresh_domain_const(&format!("act_{}_{name}", act.id), domain)?;
                    clauses.push(in_d);
                    env.insert(name.clone(), SmtTerm::bv_term(sym));
                }
                ActionParam::Bool { name } => {
                    self.next_witness_id += 1;
                    let sym = format!("act_{}_{name}__{}", act.id, self.next_witness_id);
                    self.decls.push(format!("(declare-const {sym} Bool)"));
                    env.insert(name.clone(), SmtTerm::bool_term(sym));
                }
            }
        }

        for lb in &act.let_bindings {
            let v = self.encode_expr(pre, &env, &lb.value, true)?;
            env.insert(lb.name.clone(), v);
        }

        clauses.push(self.encode_expr(pre, &env, &act.guard, true)?.code);

        let mut updated = BTreeMap::new();
        for u in &act.updates {
            updated.insert(u.var_name(), u);
        }

        // Pre-pass: add any dynamic index terms from MapPoint / MapCondPoint into ground_terms
        for u in &act.updates {
            match u {
                VarUpdate::MapPoint { var, index, .. }
                | VarUpdate::MapCondPoint { var, index, .. } => {
                    if let Some(decl) = self.ir.var_decl(var) {
                        if let VarType::Map { domain, .. } = &decl.ty {
                            let idx_t = self.encode_expr(pre, &env, index, true)?;
                            self.point_indices.insert(var.clone(), idx_t.code.clone());
                            self.add_ground_term(domain, idx_t.code);
                        }
                    }
                }
                _ => {}
            }
        }

        for v in &self.ir.variables {
            if let Some(upd) = updated.get(v.name.as_str()) {
                match upd {
                    VarUpdate::Scalar { value, .. } => {
                        let rhs = self.encode_expr(pre, &env, value, true)?;
                        clauses.push(format!("(= {post}__{} {})", v.name, rhs.code));
                    }
                    VarUpdate::MapPoint { index, value, .. } => {
                        let VarType::Map { domain, .. } = &v.ty else {
                            return Err(ProtocolError::Smt("MapPoint on non-map".into()));
                        };
                        let idx_t = self.encode_expr(pre, &env, index, true)?;
                        let val_t = self.encode_expr(pre, &env, value, true)?;
                        let terms = self.ground_terms.get(domain).cloned().unwrap_or_default();
                        for t in terms {
                            let in_d = self.in_domain(&t, domain)?;
                            clauses.push(format!(
                                "(=> {in_d} (= ({post}__{} {t}) (ite (= {t} {}) {} ({pre}__{} {t}))))",
                                v.name, idx_t.code, val_t.code, v.name
                            ));
                        }
                    }
                    VarUpdate::MapCondPoint {
                        cond, index, value, ..
                    } => {
                        let VarType::Map { domain, .. } = &v.ty else {
                            return Err(ProtocolError::Smt("MapCondPoint on non-map".into()));
                        };
                        let cond_t = self.encode_expr(pre, &env, cond, true)?;
                        let idx_t = self.encode_expr(pre, &env, index, true)?;
                        let val_t = self.encode_expr(pre, &env, value, true)?;
                        let terms = self.ground_terms.get(domain).cloned().unwrap_or_default();
                        for t in terms {
                            let in_d = self.in_domain(&t, domain)?;
                            clauses.push(format!(
                                "(=> {in_d} (= ({post}__{} {t}) (ite (and {} (= {t} {})) {} ({pre}__{} {t}))))",
                                v.name, cond_t.code, idx_t.code, val_t.code, v.name
                            ));
                        }
                    }
                    VarUpdate::MapTotal {
                        elem_var,
                        domain,
                        value,
                        ..
                    } => {
                        let terms = self.ground_terms.get(domain).cloned().unwrap_or_default();
                        for t in terms {
                            let in_d = self.in_domain(&t, domain)?;
                            let mut env2 = env.clone();
                            env2.insert(elem_var.clone(), SmtTerm::bv_term(t.clone()));
                            let val_t = self.encode_expr(pre, &env2, value, true)?;
                            clauses.push(format!(
                                "(=> {in_d} (= ({post}__{} {t}) {}))",
                                v.name, val_t.code
                            ));
                        }
                    }
                    VarUpdate::Seq { .. } => {
                        return Err(ProtocolError::Smt(
                            "unbounded QF_UFBV encoder does not support Seq update".into(),
                        ));
                    }
                }
            } else {
                // UNCHANGED
                match &v.ty {
                    VarType::Bool
                    | VarType::BoundedInt { .. }
                    | VarType::Enum { .. }
                    | VarType::DomainRef { .. } => {
                        clauses.push(format!("(= {post}__{} {pre}__{})", v.name, v.name));
                    }
                    VarType::Map { domain, .. } => {
                        let terms = self.ground_terms.get(domain).cloned().unwrap_or_default();
                        for t in terms {
                            let in_d = self.in_domain(&t, domain)?;
                            clauses.push(format!(
                                "(=> {in_d} (= ({post}__{} {t}) ({pre}__{} {t})))",
                                v.name, v.name
                            ));
                        }
                    }
                    VarType::BoundedSeq { .. } => {}
                }
            }
        }

        Ok(smt_and(clauses))
    }
}
