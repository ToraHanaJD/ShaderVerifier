//! Definedness of partial IR operations. Generate formulas over pre-state values so an
//! invalid transition cannot disappear behind a bit-vector selector or a truncated sequence.
use super::*;
use Expr::*;
fn yes() -> Expr {
    BoolLit { value: true }
}
fn lit(n: u64) -> Expr {
    IntLit { value: n }
}
fn both(a: Expr, b: Expr) -> Expr {
    if a == yes() {
        b
    } else if b == yes() || a == b {
        a
    } else {
        And { items: vec![a, b] }
    }
}
fn under(a: Expr, b: Expr) -> Expr {
    if b == yes() {
        b
    } else {
        Implies {
            lhs: a.into(),
            rhs: b.into(),
        }
    }
}
fn bind(n: &str, v: &Expr, b: Expr) -> Expr {
    if b == yes() {
        b
    } else {
        Let {
            name: n.into(),
            value: v.clone().into(),
            body: b.into(),
        }
    }
}
fn forall(n: &str, d: &QuantDomain, b: Expr) -> Expr {
    if b == yes() {
        b
    } else {
        Forall {
            var: n.into(),
            domain: d.clone(),
            body: b.into(),
        }
    }
}
fn seq_len(name: &str) -> Expr {
    SeqLen {
        seq: Box::new(SeqExpr::Var { name: name.into() }),
    }
}
fn between(c: &Checker, x: &Expr, e: &Env, lo: u128, hi: u128) -> Result<Expr> {
    let (a, b) = c.expr(x, e)?.range()?;
    let lower = if a >= lo {
        yes()
    } else {
        Ge {
            lhs: x.clone().into(),
            rhs: lit(lo as u64).into(),
        }
    };
    let upper = if b <= hi {
        yes()
    } else {
        Le {
            lhs: x.clone().into(),
            rhs: lit(hi as u64).into(),
        }
    };
    Ok(both(lower, upper))
}
impl Checker<'_> {
    fn index_ok(&self, x: &Expr, e: &Env, d: &str) -> Result<Expr> {
        let check = between(self, x, e, 1, self.domain(d)?.into())?;
        Ok(if self.mode == Mode::Induction {
            both(
                check,
                Le {
                    lhs: x.clone().into(),
                    rhs: DomainSize { domain: d.into() }.into(),
                },
            )
        } else {
            check
        })
    }
    fn seq_index_ok(&self, x: &Expr, e: &Env, s: &str) -> Result<Expr> {
        let lower = between(self, x, e, 1, u128::MAX)?;
        Ok(both(
            lower,
            Le {
                lhs: x.clone().into(),
                rhs: seq_len(s).into(),
            },
        ))
    }
    fn sized(&self, x: &Expr, e: &Env, sort: Sort) -> Result<Expr> {
        Ok(both(
            self.defined(x, e)?,
            match sort {
                Sort::Bool => yes(),
                Sort::Nat(l, h) => between(self, x, e, l, h)?,
            },
        ))
    }
    fn seq_defined(&self, s: &SeqExpr, e: &Env, fs: Option<&[RecordFieldDecl]>) -> Result<Expr> {
        Ok(match s {
            SeqExpr::Empty | SeqExpr::Var { .. } => yes(),
            SeqExpr::Tail { seq } => self.seq_index_ok(&lit(1), e, seq)?,
            SeqExpr::AppendRecord { seq, fields } => {
                let fs = match fs {
                    Some(v) => v,
                    None => {
                        if let SeqExpr::Var { name } = &**seq {
                            self.seq(name)?.1
                        } else {
                            return invalid("ambiguous append record type");
                        }
                    }
                };
                let mut ok = self.seq_defined(seq, e, Some(fs))?;
                for f in fs {
                    ok = both(ok, self.sized(&fields[&f.name], e, self.scalar(&f.ty)?)?);
                }
                ok
            }
            SeqExpr::Concat { left, right } => both(
                self.seq_defined(left, e, fs)?,
                self.seq_defined(right, e, fs)?,
            ),
            SeqExpr::Ite {
                cond,
                then_seq,
                else_seq,
            } => both(
                self.defined(cond, e)?,
                both(
                    under(*cond.clone(), self.seq_defined(then_seq, e, fs)?),
                    under(
                        Not { expr: cond.clone() },
                        self.seq_defined(else_seq, e, fs)?,
                    ),
                ),
            ),
        })
    }
    fn defined(&self, x: &Expr, e: &Env) -> Result<Expr> {
        Ok(match x {
            BoolLit { .. }
            | IntLit { .. }
            | EnumLit { .. }
            | ConstRef { .. }
            | DomainSize { .. }
            | VarRef { .. } => yes(),
            Not { expr } => self.defined(expr, e)?,
            And { items } | Or { items } => {
                let mut rest = yes();
                for it in items.iter().rev() {
                    let keep = if matches!(x, And { .. }) {
                        it.clone()
                    } else {
                        Not {
                            expr: it.clone().into(),
                        }
                    };
                    rest = both(self.defined(it, e)?, under(keep, rest));
                }
                rest
            }
            Implies { lhs, rhs } => both(
                self.defined(lhs, e)?,
                under(*lhs.clone(), self.defined(rhs, e)?),
            ),
            Iff { lhs, rhs }
            | Eq { lhs, rhs }
            | Ne { lhs, rhs }
            | Lt { lhs, rhs }
            | Le { lhs, rhs }
            | Gt { lhs, rhs }
            | Ge { lhs, rhs }
            | Add { lhs, rhs }
            | Sub { lhs, rhs } => both(self.defined(lhs, e)?, self.defined(rhs, e)?),
            Ite {
                cond,
                then_expr,
                else_expr,
            } => both(
                self.defined(cond, e)?,
                both(
                    under(*cond.clone(), self.defined(then_expr, e)?),
                    under(Not { expr: cond.clone() }, self.defined(else_expr, e)?),
                ),
            ),
            Let { name, value, body } => {
                let mut sub = e.clone();
                self.bind(&mut sub, name, self.expr(value, e)?)?;
                both(
                    self.defined(value, e)?,
                    bind(name, value, self.defined(body, &sub)?),
                )
            }
            InSet { elem, candidates } => {
                let mut ok = self.defined(elem, e)?;
                for x in candidates {
                    ok = both(ok, self.defined(x, e)?);
                }
                ok
            }
            Count { var, domain, body } => {
                let mut sub = e.clone();
                self.bind(
                    &mut sub,
                    var,
                    self.interval(1, self.domain(domain)?.into())?,
                )?;
                forall(
                    var,
                    &QuantDomain::Named {
                        domain: domain.clone(),
                    },
                    self.defined(body, &sub)?,
                )
            }
            Forall { var, domain, body } | Exists { var, domain, body } => {
                let hi = match domain {
                    QuantDomain::Named { domain } => self.domain(domain)?.into(),
                    QuantDomain::SeqIndices { seq, .. } => self.seq(seq)?.0,
                };
                let mut sub = e.clone();
                self.bind(&mut sub, var, self.interval(1, hi)?)?;
                forall(var, domain, self.defined(body, &sub)?)
            }
            MapIndex { map, index } => both(
                self.defined(index, e)?,
                self.index_ok(index, e, self.map(map)?.0)?,
            ),
            SeqLen { seq } | SeqIsEmpty { seq } => self.seq_defined(seq, e, None)?,
            SeqHeadField { seq, .. } => self.seq_index_ok(&lit(1), e, seq)?,
            SeqIndexField { seq, index, .. } => {
                both(self.defined(index, e)?, self.seq_index_ok(index, e, seq)?)
            }
        })
    }
    fn update_ok(&self, u: &VarUpdate, e: &Env) -> Result<Expr> {
        Ok(match u {
            VarUpdate::Scalar { var, value } if self.unit_decrement(var, value)? => Gt {
                lhs: VarRef { name: var.clone() }.into(),
                rhs: lit(0).into(),
            },
            VarUpdate::Scalar { var, value } => self.sized(value, e, self.value(var)?)?,
            VarUpdate::MapPoint { var, index, value }
            | VarUpdate::MapCondPoint {
                var, index, value, ..
            } => {
                let (d, t) = self.map(var)?;
                let ok = both(
                    both(self.defined(index, e)?, self.index_ok(index, e, d)?),
                    self.sized(value, e, self.scalar(t)?)?,
                );
                if let VarUpdate::MapCondPoint { cond, .. } = u {
                    both(self.defined(cond, e)?, under(cond.clone(), ok))
                } else {
                    ok
                }
            }
            VarUpdate::MapTotal {
                var,
                domain,
                elem_var,
                value,
            } => {
                let mut sub = e.clone();
                self.bind(
                    &mut sub,
                    elem_var,
                    self.interval(1, self.domain(domain)?.into())?,
                )?;
                forall(
                    elem_var,
                    &QuantDomain::Named {
                        domain: domain.clone(),
                    },
                    self.sized(value, &sub, self.scalar(self.map(var)?.1)?)?,
                )
            }
            VarUpdate::Seq { var, value } => {
                let (max, fs) = self.seq(var)?;
                let len = SeqLen {
                    seq: value.clone().into(),
                };
                both(
                    self.seq_defined(value, e, Some(fs))?,
                    between(self, &len, e, 0, max)?,
                )
            }
        })
    }
}
pub(crate) fn definedness(ir: &ProtocolIr) -> Result<Expr> {
    model_definedness(ir, Mode::FiniteSmt)
}
pub(crate) fn unbounded_definedness(ir: &ProtocolIr) -> Result<NamedFormula> {
    Ok(NamedFormula {
        id: "DefinedIR".into(),
        expr: model_definedness(ir, Mode::Induction)?,
        description: Some("All selected IR operations have valid operands".into()),
    })
}
fn model_definedness(ir: &ProtocolIr, mode: Mode) -> Result<Expr> {
    let c = Checker { ir, mode };
    let empty = Env::new();
    let mut parts = Vec::new();
    for f in ir.safety.iter().chain(&ir.assumptions).chain(&ir.witnesses) {
        parts.push(c.defined(&f.expr, &empty)?);
    }
    if mode == Mode::Induction {
        for f in &ir.inductive_invariants {
            parts.push(c.defined(&f.expr, &empty)?);
        }
    }
    for act in &ir.actions {
        let mut env = empty.clone();
        for p in &act.params {
            let t = match p {
                ActionParam::Bool { .. } => Sort::Bool,
                ActionParam::Domain { domain, .. } => c.interval(1, c.domain(domain)?.into())?,
            };
            c.bind(&mut env, p.name(), t)?;
        }
        let mut bindings = Vec::new();
        for lb in &act.let_bindings {
            bindings.push(c.defined(&lb.value, &env)?);
            let t = c.expr(&lb.value, &env)?;
            c.bind(&mut env, &lb.name, t)?;
        }
        let mut updates = yes();
        for u in &act.updates {
            updates = both(updates, c.update_ok(u, &env)?);
        }
        let mut ok = both(
            c.defined(&act.guard, &env)?,
            under(act.guard.clone(), updates),
        );
        for (lb, def) in act.let_bindings.iter().zip(bindings).rev() {
            ok = both(def, bind(&lb.name, &lb.value, ok));
        }
        for p in act.params.iter().rev() {
            match p {
                ActionParam::Domain { name, domain } => {
                    ok = forall(
                        name,
                        &QuantDomain::Named {
                            domain: domain.clone(),
                        },
                        ok,
                    )
                }
                ActionParam::Bool { name } => {
                    ok = both(
                        bind(name, &BoolLit { value: false }, ok.clone()),
                        bind(name, &BoolLit { value: true }, ok),
                    )
                }
            }
        }
        parts.push(ok);
    }
    Ok(And {
        items: parts.into_iter().filter(|x| x != &yes()).collect(),
    })
}
