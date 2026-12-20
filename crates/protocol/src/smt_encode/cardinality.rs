//! Each concrete model extends to these constraints by interpreting every symbol
//! as the actual cardinality. Unobserved elements need not be enumerated.
use super::*;
use std::collections::BTreeSet;

type Env = BTreeMap<String, SmtTerm>;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    prefix: String,
    var: String,
    domain: String,
    body: String,
    // The same syntax can denote different sets inside a quantifier or let.
    captures: Env,
}

#[derive(Clone)]
struct Count {
    key: Key,
    symbol: String,
    body: Expr,
    uses: Uses,
}

#[derive(Default)]
pub(super) struct Counts {
    ids: BTreeMap<Key, usize>,
    terms: Vec<Count>,
}

#[derive(Clone, Default)]
struct Uses {
    names: BTreeSet<String>,
    maps: BTreeSet<String>,
    indirect: BTreeSet<String>,
    complex: bool,
}

impl Uses {
    fn visit(&mut self, expr: &mut Expr, var: &str) {
        use Expr::*;
        // A predicate is used in both polarities in the partition. A one-sided
        // grounding of a quantifier would be unsound here. Count its witnesses
        // instead, so a concrete interpretation always satisfies both bounds.
        let universal = matches!(expr, Forall { .. });
        if let Forall {
            var: inner,
            domain: QuantDomain::Named { domain },
            body,
        }
        | Exists {
            var: inner,
            domain: QuantDomain::Named { domain },
            body,
        } = expr
        {
            let lhs = Box::new(Count {
                var: inner.clone(),
                domain: domain.clone(),
                body: body.clone(),
            });
            *expr = if universal {
                Eq {
                    lhs,
                    rhs: Box::new(DomainSize {
                        domain: domain.clone(),
                    }),
                }
            } else {
                Ne {
                    lhs,
                    rhs: Box::new(IntLit { value: 0 }),
                }
            };
        }
        match expr {
            BoolLit { .. }
            | IntLit { .. }
            | EnumLit { .. }
            | ConstRef { .. }
            | DomainSize { .. } => {}
            VarRef { name } => {
                self.names.insert(name.clone());
            }
            MapIndex { map, index } => {
                self.maps.insert(map.clone());
                if !matches!(index.as_ref(), VarRef { name } if name == var) {
                    self.indirect.insert(map.clone());
                    self.visit(index, var);
                }
            }
            Not { expr } => self.visit(expr, var),
            And { items } | Or { items } => {
                for item in items {
                    self.visit(item, var);
                }
            }
            InSet { elem, candidates } => {
                self.visit(elem, var);
                for item in candidates {
                    self.visit(item, var);
                }
            }
            Implies { lhs, rhs }
            | Iff { lhs, rhs }
            | Eq { lhs, rhs }
            | Ne { lhs, rhs }
            | Lt { lhs, rhs }
            | Le { lhs, rhs }
            | Gt { lhs, rhs }
            | Ge { lhs, rhs }
            | Add { lhs, rhs }
            | Sub { lhs, rhs } => {
                self.visit(lhs, var);
                self.visit(rhs, var);
            }
            Ite {
                cond,
                then_expr,
                else_expr,
            } => {
                self.visit(cond, var);
                self.visit(then_expr, var);
                self.visit(else_expr, var);
            }
            Let { name, value, body } => {
                self.complex |= name == var;
                self.visit(value, var);
                self.visit(body, var);
            }
            Count { body, .. } | Forall { body, .. } | Exists { body, .. } => {
                self.complex = true;
                self.visit(body, var);
            }
            // Sequences are rejected by declare_state in this backend.
            SeqLen { .. } | SeqIsEmpty { .. } | SeqHeadField { .. } | SeqIndexField { .. } => {
                self.complex = true;
            }
        }
    }
}

impl Count {
    fn at(&self, ctx: &mut UnboundedContext, term: &str) -> Result<String, ProtocolError> {
        let mut env = self.key.captures.clone();
        env.insert(self.key.var.clone(), SmtTerm::bv_term(term));
        Ok(ctx
            .encode_expr(&self.key.prefix, &env, &self.body, true)?
            .code)
    }

    fn uniform_at_init(&self, ir: &ProtocolIr) -> bool {
        !self.uses.complex
            && !self.uses.names.contains(&self.key.var)
            && self.uses.indirect.is_empty()
            && self.uses.maps.iter().all(|map| {
                matches!(ir.var_decl(map).map(|v| &v.ty),
                    Some(VarType::Map { domain, .. }) if domain == &self.key.domain)
                    && ir.init.iter().any(|init| {
                        init.var_name() == map
                            && matches!(
                                init,
                                VarInit::MapConstBool { .. }
                                    | VarInit::MapConstInt { .. }
                                    | VarInit::MapConstEnum { .. }
                            )
                    })
            })
    }

    fn partition(
        &self,
        ctx: &mut UnboundedContext,
        out: &mut Vec<String>,
    ) -> Result<(), ProtocolError> {
        let d = &self.key.domain;
        let size = ctx.domain_max_term(d)?;
        let c = &self.symbol;
        let terms = ctx.ground_terms.get(d).cloned().unwrap_or_default();
        let mut yes = Vec::new();
        let mut no = Vec::new();
        let zero = bv64_lit(0);
        let one = bv64_lit(1);
        for (i, t) in terms.iter().enumerate() {
            let mut guards = vec![ctx.in_domain(t, d)?];
            guards.extend(terms[..i].iter().map(|u| format!("(not (= {t} {u}))")));
            let fresh = smt_and(guards);
            let b = self.at(ctx, t)?;
            yes.push(format!("(ite (and {fresh} {b}) {one} {zero})"));
            no.push(format!("(ite (and {fresh} (not {b})) {one} {zero})"));
        }
        // Constrain C separately: C + false_count alone could wrap at 2^65.
        out.push(format!("(bvule {c} {size})"));
        out.push(format!("(bvuge {c} {})", bv_sum(&yes, &zero)));
        out.push(format!("(bvule (bvadd {c} {}) {size})", bv_sum(&no, &zero)));
        Ok(())
    }

    fn transition(
        &self,
        ctx: &mut UnboundedContext,
        act: &ActionDecl,
        post: &Count,
    ) -> Result<Option<String>, ProtocolError> {
        let mut point = None;
        for update in &act.updates {
            let name = update.var_name();
            if self.uses.names.contains(name) {
                return Ok(None);
            }
            if !self.uses.maps.contains(name) {
                continue;
            }
            if self.uses.complex
                || self.uses.indirect.contains(name)
                || !matches!(
                    update,
                    VarUpdate::MapPoint { .. } | VarUpdate::MapCondPoint { .. }
                )
                || !matches!(ctx.ir.var_decl(name).map(|v| &v.ty),
                    Some(VarType::Map { domain, .. }) if domain == &self.key.domain)
            {
                return Ok(None);
            }
            let Some(index) = ctx.point_indices.get(name) else {
                return Ok(None);
            };
            if point.as_ref().is_some_and(|old| old != index) {
                return Ok(None);
            }
            point = Some(index.clone());
        }
        let before = &self.symbol;
        let after = &post.symbol;
        let Some(k) = point else {
            return Ok(Some(format!("(= {after} {before})")));
        };
        // encode_action already registered this index, including for conditional stores.
        let inside = ctx.in_domain(&k, &self.key.domain)?;
        let pre = self.at(ctx, &k)?;
        let next = post.at(ctx, &k)?;
        let one = bv64_lit(1);
        Ok(Some(format!(
            "(= {after} (ite {inside} (ite (and {next} (not {pre})) (bvadd {before} {one}) \
             (ite (and {pre} (not {next})) (bvsub {before} {one}) {before})) {before}))"
        )))
    }
}

impl UnboundedContext<'_> {
    pub(super) fn register_count(
        &mut self,
        prefix: &str,
        env: &Env,
        var: &str,
        domain: &str,
        body: &Expr,
    ) -> Result<SmtTerm, ProtocolError> {
        let mut uses = Uses::default();
        let mut body = body.clone();
        uses.visit(&mut body, var);
        let key = Key {
            prefix: prefix.into(),
            var: var.into(),
            domain: domain.into(),
            body: serde_json::to_string(&body)?,
            captures: env
                .iter()
                .filter(|(n, _)| n.as_str() != var && uses.names.contains(*n))
                .map(|(n, t)| (n.clone(), t.clone()))
                .collect(),
        };
        if let Some(&id) = self.counts.ids.get(&key) {
            return Ok(SmtTerm::bv_term(self.counts.terms[id].symbol.clone()));
        }
        let id = self.counts.terms.len();
        let symbol = format!("cnt_{prefix}_{id}");
        self.decls
            .push(format!("(declare-const {symbol} (_ BitVec 65))"));
        self.counts.ids.insert(key.clone(), id);
        self.counts.terms.push(Count {
            key,
            symbol: symbol.clone(),
            body,
            uses,
        });
        Ok(SmtTerm::bv_term(symbol))
    }

    /// Finalize after all witnesses and action indices, before the negated conclusion.
    pub(crate) fn count_axioms(
        &mut self,
        init: bool,
        action: Option<&ActionDecl>,
    ) -> Result<Vec<String>, ProtocolError> {
        let mut out = Vec::new();
        let mut i = 0;
        // Instantiating a predicate may register nested counts with captured indices.
        while let Some(count) = self.counts.terms.get(i).cloned() {
            i += 1;
            count.partition(self, &mut out)?;
            if init && count.key.prefix == "s0" && count.uniform_at_init(self.ir) {
                // Every domain contains 1 and encode_init constrains all maps there.
                let b = count.at(self, &bv64_lit(1))?;
                out.push(format!(
                    "(= {} (ite {b} {} {}))",
                    count.symbol,
                    self.domain_max_term(&count.key.domain)?,
                    bv64_lit(0)
                ));
            }
        }
        if let Some(act) = action {
            for i in 0..self.counts.terms.len() {
                let pre = self.counts.terms[i].clone();
                if pre.key.prefix != "s0" {
                    continue;
                }
                let post_key = Key {
                    prefix: "s1".into(),
                    ..pre.key.clone()
                };
                if let Some(&j) = self.counts.ids.get(&post_key) {
                    let post = self.counts.terms[j].clone();
                    if let Some(delta) = pre.transition(self, act, &post)? {
                        out.push(delta);
                    }
                }
            }
        }
        Ok(out)
    }
}
