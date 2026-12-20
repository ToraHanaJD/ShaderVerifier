//! Pass 1 checks both set differences between a finite rule space and its inventory.
use crate::PassError;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::{
    smt_expr::{balanced_and, balanced_or},
    VariantExpr, VariantSpaceContract,
};
use sv_smt::*;

pub const VARIANT_MAPPING: &str = "pass1.variants.manifest_mapping";
pub const VARIANT_VACUITY: &str = "pass1.variants.vacuity";
pub const VARIANT_COVERAGE: &str = "pass1.variants.reachability_coverage";
pub const VARIANT_DEAD: &str = "pass1.variants.dead_variants";

type Assignment = BTreeMap<String, String>;
type Inventory = BTreeSet<Vec<u32>>;

#[derive(Clone, Debug, Default, Serialize)]
pub struct PackagedVariantItem {
    pub source_id: String,
    pub values: Assignment,
    /// Adapter ambiguity is sticky even if it also supplied every axis.
    pub mapping_error: Option<String>,
}

#[derive(Clone, Debug)]
pub struct VariantCheckOptions {
    pub max_missing: usize,
    pub max_dead: usize,
    pub fail_on_dead_variants: bool,
}

impl Default for VariantCheckOptions {
    fn default() -> Self {
        Self {
            max_missing: 16,
            max_dead: 16,
            fail_on_dead_variants: false,
        }
    }
}

#[derive(Debug, Default)]
pub struct VariantCheckOutput {
    pub obligations: Vec<ObligationReceipt>,
    pub summary: VariantSummary,
}

#[derive(Debug, Default, Serialize)]
pub struct VariantSummary {
    pub reachable_axes: usize,
    pub packaged_entries: usize,
    pub unique_valid_packaged: usize,
    pub unmapped_entries: Vec<PackagedVariantItem>,
    pub out_of_domain_entries: Vec<PackagedVariantItem>,
    pub missing_variants: Vec<Assignment>,
    pub missing_truncated: bool,
    pub dead_variants: Vec<Assignment>,
    pub dead_truncated: bool,
    pub coverage_complete: bool,
    pub fail_on_dead_variants: bool,
    pub dead_query_sha256: Option<String>,
}

struct Axis<'a> {
    index: usize,
    width: u32,
    indices: BTreeMap<&'a str, u32>,
}

impl Axis<'_> {
    fn eq(&self, value: u32) -> String {
        format!("(= ax_{} (_ bv{value} {}))", self.index, self.width)
    }

    fn bound(&self) -> String {
        let n = self.indices.len();
        if n == 1 {
            self.eq(0)
        } else if (n as u128) < (1u128 << self.width) {
            format!("(bvult ax_{} (_ bv{n} {}))", self.index, self.width)
        } else {
            "true".into()
        }
    }
}

struct Encoding<'a> {
    space: &'a VariantSpaceContract,
    axes: BTreeMap<&'a str, Axis<'a>>,
    declarations: Vec<String>,
    bounds: String,
    rules: String,
}

impl<'a> Encoding<'a> {
    fn new(space: &'a VariantSpaceContract) -> Result<Self, PassError> {
        space.validate()?;
        let mut axes = BTreeMap::new();
        let mut declarations = vec![];
        let mut bounds = vec![];
        for (index, axis) in space.axes.iter().enumerate() {
            let n = axis.values.len();
            let width = (usize::BITS - (n - 1).leading_zeros()).max(1);
            let indices = axis
                .values
                .iter()
                .enumerate()
                .map(|(i, v)| (v.as_str(), i as u32))
                .collect();
            let encoded = Axis {
                index,
                width,
                indices,
            };
            bounds.push(encoded.bound());
            declarations.push(format!("(declare-const ax_{index} (_ BitVec {width}))"));
            axes.insert(axis.name.as_str(), encoded);
        }
        let mut enc = Self {
            space,
            axes,
            declarations,
            bounds: balanced_and(&bounds),
            rules: String::new(),
        };
        enc.rules = balanced_and(
            &space
                .rules
                .iter()
                .map(|r| enc.expr(&r.expr))
                .collect::<Vec<_>>(),
        );
        Ok(enc)
    }

    // Validation binds every reference to an axis and an ordinal. User text
    // never becomes part of a solver identifier or expression.
    fn expr(&self, expr: &VariantExpr) -> String {
        let eq = |axis: &str, value: &str| {
            let a = &self.axes[axis];
            a.eq(a.indices[value])
        };
        let children =
            |items: &[VariantExpr]| items.iter().map(|x| self.expr(x)).collect::<Vec<_>>();
        match expr {
            VariantExpr::Eq { axis, value } => eq(axis, value),
            VariantExpr::Ne { axis, value } => format!("(not {})", eq(axis, value)),
            VariantExpr::In { axis, values } => {
                balanced_or(&values.iter().map(|v| eq(axis, v)).collect::<Vec<_>>())
            }
            VariantExpr::Not { expr } => format!("(not {})", self.expr(expr)),
            VariantExpr::And { items } => balanced_and(&children(items)),
            VariantExpr::Or { items } => balanced_or(&children(items)),
            VariantExpr::Implies {
                premise,
                conclusion,
            } => format!("(=> {} {})", self.expr(premise), self.expr(conclusion)),
            VariantExpr::BoolLit { value } => value.to_string(),
        }
    }

    fn audit(&self, items: &[PackagedVariantItem], summary: &mut VariantSummary) -> Inventory {
        let mut valid = Inventory::new();
        summary.reachable_axes = self.axes.len();
        summary.packaged_entries = items.len();
        for item in items {
            let mut indices = vec![];
            let mut errors: Vec<_> = item.mapping_error.iter().cloned().collect();
            for key in item
                .values
                .keys()
                .filter(|k| !self.axes.contains_key(k.as_str()))
            {
                errors.push(format!("undeclared axis {key}"));
            }
            let mut outside = vec![];
            for axis in &self.space.axes {
                match item.values.get(&axis.name) {
                    None => errors.push(format!("missing axis {}", axis.name)),
                    Some(value) if value.trim().is_empty() => {
                        errors.push(format!("empty axis {}", axis.name))
                    }
                    Some(value) => {
                        match self.axes[axis.name.as_str()].indices.get(value.as_str()) {
                            Some(i) => indices.push(*i),
                            None => outside.push(format!("{}={value}", axis.name)),
                        }
                    }
                }
            }
            if !errors.is_empty() {
                summary.unmapped_entries.push(PackagedVariantItem {
                    mapping_error: Some(errors.join(", ")),
                    ..item.clone()
                });
            }
            if !outside.is_empty() {
                summary.out_of_domain_entries.push(PackagedVariantItem {
                    mapping_error: Some(format!("out of domain {}", outside.join(", "))),
                    ..item.clone()
                });
            } else if errors.is_empty() {
                valid.insert(indices);
            }
        }
        summary.unique_valid_packaged = valid.len();
        valid
    }

    fn assignment(&self, row: &[u32]) -> String {
        balanced_and(
            &self
                .space
                .axes
                .iter()
                .zip(row)
                .map(|(a, i)| self.axes[a.name.as_str()].eq(*i))
                .collect::<Vec<_>>(),
        )
    }

    fn manifest(&self, packaged: &Inventory) -> String {
        balanced_or(
            &packaged
                .iter()
                .map(|row| self.assignment(row))
                .collect::<Vec<_>>(),
        )
    }

    fn query(&self, id: &str, unit: &str, expr: String) -> SmtQuerySpec {
        SmtQuerySpec::new(
            id,
            "pass1",
            id,
            unit,
            self.declarations.clone(),
            vec![balanced_and(&[self.bounds.clone(), expr])],
        )
    }

    fn decode(&self, model: &BTreeMap<String, SmtModelValue>) -> Option<(Vec<u32>, Assignment)> {
        let mut indices = Vec::new();
        let mut values = Assignment::new();
        for (i, axis) in self.space.axes.iter().enumerate() {
            let SmtModelValue::Bv { value, width, .. } = model.get(&format!("ax_{i}"))? else {
                return None;
            };
            if u32::from(*width) != self.axes[axis.name.as_str()].width {
                return None;
            }
            let index = u32::try_from(*value).ok()?;
            values.insert(axis.name.clone(), axis.values.get(index as usize)?.clone());
            indices.push(index);
        }
        Some((indices, values))
    }
}

// Check each reported witness independently against the original rule AST.
fn holds(expr: &VariantExpr, row: &Assignment) -> bool {
    let eval = |item| holds(item, row);
    match expr {
        VariantExpr::Eq { axis, value } => row[axis] == *value,
        VariantExpr::Ne { axis, value } => row[axis] != *value,
        VariantExpr::In { axis, values } => values.contains(&row[axis]),
        VariantExpr::Not { expr } => !eval(expr),
        VariantExpr::And { items } => items.iter().all(eval),
        VariantExpr::Or { items } => items.iter().any(eval),
        VariantExpr::Implies {
            premise,
            conclusion,
        } => !eval(premise) || eval(conclusion),
        VariantExpr::BoolLit { value } => *value,
    }
}

#[derive(Clone, Copy)]
enum Difference {
    Missing,
    Dead,
}

struct Search<'a> {
    enc: &'a Encoding<'a>,
    inventory: &'a Inventory,
    manifest: String,
    unit: &'a str,
    dispatcher: &'a SolverDispatcher,
    baseline: VacuityChecked<Sat>,
}

enum SearchResult {
    Clear(SolverVerified),
    Unresolved(ObligationReceipt),
    Witnesses {
        first: NonProvenOutcome,
        rows: Vec<Assignment>,
        truncated: bool,
    },
}

impl Search<'_> {
    fn run(&self, kind: Difference, limit: usize) -> Result<SearchResult, PassError> {
        let (id, must_hold, must_fail) = match kind {
            Difference::Missing => (VARIANT_COVERAGE, &self.enc.rules, &self.manifest),
            Difference::Dead => (VARIANT_DEAD, &self.manifest, &self.enc.rules),
        };
        let mut query = self.enc.query(
            id,
            self.unit,
            balanced_and(&[must_hold.clone(), format!("(not {must_fail})")]),
        );
        let token = UncheckedObligation::new("pass1", id, self.unit)
            .audit_empty_opaque([])
            .inherit_verified_vacuity(&self.baseline, false)?;
        // Only the original, unblocked query can certify the set difference empty.
        let first = match token.verify_with_solver(&query, self.dispatcher) {
            Ok(proof) => return Ok(SearchResult::Clear(proof)),
            Err(Ok(f @ NonProvenOutcome::Violation { .. })) => f,
            Err(Ok(f)) => return Ok(SearchResult::Unresolved(f.into_receipt(None, vec![], None))),
            Err(Err(e)) => return Err(e.into()),
        };

        let mut rows = Vec::new();
        let mut seen = Inventory::new();
        let mut current = first.outcome().clone();
        let truncated = loop {
            if current.status != SolverStatus::Sat {
                break current.status != SolverStatus::Unsat;
            }
            // One lookahead distinguishes an exact limit from partial enumeration.
            if rows.len() == limit.clamp(1, 64) {
                break true;
            }
            let dead = matches!(kind, Difference::Dead);
            let decoded = self.enc.decode(&current.model).filter(|(row, values)| {
                self.inventory.contains(row) == dead
                    && self.enc.space.rules.iter().all(|r| holds(&r.expr, values)) != dead
                    && seen.insert(row.clone())
            });
            let Some((row, values)) = decoded else {
                if !rows.is_empty() {
                    break true;
                }
                let failure = NonProvenOutcome::Unknown {
                    pass_id: "pass1".into(),
                    check_id: id.into(),
                    outcome: current,
                };
                return Ok(SearchResult::Unresolved(failure.into_receipt(None, vec![],
                    Some("SAT model is incomplete or inconsistent with the variant space and inventory".into()))));
            };
            rows.push(values);
            query
                .assertions
                .push(format!("(not {})", self.enc.assignment(&row)));
            query.query_id = format!("{id}_block_{}", rows.len());
            current = self.dispatcher.solve(&query)?;
        };
        rows.sort();
        Ok(SearchResult::Witnesses {
            first,
            rows,
            truncated,
        })
    }
}

fn static_issue(id: &str, detail: String) -> ObligationEvidence {
    ObligationEvidence {
        pass_id: "pass1".into(),
        check_id: id.into(),
        solver: "manifest_audit".into(),
        solver_version: env!("CARGO_PKG_VERSION").into(),
        execution_mode: "static_check".into(),
        logic: "N/A".into(),
        query_sha256: None,
        elapsed_ms: 0,
        counterexample: None,
        provenance: vec![],
        detail: Some(detail),
    }
}

impl VariantSummary {
    fn dead_counterexample(&self) -> BTreeMap<String, Value> {
        BTreeMap::from([
            ("dead_variants".into(), json!(self.dead_variants)),
            ("out_of_domain".into(), json!(self.out_of_domain_entries)),
            ("truncated".into(), json!(self.dead_truncated)),
        ])
    }
    fn dead_detail(&self) -> String {
        format!(
            "{} unreachable assignments reported, {} out-of-domain entries, truncated={}",
            self.dead_variants.len(),
            self.out_of_domain_entries.len(),
            self.dead_truncated
        )
    }
}

pub fn run_variant_reachability_checks(
    space: &VariantSpaceContract,
    items: &[PackagedVariantItem],
    opts: &VariantCheckOptions,
    unit_id: &str,
    dispatcher: &SolverDispatcher,
) -> Result<VariantCheckOutput, PassError> {
    let enc = Encoding::new(space)?;
    let mut output = VariantCheckOutput::default();
    let VariantCheckOutput {
        obligations,
        summary,
    } = &mut output;
    summary.fail_on_dead_variants = opts.fail_on_dead_variants;
    let inventory = enc.audit(items, summary);
    let input = VacuityCheckInput {
        unit_id: unit_id.into(),
        variant_id: space.space_id.clone(),
        contract: None,
        premise_sat_query: enc.query(VARIANT_VACUITY, unit_id, enc.rules.clone()),
        host_verified: space.host_verified,
        has_conditional_assumptions: false,
    };
    let gate = UncheckedObligation::new("pass1", VARIANT_VACUITY, unit_id)
        .audit_empty_opaque([])
        .verify_vacuity(&input, dispatcher);
    if !summary.unmapped_entries.is_empty() {
        let sample: Vec<_> = summary.unmapped_entries.iter().take(3).collect();
        let detail = format!(
            "{} unmapped entries, sample {}",
            summary.unmapped_entries.len(),
            json!(sample)
        );
        obligations.push(match &gate {
            Ok(baseline) => baseline.unresolved(VARIANT_MAPPING, detail),
            Err(_) => static_issue(VARIANT_MAPPING, detail).unknown(),
        });
    }
    let baseline = match gate {
        Ok(token) => token,
        Err(Ok(f)) => {
            obligations.push(f.into_domain_receipt());
            return Ok(output);
        }
        Err(Err(e)) => return Err(e.into()),
    };

    // An ambiguous inventory can establish neither coverage nor absence of dead rows.
    if summary.unmapped_entries.is_empty() {
        let search = Search {
            enc: &enc,
            inventory: &inventory,
            manifest: enc.manifest(&inventory),
            unit: unit_id,
            dispatcher,
            baseline,
        };
        obligations.push(match search.run(Difference::Missing, opts.max_missing)? {
            SearchResult::Clear(proof) => {
                summary.coverage_complete = true;
                proof
                    .bind_provenance(
                        vec![],
                        Some("Every reachable assignment is packaged".into()),
                    )
                    .finalize()
                    .into_receipt()
            }
            SearchResult::Unresolved(receipt) => receipt,
            SearchResult::Witnesses {
                first,
                rows,
                truncated,
            } => {
                summary.missing_variants = rows;
                summary.missing_truncated = truncated;
                let n = summary.missing_variants.len();
                let cx = BTreeMap::from([
                    ("missing_variants".into(), json!(summary.missing_variants)),
                    ("missing_count_reported".into(), json!(n)),
                    ("truncated".into(), json!(truncated)),
                ]);
                first.into_receipt(
                    Some(cx),
                    vec![],
                    Some(format!(
                        "{n} missing reachable assignments reported, truncated={truncated}"
                    )),
                )
            }
        });
        match search.run(Difference::Dead, opts.max_dead)? {
            SearchResult::Clear(proof) if summary.out_of_domain_entries.is_empty() => {
                let receipt = proof
                    .bind_provenance(vec![], Some("0 dead/unreachable packaged variants".into()))
                    .finalize()
                    .into_receipt();
                summary.dead_query_sha256 = receipt.query_sha256.clone();
                obligations.push(receipt);
            }
            SearchResult::Clear(_) => {} // UNSAT only covered the in-domain subset.
            SearchResult::Unresolved(receipt) => obligations.push(receipt),
            SearchResult::Witnesses {
                first,
                rows,
                truncated,
            } => {
                summary.dead_query_sha256 = Some(first.outcome().query_sha256.clone());
                summary.dead_variants = rows;
                summary.dead_truncated = truncated;
                if opts.fail_on_dead_variants {
                    obligations.push(first.into_receipt(
                        Some(summary.dead_counterexample()),
                        vec![],
                        Some(summary.dead_detail()),
                    ));
                }
            }
        }
    }

    // The finite SMT domain cannot represent an out-of-domain assignment.
    // Use direct manifest evidence when it is the only confirmed dead witness.
    if opts.fail_on_dead_variants
        && summary.dead_variants.is_empty()
        && !summary.out_of_domain_entries.is_empty()
    {
        let mut issue = static_issue(VARIANT_DEAD, summary.dead_detail());
        issue.counterexample = Some(summary.dead_counterexample());
        obligations.push(issue.violation());
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sv_ir::VariantAxis;

    fn space(sizes: &[usize]) -> VariantSpaceContract {
        VariantSpaceContract {
            schema_version: "variant_space.v1".into(),
            space_id: "sample".into(),
            host_verified: false,
            axes: sizes
                .iter()
                .enumerate()
                .map(|(i, n)| VariantAxis {
                    name: format!("v{i}"),
                    values: (0..*n).map(|v| v.to_string()).collect(),
                })
                .collect(),
            rules: vec![],
            manifest_mapping: Default::default(),
        }
    }

    #[test]
    fn exact_domains_and_strict_model_decoding() {
        let s = space(&[1, 2, 3, 4, 5]);
        let enc = Encoding::new(&s).unwrap();
        let expected = [
            "(= ax_0 (_ bv0 1))",
            "true",
            "(bvult ax_2 (_ bv3 2))",
            "true",
            "(bvult ax_4 (_ bv5 3))",
        ];
        assert_eq!(
            enc.axes.values().map(Axis::bound).collect::<Vec<_>>(),
            expected
        );
        let mut model: BTreeMap<_, _> = ["#b0", "#b1", "#b10", "#b11", "#b100"]
            .iter()
            .enumerate()
            .map(|(i, v)| (format!("ax_{i}"), parse_smt_term(v)))
            .collect();
        assert_eq!(enc.decode(&model).unwrap().0, [0, 1, 2, 3, 4]);
        for invalid in ["#b11", "#b0", "false", "unparsed"] {
            model.insert("ax_2".into(), parse_smt_term(invalid));
            assert!(enc.decode(&model).is_none());
        }
        model.remove("ax_2");
        assert!(enc.decode(&model).is_none());
    }

    #[test]
    fn audit_deduplicates_only_complete_unambiguous_assignments() {
        let s = space(&[2, 2]);
        let enc = Encoding::new(&s).unwrap();
        let item = PackagedVariantItem {
            source_id: "pack".into(),
            values: BTreeMap::from([("v0".into(), "1".into()), ("v1".into(), "0".into())]),
            mapping_error: None,
        };
        let mut conflict = item.clone();
        conflict.mapping_error = Some("conflict".into());
        let mut unknown = item.clone();
        unknown.values.insert("extra".into(), "x".into());
        let mut outside = item.clone();
        outside.values.insert("v0".into(), "2".into());
        let mut mixed = outside.clone();
        mixed.values.remove("v1");
        let mut summary = VariantSummary::default();
        let set = enc.audit(
            &[
                item.clone(),
                item,
                conflict,
                unknown,
                outside,
                mixed,
                Default::default(),
            ],
            &mut summary,
        );
        assert_eq!(set, BTreeSet::from([vec![1, 0]]));
        assert_eq!(summary.unmapped_entries.len(), 4);
        assert_eq!(summary.out_of_domain_entries.len(), 2);
        assert_eq!(enc.manifest(&Inventory::new()), "false");
    }

    #[test]
    fn large_manifest_is_logarithmic_and_portable() {
        let s = space(&[32, 32]);
        let enc = Encoding::new(&s).unwrap();
        let inventory = (0..1024).map(|i| vec![i / 32, i % 32]).collect();
        let term = enc.manifest(&inventory);
        assert_eq!(term.matches("(or ").count(), 1023);
        assert_eq!(term.matches("(and ").count(), 1024);
        let (mut depth, mut peak) = (0, 0);
        for c in term.chars() {
            depth += i32::from(c == '(') - i32::from(c == ')');
            peak = peak.max(depth);
        }
        assert_eq!((depth, peak), (0, 13));
        let q = enc.query(VARIANT_COVERAGE, "sample", term);
        assert_eq!(q.logic, "QF_BV");
        assert!(validate_portable_smt2(&q.to_portable_smt2().unwrap()).is_empty());
    }
}
