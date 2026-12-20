//! One dynamic wave, with lanes in increasing physical index order.
//! The caller must establish validity before using a broadcast result.
use sv_ir::WaveIntrinsic;
use sv_smt::{HardwareFpLowering, NodeId, SmtDag, SmtSort};
use SmtSort::{Bool, Bv};

pub struct WaveInstance<'a> {
    pub site: &'a str,
    /// Each bit already excludes helpers, inactive lanes and padding.
    pub active: &'a [NodeId],
}

pub struct Broadcast {
    pub words: Vec<NodeId>,
    /// Nonempty execution, plus uniformity and an active target for ReadAt.
    pub valid: NodeId,
}

fn op(dag: &mut SmtDag, f: &str, a: NodeId, b: NodeId, sort: SmtSort) -> NodeId {
    dag.define(
        "wave",
        sort,
        format!("({f} {} {})", dag.name(a), dag.name(b)),
        vec![a, b],
    )
}

fn reduce(dag: &mut SmtDag, f: &str, xs: &[NodeId], sort: SmtSort) -> NodeId {
    if let [x] = xs {
        return *x;
    }
    let (lo, hi) = xs.split_at(xs.len() / 2);
    let a = reduce(dag, f, lo, sort);
    let b = reduce(dag, f, hi, sort);
    op(dag, f, a, b, sort)
}

/// Ballot bit count is lane-local. The input may be computed independently
/// at each lane, including the two words above the largest supported width.
pub(crate) fn ballot_count(
    dag: &mut SmtDag,
    kind: WaveIntrinsic,
    words: &[NodeId],
    lane: NodeId,
    width: NodeId,
) -> Option<NodeId> {
    use WaveIntrinsic::*;
    if words.len() != 4
        || words
            .iter()
            .chain([&lane, &width])
            .any(|&x| dag.sort_of(x) != Some(Bv(32)))
    {
        return None;
    }
    let (cmp, end) = match kind {
        BallotBitCount => ("bvult", width),
        BallotPrefixBitCount => ("bvult", lane),
        BallotInclusiveBitCount => ("bvule", lane),
        _ => return None,
    };
    let zero = dag.lit_bv(0, 32);
    let bits: Vec<_> = (0..64)
        .map(|i| {
            let j = i % 32;
            let word = words[i / 32];
            let one = dag.define(
                "ballot_bit",
                Bv(32),
                format!(
                    "((_ zero_extend 31) ((_ extract {j} {j}) {}))",
                    dag.name(word)
                ),
                vec![word],
            );
            let index = dag.lit_bv(i as u64, 32);
            let included = op(dag, cmp, index, end, Bool);
            dag.select(included, one, zero, Bv(32))
        })
        .collect();
    Some(reduce(dag, "bvadd", &bits, Bv(32)))
}

#[derive(Clone, Copy)]
struct PartialSum {
    has: NodeId,
    value: NodeId,
}

impl PartialSum {
    fn combine(self, other: Self, dag: &mut SmtDag, fp: &HardwareFpLowering) -> Self {
        let both = op(dag, "and", self.has, other.has, Bool);
        let has = op(dag, "or", self.has, other.has, Bool);
        let sum = fp.fadd(dag, self.value, other.value, 32);
        // Inactive children contribute no operand, including no positive zero.
        let single = dag.select(self.has, self.value, other.value, SmtSort::Fp(32));
        let value = dag.select(both, sum, single, SmtSort::Fp(32));
        Self { has, value }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct FpOrders {
    pub balanced: NodeId,
    pub linear: NodeId,
    pub different: NodeId,
}

impl WaveInstance<'_> {
    pub(crate) fn fp_orders(
        &self,
        dag: &mut SmtDag,
        fp: &HardwareFpLowering,
        values: &[NodeId],
    ) -> Option<FpOrders> {
        if !matches!(values.len(), 32 | 64)
            || values.len() != self.active.len()
            || self.active.iter().any(|&a| dag.sort_of(a) != Some(Bool))
            || values
                .iter()
                .any(|&v| dag.sort_of(v) != Some(SmtSort::Fp(32)))
        {
            return None;
        }
        let mut level: Vec<_> = self
            .active
            .iter()
            .zip(values)
            .map(|(&has, &value)| PartialSum { has, value })
            .collect();
        // Fold the first active lane with the last, then descend through
        // the interior. The endpoints meet only at the root of the balanced
        // order, so even three active lanes have different groupings.
        let mut first = level[0];
        let mut rest = Vec::with_capacity(level.len() - 1);
        for &item in &level[1..] {
            rest.push(PartialSum {
                has: op(dag, "and", first.has, item.has, Bool),
                value: item.value,
            });
            first.value = dag.select(first.has, first.value, item.value, SmtSort::Fp(32));
            first.has = op(dag, "or", first.has, item.has, Bool);
        }
        let linear = rest
            .into_iter()
            .rev()
            .fold(first, |acc, x| acc.combine(x, dag, fp))
            .value;
        while level.len() > 1 {
            level = level
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[left, right]| left.combine(*right, dag, fp))
                .collect();
        }
        let balanced = level[0].value;
        // SMT structural FP equality identifies all NaNs and distinguishes
        // signed zeros. IEEE fp.eq alone has the opposite behavior on both.
        let different = op(dag, "distinct", balanced, linear, Bool);
        (!dag.is_budget_exhausted()).then_some(FpOrders {
            balanced,
            linear,
            different,
        })
    }

    /// A quad starts with four invocations. The caller supplies their
    /// actual reach after branches and discards, including the current lane.
    fn quad(
        &self,
        dag: &mut SmtDag,
        kind: WaveIntrinsic,
        values: &[NodeId],
        indices: &[NodeId],
        me: NodeId,
    ) -> Option<Broadcast> {
        use WaveIntrinsic::*;
        if self.active.len() != 4
            || values.len() != 4
            || dag.sort_of(me) != Some(Bv(32))
            || self.active.iter().any(|&a| dag.sort_of(a) != Some(Bool))
        {
            return None;
        }
        let sort = dag.sort_of(values[0])?;
        if !matches!(sort, Bool | Bv(16 | 32 | 64) | SmtSort::Fp(16 | 32 | 64))
            || values.iter().any(|&v| dag.sort_of(v) != Some(sort))
        {
            return None;
        }
        let select = |dag: &mut SmtDag, lane, items: &[NodeId], ty| {
            (0..3).rev().fold(items[3], |other, q| {
                let id = dag.lit_bv(q as u64, 32);
                let hit = op(dag, "=", lane, id, Bool);
                dag.select(hit, items[q], other, ty)
            })
        };
        let (target, legal) = if kind == QuadReadLaneAt {
            if indices.len() != 4 || indices.iter().any(|&x| dag.sort_of(x) != Some(Bv(32))) {
                return None;
            }
            let idx = select(dag, me, indices, Bv(32));
            let four = dag.lit_bv(4, 32);
            let mut valid = op(dag, "bvult", idx, four, Bool);
            for (&a, &index) in self.active.iter().zip(indices) {
                let same = op(dag, "=", idx, index, Bool);
                let agrees = op(dag, "=>", a, same, Bool);
                valid = op(dag, "and", valid, agrees, Bool);
            }
            (idx, valid)
        } else {
            let mask = match kind {
                QuadReadAcrossX => 1,
                QuadReadAcrossY => 2,
                QuadReadAcrossDiagonal => 3,
                _ => return None,
            };
            let bits = dag.lit_bv(mask, 32);
            (op(dag, "bvxor", me, bits, Bv(32)), dag.lit_bool(true))
        };
        let present = select(dag, target, self.active, Bool);
        let valid = op(dag, "and", legal, present, Bool);
        let value = select(dag, target, values, sort);
        (!dag.is_budget_exhausted()).then_some(Broadcast {
            words: vec![value],
            valid,
        })
    }

    pub fn encode(
        &self,
        dag: &mut SmtDag,
        kind: WaveIntrinsic,
        values: &[NodeId],
        indices: &[NodeId],
    ) -> Option<Broadcast> {
        self.encode_at(dag, kind, values, indices, None)
    }
    pub(crate) fn encode_at(
        &self,
        dag: &mut SmtDag,
        kind: WaveIntrinsic,
        values: &[NodeId],
        indices: &[NodeId],
        me: Option<NodeId>,
    ) -> Option<Broadcast> {
        use WaveIntrinsic::*;
        if kind.is_quad() {
            return self.quad(dag, kind, values, indices, me?);
        }
        let n = self.active.len();
        if !matches!(n, 32 | 64)
            || values.len() != n
            || self.site.is_empty()
            || self.active.iter().any(|&x| dag.sort_of(x) != Some(Bool))
        {
            return None;
        }
        let sort = dag.sort_of(values[0])?;
        if values.iter().any(|&x| dag.sort_of(x) != Some(sort)) {
            return None;
        }
        let mut valid = reduce(dag, "or", self.active, Bool);
        let words = match kind {
            Any | All if sort == Bool => {
                let terms: Vec<_> = self
                    .active
                    .iter()
                    .zip(values)
                    .map(|(&a, &p)| op(dag, if kind == Any { "and" } else { "=>" }, a, p, Bool))
                    .collect();
                vec![reduce(
                    dag,
                    if kind == Any { "or" } else { "and" },
                    &terms,
                    Bool,
                )]
            }
            IsFirst | PrefixCount | PrefixSum => {
                let lane = me?;
                if dag.sort_of(lane) != Some(Bv(32)) {
                    return None;
                }
                // Exclusive prefix over active physical lanes, independent of group indices.
                let earlier: Vec<_> = self
                    .active
                    .iter()
                    .enumerate()
                    .map(|(i, &a)| {
                        let idx = dag.lit_bv(i as u64, 32);
                        let lower = op(dag, "bvult", idx, lane, Bool);
                        op(dag, "and", lower, a, Bool)
                    })
                    .collect();
                if kind == IsFirst {
                    let any = reduce(dag, "or", &earlier, Bool);
                    vec![dag.define(
                        "first_lane",
                        Bool,
                        format!("(not {})", dag.name(any)),
                        vec![any],
                    )]
                } else {
                    let prefix = WaveInstance {
                        site: self.site,
                        active: &earlier,
                    };
                    // Empty prefix contributes zero. Validity refers to the full wave.
                    prefix
                        .encode(
                            dag,
                            if kind == PrefixCount { Count } else { Sum },
                            values,
                            &[],
                        )?
                        .words
                }
            }
            UMin | UMax | SMin | SMax => {
                let Bv(w @ (16 | 32 | 64)) = sort else {
                    return None;
                };
                let sign = 1u64 << (w - 1);
                let (cmp, identity) = match kind {
                    UMin => ("bvult", u64::MAX),
                    UMax => ("bvugt", 0),
                    SMin => ("bvslt", sign - 1),
                    _ => ("bvsgt", sign),
                };
                let mut acc = dag.lit_bv(identity, w);
                for (&a, &v) in self.active.iter().zip(values) {
                    let cmp = op(dag, cmp, v, acc, Bool);
                    let take = op(dag, "and", a, cmp, Bool);
                    acc = dag.select(take, v, acc, sort);
                }
                vec![acc]
            }
            Ballot | Count if sort == Bool => {
                let zero = dag.lit_bv(0, 32);
                let terms: Vec<_> = self
                    .active
                    .iter()
                    .zip(values)
                    .enumerate()
                    .map(|(i, (&a, &p))| {
                        let bit = op(dag, "and", a, p, Bool);
                        let weight = dag.lit_bv(if kind == Count { 1 } else { 1 << (i % 32) }, 32);
                        dag.select(bit, weight, zero, Bv(32))
                    })
                    .collect();
                if kind == Count {
                    vec![reduce(dag, "bvadd", &terms, Bv(32))]
                } else {
                    let mut parts: Vec<_> = terms
                        .chunks(32)
                        .map(|w| reduce(dag, "bvor", w, Bv(32)))
                        .collect();
                    parts.resize(4, zero);
                    parts
                }
            }
            ReadAt | ReadFirst
                if matches!(sort, Bv(16 | 32 | 64) | SmtSort::Fp(16 | 32 | 64) | Bool) =>
            {
                // DAG select retains the original bit provenance for FP, including NaN payload.
                let first = |dag: &mut SmtDag, items: &[NodeId], ty| {
                    self.active
                        .iter()
                        .zip(items)
                        .rev()
                        .fold(items[n - 1], |next, (&a, &v)| dag.select(a, v, next, ty))
                };
                if kind == ReadFirst {
                    vec![first(dag, values, sort)]
                } else {
                    if indices.len() != n || indices.iter().any(|&i| dag.sort_of(i) != Some(Bv(32)))
                    {
                        return None;
                    }
                    let index = first(dag, indices, Bv(32));
                    let mut out = values[0];
                    let mut matches = Vec::with_capacity(n);
                    let mut uniform = Vec::with_capacity(n);
                    for (i, &a) in self.active.iter().enumerate() {
                        let j = dag.lit_bv(i as u64, 32);
                        let hit = op(dag, "=", index, j, Bool);
                        matches.push(op(dag, "and", hit, a, Bool));
                        let equal = op(dag, "=", indices[i], index, Bool);
                        uniform.push(op(dag, "=>", a, equal, Bool));
                        out = dag.select(hit, values[i], out, sort);
                    }
                    let present = reduce(dag, "or", &matches, Bool);
                    let same = reduce(dag, "and", &uniform, Bool);
                    valid = op(dag, "and", present, same, Bool);
                    vec![out]
                }
            }
            And | Or | Xor | Sum => {
                let Bv(w @ (16 | 32 | 64)) = sort else {
                    return None;
                };
                let (f, id) = match kind {
                    Sum => ("bvadd", 0),
                    And => ("bvand", u64::MAX >> (64 - w)),
                    Or => ("bvor", 0),
                    _ => ("bvxor", 0),
                };
                let neutral = dag.lit_bv(id, w);
                let terms: Vec<_> = self
                    .active
                    .iter()
                    .zip(values)
                    .map(|(&a, &v)| dag.select(a, v, neutral, sort))
                    .collect();
                vec![reduce(dag, f, &terms, sort)]
            }
            _ => return None,
        };
        (!dag.is_budget_exhausted()).then_some(Broadcast { words, valid })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sv_ir::{FpModeKind, FpModel};
    use sv_smt::{SmtQuerySpec, SolverChoice, SolverConfig, SolverDispatcher, SolverStatus};

    #[test]
    fn sparse_reductions_preserve_sign_nan_and_denormal_mode() {
        let solver = SolverDispatcher::discover(SolverConfig {
            choice: SolverChoice::Z3,
            ..Default::default()
        });
        let tiny = f32::from_bits(1);
        for (inputs, ftz, balanced, linear, diff) in [
            ([1.0e20, -1.0e20, 1.0], false, 1.0, 0.0, true),
            ([-0.0, -0.0, -0.0], false, -0.0, -0.0, false),
            ([f32::NAN, 1.0, 2.0], false, f32::NAN, f32::NAN, false),
            (
                [f32::MAX, f32::MAX, -f32::MAX],
                false,
                f32::INFINITY,
                f32::MAX,
                true,
            ),
            (
                [f32::MAX, f32::MAX, f32::NEG_INFINITY],
                false,
                f32::NAN,
                f32::NEG_INFINITY,
                true,
            ),
            (
                [tiny, tiny, tiny],
                false,
                f32::from_bits(3),
                f32::from_bits(3),
                false,
            ),
            ([tiny, tiny, tiny], true, 0.0, 0.0, false),
        ] {
            let fp = HardwareFpLowering::new(FpModel {
                mode: if ftz {
                    FpModeKind::GpuFtzDaz
                } else {
                    FpModeKind::StrictIeee
                },
                ..Default::default()
            });
            let mut dag = SmtDag::new();
            let mut mask = [dag.lit_bool(false); 32];
            let mut values = [dag.lit_fp_bits(u64::from(f32::NAN.to_bits()), 32); 32];
            for (i, x) in [1, 4, 31].into_iter().zip(inputs) {
                mask[i] = dag.lit_bool(true);
                values[i] = dag.lit_fp_bits(u64::from(x.to_bits()), 32);
            }
            let wave = WaveInstance {
                site: "test",
                active: &mask,
            };
            let orders = wave.fp_orders(&mut dag, &fp, &values).unwrap();
            let a = dag.lit_fp_bits(u64::from(balanced.to_bits()), 32);
            let b = dag.lit_fp_bits(u64::from(linear.to_bits()), 32);
            let mut slice = dag.collect_slice(&[orders.different, a, b]);
            assert!(slice.opaque_refs.is_empty());
            slice.assertions.push(sv_ir::smt_expr::or([
                format!("(distinct {} {})", dag.name(orders.balanced), dag.name(a)),
                format!("(distinct {} {})", dag.name(orders.linear), dag.name(b)),
                format!("(distinct {} {diff})", dag.name(orders.different)),
            ]));
            let query = SmtQuerySpec::new(
                "orders",
                "pass3",
                "pass3.wave.fp_associativity",
                "test",
                slice.declarations,
                slice.assertions,
            );
            assert!(sv_ir::smt_expr::binary_connectives(&query.core_script()));
            assert_eq!(
                solver.solve(&query).unwrap().status,
                SolverStatus::Unsat,
                "{inputs:?} ftz={ftz}"
            );
        }
    }

    #[test]
    fn reduction_node_budget_is_a_coverage_boundary() {
        let mut dag = SmtDag::with_max_nodes(64);
        let values: Vec<_> = (0..32).map(|i| dag.lit_fp_bits(i, 32)).collect();
        let mask = [dag.lit_bool(true); 32];
        let wave = WaveInstance {
            site: "test",
            active: &mask,
        };
        assert!(wave
            .fp_orders(
                &mut dag,
                &HardwareFpLowering::new(Default::default()),
                &values
            )
            .is_none());
        assert!(dag.is_budget_exhausted());
        assert!(dag.len() <= dag.max_nodes());
    }
}
