//! Certificates for post-tested natural loops. A successful result bounds
//! *all* latch visits, including the visit taking the exit edge. The search
//! cap only rejects candidates. It is never used as a fallback trip count.
use super::*;
const LIMIT: usize = 256;

fn literal(v: &ValueRef) -> Option<u32> {
    match v {
        ValueRef::ConstInt {
            value, width: 32, ..
        } => Some(*value as u32),
        _ => None,
    }
}

fn definition<'a>(func: &'a IrFunction, value: &ValueRef) -> Option<&'a IrInst> {
    let ValueRef::Ssa { id } = value else {
        return None;
    };
    func.blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .find(|i| i.result.as_ref() == Some(id))
}

// DXC sometimes recomputes the same AND in the preheader. Require identical
// SSA operands, with a single incoming edge from the nonzero arm of the test.
fn nonzero_on_entry(func: &IrFunction, pre: &str, bound: &ValueRef) -> bool {
    if func.blocks.first().is_none_or(|b| b.id == pre) {
        return false;
    }
    let mut incoming = func
        .blocks
        .iter()
        .filter(|b| b.terminator.targets().contains(&pre));
    let Some(test) = incoming.next() else {
        return false;
    };
    if incoming.next().is_some() {
        return false;
    }
    let IrTerminator::CondBranch {
        cond,
        true_target,
        false_target,
    } = &test.terminator
    else {
        return false;
    };
    if true_target == false_target {
        return false;
    }
    let Some(IrInst {
        op: IrOp::ICmp { pred, lhs, rhs },
        ..
    }) = definition(func, cond)
    else {
        return false;
    };
    let nonzero = (*pred == CmpPred::Eq && false_target == pre)
        || (*pred == CmpPred::Ne && true_target == pre);
    nonzero
        && literal(rhs) == Some(0)
        && (lhs == bound
            || matches!((definition(func,lhs),definition(func,bound)),
            (Some(a),Some(b)) if a.op==b.op && matches!(&a.op,IrOp::BitAnd{lhs:ValueRef::Ssa{..},..} | IrOp::LShr{lhs:ValueRef::Ssa{..},..})))
}

// A per-visit upper bound. Hoisting requires a separate invariance check.
// A shift by the width
// would be poison in LLVM, even though SMT-LIB gives it a value.
fn packed_max(func: &IrFunction, v: &ValueRef, depth: u8) -> Option<u32> {
    let inst = definition(func, v)?;
    if depth == 0 || !matches!(inst.ty, Some(IrType::Int { width: 32, .. })) {
        return None;
    }
    match &inst.op {
        IrOp::LShr {
            lhs: ValueRef::Ssa { .. },
            rhs,
        } => u32::MAX.checked_shr(literal(rhs)?),
        IrOp::BitAnd { lhs, rhs } => {
            let (input, mask) = if let Some(m) = literal(rhs) {
                (lhs, m)
            } else {
                (rhs, literal(lhs)?)
            };
            if !matches!(input, ValueRef::Ssa { .. }) {
                return None;
            }
            Some(mask.min(packed_max(func, input, depth - 1).unwrap_or(u32::MAX)))
        }
        _ => None,
    }
}

// DXC can split the taken edge so that loads for the next iteration
// execute only after the exit test. Require a unique predecessor of the
// backedge and a mandatory test. Never infer trips from an arbitrary branch.
pub(crate) fn loop_test<'a>(
    func: &'a IrFunction,
    header: &'a IrBlock,
    latch: &'a IrBlock,
) -> Option<(&'a IrBlock, &'a str)> {
    match &latch.terminator {
        // Short-circuit lowering may split the latch into the mandatory
        // comparison followed by the optional vote.
        IrTerminator::CondBranch { cond, .. }
            if latch.id != header.id
                && matches!(
                    &definition(func, cond)?.op,
                    IrOp::WaveOp {
                        intrinsic: Some(WaveIntrinsic::Any | WaveIntrinsic::All),
                        ..
                    }
                )
                && header.terminator.targets().contains(&latch.id.as_str())
                && func.blocks.iter().all(|b| {
                    b.id == header.id || !b.terminator.targets().contains(&latch.id.as_str())
                }) =>
        {
            Some((header, &latch.id))
        }
        IrTerminator::CondBranch { .. } => Some((latch, &header.id)),
        IrTerminator::Branch { target } if *target == header.id && latch.id != header.id => {
            let mut pred = func
                .blocks
                .iter()
                .filter(|b| b.terminator.targets().contains(&latch.id.as_str()));
            let test = pred.next()?;
            if pred.next().is_some() {
                return None;
            }
            Some((test, &latch.id))
        }
        _ => None,
    }
}

fn bounded_recurrence(
    func: &IrFunction,
    header: &IrBlock,
    latch: &IrBlock,
    merge: &str,
) -> Option<usize> {
    let (test, back) = loop_test(func, header, latch)?;
    let IrTerminator::CondBranch {
        cond,
        true_target,
        false_target,
    } = &test.terminator
    else {
        return None;
    };
    let repeat = true_target == back && false_target == merge;
    if !repeat && !(false_target == back && true_target == merge) {
        return None;
    }
    let (pred, next, bound) = match &definition(func, cond)?.op {
        IrOp::ICmp { pred, lhs, rhs } => (*pred, lhs, rhs),
        IrOp::FCmp {
            pred: CmpPred::OLt,
            lhs,
            rhs,
        } if repeat => {
            let cast = definition(func, lhs)?;
            let IrOp::SiToFp { src } = &cast.op else {
                return None;
            };
            if !matches!(cast.ty, Some(IrType::Float { width: 32 })) {
                return None;
            }
            (CmpPred::OLt, src, rhs)
        }
        _ => return None,
    };
    let step = definition(func, next)?;
    if !matches!(step.ty, Some(IrType::Int { width: 32, .. })) {
        return None;
    }
    // x &= x-1 removes exactly one set bit for x!=0, and maps 0 to 0.
    if let IrOp::BitAnd { lhs, rhs } = &step.op {
        if !matches!((pred, repeat), (CmpPred::Ne, true) | (CmpPred::Eq, false))
            || literal(bound) != Some(0)
        {
            return None;
        }
        for (x, dec) in [(lhs, rhs), (rhs, lhs)] {
            if !header.phis.iter().any(|p| {
                ValueRef::ssa(&p.result) == *x
                    && matches!(p.ty, IrType::Int { width: 32, .. })
                    && p.incomings
                        .iter()
                        .any(|i| i.block == latch.id && i.value == *next)
            }) {
                continue;
            }
            if matches!(definition(func,dec).map(|i| &i.op),
                Some(IrOp::IAdd{lhs,rhs}) if lhs==x && literal(rhs)==Some(u32::MAX))
                || matches!(definition(func,dec).map(|i| &i.op),
                Some(IrOp::ISub{lhs,rhs}) if lhs==x && literal(rhs)==Some(1))
            {
                return Some(32);
            }
        }
        return None;
    }
    let (base, stride) = match &step.op {
        IrOp::IAdd { lhs, rhs } => (lhs, literal(rhs)?),
        IrOp::ISub { lhs, rhs } => (lhs, literal(rhs)?.wrapping_neg()),
        _ => return None,
    };
    let phi = header.phis.iter().find(|p| {
        ValueRef::ssa(&p.result) == *base
            && matches!(p.ty, IrType::Int { width: 32, .. })
            && p.incomings.len() == 2
            && p.incomings
                .iter()
                .any(|i| i.block == latch.id && i.value == *next)
    })?;
    let init = phi.incomings.iter().find(|i| i.block != latch.id)?;
    let mut x = literal(&init.value)?;
    // Unsigned increasing loops require a no-wrap proof, even when
    // concrete execution would happen to exit after wrapping.
    if matches!((pred, repeat), (CmpPred::ULt, true) | (CmpPred::UGe, false)) {
        return None;
    }
    if let Some(y) = literal(bound) {
        // Evaluate the actual BV32 recurrence, including wrap, to its first exit.
        for n in 1..=LIMIT {
            // A signed endpoint cannot justify crossing a signed wrap.
            // Retain the exact modular search for unsigned equality loops.
            x = match pred {
                CmpPred::SLt | CmpPred::SGt | CmpPred::SLe | CmpPred::SGe => {
                    (x as i32).checked_add(stride as i32)? as u32
                }
                CmpPred::UGt | CmpPred::ULe if (stride as i32) < 0 => {
                    x.checked_sub(stride.wrapping_neg())?
                }
                _ => x.wrapping_add(stride),
            };
            let test = match pred {
                CmpPred::Eq => x == y,
                CmpPred::Ne => x != y,
                CmpPred::ULt => x < y,
                CmpPred::ULe => x <= y,
                CmpPred::UGt => x > y,
                CmpPred::UGe => x >= y,
                CmpPred::SLt => (x as i32) < (y as i32),
                CmpPred::SGt => (x as i32) > (y as i32),
                _ => return None,
            };
            if test != repeat {
                return Some(n);
            }
        }
        return None;
    }
    if x != 0 || stride != 1 {
        return None;
    }
    // Invariant at visit k: phi=k-1 and next=k, 1<=k<=256. Every
    // conversion in this interval is exact even under relaxed FP rounding.
    if let ValueRef::ConstFloat { bits, width: 32 } = bound {
        if pred != CmpPred::OLt {
            return None;
        }
        return (1..=LIMIT).find(|n| *n as f32 >= f32::from_bits(*bits as u32));
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum InductionOrder {
    UnsignedUp,
    SignedUp,
    UnsignedDown,
    SignedDown,
}

impl InductionOrder {
    pub fn down(self) -> bool {
        matches!(self, Self::UnsignedDown | Self::SignedDown)
    }
    pub fn signed(self) -> bool {
        matches!(self, Self::SignedUp | Self::SignedDown)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Induction<'a> {
    pub order: InductionOrder,
    /// Convert an inclusive endpoint into a strict comparison.
    pub limit_adjust: i8,
    pub counter: &'a str,
    pub init: &'a ValueRef,
    pub bound: &'a ValueRef,
    /// None denotes the uniform wave width, either 32 or 64.
    pub stride: Option<u32>,
    pub counter_max: u32,
    pub zeros: u32,
    pub max: usize,
}
impl Induction<'_> {
    pub fn unit(&self) -> bool {
        self.order == InductionOrder::UnsignedUp
            && literal(self.init) == Some(0)
            && self.stride == Some(1)
    }
}

pub(crate) struct Finite<'a> {
    pub max: usize,
    pub counted: Option<Induction<'a>>,
    pub early_break: bool,
    pub nested: bool,
}

pub(crate) fn certificate<'a>(
    ir: &CoreSsaIr,
    func: &'a IrFunction,
    header: &'a IrBlock,
) -> Option<Finite<'a>> {
    certify(ir, func, header, false).map(|(cert, _)| cert)
}

fn certify<'a>(
    ir: &CoreSsaIr,
    func: &'a IrFunction,
    header: &'a IrBlock,
    inner: bool,
) -> Option<(Finite<'a>, BTreeSet<&'a str>)> {
    let Some(StructuredControl::LoopMerge {
        merge_block,
        continue_block,
        ..
    }) = &header.structured_control
    else {
        return None;
    };
    let blocks: BTreeMap<_, _> = func.blocks.iter().map(|b| (b.id.as_str(), b)).collect();
    let latch = *blocks.get(continue_block.as_str())?;
    // Acyclic body after removing this unique backedge. Every normal exit
    // must go to the same merge. No entry into the middle of the region.
    let mut region = BTreeSet::new();
    let mut inner_headers = BTreeMap::new();
    let mut inner_blocks = BTreeSet::new();
    let mut pending = vec![header.id.as_str()];
    while let Some(id) = pending.pop() {
        if !region.insert(id) {
            continue;
        }
        let block = *blocks.get(id)?;
        if id != header.id {
            if let Some(StructuredControl::LoopMerge {
                merge_block: end,
                continue_block: child_latch,
                ..
            }) = &block.structured_control
            {
                if inner || end == merge_block || *end == header.id {
                    return None;
                }
                let (child, members) = certify(ir, func, block, true)?;
                if child.max > 32
                    || members.contains(header.id.as_str())
                    || members.contains(merge_block.as_str())
                    || !inner_blocks.is_disjoint(&members)
                {
                    return None;
                }
                inner_blocks.extend(members);
                inner_headers.insert(id, child_latch.as_str());
            }
        }
        let edges = block.terminator.targets();
        if edges.is_empty() {
            return None;
        }
        for target in edges {
            if target == header.id {
                if id != continue_block {
                    return None;
                }
            } else if target != merge_block {
                pending.push(target);
            }
        }
        if block.instructions.iter().any(|i| {
            if inner
                && matches!(
                    i.op,
                    IrOp::WaveOp { .. } | IrOp::StoreResource { .. } | IrOp::StoreShared { .. }
                )
            {
                return true;
            }
            matches!(
                i.op,
                IrOp::Call { .. }
                    | IrOp::StoreOutput { .. }
                    | IrOp::TextureStore { .. }
                    | IrOp::AtomicShared { .. }
                    | IrOp::AtomicResource { .. }
                    | IrOp::DxilResourceAtomic { .. }
                    | IrOp::ControlBarrier { .. }
                    | IrOp::MemoryBarrier { .. }
                    | IrOp::Discard { .. }
                    | IrOp::Opaque {
                        has_side_effects: true,
                        ..
                    }
            )
        }) {
            return None;
        }
    }
    if !inner_blocks.is_subset(&region)
        || inner_blocks.contains(continue_block.as_str())
        || !region.contains(continue_block.as_str())
        || region.contains(func.blocks.first()?.id.as_str())
    {
        return None;
    }
    let mut entries = Vec::new();
    for b in &func.blocks {
        if region.contains(b.id.as_str()) {
            continue;
        }
        for t in b.terminator.targets() {
            if t == header.id {
                entries.push(&b.id);
            } else if region.contains(t) {
                return None;
            }
        }
    }
    if entries.len() != 1
        || header.phis.iter().any(|phi| {
            phi.incomings.len() != 2
                || !phi.incomings.iter().any(|i| &i.block == entries[0])
                || !phi.incomings.iter().any(|i| &i.block == continue_block)
        })
    {
        return None;
    }
    // Kahn elimination also rejects unstructured cycles in hand-built IR.
    let mut rest = region.clone();
    while !rest.is_empty() {
        let targets: BTreeSet<_> = rest
            .iter()
            .flat_map(|id| {
                blocks[id]
                    .terminator
                    .targets()
                    .into_iter()
                    .filter(|t| *t != header.id && inner_headers.get(t) != Some(id))
            })
            .collect();
        let n = rest.len();
        rest.retain(|id| targets.contains(id));
        if n == rest.len() {
            return None;
        }
    }
    let (test, back) = loop_test(func, header, latch)?;
    let IrTerminator::CondBranch {
        cond,
        true_target,
        false_target,
    } = &test.terminator
    else {
        return None;
    };
    if !((true_target == back && false_target == merge_block)
        || (false_target == back && true_target == merge_block))
    {
        return None;
    }
    let early_break = region.iter().any(|&id| {
        id != test.id
            && blocks[id]
                .terminator
                .targets()
                .contains(&merge_block.as_str())
    });
    let nested = !inner_headers.is_empty();
    // A compiler can combine the break test and latch comparison into
    // one boolean. Continuing still implies the counted test in these
    // two polarities. Disjunction on the repeat edge would be unsound.
    let repeat = true_target == back;
    let recognize = |condition| induction(ir, func, header, latch, &region, condition, repeat);
    let (counted, early_break) = match (&definition(func, cond)?.op, repeat) {
        (IrOp::LogicalAnd { lhs, rhs }, true) | (IrOp::LogicalOr { lhs, rhs }, false) => {
            (recognize(lhs).or_else(|| recognize(rhs)), true)
        }
        _ => (recognize(cond), early_break),
    };
    let max = match counted {
        Some(iv) => iv.max,
        None => bounded_recurrence(func, header, latch, merge_block)?,
    };
    let effects = region.iter().flat_map(|id| &blocks[id].instructions);
    if counted.is_none()
        && (max > LIMIT
            || nested
            || effects
                .clone()
                .any(|i| matches!(i.op, IrOp::StoreResource { .. } | IrOp::WaveOp { .. })))
    {
        return None;
    }
    if effects.clone().any(|i| {
        matches!(
            i.op,
            IrOp::Derivative { .. } | IrOp::TextureSampleImplicitLod { .. }
        )
    }) {
        return None;
    }
    Some((
        Finite {
            max,
            counted,
            early_break,
            nested,
        },
        region,
    ))
}

// The comparison and the latch input must refer to the very same update.
pub(crate) fn induction<'a>(
    ir: &CoreSsaIr,
    func: &'a IrFunction,
    header: &'a IrBlock,
    latch: &IrBlock,
    region: &BTreeSet<&str>,
    cond: &'a ValueRef,
    repeat: bool,
) -> Option<Induction<'a>> {
    let IrOp::ICmp {
        pred,
        lhs: next,
        rhs: bound,
    } = &definition(func, cond)?.op
    else {
        return None;
    };
    // DXC can test the current value against N-1 before a unit update.
    let current = header
        .phis
        .iter()
        .find(|p| ValueRef::ssa(&p.result) == *next);
    let next = match current {
        Some(p) => &p.incomings.iter().find(|i| i.block == latch.id)?.value,
        None => next,
    };
    let update = definition(func, next)?;
    if !matches!(update.ty, Some(IrType::Int { width: 32, .. })) {
        return None;
    }
    let phi = header.phis.iter().find(|p| {
        matches!(p.ty, IrType::Int { width: 32, .. })
            && p.incomings
                .iter()
                .any(|i| i.block == latch.id && i.value == *next)
            && match &update.op {
                IrOp::IAdd { lhs, rhs } => [lhs, rhs].contains(&&ValueRef::ssa(&p.result)),
                IrOp::ISub { lhs, .. } => *lhs == ValueRef::ssa(&p.result),
                _ => false,
            }
    })?;
    let incoming = phi.incomings.iter().find(|i| i.block != latch.id)?;
    let init = &incoming.value;
    let delta = match &update.op {
        IrOp::IAdd { lhs, rhs } => {
            let delta = if *lhs == ValueRef::ssa(&phi.result) {
                rhs
            } else {
                lhs
            };
            if let Some(c) = literal(delta) {
                Some(c)
            } else if matches!(
                definition(func, delta)?,
                IrInst {
                    ty: Some(IrType::Int { width: 32, .. }),
                    op: IrOp::ReadBuiltin {
                        builtin: BuiltinKind::SubgroupSize,
                        component: None
                    },
                    ..
                }
            ) && matches!(ir.execution_model.wave_size, None | Some(32 | 64))
            {
                None
            } else {
                return None;
            }
        }
        IrOp::ISub { rhs, .. } => Some(literal(rhs)?.wrapping_neg()),
        _ => return None,
    };
    let guarded_decrement = delta == Some(u32::MAX)
        && matches!(
            definition(func, init).and_then(|i| i.ty.as_ref()),
            Some(IrType::Int { width: 32, .. })
        )
        && nonzero_on_entry(func, &incoming.block, init);
    let (init_max, init_zeros) = if let Some(c) = literal(init) {
        (c, c.trailing_zeros())
    } else if let Some(bounds) = crate::symexec::coordinate_bounds(ir, func, region, init) {
        bounds
    } else if guarded_decrement {
        // A guarded unit countdown needs no upper bound on its initial
        // word. A mask can still give a smaller certificate.
        (packed_max(func, init, 8).unwrap_or(u32::MAX), 0)
    } else {
        return None;
    };
    let init_min = literal(init).unwrap_or(0);
    let packed = if literal(bound).is_some() {
        None
    } else {
        if !matches!(
            definition(func, bound)?.ty,
            Some(IrType::Int { width: 32, .. })
        ) {
            return None;
        }
        packed_max(func, bound, 8)
    };
    let limit_max = literal(bound).or(packed).unwrap_or(u32::MAX);
    let ne = matches!((pred, repeat), (CmpPred::Ne, true) | (CmpPred::Eq, false));
    use InductionOrder::*;
    let (order, limit_adjust) = if let Some(p) = current {
        // An upper bound alone cannot force equality with a moving target.
        let moving = matches!(bound, ValueRef::Ssa { id } if func.blocks.iter().any(|b|
            region.contains(b.id.as_str())
                && (b.phis.iter().any(|p| p.result == *id)
                    || b.instructions.iter().any(|i| i.result.as_ref() == Some(id)))));
        if moving || p.result != phi.result || !ne || literal(init) != Some(0) || delta != Some(1) {
            return None;
        }
        (UnsignedUp, 1)
    } else {
        match (pred, repeat) {
            (CmpPred::ULt, true) | (CmpPred::UGe, false) => (UnsignedUp, 0),
            (CmpPred::SLt, true) | (CmpPred::SGe, false) => (SignedUp, 0),
            (CmpPred::SLe, true) | (CmpPred::SGt, false) => (SignedUp, 1),
            (CmpPred::UGt, true) | (CmpPred::ULe, false) => (UnsignedDown, 0),
            (CmpPred::SGt, true) | (CmpPred::SLe, false) => (SignedDown, 0),
            (CmpPred::SGe, true) | (CmpPred::SLt, false) => (SignedDown, -1),
            _ if ne
                && literal(init) == Some(0)
                && delta == Some(1)
                && limit_max != 0
                && (literal(bound).is_some()
                    || (limit_max <= 1023 && nonzero_on_entry(func, &incoming.block, bound))) =>
            {
                (UnsignedUp, 0)
            }
            _ if ne && literal(bound) == Some(0) && delta == Some(u32::MAX) => (UnsignedDown, 0),
            _ => return None,
        }
    };
    let stride = if order.down() {
        Some(delta?.wrapping_neg())
    } else {
        delta
    };
    let stride_min = stride.unwrap_or(32);
    let stride_max = stride.unwrap_or(64);
    // Visit zero executes before testing. At later visits the strict limit
    // bounds the previous update. Prove both updates in the comparison order.
    let (distance, maximum) = match order {
        UnsignedUp => {
            let limit = limit_max.checked_add_signed(i32::from(limit_adjust))?;
            prove_no_wrap(init_max, limit, stride_max)?;
            (
                limit.saturating_sub(init_min),
                init_max.max(limit.saturating_sub(1)),
            )
        }
        UnsignedDown => {
            let s = stride?;
            let min = literal(bound).unwrap_or(0);
            min.checked_sub(s.checked_sub(1)?)?;
            if init_min < s && !guarded_decrement {
                return None;
            }
            (init_max.saturating_sub(min), init_max)
        }
        SignedUp | SignedDown => {
            let s = i32::try_from(stride?).ok().filter(|&s| s > 0)?;
            let (lo, hi) = if let Some(x) = literal(init) {
                (x as i32, x as i32)
            } else {
                (0, i32::try_from(init_max).ok()?)
            };
            let (min, max) = if let Some(c) = literal(bound) {
                (c as i32, c as i32)
            } else if let Some(m) = packed.and_then(|n| i32::try_from(n).ok()) {
                (0, m)
            } else {
                // A loop-local SSA bound also needs the immutable CBV
                // proof before the executor can hoist it.
                (i32::MIN, i32::MAX)
            };
            let adjust = i32::from(limit_adjust);
            let diff = if order == SignedUp {
                if lo < 0 {
                    return None;
                }
                let limit = max.checked_add(adjust)?;
                hi.checked_add(s)?;
                limit.checked_add(s - 1)?;
                i64::from(limit) - i64::from(lo)
            } else {
                let limit = min.checked_add(adjust)?;
                lo.checked_sub(s)?;
                limit.checked_sub(s - 1)?;
                i64::from(hi) - i64::from(limit)
            };
            (diff.max(0) as u32, u32::MAX)
        }
    };
    let trips = distance.div_ceil(stride_min).max(1);
    let counter_max = match (order, literal(init), stride) {
        (UnsignedUp, Some(base), Some(step)) => base.checked_add((trips - 1).checked_mul(step)?)?,
        _ => maximum,
    };
    Some(Induction {
        order,
        limit_adjust,
        counter: &phi.result,
        init,
        bound,
        stride,
        counter_max,
        zeros: init_zeros.min(stride_min.trailing_zeros()),
        max: trips as usize,
    })
}

// Visit zero always executes, even when init >= limit. Subsequent
// updates start below limit. Both extremes must fit in BV32.
fn prove_no_wrap(init_max: u32, limit_max: u32, stride_max: u32) -> Option<()> {
    init_max.checked_add(stride_max)?;
    limit_max.checked_add(stride_max.checked_sub(1)?)?;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bv32_wrap_boundary_includes_the_first_post_test() {
        let max = u32::MAX;
        assert!(prove_no_wrap(0, max, 1).is_some());
        assert!(prove_no_wrap(0, max, 0).is_none());
        for s in [2, 3, 32, 64, 1024, max] {
            let limit = max - (s - 1);
            assert!(prove_no_wrap(max - s, limit, s).is_some());
            assert!(prove_no_wrap(0, limit + 1, s).is_none());
            assert!(prove_no_wrap(max - s + 1, 0, s).is_none());
        }
    }
}
