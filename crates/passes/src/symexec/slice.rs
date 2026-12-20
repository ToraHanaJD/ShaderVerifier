use super::*;

/// Compute exact post-dominators over a CFG with `n` blocks (indices `0..n`) and synthetic
/// virtual exit node `n`. Returns `pd[i]` as a `Vec<u64>` bitset where bit `j` is set iff
/// node `j` post-dominates node `i`.
fn compute_post_dominators(n: usize, succs: &[Vec<usize>]) -> Vec<Vec<u64>> {
    let total = n.saturating_add(1);
    let words = total.div_ceil(64);
    let mut all_ones = vec![u64::MAX; words];
    let rem = total % 64;
    if rem != 0 {
        if let Some(last) = all_ones.last_mut() {
            *last = (1u64 << rem) - 1;
        }
    }
    let mut pd = vec![all_ones; total];
    let mut exit_set = vec![0u64; words];
    if let Some(w) = exit_set.get_mut(n / 64) {
        *w |= 1u64 << (n % 64);
    }
    pd[n] = exit_set;

    let max_iters = total.saturating_add(8);
    for _ in 0..max_iters {
        let mut changed = false;
        for b in (0..n).rev() {
            let s_list = &succs[b];
            let mut next = if s_list.is_empty() {
                pd[n].clone()
            } else {
                let first = s_list[0].min(n);
                let mut inter = pd[first].clone();
                for &s in s_list.iter().skip(1) {
                    let si = s.min(n);
                    for (dst, &src) in inter.iter_mut().zip(&pd[si]) {
                        *dst &= src;
                    }
                }
                inter
            };
            if let Some(w) = next.get_mut(b / 64) {
                *w |= 1u64 << (b % 64);
            }
            if next != pd[b] {
                pd[b] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    pd
}

#[inline]
fn bitset_contains(bits: &[u64], idx: usize) -> bool {
    bits.get(idx / 64)
        .is_some_and(|w| (w & (1u64 << (idx % 64))) != 0)
}

pub(super) fn compute_coi_slice<'f>(
    func: &'f IrFunction,
    ir: &'f CoreSsaIr,
    target: SymExecSliceTarget,
    bindings: &StaticBindings,
    enable_sep_heap: bool,
    induction_limit: Option<usize>,
) -> Option<CoiSlice> {
    if target == SymExecSliceTarget::Full || func.blocks.is_empty() {
        return None;
    }
    let n = func.blocks.len();
    let mut block_indices: BTreeMap<String, usize> = BTreeMap::new();
    let mut block_idx_ref: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, b) in func.blocks.iter().enumerate() {
        block_indices.insert(b.id.clone(), i);
        block_idx_ref.insert(b.id.as_str(), i);
    }

    // Keep real branch predicates. A post-dominator on finite exit paths alone cannot
    // justify making both edges feasible in the presence of nontermination or edge PHIs.
    // Index SSA defs and memory writers.
    let mut ssa_def_inst: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut ssa_def_phi: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut shared_writers: BTreeMap<&str, Vec<(usize, usize)>> = BTreeMap::new();
    let mut resource_writers: BTreeMap<&str, Vec<(usize, usize)>> = BTreeMap::new();
    let mut slot_writers: BTreeMap<(u32, u32), Vec<(usize, usize)>> = BTreeMap::new();
    let mut has_calls = false;

    for (bi, b) in func.blocks.iter().enumerate() {
        for (pi, phi) in b.phis.iter().enumerate() {
            ssa_def_phi.insert(phi.result.as_str(), (bi, pi));
        }
        for (ii, inst) in b.instructions.iter().enumerate() {
            if let Some(res) = &inst.result {
                ssa_def_inst.insert(res.as_str(), (bi, ii));
            }
            match &inst.op {
                IrOp::StoreShared { shared_id, .. } | IrOp::AtomicShared { shared_id, .. } => {
                    shared_writers
                        .entry(shared_id.as_str())
                        .or_default()
                        .push((bi, ii));
                }
                IrOp::StoreResource { resource_id, .. }
                | IrOp::AtomicResource { resource_id, .. } => {
                    resource_writers
                        .entry(resource_id.as_str())
                        .or_default()
                        .push((bi, ii));
                    if let Some(res) = ir.resource_by_id(resource_id) {
                        if !(res.kind == ResourceKind::Other && res.set_or_space == 99) {
                            slot_writers
                                .entry((res.set_or_space, res.binding_or_slot))
                                .or_default()
                                .push((bi, ii));
                        }
                    }
                }
                IrOp::Call { .. } => {
                    has_calls = true;
                }
                _ => {}
            }
        }
    }

    // A straight-line counted loop with no live value or event may be skipped altogether.
    // Its header condition is retained as soon as any block in the loop becomes live.
    let block_map: BTreeMap<&str, &IrBlock> =
        func.blocks.iter().map(|b| (b.id.as_str(), b)).collect();
    let mut counted_headers = BTreeSet::new();
    let mut enclosing_header = vec![None; n];
    for (hi, header) in func.blocks.iter().enumerate() {
        if let Some(StructuredControl::LoopMerge {
            merge_block,
            continue_block,
            ..
        }) = &header.structured_control
        {
            if let Some((_, body)) =
                counted_loop(header, &block_map, merge_block, continue_block, usize::MAX)
            {
                counted_headers.insert(hi);
                enclosing_header[hi] = Some(hi);
                for id in body {
                    enclosing_header[block_idx_ref[id]] = Some(hi);
                }
            }
        }
    }

    enum WorkItem<'a> {
        ReadResource(&'a str),
        Inst(usize, usize),
        Phi(usize, usize),
        Block(usize),
        Ssa(&'a str),
    }

    let mut worklist: Vec<WorkItem<'_>> = Vec::new();
    let mut kill_blocks: BTreeSet<usize> = BTreeSet::new();

    // A loop store is a safety and race root even when DXIL needs a
    // snapshot for its extent. Keep pre/post accesses for cross-site pairs.
    let atomic_accesses = matches!(
        target,
        SymExecSliceTarget::Pass3Safety | SymExecSliceTarget::Pass3WorkgroupRaces
    ) && ir
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .any(|i| {
            matches!(
                i.op,
                IrOp::AtomicShared { .. }
                    | IrOp::AtomicResource { .. }
                    | IrOp::DxilResourceAtomic { .. }
            )
        });
    let buffer_loop = !resource_writers.is_empty()
        && func.blocks.iter().any(|b| {
            matches!(
                b.structured_control,
                Some(StructuredControl::LoopMerge { .. })
            )
        });
    // Induction evaluates a full iteration. Retain its external SSA and memory inputs.
    if let Some(limit) = induction_limit {
        let order: Vec<_> = func.blocks.iter().map(|b| b.id.as_str()).collect();
        for header in &func.blocks {
            let Some(StructuredControl::LoopMerge {
                merge_block,
                continue_block,
                ..
            }) = &header.structured_control
            else {
                continue;
            };
            if counted_loop(header, &block_map, merge_block, continue_block, limit).is_some() {
                continue;
            }
            let mut region: BTreeSet<_> =
                collect_loop_region_blocks(&header.id, merge_block, &block_map, &order)
                    .into_iter()
                    .collect();
            region.insert(header.id.as_str());
            let mut inputs = Vec::new();
            for &id in &region {
                let block = block_map[id];
                for phi in &block.phis {
                    for incoming in &phi.incomings {
                        if let ValueRef::Ssa { id } = &incoming.value {
                            inputs.push(id.as_str());
                        }
                    }
                }
                for inst in &block.instructions {
                    collect_op_ssa_refs(&inst.op, &mut inputs);
                    match &inst.op {
                        IrOp::LoadStructured { resource_id, .. }
                        | IrOp::LoadResource { resource_id, .. }
                        | IrOp::AtomicResource { resource_id, .. } => {
                            worklist.push(WorkItem::ReadResource(resource_id))
                        }
                        IrOp::LoadShared { shared_id, .. }
                        | IrOp::AtomicShared { shared_id, .. } => {
                            if let Some(ws) = shared_writers.get(shared_id.as_str()) {
                                worklist.extend(ws.iter().map(|&(b, i)| WorkItem::Inst(b, i)));
                            }
                        }
                        _ => {}
                    }
                }
            }
            for id in inputs {
                if ssa_def_inst
                    .get(id)
                    .or_else(|| ssa_def_phi.get(id))
                    .is_some_and(|&(bi, _)| !region.contains(func.blocks[bi].id.as_str()))
                {
                    worklist.push(WorkItem::Ssa(id));
                }
            }
        }
    }

    for (bi, b) in func.blocks.iter().enumerate() {
        if matches!(b.terminator, IrTerminator::Kill) {
            kill_blocks.insert(bi);
            worklist.push(WorkItem::Block(bi));
        }
        for (ii, inst) in b.instructions.iter().enumerate() {
            let is_side_effect_opaque = matches!(
                &inst.op,
                IrOp::Opaque { has_side_effects: true, op_name, reason, .. }
                    if !(op_name == "spirv.ImageWrite" && reason == "storage_image_write")
            );
            let is_safety_clean_opaque = matches!(
                &inst.op,
                IrOp::Opaque {
                    op_name,
                    reason,
                    ..
                } if !(op_name == "spirv.ImageWrite" && reason == "storage_image_write")
            );
            let is_single_thread_sep_shared = enable_sep_heap
                && ir.execution_model.local_size == Some([1, 1, 1])
                && matches!(inst.op, IrOp::StoreShared { .. });

            if (buffer_loop || atomic_accesses)
                && matches!(
                    inst.op,
                    IrOp::StoreResource { .. }
                        | IrOp::AtomicResource { .. }
                        | IrOp::DxilResourceAtomic { .. }
                        | IrOp::LoadResource { .. }
                        | IrOp::LoadStructured { .. }
                )
            {
                worklist.push(WorkItem::Inst(bi, ii));
                continue;
            }
            let seed = match target {
                SymExecSliceTarget::Full => true,
                SymExecSliceTarget::Pass2Uniformity
                    if matches!(inst.op, IrOp::CreateHeapHandle { .. }) =>
                {
                    true
                }
                SymExecSliceTarget::Pass2Uniformity => {
                    matches!(
                        inst.op,
                        IrOp::ControlBarrier { .. }
                            | IrOp::MemoryBarrier { .. }
                            | IrOp::Derivative { .. }
                            | IrOp::TextureSampleImplicitLod { .. }
                            | IrOp::WaveOp { .. }
                            | IrOp::Discard { .. }
                            | IrOp::Call { .. }
                    ) || is_side_effect_opaque
                        || is_single_thread_sep_shared
                }
                SymExecSliceTarget::Pass3Safety => {
                    matches!(
                        inst.op,
                        IrOp::ConstantLookup { .. }
                            | IrOp::CreateHeapHandle { .. }
                            | IrOp::AnnotateHeapHandle { .. }
                            | IrOp::HeapLoad { .. }
                            | IrOp::WaveOp { .. }
                            | IrOp::DxilResourceAtomic { .. }
                            | IrOp::LoadShared { .. }
                            | IrOp::StoreShared { .. }
                            | IrOp::AtomicShared { .. }
                            | IrOp::ControlBarrier { .. }
                            | IrOp::MemoryBarrier { .. }
                            | IrOp::Discard { .. }
                            | IrOp::Call { .. }
                            | IrOp::UDiv { .. }
                            | IrOp::SDiv { .. }
                            | IrOp::UMod { .. }
                            | IrOp::SRem { .. }
                            | IrOp::SMod { .. }
                            | IrOp::FRem { .. }
                            | IrOp::FMod { .. }
                            | IrOp::FDiv { .. }
                            | IrOp::ExtMath {
                                func: MathFunc::Sqrt
                                    | MathFunc::Log2
                                    | MathFunc::Rsqrt
                                    | MathFunc::Rcp
                                    | MathFunc::Acos
                                    | MathFunc::Asin
                                    | MathFunc::Atan,
                                ..
                            }
                    ) || is_safety_clean_opaque
                        || match &inst.op {
                            IrOp::LoadStructured { resource_id, .. }
                            | IrOp::LoadResource { resource_id, .. }
                            | IrOp::StoreResource { resource_id, .. } => {
                                ir.resource_by_id(resource_id).is_some_and(|r| {
                                    r.element_count.is_some_and(|ec| ec > 0)
                                        || bindings.slot(&r.id).is_some()
                                })
                            }
                            IrOp::AtomicResource { resource_id, .. } => ir
                                .resource_by_id(resource_id)
                                .is_some_and(|r| r.element_count.is_some()),
                            _ => false,
                        }
                }
                SymExecSliceTarget::Pass3WorkgroupRaces => {
                    matches!(
                        inst.op,
                        IrOp::LoadShared { .. }
                            | IrOp::StoreShared { .. }
                            | IrOp::AtomicShared { .. }
                            | IrOp::ControlBarrier { .. }
                            | IrOp::MemoryBarrier { .. }
                            | IrOp::Discard { .. }
                            | IrOp::Call { .. }
                    ) || is_side_effect_opaque
                }
            };
            if seed {
                worklist.push(WorkItem::Inst(bi, ii));
            }
        }
    }

    // If entry function calls helpers, preserve writes to any shared/resource read in any helper.
    if has_calls {
        for other in &ir.functions {
            if other.id == func.id {
                continue;
            }
            for ob in &other.blocks {
                for oi in &ob.instructions {
                    match &oi.op {
                        IrOp::LoadShared { shared_id, .. }
                        | IrOp::AtomicShared { shared_id, .. } => {
                            if let Some(ws) = shared_writers.get(shared_id.as_str()) {
                                for &(wbi, wii) in ws {
                                    worklist.push(WorkItem::Inst(wbi, wii));
                                }
                            }
                        }
                        IrOp::LoadStructured { resource_id, .. }
                        | IrOp::LoadResource { resource_id, .. }
                        | IrOp::AtomicResource { resource_id, .. } => {
                            worklist.push(WorkItem::ReadResource(resource_id));
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let mut needed_insts: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut needed_phis: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut needed_ssa_refs: BTreeSet<&str> = BTreeSet::new();
    let mut needed_blocks: BTreeSet<usize> = BTreeSet::new();
    let mut needed_terminators: BTreeSet<usize> = BTreeSet::new();
    let mut seeded_shared: BTreeSet<&str> = BTreeSet::new();
    let mut seeded_resources: BTreeSet<&str> = BTreeSet::new();
    let mut external_reads_seeded = false;
    let mut seeded_slots: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut ssa_buf: Vec<&str> = Vec::new();

    let push_term_cond =
        |bi: usize, worklist: &mut Vec<WorkItem<'f>>| match &func.blocks[bi].terminator {
            IrTerminator::CondBranch {
                cond: ValueRef::Ssa { id },
                ..
            }
            | IrTerminator::Switch {
                selector: ValueRef::Ssa { id },
                ..
            } => {
                worklist.push(WorkItem::Ssa(id.as_str()));
            }
            _ => {}
        };

    for (bi, block) in func.blocks.iter().enumerate() {
        if !counted_headers.contains(&bi)
            && matches!(
                block.terminator,
                IrTerminator::CondBranch { .. } | IrTerminator::Switch { .. }
            )
            && needed_terminators.insert(bi)
        {
            worklist.push(WorkItem::Block(bi));
            push_term_cond(bi, &mut worklist);
        }
    }

    while let Some(item) = worklist.pop() {
        match item {
            WorkItem::Inst(bi, ii) => {
                if !needed_insts.insert((bi, ii)) {
                    continue;
                }
                worklist.push(WorkItem::Block(bi));
                let inst = &func.blocks[bi].instructions[ii];
                if let Some(res) = &inst.result {
                    needed_ssa_refs.insert(res.as_str());
                }
                ssa_buf.clear();
                collect_op_ssa_refs(&inst.op, &mut ssa_buf);
                for &r in &ssa_buf {
                    worklist.push(WorkItem::Ssa(r));
                }
                match &inst.op {
                    IrOp::LoadShared { shared_id, .. } | IrOp::AtomicShared { shared_id, .. } => {
                        if seeded_shared.insert(shared_id.as_str()) {
                            if let Some(ws) = shared_writers.get(shared_id.as_str()) {
                                for &(wbi, wii) in ws {
                                    worklist.push(WorkItem::Inst(wbi, wii));
                                }
                            }
                        }
                    }
                    IrOp::LoadStructured { resource_id, .. }
                    | IrOp::LoadResource { resource_id, .. }
                    | IrOp::AtomicResource { resource_id, .. } => {
                        worklist.push(WorkItem::ReadResource(resource_id))
                    }
                    _ => {}
                }
            }
            WorkItem::ReadResource(id) => {
                if !seeded_resources.insert(id) {
                    continue;
                }
                if let Some(ws) = resource_writers.get(id) {
                    worklist.extend(ws.iter().map(|&(b, i)| WorkItem::Inst(b, i)));
                }
                if let Some(res) = ir.resource_by_id(id) {
                    if res.kind == ResourceKind::Other && res.set_or_space == 99 {
                        continue;
                    }
                    if enable_sep_heap {
                        if !external_reads_seeded {
                            external_reads_seeded = true;
                            for ws in slot_writers.values() {
                                worklist.extend(ws.iter().map(|&(b, i)| WorkItem::Inst(b, i)));
                            }
                        }
                    } else {
                        let slot = (res.set_or_space, res.binding_or_slot);
                        if seeded_slots.insert(slot) {
                            if let Some(ws) = slot_writers.get(&slot) {
                                worklist.extend(ws.iter().map(|&(b, i)| WorkItem::Inst(b, i)));
                            }
                        }
                    }
                }
            }
            WorkItem::Phi(bi, pi) => {
                if !needed_phis.insert((bi, pi)) {
                    continue;
                }
                worklist.push(WorkItem::Block(bi));
                let phi = &func.blocks[bi].phis[pi];
                needed_ssa_refs.insert(phi.result.as_str());
                for inc in &phi.incomings {
                    if let ValueRef::Ssa { id } = &inc.value {
                        worklist.push(WorkItem::Ssa(id.as_str()));
                    }
                    if let Some(&pred_bi) = block_idx_ref.get(inc.block.as_str()) {
                        worklist.push(WorkItem::Block(pred_bi));
                    }
                }
            }
            WorkItem::Ssa(id) => {
                if !needed_ssa_refs.insert(id) {
                    continue;
                }
                if let Some(&(bi, ii)) = ssa_def_inst.get(id) {
                    worklist.push(WorkItem::Inst(bi, ii));
                } else if let Some(&(bi, pi)) = ssa_def_phi.get(id) {
                    worklist.push(WorkItem::Phi(bi, pi));
                }
            }
            WorkItem::Block(y) => {
                if !needed_blocks.insert(y) {
                    continue;
                }
                if let Some(header) = enclosing_header[y] {
                    if needed_terminators.insert(header) {
                        push_term_cond(header, &mut worklist);
                    }
                }
            }
        }
    }

    Some(CoiSlice {
        block_indices,
        needed_insts,
        needed_ssa: needed_ssa_refs.into_iter().map(str::to_owned).collect(),
        needed_terminators,
        kill_blocks,
    })
}

pub(super) enum LoopCoordinate<'a> {
    Phi(&'a str),
    Unresolved,
}

pub(super) fn loop_control_phis<'a>(
    header: &'a IrBlock,
    body_blocks: &[&'a str],
    block_map: &BTreeMap<&'a str, &'a IrBlock>,
    merge_block: &'a str,
    continue_block: &'a str,
) -> Vec<LoopCoordinate<'a>> {
    if header.phis.is_empty() {
        return Vec::new();
    }
    let mut region_blocks: Vec<&'a IrBlock> = Vec::with_capacity(body_blocks.len() + 1);
    region_blocks.push(header);
    for &bid in body_blocks {
        if bid != header.id {
            if let Some(&b) = block_map.get(bid) {
                region_blocks.push(b);
            }
        }
    }
    if !region_blocks.iter().any(|b| {
        b.instructions.iter().any(|i| {
            matches!(
                i.op,
                IrOp::ControlBarrier { .. } | IrOp::MemoryBarrier { .. } | IrOp::Call { .. }
            )
        })
    }) {
        return Vec::new();
    }
    let n = region_blocks.len();
    // Keep the quadratic postdominator table below 8 MiB. An unclassified
    // dynamic barrier coordinate cannot certify synchronization.
    if (n + 1)
        .saturating_mul((n + 1).div_ceil(64))
        .saturating_mul(8)
        > 8 * 1024 * 1024
    {
        return vec![LoopCoordinate::Unresolved];
    }
    let mut shared_writes = BTreeSet::new();
    let mut resource_writes = false;
    let mut has_calls = false;
    for inst in region_blocks.iter().flat_map(|b| &b.instructions) {
        match &inst.op {
            IrOp::StoreShared { shared_id, .. } | IrOp::AtomicShared { shared_id, .. } => {
                shared_writes.insert(shared_id);
            }
            IrOp::StoreResource { .. } | IrOp::AtomicResource { .. } => resource_writes = true,
            IrOp::Call { .. } => has_calls = true,
            _ => {}
        }
    }
    let mut indirect_values = BTreeSet::new();
    let mut idx_map: BTreeMap<&'a str, usize> = BTreeMap::new();
    for (i, b) in region_blocks.iter().enumerate() {
        idx_map.insert(b.id.as_str(), i);
    }
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut branch_blocks: Vec<usize> = Vec::new();
    for (i, b) in region_blocks.iter().enumerate() {
        let mut tlist = Vec::new();
        for tgt in b.terminator.targets() {
            // Backedges to header and exits to merge_block map to virtual loop exit `n`.
            let ti = if tgt == header.id || tgt == merge_block {
                n
            } else {
                idx_map.get(tgt).copied().unwrap_or(n)
            };
            if !tlist.contains(&ti) {
                tlist.push(ti);
            }
        }
        if tlist.is_empty() {
            tlist.push(n);
        }
        if matches!(
            b.terminator,
            IrTerminator::CondBranch { .. } | IrTerminator::Switch { .. }
        ) {
            branch_blocks.push(i);
        }
        succs[i] = tlist;
    }
    let postdom = compute_post_dominators(n, &succs);

    let mut def_map: BTreeMap<&'a str, Vec<&'a str>> = BTreeMap::new();
    let mut worklist: Vec<&'a str> = Vec::new();
    let mut control_blocks: Vec<usize> = Vec::new();
    let mut visited_ctrl: BTreeSet<usize> = BTreeSet::new();

    let mut defining_edges: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let branch_value = |block: &'a IrBlock| match &block.terminator {
        IrTerminator::CondBranch {
            cond: ValueRef::Ssa { id },
            ..
        }
        | IrTerminator::Switch {
            selector: ValueRef::Ssa { id },
            ..
        } => Some(id.as_str()),
        _ => None,
    };
    for (bi, b) in region_blocks.iter().enumerate() {
        for p in &b.phis {
            let mut deps = Vec::new();
            for inc in &p.incomings {
                if let ValueRef::Ssa { id } = &inc.value {
                    deps.push(id.as_str());
                }
            }
            if b.id != header.id {
                for incoming in &p.incomings {
                    if let Some(&pred) = idx_map.get(incoming.block.as_str()) {
                        defining_edges
                            .entry(p.result.as_str())
                            .or_default()
                            .push(pred);
                        if let Some(cond) = branch_value(region_blocks[pred]) {
                            deps.push(cond);
                        }
                    }
                }
            }
            def_map.insert(p.result.as_str(), deps);
        }
        for inst in &b.instructions {
            if let Some(res) = &inst.result {
                let mut deps = Vec::new();
                collect_op_ssa_refs(&inst.op, &mut deps);
                let indirect = match &inst.op {
                    IrOp::Call { .. } | IrOp::AtomicResource { .. } | IrOp::AtomicShared { .. } => {
                        true
                    }
                    IrOp::LoadStructured { .. } | IrOp::LoadResource { .. } => {
                        resource_writes || has_calls
                    }
                    IrOp::LoadShared { shared_id, .. } => {
                        has_calls || shared_writes.contains(shared_id)
                    }
                    _ => false,
                };
                if indirect {
                    indirect_values.insert(res.as_str());
                }
                def_map.insert(res.as_str(), deps);
            }
        }
        let controls_loop = b.id == header.id
            || b.terminator
                .targets()
                .iter()
                .any(|&t| t == merge_block || t == continue_block || t == header.id);
        if controls_loop {
            control_blocks.push(bi);
            if let IrTerminator::CondBranch {
                cond: ValueRef::Ssa { id },
                ..
            }
            | IrTerminator::Switch {
                selector: ValueRef::Ssa { id },
                ..
            } = &b.terminator
            {
                worklist.push(id.as_str());
            }
        }
        // Seed any block containing a barrier or discard/kill so all enclosing control branches
        // (at any nesting depth inside the loop) are tracked via exact control dependence.
        if matches!(b.terminator, IrTerminator::Kill)
            || b.instructions.iter().any(|i| {
                matches!(
                    i.op,
                    IrOp::ControlBarrier { .. }
                        | IrOp::MemoryBarrier { .. }
                        | IrOp::Discard { .. }
                        | IrOp::Call { .. }
                )
            })
        {
            control_blocks.push(bi);
        }
    }

    let mut needed = BTreeSet::new();
    loop {
        while let Some(id) = worklist.pop() {
            if needed.insert(id) {
                if let Some(deps) = def_map.get(id) {
                    worklist.extend(deps.iter().copied());
                }
                if let Some(edges) = defining_edges.get(id) {
                    control_blocks.extend(edges.iter().copied());
                }
            }
        }
        let Some(y) = control_blocks.pop() else { break };
        if !visited_ctrl.insert(y) {
            continue;
        }
        for &x in &branch_blocks {
            let y_strictly_pdoms_x = y != x && bitset_contains(&postdom[x], y);
            if y_strictly_pdoms_x {
                continue;
            }
            let controls_y = succs[x]
                .iter()
                .any(|&z| z < n && bitset_contains(&postdom[z], y));
            if controls_y {
                if let IrTerminator::CondBranch {
                    cond: ValueRef::Ssa { id },
                    ..
                }
                | IrTerminator::Switch {
                    selector: ValueRef::Ssa { id },
                    ..
                } = &region_blocks[x].terminator
                {
                    worklist.push(id.as_str());
                }
                control_blocks.push(x);
            }
        }
    }

    header
        .phis
        .iter()
        .filter(|p| needed.contains(p.result.as_str()))
        .map(|p| LoopCoordinate::Phi(p.result.as_str()))
        .chain((!indirect_values.is_disjoint(&needed)).then_some(LoopCoordinate::Unresolved))
        .collect()
}
