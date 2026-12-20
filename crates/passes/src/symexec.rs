mod atomic;
mod bindless;
mod counter;
mod frame;
mod induction;
use frame::{Bindings, Checkpoint, ExitValues};
mod slice;
mod structured;
mod uav;
pub(crate) use uav::coordinate_bounds;
mod wave;
use crate::sep_heap::{
    node_is_opaque_tainted, AccessSpan, EffectFootprint, HeapRegionId, HelperFootprintSummary,
    SepHeap, SymByteRange, SymOffset, ValFootprintMap,
};
use slice::{compute_coi_slice, loop_control_phis, LoopCoordinate};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use sv_ir::*;
use sv_smt::*;

#[derive(Debug, Clone)]
pub enum SymVal {
    Scalar(NodeId),
    Composite(Vec<SymVal>),
}

impl SymVal {
    pub fn as_scalar(&self) -> Option<NodeId> {
        match self {
            SymVal::Scalar(id) => Some(*id),
            SymVal::Composite(v) => v.first().and_then(SymVal::as_scalar),
        }
    }

    pub fn extract(&self, indices: &[u32]) -> Option<SymVal> {
        let mut cur = self;
        for &idx in indices {
            match cur {
                SymVal::Composite(v) => cur = v.get(idx as usize)?,
                SymVal::Scalar(_) => return None,
            }
        }
        Some(cur.clone())
    }

    pub fn flatten_scalars(&self, out: &mut Vec<NodeId>) {
        match self {
            SymVal::Scalar(id) => out.push(*id),
            SymVal::Composite(v) => {
                for item in v {
                    item.flatten_scalars(out);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SharedAccessEvent {
    pub shared_id: String,
    pub shared_name: String,
    pub element_count: Option<u64>,
    pub byte_layout: Option<SharedByteLayout>,
    pub is_write: bool,
    pub is_atomic: bool,
    pub values: Vec<NodeId>,
    pub members: Vec<u32>,
    pub index_node: NodeId,
    pub reach_node: NodeId,
    pub epoch: usize,
    pub provenance: Vec<ProvenanceEntry>,
}

/// Physical byte interval of one access in the BV32 workgroup address space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SharedByteLayout {
    pub stride: u32,
    pub offset: u32,
    pub width: u32,
}

impl SharedByteLayout {
    fn from_ir(decl: &SharedMemoryDecl, members: &[u32], width: Option<u64>) -> Option<Self> {
        let packed = decl.elem_type.byte_size()?;
        let stride = match (decl.byte_size, decl.element_count) {
            (Some(bytes), Some(count)) if count > 0 && bytes % count == 0 => bytes / count,
            (Some(_), Some(_)) => return None,
            _ => packed,
        };
        let stride = u32::try_from(stride)
            .ok()
            .filter(|&n| n > 0 && u64::from(n) >= packed)?;
        let mut ty = &decl.elem_type;
        let mut offset = 0u32;
        for &i in members {
            let (elem, pitch) = match ty {
                IrType::Vector { elem, len } if i < *len => (elem, elem.byte_size()?),
                IrType::Array {
                    elem,
                    len: Some(n),
                    stride,
                } if u64::from(i) < *n => {
                    (elem, stride.map(u64::from).or_else(|| elem.byte_size())?)
                }
                // The IR has no physical struct member offsets.
                _ => return None,
            };
            offset = offset.checked_add(i.checked_mul(u32::try_from(pitch).ok()?)?)?;
            ty = elem;
        }
        let width = u32::try_from(width.or_else(|| ty.byte_size())?)
            .ok()
            .filter(|n| *n > 0)?;
        Some(Self {
            stride,
            offset,
            width,
        })
    }

    pub fn fits_slot(self) -> bool {
        self.offset
            .checked_add(self.width)
            .is_some_and(|end| end <= self.stride)
    }

    pub fn address(self, index: &str) -> String {
        format!(
            "(bvadd (bvmul {index} #x{:08x}) #x{:08x})",
            self.stride, self.offset
        )
    }

    pub fn overlaps(self, i: &str, other: Self, j: &str) -> String {
        if self.stride == other.stride
            && self.stride.is_power_of_two()
            && self.fits_slot()
            && other.fits_slot()
        {
            if self.offset + self.width <= other.offset || other.offset + other.width <= self.offset
            {
                return "false".into();
            }
            let high = 31 - self.stride.trailing_zeros();
            return format!("(= ((_ extract {high} 0) {i}) ((_ extract {high} 0) {j}))");
        }
        let a = self.address(i);
        let b = other.address(j);
        format!(
            "(or (bvult (bvsub {b} {a}) #x{:08x}) (bvult (bvsub {a} {b}) #x{:08x}))",
            self.width, other.width
        )
    }
}

/// An unsigned mathematical bound, including the last byte and any BV32 address wrap.
pub(crate) fn shared_index_limit(decl: &SharedMemoryDecl, layout: SharedByteLayout) -> Option<u64> {
    let size = decl.byte_size?.min(1u64 << 32);
    let end = u64::from(layout.offset) + u64::from(layout.width);
    let by_bytes = size
        .checked_sub(end)
        .map_or(0, |rest| rest / u64::from(layout.stride) + 1);
    Some(decl.element_count?.min(by_bytes))
}

#[derive(Debug, Clone)]
pub struct BufferAccessEvent {
    pub resource_id: String,
    pub resource_name: String,
    pub element_count: Option<u64>,
    pub view_fits: Option<NodeId>,
    pub is_write: bool,
    pub index_node: NodeId,
    pub reach_node: NodeId,
    pub provenance: Vec<ProvenanceEntry>,
}

impl BufferAccessEvent {
    pub(crate) fn out_of_bounds(&self, dag: &SmtDag) -> String {
        let mut bad = Vec::new();
        if let Some(n) = self.element_count.filter(|&n| n <= u64::from(u32::MAX)) {
            bad.push(format!("(bvuge {} #x{n:08x})", dag.name(self.index_node)));
        }
        if let Some(fits) = self.view_fits {
            bad.push(format!("(not {})", dag.name(fits)));
        }
        smt_expr::or(bad)
    }
}

#[derive(Debug, Clone, Copy)]
pub enum HazardAddress {
    ByteOffset(NodeId),
    TableIndex { index: NodeId, count: usize },
}

#[derive(Debug, Clone)]
pub struct DomainHazardEvent {
    pub address: Option<HazardAddress>,
    pub check_id: String,
    pub hazard_cond: NodeId,
    pub reach_node: NodeId,
    pub provenance: Vec<ProvenanceEntry>,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct UniformitySiteEvent {
    pub kind: UniformitySiteKind,
    pub reach_node: NodeId,
    pub active_after_discard: NodeId,
    pub provenance: Vec<ProvenanceEntry>,
    pub detail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UniformitySiteKind {
    ControlBarrierWorkgroup,
    ControlBarrierSubgroup,
    Derivative,
    ImplicitLod,
    WaveOp,
    Bindless(NodeId),
}

#[derive(Debug, Clone)]
pub struct ObservableOutput {
    pub key: String,
    pub val: SymVal,
    pub reach_node: NodeId,
    pub after_discard_node: NodeId,
    pub provenance: Vec<ProvenanceEntry>,
}

#[derive(Debug, Clone)]
pub struct DynamicBarrierEvent {
    pub dynamic_id: String,
    pub static_block_id: String,
    pub static_inst_index: usize,
    pub static_barrier_ordinal: usize,
    pub is_control_barrier: bool,
    pub exec_scope: String,
    pub mem_scope: String,
    pub semantics: u32,
    pub reach_node: NodeId,
    pub active_node: NodeId,
    pub loop_nesting_depth: u32,
    pub loop_iter_steps: Vec<(String, usize)>,
    pub loop_iter_nodes: Vec<NodeId>,
    pub shared_access_cursor: usize,
    pub provenance: Vec<ProvenanceEntry>,
}

#[derive(Debug, Clone)]
pub struct ActiveLoopFrame {
    pub header_id: String,
    pub unroll_step: usize,
    pub iter_nodes: Vec<NodeId>,
}

#[derive(Debug, Clone)]
pub struct PendingDeepLoop {
    pub func_id: String,
    pub header_id: String,
    pub merge_block: String,
    pub continue_block: String,
    pub body_blocks: Vec<String>,
    pub nesting_depth: u32,
    pub preheader_reach: NodeId,
    pub preheader_ever_discarded: NodeId,
    pub preheader_vals: BTreeMap<String, SymVal>,
    pub preheader_edge_reach: BTreeMap<(String, String), NodeId>,
    pub exit_phi_nodes: BTreeMap<String, NodeId>,
    pub enclosing_loop_stack: Vec<ActiveLoopFrame>,
}

#[derive(Debug, Clone)]
pub(crate) struct LoopStepResult<'b> {
    pub body_entry_reach: Option<NodeId>,
    pub back_reach: Option<NodeId>,
    pub hdr_phi_vals: BTreeMap<String, SymVal>,
    pub next_phi_vals: BTreeMap<String, SymVal>,
    pub backedges: BTreeMap<(&'b str, &'b str), NodeId>,
    pub step_ok: bool,
}

impl<'b> LoopStepResult<'b> {
    pub(crate) fn failed() -> Self {
        Self {
            body_entry_reach: None,
            back_reach: None,
            hdr_phi_vals: BTreeMap::new(),
            next_phi_vals: BTreeMap::new(),
            backedges: BTreeMap::new(),
            step_ok: false,
        }
    }
}

/// Property-guided Cone-of-Influence (COI) static backward slicing target.
/// Cuts away instructions whose outputs cannot influence any check for the active pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SymExecSliceTarget {
    /// Full symbolic execution (used by Pass 4 equivalence & helper/subregion execution).
    #[default]
    Full,
    /// Pass 2 (Uniformity): barriers, derivatives, implicit-LOD samples, wave ops, discard.
    Pass2Uniformity,
    /// Pass 3 single-lane (OOB & Domain Hazards): shared/bounded-buffer accesses, div/rsqrt/rcp,
    /// barriers, discard, non-ImageWrite opaques.
    Pass3Safety,
    /// Pass 3B two-lane (Workgroup Races & C2 Barriers): shared accesses, barriers, discard.
    Pass3WorkgroupRaces,
}

#[derive(Debug, Clone)]
struct CoiSlice {
    block_indices: BTreeMap<String, usize>,
    needed_insts: BTreeSet<(usize, usize)>,
    needed_ssa: BTreeSet<String>,
    needed_terminators: BTreeSet<usize>,
    kill_blocks: BTreeSet<usize>,
}

const DEFAULT_NESTED_LOOP_STEP_BUDGET: usize = 256;

#[derive(Debug, Clone)]
pub struct AppendSite {
    pub shared: String,
    pub epoch: usize,
    pub reach: NodeId,
    pub index: NodeId,
}

#[derive(Debug, Clone)]
pub struct ExecTrace {
    pub used_disjoint_srv_uav_premise: bool,
    pub append_sites: Vec<AppendSite>,
    pub uav_accesses: Vec<atomic::UavAccess>,
    pub thread_tag: String,
    pub thread_bounds_assertions: Vec<String>,
    pub tid_nodes: [NodeId; 3],
    pub shared_accesses: Vec<SharedAccessEvent>,
    pub buffer_accesses: Vec<BufferAccessEvent>,
    pub summarized_uavs: Vec<String>,
    pub(crate) quad_sites: Vec<wave::QuadSite>,
    pub(crate) summarized_shared: Vec<String>,
    pub(crate) break_iterations: Vec<NodeId>,
    pub(crate) vote_witnesses: Vec<(NodeId, NodeId)>,
    opaque_join_phis: Vec<String>,
    pub domain_hazards: Vec<DomainHazardEvent>,
    pub(crate) fp_orders: Vec<wave::FpProbe>,
    pub uniformity_sites: Vec<UniformitySiteEvent>,
    pub outputs: BTreeMap<String, ObservableOutput>,
    pub ever_discarded: NodeId,
    pub live_at_end: NodeId,
    pub opaque_nodes: Vec<OpaqueRef>,
    pub incomplete_control: Vec<OpaqueRef>,
    pub unknown_effects: Vec<OpaqueRef>,
    pub conditional_barriers: Vec<(usize, NodeId)>,
    pub conditional_barrier_iters: Vec<Vec<NodeId>>,
    pub dynamic_barriers: Vec<DynamicBarrierEvent>,
    pub pending_deep_loops: Vec<PendingDeepLoop>,
    pub sep_heap_stats: SepHeapReceiptStats,
    pub sep_heap: Option<SepHeap>,
    pub sliced_insts_skipped: usize,
    pub havoc_loops_abstracted: usize,
    pub budget_exhausted: bool,
}

impl ExecTrace {
    pub(crate) fn apply_host_premises(&self, vac: &mut VacuityChecked<Sat>) {
        if self.used_disjoint_srv_uav_premise {
            vac.require_host_premise("host premise: static SRV/UAV resource state disjointness (disjoint_static_srv_uav)");
        }
    }
}

#[derive(Clone)]
struct ResourceWrite {
    address: NodeId,
    active: NodeId,
    value: SymVal,
}

/// Record exact Boolean identities at the point where edge guards are built.
/// A partition is indexed by its oldest member. Every child is newer than
/// its base, so a descending walk folds inner splits before outer splits.
enum ReachRule {
    Partition { base: NodeId, siblings: Vec<NodeId> },
    Union,
}

pub struct CoreIrSymExec<'a> {
    bindings: StaticBindings,
    reach_rules: BTreeMap<NodeId, ReachRule>,
    pub ir: &'a CoreSsaIr,
    descriptors: Option<&'a DomainContract>,
    pub dag: &'a mut SmtDag,
    pub hw_fp: HardwareFpLowering,
    pub side: String,
    pub thread_tag: String,
    pub max_loop_unroll: usize,
    pub enable_sep_heap: bool,
    pub enable_barrier_perm: bool,
    pub enable_k_induction: bool,
    pub slice_target: SymExecSliceTarget,
    coi_slice: Option<CoiSlice>,
    nested_loop_steps_used: usize,
    nested_loop_step_budget: usize,
    in_havoc_region: bool,
    pub sep_heap: SepHeap,
    val_footprints: ValFootprintMap,
    epoch: usize,
    uav_epoch: usize,
    abstract_memory_history: bool,
    disjoint_static_srv_uav: bool,
    writes: ExternalWrites<'a>,
    loop_stack: Vec<ActiveLoopFrame>,
    static_barrier_ordinals: BTreeMap<(String, usize), usize>,
    cur_block_id: String,
    cur_inst_index: usize,
    pub vals: BTreeMap<String, SymVal>,
    pub shared_mem_state: BTreeMap<String, BTreeMap<u64, SymVal>>,
    resource_writes: BTreeMap<(String, Option<u32>), Vec<ResourceWrite>>,
    operand_lane: Option<usize>,
    prefixes: BTreeMap<String, wave::Prefix>,
    loop_wave: Option<LoopWave>,
    fmul_origins: BTreeMap<String, Vec<(NodeId, NodeId, u16, bool)>>,
    pub trace: ExecTrace,
}

struct LoopWave {
    header: String,
    counter: String,
    reach: NodeId,
    uniform: bool,
}

/// These integer identities hold for every active mask, including an
/// empty set of preceding lanes. Floating-point reductions stay separate.
fn wave_zero(
    dag: &mut SmtDag,
    op: WaveIntrinsic,
    args: &[ValueRef],
    ty: Option<&IrType>,
) -> Option<SymVal> {
    let [arg] = args else { return None };
    match (op, arg, ty?) {
        (
            WaveIntrinsic::Count | WaveIntrinsic::PrefixCount,
            ValueRef::ConstBool { value: false },
            IrType::Int { width: 32, .. },
        ) => Some(SymVal::Scalar(dag.lit_bv(0, 32))),
        (WaveIntrinsic::Ballot, ValueRef::ConstBool { value: false }, ty) => {
            let word = |t: &IrType| matches!(t, IrType::Int { width: 32, .. });
            match ty {
                IrType::Vector { elem, len: 4 } if word(elem) => {}
                IrType::Struct { fields, .. } if fields.len() == 4 && fields.iter().all(word) => {}
                _ => return None,
            }
            Some(SymVal::Composite(vec![
                SymVal::Scalar(dag.lit_bv(0, 32));
                4
            ]))
        }
        (
            WaveIntrinsic::Sum | WaveIntrinsic::PrefixSum,
            ValueRef::ConstInt {
                value: 0, width, ..
            },
            IrType::Int { width: result, .. },
        ) if width == result && matches!(width, 32 | 64) => {
            Some(SymVal::Scalar(dag.lit_bv(0, *width)))
        }
        _ => None,
    }
}

/// Only immutable inputs, uniform coordinates and certified induction
/// values can establish uniformity without replaying a peer.
fn wave_uniform(
    ir: &CoreSsaIr,
    func: &IrFunction,
    v: &ValueRef,
    counter: Option<&str>,
    depth: u8,
) -> bool {
    let Some(fuel) = depth.checked_sub(1) else {
        return false;
    };
    let id = match v {
        ValueRef::ConstBool { .. } | ValueRef::ConstInt { .. } | ValueRef::ConstFloat { .. } => {
            return true
        }
        ValueRef::Undef { .. } => return false,
        ValueRef::Ssa { id } => id,
    };
    if counter == Some(id) {
        return true;
    }
    let Some(inst) = func
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .find(|i| i.result.as_ref() == Some(id))
    else {
        return false;
    };
    let uniform = |v| wave_uniform(ir, func, v, counter, fuel);
    match &inst.op {
        IrOp::ReadBuiltin {
            builtin: BuiltinKind::SubgroupSize,
            ..
        } => true,
        IrOp::ReadBuiltin {
            builtin: BuiltinKind::WorkgroupId | BuiltinKind::NumWorkgroups,
            ..
        } => ir.execution_model.stage == ShaderStage::Cs,
        IrOp::LoadResource {
            resource_id,
            index: ValueRef::ConstInt { width: 32, .. },
            ..
        } => ir.resource_by_id(resource_id).is_some_and(|r| {
            r.kind == ResourceKind::UniformBuffer
                && r.readable
                && !r.writable
                && r.element_count.is_none()
        }),
        IrOp::CompositeExtract { composite, .. } => uniform(composite),
        IrOp::Copy { src }
        | IrOp::Const { value: src }
        | IrOp::BitNot { src }
        | IrOp::LogicalNot { src } => uniform(src),
        IrOp::ICmp { lhs, rhs, .. }
        | IrOp::LogicalAnd { lhs, rhs }
        | IrOp::LogicalOr { lhs, rhs }
        | IrOp::IAdd { lhs, rhs }
        | IrOp::ISub { lhs, rhs }
        | IrOp::BitAnd { lhs, rhs }
        | IrOp::BitOr { lhs, rhs }
        | IrOp::BitXor { lhs, rhs }
        | IrOp::Shl { lhs, rhs }
        | IrOp::AShr { lhs, rhs }
        | IrOp::LShr { lhs, rhs }
        | IrOp::IMul { lhs, rhs } => uniform(lhs) && uniform(rhs),
        _ => false,
    }
}

impl CoreIrSymExec<'_> {
    fn uniform_loop(
        &self,
        func: &IrFunction,
        iv: crate::k_induction::Induction<'_>,
        initial: NodeId,
    ) -> bool {
        // Strides are constants or SubgroupSize by construction. Require
        // the entry predicate itself to have only wave-uniform inputs.
        if self.ir.execution_model.stage != ShaderStage::Cs
            || ![iv.init, iv.bound]
                .into_iter()
                .all(|v| wave_uniform(self.ir, func, v, None, 12))
        {
            return false;
        }
        let path = self.dag.collect_slice(&[initial]);
        path.opaque_refs.is_empty()
            && path.math_sites.is_empty()
            && path.free_consts.iter().all(|name| {
                name == "wave_is_64"
                    || name.starts_with("wg_id_")
                    || name.starts_with("num_workgroups_")
                    || name.starts_with("ubo_s")
            })
    }

    fn uniform_wave_identity(
        &self,
        op: Option<WaveIntrinsic>,
        args: &[ValueRef],
        func: &IrFunction,
    ) -> bool {
        let [arg] = args else { return false };
        let iv = self
            .loop_wave
            .as_ref()
            .filter(|c| c.uniform)
            .map(|c| c.counter.as_str());
        matches!(
            op,
            Some(
                WaveIntrinsic::ReadFirst
                    | WaveIntrinsic::And
                    | WaveIntrinsic::Or
                    | WaveIntrinsic::UMin
                    | WaveIntrinsic::UMax
                    | WaveIntrinsic::SMin
                    | WaveIntrinsic::SMax
                    | WaveIntrinsic::Any
                    | WaveIntrinsic::All
            )
        ) && wave_uniform(self.ir, func, arg, iv, 12)
    }
}

/// A balanced lookup over raw bits preserves signed zeros and NaN payloads.
/// The caller checks the complete index independently of the selected value.
fn table_bits(
    dag: &mut SmtDag,
    idx: NodeId,
    data: &[u32],
    start: usize,
    bits: u16,
) -> Option<NodeId> {
    let &first = data.first()?;
    if data.iter().all(|&v| v == first) {
        return Some(dag.lit_bv(u64::from(first), bits));
    }
    let mid = data.len() / 2;
    let pivot = start + mid;
    let low = table_bits(dag, idx, &data[..mid], start, bits)?;
    let high = table_bits(dag, idx, &data[mid..], pivot, bits)?;
    let SmtSort::Bv(width) = dag.sort_of(idx)? else {
        return None;
    };
    let limit = dag.lit_bv(pivot as u64, width);
    let before = dag.define(
        "table_before",
        SmtSort::Bool,
        format!("(bvult {} {})", dag.name(idx), dag.name(limit)),
        vec![idx, limit],
    );
    Some(dag.select(before, low, high, SmtSort::Bv(bits)))
}

// Local arrays are scalarized with exact strides in the DXIL frontend.
fn check_index(res: &ResourceDecl, index: &ValueRef, count: u64) -> bool {
    count > 0
        && !(res.kind == ResourceKind::Other
            && res.set_or_space == 99
            && matches!(index,ValueRef::ConstInt{value,width:32,..} if u64::from(*value as u32)<count))
}

fn pre_tested_loop(
    blocks: &BTreeMap<&str, &IrBlock>,
    header: &str,
    latch: &str,
    merge: &str,
) -> bool {
    blocks
        .get(header)
        .is_some_and(|b| b.terminator.targets().contains(&merge))
        && matches!(blocks.get(latch).map(|b| &b.terminator),
            Some(IrTerminator::Branch { target }) if target == header)
}

// Generic induction handles pre-tested, statically bounded buffer accesses.
// It cannot replace a missing post-test frame or summarize a resource atomic.
fn unsupported_deferred_write(ir: &CoreSsaIr, op: &IrOp, pre_test: bool) -> bool {
    match op {
        IrOp::DxilResourceAtomic { .. } | IrOp::AtomicResource { .. } => true,
        IrOp::StoreResource { resource_id, .. } => ir.resource_by_id(resource_id).is_none_or(|r| {
            !(r.kind == ResourceKind::Other && r.set_or_space == 99)
                && (!pre_test || r.element_count.is_none_or(|n| n == 0))
        }),
        _ => false,
    }
}

/// Inspect the whole module, including writes outside the current dependency
/// slice. Private scalarized arrays never alias an external binding.
#[derive(Default)]
struct ExternalWrites<'a> {
    ids: BTreeSet<&'a str>,
    has_resource_atomic: bool,
}

impl<'a> ExternalWrites<'a> {
    fn collect(ir: &'a CoreSsaIr) -> Self {
        let mut writes = Self::default();
        for inst in ir
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.instructions)
        {
            let (id, atomic) = match &inst.op {
                IrOp::StoreResource { resource_id, .. } => (resource_id, false),
                IrOp::DxilResourceAtomic { resource_id, .. }
                | IrOp::AtomicResource { resource_id, .. } => (resource_id, true),
                _ => continue,
            };
            if !ir.resource_by_id(id).is_some_and(local_array) {
                writes.ids.insert(id);
                writes.has_resource_atomic |= atomic;
            }
        }
        writes
    }
}

fn local_array(r: &ResourceDecl) -> bool {
    r.kind == ResourceKind::Other && r.set_or_space == 99
}

pub(crate) fn static_srv(r: &ResourceDecl) -> bool {
    r.readable
        && !r.writable
        && !local_array(r)
        && matches!(
            r.kind,
            ResourceKind::RawBufferSrv
                | ResourceKind::StructuredBufferSrv
                | ResourceKind::SampledImage
                | ResourceKind::Other
        )
}

impl CoreIrSymExec<'_> {
    fn all_writes_are_uavs(&self) -> bool {
        self.writes.ids.iter().all(|id| {
            self.ir.resource_by_id(id).is_some_and(|r| {
                r.writable
                    && matches!(
                        r.kind,
                        ResourceKind::StorageBuffer
                            | ResourceKind::StructuredBufferUav
                            | ResourceKind::RawBufferUav
                            | ResourceKind::StorageImage
                    )
            })
        })
    }

    fn static_srv_disjoint_from_writes(&self, res: &ResourceDecl) -> bool {
        self.disjoint_static_srv_uav
            && static_srv(res)
            && !self.writes.ids.contains(res.id.as_str())
            && self.all_writes_are_uavs()
            && self.compatible_srv_snapshot(res)
    }

    fn uniform_disjoint_from_writes(&self, res: &ResourceDecl) -> bool {
        self.disjoint_static_srv_uav
            && matches!(
                res.kind,
                ResourceKind::UniformBuffer | ResourceKind::PushConstant
            )
            && !self.writes.ids.contains(res.id.as_str())
            && self.all_writes_are_uavs()
            && self.compatible_srv_snapshot(res)
    }

    // The premise cannot override concrete storage identity. In particular
    // an unclassified view of the same allocation could be a writer.
    fn compatible_srv_snapshot(&self, res: &ResourceDecl) -> bool {
        let Some(heap) = self.descriptors.and_then(|dc| dc.resource_heap.as_ref()) else {
            return true;
        };
        if heap.async_replacement || !heap.synchronized {
            return false;
        }
        for src in heap
            .slots
            .iter()
            .filter(|s| self.bindings.slot(&res.id) == Some(s.slot))
        {
            if !src.initialized
                || src.view_kind != DescriptorView::SRV
                || src.writable
                || src.allocation_id.trim().is_empty()
            {
                return false;
            }
            for other in heap.slots.iter().filter(|s| s.slot != src.slot) {
                let id = self.bindings.resource_id(other.slot);
                let writer = id.is_some_and(|id| self.writes.ids.contains(id));
                if writer
                    && (!other.initialized
                        || !other.writable
                        || other.view_kind != DescriptorView::UAV)
                {
                    return false;
                }
                if other.allocation_id.trim().is_empty() {
                    return false;
                }
                if other.allocation_id == src.allocation_id {
                    let known_reader = id
                        .and_then(|id| self.ir.resource_by_id(id))
                        .is_some_and(static_srv);
                    if writer || other.writable || !known_reader {
                        return false;
                    }
                }
            }
        }
        true
    }

    // In distinct-buffer witness mode, never override an explicit resource_heap
    // snapshot that places this external buffer on the same allocation as a writer.
    fn compatible_distinct_witness(&self, res: &ResourceDecl) -> bool {
        let Some(heap) = self.descriptors.and_then(|dc| dc.resource_heap.as_ref()) else {
            return true;
        };
        if heap.async_replacement || !heap.synchronized {
            return false;
        }
        for src in heap
            .slots
            .iter()
            .filter(|s| self.bindings.slot(&res.id) == Some(s.slot))
        {
            if !src.initialized || src.allocation_id.trim().is_empty() {
                return false;
            }
            for other in heap.slots.iter().filter(|s| s.slot != src.slot) {
                if other.allocation_id.trim().is_empty() {
                    return false;
                }
                if other.allocation_id == src.allocation_id {
                    let id = self.bindings.resource_id(other.slot);
                    let writer = id.is_some_and(|id| self.writes.ids.contains(id));
                    let known_reader = id
                        .and_then(|id| self.ir.resource_by_id(id))
                        .is_some_and(static_srv);
                    if writer || other.writable || !known_reader {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// A SAT-only witness can choose separate allocations without assuming
    /// them for proofs. Neither path can bypass a direct or summarized write.
    fn initial_srv_available(&mut self, res: &ResourceDecl) -> bool {
        if !static_srv(res)
            || self.trace.summarized_uavs.contains(&res.id)
            || self.writes.ids.contains(res.id.as_str())
        {
            return false;
        }
        if self.writes.ids.is_empty() {
            return true;
        }
        if self.sep_heap.distinct_witness() {
            return self.compatible_srv_snapshot(res);
        }
        if self.static_srv_disjoint_from_writes(res) {
            self.trace.used_disjoint_srv_uav_premise = true;
            return true;
        }
        false
    }
}

impl<'a> CoreIrSymExec<'a> {
    pub fn execute_entry(
        ir: &'a CoreSsaIr,
        dag: &'a mut SmtDag,
        side: &str,
        thread_tag: &str,
        max_loop_unroll: usize,
    ) -> ExecTrace {
        Self::execute_entry_with_flags(ir, dag, side, thread_tag, max_loop_unroll, false)
    }

    pub fn execute_entry_with_flags(
        ir: &'a CoreSsaIr,
        dag: &'a mut SmtDag,
        side: &str,
        thread_tag: &str,
        max_loop_unroll: usize,
        enable_sep_heap: bool,
    ) -> ExecTrace {
        Self::execute_entry_with_options(
            ir,
            dag,
            side,
            thread_tag,
            max_loop_unroll,
            enable_sep_heap,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_entry_with_options(
        ir: &'a CoreSsaIr,
        dag: &'a mut SmtDag,
        side: &str,
        thread_tag: &str,
        max_loop_unroll: usize,
        enable_sep_heap: bool,
        enable_barrier_perm: bool,
        enable_k_induction: bool,
    ) -> ExecTrace {
        Self::execute_entry_with_slice(
            ir,
            dag,
            side,
            thread_tag,
            max_loop_unroll,
            enable_sep_heap,
            enable_barrier_perm,
            enable_k_induction,
            SymExecSliceTarget::Full,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_entry_with_slice(
        ir: &'a CoreSsaIr,
        dag: &'a mut SmtDag,
        side: &str,
        thread_tag: &str,
        max_loop_unroll: usize,
        enable_sep_heap: bool,
        enable_barrier_perm: bool,
        enable_k_induction: bool,
        slice_target: SymExecSliceTarget,
    ) -> ExecTrace {
        let heap = if enable_sep_heap {
            SepHeap::new()
        } else {
            SepHeap::default()
        };
        Self::execute_entry_with_heap(
            ir,
            dag,
            side,
            thread_tag,
            max_loop_unroll,
            EngineFeatureFlags {
                enable_sep_heap,
                enable_barrier_perm,
                enable_k_induction,
                ..Default::default()
            },
            slice_target,
            heap,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_entry_with_heap(
        ir: &'a CoreSsaIr,
        dag: &'a mut SmtDag,
        side: &str,
        thread_tag: &str,
        max_loop_unroll: usize,
        flags: EngineFeatureFlags,
        slice_target: SymExecSliceTarget,
        heap: SepHeap,
        descriptors: Option<&'a DomainContract>,
    ) -> ExecTrace {
        let EngineFeatureFlags {
            enable_sep_heap,
            enable_barrier_perm,
            enable_k_induction,
            ..
        } = flags;
        let suf = if thread_tag.is_empty() {
            String::new()
        } else {
            format!("_{thread_tag}")
        };
        if let Some(snapshot) = descriptors.and_then(|dc| dc.resource_heap.as_ref()) {
            for name in snapshot
                .slots
                .iter()
                .filter_map(|s| s.byte_length_symbol.as_deref())
            {
                dag.declare_host_bv32(sanitize_smt_ident(name));
            }
        }
        let tid_x = dag.declare_const(format!("tid_x{suf}"), SmtSort::Bv(32));
        let tid_y = dag.declare_const(format!("tid_y{suf}"), SmtSort::Bv(32));
        let tid_z = dag.declare_const(format!("tid_z{suf}"), SmtSort::Bv(32));

        let mut thread_bounds_assertions = Vec::new();
        let (tx_name, ty_name, tz_name) = (dag.name(tid_x), dag.name(tid_y), dag.name(tid_z));
        if let Some([lx, ly, lz]) = ir.execution_model.local_size {
            thread_bounds_assertions.push(format!("(bvult {tx_name} #x{lx:08x})"));
            thread_bounds_assertions.push(format!("(bvult {ty_name} #x{ly:08x})"));
            thread_bounds_assertions.push(format!("(bvult {tz_name} #x{lz:08x})"));
        } else {
            thread_bounds_assertions.push(format!("(bvult {tx_name} #x00000400)"));
            thread_bounds_assertions.push(format!("(bvult {ty_name} #x00000001)"));
            thread_bounds_assertions.push(format!("(bvult {tz_name} #x00000001)"));
        }

        let init_false = dag.lit_bool(false);
        let init_true = dag.lit_bool(true);
        let hw_fp = HardwareFpLowering::new(ir.execution_model.fp_model.clone());
        let static_barrier_ordinals = if enable_barrier_perm || enable_k_induction {
            enumerate_static_barriers(ir)
                .into_iter()
                .map(|s| ((s.block_id, s.inst_index), s.static_ordinal))
                .collect()
        } else {
            BTreeMap::new()
        };
        let mut exec = Self {
            ir,
            dag,
            hw_fp,
            descriptors,
            bindings: descriptors
                .and_then(|dc| dc.resource_heap.as_ref())
                .map(|heap| ir.static_bindings(heap))
                .unwrap_or_default(),
            disjoint_static_srv_uav: flags.disjoint_static_srv_uav
                || descriptors.and_then(|dc| dc.disjoint_static_srv_uav) == Some(true),
            side: side.to_string(),
            thread_tag: thread_tag.to_string(),
            max_loop_unroll,
            enable_sep_heap,
            enable_barrier_perm,
            enable_k_induction,
            slice_target,
            coi_slice: None,
            nested_loop_steps_used: 0,
            nested_loop_step_budget: DEFAULT_NESTED_LOOP_STEP_BUDGET,
            in_havoc_region: false,
            sep_heap: heap,
            val_footprints: ValFootprintMap::new(),
            epoch: 0,
            uav_epoch: 0,
            abstract_memory_history: false,
            writes: ExternalWrites::collect(ir),
            loop_stack: Vec::new(),
            static_barrier_ordinals,
            cur_block_id: String::new(),
            cur_inst_index: 0,
            vals: BTreeMap::new(),
            shared_mem_state: BTreeMap::new(),
            reach_rules: BTreeMap::new(),
            resource_writes: BTreeMap::new(),
            prefixes: BTreeMap::new(),
            loop_wave: None,
            operand_lane: None,
            fmul_origins: BTreeMap::new(),
            trace: ExecTrace {
                used_disjoint_srv_uav_premise: false,
                thread_tag: thread_tag.to_string(),
                thread_bounds_assertions,
                tid_nodes: [tid_x, tid_y, tid_z],
                append_sites: Vec::new(),
                uav_accesses: Vec::new(),
                shared_accesses: Vec::new(),
                buffer_accesses: Vec::new(),
                summarized_uavs: Vec::new(),
                quad_sites: Vec::new(),
                summarized_shared: Vec::new(),
                break_iterations: Vec::new(),
                vote_witnesses: Vec::new(),
                opaque_join_phis: Vec::new(),
                domain_hazards: Vec::new(),
                fp_orders: Vec::new(),
                uniformity_sites: Vec::new(),
                outputs: BTreeMap::new(),
                ever_discarded: init_false,
                live_at_end: init_true,
                opaque_nodes: Vec::new(),
                incomplete_control: Vec::new(),
                unknown_effects: Vec::new(),
                conditional_barriers: Vec::new(),
                conditional_barrier_iters: Vec::new(),
                dynamic_barriers: Vec::new(),
                pending_deep_loops: Vec::new(),
                sep_heap_stats: if enable_sep_heap {
                    SepHeapReceiptStats::enabled_empty()
                } else {
                    SepHeapReceiptStats::disabled()
                },
                sep_heap: None,
                sliced_insts_skipped: 0,
                havoc_loops_abstracted: 0,
                budget_exhausted: false,
            },
        };

        if descriptors.is_some_and(|dc| {
            dc.validate_heaps().is_err()
                || dc
                    .resource_heap
                    .as_ref()
                    .is_some_and(|heap| !exec.bindings.consistent(heap))
        }) {
            exec.trace.incomplete_control.push(OpaqueRef {
                node: ir.unit_id.clone(),
                op_name: "static binding".into(),
                reason: "invalid, ambiguous or unresolved static resource binding".into(),
            });
        } else if ir.execution_model.stage == ShaderStage::Cs
            && ir
                .execution_model
                .local_size
                .is_none_or(|size| size.contains(&0))
        {
            exec.trace.incomplete_control.push(OpaqueRef {
                node: ir.unit_id.clone(),
                op_name: "workgroup_size".into(),
                reason: "physical compute workgroup dimensions are not fixed".into(),
            });
        } else if let Some(entry) = ir.entry_function() {
            let entry_true = exec.dag.lit_bool(true);
            exec.exec_function(entry, &[], entry_true, 0, true);
        }
        let live = exec.trace.live_at_end;
        for output in exec.trace.outputs.values_mut() {
            let written = output.after_discard_node;
            let expr = format!("(and {} {})", exec.dag.name(written), exec.dag.name(live));
            output.after_discard_node =
                exec.dag
                    .define("live_output", SmtSort::Bool, expr, vec![written, live]);
        }
        exec.check_budget_or_deadline(&ir.unit_id);
        if exec.enable_sep_heap {
            exec.trace.sep_heap_stats = exec.sep_heap.stats.clone();
            exec.trace.sep_heap = Some(exec.sep_heap);
        }
        exec.trace
    }

    fn check_budget_or_deadline(&mut self, site: &str) -> bool {
        if self.trace.budget_exhausted {
            return true;
        }
        if self.dag.is_budget_exhausted() {
            self.trace.budget_exhausted = true;
            self.trace.incomplete_control.push(OpaqueRef {
                node: site.to_string(),
                op_name: "dag_node_budget".into(),
                reason: format!(
                    "symbolic DAG node budget ({}) exceeded",
                    self.dag.max_nodes()
                ),
            });
            return true;
        }
        if sv_smt::job_deadline_expired() {
            self.trace.budget_exhausted = true;
            self.trace.incomplete_control.push(OpaqueRef {
                node: site.to_string(),
                op_name: "job_deadline".into(),
                reason: "per-job wall-clock deadline expired during symbolic execution".into(),
            });
            return true;
        }
        false
    }

    fn exec_function(
        &mut self,
        func: &IrFunction,
        arg_vals: &[SymVal],
        entry_reach: NodeId,
        call_depth: usize,
        all_invocations: bool,
    ) -> Option<SymVal> {
        if self.check_budget_or_deadline(&func.id) {
            return None;
        }
        if call_depth > 8 || func.blocks.is_empty() {
            self.trace.incomplete_control.push(OpaqueRef {
                node: func.id.clone(),
                op_name: "call".into(),
                reason: "call depth or body unavailable".into(),
            });
            return None;
        }
        if call_depth == 0 && self.slice_target != SymExecSliceTarget::Full {
            self.coi_slice = compute_coi_slice(
                func,
                self.ir,
                self.slice_target,
                &self.bindings,
                self.enable_sep_heap,
                self.enable_k_induction.then_some(self.max_loop_unroll),
            );
        }
        for (p, v) in func.params.iter().zip(arg_vals.iter()) {
            self.vals.insert(p.id.clone(), v.clone());
        }

        let block_map: BTreeMap<&str, &IrBlock> =
            func.blocks.iter().map(|b| (b.id.as_str(), b)).collect();
        let mut block_order: Vec<&str> = func.blocks.iter().map(|b| b.id.as_str()).collect();
        if let Some(first) = func.blocks.first() {
            block_order = compute_rpo(first.id.as_str(), &block_map);
        }

        let mut edge_reach: BTreeMap<(&str, &str), NodeId> = BTreeMap::new();
        let mut block_reach: BTreeMap<&str, NodeId> = BTreeMap::new();
        let entry_id = func.blocks[0].id.as_str();
        block_reach.insert(entry_id, entry_reach);

        // A bypassable barrier orders only the threads that actually execute it.
        let mandatory = |id: &str| {
            if !all_invocations {
                return false;
            }
            let mut pending = vec![entry_id];
            let mut visited = BTreeSet::new();
            while let Some(at) = pending.pop() {
                if at == id || !visited.insert(at) {
                    continue;
                }
                let next = block_map[at].terminator.targets();
                if next.is_empty() {
                    return false;
                }
                pending.extend(next);
            }
            true
        };
        let mut ret_val: Option<SymVal> = None;

        let mut executed = BTreeSet::new();
        for &bid in &block_order {
            if self.check_budget_or_deadline(bid) {
                return None;
            }
            if !executed.insert(bid) {
                continue;
            }
            let uniform_block = mandatory(bid);
            let blk = block_map[bid];
            if let Some(StructuredControl::LoopMerge {
                merge_block,
                continue_block,
                ..
            }) = &blk.structured_control
            {
                if self.enable_barrier_perm
                    || self.enable_k_induction
                    || crate::k_induction::certificate(self.ir, func, blk).is_some()
                {
                    let ok = self.exec_structured_loop(
                        func,
                        bid,
                        merge_block,
                        continue_block,
                        &block_map,
                        &block_order,
                        entry_id,
                        entry_reach,
                        uniform_block,
                        &mut edge_reach,
                        &mut block_reach,
                        &mut executed,
                        call_depth,
                    );
                    if !ok {
                        return None;
                    }
                    continue;
                }
                let shape = counted_loop(
                    blk,
                    &block_map,
                    merge_block,
                    continue_block,
                    self.max_loop_unroll,
                );
                let Some((trips, body)) = shape else {
                    self.trace.incomplete_control.push(OpaqueRef {
                        node: bid.into(),
                        op_name: "loop".into(),
                        reason: "iteration coverage not established".into(),
                    });
                    return None;
                };
                executed.extend(body.iter().copied());
                let initial =
                    self.compute_block_reach(bid, entry_id, entry_reach, &edge_reach, &block_reach);
                let preheader_edges: Vec<_> = edge_reach
                    .keys()
                    .filter(|(_, dst)| *dst == bid)
                    .copied()
                    .collect();
                for iter in 0..=trips {
                    if self.check_budget_or_deadline(bid) {
                        return None;
                    }
                    let reach = if iter == 0 {
                        initial
                    } else {
                        edge_reach[&(continue_block.as_str(), bid)]
                    };
                    self.exec_block(func, blk, reach, uniform_block, &mut edge_reach, call_depth);
                    if iter == trips {
                        break;
                    }
                    for &id in &body {
                        let reach = self.compute_block_reach(
                            id,
                            entry_id,
                            entry_reach,
                            &edge_reach,
                            &block_reach,
                        );
                        self.exec_block(
                            func,
                            block_map[id],
                            reach,
                            uniform_block,
                            &mut edge_reach,
                            call_depth,
                        );
                    }
                    for edge in &preheader_edges {
                        edge_reach.remove(edge);
                    }
                }
                continue;
            }
            let reach =
                self.compute_block_reach(bid, entry_id, entry_reach, &edge_reach, &block_reach);
            block_reach.insert(bid, reach);
            if let Some(rv) =
                self.exec_block(func, blk, reach, uniform_block, &mut edge_reach, call_depth)
            {
                let alive_ret = self.active_reach(reach);
                ret_val = Some(match ret_val {
                    Some(prev) => self.select_sym(alive_ret, &rv, &prev),
                    None => rv,
                });
            }
        }

        // Compute live_at_end = not ever_discarded
        let ever = self.trace.ever_discarded;
        let expr = format!("(not {})", self.dag.name(ever));
        let not_disc = self.dag.define("not_disc", SmtSort::Bool, expr, vec![ever]);
        self.trace.live_at_end = not_disc;
        ret_val
    }

    fn write_output(&mut self, mut new: ObservableOutput) {
        if let Some(prev) = self.trace.outputs.remove(&new.key) {
            new.val = self.select_sym(new.after_discard_node, &new.val, &prev.val);
            let expr = format!(
                "(or {} {})",
                self.dag.name(new.after_discard_node),
                self.dag.name(prev.after_discard_node)
            );
            new.after_discard_node = self.dag.define(
                "written",
                SmtSort::Bool,
                expr,
                vec![new.after_discard_node, prev.after_discard_node],
            );
        }
        self.trace.outputs.insert(new.key.clone(), new);
    }

    fn compute_block_reach<'b>(
        &mut self,
        bid: &'b str,
        entry_id: &'b str,
        entry_reach: NodeId,
        edge_reach: &BTreeMap<(&'b str, &'b str), NodeId>,
        block_reach: &BTreeMap<&'b str, NodeId>,
    ) -> NodeId {
        let mut incoming: Vec<NodeId> = edge_reach
            .iter()
            .filter(|((_, dst), _)| *dst == bid)
            .map(|(_, &r)| r)
            .collect();
        if bid == entry_id {
            incoming.push(entry_reach);
        }
        if incoming.is_empty() {
            return block_reach
                .get(bid)
                .copied()
                .unwrap_or_else(|| self.dag.lit_bool(false));
        }
        if let Some(reach) = self.reconverged_reach(&incoming) {
            return reach;
        }
        incoming.sort_unstable();
        incoming.dedup();
        let expr = sv_ir::smt_expr::or(incoming.iter().map(|&n| self.dag.name(n).to_owned()));
        let merge = self.dag.define("breach", SmtSort::Bool, expr, incoming);
        self.reach_rules.insert(merge, ReachRule::Union);
        merge
    }

    fn exec_block<'b>(
        &mut self,
        func: &IrFunction,
        blk: &'b IrBlock,
        reach: NodeId,
        all_invocations: bool,
        edge_reach: &mut BTreeMap<(&'b str, &'b str), NodeId>,
        call_depth: usize,
    ) -> Option<SymVal> {
        if self.check_budget_or_deadline(&blk.id) {
            return None;
        }
        // 1. Evaluate Phi nodes using incoming edge reachability (COI-filtered at entry depth)
        let mut phis = Vec::with_capacity(blk.phis.len());
        for phi in &blk.phis {
            if call_depth == 0 {
                if let Some(coi) = self.coi_slice.as_ref() {
                    if !coi.needed_ssa.contains(&phi.result) {
                        self.trace.sliced_insts_skipped =
                            self.trace.sliced_insts_skipped.saturating_add(1);
                        continue;
                    }
                }
            }
            if self.trace.opaque_join_phis.contains(&phi.result) {
                let name = self.dag.fresh_name("break_join");
                phis.push((
                    phi.result.clone(),
                    self.symbolic_memory_value(&name, Some(&phi.ty), &[], true),
                ));
            } else if let Some(v) = self.eval_phi(phi, &blk.id, edge_reach) {
                phis.push((phi.result.clone(), v));
            }
        }
        if self.enable_sep_heap {
            for phi in &blk.phis {
                if call_depth == 0 {
                    if let Some(coi) = self.coi_slice.as_ref() {
                        if !coi.needed_ssa.contains(&phi.result) {
                            continue;
                        }
                    }
                }
                let ssa_refs: Vec<&str> = phi
                    .incomings
                    .iter()
                    .filter_map(|inc| match &inc.value {
                        ValueRef::Ssa { id } => Some(id.as_str()),
                        _ => None,
                    })
                    .collect();
                let merged = self.val_footprints.union_keys(ssa_refs);
                self.val_footprints.record(phi.result.clone(), merged);
            }
        }
        self.vals.extend(phis);

        self.exec_block_body_and_terminator(
            func,
            blk,
            reach,
            all_invocations,
            edge_reach,
            call_depth,
        )
    }

    fn exec_block_body_and_terminator<'b>(
        &mut self,
        func: &IrFunction,
        blk: &'b IrBlock,
        reach: NodeId,
        all_invocations: bool,
        edge_reach: &mut BTreeMap<(&'b str, &'b str), NodeId>,
        call_depth: usize,
    ) -> Option<SymVal> {
        if self.check_budget_or_deadline(&blk.id) {
            return None;
        }
        let coi_block_idx = if call_depth == 0 {
            self.coi_slice
                .as_ref()
                .and_then(|coi| coi.block_indices.get(&blk.id).copied())
        } else {
            None
        };
        // 2. Execute instructions (COI-filtered at entry depth)
        if self.enable_barrier_perm || self.enable_k_induction {
            self.cur_block_id = blk.id.clone();
        }
        for (inst_idx, inst) in blk.instructions.iter().enumerate() {
            if let Some(bi) = coi_block_idx {
                if self
                    .coi_slice
                    .as_ref()
                    .is_some_and(|coi| !coi.needed_insts.contains(&(bi, inst_idx)))
                {
                    self.trace.sliced_insts_skipped =
                        self.trace.sliced_insts_skipped.saturating_add(1);
                    continue;
                }
            }
            if self.check_budget_or_deadline(&blk.id) {
                return None;
            }
            if self.enable_barrier_perm
                || self.enable_k_induction
                || matches!(inst.op, IrOp::WaveOp { .. })
            {
                self.cur_block_id.clone_from(&blk.id);
                self.cur_inst_index = inst_idx;
            }
            self.exec_inst(func, inst, reach, all_invocations, call_depth);
        }

        // 3. Execute terminator & propagate edge reachability
        let alive = self.active_reach(reach);
        let skip_branch_cond = coi_block_idx.is_some_and(|bi| {
            self.coi_slice
                .as_ref()
                .is_some_and(|coi| !coi.needed_terminators.contains(&bi))
        });
        match &blk.terminator {
            IrTerminator::Return { value } => {
                if call_depth == 0 && self.coi_slice.is_some() {
                    None
                } else {
                    value.as_ref().map(|v| self.eval_val_ref(v, None))
                }
            }
            IrTerminator::Branch { target } => {
                edge_reach.insert((blk.id.as_str(), target.as_str()), alive);
                None
            }
            IrTerminator::CondBranch {
                cond,
                true_target,
                false_target,
            } => {
                if skip_branch_cond {
                    edge_reach.insert((blk.id.as_str(), true_target.as_str()), alive);
                    if false_target != true_target {
                        edge_reach.insert((blk.id.as_str(), false_target.as_str()), alive);
                    }
                    return None;
                }
                if true_target == false_target {
                    edge_reach.insert((&blk.id, true_target), alive);
                    return None;
                }
                let c_node = self.eval_bool(cond);
                self.atomic_dependency(c_node);
                let tr_expr = format!("(and {} {})", self.dag.name(alive), self.dag.name(c_node));
                let tr = self
                    .dag
                    .define("br_t", SmtSort::Bool, tr_expr, vec![alive, c_node]);
                let fr_expr = format!(
                    "(and {} (not {}))",
                    self.dag.name(alive),
                    self.dag.name(c_node)
                );
                let fr = self
                    .dag
                    .define("br_f", SmtSort::Bool, fr_expr, vec![alive, c_node]);
                self.record_partition(alive, vec![tr, fr]);
                edge_reach.insert((blk.id.as_str(), true_target.as_str()), tr);
                edge_reach.insert((blk.id.as_str(), false_target.as_str()), fr);
                None
            }
            IrTerminator::Switch {
                selector,
                default_target,
                cases,
            } => {
                if skip_branch_cond {
                    edge_reach.insert((blk.id.as_str(), default_target.as_str()), alive);
                    for (_, tgt) in cases {
                        edge_reach.insert((blk.id.as_str(), tgt.as_str()), alive);
                    }
                    return None;
                }
                let sel = self.eval_val_ref(selector, None);
                let typed = match &sel {
                    SymVal::Scalar(node) => self.dag.sort_of(*node).and_then(|sort| match sort {
                        SmtSort::Bv(w) => Some((*node, w)),
                        _ => None,
                    }),
                    SymVal::Composite(_) => None,
                };
                let (sel_node, w) = typed.unwrap_or_else(|| {
                    let mut deps = Vec::new();
                    sel.flatten_scalars(&mut deps);
                    let node = self.dag.declare_opaque(
                        "switch_selector",
                        SmtSort::Bv(32),
                        "switch selector",
                        "expected a scalar integer",
                        deps,
                    );
                    (node, 32)
                });
                self.atomic_dependency(sel_node);
                let mut not_cases = Vec::new();
                let mut not_deps = vec![alive, sel_node];
                let mut paths: BTreeMap<&str, Vec<NodeId>> = BTreeMap::new();
                for (cval, tgt) in cases {
                    let lit = self.dag.lit_bv(*cval as u64, w);
                    let eq_expr = format!("(= {} {})", self.dag.name(sel_node), self.dag.name(lit));
                    let eq = self
                        .dag
                        .define("sw_eq", SmtSort::Bool, eq_expr, vec![sel_node, lit]);
                    let cr_expr = format!("(and {} {})", self.dag.name(alive), self.dag.name(eq));
                    let cr = self
                        .dag
                        .define("sw_r", SmtSort::Bool, cr_expr, vec![alive, eq]);
                    not_cases.push(format!("(not {})", self.dag.name(eq)));
                    not_deps.push(eq);
                    paths.entry(tgt.as_str()).or_default().push(cr);
                }
                let def_r = if not_cases.is_empty() {
                    alive
                } else {
                    let expr = format!("(and {} {})", self.dag.name(alive), not_cases.join(" "));
                    self.dag.define("sw_def", SmtSort::Bool, expr, not_deps)
                };
                paths
                    .entry(default_target.as_str())
                    .or_default()
                    .push(def_r);
                // Several cases (even the default) can share one CFG edge.
                if paths.len() == 1 {
                    edge_reach.insert((&blk.id, default_target), alive);
                    return None;
                }
                let mut partition = Vec::with_capacity(paths.len());
                for (target, reaches) in paths {
                    let combined = if let [only] = reaches.as_slice() {
                        *only
                    } else {
                        let expr = sv_ir::smt_expr::or(
                            reaches.iter().map(|&n| self.dag.name(n).to_owned()),
                        );
                        self.dag
                            .define("switch_paths", SmtSort::Bool, expr, reaches)
                    };
                    partition.push(combined);
                    edge_reach.insert((blk.id.as_str(), target), combined);
                }
                self.record_partition(alive, partition);
                None
            }
            IrTerminator::Kill => {
                self.record_discard(reach, None);
                None
            }
            IrTerminator::Unreachable => None,
        }
    }

    fn record_partition(&mut self, base: NodeId, mut guards: Vec<NodeId>) {
        guards.sort_unstable();
        guards.dedup();
        if guards.len() > 1 && guards[0] > base {
            let first = guards.swap_remove(0);
            self.reach_rules.insert(
                first,
                ReachRule::Partition {
                    base,
                    siblings: guards,
                },
            );
        }
    }

    /// Fold only complete partitions. A return removes an edge and a discard
    /// changes its guard. Neither can supply the missing original guard.
    /// Keep the original edge map for PHIs, including at a complete merge.
    fn reconverged_reach(&self, incoming: &[NodeId]) -> Option<NodeId> {
        if let [only] = incoming {
            return Some(*only);
        }
        let mut active: BTreeSet<_> = incoming.iter().copied().collect();
        let mut work = active.clone();
        while active.len() > 1 {
            let node = work.pop_last()?;
            match self.reach_rules.get(&node) {
                Some(ReachRule::Partition { base, siblings })
                    if siblings.iter().all(|s| active.contains(s)) =>
                {
                    active.remove(&node);
                    for s in siblings {
                        active.remove(s);
                    }
                    if active.insert(*base) {
                        work.insert(*base);
                    }
                }
                Some(ReachRule::Union) => {
                    // A subset of switch destinations may have joined earlier.
                    active.remove(&node);
                    for &n in &self.dag.node(node)?.deps {
                        if active.insert(n) {
                            work.insert(n);
                        }
                    }
                }
                _ => {}
            }
        }
        active.pop_first()
    }

    fn active_reach(&mut self, reach: NodeId) -> NodeId {
        let ever = self.trace.ever_discarded;
        if self.dag.node(ever).is_some_and(|node| {
            node.deps.is_empty()
                && matches!(&node.kind, DagNodeKind::Def { expr } if expr == "false")
        }) {
            return reach;
        }
        let expr = format!(
            "(and {} (not {}))",
            self.dag.name(reach),
            self.dag.name(ever)
        );
        self.dag
            .define("alive", SmtSort::Bool, expr, vec![reach, ever])
    }

    fn record_discard(&mut self, reach: NodeId, cond: Option<NodeId>) {
        let trig = if let Some(c) = cond {
            let expr = format!("(and {} {})", self.dag.name(reach), self.dag.name(c));
            self.dag
                .define("disc_c", SmtSort::Bool, expr, vec![reach, c])
        } else {
            reach
        };
        let ever = self.trace.ever_discarded;
        let expr = format!("(or {} {})", self.dag.name(ever), self.dag.name(trig));
        let next = self
            .dag
            .define("ever_disc", SmtSort::Bool, expr, vec![ever, trig]);
        self.trace.ever_discarded = next;
    }

    fn eval_phi(
        &mut self,
        phi: &PhiNode,
        cur_bid: &str,
        edge_reach: &BTreeMap<(&str, &str), NodeId>,
    ) -> Option<SymVal> {
        let mut active: Vec<(NodeId, SymVal)> = Vec::new();
        for inc in &phi.incomings {
            if let Some(&er) = edge_reach.get(&(inc.block.as_str(), cur_bid)) {
                let v = self.eval_val_ref(&inc.value, Some(&phi.ty));
                active.push((er, v));
            }
        }
        if active.is_empty() {
            if let Some(first) = phi.incomings.first() {
                return Some(self.eval_val_ref(&first.value, Some(&phi.ty)));
            }
            return None;
        }
        let mut acc = active.pop()?.1;
        while let Some((cond, val)) = active.pop() {
            acc = self.select_sym(cond, &val, &acc);
        }
        Some(acc)
    }

    fn bitcast_symval(&mut self, sv: &SymVal, ty: Option<&IrType>) -> SymVal {
        match (sv, ty) {
            (SymVal::Composite(src), Some(IrType::Vector { elem, len }))
                if src.len() == *len as usize =>
            {
                SymVal::Composite(
                    src.iter()
                        .map(|v| self.bitcast_symval(v, Some(elem)))
                        .collect(),
                )
            }
            (
                SymVal::Scalar(node),
                Some(IrType::Int { .. } | IrType::Float { .. } | IrType::Bool),
            ) => {
                let dst = ir_type_to_sort(ty).unwrap_or(SmtSort::Bv(32));
                SymVal::Scalar(self.dag.bitcast(*node, dst))
            }
            _ => {
                let mut deps = Vec::new();
                sv.flatten_scalars(&mut deps);
                self.symbolic_memory_value("bitcast_shape", ty, &deps, true)
            }
        }
    }

    fn compare_integers(&mut self, pred: CmpPred, lhs: &SymVal, rhs: &SymVal) -> SymVal {
        if let (SymVal::Composite(a), SymVal::Composite(b)) = (lhs, rhs) {
            if a.len() == b.len() {
                return SymVal::Composite(
                    a.iter()
                        .zip(b)
                        .map(|(a, b)| self.compare_integers(pred, a, b))
                        .collect(),
                );
            }
        }
        let mut deps = Vec::new();
        lhs.flatten_scalars(&mut deps);
        rhs.flatten_scalars(&mut deps);
        let result = match (lhs, rhs) {
            (SymVal::Scalar(a), SymVal::Scalar(b)) => self.compare_integer_nodes(pred, *a, *b),
            _ => None,
        };
        SymVal::Scalar(result.unwrap_or_else(|| {
            self.dag.declare_opaque(
                "icmp_type",
                SmtSort::Bool,
                "integer_comparison",
                "incompatible operand types",
                deps,
            )
        }))
    }

    fn compare_integer_nodes(
        &mut self,
        pred: CmpPred,
        mut a: NodeId,
        mut b: NodeId,
    ) -> Option<NodeId> {
        let op = match pred {
            CmpPred::Eq => "=",
            CmpPred::Ne => "distinct",
            CmpPred::ULt => "bvult",
            CmpPred::ULe => "bvule",
            CmpPred::UGt => "bvugt",
            CmpPred::UGe => "bvuge",
            CmpPred::SLt => "bvslt",
            CmpPred::SLe => "bvsle",
            CmpPred::SGt => "bvsgt",
            CmpPred::SGe => "bvsge",
            _ => return None,
        };
        match (self.dag.sort_of(a)?, self.dag.sort_of(b)?) {
            (SmtSort::Bool, SmtSort::Bool) if matches!(pred, CmpPred::Eq | CmpPred::Ne) => {}
            (SmtSort::Bv(wa), SmtSort::Bv(wb)) => {
                // Synthetic array limits and lane indices can have different widths.
                let width = wa.max(wb);
                let ext = if matches!(
                    pred,
                    CmpPred::SLt | CmpPred::SLe | CmpPred::SGt | CmpPred::SGe
                ) {
                    "sign_extend"
                } else {
                    "zero_extend"
                };
                for (id, from) in [(&mut a, wa), (&mut b, wb)] {
                    if from < width {
                        let expr = format!("((_ {ext} {}) {})", width - from, self.dag.name(*id));
                        *id = self
                            .dag
                            .define("cmp_ext", SmtSort::Bv(width), expr, vec![*id]);
                    }
                }
            }
            _ => return None,
        }
        let expr = format!("({op} {} {})", self.dag.name(a), self.dag.name(b));
        Some(self.dag.define("icmp", SmtSort::Bool, expr, vec![a, b]))
    }

    fn loop_control_nodes(&mut self, coords: &[LoopCoordinate<'_>]) -> Vec<NodeId> {
        coords
            .iter()
            .map(|coord| match coord {
                LoopCoordinate::Phi(name) => self.vals.get(*name),
                LoopCoordinate::Unresolved => None,
            })
            .map(|value| match value {
                Some(SymVal::Scalar(id)) => *id,
                value => {
                    let mut deps = Vec::new();
                    if let Some(value) = value {
                        value.flatten_scalars(&mut deps);
                    }
                    self.dag.declare_opaque(
                        "loop_control",
                        SmtSort::Bv(32),
                        "loop_control",
                        "non-scalar or unresolved iteration coordinate",
                        deps,
                    )
                }
            })
            .collect()
    }

    fn select_with_mask(&mut self, mask: &SymVal, yes: &SymVal, no: &SymVal) -> SymVal {
        match (mask, yes, no) {
            (SymVal::Scalar(c), _, _) => {
                let cond = self.ensure_bool(*c);
                self.select_sym(cond, yes, no)
            }
            (SymVal::Composite(c), SymVal::Composite(a), SymVal::Composite(b))
                if c.len() == a.len() && c.len() == b.len() =>
            {
                SymVal::Composite(
                    c.iter()
                        .zip(a)
                        .zip(b)
                        .map(|((cond, yes), no)| self.select_with_mask(cond, yes, no))
                        .collect(),
                )
            }
            _ => {
                let mut deps = Vec::new();
                mask.flatten_scalars(&mut deps);
                let cond = self.dag.declare_opaque(
                    "select_mask",
                    SmtSort::Bool,
                    "select",
                    "incompatible condition shape",
                    deps,
                );
                self.select_sym(cond, yes, no)
            }
        }
    }

    fn select_sym(&mut self, cond: NodeId, t: &SymVal, f: &SymVal) -> SymVal {
        match (t, f) {
            (SymVal::Scalar(a), SymVal::Scalar(b)) => {
                if a == b {
                    return SymVal::Scalar(*a);
                }
                let sort = self.dag.sort_of(*a).unwrap_or(SmtSort::Bv(32));
                let b_node = if self.dag.sort_of(*b) == Some(sort) {
                    *b
                } else {
                    self.dag.bitcast(*b, sort)
                };
                let n = self.dag.select(cond, *a, b_node, sort);
                SymVal::Scalar(n)
            }
            (SymVal::Composite(va), SymVal::Composite(vb)) if va.len() == vb.len() => {
                SymVal::Composite(
                    va.iter()
                        .zip(vb.iter())
                        .map(|(x, y)| self.select_sym(cond, x, y))
                        .collect(),
                )
            }
            _ => {
                let mut deps = vec![cond];
                t.flatten_scalars(&mut deps);
                f.flatten_scalars(&mut deps);
                let sort = t
                    .as_scalar()
                    .and_then(|n| self.dag.sort_of(n))
                    .unwrap_or(SmtSort::Bv(32));
                SymVal::Scalar(self.dag.declare_opaque(
                    "select_shape",
                    sort,
                    "select",
                    "incompatible aggregate shapes",
                    deps,
                ))
            }
        }
    }

    fn prov_for(&self, pid: Option<&str>) -> Vec<ProvenanceEntry> {
        let mut out = Vec::new();
        if let Some(id) = pid {
            if let Some(p) = self.ir.provenance_by_id(id) {
                out.push(p.clone());
                // DXIL ids end in an instruction number, not a sequence of
                // related source spans. Never attach unrelated instructions.
                if p.backend_kind == "dxil" {
                    return out;
                }
            }
            if let Some((prefix, _)) = id.rsplit_once('_') {
                for p in &self.ir.provenance_table {
                    if p.id != id
                        && p.id
                            .strip_prefix(prefix)
                            .is_some_and(|rest| rest.starts_with('_'))
                        && p.id.len() <= prefix.len() + 4
                    {
                        out.push(p.clone());
                    }
                }
            }
        }
        out
    }

    fn exec_inst(
        &mut self,
        func: &IrFunction,
        inst: &IrInst,
        reach: NodeId,
        all_invocations: bool,
        call_depth: usize,
    ) {
        let res_val = match &inst.ty {
            Some(IrType::Vector { elem, len }) if componentwise(&inst.op) => {
                let mut values = Vec::with_capacity(*len as usize);
                for lane in 0..*len as usize {
                    self.operand_lane = Some(lane);
                    if let Some(value) =
                        self.eval_inst(func, inst, Some(elem), reach, all_invocations, call_depth)
                    {
                        values.push(value);
                    }
                }
                self.operand_lane = None;
                Some(SymVal::Composite(values))
            }
            ty => self.eval_inst(func, inst, ty.as_ref(), reach, all_invocations, call_depth),
        };

        if let (Some(rid), Some(val)) = (&inst.result, res_val) {
            if self.enable_sep_heap
                && !matches!(
                    inst.op,
                    IrOp::LoadResource { .. }
                        | IrOp::LoadStructured { .. }
                        | IrOp::LoadShared { .. }
                )
            {
                let mut refs = Vec::new();
                collect_op_ssa_refs(&inst.op, &mut refs);
                let propagated = self.val_footprints.union_keys(refs);
                self.val_footprints.record(rid.clone(), propagated);
            }
            self.vals.insert(rid.clone(), val);
        }
    }

    fn eval_inst(
        &mut self,
        func: &IrFunction,
        inst: &IrInst,
        ty: Option<&IrType>,
        reach: NodeId,
        all_invocations: bool,
        call_depth: usize,
    ) -> Option<SymVal> {
        let active = self.active_reach(reach);
        let prov = self.prov_for(inst.provenance_id.as_deref());
        let fp_w = ty_fp_width(ty).unwrap_or(32);
        let bv_w = ty_bv_width(ty).unwrap_or(32);
        let no_contract = inst.fp_flags.as_ref().is_some_and(|f| f.no_contraction);

        match &inst.op {
            IrOp::CreateHeapHandle { .. }
            | IrOp::AnnotateHeapHandle { .. }
            | IrOp::HeapLoad { .. } => Some(self.descriptor_op(inst, active, prov)),
            IrOp::Const { value } | IrOp::Copy { src: value } => Some(self.eval_val_ref(value, ty)),
            IrOp::IAdd { lhs, rhs } => Some(self.bin_bv(lhs, rhs, bv_w, "bvadd")),
            IrOp::ISub { lhs, rhs } => Some(self.bin_bv(lhs, rhs, bv_w, "bvsub")),
            IrOp::IMul { lhs, rhs } => Some(self.bin_bv(lhs, rhs, bv_w, "bvmul")),
            IrOp::UDiv { lhs, rhs }
            | IrOp::SDiv { lhs, rhs }
            | IrOp::UMod { lhs, rhs }
            | IrOp::SRem { lhs, rhs }
            | IrOp::SMod { lhs, rhs } => {
                let (name, op, signed) = match inst.op {
                    IrOp::UDiv { .. } => ("udiv", "bvudiv", false),
                    IrOp::SDiv { .. } => ("sdiv", "bvsdiv", true),
                    IrOp::UMod { .. } => ("umod", "bvurem", false),
                    IrOp::SRem { .. } => ("srem", "bvsrem", true),
                    _ => ("smod", "bvsmod", true),
                };
                // SMT division is total. Prove the source operation is defined
                // on this very pair of operands, including vector lanes.
                let a = self.eval_bv(lhs, bv_w);
                let b = self.eval_bv(rhs, bv_w);
                let zero = self.dag.lit_bv(0, bv_w);
                let mut bad = format!("(= {} {})", self.dag.name(b), self.dag.name(zero));
                let mut deps = vec![b, zero];
                if signed {
                    // min = all_ones << (width - 1), independently of the bit width.
                    let x = self.dag.name(a);
                    let y = self.dag.name(b);
                    let z = self.dag.name(zero);
                    bad = format!("(or {bad} (and (= {x} (bvshl (bvnot {z}) (_ bv{} {bv_w}))) (= {y} (bvnot {z}))))", bv_w.saturating_sub(1));
                    deps.push(a);
                }
                let hazard_cond = self.dag.define("int_domain", SmtSort::Bool, bad, deps);
                self.trace.domain_hazards.push(DomainHazardEvent {
                    address: None,
                    check_id: format!("pass3.domain.{name}"),
                    hazard_cond,
                    reach_node: active,
                    provenance: prov,
                    detail: if signed {
                        format!("{name} i{bv_w}: zero divisor or signed minimum divided by -1")
                    } else {
                        format!("{name} u{bv_w}: zero divisor")
                    },
                });
                let expr = format!("({op} {} {})", self.dag.name(a), self.dag.name(b));
                Some(SymVal::Scalar(self.dag.define(
                    op,
                    SmtSort::Bv(bv_w),
                    expr,
                    vec![a, b],
                )))
            }
            IrOp::BitAnd { lhs, rhs } => Some(self.bin_bv(lhs, rhs, bv_w, "bvand")),
            IrOp::BitOr { lhs, rhs } => Some(self.bin_bv(lhs, rhs, bv_w, "bvor")),
            IrOp::BitXor { lhs, rhs } => Some(self.bin_bv(lhs, rhs, bv_w, "bvxor")),
            IrOp::BitNot { src } => {
                let a = self.eval_bv(src, bv_w);
                let expr = format!("(bvnot {})", self.dag.name(a));
                Some(SymVal::Scalar(self.dag.define(
                    "bnot",
                    SmtSort::Bv(bv_w),
                    expr,
                    vec![a],
                )))
            }
            IrOp::Shl { lhs, rhs } => Some(self.bin_bv(lhs, rhs, bv_w, "bvshl")),
            IrOp::LShr { lhs, rhs } => Some(self.bin_bv(lhs, rhs, bv_w, "bvlshr")),
            IrOp::AShr { lhs, rhs } => Some(self.bin_bv(lhs, rhs, bv_w, "bvashr")),
            IrOp::FAdd { lhs, rhs } => {
                if let ValueRef::Ssa { id } = lhs {
                    if let Some((ma, mb, mw, m_noc)) = self
                        .fmul_origins
                        .get(id)
                        .and_then(|v| v.get(self.operand_lane.unwrap_or(0)))
                        .copied()
                    {
                        let c = self.eval_fp(rhs, mw);
                        let n = self.hw_fp.fmul_add_contractable(
                            self.dag,
                            ma,
                            mb,
                            c,
                            mw,
                            no_contract || m_noc,
                        );
                        Some(SymVal::Scalar(n))
                    } else {
                        Some(self.bin_fp(lhs, rhs, fp_w, FpBin::Add))
                    }
                } else {
                    Some(self.bin_fp(lhs, rhs, fp_w, FpBin::Add))
                }
            }
            IrOp::FSub { lhs, rhs } => {
                if let ValueRef::Ssa { id } = lhs {
                    if let Some((ma, mb, mw, m_noc)) = self
                        .fmul_origins
                        .get(id)
                        .and_then(|v| v.get(self.operand_lane.unwrap_or(0)))
                        .copied()
                    {
                        let c_raw = self.eval_fp(rhs, mw);
                        let neg_expr = format!("(fp.neg {})", self.dag.name(c_raw));
                        let c_neg = self
                            .dag
                            .define("fneg", SmtSort::Fp(mw), neg_expr, vec![c_raw]);
                        let n = self.hw_fp.fmul_add_contractable(
                            self.dag,
                            ma,
                            mb,
                            c_neg,
                            mw,
                            no_contract || m_noc,
                        );
                        Some(SymVal::Scalar(n))
                    } else {
                        Some(self.bin_fp(lhs, rhs, fp_w, FpBin::Sub))
                    }
                } else {
                    Some(self.bin_fp(lhs, rhs, fp_w, FpBin::Sub))
                }
            }
            IrOp::FMul { lhs, rhs } => {
                let a = self.eval_fp(lhs, fp_w);
                let b = self.eval_fp(rhs, fp_w);
                let n = self.hw_fp.fmul(self.dag, a, b, fp_w);
                if let Some(res_id) = &inst.result {
                    let origins = self.fmul_origins.entry(res_id.clone()).or_default();
                    if self.operand_lane.unwrap_or(0) == 0 {
                        origins.clear();
                    }
                    origins.push((a, b, fp_w, no_contract));
                }
                Some(SymVal::Scalar(n))
            }
            IrOp::FDiv { lhs, rhs } => {
                let a = self.eval_fp(lhs, fp_w);
                let b = self.eval_fp(rhs, fp_w);
                let b_daz = self.hw_fp.flush_subnormal_if_mode(self.dag, b, fp_w, true);
                let hz_expr = format!("(fp.isZero {})", self.dag.name(b_daz));
                let hz = self
                    .dag
                    .define("fdiv0", SmtSort::Bool, hz_expr, vec![b_daz]);
                self.trace.domain_hazards.push(DomainHazardEvent {
                    address: None,
                    check_id: "pass3.domain.fdiv".into(),
                    hazard_cond: hz,
                    reach_node: active,
                    provenance: prov,
                    detail: format!("floating-point (FP{fp_w}) division by zero"),
                });
                let n = self.hw_fp.fdiv(self.dag, a, b, fp_w);
                Some(SymVal::Scalar(n))
            }
            IrOp::FRem { lhs, rhs } | IrOp::FMod { lhs, rhs } => {
                let floor = matches!(inst.op, IrOp::FMod { .. });
                let op = if floor { "fmod" } else { "frem" };
                let a = self.eval_fp(lhs, fp_w);
                let b = self.eval_fp(rhs, fp_w);
                let a = self.hw_fp.flush_subnormal_if_mode(self.dag, a, fp_w, true);
                let b = self.hw_fp.flush_subnormal_if_mode(self.dag, b, fp_w, true);
                let x = self.dag.name(a);
                let y = self.dag.name(b);
                let bad = sv_ir::smt_expr::or([
                    format!("(fp.isZero {y})"),
                    format!("(fp.isInfinite {x})"),
                    format!("(fp.isNaN {x})"),
                    format!("(fp.isNaN {y})"),
                    if floor {
                        format!("(fp.isInfinite {y})")
                    } else {
                        "false".into()
                    },
                ]);
                let expr = format!("(fp.rem {x} {y})");
                let hazard_cond =
                    self.dag
                        .define(&format!("{op}_domain"), SmtSort::Bool, bad, vec![a, b]);
                self.trace.domain_hazards.push(DomainHazardEvent {
                    address: None,
                    check_id: format!("pass3.domain.{op}"),
                    hazard_cond,
                    reach_node: active,
                    provenance: prov,
                    detail: format!("undefined floating remainder (FP{fp_w})"),
                });
                // IEEE remainder uses a nearest-even quotient. A nonzero
                // remainder with the wrong sign needs one divisor correction.
                // Keep the intermediate unflushed, rounding only the final sum.
                let r = self
                    .dag
                    .define("nearest_rem", SmtSort::Fp(fp_w), expr, vec![a, b]);
                let (x, y, t) = (self.dag.name(a), self.dag.name(b), self.dag.name(r));
                let expr = if floor {
                    format!("(ite (fp.isZero {t}) (ite (fp.isNegative {y}) (fp.neg (fp.abs {t})) (fp.abs {t})) (ite (distinct (fp.isNegative {t}) (fp.isNegative {y})) (fp.add RNE {t} {y}) {t}))")
                } else {
                    format!("(ite (and (not (fp.isZero {t})) (distinct (fp.isNegative {t}) (fp.isNegative {x}))) (fp.add RNE {t} (ite (fp.isNegative {x}) (fp.neg (fp.abs {y})) (fp.abs {y}))) {t})")
                };
                let raw = self.dag.define(op, SmtSort::Fp(fp_w), expr, vec![a, b, r]);
                Some(SymVal::Scalar(
                    self.hw_fp
                        .flush_subnormal_if_mode(self.dag, raw, fp_w, false),
                ))
            }
            IrOp::FNeg { src } => {
                let a = self.eval_fp(src, fp_w);
                let expr = format!("(fp.neg {})", self.dag.name(a));
                Some(SymVal::Scalar(self.dag.define(
                    "fneg",
                    SmtSort::Fp(fp_w),
                    expr,
                    vec![a],
                )))
            }
            IrOp::FAbs { src } => {
                let a = self.eval_fp(src, fp_w);
                let expr = format!("(fp.abs {})", self.dag.name(a));
                Some(SymVal::Scalar(self.dag.define(
                    "fabs",
                    SmtSort::Fp(fp_w),
                    expr,
                    vec![a],
                )))
            }
            IrOp::Fma { a, b, c } => {
                let na = self.eval_fp(a, fp_w);
                let nb = self.eval_fp(b, fp_w);
                let nc = self.eval_fp(c, fp_w);
                Some(SymVal::Scalar(self.hw_fp.fma(self.dag, na, nb, nc, fp_w)))
            }
            IrOp::ICmp { pred, lhs, rhs } => {
                let a = self.eval_val_ref(lhs, None);
                let b = self.eval_val_ref(rhs, None);
                Some(self.compare_integers(*pred, &a, &b))
            }
            IrOp::FCmp { pred, lhs, rhs } => {
                let w = self.infer_fp_width_of_ref(lhs).unwrap_or(32);
                let a = self.eval_fp(lhs, w);
                let b = self.eval_fp(rhs, w);
                let a1 = self.hw_fp.flush_subnormal_if_mode(self.dag, a, w, true);
                let b1 = self.hw_fp.flush_subnormal_if_mode(self.dag, b, w, true);
                let (as_, bs_) = (self.dag.name(a1), self.dag.name(b1));
                let ord = format!("(and (not (fp.isNaN {as_})) (not (fp.isNaN {bs_})))");
                let expr = match pred {
                    CmpPred::OEq => format!("(fp.eq {as_} {bs_})"),
                    CmpPred::ONe => format!("(and {ord} (not (fp.eq {as_} {bs_})))"),
                    CmpPred::OLt => format!("(fp.lt {as_} {bs_})"),
                    CmpPred::OLe => format!("(fp.leq {as_} {bs_})"),
                    CmpPred::OGt => format!("(fp.gt {as_} {bs_})"),
                    CmpPred::OGe => format!("(fp.geq {as_} {bs_})"),
                    CmpPred::UEq => {
                        format!("(or (fp.isNaN {as_}) (fp.isNaN {bs_}) (fp.eq {as_} {bs_}))")
                    }
                    CmpPred::UNe => format!("(not (fp.eq {as_} {bs_}))"),
                    CmpPred::ULtFp => format!("(not (fp.geq {as_} {bs_}))"),
                    CmpPred::ULeFp => format!("(not (fp.gt {as_} {bs_}))"),
                    CmpPred::UGtFp => format!("(not (fp.leq {as_} {bs_}))"),
                    CmpPred::UGeFp => format!("(not (fp.lt {as_} {bs_}))"),
                    CmpPred::Ord => ord,
                    CmpPred::Uno => format!("(or (fp.isNaN {as_}) (fp.isNaN {bs_}))"),
                    _ => format!("(fp.eq {as_} {bs_})"),
                };
                Some(SymVal::Scalar(self.dag.define(
                    "fcmp",
                    SmtSort::Bool,
                    expr,
                    vec![a1, b1],
                )))
            }
            IrOp::LogicalAnd { lhs, rhs } => {
                let a = self.eval_bool(lhs);
                let b = self.eval_bool(rhs);
                let expr = format!("(and {} {})", self.dag.name(a), self.dag.name(b));
                Some(SymVal::Scalar(self.dag.define(
                    "land",
                    SmtSort::Bool,
                    expr,
                    vec![a, b],
                )))
            }
            IrOp::LogicalOr { lhs, rhs } => {
                let a = self.eval_bool(lhs);
                let b = self.eval_bool(rhs);
                let expr = format!("(or {} {})", self.dag.name(a), self.dag.name(b));
                Some(SymVal::Scalar(self.dag.define(
                    "lor",
                    SmtSort::Bool,
                    expr,
                    vec![a, b],
                )))
            }
            IrOp::LogicalNot { src } => {
                let a = self.eval_bool(src);
                let expr = format!("(not {})", self.dag.name(a));
                Some(SymVal::Scalar(self.dag.define(
                    "lnot",
                    SmtSort::Bool,
                    expr,
                    vec![a],
                )))
            }
            IrOp::Select {
                cond,
                true_val,
                false_val,
            } => {
                let mask = self.eval_val_ref(cond, Some(&IrType::Bool));
                let tv = self.eval_val_ref(true_val, ty);
                let fv = self.eval_val_ref(false_val, ty);
                Some(self.select_with_mask(&mask, &tv, &fv))
            }
            IrOp::IsNan { src } => {
                let w = self.infer_fp_width_of_ref(src).unwrap_or(32);
                let a = self.eval_fp(src, w);
                let expr = format!("(fp.isNaN {})", self.dag.name(a));
                Some(SymVal::Scalar(self.dag.define(
                    "isnan",
                    SmtSort::Bool,
                    expr,
                    vec![a],
                )))
            }
            IrOp::IsInf { src } => {
                let w = self.infer_fp_width_of_ref(src).unwrap_or(32);
                let a = self.eval_fp(src, w);
                let expr = format!("(fp.isInfinite {})", self.dag.name(a));
                Some(SymVal::Scalar(self.dag.define(
                    "isinf",
                    SmtSort::Bool,
                    expr,
                    vec![a],
                )))
            }
            IrOp::Bitcast { src } => {
                let sv = self.eval_val_ref(src, None);
                Some(self.bitcast_symval(&sv, ty))
            }
            IrOp::ZExt { src } | IrOp::SExt { src } | IrOp::Trunc { src } => {
                // LLVM i1 is a predicate in the IR. zext maps true to one,
                // sext maps it to all ones, and trunc tests only the low bit.
                let sv = self.eval_val_ref(src, None);
                let mut deps = Vec::new();
                sv.flatten_scalars(&mut deps);
                let dst = ir_type_to_sort(ty).unwrap_or(SmtSort::Bv(bv_w));
                let bad = |dag: &mut SmtDag| {
                    dag.declare_opaque(
                        "int_cast",
                        dst,
                        "int_cast",
                        "invalid integer width or shape",
                        deps.clone(),
                    )
                };
                let SymVal::Scalar(a) = sv else {
                    return Some(SymVal::Scalar(bad(self.dag)));
                };
                let x = self.dag.name(a);
                let trunc = matches!(inst.op, IrOp::Trunc { .. });
                let signed = matches!(inst.op, IrOp::SExt { .. });
                let expr = match (self.dag.sort_of(a), dst) {
                    (Some(SmtSort::Bool), SmtSort::Bv(w @ 2..)) if !trunc => {
                        let ext = if signed { "sign_extend" } else { "zero_extend" };
                        format!("((_ {ext} {}) (ite {x} #b1 #b0))", w - 1)
                    }
                    (Some(SmtSort::Bv(2..)), SmtSort::Bool) if trunc => {
                        format!("(= ((_ extract 0 0) {x}) #b1)")
                    }
                    (Some(SmtSort::Bv(w)), SmtSort::Bv(n)) if trunc && n > 0 && n < w => {
                        format!("((_ extract {} 0) {x})", n - 1)
                    }
                    (Some(SmtSort::Bv(w)), SmtSort::Bv(n)) if !trunc && n > w => {
                        let ext = if signed { "sign_extend" } else { "zero_extend" };
                        format!("((_ {ext} {}) {x})", n - w)
                    }
                    _ => return Some(SymVal::Scalar(bad(self.dag))),
                };
                Some(SymVal::Scalar(self.dag.define("int_cast", dst, expr, deps)))
            }
            IrOp::UiToFp { src } => {
                let a = self.eval_bv(src, 32);
                let (eb, sb) = if fp_w == 16 { (5, 11) } else { (8, 24) };
                let expr = format!("((_ to_fp_unsigned {eb} {sb}) RNE {})", self.dag.name(a));
                Some(SymVal::Scalar(self.dag.define(
                    "uitofp",
                    SmtSort::Fp(fp_w),
                    expr,
                    vec![a],
                )))
            }
            IrOp::SiToFp { src } => {
                let a = self.eval_bv(src, 32);
                let (eb, sb) = if fp_w == 16 { (5, 11) } else { (8, 24) };
                let expr = format!("((_ to_fp {eb} {sb}) RNE {})", self.dag.name(a));
                Some(SymVal::Scalar(self.dag.define(
                    "sitofp",
                    SmtSort::Fp(fp_w),
                    expr,
                    vec![a],
                )))
            }
            IrOp::FpToUi { src } => {
                let w = self.infer_fp_width_of_ref(src).unwrap_or(32);
                let a = self.eval_fp(src, w);
                let expr = format!("((_ fp.to_ubv {bv_w}) RTZ {})", self.dag.name(a));
                Some(SymVal::Scalar(self.dag.define(
                    "fptoui",
                    SmtSort::Bv(bv_w),
                    expr,
                    vec![a],
                )))
            }
            IrOp::FpToSi { src } => {
                let w = self.infer_fp_width_of_ref(src).unwrap_or(32);
                let a = self.eval_fp(src, w);
                let expr = format!("((_ fp.to_sbv {bv_w}) RTZ {})", self.dag.name(a));
                Some(SymVal::Scalar(self.dag.define(
                    "fptosi",
                    SmtSort::Bv(bv_w),
                    expr,
                    vec![a],
                )))
            }
            IrOp::FpExt { src } => {
                let w = self.infer_fp_width_of_ref(src).unwrap_or(16);
                let a = self.eval_fp(src, w);
                let a1 = self.hw_fp.flush_subnormal_if_mode(self.dag, a, w, true);
                let (eb, sb) = if fp_w == 64 { (11, 53) } else { (8, 24) };
                let expr = format!("((_ to_fp {eb} {sb}) RNE {})", self.dag.name(a1));
                Some(SymVal::Scalar(self.dag.define(
                    "fpext",
                    SmtSort::Fp(fp_w),
                    expr,
                    vec![a1],
                )))
            }
            IrOp::FpTrunc { src } | IrOp::FpTruncRtz { src } => {
                let w = self.infer_fp_width_of_ref(src).unwrap_or(32);
                let a = self.eval_fp(src, w);
                let (eb, sb) = if fp_w == 16 { (5, 11) } else { (8, 24) };
                let rm = if matches!(inst.op, IrOp::FpTruncRtz { .. }) {
                    "RTZ"
                } else {
                    "RNE"
                };
                let expr = format!("((_ to_fp {eb} {sb}) {rm} {})", self.dag.name(a));
                let raw = self.dag.define("fptrunc", SmtSort::Fp(fp_w), expr, vec![a]);
                let f = self
                    .hw_fp
                    .flush_subnormal_if_mode(self.dag, raw, fp_w, false);
                Some(SymVal::Scalar(f))
            }
            IrOp::CompositeConstruct { elements } => {
                let elems = elements
                    .iter()
                    .map(|e| self.eval_val_ref(e, None))
                    .collect();
                Some(SymVal::Composite(elems))
            }
            IrOp::CompositeExtract { composite, indices } => {
                let c = self.eval_val_ref(composite, None);
                Some(c.extract(indices).unwrap_or_else(|| {
                    let mut deps = Vec::new();
                    c.flatten_scalars(&mut deps);
                    self.symbolic_memory_value("extract_shape", ty, &deps, true)
                }))
            }
            IrOp::CompositeInsert {
                composite,
                value,
                indices,
            } => {
                let mut c = self.eval_val_ref(composite, None);
                let v = self.eval_val_ref(value, None);
                let mut slot = Some(&mut c);
                for &index in indices {
                    slot = match slot {
                        Some(SymVal::Composite(items)) => items.get_mut(index as usize),
                        _ => None,
                    };
                }
                if let Some(slot) = slot {
                    *slot = v;
                } else {
                    let mut deps = Vec::new();
                    c.flatten_scalars(&mut deps);
                    v.flatten_scalars(&mut deps);
                    c = self.symbolic_memory_value("insert_shape", ty, &deps, true);
                }
                Some(c)
            }
            IrOp::VectorShuffle { v1, v2, components } => {
                let a = self.eval_val_ref(v1, None);
                let b = self.eval_val_ref(v2, None);
                let mut flat = Vec::new();
                match a {
                    SymVal::Composite(v) => flat.extend(v),
                    s => flat.push(s),
                }
                match b {
                    SymVal::Composite(v) => flat.extend(v),
                    s => flat.push(s),
                }
                let out = components
                    .iter()
                    .map(|&idx| {
                        flat.get(idx as usize)
                            .cloned()
                            .unwrap_or_else(|| SymVal::Scalar(self.dag.lit_f32(0.0)))
                    })
                    .collect();
                Some(SymVal::Composite(out))
            }
            IrOp::ExtMath { func, args } => {
                Some(self.eval_ext_math(*func, args, fp_w, active, &prov))
            }
            IrOp::ReadBuiltin { builtin, component } => {
                let suf = if self.thread_tag.is_empty() {
                    String::new()
                } else {
                    format!("_{}", self.thread_tag)
                };
                match builtin {
                    BuiltinKind::LocalInvocationId => {
                        if let Some(c) = component {
                            Some(SymVal::Scalar(self.trace.tid_nodes[(*c as usize).min(2)]))
                        } else {
                            Some(SymVal::Composite(
                                self.trace
                                    .tid_nodes
                                    .into_iter()
                                    .map(SymVal::Scalar)
                                    .collect(),
                            ))
                        }
                    }
                    BuiltinKind::LocalInvocationIndex => {
                        let [tx, ty_n, tz] = self.trace.tid_nodes;
                        let [lx, ly, _] = self.ir.execution_model.local_size.unwrap_or([1, 1, 1]);
                        let lx_bv = self.dag.lit_bv(u64::from(lx), 32);
                        let lxy_bv = self.dag.lit_bv(u64::from(lx) * u64::from(ly), 32);
                        let y_expr =
                            format!("(bvmul {} {})", self.dag.name(ty_n), self.dag.name(lx_bv));
                        let y_part =
                            self.dag
                                .define("tidx_y", SmtSort::Bv(32), y_expr, vec![ty_n, lx_bv]);
                        let z_expr =
                            format!("(bvmul {} {})", self.dag.name(tz), self.dag.name(lxy_bv));
                        let z_part =
                            self.dag
                                .define("tidx_z", SmtSort::Bv(32), z_expr, vec![tz, lxy_bv]);
                        let xy_expr =
                            format!("(bvadd {} {})", self.dag.name(tx), self.dag.name(y_part));
                        let xy =
                            self.dag
                                .define("tidx_xy", SmtSort::Bv(32), xy_expr, vec![tx, y_part]);
                        let flat_expr =
                            format!("(bvadd {} {})", self.dag.name(xy), self.dag.name(z_part));
                        let flat = self.dag.define(
                            "tidx_flat",
                            SmtSort::Bv(32),
                            flat_expr,
                            vec![xy, z_part],
                        );
                        Some(SymVal::Scalar(flat))
                    }
                    BuiltinKind::FragCoord => {
                        let fx = self
                            .dag
                            .declare_const(format!("frag_x{suf}"), SmtSort::Fp(32));
                        let fy = self
                            .dag
                            .declare_const(format!("frag_y{suf}"), SmtSort::Fp(32));
                        let fz = self
                            .dag
                            .declare_const(format!("frag_z{suf}"), SmtSort::Fp(32));
                        let fw = self
                            .dag
                            .declare_const(format!("frag_w{suf}"), SmtSort::Fp(32));
                        let vec = [fx, fy, fz, fw];
                        if let Some(c) = component {
                            Some(SymVal::Scalar(vec[(*c as usize).min(3)]))
                        } else {
                            Some(SymVal::Composite(
                                vec.into_iter().map(SymVal::Scalar).collect(),
                            ))
                        }
                    }
                    BuiltinKind::WorkgroupId => {
                        let wx = self.dag.declare_const("wg_id_x", SmtSort::Bv(32));
                        let wy = self.dag.declare_const("wg_id_y", SmtSort::Bv(32));
                        let wz = self.dag.declare_const("wg_id_z", SmtSort::Bv(32));
                        let vec = [wx, wy, wz];
                        if let Some(c) = component {
                            Some(SymVal::Scalar(vec[(*c as usize).min(2)]))
                        } else {
                            Some(SymVal::Composite(
                                vec.into_iter().map(SymVal::Scalar).collect(),
                            ))
                        }
                    }
                    BuiltinKind::GlobalInvocationId => {
                        let [lx, ly, lz] = self.ir.execution_model.local_size.unwrap_or([1, 1, 1]);
                        let mut gvec = Vec::with_capacity(3);
                        for (axis, ldim) in [lx, ly, lz].into_iter().enumerate() {
                            let wg = self
                                .dag
                                .declare_const(format!("wg_id_{axis}"), SmtSort::Bv(32));
                            let ld = self.dag.lit_bv(u64::from(ldim), 32);
                            let base_expr =
                                format!("(bvmul {} {})", self.dag.name(wg), self.dag.name(ld));
                            let base = self.dag.define(
                                "gid_base",
                                SmtSort::Bv(32),
                                base_expr,
                                vec![wg, ld],
                            );
                            let tid = self.trace.tid_nodes[axis];
                            let g_expr =
                                format!("(bvadd {} {})", self.dag.name(base), self.dag.name(tid));
                            let g =
                                self.dag
                                    .define("gid", SmtSort::Bv(32), g_expr, vec![base, tid]);
                            gvec.push(g);
                        }
                        if let Some(c) = component {
                            Some(SymVal::Scalar(gvec[(*c as usize).min(2)]))
                        } else {
                            Some(SymVal::Composite(
                                gvec.into_iter().map(SymVal::Scalar).collect(),
                            ))
                        }
                    }
                    BuiltinKind::SubgroupInvocationId => Some(SymVal::Scalar(self.physical_lane())),
                    BuiltinKind::SubgroupSize => Some(SymVal::Scalar(self.wave_width())),
                    BuiltinKind::FrontFacing => {
                        let ff = self.dag.declare_const("front_facing", SmtSort::Bool);
                        Some(SymVal::Scalar(ff))
                    }
                    BuiltinKind::NumWorkgroups => {
                        let x = self.dag.declare_const("num_workgroups_x", SmtSort::Bv(32));
                        let y = self.dag.declare_const("num_workgroups_y", SmtSort::Bv(32));
                        let z = self.dag.declare_const("num_workgroups_z", SmtSort::Bv(32));
                        let vec = [x, y, z];
                        if let Some(c) = component {
                            Some(SymVal::Scalar(vec[(*c as usize).min(2)]))
                        } else {
                            Some(SymVal::Composite(
                                vec.into_iter().map(SymVal::Scalar).collect(),
                            ))
                        }
                    }
                    _ => {
                        let n = self
                            .dag
                            .declare_const(format!("builtin_{builtin:?}{suf}"), SmtSort::Bv(32));
                        Some(SymVal::Scalar(n))
                    }
                }
            }
            IrOp::LoadInput {
                sig_id, row, col, ..
            } => {
                let suf = if self.thread_tag.is_empty() {
                    String::new()
                } else {
                    format!("_{}", self.thread_tag)
                };
                Some(self.make_symbolic_val(&format!("in_sig{sig_id}_r{row}_c{col}{suf}"), ty))
            }
            IrOp::StoreOutput {
                sig_id,
                row,
                col,
                value,
                ..
            } => {
                let v = self.eval_val_ref(value, None);
                let key = format!("output:sig{sig_id}_r{row}_c{col}");
                let after = self.active_reach(reach);
                self.write_output(ObservableOutput {
                    key,
                    val: v,
                    reach_node: reach,
                    after_discard_node: after,
                    provenance: prov,
                });
                None
            }
            IrOp::LoadShared {
                shared_id,
                index,
                member_indices,
            } => {
                let idx_node = self.eval_bv(index, 32);
                let (sname, ecount) = self
                    .ir
                    .shared_by_id(shared_id)
                    .map(|s| (s.name.clone(), s.byte_size.and(s.element_count)))
                    .unwrap_or_else(|| (shared_id.clone(), None));
                let byte_layout = self.ir.shared_by_id(shared_id).and_then(|decl| {
                    SharedByteLayout::from_ir(decl, member_indices, ty.and_then(IrType::byte_size))
                });
                self.trace.shared_accesses.push(SharedAccessEvent {
                    byte_layout,
                    shared_id: shared_id.clone(),
                    shared_name: sname,
                    element_count: ecount,
                    is_write: false,
                    is_atomic: false,
                    values: Vec::new(),
                    members: member_indices.clone(),
                    index_node: idx_node,
                    reach_node: active,
                    epoch: self.epoch,
                    provenance: prov,
                });
                // Without a single-lane heap proof, a peer can supply an opaque stored value.
                let single_lane_heap = self.enable_sep_heap
                    && self.ir.execution_model.local_size == Some([1, 1, 1])
                    && !self
                        .trace
                        .shared_accesses
                        .iter()
                        .any(|e| e.is_atomic && e.shared_id == *shared_id);
                if self.abstract_memory_history
                    || self.trace.summarized_shared.contains(shared_id)
                    || (self.enable_sep_heap && byte_layout.is_none())
                    || ((self.enable_barrier_perm || self.enable_k_induction) && !single_lane_heap)
                {
                    let key = self.dag.fresh_name("unresolved_shared_value");
                    Some(self.symbolic_memory_value(&key, ty, &[idx_node, active], true))
                } else if let Some(layout) = byte_layout.filter(|_| self.enable_sep_heap) {
                    let region = HeapRegionId::Shared(shared_id.clone());
                    let range = SymByteRange::from_dag_elem_index(
                        self.dag,
                        idx_node,
                        layout.stride,
                        layout.offset,
                        layout.width,
                        vec![],
                    );
                    if let Some(rid) = &inst.result {
                        self.val_footprints.record(
                            rid.clone(),
                            vec![AccessSpan {
                                region: region.clone(),
                                range: range.clone(),
                            }],
                        );
                    }
                    let mem_name = format!("shared_{shared_id}_e{}", self.epoch);
                    if self.ir.execution_model.local_size == Some([1, 1, 1])
                        && !self
                            .trace
                            .shared_accesses
                            .iter()
                            .any(|e| e.is_atomic && e.shared_id == *shared_id)
                    {
                        Some(self.sep_heap_read_symval(&region, &range, active, ty, &mem_name))
                    } else {
                        // A different invocation (or an atomic) can supply the observed value.
                        let key = self.dag.fresh_name("sh_ld_interference");
                        Some(self.make_symbolic_val_at(&key, &key, idx_node, None, ty))
                    }
                } else {
                    let key = format!("sh_ld_{shared_id}_{}", self.dag.fresh_name("v"));
                    if self.enable_barrier_perm || self.enable_k_induction {
                        Some(self.symbolic_memory_value(&key, ty, &[idx_node, active], false))
                    } else {
                        Some(self.make_symbolic_val(&key, ty))
                    }
                }
            }
            IrOp::StoreShared {
                shared_id,
                index,
                member_indices,
                value,
            } => {
                let idx_node = self.eval_bv(index, 32);
                let v = self.eval_val_ref(value, None);
                let (sname, ecount) = self
                    .ir
                    .shared_by_id(shared_id)
                    .map(|s| (s.name.clone(), s.byte_size.and(s.element_count)))
                    .unwrap_or_else(|| (shared_id.clone(), None));
                let mut values = Vec::new();
                v.flatten_scalars(&mut values);
                let byte_layout = self.ir.shared_by_id(shared_id).and_then(|decl| {
                    SharedByteLayout::from_ir(
                        decl,
                        member_indices,
                        infer_val_ref_byte_size(func, value),
                    )
                });
                self.trace.shared_accesses.push(SharedAccessEvent {
                    byte_layout,
                    shared_id: shared_id.clone(),
                    shared_name: sname,
                    element_count: ecount,
                    is_write: true,
                    is_atomic: false,
                    values,
                    members: member_indices.clone(),
                    index_node: idx_node,
                    reach_node: active,
                    epoch: self.epoch,
                    provenance: prov,
                });
                if self.enable_sep_heap && !self.trace.summarized_shared.contains(shared_id) {
                    let region = HeapRegionId::Shared(shared_id.clone());
                    // The heap stores flattened scalar lanes. A padded composite or an
                    // unknown member address cannot be represented by a packed store.
                    let Some(layout) =
                        byte_layout.filter(|l| l.width == symval_byte_len(self.dag, &v, 4))
                    else {
                        let missing = OpaqueRef {
                            node: shared_id.clone(),
                            op_name: "store_shared".into(),
                            reason: "physical byte range of shared store not modeled".into(),
                        };
                        if self.ir.execution_model.local_size == Some([1, 1, 1]) {
                            self.trace.incomplete_control.push(missing.clone());
                        }
                        // Multi-lane safety uses the recorded physical access and opaque
                        // peer reads. Only heap equivalence also needs the stored value.
                        self.trace.unknown_effects.push(missing);
                        return None;
                    };
                    let range = SymByteRange::from_dag_elem_index(
                        self.dag,
                        idx_node,
                        layout.stride,
                        layout.offset,
                        layout.width,
                        vec![],
                    );
                    let mut read_spans = self.footprints_of_val_ref(value);
                    read_spans.extend(self.footprints_of_val_ref(index));
                    self.sep_heap_write_symval(region, range, &v, active, read_spans);
                }
                None
            }
            IrOp::AtomicShared {
                shared_id,
                index,
                member_indices,
                atomic_op,
                value,
                compare_value,
            } => {
                self.sep_heap.fence();
                let idx_node = self.eval_bv(index, 32);
                let mut values = Vec::new();
                for v in value.iter().chain(compare_value) {
                    self.eval_val_ref(v, None).flatten_scalars(&mut values);
                }
                if values.iter().any(|&n| node_is_opaque_tainted(self.dag, n)) {
                    self.trace.unknown_effects.push(OpaqueRef {
                        node: shared_id.clone(),
                        op_name: "atomic_payload".into(),
                        reason: "unresolved atomic operand".into(),
                    });
                }
                let decl = self.ir.shared_by_id(shared_id)?;
                let width = ty.and_then(IrType::byte_size).or_else(|| {
                    value
                        .as_ref()
                        .and_then(|v| infer_val_ref_byte_size(func, v))
                });
                let byte_layout = SharedByteLayout::from_ir(decl, member_indices, width);
                let mut deps = values.clone();
                deps.extend([idx_node, active]);
                self.trace.shared_accesses.push(SharedAccessEvent {
                    byte_layout,
                    shared_id: shared_id.clone(),
                    shared_name: decl.name.clone(),
                    element_count: decl.byte_size.and(decl.element_count),
                    is_write: atomic_op != "AtomicLoad",
                    is_atomic: true,
                    values,
                    members: member_indices.clone(),
                    index_node: idx_node,
                    reach_node: active,
                    epoch: self.epoch,
                    provenance: prov,
                });
                if call_depth == 0 {
                    if let Some(index) = self.append_index(func, inst, shared_id, active) {
                        return Some(index);
                    }
                }
                let key = self.dag.fresh_name("atomic_shared");
                if let Some(sort) = ir_type_to_sort(ty) {
                    return Some(SymVal::Scalar(self.dag.declare_opaque(
                        &key,
                        sort,
                        "shared.atomic_result",
                        "shared order is unspecified",
                        deps,
                    )));
                }
                Some(self.symbolic_memory_value(&key, ty, &deps, true))
            }
            IrOp::DxilResourceAtomic { resource_id, .. }
            | IrOp::AtomicResource { resource_id, .. } => {
                Some(self.resource_atomic(inst, resource_id, active, prov))
            }
            IrOp::ConstantLookup { index, elements } => {
                let value = self.eval_val_ref(index, None);
                let mut deps = vec![active];
                value.flatten_scalars(&mut deps);
                let (Some(index_node), Some(sort)) = (value.as_scalar(), ir_type_to_sort(ty))
                else {
                    return Some(self.symbolic_memory_value("constant_table", ty, &deps, true));
                };
                let (Some(SmtSort::Bv(width)), Some(bits)) = (
                    self.dag.sort_of(index_node),
                    match sort {
                        SmtSort::Bv(w) | SmtSort::Fp(w) => Some(w),
                        _ => None,
                    },
                ) else {
                    return Some(self.symbolic_memory_value("constant_table", ty, &deps, true));
                };
                if elements.is_empty() || elements.len() > 256 {
                    return Some(self.symbolic_memory_value("constant_table", ty, &deps, true));
                }
                // LLVM sign-extends narrow GEP indices. A negative index then
                // fails the unsigned upper bound, including for 256-entry tables.
                let idx = if width < 32 {
                    self.dag.define(
                        "table_index",
                        SmtSort::Bv(32),
                        format!(
                            "((_ sign_extend {}) {})",
                            32 - width,
                            self.dag.name(index_node)
                        ),
                        vec![index_node],
                    )
                } else {
                    index_node
                };
                let limit = self.dag.lit_bv(elements.len() as u64, width.max(32));
                let bad = self.dag.define(
                    "table_oob",
                    SmtSort::Bool,
                    format!("(bvuge {} {})", self.dag.name(idx), self.dag.name(limit)),
                    vec![idx, limit],
                );
                self.trace.domain_hazards.push(DomainHazardEvent {
                    address: Some(HazardAddress::TableIndex {
                        index: idx,
                        count: elements.len(),
                    }),
                    check_id: "pass3.oob.buffer".into(),
                    reach_node: active,
                    hazard_cond: bad,
                    provenance: prov,
                    detail: format!("constant table index outside [0, {})", elements.len()),
                });
                let Some(raw) = table_bits(self.dag, idx, elements, 0, bits) else {
                    return Some(self.symbolic_memory_value("constant_table", ty, &deps, true));
                };
                Some(SymVal::Scalar(self.dag.bitcast(raw, sort)))
            }
            IrOp::LoadStructured {
                resource_id,
                index,
                field_offset,
                mask,
            } => Some(self.structured_read(
                inst,
                resource_id,
                index,
                *field_offset,
                *mask,
                active,
                prov,
            )),
            IrOp::LoadResource {
                resource_id,
                index,
                component,
                ..
            } => {
                let idx_node = self.eval_bv(index, 32);
                if let Some(res) = self.ir.resource_by_id(resource_id) {
                    let raw_bytes = self.plain_access(func, inst, res, idx_node, active, &prov);
                    self.buffer_access(res, index, idx_node, active, false, raw_bytes, &prov);
                    let comp_s = component.map(|c| format!("_c{c}")).unwrap_or_default();
                    let (space, slot) = (res.set_or_space, res.binding_or_slot);
                    let srv = static_srv(res);
                    let base = match res.kind {
                        ResourceKind::UniformBuffer if self.side == "reflected_rhs" => {
                            format!("rhs_ubo_s{space}_b{slot}")
                        }
                        ResourceKind::UniformBuffer | ResourceKind::PushConstant => {
                            format!("ubo_s{space}_b{slot}")
                        }
                        ResourceKind::Other if space == 99 => {
                            format!("local_{}_{}", resource_id, self.thread_tag)
                        }
                        _ => format!("buf_s{space}_b{slot}"),
                    };
                    // DXIL tN and uN use separate register classes. Keep the
                    // public binding name for contract resolution, but never
                    // unify the two initial memory functions by slot number.
                    let memory = if srv && self.ir.producer.name == "sv_dxil_frontend" {
                        format!("srv_s{space}_b{slot}{comp_s}")
                    } else {
                        format!("{base}{comp_s}")
                    };
                    let initial_srv = self.initial_srv_available(res);
                    let uniform = matches!(
                        res.kind,
                        ResourceKind::UniformBuffer | ResourceKind::PushConstant
                    );
                    let initial_uniform = uniform && {
                        if self.writes.ids.is_empty() {
                            true
                        } else if self.uniform_disjoint_from_writes(res)
                            && (self.abstract_memory_history
                                || (self.enable_sep_heap
                                    && !self
                                        .sep_heap
                                        .readonly_input_unchanged(&self.resource_heap_region(res))))
                        {
                            self.trace.used_disjoint_srv_uav_premise = true;
                            true
                        } else {
                            false
                        }
                    };
                    let external =
                        !uniform && !local_array(res) && res.kind != ResourceKind::Sampler;
                    let atomic_may_alias =
                        external && self.writes.has_resource_atomic && !initial_srv;
                    let input_alias = external
                        && !initial_srv
                        && !self.sep_heap.distinct_witness()
                        && !self.writes.ids.is_empty()
                        && !self.writes.ids.contains(resource_id.as_str());
                    // Keep ordered read-after-write forwarding for in-place UAVs.
                    // Only earlier stores can supply a value in the sequential trace.
                    let prior_alias = external
                        && !initial_srv
                        && !self.enable_sep_heap
                        && self.resource_writes.keys().any(|(id, _)| {
                            id != resource_id && self.writes.ids.contains(id.as_str())
                        });
                    if input_alias && !self.trace.summarized_uavs.contains(resource_id) {
                        let alias = self.dag.declare_opaque(
                            "binding_alias",
                            SmtSort::Bool,
                            "buffer binding alias",
                            "a write through another binding may overlap this read",
                            vec![idx_node],
                        );
                        Some(self.symbolic_memory_value(
                            "binding_history",
                            ty,
                            &[idx_node, active, alias],
                            true,
                        ))
                    } else if self.trace.summarized_uavs.contains(resource_id)
                        || atomic_may_alias
                        || (srv && !initial_srv)
                        || prior_alias
                        || (external
                            && self.sep_heap.distinct_witness()
                            && !self.writes.ids.is_empty()
                            && !self.compatible_distinct_witness(res))
                        || (self.abstract_memory_history
                            && !initial_srv
                            && !initial_uniform
                            && (!uniform || !self.writes.ids.is_empty()))
                    {
                        let key = self.dag.fresh_name("loop_memory");
                        Some(self.symbolic_memory_value(&key, ty, &[idx_node, active], true))
                    } else if self.enable_sep_heap {
                        let region = self.resource_heap_region(res);
                        let access_bytes =
                            ty.and_then(IrType::byte_size).unwrap_or(4).clamp(1, 4096) as u32;
                        let stride = resource_elem_stride(res, *component, access_bytes);
                        let member_off = component.unwrap_or(0).saturating_mul(4);
                        let range = SymByteRange::from_dag_elem_index(
                            self.dag,
                            idx_node,
                            stride,
                            member_off,
                            access_bytes,
                            vec![],
                        );
                        if let Some(rid) = &inst.result {
                            self.val_footprints.record(
                                rid.clone(),
                                vec![AccessSpan {
                                    region: region.clone(),
                                    range: range.clone(),
                                }],
                            );
                        }
                        // Until a real buffer store, use the input symbol bound by DomainContract.
                        // A signature output may have the same numeric slot as a uniform block.
                        if initial_srv
                            || initial_uniform
                            || uniform
                                && (self.sep_heap.readonly_input_unchanged(&region)
                                    || self.sep_heap.distinct_witness()
                                        && self.ir.producer.name == "sv_dxil_frontend")
                        {
                            let fixed = if let ValueRef::ConstInt { value, .. } = index {
                                Some(*value)
                            } else {
                                None
                            };
                            let alias = format!(
                                "{base}{}",
                                fixed.map(|n| format!("_{n}")).unwrap_or_default()
                            );
                            Some(self.make_symbolic_val_at(
                                &memory,
                                &format!("{alias}{comp_s}"),
                                idx_node,
                                fixed,
                                ty,
                            ))
                        } else {
                            Some(self.sep_heap_read_symval(&region, &range, active, ty, &base))
                        }
                    } else {
                        let fixed = if let ValueRef::ConstInt { value, .. } = index {
                            Some(*value)
                        } else {
                            None
                        };
                        let alias = format!(
                            "{base}{}",
                            fixed.map(|n| format!("_{n}")).unwrap_or_default()
                        );
                        let initial = self.make_symbolic_val_at(
                            &memory,
                            &format!("{alias}{comp_s}"),
                            idx_node,
                            fixed,
                            ty,
                        );
                        let key = (resource_id.clone(), *component);
                        let writes = self.resource_writes.get(&key).cloned().unwrap_or_default();
                        let mut value = initial;
                        for ResourceWrite {
                            address,
                            active: guard,
                            value: stored,
                        } in writes
                        {
                            let cond_expr = format!(
                                "(and {} (= {} {}))",
                                self.dag.name(guard),
                                self.dag.name(idx_node),
                                self.dag.name(address)
                            );
                            let condition = self.dag.define(
                                "read_from",
                                SmtSort::Bool,
                                cond_expr,
                                vec![guard, idx_node, address],
                            );
                            value = self.select_sym(condition, &stored, &value);
                        }
                        Some(value)
                    }
                } else {
                    Some(self.make_symbolic_val(&format!("res_{resource_id}"), ty))
                }
            }
            IrOp::StoreResource {
                resource_id,
                index,
                component,
                value,
                write_mask,
            } => {
                if *write_mask == 0 {
                    return None;
                }
                let v = self.eval_val_ref(value, None);
                if let SymVal::Composite(values) = &v {
                    let full = (1u16 << values.len().min(8)) - 1;
                    if u16::from(*write_mask) & full != full {
                        self.trace.unknown_effects.push(OpaqueRef {
                            node: resource_id.clone(),
                            op_name: "masked store".into(),
                            reason: "partial composite write".into(),
                        });
                    }
                }
                if let Some(res) = self.ir.resource_by_id(resource_id) {
                    let idx_node = self.eval_bv(index, 32);
                    let raw_bytes = self.plain_access(func, inst, res, idx_node, active, &prov);
                    self.buffer_access(res, index, idx_node, active, true, raw_bytes, &prov);
                    // A representative store supplies an event, never a
                    // concrete last writer for either memory implementation.
                    if self.trace.summarized_uavs.contains(resource_id) {
                        return None;
                    }
                    if self.enable_sep_heap {
                        let region = self.resource_heap_region(res);
                        let access_bytes = symval_byte_len(self.dag, &v, 4);
                        let stride = resource_elem_stride(res, *component, access_bytes);
                        let member_off = component.unwrap_or(0).saturating_mul(4);
                        let range = SymByteRange::from_dag_elem_index(
                            self.dag,
                            idx_node,
                            stride,
                            member_off,
                            access_bytes,
                            vec![],
                        );
                        let mut read_spans = self.footprints_of_val_ref(value);
                        read_spans.extend(self.footprints_of_val_ref(index));
                        self.sep_heap_write_symval(region, range, &v, active, read_spans);
                    } else {
                        self.resource_writes
                            .entry((resource_id.clone(), *component))
                            .or_default()
                            .push(ResourceWrite {
                                address: idx_node,
                                active,
                                value: v.clone(),
                            });
                    }
                    if res.kind == ResourceKind::Other && res.set_or_space == 99 {
                        return None;
                    }
                    if !self.enable_sep_heap {
                        let const_idx = match index {
                            ValueRef::ConstInt { value, .. } => format!("{value}"),
                            _ => "dyn".to_string(),
                        };
                        let key = format!(
                            "buf:s{}_b{}:{}:{component:?}",
                            res.set_or_space, res.binding_or_slot, const_idx
                        );
                        if const_idx == "dyn" {
                            self.trace.unknown_effects.push(OpaqueRef {
                                node: key.clone(),
                                op_name: "store_resource".into(),
                                reason: "observable dynamically addressed store".into(),
                            });
                        }
                        self.write_output(ObservableOutput {
                            key,
                            val: v,
                            reach_node: reach,
                            after_discard_node: active,
                            provenance: prov,
                        });
                    } else if node_is_opaque_tainted(self.dag, idx_node) {
                        self.trace.unknown_effects.push(OpaqueRef {
                            node: self.dag.name(idx_node).to_owned(),
                            op_name: "store_resource".into(),
                            reason: "opaque-tainted buffer store address".into(),
                        });
                    }
                }
                None
            }
            IrOp::TextureStore { texture_id, .. } => {
                // D3D bounds-checks image writes. Texture reads have independent symbolic results.
                // Keep this observable for whole-shader equivalence, outside the scalar buffer heap.
                self.trace.unknown_effects.push(OpaqueRef {
                    node: texture_id.clone(),
                    op_name: "dxil.textureStore".into(),
                    reason: "storage_image_write".into(),
                });
                None
            }
            IrOp::TextureSampleImplicitLod { texture_id, .. } => {
                self.trace.uniformity_sites.push(UniformitySiteEvent {
                    kind: UniformitySiteKind::ImplicitLod,
                    reach_node: reach,
                    active_after_discard: active,
                    provenance: prov,
                    detail: format!("implicit-LOD texture sample on '{texture_id}'"),
                });
                let suf = if self.thread_tag.is_empty() {
                    String::new()
                } else {
                    format!("_{}", self.thread_tag)
                };
                let fresh = self.dag.fresh_name("s");
                Some(self.make_symbolic_val(&format!("tex_{texture_id}_{fresh}{suf}"), ty))
            }
            IrOp::TextureSampleExplicitLod { texture_id, .. }
            | IrOp::TextureLoad { texture_id, .. } => {
                let suf = if self.thread_tag.is_empty() {
                    String::new()
                } else {
                    format!("_{}", self.thread_tag)
                };
                let fresh = self.dag.fresh_name("s");
                Some(self.make_symbolic_val(&format!("tex_exp_{texture_id}_{fresh}{suf}"), ty))
            }
            IrOp::Derivative { axis, .. } => {
                self.trace.uniformity_sites.push(UniformitySiteEvent {
                    kind: UniformitySiteKind::Derivative,
                    reach_node: reach,
                    active_after_discard: active,
                    provenance: prov,
                    detail: format!("quad derivative {axis:?}"),
                });
                let suf = if self.thread_tag.is_empty() {
                    String::new()
                } else {
                    format!("_{}", self.thread_tag)
                };
                let fresh = self.dag.fresh_name("d");
                Some(self.make_symbolic_val(&format!("deriv_{fresh}{suf}"), ty))
            }
            IrOp::ControlBarrier {
                exec_scope,
                mem_scope,
                semantics,
            } => {
                self.sep_heap.fence();
                if all_invocations
                    && exec_scope == "Workgroup"
                    && atomic::uav_fence(mem_scope, *semantics)
                {
                    self.uav_epoch += 1;
                }
                let kind = if exec_scope.eq_ignore_ascii_case("Subgroup") {
                    UniformitySiteKind::ControlBarrierSubgroup
                } else {
                    UniformitySiteKind::ControlBarrierWorkgroup
                };
                self.trace.uniformity_sites.push(UniformitySiteEvent {
                    kind,
                    reach_node: reach,
                    active_after_discard: active,
                    provenance: prov.clone(),
                    detail: format!("ControlBarrier(exec_scope={exec_scope})"),
                });
                let has_wg_sync_semantics = exec_scope.eq_ignore_ascii_case("Workgroup")
                    && ["Workgroup", "Device", "CrossDevice"]
                        .iter()
                        .any(|s| mem_scope.eq_ignore_ascii_case(s))
                    && semantics & 0x100 != 0
                    && (if self.enable_barrier_perm || self.enable_k_induction {
                        matches!(semantics & 0x1e, 0x08 | 0x10)
                    } else {
                        semantics & (0x8 | 0x10) != 0
                    });
                if self.enable_barrier_perm || self.enable_k_induction {
                    let iter_steps: Vec<(String, usize)> = self
                        .loop_stack
                        .iter()
                        .map(|f| (f.header_id.clone(), f.unroll_step))
                        .collect();
                    let iter_nodes: Vec<NodeId> = self
                        .loop_stack
                        .iter()
                        .flat_map(|f| f.iter_nodes.iter().copied())
                        .collect();
                    let dynamic_id = if iter_steps.is_empty() {
                        format!("{}#{}", self.cur_block_id, self.cur_inst_index)
                    } else {
                        let iv = iter_steps
                            .iter()
                            .map(|(h, s)| format!("{h}={s}"))
                            .collect::<Vec<_>>()
                            .join(",");
                        format!("{}#{}@iter[{iv}]", self.cur_block_id, self.cur_inst_index)
                    };
                    let static_barrier_ordinal = self
                        .static_barrier_ordinals
                        .get(&(self.cur_block_id.clone(), self.cur_inst_index))
                        .filter(|_| call_depth == 0)
                        .copied()
                        .unwrap_or(usize::MAX);
                    self.trace.dynamic_barriers.push(DynamicBarrierEvent {
                        dynamic_id,
                        static_block_id: self.cur_block_id.clone(),
                        static_inst_index: self.cur_inst_index,
                        static_barrier_ordinal,
                        is_control_barrier: true,
                        exec_scope: exec_scope.clone(),
                        mem_scope: mem_scope.clone(),
                        semantics: *semantics,
                        reach_node: reach,
                        active_node: active,
                        loop_nesting_depth: self.loop_stack.len() as u32,
                        loop_iter_steps: iter_steps,
                        loop_iter_nodes: iter_nodes.clone(),
                        shared_access_cursor: self.trace.shared_accesses.len(),
                        provenance: prov,
                    });
                    if has_wg_sync_semantics {
                        if all_invocations {
                            self.epoch += 1;
                        } else {
                            self.trace
                                .conditional_barriers
                                .push((self.trace.shared_accesses.len(), active));
                            self.trace.conditional_barrier_iters.push(iter_nodes);
                        }
                    }
                } else if has_wg_sync_semantics {
                    if all_invocations {
                        self.epoch += 1;
                    } else {
                        self.trace
                            .conditional_barriers
                            .push((self.trace.shared_accesses.len(), active));
                    }
                }
                None
            }
            IrOp::MemoryBarrier {
                mem_scope,
                semantics,
            } => {
                self.sep_heap.fence();
                // MemoryBarrier orders visibility within a thread without execution
                // synchronization across invocations, so it must not advance uav_epoch.
                if self.enable_barrier_perm || self.enable_k_induction {
                    let iter_steps: Vec<(String, usize)> = self
                        .loop_stack
                        .iter()
                        .map(|f| (f.header_id.clone(), f.unroll_step))
                        .collect();
                    let iter_nodes: Vec<NodeId> = self
                        .loop_stack
                        .iter()
                        .flat_map(|f| f.iter_nodes.iter().copied())
                        .collect();
                    let dynamic_id = if iter_steps.is_empty() {
                        format!("{}#{}", self.cur_block_id, self.cur_inst_index)
                    } else {
                        let iv = iter_steps
                            .iter()
                            .map(|(h, s)| format!("{h}={s}"))
                            .collect::<Vec<_>>()
                            .join(",");
                        format!("{}#{}@iter[{iv}]", self.cur_block_id, self.cur_inst_index)
                    };
                    let static_barrier_ordinal = self
                        .static_barrier_ordinals
                        .get(&(self.cur_block_id.clone(), self.cur_inst_index))
                        .filter(|_| call_depth == 0)
                        .copied()
                        .unwrap_or(usize::MAX);
                    self.trace.dynamic_barriers.push(DynamicBarrierEvent {
                        dynamic_id,
                        static_block_id: self.cur_block_id.clone(),
                        static_inst_index: self.cur_inst_index,
                        static_barrier_ordinal,
                        is_control_barrier: false,
                        exec_scope: String::new(),
                        mem_scope: mem_scope.clone(),
                        semantics: *semantics,
                        reach_node: reach,
                        active_node: active,
                        loop_nesting_depth: self.loop_stack.len() as u32,
                        loop_iter_steps: iter_steps,
                        loop_iter_nodes: iter_nodes,
                        shared_access_cursor: self.trace.shared_accesses.len(),
                        provenance: prov,
                    });
                }
                None
            }
            IrOp::WaveOp {
                wave_kind,
                intrinsic,
                args,
            } => {
                if let Some(zero) = intrinsic.and_then(|op| wave_zero(self.dag, op, args, ty)) {
                    return Some(zero);
                }
                let vote = matches!(intrinsic, Some(WaveIntrinsic::Any | WaveIntrinsic::All));
                if let [arg] = args.as_slice() {
                    // An executing invocation is itself an active participant.
                    // Idempotence does not require any peer reach assumption.
                    let literal = matches!(
                        arg,
                        ValueRef::ConstBool { .. }
                            | ValueRef::ConstInt { .. }
                            | ValueRef::ConstFloat { .. }
                    );
                    if (literal
                        || (call_depth == 0
                            && matches!(
                                self.ir.execution_model.stage,
                                ShaderStage::Cs | ShaderStage::Ps
                            )))
                        && self.uniform_wave_identity(*intrinsic, args, func)
                        && (!vote || ty == Some(&IrType::Bool))
                        && matches!(
                            ty,
                            Some(IrType::Bool | IrType::Int { .. } | IrType::Float { .. })
                        )
                    {
                        let value = self.eval_val_ref(arg, ty);
                        if value
                            .as_scalar()
                            .is_some_and(|v| self.dag.sort_of(v) == ir_type_to_sort(ty))
                        {
                            return Some(value);
                        }
                    }
                }
                if call_depth == 0
                    && self.loop_stack.is_empty()
                    && self.loop_wave.as_ref().is_none_or(|c| c.uniform)
                {
                    if let Some(value) = intrinsic
                        .and_then(|op| self.wave_at_site(func, op, args, ty, active, &prov))
                    {
                        return Some(value);
                    }
                }
                // Boolean votes are total. A missing active mask limits only
                // obligations that actually depend on the opaque result.
                if vote
                    && ty == Some(&IrType::Bool)
                    && matches!(args.as_slice(), [arg]
                    if matches!(self.eval_val_ref(arg, ty), SymVal::Scalar(v) if self.dag.sort_of(v) == Some(SmtSort::Bool)))
                {
                    return Some(self.symbolic_memory_value(
                        "wave_unresolved",
                        ty,
                        &[active],
                        true,
                    ));
                }
                self.trace.incomplete_control.push(OpaqueRef{
                    node:inst.result.clone().unwrap_or_default(), op_name:wave_kind.clone(),
                    reason:"wave membership, reconvergence, operand layout or uniform active target not established".into(),
                });
                Some(self.symbolic_memory_value("wave_unresolved", ty, &[active], true))
            }
            IrOp::Discard { cond } => {
                let c_node = cond.as_ref().map(|c| self.eval_bool(c));
                self.record_discard(reach, c_node);
                None
            }
            IrOp::Call { callee, args } => {
                let eval_args: Vec<SymVal> =
                    args.iter().map(|a| self.eval_val_ref(a, None)).collect();
                if let Some(target_fn) = self
                    .ir
                    .functions
                    .iter()
                    .find(|f| f.id == *callee || f.name == *callee)
                {
                    let frame = if self.enable_sep_heap {
                        let summary = self.summarize_ir_helper_footprint(target_fn, 0);
                        Some(self.sep_heap.split_frame_for_helper(&summary))
                    } else {
                        None
                    };
                    let spans: Vec<_> = if frame.is_some() {
                        args.iter().map(|a| self.footprints_of_val_ref(a)).collect()
                    } else {
                        Vec::new()
                    };
                    // A helper shares memory and effects, never the caller's SSA namespace.
                    let caller = Bindings::enter(self);
                    for (p, fp) in target_fn.params.iter().zip(spans) {
                        self.val_footprints.record(p.id.clone(), fp);
                    }
                    let ret = self.exec_function(
                        target_fn,
                        &eval_args,
                        active,
                        call_depth + 1,
                        all_invocations,
                    );
                    caller.restore(self);
                    if let Some(frame) = frame {
                        self.sep_heap.recombine_frame(frame);
                    }
                    ret
                } else {
                    self.trace.incomplete_control.push(OpaqueRef {
                        node: callee.clone(),
                        op_name: "call".into(),
                        reason: "missing callee".into(),
                    });
                    None
                }
            }
            IrOp::Frontier { intrinsic, .. } => {
                self.trace.incomplete_control.push(OpaqueRef {
                    node: format!("{intrinsic:?}"),
                    op_name: "frontier".into(),
                    reason: "requires the validated DXIL pipeline and pointer layout".into(),
                });
                None
            }
            IrOp::Opaque {
                op_name,
                reason,
                operands,
                ..
            } => {
                let mut deps = Vec::new();
                for o in operands {
                    self.eval_val_ref(o, None).flatten_scalars(&mut deps);
                }
                let sort = ir_type_to_sort(ty).unwrap_or(SmtSort::Fp(32));
                let node =
                    self.dag
                        .declare_opaque("opaque", sort, op_name.clone(), reason.clone(), deps);
                let node_name = self.dag.name(node).to_owned();
                if matches!(
                    inst.op,
                    IrOp::Opaque {
                        has_side_effects: true,
                        ..
                    }
                ) {
                    let effect = OpaqueRef {
                        node: node_name.clone(),
                        op_name: op_name.clone(),
                        reason: reason.clone(),
                    };
                    // Pass 3 still checks the selectors even if sampling or
                    // writing the chosen descriptor needs a missing history.
                    if !(op_name == "spirv.ImageWrite" && reason == "storage_image_write")
                        && !(reason == "heap footprint or write history unavailable"
                            && self.slice_target == SymExecSliceTarget::Pass3Safety)
                    {
                        self.trace.incomplete_control.push(effect.clone());
                    }
                    self.trace.unknown_effects.push(effect);
                }
                self.trace.opaque_nodes.push(OpaqueRef {
                    node: node_name,
                    op_name: op_name.clone(),
                    reason: reason.clone(),
                });
                if matches!(
                    ty,
                    Some(IrType::Vector { .. } | IrType::Array { .. } | IrType::Struct { .. })
                ) {
                    let prefix = self.dag.fresh_name("opaque_composite");
                    Some(self.symbolic_memory_value(&prefix, ty, &[node], true))
                } else {
                    Some(SymVal::Scalar(node))
                }
            }
        }
    }

    fn eval_ext_math(
        &mut self,
        func: MathFunc,
        args: &[ValueRef],
        fp_w: u16,
        active_reach: NodeId,
        prov: &[ProvenanceEntry],
    ) -> SymVal {
        let a0 = args
            .first()
            .map(|a| self.eval_fp(a, fp_w))
            .unwrap_or_else(|| self.dag.lit_f32(0.0));
        let unary_site = |dag: &mut SmtDag, name: &str, arg: NodeId, side: &str| {
            SymVal::Scalar(dag.declare_math_site(name, fp_w, vec![arg], None, side))
        };
        match func {
            MathFunc::Abs => {
                let expr = format!("(fp.abs {})", self.dag.name(a0));
                SymVal::Scalar(self.dag.define("fabs", SmtSort::Fp(fp_w), expr, vec![a0]))
            }
            MathFunc::FMin => {
                let a1 = args
                    .get(1)
                    .map(|a| self.eval_fp(a, fp_w))
                    .unwrap_or_else(|| self.dag.lit_f32(0.0));
                let expr = format!("(fp.min {} {})", self.dag.name(a0), self.dag.name(a1));
                SymVal::Scalar(
                    self.dag
                        .define("fmin", SmtSort::Fp(fp_w), expr, vec![a0, a1]),
                )
            }
            MathFunc::FMax => {
                let a1 = args
                    .get(1)
                    .map(|a| self.eval_fp(a, fp_w))
                    .unwrap_or_else(|| self.dag.lit_f32(0.0));
                let expr = format!("(fp.max {} {})", self.dag.name(a0), self.dag.name(a1));
                SymVal::Scalar(
                    self.dag
                        .define("fmax", SmtSort::Fp(fp_w), expr, vec![a0, a1]),
                )
            }
            MathFunc::FClamp => {
                let lo = args
                    .get(1)
                    .map(|a| self.eval_fp(a, fp_w))
                    .unwrap_or_else(|| self.dag.lit_f32(0.0));
                let hi = args
                    .get(2)
                    .map(|a| self.eval_fp(a, fp_w))
                    .unwrap_or_else(|| self.dag.lit_f32(1.0));
                let expr = format!(
                    "(fp.min {} (fp.max {} {}))",
                    self.dag.name(hi),
                    self.dag.name(lo),
                    self.dag.name(a0)
                );
                SymVal::Scalar(
                    self.dag
                        .define("fclamp", SmtSort::Fp(fp_w), expr, vec![a0, lo, hi]),
                )
            }
            MathFunc::Saturate => {
                let lo = fp_lit(0.0, fp_w);
                let hi = fp_lit(1.0, fp_w);
                let expr = format!("(fp.min {hi} (fp.max {lo} {}))", self.dag.name(a0));
                SymVal::Scalar(self.dag.define("sat", SmtSort::Fp(fp_w), expr, vec![a0]))
            }
            MathFunc::Sqrt | MathFunc::Log2 => {
                let x = self.hw_fp.flush_subnormal_if_mode(self.dag, a0, fp_w, true);
                let (op, cmp) = if func == MathFunc::Sqrt {
                    ("sqrt", "fp.geq")
                } else {
                    ("log2", "fp.gt")
                };
                let expr = format!("(not ({cmp} {} {}))", self.dag.name(x), fp_lit(0.0, fp_w));
                let bad = self.dag.define("math_domain", SmtSort::Bool, expr, vec![x]);
                self.trace.domain_hazards.push(DomainHazardEvent {
                    address: None,
                    check_id: format!("pass3.domain.{op}"),
                    hazard_cond: bad,
                    reach_node: active_reach,
                    provenance: prov.to_vec(),
                    detail: format!("invalid {op} operand (FP{fp_w})"),
                });
                if func == MathFunc::Log2 {
                    return unary_site(self.dag, "log2", a0, &self.side);
                }
                let n = self.hw_fp.fsqrt(self.dag, a0, fp_w);
                SymVal::Scalar(n)
            }
            MathFunc::Rsqrt => {
                let a_daz = self.hw_fp.flush_subnormal_if_mode(self.dag, a0, fp_w, true);
                let z = fp_lit(0.0, fp_w);
                let hz_expr = format!("(not (fp.gt {} {z}))", self.dag.name(a_daz));
                let hz = self
                    .dag
                    .define("rsqrt_dom", SmtSort::Bool, hz_expr, vec![a_daz]);
                self.trace.domain_hazards.push(DomainHazardEvent {
                    address: None,
                    check_id: "pass3.domain.rsqrt".into(),
                    hazard_cond: hz,
                    reach_node: active_reach,
                    provenance: prov.to_vec(),
                    detail: format!("rsqrt non-positive operand (FP{fp_w})"),
                });
                let site =
                    self.dag
                        .declare_math_site("rsqrt", fp_w, vec![a0], None, self.side.as_str());
                SymVal::Scalar(site)
            }
            MathFunc::Rcp => {
                let a_daz = self.hw_fp.flush_subnormal_if_mode(self.dag, a0, fp_w, true);
                let hz_expr = format!("(fp.isZero {})", self.dag.name(a_daz));
                let hz = self.dag.define("rcp0", SmtSort::Bool, hz_expr, vec![a_daz]);
                self.trace.domain_hazards.push(DomainHazardEvent {
                    address: None,
                    check_id: "pass3.domain.rcp".into(),
                    hazard_cond: hz,
                    reach_node: active_reach,
                    provenance: prov.to_vec(),
                    detail: format!("rcp of zero (FP{fp_w})"),
                });
                let site =
                    self.dag
                        .declare_math_site("rcp", fp_w, vec![a0], None, self.side.as_str());
                SymVal::Scalar(site)
            }
            MathFunc::Acos | MathFunc::Asin | MathFunc::Atan => {
                let op = match func {
                    MathFunc::Acos => "acos",
                    MathFunc::Asin => "asin",
                    _ => "atan",
                };
                let x = self.dag.name(a0);
                let (expr, domain) = if func == MathFunc::Atan {
                    (
                        format!("(or (fp.isNaN {x}) (fp.isInfinite {x}))"),
                        "finite real",
                    )
                } else {
                    // Negating ordered <= also catches NaN. Both endpoints are valid.
                    (
                        format!("(not (fp.leq (fp.abs {x}) {}))", fp_lit(1.0, fp_w)),
                        "[-1, 1]",
                    )
                };
                let hz = self
                    .dag
                    .define("inverse_trig_dom", SmtSort::Bool, expr, vec![a0]);
                self.trace.domain_hazards.push(DomainHazardEvent {
                    address: None,
                    check_id: format!("pass3.domain.{op}"),
                    hazard_cond: hz,
                    reach_node: active_reach,
                    provenance: prov.to_vec(),
                    detail: format!("{op} operand outside {domain} (FP{fp_w})"),
                });
                // No accuracy, range or finiteness axiom for the hardware result.
                unary_site(self.dag, op, a0, &self.side)
            }
            MathFunc::Tan => unary_site(self.dag, "tan", a0, &self.side),
            MathFunc::Sin => unary_site(self.dag, "sin", a0, &self.side),
            MathFunc::Cos => unary_site(self.dag, "cos", a0, &self.side),
            MathFunc::Exp2 => unary_site(self.dag, "exp2", a0, &self.side),

            MathFunc::Pow => {
                let a1 = args
                    .get(1)
                    .map(|a| self.eval_fp(a, fp_w))
                    .unwrap_or_else(|| self.dag.lit_f32(1.0));
                let const_exp = args.get(1).and_then(|r| match r {
                    ValueRef::ConstFloat { bits, width: 32 } => {
                        Some(f64::from(f32::from_bits(*bits as u32)))
                    }
                    _ => None,
                });
                let site = self.dag.declare_math_site(
                    "pow",
                    fp_w,
                    vec![a0, a1],
                    const_exp,
                    self.side.as_str(),
                );
                SymVal::Scalar(site)
            }
            MathFunc::Floor => {
                let expr = format!("(fp.roundToIntegral RTN {})", self.dag.name(a0));
                SymVal::Scalar(self.dag.define("floor", SmtSort::Fp(fp_w), expr, vec![a0]))
            }
            MathFunc::Ceil => {
                let expr = format!("(fp.roundToIntegral RTP {})", self.dag.name(a0));
                SymVal::Scalar(self.dag.define("ceil", SmtSort::Fp(fp_w), expr, vec![a0]))
            }
            MathFunc::RoundEven => {
                let expr = format!("(fp.roundToIntegral RNE {})", self.dag.name(a0));
                SymVal::Scalar(self.dag.define("rne", SmtSort::Fp(fp_w), expr, vec![a0]))
            }
            MathFunc::Trunc => {
                let expr = format!("(fp.roundToIntegral RTZ {})", self.dag.name(a0));
                SymVal::Scalar(self.dag.define("rtrunc", SmtSort::Fp(fp_w), expr, vec![a0]))
            }
            MathFunc::Fract => {
                let expr = format!("(fp.roundToIntegral RTN {})", self.dag.name(a0));
                let fl = self.dag.define("floor", SmtSort::Fp(fp_w), expr, vec![a0]);
                SymVal::Scalar(self.hw_fp.fsub(self.dag, a0, fl, fp_w))
            }
            MathFunc::Dot | MathFunc::Length | MathFunc::Normalize => {
                let vector = args.first().map(|a| self.eval_val_ref(a, None));
                let mut xs = Vec::new();
                if let Some(v) = vector.as_ref() {
                    v.flatten_scalars(&mut xs);
                }
                let mut ys = Vec::new();
                if func == MathFunc::Dot {
                    if let Some(other) = args.get(1) {
                        self.eval_val_ref(other, None).flatten_scalars(&mut ys);
                    }
                } else {
                    ys.clone_from(&xs);
                }
                if xs.len() != ys.len() || xs.is_empty() {
                    return SymVal::Scalar(self.dag.declare_opaque(
                        "dot",
                        SmtSort::Fp(fp_w),
                        "dot",
                        "incompatible vector dimensions",
                        xs,
                    ));
                }
                let mut dot = None;
                for (&x, &y) in xs.iter().zip(&ys) {
                    let product = self.hw_fp.fmul(self.dag, x, y, fp_w);
                    dot = Some(
                        dot.map_or(product, |acc| self.hw_fp.fadd(self.dag, acc, product, fp_w)),
                    );
                }
                let dot = dot.unwrap_or(a0);
                if func == MathFunc::Dot {
                    return SymVal::Scalar(dot);
                }
                let length = self.hw_fp.fsqrt(self.dag, dot, fp_w);
                if func == MathFunc::Length {
                    return SymVal::Scalar(length);
                }
                let scalar = !matches!(vector, Some(SymVal::Composite(_)));
                let mut normalized: Vec<_> = xs
                    .into_iter()
                    .map(|x| SymVal::Scalar(self.hw_fp.fdiv(self.dag, x, length, fp_w)))
                    .collect();
                if scalar {
                    normalized.pop().unwrap_or(SymVal::Scalar(a0))
                } else {
                    SymVal::Composite(normalized)
                }
            }
            MathFunc::Fma => {
                let b = args.get(1).map(|r| self.eval_fp(r, fp_w)).unwrap_or(a0);
                let c = args.get(2).map(|r| self.eval_fp(r, fp_w)).unwrap_or(a0);
                SymVal::Scalar(self.hw_fp.fma(self.dag, a0, b, c, fp_w))
            }
        }
    }

    fn bin_bv(&mut self, lhs: &ValueRef, rhs: &ValueRef, w: u16, op: &str) -> SymVal {
        let a = self.eval_bv(lhs, w);
        let b = self.eval_bv(rhs, w);
        let expr = format!("({op} {} {})", self.dag.name(a), self.dag.name(b));
        SymVal::Scalar(self.dag.define(op, SmtSort::Bv(w), expr, vec![a, b]))
    }

    fn bin_fp(&mut self, lhs: &ValueRef, rhs: &ValueRef, w: u16, op: FpBin) -> SymVal {
        let a = self.eval_fp(lhs, w);
        let b = self.eval_fp(rhs, w);
        let n = match op {
            FpBin::Add => self.hw_fp.fadd(self.dag, a, b, w),
            FpBin::Sub => self.hw_fp.fsub(self.dag, a, b, w),
        };
        SymVal::Scalar(n)
    }

    fn eval_bv(&mut self, v: &ValueRef, width: u16) -> NodeId {
        let sv = self.eval_val_ref(
            v,
            Some(&IrType::Int {
                width,
                signed: false,
            }),
        );
        let Some(s) = sv.as_scalar() else {
            let mut deps = Vec::new();
            sv.flatten_scalars(&mut deps);
            return self.dag.declare_opaque(
                "bad_index",
                SmtSort::Bv(width),
                "index",
                "non-scalar integer operand",
                deps,
            );
        };
        match self.dag.sort_of(s) {
            Some(SmtSort::Bv(w)) if w == width => s,
            Some(SmtSort::Bv(w)) if w < width => {
                let diff = width - w;
                let expr = format!("((_ zero_extend {diff}) {})", self.dag.name(s));
                self.dag
                    .define("bv_zext", SmtSort::Bv(width), expr, vec![s])
            }
            Some(SmtSort::Bv(w)) if w > width => {
                let expr = format!("((_ extract {} 0) {})", width - 1, self.dag.name(s));
                self.dag
                    .define("bv_trunc", SmtSort::Bv(width), expr, vec![s])
            }
            Some(SmtSort::Bool) => {
                let one = self.dag.lit_bv(1, width);
                let zero = self.dag.lit_bv(0, width);
                let expr = format!(
                    "(ite {} {} {})",
                    self.dag.name(s),
                    self.dag.name(one),
                    self.dag.name(zero)
                );
                self.dag
                    .define("b2bv", SmtSort::Bv(width), expr, vec![s, one, zero])
            }
            _ => self.dag.declare_opaque(
                "bad_index",
                SmtSort::Bv(width),
                "index",
                "non-integer operand",
                vec![s],
            ),
        }
    }

    fn eval_fp(&mut self, v: &ValueRef, width: u16) -> NodeId {
        let sv = self.eval_val_ref(v, Some(&IrType::Float { width }));
        let Some(s) = sv.as_scalar() else {
            let mut deps = Vec::new();
            sv.flatten_scalars(&mut deps);
            return self.dag.declare_opaque(
                "bad_fp",
                SmtSort::Fp(width),
                "float",
                "non-scalar floating operand",
                deps,
            );
        };
        match self.dag.sort_of(s) {
            Some(SmtSort::Fp(w)) if w == width => s,
            Some(SmtSort::Fp(_)) => {
                let (eb, sb) = match width {
                    16 => (5, 11),
                    32 => (8, 24),
                    _ => (11, 53),
                };
                let expr = format!("((_ to_fp {eb} {sb}) RNE {})", self.dag.name(s));
                self.dag
                    .define("fp_cast", SmtSort::Fp(width), expr, vec![s])
            }
            _ => self.dag.declare_opaque(
                "bad_fp",
                SmtSort::Fp(width),
                "float",
                "non-floating operand",
                vec![s],
            ),
        }
    }

    fn eval_bool(&mut self, v: &ValueRef) -> NodeId {
        let value = self.eval_val_ref(v, Some(&IrType::Bool));
        match value {
            SymVal::Scalar(node) => self.ensure_bool(node),
            SymVal::Composite(_) => {
                let mut deps = Vec::new();
                value.flatten_scalars(&mut deps);
                self.dag.declare_opaque(
                    "predicate",
                    SmtSort::Bool,
                    "condition",
                    "expected a scalar predicate",
                    deps,
                )
            }
        }
    }

    fn ensure_bool(&mut self, node: NodeId) -> NodeId {
        match self.dag.sort_of(node) {
            Some(SmtSort::Bool) => node,
            Some(SmtSort::Bv(w)) => {
                let z = self.dag.lit_bv(0, w);
                let expr = format!("(distinct {} {})", self.dag.name(node), self.dag.name(z));
                self.dag.define("bv2b", SmtSort::Bool, expr, vec![node, z])
            }
            _ => self.dag.declare_opaque(
                "predicate",
                SmtSort::Bool,
                "condition",
                "non-boolean condition",
                vec![node],
            ),
        }
    }

    fn infer_fp_width_of_ref(&self, v: &ValueRef) -> Option<u16> {
        match v {
            ValueRef::ConstFloat { width, .. } => Some(*width),
            ValueRef::Ssa { id } => {
                let sv = self.vals.get(id)?;
                let n = sv.as_scalar()?;
                match self.dag.sort_of(n) {
                    Some(SmtSort::Fp(w)) => Some(w),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn eval_val_ref(&mut self, v: &ValueRef, hint: Option<&IrType>) -> SymVal {
        let value = match v {
            ValueRef::Ssa { id } => self
                .vals
                .get(id)
                .cloned()
                .unwrap_or_else(|| self.make_symbolic_val(&format!("sym_{id}"), hint)),
            ValueRef::ConstBool { value } => SymVal::Scalar(self.dag.lit_bool(*value)),
            ValueRef::ConstInt { value, width, .. } => {
                SymVal::Scalar(self.dag.lit_bv(*value as u64, *width))
            }
            ValueRef::ConstFloat { bits, width } => {
                SymVal::Scalar(self.dag.lit_fp_bits(*bits, *width))
            }
            ValueRef::Undef { ty } => {
                let fresh = self.dag.fresh_name("undef");
                self.make_symbolic_val(&fresh, Some(ty))
            }
        };
        match (self.operand_lane, value) {
            (Some(i), SymVal::Composite(lanes)) => lanes
                .get(i)
                .cloned()
                .unwrap_or_else(|| self.symbolic_memory_value("vector_width", hint, &[], true)),
            (_, value) => value,
        }
    }

    fn make_symbolic_val_at(
        &mut self,
        memory: &str,
        name: &str,
        index: NodeId,
        fixed: Option<i64>,
        ty: Option<&IrType>,
    ) -> SymVal {
        match ty {
            Some(IrType::Vector { elem, len }) => SymVal::Composite(
                (0..*len)
                    .map(|i| {
                        self.make_symbolic_val_at(
                            &format!("{memory}_c{i}"),
                            &format!("{name}_c{i}"),
                            index,
                            fixed,
                            Some(elem),
                        )
                    })
                    .collect(),
            ),
            Some(IrType::Struct { fields, .. }) => SymVal::Composite(
                fields
                    .iter()
                    .enumerate()
                    .map(|(i, field)| {
                        self.make_symbolic_val_at(
                            &format!("{memory}_f{i}"),
                            &format!("{name}_f{i}"),
                            index,
                            fixed,
                            Some(field),
                        )
                    })
                    .collect(),
            ),
            Some(IrType::Array {
                elem, len: Some(n), ..
            }) if *n <= 16 => SymVal::Composite(
                (0..*n)
                    .map(|i| {
                        self.make_symbolic_val_at(
                            &format!("{memory}_e{i}"),
                            &format!("{name}_e{i}"),
                            index,
                            fixed,
                            Some(elem),
                        )
                    })
                    .collect(),
            ),
            _ => {
                let sort = ir_type_to_sort(ty).unwrap_or(SmtSort::Bv(32));
                // DXIL can fetch the same four CBV words through both integer
                // and float loads. A contract binds one physical word, even
                // when the first load uses another interpretation of its bits.
                let storage = if fixed.is_some()
                    && name.starts_with("ubo_s")
                    && self.ir.producer.name == "sv_dxil_frontend"
                    && matches!(sort, SmtSort::Bv(32) | SmtSort::Fp(32))
                {
                    self.descriptors
                        .and_then(|dc| {
                            dc.symbols.iter().find_map(|s| {
                                if s.binding_source.as_deref().unwrap_or(&s.name) != name {
                                    return None;
                                }
                                match s.ty.as_str() {
                                    "fp32" | "f32" => Some(SmtSort::Fp(32)),
                                    "bv32" | "u32" | "i32" => Some(SmtSort::Bv(32)),
                                    _ => None,
                                }
                            })
                        })
                        .unwrap_or(sort)
                } else {
                    sort
                };
                let raw = self
                    .dag
                    .initial_memory_read(memory, name, index, fixed, storage);
                SymVal::Scalar(if storage == sort {
                    raw
                } else {
                    self.dag.bitcast(raw, sort)
                })
            }
        }
    }

    fn resource_heap_region(&self, res: &ResourceDecl) -> HeapRegionId {
        if res.kind == ResourceKind::Other && res.set_or_space == 99 {
            HeapRegionId::RegisterSlot {
                space: format!("local_{}_{}", res.id, self.thread_tag),
                index: res.binding_or_slot,
            }
        } else {
            HeapRegionId::Buffer(format!("s{}_b{}", res.set_or_space, res.binding_or_slot))
        }
    }

    fn footprints_of_val_ref(&self, v: &ValueRef) -> Vec<AccessSpan> {
        match v {
            ValueRef::Ssa { id } => self.val_footprints.get(id).to_vec(),
            _ => Vec::new(),
        }
    }

    fn sep_heap_read_symval(
        &mut self,
        region: &HeapRegionId,
        range: &SymByteRange,
        reach: NodeId,
        ty: Option<&IrType>,
        mem_name: &str,
    ) -> SymVal {
        match ty {
            Some(IrType::Struct { fields, .. }) => {
                let mut field_vals = Vec::with_capacity(fields.len());
                let mut cur_off = 0u32;
                for f in fields {
                    let f_bytes = f.byte_size().unwrap_or(4).clamp(1, 4096) as u32;
                    let sub_range = shift_byte_range(self.dag, range, cur_off, f_bytes);
                    field_vals.push(self.sep_heap_read_symval(
                        region,
                        &sub_range,
                        reach,
                        Some(f),
                        mem_name,
                    ));
                    cur_off = cur_off.saturating_add(f_bytes);
                }
                SymVal::Composite(field_vals)
            }
            Some(IrType::Array {
                elem,
                len: Some(n),
                stride,
            }) if *n <= 64 => {
                let elem_bytes = elem.byte_size().unwrap_or(4).clamp(1, 4096) as u32;
                let step = stride.unwrap_or(elem_bytes).max(elem_bytes);
                let mut elems = Vec::with_capacity(*n as usize);
                for i in 0..(*n as u32) {
                    let sub_range =
                        shift_byte_range(self.dag, range, i.saturating_mul(step), elem_bytes);
                    elems.push(self.sep_heap_read_symval(
                        region,
                        &sub_range,
                        reach,
                        Some(elem),
                        mem_name,
                    ));
                }
                SymVal::Composite(elems)
            }
            Some(IrType::Vector { elem, len }) => {
                let elem_bytes = elem.byte_size().unwrap_or(4).clamp(1, 8) as u32;
                let mut lanes = Vec::with_capacity(*len as usize);
                for i in 0..*len {
                    let sub_range =
                        shift_byte_range(self.dag, range, i.saturating_mul(elem_bytes), elem_bytes);
                    lanes.push(self.sep_heap_read_symval(
                        region,
                        &sub_range,
                        reach,
                        Some(elem),
                        mem_name,
                    ));
                }
                SymVal::Composite(lanes)
            }
            _ => {
                let sort =
                    ir_type_to_sort(ty).unwrap_or(SmtSort::Bv((range.byte_len.min(8) * 8) as u16));
                let node = self
                    .sep_heap
                    .read(self.dag, region, range, reach, sort, mem_name);
                SymVal::Scalar(node)
            }
        }
    }

    fn sep_heap_write_symval(
        &mut self,
        region: HeapRegionId,
        range: SymByteRange,
        val: &SymVal,
        reach: NodeId,
        read_spans: Vec<AccessSpan>,
    ) {
        let mut scalars = Vec::new();
        val.flatten_scalars(&mut scalars);
        if scalars.is_empty() {
            return;
        }
        if scalars.len() == 1 {
            let s = scalars[0];
            let has_opq =
                range.is_addr_opaque_tainted(self.dag) || node_is_opaque_tainted(self.dag, reach);
            let eff = EffectFootprint::write_only(region.clone(), range.clone())
                .with_reads(read_spans)
                .with_barrier_or_opaque(has_opq);
            self.sep_heap
                .write(self.dag, region, range, s, reach, eff, vec![]);
            return;
        }
        let lane_sizes: Vec<u32> = scalars
            .iter()
            .map(|&s| match self.dag.sort_of(s) {
                Some(SmtSort::Bv(w) | SmtSort::Fp(w)) => u32::from(w.div_ceil(8)).clamp(1, 8),
                _ => 4,
            })
            .collect();
        let total_bytes: u32 = lane_sizes.iter().copied().sum();
        let mut full_range = range.clone();
        full_range.byte_len = total_bytes.max(1);
        let mut cur_off = 0u32;
        for (&s, &lane_bytes) in scalars.iter().zip(lane_sizes.iter()) {
            let lane_range = shift_byte_range(self.dag, &range, cur_off, lane_bytes);
            let has_opq = lane_range.is_addr_opaque_tainted(self.dag)
                || node_is_opaque_tainted(self.dag, reach);
            let eff = EffectFootprint::write_only(region.clone(), full_range.clone())
                .with_reads(read_spans.clone())
                .with_barrier_or_opaque(has_opq);
            self.sep_heap
                .write(self.dag, region.clone(), lane_range, s, reach, eff, vec![]);
            cur_off = cur_off.saturating_add(lane_bytes);
        }
    }

    fn summarize_ir_helper_footprint(
        &mut self,
        func: &IrFunction,
        depth: usize,
    ) -> HelperFootprintSummary {
        let mut summary = HelperFootprintSummary::default();
        if depth > 8 {
            summary.has_unknown_effect = true;
            return summary;
        }
        for blk in &func.blocks {
            for inst in &blk.instructions {
                match &inst.op {
                    IrOp::LoadStructured { resource_id, .. } => {
                        if let Some(res) = self.ir.resource_by_id(resource_id) {
                            summary.add_read(self.resource_heap_region(res), None);
                        } else {
                            summary.has_unknown_effect = true;
                        }
                    }
                    IrOp::LoadResource {
                        resource_id,
                        index,
                        component,
                        ..
                    } => {
                        if let Some(res) = self.ir.resource_by_id(resource_id) {
                            let region = self.resource_heap_region(res);
                            let Some(access_bytes) = inst
                                .ty
                                .as_ref()
                                .and_then(IrType::byte_size)
                                .and_then(|n| u32::try_from(n).ok())
                                .filter(|&n| (1..=16).contains(&n))
                            else {
                                summary.add_read(region, None);
                                continue;
                            };
                            let stride = resource_elem_stride(res, *component, access_bytes);
                            let member_off = component.unwrap_or(0).saturating_mul(4);
                            let range = match index {
                                ValueRef::ConstInt { value, .. } => {
                                    let off = (*value as u32)
                                        .wrapping_mul(stride)
                                        .wrapping_add(member_off);
                                    Some(SymByteRange::from_const_bytes(
                                        self.dag,
                                        off,
                                        access_bytes,
                                    ))
                                }
                                _ => None,
                            };
                            summary.add_read(region, range);
                        } else {
                            summary.has_unknown_effect = true;
                        }
                    }
                    IrOp::StoreResource {
                        resource_id,
                        index,
                        component,
                        value,
                        ..
                    } => {
                        if let Some(res) = self.ir.resource_by_id(resource_id) {
                            let region = self.resource_heap_region(res);
                            let Some(val_bytes) = infer_val_ref_byte_size(func, value)
                                .and_then(|n| u32::try_from(n).ok())
                                .filter(|&n| (1..=16).contains(&n))
                            else {
                                summary.add_write(region, None);
                                continue;
                            };
                            let stride = resource_elem_stride(res, *component, val_bytes);
                            let member_off = component.unwrap_or(0).saturating_mul(4);
                            let range = match index {
                                ValueRef::ConstInt { value, .. } => {
                                    let off = (*value as u32)
                                        .wrapping_mul(stride)
                                        .wrapping_add(member_off);
                                    Some(SymByteRange::from_const_bytes(self.dag, off, val_bytes))
                                }
                                _ => None,
                            };
                            summary.add_write(region, range);
                        } else {
                            summary.has_unknown_effect = true;
                        }
                    }
                    IrOp::LoadShared { shared_id, .. } => {
                        summary.add_read(HeapRegionId::Shared(shared_id.clone()), None);
                    }
                    IrOp::StoreShared { shared_id, .. } | IrOp::AtomicShared { shared_id, .. } => {
                        summary.add_write(HeapRegionId::Shared(shared_id.clone()), None);
                    }
                    IrOp::AtomicResource { resource_id, .. }
                    | IrOp::DxilResourceAtomic { resource_id, .. } => {
                        if let Some(res) = self.ir.resource_by_id(resource_id) {
                            summary.add_write(self.resource_heap_region(res), None);
                        }
                        summary.has_unknown_effect = true;
                    }
                    IrOp::Call { callee, .. } => {
                        if let Some(sub) = self
                            .ir
                            .functions
                            .iter()
                            .find(|f| f.id == *callee || f.name == *callee)
                        {
                            let sub_sum = self.summarize_ir_helper_footprint(sub, depth + 1);
                            summary.reads.extend(sub_sum.reads);
                            summary.writes.extend(sub_sum.writes);
                            summary.has_unknown_effect |= sub_sum.has_unknown_effect;
                        } else {
                            summary.has_unknown_effect = true;
                        }
                    }
                    IrOp::Opaque {
                        has_side_effects: true,
                        ..
                    }
                    | IrOp::ControlBarrier { .. }
                    | IrOp::MemoryBarrier { .. } => {
                        summary.has_unknown_effect = true;
                    }
                    _ => {}
                }
            }
        }
        summary
    }

    fn make_symbolic_val(&mut self, prefix: &str, ty: Option<&IrType>) -> SymVal {
        self.symbolic_memory_value(prefix, ty, &[], false)
    }

    fn symbolic_memory_value(
        &mut self,
        prefix: &str,
        ty: Option<&IrType>,
        deps: &[NodeId],
        opaque: bool,
    ) -> SymVal {
        match ty {
            Some(IrType::Vector { elem, len }) => {
                let elems = (0..*len)
                    .map(|i| {
                        self.symbolic_memory_value(
                            &format!("{prefix}_c{i}"),
                            Some(elem),
                            deps,
                            opaque,
                        )
                    })
                    .collect();
                SymVal::Composite(elems)
            }
            Some(IrType::Struct { fields, .. }) => {
                let elems = fields
                    .iter()
                    .enumerate()
                    .map(|(i, f)| {
                        self.symbolic_memory_value(&format!("{prefix}_f{i}"), Some(f), deps, opaque)
                    })
                    .collect();
                SymVal::Composite(elems)
            }
            Some(IrType::Array {
                elem, len: Some(n), ..
            }) if *n <= 16 => {
                let elems = (0..*n)
                    .map(|i| {
                        self.symbolic_memory_value(
                            &format!("{prefix}_e{i}"),
                            Some(elem),
                            deps,
                            opaque,
                        )
                    })
                    .collect();
                SymVal::Composite(elems)
            }
            _ => {
                let sort = ir_type_to_sort(ty).unwrap_or(SmtSort::Bv(32));
                SymVal::Scalar(if opaque {
                    self.dag.declare_opaque(
                        prefix,
                        sort,
                        "memory_history",
                        "producer or prior writes are not summarized",
                        deps.to_vec(),
                    )
                } else {
                    self.dag
                        .declare_const_with_deps(prefix, sort, deps.to_vec())
                })
            }
        }
    }

    /// Construct a fresh sub-executor sharing the caller's `SmtDag`, `tid_nodes`, and
    /// initial SSA valuation — used by k-induction (`k_induction.rs`) to execute exact Base
    /// Case (`0..k-1`) and Inductive Step (`k -> k+1`) iterations with 100% identical IR semantics.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_for_subregion(
        ir: &'a CoreSsaIr,
        dag: &'a mut SmtDag,
        side: &str,
        thread_tag: &str,
        tid_nodes: [NodeId; 3],
        thread_bounds_assertions: Vec<String>,
        init_vals: BTreeMap<String, SymVal>,
        ever_discarded: NodeId,
        enable_sep_heap: bool,
        enable_barrier_perm: bool,
        enable_k_induction: bool,
        max_loop_unroll: usize,
        loop_stack: Vec<ActiveLoopFrame>,
    ) -> Self {
        let init_true = dag.lit_bool(true);
        let hw_fp = HardwareFpLowering::new(ir.execution_model.fp_model.clone());
        let static_barrier_ordinals = enumerate_static_barriers(ir)
            .into_iter()
            .map(|s| ((s.block_id, s.inst_index), s.static_ordinal))
            .collect();
        Self {
            ir,
            dag,
            hw_fp,
            descriptors: None,
            bindings: StaticBindings::default(),
            disjoint_static_srv_uav: false,
            side: side.to_string(),
            thread_tag: thread_tag.to_string(),
            max_loop_unroll,
            enable_sep_heap,
            enable_barrier_perm,
            enable_k_induction,
            slice_target: SymExecSliceTarget::Full,
            coi_slice: None,
            nested_loop_steps_used: 0,
            nested_loop_step_budget: DEFAULT_NESTED_LOOP_STEP_BUDGET,
            in_havoc_region: false,
            sep_heap: if enable_sep_heap {
                SepHeap::new()
            } else {
                SepHeap::default()
            },
            val_footprints: ValFootprintMap::new(),
            epoch: 0,
            uav_epoch: 0,
            abstract_memory_history: true,
            writes: ExternalWrites::collect(ir),
            loop_stack,
            static_barrier_ordinals,
            cur_block_id: String::new(),
            cur_inst_index: 0,
            vals: init_vals,
            shared_mem_state: BTreeMap::new(),
            reach_rules: BTreeMap::new(),
            resource_writes: BTreeMap::new(),
            prefixes: BTreeMap::new(),
            loop_wave: None,
            operand_lane: None,
            fmul_origins: BTreeMap::new(),
            trace: ExecTrace {
                used_disjoint_srv_uav_premise: false,
                thread_tag: thread_tag.to_string(),
                thread_bounds_assertions,
                tid_nodes,
                append_sites: Vec::new(),
                uav_accesses: Vec::new(),
                shared_accesses: Vec::new(),
                buffer_accesses: Vec::new(),
                summarized_uavs: Vec::new(),
                quad_sites: Vec::new(),
                summarized_shared: Vec::new(),
                break_iterations: Vec::new(),
                vote_witnesses: Vec::new(),
                opaque_join_phis: Vec::new(),
                domain_hazards: Vec::new(),
                fp_orders: Vec::new(),
                uniformity_sites: Vec::new(),
                outputs: BTreeMap::new(),
                ever_discarded,
                live_at_end: init_true,
                opaque_nodes: Vec::new(),
                incomplete_control: Vec::new(),
                unknown_effects: Vec::new(),
                conditional_barriers: Vec::new(),
                conditional_barrier_iters: Vec::new(),
                dynamic_barriers: Vec::new(),
                pending_deep_loops: Vec::new(),
                sep_heap_stats: if enable_sep_heap {
                    SepHeapReceiptStats::enabled_empty()
                } else {
                    SepHeapReceiptStats::disabled()
                },
                sep_heap: None,
                sliced_insts_skipped: 0,
                havoc_loops_abstracted: 0,
                budget_exhausted: false,
            },
        }
    }

    /// Execute one iteration of a structured loop (`header` -> `body_blocks`) given current
    /// incoming edge reachability into `header`, with optional direct symbolic header PHI override
    /// (for k-induction's Inductive Step).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_one_loop_step<'b>(
        &mut self,
        func: &'b IrFunction,
        header_id: &'b str,
        merge_block: &'b str,
        body_blocks: &[&'b str],
        header_reach: NodeId,
        incoming_edge_reach: &BTreeMap<(&'b str, &'b str), NodeId>,
        header_phi_override: Option<&BTreeMap<String, SymVal>>,
        step_index: usize,
        allow_nested_k_ind: bool,
    ) -> LoopStepResult<'b> {
        let block_map: BTreeMap<&str, &IrBlock> =
            func.blocks.iter().map(|b| (b.id.as_str(), b)).collect();
        let entry_id = func.blocks.first().map_or(header_id, |b| b.id.as_str());
        let block_order = compute_rpo(entry_id, &block_map);
        let Some(&hdr_blk) = block_map.get(header_id) else {
            return LoopStepResult::failed();
        };
        let mut local_edges = incoming_edge_reach.clone();
        let mut block_reach = BTreeMap::new();
        block_reach.insert(header_id, header_reach);

        let saved_k = self.enable_k_induction;
        self.enable_k_induction = allow_nested_k_ind;
        if let Some(overrides) = header_phi_override {
            for phi in &hdr_blk.phis {
                if let Some(v) = overrides.get(&phi.result) {
                    self.vals.insert(phi.result.clone(), v.clone());
                } else if let Some(v) = self.eval_phi(phi, &hdr_blk.id, &local_edges) {
                    self.vals.insert(phi.result.clone(), v);
                }
            }
            let _ = self.exec_block_body_and_terminator(
                func,
                hdr_blk,
                header_reach,
                false,
                &mut local_edges,
                0,
            );
        } else {
            let _ = self.exec_block(func, hdr_blk, header_reach, false, &mut local_edges, 0);
        }

        let control_phis = match &hdr_blk.structured_control {
            Some(StructuredControl::LoopMerge { continue_block, .. }) => loop_control_phis(
                hdr_blk,
                body_blocks,
                &block_map,
                merge_block,
                continue_block,
            ),
            _ => return LoopStepResult::failed(),
        };
        let iter_nodes = self.loop_control_nodes(&control_phis);
        let mut hdr_phi_vals = BTreeMap::new();
        for phi in &hdr_blk.phis {
            if let Some(v) = self.vals.get(&phi.result).cloned() {
                hdr_phi_vals.insert(phi.result.clone(), v);
            }
        }

        let mut body_entry_nodes: Vec<NodeId> = Vec::new();
        for tgt in hdr_blk.terminator.targets() {
            if tgt != merge_block {
                if let Some(&r) = local_edges.get(&(header_id, tgt)) {
                    body_entry_nodes.push(r);
                }
            }
        }
        let body_entry_reach = match body_entry_nodes.as_slice() {
            [] => None,
            [only] => Some(*only),
            many => {
                let expr = sv_ir::smt_expr::or(many.iter().map(|&n| self.dag.name(n).to_owned()));
                Some(
                    self.dag
                        .define("k_bentry", SmtSort::Bool, expr, many.to_vec()),
                )
            }
        };

        self.loop_stack.push(ActiveLoopFrame {
            header_id: header_id.to_string(),
            unroll_step: step_index,
            iter_nodes,
        });

        let mut executed = BTreeSet::new();
        let mut step_ok = true;
        for &bid in body_blocks {
            if !executed.insert(bid) {
                continue;
            }
            let Some(&blk) = block_map.get(bid) else {
                continue;
            };
            if let Some(StructuredControl::LoopMerge {
                merge_block: inner_merge,
                continue_block: inner_cont,
                ..
            }) = &blk.structured_control
            {
                let ok = self.exec_structured_loop(
                    func,
                    bid,
                    inner_merge,
                    inner_cont,
                    &block_map,
                    &block_order,
                    entry_id,
                    header_reach,
                    false,
                    &mut local_edges,
                    &mut block_reach,
                    &mut executed,
                    0,
                );
                if !ok {
                    step_ok = false;
                    break;
                }
                continue;
            }
            let reach =
                self.compute_block_reach(bid, entry_id, header_reach, &local_edges, &block_reach);
            block_reach.insert(bid, reach);
            let _ = self.exec_block(func, blk, reach, false, &mut local_edges, 0);
        }
        self.loop_stack.pop();
        self.enable_k_induction = saved_k;

        let mut backedges: BTreeMap<(&'b str, &'b str), NodeId> = BTreeMap::new();
        let mut back_nodes = Vec::new();
        for (&(src, dst), &r) in &local_edges {
            if dst == header_id && (src == header_id || body_blocks.contains(&src)) {
                backedges.insert((src, dst), r);
                back_nodes.push(r);
            }
        }
        let back_reach = match back_nodes.as_slice() {
            [] => None,
            [only] => Some(*only),
            many => {
                let expr = sv_ir::smt_expr::or(many.iter().map(|&n| self.dag.name(n).to_owned()));
                Some(
                    self.dag
                        .define("k_back", SmtSort::Bool, expr, many.to_vec()),
                )
            }
        };
        let mut next_phi_vals = BTreeMap::new();
        if !backedges.is_empty() {
            for phi in &hdr_blk.phis {
                if let Some(v) = self.eval_phi(phi, &hdr_blk.id, &backedges) {
                    next_phi_vals.insert(phi.result.clone(), v);
                }
            }
        }
        LoopStepResult {
            body_entry_reach,
            back_reach,
            hdr_phi_vals,
            next_phi_vals,
            backedges,
            step_ok: step_ok && !self.check_budget_or_deadline(header_id),
        }
    }

    fn capture_exit_values<'b>(
        &mut self,
        live: &[&'b str],
        reach: NodeId,
        out: &mut ExitValues<'b>,
    ) {
        for &id in live {
            if let Some(mut value) = self.vals.get(id).cloned() {
                if self.fmul_origins.contains_key(id) {
                    // The fused operands at different exits need a path-sensitive summary.
                    let mut deps = vec![reach];
                    value.flatten_scalars(&mut deps);
                    let sort = value
                        .as_scalar()
                        .and_then(|n| self.dag.sort_of(n))
                        .unwrap_or(SmtSort::Fp(32));
                    value = SymVal::Scalar(self.dag.declare_opaque(
                        "loop_fmul",
                        sort,
                        "fmul_origin",
                        "contraction operands vary across loop exits",
                        deps,
                    ));
                }
                if let Some(previous) = out.values.get(id) {
                    value = self.select_sym(reach, &value, previous);
                }
                out.values.insert(id, value);
                let spans = out.spans.entry(id).or_default();
                for span in self.val_footprints.get(id) {
                    if !spans.contains(span) {
                        spans.push(span.clone());
                    }
                }
            }
        }
    }

    fn or_optional_reach(&mut self, prev: Option<NodeId>, next: NodeId) -> NodeId {
        match prev {
            None => next,
            Some(p) if p == next => p,
            Some(p) => {
                let expr = format!("(or {} {})", self.dag.name(p), self.dag.name(next));
                self.dag
                    .define("loop_or", SmtSort::Bool, expr, vec![p, next])
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn defer_deep_loop<'b>(
        &mut self,
        func: &'b IrFunction,
        header_id: &'b str,
        merge_block: &'b str,
        continue_block: &'b str,
        body_blocks: &[&'b str],
        initial_reach: NodeId,
        edge_reach: &mut BTreeMap<(&'b str, &'b str), NodeId>,
        executed: &mut BTreeSet<&'b str>,
    ) -> bool {
        let block_map: BTreeMap<&str, &IrBlock> =
            func.blocks.iter().map(|b| (b.id.as_str(), b)).collect();
        let region = |id: &str| id == header_id || body_blocks.contains(&id);
        let mut synchronized = false;
        let mut inside_shared = false;
        let mut outside_shared = false;
        let pre_test = pre_tested_loop(&block_map, header_id, continue_block, merge_block);
        let mut unsupported = self.loop_stack.len() > 4;
        for b in &func.blocks {
            let inside = region(&b.id);
            if inside {
                unsupported |= b.phis.iter().any(|p| {
                    !matches!(
                        p.ty,
                        IrType::Bool | IrType::Int { .. } | IrType::Float { .. }
                    )
                });
                if b.id != header_id {
                    let edges = b.terminator.targets();
                    unsupported |= edges.is_empty()
                        || edges.iter().any(|t| !region(t))
                        || (edges.contains(&header_id) && b.id != continue_block);
                }
            }
            for i in &b.instructions {
                let shared = matches!(
                    i.op,
                    IrOp::LoadShared { .. } | IrOp::StoreShared { .. } | IrOp::AtomicShared { .. }
                );
                inside_shared |= inside && shared;
                outside_shared |= !inside && shared;
                synchronized |= inside
                    && matches!(
                        i.op,
                        IrOp::ControlBarrier { .. }
                            | IrOp::WaveOp { .. }
                            | IrOp::Derivative { .. }
                            | IrOp::TextureSampleImplicitLod { .. }
                    );
                unsupported |= inside
                    && unsupported_deferred_write(self.ir, &i.op, pre_test && b.id != header_id);
                // No interprocedural effect or exit summary is installed at a deferred header.
                unsupported |= matches!(i.op, IrOp::Call { .. })
                    || (inside
                        && matches!(
                            i.op,
                            IrOp::Discard { .. }
                                | IrOp::Opaque {
                                    has_side_effects: true,
                                    ..
                                }
                                | IrOp::AtomicResource { .. }
                        ));
                if inside
                    && matches!(
                        i.op,
                        IrOp::LoadResource { .. }
                            | IrOp::LoadStructured { .. }
                            | IrOp::StoreResource { .. }
                    )
                {
                    let id = match &i.op {
                        IrOp::LoadResource { resource_id, .. }
                        | IrOp::LoadStructured { resource_id, .. }
                        | IrOp::StoreResource { resource_id, .. } => resource_id,
                        _ => continue,
                    };
                    unsupported |= self
                        .ir
                        .resource_by_id(id)
                        .is_none_or(|r| r.element_count.is_none_or(|n| n == 0));
                }
            }
        }
        if inside_shared || synchronized {
            // Other loops/epochs or an early exit require an unbounded two-lane product.
            unsupported |= outside_shared
                || !self.loop_stack.is_empty()
                || body_blocks.len() != 1
                || !matches!(block_map.get(continue_block).map(|b| &b.terminator),
                    Some(IrTerminator::Branch {target}) if target == header_id);
        }
        if unsupported {
            return false;
        }
        let preheader_edge_reach: BTreeMap<(String, String), NodeId> = edge_reach
            .iter()
            .filter(|((_, dst), _)| *dst == header_id)
            .map(|((s, d), &r)| ((s.to_string(), d.to_string()), r))
            .collect();
        let preheader_vals = self.vals.clone();
        let preheader_ever_discarded = self.trace.ever_discarded;

        // Compute max nesting depth inside this loop
        let mut inner_depth = 1u32;
        for &b in body_blocks {
            if let Some(blk) = block_map.get(b) {
                if matches!(
                    blk.structured_control,
                    Some(StructuredControl::LoopMerge { .. })
                ) {
                    inner_depth = inner_depth.saturating_add(1);
                }
            }
        }
        let nesting_depth = (self.loop_stack.len() as u32).saturating_add(inner_depth);

        // Declare symbolic exit PHI nodes for downstream post-loop blocks
        let mut exit_phi_nodes = BTreeMap::new();
        if let Some(hdr_blk) = block_map.get(header_id) {
            for phi in &hdr_blk.phis {
                let sort = ir_type_to_sort(Some(&phi.ty)).unwrap_or(SmtSort::Bv(32));
                let name = self
                    .dag
                    .fresh_name(&format!("k_exit_{}_{}", header_id, phi.result));
                let exit_node = self.dag.declare_opaque(
                    &name,
                    sort,
                    "loop_exit",
                    "exact exit value not summarized",
                    vec![initial_reach],
                );
                exit_phi_nodes.insert(phi.result.clone(), exit_node);
                self.vals
                    .insert(phi.result.clone(), SymVal::Scalar(exit_node));
            }
        }

        self.abstract_memory_history = true;
        // Havoc / fence written storage inside the loop so post-loop reads stay sound
        self.sep_heap.fence();
        for &b in body_blocks {
            if let Some(blk) = block_map.get(b) {
                for inst in &blk.instructions {
                    if let IrOp::StoreResource { resource_id, .. } = &inst.op {
                        self.resource_writes
                            .retain(|(rid, _), _| rid != resource_id);
                    }
                }
            }
        }

        self.trace.pending_deep_loops.push(PendingDeepLoop {
            func_id: func.id.clone(),
            header_id: header_id.to_string(),
            merge_block: merge_block.to_string(),
            continue_block: continue_block.to_string(),
            body_blocks: body_blocks.iter().map(|s| s.to_string()).collect(),
            nesting_depth,
            preheader_reach: initial_reach,
            preheader_ever_discarded,
            preheader_vals,
            preheader_edge_reach,
            exit_phi_nodes,
            enclosing_loop_stack: self.loop_stack.clone(),
        });

        executed.extend(body_blocks.iter().copied());
        let finite = block_map
            .get(header_id)
            .and_then(|b| counted_loop(b, &block_map, merge_block, continue_block, usize::MAX))
            .is_some();
        let exit_reach = if finite {
            initial_reach
        } else {
            let exits = self.dag.declare_opaque(
                "loop_exit_taken",
                SmtSort::Bool,
                "loop_exit",
                "termination or early-exit path not summarized",
                vec![initial_reach],
            );
            self.dag.define(
                "loop_exit_reach",
                SmtSort::Bool,
                format!(
                    "(and {} {})",
                    self.dag.name(initial_reach),
                    self.dag.name(exits)
                ),
                vec![initial_reach, exits],
            )
        };
        edge_reach.insert((header_id, merge_block), exit_reach);
        true
    }

    /// Soundly abstract a nested or non-counted loop via automatic havoc so symbolic execution
    /// stays linear (avoiding exponential `16^k` blowup) without ever fabricating `PROVEN` or
    /// spurious `VIOLATION`.
    #[allow(clippy::too_many_arguments)]
    fn havoc_nested_loop_region<'b>(
        &mut self,
        func: &'b IrFunction,
        bid: &'b str,
        merge_block: &'b str,
        continue_block: &'b str,
        body_region: &[&'b str],
        block_map: &BTreeMap<&'b str, &'b IrBlock>,
        block_order: &[&'b str],
        entry_id: &'b str,
        entry_reach: NodeId,
        initial: NodeId,
        edge_reach: &mut BTreeMap<(&'b str, &'b str), NodeId>,
        executed: &mut BTreeSet<&'b str>,
        call_depth: usize,
    ) -> bool {
        let Some(&blk) = block_map.get(bid) else {
            return false;
        };
        let pre_test = pre_tested_loop(block_map, bid, continue_block, merge_block);
        let mut has_unsummarizable_sync_or_effect = false;
        let mut written_resources: BTreeSet<String> = BTreeSet::new();
        for &region_bid in std::iter::once(&bid).chain(body_region.iter()) {
            let Some(&rblk) = block_map.get(region_bid) else {
                continue;
            };
            if matches!(
                rblk.terminator,
                IrTerminator::Kill | IrTerminator::Return { .. }
            ) {
                has_unsummarizable_sync_or_effect = true;
            }
            for inst in &rblk.instructions {
                has_unsummarizable_sync_or_effect |=
                    unsupported_deferred_write(self.ir, &inst.op, pre_test && region_bid != bid);
                match &inst.op {
                    IrOp::LoadShared { .. }
                    | IrOp::StoreShared { .. }
                    | IrOp::AtomicShared { .. }
                    | IrOp::ControlBarrier { .. }
                    | IrOp::MemoryBarrier { .. }
                    | IrOp::Discard { .. }
                    | IrOp::Derivative { .. }
                    | IrOp::TextureSampleImplicitLod { .. }
                    | IrOp::WaveOp { .. }
                    | IrOp::Call { .. } => {
                        has_unsummarizable_sync_or_effect = true;
                    }
                    IrOp::Opaque {
                        has_side_effects: true,
                        ..
                    } => {
                        has_unsummarizable_sync_or_effect = true;
                    }
                    IrOp::StoreResource { resource_id, .. }
                    | IrOp::AtomicResource { resource_id, .. } => {
                        written_resources.insert(resource_id.clone());
                    }
                    _ => {}
                }
            }
        }
        if has_unsummarizable_sync_or_effect {
            self.trace.incomplete_control.push(OpaqueRef {
                node: bid.into(),
                op_name: "loop_havoc".into(),
                reason: "nested or non-counted loop with shared memory, barrier, uniformity site, discard, or call not summarized".into(),
            });
            return false;
        }

        // Havoc all header PHIs with opaque symbolic values so downstream/body obligations
        // depending on loop-carried state fail closed to UNKNOWN (never false PROVEN/VIOLATION).
        for phi in &blk.phis {
            if call_depth == 0 {
                if let Some(coi) = self.coi_slice.as_ref() {
                    if !coi.needed_ssa.contains(&phi.result) {
                        continue;
                    }
                }
            }
            let key = self
                .dag
                .fresh_name(&format!("havoc_{}_{}", bid, phi.result));
            let val = self.symbolic_memory_value(&key, Some(&phi.ty), &[initial], true);
            self.vals.insert(phi.result.clone(), val);
        }

        self.abstract_memory_history = true;
        self.sep_heap.fence();
        for rid in &written_resources {
            self.resource_writes.retain(|(res_id, _), _| res_id != rid);
        }
        self.trace.havoc_loops_abstracted = self.trace.havoc_loops_abstracted.saturating_add(1);

        // Execute one representative abstract iteration of header body + body_region so hazards
        // and opaques inside the loop are recorded soundly without unrolling.
        let prev_havoc = self.in_havoc_region;
        self.in_havoc_region = true;
        let mut havoc_edges: BTreeMap<(&'b str, &'b str), NodeId> = BTreeMap::new();
        let mut havoc_block_reach: BTreeMap<&'b str, NodeId> = BTreeMap::new();
        let iteration = self.dag.declare_opaque(
            "loop_iteration",
            SmtSort::Bool,
            "loop_havoc",
            "representative iteration has no concrete reachability witness",
            vec![initial],
        );
        let reach = self.dag.define(
            "loop_iteration_reach",
            SmtSort::Bool,
            format!(
                "(and {} {})",
                self.dag.name(initial),
                self.dag.name(iteration)
            ),
            vec![initial, iteration],
        );
        havoc_block_reach.insert(bid, reach);
        let _ = self.exec_block_body_and_terminator(
            func,
            blk,
            reach,
            false,
            &mut havoc_edges,
            call_depth,
        );

        let mut havoc_executed = BTreeSet::new();
        for &sub_id in body_region {
            if self.check_budget_or_deadline(sub_id) {
                self.in_havoc_region = prev_havoc;
                return false;
            }
            if !havoc_executed.insert(sub_id) {
                continue;
            }
            let Some(&sub_blk) = block_map.get(sub_id) else {
                continue;
            };
            if let Some(StructuredControl::LoopMerge {
                merge_block: inner_merge,
                continue_block: inner_cont,
                ..
            }) = &sub_blk.structured_control
            {
                let ok = self.exec_structured_loop(
                    func,
                    sub_id,
                    inner_merge,
                    inner_cont,
                    block_map,
                    block_order,
                    entry_id,
                    entry_reach,
                    false,
                    &mut havoc_edges,
                    &mut havoc_block_reach,
                    &mut havoc_executed,
                    call_depth,
                );
                if !ok {
                    self.in_havoc_region = prev_havoc;
                    return false;
                }
                continue;
            }
            let sub_reach = self.compute_block_reach(
                sub_id,
                entry_id,
                entry_reach,
                &havoc_edges,
                &havoc_block_reach,
            );
            havoc_block_reach.insert(sub_id, sub_reach);
            let _ = self.exec_block(
                func,
                sub_blk,
                sub_reach,
                false,
                &mut havoc_edges,
                call_depth,
            );
        }
        self.in_havoc_region = prev_havoc;

        if self.trace.budget_exhausted {
            return false;
        }

        executed.extend(body_region.iter().copied());
        let finite =
            counted_loop(blk, block_map, merge_block, continue_block, usize::MAX).is_some();
        let exit_reach = if finite {
            initial
        } else {
            let exits = self.dag.declare_opaque(
                "loop_exit_taken",
                SmtSort::Bool,
                "loop_havoc",
                "nested/non-counted loop termination or early-exit path abstracted via havoc",
                vec![initial],
            );
            self.dag.define(
                "loop_exit_reach",
                SmtSort::Bool,
                format!("(and {} {})", self.dag.name(initial), self.dag.name(exits)),
                vec![initial, exits],
            )
        };
        for (&(src, dst), &edge) in &havoc_edges {
            if dst == merge_block {
                // A finite simple loop has a single exit. For other shapes preserve each
                // predecessor's distinct predicate so LCSSA can select its incoming value.
                let reach = if finite {
                    exit_reach
                } else {
                    self.dag.define(
                        "havoc_exit_edge",
                        SmtSort::Bool,
                        format!(
                            "(and {} {})",
                            self.dag.name(exit_reach),
                            self.dag.name(edge)
                        ),
                        vec![exit_reach, edge],
                    )
                };
                let merged = self.or_optional_reach(edge_reach.get(&(src, dst)).copied(), reach);
                edge_reach.insert((src, dst), merged);
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_structured_loop<'b>(
        &mut self,
        func: &'b IrFunction,
        bid: &'b str,
        merge_block: &'b str,
        continue_block: &'b str,
        block_map: &BTreeMap<&'b str, &'b IrBlock>,
        block_order: &[&'b str],
        entry_id: &'b str,
        entry_reach: NodeId,
        uniform_block: bool,
        edge_reach: &mut BTreeMap<(&'b str, &'b str), NodeId>,
        block_reach: &mut BTreeMap<&'b str, NodeId>,
        executed: &mut BTreeSet<&'b str>,
        call_depth: usize,
    ) -> bool {
        if self.check_budget_or_deadline(bid) {
            return false;
        }
        let Some(&blk) = block_map.get(bid) else {
            return false;
        };

        let body_region = collect_loop_region_blocks(bid, merge_block, block_map, block_order);

        let cert = crate::k_induction::certificate(self.ir, func, blk);
        let certified = cert.as_ref().map(|c| c.max);
        let bounded_child = self.loop_wave.is_some();
        if bounded_child && certified.is_none_or(|m| m > 32) {
            return false;
        }
        if self.ir.uses_descriptor_heap()
            && (certified.is_none()
                || std::iter::once(blk)
                    .chain(body_region.iter().map(|id| block_map[id]))
                    .flat_map(|b| &b.instructions)
                    // A marked read-only selection can be re-evaluated at each
                    // certified iteration. Pairing two unmarked dynamic sites
                    // would need synchronized induction coordinates.
                    .any(|i| matches!(&i.op, IrOp::CreateHeapHandle {non_uniform:false,index,..} if !matches!(index,ValueRef::ConstInt{..}))))
        {
            self.trace.incomplete_control.push(OpaqueRef {
                node: bid.into(),
                op_name: "bindless".into(),
                reason: "dynamic handle selection across loop iterations is not summarized".into(),
            });
            return false;
        }
        // COI dead-loop fast-skip: if no instruction, phi, branch, or kill in this provably finite
        // loop contributes to any target property, skip unrolling in O(1).
        if call_depth == 0 {
            if let Some(coi) = self.coi_slice.as_ref() {
                let loop_is_dead =
                    std::iter::once(bid)
                        .chain(body_region.iter().copied())
                        .all(|region_bid| {
                            let Some(&bi) = coi.block_indices.get(region_bid) else {
                                return false;
                            };
                            let Some(&rblk) = block_map.get(region_bid) else {
                                return false;
                            };
                            !coi.kill_blocks.contains(&bi)
                                && !coi.needed_terminators.contains(&bi)
                                && rblk
                                    .phis
                                    .iter()
                                    .all(|p| !coi.needed_ssa.contains(&p.result))
                                && (0..rblk.instructions.len())
                                    .all(|ii| !coi.needed_insts.contains(&(bi, ii)))
                        });
                if loop_is_dead
                    && counted_loop(blk, block_map, merge_block, continue_block, usize::MAX)
                        .is_some()
                {
                    let initial = self.compute_block_reach(
                        bid,
                        entry_id,
                        entry_reach,
                        edge_reach,
                        block_reach,
                    );
                    executed.extend(body_region.iter().copied());
                    edge_reach.insert((bid, merge_block), initial);
                    self.trace.sliced_insts_skipped = self
                        .trace
                        .sliced_insts_skipped
                        .saturating_add(body_region.len().saturating_add(1));
                    return true;
                }
            }
        }

        let initial = self.compute_block_reach(bid, entry_id, entry_reach, edge_reach, block_reach);

        let mut votes = cert
            .as_ref()
            .filter(|_| {
                !bounded_child
                    && self.loop_stack.is_empty()
                    && self.slice_target == SymExecSliceTarget::Pass3Safety
                    && !self.in_havoc_region
            })
            .and_then(|c| {
                induction::VoteLoop::recognize(
                    blk,
                    block_map[continue_block],
                    &body_region,
                    initial,
                    c,
                )
            });
        if let Some(cert) = cert.filter(|_| !bounded_child) {
            if let Some(iv) = cert.counted {
                let special = std::iter::once(blk)
                    .chain(body_region.iter().map(|id| block_map[id]))
                    .flat_map(|b| &b.instructions)
                    .any(|i| {
                        matches!(
                            i.op,
                            IrOp::StoreResource { .. }
                                | IrOp::StoreShared { .. }
                                | IrOp::WaveOp { .. }
                        )
                    });
                // Preserve exit selection and SSA live-outs by executing
                // each certified visit of a small, read-only break loop.
                let exact_break = cert.early_break && !special && cert.max <= self.max_loop_unroll;
                if votes.is_none()
                    && !exact_break
                    && (special
                        || cert.early_break
                        || cert.nested
                        || !iv.unit()
                        || cert.max > 256
                        || !matches!(iv.bound, ValueRef::ConstInt { .. }))
                {
                    if self.loop_stack.is_empty()
                        && !self.in_havoc_region
                        && self.summarize_counted(
                            func,
                            blk,
                            block_map[continue_block],
                            merge_block,
                            &body_region,
                            block_map,
                            initial,
                            edge_reach,
                            call_depth,
                            &cert,
                            iv,
                        )
                    {
                        executed.extend(body_region.iter().copied());
                        return !self.check_budget_or_deadline(bid);
                    }
                    self.trace.incomplete_control.push(OpaqueRef {
                        node: bid.into(),
                        op_name: "loop".into(),
                        reason: "iteration coverage not established: missing disjoint or read-only induction frame".into(),
                    });
                    return false;
                }
            }
        }

        // If already inside a havoc'd outer loop, abstract inner loops in O(1) without unrolling.
        if self.in_havoc_region {
            return self.havoc_nested_loop_region(
                func,
                bid,
                merge_block,
                continue_block,
                &body_region,
                block_map,
                block_order,
                entry_id,
                entry_reach,
                initial,
                edge_reach,
                executed,
                call_depth,
            );
        }

        // Fast path: straight-line counted loop within max_loop_unroll (e.g. IFFT512_32F)
        if let Some((trips, body)) = counted_loop(
            blk,
            block_map,
            merge_block,
            continue_block,
            self.max_loop_unroll,
        ) {
            let within_nested_budget = self.loop_stack.is_empty()
                || self.nested_loop_steps_used.saturating_add(trips)
                    <= self.nested_loop_step_budget;
            if within_nested_budget {
                if !self.loop_stack.is_empty() {
                    self.nested_loop_steps_used = self.nested_loop_steps_used.saturating_add(trips);
                }
                let control_phis =
                    loop_control_phis(blk, &body, block_map, merge_block, continue_block);
                executed.extend(body.iter().copied());
                let preheader_edges: Vec<_> = edge_reach
                    .keys()
                    .filter(|(_, dst)| *dst == bid)
                    .copied()
                    .collect();
                for iter in 0..=trips {
                    if self.check_budget_or_deadline(bid) {
                        return false;
                    }
                    let reach = if iter == 0 {
                        initial
                    } else {
                        edge_reach
                            .get(&(continue_block, bid))
                            .copied()
                            .unwrap_or_else(|| self.dag.lit_bool(false))
                    };
                    self.exec_block(func, blk, reach, uniform_block, edge_reach, call_depth);
                    if iter == trips {
                        break;
                    }
                    let iter_nodes = self.loop_control_nodes(&control_phis);
                    self.loop_stack.push(ActiveLoopFrame {
                        header_id: bid.to_string(),
                        unroll_step: iter,
                        iter_nodes,
                    });
                    for &id in &body {
                        if let Some(&b_ref) = block_map.get(id) {
                            let reach = self.compute_block_reach(
                                id,
                                entry_id,
                                entry_reach,
                                edge_reach,
                                block_reach,
                            );
                            self.exec_block(
                                func,
                                b_ref,
                                reach,
                                uniform_block,
                                edge_reach,
                                call_depth,
                            );
                        }
                    }
                    self.loop_stack.pop();
                    for edge in &preheader_edges {
                        edge_reach.remove(edge);
                    }
                }
                return true;
            }
        }

        // If k-induction is enabled and this is already known to be a deep counted loop (> limit), defer immediately
        if self.enable_k_induction {
            if let Some((trips, _)) =
                counted_loop(blk, block_map, merge_block, continue_block, usize::MAX)
            {
                if trips > self.max_loop_unroll {
                    if self.defer_deep_loop(
                        func,
                        bid,
                        merge_block,
                        continue_block,
                        &body_region,
                        initial,
                        edge_reach,
                        executed,
                    ) {
                        return true;
                    }
                    return self.havoc_nested_loop_region(
                        func,
                        bid,
                        merge_block,
                        continue_block,
                        &body_region,
                        block_map,
                        block_order,
                        entry_id,
                        entry_reach,
                        initial,
                        edge_reach,
                        executed,
                        call_depth,
                    );
                }
            }
        }

        // Deeply nested (depth >= 2) or over-budget nested non-counted loops: havoc immediately
        // instead of exponential unrolling.
        if self.loop_stack.len() >= 2
            || (!self.loop_stack.is_empty()
                && self.nested_loop_steps_used >= self.nested_loop_step_budget)
        {
            return self.havoc_nested_loop_region(
                func,
                bid,
                merge_block,
                continue_block,
                &body_region,
                block_map,
                block_order,
                entry_id,
                entry_reach,
                initial,
                edge_reach,
                executed,
                call_depth,
            );
        }

        // Snapshot state before attempting bounded structured region unrolling
        let checkpoint = Checkpoint::capture(self);
        let snap_pending_len = self.trace.pending_deep_loops.len();

        let mut loop_edges: BTreeMap<(&'b str, &'b str), NodeId> = edge_reach
            .iter()
            .filter(|((_, dst), _)| *dst == bid)
            .map(|(&k, &v)| (k, v))
            .collect();
        let mut merge_edges: BTreeMap<&'b str, NodeId> = BTreeMap::new();
        let control_phis =
            loop_control_phis(blk, &body_region, block_map, merge_block, continue_block);
        let live_outs = loop_live_outs(func, bid, &body_region);
        let mut exit_values = ExitValues::default();
        let mut terminated = false;
        let local_size = self.ir.execution_model.local_size;
        let tid_nodes = self.trace.tid_nodes;
        let step_limit = certified.unwrap_or(self.max_loop_unroll);

        for step in 0..=step_limit {
            if self.check_budget_or_deadline(bid) {
                return false;
            }
            if !self.loop_stack.is_empty() && step > 0 {
                self.nested_loop_steps_used = self.nested_loop_steps_used.saturating_add(1);
                if self.nested_loop_steps_used > self.nested_loop_step_budget {
                    break;
                }
            }
            let hdr_reach = if step == 0 {
                initial
            } else {
                let mut incoming: Vec<NodeId> = loop_edges
                    .iter()
                    .filter(|((_, dst), _)| *dst == bid)
                    .map(|(_, &r)| r)
                    .collect();
                if incoming.is_empty() {
                    self.dag.lit_bool(false)
                } else if incoming.len() == 1 {
                    incoming.remove(0)
                } else {
                    let expr =
                        sv_ir::smt_expr::or(incoming.iter().map(|&n| self.dag.name(n).to_owned()));
                    self.dag.define("l_hdr", SmtSort::Bool, expr, incoming)
                }
            };
            if certified.is_none()
                && step > 0
                && is_provably_false_reach(self.dag, hdr_reach, tid_nodes, local_size)
            {
                terminated = true;
                break;
            }
            // Execute header block conservatively (all_invocations = false so barriers require C2 sync proof)
            let visit_start = self.trace.domain_hazards.len();
            self.exec_block(func, blk, hdr_reach, false, &mut loop_edges, call_depth);
            let after_header = self.trace.domain_hazards.len();
            if self.trace.budget_exhausted {
                return false;
            }
            if let Some(&er) = loop_edges.get(&(bid, merge_block)) {
                self.capture_exit_values(&live_outs, er, &mut exit_values);
                let merged = self.or_optional_reach(merge_edges.get(bid).copied(), er);
                merge_edges.insert(bid, merged);
            }

            // Check if all non-merge targets from header are provably false
            let body_entries_dead = blk
                .terminator
                .targets()
                .into_iter()
                .filter(|&t| t != merge_block)
                .all(|t| {
                    loop_edges.get(&(bid, t)).is_none_or(|&r| {
                        is_provably_false_reach(self.dag, r, tid_nodes, local_size)
                    })
                });
            if certified.is_none() && body_entries_dead {
                terminated = true;
                break;
            }
            if step == step_limit {
                break;
            }
            // If an inner loop already deferred to k-induction across multiple outer iterations,
            // stop unrolling early and defer the outer loop cleanly to k-induction.
            if self.enable_k_induction
                && self.loop_stack.is_empty()
                && step >= 4
                && self.trace.pending_deep_loops.len() > snap_pending_len
            {
                break;
            }

            let iter_nodes = self.loop_control_nodes(&control_phis);
            self.loop_stack.push(ActiveLoopFrame {
                header_id: bid.to_string(),
                unroll_step: step,
                iter_nodes,
            });

            let mut step_executed = BTreeSet::new();
            let mut step_block_reach = BTreeMap::new();
            step_block_reach.insert(bid, hdr_reach);
            let mut inner_failed = false;

            for &sub_id in &body_region {
                if self.check_budget_or_deadline(sub_id) {
                    inner_failed = true;
                    break;
                }
                if !step_executed.insert(sub_id) {
                    continue;
                }
                let Some(&sub_blk) = block_map.get(sub_id) else {
                    continue;
                };
                if let Some(StructuredControl::LoopMerge {
                    merge_block: inner_merge,
                    continue_block: inner_cont,
                    ..
                }) = &sub_blk.structured_control
                {
                    let ok = self.exec_structured_loop(
                        func,
                        sub_id,
                        inner_merge,
                        inner_cont,
                        block_map,
                        block_order,
                        entry_id,
                        entry_reach,
                        false,
                        &mut loop_edges,
                        &mut step_block_reach,
                        &mut step_executed,
                        call_depth,
                    );
                    if !ok {
                        inner_failed = true;
                        break;
                    }
                    continue;
                }
                let sub_reach = self.compute_block_reach(
                    sub_id,
                    entry_id,
                    entry_reach,
                    &loop_edges,
                    &step_block_reach,
                );
                step_block_reach.insert(sub_id, sub_reach);
                let _ =
                    self.exec_block(func, sub_blk, sub_reach, false, &mut loop_edges, call_depth);
                if let Some(&er) = loop_edges.get(&(sub_id, merge_block)) {
                    self.capture_exit_values(&live_outs, er, &mut exit_values);
                    let merged = self.or_optional_reach(merge_edges.get(sub_id).copied(), er);
                    merge_edges.insert(sub_id, merged);
                }
            }
            self.loop_stack.pop();

            if inner_failed {
                break;
            }
            if let Some(vote) = &mut votes {
                vote.record_visit(self, initial, visit_start, after_header);
            }
            // At this point all instructions including the final latch and
            // all early exits have executed. A budget alone cannot close it.
            if certified == Some(step + 1) {
                terminated = true;
                break;
            }
            // Carry only backedges `(pred_in_loop, bid)` to next iteration
            let mut next_edges = BTreeMap::new();
            for (&(src, dst), &r) in &loop_edges {
                if dst == bid && (src == bid || body_region.contains(&src)) {
                    next_edges.insert((src, dst), r);
                }
            }
            loop_edges = next_edges;
        }

        if terminated {
            exit_values.restore(self);
            executed.extend(body_region.iter().copied());
            for (src, r) in merge_edges {
                let merged =
                    self.or_optional_reach(edge_reach.get(&(src, merge_block)).copied(), r);
                edge_reach.insert((src, merge_block), merged);
            }
            true
        } else if self.trace.budget_exhausted || bounded_child {
            false
        } else if self.enable_k_induction || !self.loop_stack.is_empty() {
            // Roll back partial unroll artifacts before deferring to k-induction or sound havoc
            checkpoint.restore(self);

            if self.enable_k_induction
                && self.defer_deep_loop(
                    func,
                    bid,
                    merge_block,
                    continue_block,
                    &body_region,
                    initial,
                    edge_reach,
                    executed,
                )
            {
                return true;
            }
            self.havoc_nested_loop_region(
                func,
                bid,
                merge_block,
                continue_block,
                &body_region,
                block_map,
                block_order,
                entry_id,
                entry_reach,
                initial,
                edge_reach,
                executed,
                call_depth,
            )
        } else {
            self.trace.incomplete_control.push(OpaqueRef {
                node: bid.into(),
                op_name: "loop".into(),
                reason: "iteration coverage not established".into(),
            });
            false
        }
    }
}

/// Values produced inside the loop that can be read after any exit.
fn loop_live_outs<'a>(func: &'a IrFunction, header: &str, body: &[&str]) -> Vec<&'a str> {
    let region: BTreeSet<_> = body
        .iter()
        .copied()
        .chain(std::iter::once(header))
        .collect();
    let mut defined = BTreeSet::new();
    let mut used: Vec<&str> = Vec::new();
    for block in &func.blocks {
        if region.contains(block.id.as_str()) {
            defined.extend(block.phis.iter().map(|p| p.result.as_str()));
            defined.extend(
                block
                    .instructions
                    .iter()
                    .filter_map(|i| i.result.as_deref()),
            );
        } else {
            for phi in &block.phis {
                for inc in &phi.incomings {
                    if let ValueRef::Ssa { id } = &inc.value {
                        used.push(id);
                    }
                }
            }
            for inst in &block.instructions {
                collect_op_ssa_refs(&inst.op, &mut used);
            }
            match &block.terminator {
                IrTerminator::CondBranch {
                    cond: ValueRef::Ssa { id },
                    ..
                }
                | IrTerminator::Switch {
                    selector: ValueRef::Ssa { id },
                    ..
                }
                | IrTerminator::Return {
                    value: Some(ValueRef::Ssa { id }),
                } => used.push(id),
                _ => {}
            }
        }
    }
    used.sort_unstable();
    used.dedup();
    used.retain(|id| defined.contains(id));
    used
}

pub(crate) fn collect_loop_region_blocks<'a>(
    header_id: &'a str,
    merge_block: &'a str,
    block_map: &BTreeMap<&'a str, &'a IrBlock>,
    block_order: &[&'a str],
) -> Vec<&'a str> {
    let mut visited = BTreeSet::new();
    let mut stack = Vec::new();
    if let Some(hdr) = block_map.get(header_id) {
        for tgt in hdr.terminator.targets() {
            if tgt != header_id && tgt != merge_block {
                stack.push(tgt);
            }
        }
    }
    while let Some(cur) = stack.pop() {
        if cur == header_id || cur == merge_block || !visited.insert(cur) {
            continue;
        }
        if let Some(blk) = block_map.get(cur) {
            for tgt in blk.terminator.targets() {
                if tgt != header_id && tgt != merge_block {
                    stack.push(tgt);
                }
            }
        }
    }
    block_order
        .iter()
        .copied()
        .filter(|b| visited.contains(b))
        .collect()
}

fn parse_bv32_hex_lit(expr: &str) -> Option<u32> {
    let trimmed = expr.trim();
    let hex = trimmed.strip_prefix("#x")?;
    if hex.len() <= 8 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

fn split_sexpr_args(expr: &str) -> Option<(&str, Vec<&str>)> {
    let inner = expr.trim().strip_prefix('(')?.strip_suffix(')')?.trim();
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = None;
    for (idx, ch) in inner.char_indices() {
        if ch.is_ascii_whitespace() && depth == 0 {
            if let Some(s) = start.take() {
                parts.push(&inner[s..idx]);
            }
        } else {
            if start.is_none() {
                start = Some(idx);
            }
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth = depth.saturating_sub(1);
            }
        }
    }
    if let Some(s) = start {
        parts.push(&inner[s..]);
    }
    let (&op, rest) = parts.split_first()?;
    Some((op, rest.to_vec()))
}

pub(crate) fn eval_bv32_range(
    dag: &SmtDag,
    node: NodeId,
    tid_nodes: [NodeId; 3],
    local_size: Option<[u32; 3]>,
    depth: usize,
) -> Option<(u32, u32)> {
    if depth > 24 {
        return None;
    }
    if dag.sort_of(node) != Some(SmtSort::Bv(32)) {
        return None;
    }
    let ls = local_size?;
    for axis in 0..3 {
        if node == tid_nodes[axis] {
            return Some((0, ls[axis].saturating_sub(1)));
        }
    }
    let dn = dag.node(node)?;
    match &dn.kind {
        DagNodeKind::Def { expr } => {
            if let Some(c) = parse_bv32_hex_lit(expr) {
                return Some((c, c));
            }
            if let Some(target_id) = dag.node_by_name(expr.trim()) {
                return eval_bv32_range(dag, target_id, tid_nodes, local_size, depth + 1);
            }
            let (op, args) = split_sexpr_args(expr)?;
            match op {
                "bvadd" if args.len() == 2 => {
                    let a = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[0])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    let b = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[1])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    let lo = a.0.checked_add(b.0)?;
                    let hi = a.1.checked_add(b.1)?;
                    Some((lo, hi))
                }
                "bvsub" if args.len() == 2 => {
                    let a = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[0])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    let b = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[1])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    if a.0 >= b.1 {
                        Some((a.0 - b.1, a.1 - b.0))
                    } else {
                        None
                    }
                }
                "bvmul" if args.len() == 2 => {
                    let a = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[0])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    let b = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[1])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    let lo = a.0.checked_mul(b.0)?;
                    let hi = a.1.checked_mul(b.1)?;
                    Some((lo, hi))
                }
                "bvand" if args.len() == 2 => {
                    let a = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[0])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    let b = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[1])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    if a.0 == a.1 && b.0 == b.1 {
                        let v = a.0 & b.0;
                        Some((v, v))
                    } else {
                        Some((0, a.1.min(b.1)))
                    }
                }
                "bvor" if args.len() == 2 => {
                    let a = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[0])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    let b = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[1])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    if a.0 == a.1 && b.0 == b.1 {
                        let v = a.0 | b.0;
                        Some((v, v))
                    } else {
                        None
                    }
                }
                "bvxor" if args.len() == 2 => {
                    let a = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[0])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    let b = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[1])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    if a.0 == a.1 && b.0 == b.1 {
                        let v = a.0 ^ b.0;
                        Some((v, v))
                    } else {
                        None
                    }
                }
                "bvshl" if args.len() == 2 => {
                    let a = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[0])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    let b = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[1])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    if a.0 == a.1 && b.0 == b.1 {
                        let v = if b.0 >= 32 { 0 } else { a.0.wrapping_shl(b.0) };
                        Some((v, v))
                    } else {
                        None
                    }
                }
                "bvlshr" if args.len() == 2 => {
                    let a = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[0])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    let b = eval_bv32_range(
                        dag,
                        dag.node_by_name(args[1])?,
                        tid_nodes,
                        local_size,
                        depth + 1,
                    )?;
                    if b.0 == b.1 {
                        if b.0 >= 32 {
                            Some((0, 0))
                        } else {
                            Some((a.0 >> b.0, a.1 >> b.0))
                        }
                    } else {
                        None
                    }
                }
                "ite" if args.len() == 3 => {
                    let c_id = dag.node_by_name(args[0])?;
                    let t_id = dag.node_by_name(args[1])?;
                    let f_id = dag.node_by_name(args[2])?;
                    match eval_bool_const(dag, c_id, tid_nodes, local_size, depth + 1) {
                        Some(true) => eval_bv32_range(dag, t_id, tid_nodes, local_size, depth + 1),
                        Some(false) => eval_bv32_range(dag, f_id, tid_nodes, local_size, depth + 1),
                        None => {
                            let tr = eval_bv32_range(dag, t_id, tid_nodes, local_size, depth + 1)?;
                            let fr = eval_bv32_range(dag, f_id, tid_nodes, local_size, depth + 1)?;
                            Some((tr.0.min(fr.0), tr.1.max(fr.1)))
                        }
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

pub(crate) fn eval_bool_const(
    dag: &SmtDag,
    node: NodeId,
    tid_nodes: [NodeId; 3],
    local_size: Option<[u32; 3]>,
    depth: usize,
) -> Option<bool> {
    if depth > 24 {
        return None;
    }
    let dn = dag.node(node)?;
    let DagNodeKind::Def { expr } = &dn.kind else {
        return None;
    };
    let trimmed = expr.trim();
    if trimmed == "true" {
        return Some(true);
    }
    if trimmed == "false" {
        return Some(false);
    }
    if let Some(target_id) = dag.node_by_name(trimmed) {
        return eval_bool_const(dag, target_id, tid_nodes, local_size, depth + 1);
    }
    let (op, args) = split_sexpr_args(trimmed)?;
    match op {
        "not" if args.len() == 1 => {
            let a = dag.node_by_name(args[0])?;
            Some(!eval_bool_const(dag, a, tid_nodes, local_size, depth + 1)?)
        }
        "and" => {
            let mut all_true = true;
            for a_str in args {
                let a = dag.node_by_name(a_str)?;
                match eval_bool_const(dag, a, tid_nodes, local_size, depth + 1) {
                    Some(false) => return Some(false),
                    Some(true) => {}
                    None => all_true = false,
                }
            }
            if all_true {
                Some(true)
            } else {
                None
            }
        }
        "or" => {
            let mut all_false = true;
            for a_str in args {
                let a = dag.node_by_name(a_str)?;
                match eval_bool_const(dag, a, tid_nodes, local_size, depth + 1) {
                    Some(true) => return Some(true),
                    Some(false) => {}
                    None => all_false = false,
                }
            }
            if all_false {
                Some(false)
            } else {
                None
            }
        }
        "bvult" if args.len() == 2 => {
            let l = dag.node_by_name(args[0])?;
            let r = dag.node_by_name(args[1])?;
            if l == r {
                return Some(false);
            }
            let lr = eval_bv32_range(dag, l, tid_nodes, local_size, depth + 1)?;
            let rr = eval_bv32_range(dag, r, tid_nodes, local_size, depth + 1)?;
            if lr.1 < rr.0 {
                Some(true)
            } else if lr.0 >= rr.1 {
                Some(false)
            } else {
                None
            }
        }
        "bvule" if args.len() == 2 => {
            let l = dag.node_by_name(args[0])?;
            let r = dag.node_by_name(args[1])?;
            if l == r {
                return Some(true);
            }
            let lr = eval_bv32_range(dag, l, tid_nodes, local_size, depth + 1)?;
            let rr = eval_bv32_range(dag, r, tid_nodes, local_size, depth + 1)?;
            if lr.1 <= rr.0 {
                Some(true)
            } else if lr.0 > rr.1 {
                Some(false)
            } else {
                None
            }
        }
        "bvugt" if args.len() == 2 => {
            let l = dag.node_by_name(args[0])?;
            let r = dag.node_by_name(args[1])?;
            if l == r {
                return Some(false);
            }
            let lr = eval_bv32_range(dag, l, tid_nodes, local_size, depth + 1)?;
            let rr = eval_bv32_range(dag, r, tid_nodes, local_size, depth + 1)?;
            if lr.0 > rr.1 {
                Some(true)
            } else if lr.1 <= rr.0 {
                Some(false)
            } else {
                None
            }
        }
        "bvuge" if args.len() == 2 => {
            let l = dag.node_by_name(args[0])?;
            let r = dag.node_by_name(args[1])?;
            if l == r {
                return Some(true);
            }
            let lr = eval_bv32_range(dag, l, tid_nodes, local_size, depth + 1)?;
            let rr = eval_bv32_range(dag, r, tid_nodes, local_size, depth + 1)?;
            if lr.0 >= rr.1 {
                Some(true)
            } else if lr.1 < rr.0 {
                Some(false)
            } else {
                None
            }
        }
        "=" if args.len() == 2 => {
            let l = dag.node_by_name(args[0])?;
            let r = dag.node_by_name(args[1])?;
            if l == r {
                return Some(true);
            }
            let lr = eval_bv32_range(dag, l, tid_nodes, local_size, depth + 1)?;
            let rr = eval_bv32_range(dag, r, tid_nodes, local_size, depth + 1)?;
            if lr.0 == lr.1 && rr.0 == rr.1 {
                Some(lr.0 == rr.0)
            } else if lr.1 < rr.0 || rr.1 < lr.0 {
                Some(false)
            } else {
                None
            }
        }
        "distinct" if args.len() == 2 => {
            let l = dag.node_by_name(args[0])?;
            let r = dag.node_by_name(args[1])?;
            if l == r {
                return Some(false);
            }
            let lr = eval_bv32_range(dag, l, tid_nodes, local_size, depth + 1)?;
            let rr = eval_bv32_range(dag, r, tid_nodes, local_size, depth + 1)?;
            if lr.0 == lr.1 && rr.0 == rr.1 {
                Some(lr.0 != rr.0)
            } else if lr.1 < rr.0 || rr.1 < lr.0 {
                Some(true)
            } else {
                None
            }
        }
        "ite" if args.len() == 3 => {
            let c = dag.node_by_name(args[0])?;
            let t = dag.node_by_name(args[1])?;
            let f = dag.node_by_name(args[2])?;
            match eval_bool_const(dag, c, tid_nodes, local_size, depth + 1) {
                Some(true) => eval_bool_const(dag, t, tid_nodes, local_size, depth + 1),
                Some(false) => eval_bool_const(dag, f, tid_nodes, local_size, depth + 1),
                None => {
                    let tv = eval_bool_const(dag, t, tid_nodes, local_size, depth + 1)?;
                    let fv = eval_bool_const(dag, f, tid_nodes, local_size, depth + 1)?;
                    if tv == fv {
                        Some(tv)
                    } else {
                        None
                    }
                }
            }
        }
        _ => None,
    }
}

pub(crate) fn is_provably_false_reach(
    dag: &SmtDag,
    reach: NodeId,
    tid_nodes: [NodeId; 3],
    local_size: Option<[u32; 3]>,
) -> bool {
    eval_bool_const(dag, reach, tid_nodes, local_size, 0) == Some(false)
}

fn infer_val_ref_byte_size(func: &IrFunction, value: &ValueRef) -> Option<u64> {
    match value {
        ValueRef::ConstInt { width, .. } | ValueRef::ConstFloat { width, .. } => {
            Some(u64::from(*width).div_ceil(8).max(1))
        }
        ValueRef::ConstBool { .. } => Some(4),
        ValueRef::Ssa { id } => {
            for p in &func.params {
                if p.id == *id {
                    return p.ty.byte_size();
                }
            }
            for blk in &func.blocks {
                for phi in &blk.phis {
                    if phi.result == *id {
                        return phi.ty.byte_size();
                    }
                }
                for inst in &blk.instructions {
                    if inst.result.as_deref() == Some(id.as_str()) {
                        return inst.ty.as_ref().and_then(IrType::byte_size);
                    }
                }
            }
            None
        }
        ValueRef::Undef { .. } => None,
    }
}

fn resource_elem_stride(res: &ResourceDecl, component: Option<u32>, access_bytes: u32) -> u32 {
    if matches!(
        res.kind,
        ResourceKind::RawBufferSrv | ResourceKind::RawBufferUav
    ) || res.stride_bytes == Some(1)
    {
        return 1;
    }
    if let Some(s) = res.stride_bytes.filter(|&s| s > 0) {
        return s;
    }
    if let IrType::Array { elem, stride, .. } = &res.ty {
        if let Some(s) = stride.filter(|&s| s > 0) {
            return s;
        }
        return elem.byte_size().unwrap_or(4).clamp(1, 64) as u32;
    }
    if component.is_some() {
        16
    } else {
        access_bytes.max(4)
    }
}

fn shift_byte_range(
    dag: &mut SmtDag,
    base: &SymByteRange,
    add_bytes: u32,
    sub_len: u32,
) -> SymByteRange {
    if add_bytes == 0 && base.byte_len == sub_len {
        return base.clone();
    }
    if let SymOffset::Const(c) = base.offset {
        let mut r = SymByteRange::from_const_bytes(dag, c.wrapping_add(add_bytes), sub_len);
        for &d in &base.addr_deps {
            if !r.addr_deps.contains(&d) {
                r.addr_deps.push(d);
            }
        }
        return r;
    }
    if add_bytes == 0 {
        let mut r = base.clone();
        r.byte_len = sub_len;
        return r;
    }
    let base_addr = base.materialize_addr(dag);
    let off_lit = dag.lit_bv(u64::from(add_bytes), 32);
    let addr_expr = format!("(bvadd {} {})", dag.name(base_addr), dag.name(off_lit));
    let mut deps = base.addr_deps.clone();
    if !deps.contains(&base_addr) {
        deps.push(base_addr);
    }
    deps.push(off_lit);
    let shifted = dag.define("sep_subaddr", SmtSort::Bv(32), addr_expr, deps);
    SymByteRange::from_dag_byte_addr(dag, shifted, sub_len, base.addr_deps.clone())
}

fn symval_byte_len(dag: &SmtDag, val: &SymVal, default_bytes: u32) -> u32 {
    let mut scalars = Vec::new();
    val.flatten_scalars(&mut scalars);
    if scalars.is_empty() {
        return default_bytes.clamp(1, 4096);
    }
    let total: u32 = scalars
        .iter()
        .map(|&s| match dag.sort_of(s) {
            Some(SmtSort::Bv(w) | SmtSort::Fp(w)) => u32::from(w.div_ceil(8)).max(1),
            Some(SmtSort::Bool) => 4,
            _ => default_bytes,
        })
        .sum();
    total.clamp(1, 4096)
}

pub(crate) fn collect_op_ssa_refs<'a>(op: &'a IrOp, out: &mut Vec<&'a str>) {
    let mut push_ref = |v: &'a ValueRef| {
        if let ValueRef::Ssa { id } = v {
            out.push(id.as_str());
        }
    };
    match op {
        IrOp::CreateHeapHandle { .. } | IrOp::AnnotateHeapHandle { .. } | IrOp::HeapLoad { .. } => {
            out.extend(op.referenced_ssa_ids())
        }
        IrOp::Const { value } | IrOp::Copy { src: value } => push_ref(value),
        IrOp::IAdd { lhs, rhs }
        | IrOp::ISub { lhs, rhs }
        | IrOp::IMul { lhs, rhs }
        | IrOp::UDiv { lhs, rhs }
        | IrOp::SDiv { lhs, rhs }
        | IrOp::UMod { lhs, rhs }
        | IrOp::SRem { lhs, rhs }
        | IrOp::SMod { lhs, rhs }
        | IrOp::BitAnd { lhs, rhs }
        | IrOp::BitOr { lhs, rhs }
        | IrOp::BitXor { lhs, rhs }
        | IrOp::Shl { lhs, rhs }
        | IrOp::LShr { lhs, rhs }
        | IrOp::AShr { lhs, rhs }
        | IrOp::FAdd { lhs, rhs }
        | IrOp::FSub { lhs, rhs }
        | IrOp::FMul { lhs, rhs }
        | IrOp::FDiv { lhs, rhs }
        | IrOp::FRem { lhs, rhs }
        | IrOp::FMod { lhs, rhs }
        | IrOp::ICmp { lhs, rhs, .. }
        | IrOp::FCmp { lhs, rhs, .. }
        | IrOp::LogicalAnd { lhs, rhs }
        | IrOp::LogicalOr { lhs, rhs } => {
            push_ref(lhs);
            push_ref(rhs);
        }
        IrOp::Fma { a, b, c } => {
            push_ref(a);
            push_ref(b);
            push_ref(c);
        }
        IrOp::Select {
            cond,
            true_val,
            false_val,
        } => {
            push_ref(cond);
            push_ref(true_val);
            push_ref(false_val);
        }
        IrOp::BitNot { src }
        | IrOp::FNeg { src }
        | IrOp::FAbs { src }
        | IrOp::LogicalNot { src }
        | IrOp::IsNan { src }
        | IrOp::IsInf { src }
        | IrOp::Bitcast { src }
        | IrOp::ZExt { src }
        | IrOp::SExt { src }
        | IrOp::Trunc { src }
        | IrOp::UiToFp { src }
        | IrOp::SiToFp { src }
        | IrOp::FpToUi { src }
        | IrOp::FpToSi { src }
        | IrOp::FpExt { src }
        | IrOp::FpTrunc { src }
        | IrOp::FpTruncRtz { src } => push_ref(src),
        IrOp::Derivative { value, .. } | IrOp::StoreOutput { value, .. } => push_ref(value),
        IrOp::CompositeExtract { composite, .. } => push_ref(composite),
        IrOp::CompositeInsert {
            composite, value, ..
        } => {
            push_ref(composite);
            push_ref(value);
        }
        IrOp::CompositeConstruct { elements } => {
            for e in elements {
                push_ref(e);
            }
        }
        IrOp::VectorShuffle { v1, v2, .. } => {
            push_ref(v1);
            push_ref(v2);
        }
        IrOp::ExtMath { args, .. } | IrOp::Call { args, .. } | IrOp::WaveOp { args, .. } => {
            for a in args {
                push_ref(a);
            }
        }
        IrOp::LoadShared { index, .. }
        | IrOp::LoadResource { index, .. }
        | IrOp::ConstantLookup { index, .. }
        | IrOp::LoadStructured { index, .. } => push_ref(index),
        IrOp::StoreShared { index, value, .. } | IrOp::StoreResource { index, value, .. } => {
            push_ref(index);
            push_ref(value);
        }
        IrOp::AtomicShared {
            index,
            value,
            compare_value,
            ..
        }
        | IrOp::AtomicResource {
            index,
            value,
            compare_value,
            ..
        } => {
            push_ref(index);
            for v in value.iter().chain(compare_value) {
                push_ref(v);
            }
        }
        IrOp::TextureSampleImplicitLod {
            coord,
            image_operands,
            bias,
            ..
        } => {
            for c in coord.iter().chain(image_operands) {
                push_ref(c);
            }
            if let Some(b) = bias {
                push_ref(b);
            }
        }
        IrOp::TextureSampleExplicitLod {
            coord,
            image_operands,
            lod,
            ..
        } => {
            for c in coord.iter().chain(image_operands) {
                push_ref(c);
            }
            if let Some(lod) = lod {
                push_ref(lod);
            }
        }
        IrOp::TextureStore { coord, values, .. } => {
            for v in coord.iter().chain(values) {
                push_ref(v);
            }
        }
        IrOp::TextureLoad {
            coord,
            image_operands,
            lod,
            ..
        } => {
            for c in coord.iter().chain(image_operands) {
                push_ref(c);
            }
            if let Some(l) = lod {
                push_ref(l);
            }
        }
        IrOp::Discard { cond } => {
            if let Some(c) = cond {
                push_ref(c);
            }
        }
        IrOp::Frontier { operands, .. }
        | IrOp::DxilResourceAtomic { operands, .. }
        | IrOp::Opaque { operands, .. } => {
            for o in operands {
                push_ref(o);
            }
        }
        IrOp::ReadBuiltin { .. }
        | IrOp::LoadInput { .. }
        | IrOp::ControlBarrier { .. }
        | IrOp::MemoryBarrier { .. } => {}
    }
}

enum FpBin {
    Add,
    Sub,
}

fn ir_type_to_sort(ty: Option<&IrType>) -> Option<SmtSort> {
    match ty? {
        IrType::Bool => Some(SmtSort::Bool),
        IrType::Int { width, .. } => Some(SmtSort::Bv(*width)),
        IrType::Float { width } => Some(SmtSort::Fp(*width)),
        IrType::Vector { elem, .. } => ir_type_to_sort(Some(elem)),
        _ => None,
    }
}

fn componentwise(op: &IrOp) -> bool {
    match op {
        IrOp::ExtMath { func, .. } => {
            !matches!(func, MathFunc::Dot | MathFunc::Normalize | MathFunc::Length)
        }
        _ => matches!(
            op,
            IrOp::IAdd { .. }
                | IrOp::ISub { .. }
                | IrOp::IMul { .. }
                | IrOp::UDiv { .. }
                | IrOp::SDiv { .. }
                | IrOp::UMod { .. }
                | IrOp::SRem { .. }
                | IrOp::SMod { .. }
                | IrOp::BitAnd { .. }
                | IrOp::BitOr { .. }
                | IrOp::BitXor { .. }
                | IrOp::BitNot { .. }
                | IrOp::Shl { .. }
                | IrOp::LShr { .. }
                | IrOp::AShr { .. }
                | IrOp::FAdd { .. }
                | IrOp::FSub { .. }
                | IrOp::FMul { .. }
                | IrOp::FDiv { .. }
                | IrOp::FRem { .. }
                | IrOp::FMod { .. }
                | IrOp::FNeg { .. }
                | IrOp::FAbs { .. }
                | IrOp::Fma { .. }
                | IrOp::FCmp { .. }
                | IrOp::LogicalAnd { .. }
                | IrOp::LogicalOr { .. }
                | IrOp::LogicalNot { .. }
                | IrOp::IsNan { .. }
                | IrOp::IsInf { .. }
                | IrOp::ZExt { .. }
                | IrOp::SExt { .. }
                | IrOp::Trunc { .. }
                | IrOp::FpToUi { .. }
                | IrOp::FpToSi { .. }
                | IrOp::UiToFp { .. }
                | IrOp::SiToFp { .. }
                | IrOp::FpExt { .. }
                | IrOp::FpTrunc { .. }
                | IrOp::FpTruncRtz { .. }
        ),
    }
}

fn ty_fp_width(ty: Option<&IrType>) -> Option<u16> {
    match ty? {
        IrType::Float { width } => Some(*width),
        IrType::Vector { elem, .. } => ty_fp_width(Some(elem)),
        _ => None,
    }
}

fn ty_bv_width(ty: Option<&IrType>) -> Option<u16> {
    match ty? {
        IrType::Int { width, .. } => Some(*width),
        IrType::Vector { elem, .. } => ty_bv_width(Some(elem)),
        _ => None,
    }
}

fn compute_rpo<'a>(entry: &'a str, block_map: &BTreeMap<&'a str, &'a IrBlock>) -> Vec<&'a str> {
    let mut visited = BTreeSet::new();
    let mut post = Vec::new();
    let mut pending = vec![(entry, false)];
    while let Some((id, done)) = pending.pop() {
        if done {
            post.push(id);
        } else if visited.insert(id) {
            pending.push((id, true));
            if let Some(block) = block_map.get(id) {
                pending.extend(
                    block
                        .terminator
                        .targets()
                        .into_iter()
                        .rev()
                        .map(|t| (t, false)),
                );
            }
        }
    }
    post.reverse();
    let mut q = VecDeque::from(post);
    for &k in block_map.keys() {
        if !visited.contains(k) {
            q.push_back(k);
        }
    }
    q.into_iter().collect()
}

/// Recognize a finite unsigned induction on a straight-line latch path. All other loop
/// shapes retain an incomplete-coverage marker consumed by every semantic pass.
fn counted_loop<'a>(
    header: &'a IrBlock,
    blocks: &BTreeMap<&'a str, &'a IrBlock>,
    merge: &str,
    latch: &str,
    limit: usize,
) -> Option<(usize, Vec<&'a str>)> {
    let IrTerminator::CondBranch {
        cond: ValueRef::Ssa { id },
        true_target,
        false_target,
    } = &header.terminator
    else {
        return None;
    };
    if false_target != merge {
        return None;
    }
    let cmp = header
        .instructions
        .iter()
        .find(|i| i.result.as_ref() == Some(id))?;
    let IrOp::ICmp {
        pred: CmpPred::ULt,
        lhs: ValueRef::Ssa { id: induction },
        rhs:
            ValueRef::ConstInt {
                value: bound,
                width: 32,
                ..
            },
    } = &cmp.op
    else {
        return None;
    };
    let phi = header
        .phis
        .iter()
        .find(|p| &p.result == induction && p.incomings.len() == 2)?;
    let init = phi.incomings.iter().find(|i| i.block != latch)?;
    let ValueRef::ConstInt {
        value: start,
        width: 32,
        ..
    } = init.value
    else {
        return None;
    };
    let ValueRef::Ssa { id: next } = &phi.incomings.iter().find(|i| i.block == latch)?.value else {
        return None;
    };
    let mut body = Vec::new();
    let mut cur = true_target.as_str();
    while cur != header.id {
        if body.contains(&cur) || cur == merge {
            return None;
        }
        let b = blocks.get(cur)?;
        if b.structured_control.is_some() {
            return None;
        }
        body.push(cur);
        let IrTerminator::Branch { target } = &b.terminator else {
            return None;
        };
        cur = target;
    }
    if body.last() != Some(&latch) {
        return None;
    }
    let step = body
        .iter()
        .flat_map(|b| &blocks[b].instructions)
        .find(|i| i.result.as_ref() == Some(next))?;
    let IrOp::IAdd {
        lhs: ValueRef::Ssa { id: base },
        rhs:
            ValueRef::ConstInt {
                value: stride,
                width: 32,
                ..
            },
    } = &step.op
    else {
        return None;
    };
    if base != induction || *stride <= 0 || !matches!(phi.ty, IrType::Int { width: 32, .. }) {
        return None;
    }
    let (start, bound, stride) = (
        u32::try_from(start).ok()?,
        u32::try_from(*bound).ok()?,
        u32::try_from(*stride).ok()?,
    );
    let trips = bound.saturating_sub(start).div_ceil(stride);
    start.checked_add(trips.checked_mul(stride)?)?;
    ((trips as usize) <= limit).then_some((trips as usize, body))
}

#[cfg(test)]
mod wave_identity_tests {
    use super::*;

    #[test]
    fn zero_ballot_requires_exactly_four_integer_words() {
        let mut dag = SmtDag::new();
        let word = IrType::Int {
            width: 32,
            signed: true,
        };
        let vector = |len| IrType::Vector {
            elem: Box::new(word.clone()),
            len,
        };
        let structure = |fields| IrType::Struct { name: None, fields };
        let args = [ValueRef::ConstBool { value: false }];
        let zero = dag.lit_bv(0, 32);
        for ty in [vector(4), structure(vec![word.clone(); 4])] {
            let result = wave_zero(&mut dag, WaveIntrinsic::Ballot, &args, Some(&ty));
            assert!(matches!(result, Some(SymVal::Composite(v))
                if v.len() == 4 && v.iter().all(|s| s.as_scalar() == Some(zero))));
        }
        for ty in [
            vector(3),
            structure(vec![word.clone(); 5]),
            structure(vec![IrType::Float { width: 32 }; 4]),
        ] {
            assert!(wave_zero(&mut dag, WaveIntrinsic::Ballot, &args, Some(&ty)).is_none());
        }
    }

    #[test]
    fn zero_reductions_check_width_and_operand_kind() {
        let mut dag = SmtDag::new();
        let int = |width| IrType::Int {
            width,
            signed: false,
        };
        let zero = |width| ValueRef::ConstInt {
            value: 0,
            width,
            signed: false,
        };
        for op in [WaveIntrinsic::Count, WaveIntrinsic::PrefixCount] {
            assert!(wave_zero(&mut dag, op, &[zero(32)], Some(&int(32))).is_none());
            assert!(wave_zero(
                &mut dag,
                op,
                &[ValueRef::ConstBool { value: false }],
                Some(&int(64))
            )
            .is_none());
        }
        for op in [WaveIntrinsic::Sum, WaveIntrinsic::PrefixSum] {
            for (arg, result) in [(16, 16), (32, 64), (64, 32)] {
                assert!(wave_zero(&mut dag, op, &[zero(arg)], Some(&int(result))).is_none());
            }
        }
        assert!(wave_zero(&mut dag, WaveIntrinsic::Xor, &[zero(32)], Some(&int(32))).is_none());
    }
}
