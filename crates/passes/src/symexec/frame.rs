//! Restoration boundaries. The SMT DAG, deadlines and consumed work are
//! monotonic. Calls commit memory effects. Lane probes discard their events.
//! A failed bounded attempt also restores memory before induction or havoc.
use super::*;

#[derive(Clone)]
pub(super) struct Bindings {
    pub vals: BTreeMap<String, SymVal>,
    footprints: ValFootprintMap,
    origins: BTreeMap<String, Vec<(NodeId, NodeId, u16, bool)>>,
    tag: String,
    tids: [NodeId; 3],
    block: String,
    inst: usize,
    lane: Option<usize>,
    loops: Vec<ActiveLoopFrame>,
    induction: bool,
    havoc: bool,
}
impl Bindings {
    pub fn enter(e: &mut CoreIrSymExec<'_>) -> Self {
        Self {
            vals: std::mem::take(&mut e.vals),
            footprints: std::mem::take(&mut e.val_footprints),
            origins: std::mem::take(&mut e.fmul_origins),
            tag: e.thread_tag.clone(),
            tids: e.trace.tid_nodes,
            block: e.cur_block_id.clone(),
            inst: e.cur_inst_index,
            lane: e.operand_lane.take(),
            loops: e.loop_stack.clone(),
            induction: e.enable_k_induction,
            havoc: e.in_havoc_region,
        }
    }
    pub fn restore(self, e: &mut CoreIrSymExec<'_>) {
        e.vals = self.vals;
        e.val_footprints = self.footprints;
        e.fmul_origins = self.origins;
        e.thread_tag = self.tag;
        e.trace.tid_nodes = self.tids;
        e.cur_block_id = self.block;
        e.cur_inst_index = self.inst;
        e.operand_lane = self.lane;
        e.loop_stack = self.loops;
        e.enable_k_induction = self.induction;
        e.in_havoc_region = self.havoc;
    }
}

// Roll back only the append-only suffixes. Never clone a growing trace per lane.
macro_rules! event_lengths {
    ($($name:ident),+ $(,)?) => {
        pub(super) struct Events { $($name: usize),+ }
        impl Events {
            pub fn capture(t:&ExecTrace)->Self {Self {$($name:t.$name.len()),+}}
            pub fn restore(self,t:&mut ExecTrace) {$(t.$name.truncate(self.$name);)+}
        }
    }
}
event_lengths!(
    append_sites,
    uav_accesses,
    shared_accesses,
    buffer_accesses,
    summarized_uavs,
    quad_sites,
    summarized_shared,
    break_iterations,
    vote_witnesses,
    opaque_join_phis,
    domain_hazards,
    fp_orders,
    uniformity_sites,
    dynamic_barriers,
    conditional_barriers,
    conditional_barrier_iters,
    pending_deep_loops,
    incomplete_control,
    opaque_nodes,
    unknown_effects
);

pub(super) struct Checkpoint {
    bindings: Bindings,
    shared: BTreeMap<String, BTreeMap<u64, SymVal>>,
    writes: BTreeMap<(String, Option<u32>), Vec<ResourceWrite>>,
    history: bool,
    heap: SepHeap,
    epoch: usize,
    uav_epoch: usize,
    events: Events,
    outputs: BTreeMap<String, ObservableOutput>,
    live: NodeId,
    discard: NodeId,
    stats: SepHeapReceiptStats,
}
impl Checkpoint {
    pub fn capture(e: &mut CoreIrSymExec<'_>) -> Self {
        let bindings = Bindings::enter(e);
        bindings.clone().restore(e);
        Self {
            bindings,
            shared: e.shared_mem_state.clone(),
            writes: e.resource_writes.clone(),
            history: e.abstract_memory_history,
            heap: e.sep_heap.clone(),
            epoch: e.epoch,
            uav_epoch: e.uav_epoch,
            events: Events::capture(&e.trace),
            outputs: e.trace.outputs.clone(),
            live: e.trace.live_at_end,
            discard: e.trace.ever_discarded,
            stats: e.trace.sep_heap_stats.clone(),
        }
    }
    pub fn restore(self, e: &mut CoreIrSymExec<'_>) {
        self.bindings.restore(e);
        e.shared_mem_state = self.shared;
        e.resource_writes = self.writes;
        e.abstract_memory_history = self.history;
        e.sep_heap = self.heap;
        e.epoch = self.epoch;
        e.uav_epoch = self.uav_epoch;
        self.events.restore(&mut e.trace);
        e.trace.outputs = self.outputs;
        e.trace.live_at_end = self.live;
        e.trace.ever_discarded = self.discard;
        e.trace.sep_heap_stats = self.stats;
    }
}

#[derive(Default)]
pub(super) struct ExitValues<'a> {
    pub values: BTreeMap<&'a str, SymVal>,
    pub spans: BTreeMap<&'a str, Vec<AccessSpan>>,
}
impl ExitValues<'_> {
    pub fn restore(mut self, e: &mut CoreIrSymExec<'_>) {
        for (id, value) in self.values {
            e.vals.insert(id.to_owned(), value);
            e.val_footprints
                .record(id, self.spans.remove(id).unwrap_or_default());
            e.fmul_origins.remove(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_ir() -> CoreSsaIr {
        serde_json::from_value(serde_json::json!({
            "schema_version": "core_ssa_ir.v1",
            "unit_id": "frame_test",
            "producer": {
                "name": "test",
                "version": "1",
                "frontend_sha256": "1".repeat(64),
                "artifact_sha256": "2".repeat(64)
            },
            "execution_model": {
                "stage": "cs",
                "entry_point": "main",
                "local_size": [1, 1, 1],
                "fp_model": {
                    "mode": "StrictIEEE",
                    "allow_contraction": false,
                    "native_fp16": false,
                    "min_precision_as_fp16": false,
                    "fp16_denorm": "preserve",
                    "fp32_denorm": "preserve"
                }
            },
            "shared_memory": [],
            "resources": [],
            "provenance_table": [],
            "functions": [{
                "id": "f",
                "name": "main",
                "is_entry": true,
                "params": [],
                "return_type": {"kind": "void"},
                "blocks": [{
                    "id": "entry",
                    "phis": [],
                    "instructions": [],
                    "terminator": {"kind": "return"}
                }]
            }]
        }))
        .unwrap()
    }

    fn make_exec<'a>(ir: &'a CoreSsaIr, dag: &'a mut SmtDag) -> CoreIrSymExec<'a> {
        let tid_x = dag.declare_const("tid_x", SmtSort::Bv(32));
        let tid_y = dag.declare_const("tid_y", SmtSort::Bv(32));
        let tid_z = dag.declare_const("tid_z", SmtSort::Bv(32));
        let init_false = dag.lit_bool(false);
        let init_true = dag.lit_bool(true);
        let hw_fp = HardwareFpLowering::new(ir.execution_model.fp_model.clone());
        CoreIrSymExec {
            ir,
            dag,
            hw_fp,
            descriptors: None,
            bindings: Default::default(),
            side: "single".into(),
            thread_tag: "t0".into(),
            max_loop_unroll: 16,
            enable_sep_heap: true,
            enable_barrier_perm: false,
            enable_k_induction: true,
            slice_target: SymExecSliceTarget::Full,
            coi_slice: None,
            nested_loop_steps_used: 0,
            nested_loop_step_budget: DEFAULT_NESTED_LOOP_STEP_BUDGET,
            in_havoc_region: false,
            sep_heap: SepHeap::new(),
            val_footprints: ValFootprintMap::new(),
            epoch: 1,
            uav_epoch: 0,
            abstract_memory_history: false,
            writes: ExternalWrites::default(),
            disjoint_static_srv_uav: false,
            loop_stack: Vec::new(),
            static_barrier_ordinals: BTreeMap::new(),
            cur_block_id: "bb0".into(),
            cur_inst_index: 3,
            vals: BTreeMap::new(),
            shared_mem_state: BTreeMap::new(),
            reach_rules: BTreeMap::new(),
            resource_writes: BTreeMap::new(),
            prefixes: BTreeMap::new(),
            loop_wave: None,
            operand_lane: Some(2),
            fmul_origins: BTreeMap::new(),
            trace: ExecTrace {
                used_disjoint_srv_uav_premise: false,
                thread_tag: "t0".into(),
                thread_bounds_assertions: Vec::new(),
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
                sep_heap_stats: SepHeapReceiptStats::default(),
                budget_exhausted: false,
                sliced_insts_skipped: 0,
                havoc_loops_abstracted: 0,
                sep_heap: Some(SepHeap::new()),
            },
        }
    }

    #[test]
    fn checkpoint_and_bindings_restore_mutable_state_without_leaks() {
        let ir = empty_ir();
        let mut dag = SmtDag::new();
        let v0 = dag.lit_bv(7, 32);
        let v1 = dag.lit_bv(99, 32);
        let span = AccessSpan {
            region: crate::sep_heap::HeapRegionId::Shared("s0".into()),
            range: crate::sep_heap::SymByteRange::from_const_bytes(&mut dag, 0, 4),
        };
        let mut exec = make_exec(&ir, &mut dag);
        exec.vals.insert("x".into(), SymVal::Scalar(v0));
        exec.val_footprints.record("x", vec![span.clone()]);
        exec.fmul_origins
            .insert("x".into(), vec![(v0, v1, 32, false)]);

        let dag_before = exec.dag.len();
        let cp = Checkpoint::capture(&mut exec);
        // Mutate every tracked mutable field + append trace events.
        exec.vals.insert("leaked".into(), SymVal::Scalar(v1));
        exec.val_footprints.record("leaked", vec![span.clone()]);
        exec.fmul_origins
            .insert("leaked".into(), vec![(v1, v0, 32, true)]);
        exec.thread_tag = "peer".into();
        exec.cur_block_id = "bb9".into();
        exec.cur_inst_index = 42;
        exec.operand_lane = None;
        exec.epoch = 9;
        exec.abstract_memory_history = true;
        exec.in_havoc_region = true;
        exec.trace.incomplete_control.push(OpaqueRef {
            node: "n".into(),
            op_name: "loop".into(),
            reason: "temp".into(),
        });
        exec.trace.live_at_end = exec.dag.lit_bool(false);
        exec.trace.ever_discarded = exec.dag.lit_bool(true);
        let _extra = exec.dag.lit_bv(1234, 32);

        cp.restore(&mut exec);
        assert!(exec.vals.contains_key("x") && !exec.vals.contains_key("leaked"));
        assert_eq!(exec.val_footprints.get("x").len(), 1);
        assert!(exec.val_footprints.get("leaked").is_empty());
        assert!(exec.fmul_origins.contains_key("x") && !exec.fmul_origins.contains_key("leaked"));
        assert_eq!(exec.thread_tag, "t0");
        assert_eq!(exec.cur_block_id, "bb0");
        assert_eq!(exec.cur_inst_index, 3);
        assert_eq!(exec.operand_lane, Some(2));
        assert_eq!(exec.epoch, 1);
        assert!(!exec.abstract_memory_history);
        assert!(!exec.in_havoc_region);
        assert!(exec.trace.incomplete_control.is_empty());
        // DAG stays monotonic after rollback.
        assert!(exec.dag.len() > dag_before);

        // ExitValues replaces values and footprints while clearing stale fmul_origins.
        let mut exits = ExitValues::default();
        exits.values.insert("x", SymVal::Scalar(v1));
        exits.spans.insert("x", Vec::new());
        exits.restore(&mut exec);
        assert_eq!(exec.vals.get("x").and_then(SymVal::as_scalar), Some(v1));
        assert!(exec.val_footprints.get("x").is_empty());
        assert!(!exec.fmul_origins.contains_key("x"));
    }
}
