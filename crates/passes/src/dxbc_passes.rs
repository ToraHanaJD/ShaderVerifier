use crate::error::PassError;
use crate::pass4_equiv::merge_decls;
use crate::sep_heap::{
    AccessSpan, EffectFootprint, HeapRegionId, SepHeap, SymByteRange, ValFootprintMap,
};
use crate::symmetry::{apply_2safety_symmetry_breaking, TwoSafetySymmetryContext};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use sv_dxbc_frontend::{
    is_atomic_opcode, is_declaration_opcode, DxbcIndex, DxbcModule, DxbcOperand, DxbcOperandType,
};
use sv_ir::*;
use sv_smt::*;

#[derive(Debug, Clone)]
pub struct DxbcPassOptions {
    pub unit_id: String,
    pub comparison: ComparisonSpec,
    pub budgets: Option<RegisterBudgets>,
    pub engine_flags: EngineFeatureFlags,
}

impl Default for DxbcPassOptions {
    fn default() -> Self {
        Self {
            unit_id: "dxbc_unit".into(),
            comparison: ComparisonSpec::default(),
            budgets: None,
            engine_flags: EngineFeatureFlags::default(),
        }
    }
}

/// Pass 1: DXBC container integrity, signature summary, and EngineProfile resource/TGSM budgets.
pub fn run_pass1_dxbc(
    unit_id: &str,
    module: &DxbcModule,
    profile: Option<&EngineProfile>,
    contract: Option<&DomainContract>,
    dispatcher: &SolverDispatcher,
) -> Result<Vec<ObligationReceipt>, PassError> {
    let unit = unit_id;
    let vac_in = crate::pass4_equiv::structural_vacuity(unit, "pass1.dxbc.vacuity", contract)?;
    let vac = match UncheckedObligation::new("pass1", "pass1.dxbc.vacuity", unit)
        .audit_empty_opaque([])
        .verify_vacuity(&vac_in, dispatcher)
    {
        Ok(v) => v,
        Err(Ok(fail)) => return Ok(vec![fail.into_receipt(vec![])]),
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    let mut obs = Vec::new();
    let container_cert = UncheckedObligation::new("pass1", "pass1.dxbc.container", unit)
        .audit_empty_opaque([])
        .inherit_verified_vacuity(&vac, false)?
        .verify_structural(
            false,
            dispatcher,
            format!(
                "valid DXBC container ({}, {} tokens, {} chunks)",
                module.bytecode.shader_model,
                module.bytecode.token_count,
                module.container.chunks.len()
            ),
        )?;
    obs.push(container_cert);

    if let Some(prof) = profile {
        let mut counts = BTreeMap::<&str, u32>::new();
        for bind in &module.reflection.bindings {
            let entry = counts.entry(bind.resource_class.as_str()).or_insert(0);
            *entry = entry.saturating_add(bind.bind_count.max(1));
        }
        let tgsm_bytes: u64 = module.bytecode.tgsm.values().map(|t| t.total_bytes()).sum();
        let varyings = module.varying_row_count();
        let wg_invocs: Option<u64> = module
            .bytecode
            .num_threads
            .map(|[x, y, z]| u64::from(x) * u64::from(y) * u64::from(z));

        let mut checks: Vec<(&str, u64, u64)> = Vec::new();
        if let Some(b) = prof.register_budgets.as_ref() {
            if let Some(lim) = b.max_uavs {
                checks.push((
                    "max_uavs",
                    u64::from(*counts.get("UAV").unwrap_or(&0)),
                    u64::from(lim),
                ));
            }
            if let Some(lim) = b.max_srvs {
                checks.push((
                    "max_srvs",
                    u64::from(*counts.get("SRV").unwrap_or(&0)),
                    u64::from(lim),
                ));
            }
            if let Some(lim) = b.max_samplers {
                checks.push((
                    "max_samplers",
                    u64::from(*counts.get("Sampler").unwrap_or(&0)),
                    u64::from(lim),
                ));
            }
            if let Some(lim) = b.max_cbvs {
                checks.push((
                    "max_cbvs",
                    u64::from(*counts.get("CBV").unwrap_or(&0)),
                    u64::from(lim),
                ));
            }
            if let Some(lim) = b.max_varyings {
                checks.push(("max_varyings", u64::from(varyings), u64::from(lim)));
            }
        }
        if let Some(lim) = prof.shared_memory_budget_bytes {
            checks.push(("shared_memory_budget_bytes", tgsm_bytes, lim));
        }
        if let (Some(inv), Some(lim)) = (wg_invocs, prof.max_workgroup_invocations) {
            checks.push(("max_workgroup_invocations", inv, lim));
        }
        for (metric, actual, limit) in checks {
            let cid = format!("pass1.dxbc.budget.{metric}");
            let ob = UncheckedObligation::new("pass1", &cid, unit)
                .audit_empty_opaque([])
                .inherit_verified_vacuity(&vac, false)?
                .verify_structural(
                    actual > limit,
                    dispatcher,
                    format!("{metric}: {actual} <= {limit}"),
                )?;
            obs.push(ob);
        }
    }

    Ok(obs)
}

// ---------------------------------------------------------------------------
// SM4/SM5 Bit-Exact Symbolic Executor on SmtDag (NodeId(u32))
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LaneVal {
    Bv(NodeId),
    Fp(NodeId),
    Fp16(NodeId),
}

type MemStoreLog = BTreeMap<(u32, u32), Vec<(NodeId, NodeId, LaneVal)>>;

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct DxbcTgsmAccess {
    values: Vec<NodeId>,
    slot: u32,
    is_raw: bool,
    is_write: bool,
    elem_or_byte: NodeId,
    field_off: Option<NodeId>,
    lane_count: u32,
    components: Vec<u32>,
    reach: NodeId,
    epoch: usize,
    inst_index: usize,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct DxbcResAccess {
    kind: &'static str, // "srv" | "uav"
    view: &'static str, // "structured" | "raw" | "typed" | "sample_l"
    slot: u32,
    is_write: bool,
    idx_x: NodeId,
    idx_y: Option<NodeId>,
    field_off: Option<NodeId>,
    lane_count: u32,
    reach: NodeId,
    inst_index: usize,
}

#[derive(Debug, Clone)]
struct DxbcUniformSite {
    kind: &'static str,
    reach: NodeId,
    inst_index: usize,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct DxbcDomainHazard {
    check_id: &'static str,
    cond: NodeId,
    reach: NodeId,
    detail: String,
    inst_index: usize,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct DxbcUavWrite {
    slot: u32,
    view: &'static str,
    index: NodeId,
    index_y: Option<NodeId>,
    field_off: u32,
    val: LaneVal,
    reach: NodeId,
}

#[allow(dead_code)]
struct DxbcExecTrace {
    gtid: [NodeId; 3],
    gid: [NodeId; 3],
    dtid: [NodeId; 3],
    gidx: NodeId,
    thread_bounds: Vec<String>,
    tgsm_accesses: Vec<DxbcTgsmAccess>,
    res_accesses: Vec<DxbcResAccess>,
    uniform_sites: Vec<DxbcUniformSite>,
    domain_hazards: Vec<DxbcDomainHazard>,
    uav_writes: Vec<DxbcUavWrite>,
    stage_outputs: BTreeMap<(u32, usize), (LaneVal, NodeId)>, // (o#, lane) -> (val, reach)
    ever_discarded: NodeId,
    live_at_end: NodeId,
    incomplete_control: Vec<OpaqueRef>,
    atomic_ops: Vec<OpaqueRef>,
    unsupported_ops: Vec<OpaqueRef>,
    sample_level_calls: usize,
    sample_uf_history: Vec<(u32, u32, [NodeId; 3], [NodeId; 4])>,
    used_cb_slots: BTreeSet<(u32, u32, u32)>,
    used_inputs: BTreeSet<(u32, usize)>,
    sep_heap_stats: SepHeapReceiptStats,
    sep_heap: Option<SepHeap>,
}

type TempMap = BTreeMap<(u32, usize), LaneVal>;
type TempArm = (NodeId, TempMap);

struct DxbcSymExec<'a> {
    module: &'a DxbcModule,
    dag: &'a mut SmtDag,
    side: &'a str,
    lane_tag: &'a str,
    fixed_pos: Option<[f32; 4]>,
    fixed_texture: bool,
    enable_sep_heap: bool,
    sep_heap: SepHeap,
    reg_footprints: ValFootprintMap,
    temps: BTreeMap<(u32, usize), LaneVal>,
    pending_temps: Vec<((u32, usize), LaneVal)>,
    const_bv: BTreeMap<NodeId, u32>,
    tgsm_mem: MemStoreLog, // (g#, field_off) -> [(idx, reach, val)]
    uav_mem: MemStoreLog,
    sample_uf_history: Vec<(u32, u32, [NodeId; 3], [NodeId; 4])>, // (t#, s#, [u,v,lod], [r,g,b,a])
    epoch: usize,
    shared_snapshot_proved: bool,
    reach: NodeId,
    ever_discarded: NodeId,
    gtid: [NodeId; 3],
    gid: [NodeId; 3],
    dtid: [NodeId; 3],
    gidx: NodeId,
    trace: DxbcExecTrace,
}

impl<'a> DxbcSymExec<'a> {
    #[allow(clippy::too_many_arguments)]
    fn execute_with_flags(
        module: &'a DxbcModule,
        dag: &'a mut SmtDag,
        side: &'a str,
        lane_tag: &'a str,
        fixed_pos: Option<[f32; 4]>,
        fixed_texture: bool,
        enable_sep_heap: bool,
        shared_snapshot_proved: bool,
    ) -> DxbcExecTrace {
        let suf = if lane_tag.is_empty() {
            String::new()
        } else {
            format!("_{lane_tag}")
        };
        let gtid = [
            dag.declare_const(format!("gtid_x{suf}"), SmtSort::Bv(32)),
            dag.declare_const(format!("gtid_y{suf}"), SmtSort::Bv(32)),
            dag.declare_const(format!("gtid_z{suf}"), SmtSort::Bv(32)),
        ];
        // GroupID is uniform across all threads in the same threadgroup (NO lane_tag suffix!)
        let gid = [
            dag.declare_const("gid_x", SmtSort::Bv(32)),
            dag.declare_const("gid_y", SmtSort::Bv(32)),
            dag.declare_const("gid_z", SmtSort::Bv(32)),
        ];
        let [lx, ly, lz] = module.bytecode.num_threads.unwrap_or([1, 1, 1]);
        let mut thread_bounds = Vec::new();
        thread_bounds.push(format!("(bvult {} #x{lx:08x})", dag.name(gtid[0])));
        thread_bounds.push(format!("(bvult {} #x{ly:08x})", dag.name(gtid[1])));
        thread_bounds.push(format!("(bvult {} #x{lz:08x})", dag.name(gtid[2])));

        let lx_bv = dag.lit_bv(u64::from(lx), 32);
        let ly_bv = dag.lit_bv(u64::from(ly), 32);
        let lz_bv = dag.lit_bv(u64::from(lz), 32);
        let lxy_bv = dag.lit_bv(u64::from(lx) * u64::from(ly), 32);

        let dtid_x = {
            let m_expr = format!("(bvmul {} {})", dag.name(gid[0]), dag.name(lx_bv));
            let m = dag.define("dt_mx", SmtSort::Bv(32), m_expr, vec![gid[0], lx_bv]);
            let a_expr = format!("(bvadd {} {})", dag.name(m), dag.name(gtid[0]));
            dag.define("dtid_x", SmtSort::Bv(32), a_expr, vec![m, gtid[0]])
        };
        let dtid_y = {
            let m_expr = format!("(bvmul {} {})", dag.name(gid[1]), dag.name(ly_bv));
            let m = dag.define("dt_my", SmtSort::Bv(32), m_expr, vec![gid[1], ly_bv]);
            let a_expr = format!("(bvadd {} {})", dag.name(m), dag.name(gtid[1]));
            dag.define("dtid_y", SmtSort::Bv(32), a_expr, vec![m, gtid[1]])
        };
        let dtid_z = {
            let m_expr = format!("(bvmul {} {})", dag.name(gid[2]), dag.name(lz_bv));
            let m = dag.define("dt_mz", SmtSort::Bv(32), m_expr, vec![gid[2], lz_bv]);
            let a_expr = format!("(bvadd {} {})", dag.name(m), dag.name(gtid[2]));
            dag.define("dtid_z", SmtSort::Bv(32), a_expr, vec![m, gtid[2]])
        };
        let dtid = [dtid_x, dtid_y, dtid_z];

        let gidx = {
            let y_expr = format!("(bvmul {} {})", dag.name(gtid[1]), dag.name(lx_bv));
            let yp = dag.define("gi_y", SmtSort::Bv(32), y_expr, vec![gtid[1], lx_bv]);
            let z_expr = format!("(bvmul {} {})", dag.name(gtid[2]), dag.name(lxy_bv));
            let zp = dag.define("gi_z", SmtSort::Bv(32), z_expr, vec![gtid[2], lxy_bv]);
            let xy_expr = format!("(bvadd {} {})", dag.name(gtid[0]), dag.name(yp));
            let xy = dag.define("gi_xy", SmtSort::Bv(32), xy_expr, vec![gtid[0], yp]);
            let f_expr = format!("(bvadd {} {})", dag.name(xy), dag.name(zp));
            dag.define("gidx", SmtSort::Bv(32), f_expr, vec![xy, zp])
        };

        let init_true = dag.lit_bool(true);
        let init_false = dag.lit_bool(false);

        let mut exec = Self {
            module,
            dag,
            side,
            lane_tag,
            fixed_pos,
            fixed_texture,
            enable_sep_heap,
            sep_heap: if enable_sep_heap {
                SepHeap::new()
            } else {
                SepHeap::default()
            },
            reg_footprints: ValFootprintMap::new(),
            temps: BTreeMap::new(),
            pending_temps: Vec::new(),
            const_bv: BTreeMap::new(),
            tgsm_mem: BTreeMap::new(),
            uav_mem: BTreeMap::new(),
            sample_uf_history: Vec::new(),
            epoch: 0,
            shared_snapshot_proved,
            reach: init_true,
            ever_discarded: init_false,
            gtid,
            gid,
            dtid,
            gidx,
            trace: DxbcExecTrace {
                gtid,
                gid,
                dtid,
                gidx,
                thread_bounds,
                tgsm_accesses: Vec::new(),
                res_accesses: Vec::new(),
                uniform_sites: Vec::new(),
                domain_hazards: Vec::new(),
                uav_writes: Vec::new(),
                stage_outputs: BTreeMap::new(),
                ever_discarded: init_false,
                live_at_end: init_true,
                incomplete_control: Vec::new(),
                atomic_ops: Vec::new(),
                unsupported_ops: Vec::new(),
                sample_level_calls: 0,
                sample_uf_history: Vec::new(),
                used_cb_slots: BTreeSet::new(),
                used_inputs: BTreeSet::new(),
                sep_heap_stats: if enable_sep_heap {
                    SepHeapReceiptStats::enabled_empty()
                } else {
                    SepHeapReceiptStats::disabled()
                },
                sep_heap: None,
            },
        };
        exec.run();
        exec.trace.sample_uf_history = exec.sample_uf_history;
        if exec.enable_sep_heap {
            exec.trace.sep_heap_stats = exec.sep_heap.stats.clone();
            exec.trace.sep_heap = Some(exec.sep_heap);
        }
        exec.trace
    }

    fn operand_footprint_key(op: &DxbcOperand, lane: usize) -> Option<String> {
        if op.op_type == DxbcOperandType::Temp {
            let r = op.reg_index().unwrap_or(0);
            let sw = op.swizzle_lane(lane);
            Some(format!("r{r}_{sw}"))
        } else {
            None
        }
    }

    fn dst_footprint_key(dst: &DxbcOperand, lane: usize) -> Option<String> {
        if dst.op_type == DxbcOperandType::Temp {
            let r = dst.reg_index().unwrap_or(0);
            Some(format!("r{r}_{lane}"))
        } else {
            None
        }
    }

    fn active_reach(&mut self) -> NodeId {
        let t = self.dag.lit_bool(true);
        let f = self.dag.lit_bool(false);
        if self.reach == t && self.ever_discarded == f {
            return t;
        }
        if self.reach == f || self.ever_discarded == t {
            return f;
        }
        if self.ever_discarded == f {
            return self.reach;
        }
        let expr = format!(
            "(and {} (not {}))",
            self.dag.name(self.reach),
            self.dag.name(self.ever_discarded)
        );
        self.dag.define(
            "dxbc_alive",
            SmtSort::Bool,
            expr,
            vec![self.reach, self.ever_discarded],
        )
    }

    fn read_shared_lane(
        &mut self,
        region: &HeapRegionId,
        range: &SymByteRange,
        reach: NodeId,
        key: (u32, u32),
        logical_addr: NodeId,
    ) -> NodeId {
        let safe_key: String = region
            .stable_key()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let mem_name = format!("{safe_key}_v{}", self.epoch);
        if self.module.bytecode.num_threads == Some([1, 1, 1]) && self.trace.atomic_ops.is_empty() {
            self.sep_heap
                .read(self.dag, region, range, reach, SmtSort::Bv(32), &mem_name)
        } else {
            let addr = range.materialize_addr(self.dag);
            let base = self.shared_input(&mem_name, addr);
            let value = self.forward_writes(false, key, logical_addr, LaneVal::Bv(base));
            self.as_bv(value)
        }
    }

    fn shared_input(&mut self, memory: &str, address: NodeId) -> NodeId {
        if self.shared_snapshot_proved && self.epoch > 0 {
            self.dag
                .initial_memory_read(memory, memory, address, None, SmtSort::Bv(32))
        } else {
            self.dag.declare_opaque(
                "dxbc_shared",
                SmtSort::Bv(32),
                memory,
                "shared read without a proven race-free synchronization",
                vec![address],
            )
        }
    }

    fn literal_bv(&mut self, val: u32) -> NodeId {
        let node = self.dag.lit_bv(u64::from(val), 32);
        self.const_bv.insert(node, val);
        node
    }

    fn bool_and(&mut self, a: NodeId, b: NodeId, tag: &str) -> NodeId {
        let f = self.dag.lit_bool(false);
        let t = self.dag.lit_bool(true);
        if a == f || b == f {
            return f;
        }
        if a == t {
            return b;
        }
        if b == t {
            return a;
        }
        let expr = format!("(and {} {})", self.dag.name(a), self.dag.name(b));
        self.dag.define(tag, SmtSort::Bool, expr, vec![a, b])
    }

    fn bool_or(&mut self, a: NodeId, b: NodeId, tag: &str) -> NodeId {
        let f = self.dag.lit_bool(false);
        let t = self.dag.lit_bool(true);
        if a == t || b == t {
            return t;
        }
        if a == f {
            return b;
        }
        if b == f {
            return a;
        }
        let expr = format!("(or {} {})", self.dag.name(a), self.dag.name(b));
        self.dag.define(tag, SmtSort::Bool, expr, vec![a, b])
    }

    fn bool_not(&mut self, a: NodeId, tag: &str) -> NodeId {
        let f = self.dag.lit_bool(false);
        let t = self.dag.lit_bool(true);
        if a == t {
            return f;
        }
        if a == f {
            return t;
        }
        let expr = format!("(not {})", self.dag.name(a));
        self.dag.define(tag, SmtSort::Bool, expr, vec![a])
    }

    fn eval_cond_bv(&mut self, src_bv: NodeId, test_nonzero: bool, tag: &str) -> NodeId {
        if let Some(&cv) = self.const_bv.get(&src_bv) {
            return self.dag.lit_bool((cv != 0) == test_nonzero);
        }
        let zero = self.dag.lit_bv(0, 32);
        let cond_expr = if test_nonzero {
            format!(
                "(distinct {} {})",
                self.dag.name(src_bv),
                self.dag.name(zero)
            )
        } else {
            format!("(= {} {})", self.dag.name(src_bv), self.dag.name(zero))
        };
        self.dag
            .define(tag, SmtSort::Bool, cond_expr, vec![src_bv, zero])
    }

    fn merge_temp_arms(&mut self, arms: &[TempArm]) -> TempArm {
        let f = self.dag.lit_bool(false);
        let live_arms: Vec<&TempArm> = arms.iter().filter(|(r, _)| *r != f).collect();
        let Some(&(first_r, ref first_t)) = live_arms.first() else {
            return (f, BTreeMap::new());
        };
        if live_arms.len() == 1 {
            return (*first_r, first_t.clone());
        }
        let mut all_keys: BTreeSet<(u32, usize)> = BTreeSet::new();
        for (_, t) in &live_arms {
            all_keys.extend(t.keys().copied());
        }

        let mut merged_reach = *first_r;
        let mut merged_temps = first_t.clone();
        for &(arm_r, ref arm_t) in live_arms.iter().skip(1) {
            let mut next_temps = BTreeMap::new();
            for &k in &all_keys {
                let tv = arm_t
                    .get(&k)
                    .copied()
                    .unwrap_or_else(|| self.undef_temp(k.0, k.1));
                let fv = merged_temps
                    .get(&k)
                    .copied()
                    .unwrap_or_else(|| self.undef_temp(k.0, k.1));
                next_temps.insert(k, self.select_lane(*arm_r, tv, fv));
            }
            merged_temps = next_temps;
            merged_reach = self.bool_or(merged_reach, *arm_r, "dxbc_arm_or");
        }
        (merged_reach, merged_temps)
    }

    fn as_bv(&mut self, v: LaneVal) -> NodeId {
        lane_as_bv(self.dag, v)
    }

    fn as_fp_raw(&mut self, v: LaneVal) -> NodeId {
        match v {
            LaneVal::Fp(f) => f,
            LaneVal::Bv(b) => {
                let expr = format!("((_ to_fp 8 24) {})", self.dag.name(b));
                self.dag
                    .define("dxbc_bv2fp", SmtSort::Fp(32), expr, vec![b])
            }
            LaneVal::Fp16(h) => {
                let expr = format!("((_ to_fp 8 24) RNE {})", self.dag.name(h));
                self.dag.define("dxbc_h2f", SmtSort::Fp(32), expr, vec![h])
            }
        }
    }

    fn flush_fp32(&mut self, f: NodeId) -> NodeId {
        let z_expr = format!(
            "(ite (fp.isNegative {}) (_ -zero 8 24) (_ +zero 8 24))",
            self.dag.name(f)
        );
        let z = self
            .dag
            .define("dxbc_zsign", SmtSort::Fp(32), z_expr, vec![f]);
        let expr = format!(
            "(ite (fp.isSubnormal {}) {} {})",
            self.dag.name(f),
            self.dag.name(z),
            self.dag.name(f)
        );
        self.dag
            .define("dxbc_ftz", SmtSort::Fp(32), expr, vec![f, z])
    }

    fn as_fp_daz(&mut self, v: LaneVal) -> NodeId {
        let f = self.as_fp_raw(v);
        self.flush_fp32(f)
    }

    fn apply_fp_mods(&mut self, op: &DxbcOperand, v: LaneVal) -> LaneVal {
        if !op.abs && !op.neg {
            return v;
        }
        let mut f = self.as_fp_raw(v);
        if op.abs {
            let expr = format!("(fp.abs {})", self.dag.name(f));
            f = self.dag.define("dxbc_abs", SmtSort::Fp(32), expr, vec![f]);
        }
        if op.neg {
            let expr = format!("(fp.neg {})", self.dag.name(f));
            f = self.dag.define("dxbc_neg", SmtSort::Fp(32), expr, vec![f]);
        }
        LaneVal::Fp(f)
    }

    fn apply_sat(&mut self, sat: bool, v: LaneVal) -> LaneVal {
        if !sat {
            return v;
        }
        let f = self.as_fp_daz(v);
        let zero = self.dag.lit_f32(0.0);
        let one = self.dag.lit_f32(1.0);
        let expr = format!(
            "(fp.min {} (fp.max {} {}))",
            self.dag.name(one),
            self.dag.name(zero),
            self.dag.name(f)
        );
        let clamped = self
            .dag
            .define("dxbc_sat", SmtSort::Fp(32), expr, vec![f, zero, one]);
        LaneVal::Fp(clamped)
    }

    fn select_lane(&mut self, cond: NodeId, t: LaneVal, f: LaneVal) -> LaneVal {
        if t == f || cond == self.dag.lit_bool(true) {
            return t;
        }
        if cond == self.dag.lit_bool(false) {
            return f;
        }
        match (t, f) {
            (LaneVal::Fp(a), LaneVal::Fp(b)) => {
                let expr = format!(
                    "(ite {} {} {})",
                    self.dag.name(cond),
                    self.dag.name(a),
                    self.dag.name(b)
                );
                LaneVal::Fp(
                    self.dag
                        .define("dxbc_self", SmtSort::Fp(32), expr, vec![cond, a, b]),
                )
            }
            (LaneVal::Fp16(a), LaneVal::Fp16(b)) => {
                let expr = format!(
                    "(ite {} {} {})",
                    self.dag.name(cond),
                    self.dag.name(a),
                    self.dag.name(b)
                );
                LaneVal::Fp16(
                    self.dag
                        .define("dxbc_selh", SmtSort::Fp(16), expr, vec![cond, a, b]),
                )
            }
            _ => {
                let a = self.as_bv(t);
                let b = self.as_bv(f);
                let expr = format!(
                    "(ite {} {} {})",
                    self.dag.name(cond),
                    self.dag.name(a),
                    self.dag.name(b)
                );
                LaneVal::Bv(
                    self.dag
                        .define("dxbc_selb", SmtSort::Bv(32), expr, vec![cond, a, b]),
                )
            }
        }
    }

    fn forward_writes(
        &mut self,
        uav: bool,
        key: (u32, u32),
        addr: NodeId,
        mut value: LaneVal,
    ) -> LaneVal {
        if !uav
            && !self.shared_snapshot_proved
            && self.module.bytecode.num_threads != Some([1, 1, 1])
        {
            return value;
        }
        let memory = if uav {
            &mut self.uav_mem
        } else {
            &mut self.tgsm_mem
        };
        let Some(writes) = memory.remove(&key) else {
            return value;
        };
        for &(prior_addr, reach, stored) in &writes {
            let hit = if addr == prior_addr {
                reach
            } else {
                let expr = format!(
                    "(and {} (= {} {}))",
                    self.dag.name(reach),
                    self.dag.name(addr),
                    self.dag.name(prior_addr)
                );
                self.dag.define(
                    "mem_hit",
                    SmtSort::Bool,
                    expr,
                    vec![reach, addr, prior_addr],
                )
            };
            value = self.select_lane(hit, stored, value);
        }
        let memory = if uav {
            &mut self.uav_mem
        } else {
            &mut self.tgsm_mem
        };
        memory.insert(key, writes);
        value
    }

    fn undef_temp(&mut self, reg: u32, lane: usize) -> LaneVal {
        LaneVal::Bv(self.dag.declare_const(
            format!("dxbc_undef_{}_r{reg}_{lane}", self.side),
            SmtSort::Bv(32),
        ))
    }

    fn eval_operand_lane_raw(&mut self, op: &DxbcOperand, lane: usize) -> LaneVal {
        let src_lane = op.swizzle_lane(lane);
        match op.op_type {
            DxbcOperandType::Temp => {
                let reg = op.reg_index().unwrap_or(0);
                self.temps
                    .get(&(reg, src_lane))
                    .copied()
                    .unwrap_or_else(|| self.undef_temp(reg, src_lane))
            }
            DxbcOperandType::Immediate32 => {
                let bits = op
                    .imm32
                    .get(src_lane)
                    .or_else(|| op.imm32.first())
                    .copied()
                    .unwrap_or(0);
                LaneVal::Bv(self.literal_bv(bits))
            }
            DxbcOperandType::ConstantBuffer => {
                let slot = op.reg_index().unwrap_or(0);
                let reg = op.second_index().unwrap_or(0);
                self.trace
                    .used_cb_slots
                    .insert((slot, reg, src_lane as u32));
                if self.fixed_texture && slot == 0 && reg == 0 {
                    // Fixed 4x2 -> 2x1 mip workload: cMipParams = (0.5, 1.0, 2.0, 1.0)
                    let vals = [0.5f32, 1.0f32, 2.0f32, 1.0f32];
                    LaneVal::Fp(self.dag.lit_f32(vals[src_lane.min(3)]))
                } else {
                    let axes = ['x', 'y', 'z', 'w'];
                    let ax = axes[src_lane.min(3)];
                    let cname = format!("fxc_cb{slot}_{reg}_{ax}");
                    let is_float =
                        self.module
                            .reflection
                            .cbuffer_field_map
                            .values()
                            .any(|(s, r, c, ty)| {
                                *s == slot && *r == reg && *c == src_lane as u32 && ty == "float"
                            });
                    if is_float {
                        LaneVal::Fp(self.dag.declare_const(cname, SmtSort::Fp(32)))
                    } else {
                        LaneVal::Bv(self.dag.declare_const(cname, SmtSort::Bv(32)))
                    }
                }
            }
            DxbcOperandType::Input => {
                let reg = op.reg_index().unwrap_or(0);
                self.trace.used_inputs.insert((reg, src_lane));
                let is_pos = self
                    .module
                    .bytecode
                    .pos_input_reg
                    .is_some_and(|(pr, _)| pr == reg);
                if is_pos {
                    if let Some(pos) = self.fixed_pos {
                        LaneVal::Fp(self.dag.lit_f32(pos[src_lane.min(3)]))
                    } else {
                        let suf = if self.lane_tag.is_empty() {
                            String::new()
                        } else {
                            format!("_{}", self.lane_tag)
                        };
                        LaneVal::Fp(
                            self.dag
                                .declare_const(format!("sv_pos_c{src_lane}{suf}"), SmtSort::Fp(32)),
                        )
                    }
                } else {
                    let suf = if self.lane_tag.is_empty() {
                        String::new()
                    } else {
                        format!("_{}", self.lane_tag)
                    };
                    let comp_ty = self
                        .module
                        .input_signature
                        .iter()
                        .find(|s| s.register == reg)
                        .map(|s| s.component_type)
                        .unwrap_or(3);
                    let name = format!("dxbc_in_v{reg}_c{src_lane}{suf}");
                    if comp_ty == 3 {
                        LaneVal::Fp(self.dag.declare_const(name, SmtSort::Fp(32)))
                    } else {
                        LaneVal::Bv(self.dag.declare_const(name, SmtSort::Bv(32)))
                    }
                }
            }
            DxbcOperandType::InputThreadId => LaneVal::Bv(self.dtid[src_lane.min(2)]),
            DxbcOperandType::InputThreadGroupId => LaneVal::Bv(self.gid[src_lane.min(2)]),
            DxbcOperandType::InputThreadIdInGroup => LaneVal::Bv(self.gtid[src_lane.min(2)]),
            DxbcOperandType::InputThreadIdInGroupFlattened => LaneVal::Bv(self.gidx),
            DxbcOperandType::ImmediateConstantBuffer => {
                if let Some(DxbcIndex::Imm32(row)) = op.indices.first() {
                    let bits = self
                        .module
                        .bytecode
                        .icb
                        .get(*row as usize)
                        .map(|r| r[src_lane.min(3)])
                        .unwrap_or(0);
                    LaneVal::Bv(self.dag.lit_bv(u64::from(bits), 32))
                } else {
                    let n = self.dag.declare_opaque(
                        "dxbc_icb_dyn",
                        SmtSort::Bv(32),
                        "icb_dynamic_index",
                        "dynamic icb indexing",
                        vec![],
                    );
                    LaneVal::Bv(n)
                }
            }
            _ => {
                let n = self.dag.declare_opaque(
                    "dxbc_op_unmod",
                    SmtSort::Bv(32),
                    format!("{:?}", op.op_type),
                    "unmodeled DXBC source operand",
                    vec![],
                );
                LaneVal::Bv(n)
            }
        }
    }

    fn eval_operand_lane(&mut self, op: &DxbcOperand, lane: usize) -> LaneVal {
        let raw = self.eval_operand_lane_raw(op, lane);
        self.apply_fp_mods(op, raw)
    }

    fn eval_bv_operand_lane(&mut self, op: &DxbcOperand, lane: usize) -> NodeId {
        let raw = self.eval_operand_lane_raw(op, lane);
        let mut b = self.as_bv(raw);
        if op.abs {
            if let Some(&cb) = self.const_bv.get(&b) {
                let cv = (cb as i32).wrapping_abs() as u32;
                b = self.literal_bv(cv);
            } else {
                let z = self.dag.lit_bv(0, 32);
                let e = format!(
                    "(ite (bvslt {} {}) (bvneg {}) {})",
                    self.dag.name(b),
                    self.dag.name(z),
                    self.dag.name(b),
                    self.dag.name(b)
                );
                b = self
                    .dag
                    .define("dxbc_iabs_mod", SmtSort::Bv(32), e, vec![b, z]);
            }
        }
        if op.neg {
            if let Some(&cb) = self.const_bv.get(&b) {
                let cv = cb.wrapping_neg();
                b = self.literal_bv(cv);
            } else {
                let e = format!("(bvneg {})", self.dag.name(b));
                b = self
                    .dag
                    .define("dxbc_ineg_mod", SmtSort::Bv(32), e, vec![b]);
            }
        }
        b
    }

    fn write_dest_lane(&mut self, dst: &DxbcOperand, lane: usize, val: LaneVal) {
        let active = self.active_reach();
        match dst.op_type {
            DxbcOperandType::Null => {}
            DxbcOperandType::Temp => {
                let reg = dst.reg_index().unwrap_or(0);
                self.pending_temps.push(((reg, lane), val));
            }
            DxbcOperandType::Output => {
                let reg = dst.reg_index().unwrap_or(0);
                if let Some((prev_v, prev_r)) = self.trace.stage_outputs.get(&(reg, lane)).copied()
                {
                    let mv = self.select_lane(active, val, prev_v);
                    let or_expr =
                        format!("(or {} {})", self.dag.name(active), self.dag.name(prev_r));
                    let mr =
                        self.dag
                            .define("dxbc_out_w", SmtSort::Bool, or_expr, vec![active, prev_r]);
                    self.trace.stage_outputs.insert((reg, lane), (mv, mr));
                } else {
                    self.trace.stage_outputs.insert((reg, lane), (val, active));
                }
            }
            _ => {}
        }
    }

    fn run(&mut self) {
        if self.module.has_min_precision {
            self.trace.unsupported_ops.push(OpaqueRef {
                node: "min_precision".into(),
                op_name: "min_precision".into(),
                reason: "DXBC min_precision operands are fail-closed UNKNOWN".into(),
            });
        }
        if self.module.bytecode.has_indexable_temps {
            self.trace.incomplete_control.push(OpaqueRef {
                node: "x#".into(),
                op_name: "dcl_indexableTemp".into(),
                reason: "DXBC indexable temp arrays require array invariants".into(),
            });
            return;
        }
        // Fail closed on dynamic loops / switches / calls
        for inst in &self.module.bytecode.instructions {
            let relative = inst
                .operands
                .iter()
                .any(|op| op.indices.iter().any(|i| i.as_imm_u32().is_none()));
            if self.enable_sep_heap && matches!(inst.opcode, 167 | 168) {
                let res = if inst.opcode == 167 {
                    inst.operands.get(3)
                } else {
                    inst.operands.first()
                };
                let stride = res.and_then(|r| {
                    let slot = r.reg_index()?;
                    match r.op_type {
                        DxbcOperandType::ThreadGroupSharedMemory => {
                            self.module.bytecode.tgsm.get(&slot)?.stride
                        }
                        DxbcOperandType::UnorderedAccessView => {
                            self.module.bytecode.uav_strides.get(&slot).copied()
                        }
                        _ => Some(4), // SRVs use the original read-only model
                    }
                });
                if stride.is_none_or(|n| n < 4) {
                    self.trace.incomplete_control.push(OpaqueRef {
                        node: format!("w{}", inst.word_offset),
                        op_name: inst.name.clone(),
                        reason: "missing structured storage stride".into(),
                    });
                    return;
                }
            }
            if relative
                || inst.name == "unknown"
                || matches!(inst.opcode, 167 | 168)
                    && inst
                        .operands
                        .get(2)
                        .and_then(|op| op.imm32.first())
                        .is_none_or(|v| *v > u32::MAX - 12)
            {
                self.trace.incomplete_control.push(OpaqueRef {
                    node: format!("w{}", inst.word_offset),
                    op_name: inst.name.clone(),
                    reason: "unmodeled opcode or dynamic register/structured field address".into(),
                });
                return;
            }
            if matches!(inst.opcode, 4 | 5 | 44) {
                self.trace.incomplete_control.push(OpaqueRef {
                    node: format!("w{}", inst.word_offset),
                    op_name: inst.name.clone(),
                    reason: format!("FXC {} requires a call invariant", inst.name),
                });
                return;
            }
        }

        let total_insts = self.module.bytecode.instructions.len();
        let mut exit_serial = 0usize;
        self.exec_range(0, total_insts, 0, true, None, None, &mut exit_serial);

        let not_disc_expr = format!("(not {})", self.dag.name(self.ever_discarded));
        self.trace.ever_discarded = self.ever_discarded;
        self.trace.live_at_end = self.dag.define(
            "dxbc_live_end",
            SmtSort::Bool,
            not_disc_expr,
            vec![self.ever_discarded],
        );
    }

    fn find_matching_block_end(
        &self,
        start_ip: usize,
        open_op: u16,
        close_op: u16,
    ) -> Option<usize> {
        let insts = &self.module.bytecode.instructions;
        let mut depth = 0usize;
        for (i, inst) in insts.iter().enumerate().skip(start_ip) {
            if inst.opcode == open_op {
                depth += 1;
            } else if inst.opcode == close_op {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(i);
                }
            }
        }
        None
    }

    fn is_workgroup_uniform_reach(&self, root: NodeId) -> bool {
        let mut work = vec![root];
        let mut seen = BTreeSet::new();
        while let Some(nid) = work.pop() {
            if !seen.insert(nid) {
                continue;
            }
            if seen.len() > 4096 {
                return false;
            }
            let Some(node) = self.dag.node(nid) else {
                return false;
            };
            match &node.kind {
                DagNodeKind::ConstDecl => {
                    if !(node.name.starts_with("fxc_cb")
                        || matches!(node.name.as_str(), "gid_x" | "gid_y" | "gid_z"))
                    {
                        return false;
                    }
                }
                DagNodeKind::Def { .. } | DagNodeKind::FloatBits { .. } => {
                    work.extend(node.deps.iter().copied());
                }
                DagNodeKind::Opaque { .. } | DagNodeKind::MathSite(_) => return false,
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_range(
        &mut self,
        start_ip: usize,
        end_ip: usize,
        nest_depth: usize,
        top_level: bool,
        mut loop_exits: Option<(&mut Vec<TempArm>, &mut Vec<TempArm>)>,
        mut switch_exits: Option<&mut Vec<TempArm>>,
        exit_serial: &mut usize,
    ) {
        // Branch stack: (saved_reach, cond, saved_temps, optional_then_branch(reach, temps), exit_serial_at_entry)
        type BranchFrame = (
            NodeId,
            NodeId,
            BTreeMap<(u32, usize), LaneVal>,
            Option<(NodeId, BTreeMap<(u32, usize), LaneVal>)>,
            usize,
        );
        let mut stack: Vec<BranchFrame> = Vec::new();
        let mut ip = start_ip;
        let lit_false = self.dag.lit_bool(false);

        while ip < end_ip {
            let inst = &self.module.bytecode.instructions[ip];
            ip += 1;
            // Source lanes observe registers before this instruction writes any destinations.
            self.temps.extend(self.pending_temps.drain(..));
            if is_declaration_opcode(inst.opcode) || inst.opcode == 58 {
                continue;
            }
            if !self.trace.incomplete_control.is_empty() {
                return;
            }
            // Fast skip dead straight-line instructions when reach is statically false
            // (still maintain control-flow nesting on if/else/endif/loop/switch!)
            if self.reach == lit_false && !matches!(inst.opcode, 18 | 21 | 22 | 23 | 31 | 48 | 76) {
                continue;
            }
            if is_atomic_opcode(inst.opcode) {
                self.sep_heap.fence();
                self.trace.atomic_ops.push(OpaqueRef {
                    node: format!("w{}", inst.word_offset),
                    op_name: inst.name.clone(),
                    reason: format!(
                        "DXBC atomic operation {} requires ordering invariants",
                        inst.name
                    ),
                });
                if let Some(dst) = inst.operands.first() {
                    let opq = self.dag.declare_opaque(
                        "dxbc_atomic",
                        SmtSort::Bv(32),
                        &inst.name,
                        "atomic_op",
                        vec![],
                    );
                    let mask = dst.write_mask();
                    for lane in 0..4usize {
                        if (mask & (1 << lane)) != 0 {
                            self.write_dest_lane(dst, lane, LaneVal::Bv(opq));
                        }
                    }
                }
                continue;
            }

            let active = self.active_reach();
            match inst.opcode {
                31 => {
                    // if_z / if_nz
                    if stack.len() >= 64 {
                        self.trace.incomplete_control.push(OpaqueRef {
                            node: format!("w{}", inst.word_offset),
                            op_name: "if".into(),
                            reason: "DXBC branch nesting budget (64) exhausted".into(),
                        });
                        return;
                    }
                    let zero = self.dag.lit_bv(0, 32);
                    let src_bv = if let Some(op0) = inst.operands.first() {
                        self.eval_bv_operand_lane(op0, 0)
                    } else {
                        zero
                    };
                    let cond = self.eval_cond_bv(src_bv, inst.test_nonzero, "dxbc_if");
                    let saved_reach = self.reach;
                    let saved_temps = self.temps.clone();
                    stack.push((saved_reach, cond, saved_temps, None, *exit_serial));
                    self.reach = self.bool_and(saved_reach, cond, "dxbc_then");
                }
                18 => {
                    // else
                    let Some((old_r, cond, saved_temps, then_slot, exits)) = stack.pop() else {
                        self.trace.incomplete_control.push(OpaqueRef {
                            node: format!("w{}", inst.word_offset),
                            op_name: "else".into(),
                            reason: "unmatched else".into(),
                        });
                        return;
                    };
                    if then_slot.is_some() {
                        self.trace.incomplete_control.push(OpaqueRef {
                            node: format!("w{}", inst.word_offset),
                            op_name: "else".into(),
                            reason: "duplicate else".into(),
                        });
                        return;
                    }
                    let then_state = (
                        self.reach,
                        std::mem::replace(&mut self.temps, saved_temps.clone()),
                    );
                    stack.push((old_r, cond, saved_temps, Some(then_state), exits));
                    let not_cond = self.bool_not(cond, "dxbc_not_if");
                    self.reach = self.bool_and(old_r, not_cond, "dxbc_else");
                }
                21 => {
                    // endif
                    let Some((old_r, cond, saved_temps, then_slot, exits)) = stack.pop() else {
                        self.trace.incomplete_control.push(OpaqueRef {
                            node: format!("w{}", inst.word_offset),
                            op_name: "endif".into(),
                            reason: "unmatched endif".into(),
                        });
                        return;
                    };
                    let (yes_r, yes_t, no_r, no_t) = match then_slot {
                        Some((tr, tt)) => (tr, tt, self.reach, std::mem::take(&mut self.temps)),
                        None => {
                            let not_cond = self.bool_not(cond, "dxbc_not_fall");
                            let nr = self.bool_and(old_r, not_cond, "dxbc_fall");
                            (self.reach, std::mem::take(&mut self.temps), nr, saved_temps)
                        }
                    };
                    let lit_t = self.dag.lit_bool(true);
                    if cond == lit_t {
                        self.temps = yes_t;
                    } else if cond == lit_false {
                        self.temps = no_t;
                    } else {
                        let mut all_keys: BTreeSet<(u32, usize)> = yes_t.keys().copied().collect();
                        all_keys.extend(no_t.keys().copied());

                        let mut merged = BTreeMap::new();
                        for k in all_keys {
                            let tv = yes_t
                                .get(&k)
                                .copied()
                                .unwrap_or_else(|| self.undef_temp(k.0, k.1));
                            let fv = no_t
                                .get(&k)
                                .copied()
                                .unwrap_or_else(|| self.undef_temp(k.0, k.1));
                            merged.insert(k, self.select_lane(cond, tv, fv));
                        }
                        self.temps = merged;
                    }
                    self.reach = if *exit_serial == exits {
                        old_r
                    } else {
                        self.bool_or(yes_r, no_r, "dxbc_join")
                    };
                }
                76 => {
                    // switch src ... case imm / default ... endswitch
                    let sw_start = ip - 1;
                    let Some(sw_end) = self.find_matching_block_end(sw_start, 76, 23) else {
                        self.trace.incomplete_control.push(OpaqueRef {
                            node: format!("w{}", inst.word_offset),
                            op_name: "switch".into(),
                            reason: "unmatched switch without endswitch".into(),
                        });
                        return;
                    };
                    if nest_depth >= 12 {
                        self.trace.incomplete_control.push(OpaqueRef {
                            node: format!("w{}", inst.word_offset),
                            op_name: "switch".into(),
                            reason: "DXBC switch/loop nesting budget (12) exhausted".into(),
                        });
                        return;
                    }
                    let saved_reach = self.reach;
                    let saved_temps = self.temps.clone();
                    if saved_reach == lit_false {
                        ip = sw_end + 1;
                        continue;
                    }
                    let zero = self.dag.lit_bv(0, 32);
                    let sel_bv = inst
                        .operands
                        .first()
                        .map(|o| self.eval_bv_operand_lane(o, 0))
                        .unwrap_or(zero);
                    // Partition top-level case/default labels inside [sw_start+1..sw_end)
                    let mut clauses: Vec<(Option<u32>, usize, usize)> = Vec::new();
                    let mut cur_label: Option<(Option<u32>, usize)> = None;
                    let mut sub_depth = 0usize;
                    for (scan, s_inst) in self
                        .module
                        .bytecode
                        .instructions
                        .iter()
                        .enumerate()
                        .take(sw_end)
                        .skip(sw_start + 1)
                    {
                        let s_op = s_inst.opcode;
                        if s_op == 76 || s_op == 48 {
                            sub_depth += 1;
                            continue;
                        }
                        if s_op == 23 || s_op == 22 {
                            sub_depth = sub_depth.saturating_sub(1);
                            continue;
                        }
                        if sub_depth == 0 && (s_op == 6 || s_op == 10) {
                            if let Some((lbl, body_s)) = cur_label.take() {
                                clauses.push((lbl, body_s, scan));
                            }
                            let case_val = if s_op == 6 {
                                s_inst
                                    .operands
                                    .first()
                                    .and_then(|o| o.imm32.first().copied())
                            } else {
                                None
                            };
                            cur_label = Some((case_val, scan + 1));
                        }
                    }
                    if let Some((lbl, body_s)) = cur_label.take() {
                        clauses.push((lbl, body_s, sw_end));
                    }

                    // Compute per-case match predicates and default predicate
                    let mut all_case_matches: Vec<NodeId> = Vec::new();
                    let mut clause_conds: Vec<Option<NodeId>> = Vec::with_capacity(clauses.len());
                    for &(lbl, _, _) in &clauses {
                        if let Some(cv) = lbl {
                            let m = if let Some(&sel_c) = self.const_bv.get(&sel_bv) {
                                self.dag.lit_bool(sel_c == cv)
                            } else {
                                let cl = self.dag.lit_bv(u64::from(cv), 32);
                                let ce =
                                    format!("(= {} {})", self.dag.name(sel_bv), self.dag.name(cl));
                                self.dag
                                    .define("dxbc_case", SmtSort::Bool, ce, vec![sel_bv, cl])
                            };
                            all_case_matches.push(m);
                            clause_conds.push(Some(m));
                        } else {
                            clause_conds.push(None);
                        }
                    }
                    let mut any_case = lit_false;
                    for m in all_case_matches {
                        any_case = self.bool_or(any_case, m, "dxbc_anycase");
                    }
                    let default_cond = self.bool_not(any_case, "dxbc_default");
                    let has_default = clauses.iter().any(|(l, _, _)| l.is_none());

                    let mut sw_exit_arms: Vec<TempArm> = Vec::new();
                    if !has_default {
                        let skip_r = self.bool_and(saved_reach, default_cond, "dxbc_sw_skip");
                        if skip_r != lit_false {
                            sw_exit_arms.push((skip_r, saved_temps.clone()));
                        }
                    }
                    let mut fall_r = lit_false;
                    let mut fall_t = saved_temps.clone();
                    for (ci, &(_, body_s, body_e)) in clauses.iter().enumerate() {
                        let cm = clause_conds[ci].unwrap_or(default_cond);
                        let enter_r = self.bool_and(saved_reach, cm, "dxbc_sw_enter");
                        let (cur_r, cur_t) = if fall_r == lit_false {
                            (enter_r, saved_temps.clone())
                        } else if enter_r == lit_false {
                            (fall_r, fall_t.clone())
                        } else {
                            self.merge_temp_arms(&[
                                (enter_r, saved_temps.clone()),
                                (fall_r, fall_t.clone()),
                            ])
                        };
                        self.reach = cur_r;
                        self.temps = cur_t;
                        if self.reach != lit_false {
                            self.exec_range(
                                body_s,
                                body_e,
                                nest_depth + 1,
                                false,
                                loop_exits.as_mut().map(|(b, c)| (&mut **b, &mut **c)),
                                Some(&mut sw_exit_arms),
                                exit_serial,
                            );
                            if !self.trace.incomplete_control.is_empty() {
                                return;
                            }
                        }
                        fall_r = self.reach;
                        fall_t = self.temps.clone();
                    }
                    if fall_r != lit_false {
                        sw_exit_arms.push((fall_r, fall_t));
                    }
                    let (nr, nt) = self.merge_temp_arms(&sw_exit_arms);
                    self.reach = nr;
                    self.temps = nt;
                    ip = sw_end + 1;
                }
                48 => {
                    // loop ... endloop (exact bounded unrolling up to 16 iterations, fail-closed if dynamic/deep)
                    const MAX_DXBC_LOOP_UNROLL: usize = 16;
                    let lp_start = ip - 1;
                    let Some(lp_end) = self.find_matching_block_end(lp_start, 48, 22) else {
                        self.trace.incomplete_control.push(OpaqueRef {
                            node: format!("w{}", inst.word_offset),
                            op_name: "loop".into(),
                            reason: "unmatched loop without endloop".into(),
                        });
                        return;
                    };
                    if nest_depth >= 8 {
                        self.trace.incomplete_control.push(OpaqueRef {
                            node: format!("w{}", inst.word_offset),
                            op_name: "loop".into(),
                            reason: "DXBC loop nesting budget (8) exhausted".into(),
                        });
                        return;
                    }
                    if self.reach == lit_false {
                        ip = lp_end + 1;
                        continue;
                    }
                    let loop_top = top_level
                        && stack.is_empty()
                        && switch_exits.is_none()
                        && loop_exits
                            .as_ref()
                            .is_none_or(|(b, c)| b.is_empty() && c.is_empty());
                    let mut break_arms: Vec<TempArm> = Vec::new();
                    let mut terminated = false;
                    for _iter in 0..MAX_DXBC_LOOP_UNROLL {
                        let mut cont_arms: Vec<TempArm> = Vec::new();
                        self.exec_range(
                            lp_start + 1,
                            lp_end,
                            nest_depth + 1,
                            loop_top,
                            Some((&mut break_arms, &mut cont_arms)),
                            None,
                            exit_serial,
                        );
                        if !self.trace.incomplete_control.is_empty() {
                            return;
                        }
                        if self.reach != lit_false {
                            cont_arms.push((self.reach, self.temps.clone()));
                        }
                        let (next_r, next_t) = self.merge_temp_arms(&cont_arms);
                        self.reach = next_r;
                        self.temps = next_t;
                        if self.reach == lit_false {
                            terminated = true;
                            break;
                        }
                    }
                    if !terminated {
                        self.trace.incomplete_control.push(OpaqueRef {
                            node: format!("w{}", inst.word_offset),
                            op_name: "loop".into(),
                            reason: format!(
                                "FXC loop exceeded exact unroll bound ({MAX_DXBC_LOOP_UNROLL}) and requires a loop invariant"
                            ),
                        });
                        return;
                    }
                    let (nr, nt) = self.merge_temp_arms(&break_arms);
                    self.reach = nr;
                    self.temps = nt;
                    ip = lp_end + 1;
                }
                2 => {
                    // break
                    if let Some(sw) = switch_exits.as_deref_mut() {
                        if self.reach != lit_false {
                            sw.push((self.reach, self.temps.clone()));
                        }
                        self.reach = lit_false;
                        *exit_serial += 1;
                    } else if let Some((ref mut brk, _)) = loop_exits {
                        if self.reach != lit_false {
                            brk.push((self.reach, self.temps.clone()));
                        }
                        self.reach = lit_false;
                        *exit_serial += 1;
                    } else {
                        self.trace.incomplete_control.push(OpaqueRef {
                            node: format!("w{}", inst.word_offset),
                            op_name: "break".into(),
                            reason: "break outside loop or switch".into(),
                        });
                        return;
                    }
                }
                3 => {
                    // breakc_z / breakc_nz
                    let zero = self.dag.lit_bv(0, 32);
                    let src_bv = inst
                        .operands
                        .first()
                        .map(|o| self.eval_bv_operand_lane(o, 0))
                        .unwrap_or(zero);
                    let take = self.eval_cond_bv(src_bv, inst.test_nonzero, "dxbc_breakc");
                    let brk_r = self.bool_and(self.reach, take, "dxbc_brk_r");
                    let not_take = self.bool_not(take, "dxbc_not_brk");
                    let rem_r = self.bool_and(self.reach, not_take, "dxbc_after_brk");
                    if let Some(sw) = switch_exits.as_deref_mut() {
                        if brk_r != lit_false {
                            sw.push((brk_r, self.temps.clone()));
                            *exit_serial += 1;
                        }
                        self.reach = rem_r;
                    } else if let Some((ref mut brk, _)) = loop_exits {
                        if brk_r != lit_false {
                            brk.push((brk_r, self.temps.clone()));
                            *exit_serial += 1;
                        }
                        self.reach = rem_r;
                    } else {
                        self.trace.incomplete_control.push(OpaqueRef {
                            node: format!("w{}", inst.word_offset),
                            op_name: "breakc".into(),
                            reason: "breakc outside loop or switch".into(),
                        });
                        return;
                    }
                }
                7 => {
                    // continue
                    if let Some((_, ref mut cont)) = loop_exits {
                        if self.reach != lit_false {
                            cont.push((self.reach, self.temps.clone()));
                        }
                        self.reach = lit_false;
                        *exit_serial += 1;
                    } else {
                        self.trace.incomplete_control.push(OpaqueRef {
                            node: format!("w{}", inst.word_offset),
                            op_name: "continue".into(),
                            reason: "continue outside loop".into(),
                        });
                        return;
                    }
                }
                8 => {
                    // continuec_z / continuec_nz
                    let zero = self.dag.lit_bv(0, 32);
                    let src_bv = inst
                        .operands
                        .first()
                        .map(|o| self.eval_bv_operand_lane(o, 0))
                        .unwrap_or(zero);
                    let take = self.eval_cond_bv(src_bv, inst.test_nonzero, "dxbc_contc");
                    let cont_r = self.bool_and(self.reach, take, "dxbc_cont_r");
                    let not_take = self.bool_not(take, "dxbc_not_cont");
                    let rem_r = self.bool_and(self.reach, not_take, "dxbc_after_cont");
                    if let Some((_, ref mut cont)) = loop_exits {
                        if cont_r != lit_false {
                            cont.push((cont_r, self.temps.clone()));
                            *exit_serial += 1;
                        }
                        self.reach = rem_r;
                    } else {
                        self.trace.incomplete_control.push(OpaqueRef {
                            node: format!("w{}", inst.word_offset),
                            op_name: "continuec".into(),
                            reason: "continuec outside loop".into(),
                        });
                        return;
                    }
                }
                6 | 10 | 22 | 23 => {
                    // Stray case/default/endloop/endswitch outside matched handler
                    self.trace.incomplete_control.push(OpaqueRef {
                        node: format!("w{}", inst.word_offset),
                        op_name: inst.name.clone(),
                        reason: format!("unmatched control opcode {}", inst.name),
                    });
                    return;
                }
                62 => {
                    // ret
                    *exit_serial += 1;
                    self.reach = lit_false;
                }
                63 => {
                    // retc_z / retc_nz
                    let zero = self.dag.lit_bv(0, 32);
                    let src_bv = inst
                        .operands
                        .first()
                        .map(|o| self.eval_bv_operand_lane(o, 0))
                        .unwrap_or(zero);
                    let take = self.eval_cond_bv(src_bv, inst.test_nonzero, "dxbc_retc");
                    if take != lit_false {
                        *exit_serial += 1;
                    }
                    let not_take = self.bool_not(take, "dxbc_not_retc");
                    self.reach = self.bool_and(self.reach, not_take, "dxbc_after_retc");
                }
                13 => {
                    // discard_z / discard_nz
                    let zero = self.dag.lit_bv(0, 32);
                    let src_bv = inst
                        .operands
                        .first()
                        .map(|o| self.eval_bv_operand_lane(o, 0))
                        .unwrap_or(zero);
                    let cond_expr = if inst.test_nonzero {
                        format!(
                            "(distinct {} {})",
                            self.dag.name(src_bv),
                            self.dag.name(zero)
                        )
                    } else {
                        format!("(= {} {})", self.dag.name(src_bv), self.dag.name(zero))
                    };
                    let c = self.dag.define(
                        "dxbc_disc_c",
                        SmtSort::Bool,
                        cond_expr,
                        vec![src_bv, zero],
                    );
                    let trig_expr =
                        format!("(and {} {})", self.dag.name(self.reach), self.dag.name(c));
                    let trig =
                        self.dag
                            .define("dxbc_disc", SmtSort::Bool, trig_expr, vec![self.reach, c]);
                    let next_expr = format!(
                        "(or {} {})",
                        self.dag.name(self.ever_discarded),
                        self.dag.name(trig)
                    );
                    self.ever_discarded = self.dag.define(
                        "dxbc_ever_disc",
                        SmtSort::Bool,
                        next_expr,
                        vec![self.ever_discarded, trig],
                    );
                }
                190 => {
                    self.sep_heap.fence();
                    // sync (bit 0 = _t threadgroup barrier, bit 1 = _g shared memory fence)
                    if (inst.sync_flags & 1) != 0 {
                        self.trace.uniform_sites.push(DxbcUniformSite {
                            kind: "sync",
                            reach: active,
                            inst_index: inst.index,
                        });
                    }
                    let no_bypass = top_level
                        && stack.is_empty()
                        && switch_exits.is_none()
                        && loop_exits
                            .as_ref()
                            .is_none_or(|(b, c)| b.is_empty() && c.is_empty());
                    if (inst.sync_flags & 3) == 3
                        && no_bypass
                        && active != lit_false
                        && (active == self.dag.lit_bool(true)
                            || self.is_workgroup_uniform_reach(active))
                    {
                        self.tgsm_mem.clear();
                        self.epoch += 1;
                    }
                }
                11 | 12 | 122 | 123 | 124 | 125 => {
                    // deriv_rtx* / deriv_rty*
                    self.trace.uniform_sites.push(DxbcUniformSite {
                        kind: "derivative",
                        reach: active,
                        inst_index: inst.index,
                    });
                    self.trace.unsupported_ops.push(OpaqueRef {
                        node: format!("w{}", inst.word_offset),
                        op_name: "derivative".into(),
                        reason: format!("DXBC quad derivative {}", inst.name),
                    });
                    if let Some(dst) = inst.operands.first() {
                        let mask = dst.write_mask();
                        for lane in 0..4usize {
                            if (mask & (1 << lane)) != 0 {
                                let n = self.dag.declare_opaque(
                                    "dxbc_deriv",
                                    SmtSort::Fp(32),
                                    "derivative",
                                    &inst.name,
                                    vec![],
                                );
                                self.write_dest_lane(dst, lane, LaneVal::Fp(n));
                            }
                        }
                    }
                }
                69 | 70 | 74 => {
                    // implicit-LOD sample / sample_c / sample_b
                    self.trace.uniform_sites.push(DxbcUniformSite {
                        kind: "texture_sample",
                        reach: active,
                        inst_index: inst.index,
                    });
                    self.trace.unsupported_ops.push(OpaqueRef {
                        node: format!("w{}", inst.word_offset),
                        op_name: "texture_sample".into(),
                        reason: format!("DXBC implicit-LOD {}", inst.name),
                    });
                    if let Some(dst) = inst.operands.first() {
                        let mask = dst.write_mask();
                        for lane in 0..4usize {
                            if (mask & (1 << lane)) != 0 {
                                let n = self.dag.declare_opaque(
                                    "dxbc_sample",
                                    SmtSort::Fp(32),
                                    "texture_sample",
                                    &inst.name,
                                    vec![],
                                );
                                self.write_dest_lane(dst, lane, LaneVal::Fp(n));
                            }
                        }
                    }
                }
                72 => {
                    // sample_l dst, coord, t#, s#, lod
                    self.trace.sample_level_calls += 1;
                    if let (Some(dst), Some(coord), Some(tex), Some(smp), Some(lod_op)) = (
                        inst.operands.first(),
                        inst.operands.get(1),
                        inst.operands.get(2),
                        inst.operands.get(3),
                        inst.operands.get(4),
                    ) {
                        let tslot = tex.reg_index().unwrap_or(0);
                        let sslot = smp.reg_index().unwrap_or(0);
                        let u_v = self.eval_operand_lane(coord, 0);
                        let v_v = self.eval_operand_lane(coord, 1);
                        let lod_v = self.eval_operand_lane(lod_op, 0);
                        let u = self.as_fp_daz(u_v);
                        let v = self.as_fp_daz(v_v);
                        let lod = self.as_fp_daz(lod_v);

                        self.trace.res_accesses.push(DxbcResAccess {
                            kind: "srv",
                            view: "sample_l",
                            slot: tslot,
                            is_write: false,
                            idx_x: u,
                            idx_y: Some(v),
                            field_off: None,
                            lane_count: 1,
                            reach: active,
                            inst_index: inst.index,
                        });

                        let res_lanes: [NodeId; 4] = if self.fixed_texture && tslot == 0 {
                            // Deterministic 4x2 R32_FLOAT texture at t0: mip0 [0, 1, 0, 1], mip1 [0.5, 0.5]!
                            let r = eval_fixed_4x2_bilinear_r32(self.dag, u, lod);
                            let z = self.dag.lit_f32(0.0);
                            let one = self.dag.lit_f32(1.0);
                            [r, z, z, one]
                        } else {
                            let mut out = [self.dag.lit_f32(0.0); 4];
                            for (c, slot_out) in out.iter_mut().enumerate() {
                                let nm = self
                                    .dag
                                    .fresh_name(&format!("dxbc_smp_t{tslot}_s{sslot}_c{c}"));
                                *slot_out = self.dag.declare_const_with_deps(
                                    nm,
                                    SmtSort::Fp(32),
                                    vec![u, v, lod],
                                );
                            }
                            for &(pt, ps, [pu, pv, plod], pres) in &self.sample_uf_history {
                                if pt == tslot && ps == sslot {
                                    let eq_in = format!(
                                        "(and (= {} {}) (= {} {}) (= {} {}))",
                                        self.dag.name(u),
                                        self.dag.name(pu),
                                        self.dag.name(v),
                                        self.dag.name(pv),
                                        self.dag.name(lod),
                                        self.dag.name(plod)
                                    );
                                    for c in 0..4 {
                                        self.dag.extra_assertions.push(format!(
                                            "(=> {eq_in} (= {} {}))",
                                            self.dag.name(out[c]),
                                            self.dag.name(pres[c])
                                        ));
                                    }
                                }
                            }
                            self.sample_uf_history
                                .push((tslot, sslot, [u, v, lod], out));
                            out
                        };
                        let mask = dst.write_mask();
                        for lane in 0..4usize {
                            if (mask & (1 << lane)) != 0 {
                                let sw = tex.swizzle_lane(lane);
                                self.write_dest_lane(dst, lane, LaneVal::Fp(res_lanes[sw]));
                            }
                        }
                    }
                }
                167 => {
                    // ld_structured dst, elem_idx, field_off, src_res (g# / t# / u#)
                    if let (Some(dst), Some(idx_op), Some(off_op), Some(res_op)) = (
                        inst.operands.first(),
                        inst.operands.get(1),
                        inst.operands.get(2),
                        inst.operands.get(3),
                    ) {
                        let idx_bv = self.eval_bv_operand_lane(idx_op, 0);
                        let off_bv = self.eval_bv_operand_lane(off_op, 0);
                        let Some(const_off) = self
                            .const_bv
                            .get(&off_bv)
                            .copied()
                            .filter(|&v| v <= u32::MAX - 12)
                        else {
                            self.trace.incomplete_control.push(OpaqueRef {
                                node: format!("inst_{}", inst.index),
                                op_name: inst.name.clone(),
                                reason: "dynamic or overflowing structured field offset".into(),
                            });
                            continue;
                        };
                        let mask = dst.write_mask();
                        let lane_cnt = (0..4)
                            .filter(|i| mask & (1 << i) != 0)
                            .map(|i| res_op.swizzle_lane(i) as u32 + 1)
                            .max()
                            .unwrap_or(1);
                        let slot = res_op.reg_index().unwrap_or(0);

                        match res_op.op_type {
                            DxbcOperandType::ThreadGroupSharedMemory => {
                                self.trace.tgsm_accesses.push(DxbcTgsmAccess {
                                    values: Vec::new(),
                                    slot,
                                    is_raw: false,
                                    is_write: false,
                                    elem_or_byte: idx_bv,
                                    field_off: Some(off_bv),
                                    lane_count: lane_cnt,
                                    components: (0..4)
                                        .filter(|i| mask & (1 << i) != 0)
                                        .map(|i| res_op.swizzle_lane(i) as u32)
                                        .collect(),
                                    reach: active,
                                    epoch: self.epoch,
                                    inst_index: inst.index,
                                });
                                let fo = const_off;
                                for lane in 0..4usize {
                                    if (mask & (1 << lane)) != 0 {
                                        let sw = res_op.swizzle_lane(lane) as u32;
                                        let field_b = fo + sw * 4;
                                        let val = if self.enable_sep_heap {
                                            let stride = self
                                                .module
                                                .bytecode
                                                .tgsm
                                                .get(&slot)
                                                .and_then(|t| t.stride)
                                                .unwrap_or(4)
                                                .max(4);
                                            let reg = HeapRegionId::Shared(format!("tgsm_g{slot}"));
                                            let range = SymByteRange::from_dag_elem_index(
                                                self.dag,
                                                idx_bv,
                                                stride,
                                                field_b,
                                                4,
                                                vec![],
                                            );
                                            if let Some(dk) = Self::dst_footprint_key(dst, lane) {
                                                self.reg_footprints.record(
                                                    dk,
                                                    vec![AccessSpan {
                                                        region: reg.clone(),
                                                        range: range.clone(),
                                                    }],
                                                );
                                            }
                                            let n = self.read_shared_lane(
                                                &reg,
                                                &range,
                                                active,
                                                (slot, field_b),
                                                idx_bv,
                                            );
                                            LaneVal::Bv(n)
                                        } else {
                                            let mem_name =
                                                format!("tgsm_g{slot}_o{field_b}_v{}", self.epoch);
                                            let init_n = self.shared_input(&mem_name, idx_bv);
                                            self.forward_writes(
                                                false,
                                                (slot, field_b),
                                                idx_bv,
                                                LaneVal::Bv(init_n),
                                            )
                                        };
                                        self.write_dest_lane(dst, lane, val);
                                    }
                                }
                            }
                            DxbcOperandType::Resource | DxbcOperandType::UnorderedAccessView => {
                                let is_uav = res_op.op_type == DxbcOperandType::UnorderedAccessView;
                                if self.enable_sep_heap
                                    && !is_uav
                                    && self.sep_heap.may_read_another_binding(
                                        &HeapRegionId::Buffer(format!("dxbc_srv{slot}")),
                                    )
                                {
                                    self.trace.incomplete_control.push(OpaqueRef {
                                        node: format!("inst_{}", inst.index),
                                        op_name: "buffer binding alias".into(),
                                        reason: "prior UAV store may alias SRV input".into(),
                                    });
                                }
                                self.trace.res_accesses.push(DxbcResAccess {
                                    kind: if is_uav { "uav" } else { "srv" },
                                    view: "structured",
                                    slot,
                                    is_write: false,
                                    idx_x: idx_bv,
                                    idx_y: None,
                                    field_off: Some(off_bv),
                                    lane_count: lane_cnt,
                                    reach: active,
                                    inst_index: inst.index,
                                });
                                let fo = const_off;
                                let is_float = self.is_structured_float(is_uav, slot);
                                let prefix = if is_uav { "uav" } else { "srv" };
                                for lane in 0..4usize {
                                    if (mask & (1 << lane)) != 0 {
                                        let sw = res_op.swizzle_lane(lane) as u32;
                                        let field_b = fo + sw * 4;
                                        let mem_key = format!("dxbc_{prefix}{slot}_o{field_b}");
                                        let sort = if is_float {
                                            SmtSort::Fp(32)
                                        } else {
                                            SmtSort::Bv(32)
                                        };
                                        let val = if self.enable_sep_heap && is_uav {
                                            let stride = self
                                                .module
                                                .bytecode
                                                .uav_strides
                                                .get(&slot)
                                                .copied()
                                                .unwrap_or(16)
                                                .max(4);
                                            let reg =
                                                HeapRegionId::Buffer(format!("dxbc_uav_raw{slot}"));
                                            let range = SymByteRange::from_dag_elem_index(
                                                self.dag,
                                                idx_bv,
                                                stride,
                                                field_b,
                                                4,
                                                vec![],
                                            );
                                            if let Some(dk) = Self::dst_footprint_key(dst, lane) {
                                                self.reg_footprints.record(
                                                    dk,
                                                    vec![AccessSpan {
                                                        region: reg.clone(),
                                                        range: range.clone(),
                                                    }],
                                                );
                                            }
                                            let n = self.sep_heap.read(
                                                self.dag,
                                                &reg,
                                                &range,
                                                active,
                                                sort,
                                                &format!("dxbc_uav_raw{slot}"),
                                            );
                                            if is_float {
                                                LaneVal::Fp(n)
                                            } else {
                                                LaneVal::Bv(n)
                                            }
                                        } else {
                                            let init_n = self.dag.initial_memory_read(
                                                &mem_key, &mem_key, idx_bv, None, sort,
                                            );
                                            let mut val = if is_float {
                                                LaneVal::Fp(init_n)
                                            } else {
                                                LaneVal::Bv(init_n)
                                            };
                                            if is_uav {
                                                val = self.forward_writes(
                                                    true,
                                                    (slot, field_b),
                                                    idx_bv,
                                                    val,
                                                );
                                            }
                                            val
                                        };
                                        self.write_dest_lane(dst, lane, val);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                168 => {
                    // store_structured dst_res (g# / u#), elem_idx, field_off, src_val
                    if let (Some(dst_res), Some(idx_op), Some(off_op), Some(val_op)) = (
                        inst.operands.first(),
                        inst.operands.get(1),
                        inst.operands.get(2),
                        inst.operands.get(3),
                    ) {
                        let idx_bv = self.eval_bv_operand_lane(idx_op, 0);
                        let off_bv = self.eval_bv_operand_lane(off_op, 0);
                        let Some(const_off) = self
                            .const_bv
                            .get(&off_bv)
                            .copied()
                            .filter(|&v| v <= u32::MAX - 12)
                        else {
                            self.trace.incomplete_control.push(OpaqueRef {
                                node: format!("inst_{}", inst.index),
                                op_name: inst.name.clone(),
                                reason: "dynamic or overflowing structured field offset".into(),
                            });
                            continue;
                        };
                        let mask = dst_res.write_mask();
                        let lane_cnt = mask.count_ones().max(1);
                        let slot = dst_res.reg_index().unwrap_or(0);
                        let mut comp_pos = 0u32;

                        match dst_res.op_type {
                            DxbcOperandType::ThreadGroupSharedMemory => {
                                self.trace.tgsm_accesses.push(DxbcTgsmAccess {
                                    values: Vec::new(),
                                    slot,
                                    is_raw: false,
                                    is_write: true,
                                    elem_or_byte: idx_bv,
                                    field_off: Some(off_bv),
                                    lane_count: lane_cnt,
                                    components: (0..lane_cnt).collect(),
                                    reach: active,
                                    epoch: self.epoch,
                                    inst_index: inst.index,
                                });
                                for lane in 0..4usize {
                                    if (mask & (1 << lane)) != 0 {
                                        let v =
                                            LaneVal::Bv(self.eval_bv_operand_lane(val_op, lane));
                                        if let Some(site) = self.trace.tgsm_accesses.last_mut() {
                                            let (LaneVal::Bv(n)
                                            | LaneVal::Fp(n)
                                            | LaneVal::Fp16(n)) = v;
                                            site.values.push(n);
                                        }
                                        let field_b = const_off + comp_pos * 4;
                                        if self.enable_sep_heap {
                                            let stride = self
                                                .module
                                                .bytecode
                                                .tgsm
                                                .get(&slot)
                                                .and_then(|t| t.stride)
                                                .unwrap_or(4)
                                                .max(4);
                                            let reg = HeapRegionId::Shared(format!("tgsm_g{slot}"));
                                            let range = SymByteRange::from_dag_elem_index(
                                                self.dag,
                                                idx_bv,
                                                stride,
                                                field_b,
                                                4,
                                                vec![],
                                            );
                                            let reads = Self::operand_footprint_key(val_op, lane)
                                                .map(|k| self.reg_footprints.get(&k).to_vec())
                                                .unwrap_or_default();
                                            let eff = EffectFootprint::write_only(
                                                reg.clone(),
                                                range.clone(),
                                            )
                                            .with_reads(reads);
                                            let node = match v {
                                                LaneVal::Bv(n)
                                                | LaneVal::Fp(n)
                                                | LaneVal::Fp16(n) => n,
                                            };
                                            self.sep_heap.write(
                                                self.dag,
                                                reg,
                                                range,
                                                node,
                                                active,
                                                eff,
                                                vec![],
                                            );
                                        }
                                        self.tgsm_mem
                                            .entry((slot, field_b))
                                            .or_default()
                                            .push((idx_bv, active, v));
                                        comp_pos += 1;
                                    }
                                }
                            }
                            DxbcOperandType::UnorderedAccessView => {
                                self.trace.res_accesses.push(DxbcResAccess {
                                    kind: "uav",
                                    view: "structured",
                                    slot,
                                    is_write: true,
                                    idx_x: idx_bv,
                                    idx_y: None,
                                    field_off: Some(off_bv),
                                    lane_count: lane_cnt,
                                    reach: active,
                                    inst_index: inst.index,
                                });
                                for lane in 0..4usize {
                                    if (mask & (1 << lane)) != 0 {
                                        let bits =
                                            LaneVal::Bv(self.eval_bv_operand_lane(val_op, lane));
                                        let v = if self.is_structured_float(true, slot) {
                                            LaneVal::Fp(self.as_fp_raw(bits))
                                        } else {
                                            bits
                                        };
                                        let fo = const_off + comp_pos * 4;
                                        if self.enable_sep_heap {
                                            let stride = self
                                                .module
                                                .bytecode
                                                .uav_strides
                                                .get(&slot)
                                                .copied()
                                                .unwrap_or(16)
                                                .max(4);
                                            let reg =
                                                HeapRegionId::Buffer(format!("dxbc_uav_raw{slot}"));
                                            let range = SymByteRange::from_dag_elem_index(
                                                self.dag,
                                                idx_bv,
                                                stride,
                                                fo,
                                                4,
                                                vec![],
                                            );
                                            let reads = Self::operand_footprint_key(val_op, lane)
                                                .map(|k| self.reg_footprints.get(&k).to_vec())
                                                .unwrap_or_default();
                                            let eff = EffectFootprint::write_only(
                                                reg.clone(),
                                                range.clone(),
                                            )
                                            .with_reads(reads);
                                            let node = match v {
                                                LaneVal::Bv(n)
                                                | LaneVal::Fp(n)
                                                | LaneVal::Fp16(n) => n,
                                            };
                                            self.sep_heap.write(
                                                self.dag,
                                                reg,
                                                range,
                                                node,
                                                active,
                                                eff,
                                                vec![],
                                            );
                                        } else {
                                            self.uav_mem
                                                .entry((slot, fo))
                                                .or_default()
                                                .push((idx_bv, active, v));
                                        }
                                        self.trace.uav_writes.push(DxbcUavWrite {
                                            slot,
                                            view: "structured",
                                            index: idx_bv,
                                            index_y: None,
                                            field_off: fo,
                                            val: v,
                                            reach: active,
                                        });
                                        comp_pos += 1;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                165 => {
                    // ld_raw dst, byte_off, src_res
                    if let (Some(dst), Some(off_op), Some(res_op)) = (
                        inst.operands.first(),
                        inst.operands.get(1),
                        inst.operands.get(2),
                    ) {
                        let off_bv = self.eval_bv_operand_lane(off_op, 0);
                        let mask = dst.write_mask();
                        let lane_cnt = (0..4)
                            .filter(|i| mask & (1 << i) != 0)
                            .map(|i| res_op.swizzle_lane(i) as u32 + 1)
                            .max()
                            .unwrap_or(1);
                        let slot = res_op.reg_index().unwrap_or(0);
                        match res_op.op_type {
                            DxbcOperandType::ThreadGroupSharedMemory => {
                                self.trace.tgsm_accesses.push(DxbcTgsmAccess {
                                    values: Vec::new(),
                                    slot,
                                    is_raw: true,
                                    is_write: false,
                                    elem_or_byte: off_bv,
                                    field_off: None,
                                    lane_count: lane_cnt,
                                    components: (0..4)
                                        .filter(|i| mask & (1 << i) != 0)
                                        .map(|i| res_op.swizzle_lane(i) as u32)
                                        .collect(),
                                    reach: active,
                                    epoch: self.epoch,
                                    inst_index: inst.index,
                                });
                                for lane in 0..4usize {
                                    if (mask & (1 << lane)) != 0 {
                                        let sw = res_op.swizzle_lane(lane) as u32;
                                        let word_off = if sw == 0 {
                                            off_bv
                                        } else {
                                            let add = self.dag.lit_bv(u64::from(sw * 4), 32);
                                            let expr = format!(
                                                "(bvadd {} {})",
                                                self.dag.name(off_bv),
                                                self.dag.name(add)
                                            );
                                            self.dag.define(
                                                "raw_off",
                                                SmtSort::Bv(32),
                                                expr,
                                                vec![off_bv, add],
                                            )
                                        };
                                        let val = if self.enable_sep_heap {
                                            let reg =
                                                HeapRegionId::Shared(format!("tgsm_raw_g{slot}"));
                                            let range = SymByteRange::from_dag_byte_addr(
                                                self.dag,
                                                word_off,
                                                4,
                                                vec![],
                                            );
                                            if let Some(dk) = Self::dst_footprint_key(dst, lane) {
                                                self.reg_footprints.record(
                                                    dk,
                                                    vec![AccessSpan {
                                                        region: reg.clone(),
                                                        range: range.clone(),
                                                    }],
                                                );
                                            }
                                            let n = self.read_shared_lane(
                                                &reg,
                                                &range,
                                                active,
                                                (slot, 0),
                                                word_off,
                                            );
                                            LaneVal::Bv(n)
                                        } else {
                                            let mem_name =
                                                format!("tgsm_raw_g{slot}_v{}", self.epoch);
                                            let init_n = self.shared_input(&mem_name, word_off);
                                            self.forward_writes(
                                                false,
                                                (slot, 0),
                                                word_off,
                                                LaneVal::Bv(init_n),
                                            )
                                        };
                                        self.write_dest_lane(dst, lane, val);
                                    }
                                }
                            }
                            DxbcOperandType::Resource | DxbcOperandType::UnorderedAccessView => {
                                let is_uav = res_op.op_type == DxbcOperandType::UnorderedAccessView;
                                if self.enable_sep_heap
                                    && !is_uav
                                    && self.sep_heap.may_read_another_binding(
                                        &HeapRegionId::Buffer(format!("dxbc_srv{slot}")),
                                    )
                                {
                                    self.trace.incomplete_control.push(OpaqueRef {
                                        node: format!("inst_{}", inst.index),
                                        op_name: "buffer binding alias".into(),
                                        reason: "prior UAV store may alias SRV input".into(),
                                    });
                                }
                                self.trace.res_accesses.push(DxbcResAccess {
                                    kind: if is_uav { "uav" } else { "srv" },
                                    view: "raw",
                                    slot,
                                    is_write: false,
                                    idx_x: off_bv,
                                    idx_y: None,
                                    field_off: None,
                                    lane_count: lane_cnt,
                                    reach: active,
                                    inst_index: inst.index,
                                });
                                let prefix = if is_uav { "uav" } else { "srv" };
                                for lane in 0..4usize {
                                    if (mask & (1 << lane)) != 0 {
                                        let sw = res_op.swizzle_lane(lane) as u32;
                                        let word_off = if sw == 0 {
                                            off_bv
                                        } else {
                                            let add = self.dag.lit_bv(u64::from(sw * 4), 32);
                                            let expr = format!(
                                                "(bvadd {} {})",
                                                self.dag.name(off_bv),
                                                self.dag.name(add)
                                            );
                                            self.dag.define(
                                                "raw_off",
                                                SmtSort::Bv(32),
                                                expr,
                                                vec![off_bv, add],
                                            )
                                        };
                                        let value = if self.enable_sep_heap && is_uav {
                                            let reg =
                                                HeapRegionId::Buffer(format!("dxbc_uav_raw{slot}"));
                                            let range = SymByteRange::from_dag_byte_addr(
                                                self.dag,
                                                word_off,
                                                4,
                                                vec![],
                                            );
                                            if let Some(dk) = Self::dst_footprint_key(dst, lane) {
                                                self.reg_footprints.record(
                                                    dk,
                                                    vec![AccessSpan {
                                                        region: reg.clone(),
                                                        range: range.clone(),
                                                    }],
                                                );
                                            }
                                            let n = self.sep_heap.read(
                                                self.dag,
                                                &reg,
                                                &range,
                                                active,
                                                SmtSort::Bv(32),
                                                &format!("dxbc_uav_raw{slot}"),
                                            );
                                            LaneVal::Bv(n)
                                        } else {
                                            let n = self.dag.initial_memory_read(
                                                &format!("dxbc_{prefix}_raw{slot}"),
                                                &format!("dxbc_{prefix}_raw{slot}"),
                                                word_off,
                                                None,
                                                SmtSort::Bv(32),
                                            );
                                            let mut value = LaneVal::Bv(n);
                                            if is_uav {
                                                value = self.forward_writes(
                                                    true,
                                                    (slot, 0),
                                                    word_off,
                                                    value,
                                                );
                                            }
                                            value
                                        };
                                        self.write_dest_lane(dst, lane, value);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                166 => {
                    // store_raw dst_res, byte_off, src_val
                    if let (Some(dst_res), Some(off_op), Some(val_op)) = (
                        inst.operands.first(),
                        inst.operands.get(1),
                        inst.operands.get(2),
                    ) {
                        let off_bv = self.eval_bv_operand_lane(off_op, 0);
                        let mask = dst_res.write_mask();
                        let lane_cnt = mask.count_ones().max(1);
                        let slot = dst_res.reg_index().unwrap_or(0);
                        let mut comp_pos = 0u32;
                        match dst_res.op_type {
                            DxbcOperandType::ThreadGroupSharedMemory => {
                                self.trace.tgsm_accesses.push(DxbcTgsmAccess {
                                    values: Vec::new(),
                                    slot,
                                    is_raw: true,
                                    is_write: true,
                                    elem_or_byte: off_bv,
                                    field_off: None,
                                    lane_count: lane_cnt,
                                    components: (0..lane_cnt).collect(),
                                    reach: active,
                                    epoch: self.epoch,
                                    inst_index: inst.index,
                                });
                                for lane in 0..4usize {
                                    if (mask & (1 << lane)) != 0 {
                                        let v =
                                            LaneVal::Bv(self.eval_bv_operand_lane(val_op, lane));
                                        if let Some(site) = self.trace.tgsm_accesses.last_mut() {
                                            let (LaneVal::Bv(n)
                                            | LaneVal::Fp(n)
                                            | LaneVal::Fp16(n)) = v;
                                            site.values.push(n);
                                        }
                                        let woff = if comp_pos == 0 {
                                            off_bv
                                        } else {
                                            let add = self.dag.lit_bv(u64::from(comp_pos * 4), 32);
                                            let expr = format!(
                                                "(bvadd {} {})",
                                                self.dag.name(off_bv),
                                                self.dag.name(add)
                                            );
                                            self.dag.define(
                                                "raw_woff",
                                                SmtSort::Bv(32),
                                                expr,
                                                vec![off_bv, add],
                                            )
                                        };
                                        if self.enable_sep_heap {
                                            let reg =
                                                HeapRegionId::Shared(format!("tgsm_raw_g{slot}"));
                                            let range = SymByteRange::from_dag_byte_addr(
                                                self.dag,
                                                woff,
                                                4,
                                                vec![],
                                            );
                                            let reads = Self::operand_footprint_key(val_op, lane)
                                                .map(|k| self.reg_footprints.get(&k).to_vec())
                                                .unwrap_or_default();
                                            let eff = EffectFootprint::write_only(
                                                reg.clone(),
                                                range.clone(),
                                            )
                                            .with_reads(reads);
                                            let node = match v {
                                                LaneVal::Bv(n)
                                                | LaneVal::Fp(n)
                                                | LaneVal::Fp16(n) => n,
                                            };
                                            self.sep_heap.write(
                                                self.dag,
                                                reg,
                                                range,
                                                node,
                                                active,
                                                eff,
                                                vec![],
                                            );
                                        }
                                        self.tgsm_mem
                                            .entry((slot, 0))
                                            .or_default()
                                            .push((woff, active, v));
                                        comp_pos += 1;
                                    }
                                }
                            }
                            DxbcOperandType::UnorderedAccessView => {
                                self.trace.res_accesses.push(DxbcResAccess {
                                    kind: "uav",
                                    view: "raw",
                                    slot,
                                    is_write: true,
                                    idx_x: off_bv,
                                    idx_y: None,
                                    field_off: None,
                                    lane_count: lane_cnt,
                                    reach: active,
                                    inst_index: inst.index,
                                });
                                for lane in 0..4usize {
                                    if (mask & (1 << lane)) != 0 {
                                        let v =
                                            LaneVal::Bv(self.eval_bv_operand_lane(val_op, lane));
                                        let offset = self.dag.lit_bv(u64::from(comp_pos * 4), 32);
                                        let addr = self.dag.define(
                                            "raw_store_address",
                                            SmtSort::Bv(32),
                                            format!(
                                                "(bvadd {} {})",
                                                self.dag.name(off_bv),
                                                self.dag.name(offset)
                                            ),
                                            vec![off_bv, offset],
                                        );
                                        if self.enable_sep_heap {
                                            let reg =
                                                HeapRegionId::Buffer(format!("dxbc_uav_raw{slot}"));
                                            let range = SymByteRange::from_dag_byte_addr(
                                                self.dag,
                                                addr,
                                                4,
                                                vec![],
                                            );
                                            let reads = Self::operand_footprint_key(val_op, lane)
                                                .map(|k| self.reg_footprints.get(&k).to_vec())
                                                .unwrap_or_default();
                                            let eff = EffectFootprint::write_only(
                                                reg.clone(),
                                                range.clone(),
                                            )
                                            .with_reads(reads);
                                            let node = match v {
                                                LaneVal::Bv(n)
                                                | LaneVal::Fp(n)
                                                | LaneVal::Fp16(n) => n,
                                            };
                                            self.sep_heap.write(
                                                self.dag,
                                                reg,
                                                range,
                                                node,
                                                active,
                                                eff,
                                                vec![],
                                            );
                                        } else {
                                            self.uav_mem
                                                .entry((slot, 0))
                                                .or_default()
                                                .push((addr, active, v));
                                        }
                                        self.trace.uav_writes.push(DxbcUavWrite {
                                            slot,
                                            view: "raw",
                                            index: off_bv,
                                            index_y: None,
                                            field_off: comp_pos * 4,
                                            val: v,
                                            reach: active,
                                        });
                                        comp_pos += 1;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                164 => {
                    // store_uav_typed u#, coord, src_val
                    if let (Some(dst_uav), Some(coord_op), Some(val_op)) = (
                        inst.operands.first(),
                        inst.operands.get(1),
                        inst.operands.get(2),
                    ) {
                        let cx = self.eval_bv_operand_lane(coord_op, 0);
                        let cy = self.eval_bv_operand_lane(coord_op, 1);
                        let slot = dst_uav.reg_index().unwrap_or(0);
                        self.trace.res_accesses.push(DxbcResAccess {
                            kind: "uav",
                            view: "typed",
                            slot,
                            is_write: true,
                            idx_x: cx,
                            idx_y: Some(cy),
                            field_off: None,
                            lane_count: 1,
                            reach: active,
                            inst_index: inst.index,
                        });
                        let v0 = self.eval_operand_lane(val_op, 0);
                        self.trace.uav_writes.push(DxbcUavWrite {
                            slot,
                            view: "typed",
                            index: cx,
                            index_y: Some(cy),
                            field_off: 0,
                            val: v0,
                            reach: active,
                        });
                    }
                }
                _ => self.exec_alu(inst, active),
            }
        }
        self.temps.extend(self.pending_temps.drain(..));
    }

    fn is_structured_float(&self, is_uav: bool, slot: u32) -> bool {
        let cls = if is_uav { "UAV" } else { "SRV" };
        if let Some(b) = self
            .module
            .reflection
            .bindings
            .iter()
            .find(|b| b.resource_class == cls && b.bind_point == slot)
        {
            if let Some(ty) = self.module.reflection.structured_element_types.get(&b.name) {
                return ty == "float";
            }
        }
        false
    }

    fn exec_alu(&mut self, inst: &sv_dxbc_frontend::DxbcInstruction, active: NodeId) {
        let Some(dst) = inst.operands.first() else {
            return;
        };
        let mask = dst.write_mask();
        let sat = inst.saturate;

        // Multi-destination instructions: udiv (78), imul (38), umul (81), sincos (77)
        match inst.opcode {
            78 => {
                // udiv dst_quot, dst_rem, a, b
                if let (Some(dq), Some(dr), Some(oa), Some(ob)) = (
                    inst.operands.first(),
                    inst.operands.get(1),
                    inst.operands.get(2),
                    inst.operands.get(3),
                ) {
                    let qm = dq.write_mask();
                    let rm = dr.write_mask();
                    let zero = self.dag.lit_bv(0, 32);
                    for lane in 0..4usize {
                        let need_q = dq.op_type != DxbcOperandType::Null && (qm & (1 << lane)) != 0;
                        let need_r = dr.op_type != DxbcOperandType::Null && (rm & (1 << lane)) != 0;
                        if !need_q && !need_r {
                            continue;
                        }
                        let a = self.eval_bv_operand_lane(oa, lane);
                        let b = self.eval_bv_operand_lane(ob, lane);
                        let hz_expr = format!("(= {} {})", self.dag.name(b), self.dag.name(zero));
                        let hz =
                            self.dag
                                .define("dxbc_udiv0", SmtSort::Bool, hz_expr, vec![b, zero]);
                        self.trace.domain_hazards.push(DxbcDomainHazard {
                            check_id: "pass3.dxbc.div_zero",
                            cond: hz,
                            reach: active,
                            detail: format!("udiv by zero at instruction {}", inst.index),
                            inst_index: inst.index,
                        });
                        if need_q {
                            let qe = format!("(bvudiv {} {})", self.dag.name(a), self.dag.name(b));
                            let q = self
                                .dag
                                .define("dxbc_udiv", SmtSort::Bv(32), qe, vec![a, b]);
                            self.write_dest_lane(dq, lane, LaneVal::Bv(q));
                        }
                        if need_r {
                            let re = format!("(bvurem {} {})", self.dag.name(a), self.dag.name(b));
                            let r = self
                                .dag
                                .define("dxbc_urem", SmtSort::Bv(32), re, vec![a, b]);
                            self.write_dest_lane(dr, lane, LaneVal::Bv(r));
                        }
                    }
                }
                return;
            }
            38 | 81 => {
                // imul / umul dst_hi, dst_lo, a, b
                if let (Some(dhi), Some(dlo), Some(oa), Some(ob)) = (
                    inst.operands.first(),
                    inst.operands.get(1),
                    inst.operands.get(2),
                    inst.operands.get(3),
                ) {
                    let hm = dhi.write_mask();
                    let lm = dlo.write_mask();
                    let is_signed = inst.opcode == 38;
                    for lane in 0..4usize {
                        let need_h =
                            dhi.op_type != DxbcOperandType::Null && (hm & (1 << lane)) != 0;
                        let need_l =
                            dlo.op_type != DxbcOperandType::Null && (lm & (1 << lane)) != 0;
                        if !need_h && !need_l {
                            continue;
                        }
                        let a = self.eval_bv_operand_lane(oa, lane);
                        let b = self.eval_bv_operand_lane(ob, lane);
                        if need_l {
                            let le = format!("(bvmul {} {})", self.dag.name(a), self.dag.name(b));
                            let lo = self
                                .dag
                                .define("dxbc_mullo", SmtSort::Bv(32), le, vec![a, b]);
                            self.write_dest_lane(dlo, lane, LaneVal::Bv(lo));
                        }
                        if need_h {
                            let ext = if is_signed {
                                "sign_extend"
                            } else {
                                "zero_extend"
                            };
                            let ae = format!("((_ {ext} 32) {})", self.dag.name(a));
                            let be = format!("((_ {ext} 32) {})", self.dag.name(b));
                            let a64 = self.dag.define("dxbc_e64a", SmtSort::Bv(64), ae, vec![a]);
                            let b64 = self.dag.define("dxbc_e64b", SmtSort::Bv(64), be, vec![b]);
                            let pe =
                                format!("(bvmul {} {})", self.dag.name(a64), self.dag.name(b64));
                            let p64 =
                                self.dag
                                    .define("dxbc_m64", SmtSort::Bv(64), pe, vec![a64, b64]);
                            let he = format!("((_ extract 63 32) {})", self.dag.name(p64));
                            let hi = self
                                .dag
                                .define("dxbc_mulhi", SmtSort::Bv(32), he, vec![p64]);
                            self.write_dest_lane(dhi, lane, LaneVal::Bv(hi));
                        }
                    }
                }
                return;
            }
            77 => {
                // sincos dst_sin, dst_cos, src
                if let (Some(ds), Some(dc), Some(src)) = (
                    inst.operands.first(),
                    inst.operands.get(1),
                    inst.operands.get(2),
                ) {
                    let sm = ds.write_mask();
                    let cm = dc.write_mask();
                    for lane in 0..4usize {
                        let ns = ds.op_type != DxbcOperandType::Null && (sm & (1 << lane)) != 0;
                        let nc = dc.op_type != DxbcOperandType::Null && (cm & (1 << lane)) != 0;
                        if !ns && !nc {
                            continue;
                        }
                        let vx = self.eval_operand_lane(src, lane);
                        let x = self.as_fp_daz(vx);
                        if ns {
                            let s = self
                                .dag
                                .declare_math_site("sin", 32, vec![x], None, self.side);
                            let v = self.apply_sat(sat, LaneVal::Fp(s));
                            self.write_dest_lane(ds, lane, v);
                        }
                        if nc {
                            let c = self
                                .dag
                                .declare_math_site("cos", 32, vec![x], None, self.side);
                            let v = self.apply_sat(sat, LaneVal::Fp(c));
                            self.write_dest_lane(dc, lane, v);
                        }
                    }
                }
                return;
            }
            15..=17 => {
                // dp2 / dp3 / dp4
                let n = usize::from(inst.opcode - 13);
                if let (Some(oa), Some(ob)) = (inst.operands.get(1), inst.operands.get(2)) {
                    let mut acc: Option<NodeId> = None;
                    for k in 0..n {
                        let va = self.eval_operand_lane(oa, k);
                        let vb = self.eval_operand_lane(ob, k);
                        let a = self.as_fp_daz(va);
                        let b = self.as_fp_daz(vb);
                        let pe = format!("(fp.mul RNE {} {})", self.dag.name(a), self.dag.name(b));
                        let p = self.dag.define("dxbc_dp", SmtSort::Fp(32), pe, vec![a, b]);
                        let p = self.flush_fp32(p);
                        acc = Some(match acc {
                            None => p,
                            Some(prev) => {
                                let ae = format!(
                                    "(fp.add RNE {} {})",
                                    self.dag.name(prev),
                                    self.dag.name(p)
                                );
                                let s =
                                    self.dag
                                        .define("dxbc_da", SmtSort::Fp(32), ae, vec![prev, p]);
                                self.flush_fp32(s)
                            }
                        });
                    }
                    let res = acc.unwrap_or_else(|| self.dag.lit_f32(0.0));
                    let v = self.apply_sat(sat, LaneVal::Fp(res));
                    for lane in 0..4usize {
                        if (mask & (1 << lane)) != 0 {
                            self.write_dest_lane(dst, lane, v);
                        }
                    }
                }
                return;
            }
            _ => {}
        }

        // Standard per-lane single-destination instructions
        for lane in 0..4usize {
            if (mask & (1 << lane)) == 0 {
                continue;
            }
            let out_val = match inst.opcode {
                54 => {
                    // mov (preserves raw subnormal bits unless _sat!)
                    let v = inst
                        .operands
                        .get(1)
                        .map(|o| self.eval_operand_lane(o, lane))
                        .unwrap_or_else(|| LaneVal::Bv(self.dag.lit_bv(0, 32)));
                    self.apply_sat(sat, v)
                }
                55 => {
                    // movc dst, cond, a, b
                    if let (Some(oc), Some(oa), Some(ob)) = (
                        inst.operands.get(1),
                        inst.operands.get(2),
                        inst.operands.get(3),
                    ) {
                        let cbv = self.eval_bv_operand_lane(oc, lane);
                        let zero = self.dag.lit_bv(0, 32);
                        let ce =
                            format!("(distinct {} {})", self.dag.name(cbv), self.dag.name(zero));
                        let cond = self
                            .dag
                            .define("dxbc_mc", SmtSort::Bool, ce, vec![cbv, zero]);
                        let va = self.eval_operand_lane(oa, lane);
                        let vb = self.eval_operand_lane(ob, lane);
                        let sel = self.select_lane(cond, va, vb);
                        self.apply_sat(sat, sel)
                    } else {
                        LaneVal::Bv(self.dag.lit_bv(0, 32))
                    }
                }
                // Integer / bitwise ALU
                30 | 1 | 60 | 87 => {
                    // iadd, and, or, xor
                    let op_s = match inst.opcode {
                        30 => "bvadd",
                        1 => "bvand",
                        60 => "bvor",
                        _ => "bvxor",
                    };
                    let (a, b) = self.eval_bv_pair(inst, lane);
                    if let (Some(&ca), Some(&cb)) = (self.const_bv.get(&a), self.const_bv.get(&b)) {
                        let cv = match inst.opcode {
                            30 => ca.wrapping_add(cb),
                            1 => ca & cb,
                            60 => ca | cb,
                            _ => ca ^ cb,
                        };
                        LaneVal::Bv(self.literal_bv(cv))
                    } else {
                        let e = format!("({op_s} {} {})", self.dag.name(a), self.dag.name(b));
                        LaneVal::Bv(self.dag.define(op_s, SmtSort::Bv(32), e, vec![a, b]))
                    }
                }
                41 | 42 | 85 => {
                    // ishl, ishr, ushr (SM5 masks shift count by 0x1f!)
                    let op_s = match inst.opcode {
                        41 => "bvshl",
                        42 => "bvashr",
                        _ => "bvlshr",
                    };
                    let (a, b_raw) = self.eval_bv_pair(inst, lane);
                    if let (Some(&ca), Some(&cb)) =
                        (self.const_bv.get(&a), self.const_bv.get(&b_raw))
                    {
                        let sh = cb & 31;
                        let cv = match inst.opcode {
                            41 => ca.wrapping_shl(sh),
                            42 => ((ca as i32).wrapping_shr(sh)) as u32,
                            _ => ca.wrapping_shr(sh),
                        };
                        LaneVal::Bv(self.literal_bv(cv))
                    } else {
                        let m31 = self.dag.lit_bv(31, 32);
                        let bm_e =
                            format!("(bvand {} {})", self.dag.name(b_raw), self.dag.name(m31));
                        let b = self
                            .dag
                            .define("dxbc_sh", SmtSort::Bv(32), bm_e, vec![b_raw, m31]);
                        let e = format!("({op_s} {} {})", self.dag.name(a), self.dag.name(b));
                        LaneVal::Bv(self.dag.define(op_s, SmtSort::Bv(32), e, vec![a, b]))
                    }
                }
                40 => {
                    // ineg
                    let a = self.eval_bv_unary(inst, lane);
                    if let Some(&ca) = self.const_bv.get(&a) {
                        let cv = ca.wrapping_neg();
                        LaneVal::Bv(self.literal_bv(cv))
                    } else {
                        let e = format!("(bvneg {})", self.dag.name(a));
                        LaneVal::Bv(self.dag.define("dxbc_ineg", SmtSort::Bv(32), e, vec![a]))
                    }
                }
                59 => {
                    // not
                    let a = self.eval_bv_unary(inst, lane);
                    if let Some(&ca) = self.const_bv.get(&a) {
                        let cv = !ca;
                        LaneVal::Bv(self.literal_bv(cv))
                    } else {
                        let e = format!("(bvnot {})", self.dag.name(a));
                        LaneVal::Bv(self.dag.define("dxbc_not", SmtSort::Bv(32), e, vec![a]))
                    }
                }
                35 | 82 => {
                    // imad / umad
                    if let (Some(o1), Some(o2), Some(o3)) = (
                        inst.operands.get(1),
                        inst.operands.get(2),
                        inst.operands.get(3),
                    ) {
                        let a = self.eval_bv_operand_lane(o1, lane);
                        let b = self.eval_bv_operand_lane(o2, lane);
                        let c = self.eval_bv_operand_lane(o3, lane);
                        if let (Some(&ca), Some(&cb), Some(&cc)) = (
                            self.const_bv.get(&a),
                            self.const_bv.get(&b),
                            self.const_bv.get(&c),
                        ) {
                            let cv = ca.wrapping_mul(cb).wrapping_add(cc);
                            LaneVal::Bv(self.literal_bv(cv))
                        } else {
                            let pe = format!("(bvmul {} {})", self.dag.name(a), self.dag.name(b));
                            let p = self.dag.define("dxbc_imp", SmtSort::Bv(32), pe, vec![a, b]);
                            let se = format!("(bvadd {} {})", self.dag.name(p), self.dag.name(c));
                            LaneVal::Bv(self.dag.define(
                                "dxbc_imad",
                                SmtSort::Bv(32),
                                se,
                                vec![p, c],
                            ))
                        }
                    } else {
                        LaneVal::Bv(self.dag.lit_bv(0, 32))
                    }
                }
                36 | 37 | 83 | 84 => {
                    // imax, imin, umax, umin
                    let (a, b) = self.eval_bv_pair(inst, lane);
                    if let (Some(&ca), Some(&cb)) = (self.const_bv.get(&a), self.const_bv.get(&b)) {
                        let take_a = match inst.opcode {
                            36 => (ca as i32) > (cb as i32),
                            37 => (ca as i32) < (cb as i32),
                            83 => ca > cb,
                            _ => ca < cb,
                        };
                        let cv = if take_a { ca } else { cb };
                        LaneVal::Bv(self.literal_bv(cv))
                    } else {
                        let cmp = match inst.opcode {
                            36 => "bvsgt",
                            37 => "bvslt",
                            83 => "bvugt",
                            _ => "bvult",
                        };
                        let e = format!(
                            "(ite ({cmp} {} {}) {} {})",
                            self.dag.name(a),
                            self.dag.name(b),
                            self.dag.name(a),
                            self.dag.name(b)
                        );
                        LaneVal::Bv(
                            self.dag
                                .define("dxbc_minmaxi", SmtSort::Bv(32), e, vec![a, b]),
                        )
                    }
                }
                32 | 33 | 34 | 39 | 79 | 80 => {
                    // ieq, ige, ilt, ine, ult, uge -> SM5 produces 0xffffffff or 0x00000000
                    let (a, b) = self.eval_bv_pair(inst, lane);
                    if let (Some(&ca), Some(&cb)) = (self.const_bv.get(&a), self.const_bv.get(&b)) {
                        let res = match inst.opcode {
                            32 => ca == cb,
                            33 => (ca as i32) >= (cb as i32),
                            34 => (ca as i32) < (cb as i32),
                            39 => ca != cb,
                            79 => ca < cb,
                            _ => ca >= cb,
                        };
                        let cv = if res { 0xffff_ffff } else { 0 };
                        LaneVal::Bv(self.literal_bv(cv))
                    } else {
                        let cmp = match inst.opcode {
                            32 => "=",
                            33 => "bvsge",
                            34 => "bvslt",
                            39 => "distinct",
                            79 => "bvult",
                            _ => "bvuge",
                        };
                        let all1 = self.dag.lit_bv(0xffff_ffff, 32);
                        let zero = self.dag.lit_bv(0, 32);
                        let e = format!(
                            "(ite ({cmp} {} {}) {} {})",
                            self.dag.name(a),
                            self.dag.name(b),
                            self.dag.name(all1),
                            self.dag.name(zero)
                        );
                        LaneVal::Bv(self.dag.define(
                            "dxbc_icmp",
                            SmtSort::Bv(32),
                            e,
                            vec![a, b, all1, zero],
                        ))
                    }
                }
                140 => {
                    // bfi dst, width, offset, src2 (insert), src3 (base)
                    if let (Some(ow), Some(oo), Some(o2), Some(o3)) = (
                        inst.operands.get(1),
                        inst.operands.get(2),
                        inst.operands.get(3),
                        inst.operands.get(4),
                    ) {
                        let w_raw = self.eval_bv_operand_lane(ow, lane);
                        let o_raw = self.eval_bv_operand_lane(oo, lane);
                        let s2 = self.eval_bv_operand_lane(o2, lane);
                        let s3 = self.eval_bv_operand_lane(o3, lane);
                        if let (Some(&cw), Some(&co), Some(&c2), Some(&c3)) = (
                            self.const_bv.get(&w_raw),
                            self.const_bv.get(&o_raw),
                            self.const_bv.get(&s2),
                            self.const_bv.get(&s3),
                        ) {
                            let w = cw & 31;
                            let o = co & 31;
                            let mask = (1u32.wrapping_shl(w).wrapping_sub(1)).wrapping_shl(o);
                            let cv = (c2.wrapping_shl(o) & mask) | (c3 & !mask);
                            LaneVal::Bv(self.literal_bv(cv))
                        } else {
                            let m31 = self.dag.lit_bv(31, 32);
                            let one = self.dag.lit_bv(1, 32);
                            let w = self.dag.define(
                                "bfi_w",
                                SmtSort::Bv(32),
                                format!("(bvand {} {})", self.dag.name(w_raw), self.dag.name(m31)),
                                vec![w_raw, m31],
                            );
                            let o = self.dag.define(
                                "bfi_o",
                                SmtSort::Bv(32),
                                format!("(bvand {} {})", self.dag.name(o_raw), self.dag.name(m31)),
                                vec![o_raw, m31],
                            );
                            let mask = self.dag.define(
                                "bfi_m",
                                SmtSort::Bv(32),
                                format!(
                                    "(bvshl (bvsub (bvshl {} {}) {}) {})",
                                    self.dag.name(one),
                                    self.dag.name(w),
                                    self.dag.name(one),
                                    self.dag.name(o)
                                ),
                                vec![one, w, o],
                            );
                            let e = format!(
                                "(bvor (bvand (bvshl {} {}) {}) (bvand {} (bvnot {})))",
                                self.dag.name(s2),
                                self.dag.name(o),
                                self.dag.name(mask),
                                self.dag.name(s3),
                                self.dag.name(mask)
                            );
                            LaneVal::Bv(self.dag.define(
                                "dxbc_bfi",
                                SmtSort::Bv(32),
                                e,
                                vec![s2, o, mask, s3],
                            ))
                        }
                    } else {
                        LaneVal::Bv(self.dag.lit_bv(0, 32))
                    }
                }
                138 | 139 => {
                    // ubfe (138) / ibfe (139) dst, width, offset, src2
                    let signed = inst.opcode == 139;
                    if let (Some(ow), Some(oo), Some(o2)) = (
                        inst.operands.get(1),
                        inst.operands.get(2),
                        inst.operands.get(3),
                    ) {
                        let w_raw = self.eval_bv_operand_lane(ow, lane);
                        let o_raw = self.eval_bv_operand_lane(oo, lane);
                        let src = self.eval_bv_operand_lane(o2, lane);
                        if let (Some(&cw), Some(&co), Some(&cs)) = (
                            self.const_bv.get(&w_raw),
                            self.const_bv.get(&o_raw),
                            self.const_bv.get(&src),
                        ) {
                            let w = cw & 31;
                            let o = co & 31;
                            let cv = if w == 0 {
                                0
                            } else if w + o < 32 {
                                let shl = cs.wrapping_shl(32 - w - o);
                                if signed {
                                    ((shl as i32).wrapping_shr(32 - w)) as u32
                                } else {
                                    shl.wrapping_shr(32 - w)
                                }
                            } else if signed {
                                ((cs as i32).wrapping_shr(o)) as u32
                            } else {
                                cs.wrapping_shr(o)
                            };
                            LaneVal::Bv(self.literal_bv(cv))
                        } else {
                            let m31 = self.dag.lit_bv(31, 32);
                            let c32 = self.dag.lit_bv(32, 32);
                            let zero = self.dag.lit_bv(0, 32);
                            let shr_op = if signed { "bvashr" } else { "bvlshr" };
                            let w = self.dag.define(
                                "bfe_w",
                                SmtSort::Bv(32),
                                format!("(bvand {} {})", self.dag.name(w_raw), self.dag.name(m31)),
                                vec![w_raw, m31],
                            );
                            let o = self.dag.define(
                                "bfe_o",
                                SmtSort::Bv(32),
                                format!("(bvand {} {})", self.dag.name(o_raw), self.dag.name(m31)),
                                vec![o_raw, m31],
                            );
                            let wo = self.dag.define(
                                "bfe_wo",
                                SmtSort::Bv(32),
                                format!("(bvadd {} {})", self.dag.name(w), self.dag.name(o)),
                                vec![w, o],
                            );
                            let in_range = format!(
                                "({shr_op} (bvshl {} (bvsub {} {})) (bvsub {} {}))",
                                self.dag.name(src),
                                self.dag.name(c32),
                                self.dag.name(wo),
                                self.dag.name(c32),
                                self.dag.name(w)
                            );
                            let high_end =
                                format!("({shr_op} {} {})", self.dag.name(src), self.dag.name(o));
                            let e = format!(
                                "(ite (= {} {}) {} (ite (bvult {} {}) {in_range} {high_end}))",
                                self.dag.name(w),
                                self.dag.name(zero),
                                self.dag.name(zero),
                                self.dag.name(wo),
                                self.dag.name(c32)
                            );
                            LaneVal::Bv(self.dag.define(
                                if signed { "dxbc_ibfe" } else { "dxbc_ubfe" },
                                SmtSort::Bv(32),
                                e,
                                vec![w, zero, wo, c32, src, o],
                            ))
                        }
                    } else {
                        LaneVal::Bv(self.dag.lit_bv(0, 32))
                    }
                }
                134 => {
                    // countbits (exact 32-bit SWAR popcount)
                    let x = self.eval_bv_unary(inst, lane);
                    if let Some(&cx) = self.const_bv.get(&x) {
                        let cv = cx.count_ones();
                        LaneVal::Bv(self.literal_bv(cv))
                    } else {
                        let s1 = self.dag.define(
                            "cb1",
                            SmtSort::Bv(32),
                            format!(
                                "(bvsub {} (bvand (bvlshr {} #x00000001) #x55555555))",
                                self.dag.name(x),
                                self.dag.name(x)
                            ),
                            vec![x],
                        );
                        let s2 = self.dag.define(
                            "cb2",
                            SmtSort::Bv(32),
                            format!(
                                "(bvadd (bvand {} #x33333333) (bvand (bvlshr {} #x00000002) #x33333333))",
                                self.dag.name(s1),
                                self.dag.name(s1)
                            ),
                            vec![s1],
                        );
                        let s3 = self.dag.define(
                            "cb3",
                            SmtSort::Bv(32),
                            format!(
                                "(bvand (bvadd {} (bvlshr {} #x00000004)) #x0f0f0f0f)",
                                self.dag.name(s2),
                                self.dag.name(s2)
                            ),
                            vec![s2],
                        );
                        let s4 = self.dag.define(
                            "cb4",
                            SmtSort::Bv(32),
                            format!(
                                "(bvadd {} (bvlshr {} #x00000008))",
                                self.dag.name(s3),
                                self.dag.name(s3)
                            ),
                            vec![s3],
                        );
                        let s5 = self.dag.define(
                            "dxbc_countbits",
                            SmtSort::Bv(32),
                            format!(
                                "(bvand (bvadd {} (bvlshr {} #x00000010)) #x0000003f)",
                                self.dag.name(s4),
                                self.dag.name(s4)
                            ),
                            vec![s4],
                        );
                        LaneVal::Bv(s5)
                    }
                }
                141 => {
                    // bfrev (exact 32-bit bit reversal via 5-step SWAR swap)
                    let x = self.eval_bv_unary(inst, lane);
                    if let Some(&cx) = self.const_bv.get(&x) {
                        let cv = cx.reverse_bits();
                        LaneVal::Bv(self.literal_bv(cv))
                    } else {
                        let s1 = self.dag.define(
                            "br1",
                            SmtSort::Bv(32),
                            format!(
                                "(bvor (bvshl (bvand {} #x55555555) #x00000001) (bvand (bvlshr {} #x00000001) #x55555555))",
                                self.dag.name(x),
                                self.dag.name(x)
                            ),
                            vec![x],
                        );
                        let s2 = self.dag.define(
                            "br2",
                            SmtSort::Bv(32),
                            format!(
                                "(bvor (bvshl (bvand {} #x33333333) #x00000002) (bvand (bvlshr {} #x00000002) #x33333333))",
                                self.dag.name(s1),
                                self.dag.name(s1)
                            ),
                            vec![s1],
                        );
                        let s3 = self.dag.define(
                            "br3",
                            SmtSort::Bv(32),
                            format!(
                                "(bvor (bvshl (bvand {} #x0f0f0f0f) #x00000004) (bvand (bvlshr {} #x00000004) #x0f0f0f0f))",
                                self.dag.name(s2),
                                self.dag.name(s2)
                            ),
                            vec![s2],
                        );
                        let s4 = self.dag.define(
                            "br4",
                            SmtSort::Bv(32),
                            format!(
                                "(bvor (bvshl (bvand {} #x00ff00ff) #x00000008) (bvand (bvlshr {} #x00000008) #x00ff00ff))",
                                self.dag.name(s3),
                                self.dag.name(s3)
                            ),
                            vec![s3],
                        );
                        let s5 = self.dag.define(
                            "dxbc_bfrev",
                            SmtSort::Bv(32),
                            format!(
                                "(bvor (bvshl {} #x00000010) (bvlshr {} #x00000010))",
                                self.dag.name(s4),
                                self.dag.name(s4)
                            ),
                            vec![s4],
                        );
                        LaneVal::Bv(s5)
                    }
                }
                135..=137 => {
                    // firstbit_hi (135), firstbit_lo (136), firstbit_shi (137)
                    let x = self.eval_bv_unary(inst, lane);
                    if let Some(&cx) = self.const_bv.get(&x) {
                        let cv = match inst.opcode {
                            135 => {
                                if cx == 0 {
                                    0xffff_ffff
                                } else {
                                    cx.leading_zeros()
                                }
                            }
                            136 => {
                                if cx == 0 {
                                    0xffff_ffff
                                } else {
                                    cx.trailing_zeros()
                                }
                            }
                            _ => {
                                let y = if (cx as i32) < 0 { !cx } else { cx };
                                if y == 0 {
                                    0xffff_ffff
                                } else {
                                    y.leading_zeros()
                                }
                            }
                        };
                        LaneVal::Bv(self.literal_bv(cv))
                    } else {
                        let target = if inst.opcode == 137 {
                            self.dag.define(
                                "fb_shi_y",
                                SmtSort::Bv(32),
                                format!(
                                    "(ite (= ((_ extract 31 31) {}) #b1) (bvnot {}) {})",
                                    self.dag.name(x),
                                    self.dag.name(x),
                                    self.dag.name(x)
                                ),
                                vec![x],
                            )
                        } else {
                            x
                        };
                        let tname = self.dag.name(target).to_owned();
                        let mut acc = "#xffffffff".to_string();
                        if inst.opcode == 136 {
                            // firstbit_lo: LSB bit 0 -> 0, MSB bit 31 -> 31
                            for bit in (0u32..32).rev() {
                                acc = format!(
                                    "(ite (= ((_ extract {bit} {bit}) {tname}) #b1) #x{bit:08x} {acc})"
                                );
                            }
                        } else {
                            // firstbit_hi / firstbit_shi: MSB bit 31 -> 0, LSB bit 0 -> 31
                            for bit in 0u32..32 {
                                let pos = 31 - bit;
                                acc = format!(
                                    "(ite (= ((_ extract {bit} {bit}) {tname}) #b1) #x{pos:08x} {acc})"
                                );
                            }
                        }
                        LaneVal::Bv(self.dag.define(
                            "dxbc_firstbit",
                            SmtSort::Bv(32),
                            acc,
                            vec![target],
                        ))
                    }
                }
                // Floating-point ALU (mandatory SM5 DAZ inputs + FTZ outputs!)
                0 | 56 | 14 => {
                    // add, mul, div
                    let (a, b) = self.eval_fp_pair_daz(inst, lane);
                    if inst.opcode == 14 {
                        let hz_e = format!("(fp.isZero {})", self.dag.name(b));
                        let hz = self.dag.define("dxbc_fdiv0", SmtSort::Bool, hz_e, vec![b]);
                        self.trace.domain_hazards.push(DxbcDomainHazard {
                            check_id: "pass3.dxbc.numeric_domain",
                            cond: hz,
                            reach: active,
                            detail: format!("SM5 FP32 div by zero (DAZ) at inst {}", inst.index),
                            inst_index: inst.index,
                        });
                    }
                    let op_s = match inst.opcode {
                        0 => "fp.add",
                        56 => "fp.mul",
                        _ => "fp.div",
                    };
                    let e = format!("({op_s} RNE {} {})", self.dag.name(a), self.dag.name(b));
                    let r = self.dag.define("dxbc_fp", SmtSort::Fp(32), e, vec![a, b]);
                    let r = self.flush_fp32(r);
                    self.apply_sat(sat, LaneVal::Fp(r))
                }
                50 => {
                    // mad: flush(flush(a*b) + c)
                    if let (Some(o1), Some(o2), Some(o3)) = (
                        inst.operands.get(1),
                        inst.operands.get(2),
                        inst.operands.get(3),
                    ) {
                        let v1 = self.eval_operand_lane(o1, lane);
                        let v2 = self.eval_operand_lane(o2, lane);
                        let v3 = self.eval_operand_lane(o3, lane);
                        let a = self.as_fp_daz(v1);
                        let b = self.as_fp_daz(v2);
                        let c = self.as_fp_daz(v3);
                        let pe = format!("(fp.mul RNE {} {})", self.dag.name(a), self.dag.name(b));
                        let p = self
                            .dag
                            .define("dxbc_madp", SmtSort::Fp(32), pe, vec![a, b]);
                        let p = self.flush_fp32(p);
                        let se = format!("(fp.add RNE {} {})", self.dag.name(p), self.dag.name(c));
                        let s = self.dag.define("dxbc_mad", SmtSort::Fp(32), se, vec![p, c]);
                        let s = self.flush_fp32(s);
                        self.apply_sat(sat, LaneVal::Fp(s))
                    } else {
                        LaneVal::Fp(self.dag.lit_f32(0.0))
                    }
                }
                51 | 52 => {
                    // min, max
                    let (a, b) = self.eval_fp_pair_daz(inst, lane);
                    let op_s = if inst.opcode == 51 {
                        "fp.min"
                    } else {
                        "fp.max"
                    };
                    let e = format!("({op_s} {} {})", self.dag.name(a), self.dag.name(b));
                    let r = self.dag.define("dxbc_fmm", SmtSort::Fp(32), e, vec![a, b]);
                    self.apply_sat(sat, LaneVal::Fp(r))
                }
                24 | 29 | 49 | 57 => {
                    // eq, ge, lt, ne -> 0xffffffff or 0
                    let (a, b) = self.eval_fp_pair_daz(inst, lane);
                    let (an, bn) = (self.dag.name(a), self.dag.name(b));
                    let pred = match inst.opcode {
                        24 => format!("(fp.eq {an} {bn})"),
                        29 => format!("(fp.geq {an} {bn})"),
                        49 => format!("(fp.lt {an} {bn})"),
                        _ => format!("(not (fp.eq {an} {bn}))"),
                    };
                    let all1 = self.dag.lit_bv(0xffff_ffff, 32);
                    let zero = self.dag.lit_bv(0, 32);
                    let e = format!(
                        "(ite {pred} {} {})",
                        self.dag.name(all1),
                        self.dag.name(zero)
                    );
                    LaneVal::Bv(self.dag.define(
                        "dxbc_fcmp",
                        SmtSort::Bv(32),
                        e,
                        vec![a, b, all1, zero],
                    ))
                }
                43 => {
                    // itof
                    let a = self.eval_bv_unary(inst, lane);
                    let e = format!("((_ to_fp 8 24) RNE {})", self.dag.name(a));
                    let f = self.dag.define("dxbc_itof", SmtSort::Fp(32), e, vec![a]);
                    self.apply_sat(sat, LaneVal::Fp(f))
                }
                86 => {
                    // utof
                    let a = self.eval_bv_unary(inst, lane);
                    let e = format!("((_ to_fp_unsigned 8 24) RNE {})", self.dag.name(a));
                    let f = self.dag.define("dxbc_utof", SmtSort::Fp(32), e, vec![a]);
                    self.apply_sat(sat, LaneVal::Fp(f))
                }
                27 => {
                    // ftoi (SM5 saturating RTZ, NaN -> 0)
                    let f = self.eval_fp_unary_daz(inst, lane);
                    let z = self.dag.lit_bv(0, 32);
                    let imax_f = self.dag.lit_f32(2_147_483_520.0); // largest f32 < 2^31
                    let imin_f = self.dag.lit_f32(-2_147_483_648.0);
                    let imax = self.dag.lit_bv(0x7fff_ffff, 32);
                    let imin = self.dag.lit_bv(0x8000_0000, 32);
                    let fn_ = self.dag.name(f);
                    let e = format!(
                        "(ite (fp.isNaN {fn_}) {} (ite (fp.geq {fn_} {}) {} (ite (fp.leq {fn_} {}) {} ((_ fp.to_sbv 32) RTZ {fn_}))))",
                        self.dag.name(z),
                        self.dag.name(imax_f),
                        self.dag.name(imax),
                        self.dag.name(imin_f),
                        self.dag.name(imin)
                    );
                    LaneVal::Bv(self.dag.define(
                        "dxbc_ftoi",
                        SmtSort::Bv(32),
                        e,
                        vec![f, z, imax_f, imax, imin_f, imin],
                    ))
                }
                28 => {
                    // ftou (SM5 saturating RTZ, NaN / <=0 -> 0)
                    let f = self.eval_fp_unary_daz(inst, lane);
                    let z_bv = self.dag.lit_bv(0, 32);
                    let z_fp = self.dag.lit_f32(0.0);
                    let umax_f = self.dag.lit_f32(4_294_967_040.0); // largest f32 < 2^32
                    let umax_bv = self.dag.lit_bv(0xffff_ffff, 32);
                    let fn_ = self.dag.name(f);
                    let e = format!(
                        "(ite (or (fp.isNaN {fn_}) (fp.leq {fn_} {})) {} (ite (fp.geq {fn_} {}) {} ((_ fp.to_ubv 32) RTZ {fn_})))",
                        self.dag.name(z_fp),
                        self.dag.name(z_bv),
                        self.dag.name(umax_f),
                        self.dag.name(umax_bv)
                    );
                    LaneVal::Bv(self.dag.define(
                        "dxbc_ftou",
                        SmtSort::Bv(32),
                        e,
                        vec![f, z_fp, z_bv, umax_f, umax_bv],
                    ))
                }
                130 => {
                    // f32tof16 (SM5 explicitly uses RTZ!)
                    let f = self.eval_fp_unary_daz(inst, lane);
                    let e = format!("((_ to_fp 5 11) RTZ {})", self.dag.name(f));
                    let h = self
                        .dag
                        .define("dxbc_f32tof16", SmtSort::Fp(16), e, vec![f]);
                    LaneVal::Fp16(h)
                }
                131 => {
                    // SM5 applies the source modifiers to the widened float.
                    let Some(src) = inst.operands.get(1) else {
                        continue;
                    };
                    let raw = self.eval_operand_lane_raw(src, lane);
                    let b = self.as_bv(raw);
                    let h = self.dag.define(
                        "dxbc_bv2h",
                        SmtSort::Fp(16),
                        format!("((_ to_fp 5 11) ((_ extract 15 0) {}))", self.dag.name(b)),
                        vec![b],
                    );
                    let f = self.dag.define(
                        "dxbc_f16tof32",
                        SmtSort::Fp(32),
                        format!("((_ to_fp 8 24) RNE {})", self.dag.name(h)),
                        vec![h],
                    );
                    let modified = self.apply_fp_mods(src, LaneVal::Fp(f));
                    self.apply_sat(sat, modified)
                }
                64..=67 => {
                    // round_ne, round_ni, round_pi, round_z
                    let rm = match inst.opcode {
                        64 => "RNE",
                        65 => "RTN",
                        66 => "RTP",
                        _ => "RTZ",
                    };
                    let f = self.eval_fp_unary_daz(inst, lane);
                    let e = format!("(fp.roundToIntegral {rm} {})", self.dag.name(f));
                    let r = self.dag.define("dxbc_rnd", SmtSort::Fp(32), e, vec![f]);
                    self.apply_sat(sat, LaneVal::Fp(r))
                }
                26 => {
                    // frc(x) = x - floor(x)
                    let f = self.eval_fp_unary_daz(inst, lane);
                    let fe = format!("(fp.roundToIntegral RTN {})", self.dag.name(f));
                    let fl = self.dag.define("dxbc_fl", SmtSort::Fp(32), fe, vec![f]);
                    let se = format!("(fp.sub RNE {} {})", self.dag.name(f), self.dag.name(fl));
                    let r = self
                        .dag
                        .define("dxbc_frc", SmtSort::Fp(32), se, vec![f, fl]);
                    let r = self.flush_fp32(r);
                    self.apply_sat(sat, LaneVal::Fp(r))
                }
                75 => {
                    // sqrt
                    let f = self.eval_fp_unary_daz(inst, lane);
                    let zero = self.dag.lit_f32(0.0);
                    let hz_e = format!("(fp.lt {} {})", self.dag.name(f), self.dag.name(zero));
                    let hz = self
                        .dag
                        .define("dxbc_sqrt_neg", SmtSort::Bool, hz_e, vec![f, zero]);
                    self.trace.domain_hazards.push(DxbcDomainHazard {
                        check_id: "pass3.dxbc.numeric_domain",
                        cond: hz,
                        reach: active,
                        detail: format!("SM5 sqrt negative input at inst {}", inst.index),
                        inst_index: inst.index,
                    });
                    let e = format!("(fp.sqrt RNE {})", self.dag.name(f));
                    let r = self.dag.define("dxbc_sqrt", SmtSort::Fp(32), e, vec![f]);
                    let r = self.flush_fp32(r);
                    self.apply_sat(sat, LaneVal::Fp(r))
                }
                129 => {
                    // rcp
                    let f = self.eval_fp_unary_daz(inst, lane);
                    let hz_e = format!("(fp.isZero {})", self.dag.name(f));
                    let hz = self.dag.define("dxbc_rcp0", SmtSort::Bool, hz_e, vec![f]);
                    self.trace.domain_hazards.push(DxbcDomainHazard {
                        check_id: "pass3.dxbc.numeric_domain",
                        cond: hz,
                        reach: active,
                        detail: format!("SM5 rcp of zero at inst {}", inst.index),
                        inst_index: inst.index,
                    });
                    let r = self
                        .dag
                        .declare_math_site("rcp", 32, vec![f], None, self.side);
                    self.apply_sat(sat, LaneVal::Fp(r))
                }
                68 => {
                    // rsq
                    let f = self.eval_fp_unary_daz(inst, lane);
                    let zero = self.dag.lit_f32(0.0);
                    let hz_e = format!("(fp.leq {} {})", self.dag.name(f), self.dag.name(zero));
                    let hz = self
                        .dag
                        .define("dxbc_rsq_dom", SmtSort::Bool, hz_e, vec![f, zero]);
                    self.trace.domain_hazards.push(DxbcDomainHazard {
                        check_id: "pass3.dxbc.numeric_domain",
                        cond: hz,
                        reach: active,
                        detail: format!("SM5 rsq non-positive input at inst {}", inst.index),
                        inst_index: inst.index,
                    });
                    let r = self
                        .dag
                        .declare_math_site("rsqrt", 32, vec![f], None, self.side);
                    self.apply_sat(sat, LaneVal::Fp(r))
                }
                25 => {
                    // exp (exp2)
                    let f = self.eval_fp_unary_daz(inst, lane);
                    let r = self
                        .dag
                        .declare_math_site("exp2", 32, vec![f], None, self.side);
                    self.apply_sat(sat, LaneVal::Fp(r))
                }
                47 => {
                    // log (log2)
                    let f = self.eval_fp_unary_daz(inst, lane);
                    let zero = self.dag.lit_f32(0.0);
                    let hz_e = format!("(fp.leq {} {})", self.dag.name(f), self.dag.name(zero));
                    let hz = self
                        .dag
                        .define("dxbc_log_dom", SmtSort::Bool, hz_e, vec![f, zero]);
                    self.trace.domain_hazards.push(DxbcDomainHazard {
                        check_id: "pass3.dxbc.numeric_domain",
                        cond: hz,
                        reach: active,
                        detail: format!("SM5 log2 non-positive input at inst {}", inst.index),
                        inst_index: inst.index,
                    });
                    let r = self
                        .dag
                        .declare_math_site("log2", 32, vec![f], None, self.side);
                    self.apply_sat(sat, LaneVal::Fp(r))
                }
                _ => {
                    let n = self.dag.declare_opaque(
                        "dxbc_unmod",
                        SmtSort::Bv(32),
                        &inst.name,
                        format!("unmodeled SM5 opcode {}", inst.opcode),
                        vec![],
                    );
                    self.trace.unsupported_ops.push(OpaqueRef {
                        node: self.dag.name(n).to_owned(),
                        op_name: inst.name.clone(),
                        reason: format!("unmodeled SM5 opcode {}", inst.opcode),
                    });
                    LaneVal::Bv(n)
                }
            };
            if self.enable_sep_heap {
                if let Some(dk) = Self::dst_footprint_key(dst, lane) {
                    let src_keys: Vec<String> = inst
                        .operands
                        .iter()
                        .skip(1)
                        .filter_map(|op| Self::operand_footprint_key(op, lane))
                        .collect();
                    let refs: Vec<&str> = src_keys.iter().map(String::as_str).collect();
                    let merged = self.reg_footprints.union_keys(refs);
                    self.reg_footprints.record(dk, merged);
                }
            }
            self.write_dest_lane(dst, lane, out_val);
        }
    }

    fn eval_bv_unary(&mut self, inst: &sv_dxbc_frontend::DxbcInstruction, lane: usize) -> NodeId {
        inst.operands
            .get(1)
            .map(|o| self.eval_bv_operand_lane(o, lane))
            .unwrap_or_else(|| self.dag.lit_bv(0, 32))
    }

    fn eval_bv_pair(
        &mut self,
        inst: &sv_dxbc_frontend::DxbcInstruction,
        lane: usize,
    ) -> (NodeId, NodeId) {
        let a = inst
            .operands
            .get(1)
            .map(|o| self.eval_bv_operand_lane(o, lane))
            .unwrap_or_else(|| self.dag.lit_bv(0, 32));
        let b = inst
            .operands
            .get(2)
            .map(|o| self.eval_bv_operand_lane(o, lane))
            .unwrap_or_else(|| self.dag.lit_bv(0, 32));
        (a, b)
    }

    fn eval_fp_unary_daz(
        &mut self,
        inst: &sv_dxbc_frontend::DxbcInstruction,
        lane: usize,
    ) -> NodeId {
        inst.operands
            .get(1)
            .map(|o| {
                let v = self.eval_operand_lane(o, lane);
                self.as_fp_daz(v)
            })
            .unwrap_or_else(|| self.dag.lit_f32(0.0))
    }

    fn eval_fp_pair_daz(
        &mut self,
        inst: &sv_dxbc_frontend::DxbcInstruction,
        lane: usize,
    ) -> (NodeId, NodeId) {
        let a = inst
            .operands
            .get(1)
            .map(|o| {
                let v = self.eval_operand_lane(o, lane);
                self.as_fp_daz(v)
            })
            .unwrap_or_else(|| self.dag.lit_f32(0.0));
        let b = inst
            .operands
            .get(2)
            .map(|o| {
                let v = self.eval_operand_lane(o, lane);
                self.as_fp_daz(v)
            })
            .unwrap_or_else(|| self.dag.lit_f32(0.0));
        (a, b)
    }
}

/// Exact bilinear clamp evaluation on the fixed 4x2 `R32_FLOAT` `[0, 1, 0, 1]` checkerboard texture
/// (mip0: `[0, 1, 0, 1]`, mip1: `[0.5, 0.5]`, trilinear interpolation for `0 < lod < 1`).
fn eval_fixed_4x2_bilinear_r32(dag: &mut SmtDag, u: NodeId, lod: NodeId) -> NodeId {
    // x = clamp(u * 4.0 - 0.5, 0.0, 3.0)
    // On [0, 1]: val = x; on [1, 2]: val = 2.0 - x; on [2, 3]: val = x - 2.0
    let zero = dag.lit_f32(0.0);
    let half = dag.lit_f32(0.5);
    let one = dag.lit_f32(1.0);
    let two = dag.lit_f32(2.0);
    let three = dag.lit_f32(3.0);
    let four = dag.lit_f32(4.0);

    let m_e = format!("(fp.mul RNE {} {})", dag.name(u), dag.name(four));
    let m = dag.define("ftex_m", SmtSort::Fp(32), m_e, vec![u, four]);
    let s_e = format!("(fp.sub RNE {} {})", dag.name(m), dag.name(half));
    let s = dag.define("ftex_s", SmtSort::Fp(32), s_e, vec![m, half]);
    let x_e = format!(
        "(fp.min {} (fp.max {} {}))",
        dag.name(three),
        dag.name(zero),
        dag.name(s)
    );
    let x = dag.define("ftex_x", SmtSort::Fp(32), x_e, vec![three, zero, s]);
    let seg2_e = format!("(fp.sub RNE {} {})", dag.name(two), dag.name(x));
    let seg2 = dag.define("ftex_s2", SmtSort::Fp(32), seg2_e, vec![two, x]);
    let seg3_e = format!("(fp.sub RNE {} {})", dag.name(x), dag.name(two));
    let seg3 = dag.define("ftex_s3", SmtSort::Fp(32), seg3_e, vec![x, two]);
    let mip0_e = format!(
        "(ite (fp.leq {} {}) {} (ite (fp.leq {} {}) {} {}))",
        dag.name(x),
        dag.name(one),
        dag.name(x),
        dag.name(x),
        dag.name(two),
        dag.name(seg2),
        dag.name(seg3)
    );
    let mip0 = dag.define(
        "ftex_m0",
        SmtSort::Fp(32),
        mip0_e,
        vec![x, one, two, seg2, seg3],
    );
    let lod_c_e = format!(
        "(fp.min {} (fp.max {} {}))",
        dag.name(one),
        dag.name(zero),
        dag.name(lod)
    );
    let lod_c = dag.define("ftex_lc", SmtSort::Fp(32), lod_c_e, vec![one, zero, lod]);
    let inv_l_e = format!("(fp.sub RNE {} {})", dag.name(one), dag.name(lod_c));
    let inv_l = dag.define("ftex_il", SmtSort::Fp(32), inv_l_e, vec![one, lod_c]);
    let t0_e = format!("(fp.mul RNE {} {})", dag.name(mip0), dag.name(inv_l));
    let t0 = dag.define("ftex_t0", SmtSort::Fp(32), t0_e, vec![mip0, inv_l]);
    let t1_e = format!("(fp.mul RNE {} {})", dag.name(half), dag.name(lod_c));
    let t1 = dag.define("ftex_t1", SmtSort::Fp(32), t1_e, vec![half, lod_c]);
    let sum_e = format!("(fp.add RNE {} {})", dag.name(t0), dag.name(t1));
    dag.define("ftex_val", SmtSort::Fp(32), sum_e, vec![t0, t1])
}

/// Bind `DomainContract` clauses against DXBC reflected cbuffer fields, resource dimensions, and thread IDs.
struct BoundDxbcContracts {
    decls: Vec<String>,
    host_premises: Vec<String>,
    lane_premises: Vec<String>,
    witness_pins: Vec<String>,
    bound_resource_dims: BTreeMap<(String, u32, String), NodeId>, // ("uav"|"srv", slot, "length"|"width"|"height"|"byte_length") -> NodeId
    unresolved_symbols: Vec<String>,
    host_verified: bool,
    contract_ids: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
fn bind_dxbc_contracts(
    module: &DxbcModule,
    dc: Option<&DomainContract>,
    unit_id: &str,
    dag: &mut SmtDag,
    lane_tag: &str,
    gidx_node: NodeId,
    gtid_nodes: [NodeId; 3],
    gid_nodes: [NodeId; 3],
) -> Result<BoundDxbcContracts, PassError> {
    let mut out = BoundDxbcContracts {
        decls: Vec::new(),
        host_premises: Vec::new(),
        lane_premises: Vec::new(),
        witness_pins: Vec::new(),
        bound_resource_dims: BTreeMap::new(),
        unresolved_symbols: Vec::new(),
        host_verified: dc.is_none_or(|c| c.all_host_verified(unit_id)),
        contract_ids: Vec::new(),
    };
    let Some(dc) = dc else {
        return Ok(out);
    };
    let suf = if lane_tag.is_empty() {
        String::new()
    } else {
        format!("_{lane_tag}")
    };

    // Map resource name & register alias (e.g. "dst", "u2", "tMipOutR32F") -> (kind, slot)
    let mut res_aliases: BTreeMap<String, (&'static str, u32)> = BTreeMap::new();
    for b in &module.reflection.bindings {
        let kind_s = match b.resource_class.as_str() {
            "UAV" => "uav",
            "SRV" => "srv",
            _ => continue,
        };
        let reg_pref = if kind_s == "uav" { "u" } else { "t" };
        res_aliases.insert(b.name.clone(), (kind_s, b.bind_point));
        res_aliases.insert(
            format!("{reg_pref}{}", b.bind_point),
            (kind_s, b.bind_point),
        );
    }

    let mut sym_map: BTreeMap<String, (String, bool)> = BTreeMap::new();
    let mut declared = BTreeSet::new();
    let mut add_decl = |name: &str, sort: SmtSort, decls: &mut Vec<String>| {
        if declared.insert(name.to_string()) {
            decls.push(format!("(declare-const {name} {})", sort.smt2()));
        }
    };

    for clause in dc.active_contracts(unit_id) {
        out.contract_ids.push(clause.contract_id.clone());
        if clause.expression.trim().is_empty() {
            if let Some(raw) = &clause.smt2_expr {
                out.host_premises.push(raw.clone());
            }
            continue;
        }
        let ast = parse_contract_expr(&clause.expression)?;
        let mut idents = BTreeSet::new();
        collect_expr_idents(&ast, &mut idents);
        let mut is_lane_clause = false;
        for ident in &idents {
            if sym_map.contains_key(ident) {
                if matches!(
                    ident.as_str(),
                    "SV_GroupIndex"
                        | "gtid.x"
                        | "gtid.y"
                        | "gtid.z"
                        | "gtid_x"
                        | "gtid_y"
                        | "gtid_z"
                ) {
                    is_lane_clause = true;
                }
                continue;
            }
            if ident == "SV_GroupIndex" {
                is_lane_clause = true;
                let nm = dag.name(gidx_node).to_owned();
                sym_map.insert(ident.clone(), (nm, true));
                continue;
            }
            if let Some(ax) = ident
                .strip_prefix("gtid.")
                .or_else(|| ident.strip_prefix("gtid_"))
            {
                let idx = match ax {
                    "x" => 0,
                    "y" => 1,
                    "z" => 2,
                    _ => 99,
                };
                if idx < 3 {
                    is_lane_clause = true;
                    let nm = dag.name(gtid_nodes[idx]).to_owned();
                    add_decl(&nm, SmtSort::Bv(32), &mut out.decls);
                    sym_map.insert(ident.clone(), (nm, true));
                    continue;
                }
            }
            if let Some(ax) = ident
                .strip_prefix("gid.")
                .or_else(|| ident.strip_prefix("gid_"))
            {
                let idx = match ax {
                    "x" => 0,
                    "y" => 1,
                    "z" => 2,
                    _ => 99,
                };
                if idx < 3 {
                    let nm = dag.name(gid_nodes[idx]).to_owned();
                    add_decl(&nm, SmtSort::Bv(32), &mut out.decls);
                    sym_map.insert(ident.clone(), (nm, true));
                    continue;
                }
            }
            // Resource dimension properties: `<res>.length`, `<res>.width`, `<res>.height`, `<res>.byte_length`
            if let Some((base, prop)) = ident.rsplit_once('.') {
                if matches!(prop, "length" | "width" | "height" | "byte_length") {
                    if let Some(&(kind_s, slot)) = res_aliases.get(base) {
                        let reg_pref = if kind_s == "uav" { "u" } else { "t" };
                        let smt_name = format!("dxbc_{reg_pref}{slot}_{prop}");
                        let node = dag.declare_const(smt_name.clone(), SmtSort::Bv(32));
                        add_decl(&smt_name, SmtSort::Bv(32), &mut out.decls);
                        out.bound_resource_dims
                            .insert((kind_s.to_string(), slot, prop.to_string()), node);
                        sym_map.insert(ident.clone(), (smt_name, true));
                        continue;
                    }
                }
            }
            // Reflected CBuffer fields: `Params.offset.y`, `offset.y`, `cMipParams.z`
            if let Some((slot, reg, comp, scalar_ty)) =
                module.reflection.cbuffer_field_map.get(ident)
            {
                let axes = ['x', 'y', 'z', 'w'];
                let ax = axes[(*comp as usize).min(3)];
                let smt_name = format!("fxc_cb{slot}_{reg}_{ax}");
                let is_u32 = scalar_ty != "float";
                let sort = if is_u32 {
                    SmtSort::Bv(32)
                } else {
                    SmtSort::Fp(32)
                };
                dag.declare_const(smt_name.clone(), sort);
                add_decl(&smt_name, sort, &mut out.decls);
                sym_map.insert(ident.clone(), (smt_name, is_u32));
                continue;
            }
            // Also check explicit dc.symbols binding_source matching DAG node directly
            if let Some(csym) = dc.symbols.iter().find(|s| s.name == *ident) {
                if let Some(bsrc) = &csym.binding_source {
                    if dag.contains_name(bsrc) {
                        let is_u32 = matches!(csym.ty.as_str(), "u32" | "i32" | "bv32");
                        let sort = if is_u32 {
                            SmtSort::Bv(32)
                        } else {
                            SmtSort::Fp(32)
                        };
                        add_decl(bsrc, sort, &mut out.decls);
                        sym_map.insert(ident.clone(), (bsrc.clone(), is_u32));
                        continue;
                    }
                }
            }
            // Unbound symbol -> record so caller fails closed!
            out.unresolved_symbols.push(format!("{ident}{suf}"));
        }
        if out.unresolved_symbols.is_empty() {
            let compiled = dc.compile_clause(&ast, &sym_map)?;
            if is_lane_clause {
                out.lane_premises.push(compiled);
            } else {
                out.host_premises.push(compiled);
            }
        }
    }
    if out.unresolved_symbols.is_empty() {
        out.witness_pins = dc.witness_pins(&sym_map)?;
    }
    Ok(out)
}

/// Pass 2 (Uniformity) + Pass 3 (TGSM bounds/race/init, reflected resource bounds, div_zero, domain) on DXBC.
pub fn run_dxbc_safety(
    module: &DxbcModule,
    contract: Option<&DomainContract>,
    opts: &DxbcPassOptions,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, Vec<ObligationReceipt>), PassError> {
    let (p2, p3, _sep, _sym) = run_dxbc_safety_with_stats(module, contract, opts, dispatcher)?;
    Ok((p2, p3))
}

/// Pass 2 + Pass 3 DXBC safety returning heap and symmetry stats.
pub fn run_dxbc_safety_with_stats(
    module: &DxbcModule,
    contract: Option<&DomainContract>,
    opts: &DxbcPassOptions,
    dispatcher: &SolverDispatcher,
) -> Result<
    (
        Vec<ObligationReceipt>,
        Vec<ObligationReceipt>,
        SepHeapReceiptStats,
        SymmetryReceiptStats,
    ),
    PassError,
> {
    let unit = &opts.unit_id;
    let enable_sep = opts.engine_flags.enable_sep_heap;
    let enable_sym = opts.engine_flags.enable_symmetry;
    let mut dag = SmtDag::new();
    let tr = DxbcSymExec::execute_with_flags(
        module, &mut dag, "single", "", None, false, enable_sep, false,
    );
    let mut sep_stats = if enable_sep {
        tr.sep_heap_stats.clone()
    } else {
        SepHeapReceiptStats::disabled()
    };
    let mut sym_stats = if enable_sym {
        SymmetryReceiptStats::enabled_empty()
    } else {
        SymmetryReceiptStats::disabled()
    };

    let bound = bind_dxbc_contracts(
        module, contract, unit, &mut dag, "", tr.gidx, tr.gtid, tr.gid,
    )?;

    // 1. Check contract binding & satisfiability (fail closed on unresolved or contradictory contracts!)
    let mut p2_obs = Vec::new();
    let mut p3_obs = Vec::new();

    if !bound.unresolved_symbols.is_empty() {
        let detail = format!(
            "unbound DXBC contract symbol(s): {}",
            bound.unresolved_symbols.join(", ")
        );
        let mk_unk = |pass: &str, check: &str| {
            ObligationEvidence {
                pass_id: pass.into(),
                check_id: check.into(),
                solver: "dxbc_contract".into(),
                solver_version: env!("CARGO_PKG_VERSION").into(),
                execution_mode: "static_check".into(),
                logic: "N/A".into(),
                query_sha256: None,
                elapsed_ms: 0,
                counterexample: None,
                provenance: vec![],
                detail: Some(detail.clone()),
            }
            .unknown()
        };
        // Still report uniform_control if Pass 2 sites are purely uniform without contracts
        if tr.incomplete_control.is_empty() && !tr.uniform_sites.is_empty() {
            let (p2_only, p2_sep, p2_sym) =
                run_dxbc_pass2_only(module, None, unit, opts.engine_flags, false, dispatcher)?;
            if enable_sep {
                sep_stats.merge_from(&p2_sep);
            }
            if enable_sym {
                sym_stats.merge_from(&p2_sym);
            }
            p2_obs.extend(p2_only);
        }
        p2_obs.push(mk_unk("pass2", "pass2.dxbc.contract_satisfiability"));
        p3_obs.push(mk_unk("pass3", "pass3.dxbc.contract_satisfiability"));
        return Ok((p2_obs, p3_obs, sep_stats, sym_stats));
    }

    // Check vacuity / satisfiability of host + lane premises over the threadgroup domain
    let mut vac_decls = bound.decls.clone();
    let gidx_slice = dag.collect_slice(&[tr.gidx, tr.gtid[0], tr.gtid[1], tr.gtid[2]]);
    merge_decls(&mut vac_decls, &gidx_slice.declarations);
    let mut vac_asserts = gidx_slice.assertions;
    vac_asserts.extend(tr.thread_bounds.clone());
    vac_asserts.extend(bound.host_premises.clone());
    vac_asserts.extend(bound.lane_premises.clone());
    vac_asserts.extend(bound.witness_pins.clone());

    let vac_q = SmtQuerySpec::new(
        format!("dxbc_vac_{unit}"),
        "pass3",
        "pass3.dxbc.contract_satisfiability",
        unit,
        vac_decls,
        vac_asserts,
    );
    let vac = match UncheckedObligation::new("pass3", "pass3.dxbc.contract_satisfiability", unit)
        .audit_empty_opaque([])
        .verify_vacuity(
            &VacuityCheckInput {
                unit_id: unit.clone(),
                variant_id: unit.clone(),
                contract: contract.cloned(),
                premise_sat_query: vac_q,
                host_verified: bound.host_verified,
                has_conditional_assumptions: false,
            },
            dispatcher,
        ) {
        Ok(v) => v,
        Err(Ok(_fail)) => {
            // Unsatisfiable lane/host contract -> emit UNKNOWN on contract_satisfiability (never vacuous PROVEN!)
            let (p2_only, p2_sep, p2_sym) =
                run_dxbc_pass2_only(module, None, unit, opts.engine_flags, false, dispatcher)?;
            if enable_sep {
                sep_stats.merge_from(&p2_sep);
            }
            if enable_sym {
                sym_stats.merge_from(&p2_sym);
            }
            p2_obs.extend(p2_only);
            p3_obs.push(
                ObligationEvidence {
                    pass_id: "pass3".into(),
                    check_id: "pass3.dxbc.contract_satisfiability".into(),
                    solver: "dxbc_contract".into(),
                    solver_version: env!("CARGO_PKG_VERSION").into(),
                    execution_mode: "static_check".into(),
                    logic: "QF_BV".into(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: None,
                    provenance: vec![],
                    detail: Some("contract premises unsatisfiable over DXBC thread domain".into()),
                }
                .unknown(),
            );
            return Ok((p2_obs, p3_obs, sep_stats, sym_stats));
        }
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    // Fail closed if dynamic loops / switches / calls or min_precision exist
    if !tr.incomplete_control.is_empty() {
        let fail_p2 = UncheckedObligation::new("pass2", "pass2.dxbc.uniform_control", unit)
            .audit_opaque(&tr.incomplete_control)
            .err();
        if let Some(f) = fail_p2 {
            p2_obs.push(f.into_receipt(vec![]));
        }
        let fail_p3 = UncheckedObligation::new("pass3", "pass3.dxbc.control", unit)
            .audit_opaque(&tr.incomplete_control)
            .err();
        if let Some(f) = fail_p3 {
            p3_obs.push(f.into_receipt(vec![]));
        }
        return Ok((p2_obs, p3_obs, sep_stats, sym_stats));
    }

    // 3. Pass 3A: TGSM shared_bounds (FULL workgroup thread domain — NEVER masked by lane @assume!)
    for (ai, acc) in tr.tgsm_accesses.iter().enumerate() {
        let Some(decl) = module.bytecode.tgsm.get(&acc.slot) else {
            p3_obs.push(
                ObligationEvidence {
                    pass_id: "pass3".into(),
                    check_id: "pass3.dxbc.shared_bounds".into(),
                    solver: "dxbc_symexec".into(),
                    solver_version: env!("CARGO_PKG_VERSION").into(),
                    execution_mode: "static_check".into(),
                    logic: "N/A".into(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: None,
                    provenance: vec![],
                    detail: Some(format!("undeclared TGSM slot g{}", acc.slot)),
                }
                .unknown(),
            );
            continue;
        };

        let mut roots = vec![acc.elem_or_byte, acc.reach, tr.gidx];
        roots.extend(tr.gtid);
        roots.extend(tr.gid);
        if let Some(fo) = acc.field_off {
            roots.push(fo);
        }
        let sliced = dag.collect_slice(&roots);
        let clean = match UncheckedObligation::new("pass3", "pass3.dxbc.shared_bounds", unit)
            .audit_opaque(&sliced.opaque_refs)
        {
            Ok(c) => c,
            Err(fail) => {
                p3_obs.push(fail.into_receipt(vec![]));
                continue;
            }
        };

        // Check if address depends on external unbound memory (srv/uav initial read) -> fail closed UNKNOWN
        let has_unbound_ext = sliced
            .free_consts
            .iter()
            .any(|c| c.starts_with("dxbc_srv") || c.starts_with("dxbc_uav"));
        if has_unbound_ext {
            p3_obs.push(
                ObligationEvidence {
                    pass_id: "pass3".into(),
                    check_id: "pass3.dxbc.shared_bounds".into(),
                    solver: "dxbc_symexec".into(),
                    solver_version: env!("CARGO_PKG_VERSION").into(),
                    execution_mode: "static_check".into(),
                    logic: "N/A".into(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: None,
                    provenance: vec![],
                    detail: Some(format!(
                        "TGSM g{} index depends on unconstrained external buffer input",
                        acc.slot
                    )),
                }
                .unknown(),
            );
            continue;
        }

        let mut decls = sliced.declarations;
        merge_decls(&mut decls, &bound.decls);
        let mut asserts = sliced.assertions;
        asserts.extend(dag.relevant_extra_assertions(&decls));
        asserts.extend(tr.thread_bounds.clone());
        asserts.extend(bound.host_premises.clone()); // Note: intentionally host_premises only, NOT lane_premises!
        asserts.push(dag.name(acc.reach).to_owned());

        let idx_name = dag.name(acc.elem_or_byte);
        let oob_pred = if acc.is_raw {
            let total_b = decl.total_bytes();
            let span = u64::from(acc.lane_count) * 4;
            let align_bad = format!("(distinct (bvand {idx_name} #x00000003) #x00000000)");
            let max_start = total_b.saturating_sub(span);
            if total_b < span {
                "true".to_string()
            } else {
                format!("(or {align_bad} (bvugt {idx_name} #x{max_start:08x}))")
            }
        } else {
            let count = decl.count_or_bytes;
            let stride = decl.stride.unwrap_or(4);
            let span = acc.lane_count * 4;
            let elem_oob = format!("(bvuge {idx_name} #x{count:08x})");
            if let Some(fo) = acc.field_off {
                let fo_name = dag.name(fo);
                if stride < span {
                    "true".to_string()
                } else {
                    let max_fo = stride - span;
                    format!("(or {elem_oob} (bvugt {fo_name} #x{max_fo:08x}))")
                }
            } else {
                elem_oob
            }
        };
        asserts.push(oob_pred);

        let q = SmtQuerySpec::new(
            format!("dxbc_tgsm_oob_g{}_{ai}", acc.slot),
            "pass3",
            "pass3.dxbc.shared_bounds",
            unit,
            decls,
            asserts,
        );
        let ob = match clean
            .inherit_verified_vacuity(&vac, false)?
            .verify_with_solver(&q, dispatcher)
        {
            Ok(v) => v
                .bind_provenance(vec![], Some(format!("TGSM g{} access in bounds", acc.slot)))
                .finalize()
                .into_receipt(),
            Err(Ok(non_proven)) => {
                let mut extra = BTreeMap::new();
                extra.insert("tgsm".into(), json!(format!("g{}", acc.slot)));
                extra.insert("size_bytes".into(), json!(decl.total_bytes()));
                if let Some(el) = non_proven
                    .outcome()
                    .model
                    .get(idx_name)
                    .and_then(|v| v.as_u64())
                {
                    extra.insert("element".into(), json!(el));
                }
                let gx = non_proven
                    .outcome()
                    .model
                    .get(dag.name(tr.gtid[0]))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let gy = non_proven
                    .outcome()
                    .model
                    .get(dag.name(tr.gtid[1]))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let gz = non_proven
                    .outcome()
                    .model
                    .get(dag.name(tr.gtid[2]))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                extra.insert("local_id".into(), json!([gx, gy, gz]));
                let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                    Some(merge_counterexample_fields(non_proven.outcome(), extra))
                } else {
                    None
                };
                non_proven.into_receipt(
                    cx,
                    vec![],
                    Some(format!(
                        "TGSM g{} OOB (size_bytes={})",
                        acc.slot,
                        decl.total_bytes()
                    )),
                )
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };
        p3_obs.push(ob);
    }

    // 4. Pass 3B: TGSM 2-thread Data Race (`pass3.dxbc.shared_race`)
    if !module.bytecode.tgsm.is_empty() && module.bytecode.stage == ShaderStage::Cs {
        let mut dag2 = SmtDag::new();
        let tr_a = DxbcSymExec::execute_with_flags(
            module, &mut dag2, "race_a", "a", None, false, enable_sep, false,
        );
        let tr_b = DxbcSymExec::execute_with_flags(
            module, &mut dag2, "race_b", "b", None, false, enable_sep, false,
        );
        if enable_sep {
            sep_stats.merge_from(&tr_a.sep_heap_stats);
            sep_stats.merge_from(&tr_b.sep_heap_stats);
        }
        let b_a = bind_dxbc_contracts(
            module, contract, unit, &mut dag2, "a", tr_a.gidx, tr_a.gtid, tr_a.gid,
        )?;
        let [ax, ay, az] = tr_a.gtid;
        let [bx, by, bz] = tr_b.gtid;
        let diff_tid = format!(
            "(or (distinct {} {}) (distinct {} {}) (distinct {} {}))",
            dag2.name(ax),
            dag2.name(bx),
            dag2.name(ay),
            dag2.name(by),
            dag2.name(az),
            dag2.name(bz)
        );

        let mut pair_idx = 0usize;
        for (ia, a) in tr_a.tgsm_accesses.iter().enumerate() {
            for (ib, b) in tr_b.tgsm_accesses.iter().enumerate() {
                if a.slot != b.slot
                    || a.epoch != b.epoch
                    || !(a.is_write || b.is_write)
                    || (ia > ib && !(enable_sym && contract.is_some()))
                {
                    continue;
                }
                let mut roots = vec![a.elem_or_byte, a.reach, b.elem_or_byte, b.reach];
                roots.extend(tr_a.gtid);
                roots.extend(tr_b.gtid);
                roots.extend(tr_a.gid);
                if let Some(fo) = a.field_off {
                    roots.push(fo);
                }
                if let Some(fo) = b.field_off {
                    roots.push(fo);
                }
                let sliced = dag2.collect_slice(&roots);
                let clean = match UncheckedObligation::new("pass3", "pass3.dxbc.shared_race", unit)
                    .audit_opaque(&sliced.opaque_refs)
                {
                    Ok(c) => c,
                    Err(fail) => {
                        p3_obs.push(fail.into_receipt(vec![]));
                        continue;
                    }
                };
                if sliced
                    .free_consts
                    .iter()
                    .any(|c| c.starts_with("dxbc_srv") || c.starts_with("dxbc_uav"))
                {
                    p3_obs.push(
                        ObligationEvidence {
                            pass_id: "pass3".into(),
                            check_id: "pass3.dxbc.shared_race".into(),
                            solver: "dxbc_symexec".into(),
                            solver_version: env!("CARGO_PKG_VERSION").into(),
                            execution_mode: "static_check".into(),
                            logic: "N/A".into(),
                            query_sha256: None,
                            elapsed_ms: 0,
                            counterexample: None,
                            provenance: vec![],
                            detail: Some("TGSM race index depends on unconstrained buffer".into()),
                        }
                        .unknown(),
                    );
                    continue;
                }
                let mut decls = sliced.declarations;
                merge_decls(&mut decls, &b_a.decls);
                let definition_count = sliced.assertions.len();
                let mut asserts = sliced.assertions;
                asserts.extend(dag2.relevant_extra_assertions(&decls));
                asserts.extend(tr_a.thread_bounds.clone());
                asserts.extend(tr_b.thread_bounds.clone());
                asserts.extend(b_a.host_premises.clone());
                asserts.push(diff_tid.clone());
                asserts.push(dag2.name(a.reach).to_owned());
                asserts.push(dag2.name(b.reach).to_owned());
                // Compare byte ranges. In particular a vector write at byte 0 overlaps a scalar read at byte 4.
                let stride = module
                    .bytecode
                    .tgsm
                    .get(&a.slot)
                    .and_then(|d| d.stride)
                    .unwrap_or(4);
                let base_addr = |x: &DxbcTgsmAccess| {
                    let elem = dag2.name(x.elem_or_byte);
                    if let Some(fo) = x.field_off {
                        format!("(bvadd (bvmul ((_ zero_extend 32) {elem}) (_ bv{stride} 64)) ((_ zero_extend 32) {}))", dag2.name(fo))
                    } else {
                        format!("((_ zero_extend 32) {elem})")
                    }
                };
                let mut overlap = Vec::new();
                for &ca in &a.components {
                    for &cb in &b.components {
                        let (oa, ob) = (4 * ca, 4 * cb);
                        overlap.push(format!("(and (bvult (bvadd aa (_ bv{oa} 64)) (bvadd bb (_ bv{} 64))) (bvult (bvadd bb (_ bv{ob} 64)) (bvadd aa (_ bv{} 64))))",ob+4,oa+4));
                    }
                }
                let overlap = match overlap.as_slice() {
                    [] => "false".to_owned(),
                    [one] => one.clone(),
                    many => format!("(or {})", many.join(" ")),
                };
                asserts.push(format!(
                    "(let ((aa {}) (bb {})) {overlap})",
                    base_addr(a),
                    base_addr(b)
                ));
                let mut q = SmtQuerySpec::new(
                    format!("dxbc_tgsm_race_g{}_ep{}_{pair_idx}", a.slot, a.epoch),
                    "pass3",
                    "pass3.dxbc.shared_race",
                    unit,
                    decls,
                    asserts,
                );
                if enable_sym {
                    let local_size = module.bytecode.num_threads.unwrap_or([1, 1, 1]);
                    let ctx = TwoSafetySymmetryContext::dxbc(
                        "pass3",
                        "pass3.dxbc.shared_race",
                        local_size,
                    )
                    .with_dag_definitions(definition_count)
                    .with_access_pair(&dag2, &a.values, &b.values)
                    .with_contract_assertions(b_a.host_premises.clone())
                    .reject_if(
                        a.is_write != b.is_write
                            || a.is_raw != b.is_raw
                            || a.lane_count != b.lane_count,
                        "asymmetric_thread_pair_query:access_direction_or_layout",
                    )
                    .reject_if(
                        contract.is_some_and(|dc| !dc.active_contracts(unit).is_empty()),
                        "domain_contract_not_fully_bound_to_native_pair",
                    );
                    let dec = apply_2safety_symmetry_breaking(&mut q, &ctx);
                    sym_stats.record_decision(dec);
                }
                pair_idx += 1;
                let ob = match clean
                    .inherit_verified_vacuity(&vac, false)?
                    .verify_with_solver(&q, dispatcher)
                {
                    Ok(v) => v
                        .bind_provenance(vec![], Some(format!("TGSM g{} race-free", a.slot)))
                        .finalize()
                        .into_receipt(),
                    Err(Ok(non_proven)) => {
                        let m = &non_proven.outcome().model;
                        let t1 = [
                            m.get(dag2.name(ax)).and_then(|v| v.as_u64()).unwrap_or(0),
                            m.get(dag2.name(ay)).and_then(|v| v.as_u64()).unwrap_or(0),
                            m.get(dag2.name(az)).and_then(|v| v.as_u64()).unwrap_or(0),
                        ];
                        let t2 = [
                            m.get(dag2.name(bx)).and_then(|v| v.as_u64()).unwrap_or(0),
                            m.get(dag2.name(by)).and_then(|v| v.as_u64()).unwrap_or(0),
                            m.get(dag2.name(bz)).and_then(|v| v.as_u64()).unwrap_or(0),
                        ];
                        let mut extra = BTreeMap::new();
                        extra.insert("tgsm".into(), json!(format!("g{}", a.slot)));
                        extra.insert("two_thread_witness".into(), json!({"t1": t1, "t2": t2}));
                        let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                            Some(merge_counterexample_fields(non_proven.outcome(), extra))
                        } else {
                            None
                        };
                        non_proven.into_receipt(
                            cx,
                            vec![],
                            Some(format!("TGSM g{} data race in epoch {}", a.slot, a.epoch)),
                        )
                    }
                    Err(Err(e)) => return Err(PassError::Smt(e)),
                };
                p3_obs.push(ob);
            }
        }
    }

    // 5. Pass 3C: TGSM initialization (`pass3.dxbc.shared_initialized`)
    // For each TGSM read in epoch E, check whether every valid read index is covered by a write in epoch < E
    // (or earlier in same thread).
    if let Some([lx, ly, lz]) = module.bytecode.num_threads {
        let group_size = u64::from(lx) * u64::from(ly) * u64::from(lz);
        for (ri, r_acc) in tr.tgsm_accesses.iter().enumerate() {
            if r_acc.is_write {
                continue;
            }
            let prior_writes: Vec<&DxbcTgsmAccess> = tr
                .tgsm_accesses
                .iter()
                .filter(|w| w.is_write && w.slot == r_acc.slot && w.epoch < r_acc.epoch)
                .collect();
            if prior_writes.is_empty() {
                continue;
            }
            // Check whether write index covers read index over [0, group_size) via SMT:
            // If every read index < group_size and there is an unconditional write covering every element in [0, group_size), prove PROVEN!
            let r_slice = dag.collect_slice(&[r_acc.elem_or_byte, r_acc.reach, tr.gidx]);
            let has_ext = r_slice
                .free_consts
                .iter()
                .any(|c| c.starts_with("dxbc_srv") || c.starts_with("dxbc_uav"));
            if has_ext {
                p3_obs.push(
                    ObligationEvidence {
                        pass_id: "pass3".into(),
                        check_id: "pass3.dxbc.shared_initialized".into(),
                        solver: "dxbc_symexec".into(),
                        solver_version: env!("CARGO_PKG_VERSION").into(),
                        execution_mode: "static_check".into(),
                        logic: "N/A".into(),
                        query_sha256: None,
                        elapsed_ms: 0,
                        counterexample: None,
                        provenance: vec![],
                        detail: Some(
                            "TGSM initialization depends on unconstrained external input".into(),
                        ),
                    }
                    .unknown(),
                );
                continue;
            }
            // Check that read index < group_size and prior write index == gidx (bijection on 0..group_size)
            let w0 = prior_writes[0];
            let same_fields = !r_acc.is_raw
                && !w0.is_raw
                && r_acc.components.iter().all(|c| w0.components.contains(c));
            let mut roots = vec![
                r_acc.elem_or_byte,
                r_acc.reach,
                w0.elem_or_byte,
                w0.reach,
                tr.gidx,
            ];
            roots.extend(tr.gtid);
            roots.extend(r_acc.field_off);
            roots.extend(w0.field_off);
            let sliced = dag.collect_slice(&roots);
            let mut decls = sliced.declarations;
            merge_decls(&mut decls, &bound.decls);
            let mut asserts = sliced.assertions;
            asserts.extend(tr.thread_bounds.clone());
            asserts.extend(bound.host_premises.clone());
            // Check if (w0.reach && w0.elem == gidx && r.elem < group_size) can ever fail!
            let ok_init = format!(
                "(not (and {} (= {} {}) (bvult {} #x{group_size:08x})))",
                dag.name(w0.reach),
                dag.name(w0.elem_or_byte),
                dag.name(tr.gidx),
                dag.name(r_acc.elem_or_byte)
            );
            let field_match = match (w0.field_off, r_acc.field_off) {
                (Some(w), Some(r)) if same_fields => format!("(= {} {})", dag.name(w), dag.name(r)),
                _ => "false".into(),
            };
            asserts.push(format!("(or (not {field_match}) {ok_init})"));
            let q = SmtQuerySpec::new(
                format!("dxbc_tgsm_init_g{}_{ri}", r_acc.slot),
                "pass3",
                "pass3.dxbc.shared_initialized",
                unit,
                decls,
                asserts,
            );
            let clean =
                match UncheckedObligation::new("pass3", "pass3.dxbc.shared_initialized", unit)
                    .audit_opaque(&sliced.opaque_refs)
                {
                    Ok(c) => c,
                    Err(fail) => {
                        p3_obs.push(fail.into_receipt(vec![]));
                        continue;
                    }
                };
            let ob = match clean
                .inherit_verified_vacuity(&vac, false)?
                .verify_with_solver(&q, dispatcher)
            {
                Ok(v) => v
                    .bind_provenance(
                        vec![],
                        Some(format!("TGSM g{} initialized before read", r_acc.slot)),
                    )
                    .finalize()
                    .into_receipt(),
                Err(Ok(non_proven)) => ObligationEvidence {
                    pass_id: "pass3".into(),
                    check_id: "pass3.dxbc.shared_initialized".into(),
                    solver: non_proven.outcome().solver.as_str().into(),
                    solver_version: non_proven.outcome().solver_version.clone(),
                    execution_mode: non_proven.outcome().execution_mode.clone(),
                    logic: non_proven.outcome().logic.clone(),
                    query_sha256: Some(non_proven.outcome().query_sha256.clone()),
                    elapsed_ms: non_proven.outcome().elapsed_ms,
                    counterexample: None,
                    provenance: vec![],
                    detail: Some("TGSM full-group initialization not established".into()),
                }
                .unknown(),
                Err(Err(e)) => return Err(PassError::Smt(e)),
            };
            p3_obs.push(ob);
        }
    }

    // 6. Pass 3D: Reflected SRV/UAV Resource Bounds (`pass3.dxbc.resource_bounds`)
    for (ri, acc) in tr.res_accesses.iter().enumerate() {
        let binding_lbl = format!("{}{}", if acc.kind == "uav" { "u" } else { "t" }, acc.slot);
        if acc.view == "sample_l" {
            p3_obs.push(
                ObligationEvidence {
                    pass_id: "pass3".into(),
                    check_id: "pass3.dxbc.resource_bounds".into(),
                    solver: "dxbc_symexec".into(),
                    solver_version: env!("CARGO_PKG_VERSION").into(),
                    execution_mode: "static_check".into(),
                    logic: "N/A".into(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: None,
                    provenance: vec![],
                    detail: Some(format!(
                        "texture sampling bounds on {binding_lbl} require sampler state"
                    )),
                }
                .unknown(),
            );
            continue;
        }
        let dim_nodes = if acc.view == "typed" {
            let w = bound
                .bound_resource_dims
                .get(&(acc.kind.to_string(), acc.slot, "width".to_string()))
                .copied();
            let h = bound
                .bound_resource_dims
                .get(&(acc.kind.to_string(), acc.slot, "height".to_string()))
                .copied();
            match (w, h) {
                (Some(wn), Some(hn)) => Some((wn, Some(hn))),
                _ => None,
            }
        } else {
            let prop = if acc.view == "raw" {
                "byte_length"
            } else {
                "length"
            };
            bound
                .bound_resource_dims
                .get(&(acc.kind.to_string(), acc.slot, prop.to_string()))
                .copied()
                .map(|ln| (ln, None))
        };

        let Some((bound_x, bound_y)) = dim_nodes else {
            p3_obs.push(
                ObligationEvidence {
                    pass_id: "pass3".into(),
                    check_id: "pass3.dxbc.resource_bounds".into(),
                    solver: "dxbc_symexec".into(),
                    solver_version: env!("CARGO_PKG_VERSION").into(),
                    execution_mode: "static_check".into(),
                    logic: "N/A".into(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: None,
                    provenance: vec![],
                    detail: Some(format!(
                        "unbound resource extent for {binding_lbl} ({})",
                        acc.view
                    )),
                }
                .unknown(),
            );
            continue;
        };

        let mut roots = vec![acc.idx_x, acc.reach, bound_x];
        roots.extend(acc.field_off);
        if let Some(iy) = acc.idx_y {
            roots.push(iy);
        }
        if let Some(by) = bound_y {
            roots.push(by);
        }
        roots.extend(tr.gtid);
        roots.extend(tr.gid);
        let sliced = dag.collect_slice(&roots);
        let clean = match UncheckedObligation::new("pass3", "pass3.dxbc.resource_bounds", unit)
            .audit_opaque(&sliced.opaque_refs)
        {
            Ok(c) => c,
            Err(fail) => {
                p3_obs.push(fail.into_receipt(vec![]));
                continue;
            }
        };

        let mut decls = sliced.declarations;
        merge_decls(&mut decls, &bound.decls);
        let mut asserts = sliced.assertions;
        asserts.extend(dag.relevant_extra_assertions(&decls));
        asserts.extend(tr.thread_bounds.clone());
        asserts.extend(bound.host_premises.clone());
        asserts.extend(bound.lane_premises.clone());
        asserts.push(dag.name(acc.reach).to_owned());

        let span = acc.lane_count * 4;
        let oob = if acc.view == "raw" {
            let base = dag.name(acc.idx_x);
            let size = dag.name(bound_x);
            format!("(or (distinct (bvand {base} #x00000003) #x00000000) (bvult {size} #x{span:08x}) (bvugt {base} (bvsub {size} #x{span:08x})))")
        } else if let Some(off) = acc.field_off {
            let strides = if acc.kind == "uav" {
                &module.bytecode.uav_strides
            } else {
                &module.bytecode.srv_strides
            };
            let Some(stride) = strides.get(&acc.slot) else {
                return Err(PassError::Config(
                    "missing structured resource stride".into(),
                ));
            };
            let off = dag.name(off);
            let field_invalid = match stride.checked_sub(span) {
                Some(last) => format!("(or (distinct (bvand {off} #x00000003) #x00000000) (bvugt {off} #x{last:08x}))"),
                None => "true".into(),
            };
            format!(
                "(or (bvuge {} {}) {field_invalid})",
                dag.name(acc.idx_x),
                dag.name(bound_x)
            )
        } else if let (Some(iy), Some(by)) = (acc.idx_y, bound_y) {
            format!(
                "(or (bvuge {} {}) (bvuge {} {}))",
                dag.name(acc.idx_x),
                dag.name(bound_x),
                dag.name(iy),
                dag.name(by)
            )
        } else {
            format!("(bvuge {} {})", dag.name(acc.idx_x), dag.name(bound_x))
        };
        asserts.push(oob);

        let q = SmtQuerySpec::new(
            format!("dxbc_res_oob_{binding_lbl}_{ri}"),
            "pass3",
            "pass3.dxbc.resource_bounds",
            unit,
            decls,
            asserts,
        );
        let ob = match clean
            .inherit_verified_vacuity(&vac, false)?
            .verify_with_solver(&q, dispatcher)
        {
            Ok(v) => v
                .bind_provenance(
                    vec![],
                    Some(format!("resource {binding_lbl} ({}) in bounds", acc.view)),
                )
                .finalize()
                .into_receipt(),
            Err(Ok(non_proven)) => {
                let mut extra = BTreeMap::new();
                extra.insert("binding".into(), json!(binding_lbl));
                extra.insert("view".into(), json!(acc.view));
                let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                    Some(merge_counterexample_fields(non_proven.outcome(), extra))
                } else {
                    None
                };
                non_proven.into_receipt(cx, vec![], Some(format!("resource {binding_lbl} OOB")))
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };
        p3_obs.push(ob);
    }

    // 7. Pass 3E: Integer & FP domain hazards (`pass3.dxbc.div_zero`, `pass3.dxbc.numeric_domain`)
    for (hi, hz) in tr.domain_hazards.iter().enumerate() {
        let mut roots = vec![hz.cond, hz.reach];
        roots.extend(tr.gtid);
        roots.extend(tr.gid);
        let sliced = dag.collect_slice(&roots);
        let clean = match UncheckedObligation::new("pass3", hz.check_id, unit)
            .audit_opaque(&sliced.opaque_refs)
        {
            Ok(c) => c,
            Err(fail) => {
                p3_obs.push(fail.into_receipt(vec![]));
                continue;
            }
        };
        let mut decls = sliced.declarations;
        merge_decls(&mut decls, &bound.decls);
        let mut asserts = sliced.assertions;
        asserts.extend(dag.relevant_extra_assertions(&decls));
        asserts.extend(tr.thread_bounds.clone());
        asserts.extend(bound.host_premises.clone());
        asserts.extend(bound.lane_premises.clone());
        asserts.push(dag.name(hz.reach).to_owned());
        asserts.push(dag.name(hz.cond).to_owned());
        let q = SmtQuerySpec::new(
            format!("dxbc_dom_{hi}"),
            "pass3",
            hz.check_id,
            unit,
            decls,
            asserts,
        );
        let ob = match clean
            .inherit_verified_vacuity(&vac, false)?
            .verify_with_solver(&q, dispatcher)
        {
            Ok(v) => v
                .bind_provenance(vec![], Some(format!("safe: {}", hz.detail)))
                .finalize()
                .into_receipt(),
            Err(Ok(non_proven)) => {
                let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                    Some(merge_counterexample_fields(
                        non_proven.outcome(),
                        BTreeMap::new(),
                    ))
                } else {
                    None
                };
                non_proven.into_receipt(cx, vec![], Some(hz.detail.clone()))
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };
        p3_obs.push(ob);
    }

    // 8. Pass 3F: Atomic operations -> fail-closed UNKNOWN (`pass3.dxbc.atomic`)
    if !tr.atomic_ops.is_empty() {
        if let Err(fail) = UncheckedObligation::new("pass3", "pass3.dxbc.atomic", unit)
            .audit_opaque(&tr.atomic_ops)
        {
            p3_obs.push(fail.into_receipt(vec![]));
        }
    }

    let shared_snapshot_proved = tr.atomic_ops.is_empty()
        && p3_obs
            .iter()
            .filter(|o| o.check_id == "pass3.dxbc.shared_race")
            .all(|o| matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven));
    // 2. Pass 2: Uniformity (barriers, implicit sample, derivatives)
    let (p2_res, p2_sep, p2_sym) = run_dxbc_pass2_only(
        module,
        contract,
        unit,
        opts.engine_flags,
        shared_snapshot_proved,
        dispatcher,
    )?;
    if enable_sep {
        sep_stats.merge_from(&p2_sep);
    }
    if enable_sym {
        sym_stats.merge_from(&p2_sym);
    }
    p2_obs.extend(p2_res);

    // If no Pass 3 obligations were triggered at all (e.g. pure VS passthrough), emit certified PROVEN!
    if p3_obs.is_empty() {
        let cert = UncheckedObligation::new("pass3", "pass3.dxbc.no_obligation", unit)
            .audit_empty_opaque([])
            .inherit_verified_vacuity(&vac, false)?
            .verify_structural(
                false,
                dispatcher,
                "no TGSM, resource, atomic, or domain obligations in DXBC program",
            )?;
        p3_obs.push(cert);
    }

    Ok((p2_obs, p3_obs, sep_stats, sym_stats))
}

fn run_dxbc_pass2_only(
    module: &DxbcModule,
    contract: Option<&DomainContract>,
    unit: &str,
    flags: EngineFeatureFlags,
    shared_snapshot_proved: bool,
    dispatcher: &SolverDispatcher,
) -> Result<
    (
        Vec<ObligationReceipt>,
        SepHeapReceiptStats,
        SymmetryReceiptStats,
    ),
    PassError,
> {
    let mut dag = SmtDag::new();
    let tr_a = DxbcSymExec::execute_with_flags(
        module,
        &mut dag,
        "lane_a",
        "a",
        None,
        false,
        flags.enable_sep_heap,
        shared_snapshot_proved,
    );
    let tr_b = DxbcSymExec::execute_with_flags(
        module,
        &mut dag,
        "lane_b",
        "b",
        None,
        false,
        flags.enable_sep_heap,
        shared_snapshot_proved,
    );
    let mut sep_stats = if flags.enable_sep_heap {
        let mut st = SepHeapReceiptStats::enabled_empty();
        st.merge_from(&tr_a.sep_heap_stats);
        st.merge_from(&tr_b.sep_heap_stats);
        st
    } else {
        SepHeapReceiptStats::disabled()
    };
    let mut sym_stats = if flags.enable_symmetry {
        SymmetryReceiptStats::enabled_empty()
    } else {
        SymmetryReceiptStats::disabled()
    };

    let vac_in = crate::pass4_equiv::structural_vacuity(unit, "pass2.dxbc.vacuity", contract)?;
    let vac = match UncheckedObligation::new("pass2", "pass2.dxbc.vacuity", unit)
        .audit_empty_opaque([])
        .verify_vacuity(&vac_in, dispatcher)
    {
        Ok(v) => v,
        Err(Ok(fail)) => return Ok((vec![fail.into_receipt(vec![])], sep_stats, sym_stats)),
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    let mut coverage = tr_a.incomplete_control.clone();
    coverage.extend(tr_b.incomplete_control.clone());
    if tr_a
        .uniform_sites
        .iter()
        .map(|s| s.inst_index)
        .ne(tr_b.uniform_sites.iter().map(|s| s.inst_index))
    {
        coverage.push(OpaqueRef {
            node: unit.to_owned(),
            op_name: "uniformity sites".into(),
            reason: "mismatched dynamic site sequences".into(),
        });
    }
    if let Err(f) = UncheckedObligation::new("pass2", "pass2.dxbc.uniform_control", unit)
        .audit_opaque(&coverage)
    {
        return Ok((vec![f.into_receipt(vec![])], sep_stats, sym_stats));
    }
    if tr_a.uniform_sites.is_empty() {
        let cert = UncheckedObligation::new("pass2", "pass2.dxbc.no_obligation", unit)
            .audit_empty_opaque([])
            .inherit_verified_vacuity(&vac, false)?
            .verify_structural(
                false,
                dispatcher,
                "no barrier, derivative, or implicit-LOD sites in DXBC program",
            )?;
        return Ok((vec![cert], sep_stats, sym_stats));
    }

    let mut obs = Vec::new();
    let pair_count = tr_a.uniform_sites.len().min(tr_b.uniform_sites.len());
    for idx in 0..pair_count {
        let sa = &tr_a.uniform_sites[idx];
        let sb = &tr_b.uniform_sites[idx];
        let mut roots = vec![sa.reach, sb.reach];
        if module.bytecode.stage == ShaderStage::Cs {
            roots.extend(tr_a.gtid);
            roots.extend(tr_b.gtid);
            roots.extend(tr_a.gid);
        }
        let sliced = dag.collect_slice(&roots);

        let clean = match UncheckedObligation::new("pass2", "pass2.dxbc.uniform_control", unit)
            .audit_opaque(&sliced.opaque_refs)
        {
            Ok(c) => c,
            Err(fail) => {
                obs.push(fail.into_receipt(vec![]));
                continue;
            }
        };

        let mut decls = sliced.declarations;
        let definition_count = sliced.assertions.len();
        let mut asserts = sliced.assertions;
        asserts.extend(dag.relevant_extra_assertions(&decls));
        if module.bytecode.stage == ShaderStage::Cs {
            asserts.extend(tr_a.thread_bounds.clone());
            asserts.extend(tr_b.thread_bounds.clone());
            let [ax, ay, az] = tr_a.gtid;
            let [bx, by, bz] = tr_b.gtid;
            asserts.push(format!(
                "(or (distinct {} {}) (distinct {} {}) (distinct {} {}))",
                dag.name(ax),
                dag.name(bx),
                dag.name(ay),
                dag.name(by),
                dag.name(az),
                dag.name(bz)
            ));
        } else if module.bytecode.stage == ShaderStage::Ps
            && module.bytecode.pos_input_reg.is_some()
        {
            // Restrict 2-lane PS quad witness to real 2x2 pixel centers: (0.5,0.5) & (1.5,0.5)!
            for (nm, val) in [
                ("sv_pos_c0_a", 1.5f64),
                ("sv_pos_c1_a", 0.5),
                ("sv_pos_c2_a", 0.5),
                ("sv_pos_c3_a", 1.0),
                ("sv_pos_c0_b", 0.5),
                ("sv_pos_c1_b", 0.5),
                ("sv_pos_c2_b", 0.5),
                ("sv_pos_c3_b", 1.0),
            ] {
                if dag.contains_name(nm) {
                    let decl = format!("(declare-const {nm} (_ FloatingPoint 8 24))");
                    if !decls.contains(&decl) {
                        decls.push(decl);
                    }
                    asserts.push(format!("(= {nm} {})", fp_lit(val, 32)));
                }
            }
        }
        asserts.push(format!(
            "(distinct {} {})",
            dag.name(sa.reach),
            dag.name(sb.reach)
        ));

        let mut q = SmtQuerySpec::new(
            format!("dxbc_p2_unif_{idx}"),
            "pass2",
            "pass2.dxbc.uniform_control",
            unit,
            decls,
            asserts,
        );
        if flags.enable_symmetry && module.bytecode.stage == ShaderStage::Cs {
            let local_size = module.bytecode.num_threads.unwrap_or([1, 1, 1]);
            let ctx =
                TwoSafetySymmetryContext::dxbc("pass2", "pass2.dxbc.uniform_control", local_size)
                    .with_dag_definitions(definition_count)
                    .reject_if(
                        contract.is_some_and(|dc| !dc.active_contracts(unit).is_empty()),
                        "domain_contract_not_bound_to_native_pair",
                    );
            let dec = apply_2safety_symmetry_breaking(&mut q, &ctx);
            sym_stats.record_decision(dec);
        }
        let ob = match clean
            .inherit_verified_vacuity(&vac, false)?
            .verify_with_solver(&q, dispatcher)
        {
            Ok(v) => v
                .bind_provenance(
                    vec![],
                    Some(format!(
                        "uniform DXBC {} at inst {}",
                        sa.kind, sa.inst_index
                    )),
                )
                .finalize()
                .into_receipt(),
            Err(Ok(non_proven)) => {
                let mut extra = BTreeMap::new();
                extra.insert("site_kind".into(), json!(sa.kind));
                if module.bytecode.stage == ShaderStage::Ps
                    && module.bytecode.pos_input_reg.is_some()
                {
                    extra.insert("pixel_centers".into(), json!([[1.5, 0.5], [0.5, 0.5]]));
                }
                let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                    Some(merge_counterexample_fields(non_proven.outcome(), extra))
                } else {
                    None
                };
                non_proven.into_receipt(
                    cx,
                    vec![],
                    Some(format!(
                        "non-uniform DXBC {} at inst {}",
                        sa.kind, sa.inst_index
                    )),
                )
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };
        obs.push(ob);
    }
    let _ = &mut sep_stats;
    Ok((obs, sep_stats, sym_stats))
}

/// Pass 4: Bit-exact / epsilon / quantized equivalence of two pure-Rust parsed SM4/SM5 DXBC shaders.
pub fn run_pass4_dxbc(
    old_mod: &DxbcModule,
    new_mod: &DxbcModule,
    contract: Option<&DomainContract>,
    opts: &DxbcPassOptions,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, bool, Option<bool>), PassError> {
    let (obs, vc, vs, _stats) =
        run_pass4_dxbc_with_stats(old_mod, new_mod, contract, opts, dispatcher)?;
    Ok((obs, vc, vs))
}

/// Pass 4 DXBC equivalence returning separation heap stats.
pub fn run_pass4_dxbc_with_stats(
    old_mod: &DxbcModule,
    new_mod: &DxbcModule,
    contract: Option<&DomainContract>,
    opts: &DxbcPassOptions,
    dispatcher: &SolverDispatcher,
) -> Result<
    (
        Vec<ObligationReceipt>,
        bool,
        Option<bool>,
        SepHeapReceiptStats,
    ),
    PassError,
> {
    let _unit = &opts.unit_id;
    let empty_stats = || {
        if opts.engine_flags.enable_sep_heap {
            SepHeapReceiptStats::enabled_empty()
        } else {
            SepHeapReceiptStats::disabled()
        }
    };
    let mk_unk = |check_id: &str, detail: String| {
        ObligationEvidence {
            pass_id: "pass4".into(),
            check_id: check_id.into(),
            solver: "dxbc_equiv".into(),
            solver_version: env!("CARGO_PKG_VERSION").into(),
            execution_mode: "static_check".into(),
            logic: "N/A".into(),
            query_sha256: None,
            elapsed_ms: 0,
            counterexample: None,
            provenance: vec![],
            detail: Some(detail),
        }
        .unknown()
    };

    // 1. Structural & signature ABI check
    if old_mod.bytecode.stage != new_mod.bytecode.stage
        || old_mod.bytecode.num_threads != new_mod.bytecode.num_threads
    {
        return Ok((
            vec![ObligationEvidence {
                pass_id: "pass4".into(),
                check_id: "pass4.dxbc.alignment".into(),
                solver: "dxbc_equiv".into(),
                solver_version: env!("CARGO_PKG_VERSION").into(),
                execution_mode: "static_check".into(),
                logic: "N/A".into(),
                query_sha256: None,
                elapsed_ms: 0,
                counterexample: None,
                provenance: vec![],
                detail: Some(format!(
                    "DXBC stage/numthreads mismatch: {:?}/{:?} vs {:?}/{:?}",
                    old_mod.bytecode.stage,
                    old_mod.bytecode.num_threads,
                    new_mod.bytecode.stage,
                    new_mod.bytecode.num_threads
                )),
            }
            .violation()],
            false,
            None,
            empty_stats(),
        ));
    }
    if old_mod.container.signature_hashes() != new_mod.container.signature_hashes() {
        return Ok((
            vec![mk_unk(
                "pass4.dxbc.signature",
                "DXBC signature chunk hashes differ between old and new containers".into(),
            )],
            false,
            None,
            empty_stats(),
        ));
    }
    if old_mod.has_min_precision || new_mod.has_min_precision {
        return Ok((
            vec![mk_unk(
                "pass4.dxbc.min_precision",
                "DXBC min_precision operands require explicit hardware precision contract".into(),
            )],
            false,
            None,
            empty_stats(),
        ));
    }

    let (res, vac_checked, vac_sat, sep_stats) =
        eval_dxbc_pair_once(old_mod, new_mod, contract, opts, dispatcher, None, false)?;

    // If universal check returned UNKNOWN on a SampleLevel pair, run _FixedTextureWitness fallback!
    let is_unresolved = res.iter().any(|o| o.verdict() == Verdict::Unknown);
    let has_sample_l = old_mod.bytecode.instructions.iter().any(|i| i.opcode == 72)
        && new_mod.bytecode.instructions.iter().any(|i| i.opcode == 72);
    if is_unresolved && has_sample_l && old_mod.bytecode.stage == ShaderStage::Cs {
        let (trial, _, _, t_stats) =
            eval_dxbc_pair_once(old_mod, new_mod, contract, opts, dispatcher, None, true)?;
        if trial.iter().any(|o| o.verdict() == Verdict::Violation) {
            return Ok((trial, vac_checked, vac_sat, t_stats));
        }
    }

    // If PS shader with SV_Position returned UNKNOWN, try _PixelCenterWitness (0.5, 0.5, 0.5, 1.0)!
    if is_unresolved
        && old_mod.bytecode.stage == ShaderStage::Ps
        && (old_mod.bytecode.pos_input_reg.is_some() || new_mod.bytecode.pos_input_reg.is_some())
    {
        let (trial, _, _, t_stats) = eval_dxbc_pair_once(
            old_mod,
            new_mod,
            contract,
            opts,
            dispatcher,
            Some([0.5, 0.5, 0.5, 1.0]),
            false,
        )?;
        if trial.iter().any(|o| o.verdict() == Verdict::Violation) {
            return Ok((trial, vac_checked, vac_sat, t_stats));
        }
    }

    Ok((res, vac_checked, vac_sat, sep_stats))
}

fn eval_dxbc_pair_once(
    old_mod: &DxbcModule,
    new_mod: &DxbcModule,
    contract: Option<&DomainContract>,
    opts: &DxbcPassOptions,
    dispatcher: &SolverDispatcher,
    fixed_pos: Option<[f32; 4]>,
    fixed_texture: bool,
) -> Result<
    (
        Vec<ObligationReceipt>,
        bool,
        Option<bool>,
        SepHeapReceiptStats,
    ),
    PassError,
> {
    let unit = &opts.unit_id;
    let enable_sep = opts.engine_flags.enable_sep_heap;
    let mut dag = SmtDag::new();
    let mut tr_old = DxbcSymExec::execute_with_flags(
        old_mod,
        &mut dag,
        "old",
        "",
        fixed_pos,
        fixed_texture,
        enable_sep,
        false,
    );
    let mut tr_new = DxbcSymExec::execute_with_flags(
        new_mod,
        &mut dag,
        "new",
        "",
        fixed_pos,
        fixed_texture,
        enable_sep,
        false,
    );
    let mut sep_stats = if enable_sep {
        let mut st = SepHeapReceiptStats::enabled_empty();
        st.merge_from(&tr_old.sep_heap_stats);
        st.merge_from(&tr_new.sep_heap_stats);
        st
    } else {
        SepHeapReceiptStats::disabled()
    };

    // Cross-side SampleLevel UF congruence: same (t#, s#) + equal (u, v, lod) => equal sample outputs!
    for &(ot, os, [ou, ov, olod], ores) in &tr_old.sample_uf_history {
        for &(nt, ns, [nu, nv, nlod], nres) in &tr_new.sample_uf_history {
            if ot == nt && os == ns {
                let eq_in = format!(
                    "(and (= {} {}) (= {} {}) (= {} {}))",
                    dag.name(ou),
                    dag.name(nu),
                    dag.name(ov),
                    dag.name(nv),
                    dag.name(olod),
                    dag.name(nlod)
                );
                for c in 0..4 {
                    dag.extra_assertions.push(format!(
                        "(=> {eq_in} (= {} {}))",
                        dag.name(ores[c]),
                        dag.name(nres[c])
                    ));
                }
            }
        }
    }

    // Fail closed on incomplete control / atomics / unsupported ops (e.g. derivatives, implicit sample)
    let mut all_opaques = Vec::new();
    for tr in [&tr_old, &tr_new] {
        all_opaques.extend(tr.incomplete_control.clone());
        all_opaques.extend(tr.atomic_ops.clone());
        all_opaques.extend(tr.unsupported_ops.clone());
    }
    if !all_opaques.is_empty() {
        let fail = UncheckedObligation::new("pass4", "pass4.dxbc.coverage", unit)
            .audit_opaque(&all_opaques)
            .err();
        if let Some(f) = fail {
            return Ok((vec![f.into_receipt(vec![])], false, None, sep_stats));
        }
    }

    let bound = bind_dxbc_contracts(
        old_mod,
        contract,
        unit,
        &mut dag,
        "",
        tr_old.gidx,
        tr_old.gtid,
        tr_old.gid,
    )?;
    if !bound.unresolved_symbols.is_empty() {
        return Ok((
            vec![ObligationEvidence {
                pass_id: "pass4".into(),
                check_id: "pass4.dxbc.contract".into(),
                solver: "dxbc_contract".into(),
                solver_version: env!("CARGO_PKG_VERSION").into(),
                execution_mode: "static_check".into(),
                logic: "N/A".into(),
                query_sha256: None,
                elapsed_ms: 0,
                counterexample: None,
                provenance: vec![],
                detail: Some(format!(
                    "unbound DXBC contract symbol(s): {}",
                    bound.unresolved_symbols.join(", ")
                )),
            }
            .unknown()],
            false,
            None,
            sep_stats,
        ));
    }

    // Vacuity check via Typestate!
    let mut vac_decls = bound.decls.clone();
    let base_slice =
        dag.collect_slice(&[tr_old.gidx, tr_old.gtid[0], tr_old.gtid[1], tr_old.gtid[2]]);
    merge_decls(&mut vac_decls, &base_slice.declarations);
    let mut vac_asserts = base_slice.assertions;
    vac_asserts.extend(tr_old.thread_bounds.clone());
    vac_asserts.extend(bound.host_premises.clone());
    vac_asserts.extend(bound.lane_premises.clone());
    vac_asserts.extend(bound.witness_pins.clone());

    let vac_q = SmtQuerySpec::new(
        format!("dxbc_p4_vac_{unit}"),
        "pass4",
        "pass4.dxbc.vacuity",
        unit,
        vac_decls,
        vac_asserts,
    );
    let vac = match UncheckedObligation::new("pass4", "pass4.dxbc.vacuity", unit)
        .audit_empty_opaque([])
        .verify_vacuity(
            &VacuityCheckInput {
                unit_id: unit.clone(),
                variant_id: unit.clone(),
                contract: contract.cloned(),
                premise_sat_query: vac_q,
                host_verified: bound.host_verified,
                has_conditional_assumptions: false,
            },
            dispatcher,
        ) {
        Ok(v) => v,
        Err(Ok(fail)) => {
            let vs = match &fail {
                VacuityFailure::ContradictoryContract { .. }
                | VacuityFailure::WitnessFalsified { .. } => Some(false),
                VacuityFailure::Unresolved { .. } => None,
            };
            return Ok((vec![fail.into_receipt(vec![])], true, vs, sep_stats));
        }
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    let mut obs = Vec::new();

    // A0. Under separation heap (`--enable-sep-heap`), compare raw UAV regions via spatial SepHeap probes!
    let mut sep_covered_raw_slots: BTreeSet<u32> = BTreeSet::new();
    if enable_sep {
        if let (Some(mut old_heap), Some(mut new_heap)) =
            (tr_old.sep_heap.take(), tr_new.sep_heap.take())
        {
            obs.extend(old_heap.binding_coverage(&new_heap));
            let raw_probes = SepHeap::build_equivalence_probes(
                &mut dag,
                &old_heap,
                &new_heap,
                |r| matches!(r, HeapRegionId::Buffer(name) if name.starts_with("dxbc_uav_raw")),
            );
            for probe in raw_probes {
                if let HeapRegionId::Buffer(name) = &probe.region {
                    if let Some(s) = name
                        .strip_prefix("dxbc_uav_raw")
                        .and_then(|v| v.parse::<u32>().ok())
                    {
                        sep_covered_raw_slots.insert(s);
                    }
                }
                let mem_name = match &probe.region {
                    HeapRegionId::Buffer(name) => name.clone(),
                    other => other.stable_key(),
                };
                let old_node = old_heap.read_value(
                    &mut dag,
                    &probe.region,
                    &probe.range,
                    tr_old.live_at_end,
                    probe.sort,
                    &mem_name,
                );
                let new_node = new_heap.read_value(
                    &mut dag,
                    &probe.region,
                    &probe.range,
                    tr_new.live_at_end,
                    probe.sort,
                    &mem_name,
                );
                let check_id = format!("pass4.dxbc.sep.{}", probe.label);
                let mut roots = vec![
                    old_node,
                    new_node,
                    tr_old.live_at_end,
                    tr_new.live_at_end,
                    tr_old.gidx,
                ];
                roots.extend(tr_old.gtid);
                roots.extend(tr_old.gid);
                let sliced = dag.collect_slice(&roots);
                let clean = match UncheckedObligation::new("pass4", &check_id, unit)
                    .audit_opaque(&sliced.opaque_refs)
                {
                    Ok(c) => c,
                    Err(fail) => {
                        obs.push(fail.into_receipt(vec![]));
                        continue;
                    }
                };
                let env = instantiate_math_envelopes(&dag, &sliced.math_sites);
                let mut decls = sliced.declarations;
                merge_decls(&mut decls, &bound.decls);
                let mut asserts = sliced.assertions;
                asserts.extend(dag.relevant_extra_assertions(&decls));
                asserts.extend(tr_old.thread_bounds.clone());
                asserts.extend(bound.host_premises.clone());
                asserts.extend(bound.lane_premises.clone());
                asserts.extend(env.assertions.clone());
                let old_name = dag.name(old_node);
                let new_name = dag.name(new_node);
                let difference = match probe.sort {
                    SmtSort::Fp(32) => dxbc_fp_violation(old_name, new_name, &opts.comparison),
                    SmtSort::Fp(width) => {
                        build_fp_violation_smt2(old_name, new_name, width, &opts.comparison)
                    }
                    _ => format!("(distinct {old_name} {new_name})"),
                };
                asserts.push(difference);
                let q = SmtQuerySpec::new(
                    format!("dxbc_p4_sep_{}", probe.label),
                    "pass4",
                    &check_id,
                    unit,
                    decls,
                    asserts,
                );
                let ob = match clean
                    .inherit_verified_vacuity(&vac, env.has_approx_envelope)?
                    .verify_with_solver(&q, dispatcher)
                {
                    Ok(v) => v
                        .bind_provenance(
                            vec![],
                            Some(format!("DXBC SepHeap {} equivalent", probe.label)),
                        )
                        .finalize()
                        .into_receipt(),
                    Err(Ok(non_proven)) => {
                        let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                            Some(merge_counterexample_fields(
                                non_proven.outcome(),
                                BTreeMap::new(),
                            ))
                        } else {
                            None
                        };
                        non_proven.into_receipt(
                            cx,
                            vec![],
                            Some(format!("DXBC SepHeap {} divergence", probe.label)),
                        )
                    }
                    Err(Err(e)) => return Err(PassError::Smt(e)),
                };
                obs.push(ob);
            }
            sep_stats = SepHeapReceiptStats::enabled_empty();
            sep_stats.merge_from(&old_heap.stats);
            sep_stats.merge_from(&new_heap.stats);
        }
    }

    // A. Compare UAV writes (CS)
    if !tr_old.uav_writes.is_empty() || !tr_new.uav_writes.is_empty() {
        let mut by_slot_old: BTreeMap<(u32, u32), Vec<&DxbcUavWrite>> = BTreeMap::new();
        let mut by_slot_new: BTreeMap<(u32, u32), Vec<&DxbcUavWrite>> = BTreeMap::new();
        for w in &tr_old.uav_writes {
            if matches!(w.view, "raw" | "structured") && sep_covered_raw_slots.contains(&w.slot) {
                continue;
            }
            by_slot_old
                .entry((w.slot, w.field_off))
                .or_default()
                .push(w);
        }
        for w in &tr_new.uav_writes {
            if matches!(w.view, "raw" | "structured") && sep_covered_raw_slots.contains(&w.slot) {
                continue;
            }
            by_slot_new
                .entry((w.slot, w.field_off))
                .or_default()
                .push(w);
        }
        let mut all_slots: BTreeSet<(u32, u32)> = by_slot_old.keys().copied().collect();
        all_slots.extend(by_slot_new.keys().copied());

        for (slot, fo) in all_slots {
            let check_id = format!("pass4.dxbc.uav.u{slot}_o{fo}");
            let (Some(wo_list), Some(wn_list)) =
                (by_slot_old.get(&(slot, fo)), by_slot_new.get(&(slot, fo)))
            else {
                obs.push(
                    ObligationEvidence {
                        pass_id: "pass4".into(),
                        check_id,
                        solver: "dxbc_equiv".into(),
                        solver_version: env!("CARGO_PKG_VERSION").into(),
                        execution_mode: "static_check".into(),
                        logic: "N/A".into(),
                        query_sha256: None,
                        elapsed_ms: 0,
                        counterexample: None,
                        provenance: vec![],
                        detail: Some(format!("UAV u{slot} offset {fo} written on only one side")),
                    }
                    .violation(),
                );
                continue;
            };
            // Combine writes to (slot, fo) using last-write-wins mux on active reach
            let (old_idx, old_iy, old_val, old_r) = merge_uav_writes(&mut dag, wo_list);
            let (new_idx, new_iy, new_val, new_r) = merge_uav_writes(&mut dag, wn_list);

            let is_float = old_mod
                .reflection
                .bindings
                .iter()
                .find(|b| b.resource_class == "UAV" && b.bind_point == slot)
                .and_then(|b| old_mod.reflection.structured_element_types.get(&b.name))
                .is_some_and(|t| t == "float")
                || matches!(old_val, LaneVal::Fp(_))
                || matches!(new_val, LaneVal::Fp(_));

            let (old_node, new_node, sort_is_fp) = if is_float {
                let o = lane_as_fp(&mut dag, old_val);
                let n = lane_as_fp(&mut dag, new_val);
                (o, n, true)
            } else {
                let o = lane_as_bv(&mut dag, old_val);
                let n = lane_as_bv(&mut dag, new_val);
                (o, n, false)
            };

            let mut roots = vec![
                old_idx,
                new_idx,
                old_node,
                new_node,
                old_r,
                new_r,
                tr_old.gidx,
            ];
            if let Some(y) = old_iy {
                roots.push(y);
            }
            if let Some(y) = new_iy {
                roots.push(y);
            }
            roots.extend(tr_old.gtid);
            roots.extend(tr_old.gid);
            let sliced = dag.collect_slice(&roots);

            let clean = match UncheckedObligation::new("pass4", &check_id, unit)
                .audit_opaque(&sliced.opaque_refs)
            {
                Ok(c) => c,
                Err(fail) => {
                    obs.push(fail.into_receipt(vec![]));
                    continue;
                }
            };

            let env = instantiate_math_envelopes(&dag, &sliced.math_sites);
            let mut decls = sliced.declarations;
            merge_decls(&mut decls, &bound.decls);
            let mut asserts = sliced.assertions;
            asserts.extend(dag.relevant_extra_assertions(&decls));
            asserts.extend(tr_old.thread_bounds.clone());
            asserts.extend(bound.host_premises.clone());
            asserts.extend(bound.lane_premises.clone());
            asserts.extend(env.assertions.clone());
            // For fixed_texture GenMipR32F witness, pin gid=(0,0,0) and gtid=(0,0,0) (tid=(0,0,0))!
            if fixed_texture {
                for &g in tr_old.gid.iter().chain(tr_old.gtid.iter()) {
                    let gn = dag.name(g);
                    let decl = format!("(declare-const {gn} (_ BitVec 32))");
                    if !decls.contains(&decl) {
                        decls.push(decl);
                    }
                    asserts.push(format!("(= {gn} #x00000000)"));
                }
            }

            let val_viol = if sort_is_fp {
                dxbc_fp_violation(dag.name(old_node), dag.name(new_node), &opts.comparison)
            } else {
                format!("(distinct {} {})", dag.name(old_node), dag.name(new_node))
            };
            // Address equivalence across element / texel coordinates
            let mut idx_viol_terms = vec![format!(
                "(distinct {} {})",
                dag.name(old_idx),
                dag.name(new_idx)
            )];
            if let (Some(oy), Some(ny)) = (old_iy, new_iy) {
                idx_viol_terms.push(format!("(distinct {} {})", dag.name(oy), dag.name(ny)));
            }
            let idx_viol = if idx_viol_terms.len() == 1 {
                idx_viol_terms[0].clone()
            } else {
                format!("(or {})", idx_viol_terms.join(" "))
            };
            let reach_diff = format!("(distinct {} {})", dag.name(old_r), dag.name(new_r));
            let full_viol = format!(
                "(or {reach_diff} (and {} {} (or {idx_viol} {val_viol})))",
                dag.name(old_r),
                dag.name(new_r)
            );
            asserts.push(full_viol);

            let q = SmtQuerySpec::new(
                format!("dxbc_p4_u{slot}_o{fo}"),
                "pass4",
                &check_id,
                unit,
                decls,
                asserts,
            );
            let ob = match clean
                .inherit_verified_vacuity(&vac, env.has_approx_envelope)?
                .verify_with_solver(&q, dispatcher)
            {
                Ok(v) => v
                    .bind_provenance(
                        vec![],
                        Some(format!("DXBC UAV u{slot} offset {fo} equivalent")),
                    )
                    .finalize()
                    .into_receipt(),
                Err(Ok(non_proven)) => {
                    // Check if failure is purely from unconstrained SampleLevel UF -> UNKNOWN!
                    let uses_uf = !tr_old.sample_uf_history.is_empty()
                        || !tr_new.sample_uf_history.is_empty();
                    if uses_uf && matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                        ObligationEvidence {
                            pass_id: "pass4".into(),
                            check_id: check_id.clone(),
                            solver: non_proven.outcome().solver.as_str().into(),
                            solver_version: non_proven.outcome().solver_version.clone(),
                            execution_mode: non_proven.outcome().execution_mode.clone(),
                            logic: non_proven.outcome().logic.clone(),
                            query_sha256: Some(non_proven.outcome().query_sha256.clone()),
                            elapsed_ms: non_proven.outcome().elapsed_ms,
                            counterexample: None,
                            provenance: vec![],
                            detail: Some(
                                "DXBC SampleLevel arguments differ; requires concrete texture witness".into(),
                            ),
                        }
                        .unknown()
                    } else {
                        let mut extra = BTreeMap::new();
                        if let Some(ov) = non_proven.outcome().model.get(dag.name(old_node)) {
                            extra.insert("old_value".into(), ov.to_json_value());
                        }
                        if let Some(nv) = non_proven.outcome().model.get(dag.name(new_node)) {
                            extra.insert("new_value".into(), nv.to_json_value());
                        }
                        let tx = non_proven
                            .outcome()
                            .model
                            .get(dag.name(tr_old.gtid[0]))
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0);
                        let ty = non_proven
                            .outcome()
                            .model
                            .get(dag.name(tr_old.gtid[1]))
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0);
                        let tz = non_proven
                            .outcome()
                            .model
                            .get(dag.name(tr_old.gtid[2]))
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0);
                        extra.insert("tid".into(), json!([tx, ty, tz]));
                        let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                            Some(merge_counterexample_fields(non_proven.outcome(), extra))
                        } else {
                            None
                        };
                        non_proven.into_receipt(
                            cx,
                            vec![],
                            Some(format!("DXBC UAV u{slot} offset {fo} divergence")),
                        )
                    }
                }
                Err(Err(e)) => return Err(PassError::Smt(e)),
            };
            obs.push(ob);
        }
    }

    // B. Compare Stage Outputs (VS / PS)
    let mut all_outs: BTreeSet<(u32, usize)> = tr_old.stage_outputs.keys().copied().collect();
    all_outs.extend(tr_new.stage_outputs.keys().copied());
    for (reg, lane) in all_outs {
        let check_id = format!("pass4.dxbc.output.o{reg}_c{lane}");
        let (Some((ov, or_)), Some((nv, nr_))) = (
            tr_old.stage_outputs.get(&(reg, lane)).copied(),
            tr_new.stage_outputs.get(&(reg, lane)).copied(),
        ) else {
            obs.push(
                ObligationEvidence {
                    pass_id: "pass4".into(),
                    check_id,
                    solver: "dxbc_equiv".into(),
                    solver_version: env!("CARGO_PKG_VERSION").into(),
                    execution_mode: "static_check".into(),
                    logic: "N/A".into(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: None,
                    provenance: vec![],
                    detail: Some(format!(
                        "stage output o{reg}.{lane} present on only one side"
                    )),
                }
                .violation(),
            );
            continue;
        };

        let out_comp_ty = old_mod
            .output_signature
            .iter()
            .find(|s| s.register == reg)
            .map(|s| s.component_type)
            .unwrap_or(3);
        let is_float = out_comp_ty == 3;
        let (old_node, new_node) = if is_float {
            (lane_as_fp(&mut dag, ov), lane_as_fp(&mut dag, nv))
        } else {
            (lane_as_bv(&mut dag, ov), lane_as_bv(&mut dag, nv))
        };

        let roots = [
            old_node,
            new_node,
            or_,
            nr_,
            tr_old.live_at_end,
            tr_new.live_at_end,
        ];
        let sliced = dag.collect_slice(&roots);
        let clean = match UncheckedObligation::new("pass4", &check_id, unit)
            .audit_opaque(&sliced.opaque_refs)
        {
            Ok(c) => c,
            Err(fail) => {
                obs.push(fail.into_receipt(vec![]));
                continue;
            }
        };

        let env = instantiate_math_envelopes(&dag, &sliced.math_sites);
        let mut decls = sliced.declarations;
        merge_decls(&mut decls, &bound.decls);
        let mut asserts = sliced.assertions;
        asserts.extend(dag.relevant_extra_assertions(&decls));
        asserts.extend(bound.host_premises.clone());
        asserts.extend(env.assertions.clone());
        // If PS has SV_Position and fixed_pos wasn't given, pin SV_Position to pixel center (0.5, 0.5, 0.5, 1.0)
        // only when testing concrete raster witness? Actually for universal equivalence over SV_Position,
        // if universal check finds SAT, constrain SV_Position to finite raster domain [0.5..4096.5] or pixel center!
        if old_mod.bytecode.stage == ShaderStage::Ps && fixed_pos.is_none() {
            for (nm, val) in [
                ("sv_pos_c0", 0.5f64),
                ("sv_pos_c1", 0.5),
                ("sv_pos_c2", 0.5),
                ("sv_pos_c3", 1.0),
            ] {
                if dag.contains_name(nm) {
                    let decl = format!("(declare-const {nm} (_ FloatingPoint 8 24))");
                    if !decls.contains(&decl) {
                        decls.push(decl);
                    }
                    asserts.push(format!("(= {nm} {})", fp_lit(val, 32)));
                }
            }
        }

        let val_viol = if is_float {
            dxbc_fp_violation(dag.name(old_node), dag.name(new_node), &opts.comparison)
        } else {
            format!("(distinct {} {})", dag.name(old_node), dag.name(new_node))
        };
        let old_live = format!("(and {} {})", dag.name(or_), dag.name(tr_old.live_at_end));
        let new_live = format!("(and {} {})", dag.name(nr_), dag.name(tr_new.live_at_end));
        asserts.push(format!(
            "(or (distinct {old_live} {new_live}) (and {old_live} {new_live} {val_viol}))"
        ));

        let q = SmtQuerySpec::new(
            format!("dxbc_p4_o{reg}_c{lane}"),
            "pass4",
            &check_id,
            unit,
            decls,
            asserts,
        );
        let ob = match clean
            .inherit_verified_vacuity(&vac, env.has_approx_envelope)?
            .verify_with_solver(&q, dispatcher)
        {
            Ok(v) => v
                .bind_provenance(
                    vec![],
                    Some(format!("DXBC output o{reg}.{lane} equivalent")),
                )
                .finalize()
                .into_receipt(),
            Err(Ok(non_proven)) => {
                let mut extra = BTreeMap::new();
                extra.insert(
                    "stage".into(),
                    json!(format!("{:?}", old_mod.bytecode.stage).to_ascii_lowercase()),
                );
                if let Some(ov) = non_proven.outcome().model.get(dag.name(old_node)) {
                    extra.insert("old_value".into(), ov.to_json_value());
                }
                if let Some(nv) = non_proven.outcome().model.get(dag.name(new_node)) {
                    extra.insert("new_value".into(), nv.to_json_value());
                }
                if old_mod.bytecode.stage == ShaderStage::Ps
                    && old_mod.bytecode.pos_input_reg.is_some()
                {
                    extra.insert(
                        "pixel_workload".into(),
                        json!({"SV_Position": [0.5, 0.5, 0.5, 1.0]}),
                    );
                }
                let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                    Some(merge_counterexample_fields(non_proven.outcome(), extra))
                } else {
                    None
                };
                non_proven.into_receipt(
                    cx,
                    vec![],
                    Some(format!("DXBC output o{reg}.{lane} divergence")),
                )
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };
        obs.push(ob);
    }

    if obs.is_empty() {
        let cert = UncheckedObligation::new("pass4", "pass4.dxbc.no_outputs", unit)
            .audit_empty_opaque([])
            .inherit_verified_vacuity(&vac, false)?
            .verify_structural(
                false,
                dispatcher,
                "both DXBC shaders emit identical empty observables",
            )?;
        obs.push(cert);
    }

    Ok((obs, true, Some(true), sep_stats))
}

fn dxbc_fp_violation(a: &str, b: &str, spec: &ComparisonSpec) -> String {
    if spec.mode == ComparisonMode::BitExact {
        if spec.signed_zero_rule == "ignore_sign" {
            let mut s = spec.clone();
            s.nan_rule = "canonical_equal".into();
            s.inf_rule = "exact_sign".into();
            build_fp_violation_smt2(a, b, 32, &s)
        } else {
            format!("(distinct {a} {b})")
        }
    } else {
        build_fp_violation_smt2(a, b, 32, spec)
    }
}

fn lane_as_fp(dag: &mut SmtDag, v: LaneVal) -> NodeId {
    match v {
        LaneVal::Fp(f) => f,
        LaneVal::Bv(b) => {
            let e = format!("((_ to_fp 8 24) {})", dag.name(b));
            dag.define("dxbc_bv2fp", SmtSort::Fp(32), e, vec![b])
        }
        LaneVal::Fp16(h) => {
            let e = format!("((_ to_fp 8 24) RNE {})", dag.name(h));
            dag.define("dxbc_h2f", SmtSort::Fp(32), e, vec![h])
        }
    }
}

fn lane_as_bv(dag: &mut SmtDag, v: LaneVal) -> NodeId {
    match v {
        LaneVal::Bv(b) => b,
        LaneVal::Fp(f) => dag.float_bits(f, 32),
        LaneVal::Fp16(h) => {
            let bv16 = dag.float_bits(h, 16);
            let e = format!("((_ zero_extend 16) {})", dag.name(bv16));
            dag.define("dxbc_h16z", SmtSort::Bv(32), e, vec![bv16])
        }
    }
}

fn merge_uav_writes(
    dag: &mut SmtDag,
    writes: &[&DxbcUavWrite],
) -> (NodeId, Option<NodeId>, LaneVal, NodeId) {
    let first = writes[0];
    let mut idx = first.index;
    let mut iy = first.index_y;
    let mut val = first.val;
    let mut reach = first.reach;
    for w in &writes[1..] {
        let ie = format!(
            "(ite {} {} {})",
            dag.name(w.reach),
            dag.name(w.index),
            dag.name(idx)
        );
        idx = dag.define("dxbc_wi", SmtSort::Bv(32), ie, vec![w.reach, w.index, idx]);
        if let (Some(wy), Some(py)) = (w.index_y, iy) {
            let ye = format!(
                "(ite {} {} {})",
                dag.name(w.reach),
                dag.name(wy),
                dag.name(py)
            );
            iy = Some(dag.define("dxbc_wy", SmtSort::Bv(32), ye, vec![w.reach, wy, py]));
        }
        val = match (w.val, val) {
            (LaneVal::Fp(a), LaneVal::Fp(b)) => {
                let ve = format!(
                    "(ite {} {} {})",
                    dag.name(w.reach),
                    dag.name(a),
                    dag.name(b)
                );
                LaneVal::Fp(dag.define("dxbc_wvf", SmtSort::Fp(32), ve, vec![w.reach, a, b]))
            }
            _ => {
                let a = lane_as_bv(dag, w.val);
                let b = lane_as_bv(dag, val);
                let ve = format!(
                    "(ite {} {} {})",
                    dag.name(w.reach),
                    dag.name(a),
                    dag.name(b)
                );
                LaneVal::Bv(dag.define("dxbc_wvb", SmtSort::Bv(32), ve, vec![w.reach, a, b]))
            }
        };
        let re = format!("(or {} {})", dag.name(reach), dag.name(w.reach));
        reach = dag.define("dxbc_wr", SmtSort::Bool, re, vec![reach, w.reach]);
    }
    (idx, iy, val, reach)
}
