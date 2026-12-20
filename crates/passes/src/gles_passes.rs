use crate::error::PassError;
use crate::pass4_equiv::merge_decls;
use crate::sep_heap::{
    bv_bits_to_sort, node_is_opaque_tainted, value_to_bv_bits, AccessSpan, EffectFootprint,
    HeapRegionId, HelperFootprintSummary, SepHeap, SymByteRange, ValFootprintMap,
};
use crate::symmetry::{apply_2safety_symmetry_breaking, TwoSafetySymmetryContext};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use sv_gles_frontend::*;
use sv_ir::*;
use sv_smt::*;

#[derive(Debug, Clone)]
pub struct GlesPassOptions {
    pub unit_id: String,
    pub comparison: ComparisonSpec,
    pub dispatch_groups: Option<[u32; 3]>,
    pub precision_contract: GlesPrecisionContract,
    pub native_fp16_only: bool,
    pub fp_mode: FpModeKind,
    pub engine_flags: EngineFeatureFlags,
}

impl Default for GlesPassOptions {
    fn default() -> Self {
        Self {
            unit_id: "gles_unit".into(),
            comparison: ComparisonSpec::default(),
            dispatch_groups: None,
            precision_contract: GlesPrecisionContract::default(),
            native_fp16_only: false,
            fp_mode: FpModeKind::DualModeSymbolic,
            engine_flags: EngineFeatureFlags::default(),
        }
    }
}

/// Pass 1: GLES version/stage/layout integrity and EngineProfile resource/shared-memory budgets.
pub fn run_pass1_gles(
    unit_id: &str,
    module: &GlesModule,
    profile: Option<&EngineProfile>,
    contract: Option<&DomainContract>,
    dispatcher: &SolverDispatcher,
) -> Result<Vec<ObligationReceipt>, PassError> {
    let unit = unit_id;
    let vac_in = crate::pass4_equiv::structural_vacuity(unit, "pass1.gles.vacuity", contract)?;
    let vac = match UncheckedObligation::new("pass1", "pass1.gles.vacuity", unit)
        .audit_empty_opaque([])
        .verify_vacuity(&vac_in, dispatcher)
    {
        Ok(v) => v,
        Err(Ok(fail)) => return Ok(vec![fail.into_receipt(vec![])]),
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    let mut obs = Vec::new();
    let layout_errs: Vec<String> = module
        .blocks
        .iter()
        .filter_map(|b| b.layout_error.clone())
        .collect();
    let parse_ok = module.parse_errors.is_empty() && module.entry_function().is_some();
    obs.push(
        UncheckedObligation::new("pass1", "pass1.gles.parse", unit)
            .audit_empty_opaque([])
            .inherit_verified_vacuity(&vac, false)?
            .verify_structural(
                !parse_ok,
                dispatcher,
                format!(
                    "GLSL ES {} ({:?}) parsed cleanly (blocks={}, globals={}, funcs={})",
                    module.version,
                    module.stage,
                    module.blocks.len(),
                    module.globals.len(),
                    module.functions.len()
                ),
            )?,
    );
    if !layout_errs.is_empty() {
        obs.push(mk_gles_unknown(
            "pass1",
            "pass1.gles.layout",
            format!("interface block layout issue: {}", layout_errs.join("; ")),
        ));
    }

    if let Some(prof) = profile {
        let mut ssbos = 0u64;
        let mut ubos = 0u64;
        for blk in &module.blocks {
            if blk.storage == "buffer" {
                ssbos += 1;
            } else {
                ubos += 1;
            }
        }
        let mut checks = Vec::new();
        if let Some(rb) = &prof.register_budgets {
            if let Some(lim) = rb.max_uavs {
                checks.push(("max_ssbos", ssbos, u64::from(lim)));
            }
            if let Some(lim) = rb.max_cbvs {
                checks.push(("max_ubos", ubos, u64::from(lim)));
            }
        }
        if let (Some([lx, ly, lz]), Some(lim)) = (module.local_size, prof.max_workgroup_invocations)
        {
            checks.push((
                "max_workgroup_invocations",
                u64::from(lx) * u64::from(ly) * u64::from(lz),
                lim,
            ));
        }
        for (metric, actual, lim) in checks {
            let cid = format!("pass1.gles.budget.{metric}");
            obs.push(
                UncheckedObligation::new("pass1", &cid, unit)
                    .audit_empty_opaque([])
                    .inherit_verified_vacuity(&vac, false)?
                    .verify_structural(
                        actual > lim,
                        dispatcher,
                        format!("{metric}: {actual} <= {lim}"),
                    )?,
            );
        }
    }

    Ok(obs)
}

// ---------------------------------------------------------------------------
// Precision Realization Model & Symbolic Executor on SmtDag (NodeId(u32))
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GlesRealization {
    mediump_fp16: bool,
    lowp_fp16: bool,
    ftz_fp16: bool,
}

impl GlesRealization {
    fn label(self) -> String {
        format!(
            "mediump_float={},lowp_float={},ftz_fp16={}",
            if self.mediump_fp16 { "fp16" } else { "fp32" },
            if self.lowp_fp16 { "fp16" } else { "fp32" },
            self.ftz_fp16
        )
    }

    fn float_width(self, p: GlesPrecision) -> u16 {
        match p {
            GlesPrecision::Highp => 32,
            GlesPrecision::Mediump => {
                if self.mediump_fp16 {
                    16
                } else {
                    32
                }
            }
            GlesPrecision::Lowp => {
                if self.lowp_fp16 {
                    16
                } else {
                    32
                }
            }
        }
    }
}

fn build_realization_schedule(
    pc: &GlesPrecisionContract,
    fp_mode: FpModeKind,
) -> Vec<GlesRealization> {
    let mp_list: Vec<bool> = match pc.mediump_float.as_deref() {
        Some("fp16") => vec![true],
        Some("fp32") => vec![false],
        _ => vec![false, true],
    };
    let ftz_list: Vec<bool> = match pc.ftz_fp16 {
        Some(b) => vec![b],
        None if fp_mode == FpModeKind::StrictIeee => vec![false],
        None if fp_mode == FpModeKind::GpuFtzDaz => vec![true],
        None => vec![false, true],
    };
    let mut out = Vec::new();
    for &mp in &mp_list {
        let lp = match pc.lowp_float.as_deref() {
            Some("fp16") => true,
            Some("fp32") => false,
            _ => mp,
        };
        if mp || lp {
            for &ftz in &ftz_list {
                out.push(GlesRealization {
                    mediump_fp16: mp,
                    lowp_fp16: lp,
                    ftz_fp16: ftz,
                });
            }
        } else {
            out.push(GlesRealization {
                mediump_fp16: false,
                lowp_fp16: false,
                ftz_fp16: false,
            });
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct GlesSymScalar {
    node: NodeId,
    ty: GlesScalar,
    width: u16, // 1 for Bool, 16/32 for Float, 32 for Int/UInt
    precision: GlesPrecision,
    init: NodeId, // Bool node
}

#[derive(Debug, Clone)]
enum GlesSymVal {
    Scalar(GlesSymScalar),
    Vector {
        elem: GlesScalar,
        precision: GlesPrecision,
        comps: Vec<GlesSymScalar>,
    },
    Struct {
        name: String,
        fields: BTreeMap<String, GlesSymVal>,
    },
    BlockInstance {
        block_index: usize,
    },
}

#[derive(Debug, Clone)]
struct GlesWriteEvent {
    phys_key: String, // "buffer:b0:o0" | "out:loc0"
    index: Option<NodeId>,
    values: Vec<GlesSymScalar>,
    reach: NodeId,
}

#[derive(Debug, Clone)]
struct GlesDomainHazard {
    line: u32,
    check_id: &'static str,
    cond: NodeId,
    reach: NodeId,
    detail: String,
}

struct GlesExecTrace {
    gtid: [NodeId; 3],
    gid: [NodeId; 3],
    thread_bounds: Vec<String>,
    /// Canonical host FP32/BV32 symbols for contract binding: `"p.x"`, `"x"`, `"u"`, etc.
    host_symbols: BTreeMap<String, (NodeId, bool)>, // alias -> (raw_node, is_bv)
    writes: Vec<GlesWriteEvent>,
    stage_outputs: BTreeMap<String, (Vec<GlesSymScalar>, NodeId)>,
    frag_depth: Option<(GlesSymScalar, NodeId)>, // (val, written_cond)
    frag_depth_syntactic: bool,
    gl_position: Option<([GlesSymScalar; 4], [NodeId; 4])>, // (vals, per_comp_written)
    gl_position_syntactic: bool,
    gl_point_size_syntactic: bool,
    frag_coord_z: NodeId,
    uninit_reads: Vec<NodeId>,
    domain_hazards: Vec<GlesDomainHazard>,
    opaques: Vec<OpaqueRef>,
    barrier_reaches: Vec<NodeId>,
    used_math_sites: usize,
    sep_heap_stats: SepHeapReceiptStats,
    sep_heap: Option<SepHeap>,
}

struct GlesSymExec<'a> {
    module: &'a GlesModule,
    dag: &'a mut SmtDag,
    side: &'a str,
    lane_tag: &'a str,
    realization: GlesRealization,
    enable_sep_heap: bool,
    sep_heap: SepHeap,
    var_footprints: ValFootprintMap,
    stmt_read_spans: Vec<AccessSpan>,
    /// Lexical local frame stack (current function's locals/params ONLY — helpers NEVER see caller's frame!).
    frames: Vec<BTreeMap<String, GlesSymVal>>,
    /// Module-scope mutable storage: SSBO scalar fields (e.g. `phys:buffer:b1:o0`), stage outputs, private globals.
    module_storage: BTreeMap<String, GlesSymVal>,
    /// Builtin output trackers (`gl_FragDepth`, `gl_Position`, `gl_PointSize`).
    frag_depth: Option<(GlesSymScalar, NodeId)>,
    gl_position: Option<([GlesSymScalar; 4], [NodeId; 4])>,
    reach: NodeId,
    has_returned: NodeId,
    discarded: NodeId,
    helper_return_val: Option<GlesSymVal>,
    call_depth: usize,
    trace: GlesExecTrace,
}

impl<'a> GlesSymExec<'a> {
    fn execute_with_flags(
        module: &'a GlesModule,
        dag: &'a mut SmtDag,
        side: &'a str,
        lane_tag: &'a str,
        realization: GlesRealization,
        dispatch_groups: Option<[u32; 3]>,
        enable_sep_heap: bool,
    ) -> GlesExecTrace {
        let suf = if lane_tag.is_empty() {
            String::new()
        } else {
            format!("_{lane_tag}")
        };
        let gtid = [
            dag.declare_const(format!("gles_gtid_x{suf}"), SmtSort::Bv(32)),
            dag.declare_const(format!("gles_gtid_y{suf}"), SmtSort::Bv(32)),
            dag.declare_const(format!("gles_gtid_z{suf}"), SmtSort::Bv(32)),
        ];
        let gid = [
            dag.declare_const("gles_gid_x", SmtSort::Bv(32)),
            dag.declare_const("gles_gid_y", SmtSort::Bv(32)),
            dag.declare_const("gles_gid_z", SmtSort::Bv(32)),
        ];
        let mut thread_bounds = Vec::new();
        let [lx, ly, lz] = module.local_size.unwrap_or([1, 1, 1]);
        if module.stage == ShaderStage::Cs {
            thread_bounds.push(format!("(bvult {} #x{lx:08x})", dag.name(gtid[0])));
            thread_bounds.push(format!("(bvult {} #x{ly:08x})", dag.name(gtid[1])));
            thread_bounds.push(format!("(bvult {} #x{lz:08x})", dag.name(gtid[2])));
            if let Some([gx, gy, gz]) = dispatch_groups {
                thread_bounds.push(format!("(bvult {} #x{gx:08x})", dag.name(gid[0])));
                thread_bounds.push(format!("(bvult {} #x{gy:08x})", dag.name(gid[1])));
                thread_bounds.push(format!("(bvult {} #x{gz:08x})", dag.name(gid[2])));
            }
        }

        let frag_coord_z = dag.declare_const(format!("gles_gl_FragCoord_z{suf}"), SmtSort::Fp(32));
        let init_true = dag.lit_bool(true);
        let init_false = dag.lit_bool(false);

        let (fd_syn, pos_syn, ps_syn) = scan_syntactic_builtin_writes(module);

        let mut exec = Self {
            module,
            dag,
            side,
            lane_tag,
            realization,
            enable_sep_heap,
            sep_heap: if enable_sep_heap {
                SepHeap::new()
            } else {
                SepHeap::default()
            },
            var_footprints: ValFootprintMap::new(),
            stmt_read_spans: Vec::new(),
            frames: vec![BTreeMap::new()],
            module_storage: BTreeMap::new(),
            frag_depth: None,
            gl_position: None,
            reach: init_true,
            has_returned: init_false,
            discarded: init_false,
            helper_return_val: None,
            call_depth: 0,
            trace: GlesExecTrace {
                gtid,
                gid,
                thread_bounds,
                host_symbols: BTreeMap::new(),
                writes: Vec::new(),
                stage_outputs: BTreeMap::new(),
                frag_depth: None,
                frag_depth_syntactic: fd_syn,
                gl_position: None,
                gl_position_syntactic: pos_syn,
                gl_point_size_syntactic: ps_syn,
                frag_coord_z,
                uninit_reads: Vec::new(),
                domain_hazards: Vec::new(),
                opaques: Vec::new(),
                barrier_reaches: Vec::new(),
                used_math_sites: 0,
                sep_heap_stats: if enable_sep_heap {
                    SepHeapReceiptStats::enabled_empty()
                } else {
                    SepHeapReceiptStats::disabled()
                },
                sep_heap: None,
            },
        };

        exec.init_module_globals_and_blocks();
        if let Some(entry) = module.entry_function() {
            exec.exec_stmts(&entry.body);
        }
        exec.finalize_outputs();
        if exec.enable_sep_heap {
            exec.trace.sep_heap_stats = exec.sep_heap.stats.clone();
            exec.trace.sep_heap = Some(exec.sep_heap);
        }
        exec.trace
    }

    fn active_reach(&mut self) -> NodeId {
        let t = self.dag.lit_bool(true);
        let f = self.dag.lit_bool(false);
        if self.reach == t && self.has_returned == f && self.discarded == f {
            return t;
        }
        if self.reach == f || self.has_returned == t || self.discarded == t {
            return f;
        }
        let mut parts = vec![self.dag.name(self.reach).to_owned()];
        let mut deps = vec![self.reach];
        if self.has_returned != f {
            parts.push(format!("(not {})", self.dag.name(self.has_returned)));
            deps.push(self.has_returned);
        }
        if self.discarded != f {
            parts.push(format!("(not {})", self.dag.name(self.discarded)));
            deps.push(self.discarded);
        }
        if parts.len() == 1 {
            return self.reach;
        }
        let e = format!("(and {})", parts.join(" "));
        self.dag.define("gles_act", SmtSort::Bool, e, deps)
    }

    fn init_module_globals_and_blocks(&mut self) {
        let t = self.dag.lit_bool(true);
        // 1. Register canonical host FP32/BV32 leaves for all UBO/SSBO fields
        let mut block_bindings = BTreeSet::new();
        for (bi, blk) in self.module.blocks.iter().enumerate() {
            if self.enable_sep_heap
                && !block_bindings.insert((&blk.storage, blk.layout.binding.unwrap_or(bi as u32)))
            {
                self.trace.opaques.push(OpaqueRef {
                    node: blk.block_name.clone(),
                    op_name: "buffer binding alias".into(),
                    reason: "multiple block layouts on one binding require a shared byte view"
                        .into(),
                });
            }
            if let Some(ref err) = blk.layout_error {
                self.trace.opaques.push(OpaqueRef {
                    node: blk.block_name.clone(),
                    op_name: "block_layout".into(),
                    reason: err.clone(),
                });
            }
            let bind = blk.layout.binding.unwrap_or(bi as u32);
            for fl in &blk.fields {
                if matches!(fl.ty, GlesType::Array { .. }) {
                    continue;
                }
                let off = fl.computed_byte_offset.unwrap_or(0);
                let phys = format!("phys:{}:b{bind}:o{off}", blk.storage);
                let raw_val = self.make_host_buffer_leaf(
                    &phys,
                    &fl.ty,
                    fl.precision,
                    blk.instance_name.as_deref(),
                    &fl.name,
                );
                self.module_storage.insert(phys, raw_val);
            }
        }
        // 2. Register standalone uniforms, stage ins/outs, and private mutable globals
        for g in &self.module.globals {
            match g.storage.as_str() {
                "uniform" => {
                    let v = self.make_host_buffer_leaf(
                        &format!("uni:{}", g.name),
                        &g.ty,
                        g.precision,
                        None,
                        &g.name,
                    );
                    self.module_storage.insert(format!("global:{}", g.name), v);
                }
                "in" => {
                    let loc = g.layout.location.unwrap_or(0);
                    let v = self.make_host_buffer_leaf(
                        &format!("in:loc{loc}_{}", g.name),
                        &g.ty,
                        g.precision,
                        None,
                        &g.name,
                    );
                    self.module_storage.insert(format!("global:{}", g.name), v);
                }
                "out" => {
                    let v = self.make_uninit_val(&g.ty, g.precision);
                    self.module_storage.insert(format!("global:{}", g.name), v);
                }
                "private" | "const" => {
                    let v = if let Some(ref init_e) = g.init {
                        let ev = self.eval_expr(init_e);
                        self.convert_val(ev, &g.ty, g.precision)
                    } else {
                        self.make_uninit_val(&g.ty, g.precision)
                    };
                    let marked = mark_gles_init(v, t);
                    self.module_storage
                        .insert(format!("global:{}", g.name), marked);
                }
                _ => {}
            }
        }
    }

    /// Create canonical 32-bit host leaf(s) for UBO/SSBO/uniform fields and register contract aliases
    /// (`p.x`, `x`, `p.x.x`, `x.x`). Note: `module_storage` holds the **raw 32-bit host value**;
    /// precision conversion to `fp16` happens on read (`load_with_precision`) so host contract
    /// symbols ALWAYS bind to raw FP32!
    fn make_host_buffer_leaf(
        &mut self,
        phys_key: &str,
        ty: &GlesType,
        prec: GlesPrecision,
        inst_name: Option<&str>,
        field_name: &str,
    ) -> GlesSymVal {
        let t = self.dag.lit_bool(true);
        let safe: String = phys_key
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        match ty {
            GlesType::Scalar(sc) => {
                let (sort, is_bv) = gles_host_sort(*sc);
                let n = self.dag.declare_const(format!("gles_{safe}"), sort);
                self.trace
                    .host_symbols
                    .insert(field_name.to_string(), (n, is_bv));
                if let Some(inst) = inst_name {
                    self.trace
                        .host_symbols
                        .insert(format!("{inst}.{field_name}"), (n, is_bv));
                }
                GlesSymVal::Scalar(GlesSymScalar {
                    node: n,
                    ty: *sc,
                    width: if *sc == GlesScalar::Bool { 1 } else { 32 },
                    precision: prec,
                    init: t,
                })
            }
            GlesType::Vector { elem, len } => {
                let (sort, is_bv) = gles_host_sort(*elem);
                let axes = ['x', 'y', 'z', 'w'];
                let mut comps = Vec::with_capacity(usize::from(*len));
                for c in 0..usize::from(*len) {
                    let n = self.dag.declare_const(format!("gles_{safe}_c{c}"), sort);
                    let ax = axes[c.min(3)];
                    self.trace
                        .host_symbols
                        .insert(format!("{field_name}.{ax}"), (n, is_bv));
                    if let Some(inst) = inst_name {
                        self.trace
                            .host_symbols
                            .insert(format!("{inst}.{field_name}.{ax}"), (n, is_bv));
                    }
                    comps.push(GlesSymScalar {
                        node: n,
                        ty: *elem,
                        width: if *elem == GlesScalar::Bool { 1 } else { 32 },
                        precision: prec,
                        init: t,
                    });
                }
                GlesSymVal::Vector {
                    elem: *elem,
                    precision: prec,
                    comps,
                }
            }
            _ => self.make_uninit_val(ty, prec),
        }
    }

    fn flush_fp16(&mut self, h: NodeId) -> NodeId {
        if !self.realization.ftz_fp16 {
            return h;
        }
        let ze = format!(
            "(ite (fp.isNegative {}) (_ -zero 5 11) (_ +zero 5 11))",
            self.dag.name(h)
        );
        let z = self.dag.define("gl_hz", SmtSort::Fp(16), ze, vec![h]);
        let fe = format!(
            "(ite (fp.isSubnormal {}) {} {})",
            self.dag.name(h),
            self.dag.name(z),
            self.dag.name(h)
        );
        self.dag.define("gl_hftz", SmtSort::Fp(16), fe, vec![h, z])
    }

    fn narrow_scalar_for_precision(
        &mut self,
        s: GlesSymScalar,
        target_prec: GlesPrecision,
    ) -> GlesSymScalar {
        if !s.ty.is_float() {
            return GlesSymScalar {
                precision: target_prec,
                ..s
            };
        }
        let target_w = self.realization.float_width(target_prec);
        let node = match (s.width, target_w) {
            (32, 16) => {
                let e = format!("((_ to_fp 5 11) RNE {})", self.dag.name(s.node));
                let h = self.dag.define("gl_f2h", SmtSort::Fp(16), e, vec![s.node]);
                self.flush_fp16(h)
            }
            (16, 32) => {
                let h = self.flush_fp16(s.node);
                let e = format!("((_ to_fp 8 24) RNE {})", self.dag.name(h));
                self.dag.define("gl_h2f", SmtSort::Fp(32), e, vec![h])
            }
            (16, 16) => self.flush_fp16(s.node),
            _ => s.node,
        };
        GlesSymScalar {
            node,
            ty: s.ty,
            width: target_w,
            precision: target_prec,
            init: s.init,
        }
    }

    fn load_with_precision(&mut self, v: GlesSymVal, prec: GlesPrecision) -> GlesSymVal {
        match v {
            GlesSymVal::Scalar(s) => GlesSymVal::Scalar(self.narrow_scalar_for_precision(s, prec)),
            GlesSymVal::Vector { elem, comps, .. } => GlesSymVal::Vector {
                elem,
                precision: prec,
                comps: comps
                    .into_iter()
                    .map(|c| self.narrow_scalar_for_precision(c, prec))
                    .collect(),
            },
            other => other,
        }
    }

    fn make_uninit_val(&mut self, ty: &GlesType, prec: GlesPrecision) -> GlesSymVal {
        let f = self.dag.lit_bool(false);
        match ty {
            GlesType::Scalar(sc) => {
                let w = if *sc == GlesScalar::Bool {
                    1
                } else if *sc == GlesScalar::Float {
                    self.realization.float_width(prec)
                } else {
                    32
                };
                GlesSymVal::Scalar(GlesSymScalar {
                    node: self.zero_scalar(*sc, w),
                    ty: *sc,
                    width: w,
                    precision: prec,
                    init: f,
                })
            }
            GlesType::Vector { elem, len } => {
                let w = if *elem == GlesScalar::Bool {
                    1
                } else if *elem == GlesScalar::Float {
                    self.realization.float_width(prec)
                } else {
                    32
                };
                let z = self.zero_scalar(*elem, w);
                GlesSymVal::Vector {
                    elem: *elem,
                    precision: prec,
                    comps: vec![
                        GlesSymScalar {
                            node: z,
                            ty: *elem,
                            width: w,
                            precision: prec,
                            init: f,
                        };
                        usize::from(*len)
                    ],
                }
            }
            GlesType::Struct(st_name) => {
                let mut fields = BTreeMap::new();
                if let Some(st) = self.module.structs.get(st_name).cloned() {
                    for fl in st.fields {
                        fields.insert(fl.name, self.make_uninit_val(&fl.ty, fl.precision));
                    }
                }
                GlesSymVal::Struct {
                    name: st_name.clone(),
                    fields,
                }
            }
            _ => GlesSymVal::Scalar(GlesSymScalar {
                node: self.dag.lit_bv(0, 32),
                ty: GlesScalar::UInt,
                width: 32,
                precision: prec,
                init: f,
            }),
        }
    }

    fn zero_scalar(&mut self, sc: GlesScalar, w: u16) -> NodeId {
        match (sc, w) {
            (GlesScalar::Bool, _) => self.dag.lit_bool(false),
            (GlesScalar::Float, 16) => {
                self.dag
                    .define("gl_h0", SmtSort::Fp(16), "((_ to_fp 5 11) #x0000)", vec![])
            }
            (GlesScalar::Float, _) => self.dag.lit_f32(0.0),
            _ => self.dag.lit_bv(0, 32),
        }
    }

    fn lit_float(&mut self, v: f64, prec: GlesPrecision) -> GlesSymScalar {
        let t = self.dag.lit_bool(true);
        let w = self.realization.float_width(prec);
        let f32_n = self.dag.lit_f32(v as f32);
        let s32 = GlesSymScalar {
            node: f32_n,
            ty: GlesScalar::Float,
            width: 32,
            precision: prec,
            init: t,
        };
        if w == 16 {
            self.narrow_scalar_for_precision(s32, prec)
        } else {
            s32
        }
    }

    fn record_read_init(&mut self, v: &GlesSymVal) {
        let act = self.active_reach();
        let t = self.dag.lit_bool(true);
        match v {
            GlesSymVal::Scalar(s) => {
                if s.init != t {
                    let ge = format!(
                        "(and {} (not {}))",
                        self.dag.name(act),
                        self.dag.name(s.init)
                    );
                    let g = self
                        .dag
                        .define("gl_uninit", SmtSort::Bool, ge, vec![act, s.init]);
                    self.trace.uninit_reads.push(g);
                }
            }
            GlesSymVal::Vector { comps, .. } => {
                for c in comps {
                    if c.init != t {
                        let ge = format!(
                            "(and {} (not {}))",
                            self.dag.name(act),
                            self.dag.name(c.init)
                        );
                        let g = self
                            .dag
                            .define("gl_uninit", SmtSort::Bool, ge, vec![act, c.init]);
                        self.trace.uninit_reads.push(g);
                    }
                }
            }
            GlesSymVal::Struct { fields, .. } => {
                for fv in fields.values() {
                    self.record_read_init(fv);
                }
            }
            GlesSymVal::BlockInstance { .. } => {}
        }
    }

    fn convert_scalar(
        &mut self,
        src: GlesSymScalar,
        dst_ty: GlesScalar,
        dst_prec: GlesPrecision,
    ) -> GlesSymScalar {
        if src.ty == dst_ty {
            return self.narrow_scalar_for_precision(src, dst_prec);
        }
        let dst_w = if dst_ty == GlesScalar::Bool {
            1
        } else if dst_ty == GlesScalar::Float {
            self.realization.float_width(dst_prec)
        } else {
            32
        };
        let node = match (src.ty, dst_ty) {
            (GlesScalar::Int, GlesScalar::UInt) | (GlesScalar::UInt, GlesScalar::Int) => src.node,
            (GlesScalar::Int | GlesScalar::UInt, GlesScalar::Float) => {
                let (eb, sb) = if dst_w == 16 { (5, 11) } else { (8, 24) };
                let op = if src.ty.is_signed_int() {
                    "to_fp"
                } else {
                    "to_fp_unsigned"
                };
                let e = format!("((_ {op} {eb} {sb}) RNE {})", self.dag.name(src.node));
                let n = self
                    .dag
                    .define("gl_i2f", SmtSort::Fp(dst_w), e, vec![src.node]);
                if dst_w == 16 {
                    self.flush_fp16(n)
                } else {
                    n
                }
            }
            (GlesScalar::Float, GlesScalar::Int | GlesScalar::UInt) => {
                let f32_n = self
                    .narrow_scalar_for_precision(src, GlesPrecision::Highp)
                    .node;
                let op = if dst_ty.is_signed_int() {
                    "fp.to_sbv"
                } else {
                    "fp.to_ubv"
                };
                let e = format!("((_ {op} 32) RTZ {})", self.dag.name(f32_n));
                self.dag.define("gl_f2i", SmtSort::Bv(32), e, vec![f32_n])
            }
            (GlesScalar::Bool, GlesScalar::Int | GlesScalar::UInt) => {
                let one = self.dag.lit_bv(1, 32);
                let zero = self.dag.lit_bv(0, 32);
                let e = format!(
                    "(ite {} {} {})",
                    self.dag.name(src.node),
                    self.dag.name(one),
                    self.dag.name(zero)
                );
                self.dag
                    .define("gl_b2i", SmtSort::Bv(32), e, vec![src.node, one, zero])
            }
            (GlesScalar::Int | GlesScalar::UInt, GlesScalar::Bool) => {
                let z = self.dag.lit_bv(0, 32);
                let e = format!(
                    "(distinct {} {})",
                    self.dag.name(src.node),
                    self.dag.name(z)
                );
                self.dag
                    .define("gl_i2b", SmtSort::Bool, e, vec![src.node, z])
            }
            (GlesScalar::Float, GlesScalar::Bool) => {
                let e = format!("(not (fp.isZero {}))", self.dag.name(src.node));
                self.dag.define("gl_f2b", SmtSort::Bool, e, vec![src.node])
            }
            (GlesScalar::Bool, GlesScalar::Float) => {
                let one = self.lit_float(1.0, dst_prec).node;
                let zero = self.lit_float(0.0, dst_prec).node;
                let e = format!(
                    "(ite {} {} {})",
                    self.dag.name(src.node),
                    self.dag.name(one),
                    self.dag.name(zero)
                );
                self.dag
                    .define("gl_b2f", SmtSort::Fp(dst_w), e, vec![src.node, one, zero])
            }
            _ => src.node,
        };
        GlesSymScalar {
            node,
            ty: dst_ty,
            width: dst_w,
            precision: dst_prec,
            init: src.init,
        }
    }

    fn convert_val(
        &mut self,
        val: GlesSymVal,
        target: &GlesType,
        prec: GlesPrecision,
    ) -> GlesSymVal {
        match (val, target) {
            (GlesSymVal::Scalar(s), GlesType::Scalar(dt)) => {
                GlesSymVal::Scalar(self.convert_scalar(s, *dt, prec))
            }
            (GlesSymVal::Scalar(s), GlesType::Vector { elem, len }) => {
                let c = self.convert_scalar(s, *elem, prec);
                GlesSymVal::Vector {
                    elem: *elem,
                    precision: prec,
                    comps: vec![c; usize::from(*len)],
                }
            }
            (GlesSymVal::Vector { comps, .. }, GlesType::Vector { elem, len }) => {
                let mut out = Vec::with_capacity(usize::from(*len));
                for i in 0..usize::from(*len) {
                    if let Some(sc) = comps.get(i).copied().or_else(|| comps.first().copied()) {
                        out.push(self.convert_scalar(sc, *elem, prec));
                    }
                }
                GlesSymVal::Vector {
                    elem: *elem,
                    precision: prec,
                    comps: out,
                }
            }
            (GlesSymVal::Vector { comps, .. }, GlesType::Scalar(dt)) => {
                if let Some(first) = comps.first().copied() {
                    GlesSymVal::Scalar(self.convert_scalar(first, *dt, prec))
                } else {
                    self.make_uninit_val(target, prec)
                }
            }
            (other, _) => other,
        }
    }

    fn select_scalar(&mut self, cond: NodeId, t: GlesSymScalar, f: GlesSymScalar) -> GlesSymScalar {
        let bt = self.dag.lit_bool(true);
        let bf = self.dag.lit_bool(false);
        if cond == bt {
            return t;
        }
        if cond == bf {
            return f;
        }
        let target_prec = t.precision.max_prec(f.precision);
        let t_c = self.convert_scalar(t, t.ty, target_prec);
        let f_c = self.convert_scalar(f, t.ty, target_prec);
        let sort = scalar_sort(t_c.ty, t_c.width);
        let ve = format!(
            "(ite {} {} {})",
            self.dag.name(cond),
            self.dag.name(t_c.node),
            self.dag.name(f_c.node)
        );
        let node = self
            .dag
            .define("gl_sel", sort, ve, vec![cond, t_c.node, f_c.node]);
        let init = if t_c.init == f_c.init {
            t_c.init
        } else {
            let ie = format!(
                "(ite {} {} {})",
                self.dag.name(cond),
                self.dag.name(t_c.init),
                self.dag.name(f_c.init)
            );
            self.dag
                .define("gl_seli", SmtSort::Bool, ie, vec![cond, t_c.init, f_c.init])
        };
        GlesSymScalar {
            node,
            ty: t_c.ty,
            width: t_c.width,
            precision: target_prec,
            init,
        }
    }

    fn select_val(&mut self, cond: NodeId, t: GlesSymVal, f: GlesSymVal) -> GlesSymVal {
        let bt = self.dag.lit_bool(true);
        let bf = self.dag.lit_bool(false);
        if cond == bt {
            return t;
        }
        if cond == bf {
            return f;
        }
        match (t, f) {
            (GlesSymVal::Scalar(a), GlesSymVal::Scalar(b)) => {
                GlesSymVal::Scalar(self.select_scalar(cond, a, b))
            }
            (
                GlesSymVal::Vector {
                    elem,
                    precision: pa,
                    comps: ca,
                },
                GlesSymVal::Vector {
                    precision: pb,
                    comps: cb,
                    ..
                },
            ) => {
                let comps = ca
                    .into_iter()
                    .zip(cb)
                    .map(|(a, b)| self.select_scalar(cond, a, b))
                    .collect();
                GlesSymVal::Vector {
                    elem,
                    precision: pa.max_prec(pb),
                    comps,
                }
            }
            (
                GlesSymVal::Struct { name, fields: fa },
                GlesSymVal::Struct { fields: mut fb, .. },
            ) => {
                let mut fields = BTreeMap::new();
                for (k, va) in fa {
                    if let Some(vb) = fb.remove(&k) {
                        fields.insert(k, self.select_val(cond, va, vb));
                    } else {
                        fields.insert(k, va);
                    }
                }
                GlesSymVal::Struct { name, fields }
            }
            (a, _) => a,
        }
    }

    fn exec_stmts(&mut self, stmts: &[GlesStmt]) {
        for st in stmts {
            self.exec_stmt(st);
        }
    }

    fn exec_stmt(&mut self, st: &GlesStmt) {
        match st {
            GlesStmt::Block(b) => {
                // Scoped inner block in GLSL: save shadowed local names cleanly
                let saved_keys: BTreeSet<String> = self
                    .frames
                    .last()
                    .map(|f| f.keys().cloned().collect())
                    .unwrap_or_default();
                let saved_vals = self.frames.last().cloned().unwrap_or_default();
                self.exec_stmts(b);
                if let Some(cur) = self.frames.last_mut() {
                    cur.retain(|k, _| saved_keys.contains(k));
                    for (k, v) in saved_vals {
                        cur.entry(k).or_insert(v);
                    }
                }
            }
            GlesStmt::Unsupported { kind, detail } => {
                self.trace.opaques.push(OpaqueRef {
                    node: kind.clone(),
                    op_name: kind.clone(),
                    reason: detail.clone(),
                });
            }
            GlesStmt::Discard => {
                let act = self.active_reach();
                let de = format!(
                    "(or {} {})",
                    self.dag.name(self.discarded),
                    self.dag.name(act)
                );
                self.discarded =
                    self.dag
                        .define("gl_disc", SmtSort::Bool, de, vec![self.discarded, act]);
            }
            GlesStmt::VarDecl {
                ty,
                precision,
                name,
                init,
            } => {
                let val = if let Some(ie) = init {
                    self.stmt_read_spans.clear();
                    let ev = self.eval_expr(ie);
                    self.record_read_init(&ev);
                    if self.enable_sep_heap {
                        let spans = std::mem::take(&mut self.stmt_read_spans);
                        self.var_footprints.record(name.clone(), spans);
                    }
                    self.convert_val(ev, ty, *precision)
                } else {
                    self.make_uninit_val(ty, *precision)
                };
                if let Some(frame) = self.frames.last_mut() {
                    frame.insert(name.clone(), val);
                }
            }
            GlesStmt::Assign { lhs, op, rhs, line } => {
                self.stmt_read_spans.clear();
                let rval = self.eval_expr(rhs);
                self.record_read_init(&rval);
                let final_rhs = if op == "=" {
                    rval
                } else {
                    let cur = self.eval_expr(lhs);
                    self.record_read_init(&cur);
                    let bin = op.trim_end_matches('=');
                    self.eval_binary_val(bin, cur, rval, *line)
                };
                if self.enable_sep_heap {
                    if let GlesExpr::Ident(vname) = lhs {
                        let spans = std::mem::take(&mut self.stmt_read_spans);
                        self.var_footprints.record(vname.clone(), spans);
                    }
                }
                self.assign_lvalue(lhs, final_rhs, false);
            }
            GlesStmt::Expr(e) => {
                let _ = self.eval_expr(e);
            }
            GlesStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cv = self.eval_expr(cond);
                self.record_read_init(&cv);
                let cbool = self.val_as_bool(&cv);
                let saved_reach = self.reach;
                let saved_frame = self.frames.last().cloned().unwrap_or_default();
                let saved_storage = self.module_storage.clone();
                let saved_fd = self.frag_depth;
                let saved_pos = self.gl_position;

                // Then arm
                let th_e = format!(
                    "(and {} {})",
                    self.dag.name(saved_reach),
                    self.dag.name(cbool)
                );
                self.reach =
                    self.dag
                        .define("gl_th", SmtSort::Bool, th_e, vec![saved_reach, cbool]);
                self.exec_stmts(then_body);
                let then_frame = self.frames.last().cloned().unwrap_or_default();
                let then_storage = self.module_storage.clone();
                let then_fd = self.frag_depth;
                let then_pos = self.gl_position;

                // Else arm
                if let Some(cur) = self.frames.last_mut() {
                    *cur = saved_frame;
                }
                self.module_storage = saved_storage;
                self.frag_depth = saved_fd;
                self.gl_position = saved_pos;
                let el_e = format!(
                    "(and {} (not {}))",
                    self.dag.name(saved_reach),
                    self.dag.name(cbool)
                );
                self.reach =
                    self.dag
                        .define("gl_el", SmtSort::Bool, el_e, vec![saved_reach, cbool]);
                self.exec_stmts(else_body);
                let else_frame = self.frames.last().cloned().unwrap_or_default();
                let else_storage = self.module_storage.clone();
                let else_fd = self.frag_depth;
                let else_pos = self.gl_position;

                // Merge frame, module storage, and builtin outputs!
                self.reach = saved_reach;
                let mut merged_frame = BTreeMap::new();
                for (k, ev) in else_frame {
                    if let Some(tv) = then_frame.get(&k) {
                        merged_frame.insert(k, self.select_val(cbool, tv.clone(), ev));
                    } else {
                        merged_frame.insert(k, ev);
                    }
                }
                if let Some(cur) = self.frames.last_mut() {
                    *cur = merged_frame;
                }

                let mut merged_st = BTreeMap::new();
                for (k, ev) in else_storage {
                    if let Some(tv) = then_storage.get(&k) {
                        merged_st.insert(k, self.select_val(cbool, tv.clone(), ev));
                    } else {
                        merged_st.insert(k, ev);
                    }
                }
                for (k, tv) in then_storage {
                    merged_st.entry(k).or_insert(tv);
                }
                self.module_storage = merged_st;

                // Merge gl_FragDepth (always highp float!)
                self.frag_depth = self.merge_opt_frag_depth(cbool, then_fd, else_fd);
                // Merge gl_Position (always highp vec4!)
                self.gl_position = self.merge_opt_position(cbool, then_pos, else_pos);
            }
            GlesStmt::Return(expr_opt) => {
                let act = self.active_reach();
                if let Some(e) = expr_opt {
                    let ev = self.eval_expr(e);
                    self.record_read_init(&ev);
                    if let Some(prev) = self.helper_return_val.take() {
                        self.helper_return_val = Some(self.select_val(act, ev, prev));
                    } else {
                        self.helper_return_val = Some(ev);
                    }
                }
                let hr_e = format!(
                    "(or {} {})",
                    self.dag.name(self.has_returned),
                    self.dag.name(act)
                );
                self.has_returned =
                    self.dag
                        .define("gl_ret", SmtSort::Bool, hr_e, vec![self.has_returned, act]);
            }
        }
    }

    fn merge_opt_frag_depth(
        &mut self,
        cond: NodeId,
        t_fd: Option<(GlesSymScalar, NodeId)>,
        e_fd: Option<(GlesSymScalar, NodeId)>,
    ) -> Option<(GlesSymScalar, NodeId)> {
        let f = self.dag.lit_bool(false);
        let z = GlesSymScalar {
            node: self.dag.lit_f32(0.0),
            ty: GlesScalar::Float,
            width: 32,
            precision: GlesPrecision::Highp,
            init: f,
        };
        match (t_fd, e_fd) {
            (None, None) => None,
            (Some((tv, tw)), Some((ev, ew))) => {
                let mv = self.select_scalar(cond, tv, ev);
                let we = format!(
                    "(ite {} {} {})",
                    self.dag.name(cond),
                    self.dag.name(tw),
                    self.dag.name(ew)
                );
                let mw = self
                    .dag
                    .define("gl_fdw", SmtSort::Bool, we, vec![cond, tw, ew]);
                Some((mv, mw))
            }
            (Some((tv, tw)), None) => {
                let mv = self.select_scalar(cond, tv, z);
                let we = format!("(and {} {})", self.dag.name(cond), self.dag.name(tw));
                let mw = self.dag.define("gl_fdw", SmtSort::Bool, we, vec![cond, tw]);
                Some((mv, mw))
            }
            (None, Some((ev, ew))) => {
                let mv = self.select_scalar(cond, z, ev);
                let we = format!("(and (not {}) {})", self.dag.name(cond), self.dag.name(ew));
                let mw = self.dag.define("gl_fdw", SmtSort::Bool, we, vec![cond, ew]);
                Some((mv, mw))
            }
        }
    }

    fn merge_opt_position(
        &mut self,
        cond: NodeId,
        t_p: Option<([GlesSymScalar; 4], [NodeId; 4])>,
        e_p: Option<([GlesSymScalar; 4], [NodeId; 4])>,
    ) -> Option<([GlesSymScalar; 4], [NodeId; 4])> {
        let f = self.dag.lit_bool(false);
        let z = GlesSymScalar {
            node: self.dag.lit_f32(0.0),
            ty: GlesScalar::Float,
            width: 32,
            precision: GlesPrecision::Highp,
            init: f,
        };
        let z4 = [z; 4];
        let f4 = [f; 4];
        match (t_p, e_p) {
            (None, None) => None,
            (a, b) => {
                let (tv, tw) = a.unwrap_or((z4, f4));
                let (ev, ew) = b.unwrap_or((z4, f4));
                let mut mv = z4;
                let mut mw = f4;
                for i in 0..4 {
                    mv[i] = self.select_scalar(cond, tv[i], ev[i]);
                    let we = format!(
                        "(ite {} {} {})",
                        self.dag.name(cond),
                        self.dag.name(tw[i]),
                        self.dag.name(ew[i])
                    );
                    mw[i] = self
                        .dag
                        .define("gl_posw", SmtSort::Bool, we, vec![cond, tw[i], ew[i]]);
                }
                Some((mv, mw))
            }
        }
    }

    /// Assign an expression value to an lvalue. When `preserve_rhs_init` is true (`out` parameter
    /// copy-back!), per-leaf `init` flags from `rhs` are preserved rather than forced to `true`!
    fn assign_lvalue(&mut self, lhs: &GlesExpr, rhs: GlesSymVal, preserve_rhs_init: bool) {
        let act = self.active_reach();
        let t = self.dag.lit_bool(true);
        let prepared = if preserve_rhs_init {
            rhs
        } else {
            mark_gles_init(rhs, t)
        };

        match lhs {
            GlesExpr::Ident(name) => {
                if name == "gl_FragDepth" {
                    let sc = self
                        .val_to_scalars(&prepared)
                        .into_iter()
                        .next()
                        .map(|s| self.convert_scalar(s, GlesScalar::Float, GlesPrecision::Highp))
                        .unwrap_or(GlesSymScalar {
                            node: self.dag.lit_f32(0.0),
                            ty: GlesScalar::Float,
                            width: 32,
                            precision: GlesPrecision::Highp,
                            init: t,
                        });
                    let w_cond = if preserve_rhs_init {
                        let e = format!("(and {} {})", self.dag.name(act), self.dag.name(sc.init));
                        self.dag
                            .define("gl_fdwi", SmtSort::Bool, e, vec![act, sc.init])
                    } else {
                        act
                    };
                    let next = match self.frag_depth {
                        Some((prev_v, prev_w)) => {
                            let mv = self.select_scalar(act, sc, prev_v);
                            let we =
                                format!("(or {} {})", self.dag.name(w_cond), self.dag.name(prev_w));
                            let mw =
                                self.dag
                                    .define("gl_fdw", SmtSort::Bool, we, vec![w_cond, prev_w]);
                            (mv, mw)
                        }
                        None => (sc, w_cond),
                    };
                    self.frag_depth = Some(next);
                    return;
                }
                if name == "gl_Position" {
                    let scs = self.val_to_scalars(&prepared);
                    let f = self.dag.lit_bool(false);
                    let z = GlesSymScalar {
                        node: self.dag.lit_f32(0.0),
                        ty: GlesScalar::Float,
                        width: 32,
                        precision: GlesPrecision::Highp,
                        init: f,
                    };
                    let (mut cur_v, mut cur_w) = self.gl_position.unwrap_or(([z; 4], [f; 4]));
                    for i in 0..4 {
                        if let Some(src) = scs.get(i).copied().or_else(|| scs.first().copied()) {
                            let conv =
                                self.convert_scalar(src, GlesScalar::Float, GlesPrecision::Highp);
                            cur_v[i] = self.select_scalar(act, conv, cur_v[i]);
                            let wc = if preserve_rhs_init {
                                let e = format!(
                                    "(and {} {})",
                                    self.dag.name(act),
                                    self.dag.name(conv.init)
                                );
                                self.dag
                                    .define("gl_pwi", SmtSort::Bool, e, vec![act, conv.init])
                            } else {
                                act
                            };
                            let we =
                                format!("(or {} {})", self.dag.name(wc), self.dag.name(cur_w[i]));
                            cur_w[i] =
                                self.dag
                                    .define("gl_posw", SmtSort::Bool, we, vec![wc, cur_w[i]]);
                        }
                    }
                    self.gl_position = Some((cur_v, cur_w));
                    return;
                }
                if name == "gl_PointSize" {
                    return;
                }
                // Check current lexical frame FIRST (local/param shadows module globals!)
                if let Some(prev) = self.frames.last().and_then(|f| f.get(name)).cloned() {
                    let (ty_h, pr_h) = gles_val_type_hint(&prev);
                    let conv = self.convert_val(prepared, &ty_h, pr_h);
                    let merged = self.select_val(act, conv, prev);
                    if let Some(frame) = self.frames.last_mut() {
                        frame.insert(name.clone(), merged);
                    }
                    return;
                }
                // Check unnamed interface block field (e.g. `layout(std430,binding=1) buffer B { uint v; };`)
                if let Some((phys, ty, prec)) = self.find_unnamed_block_field(name) {
                    if self.enable_sep_heap {
                        self.sep_heap
                            .note_buffer_write(&HeapRegionId::Buffer(phys.clone()));
                    }
                    let conv = self.convert_val(prepared, &ty, prec);
                    let prev = self.module_storage.get(&phys).cloned();
                    let merged = match prev {
                        Some(p) => self.select_val(act, conv.clone(), p),
                        None => conv.clone(),
                    };
                    self.module_storage.insert(phys.clone(), merged);
                    self.trace.writes.push(GlesWriteEvent {
                        phys_key: phys,
                        index: None,
                        values: self.val_to_scalars(&conv),
                        reach: act,
                    });
                    return;
                }
                // Module-scope global (`out` / `private`)
                let gkey = format!("global:{name}");
                if let Some(prev) = self.module_storage.get(&gkey).cloned() {
                    let (ty_h, pr_h) = gles_val_type_hint(&prev);
                    let conv = self.convert_val(prepared, &ty_h, pr_h);
                    let merged = self.select_val(act, conv, prev);
                    self.module_storage.insert(gkey, merged);
                }
            }
            GlesExpr::Member { base, field } => {
                if let GlesExpr::Ident(bname) = base.as_ref() {
                    if bname == "gl_Position" {
                        let lanes = gles_swizzle_indices(field);
                        let scs = self.val_to_scalars(&prepared);
                        let f = self.dag.lit_bool(false);
                        let z = GlesSymScalar {
                            node: self.dag.lit_f32(0.0),
                            ty: GlesScalar::Float,
                            width: 32,
                            precision: GlesPrecision::Highp,
                            init: f,
                        };
                        let (mut cur_v, mut cur_w) = self.gl_position.unwrap_or(([z; 4], [f; 4]));
                        for (k, lane) in lanes.into_iter().enumerate() {
                            if lane < 4 {
                                if let Some(src) =
                                    scs.get(k).copied().or_else(|| scs.first().copied())
                                {
                                    let conv = self.convert_scalar(
                                        src,
                                        GlesScalar::Float,
                                        GlesPrecision::Highp,
                                    );
                                    cur_v[lane] = self.select_scalar(act, conv, cur_v[lane]);
                                    let we = format!(
                                        "(or {} {})",
                                        self.dag.name(act),
                                        self.dag.name(cur_w[lane])
                                    );
                                    cur_w[lane] = self.dag.define(
                                        "gl_posw",
                                        SmtSort::Bool,
                                        we,
                                        vec![act, cur_w[lane]],
                                    );
                                }
                            }
                        }
                        self.gl_position = Some((cur_v, cur_w));
                        return;
                    }
                    // Local vector swizzle or struct field write
                    if let Some(cur) = self.frames.last().and_then(|f| f.get(bname)).cloned() {
                        let updated = self.update_member_val(cur, field, prepared, act);
                        if let Some(frame) = self.frames.last_mut() {
                            frame.insert(bname.clone(), updated);
                        }
                        return;
                    }
                    // Named block instance field write: `o.x = ...`
                    if let Some((phys, ty, prec)) = self.find_named_block_field(bname, field) {
                        if self.enable_sep_heap {
                            self.sep_heap
                                .note_buffer_write(&HeapRegionId::Buffer(phys.clone()));
                        }
                        let conv = self.convert_val(prepared, &ty, prec);
                        let prev = self.module_storage.get(&phys).cloned();
                        let merged = match prev {
                            Some(p) => self.select_val(act, conv.clone(), p),
                            None => conv.clone(),
                        };
                        self.module_storage.insert(phys.clone(), merged);
                        self.trace.writes.push(GlesWriteEvent {
                            phys_key: phys,
                            index: None,
                            values: self.val_to_scalars(&conv),
                            reach: act,
                        });
                        return;
                    }
                    // Global vector/struct member write
                    let gkey = format!("global:{bname}");
                    if let Some(cur) = self.module_storage.get(&gkey).cloned() {
                        let updated = self.update_member_val(cur, field, prepared, act);
                        self.module_storage.insert(gkey, updated);
                    }
                }
            }
            GlesExpr::Index { base, index } => {
                let iv = self.eval_expr(index);
                self.record_read_init(&iv);
                let idx_bv = self.val_as_bv32(&iv);
                if let Some((phys, elem_ty, prec, stride)) = self.resolve_block_array_target(base) {
                    let conv = self.convert_val(prepared, &elem_ty, prec);
                    let values = self.val_to_scalars(&conv);
                    if self.enable_sep_heap {
                        let region = HeapRegionId::Buffer(phys.clone());
                        let elem_bytes = gles_type_byte_size(&elem_ty);
                        let range = SymByteRange::from_dag_elem_index(
                            self.dag,
                            idx_bv,
                            stride,
                            0,
                            elem_bytes,
                            vec![],
                        );
                        let read_spans = std::mem::take(&mut self.stmt_read_spans);
                        self.gles_sep_heap_write(region, range, &values, act, read_spans);
                    }
                    self.trace.writes.push(GlesWriteEvent {
                        phys_key: phys,
                        index: Some(idx_bv),
                        values,
                        reach: act,
                    });
                }
            }
            _ => {}
        }
    }

    fn update_member_val(
        &mut self,
        cur: GlesSymVal,
        field: &str,
        rhs: GlesSymVal,
        act: NodeId,
    ) -> GlesSymVal {
        match cur {
            GlesSymVal::Vector {
                elem,
                precision,
                mut comps,
            } => {
                let scs = self.val_to_scalars(&rhs);
                for (k, lane) in gles_swizzle_indices(field).into_iter().enumerate() {
                    if let Some(slot) = comps.get_mut(lane) {
                        if let Some(src) = scs.get(k).copied().or_else(|| scs.first().copied()) {
                            let conv = self.convert_scalar(src, elem, precision);
                            *slot = self.select_scalar(act, conv, *slot);
                        }
                    }
                }
                GlesSymVal::Vector {
                    elem,
                    precision,
                    comps,
                }
            }
            GlesSymVal::Struct { name, mut fields } => {
                if let Some(prev_f) = fields.get(field).cloned() {
                    let (ty_h, pr_h) = gles_val_type_hint(&prev_f);
                    let conv = self.convert_val(rhs, &ty_h, pr_h);
                    let merged = self.select_val(act, conv, prev_f);
                    fields.insert(field.to_string(), merged);
                }
                GlesSymVal::Struct { name, fields }
            }
            other => other,
        }
    }

    fn find_unnamed_block_field(&self, name: &str) -> Option<(String, GlesType, GlesPrecision)> {
        for (bi, blk) in self.module.blocks.iter().enumerate() {
            if blk.instance_name.is_some() {
                continue;
            }
            let bind = blk.layout.binding.unwrap_or(bi as u32);
            for fl in &blk.fields {
                if fl.name == name {
                    let off = fl.computed_byte_offset.unwrap_or(0);
                    return Some((
                        format!("phys:{}:b{bind}:o{off}", blk.storage),
                        fl.ty.clone(),
                        fl.precision,
                    ));
                }
            }
        }
        None
    }

    fn find_named_block_field(
        &self,
        inst: &str,
        field: &str,
    ) -> Option<(String, GlesType, GlesPrecision)> {
        for (bi, blk) in self.module.blocks.iter().enumerate() {
            if blk.instance_name.as_deref() != Some(inst) {
                continue;
            }
            let bind = blk.layout.binding.unwrap_or(bi as u32);
            for fl in &blk.fields {
                if fl.name == field {
                    let off = fl.computed_byte_offset.unwrap_or(0);
                    return Some((
                        format!("phys:{}:b{bind}:o{off}", blk.storage),
                        fl.ty.clone(),
                        fl.precision,
                    ));
                }
            }
        }
        None
    }

    fn resolve_block_array_target(
        &self,
        base: &GlesExpr,
    ) -> Option<(String, GlesType, GlesPrecision, u32)> {
        let (instance, field) = match base {
            GlesExpr::Member { base, field } => {
                let GlesExpr::Ident(inst) = base.as_ref() else {
                    return None;
                };
                (Some(inst.as_str()), field)
            }
            GlesExpr::Ident(name) => (None, name),
            _ => return None,
        };
        for (bi, block) in self.module.blocks.iter().enumerate() {
            if block.instance_name.as_deref() != instance {
                continue;
            }
            let Some(fl) = block.fields.iter().find(|f| &f.name == field) else {
                continue;
            };
            let binding = block.layout.binding.unwrap_or(bi as u32);
            let offset = fl.computed_byte_offset.unwrap_or(0);
            let elem = match &fl.ty {
                GlesType::Array { elem, .. } => elem.as_ref(),
                ty => ty,
            };
            // Layout errors are recorded in init_module_globals_and_blocks.
            let stride = fl.array_stride.unwrap_or_else(|| gles_type_byte_size(elem));
            return Some((
                format!("phys:{}:b{binding}:o{offset}", block.storage),
                elem.clone(),
                fl.precision,
                stride,
            ));
        }
        None
    }

    /// Canonical storage alias key for detecting aliased `out`/`inout` call arguments!
    fn lvalue_alias_key(&self, expr: &GlesExpr) -> Option<String> {
        match expr {
            GlesExpr::Ident(name) => {
                if name == "gl_FragDepth" || name == "gl_Position" || name == "gl_PointSize" {
                    return Some(format!("builtin:{name}"));
                }
                if self.frames.last().is_some_and(|f| f.contains_key(name)) {
                    return Some(format!("local:{}:{name}", self.frames.len()));
                }
                if let Some((phys, _, _)) = self.find_unnamed_block_field(name) {
                    return Some(phys);
                }
                Some(format!("global:{name}"))
            }
            GlesExpr::Member { base, field } => {
                if let GlesExpr::Ident(b) = base.as_ref() {
                    if let Some((phys, _, _)) = self.find_named_block_field(b, field) {
                        return Some(phys);
                    }
                }
                self.lvalue_alias_key(base)
            }
            GlesExpr::Index { base, .. } => self.lvalue_alias_key(base),
            _ => None,
        }
    }

    fn eval_expr(&mut self, expr: &GlesExpr) -> GlesSymVal {
        let t = self.dag.lit_bool(true);
        match expr {
            GlesExpr::BoolLit(b) => GlesSymVal::Scalar(GlesSymScalar {
                node: self.dag.lit_bool(*b),
                ty: GlesScalar::Bool,
                width: 1,
                precision: GlesPrecision::Highp,
                init: t,
            }),
            GlesExpr::IntLit { value, unsigned } => GlesSymVal::Scalar(GlesSymScalar {
                node: self.dag.lit_bv(*value, 32),
                ty: if *unsigned {
                    GlesScalar::UInt
                } else {
                    GlesScalar::Int
                },
                width: 32,
                precision: GlesPrecision::Highp,
                init: t,
            }),
            GlesExpr::FloatLit(v) => GlesSymVal::Scalar(self.lit_float(*v, GlesPrecision::Highp)),
            GlesExpr::Ident(name) => self.eval_ident(name),
            GlesExpr::Member { base, field } => {
                if let GlesExpr::Ident(bname) = base.as_ref() {
                    if bname == "gl_FragCoord" {
                        let suf = if self.lane_tag.is_empty() {
                            String::new()
                        } else {
                            format!("_{}", self.lane_tag)
                        };
                        let lanes = gles_swizzle_indices(field);
                        let mk_c = |dag: &mut SmtDag, c: usize, fcz: NodeId| {
                            let n = if c == 2 {
                                fcz
                            } else {
                                dag.declare_const(
                                    format!("gles_gl_FragCoord_c{c}{suf}"),
                                    SmtSort::Fp(32),
                                )
                            };
                            GlesSymScalar {
                                node: n,
                                ty: GlesScalar::Float,
                                width: 32,
                                precision: GlesPrecision::Highp,
                                init: t,
                            }
                        };
                        if lanes.len() == 1 {
                            return GlesSymVal::Scalar(mk_c(
                                self.dag,
                                lanes[0],
                                self.trace.frag_coord_z,
                            ));
                        }
                        let comps = lanes
                            .into_iter()
                            .map(|c| mk_c(self.dag, c, self.trace.frag_coord_z))
                            .collect();
                        return GlesSymVal::Vector {
                            elem: GlesScalar::Float,
                            precision: GlesPrecision::Highp,
                            comps,
                        };
                    }
                    // Named interface block field load: `p.x` (loads raw FP32 host leaf and applies field precision!)
                    if let Some((phys, _, prec)) = self.find_named_block_field(bname, field) {
                        if let Some(raw) = self.module_storage.get(&phys).cloned() {
                            self.check_scalar_binding_read(&phys);
                            return self.load_with_precision(raw, prec);
                        }
                    }
                }
                let bv = self.eval_expr(base);
                match bv {
                    GlesSymVal::Struct { fields, .. } => {
                        fields.get(field).cloned().unwrap_or_else(|| {
                            self.make_uninit_val(
                                &GlesType::Scalar(GlesScalar::UInt),
                                GlesPrecision::Highp,
                            )
                        })
                    }
                    GlesSymVal::Vector {
                        elem,
                        precision,
                        comps,
                    } => {
                        let lanes = gles_swizzle_indices(field);
                        if lanes.len() == 1 {
                            let sc = comps.get(lanes[0]).copied().unwrap_or(GlesSymScalar {
                                node: self.zero_scalar(elem, 32),
                                ty: elem,
                                width: 32,
                                precision,
                                init: t,
                            });
                            GlesSymVal::Scalar(sc)
                        } else {
                            let out = lanes
                                .into_iter()
                                .map(|i| {
                                    comps.get(i).copied().unwrap_or(GlesSymScalar {
                                        node: self.zero_scalar(elem, 32),
                                        ty: elem,
                                        width: 32,
                                        precision,
                                        init: t,
                                    })
                                })
                                .collect();
                            GlesSymVal::Vector {
                                elem,
                                precision,
                                comps: out,
                            }
                        }
                    }
                    GlesSymVal::Scalar(s) => {
                        let lanes = gles_swizzle_indices(field);
                        if lanes.len() <= 1 {
                            GlesSymVal::Scalar(s)
                        } else {
                            GlesSymVal::Vector {
                                elem: s.ty,
                                precision: s.precision,
                                comps: vec![s; lanes.len()],
                            }
                        }
                    }
                    GlesSymVal::BlockInstance { block_index } => {
                        if let Some(blk) = self.module.blocks.get(block_index) {
                            let bind = blk.layout.binding.unwrap_or(block_index as u32);
                            if let Some(fl) = blk.fields.iter().find(|f| f.name == *field) {
                                let off = fl.computed_byte_offset.unwrap_or(0);
                                let phys = format!("phys:{}:b{bind}:o{off}", blk.storage);
                                if let Some(raw) = self.module_storage.get(&phys).cloned() {
                                    let precision = fl.precision;
                                    self.check_scalar_binding_read(&phys);
                                    return self.load_with_precision(raw, precision);
                                }
                            }
                        }
                        self.make_uninit_val(
                            &GlesType::Scalar(GlesScalar::Float),
                            GlesPrecision::Highp,
                        )
                    }
                }
            }
            GlesExpr::Index { base, index } => {
                let iv = self.eval_expr(index);
                self.record_read_init(&iv);
                let idx_bv = self.val_as_bv32(&iv);
                if let Some((phys, elem_ty, prec, stride)) = self.resolve_block_array_target(base) {
                    return self.read_array_elem(&phys, idx_bv, &elem_ty, prec, stride);
                }
                self.make_uninit_val(&GlesType::Scalar(GlesScalar::UInt), GlesPrecision::Highp)
            }
            GlesExpr::Unary { op, operand } => {
                let v = self.eval_expr(operand);
                self.record_read_init(&v);
                self.eval_unary_val(op, v)
            }
            GlesExpr::Binary { op, lhs, rhs, line } => {
                let lv = self.eval_expr(lhs);
                let rv = self.eval_expr(rhs);
                self.record_read_init(&lv);
                self.record_read_init(&rv);
                self.eval_binary_val(op, lv, rv, *line)
            }
            GlesExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => {
                let cv = self.eval_expr(cond);
                self.record_read_init(&cv);
                let cb = self.val_as_bool(&cv);
                let tv = self.eval_expr(then_e);
                let ev = self.eval_expr(else_e);
                self.select_val(cb, tv, ev)
            }
            GlesExpr::Call { callee, args } => self.eval_call(callee, args),
        }
    }

    fn eval_ident(&mut self, name: &str) -> GlesSymVal {
        let t = self.dag.lit_bool(true);
        let suf = if self.lane_tag.is_empty() {
            String::new()
        } else {
            format!("_{}", self.lane_tag)
        };
        // Builtin inputs
        match name {
            "gl_FrontFacing" => {
                let n = self
                    .dag
                    .declare_const(format!("gles_gl_FrontFacing{suf}"), SmtSort::Bool);
                return GlesSymVal::Scalar(GlesSymScalar {
                    node: n,
                    ty: GlesScalar::Bool,
                    width: 1,
                    precision: GlesPrecision::Highp,
                    init: t,
                });
            }
            "gl_VertexID" | "gl_InstanceID" => {
                let n = self
                    .dag
                    .declare_const(format!("gles_{name}{suf}"), SmtSort::Bv(32));
                return GlesSymVal::Scalar(GlesSymScalar {
                    node: n,
                    ty: GlesScalar::Int,
                    width: 32,
                    precision: GlesPrecision::Highp,
                    init: t,
                });
            }
            "gl_LocalInvocationID" => {
                return GlesSymVal::Vector {
                    elem: GlesScalar::UInt,
                    precision: GlesPrecision::Highp,
                    comps: self
                        .trace
                        .gtid
                        .into_iter()
                        .map(|n| GlesSymScalar {
                            node: n,
                            ty: GlesScalar::UInt,
                            width: 32,
                            precision: GlesPrecision::Highp,
                            init: t,
                        })
                        .collect(),
                };
            }
            "gl_WorkGroupID" => {
                return GlesSymVal::Vector {
                    elem: GlesScalar::UInt,
                    precision: GlesPrecision::Highp,
                    comps: self
                        .trace
                        .gid
                        .into_iter()
                        .map(|n| GlesSymScalar {
                            node: n,
                            ty: GlesScalar::UInt,
                            width: 32,
                            precision: GlesPrecision::Highp,
                            init: t,
                        })
                        .collect(),
                };
            }
            "gl_GlobalInvocationID" => {
                let [lx, ly, lz] = self.module.local_size.unwrap_or([1, 1, 1]);
                let lsz = [lx, ly, lz];
                let mut comps = Vec::with_capacity(3);
                for (i, &lsize) in lsz.iter().enumerate() {
                    let lb = self.dag.lit_bv(u64::from(lsize), 32);
                    let me = format!(
                        "(bvmul {} {})",
                        self.dag.name(self.trace.gid[i]),
                        self.dag.name(lb)
                    );
                    let m =
                        self.dag
                            .define("gl_dm", SmtSort::Bv(32), me, vec![self.trace.gid[i], lb]);
                    let ae = format!(
                        "(bvadd {} {})",
                        self.dag.name(m),
                        self.dag.name(self.trace.gtid[i])
                    );
                    let d =
                        self.dag
                            .define("gl_dt", SmtSort::Bv(32), ae, vec![m, self.trace.gtid[i]]);
                    comps.push(GlesSymScalar {
                        node: d,
                        ty: GlesScalar::UInt,
                        width: 32,
                        precision: GlesPrecision::Highp,
                        init: t,
                    });
                }
                return GlesSymVal::Vector {
                    elem: GlesScalar::UInt,
                    precision: GlesPrecision::Highp,
                    comps,
                };
            }
            "gl_FragDepth" => {
                if let Some((v, _)) = self.frag_depth {
                    return GlesSymVal::Scalar(v);
                }
                return GlesSymVal::Scalar(GlesSymScalar {
                    node: self.trace.frag_coord_z,
                    ty: GlesScalar::Float,
                    width: 32,
                    precision: GlesPrecision::Highp,
                    init: t,
                });
            }
            _ => {}
        }

        // 1. Current lexical frame ONLY (never outer caller frames!)
        if let Some(v) = self.frames.last().and_then(|f| f.get(name)).cloned() {
            if self.enable_sep_heap {
                for s in self.var_footprints.get(name) {
                    self.stmt_read_spans.push(s.clone());
                }
            }
            return v;
        }
        // 2. Named interface block instance
        if let Some(bi) = self
            .module
            .blocks
            .iter()
            .position(|b| b.instance_name.as_deref() == Some(name))
        {
            return GlesSymVal::BlockInstance { block_index: bi };
        }
        // 3. Unnamed interface block field
        if let Some((phys, _, prec)) = self.find_unnamed_block_field(name) {
            if let Some(raw) = self.module_storage.get(&phys).cloned() {
                self.check_scalar_binding_read(&phys);
                return self.load_with_precision(raw, prec);
            }
        }
        // 4. Module-scope global (`uniform`, `in`, `out`, `private`)
        let gkey = format!("global:{name}");
        if let Some(raw) = self.module_storage.get(&gkey).cloned() {
            let prec = self
                .module
                .globals
                .iter()
                .find(|g| g.name == name)
                .map(|g| g.precision)
                .unwrap_or(GlesPrecision::Highp);
            return self.load_with_precision(raw, prec);
        }

        let opq = self.dag.declare_opaque(
            "gles_unk",
            SmtSort::Bv(32),
            "unknown_ident",
            format!("unresolved GLES identifier '{name}'"),
            vec![],
        );
        self.trace.opaques.push(OpaqueRef {
            node: self.dag.name(opq).to_owned(),
            op_name: "unknown_ident".into(),
            reason: format!("unresolved GLES identifier '{name}'"),
        });
        GlesSymVal::Scalar(GlesSymScalar {
            node: opq,
            ty: GlesScalar::UInt,
            width: 32,
            precision: GlesPrecision::Highp,
            init: t,
        })
    }

    fn check_scalar_binding_read(&mut self, phys: &str) {
        if self.enable_sep_heap
            && self
                .sep_heap
                .may_read_another_binding(&HeapRegionId::Buffer(phys.into()))
        {
            self.trace.opaques.push(OpaqueRef {
                node: phys.into(),
                op_name: "buffer binding alias".into(),
                reason: "a prior write through another binding or field may overlap".into(),
            });
        }
    }

    fn read_array_elem(
        &mut self,
        phys: &str,
        idx_bv: NodeId,
        elem_ty: &GlesType,
        prec: GlesPrecision,
        stride: u32,
    ) -> GlesSymVal {
        let t = self.dag.lit_bool(true);
        let safe: String = phys
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        if !self.enable_sep_heap
            && self
                .trace
                .writes
                .iter()
                .any(|w| w.phys_key.starts_with("phys:buffer:"))
        {
            self.trace.opaques.push(OpaqueRef {
                node: phys.into(),
                op_name: "buffer read after write".into(),
                reason: "prior buffer writes may supply the array value".into(),
            });
            return self.make_uninit_val(elem_ty, prec);
        }
        if self.enable_sep_heap {
            let act = self.active_reach();
            let region = HeapRegionId::Buffer(phys.to_string());
            let elem_bytes = gles_type_byte_size(elem_ty);
            let range =
                SymByteRange::from_dag_elem_index(self.dag, idx_bv, stride, 0, elem_bytes, vec![]);
            self.stmt_read_spans.push(AccessSpan {
                region: region.clone(),
                range: range.clone(),
            });
            let mem_name = format!("gl_arr_{safe}");
            return match elem_ty {
                GlesType::Scalar(sc) => {
                    let (sort, _) = gles_host_sort(*sc);
                    let raw = self
                        .sep_heap
                        .read(self.dag, &region, &range, act, sort, &mem_name);
                    let s = GlesSymScalar {
                        node: raw,
                        ty: *sc,
                        width: if *sc == GlesScalar::Bool { 1 } else { 32 },
                        precision: prec,
                        init: t,
                    };
                    GlesSymVal::Scalar(self.narrow_scalar_for_precision(s, prec))
                }
                GlesType::Vector { elem, len } => {
                    let (elem_sort, _) = gles_host_sort(*elem);
                    let total_bytes = (4 * u32::from(*len)).clamp(4, 16);
                    let mut prange = range;
                    prange.byte_len = total_bytes;
                    let bv = self.sep_heap.read(
                        self.dag,
                        &region,
                        &prange,
                        act,
                        SmtSort::Bv((total_bytes * 8) as u16),
                        &mem_name,
                    );
                    let mut comps = Vec::with_capacity(usize::from(*len));
                    for c in 0..u32::from(*len) {
                        let lo = c * 32;
                        let hi = lo + 31;
                        let expr = format!("((_ extract {hi} {lo}) {})", self.dag.name(bv));
                        let lbv = self
                            .dag
                            .define("gl_sep_ext", SmtSort::Bv(32), expr, vec![bv]);
                        let lane = bv_bits_to_sort(self.dag, lbv, elem_sort, &[]);
                        let s = GlesSymScalar {
                            node: lane,
                            ty: *elem,
                            width: if *elem == GlesScalar::Bool { 1 } else { 32 },
                            precision: prec,
                            init: t,
                        };
                        comps.push(self.narrow_scalar_for_precision(s, prec));
                    }
                    GlesSymVal::Vector {
                        elem: *elem,
                        precision: prec,
                        comps,
                    }
                }
                _ => self.make_uninit_val(elem_ty, prec),
            };
        }
        match elem_ty {
            GlesType::Scalar(sc) => {
                let (sort, _) = gles_host_sort(*sc);
                let raw = self.dag.initial_memory_read(
                    &format!("gl_arr_{safe}"),
                    &format!("gl_arr_{safe}"),
                    idx_bv,
                    None,
                    sort,
                );
                let s = GlesSymScalar {
                    node: raw,
                    ty: *sc,
                    width: if *sc == GlesScalar::Bool { 1 } else { 32 },
                    precision: prec,
                    init: t,
                };
                GlesSymVal::Scalar(self.narrow_scalar_for_precision(s, prec))
            }
            GlesType::Vector { elem, len } => {
                let (sort, _) = gles_host_sort(*elem);
                let comps = (0..usize::from(*len))
                    .map(|c| {
                        let raw = self.dag.initial_memory_read(
                            &format!("gl_arr_{safe}_c{c}"),
                            &format!("gl_arr_{safe}_c{c}"),
                            idx_bv,
                            None,
                            sort,
                        );
                        let s = GlesSymScalar {
                            node: raw,
                            ty: *elem,
                            width: if *elem == GlesScalar::Bool { 1 } else { 32 },
                            precision: prec,
                            init: t,
                        };
                        self.narrow_scalar_for_precision(s, prec)
                    })
                    .collect();
                GlesSymVal::Vector {
                    elem: *elem,
                    precision: prec,
                    comps,
                }
            }
            _ => self.make_uninit_val(elem_ty, prec),
        }
    }

    fn eval_call(&mut self, callee: &str, args: &[GlesExpr]) -> GlesSymVal {
        let t = self.dag.lit_bool(true);
        if callee == "barrier" || callee == "memoryBarrierShared" {
            let act = self.active_reach();
            self.sep_heap.fence();
            self.trace.barrier_reaches.push(act);
            return GlesSymVal::Scalar(GlesSymScalar {
                node: self.dag.lit_bv(0, 32),
                ty: GlesScalar::UInt,
                width: 32,
                precision: GlesPrecision::Highp,
                init: t,
            });
        }

        // Builtin type constructors: `vec4(...)`, `uvec2(...)`, `float(...)`, `uint(...)`
        if let Some(ty) = parse_gles_builtin_type(callee) {
            let mut flat = Vec::new();
            for a in args {
                let v = self.eval_expr(a);
                self.record_read_init(&v);
                flat.extend(self.val_to_scalars(&v));
            }
            let max_p = flat
                .iter()
                .fold(GlesPrecision::Lowp, |acc, s| acc.max_prec(s.precision));
            let eff_p = if flat.is_empty() {
                GlesPrecision::Highp
            } else {
                max_p
            };
            match ty {
                GlesType::Scalar(sc) => {
                    let s = flat
                        .first()
                        .copied()
                        .map(|x| self.convert_scalar(x, sc, eff_p))
                        .unwrap_or(GlesSymScalar {
                            node: self.zero_scalar(sc, 32),
                            ty: sc,
                            width: 32,
                            precision: eff_p,
                            init: t,
                        });
                    return GlesSymVal::Scalar(s);
                }
                GlesType::Vector { elem, len } => {
                    let mut comps = Vec::with_capacity(usize::from(len));
                    if flat.len() == 1 {
                        let c = self.convert_scalar(flat[0], elem, eff_p);
                        comps.resize(usize::from(len), c);
                    } else {
                        for i in 0..usize::from(len) {
                            let s = flat
                                .get(i)
                                .copied()
                                .map(|x| self.convert_scalar(x, elem, eff_p))
                                .unwrap_or(GlesSymScalar {
                                    node: self.zero_scalar(elem, 32),
                                    ty: elem,
                                    width: 32,
                                    precision: eff_p,
                                    init: t,
                                });
                            comps.push(s);
                        }
                    }
                    return GlesSymVal::Vector {
                        elem,
                        precision: eff_p,
                        comps,
                    };
                }
                _ => {}
            }
        }

        // Transcendental math builtins:
        // Precision invariant: `mediump`/`lowp` retains `relaxed = true` even when realized as FP32,
        // so `exp2`/`log2`/`sqrt`/`inversesqrt`/`pow` fail closed UNKNOWN on mediump/lowp across
        // ssbo, ubo, and local, while proving CONDITIONAL_PROVEN on highp via `declare_math_site`!
        if matches!(callee, "exp2" | "log2" | "sqrt" | "inversesqrt" | "pow") {
            let arg_vals: Vec<GlesSymVal> = args
                .iter()
                .map(|a| {
                    let v = self.eval_expr(a);
                    self.record_read_init(&v);
                    v
                })
                .collect();
            return self.eval_transcendental(callee, args, &arg_vals);
        }

        if matches!(callee, "abs" | "min" | "max" | "clamp") {
            let arg_vals: Vec<GlesSymVal> = args
                .iter()
                .map(|a| {
                    let v = self.eval_expr(a);
                    self.record_read_init(&v);
                    v
                })
                .collect();
            return self.eval_exact_math(callee, &arg_vals);
        }

        // User-defined helper function call (with overload resolution + out/inout + aliasing guard!)
        if let Some(helper_idx) = self.resolve_helper_overload(callee, args) {
            return self.exec_helper_call(helper_idx, args);
        }

        // Unmodeled / atomic / derivative call -> fail closed opaque
        let opq = self.dag.declare_opaque(
            "gles_call",
            SmtSort::Fp(32),
            callee,
            format!("unmodeled GLES call '{callee}'"),
            vec![],
        );
        self.trace.opaques.push(OpaqueRef {
            node: self.dag.name(opq).to_owned(),
            op_name: callee.to_string(),
            reason: format!("unmodeled GLES call '{callee}'"),
        });
        GlesSymVal::Scalar(GlesSymScalar {
            node: opq,
            ty: GlesScalar::Float,
            width: 32,
            precision: GlesPrecision::Highp,
            init: t,
        })
    }

    fn eval_transcendental(
        &mut self,
        op: &str,
        arg_exprs: &[GlesExpr],
        arg_vals: &[GlesSymVal],
    ) -> GlesSymVal {
        let t = self.dag.lit_bool(true);
        let Some(first) = arg_vals.first() else {
            return self
                .make_uninit_val(&GlesType::Scalar(GlesScalar::Float), GlesPrecision::Highp);
        };
        let scs = self.val_to_scalars(first);
        let const_exp: Option<f64> = if op == "pow" {
            match arg_exprs.get(1) {
                Some(GlesExpr::FloatLit(v)) => Some(*v),
                _ => None,
            }
        } else {
            None
        };
        let is_var_pow = op == "pow" && const_exp.is_none();

        let mut out = Vec::with_capacity(scs.len());
        for s in scs {
            let env_op = match op {
                "inversesqrt" => "rsqrt",
                other => other,
            };
            // Relaxed precision (mediump / lowp) OR variable-exponent pow MUST fail closed!
            if s.precision.is_relaxed() || is_var_pow {
                let reason = if is_var_pow {
                    "GLES pow(x, y) with non-constant exponent has no bounded envelope".into()
                } else {
                    format!(
                        "GLES {} on {} precision has no certified accuracy envelope (width={})",
                        op,
                        s.precision.as_str(),
                        s.width
                    )
                };
                let n = self.dag.declare_opaque(
                    &format!("gl_{op}_unk"),
                    SmtSort::Fp(s.width),
                    format!("gles_relaxed_{op}"),
                    reason.clone(),
                    vec![s.node],
                );
                self.trace.opaques.push(OpaqueRef {
                    node: self.dag.name(n).to_owned(),
                    op_name: format!("gles_relaxed_{op}"),
                    reason,
                });
                out.push(GlesSymScalar { node: n, ..s });
            } else {
                // Highp (FP32) transcendental -> certified math envelope site!
                let f32_n = self
                    .narrow_scalar_for_precision(s, GlesPrecision::Highp)
                    .node;
                let site =
                    self.dag
                        .declare_math_site(env_op, 32, vec![f32_n], const_exp, self.side);
                self.trace.used_math_sites += 1;
                out.push(GlesSymScalar {
                    node: site,
                    ty: GlesScalar::Float,
                    width: 32,
                    precision: GlesPrecision::Highp,
                    init: t,
                });
            }
        }
        if out.len() == 1 {
            GlesSymVal::Scalar(out[0])
        } else {
            let p = out
                .first()
                .map(|s| s.precision)
                .unwrap_or(GlesPrecision::Highp);
            GlesSymVal::Vector {
                elem: GlesScalar::Float,
                precision: p,
                comps: out,
            }
        }
    }

    fn eval_exact_math(&mut self, op: &str, vals: &[GlesSymVal]) -> GlesSymVal {
        let t = self.dag.lit_bool(true);
        let s0 = vals
            .first()
            .and_then(|v| self.val_to_scalars(v).into_iter().next())
            .unwrap_or(GlesSymScalar {
                node: self.dag.lit_f32(0.0),
                ty: GlesScalar::Float,
                width: 32,
                precision: GlesPrecision::Highp,
                init: t,
            });
        match op {
            "abs" if s0.ty.is_float() => {
                let e = format!("(fp.abs {})", self.dag.name(s0.node));
                let n = self
                    .dag
                    .define("gl_abs", SmtSort::Fp(s0.width), e, vec![s0.node]);
                GlesSymVal::Scalar(GlesSymScalar { node: n, ..s0 })
            }
            "min" | "max" if vals.len() >= 2 && s0.ty.is_float() => {
                let s1 = self
                    .val_to_scalars(&vals[1])
                    .into_iter()
                    .next()
                    .map(|x| self.convert_scalar(x, GlesScalar::Float, s0.precision))
                    .unwrap_or(s0);
                let mop = if op == "min" { "fp.min" } else { "fp.max" };
                let e = format!(
                    "({mop} {} {})",
                    self.dag.name(s0.node),
                    self.dag.name(s1.node)
                );
                let n = self
                    .dag
                    .define("gl_mm", SmtSort::Fp(s0.width), e, vec![s0.node, s1.node]);
                GlesSymVal::Scalar(GlesSymScalar { node: n, ..s0 })
            }
            _ => GlesSymVal::Scalar(s0),
        }
    }

    fn resolve_helper_overload(&mut self, name: &str, args: &[GlesExpr]) -> Option<usize> {
        let candidates: Vec<usize> = self
            .module
            .functions
            .iter()
            .enumerate()
            .filter(|(_, f)| f.name == name && f.params.len() == args.len())
            .map(|(i, _)| i)
            .collect();
        if candidates.is_empty() {
            return None;
        }
        if candidates.len() == 1 {
            return Some(candidates[0]);
        }
        // Infer argument types without mutating state for overload dispatch
        let arg_types: Vec<Option<GlesType>> =
            args.iter().map(|a| self.infer_expr_type(a)).collect();
        for &idx in &candidates {
            let f = &self.module.functions[idx];
            let exact = f
                .params
                .iter()
                .zip(arg_types.iter())
                .all(|(p, at)| match at {
                    Some(t) => *t == p.ty,
                    None => false,
                });
            if exact {
                return Some(idx);
            }
        }
        None
    }

    fn infer_expr_type(&self, expr: &GlesExpr) -> Option<GlesType> {
        match expr {
            GlesExpr::BoolLit(_) => Some(GlesType::Scalar(GlesScalar::Bool)),
            GlesExpr::IntLit { unsigned, .. } => Some(GlesType::Scalar(if *unsigned {
                GlesScalar::UInt
            } else {
                GlesScalar::Int
            })),
            GlesExpr::FloatLit(_) => Some(GlesType::Scalar(GlesScalar::Float)),
            GlesExpr::Ident(n) => {
                if let Some(v) = self.frames.last().and_then(|f| f.get(n)) {
                    return Some(gles_val_type_hint(v).0);
                }
                if let Some((_, ty, _)) = self.find_unnamed_block_field(n) {
                    return Some(ty);
                }
                self.module
                    .globals
                    .iter()
                    .find(|g| g.name == *n)
                    .map(|g| g.ty.clone())
            }
            GlesExpr::Call { callee, .. } => parse_gles_builtin_type(callee),
            _ => None,
        }
    }

    fn exec_helper_call(&mut self, func_idx: usize, args: &[GlesExpr]) -> GlesSymVal {
        let t = self.dag.lit_bool(true);
        if self.call_depth >= 8 {
            self.trace.opaques.push(OpaqueRef {
                node: "recursion".into(),
                op_name: "helper_recursion".into(),
                reason: "GLES helper recursion depth exceeded".into(),
            });
            return GlesSymVal::Scalar(GlesSymScalar {
                node: self.dag.lit_bv(0, 32),
                ty: GlesScalar::UInt,
                width: 32,
                precision: GlesPrecision::Highp,
                init: t,
            });
        }
        let func = &self.module.functions[func_idx];

        // 1. Check aliased `out`/`inout` destination arguments (reject `f(v, v)` and same-binding `f(v, alt)`!)
        let mut out_keys = BTreeSet::new();
        for (p, arg) in func.params.iter().zip(args.iter()) {
            if matches!(p.qual, GlesParamQual::Out | GlesParamQual::InOut) {
                let Some(akey) = self.lvalue_alias_key(arg) else {
                    self.trace.opaques.push(OpaqueRef {
                        node: func.name.clone(),
                        op_name: "out_alias".into(),
                        reason: format!("unresolvable out/inout target in call to '{}'", func.name),
                    });
                    return self.make_uninit_val(&func.return_type, func.return_precision);
                };
                if !out_keys.insert(akey.clone()) {
                    self.trace.opaques.push(OpaqueRef {
                        node: func.name.clone(),
                        op_name: "out_alias".into(),
                        reason: format!(
                            "aliased out/inout argument '{akey}' in call to '{}' has undefined copy-out order",
                            func.name
                        ),
                    });
                    return self.make_uninit_val(&func.return_type, func.return_precision);
                }
            }
        }

        // 2. Bind new lexical frame:
        //    - `in`: copy-in evaluated value
        //    - `inout`: copy-in caller's (val, init)
        //    - `out`: fresh UNINITIALIZED per-leaf value (`init = false`)!
        let mut new_frame = BTreeMap::new();
        for (p, arg) in func.params.iter().zip(args.iter()) {
            let pval = match p.qual {
                GlesParamQual::In => {
                    let ev = self.eval_expr(arg);
                    self.record_read_init(&ev);
                    self.convert_val(ev, &p.ty, p.precision)
                }
                GlesParamQual::InOut => {
                    let ev = self.eval_expr(arg);
                    self.convert_val(ev, &p.ty, p.precision)
                }
                GlesParamQual::Out => self.make_uninit_val(&p.ty, p.precision),
            };
            new_frame.insert(p.name.clone(), pval);
        }

        // 3. Push fresh lexical frame and execute helper body (with C1 Frame Rule if enabled!)
        let sep_frame = if self.enable_sep_heap {
            let summary = self.summarize_gles_helper_footprint(func, args);
            Some(self.sep_heap.split_frame_for_helper(&summary))
        } else {
            None
        };
        let saved_has_ret = self.has_returned;
        let saved_ret_val = self.helper_return_val.take();
        self.has_returned = self.dag.lit_bool(false);
        self.frames.push(new_frame);
        self.call_depth += 1;

        self.exec_stmts(&func.body);

        self.call_depth -= 1;
        let finished_frame = self.frames.pop().unwrap_or_default();
        let ret_val = self.helper_return_val.take();
        self.has_returned = saved_has_ret;
        self.helper_return_val = saved_ret_val;
        if let Some(frame) = sep_frame {
            self.sep_heap.recombine_frame(frame);
        }

        // 4. Copy-out `out` and `inout` parameters back to caller lvalues (preserving per-leaf `init`!)
        for (p, arg) in func.params.iter().zip(args.iter()) {
            if matches!(p.qual, GlesParamQual::Out | GlesParamQual::InOut) {
                if let Some(out_v) = finished_frame.get(&p.name).cloned() {
                    self.assign_lvalue(arg, out_v, true);
                }
            }
        }

        ret_val.unwrap_or_else(|| {
            GlesSymVal::Scalar(GlesSymScalar {
                node: self.dag.lit_bv(0, 32),
                ty: GlesScalar::UInt,
                width: 32,
                precision: func.return_precision,
                init: t,
            })
        })
    }

    fn widen_scalar_for_ssbo_heap(&mut self, s: GlesSymScalar) -> NodeId {
        if s.ty == GlesScalar::Float && self.dag.sort_of(s.node) == Some(SmtSort::Fp(16)) {
            let expr = format!("((_ to_fp 8 24) RNE {})", self.dag.name(s.node));
            self.dag
                .define("gl_ssbo_f32", SmtSort::Fp(32), expr, vec![s.node])
        } else {
            s.node
        }
    }

    fn gles_sep_heap_write(
        &mut self,
        region: HeapRegionId,
        range: SymByteRange,
        values: &[GlesSymScalar],
        reach: NodeId,
        read_spans: Vec<AccessSpan>,
    ) {
        if values.is_empty() {
            return;
        }
        if values.len() == 1 {
            let s = values[0];
            let node32 = self.widen_scalar_for_ssbo_heap(s);
            let has_opq =
                range.is_addr_opaque_tainted(self.dag) || node_is_opaque_tainted(self.dag, reach);
            let eff = EffectFootprint::write_only(region.clone(), range.clone())
                .with_reads(read_spans)
                .with_barrier_or_opaque(has_opq);
            self.sep_heap
                .write(self.dag, region, range, node32, reach, eff, vec![]);
            return;
        }
        if values.len() <= 4 {
            let mut bvs = Vec::with_capacity(values.len());
            for &s in values {
                let node32 = self.widen_scalar_for_ssbo_heap(s);
                bvs.push(value_to_bv_bits(self.dag, node32, 4, &[]));
            }
            let mut acc = bvs[bvs.len() - 1];
            let mut acc_bits: u16 = 32;
            for &lo in bvs[..bvs.len() - 1].iter().rev() {
                acc_bits = acc_bits.saturating_add(32);
                let expr = format!("(concat {} {})", self.dag.name(acc), self.dag.name(lo));
                acc = self
                    .dag
                    .define("gl_sep_pack", SmtSort::Bv(acc_bits), expr, vec![acc, lo]);
            }
            let mut prange = range;
            prange.byte_len = (values.len() as u32) * 4;
            let has_opq =
                prange.is_addr_opaque_tainted(self.dag) || node_is_opaque_tainted(self.dag, reach);
            let eff = EffectFootprint::write_only(region.clone(), prange.clone())
                .with_reads(read_spans)
                .with_barrier_or_opaque(has_opq);
            self.sep_heap
                .write(self.dag, region, prange, acc, reach, eff, vec![]);
        }
    }

    fn summarize_gles_helper_footprint(
        &self,
        func: &GlesFunction,
        args: &[GlesExpr],
    ) -> HelperFootprintSummary {
        let mut summary = HelperFootprintSummary::default();
        for (idx, (p, arg)) in func.params.iter().zip(args.iter()).enumerate() {
            if matches!(p.qual, GlesParamQual::Out | GlesParamQual::InOut) {
                summary.mutated_param_indices.insert(idx);
                if let GlesExpr::Index { base, .. } = arg {
                    if let Some((phys, _, _, _)) = self.resolve_block_array_target(base) {
                        summary.add_write(HeapRegionId::Buffer(phys), None);
                    }
                } else if let Some(akey) = self.lvalue_alias_key(arg) {
                    summary.add_write(HeapRegionId::Buffer(akey), None);
                }
            }
        }
        fn scan_stmts(
            exec: &GlesSymExec<'_>,
            stmts: &[GlesStmt],
            summary: &mut HelperFootprintSummary,
        ) {
            for st in stmts {
                match st {
                    GlesStmt::Block(b) => scan_stmts(exec, b, summary),
                    GlesStmt::VarDecl { init: Some(e), .. }
                    | GlesStmt::Expr(e)
                    | GlesStmt::Return(Some(e)) => scan_expr(exec, e, summary),
                    GlesStmt::Assign { lhs, rhs, .. } => {
                        scan_expr(exec, rhs, summary);
                        if let GlesExpr::Index { base, index } = lhs {
                            scan_expr(exec, index, summary);
                            if let Some((phys, _, _, _)) = exec.resolve_block_array_target(base) {
                                summary.add_write(HeapRegionId::Buffer(phys), None);
                            } else {
                                summary.has_unknown_effect = true;
                            }
                        } else if let Some(akey) = exec.lvalue_alias_key(lhs) {
                            summary.add_write(HeapRegionId::Buffer(akey), None);
                        }
                    }
                    GlesStmt::If {
                        cond,
                        then_body,
                        else_body,
                    } => {
                        scan_expr(exec, cond, summary);
                        scan_stmts(exec, then_body, summary);
                        scan_stmts(exec, else_body, summary);
                    }
                    GlesStmt::Unsupported { .. } => summary.has_unknown_effect = true,
                    _ => {}
                }
            }
        }
        fn scan_expr(
            exec: &GlesSymExec<'_>,
            expr: &GlesExpr,
            summary: &mut HelperFootprintSummary,
        ) {
            match expr {
                GlesExpr::Index { base, index } => {
                    scan_expr(exec, index, summary);
                    if let Some((phys, _, _, _)) = exec.resolve_block_array_target(base) {
                        summary.add_read(HeapRegionId::Buffer(phys), None);
                    }
                }
                GlesExpr::Ident(n) => {
                    if let Some((phys, _, _)) = exec.find_unnamed_block_field(n) {
                        summary.add_read(HeapRegionId::Buffer(phys), None);
                    }
                }
                GlesExpr::Member { base, field } => {
                    if let GlesExpr::Ident(inst) = base.as_ref() {
                        if let Some((phys, _, _)) = exec.find_named_block_field(inst, field) {
                            summary.add_read(HeapRegionId::Buffer(phys), None);
                        }
                    } else {
                        scan_expr(exec, base, summary);
                    }
                }
                GlesExpr::Unary { operand, .. } => scan_expr(exec, operand, summary),
                GlesExpr::Binary { lhs, rhs, .. } => {
                    scan_expr(exec, lhs, summary);
                    scan_expr(exec, rhs, summary);
                }
                GlesExpr::Ternary {
                    cond,
                    then_e,
                    else_e,
                } => {
                    scan_expr(exec, cond, summary);
                    scan_expr(exec, then_e, summary);
                    scan_expr(exec, else_e, summary);
                }
                GlesExpr::Call { args, .. } => {
                    summary.has_unknown_effect = true;
                    for a in args {
                        scan_expr(exec, a, summary);
                    }
                }
                _ => {}
            }
        }
        scan_stmts(self, &func.body, &mut summary);
        summary
    }

    fn eval_unary_val(&mut self, op: &str, v: GlesSymVal) -> GlesSymVal {
        match v {
            GlesSymVal::Scalar(s) => GlesSymVal::Scalar(self.eval_unary_scalar(op, s)),
            GlesSymVal::Vector {
                elem,
                precision,
                comps,
            } => {
                let out: Vec<GlesSymScalar> = comps
                    .into_iter()
                    .map(|c| self.eval_unary_scalar(op, c))
                    .collect();
                let oe = out.first().map(|s| s.ty).unwrap_or(elem);
                GlesSymVal::Vector {
                    elem: oe,
                    precision,
                    comps: out,
                }
            }
            other => other,
        }
    }

    fn eval_unary_scalar(&mut self, op: &str, s: GlesSymScalar) -> GlesSymScalar {
        match op {
            "-" => {
                if s.ty.is_float() {
                    let e = format!("(fp.neg {})", self.dag.name(s.node));
                    let n = self
                        .dag
                        .define("gl_fneg", SmtSort::Fp(s.width), e, vec![s.node]);
                    GlesSymScalar { node: n, ..s }
                } else {
                    let e = format!("(bvneg {})", self.dag.name(s.node));
                    let n = self.dag.define("gl_ineg", SmtSort::Bv(32), e, vec![s.node]);
                    GlesSymScalar { node: n, ..s }
                }
            }
            "~" => {
                let e = format!("(bvnot {})", self.dag.name(s.node));
                let n = self.dag.define("gl_bnot", SmtSort::Bv(32), e, vec![s.node]);
                GlesSymScalar { node: n, ..s }
            }
            "!" => {
                let b = self.convert_scalar(s, GlesScalar::Bool, GlesPrecision::Highp);
                let e = format!("(not {})", self.dag.name(b.node));
                let n = self.dag.define("gl_lnot", SmtSort::Bool, e, vec![b.node]);
                GlesSymScalar {
                    node: n,
                    ty: GlesScalar::Bool,
                    width: 1,
                    precision: GlesPrecision::Highp,
                    init: s.init,
                }
            }
            _ => s,
        }
    }

    fn eval_binary_val(
        &mut self,
        op: &str,
        lhs: GlesSymVal,
        rhs: GlesSymVal,
        line: u32,
    ) -> GlesSymVal {
        let lsc = self.val_to_scalars(&lhs);
        let rsc = self.val_to_scalars(&rhs);
        let n = lsc.len().max(rsc.len()).max(1);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let a = lsc
                .get(i)
                .copied()
                .or_else(|| lsc.first().copied())
                .unwrap_or(GlesSymScalar {
                    node: self.dag.lit_bv(0, 32),
                    ty: GlesScalar::UInt,
                    width: 32,
                    precision: GlesPrecision::Highp,
                    init: self.dag.lit_bool(true),
                });
            let b = rsc
                .get(i)
                .copied()
                .or_else(|| rsc.first().copied())
                .unwrap_or(a);
            out.push(self.eval_binary_scalar(op, a, b, line));
        }
        if out.len() == 1 {
            GlesSymVal::Scalar(out[0])
        } else {
            let elem = out[0].ty;
            let p = out[0].precision;
            GlesSymVal::Vector {
                elem,
                precision: p,
                comps: out,
            }
        }
    }

    fn eval_binary_scalar(
        &mut self,
        op: &str,
        a: GlesSymScalar,
        b: GlesSymScalar,
        line: u32,
    ) -> GlesSymScalar {
        let init = if a.init == b.init {
            a.init
        } else {
            let ie = format!("(and {} {})", self.dag.name(a.init), self.dag.name(b.init));
            self.dag
                .define("gl_bi", SmtSort::Bool, ie, vec![a.init, b.init])
        };
        if matches!(op, "&&" | "||") {
            let ba = self.convert_scalar(a, GlesScalar::Bool, GlesPrecision::Highp);
            let bb = self.convert_scalar(b, GlesScalar::Bool, GlesPrecision::Highp);
            let sop = if op == "&&" { "and" } else { "or" };
            let e = format!(
                "({sop} {} {})",
                self.dag.name(ba.node),
                self.dag.name(bb.node)
            );
            let n = self
                .dag
                .define("gl_log", SmtSort::Bool, e, vec![ba.node, bb.node]);
            return GlesSymScalar {
                node: n,
                ty: GlesScalar::Bool,
                width: 1,
                precision: GlesPrecision::Highp,
                init,
            };
        }
        let prec = a.precision.max_prec(b.precision);
        let common = if a.ty.is_float() || b.ty.is_float() {
            GlesScalar::Float
        } else if a.ty == GlesScalar::UInt || b.ty == GlesScalar::UInt {
            GlesScalar::UInt
        } else {
            a.ty
        };
        let ca = self.convert_scalar(a, common, prec);
        let cb = self.convert_scalar(b, common, prec);
        let an = self.dag.name(ca.node).to_owned();
        let bn = self.dag.name(cb.node).to_owned();

        if common == GlesScalar::Float {
            let w = ca.width;
            let sort = SmtSort::Fp(w);
            let node = match op {
                "+" => {
                    let r = self.dag.define(
                        "gl_fadd",
                        sort,
                        format!("(fp.add RNE {an} {bn})"),
                        vec![ca.node, cb.node],
                    );
                    if w == 16 {
                        self.flush_fp16(r)
                    } else {
                        r
                    }
                }
                "-" => {
                    let r = self.dag.define(
                        "gl_fsub",
                        sort,
                        format!("(fp.sub RNE {an} {bn})"),
                        vec![ca.node, cb.node],
                    );
                    if w == 16 {
                        self.flush_fp16(r)
                    } else {
                        r
                    }
                }
                "*" => {
                    let r = self.dag.define(
                        "gl_fmul",
                        sort,
                        format!("(fp.mul RNE {an} {bn})"),
                        vec![ca.node, cb.node],
                    );
                    if w == 16 {
                        self.flush_fp16(r)
                    } else {
                        r
                    }
                }
                "/" => {
                    let hz = self.dag.define(
                        "gl_fdiv0",
                        SmtSort::Bool,
                        format!("(fp.isZero {bn})"),
                        vec![cb.node],
                    );
                    let act = self.active_reach();
                    self.trace.domain_hazards.push(GlesDomainHazard {
                        line,
                        check_id: "pass3.domain.fp_div_zero",
                        cond: hz,
                        reach: act,
                        detail: format!(
                            "GLES floating-point division by zero ({})",
                            self.realization.label()
                        ),
                    });
                    let r = self.dag.define(
                        "gl_fdiv",
                        sort,
                        format!("(fp.div RNE {an} {bn})"),
                        vec![ca.node, cb.node],
                    );
                    if w == 16 {
                        self.flush_fp16(r)
                    } else {
                        r
                    }
                }
                "==" => {
                    return GlesSymScalar {
                        node: self.dag.define(
                            "gl_feq",
                            SmtSort::Bool,
                            format!("(fp.eq {an} {bn})"),
                            vec![ca.node, cb.node],
                        ),
                        ty: GlesScalar::Bool,
                        width: 1,
                        precision: GlesPrecision::Highp,
                        init,
                    };
                }
                "!=" => {
                    return GlesSymScalar {
                        node: self.dag.define(
                            "gl_fne",
                            SmtSort::Bool,
                            format!("(not (fp.eq {an} {bn}))"),
                            vec![ca.node, cb.node],
                        ),
                        ty: GlesScalar::Bool,
                        width: 1,
                        precision: GlesPrecision::Highp,
                        init,
                    };
                }
                "<" | "<=" | ">" | ">=" => {
                    let cop = match op {
                        "<" => "fp.lt",
                        "<=" => "fp.leq",
                        ">" => "fp.gt",
                        _ => "fp.geq",
                    };
                    return GlesSymScalar {
                        node: self.dag.define(
                            "gl_fcmp",
                            SmtSort::Bool,
                            format!("({cop} {an} {bn})"),
                            vec![ca.node, cb.node],
                        ),
                        ty: GlesScalar::Bool,
                        width: 1,
                        precision: GlesPrecision::Highp,
                        init,
                    };
                }
                _ => ca.node,
            };
            return GlesSymScalar {
                node,
                ty: GlesScalar::Float,
                width: w,
                precision: prec,
                init,
            };
        }

        let signed = common.is_signed_int();
        if matches!(op, "==" | "!=" | "<" | "<=" | ">" | ">=") {
            let cmp = match op {
                "==" => format!("(= {an} {bn})"),
                "!=" => format!("(distinct {an} {bn})"),
                "<" => format!("({} {an} {bn})", if signed { "bvslt" } else { "bvult" }),
                "<=" => format!("({} {an} {bn})", if signed { "bvsle" } else { "bvule" }),
                ">" => format!("({} {an} {bn})", if signed { "bvsgt" } else { "bvugt" }),
                _ => format!("({} {an} {bn})", if signed { "bvsge" } else { "bvuge" }),
            };
            return GlesSymScalar {
                node: self
                    .dag
                    .define("gl_icmp", SmtSort::Bool, cmp, vec![ca.node, cb.node]),
                ty: GlesScalar::Bool,
                width: 1,
                precision: GlesPrecision::Highp,
                init,
            };
        }
        let expr = match op {
            "+" => format!("(bvadd {an} {bn})"),
            "-" => format!("(bvsub {an} {bn})"),
            "*" => format!("(bvmul {an} {bn})"),
            "/" | "%" => {
                let z = self.dag.lit_bv(0, 32);
                let hz = self.dag.define(
                    "gl_idiv0",
                    SmtSort::Bool,
                    format!("(= {bn} {})", self.dag.name(z)),
                    vec![cb.node, z],
                );
                let act = self.active_reach();
                self.trace.domain_hazards.push(GlesDomainHazard {
                    line,
                    check_id: "pass3.domain.int_div_zero",
                    cond: hz,
                    reach: act,
                    detail: "GLES integer division/modulo by zero".into(),
                });
                let sop = match (op, signed) {
                    ("/", true) => "bvsdiv",
                    ("/", false) => "bvudiv",
                    ("%", true) => "bvsrem",
                    _ => "bvurem",
                };
                format!("({sop} {an} {bn})")
            }
            "&" => format!("(bvand {an} {bn})"),
            "|" => format!("(bvor {an} {bn})"),
            "^" => format!("(bvxor {an} {bn})"),
            "<<" => format!("(bvshl {an} {bn})"),
            ">>" => format!("({} {an} {bn})", if signed { "bvashr" } else { "bvlshr" }),
            _ => an,
        };
        let n = self
            .dag
            .define("gl_iop", SmtSort::Bv(32), expr, vec![ca.node, cb.node]);
        GlesSymScalar {
            node: n,
            ty: common,
            width: 32,
            precision: prec,
            init,
        }
    }

    fn val_as_bool(&mut self, v: &GlesSymVal) -> NodeId {
        match v {
            GlesSymVal::Scalar(s) => {
                self.convert_scalar(*s, GlesScalar::Bool, GlesPrecision::Highp)
                    .node
            }
            GlesSymVal::Vector { comps, .. } => comps
                .first()
                .map(|s| {
                    self.convert_scalar(*s, GlesScalar::Bool, GlesPrecision::Highp)
                        .node
                })
                .unwrap_or_else(|| self.dag.lit_bool(false)),
            _ => self.dag.lit_bool(false),
        }
    }

    fn val_as_bv32(&mut self, v: &GlesSymVal) -> NodeId {
        match v {
            GlesSymVal::Scalar(s) => {
                self.convert_scalar(*s, GlesScalar::UInt, GlesPrecision::Highp)
                    .node
            }
            GlesSymVal::Vector { comps, .. } => comps
                .first()
                .map(|s| {
                    self.convert_scalar(*s, GlesScalar::UInt, GlesPrecision::Highp)
                        .node
                })
                .unwrap_or_else(|| self.dag.lit_bv(0, 32)),
            _ => self.dag.lit_bv(0, 32),
        }
    }

    #[allow(clippy::only_used_in_recursion)]
    fn val_to_scalars(&self, v: &GlesSymVal) -> Vec<GlesSymScalar> {
        match v {
            GlesSymVal::Scalar(s) => vec![*s],
            GlesSymVal::Vector { comps, .. } => comps.clone(),
            GlesSymVal::Struct { fields, .. } => {
                let mut out = Vec::new();
                for fv in fields.values() {
                    out.extend(self.val_to_scalars(fv));
                }
                out
            }
            GlesSymVal::BlockInstance { .. } => vec![],
        }
    }

    fn finalize_outputs(&mut self) {
        let alive = {
            let f = self.dag.lit_bool(false);
            if self.discarded == f {
                self.dag.lit_bool(true)
            } else {
                let e = format!("(not {})", self.dag.name(self.discarded));
                self.dag
                    .define("gl_alive", SmtSort::Bool, e, vec![self.discarded])
            }
        };
        for g in &self.module.globals {
            if g.storage != "out" {
                continue;
            }
            let key = match g.layout.location {
                Some(loc) => format!("out:loc{loc}"),
                None => format!("out:{}", g.name),
            };
            if let Some(val) = self
                .module_storage
                .get(&format!("global:{}", g.name))
                .cloned()
            {
                self.trace
                    .stage_outputs
                    .insert(key, (self.val_to_scalars(&val), alive));
            }
        }
        self.trace.frag_depth = self.frag_depth;
        self.trace.gl_position = self.gl_position;
    }
}

fn scan_syntactic_builtin_writes(module: &GlesModule) -> (bool, bool, bool) {
    let mut fd = false;
    let mut pos = false;
    let mut ps = false;
    fn walk_lhs(e: &GlesExpr, fd: &mut bool, pos: &mut bool, ps: &mut bool) {
        match e {
            GlesExpr::Ident(n) => {
                if n == "gl_FragDepth" {
                    *fd = true;
                } else if n == "gl_Position" {
                    *pos = true;
                } else if n == "gl_PointSize" {
                    *ps = true;
                }
            }
            GlesExpr::Member { base, .. } | GlesExpr::Index { base, .. } => {
                walk_lhs(base, fd, pos, ps);
            }
            _ => {}
        }
    }
    fn walk_expr(e: &GlesExpr, module: &GlesModule, fd: &mut bool, pos: &mut bool, ps: &mut bool) {
        match e {
            GlesExpr::Call { callee, args } => {
                for f in &module.functions {
                    if f.name == *callee && f.params.len() == args.len() {
                        for (p, a) in f.params.iter().zip(args.iter()) {
                            if matches!(p.qual, GlesParamQual::Out | GlesParamQual::InOut) {
                                walk_lhs(a, fd, pos, ps);
                            }
                        }
                    }
                }
                for a in args {
                    walk_expr(a, module, fd, pos, ps);
                }
            }
            GlesExpr::Binary { lhs, rhs, .. } => {
                walk_expr(lhs, module, fd, pos, ps);
                walk_expr(rhs, module, fd, pos, ps);
            }
            GlesExpr::Unary { operand, .. } => walk_expr(operand, module, fd, pos, ps),
            GlesExpr::Ternary {
                cond,
                then_e,
                else_e,
            } => {
                walk_expr(cond, module, fd, pos, ps);
                walk_expr(then_e, module, fd, pos, ps);
                walk_expr(else_e, module, fd, pos, ps);
            }
            _ => {}
        }
    }
    fn walk_stmts(
        stmts: &[GlesStmt],
        module: &GlesModule,
        fd: &mut bool,
        pos: &mut bool,
        ps: &mut bool,
    ) {
        for s in stmts {
            match s {
                GlesStmt::Assign { lhs, rhs, .. } => {
                    walk_lhs(lhs, fd, pos, ps);
                    walk_expr(rhs, module, fd, pos, ps);
                }
                GlesStmt::Expr(e) => walk_expr(e, module, fd, pos, ps),
                GlesStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    walk_stmts(then_body, module, fd, pos, ps);
                    walk_stmts(else_body, module, fd, pos, ps);
                }
                GlesStmt::Block(b) => walk_stmts(b, module, fd, pos, ps),
                _ => {}
            }
        }
    }
    for f in &module.functions {
        walk_stmts(&f.body, module, &mut fd, &mut pos, &mut ps);
    }
    (fd, pos, ps)
}

fn gles_host_sort(sc: GlesScalar) -> (SmtSort, bool) {
    match sc {
        GlesScalar::Bool => (SmtSort::Bool, false),
        GlesScalar::Float => (SmtSort::Fp(32), false),
        GlesScalar::Int | GlesScalar::UInt => (SmtSort::Bv(32), true),
    }
}

fn scalar_sort(ty: GlesScalar, w: u16) -> SmtSort {
    match ty {
        GlesScalar::Bool => SmtSort::Bool,
        GlesScalar::Float => SmtSort::Fp(w),
        GlesScalar::Int | GlesScalar::UInt => SmtSort::Bv(32),
    }
}

fn gles_val_type_hint(v: &GlesSymVal) -> (GlesType, GlesPrecision) {
    match v {
        GlesSymVal::Scalar(s) => (GlesType::Scalar(s.ty), s.precision),
        GlesSymVal::Vector {
            elem,
            precision,
            comps,
        } => (
            GlesType::Vector {
                elem: *elem,
                len: comps.len() as u8,
            },
            *precision,
        ),
        GlesSymVal::Struct { name, .. } => (GlesType::Struct(name.clone()), GlesPrecision::Highp),
        GlesSymVal::BlockInstance { .. } => (GlesType::Void, GlesPrecision::Highp),
    }
}

fn mark_gles_init(v: GlesSymVal, t: NodeId) -> GlesSymVal {
    match v {
        GlesSymVal::Scalar(s) => GlesSymVal::Scalar(GlesSymScalar { init: t, ..s }),
        GlesSymVal::Vector {
            elem,
            precision,
            comps,
        } => GlesSymVal::Vector {
            elem,
            precision,
            comps: comps
                .into_iter()
                .map(|c| GlesSymScalar { init: t, ..c })
                .collect(),
        },
        GlesSymVal::Struct { name, fields } => GlesSymVal::Struct {
            name,
            fields: fields
                .into_iter()
                .map(|(k, fv)| (k, mark_gles_init(fv, t)))
                .collect(),
        },
        other => other,
    }
}

fn gles_swizzle_indices(field: &str) -> Vec<usize> {
    field
        .chars()
        .filter_map(|c| match c {
            'x' | 'r' | 's' => Some(0),
            'y' | 'g' | 't' => Some(1),
            'z' | 'b' | 'p' => Some(2),
            'w' | 'a' | 'q' => Some(3),
            _ => None,
        })
        .collect()
}

type BoundGlesContracts = (Vec<String>, Vec<String>, Vec<String>, Vec<String>, bool);

fn bind_gles_contracts(
    dc: Option<&DomainContract>,
    unit: &str,
    host_symbols: &BTreeMap<String, (NodeId, bool)>,
    dag: &SmtDag,
) -> Result<BoundGlesContracts, PassError> {
    let mut decls = Vec::new();
    let mut premises = Vec::new();
    let mut witness_pins = Vec::new();
    let mut unresolved = Vec::new();
    let host_verified = dc.is_none_or(|c| c.all_host_verified(unit));
    let Some(dc) = dc else {
        return Ok((decls, premises, witness_pins, unresolved, host_verified));
    };
    let mut sym_map: BTreeMap<String, (String, bool)> = BTreeMap::new();
    let mut declared = BTreeSet::new();
    for clause in dc.active_contracts(unit) {
        if clause.expression.trim().is_empty() {
            if let Some(raw) = &clause.smt2_expr {
                premises.push(raw.clone());
            }
            continue;
        }
        let ast = parse_contract_expr(&clause.expression)?;
        let mut idents = BTreeSet::new();
        collect_expr_idents(&ast, &mut idents);
        for id in idents {
            if sym_map.contains_key(&id) {
                continue;
            }
            if let Some(&(node, is_bv)) = host_symbols.get(&id) {
                let nm = dag.name(node).to_owned();
                if declared.insert(nm.clone()) {
                    let sort = if is_bv {
                        "(_ BitVec 32)"
                    } else {
                        "(_ FloatingPoint 8 24)"
                    };
                    decls.push(format!("(declare-const {nm} {sort})"));
                }
                sym_map.insert(id, (nm, is_bv));
            } else {
                unresolved.push(id);
            }
        }
        if unresolved.is_empty() {
            premises.push(dc.compile_clause(&ast, &sym_map)?);
        }
    }
    if unresolved.is_empty() {
        witness_pins = dc.witness_pins(&sym_map)?;
    }
    Ok((decls, premises, witness_pins, unresolved, host_verified))
}

// ---------------------------------------------------------------------------
// Pass 2 / Pass 3 Safety & Pass 4 Equivalence Entry Points
// ---------------------------------------------------------------------------

pub fn run_gles_safety(
    module: &GlesModule,
    contract: Option<&DomainContract>,
    opts: &GlesPassOptions,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, Vec<ObligationReceipt>), PassError> {
    let (p2, p3, _sep, _sym) = run_gles_safety_with_stats(module, contract, opts, dispatcher)?;
    Ok((p2, p3))
}

pub fn run_gles_safety_with_stats(
    module: &GlesModule,
    contract: Option<&DomainContract>,
    opts: &GlesPassOptions,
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
    let enable_sep = opts.engine_flags.enable_sep_heap;
    let enable_sym = opts.engine_flags.enable_symmetry;
    let empty_sep = || {
        if enable_sep {
            SepHeapReceiptStats::enabled_empty()
        } else {
            SepHeapReceiptStats::disabled()
        }
    };
    let empty_sym = || {
        if enable_sym {
            SymmetryReceiptStats::enabled_empty()
        } else {
            SymmetryReceiptStats::disabled()
        }
    };
    if opts.dispatch_groups.is_some_and(|size| size.contains(&0)) {
        return Ok((
            vec![],
            vec![mk_gles_unknown(
                "pass3",
                "pass3.gles.dispatch",
                "empty dispatch domain".into(),
            )],
            empty_sep(),
            empty_sym(),
        ));
    }
    let unit = &opts.unit_id;
    // Malformed precision_contract MUST fail closed UNKNOWN (never PROVEN or VIOLATION!)
    if let Some(ref bad) = opts.precision_contract.malformed {
        return Ok((
            vec![],
            vec![mk_gles_unknown(
                "pass3",
                "pass3.gles.precision_contract",
                bad.clone(),
            )],
            empty_sep(),
            empty_sym(),
        ));
    }

    let schedule = build_realization_schedule(&opts.precision_contract, opts.fp_mode);
    let named_and_pinned =
        opts.precision_contract.is_named() && opts.precision_contract.mediump_float.is_some();

    let vac_in = crate::pass4_equiv::structural_vacuity(unit, "pass3.gles.vacuity", contract)?;
    let vac = match UncheckedObligation::new("pass3", "pass3.gles.vacuity", unit)
        .audit_empty_opaque([])
        .verify_vacuity(&vac_in, dispatcher)
    {
        Ok(v) => v,
        Err(Ok(fail)) => {
            return Ok((
                vec![],
                vec![fail.into_receipt(vec![])],
                empty_sep(),
                empty_sym(),
            ))
        }
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    let mut p2_obs = Vec::new();
    let mut p3_obs = Vec::new();
    let mut sep_stats = empty_sep();
    let mut sym_stats = empty_sym();

    // Group domain hazard outcomes across all tested realizations
    let mut site_outcomes: BTreeMap<(usize, &'static str), Option<ObligationReceipt>> =
        BTreeMap::new();
    let mut any_opaque = false;

    for real in &schedule {
        let mut dag = SmtDag::new();
        let tr = GlesSymExec::execute_with_flags(
            module,
            &mut dag,
            "single",
            "",
            *real,
            opts.dispatch_groups,
            enable_sep,
        );
        if enable_sep {
            sep_stats.merge_from(&tr.sep_heap_stats);
        }
        if !tr.opaques.is_empty() && !any_opaque {
            any_opaque = true;
            if let Err(fail) = UncheckedObligation::new("pass3", "pass3.gles.opaque", unit)
                .audit_opaque(&tr.opaques)
            {
                p3_obs.push(fail.into_receipt(vec![]));
            }
        }
        let (cdecls, cprem, _, unres, _) =
            bind_gles_contracts(contract, unit, &tr.host_symbols, &dag)?;
        if !unres.is_empty() {
            return Ok((
                vec![],
                vec![mk_gles_unknown(
                    "pass3",
                    "pass3.gles.contract",
                    format!("unbound GLES contract symbol(s): {}", unres.join(", ")),
                )],
                sep_stats,
                sym_stats,
            ));
        }

        for (hi, hz) in tr.domain_hazards.iter().enumerate() {
            let key = (hi, hz.check_id);
            let provenance = vec![sv_ir::ProvenanceEntry {
                id: format!("gles_domain_{hi}"),
                file: module.source_path.clone(),
                line: hz.line,
                role: "primary".into(),
                backend_kind: "gles".into(),
                artifact_sha256: module.source_sha256.clone(),
                mapping_missing: hz.line == 0,
                ..Default::default()
            }];
            if matches!(
                site_outcomes
                    .get(&key)
                    .and_then(|o| o.as_ref())
                    .map(|o| o.verdict()),
                Some(Verdict::Violation)
            ) {
                continue;
            }
            let sliced = dag.collect_slice(&[hz.cond, hz.reach]);
            let clean = match UncheckedObligation::new("pass3", hz.check_id, unit)
                .audit_opaque(&sliced.opaque_refs)
            {
                Ok(c) => c,
                Err(fail) => {
                    site_outcomes.insert(key, Some(fail.into_receipt(provenance)));
                    continue;
                }
            };
            let mut decls = sliced.declarations;
            merge_decls(&mut decls, &cdecls);
            add_thread_decls(&dag, &tr.gtid, &tr.gid, &mut decls);
            let mut asserts = sliced.assertions;
            asserts.extend(dag.relevant_extra_assertions(&decls));
            asserts.extend(tr.thread_bounds.clone());
            asserts.extend(cprem.clone());
            asserts.push(dag.name(hz.reach).to_owned());
            asserts.push(dag.name(hz.cond).to_owned());
            let q = SmtQuerySpec::new(
                format!("gles_dom_{hi}_{}", real.label().replace(['=', ','], "_")),
                "pass3",
                hz.check_id,
                unit,
                decls,
                asserts,
            );
            match clean
                .inherit_verified_vacuity(&vac, false)?
                .verify_with_solver(&q, dispatcher)
            {
                Ok(v) => {
                    let ob = if named_and_pinned {
                        v.bind_provenance(
                            provenance,
                            Some(format!(
                                "safe under named contract ({}): {}",
                                real.label(),
                                hz.detail
                            )),
                        )
                        .finalize()
                        .into_receipt()
                    } else {
                        // Unnamed/generic profile MUST NOT certify narrow PROVEN for unmodeled widths!
                        mk_gles_unknown(
                            "pass3",
                            hz.check_id,
                            format!(
                                "no violation in modeled realization ({}), but unnamed precision profile cannot certify unmodeled implementations",
                                real.label()
                            ),
                        )
                    };
                    site_outcomes.entry(key).or_insert(Some(ob));
                }
                Err(Ok(np)) => {
                    let mut extra = BTreeMap::new();
                    extra.insert("precision_model".into(), json!(real.label()));
                    let cx = if matches!(np, NonProvenOutcome::Violation { .. }) {
                        Some(merge_counterexample_fields(np.outcome(), extra))
                    } else {
                        None
                    };
                    site_outcomes.insert(
                        key,
                        Some(np.into_receipt(cx, provenance, Some(hz.detail.clone()))),
                    );
                }
                Err(Err(e)) => return Err(PassError::Smt(e)),
            }
        }
    }

    for (_, ob_opt) in site_outcomes {
        if let Some(ob) = ob_opt {
            p3_obs.push(ob);
        }
    }

    // Pass 2 barrier check
    let mut dag2 = SmtDag::new();
    let tr_a = GlesSymExec::execute_with_flags(
        module,
        &mut dag2,
        "lane_a",
        "a",
        schedule[0],
        opts.dispatch_groups,
        enable_sep,
    );
    if !tr_a.barrier_reaches.is_empty() {
        let tr_b = GlesSymExec::execute_with_flags(
            module,
            &mut dag2,
            "lane_b",
            "b",
            schedule[0],
            opts.dispatch_groups,
            enable_sep,
        );
        if enable_sep {
            sep_stats.merge_from(&tr_a.sep_heap_stats);
            sep_stats.merge_from(&tr_b.sep_heap_stats);
        }
        let vac2_in = crate::pass4_equiv::structural_vacuity(unit, "pass2.gles.vacuity", contract)?;
        let vac2 = match UncheckedObligation::new("pass2", "pass2.gles.vacuity", unit)
            .audit_empty_opaque([])
            .verify_vacuity(&vac2_in, dispatcher)
        {
            Ok(v) => v,
            Err(Ok(fail)) => {
                return Ok((
                    vec![fail.into_receipt(vec![])],
                    p3_obs,
                    sep_stats,
                    sym_stats,
                ))
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };
        let local_size = module.local_size.unwrap_or([1, 1, 1]);
        for (bi, (&ra, &rb)) in tr_a
            .barrier_reaches
            .iter()
            .zip(tr_b.barrier_reaches.iter())
            .enumerate()
        {
            let sliced = dag2.collect_slice(&[ra, rb]);
            let clean = match UncheckedObligation::new("pass2", "pass2.gles.uniform_control", unit)
                .audit_opaque(&sliced.opaque_refs)
            {
                Ok(c) => c,
                Err(fail) => {
                    p2_obs.push(fail.into_receipt(vec![]));
                    continue;
                }
            };
            let mut decls = sliced.declarations;
            add_thread_decls(&dag2, &tr_a.gtid, &tr_a.gid, &mut decls);
            add_thread_decls(&dag2, &tr_b.gtid, &tr_b.gid, &mut decls);
            let definition_count = sliced.assertions.len();
            let mut asserts = sliced.assertions;
            asserts.extend(tr_a.thread_bounds.clone());
            asserts.extend(tr_b.thread_bounds.clone());
            asserts.push(format!("(distinct {} {})", dag2.name(ra), dag2.name(rb)));
            let mut q = SmtQuerySpec::new(
                format!("gles_p2_bar_{bi}"),
                "pass2",
                "pass2.gles.uniform_control",
                unit,
                decls,
                asserts,
            );
            if enable_sym && module.stage == ShaderStage::Cs {
                let ctx = TwoSafetySymmetryContext::gles(
                    "pass2",
                    "pass2.gles.uniform_control",
                    local_size,
                )
                .with_dag_definitions(definition_count)
                .reject_if(
                    contract.is_some_and(|dc| !dc.active_contracts(unit).is_empty()),
                    "domain_contract_not_bound_to_native_pair",
                );
                let dec = apply_2safety_symmetry_breaking(&mut q, &ctx);
                sym_stats.record_decision(dec);
            }
            let ob = match clean
                .inherit_verified_vacuity(&vac2, false)?
                .verify_with_solver(&q, dispatcher)
            {
                Ok(v) => v
                    .bind_provenance(vec![], Some("uniform GLES barrier".into()))
                    .finalize()
                    .into_receipt(),
                Err(Ok(np)) => np.into_receipt(None, vec![], Some("divergent GLES barrier".into())),
                Err(Err(e)) => return Err(PassError::Smt(e)),
            };
            p2_obs.push(ob);
        }
    }

    if p3_obs.is_empty() {
        p3_obs.push(
            UncheckedObligation::new("pass3", "pass3.gles.no_obligation", unit)
                .audit_empty_opaque([])
                .inherit_verified_vacuity(&vac, false)?
                .verify_structural(false, dispatcher, "no GLES Pass 3 hazards")?,
        );
    }

    Ok((p2_obs, p3_obs, sep_stats, sym_stats))
}

/// Pass 4: Multi-realization GLES 3.x equivalence verifier.
pub fn run_pass4_gles(
    old_mod: &GlesModule,
    new_mod: &GlesModule,
    contract: Option<&DomainContract>,
    opts: &GlesPassOptions,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, bool, Option<bool>), PassError> {
    let (obs, vc, vs, _stats) =
        run_pass4_gles_with_stats(old_mod, new_mod, contract, opts, dispatcher)?;
    Ok((obs, vc, vs))
}

pub fn run_pass4_gles_with_stats(
    old_mod: &GlesModule,
    new_mod: &GlesModule,
    contract: Option<&DomainContract>,
    opts: &GlesPassOptions,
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
    let empty_stats = || {
        if opts.engine_flags.enable_sep_heap {
            SepHeapReceiptStats::enabled_empty()
        } else {
            SepHeapReceiptStats::disabled()
        }
    };
    if opts.dispatch_groups.is_some_and(|size| size.contains(&0))
        || old_mod.local_size != new_mod.local_size
    {
        return Ok((
            vec![mk_gles_unknown(
                "pass4",
                "pass4.gles.dispatch",
                "empty dispatch or different local sizes".into(),
            )],
            false,
            None,
            empty_stats(),
        ));
    }
    // 1. Malformed precision contract -> fail closed UNKNOWN
    if let Some(ref bad) = opts.precision_contract.malformed {
        return Ok((
            vec![mk_gles_unknown(
                "pass4",
                "pass4.gles.precision_contract",
                bad.clone(),
            )],
            false,
            None,
            empty_stats(),
        ));
    }

    // 2. native_fp16_only requires named (device, compiler) contract!
    if opts.native_fp16_only && !opts.precision_contract.is_named() {
        return Ok((
            vec![mk_gles_unknown(
                "pass4",
                "pass4.equiv.gles.native_fp16_guard",
                "native_fp16_only comparison requires a named (device, compiler) precision contract".into(),
            )],
            false,
            None,
            empty_stats(),
        ));
    }

    if old_mod.stage != new_mod.stage {
        return Ok((
            vec![ObligationEvidence {
                pass_id: "pass4".into(),
                check_id: "pass4.gles.stage".into(),
                solver: "gles_equiv".into(),
                solver_version: env!("CARGO_PKG_VERSION").into(),
                execution_mode: "static_check".into(),
                logic: "N/A".into(),
                query_sha256: None,
                elapsed_ms: 0,
                counterexample: None,
                provenance: vec![],
                detail: Some(format!(
                    "GLES stage mismatch: {:?} vs {:?}",
                    old_mod.stage, new_mod.stage
                )),
            }
            .violation()],
            false,
            None,
            empty_stats(),
        ));
    }

    let schedule = build_realization_schedule(&opts.precision_contract, opts.fp_mode);
    let mut final_obs = Vec::new();
    let mut any_vc = false;
    let mut last_vs = None;
    let mut total_sep = empty_stats();

    for (ri, &real) in schedule.iter().enumerate() {
        let (obs, vc, vs, run_sep) =
            eval_gles_pair_once(old_mod, new_mod, contract, opts, real, dispatcher)?;
        total_sep.merge_from(&run_sep);
        any_vc = any_vc || vc;
        last_vs = vs;
        let has_non_proven = obs
            .iter()
            .any(|o| !matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven));
        if has_non_proven {
            return Ok((obs, any_vc, last_vs, total_sep));
        }
        if ri == 0 {
            final_obs = obs;
        } else {
            final_obs.extend(obs);
        }
    }

    Ok((final_obs, any_vc, last_vs, total_sep))
}

fn eval_gles_pair_once(
    old_mod: &GlesModule,
    new_mod: &GlesModule,
    contract: Option<&DomainContract>,
    opts: &GlesPassOptions,
    real: GlesRealization,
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
    let unit = &opts.unit_id;
    let enable_sep = opts.engine_flags.enable_sep_heap;
    let mut dag = SmtDag::new();
    let mut tr_old = GlesSymExec::execute_with_flags(
        old_mod,
        &mut dag,
        "old",
        "",
        real,
        opts.dispatch_groups,
        enable_sep,
    );
    let mut tr_new = GlesSymExec::execute_with_flags(
        new_mod,
        &mut dag,
        "new",
        "",
        real,
        opts.dispatch_groups,
        enable_sep,
    );
    let mut sep_stats = if enable_sep {
        let mut st = SepHeapReceiptStats::enabled_empty();
        st.merge_from(&tr_old.sep_heap_stats);
        st.merge_from(&tr_new.sep_heap_stats);
        st
    } else {
        SepHeapReceiptStats::disabled()
    };

    let mut all_opaques = tr_old.opaques.clone();
    all_opaques.extend(tr_new.opaques.clone());
    if !all_opaques.is_empty() {
        if let Err(fail) =
            UncheckedObligation::new("pass4", "pass4.gles.opaque", unit).audit_opaque(&all_opaques)
        {
            return Ok((vec![fail.into_receipt(vec![])], false, None, sep_stats));
        }
    }

    // gl_PointSize written on either side -> fail closed UNKNOWN (requires point raster contract)!
    if tr_old.gl_point_size_syntactic || tr_new.gl_point_size_syntactic {
        return Ok((
            vec![mk_gles_unknown(
                "pass4",
                "pass4.gles.point_size",
                "gl_PointSize differences require a point rasterization contract".into(),
            )],
            false,
            None,
            sep_stats,
        ));
    }

    // Bind contracts to canonical 32-bit host symbols
    let mut merged_hosts = tr_old.host_symbols.clone();
    for (k, v) in &tr_new.host_symbols {
        merged_hosts.entry(k.clone()).or_insert(*v);
    }
    let (cdecls, cprem, cpins, unres, host_verified) =
        bind_gles_contracts(contract, unit, &merged_hosts, &dag)?;
    if !unres.is_empty() {
        return Ok((
            vec![mk_gles_unknown(
                "pass4",
                "pass4.gles.contract",
                format!("unbound GLES contract symbol(s): {}", unres.join(", ")),
            )],
            false,
            None,
            sep_stats,
        ));
    }

    // Vacuity check via Typestate
    let mut vac_decls = cdecls.clone();
    add_thread_decls(&dag, &tr_old.gtid, &tr_old.gid, &mut vac_decls);
    let mut vac_asserts = tr_old.thread_bounds.clone();
    vac_asserts.extend(cprem.clone());
    vac_asserts.extend(cpins);
    let vac_q = SmtQuerySpec::new(
        format!("gles_p4_vac_{unit}"),
        "pass4",
        "pass4.gles.vacuity",
        unit,
        vac_decls,
        vac_asserts,
    );
    let vac = match UncheckedObligation::new("pass4", "pass4.gles.vacuity", unit)
        .audit_empty_opaque([])
        .verify_vacuity(
            &VacuityCheckInput {
                unit_id: unit.clone(),
                variant_id: unit.clone(),
                contract: contract.cloned(),
                premise_sat_query: vac_q,
                host_verified,
                has_conditional_assumptions: false,
            },
            dispatcher,
        ) {
        Ok(v) => v,
        Err(Ok(fail)) => {
            let s = fail.sat();
            return Ok((vec![fail.into_receipt(vec![])], true, s, sep_stats));
        }
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    // Uninitialized reads (from `out` params or uninit locals) -> UNKNOWN (`counterexample: None`)
    for (ui, &ug) in tr_old
        .uninit_reads
        .iter()
        .chain(tr_new.uninit_reads.iter())
        .enumerate()
    {
        let sliced = dag.collect_slice(&[ug]);
        let mut decls = sliced.declarations;
        merge_decls(&mut decls, &cdecls);
        add_thread_decls(&dag, &tr_old.gtid, &tr_old.gid, &mut decls);
        let mut asserts = sliced.assertions;
        asserts.extend(tr_old.thread_bounds.clone());
        asserts.extend(cprem.clone());
        asserts.push(dag.name(ug).to_owned());
        let q = SmtQuerySpec::new(
            format!("gles_uninit_{ui}"),
            "pass4",
            "pass4.gles.local_init",
            unit,
            decls,
            asserts,
        );
        if dispatcher.solve(&q)?.status != SolverStatus::Unsat {
            return Ok((
                vec![mk_gles_unknown(
                    "pass4",
                    "pass4.gles.local_init",
                    "observable read of potentially uninitialized GLES local/out storage".into(),
                )],
                true,
                Some(true),
                sep_stats,
            ));
        }
    }

    // Check builtin write coverage (`gl_FragDepth`, `gl_Position`) when syntactically written!
    for (side_name, tr) in [("old", &tr_old), ("new", &tr_new)] {
        if tr.frag_depth_syntactic {
            let written = tr
                .frag_depth
                .map(|(_, w)| w)
                .unwrap_or_else(|| dag.lit_bool(false));
            let sliced = dag.collect_slice(&[written]);
            let mut asserts = sliced.assertions;
            asserts.push(format!("(not {})", dag.name(written)));
            let q = SmtQuerySpec::new(
                format!("gles_fd_cov_{side_name}"),
                "pass4",
                "pass4.gles.frag_depth_coverage",
                unit,
                sliced.declarations,
                asserts,
            );
            if dispatcher.solve(&q)?.status != SolverStatus::Unsat {
                return Ok((
                    vec![mk_gles_unknown(
                        "pass4",
                        "pass4.gles.frag_depth_coverage",
                        format!("gl_FragDepth not written on all paths ({side_name})"),
                    )],
                    true,
                    Some(true),
                    sep_stats,
                ));
            }
        }
        if tr.gl_position_syntactic {
            let f = dag.lit_bool(false);
            let ws = tr.gl_position.map(|(_, w)| w).unwrap_or([f; 4]);
            for (ci, &w) in ws.iter().enumerate() {
                let sliced = dag.collect_slice(&[w]);
                let mut asserts = sliced.assertions;
                asserts.push(format!("(not {})", dag.name(w)));
                let q = SmtQuerySpec::new(
                    format!("gles_pos_cov_{side_name}_{ci}"),
                    "pass4",
                    "pass4.gles.position_coverage",
                    unit,
                    sliced.declarations,
                    asserts,
                );
                if dispatcher.solve(&q)?.status != SolverStatus::Unsat {
                    return Ok((
                        vec![mk_gles_unknown(
                            "pass4",
                            "pass4.gles.position_coverage",
                            format!("gl_Position.{ci} not written on all paths ({side_name})"),
                        )],
                        true,
                        Some(true),
                        sep_stats,
                    ));
                }
            }
        }
    }

    let mut obs = Vec::new();

    // A0. Under separation heap (`--enable-sep-heap`), check uninit writes first, then compare SSBO array regions via SepHeap probes!
    let mut sep_covered_keys: BTreeSet<String> = BTreeSet::new();
    if enable_sep {
        for w in tr_old.writes.iter().chain(tr_new.writes.iter()) {
            for s_chk in &w.values {
                if s_chk.init != dag.lit_bool(true) {
                    let sliced_u = dag.collect_slice(&[s_chk.init, w.reach]);
                    let mut au = sliced_u.assertions;
                    au.push(format!(
                        "(and {} (not {}))",
                        dag.name(w.reach),
                        dag.name(s_chk.init)
                    ));
                    let qu = SmtQuerySpec::new(
                        "gles_w_uninit_sep",
                        "pass4",
                        "pass4.gles.local_init",
                        unit,
                        sliced_u.declarations,
                        au,
                    );
                    if dispatcher.solve(&qu)?.status != SolverStatus::Unsat {
                        return Ok((
                            vec![mk_gles_unknown(
                                "pass4",
                                "pass4.gles.local_init",
                                format!("uninitialized value written to '{}'", w.phys_key),
                            )],
                            true,
                            Some(true),
                            sep_stats,
                        ));
                    }
                }
            }
        }
        if let (Some(mut old_heap), Some(mut new_heap)) =
            (tr_old.sep_heap.take(), tr_new.sep_heap.take())
        {
            obs.extend(old_heap.binding_coverage(&new_heap));
            let t_live = dag.lit_bool(true);
            let probes = SepHeap::build_equivalence_probes(&mut dag, &old_heap, &new_heap, |r| {
                matches!(r, HeapRegionId::Buffer(_))
            });
            for probe in probes {
                let pkey = match &probe.region {
                    HeapRegionId::Buffer(k) => {
                        sep_covered_keys.insert(k.clone());
                        k.clone()
                    }
                    other => other.stable_key(),
                };
                let safe_k: String = pkey
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                let mem_name = format!("gl_arr_{safe_k}");
                let old_n = old_heap.read_value(
                    &mut dag,
                    &probe.region,
                    &probe.range,
                    t_live,
                    probe.sort,
                    &mem_name,
                );
                let new_n = new_heap.read_value(
                    &mut dag,
                    &probe.region,
                    &probe.range,
                    t_live,
                    probe.sort,
                    &mem_name,
                );
                let check_id = format!("pass4.gles.sep.{}", probe.label.replace(':', "_"));
                let mut roots = vec![old_n, new_n];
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
                merge_decls(&mut decls, &cdecls);
                let mut asserts = sliced.assertions;
                asserts.extend(dag.relevant_extra_assertions(&decls));
                asserts.extend(tr_old.thread_bounds.clone());
                asserts.extend(cprem.clone());
                asserts.extend(env.assertions.clone());
                let viol = match probe.sort {
                    SmtSort::Fp(w) => {
                        if opts.comparison.mode == ComparisonMode::BitExact
                            && opts.comparison.signed_zero_rule != "ignore_sign"
                        {
                            format!("(distinct {} {})", dag.name(old_n), dag.name(new_n))
                        } else {
                            build_fp_violation_smt2(
                                dag.name(old_n),
                                dag.name(new_n),
                                w,
                                &opts.comparison,
                            )
                        }
                    }
                    _ => format!("(distinct {} {})", dag.name(old_n), dag.name(new_n)),
                };
                asserts.push(viol);
                let q = SmtQuerySpec::new(
                    format!("gles_p4_sep_{}", probe.label.replace(':', "_")),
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
                            Some(format!(
                                "GLES SepHeap '{}' equivalent ({})",
                                probe.label,
                                real.label()
                            )),
                        )
                        .finalize()
                        .into_receipt(),
                    Err(Ok(np)) => {
                        let mut extra = BTreeMap::new();
                        extra.insert("physical_binding".into(), json!(pkey));
                        extra.insert("probe".into(), json!(probe.label));
                        if let Some(mv) = np.outcome().model.get(dag.name(old_n)) {
                            extra.insert("old_value".into(), mv.to_json_value());
                        }
                        if let Some(mv) = np.outcome().model.get(dag.name(new_n)) {
                            extra.insert("new_value".into(), mv.to_json_value());
                        }
                        let cx = if matches!(np, NonProvenOutcome::Violation { .. }) {
                            Some(merge_counterexample_fields(np.outcome(), extra))
                        } else {
                            None
                        };
                        np.into_receipt(
                            cx,
                            vec![],
                            Some(format!(
                                "GLES SepHeap '{}' differs ({})",
                                probe.label,
                                real.label()
                            )),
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

    // A. Compare physical SSBO writes (keyed by physical binding + byte offset!)
    let mut old_w: BTreeMap<String, Vec<&GlesWriteEvent>> = BTreeMap::new();
    let mut new_w: BTreeMap<String, Vec<&GlesWriteEvent>> = BTreeMap::new();
    for w in &tr_old.writes {
        if sep_covered_keys.contains(&w.phys_key) {
            continue;
        }
        old_w.entry(w.phys_key.clone()).or_default().push(w);
    }
    for w in &tr_new.writes {
        if sep_covered_keys.contains(&w.phys_key) {
            continue;
        }
        new_w.entry(w.phys_key.clone()).or_default().push(w);
    }
    let mut all_wkeys: BTreeSet<String> = old_w.keys().cloned().collect();
    all_wkeys.extend(new_w.keys().cloned());

    for pkey in all_wkeys {
        let check_id = format!("pass4.gles.write.{}", pkey.replace(':', "_"));
        let (Some(wo_list), Some(wn_list)) = (old_w.get(&pkey), new_w.get(&pkey)) else {
            obs.push(
                ObligationEvidence {
                    pass_id: "pass4".into(),
                    check_id,
                    solver: "gles_equiv".into(),
                    solver_version: env!("CARGO_PKG_VERSION").into(),
                    execution_mode: "static_check".into(),
                    logic: "N/A".into(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: None,
                    provenance: vec![],
                    detail: Some(format!("GLES buffer '{pkey}' written on only one side")),
                }
                .violation(),
            );
            continue;
        };
        // Earlier whole-field writes are dead wherever an unconditional final
        // write covers the same field, or both writes have the same guard.
        // Indexed stores can refer to distinct observable array elements.
        let unconditional = dag.lit_bool(true);
        let covers_earlier_writes = |writes: &[&GlesWriteEvent]| {
            writes.split_last().is_some_and(|(last, earlier)| {
                earlier.iter().all(|w| {
                    w.index.is_none()
                        && last.index.is_none()
                        && (last.reach == unconditional || w.reach == last.reach)
                        && w.values.len() == last.values.len()
                        && w.values
                            .iter()
                            .zip(&last.values)
                            .all(|(a, b)| a.ty == b.ty && a.width == b.width)
                })
            })
        };
        if !covers_earlier_writes(wo_list) || !covers_earlier_writes(wn_list) {
            obs.push(mk_gles_unknown(
                "pass4",
                &check_id,
                format!("multiple stores to '{pkey}' need a whole-buffer comparison"),
            ));
            continue;
        }
        let wo = wo_list[wo_list.len() - 1];
        let wn = wn_list[wn_list.len() - 1];
        // Also check uninitialized writes (e.g. from `out` param copied to SSBO!)
        let mut roots = vec![wo.reach, wn.reach];
        if let Some(i) = wo.index {
            roots.push(i);
        }
        if let Some(i) = wn.index {
            roots.push(i);
        }
        let mut val_viols = Vec::new();
        for (a, b) in wo.values.iter().zip(wn.values.iter()) {
            // Check if written scalar itself was uninitialized (`a.init` or `b.init` false!)
            for s_chk in [a, b] {
                if s_chk.init != dag.lit_bool(true) {
                    let sliced_u = dag.collect_slice(&[s_chk.init, wo.reach, wn.reach]);
                    let mut au = sliced_u.assertions;
                    au.push(format!(
                        "(and {} (not {}))",
                        dag.name(wo.reach),
                        dag.name(s_chk.init)
                    ));
                    let qu = SmtQuerySpec::new(
                        "gles_w_uninit",
                        "pass4",
                        "pass4.gles.local_init",
                        unit,
                        sliced_u.declarations,
                        au,
                    );
                    if dispatcher.solve(&qu)?.status != SolverStatus::Unsat {
                        return Ok((
                            vec![mk_gles_unknown(
                                "pass4",
                                "pass4.gles.local_init",
                                format!("uninitialized value written to '{pkey}'"),
                            )],
                            true,
                            Some(true),
                            sep_stats,
                        ));
                    }
                }
            }
            roots.push(a.node);
            roots.push(b.node);
            val_viols.push(gles_scalar_violation(&dag, *a, *b, &opts.comparison));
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
        merge_decls(&mut decls, &cdecls);
        let mut asserts = sliced.assertions;
        asserts.extend(dag.relevant_extra_assertions(&decls));
        asserts.extend(tr_old.thread_bounds.clone());
        asserts.extend(cprem.clone());
        asserts.extend(env.assertions.clone());
        let mut diff_terms = val_viols;
        if let (Some(oi), Some(ni)) = (wo.index, wn.index) {
            diff_terms.push(format!("(distinct {} {})", dag.name(oi), dag.name(ni)));
        }
        let diff_expr = if diff_terms.is_empty() {
            "false".to_string()
        } else if diff_terms.len() == 1 {
            diff_terms[0].clone()
        } else {
            format!("(or {})", diff_terms.join(" "))
        };
        let reach_diff = format!("(distinct {} {})", dag.name(wo.reach), dag.name(wn.reach));
        asserts.push(format!(
            "(or {reach_diff} (and {} {} {diff_expr}))",
            dag.name(wo.reach),
            dag.name(wn.reach),
        ));
        let q = SmtQuerySpec::new(
            format!("gles_p4_w_{}", pkey.replace(':', "_")),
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
                    Some(format!(
                        "GLES buffer '{pkey}' equivalent ({}, math_sites={})",
                        real.label(),
                        sliced.math_sites.len()
                    )),
                )
                .finalize()
                .into_receipt(),
            Err(Ok(np)) => {
                let mut extra = BTreeMap::new();
                extra.insert("physical_binding".into(), json!(pkey));
                extra.insert("precision_model".into(), json!(real.label()));
                if let Some(a) = wo.values.first() {
                    if let Some(mv) = np.outcome().model.get(dag.name(a.node)) {
                        extra.insert("old_value".into(), mv.to_json_value());
                    }
                }
                if let Some(b) = wn.values.first() {
                    if let Some(mv) = np.outcome().model.get(dag.name(b.node)) {
                        extra.insert("new_value".into(), mv.to_json_value());
                    }
                }
                let cx = if matches!(np, NonProvenOutcome::Violation { .. }) {
                    Some(merge_counterexample_fields(np.outcome(), extra))
                } else {
                    None
                };
                np.into_receipt(
                    cx,
                    vec![],
                    Some(format!("GLES buffer '{pkey}' differs ({})", real.label())),
                )
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };
        obs.push(ob);
    }

    // B. Compare `gl_FragDepth` (defaulting unwritten peer to `gl_FragCoord.z`, witness at 0.5!)
    if tr_old.frag_depth_syntactic || tr_new.frag_depth_syntactic {
        let t = dag.lit_bool(true);
        let o_fd = tr_old.frag_depth.map(|(v, _)| v).unwrap_or(GlesSymScalar {
            node: tr_old.frag_coord_z,
            ty: GlesScalar::Float,
            width: 32,
            precision: GlesPrecision::Highp,
            init: t,
        });
        let n_fd = tr_new.frag_depth.map(|(v, _)| v).unwrap_or(GlesSymScalar {
            node: tr_new.frag_coord_z,
            ty: GlesScalar::Float,
            width: 32,
            precision: GlesPrecision::Highp,
            init: t,
        });
        let check_id = "pass4.gles.depth.FragDepth";
        let sliced = dag.collect_slice(&[o_fd.node, n_fd.node]);
        let clean = match UncheckedObligation::new("pass4", check_id, unit)
            .audit_opaque(&sliced.opaque_refs)
        {
            Ok(c) => c,
            Err(fail) => {
                obs.push(fail.into_receipt(vec![]));
                return Ok((obs, true, Some(true), sep_stats));
            }
        };
        let mut decls = sliced.declarations;
        merge_decls(&mut decls, &cdecls);
        let mut asserts = sliced.assertions;
        asserts.extend(dag.relevant_extra_assertions(&decls));
        asserts.extend(cprem.clone());
        let viol = gles_scalar_violation(&dag, o_fd, n_fd, &opts.comparison);
        asserts.push(viol);
        let q = SmtQuerySpec::new(
            "gles_p4_fd",
            "pass4",
            check_id,
            unit,
            decls.clone(),
            asserts.clone(),
        );
        let ob = match clean
            .inherit_verified_vacuity(&vac, false)?
            .verify_with_solver(&q, dispatcher)
        {
            Ok(v) => v
                .bind_provenance(
                    vec![],
                    Some(format!("depth:FragDepth equivalent ({})", real.label())),
                )
                .finalize()
                .into_receipt(),
            Err(Ok(np)) => {
                // If default gl_FragCoord.z is involved, pin concrete pixel window depth 0.5 for witness!
                let mut model = np.outcome().model.clone();
                let fcz_name = dag.name(tr_old.frag_coord_z).to_owned();
                if matches!(np, NonProvenOutcome::Violation { .. })
                    && decls.iter().any(|d| d.contains(&fcz_name))
                {
                    let mut pin_asserts = asserts;
                    pin_asserts.push(format!("(= {fcz_name} {})", fp_lit(0.5, 32)));
                    let qpin = SmtQuerySpec::new(
                        "gles_p4_fd_pin",
                        "pass4",
                        check_id,
                        unit,
                        decls,
                        pin_asserts,
                    );
                    if let Ok(po) = dispatcher.solve(&qpin) {
                        if po.status == SolverStatus::Sat {
                            model = po.model;
                        }
                    }
                }
                let mut extra = BTreeMap::new();
                extra.insert("builtin_output".into(), json!("depth:FragDepth"));
                if let Some(mv) = model.get(dag.name(o_fd.node)) {
                    extra.insert("old_value".into(), mv.to_json_value());
                }
                if let Some(mv) = model.get(dag.name(n_fd.node)) {
                    extra.insert("new_value".into(), mv.to_json_value());
                }
                let cx = if matches!(np, NonProvenOutcome::Violation { .. }) {
                    Some(merge_counterexample_fields(np.outcome(), extra))
                } else {
                    None
                };
                np.into_receipt(
                    cx,
                    vec![],
                    Some(format!("depth:FragDepth differs ({})", real.label())),
                )
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };
        obs.push(ob);
    }

    // C. Compare `gl_Position` per component (`builtin_out:Position.{0..3}`)
    if tr_old.gl_position_syntactic || tr_new.gl_position_syntactic {
        if let (Some((op, _)), Some((np_, _))) = (tr_old.gl_position, tr_new.gl_position) {
            for c in 0..4 {
                let check_id = format!("pass4.gles.builtin_out.Position.{c}");
                let sliced = dag.collect_slice(&[op[c].node, np_[c].node]);
                let clean = match UncheckedObligation::new("pass4", &check_id, unit)
                    .audit_opaque(&sliced.opaque_refs)
                {
                    Ok(cl) => cl,
                    Err(fail) => {
                        obs.push(fail.into_receipt(vec![]));
                        continue;
                    }
                };
                let mut decls = sliced.declarations;
                merge_decls(&mut decls, &cdecls);
                let mut asserts = sliced.assertions;
                asserts.extend(dag.relevant_extra_assertions(&decls));
                asserts.extend(cprem.clone());
                asserts.push(gles_scalar_violation(&dag, op[c], np_[c], &opts.comparison));
                let q = SmtQuerySpec::new(
                    format!("gles_p4_pos_{c}"),
                    "pass4",
                    &check_id,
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
                            Some(format!(
                                "builtin_out:Position.{c} equivalent ({})",
                                real.label()
                            )),
                        )
                        .finalize()
                        .into_receipt(),
                    Err(Ok(np)) => {
                        let mut extra = BTreeMap::new();
                        extra.insert(
                            "builtin_output".into(),
                            json!(format!("builtin_out:Position.{c}")),
                        );
                        if let Some(mv) = np.outcome().model.get(dag.name(op[c].node)) {
                            extra.insert("old_value".into(), mv.to_json_value());
                        }
                        if let Some(mv) = np.outcome().model.get(dag.name(np_[c].node)) {
                            extra.insert("new_value".into(), mv.to_json_value());
                        }
                        let cx = if matches!(np, NonProvenOutcome::Violation { .. }) {
                            Some(merge_counterexample_fields(np.outcome(), extra))
                        } else {
                            None
                        };
                        np.into_receipt(
                            cx,
                            vec![],
                            Some(format!(
                                "builtin_out:Position.{c} differs ({})",
                                real.label()
                            )),
                        )
                    }
                    Err(Err(e)) => return Err(PassError::Smt(e)),
                };
                obs.push(ob);
            }
        }
    }

    // D. Compare declared stage outputs (`layout(location=N) out ...`)
    let mut all_outs: BTreeSet<String> = tr_old.stage_outputs.keys().cloned().collect();
    all_outs.extend(tr_new.stage_outputs.keys().cloned());
    for okey in all_outs {
        let check_id = format!("pass4.gles.output.{}", okey.replace(':', "_"));
        let (Some((oa, or_)), Some((nb, nr_))) = (
            tr_old.stage_outputs.get(&okey),
            tr_new.stage_outputs.get(&okey),
        ) else {
            obs.push(
                ObligationEvidence {
                    pass_id: "pass4".into(),
                    check_id,
                    solver: "gles_equiv".into(),
                    solver_version: env!("CARGO_PKG_VERSION").into(),
                    execution_mode: "static_check".into(),
                    logic: "N/A".into(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: None,
                    provenance: vec![],
                    detail: Some(format!("GLES output '{okey}' present on only one side")),
                }
                .violation(),
            );
            continue;
        };
        let mut roots = vec![*or_, *nr_];
        let mut val_viols = Vec::new();
        for (a, b) in oa.iter().zip(nb.iter()) {
            roots.push(a.node);
            roots.push(b.node);
            val_viols.push(gles_scalar_violation(&dag, *a, *b, &opts.comparison));
        }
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
        merge_decls(&mut decls, &cdecls);
        let mut asserts = sliced.assertions;
        asserts.extend(dag.relevant_extra_assertions(&decls));
        asserts.extend(cprem.clone());
        asserts.extend(env.assertions.clone());
        let reach_diff = format!("(distinct {} {})", dag.name(*or_), dag.name(*nr_));
        let vdiff = if val_viols.is_empty() {
            "false".to_string()
        } else if val_viols.len() == 1 {
            val_viols[0].clone()
        } else {
            format!("(or {})", val_viols.join(" "))
        };
        asserts.push(format!(
            "(or {reach_diff} (and {} {} {vdiff}))",
            dag.name(*or_),
            dag.name(*nr_)
        ));
        let q = SmtQuerySpec::new(
            format!("gles_p4_out_{}", okey.replace(':', "_")),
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
                    Some(format!(
                        "GLES output '{okey}' equivalent ({})",
                        real.label()
                    )),
                )
                .finalize()
                .into_receipt(),
            Err(Ok(np)) => {
                let mut extra = BTreeMap::new();
                extra.insert("output".into(), json!(okey));
                if let Some(a) = oa.first() {
                    if let Some(mv) = np.outcome().model.get(dag.name(a.node)) {
                        extra.insert("old_value".into(), mv.to_json_value());
                    }
                }
                if let Some(b) = nb.first() {
                    if let Some(mv) = np.outcome().model.get(dag.name(b.node)) {
                        extra.insert("new_value".into(), mv.to_json_value());
                    }
                }
                let cx = if matches!(np, NonProvenOutcome::Violation { .. }) {
                    Some(merge_counterexample_fields(np.outcome(), extra))
                } else {
                    None
                };
                np.into_receipt(
                    cx,
                    vec![],
                    Some(format!("GLES output '{okey}' differs ({})", real.label())),
                )
            }
            Err(Err(e)) => return Err(PassError::Smt(e)),
        };
        obs.push(ob);
    }

    if obs.is_empty() {
        obs.push(
            UncheckedObligation::new("pass4", "pass4.gles.no_outputs", unit)
                .audit_empty_opaque([])
                .inherit_verified_vacuity(&vac, false)?
                .verify_structural(
                    false,
                    dispatcher,
                    "both GLES shaders have identical empty observables",
                )?,
        );
    }

    Ok((obs, true, Some(true), sep_stats))
}

fn gles_type_byte_size(ty: &GlesType) -> u32 {
    match ty {
        GlesType::Scalar(_) => 4,
        GlesType::Vector { len, .. } => (4 * u32::from(*len)).clamp(4, 16),
        _ => 4,
    }
}

fn gles_scalar_violation(
    dag: &SmtDag,
    a: GlesSymScalar,
    b: GlesSymScalar,
    spec: &ComparisonSpec,
) -> String {
    let an = dag.name(a.node);
    let bn = dag.name(b.node);
    if a.ty.is_float() && b.ty.is_float() {
        if spec.mode == ComparisonMode::BitExact && spec.signed_zero_rule != "ignore_sign" {
            if a.width == b.width {
                format!("(distinct {an} {bn})")
            } else {
                let a32 = if a.width == 16 {
                    format!("((_ to_fp 8 24) RNE {an})")
                } else {
                    an.to_string()
                };
                let b32 = if b.width == 16 {
                    format!("((_ to_fp 8 24) RNE {bn})")
                } else {
                    bn.to_string()
                };
                format!("(distinct {a32} {b32})")
            }
        } else {
            let w = a.width.max(b.width);
            let aa = if a.width < w {
                format!("((_ to_fp 8 24) RNE {an})")
            } else {
                an.to_string()
            };
            let bb = if b.width < w {
                format!("((_ to_fp 8 24) RNE {bn})")
            } else {
                bn.to_string()
            };
            build_fp_violation_smt2(&aa, &bb, w, spec)
        }
    } else {
        format!("(distinct {an} {bn})")
    }
}

fn add_thread_decls(dag: &SmtDag, gtid: &[NodeId; 3], gid: &[NodeId; 3], decls: &mut Vec<String>) {
    let extra: Vec<String> = gtid
        .iter()
        .chain(gid.iter())
        .map(|&n| format!("(declare-const {} (_ BitVec 32))", dag.name(n)))
        .collect();
    merge_decls(decls, &extra);
}

fn mk_gles_unknown(pass_id: &str, check_id: &str, detail: String) -> ObligationReceipt {
    ObligationEvidence {
        pass_id: pass_id.into(),
        check_id: check_id.into(),
        solver: "gles_equiv".into(),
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
}
