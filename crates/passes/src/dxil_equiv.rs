mod output;
pub use output::DxilOutputAssertion;

use crate::error::PassError;
use crate::pass4_equiv::extract_decl_name;
use crate::sep_heap::{
    AccessSpan, EffectFootprint, HeapRegionId, SepHeap, SymByteRange, ValFootprintMap,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use sv_dxil_frontend::{DxilFunction, DxilModule, DxilOp, LlvmConst, LlvmType, LlvmValue};
use sv_ir::*;
use sv_smt::*;

/// Canonical ABI v2 PS input semantic -> fixed canonical `in_sig{id}_r0_c{col}` ID
pub fn canonical_ps_input_map() -> BTreeMap<(String, u32), u32> {
    let mut m = BTreeMap::new();
    m.insert(("SV_POSITION".into(), 0), 0);
    m.insert(("TEXCOORD".into(), 0), 1);
    m.insert(("TEXCOORD".into(), 1), 2);
    m.insert(("TEXCOORD".into(), 2), 3);
    m.insert(("TEXCOORD".into(), 3), 4);
    m.insert(("TEXCOORD".into(), 4), 5);
    m.insert(("COLOR".into(), 0), 6);
    m.insert(("SV_ISFRONTFACE".into(), 0), 7);
    m
}

pub const MRT_LANES: [(u32, u32, &str, &str); 16] = [
    (0, 0, "MRT0.r", "BaseColor.r"),
    (0, 1, "MRT0.g", "BaseColor.g"),
    (0, 2, "MRT0.b", "BaseColor.b"),
    (0, 3, "MRT0.a", "Metallic"),
    (1, 0, "MRT1.r", "WorldNormal.x"),
    (1, 1, "MRT1.g", "WorldNormal.y"),
    (1, 2, "MRT1.b", "WorldNormal.z"),
    (1, 3, "MRT1.a", "Roughness"),
    (2, 0, "MRT2.r", "Emissive.r"),
    (2, 1, "MRT2.g", "Emissive.g"),
    (2, 2, "MRT2.b", "Emissive.b"),
    (2, 3, "MRT2.a", "Specular"),
    (3, 0, "MRT3.r", "AmbientOcclusion"),
    (3, 1, "MRT3.g", "OpacityMask"),
    (3, 2, "MRT3.b", "ShadingModelID"),
    (3, 3, "MRT3.a", "Anisotropy"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CbvBindingMode {
    #[default]
    Raw,
    EqualInput,
    SymbolicMapped,
    Reflected,
    SerializedDefault,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CbvBindingSpec {
    #[serde(default)]
    pub lhs_cbv0_floats: Vec<f32>,
    #[serde(default)]
    pub rhs_cbv0_floats: Vec<f32>,
    #[serde(default)]
    pub symbolic_equations: Vec<String>,
    /// Simultaneous RHS CBV space renames, before binding fixture values.
    #[serde(default, deserialize_with = "deserialize_cbv_spaces")]
    pub remap_rhs_cbv_spaces: BTreeMap<u32, u32>,
    #[serde(default)]
    pub canonicalize_ps_inputs: bool,
    #[serde(default)]
    pub canonical_interpolant_domain: bool,
}

// The standard map deserializer would silently overwrite repeated source keys.
fn deserialize_cbv_spaces<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<u32, u32>, D::Error> {
    struct Spaces;
    impl<'de> serde::de::Visitor<'de> for Spaces {
        type Value = BTreeMap<u32, u32>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a map of CBV source spaces to destination spaces")
        }

        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            mut map: M,
        ) -> Result<Self::Value, M::Error> {
            let mut spaces = BTreeMap::new();
            while let Some((from, to)) = map.next_entry::<u32, u32>()? {
                if spaces.insert(from, to).is_some() {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate CBV source space {from}"
                    )));
                }
            }
            Ok(spaces)
        }
    }
    deserializer.deserialize_map(Spaces)
}

#[derive(Debug, Clone)]
pub struct DxilEquivOptions {
    pub unit_id: String,
    pub min_precision_as_fp16: bool,
    pub cbv_mode: CbvBindingMode,
    pub cbv_bindings: Option<CbvBindingSpec>,
    pub comparison: ComparisonSpec,
    pub engine_flags: EngineFeatureFlags,
}

#[derive(Debug, Clone)]
enum DxSymVal {
    Scalar(NodeId),
    Tuple(Vec<DxSymVal>),
    Handle {
        class: u32,
        space: u32,
        slot: u32,
        kind: u32,
    },
    Undef,
}

impl DxSymVal {
    fn scalar(&self) -> Option<NodeId> {
        match self {
            DxSymVal::Scalar(id) => Some(*id),
            DxSymVal::Tuple(v) => v.first().and_then(DxSymVal::scalar),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DxilObservable {
    pub key: String,
    pub node: NodeId,
    pub sort: SmtSort,
    pub reach: NodeId,
    pub after_discard: NodeId,
}

pub struct DxilExecResult {
    pub observables: BTreeMap<String, DxilObservable>,
    pub raw_uav_writes: BTreeMap<u32, DxilObservable>, // byte_offset -> written scalar
    pub cbv_inputs: BTreeSet<String>,
    pub in_sig_inputs: BTreeSet<String>,
    pub srv_word_nodes: BTreeMap<u32, NodeId>, // word_idx -> FP32/BV32 symbol NodeId
    pub opaque_ops: Vec<OpaqueRef>,
    pub ever_discarded: NodeId,
    incomplete: Vec<OpaqueRef>,
    strides: BTreeMap<bool, i64>,
    pub sep_heap_stats: SepHeapReceiptStats,
    pub sep_heap: Option<SepHeap>,
}

/// Direct symbolic executor on `DxilModule`.
pub fn execute_dxil_symbolic(
    dxil: &DxilModule,
    dag: &mut SmtDag,
    side: &str,
    min_precision_as_fp16: bool,
) -> Result<DxilExecResult, PassError> {
    execute_dxil_symbolic_with_flags(dxil, dag, side, min_precision_as_fp16, false)
}

/// DXIL symbolic executor with separation heap (`--enable-sep-heap`) support.
pub fn execute_dxil_symbolic_with_flags(
    dxil: &DxilModule,
    dag: &mut SmtDag,
    side: &str,
    min_precision_as_fp16: bool,
    enable_sep_heap: bool,
) -> Result<DxilExecResult, PassError> {
    let func = dxil.entry_function().ok_or_else(|| {
        PassError::Config(format!("DXIL missing entry function '{}'", dxil.entry_name))
    })?;

    let mut vals: BTreeMap<usize, DxSymVal> = BTreeMap::new();
    let mut observables = BTreeMap::new();
    let mut raw_uav_writes = BTreeMap::new();
    let mut cbv_inputs = BTreeSet::new();
    let mut in_sig_inputs = BTreeSet::new();
    let mut srv_word_nodes = BTreeMap::new();
    let mut opaque_ops = Vec::new();
    let mut incomplete = Vec::new();
    let mut strides = BTreeMap::new();
    let mut ever_discarded = dag.lit_bool(false);
    let mut sep_heap = if enable_sep_heap {
        SepHeap::new()
    } else {
        SepHeap::default()
    };
    let mut val_footprints = ValFootprintMap::new();

    // Track known linear byte offsets for rawBufferLoad/rawBufferStore:
    // `tid_x * stride + const_offset` -> `const_offset`
    let mut addr_const_offset: BTreeMap<usize, Address> = BTreeMap::new();

    // Execute basic blocks in RPO order (supported DXIL shaders are DAGs or small bounded loops)
    let rpo = dxil_rpo(func);
    let mut edge_reach: BTreeMap<(usize, usize), NodeId> = BTreeMap::new();
    let mut block_reach: BTreeMap<usize, NodeId> = BTreeMap::new();
    let t_true = dag.lit_bool(true);
    block_reach.insert(0, t_true);

    for bb_idx in rpo {
        if func
            .blocks
            .get(bb_idx)
            .and_then(|b| b.instructions.last())
            .is_some_and(|inst| match &inst.op {
                DxilOp::Br { target_bb } => block_reach.contains_key(target_bb),
                DxilOp::CondBr {
                    true_bb, false_bb, ..
                } => block_reach.contains_key(true_bb) || block_reach.contains_key(false_bb),
                DxilOp::Switch {
                    default_bb, cases, ..
                } => {
                    block_reach.contains_key(default_bb)
                        || cases.iter().any(|(_, b)| block_reach.contains_key(b))
                }
                _ => false,
            })
        {
            incomplete.push(OpaqueRef {
                node: format!("bb{bb_idx}"),
                op_name: "loop".into(),
                reason: "DXIL backedge outside acyclic executor".into(),
            });
        }
        let Some(blk) = func.blocks.get(bb_idx) else {
            continue;
        };
        let reach = if bb_idx == 0 {
            t_true
        } else {
            let inc: Vec<NodeId> = edge_reach
                .iter()
                .filter(|((_, dst), _)| *dst == bb_idx)
                .map(|(_, &r)| r)
                .collect();
            if inc.is_empty() {
                dag.lit_bool(false)
            } else if let [only] = inc.as_slice() {
                *only
            } else {
                let expr = format!("(or {})", dag.join_names(&inc));
                dag.define("dx_br", SmtSort::Bool, expr, inc)
            }
        };
        block_reach.insert(bb_idx, reach);

        for inst in &blk.instructions {
            match &inst.op {
                DxilOp::Phi { ty, incomings } => {
                    if let Some(vid) = inst.val_id {
                        let mut active: Vec<(NodeId, DxSymVal)> = Vec::new();
                        for &(v_id, pbb) in incomings {
                            if let Some(&er) = edge_reach.get(&(pbb, bb_idx)) {
                                let sv =
                                    get_dx_val(dxil, func, v_id, &vals, dag, min_precision_as_fp16);
                                active.push((er, sv));
                            }
                        }
                        if active.is_empty() {
                            if let Some(&(v_id, _)) = incomings.first() {
                                let sv =
                                    get_dx_val(dxil, func, v_id, &vals, dag, min_precision_as_fp16);
                                vals.insert(vid, sv);
                            } else {
                                let s = llvm_ty_to_sort(&dxil.types, *ty, min_precision_as_fp16);
                                vals.insert(
                                    vid,
                                    DxSymVal::Scalar(
                                        dag.declare_const(format!("phi_{side}_{vid}"), s),
                                    ),
                                );
                            }
                        } else if let Some((_, mut acc)) = active.pop() {
                            while let Some((c, v)) = active.pop() {
                                acc = select_dx(dag, c, &v, &acc);
                            }
                            vals.insert(vid, acc);
                        }
                    }
                }
                DxilOp::BinOp {
                    opcode,
                    is_fp,
                    lhs,
                    rhs,
                    ..
                } => {
                    let lv = get_dx_val(dxil, func, *lhs, &vals, dag, min_precision_as_fp16);
                    let rv = get_dx_val(dxil, func, *rhs, &vals, dag, min_precision_as_fp16);
                    if let Some(vid) = inst.val_id {
                        // Track byte-offset arithmetic (`tid * stride + const_off` or `base | const_off`)
                        if !*is_fp {
                            if let Some(off) =
                                track_addr_offset(*opcode, *lhs, *rhs, func, &addr_const_offset)
                            {
                                addr_const_offset.insert(vid, off);
                            }
                        }
                        let res_sort =
                            llvm_ty_to_sort(&dxil.types, inst.result_ty, min_precision_as_fp16);
                        let res = eval_dx_binop(dag, *opcode, *is_fp, res_sort, &lv, &rv);
                        vals.insert(vid, DxSymVal::Scalar(res));
                    }
                }
                DxilOp::Cast {
                    cast_op,
                    src,
                    dst_ty,
                } => {
                    if let Some(vid) = inst.val_id {
                        let sv = get_dx_val(dxil, func, *src, &vals, dag, min_precision_as_fp16);
                        let dst_sort = llvm_ty_to_sort(&dxil.types, *dst_ty, min_precision_as_fp16);
                        let res = eval_dx_cast(dag, *cast_op, dst_sort, &sv);
                        vals.insert(vid, DxSymVal::Scalar(res));
                    }
                }
                DxilOp::Cmp {
                    is_fp,
                    pred,
                    lhs,
                    rhs,
                } => {
                    if let Some(vid) = inst.val_id {
                        let lv = get_dx_val(dxil, func, *lhs, &vals, dag, min_precision_as_fp16);
                        let rv = get_dx_val(dxil, func, *rhs, &vals, dag, min_precision_as_fp16);
                        let res = eval_dx_cmp(dag, *is_fp, *pred, &lv, &rv);
                        vals.insert(vid, DxSymVal::Scalar(res));
                    }
                }
                DxilOp::Select {
                    cond,
                    true_val,
                    false_val,
                } => {
                    if let Some(vid) = inst.val_id {
                        let c = get_dx_val(dxil, func, *cond, &vals, dag, min_precision_as_fp16);
                        let tv =
                            get_dx_val(dxil, func, *true_val, &vals, dag, min_precision_as_fp16);
                        let fv =
                            get_dx_val(dxil, func, *false_val, &vals, dag, min_precision_as_fp16);
                        let cn = c.scalar().unwrap_or_else(|| dag.lit_bool(true));
                        vals.insert(vid, select_dx(dag, cn, &tv, &fv));
                    }
                }
                DxilOp::ExtractVal { agg, indices } => {
                    if let Some(vid) = inst.val_id {
                        let av = get_dx_val(dxil, func, *agg, &vals, dag, min_precision_as_fp16);
                        let mut cur = &av;
                        for &idx in indices {
                            if let DxSymVal::Tuple(v) = cur {
                                if let Some(elem) = v.get(idx as usize) {
                                    cur = elem;
                                }
                            }
                        }
                        vals.insert(vid, cur.clone());
                    }
                }
                DxilOp::InsertVal { agg, val, indices } => {
                    if let Some(vid) = inst.val_id {
                        let mut av =
                            get_dx_val(dxil, func, *agg, &vals, dag, min_precision_as_fp16);
                        let vv = get_dx_val(dxil, func, *val, &vals, dag, min_precision_as_fp16);
                        if let (DxSymVal::Tuple(ref mut vec), Some(&i)) = (&mut av, indices.first())
                        {
                            if (i as usize) < vec.len() {
                                vec[i as usize] = vv;
                            }
                        }
                        vals.insert(vid, av);
                    }
                }
                DxilOp::Call {
                    callee_name,
                    dx_op_id,
                    args,
                    ..
                } => {
                    let res_sort =
                        llvm_ty_to_sort(&dxil.types, inst.result_ty, min_precision_as_fp16);
                    match dx_op_id {
                        Some(op @ (57 | 217)) => {
                            if let (Some(vid), Some(r)) =
                                (inst.val_id, dxil.resource_for_handle(func, *op, args))
                            {
                                let class = match r.resource_class.as_str() {
                                    "SRV" => 0,
                                    "UAV" => 1,
                                    "CBV" => 2,
                                    _ => 3,
                                };
                                let index_arg = if *op == 57 { 3 } else { 2 };
                                if let Some(slot) = dx_const_int(func, args.get(index_arg).copied())
                                    .and_then(|n| u32::try_from(n).ok())
                                {
                                    if slot >= r.lower_bound && slot - r.lower_bound < r.range_size
                                    {
                                        vals.insert(
                                            vid,
                                            DxSymVal::Handle {
                                                class,
                                                kind: r.resource_kind(),
                                                space: r.space,
                                                slot,
                                            },
                                        );
                                    }
                                }
                            }
                        }
                        Some(216) => {
                            if let (Some(vid), Some(handle @ DxSymVal::Handle { kind, .. })) =
                                (inst.val_id, args.get(1).and_then(|a| vals.get(a)).cloned())
                            {
                                if func.annotation_kind(args) == Some(kind) {
                                    vals.insert(vid, handle);
                                }
                            }
                        }
                        Some(4) => {
                            // loadInput(4, sig_id, row, col, gs_vertex)
                            if let Some(vid) = inst.val_id {
                                let sid =
                                    dx_const_int(func, args.get(1).copied()).unwrap_or(0) as u32;
                                let row =
                                    dx_const_int(func, args.get(2).copied()).unwrap_or(0) as u32;
                                let col =
                                    dx_const_int(func, args.get(3).copied()).unwrap_or(0) as u32;
                                let name = format!("in_sig{sid}_r{row}_c{col}");
                                let n = dag.declare_const(name.clone(), res_sort);
                                in_sig_inputs.insert(name);
                                vals.insert(vid, DxSymVal::Scalar(n));
                            }
                        }
                        Some(5) => {
                            // storeOutput(5, sig_id, row, col, val)
                            let sid = dx_const_int(func, args.get(1).copied()).unwrap_or(0) as u32;
                            let row = dx_const_int(func, args.get(2).copied()).unwrap_or(0) as u32;
                            let col = dx_const_int(func, args.get(3).copied()).unwrap_or(0) as u32;
                            let v = args
                                .get(4)
                                .map(|&a| {
                                    get_dx_val(dxil, func, a, &vals, dag, min_precision_as_fp16)
                                })
                                .unwrap_or(DxSymVal::Undef);
                            if let Some(node) = v.scalar() {
                                let sort = dag.sort_of(node).unwrap_or(SmtSort::Fp(32));
                                let after_expr = format!(
                                    "(and {} (not {}))",
                                    dag.name(reach),
                                    dag.name(ever_discarded)
                                );
                                let after = dag.define(
                                    "dx_out_live",
                                    SmtSort::Bool,
                                    after_expr,
                                    vec![reach, ever_discarded],
                                );
                                let key = format!("output:sig{sid}_r{row}_c{col}");
                                if enable_sep_heap {
                                    let reg = HeapRegionId::RegisterSlot {
                                        space: format!("dx_ps_out_sig{sid}_r{row}"),
                                        index: col,
                                    };
                                    let range = SymByteRange::from_const_bytes(dag, col * 4, 4);
                                    let reads = args
                                        .get(4)
                                        .map(|a| val_footprints.get(&a.to_string()).to_vec())
                                        .unwrap_or_default();
                                    let eff =
                                        EffectFootprint::write_only(reg.clone(), range.clone())
                                            .with_reads(reads);
                                    sep_heap.write(dag, reg, range, node, after, eff, vec![]);
                                }
                                merge_dx_write(
                                    dag,
                                    &mut observables,
                                    DxilObservable {
                                        key,
                                        node,
                                        sort,
                                        reach,
                                        after_discard: after,
                                    },
                                );
                            }
                        }
                        Some(59) => {
                            // cbufferLoadLegacy(59, handle, reg_idx) -> 4-tuple of scalars
                            if let Some(vid) = inst.val_id {
                                let handle = args.get(1).and_then(|h| vals.get(h));
                                let reg = dx_const_int(func, args.get(2).copied())
                                    .and_then(|n| u32::try_from(n).ok());
                                let (
                                    Some(DxSymVal::Handle {
                                        class: 2,
                                        space,
                                        slot,
                                        ..
                                    }),
                                    Some(reg),
                                ) = (handle, reg)
                                else {
                                    incomplete.push(OpaqueRef {
                                        node: format!("v{vid}"),
                                        op_name: callee_name.clone(),
                                        reason: "unresolved CBV binding or dynamic register".into(),
                                    });
                                    continue;
                                };
                                let elem_sort = cbv_elem_sort(
                                    &dxil.types,
                                    inst.result_ty,
                                    min_precision_as_fp16,
                                );
                                let mut comps = Vec::with_capacity(4);
                                for c in 0..4u32 {
                                    let cname = format!("cbv_s{space}_b{slot}_r{reg}_c{c}");
                                    let n = dag.declare_const(cname.clone(), elem_sort);
                                    cbv_inputs.insert(cname);
                                    comps.push(DxSymVal::Scalar(n));
                                }
                                vals.insert(vid, DxSymVal::Tuple(comps));
                            }
                        }
                        Some(68 | 139) => {
                            // bufferLoad(68) / rawBufferLoad(139, handle, byte_offset, elem_off, ...) -> ResRet (5-tuple)
                            if let Some(vid) = inst.val_id {
                                let Some(base_byte) = raw_offset(
                                    args,
                                    func,
                                    &vals,
                                    &addr_const_offset,
                                    &mut strides,
                                    false,
                                ) else {
                                    incomplete.push(OpaqueRef {
                                        node: callee_name.clone(),
                                        op_name: "raw buffer".into(),
                                        reason: "unknown binding, address or stride".into(),
                                    });
                                    continue;
                                };
                                if enable_sep_heap
                                    && sep_heap.may_read_another_binding(&HeapRegionId::Buffer(
                                        "dx_srv0".into(),
                                    ))
                                {
                                    incomplete.push(OpaqueRef {
                                        node: callee_name.clone(),
                                        op_name: "raw buffer binding alias".into(),
                                        reason: "prior UAV store may alias SRV input".into(),
                                    });
                                    continue;
                                }
                                let handle_info =
                                    args.get(1).and_then(|h| vals.get(h)).map(|v| match v {
                                        DxSymVal::Handle {
                                            class, space, slot, ..
                                        } => (*class, *space, *slot),
                                        _ => (0, 0, 0),
                                    });
                                let elem_sort = resret_elem_sort(
                                    &dxil.types,
                                    inst.result_ty,
                                    min_precision_as_fp16,
                                );
                                let mut elems = Vec::with_capacity(5);
                                let mut read_spans = Vec::new();
                                for c in 0..4u32 {
                                    let boff = base_byte + c * 4;
                                    let word_idx = boff / 4;
                                    let lane_node = if enable_sep_heap
                                        && matches!(handle_info, Some((1, _, _)))
                                    {
                                        let (_, sp, sl) = handle_info.unwrap_or((1, 0, 0));
                                        let reg =
                                            HeapRegionId::Buffer(format!("dx_uav_s{sp}_b{sl}"));
                                        let range = SymByteRange::from_const_bytes(dag, boff, 4);
                                        read_spans.push(AccessSpan {
                                            region: reg.clone(),
                                            range: range.clone(),
                                        });
                                        sep_heap.read(
                                            dag,
                                            &reg,
                                            &range,
                                            reach,
                                            elem_sort,
                                            &format!("dx_uav_s{sp}_b{sl}"),
                                        )
                                    } else {
                                        // Canonical input word symbol shared by both modules.
                                        let wname = format!("raw_srv_w{word_idx}");
                                        let base_f32 = dag.declare_const(wname, SmtSort::Fp(32));
                                        srv_word_nodes.insert(word_idx, base_f32);
                                        match elem_sort {
                                            SmtSort::Fp(32) => base_f32,
                                            SmtSort::Fp(16) => {
                                                let expr = format!(
                                                    "((_ to_fp 5 11) RNE {})",
                                                    dag.name(base_f32)
                                                );
                                                dag.define(
                                                    "w_f16",
                                                    SmtSort::Fp(16),
                                                    expr,
                                                    vec![base_f32],
                                                )
                                            }
                                            SmtSort::Bv(32) => {
                                                let u_name = format!("raw_srv_u{word_idx}");
                                                let un = dag.declare_const_with_deps(
                                                    u_name,
                                                    SmtSort::Bv(32),
                                                    vec![base_f32],
                                                );
                                                let eq = format!(
                                                    "(= {} ((_ to_fp 8 24) {}))",
                                                    dag.name(base_f32),
                                                    dag.name(un)
                                                );
                                                dag.extra_assertions.push(eq);
                                                un
                                            }
                                            _ => base_f32,
                                        }
                                    };
                                    elems.push(DxSymVal::Scalar(lane_node));
                                }
                                if enable_sep_heap {
                                    val_footprints.record(vid.to_string(), read_spans);
                                }
                                elems.push(DxSymVal::Scalar(dag.declare_opaque(
                                    "resource_status",
                                    SmtSort::Bv(32),
                                    "dx.op resource status",
                                    "residency status unavailable",
                                    vec![],
                                )));
                                vals.insert(vid, DxSymVal::Tuple(elems));
                            }
                        }
                        Some(69 | 140) => {
                            // bufferStore(69) / rawBufferStore(140, handle, byte_offset, elem_off, v0, v1, v2, v3, mask, ...)
                            let Some(base_byte) = raw_offset(
                                args,
                                func,
                                &vals,
                                &addr_const_offset,
                                &mut strides,
                                true,
                            ) else {
                                incomplete.push(OpaqueRef {
                                    node: callee_name.clone(),
                                    op_name: "raw buffer".into(),
                                    reason: "unknown binding, address or stride".into(),
                                });
                                continue;
                            };
                            let (uav_sp, uav_sl) = args
                                .get(1)
                                .and_then(|h| vals.get(h))
                                .map(|v| match v {
                                    DxSymVal::Handle { space, slot, .. } => (*space, *slot),
                                    _ => (0, 0),
                                })
                                .unwrap_or((0, 0));
                            let mask = dx_const_int(func, args.get(8).copied()).unwrap_or(1) as u8;
                            let after_expr = format!(
                                "(and {} (not {}))",
                                dag.name(reach),
                                dag.name(ever_discarded)
                            );
                            let after = dag.define(
                                "dx_uav_live",
                                SmtSort::Bool,
                                after_expr,
                                vec![reach, ever_discarded],
                            );
                            for c in 0..4u32 {
                                if (mask & (1 << c)) == 0 {
                                    continue;
                                }
                                if let Some(&val_vid) = args.get(4 + c as usize) {
                                    let sv = get_dx_val(
                                        dxil,
                                        func,
                                        val_vid,
                                        &vals,
                                        dag,
                                        min_precision_as_fp16,
                                    );
                                    if let Some(node) = sv.scalar() {
                                        let sort = dag.sort_of(node).unwrap_or(SmtSort::Fp(32));
                                        let boff = base_byte + c * 4;
                                        let key = format!("uav_byte:{boff}");
                                        let node = if enable_sep_heap {
                                            let reg = HeapRegionId::Buffer(format!(
                                                "dx_uav_s{uav_sp}_b{uav_sl}"
                                            ));
                                            let range =
                                                SymByteRange::from_const_bytes(dag, boff, 4);
                                            let reads =
                                                val_footprints.get(&val_vid.to_string()).to_vec();
                                            let eff = EffectFootprint::write_only(
                                                reg.clone(),
                                                range.clone(),
                                            )
                                            .with_reads(reads);
                                            sep_heap.write(
                                                dag,
                                                reg.clone(),
                                                range.clone(),
                                                node,
                                                after,
                                                eff,
                                                vec![],
                                            );
                                            sep_heap.read(
                                                dag,
                                                &reg,
                                                &range,
                                                after,
                                                sort,
                                                &format!("dx_uav_s{uav_sp}_b{uav_sl}"),
                                            )
                                        } else {
                                            node
                                        };
                                        let ob = DxilObservable {
                                            key: key.clone(),
                                            node,
                                            sort,
                                            reach,
                                            after_discard: after,
                                        };
                                        merge_dx_write(dag, &mut observables, ob);
                                        raw_uav_writes.insert(boff, observables[&key].clone());
                                    }
                                }
                            }
                        }
                        Some(82) => {
                            // discard(82, cond)
                            let c = args
                                .get(1)
                                .map(|&a| {
                                    get_dx_val(dxil, func, a, &vals, dag, min_precision_as_fp16)
                                })
                                .and_then(|v| v.scalar())
                                .unwrap_or_else(|| dag.lit_bool(true));
                            let trig_expr = format!("(and {} {})", dag.name(reach), dag.name(c));
                            let trig =
                                dag.define("dx_disc", SmtSort::Bool, trig_expr, vec![reach, c]);
                            let ever_expr =
                                format!("(or {} {})", dag.name(ever_discarded), dag.name(trig));
                            ever_discarded = dag.define(
                                "dx_ever_disc",
                                SmtSort::Bool,
                                ever_expr,
                                vec![ever_discarded, trig],
                            );
                        }
                        Some(op @ 93..=96) => {
                            // threadId / groupId / threadIdInGroup / flattenedThreadIdInGroup -> linear tid_0
                            if let Some(vid) = inst.val_id {
                                let comp = dx_const_int(func, args.get(1).copied()).unwrap_or(0);
                                let tname = format!("dx_tid_{op}_{comp}");
                                let n = dag.declare_const(tname, SmtSort::Bv(32));
                                if *dx_op_id == Some(93) && comp == 0 {
                                    addr_const_offset.insert(
                                        vid,
                                        Address {
                                            stride: 1,
                                            offset: 0,
                                        },
                                    );
                                }
                                vals.insert(vid, DxSymVal::Scalar(n));
                            }
                        }
                        Some(op_id) => {
                            if inst.val_id.is_none() {
                                incomplete.push(OpaqueRef {
                                    node: format!("bb{bb_idx}"),
                                    op_name: callee_name.clone(),
                                    reason: "unmodeled side effects".into(),
                                });
                            }
                            if let Some(vid) = inst.val_id {
                                let res = eval_dx_math_intrinsic(
                                    *op_id,
                                    callee_name,
                                    res_sort,
                                    args,
                                    dxil,
                                    func,
                                    &vals,
                                    dag,
                                    side,
                                    min_precision_as_fp16,
                                    &mut opaque_ops,
                                );
                                vals.insert(vid, res);
                            }
                        }
                        None => {
                            if inst.val_id.is_none() {
                                incomplete.push(OpaqueRef {
                                    node: format!("bb{bb_idx}"),
                                    op_name: callee_name.clone(),
                                    reason: "unmodeled call effects".into(),
                                });
                            }
                            if let Some(vid) = inst.val_id {
                                let op_node = dag.declare_opaque(
                                    "dx_opaque",
                                    res_sort,
                                    callee_name.clone(),
                                    "unmodeled_call",
                                    vec![],
                                );
                                opaque_ops.push(OpaqueRef {
                                    node: dag.name(op_node).to_owned(),
                                    op_name: callee_name.clone(),
                                    reason: "unmodeled_call".into(),
                                });
                                vals.insert(vid, DxSymVal::Scalar(op_node));
                            }
                        }
                    }
                }
                DxilOp::Br { target_bb } => {
                    let expr = format!(
                        "(and {} (not {}))",
                        dag.name(reach),
                        dag.name(ever_discarded)
                    );
                    let alive =
                        dag.define("dx_alive", SmtSort::Bool, expr, vec![reach, ever_discarded]);
                    edge_reach.insert((bb_idx, *target_bb), alive);
                }
                DxilOp::CondBr {
                    cond,
                    true_bb,
                    false_bb,
                } => {
                    let c = get_dx_val(dxil, func, *cond, &vals, dag, min_precision_as_fp16);
                    let cn = c.scalar().unwrap_or_else(|| dag.lit_bool(true));
                    let alive_expr = format!(
                        "(and {} (not {}))",
                        dag.name(reach),
                        dag.name(ever_discarded)
                    );
                    let alive = dag.define(
                        "dx_alive",
                        SmtSort::Bool,
                        alive_expr,
                        vec![reach, ever_discarded],
                    );
                    let tr_expr = format!("(and {} {})", dag.name(alive), dag.name(cn));
                    let tr = dag.define("dx_bt", SmtSort::Bool, tr_expr, vec![alive, cn]);
                    let fr_expr = format!("(and {} (not {}))", dag.name(alive), dag.name(cn));
                    let fr = dag.define("dx_bf", SmtSort::Bool, fr_expr, vec![alive, cn]);
                    edge_reach.insert((bb_idx, *true_bb), tr);
                    edge_reach.insert((bb_idx, *false_bb), fr);
                }
                DxilOp::Switch {
                    cond,
                    default_bb,
                    cases,
                } => {
                    let c = get_dx_val(dxil, func, *cond, &vals, dag, min_precision_as_fp16);
                    let cn = c.scalar().unwrap_or_else(|| dag.lit_bv(0, 32));
                    let w = match dag.sort_of(cn) {
                        Some(SmtSort::Bv(w)) => w,
                        _ => 32,
                    };
                    let alive_expr = format!(
                        "(and {} (not {}))",
                        dag.name(reach),
                        dag.name(ever_discarded)
                    );
                    let alive = dag.define(
                        "dx_alive",
                        SmtSort::Bool,
                        alive_expr,
                        vec![reach, ever_discarded],
                    );
                    let mut nots = Vec::new();
                    let mut not_deps = vec![alive, cn];
                    for &(cv, tgt) in cases {
                        let lit = dag.lit_bv(cv as u64, w);
                        let eq_expr = format!("(= {} {})", dag.name(cn), dag.name(lit));
                        let eq = dag.define("dx_sweq", SmtSort::Bool, eq_expr, vec![cn, lit]);
                        let cr_expr = format!("(and {} {})", dag.name(alive), dag.name(eq));
                        let cr = dag.define("dx_swr", SmtSort::Bool, cr_expr, vec![alive, eq]);
                        nots.push(format!("(not {})", dag.name(eq)));
                        not_deps.push(eq);
                        edge_reach.insert((bb_idx, tgt), cr);
                    }
                    let def_r = if nots.is_empty() {
                        alive
                    } else {
                        let expr = format!("(and {} {})", dag.name(alive), nots.join(" "));
                        dag.define("dx_swdef", SmtSort::Bool, expr, not_deps)
                    };
                    edge_reach.insert((bb_idx, *default_bb), def_r);
                }
                _ => {}
            }
        }
    }

    for ob in observables.values_mut().chain(raw_uav_writes.values_mut()) {
        let expr = format!(
            "(and {} (not {}))",
            dag.name(ob.after_discard),
            dag.name(ever_discarded)
        );
        ob.after_discard = dag.define(
            "dx_final_write",
            SmtSort::Bool,
            expr,
            vec![ob.after_discard, ever_discarded],
        );
    }
    let sep_heap_stats = if enable_sep_heap {
        sep_heap.stats.clone()
    } else {
        SepHeapReceiptStats::disabled()
    };
    Ok(DxilExecResult {
        observables,
        raw_uav_writes,
        cbv_inputs,
        in_sig_inputs,
        srv_word_nodes,
        opaque_ops,
        ever_discarded,
        incomplete,
        strides,
        sep_heap_stats,
        sep_heap: enable_sep_heap.then_some(sep_heap),
    })
}

fn merge_dx_write(
    dag: &mut SmtDag,
    outputs: &mut BTreeMap<String, DxilObservable>,
    mut value: DxilObservable,
) {
    if let Some(previous) = outputs.get(&value.key) {
        let active = value.after_discard;
        let ite_expr = format!(
            "(ite {} {} {})",
            dag.name(active),
            dag.name(value.node),
            dag.name(previous.node)
        );
        value.node = dag.define(
            "dx_last_write",
            value.sort,
            ite_expr,
            vec![active, value.node, previous.node],
        );
        let or_expr = format!(
            "(or {} {})",
            dag.name(active),
            dag.name(previous.after_discard)
        );
        value.after_discard = dag.define(
            "dx_written",
            SmtSort::Bool,
            or_expr,
            vec![active, previous.after_discard],
        );
    }
    outputs.insert(value.key.clone(), value);
}
fn remapped_rhs<'a>(
    lhs: &DxilModule,
    rhs: &'a DxilModule,
    spaces: &BTreeMap<u32, u32>,
) -> Result<Cow<'a, DxilModule>, PassError> {
    if spaces.is_empty() {
        return Ok(Cow::Borrowed(rhs));
    }
    for &to in spaces.values() {
        if lhs
            .resources
            .iter()
            .any(|r| r.resource_class == "CBV" && r.space == to)
        {
            return Err(PassError::Config(format!(
                "CBV target space {to} is occupied on the reference side"
            )));
        }
    }
    rhs.with_cbv_spaces(spaces)
        .map(Cow::Owned)
        .map_err(|e| PassError::Config(e.to_string()))
}

/// Compare the observable fields of two RawBuffer lighting shaders.
pub fn run_dxil_cs_equivalence(
    old_mod: &DxilModule,
    new_mod: &DxilModule,
    contract: &DomainContract,
    opts: &DxilEquivOptions,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, bool, Option<bool>), PassError> {
    let (obs, vc, vs, _stats) =
        run_dxil_cs_equivalence_with_stats(old_mod, new_mod, contract, opts, dispatcher)?;
    Ok((obs, vc, vs))
}

/// Evaluate DXIL RawBuffer `cs_6_0` equivalence returning separation heap stats.
pub fn run_dxil_cs_equivalence_with_stats(
    old_mod: &DxilModule,
    new_mod: &DxilModule,
    contract: &DomainContract,
    opts: &DxilEquivOptions,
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
    let mut dag = SmtDag::new();
    let enable_sep = opts.engine_flags.enable_sep_heap;
    let ex_old = execute_dxil_symbolic_with_flags(
        old_mod,
        &mut dag,
        "old",
        opts.min_precision_as_fp16,
        enable_sep,
    )?;
    let rhs = if let Some(bind) = &opts.cbv_bindings {
        remapped_rhs(old_mod, new_mod, &bind.remap_rhs_cbv_spaces)?
    } else {
        Cow::Borrowed(new_mod)
    };
    let ex_new = execute_dxil_symbolic_with_flags(
        &rhs,
        &mut dag,
        "new",
        opts.min_precision_as_fp16,
        enable_sep,
    )?;
    let mut sep_stats = if enable_sep {
        let mut st = SepHeapReceiptStats::enabled_empty();
        st.merge_from(&ex_old.sep_heap_stats);
        st.merge_from(&ex_new.sep_heap_stats);
        st
    } else {
        SepHeapReceiptStats::disabled()
    };

    if let Some(ob) = coverage_failure(&opts.unit_id, &ex_old, &ex_new) {
        return Ok((vec![ob], false, None, sep_stats));
    }
    // Detect ABI v1 (64B out = 16 words) vs ABI v2 (80B out = 20 words)
    let is_v2 = ex_old.raw_uav_writes.keys().any(|&b| b >= 64)
        || ex_new.raw_uav_writes.keys().any(|&b| b >= 64);

    // Map contract symbols (e.g. N.x -> raw_srv_w0, Roughness -> raw_srv_w3, Checker -> raw_srv_u38)
    let (mut sym_decls, sym_map) = build_raw_abi_symbol_map(contract, &mut dag);
    let mut contract_premises = Vec::new();
    for clause in contract.active_contracts(&opts.unit_id) {
        if let Some(raw) = &clause.smt2_expr {
            contract_premises.push(raw.clone());
        }
        if !clause.expression.trim().is_empty() {
            let ast = parse_contract_expr(&clause.expression)?;
            contract_premises.push(contract.compile_clause(&ast, &sym_map)?);
        }
    }
    let host_verified = contract.all_host_verified(&opts.unit_id);

    // 1. Mandatory Joint SAT + canonical_witness vacuity check (Typestate!)
    let mut vac_asserts = contract_premises.clone();
    vac_asserts.extend(contract.witness_pins(&sym_map)?);
    let vac_query = SmtQuerySpec::new(
        format!("dxil_cs_vacuity_{}", opts.unit_id),
        "pass4",
        "pass4.dxil.vacuity",
        &opts.unit_id,
        sym_decls.clone(),
        vac_asserts,
    );
    let vac = match UncheckedObligation::new("pass4", "pass4.dxil.vacuity", &opts.unit_id)
        .audit_empty_opaque([])
        .verify_vacuity(
            &VacuityCheckInput {
                unit_id: opts.unit_id.clone(),
                variant_id: opts.unit_id.clone(),
                contract: Some(contract.clone()),
                premise_sat_query: vac_query,
                host_verified,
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

    // Output field specification for ABI v1 vs ABI v2
    let fields: Vec<(&str, Vec<u32>, bool)> = if is_v2 {
        vec![
            ("DirectDiffuse", vec![0, 4, 8], false),
            ("NoL_Clamped", vec![12], false),
            ("DirectSpecular", vec![16, 20, 24], false),
            ("NoV_Clamped", vec![28], false),
            ("Transmission", vec![32, 36, 40], false),
            ("EnergyPreservation", vec![44], false),
            ("TotalDirect", vec![48, 52, 56], false),
            ("EffectiveRoughness", vec![60], false),
            ("AuxDiag", vec![64, 68, 72], false),
            ("AbiVersion", vec![76], true),
        ]
    } else {
        vec![
            ("DirectDiffuse", vec![0, 4, 8], false),
            ("NoL_Clamped", vec![12], false),
            ("DirectSpecular", vec![16, 20, 24], false),
            ("NoV_Clamped", vec![28], false),
            ("TotalDirect", vec![32, 36, 40], false),
            ("EnergyPreservation", vec![44], false),
            ("F0_Evaluated", vec![48, 52, 56], false),
            ("AbiVersion", vec![60], true),
        ]
    };

    // Probe candidate physical inputs against the selected ABI contract.
    // used ONLY if the full bit-blasted nonlinear query times out.
    let physical_witnesses = build_physical_witnesses(contract, is_v2);

    // Parallel rayon solving over all output fields!
    let deadline = sv_smt::current_job_deadline();
    let results: Result<Vec<ObligationReceipt>, PassError> = fields
        .par_iter()
        .map(|(fname, byte_offs, is_u32_field)| {
            let _guard = sv_smt::enter_absolute_job_deadline(deadline);
            let check_id = format!("pass4.dxil.cs.{fname}");
            let mut roots = Vec::new();
            let mut pairs = Vec::new();
            for &boff in byte_offs {
                let (Some(o), Some(n)) = (
                    ex_old.raw_uav_writes.get(&boff),
                    ex_new.raw_uav_writes.get(&boff),
                ) else {
                    return Ok(ObligationEvidence {
                        pass_id: "pass4".to_string(),
                        check_id,
                        solver: "dxil_symexec".to_string(),
                        solver_version: env!("CARGO_PKG_VERSION").to_string(),
                        execution_mode: "static_check".to_string(),
                        logic: "N/A".to_string(),
                        query_sha256: None,
                        elapsed_ms: 0,
                        counterexample: None,
                        provenance: vec![],
                        detail: Some(format!("missing UAV output word at byte {boff}")),
                    }.unknown());
                };
                roots.push(o.node);
                roots.push(n.node);
                roots.push(o.after_discard);
                roots.push(n.after_discard);
                pairs.push((o, n));
            }

            let sliced = dag.collect_slice(&roots);

            // Fail-closed Opaque gate (catches UE PreintegratedSkin dx.op.sampleLevel LUT -> UNKNOWN!)
            let clean = match UncheckedObligation::new("pass4", &check_id, &opts.unit_id)
                .audit_opaque(&sliced.opaque_refs)
            {
                Ok(c) => c,
                Err(fail) => return Ok(fail.into_receipt(vec![])),
            };

            let env = instantiate_math_envelopes(&dag, &sliced.math_sites);

            let mut decls = sliced.declarations;
            merge_decls_local(&mut decls, &sym_decls);
            let mut base_asserts = sliced.assertions;
            base_asserts.extend(filter_relevant_extra_asserts(&dag.extra_assertions, &decls));
            base_asserts.extend(contract_premises.clone());
            let operand_assertions = base_asserts.clone();
            base_asserts.extend(env.assertions.clone());

            let mut lane_viols = Vec::new();
            for (o, n) in &pairs {
                let (oname, nname) = (dag.name(o.node), dag.name(n.node));
                let v = if *is_u32_field {
                    format!("(distinct {oname} {nname})")
                } else {
                    let on = match o.sort {
                        SmtSort::Bv(32) => format!("((_ to_fp 8 24) {oname})"),
                        _ => oname.to_owned(),
                    };
                    let nn = match n.sort {
                        SmtSort::Bv(32) => format!("((_ to_fp 8 24) {nname})"),
                        _ => nname.to_owned(),
                    };
                    let w = match o.sort {
                        SmtSort::Fp(w) => w,
                        _ => 32,
                    };
                    build_fp_violation_smt2(&on, &nn, w, &opts.comparison)
                };
                lane_viols.push(format!(
                    "(or (not {}) (not {}) {v})",
                    dag.name(o.after_discard),
                    dag.name(n.after_discard)
                ));
            }
            let viol_expr = if let [only] = lane_viols.as_mut_slice() {
                std::mem::take(only)
            } else {
                format!("(or {})", lane_viols.join(" "))
            };

            let mut main_asserts = base_asserts.clone();
            main_asserts.push(viol_expr.clone());

            let query = SmtQuerySpec::new(
                format!("dxil_cs_{}_{fname}", opts.unit_id),
                "pass4",
                &check_id,
                &opts.unit_id,
                decls.clone(),
                main_asserts,
            );

            match clean
                .inherit_verified_vacuity(&vac, env.has_approx_envelope)?
                .verify_with_solver(&query, dispatcher)
            {
                Ok(verified) => Ok(verified
                    .bind_provenance(
                        vec![],
                        Some(format!("DXIL cs_6_0 field '{fname}' verified equivalent")),
                    )
                    .finalize()
                    .into_receipt()),
                Err(Ok(
                    NonProvenOutcome::Timeout { outcome, .. }
                    | NonProvenOutcome::Unknown { outcome, .. },
                )) => {
                    // Pin one physical input at a time without relaxing the contract.
                    // Try the contract's canonical input and axial probes before oblique inputs.
                    // Keep original indices in exported IDs across scheduling and export modes.
                    for (wi, w_asserts) in physical_witnesses.iter().enumerate().rev() {
                        let mut p_asserts = base_asserts.clone();
                        p_asserts.extend(w_asserts.clone());
                        p_asserts.push(viol_expr.clone());
                        let p_query = SmtQuerySpec::new(
                            format!("dxil_cs_{}_{fname}_physical_{wi}", opts.unit_id),
                            "pass4",
                            &check_id,
                            &opts.unit_id,
                            decls.clone(),
                            p_asserts,
                        );
                        let operands = env.has_approx_envelope.then(|| {
                            let mut assertions = operand_assertions.clone();
                            assertions.extend_from_slice(w_asserts);
                            SmtQuerySpec::new(format!("{}_operands", p_query.query_id), "pass4",
                                &check_id, &opts.unit_id, decls.clone(), assertions)
                        });
                        let first = operands.as_ref().unwrap_or(&p_query);
                        if let Ok(p_out) = dispatcher.solve_with_timeout(first, 4_000) {
                            if p_out.status == SolverStatus::Sat {
                                if let Some(operands) = &operands {
                                    let witness = confirm_math_witness(dispatcher, &p_query, &p_out, &sliced.math_sites, vec![], Some(operands))?;
                                    if witness.verdict() == Verdict::Violation { return Ok(witness); }
                                    continue;
                                }
                                let mut extra = BTreeMap::new();
                                extra.insert("field".into(), json!(fname));
                                extra.insert("certified_physical_witness".into(), json!(true));
                                extra.insert("witness_probe_index".into(), json!(wi));
                                let cx = merge_counterexample_fields(&p_out, extra);
                                return Ok(ObligationEvidence {
                                    pass_id: "pass4".to_string(),
                                    check_id,
                                    solver: p_out.solver.as_str().to_string(),
                                    solver_version: p_out.solver_version,
                                    execution_mode: p_out.execution_mode,
                                    logic: p_out.logic,
                                    query_sha256: Some(p_out.query_sha256),
                                    elapsed_ms: p_out.elapsed_ms,
                                    counterexample: Some(cx),
                                    provenance: vec![],
                                    detail: Some(format!(
                                        "DXIL cs_6_0 field '{fname}' VIOLATION certified via pinned physical witness"
                                    )),
                                }.violation());
                            }
                        }
                    }
                    let evidence = ObligationEvidence {
                        pass_id: "pass4".to_string(),
                        check_id,
                        solver: outcome.solver.as_str().to_string(),
                        solver_version: outcome.solver_version,
                        execution_mode: outcome.execution_mode,
                        logic: outcome.logic,
                        query_sha256: Some(outcome.query_sha256),
                        elapsed_ms: outcome.elapsed_ms,
                        counterexample: None,
                        provenance: vec![],
                        detail: Some(format!("field '{fname}' unresolved after physical witness probe")),
                    };
                    Ok(if outcome.status == SolverStatus::Timeout { evidence.timeout() } else { evidence.unknown() })
                }
                Err(Ok(non_proven)) => {
                    let mut extra = BTreeMap::new();
                    if env.has_approx_envelope && matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                        return Ok(confirm_math_witness(dispatcher, &query, non_proven.outcome(), &sliced.math_sites, vec![], None)?);
                    }
                    extra.insert("field".into(), json!(fname));
                    let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                        Some(merge_counterexample_fields(non_proven.outcome(), extra))
                    } else {
                        None
                    };
                    Ok(non_proven.into_receipt(
                        cx,
                        vec![],
                        Some(format!("DXIL cs_6_0 field '{fname}' divergence")),
                    ))
                }
                Err(Err(e)) => Err(PassError::Smt(e)),
            }
        })
        .collect();

    let _ = &mut sym_decls;
    let _ = &mut sep_stats;
    Ok((results?, true, Some(true), sep_stats))
}

/// Parse and check a single-shader output assertion under a domain contract.
pub fn run_dxil_output_assertion(
    dxil: &DxilModule,
    expression: &str,
    contract: &DomainContract,
    unit_id: &str,
    min_precision_as_fp16: bool,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, bool, Option<bool>), PassError> {
    let (obs, vc, vs, _stats) = run_dxil_output_assertion_with_flags(
        dxil,
        &expression.parse()?,
        contract,
        unit_id,
        min_precision_as_fp16,
        dispatcher,
        EngineFeatureFlags::default(),
    )?;
    Ok((obs, vc, vs))
}

pub fn run_dxil_output_assertion_with_flags(
    dxil: &DxilModule,
    assertion: &DxilOutputAssertion,
    contract: &DomainContract,
    unit_id: &str,
    min_precision_as_fp16: bool,
    dispatcher: &SolverDispatcher,
    flags: EngineFeatureFlags,
) -> Result<
    (
        Vec<ObligationReceipt>,
        bool,
        Option<bool>,
        SepHeapReceiptStats,
    ),
    PassError,
> {
    let mut dag = SmtDag::new();
    let ex = execute_dxil_symbolic_with_flags(
        dxil,
        &mut dag,
        "single",
        min_precision_as_fp16,
        flags.enable_sep_heap,
    )?;
    let sep_stats = ex.sep_heap_stats.clone();

    if let Some(ob) = coverage_failure(unit_id, &ex, &ex) {
        return Ok((vec![ob], false, None, sep_stats));
    }
    let mut roots = Vec::new();
    let mut violations = Vec::new();
    for word in assertion.words() {
        let ob = ex.raw_uav_writes.get(&(word * 4)).ok_or_else(|| {
            PassError::Config(format!(
                "no UAV store for word {word} in {}",
                assertion.expression()
            ))
        })?;
        roots.extend([ob.node, ob.after_discard]);
        violations.push(assertion.violation(&dag, ob)?);
    }

    let (sym_decls, sym_map) = build_raw_abi_symbol_map(contract, &mut dag);
    let mut contract_premises = Vec::new();
    for clause in contract.active_contracts(unit_id) {
        if let Some(raw) = &clause.smt2_expr {
            contract_premises.push(raw.clone());
        }
        if !clause.expression.trim().is_empty() {
            let ast = parse_contract_expr(&clause.expression)?;
            contract_premises.push(contract.compile_clause(&ast, &sym_map)?);
        }
    }
    let host_verified = contract.all_host_verified(unit_id);

    let mut vac_asserts = contract_premises.clone();
    vac_asserts.extend(contract.witness_pins(&sym_map)?);
    let vac_q = SmtQuerySpec::new(
        format!("dxil_output_vacuity_{unit_id}"),
        "pass4",
        "pass4.dxil.output.vacuity",
        unit_id,
        sym_decls.clone(),
        vac_asserts,
    );
    let vac = match UncheckedObligation::new("pass4", "pass4.dxil.output.vacuity", unit_id)
        .audit_empty_opaque([])
        .verify_vacuity(
            &VacuityCheckInput {
                unit_id: unit_id.to_string(),
                variant_id: unit_id.to_string(),
                contract: Some(contract.clone()),
                premise_sat_query: vac_q,
                host_verified,
                has_conditional_assumptions: false,
            },
            dispatcher,
        ) {
        Ok(v) => v,
        Err(Ok(fail)) => {
            let sat = match fail {
                VacuityFailure::Unresolved { .. } => None,
                _ => Some(false),
            };
            return Ok((vec![fail.into_receipt(vec![])], true, sat, sep_stats));
        }
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    let check_id = assertion.check_id();
    let sliced = dag.collect_slice(&roots);
    let clean = match UncheckedObligation::new("pass4", check_id, unit_id)
        .audit_opaque(&sliced.opaque_refs)
    {
        Ok(c) => c,
        Err(fail) => return Ok((vec![fail.into_receipt(vec![])], true, Some(true), sep_stats)),
    };
    let env = instantiate_math_envelopes(&dag, &sliced.math_sites);
    let mut decls = sliced.declarations;
    merge_decls_local(&mut decls, &sym_decls);
    let mut asserts = sliced.assertions;
    asserts.extend(filter_relevant_extra_asserts(&dag.extra_assertions, &decls));
    asserts.extend(contract_premises);
    asserts.extend(env.assertions);
    asserts.push(if let [only] = violations.as_mut_slice() {
        std::mem::take(only)
    } else {
        format!("(or {})", violations.join(" "))
    });

    let query = SmtQuerySpec::new(
        format!("dxil_output_{unit_id}"),
        "pass4",
        check_id,
        unit_id,
        decls,
        asserts,
    );
    let detail = Some(assertion.expression().to_owned());
    let ob = match clean
        .inherit_verified_vacuity(&vac, env.has_approx_envelope)?
        .verify_with_solver(&query, dispatcher)
    {
        Ok(verified) => verified
            .bind_provenance(vec![], detail)
            .finalize()
            .into_receipt(),
        Err(Ok(result @ NonProvenOutcome::Violation { .. })) if env.has_approx_envelope => {
            confirm_math_witness(
                dispatcher,
                &query,
                result.outcome(),
                &sliced.math_sites,
                vec![],
                None,
            )?
        }
        Err(Ok(result @ NonProvenOutcome::Violation { .. })) => {
            result.into_receipt(None, vec![], detail)
        }
        Err(Ok(result)) => result.into_receipt(None, vec![], None),
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };
    Ok((vec![ob], true, Some(true), sep_stats))
}

/// Compare the sixteen lanes of two four-target pixel shaders.
pub fn run_dxil_ps_mrt_equivalence(
    old_mod_raw: &DxilModule,
    new_mod_raw: &DxilModule,
    contract: Option<&DomainContract>,
    opts: &DxilEquivOptions,
    dispatcher: &SolverDispatcher,
) -> Result<(Vec<ObligationReceipt>, bool, Option<bool>), PassError> {
    let (obs, vc, vs, _stats) = run_dxil_ps_mrt_equivalence_with_stats(
        old_mod_raw,
        new_mod_raw,
        contract,
        opts,
        dispatcher,
    )?;
    Ok((obs, vc, vs))
}

pub fn run_dxil_ps_mrt_equivalence_with_stats(
    old_mod_raw: &DxilModule,
    new_mod_raw: &DxilModule,
    contract: Option<&DomainContract>,
    opts: &DxilEquivOptions,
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
    let bindings = opts.cbv_bindings.as_ref();
    let canon_in = bindings.is_some_and(|b| b.canonicalize_ps_inputs);
    let mut spaces = bindings
        .map(|b| b.remap_rhs_cbv_spaces.clone())
        .unwrap_or_default();
    // Preserve the implicit separation of the two space-zero fixtures.
    if bindings.is_some() && opts.cbv_mode != CbvBindingMode::Raw && spaces.is_empty() {
        if new_mod_raw
            .resources
            .iter()
            .any(|r| r.resource_class == "CBV" && r.space != 0)
        {
            return Err(PassError::Config(
                "specify RHS CBV mappings for nonzero spaces".into(),
            ));
        }
        spaces.insert(0, 1);
    }
    let rhs_cbv0_space = spaces.get(&0).copied().unwrap_or(0);
    let mut new_mod = remapped_rhs(old_mod_raw, new_mod_raw, &spaces)?;
    let mut old_mod = Cow::Borrowed(old_mod_raw);
    if canon_in {
        let cmap = canonical_ps_input_map();
        old_mod = Cow::Owned(old_mod.canonicalize_ps_view(&cmap));
        new_mod = Cow::Owned(new_mod.canonicalize_ps_view(&cmap));
    }

    let mut dag = SmtDag::new();
    let enable_sep = opts.engine_flags.enable_sep_heap;
    let ex_old = execute_dxil_symbolic_with_flags(
        &old_mod,
        &mut dag,
        "old",
        opts.min_precision_as_fp16,
        enable_sep,
    )?;
    let ex_new = execute_dxil_symbolic_with_flags(
        &new_mod,
        &mut dag,
        "new",
        opts.min_precision_as_fp16,
        enable_sep,
    )?;
    let mut sep_stats = if enable_sep {
        let mut st = SepHeapReceiptStats::enabled_empty();
        st.merge_from(&ex_old.sep_heap_stats);
        st.merge_from(&ex_new.sep_heap_stats);
        st
    } else {
        SepHeapReceiptStats::disabled()
    };

    if let Some(ob) = coverage_failure(&opts.unit_id, &ex_old, &ex_new) {
        return Ok((vec![ob], false, None, sep_stats));
    }
    // Build interpolant physical domain premises.
    let mut prem_decls = Vec::new();
    let mut premises = Vec::new();
    let mut prem_roots = Vec::new();

    let mut all_in_sigs: BTreeSet<String> = ex_old.in_sig_inputs.clone();
    all_in_sigs.extend(ex_new.in_sig_inputs.iter().cloned());

    let mut n_comps: BTreeMap<u32, String> = BTreeMap::new();
    let mut t_comps: BTreeMap<u32, String> = BTreeMap::new();

    for name in &all_in_sigs {
        let parts: Vec<&str> = name.split('_').collect();
        if parts.len() == 4 && parts[1].starts_with("sig") && parts[3].starts_with('c') {
            let sid: u32 = parts[1][3..].parse().unwrap_or(99);
            let col: u32 = parts[3][1..].parse().unwrap_or(99);
            let sort = dag.sort_of_name(name).unwrap_or(SmtSort::Fp(32));
            prem_decls.push(format!("(declare-const {name} {})", sort.smt2()));
            if let Some(id) = dag.node_by_name(name) {
                prem_roots.push(id);
            }
            if sort == SmtSort::Fp(32)
                && opts
                    .cbv_bindings
                    .as_ref()
                    .is_some_and(|b| b.canonical_interpolant_domain)
            {
                match sid {
                    0 => premises.push(fp_range(name, 0.0, 4096.0)),
                    1 | 2 if canon_in => premises.push(fp_range(name, -4.0, 4.0)),
                    3 if !canon_in => {
                        // The canonical material layout places the world normal in signature 3.
                        premises.push(fp_range(name, -2.0, 2.0));
                        if col < 3 {
                            n_comps.insert(col, name.clone());
                        }
                    }
                    3 if canon_in => premises.push(fp_range(name, -100000.0, 100000.0)),
                    4 if canon_in => {
                        premises.push(fp_range(name, -2.0, 2.0));
                        if col < 3 {
                            n_comps.insert(col, name.clone());
                        }
                    }
                    5 if canon_in => {
                        if col < 3 {
                            premises.push(fp_range(name, -2.0, 2.0));
                            t_comps.insert(col, name.clone());
                        } else if col == 3 {
                            premises.push(format!(
                                "(or (= {name} {}) (= {name} {}))",
                                fp_lit(1.0, 32),
                                fp_lit(-1.0, 32)
                            ));
                        }
                    }
                    6 if canon_in => premises.push(fp_range(name, 0.0, 1.0)),
                    _ => premises.push(fp_range(name, -4.0, 4.0)),
                }
            }
        }
    }

    if n_comps.len() == 3 {
        let (nx, ny, nz) = (&n_comps[&0], &n_comps[&1], &n_comps[&2]);
        let dot_n = format!(
            "(fp.add RNE (fp.add RNE (fp.mul RNE {nx} {nx}) (fp.mul RNE {ny} {ny})) (fp.mul RNE {nz} {nz}))"
        );
        premises.push(format!(
            "(and (fp.geq {dot_n} {}) (fp.leq {dot_n} {}))",
            fp_lit(0.0625, 32),
            fp_lit(4.0, 32)
        ));
    }
    if t_comps.len() == 3 {
        let (tx, ty, tz) = (&t_comps[&0], &t_comps[&1], &t_comps[&2]);
        let dot_t = format!(
            "(fp.add RNE (fp.add RNE (fp.mul RNE {tx} {tx}) (fp.mul RNE {ty} {ty})) (fp.mul RNE {tz} {tz}))"
        );
        premises.push(format!(
            "(and (fp.geq {dot_t} {}) (fp.leq {dot_t} {}))",
            fp_lit(0.0625, 32),
            fp_lit(4.0, 32)
        ));
    }

    // Bind CBVs according to CbvBindingSpec / CbvBindingMode
    let mut all_cbvs: BTreeSet<String> = ex_old.cbv_inputs.clone();
    all_cbvs.extend(ex_new.cbv_inputs.iter().cloned());
    if let Some(bind) = &opts.cbv_bindings {
        for cname in &all_cbvs {
            let sort = dag.sort_of_name(cname).unwrap_or(SmtSort::Fp(32));
            prem_decls.push(format!("(declare-const {cname} {})", sort.smt2()));
            if let Some(id) = dag.node_by_name(cname) {
                prem_roots.push(id);
            }
            if opts.cbv_mode == CbvBindingMode::EqualInput
                || opts.cbv_mode == CbvBindingMode::SerializedDefault
            {
                if let Some((sp, row, col)) = parse_cbv_name(cname) {
                    // Both arrays refer to b0 in the original space 0.
                    // A different slot or an unrelated remapped space is unconstrained.
                    let idx = (4 * u64::from(row) + u64::from(col)) as usize;
                    for (is_bound, arr) in [
                        (
                            sp == 0 && ex_old.cbv_inputs.contains(cname),
                            &bind.lhs_cbv0_floats,
                        ),
                        (
                            sp == rhs_cbv0_space && ex_new.cbv_inputs.contains(cname),
                            &bind.rhs_cbv0_floats,
                        ),
                    ] {
                        if !is_bound {
                            continue;
                        }
                        let Some(&val) = arr.get(idx) else { continue };
                        let lit = match sort {
                            SmtSort::Fp(32) => fp_lit(f64::from(val), 32),
                            SmtSort::Bv(32) => format!("#x{:08x}", val.to_bits()),
                            _ => {
                                return Err(PassError::Config(format!(
                                    "32-bit CBV fixture cannot bind {cname} of sort {sort:?}"
                                )))
                            }
                        };
                        premises.push(format!("(= {cname} {lit})"));
                    }
                }
            }
        }
        if opts.cbv_mode == CbvBindingMode::SymbolicMapped {
            for eq in &bind.symbolic_equations {
                premises.push(eq.clone());
            }
        }
    }

    let mut witness_pins = Vec::new();
    if let Some(dc) = contract {
        let (decls, clauses, symbols) =
            crate::pass4_equiv::build_contract_premises(dc, &opts.unit_id, &dag)?;
        merge_decls_local(&mut prem_decls, &decls);
        premises.extend(clauses);
        witness_pins = dc.witness_pins(&symbols)?;
    }
    // Joint SAT vacuity check (Typestate!)
    let mut vac_asserts = premises.clone();
    vac_asserts.extend(witness_pins);
    if vac_asserts.is_empty() {
        prem_decls.push("(declare-const vac_ok Bool)".to_string());
        vac_asserts.push("vac_ok".to_string());
    }
    let vac_q = SmtQuerySpec::new(
        format!("dxil_ps_vacuity_{}", opts.unit_id),
        "pass4",
        "pass4.dxil.ps.vacuity",
        &opts.unit_id,
        prem_decls.clone(),
        vac_asserts,
    );
    let vac = match UncheckedObligation::new("pass4", "pass4.dxil.ps.vacuity", &opts.unit_id)
        .audit_empty_opaque([])
        .verify_vacuity(
            &VacuityCheckInput {
                unit_id: opts.unit_id.clone(),
                variant_id: opts.unit_id.clone(),
                contract: contract.cloned(),
                premise_sat_query: vac_q,
                host_verified: false, // The host has not certified the PS inputs.
                has_conditional_assumptions: false,
            },
            dispatcher,
        ) {
        Ok(v) => v,
        Err(Ok(fail)) => {
            return Ok((
                vec![fail.into_receipt(vec![])],
                true,
                Some(false),
                sep_stats,
            ))
        }
        Err(Err(e)) => return Err(PassError::Smt(e)),
    };

    // Solve all 16 MRT lanes in parallel via rayon!
    let deadline = sv_smt::current_job_deadline();
    let lane_obs: Result<Vec<ObligationReceipt>, PassError> = MRT_LANES
        .par_iter()
        .map(|&(rt, ch, label, material_field)| {
            // A four-target signature alone does not imply a material layout.
            let (field_name, description) =
                if canon_in || bindings.is_some_and(|b| b.canonical_interpolant_domain) {
                    (material_field, format!("{label} ({material_field})"))
                } else {
                    (label, label.to_owned())
                };
            let _guard = sv_smt::enter_absolute_job_deadline(deadline);
            let obs_key = format!("output:sig{rt}_r0_c{ch}");
            let check_id = format!("pass4.dxil.mrt.{label}");
            let (Some(old_ob), Some(new_ob)) = (
                ex_old.observables.get(&obs_key),
                ex_new.observables.get(&obs_key),
            ) else {
                return Ok(ObligationEvidence {
                    pass_id: "pass4".to_string(),
                    check_id,
                    solver: "dxil_symexec".to_string(),
                    solver_version: env!("CARGO_PKG_VERSION").to_string(),
                    execution_mode: "static_check".to_string(),
                    logic: "N/A".to_string(),
                    query_sha256: None,
                    elapsed_ms: 0,
                    counterexample: None,
                    provenance: vec![],
                    detail: Some(format!("missing {obs_key}")),
                }
                .unknown());
            };

            let mut roots = vec![
                old_ob.node,
                new_ob.node,
                old_ob.after_discard,
                new_ob.after_discard,
            ];
            roots.extend_from_slice(&prem_roots);
            let sliced = dag.collect_slice(&roots);

            let clean = match UncheckedObligation::new("pass4", &check_id, &opts.unit_id)
                .audit_opaque(&sliced.opaque_refs)
            {
                Ok(c) => c,
                Err(fail) => return Ok(fail.into_receipt(vec![])),
            };

            let env = instantiate_math_envelopes(&dag, &sliced.math_sites);
            let mut decls = sliced.declarations;
            merge_decls_local(&mut decls, &prem_decls);
            let mut asserts = sliced.assertions;
            asserts.extend(filter_relevant_extra_asserts(&dag.extra_assertions, &decls));
            asserts.extend(premises.clone());
            asserts.extend(env.assertions.clone());

            let viol = build_fp_violation_smt2(
                dag.name(old_ob.node),
                dag.name(new_ob.node),
                32,
                &opts.comparison,
            );
            asserts.push(format!(
                "(or (distinct {0} {1}) (and {0} {1} {viol}))",
                dag.name(old_ob.after_discard),
                dag.name(new_ob.after_discard)
            ));

            let q = SmtQuerySpec::new(
                format!("dxil_ps_{}_{label}", opts.unit_id),
                "pass4",
                &check_id,
                &opts.unit_id,
                decls,
                asserts,
            );

            match clean
                .inherit_verified_vacuity(&vac, env.has_approx_envelope)?
                .verify_with_solver(&q, dispatcher)
            {
                Ok(verified) => Ok(verified
                    .bind_provenance(vec![], Some(format!("{description} verified equivalent")))
                    .finalize()
                    .into_receipt()),
                Err(Ok(non_proven)) => {
                    if env.has_approx_envelope
                        && matches!(non_proven, NonProvenOutcome::Violation { .. })
                    {
                        return Ok(confirm_math_witness(
                            dispatcher,
                            &q,
                            non_proven.outcome(),
                            &sliced.math_sites,
                            vec![],
                            None,
                        )?);
                    }

                    let mut extra = BTreeMap::new();
                    extra.insert("mrt_lane".into(), json!(label));
                    extra.insert("field".into(), json!(field_name));
                    if let Some(ov) = non_proven.outcome().model.get(dag.name(old_ob.node)) {
                        extra.insert("old_val".into(), ov.to_json_value());
                        if let Some(f) = ov.as_f32() {
                            extra
                                .insert("old_bits".into(), json!(format!("0x{:08x}", f.to_bits())));
                        }
                    }
                    if let Some(nv) = non_proven.outcome().model.get(dag.name(new_ob.node)) {
                        extra.insert("new_val".into(), nv.to_json_value());
                        if let Some(f) = nv.as_f32() {
                            extra
                                .insert("new_bits".into(), json!(format!("0x{:08x}", f.to_bits())));
                        }
                    }
                    let cx = if matches!(non_proven, NonProvenOutcome::Violation { .. }) {
                        Some(merge_counterexample_fields(non_proven.outcome(), extra))
                    } else {
                        None
                    };
                    Ok(non_proven.into_receipt(
                        cx,
                        vec![],
                        Some(format!("{description} divergence")),
                    ))
                }
                Err(Err(e)) => Err(PassError::Smt(e)),
            }
        })
        .collect();

    let _ = &mut sep_stats;
    Ok((lane_obs?, true, Some(true), sep_stats))
}

// ---------------------------------------------------------------------------
// Helpers for DXIL Symbolic Execution
// ---------------------------------------------------------------------------

fn parse_cbv_name(name: &str) -> Option<(u32, u32, u32)> {
    // cbv_s{space}_b0_r{row}_c{col}
    let parts: Vec<&str> = name.split('_').collect();
    if parts.len() != 5 || parts[0] != "cbv" || parts[2] != "b0" {
        return None;
    }
    let sp = parts[1].strip_prefix('s')?.parse::<u32>().ok()?;
    let row = parts[3].strip_prefix('r')?.parse::<u32>().ok()?;
    let col = parts[4].strip_prefix('c')?.parse::<u32>().ok()?;
    Some((sp, row, col))
}

fn fp_range(node: &str, lo: f64, hi: f64) -> String {
    format!(
        "(and (fp.geq {node} {}) (fp.leq {node} {}))",
        fp_lit(lo, 32),
        fp_lit(hi, 32)
    )
}

fn filter_relevant_extra_asserts(extra: &[String], decls: &[String]) -> Vec<String> {
    let declared: BTreeSet<String> = decls.iter().filter_map(|d| extract_decl_name(d)).collect();
    extra
        .iter()
        .filter(|a| {
            a.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .filter(|tok| {
                    tok.starts_with("raw_srv_")
                        || tok.starts_with("dx_bc_")
                        || tok.starts_with("fp_bits_")
                        || tok.starts_with("sep_fp_bits_")
                })
                .all(|tok| declared.contains(tok))
        })
        .cloned()
        .collect()
}

fn build_raw_abi_symbol_map(
    contract: &DomainContract,
    dag: &mut SmtDag,
) -> (Vec<String>, BTreeMap<String, (String, bool)>) {
    let mut decls = Vec::new();
    let mut seen = BTreeSet::new();
    let mut sym_map = BTreeMap::new();
    for s in &contract.symbols {
        let is_u32 = matches!(s.ty.as_str(), "u32" | "i32" | "bv32");
        let smt_name = if let Some(bsrc) = &s.binding_source {
            if let Some(byte_str) = bsrc.strip_prefix("raw_srv_t0_byte_") {
                if let Ok(boff) = byte_str.parse::<u32>() {
                    let widx = boff / 4;
                    if is_u32 {
                        format!("raw_srv_u{widx}")
                    } else {
                        format!("raw_srv_w{widx}")
                    }
                } else {
                    sanitize_smt_ident(&s.name)
                }
            } else {
                sanitize_smt_ident(&s.name)
            }
        } else {
            sanitize_smt_ident(&s.name)
        };
        let sort = match s.ty.as_str() {
            "u32" | "i32" | "bv32" => SmtSort::Bv(32),
            "bool" => SmtSort::Bool,
            "fp16" => SmtSort::Fp(16),
            _ => SmtSort::Fp(32),
        };
        dag.declare_const(smt_name.clone(), sort);
        if seen.insert(smt_name.clone()) {
            decls.push(format!("(declare-const {smt_name} {})", sort.smt2()));
        }
        sym_map.insert(s.name.clone(), (smt_name, is_u32));
    }
    (decls, sym_map)
}

fn build_physical_witnesses(contract: &DomainContract, is_v2: bool) -> Vec<Vec<String>> {
    // Domain-valid interior physical probes. Every probe is solved together with
    // the full unrestricted contract_premises, so out-of-domain probes cleanly evaluate UNSAT.
    #[allow(clippy::too_many_arguments)]
    fn push_v1(
        v: &mut Vec<String>,
        n: [f64; 3],
        rough: f64,
        view: [f64; 3],
        metallic: f64,
        light: [f64; 3],
        spec: f64,
        base_color: [f64; 3],
        falloff: f64,
        falloff_color: [f64; 3],
        surf_shadow: f64,
    ) {
        let vals = [
            n[0],
            n[1],
            n[2],
            rough,
            view[0],
            view[1],
            view[2],
            metallic,
            light[0],
            light[1],
            light[2],
            spec,
            base_color[0],
            base_color[1],
            base_color[2],
            falloff,
            falloff_color[0],
            falloff_color[1],
            falloff_color[2],
            surf_shadow,
        ];
        for (i, val) in vals.into_iter().enumerate() {
            v.push(format!("(= raw_srv_w{i} {})", fp_lit(val, 32)));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_v2_tail(
        v: &mut Vec<String>,
        custom4: [f64; 4],
        tangent: [f64; 3],
        aniso: f64,
        sec_n: [f64; 3],
        tx_shadow: f64,
        sss_color: [f64; 3],
        tx_thick: f64,
        ao: f64,
        backlit: f64,
        checker: u32,
        flags: u32,
    ) {
        let vals = [
            custom4[0],
            custom4[1],
            custom4[2],
            custom4[3],
            tangent[0],
            tangent[1],
            tangent[2],
            aniso,
            sec_n[0],
            sec_n[1],
            sec_n[2],
            tx_shadow,
            sss_color[0],
            sss_color[1],
            sss_color[2],
            tx_thick,
            ao,
            backlit,
        ];
        for (i, val) in vals.into_iter().enumerate() {
            v.push(format!("(= raw_srv_w{} {})", 20 + i, fp_lit(val, 32)));
        }
        v.push(format!("(= raw_srv_u38 #x{checker:08x})"));
        v.push(format!("(= raw_srv_u39 #x{flags:08x})"));
    }

    let mut out = Vec::new();

    // Probe 0: oblique_colored_shadow (triggers DirectDiffuse / DirectSpecular / TotalDirect FP32 divergence)
    let mut p_oblique = Vec::new();
    push_v1(
        &mut p_oblique,
        [0.0, 0.0, 1.0],
        0.6,
        [0.8, 0.0, 0.6],
        0.4,
        [0.0, 0.6, 0.8],
        0.5,
        [0.8, 0.3, 0.12],
        0.8,
        [0.75, 1.0, 0.5],
        0.35,
    );
    if is_v2 {
        push_v2_tail(
            &mut p_oblique,
            [0.6, 0.2, 0.4, 0.75],
            [1.0, 0.0, 0.0],
            0.0,
            [0.0, 0.0, 1.0],
            0.4,
            [0.8, 0.25, 0.1],
            0.35,
            0.4,
            0.65,
            0,
            0,
        );
    }
    out.push(p_oblique);

    // Probe 1: oblique_grazing (v2 PreintegratedSkin / PBR oblique grazing)
    let mut p_grazing_v2 = Vec::new();
    push_v1(
        &mut p_grazing_v2,
        [0.0, 0.0, 1.0],
        0.3,
        [0.8, 0.0, 0.6],
        0.5,
        [-0.6, 0.4, 0.69282032],
        0.6,
        [0.8, 0.35, 0.15],
        1.5,
        [1.2, 0.9, 0.7],
        0.8,
    );
    if is_v2 {
        push_v2_tail(
            &mut p_grazing_v2,
            [0.6, 0.2, 0.4, 0.75],
            [1.0, 0.0, 0.0],
            0.0,
            [0.0, 0.0, 1.0],
            0.4,
            [0.8, 0.25, 0.1],
            0.35,
            0.4,
            0.65,
            0,
            0,
        );
    }
    out.push(p_grazing_v2);

    // Probe 2 (v2): skin_backlit (N.L < 0 transmission hemisphere for PreintegratedSkin / SSS / Foliage)
    if is_v2 {
        let mut p_skin = Vec::new();
        push_v1(
            &mut p_skin,
            [0.0, 0.0, 1.0],
            0.5,
            [0.0, 0.28, 0.96],
            0.0,
            [0.0, -0.35, -0.9367497],
            0.5,
            [0.5, 0.5, 0.5],
            1.0,
            [1.0, 1.0, 1.0],
            1.0,
        );
        push_v2_tail(
            &mut p_skin,
            [0.5, 0.25, 0.5, 0.7],
            [1.0, 0.0, 0.0],
            0.0,
            [0.0, 0.0, 1.0],
            1.0,
            [0.85, 0.25, 0.12],
            0.5,
            1.0,
            0.5,
            0,
            0,
        );
        out.push(p_skin);
    }

    // Probe 3: grazing_fresnel_peak (pow5 vs SG Fresnel delta peak)
    let mut p_fresnel = Vec::new();
    push_v1(
        &mut p_fresnel,
        [0.0, 0.0, 1.0],
        0.3,
        [0.9984656, 0.0, 0.0553754],
        0.0,
        [-0.9984656, 0.0, 0.0553754],
        0.5,
        [0.4, 0.6, 0.8],
        1.0,
        [1.0, 1.0, 1.0],
        1.0,
    );
    if is_v2 {
        push_v2_tail(
            &mut p_fresnel,
            [0.5, 0.25, 0.5, 0.5],
            [1.0, 0.0, 0.0],
            0.0,
            [0.0, 0.0, 1.0],
            1.0,
            [0.5, 0.25, 0.125],
            0.5,
            1.0,
            0.5,
            0,
            0,
        );
    }
    out.push(p_fresnel);

    // Probe 4: r002_overflow_probe (min16float GGX D overflow & low-roughness probe)
    let mut p_r002 = Vec::new();
    push_v1(
        &mut p_r002,
        [0.0, 0.0, 1.0],
        0.02,
        [0.0, 0.0, 1.0],
        0.0,
        [0.0, 0.0, 1.0],
        0.5,
        [0.4, 0.4, 0.4],
        1.0,
        [1.0, 1.0, 1.0],
        1.0,
    );
    if is_v2 {
        push_v2_tail(
            &mut p_r002,
            [1.0, 0.02, 0.5, 0.8],
            [1.0, 0.0, 0.0],
            0.0,
            [0.0, 0.0, 1.0],
            1.0,
            [0.5, 0.25, 0.125],
            0.5,
            1.0,
            0.5,
            0,
            0,
        );
    }
    out.push(p_r002);

    // Probe 5: canonical witness from contract
    if let Ok(flat) = contract.flattened_witness() {
        let mut p_canon = Vec::new();
        for s in &contract.symbols {
            if let Some(&val) = flat.get(&s.name) {
                if let Some(bsrc) = &s.binding_source {
                    if let Some(byte_str) = bsrc.strip_prefix("raw_srv_t0_byte_") {
                        if let Ok(boff) = byte_str.parse::<u32>() {
                            let widx = boff / 4;
                            if matches!(s.ty.as_str(), "u32" | "i32" | "bv32") {
                                p_canon.push(format!("(= raw_srv_u{widx} #x{:08x})", val as u32));
                            } else {
                                p_canon.push(format!("(= raw_srv_w{widx} {})", fp_lit(val, 32)));
                            }
                        }
                    }
                }
            }
        }
        if !p_canon.is_empty() {
            out.push(p_canon);
        }
    }
    out
}

fn merge_decls_local(dst: &mut Vec<String>, extra: &[String]) {
    let mut existing: BTreeSet<String> = dst.iter().filter_map(|d| extract_decl_name(d)).collect();
    for d in extra {
        if let Some(name) = extract_decl_name(d) {
            if existing.insert(name) {
                dst.push(d.clone());
            }
        }
    }
}

fn dxil_rpo(func: &DxilFunction) -> Vec<usize> {
    let mut visited = BTreeSet::new();
    let mut post = Vec::new();
    fn dfs(cur: usize, func: &DxilFunction, vis: &mut BTreeSet<usize>, post: &mut Vec<usize>) {
        if !vis.insert(cur) {
            return;
        }
        if let Some(blk) = func.blocks.get(cur) {
            if let Some(last) = blk.instructions.last() {
                match &last.op {
                    DxilOp::Br { target_bb } => dfs(*target_bb, func, vis, post),
                    DxilOp::CondBr {
                        true_bb, false_bb, ..
                    } => {
                        dfs(*true_bb, func, vis, post);
                        dfs(*false_bb, func, vis, post);
                    }
                    DxilOp::Switch {
                        default_bb, cases, ..
                    } => {
                        dfs(*default_bb, func, vis, post);
                        for &(_, t) in cases {
                            dfs(t, func, vis, post);
                        }
                    }
                    _ => {}
                }
            }
        }
        post.push(cur);
    }
    if !func.blocks.is_empty() {
        dfs(0, func, &mut visited, &mut post);
    }
    post.reverse();
    post
}

fn dx_const_int(func: &DxilFunction, vid: Option<usize>) -> Option<i64> {
    match func.local_values.get(vid?) {
        Some(LlvmValue::Constant {
            val: LlvmConst::Int(v),
            ..
        }) => Some(*v),
        Some(LlvmValue::Constant {
            val: LlvmConst::Null,
            ..
        }) => Some(0),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct Address {
    stride: i64,
    offset: i64,
}

fn address(vid: usize, func: &DxilFunction, tracked: &BTreeMap<usize, Address>) -> Option<Address> {
    tracked
        .get(&vid)
        .copied()
        .or_else(|| dx_const_int(func, Some(vid)).map(|offset| Address { stride: 0, offset }))
}

fn track_addr_offset(
    op: u32,
    lhs: usize,
    rhs: usize,
    f: &DxilFunction,
    known: &BTreeMap<usize, Address>,
) -> Option<Address> {
    let (a, b) = (address(lhs, f, known)?, address(rhs, f, known)?);
    let (base, constant) = if b.stride == 0 { (a, b) } else { (b, a) };
    match op {
        0 => Some(Address {
            stride: a.stride.checked_add(b.stride)?,
            offset: a.offset.checked_add(b.offset)?,
        }),
        2 if constant.stride == 0 => Some(Address {
            stride: base.stride.checked_mul(constant.offset)?,
            offset: base.offset.checked_mul(constant.offset)?,
        }),
        7 if b.stride == 0 && (0..32).contains(&b.offset) => {
            let scale = 1i64 << b.offset;
            Some(Address {
                stride: a.stride.checked_mul(scale)?,
                offset: a.offset.checked_mul(scale)?,
            })
        }
        11 if constant.stride == 0
            && constant.offset >= 0
            && base.stride > 0
            && (constant.offset as u64) < (1u64 << base.stride.trailing_zeros()) =>
        {
            Some(Address {
                stride: base.stride,
                offset: base.offset | constant.offset,
            })
        }
        _ => None,
    }
}

fn raw_offset(
    args: &[usize],
    func: &DxilFunction,
    vals: &BTreeMap<usize, DxSymVal>,
    known: &BTreeMap<usize, Address>,
    strides: &mut BTreeMap<bool, i64>,
    store: bool,
) -> Option<u32> {
    if !matches!(vals.get(args.get(1)?), Some(DxSymVal::Handle { class, space:0, slot:0, kind:11 }) if *class == u32::from(store))
    {
        return None;
    }
    let a = address(*args.get(2)?, func, known)?;
    if a.offset % 4 != 0
        || a.stride % 4 != 0
        || a.offset < 0
        || a.offset > i64::from(u32::MAX - 12)
        || strides
            .insert(store, a.stride)
            .is_some_and(|s| s != a.stride)
    {
        return None;
    }
    Some(a.offset as u32)
}

fn coverage_failure(
    unit: &str,
    old: &DxilExecResult,
    new: &DxilExecResult,
) -> Option<ObligationReceipt> {
    let mut refs = old.incomplete.clone();
    refs.extend_from_slice(&new.incomplete);
    if old
        .strides
        .iter()
        .any(|(access, stride)| new.strides.get(access).is_some_and(|s| s != stride))
    {
        refs.push(OpaqueRef {
            node: unit.into(),
            op_name: "raw buffer layout".into(),
            reason: "incompatible thread strides".into(),
        });
    }
    UncheckedObligation::new("pass4", "pass4.dxil.coverage", unit)
        .audit_opaque(&refs)
        .err()
        .map(|e| e.into_receipt(vec![]))
}
fn llvm_ty_to_sort(types: &[LlvmType], ty: usize, min_prec_fp16: bool) -> SmtSort {
    match types.get(ty) {
        Some(LlvmType::Int(1)) => SmtSort::Bool,
        Some(LlvmType::Int(w)) => SmtSort::Bv(*w as u16),
        Some(LlvmType::Half) => {
            if min_prec_fp16 {
                SmtSort::Fp(16)
            } else {
                SmtSort::Fp(32)
            }
        }
        Some(LlvmType::Float) => SmtSort::Fp(32),
        Some(LlvmType::Double) => SmtSort::Fp(64),
        _ => SmtSort::Fp(32),
    }
}

fn cbv_elem_sort(types: &[LlvmType], ret_ty: usize, min_prec_fp16: bool) -> SmtSort {
    match types.get(ret_ty) {
        Some(LlvmType::Struct { fields, .. }) => fields
            .first()
            .map(|&f| llvm_ty_to_sort(types, f, min_prec_fp16))
            .unwrap_or(SmtSort::Fp(32)),
        _ => SmtSort::Fp(32),
    }
}

fn resret_elem_sort(types: &[LlvmType], ret_ty: usize, min_prec_fp16: bool) -> SmtSort {
    cbv_elem_sort(types, ret_ty, min_prec_fp16)
}

fn get_dx_val(
    dxil: &DxilModule,
    func: &DxilFunction,
    vid: usize,
    vals: &BTreeMap<usize, DxSymVal>,
    dag: &mut SmtDag,
    min_prec_fp16: bool,
) -> DxSymVal {
    if let Some(v) = vals.get(&vid) {
        return v.clone();
    }
    match func.local_values.get(vid) {
        Some(LlvmValue::Constant { ty, val }) => match (val, dxil.types.get(*ty)) {
            (LlvmConst::Null, Some(LlvmType::Int(1))) => DxSymVal::Scalar(dag.lit_bool(false)),
            (LlvmConst::Null, Some(LlvmType::Int(w))) => DxSymVal::Scalar(dag.lit_bv(0, *w as u16)),
            (LlvmConst::Null, Some(LlvmType::Half)) => {
                DxSymVal::Scalar(dag.lit_fp_bits(0, if min_prec_fp16 { 16 } else { 32 }))
            }
            (LlvmConst::Null, Some(LlvmType::Float)) => DxSymVal::Scalar(dag.lit_fp_bits(0, 32)),
            (LlvmConst::Null, Some(LlvmType::Double)) => DxSymVal::Scalar(dag.lit_fp_bits(0, 64)),
            (LlvmConst::Int(v), Some(LlvmType::Int(1))) => DxSymVal::Scalar(dag.lit_bool(*v != 0)),
            (LlvmConst::Int(v), Some(LlvmType::Int(w))) => {
                DxSymVal::Scalar(dag.lit_bv(*v as u64, *w as u16))
            }
            (LlvmConst::FloatBits(b), Some(LlvmType::Half)) => {
                if min_prec_fp16 {
                    DxSymVal::Scalar(dag.lit_fp_bits(*b & 0xffff, 16))
                } else {
                    let f = f16_bits_to_f32(*b as u16);
                    DxSymVal::Scalar(dag.lit_f32(f))
                }
            }
            (LlvmConst::FloatBits(b), Some(LlvmType::Float)) => {
                DxSymVal::Scalar(dag.lit_fp_bits(*b & 0xffff_ffff, 32))
            }
            (LlvmConst::FloatBits(b), Some(LlvmType::Double)) => {
                DxSymVal::Scalar(dag.lit_fp_bits(*b, 64))
            }
            _ => DxSymVal::Scalar(dag.declare_opaque(
                "dx_constant",
                llvm_ty_to_sort(&dxil.types, *ty, min_prec_fp16),
                format!("value {vid}"),
                "unsupported or undefined LLVM constant",
                vec![],
            )),
        },
        value => DxSymVal::Scalar(dag.declare_opaque(
            "dx_value",
            llvm_ty_to_sort(
                &dxil.types,
                value.map(LlvmValue::ty).unwrap_or(0),
                min_prec_fp16,
            ),
            format!("value {vid}"),
            "unmodeled LLVM instruction",
            vec![],
        )),
    }
}

fn select_dx(dag: &mut SmtDag, cond: NodeId, t: &DxSymVal, f: &DxSymVal) -> DxSymVal {
    match (t, f) {
        (DxSymVal::Scalar(a), DxSymVal::Scalar(b)) => {
            if a == b {
                return DxSymVal::Scalar(*a);
            }
            let sort = dag.sort_of(*a).unwrap_or(SmtSort::Fp(32));
            let expr = format!("(ite {} {} {})", dag.name(cond), dag.name(*a), dag.name(*b));
            let n = dag.define("dxsel", sort, expr, vec![cond, *a, *b]);
            DxSymVal::Scalar(n)
        }
        (DxSymVal::Tuple(va), DxSymVal::Tuple(vb)) if va.len() == vb.len() => DxSymVal::Tuple(
            va.iter()
                .zip(vb.iter())
                .map(|(x, y)| select_dx(dag, cond, x, y))
                .collect(),
        ),
        _ => t.clone(),
    }
}

fn coerce_fp(dag: &mut SmtDag, node: NodeId, target_w: u16) -> NodeId {
    match dag.sort_of(node) {
        Some(SmtSort::Fp(w)) if w == target_w => node,
        Some(SmtSort::Fp(_)) => {
            let (eb, sb) = match target_w {
                16 => (5, 11),
                32 => (8, 24),
                _ => (11, 53),
            };
            let expr = format!("((_ to_fp {eb} {sb}) RNE {})", dag.name(node));
            dag.define("dx_fpcast", SmtSort::Fp(target_w), expr, vec![node])
        }
        Some(SmtSort::Bv(32)) if target_w == 32 => {
            let expr = format!("((_ to_fp 8 24) {})", dag.name(node));
            dag.define("dx_bv2fp", SmtSort::Fp(32), expr, vec![node])
        }
        _ => dag.lit_fp_bits(0, target_w),
    }
}

fn eval_dx_binop(
    dag: &mut SmtDag,
    opcode: u32,
    is_fp: bool,
    res_sort: SmtSort,
    lv: &DxSymVal,
    rv: &DxSymVal,
) -> NodeId {
    let a = lv.scalar().unwrap_or_else(|| dag.lit_bv(0, 32));
    let b = rv.scalar().unwrap_or_else(|| dag.lit_bv(0, 32));
    if is_fp {
        let w = match res_sort {
            SmtSort::Fp(w) => w,
            _ => 32,
        };
        let fa = coerce_fp(dag, a, w);
        let fb = coerce_fp(dag, b, w);
        let (fan, fbn) = (dag.name(fa), dag.name(fb));
        let expr = match opcode {
            0 => format!("(fp.add RNE {fan} {fbn})"),
            1 => format!("(fp.sub RNE {fan} {fbn})"),
            2 => format!("(fp.mul RNE {fan} {fbn})"),
            4 => format!("(fp.div RNE {fan} {fbn})"),
            6 => format!("(fp.rem {fan} {fbn})"),
            _ => {
                return dag.declare_opaque(
                    "dx_fp",
                    SmtSort::Fp(w),
                    format!("binop {opcode}"),
                    "unsupported floating opcode",
                    vec![fa, fb],
                );
            }
        };
        return dag.define("dxfp", SmtSort::Fp(w), expr, vec![fa, fb]);
    }
    let (an, bn) = (dag.name(a), dag.name(b));
    if res_sort == SmtSort::Bool {
        let expr = match opcode {
            10 => format!("(and {an} {bn})"),
            11 => format!("(or {an} {bn})"),
            12 => format!("(xor {an} {bn})"),
            _ => format!("(= {an} {bn})"),
        };
        return dag.define("dxbool", SmtSort::Bool, expr, vec![a, b]);
    }
    let w = match res_sort {
        SmtSort::Bv(w) => w,
        _ => 32,
    };
    let op = match opcode {
        0 => "bvadd",
        1 => "bvsub",
        2 => "bvmul",
        3 => "bvudiv",
        4 => "bvsdiv",
        5 => "bvurem",
        6 => "bvsrem",
        7 => "bvshl",
        8 => "bvlshr",
        9 => "bvashr",
        10 => "bvand",
        11 => "bvor",
        12 => "bvxor",
        _ => {
            return dag.declare_opaque(
                "dx_bv",
                SmtSort::Bv(w),
                format!("binop {opcode}"),
                "unsupported integer opcode",
                vec![a, b],
            );
        }
    };
    let expr = format!("({op} {an} {bn})");
    dag.define("dxbv", SmtSort::Bv(w), expr, vec![a, b])
}

fn eval_dx_cast(dag: &mut SmtDag, cast_op: u32, dst_sort: SmtSort, sv: &DxSymVal) -> NodeId {
    let a = sv.scalar().unwrap_or_else(|| dag.lit_bv(0, 32));
    let src_sort = dag.sort_of(a).unwrap_or(SmtSort::Bv(32));
    if src_sort == dst_sort {
        return a;
    }
    match (cast_op, src_sort, dst_sort) {
        (0, SmtSort::Bv(_), SmtSort::Bool) => {
            let one = dag.lit_bv(1, 1);
            let expr = format!("(= ((_ extract 0 0) {}) {})", dag.name(a), dag.name(one));
            dag.define("dx_tr1", SmtSort::Bool, expr, vec![a, one])
        }
        (0, SmtSort::Bv(_), SmtSort::Bv(dw)) => {
            let expr = format!("((_ extract {} 0) {})", dw - 1, dag.name(a));
            dag.define("dx_trunc", SmtSort::Bv(dw), expr, vec![a])
        }
        (1, SmtSort::Bool, SmtSort::Bv(dw)) => {
            let one = dag.lit_bv(1, dw);
            let zero = dag.lit_bv(0, dw);
            let expr = format!("(ite {} {} {})", dag.name(a), dag.name(one), dag.name(zero));
            dag.define("dx_bzext", SmtSort::Bv(dw), expr, vec![a, one, zero])
        }
        (1, SmtSort::Bv(sw), SmtSort::Bv(dw)) if dw > sw => {
            let expr = format!("((_ zero_extend {}) {})", dw - sw, dag.name(a));
            dag.define("dx_zext", SmtSort::Bv(dw), expr, vec![a])
        }
        (2, SmtSort::Bv(sw), SmtSort::Bv(dw)) if dw > sw => {
            let expr = format!("((_ sign_extend {}) {})", dw - sw, dag.name(a));
            dag.define("dx_sext", SmtSort::Bv(dw), expr, vec![a])
        }
        (3, SmtSort::Fp(_), SmtSort::Bv(dw)) => {
            let expr = format!("((_ fp.to_ubv {dw}) RTZ {})", dag.name(a));
            dag.define("dx_fptoui", SmtSort::Bv(dw), expr, vec![a])
        }
        (4, SmtSort::Fp(_), SmtSort::Bv(dw)) => {
            let expr = format!("((_ fp.to_sbv {dw}) RTZ {})", dag.name(a));
            dag.define("dx_fptosi", SmtSort::Bv(dw), expr, vec![a])
        }
        (5, SmtSort::Bv(_), SmtSort::Fp(dw)) => {
            let (eb, sb) = if dw == 16 { (5, 11) } else { (8, 24) };
            let expr = format!("((_ to_fp_unsigned {eb} {sb}) RNE {})", dag.name(a));
            dag.define("dx_uitofp", SmtSort::Fp(dw), expr, vec![a])
        }
        (6, SmtSort::Bv(_), SmtSort::Fp(dw)) => {
            let (eb, sb) = if dw == 16 { (5, 11) } else { (8, 24) };
            let expr = format!("((_ to_fp {eb} {sb}) RNE {})", dag.name(a));
            dag.define("dx_sitofp", SmtSort::Fp(dw), expr, vec![a])
        }
        (7 | 8, SmtSort::Fp(_), SmtSort::Fp(dw)) => coerce_fp(dag, a, dw),
        (11, _, _) => dag.bitcast(a, dst_sort),
        _ => dag.declare_opaque(
            "dx_cast",
            dst_sort,
            format!("cast {cast_op}"),
            "unsupported cast",
            vec![a],
        ),
    }
}

fn eval_dx_cmp(dag: &mut SmtDag, is_fp: bool, pred: u32, lv: &DxSymVal, rv: &DxSymVal) -> NodeId {
    let a = lv.scalar().unwrap_or_else(|| dag.lit_bv(0, 32));
    let b = rv.scalar().unwrap_or_else(|| dag.lit_bv(0, 32));
    if is_fp {
        let w = match dag.sort_of(a) {
            Some(SmtSort::Fp(w)) => w,
            _ => 32,
        };
        let fa = coerce_fp(dag, a, w);
        let fb = coerce_fp(dag, b, w);
        let (fan, fbn) = (dag.name(fa), dag.name(fb));
        let ord = format!("(and (not (fp.isNaN {fan})) (not (fp.isNaN {fbn})))");
        let expr = match pred {
            0 => "false".to_string(),
            1 => format!("(fp.eq {fan} {fbn})"),
            2 => format!("(fp.gt {fan} {fbn})"),
            3 => format!("(fp.geq {fan} {fbn})"),
            4 => format!("(fp.lt {fan} {fbn})"),
            5 => format!("(fp.leq {fan} {fbn})"),
            6 => format!("(and {ord} (not (fp.eq {fan} {fbn})))"),
            7 => ord,
            8 => format!("(or (fp.isNaN {fan}) (fp.isNaN {fbn}))"),
            9 => format!("(or (fp.isNaN {fan}) (fp.isNaN {fbn}) (fp.eq {fan} {fbn}))"),
            10 => format!("(not (fp.leq {fan} {fbn}))"),
            11 => format!("(not (fp.lt {fan} {fbn}))"),
            12 => format!("(not (fp.geq {fan} {fbn}))"),
            13 => format!("(not (fp.gt {fan} {fbn}))"),
            14 => format!("(not (fp.eq {fan} {fbn}))"),
            _ => "true".to_string(),
        };
        return dag.define("dxfcmp", SmtSort::Bool, expr, vec![fa, fb]);
    }
    let (an, bn) = (dag.name(a), dag.name(b));
    let expr = match pred {
        32 => format!("(= {an} {bn})"),
        33 => format!("(distinct {an} {bn})"),
        34 => format!("(bvugt {an} {bn})"),
        35 => format!("(bvuge {an} {bn})"),
        36 => format!("(bvult {an} {bn})"),
        37 => format!("(bvule {an} {bn})"),
        38 => format!("(bvsgt {an} {bn})"),
        39 => format!("(bvsge {an} {bn})"),
        40 => format!("(bvslt {an} {bn})"),
        41 => format!("(bvsle {an} {bn})"),
        _ => format!("(= {an} {bn})"),
    };
    dag.define("dxicmp", SmtSort::Bool, expr, vec![a, b])
}

#[allow(clippy::too_many_arguments)]
fn eval_dx_math_intrinsic(
    op_id: u32,
    callee_name: &str,
    res_sort: SmtSort,
    args: &[usize],
    dxil: &DxilModule,
    func: &DxilFunction,
    vals: &BTreeMap<usize, DxSymVal>,
    dag: &mut SmtDag,
    side: &str,
    min_prec_fp16: bool,
    opaque_ops: &mut Vec<OpaqueRef>,
) -> DxSymVal {
    let w = match res_sort {
        SmtSort::Fp(w) => w,
        _ => 32,
    };
    let get_fp = |idx: usize, dag: &mut SmtDag| -> NodeId {
        let sv = args
            .get(idx)
            .map(|&a| get_dx_val(dxil, func, a, vals, dag, min_prec_fp16))
            .unwrap_or(DxSymVal::Undef);
        let raw = sv.scalar().unwrap_or_else(|| dag.lit_fp_bits(0, w));
        coerce_fp(dag, raw, w)
    };
    let unary_site = |dag: &mut SmtDag, name: &str| {
        let x = get_fp(1, dag);
        DxSymVal::Scalar(dag.declare_math_site(name, w, vec![x], None, side))
    };
    match op_id {
        6 => {
            let x = get_fp(1, dag);
            let expr = format!("(fp.abs {})", dag.name(x));
            DxSymVal::Scalar(dag.define("dx_abs", SmtSort::Fp(w), expr, vec![x]))
        }
        7 => {
            let x = get_fp(1, dag);
            let lo = fp_lit(0.0, w);
            let hi = fp_lit(1.0, w);
            let expr = format!("(fp.min {hi} (fp.max {lo} {}))", dag.name(x));
            DxSymVal::Scalar(dag.define("dx_sat", SmtSort::Fp(w), expr, vec![x]))
        }
        8 => {
            let x = get_fp(1, dag);
            let expr = format!("(fp.isNaN {})", dag.name(x));
            DxSymVal::Scalar(dag.define("dx_nan", SmtSort::Bool, expr, vec![x]))
        }
        9 => {
            let x = get_fp(1, dag);
            let expr = format!("(fp.isInfinite {})", dag.name(x));
            DxSymVal::Scalar(dag.define("dx_inf", SmtSort::Bool, expr, vec![x]))
        }
        10 => {
            let x = get_fp(1, dag);
            let xn = dag.name(x);
            let expr = format!("(not (or (fp.isNaN {xn}) (fp.isInfinite {xn})))");
            DxSymVal::Scalar(dag.define("dx_fin", SmtSort::Bool, expr, vec![x]))
        }
        12 => unary_site(dag, "cos"),
        13 => unary_site(dag, "sin"),
        14 => unary_site(dag, "tan"),
        21 => unary_site(dag, "exp2"),
        23 => unary_site(dag, "log2"),
        25 => unary_site(dag, "rsqrt"),
        22 => {
            let x = get_fp(1, dag);
            let fl_expr = format!("(fp.roundToIntegral RTN {})", dag.name(x));
            let fl = dag.define("dx_fl", SmtSort::Fp(w), fl_expr, vec![x]);
            let frc_expr = format!("(fp.sub RNE {} {})", dag.name(x), dag.name(fl));
            DxSymVal::Scalar(dag.define("dx_frc", SmtSort::Fp(w), frc_expr, vec![x, fl]))
        }
        24 => {
            let x = get_fp(1, dag);
            let expr = format!("(fp.sqrt RNE {})", dag.name(x));
            DxSymVal::Scalar(dag.define("dx_sqrt", SmtSort::Fp(w), expr, vec![x]))
        }
        26 => {
            let x = get_fp(1, dag);
            let expr = format!("(fp.roundToIntegral RNE {})", dag.name(x));
            DxSymVal::Scalar(dag.define("dx_rne", SmtSort::Fp(w), expr, vec![x]))
        }
        27 => {
            let x = get_fp(1, dag);
            let expr = format!("(fp.roundToIntegral RTN {})", dag.name(x));
            DxSymVal::Scalar(dag.define("dx_rni", SmtSort::Fp(w), expr, vec![x]))
        }
        28 => {
            let x = get_fp(1, dag);
            let expr = format!("(fp.roundToIntegral RTP {})", dag.name(x));
            DxSymVal::Scalar(dag.define("dx_rpi", SmtSort::Fp(w), expr, vec![x]))
        }
        29 => {
            let x = get_fp(1, dag);
            let expr = format!("(fp.roundToIntegral RTZ {})", dag.name(x));
            DxSymVal::Scalar(dag.define("dx_rtz", SmtSort::Fp(w), expr, vec![x]))
        }
        35 => {
            let a = get_fp(1, dag);
            let b = get_fp(2, dag);
            let expr = format!("(fp.max {} {})", dag.name(a), dag.name(b));
            DxSymVal::Scalar(dag.define("dx_fmax", SmtSort::Fp(w), expr, vec![a, b]))
        }
        36 => {
            let a = get_fp(1, dag);
            let b = get_fp(2, dag);
            let expr = format!("(fp.min {} {})", dag.name(a), dag.name(b));
            DxSymVal::Scalar(dag.define("dx_fmin", SmtSort::Fp(w), expr, vec![a, b]))
        }
        46 | 47 => {
            let a = get_fp(1, dag);
            let b = get_fp(2, dag);
            let c = get_fp(3, dag);
            if op_id == 46 {
                let expr = format!(
                    "(fp.fma RNE {} {} {})",
                    dag.name(a),
                    dag.name(b),
                    dag.name(c)
                );
                DxSymVal::Scalar(dag.define("dx_fma", SmtSort::Fp(w), expr, vec![a, b, c]))
            } else {
                let p_expr = format!("(fp.mul RNE {} {})", dag.name(a), dag.name(b));
                let p = dag.define("dx_mp", SmtSort::Fp(w), p_expr, vec![a, b]);
                let mad_expr = format!("(fp.add RNE {} {})", dag.name(p), dag.name(c));
                DxSymVal::Scalar(dag.define("dx_mad", SmtSort::Fp(w), mad_expr, vec![p, c]))
            }
        }
        54..=56 => {
            let n = (op_id - 52) as usize;
            let mut acc: Option<NodeId> = None;
            for i in 0..n {
                let a = get_fp(1 + i, dag);
                let b = get_fp(1 + n + i, dag);
                let p_expr = format!("(fp.mul RNE {} {})", dag.name(a), dag.name(b));
                let p = dag.define("dx_dp", SmtSort::Fp(w), p_expr, vec![a, b]);
                acc = Some(match acc {
                    None => p,
                    Some(prev) => {
                        let a_expr = format!("(fp.add RNE {} {})", dag.name(prev), dag.name(p));
                        dag.define("dx_da", SmtSort::Fp(w), a_expr, vec![prev, p])
                    }
                });
            }
            DxSymVal::Scalar(acc.unwrap_or_else(|| dag.lit_fp_bits(0, w)))
        }
        _ => {
            let reason = format!("unmodeled_dx_op_{op_id}_{callee_name}");
            if matches!(op_id, 60..=66) {
                let mut elems = Vec::with_capacity(5);
                for c in 0..4 {
                    let node = dag.declare_opaque(
                        &format!("dx_opaque_c{c}"),
                        SmtSort::Fp(32),
                        callee_name.to_string(),
                        reason.clone(),
                        vec![],
                    );
                    opaque_ops.push(OpaqueRef {
                        node: dag.name(node).to_owned(),
                        op_name: callee_name.to_string(),
                        reason: reason.clone(),
                    });
                    elems.push(DxSymVal::Scalar(node));
                }
                elems.push(DxSymVal::Scalar(dag.lit_bv(0, 32)));
                DxSymVal::Tuple(elems)
            } else {
                let node = dag.declare_opaque(
                    "dx_opaque",
                    res_sort,
                    callee_name.to_string(),
                    reason.clone(),
                    vec![],
                );
                opaque_ops.push(OpaqueRef {
                    node: dag.name(node).to_owned(),
                    op_name: callee_name.to_string(),
                    reason,
                });
                DxSymVal::Scalar(node)
            }
        }
    }
}
