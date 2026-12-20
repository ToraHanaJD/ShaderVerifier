#![forbid(unsafe_code)]
#[path = "../../engines/tests/support/mod.rs"]
mod support;

use std::{fs, path::Path, process::Command};
use support::Tree;
use sv_dxil_frontend::{lower_dxil_to_core_ir, DxilModule, DxilOp};
use sv_ir::{Verdict::*, *};
use sv_passes::{
    k_induction::finite_bounds, run_pass2_core_ir, run_pass3_core_ir, run_pass3_core_ir_with_flags,
    run_pass4_core_ir,
};
use sv_smt::{ObligationReceipt, SolverChoice, SolverConfig, SolverDispatcher};
use sv_spirv_frontend::{
    lower_spirv_to_core_ir, SourceMapResolver, SpirvLowerOptions, SpirvModuleView,
};

const PS: &str = "ps_6_6";
const CS: &str = "cs_6_6";
const DIV: &str = "pass3.domain.udiv";
const OOB: &str = "pass3.oob.buffer";
const QUAD: &str = "pass3.wave.quad_read";
const DDX: &str = "pass2.derivative_uniformity";
const GAP: &str = "pass3.coverage";

fn solver() -> SolverDispatcher {
    SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        ..Default::default()
    })
}

fn compile(target: &str, source: &str, spv: bool) -> Tree {
    let t = Tree::new();
    let tools = ResolvedToolchain::resolve(None, &Default::default());
    let bin = if spv {
        sv_engines::ue::spirv_dxc(&tools)
    } else {
        tools.dxc_bin
    };
    let mut cmd = Command::new(bin.unwrap());
    cmd.current_dir(&t.0)
        .args(["-E", "main", "-T", target, "-Gis", "-O3", "-Fo", "case.bin"]);
    if spv {
        cmd.args(["-spirv", "-fspv-target-env=vulkan1.2"]);
    }
    let out = cmd.arg(t.put("case.hlsl", source)).output().unwrap();
    assert!(out.status.success(), "{target} {source} {out:?}");
    t
}

fn module(target: &str, source: &str) -> DxilModule {
    let t = compile(target, source, false);
    DxilModule::from_file(&t.dir("case.bin")).unwrap()
}

fn lower(m: &DxilModule) -> CoreSsaIr {
    let ir = lower_dxil_to_core_ir(m, &Default::default()).unwrap();
    validate_core_ir(&ir).unwrap();
    ir
}

fn options() -> SpirvLowerOptions {
    SpirvLowerOptions {
        unit_id: "quad_loop".into(),
        entry_name: None,
        fp_mode_override: None,
    }
}
fn spirv(target: &str, source: &str) -> CoreSsaIr {
    let t = compile(target, source, true);
    let view = SpirvModuleView::from_bytes(&fs::read(t.dir("case.bin")).unwrap()).unwrap();
    let ir = lower_spirv_to_core_ir(
        &view,
        &SourceMapResolver::empty(view.sha256.clone()),
        &options(),
    )
    .unwrap();
    validate_core_ir(&ir).unwrap();
    ir
}

fn shader(target: &str, body: &str) -> String {
    let entry = if target == PS {
        "uint main(nointerpolation uint x:TEXCOORD):SV_Target {return compute(x);}"
    } else {
        "RWStructuredBuffer<uint> dst:register(u0); [numthreads(8,1,1)] void main(uint x:SV_GroupIndex){dst[x]=compute(x);}"
    };
    format!("uint compute(uint x){{uint a=x; {body} return a;}} {entry}")
}
fn dx(target: &str, body: &str) -> CoreSsaIr {
    lower(&module(target, &shader(target, body)))
}
fn blocks(ir: &CoreSsaIr) -> &[IrBlock] {
    &ir.entry_function().unwrap().blocks
}
fn ops(ir: &CoreSsaIr) -> impl Iterator<Item = &IrOp> {
    blocks(ir)
        .iter()
        .flat_map(|b| b.instructions.iter().map(|i| &i.op))
}
fn p3(ir: &CoreSsaIr) -> Vec<ObligationReceipt> {
    validate_core_ir(ir).unwrap();
    run_pass3_core_ir(ir, None, &solver()).unwrap()
}
fn check(rows: &[ObligationReceipt], id: &str, verdict: Verdict) {
    let sites: Vec<_> = rows.iter().filter(|o| o.check_id == id).collect();
    assert!(
        sites.iter().any(|o| o.verdict() == verdict),
        "{id} {verdict:?} {rows:?}"
    );
    if verdict == Proven {
        assert!(sites.iter().all(|o| o.verdict() == Proven), "{rows:?}");
    }
    if verdict == Violation {
        assert!(
            sites
                .iter()
                .filter(|o| o.verdict() == Violation)
                .all(|o| o.counterexample.as_ref().is_some_and(|m| !m.is_empty())),
            "{rows:?}"
        );
    }
}
fn counted(ir: &CoreSsaIr, max: usize) {
    assert_eq!(
        finite_bounds(ir).values().copied().collect::<Vec<_>>(),
        [max],
        "{:?}",
        blocks(ir)
    );
}

fn exits(three: bool, bad: bool) -> String {
    let d = if bad { "x" } else { "(x|1)" };
    let other = if three {
        "uint b=x+i; if((b&7)==7) return x/(b|1);"
    } else {
        ""
    };
    format!("[loop]for(uint i=0;i<8;++i){{ a+=i; if(a==x+3) return a / {d}; {other} }} a+=x/(a|1);")
}

fn normalized(target: &str, three: bool) {
    for bad in [false, true] {
        let ir = dx(target, &exits(three, bad));
        assert!(!ops(&ir).any(|op| matches!(op,IrOp::Opaque{op_name,..} if op_name=="dxil.loop")));
        let merge = blocks(&ir)
            .iter()
            .find(|b| b.id.starts_with("loop_merge_"))
            .unwrap();
        let sel = &merge.phis[0];
        assert!(sel.result.starts_with("loop_exit_sel_"));
        assert_eq!(sel.incomings.len(), if three { 3 } else { 2 });
        if three {
            assert!(matches!(&merge.terminator,IrTerminator::Switch{cases,..} if cases.len()==2));
            assert!(
                merge.phis.iter().any(|p| p.result.starts_with("loop_fwd_")),
                "{merge:?}"
            );
        } else {
            assert!(matches!(merge.terminator, IrTerminator::CondBranch { .. }));
        }
        assert!(merge
            .phis
            .iter()
            .flat_map(|p| &p.incomings)
            .all(|i| !matches!(i.value, ValueRef::Undef { .. })));
        counted(&ir, 8);
        check(&p3(&ir), DIV, if bad { Violation } else { Proven });
    }
}
#[test]
fn two_exit_pixel_and_compute() {
    for target in [PS, CS] {
        normalized(target, false);
    }
}
#[test]
fn three_exit_dispatch_forwards_non_header_definitions() {
    for target in [PS, CS] {
        normalized(target, true);
    }
}

#[test]
fn multiple_latches_remain_opaque() {
    // DXC canonicalizes continue edges. Split the backedge of its compiled
    // loop in the decoded CFG and supply the same PHI operands on both paths.
    let mut m = module(PS, &shader(PS, &exits(false, false)));
    let f = m.functions.get_mut("main").unwrap();
    let header = f
        .blocks
        .iter()
        .find(|b| {
            b.instructions
                .iter()
                .any(|i| matches!(i.op, DxilOp::Phi { .. }))
        })
        .unwrap()
        .index;
    let latch=f.blocks.iter().find(|b| matches!(b.instructions.last().unwrap().op,DxilOp::CondBr{true_bb,..} if true_bb==header)).unwrap().index;
    let extra = f.blocks.len();
    let mut second = f.blocks[latch].clone();
    second.index = extra;
    second.instructions = vec![second.instructions.pop().unwrap()];
    second.instructions[0].op = DxilOp::Br { target_bb: header };
    let DxilOp::CondBr { false_bb, .. } = &mut f.blocks[latch].instructions.last_mut().unwrap().op
    else {
        panic!()
    };
    *false_bb = extra;
    for inst in &mut f.blocks[header].instructions {
        if let DxilOp::Phi { incomings, .. } = &mut inst.op {
            let value = incomings.iter().find(|(_, b)| *b == latch).unwrap().0;
            incomings.push((value, extra));
        }
    }
    f.blocks.push(second);
    let ir = lower(&m);
    assert!(ops(&ir).any(|op|matches!(op,IrOp::Opaque{op_name,reason,..} if op_name=="dxil.loop" && reason.contains("2 latches"))));
    check(&p3(&ir), GAP, Unknown);
}

fn array_case(target: &str) {
    for bad in [false, true] {
        let index = if bad { "i+1" } else { "i" };
        let ir=dx(target,&format!("float arr[8]; uint n=(x&7)+1; [loop]for(uint i=0;i<n;++i){{arr[{index}]=i+x;}} a=asuint(arr[x&7]);"));
        counted(&ir, 8);
        assert!(ir.resources.iter().any(|r| r.kind == ResourceKind::Other
            && r.set_or_space == 99
            && r.element_count == Some(8)));
        let rows = p3(&ir);
        assert!(
            !rows
                .iter()
                .any(|o| o.check_id == GAP || o.check_id.contains("race")),
            "{rows:?}"
        );
        assert!(rows.iter().filter(|o| o.check_id == OOB).count() >= 2);
        check(&rows, OOB, if bad { Violation } else { Proven });
    }
}
#[test]
fn pixel_private_array_bounds() {
    array_case(PS);
}
#[test]
fn compute_private_array_bounds() {
    array_case(CS);
}
#[test]
fn private_memory_does_not_export_a_representative_store() {
    for target in [PS, CS] {
        let ir=dx(target,"uint arr[8]; [loop]for(uint i=0;i<8;++i){arr[i]=i+x;arr[i^1]=i+3;} a=x/arr[0]+arr[x&7];");
        counted(&ir, 8);
        for enable_sep_heap in [false, true] {
            let rows = run_pass3_core_ir_with_flags(
                &ir,
                None,
                &solver(),
                EngineFeatureFlags {
                    enable_sep_heap,
                    ..Default::default()
                },
            )
            .unwrap()
            .0;
            check(&rows, OOB, Proven);
            assert!(
                rows.iter().filter(|o| o.check_id == OOB).count() >= 4,
                "{rows:?}"
            );
            check(&rows, DIV, Unknown);
        }
    }
}
#[test]
fn external_and_private_stores_have_separate_frames() {
    let mut ir=lower(&module(CS,"RWStructuredBuffer<uint> dst:register(u0); [numthreads(8,1,1)] void main(uint x:SV_GroupIndex){uint arr[8]; [loop]for(uint i=0;i<8;++i){arr[i]=x+i; dst[8*x+i]=i;} dst[64+x]=arr[x&7];}"));
    ir.resources
        .iter_mut()
        .find(|r| r.kind == ResourceKind::StructuredBufferUav)
        .unwrap()
        .element_count = Some(72);
    counted(&ir, 8);
    let rows = p3(&ir);
    check(&rows, OOB, Proven);
    check(&rows, "pass3.race.uav", Proven);
}

fn division_pair(loop_header: &str, good: &str, bad: &str, tail: &str, n: usize) {
    for target in [PS, CS] {
        for (divisor, verdict) in [(good, Proven), (bad, Violation)] {
            let body = format!("{loop_header} {{ a+=x/uint({divisor}); {tail} }}");
            let ir = dx(target, &body);
            counted(&ir, n);
            check(&p3(&ir), DIV, verdict);
        }
    }
}
#[test]
fn signed_countdown_last_visit() {
    division_pair("[loop]for(int i=8;i>1;--i)", "i", "i-2", "", 7);
}
#[test]
fn unsigned_countdown_last_visit() {
    division_pair("[loop]for(uint i=8;i>0;--i)", "i", "i-1", "", 8);
}
#[test]
fn signed_ascending_secondary_negative_stride() {
    division_pair(
        "int idx=64;[loop]for(int i=0;i<16;++i)",
        "idx",
        "idx-4",
        "idx-=4;",
        16,
    );
    division_pair(
        "int idx=24;[loop]for(int i=0;i<16;i+=3)",
        "idx",
        "idx-4",
        "idx-=4;",
        6,
    );
}

fn header_mut(ir: &mut CoreSsaIr) -> &mut IrBlock {
    ir.functions
        .iter_mut()
        .find(|f| f.is_entry)
        .unwrap()
        .blocks
        .iter_mut()
        .find(|b| {
            matches!(
                b.structured_control,
                Some(StructuredControl::LoopMerge { .. })
            )
        })
        .unwrap()
}
#[test]
fn first_decrement_and_repeated_decrement_require_separate_proofs() {
    // Change the decoded counter, since an optimizer may remove a
    // statically wrapping source loop entirely.
    for (start, stride, pred, limit) in [
        (0, 1, CmpPred::UGt, 0),
        (8, 3, CmpPred::UGt, 0),
        (i32::MIN as u32, 1, CmpPred::SGt, 1),
        (8, 2, CmpPred::SGt, i32::MIN as u32),
        (8, 1, CmpPred::SGe, i32::MIN as u32),
    ] {
        let mut ir = dx(PS, "[loop]for(int i=8;i>1;--i) a+=x/uint(i);");
        let b = header_mut(&mut ir);
        let init = b
            .phis
            .iter_mut()
            .flat_map(|p| &mut p.incomings)
            .find(|i| i.value == ValueRef::const_u32(8))
            .unwrap();
        init.value = ValueRef::const_u32(start);
        for i in &mut b.instructions {
            match &mut i.op {
                IrOp::IAdd { rhs, .. } if matches!(&*rhs,ValueRef::ConstInt{value,..} if *value as u32==u32::MAX) => {
                    *rhs = ValueRef::const_u32(0u32.wrapping_sub(stride))
                }
                IrOp::ICmp { pred: p, rhs, .. } => {
                    *p = pred;
                    *rhs = ValueRef::const_u32(limit);
                }
                _ => {}
            }
        }
        assert!(
            finite_bounds(&ir).is_empty(),
            "{start} {stride} {pred:?} {limit}"
        );
        let rows = p3(&ir);
        assert!(rows.iter().any(|o| o.verdict() == Unknown), "{rows:?}");
    }
}
#[test]
fn non_unit_down_and_secondary_isub() {
    for (pred, limit, trips) in [
        (CmpPred::UGt, 2, 6),
        (CmpPred::SGt, 2, 6),
        (CmpPred::SGe, 3, 6),
    ] {
        let mut ir = dx(
            PS,
            "int idx=24;[loop]for(int i=0;i<16;i+=3){a+=x/uint(idx);idx-=4;}",
        );
        let b = header_mut(&mut ir);
        for inc in b.phis.iter_mut().flat_map(|p| &mut p.incomings) {
            if inc.value == ValueRef::const_u32(0) {
                inc.value = ValueRef::const_u32(20);
            }
        }
        let mut changed = 0;
        for i in &mut b.instructions {
            match &mut i.op {
                IrOp::IAdd {
                    lhs,
                    rhs: ValueRef::ConstInt { value, .. },
                } => {
                    let s = if *value == 3 {
                        3
                    } else {
                        assert_eq!(*value as i32, -4);
                        4
                    };
                    i.op = IrOp::ISub {
                        lhs: lhs.clone(),
                        rhs: ValueRef::const_u32(s),
                    };
                    changed += 1;
                }
                IrOp::ICmp { pred: p, rhs, .. } => {
                    *p = pred;
                    *rhs = ValueRef::const_u32(limit);
                }
                _ => {}
            }
        }
        assert_eq!(changed, 2);
        counted(&ir, trips);
        check(&p3(&ir), DIV, Proven);
        let b = header_mut(&mut ir);
        for inc in b.phis.iter_mut().flat_map(|p| &mut p.incomings) {
            if inc.value == ValueRef::const_u32(24) {
                inc.value = ValueRef::const_u32(20);
            }
        }
        check(&p3(&ir), DIV, Violation);
    }
}

#[test]
fn divergent_loop_votes_use_the_active_literal() {
    for target in [PS, CS] {
        for (op, kind) in [
            ("WaveActiveAnyTrue", WaveIntrinsic::Any),
            ("WaveActiveAllTrue", WaveIntrinsic::All),
        ] {
            for input in [true, false] {
                let ir = dx(
                    target,
                    &format!(
                        "[loop]for(uint i=0;i<4;++i){{[branch]if(x>i) a+=x/uint({op}({input}));}}"
                    ),
                );
                assert!(ops(&ir).any(|i|matches!(i,IrOp::WaveOp{intrinsic:Some(k),args,..} if *k==kind && args==&[ValueRef::ConstBool{value:input}])));
                check(&p3(&ir), DIV, if input { Proven } else { Violation });
            }
        }
    }
}
#[test]
fn literal_idempotent_reductions_in_a_divergent_pixel_loop() {
    for op in [
        "WaveReadLaneFirst",
        "WaveActiveBitAnd",
        "WaveActiveBitOr",
        "WaveActiveMin",
        "WaveActiveMax",
    ] {
        let ir = dx(
            PS,
            &format!("[loop]for(uint i=0;i<4;++i){{[branch]if(x>i) a+=x/{op}(1u);}}"),
        );
        assert!(ops(&ir).any(|i| matches!(
            i,
            IrOp::WaveOp {
                intrinsic: Some(_),
                ..
            }
        )));
        check(&p3(&ir), DIV, Proven);
    }
}
#[test]
fn non_idempotent_sum_requires_wave_membership() {
    let ir = dx(CS, "a=x/uint(WaveActiveSum(1u)==1u);");
    assert!(ops(&ir).any(|i| matches!(
        i,
        IrOp::WaveOp {
            intrinsic: Some(WaveIntrinsic::Sum),
            ..
        }
    )));
    check(&p3(&ir), DIV, Violation);
    let ir = dx(
        PS,
        "[loop]for(uint i=0;i<4;++i){[branch]if(x>i) a+=x/WaveActiveSum(1u);}",
    );
    check(&p3(&ir), GAP, Unknown);
}
#[test]
fn bounded_vote_loop_separates_operand_taint_from_iteration_coverage() {
    for target in [PS, CS] {
        for (d, v) in [
            ("i+1", Proven),
            ("i-3", Violation),
            ("uint(WaveActiveAnyTrue(x+i>2))", Unknown),
        ] {
            let ir = dx(
                target,
                &format!("[loop]for(uint i=0;i<4 && WaveActiveAnyTrue(a>1);++i){{a+=x/({d});}}"),
            );
            counted(&ir, 4);
            let rows = p3(&ir);
            assert!(!rows.iter().any(|o| o.check_id == GAP), "{rows:?}");
            check(&rows, DIV, v);
            if v == Unknown {
                assert!(!rows.iter().any(|o| o.verdict() == Violation));
                let out = run_pass4_core_ir(&ir, &ir, None, &solver()).unwrap().0;
                assert!(out.iter().any(|o| o.verdict() == Unknown), "{out:?}");
            }
        }
    }
}
#[test]
fn combined_and_split_vote_latches_require_a_feasible_prefix() {
    for and in ["&", "&&"] {
        for (predicate, verdict) in [("a>1", Violation), ("i<2", Unknown)] {
            let ir=dx(PS,&format!("uint i=0;[loop]do{{a+=x/(i-3);++i;}}while((i<4) {and} WaveActiveAnyTrue({predicate}));"));
            counted(&ir, 4);
            let rows = p3(&ir);
            check(&rows, DIV, verdict);
            if verdict == Unknown {
                assert!(!rows.iter().any(|o| o.verdict() == Violation));
            }
        }
    }
}
#[test]
fn wgsl_unresolved_votes_do_not_mask_unrelated_safety() {
    let ir=sv_wgsl_frontend::lower_wgsl_to_core_ir(
        "enable subgroups; @group(0) @binding(0) var<storage,read_write> out:array<u32,4>; fn vote(x:u32)->bool{return subgroupAny(x>1u);} @compute @workgroup_size(4) fn main(@builtin(local_invocation_index) x:u32){out[x]=x/select(0u,1u,vote(x));}",
        Path::new("vote.wgsl"),&options()).unwrap();
    let rows = p3(&ir);
    check(&rows, OOB, Proven);
    check(&rows, DIV, Unknown);
}
const QUAD_ANY: &str = "float main(float4 p:SV_Position,float2 uv:TEXCOORD):SV_Target{
    uint v=asuint(p.x); uint q=v|QuadReadAcrossX(v)|QuadReadAcrossY(v)|QuadReadAcrossDiagonal(v);
    [branch] if(q!=0) return ddx(uv.x); return 0;}";
fn quad_any(ir: &CoreSsaIr) {
    let rows = p3(ir);
    check(&rows, QUAD, Proven);
    assert_eq!(rows.iter().filter(|o| o.check_id == QUAD).count(), 3);
    check(&run_pass2_core_ir(ir, &solver()).unwrap(), DDX, Proven);
}
#[test]
fn all_four_lanes_agree_on_derivative_control() {
    quad_any(&lower(&module(PS, QUAD_ANY)));
    let partial = QUAD_ANY.replace("|QuadReadAcrossDiagonal(v)", "");
    check(
        &run_pass2_core_ir(&lower(&module(PS, &partial)), &solver()).unwrap(),
        DDX,
        Violation,
    );
}
#[test]
fn exchange_involutions_and_diagonal_composition() {
    for target in [PS, CS] {
        for (value, expected) in [
            ("QuadReadAcrossX(QuadReadAcrossX(x))", "x"),
            (
                "QuadReadAcrossY(QuadReadAcrossX(x))",
                "QuadReadAcrossDiagonal(x)",
            ),
            (
                "QuadReadLaneAt(QuadReadAcrossX(x),2)",
                "QuadReadLaneAt(x,3)",
            ),
        ] {
            let ir = dx(target, &format!("a=x/uint({value}=={expected});"));
            let rows = p3(&ir);
            check(&rows, QUAD, Proven);
            check(&rows, DIV, Proven);
        }
    }
}
#[test]
fn pixel_exchange_requires_a_live_neighbor() {
    for body in [
        "[branch]if(p.x>0.5)return QuadReadAcrossX(p.x);return 0;",
        "if(p.x>0.5)discard;return QuadReadAcrossX(p.x);",
        "[branch]if(p.x>0.5)return QuadReadLaneAt(p.y,2);return 0;",
    ] {
        let ir = lower(&module(
            PS,
            &format!("float main(float4 p:SV_Position):SV_Target{{{body}}}"),
        ));
        check(&p3(&ir), QUAD, Violation);
    }
}
#[test]
fn quad_index_range_and_agreement() {
    for target in [PS, CS] {
        for (idx, v) in [
            ("2", Proven),
            ("4", Violation),
            ("x&3", Violation),
            ("WaveGetLaneIndex()&3", Violation),
        ] {
            let ir = dx(target, &format!("a=QuadReadLaneAt(x,{idx});"));
            check(&p3(&ir), QUAD, v);
        }
    }
}
#[test]
fn pixel_replay_handles_bounded_conversions_and_rejects_texture_data() {
    let ir=lower(&module(PS,"uint main(float4 p:SV_Position):SV_Target{return QuadReadAcrossY(uint(saturate(abs(p.x))*8));}"));
    check(&p3(&ir), QUAD, Proven);
    let ir=lower(&module(PS,"Texture2D<uint> t; uint main(float4 p:SV_Position):SV_Target{return QuadReadAcrossX(t.Load(int3(p.xy,0)));}"));
    check(&p3(&ir), GAP, Unknown);
}
#[test]
fn compute_partial_quad_is_unsupported() {
    let ir = lower(&module(
        CS,
        &shader(CS, "a=QuadReadAcrossY(x);").replace("numthreads(8", "numthreads(6"),
    ));
    check(&p3(&ir), GAP, Unknown);
}
#[test]
fn spirv_swaps_and_broadcasts() {
    quad_any(&spirv(PS, QUAD_ANY));
    for (idx, v) in [("2", Proven), ("4", Violation)] {
        let ir = spirv(PS, &shader(PS, &format!("a=QuadReadLaneAt(x,{idx});")));
        assert!(ops(&ir).any(|i|matches!(i,IrOp::WaveOp{intrinsic:Some(WaveIntrinsic::QuadReadLaneAt),args,..} if args.len()==2)));
        check(&p3(&ir), QUAD, v);
    }
    let ir=spirv(PS,"float main(float4 p:SV_Position):SV_Target{[branch]if(p.x>0.5)return QuadReadAcrossX(p.x);return 0;}");
    check(&p3(&ir), QUAD, Violation);
}

const SWITCH_LOOP: &str = "[loop]for(uint i=0;i<8;++i){ a+=i; [forcecase]switch(a){
    case 1:return a/(x|1); case 2:return x/(i+1); default:break;
}} a+=x/(a|1);";

#[test]
fn switch_exit_edges_have_distinct_predecessors() {
    let ir = dx(PS, SWITCH_LOOP);
    let split: Vec<_> = blocks(&ir)
        .iter()
        .filter(|b| b.id.starts_with("loop_exit_"))
        .collect();
    assert_eq!(split.len(), 2);
    let merge = blocks(&ir)
        .iter()
        .find(|b| b.id.starts_with("loop_merge_"))
        .unwrap();
    assert_eq!(merge.phis[0].incomings.len(), 3);
    for b in split {
        assert!(b.phis.is_empty() && b.instructions.is_empty());
        assert!(matches!(&b.terminator,IrTerminator::Branch{target} if *target==merge.id));
        assert!(merge.phis[0].incomings.iter().any(|i| i.block == b.id));
    }
    check(&p3(&ir), DIV, Proven);
}

#[test]
fn split_and_direct_edges_feed_one_exit_phi() {
    use sv_dxil_frontend::{DxilInst, LlvmValue};
    let compiled = module(PS, &shader(PS, SWITCH_LOOP));
    for bad in [false, true] {
        let mut m = compiled.clone();
        let f = m.functions.get_mut("main").unwrap();
        // Join the final latch edge with the second switch arm. The
        // original source of the split arm must supply the PHI operand.
        let (head, latch, exit) = f
            .blocks
            .iter()
            .find_map(|b| match &b.instructions.last()?.op {
                DxilOp::Switch {
                    default_bb, cases, ..
                } => Some((b.index, *default_bb, cases.iter().find(|(k, _)| *k == 2)?.1)),
                _ => None,
            })
            .unwrap();
        let (ty, zero, next) = f.blocks[head]
            .instructions
            .iter()
            .find_map(|i| {
                let DxilOp::Phi { ty, incomings } = &i.op else {
                    return None;
                };
                let z = incomings.iter().find(|(_, b)| *b == 0)?.0;
                matches!(f.local_values[z], LlvmValue::Constant { .. }).then(|| {
                    (
                        *ty,
                        z,
                        incomings.iter().find(|(_, b)| *b == latch).unwrap().0,
                    )
                })
            })
            .unwrap();
        let one = f.blocks[latch]
            .instructions
            .iter()
            .find_map(|i| match i.op {
                DxilOp::BinOp { rhs, .. } if i.val_id == Some(next) => Some(rhs),
                _ => None,
            })
            .unwrap();
        let DxilOp::CondBr { false_bb, .. } =
            &mut f.blocks[latch].instructions.last_mut().unwrap().op
        else {
            panic!()
        };
        *false_bb = exit;
        let id = f.local_values.len();
        f.local_values.push(LlvmValue::Inst {
            name: "joined".into(),
            ty,
        });
        let instructions = &mut f.blocks[exit].instructions;
        let div = instructions
            .iter_mut()
            .find(|i| matches!(i.op, DxilOp::BinOp { opcode: 3, .. }))
            .unwrap();
        let DxilOp::BinOp { rhs, .. } = &mut div.op else {
            panic!()
        };
        *rhs = id;
        instructions.insert(
            0,
            DxilInst {
                val_id: Some(id),
                result_ty: ty,
                debug_loc: None,
                op: DxilOp::Phi {
                    ty,
                    incomings: vec![(if bad { zero } else { one }, head), (next, latch)],
                },
            },
        );
        let ir = lower(&m);
        let merge = blocks(&ir)
            .iter()
            .find(|b| b.id.starts_with("loop_merge_"))
            .unwrap();
        assert_eq!(merge.phis.len(), 2);
        assert_eq!(merge.phis[1].incomings.len(), 3);
        assert!(merge.phis[1]
            .incomings
            .iter()
            .any(|i| i.value == ValueRef::const_u32(0)));
        let phi = &blocks(&ir)
            .iter()
            .find(|b| b.id == format!("bb{exit}"))
            .unwrap()
            .phis[0];
        assert_eq!(
            phi.incomings,
            [PhiIncoming {
                block: merge.id.clone(),
                value: ValueRef::ssa(&merge.phis[1].result)
            }]
        );
        check(&p3(&ir), DIV, if bad { Violation } else { Proven });
    }
}

#[test]
fn inner_dispatch_is_part_of_the_outer_region() {
    let ir = lower(&module(
        PS,
        "uint inner(uint x){ uint a=x;
        [loop]for(uint i=0;i<8;++i){a+=i;if(a==x+3) return a/(x|1);}return x/(a|1);}
        uint main(nointerpolation uint x:TEXCOORD):SV_Target{uint a=x;
        [loop]for(uint k=0;k<4;++k){a+=inner(x+k); if(a>12)return x/(a|1);}return a/(x|1);}",
    ));
    assert_eq!(
        blocks(&ir)
            .iter()
            .filter(|b| b.id.starts_with("loop_merge_"))
            .count(),
        2
    );
    assert_eq!(finite_bounds(&ir).len(), 2);
    check(&p3(&ir), DIV, Proven);
    let cross = dx(
        PS,
        "[loop] for(uint i=0;i<4;++i){
        [loop]for(uint j=0;j<8;++j){a+=x/(j+1); if(a==x+3)return a/(x|1);}
        a+=x/(i+1);}",
    );
    assert!(ops(&cross).any(|op| matches!(op,IrOp::Opaque{op_name,..} if op_name=="dxil.loop")));
    check(&p3(&cross), GAP, Unknown);
}

#[test]
fn guarded_countdown_accepts_exact_nonzero_predecessor() {
    for (init, max) in [("x", u32::MAX as usize), ("x&7", 7)] {
        let ir = dx(PS, &format!("[loop]for(uint i={init};i>0;--i) a+=x/i;"));
        counted(&ir, max);
        check(&p3(&ir), DIV, Proven);
    }
}

#[test]
fn signed_and_unsigned_last_and_next_live_out_values() {
    // Retain both live-outs even if the source optimizer would fold them.
    for (pred, start, step, limit, max, last, after) in [
        (CmpPred::SLt, 0, 3, 16, 6, 15, 18),
        (CmpPred::SLe, 0, 3, 15, 6, 15, 18),
        (CmpPred::SGt, 8, -3, -2, 4, -1, -4),
        (CmpPred::SGe, 8, -3, -1, 4, -1, -4),
        (CmpPred::UGt, 8, -2, 1, 4, 2, 0),
        (CmpPred::SGt, 0, -1, 2, 1, 0, -1),
    ] {
        let mut ir = dx(PS, "[loop]for(int i=8;i>1;--i) a+=x/uint(i|1);");
        let c = |x: i32| ValueRef::const_u32(x as u32);
        let b = header_mut(&mut ir);
        let Some(StructuredControl::LoopMerge { merge_block, .. }) = b.structured_control.clone()
        else {
            panic!()
        };
        let phi = b
            .phis
            .iter_mut()
            .find(|p| p.incomings.iter().any(|inc| inc.value == c(8)))
            .unwrap();
        let id = ValueRef::ssa(&phi.result);
        phi.incomings
            .iter_mut()
            .find(|inc| inc.block != b.id)
            .unwrap()
            .value = c(start);
        let next = phi
            .incomings
            .iter()
            .find(|inc| inc.block == b.id)
            .unwrap()
            .value
            .clone();
        let word = phi.ty.clone();
        for i in &mut b.instructions {
            if matches!(&next,ValueRef::Ssa{id} if i.result.as_ref()==Some(id)) {
                i.op = IrOp::ISub {
                    lhs: id.clone(),
                    rhs: c(-step),
                };
            }
            if let IrOp::ICmp { pred: p, rhs, .. } = &mut i.op {
                *p = pred;
                *rhs = c(limit);
            }
        }
        let entry = ir.functions.iter_mut().find(|f| f.is_entry).unwrap();
        let out = entry
            .blocks
            .iter_mut()
            .find(|b| b.id == merge_block)
            .unwrap();
        for (name, value, expected) in [("last", id, last), ("next", next, after)] {
            let test = |name: String, op, ty| IrInst {
                result: Some(name),
                ty: Some(ty),
                op,
                fp_flags: None,
                provenance_id: None,
            };
            out.instructions.push(test(
                format!("match_{name}"),
                IrOp::ICmp {
                    pred: CmpPred::Eq,
                    lhs: value,
                    rhs: c(expected),
                },
                IrType::Bool,
            ));
            out.instructions.push(test(
                format!("den_{name}"),
                IrOp::Select {
                    cond: ValueRef::ssa(format!("match_{name}")),
                    true_val: c(1),
                    false_val: c(0),
                },
                word.clone(),
            ));
            out.instructions.push(test(
                format!("test_{name}"),
                IrOp::UDiv {
                    lhs: c(1),
                    rhs: ValueRef::ssa(format!("den_{name}")),
                },
                word.clone(),
            ));
        }
        counted(&ir, max);
        let rows = p3(&ir);
        check(&rows, DIV, Proven);
        assert_eq!(rows.iter().filter(|o| o.check_id == DIV).count(), 3);
    }
}

#[test]
fn implicit_lod_is_quad_scoped_but_group_barriers_are_not() {
    let src = QUAD_ANY
        .replace(
            "float main",
            "Texture2D<float> t; SamplerState s; float main",
        )
        .replace("ddx(uv.x)", "t.Sample(s,uv)");
    let ir = lower(&module(PS, &src));
    check(
        &run_pass2_core_ir(&ir, &solver()).unwrap(),
        "pass2.implicit_lod_uniformity",
        Proven,
    );
    let ir = dx(
        CS,
        "if(QuadReadLaneAt(x,0)==0){ GroupMemoryBarrierWithGroupSync(); }",
    );
    check(
        &run_pass2_core_ir(&ir, &solver()).unwrap(),
        "pass2.barrier_uniformity",
        Violation,
    );
}

#[test]
fn unresolved_vote_taints_a_barrier_in_a_helper() {
    let ir=sv_wgsl_frontend::lower_wgsl_to_core_ir(
        "enable subgroups; fn vote(x:u32)->bool{return subgroupAny(x>1u);} @compute @workgroup_size(4) fn main(@builtin(local_invocation_index) x:u32){if vote(x){workgroupBarrier();}}",
        Path::new("barrier.wgsl"),&options()).unwrap();
    check(
        &run_pass2_core_ir(&ir, &solver()).unwrap(),
        "pass2.barrier_uniformity",
        Unknown,
    );
}

#[test]
fn vote_loop_preserves_pre_loop_discard_guard() {
    // A pixel discarded for x == 0 before a post-test vote loop cannot execute (i + 7u) / x on visit 0.
    let body = "uint main(nointerpolation uint x:TEXCOORD):SV_Target{
            GUARD
            uint a=x,i=0;
            [loop]do{ a+=(i+7u)/x; ++i; }while(i<4 && WaveActiveAnyTrue(a>1));
            return a;
        }";
    let guarded = lower(&module(PS, &body.replace("GUARD", "if(x==0u) discard;")));
    counted(&guarded, 4);
    check(&p3(&guarded), DIV, Proven);

    let unguarded = lower(&module(PS, &body.replace("GUARD", "")));
    counted(&unguarded, 4);
    check(&p3(&unguarded), DIV, Violation);

    // An in-loop discard after a hazard must never let VoteLoop retroactively mask that hazard.
    let in_loop_discard = lower(&module(
        PS,
        "uint main(nointerpolation uint x:TEXCOORD):SV_Target{
            uint a=x,i=0;
            [loop]while(i<4 && WaveActiveAnyTrue(a>1)){ a+=(i+7u)/x; discard; ++i; }
            return a;
        }",
    ));
    assert!(
        p3(&in_loop_discard)
            .iter()
            .filter(|o| o.check_id == DIV)
            .all(|o| o.verdict() != Proven),
        "in-loop discard after division must never prove division safe"
    );
}

#[test]
fn current_counter_equality_rejects_phi_moving_target() {
    let mut ir = dx(PS, "[loop]for(uint i=0;i<8;++i) a+=x/(i+1);");
    let b = header_mut(&mut ir);
    let extra_phi = b.phis[0].result.clone();
    let counter_phi = b
        .phis
        .iter()
        .find(|p| {
            p.incomings
                .iter()
                .any(|inc| inc.value == ValueRef::const_u32(0))
        })
        .unwrap()
        .result
        .clone();
    let moving_phi = if extra_phi != counter_phi {
        extra_phi
    } else {
        b.phis[1].result.clone()
    };
    for inst in &mut b.instructions {
        if let IrOp::ICmp { pred, lhs, rhs } = &mut inst.op {
            *pred = CmpPred::Ne;
            *lhs = ValueRef::ssa(&counter_phi);
            *rhs = ValueRef::ssa(&moving_phi);
        }
    }
    assert!(
        finite_bounds(&ir).is_empty(),
        "loop comparing counter against a moving header PHI must not be certified"
    );
}
