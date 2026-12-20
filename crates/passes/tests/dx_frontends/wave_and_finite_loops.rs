use super::*;

fn kernel(name: &str, body: &str, threads: u32) -> CoreSsaIr {
    let size = threads.max(20);
    let src=format!("RWByteAddressBuffer dst:register(u0); cbuffer Params:register(b0){{uint limit; uint base;}}; groupshared uint scratch[{size}]; [numthreads({threads},1,1)] void main(uint lane:SV_GroupIndex) {{{body}}}");
    let module = compile_dxc(name, "cs_6_6", &src, &["-O3"]).unwrap();
    let mut ir = lower(&module);
    ir.unit_id = name.into();
    ir
}

#[test]
fn dxc_wave_prefix_and_illegal_participation() {
    let ir = kernel(
        "wave_positive",
        r#"
        uint i=WaveGetLaneIndex();
        uint first=WaveReadLaneFirst(i);
        uint picked=WaveReadLaneAt(i+3,first);
        uint4 mask=WaveActiveBallot(i==31 || i==32);
        uint pop=WaveActiveCountBits(true);
        uint bits=WaveActiveBitOr(i) ^ WaveActiveBitXor(i) ^ WaveActiveBitAnd(i);
        dst.Store(lane*4,(bits+mask.x+mask.y+base)/(pop+(picked-first-3)));
    "#,
        64,
    );
    let ops: Vec<_> = ir
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter_map(|i| {
            if let IrOp::WaveOp { intrinsic, .. } = i.op {
                intrinsic
            } else {
                None
            }
        })
        .collect();
    use WaveIntrinsic::*;
    for op in [ReadFirst, ReadAt, Ballot, Count, And, Or, Xor] {
        assert!(ops.contains(&op), "{ops:?}");
    }
    assert_eq!(ir.execution_model.wave_size, None);
    let obs = run_pass3_core_ir(&ir, None, &solver()).unwrap();
    assert!(obs.iter().any(|o| o.check_id.ends_with("udiv")));
    assert!(
        obs.iter()
            .all(|o| matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven)),
        "{obs:?}"
    );
    for (name, body) in [
        (
            "wave_out",
            "dst.Store(lane*4,WaveReadLaneAt(WaveGetLaneIndex(),64));",
        ),
        (
            "wave_nonuniform",
            "dst.Store(lane*4,WaveReadLaneAt(lane,WaveGetLaneIndex()));",
        ),
        (
            "wave_masked",
            "if(WaveGetLaneIndex()!=0) dst.Store(lane*4,WaveReadLaneAt(lane,0));",
        ),
        (
            "wave_branch",
            "if(lane>base) dst.Store(lane*4,WaveActiveCountBits(true));",
        ),
    ] {
        let obs = run_pass3_core_ir(&kernel(name, body, 64), None, &solver()).unwrap();
        assert!(
            if name == "wave_branch" {
                obs.iter()
                    .all(|o| matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven))
            } else {
                obs.iter().any(|o| {
                    o.check_id == "pass3.wave.read_lane_at"
                        && o.verdict() == Verdict::Violation
                        && o.counterexample.is_some()
                })
            },
            "{name}: {obs:?}"
        );
    }
}

#[test]
fn dxc_finite_loops_do_not_drop_last_iteration_or_wrap() {
    for (name,body,expected) in [
        ("finite_safe","uint a=0; [loop] for(uint i=0;i<20;i++) a += base/(i+1); dst.Store(0,a);",true),
        ("finite_last","[loop] for(uint i=0;i<21;i++) scratch[i]=base+i; GroupMemoryBarrierWithGroupSync(); dst.Store(0,scratch[base%20]);",false),
        ("finite_divzero","uint a=0; [loop] for(uint i=0;i<20;i++) a += base/(19-i); dst.Store(0,a);",false),
        ("finite_wrap","uint a=0; [loop] for(uint i=0xfffffff0;i!=4;i++) a += base/i; dst.Store(0,a);",false),
    ]{
        let ir=kernel(name,body,1);
        let bounds=sv_passes::k_induction::finite_bounds(&ir);
        assert!(!bounds.is_empty(),"{name}: no finite certificate");
        let obs=run_pass3_core_ir(&ir,None,&solver()).unwrap();
        if expected {
            assert!(!obs.is_empty() && obs.iter().all(|o|matches!(o.verdict(),Verdict::Proven|Verdict::ConditionalProven)),"{name}: {obs:?}");
        } else {
            assert!(obs.iter().any(|o|o.verdict()==Verdict::Violation && o.counterexample.is_some()),"{name}: {obs:?}");
        }
    }
}

#[test]
fn dxc_cross_iteration_race_and_dynamic_bound() {
    // Each individual iteration writes disjoint addresses. Different
    // iterations collide before the first group fence.
    let ir=kernel("race_iter","uint bias=0; [loop] for(uint i=0;i<3;i++) scratch[i+lane]=base+i+bias; GroupMemoryBarrierWithGroupSync(); dst.Store(lane*4,scratch[base%4]);",2);
    let obs = run_pass3_core_ir(&ir, None, &solver()).unwrap();
    assert!(
        obs.iter()
            .any(|o| o.verdict() == Verdict::Violation && o.check_id.contains("race")),
        "{obs:?}"
    );
    let ir = kernel(
        "full_width_unit_step",
        "uint s=0;[loop] for(uint i=0;i<limit;i++) s+=base/(i+1);dst.Store(0,s);",
        1,
    );
    assert!(sv_passes::k_induction::finite_bounds(&ir)
        .values()
        .any(|&n| n == u32::MAX as usize));
    let obs = run_pass3_core_ir(&ir, None, &solver()).unwrap();
    assert!(obs.iter().any(|o| o.check_id.ends_with("udiv")));
    assert!(
        obs.iter()
            .all(|o| matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven)),
        "{obs:?}"
    );
    let ir = kernel(
        "full_width_last_bad",
        "uint s=0;[loop] for(uint i=0;i<limit;i++) s+=base/(limit-1-i);dst.Store(0,s);",
        1,
    );
    let obs = run_pass3_core_ir(&ir, None, &solver()).unwrap();
    assert!(
        obs.iter()
            .any(|o| o.verdict() == Verdict::Violation && o.counterexample.is_some()),
        "{obs:?}"
    );
    let ir = kernel(
        "no_dynamic_step_cut",
        "uint s=0; uint step=base|1u; [loop] for(uint i=0;i<limit;i+=step) s+=base/(i+1); dst.Store(0,s);",
        1,
    );
    assert!(sv_passes::k_induction::finite_bounds(&ir).is_empty());
    let obs = run_pass3_core_ir(&ir, None, &solver()).unwrap();
    assert!(
        obs.iter().any(|o| o.verdict() == Verdict::Unknown),
        "{obs:?}"
    );
}

#[test]
fn wave_reduction_never_advances_the_shared_memory_epoch() {
    let ir = kernel(
        "wave_is_not_group_sync",
        "scratch[lane]=base; uint n=WaveActiveCountBits(true); dst.Store(lane*4,scratch[0]+n);",
        64,
    );
    let obs = run_pass3_core_ir(&ir, None, &solver()).unwrap();
    assert!(
        obs.iter()
            .any(|o| o.verdict() == Verdict::Violation && o.check_id.contains("race")),
        "{obs:?}"
    );
}

#[test]
fn dxc_masked_trip_count_with_zero_bypass() {
    let ir = kernel(
        "mask_trip",
        "uint s=0; uint n=limit&31; [loop] for(uint i=0;i<n;i++) s+=base/(i+1); dst.Store(0,s);",
        1,
    );
    let bounds = sv_passes::k_induction::finite_bounds(&ir);
    assert!(bounds.values().any(|&n| n == 31), "{bounds:?}");
    let obs = run_pass3_core_ir(&ir, None, &solver()).unwrap();
    assert!(obs.iter().any(|o| o.check_id.ends_with("udiv")));
    assert!(
        obs.iter()
            .all(|o| matches!(o.verdict(), Verdict::Proven | Verdict::ConditionalProven)),
        "{obs:?}"
    );
}
