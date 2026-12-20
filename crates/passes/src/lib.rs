#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unreachable
    )
)]
pub mod barrier_perm;
pub mod capabilities;
pub mod pipeline_state;
pub mod variants;
pub use capabilities::{run_capability_checks, PsOutputSignature, ShaderCapabilityRequirements};
pub use pipeline_state::run_pipeline_state_checks;
pub use variants::*;
pub mod dxbc_passes;
pub mod dxil_equiv;
pub mod error;
pub mod frontier;
pub mod gles_passes;
pub mod k_induction;
pub mod msl_passes;
pub mod pass1_abi;
pub mod pass2_uniformity;
pub mod pass3_safety;
pub mod pass4_equiv;
pub mod sep_heap;
pub mod symexec;
pub mod symmetry;
pub mod wave;

pub use barrier_perm::{run_c2_barrier_permission_pass, BarrierPermPassOutput};
pub use dxbc_passes::{
    run_dxbc_safety, run_dxbc_safety_with_stats, run_pass1_dxbc, run_pass4_dxbc,
    run_pass4_dxbc_with_stats, DxbcPassOptions,
};
pub use dxil_equiv::{
    canonical_ps_input_map, execute_dxil_symbolic, execute_dxil_symbolic_with_flags,
    run_dxil_cs_equivalence, run_dxil_cs_equivalence_with_stats, run_dxil_output_assertion,
    run_dxil_output_assertion_with_flags, run_dxil_ps_mrt_equivalence,
    run_dxil_ps_mrt_equivalence_with_stats, CbvBindingMode, CbvBindingSpec, DxilEquivOptions,
    DxilOutputAssertion, MRT_LANES,
};
pub use error::PassError;
pub use gles_passes::{
    run_gles_safety, run_gles_safety_with_stats, run_pass1_gles, run_pass4_gles,
    run_pass4_gles_with_stats, GlesPassOptions,
};
pub use k_induction::{
    verify_pending_deep_loops_races, verify_pending_deep_loops_single_lane,
    verify_pending_deep_loops_uniformity, KInductionSingleLaneOutput, KInductionTwoLaneOutput,
};
pub use msl_passes::{
    run_msl_safety, run_msl_safety_with_stats, run_pass1_msl, run_pass4_msl,
    run_pass4_msl_with_stats, MslPassOptions,
};
pub use pass1_abi::{
    run_pass1_core_ir, run_pass1_core_ir_with_contract, run_pass1_dxil, run_pass1_dxil_with_tools,
};
pub use pass2_uniformity::{
    run_pass2_core_ir, run_pass2_core_ir_with_contract, run_pass2_core_ir_with_flags,
    run_pass2_core_ir_with_options,
};
pub use pass3_safety::{
    run_pass3_core_ir, run_pass3_core_ir_with_flags, run_pass3_core_ir_with_options, Pass3S2Output,
};
pub use pass4_equiv::{run_pass4_core_ir, run_pass4_core_ir_with_flags};
pub use sep_heap::{
    analyze_sym_offset, are_effects_independent, classify_spatial_relation, AccessSpan,
    EffectFootprint, HeapCell, HeapRegionId, HelperFootprintSummary, SepFrame, SepHeap,
    SpatialProbePoint, SpatialRelation, SymByteRange, SymOffset, ValFootprintMap,
};
pub use symexec::{CoreIrSymExec, ExecTrace, SymExecSliceTarget};
pub use symmetry::{
    apply_2safety_symmetry_breaking, coalesce_symmetric_shared_accesses,
    contract_mentions_thread_symbols, TwoSafetySymmetryContext,
};

/// Maps `f` over `items` on the calling thread when `items.len() <= 4` (reusing the caller's
/// already-warmed thread-local persistent solver worker without spawning redundant Rayon workers),
/// and fans out via `rayon` for larger batches (`items.len() > 4`).
pub(crate) fn try_map_indexed<T, R, E, F>(items: &[T], f: F) -> Result<Vec<R>, E>
where
    T: Sync,
    R: Send,
    E: Send,
    F: Fn(usize, &T) -> Result<R, E> + Sync + Send,
{
    if items.len() <= 4 {
        items
            .iter()
            .enumerate()
            .map(|(i, item)| f(i, item))
            .collect()
    } else {
        use rayon::prelude::*;
        let deadline = sv_smt::current_job_deadline();
        items
            .par_iter()
            .enumerate()
            .map(|(i, item)| {
                let _guard = sv_smt::enter_absolute_job_deadline(deadline);
                f(i, item)
            })
            .collect()
    }
}

#[cfg(test)]
mod deadline_tests {
    #[test]
    fn audit_indexed_tasks_inherit_and_release_the_callers_deadline() {
        use std::time::Duration;
        use sv_smt::{current_job_deadline, enter_job_deadline};
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let items = [0; 12];
        let results = pool.install(|| {
            let _guard = enter_job_deadline(Some(Duration::from_secs(60)));
            let expected = current_job_deadline();
            let first = std::sync::Barrier::new(2);
            let entered = std::sync::atomic::AtomicUsize::new(0);
            super::try_map_indexed(&items, |_, _| {
                if entered.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 2 {
                    first.wait();
                }
                Ok::<_, ()>(current_job_deadline() == expected)
            })
            .unwrap()
        });
        assert!(results.into_iter().all(|same| same));
        assert!(pool
            .broadcast(|_| current_job_deadline())
            .iter()
            .all(Option::is_none));
    }
}
