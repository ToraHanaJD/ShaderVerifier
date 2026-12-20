use std::path::Path;
use sv_ir::{CoreSsaIr, EngineFeatureFlags, Verdict};
use sv_passes::*;
use sv_smt::*;
use sv_spirv_frontend::{
    lower_spirv_to_core_ir, SourceMapResolver, SpirvLowerOptions, SpirvModuleView,
};
use sv_wgsl_frontend::{compile_godot_compute, lower_wgsl_to_core_ir};

const SAFE: &str = include_str!("../../../examples/wgsl/safe.wgsl");
const GODOT: &str = include_str!("../../../examples/godot/safe.glsl");
fn dispatcher() -> SolverDispatcher {
    SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        timeout_ms: 15000,
        smt_out_dir: std::env::var_os("SV_WGSL_EXPORT_DIR").map(Into::into),
        ..Default::default()
    })
}
fn lower(name: &str, src: &str) -> CoreSsaIr {
    let opts = SpirvLowerOptions {
        unit_id: name.into(),
        entry_name: None,
        fp_mode_override: None,
    };
    if name.ends_with(".wgsl") {
        return lower_wgsl_to_core_ir(src, Path::new(name), &opts).unwrap();
    }
    let v =
        SpirvModuleView::from_bytes(&compile_godot_compute(src, Path::new(name)).unwrap()).unwrap();
    lower_spirv_to_core_ir(&v, &SourceMapResolver::empty(v.sha256.clone()), &opts).unwrap()
}
fn negative(name: &str, src: &str, id: &str, lines: &[u32]) {
    let d = dispatcher();
    let ir = lower(name, src);
    let checks = if id.starts_with("pass2") {
        run_pass2_core_ir(&ir, &d)
    } else {
        run_pass3_core_ir(&ir, None, &d)
    }
    .unwrap();
    let bad = checks
        .iter()
        .find(|o| o.verdict() == Verdict::Violation && o.check_id == id)
        .unwrap_or_else(|| panic!("{name}: {checks:?}"));
    assert!(bad.query_sha256.is_some());
    let cx = bad.counterexample.as_ref().unwrap();
    for line in lines {
        assert!(
            bad.provenance
                .iter()
                .any(|p| p.file == name && p.line == *line && !p.mapping_missing),
            "{bad:?}"
        );
    }
    if id == "pass3.race.workgroup" {
        assert_ne!(cx["tid_x_a"], cx["tid_x_b"]);
        assert_eq!(cx["conflict_kind"], "write-read");
    }
}

#[test]
fn workgroup_exchange_is_safe_with_a_barrier() {
    let d = dispatcher();
    for (name, src) in [("ok.wgsl", SAFE), ("ok.glsl", GODOT)] {
        let ir = lower(name, src);
        let mut obs = run_pass1_core_ir(&ir, &d).unwrap().0;
        obs.extend(run_pass2_core_ir(&ir, &d).unwrap());
        obs.extend(run_pass3_core_ir(&ir, None, &d).unwrap());
        assert!(obs.iter().any(|o| o.check_id == "pass2.barrier_uniformity"));
        assert!(obs.iter().any(|o| o.check_id == "pass3.oob.workgroup"));
        assert!(
            obs.iter().all(|o| o.verdict() == Verdict::Proven),
            "{obs:?}"
        );
    }
}
#[test]
fn unchecked_workgroup_and_storage_are_solved() {
    negative(
        "oob.wgsl",
        include_str!("../../../examples/wgsl/oob.wgsl"),
        "pass3.oob.workgroup",
        &[6],
    );
    negative(
        "storage.wgsl",
        &SAFE.replace("output[i]", "output[i + 1u]"),
        "pass3.oob.buffer",
        &[8],
    );
    negative(
        "storage.glsl",
        &GODOT.replace("data[i]", "data[i + 1u]"),
        "pass3.oob.buffer",
        &[10],
    );
    negative(
        "oob.glsl",
        include_str!("../../../examples/godot/oob.glsl"),
        "pass3.oob.workgroup",
        &[8],
    );
}
#[test]
fn missing_barrier_produces_two_lane_witnesses() {
    negative(
        "race.wgsl",
        include_str!("../../../examples/wgsl/race.wgsl"),
        "pass3.race.workgroup",
        &[6, 7],
    );
    negative(
        "race.glsl",
        include_str!("../../../examples/godot/race.glsl"),
        "pass3.race.workgroup",
        &[8, 9],
    );
}
#[test]
fn divergent_barriers_in_both_languages() {
    negative(
        "barrier.wgsl",
        include_str!("../../../examples/wgsl/barrier.wgsl"),
        "pass2.barrier_uniformity",
        &[8],
    );
    negative(
        "barrier.glsl",
        &GODOT.replace("barrier();", "if (i < 4u) {\n        barrier();\n    }"),
        "pass2.barrier_uniformity",
        &[10],
    );
}
#[test]
fn divergent_derivative_and_implicit_lod() {
    negative(
        "derivative.wgsl",
        include_str!("../../../examples/wgsl/derivative.wgsl"),
        "pass2.derivative_uniformity",
        &[4],
    );
    negative(
        "sample.wgsl",
        include_str!("../../../examples/wgsl/sample.wgsl"),
        "pass2.implicit_lod_uniformity",
        &[6],
    );
}
#[test]
fn integer_and_floating_divisors_are_not_repaired() {
    negative(
        "idiv.wgsl",
        include_str!("../../../examples/wgsl/idiv.wgsl"),
        "pass3.domain.udiv",
        &[6],
    );
    negative(
        "fdiv.wgsl",
        include_str!("../../../examples/wgsl/fdiv.wgsl"),
        "pass3.domain.fdiv",
        &[3],
    );
    negative(
        "divide.glsl",
        &GODOT.replace("tile[i] = i;", "tile[i] = 1u / i;"),
        "pass3.domain.udiv",
        &[8],
    );
}
#[test]
fn clean_derivative_and_nonzero_divisors() {
    let d = dispatcher();
    for (name,src) in [("positive.wgsl","@fragment fn main(@location(0) uv:vec2<f32>)->@location(0) f32 {return dpdx(uv.x) / 2.0;}".to_string()),
        ("positive_int.wgsl",SAFE.replace("tile[i] = i;","tile[i] = 10u / (i + 1u);"))]{
        let ir=lower(name,&src);
        let mut obs=run_pass2_core_ir(&ir,&d).unwrap();
        obs.extend(run_pass3_core_ir(&ir,None,&d).unwrap());
        assert!(obs.iter().all(|o|o.verdict()==Verdict::Proven),"{obs:?}");
    }
}
#[test]
fn computed_storage_outputs_are_compared_by_address() {
    let src = SAFE.replace("tile[7u - i]", "i + 2u");
    let old = lower("lhs.wgsl", &src);
    let d = dispatcher();
    for (replacement, expected) in [("2u + i", Verdict::Proven), ("3u + i", Verdict::Violation)] {
        let new = lower("rhs.wgsl", &src.replace("i + 2u", replacement));
        let flags = EngineFeatureFlags {
            enable_sep_heap: true,
            ..Default::default()
        };
        let obs = run_pass4_core_ir_with_flags(&old, &new, None, &d, flags)
            .unwrap()
            .0;
        assert_eq!(
            Verdict::combine(&obs.iter().map(|o| o.verdict()).collect::<Vec<_>>()),
            expected,
            "{obs:?}"
        );
        assert!(obs.iter().any(|o| o
            .provenance
            .iter()
            .any(|p| p.file == "rhs.wgsl" && p.line == 8)));
    }
}
