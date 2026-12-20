use super::*;

fn control(name: &str, src: &str, flag: &str) -> CoreSsaIr {
    let m = compile_dxc(name, "cs_6_6", src, &["-O3", "-D", &format!("{flag}=1")]).unwrap();
    let mut ir = lower(&m);
    ir.unit_id = name.into();
    ir
}
const LOOP: &str = include_str!("../../../../examples/sm66/induction.hlsl");
const WAVE: &str = include_str!("../../../../examples/sm66/wave.hlsl");
const HEAP: &str = include_str!("../../../../examples/sm66/bindless.hlsl");

fn snapshot() -> DomainContract {
    parse_and_validate_domain_contract(include_str!("../../../../examples/sm66/heap4.json"))
        .unwrap()
}

#[test]
fn snapshot_validation_and_conflicts() {
    let c = snapshot();
    let mut copy = c.clone();
    copy.resource_heap.as_mut().unwrap().generation += 1;
    assert!(merge_domain_contracts(&[c.clone(), copy]).is_err());
    assert!(merge_domain_contracts(&[c.clone(), c.clone()]).is_ok());
    for n in 0..5 {
        let mut d = c.clone();
        let s = &mut d.resource_heap.as_mut().unwrap().slots[1];
        match n {
            0 => s.slot = 0,
            1 => s.slot = 4,
            2 => s.element_stride = 0,
            3 => s.view_kind = DescriptorView::Sampler,
            _ => d.heap_mapping.push(d.heap_mapping[0].clone()),
        }
        assert!(validate_domain_contract(&d).is_err());
    }
    let old = parse_and_validate_domain_contract(
        r#"{"schema_version":"domain_contract.v1","contract_set_id":"old"}"#,
    )
    .unwrap();
    assert!(!serde_json::to_string(&old).unwrap().contains("heap"));
}

#[test]
fn universal_iteration_is_constant_size_and_checks_the_last_element() {
    let mut sizes = Vec::new();
    for (name, flag, max) in [("mask8", "SKIN", 255), ("mask10", "PACKED", 1023)] {
        let ir = control(name, LOOP, flag);
        assert!(sv_passes::k_induction::finite_bounds(&ir)
            .values()
            .any(|&n| n == max));
        let mut dag = SmtDag::new();
        let trace =
            sv_passes::symexec::CoreIrSymExec::execute_entry(&ir, &mut dag, "single", "", 16);
        assert!(trace.incomplete_control.is_empty(), "{trace:?}");
        assert_eq!(trace.domain_hazards.len(), 1);
        assert!(dag.len() < 500);
        sizes.push(dag.len());
    }
    assert!(sizes[0].abs_diff(sizes[1]) < 30, "{sizes:?}");
    let ir = control("last_byte", LOOP, "HEAP_LOOP");
    for (bytes, expected) in [
        (4092, Verdict::ConditionalProven),
        (4088, Verdict::Violation),
    ] {
        let mut dc = snapshot();
        dc.resource_heap.as_mut().unwrap().slots[0].byte_length = Some(bytes);
        let obs = run_pass3_core_ir(&ir, Some(&dc), &solver()).unwrap();
        let check = obs
            .iter()
            .find(|o| o.check_id == "pass3.bindless.address")
            .unwrap();
        assert_eq!(check.verdict(), expected, "{obs:?}");
        if bytes == 4088 {
            let model = check.counterexample.as_ref().unwrap();
            assert!(model
                .iter()
                .any(|(k, v)| k.starts_with("arbitrary_iteration") && *v == 1022));
        }
    }
}

#[test]
fn dxc_universal_negatives() {
    for flag in [
        "LAST",
        "EXIT_USE",
        "WRAP",
        "INTERFERENCE",
        "MATH",
        "LOG",
        "ACOS",
        "RSQRT",
    ] {
        let ir = control(flag, LOOP, flag);
        let obs = run_pass3_core_ir(&ir, None, &solver()).unwrap();
        if matches!(flag, "INTERFERENCE" | "WRAP") {
            assert!(
                obs.iter().any(|o| o.verdict() == Verdict::Unknown),
                "{flag} {obs:?}"
            );
        } else {
            assert!(
                obs.iter()
                    .any(|o| o.verdict() == Verdict::Violation && o.counterexample.is_some()),
                "{flag} {obs:?}"
            );
        }
    }
}

#[test]
fn dxc_reconvergence_and_divergence() {
    for flag in ["MASK", "JOIN", "VALID", "INVALID", "DIVERGENT", "OUTSIDE"] {
        let ir = control(flag, WAVE, flag);
        let obs = run_pass3_core_ir(&ir, None, &solver()).unwrap();
        if matches!(flag, "INVALID" | "DIVERGENT" | "OUTSIDE") {
            assert!(
                obs.iter().any(|o| o.check_id == "pass3.wave.read_lane_at"
                    && o.verdict() == Verdict::Violation
                    && o.counterexample.is_some()),
                "{flag} {obs:?}"
            );
        } else {
            assert!(
                !obs.is_empty() && obs.iter().all(|o| o.verdict() == Verdict::Proven),
                "{flag} {obs:?}"
            );
        }
    }
}

#[test]
fn dxc_bindless_uniformity_and_mapping() {
    let mut dc = snapshot();
    let check = |flag| {
        run_pass2_core_ir_with_contract(&control(flag, HEAP, flag), Some(&dc), &solver()).unwrap()
    };
    assert!(check("UNMARKED")
        .iter()
        .any(|o| o.check_id == "pass2.bindless.uniform_index"
            && o.verdict() == Verdict::Violation
            && o.counterexample.is_some()));
    assert!(check("MARKED")
        .iter()
        .all(|o| o.verdict() == Verdict::ConditionalProven));
    let lhs = control("old", HEAP, "OLD");
    let rhs = control("new", HEAP, "NEW");
    let compare = |dc: &DomainContract| {
        run_pass4_core_ir(&lhs, &rhs, Some(dc), &solver())
            .unwrap()
            .0
    };
    assert!(compare(&dc)
        .iter()
        .all(|o| o.verdict() == Verdict::ConditionalProven));
    let mut conflict = dc.clone();
    conflict.resource_heap.as_mut().unwrap().slots[2].allocation_id = "unrelated".into();
    assert!(compare(&conflict)
        .iter()
        .any(|o| o.verdict() == Verdict::Unknown));
    dc.heap_mapping.clear();
    assert!(compare(&dc).iter().any(|o| o.verdict() == Verdict::Unknown));
}
