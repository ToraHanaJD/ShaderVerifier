use sv_smt::*;

#[test]
fn persistent_solvers_reuse_workers_with_zero_cross_query_state_pollution() {
    reset_current_thread_workers();
    let disp = SolverDispatcher::discover(SolverConfig::default());
    assert!(disp.z3.available);
    assert!(disp.bitwuzla.available);
    assert!(disp.cvc5.available);

    for kind in [SolverKind::Z3, SolverKind::Bitwuzla, SolverKind::Cvc5] {
        // Query 1: Declare `polluted_sym` as BitVec 32 with contradictory assertions -> UNSAT
        let q1 = SmtQuerySpec::new(
            "iso_q1_pollute",
            "pass3",
            "test.isolation.q1",
            "iso_unit",
            vec![
                "(declare-const polluted_sym (_ BitVec 32))".into(),
                "(declare-const extra_guard (_ BitVec 32))".into(),
            ],
            vec![
                "(= polluted_sym #xdeadbeef)".into(),
                "(= extra_guard #x00000001)".into(),
                "(= polluted_sym #x00000000)".into(),
            ],
        );
        let out1 = disp.solve_on(&q1, kind, 10_000).unwrap();
        assert_eq!(
            out1.status,
            SolverStatus::Unsat,
            "q1 failed on {}",
            kind.as_str()
        );
        let pid1 = current_thread_worker_pid(kind)
            .expect("persistent worker should remain alive after normal query");

        // Query 2: Re-declare `polluted_sym` with an incompatible sort (Bool!) and assert it true.
        // If ANY state leaked from Query 1 (symbol table or assertions), this would fail or be UNSAT.
        let q2 = SmtQuerySpec::new(
            "iso_q2_clean",
            "pass3",
            "test.isolation.q2",
            "iso_unit",
            vec!["(declare-const polluted_sym Bool)".into()],
            vec!["polluted_sym".into()],
        );
        let out2 = disp.solve_on(&q2, kind, 10_000).unwrap();
        assert_eq!(
            out2.status,
            SolverStatus::Sat,
            "q2 failed on {}",
            kind.as_str()
        );
        assert_eq!(
            out2.model.get("polluted_sym").and_then(|v| v.as_bool()),
            Some(true),
            "q2 model corrupted on {}: {:?}",
            kind.as_str(),
            out2.model
        );
        let pid2 = current_thread_worker_pid(kind)
            .expect("persistent worker should remain alive after q2");
        assert_eq!(
            pid1,
            pid2,
            "solver {} should reuse the same persistent OS worker process across queries",
            kind.as_str()
        );

        // Query 3: Re-declare `polluted_sym` as Float32 and assert exact value 1.5f
        let q3 = SmtQuerySpec::new(
            "iso_q3_fp",
            "pass4",
            "test.isolation.q3",
            "iso_unit",
            vec!["(declare-const polluted_sym (_ FloatingPoint 8 24))".into()],
            vec!["(= polluted_sym ((_ to_fp 8 24) #x3fc00000))".into()],
        );
        let out3 = disp.solve_on(&q3, kind, 10_000).unwrap();
        assert_eq!(
            out3.status,
            SolverStatus::Sat,
            "q3 failed on {}",
            kind.as_str()
        );
        assert_eq!(
            out3.model.get("polluted_sym").and_then(|v| v.as_f32()),
            Some(1.5),
            "q3 model mismatch on {}: {:?}",
            kind.as_str(),
            out3.model
        );
        let pid3 = current_thread_worker_pid(kind)
            .expect("persistent worker should remain alive after q3");
        assert_eq!(pid1, pid3);
    }
}

#[test]
fn z3_timeout_kills_and_transparently_rebuilds_worker_with_new_pid() {
    reset_current_thread_workers();
    let disp = SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        ..Default::default()
    });
    assert!(disp.z3.available);

    let warmup = SmtQuerySpec::new(
        "warmup_q",
        "pass3",
        "test.rebuild.warmup",
        "rebuild_unit",
        vec!["(declare-const a (_ BitVec 8))".into()],
        vec!["(= a #x05)".into()],
    );
    let w_out = disp.solve_on(&warmup, SolverKind::Z3, 5_000).unwrap();
    assert_eq!(w_out.status, SolverStatus::Sat);
    let pid_before = current_thread_worker_pid(SolverKind::Z3).expect("active z3 worker");

    // Hard nonlinear BV+FP multiplication / division query with 1ms budget to force a genuine Z3 timeout
    let hard_timeout = SmtQuerySpec::new(
        "hard_timeout_q",
        "pass4",
        "test.rebuild.timeout",
        "rebuild_unit",
        vec![
            "(declare-const a (_ FloatingPoint 8 24))".into(),
            "(declare-const b (_ FloatingPoint 8 24))".into(),
            "(declare-const c (_ FloatingPoint 8 24))".into(),
            "(declare-const d (_ FloatingPoint 8 24))".into(),
        ],
        vec![
            "(not (fp.isNaN a))".into(),
            "(not (fp.isNaN b))".into(),
            "(not (fp.isNaN c))".into(),
            "(not (fp.isNaN d))".into(),
            "(= (fp.div RNE (fp.fma RNE a b c) (fp.add RNE d ((_ to_fp 8 24) #x3f800001))) (fp.sqrt RNE (fp.mul RNE (fp.add RNE a c) (fp.sub RNE b d))))".into(),
            "(distinct a b)".into(),
            "(distinct c d)".into(),
            "(fp.gt a ((_ to_fp 8 24) #x3f000000))".into(),
            "(fp.gt b ((_ to_fp 8 24) #x3f800000))".into(),
        ],
    );
    let t_out = disp.solve_on(&hard_timeout, SolverKind::Z3, 1).unwrap();
    assert_eq!(
        t_out.status,
        SolverStatus::Timeout,
        "expected Z3 timeout on 1ms nonlinear FP query, got {:?}",
        t_out
    );
    assert!(
        current_thread_worker_pid(SolverKind::Z3).is_none(),
        "timed-out Z3 worker must be killed and evicted from slot immediately"
    );

    // Next query must transparently rebuild a fresh Z3 worker with a strictly different PID and clean state!
    let recovery = SmtQuerySpec::new(
        "recovery_q",
        "pass3",
        "test.rebuild.recovery",
        "rebuild_unit",
        vec!["(declare-const a Bool)".into()],
        vec!["a".into()],
    );
    let r_out = disp.solve_on(&recovery, SolverKind::Z3, 5_000).unwrap();
    assert_eq!(r_out.status, SolverStatus::Sat);
    assert_eq!(r_out.model.get("a").and_then(|v| v.as_bool()), Some(true));
    let pid_after = current_thread_worker_pid(SolverKind::Z3).expect("rebuilt z3 worker");
    assert_ne!(
        pid_before, pid_after,
        "timeout must terminate old worker and transparently spawn a fresh worker process"
    );
}
