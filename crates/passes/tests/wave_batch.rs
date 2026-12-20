use sv_ir::WaveIntrinsic::*;
use sv_passes::wave::WaveInstance;
use sv_smt::*;

fn differential(n: usize, lanes: &[usize]) {
    let mut dag = SmtDag::new();
    let disabled = dag.lit_bool(false);
    let mut active = vec![disabled; n];
    let mut predicate = vec![dag.lit_bool(true); n];
    for &lane in lanes {
        active[lane] = dag.declare_const(format!("a{lane}"), SmtSort::Bool);
        predicate[lane] = dag.declare_const(format!("p{lane}"), SmtSort::Bool);
    }
    let data: Vec<u32> = (0..n)
        .map(|i| match i {
            1 => 0x80000000,
            31 => 0x7fc01234,
            32 => 0xffc0abcd,
            _ => (i as u32).wrapping_mul(170019) + 17,
        })
        .collect();
    let vals: Vec<_> = data.iter().map(|&v| dag.lit_bv(u64::from(v), 32)).collect();
    let fp: Vec<_> = vals
        .iter()
        .map(|&v| dag.bitcast(v, SmtSort::Fp(32)))
        .collect();
    let site = WaveInstance {
        site: "differential",
        active: &active,
    };
    let first = site.encode(&mut dag, ReadFirst, &fp, &[]).unwrap();
    let bits = dag.float_bits(first.words[0], 32);
    let count = site.encode(&mut dag, Count, &predicate, &[]).unwrap();
    let ballot = site.encode(&mut dag, Ballot, &predicate, &[]).unwrap();
    let yes = dag.lit_bool(true);
    let all = site.encode(&mut dag, Count, &vec![yes; n], &[]).unwrap();
    let and = site.encode(&mut dag, And, &vals, &[]).unwrap();
    let or = site.encode(&mut dag, Or, &vals, &[]).unwrap();
    let xor = site.encode(&mut dag, Xor, &vals, &[]).unwrap();
    let target = vec![dag.lit_bv(1, 32); n];
    let at = site.encode(&mut dag, ReadAt, &vals, &target).unwrap();
    let bad = vec![dag.lit_bv(n as u64, 32); n];
    let invalid = site.encode(&mut dag, ReadAt, &vals, &bad).unwrap();
    let varying: Vec<_> = (0..n).map(|i| dag.lit_bv(i as u64, 32)).collect();
    let divergent = site.encode(&mut dag, ReadAt, &vals, &varying).unwrap();
    // Replay if (p) ... else ... with a discard in the else arm.
    // The count on the true arm sees only taken lanes. The join sees
    // both surviving arms, including lanes that never visited the true arm.
    let mut branch = Vec::new();
    let mut joined = Vec::new();
    for (lane, (&a, &p)) in active.iter().zip(&predicate).enumerate() {
        let then = dag.define(
            "then",
            SmtSort::Bool,
            format!("(and {} {})", dag.name(a), dag.name(p)),
            vec![a, p],
        );
        let other = dag.define(
            "else",
            SmtSort::Bool,
            format!("(and {} (not {}) {})", dag.name(a), dag.name(p), lane != 0),
            vec![a, p],
        );
        branch.push(then);
        joined.push(dag.define(
            "join",
            SmtSort::Bool,
            format!("(or {} {})", dag.name(then), dag.name(other)),
            vec![then, other],
        ));
    }
    let then_site = WaveInstance {
        site: "true arm",
        active: &branch,
    };
    let join_site = WaveInstance {
        site: "merge",
        active: &joined,
    };
    let then_count = then_site
        .encode(&mut dag, Count, &vec![yes; n], &[])
        .unwrap();
    let join_first = join_site.encode(&mut dag, ReadFirst, &vals, &[]).unwrap();
    let join_mask = join_site
        .encode(&mut dag, Ballot, &vec![yes; n], &[])
        .unwrap();
    let mut roots = vec![
        then_count.words[0],
        then_count.valid,
        join_first.valid,
        join_first.words[0],
        bits,
        first.valid,
        count.words[0],
        all.words[0],
        and.words[0],
        or.words[0],
        xor.words[0],
        at.valid,
        at.words[0],
        invalid.valid,
        divergent.valid,
    ];
    roots.extend(&ballot.words);
    roots.extend(&join_mask.words);
    let slice = dag.collect_slice(&roots);
    assert!(slice.opaque_refs.is_empty());
    let neq = |id, v: u32| format!("(distinct {} #x{v:08x})", dag.name(id));
    let mut fail = vec![dag.name(invalid.valid).to_string()];
    // Independent scalar interpreter. Every combination of input predicates
    // and participation is checked, including empty and singleton masks.
    for a in 0..(1usize << lanes.len()) {
        let participants: Vec<_> = lanes
            .iter()
            .enumerate()
            .filter(|(i, _)| a >> i & 1 != 0)
            .map(|(_, &v)| v)
            .collect();
        let inputs = |p: &str, v: usize| {
            lanes
                .iter()
                .enumerate()
                .map(|(i, l)| format!("(= {p}{l} {})", v >> i & 1 != 0))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut mismatches = vec![
            format!("(distinct {} {})", dag.name(first.valid), a != 0),
            format!(
                "(distinct {} {})",
                dag.name(divergent.valid),
                participants.len() == 1
            ),
            format!(
                "(distinct {} {})",
                dag.name(at.valid),
                participants.contains(&1)
            ),
        ];
        if participants.contains(&1) {
            mismatches.push(neq(at.words[0], data[1]));
        }
        if let Some(&lowest) = participants.first() {
            mismatches.push(neq(bits, data[lowest]));
            mismatches.push(neq(all.words[0], participants.len() as u32));
            let words = participants.iter().map(|&l| data[l]);
            mismatches.push(neq(
                and.words[0],
                words.clone().reduce(|a, b| a & b).unwrap(),
            ));
            mismatches.push(neq(
                or.words[0],
                words.clone().reduce(|a, b| a | b).unwrap(),
            ));
            mismatches.push(neq(xor.words[0], words.reduce(|a, b| a ^ b).unwrap()));
            for p in 0..(1usize << lanes.len()) {
                let mut ballot_ref = [0u32; 4];
                for (i, &lane) in lanes.iter().enumerate() {
                    if (a & p) >> i & 1 != 0 {
                        ballot_ref[lane / 32] |= 1 << (lane % 32);
                    }
                }
                let mut tests = vec![neq(count.words[0], (a & p).count_ones())];
                tests.push(neq(then_count.words[0], (a & p).count_ones()));
                tests.push(format!(
                    "(distinct {} {})",
                    dag.name(then_count.valid),
                    a & p != 0
                ));
                let mut after = [0u32; 4];
                let mut first_survivor = None;
                for (bit, &lane) in lanes.iter().enumerate() {
                    if a >> bit & 1 == 1 && (lane != 0 || p >> bit & 1 == 1) {
                        first_survivor.get_or_insert(lane);
                        after[lane / 32] |= 1 << (lane % 32);
                    }
                }
                tests.push(format!(
                    "(distinct {} {})",
                    dag.name(join_first.valid),
                    first_survivor.is_some()
                ));
                if let Some(lane) = first_survivor {
                    tests.push(neq(join_first.words[0], data[lane]));
                }
                tests.extend(join_mask.words.iter().zip(after).map(|(&id, v)| neq(id, v)));
                tests.extend(
                    ballot
                        .words
                        .iter()
                        .zip(ballot_ref)
                        .map(|(&id, v)| neq(id, v)),
                );
                mismatches.push(format!("(and {} (or {}))", inputs("p", p), tests.join(" ")));
            }
        }
        fail.push(format!(
            "(and {} (or {}))",
            inputs("a", a),
            mismatches.join(" ")
        ));
    }
    let mut assertions = slice.assertions;
    assertions.push(format!("(or {})", fail.join(" ")));
    let q = SmtQuerySpec::new(
        format!("wave{n}"),
        "pass3",
        "wave.diff",
        "batch2",
        slice.declarations,
        assertions,
    );
    let solver = SolverDispatcher::discover(SolverConfig {
        choice: SolverChoice::Z3,
        smt_out_dir: std::env::var_os("SV_DX_EXPORT_DIR").map(Into::into),
        ..Default::default()
    });
    let out = solver.solve_on(&q, SolverKind::Z3, 30000).unwrap();
    assert_eq!(out.status, SolverStatus::Unsat, "{out:?}");
}

#[test]
fn exhaustive_mask_and_predicate_32() {
    differential(32, &[0, 1, 9, 31]);
}

#[test]
fn exhaustive_mask_and_predicate_64() {
    differential(64, &[0, 1, 31, 32, 63]);
}
