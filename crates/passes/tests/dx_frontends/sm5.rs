use super::*;
use sv_dxbc_frontend::{
    DxbcIndex, DxbcInstruction, DxbcOperand, DxbcOperandType as Kind, DxbcTgsmDecl, SelectionMode,
};

fn op(kind: Kind, reg: u32) -> DxbcOperand {
    DxbcOperand {
        op_type: kind,
        num_components: 1,
        selection: SelectionMode::Select1(0),
        indices: vec![DxbcIndex::Imm32(reg)],
        imm32: vec![],
        neg: false,
        abs: false,
        min_precision: 0,
    }
}
fn r(n: u32) -> DxbcOperand {
    op(Kind::Temp, n)
}
fn g() -> DxbcOperand {
    op(Kind::ThreadGroupSharedMemory, 0)
}
fn imm(value: u32) -> DxbcOperand {
    DxbcOperand {
        imm32: vec![value],
        indices: vec![],
        ..op(Kind::Immediate32, 0)
    }
}
fn i(code: u16, args: Vec<DxbcOperand>) -> DxbcInstruction {
    DxbcInstruction {
        index: 0,
        word_offset: 0,
        opcode: code,
        name: format!("sm5_{code}"),
        raw_token: 0,
        saturate: false,
        test_nonzero: true,
        precise_mask: 0,
        sync_flags: 0,
        operands: args,
        extra_words: vec![],
        has_min_precision: false,
    }
}
fn fixture(name: &str) -> Option<DxbcModule> {
    compile_fxc(name,"cs_5_0","RWStructuredBuffer<uint> dst:register(u0); [numthreads(1,1,1)] void main(uint tid:SV_GroupIndex){dst[tid]=tid;}")
}
fn install(m: &mut DxbcModule, mut ins: Vec<DxbcInstruction>, threads: u32, bytes: u32) {
    for (n, x) in ins.iter_mut().enumerate() {
        x.index = n;
        x.word_offset = n;
    }
    m.bytecode.instructions = ins;
    m.bytecode.num_threads = Some([threads, 1, 1]);
    m.bytecode.tgsm = std::collections::BTreeMap::from([(
        0,
        DxbcTgsmDecl {
            slot: 0,
            stride: None,
            count_or_bytes: bytes,
        },
    )]);
}
fn safety(m: &DxbcModule, sep: bool) -> (Vec<ObligationReceipt>, Vec<ObligationReceipt>) {
    let mut options = DxbcPassOptions::default();
    options.engine_flags.enable_sep_heap = sep;
    run_dxbc_safety(m, None, &options, &solver()).unwrap()
}
fn assert_value(ins: &mut Vec<DxbcInstruction>, reg: u32, expected: u32) {
    ins.extend([
        i(39, vec![r(7), r(reg), imm(expected)]),
        i(1, vec![r(7), r(7), imm(4)]),
        i(166, vec![g(), r(7), imm(0)]),
    ]);
}
fn shared_bounds(obs: &[ObligationReceipt]) -> Vec<Verdict> {
    obs.iter()
        .filter(|o| o.check_id == "pass3.dxbc.shared_bounds")
        .map(ObligationReceipt::verdict)
        .collect()
}

#[test]
fn dx_audit_switch_fallthrough_nested_break_and_loop_budget() {
    let Some(mut m) = fixture("dx_audit_switch") else {
        return;
    };
    for (sel, expected) in [(0, 7), (1, 6), (2, 4)] {
        // Default in the middle. A break in the inner loop must leave the switch active.
        let mut ins = vec![
            i(54, vec![r(0), imm(0)]),
            i(76, vec![imm(sel)]),
            i(6, vec![imm(0)]),
            i(30, vec![r(0), r(0), imm(1)]),
            i(10, vec![]),
            i(48, vec![]),
            i(30, vec![r(0), r(0), imm(2)]),
            i(2, vec![]),
            i(22, vec![]),
            i(6, vec![imm(2)]),
            i(30, vec![r(0), r(0), imm(4)]),
            i(23, vec![]),
        ];
        assert_value(&mut ins, 0, expected);
        ins.push(i(62, vec![]));
        install(&mut m, ins, 1, 4);
        assert_eq!(shared_bounds(&safety(&m, false).1), [Verdict::Proven]);
    }
    // Conditional branch with an unconditional breakc. Instructions following the branch
    // can run only for the other arm. A missing default must preserve the unmatched path.
    for (selector, expected) in [(0, 0), (1, 7), (2, 7)] {
        let mut ins = vec![
            i(54, vec![r(0), imm(7)]),
            i(76, vec![imm(selector)]),
            i(6, vec![imm(0)]),
            i(54, vec![r(0), imm(0)]),
            i(31, vec![imm(1)]),
            i(3, vec![imm(1)]),
            i(21, vec![]),
            i(54, vec![r(0), imm(42)]),
            i(23, vec![]),
        ];
        assert_value(&mut ins, 0, expected);
        ins.push(i(62, vec![]));
        install(&mut m, ins, 1, 4);
        assert_eq!(shared_bounds(&safety(&m, false).1), [Verdict::Proven]);
    }
    let ins = vec![
        i(54, vec![r(0), imm(0)]),
        i(48, vec![]),
        i(30, vec![r(0), r(0), imm(1)]),
        i(32, vec![r(1), r(0), imm(17)]),
        i(3, vec![r(1)]),
        i(166, vec![g(), imm(0), r(0)]),
        i(22, vec![]),
        i(166, vec![g(), imm(4), r(0)]),
        i(62, vec![]),
    ];
    install(&mut m, ins, 1, 4);
    let (p2, p3) = safety(&m, false);
    for obs in [p2, p3] {
        assert!(
            obs.iter().any(|o| o.verdict() == Verdict::Unknown),
            "{obs:?}"
        );
    }
}

#[test]
fn dx_audit_sm5_bit_ops_fold_and_symbolic_match_reference() {
    let Some(mut m) = fixture("dx_audit_bits") else {
        return;
    };
    for symbolic in [false, true] {
        let mut ins = vec![i(54, vec![r(6), imm(0)])];
        for (width, off, x) in [
            (0, 1, 0),
            (1, 0, 1),
            (31, 1, 0x80000000),
            (31, 4, u32::MAX),
            (33, 32, 0x87654321),
            (32, 33, u32::MAX),
        ] {
            let w = width & 31;
            let o = off & 31;
            let n = w.min(32 - o);
            let mask = (1u32 << n) - 1;
            let ext = (x >> o) & mask;
            let signed = if n > 0 && ext & (1 << (n - 1)) != 0 {
                ext | !mask
            } else {
                ext
            };
            let targ = if x as i32 >= 0 { x } else { !x };
            for (code, args, expected) in [
                (138, vec![width, off, x], ext),
                (139, vec![width, off, x], signed),
                (
                    140,
                    vec![width, off, x, 3],
                    (3 & !(mask << o)) | ((x & mask) << o),
                ),
                (134, vec![x], x.count_ones()),
                (141, vec![x], x.reverse_bits()),
                (
                    135,
                    vec![x],
                    if x == 0 { u32::MAX } else { x.leading_zeros() },
                ),
                (
                    136,
                    vec![x],
                    if x == 0 { u32::MAX } else { x.trailing_zeros() },
                ),
                (
                    137,
                    vec![x],
                    if targ == 0 {
                        u32::MAX
                    } else {
                        targ.leading_zeros()
                    },
                ),
            ] {
                let mut operands = vec![r(0)];
                for (k, v) in args.into_iter().enumerate() {
                    if symbolic {
                        let d = r(k as u32 + 1);
                        ins.push(i(
                            30,
                            vec![
                                d.clone(),
                                op(Kind::InputThreadIdInGroupFlattened, 0),
                                imm(v),
                            ],
                        ));
                        operands.push(d);
                    } else {
                        operands.push(imm(v));
                    }
                }
                ins.extend([
                    i(code, operands),
                    i(39, vec![r(1), r(0), imm(expected)]),
                    i(60, vec![r(6), r(6), r(1)]),
                ]);
            }
        }
        assert_value(&mut ins, 6, 0);
        ins.push(i(62, vec![]));
        install(&mut m, ins, 1, 4);
        assert_eq!(shared_bounds(&safety(&m, false).1), [Verdict::Proven]);
    }
}

#[test]
fn dx_audit_sm5_modifiers_and_binary16() {
    let Some(mut m) = fixture("dx_audit_mods") else {
        return;
    };
    for (bits, abs, neg, want) in [
        (0x3c00, false, true, -1.0f32),
        (0xbc00, true, true, -1.0),
        (1, false, false, 2.0f32.powi(-24)),
    ] {
        let mut src = imm(bits);
        src.abs = abs;
        src.neg = neg;
        let mut ins = vec![i(131, vec![r(0), src])];
        assert_value(&mut ins, 0, want.to_bits());
        install(&mut m, ins, 1, 4);
        assert_eq!(shared_bounds(&safety(&m, false).1), [Verdict::Proven]);
    }
    for n in [3u32, u32::MAX, 0x80000000] {
        let mut src = imm(n);
        src.abs = true;
        src.neg = true;
        let mut ins = vec![i(30, vec![r(0), src, imm(0)])];
        assert_value(&mut ins, 0, (n as i32).wrapping_abs().wrapping_neg() as u32);
        install(&mut m, ins, 1, 4);
        assert_eq!(shared_bounds(&safety(&m, false).1), [Verdict::Proven]);
    }
}

#[test]
fn dx_audit_sm5_ordered_fields_and_overlapping_writes() {
    let Some(mut m) = fixture("dx_audit_fields") else {
        return;
    };
    for sep in [false, true] {
        for (flags, different) in [(3, false), (3, true), (2, false), (1, false)] {
            let tid = op(Kind::InputThreadIdInGroupFlattened, 0);
            let mut barrier = i(190, vec![]);
            barrier.sync_flags = flags;
            let mut sync = i(190, vec![]);
            sync.sync_flags = 3;
            let mut ins = vec![
                i(31, vec![tid.clone()]),
                i(166, vec![g(), imm(0), imm(0)]),
                i(166, vec![g(), imm(4), imm(1)]),
                i(21, vec![]),
                barrier,
            ];
            if different {
                ins.push(i(41, vec![r(1), tid, imm(2)]));
            }
            let addr = if different { r(1) } else { imm(0) };
            ins.extend([
                i(165, vec![r(0), addr, g()]),
                i(31, vec![r(0)]),
                sync,
                i(21, vec![]),
                i(62, vec![]),
            ]);
            install(&mut m, ins, 2, 8);
            let (p2, _) = safety(&m, sep);
            let good = p2.iter().all(|o| o.verdict() == Verdict::Proven);
            assert_eq!(
                good,
                flags == 3 && !different,
                "sep={sep}, flags={flags}, different={different}: {p2:?}"
            );
        }
        // Unaligned starting offsets of two vector footprints need not be equal to overlap.
        let tid = op(Kind::InputThreadIdInGroupFlattened, 0);
        let mut dst = g();
        dst.selection = SelectionMode::Mask(3);
        let ins = vec![
            i(41, vec![r(0), tid, imm(2)]),
            i(166, vec![dst, r(0), imm(0)]),
            i(62, vec![]),
        ];
        install(&mut m, ins, 2, 16);
        let (_, p3) = safety(&m, sep);
        assert!(
            p3.iter().any(
                |o| o.check_id == "pass3.dxbc.shared_race" && o.verdict() == Verdict::Violation
            ),
            "{p3:?}"
        );
    }
}

#[test]
fn sm5_1_uniform_early_return_and_guarded_barrier_epochs() {
    // 1. Positive control (GpuFoliageIndirect CompactInstance pattern):
    //    Uniform cbuffer early-out followed by a counted ping-pong scan loop with GroupSync.
    //    All barriers are top-level & workgroup-uniform -> MUST advance epoch (0 false races!).
    let Some(uniform_scan) = compile_fxc(
        "sm5_1_uniform_scan",
        "cs_5_0",
        "cbuffer Params : register(b0) { float IsFirstFrame; }; \
         groupshared uint scan0[16]; \
         groupshared uint scan1[16]; \
         RWStructuredBuffer<uint> dst : register(u0); \
         [numthreads(16,1,1)] void main(uint tid : SV_GroupIndex) { \
             if (IsFirstFrame > 0.0f) return; \
             scan0[tid] = tid + 1u; \
             GroupMemoryBarrierWithGroupSync(); \
             [loop] for (uint passIdx = 0u; passIdx < 4u; ++passIdx) { \
                 uint stride = 1u << passIdx; \
                 uint safeSlot = (tid >= stride) ? (tid - stride) : 0u; \
                 [branch] if ((passIdx & 1u) == 0u) { \
                     uint curr = scan0[tid]; \
                     uint prev = (tid >= stride) ? scan0[safeSlot] : 0u; \
                     scan1[tid] = curr + prev; \
                 } else { \
                     uint curr = scan1[tid]; \
                     uint prev = (tid >= stride) ? scan1[safeSlot] : 0u; \
                     scan0[tid] = curr + prev; \
                 } \
                 GroupMemoryBarrierWithGroupSync(); \
             } \
             uint safePrev = (tid > 0u) ? (tid - 1u) : 0u; \
             dst[tid] = (tid == 0u) ? 0u : scan0[safePrev]; \
         }",
    ) else {
        return;
    };
    let (p2_pos, p3_pos) = safety(&uniform_scan, false);
    assert!(
        p2_pos.iter().all(|o| o.verdict() == Verdict::Proven),
        "uniform early-return + counted scan barriers must prove Pass 2: {p2_pos:?}"
    );
    assert!(
        p3_pos
            .iter()
            .filter(|o| o.check_id == "pass3.dxbc.shared_bounds"
                || o.check_id == "pass3.dxbc.shared_race")
            .all(|o| o.verdict() == Verdict::Proven)
            && p3_pos
                .iter()
                .any(|o| o.check_id == "pass3.dxbc.shared_race"),
        "uniform early-return ping-pong scan must prove all bounds & race checks: {p3_pos:?}"
    );

    // 2. Negative control 1: sync inside `if (uniform_cb)` MUST NOT advance epoch across endif!
    let cond_sync = compile_fxc(
        "sm5_1_cond_sync_race",
        "cs_5_0",
        "cbuffer Params : register(b0) { uint DoSync; }; \
         groupshared uint s[16]; \
         RWStructuredBuffer<uint> dst : register(u0); \
         [numthreads(16,1,1)] void main(uint tid : SV_GroupIndex) { \
             s[tid] = tid; \
             [branch] if (DoSync != 0u) { GroupMemoryBarrierWithGroupSync(); } \
             dst[tid] = s[tid ^ 1u]; \
         }",
    )
    .unwrap();
    let (_, p3_cond) = safety(&cond_sync, false);
    assert!(
        p3_cond
            .iter()
            .any(|o| o.check_id == "pass3.dxbc.shared_race" && o.verdict() == Verdict::Violation),
        "sync inside conditional uniform branch must NOT hide post-endif race when DoSync==0: {p3_cond:?}"
    );

    // 3. Negative control 2: uniform conditional break before sync inside loop MUST NOT hide post-loop race!
    let loop_break_sync = compile_fxc(
        "sm5_1_loop_break_sync_race",
        "cs_5_0",
        "cbuffer Params : register(b0) { uint EarlyBreak; }; \
         groupshared uint s[16]; \
         RWStructuredBuffer<uint> dst : register(u0); \
         [numthreads(16,1,1)] void main(uint tid : SV_GroupIndex) { \
             s[tid] = tid; \
             [loop] for (uint k = 0u; k < 2u; ++k) { \
                 if (EarlyBreak != 0u) break; \
                 GroupMemoryBarrierWithGroupSync(); \
             } \
             dst[tid] = s[tid ^ 1u]; \
         }",
    )
    .unwrap();
    let (_, p3_lbrk) = safety(&loop_break_sync, false);
    assert!(
        p3_lbrk
            .iter()
            .any(|o| o.check_id == "pass3.dxbc.shared_race" && o.verdict() == Verdict::Violation),
        "conditional break bypassing loop sync must NOT hide post-loop race: {p3_lbrk:?}"
    );

    // 4. Negative control 3: thread-divergent early return MUST NOT advance epoch and MUST flag divergence + race!
    //    Construct synthetic SM5 bytecode directly (FXC rejects literal divergent sync with X4026).
    let Some(mut div_ret) = fixture("sm5_1_divergent_ret_sync") else {
        return;
    };
    let tid = op(Kind::InputThreadIdInGroupFlattened, 0);
    let mut sync = i(190, vec![]);
    sync.sync_flags = 3;
    let mut if_tid_zero = i(31, vec![tid.clone()]);
    if_tid_zero.test_nonzero = false;
    let div_ins = vec![
        i(41, vec![r(0), tid.clone(), imm(2)]), // r0 = tid * 4
        i(166, vec![g(), r(0), tid.clone()]),   // g0[tid*4] = tid
        if_tid_zero,                            // if (tid == 0)
        i(62, vec![]),                          //   ret
        i(21, vec![]),                          // endif
        sync,                                   // sync_g_t (divergent -> MUST NOT advance epoch!)
        i(87, vec![r(1), tid, imm(1)]),         // r1 = tid ^ 1
        i(41, vec![r(1), r(1), imm(2)]),        // r1 = (tid ^ 1) * 4
        i(165, vec![r(2), r(1), g()]),          // r2 = g0[(tid ^ 1) * 4]
        i(62, vec![]),                          // ret
    ];
    install(&mut div_ret, div_ins, 4, 16);
    let (p2_div, p3_div) = safety(&div_ret, false);
    assert!(
        p2_div.iter().any(
            |o| o.check_id == "pass2.dxbc.uniform_control" && o.verdict() == Verdict::Violation
        ),
        "divergent early-return before sync must report Pass 2 VIOLATION: {p2_div:?}"
    );
    assert!(
        p3_div
            .iter()
            .any(|o| o.check_id == "pass3.dxbc.shared_race" && o.verdict() == Verdict::Violation),
        "divergent early-return before sync must still report Pass 3 shared_race VIOLATION: {p3_div:?}"
    );
}
