use crate::dag::{MathSiteInfo, SmtDag};
use crate::smt2::f32_to_f16_bits_rne;
use sv_ir::{ComparisonMode, ComparisonSpec};

fn normalized_format(format: &str) -> Option<(bool, u32)> {
    let signed = format.starts_with("SNORM");
    let digits = format.strip_prefix(if signed { "SNORM" } else { "UNORM" })?;
    let bits = match digits {
        "8" => 8,
        "10" if !signed => 10,
        "16" => 16,
        _ => return None,
    };
    Some((signed, bits))
}

/// Build SMT-LIB2 violation predicate (TRUE iff `a` and `b` violate `spec`).
pub fn build_fp_violation_smt2(
    a_node: &str,
    b_node: &str,
    width: u16,
    spec: &ComparisonSpec,
) -> String {
    let a_nan = format!("(fp.isNaN {a_node})");
    let b_nan = format!("(fp.isNaN {b_node})");
    let a_inf = format!("(fp.isInfinite {a_node})");
    let b_inf = format!("(fp.isInfinite {b_node})");
    let either_nan = format!("(or {a_nan} {b_nan})");
    let either_inf = format!("(or {a_inf} {b_inf})");

    let nan_viol = if spec.nan_rule == "canonical_equal" {
        format!("(distinct {a_nan} {b_nan})")
    } else {
        either_nan.clone()
    };

    let inf_viol = if spec.inf_rule == "exact_sign" {
        format!("(and {either_inf} (distinct {a_node} {b_node}))")
    } else {
        either_inf.clone()
    };

    let both_finite = format!("(and (not {either_nan}) (not {either_inf}))");

    let finite_viol = match spec.mode {
        ComparisonMode::BitExact => {
            if spec.signed_zero_rule == "ignore_sign" {
                format!("(not (fp.eq {a_node} {b_node}))")
            } else {
                format!("(distinct {a_node} {b_node})")
            }
        }
        ComparisonMode::StrictEpsilon => {
            let eps = spec.epsilon.unwrap_or(1e-5);
            let eps_lit = fp_lit(eps, width);
            let diff = format!("(fp.abs (fp.sub RNE {a_node} {b_node}))");
            format!("(not (fp.lt {diff} {eps_lit}))")
        }
        ComparisonMode::QuantizedCode => {
            let q = spec
                .quantization
                .as_deref()
                .unwrap_or("UNORM8")
                .to_ascii_uppercase();
            match normalized_format(&q) {
                Some((signed, bits)) => {
                    let wide = if width == 16 && bits == 16 { 32 } else { width };
                    let lo = fp_lit(if signed { -1.0 } else { 0.0 }, wide);
                    let hi = fp_lit(1.0, wide);
                    let scale = fp_lit(f64::from((1u32 << (bits - u32::from(signed))) - 1), wide);
                    let cast = if signed { "fp.to_sbv" } else { "fp.to_ubv" };
                    let encode = |x: &str| {
                        let x = if wide != width {
                            format!("((_ to_fp 8 24) RNE {x})")
                        } else {
                            x.into()
                        };
                        format!("((_ {cast} {bits}) RNE (fp.mul RNE (fp.min {hi} (fp.max {lo} {x})) {scale}))")
                    };
                    format!("(distinct {} {})", encode(a_node), encode(b_node))
                }
                None if q == "FP16" && width == 32 => {
                    let ha = format!("((_ to_fp 5 11) RNE {a_node})");
                    let hb = format!("((_ to_fp 5 11) RNE {b_node})");
                    format!("(distinct {ha} {hb})")
                }
                _ => format!("(distinct {a_node} {b_node})"),
            }
        }
    };

    let finite_viol = if spec.mode == ComparisonMode::StrictEpsilon
        && spec.signed_zero_rule != "ignore_sign"
    {
        format!("(or {finite_viol} (and (fp.isZero {a_node}) (fp.isZero {b_node}) (distinct {a_node} {b_node})))")
    } else {
        finite_viol
    };
    format!("(or {nan_viol} {inf_viol} (and {both_finite} {finite_viol}))")
}

pub fn fp_lit(val: f64, width: u16) -> String {
    match width {
        16 => format!("((_ to_fp 5 11) #x{:04x})", f32_to_f16_bits_rne(val as f32)),
        32 => format!("((_ to_fp 8 24) #x{:08x})", (val as f32).to_bits()),
        _ => format!("((_ to_fp 11 53) #x{:016x})", val.to_bits()),
    }
}

/// Exact hardware ULP / Lipschitz call-site envelopes.
#[derive(Debug, Clone, Default)]
pub struct EnvelopeInstantiation {
    pub assertions: Vec<String>,
    pub has_approx_envelope: bool,
}

pub fn instantiate_math_envelopes(_dag: &SmtDag, sites: &[MathSiteInfo]) -> EnvelopeInstantiation {
    let mut out = EnvelopeInstantiation::default();
    if sites.is_empty() {
        return out;
    }

    // Per-site domain/range axioms
    for site in sites {
        out.has_approx_envelope = true;
        let y = &site.value_node;
        let w = site.width;
        let zero = fp_lit(0.0, w);
        let one = fp_lit(1.0, w);
        let neg_one = fp_lit(-1.0, w);

        match site.op.as_str() {
            "rsqrt" => {
                if let Some(x) = site.args.first() {
                    // For x > 0 finite: y > 0 finite and |(1/sqrt(x)) - y| bounded by 2 ULP / exact sqrt relation
                    let sqrt_x = format!("(fp.sqrt RNE {x})");
                    let rcp_sqrt = format!("(fp.div RNE {one} {sqrt_x})");
                    // Relative error <= 2^-21 (conservative GPU rsqrt envelope ~ 1-2 ULP)
                    let rel = fp_lit(if w == 16 { 0.004 } else { 1e-6 }, w);
                    let pos_x = format!(
                        "(and (not (fp.isNaN {x})) (not (fp.isInfinite {x})) (fp.gt {x} {zero}))"
                    );
                    let bound = format!(
                        "(and (not (fp.isNaN {y})) (not (fp.isInfinite {y})) (fp.gt {y} {zero}) (fp.leq (fp.abs (fp.sub RNE {y} {rcp_sqrt})) (fp.mul RNE {rel} (fp.abs {rcp_sqrt}))))"
                    );
                    out.assertions.push(format!("(=> {pos_x} {bound})"));
                }
            }
            "rcp" => {
                if let Some(x) = site.args.first() {
                    let exact = format!("(fp.div RNE {one} {x})");
                    let rel = fp_lit(if w == 16 { 0.004 } else { 1e-6 }, w);
                    let nonzero = format!("(and (not (fp.isNaN {x})) (not (fp.isInfinite {x})) (not (fp.isZero {x})))");
                    let bound = format!(
                        "(and (not (fp.isNaN {y})) (fp.leq (fp.abs (fp.sub RNE {y} {exact})) (fp.max {} (fp.mul RNE {rel} (fp.abs {exact})))))",
                        fp_lit(1e-30, w)
                    );
                    out.assertions.push(format!(
                        "(=> (and {nonzero} (not (fp.isInfinite {exact}))) {bound})"
                    ));
                }
            }
            "sqrt" => {
                if let Some(x) = site.args.first() {
                    let exact = format!("(fp.sqrt RNE {x})");
                    out.assertions.push(format!("(= {y} {exact})"));
                }
            }
            "sin" | "cos" => {
                if let Some(x) = site.args.first() {
                    let finite_x = format!("(and (not (fp.isNaN {x})) (not (fp.isInfinite {x})))");
                    out.assertions.push(format!(
                        "(=> {finite_x} (and (not (fp.isNaN {y})) (fp.geq {y} {neg_one}) (fp.leq {y} {one})))"
                    ));
                    // Within one radian the sign is known, including the sign of a rounded zero.
                    if site.op == "sin" {
                        out.assertions.push(format!("(=> (and (fp.gt {x} {zero}) (fp.leq {x} {one})) (not (fp.isNegative {y})))"));
                        out.assertions.push(format!("(=> (and (fp.lt {x} {zero}) (fp.geq {x} {neg_one})) (fp.isNegative {y}))"));
                    } else {
                        out.assertions.push(format!("(=> (and (fp.geq {x} {neg_one}) (fp.leq {x} {one})) (not (fp.isNegative {y})))"));
                    }
                }
            }
            "exp2" => {
                if let Some(x) = site.args.first() {
                    let finite_x = format!("(and (not (fp.isNaN {x})) (not (fp.isInfinite {x})))");
                    out.assertions.push(format!(
                        "(=> {finite_x} (and (not (fp.isNaN {y})) (not (fp.isNegative {y}))))"
                    ));
                    // exp2(0) == 1 and sound upper magnitude caps
                    out.assertions
                        .push(format!("(=> (fp.eq {x} {zero}) (fp.eq {y} {one}))"));
                    for (hi_x, cap_y) in [(1.0f64, 2.0f64), (4.0, 16.0), (12.0, 4096.0)] {
                        let hx = fp_lit(hi_x, w);
                        let cy = fp_lit(cap_y, w);
                        out.assertions.push(format!(
                            "(=> (and {finite_x} (fp.leq {x} {hx})) (fp.leq {y} {cy}))"
                        ));
                    }
                }
            }
            "log2" => {
                if let Some(x) = site.args.first() {
                    let pos_x = format!(
                        "(and (not (fp.isNaN {x})) (not (fp.isInfinite {x})) (fp.gt {x} {zero}))"
                    );
                    out.assertions.push(format!(
                        "(=> {pos_x} (not (or (fp.isNaN {y}) (fp.isInfinite {y}))))"
                    ));
                    out.assertions
                        .push(format!("(=> (fp.eq {x} {one}) (fp.eq {y} {zero}))"));
                }
            }
            "pow" => {
                if let (Some(x), Some(e)) = (site.args.first(), site.args.get(1)) {
                    let domain = format!("(and (fp.gt {x} {zero}) (not (fp.isInfinite {x})) (not (fp.isNaN {e})) (not (fp.isInfinite {e})))");
                    out.assertions.push(format!(
                        "(=> {domain} (and (not (fp.isNaN {y})) (not (fp.isNegative {y}))))"
                    ));
                }
            }
            _ => {}
        }
    }

    // Pairwise call-site congruence & Lipschitz envelope for matching (op, width) across old/new
    for i in 0..sites.len() {
        for j in (i + 1)..sites.len() {
            let a = &sites[i];
            let b = &sites[j];
            if a.op != b.op || a.width != b.width || a.args.is_empty() || b.args.is_empty() {
                continue;
            }
            if a.op == "pow" && a.const_exp != b.const_exp {
                continue;
            }
            let x1 = &a.args[0];
            let x2 = &b.args[0];
            let y1 = &a.value_node;
            let y2 = &b.value_node;
            let w = a.width;
            // Same input -> identical output (same-hardware function consistency;
            // omitted for rsqrt for the 1-2 ULP envelope)
            if matches!(a.op.as_str(), "acos" | "asin" | "atan") {
                // Same-device determinism only on the modeled real domain.
                // In particular no congruence for NaNs or undefined inputs.
                let domain = if a.op == "atan" {
                    format!("(and (not (fp.isNaN {x1})) (not (fp.isInfinite {x1})))")
                } else {
                    format!("(fp.leq (fp.abs {x1}) {})", fp_lit(1.0, w))
                };
                out.assertions
                    .push(format!("(=> (and {domain} (= {x1} {x2})) (= {y1} {y2}))"));
                continue;
            }
            if a.op != "rsqrt" {
                if a.args.len() >= 2 && b.args.len() >= 2 {
                    let e1 = &a.args[1];
                    let e2 = &b.args[1];
                    out.assertions.push(format!(
                        "(=> (and (= {x1} {x2}) (= {e1} {e2})) (= {y1} {y2}))"
                    ));
                } else {
                    out.assertions
                        .push(format!("(=> (= {x1} {x2}) (= {y1} {y2}))"));
                }
            }
            // Lipschitz / ULP bound for nearby finite inputs on transcendental functions
            if w == 16 {
                continue;
            } // The following error pads are calibrated for binary32.
            match a.op.as_str() {
                "sin" | "cos" => {
                    // |sin(x1) - sin(x2)| <= |x1 - x2| + 2e-6 (Lipschitz constant L=1 + 2 ULP)
                    let dx = format!("(fp.abs (fp.sub RNE {x1} {x2}))");
                    let dy = format!("(fp.abs (fp.sub RNE {y1} {y2}))");
                    let ulp_pad = fp_lit(2.0e-6, w);
                    let fin = format!(
                        "(and (not (fp.isNaN {x1})) (not (fp.isInfinite {x1})) (not (fp.isNaN {x2})) (not (fp.isInfinite {x2})))"
                    );
                    out.assertions.push(format!(
                        "(=> {fin} (fp.leq {dy} (fp.add RNE {dx} {ulp_pad})))"
                    ));
                }
                "exp2" => {
                    // Sound local box [-1, 1]: |2^x1 - 2^x2| <= 2 * |x1 - x2| + 2e-5
                    let dx = format!("(fp.abs (fp.sub RNE {x1} {x2}))");
                    let dy = format!("(fp.abs (fp.sub RNE {y1} {y2}))");
                    let neg_one = fp_lit(-1.0, w);
                    let one = fp_lit(1.0, w);
                    let two = fp_lit(2.0, w);
                    let pad_box = fp_lit(2.0e-5, w);
                    let in_unit_box = format!(
                        "(and (fp.geq {x1} {neg_one}) (fp.leq {x1} {one}) (fp.geq {x2} {neg_one}) (fp.leq {x2} {one}))"
                    );
                    out.assertions.push(format!(
                        "(=> {in_unit_box} (fp.leq {dy} (fp.add RNE (fp.mul RNE {two} {dx}) {pad_box})))"
                    ));
                    // General bounded finite inputs: |2^x1 - 2^x2| <= ln(2) * max(y1, y2) * |x1 - x2| + 2e-5
                    let ln2 = fp_lit(std::f64::consts::LN_2, w);
                    let max_y = format!("(fp.max {y1} {y2})");
                    let bound = format!(
                        "(fp.add RNE (fp.mul RNE {ln2} (fp.mul RNE {max_y} {dx})) {pad_box})"
                    );
                    let fin = format!(
                        "(and (not (fp.isNaN {x1})) (not (fp.isInfinite {x1})) (not (fp.isNaN {x2})) (not (fp.isInfinite {x2})))"
                    );
                    out.assertions.push(format!("(=> (and {fin} (not (fp.isInfinite {y1})) (not (fp.isInfinite {y2}))) (fp.leq {dy} {bound}))"));
                }
                "pow" => {
                    if let Some(p) = a.const_exp {
                        // On x in [0, 1] and p >= 1: |x1^p - x2^p| <= p * |x1 - x2| + 4e-6
                        if p.is_finite() && p >= 1.0 {
                            let dx = format!("(fp.abs (fp.sub RNE {x1} {x2}))");
                            let dy = format!("(fp.abs (fp.sub RNE {y1} {y2}))");
                            let lip = fp_lit(p, w);
                            let pad = fp_lit(4.0e-6, w);
                            let zero = fp_lit(0.0, w);
                            let one = fp_lit(1.0, w);
                            let dom = format!(
                                "(and (fp.geq {x1} {zero}) (fp.leq {x1} {one}) (fp.geq {x2} {zero}) (fp.leq {x2} {one}))"
                            );
                            out.assertions.push(format!(
                                "(=> {dom} (fp.leq {dy} (fp.add RNE (fp.mul RNE {lip} {dx}) {pad})))"
                            ));
                        }
                    } else if a.args.len() >= 2 && b.args.len() >= 2 {
                        // Sound 2D Mean Value Theorem convex box [0.75, 1.125] x [7.0, 9.0]:
                        // sup |df/dx| = 9 * 1.125^8 = 23.092 < 24.0; sup |df/de| = ln(1.125) * 1.125^9 = 0.340 < 0.5
                        let e1 = &a.args[1];
                        let e2 = &b.args[1];
                        let dx = format!("(fp.abs (fp.sub RNE {x1} {x2}))");
                        let de = format!("(fp.abs (fp.sub RNE {e1} {e2}))");
                        let dy = format!("(fp.abs (fp.sub RNE {y1} {y2}))");
                        let x_lo = fp_lit(0.75, w);
                        let x_hi = fp_lit(1.125, w);
                        let e_lo = fp_lit(7.0, w);
                        let e_hi = fp_lit(9.0, w);
                        let lx = fp_lit(24.0, w);
                        let le = fp_lit(0.5, w);
                        let pad = fp_lit(3.0e-5, w);
                        let in_box = format!(
                            "(and (fp.geq {x1} {x_lo}) (fp.leq {x1} {x_hi}) (fp.geq {x2} {x_lo}) (fp.leq {x2} {x_hi}) (fp.geq {e1} {e_lo}) (fp.leq {e1} {e_hi}) (fp.geq {e2} {e_lo}) (fp.leq {e2} {e_hi}))"
                        );
                        let bound = format!(
                            "(fp.add RNE (fp.add RNE (fp.mul RNE {lx} {dx}) (fp.mul RNE {le} {de})) {pad})"
                        );
                        out.assertions
                            .push(format!("(=> {in_box} (fp.leq {dy} {bound}))"));
                    }
                }
                _ => {}
            }
        }
    }

    out
}

/// Correctly rounded binary32 `1.0 / sqrt(x)`.
pub fn rn_rsqrt32(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return 1.0 / x;
    }
    if x == f32::INFINITY {
        return 0.0;
    }
    let approx = (1.0f64 / f64::from(x).sqrt()) as f32;
    let near = approx.to_bits();
    // A binary32 significand is at most 24 bits. The exact midpoint product
    // x * mid^2 needs at most 74 bits, so a u128 compares it to one without double rounding.
    let unpack = |bits: u32| -> (u128, i32) {
        let exponent = ((bits >> 23) & 255) as i32;
        let frac = u128::from(bits & 0x7fffff);
        if exponent == 0 {
            (frac, -149)
        } else {
            (frac + (1 << 23), exponent - 150)
        }
    };
    let (sig, exp) = unpack(x.to_bits());
    for lo in [near - 1, near] {
        let (a, e) = unpack(lo);
        // The next float is exactly one ulp higher, including at a binade boundary.
        let mid = 2 * a + 1;
        let power = exp + 2 * (e - 1);
        let product = sig * mid * mid;
        let order = if power >= 0 {
            std::cmp::Ordering::Greater
        } else if -power >= 128 {
            std::cmp::Ordering::Less
        } else {
            product.cmp(&(1u128 << -power))
        };
        if order.is_eq() {
            return f32::from_bits(lo + (lo & 1));
        }
        if order.is_gt() {
            return f32::from_bits(lo);
        }
    }
    f32::from_bits(near + 1)
}

/// Evaluate concrete FP32/FP16 pair closeness against `ComparisonSpec`.
pub fn check_fp_pair_concrete(a: f32, b: f32, width: u16, spec: &ComparisonSpec) -> bool {
    if a.is_nan() || b.is_nan() {
        return spec.nan_rule == "canonical_equal" && a.is_nan() && b.is_nan();
    }
    if a.is_infinite() || b.is_infinite() {
        return spec.inf_rule == "exact_sign" && a == b;
    }
    match spec.mode {
        ComparisonMode::BitExact => {
            if spec.signed_zero_rule == "ignore_sign" {
                a == b
            } else if width == 16 {
                f32_to_f16_bits_rne(a) == f32_to_f16_bits_rne(b)
            } else {
                a.to_bits() == b.to_bits()
            }
        }
        ComparisonMode::StrictEpsilon => {
            let eps = spec.epsilon.unwrap_or(1e-5) as f32;
            if spec.signed_zero_rule != "ignore_sign"
                && a == 0.0
                && b == 0.0
                && a.to_bits() != b.to_bits()
            {
                return false;
            }
            let round = |v| {
                if width == 16 {
                    crate::f16_bits_to_f32(f32_to_f16_bits_rne(v))
                } else {
                    v
                }
            };
            round((a - b).abs()) < round(eps)
        }
        ComparisonMode::QuantizedCode => {
            let q = spec
                .quantization
                .as_deref()
                .unwrap_or("UNORM8")
                .to_ascii_uppercase();
            match normalized_format(&q) {
                Some((signed, bits)) => {
                    let scale = ((1u32 << (bits - u32::from(signed))) - 1) as f32;
                    let encode = |x: f32| {
                        let y = x.clamp(if signed { -1.0 } else { 0.0 }, 1.0) * scale;
                        let y = if width == 16 && bits < 16 {
                            crate::f16_bits_to_f32(f32_to_f16_bits_rne(y))
                        } else {
                            y
                        };
                        y.round_ties_even() as i32
                    };
                    encode(a) == encode(b)
                }
                None if q == "FP16" => f32_to_f16_bits_rne(a) == f32_to_f16_bits_rne(b),
                _ => a.to_bits() == b.to_bits(),
            }
        }
    }
}

/// Evaluate exact target reference math function for replay confirmation.
pub fn eval_reference_math_f32(op: &str, args: &[f32]) -> Option<f32> {
    let x = *args.first()?;
    match op {
        "sin" => Some(f64::from(x).sin() as f32),
        "cos" => Some(f64::from(x).cos() as f32),
        "tan" => Some(f64::from(x).tan() as f32),
        "exp2" => Some(f64::from(x).exp2() as f32),
        "log2" => Some(f64::from(x).log2() as f32),
        "sqrt" => Some(x.sqrt()),
        "rsqrt" if x.is_finite() && x > 0.0 => Some(rn_rsqrt32(x)),
        "rcp" => Some(1.0f32 / x),
        "pow" => {
            let y = *args.get(1)?;
            Some(f64::from(x).powf(f64::from(y)) as f32)
        }
        _ => None,
    }
}

/// Replay a SAT envelope witness at its actual DAG arguments. Pins are part of the
/// exported query. A refuted candidate is inconclusive for the full domain.
pub fn confirm_math_witness(
    dispatcher: &crate::SolverDispatcher,
    query: &crate::SmtQuerySpec,
    candidate: &crate::SolverOutcome,
    sites: &[MathSiteInfo],
    provenance: Vec<sv_ir::ProvenanceEntry>,
    operand_query: Option<&crate::SmtQuerySpec>,
) -> Result<crate::ObligationReceipt, crate::SmtError> {
    let evidence = |out: &crate::SolverOutcome, message: String| crate::ObligationEvidence {
        pass_id: query.pass_id.clone(),
        check_id: query.check_id.clone(),
        solver: out.solver.as_str().into(),
        solver_version: out.solver_version.clone(),
        execution_mode: out.execution_mode.clone(),
        logic: out.logic.clone(),
        query_sha256: Some(out.query_sha256.clone()),
        elapsed_ms: out.elapsed_ms,
        counterexample: None,
        provenance: provenance.clone(),
        detail: Some(message),
    };
    let mut pinned = query.clone();
    pinned.query_id.push_str("_concrete");
    let violation = pinned
        .assertions
        .pop()
        .ok_or_else(|| crate::SmtError::Dag("missing violation predicate".into()))?;
    let mut prefix = operand_query.cloned().unwrap_or_else(|| pinned.clone());
    let mut current = candidate.clone();
    for (i, site) in sites.iter().enumerate() {
        let args: Option<Vec<_>> = site
            .args
            .iter()
            .map(|n| current.model.get(n)?.as_f32())
            .collect();
        let Some(args) = args else {
            return Ok(
                evidence(&current, format!("missing concrete {} operands", site.op)).unknown(),
            );
        };
        let Some(result) = eval_reference_math_f32(&site.op, &args) else {
            return Ok(evidence(&current, format!("unmodeled concrete {}", site.op)).unknown());
        };
        for (node, value) in site
            .args
            .iter()
            .zip(args)
            .chain(std::iter::once((&site.value_node, result)))
        {
            let pin = format!("(= {node} {})", fp_lit(f64::from(value), site.width));
            prefix.assertions.push(pin.clone());
            pinned.assertions.push(pin);
        }
        let consistent = current
            .model
            .get(&site.value_node)
            .and_then(crate::SmtModelValue::as_f32)
            .is_some_and(|x| x.to_bits() == result.to_bits() || x.is_nan() && result.is_nan());
        if !consistent && i + 1 < sites.len() {
            // A downstream call must see the corrected upstream value, not the envelope model's value.
            prefix.query_id = format!("{}_prefix{i}", pinned.query_id);
            current = dispatcher.solve(&prefix)?;
            if current.status != crate::SolverStatus::Sat {
                let ev = evidence(
                    &current,
                    format!("concrete math prefix {i}: {:?}", current.status),
                );
                return Ok(match current.status {
                    crate::SolverStatus::Timeout => ev.timeout(),
                    crate::SolverStatus::Error => ev.tool_error(),
                    _ => ev.unknown(),
                });
            }
        }
    }
    pinned.assertions.push(violation);
    let out = dispatcher.solve(&pinned)?;
    let mut receipt = evidence(
        &out,
        format!(
            "concrete math replay {:?}; envelope query {}",
            out.status, candidate.query_sha256
        ),
    );
    Ok(match out.status {
        crate::SolverStatus::Sat => {
            receipt.counterexample =
                Some(crate::merge_counterexample_fields(&out, Default::default()));
            receipt.violation()
        }
        crate::SolverStatus::Timeout => receipt.timeout(),
        crate::SolverStatus::Error => receipt.tool_error(),
        _ => receipt.unknown(),
    })
}
