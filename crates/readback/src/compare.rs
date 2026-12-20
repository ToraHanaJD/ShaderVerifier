use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadbackComparisonKind {
    BitExact,
    StrictEpsilon,
    QuantizedCode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ReadbackQuantFormat {
    Unorm8,
    Snorm8,
    Unorm16,
    Fp16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadbackComparisonSpec {
    pub kind: ReadbackComparisonKind,
    pub epsilon: f64,
    pub quantization: Option<ReadbackQuantFormat>,
}

impl Default for ReadbackComparisonSpec {
    fn default() -> Self {
        Self {
            kind: ReadbackComparisonKind::BitExact,
            epsilon: 0.0,
            quantization: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadbackMismatch {
    pub word_index: usize,
    pub old_u32_hex: String,
    pub new_u32_hex: String,
    pub old_f32: Option<f32>,
    pub new_f32: Option<f32>,
    pub abs_diff: Option<f64>,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadbackCompareResult {
    pub matched: bool,
    pub compared_words: usize,
    pub mismatch_count: usize,
    pub max_abs_diff: f64,
    pub first_mismatch: Option<ReadbackMismatch>,
}

fn read_u32_le(bytes: &[u8], word_idx: usize) -> Option<u32> {
    let start = word_idx.checked_mul(4)?;
    let slice = bytes.get(start..start.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn quantize_unorm(v: f32, max_code: f64) -> Option<i64> {
    if v.is_nan() {
        return None;
    }
    let c = (v as f64).clamp(0.0, 1.0);
    Some((c * max_code).round() as i64)
}

fn quantize_snorm(v: f32, max_code: f64) -> Option<i64> {
    if v.is_nan() {
        return None;
    }
    let c = (v as f64).clamp(-1.0, 1.0);
    Some((c * max_code).round() as i64)
}

fn f32_to_fp16_bits_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return if mant != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let full_mant = mant | 0x0080_0000;
        let round_shift = shift + 13;
        let truncated = full_mant >> round_shift;
        let rem = full_mant & ((1u32 << round_shift) - 1);
        let half = 1u32 << (round_shift - 1);
        let inc = u32::from(rem > half || (rem == half && (truncated & 1) == 1));
        return sign | ((truncated + inc) as u16);
    }
    let h_exp = ((unbiased + 15) as u32) << 10;
    let h_mant = mant >> 13;
    let rem = mant & 0x1fff;
    let inc = u32::from(rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) == 1));
    sign | ((h_exp + h_mant + inc) as u16)
}

pub fn compare_readback_bytes(
    old_bytes: &[u8],
    new_bytes: &[u8],
    spec: &ReadbackComparisonSpec,
) -> ReadbackCompareResult {
    if old_bytes.len() != new_bytes.len() || !old_bytes.len().is_multiple_of(4) {
        return ReadbackCompareResult {
            matched: false,
            compared_words: 0,
            mismatch_count: 1,
            max_abs_diff: f64::INFINITY,
            first_mismatch: Some(ReadbackMismatch {
                word_index: 0,
                old_u32_hex: format!("len={}", old_bytes.len()),
                new_u32_hex: format!("len={}", new_bytes.len()),
                old_f32: None,
                new_f32: None,
                abs_diff: None,
                reason: "output byte length mismatch or non-4-byte-aligned buffer".to_string(),
            }),
        };
    }

    let words = old_bytes.len() / 4;
    let mut mismatch_count = 0usize;
    let mut max_abs_diff = 0.0f64;
    let mut first_mismatch: Option<ReadbackMismatch> = None;

    for i in 0..words {
        let (Some(ou), Some(nu)) = (read_u32_le(old_bytes, i), read_u32_le(new_bytes, i)) else {
            break;
        };
        let of = f32::from_bits(ou);
        let nf = f32::from_bits(nu);
        let finite_diff = if of.is_finite() && nf.is_finite() {
            Some(((of as f64) - (nf as f64)).abs())
        } else {
            None
        };
        if let Some(d) = finite_diff {
            if d > max_abs_diff {
                max_abs_diff = d;
            }
        }

        let fail_reason: Option<String> = match spec.kind {
            ReadbackComparisonKind::BitExact => {
                if ou == nu {
                    None
                } else {
                    Some("bit_exact word mismatch".to_string())
                }
            }
            ReadbackComparisonKind::StrictEpsilon => {
                if of.is_nan() && nf.is_nan() {
                    None
                } else if of.is_nan() || nf.is_nan() {
                    Some("strict_epsilon NaN divergence".to_string())
                } else if of.is_infinite() || nf.is_infinite() {
                    if of == nf {
                        None
                    } else {
                        Some("strict_epsilon infinity divergence".to_string())
                    }
                } else if let Some(d) = finite_diff {
                    if d <= spec.epsilon {
                        None
                    } else {
                        Some(format!("abs diff {d:.6e} > epsilon {:.6e}", spec.epsilon))
                    }
                } else {
                    Some("strict_epsilon non-finite mismatch".to_string())
                }
            }
            ReadbackComparisonKind::QuantizedCode => {
                let fmt = spec.quantization.unwrap_or(ReadbackQuantFormat::Unorm8);
                match fmt {
                    ReadbackQuantFormat::Unorm8 => {
                        if quantize_unorm(of, 255.0) == quantize_unorm(nf, 255.0) {
                            None
                        } else {
                            Some("UNORM8 quantized code mismatch".to_string())
                        }
                    }
                    ReadbackQuantFormat::Snorm8 => {
                        if quantize_snorm(of, 127.0) == quantize_snorm(nf, 127.0) {
                            None
                        } else {
                            Some("SNORM8 quantized code mismatch".to_string())
                        }
                    }
                    ReadbackQuantFormat::Unorm16 => {
                        if quantize_unorm(of, 65535.0) == quantize_unorm(nf, 65535.0) {
                            None
                        } else {
                            Some("UNORM16 quantized code mismatch".to_string())
                        }
                    }
                    ReadbackQuantFormat::Fp16 => {
                        if f32_to_fp16_bits_rne(of) == f32_to_fp16_bits_rne(nf) {
                            None
                        } else {
                            Some("FP16 quantized bit mismatch".to_string())
                        }
                    }
                }
            }
        };

        if let Some(reason) = fail_reason {
            mismatch_count += 1;
            if first_mismatch.is_none() {
                first_mismatch = Some(ReadbackMismatch {
                    word_index: i,
                    old_u32_hex: format!("0x{ou:08x}"),
                    new_u32_hex: format!("0x{nu:08x}"),
                    old_f32: of.is_finite().then_some(of),
                    new_f32: nf.is_finite().then_some(nf),
                    abs_diff: finite_diff,
                    reason,
                });
            }
        }
    }

    ReadbackCompareResult {
        matched: mismatch_count == 0,
        compared_words: words,
        mismatch_count,
        max_abs_diff,
        first_mismatch,
    }
}
