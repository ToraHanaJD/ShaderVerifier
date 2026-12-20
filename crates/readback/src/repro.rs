//! Project a counterexample onto the bindings supported by the readback helper.
//! The projection carries no proof authority. Only a readback receipt records a run.
use crate::{
    sha256_bytes, sha256_file, ReadbackError, ReadbackMode, ReadbackRequest, ReadbackVerdict,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

pub const READBACK_REPRO_PLAN_SCHEMA: &str = "readback_repro_plan.v1";
const MAX_CBV_BYTES: usize = 65_536;
// Bound sparse witness allocations before multiplying the word index by four.
const MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_DISPATCH: u32 = 65_535;

type Result<T> = std::result::Result<T, ReadbackError>;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "target", rename_all = "snake_case", deny_unknown_fields)]
pub enum MappedSymbolEntry {
    Cbv { byte_offset: usize, bits: u32 },
    Input { byte_offset: usize, bits: u32 },
    Thread { axis: usize, coordinate: u32 },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ReproReadbackPlan {
    pub schema_version: String,
    pub source_receipt_sha256: String,
    pub unit_id: String,
    pub check_id: String,
    pub mode: ReadbackMode,
    pub old_shader_sha256: String,
    pub new_shader_sha256: String,
    pub dispatch: [u32; 3],
    pub output_bytes: u32,
    pub width: u32,
    pub height: u32,
    pub cbv_bytes_len: usize,
    pub cbv_sha256: Option<String>,
    pub input_bytes_len: usize,
    pub input_sha256: Option<String>,
    pub mapped_symbols: BTreeMap<String, MappedSymbolEntry>,
    pub unmapped_symbols: Vec<String>,
    pub executed: bool,
    pub readback_receipt_sha256: Option<String>,
    pub readback_verdict: Option<ReadbackVerdict>,
}

#[derive(Debug)]
pub struct SynthesizedRepro {
    pub plan: ReproReadbackPlan,
    pub cbv: Vec<u8>,
    pub input: Vec<u8>,
}

// Deserialize only the evidence needed here, without constructing a proof token.
#[derive(Deserialize)]
struct Source {
    schema_version: String,
    verdict: Option<String>,
    unit_id: String,
    #[serde(default)]
    inputs: Inputs,
    obligations: Vec<Obligation>,
}

#[derive(Default, Deserialize)]
struct Inputs {
    #[serde(default)]
    extra_artifacts: Digests,
    #[serde(flatten)]
    direct: Digests,
}

#[derive(Default, Deserialize)]
struct Digests {
    dxil_sha256: Option<String>,
    compare_dxil_sha256: Option<String>,
    dxbc_sha256: Option<String>,
    compare_dxbc_sha256: Option<String>,
    spv_sha256: Option<String>,
    compare_spv_sha256: Option<String>,
    input_sha256: Option<String>,
    compare_input_sha256: Option<String>,
}

impl Digests {
    fn check(&self, old: &str, new: &str) -> Result<()> {
        for (name, expected, actual) in [
            ("dxil_sha256", &self.dxil_sha256, old),
            ("compare_dxil_sha256", &self.compare_dxil_sha256, new),
            ("dxbc_sha256", &self.dxbc_sha256, old),
            ("compare_dxbc_sha256", &self.compare_dxbc_sha256, new),
            ("spv_sha256", &self.spv_sha256, old),
            ("compare_spv_sha256", &self.compare_spv_sha256, new),
            ("input_sha256", &self.input_sha256, old),
            ("compare_input_sha256", &self.compare_input_sha256, new),
        ] {
            if expected
                .as_ref()
                .is_some_and(|s| !s.eq_ignore_ascii_case(actual))
            {
                return Err(ReadbackError::Protocol(format!(
                    "shader digest mismatch for {name}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct Obligation {
    check_id: String,
    verdict: String,
    counterexample: Option<Witness>,
}

struct Witness(BTreeMap<String, Value>);

impl<'de> Deserialize<'de> for Witness {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Witness;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a counterexample with distinct names")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Witness, A::Error> {
                let mut words = BTreeMap::new();
                while let Some((key, value)) = map.next_entry()? {
                    if words.insert(key, value).is_some() {
                        return Err(serde::de::Error::custom("duplicate counterexample symbol"));
                    }
                }
                Ok(Witness(words))
            }
        }
        d.deserialize_map(Visitor)
    }
}

impl Source {
    fn select(&self, id: Option<&str>) -> Result<(&str, &Witness)> {
        if self.schema_version != sv_ir::EVIDENCE_RECEIPT_SCHEMA_VERSION
            || self.unit_id.trim().is_empty()
        {
            return Err(ReadbackError::Protocol(
                "expected evidence_receipt.v1 with unit_id".into(),
            ));
        }
        if matches!(
            self.verdict.as_deref(),
            Some("PROVEN" | "CONDITIONAL_PROVEN")
        ) {
            return Err(ReadbackError::Protocol(
                "a proven receipt cannot supply a violation".into(),
            ));
        }
        let mut candidates = self
            .obligations
            .iter()
            .filter(|o| id.is_none_or(|i| o.check_id == i));
        if id.is_some() && candidates.clone().nth(1).is_some() {
            return Err(ReadbackError::Protocol("ambiguous check_id".into()));
        }
        candidates
            .find_map(|ob| {
                let w = ob.counterexample.as_ref()?;
                (ob.verdict == "VIOLATION" && !ob.check_id.trim().is_empty() && !w.0.is_empty())
                    .then_some((ob.check_id.as_str(), w))
            })
            .ok_or_else(|| {
                ReadbackError::Protocol(
                    "no matching VIOLATION with a non-empty counterexample".into(),
                )
            })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    Cbv(usize),
    Input(usize),
    Thread(usize),
}

fn slot(symbol: &str, mode: ReadbackMode) -> Result<Option<Slot>> {
    use Slot::*;
    let invalid = || ReadbackError::Protocol(format!("invalid or oversized index in {symbol}"));
    let number = |s: &str| {
        if !s.bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid());
        }
        s.parse::<usize>().map_err(|_| invalid())
    };
    let lane = |row: &str, component: usize| {
        number(row)?
            .checked_mul(4)
            .and_then(|base| base.checked_add(component))
            .ok_or_else(invalid)
    };
    let axis = |s: &str| {
        ["x", "y", "z", "w"]
            .iter()
            .position(|v| *v == s)
            .ok_or_else(invalid)
    };
    let component = |s: &str| match s.as_bytes() {
        [b'f' | b'u' | b'i' | b'c', c @ b'0'..=b'3'] => Ok(usize::from(c - b'0')),
        _ => Err(invalid()),
    };
    let word_index = |s: &str| {
        // The byte-addressed heap emits aligned BV32 words named by byte offset.
        if let Some(offset) = s
            .strip_prefix("off")
            .filter(|_| mode == ReadbackMode::VulkanCompute)
        {
            let bytes = number(offset)?;
            if !bytes.is_multiple_of(4) {
                return Err(invalid());
            }
            return Ok(bytes / 4);
        }
        number(s)
    };
    Ok(Some(
        match symbol.split('_').collect::<Vec<_>>().as_slice() {
            ["ubo", "s0", "b0", word] => Cbv(word_index(word)?),
            ["ubo", "s0", "b0", row, c] => Cbv(lane(row, component(c)?)?),
            ["dx", "tid", "93", a @ ("0" | "1" | "2")] => Thread(number(a)?),
            ["gtid" | "tid", a @ ("x" | "y" | "z")] | ["sv", "tid", a @ ("x" | "y" | "z")] => {
                Thread(axis(a)?)
            }
            ["buf", "s0", "b1", word] if mode == ReadbackMode::VulkanCompute => {
                Input(word_index(word)?)
            }
            ["buf", "s0", "b1", row, c] if mode == ReadbackMode::VulkanCompute => {
                Input(lane(row, component(c)?)?)
            }
            // Descriptor set 0 reserves binding 0 for the uniform buffer.
            _ if mode == ReadbackMode::VulkanCompute => return Ok(None),
            ["cbv", "s0", "b0", reg, c] if c.starts_with('c') => Cbv(lane(
                reg.strip_prefix('r').ok_or_else(invalid)?,
                component(c)?,
            )?),
            ["fxc", "cb0", reg, c] => Cbv(lane(reg, axis(c)?)?),
            ["raw", "srv", word] if word.starts_with(['w', 'u']) => Input(number(&word[1..])?),
            ["buf", "s0", "b0", word] => Input(number(word)?),
            ["buf", "s0", "b0", row, c] if c.starts_with('c') => Input(lane(row, component(c)?)?),
            _ => return Ok(None),
        },
    ))
}

fn is_float_symbol(symbol: &str) -> bool {
    match symbol.split('_').collect::<Vec<_>>().as_slice() {
        ["ubo", "s0", "b0", _, c] | ["buf", "s0", "b1", _, c] => {
            matches!(c.as_bytes(), [b'f', b'0'..=b'3'])
        }
        ["raw", "srv", word] => word.starts_with('w'),
        _ => false,
    }
}

fn bits(symbol: &str, v: &Value) -> Result<u32> {
    let invalid =
        || ReadbackError::Protocol(format!("invalid 32-bit counterexample value for {symbol}"));
    let float_only = is_float_symbol(symbol);
    match v {
        Value::Bool(b) if !float_only => Ok(u32::from(*b)),
        Value::Number(n) if float_only => {
            let f = n.as_f64().ok_or_else(invalid)?;
            let f32_val = f as f32;
            if !f.is_finite() || !f32_val.is_finite() {
                return Err(invalid());
            }
            Ok(f32_val.to_bits())
        }
        Value::Number(n) if n.is_u64() => {
            u32::try_from(n.as_u64().ok_or_else(invalid)?).map_err(|_| invalid())
        }
        Value::Number(n) if n.is_i64() => i32::try_from(n.as_i64().ok_or_else(invalid)?)
            .map(|i| i as u32)
            .map_err(|_| invalid()),
        Value::Number(n) => {
            let f = n.as_f64().ok_or_else(invalid)?;
            let f32_val = f as f32;
            if !f.is_finite() || !f32_val.is_finite() {
                return Err(invalid());
            }
            Ok(f32_val.to_bits())
        }
        Value::String(s) => {
            let hex = s
                .strip_prefix("0x")
                .or_else(|| s.strip_prefix("#x"))
                .ok_or_else(invalid)?;
            if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(invalid());
            }
            u32::from_str_radix(hex, 16).map_err(|_| invalid())
        }
        _ => Err(invalid()),
    }
}

type Words = BTreeMap<usize, u32>;

fn put(words: &mut Words, index: usize, value: u32, limit: usize, symbol: &str) -> Result<()> {
    if index >= limit || words.insert(index, value).is_some_and(|old| old != value) {
        return Err(ReadbackError::Protocol(format!(
            "out-of-range or conflicting witness for {symbol}"
        )));
    }
    Ok(())
}

fn buffer(words: Words, minimum: usize, alignment: usize) -> Vec<u8> {
    let Some((&last, _)) = words.last_key_value() else {
        return Vec::new();
    };
    let mut bytes = vec![0; ((last + 1) * 4).max(minimum).next_multiple_of(alignment)];
    for (index, word) in words {
        bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// The request's dispatch is a lower bound. A caller accepting an explicit
/// override must check that it covers the resulting plan before execution.
pub fn synthesize_repro(
    receipt: &Path,
    check_id: Option<&str>,
    req: &ReadbackRequest,
) -> Result<SynthesizedRepro> {
    let raw = std::fs::read(receipt)?;
    let source: Source = serde_json::from_slice(&raw)?;
    let (id, witness) = source.select(check_id)?;
    let old = sha256_file(&req.old_shader)?;
    let new = sha256_file(&req.new_shader)?;
    if let Some(vs) = &req.vs_shader {
        sha256_file(vs)?;
    }
    source.inputs.direct.check(&old, &new)?;
    source.inputs.extra_artifacts.check(&old, &new)?;
    let mut dispatch = req.dispatch;
    if dispatch.iter().any(|v| !(1..=MAX_DISPATCH).contains(v))
        || req.output_bytes == 0
        || !req.output_bytes.is_multiple_of(4)
        || (req.mode == ReadbackMode::Dx12Mrt4
            && (!(1..=256).contains(&req.width) || !(1..=256).contains(&req.height)))
        || !req.comparison.epsilon.is_finite()
        || req.comparison.epsilon < 0.0
    {
        return Err(ReadbackError::Protocol(
            "invalid readback dimensions, output length or epsilon".into(),
        ));
    }
    let (mut cbv, mut input, mut thread) = (Words::new(), Words::new(), Words::new());
    let mut mapped_symbols = BTreeMap::new();
    let mut unmapped_symbols = Vec::new();
    for (name, value) in &witness.0 {
        let Some(slot) = slot(name, req.mode)? else {
            unmapped_symbols.push(name.clone());
            continue;
        };
        let bits = bits(name, value)?;
        let entry = match slot {
            Slot::Cbv(i) => {
                put(&mut cbv, i, bits, MAX_CBV_BYTES / 4, name)?;
                MappedSymbolEntry::Cbv {
                    byte_offset: i * 4,
                    bits,
                }
            }
            Slot::Input(i) => {
                put(&mut input, i, bits, MAX_INPUT_BYTES / 4, name)?;
                MappedSymbolEntry::Input {
                    byte_offset: i * 4,
                    bits,
                }
            }
            Slot::Thread(axis) => {
                if bits >= MAX_DISPATCH {
                    return Err(ReadbackError::Protocol(format!(
                        "dispatch cannot cover {name}"
                    )));
                }
                put(&mut thread, axis, bits, 3, name)?;
                dispatch[axis] = dispatch[axis].max(bits + 1);
                MappedSymbolEntry::Thread {
                    axis,
                    coordinate: bits,
                }
            }
        };
        mapped_symbols.insert(name.clone(), entry);
    }
    if cbv.is_empty() && input.is_empty() {
        return Err(ReadbackError::Protocol(format!(
            "no reconstructible input words, unmapped symbols: {}",
            unmapped_symbols.join(", ")
        )));
    }
    let cbv = buffer(cbv, 256, 256);
    let input = buffer(input, 16, 4);
    let plan = ReproReadbackPlan {
        schema_version: READBACK_REPRO_PLAN_SCHEMA.into(),
        source_receipt_sha256: sha256_bytes(&raw),
        unit_id: source.unit_id.clone(),
        check_id: id.into(),
        mode: req.mode,
        old_shader_sha256: old,
        new_shader_sha256: new,
        dispatch,
        output_bytes: req.output_bytes,
        width: req.width,
        height: req.height,
        cbv_bytes_len: cbv.len(),
        cbv_sha256: (!cbv.is_empty()).then(|| sha256_bytes(&cbv)),
        input_bytes_len: input.len(),
        input_sha256: (!input.is_empty()).then(|| sha256_bytes(&input)),
        mapped_symbols,
        unmapped_symbols,
        executed: false,
        readback_receipt_sha256: None,
        readback_verdict: None,
    };
    Ok(SynthesizedRepro { plan, cbv, input })
}

impl ReproReadbackPlan {
    /// Verify the actual file digests before probing the device and bind the
    /// result to the canonical bytes written by the CLI.
    pub fn execute(
        &mut self,
        req: &ReadbackRequest,
        tools: &sv_ir::ResolvedToolchain,
    ) -> Result<crate::GpuReadbackReceipt> {
        let receipt = crate::execute_pair(req, tools, Some(self))?;
        let json = sv_ir::to_canonical_json_string(&receipt)?;
        self.executed = receipt.body.old_run1_sha256.is_some();
        self.readback_receipt_sha256 = Some(sha256_bytes(json.as_bytes()));
        self.readback_verdict = Some(receipt.body.verdict);
        Ok(receipt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn all_binding_spellings_use_word_indices() {
        use Slot::*;
        for (s, expected) in [
            ("ubo_s0_b0_4_f1", Cbv(17)),
            ("ubo_s0_b0_4_i1", Cbv(17)),
            ("ubo_s0_b0_4_c1", Cbv(17)),
            ("ubo_s0_b0_4_u1", Cbv(17)),
            ("ubo_s0_b0_17", Cbv(17)),
            ("cbv_s0_b0_r4_c1", Cbv(17)),
            ("fxc_cb0_4_y", Cbv(17)),
            ("fxc_cb0_0_w", Cbv(3)),
            ("raw_srv_w19", Input(19)),
            ("raw_srv_u19", Input(19)),
            ("buf_s0_b0_19", Input(19)),
            ("buf_s0_b0_4_c3", Input(19)),
            ("dx_tid_93_1", Thread(1)),
            ("gtid_z", Thread(2)),
            ("sv_tid_x", Thread(0)),
            ("tid_y", Thread(1)),
        ] {
            for mode in [
                ReadbackMode::Dx11Compute,
                ReadbackMode::Dx12Compute,
                ReadbackMode::Dx12Mrt4,
                ReadbackMode::Metal,
            ] {
                assert_eq!(slot(s, mode).unwrap(), Some(expected));
            }
        }
        for name in ["ubo_s1_b0_0", "fxc_cb1_0_w", "buf_s0_b2_0", "opaque"] {
            assert_eq!(slot(name, ReadbackMode::Dx12Compute).unwrap(), None);
        }
        assert!(slot("ubo_s0_b0_4_f4", ReadbackMode::Dx12Compute).is_err());
    }

    #[test]
    fn vulkan_uses_distinct_uniform_and_storage_bindings() {
        use ReadbackMode::VulkanCompute;
        use Slot::*;
        for (prefix, kind) in [
            ("ubo_s0_b0", Cbv as fn(usize) -> Slot),
            ("buf_s0_b1", Input),
        ] {
            assert_eq!(
                slot(&format!("{prefix}_13"), VulkanCompute).unwrap(),
                Some(kind(13))
            );
            for component in ["f0", "u1", "i2", "c3"] {
                let index = 12 + usize::from(component.as_bytes()[1] - b'0');
                assert_eq!(
                    slot(&format!("{prefix}_3_{component}"), VulkanCompute).unwrap(),
                    Some(kind(index))
                );
            }
            assert!(slot(&format!("{prefix}_3_f4"), VulkanCompute).is_err());
            assert_eq!(
                slot(&format!("{prefix}_off52"), VulkanCompute).unwrap(),
                Some(kind(13))
            );
            assert!(slot(&format!("{prefix}_off53"), VulkanCompute).is_err());
        }
        assert!(slot("ubo_s0_b0_off0", ReadbackMode::Dx12Compute).is_err());
        for name in [
            "buf_s0_b0_0",
            "buf_s0_b0_2_c3",
            "buf_s0_b2_0",
            "raw_srv_u0",
            "cbv_s0_b0_r0_c0",
        ] {
            assert_eq!(slot(name, VulkanCompute).unwrap(), None);
        }
        assert_eq!(
            slot("buf_s0_b1_2", ReadbackMode::Dx11Compute).unwrap(),
            None
        );
        for (i, axis) in ["x", "y", "z"].iter().enumerate() {
            for prefix in ["tid", "gtid", "sv_tid"] {
                assert_eq!(
                    slot(&format!("{prefix}_{axis}"), VulkanCompute).unwrap(),
                    Some(Thread(i))
                );
            }
            assert_eq!(
                slot(&format!("dx_tid_93_{i}"), VulkanCompute).unwrap(),
                Some(Thread(i))
            );
        }
    }

    #[test]
    fn spirv_digests_bind_each_side_in_both_receipt_locations() {
        let old = sha256_bytes(b"old");
        let new = sha256_bytes(b"new");
        let pair = json!({"spv_sha256":old.to_uppercase(),"compare_spv_sha256":new});
        for doc in [pair.clone(), json!({"extra_artifacts":pair})] {
            let inputs: Inputs = serde_json::from_value(doc).unwrap();
            let check = |a: &str, b: &str| {
                inputs.direct.check(a, b)?;
                inputs.extra_artifacts.check(a, b)
            };
            check(&old, &new).unwrap();
            assert!(check(&new, &new)
                .unwrap_err()
                .to_string()
                .contains("for spv_sha256"));
            assert!(check(&old, &old)
                .unwrap_err()
                .to_string()
                .contains("for compare_spv_sha256"));
        }
    }

    #[test]
    fn decode_word_bits_and_reject_lossy_integers() {
        for (sym, v, raw) in [
            ("raw_srv_u0", json!(0), 0),
            ("raw_srv_u0", json!(-1), u32::MAX),
            ("raw_srv_u0", json!(true), 1),
            ("raw_srv_u0", json!(false), 0),
            ("raw_srv_w0", json!(0), 0),
            ("raw_srv_w0", json!(1), 1.0f32.to_bits()),
            ("ubo_s0_b0_0_f0", json!(-1), (-1.0f32).to_bits()),
            ("buf_s0_b1_1_f3", json!(1), 1.0f32.to_bits()),
            ("buf_s0_b1_1_u3", json!(1), 1),
            ("buf_s0_b1_0_f0", json!("0x80000000"), 0x80000000),
            ("raw_srv_w0", json!(-0.0), 0x80000000),
            ("raw_srv_w0", json!(1.25), 1.25f32.to_bits()),
            ("raw_srv_w0", json!("0x7fc01234"), 0x7fc01234),
            ("raw_srv_w0", json!("#xff800000"), 0xff800000),
            ("raw_srv_w0", json!("#x7f800000"), 0x7f800000),
            ("raw_srv_w0", json!("0x00000001"), 1),
        ] {
            assert_eq!(bits(sym, &v).unwrap(), raw);
        }
        for (sym, v) in [
            ("raw_srv_u0", json!(4294967296u64)),
            ("raw_srv_u0", json!(-2147483649i64)),
            ("raw_srv_u0", json!("0x100000000")),
            ("raw_srv_u0", json!("1.0")),
            ("raw_srv_u0", json!("0x+1")),
            ("raw_srv_u0", json!(null)),
            ("ubo_s0_b0_0_f0", json!(true)),
            ("buf_s0_b1_0_f0", json!(true)),
            ("buf_s0_b1_0_f1", json!(1e40)),
            ("ubo_s0_b0_0_f0", json!(1e40)),
        ] {
            assert!(bits(sym, &v).is_err());
        }
    }

    #[test]
    fn sparse_last_word_padding_conflicts_and_duplicate_keys() {
        let mut words = Words::new();
        put(&mut words, 64, 0x01020304, 65, "a").unwrap();
        put(&mut words, 64, 0x01020304, 65, "b").unwrap();
        let bytes = buffer(words.clone(), 256, 256);
        assert_eq!(bytes.len(), 512);
        assert_eq!(&bytes[256..260], &[4, 3, 2, 1]);
        assert!(bytes[..256].iter().chain(&bytes[260..]).all(|v| *v == 0));
        assert!(put(&mut words, 64, 0, 65, "c").is_err());
        assert!(serde_json::from_str::<Witness>(r#"{"tid_x":0,"tid_x":1}"#).is_err());
    }
}
