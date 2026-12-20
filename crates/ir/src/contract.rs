use crate::canonical_json::sha256_canonical_json;
use crate::error::IrError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub const DOMAIN_CONTRACT_SCHEMA_VERSION: &str = "domain_contract.v1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContractSymbol {
    pub name: String,
    /// One of: "fp32", "fp16", "fp64", "bv32", "u32", "i32", "bool"
    pub ty: String,
    #[serde(default)]
    pub binding_source: Option<String>,
    #[serde(default)]
    pub host_verified: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContractClause {
    pub contract_id: String,
    pub expression: String,
    #[serde(default)]
    pub smt2_expr: Option<String>,
    #[serde(default)]
    pub host_verified: bool,
    #[serde(default = "default_variants_all")]
    pub applicable_variants: Vec<String>,
}

fn default_variants_all() -> Vec<String> {
    vec!["*".to_string()]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VacuityGuard {
    #[serde(default = "default_true")]
    pub required: bool,
    #[serde(default, deserialize_with = "unique_witness")]
    pub canonical_witness: BTreeMap<String, Value>,
    #[serde(default = "default_true")]
    pub require_finite_inputs: bool,
    #[serde(default = "default_true")]
    pub reject_unsat_premises: bool,
}

fn unique_witness<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, Value>, D::Error> {
    use serde::de::{Error, MapAccess, Visitor};
    struct Unique;
    impl<'de> Visitor<'de> for Unique {
        type Value = BTreeMap<String, Value>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a canonical witness with unique keys")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some((key, value)) = map.next_entry()? {
                if out.insert(key, value).is_some() {
                    return Err(A::Error::custom("duplicate canonical witness key"));
                }
            }
            Ok(out)
        }
    }
    d.deserialize_map(Unique)
}

fn default_true() -> bool {
    true
}

impl Default for VacuityGuard {
    fn default() -> Self {
        Self {
            required: true,
            canonical_witness: BTreeMap::new(),
            require_finite_inputs: true,
            reject_unsat_premises: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ComparisonMode {
    #[default]
    BitExact,
    QuantizedCode,
    StrictEpsilon,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComparisonSpec {
    #[serde(default)]
    pub mode: ComparisonMode,
    #[serde(default)]
    pub epsilon: Option<f64>,
    #[serde(default)]
    pub ulp_bound: Option<u32>,
    #[serde(default)]
    pub quantization: Option<String>,
    #[serde(default)]
    pub math_justification: Option<String>,
    #[serde(default = "default_signed_zero_rule")]
    pub signed_zero_rule: String,
    #[serde(default = "default_nan_rule")]
    pub nan_rule: String,
    #[serde(default = "default_inf_rule")]
    pub inf_rule: String,
}

fn default_signed_zero_rule() -> String {
    "distinguish".to_string()
}

fn default_nan_rule() -> String {
    "disallow_nan".to_string()
}

fn default_inf_rule() -> String {
    "disallow_inf".to_string()
}

impl Default for ComparisonSpec {
    fn default() -> Self {
        Self {
            mode: ComparisonMode::BitExact,
            epsilon: None,
            ulp_bound: None,
            quantization: None,
            math_justification: None,
            signed_zero_rule: default_signed_zero_rule(),
            nan_rule: default_nan_rule(),
            inf_rule: default_inf_rule(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DomainContract {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disjoint_static_srv_uav: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raytracing: Option<raytracing::Raytracing>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_heap: Option<DescriptorHeap>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler_heap: Option<DescriptorHeap>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heap_mapping: Vec<HeapMapping>,
    pub schema_version: String,
    pub contract_set_id: String,
    #[serde(default)]
    pub symbols: Vec<ContractSymbol>,
    #[serde(default)]
    pub contracts: Vec<ContractClause>,
    #[serde(default)]
    pub vacuity_guard: VacuityGuard,
    #[serde(default)]
    pub comparison_spec: ComparisonSpec,
}

impl DomainContract {
    pub fn canonical_sha256(&self) -> Result<String, IrError> {
        sha256_canonical_json(self)
    }

    pub fn has_symbolic_extent(&self) -> bool {
        self.resource_heap
            .as_ref()
            .is_some_and(|h| h.slots.iter().any(|s| s.byte_length_symbol.is_some()))
    }

    pub fn is_byte_length_symbol(&self, name: &str) -> bool {
        self.resource_heap.as_ref().is_some_and(|heap| {
            heap.slots
                .iter()
                .any(|s| s.byte_length_symbol.as_deref() == Some(name))
        })
    }

    pub fn all_host_verified(&self, variant_id: &str) -> bool {
        // A fixed snapshot and its inter-version correspondence are host premises.
        if self.disjoint_static_srv_uav == Some(true)
            || self.raytracing.is_some()
            || self.resource_heap.is_some()
            || self.sampler_heap.is_some()
        {
            return false;
        }
        let active = self.active_contracts(variant_id);
        if active.is_empty() && self.symbols.is_empty() {
            return true;
        }
        let contracts_ok = active.iter().all(|c| c.host_verified);
        let syms_ok = self.symbols.iter().all(|s| s.host_verified);
        contracts_ok && syms_ok
    }

    pub fn active_contracts(&self, variant_id: &str) -> Vec<&ContractClause> {
        self.contracts
            .iter()
            .filter(|c| {
                c.applicable_variants.is_empty()
                    || c.applicable_variants
                        .iter()
                        .any(|pat| glob_matches(pat, variant_id))
            })
            .collect()
    }

    /// Flatten `canonical_witness` (expanding vector arrays like `"N": [0, 0, 1]` into `N.x`, `N.y`, `N.z`)
    /// into scalar `f64` witness map.
    pub fn flattened_witness(&self) -> Result<BTreeMap<String, f64>, IrError> {
        let mut out = BTreeMap::new();
        let suffixes = ["x", "y", "z", "w"];
        for (k, v) in &self.vacuity_guard.canonical_witness {
            match v {
                Value::Number(n) => {
                    let f = n.as_f64().ok_or_else(|| {
                        IrError::Schema(format!("witness '{k}' is not representable as f64"))
                    })?;
                    out.insert(k.clone(), f);
                }
                Value::Bool(b) => {
                    out.insert(k.clone(), if *b { 1.0 } else { 0.0 });
                }
                Value::Array(arr) => {
                    for (idx, elem) in arr.iter().enumerate() {
                        let f = elem.as_f64().ok_or_else(|| {
                            IrError::Schema(format!("witness '{k}[{idx}]' is not a numeric value"))
                        })?;
                        if let Some(suf) = suffixes.get(idx) {
                            out.insert(format!("{k}.{suf}"), f);
                        }
                        out.insert(format!("{k}_{idx}"), f);
                    }
                }
                _ => {
                    return Err(IrError::Schema(format!(
                        "unsupported witness value type for '{k}'"
                    )));
                }
            }
        }
        Ok(out)
    }

    /// Pin the witness in the actual solver sorts, including clauses supplied as SMT.
    pub fn witness_pins(
        &self,
        names: &BTreeMap<String, (String, bool)>,
    ) -> Result<Vec<String>, IrError> {
        let flat = self.flattened_witness()?;
        let mut pins = Vec::new();
        for (name, (node, bv)) in names {
            let Some(&v) = flat.get(name) else { continue };
            let ty = self
                .symbols
                .iter()
                .find(|s| s.name == *name)
                .map(|s| s.ty.as_str())
                .unwrap_or("fp32");
            let literal = if *bv {
                let min = if ty == "i32" {
                    f64::from(i32::MIN)
                } else {
                    0.0
                };
                let max = if ty == "i32" {
                    f64::from(i32::MAX)
                } else {
                    f64::from(u32::MAX)
                };
                if v.fract() != 0.0 || !(min..=max).contains(&v) {
                    return Err(IrError::ContractExpr(format!(
                        "out-of-range witness for {name}"
                    )));
                }
                format!("#x{:08x}", v as i64 as u32)
            } else if ty == "bool" {
                match v {
                    0.0 => "false".into(),
                    1.0 => "true".into(),
                    _ => {
                        return Err(IrError::ContractExpr(format!(
                            "invalid boolean witness for {name}"
                        )))
                    }
                }
            } else if ty == "fp16" {
                format!("((_ to_fp 5 11) RNE {})", f32_to_smt2_lit(v as f32))
            } else {
                f32_to_smt2_lit(v as f32)
            };
            pins.push(format!("(= {node} {literal})"));
        }
        Ok(pins)
    }

    /// Evaluate every active contract clause against `canonical_witness`.
    pub fn evaluate_canonical_witness(&self, variant_id: &str) -> Result<bool, IrError> {
        let active = self.active_contracts(variant_id);
        if active.is_empty() {
            return Ok(true);
        }
        let witness = self.flattened_witness()?;
        if witness.is_empty() {
            return Ok(false);
        }
        if self.vacuity_guard.require_finite_inputs {
            let types = self.symbol_types();
            for (name, val) in &witness {
                if !types
                    .get(name)
                    .unwrap_or(&Scalar::F32)
                    .round(*val)
                    .is_finite()
                {
                    return Ok(false);
                }
            }
        }
        for clause in active {
            if let Some(raw) = &clause.smt2_expr {
                for sym in &self.symbols {
                    let id = sanitize_smt_ident(&sym.name);
                    if raw
                        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                        .any(|word| word == id)
                        && !witness.contains_key(&sym.name)
                    {
                        return Ok(false);
                    }
                }
            }
            if clause.expression.trim().is_empty() {
                continue;
            }
            let ast = parse_contract_expr(&clause.expression)?;
            let ctx = ExpressionContext {
                types: self.symbol_types(),
                names: &BTreeMap::new(),
                witness: Some(&witness),
            };
            let ok = ctx.term(&ast, Scalar::Bool)?.value != 0.0;
            if !ok {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

pub fn glob_matches(pattern: &str, text: &str) -> bool {
    if pattern == "*" {
        return true;
    }
    let pat_lower = pattern.to_ascii_lowercase();
    let txt_lower = text.to_ascii_lowercase();
    let parts: Vec<&str> = pat_lower.split('*').collect();
    if parts.len() == 1 {
        return pat_lower == txt_lower;
    }
    let mut pos = 0usize;
    for (i, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if i == 0 {
            if !txt_lower.starts_with(part) {
                return false;
            }
            pos = part.len();
        } else if i == parts.len() - 1 {
            if !txt_lower[pos..].ends_with(part) {
                return false;
            }
            pos = txt_lower.len();
        } else if let Some(found) = txt_lower[pos..].find(part) {
            pos += found + part.len();
        } else {
            return false;
        }
    }
    true
}

/// Compose a conjunction, never overriding another layer's symbol, witness
/// or comparison policy. Active clauses still undergo solver vacuity checks
/// after reflection resolves the physical bindings.
pub fn merge_domain_contracts(layers: &[DomainContract]) -> Result<DomainContract, IrError> {
    let Some((first, rest)) = layers.split_first() else {
        return Err(IrError::Schema("no domain contracts to merge".into()));
    };
    let mut merged = first.clone();
    let mut bindings = BTreeMap::new();
    let mut witness_keys = std::collections::BTreeSet::new();
    for dc in layers {
        // A snapshot and its allocation parameters may live in different
        // layers. Validate their references against the final merged domain.
        validate_layer(dc)?;
        for symbol in &dc.symbols {
            if let Some(name) = &symbol.binding_source {
                let ty = match symbol.ty.as_str() {
                    "f32" => "fp32",
                    ty => ty,
                };
                if bindings.insert(name, ty).is_some_and(|prev| prev != ty) {
                    return Err(IrError::Schema(format!(
                        "conflicting binding types for {name}"
                    )));
                }
            }
        }
        for key in dc.flattened_witness()?.into_keys() {
            if !witness_keys.insert(key.clone()) {
                return Err(IrError::Schema(format!("duplicate witness {key}")));
            }
        }
    }
    for dc in rest {
        if let Some(value) = dc.disjoint_static_srv_uav {
            if merged
                .disjoint_static_srv_uav
                .is_some_and(|prev| prev != value)
            {
                return Err(IrError::Schema(
                    "conflicting disjoint_static_srv_uav premises".into(),
                ));
            }
            merged.disjoint_static_srv_uav = Some(value);
        }
        if let Some(rt) = &dc.raytracing {
            if merged.raytracing.as_ref().is_some_and(|other| other != rt) {
                return Err(IrError::Schema("conflicting raytracing snapshots".into()));
            }
            merged.raytracing = Some(rt.clone());
        }
        merge_heap(&mut merged.resource_heap, &dc.resource_heap)?;
        merge_heap(&mut merged.sampler_heap, &dc.sampler_heap)?;
        if !dc.heap_mapping.is_empty() {
            if !merged.heap_mapping.is_empty() && merged.heap_mapping != dc.heap_mapping {
                return Err(IrError::Schema("conflicting heap mappings".into()));
            }
            merged.heap_mapping.clone_from(&dc.heap_mapping);
        }
        if dc.comparison_spec != merged.comparison_spec {
            return Err(IrError::Schema(
                "conflicting comparison specifications".into(),
            ));
        }
        merged.contract_set_id.push('+');
        merged.contract_set_id.push_str(&dc.contract_set_id);
        merged.symbols.extend_from_slice(&dc.symbols);
        merged.contracts.extend_from_slice(&dc.contracts);
        let guard = &mut merged.vacuity_guard;
        guard.required = true;
        guard.reject_unsat_premises = true;
        guard.require_finite_inputs |= dc.vacuity_guard.require_finite_inputs;
        for (key, value) in &dc.vacuity_guard.canonical_witness {
            if guard
                .canonical_witness
                .insert(key.clone(), value.clone())
                .is_some()
            {
                return Err(IrError::Schema(format!("duplicate witness {key}")));
            }
        }
    }
    validate_domain_contract(&merged)?;
    Ok(merged)
}

/// Parse and strictly validate either native `domain_contract.v1` JSON or structured engine domain suite JSON.
pub fn parse_and_validate_domain_contract(json_str: &str) -> Result<DomainContract, IrError> {
    let raw: Value = serde_json::from_str(json_str)?;
    let schema = raw
        .get("schema_version")
        .and_then(Value::as_str)
        .unwrap_or("");
    if schema == DOMAIN_CONTRACT_SCHEMA_VERSION {
        // Deserialize from the original token stream so duplicate record
        // strides or bindings cannot silently replace an earlier field.
        let dc: DomainContract = serde_json::from_str(json_str)?;
        validate_domain_contract(&dc)?;
        Ok(dc)
    } else if raw.get("contract_suite").is_some() {
        // Structured engine domain suite adapter (e.g. UE PBR, Material MRT, ShadingModel contracts)
        let dc = adapt_structured_domain_contract(&raw)?;
        validate_domain_contract(&dc)?;
        Ok(dc)
    } else {
        Err(IrError::Schema(format!(
            "expected domain_contract.v1 schema_version, got '{schema}'"
        )))
    }
}

pub use crate::smt_expr::valid_connective_arity;

pub fn validate_domain_contract(dc: &DomainContract) -> Result<(), IrError> {
    dc.validate_heaps()?;
    validate_layer(dc)
}

fn validate_layer(dc: &DomainContract) -> Result<(), IrError> {
    if let Some(rt) = &dc.raytracing {
        rt.validate()?;
    }
    if dc.schema_version != DOMAIN_CONTRACT_SCHEMA_VERSION {
        return Err(IrError::Schema(format!(
            "expected schema_version '{}', got '{}'",
            DOMAIN_CONTRACT_SCHEMA_VERSION, dc.schema_version
        )));
    }
    if dc.contract_set_id.trim().is_empty() {
        return Err(IrError::Schema("contract_set_id must be non-empty".into()));
    }
    validate_comparison_spec(&dc.comparison_spec)?;
    let mut symbols = std::collections::BTreeSet::new();
    for sym in &dc.symbols {
        if sym.name.trim().is_empty()
            || !symbols.insert(sanitize_smt_ident(&sym.name))
            || !matches!(
                sym.ty.as_str(),
                "i32" | "u32" | "bv32" | "bool" | "fp16" | "fp32" | "f32"
            )
        {
            return Err(IrError::Schema(format!(
                "duplicate or unsupported contract symbol {}",
                sym.name
            )));
        }
    }
    let mut ids = std::collections::BTreeSet::new();
    for c in &dc.contracts {
        if !ids.insert(&c.contract_id) {
            return Err(IrError::Schema(format!(
                "duplicate contract id {}",
                c.contract_id
            )));
        }
    }
    for clause in &dc.contracts {
        if clause
            .smt2_expr
            .as_deref()
            .is_some_and(|s| !valid_connective_arity(s))
        {
            return Err(IrError::Schema(format!(
                "contract {}: SMT-LIB and/or require at least two operands",
                clause.contract_id
            )));
        }
        if clause.contract_id.trim().is_empty() {
            return Err(IrError::Schema("contract_id must be non-empty".into()));
        }
        if clause.expression.trim().is_empty()
            && clause.smt2_expr.as_deref().unwrap_or("").trim().is_empty()
        {
            return Err(IrError::Schema(format!(
                "contract '{}' must specify expression or smt2_expr",
                clause.contract_id
            )));
        }
        if !clause.expression.trim().is_empty() {
            let _ = parse_contract_expr(&clause.expression)?;
        }
    }
    Ok(())
}

pub fn validate_comparison_spec(spec: &ComparisonSpec) -> Result<(), IrError> {
    if !matches!(spec.nan_rule.as_str(), "canonical_equal" | "disallow_nan")
        || !matches!(spec.inf_rule.as_str(), "exact_sign" | "disallow_inf")
        || !matches!(
            spec.signed_zero_rule.as_str(),
            "distinguish" | "ignore_sign"
        )
    {
        return Err(IrError::Schema(
            "unrecognized NaN/infinity/signed-zero comparison rule".into(),
        ));
    }
    match spec.mode {
        ComparisonMode::BitExact => {}
        ComparisonMode::StrictEpsilon => {
            let eps = spec.epsilon.ok_or_else(|| {
                IrError::Schema("strict_epsilon requires positive finite epsilon".into())
            })?;
            if !eps.is_finite() || eps <= 0.0 {
                return Err(IrError::Schema(format!(
                    "strict_epsilon epsilon must be finite and > 0, got {eps}"
                )));
            }
            let just = spec.math_justification.as_deref().unwrap_or("").trim();
            if just.is_empty() {
                return Err(IrError::Schema(
                    "strict_epsilon requires non-empty math_justification".into(),
                ));
            }
        }
        ComparisonMode::QuantizedCode => {
            let q = spec.quantization.as_deref().unwrap_or("").trim();
            let valid = ["UNORM8", "SNORM8", "UNORM10", "UNORM16", "SNORM16", "FP16"];
            if !valid.iter().any(|v| v.eq_ignore_ascii_case(q)) {
                return Err(IrError::Schema(format!(
                    "quantized_code requires valid quantization code ({:?}), got '{q}'",
                    valid
                )));
            }
        }
    }
    Ok(())
}

fn adapt_structured_domain_contract(raw: &Value) -> Result<DomainContract, IrError> {
    let suite = raw
        .get("contract_suite")
        .and_then(Value::as_str)
        .unwrap_or("engine_domain_contract")
        .to_string();

    let mut symbols = Vec::new();
    let mut seen_syms = std::collections::BTreeSet::new();

    if let Some(layout) = raw.get("raw_buffer_abi_layout") {
        if let Some(fields) = layout.get("input_fields").and_then(Value::as_array) {
            for f in fields {
                let name = f.get("name").and_then(Value::as_str).unwrap_or("");
                let ty = f.get("type").and_then(Value::as_str).unwrap_or("float");
                let offset = f.get("byte_offset").and_then(Value::as_u64).unwrap_or(0);
                let expand: Vec<(String, &str, u64)> = match ty {
                    "float3" => vec![
                        (format!("{name}.x"), "fp32", offset),
                        (format!("{name}.y"), "fp32", offset + 4),
                        (format!("{name}.z"), "fp32", offset + 8),
                    ],
                    "float4" => vec![
                        (format!("{name}.x"), "fp32", offset),
                        (format!("{name}.y"), "fp32", offset + 4),
                        (format!("{name}.z"), "fp32", offset + 8),
                        (format!("{name}.w"), "fp32", offset + 12),
                    ],
                    "uint" => vec![(name.to_string(), "u32", offset)],
                    _ => vec![(name.to_string(), "fp32", offset)],
                };
                for (sname, sty, byte_off) in expand {
                    if seen_syms.insert(sname.clone()) {
                        symbols.push(ContractSymbol {
                            name: sname,
                            ty: sty.to_string(),
                            binding_source: Some(format!("raw_srv_t0_byte_{byte_off}")),
                            host_verified: false,
                        });
                    }
                }
            }
        }
    }

    let mut contracts = Vec::new();
    if let Some(domains) = raw.get("input_domains").and_then(Value::as_array) {
        for d in domains {
            let id = d.get("id").and_then(Value::as_str).unwrap_or("domain");
            let kind = d.get("kind").and_then(Value::as_str).unwrap_or("");
            let hv = d
                .get("host_verified")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let syms: Vec<String> = d
                .get("symbols")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default();
            for s in &syms {
                if seen_syms.insert(s.clone()) {
                    symbols.push(ContractSymbol {
                        name: s.clone(),
                        ty: "fp32".to_string(),
                        binding_source: None,
                        host_verified: hv,
                    });
                }
            }
            match kind {
                "unit_normal" if syms.len() == 3 => {
                    let eps = d.get("epsilon").and_then(Value::as_f64).unwrap_or(0.0001);
                    let lo = 1.0 - eps;
                    let hi = 1.0 + eps;
                    let expr = format!(
                        "isfinite({0}) && isfinite({1}) && isfinite({2}) && {lo} <= ({0}*{0} + {1}*{1} + {2}*{2}) && ({0}*{0} + {1}*{1} + {2}*{2}) <= {hi}",
                        syms[0], syms[1], syms[2]
                    );
                    contracts.push(ContractClause {
                        contract_id: id.to_string(),
                        expression: expr,
                        smt2_expr: None,
                        host_verified: hv,
                        applicable_variants: vec!["*".to_string()],
                    });
                }
                "unit_interval" if !syms.is_empty() => {
                    let parts: Vec<String> = syms
                        .iter()
                        .map(|s| format!("isfinite({s}) && {s} >= 0.0 && {s} <= 1.0"))
                        .collect();
                    contracts.push(ContractClause {
                        contract_id: id.to_string(),
                        expression: parts.join(" && "),
                        smt2_expr: None,
                        host_verified: hv,
                        applicable_variants: vec!["*".to_string()],
                    });
                }
                "finite" if !syms.is_empty() => {
                    let parts: Vec<String> =
                        syms.iter().map(|s| format!("isfinite({s})")).collect();
                    contracts.push(ContractClause {
                        contract_id: id.to_string(),
                        expression: parts.join(" && "),
                        smt2_expr: None,
                        host_verified: hv,
                        applicable_variants: vec!["*".to_string()],
                    });
                }
                _ => {}
            }
        }
    }

    if let Some(raw_contracts) = raw.get("contracts").and_then(Value::as_array) {
        for c in raw_contracts {
            let cid = c.get("contract_id").and_then(Value::as_str).unwrap_or("c");
            let expr = c.get("expression").and_then(Value::as_str).unwrap_or("");
            let smt2 = c.get("smt2_expr").and_then(Value::as_str).map(String::from);
            let hv = c
                .get("host_verified")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let vars = c
                .get("applicable_variants")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_else(|| vec!["*".to_string()]);
            contracts.push(ContractClause {
                contract_id: cid.to_string(),
                expression: expr.to_string(),
                smt2_expr: smt2,
                host_verified: hv,
                applicable_variants: vars,
            });
        }
    }

    let mut canonical_witness = BTreeMap::new();
    let mut req_sat = true;
    let mut req_fin = true;
    let mut rej_unsat = true;
    if let Some(vg) = raw.get("vacuity_guard") {
        req_sat = vg
            .get("require_joint_sat")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        req_fin = vg
            .get("require_finite_inputs")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        rej_unsat = vg
            .get("reject_unsat_premises")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if let Some(obj) = vg.get("canonical_witness").and_then(Value::as_object) {
            for (k, v) in obj {
                canonical_witness.insert(k.clone(), v.clone());
            }
        }
    }

    Ok(DomainContract {
        disjoint_static_srv_uav: serde_json::from_value(raw["disjoint_static_srv_uav"].clone())?,
        raytracing: None,
        resource_heap: None,
        sampler_heap: None,
        heap_mapping: vec![],
        schema_version: DOMAIN_CONTRACT_SCHEMA_VERSION.to_string(),
        contract_set_id: suite,
        symbols,
        contracts,
        vacuity_guard: VacuityGuard {
            required: req_sat,
            canonical_witness,
            require_finite_inputs: req_fin,
            reject_unsat_premises: rej_unsat,
        },
        comparison_spec: ComparisonSpec::default(),
    })
}

// ---------------------------------------------------------------------------
// Recursive-descent Contract Expression AST, Witness Evaluator & SMT-LIB2 Compiler
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum ContractExpr {
    BoolLit(bool),
    NumLit(f64),
    Ident(String),
    Not(Box<ContractExpr>),
    Neg(Box<ContractExpr>),
    Call {
        name: String,
        args: Vec<ContractExpr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<ContractExpr>,
        rhs: Box<ContractExpr>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    And,
    Or,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Num(f64),
    LParen,
    RParen,
    Comma,
    And,
    Or,
    Not,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Star,
    Slash,
}

fn tokenize_expr(input: &str) -> Result<Vec<Tok>, IrError> {
    if input.len() > 16_384 || !input.is_ascii() {
        return Err(IrError::ContractExpr(
            "contract expression exceeds ASCII grammar limits".into(),
        ));
    }
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut toks = Vec::new();
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == '(' {
            toks.push(Tok::LParen);
            i += 1;
        } else if c == ')' {
            toks.push(Tok::RParen);
            i += 1;
        } else if c == ',' {
            toks.push(Tok::Comma);
            i += 1;
        } else if c == '+' {
            toks.push(Tok::Plus);
            i += 1;
        } else if c == '-' {
            toks.push(Tok::Minus);
            i += 1;
        } else if c == '*' {
            toks.push(Tok::Star);
            i += 1;
        } else if c == '/' {
            toks.push(Tok::Slash);
            i += 1;
        } else if input[i..].starts_with("&&") {
            toks.push(Tok::And);
            i += 2;
        } else if input[i..].starts_with("||") {
            toks.push(Tok::Or);
            i += 2;
        } else if input[i..].starts_with("==") {
            toks.push(Tok::Eq);
            i += 2;
        } else if input[i..].starts_with("!=") {
            toks.push(Tok::Ne);
            i += 2;
        } else if input[i..].starts_with("<=") {
            toks.push(Tok::Le);
            i += 2;
        } else if input[i..].starts_with(">=") {
            toks.push(Tok::Ge);
            i += 2;
        } else if c == '<' {
            toks.push(Tok::Lt);
            i += 1;
        } else if c == '>' {
            toks.push(Tok::Gt);
            i += 1;
        } else if c == '!' {
            toks.push(Tok::Not);
            i += 1;
        } else if c.is_ascii_digit()
            || (c == '.' && i + 1 < bytes.len() && (bytes[i + 1] as char).is_ascii_digit())
        {
            let start = i;
            if input[i..].starts_with("0x") || input[i..].starts_with("0X") {
                i += 2;
                while i < bytes.len() && (bytes[i] as char).is_ascii_hexdigit() {
                    i += 1;
                }
                let val = u64::from_str_radix(&input[start + 2..i], 16)
                    .map_err(|e| IrError::ContractExpr(format!("invalid hex literal: {e}")))?;
                toks.push(Tok::Num(val as f64));
            } else {
                while i < bytes.len() && ((bytes[i] as char).is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                        i += 1;
                    }
                }
                let num_str = &input[start..i];
                // Skip optional f/u suffix
                if i < bytes.len() && matches!(bytes[i], b'f' | b'F' | b'u' | b'U') {
                    i += 1;
                }
                let val: f64 = num_str.parse().map_err(|e| {
                    IrError::ContractExpr(format!("invalid numeric literal '{num_str}': {e}"))
                })?;
                toks.push(Tok::Num(val));
            }
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < bytes.len()
                && ((bytes[i] as char).is_ascii_alphanumeric()
                    || bytes[i] == b'_'
                    || bytes[i] == b'.')
            {
                i += 1;
            }
            toks.push(Tok::Ident(input[start..i].to_string()));
        } else {
            return Err(IrError::ContractExpr(format!(
                "unexpected character '{c}' in contract expression '{input}'"
            )));
        }
    }
    if toks.len() > 1024 {
        return Err(IrError::ContractExpr(
            "contract expression exceeds token limit".into(),
        ));
    }
    Ok(toks)
}

const MAX_CONTRACT_EXPR_DEPTH: usize = 64;

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }
    fn parse_or(&mut self, depth: usize) -> Result<ContractExpr, IrError> {
        let mut lhs = self.parse_and(depth)?;
        while matches!(self.peek(), Some(Tok::Or)) {
            self.next();
            let rhs = self.parse_and(depth)?;
            lhs = ContractExpr::Binary {
                op: BinOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }
    fn parse_and(&mut self, depth: usize) -> Result<ContractExpr, IrError> {
        let mut lhs = self.parse_cmp(depth)?;
        while matches!(self.peek(), Some(Tok::And)) {
            self.next();
            let rhs = self.parse_cmp(depth)?;
            lhs = ContractExpr::Binary {
                op: BinOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }
    fn parse_cmp(&mut self, depth: usize) -> Result<ContractExpr, IrError> {
        let mut lhs = self.parse_add(depth)?;
        loop {
            let op = match self.peek() {
                Some(Tok::Eq) => BinOp::Eq,
                Some(Tok::Ne) => BinOp::Ne,
                Some(Tok::Lt) => BinOp::Lt,
                Some(Tok::Le) => BinOp::Le,
                Some(Tok::Gt) => BinOp::Gt,
                Some(Tok::Ge) => BinOp::Ge,
                _ => break,
            };
            self.next();
            let rhs = self.parse_add(depth)?;
            lhs = ContractExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }
    fn parse_add(&mut self, depth: usize) -> Result<ContractExpr, IrError> {
        let mut lhs = self.parse_mul(depth)?;
        loop {
            let op = match self.peek() {
                Some(Tok::Plus) => BinOp::Add,
                Some(Tok::Minus) => BinOp::Sub,
                _ => break,
            };
            self.next();
            let rhs = self.parse_mul(depth)?;
            lhs = ContractExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }
    fn parse_mul(&mut self, depth: usize) -> Result<ContractExpr, IrError> {
        let mut lhs = self.parse_unary(depth)?;
        loop {
            let op = match self.peek() {
                Some(Tok::Star) => BinOp::Mul,
                Some(Tok::Slash) => BinOp::Div,
                _ => break,
            };
            self.next();
            let rhs = self.parse_unary(depth)?;
            lhs = ContractExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }
    fn parse_unary(&mut self, depth: usize) -> Result<ContractExpr, IrError> {
        if depth >= MAX_CONTRACT_EXPR_DEPTH {
            return Err(IrError::ContractExpr(
                "contract expression nesting depth exceeded".into(),
            ));
        }
        match self.peek() {
            Some(Tok::Not) => {
                self.next();
                Ok(ContractExpr::Not(Box::new(self.parse_unary(depth + 1)?)))
            }
            Some(Tok::Minus) => {
                self.next();
                Ok(ContractExpr::Neg(Box::new(self.parse_unary(depth + 1)?)))
            }
            Some(Tok::Plus) => {
                self.next();
                self.parse_unary(depth + 1)
            }
            _ => self.parse_primary(depth),
        }
    }
    fn parse_primary(&mut self, depth: usize) -> Result<ContractExpr, IrError> {
        if depth >= MAX_CONTRACT_EXPR_DEPTH {
            return Err(IrError::ContractExpr(
                "contract expression nesting depth exceeded".into(),
            ));
        }
        match self.next() {
            Some(Tok::Num(v)) => Ok(ContractExpr::NumLit(v)),
            Some(Tok::Ident(name)) => {
                if name == "true" {
                    return Ok(ContractExpr::BoolLit(true));
                }
                if name == "false" {
                    return Ok(ContractExpr::BoolLit(false));
                }
                if matches!(self.peek(), Some(Tok::LParen)) {
                    self.next();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        loop {
                            args.push(self.parse_or(depth + 1)?);
                            if matches!(self.peek(), Some(Tok::Comma)) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.next(), Some(Tok::RParen)) {
                        return Err(IrError::ContractExpr(format!(
                            "missing ')' in call to '{name}'"
                        )));
                    }
                    Ok(ContractExpr::Call { name, args })
                } else {
                    Ok(ContractExpr::Ident(name))
                }
            }
            Some(Tok::LParen) => {
                let e = self.parse_or(depth + 1)?;
                if !matches!(self.next(), Some(Tok::RParen)) {
                    return Err(IrError::ContractExpr("unclosed '('".into()));
                }
                Ok(e)
            }
            other => Err(IrError::ContractExpr(format!(
                "unexpected token {other:?} in contract expression"
            ))),
        }
    }
}

pub fn parse_contract_expr(input: &str) -> Result<ContractExpr, IrError> {
    let toks = tokenize_expr(input)?;
    let mut p = Parser { toks, pos: 0 };
    let expr = p.parse_or(0)?;
    if p.pos != p.toks.len() {
        return Err(IrError::ContractExpr(format!(
            "trailing tokens at position {} in '{input}'",
            p.pos
        )));
    }
    Ok(expr)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scalar {
    Bool,
    U32,
    I32,
    F16,
    F32,
}

impl Scalar {
    fn from_schema(s: &str) -> Self {
        match s {
            "bool" => Self::Bool,
            "u32" | "bv32" => Self::U32,
            "i32" => Self::I32,
            "fp16" => Self::F16,
            _ => Self::F32,
        }
    }

    fn round(self, x: f64) -> f64 {
        match self {
            Self::F32 => f64::from(x as f32),
            Self::F16 => f64::from(crate::f16_bits_to_f32(crate::f32_to_f16_bits_rne(x as f32))),
            Self::I32 => f64::from(x as i64 as i32),
            Self::U32 => f64::from(x as i64 as u32),
            Self::Bool => x,
        }
    }
}

struct Term {
    expr: String,
    value: f64,
}

struct ExpressionContext<'a> {
    types: BTreeMap<String, Scalar>,
    names: &'a BTreeMap<String, (String, bool)>,
    witness: Option<&'a BTreeMap<String, f64>>,
}

impl ExpressionContext<'_> {
    fn inferred(&self, expr: &ContractExpr) -> Option<Scalar> {
        use ContractExpr::*;
        match expr {
            NumLit(_) => None,
            Ident(n) => Some(self.types.get(n).copied().unwrap_or(Scalar::F32)),
            Neg(a) => self.inferred(a),
            Call { name, args } if name == "abs" => args.first().and_then(|a| self.inferred(a)),
            Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div,
                lhs,
                rhs,
            } => self.inferred(lhs).or_else(|| self.inferred(rhs)),
            _ => Some(Scalar::Bool),
        }
    }

    fn term(&self, expr: &ContractExpr, ty: Scalar) -> Result<Term, IrError> {
        use BinOp::*;
        use ContractExpr::*;
        let invalid = || IrError::ContractExpr("incompatible types in contract expression".into());
        if self.inferred(expr).is_some_and(|t| t != ty) {
            return Err(invalid());
        }
        let integer = matches!(ty, Scalar::I32 | Scalar::U32);
        let term = match expr {
            BoolLit(v) => Term {
                expr: v.to_string(),
                value: f64::from(*v),
            },
            NumLit(v) => {
                if ty == Scalar::Bool
                    || (integer && (v.fract() != 0.0 || *v < 0.0 || *v > f64::from(u32::MAX)))
                {
                    return Err(invalid());
                }
                let text = match ty {
                    Scalar::U32 | Scalar::I32 => format!("#x{:08x}", *v as u32),
                    Scalar::F16 => format!(
                        "((_ to_fp 5 11) #x{:04x})",
                        crate::f32_to_f16_bits_rne(*v as f32)
                    ),
                    _ => f32_to_smt2_lit(*v as f32),
                };
                Term {
                    expr: text,
                    value: ty.round(*v),
                }
            }
            Ident(n) => {
                let value = if let Some(env) = self.witness {
                    *env.get(n).ok_or_else(|| {
                        IrError::ContractExpr(format!("missing witness value for {n}"))
                    })?
                } else {
                    0.0
                };
                Term {
                    expr: self
                        .names
                        .get(n)
                        .map(|x| x.0.clone())
                        .unwrap_or_else(|| sanitize_smt_ident(n)),
                    value: ty.round(value),
                }
            }
            Not(inner) | Neg(inner) => {
                let a = self.term(inner, ty)?;
                let (op, val) = if matches!(expr, Not(_)) {
                    ("not", f64::from(a.value == 0.0))
                } else if integer {
                    ("bvneg", ty.round(-a.value))
                } else if ty != Scalar::Bool {
                    ("fp.neg", -a.value)
                } else {
                    return Err(invalid());
                };
                Term {
                    expr: format!("({op} {})", a.expr),
                    value: val,
                }
            }
            Call { name, args } => {
                let [arg] = args.as_slice() else {
                    return Err(invalid());
                };
                let sort = self.inferred(arg).unwrap_or(Scalar::F32);
                if !matches!(sort, Scalar::F16 | Scalar::F32) {
                    return Err(invalid());
                }
                let x = self.term(arg, sort)?;
                let a = x.expr;
                match name.as_str() {
                    "abs" => Term {
                        expr: format!("(fp.abs {a})"),
                        value: x.value.abs(),
                    },
                    "isfinite" => Term {
                        expr: format!("(not (or (fp.isNaN {a}) (fp.isInfinite {a})))"),
                        value: f64::from(x.value.is_finite()),
                    },
                    "isnan" => Term {
                        expr: format!("(fp.isNaN {a})"),
                        value: f64::from(x.value.is_nan()),
                    },
                    "isinf" => Term {
                        expr: format!("(fp.isInfinite {a})"),
                        value: f64::from(x.value.is_infinite()),
                    },
                    _ => {
                        return Err(IrError::ContractExpr(format!(
                            "unsupported contract function {name}"
                        )))
                    }
                }
            }
            Binary { op, lhs, rhs } => {
                let sort = if matches!(op, And | Or) {
                    Scalar::Bool
                } else {
                    self.inferred(lhs)
                        .or_else(|| self.inferred(rhs))
                        .unwrap_or(if ty == Scalar::Bool { Scalar::F32 } else { ty })
                };
                let a = self.term(lhs, sort)?;
                let b = self.term(rhs, sort)?;
                let (x, y) = (a.value, b.value);
                let bv = matches!(sort, Scalar::I32 | Scalar::U32);
                let signed = sort == Scalar::I32;
                if sort == Scalar::Bool && !matches!(op, Eq | Ne | And | Or) {
                    return Err(invalid());
                }
                let (smt, value) = match op {
                    And => ("and", f64::from(x != 0.0 && y != 0.0)),
                    Or => ("or", f64::from(x != 0.0 || y != 0.0)),
                    Eq | Ne => (
                        if bv || sort == Scalar::Bool {
                            "="
                        } else {
                            "fp.eq"
                        },
                        f64::from(x == y),
                    ),
                    Lt => (
                        if signed {
                            "bvslt"
                        } else if bv {
                            "bvult"
                        } else {
                            "fp.lt"
                        },
                        f64::from(x < y),
                    ),
                    Le => (
                        if signed {
                            "bvsle"
                        } else if bv {
                            "bvule"
                        } else {
                            "fp.leq"
                        },
                        f64::from(x <= y),
                    ),
                    Gt => (
                        if signed {
                            "bvsgt"
                        } else if bv {
                            "bvugt"
                        } else {
                            "fp.gt"
                        },
                        f64::from(x > y),
                    ),
                    Ge => (
                        if signed {
                            "bvsge"
                        } else if bv {
                            "bvuge"
                        } else {
                            "fp.geq"
                        },
                        f64::from(x >= y),
                    ),
                    Add => (if bv { "bvadd" } else { "fp.add RNE" }, sort.round(x + y)),
                    Sub => (if bv { "bvsub" } else { "fp.sub RNE" }, sort.round(x - y)),
                    Mul if bv => (
                        "bvmul",
                        sort.round(f64::from((x as i64 as u32).wrapping_mul(y as i64 as u32))),
                    ),
                    Mul => ("fp.mul RNE", sort.round(x * y)),
                    Div if bv => (
                        if signed { "bvsdiv" } else { "bvudiv" },
                        sort.round(if y != 0.0 {
                            (x / y).trunc()
                        } else if signed && x < 0.0 {
                            1.0
                        } else {
                            -1.0
                        }),
                    ),
                    Div => ("fp.div RNE", sort.round(x / y)),
                };
                let text = format!("({smt} {} {})", a.expr, b.expr);
                if *op == Ne {
                    Term {
                        expr: format!("(not {text})"),
                        value: f64::from(value == 0.0),
                    }
                } else {
                    Term { expr: text, value }
                }
            }
        };
        Ok(term)
    }
}

pub fn f32_to_smt2_lit(v: f32) -> String {
    format!("((_ to_fp 8 24) #x{:08x})", v.to_bits())
}

pub fn eval_expr_bool(expr: &ContractExpr, env: &BTreeMap<String, f64>) -> Result<bool, IrError> {
    let ctx = ExpressionContext {
        types: BTreeMap::new(),
        names: &BTreeMap::new(),
        witness: Some(env),
    };
    Ok(ctx.term(expr, Scalar::Bool)?.value != 0.0)
}

pub fn compile_expr_to_smt2(
    expr: &ContractExpr,
    names: &BTreeMap<String, (String, bool)>,
) -> Result<String, IrError> {
    let types = names
        .iter()
        .map(|(k, (_, bv))| (k.clone(), if *bv { Scalar::U32 } else { Scalar::F32 }))
        .collect();
    let ctx = ExpressionContext {
        types,
        names,
        witness: None,
    };
    Ok(ctx
        .term(expr, ctx.inferred(expr).unwrap_or(Scalar::F32))?
        .expr)
}

impl DomainContract {
    fn symbol_types(&self) -> BTreeMap<String, Scalar> {
        self.symbols
            .iter()
            .map(|s| (s.name.clone(), Scalar::from_schema(&s.ty)))
            .collect()
    }

    pub fn compile_clause(
        &self,
        expr: &ContractExpr,
        names: &BTreeMap<String, (String, bool)>,
    ) -> Result<String, IrError> {
        let mut types: BTreeMap<String, Scalar> = names
            .iter()
            .map(|(k, (_, bv))| (k.clone(), if *bv { Scalar::U32 } else { Scalar::F32 }))
            .collect();
        types.extend(self.symbol_types());
        let ctx = ExpressionContext {
            types,
            names,
            witness: None,
        };
        Ok(ctx.term(expr, Scalar::Bool)?.expr)
    }
}

pub fn sanitize_smt_ident(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        out.insert(0, 'v');
    }
    out
}

pub fn collect_expr_idents(expr: &ContractExpr, out: &mut std::collections::BTreeSet<String>) {
    match expr {
        ContractExpr::Ident(n) => {
            out.insert(n.clone());
        }
        ContractExpr::Not(e) | ContractExpr::Neg(e) => collect_expr_idents(e, out),
        ContractExpr::Call { args, .. } => {
            for a in args {
                collect_expr_idents(a, out);
            }
        }
        ContractExpr::Binary { lhs, rhs, .. } => {
            collect_expr_idents(lhs, out);
            collect_expr_idents(rhs, out);
        }
        ContractExpr::BoolLit(_) | ContractExpr::NumLit(_) => {}
    }
}

mod descriptors;
pub mod raytracing;
use descriptors::merge_heap;
pub use descriptors::{
    DescriptorHeap, DescriptorSlot, DescriptorView, HeapMapping, StaticBindings,
};
