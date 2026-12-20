use crate::error::SmtError;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use sv_ir::sha256_hex;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmtQuerySpec {
    pub query_id: String,
    pub logic: String,
    pub declarations: Vec<String>,
    pub assertions: Vec<String>,
    pub pass_id: String,
    pub check_id: String,
    pub unit_id: String,
    pub metadata: BTreeMap<String, String>,
}

impl SmtQuerySpec {
    pub fn new(
        query_id: impl Into<String>,
        pass_id: impl Into<String>,
        check_id: impl Into<String>,
        unit_id: impl Into<String>,
        declarations: Vec<String>,
        assertions: Vec<String>,
    ) -> Self {
        let mut body = String::new();
        for d in &declarations {
            body.push_str(d);
            body.push('\n');
        }
        for a in &assertions {
            body.push_str("(assert ");
            body.push_str(a);
            body.push_str(")\n");
        }
        let logic = infer_smt2_logic(&body);
        Self {
            query_id: query_id.into(),
            logic,
            declarations,
            assertions,
            pass_id: pass_id.into(),
            check_id: check_id.into(),
            unit_id: unit_id.into(),
            metadata: BTreeMap::new(),
        }
    }

    /// Core SMT-LIB 2.6 script without header comments (used for canonical `query_sha256`).
    pub fn core_script(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("(set-logic {})\n", self.logic));
        for d in &self.declarations {
            s.push_str(d.trim());
            s.push('\n');
        }
        for a in &self.assertions {
            s.push_str("(assert ");
            s.push_str(a.trim());
            s.push_str(")\n");
        }
        s.push_str("(check-sat)\n");
        binary_script(s)
    }

    pub fn query_sha256(&self) -> String {
        sha256_hex(self.core_script().as_bytes())
    }

    /// Standalone portable SMT-LIB 2.6 document with metadata comments (passes `validate_portable_smt2`).
    pub fn to_portable_smt2(&self) -> Result<String, SmtError> {
        let core = self.core_script();
        let digest = sha256_hex(core.as_bytes());
        self.portable_document(&core, &digest)
    }

    pub(crate) fn portable_document(&self, core: &str, qhash: &str) -> Result<String, SmtError> {
        // Header values are comments; expression slots accept one balanced term each.
        if [
            &self.query_id,
            &self.pass_id,
            &self.unit_id,
            &self.check_id,
            &self.logic,
        ]
        .into_iter()
        .any(|s| s.contains(['\r', '\n']))
            || self
                .metadata
                .iter()
                .any(|(k, v)| k.contains(['\r', '\n']) || v.contains(['\r', '\n']))
        {
            return Err(SmtError::Portability("multiline query metadata".into()));
        }
        for term in self.assertions.iter().chain(&self.declarations) {
            let t = term.trim();
            if t.is_empty()
                || t.contains([';', '"', '|'])
                || next_sexpr_token(t, 0).is_none_or(|(_, end)| end != t.len())
            {
                return Err(SmtError::Portability("expected one SMT term".into()));
            }
        }
        if !self
            .logic
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'_')
            || self.logic.is_empty()
            || self.declarations.iter().any(|d| {
                let head = d
                    .trim()
                    .strip_prefix('(')
                    .and_then(|s| s.split_whitespace().next());
                !matches!(head, Some("declare-const" | "declare-fun" | "define-fun"))
            })
        {
            return Err(SmtError::Portability(
                "invalid logic or non-declaration command".into(),
            ));
        }
        let mut doc = String::new();
        doc.push_str("; shader-verifier portable SMT-LIB 2.6 query\n");
        doc.push_str(&format!("; query_id: {}\n", self.query_id));
        doc.push_str(&format!("; query_sha256: {qhash}\n"));
        doc.push_str(&format!("; pass_id: {}\n", self.pass_id));
        doc.push_str(&format!("; check_id: {}\n", self.check_id));
        doc.push_str(&format!("; unit_id: {}\n", self.unit_id));
        doc.push_str(&format!("; logic: {}\n", self.logic));
        for (k, v) in &self.metadata {
            doc.push_str(&format!("; {k}: {v}\n"));
        }
        doc.push_str(core);
        let issues = validate_portable_smt2(&doc);
        if !issues.is_empty() {
            return Err(SmtError::Portability(issues.join("; ")));
        }
        Ok(doc)
    }

    /// Transient solver stdin payload requesting model extraction on SAT.
    pub fn to_solver_stdin_with_model(&self) -> Result<String, SmtError> {
        let doc = self.to_portable_smt2()?;
        Ok(format!(
            "(set-option :produce-models true)\n{doc}(get-model)\n"
        ))
    }

    pub fn uses_fp16(&self) -> bool {
        let body = self.core_script();
        body.contains("Float16")
            || body.contains("FloatingPoint 5 11")
            || body.contains("to_fp 5 11")
            || body.contains("to_fp_unsigned 5 11")
    }
}

// Raw contract terms and legacy producers can contain associative n-ary
// applications. Normalize before hashing, solving and exporting the same bytes.
// Quoted strings and comments are forbidden in query slots. Leave malformed
// terms intact for the portability gate, including zero/unary applications.
fn binary_script(script: String) -> String {
    use sv_ir::smt_expr::{balanced_and, balanced_or, binary_connectives};
    if binary_connectives(&script) || script.contains([';', '"', '|']) {
        return script;
    }
    let mut out = String::with_capacity(script.len());
    let mut stack = Vec::new();
    for ch in script.chars() {
        if ch == '(' {
            if stack.len() >= 4096 {
                return script;
            }
            stack.push(out.len());
        } else if ch == ')' {
            let Some(start) = stack.pop() else {
                return script;
            };
            let form = &out[start + 1..];
            if let Some((op @ ("and" | "or"), mut pos)) = next_sexpr_token(form, 0) {
                let mut args = vec![];
                while let Some((arg, end)) = next_sexpr_token(form, pos) {
                    if end <= pos {
                        return script;
                    }
                    args.push(arg.to_owned());
                    pos = end;
                }
                if args.len() > 2 {
                    let term = if op == "and" {
                        balanced_and(&args)
                    } else {
                        balanced_or(&args)
                    };
                    out.truncate(start);
                    out.push_str(&term);
                    continue;
                }
            }
        }
        out.push(ch);
    }
    out
}

/// Strip `;` line comments while preserving `"..."` and `|...|` tokens.
pub fn strip_smt2_comments(smt2: &str) -> String {
    let mut out = String::with_capacity(smt2.len());
    for line in smt2.lines() {
        let bytes = line.as_bytes();
        let mut in_str = false;
        let mut in_pipe = false;
        let mut cut = bytes.len();
        for (i, &b) in bytes.iter().enumerate() {
            if b == b'"' && !in_pipe {
                in_str = !in_str;
            } else if b == b'|' && !in_str {
                in_pipe = !in_pipe;
            } else if b == b';' && !in_str && !in_pipe {
                cut = i;
                break;
            }
        }
        out.push_str(&line[..cut]);
        out.push('\n');
    }
    out
}

/// Check the portable subset of SMT-LIB shared by the solver backends.
pub fn validate_portable_smt2(smt2: &str) -> Vec<String> {
    let body = strip_smt2_comments(smt2);
    let mut issues = Vec::new();

    if !sv_ir::smt_expr::binary_connectives(&body) {
        issues.push("SMT-LIB and/or require exactly two operands".into());
    }
    // Check forbidden vendor directives by scanning S-expression heads.
    let forbidden_heads = [
        ("z3-eval", "eval"),
        ("z3-simplify", "simplify"),
        ("z3-check-sat-using", "check-sat-using"),
        ("z3-apply", "apply"),
        ("z3-declare-rel", "declare-rel"),
        ("z3-rule", "rule"),
        ("z3-query", "query"),
    ];
    let forbidden_set_option_prefixes = [
        ("z3-fixedpoint", ":fixedpoint."),
        ("z3-smt-opt", ":smt."),
        ("z3-timeout-opt", ":timeout"),
        ("cvc5-opt", ":produce-abducts"),
        ("cvc5-opt", ":sygus"),
        ("cvc5-opt", ":fp-exp"),
        ("cvc5-opt", ":tlimit"),
        ("bitwuzla-opt", ":bv-solver"),
        ("bitwuzla-opt", ":sat-solver"),
        ("bitwuzla-opt", ":rewrite-level"),
    ];

    let bytes = body.as_bytes();
    let mut depth: i64 = 0;
    let mut in_str = false;
    let mut in_pipe = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' && !in_pipe {
            in_str = !in_str;
            i += 1;
            continue;
        }
        if b == b'|' && !in_str {
            in_pipe = !in_pipe;
            i += 1;
            continue;
        }
        if !in_str && !in_pipe {
            if b == b'(' {
                depth += 1;
                // Extract head token right after '('
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let start = j;
                while j < bytes.len()
                    && !bytes[j].is_ascii_whitespace()
                    && bytes[j] != b'('
                    && bytes[j] != b')'
                {
                    j += 1;
                }
                let head = &body[start..j];
                if head.starts_with("dbg-") {
                    issues
                        .push("non-portable vendor directive detected: dbg-directive".to_string());
                }
                for (label, pat) in forbidden_heads {
                    if head == pat {
                        issues.push(format!("non-portable vendor directive detected: {label}"));
                    }
                }
                if head == "set-option" {
                    let mut k = j;
                    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    let opt_start = k;
                    while k < bytes.len()
                        && !bytes[k].is_ascii_whitespace()
                        && bytes[k] != b'('
                        && bytes[k] != b')'
                    {
                        k += 1;
                    }
                    let opt = &body[opt_start..k];
                    for (label, prefix) in forbidden_set_option_prefixes {
                        if opt == prefix
                            || (prefix.ends_with('.') && opt.starts_with(prefix))
                            || (label != "z3-timeout-opt" && opt.starts_with(prefix))
                        {
                            issues.push(format!("non-portable vendor directive detected: {label}"));
                        }
                    }
                }
            } else if b == b')' {
                depth -= 1;
                if depth < 0 {
                    issues
                        .push("unbalanced parentheses in SMT-LIB 2 query (extra ')')".to_string());
                    break;
                }
            }
        }
        i += 1;
    }
    if depth > 0 {
        issues.push(format!(
            "unbalanced parentheses in SMT-LIB 2 query ({depth} unclosed '(')"
        ));
    }
    issues
}

/// Infer standard SMT-LIB 2.6 logic string (`QF_BV`, `QF_FP`, `QF_BVFP`, `QF_ABV`, `QF_ABVFP`, `QF_UFBVFP`).
pub fn infer_smt2_logic(smt2: &str) -> String {
    let body = strip_smt2_comments(smt2);
    let uses_fp = body.contains("Float16")
        || body.contains("Float32")
        || body.contains("Float64")
        || body.contains("FloatingPoint")
        || body.contains("to_fp")
        || body.contains("fp.");
    let uses_bv = body.contains("BitVec")
        || body.contains("#x")
        || body.contains("#b")
        || body.contains("bvadd")
        || body.contains("bvsub")
        || body.contains("bvmul")
        || body.contains("bvudiv")
        || body.contains("bvsdiv")
        || body.contains("bvurem")
        || body.contains("bvsrem")
        || body.contains("bvult")
        || body.contains("bvule")
        || body.contains("bvugt")
        || body.contains("bvuge")
        || body.contains("bvslt")
        || body.contains("bvsle")
        || body.contains("bvsgt")
        || body.contains("bvsge")
        || body.contains("bvshl")
        || body.contains("bvlshr")
        || body.contains("bvashr")
        || body.contains("bvand")
        || body.contains("bvor")
        || body.contains("bvxor")
        || body.contains("bvnot")
        || body.contains("bvneg")
        || body.contains("zero_extend")
        || body.contains("sign_extend")
        || body.contains("extract")
        || body.contains("concat");
    let uses_arrays =
        body.contains("(Array ") || body.contains("(select ") || body.contains("(store ");
    let uses_uf = body.lines().any(|line| {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("(declare-fun ") {
            if let Some(idx) = rest.find('(') {
                let after = rest[idx + 1..].trim_start();
                return !after.starts_with(')');
            }
        }
        false
    });
    let has_quant = body.contains("(forall ") || body.contains("(exists ");
    let prefix = if has_quant { "" } else { "QF_" };

    if uses_bv || uses_fp {
        let mut core = String::new();
        if uses_arrays {
            core.push('A');
        }
        if uses_uf {
            core.push_str("UF");
        }
        if uses_bv {
            core.push_str("BV");
        }
        if uses_fp {
            core.push_str("FP");
        }
        return format!("{prefix}{core}");
    }
    if uses_uf {
        return format!("{prefix}{}", if uses_arrays { "AUF" } else { "UF" });
    }
    "QF_BV".to_string()
}

/// Parsed scalar value from an SMT solver model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SmtModelValue {
    Bool(bool),
    Bv {
        value: u64,
        width: u16,
        hex: String,
    },
    F32 {
        bits: u32,
        value: Option<f64>,
        hex: String,
    },
    F16 {
        bits: u16,
        value: Option<f64>,
        hex: String,
    },
    F64 {
        bits: u64,
        value: Option<f64>,
        hex: String,
    },
    Raw(String),
}

impl SmtModelValue {
    pub fn to_json_value(&self) -> Value {
        match self {
            SmtModelValue::Bool(b) => json!(b),
            SmtModelValue::Bv { value, .. } => json!(value),
            SmtModelValue::F32 { value: Some(f), .. } => json!(f),
            SmtModelValue::F32 { hex, .. } => json!(hex),
            SmtModelValue::F16 { value: Some(f), .. } => json!(f),
            SmtModelValue::F16 { hex, .. } => json!(hex),
            SmtModelValue::F64 { value: Some(f), .. } => json!(f),
            SmtModelValue::F64 { hex, .. } => json!(hex),
            SmtModelValue::Raw(s) => json!(s),
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            SmtModelValue::Bv { value, .. } => Some(*value),
            SmtModelValue::Bool(b) => Some(if *b { 1 } else { 0 }),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            SmtModelValue::F32 { bits, .. } => Some(f32::from_bits(*bits)),
            SmtModelValue::F16 { bits, .. } => Some(f16_bits_to_f32(*bits)),
            SmtModelValue::F64 { bits, .. } => Some(f64::from_bits(*bits) as f32),
            SmtModelValue::Bv {
                value, width: 32, ..
            } => Some(f32::from_bits(*value as u32)),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            SmtModelValue::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

pub use sv_ir::{f16_bits_to_f32, f32_to_f16_bits_rne};

/// Parse a single SMT-LIB2 constant term string into `SmtModelValue`.
pub fn parse_smt_term(raw: &str) -> SmtModelValue {
    let s = raw.trim();
    if s == "true" {
        return SmtModelValue::Bool(true);
    }
    if s == "false" {
        return SmtModelValue::Bool(false);
    }
    if let Some(hex_str) = s.strip_prefix("#x") {
        let width = (hex_str.len() * 4) as u16;
        if let Ok(v) = u64::from_str_radix(hex_str, 16) {
            return SmtModelValue::Bv {
                value: v,
                width,
                hex: format!("0x{hex_str}"),
            };
        }
    }
    if let Some(bin_str) = s.strip_prefix("#b") {
        let width = bin_str.len() as u16;
        if let Ok(v) = u64::from_str_radix(bin_str, 2) {
            return SmtModelValue::Bv {
                value: v,
                width,
                hex: format!("0x{v:x}"),
            };
        }
    }
    // Floating-point special values: (_ +zero 8 24), (_ -zero 8 24), (_ +oo 8 24), (_ -oo 8 24), (_ NaN 8 24)
    if s.starts_with("(_ ") && s.ends_with(')') {
        let inner = s[3..s.len() - 1].trim();
        let parts: Vec<&str> = inner.split_whitespace().collect();
        if parts.len() == 3 {
            let kind = parts[0];
            let eb: u32 = parts[1].parse().unwrap_or(0);
            let sb: u32 = parts[2].parse().unwrap_or(0);
            if eb == 8 && sb == 24 {
                let bits = match kind {
                    "+zero" => 0x0000_0000u32,
                    "-zero" => 0x8000_0000u32,
                    "+oo" => 0x7f80_0000u32,
                    "-oo" => 0xff80_0000u32,
                    "NaN" => 0x7fc0_0000u32,
                    _ => return SmtModelValue::Raw(s.to_string()),
                };
                let f = f32::from_bits(bits);
                return SmtModelValue::F32 {
                    bits,
                    value: if f.is_finite() {
                        Some(f64::from(f))
                    } else {
                        None
                    },
                    hex: format!("0x{bits:08x}"),
                };
            } else if eb == 5 && sb == 11 {
                let bits = match kind {
                    "+zero" => 0x0000u16,
                    "-zero" => 0x8000u16,
                    "+oo" => 0x7c00u16,
                    "-oo" => 0xfc00u16,
                    "NaN" => 0x7e00u16,
                    _ => return SmtModelValue::Raw(s.to_string()),
                };
                let f = f16_bits_to_f32(bits);
                return SmtModelValue::F16 {
                    bits,
                    value: if f.is_finite() {
                        Some(f64::from(f))
                    } else {
                        None
                    },
                    hex: format!("0x{bits:04x}"),
                };
            } else if eb == 11 && sb == 53 {
                let bits = match kind {
                    "+zero" => 0x0000_0000_0000_0000u64,
                    "-zero" => 0x8000_0000_0000_0000u64,
                    "+oo" => 0x7ff0_0000_0000_0000u64,
                    "-oo" => 0xfff0_0000_0000_0000u64,
                    "NaN" => 0x7ff8_0000_0000_0000u64,
                    _ => return SmtModelValue::Raw(s.to_string()),
                };
                let f = f64::from_bits(bits);
                return SmtModelValue::F64 {
                    bits,
                    value: if f.is_finite() { Some(f) } else { None },
                    hex: format!("0x{bits:016x}"),
                };
            }
        }
    }
    // (fp #bS #bE #bM) or (fp #bS #xE #bM)
    if s.starts_with("(fp ") && s.ends_with(')') {
        let inner = s[4..s.len() - 1].trim();
        let parts: Vec<&str> = inner.split_whitespace().collect();
        if parts.len() == 3 {
            if let (Some((sv, sw)), Some((ev, ew)), Some((mv, mw))) = (
                parse_bv_lit(parts[0]),
                parse_bv_lit(parts[1]),
                parse_bv_lit(parts[2]),
            ) {
                match (sw, ew, mw) {
                    (1, 5, 10) => {
                        let b = ((sv << 15) | (ev << 10) | mv) as u16;
                        let f = f16_bits_to_f32(b);
                        return SmtModelValue::F16 {
                            bits: b,
                            value: if f.is_finite() {
                                Some(f64::from(f))
                            } else {
                                None
                            },
                            hex: format!("0x{b:04x}"),
                        };
                    }
                    (1, 8, 23) => {
                        let b = ((sv << 31) | (ev << 23) | mv) as u32;
                        let f = f32::from_bits(b);
                        return SmtModelValue::F32 {
                            bits: b,
                            value: if f.is_finite() {
                                Some(f64::from(f))
                            } else {
                                None
                            },
                            hex: format!("0x{b:08x}"),
                        };
                    }
                    (1, 11, 52) => {
                        let bits = (sv << 63) | (ev << 52) | mv;
                        let f = f64::from_bits(bits);
                        return SmtModelValue::F64 {
                            bits,
                            value: if f.is_finite() { Some(f) } else { None },
                            hex: format!("0x{bits:016x}"),
                        };
                    }
                    _ => {}
                }
            }
        }
    }
    SmtModelValue::Raw(s.to_string())
}

fn parse_bv_lit(tok: &str) -> Option<(u64, u32)> {
    if let Some(b) = tok.strip_prefix("#b") {
        let v = u64::from_str_radix(b, 2).ok()?;
        Some((v, b.len() as u32))
    } else if let Some(h) = tok.strip_prefix("#x") {
        let v = u64::from_str_radix(h, 16).ok()?;
        Some((v, (h.len() * 4) as u32))
    } else {
        None
    }
}

/// Extract `(define-fun <name> () <sort> <body>)` entries from an SMT-LIB2 `(get-model)` response.
pub fn parse_smt_model_sexpr(
    model_text: &str,
) -> (BTreeMap<String, SmtModelValue>, BTreeMap<String, String>) {
    let mut parsed = BTreeMap::new();
    let mut raw_map = BTreeMap::new();
    let bytes = model_text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"(define-fun ") {
            let start = i;
            if let Some(end) = find_matching_paren(model_text, start) {
                let form = &model_text[start + 1..end]; // strip outer parens
                if let Some((name, body)) = extract_define_fun_body(form) {
                    let clean_name = name.trim_matches('|').to_string();
                    let body_trim = body.trim().to_string();
                    parsed.insert(clean_name.clone(), parse_smt_term(&body_trim));
                    raw_map.insert(clean_name, body_trim);
                }
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }
    (parsed, raw_map)
}

fn find_matching_paren(s: &str, open_idx: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0i64;
    let mut in_str = false;
    let mut in_pipe = false;
    for (i, &b) in bytes.iter().enumerate().skip(open_idx) {
        if b == b'"' && !in_pipe {
            in_str = !in_str;
        } else if b == b'|' && !in_str {
            in_pipe = !in_pipe;
        } else if !in_str && !in_pipe {
            if b == b'(' {
                depth += 1;
            } else if b == b')' {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
        }
    }
    None
}

pub(crate) fn single_expression(text: &str) -> bool {
    next_sexpr_token(text, 0).is_some_and(|(_, end)| end == text.len()) && text.ends_with(')')
}

fn next_sexpr_token(s: &str, mut pos: usize) -> Option<(&str, usize)> {
    let bytes = s.as_bytes();
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    if pos >= bytes.len() {
        return None;
    }
    if bytes[pos] == b'(' {
        let end = find_matching_paren(s, pos)?;
        Some((&s[pos..=end], end + 1))
    } else if bytes[pos] == b'|' {
        let end = s[pos + 1..].find('|')? + pos + 1;
        Some((&s[pos..=end], end + 1))
    } else {
        let start = pos;
        while pos < bytes.len()
            && !bytes[pos].is_ascii_whitespace()
            && bytes[pos] != b'('
            && bytes[pos] != b')'
        {
            pos += 1;
        }
        Some((&s[start..pos], pos))
    }
}

fn extract_define_fun_body(form: &str) -> Option<(&str, &str)> {
    let (kw, p1) = next_sexpr_token(form, 0)?;
    if kw != "define-fun" {
        return None;
    }
    let (name, p2) = next_sexpr_token(form, p1)?;
    let (params, p3) = next_sexpr_token(form, p2)?;
    if params.trim() != "()" {
        return None; // skip parametric helper functions
    }
    let (_sort, p4) = next_sexpr_token(form, p3)?;
    let (body, _p5) = next_sexpr_token(form, p4)?;
    Some((name, body))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_associative_input_has_one_binary_replay_script() {
        let term = "(and a (or b c (and d e f)) g)";
        assert!(!validate_portable_smt2(term).is_empty());
        let q = SmtQuerySpec::new("p", "p", "p", "u", vec![], vec![term.into()]);
        let doc = q.to_portable_smt2().unwrap();
        assert!(doc.contains("(and a (and (or b (or c (and d (and e f)))) g))"));
        assert!(doc.contains(&q.query_sha256()));
        assert!(doc.ends_with(&q.core_script()));
    }

    #[test]
    fn parse_smt_term_fp_guards_non_ieee_and_wide_shifts() {
        // Valid IEEE F32 1.0 = (fp #b0 #x7f #b00000000000000000000000)
        assert!(matches!(
            parse_smt_term("(fp #b0 #x7f #b00000000000000000000000)"),
            SmtModelValue::F32 {
                bits: 0x3f80_0000,
                ..
            }
        ));
        // Wide FP literal with ew + mw >= 64 must not shift-overflow panic.
        assert!(matches!(
            parse_smt_term("(fp #b0 #x0000000000000000 #x0000000000000000)"),
            SmtModelValue::Raw(_)
        ));
        // Non-IEEE bit split with total == 32 (sw=2, ew=8, mw=22) must fall back to Raw.
        assert!(matches!(
            parse_smt_term("(fp #b00 #x7f #b0000000000000000000000)"),
            SmtModelValue::Raw(_)
        ));
    }
}
