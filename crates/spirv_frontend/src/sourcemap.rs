use crate::error::SpirvError;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use sv_ir::{IncludeFrame, MacroFrame, ProvenanceEntry};

fn norm_path(s: &str) -> String {
    s.replace('\\', "/")
}

#[derive(Debug, Clone, Default)]
pub struct MacroMapIndex {
    pub files: Vec<String>,
    pub by_span_id: BTreeMap<String, Value>,
    pub by_pp_line: BTreeMap<(String, u32), Vec<Value>>,
    pub by_pp_line_anyfile: BTreeMap<u32, Vec<Value>>,
}

impl MacroMapIndex {
    pub fn from_json(data: &Value) -> Self {
        let mut idx = Self::default();
        if let Some(arr) = data.get("files").and_then(Value::as_array) {
            for f in arr {
                if let Some(s) = f.as_str() {
                    idx.files.push(norm_path(s));
                }
            }
        }
        let entries = data
            .get("spans")
            .or_else(|| data.get("entries"))
            .or_else(|| data.get("tokens"))
            .or_else(|| data.get("mappings"))
            .and_then(Value::as_array);

        if let Some(list) = entries {
            for item in list {
                if !item.is_object() {
                    continue;
                }
                if let Some(id_val) = item
                    .get("id")
                    .or_else(|| item.get("span_id"))
                    .or_else(|| item.get("token_origin_id"))
                {
                    let key = value_to_key(id_val);
                    if !key.is_empty() {
                        idx.by_span_id.insert(key, item.clone());
                    }
                }
                if let Some(pp_line) = item
                    .get("pp_line")
                    .or_else(|| item.get("preprocessed_line"))
                    .and_then(Value::as_u64)
                {
                    let line = pp_line as u32;
                    let pp_file = item
                        .get("pp_file")
                        .or_else(|| item.get("preprocessed_file"))
                        .or_else(|| item.get("expanded_file"))
                        .map(|v| idx.resolve_file_ref(v))
                        .unwrap_or_default();
                    idx.by_pp_line
                        .entry((pp_file, line))
                        .or_default()
                        .push(item.clone());
                    idx.by_pp_line_anyfile
                        .entry(line)
                        .or_default()
                        .push(item.clone());
                }
            }
        }
        idx
    }

    pub fn resolve_file_ref(&self, v: &Value) -> String {
        if let Some(i) = v.as_u64() {
            if let Some(f) = self.files.get(i as usize) {
                return f.clone();
            }
        }
        if let Some(s) = v.as_str() {
            return norm_path(s);
        }
        String::new()
    }

    pub fn lookup_by_id(&self, id: &Value) -> Option<&Value> {
        let key = value_to_key(id);
        self.by_span_id.get(&key)
    }

    pub fn lookup_preprocessed(&self, pp_line: u32, pp_col: u32, pp_file: &str) -> Option<&Value> {
        let candidates = self
            .by_pp_line
            .get(&(norm_path(pp_file), pp_line))
            .or_else(|| self.by_pp_line_anyfile.get(&pp_line))?;
        if candidates.is_empty() {
            return None;
        }
        let mut best: Option<&Value> = None;
        let mut best_width = u64::MAX;
        for c in candidates {
            let cs = c
                .get("pp_col_start")
                .or_else(|| c.get("pp_col"))
                .or_else(|| c.get("preprocessed_col"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let ce = c
                .get("pp_col_end")
                .or_else(|| c.get("pp_col"))
                .or_else(|| c.get("preprocessed_col"))
                .and_then(Value::as_u64)
                .unwrap_or(cs);
            let col = u64::from(pp_col);
            if cs <= col && col <= ce.max(cs) {
                let w = ce.saturating_sub(cs);
                if w < best_width {
                    best_width = w;
                    best = Some(c);
                }
            }
        }
        if best.is_some() {
            return best;
        }
        // Nearest preceding token on the same preprocessed line
        candidates
            .iter()
            .filter(|c| {
                c.get("pp_col_start")
                    .or_else(|| c.get("pp_col"))
                    .or_else(|| c.get("preprocessed_col"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    <= u64::from(pp_col)
            })
            .max_by_key(|c| {
                c.get("pp_col_start")
                    .or_else(|| c.get("pp_col"))
                    .or_else(|| c.get("preprocessed_col"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            })
            .or_else(|| candidates.first())
    }
}

fn value_to_key(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        _ => String::new(),
    }
}

#[derive(Debug, Clone, Default)]
pub struct SourceMapResolver {
    pub has_sourcemap: bool,
    pub mapping_broken: bool,
    pub mapping_broken_reason: String,
    pub expected_spv_sha256: String,
    pub files: Vec<String>,
    pub macro_map: MacroMapIndex,
    pub by_word_offset: BTreeMap<u32, Vec<Value>>,
    pub by_result_id: BTreeMap<u32, Vec<Value>>,
}

impl SourceMapResolver {
    pub fn empty(spv_sha256: String) -> Self {
        Self {
            expected_spv_sha256: spv_sha256.to_ascii_lowercase(),
            ..Default::default()
        }
    }

    pub fn from_files(
        sourcemap_path: Option<&Path>,
        macro_map_path: Option<&Path>,
        expected_spv_sha256: &str,
    ) -> Result<Self, SpirvError> {
        let mut res = Self::empty(expected_spv_sha256.to_string());
        if let Some(mm_path) = macro_map_path {
            if mm_path.is_file() {
                let txt = std::fs::read_to_string(mm_path)?;
                let val: Value = serde_json::from_str(&txt)?;
                res.macro_map = MacroMapIndex::from_json(&val);
            }
        }
        if let Some(sm_path) = sourcemap_path {
            if sm_path.is_file() {
                let txt = std::fs::read_to_string(sm_path)?;
                let val: Value = serde_json::from_str(&txt)?;
                res.has_sourcemap = true;
                res.load_sourcemap_json(&val);
            }
        }
        Ok(res)
    }

    fn load_sourcemap_json(&mut self, data: &Value) {
        let Some(obj) = data.as_object() else {
            self.mapping_broken = true;
            self.mapping_broken_reason = "sourcemap root is not a JSON object".to_string();
            return;
        };
        let mod_hash = obj
            .get("final_module_sha256")
            .or_else(|| obj.get("module_sha256"))
            .or_else(|| obj.get("spv_sha256"))
            .or_else(|| obj.get("module_hash"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        if let Some(arr) = obj.get("files").and_then(Value::as_array) {
            for f in arr {
                if let Some(s) = f.as_str() {
                    self.files.push(norm_path(s));
                }
            }
        }
        if !self.expected_spv_sha256.is_empty()
            && !mod_hash.is_empty()
            && mod_hash != self.expected_spv_sha256
        {
            self.mapping_broken = true;
            self.mapping_broken_reason = format!(
                "module hash mismatch: sourcemap={} vs spv={}",
                &mod_hash[..mod_hash.len().min(12)],
                &self.expected_spv_sha256[..self.expected_spv_sha256.len().min(12)]
            );
            return;
        }

        // Layout A & C: instructions / entries array
        if let Some(insts) = obj
            .get("instructions")
            .or_else(|| obj.get("entries"))
            .and_then(Value::as_array)
        {
            for inst in insts {
                let Some(iobj) = inst.as_object() else {
                    continue;
                };
                let sources = extract_sources(inst, iobj);
                if sources.is_empty() {
                    continue;
                }
                if let Some(wo) = iobj
                    .get("word_offset")
                    .or_else(|| iobj.get("offset"))
                    .and_then(Value::as_u64)
                {
                    self.by_word_offset
                        .entry(wo as u32)
                        .or_default()
                        .extend(sources.clone());
                }
                if let Some(rid) = iobj.get("result_id").and_then(Value::as_u64) {
                    if rid > 0 {
                        self.by_result_id
                            .entry(rid as u32)
                            .or_default()
                            .extend(sources);
                    }
                }
            }
        }

        // Layout B: word_offsets / by_word_offset / mappings dict
        if let Some(map) = obj
            .get("word_offsets")
            .or_else(|| obj.get("by_word_offset"))
            .or_else(|| obj.get("mappings"))
            .and_then(Value::as_object)
        {
            for (k, val) in map {
                if let Ok(wo) = k.parse::<u32>() {
                    let clean = extract_sources_from_val(val);
                    if !clean.is_empty() {
                        self.by_word_offset.entry(wo).or_default().extend(clean);
                    }
                }
            }
        }

        // Optional by_result_id / result_ids dict
        if let Some(map) = obj
            .get("by_result_id")
            .or_else(|| obj.get("result_ids"))
            .and_then(Value::as_object)
        {
            for (k, val) in map {
                if let Ok(rid) = k.parse::<u32>() {
                    let clean = extract_sources_from_val(val);
                    if !clean.is_empty() {
                        self.by_result_id.entry(rid).or_default().extend(clean);
                    }
                }
            }
        }
    }

    fn resolve_file(&self, val: Option<&Value>) -> String {
        let Some(v) = val else {
            return String::new();
        };
        if let Some(idx) = v.as_u64() {
            if let Some(f) = self.files.get(idx as usize) {
                return f.clone();
            }
            return self.macro_map.resolve_file_ref(v);
        }
        if let Some(s) = v.as_str() {
            return norm_path(s);
        }
        String::new()
    }

    pub fn resolve(
        &self,
        id_prefix: &str,
        word_offset: Option<u32>,
        result_id: Option<u32>,
        role: &str,
        raw_symbol: &str,
        fallback_opline: Option<(&str, u32, u32)>,
    ) -> Vec<ProvenanceEntry> {
        let inst_ref = match (word_offset, result_id) {
            (Some(w), Some(r)) => format!("word_offset={w},result_id=%{r}"),
            (Some(w), None) => format!("word_offset={w}"),
            (None, Some(r)) => format!("result_id=%{r}"),
            (None, None) => String::new(),
        };

        if self.mapping_broken {
            return vec![ProvenanceEntry {
                id: format!("{id_prefix}_broken"),
                role: role.to_string(),
                symbol: raw_symbol.to_string(),
                backend_kind: "spirv".to_string(),
                backend_inst_ref: inst_ref,
                artifact_sha256: self.expected_spv_sha256.clone(),
                mapping_missing: true,
                mapping_missing_reason: self.mapping_broken_reason.clone(),
                ..Default::default()
            }];
        }

        let origins: Option<&Vec<Value>> = word_offset
            .and_then(|wo| self.by_word_offset.get(&wo))
            .or_else(|| result_id.and_then(|rid| self.by_result_id.get(&rid)));

        if let Some(origs) = origins {
            let mut out = Vec::new();
            let mut seen = BTreeSet::new();
            for (idx, orig) in origs.iter().enumerate() {
                let entry = self.origin_to_entry(
                    &format!("{id_prefix}_{idx}"),
                    orig,
                    role,
                    raw_symbol,
                    &inst_ref,
                );
                let sig = (
                    entry.file.clone(),
                    entry.line,
                    entry.col,
                    entry
                        .macro_stack
                        .iter()
                        .map(|m| (m.macro_name.clone(), m.call_file.clone(), m.call_line))
                        .collect::<Vec<_>>(),
                    entry.mapping_missing,
                );
                if seen.insert(sig) {
                    out.push(entry);
                }
            }
            if !out.is_empty() {
                return out;
            }
        }

        if let Some((fb_file, fb_line, fb_col)) = fallback_opline {
            if !fb_file.is_empty() && fb_line > 0 {
                return vec![ProvenanceEntry {
                    id: format!("{id_prefix}_opline"),
                    file: norm_path(fb_file),
                    line: fb_line,
                    col: fb_col,
                    role: role.to_string(),
                    symbol: raw_symbol.to_string(),
                    backend_kind: "spirv".to_string(),
                    backend_inst_ref: inst_ref,
                    artifact_sha256: self.expected_spv_sha256.clone(),
                    mapping_missing: false,
                    ..Default::default()
                }];
            }
        }

        vec![ProvenanceEntry {
            id: format!("{id_prefix}_unmapped"),
            role: role.to_string(),
            symbol: raw_symbol.to_string(),
            backend_kind: "spirv".to_string(),
            backend_inst_ref: inst_ref,
            artifact_sha256: self.expected_spv_sha256.clone(),
            mapping_missing: true,
            mapping_missing_reason: "no sourcemap or OpLine entry for SPIR-V instruction"
                .to_string(),
            ..Default::default()
        }]
    }

    fn origin_to_entry(
        &self,
        id: &str,
        orig: &Value,
        role: &str,
        raw_symbol: &str,
        inst_ref: &str,
    ) -> ProvenanceEntry {
        if orig
            .get("mapping_missing")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return ProvenanceEntry {
                id: id.to_string(),
                role: role.to_string(),
                symbol: raw_symbol.to_string(),
                backend_kind: "spirv".to_string(),
                backend_inst_ref: inst_ref.to_string(),
                artifact_sha256: self.expected_spv_sha256.clone(),
                mapping_missing: true,
                mapping_missing_reason: orig
                    .get("mapping_missing_reason")
                    .and_then(Value::as_str)
                    .unwrap_or("mapping_missing in sourcemap")
                    .to_string(),
                ..Default::default()
            };
        }

        let macro_entry = orig
            .get("macro_span_id")
            .or_else(|| orig.get("token_origin_id"))
            .and_then(|idv| self.macro_map.lookup_by_id(idv))
            .or_else(|| {
                let pp_line = orig
                    .get("pp_line")
                    .or_else(|| orig.get("preprocessed_line"))
                    .and_then(Value::as_u64)?;
                let pp_col = orig
                    .get("pp_col")
                    .or_else(|| orig.get("pp_col_start"))
                    .or_else(|| orig.get("preprocessed_col"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32;
                let pp_file = self.resolve_file(
                    orig.get("pp_file")
                        .or_else(|| orig.get("preprocessed_file"))
                        .or_else(|| orig.get("expanded_file")),
                );
                self.macro_map
                    .lookup_preprocessed(pp_line as u32, pp_col, &pp_file)
            });

        let phys = orig.get("physical").and_then(Value::as_object);
        let mut file_str = self.resolve_file(phys.and_then(|p| p.get("file")).or_else(|| {
            orig.get("physical_file")
                .or_else(|| orig.get("file"))
                .or_else(|| orig.get("file_id"))
        }));
        let mut line = phys
            .and_then(|p| p.get("line"))
            .or_else(|| orig.get("physical_line"))
            .or_else(|| orig.get("line"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let mut col = phys
            .and_then(|p| p.get("col"))
            .or_else(|| orig.get("physical_col"))
            .or_else(|| orig.get("col"))
            .or_else(|| orig.get("column"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;

        let mut macro_stack = parse_macro_stack(
            orig.get("macro_stack")
                .or_else(|| orig.get("macro_call_stack")),
            &self.files,
            &self.macro_map.files,
        );
        let mut include_chain = parse_include_chain(
            orig.get("include_chain"),
            &self.files,
            &self.macro_map.files,
        );

        if let Some(me) = macro_entry {
            let mp = me.get("physical").and_then(Value::as_object);
            let m_file = self.macro_map.resolve_file_ref(
                mp.and_then(|p| p.get("file"))
                    .or_else(|| me.get("physical_file"))
                    .or_else(|| me.get("def_file"))
                    .or_else(|| me.get("file"))
                    .or_else(|| me.get("file_id"))
                    .unwrap_or(&Value::Null),
            );
            let m_line = mp
                .and_then(|p| p.get("line"))
                .or_else(|| me.get("physical_line"))
                .or_else(|| me.get("def_line"))
                .or_else(|| me.get("line"))
                .and_then(Value::as_u64)
                .unwrap_or(0) as u32;
            let m_col = mp
                .and_then(|p| p.get("col"))
                .or_else(|| me.get("physical_col"))
                .or_else(|| me.get("def_col"))
                .or_else(|| me.get("col"))
                .or_else(|| me.get("column"))
                .and_then(Value::as_u64)
                .unwrap_or(0) as u32;
            if file_str.is_empty() && !m_file.is_empty() {
                file_str = m_file;
            }
            if line == 0 && m_line > 0 {
                line = m_line;
            }
            if col == 0 && m_col > 0 {
                col = m_col;
            }
            if macro_stack.is_empty() {
                macro_stack = parse_macro_stack(
                    me.get("macro_stack").or_else(|| me.get("macro_call_stack")),
                    &self.files,
                    &self.macro_map.files,
                );
            }
            if include_chain.is_empty() {
                include_chain = parse_include_chain(
                    me.get("include_chain"),
                    &self.files,
                    &self.macro_map.files,
                );
            }
        }

        let symbol = if !raw_symbol.is_empty() {
            raw_symbol.to_string()
        } else {
            orig.get("symbol")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        };

        let missing = file_str.is_empty() || line == 0;
        ProvenanceEntry {
            id: id.to_string(),
            file: file_str,
            line,
            col,
            end_line: phys
                .and_then(|p| p.get("end_line"))
                .or_else(|| orig.get("end_line"))
                .and_then(Value::as_u64)
                .map(|x| x as u32),
            end_col: phys
                .and_then(|p| p.get("end_col"))
                .or_else(|| orig.get("end_col"))
                .and_then(Value::as_u64)
                .map(|x| x as u32),
            role: role.to_string(),
            symbol,
            macro_stack,
            include_chain,
            backend_kind: "spirv".to_string(),
            backend_inst_ref: inst_ref.to_string(),
            artifact_sha256: self.expected_spv_sha256.clone(),
            mapping_missing: missing,
            mapping_missing_reason: if missing {
                "incomplete physical file/line in sourcemap".to_string()
            } else {
                String::new()
            },
        }
    }
}

fn extract_sources(inst: &Value, iobj: &serde_json::Map<String, Value>) -> Vec<Value> {
    if let Some(srcs) = iobj.get("sources").or_else(|| iobj.get("origins")) {
        let mut out = extract_sources_from_val(srcs);
        if out.is_empty()
            && iobj
                .get("mapping_missing")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        {
            out.push(inst.clone());
        }
        out
    } else {
        vec![inst.clone()]
    }
}

fn extract_sources_from_val(val: &Value) -> Vec<Value> {
    match val {
        Value::Array(arr) => arr.iter().filter(|v| v.is_object()).cloned().collect(),
        Value::Object(obj) => {
            if let Some(srcs) = obj.get("sources").and_then(Value::as_array) {
                srcs.iter().filter(|v| v.is_object()).cloned().collect()
            } else {
                vec![val.clone()]
            }
        }
        _ => vec![],
    }
}

fn resolve_file_from_tables(v: Option<&Value>, sm_files: &[String], mm_files: &[String]) -> String {
    let Some(val) = v else {
        return String::new();
    };
    if let Some(idx) = val.as_u64() {
        if let Some(f) = mm_files
            .get(idx as usize)
            .or_else(|| sm_files.get(idx as usize))
        {
            return f.clone();
        }
    }
    if let Some(s) = val.as_str() {
        return norm_path(s);
    }
    String::new()
}

fn parse_macro_stack(
    raw: Option<&Value>,
    sm_files: &[String],
    mm_files: &[String],
) -> Vec<MacroFrame> {
    let Some(arr) = raw.and_then(Value::as_array) else {
        return vec![];
    };
    let mut out = Vec::new();
    for item in arr {
        if !item.is_object() {
            continue;
        }
        let macro_name = item
            .get("macro_name")
            .or_else(|| item.get("name"))
            .or_else(|| item.get("macro"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let call_file = resolve_file_from_tables(
            item.get("call_file")
                .or_else(|| item.get("file"))
                .or_else(|| item.get("call_file_id")),
            sm_files,
            mm_files,
        );
        let call_line = item
            .get("call_line")
            .or_else(|| item.get("line"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let call_col = item
            .get("call_col")
            .or_else(|| item.get("col"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let def_file = resolve_file_from_tables(
            item.get("def_file").or_else(|| item.get("def_file_id")),
            sm_files,
            mm_files,
        );
        let def_line = item.get("def_line").and_then(Value::as_u64).unwrap_or(0) as u32;
        let def_col = item.get("def_col").and_then(Value::as_u64).unwrap_or(0) as u32;
        out.push(MacroFrame {
            macro_name,
            call_file,
            call_line,
            call_col,
            def_file,
            def_line,
            def_col,
        });
    }
    out
}

fn parse_include_chain(
    raw: Option<&Value>,
    sm_files: &[String],
    mm_files: &[String],
) -> Vec<IncludeFrame> {
    let Some(arr) = raw.and_then(Value::as_array) else {
        return vec![];
    };
    let mut out = Vec::new();
    for item in arr {
        if let Some(s) = item.as_str() {
            out.push(IncludeFrame {
                file: norm_path(s),
                line: 0,
            });
        } else if item.is_object() {
            let file = resolve_file_from_tables(
                item.get("file").or_else(|| item.get("file_id")),
                sm_files,
                mm_files,
            );
            let line = item.get("line").and_then(Value::as_u64).unwrap_or(0) as u32;
            out.push(IncludeFrame { file, line });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn resolves_two_nested_macro_call_sites_in_order() {
        let mut map = SourceMapResolver::empty("a".repeat(64));
        map.load_sourcemap_json(&json!({"final_module_sha256":"a".repeat(64), "instructions":[
            {"word_offset":72,"sources":[{"file":"math.hlsl","line":12,"macro_stack":[
                {"macro_name":"SHADE","call_file":"surface.hlsl","call_line":68,"def_line":34},
                {"macro_name":"LOOKUP","call_file":"lookup.hlsl","call_line":37,"def_line":12}]}]}
        ]}));
        let entries = map.resolve("site", Some(72), None, "primary", "sample", None);
        assert_eq!(entries[0].line, 12);
        let frames: Vec<_> = entries[0]
            .macro_stack
            .iter()
            .map(|f| (f.macro_name.as_str(), f.call_line, f.def_line))
            .collect();
        assert_eq!(frames, [("SHADE", 68, 34), ("LOOKUP", 37, 12)]);
    }
}
