//! Compare the actual TLC-labelled relation using full packed states as keys.
use crate::explicit::{pack_from_flat_map, BitLayout, CompiledProtocol, PackedState, VarLayout};
use crate::{ProtocolError, ProtocolIr};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

fn error(s: impl Into<String>) -> ProtocolError {
    ProtocolError::Tlc(s.into())
}
fn list<'a>(s: &'a str, open: &str, close: &str) -> Result<Vec<&'a str>, ProtocolError> {
    let body = s
        .trim()
        .strip_prefix(open)
        .and_then(|s| s.strip_suffix(close))
        .ok_or_else(|| error(format!("expected {open}..{close} in {s}")))?;
    if body.trim().is_empty() {
        return Ok(vec![]);
    }
    let mut out = Vec::new();
    let mut start = 0;
    let mut depth = 0i32;
    let mut quoted = false;
    for (i, c) in body.char_indices() {
        match c {
            '"' => quoted = !quoted,
            '[' | '{' | '<' if !quoted => depth += 1,
            ']' | '}' if !quoted => depth -= 1,
            '>' if !quoted && !body[..i].ends_with('-') => depth -= 1,
            ',' if !quoted && depth == 0 => {
                out.push(body[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    if depth != 0 || quoted {
        return Err(error("unbalanced TLC value"));
    }
    out.push(body[start..].trim());
    Ok(out)
}
fn scalar(
    layout: &BitLayout,
    s: &str,
    boolean: bool,
    en: Option<&str>,
) -> Result<u64, ProtocolError> {
    if boolean {
        return match s {
            "TRUE" => Ok(1),
            "FALSE" => Ok(0),
            _ => Err(error("invalid TLC Boolean")),
        };
    }
    if let Some(en) = en {
        let v: String = serde_json::from_str(s)?;
        return layout
            .enums
            .get(en)
            .and_then(|a| a.iter().position(|x| x == &v))
            .map(|i| i as u64)
            .ok_or_else(|| error(format!("unknown {en} value {v}")));
    }
    s.parse()
        .map_err(|_| error(format!("invalid TLC number {s}")))
}
fn decode(layout: &BitLayout, label: &str) -> Result<PackedState<6>, ProtocolError> {
    let mut flat = BTreeMap::new();
    let mut names = HashSet::new();
    for clause in label.trim().split("/\\").filter(|s| !s.trim().is_empty()) {
        let (name, raw) = clause
            .trim()
            .split_once(" = ")
            .ok_or_else(|| error("missing TLC state assignment"))?;
        let raw = raw.trim();
        if !names.insert(name) {
            return Err(error("duplicate assignment in TLC node"));
        }
        let idx = layout
            .var_index
            .get(name)
            .ok_or_else(|| error(format!("unmatched TLC variable {name}")))?;
        match &layout.vars[*idx] {
            VarLayout::Scalar {
                is_bool, enum_name, ..
            } => {
                flat.insert(
                    name.into(),
                    scalar(layout, raw, *is_bool, enum_name.as_deref())?,
                );
            }
            VarLayout::Map {
                domain_size,
                is_bool,
                enum_name,
                ..
            } => {
                let vs = if raw.starts_with('{') && *is_bool {
                    let mut vs = vec![0; *domain_size];
                    for key in list(raw, "{", "}")? {
                        let k: usize = key.parse().map_err(|_| error("invalid set element"))?;
                        if k == 0 || k > *domain_size {
                            return Err(error("set element outside domain"));
                        }
                        vs[k - 1] = 1;
                    }
                    vs
                } else {
                    list(raw, "<<", ">>")?
                        .into_iter()
                        .map(|x| scalar(layout, x, *is_bool, enum_name.as_deref()))
                        .collect::<Result<Vec<_>, _>>()?
                };
                if vs.len() != *domain_size {
                    return Err(error("map domain differs"));
                }
                for (i, v) in vs.into_iter().enumerate() {
                    flat.insert(format!("{name}__{}", i + 1), v);
                }
            }
            VarLayout::Seq { fields, .. } => {
                let rows = list(raw, "<<", ">>")?;
                flat.insert(format!("{name}__len"), rows.len() as u64);
                for (i, row) in rows.into_iter().enumerate() {
                    let pairs = list(row, "[", "]")?;
                    if pairs.len() != fields.len() {
                        return Err(error("wrong TLC record shape"));
                    }
                    for p in pairs {
                        let (k, v) = p
                            .split_once("|->")
                            .ok_or_else(|| error("invalid TLC record"))?;
                        let f = fields
                            .iter()
                            .find(|f| f.name == k.trim())
                            .ok_or_else(|| error("unknown TLC record field"))?;
                        flat.insert(
                            format!("{name}__{}__{}", i + 1, f.name),
                            scalar(layout, v.trim(), f.is_bool, f.enum_name.as_deref())?,
                        );
                    }
                }
            }
        }
    }
    pack_from_flat_map(layout, &flat)
}
#[derive(Debug, Clone, Default)]
pub struct GraphCheck {
    pub nodes: usize,
    pub edges: u64,
    pub enabled_instances: BTreeMap<String, u64>,
}
pub fn check_graph(ir: &ProtocolIr, path: &Path) -> Result<GraphCheck, ProtocolError> {
    let compiled = CompiledProtocol::compile(ir)?;
    let file = File::open(path)?;
    if file.metadata()?.len() > 512 << 20 {
        return Err(error("TLC DOT exceeds 512 MiB"));
    }
    let instances = &compiled.atomic_instances;
    let labels: HashMap<_, _> = instances
        .iter()
        .enumerate()
        .map(|(i, a)| (a.display_label.replace(' ', ""), i))
        .collect();
    let mut nodes = HashMap::new();
    let mut edges: HashMap<i64, Vec<(usize, i64)>> = HashMap::new();
    let mut initial = HashSet::new();
    let mut represented = HashSet::new();
    for line in BufReader::new(file).lines() {
        let line = line?;
        let Some((head, attrs)) = line.split_once(" [label=") else {
            continue;
        };
        let mut json = serde_json::Deserializer::from_str(attrs).into_iter::<String>();
        let label = json.next().ok_or_else(|| error("missing DOT label"))??;
        if let Some((from, to)) = head.split_once(" -> ") {
            let idx = labels
                .get(&label)
                .ok_or_else(|| error(format!("unmatched TLC action {label}")))?;
            let id = |s: &str| {
                s.trim()
                    .parse::<i64>()
                    .map_err(|_| error("invalid TLC fingerprint"))
            };
            edges.entry(id(from)?).or_default().push((*idx, id(to)?));
        } else {
            let Ok(id) = head.trim().parse::<i64>() else {
                continue;
            };
            let st = decode(&compiled.layout, &label)?;
            if nodes.insert(id, st).is_some() || !represented.insert(st) {
                return Err(error("TLC state mapping is not one-to-one"));
            }
            if attrs[json.byte_offset()..].contains("style = filled") {
                initial.insert(st);
            }
        }
    }
    if initial != compiled.build_init_states::<6>()?.into_iter().collect() {
        return Err(error("TLC Init set differs from IR"));
    }
    let mut result = GraphCheck {
        nodes: nodes.len(),
        ..Default::default()
    };
    for (&id, st) in &nodes {
        let mut actual = HashMap::new();
        for (act, dst) in edges.remove(&id).unwrap_or_default() {
            let next = nodes
                .get(&dst)
                .ok_or_else(|| error("missing TLC destination state"))?;
            *actual.entry((act, *next)).or_insert(0u64) += 1;
            result.edges += 1;
        }
        for (i, a) in instances.iter().enumerate() {
            if let Some((next, m)) = compiled.apply_instance_with_mult(st, i)? {
                if actual.remove(&(i, next)) != Some(m) {
                    return Err(error(format!(
                        "TLC/IR successor or multiplicity differs for {} at {id}",
                        a.display_label
                    )));
                }
                if &next != st {
                    *result
                        .enabled_instances
                        .entry(a.display_label.clone())
                        .or_default() += 1;
                }
            }
        }
        if !actual.is_empty() {
            return Err(error(format!("extra TLC edge at {id}")));
        }
    }
    if !edges.is_empty() {
        return Err(error("missing TLC source state"));
    }
    Ok(result)
}
