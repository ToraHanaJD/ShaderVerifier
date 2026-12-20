//! Finite variant domains and portable inventories of packaged assignments.
use crate::{sha256_canonical_json, IrError};
use serde::{
    de::{Error, MapAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    path::Path,
};

pub const VARIANT_SPACE_SCHEMA_VERSION: &str = "variant_space.v1";
pub const VARIANT_MANIFEST_SCHEMA_VERSION: &str = "variant_manifest.v1";
const MAX_EXPR_DEPTH: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VariantSpaceContract {
    pub schema_version: String,
    pub space_id: String,
    #[serde(default)]
    pub host_verified: bool,
    pub axes: Vec<VariantAxis>,
    #[serde(default)]
    pub rules: Vec<VariantRule>,
    #[serde(default)]
    pub manifest_mapping: VariantManifestMapping,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VariantAxis {
    pub name: String,
    pub values: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VariantRule {
    pub rule_id: String,
    pub description: Option<String>,
    pub expr: VariantExpr,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum VariantExpr {
    Eq {
        axis: String,
        value: String,
    },
    Ne {
        axis: String,
        value: String,
    },
    In {
        axis: String,
        values: Vec<String>,
    },
    Not {
        expr: Box<VariantExpr>,
    },
    And {
        items: Vec<VariantExpr>,
    },
    Or {
        items: Vec<VariantExpr>,
    },
    Implies {
        premise: Box<VariantExpr>,
        conclusion: Box<VariantExpr>,
    },
    BoolLit {
        value: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VariantManifestMapping {
    pub tag_separator: String,
    #[serde(deserialize_with = "unique_strings")]
    pub axis_sources: BTreeMap<String, String>,
    pub ignore_unknown_tags: bool,
}

impl Default for VariantManifestMapping {
    fn default() -> Self {
        Self {
            tag_separator: "=".into(),
            axis_sources: BTreeMap::new(),
            ignore_unknown_tags: true,
        }
    }
}

impl VariantManifestMapping {
    pub fn source<'a>(&'a self, axis: &'a str) -> &'a str {
        self.axis_sources.get(axis).map_or(axis, String::as_str)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VariantManifest {
    pub schema_version: String,
    pub manifest_id: String,
    pub variants: Vec<VariantEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VariantEntry {
    pub id: Option<String>,
    #[serde(deserialize_with = "unique_strings")]
    pub values: BTreeMap<String, String>,
}

// JSON maps must reject duplicate axes before insertion can hide a conflict.
fn unique_strings<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeMap<String, String>, D::Error> {
    struct Unique;
    impl<'de> Visitor<'de> for Unique {
        type Value = BTreeMap<String, String>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a mapping with unique axis names")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some((key, value)) = map.next_entry()? {
                if out.insert(key, value).is_some() {
                    return Err(A::Error::custom("duplicate axis key"));
                }
            }
            Ok(out)
        }
    }
    d.deserialize_map(Unique)
}

fn identifier(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
        && bytes.all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
}

type Domains<'a> = BTreeMap<&'a str, BTreeSet<&'a str>>;

impl VariantExpr {
    fn validate(&self, domains: &Domains<'_>, depth: usize) -> Result<(), IrError> {
        if depth > MAX_EXPR_DEPTH {
            return Err(IrError::Schema(
                "variant rule exceeds 64 expression levels".into(),
            ));
        }
        let check = |axis: &str, value: &str| {
            if domains
                .get(axis)
                .is_some_and(|values| values.contains(value))
            {
                Ok(())
            } else {
                Err(IrError::Schema(format!(
                    "unknown variant axis or value {axis}={value}"
                )))
            }
        };
        let child = |expr: &Self| expr.validate(domains, depth + 1);
        match self {
            Self::Eq { axis, value } | Self::Ne { axis, value } => check(axis, value),
            Self::In { axis, values } => {
                if values.is_empty() {
                    return Err(IrError::Schema("empty variant membership test".into()));
                }
                values.iter().try_for_each(|v| check(axis, v))
            }
            Self::Not { expr } => child(expr),
            Self::And { items } | Self::Or { items } => {
                if items.is_empty() {
                    return Err(IrError::Schema("empty variant connective".into()));
                }
                items.iter().try_for_each(child)
            }
            Self::Implies {
                premise,
                conclusion,
            } => {
                child(premise)?;
                child(conclusion)
            }
            Self::BoolLit { .. } => Ok(()),
        }
    }
}

impl VariantSpaceContract {
    pub fn validate(&self) -> Result<(), IrError> {
        if self.schema_version != VARIANT_SPACE_SCHEMA_VERSION
            || self.space_id.trim().is_empty()
            || self.space_id.contains(['\r', '\n'])
            || self.axes.is_empty()
        {
            return Err(IrError::Schema(
                "expected variant_space.v1 with a single-line space_id and at least one axis"
                    .into(),
            ));
        }
        let mut domains = Domains::new();
        for axis in &self.axes {
            if !identifier(&axis.name)
                || axis.values.is_empty()
                || u32::try_from(axis.values.len()).is_err()
            {
                return Err(IrError::Schema(format!(
                    "invalid or empty axis {}",
                    axis.name
                )));
            }
            let mut values = BTreeSet::new();
            for value in &axis.values {
                if value.trim().is_empty() || !values.insert(value.as_str()) {
                    return Err(IrError::Schema(format!(
                        "empty or duplicate value on {}",
                        axis.name
                    )));
                }
            }
            if domains.insert(&axis.name, values).is_some() {
                return Err(IrError::Schema(format!("duplicate axis {}", axis.name)));
            }
        }
        let mut ids = BTreeSet::new();
        for rule in &self.rules {
            if rule.rule_id.trim().is_empty() || !ids.insert(&rule.rule_id) {
                return Err(IrError::Schema("empty or duplicate variant rule_id".into()));
            }
            rule.expr.validate(&domains, 1)?;
        }
        let mapping = &self.manifest_mapping;
        if mapping.tag_separator.is_empty() {
            return Err(IrError::Schema("empty variant tag separator".into()));
        }
        for axis in mapping.axis_sources.keys() {
            if !domains.contains_key(axis.as_str()) {
                return Err(IrError::Schema(format!("undeclared mapping axis {axis}")));
            }
        }
        for axis in domains.keys() {
            let source = mapping.source(axis);
            if matches!(
                source,
                "@stage" | "@platform" | "@logical_name" | "@entry_point" | "@shader_model"
            ) {
                continue;
            }
            let key = source.strip_prefix("tag:").unwrap_or(source);
            if source.starts_with('@')
                || key.trim().is_empty()
                || key.contains(&mapping.tag_separator)
            {
                return Err(IrError::Schema(format!(
                    "invalid variant source {source:?} for {axis}"
                )));
            }
        }
        Ok(())
    }

    pub fn canonical_sha256(&self) -> Result<String, IrError> {
        self.validate()?;
        sha256_canonical_json(self)
    }
}

impl VariantManifest {
    pub fn validate(&self) -> Result<(), IrError> {
        if self.schema_version != VARIANT_MANIFEST_SCHEMA_VERSION
            || self.manifest_id.trim().is_empty()
        {
            return Err(IrError::Schema(
                "expected variant_manifest.v1 with a manifest_id".into(),
            ));
        }
        // Missing axes (including an empty assignment) require a mapping receipt.
        for row in &self.variants {
            if row.values.keys().any(|axis| !identifier(axis)) {
                return Err(IrError::Schema("invalid variant manifest axis name".into()));
            }
        }
        Ok(())
    }

    pub fn canonical_sha256(&self) -> Result<String, IrError> {
        self.validate()?;
        sha256_canonical_json(self)
    }
}

pub fn load_variant_space(path: &Path) -> Result<VariantSpaceContract, IrError> {
    let space: VariantSpaceContract = serde_json::from_slice(&std::fs::read(path)?)?;
    space.validate()?;
    Ok(space)
}

pub fn load_variant_manifest(path: &Path) -> Result<VariantManifest, IrError> {
    let manifest: VariantManifest = serde_json::from_slice(&std::fs::read(path)?)?;
    manifest.validate()?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn example() -> Value {
        json!({"schema_version":"variant_space.v1","space_id":"draw","axes":[{"name":"_a.b-2","values":["on","off"]}],
               "rules":[{"rule_id":"r","expr":{"op":"eq","axis":"_a.b-2","value":"on"}}]})
    }
    fn parse(doc: Value) -> Result<VariantSpaceContract, IrError> {
        let space: VariantSpaceContract = serde_json::from_value(doc)?;
        space.validate()?;
        Ok(space)
    }

    #[test]
    fn strict_fields_domains_sources_and_defaults() {
        let space = parse(example()).unwrap();
        assert!(!space.host_verified && space.manifest_mapping.ignore_unknown_tags);
        let mut explicit = example();
        explicit["manifest_mapping"] = json!({"tag_separator":"="});
        assert_eq!(
            space.canonical_sha256().unwrap(),
            parse(explicit).unwrap().canonical_sha256().unwrap()
        );
        for (key, value) in [
            ("unknown", json!(1)),
            ("space_id", json!(" ")),
            ("schema_version", json!("v2")),
            ("axes", json!([])),
            ("axes", json!([example()["axes"][0], example()["axes"][0]])),
            (
                "rules",
                json!([example()["rules"][0], example()["rules"][0]]),
            ),
            ("manifest_mapping", json!({"tag_separator":""})),
            ("manifest_mapping", json!({"ignore":false})),
            (
                "manifest_mapping",
                json!({"axis_sources":{"undeclared":"tag:a"}}),
            ),
            (
                "manifest_mapping",
                json!({"axis_sources":{"_a.b-2":"@other"}}),
            ),
            (
                "manifest_mapping",
                json!({"axis_sources":{"_a.b-2":"tag:"}}),
            ),
        ] {
            let mut doc = example();
            doc[key] = value;
            assert!(parse(doc).is_err());
        }
        for (key, value) in [
            ("extra", json!(1)),
            ("name", json!("0bad")),
            ("name", json!("a b")),
            ("name", json!("")),
            ("values", json!([])),
            ("values", json!(["on", "on"])),
            ("values", json!(["on", ""])),
        ] {
            let mut doc = example();
            doc["axes"][0][key] = value;
            assert!(parse(doc).is_err());
        }
    }

    #[test]
    fn expressions_reject_unbound_empty_unknown_and_excessive_depth() {
        for expr in [
            json!({"op":"ne","axis":"absent","value":"on"}),
            json!({"op":"eq","axis":"_a.b-2","value":"absent"}),
            json!({"op":"in","axis":"_a.b-2","values":["off","absent"]}),
            json!({"op":"in","axis":"_a.b-2","values":[]}),
            json!({"op":"and","items":[]}),
            json!({"op":"or","items":[]}),
            json!({"op":"bool_lit","value":true,"extra":false}),
            json!({"op":"raw"}),
        ] {
            let mut doc = example();
            doc["rules"][0]["expr"] = expr;
            assert!(parse(doc).is_err());
        }
        let mut space = parse(example()).unwrap();
        for _ in 1..MAX_EXPR_DEPTH {
            space.rules[0].expr = VariantExpr::Not {
                expr: Box::new(space.rules[0].expr.clone()),
            };
        }
        assert!(space.validate().is_ok());
        space.rules[0].expr = VariantExpr::Not {
            expr: Box::new(space.rules[0].expr.clone()),
        };
        assert!(space.validate().is_err());
    }

    #[test]
    fn inventory_rejects_ambiguous_json_and_preserves_empty_lists() {
        for row in [
            r#"{"values":{"x":"a","x":"b"}}"#,
            r#"{"values":{},"extra":1}"#,
        ] {
            assert!(serde_json::from_str::<VariantEntry>(row).is_err());
        }
        assert!(serde_json::from_str::<VariantManifestMapping>(
            r#"{"axis_sources":{"x":"a","x":"b"}}"#
        )
        .is_err());
        let mut m: VariantManifest = serde_json::from_value(json!({
            "schema_version":"variant_manifest.v1","manifest_id":"pack","variants":[]
        }))
        .unwrap();
        assert!(m.canonical_sha256().is_ok());
        m.manifest_id.clear();
        assert!(m.validate().is_err());
    }
}
