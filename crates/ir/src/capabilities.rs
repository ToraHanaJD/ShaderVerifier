//! Static device capabilities and the host's independently supplied creation policy.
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

pub const CAPABILITY_SCHEMA_VERSION: &str = "capabilities.v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityContract {
    pub schema_version: String,
    pub profile_id: String,
    pub backend: Option<String>,
    pub max_shader_model: Option<String>,
    #[serde(default, deserialize_with = "stages")]
    pub supported_stages: Option<BTreeSet<String>>,
    #[serde(default)]
    pub closed_feature_set: bool,
    #[serde(default)]
    pub closed_format_set: bool,
    #[serde(default, deserialize_with = "features")]
    pub features: BTreeMap<String, bool>,
    pub wave_sizes: Option<BTreeSet<u32>>,
    pub max_workgroup_invocations: Option<u64>,
    pub max_shared_memory_bytes: Option<u64>,
    #[serde(default, deserialize_with = "formats")]
    pub formats: BTreeMap<String, FormatCapability>,
    pub creation_whitelist: Option<CreationWhitelist>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FormatCapability {
    pub renderable: bool,
    pub sampleable: bool,
    pub storage_read: bool,
    pub storage_write: bool,
    pub blendable: bool,
    pub filterable: bool,
    pub depth_stencil: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreationWhitelist {
    #[serde(default, deserialize_with = "format_set")]
    pub render_target_formats: Option<BTreeSet<String>>,
    #[serde(default, deserialize_with = "format_set")]
    pub sampled_formats: Option<BTreeSet<String>>,
    #[serde(default, deserialize_with = "format_set")]
    pub storage_read_formats: Option<BTreeSet<String>>,
    #[serde(default, deserialize_with = "format_set")]
    pub storage_write_formats: Option<BTreeSet<String>>,
    #[serde(default, deserialize_with = "format_set")]
    pub depth_stencil_formats: Option<BTreeSet<String>>,
    #[serde(default, deserialize_with = "format_set")]
    pub blendable_formats: Option<BTreeSet<String>>,
    pub features: Option<BTreeSet<String>>,
}

// Visit raw entries before serde can discard identical keys.
struct UniqueMap<T>(fn(String) -> String, std::marker::PhantomData<T>);
impl<'de, T: Deserialize<'de>> Visitor<'de> for UniqueMap<T> {
    type Value = BTreeMap<String, T>;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a map of unique capability names")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut result = BTreeMap::new();
        while let Some((key, value)) = map.next_entry()? {
            let key = (self.0)(key);
            if result.insert(key.clone(), value).is_some() {
                return Err(A::Error::custom(format!("duplicate capability key {key}")));
            }
        }
        Ok(result)
    }
}
fn formats<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, FormatCapability>, D::Error> {
    d.deserialize_map(UniqueMap(
        |s| s.to_ascii_uppercase(),
        std::marker::PhantomData,
    ))
}
fn features<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeMap<String, bool>, D::Error> {
    d.deserialize_map(UniqueMap(std::convert::identity, std::marker::PhantomData))
}
fn format_set<'de, D: Deserializer<'de>>(d: D) -> Result<Option<BTreeSet<String>>, D::Error> {
    Ok(Option::<Vec<String>>::deserialize(d)?
        .map(|v| v.into_iter().map(|s| s.to_ascii_uppercase()).collect()))
}
fn stages<'de, D: Deserializer<'de>>(d: D) -> Result<Option<BTreeSet<String>>, D::Error> {
    Ok(Option::<Vec<String>>::deserialize(d)?
        .map(|v| v.into_iter().map(|s| s.to_ascii_lowercase()).collect()))
}
pub(crate) fn validate_stage(s: &str) -> Result<(), IrError> {
    if matches!(
        s,
        "cs" | "ps" | "vs" | "gs" | "hs" | "ds" | "as" | "ms" | "lib"
    ) {
        Ok(())
    } else {
        Err(IrError::Schema(format!("invalid shader stage {s}")))
    }
}
pub(crate) fn validate_format(s: &str) -> Result<(), IrError> {
    if s.trim().is_empty() || s != s.to_ascii_uppercase() {
        return Err(IrError::Schema(
            "format must be nonempty and normalized".into(),
        ));
    }
    Ok(())
}
pub fn parse_shader_model(s: &str) -> Option<(u32, u32)> {
    let (major, minor) = s.split_once('.')?;
    if !major
        .bytes()
        .chain(minor.bytes())
        .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((major.parse().ok()?, minor.parse().ok()?))
}
impl CapabilityContract {
    pub fn validate(&self) -> Result<(), IrError> {
        if self.schema_version != CAPABILITY_SCHEMA_VERSION || self.profile_id.trim().is_empty() {
            return Err(IrError::Schema(
                "expected capabilities.v1 with a nonempty profile_id".into(),
            ));
        }
        if self
            .max_shader_model
            .as_deref()
            .is_some_and(|s| parse_shader_model(s).is_none())
        {
            return Err(IrError::Schema(
                "max_shader_model must be major.minor".into(),
            ));
        }
        for stage in self.supported_stages.iter().flatten() {
            validate_stage(stage)?;
        }
        if self
            .wave_sizes
            .iter()
            .flatten()
            .any(|n| *n < 4 || !n.is_power_of_two())
        {
            return Err(IrError::Schema(
                "wave_sizes must be powers of two >= 4".into(),
            ));
        }
        if self.max_workgroup_invocations == Some(0) {
            return Err(IrError::Schema(
                "max_workgroup_invocations must be positive".into(),
            ));
        }
        for name in self.formats.keys() {
            validate_format(name)?;
        }
        if let Some(w) = &self.creation_whitelist {
            for name in [
                &w.render_target_formats,
                &w.sampled_formats,
                &w.storage_read_formats,
                &w.storage_write_formats,
                &w.depth_stencil_formats,
                &w.blendable_formats,
            ]
            .into_iter()
            .flatten()
            .flatten()
            {
                validate_format(name)?;
            }
        }
        if self
            .features
            .keys()
            .chain(
                self.creation_whitelist
                    .iter()
                    .filter_map(|w| w.features.as_ref())
                    .flatten(),
            )
            .any(|s| s.trim().is_empty())
        {
            return Err(IrError::Schema("feature names must be nonempty".into()));
        }
        Ok(())
    }
    pub fn canonical_sha256(&self) -> Result<String, IrError> {
        self.validate()?;
        sha256_canonical_json(self)
    }
}
pub fn load_capability_contract(path: &Path) -> Result<CapabilityContract, IrError> {
    let c: CapabilityContract = serde_json::from_slice(&std::fs::read(path)?)?;
    c.validate()?;
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(fields: &str) -> Result<CapabilityContract, IrError> {
        let c: CapabilityContract = serde_json::from_str(&format!(
            r#"{{"schema_version":"capabilities.v1","profile_id":"p",{fields}}}"#
        ))?;
        c.validate()?;
        Ok(c)
    }
    #[test]
    fn strict_normalized_profile() {
        for field in [
            r#""unknown":0"#,
            r#""wave_sizes":[3]"#,
            r#""wave_sizes":[12]"#,
            r#""formats":{"FOO":{},"foo":{}}"#,
            r#""formats":{"X":{},"X":{}}"#,
            r#""features":{"a":true,"a":false}"#,
            r#""formats":{"X":{"fake":true}}"#,
            r#""max_workgroup_invocations":0"#,
            r#""max_shader_model":"6.1a""#,
            r#""supported_stages":["invalid"]"#,
        ] {
            assert!(parse(field).is_err(), "{field}");
        }
        let mut a = parse(r#""formats":{"rgba8_unorm":{}},"supported_stages":["PS"]"#).unwrap();
        let b = parse(r#""formats":{"RGBA8_UNORM":{}},"supported_stages":["ps"]"#).unwrap();
        assert_eq!(a.canonical_sha256().unwrap(), b.canonical_sha256().unwrap());
        assert!(
            !a.closed_feature_set && !a.closed_format_set && !a.formats["RGBA8_UNORM"].renderable
        );
        a.schema_version = "capabilities.v2".into();
        assert!(a.validate().is_err());
    }
}
