//! Pipeline attachment, presentation and signed rectangle contracts.
use crate::{
    capabilities::{validate_format, validate_stage},
    sha256_canonical_json, IrError,
};
use serde::{Deserialize, Deserializer, Serialize};
use std::{collections::BTreeSet, path::Path};

pub const PIPELINE_STATE_SCHEMA_VERSION: &str = "pipeline_state.v1";

fn pixel_stage() -> Option<String> {
    Some("ps".into())
}
fn stage<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    Ok(Option::<String>::deserialize(d)?.map(|s| s.to_ascii_lowercase()))
}
fn format_name<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    Ok(String::deserialize(d)?.to_ascii_uppercase())
}
fn rgba() -> u8 {
    15
}
fn require_unpremultiply() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineStateContract {
    pub schema_version: String,
    pub pipeline_id: String,
    #[serde(default = "pixel_stage", deserialize_with = "stage")]
    pub stage: Option<String>,
    #[serde(default)]
    pub host_verified: bool,
    #[serde(default)]
    pub render_targets: Vec<RenderTargetAttachment>,
    pub depth_stencil: Option<DepthStencilAttachment>,
    pub viewport: Option<RectSpec>,
    pub scissor: Option<ScissorSpec>,
    pub composition: Option<CompositionSpec>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderTargetAttachment {
    pub slot: u32,
    #[serde(deserialize_with = "format_name")]
    pub format: String,
    pub width: u32,
    pub height: u32,
    #[serde(default = "rgba")]
    pub write_mask: u8,
    pub color_space: Option<String>,
    pub blend: Option<BlendState>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlendState {
    pub enabled: bool,
    pub src_color: Option<String>,
    pub dst_color: Option<String>,
    pub color_op: Option<String>,
    pub src_alpha: Option<String>,
    pub dst_alpha: Option<String>,
    pub alpha_op: Option<String>,
    pub premultiplied_alpha: Option<bool>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DepthStencilAttachment {
    #[serde(deserialize_with = "format_name")]
    pub format: String,
    pub width: u32,
    pub height: u32,
    pub depth_write: bool,
    pub depth_test: bool,
}

/// Preserve even contradictory ranges. The joint domain query must reject them.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum IntOrRange {
    Exact(i64),
    Range { min: i64, max: i64 },
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RectSpec {
    pub x: Option<IntOrRange>,
    pub y: Option<IntOrRange>,
    pub width: Option<IntOrRange>,
    pub height: Option<IntOrRange>,
    #[serde(default)]
    pub dynamic: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScissorSpec {
    pub x: Option<IntOrRange>,
    pub y: Option<IntOrRange>,
    pub width: Option<IntOrRange>,
    pub height: Option<IntOrRange>,
    #[serde(default)]
    pub dynamic: bool,
    pub skip_draw_on_empty_intersection: Option<bool>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompositionSpec {
    pub transparent_root: bool,
    pub presentation_path: String,
    #[serde(default = "require_unpremultiply")]
    pub require_offscreen_unpremultiply_for_transparent_root: bool,
}

impl PipelineStateContract {
    pub fn validate(&self) -> Result<(), IrError> {
        if self.schema_version != PIPELINE_STATE_SCHEMA_VERSION
            || self.pipeline_id.trim().is_empty()
        {
            return Err(IrError::Schema(
                "expected pipeline_state.v1 with a nonempty pipeline_id".into(),
            ));
        }
        if let Some(stage) = &self.stage {
            validate_stage(stage)?;
        }
        let mut slots = BTreeSet::new();
        for rt in &self.render_targets {
            validate_format(&rt.format)?;
            if rt.slot > 7
                || !slots.insert(rt.slot)
                || rt.width == 0
                || rt.height == 0
                || rt.write_mask > 15
            {
                return Err(IrError::Schema(format!(
                    "invalid or duplicate attachment at slot {}",
                    rt.slot
                )));
            }
            if !matches!(rt.color_space.as_deref(), None | Some("linear" | "srgb")) {
                return Err(IrError::Schema(
                    "expected linear or srgb color_space".into(),
                ));
            }
        }
        if let Some(ds) = &self.depth_stencil {
            validate_format(&ds.format)?;
            if ds.width == 0 || ds.height == 0 {
                return Err(IrError::Schema(
                    "depth attachment dimensions must be positive".into(),
                ));
            }
        }
        if self.composition.as_ref().is_some_and(|c| {
            !matches!(
                c.presentation_path.as_str(),
                "offscreen_unpremultiply"
                    | "offscreen_premultiplied"
                    | "direct_present"
                    | "unknown"
            )
        }) {
            return Err(IrError::Schema("invalid presentation_path".into()));
        }
        Ok(())
    }
    pub fn canonical_sha256(&self) -> Result<String, IrError> {
        self.validate()?;
        sha256_canonical_json(self)
    }
}

pub fn load_pipeline_state_contract(path: &Path) -> Result<PipelineStateContract, IrError> {
    let p: PipelineStateContract = serde_json::from_slice(&std::fs::read(path)?)?;
    p.validate()?;
    Ok(p)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FormatNumericKind {
    Float,
    Unorm,
    Snorm,
    Srgb,
    Uint,
    Sint,
    DepthStencil,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatInfo {
    pub channels: u8,
    pub numeric_kind: FormatNumericKind,
    pub is_srgb: bool,
    pub is_depth_stencil: bool,
    pub blendable_by_spec: bool,
}

/// Only explicit spellings are aliases. Unknown suffixes and typeless views stay unknown.
pub fn format_info(name: &str) -> Option<FormatInfo> {
    use FormatNumericKind::*;
    let upper = name.to_ascii_uppercase();
    let key = upper
        .strip_prefix("DXGI_FORMAT_")
        .or_else(|| upper.strip_prefix("VK_FORMAT_"))
        .unwrap_or(&upper);
    let (channels, numeric_kind) = match key {
        "R8_UNORM" | "R8UNORM" | "R16_UNORM" | "R16UNORM" => (1, Unorm),
        "RG8_UNORM" | "RG8UNORM" | "R8G8_UNORM" | "RG16_UNORM" | "RG16UNORM" | "R16G16_UNORM" => {
            (2, Unorm)
        }
        "RGBA8_UNORM"
        | "RGBA8UNORM"
        | "R8G8B8A8_UNORM"
        | "BGRA8_UNORM"
        | "BGRA8UNORM"
        | "B8G8R8A8_UNORM"
        | "RGB10A2_UNORM"
        | "RGB10A2UNORM"
        | "R10G10B10A2_UNORM"
        | "A2B10G10R10_UNORM_PACK32"
        | "RGBA16_UNORM"
        | "RGBA16UNORM"
        | "R16G16B16A16_UNORM" => (4, Unorm),
        "RGBA8_UNORM_SRGB"
        | "RGBA8UNORM-SRGB"
        | "RGBA8UNORM_SRGB"
        | "R8G8B8A8_UNORM_SRGB"
        | "R8G8B8A8_SRGB"
        | "BGRA8_UNORM_SRGB"
        | "BGRA8UNORM-SRGB"
        | "BGRA8UNORM_SRGB"
        | "B8G8R8A8_UNORM_SRGB"
        | "B8G8R8A8_SRGB" => (4, Srgb),
        "RGBA8_SNORM" | "RGBA8SNORM" | "R8G8B8A8_SNORM" => (4, Snorm),
        "R16_FLOAT" | "R16FLOAT" | "R16_SFLOAT" | "R32_FLOAT" | "R32FLOAT" | "R32_SFLOAT" => {
            (1, Float)
        }
        "RG16_FLOAT" | "RG16FLOAT" | "R16G16_FLOAT" | "R16G16_SFLOAT" | "RG32_FLOAT"
        | "RG32FLOAT" | "R32G32_FLOAT" | "R32G32_SFLOAT" => (2, Float),
        "R11G11B10_FLOAT"
        | "RG11B10UFLOAT"
        | "RG11B10FLOAT"
        | "B10G11R11_UFLOAT_PACK32"
        | "RGB32_FLOAT"
        | "R32G32B32_FLOAT"
        | "R32G32B32_SFLOAT" => (3, Float),
        "RGBA16_FLOAT"
        | "RGBA16FLOAT"
        | "R16G16B16A16_FLOAT"
        | "R16G16B16A16_SFLOAT"
        | "RGBA32_FLOAT"
        | "RGBA32FLOAT"
        | "R32G32B32A32_FLOAT"
        | "R32G32B32A32_SFLOAT" => (4, Float),
        "R16_UINT" | "R16UINT" | "R32_UINT" | "R32UINT" => (1, Uint),
        "RG32_UINT" | "RG32UINT" | "R32G32_UINT" => (2, Uint),
        "RGBA8_UINT"
        | "RGBA8UINT"
        | "R8G8B8A8_UINT"
        | "RGBA16_UINT"
        | "RGBA16UINT"
        | "R16G16B16A16_UINT"
        | "RGBA32_UINT"
        | "RGBA32UINT"
        | "R32G32B32A32_UINT"
        | "RGB10A2_UINT"
        | "RGB10A2UINT"
        | "R10G10B10A2_UINT"
        | "A2B10G10R10_UINT_PACK32" => (4, Uint),
        "R16_SINT" | "R16SINT" | "R32_SINT" | "R32SINT" => (1, Sint),
        "RG32_SINT" | "RG32SINT" | "R32G32_SINT" => (2, Sint),
        "RGBA8_SINT" | "RGBA8SINT" | "R8G8B8A8_SINT" | "RGBA16_SINT" | "RGBA16SINT"
        | "R16G16B16A16_SINT" | "RGBA32_SINT" | "RGBA32SINT" | "R32G32B32A32_SINT" => (4, Sint),
        "D16_UNORM" | "DEPTH16UNORM" | "D32_FLOAT" | "D32_SFLOAT" | "DEPTH32FLOAT"
        | "DEPTH24PLUS" => (1, DepthStencil),
        "D24_UNORM_S8_UINT"
        | "D32_FLOAT_S8_UINT"
        | "D32_FLOAT_S8X24_UINT"
        | "D32_SFLOAT_S8_UINT"
        | "DEPTH24PLUS_STENCIL8"
        | "DEPTH24PLUS-STENCIL8"
        | "DEPTH32FLOAT-STENCIL8" => (2, DepthStencil),
        _ => return None,
    };
    Some(FormatInfo {
        channels,
        numeric_kind,
        is_srgb: numeric_kind == Srgb,
        is_depth_stencil: numeric_kind == DepthStencil,
        blendable_by_spec: matches!(numeric_kind, Float | Snorm | Unorm | Srgb),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_invalid_pipeline_fields() {
        use serde_json::json;
        let valid = json!({"schema_version":"pipeline_state.v1","pipeline_id":"p",
            "render_targets":[{"slot":0,"format":"R8_UNORM","width":1,"height":1}]});
        let invalid = |v| {
            serde_json::from_value::<PipelineStateContract>(v)
                .map_err(IrError::from)
                .and_then(|p| p.validate())
                .is_err()
        };
        for (k, value) in [
            ("schema_version", json!("pipeline_state.v2")),
            ("pipeline_id", json!(" ")),
            ("stage", json!("bad")),
            ("viewport", json!({"stub":false})),
            ("other", json!(1)),
        ] {
            let mut v = valid.clone();
            v[k] = value;
            assert!(invalid(v), "{k}");
        }
        for (k, value) in [
            ("slot", json!(8)),
            ("width", json!(0)),
            ("height", json!(0)),
            ("format", json!("")),
            ("write_mask", json!(16)),
            ("color_space", json!("unknown")),
            ("blend", json!({"enabled":false,"unknown":1})),
        ] {
            let mut v = valid.clone();
            v["render_targets"][0][k] = value;
            assert!(invalid(v), "{k}");
        }
    }
    #[test]
    fn formats_and_defaults() {
        let mut p:PipelineStateContract=serde_json::from_str(r#"{"schema_version":"pipeline_state.v1","pipeline_id":"p","render_targets":[{"slot":7,"format":"rgba8unorm","width":1,"height":1}],"scissor":{"x":{"min":3,"max":-5}}}"#).unwrap();
        p.validate().unwrap();
        assert_eq!(p.stage.as_deref(), Some("ps"));
        assert_eq!(p.render_targets[0].write_mask, 15);
        assert_eq!(p.render_targets[0].format, "RGBA8UNORM");
        assert_eq!(
            format_info("rgba8unorm"),
            format_info("VK_FORMAT_R8G8B8A8_UNORM")
        );
        assert!(format_info("bgra8unorm-srgb").unwrap().is_srgb);
        assert!(!format_info("R32_UINT").unwrap().blendable_by_spec);
        assert!(format_info("DEPTH32FLOAT").unwrap().is_depth_stencil);
        assert!(format_info("R32_TYPELESS").is_none());
        p.render_targets.push(p.render_targets[0].clone());
        assert!(p.validate().is_err());
        assert!(serde_json::from_str::<IntOrRange>(r#"{"min":0,"max":1,"x":0}"#).is_err());
    }
}
