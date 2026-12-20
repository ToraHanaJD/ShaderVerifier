#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unreachable
    )
)]

pub mod ast;
pub mod error;
pub mod lexer;
pub mod lower;
pub mod metadata;
pub mod metallib;
pub mod parser;

pub use ast::*;
pub use error::MslError;
pub use lexer::{parse_msl_uint_attr_literal, preprocess_and_lex_msl};
pub use lower::lower_msl_to_core_ir;
pub use metadata::{
    parse_sample_footprints_map, validate_metal_compiler_flags, verify_strict_companion,
    MetalPrecisionContract, MslMetadata, SampleFootprintCert, ValidatedDeploymentFlags,
    VerifiedCompanionReceipt,
};
pub use metallib::{parse_metallib_bytes, parse_metallib_file, MetallibSummary, MTLB_MAGIC};
pub use parser::{
    parse_builtin_value_type, parse_msl_source, parse_msl_source_bytes, parse_scalar_name,
};

use std::path::Path;

impl MslModule {
    pub fn from_file(path: &Path, metadata: MslMetadata) -> Result<Self, MslError> {
        let bytes = std::fs::read(path)
            .map_err(|e| MslError::Io(format!("failed reading {}: {e}", path.display())))?;
        parse_msl_source_bytes(&bytes, &path.display().to_string(), metadata)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeMap;

    #[test]
    fn malformed_tokens_and_excessive_expression_depth_return_errors() {
        let long = "1+".repeat(160);
        for body in [
            "int é = 0;".to_string(),
            "float a[4294967296];".into(),
            format!("int a = {long}1;"),
        ] {
            let source = format!("kernel void main0() {{ {body} }}");
            assert!(
                parse_msl_source(&source, "renamed", MslMetadata::default()).is_err(),
                "{body}"
            );
        }
    }

    #[test]
    fn companion_requires_both_artifact_hashes_and_rejects_single_byte_change() {
        use sha2::{Digest, Sha256};
        let dir = std::env::temp_dir().join(format!("msl-binding-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let lib = dir.join("renamed.metallib");
        let map = dir.join("binding.json");
        let source = b"kernel void main0(){}";
        let bytes = b"MTLBsample";
        std::fs::write(&lib, bytes).unwrap();
        let metadata = MslMetadata::default();
        let verify = |src: &[u8], map| verify_strict_companion(src, Some(&lib), map, &metadata);
        assert!(verify(source, None).is_err());
        let mut pins = json!({"metallib_sha256": hex::encode(Sha256::digest(bytes))});
        std::fs::write(&map, pins.to_string()).unwrap();
        assert!(verify(source, Some(&map)).is_err());
        pins["msl_sha256"] = json!(hex::encode(Sha256::digest(source)));
        std::fs::write(&map, pins.to_string()).unwrap();
        assert!(verify(source, Some(&map)).is_ok());
        assert!(verify(b"kernel void main1(){}", Some(&map)).is_err());
        std::fs::write(&lib, b"MTLBsamplE").unwrap();
        assert!(verify(source, Some(&map)).is_err());
        assert!(parse_msl_source("using namespace metal", "renamed", metadata).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_line_splices_trigraphs_and_disallowed_directives() {
        assert!(preprocess_and_lex_msl(
            "#include <metal_stdlib>\n#define X 1\nkernel void main0() {}"
        )
        .is_err());
        assert!(preprocess_and_lex_msl("kernel void main0() { // splice\\\n }").is_err());
        assert!(preprocess_and_lex_msl("kernel void main0() { ??/\n }").is_err());
        assert!(preprocess_and_lex_msl("#include <stdio.h>\nkernel void main0() {}").is_err());
    }

    #[test]
    fn parses_attr_indices_strictly_and_preserves_lf_crlf_sha256() {
        assert_eq!(parse_msl_uint_attr_literal("07"), Some(7));
        assert_eq!(parse_msl_uint_attr_literal("010"), Some(8));
        assert_eq!(parse_msl_uint_attr_literal("0x1"), Some(1));
        assert_eq!(parse_msl_uint_attr_literal("1u"), Some(1));
        assert_eq!(parse_msl_uint_attr_literal("0+1"), None);
        assert_eq!(parse_msl_uint_attr_literal("08"), None);

        let lf = b"#include <metal_stdlib>\nusing namespace metal;\nkernel void main0(device uint* o [[buffer(0)]]) { o[0] = 1u; }\n";
        let crlf = b"#include <metal_stdlib>\r\nusing namespace metal;\r\nkernel void main0(device uint* o [[buffer(0)]]) { o[0] = 1u; }\r\n";
        let m_lf = parse_msl_source_bytes(lf, "lf.metal", MslMetadata::default()).unwrap();
        let m_crlf = parse_msl_source_bytes(crlf, "crlf.metal", MslMetadata::default()).unwrap();
        assert_ne!(m_lf.source_sha256, m_crlf.source_sha256);
        assert!(!m_lf.uses_float_ops);
        let ir = lower_msl_to_core_ir(&m_lf, "lf_unit").unwrap();
        assert_eq!(ir.execution_model.entry_point, "main0");
    }

    #[test]
    fn parses_metallib_and_validates_strict_companion_and_flags() {
        let mtlb = parse_metallib_bytes(b"MTLBproduction").unwrap();
        assert_eq!(mtlb.container_kind, "apple_mtlb");
        assert!(parse_metallib_bytes(b"NOPE1234").is_err());

        // Offline deployment flag allow-list
        let ok = validate_metal_compiler_flags(
            "macos",
            &["-mmacosx-version-min=11.0".into(), "-c".into()],
            None,
        )
        .unwrap();
        assert_eq!(ok.offline_target_flags, vec!["-mmacosx-version-min=11.0"]);
        assert!(
            validate_metal_compiler_flags("macos", &["-mios-version-min=12.0".into()], None)
                .is_err()
        );
        assert!(validate_metal_compiler_flags(
            "macos",
            &[
                "-mmacosx-version-min=10.13".into(),
                "-mmacosx-version-min=11.0".into()
            ],
            None
        )
        .is_err());
        assert!(validate_metal_compiler_flags("macos", &["-DMODE=1".into()], None).is_err());

        // Footprint & precision contract strict type validation
        assert!(SampleFootprintCert::parse_strict(&json!({
            "id": "ok",
            "texture_view_sha256": "1".repeat(64),
            "sampler_state_sha256": "2".repeat(64),
            "global_normalized_uv": true,
            "view_kind": "color_float_2d",
            "max_abs_derivative_uv": [1, 1],
            "max_uv_delta": 0,
            "per_side_abs_error": 0,
            "max_abs_result": 2
        }))
        .is_some());
        assert!(SampleFootprintCert::parse_strict(&json!({
            "id": "bad",
            "texture_view_sha256": 12345,
            "sampler_state_sha256": "2".repeat(64),
            "global_normalized_uv": true,
            "view_kind": "color_float_2d",
            "max_abs_derivative_uv": "12",
            "max_uv_delta": 0,
            "per_side_abs_error": 0,
            "max_abs_result": 2
        }))
        .is_none());

        assert!(MetalPrecisionContract::parse_strict(
            &json!({"device": "  ", "compiler": "C", "ftz_fp16": true})
        )
        .is_none());
        assert!(MetalPrecisionContract::parse_strict(
            &json!({"device": true, "compiler": "C", "ftz_fp16": true})
        )
        .is_none());
        assert!(MetalPrecisionContract::parse_strict(
            &json!({"device": "D", "compiler": "C", "ftz_fp16": true})
        )
        .is_some());
    }

    #[test]
    fn metal_vec3_vs_packed_vec3_layout_strides() {
        let s = BTreeMap::new();
        assert_eq!(
            MslType::Vector {
                elem: MslScalar::Float,
                len: 3,
                packed: false
            }
            .byte_size_and_align(&s),
            Some((16, 16))
        );
        assert_eq!(
            MslType::Vector {
                elem: MslScalar::Float,
                len: 3,
                packed: true
            }
            .byte_size_and_align(&s),
            Some((12, 4))
        );
    }
}
