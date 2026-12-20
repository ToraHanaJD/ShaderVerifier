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
pub mod layout;
pub mod lexer;
pub mod lower;
pub mod parser;

pub use ast::*;
pub use error::GlesError;
pub use layout::{compute_block_layout, compute_type_layout};
pub use lexer::preprocess_and_lex_gles;
pub use lower::lower_gles_to_core_ir;
pub use parser::{parse_gles_builtin_type, parse_gles_source, parse_gles_source_bytes};

use std::path::Path;
use sv_ir::ShaderStage;

impl GlesModule {
    pub fn from_file(path: &Path, stage: ShaderStage) -> Result<Self, GlesError> {
        let bytes = std::fs::read(path)
            .map_err(|e| GlesError::Io(format!("failed reading {}: {e}", path.display())))?;
        parse_gles_source_bytes(&bytes, &path.display().to_string(), stage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn malformed_tokens_and_excessive_expression_depth_return_errors() {
        let long = "1+".repeat(160);
        for body in [
            "int é = 0;".to_string(),
            "float a[4294967296];".into(),
            format!("int a = {long}1;"),
        ] {
            let source = format!("#version 310 es\nvoid main() {{ {body} }}");
            assert!(
                parse_gles_source(&source, "renamed", ShaderStage::Ps).is_err(),
                "{body}"
            );
        }
    }

    #[test]
    fn rejects_webgl300_compute_and_unexpanded_directives() {
        assert!(parse_gles_source(
            "#version 300 es\nprecision highp float;\nlayout(local_size_x=1) in;\nvoid main(){}",
            "bad.comp",
            ShaderStage::Cs
        )
        .is_err());
        assert!(parse_gles_source(
            "#version 310 es\n#define X 1\nvoid main(){}",
            "macro.frag",
            ShaderStage::Ps
        )
        .is_err());
        assert!(parse_gles_source(
            "#version 310 es\nvoid main(){ // splice\\\n }",
            "splice.frag",
            ShaderStage::Ps
        )
        .is_err());
    }

    #[test]
    fn computes_exact_std140_vs_std430_vec3_and_array_strides() {
        let src = "#version 310 es
precision highp float;
layout(local_size_x=1) in;
layout(std140, binding=0) uniform U { float a; vec3 b; float arr[2]; } u;
layout(std430, binding=1) buffer S { float a; vec3 b; float arr[2]; } s;
layout(shared, binding=2) uniform Bad { float x; } bad;
void main() {}";
        let m = parse_gles_source(src, "layout.comp", ShaderStage::Cs).unwrap();
        assert_eq!(m.blocks.len(), 3);
        let u = &m.blocks[0];
        assert!(u.layout_error.is_none());
        assert_eq!(u.fields[0].computed_byte_offset, Some(0));
        assert_eq!(u.fields[1].computed_byte_offset, Some(16)); // vec3 align 16
        assert_eq!(u.fields[1].computed_byte_size, Some(12)); // vec3 size 12
        assert_eq!(u.fields[2].computed_byte_offset, Some(32)); // std140 array align 16
        assert_eq!(u.fields[2].array_stride, Some(16)); // std140 float array stride 16

        let s = &m.blocks[1];
        assert!(s.layout_error.is_none());
        assert_eq!(s.fields[0].computed_byte_offset, Some(0));
        assert_eq!(s.fields[1].computed_byte_offset, Some(16)); // vec3 align 16 even in std430!
        assert_eq!(s.fields[2].computed_byte_offset, Some(28)); // std430 float array align 4 right after vec3 (16+12)!
        assert_eq!(s.fields[2].array_stride, Some(4)); // std430 float array stride 4

        let bad = &m.blocks[2];
        assert!(bad.layout_error.is_some()); // shared fails closed!

        let ir = lower_gles_to_core_ir(&m, "layout_unit").unwrap();
        assert_eq!(ir.execution_model.local_size, Some([1, 1, 1]));
    }

    #[test]
    fn validates_gles_precision_contract_strictly() {
        let ok = GlesPrecisionContract::parse_json(&json!({
            "device": "D", "compiler": "C", "mediump_float": "fp16", "ftz_fp16": false
        }));
        assert!(ok.is_named());
        assert!(ok.malformed.is_none());

        for bad in [
            json!({"device": "D", "compiler": "C", "mediump_float": "float16"}),
            json!({"device": "D", "compiler": "C", "mediump_float": null}),
            json!({"device": "D", "compiler": "C", "ftz_fp16": "false"}),
            json!({"device": "D", "compiler": "C", "mediump_int": "fp16"}),
        ] {
            let p = GlesPrecisionContract::parse_json(&bad);
            assert!(p.malformed.is_some(), "expected malformed for {bad}");
        }
        assert!(
            !GlesPrecisionContract::parse_json(&json!({"device": "  ", "compiler": "C"}))
                .is_named()
        );
        assert!(
            !GlesPrecisionContract::parse_json(&json!({"device": true, "compiler": "C"}))
                .is_named()
        );
    }
}
