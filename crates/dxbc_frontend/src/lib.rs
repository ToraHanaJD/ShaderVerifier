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

pub mod bytecode;
pub mod container;
pub mod error;
pub mod lower;
pub mod rdef;
pub mod signature;

pub use bytecode::{
    is_atomic_opcode, is_declaration_opcode, opcode_name, parse_dxbc_bytecode, DxbcBytecode,
    DxbcIndex, DxbcInstruction, DxbcOperand, DxbcOperandType, DxbcTgsmDecl, SelectionMode,
};
pub use container::{parse_dxbc_container, DxbcChunk, DxbcContainer, SIGNATURE_CHUNK_TAGS};
pub use error::DxbcError;
pub use lower::lower_dxbc_to_core_ir;
pub use rdef::{
    parse_rdef_chunk, DxbcCBufferDesc, DxbcCBufferVar, DxbcReflection, DxbcResourceBinding,
};
pub use signature::{parse_signature_chunk, DxbcSignatureElement};

use std::path::Path;

#[derive(Debug, Clone)]
pub struct DxbcModule {
    pub source_path: String,
    pub container: DxbcContainer,
    pub reflection: DxbcReflection,
    pub input_signature: Vec<DxbcSignatureElement>,
    pub output_signature: Vec<DxbcSignatureElement>,
    pub patch_signature: Vec<DxbcSignatureElement>,
    pub sfi0_flags: u64,
    pub bytecode: DxbcBytecode,
    pub has_min_precision: bool,
}

impl DxbcModule {
    pub fn from_file(path: &Path) -> Result<Self, DxbcError> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes, path.display().to_string())
    }

    pub fn from_bytes(bytes: &[u8], source_path: String) -> Result<Self, DxbcError> {
        let container = parse_dxbc_container(bytes)?;
        let reflection = if let Some(rdef) = container.payloads.get("RDEF") {
            parse_rdef_chunk(rdef)?
        } else {
            DxbcReflection::default()
        };

        let input_signature = if let Some(p) = container.payloads.get("ISG1") {
            parse_signature_chunk("ISG1", p)?
        } else if let Some(p) = container.payloads.get("ISGN") {
            parse_signature_chunk("ISGN", p)?
        } else {
            Vec::new()
        };
        let output_signature = if let Some(p) = container.payloads.get("OSG1") {
            parse_signature_chunk("OSG1", p)?
        } else if let Some(p) = container.payloads.get("OSG5") {
            parse_signature_chunk("OSG5", p)?
        } else if let Some(p) = container.payloads.get("OSGN") {
            parse_signature_chunk("OSGN", p)?
        } else {
            Vec::new()
        };
        let patch_signature = if let Some(p) = container.payloads.get("PSG1") {
            parse_signature_chunk("PSG1", p)?
        } else if let Some(p) = container.payloads.get("PCSG") {
            parse_signature_chunk("PCSG", p)?
        } else {
            Vec::new()
        };

        let sfi0_flags = container
            .payloads
            .get("SFI0")
            .and_then(|p| p.get(0..8))
            .and_then(|s| <[u8; 8]>::try_from(s).ok())
            .map(u64::from_le_bytes)
            .unwrap_or(0);

        let (_, prog_payload) = container
            .program_chunk()
            .ok_or_else(|| DxbcError::Container("missing SHDR/SHEX program chunk".into()))?;
        let bytecode = parse_dxbc_bytecode(prog_payload)?;

        let sig_min_prec = input_signature
            .iter()
            .chain(output_signature.iter())
            .chain(patch_signature.iter())
            .any(|e| e.min_precision != 0);
        let has_min_precision = sig_min_prec
            || reflection.has_min_precision
            || bytecode.has_min_precision
            || (sfi0_flags & 0x10) != 0;

        Ok(Self {
            source_path,
            container,
            reflection,
            input_signature,
            output_signature,
            patch_signature,
            sfi0_flags,
            bytecode,
            has_min_precision,
        })
    }

    pub fn varying_row_count(&self) -> u32 {
        use sv_ir::ShaderStage;
        let mut best = 0u32;
        if !matches!(self.bytecode.stage, ShaderStage::Vs | ShaderStage::Cs) {
            let cnt = self
                .input_signature
                .iter()
                .filter(|s| !s.is_system_value())
                .map(|s| s.register)
                .collect::<std::collections::BTreeSet<_>>()
                .len() as u32;
            best = best.max(cnt);
        }
        if !matches!(self.bytecode.stage, ShaderStage::Ps | ShaderStage::Cs) {
            let cnt = self
                .output_signature
                .iter()
                .filter(|s| !s.is_system_value())
                .map(|s| s.register)
                .collect::<std::collections::BTreeSet<_>>()
                .len() as u32;
            best = best.max(cnt);
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sv_ir::discover_windows_sdk_x64_tool;

    fn build_minimal_dxbc(chunks: &[([u8; 4], &[u8])]) -> Vec<u8> {
        let dir_size = 32 + 4 * chunks.len();
        let mut offsets = Vec::with_capacity(chunks.len());
        let mut cur = dir_size;
        for &(_, payload) in chunks {
            offsets.push(cur as u32);
            cur += 8 + payload.len();
        }
        let mut buf = Vec::with_capacity(cur);
        buf.extend_from_slice(b"DXBC");
        buf.extend_from_slice(&[0u8; 16]); // checksum placeholder
        buf.extend_from_slice(&1u32.to_le_bytes()); // version
        buf.extend_from_slice(&(cur as u32).to_le_bytes());
        buf.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        for off in offsets {
            buf.extend_from_slice(&off.to_le_bytes());
        }
        for &(tag, payload) in chunks {
            buf.extend_from_slice(&tag);
            buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            buf.extend_from_slice(payload);
        }
        buf
    }

    #[test]
    fn malformed_shader_model_declarations_and_operands_are_bounded_errors() {
        for instruction in [
            vec![0x0100_0000 | 101],
            vec![0x0100_0000 | 54],
            vec![0x0200_0000 | 104, u32::MAX],
            vec![0x0400_0000 | 155, 1, 0, 1],
            vec![0x0400_0000 | 155, u32::MAX, u32::MAX, 1],
            vec![0x0100_0000 | 0x7ff],
            vec![0x0100_0000 | 48],
            vec![0x0100_0000 | 21],
        ] {
            let mut words = vec![0x0005_0050, (instruction.len() + 2) as u32];
            words.extend(instruction);
            let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            assert!(parse_dxbc_bytecode(&bytes).is_err());
        }
    }

    #[test]
    fn rejects_malformed_truncated_overlapping_and_dxil_containers() {
        assert!(parse_dxbc_container(b"DXBC").is_err());
        assert!(parse_dxbc_container(&[0u8; 40]).is_err());

        // Minimal valid SHEX cs_5_0 (version=0x00050050, count=3, ret=0x0100003e)
        let shex: Vec<u8> = [0x0005_0050u32, 3, 0x0100_003e]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let valid = build_minimal_dxbc(&[(*b"SHEX", &shex)]);
        let parsed = DxbcModule::from_bytes(&valid, "mem.dxbc".into()).unwrap();
        assert_eq!(parsed.bytecode.shader_model, "cs_5_0");
        assert_eq!(parsed.bytecode.instructions.len(), 1);

        // Truncated valid container must fail gracefully
        for cut in [0usize, 16, 32, valid.len() - 4, valid.len() - 1] {
            assert!(DxbcModule::from_bytes(&valid[..cut], "trunc.dxbc".into()).is_err());
        }

        // Overlapping chunk offsets must return Overlapping error
        let mut two = build_minimal_dxbc(&[(*b"SHEX", &shex), (*b"ISGN", &[0u8; 8])]);
        let off0 = u32::from_le_bytes([two[32], two[33], two[34], two[35]]);
        two[36..40].copy_from_slice(&off0.to_le_bytes());
        let err = parse_dxbc_container(&two).unwrap_err().to_string();
        assert!(
            err.contains("duplicate") || err.contains("Overlapping"),
            "err={err}"
        );

        // Distinct tag but overlapping payload interval
        let mut ov = build_minimal_dxbc(&[(*b"SHEX", &shex), (*b"ISGN", &[0u8; 8])]);
        let bad_off = off0 + 4;
        ov[36..40].copy_from_slice(&bad_off.to_le_bytes());
        assert!(parse_dxbc_container(&ov).is_err());

        // Embedded DXIL chunk must be rejected
        let dxil_mix = build_minimal_dxbc(&[(*b"SHEX", &shex), (*b"DXIL", &[0u8; 8])]);
        assert!(parse_dxbc_container(&dxil_mix).is_err());

        // Truncated instruction length inside SHEX
        let bad_shex: Vec<u8> = [0x0005_0050u32, 3, 0x0900_003e]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let bad_c = build_minimal_dxbc(&[(*b"SHEX", &bad_shex)]);
        assert!(DxbcModule::from_bytes(&bad_c, "bad_inst.dxbc".into()).is_err());
    }

    #[test]
    fn parses_real_fxc_compiled_dxbc_and_lowers_to_core_ir() {
        let fxc = discover_windows_sdk_x64_tool("fxc.exe").expect("Windows SDK fxc.exe required");
        let dir = std::env::temp_dir().join(format!("sv_dxbc_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let hlsl = dir.join("probe.hlsl");
        let dxbc = dir.join("probe.dxbc");
        std::fs::write(
            &hlsl,
            "cbuffer Params : register(b3) { uint2 offset; };\n\
             RWStructuredBuffer<uint> dst : register(u2);\n\
             groupshared uint bank[6];\n\
             [numthreads(3,2,1)] void main(uint i : SV_GroupIndex, uint3 g : SV_GroupID) {\n\
               bank[i] = i + offset.y;\n\
               GroupMemoryBarrierWithGroupSync();\n\
               dst[i] = bank[i ^ 1u] + g.x;\n\
             }\n",
        )
        .unwrap();
        let out = std::process::Command::new(&fxc)
            .args([
                "/nologo",
                "/T",
                "cs_5_0",
                "/E",
                "main",
                "/Fo",
                dxbc.to_str().unwrap(),
                hlsl.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "fxc failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let m = DxbcModule::from_file(&dxbc).unwrap();
        assert_eq!(m.bytecode.shader_model, "cs_5_0");
        assert_eq!(m.bytecode.num_threads, Some([3, 2, 1]));
        assert_eq!(m.bytecode.tgsm.get(&0).map(|t| t.total_bytes()), Some(24));
        assert_eq!(
            m.reflection.cbuffer_field_map.get("Params.offset.y"),
            Some(&(3, 0, 1, "uint".to_string()))
        );
        assert_eq!(
            m.reflection
                .structured_element_types
                .get("dst")
                .map(String::as_str),
            Some("uint")
        );
        let ir = lower_dxbc_to_core_ir(&m, "probe_unit").unwrap();
        assert_eq!(ir.execution_model.local_size, Some([3, 2, 1]));
        assert_eq!(ir.shared_memory.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
