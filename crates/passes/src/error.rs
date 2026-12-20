use sv_dxil_frontend::DxilError;
use sv_ir::IrError;
use sv_smt::SmtError;
use sv_spirv_frontend::SpirvError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PassError {
    #[error("IR error: {0}")]
    Ir(#[from] IrError),

    #[error("SMT error: {0}")]
    Smt(#[from] SmtError),

    #[error("SPIR-V error: {0}")]
    Spirv(#[from] SpirvError),

    #[error("DXIL error: {0}")]
    Dxil(#[from] DxilError),

    #[error("Pass configuration error: {0}")]
    Config(String),
}
