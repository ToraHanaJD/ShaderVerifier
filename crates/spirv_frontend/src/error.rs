use sv_ir::IrError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SpirvError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("IR error: {0}")]
    Ir(#[from] IrError),

    #[error("SPIR-V binary parse error: {0}")]
    Parse(String),

    #[error("SPIR-V entry point not found: {0}")]
    EntryNotFound(String),
}
