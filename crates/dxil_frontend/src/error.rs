use sv_ir::IrError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DxilError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("IR error: {0}")]
    Ir(#[from] IrError),

    #[error("DXContainer parse error: {0}")]
    Container(String),

    #[error("LLVM 3.7 bitcode parse error: {0}")]
    Bitcode(String),

    #[error("DXIL binding error: {0}")]
    Binding(String),

    #[error("DXIL validation error: {0}")]
    Validator(String),
}
