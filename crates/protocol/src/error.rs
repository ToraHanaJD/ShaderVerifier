use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("protocol IR schema error: {0}")]
    Schema(String),

    #[error("protocol IR validation error: {0}")]
    Validation(String),

    #[error("bit-packed state layout error: {0}")]
    BitPack(String),

    #[error("concrete evaluation error: {0}")]
    Eval(String),

    #[error("SMT encoding or dispatch error: {0}")]
    Smt(String),

    #[error("TLC execution error: {0}")]
    Tlc(String),

    #[error("receipt integrity error: {0}")]
    Receipt(String),

    #[error("IR error: {0}")]
    Ir(#[from] sv_ir::IrError),

    #[error("SMT crate error: {0}")]
    SmtCrate(#[from] sv_smt::SmtError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
