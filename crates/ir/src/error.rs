use thiserror::Error;

#[derive(Debug, Error)]
pub enum IrError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON parse/serialize error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Schema validation error: {0}")]
    Schema(String),

    #[error("SSA validation error: {0}")]
    Ssa(String),

    #[error("Contract expression error: {0}")]
    ContractExpr(String),
}
