use thiserror::Error;

#[derive(Debug, Error)]
pub enum ReadbackError {
    #[error("readback I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("readback JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("readback IR error: {0}")]
    Ir(#[from] sv_ir::IrError),

    #[error("GPU helper build error: {0}")]
    Build(String),

    #[error("GPU tool execution error: {0}")]
    Tool(String),

    #[error("GPU readback protocol error: {0}")]
    Protocol(String),

    #[error("GPU device unavailable: {0}")]
    DeviceUnavailable(String),
}
