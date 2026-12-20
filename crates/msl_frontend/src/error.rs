use thiserror::Error;

#[derive(Debug, Error)]
pub enum MslError {
    #[error("MSL I/O error: {0}")]
    Io(String),
    #[error("MSL preprocess/lexical error: {0}")]
    Lex(String),
    #[error("MSL parse error: {0}")]
    Parse(String),
    #[error("Metal companion/metadata error: {0}")]
    Companion(String),
    #[error("Metal .metallib container error: {0}")]
    Metallib(String),
    #[error("MSL lowering error: {0}")]
    Lowering(String),
}
