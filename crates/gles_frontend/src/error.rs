use thiserror::Error;

#[derive(Debug, Error)]
pub enum GlesError {
    #[error("GLES I/O error: {0}")]
    Io(String),
    #[error("GLES preprocess/lexical error: {0}")]
    Lex(String),
    #[error("GLES parse error: {0}")]
    Parse(String),
    #[error("GLES layout error: {0}")]
    Layout(String),
    #[error("GLES lowering error: {0}")]
    Lowering(String),
}
