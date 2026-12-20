use thiserror::Error;

#[derive(Debug, Error)]
pub enum DxbcError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("DXBC container error: {0}")]
    Container(String),
    #[error("DXBC signature error: {0}")]
    Signature(String),
    #[error("DXBC RDEF reflection error: {0}")]
    Reflection(String),
    #[error("DXBC SM4/SM5 bytecode error: {0}")]
    Bytecode(String),
    #[error("DXBC lowering error: {0}")]
    Lowering(String),
}
