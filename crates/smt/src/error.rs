use sv_ir::IrError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SmtError {
    #[error("IR error: {0}")]
    Ir(#[from] IrError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Non-portable SMT-LIB2 generated: {0}")]
    Portability(String),

    #[error("Solver unavailable: {0}")]
    SolverUnavailable(String),

    #[error("Solver execution error: {0}")]
    SolverExec(String),

    #[error("DAG error: {0}")]
    Dag(String),
}
