use std::io::Write;
use std::ops::Deref;
use std::path::PathBuf;
use sv_smt::{SolverConfig, SolverDispatcher};

/// Independent dispatcher count for the acceptance ledger. Each test owns its dispatcher.
pub struct ControlDispatcher {
    inner: SolverDispatcher,
    counts: Option<PathBuf>,
}

impl ControlDispatcher {
    pub fn discover(config: SolverConfig) -> Self {
        let counts = config
            .smt_out_dir
            .as_ref()
            .filter(|_| std::env::var_os("SV_CONTROL_LEDGER").is_some())
            .map(|dir| dir.join("control.counts"));
        Self {
            inner: SolverDispatcher::discover(config),
            counts,
        }
    }
}

impl Deref for ControlDispatcher {
    type Target = SolverDispatcher;

    fn deref(&self) -> &SolverDispatcher {
        &self.inner
    }
}

impl Drop for ControlDispatcher {
    fn drop(&mut self) {
        if let Some(path) = &self.counts {
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .unwrap();
            file.write_all(format!("{}\n", self.inner.solve_calls()).as_bytes())
                .unwrap();
        }
    }
}
