//! Keep the entire Windows batch inside a job before any solver or Java process starts.
use std::ffi::OsString;
use std::io::{self, Read, Write};
use std::process::{Command, ExitCode, ExitStatus, Stdio};
use std::thread;
use sv_ir::subprocess::spawn_kill_on_close_group;

const GUARD: &str = "__sv_batch_guard";
const WORKER: &str = "__sv_batch_worker";

pub(super) fn entry() -> Option<ExitCode> {
    let mut args = std::env::args_os();
    let exe = args.next()?;
    let subcommand = args.next()?;
    let status = if subcommand == "batch" {
        client(args)
    } else if subcommand == GUARD {
        guard(args)
    } else if subcommand == WORKER {
        let argv = [exe, OsString::from("batch")].into_iter().chain(args);
        return Some(super::run_cli(argv));
    } else {
        return None;
    };
    Some(match status {
        Ok(status) => ExitCode::from(
            status
                .code()
                .and_then(|n| u8::try_from(n).ok())
                .unwrap_or(2),
        ),
        Err(error) => {
            eprintln!("batch process supervision failed: {error}");
            ExitCode::from(2)
        }
    })
}

fn client(args: impl Iterator<Item = OsString>) -> io::Result<ExitStatus> {
    // A normal, unsuspended guard can always observe EOF, including when this
    // client is terminated before either process has finished starting up.
    let mut guard = Command::new(std::env::current_exe()?)
        .arg(GUARD)
        .args(args)
        .stdin(Stdio::piped())
        .spawn()?;
    let mut lifetime = guard
        .stdin
        .take()
        .ok_or_else(|| io::Error::other("missing batch guard pipe"))?;
    lifetime.write_all(b"B")?;
    // Holding the pipe separately prevents Child::wait from closing it.
    guard.wait()
}

fn guard(args: impl Iterator<Item = OsString>) -> io::Result<ExitStatus> {
    let mut hello = [0u8; 1];
    io::stdin().read_exact(&mut hello)?;
    if hello != *b"B" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid batch guard handshake",
        ));
    }
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.arg(WORKER).args(args).stdin(Stdio::null());
    // Finish assigning the worker before acting on client EOF. Every future
    // descendant then inherits this outer job at creation, including a child
    // whose own per-operation job assignment has not completed yet.
    let mut worker = spawn_kill_on_close_group(&mut cmd)?;
    thread::Builder::new()
        .name("batch-parent".into())
        .spawn(|| {
            let _ = io::stdin().read(&mut [0]);
            // Closing this guard's job handle releases the entire worker tree.
            std::process::exit(2);
        })?;
    worker.wait()
}
