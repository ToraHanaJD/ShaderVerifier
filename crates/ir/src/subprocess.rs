//! Bounded synchronous and persistent worker execution shared by solver and validator adapters.
use command_group::{CommandGroup, GroupChild};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Spawn under a group whose Windows job is terminated when its last handle closes.
pub fn spawn_kill_on_close_group(command: &mut Command) -> io::Result<GroupChild> {
    let mut group = command.group();
    #[cfg(windows)]
    group.kill_on_drop(true);
    group.spawn()
}

fn read_pipe(pipe: impl Read, limit: usize, overflow: &AtomicBool) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    pipe.take((limit as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        overflow.store(true, Ordering::Release);
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "child output exceeds limit",
        ));
    }
    Ok(bytes)
}

fn finished<T>(worker: JoinHandle<io::Result<T>>) -> io::Result<T> {
    worker
        .join()
        .map_err(|_| io::Error::other("child pipe worker failed"))?
}

/// Returns None on deadline expiry, including when only a descendant holds a pipe.
/// Each stream has its own byte limit. On Windows the process is assigned to a
/// kill-on-close Job Object before any of its threads can run.
pub fn run_bounded(
    command: &mut Command,
    input: Vec<u8>,
    timeout: Duration,
    output_limit: usize,
) -> io::Result<Option<Output>> {
    let start = Instant::now();
    RunningCommand::spawn(command, input, output_limit)?.finish(start, timeout)
}

struct RunningCommand {
    overflow: Arc<AtomicBool>,
    group: GroupChild,
    writer: JoinHandle<io::Result<()>>,
    reader: JoinHandle<io::Result<Vec<u8>>>,
    errors: JoinHandle<io::Result<Vec<u8>>>,
}

impl RunningCommand {
    fn spawn(command: &mut Command, input: Vec<u8>, output_limit: usize) -> io::Result<Self> {
        let mut group = spawn_kill_on_close_group(
            command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped()),
        )?;
        let child = group.inner();
        let missing = || io::Error::other("requested child pipe missing");
        let mut stdin = child.stdin.take().ok_or_else(missing)?;
        let stdout = child.stdout.take().ok_or_else(missing)?;
        let stderr = child.stderr.take().ok_or_else(missing)?;
        let writer = thread::Builder::new().spawn(move || stdin.write_all(&input))?;
        let overflow = Arc::new(AtomicBool::new(false));
        let stdout_overflow = Arc::clone(&overflow);
        let stderr_overflow = Arc::clone(&overflow);
        let reader = thread::Builder::new()
            .spawn(move || read_pipe(stdout, output_limit, &stdout_overflow))?;
        let errors = thread::Builder::new()
            .spawn(move || read_pipe(stderr, output_limit, &stderr_overflow))?;
        Ok(Self {
            overflow,
            group,
            writer,
            reader,
            errors,
        })
    }

    fn finish(self, start: Instant, timeout: Duration) -> io::Result<Option<Output>> {
        let Self {
            overflow,
            mut group,
            writer,
            reader,
            errors,
        } = self;
        loop {
            let remaining = timeout.saturating_sub(start.elapsed());
            let over_limit = overflow.load(Ordering::Acquire);
            if over_limit || remaining.is_zero() {
                group.kill()?;
                #[cfg(windows)]
                {
                    group.inner().wait()?;
                    let _ = writer.join();
                    let _ = reader.join();
                    let _ = errors.join();
                }
                #[cfg(unix)]
                thread::Builder::new().spawn(move || group.wait())?;
                if over_limit {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "child output exceeds limit",
                    ));
                }
                return Ok(None);
            }
            if let Some(status) = group.inner().try_wait()? {
                if writer.is_finished() && reader.is_finished() && errors.is_finished() {
                    let sent = finished(writer);
                    if status.success() {
                        sent?;
                    }
                    return Ok(Some(Output {
                        status,
                        stdout: finished(reader)?,
                        stderr: finished(errors)?,
                    }));
                }
            }
            thread::sleep(remaining.min(Duration::from_millis(2)));
        }
    }
}

enum WorkerEvent {
    Stdout(Vec<u8>),
    Stderr(Vec<u8>),
    StdoutEof,
    IoErr(String),
}

#[derive(Debug, Clone)]
pub struct WorkerResponse {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerFailure {
    Timeout,
    OutputLimitExceeded,
    BrokenPipeOrExit(String),
}

impl std::fmt::Display for WorkerFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorkerFailure::Timeout => write!(f, "persistent worker timed out"),
            WorkerFailure::OutputLimitExceeded => {
                write!(f, "persistent worker stream exceeded byte limit")
            }
            WorkerFailure::BrokenPipeOrExit(msg) => {
                write!(f, "persistent worker exited or broke pipe: {msg}")
            }
        }
    }
}

/// Long-lived interactive worker process assigned to a Windows Job Object (`kill_on_drop(true)`).
/// Uses dedicated non-blocking pipe threads so hung children, blocked stdin pipes, and
/// oversized single-line outputs are all bounded by a single wall-clock deadline and byte limit.
pub struct PersistentWorker {
    group: GroupChild,
    pid: u32,
    tx_stdin: Option<SyncSender<Vec<u8>>>,
    rx_events: Receiver<WorkerEvent>,
    pipes: Vec<JoinHandle<()>>,
    alive: bool,
}

impl PersistentWorker {
    pub fn spawn(command: &mut Command) -> io::Result<Self> {
        let mut group = spawn_kill_on_close_group(
            command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped()),
        )?;
        let pid = group.id();
        let child = group.inner();
        let missing = || io::Error::other("requested persistent worker pipe missing");
        let mut stdin = child.stdin.take().ok_or_else(missing)?;
        let stdout = child.stdout.take().ok_or_else(missing)?;
        let stderr = child.stderr.take().ok_or_else(missing)?;

        let (tx_stdin, rx_stdin) = mpsc::sync_channel::<Vec<u8>>(4);
        let (tx_events, rx_events) = mpsc::sync_channel::<WorkerEvent>(256);

        let tx_write_err = tx_events.clone();
        let writer = thread::Builder::new().spawn(move || {
            while let Ok(payload) = rx_stdin.recv() {
                if let Err(e) = stdin.write_all(&payload).and_then(|()| stdin.flush()) {
                    let _ = tx_write_err.send(WorkerEvent::IoErr(format!("stdin write: {e}")));
                    break;
                }
            }
        })?;

        let tx_out = tx_events.clone();
        let reader = thread::Builder::new().spawn(move || {
            let mut reader = BufReader::with_capacity(16 * 1024, stdout);
            loop {
                match reader.fill_buf() {
                    Ok([]) => {
                        let _ = tx_out.send(WorkerEvent::StdoutEof);
                        break;
                    }
                    Ok(buf) => {
                        let chunk = buf.to_vec();
                        let len = chunk.len();
                        reader.consume(len);
                        if tx_out.send(WorkerEvent::Stdout(chunk)).is_err() {
                            break;
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        let _ = tx_out.send(WorkerEvent::IoErr(format!("stdout read: {e}")));
                        break;
                    }
                }
            }
        })?;

        let errors = thread::Builder::new().spawn(move || {
            let mut reader = BufReader::with_capacity(8 * 1024, stderr);
            loop {
                match reader.fill_buf() {
                    Ok([]) => break,
                    Ok(buf) => {
                        let chunk = buf.to_vec();
                        let len = chunk.len();
                        reader.consume(len);
                        if tx_events.send(WorkerEvent::Stderr(chunk)).is_err() {
                            break;
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        })?;

        Ok(Self {
            group,
            pid,
            tx_stdin: Some(tx_stdin),
            rx_events,
            pipes: vec![writer, reader, errors],
            alive: true,
        })
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn is_alive(&mut self) -> bool {
        if !self.alive {
            return false;
        }
        matches!(self.group.inner().try_wait(), Ok(None))
    }

    fn terminate(&mut self) {
        if self.alive {
            self.tx_stdin.take();
            // The leader may have exited while a descendant still owns its pipes.
            let _ = self.group.kill();
            self.alive = false;
        }
    }

    pub fn kill_tree(&mut self) {
        self.terminate();
        // Drop the bounded reader queue before joining a sender blocked on a full queue.
        let (_, disconnected) = mpsc::channel();
        drop(std::mem::replace(&mut self.rx_events, disconnected));
        let _ = self.group.inner().wait();
        for pipe in self.pipes.drain(..) {
            let _ = pipe.join();
        }
    }

    /// Read a framed response without sending a request (used for startup readiness handshakes).
    pub fn recv_until(
        &mut self,
        deadline: Instant,
        output_limit: usize,
        mut split_frame: impl FnMut(&[u8]) -> Option<usize>,
    ) -> Result<WorkerResponse, WorkerFailure> {
        self.collect_until(deadline, output_limit, &mut split_frame)
    }

    /// Send `request` and read stdout/stderr until `split_frame(&stdout_buf)` returns `Some(frame_end)`.
    /// Each request accepts exactly one frame.
    /// On timeout, byte-limit overflow, or broken pipe, kills the entire Job Object tree!
    pub fn transact(
        &mut self,
        request: &[u8],
        deadline: Instant,
        output_limit: usize,
        mut split_frame: impl FnMut(&[u8]) -> Option<usize>,
    ) -> Result<WorkerResponse, WorkerFailure> {
        if !self.is_alive() {
            self.kill_tree();
            return Err(WorkerFailure::BrokenPipeOrExit(
                "worker process exited prior to request".into(),
            ));
        }
        let Some(tx) = &self.tx_stdin else {
            self.kill_tree();
            return Err(WorkerFailure::BrokenPipeOrExit("stdin closed".into()));
        };
        if tx.try_send(request.to_vec()).is_err() {
            self.kill_tree();
            return Err(WorkerFailure::BrokenPipeOrExit(
                "writer channel disconnected".into(),
            ));
        }
        self.collect_until(deadline, output_limit, &mut split_frame)
    }

    fn collect_until(
        &mut self,
        deadline: Instant,
        output_limit: usize,
        split_frame: &mut dyn FnMut(&[u8]) -> Option<usize>,
    ) -> Result<WorkerResponse, WorkerFailure> {
        let mut stdout_buf = Vec::new();
        let mut stderr_buf = Vec::new();

        loop {
            if let Some(end) = split_frame(&stdout_buf) {
                if end > stdout_buf.len() || !stdout_buf[end..].iter().all(u8::is_ascii_whitespace)
                {
                    self.kill_tree();
                    return Err(WorkerFailure::BrokenPipeOrExit(
                        "unexpected trailing response".into(),
                    ));
                }
                stdout_buf.truncate(end);
                return Ok(WorkerResponse {
                    stdout: stdout_buf,
                    stderr: stderr_buf,
                });
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                self.kill_tree();
                return Err(WorkerFailure::Timeout);
            }
            match self.rx_events.recv_timeout(remaining) {
                Ok(WorkerEvent::Stdout(chunk)) => {
                    stdout_buf.extend_from_slice(&chunk);
                    if stdout_buf.len() > output_limit {
                        self.kill_tree();
                        return Err(WorkerFailure::OutputLimitExceeded);
                    }
                }
                Ok(WorkerEvent::Stderr(chunk)) => {
                    stderr_buf.extend_from_slice(&chunk);
                    if stderr_buf.len() > output_limit {
                        self.kill_tree();
                        return Err(WorkerFailure::OutputLimitExceeded);
                    }
                }
                Ok(WorkerEvent::StdoutEof) => {
                    self.kill_tree();
                    let err_txt = String::from_utf8_lossy(&stderr_buf).trim().to_string();
                    return Err(WorkerFailure::BrokenPipeOrExit(if err_txt.is_empty() {
                        "unexpected stdout EOF".into()
                    } else {
                        format!("unexpected stdout EOF | stderr: {err_txt}")
                    }));
                }
                Ok(WorkerEvent::IoErr(msg)) => {
                    self.kill_tree();
                    return Err(WorkerFailure::BrokenPipeOrExit(msg));
                }
                Err(RecvTimeoutError::Timeout) => {
                    self.kill_tree();
                    return Err(WorkerFailure::Timeout);
                }
                Err(RecvTimeoutError::Disconnected) => {
                    self.kill_tree();
                    return Err(WorkerFailure::BrokenPipeOrExit(
                        "event channel disconnected".into(),
                    ));
                }
            }
        }
    }
}

impl Drop for PersistentWorker {
    fn drop(&mut self) {
        // Pool slots are thread-local. Windows TLS teardown holds the loader lock:
        // terminate the job here and let disconnected pipe threads exit independently.
        self.terminate();
    }
}

/// Frame splitter for newline-delimited JSON-lines protocols: returns the byte index just after `\n`.
pub fn split_first_newline(buf: &[u8]) -> Option<usize> {
    buf.iter().position(|&b| b == b'\n').map(|idx| idx + 1)
}

/// Frame splitter for SMT-LIB2 `(echo "<sentinel>")` interactive protocols.
/// Matches a complete newline-terminated line whose trimmed content (with optional quotes stripped)
/// equals `sentinel`.
pub fn split_sentinel_line(buf: &[u8], sentinel: &str) -> Option<usize> {
    let mut pos = 0usize;
    while let Some(rel_nl) = buf.get(pos..)?.iter().position(|&b| b == b'\n') {
        let line_end = pos + rel_nl;
        let line = &buf[pos..line_end];
        if let Ok(text) = std::str::from_utf8(line) {
            let trimmed = text.trim().trim_matches('"');
            if trimmed == sentinel {
                return Some(line_end + 1);
            }
        }
        pos = line_end + 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_python() -> std::path::PathBuf {
        crate::profile::ResolvedToolchain::resolve(None, &crate::profile::ToolOverrides::default())
            .python_bin
            .expect("python executable for subprocess tests")
    }

    #[cfg(windows)]
    #[test]
    fn inherited_pipes_do_not_outlive_the_solver_deadline() {
        use std::fs::{self, OpenOptions};
        use std::os::windows::fs::OpenOptionsExt;

        let marker = std::env::temp_dir().join(format!("sv-child-pipe-{}.txt", std::process::id()));
        let _ = fs::remove_file(&marker);
        let descendant =
            "import sys,time; f=open(sys.argv[1],'w'); f.write('ready'); f.flush(); time.sleep(30)";
        let parent = "import sys,subprocess; subprocess.Popen([sys.executable,'-I','-B','-c',sys.argv[1],sys.argv[2]],stdout=sys.stdout,stderr=sys.stderr)";
        let mut cmd = Command::new(test_python());
        cmd.env("PYTHONDONTWRITEBYTECODE", "1")
            .args(["-I", "-B", "-c", parent, descendant])
            .arg(&marker);
        let mut child = RunningCommand::spawn(&mut cmd, vec![], 4096).unwrap();

        // Start the wait assertion only after both sides of the regression are observable.
        let setup = Instant::now();
        loop {
            let ready = fs::read_to_string(&marker).is_ok_and(|text| text == "ready");
            if ready && child.group.inner().try_wait().unwrap().is_some() {
                break;
            }
            assert!(
                setup.elapsed() < Duration::from_secs(20),
                "fixture did not become ready"
            );
            thread::sleep(Duration::from_millis(10));
        }
        assert!(OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&marker)
            .is_err());
        let start = Instant::now();
        assert!(child
            .finish(start, Duration::from_millis(150))
            .unwrap()
            .is_none());
        assert!(start.elapsed() < Duration::from_secs(3));

        // Windows termination is asynchronous; exclusive access proves the descendant died.
        let cleanup = Instant::now();
        while OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&marker)
            .is_err()
        {
            assert!(
                cleanup.elapsed() < Duration::from_secs(2),
                "descendant still owns the marker"
            );
            thread::sleep(Duration::from_millis(10));
        }
        fs::remove_file(marker).unwrap();
    }

    #[test]
    fn incomplete_duplicate_and_stderr_frames_retire_the_worker() {
        for (reply, limit) in [
            ("sys.stdout.write('partial')", 4096),
            ("sys.stdout.write('one\\ntwo\\n')", 4096),
            ("sys.stderr.write('x'*8192); sys.stderr.flush()", 128),
        ] {
            let script = format!("import sys; sys.stdin.readline(); {reply}; sys.stdout.flush()");
            let mut cmd = Command::new(test_python());
            cmd.args(["-I", "-B", "-u", "-c", &script]);
            let mut worker = PersistentWorker::spawn(&mut cmd).unwrap();
            let response = worker.transact(
                b"request\n",
                Instant::now() + Duration::from_secs(3),
                limit,
                split_first_newline,
            );
            assert!(response.is_err(), "{reply}");
            assert!(!worker.is_alive());
        }
    }

    #[test]
    fn one_shot_reports_overflow_while_child_still_waits() {
        let mut cmd = Command::new(test_python());
        cmd.args([
            "-I",
            "-B",
            "-u",
            "-c",
            "import sys,time; sys.stderr.write('x'*8192); sys.stderr.flush(); time.sleep(15)",
        ]);
        let start = Instant::now();
        let error = run_bounded(&mut cmd, vec![], Duration::from_secs(10), 1024).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[cfg(windows)]
    #[test]
    fn persistent_worker_kills_grandchild_on_timeout_and_enforces_byte_limit() {
        use std::fs::{self, OpenOptions};
        use std::os::windows::fs::OpenOptionsExt;

        let py = test_python();
        let marker =
            std::env::temp_dir().join(format!("sv-persistent-tree-{}.txt", std::process::id()));
        let _ = fs::remove_file(&marker);

        let script = r#"
import json, subprocess, sys, time
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    op = req["op"]
    if op == "echo":
        print(json.dumps({"ok": req["v"]}), flush=True)
    elif op == "flood":
        sys.stdout.write("x" * 16384 + "\n")
        sys.stdout.flush()
    elif op == "hang_with_child":
        child_code = "import sys,time; f=open(sys.argv[1],'w'); f.write('locked'); f.flush(); time.sleep(30)"
        subprocess.Popen([sys.executable, "-I", "-B", "-c", child_code, req["marker"]], stdout=sys.stdout, stderr=sys.stderr)
        time.sleep(30)
"#;
        let mut cmd = Command::new(&py);
        cmd.env("PYTHONDONTWRITEBYTECODE", "1")
            .args(["-I", "-B", "-u", "-c", script]);
        let mut w = PersistentWorker::spawn(&mut cmd).unwrap();
        let ready = w
            .recv_until(
                Instant::now() + Duration::from_secs(5),
                4096,
                split_first_newline,
            )
            .unwrap();
        assert!(String::from_utf8_lossy(&ready.stdout).contains("ready"));

        // 1. Multi-request reuse on same worker
        for v in [1, 2, 3] {
            let req = format!("{{\"op\":\"echo\",\"v\":{v}}}\n");
            let resp = w
                .transact(
                    req.as_bytes(),
                    Instant::now() + Duration::from_secs(5),
                    4096,
                    split_first_newline,
                )
                .unwrap();
            assert!(String::from_utf8_lossy(&resp.stdout).contains(&format!("\"ok\": {v}")));
        }

        // 2. Timeout kills parent AND grandchild holding exclusive marker file!
        let req =
            serde_json::json!({"op": "hang_with_child", "marker": marker.display().to_string()});
        let req_line = format!("{req}\n");
        let t0 = Instant::now();
        let err = w
            .transact(
                req_line.as_bytes(),
                Instant::now() + Duration::from_millis(600),
                4096,
                split_first_newline,
            )
            .unwrap_err();
        assert_eq!(err, WorkerFailure::Timeout);
        assert!(t0.elapsed() < Duration::from_secs(4));

        // Verify grandchild is terminated by acquiring exclusive lock on marker (if created)
        if marker.is_file() {
            let cleanup = Instant::now();
            while OpenOptions::new()
                .read(true)
                .share_mode(0)
                .open(&marker)
                .is_err()
            {
                assert!(
                    cleanup.elapsed() < Duration::from_secs(3),
                    "grandchild still holds marker after Job Object kill"
                );
                thread::sleep(Duration::from_millis(10));
            }
            let _ = fs::remove_file(&marker);
        }

        // 3. Output byte limit overflow terminates worker cleanly
        let mut cmd2 = Command::new(&py);
        cmd2.env("PYTHONDONTWRITEBYTECODE", "1")
            .args(["-I", "-B", "-u", "-c", script]);
        let mut w2 = PersistentWorker::spawn(&mut cmd2).unwrap();
        let _ = w2
            .recv_until(
                Instant::now() + Duration::from_secs(5),
                4096,
                split_first_newline,
            )
            .unwrap();
        let err2 = w2
            .transact(
                b"{\"op\":\"flood\"}\n",
                Instant::now() + Duration::from_secs(5),
                2048,
                split_first_newline,
            )
            .unwrap_err();
        assert_eq!(err2, WorkerFailure::OutputLimitExceeded);
        assert!(!w2.is_alive());
    }
}
