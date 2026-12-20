use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct Fixture(pub PathBuf);

impl Fixture {
    pub fn compile(name: &str, entry: &str, model: &str, flags: &[&str]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dxc = sv_ir::ResolvedToolchain::resolve(None, &Default::default())
            .dxc_bin
            .expect("Windows SDK DXC or SV_DXC_BIN required");
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        let artifact = Self(std::env::temp_dir().join(format!(
            "sv-{name}-{}-{}.dxil",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )));
        let out = Command::new(dxc)
            .args(["-T", model, "-E", entry])
            .args(flags)
            .arg("-Fo")
            .arg(&artifact.0)
            .arg(source)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{name} {model}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        artifact
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
