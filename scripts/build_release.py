"""Build a path-remapped Windows x64 release using the active MSVC Rust toolchain."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def release_flags():
    # rustc uses the last matching prefix. More specific roots override HOME.
    prefixes = [
        (Path.home(), "user"),
        (Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")), "cargo"),
        (Path(os.environ.get("RUSTUP_HOME", Path.home() / ".rustup")), "rustup"),
        (Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()), "rust"),
        (ROOT, "src"),
    ]
    flags = []
    for path, name in prefixes:
        root = path.resolve()
        for prefix in dict.fromkeys([str(root), root.as_posix()]):
            flags.append(f"--remap-path-prefix={prefix}={name}")
    return [*flags, "-Cstrip=symbols", "-Clink-arg=/DEBUG:NONE", "-Clink-arg=/Brepro"]


def main():
    os.chdir(ROOT)
    host = subprocess.check_output(["rustc", "-vV"], text=True)
    if "host: x86_64-pc-windows-msvc" not in host.splitlines():
        raise SystemExit("Expected an x86_64-pc-windows-msvc host toolchain")
    # Unit separators keep paths with spaces intact. Do not inherit local build flags.
    env = os.environ.copy()
    env.pop("RUSTFLAGS", None)
    env.pop("CARGO_BUILD_TARGET", None)
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(release_flags())
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "shader-verifier",
                    "--target-dir", "target"], env=env, check=True)


if __name__ == "__main__":
    main()
