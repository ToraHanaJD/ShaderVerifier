# Contributing to shader-verifier

Thank you for your interest in contributing to `shader-verifier`.

## Licensing

The project uses [MIT + NO CLAUDE (MITNC-1.0)](LICENSE). By submitting a contribution, you agree to license it under those terms. Read the exclusions in Section 2 before contributing.

[Third-party components](licenses/README.md) keep their own licenses and notices.

## Provenance and Content Hygiene (Important / 重要提示)

Before opening an issue or pull request, please follow these rules strictly:

- **Submit only code and fixtures you have the right to license under MITNC-1.0.**
- **Do not upload proprietary or third-party licensed materials**, including Unreal Engine or other commercial engine source files (`.usf`, `.ush`, `.h`, `.cpp`), full shader debug dumps, RenderDoc/PIX frame captures, or proprietary shaders.
- **Do not upload raw machine-specific artifacts**, including raw `doctor --json` outputs, `summary.json`, per-job `receipt.json`, `sourcemap.json`, or compiled binaries containing local drive paths, usernames, hostnames, or hardware details.
- **Use minimal, self-contained reproductions** (for example, a small synthetic WGSL, HLSL, GLSL, SPIR-V, or protocol JSON case) when reporting bugs or adding regression tests.

> 中文提示：提交 Issue 或 PR 时请仅提供最小可复现样例，切勿上传受许可限制的引擎源码、完整着色器转储、RenderDoc/PIX 抓帧文件或包含本机绝对路径与硬件信息的原始回执。

## Engineering & Soundness Standards

`shader-verifier` is a Fail-Closed verification tool. Pull requests must preserve:

1. **Fail-Closed soundness**: Never upgrade `UNKNOWN`, `TIMEOUT`, or unmodeled semantics to `PROVEN` or `CONDITIONAL_PROVEN`. Any `CONDITIONAL_PROVEN` result must record explicit host assumptions and pass vacuity checking.
2. **Rust safety policy**: Every workspace crate root begins with `#![forbid(unsafe_code)]`; production Rust files forbid `unsafe`, `.unwrap()`, `.expect()`, `panic!`, and `unreachable!`; dependencies forbid `*-sys` crates and `tokio`.
3. **Strict formatting and lints**: Never weaken `cargo clippy --workspace --all-targets -- -D warnings` or add broad `#[allow(...)]` suppressions to bypass lint errors.
4. **Test strength**: Keep existing unit, integration, protocol, and control-suite checks passing without reducing assertions or coverage.

## Local Verification Checklist

Run the applicable checks from the repository root before submitting a PR:

```sh
cargo fetch --locked
python3 -B scripts/check_rust_policy.py
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

Run portable tests (Linux / Windows):

```sh
cargo test -p sv_ir -p sv_smt -p sv_wgsl_frontend -p sv_spirv_frontend -p sv_msl_frontend -p sv_gles_frontend -p sv_protocol
cargo test -p shader-verifier --test repro_readback_bridge
python3 -B -m unittest discover -s engines/ue/tools -v
python3 -B -m unittest discover -s engines/godot/tools -v
python3 -B -m unittest discover -s scripts -v
node --test engines/threejs/tools/test_threejs_capture.mjs
```

On Windows with the full toolchain (DXC, external `dxil.dll`, Z3/Bitwuzla/cvc5, Java/TLC, and hardware readback support), also run:

```powershell
cargo test --workspace
python -B -m unittest discover -s tools/mcp -v
python -B -m unittest discover -s tools -p "test_*.py" -v
```

If you modify `.github/workflows/shader-verify.yml` or `examples/ci/gitlab-ci.yml`, keep both templates aligned with `scripts/check_ci_templates.py` and verify with PyYAML:

```sh
python3 -B scripts/check_ci_templates.py
```

## Security Issues

Report security and verification soundness issues privately as described in [SECURITY.md](SECURITY.md).
