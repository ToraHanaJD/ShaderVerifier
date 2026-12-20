# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.1.x` | Best-effort security and soundness fixes |

## Reporting a Vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

If the public repository has **Private Vulnerability Reporting** enabled, use **Security → Report a vulnerability**. Otherwise, use a private contact method listed on the [maintainer’s profile](https://github.com/ToraHanaJD). If no private route is listed, request a private contact channel without posting technical details.

When submitting a report, please include:
- Affected component and version or commit SHA.
- A **minimal, self-contained reproduction** (small synthetic shader, manifest, contract, or MCP request).
- Expected vs. actual behavior and security/soundness impact.

**Do not include** proprietary engine source code, full shader dumps, frame captures, credentials, or raw receipts/logs containing local absolute paths, usernames, hostnames, or hardware details.

> 中文提示：请勿通过公开 Issue 披露安全漏洞。请使用私有安全报告渠道，仅提供最小复现样例，切勿附带未授权引擎源码、完整转储、抓帧文件、凭据或含本机路径的原始回执。

## Scope and Trust Boundaries

Security-relevant reports include:
- **Path traversal, symlink/reparse escape, or arbitrary file read/write** in `sv_engines`, `sv_ir`, `tools/mcp/shader_verifier_mcp.py`, `scripts/package_release.py`, or `scripts/ci_hygiene.py`.
- **Command injection or argument smuggling** when parsing companion compile scripts (such as UE `CompileDXC.bat`), profile definitions, or MCP JSON-RPC arguments.
- **Verification soundness bugs** where `shader-verifier` emits `PROVEN` or `CONDITIONAL_PROVEN` despite a genuine violation within the modeled domain and contracts.
- **Unintended machine-information leaks** in CI templates or portable release packaging.

Explicit non-goals / operational boundaries (see also [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [tools/mcp/README.md](tools/mcp/README.md)):
- `shader-verifier` invokes host compilers (DXC, FXC), external validators (`dxil.dll`), SMT solvers, Java/TLC, and native GPU readback helpers as external processes; vulnerabilities inside those third-party binaries or GPU drivers are outside this project's codebase.
- The stdio MCP server is intended for trusted local workspaces and toolchains; processing untrusted third-party repositories should be isolated in a dedicated low-privilege sandbox or ephemeral runner.
- Self-hosted Windows hardware CI runners must never be connected from personal workstations to a public repository; keep hardware CI manual-only on isolated ephemeral runners.
