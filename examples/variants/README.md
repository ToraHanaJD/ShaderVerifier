# Shader variant reachability

The forward PBR lighting space in [space.json](space.json) has 48 Cartesian combinations across 5 axes (`shading_model`, `shadow_mode`, `skinning`, `fog`, `output_space`). Unlit materials exclude 16 shadow-sampling combinations, and the skinned cascaded-shadow budget rule excludes 1 linear-output combination, leaving 31 reachable variants.

| Manifest | Contents |
|---|---|
| [Complete](complete.json) | All 31 reachable assignments, no dead entries |
| [Incomplete](incomplete.json) | 28 entries, missing 3 lit skinned exponential-fog sRGB variants |
| [Dead](dead.json) | All 31 reachable entries plus 1 unreachable `unlit` + `cascade` entry |

Engine adapter fixtures live in [ue](ue/), [threejs](threejs/) and [godot](godot/).

## Run the examples on Windows

[Set up Z3](../../docs/QUICKSTART.md) and the Windows x64 MSVC Rust toolchain. Open PowerShell in the repository root and run `cargo build --locked --release -p shader-verifier`.

The Python 3.11+ script locates the executable automatically. All 14 checks should pass, including the cases designed to trigger violations.

```powershell
python -B examples/variants/check.py
```

To check the Three.js dump directly, run the command below. Expect `CONDITIONAL_PROVEN` with exit code 0.

```powershell
$sv = (Resolve-Path ./target/release/shader-verifier.exe).Path
& $sv verify-variants --space examples/variants/threejs/space.json --engine threejs --dump-dir examples/variants/threejs --receipt-out target/variants/discovery.json
```

In the same session, check the incomplete manifest. Expect `VIOLATION` and exit code 1. Open `target/variants/result.md` to see the three missing variants.

```powershell
& $sv verify-variants --space examples/variants/space.json --manifest examples/variants/incomplete.json `
    --receipt-out target/variants/result.json --md-out target/variants/result.md `
    --sarif-out target/variants/result.sarif --export-smt-dir target/variants/queries --deterministic
```
