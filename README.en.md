# shader-verifier 0.1.0

[简体中文](README.md) · **English**

`shader-verifier` uses formal verification to check GPU shaders offline. It can find inputs that trigger out-of-bounds accesses, data races, or division by zero. It can also check whether an edit changes the shader’s output.

[ToraHanaJD](https://github.com/ToraHanaJD), **OpenAI GPT**, and **Google Gemini** developed the first release together.

## Start with an off-by-one error

These two shaders differ by one array index. Eight threads write to an eight-element array called `tile`. The thread index `i` ranges from 0 to 7.

| Example | Write target | Result |
|---|---|---|
| [safe.wgsl](examples/wgsl/safe.wgsl#L6) | `tile[i]` | `PROVEN` · Every write stays in bounds. |
| [oob.wgsl](examples/wgsl/oob.wgsl#L6) | `tile[i + 1u]` | `VIOLATION` · Thread 7 writes past the end at `tile[8]`. |

Install the [Rust toolchain](https://rust-lang.org/tools/install/) and [Z3 solver](https://github.com/Z3Prover/z3/releases), then run these commands from the repository root. This example works without a game engine or GPU.

```sh
cargo build --locked --release -p shader-verifier
./target/release/shader-verifier doctor
```

If `doctor` cannot find Z3, set the `SV_Z3_BIN` environment variable to the path of the Z3 executable. See the [setup instructions](docs/QUICKSTART.md) for details.

```sh
./target/release/shader-verifier verify-wgsl --wgsl examples/wgsl/safe.wgsl --receipt-out sv-results/safe.json
./target/release/shader-verifier verify-wgsl --wgsl examples/wgsl/oob.wgsl --receipt-out sv-results/oob.json
```

The first check exits with code 0. The second deliberately triggers an out-of-bounds write and exits with code 1. Open `sv-results/oob.json` and find the `VIOLATION` entry under `obligations`. Its counterexample shows that on line 6, thread 7 accessed index 8 when the highest valid index was 7.

## Read the results

| Result | Meaning |
|---|---|
| `PROVEN` | The checked property holds within the model. |
| `CONDITIONAL_PROVEN` | The proof relies on host assumptions. Check the actual bindings, buffer lengths, and other assumptions. |
| `VIOLATION` | The verifier found an input or execution path that breaks a rule. Use the counterexample to reproduce it. |
| `UNKNOWN` / `TIMEOUT` | The verifier lacked evidence or ran out of time. Safety is still undetermined. |

Each proof covers the supplied inputs, contracts, and modeled instructions. Test driver behavior and visual results on the target hardware.

## Use your own shaders

The verifier supports WGSL, SPIR-V, DXIL, DXBC, MSL, and GLSL ES. Check individual files or import shader dumps from [Unreal Engine 5](engines/ue/README.md), [Godot 4](engines/godot/README.md), [Three.js](engines/threejs/README.md), or [Unity (experimental)](engines/unity/README.md).

Most detailed guides are in Chinese. The variant and protocol examples are in English.

- [Quick start](docs/QUICKSTART.md) · [CLI reference and advanced examples](docs/CLI_GUIDE.md)
- [Host contracts](docs/HOST_CONTRACT_INTEGRATION.md) · [Variant coverage](examples/variants/README.md) · [Rendering protocols](examples/protocols/README.md)
- [Continuous integration](docs/CI_INTEGRATION.md) · [MCP server](tools/mcp/README.md) · [Architecture and proof scope](docs/ARCHITECTURE.md)

This source-available project uses [MITNC-1.0](LICENSE), which excludes Anthropic and certain related parties. [Third-party components](licenses/README.md) retain their own licenses.
