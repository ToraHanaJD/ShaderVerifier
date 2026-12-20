# shader-verifier 0.1.0

**简体中文** · [English](README.en.md)

`shader-verifier` 用形式化验证检查 GPU 着色器。它能找出会触发越界、数据竞争或除零的输入，也能检查修改前后的着色器输出是否一致。整个过程可以离线运行。

[ToraHanaJD](https://github.com/ToraHanaJD) 与 **OpenAI GPT** 和 **Google Gemini** 共同开发了首个版本。

## 从一个越界例子开始

下面两个例子只差一个下标。8 个线程分别写入长度为 8 的数组 `tile`，线程编号 `i` 从 0 到 7。

| 示例 | 写入位置 | 验证结果 |
|---|---|---|
| [safe.wgsl](examples/wgsl/safe.wgsl#L6) | `tile[i]` | `PROVEN`，所有写入都在范围内 |
| [oob.wgsl](examples/wgsl/oob.wgsl#L6) | `tile[i + 1u]` | `VIOLATION`，线程 7 会写入不存在的 `tile[8]` |

安装 [Rust 工具链](https://rust-lang.org/tools/install/) 和 [Z3 求解器](https://github.com/Z3Prover/z3/releases)，然后在仓库根目录运行以下命令。这个例子无需启动游戏引擎，也无需 GPU。

```sh
cargo build --locked --release -p shader-verifier
./target/release/shader-verifier doctor
```

如果 `doctor` 找不到 Z3，请将环境变量 `SV_Z3_BIN` 设为 Z3 可执行文件的路径。详细步骤见[环境配置](docs/QUICKSTART.md)。

```sh
./target/release/shader-verifier verify-wgsl --wgsl examples/wgsl/safe.wgsl --receipt-out sv-results/safe.json
./target/release/shader-verifier verify-wgsl --wgsl examples/wgsl/oob.wgsl --receipt-out sv-results/oob.json
```

第一条验证命令应返回 0。第二条故意触发越界，预期返回 1。打开 `sv-results/oob.json`，在 `obligations` 中找到标为 `VIOLATION` 的记录。反例会告诉你，第 6 行里线程 7 访问了下标 8，而最大合法下标是 7。

## 怎么读验证结果

| 结果 | 含义 |
|---|---|
| `PROVEN` | 在已建模的范围内，所检查的性质成立。 |
| `CONDITIONAL_PROVEN` | 结论依赖宿主提供的条件。请核对实际绑定、缓冲区长度等假设。 |
| `VIOLATION` | 找到了违反规则的输入或执行路径。请结合反例复现。 |
| `UNKNOWN` / `TIMEOUT` | 证据不足或验证超时，安全性仍未确定。 |

证明范围取决于输入、契约和已支持的指令。驱动行为和实际画面仍需在目标设备上测试。

## 用在自己的项目里

支持 WGSL、SPIR-V、DXIL、DXBC、MSL 和 GLSL ES。可以直接检查文件，也可以导入 [Unreal Engine 5](engines/ue/README.md)、[Godot 4](engines/godot/README.md)、[Three.js](engines/threejs/README.md) 或 [Unity（实验性）](engines/unity/README.md) 的着色器转储。

- [快速上手](docs/QUICKSTART.md) · [命令行参考与进阶示例](docs/CLI_GUIDE.md)
- [宿主契约](docs/HOST_CONTRACT_INTEGRATION.md) · [变体覆盖](examples/variants/README.md) · [渲染协议](examples/protocols/README.md)
- [持续集成](docs/CI_INTEGRATION.md) · [MCP 服务](tools/mcp/README.md) · [架构与证明范围](docs/ARCHITECTURE.md)

项目源码采用 [MITNC-1.0](LICENSE) 许可，排除 Anthropic 等指定主体。第三方组件遵循[各自的许可](licenses/README.md)。
