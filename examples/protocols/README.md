# Rendering protocol checks

Run the suite from the repository root after building the CLI.

```sh
cargo build --locked --release -p shader-verifier
python -B examples/protocols/check.py --require-tlc
```

The suite writes receipts, Markdown, SARIF and SMT-LIB queries under `target/protocols`. Use `--out-dir` for a separate run. The optional `--sarif-schema` argument takes a local copy of the OASIS SARIF 2.1.0 schema and requires Python's `jsonschema` package.

The suite checks five general templates and five [UE5 client protocols](../../docs/UE_PROTOCOLS.md). It compares each default and an override with the independent Java TLC state graph. The UE mesh model uses bounded sequences, so the suite requires its unsupported induction request to fail. The UE render resource model also checks ownership in C3 mode.

## Running one model

```sh
shader-verifier list-protocol-templates --json
shader-verifier protocol --template async_queue_timeline_semaphore --const MaxTimeline=4 --mode liveness --receipt-out target/timeline.json
shader-verifier protocol --template render_graph_aliasing_barrier --const MaxEpoch=3 --mode explicit --receipt-out target/alias.json
shader-verifier protocol --template parallel_encoding_retirement --const RetireDelay=2 --mode liveness --receipt-out target/live.json
shader-verifier protocol --template session_resource_conservation --const MaxPendingRetirements=3 --mode induction --receipt-out target/session.json --export-smt-dir target/session-smt
shader-verifier protocol --model protocols/controls/CrossThreadSharedState_UnsyncRace.json --mode bmc --bmc-depth 10 --receipt-out target/race.json --sarif-out target/race.sarif --md-out target/race.md
```

The final command is a negative control and should exit 1. The list and safety checks use embedded JSON. Liveness additionally requires Java and `tla2tools.jar`, discoverable through `SV_JAVA_BIN` and `SV_TLA_JAR`, and the matching files under `protocols/tla`. Automatic discovery binds overrides in an isolated copy of the configuration. Its effective contents determine the receipt's configuration hash. When supplying `--tla-spec` and `--tla-cfg` together, set the same constants in that configuration yourself. An unavailable TLC yields `TLC_UNAVAILABLE`. Use `--require-tlc` to make this fail the suite.

## Default finite models

| Template | Parameters | Distinct states | Labelled edges | Weakly fair progress |
|---|---|---:|---:|---|
| `async_queue_timeline_semaphore` | MaxTimeline=3, MaxInFlight=2 | 35 | 55 | Graphics completes every submitted timeline value in order. |
| `cross_thread_shared_state` | NumWorkers=2 | 20 | 40 | Each active writer or reader eventually releases its lock. |
| `parallel_encoding_retirement` | NumObjects=2, RetireDelay=3, MaxFrame=5 | 3,050 | 9,247 | Each retiring object is eventually freed. |
| `render_graph_aliasing_barrier` | NumSlots=2, MaxEpoch=2 | 225 | 420 | Each allocated slot returns to free after the aliased read. |
| `session_resource_conservation` | MaxPendingRetirements=2 | 19 | 45 | Closing and lost sessions eventually reach closed. |
| `ue_mesh_draw_commands` | InstanceLimit=3, DrawCount=5 | 630 | 1,590 | Submitted references retire after the last visible instance. |
| `ue_pso_precache` | MaxMaterials=4 | 35 | 59 | After the last change, the proxy sees both current PSOs. |
| `ue_rdg_texture_extraction` | MaxGraphs=5 | 23 | 26 | Queued extractions pass through registration and consumption. |
| `ue_render_resource_fence` | NumResources=3, MaxFences=3 | 1,726 | 4,281 | All owners finish teardown after fence observation. |
| `ue_texture_readback` | NumReadbacks=2, Height=3 | 169 | 364 | Each copy reaches unlock and returns to idle. |

The timeline model counts submissions until graphics completes them. Graphics can register a wait before the compute signal arrives. Consumption requires the signal. With `MaxTimeline=4`, BFS and TLC check 49 states and 79 labelled edges.

Each render graph slot has a writer and an aliased reader. Completing a write makes the slot dirty. A layout transition and an aliasing barrier must both precede the read. Releasing the slot clears the barrier for the next epoch. With `MaxEpoch=3`, BFS and TLC check 484 states and 924 labelled edges.

Both safety conjunctions are 1-inductive with symbolic constants. The liveness checks use finite bounds and weak fairness for progress after submission or allocation. The suite checks these single-action controls in both explicit and BMC modes.

| Control | Violated clause |
|---|---|
| `AsyncQueueTimeline_EarlyConsume` | `NoEarlyGraphicsConsume` |
| `AsyncQueueTimeline_CircularWait` | `NoCircularOrUnsubmittedWait` |
| `RenderGraphAliasing_MissingBarrier` | `AliasingBarrierBeforeReuse` |
| `RenderGraphAliasing_PrematureSlotReuse` | `NoConcurrentAliasedUse` |

A retirement can start during submission or encoding. Its deadline must fit in the remaining frame horizon. Reclamation requires the GPU to complete that frame and all queued or active reads to finish. The template rejects `RetireDelay > MaxFrame` because it disables retirement. At the horizon, a terminal state is permitted. Use `--check-deadlock` only when a terminal state should count as a failure.

Each explicit exploration runs without symmetry for comparison with TLC. The checker compares initial states, state values, labelled transitions including self-loops, multiplicities, generated and distinct counts, and graph depth. The suite repeats these checks with one changed parameter per template. BMC checks all prefixes through depth 10. Each reachable violation control must return the same safety clause in explicit and BMC modes with a validated trace from Init.

Induction proves the retirement and session invariants over representable parameter values. Session accounting includes the intermediate allocation stages. The descriptor pool capacity bound requires `MaxPendingRetirements + 1` to fit in an unsigned 64-bit integer.

For shared state, `ReaderCountMatchesMap` equates the scalar counter with the number of workers reading. Induction proves both safety clauses and this invariant for every positive 64-bit worker count. Explicit exploration and BMC enumerate the domain exactly. Induction bounds the count using distinct in-domain witnesses and uses exact updates only for unchanged predicates or a single changed map position. A failed induction produces a counterexample to induction, while the separate race mutation demonstrates a reachable violation.

## Independent replay

The CLI validates each portable query before export. The Rust integration test also checks the query hashes against the receipts, replays each file with Z3, Bitwuzla and cvc5, and compares the answers with the original status. The replay script requires a Z3 executable and Python bindings for Bitwuzla and cvc5.

For exported single-query `QF_BV` files, the cvc5 replay uses eager bit-blasting with incremental mode disabled. Other logics and incremental scripts keep their default settings. The three solvers read the original assertions. A timeout, an unknown result or a disagreement fails replay.

```sh
python -B scripts/replay_smt_queries.py target/protocols target/protocol-replay.json --timeout-ms 90000
```
