# Pipeline checks

These sample profiles describe hypothetical device limits. Replace them with measured device capabilities and the application's independent creation policy before relying on the result.

Run `python -B examples/pipeline/check.py --solver z3` after building the release CLI. The same controls accept `bitwuzla` and `cvc5`. Each run writes receipts, SARIF, Markdown and replayable queries under `target/pipeline`.

```text
shader-verifier verify-pipeline --capabilities examples/pipeline/threejs_webgpu.capabilities.json --pipeline-state examples/pipeline/pipeline_state.json --wgsl examples/wgsl/fragment.wgsl --entry shade --receipt-out target/pipeline/receipt.json --export-smt-dir target/pipeline/queries
```

The matching example is conditional because the host has not attested to its draw state. Set `host_verified` only after checking the host's actual attachments, coordinate ranges and empty-draw guard. A contradictory interval fails the SAT gate and sets `inputs.vacuity_sat` to false. Omitted coordinates and unknown formats leave the affected checks undecided.

The capability pass checks supplied limits, reflected features and named image usages. Use the same format spelling throughout a profile and its whitelist. Case is normalized. Each supplied whitelist category is compared in both directions, including entries the shader never uses. Missing entries in open feature and format sets yield `UNKNOWN`. Closing a set treats missing entries as unsupported.

Shader input is optional. Without a shader, checks cover only the supplied device policy and draw state. With a shader, the output check compares the static interface at each bound slot and rejects unbound color outputs. It does not establish per-path initialization or prove shader arithmetic. Use the same contract flags with a shader verification command to include its other passes.

The MCP tool `verify_pipeline` returns its receipt inline and only retains reports explicitly requested via `sarif_out` and `md_out`.
