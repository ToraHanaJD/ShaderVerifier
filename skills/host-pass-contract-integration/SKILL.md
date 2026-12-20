---
name: host-pass-contract-integration
description: Guide for integrating host GPU buffer extents, Bindless descriptor heaps, and DXR standalone/full raytracing contracts (`domain_contract.v1`) with `shader-verifier` across Tier 1 (offline symbolic/reflection-name contracts), Tier 2 (RenderDoc/PIX frame capture extraction), and Tier 3 (CI-only read-only engine RDG/RHI pass metadata exporters).
---

# Host pass contract integration

## When to use

Use this workflow when a receipt reports `UNKNOWN` for missing static SRV/UAV extents in `ms_6_6`, UAV stores or atomics in `cs_6_6` / `ps_6_6`, Bindless heap snapshots, or a `lib_6_6` DXR dispatch. Read the failing obligation's `detail` first. Unsupported instructions, missing validation and solver timeouts need separate investigation. A successful ABI check alone leaves access safety open.

## Choose the source of host facts

1. **Tier 1 — Offline symbolic and reflection-name contracts.** If the host already guarantees a layout and a lower bound, author `domain_contract.v1` using the [complete examples](../../docs/HOST_CONTRACT_INTEGRATION.md). Record where the guarantee comes from and the passes to which it applies.
2. **Tier 2 — RenderDoc/PIX capture without engine changes.** If the evidence is a particular frame, select one event, stage and matching DXIL artifact. Export normalized JSON. A concrete extent describes that snapshot. Use `--symbolic-lengths` only for an explicit lower-bound assumption. Keep the original snapshot for review.
3. **Tier 3 — CI-only read-only RDG/RHI exporter.** If repeated runs need fresh views, heap generations or DXR tables, collect the final bindings alongside each compiled shader. Use this route if replay lacks required data. Keep missing evidence visible until the host supplies it.

## Run from the repository root

These PowerShell commands assume the matching module is `pass.dxil`. Build the CLI with `cargo build --locked --release -p shader-verifier` first.

```powershell
$sv = (Resolve-Path ./target/release/shader-verifier.exe).Path
& $sv doctor --json
& $sv contract-template --dxil pass.dxil --out requirements.json
```

Check `artifact_sha256`, `stage`, `required_sections`, `heap_sites` and the actual slots in `template`. `static_resources` includes resources whose extents may be optional. The `host_requirements.v1` inventory and its null placeholders cannot supply allocation facts.

For Tier 1 save the completed domain as `domain.json`. For Tier 2 choose one capture source. Run the first command in a Python environment with RenderDoc replay support. A normalized PIX export can go directly to the converter.

```powershell
python -B tools/renderdoc_export_pass.py --rdc frame.rdc --event 42 --stage ms --out pass.json
python -B tools/capture_to_contract.py --input pass.json --format renderdoc --requirements requirements.json --out domain.json
```

```powershell
python -B tools/capture_to_contract.py --input pix.json --format pix --requirements requirements.json --symbolic-lengths --out domain.json
```

For Tier 3 convert the normalized capture in the same way, or validate a directly emitted domain. Stop on conversion failure. Never reuse an older output after a failed command.

```powershell
& $sv validate-contract --contract domain.json --dxil pass.dxil --out validation.json
if ($LASTEXITCODE -ne 0) { throw 'Inspect validation.json' }
& $sv verify-dxil --dxil pass.dxil --contracts domain.json --receipt-out receipt.json
```

For DXR use the same selected export in both commands. For UE batch verification restrict the dump to entries with this exact pass contract and compare the final DXIL hashes.

```powershell
& $sv validate-contract --contract miss.json --dxil rays.dxil --export ReadMiss
if ($LASTEXITCODE -ne 0) { throw 'Check export and DXR ABI' }
& $sv verify-dxil --dxil rays.dxil --export ReadMiss --contracts miss.json --receipt-out miss-receipt.json
& $sv verify-ue-dump --dump-dir ./dump/pass --dxc-only --contract domain.json --out-dir ./results/pass --summary-out ./results/pass.json
```

## Check each field against the pass

- Set `schema_version` to `domain_contract.v1` and supply a non-empty `contract_set_id`. For static buffers use `resource_heap` with `direct_indexing_enabled=false` when the shader has no direct resource heap access. Give each binding one unique `slot` in `[0, valid_length)`. Match the class, space and register in `bindings` and `static_resources`. Supply a unique reflected `resource_name` or the exact `static_resource_id`. When both exist they must agree. A register or slot alone cannot determine the DXIL local ID.
- Use `initialized=true`, `view_kind=SRV` with `writable=false` or `UAV` with `writable=true`, `format=raw` with `element_stride` 1 or 4, or `format=structured` with the reflected stride. Preserve a common `allocation_id` for aliased storage. `base_offset_bytes` is four-byte aligned. Supply exactly one exclusive allocation end, either `byte_length` greater than the base or `byte_length_symbol`. Check `base + relative_offset + access_width <= end`. Only assert `disjoint_static_srv_uav` with independent host evidence.
- For a symbolic end declare an unbound `u32` in `symbols`, give a lower bound in `contracts` and put a satisfying byte count in `vacuity_guard.canonical_witness`. Generated symbols use the captured limit and require it to fit in 32 bits. Keep vacuity checks enabled. Never fabricate sizes or mark a sampled value as a verified invariant.
- For each directly indexed `resource_heap` or `sampler_heap` provide the captured `generation`, `valid_length`, `direct_indexing_enabled=true`, `synchronized=true`, `async_replacement=false` and `slots`. Preserve actual indices, holes, initialization and allocation identity. Check literal slots and consider the full reachable range of dynamic indices. Samplers use `view_kind=Sampler`, `writable=false` and zero or absent `byte_length`. Never assign them an extent symbol.
- For `raytracing` provide `max_payload_bytes`, `max_attribute_bytes`, `max_recursion_depth`, three positive `dispatch_dimensions` and `uavs` with `space`, `register` and `byte_length`. Inspect `export_analysis`. A single eligible Miss, Callable, AnyHit or ClosestHit without reachable TraceRay or CallShader can use standalone mode. The converter follows module-level `standalone_eligible`. For false, supply `acceleration_structure` and `shader_table` including `raygen`, `miss_records`, `hit_groups` and `callable_records`. Match record names, strides and local roots to the actual dispatch. See the [full DXR domain](../../examples/frontier/raytracing/domain.json).

## Implement Tier 3

In UE 5.x place a project-specific CI build guard around a read-only observer at `FRDGBuilder` execution. Examine the `FRDGPass` after transient allocation and the RHI bindings at command recording. Copy plain values before resources can be reused. Pair the snapshot with pass ID, permutation, stage, shader hash and event in a separate manifest. Do not retain RDG pointers, force new barriers or read back GPU contents. Compile the hook out of shipping builds.

In a custom C++ engine, observe finalized root bindings, descriptors, allocator identities and dispatch state at draw or dispatch submission. Queue an immutable copy for serialization as `renderdoc_pass_capture.v1` or `domain_contract.v1` next to the shader dump. Drop incomplete snapshots with an explicit diagnostic. Use [the CI checklist and C++ sketches](../../docs/HOST_CONTRACT_INTEGRATION.md) for both paths.

## Interpret reports

Conversion returns 0 or 3. For `validate-contract`, 0 means inputs agree, 2 indicates missing sections, and 3 indicates invalid input, conflicting bindings, failed validation or a failed witness. Inspect `resolved_bindings`, `missing_sections` and, for symbolic domains, `vacuity_sat`. For verification, 0 requires reading `PROVEN` or `CONDITIONAL_PROVEN` and its assumptions, 1 reports a violation, 2 is inconclusive and 3 is an input or execution error. Keep receipts and counterexamples. Report incomplete checks as incomplete.
