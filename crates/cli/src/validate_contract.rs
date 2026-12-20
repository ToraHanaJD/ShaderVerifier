//! Interface consistency checks for a merged host domain and an optional DXIL artifact.
use super::*;
use serde_json::{json, Value};
use sv_dxil_frontend::validate_with_toolchain;

#[derive(Debug, Args)]
pub(super) struct Validate {
    /// Repeat for additional domain_contract.v1 layers.
    #[arg(long, required = true)]
    contract: Vec<PathBuf>,
    #[arg(long)]
    dxil: Option<PathBuf>,
    #[arg(long, requires = "dxil")]
    export: Option<String>,
    #[command(flatten)]
    options: SolverOptions,
    /// Also write the canonical stdout report to this file.
    #[arg(long)]
    out: Option<PathBuf>,
}

impl Validate {
    fn check_paths(&self) -> Result<(), String> {
        let Some(out) = &self.out else { return Ok(()) };
        let opts = &self.options;
        let profile = opts
            .profile
            .clone()
            .or_else(|| std::env::var("SV_PROFILE").ok())
            .as_deref()
            .and_then(resolve_profile_path);
        let inputs: Vec<_> = self
            .contract
            .iter()
            .chain(&self.dxil)
            .chain(&profile)
            .chain(&opts.z3_bin)
            .chain(&opts.bitwuzla_bin)
            .chain(&opts.cvc5_bin)
            .chain(&opts.python_bin)
            .map(|p| batch_path_key(p))
            .collect();
        check_output_path(out, &inputs)
    }

    pub(super) fn run(self) -> i32 {
        let mut report = json!({
            "schema_version":"contract_validation.v1", "valid":false,
            "resolved_bindings":[], "unresolved_slots":[], "ambiguous_slots":[],
            "missing_sections":[], "vacuity_checked":false, "vacuity_sat":null,
        });
        let paths = self.check_paths();
        let writable = paths.is_ok();
        let code = match paths.and_then(|()| self.validate(&mut report)) {
            Ok(()) if report["missing_sections"] == json!([]) => 0,
            Ok(()) => 2,
            Err(reason) => {
                report["error"] = json!(reason);
                3
            }
        };
        report["valid"] = json!(code == 0);
        let rendered = match to_canonical_json_string(&report) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{e}");
                return 3;
            }
        };
        if let Some(path) = self.out.filter(|_| writable) {
            let write = || -> std::io::Result<()> {
                if let Some(dir) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    std::fs::create_dir_all(dir)?;
                }
                std::fs::write(&path, &rendered)
            };
            if let Err(e) = write() {
                report["valid"] = json!(false);
                report["error"] = json!(format!("cannot write validation report: {e}"));
                println!("{report:#}");
                return 3;
            }
        }
        print!("{rendered}");
        code
    }

    fn validate(&self, report: &mut Value) -> Result<(), String> {
        let layers = self
            .contract
            .iter()
            .map(|path| {
                let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
                // Decode the original stream so duplicate fields remain visible.
                serde_json::from_slice::<DomainContract>(&bytes).map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let dc = merge_domain_contracts(&layers).map_err(|e| e.to_string())?;
        dc.flattened_witness().map_err(|e| e.to_string())?;
        let loaded = self.options.resolve_profile()?;
        let profile = loaded.as_ref().map(|(p, _)| p);
        let unit = self
            .dxil
            .as_deref()
            .and_then(Path::file_stem)
            .and_then(|n| n.to_str())
            .unwrap_or(&dc.contract_set_id);
        let dispatcher = SolverDispatcher::discover(self.options.config(profile));
        if !dc.symbols.is_empty() || !dc.contracts.is_empty() {
            report["vacuity_checked"] = json!(true);
            let input = pass4_equiv::structural_vacuity(unit, "contract", Some(&dc))
                .map_err(|e| e.to_string())?;
            let witness = dc
                .evaluate_canonical_witness(unit)
                .map_err(|e| e.to_string())?;
            let result = dispatcher
                .solve(&input.premise_sat_query)
                .map_err(|e| e.to_string())?;
            report["vacuity_sat"] = match result.status {
                SolverStatus::Sat => json!(witness),
                SolverStatus::Unsat => json!(false),
                _ => Value::Null,
            };
            if !witness || result.status != SolverStatus::Sat {
                return Err(format!(
                    "contract witness or joint satisfiability failed ({:?})",
                    result.status
                ));
            }
        }
        let Some(path) = &self.dxil else {
            return Ok(());
        };
        let module = DxilModule::from_file(path).map_err(|e| e.to_string())?;
        let tools = ResolvedToolchain::resolve(
            profile,
            &ToolOverrides {
                python_bin: self.options.python_bin.clone(),
                ..Default::default()
            },
        );
        let receipt = validate_with_toolchain(
            path,
            module.container.is_retail_signed,
            &tools,
            profile.and_then(|p| p.solver_budgets.dxil_validator_timeout_ms),
        )
        .map_err(|e| e.to_string())?;
        report["dxil_validator_status"] = json!(receipt.validator_status);
        report["validated_input_sha256"] = json!(receipt.validated_input_sha256);
        if receipt.validator_status != "valid"
            || receipt.validated_input_sha256.as_ref() != Some(&module.container.container_sha256)
        {
            return Err("external validation did not confirm this DXIL artifact".into());
        }
        let requirements = module.host_requirements(Some(&dc));
        report["missing_sections"] = requirements["missing_sections"].clone();
        check_bindings(&module, &dc, report)?;
        for (name, heap) in [
            ("resource_heap", &dc.resource_heap),
            ("sampler_heap", &dc.sampler_heap),
        ] {
            let direct = requirements["heap_sites"]
                .as_array()
                .is_some_and(|sites| sites.iter().any(|s| s["heap"] == name));
            if heap.as_ref().is_some_and(|h| {
                !h.synchronized || h.async_replacement || (direct && !h.direct_indexing_enabled)
            }) {
                return Err(format!("incompatible {name} snapshot or indexing mode"));
            }
        }
        let selected = self
            .export
            .as_deref()
            .map(|name| {
                module
                    .ray_export(name)
                    .ok_or_else(|| format!("unresolved or ambiguous DXR export {name}"))
            })
            .transpose()?;
        if module.shader_stage == ShaderStage::Lib {
            let Some(rt) = &dc.raytracing else {
                return Ok(());
            };
            let standalone = selected.map_or_else(
                || requirements["standalone_eligible"] == true,
                |e| DxilModule::standalone_eligible(e, module.export_call_profile(e)),
            );
            if standalone && (rt.acceleration_structure.is_none() || rt.shader_table.is_none()) {
                if let Some(missing) = report["missing_sections"].as_array_mut() {
                    missing.retain(|key| {
                        key != "raytracing.acceleration_structure"
                            && key != "raytracing.shader_table"
                    });
                }
            }
            if report["missing_sections"] == json!([]) {
                frontier::select_ray_entry(&module, None, self.export.as_deref(), rt)?;
            }
            let checks = frontier::run_frontier_pass1(
                &module,
                self.export.as_deref(),
                Some(&dc),
                unit,
                &dispatcher,
                &[receipt],
                profile,
            )
            .map_err(|e| e.to_string())?;
            if checks
                .iter()
                .any(|c| !matches!(c.verdict(), Verdict::Proven | Verdict::ConditionalProven))
            {
                return Err("raytracing contract is inconsistent with the library ABI".into());
            }
        }
        Ok(())
    }
}

fn check_bindings(
    module: &DxilModule,
    dc: &DomainContract,
    report: &mut Value,
) -> Result<(), String> {
    let Some(heap) = &dc.resource_heap else {
        return Ok(());
    };
    let bindings = module.static_bindings(heap);
    let mut unresolved = bindings.unresolved.clone();
    let mut resolved = vec![];
    for slot in heap.slots.iter().filter(|s| s.is_static()) {
        let Some(id) = bindings.resource_id(slot.slot) else {
            continue;
        };
        let resource = module
            .resources
            .iter()
            .find(|r| r.static_resource_id() == id);
        let Some(r) = resource.filter(|r| {
            let writable = r.resource_class == "UAV";
            r.range_size == 1
                && slot.base_offset_bytes.is_multiple_of(4)
                && match r.resource_kind() {
                    11 => slot.matches_static_buffer(writable, None),
                    12 => r
                        .structured_stride
                        .is_some_and(|stride| slot.matches_static_buffer(writable, Some(stride))),
                    _ => false,
                }
        }) else {
            unresolved.insert(slot.slot);
            continue;
        };
        resolved.push(json!({"slot":slot.slot, "static_resource_id":id,
            "resource_name":(!r.name.is_empty()).then_some(&r.name),
            "length_mode":if slot.byte_length_symbol.is_some() {"symbolic"} else {"concrete"},
            "symbol_name":slot.byte_length_symbol, "byte_length":slot.byte_length}));
    }
    report["resolved_bindings"] = json!(resolved);
    report["unresolved_slots"] = json!(unresolved);
    report["ambiguous_slots"] = json!(bindings.ambiguous);
    if !unresolved.is_empty() || !bindings.ambiguous.is_empty() {
        return Err("unresolved, incompatible or ambiguous static buffer bindings".into());
    }
    Ok(())
}
