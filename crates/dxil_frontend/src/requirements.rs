//! Reflection-only host requirements. Never deserialize the envelope as a domain.
use crate::{DxilFunction, DxilModule, DxilOp, LlvmConst, LlvmType, LlvmValue};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::{DescriptorHeap, DomainContract, RayExport, RayStage, ShaderStage, StaticBindings};

// Only visit types reached by a defined function. Its local value table also
// contains the whole module's declarations and metadata constants.
fn operand_types(f: &DxilFunction, op: &DxilOp, roots: &mut Vec<usize>) {
    use DxilOp::*;
    let mut add = |id: &usize| {
        if let Some(v) = f.local_values.get(*id) {
            roots.push(v.ty());
        }
    };
    match op {
        BinOp { lhs, rhs, .. } | Cmp { lhs, rhs, .. } => {
            add(lhs);
            add(rhs);
        }
        Cast { src, .. } => add(src),
        Select {
            cond,
            true_val,
            false_val,
        } => {
            add(cond);
            add(true_val);
            add(false_val);
        }
        ExtractVal { agg, .. } => add(agg),
        InsertVal { agg, val, .. } => {
            add(agg);
            add(val);
        }
        ExtractElt { vec, idx } => {
            add(vec);
            add(idx);
        }
        InsertElt { vec, val, idx } => {
            add(vec);
            add(val);
            add(idx);
        }
        ShuffleVec { v1, v2, mask } => {
            add(v1);
            add(v2);
            add(mask);
        }
        Phi { ty, .. } => roots.push(*ty),
        Alloca { elem_ty } => roots.push(*elem_ty),
        Load { ptr } => add(ptr),
        Store { ptr, val } | AtomicRmw { ptr, val, .. } => {
            add(ptr);
            add(val);
        }
        Gep { ptr, indices } => {
            add(ptr);
            indices.iter().for_each(add);
        }
        AtomicAccess { ptr, store, .. } => {
            add(ptr);
            if let Some(val) = store {
                add(val);
            }
        }
        CmpXchg {
            ptr, cmp, new_val, ..
        } => {
            add(ptr);
            add(cmp);
            add(new_val);
        }
        Call {
            callee_id, args, ..
        } => {
            add(callee_id);
            args.iter().for_each(add);
        }
        Ret { val: Some(v) } => add(v),
        CondBr { cond, .. } | Switch { cond, .. } => add(cond),
        Fence { .. } | Br { .. } | Ret { val: None } | Unreachable | Other { .. } => {}
    }
}

impl DxilModule {
    /// The second result records unresolved operations or flags. A partial
    /// inventory must not discharge a capability obligation.
    pub fn feature_inventory(&self) -> (BTreeSet<String>, bool) {
        let mut features = BTreeSet::new();
        let mut incomplete = false;
        let mut roots = Vec::new();
        for f in self.functions.values() {
            roots.push(f.ret_ty);
            roots.extend(&f.param_tys);
            for i in f.blocks.iter().flat_map(|b| &b.instructions) {
                if i.val_id.is_some() {
                    roots.push(i.result_ty);
                }
                operand_types(f, &i.op, &mut roots);
                match &i.op {
                    DxilOp::Call {
                        dx_op_id: Some(op),
                        args,
                        ..
                    } => match *op {
                        110..=123 | 135 | 136 | 165..=167 | 222 | 312 | 313 => {
                            features.insert("wave_ops");
                        }
                        141..=159 | 161 | 178..=215 | 258 | 262..=289 | 314..=321 => {
                            features.insert("raytracing");
                        }
                        218 => {
                            if let Some((sampler, non_uniform)) = f.heap_flags(&self.types, args) {
                                features.insert(if sampler {
                                    "bindless_sampler_heap"
                                } else {
                                    "bindless_resource_heap"
                                });
                                if non_uniform {
                                    features.insert("non_uniform_resource_index");
                                }
                            } else {
                                incomplete = true;
                            }
                        }
                        _ => {}
                    },
                    DxilOp::Other { .. } => incomplete = true,
                    DxilOp::Call {
                        dx_op_id: None,
                        callee_name,
                        ..
                    } if callee_name.starts_with("dx.op.") => incomplete = true,
                    _ => {}
                }
            }
        }
        let mut seen = BTreeSet::new();
        while let Some(ty) = roots.pop() {
            if !seen.insert(ty) {
                continue;
            }
            match self.types.get(ty) {
                Some(LlvmType::Half | LlvmType::Int(16)) => {
                    features.insert("native_16bit_types");
                }
                Some(LlvmType::Double) => {
                    features.insert("float64");
                }
                Some(LlvmType::Int(64)) => {
                    features.insert("int64");
                }
                Some(LlvmType::Struct { fields, .. }) => roots.extend(fields),
                Some(LlvmType::Function { params, ret, .. }) => {
                    roots.push(*ret);
                    roots.extend(params);
                }
                Some(
                    LlvmType::Pointer(elem, _)
                    | LlvmType::Array(_, elem)
                    | LlvmType::Vector(_, elem),
                ) => roots.push(*elem),
                None => incomplete = true,
                _ => {}
            }
        }
        if self.shader_stage == ShaderStage::Ms {
            features.insert("mesh_shader");
        }
        if self.shader_stage == ShaderStage::As {
            features.insert("amplification_shader");
        }
        if let Some(meta) = &self.frontier {
            if !meta.exports.is_empty() {
                features.insert("raytracing");
            }
            if !meta.work_graph_nodes.is_empty() {
                features.insert("work_graph");
            }
        }
        (features.into_iter().map(String::from).collect(), incomplete)
    }
}

impl DxilFunction {
    /// Decode a flat LLVM constant struct, including zeroinitializer. Check
    /// field types and sign-rotated bit patterns before narrowing.
    pub fn constant_record<const N: usize>(
        &self,
        types: &[LlvmType],
        id: usize,
        widths: [u32; N],
    ) -> Option<[u32; N]> {
        let LlvmValue::Constant { ty, val } = self.local_values.get(id)? else {
            return None;
        };
        let LlvmType::Struct { fields, .. } = types.get(*ty)? else {
            return None;
        };
        if fields.len() != N {
            return None;
        }
        let mut words = [0; N];
        for (i, (&field, w)) in fields.iter().zip(widths).enumerate() {
            if !(1..=32).contains(&w) || types.get(field) != Some(&LlvmType::Int(w)) {
                return None;
            }
            let raw = match val {
                LlvmConst::Null => 0,
                LlvmConst::Aggregate(ids) if ids.len() == N => {
                    let LlvmValue::Constant { ty, val } = self.local_values.get(*ids.get(i)?)?
                    else {
                        return None;
                    };
                    if *ty != field {
                        return None;
                    }
                    match val {
                        LlvmConst::Null => 0,
                        LlvmConst::Int(n) => *n,
                        _ => return None,
                    }
                }
                _ => return None,
            };
            if raw < -(1_i64 << (w - 1)) || raw >= 1_i64 << w {
                return None;
            }
            words[i] = (raw as u32) & (u32::MAX >> (32 - w));
        }
        Some(words)
    }
}

fn heap_example() -> Value {
    json!({"generation":null,"valid_length":null,"direct_indexing_enabled":null,
        "async_replacement":null,"synchronized":null,
        "slots":[{"slot":null,"initialized":null,"view_kind":null,"format":null,
            "element_stride":null,"base_offset_bytes":null,"byte_length":null,
            "writable":null,"allocation_id":null}]})
}
fn record_table(hit: bool) -> Value {
    let mut record = if hit {
        json!({"closest_hit":null,"any_hit":null,"intersection":null})
    } else {
        json!({"export":null})
    };
    record["local_root"] = json!([{"binding":{"class":null,"space":null,"register":null},"offset_bytes":null,"size_bytes":null}]);
    json!({"base_address":null,"stride_bytes":null,"byte_length":null,"records":[record]})
}
fn missing_paths(value: &Value, path: &str, paths: &mut Vec<String>) {
    match value {
        Value::Null => paths.push(path.to_owned()),
        Value::Object(fields) => {
            for (k, v) in fields {
                missing_paths(v, &format!("{path}.{k}"), paths);
            }
        }
        Value::Array(v) => {
            for x in v {
                missing_paths(x, &format!("{path}[]"), paths);
            }
        }
        _ => {}
    }
}
impl DxilModule {
    /// Visit intrinsics in each reachable definition once. The return value
    /// indicates whether every call target was resolved.
    pub fn visit_export_intrinsics(&self, export: &RayExport, mut visit: impl FnMut(u32)) -> bool {
        let mut pending = vec![&export.function];
        let mut visited = BTreeSet::new();
        let mut complete = true;
        while let Some(name) = pending.pop() {
            if !visited.insert(name) {
                continue;
            }
            let Some(f) = self.functions.get(name).filter(|f| !f.blocks.is_empty()) else {
                complete = false;
                continue;
            };
            for i in f.blocks.iter().flat_map(|b| &b.instructions) {
                if let DxilOp::Call {
                    callee_name,
                    callee_id,
                    dx_op_id,
                    ..
                } = &i.op
                {
                    match dx_op_id {
                        Some(op) => visit(*op),
                        None if callee_name.starts_with("llvm.lifetime.")
                            || callee_name.starts_with("llvm.dbg.")
                            || callee_name.starts_with("llvm.invariant.") => {}
                        None if self
                            .functions
                            .get(callee_name)
                            .is_some_and(|g| g.fn_val_id == *callee_id) =>
                        {
                            pending.push(callee_name);
                        }
                        None => complete = false,
                    }
                }
            }
        }
        complete
    }

    /// An unresolved target may issue either kind of DXR dispatch.
    pub fn export_call_profile(&self, export: &RayExport) -> (bool, bool) {
        let mut trace = false;
        let mut shader = false;
        let complete = self.visit_export_intrinsics(export, |op| {
            trace |= op == 157;
            shader |= op == 159;
        });
        (trace || !complete, shader || !complete)
    }

    pub fn standalone_eligible(export: &RayExport, calls: (bool, bool)) -> bool {
        matches!(
            export.stage,
            RayStage::ClosestHit | RayStage::AnyHit | RayStage::Miss | RayStage::Callable
        ) && calls == (false, false)
    }

    pub fn static_bindings(&self, heap: &DescriptorHeap) -> StaticBindings {
        StaticBindings::resolve(
            heap,
            self.resources.iter().map(|r| {
                (
                    r.static_resource_id(),
                    (!r.name.is_empty()).then_some(r.name.as_str()),
                )
            }),
        )
    }

    // Trace only handles of accesses that need host-provided extents.
    fn static_extents(&self, f: &DxilFunction, required: &mut BTreeSet<String>) {
        let mut defs = BTreeMap::new();
        let mut pending = Vec::new();
        for i in f.blocks.iter().flat_map(|b| &b.instructions) {
            if let Some(id) = i.val_id {
                defs.insert(id, &i.op);
            }
            if let DxilOp::Call {
                dx_op_id: Some(op),
                args,
                ..
            } = &i.op
            {
                if matches!(
                    (self.shader_stage, *op),
                    (ShaderStage::Ms | ShaderStage::As, 68 | 139)
                        | (ShaderStage::Cs | ShaderStage::Ps, 69 | 78 | 79 | 140)
                ) {
                    pending.extend(args.get(1).copied());
                }
            }
        }
        let mut seen = BTreeSet::new();
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            match defs.get(&id) {
                Some(DxilOp::Call {
                    dx_op_id: Some(op @ (57 | 217)),
                    args,
                    ..
                }) => {
                    if let Some(r) = self
                        .resource_for_handle(f, *op, args)
                        .filter(|r| matches!(r.resource_kind(), 11 | 12))
                    {
                        required.insert(r.static_resource_id());
                    }
                }
                Some(DxilOp::Call {
                    dx_op_id: Some(216),
                    args,
                    ..
                }) => pending.extend(args.get(1).copied()),
                Some(DxilOp::Phi { incomings, .. }) => {
                    pending.extend(incomings.iter().map(|(v, _)| *v))
                }
                Some(DxilOp::Select {
                    true_val,
                    false_val,
                    ..
                }) => pending.extend([*true_val, *false_val]),
                _ => {}
            }
        }
    }

    /// Conservative module inventory. A site is not a claim about reachability.
    pub fn host_requirements(&self, provided: Option<&DomainContract>) -> Value {
        let mut sites = Vec::new();
        let mut views = Vec::new();
        let mut needs = BTreeSet::new();
        let mesh = matches!(self.shader_stage, ShaderStage::Ms | ShaderStage::As);
        let mut extents = BTreeSet::new();
        for (name, f) in &self.functions {
            self.static_extents(f, &mut extents);
            for b in &f.blocks {
                for (pc, inst) in b.instructions.iter().enumerate() {
                    let DxilOp::Call {
                        dx_op_id: Some(op),
                        args,
                        ..
                    } = &inst.op
                    else {
                        continue;
                    };
                    if *op == 218 {
                        let flags = f.heap_flags(&self.types, args);
                        let heap = match flags {
                            Some((true, _)) => "sampler_heap",
                            Some((false, _)) => "resource_heap",
                            None => {
                                needs.extend(["resource_heap", "sampler_heap"]);
                                "unresolved"
                            }
                        };
                        if flags.is_some() {
                            needs.insert(heap);
                        }
                        let index = args.get(1);
                        let constant = index.and_then(|id| match f.local_values.get(*id)? {
                            LlvmValue::Constant {
                                val: LlvmConst::Null,
                                ..
                            } => Some(0),
                            LlvmValue::Constant {
                                val: LlvmConst::Int(x),
                                ..
                            } => Some(*x as u32),
                            _ => None,
                        });
                        sites.push(json!({"function":name,"block":b.index,"instruction":pc,"handle":inst.val_id,
                            "heap":heap,"index_id":index,"literal_slot":constant,"non_uniform":flags.map(|f|f.1)}));
                    } else if *op == 216 {
                        let props = args
                            .get(2)
                            .and_then(|id| f.constant_record(&self.types, *id, [32, 32]));
                        views.push(json!({"function":name,"source_handle":args.get(1),"result":inst.val_id,"properties":props}));
                    }
                }
            }
        }
        if !extents.is_empty() {
            needs.insert("resource_heap");
        }
        let exports = self.frontier.as_ref().map(|m| &m.exports);
        let mut analysis = BTreeMap::new();
        let mut standalone = false;
        if let Some(exports) = exports.filter(|e| !e.is_empty()) {
            needs.insert("raytracing");
            standalone = true;
            for (name, e) in exports {
                let calls = self.export_call_profile(e);
                let eligible = Self::standalone_eligible(e, calls);
                standalone &= eligible;
                analysis.insert(name, json!({
                    "stage":e.stage, "payload_size_in_bytes":e.payload_size_in_bytes,
                    "attribute_size_in_bytes":e.attribute_size_in_bytes,
                    "calls_trace_ray":calls.0,"calls_shader":calls.1,"standalone_eligible":eligible
                }));
            }
        }
        let mut template = json!({"schema_version":"domain_contract.v1","contract_set_id":null});
        let mut missing = Vec::new();
        for &key in &needs {
            template[key] = match key {
                "raytracing" if standalone => json!({
                    "max_payload_bytes":null,"max_attribute_bytes":null,"max_recursion_depth":null,
                    "dispatch_dimensions":[null,null,null],"uavs":[{"space":null,"register":null,"byte_length":null}]
                }),
                "raytracing" => {
                    json!({"max_payload_bytes":null,"max_attribute_bytes":null,"max_recursion_depth":null,
                    "dispatch_dimensions":[null,null,null],"uavs":[{"space":null,"register":null,"byte_length":null}],
                    "acceleration_structure":{"space":null,"register":null,"base_address":null,"byte_length":null,
                        "geometry_count":null,"instance_contribution":null,"instance_mask":null,"max_candidates":null},
                    "shader_table":{"raygen":record_table(false),"miss_records":record_table(false),
                        "hit_groups":record_table(true),"callable_records":record_table(false)}})
                }
                "resource_heap" if !extents.is_empty() => {
                    let mut heap = heap_example();
                    heap["slots"] = Value::Array(
                        self.resources
                            .iter()
                            .filter(|r| extents.contains(&r.static_resource_id()))
                            .map(|r| {
                                let mut slot = heap["slots"][0].clone();
                                slot["static_resource_id"] = json!(r.static_resource_id());
                                if !r.name.is_empty() {
                                    slot["resource_name"] = json!(r.name);
                                }
                                slot
                            })
                            .collect(),
                    );
                    heap
                }
                _ => heap_example(),
            };
            let present = provided.is_some_and(|c| match key {
                "resource_heap" => c.resource_heap.as_ref().is_some_and(|heap| {
                    let bindings = self.static_bindings(heap);
                    bindings.consistent(heap)
                        && extents.iter().all(|id| {
                            let Some(slot_num) = bindings.slot(id) else {
                                return false;
                            };
                            let Some(slot) = heap.slots.iter().find(|s| s.slot == slot_num) else {
                                return false;
                            };
                            self.resources
                                .iter()
                                .find(|r| r.static_resource_id() == *id)
                                .is_some_and(|r| {
                                    let writable = r.resource_class == "UAV";
                                    slot.base_offset_bytes.is_multiple_of(4)
                                        && match r.resource_kind() {
                                            11 => slot.matches_static_buffer(writable, None),
                                            12 => r.structured_stride.is_some_and(|stride| {
                                                slot.matches_static_buffer(writable, Some(stride))
                                            }),
                                            _ => false,
                                        }
                                })
                        })
                }),
                "sampler_heap" => c.sampler_heap.is_some(),
                _ => c.raytracing.is_some(),
            });
            if !present {
                missing.push(key);
            }
        }
        if let Some(rt) = provided
            .and_then(|c| c.raytracing.as_ref())
            .filter(|_| needs.contains("raytracing"))
        {
            if !standalone && rt.acceleration_structure.is_none() {
                missing.push("raytracing.acceleration_structure");
            }
            if !standalone && rt.shader_table.is_none() {
                missing.push("raytracing.shader_table");
            }
            if rt.dispatch_dimensions.is_none() {
                missing.push("raytracing.dispatch_dimensions");
            }
        }
        let mut fields = vec![];
        if !needs.is_empty() {
            missing_paths(&template, "template", &mut fields);
            let mut seen = BTreeSet::new();
            fields.retain(|field| seen.insert(field.clone()));
        }
        let bindings: Vec<_> = self
            .resources
            .iter()
            .map(|r| {
                json!({"name":r.name,"class":r.resource_class,"space":r.space,
                    "register":r.lower_bound,"range_size":r.range_size,"kind":r.resource_kind(),"stride":r.structured_stride})
            })
            .collect();
        let work_graph_nodes = self
            .frontier
            .as_ref()
            .map(|m| &m.work_graph_nodes)
            .filter(|v| !v.is_empty());
        let output_signatures:Vec<_>=self.output_signature().iter().map(|s|json!({
            "semantic_name":s.semantic_name,"semantic_index":s.semantic_index,
            "component_type":s.component_type,"mask":s.mask,"channel_count":s.mask.count_ones()
        })).collect();
        let mut result = json!({"schema_version":"host_requirements.v1","artifact_sha256":self.container.container_sha256,
            "stage":self.shader_stage.as_str(),"required_features":self.feature_inventory().0,
            "wave_size":self.declared_wave_size().ok().flatten(),"output_signatures":output_signatures,
            "shader_model":self.shader_model,"scope":"static_module","required_sections":needs,"missing_sections":missing,
            "heap_sites":sites,"annotations":views,"bindings":bindings,"exports":exports,
            "work_graph_nodes":work_graph_nodes,
            "host_fields":fields,"template":if needs.is_empty(){Value::Null}else{template}});
        if mesh
            || self
                .resources
                .iter()
                .any(|r| matches!(r.resource_kind(), 11 | 12))
        {
            result["static_resources"] = Value::Array(self.resources.iter()
                .filter(|r| matches!(r.resource_kind(), 11 | 12))
                .map(|r| json!({"static_resource_id":r.static_resource_id(),"name":r.name,"class":r.resource_class,
                    "space":r.space,"register":r.lower_bound,"kind":r.resource_kind(),"stride":r.structured_stride}))
                .collect());
        }
        if self.shader_stage == ShaderStage::Lib {
            result["export_analysis"] = json!(analysis);
            result["standalone_eligible"] = json!(standalone);
        }
        result
    }
}
