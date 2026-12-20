//! DXR calls are inlined as finite, guarded summaries. The acceleration
//! structure is a host premise, not an assumption that a particular ray hits.
use super::*;
use RayStage::*;

const PAQ_ERROR: &str = "unrecognized DXR payload access qualifiers";
const TABLE: &str = "pass3.rt.table_index";
const RECORD: &str = "pass3.rt.record_address";
pub(super) const ABI: &str = "pass1.rt.abi";
const INIT: &str = "pass3.rt.payload_init";
const DEPTH: &str = "pass3.rt.recursion_depth";
const RANGE: &str = "pass3.rt.ray_range";
const REPORT: &str = "pass3.rt.report_hit_range";

struct Pipeline<'a> {
    module: &'a DxilModule,
    paq: BTreeMap<usize, Vec<sv_dxil_frontend::bitcode::PayloadField>>,
    rt: &'a Raytracing,
    dimensions: [u32; 3],
}
#[derive(Clone, Default)]
struct Ray {
    id: u32,
    system: BTreeMap<(u32, u32), String>,
}
#[derive(Clone, Default)]
struct Flow {
    path: String,
    payload: Vec<Value>,
    // The caller's local words survive a dropped write. Visibility to the
    // next candidate is separate from both local initialization and read(caller).
    transport: Option<Transport>,
    attr: Vec<Value>,
    ray: Ray,
    serial: u32,
    outputs: Vec<(String, String)>,
    rays: Vec<Vec<String>>,
    action: Option<u32>,
    reported: bool,
}
#[derive(Clone)]
struct Transport {
    ty: usize,
    visible: Vec<bool>,
}

fn stage_shift(stage: RayStage) -> Option<u32> {
    match stage {
        ClosestHit => Some(4),
        Miss => Some(8),
        AnyHit => Some(12),
        _ => None,
    }
}

type Invocation<'a> = Frame<'a, Flow>;

// For non-negative IEEE binary32, unsigned order is numerical order after
// canonicalizing negative zero. The strict infinity bound excludes every NaN.
fn magnitude(x: &str) -> String {
    ite(&eq(x, &bv(0x80000000)), &bv(0), x)
}
fn range(lo: &str, hi: &str) -> String {
    let (a, b) = (magnitude(lo), magnitude(hi));
    and([le(&a, &b), lt(&b, &bv(0x7f800000))])
}
fn check_record<T>(c: &mut Model, path: &str, t: &RecordTable<T>, index: &str) {
    let idx = ext(index);
    let stride = wide(t.stride_bytes.into());
    let off = format!("(bvmul {idx} {stride})");
    let last = format!("(bvadd {off} {})", wide((t.stride_bytes - 1).into()));
    // 32 x 12 bits plus the last byte cannot overflow BV64.
    c.check(TABLE, path, not(&lt(index, &bv(t.records.len() as u32))));
    c.check(
        RECORD,
        path,
        or([
            not(&lt(&last, &wide(t.byte_length))),
            lt(&wide(u64::MAX - t.base_address), &last),
        ]),
    );
}
fn fields(c: &mut Model, name: &str, bytes: u32) -> Vec<Value> {
    (0..bytes / 4)
        .map(|i| Value::Word(c.input(format!("{name}_{i}"))))
        .collect()
}
fn observe(c: &mut Model, s: &mut Flow, output_masks: &[u16], permission: u16) {
    c.check(INIT, &s.path, "false".into());
    for (i, x) in s.payload.iter().enumerate() {
        if output_masks.get(i).is_some_and(|m| m & permission == 0) {
            continue;
        }
        if let Value::Word(v) = x {
            s.outputs.push((format!("payload_{i}"), v.clone()));
        } else {
            c.check(INIT, &s.path, "true".into());
        }
    }
}

/// This check depends only on the two ABI descriptions. Execution and its
/// dispatch, traversal and path premises are handled separately.
pub(super) fn abi(c: &mut Model, module: &DxilModule, rt: Option<&Raytracing>) -> Analysis<()> {
    let paq = module.payload_access().ok_or(PAQ_ERROR)?;
    let max_payload = rt.map_or(4096, |r| r.max_payload_bytes);
    let max_attr = rt.map_or(32, |r| r.max_attribute_bytes);
    let exports = module.frontier.as_ref().map(|m| &m.exports);
    let mut invalid = exports.is_none_or(|e| e.is_empty());
    for export in exports.into_iter().flat_map(|e| e.values()) {
        let Some(f) = module
            .functions
            .get(&export.function)
            .filter(|f| !f.blocks.is_empty())
        else {
            invalid = true;
            continue;
        };
        let payload = export.payload_size_in_bytes;
        let attr = export.attribute_size_in_bytes;
        invalid |= payload > max_payload
            || attr > max_attr
            || !payload.is_multiple_of(4)
            || !attr.is_multiple_of(4);
        let expected: &[u32] = match export.stage {
            RayGeneration | Intersection => &[],
            Miss | Callable => &[payload],
            ClosestHit | AnyHit => &[payload, attr],
        };
        invalid |= f.param_tys.len() != expected.len();
        for (i, (ty, size)) in f.param_tys.iter().zip(expected).enumerate() {
            let Some(LlvmType::Pointer(t, 0)) = module.types.get(*ty) else {
                invalid = true;
                continue;
            };
            if *size <= 4096 && size.is_multiple_of(4) {
                invalid |= words(&module.types, *t)? * 4 != *size;
            }
            if i == 0 && !paq.is_empty() && stage_shift(export.stage).is_some() {
                let layout = paq.get(t).ok_or(PAQ_ERROR)?;
                let paq_bytes = layout
                    .iter()
                    .map(|field| u64::from(field.words))
                    .sum::<u64>()
                    .checked_mul(4);
                invalid |= paq_bytes != Some(u64::from(payload));
            }
        }
        if !module.visit_export_intrinsics(export, |op| {
            invalid |= match op {
                158 => export.stage != Intersection,
                155 | 156 => export.stage != AnyHit,
                157 | 159 => !matches!(export.stage, RayGeneration | ClosestHit | Miss | Callable),
                _ => false,
            };
        }) {
            return Err(format!(
                "unresolved helper call in DXR export {}",
                export.function
            ));
        }
    }
    if let Some(table) = rt.and_then(|r| r.shader_table.as_ref()) {
        let check = |name: &str, stage: RayStage, root: &[LocalRoot]| -> Analysis<bool> {
            if name.contains(['*', '?']) && !name.contains("@@") {
                return Err("dynamic shader target".into());
            }
            let Some(e) = module.ray_export(name) else {
                return Ok(false);
            };
            Ok(e.stage == stage && root.iter().all(|p| e.bindings.contains(&p.binding)))
        };
        for (t, stage) in [
            (&table.raygen, RayGeneration),
            (&table.miss_records, Miss),
            (&table.callable_records, Callable),
        ] {
            for r in &t.records {
                invalid |= !check(&r.export, stage, &r.local_root)?;
            }
        }
        for g in &table.hit_groups.records {
            let mut bindings = BTreeSet::new();
            for (n, kind) in [
                (&g.closest_hit, ClosestHit),
                (&g.any_hit, AnyHit),
                (&g.intersection, Intersection),
            ] {
                if let Some(name) = n {
                    invalid |= !check(name, kind, &[])?;
                    if let Some(e) = module.ray_export(name) {
                        bindings.extend(&e.bindings);
                    }
                }
            }
            invalid |= g.local_root.iter().any(|p| !bindings.contains(&p.binding));
        }
    }
    c.check(ABI, "true", invalid.to_string());
    c.conditional = rt.is_some();
    Ok(())
}

impl<'a> Pipeline<'a> {
    fn masks(&self, ty: usize) -> Analysis<Vec<u16>> {
        if self.paq.is_empty() {
            return Ok(vec![]);
        }
        let fields = self.paq.get(&ty).ok_or(PAQ_ERROR)?;
        Ok(fields
            .iter()
            .flat_map(|f| std::iter::repeat_n(f.mask, f.words as usize))
            .collect())
    }
    fn stage_type(&self, e: &RayExport) -> Analysis<usize> {
        let f = self.module.functions.get(&e.function).ok_or(PAQ_ERROR)?;
        let Some(LlvmType::Pointer(ty, 0)) = f
            .param_tys
            .first()
            .and_then(|id| self.module.types.get(*id))
        else {
            return Err(PAQ_ERROR.into());
        };
        Ok(*ty)
    }
    fn function(&self, name: &str) -> Analysis<&'a RayExport> {
        self.module
            .ray_export(name)
            .ok_or_else(|| format!("unresolved or ambiguous DXR export {name}"))
    }
    fn table(&self) -> Analysis<&'a ShaderTable> {
        self.rt
            .shader_table
            .as_ref()
            .ok_or("missing Shader Table".into())
    }
    fn entry(&self, c: &mut Model, name: &str) -> Analysis<Vec<Flow>> {
        if self.module.named_md.contains_key("dx.subobjects") {
            return Err("embedded DXR state subobjects require an independent layout model".into());
        }
        let e = self.function(name)?;
        let mut state = Flow {
            path: "true".into(),
            payload: fields(c, "incoming", e.payload_size_in_bytes),
            attr: fields(c, "attribute", e.attribute_size_in_bytes),
            ..Default::default()
        };
        if e.stage == RayGeneration {
            let table = self.table()?;
            let root = table
                .raygen
                .records
                .first()
                .ok_or("missing raygen record")?;
            if self.function(&root.export)?.function != e.function {
                return Err("raygen outside selected table".into());
            }
            check_record(c, "true", &table.raygen, &bv(0));
        } else {
            let min = c.input("incoming_tmin");
            let max = c.input("incoming_tcurrent");
            c.premises.insert(range(&min, &max));
            state.ray.system.insert((153, 0), min);
            state.ray.system.insert((154, 0), max);
        }
        for (i, d) in self.dimensions.iter().enumerate() {
            let x = c.input(format!("dispatch_{i}"));
            c.premises.insert(lt(&x, &bv(*d)));
        }
        let (masks, permission) = if let Some(shift) = stage_shift(e.stage) {
            let ty = self.stage_type(e)?;
            let masks = self.masks(ty)?;
            state.transport = Some(Transport {
                ty,
                visible: masks.iter().map(|m| m & 2 != 0).collect(),
            });
            (masks, 2 << shift)
        } else {
            (vec![], 0)
        };
        let mut ends = self.invoke(c, name, state, 0)?;
        for s in &mut ends {
            if e.stage != RayGeneration {
                observe(c, s, &masks, permission)
            }
            if let Some(action) = s.action {
                s.outputs.push(("decision".into(), bv(action)))
            }
            if s.reported {
                for v in &s.attr {
                    if let Value::Word(x) = v {
                        s.outputs.push(("attribute".into(), x.clone()));
                    } else {
                        c.check(INIT, &s.path, "true".into());
                    }
                }
                for key in [143, 154] {
                    s.outputs.push(("report".into(), system(c, &s.ray, key, 0)));
                }
            }
        }
        check_writers(c, &ends)?;
        Ok(ends)
    }
    fn invoke(
        &self,
        c: &mut Model,
        name: &str,
        mut state: Flow,
        depth: u32,
    ) -> Analysis<Vec<Flow>> {
        if state.path == "false" {
            return Ok(vec![]);
        }
        if depth > 8 {
            return Err("recursion beyond the proven expansion limit".into());
        }
        c.budget(1)?;
        let e = self.function(name)?;
        let f = self
            .module
            .functions
            .get(&e.function)
            .ok_or("missing entry")?;
        state.action = None;
        state.reported = false;
        let mut start = Frame::new(self.module, f, state.path.clone(), state);
        let mut permissions = vec![];
        if let Some(shift) = stage_shift(e.stage).filter(|_| !self.paq.is_empty()) {
            let ty = self.stage_type(e)?;
            let transport = start.state.transport.as_ref().ok_or(PAQ_ERROR)?;
            if transport.ty != ty || transport.visible.len() != start.state.payload.len() {
                return Err(PAQ_ERROR.into());
            }
            permissions = self
                .masks(ty)?
                .into_iter()
                .map(|m| (m >> shift) & 3)
                .collect();
        }
        let payload = if !f.param_tys.is_empty() {
            if start.state.payload.len() * 4 != e.payload_size_in_bytes as usize {
                c.check(ABI, &start.path, "true".into());
                return Ok(vec![]);
            }
            // Undefined is a per-word initialization bit. Keep it through
            // compiler-generated inout copies, check it on actual consumption.
            let mut local = start.state.payload.clone();
            if let Some(t) = &start.state.transport {
                for ((v, access), visible) in local.iter_mut().zip(&permissions).zip(&t.visible) {
                    if access & 1 == 0 || !visible {
                        *v = Value::Undefined;
                    }
                }
            }
            Some(start.param(0, &local)?)
        } else {
            None
        };
        if f.param_tys.len() == 2 {
            if start.state.attr.len() * 4 != e.attribute_size_in_bytes as usize {
                c.check(ABI, &start.path, "true".into());
                return Ok(vec![]);
            }
            start.param(1, &start.state.attr.clone())?;
        }
        let results = start.run(c, |c, s, call| self.transfer(c, s, call, e.stage, depth))?;
        results
            .into_iter()
            .map(|mut s| {
                if let Some(p) = payload {
                    let local = s.read(p)?;
                    if permissions.is_empty() {
                        s.state.payload = local;
                    } else {
                        let t = s.state.transport.as_mut().ok_or(PAQ_ERROR)?;
                        for (i, v) in local.into_iter().enumerate() {
                            if permissions[i] & 2 != 0 {
                                s.state.payload[i] = v;
                                t.visible[i] = true;
                            }
                        }
                    }
                }
                s.state.path = s.path;
                Ok(s.state)
            })
            .collect()
    }
    fn transfer(
        &self,
        c: &mut Model,
        mut s: Invocation<'a>,
        call: Call,
        stage: RayStage,
        depth: u32,
    ) -> Analysis<Vec<Invocation<'a>>> {
        let path = &s.path;
        match call.op {
            160 | 216 => {
                call.arg(1)?.binding()?;
                s.assign(call.result, call.arg(1)?.clone())?;
            }
            141..=150 | 153 | 154 | 161 => {
                let axis = if (145..=150).contains(&call.op) {
                    call.constant(1)?
                } else {
                    0
                };
                if axis > 2 {
                    return Err("invalid ray system component".into());
                }
                let value = match call.op {
                    145 => format!("dispatch_{axis}"),
                    146 => bv(self.dimensions[axis as usize]),
                    _ => system(c, &s.state.ray, call.op, axis),
                };
                s.assign(call.result, Value::Word(value))?;
            }
            155 | 156 if stage == AnyHit => {
                s.state.action = Some(call.op);
                s.stop = true;
            }
            158 if stage == Intersection => {
                if s.state.reported {
                    return Err("multiple procedural hits not summarized".into());
                }
                let t = call.word(1)?;
                let kind = call.word(2)?;
                let min = system(c, &s.state.ray, 153, 0);
                let max = system(c, &s.state.ray, 154, 0);
                c.check(REPORT, path, not(&and([range(&min, &t), range(&t, &max)])));
                c.check(REPORT, path, lt(&bv(127), &kind));
                let fields = s.read(call.ptr(3)?)?;
                c.check(
                    ABI,
                    path,
                    (fields.len() * 4 > self.rt.max_attribute_bytes as usize).to_string(),
                );
                let missing = fields.iter().any(|v| !matches!(v, Value::Word(_)));
                c.check(REPORT, path, missing.to_string());
                c.check(INIT, path, missing.to_string());
                s.state.attr = fields;
                s.state.reported = true;
                s.state.ray.system.insert((154, 0), t);
                s.state.ray.system.insert((143, 0), kind);
                // No result is installed: using ReportHit's return requires an
                // interleaved any-hit continuation, outside this model.
            }
            157 | 159 => {
                let p = call.ptr(if call.op == 157 { 15 } else { 2 })?;
                let vals = s.read(p)?;
                c.check(
                    ABI,
                    path,
                    (vals.len() * 4 > self.rt.max_payload_bytes as usize).to_string(),
                );
                c.check(
                    DEPTH,
                    path,
                    (depth >= self.rt.max_recursion_depth).to_string(),
                );
                if depth >= self.rt.max_recursion_depth {
                    return Ok(vec![]);
                }
                let mut next = s.state.clone();
                next.path = s.path.clone();
                next.payload = vals;
                next.attr.clear();
                next.serial += 1;
                // CallShader uses a separate ordinary inout ABI. A nested
                // TraceRay gets a new transport; its parent keeps its own.
                let masks = if call.op == 157 {
                    self.masks(p.ty)?
                } else {
                    vec![]
                };
                if call.op == 157 {
                    for (v, mask) in next.payload.iter_mut().zip(&masks) {
                        if mask & 2 == 0 {
                            *v = Value::Undefined;
                        }
                    }
                }
                next.transport = (call.op == 157).then(|| Transport {
                    ty: p.ty,
                    visible: masks.iter().map(|m| m & 2 != 0).collect(),
                });
                let results = if call.op == 157 {
                    self.trace(c, next, &call, depth + 1)?
                } else {
                    let t = &self.table()?.callable_records;
                    let index = call.word(1)?;
                    check_record(c, path, t, &index);
                    self.dispatch(c, next, t, &index, depth + 1)?
                };
                let mut forks = vec![];
                for mut r in results {
                    let visible = r.transport.as_ref().map(|t| t.visible.as_slice());
                    for (i, (v, mask)) in r.payload.iter_mut().zip(&masks).enumerate() {
                        if mask & 1 == 0 || visible.is_some_and(|vis| !vis[i]) {
                            *v = Value::Undefined;
                        }
                    }
                    observe(c, &mut r, &masks, 1);
                    let mut parent = s.clone();
                    parent.write(p, &r.payload)?;
                    parent.path = r.path;
                    parent.state.outputs = r.outputs;
                    parent.state.rays = r.rays;
                    parent.state.serial = r.serial;
                    forks.push(parent);
                }
                return Ok(forks);
            }
            140 | 69 => {
                let b = call.arg(1)?.binding()?;
                let u = self
                    .rt
                    .uavs
                    .iter()
                    .find(|u| b.class == "UAV" && u.space == b.space && u.register == b.register)
                    .ok_or("unbound UAV")?;
                if !self.module.resources.iter().any(|r| {
                    r.space == b.space
                        && r.lower_bound == b.register
                        && r.resource_class == "UAV"
                        && r.shape_kind == 11
                        && r.range_size == 1
                }) || call.constant(8)? != 1
                {
                    return Err("unmodeled UAV layout or mask".into());
                }
                let address = call.word(2)?;
                c.check(
                    "pass3.rt.uav_address",
                    path,
                    or([
                        lt(
                            &wide(u.byte_length),
                            &format!("(bvadd {} {})", ext(&address), wide(4)),
                        ),
                        ne(&format!("(bvand {address} {})", bv(3)), &bv(0)),
                    ]),
                );
                let value = match call.arg(4)? {
                    Value::Undefined => {
                        c.check(INIT, path, "true".into());
                        bv(0)
                    }
                    x => x.word()?,
                };
                let key = format!("u{}_{}", b.space, b.register);
                s.state.outputs.push((format!("{key}_address"), address));
                s.state.outputs.push((key, value));
            }
            _ => return Err(format!("unmodeled ray dx.op {}", call.op)),
        }
        Ok(vec![s])
    }
    fn dispatch(
        &self,
        c: &mut Model,
        state: Flow,
        t: &RecordTable<ShaderRecord>,
        index: &str,
        depth: u32,
    ) -> Analysis<Vec<Flow>> {
        let mut ends = vec![];
        for (i, r) in t.records.iter().enumerate() {
            let mut child = state.clone();
            child.path = and([child.path, eq(index, &bv(i as u32))]);
            ends.extend(self.invoke(c, &r.export, child, depth)?);
        }
        Ok(ends)
    }

    fn trace(
        &self,
        c: &mut Model,
        mut initial: Flow,
        call: &Call,
        depth: u32,
    ) -> Analysis<Vec<Flow>> {
        let scene = self
            .rt
            .acceleration_structure
            .as_ref()
            .ok_or("missing valid acceleration structure")?;
        let records = self.table()?;
        let as_binding = call.arg(1)?.binding()?;
        if as_binding.class != "SRV"
            || as_binding.space != scene.space
            || as_binding.register != scene.register
            || !self.module.resources.iter().any(|r| {
                r.resource_class == "SRV"
                    && r.shape_kind == 16
                    && r.space == as_binding.space
                    && r.lower_bound == as_binding.register
                    && r.range_size == 1
            })
        {
            return Err("missing acceleration structure binding".into());
        }
        let flags = call.constant(2)?;
        if flags & !0x0f != 0 || flags & 3 == 3 {
            return Err("unmodeled traversal flags".into());
        }
        let args = (2..=14)
            .map(|i| call.word(i))
            .collect::<Result<Vec<_>, _>>()?;
        initial.rays.push(args);
        let min = call.word(10)?;
        let max = call.word(14)?;
        c.check(RANGE, &initial.path, not(&range(&min, &max)));
        let miss = call.word(6)?;
        let hit = call.word(4)?;
        let mult = call.word(5)?;
        let table = &records.hit_groups;
        let len = bv(table.records.len() as u32);
        // Check the host profile's untruncated parameters as well as the
        // effective DXR index. Legal operands fit in 4, 4 and 16 bits.
        c.check(
            TABLE,
            &initial.path,
            or([
                lt(&bv(15), &hit),
                lt(&bv(15), &mult),
                lt(&bv(65535), &miss),
                not(&lt(&hit, &len)),
                not(&lt(&mult, &len)),
            ]),
        );
        let id = initial.serial;
        let geom = c.input(format!("geometry_{id}"));
        c.premises.insert(lt(&geom, &bv(scene.geometry_count)));
        let hit_index = format!(
            "(bvadd (bvadd {hit} (bvmul {geom} {mult})) {})",
            bv(scene.instance_contribution)
        );
        check_record(c, &initial.path, &records.miss_records, &miss);
        check_record(c, &initial.path, table, &hit_index);
        initial.ray = Ray {
            id,
            ..Default::default()
        };
        for (k, j) in [(144, 2), (153, 10), (154, 14)] {
            initial.ray.system.insert((k, 0), call.word(j)?);
        }
        for axis in 0..3 {
            initial
                .ray
                .system
                .insert((147, axis), call.word(7 + axis as usize)?);
            initial
                .ray
                .system
                .insert((148, axis), call.word(11 + axis as usize)?);
        }
        // The next candidate can be any geometry in the snapshot. Each
        // position has independent instance, geometry, opacity and hit data.
        // A committed distance is the next upper bound. Ignore preserves the
        // previously committed hit while retaining the any-hit payload stores.
        let mut live = vec![(initial, None)];
        let mut finished = vec![];
        for round in 0..scene.max_candidates {
            let position = 2 * id + round;
            let gidx = c.input(format!("geometry_{position}"));
            c.premises.insert(lt(&gidx, &bv(scene.geometry_count)));
            let index = format!(
                "(bvadd (bvadd {hit} (bvmul {gidx} {mult})) {})",
                bv(scene.instance_contribution)
            );
            let candidate = and([
                ne(&c.input(format!("candidate_{position}")), &bv(0)),
                ne(
                    &format!(
                        "(bvand {} {})",
                        call.word(3)?,
                        bv(scene.instance_mask.into())
                    ),
                    &bv(0),
                ),
            ]);
            let mut more = vec![];
            for (prior, committed) in live {
                let mut absent = prior.clone();
                absent.path = and([absent.path, not(&candidate)]);
                finished.push((absent, committed));
                for (i, g) in table.records.iter().enumerate() {
                    c.budget(1)?;
                    let mut next = prior.clone();
                    next.ray.id = position;
                    next.ray.system.remove(&(143, 0));
                    next.attr.clear();
                    next.action = None;
                    next.path = and([next.path, candidate.clone(), eq(&index, &bv(i as u32))]);
                    if next.path == "false" {
                        continue;
                    }
                    let candidates = if let Some(name) = &g.intersection {
                        self.invoke(c, name, next, depth)?
                    } else {
                        let t = c.input(format!("triangle_t_{position}"));
                        let current = system(c, &next.ray, 154, 0);
                        next.path = and([next.path, range(&min, &t), range(&t, &current)]);
                        next.ray.system.insert((154, 0), t);
                        next.attr = fields(c, &format!("barycentric_{position}"), 8);
                        next.reported = true;
                        vec![next]
                    };
                    for found in candidates {
                        let mut choices = vec![];
                        if found.reported && g.any_hit.is_some() {
                            let opaque = match flags & 3 {
                                1 => "true".into(),
                                2 => "false".into(),
                                _ => ne(&c.input(format!("opaque_{position}")), &bv(0)),
                            };
                            let mut bypass = found.clone();
                            bypass.path = and([bypass.path, opaque.clone()]);
                            if bypass.path != "false" {
                                choices.push(bypass)
                            }
                            let mut invoke = found;
                            invoke.path = and([invoke.path, not(&opaque)]);
                            if let Some(name) = &g.any_hit {
                                for mut tested in self.invoke(c, name, invoke, depth)? {
                                    tested.reported = true;
                                    choices.push(tested);
                                }
                            }
                        } else {
                            choices.push(found)
                        }
                        for mut choice in choices {
                            if !choice.reported || choice.action == Some(155) {
                                choice.ray = prior.ray.clone();
                                choice.attr = prior.attr.clone();
                                more.push((choice, committed));
                            } else if flags & 4 != 0 || choice.action == Some(156) {
                                finished.push((choice, Some(i)));
                            } else {
                                more.push((choice, Some(i)));
                            }
                        }
                    }
                }
            }
            live = more;
        }
        let mut ends = vec![];
        for (choice, committed) in finished.into_iter().chain(live) {
            if let Some(i) = committed {
                if let Some(name) = table.records[i]
                    .closest_hit
                    .as_deref()
                    .filter(|_| flags & 8 == 0)
                {
                    ends.extend(self.invoke(c, name, choice, depth)?);
                } else {
                    ends.push(choice)
                }
            } else {
                ends.extend(self.dispatch(c, choice, &records.miss_records, &miss, depth)?);
            }
        }
        Ok(ends)
    }
}
// Rename complete SMT atoms, never substrings. Each dispatch has its own
// choices and path. A single UAV word must not have two concurrent writers.
fn check_writers(c: &mut Model, ends: &[Flow]) -> Analysis<()> {
    let writes: Vec<_> = ends
        .iter()
        .flat_map(|s| {
            s.outputs
                .iter()
                .filter(|(key, _)| key.ends_with("_address"))
                .map(move |(key, x)| (key, x, &s.path))
        })
        .collect();
    if writes.is_empty() {
        return Ok(());
    }
    let vars: BTreeSet<_> = c
        .inputs
        .iter()
        .filter(|n| !n.starts_with("peer_"))
        .cloned()
        .collect();
    let rename = |term: &str| {
        let mut out = String::new();
        for part in term.split_inclusive(['(', ')', ' ']) {
            let atom = part.trim_end_matches(['(', ')', ' ']);
            if vars.contains(atom) {
                out.push_str("peer_");
            }
            out.push_str(part);
        }
        out
    };
    for v in &vars {
        c.input(format!("peer_{v}"));
    }
    let domain: Vec<_> = c
        .premises
        .iter()
        .filter(|s| !s.contains("peer_"))
        .map(|s| rename(s))
        .collect();
    c.premises.extend(domain);
    let distinct = or((0..3).map(|i| ne(&format!("dispatch_{i}"), &format!("peer_dispatch_{i}"))));
    for &(ka, a, p) in &writes {
        c.budget(writes.len())?;
        for &(kb, b, q) in &writes {
            if ka == kb {
                c.check(
                    "pass3.rt.uav_conflict",
                    &distinct,
                    and([p.clone(), rename(q), eq(a, &rename(b))]),
                );
            }
        }
    }
    Ok(())
}

fn system(c: &mut Model, ray: &Ray, op: u32, axis: u32) -> String {
    ray.system
        .get(&(op, axis))
        .cloned()
        .unwrap_or_else(|| c.input(format!("ray_{}_{}_{}", ray.id, op, axis)))
}

pub fn select_entry<'a>(
    old: &'a DxilModule,
    new: Option<&DxilModule>,
    export: Option<&'a str>,
    rt: &'a Raytracing,
) -> Analysis<&'a str> {
    if rt.acceleration_structure.is_none() || rt.shader_table.is_none() {
        let name = match export {
            Some(name) => name,
            None => {
                let names = old.frontier.as_ref().ok_or("missing export table")?;
                if names.exports.len() != 1
                    || new.is_some_and(|m| m.frontier.as_ref().is_none_or(|f| f.exports.len() != 1))
                {
                    return Err(
                        "multiple DXR exports require --export for standalone verification".into(),
                    );
                }
                names.exports.keys().next().ok_or("missing export table")?
            }
        };
        let e = old.ray_export(name).ok_or("unresolved standalone export")?;
        let eligible = DxilModule::standalone_eligible(e, old.export_call_profile(e))
            && new.is_none_or(|m| {
                m.ray_export(name).is_some_and(|other| {
                    other.stage == e.stage
                        && DxilModule::standalone_eligible(other, m.export_call_profile(other))
                })
            });
        if eligible {
            return Ok(name);
        }
    }
    let scene = rt
        .acceleration_structure
        .as_ref()
        .filter(|s| {
            s.base_address != 0
                && s.base_address.is_multiple_of(256)
                && s.byte_length > 0
                && s.base_address.checked_add(s.byte_length).is_some()
                && s.geometry_count > 0
        })
        .ok_or("missing valid acceleration structure")?;
    if !(1..=2).contains(&scene.max_candidates) {
        return Err("candidate traversal exceeds two steps".into());
    }
    let table = rt.shader_table.as_ref().ok_or("missing Shader Table")?;
    let root = table
        .raygen
        .records
        .first()
        .ok_or("missing raygen record")?;
    Ok(export.unwrap_or(&root.export))
}

pub(super) fn verify(
    c: &mut Model,
    old: &DxilModule,
    new: Option<&DxilModule>,
    export: Option<&str>,
    rt: Option<&Raytracing>,
) -> Analysis<()> {
    let rt = rt.ok_or("missing raytracing contract")?;
    rt.validate().map_err(|e| e.to_string())?;
    let dimensions = rt
        .dispatch_dimensions
        .ok_or("missing DispatchRays extent")?;
    let name = select_entry(old, new, export, rt)?;
    c.conditional = true;
    let execute = |c: &mut Model, module: &DxilModule| {
        Pipeline {
            module,
            paq: module.payload_access().ok_or(PAQ_ERROR)?,
            rt,
            dimensions,
        }
        .entry(c, name)
    };
    let left = execute(c, old)?;
    if let Some(new) = new {
        if old.ray_export(name).map(|e| e.stage) != new.ray_export(name).map(|e| e.stage) {
            return Err("incompatible DXR entry stages".into());
        }
        let right = execute(c, new)?;
        for a in &left {
            c.budget(right.len())?;
            for b in &right {
                let path = and([a.path.clone(), b.path.clone()]);
                if a.rays != b.rays {
                    return Err("ray requests cannot be coupled".into());
                }
                let mismatches = a.outputs.iter().zip(&b.outputs).map(|((ka, x), (kb, y))| {
                    if ka == kb {
                        ne(x, y)
                    } else {
                        "true".into()
                    }
                });
                c.check(
                    "pass4.rt.outputs",
                    &path,
                    or(
                        std::iter::once((a.outputs.len() != b.outputs.len()).to_string())
                            .chain(mismatches),
                    ),
                );
            }
        }
    }
    Ok(())
}
