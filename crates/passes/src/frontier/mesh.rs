use super::*;

pub(super) const HEAP_ACCESS: &str = "pass3.mesh.heap_access";
pub(super) const NO_WRAP: &str = "pass3.mesh.no_wrap";

// DXC marks index scaling with nuw/nsw. Prove the requested extensions
// commute with the operation before using its BV32 result as an address.
pub(super) fn check_no_wrap(
    c: &mut Model,
    path: &str,
    op: u32,
    flags: u32,
    a: &str,
    b: &str,
    value: &str,
) {
    let op = match op {
        0 => "bvadd",
        1 => "bvsub",
        2 => "bvmul",
        _ => "bvshl",
    };
    for (bit, extension) in [(1, "zero_extend"), (2, "sign_extend")] {
        if flags & bit != 0 {
            let extend = |x: &str| format!("((_ {extension} 32) {x})");
            let exact = format!("({op} {} {})", extend(a), extend(b));
            c.check(NO_WRAP, path, ne(&extend(value), &exact));
        }
    }
}

pub(super) fn abi(c: &mut Model, module: &DxilModule, cap: u64) {
    let threads = module
        .numthreads
        .map_or(0, |d| d.into_iter().map(u128::from).product::<u128>());
    c.check(
        "pass1.mesh.group_size",
        "true",
        (!(1..=u128::from(cap.min(128))).contains(&threads)).to_string(),
    );
    let ms = module.shader_stage == ShaderStage::Ms;
    let layout = module.frontier.as_ref().is_some_and(|m| {
        m.payload_size_in_bytes <= 16384
            && m.payload_size_in_bytes.is_multiple_of(4)
            && (!ms
                || (m.max_vertex_count <= 256
                    && m.max_primitive_count <= 256
                    && matches!(
                        m.topology,
                        Some(MeshTopology::Line | MeshTopology::Triangle)
                    )
                    && m.vertex
                        .iter()
                        .chain(&m.primitive)
                        .all(|sig| (1..=32).contains(&sig.rows) && (1..=4).contains(&sig.cols))))
    });
    let legal = module.functions.get(&module.entry_name).is_some_and(|f| {
        !f.blocks.is_empty()
            && f.blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .all(|inst| match inst.op {
                    DxilOp::Call {
                        dx_op_id: Some(173),
                        ..
                    } => !ms,
                    DxilOp::Call {
                        dx_op_id: Some(168..=172),
                        ..
                    } => ms,
                    _ => true,
                })
    });
    c.check(
        "pass1.mesh.abi",
        "true",
        (!layout || !legal || !(1..=128).contains(&threads)).to_string(),
    );
}

fn require_slot(c: &mut Model, s: &mut Frame<'_, Lane>, valid: String) {
    c.check(HEAP_ACCESS, &s.path, not(&valid));
    if valid == "false" {
        // Keep the terminal path for the prerequisite, without fabricating
        // a value or an instruction following an invalid access.
        s.stop = true;
    } else {
        s.path = and([s.path.clone(), valid]);
    }
}

fn check_load_result(s: &Frame<'_, Lane>, call: &Call, allow_float: bool) -> Analysis<()> {
    let result = call
        .result
        .and_then(|id| s.func.local_values.get(id))
        .and_then(|v| s.module.types.get(v.ty()));
    let Some(LlvmType::Struct { fields, .. }) = result else {
        return Err("mesh buffer result".into());
    };
    if fields.len() != 5
        || !fields[..4].iter().all(|t| match s.module.types.get(*t) {
            Some(LlvmType::Int(32)) => true,
            Some(LlvmType::Float) => allow_float,
            _ => false,
        })
        || s.module.types.get(fields[4]) != Some(&LlvmType::Int(32))
    {
        return Err("expected four 32-bit buffer lanes and i32 status".into());
    }
    Ok(())
}

fn in_allocation(slot: &DescriptorSlot, offset: &str, span: u64) -> Analysis<String> {
    let limit = match (slot.byte_length, &slot.byte_length_symbol) {
        (Some(n), None) => wide(n),
        (None, Some(name)) => ext(&sanitize_smt_ident(name)),
        _ => return Err("missing allocation extent".into()),
    };
    Ok(smt_expr::byte_range_fits(
        slot.base_offset_bytes,
        offset,
        span,
        &limit,
    ))
}

// Heap selection uses one aligned 32-bit element per structured SRV. Symbol
// identity is (allocation, absolute byte offset), never the descriptor slot.
// Reject unsupported views instead of interpreting their bytes as integers.
fn load_word(c: &mut Model, s: &mut Frame<'_, Lane>, call: &Call) -> Analysis<()> {
    let Value::HeapSlot {
        id,
        annotated: true,
    } = call.arg(1)?
    else {
        return Err("missing structured mesh SRV annotation".into());
    };
    check_load_result(s, call, false)?;
    if call.args.len() != 6
        || call.constant(3)? != 0
        || call.constant(4)? != 1
        || call.constant(5)? != 4
    {
        return Err("expected scalar aligned mesh SRV read".into());
    }
    let element = call.word(2)?;
    let offset = format!("(bvmul {} {})", ext(&element), wide(4));
    let heap = c
        .mesh_heap
        .as_ref()
        .ok_or("missing ResourceHeap descriptor heap snapshot")?;
    let mut terms = Vec::new();
    for slot in &heap.slots {
        if !slot.initialized || slot.slot >= heap.valid_length {
            continue;
        }
        if slot.view_kind != DescriptorView::SRV
            || slot.writable
            || slot.element_stride != 4
            || !slot.base_offset_bytes.is_multiple_of(4)
            || !matches!(
                slot.format.to_ascii_lowercase().as_str(),
                "structured" | "structuredbuffer"
            )
        {
            return Err("unsupported mesh descriptor layout".into());
        }
        let guard = and([eq(id, &bv(slot.slot)), in_allocation(slot, &offset, 4)?]);
        let owner = heap
            .slots
            .iter()
            .position(|p| p.allocation_id == slot.allocation_id)
            .ok_or("missing backing allocation")?;
        terms.push((guard, owner, slot.base_offset_bytes));
    }
    let valid = or(terms.iter().map(|(p, ..)| p.clone()));
    require_slot(c, s, valid);
    if s.stop {
        return Ok(());
    }
    let mut word = bv(0);
    for (guard, owner, base) in terms {
        let value = match number(&element).and_then(|i| base.checked_add(u64::from(i) * 4)) {
            Some(address) => c.mesh_constant(owner, address),
            None => c.mesh_select(owner, &format!("(bvadd {} {offset})", wide(base))),
        };
        word = ite(&guard, &value, &word);
    }
    let mut fields = vec![Value::Padding; 5];
    fields[0] = Value::Word(word);
    s.assign(call.result, Value::Fields(fields))
}

fn annotate_static(call: &Call) -> Analysis<Value> {
    let mut handle = call.arg(1)?.clone();
    let (
        Value::StaticResource {
            class,
            space,
            register,
            shape_kind,
            stride,
            annotated,
            ..
        },
        Value::Properties([kind, layout]),
    ) = (&mut handle, call.arg(2)?)
    else {
        return Err("invalid static resource annotation".into());
    };
    if annotated.is_some()
        || kind & 0xff != *shape_kind
        || (kind & 0x1000 != 0) != (*class == 1)
        || (*shape_kind == 12
            && (*layout == 0 || !layout.is_multiple_of(4) || stride.is_some_and(|v| v != *layout)))
    {
        return Err(format!(
            "inconsistent static resource annotation at space {space} register {register}"
        ));
    }
    *annotated = Some([*kind, *layout]);
    Ok(handle)
}

fn static_view<'a>(
    c: &'a Model,
    id: &str,
    resource_name: Option<&str>,
    raw: bool,
    stride: u32,
) -> Analysis<(&'a DescriptorSlot, usize)> {
    let missing = || format!("missing ResourceHeap static buffer extent for {id}");
    let heap = c.mesh_heap.as_ref().ok_or_else(missing)?;
    let number = c.mesh_bindings.slot(id).ok_or_else(missing)?;
    let slot = heap
        .slots
        .iter()
        .find(|s| s.slot == number)
        .ok_or_else(missing)?;
    if slot
        .resource_name
        .as_deref()
        .is_some_and(|n| Some(n) != resource_name)
        || !slot.base_offset_bytes.is_multiple_of(4)
        || !slot.matches_static_buffer(false, (!raw).then_some(stride))
    {
        return Err(format!("invalid static buffer layout for {id}"));
    }
    let owner = heap
        .slots
        .iter()
        .position(|v| v.allocation_id == slot.allocation_id)
        .ok_or("missing backing allocation")?;

    Ok((slot, owner))
}

fn load_static(c: &mut Model, s: &mut Frame<'_, Lane>, call: &Call) -> Analysis<()> {
    let Value::StaticResource {
        id,
        resource_name,
        class: 0,
        shape_kind: shape @ (11 | 12),
        annotated: Some([_, stride]),
        ..
    } = call.arg(1)?
    else {
        return Err("expected an annotated static buffer SRV".into());
    };
    check_load_result(s, call, true)?;
    let raw = *shape == 11;
    let index = call.word(2)?;
    let (field, mask, align) = match call.args.as_slice() {
        [_, _, _, field, mask, align] => {
            let field = if raw && matches!(field, Value::Undefined) {
                bv(0)
            } else {
                field.word()?
            };
            (field, mask.constant()?, align.constant()?)
        }
        [_, _, _, mask, align] if raw => (bv(0), mask.constant()?, align.constant()?),
        _ => return Err("invalid rawBufferLoad operands".into()),
    };
    if (raw && number(&field) != Some(0))
        || !(1..=15).contains(&mask)
        || align < 4
        || !align.is_power_of_two()
    {
        return Err("unsupported buffer offset, mask or alignment".into());
    }
    let (slot, owner) = static_view(c, id, resource_name.as_deref(), raw, *stride)?;
    let base = slot.base_offset_bytes;
    // The highest enabled lane determines the exclusive end even for sparse masks.
    // The product of two u32 operands plus one u32 fits BV64.
    let span = 4 * (32 - mask.leading_zeros());
    let scale = if raw { 1 } else { *stride };
    let literal = number(&index)
        .zip(number(&field))
        .map(|(i, f)| u64::from(i) * u64::from(scale) + u64::from(f));
    let offset = if raw {
        ext(&index)
    } else {
        format!(
            "(bvadd (bvmul {} {}) {})",
            ext(&index),
            wide(scale.into()),
            ext(&field)
        )
    };
    let valid = and([
        in_allocation(slot, &offset, span.into())?,
        eq(
            &format!("(bvand {offset} {})", wide((align - 1).into())),
            &wide(0),
        ),
        if raw {
            "true".into()
        } else {
            le(
                &format!("(bvadd {} {})", ext(&field), wide(span.into())),
                &wide(scale.into()),
            )
        },
    ]);
    require_slot(c, s, valid);
    if s.stop {
        return Ok(());
    }
    let mut lanes = vec![Value::Padding; 5];
    for (lane, value) in lanes.iter_mut().take(4).enumerate() {
        if mask & (1 << lane) != 0 {
            let delta = lane as u64 * 4;
            let address = literal.and_then(|off| base.checked_add(off)?.checked_add(delta));
            *value = Value::Word(if let Some(address) = address {
                c.mesh_constant(owner, address)
            } else {
                c.mesh_select(
                    owner,
                    &format!("(bvadd (bvadd {offset} {}) {})", wide(base), wide(delta)),
                )
            });
        }
    }
    s.assign(call.result, Value::Fields(lanes))
}

type Site = (usize, usize);
#[derive(Clone, Default)]
struct Lane {
    calls: Vec<(Site, Vec<String>)>,
    barriers: Vec<Site>,
    emitted: bool,
}
#[derive(Clone)]
struct Write {
    index: String,
    value: String,
    path: String,
}
// (operation, signature ID, row, column), including the emit tuple.
type Key = (u32, u32, u32, u32);
#[derive(Default)]
struct Summary {
    reference: Vec<(String, Lane)>,
    writes: BTreeMap<Key, Vec<Write>>,
    payload_root: Option<usize>,
}

fn dimensions(c: &mut Model, op: u32, axis: u32, lane: u32, d: [u32; 3]) -> Analysis<String> {
    let groups = c.input(format!("group_{axis}"));
    c.premises.insert(lt(&groups, &bv(65535)));
    let i = match axis {
        0 => lane % d[0],
        1 => (lane / d[0]) % d[1],
        2 => lane / (d[0] * d[1]),
        _ => return Err("invalid axis".into()),
    };
    Ok(match op {
        93 => format!(
            "(bvadd (bvmul {groups} {}) {})",
            bv(d[axis as usize]),
            bv(i)
        ),
        94 => groups,
        _ => bv(i),
    })
}

impl Summary {
    fn record(&mut self, key: Key, path: &str, index: String, value: String) {
        self.writes.entry(key).or_default().push(Write {
            path: path.into(),
            index,
            value,
        });
    }

    fn transfer<'a>(
        &mut self,
        c: &mut Model,
        mut s: Frame<'a, Lane>,
        call: Call,
        lane: u32,
        d: [u32; 3],
    ) -> Analysis<Vec<Frame<'a, Lane>>> {
        let m = s.module.frontier.as_ref().ok_or("missing mesh ABI")?;
        let is_ms = s.module.shader_stage == ShaderStage::Ms;
        let path = &s.path;
        match call.op {
            216 if matches!(call.arg(1)?, Value::StaticResource { .. }) => {
                s.assign(call.result, annotate_static(&call)?)?;
            }
            216 if matches!(call.arg(1)?, Value::HeapSlot { .. }) => {
                let (
                    Value::HeapSlot {
                        id,
                        annotated: false,
                    },
                    Value::Properties([12, 4]),
                ) = (call.arg(1)?, call.arg(2)?)
                else {
                    return Err("unsupported mesh SRV annotation".into());
                };
                s.assign(
                    call.result,
                    Value::HeapSlot {
                        id: id.clone(),
                        annotated: true,
                    },
                )?;
            }
            216 => {
                let (
                    Value::Cbv {
                        space,
                        register,
                        bytes: None,
                    },
                    Value::Properties([13, bytes]),
                ) = (call.arg(1)?, call.arg(2)?)
                else {
                    return Err("unsupported mesh resource annotation".into());
                };
                if !(1..=65536).contains(bytes) {
                    return Err("invalid CBV size".into());
                }
                s.assign(
                    call.result,
                    Value::Cbv {
                        space: *space,
                        register: *register,
                        bytes: Some(*bytes),
                    },
                )?;
            }
            59 => {
                let Value::Cbv {
                    space,
                    register,
                    bytes: Some(bytes),
                } = call.arg(1)?
                else {
                    return Err("missing CBV layout".into());
                };
                let row = call.constant(2)?;
                let start = row.checked_mul(16).ok_or("CBV row overflow")?;
                let result = call
                    .result
                    .and_then(|id| s.func.local_values.get(id))
                    .and_then(|v| s.module.types.get(v.ty()));
                let Some(LlvmType::Struct { fields, .. }) = result else {
                    return Err("CBV result type".into());
                };
                if fields.len() != 4
                    || !fields.iter().all(|t| {
                        matches!(
                            s.module.types.get(*t),
                            Some(LlvmType::Int(32) | LlvmType::Float)
                        )
                    })
                {
                    return Err("only 32-bit CBV lanes are modeled".into());
                }
                // Legacy rows can straddle the end of a short CBV. Padding
                // must never become a free input, even on a repeated read.
                let mut lanes = Vec::new();
                for i in 0..4 {
                    let end = start.checked_add(4 * i + 4).ok_or("CBV field overflow")?;
                    lanes.push(if end <= *bytes {
                        Value::Word(c.mesh_cbv(*space, *register, row, i))
                    } else {
                        Value::Padding
                    });
                }
                c.conditional = true;
                s.assign(call.result, Value::Fields(lanes))?;
            }
            218 => {
                if call.constant(2)? != 0 {
                    return Err(
                        "missing SamplerHeap descriptor heap snapshot for createHandleFromHeap"
                            .into(),
                    );
                }
                let heap = c.mesh_heap.as_ref().ok_or(
                    "missing ResourceHeap descriptor heap snapshot for createHandleFromHeap",
                )?;
                if !heap.direct_indexing_enabled {
                    return Err("requires direct_indexing_enabled for createHandleFromHeap".into());
                }
                let id = call.word(1)?;
                if !is_ms
                    || call.args.len() != 4
                    || (call.constant(3)? == 0 && number(&id).is_none())
                {
                    return Err(
                        "dynamic mesh selection needs an explicit non-uniform marker".into(),
                    );
                }
                let valid = or(heap
                    .slots
                    .iter()
                    .filter(|v| v.initialized && v.slot < heap.valid_length)
                    .map(|v| eq(&id, &bv(v.slot))));
                require_slot(c, &mut s, valid);
                s.assign(
                    call.result,
                    Value::HeapSlot {
                        id,
                        annotated: false,
                    },
                )?;
            }
            139 if matches!(call.arg(1)?, Value::StaticResource { .. }) => {
                load_static(c, &mut s, &call)?
            }
            139 => load_word(c, &mut s, &call)?,
            112 => {
                let width = c.input("mesh_wave_width");
                c.premises
                    .insert(or([eq(&width, &bv(32)), eq(&width, &bv(64))]));
                c.conditional = true;
                s.assign(call.result, Value::Word(width))?;
            }
            37..=40 => {
                let (a, b) = (call.word(1)?, call.word(2)?);
                let pred = match call.op {
                    37 => "bvsge",
                    38 => "bvsle",
                    39 => "bvuge",
                    _ => "bvule",
                };
                s.assign(
                    call.result,
                    Value::Word(ite(&format!("({pred} {a} {b})"), &a, &b)),
                )?;
            }
            93..=96 => {
                let v = if call.op == 96 {
                    bv(lane)
                } else {
                    dimensions(c, call.op, call.constant(1)?, lane, d)?
                };
                s.assign(call.result, Value::Word(v))?;
            }
            80 if call.constant(1)? == 9 => s.state.barriers.push(call.site),
            170 if is_ms => {
                let p = s.pointer(call.result.ok_or("missing payload result")?)?;
                let n = words(&s.module.types, p.ty)?;
                if n * 4 != m.payload_size_in_bytes {
                    return Err("GetMeshPayload size".into());
                }
                c.conditional = true;
                let fields = (0..n)
                    .map(|i| Value::Word(c.input(format!("mesh_payload_{i}"))))
                    .collect::<Vec<_>>();
                s.write(p, &fields)?;
                s.assign(call.result, Value::Pointer(p))?;
            }
            168 if is_ms => {
                c.check(
                    "pass3.mesh.counts_before_output",
                    path,
                    s.state.emitted.to_string(),
                );
                let (v, p) = (call.word(1)?, call.word(2)?);
                c.check(
                    "pass3.mesh.set_counts_once",
                    path,
                    (!s.state.calls.is_empty()).to_string(),
                );
                c.check(
                    "pass3.mesh.counts_bounds",
                    path,
                    or([
                        lt(&bv(m.max_vertex_count), &v),
                        lt(&bv(m.max_primitive_count), &p),
                    ]),
                );
                s.state.calls.push((call.site, vec![v, p]));
            }
            169 | 171 | 172 if is_ms => {
                s.state.emitted = true;
                let counts = s.state.calls.first().map(|(_, args)| args);
                c.check(
                    "pass3.mesh.counts_before_output",
                    path,
                    counts.is_none().to_string(),
                );
                if let Some(counts) = counts {
                    let vi = call.op == 171;
                    let idx = call.word(if call.op == 169 { 1 } else { 5 })?;
                    let active = lt(&idx, &counts[usize::from(!vi)]);
                    c.check(
                        if vi {
                            "pass3.mesh.vertex_index_bounds"
                        } else {
                            "pass3.mesh.primitive_index_bounds"
                        },
                        path,
                        not(&active),
                    );
                    let guard = and([path.clone(), active]);
                    if call.op == 169 {
                        for i in 0..if m.topology == Some(MeshTopology::Line) {
                            2
                        } else {
                            3
                        } {
                            let v = call.word(i + 2)?;
                            c.check(
                                "pass3.mesh.emit_index_bounds",
                                path,
                                not(&lt(&v, &counts[0])),
                            );
                            self.record((169, 0, 0, i as u32), &guard, idx.clone(), v);
                        }
                    } else {
                        let key = (
                            call.op,
                            call.constant(1)?,
                            call.constant(2)?,
                            call.constant(3)?,
                        );
                        if !self.writes.contains_key(&key) {
                            return Err("write outside declared signature".into());
                        }
                        let val = call.word(4)?;
                        if !vi
                            && m.primitive
                                .get(key.1 as usize)
                                .ok_or("missing primitive signature")?
                                .semantic_name
                                .eq_ignore_ascii_case("SV_CullPrimitive")
                        {
                            c.check("pass3.mesh.cull_primitive", path, lt(&bv(1), &val));
                        }
                        self.record(key, &guard, idx, val);
                    }
                }
            }
            173 if !is_ms => {
                let (x, y, z) = (call.word(1)?, call.word(2)?, call.word(3)?);
                c.check(
                    "pass3.mesh.dispatch_once",
                    path,
                    (!s.state.calls.is_empty()).to_string(),
                );
                let product = format!("(bvmul (bvmul {} {}) {})", ext(&x), ext(&y), ext(&z));
                let mut bad = [&x, &y, &z].map(|v| lt(&bv(c.axis_limit), v)).to_vec();
                bad.push(lt(&wide(c.group_limit.into()), &product));
                bad.push(lt(&wide(u32::MAX.into()), &product));
                c.check("pass3.mesh.dispatch_bounds", path, or(bad));
                let p = call.ptr(4)?;
                if !matches!(
                    s.func.local_values.get(p.root),
                    Some(LlvmValue::Global { .. })
                ) || p.offset != 0
                    || self
                        .payload_root
                        .replace(p.root)
                        .is_some_and(|r| r != p.root)
                {
                    return Err("unresolved group payload".into());
                }
                let fields = s.read(p)?;
                if fields.len() * 4 != m.payload_size_in_bytes as usize {
                    return Err("AS payload size".into());
                }
                // DispatchMesh has an implicit group sync. Union the per-thread
                // definitions at this site, never stores from a later dispatch.
                if s.state.calls.is_empty() {
                    for (i, field) in fields.into_iter().enumerate() {
                        if let Value::Word(val) = field {
                            self.record((173, 0, 0, i as u32), path, bv(0), val)
                        }
                    }
                }
                s.state.calls.push((call.site, vec![x, y, z]));
            }
            _ => return Err(format!("unmodeled mesh dx.op {}", call.op)),
        }
        Ok(vec![s])
    }

    fn analyze(c: &mut Model, module: &DxilModule) -> Analysis<Self> {
        let m = module.frontier.as_ref().ok_or("missing metadata")?;
        let ms = module.shader_stage == ShaderStage::Ms;
        let d = module.numthreads.ok_or("missing numthreads")?;
        let threads = d.into_iter().map(u128::from).product::<u128>();
        if !(1..=128).contains(&threads)
            || m.max_vertex_count > 256
            || m.max_primitive_count > 256
            || m.payload_size_in_bytes > 16384
        {
            return Err("invalid group dimensions or mesh limits".into());
        }
        let f = module
            .functions
            .get(&module.entry_name)
            .ok_or("missing entry")?;
        let mut out = Self::default();
        for (op, list) in [(171, &m.vertex), (172, &m.primitive)] {
            for sig in list {
                for r in 0..sig.rows {
                    for col in 0..sig.cols {
                        out.writes.entry((op, sig.sig_id, r, col)).or_default();
                    }
                }
            }
        }
        let n = if ms {
            if m.topology == Some(MeshTopology::Line) {
                2
            } else {
                3
            }
        } else {
            m.payload_size_in_bytes / 4
        };
        for i in 0..n {
            out.writes
                .entry((if ms { 169 } else { 173 }, 0, 0, i))
                .or_default();
        }
        let uniform = if ms {
            "pass2.mesh.set_counts_uniform"
        } else {
            "pass2.mesh.dispatch_uniform"
        };
        c.check(uniform, "true", "false".into());
        for lane in 0..threads as u32 {
            let start = Frame::new(module, f, "true".into(), Lane::default());
            let exits = start.run(c, |c, s, call| out.transfer(c, s, call, lane, d))?;
            if exits.is_empty() {
                return Err("no group exit".into());
            }
            for end in exits {
                if !ms {
                    c.check(
                        "pass3.mesh.dispatch_once",
                        &end.path,
                        (end.state.calls.len() != 1).to_string(),
                    );
                }
                if lane == 0 {
                    out.reference.push((end.path, end.state));
                    continue;
                }
                for (guard, first) in &out.reference {
                    c.budget(1)?;
                    let path = and([guard.clone(), end.path.clone()]);
                    let different = first.barriers != end.state.barriers
                        || first.calls.len() != end.state.calls.len();
                    c.check(uniform, &path, different.to_string());
                    for ((a, x), (b, y)) in first.calls.iter().zip(&end.state.calls) {
                        let diff = or(x.iter().zip(y).map(|(l, r)| ne(l, r)));
                        c.check(uniform, &path, or([(a != b).to_string(), diff.clone()]));
                        if !ms {
                            c.check("pass3.mesh.dispatch_bounds", &path, diff)
                        }
                    }
                }
            }
        }
        let probe = c.input("active_slot");
        for (&(op, _, _, _), events) in &out.writes {
            let mut conflict = vec![];
            for (i, a) in events.iter().enumerate() {
                c.budget(i)?;
                for b in &events[..i] {
                    conflict.push(and([
                        a.path.clone(),
                        b.path.clone(),
                        eq(&a.index, &b.index),
                    ]));
                }
            }
            c.check("pass3.mesh.duplicate_write", "true", or(conflict));
            if ms {
                let written = or(events
                    .iter()
                    .map(|e| and([e.path.clone(), eq(&e.index, &probe)])));
                for (path, first) in &out.reference {
                    if let Some((_, args)) = first.calls.first() {
                        c.check(
                            "pass3.mesh.write_coverage",
                            path,
                            and([lt(&probe, &args[usize::from(op != 171)]), not(&written)]),
                        );
                    }
                }
            } else {
                c.check(
                    "pass3.mesh.payload_init",
                    "true",
                    not(&or(events.iter().map(|e| e.path.clone()))),
                );
            }
        }
        Ok(out)
    }
}

pub(super) fn verify(c: &mut Model, old: &DxilModule, new: Option<&DxilModule>) -> Analysis<()> {
    let left = Summary::analyze(c, old)?;
    let Some(new) = new else { return Ok(()) };
    let right = Summary::analyze(c, new)?;
    let a = old.frontier.as_ref().ok_or("missing ABI")?;
    let b = new.frontier.as_ref().ok_or("missing ABI")?;
    if a.topology != b.topology
        || a.vertex != b.vertex
        || a.primitive != b.primitive
        || a.payload_size_in_bytes != b.payload_size_in_bytes
    {
        return Err("incompatible output ABI".into());
    }
    for (p, l) in &left.reference {
        for (q, r) in &right.reference {
            let bad = match (l.calls.first(), r.calls.first()) {
                (Some((_, x)), Some((_, y))) => or(x.iter().zip(y).map(|(a, b)| ne(a, b))),
                (None, None) => "false".into(),
                _ => "true".into(),
            };
            c.check("pass4.mesh.counts", &and([p.clone(), q.clone()]), bad);
        }
    }
    // Each event already includes the dynamic active-index guard. With both
    // coverage and uniqueness proved this join is total on just the live slots.
    for (key, writes) in left.writes {
        let peers = right.writes.get(&key).ok_or("different slots")?;
        for a in &writes {
            c.budget(peers.len())?;
            for b in peers {
                c.check(
                    "pass4.mesh.outputs",
                    &and([a.path.clone(), b.path.clone(), eq(&a.index, &b.index)]),
                    ne(&a.value, &b.value),
                );
            }
        }
    }
    Ok(())
}
