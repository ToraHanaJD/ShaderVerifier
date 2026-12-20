use super::*;
use sv_ir::{FrontierMetadata, MeshSignature, MeshTopology, RayBinding, RayExport, RayStage};

type ResultMd<T> = Result<T, DxilError>;

struct Metadata<'a>(&'a DxilModule);
impl<'a> Metadata<'a> {
    fn tuple(&self, id: Option<usize>) -> ResultMd<&'a [Option<usize>]> {
        md_as_tuple(&self.0.md_nodes, id).ok_or_else(|| malformed("missing frontier tuple"))
    }
    fn word(&self, id: Option<usize>) -> ResultMd<u32> {
        md_as_int(&self.0.md_nodes, &self.0.global_values, id)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| malformed("invalid frontier property"))
    }
    fn value(&self, id: Option<usize>) -> ResultMd<usize> {
        match id.and_then(|i| self.0.md_nodes.get(i)) {
            Some(MdNode::Value { val_id, .. }) => Ok(*val_id),
            _ => Err(malformed("missing frontier value")),
        }
    }
    fn signatures(&self, list: Option<usize>) -> ResultMd<Vec<MeshSignature>> {
        let mut out = vec![];
        if list.is_none() {
            return Ok(out);
        }
        for &node in self.tuple(list)? {
            let s = parse_sig_layout_md(&self.0.md_nodes, &self.0.global_values, node)
                .ok_or_else(|| malformed("invalid mesh output"))?;
            if s.sig_id != out.len() as u32
                || !(1..=4).contains(&s.cols)
                || !(1..=32).contains(&s.rows)
                || s.semantic_indices.len() != s.rows as usize
            {
                return Err(malformed("inconsistent mesh signature dimensions"));
            }
            out.push(MeshSignature {
                sig_id: s.sig_id,
                semantic_name: s.semantic_name,
                semantic_indices: s.semantic_indices,
                rows: s.rows,
                cols: s.cols,
                component_type: self.word(self.tuple(node)?[2])?,
                interp_mode: s.interp_mode,
            });
        }
        Ok(out)
    }
    fn globals(&self, out: &mut FrontierMetadata) -> ResultMd<()> {
        let Some(&root) = self.0.named_md.get("dx.resources").and_then(|r| r.first()) else {
            return Ok(());
        };
        for (&list, class) in self
            .tuple(Some(root))?
            .iter()
            .zip(["SRV", "UAV", "CBV", "Sampler"])
        {
            if list.is_none() {
                continue;
            }
            for &node in self.tuple(list)? {
                let &[_, v, _, space, register, ..] = self.tuple(node)? else {
                    return Err(malformed("library binding"));
                };
                let id = self.value(v)?;
                let id = match self.0.global_values.get(id) {
                    Some(LlvmValue::Constant {
                        val: LlvmConst::CeCast { src, .. },
                        ..
                    }) => *src,
                    _ => id,
                };
                if matches!(self.0.global_values.get(id), Some(LlvmValue::Global { .. }))
                    && out
                        .resource_globals
                        .insert(
                            id,
                            RayBinding {
                                class: class.into(),
                                space: self.word(space)?,
                                register: self.word(register)?,
                            },
                        )
                        .is_some()
                {
                    return Err(malformed("ambiguous library global binding"));
                }
            }
        }
        Ok(())
    }
}

pub(super) fn decode(m: &mut DxilModule) -> ResultMd<()> {
    let md = Metadata(m);
    let mut out = FrontierMetadata::default();
    let mut threads = None;
    let mut first_library_function = None;
    if m.shader_stage == ShaderStage::Lib {
        md.globals(&mut out)?;
    }
    let roots = m
        .named_md
        .get("dx.entryPoints")
        .ok_or_else(|| malformed("missing dx.entryPoints"))?;
    for &root in roots {
        let &[func, name, sigs, _, props] = md.tuple(Some(root))? else {
            return Err(malformed("entry point arity"));
        };
        if func.is_none() && m.shader_stage == ShaderStage::Lib {
            continue;
        }
        let fn_id = md.value(func)?;
        let f = m
            .functions
            .values()
            .find(|f| f.fn_val_id == fn_id)
            .ok_or_else(|| malformed("missing entry function"))?;
        let export = md_as_str(&m.md_nodes, name)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| malformed("unnamed entry"))?;
        let mut tags = BTreeMap::new();
        let (pairs, tail) = md.tuple(props)?.as_chunks::<2>();
        if !tail.is_empty() {
            return Err(malformed("incomplete shader metadata"));
        }
        for &[id, v] in pairs {
            if tags.insert(md.word(id)?, v).is_some() {
                return Err(malformed("duplicate shader property"));
            }
        }
        let prop = |key| tags.get(&key).copied().flatten();
        if m.shader_stage == ShaderStage::Lib {
            first_library_function.get_or_insert_with(|| f.name.clone());
            let stage = match md.word(prop(8))? {
                7 => RayStage::RayGeneration,
                8 => RayStage::Intersection,
                9 => RayStage::AnyHit,
                10 => RayStage::ClosestHit,
                11 => RayStage::Miss,
                12 => RayStage::Callable,
                15 => {
                    out.work_graph_nodes.push(export);
                    continue;
                }
                _ => return Err(malformed("unsupported library shader kind")),
            };
            let size = |k| {
                if tags.contains_key(&k) {
                    md.word(prop(k))
                } else {
                    Ok(0)
                }
            };
            let bindings = f
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .filter_map(|i| {
                    if let DxilOp::Load { ptr } = &i.op {
                        out.resource_globals.get(ptr).cloned()
                    } else {
                        None
                    }
                })
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let item = RayExport {
                function: f.name.clone(),
                stage,
                payload_size_in_bytes: size(6)?,
                attribute_size_in_bytes: size(7)?,
                bindings,
            };
            if out.exports.insert(export, item).is_some() {
                return Err(malformed("duplicate library export"));
            }
            continue;
        }
        if roots.len() != 1 || f.name != export {
            return Err(malformed("ambiguous mesh entry"));
        }
        let nt = if m.shader_stage == ShaderStage::Ms {
            let &[nt, v, p, topology, bytes] = md.tuple(prop(9))? else {
                return Err(malformed("MS properties"));
            };
            out.max_vertex_count = md.word(v)?;
            out.max_primitive_count = md.word(p)?;
            out.topology = Some(match md.word(topology)? {
                1 => MeshTopology::Line,
                2 => MeshTopology::Triangle,
                _ => return Err(malformed("invalid mesh topology")),
            });
            out.payload_size_in_bytes = md.word(bytes)?;
            if sigs.is_some() {
                let &[_, vs, ps] = md.tuple(sigs)? else {
                    return Err(malformed("MS signatures"));
                };
                out.vertex = md.signatures(vs)?;
                out.primitive = md.signatures(ps)?;
            }
            nt
        } else {
            let &[nt, bytes] = md.tuple(prop(10))? else {
                return Err(malformed("AS properties"));
            };
            out.payload_size_in_bytes = md.word(bytes)?;
            nt
        };
        let &[x, y, z] = md.tuple(nt)? else {
            return Err(malformed("numthreads arity"));
        };
        threads = Some([md.word(x)?, md.word(y)?, md.word(z)?]);
    }
    if let Some(r) = out
        .exports
        .values()
        .find(|e| e.stage == RayStage::RayGeneration)
    {
        m.entry_name.clone_from(&r.function);
    } else if let Some(name) = first_library_function {
        // Core SSA needs a real function even for hit-only libraries.
        // DXR selection still requires resolution against the export table.
        m.entry_name = name;
    }
    m.numthreads = threads;
    m.frontier = Some(out);
    Ok(())
}

/// One top-level field, covering the same contiguous words as a constant GEP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PayloadField {
    pub mask: u16,
    pub words: u32,
}

/// The frontier interpreter addresses aggregates in 32-bit words. Unsupported
/// widths, zero-sized members, cycles and oversized layouts have no encoding.
pub fn payload_words(types: &[LlvmType], ty: usize) -> Option<u32> {
    fn count(types: &[LlvmType], ty: usize, depth: usize) -> Option<u32> {
        let next = depth.checked_sub(1)?;
        let n = match types.get(ty)? {
            LlvmType::Int(32) | LlvmType::Float => 1,
            LlvmType::Vector(n @ 2..=4, elem)
                if matches!(types.get(*elem)?, LlvmType::Int(32) | LlvmType::Float) =>
            {
                *n as u32
            }
            LlvmType::Struct { fields, .. } => fields.iter().try_fold(0u32, |n, t| {
                n.checked_add(count(types, *t, next)?)
                    .filter(|s| *s <= 4096)
            })?,
            LlvmType::Array(n, t) => u32::try_from(*n)
                .ok()?
                .checked_mul(count(types, *t, next)?)?,
            _ => return None,
        };
        (1..=4096).contains(&n).then_some(n)
    }
    count(types, ty, 32)
}

impl DxilModule {
    /// An empty map means the legacy (unqualified) ABI. A present table must
    /// decode completely, including types other than the selected entry.
    pub fn payload_access(&self) -> Option<BTreeMap<usize, Vec<PayloadField>>> {
        let mut result = BTreeMap::new();
        let Some(roots) = self.named_md.get("dx.dxrPayloadAnnotations") else {
            return Some(result);
        };
        let md = Metadata(self);
        let word = |node: Option<usize>| {
            let MdNode::Value { ty, val_id } = self.md_nodes.get(node?)? else {
                return None;
            };
            if !matches!(self.types.get(*ty), Some(LlvmType::Int(32)))
                || self.global_values.get(*val_id)?.ty() != *ty
            {
                return None;
            }
            md.word(node).ok()
        };
        for &root in roots {
            let (&tag, rest) = md.tuple(Some(root)).ok()?.split_first()?;
            let (pairs, tail) = rest.as_chunks::<2>();
            if word(tag)? != 0 || pairs.is_empty() || !tail.is_empty() {
                return None;
            }
            for &[ty, fields] in pairs {
                let MdNode::Value { ty, val_id } = self.md_nodes.get(ty?)? else {
                    return None;
                };
                if !matches!(self.global_values.get(*val_id)?, LlvmValue::Constant {ty: t, val: LlvmConst::Undef} if t==ty)
                {
                    return None;
                }
                let LlvmType::Struct {
                    fields: members, ..
                } = self.types.get(*ty)?
                else {
                    return None;
                };
                payload_words(&self.types, *ty)?;
                let list = md.tuple(fields).ok()?;
                if list.len() != members.len() || result.contains_key(ty) {
                    return None;
                }
                let mut layout = Vec::with_capacity(list.len());
                for (&field, &member) in list.iter().zip(members) {
                    let &[key, mask] = md.tuple(field).ok()? else {
                        return None;
                    };
                    let mask = word(mask)?;
                    // Low two bits of each nibble: read, write. Check all
                    // 32 bits before narrowing, including reserved upper bits.
                    if word(key)? != 0 || mask & !0x3333 != 0 {
                        return None;
                    }
                    layout.push(PayloadField {
                        mask: mask as u16,
                        words: payload_words(&self.types, member)?,
                    });
                }
                result.insert(*ty, layout);
            }
        }
        (!result.is_empty()).then_some(result)
    }

    pub fn has_full_payload_access(&self) -> bool {
        self.payload_access()
            .is_some_and(|table| table.values().flatten().all(|f| f.mask == 0x3333))
    }

    /// DXC commonly uses LLVM's SOH-prefixed MSVC linkage name. A short
    /// HLSL name is accepted only when it selects a unique export.
    pub fn ray_export(&self, name: &str) -> Option<&RayExport> {
        let exports = &self.frontier.as_ref()?.exports;
        if let Some(e) = exports.get(name) {
            return Some(e);
        }
        let mut found = exports.iter().filter(|(s, _)| {
            s.trim_start_matches('\x01')
                .strip_prefix('?')
                .and_then(|s| s.split_once("@@"))
                .is_some_and(|(n, _)| n == name)
        });
        let (_, item) = found.next()?;
        found.next().is_none().then_some(item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_payloads_keep_field_boundaries_and_validate_the_entire_table() {
        let mut m = DxilModule::from_bytes(include_bytes!(
            "../../../passes/tests/fixtures/raw_paths.dxil"
        ))
        .unwrap();
        assert!(m.has_full_payload_access());
        m.types = vec![
            LlvmType::Int(32),
            LlvmType::Vector(3, 0),
            LlvmType::Struct {
                name: None,
                fields: vec![0, 1],
            },
            LlvmType::Struct {
                name: None,
                fields: vec![2, 0],
            },
        ];
        m.global_values = vec![
            LlvmValue::Constant {
                ty: 0,
                val: LlvmConst::Null,
            },
            LlvmValue::Constant {
                ty: 0,
                val: LlvmConst::Int(0x221),
            },
            LlvmValue::Constant {
                ty: 2,
                val: LlvmConst::Undef,
            },
            LlvmValue::Constant {
                ty: 3,
                val: LlvmConst::Undef,
            },
        ];
        let tuple = |items: &[usize]| MdNode::Tuple(items.iter().copied().map(Some).collect());
        m.md_nodes = vec![
            MdNode::Value { ty: 0, val_id: 0 },
            MdNode::Value { ty: 0, val_id: 1 },
            MdNode::Value { ty: 2, val_id: 2 },
            MdNode::Value { ty: 3, val_id: 3 },
            tuple(&[0, 1]),
            tuple(&[4, 4]),
            tuple(&[0, 2, 5, 3, 5]),
        ];
        let key = "dx.dxrPayloadAnnotations".to_string();
        m.named_md.insert(key.clone(), vec![6]);
        let table = m.payload_access().unwrap();
        assert_eq!(table.len(), 2);
        assert_eq!(
            table[&2][1],
            PayloadField {
                mask: 0x221,
                words: 3
            }
        );
        assert_eq!(
            table[&3][0],
            PayloadField {
                mask: 0x221,
                words: 4
            }
        );
        assert!(!m.has_full_payload_access());
        for bad in [
            LlvmType::Half,
            LlvmType::Pointer(0, 0),
            LlvmType::Vector(5, 0),
            LlvmType::Array(0, 0),
            LlvmType::Array(4096, 0),
            LlvmType::Struct {
                name: None,
                fields: vec![1],
            },
        ] {
            let mut invalid = m.clone();
            invalid.types[1] = bad;
            assert!(invalid.payload_access().is_none());
        }
        m.md_nodes[6] = tuple(&[0, 2, 5, 3, 4]);
        assert!(m.payload_access().is_none());
        m.named_md.insert(key, vec![]);
        assert!(m.payload_access().is_none());
    }
}
