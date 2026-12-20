use crate::error::SpirvError;
use flate2::read::GzDecoder;
use rspirv::binary::Parser;
use rspirv::dr::{Loader, Module, Operand};
use rspirv::spirv::{BuiltIn, Decoration, ExecutionMode, ExecutionModel, Op, StorageClass};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use sv_ir::{sha256_hex, ShaderStage};

#[derive(Debug, Clone)]
pub struct SpirvEntryPoint {
    pub func_id: u32,
    pub name: String,
    pub stage: ShaderStage,
    pub local_size: Option<[u32; 3]>,
    pub local_size_ids: Option<[u32; 3]>,
    pub subgroup_size: Option<u32>,
    pub interface_ids: Vec<u32>,
    pub denorm_ftz_16: bool,
    pub denorm_ftz_32: bool,
    pub denorm_preserve_16: bool,
    pub denorm_preserve_32: bool,
    pub signed_zero_inf_nan_preserve_16: bool,
    pub signed_zero_inf_nan_preserve_32: bool,
}

#[derive(Debug, Clone)]
pub enum SpirvType {
    Void,
    Bool,
    Int {
        width: u32,
        signed: bool,
    },
    Float {
        width: u32,
    },
    Vector {
        elem_id: u32,
        count: u32,
    },
    Matrix {
        col_id: u32,
        cols: u32,
    },
    Array {
        elem_id: u32,
        len_const_id: u32,
    },
    RuntimeArray {
        elem_id: u32,
    },
    Struct {
        member_ids: Vec<u32>,
    },
    Pointer {
        storage_class: StorageClass,
        pointee_id: u32,
    },
    Image,
    StorageImage {
        format: rspirv::spirv::ImageFormat,
    },
    Sampler,
    SampledImage {
        image_ty_id: u32,
    },
    Function {
        ret_id: u32,
        param_ids: Vec<u32>,
    },
    Other,
}

#[derive(Debug, Clone)]
pub enum SpirvConst {
    Bool(bool),
    Int {
        value: i64,
        width: u32,
        signed: bool,
        spec_id: Option<u32>,
        is_specialization: bool,
    },
    Float {
        bits: u64,
        width: u32,
        spec_id: Option<u32>,
    },
    Composite(Vec<u32>),
    Null(u32), // type_id
}

#[derive(Debug, Clone, Default)]
pub struct SpirvDecoInfo {
    pub builtin: Option<BuiltIn>,
    pub descriptor_set: Option<u32>,
    pub binding: Option<u32>,
    pub location: Option<u32>,
    pub component: Option<u32>,
    pub index: Option<u32>,
    pub array_stride: Option<u32>,
    pub offset: Option<u32>,
    pub spec_id: Option<u32>,
    pub is_block: bool,
    pub is_buffer_block: bool,
    pub no_contraction: bool,
    pub no_signed_wrap: bool,
    pub relaxed_precision: bool,
    pub non_writable: bool,
    pub non_readable: bool,
}

#[derive(Debug, Clone)]
pub struct SpirvVarInfo {
    pub id: u32,
    pub name: String,
    pub ptr_type_id: u32,
    pub pointee_type_id: u32,
    pub storage_class: StorageClass,
    pub word_offset: Option<u32>,
}

/// Decoded SPIR-V module retaining exact raw instruction word offsets & `OpLine` locations.
pub struct SpirvModuleView {
    pub sha256: String,
    pub module: Module,
    pub entry_points: Vec<SpirvEntryPoint>,
    pub types: BTreeMap<u32, SpirvType>,
    pub constants: BTreeMap<u32, SpirvConst>,
    pub decorations: BTreeMap<u32, SpirvDecoInfo>,
    pub member_decorations: BTreeMap<(u32, u32), SpirvDecoInfo>,
    pub names: BTreeMap<u32, String>,
    pub strings: BTreeMap<u32, String>,
    pub ext_glsl_ids: Vec<u32>,
    pub global_vars: BTreeMap<u32, SpirvVarInfo>,
    /// Exact SPIR-V word offset by result_id (for `sourcemap.json` lookup).
    pub word_offset_by_result_id: BTreeMap<u32, u32>,
    /// Exact SPIR-V word offset for every `(func_id, block_id, inst_idx)` in `module.functions`.
    pub inst_word_offsets: BTreeMap<(u32, u32, usize), u32>,
    /// Active `OpLine` (`file_string`, `line`, `col`) for every `(func_id, block_id, inst_idx)`.
    pub inst_oplines: BTreeMap<(u32, u32, usize), (String, u32, u32)>,
}

impl SpirvModuleView {
    pub fn from_file(path: &Path) -> Result<Self, SpirvError> {
        let raw = std::fs::read(path)?;
        let bytes = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
            let mut dec = GzDecoder::new(&raw[..]);
            let mut out = Vec::new();
            dec.read_to_end(&mut out)?;
            out
        } else {
            raw
        };
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SpirvError> {
        if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
            return Err(SpirvError::Parse(format!(
                "invalid SPIR-V byte length {}",
                bytes.len()
            )));
        }
        let sha256 = sha256_hex(bytes);
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if words[0] != 0x0723_0203 {
            return Err(SpirvError::Parse(format!(
                "bad SPIR-V magic 0x{:08x}",
                words[0]
            )));
        }

        // 1. Scan raw words to capture exact word_offset & OpLine per function/block/instruction!
        let (mut word_offset_by_result_id, inst_word_offsets, inst_oplines) =
            scan_raw_spirv_offsets(&words)?;

        // 2. Parse full DR module via rspirv
        let mut loader = Loader::new();
        {
            let p = Parser::new(bytes, &mut loader);
            p.parse()
                .map_err(|e| SpirvError::Parse(format!("rspirv parse failed: {e:?}")))?;
        }
        let module = loader.module();

        // Populate exact word_offset_by_result_id for every instruction in every function block
        for func in &module.functions {
            let fid = func.def.as_ref().and_then(|d| d.result_id).unwrap_or(0);
            for blk in &func.blocks {
                let bid = blk.label_id().unwrap_or(0);
                let mut raw_idx = 0usize;
                for inst in &blk.instructions {
                    if matches!(inst.class.opcode, Op::Line | Op::NoLine) {
                        continue;
                    }
                    if let (Some(rid), Some(&wo)) =
                        (inst.result_id, inst_word_offsets.get(&(fid, bid, raw_idx)))
                    {
                        word_offset_by_result_id.insert(rid, wo);
                    }
                    raw_idx += 1;
                }
            }
        }

        // 3. Extract metadata, strings, names, decorations, types, constants, entry points
        let mut strings = BTreeMap::new();
        let mut names = BTreeMap::new();
        for inst in &module.debug_string_source {
            if inst.class.opcode == Op::String {
                if let (Some(rid), Some(Operand::LiteralString(s))) =
                    (inst.result_id, inst.operands.first())
                {
                    strings.insert(rid, s.clone());
                }
            }
        }
        for inst in &module.debug_names {
            if inst.class.opcode == Op::Name {
                if let (Some(Operand::IdRef(tid)), Some(Operand::LiteralString(s))) =
                    (inst.operands.first(), inst.operands.get(1))
                {
                    names.insert(*tid, s.clone());
                }
            }
        }

        let mut ext_glsl_ids = Vec::new();
        for inst in &module.ext_inst_imports {
            if inst.class.opcode == Op::ExtInstImport {
                if let (Some(rid), Some(Operand::LiteralString(s))) =
                    (inst.result_id, inst.operands.first())
                {
                    if s == "GLSL.std.450" {
                        ext_glsl_ids.push(rid);
                    }
                }
            }
        }

        let mut decorations: BTreeMap<u32, SpirvDecoInfo> = BTreeMap::new();
        let mut member_decorations: BTreeMap<(u32, u32), SpirvDecoInfo> = BTreeMap::new();
        for inst in &module.annotations {
            match inst.class.opcode {
                Op::Decorate => {
                    if let (Some(Operand::IdRef(target)), Some(Operand::Decoration(deco))) =
                        (inst.operands.first(), inst.operands.get(1))
                    {
                        apply_deco(
                            decorations.entry(*target).or_default(),
                            *deco,
                            &inst.operands[2..],
                        );
                    }
                }
                Op::MemberDecorate => {
                    if let (
                        Some(Operand::IdRef(target)),
                        Some(Operand::LiteralBit32(member)),
                        Some(Operand::Decoration(deco)),
                    ) = (
                        inst.operands.first(),
                        inst.operands.get(1),
                        inst.operands.get(2),
                    ) {
                        apply_deco(
                            member_decorations.entry((*target, *member)).or_default(),
                            *deco,
                            &inst.operands[3..],
                        );
                    }
                }
                _ => {}
            }
        }

        let mut types = BTreeMap::new();
        let mut constants = BTreeMap::new();
        let mut global_vars = BTreeMap::new();

        for inst in &module.types_global_values {
            let Some(rid) = inst.result_id else {
                continue;
            };
            match inst.class.opcode {
                Op::TypeVoid => {
                    types.insert(rid, SpirvType::Void);
                }
                Op::TypeBool => {
                    types.insert(rid, SpirvType::Bool);
                }
                Op::TypeInt => {
                    let w = op_u32(inst.operands.first()).unwrap_or(32);
                    let signed = op_u32(inst.operands.get(1)).unwrap_or(0) != 0;
                    types.insert(rid, SpirvType::Int { width: w, signed });
                }
                Op::TypeFloat => {
                    let w = op_u32(inst.operands.first()).unwrap_or(32);
                    types.insert(rid, SpirvType::Float { width: w });
                }
                Op::TypeVector => {
                    let elem_id = op_id(inst.operands.first()).unwrap_or(0);
                    let count = op_u32(inst.operands.get(1)).unwrap_or(1);
                    types.insert(rid, SpirvType::Vector { elem_id, count });
                }
                Op::TypeMatrix => {
                    let col_id = op_id(inst.operands.first()).unwrap_or(0);
                    let cols = op_u32(inst.operands.get(1)).unwrap_or(1);
                    types.insert(rid, SpirvType::Matrix { col_id, cols });
                }
                Op::TypeArray => {
                    let elem_id = op_id(inst.operands.first()).unwrap_or(0);
                    let len_const_id = op_id(inst.operands.get(1)).unwrap_or(0);
                    types.insert(
                        rid,
                        SpirvType::Array {
                            elem_id,
                            len_const_id,
                        },
                    );
                }
                Op::TypeRuntimeArray => {
                    let elem_id = op_id(inst.operands.first()).unwrap_or(0);
                    types.insert(rid, SpirvType::RuntimeArray { elem_id });
                }
                Op::TypeStruct => {
                    let member_ids = inst
                        .operands
                        .iter()
                        .filter_map(|o| op_id(Some(o)))
                        .collect();
                    types.insert(rid, SpirvType::Struct { member_ids });
                }
                Op::TypePointer => {
                    if let (Some(Operand::StorageClass(sc)), Some(pointee_id)) =
                        (inst.operands.first(), op_id(inst.operands.get(1)))
                    {
                        types.insert(
                            rid,
                            SpirvType::Pointer {
                                storage_class: *sc,
                                pointee_id,
                            },
                        );
                    }
                }
                Op::TypeImage => {
                    let image = match (op_u32(inst.operands.get(5)), inst.operands.get(6)) {
                        (Some(2), Some(Operand::ImageFormat(format))) => {
                            SpirvType::StorageImage { format: *format }
                        }
                        _ => SpirvType::Image,
                    };
                    types.insert(rid, image);
                }
                Op::TypeSampler => {
                    types.insert(rid, SpirvType::Sampler);
                }
                Op::TypeSampledImage => {
                    let image_ty_id = op_id(inst.operands.first()).unwrap_or(0);
                    types.insert(rid, SpirvType::SampledImage { image_ty_id });
                }
                Op::TypeFunction => {
                    let ret_id = op_id(inst.operands.first()).unwrap_or(0);
                    let param_ids = inst.operands[1..]
                        .iter()
                        .filter_map(|o| op_id(Some(o)))
                        .collect();
                    types.insert(rid, SpirvType::Function { ret_id, param_ids });
                }
                Op::ConstantTrue | Op::SpecConstantTrue => {
                    constants.insert(rid, SpirvConst::Bool(true));
                }
                Op::ConstantFalse | Op::SpecConstantFalse => {
                    constants.insert(rid, SpirvConst::Bool(false));
                }
                Op::Constant | Op::SpecConstant => {
                    let spec_id = if inst.class.opcode == Op::SpecConstant {
                        decorations.get(&rid).and_then(|d| d.spec_id)
                    } else {
                        None
                    };
                    if let Some(ty_id) = inst.result_type {
                        match types.get(&ty_id) {
                            Some(SpirvType::Int { width, signed }) => {
                                let raw = op_bits64(inst.operands.first()).unwrap_or(0);
                                let val = if *signed && *width == 32 {
                                    (raw as u32 as i32) as i64
                                } else if *signed && *width == 16 {
                                    (raw as u16 as i16) as i64
                                } else {
                                    raw as i64
                                };
                                constants.insert(
                                    rid,
                                    SpirvConst::Int {
                                        value: val,
                                        width: *width,
                                        signed: *signed,
                                        spec_id,
                                        is_specialization: inst.class.opcode == Op::SpecConstant,
                                    },
                                );
                            }
                            Some(SpirvType::Float { width }) => {
                                let bits = op_bits64(inst.operands.first()).unwrap_or(0);
                                constants.insert(
                                    rid,
                                    SpirvConst::Float {
                                        bits,
                                        width: *width,
                                        spec_id,
                                    },
                                );
                            }
                            _ => {}
                        }
                    }
                }
                Op::ConstantComposite | Op::SpecConstantComposite => {
                    let comps = inst
                        .operands
                        .iter()
                        .filter_map(|o| op_id(Some(o)))
                        .collect();
                    constants.insert(rid, SpirvConst::Composite(comps));
                }
                Op::ConstantNull => {
                    if let Some(ty_id) = inst.result_type {
                        constants.insert(rid, SpirvConst::Null(ty_id));
                    }
                }
                Op::Variable => {
                    if let (Some(ptr_ty_id), Some(Operand::StorageClass(sc))) =
                        (inst.result_type, inst.operands.first())
                    {
                        let pointee_id = match types.get(&ptr_ty_id) {
                            Some(SpirvType::Pointer { pointee_id, .. }) => *pointee_id,
                            _ => 0,
                        };
                        let name = names
                            .get(&rid)
                            .cloned()
                            .unwrap_or_else(|| format!("var_{rid}"));
                        global_vars.insert(
                            rid,
                            SpirvVarInfo {
                                id: rid,
                                name,
                                ptr_type_id: ptr_ty_id,
                                pointee_type_id: pointee_id,
                                storage_class: *sc,
                                word_offset: word_offset_by_result_id.get(&rid).copied(),
                            },
                        );
                    }
                }
                _ => {}
            }
        }

        // Entry points & execution modes
        let mut entry_points = Vec::new();
        for inst in &module.entry_points {
            if inst.class.opcode == Op::EntryPoint {
                let stage = match inst.operands.first() {
                    Some(Operand::ExecutionModel(ExecutionModel::GLCompute)) => ShaderStage::Cs,
                    Some(Operand::ExecutionModel(ExecutionModel::Fragment)) => ShaderStage::Ps,
                    Some(Operand::ExecutionModel(ExecutionModel::Vertex)) => ShaderStage::Vs,
                    Some(Operand::ExecutionModel(ExecutionModel::Geometry)) => ShaderStage::Gs,
                    Some(Operand::ExecutionModel(ExecutionModel::TessellationControl)) => {
                        ShaderStage::Hs
                    }
                    Some(Operand::ExecutionModel(ExecutionModel::TessellationEvaluation)) => {
                        ShaderStage::Ds
                    }
                    _ => ShaderStage::Unknown,
                };
                let func_id = op_id(inst.operands.get(1)).unwrap_or(0);
                let name = match inst.operands.get(2) {
                    Some(Operand::LiteralString(s)) => s.clone(),
                    _ => format!("entry_{func_id}"),
                };
                let interface_ids = inst.operands[3..]
                    .iter()
                    .filter_map(|o| op_id(Some(o)))
                    .collect();
                entry_points.push(SpirvEntryPoint {
                    func_id,
                    name,
                    stage,
                    local_size: None,
                    local_size_ids: None,
                    subgroup_size: None,
                    interface_ids,
                    denorm_ftz_16: false,
                    denorm_ftz_32: false,
                    denorm_preserve_16: false,
                    denorm_preserve_32: false,
                    signed_zero_inf_nan_preserve_16: false,
                    signed_zero_inf_nan_preserve_32: false,
                });
            }
        }

        for inst in &module.execution_modes {
            if inst.class.opcode == Op::ExecutionMode || inst.class.opcode == Op::ExecutionModeId {
                let target_fn = op_id(inst.operands.first()).unwrap_or(0);
                let mode = match inst.operands.get(1) {
                    Some(Operand::ExecutionMode(m)) => *m,
                    _ => continue,
                };
                for ep in &mut entry_points {
                    if ep.func_id != target_fn {
                        continue;
                    }
                    match mode {
                        ExecutionMode::SubgroupSize => {
                            ep.subgroup_size = op_u32(inst.operands.get(2));
                        }
                        ExecutionMode::LocalSize => {
                            let x = op_u32(inst.operands.get(2)).unwrap_or(1);
                            let y = op_u32(inst.operands.get(3)).unwrap_or(1);
                            let z = op_u32(inst.operands.get(4)).unwrap_or(1);
                            ep.local_size = Some([x, y, z]);
                        }
                        ExecutionMode::LocalSizeId => {
                            let xid = op_id(inst.operands.get(2)).unwrap_or(0);
                            let yid = op_id(inst.operands.get(3)).unwrap_or(0);
                            let zid = op_id(inst.operands.get(4)).unwrap_or(0);
                            ep.local_size_ids = Some([xid, yid, zid]);
                            if let (Some(x), Some(y), Some(z)) = (
                                const_u32(&constants, xid),
                                const_u32(&constants, yid),
                                const_u32(&constants, zid),
                            ) {
                                ep.local_size = Some([x, y, z]);
                            }
                        }
                        ExecutionMode::DenormFlushToZero => {
                            match op_u32(inst.operands.get(2)).unwrap_or(32) {
                                16 => ep.denorm_ftz_16 = true,
                                32 => ep.denorm_ftz_32 = true,
                                _ => {}
                            }
                        }
                        ExecutionMode::DenormPreserve => {
                            match op_u32(inst.operands.get(2)).unwrap_or(32) {
                                16 => ep.denorm_preserve_16 = true,
                                32 => ep.denorm_preserve_32 = true,
                                _ => {}
                            }
                        }
                        ExecutionMode::SignedZeroInfNanPreserve => {
                            match op_u32(inst.operands.get(2)).unwrap_or(32) {
                                16 => ep.signed_zero_inf_nan_preserve_16 = true,
                                32 => ep.signed_zero_inf_nan_preserve_32 = true,
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Resolve OpLine file IDs using `strings`
        let mut resolved_oplines = BTreeMap::new();
        for (key, (fid, line, col)) in inst_oplines {
            let fname = strings.get(&fid).cloned().unwrap_or_default();
            resolved_oplines.insert(key, (fname, line, col));
        }

        Ok(Self {
            sha256,
            module,
            entry_points,
            types,
            constants,
            decorations,
            member_decorations,
            names,
            strings,
            ext_glsl_ids,
            global_vars,
            word_offset_by_result_id,
            inst_word_offsets,
            inst_oplines: resolved_oplines,
        })
    }

    /// Bind unambiguous, named scalar and vector FP32 fields only. The
    /// address convention matches LoadResource and the symbolic UBO reader.
    pub fn uniform_bindings(&self) -> BTreeMap<String, String> {
        let mut fields = BTreeMap::new();
        for i in &self.module.debug_names {
            if let (
                Op::MemberName,
                [Operand::IdRef(id), Operand::LiteralBit32(index), Operand::LiteralString(name)],
            ) = (i.class.opcode, i.operands.as_slice())
            {
                fields.insert((*id, *index), name.as_str());
            }
        }
        let mut aliases: BTreeMap<String, Option<String>> = BTreeMap::new();
        for v in self
            .global_vars
            .values()
            .filter(|v| v.storage_class == StorageClass::Uniform)
        {
            let Some(deco) = self.decorations.get(&v.id) else {
                continue;
            };
            let (Some(group), Some(binding)) = (deco.descriptor_set, deco.binding) else {
                continue;
            };
            let mut id = v.pointee_type_id;
            if self.decorations.get(&id).is_some_and(|d| d.is_buffer_block) {
                continue;
            }
            let Some(SpirvType::Struct { member_ids }) = self.types.get(&id) else {
                continue;
            };
            if let [inner] = member_ids.as_slice() {
                if matches!(self.types.get(inner), Some(SpirvType::Struct { .. })) {
                    id = *inner;
                }
            }
            let Some(SpirvType::Struct { member_ids }) = self.types.get(&id) else {
                continue;
            };
            for (i, ty) in member_ids.iter().enumerate() {
                let name = match fields.get(&(id, i as u32)).filter(|n| !n.is_empty()) {
                    Some(name) => *name,
                    None if member_ids.len() == 1 => &v.name,
                    None => continue,
                };
                let alias = format!("ubo_s{group}_b{binding}_{i}");
                let mut bind = |k: String, val: String| {
                    aliases
                        .entry(k)
                        .and_modify(|a| *a = None)
                        .or_insert(Some(val));
                };
                match self.types.get(ty) {
                    Some(SpirvType::Float { width: 32 }) => bind(name.into(), alias),
                    Some(SpirvType::Vector { elem_id, count })
                        if matches!(
                            self.types.get(elem_id),
                            Some(SpirvType::Float { width: 32 })
                        ) =>
                    {
                        for (c, suffix) in "xyzw".chars().take(*count as usize).enumerate() {
                            bind(format!("{name}.{suffix}"), format!("{alias}_c{c}"));
                        }
                    }
                    _ => {}
                }
            }
        }
        aliases
            .into_iter()
            .filter_map(|(k, v)| Some((k, v?)))
            .collect()
    }

    pub fn select_entry(&self, entry_name: Option<&str>) -> Result<&SpirvEntryPoint, SpirvError> {
        if let Some(name) = entry_name {
            if let Some(ep) = self.entry_points.iter().find(|e| e.name == name) {
                return Ok(ep);
            }
            Err(SpirvError::EntryNotFound(name.to_string()))
        } else if self.entry_points.len() > 1 {
            Err(SpirvError::EntryNotFound(
                "multiple entry points; specify --entry".into(),
            ))
        } else {
            self.entry_points
                .first()
                .ok_or_else(|| SpirvError::EntryNotFound("no OpEntryPoint in module".into()))
        }
    }

    pub fn const_u64(&self, id: u32) -> Option<u64> {
        const_u32(&self.constants, id).map(u64::from)
    }

    /// Only an ordinary positive integer constant fixes a storage extent at module load time.
    pub fn fixed_array_length(&self, id: u32) -> Option<u64> {
        match self.constants.get(&id)? {
            SpirvConst::Int {
                value,
                is_specialization: false,
                ..
            } if *value > 0 => Some(*value as u64),
            _ => None,
        }
    }

    pub fn type_byte_size(&self, ty_id: u32) -> Option<u64> {
        let mut visiting = Vec::new();
        self.type_byte_size_inner(ty_id, &mut visiting)
    }

    fn type_byte_size_inner(&self, ty_id: u32, visiting: &mut Vec<u32>) -> Option<u64> {
        const MAX_TYPE_DEPTH: usize = 64;
        if visiting.len() >= MAX_TYPE_DEPTH || visiting.contains(&ty_id) {
            return None;
        }
        visiting.push(ty_id);
        let result = match self.types.get(&ty_id) {
            Some(SpirvType::Void) => Some(0),
            Some(SpirvType::Bool) => Some(4),
            Some(SpirvType::Int { width, .. } | SpirvType::Float { width }) => {
                Some(u64::from(*width).div_ceil(8))
            }
            Some(SpirvType::Vector { elem_id, count }) => self
                .type_byte_size_inner(*elem_id, visiting)
                .and_then(|s| s.checked_mul(u64::from(*count))),
            Some(SpirvType::Matrix { col_id, cols }) => self
                .type_byte_size_inner(*col_id, visiting)
                .and_then(|s| s.checked_mul(u64::from(*cols))),
            Some(SpirvType::Array {
                elem_id,
                len_const_id,
            }) => self.fixed_array_length(*len_const_id).and_then(|n| {
                let element_size = self.type_byte_size_inner(*elem_id, visiting)?;
                if let Some(stride) = self.decorations.get(&ty_id).and_then(|d| d.array_stride) {
                    let stride = u64::from(stride);
                    if stride < element_size {
                        return None;
                    }
                    stride.checked_mul(n)
                } else {
                    element_size.checked_mul(n)
                }
            }),
            Some(SpirvType::Struct { member_ids }) => {
                let mut total = Some(0u64);
                for (idx, mid) in member_ids.iter().enumerate() {
                    let Some(cur) = total else {
                        break;
                    };
                    let Some(sz) = self.type_byte_size_inner(*mid, visiting) else {
                        total = None;
                        break;
                    };
                    total = if let Some(off) = self
                        .member_decorations
                        .get(&(ty_id, idx as u32))
                        .and_then(|d| d.offset)
                    {
                        u64::from(off).checked_add(sz).map(|end| cur.max(end))
                    } else {
                        cur.checked_add(sz)
                    };
                }
                total
            }
            _ => None,
        };
        visiting.pop();
        result
    }
}

fn const_u32(constants: &BTreeMap<u32, SpirvConst>, id: u32) -> Option<u32> {
    match constants.get(&id) {
        Some(SpirvConst::Int {
            value,
            width: 32,
            is_specialization: false,
            ..
        }) => u32::try_from(*value).ok(),
        _ => None,
    }
}

pub fn op_id(op: Option<&Operand>) -> Option<u32> {
    match op {
        Some(Operand::IdRef(id) | Operand::IdScope(id) | Operand::IdMemorySemantics(id)) => {
            Some(*id)
        }
        _ => None,
    }
}

pub fn op_u32(op: Option<&Operand>) -> Option<u32> {
    match op {
        Some(Operand::LiteralBit32(v)) | Some(Operand::LiteralExtInstInteger(v)) => Some(*v),
        _ => None,
    }
}

pub fn op_bits64(op: Option<&Operand>) -> Option<u64> {
    match op {
        Some(Operand::LiteralBit32(v)) => Some(u64::from(*v)),
        Some(Operand::LiteralBit64(v)) => Some(*v),
        _ => None,
    }
}

fn apply_deco(info: &mut SpirvDecoInfo, deco: Decoration, extra: &[Operand]) {
    match deco {
        Decoration::BuiltIn => {
            if let Some(Operand::BuiltIn(bi)) = extra.first() {
                info.builtin = Some(*bi);
            }
        }
        Decoration::DescriptorSet => info.descriptor_set = op_u32(extra.first()),
        Decoration::Binding => info.binding = op_u32(extra.first()),
        Decoration::Location => info.location = op_u32(extra.first()),
        Decoration::Component => info.component = op_u32(extra.first()),
        Decoration::Index => info.index = op_u32(extra.first()),
        Decoration::ArrayStride => info.array_stride = op_u32(extra.first()),
        Decoration::Offset => info.offset = op_u32(extra.first()),
        Decoration::SpecId => info.spec_id = op_u32(extra.first()),
        Decoration::Block => info.is_block = true,
        Decoration::BufferBlock => info.is_buffer_block = true,
        Decoration::NoContraction => info.no_contraction = true,
        Decoration::NoSignedWrap => info.no_signed_wrap = true,
        Decoration::RelaxedPrecision => info.relaxed_precision = true,
        Decoration::NonWritable => info.non_writable = true,
        Decoration::NonReadable => info.non_readable = true,
        _ => {}
    }
}

#[allow(clippy::type_complexity)]
fn scan_raw_spirv_offsets(
    words: &[u32],
) -> Result<
    (
        BTreeMap<u32, u32>,
        BTreeMap<(u32, u32, usize), u32>,
        BTreeMap<(u32, u32, usize), (u32, u32, u32)>,
    ),
    SpirvError,
> {
    let mut by_rid = BTreeMap::new();
    let mut by_inst = BTreeMap::new();
    let mut by_opline = BTreeMap::new();

    let mut pos = 5usize;
    let mut cur_func: Option<u32> = None;
    let mut cur_block: Option<u32> = None;
    let mut inst_idx: usize = 0;
    let mut cur_line: Option<(u32, u32, u32)> = None;

    const OP_LINE: u16 = 8;
    const OP_NO_LINE: u16 = 317;
    const OP_FUNCTION: u16 = 54;
    const OP_FUNCTION_END: u16 = 56;
    const OP_LABEL: u16 = 248;
    const OP_FUNCTION_PARAMETER: u16 = 55;
    const OP_VARIABLE: u16 = 59;

    while pos < words.len() {
        let header = words[pos];
        let wc = (header >> 16) as usize;
        let opcode = (header & 0xffff) as u16;
        if wc == 0 || pos + wc > words.len() {
            return Err(SpirvError::Parse(format!(
                "truncated SPIR-V instruction at word offset {pos}"
            )));
        }

        if opcode == OP_LINE && wc >= 4 {
            cur_line = Some((words[pos + 1], words[pos + 2], words[pos + 3]));
            pos += wc;
            continue;
        }
        if opcode == OP_NO_LINE {
            cur_line = None;
            pos += wc;
            continue;
        }
        if opcode == OP_FUNCTION && wc >= 5 {
            cur_func = Some(words[pos + 2]);
            cur_block = None;
            by_rid.insert(words[pos + 2], pos as u32);
            pos += wc;
            continue;
        }
        if opcode == OP_FUNCTION_END {
            cur_func = None;
            cur_block = None;
            cur_line = None;
            pos += wc;
            continue;
        }
        if opcode == OP_LABEL && wc >= 2 {
            cur_block = Some(words[pos + 1]);
            inst_idx = 0;
            by_rid.insert(words[pos + 1], pos as u32);
            pos += wc;
            continue;
        }

        if let (Some(fid), Some(bid)) = (cur_func, cur_block) {
            // Note: rspirv puts OpLine/OpNoLine inside block.instructions OR attaches them;
            // we match non-OpLine/OpNoLine instructions inside blocks (skipping OpFunctionParameter which lives in function.parameters).
            if opcode != OP_FUNCTION_PARAMETER {
                by_inst.insert((fid, bid, inst_idx), pos as u32);
                if let Some(l) = cur_line {
                    by_opline.insert((fid, bid, inst_idx), l);
                }
                inst_idx += 1;
            }
        } else if opcode == OP_VARIABLE && wc >= 4 {
            by_rid.insert(words[pos + 2], pos as u32);
        }

        pos += wc;
    }

    Ok((by_rid, by_inst, by_opline))
}
