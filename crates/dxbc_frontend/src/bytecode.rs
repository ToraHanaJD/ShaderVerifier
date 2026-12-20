use crate::error::DxbcError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use sv_ir::ShaderStage;

/// Official D3D10/D3D11 SM4/SM5 operand register file types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DxbcOperandType {
    Temp,                          // 0: r#
    Input,                         // 1: v#
    Output,                        // 2: o#
    IndexableTemp,                 // 3: x#
    Immediate32,                   // 4: l(...)
    Immediate64,                   // 5: d(...)
    Sampler,                       // 6: s#
    Resource,                      // 7: t#
    ConstantBuffer,                // 8: cb#[#]
    ImmediateConstantBuffer,       // 9: icb[#]
    Label,                         // 10
    InputPrimitiveId,              // 11
    OutputDepth,                   // 12
    Null,                          // 13
    Rasterizer,                    // 14
    OutputCoverageMask,            // 15
    Stream,                        // 16
    FunctionBody,                  // 17
    FunctionTable,                 // 18
    Interface,                     // 19
    FunctionInput,                 // 20
    FunctionOutput,                // 21
    OutputControlPointId,          // 22
    InputForkInstanceId,           // 23
    InputJoinInstanceId,           // 24
    InputControlPoint,             // 25
    OutputControlPoint,            // 26
    InputPatchConstant,            // 27
    InputDomainPoint,              // 28
    ThisPointer,                   // 29
    UnorderedAccessView,           // 30: u#
    ThreadGroupSharedMemory,       // 31: g#
    InputThreadId,                 // 32: vThreadID (SV_DispatchThreadID)
    InputThreadGroupId,            // 33: vThreadGroupID (SV_GroupID)
    InputThreadIdInGroup,          // 34: vThreadIDInGroup (SV_GroupThreadID)
    InputCoverageMask,             // 35: vCoverage
    InputThreadIdInGroupFlattened, // 36: vThreadIDInGroupFlattened (SV_GroupIndex)
    InputGsInstanceId,             // 37
    OutputDepthGreaterEqual,       // 38
    OutputDepthLessEqual,          // 39
    CycleCounter,                  // 40
    Unknown(u8),
}

impl DxbcOperandType {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Temp,
            1 => Self::Input,
            2 => Self::Output,
            3 => Self::IndexableTemp,
            4 => Self::Immediate32,
            5 => Self::Immediate64,
            6 => Self::Sampler,
            7 => Self::Resource,
            8 => Self::ConstantBuffer,
            9 => Self::ImmediateConstantBuffer,
            10 => Self::Label,
            11 => Self::InputPrimitiveId,
            12 => Self::OutputDepth,
            13 => Self::Null,
            14 => Self::Rasterizer,
            15 => Self::OutputCoverageMask,
            16 => Self::Stream,
            17 => Self::FunctionBody,
            18 => Self::FunctionTable,
            19 => Self::Interface,
            20 => Self::FunctionInput,
            21 => Self::FunctionOutput,
            22 => Self::OutputControlPointId,
            23 => Self::InputForkInstanceId,
            24 => Self::InputJoinInstanceId,
            25 => Self::InputControlPoint,
            26 => Self::OutputControlPoint,
            27 => Self::InputPatchConstant,
            28 => Self::InputDomainPoint,
            29 => Self::ThisPointer,
            30 => Self::UnorderedAccessView,
            31 => Self::ThreadGroupSharedMemory,
            32 => Self::InputThreadId,
            33 => Self::InputThreadGroupId,
            34 => Self::InputThreadIdInGroup,
            35 => Self::InputCoverageMask,
            36 => Self::InputThreadIdInGroupFlattened,
            37 => Self::InputGsInstanceId,
            38 => Self::OutputDepthGreaterEqual,
            39 => Self::OutputDepthLessEqual,
            40 => Self::CycleCounter,
            other => Self::Unknown(other),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DxbcIndex {
    Imm32(u32),
    Imm64(u64),
    Relative(Box<DxbcOperand>),
    Imm32PlusRelative(u32, Box<DxbcOperand>),
    Imm64PlusRelative(u64, Box<DxbcOperand>),
}

impl DxbcIndex {
    pub fn as_imm_u32(&self) -> Option<u32> {
        match self {
            DxbcIndex::Imm32(v) => Some(*v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SelectionMode {
    None,
    Mask(u8),
    Swizzle([u8; 4]),
    Select1(u8),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DxbcOperand {
    pub op_type: DxbcOperandType,
    pub num_components: u8,
    pub selection: SelectionMode,
    pub indices: Vec<DxbcIndex>,
    pub imm32: Vec<u32>,
    pub neg: bool,
    pub abs: bool,
    pub min_precision: u8,
}

impl DxbcOperand {
    pub fn write_mask(&self) -> u8 {
        match self.selection {
            SelectionMode::Mask(m) => m & 0xF,
            SelectionMode::Select1(c) => 1u8 << (c.min(3)),
            SelectionMode::Swizzle(_) | SelectionMode::None => {
                if self.num_components <= 1 {
                    0x1
                } else {
                    0xF
                }
            }
        }
    }

    pub fn swizzle_lane(&self, lane: usize) -> usize {
        match self.selection {
            SelectionMode::Swizzle(s) => usize::from(s[lane.min(3)] & 3),
            SelectionMode::Select1(c) => usize::from(c & 3),
            SelectionMode::Mask(_) | SelectionMode::None => lane.min(3),
        }
    }

    pub fn reg_index(&self) -> Option<u32> {
        self.indices.first().and_then(DxbcIndex::as_imm_u32)
    }

    pub fn second_index(&self) -> Option<u32> {
        self.indices.get(1).and_then(DxbcIndex::as_imm_u32)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DxbcInstruction {
    pub index: usize,
    pub word_offset: usize,
    pub opcode: u16,
    pub name: String,
    pub raw_token: u32,
    pub saturate: bool,
    pub test_nonzero: bool,
    pub precise_mask: u8,
    pub sync_flags: u8,
    pub operands: Vec<DxbcOperand>,
    pub extra_words: Vec<u32>,
    pub has_min_precision: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DxbcTgsmDecl {
    pub slot: u32,
    pub stride: Option<u32>,
    pub count_or_bytes: u32,
}

impl DxbcTgsmDecl {
    pub fn total_bytes(&self) -> u64 {
        match self.stride {
            Some(s) => u64::from(s) * u64::from(self.count_or_bytes),
            None => u64::from(self.count_or_bytes),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DxbcBytecode {
    pub stage: ShaderStage,
    pub shader_model: String,
    pub major: u8,
    pub minor: u8,
    pub token_count: usize,
    pub token_sha256: String,
    pub refactoring_allowed: bool,
    pub global_flags: u32,
    pub num_temps: u32,
    pub num_threads: Option<[u32; 3]>,
    pub tgsm: BTreeMap<u32, DxbcTgsmDecl>,
    pub srv_strides: BTreeMap<u32, u32>,
    pub uav_strides: BTreeMap<u32, u32>,
    pub pos_input_reg: Option<(u32, u8)>,
    pub icb: Vec<[u32; 4]>,
    pub has_indexable_temps: bool,
    pub has_min_precision: bool,
    pub instructions: Vec<DxbcInstruction>,
}

pub fn opcode_name(op: u16) -> &'static str {
    match op {
        0 => "add",
        1 => "and",
        2 => "break",
        3 => "breakc",
        4 => "call",
        5 => "callc",
        6 => "case",
        7 => "continue",
        8 => "continuec",
        9 => "cut",
        10 => "default",
        11 => "deriv_rtx",
        12 => "deriv_rty",
        13 => "discard",
        14 => "div",
        15 => "dp2",
        16 => "dp3",
        17 => "dp4",
        18 => "else",
        19 => "emit",
        20 => "emitThenCut",
        21 => "endif",
        22 => "endloop",
        23 => "endswitch",
        24 => "eq",
        25 => "exp",
        26 => "frc",
        27 => "ftoi",
        28 => "ftou",
        29 => "ge",
        30 => "iadd",
        31 => "if",
        32 => "ieq",
        33 => "ige",
        34 => "ilt",
        35 => "imad",
        36 => "imax",
        37 => "imin",
        38 => "imul",
        39 => "ine",
        40 => "ineg",
        41 => "ishl",
        42 => "ishr",
        43 => "itof",
        44 => "label",
        45 => "ld",
        46 => "ld_ms",
        47 => "log",
        48 => "loop",
        49 => "lt",
        50 => "mad",
        51 => "min",
        52 => "max",
        53 => "customdata",
        54 => "mov",
        55 => "movc",
        56 => "mul",
        57 => "ne",
        58 => "nop",
        59 => "not",
        60 => "or",
        61 => "resinfo",
        62 => "ret",
        63 => "retc",
        64 => "round_ne",
        65 => "round_ni",
        66 => "round_pi",
        67 => "round_z",
        68 => "rsq",
        69 => "sample",
        70 => "sample_c",
        71 => "sample_c_lz",
        72 => "sample_l",
        73 => "sample_d",
        74 => "sample_b",
        75 => "sqrt",
        76 => "switch",
        77 => "sincos",
        78 => "udiv",
        79 => "ult",
        80 => "uge",
        81 => "umul",
        82 => "umad",
        83 => "umax",
        84 => "umin",
        85 => "ushr",
        86 => "utof",
        87 => "xor",
        88 => "dcl_resource",
        89 => "dcl_constantbuffer",
        90 => "dcl_sampler",
        91 => "dcl_indexRange",
        92 => "dcl_gs_output_topology",
        93 => "dcl_gs_input_primitive",
        94 => "dcl_max_output_vertex_count",
        95 => "dcl_input",
        96 => "dcl_input_sgv",
        97 => "dcl_input_siv",
        98 => "dcl_input_ps",
        99 => "dcl_input_ps_sgv",
        100 => "dcl_input_ps_siv",
        101 => "dcl_output",
        102 => "dcl_output_sgv",
        103 => "dcl_output_siv",
        104 => "dcl_temps",
        105 => "dcl_indexableTemp",
        106 => "dcl_globalFlags",
        122 => "deriv_rtx_coarse",
        123 => "deriv_rtx_fine",
        124 => "deriv_rty_coarse",
        125 => "deriv_rty_fine",
        129 => "rcp",
        130 => "f32tof16",
        131 => "f16tof32",
        134 => "countbits",
        135 => "firstbit_hi",
        136 => "firstbit_lo",
        137 => "firstbit_shi",
        138 => "ubfe",
        139 => "ibfe",
        140 => "bfi",
        141 => "bfrev",
        142 => "swapc",
        155 => "dcl_thread_group",
        156 => "dcl_uav_typed",
        157 => "dcl_uav_raw",
        158 => "dcl_uav_structured",
        159 => "dcl_tgsm_raw",
        160 => "dcl_tgsm_structured",
        161 => "dcl_resource_raw",
        162 => "dcl_resource_structured",
        163 => "ld_uav_typed",
        164 => "store_uav_typed",
        165 => "ld_raw",
        166 => "store_raw",
        167 => "ld_structured",
        168 => "store_structured",
        169 => "atomic_and",
        170 => "atomic_or",
        171 => "atomic_xor",
        172 => "atomic_cmp_store",
        173 => "atomic_iadd",
        174 => "atomic_imax",
        175 => "atomic_imin",
        176 => "atomic_umax",
        177 => "atomic_umin",
        178 => "imm_atomic_alloc",
        179 => "imm_atomic_consume",
        180 => "imm_atomic_iadd",
        181 => "imm_atomic_and",
        182 => "imm_atomic_or",
        183 => "imm_atomic_xor",
        184 => "imm_atomic_exch",
        185 => "imm_atomic_cmp_exch",
        186 => "imm_atomic_imax",
        187 => "imm_atomic_imin",
        188 => "imm_atomic_umax",
        189 => "imm_atomic_umin",
        190 => "sync",
        _ => "unknown",
    }
}

pub fn is_declaration_opcode(op: u16) -> bool {
    matches!(op, 88..=107 | 147..=162)
}

pub fn is_atomic_opcode(op: u16) -> bool {
    matches!(op, 169..=189)
}

fn parse_operand(
    words: &[u32],
    pos: &mut usize,
    end: usize,
    depth: usize,
) -> Result<DxbcOperand, DxbcError> {
    if depth > 4 {
        return Err(DxbcError::Bytecode(
            "operand relative-index nesting > 4".into(),
        ));
    }
    let tok = *words
        .get(*pos)
        .filter(|_| *pos < end)
        .ok_or_else(|| DxbcError::Bytecode(format!("truncated operand token at word {}", *pos)))?;
    *pos += 1;

    let num_comp_code = (tok & 0x3) as u8;
    let num_components = match num_comp_code {
        0 => 0,
        1 => 1,
        2 => 4,
        _ => {
            return Err(DxbcError::Bytecode(
                "unsupported N-component operand".into(),
            ))
        }
    };
    let selection = if num_comp_code == 2 {
        match (tok >> 2) & 0x3 {
            0 => SelectionMode::Mask(((tok >> 4) & 0xF) as u8),
            1 => SelectionMode::Swizzle([
                ((tok >> 4) & 0x3) as u8,
                ((tok >> 6) & 0x3) as u8,
                ((tok >> 8) & 0x3) as u8,
                ((tok >> 10) & 0x3) as u8,
            ]),
            2 => SelectionMode::Select1(((tok >> 4) & 0x3) as u8),
            _ => {
                return Err(DxbcError::Bytecode(
                    "reserved component selection mode".into(),
                ))
            }
        }
    } else {
        SelectionMode::None
    };

    let op_type = DxbcOperandType::from_u8(((tok >> 12) & 0xFF) as u8);
    let idx_dim = ((tok >> 20) & 0x3) as usize;
    let mut extended = (tok & 0x8000_0000) != 0;

    let mut neg = false;
    let mut abs = false;
    let mut min_precision = 0u8;
    let mut ext_guard = 0usize;
    while extended {
        ext_guard += 1;
        if ext_guard > 8 {
            return Err(DxbcError::Bytecode(
                "too many chained extended operand tokens".into(),
            ));
        }
        let ext = *words
            .get(*pos)
            .filter(|_| *pos < end)
            .ok_or_else(|| DxbcError::Bytecode("truncated extended operand token".into()))?;
        *pos += 1;
        let ext_type = ext & 0x3F;
        if ext_type == 1 {
            neg = ((ext >> 6) & 1) != 0;
            abs = ((ext >> 7) & 1) != 0;
            min_precision = ((ext >> 14) & 0x7) as u8;
        }
        extended = (ext & 0x8000_0000) != 0;
    }

    let mut imm32 = Vec::new();
    let mut indices = Vec::new();

    match op_type {
        DxbcOperandType::Immediate32 => {
            let count = if num_comp_code == 2 { 4usize } else { 1usize };
            if *pos + count > end {
                return Err(DxbcError::Bytecode(
                    "truncated Immediate32 operand payload".into(),
                ));
            }
            for _ in 0..count {
                imm32.push(words[*pos]);
                *pos += 1;
            }
        }
        DxbcOperandType::Immediate64 => {
            let count = if num_comp_code == 2 { 8usize } else { 2usize };
            if *pos + count > end {
                return Err(DxbcError::Bytecode(
                    "truncated Immediate64 operand payload".into(),
                ));
            }
            for _ in 0..count {
                imm32.push(words[*pos]);
                *pos += 1;
            }
        }
        _ => {
            for d in 0..idx_dim {
                let rep = (tok >> (22 + 3 * d)) & 0x7;
                match rep {
                    0 => {
                        let v = *words
                            .get(*pos)
                            .filter(|_| *pos < end)
                            .ok_or_else(|| DxbcError::Bytecode("truncated imm32 index".into()))?;
                        *pos += 1;
                        indices.push(DxbcIndex::Imm32(v));
                    }
                    1 => {
                        if *pos + 2 > end {
                            return Err(DxbcError::Bytecode("truncated imm64 index".into()));
                        }
                        let lo = u64::from(words[*pos]);
                        let hi = u64::from(words[*pos + 1]);
                        *pos += 2;
                        indices.push(DxbcIndex::Imm64(lo | (hi << 32)));
                    }
                    2 => {
                        let rel = parse_operand(words, pos, end, depth + 1)?;
                        indices.push(DxbcIndex::Relative(Box::new(rel)));
                    }
                    3 => {
                        let v = *words.get(*pos).filter(|_| *pos < end).ok_or_else(|| {
                            DxbcError::Bytecode("truncated imm32+rel index".into())
                        })?;
                        *pos += 1;
                        let rel = parse_operand(words, pos, end, depth + 1)?;
                        indices.push(DxbcIndex::Imm32PlusRelative(v, Box::new(rel)));
                    }
                    4 => {
                        if *pos + 2 > end {
                            return Err(DxbcError::Bytecode("truncated imm64+rel index".into()));
                        }
                        let lo = u64::from(words[*pos]);
                        let hi = u64::from(words[*pos + 1]);
                        *pos += 2;
                        let rel = parse_operand(words, pos, end, depth + 1)?;
                        indices.push(DxbcIndex::Imm64PlusRelative(lo | (hi << 32), Box::new(rel)));
                    }
                    _ => {
                        return Err(DxbcError::Bytecode(format!(
                            "unsupported operand index representation {rep}"
                        )));
                    }
                }
            }
        }
    }

    Ok(DxbcOperand {
        op_type,
        num_components,
        selection,
        indices,
        imm32,
        neg,
        abs,
        min_precision,
    })
}

pub fn parse_dxbc_bytecode(payload: &[u8]) -> Result<DxbcBytecode, DxbcError> {
    if payload.len() < 8 || !payload.len().is_multiple_of(4) {
        return Err(DxbcError::Bytecode(format!(
            "SHDR/SHEX chunk length {} invalid (must be >= 8 and 4-byte aligned)",
            payload.len()
        )));
    }
    let word_count = payload.len() / 4;
    let mut words = Vec::with_capacity(word_count);
    for &chunk in payload.as_chunks::<4>().0 {
        words.push(u32::from_le_bytes(chunk));
    }
    let ver = words[0];
    let declared_words = words[1] as usize;
    if declared_words < 2 || declared_words != words.len() {
        return Err(DxbcError::Bytecode(format!(
            "SHDR/SHEX declared token count {declared_words} != payload DWORD count {}",
            words.len()
        )));
    }
    let minor = (ver & 0xF) as u8;
    let major = ((ver >> 4) & 0xF) as u8;
    if !matches!(major, 4 | 5) || minor > 1 {
        return Err(DxbcError::Bytecode(format!(
            "unsupported SM version {major}.{minor} (expected 4.x or 5.x)"
        )));
    }
    let prog_type = (ver >> 16) & 0xFFFF;
    let (stage, stage_str) = match prog_type {
        0 => (ShaderStage::Ps, "ps"),
        1 => (ShaderStage::Vs, "vs"),
        2 => (ShaderStage::Gs, "gs"),
        3 => (ShaderStage::Hs, "hs"),
        4 => (ShaderStage::Ds, "ds"),
        5 => (ShaderStage::Cs, "cs"),
        _ => {
            return Err(DxbcError::Bytecode(format!(
                "unsupported DXBC program type {prog_type}"
            )));
        }
    };
    let shader_model = format!("{stage_str}_{major}_{minor}");
    let token_sha256 = hex::encode(Sha256::digest(payload));

    let mut pos = 2usize;
    let mut instructions = Vec::new();
    let mut control = Vec::<u16>::new();
    let mut refactoring_allowed = false;
    let mut global_flags = 0u32;
    let mut num_temps = 0u32;
    let mut num_threads = None;
    let mut tgsm = BTreeMap::new();
    let mut srv_strides = BTreeMap::new();
    let mut uav_strides = BTreeMap::new();
    let mut pos_input_reg = None;
    let mut icb = Vec::new();
    let mut has_indexable_temps = false;
    let mut has_min_precision = false;

    while pos < words.len() {
        let word_offset = pos;
        let tok = words[pos];
        let opcode = (tok & 0x7FF) as u16;
        if opcode >= 235 || matches!(opcode, 107 | 112 | 209 | 218) {
            return Err(DxbcError::Bytecode(format!(
                "invalid SM4/5 opcode {opcode}"
            )));
        }
        if opcode == 53 {
            // D3D10_SB_OPCODE_CUSTOMDATA
            let custom_class = (tok >> 11) & 0x1F_FFFF;
            if pos + 2 > words.len() {
                return Err(DxbcError::Bytecode(format!(
                    "truncated CUSTOMDATA length at word {pos}"
                )));
            }
            let clen = words[pos + 1] as usize;
            if clen < 2 || pos.checked_add(clen).is_none_or(|e| e > words.len()) {
                return Err(DxbcError::Bytecode(format!(
                    "invalid CUSTOMDATA length {clen} at word {pos} (total {})",
                    words.len()
                )));
            }
            if custom_class == 3 {
                // DCL_IMMEDIATE_CONSTANT_BUFFER
                let data = &words[pos + 2..pos + clen];
                if !data.len().is_multiple_of(4) {
                    return Err(DxbcError::Bytecode(
                        "partial immediate constant-buffer row".into(),
                    ));
                }
                icb.extend_from_slice(data.as_chunks::<4>().0);
            }
            pos += clen;
            continue;
        }

        let inst_len = ((tok >> 24) & 0x7F) as usize;
        if inst_len == 0 || pos.checked_add(inst_len).is_none_or(|e| e > words.len()) {
            return Err(DxbcError::Bytecode(format!(
                "invalid instruction length {inst_len} for opcode {opcode} at word {pos} (total {})",
                words.len()
            )));
        }
        let inst_end = pos + inst_len;
        let mut cursor = pos + 1;

        // Walk chained extended opcode tokens
        let mut extended = (tok & 0x8000_0000) != 0;
        let mut ext_guard = 0usize;
        while extended {
            ext_guard += 1;
            if ext_guard > 8 || cursor >= inst_end {
                return Err(DxbcError::Bytecode(format!(
                    "invalid extended opcode chain at word {pos}"
                )));
            }
            let ext = words[cursor];
            cursor += 1;
            extended = (ext & 0x8000_0000) != 0;
        }

        let saturate = ((tok >> 13) & 1) != 0;
        let test_nonzero = ((tok >> 18) & 1) != 0;
        let precise_mask = ((tok >> 19) & 0xF) as u8;
        let sync_flags = ((tok >> 11) & 0xF) as u8;

        let mut operands = Vec::new();
        let mut extra_words = Vec::new();
        let mut inst_min_prec = false;

        match opcode {
            106 => {
                // dcl_globalFlags
                global_flags = (tok >> 11) & 0x1FFF;
                refactoring_allowed = (global_flags & 1) != 0;
                if (global_flags & 0x10) != 0 {
                    has_min_precision = true;
                    inst_min_prec = true;
                }
            }
            104 => {
                // dcl_temps N
                if inst_end - cursor != 1 {
                    return Err(DxbcError::Bytecode("invalid dcl_temps length".into()));
                }
                num_temps = words[cursor];
                if num_temps > 4096 {
                    return Err(DxbcError::Bytecode(
                        "temporary register count exceeds SM4/5 limit".into(),
                    ));
                }
                extra_words.push(num_temps);
            }
            105 => {
                // dcl_indexableTemp
                has_indexable_temps = true;
                extra_words.extend_from_slice(&words[cursor..inst_end]);
            }
            155 => {
                // dcl_thread_group x, y, z
                let dims: [u32; 3] = words[cursor..inst_end].try_into().map_err(|_| {
                    DxbcError::Bytecode("invalid thread-group declaration length".into())
                })?;
                if dims.contains(&0)
                    || dims[2] > 64
                    || dims
                        .into_iter()
                        .try_fold(1u32, u32::checked_mul)
                        .is_none_or(|n| n > 1024)
                {
                    return Err(DxbcError::Bytecode(
                        "invalid thread-group dimensions".into(),
                    ));
                }
                num_threads = Some(dims);
                extra_words.extend_from_slice(&dims);
            }
            159 => {
                // dcl_tgsm_raw g#, byte_count
                let op = parse_operand(&words, &mut cursor, inst_end, 0)?;
                let bytes = *words
                    .get(cursor)
                    .filter(|_| cursor < inst_end)
                    .ok_or_else(|| DxbcError::Bytecode("dcl_tgsm_raw missing byte_count".into()))?;
                if inst_end - cursor != 1 || bytes == 0 || bytes > 32768 || !bytes.is_multiple_of(4)
                {
                    return Err(DxbcError::Bytecode("invalid raw shared-memory size".into()));
                }
                if let Some(slot) = op.reg_index() {
                    tgsm.insert(
                        slot,
                        DxbcTgsmDecl {
                            slot,
                            stride: None,
                            count_or_bytes: bytes,
                        },
                    );
                }
                operands.push(op);
                extra_words.push(bytes);
            }
            160 => {
                // dcl_tgsm_structured g#, stride, count
                let op = parse_operand(&words, &mut cursor, inst_end, 0)?;
                if inst_end - cursor != 2 {
                    return Err(DxbcError::Bytecode(
                        "dcl_tgsm_structured missing stride/count".into(),
                    ));
                }
                let stride = words[cursor];
                let count = words[cursor + 1];
                if stride == 0
                    || !stride.is_multiple_of(4)
                    || stride
                        .checked_mul(count)
                        .is_none_or(|n| n == 0 || n > 32768)
                {
                    return Err(DxbcError::Bytecode("invalid TGSM structured size".into()));
                }
                if let Some(slot) = op.reg_index() {
                    tgsm.insert(
                        slot,
                        DxbcTgsmDecl {
                            slot,
                            stride: Some(stride),
                            count_or_bytes: count,
                        },
                    );
                }
                operands.push(op);
                extra_words.extend_from_slice(&[stride, count]);
            }
            158 => {
                // dcl_uav_structured u#, stride
                let op = parse_operand(&words, &mut cursor, inst_end, 0)?;
                let stride = *words[cursor..inst_end]
                    .first()
                    .filter(|&&n| n > 0 && n <= 2048 && n.is_multiple_of(4))
                    .ok_or_else(|| {
                        DxbcError::Bytecode("missing or invalid structured resource stride".into())
                    })?;
                if let Some(slot) = op.reg_index() {
                    uav_strides.insert(slot, stride);
                }
                operands.push(op);
                extra_words.push(stride);
            }
            162 => {
                // dcl_resource_structured t#, stride
                let op = parse_operand(&words, &mut cursor, inst_end, 0)?;
                let stride = *words[cursor..inst_end]
                    .first()
                    .filter(|&&n| n > 0 && n <= 2048 && n.is_multiple_of(4))
                    .ok_or_else(|| {
                        DxbcError::Bytecode("missing or invalid structured resource stride".into())
                    })?;
                if let Some(slot) = op.reg_index() {
                    srv_strides.insert(slot, stride);
                }
                operands.push(op);
                extra_words.push(stride);
            }
            88 | 156 => {
                // dcl_resource / dcl_uav_typed: 1 operand + return type token
                let op = parse_operand(&words, &mut cursor, inst_end, 0)?;
                if op.min_precision != 0 {
                    inst_min_prec = true;
                }
                operands.push(op);
                extra_words.extend_from_slice(&words[cursor..inst_end]);
            }
            96 | 97 | 99 | 100 | 102 | 103 => {
                // dcl_input*_sgv / siv, dcl_output*_sgv / siv: 1 operand + sysval word
                let op = parse_operand(&words, &mut cursor, inst_end, 0)?;
                let sysval = *words[cursor..inst_end]
                    .first()
                    .ok_or_else(|| DxbcError::Bytecode("missing system value token".into()))?;
                if opcode == 100 && sysval == 1 {
                    // SV_Position in PS
                    if let Some(reg) = op.reg_index() {
                        pos_input_reg = Some((reg, op.write_mask()));
                    }
                }
                if op.min_precision != 0 {
                    inst_min_prec = true;
                }
                operands.push(op);
                extra_words.extend_from_slice(&words[cursor..inst_end]);
            }
            89 | 90 | 95 | 98 | 101 | 157 | 161 => {
                // Single-operand declarations (cb, sampler, input, output, raw srv/uav)
                {
                    let op = parse_operand(&words, &mut cursor, inst_end, 0)?;
                    if op.min_precision != 0 {
                        inst_min_prec = true;
                    }
                    operands.push(op);
                }
                if cursor < inst_end {
                    extra_words.extend_from_slice(&words[cursor..inst_end]);
                }
            }
            op if is_declaration_opcode(op) => {
                extra_words.extend_from_slice(&words[cursor..inst_end]);
            }
            _ => {
                while cursor < inst_end {
                    let op = parse_operand(&words, &mut cursor, inst_end, 0)?;
                    if op.min_precision != 0 {
                        inst_min_prec = true;
                    }
                    operands.push(op);
                }
            }
        }

        // Validate the executable opcodes consumed by symbolic execution before lowering.
        match opcode {
            31 | 48 | 76 => {
                if control.len() >= 64 {
                    return Err(DxbcError::Bytecode(
                        "control nesting exceeds shader limit".into(),
                    ));
                }
                control.push(opcode);
            }
            18 if control.last() == Some(&31) => {
                control.pop();
                control.push(18);
            }
            21 if matches!(control.last(), Some(31 | 18)) => {
                control.pop();
            }
            22 if control.last() == Some(&48) => {
                control.pop();
            }
            23 if control.last() == Some(&76) => {
                control.pop();
            }
            18 | 21..=23 => return Err(DxbcError::Bytecode("unmatched control delimiter".into())),
            _ => {}
        }
        let arity = match opcode {
            2 | 7 | 18 | 21..=23 | 48 | 58 | 62 | 190 => Some(0),
            3 | 8 | 13 | 31 | 63 | 76 => Some(1),
            11
            | 12
            | 25..=28
            | 40
            | 43
            | 47
            | 54
            | 59
            | 64..=68
            | 75
            | 86
            | 122..=125
            | 129..=131
            | 134..=137
            | 141 => Some(2),
            0
            | 1
            | 14..=17
            | 24
            | 29
            | 30
            | 32..=34
            | 36
            | 37
            | 39
            | 41
            | 42
            | 45
            | 49
            | 51
            | 52
            | 56
            | 57
            | 60
            | 77
            | 79
            | 80
            | 83..=85
            | 87
            | 163..=166 => Some(3),
            35 | 38 | 50 | 55 | 69 | 78 | 81 | 82 | 138 | 139 | 167 | 168 => Some(4),
            70..=72 | 74 | 140 | 142 => Some(5),
            73 => Some(6),
            _ => None,
        };
        if arity.is_some_and(|n| operands.len() != n) {
            return Err(DxbcError::Bytecode(format!(
                "invalid operand count for {} at word {pos}",
                opcode_name(opcode)
            )));
        }
        if inst_min_prec {
            has_min_precision = true;
        }
        instructions.push(DxbcInstruction {
            index: instructions.len(),
            word_offset,
            opcode,
            name: opcode_name(opcode).to_string(),
            raw_token: tok,
            saturate,
            test_nonzero,
            precise_mask,
            sync_flags,
            operands,
            extra_words,
            has_min_precision: inst_min_prec,
        });
        pos = inst_end;
    }

    if !control.is_empty() {
        return Err(DxbcError::Bytecode(
            "unterminated structured control flow".into(),
        ));
    }
    Ok(DxbcBytecode {
        stage,
        shader_model,
        major,
        minor,
        token_count: words.len(),
        token_sha256,
        refactoring_allowed,
        global_flags,
        num_temps,
        num_threads,
        tgsm,
        srv_strides,
        uav_strides,
        pos_input_reg,
        icb,
        has_indexable_temps,
        has_min_precision,
        instructions,
    })
}
