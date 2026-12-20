use crate::container::{parse_dxil_container, DxilContainer, DxilSigElement};
use crate::error::DxilError;
use sv_ir::ShaderStage;
mod frontier;
pub use frontier::{payload_words, PayloadField};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

// ---------------------------------------------------------------------------
// Pure-Rust LLVM 3.7 Bitstream Reader
// ---------------------------------------------------------------------------

fn malformed(reason: &str) -> DxilError {
    DxilError::Bitcode(reason.into())
}

fn required(ops: &[u64], index: usize) -> Result<u64, DxilError> {
    ops.get(index)
        .copied()
        .ok_or_else(|| malformed("truncated record operand"))
}

fn advance(value: usize, count: usize) -> Result<usize, DxilError> {
    value
        .checked_add(count)
        .ok_or_else(|| malformed("bitcode offset overflow"))
}

struct BitCursor<'a> {
    data: &'a [u8],
    bit_pos: usize,
    limit: usize,
}

impl<'a> BitCursor<'a> {
    fn new(data: &'a [u8]) -> Result<Self, DxilError> {
        Ok(Self {
            data,
            bit_pos: 0,
            limit: data
                .len()
                .checked_mul(8)
                .ok_or_else(|| malformed("bit length overflow"))?,
        })
    }

    fn read_bits(&mut self, n: u32) -> Result<u64, DxilError> {
        if n > 64 || advance(self.bit_pos, n as usize)? > self.limit {
            return Err(malformed("bit field exceeds enclosing block"));
        }
        let mut value = 0u64;
        let mut shift = 0;
        while shift < n {
            let offset = self.bit_pos % 8;
            let take = (n - shift).min(8 - offset as u32);
            let byte = *self
                .data
                .get(self.bit_pos / 8)
                .ok_or_else(|| malformed("truncated bit field"))?;
            let part = (byte >> offset) & ((1u16 << take) - 1) as u8;
            value |= u64::from(part) << shift;
            self.bit_pos += take as usize; // bounded by the checked end above
            shift += take;
        }
        Ok(value)
    }

    fn read_vbr(&mut self, width: u32) -> Result<u64, DxilError> {
        if !(2..=32).contains(&width) {
            return Err(malformed("invalid VBR width"));
        }
        let continuation = 1u64 << (width - 1);
        let mut result = 0;
        let mut shift = 0;
        loop {
            let chunk = self.read_bits(width)?;
            let payload = chunk & (continuation - 1);
            if shift >= 64 || payload > u64::MAX >> shift {
                return Err(malformed("VBR overflow"));
            }
            result |= payload << shift;
            if chunk & continuation == 0 {
                return Ok(result);
            }
            shift += width - 1;
        }
    }

    fn count(&mut self, width: u32) -> Result<usize, DxilError> {
        usize::try_from(self.read_vbr(width)?).map_err(|_| malformed("count exceeds address space"))
    }

    fn align_32(&mut self) -> Result<(), DxilError> {
        self.bit_pos = advance(self.bit_pos, (32 - self.bit_pos % 32) % 32)?;
        if self.bit_pos > self.limit {
            return Err(malformed("truncated block padding"));
        }
        Ok(())
    }

    fn subblock_end(&mut self) -> Result<usize, DxilError> {
        self.align_32()?;
        let words = self.read_bits(32)? as usize;
        let bits = words
            .checked_mul(32)
            .ok_or_else(|| malformed("block length overflow"))?;
        let end = advance(self.bit_pos, bits)?;
        if end > self.limit {
            return Err(malformed("subblock exceeds enclosing block"));
        }
        Ok(end)
    }

    fn read_bytes_aligned(&mut self, size: usize) -> Result<Vec<u8>, DxilError> {
        self.align_32()?;
        let start = self.bit_pos / 8;
        let end = advance(start, size)?;
        self.bit_pos = end
            .checked_mul(8)
            .filter(|&p| p <= self.limit)
            .ok_or_else(|| malformed("truncated blob"))?;
        let out = self
            .data
            .get(start..end)
            .ok_or_else(|| malformed("truncated blob"))?
            .to_vec();
        self.align_32()?;
        Ok(out)
    }
}

fn decode_char6(v: u64) -> u8 {
    match v as u8 {
        0..=25 => b'a' + (v as u8),
        26..=51 => b'A' + (v as u8 - 26),
        52..=61 => b'0' + (v as u8 - 52),
        62 => b'.',
        63 => b'_',
        _ => b'?',
    }
}

fn decode_signed_vbr(v: u64) -> i64 {
    if (v & 1) == 0 {
        (v >> 1) as i64
    } else if v != 1 {
        -((v >> 1) as i64)
    } else {
        i64::MIN
    }
}

#[derive(Debug, Clone)]
enum AbbrevOp {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Array(Box<AbbrevOp>),
    Char6,
    Blob,
}

#[derive(Debug, Clone)]
struct Abbrev {
    ops: Vec<AbbrevOp>,
}

#[derive(Debug, Clone)]
struct BitcodeRecord {
    code: u64,
    ops: Vec<u64>,
    blob: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
struct BitcodeBlock {
    id: u32,
    records: Vec<BitcodeRecord>,
    subblocks: Vec<BitcodeBlock>,
}

fn read_scalar_encoding(cur: &mut BitCursor, enc: u64) -> Result<AbbrevOp, DxilError> {
    match enc {
        1 => {
            let width = cur.read_vbr(5)?;
            if width == 0 {
                return Ok(AbbrevOp::Literal(0));
            }
            if !(1..=64).contains(&width) {
                return Err(malformed("invalid fixed abbreviation width"));
            }
            Ok(AbbrevOp::Fixed(width as u32))
        }
        2 => {
            let width = cur.read_vbr(5)?;
            if width == 0 {
                return Ok(AbbrevOp::Literal(0));
            }
            if !(2..=32).contains(&width) {
                return Err(malformed("invalid VBR abbreviation width"));
            }
            Ok(AbbrevOp::Vbr(width as u32))
        }
        4 => Ok(AbbrevOp::Char6),
        _ => Err(malformed("invalid scalar abbreviation")),
    }
}

fn read_define_abbrev(cur: &mut BitCursor) -> Result<Abbrev, DxilError> {
    let count = cur.count(5)?;
    if count == 0 || count > (cur.limit - cur.bit_pos) / 4 {
        return Err(malformed("invalid abbreviation length"));
    }
    let mut ops = Vec::new();
    ops.try_reserve(count)
        .map_err(|e| DxilError::Bitcode(e.to_string()))?;
    let mut remaining = count;
    while remaining > 0 {
        remaining -= 1;
        if cur.read_bits(1)? == 1 {
            ops.push(AbbrevOp::Literal(cur.read_vbr(8)?));
            continue;
        }
        let enc = cur.read_bits(3)?;
        let op = match enc {
            3 if remaining == 1 && cur.read_bits(1)? == 0 => {
                remaining -= 1;
                let enc = cur.read_bits(3)?;
                AbbrevOp::Array(Box::new(read_scalar_encoding(cur, enc)?))
            }
            5 if remaining == 0 => AbbrevOp::Blob,
            other => read_scalar_encoding(cur, other)?,
        };
        ops.push(op);
    }
    Ok(Abbrev { ops })
}

fn eval_abbrev_scalar(cur: &mut BitCursor, op: &AbbrevOp) -> Result<u64, DxilError> {
    match op {
        AbbrevOp::Literal(v) => Ok(*v),
        AbbrevOp::Fixed(w) => cur.read_bits(*w),
        AbbrevOp::Vbr(w) => cur.read_vbr(*w),
        AbbrevOp::Char6 => Ok(u64::from(decode_char6(cur.read_bits(6)?))),
        _ => Err(DxilError::Bitcode("unexpected non-scalar abbrev op".into())),
    }
}

fn read_abbrev_record(cur: &mut BitCursor, abbrev: &Abbrev) -> Result<BitcodeRecord, DxilError> {
    let mut vals = Vec::new();
    let mut blob = None;
    for op in &abbrev.ops {
        match op {
            AbbrevOp::Array(elem) => {
                let len = cur.count(6)?;
                let bits = match **elem {
                    AbbrevOp::Fixed(w) | AbbrevOp::Vbr(w) => w as usize,
                    AbbrevOp::Char6 => 6,
                    _ => return Err(malformed("invalid array element encoding")),
                };
                if len > (cur.limit - cur.bit_pos) / bits {
                    return Err(malformed("truncated abbreviation array"));
                }
                vals.try_reserve(len)
                    .map_err(|e| DxilError::Bitcode(e.to_string()))?;
                for _ in 0..len {
                    vals.push(eval_abbrev_scalar(cur, elem)?);
                }
            }
            AbbrevOp::Blob => {
                let len = cur.count(6)?;
                blob = Some(cur.read_bytes_aligned(len)?);
            }
            other => {
                vals.push(eval_abbrev_scalar(cur, other)?);
            }
        }
    }
    let mut fields = vals.into_iter();
    let code = fields
        .next()
        .ok_or_else(|| malformed("missing abbreviated record code"))?;
    let ops = fields.collect();
    Ok(BitcodeRecord { code, ops, blob })
}

fn parse_block(
    cur: &mut BitCursor,
    block_id: u32,
    abbrev_width: u32,
    end_bit: usize,
    depth: usize,
    blockinfo: &mut BTreeMap<u32, Vec<Abbrev>>,
) -> Result<BitcodeBlock, DxilError> {
    if depth > 64 || !(2..=32).contains(&abbrev_width) {
        return Err(malformed("invalid block nesting or code width"));
    }
    let parent_limit = std::mem::replace(&mut cur.limit, end_bit);
    let mut abbrevs: Vec<Abbrev> = blockinfo.get(&block_id).cloned().unwrap_or_default();
    let mut records = Vec::new();
    let mut subblocks = Vec::new();
    let mut current_bi_bid: Option<u32> = None;

    loop {
        let entry_id = cur.read_bits(abbrev_width)? as u32;
        match entry_id {
            0 => {
                // END_BLOCK
                cur.align_32()?;
                if cur.bit_pos != end_bit {
                    return Err(malformed("END_BLOCK length mismatch"));
                }
                break;
            }
            1 => {
                // ENTER_SUBBLOCK
                let sub_id = cur.read_vbr(8)? as u32;
                let sub_aw = u32::try_from(cur.read_vbr(4)?)
                    .map_err(|_| malformed("invalid block code width"))?;
                let sub_end = cur.subblock_end()?;
                let sub = parse_block(cur, sub_id, sub_aw, sub_end, depth + 1, blockinfo)?;
                cur.bit_pos = sub_end;
                subblocks.push(sub);
            }
            2 => {
                // DEFINE_ABBREV
                let ab = read_define_abbrev(cur)?;
                if block_id == 0 {
                    if let Some(target_bid) = current_bi_bid {
                        blockinfo.entry(target_bid).or_default().push(ab);
                    }
                } else {
                    abbrevs.push(ab);
                }
            }
            3 => {
                // UNABBREV_RECORD
                let code = cur.read_vbr(6)?;
                let n = cur.count(6)?;
                if n > end_bit.saturating_sub(cur.bit_pos) / 6 {
                    return Err(DxilError::Bitcode("truncated operands".into()));
                }
                let mut ops = Vec::new();
                ops.try_reserve(n)
                    .map_err(|e| DxilError::Bitcode(e.to_string()))?;
                for _ in 0..n {
                    ops.push(cur.read_vbr(6)?);
                }
                if block_id == 0 && code == 1 {
                    // BLOCKINFO SETBID
                    current_bi_bid = ops.first().map(|&x| x as u32);
                }
                records.push(BitcodeRecord {
                    code,
                    ops,
                    blob: None,
                });
            }
            id => {
                let idx = (id - 4) as usize;
                let ab = abbrevs.get(idx).ok_or_else(|| {
                    DxilError::Bitcode(format!(
                        "undefined abbrev id {id} in block {block_id} (have {})",
                        abbrevs.len()
                    ))
                })?;
                let rec = read_abbrev_record(cur, ab)?;
                if block_id == 0 && rec.code == 1 {
                    current_bi_bid = rec.ops.first().map(|&x| x as u32);
                }
                records.push(rec);
            }
        }
    }

    cur.limit = parent_limit;
    Ok(BitcodeBlock {
        id: block_id,
        records,
        subblocks,
    })
}

fn parse_bitstream(bc: &[u8]) -> Result<Vec<BitcodeBlock>, DxilError> {
    if !bc.starts_with(b"BC\xc0\xde") {
        return Err(DxilError::Bitcode(
            "invalid LLVM bitcode magic (expected BC\\xc0\\xde)".into(),
        ));
    }
    let mut cur = BitCursor::new(bc)?;
    cur.bit_pos = 32;
    let mut blockinfo = BTreeMap::new();
    let mut top_blocks = Vec::new();
    while cur.bit_pos < cur.limit {
        let entry_id = cur.read_bits(2)?;
        if entry_id == 1 {
            let sub_id = cur.read_vbr(8)? as u32;
            let sub_aw = u32::try_from(cur.read_vbr(4)?)
                .map_err(|_| malformed("invalid block code width"))?;
            let sub_end = cur.subblock_end()?;
            let blk = parse_block(&mut cur, sub_id, sub_aw, sub_end, 0, &mut blockinfo)?;
            top_blocks.push(blk);
        } else {
            return Err(malformed("unexpected top-level bitcode entry"));
        }
    }
    Ok(top_blocks)
}

// ---------------------------------------------------------------------------
// Decoded DXIL / LLVM 3.7 Module Model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlvmType {
    Void,
    Half,
    Float,
    Double,
    Label,
    Metadata,
    Int(u32),
    Pointer(usize, u32),
    Array(u64, usize),
    Vector(u64, usize),
    Struct {
        name: Option<String>,
        fields: Vec<usize>,
    },
    Function {
        ret: usize,
        params: Vec<usize>,
        is_vararg: bool,
    },
    Opaque,
}

#[derive(Debug, Clone)]
pub enum LlvmConst {
    Null,
    Undef,
    Int(i64),
    FloatBits(u64),
    Aggregate(Vec<usize>),
    Bytes(Vec<u8>),
    Data(Vec<u64>),
    CeCast { opcode: u32, src: usize },
    CeGep { ptr: usize, indices: Vec<usize> },
    Expr,
}

#[derive(Debug, Clone)]
pub enum LlvmValue {
    Global {
        name: String,
        ty: usize,
        is_constant: bool,
        /// Module value ID. GLOBALVAR encodes it plus one, with zero for declarations.
        initializer: Option<usize>,
    },
    Function {
        name: String,
        fn_ty: usize,
        ptr_ty: usize,
        is_proto: bool,
    },
    Constant {
        ty: usize,
        val: LlvmConst,
    },
    Param {
        name: String,
        ty: usize,
        index: usize,
    },
    Inst {
        name: String,
        ty: usize,
    },
    ForwardRef {
        ty: usize,
    },
}

impl LlvmValue {
    pub fn ty(&self) -> usize {
        match self {
            LlvmValue::Global { ty, .. }
            | LlvmValue::Constant { ty, .. }
            | LlvmValue::Param { ty, .. }
            | LlvmValue::Inst { ty, .. }
            | LlvmValue::ForwardRef { ty } => *ty,
            LlvmValue::Function { ptr_ty, .. } => *ptr_ty,
        }
    }
}

#[derive(Debug, Clone)]
pub enum MdNode {
    Null,
    Str(String),
    Value {
        ty: usize,
        val_id: usize,
    },
    Tuple(Vec<Option<usize>>), // 0-based indices into md_nodes
    Location {
        line: u32,
        col: u32,
        scope: Option<usize>,
    },
    Other,
}

#[derive(Debug, Clone)]
pub enum DxilOp {
    BinOp {
        opcode: u32,
        is_fp: bool,
        flags: u32,
        lhs: usize,
        rhs: usize,
    },
    Cast {
        cast_op: u32,
        src: usize,
        dst_ty: usize,
    },
    Cmp {
        is_fp: bool,
        pred: u32,
        lhs: usize,
        rhs: usize,
    },
    Select {
        cond: usize,
        true_val: usize,
        false_val: usize,
    },
    ExtractVal {
        agg: usize,
        indices: Vec<u32>,
    },
    InsertVal {
        agg: usize,
        val: usize,
        indices: Vec<u32>,
    },
    ExtractElt {
        vec: usize,
        idx: usize,
    },
    InsertElt {
        vec: usize,
        val: usize,
        idx: usize,
    },
    ShuffleVec {
        v1: usize,
        v2: usize,
        mask: usize,
    },
    Phi {
        ty: usize,
        incomings: Vec<(usize, usize)>,
    }, // (val_id, pred_bb_idx)
    Alloca {
        elem_ty: usize,
    },
    Load {
        ptr: usize,
    },
    Store {
        ptr: usize,
        val: usize,
    },
    Gep {
        ptr: usize,
        indices: Vec<usize>,
    },
    AtomicAccess {
        ptr: usize,
        store: Option<usize>,
        ordering: u32,
        volatile: bool,
        scope: u32,
    },
    Fence {
        ordering: u32,
        synchscope: u32,
    },
    AtomicRmw {
        ptr: usize,
        val: usize,
        operation: u32,
        is_volatile: bool,
        ordering: u32,
    },
    CmpXchg {
        ptr: usize,
        cmp: usize,
        new_val: usize,
        is_volatile: bool,
        success_ord: u32,
        failure_ord: u32,
        weak: bool,
    },
    Call {
        callee_id: usize,
        callee_name: String,
        dx_op_id: Option<u32>,
        args: Vec<usize>,
    },
    Ret {
        val: Option<usize>,
    },
    Br {
        target_bb: usize,
    },
    CondBr {
        cond: usize,
        true_bb: usize,
        false_bb: usize,
    },
    Switch {
        cond: usize,
        default_bb: usize,
        cases: Vec<(i64, usize)>,
    },
    Unreachable,
    Other {
        record_code: u64,
        ops: Vec<u64>,
    },
}

#[derive(Debug, Clone)]
pub struct DxilInst {
    pub val_id: Option<usize>,
    pub result_ty: usize,
    pub op: DxilOp,
    pub debug_loc: Option<(u32, u32)>,
}

#[derive(Debug, Clone)]
pub struct DxilBlock {
    pub index: usize,
    pub name: String,
    pub instructions: Vec<DxilInst>,
}

#[derive(Debug, Clone)]
pub struct DxilFunction {
    pub name: String,
    pub fn_val_id: usize,
    pub ret_ty: usize,
    pub param_tys: Vec<usize>,
    pub local_values: Vec<LlvmValue>,
    pub blocks: Vec<DxilBlock>,
}

#[derive(Debug, Clone)]
pub struct DxilResourceBinding {
    pub resource_class: String, // "SRV" | "UAV" | "CBV" | "Sampler"
    pub local_id: u32,
    pub name: String,
    pub space: u32,
    pub lower_bound: u32,
    pub range_size: u32,
    pub shape_kind: u32,
    pub structured_stride: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxilEntrySigLayout {
    pub sig_id: u32,
    pub semantic_name: String,
    pub semantic_indices: Vec<u32>,
    pub rows: u32,
    pub cols: u32,
    pub interp_mode: u32,
    pub start_row: i32,
    pub start_col: i32,
}

#[derive(Debug, Clone)]
pub struct DxilModule {
    pub frontier: Option<sv_ir::FrontierMetadata>,
    pub container: DxilContainer,
    pub entry_name: String,
    pub shader_stage: ShaderStage,
    pub shader_model: String,
    pub numthreads: Option<[u32; 3]>,
    pub types: Vec<LlvmType>,
    pub global_values: Vec<LlvmValue>,
    pub md_nodes: Vec<MdNode>,
    pub named_md: BTreeMap<String, Vec<usize>>,
    pub resources: Vec<DxilResourceBinding>,
    pub entry_input_sig: BTreeMap<u32, DxilEntrySigLayout>,
    pub entry_output_sig: BTreeMap<u32, DxilEntrySigLayout>,
    pub functions: BTreeMap<String, DxilFunction>,
}

impl DxilResourceBinding {
    /// Stable binding identity shared by reflection, Core SSA and DXIL execution.
    pub fn static_resource_id(&self) -> String {
        format!(
            "dx_{}_s{}_r{}_id{}",
            self.resource_class.to_ascii_lowercase(),
            self.space,
            self.lower_bound,
            self.local_id
        )
    }

    pub fn resource_kind(&self) -> u32 {
        match self.resource_class.as_str() {
            "CBV" => 13,
            "Sampler" => 14,
            _ => self.shape_kind,
        }
    }
}

impl DxilFunction {
    pub fn annotation_kind(&self, args: &[usize]) -> Option<u32> {
        Some(self.annotation_words(args)?[0] & 0xff)
    }

    /// Keep the UAV bit and the full layout word (stride or typed format).
    pub fn annotation_words(&self, args: &[usize]) -> Option<[u32; 2]> {
        let LlvmValue::Constant {
            val: LlvmConst::Aggregate(fields),
            ..
        } = self.local_values.get(*args.get(2)?)?
        else {
            return None;
        };
        let &[a, b] = fields.as_slice() else {
            return None;
        };
        let word = |id: usize| match self.local_values.get(id)? {
            LlvmValue::Constant {
                val: LlvmConst::Int(v),
                ..
            } => Some(*v as u32),
            LlvmValue::Constant {
                val: LlvmConst::Null,
                ..
            } => Some(0),
            _ => None,
        };
        Some([word(a)?, word(b)?])
    }

    /// Propagate the heap namespace through fully resolved SSA joins.
    /// A mixed static/dynamic handle or mixed heap join remains unresolved.
    pub fn heap_handles(&self, types: &[LlvmType]) -> BTreeMap<usize, bool> {
        let mut handles = BTreeMap::new();
        loop {
            let before = handles.len();
            for inst in self.blocks.iter().flat_map(|b| &b.instructions) {
                let Some(id) = inst.val_id else { continue };
                let tag = match &inst.op {
                    DxilOp::Call {
                        dx_op_id: Some(218),
                        args,
                        ..
                    } => self.heap_flags(types, args).map(|f| f.0),
                    DxilOp::Call {
                        dx_op_id: Some(216),
                        args,
                        ..
                    } => args.get(1).and_then(|v| handles.get(v)).copied(),
                    DxilOp::Select {
                        true_val,
                        false_val,
                        ..
                    } => handles
                        .get(true_val)
                        .filter(|t| Some(*t) == handles.get(false_val))
                        .copied(),
                    DxilOp::Phi { incomings, .. } => incomings
                        .first()
                        .and_then(|(v, _)| handles.get(v))
                        .filter(|t| incomings.iter().all(|(v, _)| handles.get(v) == Some(*t)))
                        .copied(),
                    _ => None,
                };
                if let Some(tag) = tag {
                    handles.insert(id, tag);
                }
            }
            if before == handles.len() {
                return handles;
            }
        }
    }

    pub fn heap_flags(&self, types: &[LlvmType], args: &[usize]) -> Option<(bool, bool)> {
        let &[_, index, sampler, non_uniform] = args else {
            return None;
        };
        if !matches!(
            types.get(self.local_values.get(index)?.ty()),
            Some(LlvmType::Int(32))
        ) {
            return None;
        }
        let flag = |v: usize| {
            let value = self.local_values.get(v)?;
            if !matches!(types.get(value.ty()), Some(LlvmType::Int(1))) {
                return None;
            }
            match value {
                LlvmValue::Constant {
                    val: LlvmConst::Int(1 | -1),
                    ..
                } => Some(true),
                LlvmValue::Constant {
                    val: LlvmConst::Null | LlvmConst::Int(0),
                    ..
                } => Some(false),
                _ => None,
            }
        };
        Some((flag(sampler)?, flag(non_uniform)?))
    }
}

impl DxilModule {
    /// Fixed WaveSize only. A ranged or ambiguous declaration cannot be reduced
    /// to the preferred width when checking device support.
    pub fn declared_wave_size(&self) -> Result<Option<u32>, DxilError> {
        let mut fixed = None;
        for &id in self.named_md.get("dx.entryPoints").into_iter().flatten() {
            let props = md_as_tuple(&self.md_nodes, Some(id))
                .and_then(|e| e.get(4))
                .copied()
                .flatten();
            let Some(id) = props else { continue };
            let props = md_as_tuple(&self.md_nodes, Some(id))
                .ok_or_else(|| malformed("invalid entry properties"))?;
            let value = |id| {
                md_as_int(&self.md_nodes, &self.global_values, id)
                    .and_then(|v| u32::try_from(v).ok())
            };
            for &[tag, data] in props.as_chunks::<2>().0 {
                let Some(tag @ (11 | 23)) = value(tag) else {
                    continue;
                };
                let fields = md_as_tuple(&self.md_nodes, data)
                    .ok_or_else(|| malformed("invalid WaveSize metadata"))?;
                let width = match (tag, fields) {
                    (11, [n]) => value(*n),
                    (23, [min, max, _]) if value(*max) == Some(0) || value(*max) == value(*min) => {
                        value(*min)
                    }
                    _ => None,
                }
                .filter(|w| *w >= 4 && w.is_power_of_two())
                .ok_or_else(|| malformed("unresolved or ranged WaveSize"))?;
                if fixed.replace(width).is_some_and(|n| n != width) {
                    return Err(malformed("multiple entry WaveSize requirements"));
                }
            }
        }
        Ok(fixed)
    }

    /// Resolve the physical binding named by either SM6 handle encoding.
    pub fn resource_for_handle(
        &self,
        func: &DxilFunction,
        opcode: u32,
        args: &[usize],
    ) -> Option<&DxilResourceBinding> {
        let word = |id: usize| match func.local_values.get(id)? {
            LlvmValue::Constant {
                val: LlvmConst::Int(v),
                ..
            } => u32::try_from(*v).ok(),
            LlvmValue::Constant {
                val: LlvmConst::Null,
                ..
            } => Some(0),
            _ => None,
        };
        let class_name = |id| match id {
            0 => Some("SRV"),
            1 => Some("UAV"),
            2 => Some("CBV"),
            3 => Some("Sampler"),
            _ => None,
        };
        if opcode == 57 {
            let class = class_name(word(*args.get(1)?)?)?;
            let id = word(*args.get(2)?)?;
            return self
                .resources
                .iter()
                .find(|r| r.resource_class == class && r.local_id == id);
        }
        if opcode != 217 {
            return None;
        }
        let binding = func.local_values.get(*args.get(1)?)?;
        let (lo, hi, space, cls) = match binding {
            LlvmValue::Constant {
                val: LlvmConst::Aggregate(v),
                ..
            } => {
                let &[lo, hi, space, cls] = v.as_slice() else {
                    return None;
                };
                (word(lo)?, word(hi)?, word(space)?, word(cls)?)
            }
            LlvmValue::Constant {
                val: LlvmConst::Null,
                ..
            } => (0, 0, 0, 0),
            _ => return None,
        };
        let class = class_name(cls)?;
        self.resources.iter().find(|r| {
            r.resource_class == class
                && r.space == space
                && r.lower_bound == lo
                && (if r.range_size == u32::MAX {
                    Some(u32::MAX)
                } else {
                    r.range_size.checked_sub(1).and_then(|n| lo.checked_add(n))
                }) == Some(hi)
        })
    }

    pub fn from_file(path: &Path) -> Result<Self, DxilError> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DxilError> {
        let container = parse_dxil_container(bytes)?;
        let top = parse_bitstream(&container.bitcode)?;
        let mod_blk = top
            .iter()
            .find(|b| b.id == 8)
            .ok_or_else(|| DxilError::Bitcode("missing LLVM MODULE_BLOCK (8)".into()))?;
        decode_module_block(container, mod_blk)
    }

    pub fn entry_function(&self) -> Option<&DxilFunction> {
        self.functions
            .get(&self.entry_name)
            .or_else(|| self.functions.values().next())
    }

    pub fn input_signature(&self) -> &[DxilSigElement] {
        &self.container.input_signature
    }

    pub fn output_signature(&self) -> &[DxilSigElement] {
        &self.container.output_signature
    }

    /// Canonicalize pixel inputs independently of resource bindings.
    pub fn canonicalize_ps_view(
        &self,
        canonical_in_map: &BTreeMap<(String, u32), u32>,
    ) -> DxilModule {
        let mut cloned = self.clone();
        if !canonical_in_map.is_empty() && !self.entry_input_sig.is_empty() {
            let mut local_to_canon: BTreeMap<u32, u32> = BTreeMap::new();
            let mut new_entry_in = BTreeMap::new();
            for (&phys_id, lay) in &self.entry_input_sig {
                let sidx = lay.semantic_indices.first().copied().unwrap_or(0);
                let key = (lay.semantic_name.to_ascii_uppercase(), sidx);
                if let Some(&can) = canonical_in_map.get(&key) {
                    local_to_canon.insert(phys_id, can);
                    let mut nlay = lay.clone();
                    nlay.sig_id = can;
                    new_entry_in.insert(can, nlay);
                } else {
                    local_to_canon.insert(phys_id, phys_id);
                    new_entry_in.insert(phys_id, lay.clone());
                }
            }
            cloned.entry_input_sig = new_entry_in;
            // Remap loadInput(4, sig_id, row, col, ...) constant argument in function values
            for func in cloned.functions.values_mut() {
                for blk in &mut func.blocks {
                    for inst in &mut blk.instructions {
                        if let DxilOp::Call {
                            dx_op_id: Some(4),
                            args,
                            ..
                        } = &mut inst.op
                        {
                            if let Some(arg) = args.get_mut(1) {
                                let old_arg_id = *arg;
                                if let Some(LlvmValue::Constant {
                                    ty,
                                    val: LlvmConst::Int(old_sid),
                                }) = func.local_values.get(old_arg_id).cloned()
                                {
                                    if let Some(&new_sid) = local_to_canon.get(&(old_sid as u32)) {
                                        let new_val_id = func.local_values.len();
                                        func.local_values.push(LlvmValue::Constant {
                                            ty,
                                            val: LlvmConst::Int(i64::from(new_sid)),
                                        });
                                        *arg = new_val_id;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cloned
    }

    /// Apply all source-to-target mappings simultaneously. Distinct CBV
    /// spaces must stay distinct, even if they currently use different slots.
    pub fn with_cbv_spaces(&self, spaces: &BTreeMap<u32, u32>) -> Result<Self, DxilError> {
        let mut targets = BTreeSet::new();
        for &to in spaces.values() {
            if !targets.insert(to) {
                return Err(DxilError::Binding(format!(
                    "duplicate CBV target space {to}"
                )));
            }
            if !spaces.contains_key(&to)
                && self
                    .resources
                    .iter()
                    .any(|r| r.resource_class == "CBV" && r.space == to)
            {
                return Err(DxilError::Binding(format!(
                    "CBV target space {to} is occupied by an unmapped CBV"
                )));
            }
        }
        let mut view = self.clone();
        for r in &mut view.resources {
            if r.resource_class == "CBV" {
                if let Some(&to) = spaces.get(&r.space) {
                    r.space = to;
                }
            }
        }

        // createHandle uses a resource ID. SM 6.6 createHandleFromBinding
        // also encodes the physical space in a shared LLVM aggregate. Give
        // each affected call its own constants, leaving all other uses intact.
        for (name, func) in &mut view.functions {
            let original = &self.functions[name];
            for inst in func.blocks.iter_mut().flat_map(|b| &mut b.instructions) {
                let DxilOp::Call {
                    dx_op_id: Some(217),
                    args,
                    ..
                } = &mut inst.op
                else {
                    continue;
                };
                let binding = self
                    .resource_for_handle(original, 217, args)
                    .ok_or_else(|| {
                        DxilError::Binding("unresolved createHandleFromBinding".into())
                    })?;
                if binding.resource_class != "CBV" {
                    continue;
                }
                let Some(&to) = spaces.get(&binding.space) else {
                    continue;
                };
                // Resolution above checked the aggregate and all four fields.
                let LlvmValue::Constant {
                    ty,
                    val: LlvmConst::Aggregate(mut fields),
                } = original.local_values[args[1]].clone()
                else {
                    return Err(DxilError::Binding("invalid CBV binding constant".into()));
                };
                let space_ty = original.local_values[fields[2]].ty();
                fields[2] = func.local_values.len();
                func.local_values.push(LlvmValue::Constant {
                    ty: space_ty,
                    val: LlvmConst::Int(i64::from(to)),
                });
                args[1] = func.local_values.len();
                func.local_values.push(LlvmValue::Constant {
                    ty,
                    val: LlvmConst::Aggregate(fields),
                });
            }
        }
        Ok(view)
    }
}

fn ops_to_string(ops: &[u64]) -> String {
    let bytes: Vec<u8> = ops.iter().map(|&x| (x & 0xff) as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

struct ModuleDeclarations {
    use_relative_ids: bool,
    types: Vec<LlvmType>,
    global_values: Vec<LlvmValue>,
    defined_func_val_ids: Vec<usize>,
    md_nodes: Vec<MdNode>,
    named_md: BTreeMap<String, Vec<usize>>,
}

fn module_declarations(mod_blk: &BitcodeBlock) -> Result<ModuleDeclarations, DxilError> {
    let mut use_relative_ids = false;
    for rec in &mod_blk.records {
        if rec.code == 1 {
            // MODULE_CODE_VERSION
            use_relative_ids = required(&rec.ops, 0)? >= 1;
        }
    }

    // 1. Types (TYPE_BLOCK_ID_NEW = 17)
    let mut types: Vec<LlvmType> = Vec::new();
    for sb in &mod_blk.subblocks {
        if sb.id == 17 {
            let mut pending_struct_name: Option<String> = None;
            for rec in &sb.records {
                match rec.code {
                    1 => {} // NUMENTRY
                    2 => types.push(LlvmType::Void),
                    3 => types.push(LlvmType::Float),
                    4 => types.push(LlvmType::Double),
                    5 => types.push(LlvmType::Label),
                    6 => types.push(LlvmType::Opaque),
                    7 => types.push(LlvmType::Int(required(&rec.ops, 0)? as u32)),
                    8 => types.push(LlvmType::Pointer(
                        required(&rec.ops, 0)? as usize,
                        rec.ops.get(1).copied().unwrap_or(0) as u32,
                    )),
                    10 => types.push(LlvmType::Half),
                    11 => types.push(LlvmType::Array(
                        required(&rec.ops, 0)?,
                        required(&rec.ops, 1)? as usize,
                    )),
                    12 => types.push(LlvmType::Vector(
                        required(&rec.ops, 0)?,
                        required(&rec.ops, 1)? as usize,
                    )),
                    16 => types.push(LlvmType::Metadata),
                    18 => {
                        let fields = rec.ops.iter().skip(1).map(|&x| x as usize).collect();
                        types.push(LlvmType::Struct { name: None, fields });
                    }
                    19 => {
                        pending_struct_name = Some(ops_to_string(&rec.ops));
                    }
                    20 => {
                        let fields = rec.ops.iter().skip(1).map(|&x| x as usize).collect();
                        types.push(LlvmType::Struct {
                            name: pending_struct_name.take(),
                            fields,
                        });
                    }
                    21 => {
                        let is_vararg = required(&rec.ops, 0)? != 0;
                        let ret = required(&rec.ops, 1)? as usize;
                        let params = rec.ops.iter().skip(2).map(|&x| x as usize).collect();
                        types.push(LlvmType::Function {
                            ret,
                            params,
                            is_vararg,
                        });
                    }
                    _ => types.push(LlvmType::Opaque),
                }
            }
        }
    }

    validate_types(&types)?;

    // 2. Module globals & function declarations (preserving exact LLVM global value numbering!)
    let mut global_values: Vec<LlvmValue> = Vec::new();
    let mut defined_func_val_ids: Vec<usize> = Vec::new();
    for rec in &mod_blk.records {
        match rec.code {
            7 => {
                // GLOBALVAR: [type, isconst_and_addrspace, initid, linkage, ...]
                // LLVM 3.7 bitcode: bit 0 = isConstant, bit 1 = explicitType, bits 2.. = addrspace
                let raw_ty = required(&rec.ops, 0)? as usize;
                let flags = required(&rec.ops, 1)?;
                let explicit_ty = (flags & 2) != 0;
                let addrspace = u32::try_from(flags >> 2)
                    .map_err(|_| malformed("global address space exceeds 32 bits"))?;
                types
                    .get(raw_ty)
                    .ok_or_else(|| malformed("global type out of range"))?;
                let ptr_ty = if explicit_ty {
                    intern_llvm_type(&mut types, LlvmType::Pointer(raw_ty, addrspace))
                } else if matches!(types[raw_ty], LlvmType::Pointer(..)) {
                    raw_ty
                } else {
                    return Err(malformed("implicit global type must be a pointer"));
                };
                let idx = global_values.len();
                global_values.push(LlvmValue::Global {
                    name: format!("g{idx}"),
                    ty: ptr_ty,
                    is_constant: flags & 1 != 0,
                    initializer: required(&rec.ops, 2)?
                        .checked_sub(1)
                        .map(|id| {
                            usize::try_from(id)
                                .map_err(|_| malformed("invalid global initializer ID"))
                        })
                        .transpose()?,
                });
            }
            8 => {
                // FUNCTION: [type, callingconv, isproto, linkage, ...]
                let raw_ty = required(&rec.ops, 0)? as usize;
                let is_proto = required(&rec.ops, 2)? != 0;
                // In LLVM 3.7 bitcode, MODULE_CODE_FUNCTION type operand is Pointer(FunctionType)
                types
                    .get(raw_ty)
                    .ok_or_else(|| malformed("function type out of range"))?;
                let (fn_ty, ptr_ty) = match types.get(raw_ty) {
                    Some(LlvmType::Pointer(inner, _)) => (*inner, raw_ty),
                    _ => {
                        let pt = types.len();
                        types.push(LlvmType::Pointer(raw_ty, 0));
                        (raw_ty, pt)
                    }
                };
                let idx = global_values.len();
                global_values.push(LlvmValue::Function {
                    name: format!("fn_{idx}"),
                    fn_ty,
                    ptr_ty,
                    is_proto,
                });
                if !is_proto {
                    defined_func_val_ids.push(idx);
                }
            }
            _ => {}
        }
    }

    // 3. Module-level CONSTANTS_BLOCK (11)
    for sb in &mod_blk.subblocks {
        if sb.id == 11 {
            decode_constants_block(sb, &types, &mut global_values)?;
        }
    }

    // 4. Module-level VALUE_SYMTAB (14) -> assign real names to functions & globals (e.g. "dx.op.rawBufferLoad.f32")
    for sb in &mod_blk.subblocks {
        if sb.id == 14 {
            for rec in &sb.records {
                if rec.code == 1 {
                    let (vid, name) = symbol_name(rec)?;
                    if let LlvmValue::Global { name: n, .. } | LlvmValue::Function { name: n, .. } =
                        global_values
                            .get_mut(vid)
                            .ok_or_else(|| malformed("global symbol out of range"))?
                    {
                        *n = name;
                    }
                }
            }
        }
    }

    // 5. Module-level METADATA_BLOCK (15)
    let mut md_nodes: Vec<MdNode> = Vec::new();
    let mut named_md: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for sb in &mod_blk.subblocks {
        if sb.id == 15 {
            let mut pending_name: Option<String> = None;
            for rec in &sb.records {
                match rec.code {
                    1 => {
                        // METADATA_STRING
                        let s = if let Some(b) = &rec.blob {
                            String::from_utf8_lossy(b).into_owned()
                        } else {
                            ops_to_string(&rec.ops)
                        };
                        md_nodes.push(MdNode::Str(s));
                    }
                    2 => {
                        // METADATA_VALUE: [type, value]
                        let ty = required(&rec.ops, 0)? as usize;
                        let val_id = required(&rec.ops, 1)? as usize;
                        md_nodes.push(MdNode::Value { ty, val_id });
                    }
                    3 | 5 | 8 => {
                        // METADATA_NODE / DISTINCT_NODE / OLD_NODE: 1-based MD refs (0 = null)
                        let items = rec
                            .ops
                            .iter()
                            .map(|&x| if x == 0 { None } else { Some((x - 1) as usize) })
                            .collect();
                        md_nodes.push(MdNode::Tuple(items));
                    }
                    4 => {
                        // METADATA_NAME
                        pending_name = Some(ops_to_string(&rec.ops));
                    }
                    6 => {} // METADATA_KIND
                    7 => {
                        // METADATA_LOCATION: [isDistinct, line, col, scope, inlinedAt]
                        let line = rec.ops.get(1).copied().unwrap_or(0) as u32;
                        let col = rec.ops.get(2).copied().unwrap_or(0) as u32;
                        let scope = rec.ops.get(3).copied().and_then(|x| {
                            if x == 0 {
                                None
                            } else {
                                Some((x - 1) as usize)
                            }
                        });
                        md_nodes.push(MdNode::Location { line, col, scope });
                    }
                    10 => {
                        // METADATA_NAMED_NODE: 0-based MD indices
                        if let Some(n) = pending_name.take() {
                            if n == "dx.dxrPayloadAnnotations" && named_md.contains_key(&n) {
                                // A duplicate cannot replace an invalid access table.
                                named_md.insert(n, Vec::new());
                            } else {
                                named_md.insert(n, rec.ops.iter().map(|&x| x as usize).collect());
                            }
                        }
                    }
                    // Other debug info nodes still occupy an md_nodes slot!
                    12..=30 => {
                        md_nodes.push(MdNode::Other);
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(ModuleDeclarations {
        use_relative_ids,
        types,
        global_values,
        defined_func_val_ids,
        md_nodes,
        named_md,
    })
}

// DXC commonly removes names from the executable and retains them only
// in the STAT reflection program. Only import names for identical bindings.
fn reflection_resources(stat: &[u8]) -> Result<Vec<DxilResourceBinding>, DxilError> {
    let top = parse_bitstream(crate::container::program_bitcode(stat)?)?;
    let block = top
        .iter()
        .find(|b| b.id == 8)
        .ok_or_else(|| malformed("missing reflection module"))?;
    let decls = module_declarations(block)?;
    extract_resource_metadata(&decls.named_md, &decls.md_nodes, &decls.global_values)
}

fn decode_module_block(
    container: DxilContainer,
    mod_blk: &BitcodeBlock,
) -> Result<DxilModule, DxilError> {
    let ModuleDeclarations {
        use_relative_ids,
        mut types,
        global_values,
        defined_func_val_ids,
        md_nodes,
        named_md,
    } = module_declarations(mod_blk)?;
    // 6. Decode FUNCTION_BLOCK (12) bodies in exact sequential order of defined_func_val_ids
    let mut functions = BTreeMap::new();
    let mut def_cursor = 0usize;
    for sb in &mod_blk.subblocks {
        if sb.id == 12 {
            let fn_val_id = defined_func_val_ids
                .get(def_cursor)
                .copied()
                .ok_or_else(|| {
                    DxilError::Bitcode("more FUNCTION_BLOCKs than non-proto functions".into())
                })?;
            def_cursor = advance(def_cursor, 1)?;
            let func = decode_function_block(
                sb,
                fn_val_id,
                use_relative_ids,
                &mut types,
                &global_values,
                &md_nodes,
            )?;
            functions.insert(func.name.clone(), func);
        }
    }

    if def_cursor != defined_func_val_ids.len() {
        return Err(malformed("missing function body"));
    }

    // 7. Extract DXIL metadata (!dx.entryPoints, !dx.resources, !dx.shaderModel)
    let (entry_name, numthreads, entry_input_sig, entry_output_sig) =
        extract_entry_metadata(&named_md, &md_nodes, &global_values)?;
    let mut resources = extract_resource_metadata(&named_md, &md_nodes, &global_values)?;
    if let Some(reflection) = container
        .parts
        .get("STAT")
        .and_then(|p| reflection_resources(p).ok())
    {
        for r in &mut resources {
            if let Some(info) = reflection.iter().find(|other| {
                other.resource_class == r.resource_class
                    && other.local_id == r.local_id
                    && other.space == r.space
                    && other.lower_bound == r.lower_bound
                    && other.range_size == r.range_size
                    && other.shape_kind == r.shape_kind
                    && other.structured_stride == r.structured_stride
            }) {
                if r.name.is_empty() {
                    r.name.clone_from(&info.name);
                } else if !info.name.is_empty() && r.name != info.name {
                    return Err(malformed("conflicting resource reflection names"));
                }
            }
        }
    }
    let shader_stage = container.shader_stage;
    let shader_model = container.shader_model.clone();

    let eff_entry = if !entry_name.is_empty() {
        entry_name
    } else {
        functions
            .keys()
            .next()
            .cloned()
            .unwrap_or_else(|| "main".to_string())
    };

    let mut module = DxilModule {
        frontier: None,
        container,
        entry_name: eff_entry,
        shader_stage,
        shader_model,
        numthreads,
        types,
        global_values,
        md_nodes,
        named_md,
        resources,
        entry_input_sig,
        entry_output_sig,
        functions,
    };
    if module.shader_stage.is_frontier() {
        frontier::decode(&mut module)?;
    }
    Ok(module)
}

fn decode_constants_block(
    sb: &BitcodeBlock,
    types: &[LlvmType],
    values: &mut Vec<LlvmValue>,
) -> Result<(), DxilError> {
    let start = values.len();
    let mut cur_ty = 0usize;
    for rec in &sb.records {
        match rec.code {
            1 => {
                // CST_CODE_SETTYPE
                cur_ty = required(&rec.ops, 0)? as usize;
                types
                    .get(cur_ty)
                    .ok_or_else(|| malformed("constant type out of range"))?;
            }
            2 => values.push(LlvmValue::Constant {
                ty: cur_ty,
                val: LlvmConst::Null,
            }),
            3 => values.push(LlvmValue::Constant {
                ty: cur_ty,
                val: LlvmConst::Undef,
            }),
            4 => {
                let raw = required(&rec.ops, 0)?;
                values.push(LlvmValue::Constant {
                    ty: cur_ty,
                    val: LlvmConst::Int(decode_signed_vbr(raw)),
                });
            }
            5 => {
                let raw = required(&rec.ops, 0)?;
                values.push(LlvmValue::Constant {
                    ty: cur_ty,
                    val: LlvmConst::Int(decode_signed_vbr(raw)),
                });
            }
            6 => {
                let bits = required(&rec.ops, 0)?;
                values.push(LlvmValue::Constant {
                    ty: cur_ty,
                    val: LlvmConst::FloatBits(bits),
                });
            }
            7 => {
                let elems = rec.ops.iter().map(|&x| x as usize).collect();
                values.push(LlvmValue::Constant {
                    ty: cur_ty,
                    val: LlvmConst::Aggregate(elems),
                });
            }
            8 | 9 => {
                let mut b: Vec<u8> = rec.ops.iter().map(|&x| (x & 0xff) as u8).collect();
                if rec.code == 9 {
                    b.push(0);
                }
                values.push(LlvmValue::Constant {
                    ty: cur_ty,
                    val: LlvmConst::Bytes(b),
                });
            }
            22 => {
                // CST_CODE_DATA
                values.push(LlvmValue::Constant {
                    ty: cur_ty,
                    val: LlvmConst::Data(rec.ops.clone()),
                });
            }
            11 => {
                // CST_CODE_CE_CAST: [opcode, opty, opval]
                let &[opcode, src_ty, src] = rec.ops.as_slice() else {
                    return Err(malformed("invalid constant cast arity"));
                };
                types
                    .get(src_ty as usize)
                    .ok_or_else(|| malformed("constant cast source type out of range"))?;
                let opcode =
                    u32::try_from(opcode).map_err(|_| malformed("invalid constant cast opcode"))?;
                let src = src as usize;
                values.push(LlvmValue::Constant {
                    ty: cur_ty,
                    val: LlvmConst::CeCast { opcode, src },
                });
            }
            12 | 20 => {
                // CST_CODE_CE_GEP (12) / CST_CODE_CE_INBOUNDS_GEP (20):
                // [optional explicit_elem_ty (when ops.len() is odd), (opty, opval)...]
                let start = if rec.ops.len() % 2 == 1 { 1 } else { 0 };
                let mut pairs = rec.ops[start..].as_chunks::<2>().0.iter();
                let base = pairs
                    .next()
                    .ok_or_else(|| malformed("constant GEP missing pointer"))?;
                let source = pointer_element(types, base[0] as usize)?;
                if start == 1 && rec.ops[0] != source as u64 {
                    return Err(malformed("constant GEP source element type mismatch"));
                }
                let mut indices = Vec::new();
                for pair in pairs {
                    if !matches!(types.get(pair[0] as usize), Some(LlvmType::Int(_))) {
                        return Err(malformed("constant GEP index must be an integer"));
                    }
                    indices.push(pair[1] as usize);
                }
                values.push(LlvmValue::Constant {
                    ty: cur_ty,
                    val: LlvmConst::CeGep {
                        ptr: base[1] as usize,
                        indices,
                    },
                });
            }
            // Other constant expressions still advance value table by 1!
            10 | 13..=19 | 21 | 23 => {
                values.push(LlvmValue::Constant {
                    ty: cur_ty,
                    val: LlvmConst::Expr,
                });
            }
            _ => {}
        }
    }
    for value in &values[start..] {
        match value {
            LlvmValue::Constant {
                val: LlvmConst::CeCast { src, .. },
                ..
            } if *src >= values.len() => {
                return Err(malformed("constant cast source out of range"))
            }
            LlvmValue::Constant {
                val: LlvmConst::CeGep { ptr, indices },
                ..
            } if *ptr >= values.len() || indices.iter().any(|&v| v >= values.len()) => {
                return Err(malformed("constant GEP operand out of range"))
            }
            _ => {}
        }
    }
    Ok(())
}

fn decode_function_block(
    sb: &BitcodeBlock,
    fn_val_id: usize,
    use_relative_ids: bool,
    types: &mut Vec<LlvmType>,
    global_values: &[LlvmValue],
    md_nodes: &[MdNode],
) -> Result<DxilFunction, DxilError> {
    let (fn_name, fn_ty_idx) = match global_values.get(fn_val_id) {
        Some(LlvmValue::Function { name, fn_ty, .. }) => (name.clone(), *fn_ty),
        _ => return Err(malformed("invalid function value")),
    };
    let (ret_ty, param_tys) = match types.get(fn_ty_idx) {
        Some(LlvmType::Function { ret, params, .. }) => (*ret, params.clone()),
        _ => return Err(malformed("invalid function type")),
    };

    let mut local_values = global_values.to_vec();
    for (i, &pty) in param_tys.iter().enumerate() {
        local_values.push(LlvmValue::Param {
            name: format!("arg{i}"),
            ty: pty,
            index: i,
        });
    }

    // Function-local CONSTANTS_BLOCK (11) appears before instructions in LLVM 3.7 bitcode
    for sub in &sb.subblocks {
        if sub.id == 11 {
            decode_constants_block(sub, types, &mut local_values)?;
        }
    }

    let mut blocks: Vec<DxilBlock> = Vec::new();
    let mut cur_bb = 0usize;
    let mut inst_flat_coords: Vec<(usize, usize)> = Vec::new(); // flat inst index -> (bb_idx, inst_in_bb)

    let value_limit = advance(local_values.len(), sb.records.len())?;
    let resolve_rel = |enc: u64, next_id: usize| -> Result<usize, DxilError> {
        // LLVM encodes unsigned relative value IDs modulo 2^32, including forward references.
        let raw = u32::try_from(enc).map_err(|_| malformed("value ID exceeds 32 bits"))?;
        let next = u32::try_from(next_id).map_err(|_| malformed("value table too large"))?;
        let id = if use_relative_ids {
            next.wrapping_sub(raw)
        } else {
            raw
        } as usize;
        if id >= value_limit {
            return Err(malformed("value reference outside function"));
        }
        Ok(id)
    };

    let pop_val_ty_pair = |ops: &[u64],
                           idx: &mut usize,
                           next_id: usize,
                           types: &[LlvmType],
                           lvals: &mut Vec<LlvmValue>|
     -> Result<(usize, usize), DxilError> {
        if *idx >= ops.len() {
            return Err(DxilError::Bitcode("truncated val/ty pair".into()));
        }
        let enc = required(ops, *idx)?;
        *idx = advance(*idx, 1)?;
        let vid = resolve_rel(enc, next_id)?;
        if vid >= next_id {
            // Forward reference: explicit type follows
            let ty = *ops
                .get(*idx)
                .ok_or_else(|| DxilError::Bitcode("missing forward ref type".into()))?
                as usize;
            *idx = advance(*idx, 1)?;
            types
                .get(ty)
                .ok_or_else(|| malformed("forward reference type out of range"))?;
            if vid >= lvals.len() {
                let len = advance(vid, 1)?;
                lvals
                    .try_reserve(len - lvals.len())
                    .map_err(|e| DxilError::Bitcode(e.to_string()))?;
                lvals.resize(len, LlvmValue::ForwardRef { ty });
            }
            Ok((vid, ty))
        } else {
            let ty = lvals
                .get(vid)
                .ok_or_else(|| malformed("undefined value reference"))?
                .ty();
            Ok((vid, ty))
        }
    };

    let mut next_val_id = local_values.len();

    for rec in &sb.records {
        if rec.code == 1 {
            // FUNC_CODE_DECLAREBLOCKS
            if !blocks.is_empty() {
                return Err(malformed("duplicate function block declaration"));
            }
            let n = required(&rec.ops, 0)? as usize;
            if n == 0 || n > sb.records.len() {
                return Err(DxilError::Bitcode("invalid function block count".into()));
            }
            blocks = (0..n)
                .map(|i| DxilBlock {
                    index: i,
                    name: format!("bb{i}"),
                    instructions: Vec::new(),
                })
                .collect();
            cur_bb = 0;
            continue;
        }
        if cur_bb >= blocks.len() {
            return Err(malformed("instruction outside declared basic blocks"));
        }
        let block_target = |value: u64| -> Result<usize, DxilError> {
            let id = usize::try_from(value).map_err(|_| malformed("invalid basic block ID"))?;
            if id >= blocks.len() {
                return Err(malformed("basic block target out of bounds"));
            }
            Ok(id)
        };

        let mut idx = 0usize;
        let ops = &rec.ops;
        let mut terminates_bb = false;
        let mut produces_val: Option<usize> = None; // result_ty if non-void

        let dx_op = match rec.code {
            2 => {
                // INST_BINOP
                let (lhs, ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let rhs = resolve_rel(required(ops, idx)?, next_val_id)?;
                idx = advance(idx, 1)?;
                let opcode = required(ops, idx)? as u32;
                let flags = ops.get(advance(idx, 1)?).copied().unwrap_or(0) as u32;
                let is_fp = is_fp_type(types, ty);
                produces_val = Some(ty);
                DxilOp::BinOp {
                    opcode,
                    is_fp,
                    flags,
                    lhs,
                    rhs,
                }
            }
            3 => {
                // INST_CAST
                let (src, _) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let dst_ty = required(ops, idx)? as usize;
                let cast_op = required(ops, advance(idx, 1)?)? as u32;
                produces_val = Some(dst_ty);
                DxilOp::Cast {
                    cast_op,
                    src,
                    dst_ty,
                }
            }
            4 | 30 => {
                // INST_GEP_OLD / INBOUNDS_GEP_OLD
                let (ptr, ptr_ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let mut indices = Vec::new();
                while idx < ops.len() {
                    let (iv, _) =
                        pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                    indices.push(iv);
                }
                let res_ptr_ty =
                    compute_gep_result_ptr_ty(types, ptr_ty, None, &indices, &local_values)?;
                produces_val = Some(res_ptr_ty);
                DxilOp::Gep { ptr, indices }
            }
            43 => {
                // INST_GEP (LLVM 3.7 explicit type): [inbounds, src_elem_ty, ptr_val_ty, idx_val_ty...]
                let src_elem_ty = required(ops, 1)? as usize;
                idx = advance(idx, 2)?; // skip inbounds + src_elem_ty
                let (ptr, ptr_ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let mut indices = Vec::new();
                while idx < ops.len() {
                    let (iv, _) =
                        pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                    indices.push(iv);
                }
                let res_ptr_ty = compute_gep_result_ptr_ty(
                    types,
                    ptr_ty,
                    Some(src_elem_ty),
                    &indices,
                    &local_values,
                )?;
                produces_val = Some(res_ptr_ty);
                DxilOp::Gep { ptr, indices }
            }
            5 => {
                // INST_SELECT
                let (tv, ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let fv = resolve_rel(required(ops, idx)?, next_val_id)?;
                let cond = resolve_rel(required(ops, advance(idx, 1)?)?, next_val_id)?;
                produces_val = Some(ty);
                DxilOp::Select {
                    cond,
                    true_val: tv,
                    false_val: fv,
                }
            }
            29 => {
                // INST_VSELECT
                let (tv, ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let fv = resolve_rel(required(ops, idx)?, next_val_id)?;
                idx = advance(idx, 1)?;
                let (cond, _) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                produces_val = Some(ty);
                DxilOp::Select {
                    cond,
                    true_val: tv,
                    false_val: fv,
                }
            }
            6 => {
                // INST_EXTRACTELT
                let (vec, vty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let (iv, _) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let elem_ty = match types.get(vty) {
                    Some(LlvmType::Vector(_, e)) => *e,
                    _ => vty,
                };
                produces_val = Some(elem_ty);
                DxilOp::ExtractElt { vec, idx: iv }
            }
            7 => {
                // INST_INSERTELT
                let (vec, vty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let val = resolve_rel(required(ops, idx)?, next_val_id)?;
                idx = advance(idx, 1)?;
                let (iv, _) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                produces_val = Some(vty);
                DxilOp::InsertElt { vec, val, idx: iv }
            }
            8 => {
                // INST_SHUFFLEVEC: [v1_val_ty, v2_val, mask_val_ty]
                let (v1, v1_ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let v2 = resolve_rel(required(ops, idx)?, next_val_id)?;
                idx = advance(idx, 1)?;
                let (mask, mask_ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let (Some(LlvmType::Vector(_, elem)), Some(LlvmType::Vector(n, sel))) =
                    (types.get(v1_ty), types.get(mask_ty))
                else {
                    return Err(malformed("invalid shuffle operand type"));
                };
                if idx != ops.len()
                    || !matches!(types.get(*sel), Some(LlvmType::Int(32)))
                    || local_values.get(v2).is_some_and(|v| v.ty() != v1_ty)
                {
                    return Err(malformed("invalid shuffle mask or vector types"));
                }
                let result = LlvmType::Vector(*n, *elem);
                let res_ty = intern_llvm_type(types, result);
                produces_val = Some(res_ty);
                DxilOp::ShuffleVec { v1, v2, mask }
            }
            9 | 28 => {
                // INST_CMP / INST_CMP2
                let (lhs, lty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let rhs = resolve_rel(required(ops, idx)?, next_val_id)?;
                let pred = required(ops, advance(idx, 1)?)? as u32;
                let is_fp = is_fp_type(types, lty);
                let i1_ty = find_i1_type(types);
                produces_val = Some(i1_ty);
                DxilOp::Cmp {
                    is_fp,
                    pred,
                    lhs,
                    rhs,
                }
            }
            10 => {
                // INST_RET
                terminates_bb = true;
                let val = if ops.is_empty() {
                    None
                } else {
                    let (v, _) =
                        pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                    Some(v)
                };
                DxilOp::Ret { val }
            }
            11 => {
                // INST_BR
                terminates_bb = true;
                match ops.as_slice() {
                    [target] => DxilOp::Br {
                        target_bb: block_target(*target)?,
                    },
                    [yes, no, cond] => DxilOp::CondBr {
                        true_bb: block_target(*yes)?,
                        false_bb: block_target(*no)?,
                        cond: resolve_rel(*cond, next_val_id)?,
                    },
                    _ => return Err(malformed("invalid branch record arity")),
                }
            }
            12 => {
                // INST_SWITCH: [cond_ty, cond_val, default_bb, (case_val_id, bb)...]
                terminates_bb = true;
                let cond = resolve_rel(required(ops, 1)?, next_val_id)?;
                let default_bb = block_target(required(ops, 2)?)?;
                let mut cases = Vec::new();
                let (pairs, remaining) = ops
                    .get(3..)
                    .ok_or_else(|| malformed("truncated switch"))?
                    .as_chunks::<2>();
                if !remaining.is_empty() {
                    return Err(malformed("incomplete switch pair"));
                }
                for pair in pairs {
                    let case_vid = required(pair, 0)? as usize;
                    let tgt = block_target(required(pair, 1)?)?;
                    let cval = match local_values.get(case_vid) {
                        Some(LlvmValue::Constant {
                            val: LlvmConst::Int(v),
                            ..
                        }) => *v,
                        Some(LlvmValue::Constant {
                            val: LlvmConst::Null,
                            ..
                        }) => 0,
                        _ => return Err(malformed("switch label must be an integer constant")),
                    };
                    cases.push((cval, tgt));
                }
                DxilOp::Switch {
                    cond,
                    default_bb,
                    cases,
                }
            }
            15 => {
                terminates_bb = true;
                DxilOp::Unreachable
            }
            16 => {
                // INST_PHI: [ty, (signed_vbr_rel_val, pred_bb)...]
                let ty = required(ops, 0)? as usize;
                let mut incomings = Vec::new();
                let (pairs, remaining) = ops
                    .get(1..)
                    .ok_or_else(|| malformed("truncated phi"))?
                    .as_chunks::<2>();
                if pairs.is_empty() || !remaining.is_empty() {
                    return Err(malformed("incomplete phi pair"));
                }
                for pair in pairs {
                    let enc = required(pair, 0)?;
                    let pred_bb = block_target(required(pair, 1)?)?;
                    let vid = if use_relative_ids {
                        usize::try_from(next_val_id as i128 - i128::from(decode_signed_vbr(enc)))
                    } else {
                        usize::try_from(i128::from(enc))
                    }
                    .map_err(|_| malformed("invalid phi value offset"))?;
                    if vid >= value_limit {
                        return Err(malformed("phi reference outside function"));
                    }
                    incomings.push((vid, pred_bb));
                }
                produces_val = Some(ty);
                DxilOp::Phi { ty, incomings }
            }
            19 => {
                // INST_ALLOCA: [ptr_or_elem_ty, size_ty, size_val, align_and_flags]
                let raw_ty = required(ops, 0)? as usize;
                let &[_, size_ty, size_id, align_word] = ops.as_slice() else {
                    return Err(malformed("invalid alloca arity"));
                };
                if types.get(raw_ty).is_none()
                    || !matches!(types.get(size_ty as usize), Some(LlvmType::Int(_)))
                    || !matches!(local_values.get(size_id as usize),
                        Some(LlvmValue::Constant{ty,val:LlvmConst::Int(1)}) if *ty==size_ty as usize)
                {
                    return Err(malformed("invalid alloca element or count"));
                }
                let explicit_elem_ty = (align_word & (1 << 6)) != 0;
                let (ptr_ty, elem_ty) = if explicit_elem_ty {
                    let pt = intern_llvm_type(types, LlvmType::Pointer(raw_ty, 0));
                    (pt, raw_ty)
                } else {
                    match types.get(raw_ty) {
                        Some(LlvmType::Pointer(e, _)) => (raw_ty, *e),
                        _ => return Err(malformed("implicit alloca type must be a pointer")),
                    }
                };
                produces_val = Some(ptr_ty);
                DxilOp::Alloca { elem_ty }
            }
            20 => {
                // INST_LOAD
                let (ptr, ptr_ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let res_ty = if ops.len().saturating_sub(idx) >= 3 {
                    required(ops, idx)? as usize
                } else {
                    match types.get(ptr_ty) {
                        Some(LlvmType::Pointer(inner, _)) => *inner,
                        _ => ptr_ty,
                    }
                };
                produces_val = Some(res_ty);
                DxilOp::Load { ptr }
            }
            41 => {
                let (ptr, ptr_ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let elem = pointer_element(types, ptr_ty)?;
                let tail = &ops[idx..];
                let flags = match tail {
                    [ty, rest @ ..] if rest.len() == 4 && *ty == elem as u64 => rest,
                    flags if flags.len() == 4 => flags,
                    _ => return Err(malformed("invalid atomic load type or arity")),
                };
                let (ordering, volatile, scope) = atomic_access_flags(flags, false)?;
                produces_val = Some(elem);
                DxilOp::AtomicAccess {
                    ptr,
                    store: None,
                    ordering,
                    volatile,
                    scope,
                }
            }
            24 => {
                // INST_STORE_OLD: [ptr_val_ty, val, align, volatile]
                let (ptr, _) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let val = resolve_rel(required(ops, idx)?, next_val_id)?;
                DxilOp::Store { ptr, val }
            }
            42 | 45 => {
                let (ptr, ptr_ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let elem = pointer_element(types, ptr_ty)?;
                let val = if rec.code == 45 {
                    let (v, ty) =
                        pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                    if ty != elem {
                        return Err(malformed("atomic store type mismatch"));
                    }
                    v
                } else {
                    let v = resolve_rel(required(ops, idx)?, next_val_id)?;
                    idx += 1;
                    v
                };
                let (ordering, volatile, scope) = atomic_access_flags(&ops[idx..], true)?;
                DxilOp::AtomicAccess {
                    ptr,
                    store: Some(val),
                    ordering,
                    volatile,
                    scope,
                }
            }
            44 => {
                // INST_STORE (LLVM 3.7): [ptr_val_ty, val_val_ty, align, volatile]
                let (ptr, _) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let (val, _) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                DxilOp::Store { ptr, val }
            }
            26 => {
                // INST_EXTRACTVAL
                let (agg, agg_ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let indices: Vec<u32> = ops
                    .get(idx..)
                    .filter(|indices| !indices.is_empty())
                    .ok_or_else(|| malformed("missing aggregate indices"))?
                    .iter()
                    .map(|&x| x as u32)
                    .collect();
                let res_ty = extract_agg_type(types, agg_ty, &indices)?;
                produces_val = Some(res_ty);
                DxilOp::ExtractVal { agg, indices }
            }
            27 => {
                // INST_INSERTVAL
                let (agg, agg_ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let (val, _) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let indices: Vec<u32> = ops
                    .get(idx..)
                    .filter(|indices| !indices.is_empty())
                    .ok_or_else(|| malformed("missing aggregate indices"))?
                    .iter()
                    .map(|&x| x as u32)
                    .collect();
                produces_val = Some(agg_ty);
                DxilOp::InsertVal { agg, val, indices }
            }
            36 => {
                // INST_FENCE: [ordering, synchscope]
                let &[ordering @ 3..=6, synchscope @ 0..=1] = ops.as_slice() else {
                    return Err(malformed("invalid fence flags"));
                };
                DxilOp::Fence {
                    ordering: ordering as u32,
                    synchscope: synchscope as u32,
                }
            }
            38 => {
                let (ptr, ptr_ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let elem_ty = pointer_element(types, ptr_ty)?;
                let val = resolve_rel(required(ops, idx)?, next_val_id)?;
                let &[operation @ 0..=10, vol @ 0..=1, ordering @ 2..=6, 0..=1] = &ops[idx + 1..]
                else {
                    return Err(malformed("invalid atomicrmw flags"));
                };
                produces_val = Some(elem_ty);
                DxilOp::AtomicRmw {
                    ptr,
                    val,
                    operation: operation as u32,
                    is_volatile: vol != 0,
                    ordering: ordering as u32,
                }
            }
            37 | 46 => {
                let (ptr, ptr_ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let elem = pointer_element(types, ptr_ty)?;
                let cmp = if rec.code == 46 {
                    let (v, ty) =
                        pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                    if ty != elem {
                        return Err(malformed("cmpxchg compare type mismatch"));
                    }
                    v
                } else {
                    let v = resolve_rel(required(ops, idx)?, next_val_id)?;
                    idx += 1;
                    v
                };
                let new_val = resolve_rel(required(ops, idx)?, next_val_id)?;
                let &[vol @ 0..=1, success @ 2..=6, 0..=1, ref optional @ ..] = &ops[idx + 1..]
                else {
                    return Err(malformed("invalid cmpxchg flags"));
                };
                let fallback = match success {
                    4 => 2,
                    5 => 3,
                    n => n,
                };
                let failure = optional.first().copied().unwrap_or(fallback);
                if optional.len() > 2
                    || optional.get(1).is_some_and(|&w| w > 1)
                    || !matches!(failure, 2 | 3 | 6)
                    || failure > fallback
                {
                    return Err(malformed("invalid cmpxchg failure ordering or weak flag"));
                }
                produces_val = Some(if optional.len() == 2 {
                    let flag = intern_llvm_type(types, LlvmType::Int(1));
                    intern_llvm_type(
                        types,
                        LlvmType::Struct {
                            name: None,
                            fields: vec![elem, flag],
                        },
                    )
                } else {
                    elem
                });
                DxilOp::CmpXchg {
                    ptr,
                    cmp,
                    new_val,
                    is_volatile: vol != 0,
                    success_ord: success as u32,
                    failure_ord: failure as u32,
                    weak: optional.get(1) == Some(&1),
                }
            }
            34 => {
                // INST_CALL: [paramattr, ccinfo, (optional fnty if ccinfo bit 15), callee_val_ty, args...]
                let ccinfo = required(ops, 1)?;
                idx = 2;
                let explicit_fnty = if (ccinfo & (1 << 15)) != 0 {
                    let fty = required(ops, idx)? as usize;
                    idx = advance(idx, 1)?;
                    Some(fty)
                } else {
                    None
                };
                let (callee_id, callee_ptr_ty) =
                    pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                let fty_idx = explicit_fnty.unwrap_or_else(|| match types.get(callee_ptr_ty) {
                    Some(LlvmType::Pointer(inner, _)) => *inner,
                    _ => callee_ptr_ty,
                });
                let (call_ret_ty, fparam_tys, vararg) = match types.get(fty_idx) {
                    Some(LlvmType::Function {
                        ret,
                        params,
                        is_vararg,
                    }) => (*ret, params.clone(), *is_vararg),
                    _ => return Err(malformed("invalid function type")),
                };
                let mut args = Vec::new();
                let mut arg_i = 0usize;
                while idx < ops.len() {
                    let is_meta = fparam_tys
                        .get(arg_i)
                        .and_then(|&pt| types.get(pt))
                        .is_some_and(|t| matches!(t, LlvmType::Metadata));
                    if is_meta {
                        args.push(required(ops, idx)? as usize);
                        idx = advance(idx, 1)?;
                    } else if arg_i < fparam_tys.len() {
                        let enc = required(ops, idx)?;
                        idx = advance(idx, 1)?;
                        let vid = resolve_rel(enc, next_val_id)?;
                        args.push(vid);
                    } else {
                        let (vid, _) =
                            pop_val_ty_pair(ops, &mut idx, next_val_id, types, &mut local_values)?;
                        args.push(vid);
                    }
                    arg_i = advance(arg_i, 1)?;
                }
                if args.len() < fparam_tys.len() || (!vararg && args.len() != fparam_tys.len()) {
                    return Err(malformed("call argument count mismatch"));
                }
                let callee_name = match local_values.get(callee_id) {
                    Some(LlvmValue::Function { name, .. }) => name.clone(),
                    _ => format!("fn_{callee_id}"),
                };
                let dx_op_id = if callee_name.starts_with("dx.op.") {
                    args.first().and_then(|&aid| match local_values.get(aid) {
                        Some(LlvmValue::Constant {
                            val: LlvmConst::Int(v),
                            ..
                        }) => Some(*v as u32),
                        _ => None,
                    })
                } else {
                    None
                };
                if !matches!(types.get(call_ret_ty), Some(LlvmType::Void) | None) {
                    produces_val = Some(call_ret_ty);
                }
                DxilOp::Call {
                    callee_id,
                    callee_name,
                    dx_op_id,
                    args,
                }
            }
            other => {
                // Skip unknown metadata/debug records cleanly
                DxilOp::Other {
                    record_code: other,
                    ops: ops.clone(),
                }
            }
        };

        let val_id = if let Some(rty) = produces_val {
            let id = next_val_id;
            next_val_id = advance(next_val_id, 1)?;
            let v = LlvmValue::Inst {
                name: format!("v{id}"),
                ty: rty,
            };
            if let Some(slot) = local_values.get_mut(id) {
                *slot = v;
            } else {
                local_values.push(v);
            }
            Some(id)
        } else {
            None
        };

        let block = blocks
            .get_mut(cur_bb)
            .ok_or_else(|| malformed("instruction block out of range"))?;
        let bb_inst_idx = block.instructions.len();
        inst_flat_coords.push((cur_bb, bb_inst_idx));
        block.instructions.push(DxilInst {
            val_id,
            result_ty: produces_val.unwrap_or(0),
            op: dx_op,
            debug_loc: None,
        });

        if terminates_bb {
            cur_bb = advance(cur_bb, 1)?;
        }
    }

    if blocks.is_empty() || cur_bb != blocks.len() || next_val_id != local_values.len() {
        return Err(malformed(
            "incomplete function or unresolved forward reference",
        ));
    }
    for sub in &sb.subblocks {
        for rec in &sub.records {
            match (sub.id, rec.code) {
                (14, 1) => {
                    let (vid, name) = symbol_name(rec)?;
                    if let LlvmValue::Inst { name: n, .. } | LlvmValue::Param { name: n, .. } =
                        local_values
                            .get_mut(vid)
                            .ok_or_else(|| malformed("local symbol out of range"))?
                    {
                        *n = name;
                    }
                }
                (14, 2) => {
                    let (bid, name) = symbol_name(rec)?;
                    blocks
                        .get_mut(bid)
                        .ok_or_else(|| malformed("block symbol out of range"))?
                        .name = name;
                }
                (16, 11) => {
                    // Even-sized records attach to the function, odd-sized ones to an instruction.
                    if rec.ops.len() % 2 == 0 {
                        continue;
                    }
                    let (flat, fields) = rec
                        .ops
                        .split_first()
                        .ok_or_else(|| malformed("empty attachment"))?;
                    let &(bb, inst) = inst_flat_coords
                        .get(*flat as usize)
                        .ok_or_else(|| malformed("attachment instruction out of range"))?;
                    let target = blocks
                        .get_mut(bb)
                        .and_then(|b| b.instructions.get_mut(inst))
                        .ok_or_else(|| malformed("invalid instruction attachment"))?;
                    for pair in fields.as_chunks::<2>().0 {
                        if let Some(MdNode::Location { line, col, .. }) =
                            md_nodes.get(required(pair, 1)? as usize)
                        {
                            target.debug_loc = Some((*line, *col));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    Ok(DxilFunction {
        name: fn_name,
        fn_val_id,
        ret_ty,
        param_tys,
        local_values,
        blocks,
    })
}

fn intern_llvm_type(types: &mut Vec<LlvmType>, ty: LlvmType) -> usize {
    if let Some(pos) = types.iter().position(|t| *t == ty) {
        pos
    } else {
        let id = types.len();
        types.push(ty);
        id
    }
}

fn compute_gep_result_ptr_ty(
    types: &mut Vec<LlvmType>,
    ptr_ty: usize,
    explicit_src_elem_ty: Option<usize>,
    indices: &[usize],
    local_values: &[LlvmValue],
) -> Result<usize, DxilError> {
    let Some(&LlvmType::Pointer(mut cur, space)) = types.get(ptr_ty) else {
        return Err(malformed("GEP source is not a pointer"));
    };
    if explicit_src_elem_ty.is_some_and(|ty| ty != cur) {
        return Err(malformed("GEP source element type mismatch"));
    }
    for (pos, &idx) in indices.iter().enumerate() {
        let v = local_values
            .get(idx)
            .ok_or_else(|| malformed("invalid GEP index"))?;
        if !matches!(types.get(v.ty()), Some(LlvmType::Int(_))) {
            return Err(malformed("GEP index must be integer"));
        }
        if pos > 0 {
            cur = match types.get(cur) {
                Some(LlvmType::Array(_, e) | LlvmType::Vector(_, e)) => *e,
                Some(LlvmType::Struct { fields, .. }) => {
                    let i = match v {
                        LlvmValue::Constant {
                            val: LlvmConst::Int(i),
                            ..
                        } => usize::try_from(*i).ok(),
                        LlvmValue::Constant {
                            val: LlvmConst::Null,
                            ..
                        } => Some(0),
                        _ => None,
                    };
                    *i.and_then(|i| fields.get(i))
                        .ok_or_else(|| malformed("invalid GEP structure member"))?
                }
                _ => return Err(malformed("GEP indexes through a scalar")),
            };
        }
    }
    Ok(intern_llvm_type(types, LlvmType::Pointer(cur, space)))
}

fn atomic_access_flags(flags: &[u64], store: bool) -> Result<(u32, bool, u32), DxilError> {
    let &[1..=30, vol @ 0..=1, ord @ 1..=6, scope @ 0..=1] = flags else {
        return Err(malformed("invalid atomic access flags"));
    };
    if ord == 5 || (store && ord == 3) || (!store && ord == 4) {
        return Err(malformed("invalid atomic access ordering"));
    }
    Ok((ord as u32, vol != 0, scope as u32))
}

fn pointer_element(types: &[LlvmType], ty: usize) -> Result<usize, DxilError> {
    match types.get(ty) {
        Some(LlvmType::Pointer(inner, _)) => Ok(*inner),
        _ => Err(malformed("expected pointer operand")),
    }
}

fn is_fp_type(types: &[LlvmType], ty: usize) -> bool {
    match types.get(ty) {
        Some(LlvmType::Half | LlvmType::Float | LlvmType::Double) => true,
        Some(LlvmType::Vector(_, elem)) => is_fp_type(types, *elem),
        _ => false,
    }
}

fn find_i1_type(types: &[LlvmType]) -> usize {
    types
        .iter()
        .position(|t| matches!(t, LlvmType::Int(1)))
        .unwrap_or(0)
}

fn extract_agg_type(
    types: &[LlvmType],
    mut ty: usize,
    indices: &[u32],
) -> Result<usize, DxilError> {
    for &idx in indices {
        ty = match types.get(ty) {
            Some(LlvmType::Struct { fields, .. }) => *fields
                .get(idx as usize)
                .ok_or_else(|| malformed("struct field out of range"))?,
            Some(LlvmType::Array(n, elem) | LlvmType::Vector(n, elem)) if u64::from(idx) < *n => {
                *elem
            }
            _ => return Err(malformed("invalid aggregate index")),
        };
    }
    Ok(ty)
}

fn symbol_name(rec: &BitcodeRecord) -> Result<(usize, String), DxilError> {
    let (id, name) = rec
        .ops
        .split_first()
        .filter(|(_, name)| !name.is_empty())
        .ok_or_else(|| malformed("truncated symbol table entry"))?;
    Ok((*id as usize, ops_to_string(name)))
}

/// Recursive LLVM type graphs cannot be expanded into Core IR's owned type trees.
pub(crate) fn validate_types(types: &[LlvmType]) -> Result<(), DxilError> {
    fn height(
        id: usize,
        types: &[LlvmType],
        memo: &mut [Option<usize>],
        path: &mut Vec<usize>,
    ) -> Result<usize, DxilError> {
        if let Some(&Some(h)) = memo.get(id) {
            return Ok(h);
        }
        if path.len() >= 128 || path.contains(&id) {
            return Err(malformed("recursive or over-deep LLVM type"));
        }
        path.push(id);
        let mut max_child = 0;
        let mut visit = |child| -> Result<(), DxilError> {
            max_child = max_child.max(height(child, types, memo, path)?);
            Ok(())
        };
        match types
            .get(id)
            .ok_or_else(|| malformed("type reference out of range"))?
        {
            LlvmType::Vector(_, child)
            | LlvmType::Array(_, child)
            | LlvmType::Pointer(child, _) => visit(*child)?,
            LlvmType::Struct { fields, .. } => {
                for child in fields {
                    visit(*child)?;
                }
            }
            LlvmType::Function { ret, params, .. }
                if (types.get(*ret).is_none()
                    || params.iter().any(|&p| types.get(p).is_none())) =>
            {
                return Err(malformed("function signature type out of range"));
            }
            _ => {}
        }
        path.pop();
        let h = max_child + 1;
        if h > 128 {
            return Err(malformed("over-deep LLVM type"));
        }
        *memo
            .get_mut(id)
            .ok_or_else(|| malformed("type ID out of range"))? = Some(h);
        Ok(h)
    }
    let mut memo = vec![None; types.len()];
    let mut path = Vec::new();
    for id in 0..types.len() {
        height(id, types, &mut memo, &mut path)?;
    }
    Ok(())
}

fn md_as_int(md_nodes: &[MdNode], values: &[LlvmValue], idx: Option<usize>) -> Option<i64> {
    let i = idx?;
    match md_nodes.get(i)? {
        MdNode::Value { val_id, .. } => match values.get(*val_id)? {
            LlvmValue::Constant {
                val: LlvmConst::Int(v),
                ..
            } => Some(*v),
            LlvmValue::Constant {
                val: LlvmConst::Null,
                ..
            } => Some(0),
            _ => None,
        },
        _ => None,
    }
}

fn md_as_str(md_nodes: &[MdNode], idx: Option<usize>) -> Option<String> {
    let i = idx?;
    match md_nodes.get(i)? {
        MdNode::Str(s) => Some(s.clone()),
        _ => None,
    }
}

fn md_as_tuple(md_nodes: &[MdNode], idx: Option<usize>) -> Option<&[Option<usize>]> {
    let i = idx?;
    match md_nodes.get(i)? {
        MdNode::Tuple(v) => Some(v.as_slice()),
        _ => None,
    }
}

#[allow(clippy::type_complexity)]
fn extract_entry_metadata(
    named_md: &BTreeMap<String, Vec<usize>>,
    md_nodes: &[MdNode],
    values: &[LlvmValue],
) -> Result<
    (
        String,
        Option<[u32; 3]>,
        BTreeMap<u32, DxilEntrySigLayout>,
        BTreeMap<u32, DxilEntrySigLayout>,
    ),
    DxilError,
> {
    let mut entry_name = String::new();
    let mut numthreads = None;
    let mut in_sigs = BTreeMap::new();
    let mut out_sigs = BTreeMap::new();

    let Some(eps) = named_md.get("dx.entryPoints") else {
        return Ok((entry_name, numthreads, in_sigs, out_sigs));
    };
    let ep_md_idx = eps
        .first()
        .copied()
        .ok_or_else(|| malformed("empty entry point metadata"))?;
    let ep_tup = md_as_tuple(md_nodes, Some(ep_md_idx))
        .filter(|t| t.len() >= 5)
        .ok_or_else(|| malformed("invalid entry point metadata"))?;
    // !dx.entryPoints entry tuple: [fn_ptr, name_str, signatures_md, resources_md, props_md]
    if let Some(s) = md_as_str(md_nodes, ep_tup.get(1).copied().flatten()) {
        entry_name = s;
    }
    if let Some(sigs_tup) = md_as_tuple(md_nodes, ep_tup.get(2).copied().flatten()) {
        if let Some(in_list) = md_as_tuple(md_nodes, sigs_tup.first().copied().flatten()) {
            for elem_md in in_list {
                let lay = parse_sig_layout_md(md_nodes, values, *elem_md)
                    .ok_or_else(|| malformed("invalid signature element metadata"))?;
                in_sigs.insert(lay.sig_id, lay);
            }
        }
        if let Some(out_list) = md_as_tuple(md_nodes, sigs_tup.get(1).copied().flatten()) {
            for elem_md in out_list {
                let lay = parse_sig_layout_md(md_nodes, values, *elem_md)
                    .ok_or_else(|| malformed("invalid signature element metadata"))?;
                out_sigs.insert(lay.sig_id, lay);
            }
        }
    }
    // Properties tag-value pairs: tag 4 = numthreads !{i32 X, i32 Y, i32 Z}
    if let Some(props) = md_as_tuple(md_nodes, ep_tup.get(4).copied().flatten()) {
        let (pairs, remaining) = props.as_chunks::<2>();
        if !remaining.is_empty() {
            return Err(malformed("truncated entry point property"));
        }
        for pair in pairs {
            if md_as_int(md_nodes, values, pair.first().copied().flatten()) == Some(4) {
                let nt = md_as_tuple(md_nodes, pair.get(1).copied().flatten())
                    .ok_or_else(|| malformed("missing numthreads tuple"))?;
                let [x, y, z] = nt else {
                    return Err(malformed("invalid numthreads tuple"));
                };
                let dim = |r| {
                    md_as_int(md_nodes, values, r)
                        .and_then(|v| u32::try_from(v).ok())
                        .ok_or_else(|| malformed("invalid numthreads dimension"))
                };
                numthreads = Some([dim(*x)?, dim(*y)?, dim(*z)?]);
            }
        }
    }

    Ok((entry_name, numthreads, in_sigs, out_sigs))
}

fn parse_sig_layout_md(
    md_nodes: &[MdNode],
    values: &[LlvmValue],
    md_idx: Option<usize>,
) -> Option<DxilEntrySigLayout> {
    // [sig_id, semantic_name, comp_type, sys_val, semantic_indices_md, interp_mode, rows, cols, start_row, start_col, ...]
    let tup = md_as_tuple(md_nodes, md_idx)?;
    let &[id, name, _, _, indices, interp, rows, cols, row, col, ..] = tup else {
        return None;
    };
    let sig_id = md_as_int(md_nodes, values, id)? as u32;
    let semantic_name = md_as_str(md_nodes, name).unwrap_or_default();
    let semantic_indices = md_as_tuple(md_nodes, indices)
        .map(|arr| {
            arr.iter()
                .filter_map(|&m| md_as_int(md_nodes, values, m).map(|v| v as u32))
                .collect()
        })
        .unwrap_or_default();
    let interp_mode = md_as_int(md_nodes, values, interp).unwrap_or(0) as u32;
    let rows = md_as_int(md_nodes, values, rows).unwrap_or(1) as u32;
    let cols = md_as_int(md_nodes, values, cols).unwrap_or(4) as u32;
    let start_row = md_as_int(md_nodes, values, row).unwrap_or(0) as i32;
    let start_col = md_as_int(md_nodes, values, col).unwrap_or(0) as i32;
    Some(DxilEntrySigLayout {
        sig_id,
        semantic_name,
        semantic_indices,
        rows,
        cols,
        interp_mode,
        start_row,
        start_col,
    })
}

fn extract_resource_metadata(
    named_md: &BTreeMap<String, Vec<usize>>,
    md_nodes: &[MdNode],
    values: &[LlvmValue],
) -> Result<Vec<DxilResourceBinding>, DxilError> {
    let mut out = Vec::new();
    let Some(roots) = named_md.get("dx.resources") else {
        return Ok(out);
    };
    let tables = md_as_tuple(md_nodes, roots.first().copied())
        .filter(|t| t.len() >= 4)
        .ok_or_else(|| malformed("invalid resource metadata root"))?;
    // !dx.resources = !{!{srvs, uavs, cbvs, samplers}}
    let classes = ["SRV", "UAV", "CBV", "Sampler"];
    for (ci, class_name) in classes.iter().enumerate() {
        let Some(list_id) = tables.get(ci).copied().flatten() else {
            continue;
        };
        let list = md_as_tuple(md_nodes, Some(list_id))
            .ok_or_else(|| malformed("invalid resource table"))?;
        for item in list {
            let tup = md_as_tuple(md_nodes, *item)
                .ok_or_else(|| malformed("invalid resource binding"))?;
            let &[id, _, label, set, lower, size, ..] = tup else {
                return Err(malformed("truncated resource binding"));
            };
            let word = |field| {
                md_as_int(md_nodes, values, field)
                    .and_then(|v| {
                        u32::try_from(v)
                            .ok()
                            .or_else(|| i32::try_from(v).ok().map(|v| v as u32))
                    })
                    .ok_or_else(|| malformed("invalid integer in resource binding"))
            };
            let local_id = word(id)?;
            let name = md_as_str(md_nodes, label).unwrap_or_default();
            let space = word(set)?;
            let lower_bound = word(lower)?;
            let range_size = word(size)?;
            if range_size == 0
                || (range_size != u32::MAX && lower_bound.checked_add(range_size - 1).is_none())
            {
                return Err(malformed("invalid resource descriptor range"));
            }
            if out.iter().any(|r: &DxilResourceBinding| {
                r.local_id == local_id && r.resource_class == *class_name
            }) {
                return Err(malformed("duplicate local resource ID"));
            }
            let shape_kind = if ci < 2 {
                word(tup.get(6).copied().flatten())?
            } else {
                0
            };
            // SRV/UAV extended properties are tag/value pairs. Tag 1
            // supplies StructureByteStride, not the descriptor range size.
            let mut structured_stride = None;
            if shape_kind == 12 {
                let props = if ci == 0 { 8 } else { 10 };
                if let Some(tags) = md_as_tuple(md_nodes, tup.get(props).copied().flatten()) {
                    if tags.len() % 2 != 0 {
                        return Err(malformed("truncated resource properties"));
                    }
                    for pair in tags.as_chunks::<2>().0 {
                        if word(pair[0])? == 1 {
                            let stride = word(pair[1])?;
                            if stride == 0 || structured_stride.replace(stride).is_some() {
                                return Err(malformed("invalid or duplicate structured stride"));
                            }
                        }
                    }
                }
            }
            out.push(DxilResourceBinding {
                resource_class: (*class_name).to_string(),
                local_id,
                name,
                space,
                lower_bound,
                range_size,
                shape_kind,
                structured_stride,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod malformed_tests {
    use super::*;

    fn record(code: u64, ops: &[u64]) -> BitcodeRecord {
        BitcodeRecord {
            code,
            ops: ops.to_vec(),
            blob: None,
        }
    }

    fn decode(records: Vec<BitcodeRecord>) -> Result<DxilFunction, DxilError> {
        let mut types = vec![
            LlvmType::Void,
            LlvmType::Function {
                ret: 0,
                params: vec![],
                is_vararg: false,
            },
        ];
        let values = [LlvmValue::Function {
            name: "entry".into(),
            fn_ty: 1,
            ptr_ty: 1,
            is_proto: false,
        }];
        decode_function_block(
            &BitcodeBlock {
                id: 12,
                records,
                subblocks: vec![],
            },
            0,
            true,
            &mut types,
            &values,
            &[],
        )
    }

    fn decode_memory(code: u64, ops: &[u64]) -> Result<(DxilFunction, Vec<LlvmType>), DxilError> {
        let mut types = vec![
            LlvmType::Void,
            LlvmType::Function {
                ret: 0,
                params: vec![],
                is_vararg: false,
            },
            LlvmType::Pointer(3, 3),
            LlvmType::Int(32),
            LlvmType::Vector(4, 3),
            LlvmType::Vector(2, 3),
        ];
        let values = vec![
            LlvmValue::Function {
                name: "main".into(),
                fn_ty: 1,
                ptr_ty: 1,
                is_proto: false,
            },
            LlvmValue::Global {
                name: "g".into(),
                ty: 2,
                is_constant: false,
                initializer: None,
            },
            LlvmValue::Constant {
                ty: 3,
                val: LlvmConst::Int(1),
            },
            LlvmValue::Constant {
                ty: 4,
                val: LlvmConst::Undef,
            },
            LlvmValue::Constant {
                ty: 5,
                val: LlvmConst::Null,
            },
        ];
        let records = vec![record(1, &[1]), record(code, ops), record(10, &[])];
        let f = decode_function_block(
            &BitcodeBlock {
                id: 12,
                records,
                subblocks: vec![],
            },
            0,
            false,
            &mut types,
            &values,
            &[],
        )?;
        Ok((f, types))
    }

    #[test]
    fn dx_atomic_record_layouts_and_result_types() {
        for (code, ops, result) in [
            (8, &[3, 3, 4][..], 5),
            (19, &[3, 3, 2, 64], 6),
            (41, &[1, 3, 1, 0, 3, 1], 3),
            (42, &[1, 2, 1, 1, 4, 1], 0),
            (45, &[1, 2, 1, 1, 4, 1], 0),
            (36, &[5, 1], 0),
            (37, &[1, 2, 2, 0, 6, 1], 3),
            (38, &[1, 2, 1, 0, 2, 1], 3),
        ] {
            let (f, types) = decode_memory(code, ops).unwrap();
            let inst = &f.blocks[0].instructions[0];
            assert_eq!(inst.result_ty, result, "opcode {code}: {types:?}");
        }
        let (f, types) = decode_memory(46, &[1, 2, 2, 1, 6, 1, 3, 1]).unwrap();
        let inst = &f.blocks[0].instructions[0];
        assert!(
            matches!(&types[inst.result_ty], LlvmType::Struct { fields,.. } if fields[0]==3 && types[fields[1]]==LlvmType::Int(1))
        );
        assert!(matches!(
            inst.op,
            DxilOp::CmpXchg {
                weak: true,
                is_volatile: true,
                success_ord: 6,
                failure_ord: 3,
                ..
            }
        ));
    }

    #[test]
    fn dx_invalid_memory_records_report_decode_errors() {
        for (code, ops) in [
            (8, &[3, 3][..]),
            (8, &[2, 2, 4]),
            (8, &[3, 3, 4, 0]),
            (36, &[5]),
            (36, &[3, 99]),
            (38, &[1, 2]),
            (38, &[1, 2, 88, 0, 2, 1]),
            (38, &[2, 2, 0, 0, 2, 1]),
            (41, &[1]),
            (41, &[1, 1, 0, 4, 1]),
            (42, &[1, 2, 0, 0, 4, 1]),
            (42, &[1, 2, 1, 0, 3, 1]),
            (46, &[1, 2, 2, 1, 2]),
            (46, &[1, 2, 2, 0, 2, 1, 6, 1]),
            (37, &[1, 2, 2, 0, 6, 1, 3, 2]),
            (19, &[3, 3, 2, 0]),
            (19, &[999, 3, 2, 64]),
            (43, &[0, 4, 1, 2]),
        ] {
            assert!(
                decode_memory(code, ops).is_err(),
                "accepted {code}: {ops:?}"
            );
        }
    }

    #[test]
    fn rejects_short_records_and_invalid_basic_block_indices() {
        for bad in [
            record(11, &[]),
            record(11, &[0, 0]),
            record(11, &[1]),
            record(12, &[0, 1, 0, 0]),
            record(16, &[0, 1]),
            record(26, &[]),
            record(34, &[0]),
        ] {
            assert!(matches!(
                decode(vec![record(1, &[1]), bad]),
                Err(DxilError::Bitcode(_))
            ));
        }
        assert!(decode(vec![record(1, &[1]), record(10, &[]), record(10, &[])]).is_err());
        assert!(decode(vec![record(1, &[1]), record(10, &[])]).is_ok());
    }

    #[test]
    fn cursor_and_abbreviations_respect_declared_block_end() {
        let mut cursor = BitCursor::new(&[2]).unwrap();
        assert!(matches!(
            read_define_abbrev(&mut cursor),
            Err(DxilError::Bitcode(_))
        ));
        let mut mid = BitCursor::new(&[0; 8]).unwrap();
        mid.bit_pos = 1;
        mid.limit = 31;
        assert!(mid.read_bytes_aligned(0).is_err());
        let mut field = BitCursor::new(&[0; 4]).unwrap();
        field.limit = 3;
        assert!(field.read_bits(4).is_err());
        assert!(advance(usize::MAX, 1).is_err());
    }

    #[test]
    fn zero_bit_fixed_and_vbr_fields_are_literal_zero() {
        for encoding in [1, 2] {
            let mut cursor = BitCursor::new(&[0]).unwrap();
            assert!(matches!(
                read_scalar_encoding(&mut cursor, encoding),
                Ok(AbbrevOp::Literal(0))
            ));
        }
    }

    #[test]
    fn rejects_invalid_type_graph_and_aggregate_indices() {
        assert!(validate_types(&[LlvmType::Array(2, 1)]).is_err());
        assert!(validate_types(&[LlvmType::Pointer(0, 0)]).is_err());
        let types = [LlvmType::Int(32), LlvmType::Array(2, 0)];
        assert!(extract_agg_type(&types, 1, &[2]).is_err());
        assert_eq!(extract_agg_type(&types, 1, &[1]).unwrap(), 0);
    }

    #[test]
    fn truncated_real_containers_and_bitcode_return_structured_errors() {
        let bytes = include_bytes!("../../passes/tests/fixtures/raw_paths.dxil");
        let container = parse_dxil_container(bytes).unwrap();
        for cut in [0, 3, 20, 31, 36, bytes.len() - 1] {
            assert!(matches!(
                DxilModule::from_bytes(&bytes[..cut]),
                Err(DxilError::Bitcode(_))
            ));
        }
        for cut in [
            5,
            7,
            11,
            container.bitcode.len() / 2,
            container.bitcode.len() - 1,
        ] {
            assert!(matches!(
                parse_bitstream(&container.bitcode[..cut]),
                Err(DxilError::Bitcode(_))
            ));
        }
        let mut bad = bytes.to_vec();
        bad[32..36].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            DxilModule::from_bytes(&bad),
            Err(DxilError::Bitcode(_))
        ));
    }
}
