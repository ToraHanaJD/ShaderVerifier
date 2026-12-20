use crate::canonical_json::{is_valid_sha256_hex, sha256_canonical_json};
use crate::error::IrError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub const CORE_SSA_IR_SCHEMA_VERSION: &str = "core_ssa_ir.v1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProducerInfo {
    pub name: String,
    pub version: String,
    pub frontend_sha256: String,
    pub artifact_sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShaderStage {
    Cs,
    Ps,
    Vs,
    Gs,
    Hs,
    Ds,
    As,
    Ms,
    Lib,
    Unknown,
}

impl ShaderStage {
    pub fn as_str(&self) -> &'static str {
        match self {
            ShaderStage::Cs => "cs",
            ShaderStage::Ps => "ps",
            ShaderStage::Vs => "vs",
            ShaderStage::Gs => "gs",
            ShaderStage::Hs => "hs",
            ShaderStage::Ds => "ds",
            ShaderStage::As => "as",
            ShaderStage::Ms => "ms",
            ShaderStage::Lib => "lib",
            ShaderStage::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum FpModeKind {
    #[default]
    #[serde(rename = "StrictIEEE")]
    StrictIeee,
    #[serde(rename = "GPU_FTZ_DAZ")]
    GpuFtzDaz,
    #[serde(rename = "DualMode_Symbolic")]
    DualModeSymbolic,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FpModel {
    #[serde(default)]
    pub mode: FpModeKind,
    #[serde(default = "default_denorm_preserve")]
    pub fp16_denorm: String,
    #[serde(default = "default_denorm_preserve")]
    pub fp32_denorm: String,
    /// Explicit SPIR-V float-control declarations, distinct from the legacy defaults.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub denorm_pins: BTreeMap<u16, bool>,
    #[serde(default)]
    pub allow_contraction: bool,
    #[serde(default)]
    pub min_precision_as_fp16: bool,
    #[serde(default)]
    pub native_fp16: bool,
}

fn default_denorm_preserve() -> String {
    "preserve".to_string()
}

impl Default for FpModel {
    fn default() -> Self {
        Self {
            mode: FpModeKind::StrictIeee,
            fp16_denorm: "preserve".to_string(),
            fp32_denorm: "preserve".to_string(),
            denorm_pins: BTreeMap::new(),
            allow_contraction: false,
            min_precision_as_fp16: false,
            native_fp16: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionModel {
    pub stage: ShaderStage,
    pub entry_point: String,
    #[serde(default)]
    pub local_size: Option<[u32; 3]>,
    #[serde(default)]
    pub wave_size: Option<u32>,
    #[serde(default)]
    pub fp_model: FpModel,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum IrType {
    Void,
    Bool,
    Int {
        width: u16,
        signed: bool,
    },
    Float {
        width: u16,
    },
    Vector {
        elem: Box<IrType>,
        len: u32,
    },
    Array {
        elem: Box<IrType>,
        len: Option<u64>,
        stride: Option<u32>,
    },
    Struct {
        name: Option<String>,
        fields: Vec<IrType>,
    },
    Pointer {
        storage_class: String,
        pointee: Box<IrType>,
    },
    Opaque {
        name: String,
    },
}

impl IrType {
    /// A component-wise bitcast cannot change scalar width or vector shape.
    /// Bool's storage size is not its logical width.
    pub fn bitcast_shape(&self) -> Option<(Option<u32>, u16)> {
        let (lanes, scalar) = match self {
            Self::Vector { len, elem } if *len != 0 => (Some(*len), elem.as_ref()),
            _ => (None, self),
        };
        match scalar {
            Self::Int { width, .. } if *width > 0 => Some((lanes, *width)),
            Self::Float {
                width: w @ (16 | 32 | 64),
            } => Some((lanes, *w)),
            _ => None,
        }
    }

    /// Check DXIL ResRet<T> against the physical SRV element. Return
    /// component byte width and the in-bounds, enabled data lanes (not status).
    pub fn structured_layout(
        &self,
        res: &ResourceDecl,
        offset: u32,
        mask: Option<u8>,
    ) -> Option<(u32, u8)> {
        if res.kind != ResourceKind::StructuredBufferSrv || res.writable || !res.readable {
            return None;
        }
        let Self::Struct { fields, .. } = self else {
            return None;
        };
        let [first, b, c, d, Self::Int { width: 32, .. }] = fields.as_slice() else {
            return None;
        };
        if first != b || first != c || first != d {
            return None;
        }
        let (None, bits @ (16 | 32 | 64)) = first.bitcast_shape()? else {
            return None;
        };
        let bytes = u32::from(bits) / 8;
        let stride = res.stride_bytes?;
        let available = (stride.checked_sub(offset)? / bytes).min(4);
        if available == 0 || !offset.is_multiple_of(bytes.min(4)) {
            return None;
        }
        let fits = ((1u32 << available) - 1) as u8;
        let enabled = mask.unwrap_or(fits);
        (enabled != 0 && enabled & !fits == 0).then_some((bytes, enabled))
    }

    pub fn byte_size(&self) -> Option<u64> {
        match self {
            IrType::Void => Some(0),
            IrType::Bool => Some(4),
            IrType::Int { width, .. } | IrType::Float { width } => {
                Some(u64::from(*width).div_ceil(8))
            }
            IrType::Vector { elem, len } => elem.byte_size()?.checked_mul(u64::from(*len)),
            IrType::Array { elem, len, stride } => {
                let n = (*len)?;
                if let Some(st) = stride {
                    u64::from(*st).checked_mul(n)
                } else {
                    elem.byte_size()?.checked_mul(n)
                }
            }
            IrType::Struct { fields, .. } => {
                let mut total = 0u64;
                for f in fields {
                    total = total.checked_add(f.byte_size()?)?;
                }
                Some(total)
            }
            IrType::Pointer { .. } | IrType::Opaque { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceKind {
    UniformBuffer,
    StorageBuffer,
    RawBufferSrv,
    RawBufferUav,
    StructuredBufferSrv,
    StructuredBufferUav,
    SampledImage,
    StorageImage,
    Sampler,
    PushConstant,
    InputSignature,
    OutputSignature,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceDecl {
    pub id: String,
    /// Original reflection metadata, independent of any generated display label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reflected_name: Option<String>,
    pub name: String,
    pub kind: ResourceKind,
    #[serde(default)]
    pub set_or_space: u32,
    #[serde(default)]
    pub binding_or_slot: u32,
    pub ty: IrType,
    #[serde(default)]
    pub byte_size: Option<u64>,
    #[serde(default)]
    pub element_count: Option<u64>,
    #[serde(default)]
    pub stride_bytes: Option<u32>,
    #[serde(default)]
    pub readable: bool,
    #[serde(default)]
    pub writable: bool,
    #[serde(default)]
    pub missing_layout_decorations: Vec<String>,
    #[serde(default)]
    pub provenance_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharedMemoryDecl {
    pub id: String,
    pub name: String,
    pub elem_type: IrType,
    pub element_count: Option<u64>,
    pub byte_size: Option<u64>,
    #[serde(default)]
    pub alignment: Option<u32>,
    #[serde(default)]
    pub provenance_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MacroFrame {
    pub macro_name: String,
    pub call_file: String,
    pub call_line: u32,
    #[serde(default)]
    pub call_col: u32,
    #[serde(default)]
    pub def_file: String,
    #[serde(default)]
    pub def_line: u32,
    #[serde(default)]
    pub def_col: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IncludeFrame {
    pub file: String,
    #[serde(default)]
    pub line: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ProvenanceEntry {
    pub id: String,
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub line: u32,
    #[serde(default)]
    pub col: u32,
    #[serde(default)]
    pub end_line: Option<u32>,
    #[serde(default)]
    pub end_col: Option<u32>,
    #[serde(default = "default_role")]
    pub role: String,
    #[serde(default)]
    pub symbol: String,
    #[serde(default)]
    pub macro_stack: Vec<MacroFrame>,
    #[serde(default)]
    pub include_chain: Vec<IncludeFrame>,
    #[serde(default)]
    pub backend_kind: String,
    #[serde(default)]
    pub backend_inst_ref: String,
    #[serde(default)]
    pub artifact_sha256: String,
    #[serde(default)]
    pub mapping_missing: bool,
    #[serde(default)]
    pub mapping_missing_reason: String,
}

fn default_role() -> String {
    "primary".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FpFlags {
    #[serde(default)]
    pub no_nan: bool,
    #[serde(default)]
    pub no_inf: bool,
    #[serde(default)]
    pub no_signed_zeros: bool,
    #[serde(default)]
    pub allow_reassoc: bool,
    #[serde(default)]
    pub allow_contract: bool,
    #[serde(default)]
    pub no_contraction: bool,
    #[serde(default)]
    pub relaxed_precision: bool,
    #[serde(default)]
    pub denorm_mode: Option<String>,
    #[serde(default)]
    pub rounding_mode: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ValueRef {
    Ssa {
        id: String,
    },
    ConstBool {
        value: bool,
    },
    ConstInt {
        value: i64,
        width: u16,
        signed: bool,
    },
    ConstFloat {
        bits: u64,
        width: u16,
    },
    Undef {
        ty: IrType,
    },
}

impl ValueRef {
    pub fn ssa(id: impl Into<String>) -> Self {
        ValueRef::Ssa { id: id.into() }
    }
    pub fn const_u32(v: u32) -> Self {
        ValueRef::ConstInt {
            value: i64::from(v),
            width: 32,
            signed: false,
        }
    }
    pub fn const_i32(v: i32) -> Self {
        ValueRef::ConstInt {
            value: i64::from(v),
            width: 32,
            signed: true,
        }
    }
    pub fn const_f32(v: f32) -> Self {
        ValueRef::ConstFloat {
            bits: u64::from(v.to_bits()),
            width: 32,
        }
    }
    pub fn const_bool(v: bool) -> Self {
        ValueRef::ConstBool { value: v }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CmpPred {
    Eq,
    Ne,
    ULt,
    ULe,
    UGt,
    UGe,
    SLt,
    SLe,
    SGt,
    SGe,
    OEq,
    ONe,
    OLt,
    OLe,
    OGt,
    OGe,
    UEq,
    UNe,
    ULtFp,
    ULeFp,
    UGtFp,
    UGeFp,
    Ord,
    Uno,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MathFunc {
    Sin,
    Cos,
    Tan,
    Acos,
    Asin,
    Atan,
    Exp2,
    Log2,
    Sqrt,
    Rsqrt,
    Rcp,
    Pow,
    Floor,
    Ceil,
    RoundEven,
    Trunc,
    Fract,
    FMin,
    FMax,
    FClamp,
    Saturate,
    Abs,
    Dot,
    Length,
    Normalize,
    Fma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltinKind {
    LocalInvocationId,
    LocalInvocationIndex,
    WorkgroupId,
    GlobalInvocationId,
    NumWorkgroups,
    SubgroupInvocationId,
    SubgroupSize,
    FragCoord,
    FrontFacing,
    HelperInvocation,
    SampleId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DerivativeAxis {
    Dpdx,
    Dpdy,
    Fwidth,
    DpdxFine,
    DpdyFine,
    DpdxCoarse,
    DpdyCoarse,
}

/// Subgroup operations. The execution context supplies the
/// dynamic participation mask. None of these advances a memory epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaveIntrinsic {
    Any,
    All,
    IsFirst,
    PrefixCount,
    PrefixSum,
    Sum,
    /// Scalar FP32 sum with implementation-defined reduction order.
    FSum,
    UMin,
    UMax,
    SMin,
    SMax,
    ReadFirst,
    Ballot,
    BallotBitCount,
    BallotPrefixBitCount,
    BallotInclusiveBitCount,
    Count,
    ReadAt,
    QuadReadAcrossX,
    QuadReadAcrossY,
    QuadReadAcrossDiagonal,
    QuadReadLaneAt,
    And,
    Or,
    Xor,
}

impl WaveIntrinsic {
    pub fn is_quad(self) -> bool {
        matches!(
            self,
            Self::QuadReadAcrossX
                | Self::QuadReadAcrossY
                | Self::QuadReadAcrossDiagonal
                | Self::QuadReadLaneAt
        )
    }

    pub fn is_ballot_count(self) -> bool {
        matches!(
            self,
            Self::BallotBitCount | Self::BallotPrefixBitCount | Self::BallotInclusiveBitCount
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum IrOp {
    CreateHeapHandle {
        heap: DescriptorHeapKind,
        index: ValueRef,
        non_uniform: bool,
    },
    AnnotateHeapHandle {
        handle: ValueRef,
        properties: [u32; 2],
    },
    HeapLoad {
        handle: ValueRef,
        opcode: u32,
        index: ValueRef,
        field_offset: u32,
        mask: Option<u8>,
    },
    Const {
        value: ValueRef,
    },
    Copy {
        src: ValueRef,
    },
    // Integer / Bitwise
    IAdd {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    ISub {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    IMul {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    UDiv {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    SDiv {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    UMod {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    SRem {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    SMod {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    BitAnd {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    BitOr {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    BitXor {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    BitNot {
        src: ValueRef,
    },
    Shl {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    LShr {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    AShr {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    // Floating-point
    FAdd {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    FSub {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    FMul {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    FDiv {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    /// SPIR-V floor remainder, with the sign of the divisor (including zero).
    FMod {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    FRem {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    FNeg {
        src: ValueRef,
    },
    FAbs {
        src: ValueRef,
    },
    Fma {
        a: ValueRef,
        b: ValueRef,
        c: ValueRef,
    },
    // Comparisons & Boolean
    ICmp {
        pred: CmpPred,
        lhs: ValueRef,
        rhs: ValueRef,
    },
    FCmp {
        pred: CmpPred,
        lhs: ValueRef,
        rhs: ValueRef,
    },
    LogicalAnd {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    LogicalOr {
        lhs: ValueRef,
        rhs: ValueRef,
    },
    LogicalNot {
        src: ValueRef,
    },
    Select {
        cond: ValueRef,
        true_val: ValueRef,
        false_val: ValueRef,
    },
    IsNan {
        src: ValueRef,
    },
    IsInf {
        src: ValueRef,
    },
    // Casts & Composites
    Bitcast {
        src: ValueRef,
    },
    ZExt {
        src: ValueRef,
    },
    SExt {
        src: ValueRef,
    },
    Trunc {
        src: ValueRef,
    },
    FpToUi {
        src: ValueRef,
    },
    FpToSi {
        src: ValueRef,
    },
    UiToFp {
        src: ValueRef,
    },
    SiToFp {
        src: ValueRef,
    },
    FpExt {
        src: ValueRef,
    },
    FpTrunc {
        src: ValueRef,
    },
    FpTruncRtz {
        src: ValueRef,
    },
    CompositeConstruct {
        elements: Vec<ValueRef>,
    },
    CompositeExtract {
        composite: ValueRef,
        indices: Vec<u32>,
    },
    CompositeInsert {
        composite: ValueRef,
        value: ValueRef,
        indices: Vec<u32>,
    },
    VectorShuffle {
        v1: ValueRef,
        v2: ValueRef,
        components: Vec<u32>,
    },
    // Math intrinsics
    ExtMath {
        func: MathFunc,
        args: Vec<ValueRef>,
    },
    // Shader I/O & Builtins
    ReadBuiltin {
        builtin: BuiltinKind,
        component: Option<u32>,
    },
    LoadInput {
        sig_id: u32,
        semantic: String,
        semantic_index: u32,
        row: u32,
        col: u32,
    },
    StoreOutput {
        sig_id: u32,
        semantic: String,
        semantic_index: u32,
        row: u32,
        col: u32,
        value: ValueRef,
    },
    // Shared Memory (groupshared / Workgroup)
    LoadShared {
        shared_id: String,
        index: ValueRef,
        member_indices: Vec<u32>,
    },
    StoreShared {
        shared_id: String,
        index: ValueRef,
        member_indices: Vec<u32>,
        value: ValueRef,
    },
    AtomicShared {
        shared_id: String,
        index: ValueRef,
        member_indices: Vec<u32>,
        atomic_op: String,
        value: Option<ValueRef>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        compare_value: Option<ValueRef>,
    },
    // A buffer atomic has a known address and effects on that resource. Its returned value
    // depends on the execution order of other invocations.
    AtomicResource {
        resource_id: String,
        index: ValueRef,
        atomic_op: String,
        value: Option<ValueRef>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        compare_value: Option<ValueRef>,
    },
    /// Immutable one-dimensional scalar table. Elements are raw bits of
    /// the result type. The signed GEP index must lie in [0, elements.len()).
    ConstantLookup {
        index: ValueRef,
        elements: Vec<u32>,
    },
    // Resources (CBV / SRV / UAV / StorageBuffer / UniformBuffer)
    /// DXIL SRV load. Offset is in bytes within one element. A missing mask
    /// means bufferLoad (the extracted lanes determine the access).
    LoadStructured {
        resource_id: String,
        index: ValueRef,
        field_offset: u32,
        mask: Option<u8>,
    },
    LoadResource {
        resource_id: String,
        index: ValueRef,
        component: Option<u32>,
        bounds_checked: bool,
    },
    StoreResource {
        resource_id: String,
        index: ValueRef,
        component: Option<u32>,
        write_mask: u8,
        value: ValueRef,
    },
    // Texture / Derivatives / Sync / Wave / Discard
    TextureSampleImplicitLod {
        texture_id: String,
        sampler_id: Option<String>,
        coord: Vec<ValueRef>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        image_operands: Vec<ValueRef>,
        bias: Option<ValueRef>,
    },
    TextureSampleExplicitLod {
        texture_id: String,
        sampler_id: Option<String>,
        coord: Vec<ValueRef>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        image_operands: Vec<ValueRef>,
        lod: Option<ValueRef>,
    },
    DxilResourceAtomic {
        resource_id: String,
        opcode: u32,
        operands: Vec<ValueRef>,
    },
    TextureStore {
        texture_id: String,
        coord: Vec<ValueRef>,
        values: Vec<ValueRef>,
        write_mask: u8,
    },
    TextureLoad {
        texture_id: String,
        coord: Vec<ValueRef>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        image_operands: Vec<ValueRef>,
        lod: Option<ValueRef>,
    },
    Derivative {
        axis: DerivativeAxis,
        value: ValueRef,
    },
    ControlBarrier {
        exec_scope: String,
        mem_scope: String,
        semantics: u32,
    },
    MemoryBarrier {
        mem_scope: String,
        semantics: u32,
    },
    WaveOp {
        wave_kind: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        intrinsic: Option<WaveIntrinsic>,
        args: Vec<ValueRef>,
    },
    Discard {
        cond: Option<ValueRef>,
    },
    Call {
        callee: String,
        args: Vec<ValueRef>,
    },
    Frontier {
        intrinsic: crate::FrontierOp,
        operands: Vec<ValueRef>,
    },
    // Mandatory fail-closed unmodeled instruction
    Opaque {
        op_name: String,
        reason: String,
        operands: Vec<ValueRef>,
        #[serde(default)]
        has_side_effects: bool,
    },
}

impl IrOp {
    pub fn referenced_ssa_ids(&self) -> Vec<&str> {
        fn push_ref<'a>(out: &mut Vec<&'a str>, v: &'a ValueRef) {
            if let ValueRef::Ssa { id } = v {
                out.push(id.as_str());
            }
        }
        let mut out = Vec::new();
        match self {
            IrOp::CreateHeapHandle { index, .. } => push_ref(&mut out, index),
            IrOp::AnnotateHeapHandle { handle, .. } => push_ref(&mut out, handle),
            IrOp::HeapLoad { handle, index, .. } => {
                push_ref(&mut out, handle);
                push_ref(&mut out, index);
            }
            IrOp::Const { value } => push_ref(&mut out, value),
            IrOp::Copy { src }
            | IrOp::BitNot { src }
            | IrOp::FNeg { src }
            | IrOp::FAbs { src }
            | IrOp::LogicalNot { src }
            | IrOp::IsNan { src }
            | IrOp::IsInf { src }
            | IrOp::Bitcast { src }
            | IrOp::ZExt { src }
            | IrOp::SExt { src }
            | IrOp::Trunc { src }
            | IrOp::FpToUi { src }
            | IrOp::FpToSi { src }
            | IrOp::UiToFp { src }
            | IrOp::SiToFp { src }
            | IrOp::FpExt { src }
            | IrOp::FpTrunc { src }
            | IrOp::FpTruncRtz { src } => push_ref(&mut out, src),
            IrOp::IAdd { lhs, rhs }
            | IrOp::ISub { lhs, rhs }
            | IrOp::IMul { lhs, rhs }
            | IrOp::UDiv { lhs, rhs }
            | IrOp::SDiv { lhs, rhs }
            | IrOp::UMod { lhs, rhs }
            | IrOp::SRem { lhs, rhs }
            | IrOp::SMod { lhs, rhs }
            | IrOp::BitAnd { lhs, rhs }
            | IrOp::BitOr { lhs, rhs }
            | IrOp::BitXor { lhs, rhs }
            | IrOp::Shl { lhs, rhs }
            | IrOp::LShr { lhs, rhs }
            | IrOp::AShr { lhs, rhs }
            | IrOp::FAdd { lhs, rhs }
            | IrOp::FSub { lhs, rhs }
            | IrOp::FMul { lhs, rhs }
            | IrOp::FDiv { lhs, rhs }
            | IrOp::FRem { lhs, rhs }
            | IrOp::FMod { lhs, rhs }
            | IrOp::ICmp { lhs, rhs, .. }
            | IrOp::FCmp { lhs, rhs, .. }
            | IrOp::LogicalAnd { lhs, rhs }
            | IrOp::LogicalOr { lhs, rhs } => {
                push_ref(&mut out, lhs);
                push_ref(&mut out, rhs);
            }
            IrOp::Fma { a, b, c } => {
                push_ref(&mut out, a);
                push_ref(&mut out, b);
                push_ref(&mut out, c);
            }
            IrOp::Select {
                cond,
                true_val,
                false_val,
            } => {
                push_ref(&mut out, cond);
                push_ref(&mut out, true_val);
                push_ref(&mut out, false_val);
            }
            IrOp::CompositeConstruct { elements } => {
                for e in elements {
                    push_ref(&mut out, e);
                }
            }
            IrOp::CompositeExtract { composite, .. } => push_ref(&mut out, composite),
            IrOp::CompositeInsert {
                composite, value, ..
            } => {
                push_ref(&mut out, composite);
                push_ref(&mut out, value);
            }
            IrOp::VectorShuffle { v1, v2, .. } => {
                push_ref(&mut out, v1);
                push_ref(&mut out, v2);
            }
            IrOp::ExtMath { args, .. } | IrOp::WaveOp { args, .. } | IrOp::Call { args, .. } => {
                for a in args {
                    push_ref(&mut out, a);
                }
            }
            IrOp::ReadBuiltin { .. }
            | IrOp::LoadInput { .. }
            | IrOp::ControlBarrier { .. }
            | IrOp::MemoryBarrier { .. } => {}
            IrOp::StoreOutput { value, .. } => push_ref(&mut out, value),
            IrOp::LoadShared { index, .. } => push_ref(&mut out, index),
            IrOp::StoreShared { index, value, .. } => {
                push_ref(&mut out, index);
                push_ref(&mut out, value);
            }
            IrOp::AtomicShared {
                index,
                value,
                compare_value,
                ..
            }
            | IrOp::AtomicResource {
                index,
                value,
                compare_value,
                ..
            } => {
                push_ref(&mut out, index);
                for v in value.iter().chain(compare_value) {
                    push_ref(&mut out, v);
                }
            }
            IrOp::ConstantLookup { index, .. }
            | IrOp::LoadResource { index, .. }
            | IrOp::LoadStructured { index, .. } => push_ref(&mut out, index),
            IrOp::StoreResource { index, value, .. } => {
                push_ref(&mut out, index);
                push_ref(&mut out, value);
            }
            IrOp::TextureSampleImplicitLod {
                coord,
                image_operands,
                bias,
                ..
            } => {
                for c in coord.iter().chain(image_operands) {
                    push_ref(&mut out, c);
                }
                if let Some(b) = bias {
                    push_ref(&mut out, b);
                }
            }
            IrOp::TextureSampleExplicitLod {
                coord,
                image_operands,
                lod,
                ..
            } => {
                for c in coord.iter().chain(image_operands) {
                    push_ref(&mut out, c);
                }
                if let Some(lod) = lod {
                    push_ref(&mut out, lod);
                }
            }
            IrOp::TextureStore { coord, values, .. } => {
                for v in coord.iter().chain(values) {
                    push_ref(&mut out, v);
                }
            }
            IrOp::TextureLoad {
                coord,
                image_operands,
                lod,
                ..
            } => {
                for c in coord.iter().chain(image_operands) {
                    push_ref(&mut out, c);
                }
                if let Some(l) = lod {
                    push_ref(&mut out, l);
                }
            }
            IrOp::Derivative { value, .. } => push_ref(&mut out, value),
            IrOp::Discard { cond } => {
                if let Some(c) = cond {
                    push_ref(&mut out, c);
                }
            }
            IrOp::Frontier { operands, .. }
            | IrOp::DxilResourceAtomic { operands, .. }
            | IrOp::Opaque { operands, .. } => {
                for o in operands {
                    push_ref(&mut out, o);
                }
            }
        }
        out
    }

    pub fn is_opaque(&self) -> bool {
        matches!(self, IrOp::Opaque { .. })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrInst {
    #[serde(default)]
    pub result: Option<String>,
    #[serde(default)]
    pub ty: Option<IrType>,
    pub op: IrOp,
    #[serde(default)]
    pub fp_flags: Option<FpFlags>,
    #[serde(default)]
    pub provenance_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhiIncoming {
    pub block: String,
    pub value: ValueRef,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhiNode {
    pub result: String,
    pub ty: IrType,
    pub incomings: Vec<PhiIncoming>,
    #[serde(default)]
    pub provenance_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StructuredControl {
    LoopMerge {
        merge_block: String,
        continue_block: String,
        #[serde(default)]
        max_unroll_hint: Option<u32>,
    },
    SelectionMerge {
        merge_block: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum IrTerminator {
    Return {
        #[serde(default)]
        value: Option<ValueRef>,
    },
    Branch {
        target: String,
    },
    CondBranch {
        cond: ValueRef,
        true_target: String,
        false_target: String,
    },
    Switch {
        selector: ValueRef,
        default_target: String,
        cases: Vec<(i64, String)>,
    },
    Kill,
    Unreachable,
}

impl IrTerminator {
    pub fn targets(&self) -> Vec<&str> {
        match self {
            IrTerminator::Return { .. } | IrTerminator::Kill | IrTerminator::Unreachable => vec![],
            IrTerminator::Branch { target } => vec![target.as_str()],
            IrTerminator::CondBranch {
                true_target,
                false_target,
                ..
            } => vec![true_target.as_str(), false_target.as_str()],
            IrTerminator::Switch {
                default_target,
                cases,
                ..
            } => {
                let mut v = vec![default_target.as_str()];
                for (_, t) in cases {
                    v.push(t.as_str());
                }
                v
            }
        }
    }

    pub fn referenced_ssa_ids(&self) -> Vec<&str> {
        match self {
            IrTerminator::Return {
                value: Some(ValueRef::Ssa { id }),
            }
            | IrTerminator::CondBranch {
                cond: ValueRef::Ssa { id },
                ..
            }
            | IrTerminator::Switch {
                selector: ValueRef::Ssa { id },
                ..
            } => vec![id.as_str()],
            _ => vec![],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrBlock {
    pub id: String,
    #[serde(default)]
    pub phis: Vec<PhiNode>,
    #[serde(default)]
    pub structured_control: Option<StructuredControl>,
    #[serde(default)]
    pub instructions: Vec<IrInst>,
    pub terminator: IrTerminator,
}

impl IrBlock {
    /// Visit uses only, including PHI edge operands and the terminator.
    pub fn visit_operands_mut(&mut self, mut visit: impl FnMut(&mut ValueRef)) {
        for phi in &mut self.phis {
            for inc in &mut phi.incomings {
                visit(&mut inc.value);
            }
        }
        for inst in &mut self.instructions {
            match &mut inst.op {
                IrOp::CreateHeapHandle { index, .. } => visit(index),
                IrOp::AnnotateHeapHandle { handle, .. } => visit(handle),
                IrOp::HeapLoad { handle, index, .. } => {
                    visit(handle);
                    visit(index);
                }
                IrOp::Const { value } => visit(value),
                IrOp::Copy { src }
                | IrOp::BitNot { src }
                | IrOp::FNeg { src }
                | IrOp::FAbs { src }
                | IrOp::LogicalNot { src }
                | IrOp::IsNan { src }
                | IrOp::IsInf { src }
                | IrOp::Bitcast { src }
                | IrOp::ZExt { src }
                | IrOp::SExt { src }
                | IrOp::Trunc { src }
                | IrOp::FpToUi { src }
                | IrOp::FpToSi { src }
                | IrOp::UiToFp { src }
                | IrOp::SiToFp { src }
                | IrOp::FpExt { src }
                | IrOp::FpTrunc { src }
                | IrOp::FpTruncRtz { src } => visit(src),
                IrOp::IAdd { lhs, rhs }
                | IrOp::ISub { lhs, rhs }
                | IrOp::IMul { lhs, rhs }
                | IrOp::UDiv { lhs, rhs }
                | IrOp::SDiv { lhs, rhs }
                | IrOp::UMod { lhs, rhs }
                | IrOp::SRem { lhs, rhs }
                | IrOp::SMod { lhs, rhs }
                | IrOp::BitAnd { lhs, rhs }
                | IrOp::BitOr { lhs, rhs }
                | IrOp::BitXor { lhs, rhs }
                | IrOp::Shl { lhs, rhs }
                | IrOp::LShr { lhs, rhs }
                | IrOp::AShr { lhs, rhs }
                | IrOp::FAdd { lhs, rhs }
                | IrOp::FSub { lhs, rhs }
                | IrOp::FMul { lhs, rhs }
                | IrOp::FDiv { lhs, rhs }
                | IrOp::FRem { lhs, rhs }
                | IrOp::FMod { lhs, rhs }
                | IrOp::ICmp { lhs, rhs, .. }
                | IrOp::FCmp { lhs, rhs, .. }
                | IrOp::LogicalAnd { lhs, rhs }
                | IrOp::LogicalOr { lhs, rhs } => {
                    visit(lhs);
                    visit(rhs);
                }
                IrOp::Fma { a, b, c } => {
                    visit(a);
                    visit(b);
                    visit(c);
                }
                IrOp::Select {
                    cond,
                    true_val,
                    false_val,
                } => {
                    visit(cond);
                    visit(true_val);
                    visit(false_val);
                }
                IrOp::CompositeConstruct { elements } => {
                    for e in elements {
                        visit(e);
                    }
                }
                IrOp::CompositeExtract { composite, .. } => visit(composite),
                IrOp::CompositeInsert {
                    composite, value, ..
                } => {
                    visit(composite);
                    visit(value);
                }
                IrOp::VectorShuffle { v1, v2, .. } => {
                    visit(v1);
                    visit(v2);
                }
                IrOp::ExtMath { args, .. }
                | IrOp::WaveOp { args, .. }
                | IrOp::Call { args, .. } => {
                    for a in args {
                        visit(a);
                    }
                }
                IrOp::StoreOutput { value, .. } => visit(value),
                IrOp::LoadShared { index, .. }
                | IrOp::LoadResource { index, .. }
                | IrOp::ConstantLookup { index, .. }
                | IrOp::LoadStructured { index, .. } => visit(index),
                IrOp::StoreShared { index, value, .. }
                | IrOp::StoreResource { index, value, .. } => {
                    visit(index);
                    visit(value);
                }
                IrOp::AtomicShared {
                    index,
                    value,
                    compare_value,
                    ..
                }
                | IrOp::AtomicResource {
                    index,
                    value,
                    compare_value,
                    ..
                } => {
                    visit(index);
                    for v in value.iter_mut().chain(compare_value) {
                        visit(v);
                    }
                }
                IrOp::TextureSampleImplicitLod {
                    coord,
                    image_operands,
                    bias,
                    ..
                } => {
                    for c in coord.iter_mut().chain(image_operands) {
                        visit(c);
                    }
                    if let Some(b) = bias {
                        visit(b);
                    }
                }
                IrOp::TextureSampleExplicitLod {
                    coord,
                    image_operands,
                    lod,
                    ..
                } => {
                    for c in coord.iter_mut().chain(image_operands) {
                        visit(c);
                    }
                    if let Some(lod) = lod {
                        visit(lod);
                    }
                }
                IrOp::TextureStore { coord, values, .. } => {
                    for v in coord.iter_mut().chain(values) {
                        visit(v);
                    }
                }
                IrOp::TextureLoad {
                    coord,
                    image_operands,
                    lod,
                    ..
                } => {
                    for c in coord.iter_mut().chain(image_operands) {
                        visit(c);
                    }
                    if let Some(l) = lod {
                        visit(l);
                    }
                }
                IrOp::Derivative { value, .. } => visit(value),
                IrOp::Discard { cond } => {
                    if let Some(c) = cond {
                        visit(c);
                    }
                }
                IrOp::Frontier { operands, .. }
                | IrOp::DxilResourceAtomic { operands, .. }
                | IrOp::Opaque { operands, .. } => {
                    for o in operands {
                        visit(o);
                    }
                }
                IrOp::ReadBuiltin { .. }
                | IrOp::LoadInput { .. }
                | IrOp::ControlBarrier { .. }
                | IrOp::MemoryBarrier { .. } => {}
            }
        }
        match &mut self.terminator {
            IrTerminator::Return { value: Some(v) }
            | IrTerminator::CondBranch { cond: v, .. }
            | IrTerminator::Switch { selector: v, .. } => visit(v),
            _ => {}
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IrParam {
    pub id: String,
    pub name: String,
    pub ty: IrType,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrFunction {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub is_entry: bool,
    #[serde(default)]
    pub params: Vec<IrParam>,
    pub return_type: IrType,
    pub blocks: Vec<IrBlock>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoreSsaIr {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontier: Option<crate::FrontierMetadata>,
    pub schema_version: String,
    pub producer: ProducerInfo,
    pub unit_id: String,
    pub execution_model: ExecutionModel,
    #[serde(default)]
    pub resources: Vec<ResourceDecl>,
    #[serde(default)]
    pub shared_memory: Vec<SharedMemoryDecl>,
    #[serde(default)]
    pub provenance_table: Vec<ProvenanceEntry>,
    pub functions: Vec<IrFunction>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DescriptorHeapKind {
    ResourceHeap,
    SamplerHeap,
}

impl CoreSsaIr {
    pub fn uses_descriptor_heap(&self) -> bool {
        self.functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.instructions)
            .any(|i| {
                matches!(
                    i.op,
                    IrOp::CreateHeapHandle { .. }
                        | IrOp::AnnotateHeapHandle { .. }
                        | IrOp::HeapLoad { .. }
                )
            })
    }
    pub fn canonical_sha256(&self) -> Result<String, IrError> {
        sha256_canonical_json(self)
    }

    pub fn entry_function(&self) -> Option<&IrFunction> {
        self.functions.iter().find(|f| f.is_entry).or_else(|| {
            self.functions
                .iter()
                .find(|f| f.name == self.execution_model.entry_point)
        })
    }

    pub fn provenance_by_id(&self, id: &str) -> Option<&ProvenanceEntry> {
        self.provenance_table.iter().find(|p| p.id == id)
    }

    pub fn shared_by_id(&self, id: &str) -> Option<&SharedMemoryDecl> {
        self.shared_memory.iter().find(|s| s.id == id)
    }

    pub fn resource_by_id(&self, id: &str) -> Option<&ResourceDecl> {
        self.resources.iter().find(|r| r.id == id)
    }
}

fn contains_timestamp_key(val: &Value) -> Option<String> {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                if k.to_ascii_lowercase().contains("timestamp") {
                    return Some(k.clone());
                }
                if let Some(found) = contains_timestamp_key(v) {
                    return Some(found);
                }
            }
            None
        }
        Value::Array(arr) => {
            for item in arr {
                if let Some(found) = contains_timestamp_key(item) {
                    return Some(found);
                }
            }
            None
        }
        _ => None,
    }
}

/// Parse and strictly validate a `core_ssa_ir.v1` JSON document.
pub fn parse_and_validate_core_ir(json_str: &str) -> Result<CoreSsaIr, IrError> {
    let raw: Value = serde_json::from_str(json_str)?;
    if let Some(bad_key) = contains_timestamp_key(&raw) {
        return Err(IrError::Schema(format!(
            "core_ssa_ir.v1 must not contain timestamp field '{bad_key}'"
        )));
    }
    // Decode the original bytes so duplicate typed fields cannot be hidden by Value.
    drop(raw);
    let ir: CoreSsaIr = serde_json::from_str(json_str)?;
    validate_core_ir(&ir)?;
    Ok(ir)
}

/// Strictly validate `core_ssa_ir.v1` schema invariants and SSA form.
pub fn validate_core_ir(ir: &CoreSsaIr) -> Result<(), IrError> {
    if ir.schema_version != CORE_SSA_IR_SCHEMA_VERSION {
        return Err(IrError::Schema(format!(
            "expected schema_version '{}', got '{}'",
            CORE_SSA_IR_SCHEMA_VERSION, ir.schema_version
        )));
    }
    if ir.producer.name.trim().is_empty() || ir.producer.version.trim().is_empty() {
        return Err(IrError::Schema(
            "producer.name and producer.version must be non-empty".into(),
        ));
    }
    if !is_valid_sha256_hex(&ir.producer.frontend_sha256) {
        return Err(IrError::Schema(format!(
            "producer.frontend_sha256 is not a valid 64-hex SHA-256: '{}'",
            ir.producer.frontend_sha256
        )));
    }
    if !is_valid_sha256_hex(&ir.producer.artifact_sha256) {
        return Err(IrError::Schema(format!(
            "producer.artifact_sha256 is not a valid 64-hex SHA-256: '{}'",
            ir.producer.artifact_sha256
        )));
    }
    if ir.unit_id.trim().is_empty() {
        return Err(IrError::Schema("unit_id must be non-empty".into()));
    }
    if ir.execution_model.entry_point.trim().is_empty() {
        return Err(IrError::Schema(
            "execution_model.entry_point must be non-empty".into(),
        ));
    }
    if ir
        .execution_model
        .local_size
        .is_some_and(|size| size.contains(&0))
    {
        return Err(IrError::Schema(
            "workgroup dimensions must be positive".into(),
        ));
    }
    let fp = &ir.execution_model.fp_model;
    if fp.denorm_pins.keys().any(|w| !matches!(w, 16 | 32))
        || [&fp.fp16_denorm, &fp.fp32_denorm]
            .iter()
            .any(|v| !matches!(v.as_str(), "ftz" | "preserve"))
    {
        return Err(IrError::Schema("invalid denormal mode or precision".into()));
    }
    if ir.functions.is_empty() {
        return Err(IrError::Schema(
            "core_ssa_ir.v1 must contain at least one function".into(),
        ));
    }

    let mut prov_ids = BTreeSet::new();
    for p in &ir.provenance_table {
        if p.id.is_empty() || !prov_ids.insert(p.id.as_str()) {
            return Err(IrError::Schema(format!(
                "duplicate or empty provenance_table id '{}'",
                p.id
            )));
        }
    }

    let mut res_ids = BTreeSet::new();
    for r in &ir.resources {
        if r.id.is_empty() || !res_ids.insert(r.id.as_str()) {
            return Err(IrError::Schema(format!(
                "duplicate or empty resource id '{}'",
                r.id
            )));
        }
        if let Some(pid) = &r.provenance_id {
            if !prov_ids.contains(pid.as_str()) {
                return Err(IrError::Schema(format!(
                    "resource '{}' references unknown provenance_id '{pid}'",
                    r.id
                )));
            }
        }
    }

    let mut shared_ids = BTreeSet::new();
    for s in &ir.shared_memory {
        if s.id.is_empty() || !shared_ids.insert(s.id.as_str()) {
            return Err(IrError::Schema(format!(
                "duplicate or empty shared_memory id '{}'",
                s.id
            )));
        }
        if let Some(pid) = &s.provenance_id {
            if !prov_ids.contains(pid.as_str()) {
                return Err(IrError::Schema(format!(
                    "shared_memory '{}' references unknown provenance_id '{pid}'",
                    s.id
                )));
            }
        }
    }

    if ir.entry_function().is_none() || ir.functions.iter().filter(|f| f.is_entry).count() > 1 {
        return Err(IrError::Ssa("missing or ambiguous entry function".into()));
    }
    let mut functions = BTreeSet::new();
    for func in &ir.functions {
        if func.id.is_empty() || !functions.insert(&func.id) {
            return Err(IrError::Ssa(format!(
                "duplicate or empty function id '{}'",
                func.id
            )));
        }
        if func.blocks.is_empty() {
            return Err(IrError::Ssa(format!(
                "function '{}' has no basic blocks",
                func.name
            )));
        }
        let mut block_ids = BTreeSet::new();
        for blk in &func.blocks {
            if blk.id.is_empty() || !block_ids.insert(blk.id.as_str()) {
                return Err(IrError::Ssa(format!(
                    "function '{}' has duplicate or empty block id '{}'",
                    func.name, blk.id
                )));
            }
        }

        let preds = cfg_predecessors(func)?;

        // Collect all SSA definitions (strict single assignment).
        let mut defined = BTreeSet::new();
        for p in &func.params {
            if p.id.is_empty() || !defined.insert(p.id.as_str()) {
                return Err(IrError::Ssa(format!(
                    "function '{}' duplicate parameter SSA id '{}'",
                    func.name, p.id
                )));
            }
        }
        for blk in &func.blocks {
            for phi in &blk.phis {
                if phi.result.is_empty() || !defined.insert(phi.result.as_str()) {
                    return Err(IrError::Ssa(format!(
                        "function '{}' duplicate phi SSA id '{}'",
                        func.name, phi.result
                    )));
                }
                if let Some(pid) = &phi.provenance_id {
                    if !prov_ids.contains(pid.as_str()) {
                        return Err(IrError::Schema(format!(
                            "phi '{}' references unknown provenance_id '{pid}'",
                            phi.result
                        )));
                    }
                }
                let blk_preds = preds.get(blk.id.as_str()).cloned().unwrap_or_default();
                for inc in &phi.incomings {
                    if !block_ids.contains(inc.block.as_str()) {
                        return Err(IrError::Ssa(format!(
                            "phi '{}' in block '{}' references unknown incoming block '{}'",
                            phi.result, blk.id, inc.block
                        )));
                    }
                    if !blk_preds.is_empty() && !blk_preds.contains(inc.block.as_str()) {
                        return Err(IrError::Ssa(format!(
                            "phi '{}' in block '{}' incoming block '{}' is not a CFG predecessor",
                            phi.result, blk.id, inc.block
                        )));
                    }
                }
            }
            for inst in &blk.instructions {
                if let Some(res) = &inst.result {
                    if res.is_empty() || !defined.insert(res.as_str()) {
                        return Err(IrError::Ssa(format!(
                            "function '{}' duplicate instruction SSA id '{res}'",
                            func.name
                        )));
                    }
                }
                if let Some(pid) = &inst.provenance_id {
                    if !prov_ids.contains(pid.as_str()) {
                        return Err(IrError::Schema(format!(
                            "instruction in block '{}' references unknown provenance_id '{pid}'",
                            blk.id
                        )));
                    }
                }
                match &inst.op {
                    IrOp::LoadStructured {
                        resource_id,
                        field_offset,
                        mask,
                        ..
                    } => {
                        let layout = ir.resource_by_id(resource_id).and_then(|r| {
                            inst.ty.as_ref()?.structured_layout(r, *field_offset, *mask)
                        });
                        if layout.is_none() {
                            return Err(IrError::Schema(format!(
                                "invalid structured read of {resource_id}"
                            )));
                        }
                    }
                    IrOp::Call { callee, args } => {
                        let targets: Vec<_> = ir
                            .functions
                            .iter()
                            .filter(|f| f.id == *callee || f.name == *callee)
                            .collect();
                        if targets.len() != 1 || targets[0].params.len() != args.len() {
                            return Err(IrError::Ssa(format!(
                                "unknown, ambiguous or invalid call to {callee}"
                            )));
                        }
                    }
                    IrOp::LoadShared { shared_id, .. }
                    | IrOp::StoreShared { shared_id, .. }
                    | IrOp::AtomicShared { shared_id, .. } => {
                        if !shared_ids.contains(shared_id.as_str()) {
                            return Err(IrError::Schema(format!(
                                "instruction references unknown shared_memory id '{shared_id}'"
                            )));
                        }
                    }
                    IrOp::DxilResourceAtomic { resource_id, .. }
                    | IrOp::AtomicResource { resource_id, .. }
                    | IrOp::LoadResource { resource_id, .. }
                    | IrOp::StoreResource { resource_id, .. }
                        if !res_ids.contains(resource_id.as_str()) =>
                    {
                        return Err(IrError::Schema(format!(
                            "instruction references unknown resource id '{resource_id}'"
                        )));
                    }
                    _ => {}
                }
            }
        }

        validate_dominance(func, &preds)?;
        validate_numeric_ops(func)?;
    }

    Ok(())
}

fn validate_numeric_ops(func: &IrFunction) -> Result<(), IrError> {
    let instructions = || func.blocks.iter().flat_map(|b| &b.instructions);
    let types: BTreeMap<_, _> = func
        .params
        .iter()
        .map(|p| (&p.id, &p.ty))
        .chain(
            func.blocks
                .iter()
                .flat_map(|b| &b.phis)
                .map(|p| (&p.result, &p.ty)),
        )
        .chain(instructions().filter_map(|i| i.result.as_ref().zip(i.ty.as_ref())))
        .collect();
    // A sort mismatch cannot be repaired by inventing a zero operand.
    // DXIL signless integers use the opcode, not the type, for signedness.
    let numeric = |ty: &IrType| {
        let (len, width) = ty.bitcast_shape()?;
        let elem = match ty {
            IrType::Vector { elem, .. } => elem.as_ref(),
            other => other,
        };
        Some((matches!(elem, IrType::Float { .. }), len, width))
    };
    let operand = |v: &ValueRef| match v {
        ValueRef::Ssa { id } => types.get(id).and_then(|ty| numeric(ty)),
        ValueRef::Undef { ty } => numeric(ty),
        ValueRef::ConstInt { width, .. } => Some((false, None, *width)),
        ValueRef::ConstFloat { width, .. } => Some((true, None, *width)),
        _ => None,
    };
    for inst in instructions() {
        if let IrOp::ConstantLookup { index, elements } = &inst.op {
            let width = match inst.ty {
                Some(
                    IrType::Int {
                        width: w @ (8 | 16 | 32),
                        ..
                    }
                    | IrType::Float {
                        width: w @ (16 | 32),
                    },
                ) => w,
                _ => return Err(IrError::Ssa("invalid constant table result type".into())),
            };
            if inst.result.is_none()
                || !(1..=256).contains(&elements.len())
                || elements.iter().any(|&v| u64::from(v) >= 1u64 << width)
                || !matches!(operand(index), Some((false, None, 8 | 16 | 32 | 64)))
                || matches!(index, ValueRef::Undef { .. })
            {
                return Err(IrError::Ssa("invalid constant table or index".into()));
            }
        }
        let division = match &inst.op {
            IrOp::UDiv { lhs, rhs }
            | IrOp::SDiv { lhs, rhs }
            | IrOp::UMod { lhs, rhs }
            | IrOp::SMod { lhs, rhs }
            | IrOp::SRem { lhs, rhs } => Some((false, lhs, rhs)),
            IrOp::FDiv { lhs, rhs } | IrOp::FRem { lhs, rhs } | IrOp::FMod { lhs, rhs } => {
                Some((true, lhs, rhs))
            }
            _ => None,
        };
        if let Some((fp, lhs, rhs)) = division {
            let shape = inst.ty.as_ref().and_then(numeric);
            if !matches!(shape, Some((is_fp, _, 1..=64)) if is_fp==fp)
                || operand(lhs) != shape
                || operand(rhs) != shape
            {
                return Err(IrError::Ssa(format!(
                    "invalid division/remainder type or width at {:?}",
                    inst.result
                )));
            }
        }
        let IrOp::Bitcast { src } = &inst.op else {
            continue;
        };
        let shape = match src {
            ValueRef::Ssa { id } => types.get(id).and_then(|t| t.bitcast_shape()),
            ValueRef::Undef { ty } => ty.bitcast_shape(),
            ValueRef::ConstInt { width, .. } => Some((None, *width)),
            ValueRef::ConstFloat {
                width: w @ (16 | 32 | 64),
                ..
            } => Some((None, *w)),
            _ => None,
        };
        if shape.is_none() || shape != inst.ty.as_ref().and_then(IrType::bitcast_shape) {
            return Err(IrError::Ssa(format!(
                "invalid bitcast width or shape at {:?}",
                inst.result
            )));
        }
    }
    Ok(())
}

fn cfg_predecessors(func: &IrFunction) -> Result<BTreeMap<&str, BTreeSet<&str>>, IrError> {
    // Build CFG predecessor map & check targets.
    let mut preds: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for blk in &func.blocks {
        preds.entry(blk.id.as_str()).or_default();
    }
    for blk in &func.blocks {
        for tgt in blk.terminator.targets() {
            if !preds.contains_key(tgt) {
                return Err(IrError::Ssa(format!(
                    "function '{}' block '{}' branches to missing target '{tgt}'",
                    func.name, blk.id
                )));
            }
            preds.entry(tgt).or_default().insert(blk.id.as_str());
        }
        if let Some(sc) = &blk.structured_control {
            match sc {
                StructuredControl::LoopMerge {
                    merge_block,
                    continue_block,
                    ..
                } => {
                    if !preds.contains_key(merge_block.as_str())
                        || !preds.contains_key(continue_block.as_str())
                    {
                        return Err(IrError::Ssa(format!(
                            "function '{}' block '{}' LoopMerge references missing block",
                            func.name, blk.id
                        )));
                    }
                }
                StructuredControl::SelectionMerge { merge_block } => {
                    if !preds.contains_key(merge_block.as_str()) {
                        return Err(IrError::Ssa(format!(
                                "function '{}' block '{}' SelectionMerge references missing block '{merge_block}'",
                                func.name, blk.id
                            )));
                    }
                }
            }
        }
    }

    Ok(preds)
}

/// Recheck the CFG after a frontend rewrites edges and PHI operands.
pub fn validate_function_cfg(func: &IrFunction) -> Result<(), IrError> {
    let preds = cfg_predecessors(func)?;
    if preds.is_empty() || preds.len() != func.blocks.len() {
        return Err(IrError::Ssa("missing or duplicate block".into()));
    }
    validate_dominance(func, &preds)
}

/// An operand must be available at its use; phi operands are uses at the end of predecessor edges.
fn validate_dominance<'a>(
    func: &'a IrFunction,
    preds: &BTreeMap<&'a str, BTreeSet<&'a str>>,
) -> Result<(), IrError> {
    let entry = func.blocks[0].id.as_str();
    let blocks: BTreeMap<_, _> = func.blocks.iter().map(|b| (b.id.as_str(), b)).collect();
    let mut reachable = BTreeSet::new();
    let mut pending = vec![entry];
    while let Some(id) = pending.pop() {
        if reachable.insert(id) {
            pending.extend(blocks[id].terminator.targets());
        }
    }
    let mut dom = BTreeMap::new();
    for &id in blocks.keys() {
        dom.insert(
            id,
            if id == entry || !reachable.contains(id) {
                BTreeSet::from([id])
            } else {
                reachable.clone()
            },
        );
    }
    loop {
        let mut changed = false;
        for &id in &reachable {
            if id == entry {
                continue;
            }
            let mut common = reachable.clone();
            for pred in preds[id].intersection(&reachable) {
                common.retain(|k| dom[pred].contains(k));
            }
            common.insert(id);
            if dom[&id] != common {
                dom.insert(id, common);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let params: BTreeSet<_> = func.params.iter().map(|p| p.id.as_str()).collect();
    let mut defs = BTreeMap::new();
    for block in &func.blocks {
        let id = block.id.as_str();
        for phi in &block.phis {
            let inc: BTreeSet<_> = phi.incomings.iter().map(|p| p.block.as_str()).collect();
            if inc.is_empty() || inc != preds[id] || inc.len() != phi.incomings.len() || id == entry
            {
                return Err(IrError::Ssa(format!(
                    "phi {} needs one incoming per predecessor of {id}",
                    phi.result
                )));
            }
            defs.insert(phi.result.as_str(), (id, 0));
        }
        for (i, inst) in block.instructions.iter().enumerate() {
            if let Some(res) = &inst.result {
                defs.insert(res.as_str(), (id, i + 1));
            }
        }
    }
    let check = |value: &str, at: &str, position: usize| {
        if params.contains(value)
            || defs.get(value).is_some_and(|&(block, index)| {
                if block == at {
                    index < position
                } else {
                    dom[at].contains(block)
                }
            })
        {
            Ok(())
        } else {
            Err(IrError::Ssa(format!(
                "SSA value {value} undefined or does not dominate use in {at}"
            )))
        }
    };
    let mut degrees: BTreeMap<_, usize> = reachable.iter().map(|&id| (id, 0)).collect();
    for block in &func.blocks {
        let id = block.id.as_str();
        for phi in &block.phis {
            for inc in &phi.incomings {
                if let ValueRef::Ssa { id: value } = &inc.value {
                    check(value, &inc.block, usize::MAX)?;
                }
            }
        }
        for (i, inst) in block.instructions.iter().enumerate() {
            for v in inst.op.referenced_ssa_ids() {
                check(v, id, i + 1)?;
            }
        }
        for v in block.terminator.referenced_ssa_ids() {
            check(v, id, usize::MAX)?;
        }
        if !reachable.contains(id) {
            continue;
        }
        if let Some(StructuredControl::LoopMerge {
            merge_block,
            continue_block,
            ..
        }) = &block.structured_control
        {
            let cont = continue_block.as_str();
            if merge_block == id
                || merge_block == continue_block
                || !dom[cont].contains(id)
                || !preds[id]
                    .iter()
                    .any(|p| dom[p].contains(cont) && dom[p].contains(id))
            {
                return Err(IrError::Ssa(format!(
                    "invalid loop merge/continue/backedge at {id}"
                )));
            }
        }
        for target in block.terminator.targets() {
            if dom[id].contains(target) {
                if !matches!(&blocks[target].structured_control, Some(StructuredControl::LoopMerge { continue_block, .. }) if dom[id].contains(continue_block.as_str()))
                {
                    return Err(IrError::Ssa(format!(
                        "unstructured backedge {id} -> {target}"
                    )));
                }
            } else {
                *degrees.get_mut(target).ok_or_else(|| {
                    IrError::Ssa(format!("missing reachable CFG target {target}"))
                })? += 1;
            }
        }
    }
    // Removing every legal backedge must leave a DAG (reject multiple-entry cycles).
    let mut ready: Vec<_> = degrees
        .iter()
        .filter_map(|(&k, &d)| (d == 0).then_some(k))
        .collect();
    let mut seen = 0;
    while let Some(id) = ready.pop() {
        seen += 1;
        for target in blocks[id].terminator.targets() {
            if !dom[id].contains(target) {
                let n = degrees.get_mut(target).ok_or_else(|| {
                    IrError::Ssa(format!("missing reachable CFG target {target}"))
                })?;
                *n -= 1;
                if *n == 0 {
                    ready.push(target);
                }
            }
        }
    }
    if seen != reachable.len() {
        return Err(IrError::Ssa("irreducible control flow".into()));
    }
    Ok(())
}

#[cfg(test)]
mod fmod_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn floor_remainder_validates_both_operands_and_result_shape() {
        let fp = |width| json!({"kind":"float","width":width});
        let vec = |width, len| json!({"kind":"vector","elem":fp(width),"len":len});
        let int = json!({"kind":"int","width":32,"signed":false});
        let valid = |lhs, rhs, ty| {
            let f: IrFunction = serde_json::from_value(json!({
                "id":"f","name":"f","params":[{"name":"x","id":"x","ty":lhs},{"name":"y","id":"y","ty":rhs}],
                "return_type":{"kind":"void"},"blocks":[{"id":"b","instructions":[
                    {"result":"r","ty":ty,"op":{"op":"f_mod","lhs":{"kind":"ssa","id":"x"},"rhs":{"kind":"ssa","id":"y"}}}
                ],"terminator":{"kind":"return"}}]
            })).unwrap();
            assert_eq!(
                f.blocks[0].instructions[0].op.referenced_ssa_ids(),
                vec!["x", "y"]
            );
            validate_numeric_ops(&f).is_ok()
        };
        for w in [16, 32, 64] {
            assert!(valid(fp(w), fp(w), fp(w)));
            assert!(valid(vec(w, 3), vec(w, 3), vec(w, 3)));
        }
        assert!(!valid(int.clone(), int.clone(), int.clone()));
        for bad in [int, fp(16), fp(64), vec(32, 2), serde_json::Value::Null] {
            assert!(!valid(fp(32), fp(32), bad.clone()));
            if !bad.is_null() {
                assert!(!valid(fp(32), bad.clone(), fp(32)));
                assert!(!valid(bad, fp(32), fp(32)));
            }
        }
        assert!(!valid(vec(32, 2), vec(32, 3), vec(32, 2)));
        assert!(!valid(fp(24), fp(24), fp(24)));
    }
}
