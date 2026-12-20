use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use sv_ir::ShaderStage;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MslScalar {
    Bool,
    Char,
    UChar,
    Short,
    UShort,
    Int,
    UInt,
    Half,
    Float,
}

impl MslScalar {
    pub fn bit_width(self) -> u16 {
        match self {
            MslScalar::Bool => 1,
            MslScalar::Char | MslScalar::UChar => 8,
            MslScalar::Short | MslScalar::UShort | MslScalar::Half => 16,
            MslScalar::Int | MslScalar::UInt | MslScalar::Float => 32,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, MslScalar::Half | MslScalar::Float)
    }

    pub fn is_signed_int(self) -> bool {
        matches!(self, MslScalar::Char | MslScalar::Short | MslScalar::Int)
    }

    pub fn is_unsigned_int(self) -> bool {
        matches!(self, MslScalar::UChar | MslScalar::UShort | MslScalar::UInt)
    }

    pub fn is_int(self) -> bool {
        self.is_signed_int() || self.is_unsigned_int()
    }

    pub fn byte_size(self) -> u32 {
        match self {
            MslScalar::Bool | MslScalar::Char | MslScalar::UChar => 1,
            MslScalar::Short | MslScalar::UShort | MslScalar::Half => 2,
            MslScalar::Int | MslScalar::UInt | MslScalar::Float => 4,
        }
    }

    pub fn canonical_name(self) -> &'static str {
        match self {
            MslScalar::Bool => "bool",
            MslScalar::Char => "char",
            MslScalar::UChar => "uchar",
            MslScalar::Short => "short",
            MslScalar::UShort => "ushort",
            MslScalar::Int => "int",
            MslScalar::UInt => "uint",
            MslScalar::Half => "half",
            MslScalar::Float => "float",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MslType {
    Void,
    Scalar(MslScalar),
    Vector {
        elem: MslScalar,
        len: u8,
        packed: bool,
    },
    Array {
        elem: Box<MslType>,
        len: u32,
    },
    Struct(String),
    Pointer {
        space: String, // "device" | "constant" | "threadgroup" | "thread"
        pointee: Box<MslType>,
        is_const: bool,
        is_ref: bool,
    },
    Texture {
        dim: String, // "1d" | "2d" | "3d" | "cube"
        elem: MslScalar,
        access: String, // "sample" | "read" | "write" | "read_write"
    },
    Sampler,
    Matrix {
        elem: MslScalar,
        cols: u8,
        rows: u8,
    },
    Unknown(String),
}

impl MslType {
    /// Metal alignment & byte size for scalar/vector (vec3 has align = 4*elem, size = 4*elem;
    /// packed_vec3 has align = elem, size = 3*elem!).
    pub fn byte_size_and_align(
        &self,
        structs: &BTreeMap<String, MslStructDecl>,
    ) -> Option<(u32, u32)> {
        self.layout_at_depth(structs, 0)
    }

    fn layout_at_depth(
        &self,
        structs: &BTreeMap<String, MslStructDecl>,
        depth: usize,
    ) -> Option<(u32, u32)> {
        if depth > 32 {
            return None;
        }
        match self {
            MslType::Scalar(s) => {
                let sz = s.byte_size();
                Some((sz, sz))
            }
            MslType::Vector { elem, len, packed } => {
                let esz = elem.byte_size();
                if *packed {
                    Some((esz * u32::from(*len), esz))
                } else {
                    let stride_elems = if *len == 3 { 4 } else { u32::from(*len) };
                    let sz = esz * stride_elems;
                    Some((sz, sz))
                }
            }
            MslType::Array { elem, len } => {
                let (esz, ea) = elem.layout_at_depth(structs, depth + 1)?;
                let stride = esz.checked_next_multiple_of(ea)?;
                Some((stride.checked_mul(*len)?, ea))
            }
            MslType::Struct(name) => {
                let st = structs.get(name)?;
                let mut off = 0u32;
                let mut max_a = 1u32;
                for f in &st.fields {
                    let (fsz, fa) = f.ty.layout_at_depth(structs, depth + 1)?;
                    max_a = max_a.max(fa);
                    off = off.checked_next_multiple_of(fa)?;
                    off = off.checked_add(fsz)?;
                }
                let total = off.checked_next_multiple_of(max_a)?;
                Some((total, max_a))
            }
            _ => None,
        }
    }

    pub fn canonical_sig(&self) -> String {
        match self {
            MslType::Void => "void".into(),
            MslType::Scalar(s) => s.canonical_name().into(),
            MslType::Vector { elem, len, packed } => {
                if *packed {
                    format!("packed_{}{len}", elem.canonical_name())
                } else {
                    format!("{}{len}", elem.canonical_name())
                }
            }
            MslType::Array { elem, len } => format!("{}[{len}]", elem.canonical_sig()),
            MslType::Struct(n) => format!("struct:{n}"),
            MslType::Pointer {
                space,
                pointee,
                is_ref,
                ..
            } => {
                format!(
                    "{space}:{}{}",
                    pointee.canonical_sig(),
                    if *is_ref { "&" } else { "*" }
                )
            }
            MslType::Texture { dim, elem, access } => {
                format!("texture{dim}<{},access::{access}>", elem.canonical_name())
            }
            MslType::Sampler => "sampler".into(),
            MslType::Matrix { elem, cols, rows } => {
                format!("{}{cols}x{rows}", elem.canonical_name())
            }
            MslType::Unknown(s) => format!("unknown:{s}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MslAttr {
    pub name: String,
    pub arg_raw: Option<String>,
    pub parsed_index: Option<u32>,
    pub bad_index_expr: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MslStructField {
    pub name: String,
    pub ty: MslType,
    pub attrs: Vec<MslAttr>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MslStructDecl {
    pub name: String,
    pub fields: Vec<MslStructField>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MslParam {
    pub name: String,
    pub ty: MslType,
    pub attrs: Vec<MslAttr>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MslExpr {
    BoolLit(bool),
    IntLit {
        value: u64,
        unsigned: bool,
        width: u16,
    },
    FloatLit {
        value: f64,
        is_half: bool,
    },
    Ident(String),
    Member {
        base: Box<MslExpr>,
        field: String,
    },
    Index {
        base: Box<MslExpr>,
        index: Box<MslExpr>,
    },
    Unary {
        op: String,
        operand: Box<MslExpr>,
    },
    Binary {
        op: String,
        lhs: Box<MslExpr>,
        rhs: Box<MslExpr>,
    },
    Ternary {
        cond: Box<MslExpr>,
        then_e: Box<MslExpr>,
        else_e: Box<MslExpr>,
    },
    Cast {
        target: MslType,
        expr: Box<MslExpr>,
    },
    Call {
        callee: String,
        args: Vec<MslExpr>,
    },
    MethodCall {
        receiver: Box<MslExpr>,
        method: String,
        args: Vec<MslExpr>,
    },
    InitList(Vec<MslExpr>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MslStmt {
    VarDecl {
        ty: MslType,
        name: String,
        init: Option<MslExpr>,
        is_threadgroup: bool,
    },
    Assign {
        lhs: MslExpr,
        op: String, // "=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="
        rhs: MslExpr,
    },
    Expr(MslExpr),
    If {
        cond: MslExpr,
        then_body: Vec<MslStmt>,
        else_body: Vec<MslStmt>,
    },
    Return(Option<MslExpr>),
    Block(Vec<MslStmt>),
    Unsupported {
        kind: String,
        detail: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MslFunction {
    pub name: String,
    pub stage: Option<ShaderStage>, // Some(Cs/Ps/Vs) for entry points, None for helpers
    pub return_type: MslType,
    pub return_attrs: Vec<MslAttr>,
    pub params: Vec<MslParam>,
    pub body: Vec<MslStmt>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MslModule {
    pub source_path: String,
    pub source_sha256: String,
    pub structs: BTreeMap<String, MslStructDecl>,
    pub functions: Vec<MslFunction>,
    pub parse_errors: Vec<String>,
    pub unsupported_constructs: Vec<String>,
    pub metadata: crate::metadata::MslMetadata,
    pub uses_float_ops: bool,
}

impl MslModule {
    pub fn entry_function(&self) -> Option<&MslFunction> {
        if let Some(ref ep) = self.metadata.entry_point {
            if let Some(f) = self
                .functions
                .iter()
                .find(|f| f.name == *ep && f.stage.is_some())
            {
                return Some(f);
            }
        }
        self.functions.iter().find(|f| f.stage.is_some())
    }
}
