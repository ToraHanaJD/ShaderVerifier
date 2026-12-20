use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use sv_ir::ShaderStage;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlesPrecision {
    Lowp,
    Mediump,
    Highp,
}

impl GlesPrecision {
    pub fn as_str(self) -> &'static str {
        match self {
            GlesPrecision::Lowp => "lowp",
            GlesPrecision::Mediump => "mediump",
            GlesPrecision::Highp => "highp",
        }
    }

    pub fn is_relaxed(self) -> bool {
        !matches!(self, GlesPrecision::Highp)
    }

    pub fn max_prec(self, other: Self) -> Self {
        match (self, other) {
            (GlesPrecision::Highp, _) | (_, GlesPrecision::Highp) => GlesPrecision::Highp,
            (GlesPrecision::Mediump, _) | (_, GlesPrecision::Mediump) => GlesPrecision::Mediump,
            _ => GlesPrecision::Lowp,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GlesScalar {
    Bool,
    Int,
    UInt,
    Float,
}

impl GlesScalar {
    pub fn is_float(self) -> bool {
        matches!(self, GlesScalar::Float)
    }
    pub fn is_int(self) -> bool {
        matches!(self, GlesScalar::Int | GlesScalar::UInt)
    }
    pub fn is_signed_int(self) -> bool {
        matches!(self, GlesScalar::Int)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GlesType {
    Void,
    Scalar(GlesScalar),
    Vector {
        elem: GlesScalar,
        len: u8,
    },
    Matrix {
        cols: u8,
        rows: u8,
    },
    Array {
        elem: Box<GlesType>,
        len: Option<u32>,
    },
    Struct(String),
    Sampler {
        dim: String,
    },
    Image {
        dim: String,
    },
    Unknown(String),
}

impl GlesType {
    pub fn scalar_elem(&self) -> Option<GlesScalar> {
        match self {
            GlesType::Scalar(s) | GlesType::Vector { elem: s, .. } => Some(*s),
            GlesType::Matrix { .. } => Some(GlesScalar::Float),
            GlesType::Array { elem, .. } => elem.scalar_elem(),
            _ => None,
        }
    }

    pub fn canonical_sig(&self) -> String {
        match self {
            GlesType::Void => "void".into(),
            GlesType::Scalar(GlesScalar::Bool) => "bool".into(),
            GlesType::Scalar(GlesScalar::Int) => "int".into(),
            GlesType::Scalar(GlesScalar::UInt) => "uint".into(),
            GlesType::Scalar(GlesScalar::Float) => "float".into(),
            GlesType::Vector { elem, len } => match elem {
                GlesScalar::Bool => format!("bvec{len}"),
                GlesScalar::Int => format!("ivec{len}"),
                GlesScalar::UInt => format!("uvec{len}"),
                GlesScalar::Float => format!("vec{len}"),
            },
            GlesType::Matrix { cols, rows } => format!("mat{cols}x{rows}"),
            GlesType::Array { elem, len } => match len {
                Some(n) => format!("{}[{n}]", elem.canonical_sig()),
                None => format!("{}[]", elem.canonical_sig()),
            },
            GlesType::Struct(n) => format!("struct:{n}"),
            GlesType::Sampler { dim } => format!("sampler{dim}"),
            GlesType::Image { dim } => format!("image{dim}"),
            GlesType::Unknown(n) => format!("unknown:{n}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GlesLayoutQual {
    pub packing: Option<String>, // "std140" | "std430" | "shared" | "packed"
    pub binding: Option<u32>,
    pub location: Option<u32>,
    pub offset: Option<u32>,
    pub local_size_x: Option<u32>,
    pub local_size_y: Option<u32>,
    pub local_size_z: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlesFieldDecl {
    pub name: String,
    pub ty: GlesType,
    pub precision: GlesPrecision,
    pub explicit_offset: Option<u32>,
    pub computed_byte_offset: Option<u32>,
    pub computed_byte_size: Option<u32>,
    pub array_stride: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlesStructDecl {
    pub name: String,
    pub fields: Vec<GlesFieldDecl>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlesBlockDecl {
    pub storage: String, // "uniform" | "buffer"
    pub block_name: String,
    pub instance_name: Option<String>,
    pub layout: GlesLayoutQual,
    pub readonly: bool,
    pub writeonly: bool,
    pub fields: Vec<GlesFieldDecl>,
    pub total_byte_size: Option<u32>,
    pub layout_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlesGlobalVar {
    pub name: String,
    pub storage: String, // "uniform" | "in" | "out" | "shared" | "private" | "const"
    pub ty: GlesType,
    pub precision: GlesPrecision,
    pub layout: GlesLayoutQual,
    pub init: Option<GlesExpr>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GlesParamQual {
    In,
    Out,
    InOut,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlesParam {
    pub name: String,
    pub qual: GlesParamQual,
    pub ty: GlesType,
    pub precision: GlesPrecision,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GlesExpr {
    BoolLit(bool),
    IntLit {
        value: u64,
        unsigned: bool,
    },
    FloatLit(f64),
    Ident(String),
    Member {
        base: Box<GlesExpr>,
        field: String,
    },
    Index {
        base: Box<GlesExpr>,
        index: Box<GlesExpr>,
    },
    Unary {
        op: String,
        operand: Box<GlesExpr>,
    },
    Binary {
        #[serde(default)]
        line: u32,
        op: String,
        lhs: Box<GlesExpr>,
        rhs: Box<GlesExpr>,
    },
    Ternary {
        cond: Box<GlesExpr>,
        then_e: Box<GlesExpr>,
        else_e: Box<GlesExpr>,
    },
    Call {
        callee: String,
        args: Vec<GlesExpr>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GlesStmt {
    VarDecl {
        ty: GlesType,
        precision: GlesPrecision,
        name: String,
        init: Option<GlesExpr>,
    },
    Assign {
        #[serde(default)]
        line: u32,
        lhs: GlesExpr,
        op: String,
        rhs: GlesExpr,
    },
    Expr(GlesExpr),
    If {
        cond: GlesExpr,
        then_body: Vec<GlesStmt>,
        else_body: Vec<GlesStmt>,
    },
    Return(Option<GlesExpr>),
    Discard,
    Block(Vec<GlesStmt>),
    Unsupported {
        kind: String,
        detail: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlesFunction {
    pub name: String,
    pub return_type: GlesType,
    pub return_precision: GlesPrecision,
    pub params: Vec<GlesParam>,
    pub body: Vec<GlesStmt>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlesModule {
    pub source_path: String,
    pub source_sha256: String,
    pub version: u32, // 300 | 310 | 320
    pub stage: ShaderStage,
    pub local_size: Option<[u32; 3]>,
    pub default_float_precision: GlesPrecision,
    pub default_int_precision: GlesPrecision,
    pub structs: BTreeMap<String, GlesStructDecl>,
    pub blocks: Vec<GlesBlockDecl>,
    pub globals: Vec<GlesGlobalVar>,
    pub functions: Vec<GlesFunction>,
    pub parse_errors: Vec<String>,
    pub unsupported_constructs: Vec<String>,
}

impl GlesModule {
    pub fn entry_function(&self) -> Option<&GlesFunction> {
        self.functions.iter().find(|f| f.name == "main")
    }
}

/// Strictly validated GLES precision contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct GlesPrecisionContract {
    pub device: Option<String>,
    pub compiler: Option<String>,
    pub mediump_float: Option<String>, // "fp16" | "fp32"
    pub lowp_float: Option<String>,    // "fp16" | "fp32"
    pub ftz_fp16: Option<bool>,
    pub mediump_int: Option<String>, // "int16" | "int32"
    pub lowp_int: Option<String>,    // "int16" | "int32"
    pub malformed: Option<String>,
}

impl GlesPrecisionContract {
    pub fn is_named(&self) -> bool {
        self.malformed.is_none()
            && self.device.as_deref().is_some_and(|s| !s.trim().is_empty())
            && self
                .compiler
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
    }

    pub fn parse_json(val: &Value) -> Self {
        let Some(obj) = val.as_object() else {
            return Self {
                malformed: Some("precision_contract must be a JSON object".into()),
                ..Default::default()
            };
        };
        let mut out = Self::default();
        for (k, v) in obj {
            match k.as_str() {
                "device" => {
                    if let Some(s) = v.as_str() {
                        if !s.trim().is_empty() {
                            out.device = Some(s.trim().to_string());
                        }
                    }
                    // Non-string / blank device makes is_named() == false without blocking generic safety refutation!
                }
                "compiler" => {
                    if let Some(s) = v.as_str() {
                        if !s.trim().is_empty() {
                            out.compiler = Some(s.trim().to_string());
                        }
                    }
                }
                "mediump_float" => match v.as_str() {
                    Some("fp16" | "fp32") => {
                        out.mediump_float = v.as_str().map(str::to_string);
                    }
                    _ => {
                        out.malformed = Some(format!(
                            "invalid mediump_float value {v} (expected 'fp16' or 'fp32')"
                        ));
                    }
                },
                "lowp_float" => match v.as_str() {
                    Some("fp16" | "fp32") => {
                        out.lowp_float = v.as_str().map(str::to_string);
                    }
                    _ => {
                        out.malformed = Some(format!(
                            "invalid lowp_float value {v} (expected 'fp16' or 'fp32')"
                        ));
                    }
                },
                "ftz_fp16" => match v.as_bool() {
                    Some(b) => out.ftz_fp16 = Some(b),
                    None => {
                        out.malformed = Some(format!(
                            "invalid ftz_fp16 value {v} (expected JSON boolean)"
                        ));
                    }
                },
                "mediump_int" => match v.as_str() {
                    Some("int16" | "int32") => {
                        out.mediump_int = v.as_str().map(str::to_string);
                    }
                    _ => {
                        out.malformed = Some(format!(
                            "invalid mediump_int value {v} (expected 'int16' or 'int32')"
                        ));
                    }
                },
                "lowp_int" => match v.as_str() {
                    Some("int16" | "int32") => {
                        out.lowp_int = v.as_str().map(str::to_string);
                    }
                    _ => {
                        out.malformed = Some(format!(
                            "invalid lowp_int value {v} (expected 'int16' or 'int32')"
                        ));
                    }
                },
                other => {
                    out.malformed = Some(format!("unknown precision_contract key '{other}'"));
                }
            }
        }
        out
    }
}
