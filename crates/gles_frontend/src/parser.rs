use crate::ast::*;
use crate::error::GlesError;
use crate::layout::compute_block_layout;
use crate::lexer::{preprocess_and_lex_gles, GlesTokKind, GlesToken};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::ShaderStage;

const MAX_DEPTH: usize = 64;

pub fn parse_gles_source_bytes(
    raw_bytes: &[u8],
    source_path: &str,
    stage: ShaderStage,
) -> Result<GlesModule, GlesError> {
    let source_sha256 = hex::encode(Sha256::digest(raw_bytes));
    let source = std::str::from_utf8(raw_bytes)
        .map_err(|e| GlesError::Lex(format!("GLES source is not valid UTF-8: {e}")))?;
    let (version, tokens) = preprocess_and_lex_gles(source)?;
    if version == 300 && stage == ShaderStage::Cs {
        return Err(GlesError::Parse(
            "#version 300 es (WebGL2/GLES3.0) does not support compute shaders".into(),
        ));
    }

    // GLSL ES default precisions: VS defaults to highp float & highp int; FS has NO default float
    // precision (must be declared) and mediump int; CS defaults to highp float & highp int.
    let default_float = match stage {
        ShaderStage::Ps => GlesPrecision::Mediump,
        _ => GlesPrecision::Highp,
    };
    let default_int = match stage {
        ShaderStage::Ps => GlesPrecision::Mediump,
        _ => GlesPrecision::Highp,
    };

    let mut p = GlesParser {
        tokens,
        pos: 0,
        version,
        local_size: None,
        cur_float_prec: default_float,
        cur_int_prec: default_int,
        structs: BTreeMap::new(),
        struct_names: BTreeSet::new(),
        blocks: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        parse_errors: Vec::new(),
        unsupported_constructs: Vec::new(),
    };
    p.parse_translation_unit()?;
    if p.local_size.is_some_and(|size| size.contains(&0)) {
        return Err(GlesError::Parse("local_size axes must be positive".into()));
    }
    for blk in &mut p.blocks {
        compute_block_layout(blk, &p.structs);
    }

    Ok(GlesModule {
        source_path: source_path.to_string(),
        source_sha256,
        version,
        stage,
        local_size: p.local_size,
        default_float_precision: p.cur_float_prec,
        default_int_precision: p.cur_int_prec,
        structs: p.structs,
        blocks: p.blocks,
        globals: p.globals,
        functions: p.functions,
        parse_errors: p.parse_errors,
        unsupported_constructs: p.unsupported_constructs,
    })
}

pub fn parse_gles_source(
    source: &str,
    source_path: &str,
    stage: ShaderStage,
) -> Result<GlesModule, GlesError> {
    parse_gles_source_bytes(source.as_bytes(), source_path, stage)
}

struct GlesParser {
    tokens: Vec<GlesToken>,
    pos: usize,
    version: u32,
    local_size: Option<[u32; 3]>,
    cur_float_prec: GlesPrecision,
    cur_int_prec: GlesPrecision,
    structs: BTreeMap<String, GlesStructDecl>,
    struct_names: BTreeSet<String>,
    blocks: Vec<GlesBlockDecl>,
    globals: Vec<GlesGlobalVar>,
    functions: Vec<GlesFunction>,
    parse_errors: Vec<String>,
    unsupported_constructs: Vec<String>,
}

impl GlesParser {
    fn peek(&self) -> Option<&GlesTokKind> {
        self.tokens.get(self.pos).map(|t| &t.kind)
    }
    fn peek_at(&self, off: usize) -> Option<&GlesTokKind> {
        self.tokens.get(self.pos + off).map(|t| &t.kind)
    }
    fn cur_line(&self) -> u32 {
        self.tokens
            .get(self.pos)
            .or_else(|| self.tokens.last())
            .map(|t| t.line)
            .unwrap_or(1)
    }
    fn next(&mut self) -> Option<GlesToken> {
        if self.pos < self.tokens.len() {
            let t = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }
    fn eat(&mut self, k: &GlesTokKind) -> bool {
        if self.peek() == Some(k) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn expect_token(&mut self, k: &GlesTokKind, ctx: &str) -> Result<(), GlesError> {
        if self.eat(k) {
            Ok(())
        } else {
            Err(GlesError::Parse(format!(
                "expected {k:?} in {ctx} at line {}, found {:?}",
                self.cur_line(),
                self.peek()
            )))
        }
    }
    fn expect_ident(&mut self, ctx: &str) -> Result<String, GlesError> {
        match self.next() {
            Some(GlesToken {
                kind: GlesTokKind::Ident(s),
                ..
            }) => Ok(s),
            other => Err(GlesError::Parse(format!(
                "expected identifier in {ctx} at line {}, found {other:?}",
                self.cur_line()
            ))),
        }
    }

    fn resolve_precision(&self, explicit: Option<GlesPrecision>, ty: &GlesType) -> GlesPrecision {
        if let Some(p) = explicit {
            return p;
        }
        match ty.scalar_elem() {
            Some(GlesScalar::Float) => self.cur_float_prec,
            Some(GlesScalar::Int | GlesScalar::UInt) => self.cur_int_prec,
            _ => GlesPrecision::Highp,
        }
    }

    fn parse_precision_qual(&mut self) -> Option<GlesPrecision> {
        let p = match self.peek() {
            Some(GlesTokKind::Ident(s)) => match s.as_str() {
                "lowp" => Some(GlesPrecision::Lowp),
                "mediump" => Some(GlesPrecision::Mediump),
                "highp" => Some(GlesPrecision::Highp),
                _ => None,
            },
            _ => None,
        };
        if p.is_some() {
            self.pos += 1;
        }
        p
    }

    fn parse_layout_qual(&mut self) -> Result<GlesLayoutQual, GlesError> {
        let mut lq = GlesLayoutQual::default();
        while matches!(self.peek(), Some(GlesTokKind::Ident(s)) if s == "layout") {
            self.pos += 1;
            self.expect_token(&GlesTokKind::LParen, "layout(")?;
            while self.peek() != Some(&GlesTokKind::RParen) && self.pos < self.tokens.len() {
                let k = self.expect_ident("layout key")?;
                let val = if self.eat(&GlesTokKind::Eq) {
                    match self.next() {
                        Some(GlesToken {
                            kind: GlesTokKind::IntLit { value, .. },
                            ..
                        }) => Some(
                            u32::try_from(value)
                                .map_err(|_| GlesError::Parse("layout value exceeds u32".into()))?,
                        ),
                        _ => {
                            return Err(GlesError::Parse(format!(
                                "layout {k} requires a literal unsigned integer"
                            )))
                        }
                    }
                } else {
                    None
                };
                if val.is_none()
                    && matches!(
                        k.as_str(),
                        "binding"
                            | "location"
                            | "offset"
                            | "local_size_x"
                            | "local_size_y"
                            | "local_size_z"
                    )
                {
                    return Err(GlesError::Parse(format!("missing layout {k} value")));
                }
                match k.as_str() {
                    "std140" | "std430" | "shared" | "packed" => lq.packing = Some(k),
                    "binding" => lq.binding = val,
                    "location" => lq.location = val,
                    "offset" => lq.offset = val,
                    "local_size_x" => lq.local_size_x = val,
                    "local_size_y" => lq.local_size_y = val,
                    "local_size_z" => lq.local_size_z = val,
                    _ => {}
                }
                if !self.eat(&GlesTokKind::Comma) {
                    break;
                }
            }
            self.expect_token(&GlesTokKind::RParen, "layout)")?;
        }
        Ok(lq)
    }

    fn parse_translation_unit(&mut self) -> Result<(), GlesError> {
        while self.pos < self.tokens.len() {
            if self.eat(&GlesTokKind::Semi) {
                continue;
            }
            if matches!(self.peek(), Some(GlesTokKind::Ident(s)) if s == "precision") {
                self.pos += 1;
                let prec = self.parse_precision_qual().ok_or_else(|| {
                    GlesError::Parse(format!(
                        "expected precision qualifier at line {}",
                        self.cur_line()
                    ))
                })?;
                let ty_kw = self.expect_ident("precision target type")?;
                self.expect_token(&GlesTokKind::Semi, "precision statement")?;
                match ty_kw.as_str() {
                    "float" => self.cur_float_prec = prec,
                    "int" | "uint" => self.cur_int_prec = prec,
                    _ => {}
                }
                continue;
            }
            if matches!(self.peek(), Some(GlesTokKind::Ident(s)) if s == "struct") {
                let st = self.parse_struct()?;
                if !self.struct_names.insert(st.name.clone()) {
                    return Err(GlesError::Parse(format!("duplicate struct '{}'", st.name)));
                }
                self.structs.insert(st.name.clone(), st);
                continue;
            }

            let layout = self.parse_layout_qual()?;
            // Standalone `layout(local_size_x=..., ...) in;`
            if matches!(self.peek(), Some(GlesTokKind::Ident(s)) if s == "in")
                && self.peek_at(1) == Some(&GlesTokKind::Semi)
            {
                self.pos += 2;
                if self.version == 300 {
                    return Err(GlesError::Parse(
                        "compute local_size_x is invalid in #version 300 es".into(),
                    ));
                }
                self.local_size = Some([
                    layout.local_size_x.unwrap_or(1),
                    layout.local_size_y.unwrap_or(1),
                    layout.local_size_z.unwrap_or(1),
                ]);
                continue;
            }

            // Parse qualifiers: storage, memory (readonly/writeonly/coherent), interpolation (flat/smooth), precision
            let mut storage = String::new();
            let mut readonly = false;
            let mut writeonly = false;
            let mut explicit_prec: Option<GlesPrecision> = None;
            while let Some(GlesTokKind::Ident(s)) = self.peek().cloned() {
                match s.as_str() {
                    "uniform" | "buffer" | "in" | "out" | "shared" | "const" => {
                        storage = s;
                        self.pos += 1;
                    }
                    "readonly" => {
                        readonly = true;
                        self.pos += 1;
                    }
                    "writeonly" => {
                        writeonly = true;
                        self.pos += 1;
                    }
                    "coherent" | "volatile" | "restrict" | "flat" | "smooth" | "centroid"
                    | "invariant" => {
                        self.pos += 1;
                    }
                    "lowp" | "mediump" | "highp" => {
                        explicit_prec = self.parse_precision_qual();
                    }
                    _ => break,
                }
            }

            // Interface block: `layout(...) uniform/buffer BlockName { ... } [inst];`
            if matches!(storage.as_str(), "uniform" | "buffer")
                && matches!(self.peek(), Some(GlesTokKind::Ident(_)))
                && self.peek_at(1) == Some(&GlesTokKind::LBrace)
            {
                if storage == "buffer" && self.version == 300 {
                    return Err(GlesError::Parse(
                        "SSBO `buffer` block is invalid in #version 300 es".into(),
                    ));
                }
                let block_name = self.expect_ident("block name")?;
                let fields = self.parse_field_list()?;
                let instance_name = if matches!(self.peek(), Some(GlesTokKind::Ident(_))) {
                    Some(self.expect_ident("block instance name")?)
                } else {
                    None
                };
                self.expect_token(&GlesTokKind::Semi, "interface block end")?;
                self.blocks.push(GlesBlockDecl {
                    storage,
                    block_name,
                    instance_name,
                    layout,
                    readonly,
                    writeonly,
                    fields,
                    total_byte_size: None,
                    layout_error: None,
                });
                continue;
            }

            // Type + Name -> either Function (`(`) or Global Variable (`;` / `=` / `[`)
            let ty = self.parse_type()?;
            let prec = self.resolve_precision(explicit_prec, &ty);
            let name = self.expect_ident("global or function name")?;

            if self.eat(&GlesTokKind::LParen) {
                // Function definition/declaration
                let mut params = Vec::new();
                while self.peek() != Some(&GlesTokKind::RParen) && self.pos < self.tokens.len() {
                    let mut pqual = GlesParamQual::In;
                    let mut pprec = None;
                    while let Some(GlesTokKind::Ident(s)) = self.peek().cloned() {
                        match s.as_str() {
                            "in" => {
                                pqual = GlesParamQual::In;
                                self.pos += 1;
                            }
                            "out" => {
                                pqual = GlesParamQual::Out;
                                self.pos += 1;
                            }
                            "inout" => {
                                pqual = GlesParamQual::InOut;
                                self.pos += 1;
                            }
                            "const" => self.pos += 1,
                            "lowp" | "mediump" | "highp" => {
                                pprec = self.parse_precision_qual();
                            }
                            _ => break,
                        }
                    }
                    let mut pty = self.parse_type()?;
                    if pty == GlesType::Void && self.peek() == Some(&GlesTokKind::RParen) {
                        break;
                    }
                    let pname = if matches!(self.peek(), Some(GlesTokKind::Ident(_))) {
                        self.expect_ident("param name")?
                    } else {
                        format!("_p{}", params.len())
                    };
                    pty = self.parse_optional_array_suffix(pty)?;
                    let resolved_pp = self.resolve_precision(pprec, &pty);
                    params.push(GlesParam {
                        name: pname,
                        qual: pqual,
                        ty: pty,
                        precision: resolved_pp,
                    });
                    if !self.eat(&GlesTokKind::Comma) {
                        break;
                    }
                }
                self.expect_token(&GlesTokKind::RParen, "function params close")?;
                let body = if self.eat(&GlesTokKind::Semi) {
                    vec![]
                } else {
                    self.parse_block(0)?
                };
                self.functions.push(GlesFunction {
                    name,
                    return_type: ty,
                    return_precision: prec,
                    params,
                    body,
                });
            } else {
                // Global variable declaration
                let full_ty = self.parse_optional_array_suffix(ty)?;
                let init = if self.eat(&GlesTokKind::Eq) {
                    Some(self.parse_expr(0)?)
                } else {
                    None
                };
                self.expect_token(&GlesTokKind::Semi, "global var end")?;
                let st_kind = if storage.is_empty() {
                    "private".to_string()
                } else {
                    storage
                };
                self.globals.push(GlesGlobalVar {
                    name,
                    storage: st_kind,
                    ty: full_ty,
                    precision: prec,
                    layout,
                    init,
                });
            }
        }
        Ok(())
    }

    fn parse_struct(&mut self) -> Result<GlesStructDecl, GlesError> {
        let _kw = self.expect_ident("struct")?;
        let name = self.expect_ident("struct name")?;
        let fields = self.parse_field_list()?;
        self.expect_token(&GlesTokKind::Semi, "struct end")?;
        Ok(GlesStructDecl { name, fields })
    }

    fn parse_field_list(&mut self) -> Result<Vec<GlesFieldDecl>, GlesError> {
        self.expect_token(&GlesTokKind::LBrace, "field list '{'")?;
        let mut fields = Vec::new();
        while self.peek() != Some(&GlesTokKind::RBrace) && self.pos < self.tokens.len() {
            if self.eat(&GlesTokKind::Semi) {
                continue;
            }
            let fl = self.parse_layout_qual()?;
            let ep = self.parse_precision_qual();
            let base_ty = self.parse_type()?;
            let fname = self.expect_ident("field name")?;
            let ty = self.parse_optional_array_suffix(base_ty)?;
            self.expect_token(&GlesTokKind::Semi, "field ';'")?;
            let prec = self.resolve_precision(ep, &ty);
            fields.push(GlesFieldDecl {
                name: fname,
                ty,
                precision: prec,
                explicit_offset: fl.offset,
                computed_byte_offset: None,
                computed_byte_size: None,
                array_stride: None,
            });
        }
        self.expect_token(&GlesTokKind::RBrace, "field list '}'")?;
        Ok(fields)
    }

    fn parse_optional_array_suffix(&mut self, base: GlesType) -> Result<GlesType, GlesError> {
        if !self.eat(&GlesTokKind::LBracket) {
            return Ok(base);
        }
        let len = if self.peek() == Some(&GlesTokKind::RBracket) {
            None
        } else {
            match self.next() {
                Some(GlesToken {
                    kind: GlesTokKind::IntLit { value, .. },
                    ..
                }) if value > 0 => Some(
                    u32::try_from(value)
                        .map_err(|_| GlesError::Parse("array length exceeds u32".into()))?,
                ),
                _ => {
                    return Err(GlesError::Parse(format!(
                        "expected constant array length at line {}",
                        self.cur_line()
                    )));
                }
            }
        };
        self.expect_token(&GlesTokKind::RBracket, "array ']'")?;
        Ok(GlesType::Array {
            elem: Box::new(base),
            len,
        })
    }

    fn parse_type(&mut self) -> Result<GlesType, GlesError> {
        let ident = self.expect_ident("type name")?;
        if let Some(t) = parse_gles_builtin_type(&ident) {
            return Ok(t);
        }
        if self.struct_names.contains(&ident) {
            return Ok(GlesType::Struct(ident));
        }
        Ok(GlesType::Unknown(ident))
    }

    fn is_local_decl_start(&self) -> bool {
        let mut idx = 0usize;
        while let Some(GlesTokKind::Ident(s)) = self.peek_at(idx) {
            if matches!(s.as_str(), "const" | "lowp" | "mediump" | "highp") {
                idx += 1;
            } else {
                break;
            }
        }
        let Some(GlesTokKind::Ident(ty_s)) = self.peek_at(idx) else {
            return false;
        };
        let is_ty = parse_gles_builtin_type(ty_s).is_some() || self.struct_names.contains(ty_s);
        if !is_ty {
            return false;
        }
        // Must be followed by an identifier (variable name), NOT `(` (constructor call)!
        matches!(self.peek_at(idx + 1), Some(GlesTokKind::Ident(_)))
    }

    fn parse_block(&mut self, depth: usize) -> Result<Vec<GlesStmt>, GlesError> {
        if depth > MAX_DEPTH {
            return Err(GlesError::Parse("block nesting depth exceeded".into()));
        }
        self.expect_token(&GlesTokKind::LBrace, "block '{'")?;
        let mut stmts = Vec::new();
        while self.peek() != Some(&GlesTokKind::RBrace) && self.pos < self.tokens.len() {
            if self.eat(&GlesTokKind::Semi) {
                continue;
            }
            stmts.push(self.parse_stmt(depth + 1)?);
        }
        self.expect_token(&GlesTokKind::RBrace, "block '}'")?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self, depth: usize) -> Result<GlesStmt, GlesError> {
        if depth > MAX_DEPTH {
            return Err(GlesError::Parse("statement nesting depth exceeded".into()));
        }
        if self.peek() == Some(&GlesTokKind::LBrace) {
            return Ok(GlesStmt::Block(self.parse_block(depth + 1)?));
        }
        if let Some(GlesTokKind::Ident(kw)) = self.peek().cloned() {
            match kw.as_str() {
                "if" => {
                    self.pos += 1;
                    self.expect_token(&GlesTokKind::LParen, "if (")?;
                    let cond = self.parse_expr(0)?;
                    self.expect_token(&GlesTokKind::RParen, "if )")?;
                    let then_body = if self.peek() == Some(&GlesTokKind::LBrace) {
                        self.parse_block(depth + 1)?
                    } else {
                        vec![self.parse_stmt(depth + 1)?]
                    };
                    let else_body = if matches!(self.peek(), Some(GlesTokKind::Ident(e)) if e == "else")
                    {
                        self.pos += 1;
                        if self.peek() == Some(&GlesTokKind::LBrace) {
                            self.parse_block(depth + 1)?
                        } else {
                            vec![self.parse_stmt(depth + 1)?]
                        }
                    } else {
                        vec![]
                    };
                    return Ok(GlesStmt::If {
                        cond,
                        then_body,
                        else_body,
                    });
                }
                "return" => {
                    self.pos += 1;
                    if self.eat(&GlesTokKind::Semi) {
                        return Ok(GlesStmt::Return(None));
                    }
                    let e = self.parse_expr(0)?;
                    self.expect_token(&GlesTokKind::Semi, "return ;")?;
                    return Ok(GlesStmt::Return(Some(e)));
                }
                "discard" => {
                    self.pos += 1;
                    self.expect_token(&GlesTokKind::Semi, "discard ;")?;
                    return Ok(GlesStmt::Discard);
                }
                "for" | "while" | "do" | "switch" => {
                    self.unsupported_constructs
                        .push(format!("control_flow:{kw}"));
                    self.skip_unsupported_stmt();
                    return Ok(GlesStmt::Unsupported {
                        kind: kw.clone(),
                        detail: format!("GLES {kw} requires loop/switch invariant"),
                    });
                }
                _ => {}
            }
        }

        if self.is_local_decl_start() {
            let mut ep = None;
            while let Some(GlesTokKind::Ident(s)) = self.peek().cloned() {
                match s.as_str() {
                    "const" => self.pos += 1,
                    "lowp" | "mediump" | "highp" => ep = self.parse_precision_qual(),
                    _ => break,
                }
            }
            let base_ty = self.parse_type()?;
            let name = self.expect_ident("local var name")?;
            let ty = self.parse_optional_array_suffix(base_ty)?;
            let prec = self.resolve_precision(ep, &ty);
            let init = if self.eat(&GlesTokKind::Eq) {
                Some(self.parse_expr(0)?)
            } else {
                None
            };
            self.expect_token(&GlesTokKind::Semi, "local var ;")?;
            return Ok(GlesStmt::VarDecl {
                ty,
                precision: prec,
                name,
                init,
            });
        }

        let lhs = self.parse_expr(0)?;
        let assign_op = match self.peek() {
            Some(GlesTokKind::Eq) => Some("="),
            Some(GlesTokKind::PlusEq) => Some("+="),
            Some(GlesTokKind::MinusEq) => Some("-="),
            Some(GlesTokKind::StarEq) => Some("*="),
            Some(GlesTokKind::SlashEq) => Some("/="),
            Some(GlesTokKind::PercentEq) => Some("%="),
            Some(GlesTokKind::AmpEq) => Some("&="),
            Some(GlesTokKind::PipeEq) => Some("|="),
            Some(GlesTokKind::CaretEq) => Some("^="),
            Some(GlesTokKind::ShlEq) => Some("<<="),
            Some(GlesTokKind::ShrEq) => Some(">>="),
            _ => None,
        };
        if let Some(op) = assign_op {
            let line = self.cur_line();
            self.pos += 1;
            let rhs = self.parse_expr(0)?;
            self.expect_token(&GlesTokKind::Semi, "assign ;")?;
            return Ok(GlesStmt::Assign {
                line,
                lhs,
                op: op.to_string(),
                rhs,
            });
        }
        self.expect_token(&GlesTokKind::Semi, "expr ;")?;
        Ok(GlesStmt::Expr(lhs))
    }

    fn skip_unsupported_stmt(&mut self) {
        let mut paren = 0usize;
        let mut brace = 0usize;
        let mut saw_brace = false;
        while self.pos < self.tokens.len() {
            match self.next().map(|t| t.kind) {
                Some(GlesTokKind::LParen) => paren += 1,
                Some(GlesTokKind::RParen) => paren = paren.saturating_sub(1),
                Some(GlesTokKind::LBrace) => {
                    brace += 1;
                    saw_brace = true;
                }
                Some(GlesTokKind::RBrace) => {
                    brace = brace.saturating_sub(1);
                    if saw_brace && brace == 0 {
                        break;
                    }
                }
                Some(GlesTokKind::Semi) if paren == 0 && brace == 0 => break,
                _ => {}
            }
        }
    }

    fn parse_expr(&mut self, depth: usize) -> Result<GlesExpr, GlesError> {
        if depth > MAX_DEPTH {
            return Err(GlesError::Parse("expr nesting depth exceeded".into()));
        }
        self.parse_ternary(depth + 1)
    }

    fn parse_ternary(&mut self, depth: usize) -> Result<GlesExpr, GlesError> {
        let cond = self.parse_bin(depth + 1, 0)?;
        if self.eat(&GlesTokKind::Question) {
            let then_e = self.parse_expr(depth + 1)?;
            self.expect_token(&GlesTokKind::Colon, "ternary :")?;
            let else_e = self.parse_ternary(depth + 1)?;
            Ok(GlesExpr::Ternary {
                cond: Box::new(cond),
                then_e: Box::new(then_e),
                else_e: Box::new(else_e),
            })
        } else {
            Ok(cond)
        }
    }

    fn parse_bin(&mut self, depth: usize, min_prec: u8) -> Result<GlesExpr, GlesError> {
        let mut lhs = self.parse_unary(depth + 1)?;
        let mut nesting = depth;
        while let Some((op, prec)) = self.peek().and_then(gles_bin_prec) {
            if prec < min_prec {
                break;
            }
            let line = self.cur_line();
            self.pos += 1;
            nesting += 1;
            if nesting > MAX_DEPTH {
                return Err(GlesError::Parse(
                    "binary expression nesting depth exceeded".into(),
                ));
            }
            let rhs = self.parse_bin(nesting, prec + 1)?;
            lhs = GlesExpr::Binary {
                line,
                op: op.to_string(),
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<GlesExpr, GlesError> {
        if depth > MAX_DEPTH {
            return Err(GlesError::Parse("unary nesting depth exceeded".into()));
        }
        match self.peek() {
            Some(GlesTokKind::Minus) => {
                self.pos += 1;
                Ok(GlesExpr::Unary {
                    op: "-".into(),
                    operand: Box::new(self.parse_unary(depth + 1)?),
                })
            }
            Some(GlesTokKind::Plus) => {
                self.pos += 1;
                self.parse_unary(depth + 1)
            }
            Some(GlesTokKind::Bang) => {
                self.pos += 1;
                Ok(GlesExpr::Unary {
                    op: "!".into(),
                    operand: Box::new(self.parse_unary(depth + 1)?),
                })
            }
            Some(GlesTokKind::Tilde) => {
                self.pos += 1;
                Ok(GlesExpr::Unary {
                    op: "~".into(),
                    operand: Box::new(self.parse_unary(depth + 1)?),
                })
            }
            _ => self.parse_postfix(depth + 1),
        }
    }

    fn parse_postfix(&mut self, depth: usize) -> Result<GlesExpr, GlesError> {
        let mut expr = self.parse_primary(depth + 1)?;
        let mut nesting = depth;
        loop {
            if nesting > MAX_DEPTH {
                return Err(GlesError::Parse(
                    "postfix expression nesting depth exceeded".into(),
                ));
            }
            nesting += 1;
            if self.eat(&GlesTokKind::Dot) {
                let field = self.expect_ident("member field")?;
                expr = GlesExpr::Member {
                    base: Box::new(expr),
                    field,
                };
            } else if self.eat(&GlesTokKind::LBracket) {
                let idx = self.parse_expr(depth + 1)?;
                self.expect_token(&GlesTokKind::RBracket, "index ]")?;
                expr = GlesExpr::Index {
                    base: Box::new(expr),
                    index: Box::new(idx),
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self, depth: usize) -> Result<GlesExpr, GlesError> {
        match self.next() {
            Some(GlesToken {
                kind:
                    GlesTokKind::IntLit {
                        value, unsigned, ..
                    },
                ..
            }) => Ok(GlesExpr::IntLit { value, unsigned }),
            Some(GlesToken {
                kind: GlesTokKind::FloatLit { raw },
                ..
            }) => {
                let core = raw.trim_end_matches(['f', 'F']);
                let val = core
                    .parse::<f64>()
                    .map_err(|_| GlesError::Parse(format!("invalid float literal '{raw}'")))?;
                Ok(GlesExpr::FloatLit(val))
            }
            Some(GlesToken {
                kind: GlesTokKind::LParen,
                ..
            }) => {
                let inner = self.parse_expr(depth + 1)?;
                self.expect_token(&GlesTokKind::RParen, "grouped )")?;
                Ok(inner)
            }
            Some(GlesToken {
                kind: GlesTokKind::Ident(name),
                ..
            }) => {
                if name == "true" {
                    return Ok(GlesExpr::BoolLit(true));
                }
                if name == "false" {
                    return Ok(GlesExpr::BoolLit(false));
                }
                if self.eat(&GlesTokKind::LParen) {
                    let mut args = Vec::new();
                    while self.peek() != Some(&GlesTokKind::RParen) && self.pos < self.tokens.len()
                    {
                        args.push(self.parse_expr(depth + 1)?);
                        if !self.eat(&GlesTokKind::Comma) {
                            break;
                        }
                    }
                    self.expect_token(&GlesTokKind::RParen, "call )")?;
                    return Ok(GlesExpr::Call { callee: name, args });
                }
                Ok(GlesExpr::Ident(name))
            }
            other => Err(GlesError::Parse(format!(
                "unexpected token {other:?} at line {}",
                self.cur_line()
            ))),
        }
    }
}

fn gles_bin_prec(tok: &GlesTokKind) -> Option<(&'static str, u8)> {
    match tok {
        GlesTokKind::PipePipe => Some(("||", 1)),
        GlesTokKind::AmpAmp => Some(("&&", 2)),
        GlesTokKind::Pipe => Some(("|", 3)),
        GlesTokKind::Caret => Some(("^", 4)),
        GlesTokKind::Amp => Some(("&", 5)),
        GlesTokKind::EqEq => Some(("==", 6)),
        GlesTokKind::BangEq => Some(("!=", 6)),
        GlesTokKind::Lt => Some(("<", 7)),
        GlesTokKind::Le => Some(("<=", 7)),
        GlesTokKind::Gt => Some((">", 7)),
        GlesTokKind::Ge => Some((">=", 7)),
        GlesTokKind::Shl => Some(("<<", 8)),
        GlesTokKind::Shr => Some((">>", 8)),
        GlesTokKind::Plus => Some(("+", 9)),
        GlesTokKind::Minus => Some(("-", 9)),
        GlesTokKind::Star => Some(("*", 10)),
        GlesTokKind::Slash => Some(("/", 10)),
        GlesTokKind::Percent => Some(("%", 10)),
        _ => None,
    }
}

pub fn parse_gles_builtin_type(s: &str) -> Option<GlesType> {
    match s {
        "void" => Some(GlesType::Void),
        "bool" => Some(GlesType::Scalar(GlesScalar::Bool)),
        "int" => Some(GlesType::Scalar(GlesScalar::Int)),
        "uint" => Some(GlesType::Scalar(GlesScalar::UInt)),
        "float" => Some(GlesType::Scalar(GlesScalar::Float)),
        "vec2" => Some(GlesType::Vector {
            elem: GlesScalar::Float,
            len: 2,
        }),
        "vec3" => Some(GlesType::Vector {
            elem: GlesScalar::Float,
            len: 3,
        }),
        "vec4" => Some(GlesType::Vector {
            elem: GlesScalar::Float,
            len: 4,
        }),
        "ivec2" => Some(GlesType::Vector {
            elem: GlesScalar::Int,
            len: 2,
        }),
        "ivec3" => Some(GlesType::Vector {
            elem: GlesScalar::Int,
            len: 3,
        }),
        "ivec4" => Some(GlesType::Vector {
            elem: GlesScalar::Int,
            len: 4,
        }),
        "uvec2" => Some(GlesType::Vector {
            elem: GlesScalar::UInt,
            len: 2,
        }),
        "uvec3" => Some(GlesType::Vector {
            elem: GlesScalar::UInt,
            len: 3,
        }),
        "uvec4" => Some(GlesType::Vector {
            elem: GlesScalar::UInt,
            len: 4,
        }),
        "bvec2" => Some(GlesType::Vector {
            elem: GlesScalar::Bool,
            len: 2,
        }),
        "bvec3" => Some(GlesType::Vector {
            elem: GlesScalar::Bool,
            len: 3,
        }),
        "bvec4" => Some(GlesType::Vector {
            elem: GlesScalar::Bool,
            len: 4,
        }),
        "mat2" | "mat2x2" => Some(GlesType::Matrix { cols: 2, rows: 2 }),
        "mat3" | "mat3x3" => Some(GlesType::Matrix { cols: 3, rows: 3 }),
        "mat4" | "mat4x4" => Some(GlesType::Matrix { cols: 4, rows: 4 }),
        _ if s.starts_with("sampler") || s.starts_with("isampler") || s.starts_with("usampler") => {
            Some(GlesType::Sampler { dim: s.to_string() })
        }
        _ if s.starts_with("image") || s.starts_with("iimage") || s.starts_with("uimage") => {
            Some(GlesType::Image { dim: s.to_string() })
        }
        _ => None,
    }
}
