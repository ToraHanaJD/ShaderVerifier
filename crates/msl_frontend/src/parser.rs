use crate::ast::*;
use crate::error::MslError;
use crate::lexer::{parse_msl_uint_attr_literal, preprocess_and_lex_msl, MslTokKind, MslToken};
use crate::metadata::MslMetadata;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use sv_ir::ShaderStage;

const MAX_PARSE_DEPTH: usize = 64;

pub fn parse_msl_source_bytes(
    raw_bytes: &[u8],
    source_path: &str,
    metadata: MslMetadata,
) -> Result<MslModule, MslError> {
    if metadata.local_size.is_some_and(|size| size.contains(&0)) {
        return Err(MslError::Parse("local_size axes must be positive".into()));
    }
    let source_sha256 = hex::encode(Sha256::digest(raw_bytes));
    let source = std::str::from_utf8(raw_bytes)
        .map_err(|e| MslError::Lex(format!("MSL source is not valid UTF-8: {e}")))?;
    let tokens = preprocess_and_lex_msl(source)?;
    let mut p = MslParser {
        tokens,
        pos: 0,
        structs: BTreeMap::new(),
        struct_names: BTreeSet::new(),
        functions: Vec::new(),
        parse_errors: Vec::new(),
        unsupported_constructs: Vec::new(),
    };
    p.parse_translation_unit()?;
    let uses_float_ops = module_uses_float(&p.structs, &p.functions);
    Ok(MslModule {
        source_path: source_path.to_string(),
        source_sha256,
        structs: p.structs,
        functions: p.functions,
        parse_errors: p.parse_errors,
        unsupported_constructs: p.unsupported_constructs,
        metadata,
        uses_float_ops,
    })
}

pub fn parse_msl_source(
    source: &str,
    source_path: &str,
    metadata: MslMetadata,
) -> Result<MslModule, MslError> {
    parse_msl_source_bytes(source.as_bytes(), source_path, metadata)
}

struct MslParser {
    tokens: Vec<MslToken>,
    pos: usize,
    structs: BTreeMap<String, MslStructDecl>,
    struct_names: BTreeSet<String>,
    functions: Vec<MslFunction>,
    parse_errors: Vec<String>,
    unsupported_constructs: Vec<String>,
}

impl MslParser {
    fn peek(&self) -> Option<&MslTokKind> {
        self.tokens.get(self.pos).map(|t| &t.kind)
    }

    fn peek_at(&self, offset: usize) -> Option<&MslTokKind> {
        self.tokens.get(self.pos + offset).map(|t| &t.kind)
    }

    fn cur_line(&self) -> u32 {
        self.tokens
            .get(self.pos)
            .or_else(|| self.tokens.last())
            .map(|t| t.line)
            .unwrap_or(1)
    }

    fn next(&mut self) -> Option<MslToken> {
        if self.pos < self.tokens.len() {
            let t = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn eat(&mut self, expected: &MslTokKind) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect_token(&mut self, expected: &MslTokKind, ctx: &str) -> Result<(), MslError> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(MslError::Parse(format!(
                "expected {expected:?} in {ctx} at line {}, found {:?}",
                self.cur_line(),
                self.peek()
            )))
        }
    }

    fn expect_ident(&mut self, ctx: &str) -> Result<String, MslError> {
        match self.next() {
            Some(MslToken {
                kind: MslTokKind::Ident(s),
                ..
            }) => Ok(s),
            other => Err(MslError::Parse(format!(
                "expected identifier in {ctx} at line {}, found {other:?}",
                self.cur_line()
            ))),
        }
    }

    fn parse_translation_unit(&mut self) -> Result<(), MslError> {
        while self.pos < self.tokens.len() {
            if self.eat(&MslTokKind::Semi) {
                continue;
            }
            if let Some(MslTokKind::Ident(kw)) = self.peek().cloned() {
                if kw == "using" {
                    // using namespace metal;
                    self.pos += 1;
                    while self.peek().is_some() && self.peek() != Some(&MslTokKind::Semi) {
                        self.pos += 1;
                    }
                    self.expect_token(&MslTokKind::Semi, "declaration terminator")?;
                    continue;
                }
                if kw == "struct" {
                    let st = self.parse_struct()?;
                    if !self.struct_names.insert(st.name.clone()) {
                        return Err(MslError::Parse(format!("duplicate struct '{}'", st.name)));
                    }
                    self.structs.insert(st.name.clone(), st);
                    continue;
                }
                if kw == "typedef" {
                    // Skip simple typedefs cleanly
                    while self.peek().is_some() && self.peek() != Some(&MslTokKind::Semi) {
                        self.pos += 1;
                    }
                    self.expect_token(&MslTokKind::Semi, "declaration terminator")?;
                    continue;
                }
            }
            let func = self.parse_function()?;
            self.functions.push(func);
        }
        Ok(())
    }

    fn parse_struct(&mut self) -> Result<MslStructDecl, MslError> {
        let _kw = self.expect_ident("struct")?;
        let name = self.expect_ident("struct name")?;
        self.expect_token(&MslTokKind::LBrace, "struct body")?;
        let mut fields = Vec::new();
        while self.peek() != Some(&MslTokKind::RBrace) && self.pos < self.tokens.len() {
            if self.eat(&MslTokKind::Semi) {
                continue;
            }
            let mut ty = self.parse_type()?;
            let fname = self.expect_ident("struct field name")?;
            // Optional array suffix: `float x[2]`
            if self.eat(&MslTokKind::LBracket) {
                let len = match self.next() {
                    Some(MslToken {
                        kind: MslTokKind::IntLit { value, .. },
                        ..
                    }) if value > 0 => u32::try_from(value)
                        .map_err(|_| MslError::Parse("array length exceeds u32".into()))?,
                    _ => return Err(MslError::Parse("expected a positive array length".into())),
                };
                self.expect_token(&MslTokKind::RBracket, "struct array field")?;
                ty = MslType::Array {
                    elem: Box::new(ty),
                    len,
                };
            }
            let attrs = self.parse_attr_blocks()?;
            self.expect_token(&MslTokKind::Semi, "struct field end")?;
            fields.push(MslStructField {
                name: fname,
                ty,
                attrs,
            });
        }
        self.expect_token(&MslTokKind::RBrace, "struct close")?;
        self.eat(&MslTokKind::Semi);
        Ok(MslStructDecl { name, fields })
    }

    fn parse_function(&mut self) -> Result<MslFunction, MslError> {
        let mut stage = None;
        while let Some(MslTokKind::Ident(s)) = self.peek() {
            match s.as_str() {
                "kernel" => {
                    stage = Some(ShaderStage::Cs);
                    self.pos += 1;
                }
                "vertex" => {
                    stage = Some(ShaderStage::Vs);
                    self.pos += 1;
                }
                "fragment" => {
                    stage = Some(ShaderStage::Ps);
                    self.pos += 1;
                }
                "static" | "inline" | "constexpr" => {
                    self.pos += 1;
                }
                _ => break,
            }
        }
        let return_type = self.parse_type()?;
        let name = self.expect_ident("function name")?;
        self.expect_token(&MslTokKind::LParen, "function params")?;
        let mut params = Vec::new();
        while self.peek() != Some(&MslTokKind::RParen) && self.pos < self.tokens.len() {
            let ty = self.parse_type()?;
            let pname = if matches!(self.peek(), Some(MslTokKind::Ident(_))) {
                self.expect_ident("param name")?
            } else {
                format!("_arg{}", params.len())
            };
            let attrs = self.parse_attr_blocks()?;
            params.push(MslParam {
                name: pname,
                ty,
                attrs,
            });
            if !self.eat(&MslTokKind::Comma) {
                break;
            }
        }
        self.expect_token(&MslTokKind::RParen, "function params close")?;
        let return_attrs = self.parse_attr_blocks()?;
        // Forward declaration?
        if self.eat(&MslTokKind::Semi) {
            return Ok(MslFunction {
                name,
                stage,
                return_type,
                return_attrs,
                params,
                body: vec![],
            });
        }
        let body = self.parse_block(0)?;
        Ok(MslFunction {
            name,
            stage,
            return_type,
            return_attrs,
            params,
            body,
        })
    }

    fn parse_attr_blocks(&mut self) -> Result<Vec<MslAttr>, MslError> {
        let mut attrs = Vec::new();
        while self.eat(&MslTokKind::LAttr) {
            loop {
                if self.peek() == Some(&MslTokKind::RAttr) || self.pos >= self.tokens.len() {
                    break;
                }
                let aname = self.expect_ident("attribute name")?;
                let mut arg_raw = None;
                let mut parsed_index = None;
                let mut bad_index_expr = false;
                if self.eat(&MslTokKind::LParen) {
                    let mut depth = 1usize;
                    let mut raw_parts = Vec::new();
                    let mut tok_count = 0usize;
                    while depth > 0 && self.pos < self.tokens.len() {
                        match self.next() {
                            Some(MslToken {
                                kind: MslTokKind::LParen,
                                ..
                            }) => {
                                depth += 1;
                                raw_parts.push("(".into());
                                tok_count += 1;
                            }
                            Some(MslToken {
                                kind: MslTokKind::RParen,
                                ..
                            }) => {
                                depth -= 1;
                                if depth > 0 {
                                    raw_parts.push(")".into());
                                    tok_count += 1;
                                }
                            }
                            Some(t) => {
                                tok_count += 1;
                                raw_parts.push(token_to_raw(&t.kind));
                            }
                            None => break,
                        }
                    }
                    let joined = raw_parts.join("");
                    if matches!(
                        aname.as_str(),
                        "buffer" | "texture" | "sampler" | "id" | "color" | "attribute"
                    ) {
                        if tok_count == 1 {
                            if let Some(idx) = parse_msl_uint_attr_literal(&joined) {
                                parsed_index = Some(idx);
                            } else {
                                bad_index_expr = true;
                            }
                        } else {
                            // Expressions like `0+1` MUST NOT match digit substring -> fail closed!
                            bad_index_expr = true;
                        }
                    }
                    arg_raw = Some(joined);
                }
                attrs.push(MslAttr {
                    name: aname,
                    arg_raw,
                    parsed_index,
                    bad_index_expr,
                });
                if !self.eat(&MslTokKind::Comma) {
                    break;
                }
            }
            self.expect_token(&MslTokKind::RAttr, "attribute close")?;
        }
        Ok(attrs)
    }

    fn parse_type(&mut self) -> Result<MslType, MslError> {
        let mut space: Option<String> = None;
        let mut is_const = false;
        while let Some(MslTokKind::Ident(s)) = self.peek() {
            match s.as_str() {
                "device" | "constant" | "threadgroup" | "thread" => {
                    if s == "constant" {
                        is_const = true;
                    }
                    space = Some(s.clone());
                    self.pos += 1;
                }
                "const" => {
                    is_const = true;
                    self.pos += 1;
                }
                "metal" => {
                    if self.peek_at(1) == Some(&MslTokKind::ColonColon) {
                        self.pos += 2;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }

        let base_ident = self.expect_ident("type name")?;
        // Handle multi-word C++ unsigned/signed int spellings (`unsigned int`, `unsigned short`, `unsigned char`, `unsigned`)
        let base_ty = if base_ident == "unsigned" {
            match self.peek() {
                Some(MslTokKind::Ident(next)) if next == "int" => {
                    self.pos += 1;
                    MslType::Scalar(MslScalar::UInt)
                }
                Some(MslTokKind::Ident(next)) if next == "short" => {
                    self.pos += 1;
                    MslType::Scalar(MslScalar::UShort)
                }
                Some(MslTokKind::Ident(next)) if next == "char" => {
                    self.pos += 1;
                    MslType::Scalar(MslScalar::UChar)
                }
                _ => MslType::Scalar(MslScalar::UInt),
            }
        } else if base_ident == "signed" {
            match self.peek() {
                Some(MslTokKind::Ident(next)) if next == "int" => {
                    self.pos += 1;
                    MslType::Scalar(MslScalar::Int)
                }
                Some(MslTokKind::Ident(next)) if next == "short" => {
                    self.pos += 1;
                    MslType::Scalar(MslScalar::Short)
                }
                Some(MslTokKind::Ident(next)) if next == "char" => {
                    self.pos += 1;
                    MslType::Scalar(MslScalar::Char)
                }
                _ => MslType::Scalar(MslScalar::Int),
            }
        } else if let Some(dim) = base_ident.strip_prefix("texture") {
            // texture2d<float, access::write>
            let mut elem = MslScalar::Float;
            let mut access = "sample".to_string();
            if self.eat(&MslTokKind::Lt) {
                let tname = self.expect_ident("texture element type")?;
                elem = parse_scalar_name(&tname).unwrap_or(MslScalar::Float);
                if self.eat(&MslTokKind::Comma) {
                    let first = self.expect_ident("texture access")?;
                    if first == "access" && self.eat(&MslTokKind::ColonColon) {
                        access = self.expect_ident("texture access mode")?;
                    } else {
                        access = first;
                    }
                }
                self.expect_token(&MslTokKind::Gt, "texture template close")?;
            }
            MslType::Texture {
                dim: dim.to_string(),
                elem,
                access,
            }
        } else if base_ident == "sampler" {
            MslType::Sampler
        } else if base_ident == "void" {
            MslType::Void
        } else if let Some(t) = parse_builtin_value_type(&base_ident) {
            t
        } else if self.struct_names.contains(&base_ident) {
            MslType::Struct(base_ident)
        } else {
            MslType::Unknown(base_ident)
        };

        // Optional trailing const before `*`/`&`
        while matches!(self.peek(), Some(MslTokKind::Ident(s)) if s == "const") {
            is_const = true;
            self.pos += 1;
        }
        let is_ptr = self.eat(&MslTokKind::Star);
        let is_ref = !is_ptr && self.eat(&MslTokKind::Amp);
        if is_ptr || is_ref {
            let sp = space.unwrap_or_else(|| "thread".to_string());
            Ok(MslType::Pointer {
                space: sp,
                pointee: Box::new(base_ty),
                is_const,
                is_ref,
            })
        } else {
            Ok(base_ty)
        }
    }

    fn is_type_start(&self) -> bool {
        let Some(MslTokKind::Ident(s)) = self.peek() else {
            return false;
        };
        if matches!(
            s.as_str(),
            "device"
                | "constant"
                | "threadgroup"
                | "thread"
                | "const"
                | "unsigned"
                | "signed"
                | "void"
                | "sampler"
        ) || s.starts_with("texture")
            || parse_builtin_value_type(s).is_some()
            || self.struct_names.contains(s)
        {
            // Distinguish `float(x)` cast expression from `float x` var declaration!
            // If next token is `(`, it is a cast/constructor expression, NOT a var decl!
            if self.peek_at(1) == Some(&MslTokKind::LParen) {
                return false;
            }
            if s == "metal" && self.peek_at(1) == Some(&MslTokKind::ColonColon) {
                return true;
            }
            return true;
        }
        false
    }

    fn parse_block(&mut self, depth: usize) -> Result<Vec<MslStmt>, MslError> {
        if depth > MAX_PARSE_DEPTH {
            return Err(MslError::Parse(
                "nesting depth limit exceeded in MSL".into(),
            ));
        }
        self.expect_token(&MslTokKind::LBrace, "block start")?;
        let mut stmts = Vec::new();
        while self.peek() != Some(&MslTokKind::RBrace) && self.pos < self.tokens.len() {
            if self.eat(&MslTokKind::Semi) {
                continue;
            }
            stmts.push(self.parse_stmt(depth + 1)?);
        }
        self.expect_token(&MslTokKind::RBrace, "block close")?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self, depth: usize) -> Result<MslStmt, MslError> {
        if depth > MAX_PARSE_DEPTH {
            return Err(MslError::Parse("statement nesting depth exceeded".into()));
        }
        if self.peek() == Some(&MslTokKind::LBrace) {
            return Ok(MslStmt::Block(self.parse_block(depth + 1)?));
        }
        if let Some(MslTokKind::Ident(kw)) = self.peek().cloned() {
            match kw.as_str() {
                "if" => {
                    self.pos += 1;
                    self.expect_token(&MslTokKind::LParen, "if cond")?;
                    let cond = self.parse_expr(0)?;
                    self.expect_token(&MslTokKind::RParen, "if cond close")?;
                    let then_body = if self.peek() == Some(&MslTokKind::LBrace) {
                        self.parse_block(depth + 1)?
                    } else {
                        vec![self.parse_stmt(depth + 1)?]
                    };
                    let else_body = if matches!(self.peek(), Some(MslTokKind::Ident(e)) if e == "else")
                    {
                        self.pos += 1;
                        if self.peek() == Some(&MslTokKind::LBrace) {
                            self.parse_block(depth + 1)?
                        } else {
                            vec![self.parse_stmt(depth + 1)?]
                        }
                    } else {
                        vec![]
                    };
                    return Ok(MslStmt::If {
                        cond,
                        then_body,
                        else_body,
                    });
                }
                "return" => {
                    self.pos += 1;
                    if self.eat(&MslTokKind::Semi) {
                        return Ok(MslStmt::Return(None));
                    }
                    let expr = self.parse_expr(0)?;
                    self.expect_token(&MslTokKind::Semi, "return semi")?;
                    return Ok(MslStmt::Return(Some(expr)));
                }
                "for" | "while" | "do" | "switch" => {
                    self.unsupported_constructs
                        .push(format!("control_flow:{kw}"));
                    self.skip_unsupported_stmt();
                    return Ok(MslStmt::Unsupported {
                        kind: kw.clone(),
                        detail: format!("MSL {kw} loop/switch requires loop invariant"),
                    });
                }
                "discard_fragment" => {
                    self.pos += 1;
                    self.expect_token(&MslTokKind::LParen, "discard_fragment")?;
                    self.expect_token(&MslTokKind::RParen, "discard_fragment close")?;
                    self.expect_token(&MslTokKind::Semi, "discard_fragment semi")?;
                    return Ok(MslStmt::Expr(MslExpr::Call {
                        callee: "discard_fragment".into(),
                        args: vec![],
                    }));
                }
                _ => {}
            }
        }

        // Local variable declaration (`threadgroup uint bank[6];`, `uint x;`, `Pair p;`, `half h = ...;`)
        if self.is_type_start() {
            let is_threadgroup =
                matches!(self.peek(), Some(MslTokKind::Ident(s)) if s == "threadgroup");
            let mut ty = self.parse_type()?;
            let name = self.expect_ident("local var name")?;
            if self.eat(&MslTokKind::LBracket) {
                let len = match self.next() {
                    Some(MslToken {
                        kind: MslTokKind::IntLit { value, .. },
                        ..
                    }) if value > 0 => u32::try_from(value)
                        .map_err(|_| MslError::Parse("array length exceeds u32".into()))?,
                    _ => return Err(MslError::Parse("expected a positive array length".into())),
                };
                self.expect_token(&MslTokKind::RBracket, "local array size")?;
                ty = MslType::Array {
                    elem: Box::new(ty),
                    len,
                };
            }
            let init = if self.eat(&MslTokKind::Eq) {
                Some(self.parse_expr(0)?)
            } else {
                None
            };
            self.expect_token(&MslTokKind::Semi, "local var semi")?;
            return Ok(MslStmt::VarDecl {
                ty,
                name,
                init,
                is_threadgroup,
            });
        }

        // Expression or assignment statement
        let lhs = self.parse_expr(0)?;
        let assign_op = match self.peek() {
            Some(MslTokKind::Eq) => Some("="),
            Some(MslTokKind::PlusEq) => Some("+="),
            Some(MslTokKind::MinusEq) => Some("-="),
            Some(MslTokKind::StarEq) => Some("*="),
            Some(MslTokKind::SlashEq) => Some("/="),
            Some(MslTokKind::PercentEq) => Some("%="),
            Some(MslTokKind::AmpEq) => Some("&="),
            Some(MslTokKind::PipeEq) => Some("|="),
            Some(MslTokKind::CaretEq) => Some("^="),
            Some(MslTokKind::ShlEq) => Some("<<="),
            Some(MslTokKind::ShrEq) => Some(">>="),
            _ => None,
        };
        if let Some(op) = assign_op {
            self.pos += 1;
            let rhs = self.parse_expr(0)?;
            self.expect_token(&MslTokKind::Semi, "assign semi")?;
            return Ok(MslStmt::Assign {
                lhs,
                op: op.to_string(),
                rhs,
            });
        }
        self.expect_token(&MslTokKind::Semi, "expr semi")?;
        Ok(MslStmt::Expr(lhs))
    }

    fn skip_unsupported_stmt(&mut self) {
        let mut paren = 0usize;
        let mut brace = 0usize;
        let mut saw_brace = false;
        while self.pos < self.tokens.len() {
            match self.next().map(|t| t.kind) {
                Some(MslTokKind::LParen) => paren += 1,
                Some(MslTokKind::RParen) => paren = paren.saturating_sub(1),
                Some(MslTokKind::LBrace) => {
                    brace += 1;
                    saw_brace = true;
                }
                Some(MslTokKind::RBrace) => {
                    brace = brace.saturating_sub(1);
                    if saw_brace && brace == 0 {
                        break;
                    }
                }
                Some(MslTokKind::Semi) if paren == 0 && brace == 0 => break,
                _ => {}
            }
        }
    }

    fn parse_expr(&mut self, depth: usize) -> Result<MslExpr, MslError> {
        if depth > MAX_PARSE_DEPTH {
            return Err(MslError::Parse("expression nesting depth exceeded".into()));
        }
        self.parse_ternary(depth + 1)
    }

    fn parse_ternary(&mut self, depth: usize) -> Result<MslExpr, MslError> {
        let cond = self.parse_bin(depth + 1, 0)?;
        if self.eat(&MslTokKind::Question) {
            let then_e = self.parse_expr(depth + 1)?;
            self.expect_token(&MslTokKind::Colon, "ternary ':'")?;
            let else_e = self.parse_ternary(depth + 1)?;
            Ok(MslExpr::Ternary {
                cond: Box::new(cond),
                then_e: Box::new(then_e),
                else_e: Box::new(else_e),
            })
        } else {
            Ok(cond)
        }
    }

    fn parse_bin(&mut self, depth: usize, min_prec: u8) -> Result<MslExpr, MslError> {
        let mut lhs = self.parse_unary(depth + 1)?;
        let mut nesting = depth;
        while let Some((op, prec)) = self.peek().and_then(bin_op_prec) {
            if prec < min_prec {
                break;
            }
            self.pos += 1;
            nesting += 1;
            if nesting > MAX_PARSE_DEPTH {
                return Err(MslError::Parse(
                    "binary expression nesting depth exceeded".into(),
                ));
            }
            let rhs = self.parse_bin(nesting, prec + 1)?;
            lhs = MslExpr::Binary {
                op: op.to_string(),
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<MslExpr, MslError> {
        if depth > MAX_PARSE_DEPTH {
            return Err(MslError::Parse("unary nesting depth exceeded".into()));
        }
        match self.peek() {
            Some(MslTokKind::Minus) => {
                self.pos += 1;
                let e = self.parse_unary(depth + 1)?;
                Ok(MslExpr::Unary {
                    op: "-".into(),
                    operand: Box::new(e),
                })
            }
            Some(MslTokKind::Plus) => {
                self.pos += 1;
                self.parse_unary(depth + 1)
            }
            Some(MslTokKind::Bang) => {
                self.pos += 1;
                let e = self.parse_unary(depth + 1)?;
                Ok(MslExpr::Unary {
                    op: "!".into(),
                    operand: Box::new(e),
                })
            }
            Some(MslTokKind::Tilde) => {
                self.pos += 1;
                let e = self.parse_unary(depth + 1)?;
                Ok(MslExpr::Unary {
                    op: "~".into(),
                    operand: Box::new(e),
                })
            }
            // C-style cast `(float)x`
            Some(MslTokKind::LParen) => {
                let save = self.pos;
                self.pos += 1;
                if let Some(MslTokKind::Ident(s)) = self.peek().cloned() {
                    if parse_builtin_value_type(&s).is_some()
                        && self.peek_at(1) == Some(&MslTokKind::RParen)
                    {
                        self.pos += 2;
                        if let Some(ty) = parse_builtin_value_type(&s) {
                            let operand = self.parse_unary(depth + 1)?;
                            return Ok(MslExpr::Cast {
                                target: ty,
                                expr: Box::new(operand),
                            });
                        }
                    }
                }
                self.pos = save;
                self.parse_postfix(depth + 1)
            }
            _ => self.parse_postfix(depth + 1),
        }
    }

    fn parse_postfix(&mut self, depth: usize) -> Result<MslExpr, MslError> {
        let mut expr = self.parse_primary(depth + 1)?;
        let mut nesting = depth;
        loop {
            if nesting > MAX_PARSE_DEPTH {
                return Err(MslError::Parse(
                    "postfix expression nesting depth exceeded".into(),
                ));
            }
            nesting += 1;
            if self.eat(&MslTokKind::Dot) || self.eat(&MslTokKind::Arrow) {
                let field = self.expect_ident("member access")?;
                if self.eat(&MslTokKind::LParen) {
                    let args = self.parse_arg_list(depth + 1)?;
                    expr = MslExpr::MethodCall {
                        receiver: Box::new(expr),
                        method: field,
                        args,
                    };
                } else {
                    expr = MslExpr::Member {
                        base: Box::new(expr),
                        field,
                    };
                }
            } else if self.eat(&MslTokKind::LBracket) {
                let idx = self.parse_expr(depth + 1)?;
                self.expect_token(&MslTokKind::RBracket, "index close")?;
                expr = MslExpr::Index {
                    base: Box::new(expr),
                    index: Box::new(idx),
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self, depth: usize) -> Result<MslExpr, MslError> {
        match self.next() {
            Some(MslToken {
                kind: MslTokKind::IntLit {
                    value, unsigned, ..
                },
                ..
            }) => Ok(MslExpr::IntLit {
                value,
                unsigned,
                width: 32,
            }),
            Some(MslToken {
                kind: MslTokKind::FloatLit { raw, is_half },
                ..
            }) => {
                let core = raw.trim_end_matches(['f', 'F', 'h', 'H']);
                let value = core
                    .parse::<f64>()
                    .map_err(|_| MslError::Parse(format!("invalid float literal '{raw}'")))?;
                Ok(MslExpr::FloatLit { value, is_half })
            }
            Some(MslToken {
                kind: MslTokKind::LParen,
                ..
            }) => {
                let inner = self.parse_expr(depth + 1)?;
                self.expect_token(&MslTokKind::RParen, "grouped expr")?;
                Ok(inner)
            }
            Some(MslToken {
                kind: MslTokKind::LBrace,
                ..
            }) => {
                let mut items = Vec::new();
                while self.peek() != Some(&MslTokKind::RBrace) && self.pos < self.tokens.len() {
                    items.push(self.parse_expr(depth + 1)?);
                    if !self.eat(&MslTokKind::Comma) {
                        break;
                    }
                }
                self.expect_token(&MslTokKind::RBrace, "init list")?;
                Ok(MslExpr::InitList(items))
            }
            Some(MslToken {
                kind: MslTokKind::Ident(mut name),
                ..
            }) => {
                if name == "true" {
                    return Ok(MslExpr::BoolLit(true));
                }
                if name == "false" {
                    return Ok(MslExpr::BoolLit(false));
                }
                // Handle `metal::foo` or `mem_flags::mem_threadgroup`
                while self.eat(&MslTokKind::ColonColon) {
                    let sub = self.expect_ident("qualified name")?;
                    if name == "metal" {
                        name = sub;
                    } else {
                        name = format!("{name}::{sub}");
                    }
                }
                // `static_cast<T>(e)` or `as_type<T>(e)`
                if matches!(name.as_str(), "static_cast" | "as_type") && self.eat(&MslTokKind::Lt) {
                    let target = self.parse_type()?;
                    self.expect_token(&MslTokKind::Gt, "cast template '>'")?;
                    self.expect_token(&MslTokKind::LParen, "cast '('")?;
                    let inner = self.parse_expr(depth + 1)?;
                    self.expect_token(&MslTokKind::RParen, "cast ')'")?;
                    if name == "as_type" {
                        return Ok(MslExpr::Call {
                            callee: format!("as_type<{}>", target.canonical_sig()),
                            args: vec![inner],
                        });
                    }
                    return Ok(MslExpr::Cast {
                        target,
                        expr: Box::new(inner),
                    });
                }
                if self.eat(&MslTokKind::LParen) {
                    let mut args = self.parse_arg_list(depth + 1)?;
                    if args.len() == 1 {
                        if let Some(ty) = parse_builtin_value_type(&name) {
                            if matches!(ty, MslType::Scalar(_)) {
                                if let Some(arg) = args.pop() {
                                    return Ok(MslExpr::Cast {
                                        target: ty,
                                        expr: Box::new(arg),
                                    });
                                }
                            }
                        }
                    }
                    return Ok(MslExpr::Call { callee: name, args });
                }
                Ok(MslExpr::Ident(name))
            }
            other => Err(MslError::Parse(format!(
                "unexpected token {other:?} in expression at line {}",
                self.cur_line()
            ))),
        }
    }

    fn parse_arg_list(&mut self, depth: usize) -> Result<Vec<MslExpr>, MslError> {
        let mut args = Vec::new();
        while self.peek() != Some(&MslTokKind::RParen) && self.pos < self.tokens.len() {
            args.push(self.parse_expr(depth + 1)?);
            if !self.eat(&MslTokKind::Comma) {
                break;
            }
        }
        self.expect_token(&MslTokKind::RParen, "argument list close")?;
        Ok(args)
    }
}

fn bin_op_prec(tok: &MslTokKind) -> Option<(&'static str, u8)> {
    match tok {
        MslTokKind::PipePipe => Some(("||", 1)),
        MslTokKind::AmpAmp => Some(("&&", 2)),
        MslTokKind::Pipe => Some(("|", 3)),
        MslTokKind::Caret => Some(("^", 4)),
        MslTokKind::Amp => Some(("&", 5)),
        MslTokKind::EqEq => Some(("==", 6)),
        MslTokKind::BangEq => Some(("!=", 6)),
        MslTokKind::Lt => Some(("<", 7)),
        MslTokKind::Le => Some(("<=", 7)),
        MslTokKind::Gt => Some((">", 7)),
        MslTokKind::Ge => Some((">=", 7)),
        MslTokKind::Shl => Some(("<<", 8)),
        MslTokKind::Shr => Some((">>", 8)),
        MslTokKind::Plus => Some(("+", 9)),
        MslTokKind::Minus => Some(("-", 9)),
        MslTokKind::Star => Some(("*", 10)),
        MslTokKind::Slash => Some(("/", 10)),
        MslTokKind::Percent => Some(("%", 10)),
        _ => None,
    }
}

fn token_to_raw(kind: &MslTokKind) -> String {
    match kind {
        MslTokKind::Ident(s) => s.clone(),
        MslTokKind::IntLit { raw, .. } => raw.clone(),
        MslTokKind::FloatLit { raw, .. } => raw.clone(),
        MslTokKind::Plus => "+".into(),
        MslTokKind::Minus => "-".into(),
        MslTokKind::Star => "*".into(),
        MslTokKind::Slash => "/".into(),
        MslTokKind::Colon => ":".into(),
        MslTokKind::ColonColon => "::".into(),
        MslTokKind::Comma => ",".into(),
        other => format!("{other:?}"),
    }
}

pub fn parse_scalar_name(s: &str) -> Option<MslScalar> {
    match s {
        "bool" => Some(MslScalar::Bool),
        "char" | "int8_t" => Some(MslScalar::Char),
        "uchar" | "uint8_t" => Some(MslScalar::UChar),
        "short" | "int16_t" => Some(MslScalar::Short),
        "ushort" | "uint16_t" => Some(MslScalar::UShort),
        "int" | "int32_t" => Some(MslScalar::Int),
        "uint" | "uint32_t" => Some(MslScalar::UInt),
        "half" => Some(MslScalar::Half),
        "float" => Some(MslScalar::Float),
        _ => None,
    }
}

pub fn parse_builtin_value_type(s: &str) -> Option<MslType> {
    if let Some(sc) = parse_scalar_name(s) {
        return Some(MslType::Scalar(sc));
    }
    let (packed, rest) = match s.strip_prefix("packed_") {
        Some(r) => (true, r),
        None => (false, s),
    };
    // Matrices: float2x2, float3x3, float4x4, half2x2, etc.
    if !packed {
        for (pfx, elem) in [("float", MslScalar::Float), ("half", MslScalar::Half)] {
            if let Some(dims) = rest.strip_prefix(pfx) {
                if dims.len() == 3 && dims.as_bytes()[1] == b'x' {
                    let c = dims.as_bytes()[0].wrapping_sub(b'0');
                    let r = dims.as_bytes()[2].wrapping_sub(b'0');
                    if (2..=4).contains(&c) && (2..=4).contains(&r) {
                        return Some(MslType::Matrix {
                            elem,
                            cols: c,
                            rows: r,
                        });
                    }
                }
            }
        }
    }
    // Vectors: {scalar}{2|3|4}
    let last = rest.bytes().last()?;
    if matches!(last, b'2' | b'3' | b'4') {
        let base = &rest[..rest.len() - 1];
        if let Some(elem) = parse_scalar_name(base) {
            return Some(MslType::Vector {
                elem,
                len: last - b'0',
                packed,
            });
        }
    }
    None
}

fn type_uses_float(ty: &MslType, structs: &BTreeMap<String, MslStructDecl>, depth: usize) -> bool {
    if depth > 8 {
        return true;
    }
    match ty {
        MslType::Scalar(s) => s.is_float(),
        MslType::Vector { elem, .. } | MslType::Matrix { elem, .. } => elem.is_float(),
        MslType::Array { elem, .. } | MslType::Pointer { pointee: elem, .. } => {
            type_uses_float(elem, structs, depth + 1)
        }
        MslType::Texture { elem, .. } => elem.is_float(),
        MslType::Struct(name) => structs.get(name).is_some_and(|st| {
            st.fields
                .iter()
                .any(|f| type_uses_float(&f.ty, structs, depth + 1))
        }),
        _ => false,
    }
}

fn expr_uses_float(e: &MslExpr, structs: &BTreeMap<String, MslStructDecl>) -> bool {
    match e {
        MslExpr::FloatLit { .. } => true,
        MslExpr::Cast { target, expr } => {
            type_uses_float(target, structs, 0) || expr_uses_float(expr, structs)
        }
        MslExpr::Call { callee, args } => {
            parse_builtin_value_type(callee).is_some_and(|t| type_uses_float(&t, structs, 0))
                || matches!(
                    callee.as_str(),
                    "sin"
                        | "cos"
                        | "exp"
                        | "exp2"
                        | "log"
                        | "log2"
                        | "pow"
                        | "sqrt"
                        | "rsqrt"
                        | "fma"
                        | "mix"
                        | "clamp"
                        | "saturate"
                        | "dfdx"
                        | "dfdy"
                        | "fwidth"
                )
                || args.iter().any(|a| expr_uses_float(a, structs))
        }
        MslExpr::MethodCall {
            receiver,
            method,
            args,
        } => {
            matches!(method.as_str(), "sample")
                || expr_uses_float(receiver, structs)
                || args.iter().any(|a| expr_uses_float(a, structs))
        }
        MslExpr::Unary { operand, .. } => expr_uses_float(operand, structs),
        MslExpr::Binary { lhs, rhs, .. } => {
            expr_uses_float(lhs, structs) || expr_uses_float(rhs, structs)
        }
        MslExpr::Ternary {
            cond,
            then_e,
            else_e,
        } => {
            expr_uses_float(cond, structs)
                || expr_uses_float(then_e, structs)
                || expr_uses_float(else_e, structs)
        }
        MslExpr::Member { base, .. } => expr_uses_float(base, structs),
        MslExpr::Index { base, index } => {
            expr_uses_float(base, structs) || expr_uses_float(index, structs)
        }
        MslExpr::InitList(items) => items.iter().any(|x| expr_uses_float(x, structs)),
        _ => false,
    }
}

fn stmts_use_float(stmts: &[MslStmt], structs: &BTreeMap<String, MslStructDecl>) -> bool {
    stmts.iter().any(|st| match st {
        MslStmt::VarDecl { ty, init, .. } => {
            type_uses_float(ty, structs, 0)
                || init.as_ref().is_some_and(|e| expr_uses_float(e, structs))
        }
        MslStmt::Assign { lhs, rhs, .. } => {
            expr_uses_float(lhs, structs) || expr_uses_float(rhs, structs)
        }
        MslStmt::Expr(e) => expr_uses_float(e, structs),
        MslStmt::Return(e) => e.as_ref().is_some_and(|x| expr_uses_float(x, structs)),
        MslStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_uses_float(cond, structs)
                || stmts_use_float(then_body, structs)
                || stmts_use_float(else_body, structs)
        }
        MslStmt::Block(b) => stmts_use_float(b, structs),
        MslStmt::Unsupported { .. } => false,
    })
}

fn module_uses_float(structs: &BTreeMap<String, MslStructDecl>, functions: &[MslFunction]) -> bool {
    functions.iter().any(|f| {
        type_uses_float(&f.return_type, structs, 0)
            || f.params.iter().any(|p| {
                // Builtin `float4 p [[position]]` in integer-return fragment shader only counts if body uses it,
                // unless return type or buffer/texture/body uses float.
                !p.attrs.iter().any(|a| a.name == "position") && type_uses_float(&p.ty, structs, 0)
            })
            || stmts_use_float(&f.body, structs)
    })
}
