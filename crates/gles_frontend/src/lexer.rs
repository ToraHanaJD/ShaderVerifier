use crate::error::GlesError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GlesTokKind {
    Ident(String),
    IntLit {
        raw: String,
        value: u64,
        unsigned: bool,
    },
    FloatLit {
        raw: String,
    },
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Colon,
    Dot,
    Question,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Bang,
    Eq,
    Lt,
    Gt,
    EqEq,
    BangEq,
    Le,
    Ge,
    AmpAmp,
    PipePipe,
    Shl,
    Shr,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    AmpEq,
    PipeEq,
    CaretEq,
    ShlEq,
    ShrEq,
    PlusPlus,
    MinusMinus,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlesToken {
    pub kind: GlesTokKind,
    pub line: u32,
}

/// Fail-closed GLSL ES 3.x preprocessor check & lexer:
/// - Rejects line splices (`\` + newline, `??/`) before comment stripping.
/// - Requires `#version 300 es`, `#version 310 es`, or `#version 320 es`.
/// - Rejects unexpanded `#define`, `#if*`, `#include`, `#undef`.
/// - Allows `#extension ...` and `#line ...`.
pub fn preprocess_and_lex_gles(source: &str) -> Result<(u32, Vec<GlesToken>), GlesError> {
    if source.contains("??/") {
        return Err(GlesError::Lex(
            "trigraph line-splice '??/' disallowed in GLES".into(),
        ));
    }
    let bytes = source.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'\\' {
            let next = bytes.get(i + 1).copied();
            if next == Some(b'\n')
                || (next == Some(b'\r') && bytes.get(i + 2).copied() == Some(b'\n'))
            {
                return Err(GlesError::Lex(
                    "backslash line-splice disallowed in GLES".into(),
                ));
            }
        }
    }

    // Strip // and /* ... */ comments preserving line breaks
    let mut stripped = String::with_capacity(source.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'\n' {
                    stripped.push('\n');
                }
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(GlesError::Lex("unterminated block comment in GLES".into()));
            }
            stripped.push(' ');
        } else {
            if !bytes[i].is_ascii() {
                return Err(GlesError::Lex("non-ASCII token in shader source".into()));
            }
            stripped.push(bytes[i] as char);
            i += 1;
        }
    }

    let mut version: Option<u32> = None;
    let mut clean = String::with_capacity(stripped.len());
    for (idx, line) in stripped.lines().enumerate() {
        let trim = line.trim();
        if let Some(after) = trim.strip_prefix('#') {
            let rest = after.trim_start();
            if let Some(vrest) = rest.strip_prefix("version ") {
                let parts: Vec<&str> = vrest.split_whitespace().collect();
                if parts.len() == 2 && parts[1] == "es" {
                    let v = parts[0].parse::<u32>().map_err(|_| {
                        GlesError::Lex(format!("invalid #version number on line {}", idx + 1))
                    })?;
                    if !matches!(v, 300 | 310 | 320) {
                        return Err(GlesError::Lex(format!(
                            "unsupported GLSL ES version {v} (expected 300, 310, or 320)"
                        )));
                    }
                    version = Some(v);
                } else {
                    return Err(GlesError::Lex(format!(
                        "unsupported #version directive '{trim}' (expected '#version 300/310/320 es')"
                    )));
                }
                clean.push('\n');
            } else if rest.starts_with("extension ") || rest.starts_with("line ") {
                clean.push('\n');
            } else {
                return Err(GlesError::Lex(format!(
                    "disallowed/unexpanded GLSL preprocessor directive on line {}: '{trim}'",
                    idx + 1
                )));
            }
        } else {
            clean.push_str(line);
            clean.push('\n');
        }
    }

    let ver = version.ok_or_else(|| {
        GlesError::Lex("missing required '#version 300/310/320 es' directive".into())
    })?;
    let toks = tokenize_gles(&clean)?;
    Ok((ver, toks))
}

fn tokenize_gles(src: &str) -> Result<Vec<GlesToken>, GlesError> {
    let b = src.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    let mut line = 1u32;
    let mut out = Vec::new();

    while i < n {
        let c = b[i] as char;
        if c == '\n' {
            line += 1;
            i += 1;
            continue;
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < n && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(GlesToken {
                kind: GlesTokKind::Ident(src[start..i].to_string()),
                line,
            });
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < n && (b[i + 1] as char).is_ascii_digit()) {
            let start = i;
            if c == '0' && i + 1 < n && matches!(b[i + 1], b'x' | b'X') {
                i += 2;
                while i < n && (b[i] as char).is_ascii_hexdigit() {
                    i += 1;
                }
                let mut unsigned = false;
                if i < n && matches!(b[i], b'u' | b'U') {
                    unsigned = true;
                    i += 1;
                }
                let raw = &src[start..i];
                let core = raw
                    .trim_start_matches("0x")
                    .trim_start_matches("0X")
                    .trim_end_matches(['u', 'U']);
                let value = u64::from_str_radix(core, 16)
                    .map_err(|_| GlesError::Lex(format!("invalid hex literal '{raw}'")))?;
                out.push(GlesToken {
                    kind: GlesTokKind::IntLit {
                        raw: raw.to_string(),
                        value,
                        unsigned,
                    },
                    line,
                });
                continue;
            }
            let mut is_float = false;
            while i < n && (b[i] as char).is_ascii_digit() {
                i += 1;
            }
            if i < n && b[i] == b'.' {
                is_float = true;
                i += 1;
                while i < n && (b[i] as char).is_ascii_digit() {
                    i += 1;
                }
            }
            if i < n && matches!(b[i], b'e' | b'E') {
                is_float = true;
                i += 1;
                if i < n && matches!(b[i], b'+' | b'-') {
                    i += 1;
                }
                while i < n && (b[i] as char).is_ascii_digit() {
                    i += 1;
                }
            }
            if is_float || (i < n && matches!(b[i], b'f' | b'F')) {
                if i < n && matches!(b[i], b'f' | b'F') {
                    i += 1;
                }
                out.push(GlesToken {
                    kind: GlesTokKind::FloatLit {
                        raw: src[start..i].to_string(),
                    },
                    line,
                });
                continue;
            }
            let mut unsigned = false;
            if i < n && matches!(b[i], b'u' | b'U') {
                unsigned = true;
                i += 1;
            }
            let raw = &src[start..i];
            let core = raw.trim_end_matches(['u', 'U']);
            let value = if core.len() > 1 && core.starts_with('0') {
                u64::from_str_radix(core, 8)
                    .map_err(|_| GlesError::Lex(format!("invalid octal literal '{raw}'")))?
            } else {
                core.parse::<u64>()
                    .map_err(|_| GlesError::Lex(format!("invalid int literal '{raw}'")))?
            };
            out.push(GlesToken {
                kind: GlesTokKind::IntLit {
                    raw: raw.to_string(),
                    value,
                    unsigned,
                },
                line,
            });
            continue;
        }
        if i + 3 <= n {
            match &src[i..i + 3] {
                "<<=" => {
                    out.push(GlesToken {
                        kind: GlesTokKind::ShlEq,
                        line,
                    });
                    i += 3;
                    continue;
                }
                ">>=" => {
                    out.push(GlesToken {
                        kind: GlesTokKind::ShrEq,
                        line,
                    });
                    i += 3;
                    continue;
                }
                _ => {}
            }
        }
        if i + 2 <= n {
            let tok2 = match &src[i..i + 2] {
                "==" => Some(GlesTokKind::EqEq),
                "!=" => Some(GlesTokKind::BangEq),
                "<=" => Some(GlesTokKind::Le),
                ">=" => Some(GlesTokKind::Ge),
                "&&" => Some(GlesTokKind::AmpAmp),
                "||" => Some(GlesTokKind::PipePipe),
                "<<" => Some(GlesTokKind::Shl),
                ">>" => Some(GlesTokKind::Shr),
                "+=" => Some(GlesTokKind::PlusEq),
                "-=" => Some(GlesTokKind::MinusEq),
                "*=" => Some(GlesTokKind::StarEq),
                "/=" => Some(GlesTokKind::SlashEq),
                "%=" => Some(GlesTokKind::PercentEq),
                "&=" => Some(GlesTokKind::AmpEq),
                "|=" => Some(GlesTokKind::PipeEq),
                "^=" => Some(GlesTokKind::CaretEq),
                "++" => Some(GlesTokKind::PlusPlus),
                "--" => Some(GlesTokKind::MinusMinus),
                _ => None,
            };
            if let Some(kind) = tok2 {
                out.push(GlesToken { kind, line });
                i += 2;
                continue;
            }
        }
        let single = match c {
            '(' => GlesTokKind::LParen,
            ')' => GlesTokKind::RParen,
            '{' => GlesTokKind::LBrace,
            '}' => GlesTokKind::RBrace,
            '[' => GlesTokKind::LBracket,
            ']' => GlesTokKind::RBracket,
            ',' => GlesTokKind::Comma,
            ';' => GlesTokKind::Semi,
            ':' => GlesTokKind::Colon,
            '.' => GlesTokKind::Dot,
            '?' => GlesTokKind::Question,
            '+' => GlesTokKind::Plus,
            '-' => GlesTokKind::Minus,
            '*' => GlesTokKind::Star,
            '/' => GlesTokKind::Slash,
            '%' => GlesTokKind::Percent,
            '&' => GlesTokKind::Amp,
            '|' => GlesTokKind::Pipe,
            '^' => GlesTokKind::Caret,
            '~' => GlesTokKind::Tilde,
            '!' => GlesTokKind::Bang,
            '=' => GlesTokKind::Eq,
            '<' => GlesTokKind::Lt,
            '>' => GlesTokKind::Gt,
            other => {
                return Err(GlesError::Lex(format!(
                    "unexpected character '{other}' at line {line}"
                )));
            }
        };
        out.push(GlesToken { kind: single, line });
        i += 1;
    }

    Ok(out)
}
