use crate::error::MslError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MslTokKind {
    Ident(String),
    IntLit {
        raw: String,
        value: u64,
        unsigned: bool,
    },
    FloatLit {
        raw: String,
        is_half: bool,
    },
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    LAttr, // [[
    RAttr, // ]]
    Comma,
    Semi,
    Colon,
    ColonColon,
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
    Arrow,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MslToken {
    pub kind: MslTokKind,
    pub line: u32,
}

/// Strict single-literal-token integer attribute index parser (supports decimal, octal `07`/`010`,
/// hex `0x1`, binary `0b1`, optional unsigned suffix `u`/`ul`/`ull`, and REJECTS expressions like `0+1`!).
pub fn parse_msl_uint_attr_literal(raw: &str) -> Option<u32> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    // Strip at most one valid C++ unsigned/long suffix at the end
    let mut core = s;
    for suf in [
        "ull", "ULL", "llu", "LLU", "ul", "UL", "lu", "LU", "ll", "LL", "u", "U", "l", "L",
    ] {
        if let Some(stripped) = core.strip_suffix(suf) {
            core = stripped;
            break;
        }
    }
    if core.is_empty() {
        return None;
    }
    if let Some(hex_digits) = core.strip_prefix("0x").or_else(|| core.strip_prefix("0X")) {
        if hex_digits.is_empty() || !hex_digits.chars().all(|c| c.is_ascii_hexdigit()) {
            return None;
        }
        return u32::from_str_radix(hex_digits, 16).ok();
    }
    if let Some(bin_digits) = core.strip_prefix("0b").or_else(|| core.strip_prefix("0B")) {
        if bin_digits.is_empty() || !bin_digits.chars().all(|c| c == '0' || c == '1') {
            return None;
        }
        return u32::from_str_radix(bin_digits, 2).ok();
    }
    if !core.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    if core.len() > 1 && core.starts_with('0') {
        // C++ / MSL octal integer literal (`07` -> 7, `010` -> 8; reject `08`/`09`!)
        if !core.chars().all(|c| ('0'..='7').contains(&c)) {
            return None;
        }
        return u32::from_str_radix(core, 8).ok();
    }
    core.parse::<u32>().ok()
}

/// Fail-closed pre-scan & comment stripping:
/// 1. Rejects backslash line-splices (`\` + `\n`/`\r\n`) and trigraphs (`??/`) BEFORE stripping comments.
/// 2. Strips `//` and `/* ... */` comments (preserving line count).
/// 3. Validates every `#` preprocessor line against the strict MSL whitelist:
///    `#include <metal_stdlib>`, `#include <simd/simd.h>`, `#line ...`, `#pragma clang diagnostic ...`.
///    Rejects `#define`, `#if*`, `#undef`, other `#include`, etc.
pub fn preprocess_and_lex_msl(source: &str) -> Result<Vec<MslToken>, MslError> {
    if source.contains("??/") {
        return Err(MslError::Lex(
            "trigraph line-splice '??/' is disallowed in verified MSL".into(),
        ));
    }
    let bytes = source.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'\\' {
            let next = bytes.get(i + 1).copied();
            if next == Some(b'\n')
                || (next == Some(b'\r') && bytes.get(i + 2).copied() == Some(b'\n'))
            {
                return Err(MslError::Lex(
                    "backslash line-splice is disallowed in verified MSL".into(),
                ));
            }
        }
    }

    // Strip comments while preserving line breaks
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
                return Err(MslError::Lex("unterminated block comment in MSL".into()));
            }
            stripped.push(' ');
        } else {
            if !bytes[i].is_ascii() {
                return Err(MslError::Lex("non-ASCII token in shader source".into()));
            }
            stripped.push(bytes[i] as char);
            i += 1;
        }
    }

    // Validate preprocessor directives line-by-line
    let mut clean = String::with_capacity(stripped.len());
    for (idx, line) in stripped.lines().enumerate() {
        let trim = line.trim();
        if let Some(after) = trim.strip_prefix('#') {
            let rest = after.trim_start();
            let allowed = rest == "include <metal_stdlib>"
                || rest == "include <simd/simd.h>"
                || rest.starts_with("line ")
                || rest == "pragma once";
            if !allowed {
                return Err(MslError::Lex(format!(
                    "disallowed MSL preprocessor directive on line {}: '{trim}'",
                    idx + 1
                )));
            }
            clean.push('\n');
        } else {
            clean.push_str(line);
            clean.push('\n');
        }
    }

    tokenize_msl(&clean)
}

fn tokenize_msl(src: &str) -> Result<Vec<MslToken>, MslError> {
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
        // Identifiers / keywords
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < n && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(MslToken {
                kind: MslTokKind::Ident(src[start..i].to_string()),
                line,
            });
            continue;
        }
        // Numeric literals (hex, bin, octal, decimal, float with optional exponent / f / h suffix)
        if c.is_ascii_digit() || (c == '.' && i + 1 < n && (b[i + 1] as char).is_ascii_digit()) {
            let start = i;
            if c == '0' && i + 1 < n && matches!(b[i + 1], b'x' | b'X') {
                i += 2;
                while i < n && (b[i] as char).is_ascii_hexdigit() {
                    i += 1;
                }
                let mut unsigned = false;
                while i < n && matches!(b[i], b'u' | b'U' | b'l' | b'L') {
                    if matches!(b[i], b'u' | b'U') {
                        unsigned = true;
                    }
                    i += 1;
                }
                let raw = &src[start..i];
                let core = raw
                    .trim_start_matches("0x")
                    .trim_start_matches("0X")
                    .trim_end_matches(['u', 'U', 'l', 'L']);
                let value = u64::from_str_radix(core, 16).map_err(|_| {
                    MslError::Lex(format!("invalid hex literal '{raw}' at line {line}"))
                })?;
                out.push(MslToken {
                    kind: MslTokKind::IntLit {
                        raw: raw.to_string(),
                        value,
                        unsigned,
                    },
                    line,
                });
                continue;
            }
            if c == '0' && i + 1 < n && matches!(b[i + 1], b'b' | b'B') {
                i += 2;
                while i < n && matches!(b[i], b'0' | b'1') {
                    i += 1;
                }
                let mut unsigned = false;
                while i < n && matches!(b[i], b'u' | b'U' | b'l' | b'L') {
                    if matches!(b[i], b'u' | b'U') {
                        unsigned = true;
                    }
                    i += 1;
                }
                let raw = &src[start..i];
                let core = raw
                    .trim_start_matches("0b")
                    .trim_start_matches("0B")
                    .trim_end_matches(['u', 'U', 'l', 'L']);
                let value = u64::from_str_radix(core, 2).map_err(|_| {
                    MslError::Lex(format!("invalid bin literal '{raw}' at line {line}"))
                })?;
                out.push(MslToken {
                    kind: MslTokKind::IntLit {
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
            if is_float || (i < n && matches!(b[i], b'f' | b'F' | b'h' | b'H')) {
                let mut is_half = false;
                if i < n && matches!(b[i], b'f' | b'F' | b'h' | b'H') {
                    is_half = matches!(b[i], b'h' | b'H');
                    i += 1;
                }
                out.push(MslToken {
                    kind: MslTokKind::FloatLit {
                        raw: src[start..i].to_string(),
                        is_half,
                    },
                    line,
                });
                continue;
            }
            let mut unsigned = false;
            while i < n && matches!(b[i], b'u' | b'U' | b'l' | b'L') {
                if matches!(b[i], b'u' | b'U') {
                    unsigned = true;
                }
                i += 1;
            }
            let raw = &src[start..i];
            let core = raw.trim_end_matches(['u', 'U', 'l', 'L']);
            let value = if core.len() > 1 && core.starts_with('0') {
                u64::from_str_radix(core, 8).map_err(|_| {
                    MslError::Lex(format!("invalid octal literal '{raw}' at line {line}"))
                })?
            } else {
                core.parse::<u64>().map_err(|_| {
                    MslError::Lex(format!("invalid int literal '{raw}' at line {line}"))
                })?
            };
            out.push(MslToken {
                kind: MslTokKind::IntLit {
                    raw: raw.to_string(),
                    value,
                    unsigned,
                },
                line,
            });
            continue;
        }

        // 3-char operators
        if i + 3 <= n {
            let tri = &src[i..i + 3];
            if tri == "<<=" {
                out.push(MslToken {
                    kind: MslTokKind::ShlEq,
                    line,
                });
                i += 3;
                continue;
            }
            if tri == ">>=" {
                out.push(MslToken {
                    kind: MslTokKind::ShrEq,
                    line,
                });
                i += 3;
                continue;
            }
        }
        // 2-char operators & attribute brackets
        if i + 2 <= n {
            let pair = &src[i..i + 2];
            let tok2 = match pair {
                "[[" => Some(MslTokKind::LAttr),
                "]]" => Some(MslTokKind::RAttr),
                "::" => Some(MslTokKind::ColonColon),
                "==" => Some(MslTokKind::EqEq),
                "!=" => Some(MslTokKind::BangEq),
                "<=" => Some(MslTokKind::Le),
                ">=" => Some(MslTokKind::Ge),
                "&&" => Some(MslTokKind::AmpAmp),
                "||" => Some(MslTokKind::PipePipe),
                "<<" => Some(MslTokKind::Shl),
                ">>" => Some(MslTokKind::Shr),
                "+=" => Some(MslTokKind::PlusEq),
                "-=" => Some(MslTokKind::MinusEq),
                "*=" => Some(MslTokKind::StarEq),
                "/=" => Some(MslTokKind::SlashEq),
                "%=" => Some(MslTokKind::PercentEq),
                "&=" => Some(MslTokKind::AmpEq),
                "|=" => Some(MslTokKind::PipeEq),
                "^=" => Some(MslTokKind::CaretEq),
                "++" => Some(MslTokKind::PlusPlus),
                "--" => Some(MslTokKind::MinusMinus),
                "->" => Some(MslTokKind::Arrow),
                _ => None,
            };
            if let Some(kind) = tok2 {
                out.push(MslToken { kind, line });
                i += 2;
                continue;
            }
        }

        let single = match c {
            '(' => MslTokKind::LParen,
            ')' => MslTokKind::RParen,
            '{' => MslTokKind::LBrace,
            '}' => MslTokKind::RBrace,
            '[' => MslTokKind::LBracket,
            ']' => MslTokKind::RBracket,
            ',' => MslTokKind::Comma,
            ';' => MslTokKind::Semi,
            ':' => MslTokKind::Colon,
            '.' => MslTokKind::Dot,
            '?' => MslTokKind::Question,
            '+' => MslTokKind::Plus,
            '-' => MslTokKind::Minus,
            '*' => MslTokKind::Star,
            '/' => MslTokKind::Slash,
            '%' => MslTokKind::Percent,
            '&' => MslTokKind::Amp,
            '|' => MslTokKind::Pipe,
            '^' => MslTokKind::Caret,
            '~' => MslTokKind::Tilde,
            '!' => MslTokKind::Bang,
            '=' => MslTokKind::Eq,
            '<' => MslTokKind::Lt,
            '>' => MslTokKind::Gt,
            other => {
                return Err(MslError::Lex(format!(
                    "unexpected character '{other}' at line {line}"
                )));
            }
        };
        out.push(MslToken { kind: single, line });
        i += 1;
    }

    Ok(out)
}
