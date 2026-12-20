//! Shared term syntax for contracts, DAG emission and frontier summaries.
//! A zero width never denotes a bit-vector. Wider sorts zero-extend the input.
pub fn bits(value: u64, width: std::num::NonZeroU16) -> String {
    let w = usize::from(width.get());
    let masked = value & (u64::MAX >> 64usize.saturating_sub(w));
    if w.is_multiple_of(4) {
        format!("#x{masked:0n$x}", n = w / 4)
    } else {
        format!("#b{masked:0w$b}")
    }
}

pub fn bv(x: u32) -> String {
    bits(
        u64::from(x),
        std::num::NonZeroU16::new(32).unwrap_or(std::num::NonZeroU16::MIN),
    )
}
pub fn wide(x: u64) -> String {
    bits(
        x,
        std::num::NonZeroU16::new(64).unwrap_or(std::num::NonZeroU16::MIN),
    )
}

/// Absolute exclusive byte limit. Check both additions, including a
/// relative end that could wrap before the allocation base is added.
pub fn byte_range_fits(base: u64, offset: &str, span: u64, limit: &str) -> String {
    let base = wide(base);
    let relative = format!("(bvadd {offset} {})", wide(span));
    let end = format!("(bvadd {base} {relative})");
    and([
        format!("(bvult {base} {limit})"),
        format!("(bvuge {relative} {offset})"),
        format!("(bvuge {end} {base})"),
        format!("(bvule {end} {limit})"),
    ])
}

// SMT-LIB left associative connectives require two or more operands.
fn connective(op: &str, identity: &str, terms: impl IntoIterator<Item = String>) -> String {
    let mut out = vec![];
    for x in terms {
        if x == identity {
            continue;
        }
        if x == "false" || x == "true" {
            return x;
        }
        out.push(x);
    }
    match out.as_slice() {
        [] => identity.into(),
        [x] => x.clone(),
        _ => balanced(op, identity, &out),
    }
}
pub fn and(terms: impl IntoIterator<Item = String>) -> String {
    connective("and", "true", terms)
}
pub fn or(terms: impl IntoIterator<Item = String>) -> String {
    connective("or", "false", terms)
}

// Split at the midpoint to bound both the solver's and the emitter's stack.
fn balanced(op: &str, identity: &str, terms: &[String]) -> String {
    fn emit(out: &mut String, op: &str, terms: &[String]) {
        if let [only] = terms {
            out.push_str(only);
            return;
        }
        let (left, right) = terms.split_at(terms.len() / 2);
        out.push('(');
        out.push_str(op);
        out.push(' ');
        emit(out, op, left);
        out.push(' ');
        emit(out, op, right);
        out.push(')');
    }
    if terms.is_empty() {
        return identity.into();
    }
    let mut out = String::new();
    emit(&mut out, op, terms);
    out
}

pub fn balanced_and(terms: &[String]) -> String {
    balanced("and", "true", terms)
}

pub fn balanced_or(terms: &[String]) -> String {
    balanced("or", "false", terms)
}

/// SMT-LIB 2.6 and/or are left associative with at least two arguments.
/// Scan iteratively so a deeply nested term cannot recurse on the host.
/// Count strings, quoted identifiers and complete lists as one argument.
pub fn valid_connective_arity(text: &str) -> bool {
    check_arity(text, false)
}

/// Portable output uses only binary and/or, also for associative input clauses.
pub fn binary_connectives(text: &str) -> bool {
    check_arity(text, true)
}

fn check_arity(text: &str, binary: bool) -> bool {
    let mut stack: Vec<(bool, usize)> = Vec::new();
    let b = text.as_bytes();
    let mut i = 0;
    while let Some(&ch) = b.get(i) {
        i += 1;
        match ch {
            b';' => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'(' => {
                if let Some((_, n)) = stack.last_mut() {
                    *n += 1;
                }
                if stack.len() >= 4096 {
                    return false;
                }
                stack.push((false, 0));
            }
            b')' => {
                let Some((logical, n)) = stack.pop() else {
                    return false;
                };
                if logical && (n < 3 || (binary && n != 3)) {
                    return false;
                }
            }
            b'"' | b'|' => {
                let mut closed = false;
                while i < b.len() {
                    let c = b[i];
                    i += 1;
                    if c == ch {
                        if ch != b'"' || b.get(i) != Some(&ch) {
                            closed = true;
                            break;
                        }
                        i += 1;
                    }
                }
                if !closed {
                    return false;
                }
                if let Some((_, n)) = stack.last_mut() {
                    *n += 1;
                }
            }
            c if c.is_ascii_whitespace() => {}
            _ => {
                let start = i - 1;
                while i < b.len()
                    && !b[i].is_ascii_whitespace()
                    && !matches!(b[i], b'(' | b')' | b';' | b'"' | b'|')
                {
                    i += 1;
                }
                if let Some((logical, n)) = stack.last_mut() {
                    if *n == 0 {
                        *logical = matches!(&b[start..i], b"and" | b"or");
                    }
                    *n += 1;
                }
            }
        }
    }
    stack.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn associativity_and_input_boundaries() {
        assert_eq!(and([]), "true");
        assert!(!binary_connectives("(or a b c)"));
        assert!(binary_connectives(&and([
            "x".into(),
            "y".into(),
            "z".into()
        ])));
        assert_eq!(or(["false".into(), "p".into()]), "p");
        assert_eq!(and(["p".into(), "false".into()]), "false");
        for term in [
            "(or)",
            "(and (or a b))",
            ")",
            "(p",
            "(or a |b)",
            "(and a ; b\n)",
        ] {
            assert!(!valid_connective_arity(term), "{term}");
        }
        assert!(valid_connective_arity("(and |(or)| (or p q))"));
        for n in [4096, 4097] {
            assert_eq!(
                valid_connective_arity(&format!("{}p{}", "(not ".repeat(n), ")".repeat(n))),
                n == 4096
            );
        }
    }
    #[test]
    fn bounded_literals_round_trip() {
        let mut seed = 17_u64;
        for width in 1..=64u16 {
            for _ in 0..64 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let term = bits(seed, width.try_into().unwrap());
                let radix = if term.starts_with("#x") { 16 } else { 2 };
                assert_eq!(
                    u64::from_str_radix(&term[2..], radix).unwrap(),
                    seed & (u64::MAX >> (64 - width))
                );
            }
        }
    }
}
