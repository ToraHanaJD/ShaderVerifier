use super::{DxilObservable, PassError, SmtDag, SmtSort};
use std::ops::Range;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Predicate {
    Zero,
    Finite,
}

/// A conjunction over 32-bit words in the per-invocation u0 record.
/// Keep ranges compressed until we look up actual writes in the shader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxilOutputAssertion {
    expression: String,
    ranges: Vec<Range<u32>>,
    predicate: Predicate,
}

impl FromStr for DxilOutputAssertion {
    type Err = PassError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let syntax = || {
            PassError::Config(
                "expected uav_word[N] or uav_words[N,A..B,...] followed by == 0 or is_finite"
                    .into(),
            )
        };
        let decimal = |text: &str| {
            let text = text.trim();
            if !text.bytes().all(|b| b.is_ascii_digit()) {
                return Err(syntax());
            }
            text.parse::<u32>().map_err(|_| syntax())
        };
        let expression = input.trim();
        let (selector, rest) = expression.split_once('[').ok_or_else(syntax)?;
        let (items, suffix) = rest.split_once(']').ok_or_else(syntax)?;
        let predicate = match suffix.trim() {
            "is_finite" => Predicate::Finite,
            s if s.strip_prefix("==").is_some_and(|rhs| rhs.trim() == "0") => Predicate::Zero,
            _ => return Err(syntax()),
        };
        match selector.trim_end() {
            "uav_word" if !items.contains([',', '.']) => {}
            "uav_words" => {}
            _ => return Err(syntax()),
        }
        let mut ranges = Vec::new();
        for item in items.split(',') {
            let range = if let Some((lo, hi)) = item.split_once("..") {
                decimal(lo)?..decimal(hi)?
            } else {
                let word = decimal(item)?;
                word..word.checked_add(1).ok_or_else(syntax)?
            };
            if range.is_empty() || range.end > u32::MAX / 4 + 1 {
                return Err(PassError::Config(
                    "UAV word range must be nonempty and fit a 32-bit byte address".into(),
                ));
            }
            ranges.push(range);
        }
        ranges.sort_unstable_by_key(|r| r.start);
        if ranges.windows(2).any(|pair| pair[0].end > pair[1].start) {
            return Err(PassError::Config("overlapping UAV word selections".into()));
        }
        Ok(Self {
            expression: expression.to_owned(),
            ranges,
            predicate,
        })
    }
}

impl DxilOutputAssertion {
    pub fn expression(&self) -> &str {
        &self.expression
    }

    pub(super) fn words(&self) -> impl Iterator<Item = u32> + '_ {
        self.ranges.iter().cloned().flatten()
    }

    pub(super) fn check_id(&self) -> &'static str {
        match self.predicate {
            Predicate::Zero => "pass4.dxil.output.zero",
            Predicate::Finite => "pass4.dxil.output.is_finite",
        }
    }

    pub(super) fn violation(&self, dag: &SmtDag, ob: &DxilObservable) -> Result<String, PassError> {
        let value = dag.name(ob.node);
        let live = dag.name(ob.after_discard);
        // SMT structural equality distinguishes +0 from -0. For raw bits,
        // an all-ones IEEE exponent covers both infinities and every NaN.
        let mismatch = match (self.predicate, ob.sort) {
            (Predicate::Zero, SmtSort::Bv(32)) => format!("(distinct {value} #x00000000)"),
            (Predicate::Zero, SmtSort::Fp(32)) => format!("(distinct {value} (_ +zero 8 24))"),
            (Predicate::Finite, SmtSort::Bv(32)) => format!("(= ((_ extract 30 23) {value}) #xff)"),
            (Predicate::Finite, SmtSort::Fp(32)) => {
                format!("(or (fp.isNaN {value}) (fp.isInfinite {value}))")
            }
            _ => {
                return Err(PassError::Config(format!(
                    "{} is not a 32-bit word",
                    ob.key
                )))
            }
        };
        Ok(format!("(or (not {live}) {mismatch})"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_list_and_disjoint_half_open_ranges() {
        for (input, words) in [
            ("uav_word[8] == 0", vec![8]),
            ("uav_words[0,1,2]==0", vec![0, 1, 2]),
            (
                "uav_words[8..11, 1, 3..5] is_finite",
                vec![1, 3, 4, 8, 9, 10],
            ),
            ("uav_words[1073741823..1073741824] == 0", vec![1073741823]),
        ] {
            let spec: DxilOutputAssertion = input.parse().unwrap();
            assert_eq!(spec.words().collect::<Vec<_>>(), words);
        }
    }

    #[test]
    fn rejects_malformed_empty_overlapping_and_unaddressable_words() {
        for input in [
            "",
            "uav_words[] == 0",
            "uav_word[1,2] == 0",
            "uav_word[1..2] == 0",
            "uav_words[0,] == 0",
            "uav_words[0,,1] == 0",
            "uav_words[0,0] == 0",
            "uav_words[2..2] == 0",
            "uav_words[3..2] == 0",
            "uav_words[..4] == 0",
            "uav_words[1..=3] == 0",
            "uav_words[1..4,3..5] == 0",
            "uav_words[1..] == 0",
            "uav_word[1073741824] == 0",
            "uav_word[4294967295] == 0",
            "uav_words[0..4294967296] == 0",
            "uav_word[+2] == 0",
            "uav_word[-1] == 0",
            "uav_word[2] == -0",
            "uav_word[2] == 1",
            "uav_word[2] is_finite()",
            "uav_words[0] == 0 extra",
            "uav_words[0] == 0 == 0",
            "x[0] == 0",
        ] {
            assert!(input.parse::<DxilOutputAssertion>().is_err(), "{input}");
        }
    }
}
