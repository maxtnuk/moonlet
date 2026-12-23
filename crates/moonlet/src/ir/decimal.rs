//! Numbers that need not be whole, such as that of `eps=1e-5`.

use crate::error::DecimalError;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::str::FromStr;

/// A number, or `inf` and `-inf`. NaN is none, so every number equals itself. It has one text: the shortest one that is read as the same
/// `f64`, with or without an exponent, and without if both are equally long.
///
/// ```
/// use moonlet::Decimal;
///
/// for (text, printed) in [("1e-5", "1e-5"), ("0.00001", "1e-5"), ("1E-05", "1e-5"), ("0.010", "0.01"), ("0.5", "0.5"), ("-0.50", "-0.5"), ("-0", "0"), ("-inf", "-inf")] {
///     assert_eq!(text.parse::<Decimal>().unwrap().to_string(), printed);
/// }
/// assert!("+1".parse::<Decimal>().is_err() && "nan".parse::<Decimal>().is_err() && "1e400".parse::<Decimal>().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Decimal(f64);

impl Decimal {
    /// `None` for NaN.
    pub const fn new(n: f64) -> Option<Decimal> {
        // −0 becomes 0
        if !n.is_nan() { Some(Decimal(if n == 0.0 { 0.0 } else { n })) } else { None }
    }

    /// Whether an attribute with this name can be this number: `eps` is finite and at least 0.
    pub fn fits(self, key: &str) -> bool {
        key != "eps" || self.0 >= 0.0 && self.0.is_finite()
    }

    /// Reads the number of an attribute. `eps` is finite and at least 0, and is written without a sign.
    pub fn read(key: &str, text: &str) -> Result<Decimal, DecimalError> {
        if key != "eps" {
            return text.parse();
        }
        let least = |e| if let DecimalError::Not { text } = e { DecimalError::Negative { text } } else { e };
        if text.starts_with('-') || text == "inf" { Err(least(DecimalError::Not { text: shown(text) })) } else { text.parse().map_err(least) }
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

impl Eq for Decimal {}

impl Hash for Decimal {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.0.to_bits().hash(h);
    }
}

impl fmt::Display for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let (plain, exponent) = (format!("{}", self.0), format!("{:e}", self.0));
        f.write_str(if exponent.len() < plain.len() { &exponent } else { &plain })
    }
}

/// A `-`, digits, `.` and more digits, and an exponent. Only the digits have to be there. Or `inf` or `-inf`.
impl FromStr for Decimal {
    type Err = DecimalError;
    fn from_str(s: &str) -> Result<Decimal, DecimalError> {
        match s {
            "inf" => return Ok(Decimal(f64::INFINITY)),
            "-inf" => return Ok(Decimal(f64::NEG_INFINITY)),
            _ => {}
        }
        let (number, exponent) = s.split_once(['e', 'E']).map_or((s, None), |(n, e)| (n, Some(e)));
        let (whole, part) = number.split_once('.').map_or((number, None), |(w, p)| (w, Some(p)));
        let good = digits(whole.strip_prefix('-').unwrap_or(whole)) && part.is_none_or(digits) && exponent.is_none_or(|e| digits(e.strip_prefix(['+', '-']).unwrap_or(e)));
        let n = s.parse::<f64>().ok().filter(|_| good).ok_or_else(|| DecimalError::Not { text: shown(s) })?;
        if n == 0.0 && number.bytes().any(|b| matches!(b, b'1'..=b'9')) {
            return Err(DecimalError::TooSmall { text: shown(s) });
        }
        // a finite number that is too large is a mistake, and not infinity
        Decimal::new(n).filter(|_| n.is_finite()).ok_or_else(|| DecimalError::TooLarge { text: shown(s) })
    }
}

/// One or more of `0` to `9`.
pub(crate) fn digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// The text for an error, shortened if it is long.
pub(crate) fn shown(s: &str) -> String {
    if s.chars().count() > 40 { s.chars().take(40).chain(['…']).collect() } else { s.to_string() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("", "expected a number"; "nothing")]
    #[test_case("+1", "expected a number"; "a plus")]
    #[test_case("--1", "expected a number"; "two signs")]
    #[test_case("-", "expected a number"; "only a sign")]
    #[test_case(".5", "expected a number"; "no digit before the point")]
    #[test_case("5.", "expected a number"; "no digit after the point")]
    #[test_case("1e", "expected a number"; "no digit in the exponent")]
    #[test_case("infinity", "expected a number"; "a word that f64 can read")]
    #[test_case("+inf", "expected a number"; "infinity with a plus")]
    #[test_case("Inf", "expected a number"; "infinity in capitals")]
    #[test_case("nan", "expected a number"; "no number at all")]
    #[test_case("-1e400", "too large"; "too far below 0")]
    #[test_case("1e400", "too large"; "too large")]
    #[test_case("1e-400", "too small"; "too small")]
    fn refused(text: &str, why: &str) {
        let e = text.parse::<Decimal>().unwrap_err().to_string();
        assert!(e.contains(why), "{e}");
    }

    #[test_case("eps", "-1" => true; "a negative eps")]
    #[test_case("eps", "-0" => true; "a sign before zero")]
    #[test_case("eps", "x" => true; "no number")]
    #[test_case("eps", "0" => false; "zero")]
    #[test_case("eps", "inf" => true; "an infinite eps")]
    #[test_case("eps", "-inf" => true; "one below 0")]
    #[test_case("by", "-inf" => false; "another attribute that is infinite")]
    #[test_case("by", "-1" => false; "another attribute")]
    fn at_least_0(key: &str, text: &str) -> bool {
        Decimal::read(key, text).is_err_and(|e| e.to_string().contains("at least 0"))
    }

    /// Also if the instruction is not read from a text.
    #[test_case("rmsnorm x[h] over=h eps=1", 1 => false; "eps")]
    #[test_case("scale x[h] by=1", 0 => true; "by")]
    fn below_0_in_an_instruction(line: &str, at: usize) -> bool {
        with(line, at, -1.0)
    }

    #[test_case("rmsnorm x[h] over=h eps=1", 1 => false; "eps")]
    #[test_case("scale x[h] by=1", 0 => false; "a factor, which is linear")]
    #[test_case("offset x[h] by=1", 0 => true; "a number that is added")]
    #[test_case("clamp_min x[h] by=1", 0 => true; "a bound")]
    fn infinite_in_an_instruction(line: &str, at: usize) -> bool {
        with(line, at, f64::INFINITY)
    }

    /// Whether the attribute with the number `at` can be `n`.
    fn with(line: &str, at: usize, n: f64) -> bool {
        let op: crate::Op = line.parse().unwrap();
        let mut attrs = op.attrs().to_vec();
        attrs[at] = crate::Attr::Decimal(Decimal::new(n).unwrap());
        crate::Op::of(op.def().clone(), op.operands().to_vec(), attrs).is_ok()
    }

    #[test]
    fn a_long_text_is_shortened_in_an_error() {
        let shown = |n: usize| match "x".repeat(n).parse::<Decimal>() {
            Err(DecimalError::Not { text }) => text,
            other => panic!("{other:?}"),
        };
        assert_eq!((shown(40), shown(41)), ("x".repeat(40), "x".repeat(40) + "…"));
    }

    #[test]
    fn what_is_written_is_read_as_the_same_number() {
        for k in 0..3000u64 {
            let text = format!("{}{}e-{}", if k % 2 == 0 { "0." } else { "" }, k * 366_503_875_925 % (1 << 40), k % 330);
            // some are too small to be a number
            let Ok(n) = text.parse::<Decimal>() else { continue };
            assert_eq!(n.to_string().parse(), Ok(n), "{text}");
        }
    }
}
