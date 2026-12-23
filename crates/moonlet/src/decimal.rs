//! Numbers that need not be whole, such as that of `eps=1e-5`.

use crate::error::DecimalError;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::str::FromStr;

/// A finite number that is not negative. So every number equals itself, and it has one text: the shortest one that is read as the
/// same `f64`, with or without an exponent, and without if both are equally long.
///
/// ```
/// use moonlet::Decimal;
///
/// for (text, printed) in [("1e-5", "1e-5"), ("0.00001", "1e-5"), ("1E-05", "1e-5"), ("0.010", "0.01"), ("0.5", "0.5"), ("0", "0")] {
///     assert_eq!(text.parse::<Decimal>().unwrap().to_string(), printed);
/// }
/// assert!("-1".parse::<Decimal>().is_err() && "nan".parse::<Decimal>().is_err() && "1e400".parse::<Decimal>().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Decimal(f64);

impl Decimal {
    /// `None` if `n` is negative or not finite.
    pub const fn new(n: f64) -> Option<Decimal> {
        // −0 becomes 0
        if n.is_finite() && n >= 0.0 { Some(Decimal(n.abs())) } else { None }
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

/// Digits, `.` and more digits, and an exponent. The last two can be left out.
impl FromStr for Decimal {
    type Err = DecimalError;
    fn from_str(s: &str) -> Result<Decimal, DecimalError> {
        let (number, exponent) = s.split_once(['e', 'E']).map_or((s, None), |(n, e)| (n, Some(e)));
        let (whole, part) = number.split_once('.').map_or((number, None), |(w, p)| (w, Some(p)));
        let good = digits(whole) && part.is_none_or(digits) && exponent.is_none_or(|e| digits(e.strip_prefix(['+', '-']).unwrap_or(e)));
        let n = s.parse::<f64>().ok().filter(|_| good).ok_or_else(|| DecimalError::Not { text: shown(s) })?;
        if n == 0.0 && number.bytes().any(|b| matches!(b, b'1'..=b'9')) {
            return Err(DecimalError::TooSmall { text: shown(s) });
        }
        Decimal::new(n).ok_or_else(|| DecimalError::TooLarge { text: shown(s) })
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

    #[test_case("", "at least 0"; "nothing")]
    #[test_case("+1", "at least 0"; "a sign")]
    #[test_case("-0", "at least 0"; "minus zero")]
    #[test_case(".5", "at least 0"; "no digit before the point")]
    #[test_case("5.", "at least 0"; "no digit after the point")]
    #[test_case("1e", "at least 0"; "no digit in the exponent")]
    #[test_case("infinity", "at least 0"; "a word that f64 can read")]
    #[test_case("1e400", "too large"; "too large")]
    #[test_case("1e-400", "too small"; "too small")]
    fn refused(text: &str, why: &str) {
        let e = text.parse::<Decimal>().unwrap_err().to_string();
        assert!(e.contains(why), "{e}");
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
