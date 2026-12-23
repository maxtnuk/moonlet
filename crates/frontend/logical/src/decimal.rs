//! Numbers that need not be whole, such as that of `eps=1e-5`. `moonlet` has the same type, because the two crates do not know
//! each other; a test of `moonlet-compile` compares them.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::str::FromStr;
use thiserror::Error;

/// A finite number that is not negative. So every number equals itself, and it has one text: the shortest one that is read as the
/// same `f64`, with or without an exponent, and without if both are equally long.
///
/// ```
/// use moonlet_logical::Decimal;
///
/// for (text, printed) in [("1e-5", "1e-5"), ("0.00001", "1e-5"), ("1E-05", "1e-5"), ("0.010", "0.01"), ("0.5", "0.5"), ("0", "0")] {
///     assert_eq!(text.parse::<Decimal>().unwrap().to_string(), printed);
/// }
/// assert!("-1".parse::<Decimal>().is_err() && "nan".parse::<Decimal>().is_err() && "1e400".parse::<Decimal>().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Decimal(f64);

/// Why text is not a [`Decimal`]. `text` is shortened if it is long.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DecimalError {
    #[error("expected a number that is at least 0, such as 1e-5 or 0.5, found '{text}'")]
    Not { text: String },
    #[error("number too small: {text} would be read as 0")]
    TooSmall { text: String },
    #[error("number too large: {text}")]
    TooLarge { text: String },
}

impl Decimal {
    /// `None` if `n` is negative or not finite.
    pub fn new(n: f64) -> Option<Decimal> {
        // −0 becomes 0
        (n.is_finite() && n >= 0.0).then_some(Decimal(n.abs()))
    }

    /// For numbers that are written in this crate.
    pub(crate) const fn known(n: f64) -> Decimal {
        assert!(n.is_finite() && n >= 0.0);
        Decimal(n)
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
        let digits = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
        let (number, exponent) = s.split_once(['e', 'E']).map_or((s, None), |(n, e)| (n, Some(e)));
        let (whole, part) = number.split_once('.').map_or((number, None), |(w, p)| (w, Some(p)));
        let good = digits(whole) && part.is_none_or(digits) && exponent.is_none_or(|e| digits(e.strip_prefix(['+', '-']).unwrap_or(e)));
        let shown = || if s.chars().count() > 40 { s.chars().take(40).chain(['…']).collect() } else { s.to_string() };
        let n = s.parse::<f64>().ok().filter(|_| good).ok_or_else(|| DecimalError::Not { text: shown() })?;
        if n == 0.0 && number.bytes().any(|b| matches!(b, b'1'..=b'9')) {
            return Err(DecimalError::TooSmall { text: shown() });
        }
        Decimal::new(n).ok_or_else(|| DecimalError::TooLarge { text: shown() })
    }
}
