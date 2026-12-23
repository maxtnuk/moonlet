//! The number after `bw=`.

use crate::ir::decimal::{digits, shown};
use crate::error::BandwidthError;
use std::fmt;
use std::str::FromStr;

/// What a link or a memory can carry in one second, in GB/s (10⁹ bytes): `900`, or `0.125` for Ethernet of 1 Gb/s.
///
/// It is above 0 and exact, a whole number of bytes per second, so no digit is lost or made up. Two that are equal have the same
/// text: without zeros at the end, and without a point if it is whole. There is no form with an exponent.
///
/// ```
/// use moonlet::topology::Bandwidth;
///
/// for (text, printed) in [("900", "900"), ("1.250", "1.25"), ("1.0", "1"), ("0.125", "0.125")] {
///     assert_eq!(text.parse::<Bandwidth>().unwrap().to_string(), printed);
/// }
/// assert_eq!("0.125".parse::<Bandwidth>().unwrap().bytes_per_s(), 125e6);
/// assert!("0".parse::<Bandwidth>().is_err() && "1e3".parse::<Bandwidth>().is_err());
/// ```
// the order of the fields makes the derived order that of the numbers
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bandwidth {
    /// GB/s.
    whole: u64,
    /// Bytes per second beyond that, below 10⁹.
    rest: u32,
}

/// The digits after the point that make one byte per second.
const PLACES: usize = 9;

impl Bandwidth {
    /// The bytes that pass in one second, for a formula that divides by them.
    pub fn bytes_per_s(self) -> f64 {
        (u128::from(self.whole) * 10u128.pow(PLACES as u32) + u128::from(self.rest)) as f64
    }
}

impl fmt::Display for Bandwidth {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.whole)?;
        match self.rest {
            0 => Ok(()),
            n => write!(f, ".{}", format!("{n:0PLACES$}").trim_end_matches('0')),
        }
    }
}

/// Digits, and a point and more digits if it is not whole.
impl FromStr for Bandwidth {
    type Err = BandwidthError;
    fn from_str(s: &str) -> Result<Bandwidth, BandwidthError> {
        let (whole, part) = s.split_once('.').map_or((s, None), |(w, p)| (w, Some(p)));
        if !digits(whole) || (whole.len() > 1 && whole.starts_with('0')) || !part.is_none_or(digits) {
            return Err(BandwidthError::Not { text: shown(s) });
        }
        let part = part.unwrap_or("").trim_end_matches('0');
        if part.len() > PLACES {
            return Err(BandwidthError::TooFine { text: shown(s) });
        }
        let whole = whole.parse().map_err(|_| BandwidthError::TooLarge { text: shown(s) })?;
        let rest = format!("{part:0<PLACES$}").parse().expect("9 digits are below 2³²");
        if (whole, rest) == (0, 0) { Err(BandwidthError::Zero) } else { Ok(Bandwidth { whole, rest }) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("1", "1"; "whole")]
    #[test_case("1.0", "1"; "zeros only after the point")]
    #[test_case("1.250", "1.25"; "zeros at the end")]
    #[test_case("10", "10"; "a zero at the end of a whole number")]
    #[test_case("1000", "1000"; "no exponent though it is shorter")]
    #[test_case("0.125", "0.125"; "below 1")]
    #[test_case("0.1", "0.1"; "not exact as f64")]
    #[test_case("1.05", "1.05"; "a zero after the point")]
    #[test_case("0.000000001", "0.000000001"; "one byte per second")]
    #[test_case("0.1000000000000", "0.1"; "many zeros")]
    #[test_case("9007199254740993", "9007199254740993"; "a whole number that f64 does not have")]
    #[test_case("18446744073709551615.999999999", "18446744073709551615.999999999"; "the largest")]
    fn printed(text: &str, want: &str) {
        let n: Bandwidth = text.parse().unwrap();
        assert_eq!(n.to_string(), want);
        assert_eq!(want.parse(), Ok(n));
    }

    #[test_case("0", "above 0"; "zero")]
    #[test_case("0.000", "above 0"; "zero with a point")]
    #[test_case("-1", "found '-1'"; "negative")]
    #[test_case("+1", "found '+1'"; "a sign")]
    #[test_case("", "found ''"; "nothing")]
    #[test_case(".5", "found '.5'"; "no digit before the point")]
    #[test_case("5.", "found '5.'"; "no digit after the point")]
    #[test_case("1.2.3", "found '1.2.3'"; "two points")]
    #[test_case("01.5", "found '01.5'"; "a zero before the number")]
    #[test_case("1e3", "found '1e3'"; "an exponent")]
    #[test_case("inf", "found 'inf'"; "infinity")]
    #[test_case("nan", "found 'nan'"; "not a number")]
    #[test_case("0.0000000001", "9 digits"; "less than a byte per second")]
    #[test_case("18446744073709551616", "too large"; "too large")]
    fn refused(text: &str, why: &str) {
        let e = text.parse::<Bandwidth>().unwrap_err().to_string();
        assert!(e.contains(why), "{e}");
    }

    #[test]
    fn they_are_ordered_as_numbers() {
        let all = ["0.05", "0.125", "0.5", "1", "1.05", "1.25", "9.9", "10", "900"].map(|t| t.parse::<Bandwidth>().unwrap());
        assert!(all.is_sorted_by(|a, b| a < b && a.bytes_per_s() < b.bytes_per_s()));
    }

    #[test]
    fn bytes_are_those_of_the_text() {
        for (text, bytes) in [("900", 900e9), ("1.1", 1.1e9), ("0.000000001", 1.0)] {
            assert_eq!(text.parse::<Bandwidth>().unwrap().bytes_per_s(), bytes, "{text}");
        }
    }
}
