//! Numbers in the text of a program, and on a line of the system.
//!
//! `x / math.sqrt(3)` and `x * 3**-0.5` have numbers that differ in the last digit of an `f64`. Cells of `f32` cannot tell them apart, so two
//! numbers are the same if they are so in the type of the cells.



#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Compared {
    Same,
    /// Off by a few of the last digit. Two ways to write one formula can do that, so it is no mistake for sure.
    Near,
    Different,
}

impl Compared {
    /// Compares two numbers that meet cells of the type `elem`. PyTorch and the system compute with smaller types in more digits, and take the
    /// number as it is in `f32` at least.
    pub(crate) fn of(elem: &str, a: f64, b: f64) -> Compared {
        let short = matches!(elem, "f32" | "f16" | "bf16");
        let (x, y, digit) = if short { (f64::from(a as f32), f64::from(b as f32), f64::from(f32::EPSILON)) } else { (a, b, f64::EPSILON) };
        match (x - y).abs() {
            _ if x == y => Compared::Same,
            d if d.is_finite() && d <= 4.0 * digit * x.abs().max(y.abs()) => Compared::Near,
            _ => Compared::Different,
        }
    }
}

/// The number that a line of the system has under this name: 0.5 of `by=0.5`.
pub(crate) fn number_of(attrs: &[String], key: &str) -> Option<f64> {
    attrs.iter().find_map(|a| a.strip_prefix(key)?.strip_prefix('=')).and_then(|n| n.parse().ok())
}

/// The name that the system has for an element type of PyTorch.
pub(crate) fn elem(dtype: &str) -> &str {
    match dtype {
        "float64" => "f64",
        "float32" => "f32",
        "float16" => "f16",
        "bfloat16" => "bf16",
        "int64" => "i64",
        "int32" => "i32",
        other => other,
    }
}

/// Whether this type has whole numbers. A run can have them in another of these types than the system.
pub(crate) fn is_whole(elem: &str) -> bool {
    matches!(elem, "i64" | "i32")
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("f32", 1.0 / 3f64.sqrt(), 0.577_350_269_189_625_4 => Compared::Same; "the last digit of f64 in f32")]
    #[test_case("f64", 1.0 / 3f64.sqrt(), 0.577_350_269_189_625_4 => Compared::Near; "the last digit of f64 in f64")]
    #[test_case("f64", 1e-5, 9.999999747378752e-06 => Compared::Different; "a number of f32 in f64")]
    #[test_case("f32", 1e-5, 9.999999747378752e-06 => Compared::Same; "a number of f32 in f32")]
    #[test_case("bf16", 0.5, 0.501 => Compared::Different; "one that bf16 cannot tell apart")]
    #[test_case("f32", 0.0, 1e-12 => Compared::Different; "zero")]
    #[test_case("f32", f64::INFINITY, 1.0 => Compared::Different; "infinity")]
    #[test_case("f32", 0.5, -0.5 => Compared::Different; "the sign")]
    fn numbers(elem: &str, a: f64, b: f64) -> Compared {
        Compared::of(elem, a, b)
    }
}
