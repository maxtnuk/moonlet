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

/// What the system calls a type of PyTorch: `int64` is `i64`.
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

/// Whether this type has integers that are soon too large for it. No system has such a type, and a run can go through one.
pub(crate) fn is_small(elem: &str) -> bool {
    matches!(elem, "int16" | "int8" | "uint8")
}

pub(crate) fn is_integer(elem: &str) -> bool {
    is_whole(elem) || is_small(elem)
}

/// What a run has where an integer is `v` before it is put in this type. A small type goes round: 256 is 0 in `uint8`. In a large one such numbers are
/// not computed, and in others than integers nothing changes.
pub(crate) fn put(elem: &str, v: f64) -> Option<f64> {
    let (low, size) = match elem {
        "i64" | "i32" => return (v.abs() < 2f64.powi(31)).then_some(v),
        "int16" => (-32768.0, 65536.0),
        "int8" => (-128.0, 256.0),
        "uint8" => (0.0, 256.0),
        // `mask + mask` is no 2
        "bool" => return Some(f64::from(v != 0.0)),
        _ => return Some(v),
    };
    // from there on an f64 does not have the last digit of an integer
    (v.abs() < 2f64.powi(53)).then(|| (v - low).rem_euclid(size) + low)
}

/// The types that a line of the system can have if a run does the same in the type `elem`. Numbers of rows are `i64` in PyTorch and mostly `i32` in a
/// system, and are the same numbers. The other way round only where no result can be too large for `i32`.
pub(crate) fn kinds<'a>(op: &str, elem: &'a str) -> Vec<&'a str> {
    let grows = matches!(op, "add" | "sub" | "mul" | "matmul" | "sum" | "scale" | "offset" | "convert");
    match elem {
        "i64" => vec!["i64", "i32"],
        "i32" if !grows => vec!["i32", "i64"],
        _ => vec![elem],
    }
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

    /// The last number that a type has, and the one after it.
    #[test_case("uint8", 255.0, 256.0 => Some(0.0); "the largest of a byte")]
    #[test_case("uint8", 0.0, -1.0 => Some(255.0); "no negative ones")]
    #[test_case("int8", -128.0, -129.0 => Some(127.0); "a small one with a sign")]
    #[test_case("int16", 32767.0, 32768.0 => Some(-32768.0); "a short one")]
    #[test_case("i32", 2147483647.0, 2147483648.0 => None; "a usual one")]
    #[test_case("bool", 1.0, 2.0 => Some(1.0); "true and true")]
    #[test_case("f32", 0.5, 1e20 => Some(1e20); "no integers")]
    fn the_ends_of_a_type(elem: &str, last: f64, next: f64) -> Option<f64> {
        assert_eq!(put(elem, last), Some(last));
        put(elem, next)
    }

    #[test_case("clamp_min", "i64" => vec!["i64", "i32"]; "a longer type")]
    #[test_case("clamp_min", "i32" => vec!["i32", "i64"]; "a shorter type")]
    #[test_case("mul", "i32" => vec!["i32"]; "a product that can be too large")]
    #[test_case("clamp_min", "uint8" => vec!["uint8"]; "a small type")]
    #[test_case("clamp_min", "f32" => vec!["f32"]; "no integers")]
    fn types_of_the_system(op: &str, elem: &'static str) -> Vec<&'static str> {
        kinds(op, elem)
    }
}
