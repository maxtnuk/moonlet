//! Lists of things as one text, and sizes.

use std::fmt::Display;

/// All of them, with `by` between two.
///
/// ```
/// assert_eq!(moonlet_utils::text::join([4, 2, 8], " × "), "4 × 2 × 8");
/// ```
pub fn join(all: impl IntoIterator<Item = impl Display>, by: &str) -> String {
    all.into_iter().map(|x| x.to_string()).collect::<Vec<_>>().join(by)
}

/// Numbers below this are easier to read as they are.
pub const SMALL: u64 = 10 << 10;

/// Exact: in a larger unit only if that needs no fraction.
pub fn size(bytes: u64) -> String {
    let unit = [("GiB", 30), ("MiB", 20), ("KiB", 10)].into_iter().find(|(_, k)| bytes >= SMALL && bytes.is_multiple_of(1 << k));
    unit.map_or(bytes.to_string(), |(unit, k)| format!("{} {unit}", bytes >> k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(&[], ""; "nothing")]
    #[test_case(&["a"], "a"; "one has nothing around it")]
    #[test_case(&["a", "", "b"], "a, , b"; "an empty one keeps its place")]
    fn joined(all: &[&str], want: &str) {
        assert_eq!(join(all, ", "), want);
    }

    #[test_case(2048 => "2048"; "small")]
    #[test_case(10 << 10 => "10 KiB"; "large enough")]
    #[test_case((10 << 10) + 1 => "10241"; "never rounded")]
    #[test_case(1152 << 10 => "1152 KiB"; "not a whole MiB")]
    #[test_case(16 << 30 => "16 GiB"; "the largest unit")]
    fn bytes(n: u64) -> String {
        size(n)
    }
}
