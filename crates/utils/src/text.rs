//! Lists of things as one text.

use std::fmt::Display;

/// All of them, with `by` between two.
///
/// ```
/// assert_eq!(moonlet_utils::text::join([4, 2, 8], " × "), "4 × 2 × 8");
/// ```
pub fn join(all: impl IntoIterator<Item = impl Display>, by: &str) -> String {
    all.into_iter().map(|x| x.to_string()).collect::<Vec<_>>().join(by)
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
}
