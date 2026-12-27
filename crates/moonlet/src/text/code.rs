use std::fmt::Display;

/// What stands in a file or in a program, inside of a sentence: `` `tok` ``. A text that has such marks already stays as it is, and an empty one is `nothing`.
pub fn code(written: impl Display) -> String {
    let s = written.to_string();
    if s.is_empty() { "nothing".to_string() } else if s.contains('`') { s } else { format!("`{s}`") }
}

/// `` `tok`, `hidden` ``
pub fn codes(all: impl IntoIterator<Item = impl Display>) -> String {
    all.into_iter().map(code).collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("tok" => "`tok`"; "a name")]
    #[test_case("write `sum(x, over=tok)`" => "write `sum(x, over=tok)`"; "marks already")]
    #[test_case("" => "nothing"; "no text")]
    fn once(s: &str) -> String {
        code(s)
    }

    #[test]
    fn each_of_several() {
        assert_eq!(codes(["tok", "hidden"]), "`tok`, `hidden`");
        assert_eq!(codes([""; 0]), "");
    }
}
