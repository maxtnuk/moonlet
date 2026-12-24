/// `1 entry`, `0 entries`, `5 entries`.
pub fn counted(n: usize, one: &str) -> String {
    match one.strip_suffix('y').filter(|s| !s.ends_with(['a', 'e', 'i', 'o', 'u'])) {
        _ if n == 1 => format!("1 {one}"),
        Some(stem) => format!("{n} {stem}ies"),
        None => format!("{n} {one}s"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(1, "mistake" => "1 mistake")]
    #[test_case(0, "mistake" => "0 mistakes")]
    #[test_case(1, "entry" => "1 entry")]
    #[test_case(5, "entry" => "5 entries")]
    #[test_case(2, "relay" => "2 relays"; "a vowel before the y")]
    fn words(n: usize, one: &str) -> String {
        counted(n, one)
    }
}
