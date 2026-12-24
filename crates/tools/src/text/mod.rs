//! Text for people: lists, numbers and lines that are not too wide. The names of values are in [`names`], and tables in [`table`].

mod names;
mod table;

use moonlet_utils::text::SMALL;

pub use moonlet_utils::text::{listed, size, some, width, wrap};
pub use names::{at, named, value};
pub use table::{Between, Column, Table};

/// `0-3 6 8 9`. The numbers are in order.
pub fn ranges(all: &[usize]) -> String {
    spans(all).into_iter().map(|(a, b)| match b - a {
        0 => a.to_string(),
        1 => format!("{a} {b}"),
        _ => format!("{a}-{b}"),
    }).collect::<Vec<_>>().join(" ")
}

/// The first and the last of numbers that follow one another.
pub fn spans(all: &[usize]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = vec![];
    for &x in all {
        match out.last_mut() {
            Some((_, last)) if *last + 1 == x => *last = x,
            _ => out.push((x, x)),
        }
    }
    out
}

/// The numbers of a column, all in KiB or none.
pub fn sizes(all: &[u64]) -> Vec<String> {
    let kib = all.iter().any(|b| *b >= SMALL) && all.iter().all(|b| b.is_multiple_of(1024));
    all.iter().map(|b| if kib && *b > 0 { format!("{} KiB", b >> 10) } else { b.to_string() }).collect()
}

/// Without its middle if it is longer than `w`: the ends of a name say most.
pub fn cut(s: &str, w: usize) -> String {
    let n = width(s);
    if n <= w {
        return s.to_string();
    }
    let kept = w.saturating_sub(1);
    let start = kept - kept / 3;
    s.chars().take(start).chain(['…']).chain(s.chars().skip(n - kept / 3)).collect()
}

/// `a, b and c`
pub fn and(all: impl IntoIterator<Item = String>) -> String {
    let mut all: Vec<String> = all.into_iter().collect();
    match all.pop() {
        Some(last) if !all.is_empty() => format!("{} and {last}", all.join(", ")),
        last => last.unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(&[] => ""; "none")]
    #[test_case(&[4] => "4"; "one")]
    #[test_case(&[0, 1, 4, 5, 6, 9] => "0 1 4-6 9"; "two are not a range")]
    fn numbers(all: &[usize]) -> String {
        ranges(all)
    }

    #[test_case(&[0, 2048, 32768] => vec!["0", "2 KiB", "32 KiB"]; "all are whole")]
    #[test_case(&[2048, 32769] => vec!["2048", "32769"]; "one is not")]
    #[test_case(&[0, 2048] => vec!["0", "2048"]; "all are small")]
    fn a_column(all: &[u64]) -> Vec<String> {
        sizes(all)
    }

    #[test_case(&[] => ""; "nothing to name")]
    #[test_case(&["a"] => "a"; "one name")]
    #[test_case(&["a", "b", "c"] => "a, b and c"; "three")]
    fn in_a_sentence(all: &[&str]) -> String {
        and(all.iter().map(|x| x.to_string()))
    }

    #[test_case("abcdef", 6 => "abcdef"; "fits")]
    #[test_case("abcdefghij", 7 => "abcd…ij"; "both ends stay")]
    fn cutting(s: &str, w: usize) -> String {
        cut(s, w)
    }
}
