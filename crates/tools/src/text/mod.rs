//! Text for people: lists, numbers and lines that are not too wide. The names of values are in [`names`], and tables in [`table`].

mod names;
mod table;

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

/// Numbers below this are easier to read as they are.
const SMALL: u64 = 10 << 10;

/// Exact: in a larger unit only if that needs no fraction.
pub fn size(bytes: u64) -> String {
    let unit = [("GiB", 30), ("MiB", 20), ("KiB", 10)].into_iter().find(|(_, k)| bytes >= SMALL && bytes.is_multiple_of(1 << k));
    unit.map_or(bytes.to_string(), |(unit, k)| format!("{} {unit}", bytes >> k))
}

/// The numbers of a column, all in KiB or none.
pub fn sizes(all: &[u64]) -> Vec<String> {
    let kib = all.iter().any(|b| *b >= SMALL) && all.iter().all(|b| b.is_multiple_of(1024));
    all.iter().map(|b| if kib && *b > 0 { format!("{} KiB", b >> 10) } else { b.to_string() }).collect()
}

pub fn width(s: &str) -> usize {
    s.chars().count()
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

/// Lines that are at most `w` wide, if no word is wider. `first` starts the first one, and the others are indented by `indent`.
pub fn wrap(first: &str, words: impl IntoIterator<Item = String>, indent: usize, w: usize) -> Vec<String> {
    let (mut lines, mut line, mut empty) = (vec![], first.to_string(), first.is_empty());
    for word in words {
        if !empty && width(&line) + 1 + width(&word) > w {
            lines.push(std::mem::replace(&mut line, " ".repeat(indent)));
        } else if !empty {
            line.push(' ');
        }
        line += &word;
        empty = false;
    }
    lines.push(line);
    lines
}

/// The words of a list: a comma after each but the last.
pub fn listed(all: Vec<String>) -> Vec<String> {
    let n = all.len();
    all.into_iter().enumerate().map(|(k, x)| if k + 1 < n { x + "," } else { x }).collect()
}

/// `a, b and c`
pub fn and(all: impl IntoIterator<Item = String>) -> String {
    let mut all: Vec<String> = all.into_iter().collect();
    match all.pop() {
        Some(last) if !all.is_empty() => format!("{} and {last}", all.join(", ")),
        last => last.unwrap_or_default(),
    }
}

/// The first `n`, and how many more there are.
pub fn some(all: impl IntoIterator<Item = String>, n: usize) -> Vec<String> {
    let mut all: Vec<String> = all.into_iter().collect();
    // "and 1 more" is not shorter than the one
    if all.len() > n + 1 {
        let more = all.split_off(n).len();
        all.push(format!("and {more} more"));
    }
    all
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

    #[test_case(2048 => "2048"; "small")]
    #[test_case(10 << 10 => "10 KiB"; "large enough")]
    #[test_case((10 << 10) + 1 => "10241"; "never rounded")]
    #[test_case(1152 << 10 => "1152 KiB"; "not a whole MiB")]
    #[test_case(16 << 30 => "16 GiB"; "the largest unit")]
    fn bytes(n: u64) -> String {
        size(n)
    }

    #[test_case(&[0, 2048, 32768] => vec!["0", "2 KiB", "32 KiB"]; "all are whole")]
    #[test_case(&[2048, 32769] => vec!["2048", "32769"]; "one is not")]
    #[test_case(&[0, 2048] => vec!["0", "2048"]; "all are small")]
    fn a_column(all: &[u64]) -> Vec<String> {
        sizes(all)
    }

    #[test_case(3 => "a b c"; "all")]
    #[test_case(2 => "a b c"; "one more is written out")]
    #[test_case(1 => "a and 2 more"; "several more")]
    fn the_first(n: usize) -> String {
        some(["a", "b", "c"].map(String::from), n).join(" ")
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

    #[test_case("a:", 6 => vec!["a: bb", "  ccc", "  dddddddd"]; "a word that is too wide has a line")]
    #[test_case("", 6 => vec!["bb ccc", "  dddddddd"]; "no space before the first word")]
    fn wrapping(first: &str, w: usize) -> Vec<String> {
        wrap(first, ["bb", "ccc", "dddddddd"].map(String::from), 2, w)
    }
}
