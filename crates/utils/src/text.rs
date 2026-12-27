use std::fmt::Display;

/// ```
/// assert_eq!(moonlet_utils::text::join([4, 2, 8], " × "), "4 × 2 × 8");
/// ```
pub fn join(all: impl IntoIterator<Item = impl Display>, by: &str) -> String {
    all.into_iter().map(|x| x.to_string()).collect::<Vec<_>>().join(by)
}

/// Numbers below this are easier to read as they are.
pub const SMALL: u64 = 10 << 10;

/// A number of bytes, exact: in a larger unit only if that needs no fraction.
pub fn size(bytes: u64) -> String {
    let unit = [("GiB", 30), ("MiB", 20), ("KiB", 10)].into_iter().find(|(_, k)| bytes >= SMALL && bytes.is_multiple_of(1 << k));
    unit.map_or(bytes.to_string(), |(unit, k)| format!("{} {unit}", bytes >> k))
}

/// The columns that a terminal needs: two for a character of Chinese, Japanese or Korean, and none for an accent that joins the one before.
pub fn width(s: &str) -> usize {
    s.chars().map(columns).sum()
}

fn columns(c: char) -> usize {
    match c {
        '\u{300}'..='\u{36f}' | '\u{200b}'..='\u{200f}' | '\u{fe00}'..='\u{fe0f}' => 0,
        '\u{1100}'..='\u{115f}' | '\u{2e80}'..='\u{303e}' | '\u{3041}'..='\u{a4cf}' | '\u{ac00}'..='\u{d7a3}' | '\u{f900}'..='\u{faff}' => 2,
        '\u{fe30}'..='\u{fe6f}' | '\u{ff00}'..='\u{ff60}' | '\u{ffe0}'..='\u{ffe6}' | '\u{1f300}'..='\u{1faff}' | '\u{20000}'..='\u{3fffd}' => 2,
        _ => 1,
    }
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

/// A comma after each but the last.
pub fn listed(all: Vec<String>) -> Vec<String> {
    let n = all.len();
    all.into_iter().enumerate().map(|(k, x)| if k + 1 < n { x + "," } else { x }).collect()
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

    #[test_case("tok" => 3; "letters")]
    #[test_case("축" => 2; "a wide character")]
    #[test_case("e\u{301}" => 1; "an accent of its own")]
    fn columns_of(s: &str) -> usize {
        width(s)
    }

    #[test_case(3 => "a b c"; "all")]
    #[test_case(2 => "a b c"; "one more is written out")]
    #[test_case(1 => "a and 2 more"; "several more")]
    fn the_first(n: usize) -> String {
        some(["a", "b", "c"].map(String::from), n).join(" ")
    }

    #[test_case("a:", 6 => vec!["a: bb", "  ccc", "  dddddddd"]; "a word that is too wide has a line")]
    #[test_case("", 6 => vec!["bb ccc", "  dddddddd"]; "no space before the first word")]
    fn wrapping(first: &str, w: usize) -> Vec<String> {
        wrap(first, ["bb", "ccc", "dddddddd"].map(String::from), 2, w)
    }

    #[test_case(2048 => "2048"; "small")]
    #[test_case(10 << 10 => "10 KiB"; "large enough")]
    #[test_case((10 << 10) + 1 => "10241"; "never rounded")]
    #[test_case(1152 << 10 => "1152 KiB"; "not a whole MiB")]
    #[test_case(16 << 30 => "16 GiB"; "the largest unit")]
    fn bytes(n: u64) -> String {
        size(n)
    }

    #[test_case(&[] => ""; "none")]
    #[test_case(&[4] => "4"; "one")]
    #[test_case(&[0, 1, 4, 5, 6, 9] => "0 1 4-6 9"; "two are not a range")]
    fn numbers(all: &[usize]) -> String {
        ranges(all)
    }
}
