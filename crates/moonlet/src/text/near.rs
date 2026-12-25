/// Differs in at most two places.
pub fn near<'a>(word: &str, all: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    nearest(word, all, 2)
}

/// Differs in at most `most` places.
pub(crate) fn nearest<'a>(word: &str, all: impl Iterator<Item = &'a str>, most: usize) -> Option<&'a str> {
    let n = word.chars().count();
    all.filter_map(|x| distance(word, x).map(|d| (d, x))).filter(|(d, _)| *d <= most && *d < n).min().map(|x| x.1)
}

fn distance(a: &str, b: &str) -> Option<usize> {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    if a.len().abs_diff(b.len()) > 2 {
        return None;
    }
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = i;
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = (diagonal + (x != y) as usize).min(above + 1).min(row[j] + 1);
            diagonal = above;
        }
    }
    row.pop()
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("matmull" => Some("matmul"); "one letter too many")]
    #[test_case("mla" => Some("mul"); "two others")]
    #[test_case("softmaxes" => Some("softmax"); "two too many")]
    #[test_case("gated" => None; "nothing like it")]
    #[test_case("xy" => None; "all letters are others")]
    fn names(word: &str) -> Option<&str> {
        near(word, ["matmul", "mul", "add", "softmax"].into_iter())
    }
}
