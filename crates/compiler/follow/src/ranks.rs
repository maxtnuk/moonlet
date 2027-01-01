//! How many ranks are written in one line.

/// More ranks than this, each as far from the one before, are written as `0 1 2 … 63`.
const WRITTEN: usize = 8;

/// The ranks with `between` after each, such as `0 1` or `0 1 2 … 63`.
pub fn listed<'a>(ranks: impl IntoIterator<Item = &'a usize>, between: &str) -> String {
    let all = Vec::from_iter(ranks);
    let (mut rest, mut written) = (&all[..], vec![]);
    while let [first, ..] = rest {
        let step = |w: &[&usize]| w[1].checked_sub(*w[0]);
        let even = 1 + rest.windows(2).take_while(|w| step(w).is_some() && step(w) == step(rest)).count();
        if even > WRITTEN {
            written.extend(rest[..3].iter().map(|r| r.to_string()));
            written.extend(["…".to_string(), rest[even - 1].to_string()]);
            rest = &rest[even..];
        } else {
            written.push(first.to_string());
            rest = &rest[1..];
        }
    }
    written.join(between)
}

/// A group of ranks, such as `[0, 1]` or `[0, 1, 2, …, 63]`.
pub(crate) fn group<'a>(ranks: impl IntoIterator<Item = &'a usize>) -> String {
    format!("[{}]", listed(ranks, ", "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(0..0 => ""; "none")]
    #[test_case(0..8 => "0 1 2 3 4 5 6 7"; "few are all written")]
    #[test_case(0..64 => "0 1 2 … 63"; "many")]
    #[test_case((0..64).step_by(4) => "0 4 8 … 60"; "one of each node")]
    #[test_case((0..32).filter(|r| *r != 20) => "0 1 2 … 19 21 22 23 … 31"; "one is left out")]
    #[test_case((0..9).rev() => "8 7 6 5 4 3 2 1 0"; "in another order")]
    #[test_case([0, 1, 2, 3, 8, 9, 10, 11, 16, 17] => "0 1 2 3 8 9 10 11 16 17"; "no long run")]
    fn many_ranks(ranks: impl IntoIterator<Item = usize>) -> String {
        listed(&Vec::from_iter(ranks), " ")
    }

    #[test]
    fn a_group_of_many() {
        assert_eq!(group(&Vec::from_iter(0..64)), "[0, 1, 2, …, 63]");
    }
}
