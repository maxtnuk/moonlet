//! Which values are one value in several states, and so have one name on the page.
//!
//! ```text
//! all_reduce mlp.p → mlp.s,  all_gather mlp.s → mlp    all three are `mlp`
//! add a.left, a.right → a                              three values with three names
//! ```

use super::rounds::Around;
use moonlet::{Name, ValueName};
use std::collections::{HashMap, HashSet};

/// What `Data` knows of a value here.
pub struct Named<'a> {
    pub name: &'a ValueName,
    pub around: &'a Around,
    pub partial: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct State {
    /// What all states have in common in their names.
    pub short: String,
    /// Whether one of the states is a part of a sum.
    pub summed: bool,
}

/// `moves`: what a line reads and makes that changes only who has which cells, and not what is in them once all is added up.
///
/// An ending has no meaning (SPEC 1.1), so a name alone does not say that two values are the same: that is known from the line between them.
pub fn states(values: &[Named], moves: impl IntoIterator<Item = (usize, usize)>) -> Vec<Option<State>> {
    let mut group: Vec<usize> = (0..values.len()).collect();
    for (a, b) in moves {
        let (x, y) = (values[a].name, values[b].name);
        if (&x.base, &x.layer) == (&y.base, &y.layer) {
            let (from, to) = (first(&group, b), first(&group, a));
            group[from] = to;
        }
    }
    let group: Vec<usize> = (0..values.len()).map(|k| first(&group, k)).collect();
    let mut members: HashMap<usize, Vec<usize>> = HashMap::new();
    group.iter().enumerate().for_each(|(k, g)| members.entry(*g).or_default().push(k));
    let short = |all: &[usize]| ValueName { suffix: common(all.iter().map(|k| &values[*k].name.suffix[..])), ..values[all[0]].name.clone() };
    // what each group is called in the rounds in which it is
    let mut called: HashMap<(ValueName, &Around), HashSet<usize>> = HashMap::new();
    for (g, all) in &members {
        let short = short(all);
        all.iter().for_each(|k| { called.entry((short.clone(), values[*k].around)).or_default().insert(*g); });
    }
    values.iter().enumerate().for_each(|(k, v)| { called.entry((v.name.clone(), v.around)).or_default().insert(group[k]); });
    let mut out = vec![None; values.len()];
    for all in members.values().filter(|all| all.len() > 1) {
        let short = short(all);
        if all.iter().all(|k| called[&(short.clone(), values[*k].around)].len() == 1) {
            let state = State { short: short.to_string(), summed: all.iter().any(|k| values[*k].partial) };
            all.iter().for_each(|k| out[*k] = Some(state.clone()));
        }
    }
    out
}

/// The value that stands for the group of `k`.
fn first(group: &[usize], mut k: usize) -> usize {
    while group[k] != k {
        k = group[k];
    }
    k
}

/// The endings with which all of them begin.
fn common<'a>(mut all: impl Iterator<Item = &'a [Name]>) -> Vec<Name> {
    let first = all.next().unwrap_or_default();
    all.fold(first, |a, b| &a[..a.iter().zip(b).take_while(|(x, y)| x == y).count()]).to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("mlp.p mlp.s mlp", &[(0, 1), (1, 2)] => "mlp mlp mlp"; "three states")]
    #[test_case("x x.whole1", &[(0, 1)] => "x x"; "the first one has the name")]
    #[test_case("a.left a.right a", &[] => "- - -"; "nothing but the names is alike")]
    #[test_case("a.left a a.sum", &[(1, 2)] => "- a a"; "one of them goes into the others")]
    #[test_case("a.left.p a.left a.right.p a.right", &[(0, 1), (2, 3)] => "a.left a.left a.right a.right"; "no more is left out than needed")]
    #[test_case("a.p a.s a", &[(0, 1)] => "- - -"; "another value has the name")]
    #[test_case("a.p a.q a.r a.s", &[(0, 1), (2, 3)] => "- - - -"; "two would have the name")]
    #[test_case("x a", &[(0, 1)] => "- -"; "sent, and called something else")]
    #[test_case("h@0.p h@0 h@1.p h@1", &[(0, 1), (2, 3)] => "h@0 h@0 h@1 h@1"; "each layer")]
    fn names(all: &str, moves: &[(usize, usize)]) -> String {
        let (names, around): (Vec<ValueName>, Around) = (all.split(' ').map(|n| n.parse().unwrap()).collect(), vec![]);
        let values: Vec<Named> = names.iter().map(|name| Named { name, around: &around, partial: false }).collect();
        states(&values, moves.iter().copied()).into_iter().map(|s| s.map_or("-".to_string(), |s| s.short)).collect::<Vec<_>>().join(" ")
    }

    /// Two rounds make a `p.s` and a `p` each, and those of one round are no states of those of the other.
    #[test]
    fn rounds() {
        let names: Vec<ValueName> = ["p.s", "p", "p.s", "p"].iter().map(|n| n.parse().unwrap()).collect();
        let around: [Around; 2] = [vec![(5, 0)], vec![(5, 1)]];
        let values: Vec<Named> = names.iter().enumerate().map(|(k, name)| Named { name, around: &around[k / 2], partial: k == 0 }).collect();
        let is = states(&values, [(0, 1), (2, 3)]);
        assert_eq!(is.iter().map(|s| s.as_ref().map(|s| (&*s.short, s.summed))).collect::<Vec<_>>(), [Some(("p", true)), Some(("p", true)), Some(("p", false)), Some(("p", false))]);
    }

    /// `x` is copied in a round, and `x.a` of the same round is something else.
    #[test_case("x.b", None; "two groups would be x in that round")]
    #[test_case("y", Some("x"); "only one")]
    fn into_a_round(other: &str, is: Option<&str>) {
        let names: Vec<ValueName> = ["x", "x.s", "x.a", other].iter().map(|n| n.parse().unwrap()).collect();
        let around: [Around; 2] = [vec![], vec![(5, 0)]];
        let values: Vec<Named> = names.iter().enumerate().map(|(k, name)| Named { name, around: &around[k.min(1)], partial: false }).collect();
        assert_eq!(states(&values, [(0, 1), (2, 3)])[1].as_ref().map(|s| &*s.short), is);
    }
}
