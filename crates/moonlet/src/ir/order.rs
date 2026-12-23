//! In which order the values of a group are added: `order=[0 1 2 3]`.
//!
//! Numbers are places in the group. A list is added from left to right, and an inner list is one summand:
//! `[0 1 2 3]` is `((0 + 1) + 2) + 3`, and `[[0 1] [2 3]]` is `(0 + 1) + (2 + 3)`.

use std::fmt::{Display, Formatter, Result};

/// The value of `order=` in `all_reduce` and `switch_reduce`.
///
/// Two of them are equal exactly if they add the same summands in the same way. `a + b` is `b + a`, so what was read as `[1 0 [2 3]]`
/// is `[[0 1] [2 3]]`, and is printed like that.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ReduceOrder(Option<Vec<Addend>>);

/// One summand.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Addend {
    /// The value of a device, by its place in the group.
    Place(usize),
    /// A sum that is made before it is added.
    Sum(Vec<Addend>),
}

impl ReduceOrder {
    /// `any`: only that all devices of the group get the same bits.
    pub fn any() -> ReduceOrder {
        ReduceOrder(None)
    }

    /// `[0 1 … n-1]`.
    pub fn up(n: usize) -> ReduceOrder {
        ReduceOrder(Some((0..n).map(Addend::Place).collect()))
    }

    /// The list `all`. `None` if it or an inner one is empty.
    pub fn of(all: Vec<Addend>) -> Option<ReduceOrder> {
        Some(ReduceOrder(Some(match Addend::canonical(all)? {
            Addend::Sum(all) => all,
            one => vec![one],
        })))
    }

    /// The list. `None` for `any`.
    pub fn list(&self) -> Option<&[Addend]> {
        self.0.as_deref()
    }

    /// Whether it is `[0 1 … n-1]` for the number of its places.
    pub fn is_up(&self) -> bool {
        self.list().is_some_and(|all| all.iter().enumerate().all(|(k, a)| *a == Addend::Place(k)))
    }

    /// The places, in the order of the text. `None` for `any`.
    pub fn places(&self) -> Option<Vec<usize>> {
        let mut all = vec![];
        self.fold(&mut |k| all.push(k), &mut |(), ()| ())?;
        Some(all)
    }

    /// Adds in this order: `value` gives that of a place. `None` for `any`.
    pub fn fold<T>(&self, value: &mut impl FnMut(usize) -> T, add: &mut impl FnMut(T, T) -> T) -> Option<T> {
        sum(self.list()?, value, add)
    }
}

fn sum<T>(all: &[Addend], value: &mut impl FnMut(usize) -> T, add: &mut impl FnMut(T, T) -> T) -> Option<T> {
    let mut total = None;
    for a in all {
        let one = match a {
            Addend::Place(k) => value(*k),
            Addend::Sum(all) => sum(all, value, add)?,
        };
        total = Some(match total {
            Some(t) => add(t, one),
            None => one,
        });
    }
    total
}

impl Addend {
    /// The one way in which this sum is written.
    fn canonical(all: Vec<Addend>) -> Option<Addend> {
        let mut total: Option<Addend> = None;
        for a in all {
            let one = if let Addend::Sum(all) = a { Addend::canonical(all)? } else { a };
            total = Some(match total {
                Some(t) => t.joined(one),
                None => one,
            });
        }
        total
    }

    /// The sum of two summands. What has more brackets inside one another is first, else what has the smallest number. If both have as many, they
    /// are two inner lists, else the second one goes on with the list of the first.
    fn joined(self, o: Addend) -> Addend {
        let (deep_a, deep_b) = (self.depth(), o.depth());
        let (first, second) = if deep_a > deep_b || deep_a == deep_b && self.least() <= o.least() { (self, o) } else { (o, self) };
        match first {
            Addend::Sum(mut all) if deep_a != deep_b => {
                all.push(second);
                Addend::Sum(all)
            }
            first => Addend::Sum(vec![first, second]),
        }
    }

    /// How many brackets are inside one another. In the canonical form, no summand of a list has more than the first.
    fn depth(&self) -> usize {
        match self {
            Addend::Place(_) => 0,
            Addend::Sum(all) => 1 + all.first().map_or(0, Addend::depth),
        }
    }

    fn least(&self) -> usize {
        match self {
            Addend::Place(k) => *k,
            Addend::Sum(all) => all.iter().map(Addend::least).min().unwrap_or(0),
        }
    }
}

impl Display for ReduceOrder {
    fn fmt(&self, f: &mut Formatter) -> Result {
        match self.list() {
            Some(all) => write_list(f, all),
            None => f.write_str("any"),
        }
    }
}

fn write_list(f: &mut Formatter, all: &[Addend]) -> Result {
    f.write_str("[")?;
    for (k, a) in all.iter().enumerate() {
        f.write_str(if k > 0 { " " } else { "" })?;
        match a {
            Addend::Place(p) => write!(f, "{p}")?,
            Addend::Sum(all) => write_list(f, all)?,
        }
    }
    f.write_str("]")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Instr;
    use std::collections::HashMap;
    use test_case::test_case;

    fn read(order: &str) -> std::result::Result<ReduceOrder, String> {
        let line = format!("ar1: all_reduce y.p group=chip op=sum order={order} → y : {{t:8}} f64 ^");
        line.parse::<Instr>().map(|i| i.op.reduce_order().unwrap().clone()).map_err(|e| e.to_string())
    }

    #[test_case("[0 1 2 3]" => "[0 1 2 3]"; "from left to right")]
    #[test_case("[[0 1] [2 3]]" => "[[0 1] [2 3]]"; "in pairs")]
    #[test_case("any" => "any"; "not promised")]
    #[test_case("[0]" => "[0]"; "one device")]
    #[test_case("[1 0 2]" => "[0 1 2]"; "the first two are turned around")]
    #[test_case("[3 2 1 0]" => "[2 3 1 0]"; "only the first two")]
    #[test_case("[[0 1] 2 3]" => "[0 1 2 3]"; "brackets that say nothing")]
    #[test_case("[0 1 [2 3]]" => "[[0 1] [2 3]]"; "the pair in front without brackets")]
    #[test_case("[0 [1 2]]" => "[1 2 0]"; "a list before a number")]
    #[test_case("[[2 3] [0 1]]" => "[[0 1] [2 3]]"; "the list with the smallest number first")]
    #[test_case("[[0 1] [2 3] [4 5]]" => "[[0 1] [2 3] [4 5]]"; "three pairs")]
    #[test_case("[[[0 1] [2 3]] [4 5]]" => "[[0 1] [2 3] [4 5]]"; "three pairs, with brackets that say nothing")]
    #[test_case("[[0 1] [2 3] [[4 5] [6 7]]]" => "[[[0 1] [2 3]] [[4 5] [6 7]]]"; "pairs of pairs")]
    fn one_sum_has_one_text(written: &str) -> String {
        read(written).unwrap().to_string()
    }

    #[test_case("[]" => true; "nothing")]
    #[test_case("[[0] 1]" => true; "an inner list of one")]
    #[test_case("[[0 1]]" => true; "a list around the list")]
    #[test_case("[0  1]" => true; "two spaces")]
    #[test_case("[0,1]" => true; "a comma")]
    #[test_case("ring" => true; "a word that has no meaning")]
    #[test_case("[0 1" => true; "no end")]
    fn is_refused(written: &str) -> bool {
        read(written).is_err()
    }

    #[test]
    fn brackets_do_not_use_up_the_stack() {
        let deep = |n: usize| format!("{}0{}", "[1 ".repeat(n), "]".repeat(n));
        assert!(read(&deep(64)).is_ok());
        assert!(read(&deep(100_000)).unwrap_err().contains("more than 64 brackets inside one another"));
    }

    /// All sums of 5 values, in every way: two have the same text exactly if they are the same but for `a + b` and `b + a`.
    #[test]
    fn different_sums_have_different_texts() {
        // a sum as text in which the smaller side is first
        fn key(a: &Addend) -> String {
            match a {
                Addend::Place(k) => k.to_string(),
                Addend::Sum(all) => all.iter().map(key).reduce(|a, b| if a <= b { format!("({a}+{b})") } else { format!("({b}+{a})") }).unwrap(),
            }
        }
        // adds two of what there is, until one is left
        fn every(rest: &[Addend], done: &mut Vec<Addend>) {
            if let [one] = rest {
                return done.push(one.clone());
            }
            for i in 0..rest.len() {
                for j in (0..rest.len()).filter(|j| *j != i) {
                    let mut less: Vec<_> = rest.iter().enumerate().filter(|(k, _)| *k != i && *k != j).map(|(_, a)| a.clone()).collect();
                    less.push(Addend::Sum(vec![rest[i].clone(), rest[j].clone()]));
                    every(&less, done);
                }
            }
        }
        let (mut all, mut texts) = (vec![], HashMap::new());
        every(&(0..5).map(Addend::Place).collect::<Vec<_>>(), &mut all);
        for a in all {
            let Addend::Sum(list) = &a else { unreachable!() };
            let order = ReduceOrder::of(list.clone()).unwrap();
            assert_eq!(key(&Addend::Sum(order.list().unwrap().to_vec())), key(&a), "{order}");
            assert_eq!(read(&order.to_string()).unwrap(), order);
            assert_eq!(*texts.entry(key(&a)).or_insert_with(|| order.to_string()), order.to_string());
        }
        // 3 · 5 · 7 ways to add 5 values
        assert_eq!((texts.len(), texts.values().collect::<std::collections::HashSet<_>>().len()), (105, 105));
    }

    #[test_case("[0 1 2]" => (true, Some("((a+b)+c)".to_string())); "up")]
    #[test_case("[1 2 0]" => (false, Some("((b+c)+a)".to_string())); "another order")]
    #[test_case("[[0 1] [2 3]]" => (false, Some("((a+b)+(c+d))".to_string())); "in pairs")]
    #[test_case("any" => (false, None); "not promised")]
    fn adds(order: &str) -> (bool, Option<String>) {
        let o = read(order).unwrap();
        (o.is_up(), o.fold(&mut |k| ["a", "b", "c", "d"][k].to_string(), &mut |a, b| format!("({a}+{b})")))
    }
}
