//! `unflatten` takes an axis apart into several, `flatten` puts several together into one, and `rename` is one into one. The cells
//! stay in their order: the first of the several axes counts most, so of `hidden→head:4,hd:2` cell i of `hidden` is cell i / 2 of
//! `head` and i % 2 of `hd`. [`Regroup`] is what they have in common.
//!
//! They work without communication as long as every device keeps **one run** of the cells of the single axis. That depends on how many
//! devices there are, so [`Expected::Regrouped`] leaves it to those who know the topology: [`runs`] and [`State::regrouped`].

use super::{Attr, Fate, Op};
use crate::types::{Axis, Digit, Name, Size, Type};
use crate::dtype::Elem;
use crate::rule::Rule;
use crate::verify::{Expected, State, Stored, Transfer};

/// Why devices would not have one run of cells each.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum NoRun {
    /// `hidden→head:4,hd:2` over 3 or 8 devices.
    #[error("the {count} parts of {digit} cannot share {cells} cells of {axis} equally, so a piece would end inside of one")]
    Inside { digit: Digit, count: usize, axis: Name, cells: usize },
    /// `head,hd→hidden` where only `hd` is split.
    #[error("{inner} is split, but {outer} counts more and is not split into single cells, so a device would have several separate runs of cells")]
    Apart { outer: Name, inner: Name },
}

impl NoRun {
    /// What to change in a placement.
    pub fn help(&self) -> String {
        match self {
            NoRun::Inside { count, axis, cells, .. } if count % cells == 0 => {
                format!("one level cannot cut two axes: use two levels, with {cells} parts for {axis} and {} for the next axis, or at most {cells} parts", count / cells)
            }
            NoRun::Inside { axis, cells, .. } => format!("use a number of parts that divides the {cells} cells of {axis}, or divide another axis"),
            NoRun::Apart { outer, inner } => format!("divide {outer} instead of {inner}"),
        }
    }
}

/// Whether a device has one run of the cells that `axes` have together, the first of them counting most: every axis before the
/// last one that is split must be split into single cells. What has no known size or count is not looked at.
pub fn runs(axes: &[Axis], count: &dyn Fn(&Digit) -> Option<usize>) -> Result<(), NoRun> {
    let mut several: Option<&Axis> = None;
    for a in axes {
        let parts = a.split.iter().try_fold(1usize, |n, d| n.checked_mul(count(d)?));
        let (Some(parts), Some(n)) = (parts, a.size.cells()) else { return Ok(()) };
        if let (Some(outer), true) = (several, parts > 1) {
            return Err(NoRun::Apart { outer: outer.name.clone(), inner: a.name.clone() });
        }
        if parts < n {
            several = several.or(Some(a));
        }
    }
    Ok(())
}

impl State {
    /// The state for [`Expected::Regrouped`] on a topology where digits have these counts. The digits go to the first axis of `made`
    /// until it is split into single cells, and then to the next one.
    pub fn regrouped(mut self, read: &[Axis], made: &[Name], count: &dyn Fn(&Digit) -> Option<usize>) -> Result<State, NoRun> {
        runs(read, count)?;
        let of: Vec<usize> = made.iter().filter_map(|n| self.axes.iter().position(|a| a.name == *n)).collect();
        let digits: Vec<Digit> = of.iter().flat_map(|k| std::mem::take(&mut self.axes[*k].split)).collect();
        let mut left = of.into_iter().peekable();
        let mut parts = 1;
        for digit in digits {
            let c = count(&digit).unwrap_or(1);
            while let Some(k) = left.peek().copied() {
                let n = self.axes[k].size.cells().unwrap_or(0) / parts;
                if n.is_multiple_of(c) {
                    parts *= c;
                    self.axes[k].split.push(digit);
                    break;
                }
                left.next_if(|_| n == 1);
                if n != 1 || left.peek().is_none() {
                    return Err(NoRun::Inside { digit, count: c, axis: self.axes[k].name.clone(), cells: n });
                }
                parts = 1;
            }
        }
        Ok(self)
    }
}

/// The product, unless a size is not known or it is too large.
fn product(all: impl IntoIterator<Item = Option<usize>>) -> Option<usize> {
    all.into_iter().try_fold(1usize, |n, k| n.checked_mul(k?))
}

/// The one of several axes that padding at the end of the single axis belongs to: the first that has more than one cell.
fn carrier(sizes: &[Option<usize>]) -> usize {
    sizes.iter().position(|n| *n != Some(1)).unwrap_or(0)
}

fn twice(names: &[&Name]) -> bool {
    names.iter().enumerate().any(|(i, n)| names[..i].contains(n))
}

/// What `rename`, `unflatten` and `flatten` say: the cells of the axes `from` become those of `to`, in the same order. All that is
/// known of these instructions follows from it: the type of the result, and what becomes of an axis.
///
/// | Line | `from` | `to` |
/// |---|---|---|
/// | `rename x[tok] tok→t` | `tok` | `t` |
/// | `unflatten x[hidden] hidden→head:4,hd:2` | `hidden` | `head:4`, `hd:2` |
/// | `flatten x[head, hd] head,hd→hidden` | `head`, `hd` | `hidden` |
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Regroup<'a> {
    pub from: Vec<&'a Name>,
    /// With the actual sizes. If there is none, it is all that `from` has.
    pub to: Vec<(&'a Name, Option<usize>)>,
}

impl Attr {
    /// What is regrouped, if this says so. A condition of `rename` is not part of it.
    pub fn regroup(&self) -> Option<Regroup<'_>> {
        Some(match self {
            Attr::Renaming { from, to, .. } => Regroup { from: vec![from], to: vec![(to, None)] },
            Attr::Unflatten { from, to } => Regroup { from: vec![from], to: to.iter().map(|(n, k)| (n, Some(*k))).collect() },
            Attr::Flatten { from, to } => Regroup { from: from.iter().collect(), to: vec![(to, None)] },
            _ => return None,
        })
    }
}

impl Regroup<'_> {
    /// The new axis that has the padding of the old ones.
    fn carrier(&self) -> usize {
        carrier(&self.to.iter().map(|t| t.1).collect::<Vec<_>>())
    }

    /// Only the padding of an axis is followed, and all of it goes to one of the new axes.
    pub(super) fn fate(&self, axis: &Name) -> Fate {
        Fate::Stays(if self.from.contains(&axis) { self.to[self.carrier()].0 } else { axis }.clone())
    }
}

pub(super) fn transfer(c: &Op, made: &[&Type], rule: Rule, t: &mut Transfer) -> Option<Expected> {
    let attr = &c.attrs[0];
    if matches!(attr, Attr::Renaming { range: Some(_), .. }) {
        return Some(Expected::Outside("the range condition of rename"));
    }
    let Regroup { from, to } = attr.regroup()?;
    let mut s = t.whole(&c.operands[0], made[0])?;
    let read: Vec<Axis> = from.iter().filter_map(|n| s.axis(n).cloned()).collect();
    let names: Vec<&Name> = to.iter().map(|t| t.0).collect();
    let there = read.len() == from.len() && !twice(&from) && !twice(&names) && names.iter().all(|n| s.axis(n).is_none());
    let (enough, want) = match attr {
        Attr::Unflatten { from, .. } => (to.len() > 1, format!("{from} must be in the input, and be taken apart into at least two axes that are not")),
        Attr::Flatten { to, .. } => (from.len() > 1, format!("at least two axes of the input are put together, each once, and {to} must not be in it")),
        _ => (true, format!("{} must be in the input and {} must not", from[0], names[0])),
    };
    if !there || !enough {
        t.bad(rule, format!("{want}: {s}"));
        return None;
    }
    let one_to_one = from.len() == 1 && to.len() == 1;
    let new = if one_to_one { vec![Axis { name: names[0].clone(), ..read[0].clone() }] } else { regrouped(c, &s, &read, &to, rule, t)? };
    let at = s.axes.iter().position(|a| a.name == *from[0])?;
    s.axes.splice(at..=at, new);
    s.axes.retain(|a| !from.contains(&&a.name));
    if one_to_one {
        return Some(Expected::Exact(s));
    }
    // a single axis is one run of cells anyway
    let made = if to.len() > 1 { names.into_iter().cloned().collect() } else { vec![] };
    Some(Expected::Regrouped { state: s, read: if from.len() > 1 { read } else { vec![] }, made })
}

/// The new axes. The first one has all digits.
fn regrouped(c: &Op, s: &State, read: &[Axis], to: &[(&Name, Option<usize>)], rule: Rule, t: &mut Transfer) -> Option<Vec<Axis>> {
    let old = &read[0];
    if let Some(a) = read.iter().find(|a| a.size.bound().is_some()) {
        t.bad(rule, match to.len() {
            1 => format!("not supported yet: {a}, whose size is known only when the program starts, cannot be put together with other axes"),
            _ => format!("{a} cannot be taken apart: its size is known only when the program starts, and need not be a multiple of the others"),
        });
        return None;
    }
    let first = read.iter().position(|a| a.size != Size::Exact(1)).unwrap_or(0);
    if let Some((_, a)) = read.iter().enumerate().find(|(i, a)| *i != first && a.is_padded()) {
        t.bad(rule, format!("the padding of {a} would be between the cells of {}, and not at the end", to[0].0));
        return None;
    }
    let (actual, cells) = (product(read.iter().map(|a| a.size.actual())), product(read.iter().map(|a| a.size.cells())));
    if read.iter().all(|a| a.size.actual().is_some()) && (actual.is_none() || cells.is_none()) {
        t.bad(rule, format!("the size of {} is too large: {s}", to[0].0));
        return None;
    }
    let all = product(to.iter().map(|t| t.1.or(actual)));
    if to.len() > 1 && (all.is_none_or(|n| n == 0) || actual.is_some_and(|n| Some(n) != all)) {
        t.bad(rule, format!("the sizes of the new axes must have the product {old}, found {}", c.attrs[0]));
        return None;
    }
    // sizes that are not known stay so
    let sizes: Vec<Option<usize>> = to.iter().map(|t| t.1.or(actual)).collect();
    let mut new: Vec<Axis> = to.iter().zip(&sizes).map(|(t, n)| Axis { name: t.0.clone(), size: n.map_or(Size::Unknown, Size::Exact), split: vec![] }).collect();
    if let (Size::Padded { value, .. }, Some(cells)) = (read[first].size, cells) {
        let k = carrier(&sizes);
        let one = product(sizes[k + 1..].iter().copied())?;
        if cells % one != 0 {
            t.bad(rule, format!("the pieces of {old} do not hold whole cells of {}, which are {one} cells of {} each", new[k].name, old.name));
            return None;
        }
        new[k].size = Size::Padded { actual: sizes[k]?, to: cells / one, value };
    }
    new[0].split = read.iter().flat_map(|a| a.split.clone()).collect();
    Some(new)
}

/// The element type of the result. Cells that share a scale must still be neighbours along one axis.
pub(super) fn elem(c: &Op, made: &Type, t: &mut Transfer) -> Stored {
    let old: &Elem = &made.elem;
    let block = old.dtype.block();
    let (Some(along), Some(Regroup { from, to })) = (&old.along, c.attrs[0].regroup()) else { return Stored::As(old.clone()) };
    if !from.contains(&along) {
        return Stored::As(old.clone());
    }
    let holds = |n: Option<usize>| n.is_none_or(|n| n.is_multiple_of(block));
    let size = |n: &Name| made.axes.iter().find(|a| a.name == *n).and_then(|a| a.size.actual());
    // the axis that counts least, before and after
    let last = from.iter().rev().find(|n| size(n) != Some(1));
    let Some(new) = to.iter().rev().find(|(_, n)| *n != Some(1)).or(to.last()) else { return Stored::Any };
    if !holds(new.1) || from.len() > 1 && last.is_none_or(|n| *n != along || !holds(size(n))) {
        t.bad(Rule::DT3, format!("{block} cells of {} along {along} share a scale, and they must stay together: the axis that counts least must hold a multiple of {block} of them: {c}; convert the value before", old.dtype.name()));
        return Stored::Any;
    }
    Stored::As(Elem { along: Some(new.0.clone()), ..old.clone() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// The counts are in the names of the levels: `c4`.
    fn count(d: &Digit) -> Option<usize> {
        d.level.as_str()[1..].parse().ok()
    }

    #[test_case("h:4, d:2", "c2" => "h/c2 d"; "the first axis")]
    #[test_case("h:4, d:2", "c4" => "h/c4 d"; "all of the first axis")]
    #[test_case("h:1, d:8", "c2" => "h d/c2"; "an axis of one cell")]
    #[test_case("h:4, d:2", "n2,c2" => "h/(n2·c2) d"; "two levels on one axis")]
    #[test_case("h:4, d:2", "n2,c2,b2" => "h/(n2·c2) d/b2"; "both axes")]
    #[test_case("h:2, k:2, d:2", "n2,c2" => "h/n2 k/c2 d"; "three axes")]
    #[test_case("h:4, d:2", "c8" => "c8 inside h 4"; "one level for two axes")]
    #[test_case("h:4, d:6", "c3" => "c3 inside h 4"; "an end inside of a cell")]
    #[test_case("h:4, d:3", "n4,c2" => "c2 inside d 3"; "an end inside of a later cell")]
    #[test_case("h:4, d:2", "n2,c4" => "c4 inside h 2"; "the second level does not fit")]
    fn digits_are_shared(axes: &str, digits: &str) -> String {
        let axes: Vec<Axis> = axes.split(", ").map(|a| a.split_once(':').unwrap()).map(|(n, k)| Axis { name: Name::new(n).unwrap(), size: Size::Exact(k.parse().unwrap()), split: vec![] }).collect();
        let made: Vec<Name> = axes.iter().map(|a| a.name.clone()).collect();
        let mut s = State { axes, elem: Stored::Any, partial: vec![], owner: vec![] };
        s.axes[0].split = digits.split(',').map(|l| Digit { level: Name::new(l).unwrap(), part: None }).collect();
        let whole = s.axes[0].split.clone();
        match s.regrouped(&[], &made, &count) {
            Ok(s) => {
                assert_eq!(s.split().cloned().collect::<Vec<_>>(), whole);
                assert_eq!(runs(&s.axes, &count), Ok(()));
                s.axes.iter().map(|a| Axis { size: Size::Unknown, ..a.clone() }.to_string()).collect::<Vec<_>>().join(" ")
            }
            Err(NoRun::Inside { digit, axis, cells, .. }) => format!("{digit} inside {axis} {cells}"),
            Err(e) => panic!("{e}"),
        }
    }

    /// Against the numbers of the cells that every device has.
    #[test]
    fn runs_are_what_devices_have() {
        let mut found = [0, 0];
        for (a, b, c) in (1..=4).flat_map(|a| (1..=4).flat_map(move |b| (1..=4).map(move |c| (a, b, c)))) {
            let divisors = |n: usize| (1..=n).filter(move |p| n.is_multiple_of(*p));
            for (p, q, r) in divisors(a).flat_map(|p| divisors(b).flat_map(move |q| divisors(c).map(move |r| (p, q, r)))) {
                let axis = |name: &str, n: usize, parts: usize| Axis { name: Name::new(name).unwrap(), size: Size::Exact(n), split: vec![Digit { level: Name::new(&format!("{name}{parts}")).unwrap(), part: None }] };
                let good = runs(&[axis("a", a, p), axis("b", b, q), axis("c", c, r)], &count).is_ok();
                let one = (0..p).all(|i| (0..q).all(|j| (0..r).all(|k| {
                    let has = |n: usize| n / (b * c) / (a / p) == i && n / c % b / (b / q) == j && n % c / (c / r) == k;
                    let mine: Vec<usize> = (0..a * b * c).filter(|n| has(*n)).collect();
                    // the run that the digits stand for, if they split the single axis in the same order
                    let len = a * b * c / (p * q * r);
                    mine == (((i * q + j) * r + k) * len..((i * q + j) * r + k + 1) * len).collect::<Vec<_>>()
                })));
                assert_eq!(good, one, "{a}/{p} {b}/{q} {c}/{r}");
                found[usize::from(good)] += 1;
            }
        }
        assert!(found[0] > 100 && found[1] > 100, "{found:?}");
    }

    /// The attributes that are not of these instructions say nothing.
    #[test_case("rename x[h] h→t", "h → t"; "one into one")]
    #[test_case("unflatten x[h] h→a:1,b:4", "h → a:1 b:4"; "one into several")]
    #[test_case("flatten x[a, h] a,h→t", "a h → t"; "several into one")]
    #[test_case("trim x axis=h", "nothing"; "another instruction")]
    fn what_a_line_regroups(line: &str, want: &str) {
        let op: Op = line.parse().unwrap();
        let text = op.attrs()[0].regroup().map_or("nothing".to_string(), |r| {
            let to = r.to.iter().map(|(n, k)| k.map_or(n.to_string(), |k| format!("{n}:{k}")));
            format!("{} → {}", r.from.iter().map(|n| n.as_str()).collect::<Vec<_>>().join(" "), to.collect::<Vec<_>>().join(" "))
        });
        assert_eq!(text, want);
    }

    #[test_case("rename x[h, k] h→t", "h" => "t"; "it gets the new name")]
    #[test_case("rename x[h, k] h→t", "k" => "k"; "another axis")]
    #[test_case("unflatten x[h] h→a:1,b:4,c:2", "h" => "b"; "the first with more than one cell has the padding")]
    #[test_case("flatten x[a, h] a,h→t", "h" => "t"; "any of several")]
    fn where_padding_goes(line: &str, axis: &str) -> String {
        let op: Op = line.parse().unwrap();
        match op.attrs()[0].regroup().unwrap().fate(&Name::new(axis).unwrap()) {
            Fate::Stays(n) => n.to_string(),
            other => panic!("{other:?}"),
        }
    }
}
