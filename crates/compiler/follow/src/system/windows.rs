//! Which cells of an input the windows of a system read.
//!
//! ```text
//! at = tok + k − 3, at least 0                      tok k:  0  1  2  3
//! win = lookup x_from[n, tok_from], at[tok, k]       0      −  −  −  0        each cell of `y` is a sum of products
//! y.w = mul win[n, tok, k], w[k]                     1      −  −  0  1        with these cells of `x`, and `−` is
//! y.c = causal_zero y.w, tok, 3 − k                  2      −  0  1  2        a 0
//! y = sum y.c over=k                                 3      0  1  2  3
//! ```
//!
//! The lines can stand in another order, and an index can have more axes that do not change it. So nothing is compared with a form: the numbers of the
//! rows are computed, and each value is described by them. That is what a convolution says of itself too.

use moonlet_same::{Expr, Id};
use std::collections::{BTreeSet, HashMap};
use crate::cells::number::{is_whole, number_of};
use crate::piece::digit::Digit;
use crate::system::Program;

/// More numbers than this are not computed.
const MOST: usize = 1 << 20;

/// Whole numbers that no input changes, for each cell of these axes. It does not have axes along which all are the same.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Numbers {
    axes: Vec<(String, usize)>,
    all: Vec<i64>,
}

impl Numbers {
    fn mapped(&self, f: impl Fn(i64) -> Option<i64>) -> Option<Numbers> {
        Some(Numbers { axes: self.axes.clone(), all: self.all.iter().map(|n| f(*n)).collect::<Option<_>>()? })
    }

    fn at(&self, cell: &HashMap<&str, usize>) -> i64 {
        self.all[self.axes.iter().fold(0, |k, (a, n)| k * n + cell[a.as_str()])]
    }

    /// For each cell of the axes of both.
    fn with(&self, other: &Numbers, f: impl Fn(i64, i64) -> Option<i64>) -> Option<Numbers> {
        let mut axes = self.axes.clone();
        axes.extend(other.axes.iter().filter(|a| !self.axes.contains(a)).cloned());
        let count = axes.iter().try_fold(1usize, |n, a| n.checked_mul(a.1)).filter(|n| *n <= MOST)?;
        let all = (0..count).map(|mut k| {
            let mut cell = HashMap::new();
            for (a, n) in axes.iter().rev() {
                cell.insert(a.as_str(), k % n);
                k /= n;
            }
            f(self.at(&cell), other.at(&cell))
        }).collect::<Option<_>>()?;
        Some(Numbers { axes, all })
    }

    fn renamed(&self, from: &str, to: &str) -> Numbers {
        Numbers { axes: self.axes.iter().map(|(a, n)| (if a == from { to.into() } else { a.clone() }, *n)).collect(), all: self.all.clone() }
    }

    fn of(e: &Expr, axes: &[(&str, usize)], known: &HashMap<Id, Numbers>) -> Option<Numbers> {
        let read = |k: usize| known.get(e.reads.get(k)?);
        let by = || number_of(&e.attrs, "by").filter(|n| n.fract() == 0.0 && n.abs() < 1e9).map(|n| n as i64);
        if !is_whole(&e.elem) {
            return None;
        }
        match (e.op.as_str(), &e.attrs[..]) {
            ("position", _) => {
                let [(axis, n)] = axes else { return None };
                (*n <= MOST).then(|| Numbers { axes: vec![(axis.to_string(), *n)], all: (0..*n as i64).collect() })
            }
            ("scale", _) if by()? == 0 => read(0).map(|_| Numbers { axes: vec![], all: vec![0] }),
            ("scale", _) => read(0)?.mapped(|n| n.checked_mul(by()?)),
            ("offset", _) => read(0)?.mapped(|n| n.checked_add(by()?)),
            ("clamp_min", _) => read(0)?.mapped(|n| Some(n.max(by()?))),
            ("clamp_max", _) => read(0)?.mapped(|n| Some(n.min(by()?))),
            ("add", _) => read(0)?.with(read(1)?, i64::checked_add),
            ("sub", _) => read(0)?.with(read(1)?, i64::checked_sub),
            ("rename", [from, to]) => Some(read(0)?.renamed(from, to)),
            _ => None,
        }
    }
}

/// Where the cells along an axis come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Source {
    /// They are those of an axis of the result, which can have another name, or of several that it was taken apart into, with their sizes.
    Axis(Vec<(String, usize)>),
    /// For two axes of the result, the number of the row.
    Rows(Numbers),
}

/// A value that is read, and what each of its axes became.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Seen {
    pub(crate) of: Id,
    pub(crate) axes: Vec<(String, Source)>,
}

impl Seen {
    /// Which digit of the value that is read is which of the result, and nothing for the axes with windows.
    pub(crate) fn table(&self) -> Vec<(Digit, Digit)> {
        let axes = self.axes.iter().filter_map(|(a, s)| if let Source::Axis(to) = s { Some((a, to)) } else { None });
        axes.flat_map(|(a, to)| to.iter().rev().scan(1, move |inner, (name, n)| {
            let from = Digit::new(a, *inner, *n);
            *inner *= n;
            Some((from, Digit::new(name, 1, *n)))
        })).collect()
    }

    fn renamed(&self, from: &str, to: &str) -> Seen {
        let source = |s: &Source| match s {
            Source::Axis(all) => Source::Axis(all.iter().map(|(a, n)| (if a == from { to.into() } else { a.clone() }, *n)).collect()),
            Source::Rows(n) => Source::Rows(n.renamed(from, to)),
        };
        Seen { of: self.of, axes: self.axes.iter().map(|(a, s)| (a.clone(), source(s))).collect() }
    }

    /// The axes of the result that it has.
    pub(crate) fn seen(&self) -> BTreeSet<String> {
        self.axes.iter().flat_map(|(_, s)| match s {
            Source::Axis(all) => all.iter().map(|a| a.0.clone()).collect::<Vec<_>>(),
            Source::Rows(n) => n.axes.iter().map(|a| a.0.clone()).collect(),
        }).collect()
    }
}

/// What is done with the cells that are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum How {
    Read,
    /// They are multiplied, and maybe summed.
    Product,
    Sum,
    Largest,
}

/// A value of the system with windows in it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Slid {
    pub(crate) reads: Vec<Seen>,
    /// 1 for the cells that count as if they were not there.
    hidden: Vec<Numbers>,
    /// Whether these are −∞ and not 0.
    lowest: Option<bool>,
    pub(crate) how: How,
    pub(crate) over: BTreeSet<String>,
}

impl Slid {
    fn plain(program: &Program, of: Id) -> Slid {
        let axes = program.axes(of).into_iter().map(|(a, n)| (a.to_string(), Source::Axis(vec![(a.to_string(), n)]))).collect();
        Slid { reads: vec![Seen { of, axes }], hidden: vec![], lowest: None, how: How::Read, over: BTreeSet::new() }
    }

    fn renamed(&self, from: &str, to: &str) -> Option<Slid> {
        // a name that was summed over is gone, and must not come back as another axis
        (!self.over.contains(to)).then(|| Slid {
            reads: self.reads.iter().map(|r| r.renamed(from, to)).collect(),
            hidden: self.hidden.iter().map(|h| h.renamed(from, to)).collect(),
            ..self.clone()
        })
    }

    /// `lookup` along `axis` of the value, which has this size.
    fn looked_up(&self, axis: &str, size: usize, at: &Numbers) -> Option<Slid> {
        let [read] = &self.reads[..] else { return None };
        let seen = read.seen();
        // the largest cells of some rows are some of the largest cells, and so are sums
        if self.how == How::Product || at.axes.len() != 2 || at.all.iter().any(|n| *n < 0 || *n >= size as i64) || at.axes.iter().any(|a| seen.contains(&a.0)) {
            return None;
        }
        let mut made = self.clone();
        let mut own = made.reads[0].axes.iter_mut().filter(|(_, s)| *s == Source::Axis(vec![(axis.into(), size)]));
        own.next()?.1 = Source::Rows(at.clone());
        Some(made)
    }

    /// Without the cells where `t` is larger than `pos`.
    fn without(&self, hidden: Numbers, lowest: bool) -> Option<Slid> {
        let fits = self.lowest.is_none_or(|l| l == lowest) && match self.how {
            How::Read => true,
            How::Product | How::Sum => !lowest,
            How::Largest => lowest,
        };
        let seen = self.seen();
        let mut made = self.clone();
        let there = hidden.axes.iter().all(|a| seen.contains(&a.0));
        made.hidden.push(hidden);
        made.lowest = Some(lowest);
        (fits && there).then_some(made)
    }

    fn times(&self, other: &Slid, over: &[String]) -> Option<Slid> {
        let both = [self, other];
        if both.iter().any(|s| s.how != How::Read || s.lowest == Some(true)) || both.iter().all(|s| !s.has_windows()) {
            return None;
        }
        Some(Slid {
            reads: both.iter().flat_map(|s| s.reads.clone()).collect(),
            hidden: both.iter().flat_map(|s| s.hidden.clone()).collect(),
            lowest: self.lowest.or(other.lowest),
            how: How::Product,
            over: over.iter().cloned().collect(),
        })
    }

    fn over(&self, axis: &str, how: How) -> Option<Slid> {
        let fits = match how {
            How::Largest => matches!(self.how, How::Read | How::Largest) && self.lowest != Some(false),
            _ => self.how != How::Largest && self.lowest != Some(true),
        };
        let mut made = self.clone();
        made.how = if self.how == How::Product { How::Product } else { how };
        (made.over.insert(axis.into()) && fits).then_some(made)
    }

    /// With an axis taken apart. `None` if a window goes along it.
    fn apart(&self, axis: &str, into: &[(String, usize)]) -> Option<Slid> {
        let gone = into.iter().any(|a| self.over.contains(&a.0));
        let numbers = self.reads.iter().flat_map(|r| &r.axes).filter_map(|(_, s)| if let Source::Rows(n) = s { Some(n) } else { None });
        if gone || numbers.chain(&self.hidden).any(|n| n.axes.iter().any(|a| a.0 == axis)) {
            return None;
        }
        let mut made = self.clone();
        for (_, s) in made.reads.iter_mut().flat_map(|r| &mut r.axes) {
            if let Source::Axis(all) = s
                && let Some(k) = all.iter().position(|a| a.0 == axis)
            {
                all.splice(k..=k, into.iter().cloned());
            }
        }
        Some(made)
    }

    fn has_windows(&self) -> bool {
        self.reads.iter().flat_map(|r| &r.axes).any(|(_, s)| matches!(s, Source::Rows(_)))
    }

    /// The axes of the value.
    fn seen(&self) -> BTreeSet<String> {
        self.reads.iter().flat_map(Seen::seen).filter(|a| !self.over.contains(a)).collect()
    }

    /// The names of the two axes if these are the windows of `axis`: for each window, the row that each of its entries is, or `None`.
    pub(crate) fn windows(&self, axis: &str, read: usize, rows: &[Vec<Option<usize>>]) -> Option<[String; 2]> {
        let (_, Source::Rows(own)) = self.reads[read].axes.iter().find(|(a, _)| a == axis)? else { return None };
        let [a, b] = &own.axes[..] else { return None };
        let hidden: Vec<&Numbers> = self.hidden.iter().filter(|h| h.axes.iter().any(|x| x.0 == a.0 || x.0 == b.0)).collect();
        if hidden.iter().any(|h| h.axes.iter().any(|x| x != a && x != b)) {
            return None;
        }
        [(a, b), (b, a)].into_iter().find(|(out, k)| {
            // an entry that a sum does not remove is no entry of a window
            let sizes = rows.len() == out.1 && rows.iter().all(|r| r.len() == k.1) && self.over.contains(&k.0) && !self.over.contains(&out.0);
            sizes && rows.iter().enumerate().all(|(o, r)| r.iter().enumerate().all(|(e, row)| {
                let cell = HashMap::from([(out.0.as_str(), o), (k.0.as_str(), e)]);
                let there = hidden.iter().all(|h| h.at(&cell) == 0);
                row.map(|r| r as i64) == there.then(|| own.at(&cell))
            }))
        }).map(|(out, k)| [out.0.clone(), k.0.clone()])
    }

    /// Whether nothing is left out but in the windows along these axes.
    pub(crate) fn hides_only(&self, axes: &BTreeSet<String>) -> bool {
        self.hidden.iter().all(|h| !h.axes.is_empty() && h.axes.iter().all(|a| axes.contains(&a.0)))
    }
}

/// Every value of a system that has windows in it, in the ways that it can be read.
pub(crate) fn all(program: &Program) -> Vec<(Id, Slid)> {
    let (mut numbers, mut known): (HashMap<Id, Numbers>, HashMap<Id, Vec<Slid>>) = (HashMap::new(), HashMap::new());
    let all = program.whole.all();
    for (id, e) in all.iter().enumerate() {
        let axes = program.axes(id);
        if let Some(made) = Numbers::of(e, &axes, &numbers) {
            numbers.insert(id, made);
            continue;
        }
        if e.reads.first().is_none_or(|r| all[*r].elem != e.elem) || e.result != 0 {
            continue;
        }
        let read = |k: usize| known.get(&e.reads[k]).into_iter().flatten();
        let or_plain = |k: usize| read(k).cloned().chain([Slid::plain(program, e.reads[k])]).collect::<Vec<_>>();
        let over = || e.attrs.iter().find_map(|a| a.strip_prefix("over="));
        let mut made: Vec<Slid> = match (e.op.as_str(), &e.attrs[..]) {
            ("rename", [from, to]) => read(0).filter_map(|s| s.renamed(from, to)).collect(),
            ("unflatten", [axis, into @ ..]) => {
                let into: Option<Vec<(String, usize)>> = into.iter().map(|a| a.split_once(':').and_then(|(a, n)| Some((a.to_string(), n.parse().ok()?)))).collect();
                read(0).filter_map(|s| s.apart(axis, into.as_deref()?)).collect()
            }
            ("lookup", [axis, ..]) if let Some(at) = numbers.get(&e.reads[1]) => {
                let size = program.axes(e.reads[0]).iter().find(|a| a.0 == axis).map(|a| a.1);
                or_plain(0).iter().filter_map(|s| s.looked_up(axis, size?, at)).collect()
            }
            ("causal_zero" | "causal_inf", _) if let (Some(pos), Some(t)) = (numbers.get(&e.reads[1]), numbers.get(&e.reads[2])) => {
                let hidden = pos.with(t, |pos, t| Some(i64::from(t > pos)));
                read(0).filter_map(|s| s.without(hidden.clone()?, e.op == "causal_inf")).collect()
            }
            ("mul" | "matmul", over) if all[e.reads[1]].elem == e.elem => {
                let (a, b) = (or_plain(0), or_plain(1));
                a.iter().flat_map(|a| b.iter().filter_map(|b| a.times(b, if e.op == "mul" { &[] } else { over }))).collect()
            }
            ("sum", _) => read(0).filter_map(|s| s.over(over()?, How::Sum)).collect(),
            ("amax", _) => read(0).filter_map(|s| s.over(over()?, How::Largest)).collect(),
            _ => continue,
        };
        let own: BTreeSet<String> = axes.iter().map(|a| a.0.to_string()).collect();
        made.retain(|s| s.seen() == own);
        if !made.is_empty() {
            known.insert(id, made);
        }
    }
    let mut found: Vec<(Id, Slid)> = known.into_iter().flat_map(|(id, all)| all.into_iter().filter(|s| s.how != How::Read).map(move |s| (id, s))).collect();
    // the order of a map is another one each time
    found.sort_by_key(|(id, _)| *id);
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::System;
    use test_case::test_case;

    const AT: &str = "  chip:ld1: load x ← ext → x : {n:2, t:4} f32 ^
  chip:ld2: load w ← ext → w : {k:2} f32 ^
  chip:e1: position axis=o → o : {o:4} i32 ^
  chip:e2: position axis=k → k : {k:2} i32 ^
  chip:e3: position axis=n → n : {n:2} i32 ^
  chip:e4: scale n[n] by=0 → none : {n:2} i32 ^  after(chip:e3)
  chip:e5: add o[o], k[k] → o_k : {o:4, k:2} i32 ^  after(chip:e1, chip:e2)
  chip:e6: offset o_k[o, k] by=-1 → less : {o:4, k:2} i32 ^  after(chip:e5)
  chip:e7: clamp_min less[o, k] by=0 → row : {o:4, k:2} i32 ^  after(chip:e6)
  chip:e8: add none[n], row[o, k] → at : {n:2, o:4, k:2} i32 ^  after(chip:e4, chip:e7)
  chip:e9: lookup x[n, t], at[n, o, k] axis=t → win : {n:2, o:4, k:2} f32 ^  after(chip:ld1, chip:e8)
  chip:e10: scale k[k] by=-1 → minus : {k:2} i32 ^  after(chip:e2)
  chip:e11: offset minus[k] by=1 → first : {k:2} i32 ^  after(chip:e10)
";
    const SUM: &str = "  chip:e12: causal_zero win[n, o, k], o[o], first[k] → seen : {n:2, o:4, k:2} f32 ^  after(chip:e9, chip:e1, chip:e11)
  chip:m1: matmul seen[n, o, k], w[k] contract=k → y : {n:2, o:4} f32 ^  after(chip:e12, chip:ld2)
";
    /// The entries that are not there are left out after the product.
    const LATER: &str = "  chip:e12: mul win[n, o, k], w[k] → each : {n:2, o:4, k:2} f32 ^  after(chip:e9, chip:ld2)
  chip:e13: causal_zero each[n, o, k], o[o], first[k] → seen : {n:2, o:4, k:2} f32 ^  after(chip:e12, chip:e1, chip:e11)
  chip:e14: sum seen[n, o, k] over=k → y : {n:2, o:4} f32 ^  after(chip:e13)
";
    const LARGEST: &str = "  chip:e12: causal_inf win[n, o, k], o[o], first[k] → seen : {n:2, o:4, k:2} f32 ^  after(chip:e9, chip:e1, chip:e11)
  chip:e13: amax seen[n, o, k] over=k → y : {n:2, o:4} f32 ^  after(chip:e12)
";

    fn windows(lines: &str) -> Vec<Slid> {
        let text = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n{AT}{lines}  return y\n");
        let p = Program::of(&System::parse("f", &text).unwrap(), &moonlet::ops::known()).unwrap();
        p.windows.iter().filter(|(id, _)| *id == p.returns[0].0).map(|w| w.1.clone()).collect()
    }

    fn rows(first: Option<usize>, last: usize) -> Vec<Vec<Option<usize>>> {
        vec![vec![first, Some(0)], vec![Some(0), Some(1)], vec![Some(1), Some(2)], vec![Some(2), Some(last)]]
    }

    #[test_case(SUM => (How::Product, true); "left out first")]
    #[test_case(LATER => (How::Product, true); "left out after the product")]
    #[test_case(LARGEST => (How::Largest, true); "the largest")]
    #[test_case(&SUM.replace("causal_zero", "causal_inf") => (How::Read, false); "a product with an infinite number")]
    #[test_case(&LARGEST.replace("causal_inf", "causal_zero") => (How::Read, false); "a zero can be the largest")]
    fn the_same_rows(lines: &str) -> (How, bool) {
        let Some(w) = windows(lines).pop() else { return (How::Read, false) };
        let which = w.reads.iter().position(|r| r.axes.len() == 2).unwrap();
        // another row, and one that is there although the system leaves it out
        assert_eq!(w.windows("t", which, &rows(None, 2)), None);
        assert_eq!(w.windows("t", which, &rows(Some(0), 3)), None);
        assert_eq!(w.windows("n", which, &rows(None, 3)), None);
        (w.how, w.windows("t", which, &rows(None, 3)) == Some(["o".into(), "k".into()]))
    }

    /// `max(0, max(x))` is not `max(x)`.
    #[test]
    fn zeros_after_the_largest() {
        let hidden = Numbers { axes: vec![("o".into(), 4)], all: vec![1, 0, 0, 0] };
        let largest = windows(LARGEST).remove(0);
        assert!(largest.without(hidden.clone(), true).is_some());
        assert!(largest.without(hidden, false).is_none());
    }

    #[test]
    fn an_axis_taken_apart() {
        let apart = |axis: &str| windows(SUM)[0].apart(axis, &[("a".into(), 1), ("b".into(), 2)]);
        assert!(apart("o").is_none());
        let table: Vec<_> = apart("n").unwrap().reads.iter().flat_map(Seen::table).filter(|(from, _)| from.axis == "n").collect();
        assert_eq!(table, [(Digit::new("n", 1, 2), Digit::new("b", 1, 2)), (Digit::new("n", 2, 1), Digit::new("a", 1, 1))]);
    }

    /// An index can be far larger than what it says: each of its axes counts, also those that change nothing.
    #[test]
    fn an_axis_that_changes_nothing() {
        let w = windows(SUM).remove(0);
        let numbers = w.reads.iter().flat_map(|r| &r.axes).find_map(|(_, s)| if let Source::Rows(n) = s { Some(n.clone()) } else { None }).unwrap();
        assert_eq!(numbers, Numbers { axes: vec![("o".into(), 4), ("k".into(), 2)], all: vec![0, 0, 0, 1, 1, 2, 2, 3] });
    }
}
